// A24: a tree with more nodes than the leaf-count model reserves them before
// allocating, measured against the bytes the build really holds.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <string>
#include <vector>

#include <malloc.h>

#include "../support/test_require.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/gravity/tree_gravity.hpp"
#include "cosmosim/gravity/tree_pm_coupling.hpp"

namespace {

// Live and peak C++ heap bytes, counted by the replaced operator new below.
std::atomic<std::int64_t> g_live{0};
std::atomic<std::int64_t> g_peak{0};

void* counted(std::size_t size, std::size_t alignment) {
  void* pointer = nullptr;
  if (alignment <= alignof(std::max_align_t)) {
    pointer = std::malloc(size == 0U ? 1U : size);
  } else if (posix_memalign(&pointer, alignment, size == 0U ? 1U : size) != 0) {
    pointer = nullptr;
  }
  if (pointer == nullptr) throw std::bad_alloc();
  const std::int64_t live = g_live += static_cast<std::int64_t>(malloc_usable_size(pointer));
  std::int64_t peak = g_peak.load();
  while (live > peak && !g_peak.compare_exchange_weak(peak, live)) {
  }
  return pointer;
}

void release(void* pointer) noexcept {
  if (pointer == nullptr) return;
  g_live -= static_cast<std::int64_t>(malloc_usable_size(pointer));
  std::free(pointer);
}

}  // namespace

void* operator new(std::size_t size) { return counted(size, 0U); }
void* operator new[](std::size_t size) { return counted(size, 0U); }
void* operator new(std::size_t size, std::align_val_t a) { return counted(size, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t size, std::align_val_t a) { return counted(size, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }

int main() {
  namespace core = cosmosim::core;
  namespace gravity = cosmosim::gravity;

  // Tight clumps of 40 particles: deep, thin branches.
  constexpr std::size_t n = 100000U;
  std::mt19937_64 rng(1U);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> x(n), y(n), z(n), mass(n, 1.0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t head = i - i % 40U;
    x[i] = i == head ? uniform(rng) : x[head] + 1.0e-7 * normal(rng);
    y[i] = i == head ? uniform(rng) : y[head] + 1.0e-7 * normal(rng);
    z[i] = i == head ? uniform(rng) : z[head] + 1.0e-7 * normal(rng);
  }
  const gravity::TreeGravityOptions options;
  const std::size_t modeled_nodes = 1U + 2U * ((n + options.max_leaf_size - 1U) / options.max_leaf_size);

  // What the same build costs when the node lanes stay at the modelled size:
  // everything except the nodes beyond the model.
  std::size_t node_count = 0U;
  std::int64_t build_peak = 0;
  std::uint64_t admitted = 0U;
  {
    core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
    gravity::TreeGravitySolver solver;
    solver.setMemoryGovernor(&governor);
    const std::int64_t before = g_live.load();
    g_peak = before;
    solver.build(x, y, z, mass, options);
    build_peak = g_peak.load() - before;
    node_count = solver.nodes().size();
    for (const auto& owner : governor.ownerTelemetry()) {
      if (owner.label == "gravity.tree.nodes") admitted = owner.live_bytes;
    }
    solver.releaseNodeAdmission();
    CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);
  }
  CHUI_REQUIRE(node_count > modeled_nodes);
  // Bytes of one quadrupole node across every lane of TreeNodeSoa.
  constexpr std::size_t k_node_bytes = 17U * sizeof(double) + 2U * sizeof(std::uint32_t) + 1U +
      sizeof(gravity::TreeLocalCount) + 8U * sizeof(std::uint32_t);
  // Permutation, Morton keys and partition scratch, per source.
  constexpr std::size_t k_source_bytes = 2U * sizeof(std::uint64_t) + 2U * sizeof(std::uint32_t);
  const std::uint64_t modeled = modeled_nodes * k_node_bytes + n * k_source_bytes;
  std::printf("nodes %zu modeled %zu build peak %lld modeled bytes %llu admitted %llu\n", node_count, modeled_nodes,
      static_cast<long long>(build_peak), static_cast<unsigned long long>(modeled),
      static_cast<unsigned long long>(admitted));
  std::fflush(stdout);
  CHUI_REQUIRE(static_cast<std::uint64_t>(build_peak) <= modeled + admitted);

  // A budget that holds the model but not the counted nodes refuses before
  // allocating them.
  {
    core::MemoryGovernorPolicy policy;
    policy.hard_limit_bytes = 1U << 20U;
    core::MemoryGovernor governor(policy);
    gravity::TreeGravitySolver solver;
    solver.setMemoryGovernor(&governor);
    const std::int64_t before = g_live.load();
    g_peak = before;
    std::string refusal;
    try {
      solver.build(x, y, z, mass, options);
    } catch (const core::MemoryAdmissionError& error) {
      refusal = error.what();
    }
    CHUI_REQUIRE(refusal.find("owner=gravity.tree.nodes") != std::string::npos);
    CHUI_REQUIRE(static_cast<std::uint64_t>(g_peak.load() - before) <= modeled + (1U << 16U));
  }

  // The TreePM coordinator hands its governor to the tree it builds.
  {
    const gravity::PmGridShape shape{32U, 32U, 32U};
    core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
    gravity::TreePmCoordinator coordinator(
        shape, gravity::PmGridStorage(shape).slabLayout(), cosmosim::parallel::MpiContext(), &governor);
    gravity::TreePmOptions solve_options;
    solve_options.pm_options.box_size_x_mpc_comoving = 1.0;
    solve_options.pm_options.box_size_y_mpc_comoving = 1.0;
    solve_options.pm_options.box_size_z_mpc_comoving = 1.0;
    solve_options.tree_options.softening.epsilon_comoving = 1.0e-3;
    solve_options.split_policy = gravity::makeTreePmSplitPolicyFromMeshSpacing(1.25, 6.25, 1.0 / 32.0);
    solve_options.short_range_only = true;
    const std::vector<std::uint32_t> active{0U, 1U};
    std::vector<double> ax(2U, 0.0), ay(2U, 0.0), az(2U, 0.0);
    const gravity::TreePmForceAccumulatorView accumulator{active, ax, ay, az, {}};
    coordinator.solveActiveSetWithPmCadence(x, y, z, mass, accumulator, solve_options, false);
    std::uint64_t held = 0U;
    for (const auto& owner : governor.ownerTelemetry()) {
      if (owner.label == "gravity.tree.nodes") held = owner.live_bytes;
    }
    CHUI_REQUIRE(held > 0U);
    coordinator.releaseTreeNodeAdmission();
    for (const auto& owner : governor.ownerTelemetry()) {
      if (owner.label == "gravity.tree.nodes") CHUI_REQUIRE(owner.live_bytes == 0U);
    }
  }
  return 0;
}
