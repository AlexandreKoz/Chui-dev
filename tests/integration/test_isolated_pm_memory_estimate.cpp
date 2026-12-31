// A24: the gravity memory estimate covers the root work area of the
// isolated/open PM solve, measured against the bytes the solver allocates.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

#include <malloc.h>

#include "../support/test_require.hpp"
#include "cosmosim/gravity/gravity_memory.hpp"
#include "cosmosim/gravity/pm_solver.hpp"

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
  namespace gravity = cosmosim::gravity;
  const gravity::PmGridShape shape{32U, 32U, 32U};
  gravity::PmGridStorage grid(shape);
  gravity::PmSolver solver(shape);
  gravity::PmSolveOptions options;
  options.box_size_mpc_comoving = 1.0;
  options.scale_factor = 1.0;
  options.gravitational_constant_code = 1.0;
  options.boundary_condition = gravity::PmBoundaryCondition::kIsolatedOpen;
  options.isolated_open_root_workspace_limit_bytes = 1ULL << 30U;
  grid.density()[grid.linearIndex(16U, 16U, 16U)] = 1.0;

  const std::int64_t before = g_live.load();
  g_peak.store(before);
  solver.solvePoissonIsolatedOpen(grid, options, nullptr);
  const std::uint64_t solve_peak = static_cast<std::uint64_t>(g_peak.load() - before);

  const gravity::GravityMemoryEstimate estimate = gravity::estimateGravityMemory(
      gravity::GravityMemoryEstimateInput{
          .local_source_count = 8U,
          .local_target_count = 8U,
          .local_particle_count = 8U,
          .isolated_open_boundary = true,
          .pm_shape = shape,
      });
  std::uint64_t pm_bytes = 0U;
  for (const auto& entry : estimate.report.entries) {
    if (entry.subsystem == cosmosim::core::MemorySubsystem::kPmMesh) {
      pm_bytes += entry.estimated_next_step_bytes;
    }
  }
  std::printf("isolated solve peak %llu B, estimated PM bytes %llu B\n",
      static_cast<unsigned long long>(solve_peak), static_cast<unsigned long long>(pm_bytes));
  std::fflush(stdout);
  CHUI_REQUIRE(pm_bytes >= solve_peak);
  return 0;
}
