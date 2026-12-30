// A24: the root grid patch built after loading is covered by its reservation,
// measured against the bytes the build really allocates.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <string>

#include <malloc.h>

#include "../../src/workflows/internal/initial_condition_runtime.hpp"
#include "../support/test_require.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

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

namespace {

constexpr std::size_t k_axis = 32U;

// A gas-only periodic lattice with no patch row, so loading has to build one.
cosmosim::core::SimulationState gasLattice(double box) {
  constexpr std::size_t n = k_axis * k_axis * k_axis;
  cosmosim::core::SimulationState state;
  state.resizeParticles(n);
  state.resizeCells(n);
  state.species.count_by_species.fill(0U);
  state.species.count_by_species[static_cast<std::size_t>(cosmosim::core::ParticleSpecies::kGas)] = n;
  const double width = box / static_cast<double>(k_axis);
  for (std::size_t i = 0; i < n; ++i) {
    const double x = (static_cast<double>(i % k_axis) + 0.5) * width;
    const double y = (static_cast<double>((i / k_axis) % k_axis) + 0.5) * width;
    const double z = (static_cast<double>(i / (k_axis * k_axis)) + 0.5) * width;
    state.particle_sidecar.particle_id[i] = i + 1U;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kGas);
    state.particle_sidecar.owning_rank[i] = 0U;
    state.particles.position_x_comoving[i] = x;
    state.particles.position_y_comoving[i] = y;
    state.particles.position_z_comoving[i] = z;
    state.particles.mass_code[i] = 1.0;
    state.cells.center_x_comoving[i] = x;
    state.cells.center_y_comoving[i] = y;
    state.cells.center_z_comoving[i] = z;
    state.cells.mass_code[i] = 1.0;
    state.gas_cells.gas_cell_id[i] = n + i + 1U;
    state.gas_cells.parent_particle_id[i] = i + 1U;
  }
  state.rebuildSpeciesIndex();
  state.refreshGasCellIdentityMapFromSidecarLanes();
  return state;
}

}  // namespace

int main() {
  const auto frozen = cosmosim::core::loadFrozenConfigFromString(
      "schema_version = 1\n\n[mode]\nmode = zoom_in\nic_file = generated\nzoom_high_res_region = false\n",
      "root_patch_memory_admission");
  const auto source = gasLattice(frozen.config.cosmology.box_size_x_mpc_comoving);

  const cosmosim::parallel::MpiContext mpi;
  cosmosim::core::ProfilerSession profiler(false);
  cosmosim::core::MemoryGovernor governor;
  const cosmosim::workflows::RuntimeServices services{
      .mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
  const cosmosim::workflows::internal::InitialConditionRuntime runtime(frozen, services);
  cosmosim::workflows::ReferenceWorkflowOptions options;
  options.initial_state_override = &source;

  const std::int64_t before = g_live.load();
  g_peak = before;
  const auto startup = runtime.materialize(options, std::filesystem::temp_directory_path());
  const std::int64_t heap_peak = g_peak.load() - before;
  const std::uint64_t accounted_peak = governor.snapshot().peak_accounted_bytes;
  std::printf("cells=%zu heap_peak=%lld accounted_peak=%llu\n", startup.state.cells.size(),
      static_cast<long long>(heap_peak), static_cast<unsigned long long>(accounted_peak));
  std::fflush(stdout);
  CHUI_REQUIRE(startup.state.patches.size() == 1U);
  // The state copy and the patch build are the only allocations of any size.
  CHUI_REQUIRE(heap_peak <= static_cast<std::int64_t>(accounted_peak) + 65536);

  // A resume with gas that is not on a grid gets no patch, but the attempt still
  // sorts the cell centres. That is reserved too.
  cosmosim::io::RestartReadResult checkpoint;
  checkpoint.state = source;
  checkpoint.state.metadata.scale_factor = 1.0;
  checkpoint.state.cells.center_x_comoving[7] += 0.01;
  cosmosim::core::MemoryGovernor resume_governor;
  const cosmosim::workflows::RuntimeServices resume_services{
      .mpi_context = mpi, .profiler = profiler, .memory_governor = &resume_governor};
  const cosmosim::workflows::internal::InitialConditionRuntime resume_runtime(frozen, resume_services);
  cosmosim::workflows::ReferenceWorkflowOptions resume;
  resume.restart_state_override = &checkpoint;
  const std::int64_t resume_before = g_live.load();
  g_peak = resume_before;
  const auto resumed = resume_runtime.materialize(resume, std::filesystem::temp_directory_path());
  const std::int64_t resume_peak = g_peak.load() - resume_before;
  const std::uint64_t resume_accounted = resume_governor.snapshot().peak_accounted_bytes;
  std::printf("resume off-lattice: heap_peak=%lld accounted_peak=%llu\n",
      static_cast<long long>(resume_peak), static_cast<unsigned long long>(resume_accounted));
  std::fflush(stdout);
  CHUI_REQUIRE(resumed.state.patches.size() == 0U);
  // What the attempt held beyond the retained state was reserved on top of it.
  const std::int64_t temporaries = resume_peak - (g_live.load() - resume_before);
  const std::int64_t reserved_on_top = static_cast<std::int64_t>(resume_accounted) -
      static_cast<std::int64_t>(resume_governor.snapshot().baseline_owned_bytes);
  std::printf("resume off-lattice: temporaries=%lld reserved_on_top=%lld\n",
      static_cast<long long>(temporaries), static_cast<long long>(reserved_on_top));
  std::fflush(stdout);
  CHUI_REQUIRE(temporaries <= reserved_on_top + 65536);
  return 0;
}
