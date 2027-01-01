// Order A34: with parallel.deterministic_reduction = true (the default) the same
// state and the same work counters must give the same ownership, whatever the
// wall-clock timings were. Timing used to move the domain cuts, so two runs of
// one deck (or a direct and a resumed run) summed in different orders and
// differed by round-off. With deterministic_reduction = false timing still
// counts; that half also shows the input is sensitive enough to move the cuts.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_scheduler.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/workflows/migration_balance_runtime.hpp"
#include "cosmosim/workflows/runtime_services.hpp"

namespace {

namespace core = cosmosim::core;
namespace par = cosmosim::parallel;
namespace wf = cosmosim::workflows;

int g_failures = 0;
void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

std::string configText(int world_size, bool deterministic) {
  std::ostringstream stream;
  stream << "schema_version = 1\n\n[mode]\nmode = cosmo_cube\nic_file = generated\n\n";
  stream << "[numerics]\ntime_begin_code = 0.01\ntime_end_code = 0.0103\nmax_global_steps = 2\n";
  stream << "hierarchical_max_rung = 0\ntreepm_pm_grid = 8\ntreepm_asmth_cells = 1.25\n";
  stream << "treepm_rcut_cells = 3.9\ntreepm_update_cadence_steps = 1\n\n";
  stream << "[physics]\nenable_cooling = false\nenable_star_formation = false\nenable_feedback = false\n";
  stream << "enable_stellar_evolution = false\nenable_black_hole_agn = false\nenable_tracers = false\n";
  stream << "enable_metal_diffusion = false\n\n";
  stream << "[output]\nrun_name = rebalance_timing_mpi\noutput_directory = integration_outputs\n";
  stream << "output_stem = snapshot\nrestart_stem = restart\n\n";
  stream << "[parallel]\nmpi_ranks_expected = " << world_size << "\n";
  stream << "deterministic_reduction = " << (deterministic ? "true" : "false") << "\n";
  stream << "decomposition_runtime_rebalance_enabled = true\n";
  stream << "decomposition_rebalance_imbalance_trigger = 1.0\n";
  stream << "decomposition_rebalance_memory_trigger = 1.0\n";
  stream << "decomposition_rebalance_max_migrated_load_fraction = 1.0\n";
  return stream.str();
}

// Rank 0 starts with 256 dark-matter particles spread along x.
core::SimulationState makeState(int rank) {
  core::SimulationState state;
  const std::size_t count = rank == 0 ? 256U : 0U;
  state.resizeParticles(count);
  state.metadata.run_name = "rebalance_timing_mpi";
  state.species.count_by_species.fill(0U);
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kDarkMatter)] = count;
  for (std::size_t i = 0; i < count; ++i) {
    state.particle_sidecar.particle_id[i] = 1000U + i;
    state.particle_sidecar.sfc_key[i] = i;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[i] = 0U;
    state.particles.position_x_comoving[i] = (static_cast<double>(i) + 0.5) / static_cast<double>(count);
    state.particles.position_y_comoving[i] = 0.5;
    state.particles.position_z_comoving[i] = 0.5;
    state.particles.mass_code[i] = 1.0;
  }
  state.rebuildSpeciesIndex();
  return state;
}

// Balance once without measurements, then once more with equal work counters on
// every rank and, if `skewed`, a wall-clock time that differs between ranks.
std::vector<std::uint64_t> ownedIds(const par::MpiContext& mpi, bool deterministic, bool skewed) {
  const int rank = mpi.worldRank();
  const auto frozen = core::loadFrozenConfigFromString(
      configText(mpi.worldSize(), deterministic), "test_rebalance_timing_mpi");
  auto state = makeState(rank);
  core::HierarchicalTimeBinScheduler particle_scheduler(0U);
  particle_scheduler.reset(static_cast<std::uint32_t>(state.particles.size()), 0U, 0U);
  core::HierarchicalTimeBinScheduler gas_scheduler(0U);
  gas_scheduler.reset(0U, 0U, 0U);
  core::ProfilerSession profiler(true);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 30U});
  const std::array reports{core::collectSimulationMemoryReport(state),
                           core::collectSchedulerMemoryReport(particle_scheduler, gas_scheduler)};
  governor.setBaselineOwnedBytes(core::memoryReportBaselineOwnedBytes(core::mergeMemoryReports(reports)));
  const wf::RuntimeServices services{.mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
  const wf::internal::MigrationBalanceRuntime runtime(frozen.config, services);
  const std::vector<std::uint64_t> expected(state.particle_sidecar.particle_id.begin(),
                                            state.particle_sidecar.particle_id.end());
  (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, par::DecompositionRuntimeMeasurements{},
                          std::vector<std::uint32_t>{}, expected, 1U, 1.0);
  par::DecompositionRuntimeMeasurements measured;
  measured.has_measurements = true;
  measured.tree_pair_evaluations_recent = 1000U;
  const double ms = skewed && rank == 0 ? 5000.0 : 1.0;
  measured.tree_wall_ms_recent = ms;
  measured.pm_wall_ms_recent = ms;
  measured.amr_wall_ms_recent = ms;
  measured.hydro_wall_ms_recent = ms;
  measured.gpu_kernel_ms_recent = ms;
  measured.accelerator_occupancy_fraction_recent = 1.0;
  (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, measured,
                          std::vector<std::uint32_t>{}, expected, 2U, 1.0);
  std::vector<std::uint64_t> ids(state.particle_sidecar.particle_id.begin(),
                                 state.particle_sidecar.particle_id.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
  {
    const par::MpiContext mpi;
    const int rank = mpi.worldRank();
    const auto differs = [&](bool deterministic) {
      const bool changed = ownedIds(mpi, deterministic, false) != ownedIds(mpi, deterministic, true);
      return mpi.allreduceMaxUint64(changed ? 1U : 0U) == 1U;
    };
    require(!differs(true), "deterministic: wall-clock time does not move ownership", rank);
    require(differs(false), "non-deterministic: wall-clock time still moves ownership", rank);
  }
  MPI_Finalize();
#else
  (void)argc;
  (void)argv;
#endif
  return g_failures == 0 ? 0 : 1;
}
