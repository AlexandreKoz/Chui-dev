// Pass 17A1 (M16-01 / M16-05 / M16-06) driver-level regression.
//
// Enters runtime migration through the production owner
// MigrationBalanceRuntime::rebalance (compact decomposition planner, the
// production eligibility vote selecting the compact-DMO or generic
// representation, admission planning, governed transaction) with a REAL
// MemoryGovernor and an uneven population: rank 0 owns every particle, every
// other rank is a zero-work rank. Test-only faults are injected at
//   * migration_control_local_sizing   (before the single control exchange)
//   * migration_control_after_exchange (rank-local work after the exchange,
//                                       formerly between seven exchanges)
// on a zero-work rank and on the populated rank. Every case must be a
// rank-matched rejection (every rank throws; no rank deadlocks in a
// mismatched collective) that leaves authoritative state, scheduler
// population, ownership generations and governor leases exactly as before;
// then the same runtime retries successfully and preserves global identity.
//
// Execution: MPI only (np 2/4). In builds without MPI the executable is still
// compiled (API evidence) but rebalance() is a one-rank no-op, so it is not
// registered there.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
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

std::string configText(int world_size) {
  std::ostringstream stream;
  stream << "schema_version = 1\n\n[mode]\nmode = cosmo_cube\nic_file = generated\n\n";
  stream << "[numerics]\ntime_begin_code = 0.01\ntime_end_code = 0.0103\nmax_global_steps = 2\n";
  stream << "hierarchical_max_rung = 0\ntreepm_pm_grid = 8\ntreepm_asmth_cells = 1.25\n";
  stream << "treepm_rcut_cells = 3.9\ntreepm_update_cadence_steps = 1\n\n";
  stream << "[physics]\nenable_cooling = false\nenable_star_formation = false\nenable_feedback = false\n";
  stream << "enable_stellar_evolution = false\nenable_black_hole_agn = false\nenable_tracers = false\n";
  stream << "enable_metal_diffusion = false\n\n";
  stream << "[output]\nrun_name = migration_failure_boundaries_mpi\noutput_directory = integration_outputs\n";
  stream << "output_stem = snapshot\nrestart_stem = restart\n\n";
  stream << "[parallel]\nmpi_ranks_expected = " << world_size << "\n";
  stream << "decomposition_runtime_rebalance_enabled = true\n";
  stream << "decomposition_rebalance_imbalance_trigger = 1.0\n";
  stream << "decomposition_rebalance_memory_trigger = 1.0\n";
  stream << "decomposition_rebalance_max_migrated_load_fraction = 1.0\n";
  return stream.str();
}

// Rank 0 owns 64 dark-matter particles spread along x; peers own nothing.
core::SimulationState makeState(int rank) {
  core::SimulationState state;
  const std::size_t count = rank == 0 ? 64U : 0U;
  state.resizeParticles(count);
  state.metadata.run_name = "migration_failure_boundaries_mpi";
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

std::uint64_t transactionBaseline(const core::SimulationState& state,
                                  const core::HierarchicalTimeBinScheduler& particles,
                                  const core::HierarchicalTimeBinScheduler& gas) {
  const std::array reports{core::collectSimulationMemoryReport(state),
                           core::collectSchedulerMemoryReport(particles, gas)};
  return core::memoryReportBaselineOwnedBytes(core::mergeMemoryReports(reports));
}

std::uint64_t idSum(const core::SimulationState& state) {
  std::uint64_t sum = 0U;
  for (const auto id : state.particle_sidecar.particle_id) sum += id;
  return sum;
}

struct Snapshot {
  std::vector<std::uint64_t> ids;
  std::uint64_t particle_generation = 0U;
  std::uint64_t cell_generation = 0U;
  std::uint64_t baseline = 0U;
};

Snapshot snapshot(const core::SimulationState& state, const core::MemoryGovernor& governor) {
  return Snapshot{
      .ids = std::vector<std::uint64_t>(state.particle_sidecar.particle_id.begin(),
                                        state.particle_sidecar.particle_id.end()),
      .particle_generation = state.particleIndexGeneration(),
      .cell_generation = state.cellIndexGeneration(),
      .baseline = governor.snapshot().baseline_owned_bytes};
}

void runFaultCase(const par::MpiContext& mpi, const std::string& phase, int fault_rank) {
  const int rank = mpi.worldRank();
  const auto frozen = core::loadFrozenConfigFromString(
      configText(mpi.worldSize()), "test_migration_failure_boundaries_mpi");
  auto state = makeState(rank);
  core::HierarchicalTimeBinScheduler particle_scheduler(0U);
  particle_scheduler.reset(static_cast<std::uint32_t>(state.particles.size()), 0U, 0U);
  core::HierarchicalTimeBinScheduler gas_scheduler(0U);
  gas_scheduler.reset(0U, 0U, 0U);
  core::ProfilerSession profiler(true);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 30U});
  governor.setBaselineOwnedBytes(transactionBaseline(state, particle_scheduler, gas_scheduler));
  const wf::RuntimeServices services{.mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
  const cosmosim::workflows::internal::MigrationBalanceRuntime runtime(frozen.config, services);
  const std::vector<std::uint64_t> expected(state.particle_sidecar.particle_id.begin(),
                                            state.particle_sidecar.particle_id.end());
  const std::uint64_t global_count_before = mpi.allreduceSumUint64(state.particles.size());
  const std::uint64_t global_id_sum_before = mpi.allreduceSumUint64(idSum(state));
  const std::vector<std::uint32_t> active;
  const par::DecompositionRuntimeMeasurements measurements;

  const Snapshot before = snapshot(state, governor);
  const std::string fault = phase + ":" + std::to_string(fault_rank);
  setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
  bool rejected = false;
  try {
    (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, measurements, active, expected, 1U, 1.0);
  } catch (const std::exception&) {
    rejected = true;
  }
  unsetenv("COSMOSIM_MPI_TEST_FAULT");
  // Reaching this reduction at all on every rank is the deadlock check.
  require(mpi.allreduceMinUint64(rejected ? 1U : 0U) == 1U,
          "rank-matched rejection for fault " + fault + " (every rank threw)", rank);
  const Snapshot after = snapshot(state, governor);
  const auto gov = governor.snapshot();
  const bool unchanged = after.ids == before.ids && after.particle_generation == before.particle_generation &&
      after.cell_generation == before.cell_generation && after.baseline == before.baseline &&
      gov.committed_bytes == 0U && gov.reserved_bytes == 0U &&
      particle_scheduler.elementCount() == state.particles.size();
  require(mpi.allreduceMaxUint64(unchanged ? 0U : 1U) == 0U,
          "rejected control phase " + fault + " preserved state, scheduler, generations and leases", rank);

  // Same runtime retries without the fault.
  bool retried = false;
  try {
    (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, measurements, active, expected, 2U, 1.0);
    retried = true;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << rank << "] retry failed: " << error.what() << "\n";
  }
  require(mpi.allreduceMinUint64(retried ? 1U : 0U) == 1U, "same-runtime retry after " + fault, rank);
  const bool identity = mpi.allreduceSumUint64(state.particles.size()) == global_count_before &&
      mpi.allreduceSumUint64(idSum(state)) == global_id_sum_before &&
      particle_scheduler.elementCount() == state.particles.size() &&
      governor.snapshot().committed_bytes == 0U && governor.snapshot().reserved_bytes == 0U;
  require(mpi.allreduceMaxUint64(identity ? 0U : 1U) == 0U,
          "retry preserved global identity, scheduler population and released leases", rank);
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  (void)argc;
  (void)argv;
#endif
  {
    const par::MpiContext mpi;
    const int size = std::max(1, mpi.worldSize());
    if (size >= 2) {
      runFaultCase(mpi, "migration_control_local_sizing", size - 1);
      runFaultCase(mpi, "migration_control_local_sizing", 0);
      runFaultCase(mpi, "migration_control_after_exchange", size - 1);
      runFaultCase(mpi, "migration_control_after_exchange", 0);
    } else {
      std::cerr << "test_migration_failure_boundaries_mpi requires >= 2 ranks; nothing run\n";
    }
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
