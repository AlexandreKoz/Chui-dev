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
// Pass 18C1 (R18-01, C3) extensions, same production entry points:
//  * fault reachability is asserted (the injected diagnostic must surface);
//  * both representations: compact homogeneous-DMO and the generic legacy
//    in-place path (forced by a run-level module sidecar on every rank),
//    including the bounded stream send/receive faults of the generic path;
//  * post-commit accounting fault on the populated and on an empty rank:
//    the published migration must NOT be reported as rejected, every rank
//    returns, leases are retained conservatively (never uncharged) and a
//    fallback event is recorded;
//  * the recovered state and the retry are compared with an independent
//    fault-free canonical run (exact per-rank ID sets);
//  * startup ownership filtering (MigrationBalanceRuntime::initializeOwnership)
//    of a replicated state: exact partition, pre-mutation faults leave the
//    replicated input untouched, a non-replicated input is refused untouched
//    on every rank, a mid-placement fault is an agreed fail-closed abort.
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

enum class Representation { kCompactDmo, kGeneric };

// A non-particle-indexed run-level module block makes the compact-DMO
// representation ineligible on every rank (generic legacy in-place path).
void addRunLevelSidecar(core::SimulationState& state) {
  core::ModuleSidecarBlock block{};
  block.module_name = "pass18c1_fixture_run_level_marker";
  block.payload.assign(16U, std::byte{0x5c});
  state.sidecars.upsert(std::move(block));
}

// Rank 0 owns 64 dark-matter particles spread along x; peers own nothing.
// `replicated`: every rank holds the same 64 particles (startup input).
core::SimulationState makeState(int rank, Representation representation = Representation::kCompactDmo,
                                bool replicated = false) {
  core::SimulationState state;
  const std::size_t count = (rank == 0 || replicated) ? 64U : 0U;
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
  if (representation == Representation::kGeneric) addRunLevelSidecar(state);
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

std::vector<std::uint64_t> sortedIds(const core::SimulationState& state) {
  std::vector<std::uint64_t> ids(state.particle_sidecar.particle_id.begin(),
                                 state.particle_sidecar.particle_id.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

bool reachedFault(const std::string& message, const std::string& phase) {
  return message.find("test-only injected MPI preparation failure at phase " + phase) != std::string::npos;
}

std::string representationName(Representation representation) {
  return representation == Representation::kCompactDmo ? "compact-DMO" : "generic";
}

// Fault-free canonical migration of the same input on a fresh runtime: the
// exact per-rank ID set every recovered retry must reproduce.
std::vector<std::uint64_t> canonicalMigration(const par::MpiContext& mpi, Representation representation) {
  const auto frozen = core::loadFrozenConfigFromString(
      configText(mpi.worldSize()), "test_migration_failure_boundaries_mpi");
  auto state = makeState(mpi.worldRank(), representation);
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
  (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, par::DecompositionRuntimeMeasurements{},
                          std::vector<std::uint32_t>{}, expected, 2U, 1.0);
  return sortedIds(state);
}

void runFaultCase(const par::MpiContext& mpi, const std::string& phase, int fault_rank,
                  Representation representation = Representation::kCompactDmo) {
  const int rank = mpi.worldRank();
  const std::vector<std::uint64_t> canonical = canonicalMigration(mpi, representation);
  const auto frozen = core::loadFrozenConfigFromString(
      configText(mpi.worldSize()), "test_migration_failure_boundaries_mpi");
  auto state = makeState(rank, representation);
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
  const std::string label = representationName(representation) + " " + phase + ":" + std::to_string(fault_rank);
  const auto* marker = state.sidecars.find("pass18c1_fixture_run_level_marker");
  const std::size_t marker_bytes = marker != nullptr ? marker->payload.size() : 0U;

  const Snapshot before = snapshot(state, governor);
  const std::string fault = phase + ":" + std::to_string(fault_rank);
  setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
  bool rejected = false;
  bool reached = false;
  try {
    (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, measurements, active, expected, 1U, 1.0);
  } catch (const std::exception& error) {
    rejected = true;
    reached = reachedFault(error.what(), phase);
  }
  unsetenv("COSMOSIM_MPI_TEST_FAULT");
  // Reaching this reduction at all on every rank is the deadlock check.
  require(mpi.allreduceMinUint64(rejected ? 1U : 0U) == 1U,
          "rank-matched rejection for fault " + label + " (every rank threw)", rank);
  require(mpi.allreduceMaxUint64(reached ? 1U : 0U) == 1U, "injected fault " + label + " was reached", rank);
  const Snapshot after = snapshot(state, governor);
  const auto gov = governor.snapshot();
  const auto* marker_after = state.sidecars.find("pass18c1_fixture_run_level_marker");
  const bool unchanged = after.ids == before.ids && after.particle_generation == before.particle_generation &&
      after.cell_generation == before.cell_generation && after.baseline == before.baseline &&
      gov.committed_bytes == 0U && gov.reserved_bytes == 0U &&
      particle_scheduler.elementCount() == state.particles.size() &&
      (marker_after != nullptr ? marker_after->payload.size() : 0U) == marker_bytes &&
      gov.baseline_owned_bytes == transactionBaseline(state, particle_scheduler, gas_scheduler);
  require(mpi.allreduceMaxUint64(unchanged ? 0U : 1U) == 0U,
          "rejected phase " + label + " preserved state, scheduler, generations, sidecars and leases", rank);

  // Same runtime retries without the fault.
  bool retried = false;
  try {
    (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, measurements, active, expected, 2U, 1.0);
    retried = true;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << rank << "] retry failed: " << error.what() << "\n";
  }
  require(mpi.allreduceMinUint64(retried ? 1U : 0U) == 1U, "same-runtime retry after " + label, rank);
  const bool identity = mpi.allreduceSumUint64(state.particles.size()) == global_count_before &&
      mpi.allreduceSumUint64(idSum(state)) == global_id_sum_before &&
      particle_scheduler.elementCount() == state.particles.size() &&
      governor.snapshot().committed_bytes == 0U && governor.snapshot().reserved_bytes == 0U;
  require(mpi.allreduceMaxUint64(identity ? 0U : 1U) == 0U,
          "retry preserved global identity, scheduler population and released leases (" + label + ")", rank);
  require(mpi.allreduceMaxUint64(sortedIds(state) == canonical ? 0U : 1U) == 0U,
          "retry reproduced the fault-free canonical ownership exactly (" + label + ")", rank);
  require(mpi.allreduceMaxUint64(profiler.droppedEventCount() == 0U ? 0U : 1U) == 0U,
          "no diagnostic event was dropped (" + label + ")", rank);
}

// Pass 18C1 (R18-01): a fault AFTER publication (post-commit accounting) is
// not a migration failure. Every rank returns normally with the canonical
// ownership; the faulted rank retains its whole transaction lease in the
// baseline (conservative: baseline >= measured, no live lease) and records
// the fallback event; other ranks reconcile exactly.
void runPostCommitAccountingCase(const par::MpiContext& mpi, int fault_rank, Representation representation) {
  const int rank = mpi.worldRank();
  const std::vector<std::uint64_t> canonical = canonicalMigration(mpi, representation);
  const auto frozen = core::loadFrozenConfigFromString(
      configText(mpi.worldSize()), "test_migration_failure_boundaries_mpi");
  auto state = makeState(rank, representation);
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
  const std::string label = representationName(representation) + " migration_postcommit_reconcile:" +
      std::to_string(fault_rank);
  const std::string fault = "migration_postcommit_reconcile:" + std::to_string(fault_rank);
  setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
  bool threw = false;
  try {
    (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, par::DecompositionRuntimeMeasurements{},
                            std::vector<std::uint32_t>{}, expected, 1U, 1.0);
  } catch (const std::exception& error) {
    threw = true;
    std::cerr << "[rank " << rank << "] published migration reported failure: " << error.what() << "\n";
  }
  unsetenv("COSMOSIM_MPI_TEST_FAULT");
  require(mpi.allreduceMaxUint64(threw ? 1U : 0U) == 0U,
          "post-publication fault did not report the published migration as failed (" + label + ")", rank);
  require(mpi.allreduceMaxUint64(sortedIds(state) == canonical ? 0U : 1U) == 0U,
          "published ownership equals the canonical migration (" + label + ")", rank);
  const auto gov = governor.snapshot();
  const std::uint64_t measured = transactionBaseline(state, particle_scheduler, gas_scheduler);
  bool fallback_event = false;
  for (const auto& event : profiler.events()) {
    fallback_event = fallback_event || event.event_kind == "parallel.migration.postcommit_accounting_fallback";
  }
  const bool accounting = gov.committed_bytes == 0U && gov.reserved_bytes == 0U &&
      (rank == fault_rank ? (gov.baseline_owned_bytes >= measured && fallback_event)
                          : (gov.baseline_owned_bytes == measured && !fallback_event));
  require(mpi.allreduceMaxUint64(accounting ? 0U : 1U) == 0U,
          "post-commit accounting: no live lease, faulted rank conservative + event, peers exact (" +
              label + ")", rank);
  // The runtime keeps working afterwards (no stale pin, no pending publication).
  bool again = false;
  try {
    (void)runtime.rebalance(state, particle_scheduler, gas_scheduler, par::DecompositionRuntimeMeasurements{},
                            std::vector<std::uint32_t>{}, expected, 2U, 1.0);
    again = true;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << rank << "] follow-up rebalance failed: " << error.what() << "\n";
  }
  require(mpi.allreduceMinUint64(again ? 1U : 0U) == 1U, "follow-up rebalance after " + label, rank);
  require(mpi.allreduceMaxUint64(governor.snapshot().committed_bytes == 0U ? 0U : 1U) == 0U,
          "follow-up released its leases (" + label + ")", rank);
}

// Pass 18C1 (R18-01): startup ownership filtering of a replicated state.
void runStartupCases(const par::MpiContext& mpi) {
  const int rank = mpi.worldRank();
  const int size = std::max(1, mpi.worldSize());
  const auto frozen = core::loadFrozenConfigFromString(configText(size), "test_migration_failure_boundaries_mpi");
  const auto attempt = [&](core::SimulationState& state, const std::string& fault, std::string& message) {
    core::ProfilerSession profiler(true);
    core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 30U});
    governor.setBaselineOwnedBytes(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
    const wf::RuntimeServices services{.mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
    const cosmosim::workflows::internal::MigrationBalanceRuntime runtime(frozen.config, services);
    if (!fault.empty()) setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
    bool threw = false;
    try {
      runtime.initializeOwnership(state);
    } catch (const std::exception& error) {
      threw = true;
      message = error.what();
    }
    if (!fault.empty()) unsetenv("COSMOSIM_MPI_TEST_FAULT");
    const auto gov = governor.snapshot();
    require(gov.committed_bytes == 0U && gov.reserved_bytes == 0U, "startup leases released", rank);
    return threw;
  };
  const auto replicated = makeState(rank, Representation::kCompactDmo, true);
  const std::vector<std::uint64_t> all_ids = sortedIds(replicated);

  // Success: exact partition (every ID on exactly one rank).
  {
    auto state = replicated;
    std::string message;
    const bool threw = attempt(state, "", message);
    require(mpi.allreduceMaxUint64(threw ? 1U : 0U) == 0U, "replicated startup filtering accepted: " + message, rank);
    const std::uint64_t count = mpi.allreduceSumUint64(state.particles.size());
    const std::uint64_t sum = mpi.allreduceSumUint64(idSum(state));
    std::uint64_t expected_sum = 0U;
    for (const auto id : all_ids) expected_sum += id;
    bool owned_here = true;
    for (std::size_t i = 0; i < state.particles.size(); ++i) {
      owned_here = owned_here && state.particleOwningRank(i) == static_cast<std::uint32_t>(rank);
    }
    require(count == all_ids.size() && sum == expected_sum && owned_here,
            "startup filtering is an exact partition of the replicated input", rank);
  }
  // Pre-mutation faults (planner admission) on the populated rank 0 and on
  // the last rank: agreed rejection, replicated input untouched everywhere.
  for (const int fault_rank : {0, size - 1}) {
    auto state = replicated;
    std::string message;
    const std::string fault = "startup_planner_admission:" + std::to_string(fault_rank);
    const bool threw = attempt(state, fault, message);
    require(mpi.allreduceMinUint64(threw ? 1U : 0U) == 1U, "startup admission fault agreed: " + fault, rank);
    require(mpi.allreduceMaxUint64(reachedFault(message, "startup_planner_admission") ? 1U : 0U) == 1U,
            "startup admission fault reached: " + fault, rank);
    require(mpi.allreduceMaxUint64(sortedIds(state) == all_ids && state.particleIndexGeneration() ==
                                   replicated.particleIndexGeneration() ? 0U : 1U) == 0U,
            "startup admission fault left the replicated input untouched: " + fault, rank);
  }
  // Non-replicated input (one rank lacks a particle): refused on every rank
  // before any mutation.
  {
    auto state = replicated;
    if (rank == size - 1) {
      state.particle_sidecar.particle_id[63] = 999999U;  // diverging identity
    }
    const auto input = sortedIds(state);
    std::string message;
    const bool threw = attempt(state, "", message);
    require(mpi.allreduceMinUint64(threw ? 1U : 0U) == 1U, "non-replicated startup input refused everywhere", rank);
    require(mpi.allreduceMaxUint64(sortedIds(state) == input ? 0U : 1U) == 0U,
            "non-replicated startup input left untouched", rank);
  }
  // Pass 20B (R20-04): the same ID set in a different row order on one rank.
  // Count, sum, sum of squares and xor all agree; only an exact
  // record-for-record comparison can see it.
  {
    auto state = replicated;
    if (rank == size - 1) {
      std::swap(state.particle_sidecar.particle_id[3], state.particle_sidecar.particle_id[7]);
    }
    const std::vector<std::uint64_t> input(state.particle_sidecar.particle_id.begin(),
                                           state.particle_sidecar.particle_id.end());
    std::string message;
    const bool threw = attempt(state, "", message);
    require(mpi.allreduceMinUint64(threw ? 1U : 0U) == 1U, "permuted startup input refused everywhere", rank);
    require(mpi.allreduceMaxUint64(std::equal(input.begin(), input.end(), state.particle_sidecar.particle_id.begin(),
                                              state.particle_sidecar.particle_id.end())
                                       ? 0U : 1U) == 0U,
            "permuted startup input left untouched", rank);
  }
  // Mid-placement fault: agreed fail-closed abort (no rank deadlocks; the
  // partially filtered state is unpublished: the workflow never runs it).
  for (const int fault_rank : {0, size - 1}) {
    auto state = replicated;
    std::string message;
    const std::string fault = "startup_placement_local:" + std::to_string(fault_rank);
    const bool threw = attempt(state, fault, message);
    require(mpi.allreduceMinUint64(threw ? 1U : 0U) == 1U, "startup placement fault agreed: " + fault, rank);
  }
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
      // Pass 18C1 (C3): generic legacy representation.
      for (const int fault_rank : {0, size - 1}) {
        runFaultCase(mpi, "migration_control_local_sizing", fault_rank, Representation::kGeneric);
        runFaultCase(mpi, "migration_control_after_exchange", fault_rank, Representation::kGeneric);
        runFaultCase(mpi, "migration_stream_send", fault_rank, Representation::kGeneric);
        runFaultCase(mpi, "migration_stream_receive", fault_rank, Representation::kGeneric);
        runPostCommitAccountingCase(mpi, fault_rank, Representation::kCompactDmo);
        runPostCommitAccountingCase(mpi, fault_rank, Representation::kGeneric);
      }
      runStartupCases(mpi);
    } else {
      std::cerr << "test_migration_failure_boundaries_mpi requires >= 2 ranks; nothing run\n";
    }
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
