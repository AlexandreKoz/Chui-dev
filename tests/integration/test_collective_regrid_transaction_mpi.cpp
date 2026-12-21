// Continuation v02 (A03-05 / A04-08) regression, NOT RUN: collective
// all-or-nothing regrid transaction on 1, 2 and 4 ranks with a REAL
// MemoryGovernor and non-uniform per-rank state.
//  * accept on every rank: mutations are kept, the pre-image lease is gone,
//    the governor baseline equals the measured state capacity;
//  * rejection by ONE rank during apply after other ranks mutated (including
//    a rank with ZERO operations): every rank's lanes are restored bitwise,
//    the process baseline is re-measured, after_restore ran on every rank;
//  * rejection in the FINAL acceptance stage (tiling proof / controller
//    state) after a successful apply on all ranks: same restoration;
//  * pre-image admission refused by a tiny governor on one rank: nothing is
//    mutated anywhere;
//  * repeat after a rollback succeeds (no leaked lease, no stale baseline).
//  * pass 09: controller sidecars (present/absent, changed length) restored
//    on every rank after a peer published; all-no-op controller-only
//    publication; asymmetric controller snapshot headroom.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/collective_regrid_transaction.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace par = cosmosim::parallel;
namespace wi = cosmosim::workflows::internal;

int g_failures = 0;
void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

std::uint64_t baseline(const core::SimulationState& state) {
  return core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
}

// Rank r owns 8 * (r + 1) cells (non-uniform), rank `size - 1` owns none
// when size > 1 (zero-work rank).
core::SimulationState makeState(int rank, int size) {
  core::SimulationState state;
  const std::size_t cells = (size > 1 && rank == size - 1) ? 0U : 8U * static_cast<std::size_t>(rank + 1);
  state.resizeCells(cells);
  for (std::size_t c = 0; c < cells; ++c) {
    state.cells.mass_code[c] = 1.0 + 0.1 * static_cast<double>(c) + static_cast<double>(rank);
    state.gas_cells.density_code[c] = 2.0 + static_cast<double>(c);
  }
  return state;
}

void mutate(core::SimulationState& state) {
  const std::size_t n = state.cells.size();
  state.resizeCells(n + 8U);  // "refine": more rows
  for (std::size_t c = 0; c < state.cells.size(); ++c) state.cells.mass_code[c] = -1.0;
}

bool sameCells(const core::SimulationState& a, const core::SimulationState& b) {
  return a.cells.size() == b.cells.size() && a.cells.mass_code == b.cells.mass_code &&
         a.gas_cells.density_code == b.gas_cells.density_code;
}

void runCase(const par::MpiContext& mpi, const std::string& name, int failing_rank, int failing_stage) {
  const int rank = mpi.worldRank();
  const int size = std::max(1, mpi.worldSize());
  core::SimulationState state = makeState(rank, size);
  const core::SimulationState original = state;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(baseline(state));
  const bool has_ops = state.cells.size() > 0U;
  int restored_hook = 0;
  bool threw = false;
  try {
    wi::runCollectiveRegridTransaction(
        state, mpi, &governor, has_ops,
        wi::CollectiveRegridHooks{
            .apply =
                [&]() {
                  if (has_ops) mutate(state);
                  if (failing_stage == 1 && rank == failing_rank) throw std::runtime_error("injected apply failure");
                },
            .accept =
                [&]() {
                  if (failing_stage == 2 && rank == failing_rank) throw std::runtime_error("injected proof failure");
                },
            .after_restore = [&]() { ++restored_hook; }});
  } catch (const std::exception&) {
    threw = true;
  }
  const core::MemoryGovernorSnapshot snap = governor.snapshot();
  if (failing_stage == 0) {
    require(!threw, name + ": accepted plan must not throw", rank);
    require(!has_ops || state.cells.size() == original.cells.size() + 8U, name + ": mutation kept", rank);
    require(snap.reserved_bytes == 0U && snap.committed_bytes == 0U, name + ": pre-image lease released", rank);
  } else {
    require(threw, name + ": rejection rethrown on every rank", rank);
    require(sameCells(state, original), name + ": lanes restored bitwise", rank);
    require(!has_ops || restored_hook == 1, name + ": after_restore ran", rank);
    require(snap.baseline_owned_bytes == baseline(state), name + ": baseline re-measured", rank);
    require(snap.reserved_bytes == 0U && snap.committed_bytes == 0U, name + ": no leaked lease", rank);
    // Repeat after rollback succeeds.
    bool again_threw = false;
    try {
      wi::runCollectiveRegridTransaction(state, mpi, &governor, has_ops,
                                         wi::CollectiveRegridHooks{.apply = [&]() { if (has_ops) mutate(state); },
                                                                   .accept = {}, .after_restore = {}});
    } catch (const std::exception&) {
      again_threw = true;
    }
    require(!again_threw, name + ": repeat after rollback", rank);
  }
}

void runAdmissionRefusal(const par::MpiContext& mpi) {
  const int rank = mpi.worldRank();
  const int size = std::max(1, mpi.worldSize());
  core::SimulationState state = makeState(rank, size);
  const core::SimulationState original = state;
  // Rank 0 cannot admit its pre-image (limit = live state only).
  const std::uint64_t live = baseline(state);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = rank == 0 ? live + 1U : 0U});
  governor.setBaselineOwnedBytes(live);
  bool applied = false;
  bool threw = false;
  try {
    wi::runCollectiveRegridTransaction(state, mpi, &governor, state.cells.size() > 0U,
                                       wi::CollectiveRegridHooks{.apply = [&]() { applied = true; mutate(state); },
                                                                 .accept = {}, .after_restore = {}});
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw && !applied && sameCells(state, original), "admission refusal: nothing mutated anywhere", rank);
}

// Pass 09 (M08-02/M08-03) controller-sidecar cases. Even ranks start WITH a
// controller block, odd ranks without (absent sidecar). accept() publishes a
// LONGER payload on every rank; the injected rank throws AFTER publishing, so
// peers have already published when the rejection is agreed.
constexpr const char* k_controller = "pass09_test_controller";

core::ModuleSidecarBlock controllerBlock(std::size_t bytes, std::byte fill) {
  core::ModuleSidecarBlock block{};
  block.module_name = k_controller;
  block.payload.assign(bytes, fill);
  return block;
}

void runControllerCase(const par::MpiContext& mpi, const std::string& name, int failing_rank,
                       bool has_ops_everywhere) {
  const int rank = mpi.worldRank();
  const int size = std::max(1, mpi.worldSize());
  core::SimulationState state = makeState(rank, size);
  if (rank % 2 == 0) state.sidecars.upsert(controllerBlock(24U, std::byte{0x11}));
  const core::SimulationState original = state;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(baseline(state));
  const bool has_ops = has_ops_everywhere && state.cells.size() > 0U;
  bool threw = false;
  try {
    wi::runCollectiveRegridTransaction(
        state, mpi, &governor, has_ops,
        wi::CollectiveRegridHooks{
            .apply = [&]() { if (has_ops) mutate(state); },
            .accept =
                [&]() {
                  state.sidecars.upsert(controllerBlock(4096U, std::byte{0x22}));  // changed length
                  if (rank == failing_rank) throw std::runtime_error("injected publication failure");
                },
            .after_restore = {},
            .controller_sidecars = {k_controller}});
  } catch (const std::exception&) {
    threw = true;
  }
  const core::ModuleSidecarBlock* block = state.sidecars.find(k_controller);
  const core::MemoryGovernorSnapshot snap = governor.snapshot();
  if (failing_rank < 0) {
    require(!threw, name + ": accepted", rank);
    require(block != nullptr && block->payload.size() == 4096U, name + ": published everywhere", rank);
  } else {
    require(threw, name + ": rejection on every rank", rank);
    if (rank % 2 == 0) {
      require(block != nullptr && block->payload.size() == 24U && block->payload[0] == std::byte{0x11},
              name + ": previous block restored", rank);
    } else {
      require(block == nullptr, name + ": previously absent block erased", rank);
    }
    require(sameCells(state, original), name + ": lanes restored", rank);
  }
  // Final reconciliation AFTER controller restoration (or publication).
  // (An accepted case with cell mutations has no gas owner reconciling the
  // synthetic growth, so the exact check applies to rejections and to the
  // controller-only publication.)
  if (failing_rank >= 0 || !has_ops) {
    require(snap.baseline_owned_bytes == baseline(state), name + ": baseline equals measured state", rank);
  }
  require(snap.reserved_bytes == 0U && snap.committed_bytes == 0U, name + ": no leaked lease", rank);
}

// Asymmetric headroom: one rank cannot lease the controller snapshot; no rank
// may publish.
void runControllerAdmissionRefusal(const par::MpiContext& mpi) {
  const int rank = mpi.worldRank();
  const int size = std::max(1, mpi.worldSize());
  core::SimulationState state = makeState(rank, size);
  state.sidecars.upsert(controllerBlock(64U, std::byte{0x33}));
  const std::uint64_t live = baseline(state);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = rank == size - 1 ? live + 1U : 0U});
  governor.setBaselineOwnedBytes(live);
  bool published = false;
  bool threw = false;
  try {
    wi::runCollectiveRegridTransaction(
        state, mpi, &governor, false,
        wi::CollectiveRegridHooks{.apply = {},
                                  .accept = [&]() { published = true; },
                                  .after_restore = {},
                                  .controller_sidecars = {k_controller}});
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw && !published, "controller admission refusal: nothing published anywhere", rank);
}

// This is the same isolated candidate and final-accounting seam invoked
// by HydroAmrRuntime. Only rank 0 has local work. The V02-style block is
// replaced on every rank, including ranks with no cells.
void runCandidateRegridCase(const par::MpiContext& mpi) {
  const int rank = mpi.worldRank();
  auto state = makeState(rank, mpi.worldSize());
  state.sidecars.upsert(controllerBlock(16U, std::byte{0x09}));
  const auto initial = state;
  const auto original_generation = state.cellIndexGeneration();
  const auto initial_bytes = baseline(state);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1U << 20U});
  governor.setBaselineOwnedBytes(initial_bytes);
  const auto application = [&](core::SimulationState& candidate) {
    if (rank == 0 && !candidate.cells.mass_code.empty()) candidate.cells.mass_code[0] += 1.0;
    if (!sameCells(state, initial)) throw std::runtime_error("authority was mutated during candidate apply");
  };
  const auto controller = [&](core::SimulationState& candidate) {
    candidate.sidecars.upsert(controllerBlock(128U, std::byte{0x42}));
  };
  const std::array stages{wi::CandidateRegridStage("candidate apply", application)};
  const wi::CandidateRegridStage controller_stage("candidate controller", controller);
  const std::string fault = "regrid_final_accounting:" + std::to_string(mpi.worldSize() - 1);
  setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
  bool refused = false;
  try {
    wi::runCandidateRegridTransaction(state, mpi, &governor, true, stages, controller_stage, k_controller);
  } catch (const std::exception&) {
    refused = true;
  }
  unsetenv("COSMOSIM_MPI_TEST_FAULT");
  const auto* original_block = state.sidecars.find(k_controller);
  const bool unchanged = refused && sameCells(state, initial) && original_block != nullptr &&
      original_block->payload.size() == 16U && state.cellIndexGeneration() == original_generation &&
      governor.snapshot().accounted_bytes == initial_bytes;
  require(mpi.allreduceMaxUint64(unchanged ? 0U : 1U) == 0U,
          "final accounting refusal after candidate construction preserved live state", rank);

  wi::runCandidateRegridTransaction(state, mpi, &governor, true, stages, controller_stage, k_controller);
  const auto* accepted = state.sidecars.find(k_controller);
  const bool published = accepted != nullptr && accepted->payload.size() == 128U &&
      (rank != 0 || state.cells.mass_code[0] == initial.cells.mass_code[0] + 1.0) &&
      governor.snapshot().accounted_bytes == baseline(state);
  require(mpi.allreduceMaxUint64(published ? 0U : 1U) == 0U, "same-runtime candidate retry", rank);
}


// Pass 17A1 (M16-05/M16-06): a controller block that does NOT yet exist is
// inserted through the live registry's prepare(), which may grow the live
// bucket table before agreement. A peer-agreed rejection at final accounting
// keeps that grown table (it is retained heap): the governor baseline must
// equal the measured report (which now includes the registry structure), no
// lease may survive, the block must be absent and the lanes untouched. The
// same runtime then retries and publishes. Also checks the borrowed growth
// lease was unpinned (a pinned lease would terminate on release).
void runControllerInsertionGrowthCase(const par::MpiContext& mpi) {
  const int rank = mpi.worldRank();
  auto state = makeState(rank, mpi.worldSize());
  const auto initial = state;
  const auto original_generation = state.cellIndexGeneration();
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1U << 22U});
  governor.setBaselineOwnedBytes(baseline(state));
  const auto application = [&](core::SimulationState& candidate) {
    if (!candidate.cells.mass_code.empty()) candidate.cells.mass_code[0] += 2.0;
  };
  const auto controller = [&](core::SimulationState& candidate) {
    candidate.sidecars.upsert(controllerBlock(96U, std::byte{0x17}));
  };
  const std::array stages{wi::CandidateRegridStage("insertion apply", application)};
  const wi::CandidateRegridStage controller_stage("insertion controller", controller);
  const std::string fault = "regrid_final_accounting:" + std::to_string(std::max(1, mpi.worldSize()) - 1);
  setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
  bool refused = false;
  try {
    wi::runCandidateRegridTransaction(state, mpi, &governor, true, stages, controller_stage, k_controller);
  } catch (const std::exception&) {
    refused = true;
  }
  unsetenv("COSMOSIM_MPI_TEST_FAULT");
  const auto snap = governor.snapshot();
  const bool rolled_back = refused && sameCells(state, initial) && state.sidecars.find(k_controller) == nullptr &&
      state.cellIndexGeneration() == original_generation && snap.baseline_owned_bytes == baseline(state) &&
      snap.committed_bytes == 0U && snap.reserved_bytes == 0U;
  require(mpi.allreduceMaxUint64(rolled_back ? 0U : 1U) == 0U,
          "rejected controller insertion kept truthful baseline incl. retained registry growth", rank);

  wi::runCandidateRegridTransaction(state, mpi, &governor, true, stages, controller_stage, k_controller);
  const auto* block = state.sidecars.find(k_controller);
  const auto after = governor.snapshot();
  const bool published = block != nullptr && block->payload.size() == 96U &&
      (state.cells.mass_code.empty() || state.cells.mass_code[0] == initial.cells.mass_code[0] + 2.0) &&
      after.baseline_owned_bytes == baseline(state) && after.committed_bytes == 0U && after.reserved_bytes == 0U;
  require(mpi.allreduceMaxUint64(published ? 0U : 1U) == 0U,
          "same-runtime controller insertion retry published with exact baseline", rank);
}

#if COSMOSIM_ENABLE_HDF5
// Two root leaves on separate ranks. Refine the right leaf first so the
// second regrid must consume fine-side authority from a remote rank. The
// four-rank case also has two idle ranks throughout.
void runMagnetizedRegridCase(const par::MpiContext& mpi) {
  const auto rank = mpi.worldRank();
  constexpr std::size_t nx = 64U, ny = 32U, nz = 32U;
  constexpr auto cells = nx * ny * nz;
  constexpr double gamma = 5.0 / 3.0;
  auto config = core::makeUnvalidatedSimulationConfigForTests();
  config.mhd.enabled = true;
  config.mhd.io.initial_field_seed = core::MhdInitialFieldSeedConfigMode::kUniform;
  config.mhd.io.initial_field_uniform_b_x_comoving = 0.125;
  config.numerics.global_step_max_retries = 1;
  config.numerics.hierarchical_max_rung = 0;
  core::SimulationState state;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 3ULL << 30U});
  std::optional<wi::MhdRuntimeBridge> bridge;
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {2.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  std::exception_ptr failure;
  try {
    if (rank < 2) {
      state.resizeCells(cells);
      state.resizePatches(1U);
      const auto root_id = static_cast<std::uint64_t>(rank + 1);
      amr::writePatchDescriptorToStateRow(state, 0U,
          amr::PatchDescriptor{.patch_id = root_id, .parent_patch_id = 0U, .level = 0U,
            .morton_key = root_id, .origin_comov = {static_cast<double>(rank), 0.0, 0.0},
            .extent_comov = {1.0, 1.0, 1.0}, .cell_dims = {nx, ny, nz}});
      state.patches.first_cell[0] = 0U;
      state.patches.cell_count[0] = cells;
      state.patches.owning_rank[0] = rank;
      std::vector<core::GasCellIdentityRecord> ids;
      ids.reserve(cells);
      for (std::uint32_t row = 0U; row < cells; ++row) {
        const auto id = root_id * cells + row;
        const auto i = row % nx;
        const auto j = (row / nx) % ny;
        const auto k = row / (nx * ny);
        const double rho = 1.0 + 0.001 * static_cast<double>(rank) + 0.0001 * static_cast<double>(i);
        state.cells.center_x_comoving[row] = rank + (static_cast<double>(i) + 0.5) / nx;
        state.cells.center_y_comoving[row] = (static_cast<double>(j) + 0.5) / ny;
        state.cells.center_z_comoving[row] = (static_cast<double>(k) + 0.5) / nz;
        state.cells.patch_index[row] = 0U;
        state.cells.mass_code[row] = rho / cells;
        state.gas_cells.gas_cell_id[row] = id;
        state.gas_cells.density_code[row] = rho;
        state.gas_cells.pressure_code[row] = 1.0;
        state.gas_cells.internal_energy_code[row] = 1.0 / ((gamma - 1.0) * rho);
        state.gas_cells.sound_speed_code[row] = std::sqrt(gamma / rho);
        ids.push_back({.gas_cell_id = id, .parent_particle_id = std::nullopt,
                       .owning_patch_id = root_id, .local_cell_row = row});
      }
      state.gas_cell_identity.assign(std::move(ids));
    }
    governor.setBaselineOwnedBytes(baseline(state));
    bridge.emplace(config, mpi, &governor, core::UnitSystem{});
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "magnetized regrid fixture setup");
  bridge->ensureMagneticState(state, core::IntegratorState{}, domain, true);

  failure = nullptr;
  try {
    if (rank == 1) state.magnetic_faces.coefficient_table_sha256.push_back('x');
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "fixture provider mismatch setup");
  bool wrong_provider_refused = false;
  try {
    (void)wi::agreeMagneticMigrationIdentity(state, config, mpi);
  } catch (const std::exception&) {
    wrong_provider_refused = true;
  }
  if (rank == 1) state.magnetic_faces.coefficient_table_sha256.pop_back();
  require(mpi.allreduceMaxUint64(wrong_provider_refused ? 0U : 1U) == 0U,
          "exact migration provider disagreement rejected by every rank", rank);

  const auto attempt = [&](int owner, const char* fault) {
    amr::ProductionAmrRegridPlan plan{};
    amr::ProductionAmrRegridIdWindow window{};
    failure = nullptr;
    try {
      if (rank == owner) {
        plan.operations.push_back({.kind = amr::AmrRegridOperationKind::kRefine,
            .patch = amr::patchDescriptorFromStateRow(state, 0U),
            .new_patch_ids = 8U, .new_gas_cell_ids = 8U * cells});
        plan.required_patch_ids = 8U;
        plan.required_gas_cell_ids = 8U * cells;
        window = {100U + 8U * static_cast<std::uint64_t>(owner), 8U,
            (16U + 8U * static_cast<std::uint64_t>(owner)) * cells, 8U * cells};
      }
    } catch (...) {
      failure = std::current_exception();
    }
    mpi.rethrowCollectivePreparationFailure(failure, "magnetized regrid fixture plan");
    amr::ProductionAmrHydroOptions options{};
    options.adiabatic_index = gamma;
    options.regrid_memory_governor = &governor;
    const auto apply = [&](core::SimulationState& candidate) {
      (void)bridge->applyMagnetizedRegridPlan(candidate, plan, window, options, 1.0);
    };
    const auto validate = [&](core::SimulationState& candidate) {
      bridge->acceptMagnetizedRegrid(candidate, domain);
      wi::validateMagnetizedTopologyConservation(state, candidate, mpi, 1.0, 1.0e-9);
    };
    const auto no_controller = [](core::SimulationState&) {};
    const std::array stages{wi::CandidateRegridStage("fixture constrained apply", apply),
                            wi::CandidateRegridStage("fixture shared faces and conservation", validate)};
    const auto previous = bridge->checkpointRegridBinding();
    if (fault != nullptr) setenv("COSMOSIM_MPI_TEST_FAULT", fault, 1);
    bool rejected = false;
    try {
      wi::runCandidateRegridTransaction(state, mpi, &governor, true, stages,
          wi::CandidateRegridStage("unused controller", no_controller), {});
    } catch (const std::exception& e) {
      if (fault == nullptr) std::cerr << "[rank " << rank << "] " << e.what() << '\n';
      bridge->discardRegridBinding(previous);
      rejected = true;
    }
    if (fault != nullptr) unsetenv("COSMOSIM_MPI_TEST_FAULT");
    bridge->invalidateHierarchyBinding();
    return rejected;
  };

  const bool first_rejected = attempt(1, nullptr);
  const bool first_good = !first_rejected && state.patches.size() == (rank == 1 ? 8U : (rank == 0 ? 1U : 0U));
  if (mpi.allreduceMaxUint64(first_good ? 0U : 1U) != 0U) {
    require(false, "initial regrid prepared remote fine-side authority", rank);
    return;
  }

  setenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES", "4096", 1);
  const auto before = governor.snapshot().baseline_owned_bytes;
  const auto generation = state.cellIndexGeneration();
  const auto epoch = bridge->hierarchyEpoch();
  const auto* face_data = state.magnetic_faces.face_flux_x_comoving.data();
  const bool rejected = attempt(0, "regrid_reply_late:0");
  const bool preserved = rejected && governor.snapshot().baseline_owned_bytes == before &&
      governor.snapshot().reserved_bytes == 0U && state.cellIndexGeneration() == generation &&
      bridge->hierarchyEpoch() == epoch && state.magnetic_faces.face_flux_x_comoving.data() == face_data;
  require(mpi.allreduceMaxUint64(preserved ? 0U : 1U) == 0U,
          "second authority chunk failure preserved canonical allocation, generation and baseline", rank);
  const bool retry_rejected = attempt(0, nullptr);
  unsetenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES");
  const bool retried = !retry_rejected && state.patches.size() == (rank < 2 ? 8U : 0U) &&
      governor.snapshot().baseline_owned_bytes == baseline(state) && governor.snapshot().reserved_bytes == 0U;
  require(mpi.allreduceMaxUint64(retried ? 0U : 1U) == 0U,
          "same bridge retried remote authority and passed candidate conservation and divergence", rank);
}

#endif  // COSMOSIM_ENABLE_HDF5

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
    runCase(mpi, "accept", -1, 0);
    runCase(mpi, "apply rejection on rank 0", 0, 1);
    runCase(mpi, "apply rejection on the zero-work rank", size - 1, 1);
    runCase(mpi, "final-proof rejection", size > 1 ? 1 : 0, 2);
    runAdmissionRefusal(mpi);
    runControllerCase(mpi, "controller accept", -1, false);
    runControllerCase(mpi, "controller rejection after peer publication", size > 1 ? 1 : 0, true);
    runControllerCase(mpi, "all-no-op controller rejection", 0, false);
    runControllerCase(mpi, "zero-work-rank controller rejection", size - 1, true);
    runControllerAdmissionRefusal(mpi);
    runCandidateRegridCase(mpi);
    runControllerInsertionGrowthCase(mpi);
#if COSMOSIM_ENABLE_HDF5
    if (size >= 2) runMagnetizedRegridCase(mpi);
#endif
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
