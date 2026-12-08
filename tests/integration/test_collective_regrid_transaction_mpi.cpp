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
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/collective_regrid_transaction.hpp"

namespace {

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
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
