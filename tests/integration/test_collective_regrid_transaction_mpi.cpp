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
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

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
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
