#pragma once
// Corrective pass 04 (A03-05) / continuation v02 (A04-08): collective
// all-or-nothing production regrid transaction.
//
// Protocol (every rank enters every step; collective verdicts via
// MpiContext::allreduceMaxUint64):
//   1. A rank with local operations captures a governed pre-image of every
//      authoritative lane a regrid may mutate (cells, gas sidecar, identity,
//      patches, magnetic faces, composition, flux registers, temporal
//      boundary history) BEFORE its first operation. Admission failure on
//      any rank refuses the plan before mutation.
//   2. apply(): local application (per-operation transactions inside).
//   3. accept(): final acceptance work that must succeed for the regrid to be
//      published (global leaf-tiling proof, controller-state publication;
//      it must validate before it writes).
//   Continuation v03 (A05-09): EVERY rank (also ranks without local
//   operations) snapshots the named controller sidecar blocks before apply,
//   because accept() publishes them on all ranks; a rejection restores (or
//   erases) them on every rank. Radiation remap is a no-op on ranks whose
//   tiling did not change (remapRadiationAfterRegrid), so a rank without
//   local operations mutates no authoritative lane before acceptance.
//   A failure in 2 or 3 on ANY rank restores the pre-image on every rank
//   (after_restore() then drops derived caches such as the MHD hierarchy
//   binding) and the original or a peer-rejection exception is rethrown on
//   every rank. The pre-image lease is released only after the collective
//   acceptance. On restore the process baseline is reconciled from the
//   MEASURED capacity of the restored lanes.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {

class RegridPreImage {
 public:
  void capture(const core::SimulationState& state, core::MemoryGovernor* governor);
  void restore(core::SimulationState& state, core::MemoryGovernor* governor);
  void release() noexcept;
  [[nodiscard]] bool armed() const noexcept { return m_armed; }

 private:
  bool m_armed = false;
  core::CellSoa m_cells;
  core::GasCellSidecar m_gas_cells;
  core::GasCellIdentityMap m_gas_cell_identity;
  core::PatchSoa m_patches;
  core::MagneticFaceSoa m_magnetic_faces;
  core::GasCompositionSidecar m_gas_composition;
  core::PendingFluxRegisterStore m_pending_flux_registers;
  core::AmrTemporalBoundaryHistoryStore m_amr_temporal_boundary_history;
  core::RadiationMomentSoa m_radiation;  // continuation F03
  std::uint64_t m_process_baseline_before = 0U;
  std::uint64_t m_state_baseline_before = 0U;
  core::MemoryReservation m_reservation;
};

struct CollectiveRegridHooks {
  std::function<void()> apply;
  std::function<void()> accept;
  std::function<void()> after_restore;
  // Module sidecar blocks that accept() may publish on every rank.
  std::vector<std::string> controller_sidecars;
};

// All-rank snapshot of named controller sidecar blocks (A05-09).
class ControllerSidecarSnapshot {
 public:
  void capture(const core::SimulationState& state, const std::vector<std::string>& names,
               core::MemoryGovernor* governor);
  void restore(core::SimulationState& state);

 private:
  std::vector<std::pair<std::string, std::optional<core::ModuleSidecarBlock>>> m_blocks;
  core::MemoryReservation m_reservation;
};

// Returns normally only when every rank applied and accepted the plan.
void runCollectiveRegridTransaction(core::SimulationState& state, const parallel::MpiContext& mpi,
                                    core::MemoryGovernor* governor, bool has_local_operations,
                                    const CollectiveRegridHooks& hooks);

}  // namespace cosmosim::workflows::internal
