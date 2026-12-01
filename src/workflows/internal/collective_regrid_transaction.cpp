// Collective regrid transaction (corrective pass 04 A03-05, continuation
// A04-08). Source only: NOT_RUN / NOT_QUALIFIED.

#include "workflows/internal/collective_regrid_transaction.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>

#include "cosmosim/core/memory_accounting.hpp"

namespace cosmosim::workflows::internal {

void RegridPreImage::capture(const core::SimulationState& state, core::MemoryGovernor* governor) {
  if (governor != nullptr) {
    const std::uint64_t bytes = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
    m_state_baseline_before = bytes;
    m_process_baseline_before = governor->snapshot().baseline_owned_bytes;
    m_reservation = governor->reserve(core::MemoryClass::kPhaseResident, bytes, "hydro.amr_regrid.collective_preimage");
    m_reservation.commit();
  }
  m_cells = state.cells;
  m_gas_cells = state.gas_cells;
  m_gas_cell_identity = state.gas_cell_identity;
  m_patches = state.patches;
  m_magnetic_faces = state.magnetic_faces;
  m_gas_composition = state.gas_composition;
  m_pending_flux_registers = state.pending_flux_registers;
  m_amr_temporal_boundary_history = state.amr_temporal_boundary_history;
  m_radiation = state.radiation;
  m_armed = true;
}

void RegridPreImage::restore(core::SimulationState& state, core::MemoryGovernor* governor) {
  if (!m_armed) return;
  state.cells = std::move(m_cells);
  state.gas_cells = std::move(m_gas_cells);
  state.gas_cell_identity = std::move(m_gas_cell_identity);
  state.patches = std::move(m_patches);
  state.magnetic_faces = std::move(m_magnetic_faces);
  state.gas_composition = std::move(m_gas_composition);
  state.pending_flux_registers = std::move(m_pending_flux_registers);
  state.amr_temporal_boundary_history = std::move(m_amr_temporal_boundary_history);
  state.radiation = std::move(m_radiation);
  state.bumpCellIndexGeneration();
  m_armed = false;
  if (governor != nullptr && m_reservation.valid()) {
    // Reconcile the ACTUAL retained capacity of the restored lanes (copied
    // vectors need not keep the original capacities).
    const std::uint64_t restored = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
    std::uint64_t baseline = m_process_baseline_before;
    if (restored >= m_state_baseline_before) {
      baseline = core::checkedMemoryBytesAdd(baseline, restored - m_state_baseline_before, "regrid rollback baseline");
    } else {
      baseline -= std::min(baseline, m_state_baseline_before - restored);
    }
    m_reservation.release();
    governor->setBaselineOwnedBytes(baseline);
  }
}

void RegridPreImage::release() noexcept {
  *this = RegridPreImage{};
}

void ControllerSidecarSnapshot::capture(const core::SimulationState& state, const std::vector<std::string>& names,
                                        core::MemoryGovernor* governor) {
  std::uint64_t bytes = 0U;
  for (const std::string& name : names) {
    const core::ModuleSidecarBlock* block = state.sidecars.find(name);
    bytes = core::checkedMemoryBytesAdd(
        bytes, core::checkedMemoryBytesAdd(name.size() + sizeof(core::ModuleSidecarBlock),
                                           block != nullptr ? block->payload.size() : 0U, "controller snapshot"),
        "controller snapshot");
  }
  if (governor != nullptr && bytes > 0U) {
    m_reservation = governor->reserve(core::MemoryClass::kPhaseResident, bytes, "hydro.amr_regrid.controller_snapshot");
    m_reservation.commit();
  }
  m_blocks.reserve(names.size());
  for (const std::string& name : names) {
    const core::ModuleSidecarBlock* block = state.sidecars.find(name);
    m_blocks.emplace_back(name, block != nullptr ? std::optional<core::ModuleSidecarBlock>(*block) : std::nullopt);
  }
}

void ControllerSidecarSnapshot::restore(core::SimulationState& state) {
  for (auto& [name, block] : m_blocks) {
    if (block.has_value()) {
      state.sidecars.upsert(std::move(*block));
    } else {
      state.sidecars.erase(name);
    }
  }
  m_blocks.clear();
}

namespace {

void collectiveStage(core::SimulationState& state, const parallel::MpiContext& mpi, core::MemoryGovernor* governor,
                     RegridPreImage& preimage, ControllerSidecarSnapshot& controllers,
                     const std::function<void()>& stage,
                     const std::function<void()>& after_restore, const char* phase) {
  std::exception_ptr failure;
  try {
    if (stage) stage();
  } catch (...) {
    failure = std::current_exception();
  }
  if (mpi.allreduceMaxUint64(failure != nullptr ? 1U : 0U) != 0U) {
    std::exception_ptr restore_failure;
    try {
      preimage.restore(state, governor);
      controllers.restore(state);  // every rank, also without local operations
      if (after_restore) after_restore();
    } catch (...) {
      restore_failure = std::current_exception();
    }
    mpi.rethrowCollectivePreparationFailure(restore_failure, "automatic AMR regrid collective rollback");
    if (failure == nullptr) {
      failure = std::make_exception_ptr(
          std::runtime_error(std::string("automatic AMR regrid rejected on a peer rank during ") + phase +
                             "; local operations rolled back"));
    }
  }
  mpi.rethrowCollectivePreparationFailure(failure, phase);
}

}  // namespace

void runCollectiveRegridTransaction(core::SimulationState& state, const parallel::MpiContext& mpi,
                                    core::MemoryGovernor* governor, bool has_local_operations,
                                    const CollectiveRegridHooks& hooks) {
  RegridPreImage preimage;
  ControllerSidecarSnapshot controllers;
  std::exception_ptr failure;
  try {
    // Any local operation needs a pre-image: even a single operation can be
    // rejected by a peer rank or by the final tiling proof (A04-08).
    if (has_local_operations) preimage.capture(state, governor);
    controllers.capture(state, hooks.controller_sidecars, governor);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "automatic AMR regrid pre-image admission");
  collectiveStage(state, mpi, governor, preimage, controllers, hooks.apply, hooks.after_restore,
                  "automatic AMR regrid application");
  collectiveStage(state, mpi, governor, preimage, controllers, hooks.accept, hooks.after_restore,
                  "automatic AMR regrid acceptance (tiling proof + controller state)");
  preimage.release();  // accepted on every rank
}

}  // namespace cosmosim::workflows::internal
