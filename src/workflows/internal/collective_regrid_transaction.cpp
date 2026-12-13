// Collective regrid transaction (corrective pass 04 A03-05, continuation
// A04-08). Source only: NOT_RUN / NOT_QUALIFIED.

#include "workflows/internal/collective_regrid_transaction.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>

#include "cosmosim/core/memory_accounting.hpp"
#include "parallel/internal/distributed_memory_support.hpp"

namespace cosmosim::workflows::internal {

void RegridPreImage::capture(const core::SimulationState& state, core::MemoryGovernor* governor) {
  if (governor != nullptr) {
    const std::uint64_t bytes = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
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

void RegridPreImage::restoreLanes(core::SimulationState& state) {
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
}

void RegridPreImage::release() noexcept {
  // Lanes first (members after the lease), then the lease.
  m_cells = core::CellSoa{};
  m_gas_cells = core::GasCellSidecar{};
  m_gas_cell_identity = core::GasCellIdentityMap{};
  m_patches = core::PatchSoa{};
  m_magnetic_faces = core::MagneticFaceSoa{};
  m_gas_composition = core::GasCompositionSidecar{};
  m_pending_flux_registers = core::PendingFluxRegisterStore{};
  m_amr_temporal_boundary_history = core::AmrTemporalBoundaryHistoryStore{};
  m_radiation = core::RadiationMomentSoa{};
  m_armed = false;
  m_reservation.release();
}

std::uint64_t ControllerSidecarSnapshot::liveOwnedBytes(const core::SimulationState& state,
                                                        const std::vector<std::string>& names) noexcept {
  std::uint64_t bytes = 0U;
  for (const std::string& name : names) {
    if (const core::ModuleSidecarBlock* block = state.sidecars.find(name); block != nullptr) {
      // Exactly the quantity collectSimulationMemoryReport accounts for a
      // module block (payload + particle-id rows), so the published delta
      // reconciles the baseline against the same measure.
      bytes += static_cast<std::uint64_t>(block->payload.capacity()) +
          static_cast<std::uint64_t>(block->particle_id_by_row.capacity()) * sizeof(std::uint64_t);
    }
  }
  return bytes;
}

void ControllerSidecarSnapshot::capture(const core::SimulationState& state, const std::vector<std::string>& names,
                                        core::MemoryGovernor* governor) {
  // Full retained capacity of the copies, measured before anything is copied.
  std::uint64_t bytes = core::checkedMemoryBytesAdd(
      0U, static_cast<std::uint64_t>(names.size()) *
              sizeof(std::pair<std::string, std::optional<core::ModuleSidecarBlock>>),
      "controller snapshot");
  for (const std::string& name : names) {
    bytes = core::checkedMemoryBytesAdd(bytes, name.capacity() + 1U, "controller snapshot");
    if (const core::ModuleSidecarBlock* block = state.sidecars.find(name); block != nullptr) {
      bytes = core::checkedMemoryBytesAdd(bytes, core::moduleSidecarBlockOwnedBytes(*block), "controller snapshot");
    }
  }
  if (governor != nullptr && !names.empty()) {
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

void ControllerSidecarSnapshot::release() noexcept {
  decltype(m_blocks)().swap(m_blocks);
  m_reservation.release();
}

namespace {

struct TransactionBaseline {
  bool measured = false;
  std::uint64_t state_before = 0U;
  std::uint64_t process_before = 0U;
};

// Pass 09 (M08-02): the single, final baseline reconciliation after EVERY
// authoritative component was restored on this rank.
void reconcileRestoredBaseline(const core::SimulationState& state, core::MemoryGovernor* governor,
                               const TransactionBaseline& before) {
  if (governor == nullptr || !before.measured) return;
  const std::uint64_t restored = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
  std::uint64_t baseline = before.process_before;
  if (restored >= before.state_before) {
    baseline = core::checkedMemoryBytesAdd(baseline, restored - before.state_before, "regrid rollback baseline");
  } else {
    baseline -= std::min(baseline, before.state_before - restored);
  }
  governor->setBaselineOwnedBytes(baseline);
}

void collectiveStage(core::SimulationState& state, const parallel::MpiContext& mpi, core::MemoryGovernor* governor,
                     RegridPreImage& preimage, ControllerSidecarSnapshot& controllers,
                     const TransactionBaseline& before, const auto& stage,
                     const std::function<void()>& after_restore, const char* phase) {
  std::exception_ptr failure;
  try {
    stage();
  } catch (...) {
    failure = std::current_exception();
  }
  if (mpi.allreduceMaxUint64(failure != nullptr ? 1U : 0U) != 0U) {
    std::exception_ptr restore_failure;
    try {
      preimage.restoreLanes(state);
      controllers.restore(state);  // every rank, also without local operations
      reconcileRestoredBaseline(state, governor, before);
      preimage.releaseLease();
      controllers.release();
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
  TransactionBaseline before;
  std::uint64_t controllers_before = 0U;
  std::exception_ptr failure;
  try {
    if (governor != nullptr) {
      before.state_before = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
      before.process_before = governor->snapshot().baseline_owned_bytes;
      before.measured = true;
    }
    controllers_before = ControllerSidecarSnapshot::liveOwnedBytes(state, hooks.controller_sidecars);
    // Any local operation needs a pre-image: even a single operation can be
    // rejected by a peer rank or by the final tiling proof (A04-08).
    if (has_local_operations) preimage.capture(state, governor);
    controllers.capture(state, hooks.controller_sidecars, governor);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "automatic AMR regrid pre-image admission");
  collectiveStage(state, mpi, governor, preimage, controllers, before, [&]() { if (hooks.apply) hooks.apply(); }, hooks.after_restore,
                  "automatic AMR regrid application");
  // Pass 11 (M10-09): the final controller-capacity baseline is computed
  // and VALIDATED (all checked arithmetic) INSIDE the collectively agreed
  // acceptance stage, after accept() published the controller state. Only
  // the no-throw publication runs after global acceptance.
  std::uint64_t prepared_baseline = 0U;
  bool baseline_prepared = false;
  const auto accept_and_prepare = [&]() {
    if (hooks.accept) hooks.accept();
    if (governor != nullptr) {
      const std::uint64_t controllers_after =
          ControllerSidecarSnapshot::liveOwnedBytes(state, hooks.controller_sidecars);
      const std::uint64_t baseline = governor->snapshot().baseline_owned_bytes;
      prepared_baseline = controllers_after >= controllers_before
          ? core::checkedMemoryBytesAdd(baseline, controllers_after - controllers_before,
                                        "controller sidecar publication")
          : baseline - std::min(baseline, controllers_before - controllers_after);
      governor->validateBaselineOwnedBytes(prepared_baseline);
      baseline_prepared = true;
    }
  };
  collectiveStage(state, mpi, governor, preimage, controllers, before, accept_and_prepare, hooks.after_restore,
                  "automatic AMR regrid acceptance (tiling proof + controller state + final accounting)");
  // Accepted on every rank: no-throw publication, then release the copies
  // (whose leases only decrease committed bytes, so the validated value
  // cannot overflow).
  if (governor != nullptr && baseline_prepared) {
    governor->publishValidatedBaselineOwnedBytes(prepared_baseline);
  }
  preimage.release();
  controllers.release();
}

void runCandidateRegridTransaction(
    core::SimulationState& state, const parallel::MpiContext& mpi,
    core::MemoryGovernor* governor, bool topology_work,
    std::span<const CandidateRegridStage> stages,
    const CandidateRegridStage& controller, std::string_view controller_name) {
  core::MemoryReservation clone_lease;
  core::MemoryReservation controller_lease;
  std::optional<core::PreparedBaselineCommit> publication;
  std::optional<core::SimulationState> candidate;
  std::optional<core::ModuleSidecarRegistry::PreparedBlock> controller_block;
  std::uint64_t baseline_before = 0U;
  std::uint64_t old_lanes = 0U;
  bool baseline_includes_candidate = false;

  const auto stage = [&](std::string_view name, const auto& fn) {
    std::exception_ptr failure;
    try {
      fn();
    } catch (...) {
      failure = std::current_exception();
    }
    mpi.rethrowCollectivePreparationFailure(failure, name);
  };

  try {
    stage("regrid candidate admission", [&]() {
      parallel::internal::injectMpiTestFault(mpi, "regrid_candidate_admission");
      if (governor != nullptr) {
        baseline_before = governor->snapshot().baseline_owned_bytes;
        if (topology_work) {
          old_lanes = core::amrRegridOwnedBytes(state);
          if (old_lanes > baseline_before) {
            throw std::logic_error("regrid candidate admission requires a current live-state baseline");
          }
          clone_lease = governor->reserve(core::MemoryClass::kPhaseResident, old_lanes,
                                         "hydro.amr_regrid.candidate");
        }
      }
    });
    stage("regrid candidate copy", [&]() {
      if (topology_work) candidate.emplace(state.copyAmrRegridCandidate());
      else candidate.emplace();
      if (clone_lease.valid()) {
        const auto copied = core::amrRegridOwnedBytes(*candidate);
        clone_lease.commit();
        auto charge = governor->prepareBaselineCommit(core::checkedMemoryBytesAdd(
            baseline_before, copied, "coexisting regrid candidate"), std::move(clone_lease));
        charge.publish();
        baseline_includes_candidate = true;
      }
    });

    for (const auto& operation : stages) {
      stage(operation.name(), [&]() { operation(*candidate); });
    }

    stage("regrid controller and final baseline preparation", [&]() {
      parallel::internal::injectMpiTestFault(mpi, "regrid_controller_prepare");
      std::uint64_t old_controller = 0U;
      std::uint64_t new_controller = 0U;
      if (!controller_name.empty()) {
        if (governor != nullptr) {
          // One fixed-format V02 record (15 numeric fields), formatter,
          // staged payload, and insertion metadata coexist here.
          constexpr std::uint64_t controller_work_bytes = 16U * 1024U;
          controller_lease = governor->reserve(core::MemoryClass::kPhaseResident,
              controller_work_bytes, "hydro.amr_regrid.controller_candidate");
          controller_lease.commit();
        }
        controller(*candidate);
        const auto* block = candidate->sidecars.find(controller_name);
        if (block == nullptr) throw std::logic_error("regrid controller produced no candidate block");
        if (const auto* old = state.sidecars.find(controller_name); old != nullptr) {
          old_controller = core::checkedMemoryBytesAdd(old->payload.capacity(),
              core::ownedCapacityBytesForContainer(old->particle_id_by_row), "old controller bytes");
        }
        controller_block.emplace(state.sidecars.prepare(*block));
        new_controller = controller_block->ownedPayloadBytes();
      }
      if (governor != nullptr) {
        const auto live = governor->snapshot().baseline_owned_bytes;
        const auto candidate_bytes = topology_work ? core::amrRegridOwnedBytes(*candidate) : 0U;
        if (live != core::checkedMemoryBytesAdd(baseline_before, candidate_bytes,
                                                 "regrid capacity reconciliation") ||
            old_lanes > live || old_controller > live - old_lanes) {
          throw std::logic_error("regrid candidate capacity does not match its retained baseline");
        }
        const auto final_baseline = core::checkedMemoryBytesAdd(live - old_lanes - old_controller,
                                                    new_controller, "regrid committed baseline");
        parallel::internal::injectMpiTestFault(mpi, "regrid_final_accounting");
        publication.emplace(governor->prepareBaselineCommit(
            final_baseline, std::move(controller_lease)));
      }
    });

    // Every rank has accepted. These moves dispose of the old lanes before
    // their node charge is retired. No callback or allocation occurs here.
    if (topology_work) state.publishAmrRegridCandidate(std::move(*candidate));
    if (controller_block) state.sidecars.publish(*controller_block);
    controller_block.reset();
    candidate.reset();
    if (publication) publication->publish();
  } catch (...) {
    controller_block.reset();
    candidate.reset();
    publication.reset();
    if (baseline_includes_candidate) governor->retireCandidateBaseline(baseline_before);
    throw;
  }
}

}  // namespace cosmosim::workflows::internal
