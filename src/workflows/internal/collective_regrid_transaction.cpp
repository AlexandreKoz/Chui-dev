// Collective regrid transaction (corrective pass 04 A03-05, continuation
// A04-08). Source only: NOT_RUN / NOT_QUALIFIED.

#include "workflows/internal/collective_regrid_transaction.hpp"

#include <string>
#include <cstring>
#include <array>
#include <algorithm>
#include <exception>
#include <stdexcept>

#include "cosmosim/amr/amr_sidecar_host_remap.hpp"
#include "cosmosim/core/adaptive_resource_control.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "parallel/internal/distributed_memory_support.hpp"

namespace cosmosim::workflows::internal {

namespace {
// Pass 17A1 / 18C1 (M16-06, R18-02): admitted non-registry heap work of the
// controller stage (the block's name and payload). The record is bounded by
// CandidateRegridRecordStage's fixed buffer, which is a stack array.
constexpr std::uint64_t k_controller_record_work_bound_bytes = 16U * 1024U;
static_assert(CandidateRegridRecordStage::k_capacity_bytes + sizeof(core::ModuleSidecarBlock) + 256U <=
                  k_controller_record_work_bound_bytes,
              "the controller record must fit the admitted controller work bound");
static_assert(core::k_v02_control_record_capacity_bytes <= CandidateRegridRecordStage::k_capacity_bytes,
              "the V02 controller record must fit the controller stage buffer");
}  // namespace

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
  m_black_hole_hosts = state.black_holes.host_cell_index;
  m_tracer_hosts = state.tracers.host_cell_index;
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
  state.black_holes.host_cell_index = std::move(m_black_hole_hosts);
  state.tracers.host_cell_index = std::move(m_tracer_hosts);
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
  m_black_hole_hosts = {};
  m_tracer_hosts = {};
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
  // Pass 18C1 (R18-01): a broken communicator is terminal. Neither the vote
  // nor the rollback agreement below may run on it; the typed fault ends the
  // run and the partially applied state is never published or reused.
  if (parallel::isMpiCommunicatorFault(failure)) std::rethrow_exception(failure);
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
    // Pass 17A1: registry structure (buckets/nodes) is report-accounted.
    controllers_before = ControllerSidecarSnapshot::liveOwnedBytes(state, hooks.controller_sidecars) +
        state.sidecars.structuralOwnedBytes();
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
          ControllerSidecarSnapshot::liveOwnedBytes(state, hooks.controller_sidecars) +
          state.sidecars.structuralOwnedBytes();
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
    const CandidateRegridRecordStage& controller, std::string_view controller_name,
    const CandidateRegridNextStepBytes& next_step_bytes) {
  // Declaration order is the lifetime proof (destroyed in reverse): every
  // lease outlives the storage it admits, and the publication token (which
  // owns the controller lease once prepared) outlives the candidate and the
  // prepared controller block.
  core::MemoryReservation clone_lease;
  core::MemoryReservation controller_lease;
  core::MemoryReservation host_lease;  // outlives the remap it admits
  amr::SidecarHostRemap host_remap;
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
      std::uint64_t publish_structure = 0U;
      // The candidate holds no particles: black-hole/tracer host rows are
      // planned here, against its final cells, and published with them.
      if (topology_work) {
        if (const std::uint64_t bytes = amr::sidecarHostRemapScratchBytes(state);
            bytes != 0U && governor != nullptr) {
          host_lease = governor->reserve(core::MemoryClass::kPhaseResident, bytes,
                                         "hydro.amr_regrid.sidecar_host_remap");
          host_lease.commit();
        }
        host_remap = amr::planSidecarHostRemap(state, *candidate);
      }
      if (!controller_name.empty()) {
        // Pass 18C1 (R18-02): every controller-stage byte is admitted BEFORE
        // it is allocated, and the live registry is never grown before the
        // final vote:
        //  * the lease covers the record's name and payload and the live
        //    registry's insertion bound;
        //  * the controller only writes into a fixed stack buffer, so it has
        //    no storage of its own to admit;
        //  * prepare(block, admitted) builds a PRIVATE replacement table
        //    under an enforced limit; the live table changes only in the
        //    noexcept publish() after global acceptance.
        // A rejection anywhere therefore discards private storage only and
        // the live registry keeps its exact pre-transaction bytes.
        const std::uint64_t live_insertion_bound =
            state.sidecars.insertionStructuralBoundBytes(controller_name);
        const std::uint64_t envelope = core::checkedMemoryBytesAdd(
            k_controller_record_work_bound_bytes, live_insertion_bound, "regrid controller envelope");
        if (governor != nullptr) {
          controller_lease = governor->reserve(core::MemoryClass::kPhaseResident,
              envelope, "hydro.amr_regrid.controller_candidate");
          controller_lease.commit();
        }
        std::array<char, CandidateRegridRecordStage::k_capacity_bytes> text{};
        const std::size_t length = controller(std::span<char>(text));
        parallel::internal::injectMpiTestFault(mpi, "regrid_controller_record");
        if (length > text.size()) {
          throw core::MemoryAdmissionError("regrid controller record exceeds its admitted work envelope");
        }
        std::optional<core::ModuleSidecarBlock> record(std::in_place);
        record->module_name = std::string(controller_name);
        record->schema_version = controller.schemaVersion();
        record->payload.resize(length);
        std::memcpy(record->payload.data(), text.data(), length);
        if (state.sidecars.structuralAdmissionBytes(*record) > live_insertion_bound) {
          throw core::MemoryAdmissionError(
              "regrid controller record needs registry structure beyond its admitted bound");
        }
        if (const auto* old = state.sidecars.find(controller_name); old != nullptr) {
          old_controller = core::checkedMemoryBytesAdd(old->payload.capacity(),
              core::ownedCapacityBytesForContainer(old->particle_id_by_row), "old controller bytes");
        }
        const std::uint64_t live_structure_before = state.sidecars.structuralOwnedBytes();
        controller_block.emplace(state.sidecars.prepare(std::move(*record), live_insertion_bound));
        parallel::internal::injectMpiTestFault(mpi, "regrid_registry_prepare");
        // Invariant (verification, not admission): the live structure is
        // untouched by prepare().
        state.sidecars.checkPreparedStructuralGrowth(live_structure_before, 0U);
        new_controller = controller_block->ownedPayloadBytes();
        publish_structure = controller_block->structuralBytesOnPublish();
      }
      if (governor != nullptr) {
        const auto live = governor->snapshot().baseline_owned_bytes;
        const auto candidate_bytes = topology_work ? core::amrRegridOwnedBytes(*candidate) : 0U;
        const auto expected_live = core::checkedMemoryBytesAdd(baseline_before, candidate_bytes,
                                                               "regrid capacity reconciliation");
        if (live != expected_live || old_lanes > live || old_controller > live - old_lanes) {
          throw std::logic_error("regrid candidate capacity does not match its retained baseline");
        }
        const auto final_baseline = core::checkedMemoryBytesAdd(
            core::checkedMemoryBytesAdd(live - old_lanes - old_controller, new_controller,
                                        "regrid committed baseline"),
            publish_structure, "regrid committed registry structure");
        // A24: refuse the new mesh while the old state is still authoritative
        // if the next step is known not to fit: its reservations on top of the
        // baseline the regrid leaves exceed the process budget (0 = none).
        if (topology_work && next_step_bytes) {
          const std::uint64_t state_after = core::checkedMemoryBytesAdd(
              core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)) - old_lanes,
              candidate_bytes, "regrid next-step state");
          const std::uint64_t needed = next_step_bytes(*candidate, state_after);
          const std::uint64_t limit = governor->snapshot().hard_limit_bytes;
          if (limit != 0U && (final_baseline > limit || needed > limit - final_baseline)) {
            throw core::MemoryAdmissionError("regrid refused: the regridded run holds " +
                std::to_string(final_baseline) + " bytes, its next step needs at least " + std::to_string(needed) +
                " more, and the process memory budget is " + std::to_string(limit));
          }
        }
        parallel::internal::injectMpiTestFault(mpi, "regrid_final_accounting");
        publication.emplace(governor->prepareBaselineCommit(
            final_baseline, std::move(controller_lease)));
      }
    });

    // Every rank has accepted. These moves dispose of the old lanes and the
    // old registry table before their charge is retired. No callback,
    // allocation, collective or fallible operation occurs here.
    if (topology_work) {
      state.publishAmrRegridCandidate(std::move(*candidate));
      amr::publishSidecarHostRemap(state, host_remap);
    }
    if (controller_block) state.sidecars.publish(*controller_block);
    controller_block.reset();
    candidate.reset();
    if (publication) publication->publish();
  } catch (...) {
    // Private storage first (prepared registry table/node, candidate), then
    // the token (cancelling returns its lease), then the baseline. The live
    // registry was never grown, so the pre-transaction baseline is exact.
    controller_block.reset();
    candidate.reset();
    publication.reset();
    if (baseline_includes_candidate) governor->retireCandidateBaseline(baseline_before);
    throw;
  }
}

}  // namespace cosmosim::workflows::internal
