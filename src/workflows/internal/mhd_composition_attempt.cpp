#include "workflows/internal/mhd_composition_attempt.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/retained_capacity_transaction.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"

namespace cosmosim::workflows::internal {

void admitCompositionSparseActivation(core::SimulationState& state,
                                      const physics::CompositionFluxAccumulator& flux,
                                      core::MemoryGovernor* governor,
                                      std::string_view owner_label) {
  auto& composition = state.gas_composition;
  if (!composition.sparseStorageEnabled()) return;
  const std::size_t activate = flux.sparseRowsToActivate(state);
  if (activate == 0U) return;
  core::RetainedCapacityTransaction sparse_capacity(
      [&composition] { return composition.ownedCapacityBytes(); });
  composition.planSparseRowCapacity(
      sparse_capacity,
      core::checkedSizeAdd(composition.sparseActiveRowCount(), activate,
                           "transport sparse composition row capacity"));
  sparse_capacity.execute(governor, core::MemoryClass::kCanonicalPersistent, owner_label);
}

std::uint64_t mhdCompositionLimitBytes(std::size_t lanes, std::uint64_t active_cells,
                                       std::uint64_t remote_cells) {
  constexpr const char* k_what = "MHD composition memory contract";
  const auto per = [lanes](std::uint64_t fixed) {
    return core::checkedMemoryBytesAdd(core::checkedMemoryBytesMultiply(16U, lanes, k_what), fixed, k_what);
  };
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesAdd(core::checkedMemoryBytesMultiply(per(160U), active_cells, k_what),
                                  core::checkedMemoryBytesMultiply(per(152U), remote_cells, k_what), k_what),
      core::checkedMemoryBytesMultiply(32U, lanes, k_what), k_what);
}

MhdCompositionAttempt::MhdCompositionAttempt(core::SimulationState& state, MhdRuntimeBridge& bridge,
                                             core::MemoryGovernor* governor,
                                             const parallel::MpiContext& mpi,
                                             DistributedCompletion distributed)
    : m_state(state), m_bridge(bridge), m_governor(governor), m_mpi(mpi),
      m_distributed(std::move(distributed)) {}

void MhdCompositionAttempt::reset() noexcept {
  m_stage_b.reset();
  m_stage_a.reset();
  RemoteOwnerMap().swap(m_remote_owner);
  m_stage_b_reservation.release();
  m_stage_a_reservation.release();
}

MhdRuntimeBridge::CompositionAttemptHooks MhdCompositionAttempt::hooks() {
  MhdRuntimeBridge::CompositionAttemptHooks hooks{};
  hooks.prepare = [this](std::span<const double> accepted_mass) { return prepare(accepted_mass); };
  hooks.commit = [this]() noexcept { commit(); };
  return hooks;
}

std::span<const double> MhdCompositionAttempt::prepare(std::span<const double> accepted_mass) {
  // A new attempt: whatever a rejected attempt prepared is discarded first.
  reset();
  m_committed = false;
  ++m_prepared_attempts;
  try {
    return prepareStages(accepted_mass);
  } catch (...) {
    // A failed preparation rejects the attempt: its private accumulators and
    // their leases are released now, not at the next attempt.
    reset();
    throw;
  }
}

void MhdCompositionAttempt::requirePublishableLayout() const {
  // Pass 20A (R20-03): everything commit() needs besides the prepared delta,
  // checked while a refusal is still a voted attempt failure.
  const auto& sidecar = m_state.gas_composition;
  const auto& descriptor = sidecar.descriptor();
  if (descriptor.element_lane_count != physics::k_chemical_element_count ||
      descriptor.dust_lane_count > physics::k_dust_reservoir_count) {
    throw std::runtime_error("MHD composition commit: unsupported element/dust lane layout");
  }
  if (sidecar.rowCount() != m_state.cells.size() ||
      m_state.gas_cells.metal_mass_code.size() != m_state.cells.size() ||
      sidecar.mean_molecular_weight.size() != sidecar.rowCount()) {
    throw std::runtime_error("MHD composition commit: composition, mu and metal lanes are not aligned "
                             "with the gas rows");
  }
}

// Pass 20A (R20-02): after a stage's preparation only its delta (and the
// element budget) has a reader. Verify the whole coexistence against the
// admitted bound, free the dead buffers and return their lease.
void MhdCompositionAttempt::settleStage(physics::CompositionFluxAccumulator& flux,
                                        core::MemoryReservation& reservation,
                                        std::uint64_t admitted_bytes, std::size_t stage) {
  const std::uint64_t owners = stage == 0U
      ? m_remote_owner.capacity() * sizeof(RemoteOwnerMap::value_type)
      : 0U;  // the owner map outlives stage A and is charged to its lease
  if (core::checkedMemoryBytesAdd(flux.ownedCapacityBytes(), owners, "MHD composition stage buffers") >
      admitted_bytes) {
    throw std::runtime_error("MHD composition stage buffers exceed their admitted bound");
  }
  flux.releaseRecordStorage();
  flux.releaseRemoteStorage();
  if (reservation.valid()) reservation.shrinkTo(flux.ownedCapacityBytes() + owners);
}

// Forecast of the largest coexistence of the attempt (settled stage A plus the
// full stage B buffers), checked before stage A allocates anything. The caller
// puts the refusal to the collective vote.
void MhdCompositionAttempt::requireMemoryContract() {
  constexpr const char* k_what = "MHD composition memory contract";
  const std::size_t lanes = m_state.gas_composition.laneCount();
  const std::uint64_t active = m_bridge.activeCellCount();
  const std::uint64_t remote = m_bridge.compositionRemoteCellCount();
  const std::uint64_t delta = physics::CompositionFluxAccumulator::deltaBufferBytes(lanes, m_state.cells.size());
  std::uint64_t need = core::checkedMemoryBytesMultiply(m_state.cells.size(), sizeof(double), k_what);
  // Settled stage A: delta, element budget and the owner map.
  need = core::checkedMemoryBytesAdd(need, delta, k_what);
  need = core::checkedMemoryBytesAdd(
      need, physics::CompositionFluxAccumulator::laneScratchBytes(lanes), k_what);
  need = core::checkedMemoryBytesAdd(
      need, core::checkedMemoryBytesMultiply(remote, sizeof(RemoteOwnerMap::value_type), k_what), k_what);
  // Stage B.
  need = core::checkedMemoryBytesAdd(need, delta, k_what);
  need = core::checkedMemoryBytesAdd(
      need, m_bridge.compositionTransferStorageBytes(lanes, /*include_owner_map=*/false), k_what);
  m_contract = {need, std::min(mhdCompositionLimitBytes(lanes, active, remote), m_contract_ceiling)};
  if (m_contract.need_bytes > m_contract.limit_bytes) {
    throw std::runtime_error("MHD composition transport memory contract: need " +
                             std::to_string(m_contract.need_bytes) + " > limit " +
                             std::to_string(m_contract.limit_bytes) + " bytes (lanes " + std::to_string(lanes) +
                             ", active cells " + std::to_string(active) + ", remote cells " +
                             std::to_string(remote) + ")");
  }
}

std::span<const double> MhdCompositionAttempt::prepareStages(std::span<const double> accepted_mass) {
  const bool distributed = static_cast<bool>(m_distributed);
  for (std::size_t stage = 0; stage < 2U; ++stage) {
    // Declared before `flux`: unwinding frees the buffers, then their lease.
    core::MemoryReservation reservation;
    std::unique_ptr<physics::CompositionFluxAccumulator> flux;
    std::uint64_t stage_bytes = 0U;
    std::exception_ptr failure;
    try {
      if (m_fault_probe) m_fault_probe(stage);
      if (m_state.gas_composition.enabled()) {
        if (stage == 0U) {
          requirePublishableLayout();
          requireMemoryContract();
        }
        // Per stage: one lanes x rows delta buffer, one record per leaf face
        // and the remote donor/correction rows of the distributed completion
        // (pass 20A: the exact counts, not six records per cell). The two
        // deltas coexist until commit (stage A is the stage-B base).
        const std::uint64_t delta_bytes = physics::CompositionFluxAccumulator::deltaBufferBytes(
            m_state.gas_composition.laneCount(), m_state.cells.size());
        stage_bytes = core::checkedMemoryBytesAdd(
            delta_bytes,
            // Stage A owns the remote owner map; stage B reuses it.
            m_bridge.compositionTransferStorageBytes(m_state.gas_composition.laneCount(),
                                                     /*include_owner_map=*/stage == 0U),
            "MHD composition stage buffers");
        if (m_governor != nullptr) {
          reservation = m_governor->reserve(core::MemoryClass::kPhaseResident, stage_bytes,
                                            stage == 0U ? "mhd.composition_transport.stage_a_buffers"
                                                        : "mhd.composition_transport.stage_b_buffers");
          reservation.commit();
        }
        flux = m_bridge.buildCompositionTransfers(m_state, m_remote_owner, stage);
        flux->setIntermediateCommit(stage == 0U);
        // Pass 09 (M07-10): strict stage-B conservation.
        flux->setStrictConservation(true);
        if (stage == 1U) {
          flux->setStageBaseDelta(m_stage_a->preparedDelta());
          flux->setAcceptedGasMass(accepted_mass);
        }
        if (flux->ownedCapacityBytes() > stage_bytes) {
          throw std::runtime_error("MHD composition transfer buffers exceed their admitted bound");
        }
      }
    } catch (...) {
      failure = std::current_exception();
    }
    m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composition transfer records");
    const std::span<const double> stage_a_delta =
        stage == 1U && m_stage_a != nullptr ? m_stage_a->preparedDelta() : std::span<const double>{};
    if (distributed) {
      m_distributed(flux.get(), m_remote_owner, stage_a_delta, /*intermediate=*/stage == 0U);
      failure = nullptr;
      try {
        if (flux != nullptr) settleStage(*flux, reservation, stage_bytes, stage);
      } catch (...) {
        failure = std::current_exception();
      }
      m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composition stage admission");
    } else {
      failure = nullptr;
      try {
        if (flux != nullptr) {
          flux->prepareDeferred(m_state);
          if (!stage_a_delta.empty()) flux->addScaledDelta(stage_a_delta, +0.5);
          flux->validatePrepared(m_state);
          if (stage == 1U) {
            admitCompositionSparseActivation(m_state, *flux, m_governor,
                                             "mhd.composition_transport.adaptive_chemistry_rows");
          }
          settleStage(*flux, reservation, stage_bytes, stage);
        }
      } catch (...) {
        failure = std::current_exception();
      }
      m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composition validation");
    }
    if (stage == 0U) {
      m_stage_a = std::move(flux);
      m_stage_a_reservation = std::move(reservation);
    } else {
      m_stage_b = std::move(flux);
      m_stage_b_reservation = std::move(reservation);
    }
  }
  return m_stage_b != nullptr ? m_stage_b->preparedDelta() : std::span<const double>{};
}

void MhdCompositionAttempt::commit() noexcept {
  if (m_stage_b != nullptr) {
    m_last_commit = m_stage_b->commit(m_state);
    // The metal mirror belongs to the same publication; its only refusals
    // (layout, alignment) were agreed by requirePublishableLayout().
    (void)physics::synchronizeMetalMirrorFromComposition(m_state, std::span<const std::uint32_t>{});
    m_committed = true;
  }
}

}  // namespace cosmosim::workflows::internal
