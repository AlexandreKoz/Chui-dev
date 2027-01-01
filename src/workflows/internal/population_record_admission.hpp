#pragma once
// A24: StellarPopulationStore rebuilds the per-star record sidecar
// "chui_stellar_population_v1" when stars are born or evolve. Admit that
// memory before it is allocated and publish the sidecar's growth to the
// governor baseline, so a later population growth does not find a stale one.
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/stellar_population.hpp"

namespace cosmosim::workflows::internal {

// Bytes the store needs for `rows` records: the decoded records while they
// grow (three times the record), the rebuilt sidecar, and the id lanes.
[[nodiscard]] inline std::uint64_t populationRecordStoreBytes(std::size_t rows) {
  constexpr std::size_t k_row_bytes = 4U * sizeof(physics::StellarPopulationRecord) + 6U * sizeof(std::uint64_t);
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesMultiply(rows, k_row_bytes, "stellar population record store"),
      std::uint64_t{64U} * 1024U, "stellar population record store floor");
}

[[nodiscard]] inline std::uint64_t populationRecordSidecarBytes(const core::SimulationState& state) {
  const core::ModuleSidecarBlock* block = state.sidecars.find(physics::k_stellar_population_module);
  // The first store also grows the registry that holds the block.
  const std::uint64_t registry = state.sidecars.structuralOwnedBytes();
  if (block == nullptr) return registry;
  return registry + static_cast<std::uint64_t>(block->payload.capacity()) +
      static_cast<std::uint64_t>(block->particle_id_by_row.capacity()) * sizeof(std::uint64_t);
}

// One birth batch: begin() before the stars are appended, finish() after the
// store has written the sidecar back.
class PopulationRecordAdmission final {
 public:
  void begin(const core::SimulationState& state, std::size_t new_stars, core::MemoryGovernor* governor) {
    if (governor == nullptr || !state.gas_composition.enabled()) return;
    m_sidecar_before = populationRecordSidecarBytes(state);
    m_governor = governor;
    m_reservation = governor->reserve(core::MemoryClass::kPhaseResident,
        populationRecordStoreBytes(state.star_particles.size() + new_stars),
        "sources.star_formation.population_record");
    m_reservation.commit();
  }

  // Drops an admission whose batch threw before it could finish.
  void cancel() noexcept {
    m_governor = nullptr;
    m_reservation.release();
  }

  void finish(const core::SimulationState& state) {
    if (m_governor == nullptr) return;
    const std::uint64_t after = populationRecordSidecarBytes(state);
    // The growth of the other star lanes was already published by the
    // population growth plan, so adjust the baseline as it stands now.
    std::uint64_t baseline = m_governor->snapshot().baseline_owned_bytes;
    if (after >= m_sidecar_before) {
      baseline = core::checkedMemoryBytesAdd(baseline, after - m_sidecar_before, "stellar population record baseline");
    } else {
      baseline -= std::min(baseline, m_sidecar_before - after);
    }
    m_governor = nullptr;
    m_reservation.reconcileBaselineOwnedAndRelease(baseline);
  }

 private:
  core::MemoryGovernor* m_governor = nullptr;
  core::MemoryReservation m_reservation;
  std::uint64_t m_sidecar_before = 0U;
};

}  // namespace cosmosim::workflows::internal
