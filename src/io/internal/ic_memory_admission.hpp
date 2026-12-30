#pragma once

// A24: admission of initial-condition memory. Every function is a no-op without
// a governor. State growth is reserved before it is allocated and then held in
// the governor baseline; staging is held by the returned reservation.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/retained_capacity_transaction.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "io/internal/ic_record_codec.hpp"

namespace cosmosim::io::file_set_internal {

// Bytes the state owns beyond an empty state.
[[nodiscard]] inline std::uint64_t icStateOwnedBytes(const core::SimulationState& state) {
  const std::uint64_t owned =
      core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
  const std::uint64_t empty = core::memoryReportBaselineOwnedBytes(
      core::collectSimulationMemoryReport(core::SimulationState{}));
  return owned > empty ? owned - empty : 0U;
}

[[nodiscard]] inline core::MemoryReservation reserveIcMemory(
    core::MemoryGovernor* governor, std::uint64_t bytes, std::string_view owner) {
  if (governor == nullptr || bytes == 0U) return {};
  core::MemoryReservation lease =
      governor->reserve(core::MemoryClass::kPhaseResident, bytes, owner);
  lease.commit();
  return lease;
}

// Staging for one routing batch of `records` records. `stages` is 1 for the
// serial reader (decoded chunk and its read arrays) and larger for the
// distributed one, where a record also exists as send and receive wire bytes,
// a second decoded copy and audit entries.
[[nodiscard]] inline std::uint64_t icStagingBytes(std::uint64_t records, std::uint32_t stages) {
  // Up to 24 eight-byte source arrays are read beside each decoded record.
  constexpr std::uint64_t k_read_bytes = 24U * sizeof(double);
  const std::uint64_t record = sizeof(internal::IcParticleRecord);
  // Distributed: the reader's batch and chunk and the owner's decoded copy;
  // five wire buffers (send buckets with growth slack, the two exchange buffers
  // and the inbound copy); two 16-byte audit entries, sent and decoded.
  const std::uint64_t per_record = stages == 1U
      ? record + k_read_bytes
      : 3U * record + k_read_bytes + 5U * internal::IC_WIRE_MAX_RECORD_BYTES + 128U;
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesMultiply(records, per_record, "IC staging"), 65536U, "IC staging");
}

// Temporary bytes of the exact ID check: one bounded bucket of IDs and the
// sidecar markers validateOwnershipInvariants builds.
[[nodiscard]] inline std::uint64_t icIdWorkspaceBytes(const core::SimulationState& state) {
  const std::uint64_t ids = std::min<std::uint64_t>(
      core::OwnershipValidationWorkspace::k_id_validation_workspace_limit_bytes,
      core::checkedMemoryBytesMultiply(state.particles.size(), sizeof(std::uint64_t), "IC ID bucket"));
  return core::checkedMemoryBytesAdd(
      ids,
      core::OwnershipValidationWorkspace::requiredBytes(
          state.particles.size(), state.cells.size(), state.star_particles.size() != 0U,
          state.black_holes.size() != 0U, state.tracers.size() != 0U,
          state.patches.size() != 0U, false),
      "IC ID workspace");
}

struct IcStateTargets {
  std::size_t particles = 0U;
  std::size_t gas = 0U;
  std::size_t stars = 0U;
  std::size_t black_holes = 0U;
  std::size_t tracers = 0U;
  bool neutrino_contrast = false;
};

// `hint` is the expected final size. With `exact` false the capacity grows
// geometrically, so a chunked read does not copy the state on every chunk.
inline void planIcStateCapacity(core::RetainedCapacityTransaction& plan,
                                core::SimulationState& state,
                                const IcStateTargets& needed,
                                const IcStateTargets& hint,
                                bool exact) {
  const auto lanes = [&](std::size_t count, std::size_t expected, auto&... values) {
    const auto one = [&](auto& value) {
      if (count <= value.capacity()) return;
      plan.add(value, exact ? count
                            : std::max({count, expected, value.capacity() + value.capacity() / 2U}));
    };
    (one(values), ...);
  };
  auto& p = state.particles;
  auto& s = state.particle_sidecar;
  lanes(needed.particles, hint.particles, p.position_x_comoving, p.position_y_comoving,
        p.position_z_comoving, p.velocity_x_peculiar, p.velocity_y_peculiar, p.velocity_z_peculiar,
        p.mass_code, p.time_bin, s.particle_id, s.sfc_key, s.species_tag, s.particle_flags,
        s.owning_rank, s.last_drift_time_code, s.last_drift_scale_factor);
  if (needed.neutrino_contrast) {
    lanes(needed.particles, hint.particles, s.neutrino_density_contrast);
  }
  auto& c = state.cells;
  auto& g = state.gas_cells;
  lanes(needed.gas, hint.gas, c.center_x_comoving, c.center_y_comoving, c.center_z_comoving,
        c.mass_code, c.time_bin, c.patch_index, g.gas_cell_id, g.parent_particle_id,
        g.velocity_x_peculiar, g.velocity_y_peculiar, g.velocity_z_peculiar, g.density_code,
        g.pressure_code, g.internal_energy_code, g.metal_mass_code, g.temperature_code,
        g.sound_speed_code);
  auto& stars = state.star_particles;
  lanes(needed.stars, hint.stars, stars.particle_index, stars.formation_scale_factor,
        stars.birth_mass_code, stars.metallicity_mass_fraction, stars.birth_key,
        stars.parent_gas_cell_id, stars.birth_tick, stars.birth_ordinal, stars.stellar_age_years_last,
        stars.stellar_returned_mass_cumulative_code, stars.stellar_returned_metals_cumulative_code,
        stars.stellar_newly_synthesized_metals_cumulative_code,
        stars.stellar_feedback_energy_cumulative_erg, stars.enrichment_carry_mass_code,
        stars.enrichment_carry_metals_code, stars.enrichment_carry_feedback_energy_erg,
        stars.enrichment_carry_momentum_code, stars.stellar_deposited_mass_cumulative_code,
        stars.stellar_deposited_metals_cumulative_code,
        stars.stellar_deposited_feedback_energy_cumulative_erg);
  for (auto& lane : stars.stellar_returned_mass_channel_cumulative_code) lanes(needed.stars, hint.stars, lane);
  for (auto& lane : stars.stellar_returned_metals_channel_cumulative_code) lanes(needed.stars, hint.stars, lane);
  for (auto& lane : stars.stellar_feedback_energy_channel_cumulative_erg) lanes(needed.stars, hint.stars, lane);
  auto& b = state.black_holes;
  lanes(needed.black_holes, hint.black_holes, b.particle_index, b.host_cell_index, b.subgrid_mass_code,
        b.accretion_rate_code, b.feedback_energy_code, b.eddington_ratio, b.cumulative_accreted_mass_code,
        b.cumulative_feedback_energy_code, b.duty_cycle_active_time_code, b.duty_cycle_total_time_code);
  auto& t = state.tracers;
  lanes(needed.tracers, hint.tracers, t.particle_index, t.parent_particle_id, t.injection_step,
        t.host_cell_index, t.mass_fraction_of_host, t.last_host_mass_code,
        t.cumulative_exchanged_mass_code);
}

// Reserves the capacity, falling back to the exact size if the geometric one is
// refused. A refusal of the exact size leaves the state unchanged.
inline void admitIcStateCapacity(core::SimulationState& state,
                                 core::MemoryGovernor& governor,
                                 const IcStateTargets& needed,
                                 const IcStateTargets& hint) {
  for (const bool exact : {false, true}) {
    core::RetainedCapacityTransaction plan([&state] { return icStateOwnedBytes(state); });
    planIcStateCapacity(plan, state, needed, hint, exact);
    try {
      plan.execute(&governor, core::MemoryClass::kCanonicalPersistent, "io.ic.state");
      return;
    } catch (const core::MemoryAdmissionError&) {
      if (exact) throw;
    }
  }
}

}  // namespace cosmosim::io::file_set_internal
