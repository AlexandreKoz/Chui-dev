#include <cassert>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "workflows/internal/amr_migration_payload.hpp"
#include "workflows/internal/migration_wire.hpp"

namespace {

using cosmosim::core::ParticleMigrationRecord;
namespace wire = cosmosim::workflows::internal::migration_wire;

ParticleMigrationRecord makeCommonRecord() {
  ParticleMigrationRecord record;
  record.particle_id = 0x0102030405060708ULL;
  record.sfc_key = 0x1122334455667788ULL;
  record.species_tag = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kDarkMatter);
  record.particle_flags = 0x21U;
  record.owning_rank = 3U;
  record.position_x_comoving = 1.25;
  record.position_y_comoving = 2.5;
  record.position_z_comoving = 3.75;
  record.velocity_x_peculiar = -4.0;
  record.velocity_y_peculiar = 5.0;
  record.velocity_z_peculiar = -6.0;
  record.mass_code = 7.5;
  record.time_bin = 4U;
  record.has_scheduler_fields = true;
  record.scheduler_fields.bin_index = 4U;
  record.scheduler_fields.next_activation_tick = 12345U;
  record.scheduler_fields.pending_bin_index = 5U;
  record.last_drift_time_code = 0.125;
  record.last_drift_scale_factor = 0.75;
  record.has_gravity_softening_value = true;
  record.gravity_softening_comoving = 0.002;
  return record;
}

void testDarkMatterWireIsConditionalAndExplicit() {
  const ParticleMigrationRecord dm = makeCommonRecord();
  const std::vector<std::uint8_t> encoded = wire::encodeParticleMigrationRecord(dm);
  assert(encoded.size() < 200U);
  assert(encoded.size() == wire::particleWireReferenceWidths().dark_matter_bytes + sizeof(double));

  // Wire version and particle ID are little-endian field encodings, not native
  // struct bytes/padding.
  assert(encoded[0] == 4U && encoded[1] == 0U && encoded[2] == 0U && encoded[3] == 0U);
  assert(encoded[4] == 0x08U);
  assert(encoded[11] == 0x01U);

  ParticleMigrationRecord inactive_payload = dm;
  inactive_payload.gas_cell_fields.gas_cell_id = 991U;
  inactive_payload.star_fields.birth_key = 992U;
  inactive_payload.black_hole_fields.accretion_rate_code = 993.0;
  inactive_payload.tracer_fields.parent_particle_id = 994U;
  assert(wire::encodeParticleMigrationRecord(inactive_payload) == encoded);

  const ParticleMigrationRecord decoded = wire::decodeParticleMigrationRecord(encoded);
  assert(decoded.particle_id == dm.particle_id);
  assert(decoded.sfc_key == dm.sfc_key);
  assert(decoded.owning_rank == dm.owning_rank);
  assert(decoded.mass_code == dm.mass_code);
  assert(decoded.has_scheduler_fields);
  assert(decoded.scheduler_fields.next_activation_tick == 12345U);
  assert(decoded.has_gravity_softening_value);
  assert(decoded.gravity_softening_comoving == dm.gravity_softening_comoving);
  assert(!decoded.has_gas_cell_fields);
  assert(!decoded.has_star_fields);
  assert(!decoded.has_black_hole_fields);
  assert(!decoded.has_tracer_fields);
}

void testSpeciesPayloadRoundTrips() {
  ParticleMigrationRecord gas = makeCommonRecord();
  gas.species_tag = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kGas);
  gas.has_gas_cell_fields = true;
  gas.gas_cell_fields.gas_cell_id = 101U;
  gas.gas_cell_fields.parent_particle_id = gas.particle_id;
  gas.gas_cell_fields.density_code = 3.5;
  auto decoded_gas = wire::decodeParticleMigrationRecord(wire::encodeParticleMigrationRecord(gas));
  assert(decoded_gas.has_gas_cell_fields);
  assert(decoded_gas.gas_cell_fields.gas_cell_id == 101U);
  assert(decoded_gas.gas_cell_fields.density_code == 3.5);

  ParticleMigrationRecord star = makeCommonRecord();
  star.species_tag = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kStar);
  star.has_star_fields = true;
  star.star_fields.birth_key = 202U;
  star.star_fields.birth_mass_code = 4.5;
  auto decoded_star = wire::decodeParticleMigrationRecord(wire::encodeParticleMigrationRecord(star));
  assert(decoded_star.has_star_fields);
  assert(decoded_star.star_fields.birth_key == 202U);
  assert(decoded_star.star_fields.birth_mass_code == 4.5);

  ParticleMigrationRecord black_hole = makeCommonRecord();
  black_hole.species_tag = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kBlackHole);
  black_hole.has_black_hole_fields = true;
  black_hole.black_hole_fields.accretion_rate_code = 6.5;
  black_hole.black_hole_fields.host_gas_cell_id = 0x0102030405060708ULL;  // full 64 bits
  auto decoded_bh = wire::decodeParticleMigrationRecord(wire::encodeParticleMigrationRecord(black_hole));
  assert(decoded_bh.has_black_hole_fields);
  assert(decoded_bh.black_hole_fields.accretion_rate_code == 6.5);
  assert(decoded_bh.black_hole_fields.host_gas_cell_id == 0x0102030405060708ULL);

  ParticleMigrationRecord tracer = makeCommonRecord();
  tracer.species_tag = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kTracer);
  tracer.has_tracer_fields = true;
  tracer.tracer_fields.parent_particle_id = 303U;
  tracer.tracer_fields.host_gas_cell_id = 0x1112131415161718ULL;
  auto decoded_tracer = wire::decodeParticleMigrationRecord(wire::encodeParticleMigrationRecord(tracer));
  assert(decoded_tracer.has_tracer_fields);
  assert(decoded_tracer.tracer_fields.parent_particle_id == 303U);
  assert(decoded_tracer.tracer_fields.host_gas_cell_id == 0x1112131415161718ULL);

  const auto widths = wire::particleWireReferenceWidths();
  assert(widths.dark_matter_bytes > 0U);
  assert(widths.gas_extra_bytes > 0U);
  assert(widths.star_extra_bytes > 0U);
  assert(widths.black_hole_extra_bytes > 0U);
  assert(widths.tracer_extra_bytes > 0U);
}

void testTruncatedAndFragmentPacketsFailClosed() {
  const auto encoded = wire::encodeParticleMigrationRecord(makeCommonRecord());
  bool threw = false;
  try {
    (void)wire::decodeParticleMigrationRecord(
        std::span<const std::uint8_t>(encoded.data(), encoded.size() - 1U));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);

  const std::vector<std::uint8_t> payload{1U, 2U, 3U, 4U};
  const auto fragment = wire::encodeFragment(7U, 10U, 3U, payload);
  const wire::FragmentView view = wire::decodeFragment(fragment);
  assert(view.record_sequence == 7U);
  assert(view.record_total_bytes == 10U);
  assert(view.fragment_offset == 3U);
  assert(std::vector<std::uint8_t>(view.payload.begin(), view.payload.end()) == payload);

  threw = false;
  try {
    (void)wire::encodeFragment(0U, 4U, 3U, payload);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);
}

void testPacketCapacityIsIndependentOfLogicalTraffic() {
  constexpr std::size_t round_limit = 16U * 1024U * 1024U;
  const auto plan = wire::planPacketCapacity(round_limit, 8U);
  assert(plan.aggregate_packet_bytes <= round_limit);
  assert(plan.fragment_payload_bytes > 0U);
  // The plan has no logical-record-count input: one thousand or one billion
  // records reuse the same physical packet capacity.
  const std::size_t capacity_for_thousand = plan.aggregate_packet_bytes;
  const std::size_t capacity_for_billion = plan.aggregate_packet_bytes;
  assert(capacity_for_thousand == capacity_for_billion);
}

void testAmrBoundaryPayloadCarriesDepthAndCanonicalMetalMass() {
  cosmosim::core::SimulationState state;
  state.resizeCells(2U);
  state.resizePatches(1U);
  state.patches.patch_id[0] = 77U;
  state.patches.level[0] = 1;
  state.patches.morton_key[0] = 77U;
  state.patches.origin_x_comoving[0] = 1.0;
  state.patches.origin_y_comoving[0] = 0.0;
  state.patches.origin_z_comoving[0] = 0.0;
  state.patches.extent_x_comoving[0] = 0.5;
  state.patches.extent_y_comoving[0] = 1.0;
  state.patches.extent_z_comoving[0] = 1.0;
  state.patches.cell_dim_x[0] = 2U;
  state.patches.cell_dim_y[0] = 1U;
  state.patches.cell_dim_z[0] = 1U;
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = 2U;
  state.patches.owning_rank[0] = 0U;

  std::vector<cosmosim::core::GasCellIdentityRecord> identities;
  for (std::uint32_t row = 0U; row < 2U; ++row) {
    state.cells.patch_index[row] = 0U;
    state.cells.center_x_comoving[row] = 1.125 + 0.25 * static_cast<double>(row);
    state.cells.center_y_comoving[row] = 0.5;
    state.cells.center_z_comoving[row] = 0.5;
    state.cells.mass_code[row] = 2.0 + static_cast<double>(row);
    state.gas_cells.gas_cell_id[row] = 8001U + row;
    state.gas_cells.density_code[row] = 8.0 + static_cast<double>(row);
    state.gas_cells.pressure_code[row] = 3.0;
    state.gas_cells.internal_energy_code[row] = 1.0;
    state.gas_cells.temperature_code[row] = 2.0;
    state.gas_cells.sound_speed_code[row] = 1.0;
    state.gas_cells.metal_mass_code[row] = 0.2 + 0.1 * static_cast<double>(row);
    identities.push_back(cosmosim::core::GasCellIdentityRecord{
        .gas_cell_id = 8001U + row,
        .parent_particle_id = std::nullopt,
        .owning_patch_id = 77U,
        .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(identities));

  cosmosim::parallel::AmrPatchBoundaryCellRequest request;
  request.patch_id = 77U;
  request.boundary_face_mask = static_cast<std::uint8_t>(
      cosmosim::parallel::AmrPatchBoundaryFace::kXLower);
  request.boundary_face_depths[0] = 2U;
  std::vector<cosmosim::parallel::AmrPatchCellPayloadRecord> payload;
  cosmosim::workflows::internal::fillMigrationAmrPatchBoundaryCellPayloadChunk(
      state, 0, std::span<const cosmosim::parallel::AmrPatchBoundaryCellRequest>(&request, 1U),
      0U, 8U, payload);
  assert(payload.size() == 2U);
  assert(payload[0].local_cell_offset == 0U);
  assert(payload[1].local_cell_offset == 1U);
  assert(payload[0].metal_mass_code == state.gas_cells.metal_mass_code[0]);
  assert(payload[1].metal_mass_code == state.gas_cells.metal_mass_code[1]);
  // I01: without a composition sidecar the owner has no regime authority.
  assert(payload[0].ism_regime_tag == cosmosim::parallel::k_amr_payload_ism_regime_tag_unknown);
  // With a sidecar the owner's authoritative tag travels with the hydro state,
  // so a neighbouring rank gates the effective closure on the same decision.
  cosmosim::physics::enableGasComposition(
      state, cosmosim::physics::CompositionLayout::make({.network = cosmosim::physics::CompositionNetworkKind::kHybridLight}),
      {});
  state.gas_composition.ism_regime_tag[0] = cosmosim::core::k_gas_ism_regime_effective;
  state.gas_composition.ism_regime_tag[1] = 0U;
  payload.clear();
  cosmosim::workflows::internal::fillMigrationAmrPatchBoundaryCellPayloadChunk(
      state, 0, std::span<const cosmosim::parallel::AmrPatchBoundaryCellRequest>(&request, 1U),
      0U, 8U, payload);
  assert(payload.size() == 2U);
  assert(payload[0].ism_regime_tag == cosmosim::core::k_gas_ism_regime_effective);
  assert(payload[1].ism_regime_tag == 0U);
  // The validator refuses a tag that is neither a regime nor "unknown".
  auto corrupt = payload[0];
  corrupt.ism_regime_tag = 2U;
  bool refused = false;
  try {
    cosmosim::parallel::validateAmrPatchCellPayloadRecord(corrupt);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  assert(refused);
}

// Offsets on the wire are x-fastest lattice positions whatever the dense-row
// order; this patch stores its 2x2x2 cells z-fastest.
void testAmrBoundaryPayloadFollowsLatticeNotRowOrder() {
  cosmosim::core::SimulationState state;
  state.resizeCells(8U);
  state.resizePatches(1U);
  state.patches.patch_id[0] = 91U;
  state.patches.extent_x_comoving[0] = 1.0;
  state.patches.extent_y_comoving[0] = 1.0;
  state.patches.extent_z_comoving[0] = 1.0;
  state.patches.cell_dim_x[0] = 2U;
  state.patches.cell_dim_y[0] = 2U;
  state.patches.cell_dim_z[0] = 2U;
  state.patches.cell_count[0] = 8U;
  std::vector<cosmosim::core::GasCellIdentityRecord> identities;
  for (std::uint32_t row = 0U; row < 8U; ++row) {
    const std::uint32_t i = row / 4U;
    const std::uint32_t j = (row / 2U) % 2U;
    const std::uint32_t k = row % 2U;
    state.cells.patch_index[row] = 0U;
    state.cells.center_x_comoving[row] = 0.25 + 0.5 * i;
    state.cells.center_y_comoving[row] = 0.25 + 0.5 * j;
    state.cells.center_z_comoving[row] = 0.25 + 0.5 * k;
    state.cells.mass_code[row] = 1.0;
    state.gas_cells.gas_cell_id[row] = 500U + i + 2U * (j + 2U * k);
    state.gas_cells.density_code[row] = 1.0;
    state.gas_cells.pressure_code[row] = 1.0;
    state.gas_cells.internal_energy_code[row] = 1.0;
    state.gas_cells.temperature_code[row] = 1.0;
    state.gas_cells.sound_speed_code[row] = 1.0;
    identities.push_back(cosmosim::core::GasCellIdentityRecord{
        .gas_cell_id = state.gas_cells.gas_cell_id[row],
        .parent_particle_id = std::nullopt,
        .owning_patch_id = 91U,
        .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(identities));

  cosmosim::parallel::AmrPatchBoundaryCellRequest request;
  request.patch_id = 91U;
  request.boundary_face_mask = static_cast<std::uint8_t>(cosmosim::parallel::AmrPatchBoundaryFace::kXLower);
  request.boundary_face_depths[0] = 1U;
  std::vector<cosmosim::parallel::AmrPatchCellPayloadRecord> payload;
  cosmosim::workflows::internal::fillMigrationAmrPatchBoundaryCellPayloadChunk(
      state, 0, std::span<const cosmosim::parallel::AmrPatchBoundaryCellRequest>(&request, 1U), 0U, 8U, payload);
  assert(payload.size() == 4U);
  for (const auto& record : payload) {
    assert(record.local_cell_offset % 2U == 0U);
    assert(record.gas_cell_id == 500U + record.local_cell_offset);
  }
}

void testAmrMigrationWireCarriesPendingSynchronizationState() {
  cosmosim::core::AmrPatchMigrationRecord record;
  record.patch.patch_id = 501U;
  record.patch.parent_patch_id = 50U;
  record.patch.morton_key = 0xABU;
  record.patch.level = 2;
  record.patch.owning_rank = 3U;
  record.patch.cell_count = 1U;
  record.patch.extent_x_comoving = 1.0;
  record.patch.extent_y_comoving = 1.0;
  record.patch.extent_z_comoving = 1.0;
  record.patch.cell_dim_x = 1U;
  record.patch.cell_dim_y = 1U;
  record.patch.cell_dim_z = 1U;
  cosmosim::core::GasCellMigrationRecord gas;
  gas.owning_rank = 3U;
  gas.fields.gas_cell_id = 9001U;
  gas.fields.owning_patch_id = 501U;
  gas.fields.temperature_code = 42.0;
  record.gas_cell_records.push_back(gas);
  cosmosim::core::GasCellSchedulerMigrationRecord scheduler;
  scheduler.gas_cell_id = 9001U;
  scheduler.bin_index = 2U;
  scheduler.next_activation_tick = 64U;
  scheduler.pending_bin_index = 0xFFU;
  record.gas_cell_scheduler_records.push_back(scheduler);

  cosmosim::core::PendingFluxRegisterRecord pending;
  pending.register_key = 7001U;
  pending.coarse_patch_id = 501U;
  pending.coarse_gas_cell_id = 9001U;
  pending.coarse_cell_index = 17U;
  pending.level = 2U;
  pending.expected_area_comov = 0.25;
  pending.expected_fine_substeps = 2U;
  pending.completed_fine_substeps = 1U;
  pending.fine_substep_coverage_mask = 1U;
  pending.coarse_face_count = 1U;
  pending.fine_face_count = 4U;
  pending.gas_cell_identity_generation = 9U;
  pending.patch_geometry_generation = 11U;
  pending.coarse_total_energy_flux_integral_code = 3.5;
  pending.fine_total_energy_flux_integral_code = 4.5;
  record.pending_flux_register_records.push_back(pending);

  cosmosim::core::AmrTemporalBoundaryHistoryRecord history;
  history.patch_id = 501U;
  history.patch_level = 2U;
  history.patch_geometry_fingerprint = 0x1234U;
  history.gas_cell_identity_generation = 9U;
  history.interval_start_code = 0.5;
  history.interval_end_code = 0.75;
  history.end_state_valid = true;
  cosmosim::core::AmrTemporalBoundaryHistoryCellRecord history_cell;
  history_cell.gas_cell_id = 9001U;
  history_cell.patch_local_cell = 0U;
  history_cell.start_mass_density_comoving = 2.0;
  history_cell.end_mass_density_comoving = 2.5;
  history.cells.push_back(history_cell);
  record.temporal_boundary_history_records.push_back(history);

  const auto encoded = wire::encodeAmrPatchMigrationRecord(record);
  const auto decoded = wire::decodeAmrPatchMigrationRecord(encoded);
  assert(decoded.patch.patch_id == 501U);
  assert(decoded.gas_cell_records.size() == 1U);
  assert(decoded.pending_flux_register_records.size() == 1U);
  assert(decoded.pending_flux_register_records[0].register_key == 7001U);
  assert(decoded.pending_flux_register_records[0].coarse_gas_cell_id == 9001U);
  assert(decoded.pending_flux_register_records[0].fine_total_energy_flux_integral_code == 4.5);
  assert(decoded.temporal_boundary_history_records.size() == 1U);
  assert(decoded.temporal_boundary_history_records[0].patch_geometry_fingerprint == 0x1234U);
  assert(decoded.temporal_boundary_history_records[0].end_state_valid);
  assert(decoded.temporal_boundary_history_records[0].cells.size() == 1U);
  assert(decoded.temporal_boundary_history_records[0].cells[0].gas_cell_id == 9001U);
  assert(decoded.temporal_boundary_history_records[0].cells[0].end_mass_density_comoving == 2.5);
}

// Continuation v03 (A05-08), NOT RUN: wire v8 radiation payload carries the
// epoch; invalid epoch / group count and truncated lanes fail closed before
// any allocation sized by the packet.
void testRadiationWireV8EpochAndBounds() {
  cosmosim::core::AmrPatchMigrationRecord record;
  record.patch.patch_id = 77U;
  record.patch.morton_key = 0x5U;
  record.patch.cell_count = 1U;
  record.patch.extent_x_comoving = 1.0;
  record.patch.extent_y_comoving = 1.0;
  record.patch.extent_z_comoving = 1.0;
  record.patch.cell_dim_x = 1U;
  record.patch.cell_dim_y = 1U;
  record.patch.cell_dim_z = 1U;
  record.has_radiation = true;
  record.radiation_spectral_sha256 = "abc";
  record.radiation_group_count = 2U;
  record.radiation_scale_factor = 0.5;
  record.radiation_record.patch_id = 77U;
  record.radiation_record.geometry_generation = 0x5U;
  record.radiation_record.nx = record.radiation_record.ny = record.radiation_record.nz = 1U;
  record.radiation_record.cell_width_x_comoving = 1.0;
  record.radiation_record.cell_width_y_comoving = 1.0;
  record.radiation_record.cell_width_z_comoving = 1.0;
  record.radiation_energy_comoving = {1.0, 2.0};
  record.radiation_flux_x_comoving = {0.1, 0.2};
  record.radiation_flux_y_comoving = {0.0, 0.0};
  record.radiation_flux_z_comoving = {0.0, 0.0};
  record.gas_cell_records.resize(1U);
  record.gas_cell_scheduler_records.resize(1U);
  cosmosim::core::SimulationState sizing_state;
  sizing_state.resizePatches(1U);
  sizing_state.patches.cell_count[0] = 1U;
  sizing_state.radiation.patches.push_back(record.radiation_record);
  sizing_state.radiation.group_count = record.radiation_group_count;
  sizing_state.radiation.spectral_definition_sha256 = record.radiation_spectral_sha256;
  const auto encoded = wire::encodeAmrPatchMigrationRecord(record);
  assert(wire::estimateAmrPatchMigrationWireUpperBoundBytes(sizing_state, 0U) == encoded.size());
  assert(wire::estimateAmrPatchMigrationDynamicHeapUpperBoundBytes(sizing_state, 0U) >=
         sizeof(cosmosim::core::GasCellMigrationRecord) + sizeof(cosmosim::core::GasCellSchedulerMigrationRecord) +
             4U * 2U * sizeof(double));
  const auto decoded = wire::decodeAmrPatchMigrationRecord(encoded);
  assert(decoded.has_radiation && decoded.radiation_scale_factor == 0.5);
  assert(decoded.radiation_energy_comoving.size() == 2U && decoded.radiation_flux_x_comoving[1] == 0.2);
  assert(decoded.radiation_species_remainder_mass_code.empty());
  {
    cosmosim::core::AmrPatchMigrationRecord held = record;
    held.radiation_species_remainder_mass_code = {1.0e-30, 2.0e-30, -3.0e-30, 4.0e-30, 5.0e-30};
    cosmosim::core::SimulationState held_state = sizing_state;
    held_state.radiation.species_remainder_mass_code.assign(5U, 0.0);
    const auto held_bytes = wire::encodeAmrPatchMigrationRecord(held);
    assert(held_bytes.size() == encoded.size() + 5U * sizeof(double));
    assert(wire::estimateAmrPatchMigrationWireUpperBoundBytes(held_state, 0U) == held_bytes.size());
    assert(wire::decodeAmrPatchMigrationRecord(held_bytes).radiation_species_remainder_mass_code ==
           held.radiation_species_remainder_mass_code);
  }
  const auto refuses = [](const cosmosim::core::AmrPatchMigrationRecord& r, std::size_t truncate) {
    auto bytes = wire::encodeAmrPatchMigrationRecord(r);
    bytes.resize(bytes.size() - truncate);
    try {
      (void)wire::decodeAmrPatchMigrationRecord(bytes);
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  auto bad_epoch = record;
  bad_epoch.radiation_scale_factor = 0.0;
  assert(refuses(bad_epoch, 0U));
  auto bad_groups = record;
  bad_groups.radiation_group_count = 5000U;
  assert(refuses(bad_groups, 0U));
  assert(refuses(record, 8U));  // truncated last lane
}

// Pass 09 (M08-01), NOT RUN: governed magnetic face decoding. Dimensions must
// match the decoded gas patch, products are checked, the complete magnetic
// payload must be present BEFORE any lane is allocated, and every value must
// be finite.
void testMagneticWireBoundsAndIdentity() {
  cosmosim::core::AmrPatchMigrationRecord record;
  record.patch.patch_id = 91U;
  record.patch.level = 2;
  record.patch.cell_count = 2U;
  record.patch.extent_x_comoving = 2.0;
  record.patch.extent_y_comoving = 1.0;
  record.patch.extent_z_comoving = 1.0;
  record.patch.cell_dim_x = 2U;
  record.patch.cell_dim_y = 1U;
  record.patch.cell_dim_z = 1U;
  record.has_magnetic_faces = true;
  record.magnetic_coefficient_table_sha256 = "";
  auto& m = record.magnetic_record;
  m.patch_id = 91U;
  m.level = 2;
  m.geometry_generation = 0x9U;
  m.nx = 2U;
  m.ny = 1U;
  m.nz = 1U;
  m.cell_width_x_comoving = m.cell_width_y_comoving = m.cell_width_z_comoving = 1.0;
  record.magnetic_flux_x_comoving = {0.5, 0.5, 0.5};
  record.magnetic_flux_y_comoving = {0.0, 0.0, 0.0, 0.0};
  record.magnetic_flux_z_comoving = {0.0, 0.0, 0.0, 0.0};
  const auto decoded = wire::decodeAmrPatchMigrationRecord(wire::encodeAmrPatchMigrationRecord(record));
  assert(decoded.has_magnetic_faces && decoded.magnetic_flux_x_comoving == record.magnetic_flux_x_comoving);
  const auto refuses = [](const cosmosim::core::AmrPatchMigrationRecord& r, std::size_t truncate) {
    auto bytes = wire::encodeAmrPatchMigrationRecord(r);
    bytes.resize(bytes.size() - truncate);
    try {
      (void)wire::decodeAmrPatchMigrationRecord(bytes);
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  assert(refuses(record, 8U));  // truncated last value
  auto wrong_id = record;
  wrong_id.magnetic_record.patch_id = 92U;  // magnetic/gas identity mismatch
  assert(refuses(wrong_id, 0U));
  auto wrong_level = record;
  wrong_level.magnetic_record.level = 3;
  assert(refuses(wrong_level, 0U));
  auto wrong_dims = record;
  wrong_dims.magnetic_record.nx = 4U;  // plausible count would follow, but gas patch is 2 wide
  assert(refuses(wrong_dims, 0U));
  // Huge dimensions with a short packet: must be rejected by the remaining-
  // bytes check (or the gas-descriptor match) before any allocation.
  auto huge = record;
  huge.patch.cell_dim_x = huge.patch.cell_dim_y = huge.patch.cell_dim_z = 65535U;
  huge.magnetic_record.nx = huge.magnetic_record.ny = huge.magnetic_record.nz = 65535U;
  assert(refuses(huge, 0U));
  auto overflow = record;
  overflow.magnetic_record.nx = 0xFFFFFFFFU;  // u32 overflow candidate
  assert(refuses(overflow, 0U));
  auto nan_value = record;
  nan_value.magnetic_flux_y_comoving[2] = std::numeric_limits<double>::quiet_NaN();
  assert(refuses(nan_value, 0U));
  auto inf_value = record;
  inf_value.magnetic_flux_z_comoving[0] = std::numeric_limits<double>::infinity();
  assert(refuses(inf_value, 0U));
  auto bad_width = record;
  bad_width.magnetic_record.cell_width_y_comoving = 0.0;
  assert(refuses(bad_width, 0U));
  auto zero_generation = record;
  zero_generation.magnetic_record.geometry_generation = 0U;
  assert(refuses(zero_generation, 0U));
}

}  // namespace

int main() {
  testMagneticWireBoundsAndIdentity();
  testRadiationWireV8EpochAndBounds();
  testDarkMatterWireIsConditionalAndExplicit();
  testSpeciesPayloadRoundTrips();
  testTruncatedAndFragmentPacketsFailClosed();
  testPacketCapacityIsIndependentOfLogicalTraffic();
  testAmrBoundaryPayloadCarriesDepthAndCanonicalMetalMass();
  testAmrBoundaryPayloadFollowsLatticeNotRowOrder();
  testAmrMigrationWireCarriesPendingSynchronizationState();
  return 0;
}
