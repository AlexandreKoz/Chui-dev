#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <stdexcept>
#include <vector>

#include "cosmosim/core/adaptive_resource_control.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"

template <typename T>
concept HasPersistentAccelerationLanes = requires(T lane_owner) {
  lane_owner.acceleration_x_comoving;
  lane_owner.acceleration_y_comoving;
  lane_owner.acceleration_z_comoving;
};


cosmosim::core::HierarchicalTimeBinScheduler makeMigrationScheduler(
    const cosmosim::core::SimulationState& state) {
  std::uint8_t max_bin = 0;
  for (const std::uint8_t bin : state.particles.time_bin) {
    if (bin > max_bin) {
      max_bin = bin;
    }
  }
  cosmosim::core::HierarchicalTimeBinScheduler scheduler(max_bin);
  scheduler.reset(static_cast<std::uint32_t>(state.particles.size()), 0U, 0U);
  for (std::uint32_t i = 0; i < state.particles.size(); ++i) {
    scheduler.setElementBin(i, state.particles.time_bin[i], scheduler.currentTick());
  }
  return scheduler;
}

// Pass 17A1 / 18C1 (M16-05/M16-06, R18-02): registry structure is measured
// truth, and since 18C1 prepare() never grows the live table: a rejected
// (prepared, never published) insertion leaves the live registry and the
// memory report byte-identical. Publishing adds exactly
// structuralBytesOnPublish(); a published, then erased module keeps the
// grown table, which is reported.
void testModuleSidecarRegistryStructuralAccounting() {
  namespace core = cosmosim::core;
  core::SimulationState state;
  assert(state.sidecars.structuralOwnedBytes() == 0U);  // inline single bucket
  const auto report_before = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
  core::ModuleSidecarBlock block{};
  block.module_name = "pass17a1_structural_registry_module_name";  // heap (> SSO) name
  block.payload.assign(32U, std::byte{0x5a});
  const std::uint64_t before = state.sidecars.structuralOwnedBytes();
  const std::uint64_t bound = state.sidecars.insertionStructuralBoundBytes(block.module_name);
  assert(bound > 0U);
  assert(state.sidecars.structuralAdmissionBytes(block) == bound);
  {
    auto prepared = state.sidecars.prepare(block, bound);  // discarded unpublished
    assert(state.sidecars.structuralOwnedBytes() == before);  // live table untouched
    state.sidecars.checkPreparedStructuralGrowth(before, 0U);
    assert(prepared.structuralBytesOnPublish() > 0U);
    assert(prepared.privateStructuralBytes() > 0U && prepared.privateStructuralBytes() <= bound);
  }
  assert(state.sidecars.find(block.module_name) == nullptr);
  assert(state.sidecars.structuralOwnedBytes() == before);
  assert(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)) == report_before);

  auto prepared = state.sidecars.prepare(block, bound);
  const std::uint64_t on_publish = prepared.structuralBytesOnPublish();
  const std::uint64_t pre_publish = state.sidecars.structuralOwnedBytes();
  state.sidecars.publish(prepared);
  assert(state.sidecars.structuralOwnedBytes() == pre_publish + on_publish);
  // Existing module: no structural insertion cost, no growth allowance.
  assert(state.sidecars.insertionStructuralBoundBytes(block.module_name) == 0U);
  bool rejected = false;
  try {
    state.sidecars.checkPreparedStructuralGrowth(0U, 0U);
  } catch (const core::MemoryAdmissionError&) {
    rejected = true;
  }
  assert(rejected);
  // Existing-module replacement is admitted with zero structure bytes.
  core::ModuleSidecarBlock replacement = block;
  replacement.payload.assign(8U, std::byte{0x11});
  auto swap_prepared = state.sidecars.prepare(replacement, 0U);
  assert(swap_prepared.structuralBytesOnPublish() == 0U);
  state.sidecars.publish(swap_prepared);
  assert(state.sidecars.find(block.module_name)->payload.size() == 8U);
}

// Pass 18C1 (R18-02): the structure allocator refuses BEFORE allocating.
// Under a too-small limit prepare() throws MemoryAdmissionError, charges no
// more than the limit, and the live registry (blocks, addresses, structure
// bytes, report) is unchanged; a sufficient limit then succeeds. A second
// insertion relinks the first block without moving it.
void testModuleSidecarRegistryEnforcedGrowthLimit() {
  namespace core = cosmosim::core;
  core::SimulationState state;
  core::ModuleSidecarBlock first{};
  first.module_name = "pass18c1_first_registry_module_with_heap_name";
  first.payload.assign(16U, std::byte{0x01});
  (void)state.sidecars.prepare(first, state.sidecars.structuralAdmissionBytes(first));  // discarded
  auto p1 = state.sidecars.prepare(first, state.sidecars.structuralAdmissionBytes(first));
  state.sidecars.publish(p1);
  const core::ModuleSidecarBlock* first_address = state.sidecars.find(first.module_name);
  assert(first_address != nullptr);

  core::ModuleSidecarBlock second{};
  second.module_name = "pass18c1_second_registry_module_with_heap_name";
  second.payload.assign(24U, std::byte{0x02});
  const std::uint64_t structure_before = state.sidecars.structuralOwnedBytes();
  const auto report_before = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
  for (const std::uint64_t too_small : {std::uint64_t{0U}, std::uint64_t{8U}, std::uint64_t{40U}}) {
    bool refused = false;
    try {
      core::ModuleSidecarRegistry::StructuralGrowthLimit limit(too_small);
      try {
        auto prepared = state.sidecars.prepare(second);
        (void)prepared;
      } catch (const core::MemoryAdmissionError&) {
        refused = true;
      }
      assert(limit.chargedBytes() <= limit.admittedBytes());
    } catch (const std::logic_error&) {
      assert(false && "limit must not nest here");
    }
    assert(refused);
    assert(state.sidecars.size() == 1U);
    assert(state.sidecars.find(first.module_name) == first_address);
    assert(state.sidecars.find(second.module_name) == nullptr);
    assert(state.sidecars.structuralOwnedBytes() == structure_before);
    assert(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)) == report_before);
  }
  // Limits do not nest.
  {
    core::ModuleSidecarRegistry::StructuralGrowthLimit outer(1024U);
    bool nested = false;
    try {
      core::ModuleSidecarRegistry::StructuralGrowthLimit inner(1024U);
    } catch (const std::logic_error&) {
      nested = true;
    }
    assert(nested);
  }
  const std::uint64_t admitted = state.sidecars.structuralAdmissionBytes(second);
  auto p2 = state.sidecars.prepare(second, admitted);
  const std::uint64_t on_publish = p2.structuralBytesOnPublish();
  state.sidecars.publish(p2);
  assert(state.sidecars.structuralOwnedBytes() == structure_before + on_publish);
  assert(state.sidecars.find(first.module_name) == first_address);  // relinked, not moved
  assert(state.sidecars.find(second.module_name)->payload.size() == 24U);
  // take(): node extraction, block moved out intact.
  auto taken = state.sidecars.take(second.module_name);
  assert(taken.has_value() && taken->payload.size() == 24U && taken->module_name == second.module_name);
  assert(state.sidecars.find(second.module_name) == nullptr && state.sidecars.size() == 1U);
  assert(!state.sidecars.take("absent_module").has_value());
  // Particle-indexed blocks: validation scratch is part of the admission.
  core::ModuleSidecarBlock indexed{};
  indexed.module_name = "pass18c1_particle_indexed_registry_module";
  indexed.particle_indexed = true;
  indexed.row_stride_bytes = 8U;
  for (std::uint64_t id = 1U; id <= 64U; ++id) indexed.particle_id_by_row.push_back(id);
  indexed.payload.assign(8U * 64U, std::byte{0x03});
  const std::uint64_t indexed_admission = state.sidecars.structuralAdmissionBytes(indexed);
  assert(indexed_admission > state.sidecars.insertionStructuralBoundBytes(indexed.module_name));
  bool scratch_refused = false;
  try {
    (void)state.sidecars.prepare(indexed, state.sidecars.insertionStructuralBoundBytes(indexed.module_name) / 4U);
  } catch (const core::MemoryAdmissionError&) {
    scratch_refused = true;
  }
  assert(scratch_refused);
  auto p3 = state.sidecars.prepare(indexed, indexed_admission);
  state.sidecars.publish(p3);
  assert(state.sidecars.size() == 2U);
}

// Pass 18C1 (R18-02): the allocation-free V02 controller formatter must be
// byte-identical to the previous std::ostringstream precision(17) record
// (persisted in restarts), round-trip, and refuse an undersized buffer.
std::string referenceV02Record(const cosmosim::core::V02ControlState& c) {
  std::ostringstream text;
  text.precision(17);
  text << "module=chui_v02_joint_error_resource_control\n"
       << "epoch=" << c.epoch << '\n'
       << "chemistry_promotion_bias=" << c.chemistry_promotion_bias << '\n'
       << "last_shadow_species_error=" << c.last_shadow_species_error << '\n'
       << "last_shadow_samples=" << c.last_shadow_samples << '\n'
       << "last_shadow_ion_error=" << c.last_shadow_ion_error << '\n'
       << "last_shadow_ion_samples=" << c.last_shadow_ion_samples << '\n'
       << "chemistry_detailed_rows=" << c.chemistry_detailed_rows << '\n'
       << "chemistry_total_rows=" << c.chemistry_total_rows << '\n'
       << "chemistry_promoted_last_interval=" << c.chemistry_promoted_last_interval << '\n'
       << "last_headroom_bytes=" << c.last_headroom_bytes << '\n'
       << "chemistry_growth_reserve_bytes=" << c.chemistry_growth_reserve_bytes << '\n'
       << "optional_amr_budget_bytes=" << c.optional_amr_budget_bytes << '\n'
       << "optional_amr_requests=" << c.optional_amr_requests << '\n'
       << "optional_amr_admitted=" << c.optional_amr_admitted << '\n'
       << "optional_benefit_floor=" << c.optional_benefit_floor << '\n';
  return text.str();
}

void testV02ControllerRecordIsAllocationFreeAndByteIdentical() {
  namespace core = cosmosim::core;
  std::vector<core::V02ControlState> cases(4);
  cases[1].epoch = 7U;
  cases[1].chemistry_promotion_bias = 0.1;
  cases[1].last_shadow_species_error = 1.0e-300;
  cases[1].last_shadow_ion_error = 3.0 / 7.0;
  cases[1].optional_benefit_floor = 1.25;
  cases[1].chemistry_total_rows = 1000U;
  cases[1].chemistry_detailed_rows = 999U;
  cases[2].chemistry_promotion_bias = 123456789.123456789;
  cases[2].optional_benefit_floor = 16.0;
  cases[2].last_shadow_species_error = 2.2250738585072014e-308;
  // Worst case: every unsigned field at its maximum width and long doubles.
  constexpr std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
  cases[3].epoch = max;
  cases[3].last_shadow_samples = max;
  cases[3].last_shadow_ion_samples = max;
  cases[3].chemistry_total_rows = max;
  cases[3].chemistry_detailed_rows = max;
  cases[3].chemistry_promoted_last_interval = max;
  cases[3].last_headroom_bytes = max;
  cases[3].chemistry_growth_reserve_bytes = max;
  cases[3].optional_amr_budget_bytes = max;
  cases[3].optional_amr_requests = max;
  cases[3].optional_amr_admitted = max;
  cases[3].chemistry_promotion_bias = 1.2345678901234567e-299;
  cases[3].last_shadow_species_error = 1.7976931348623157e+308;
  cases[3].last_shadow_ion_error = 9.8765432109876543e-301;
  cases[3].optional_benefit_floor = 1.0000000000000002;
  for (const auto& control : cases) {
    std::array<char, core::k_v02_control_record_capacity_bytes> buffer{};
    const std::size_t length = core::formatV02ControlRecord(control, buffer);
    assert(std::string(buffer.data(), length) == referenceV02Record(control));
    core::SimulationState state;
    core::storeV02ControlState(state, control);
    const core::ModuleSidecarBlock* block = state.sidecars.find(core::k_v02_control_module);
    assert(block != nullptr && block->payload.size() == length);
    assert(core::moduleSidecarBlockOwnedBytes(*block) <=
           core::k_v02_control_record_heap_bound_bytes + sizeof(core::ModuleSidecarBlock));
    const core::V02ControlState loaded = core::loadV02ControlState(state);
    assert(loaded.epoch == control.epoch && loaded.optional_benefit_floor == control.optional_benefit_floor &&
           loaded.last_shadow_ion_error == control.last_shadow_ion_error);
  }
  std::array<char, 64> small{};
  bool refused = false;
  try {
    (void)core::formatV02ControlRecord(cases[3], small);
  } catch (const std::length_error&) {
    refused = true;
  }
  assert(refused);
}

int main() {
  testModuleSidecarRegistryStructuralAccounting();
  testModuleSidecarRegistryEnforcedGrowthLimit();
  testV02ControllerRecordIsAllocationFreeAndByteIdentical();
  static_assert(
      std::is_same_v<decltype(cosmosim::core::SimulationState{}.particles), cosmosim::core::ParticleSoa>,
      "SimulationState::particles must remain the authoritative persistent particle hot-lane owner");
  static_assert(
      !HasPersistentAccelerationLanes<cosmosim::core::ParticleSoa>,
      "Persistent acceleration lanes are forbidden in ParticleSoa; acceleration must remain transient scratch/output");

  static_assert(
      sizeof(cosmosim::core::GravityParticleKernelView) ==
          sizeof(std::span<std::uint32_t>) + (7 * sizeof(std::span<double>)) + sizeof(std::uint64_t),
      "GravityParticleKernelView hot contract changed: unexpected extra field(s)");
  static_assert(
      sizeof(cosmosim::core::HydroCellKernelView) ==
          sizeof(std::span<std::uint32_t>) + sizeof(std::span<std::uint64_t>) +
              sizeof(std::span<std::uint32_t>) + (6 * sizeof(std::span<double>)) +
              (2 * sizeof(std::uint64_t)),
      "HydroCellKernelView hot contract changed: unexpected extra field(s)");

  {
    cosmosim::core::SimulationState generation_fixture;
    const std::uint64_t initial_gravity_generation =
        generation_fixture.gravitySourceGeneration();
    generation_fixture.resizeParticles(3U);
    generation_fixture.resizeCells(2U);
    assert(generation_fixture.particleIndexGeneration() == 1U);
    assert(generation_fixture.cellIndexGeneration() == 1U);
    assert(generation_fixture.gravitySourceGeneration() ==
           initial_gravity_generation);
    generation_fixture.bumpGravitySourceGeneration();
    assert(generation_fixture.gravitySourceGeneration() ==
           initial_gravity_generation + 1U);
  }

  {
    // A fully zero geometry tuple is the documented legacy fixed-patch
    // compatibility sentinel. Partial geometry must still be rejected.
    cosmosim::core::PatchSoa patch_fixture;
    patch_fixture.resize(1U);
    patch_fixture.patch_id[0] = 9001U;
    patch_fixture.cell_count[0] = 8U;
    assert(patch_fixture.isConsistent());

    patch_fixture.extent_x_comoving[0] = -1.0;
    assert(!patch_fixture.isConsistent());

    patch_fixture.extent_x_comoving[0] = 1.0;
    assert(!patch_fixture.isConsistent());

    patch_fixture.extent_y_comoving[0] = 1.0;
    patch_fixture.extent_z_comoving[0] = 1.0;
    patch_fixture.cell_dim_x[0] = 2U;
    patch_fixture.cell_dim_y[0] = 2U;
    patch_fixture.cell_dim_z[0] = 2U;
    assert(patch_fixture.isConsistent());
  }

  cosmosim::core::SimulationState state;
  state.resizeParticles(5);
  state.resizeCells(3);
  state.resizePatches(1);

  for (std::size_t i = 0; i < 5; ++i) {
    state.particle_sidecar.particle_id[i] = 1000 + i;
    state.particle_sidecar.species_tag[i] =
        static_cast<std::uint32_t>((i < 2) ? cosmosim::core::ParticleSpecies::kDarkMatter
                                           : cosmosim::core::ParticleSpecies::kStar);
    state.particles.position_x_comoving[i] = static_cast<double>(i);
    state.particles.position_y_comoving[i] = static_cast<double>(i + 1);
    state.particles.position_z_comoving[i] = static_cast<double>(i + 2);
    state.particles.velocity_x_peculiar[i] = 0.1;
    state.particles.velocity_y_peculiar[i] = 0.2;
    state.particles.velocity_z_peculiar[i] = 0.3;
    state.particles.mass_code[i] = 1.0;
    state.particles.time_bin[i] = static_cast<std::uint8_t>(i % 3);
  }
  state.species.count_by_species = {2, 0, 3, 0, 0};

  state.star_particles.resize(3);
  for (std::size_t i = 0; i < 3; ++i) {
    state.star_particles.particle_index[i] = static_cast<std::uint32_t>(i + 2);
    state.star_particles.formation_scale_factor[i] = 0.5;
    state.star_particles.birth_mass_code[i] = 1.1;
    state.star_particles.metallicity_mass_fraction[i] = 0.02;
  }

  state.patches.patch_id[0] = 42;
  state.patches.level[0] = 0;
  state.patches.first_cell[0] = 0;
  state.patches.cell_count[0] = 3;

  for (std::size_t i = 0; i < 3; ++i) {
    state.cells.center_x_comoving[i] = static_cast<double>(i);
    state.cells.center_y_comoving[i] = static_cast<double>(i) + 0.5;
    state.cells.center_z_comoving[i] = static_cast<double>(i) + 1.0;
    state.cells.mass_code[i] = 3.0;
    state.cells.time_bin[i] = 1;
    state.cells.patch_index[i] = 0;

    state.gas_cells.density_code[i] = 10.0 + static_cast<double>(i);
    state.gas_cells.pressure_code[i] = 1.0 + static_cast<double>(i);
    state.gas_cells.internal_energy_code[i] = 0.1 + static_cast<double>(i);
    state.gas_cells.temperature_code[i] = 100.0 + static_cast<double>(i);
    state.gas_cells.sound_speed_code[i] = 2.0;
  }

  const cosmosim::core::SimulationState cell_fixture = state;
  state.resizeCells(0);
  state.resizePatches(0);

  state.rebuildSpeciesIndex();
  assert(state.particle_species_index.count(cosmosim::core::ParticleSpecies::kDarkMatter) == 2);
  assert(state.particle_species_index.count(cosmosim::core::ParticleSpecies::kStar) == 3);
  assert(state.particle_species_index.localIndex(4) == 2);
  assert(state.particle_species_index.globalIndex(cosmosim::core::ParticleSpecies::kStar, 1) == 3);

  assert(state.validateOwnershipInvariants());
  assert(state.validateUniqueParticleIds());

  state.metadata.run_name = "unit_state";
  state.metadata.normalized_config_hash = 1234;
  state.metadata.normalized_config_hash_hex = "0x4d2";
  state.metadata.step_index = 17;
  state.metadata.scale_factor = 0.5;

  state.metadata.run_name = "  alpha\nbeta=gamma\t\\delta  ";
  state.metadata.normalized_config_hash_hex = " hash=with\ttab ";
  state.metadata.snapshot_stem = "snap\rname";
  state.metadata.restart_stem = "restart=\\stem";
  const std::string serialized = state.metadata.serialize();
  const auto parsed = cosmosim::core::StateMetadata::deserialize(serialized);
  assert(parsed.run_name == state.metadata.run_name);
  assert(parsed.normalized_config_hash == state.metadata.normalized_config_hash);
  assert(parsed.normalized_config_hash_hex == state.metadata.normalized_config_hash_hex);
  assert(parsed.step_index == state.metadata.step_index);
  assert(parsed.scale_factor == state.metadata.scale_factor);
  assert(parsed.snapshot_stem == state.metadata.snapshot_stem);
  assert(parsed.restart_stem == state.metadata.restart_stem);

  cosmosim::core::StateMetadata legacy_metadata = state.metadata;
  legacy_metadata.schema_version = 2;
  legacy_metadata.run_name = "legacy_run";
  legacy_metadata.normalized_config_hash_hex = "legacy_hash";
  legacy_metadata.snapshot_stem = "snapshot";
  legacy_metadata.restart_stem = "restart";
  const auto legacy_roundtrip = cosmosim::core::StateMetadata::deserialize(legacy_metadata.serialize());
  assert(legacy_roundtrip.schema_version == 2U);
  assert(legacy_roundtrip.run_name == legacy_metadata.run_name);

  bool metadata_threw = false;
  try {
    (void)cosmosim::core::StateMetadata::deserialize(serialized + "run_name=duplicate\n");
  } catch (const std::invalid_argument&) {
    metadata_threw = true;
  }
  assert(metadata_threw);
  metadata_threw = false;
  try {
    (void)cosmosim::core::StateMetadata::deserialize(serialized + "unknown_key=value\n");
  } catch (const std::invalid_argument&) {
    metadata_threw = true;
  }
  assert(metadata_threw);

  auto replace_metadata_line = [](std::string text, const std::string& key, const std::string& replacement) {
    const std::string prefix = key + "=";
    const auto begin = text.find(prefix);
    assert(begin != std::string::npos);
    const auto end = text.find('\n', begin);
    assert(end != std::string::npos);
    text.replace(begin, end - begin, prefix + replacement);
    return text;
  };
  metadata_threw = false;
  try {
    (void)cosmosim::core::StateMetadata::deserialize(
        replace_metadata_line(serialized, "run_name", "bad\\q"));
  } catch (const std::invalid_argument&) {
    metadata_threw = true;
  }
  assert(metadata_threw);
  metadata_threw = false;
  try {
    (void)cosmosim::core::StateMetadata::deserialize(
        replace_metadata_line(serialized, "run_name", "dangling\\"));
  } catch (const std::invalid_argument&) {
    metadata_threw = true;
  }
  assert(metadata_threw);

  std::string nonfinite_metadata = serialized;
  const std::string scale_entry = "scale_factor=0.5";
  const auto scale_offset = nonfinite_metadata.find(scale_entry);
  assert(scale_offset != std::string::npos);
  nonfinite_metadata.replace(scale_offset, scale_entry.size(), "scale_factor=nan");
  metadata_threw = false;
  try {
    (void)cosmosim::core::StateMetadata::deserialize(nonfinite_metadata);
  } catch (const std::invalid_argument&) {
    metadata_threw = true;
  }
  assert(metadata_threw);

  const auto packet = state.packSpeciesTransferPacket(cosmosim::core::ParticleSpecies::kStar);
  assert(packet.particle_id.size() == 3);
  assert(packet.particle_id[0] == 1002);
  for (std::size_t i = 0; i < packet.particle_id.size(); ++i) {
    const auto global = state.particle_species_index.globalIndex(
        cosmosim::core::ParticleSpecies::kStar,
        static_cast<std::uint32_t>(i));
    assert(packet.particle_id[i] == state.particle_sidecar.particle_id[global]);
    assert(packet.owning_rank[i] == state.particle_sidecar.owning_rank[global]);
    assert(packet.mass_code[i] == state.particles.mass_code[global]);
  }

  cosmosim::core::TransientStepWorkspace workspace;
  const std::array<std::uint32_t, 2> particle_indices{1, 3};
  auto particle_view = cosmosim::core::buildParticleActiveView(state, particle_indices, workspace);
  assert(particle_view.size() == 2);
  assert(particle_view.source_particle_index_generation == state.particleIndexGeneration());
  assert(particle_view.particle_id[0] == 1001);
  assert(particle_view.position_x_comoving[1] == 3.0);

  const std::array<std::uint32_t, 1> cell_indices{2};
  auto cell_view = cosmosim::core::buildCellActiveView(cell_fixture, cell_indices, workspace);
  assert(cell_view.size() == 1);
  assert(cell_view.source_cell_index_generation == cell_fixture.cellIndexGeneration());
  assert(cell_view.density_code[0] == 12.0);

  const std::array<std::uint32_t, 2> kernel_particle_indices{0, 2};
  const auto particle_id_before = state.particle_sidecar.particle_id;
  auto gravity_view =
      cosmosim::core::buildGravityParticleKernelView(state, kernel_particle_indices, workspace);
  gravity_view.position_x_comoving[0] = 9.0;
  gravity_view.mass_code[1] = 8.0;
  cosmosim::core::scatterGravityParticleKernelView(gravity_view, state);
  assert(state.particles.position_x_comoving[0] == 9.0);
  assert(state.particles.mass_code[2] == 8.0);
  assert(state.particle_sidecar.particle_id == particle_id_before);

  cosmosim::core::SimulationState hydro_fixture;
  hydro_fixture.resizeParticles(3);
  hydro_fixture.resizeCells(3);
  hydro_fixture.resizePatches(1);
  hydro_fixture.patches.patch_id[0] = 7;
  hydro_fixture.patches.first_cell[0] = 0;
  hydro_fixture.patches.cell_count[0] = 3;
  for (std::size_t i = 0; i < 3; ++i) {
    hydro_fixture.particle_sidecar.particle_id[i] = 2000 + i;
    hydro_fixture.particle_sidecar.species_tag[i] =
        static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kGas);
    hydro_fixture.particle_sidecar.owning_rank[i] = 0;
    hydro_fixture.cells.center_x_comoving[i] = cell_fixture.cells.center_x_comoving[i];
    hydro_fixture.cells.center_y_comoving[i] = cell_fixture.cells.center_y_comoving[i];
    hydro_fixture.cells.center_z_comoving[i] = cell_fixture.cells.center_z_comoving[i];
    hydro_fixture.cells.mass_code[i] = cell_fixture.cells.mass_code[i];
    hydro_fixture.cells.patch_index[i] = 0;
    hydro_fixture.gas_cells.density_code[i] = cell_fixture.gas_cells.density_code[i];
    hydro_fixture.gas_cells.pressure_code[i] = cell_fixture.gas_cells.pressure_code[i];
  }
  hydro_fixture.species.count_by_species = {0, 3, 0, 0, 0};
  hydro_fixture.rebuildSpeciesIndex();
  hydro_fixture.refreshGasCellIdentityFromParticleOrder();
  const std::array<std::uint32_t, 2> kernel_cell_indices{0, 1};
  auto hydro_view = cosmosim::core::buildHydroCellKernelView(hydro_fixture, kernel_cell_indices, workspace);
  hydro_view.center_x_comoving[1] = 44.0;
  hydro_view.density_code[0] = 55.0;
  hydro_view.pressure_code[1] = 66.0;
  cosmosim::core::scatterHydroCellKernelView(hydro_view, hydro_fixture);
  assert(hydro_fixture.cells.center_x_comoving[1] == 44.0);
  assert(hydro_fixture.gas_cells.density_code[0] == 55.0);
  assert(hydro_fixture.gas_cells.pressure_code[1] == 66.0);

  {
    // test_workspace_reuse_preserves_capacity_without_exposing_stale_rows:
    // clear() releases view sizes and scratch offsets, but keeps vector capacity for hot-loop reuse.
    cosmosim::core::TransientStepWorkspace reuse_workspace;
    const std::array<std::uint32_t, 3> wide_particles{0, 1, 2};
    const auto wide_view = cosmosim::core::buildGravityParticleKernelView(state, wide_particles, reuse_workspace);
    assert(wide_view.size() == wide_particles.size());
    const auto particle_capacity = reuse_workspace.particle_position_x_comoving.capacity();
    const auto index_capacity = reuse_workspace.gravity_particle_index.capacity();
    reuse_workspace.clear();
    assert(reuse_workspace.particle_position_x_comoving.empty());
    assert(reuse_workspace.gravity_particle_index.empty());
    assert(reuse_workspace.particle_position_x_comoving.capacity() == particle_capacity);
    assert(reuse_workspace.gravity_particle_index.capacity() == index_capacity);
    const std::array<std::uint32_t, 1> narrow_particles{4};
    const auto narrow_view =
        cosmosim::core::buildGravityParticleKernelView(state, narrow_particles, reuse_workspace);
    assert(narrow_view.size() == narrow_particles.size());
    assert(reuse_workspace.particle_position_x_comoving.capacity() == particle_capacity);
    assert(reuse_workspace.gravity_particle_index.capacity() == index_capacity);
    assert(narrow_view.particle_index[0] == narrow_particles[0]);
  }

  {
    // test_active_set_cache_invalidation: stale compact views fail loudly on index-space mutation.
    cosmosim::core::SimulationState particle_state = state;
    particle_state.resizeCells(0);
    cosmosim::core::TransientStepWorkspace stale_workspace;
    const std::array<std::uint32_t, 2> stale_particle_indices{0, 1};
    auto stale_gravity_view =
        cosmosim::core::buildGravityParticleKernelView(particle_state, stale_particle_indices, stale_workspace);
    const auto reorder_map =
        cosmosim::core::buildParticleReorderMap(particle_state, cosmosim::core::ParticleReorderMode::kBySfcKey);
    cosmosim::core::reorderParticles(particle_state, reorder_map);
    bool stale_particle_threw = false;
    try {
      cosmosim::core::scatterGravityParticleKernelView(stale_gravity_view, particle_state);
    } catch (const std::runtime_error&) {
      stale_particle_threw = true;
    }
    assert(stale_particle_threw);
  }

  {
    cosmosim::core::SimulationState cell_state;
    cell_state.resizeParticles(3);
    cell_state.resizeCells(3);
    cell_state.species.count_by_species = {0, 3, 0, 0, 0};
    for (std::size_t i = 0; i < cell_state.particles.size(); ++i) {
      cell_state.particle_sidecar.particle_id[i] = 8000 + i;
      cell_state.particle_sidecar.species_tag[i] =
          static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kGas);
    }
    for (std::size_t i = 0; i < cell_state.cells.size(); ++i) {
      cell_state.cells.center_x_comoving[i] = static_cast<double>(100 + i);
      cell_state.cells.center_y_comoving[i] = static_cast<double>(110 + i);
      cell_state.cells.center_z_comoving[i] = static_cast<double>(120 + i);
      cell_state.cells.mass_code[i] = static_cast<double>(130 + i);
      cell_state.gas_cells.density_code[i] = static_cast<double>(140 + i);
      cell_state.gas_cells.pressure_code[i] = static_cast<double>(150 + i);
    }
    cell_state.rebuildSpeciesIndex();
    cell_state.refreshGasCellIdentityFromParticleOrder();
    cosmosim::core::TransientStepWorkspace stale_workspace;
    const std::array<std::uint32_t, 2> stale_cell_indices{0, 1};
    auto stale_hydro_view = cosmosim::core::buildHydroCellKernelView(cell_state, stale_cell_indices, stale_workspace);
    cell_state.resizeCells(2);
    bool stale_cell_threw = false;
    try {
      cosmosim::core::scatterHydroCellKernelView(stale_hydro_view, cell_state);
    } catch (const std::runtime_error&) {
      stale_cell_threw = true;
    }
    assert(stale_cell_threw);
  }

  {
    // test_active_set_no_competing_builders: solver-local views derive from authoritative active indices.
    cosmosim::core::SimulationState derivation_state;
    derivation_state.resizeParticles(4);
    derivation_state.resizeCells(2);
    for (std::size_t i = 0; i < derivation_state.particles.size(); ++i) {
      derivation_state.particle_sidecar.particle_id[i] = 4000 + i;
      derivation_state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(
          i < derivation_state.cells.size() ? cosmosim::core::ParticleSpecies::kGas
                                            : cosmosim::core::ParticleSpecies::kDarkMatter);
      derivation_state.particles.position_x_comoving[i] = static_cast<double>(10 + i);
      derivation_state.particles.mass_code[i] = static_cast<double>(20 + i);
    }
    derivation_state.species.count_by_species = {2, 2, 0, 0, 0};
    for (std::size_t i = 0; i < derivation_state.cells.size(); ++i) {
      derivation_state.cells.center_x_comoving[i] = static_cast<double>(30 + i);
      derivation_state.gas_cells.density_code[i] = static_cast<double>(40 + i);
    }
    derivation_state.rebuildSpeciesIndex();
    derivation_state.refreshGasCellIdentityFromParticleOrder();
    const std::array<std::uint32_t, 2> authoritative_particle_indices{1, 3};
    const std::array<std::uint32_t, 1> authoritative_cell_indices{1};
    cosmosim::core::TransientStepWorkspace derivation_workspace;
    const auto particle_active =
        cosmosim::core::buildParticleActiveView(derivation_state, authoritative_particle_indices, derivation_workspace);
    assert(particle_active.source_particle_index_generation == derivation_state.particleIndexGeneration());
    const auto gravity_active =
        cosmosim::core::buildGravityParticleKernelView(
            derivation_state,
            authoritative_particle_indices,
            derivation_workspace);
    assert(gravity_active.size() == particle_active.size());
    assert(gravity_active.position_x_comoving[0] == particle_active.position_x_comoving[0]);
    assert(gravity_active.mass_code[1] == particle_active.mass_code[1]);

    const auto cell_active =
        cosmosim::core::buildCellActiveView(derivation_state, authoritative_cell_indices, derivation_workspace);
    assert(cell_active.source_cell_index_generation == derivation_state.cellIndexGeneration());
    const auto hydro_active =
        cosmosim::core::buildHydroCellKernelView(derivation_state, authoritative_cell_indices, derivation_workspace);
    assert(hydro_active.size() == cell_active.size());
    assert(hydro_active.center_x_comoving[0] == cell_active.center_x_comoving[0]);
    assert(hydro_active.density_code[0] == cell_active.density_code[0]);
  }

  bool threw = false;
  try {
    const std::array<std::uint32_t, 1> bad_indices{8};
    (void)cosmosim::core::buildParticleActiveView(state, bad_indices, workspace);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  assert(threw);

  state.particle_sidecar.particle_id[1] = state.particle_sidecar.particle_id[0];
  state.notifyParticleIdentityMutation();
  assert(!state.validateUniqueParticleIds());
  state.particle_sidecar.particle_id[1] = 1001;
  state.notifyParticleIdentityMutation();
  assert(state.validateUniqueParticleIds());
  // Without notification an in-place rewrite would reuse the certificate.
  assert(state.hasCertifiedUniqueParticleIds());
  state.notifyParticleIdentityMutation();
  assert(!state.hasCertifiedUniqueParticleIds());

  state.species.count_by_species = {3, 0, 2, 0, 0};
  assert(!state.validateOwnershipInvariants());
  state.species.count_by_species = {2, 0, 3, 0, 0};
  assert(state.validateOwnershipInvariants());

  state.star_particles.resize(0);
  assert(!state.validateOwnershipInvariants());
  state.star_particles.resize(3);
  for (std::size_t i = 0; i < 3; ++i) {
    state.star_particles.particle_index[i] = static_cast<std::uint32_t>(i + 2);
    state.star_particles.formation_scale_factor[i] = 0.5;
    state.star_particles.birth_mass_code[i] = 1.1;
    state.star_particles.metallicity_mass_fraction[i] = 0.02;
  }
  assert(state.validateOwnershipInvariants());

  state.star_particles.particle_index[1] = 2;
  assert(!state.validateOwnershipInvariants());

  state.star_particles.particle_index[1] = 3;
  assert(state.validateOwnershipInvariants());

  const std::vector<std::uint32_t> outbound_indices = {3};
  auto outbound_records = state.packParticleMigrationRecords(outbound_indices, makeMigrationScheduler(state));
  assert(outbound_records.size() == 1);
  assert(outbound_records[0].particle_id == 1003);
  outbound_records[0].owning_rank = 0;
  state.particle_sidecar.owning_rank[1] = 1;

  cosmosim::core::ParticleMigrationRecord inbound_record;
  inbound_record.particle_id = 9090;
  inbound_record.sfc_key = 777;
  inbound_record.species_tag = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kStar);
  inbound_record.particle_flags = 42;
  inbound_record.owning_rank = 0;
  inbound_record.position_x_comoving = 11.0;
  inbound_record.position_y_comoving = 12.0;
  inbound_record.position_z_comoving = 13.0;
  inbound_record.velocity_x_peculiar = 1.0;
  inbound_record.velocity_y_peculiar = 2.0;
  inbound_record.velocity_z_peculiar = 3.0;
  inbound_record.mass_code = 9.5;
  inbound_record.time_bin = 2;
  inbound_record.has_star_fields = true;
  inbound_record.star_fields.formation_scale_factor = 0.75;
  inbound_record.star_fields.birth_mass_code = 5.0;
  inbound_record.star_fields.metallicity_mass_fraction = 0.04;
  inbound_record.star_fields.stellar_age_years_last = 1.0e7;

  cosmosim::core::ParticleMigrationCommit commit;
  commit.world_rank = 0;
  commit.outbound_local_indices = outbound_indices;
  commit.inbound_records = {inbound_record};
  commit.stale_local_ghost_indices = {1};
  state.commitParticleMigration(commit);

  assert(state.validateOwnershipInvariants());
  assert(state.particles.size() == 4);
  assert(state.particle_sidecar.owning_rank[3] == 0);
  assert(state.particle_sidecar.particle_id[3] == 9090);
  assert(state.star_particles.size() == 3);
  assert(state.species.count_by_species[static_cast<std::size_t>(cosmosim::core::ParticleSpecies::kStar)] == 3);

  bool found_migrated_star = false;
  for (std::size_t row = 0; row < state.star_particles.size(); ++row) {
    const auto particle_index = state.star_particles.particle_index[row];
    if (state.particle_sidecar.particle_id[particle_index] == 9090) {
      found_migrated_star = true;
      assert(state.star_particles.formation_scale_factor[row] == 0.75);
      assert(state.star_particles.birth_mass_code[row] == 5.0);
    }
  }
  assert(found_migrated_star);

  // End-to-end local-index capacity helpers must fail before uint32 narrowing.
  assert(cosmosim::core::checkedLocalParticleRow(
             cosmosim::core::kMaxLocalParticleCount - 1U, "test particle capacity") ==
         std::numeric_limits<std::uint32_t>::max() - 1U);
  assert(cosmosim::core::checkedLocalCellRow(
             cosmosim::core::kMaxLocalCellCount - 1U, "test cell capacity") ==
         std::numeric_limits<std::uint32_t>::max() - 1U);
  assert(cosmosim::core::checkedLocalPatchCellCount(
             cosmosim::core::kMaxLocalCellCount, "test patch cell capacity") ==
         std::numeric_limits<std::uint32_t>::max());
  if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
    bool capacity_threw = false;
    try {
      (void)cosmosim::core::checkedLocalParticleRow(
          cosmosim::core::kMaxLocalParticleCount + 1U, "test particle overflow");
    } catch (const std::length_error&) {
      capacity_threw = true;
    }
    assert(capacity_threw);

    capacity_threw = false;
    try {
      (void)cosmosim::core::checkedLocalCountAdd(
          cosmosim::core::kMaxLocalCellCount,
          1U,
          cosmosim::core::kMaxLocalCellCount,
          "cell",
          "test migration total overflow");
    } catch (const std::length_error&) {
      capacity_threw = true;
    }
    assert(capacity_threw);
  }

  return 0;
}
