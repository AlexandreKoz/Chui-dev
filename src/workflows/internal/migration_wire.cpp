#include "workflows/internal/migration_wire.hpp"

#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/core/memory_governor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cosmosim::workflows::internal::migration_wire {
namespace {

// v8 field widths, excluding variable lanes. Keep these in sync with the
// corresponding append functions so preflight needs no representative arrays.
constexpr std::size_t k_gas_fields_wire_bytes = 158U;
constexpr std::size_t k_gas_scheduler_wire_bytes = 18U;
constexpr std::size_t k_amr_patch_fixed_wire_bytes = 128U;
constexpr std::size_t k_pending_flux_wire_bytes = 219U;
constexpr std::size_t k_temporal_history_fixed_wire_bytes = 50U;
constexpr std::size_t k_temporal_history_cell_wire_bytes = 128U;

// Pass 17A2 (M16-02): the writer has three modes sharing one traversal of the
// record, so the wire layout has exactly one definition:
//  - owning: appends to an internal vector (legacy whole-record encode);
//  - digest: counts the logical length and folds every byte into FNV-1a-64
//    without storing anything (no allocation);
//  - window: counts the logical position and stores only the bytes inside
//    [window_begin, window_begin + window.size()) into caller-provided bounded
//    storage (the fragment payload region of the one wire buffer).
class WireWriter {
 public:
  WireWriter() = default;

  static WireWriter digest() {
    WireWriter writer;
    writer.m_mode = Mode::kDigest;
    return writer;
  }

  static WireWriter window(std::size_t window_begin, std::span<std::uint8_t> window_bytes) {
    WireWriter writer;
    writer.m_mode = Mode::kWindow;
    writer.m_window_begin = window_begin;
    writer.m_window = window_bytes;
    return writer;
  }

  void u8(std::uint8_t value) { put(value); }

  void u16(std::uint16_t value) {
    if (skipWindow(2U)) return;
    for (unsigned shift = 0; shift < 16U; shift += 8U) {
      put(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }

  void u32(std::uint32_t value) {
    if (skipWindow(4U)) return;
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
      put(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }

  void i32(std::int32_t value) { u32(std::bit_cast<std::uint32_t>(value)); }

  void u64(std::uint64_t value) {
    if (skipWindow(8U)) return;
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
      put(static_cast<std::uint8_t>((value >> shift) & 0xffULL));
    }
  }

  void f64(double value) { u64(std::bit_cast<std::uint64_t>(value)); }

  void string(std::string_view value) {
    u64(static_cast<std::uint64_t>(value.size()));
    bytes(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(value.data()), value.size()));
  }

  void bytePayload(std::span<const std::byte> value) {
    u64(static_cast<std::uint64_t>(value.size()));
    bytes(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(value.data()), value.size()));
  }

  void bytes(std::span<const std::uint8_t> value) {
    if (m_mode == Mode::kOwning) {
      m_bytes.insert(m_bytes.end(), value.begin(), value.end());
      m_position += value.size();
      return;
    }
    if (skipWindow(value.size())) return;
    for (const std::uint8_t byte : value) put(byte);
  }

  // Pass 20B: a section of `count` fixed-size elements of `element_bytes`
  // each. In window mode only the elements intersecting the window are
  // emitted (the others advance the position), so a range costs O(range).
  template <class Emit>
  void elements(std::uint64_t count, std::uint64_t element_bytes, Emit&& emit) {
    if (m_mode != Mode::kWindow) {
      for (std::uint64_t i = 0U; i < count; ++i) emit(i);
      return;
    }
    const std::uint64_t window_end = m_window_begin + m_window.size();
    std::uint64_t i = 0U;
    if (m_position < m_window_begin && element_bytes != 0U) {
      i = std::min(count, (m_window_begin - m_position) / element_bytes);
      m_position += i * element_bytes;
    }
    for (; i < count && m_position < window_end; ++i) emit(i);
    m_position += (count - i) * element_bytes;
  }

  [[nodiscard]] std::vector<std::uint8_t> take() && { return std::move(m_bytes); }
  [[nodiscard]] std::uint64_t position() const noexcept { return m_position; }
  [[nodiscard]] std::uint64_t digestValue() const noexcept { return m_digest; }

 private:
  enum class Mode : std::uint8_t { kOwning, kDigest, kWindow };

  // Pass 18C2 (M16-02 cursor work): in window mode a field that lies wholly
  // before or after [window_begin, window_begin + size) only advances the
  // logical position (O(1) per field instead of O(1) per byte). Bytes inside
  // the window are produced exactly as before (byte-identical wire image).
  [[nodiscard]] bool skipWindow(std::uint64_t bytes) noexcept {
    if (m_mode != Mode::kWindow) return false;
    const std::uint64_t window_end = m_window_begin + m_window.size();
    if (m_position + bytes <= m_window_begin || m_position >= window_end) {
      m_position += bytes;
      return true;
    }
    return false;
  }

  void put(std::uint8_t value) {
    switch (m_mode) {
      case Mode::kOwning:
        m_bytes.push_back(value);
        break;
      case Mode::kDigest:
        m_digest = (m_digest ^ value) * k_fnv1a64_prime;
        break;
      case Mode::kWindow:
        if (m_position >= m_window_begin && m_position - m_window_begin < m_window.size()) {
          m_window[static_cast<std::size_t>(m_position - m_window_begin)] = value;
        }
        break;
    }
    ++m_position;
  }

  Mode m_mode = Mode::kOwning;
  std::vector<std::uint8_t> m_bytes;
  std::uint64_t m_position = 0U;
  std::uint64_t m_digest = k_fnv1a64_offset_basis;
  std::uint64_t m_window_begin = 0U;
  std::span<std::uint8_t> m_window{};
};

class WireReader {
 public:
  explicit WireReader(std::span<const std::uint8_t> bytes) : m_bytes(bytes) {}

  [[nodiscard]] std::uint8_t u8(std::string_view label) {
    require(sizeof(std::uint8_t), label);
    return m_bytes[m_offset++];
  }

  [[nodiscard]] std::uint16_t u16(std::string_view label) {
    require(sizeof(std::uint16_t), label);
    std::uint16_t value = 0U;
    for (unsigned shift = 0; shift < 16U; shift += 8U) {
      value |= static_cast<std::uint16_t>(m_bytes[m_offset++]) << shift;
    }
    return value;
  }

  [[nodiscard]] std::uint32_t u32(std::string_view label) {
    require(sizeof(std::uint32_t), label);
    std::uint32_t value = 0U;
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
      value |= static_cast<std::uint32_t>(m_bytes[m_offset++]) << shift;
    }
    return value;
  }

  [[nodiscard]] std::int32_t i32(std::string_view label) {
    return std::bit_cast<std::int32_t>(u32(label));
  }

  [[nodiscard]] std::uint64_t u64(std::string_view label) {
    require(sizeof(std::uint64_t), label);
    std::uint64_t value = 0U;
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
      value |= static_cast<std::uint64_t>(m_bytes[m_offset++]) << shift;
    }
    return value;
  }

  [[nodiscard]] double f64(std::string_view label) {
    return std::bit_cast<double>(u64(label));
  }

  [[nodiscard]] std::string string(std::string_view label) {
    const std::uint64_t size64 = u64(label);
    const std::size_t size = core::checkedIntegralNarrow<std::size_t>(size64, label);
    require(size, label);
    std::string result(reinterpret_cast<const char*>(m_bytes.data() + m_offset), size);
    m_offset += size;
    return result;
  }

  [[nodiscard]] std::vector<std::byte> bytePayload(std::string_view label) {
    const std::uint64_t size64 = u64(label);
    const std::size_t size = core::checkedIntegralNarrow<std::size_t>(size64, label);
    require(size, label);
    std::vector<std::byte> result(size);
    if (size != 0U) {
      std::memcpy(result.data(), m_bytes.data() + m_offset, size);
    }
    m_offset += size;
    return result;
  }

  [[nodiscard]] std::span<const std::uint8_t> remainingPayload(std::size_t size, std::string_view label) {
    require(size, label);
    const auto result = m_bytes.subspan(m_offset, size);
    m_offset += size;
    return result;
  }

  [[nodiscard]] bool atEnd() const noexcept { return m_offset == m_bytes.size(); }
  [[nodiscard]] std::size_t remaining() const noexcept { return m_bytes.size() - m_offset; }
  [[nodiscard]] std::size_t offset() const noexcept { return m_offset; }

 private:
  void require(std::size_t size, std::string_view label) const {
    if (size > m_bytes.size() - std::min(m_offset, m_bytes.size())) {
      throw std::runtime_error(
          "migration wire packet truncated while reading " + std::string(label));
    }
  }

  std::span<const std::uint8_t> m_bytes;
  std::size_t m_offset = 0U;
};

void appendRequirement(WireWriter& out, const core::ModuleSidecarRequirement& requirement) {
  out.u32(static_cast<std::uint32_t>(requirement.kind));
  out.u32(requirement.species_mask);
  out.u32(requirement.particle_flags_mask);
  out.f64(requirement.threshold_code);
}

core::ModuleSidecarRequirement readRequirement(WireReader& in) {
  core::ModuleSidecarRequirement requirement;
  requirement.kind = static_cast<core::ModuleSidecarRequirementKind>(in.u32("module_requirement_kind"));
  requirement.species_mask = in.u32("module_requirement_species_mask");
  requirement.particle_flags_mask = in.u32("module_requirement_particle_flags_mask");
  requirement.threshold_code = in.f64("module_requirement_threshold_code");
  return requirement;
}

void appendModulePayload(WireWriter& out, const core::ModuleParticleSidecarPayload& payload) {
  out.string(payload.module_name);
  out.u32(payload.schema_version);
  out.u32(payload.row_stride_bytes);
  out.u32(payload.required_species_mask);
  appendRequirement(out, payload.requirement);
  out.bytePayload(std::span<const std::byte>(payload.payload.data(), payload.payload.size()));
}

core::ModuleParticleSidecarPayload readModulePayload(WireReader& in) {
  core::ModuleParticleSidecarPayload payload;
  payload.module_name = in.string("module_name");
  payload.schema_version = in.u32("module_schema_version");
  payload.row_stride_bytes = in.u32("module_row_stride_bytes");
  payload.required_species_mask = in.u32("module_required_species_mask");
  payload.requirement = readRequirement(in);
  payload.payload = in.bytePayload("module_payload");
  return payload;
}

void appendSchedulerFields(WireWriter& out, const core::SchedulerMigrationFields& fields) {
  out.u8(fields.bin_index);
  out.u64(fields.next_activation_tick);
  out.u8(fields.pending_bin_index);
}

core::SchedulerMigrationFields readSchedulerFields(WireReader& in) {
  return core::SchedulerMigrationFields{
      .bin_index = in.u8("scheduler_bin_index"),
      .next_activation_tick = in.u64("scheduler_next_activation_tick"),
      .pending_bin_index = in.u8("scheduler_pending_bin_index"),
  };
}

void appendGasFields(WireWriter& out, const core::GasCellMigrationFields& fields) {
  out.u64(fields.gas_cell_id);
  out.u8(fields.has_parent_particle);
  out.u64(fields.parent_particle_id);
  out.u64(fields.owning_patch_id);
  out.u32(fields.destination_local_cell_row);
  out.u64(fields.gas_cell_identity_generation);
  out.u64(fields.ghost_hydro_epoch);
  out.f64(fields.center_x_comoving);
  out.f64(fields.center_y_comoving);
  out.f64(fields.center_z_comoving);
  out.f64(fields.cell_mass_code);
  out.u8(fields.cell_time_bin);
  out.u32(fields.patch_index);
  out.f64(fields.velocity_x_peculiar);
  out.f64(fields.velocity_y_peculiar);
  out.f64(fields.velocity_z_peculiar);
  out.f64(fields.density_code);
  out.f64(fields.pressure_code);
  out.f64(fields.internal_energy_code);
  out.f64(fields.metal_mass_code);
  out.f64(fields.temperature_code);
  out.f64(fields.sound_speed_code);
  // CHUI Part 2 (particle wire v3 / AMR patch wire v4): composition payload.
  out.u32(static_cast<std::uint32_t>(fields.composition_payload.size()));
  for (const double value : fields.composition_payload) out.f64(value);
}

core::GasCellMigrationFields readGasFields(WireReader& in) {
  core::GasCellMigrationFields fields;
  fields.gas_cell_id = in.u64("gas_cell_id");
  fields.has_parent_particle = in.u8("gas_has_parent_particle");
  fields.parent_particle_id = in.u64("gas_parent_particle_id");
  fields.owning_patch_id = in.u64("gas_owning_patch_id");
  fields.destination_local_cell_row = in.u32("gas_destination_local_cell_row");
  fields.gas_cell_identity_generation = in.u64("gas_cell_identity_generation");
  fields.ghost_hydro_epoch = in.u64("gas_ghost_hydro_epoch");
  fields.center_x_comoving = in.f64("gas_center_x_comoving");
  fields.center_y_comoving = in.f64("gas_center_y_comoving");
  fields.center_z_comoving = in.f64("gas_center_z_comoving");
  fields.cell_mass_code = in.f64("gas_cell_mass_code");
  fields.cell_time_bin = in.u8("gas_cell_time_bin");
  fields.patch_index = in.u32("gas_patch_index");
  fields.velocity_x_peculiar = in.f64("gas_velocity_x_peculiar");
  fields.velocity_y_peculiar = in.f64("gas_velocity_y_peculiar");
  fields.velocity_z_peculiar = in.f64("gas_velocity_z_peculiar");
  fields.density_code = in.f64("gas_density_code");
  fields.pressure_code = in.f64("gas_pressure_code");
  fields.internal_energy_code = in.f64("gas_internal_energy_code");
  fields.metal_mass_code = in.f64("gas_metal_mass_code");
  fields.temperature_code = in.f64("gas_temperature_code");
  fields.sound_speed_code = in.f64("gas_sound_speed_code");
  const std::uint32_t composition_width = in.u32("gas_composition_payload_width");
  // Bounded: the packed width is lanes + metadata of one manifest (< 4096).
  if (composition_width > 4096U || composition_width > in.remaining() / sizeof(double)) {
    throw std::runtime_error("gas composition payload width exceeds the wire bound");
  }
  fields.composition_payload.resize(composition_width);
  for (std::uint32_t i = 0; i < composition_width; ++i) {
    fields.composition_payload[i] = in.f64("gas_composition_payload_value");
  }
  return fields;
}

void appendStarFields(WireWriter& out, const core::StarParticleMigrationFields& fields) {
  out.f64(fields.formation_scale_factor);
  out.f64(fields.birth_mass_code);
  out.f64(fields.metallicity_mass_fraction);
  out.u64(fields.birth_key);
  out.u64(fields.parent_gas_cell_id);
  out.u64(fields.birth_tick);
  out.u32(fields.birth_ordinal);
  out.f64(fields.stellar_age_years_last);
  out.f64(fields.stellar_returned_mass_cumulative_code);
  out.f64(fields.stellar_returned_metals_cumulative_code);
  out.f64(fields.stellar_newly_synthesized_metals_cumulative_code);
  out.f64(fields.stellar_feedback_energy_cumulative_erg);
  out.f64(fields.enrichment_carry_mass_code);
  out.f64(fields.enrichment_carry_metals_code);
  out.f64(fields.enrichment_carry_feedback_energy_erg);
  out.f64(fields.enrichment_carry_momentum_code);
  out.f64(fields.stellar_deposited_mass_cumulative_code);
  out.f64(fields.stellar_deposited_metals_cumulative_code);
  out.f64(fields.stellar_deposited_feedback_energy_cumulative_erg);
  for (double value : fields.stellar_returned_mass_channel_cumulative_code) out.f64(value);
  for (double value : fields.stellar_returned_metals_channel_cumulative_code) out.f64(value);
  for (double value : fields.stellar_feedback_energy_channel_cumulative_erg) out.f64(value);
}

core::StarParticleMigrationFields readStarFields(WireReader& in) {
  core::StarParticleMigrationFields fields;
  fields.formation_scale_factor = in.f64("star_formation_scale_factor");
  fields.birth_mass_code = in.f64("star_birth_mass_code");
  fields.metallicity_mass_fraction = in.f64("star_metallicity_mass_fraction");
  fields.birth_key = in.u64("star_birth_key");
  fields.parent_gas_cell_id = in.u64("star_parent_gas_cell_id");
  fields.birth_tick = in.u64("star_birth_tick");
  fields.birth_ordinal = in.u32("star_birth_ordinal");
  fields.stellar_age_years_last = in.f64("star_age_years_last");
  fields.stellar_returned_mass_cumulative_code = in.f64("star_returned_mass_cumulative_code");
  fields.stellar_returned_metals_cumulative_code = in.f64("star_returned_metals_cumulative_code");
  fields.stellar_newly_synthesized_metals_cumulative_code = in.f64("star_new_metals_cumulative_code");
  fields.stellar_feedback_energy_cumulative_erg = in.f64("star_feedback_energy_cumulative_erg");
  fields.enrichment_carry_mass_code = in.f64("star_enrichment_carry_mass_code");
  fields.enrichment_carry_metals_code = in.f64("star_enrichment_carry_metals_code");
  fields.enrichment_carry_feedback_energy_erg = in.f64("star_enrichment_carry_feedback_energy_erg");
  fields.enrichment_carry_momentum_code = in.f64("star_enrichment_carry_momentum_code");
  fields.stellar_deposited_mass_cumulative_code = in.f64("star_deposited_mass_cumulative_code");
  fields.stellar_deposited_metals_cumulative_code = in.f64("star_deposited_metals_cumulative_code");
  fields.stellar_deposited_feedback_energy_cumulative_erg = in.f64("star_deposited_feedback_energy_cumulative_erg");
  for (double& value : fields.stellar_returned_mass_channel_cumulative_code) value = in.f64("star_returned_mass_channel");
  for (double& value : fields.stellar_returned_metals_channel_cumulative_code) value = in.f64("star_returned_metals_channel");
  for (double& value : fields.stellar_feedback_energy_channel_cumulative_erg) value = in.f64("star_feedback_energy_channel");
  return fields;
}

void appendBlackHoleFields(WireWriter& out, const core::BlackHoleParticleMigrationFields& fields) {
  out.u64(fields.host_gas_cell_id);
  out.f64(fields.subgrid_mass_code);
  out.f64(fields.accretion_rate_code);
  out.f64(fields.feedback_energy_code);
  out.f64(fields.eddington_ratio);
  out.f64(fields.cumulative_accreted_mass_code);
  out.f64(fields.cumulative_feedback_energy_code);
  out.f64(fields.duty_cycle_active_time_code);
  out.f64(fields.duty_cycle_total_time_code);
}

core::BlackHoleParticleMigrationFields readBlackHoleFields(WireReader& in) {
  core::BlackHoleParticleMigrationFields fields;
  fields.host_gas_cell_id = in.u64("bh_host_gas_cell_id");
  fields.subgrid_mass_code = in.f64("bh_subgrid_mass_code");
  fields.accretion_rate_code = in.f64("bh_accretion_rate_code");
  fields.feedback_energy_code = in.f64("bh_feedback_energy_code");
  fields.eddington_ratio = in.f64("bh_eddington_ratio");
  fields.cumulative_accreted_mass_code = in.f64("bh_cumulative_accreted_mass_code");
  fields.cumulative_feedback_energy_code = in.f64("bh_cumulative_feedback_energy_code");
  fields.duty_cycle_active_time_code = in.f64("bh_duty_cycle_active_time_code");
  fields.duty_cycle_total_time_code = in.f64("bh_duty_cycle_total_time_code");
  return fields;
}

void appendTracerFields(WireWriter& out, const core::TracerParticleMigrationFields& fields) {
  out.u64(fields.parent_particle_id);
  out.u64(fields.injection_step);
  out.u64(fields.host_gas_cell_id);
  out.f64(fields.mass_fraction_of_host);
  out.f64(fields.last_host_mass_code);
  out.f64(fields.cumulative_exchanged_mass_code);
}

core::TracerParticleMigrationFields readTracerFields(WireReader& in) {
  core::TracerParticleMigrationFields fields;
  fields.parent_particle_id = in.u64("tracer_parent_particle_id");
  fields.injection_step = in.u64("tracer_injection_step");
  fields.host_gas_cell_id = in.u64("tracer_host_gas_cell_id");
  fields.mass_fraction_of_host = in.f64("tracer_mass_fraction_of_host");
  fields.last_host_mass_code = in.f64("tracer_last_host_mass_code");
  fields.cumulative_exchanged_mass_code = in.f64("tracer_cumulative_exchanged_mass_code");
  return fields;
}

void appendAmrPatchFields(WireWriter& out, const core::AmrPatchMigrationFields& fields) {
  out.u64(fields.patch_id);
  out.u64(fields.parent_patch_id);
  out.u64(fields.morton_key);
  out.i32(fields.level);
  out.u32(fields.owning_rank);
  out.u32(fields.cell_count);
  out.f64(fields.origin_x_comoving);
  out.f64(fields.origin_y_comoving);
  out.f64(fields.origin_z_comoving);
  out.f64(fields.extent_x_comoving);
  out.f64(fields.extent_y_comoving);
  out.f64(fields.extent_z_comoving);
  out.u16(fields.cell_dim_x);
  out.u16(fields.cell_dim_y);
  out.u16(fields.cell_dim_z);
}

core::AmrPatchMigrationFields readAmrPatchFields(WireReader& in) {
  core::AmrPatchMigrationFields fields;
  fields.patch_id = in.u64("patch_id");
  fields.parent_patch_id = in.u64("patch_parent_id");
  fields.morton_key = in.u64("patch_morton_key");
  fields.level = in.i32("patch_level");
  fields.owning_rank = in.u32("patch_owning_rank");
  fields.cell_count = in.u32("patch_cell_count");
  fields.origin_x_comoving = in.f64("patch_origin_x_comoving");
  fields.origin_y_comoving = in.f64("patch_origin_y_comoving");
  fields.origin_z_comoving = in.f64("patch_origin_z_comoving");
  fields.extent_x_comoving = in.f64("patch_extent_x_comoving");
  fields.extent_y_comoving = in.f64("patch_extent_y_comoving");
  fields.extent_z_comoving = in.f64("patch_extent_z_comoving");
  fields.cell_dim_x = in.u16("patch_cell_dim_x");
  fields.cell_dim_y = in.u16("patch_cell_dim_y");
  fields.cell_dim_z = in.u16("patch_cell_dim_z");
  return fields;
}

void appendGasSchedulerRecord(WireWriter& out, const core::GasCellSchedulerMigrationRecord& record) {
  out.u64(record.gas_cell_id);
  out.u8(record.bin_index);
  out.u64(record.next_activation_tick);
  out.u8(record.pending_bin_index);
}

core::GasCellSchedulerMigrationRecord readGasSchedulerRecord(WireReader& in) {
  return core::GasCellSchedulerMigrationRecord{
      .gas_cell_id = in.u64("gas_scheduler_cell_id"),
      .bin_index = in.u8("gas_scheduler_bin_index"),
      .next_activation_tick = in.u64("gas_scheduler_next_activation_tick"),
      .pending_bin_index = in.u8("gas_scheduler_pending_bin_index"),
  };
}


void appendPendingFluxRegisterRecord(
    WireWriter& out,
    const core::PendingFluxRegisterRecord& record) {
  out.u64(record.register_key);
  out.u64(record.coarse_patch_id);
  out.u64(record.coarse_gas_cell_id);
  out.u64(core::checkedIntegralNarrow<std::uint64_t>(
      record.coarse_cell_index, "pending_flux_coarse_cell_index"));
  out.u8(record.level);
  out.u8(record.axis);
  out.u8(record.orientation);
  out.f64(record.expected_area_comov);
  out.f64(record.coarse_area_accumulated_comov);
  out.f64(record.fine_area_accumulated_comov);
  out.f64(record.interval_start_code);
  out.f64(record.interval_end_code);
  out.f64(record.coarse_dt_code);
  out.u32(record.expected_fine_substeps);
  out.u32(record.completed_fine_substeps);
  out.u64(record.fine_substep_coverage_mask);
  out.u32(record.coarse_face_count);
  out.u32(record.fine_face_count);
  out.u64(record.gas_cell_identity_generation);
  out.u64(record.patch_geometry_generation);
  out.f64(record.coarse_mass_flux_integral_code);
  out.f64(record.coarse_momentum_x_flux_integral_code);
  out.f64(record.coarse_momentum_y_flux_integral_code);
  out.f64(record.coarse_momentum_z_flux_integral_code);
  out.f64(record.coarse_total_energy_flux_integral_code);
  out.f64(record.coarse_metal_mass_flux_integral_code);
  out.f64(record.fine_mass_flux_integral_code);
  out.f64(record.fine_momentum_x_flux_integral_code);
  out.f64(record.fine_momentum_y_flux_integral_code);
  out.f64(record.fine_momentum_z_flux_integral_code);
  out.f64(record.fine_total_energy_flux_integral_code);
  out.f64(record.fine_metal_mass_flux_integral_code);
}

core::PendingFluxRegisterRecord readPendingFluxRegisterRecord(WireReader& in) {
  core::PendingFluxRegisterRecord record;
  record.register_key = in.u64("pending_flux_register_key");
  record.coarse_patch_id = in.u64("pending_flux_coarse_patch_id");
  record.coarse_gas_cell_id = in.u64("pending_flux_coarse_gas_cell_id");
  record.coarse_cell_index = core::checkedIntegralNarrow<std::size_t>(
      in.u64("pending_flux_coarse_cell_index"), "pending_flux_coarse_cell_index");
  record.level = in.u8("pending_flux_level");
  record.axis = in.u8("pending_flux_axis");
  record.orientation = in.u8("pending_flux_orientation");
  record.expected_area_comov = in.f64("pending_flux_expected_area");
  record.coarse_area_accumulated_comov = in.f64("pending_flux_coarse_area");
  record.fine_area_accumulated_comov = in.f64("pending_flux_fine_area");
  record.interval_start_code = in.f64("pending_flux_interval_start");
  record.interval_end_code = in.f64("pending_flux_interval_end");
  record.coarse_dt_code = in.f64("pending_flux_coarse_dt");
  record.expected_fine_substeps = in.u32("pending_flux_expected_fine_substeps");
  record.completed_fine_substeps = in.u32("pending_flux_completed_fine_substeps");
  record.fine_substep_coverage_mask = in.u64("pending_flux_coverage_mask");
  record.coarse_face_count = in.u32("pending_flux_coarse_face_count");
  record.fine_face_count = in.u32("pending_flux_fine_face_count");
  record.gas_cell_identity_generation = in.u64("pending_flux_identity_generation");
  record.patch_geometry_generation = in.u64("pending_flux_geometry_generation");
  record.coarse_mass_flux_integral_code = in.f64("pending_flux_coarse_mass");
  record.coarse_momentum_x_flux_integral_code = in.f64("pending_flux_coarse_momentum_x");
  record.coarse_momentum_y_flux_integral_code = in.f64("pending_flux_coarse_momentum_y");
  record.coarse_momentum_z_flux_integral_code = in.f64("pending_flux_coarse_momentum_z");
  record.coarse_total_energy_flux_integral_code = in.f64("pending_flux_coarse_energy");
  record.coarse_metal_mass_flux_integral_code = in.f64("pending_flux_coarse_metal");
  record.fine_mass_flux_integral_code = in.f64("pending_flux_fine_mass");
  record.fine_momentum_x_flux_integral_code = in.f64("pending_flux_fine_momentum_x");
  record.fine_momentum_y_flux_integral_code = in.f64("pending_flux_fine_momentum_y");
  record.fine_momentum_z_flux_integral_code = in.f64("pending_flux_fine_momentum_z");
  record.fine_total_energy_flux_integral_code = in.f64("pending_flux_fine_energy");
  record.fine_metal_mass_flux_integral_code = in.f64("pending_flux_fine_metal");
  return record;
}

void appendTemporalHistoryCell(
    WireWriter& out,
    const core::AmrTemporalBoundaryHistoryCellRecord& cell) {
  out.u64(cell.gas_cell_id);
  out.u64(core::checkedIntegralNarrow<std::uint64_t>(
      cell.patch_local_cell, "temporal_history_patch_local_cell"));
  out.f64(cell.start_mass_density_comoving);
  out.f64(cell.start_momentum_density_x_comoving);
  out.f64(cell.start_momentum_density_y_comoving);
  out.f64(cell.start_momentum_density_z_comoving);
  out.f64(cell.start_total_energy_density_comoving);
  out.f64(cell.start_metal_mass_density_comoving);
  out.f64(cell.end_mass_density_comoving);
  out.f64(cell.end_momentum_density_x_comoving);
  out.f64(cell.end_momentum_density_y_comoving);
  out.f64(cell.end_momentum_density_z_comoving);
  out.f64(cell.end_total_energy_density_comoving);
  out.f64(cell.end_metal_mass_density_comoving);
  // v5 (P1-55-01): dual-energy auxiliary rho*e endpoints (NaN = unknown).
  out.f64(cell.start_internal_energy_density_comoving);
  out.f64(cell.end_internal_energy_density_comoving);
}

core::AmrTemporalBoundaryHistoryCellRecord readTemporalHistoryCell(WireReader& in) {
  core::AmrTemporalBoundaryHistoryCellRecord cell;
  cell.gas_cell_id = in.u64("temporal_history_gas_cell_id");
  cell.patch_local_cell = core::checkedIntegralNarrow<std::size_t>(
      in.u64("temporal_history_patch_local_cell"), "temporal_history_patch_local_cell");
  cell.start_mass_density_comoving = in.f64("temporal_history_start_mass");
  cell.start_momentum_density_x_comoving = in.f64("temporal_history_start_momentum_x");
  cell.start_momentum_density_y_comoving = in.f64("temporal_history_start_momentum_y");
  cell.start_momentum_density_z_comoving = in.f64("temporal_history_start_momentum_z");
  cell.start_total_energy_density_comoving = in.f64("temporal_history_start_energy");
  cell.start_metal_mass_density_comoving = in.f64("temporal_history_start_metal");
  cell.end_mass_density_comoving = in.f64("temporal_history_end_mass");
  cell.end_momentum_density_x_comoving = in.f64("temporal_history_end_momentum_x");
  cell.end_momentum_density_y_comoving = in.f64("temporal_history_end_momentum_y");
  cell.end_momentum_density_z_comoving = in.f64("temporal_history_end_momentum_z");
  cell.end_total_energy_density_comoving = in.f64("temporal_history_end_energy");
  cell.end_metal_mass_density_comoving = in.f64("temporal_history_end_metal");
  cell.start_internal_energy_density_comoving = in.f64("temporal_history_start_internal_energy");
  cell.end_internal_energy_density_comoving = in.f64("temporal_history_end_internal_energy");
  return cell;
}

void appendTemporalHistoryRecord(
    WireWriter& out,
    const core::AmrTemporalBoundaryHistoryRecord& record) {
  out.u64(record.patch_id);
  out.u8(record.patch_level);
  out.u64(record.patch_geometry_fingerprint);
  out.u64(record.gas_cell_identity_generation);
  out.f64(record.interval_start_code);
  out.f64(record.interval_end_code);
  out.u8(record.end_state_valid ? 1U : 0U);
  out.u64(static_cast<std::uint64_t>(record.cells.size()));
  for (const auto& cell : record.cells) {
    appendTemporalHistoryCell(out, cell);
  }
}

core::AmrTemporalBoundaryHistoryRecord readTemporalHistoryRecord(WireReader& in) {
  core::AmrTemporalBoundaryHistoryRecord record;
  record.patch_id = in.u64("temporal_history_patch_id");
  record.patch_level = in.u8("temporal_history_patch_level");
  record.patch_geometry_fingerprint = in.u64("temporal_history_geometry_fingerprint");
  record.gas_cell_identity_generation = in.u64("temporal_history_identity_generation");
  record.interval_start_code = in.f64("temporal_history_interval_start");
  record.interval_end_code = in.f64("temporal_history_interval_end");
  const std::uint8_t end_state_valid = in.u8("temporal_history_end_state_valid");
  if (end_state_valid > 1U) {
    throw std::runtime_error("AMR temporal history wire boolean is not canonical");
  }
  record.end_state_valid = end_state_valid != 0U;
  const std::uint64_t cell_count = in.u64("temporal_history_cell_count");
  if (cell_count > 100'000'000ULL || cell_count > in.remaining() / k_temporal_history_cell_wire_bytes) {
    throw std::runtime_error("AMR temporal history wire has unreasonable cell count");
  }
  record.cells.reserve(core::checkedIntegralNarrow<std::size_t>(
      cell_count, "temporal_history_cell_count"));
  for (std::uint64_t i = 0U; i < cell_count; ++i) {
    record.cells.push_back(readTemporalHistoryCell(in));
  }
  return record;
}

[[nodiscard]] std::size_t moduleWireUpperBound(const core::ModuleSidecarBlock& block) {
  constexpr std::size_t k_requirement_bytes = sizeof(std::uint32_t) * 3U + sizeof(double);
  const std::size_t metadata = core::checkedSizeAdd(
      sizeof(std::uint64_t), block.module_name.size(), "migration module name wire bytes");
  const std::size_t fixed = sizeof(std::uint32_t) * 3U + k_requirement_bytes + sizeof(std::uint64_t);
  return core::checkedSizeAdd(
      core::checkedSizeAdd(metadata, fixed, "migration module metadata wire bytes"),
      block.row_stride_bytes,
      "migration module payload wire bytes");
}

[[nodiscard]] std::size_t encodedSize(const core::ParticleMigrationRecord& record) {
  return encodeParticleMigrationRecord(record).size();
}

}  // namespace

PacketCapacityPlan planPacketCapacity(
    std::size_t transport_round_limit_bytes,
    std::size_t rank_count) {
  if (transport_round_limit_bytes == 0U || rank_count == 0U) {
    throw std::invalid_argument("migration packet capacity requires positive round/rank extents");
  }
  const std::size_t per_peer_packet_bytes = transport_round_limit_bytes / rank_count;
  if (per_peer_packet_bytes <= k_fragment_header_bytes) {
    throw std::invalid_argument(
        "migration transport round limit is too small for one fragment header per rank");
  }
  return PacketCapacityPlan{
      .per_peer_packet_bytes = per_peer_packet_bytes,
      .fragment_payload_bytes = per_peer_packet_bytes - k_fragment_header_bytes,
      .aggregate_packet_bytes = core::checkedSizeMultiply(
          per_peer_packet_bytes,
          rank_count,
          "migration aggregate packet capacity"),
  };
}

namespace {
void writeDmoParticleRecord(WireWriter& out, const DmoParticleMigrationRecord& record) {
  out.u32(k_dmo_particle_record_wire_version);
  out.u64(record.particle_id);
  out.u64(record.sfc_key);
  out.f64(record.position_x_comoving);
  out.f64(record.position_y_comoving);
  out.f64(record.position_z_comoving);
  out.f64(record.velocity_x_peculiar);
  out.f64(record.velocity_y_peculiar);
  out.f64(record.velocity_z_peculiar);
  out.f64(record.mass_code);
}
}  // namespace

std::vector<std::uint8_t> encodeDmoParticleMigrationRecord(
    const DmoParticleMigrationRecord& record) {
  WireWriter out;
  writeDmoParticleRecord(out, record);
  auto bytes = std::move(out).take();
  if (bytes.size() != dmoParticleMigrationWireBytes()) {
    throw std::logic_error("compact DMO migration wire size contract mismatch");
  }
  return bytes;
}

DmoParticleMigrationRecord decodeDmoParticleMigrationRecord(
    std::span<const std::uint8_t> bytes) {
  if (bytes.size() != dmoParticleMigrationWireBytes()) {
    throw std::runtime_error("compact DMO migration wire extent mismatch");
  }
  WireReader in(bytes);
  if (in.u32("dmo_particle_wire_version") != k_dmo_particle_record_wire_version) {
    throw std::runtime_error("unsupported compact DMO migration wire version");
  }
  DmoParticleMigrationRecord record;
  record.particle_id = in.u64("dmo_particle_id");
  record.sfc_key = in.u64("dmo_sfc_key");
  record.position_x_comoving = in.f64("dmo_position_x_comoving");
  record.position_y_comoving = in.f64("dmo_position_y_comoving");
  record.position_z_comoving = in.f64("dmo_position_z_comoving");
  record.velocity_x_peculiar = in.f64("dmo_velocity_x_peculiar");
  record.velocity_y_peculiar = in.f64("dmo_velocity_y_peculiar");
  record.velocity_z_peculiar = in.f64("dmo_velocity_z_peculiar");
  record.mass_code = in.f64("dmo_mass_code");
  if (!in.atEnd()) throw std::runtime_error("compact DMO migration wire has trailing bytes");
  return record;
}

namespace {
void writeParticleRecord(WireWriter& out, const core::ParticleMigrationRecord& record) {
  out.u32(k_particle_record_wire_version);
  out.u64(record.particle_id);
  out.u64(record.sfc_key);
  out.u32(record.species_tag);
  out.u32(record.particle_flags);
  out.u32(record.owning_rank);
  out.f64(record.position_x_comoving);
  out.f64(record.position_y_comoving);
  out.f64(record.position_z_comoving);
  out.f64(record.velocity_x_peculiar);
  out.f64(record.velocity_y_peculiar);
  out.f64(record.velocity_z_peculiar);
  out.f64(record.mass_code);
  out.u8(record.time_bin);

  std::uint8_t common_flags = 0U;
  if (record.has_scheduler_fields) common_flags |= 1U << 0U;
  if (record.has_gravity_softening_value) common_flags |= 1U << 1U;
  if (record.has_gravity_softening_override) common_flags |= 1U << 2U;
  if (record.has_neutrino_density_contrast) common_flags |= 1U << 3U;
  out.u8(common_flags);
  if (record.has_scheduler_fields) appendSchedulerFields(out, record.scheduler_fields);
  out.f64(record.last_drift_time_code);
  out.f64(record.last_drift_scale_factor);
  if (record.has_gravity_softening_value) out.f64(record.gravity_softening_comoving);
  if (record.has_neutrino_density_contrast) out.f64(record.neutrino_density_contrast);

  std::uint8_t species_flags = 0U;
  if (record.has_gas_cell_fields) species_flags |= 1U << 0U;
  if (record.has_star_fields) species_flags |= 1U << 1U;
  if (record.has_black_hole_fields) species_flags |= 1U << 2U;
  if (record.has_tracer_fields) species_flags |= 1U << 3U;
  out.u8(species_flags);
  if (record.has_gas_cell_fields) appendGasFields(out, record.gas_cell_fields);
  if (record.has_star_fields) appendStarFields(out, record.star_fields);
  if (record.has_black_hole_fields) appendBlackHoleFields(out, record.black_hole_fields);
  if (record.has_tracer_fields) appendTracerFields(out, record.tracer_fields);

  out.u64(static_cast<std::uint64_t>(record.module_sidecar_payloads.size()));
  for (const auto& payload : record.module_sidecar_payloads) appendModulePayload(out, payload);
}
}  // namespace

std::vector<std::uint8_t> encodeParticleMigrationRecord(
    const core::ParticleMigrationRecord& record) {
  WireWriter out;
  writeParticleRecord(out, record);
  return std::move(out).take();
}

core::ParticleMigrationRecord decodeParticleMigrationRecord(
    std::span<const std::uint8_t> bytes) {
  WireReader in(bytes);
  if (in.u32("particle_wire_version") != k_particle_record_wire_version) {
    throw std::runtime_error("unsupported particle migration wire version");
  }
  core::ParticleMigrationRecord record;
  record.particle_id = in.u64("particle_id");
  record.sfc_key = in.u64("sfc_key");
  record.species_tag = in.u32("species_tag");
  record.particle_flags = in.u32("particle_flags");
  record.owning_rank = in.u32("owning_rank");
  record.position_x_comoving = in.f64("position_x_comoving");
  record.position_y_comoving = in.f64("position_y_comoving");
  record.position_z_comoving = in.f64("position_z_comoving");
  record.velocity_x_peculiar = in.f64("velocity_x_peculiar");
  record.velocity_y_peculiar = in.f64("velocity_y_peculiar");
  record.velocity_z_peculiar = in.f64("velocity_z_peculiar");
  record.mass_code = in.f64("mass_code");
  record.time_bin = in.u8("time_bin");
  const std::uint8_t common_flags = in.u8("common_flags");
  if ((common_flags & 0xf0U) != 0U) throw std::runtime_error("particle migration wire common flags contain unknown bits");
  record.has_scheduler_fields = (common_flags & (1U << 0U)) != 0U;
  record.has_gravity_softening_value = (common_flags & (1U << 1U)) != 0U;
  record.has_gravity_softening_override = (common_flags & (1U << 2U)) != 0U;
  record.has_neutrino_density_contrast = (common_flags & (1U << 3U)) != 0U;
  if (record.has_gravity_softening_override && !record.has_gravity_softening_value) {
    throw std::runtime_error("particle migration wire softening override lacks a softening value");
  }
  if (record.has_scheduler_fields) record.scheduler_fields = readSchedulerFields(in);
  record.last_drift_time_code = in.f64("last_drift_time_code");
  record.last_drift_scale_factor = in.f64("last_drift_scale_factor");
  if (record.has_gravity_softening_value) record.gravity_softening_comoving = in.f64("gravity_softening_comoving");
  if (record.has_neutrino_density_contrast) record.neutrino_density_contrast = in.f64("neutrino_density_contrast");

  const std::uint8_t species_flags = in.u8("species_flags");
  if ((species_flags & 0xf0U) != 0U) throw std::runtime_error("particle migration wire species flags contain unknown bits");
  record.has_gas_cell_fields = (species_flags & (1U << 0U)) != 0U;
  record.has_star_fields = (species_flags & (1U << 1U)) != 0U;
  record.has_black_hole_fields = (species_flags & (1U << 2U)) != 0U;
  record.has_tracer_fields = (species_flags & (1U << 3U)) != 0U;
  if (record.has_gas_cell_fields) record.gas_cell_fields = readGasFields(in);
  if (record.has_star_fields) record.star_fields = readStarFields(in);
  if (record.has_black_hole_fields) record.black_hole_fields = readBlackHoleFields(in);
  if (record.has_tracer_fields) record.tracer_fields = readTracerFields(in);

  const std::uint64_t module_count = in.u64("module_count");
  if (module_count > 1'000'000ULL) {
    throw std::runtime_error("particle migration wire packet has unreasonable module payload count");
  }
  record.module_sidecar_payloads.reserve(core::checkedIntegralNarrow<std::size_t>(module_count, "module_count"));
  for (std::uint64_t i = 0U; i < module_count; ++i) {
    record.module_sidecar_payloads.push_back(readModulePayload(in));
  }
  if (!in.atEnd()) throw std::runtime_error("particle migration wire record has trailing bytes");
  return record;
}

namespace {
void appendMagneticHeader(WireWriter& out, std::string_view sha, const core::MagneticFacePatchRecord& m) {
  out.u64(static_cast<std::uint64_t>(sha.size()));
  for (const char c : sha) out.u8(static_cast<std::uint8_t>(c));
  out.u64(m.patch_id);
  out.u64(m.geometry_generation);
  out.i32(m.level);
  out.u32(m.nx);
  out.u32(m.ny);
  out.u32(m.nz);
  for (const double v : {m.origin_x_comoving, m.origin_y_comoving, m.origin_z_comoving,
                         m.cell_width_x_comoving, m.cell_width_y_comoving, m.cell_width_z_comoving}) {
    out.f64(v);
  }
}

void appendRadiationHeader(WireWriter& out, std::string_view sha, std::uint32_t group_count, double scale_factor,
                           const core::RadiationPatchRecord& r) {
  out.u64(static_cast<std::uint64_t>(sha.size()));
  for (const char c : sha) out.u8(static_cast<std::uint8_t>(c));
  out.u32(group_count);
  out.f64(scale_factor);
  out.u64(r.patch_id);
  out.u64(r.geometry_generation);
  out.i32(r.level);
  out.u32(r.nx);
  out.u32(r.ny);
  out.u32(r.nz);
  for (const double v : {r.origin_x_comoving, r.origin_y_comoving, r.origin_z_comoving, r.cell_width_x_comoving,
                         r.cell_width_y_comoving, r.cell_width_z_comoving}) {
    out.f64(v);
  }
}

void writeAmrPatchRecord(WireWriter& out, const core::AmrPatchMigrationRecord& record) {
  out.u32(k_amr_patch_record_wire_version);
  appendAmrPatchFields(out, record.patch);
  out.u64(static_cast<std::uint64_t>(record.gas_cell_records.size()));
  for (const auto& gas_record : record.gas_cell_records) {
    out.u32(gas_record.owning_rank);
    appendGasFields(out, gas_record.fields);
  }
  out.u64(static_cast<std::uint64_t>(record.gas_cell_scheduler_records.size()));
  for (const auto& scheduler_record : record.gas_cell_scheduler_records) {
    appendGasSchedulerRecord(out, scheduler_record);
  }
  out.u64(static_cast<std::uint64_t>(record.pending_flux_register_records.size()));
  for (const auto& pending : record.pending_flux_register_records) {
    appendPendingFluxRegisterRecord(out, pending);
  }
  out.u64(static_cast<std::uint64_t>(record.temporal_boundary_history_records.size()));
  for (const auto& history : record.temporal_boundary_history_records) {
    appendTemporalHistoryRecord(out, history);
  }
  // v6: magnetic face payload (bitwise f64).
  out.u8(record.has_magnetic_faces ? 1U : 0U);
  if (record.has_magnetic_faces) {
    appendMagneticHeader(out, record.magnetic_coefficient_table_sha256, record.magnetic_record);
    for (const std::vector<double>* lane :
         {&record.magnetic_flux_x_comoving, &record.magnetic_flux_y_comoving,
          &record.magnetic_flux_z_comoving}) {
      out.u64(static_cast<std::uint64_t>(lane->size()));
      for (const double v : *lane) {
        out.f64(v);
      }
    }
  }
  // v7 (continuation F03/I03): radiation moments payload (bitwise f64).
  out.u8(record.has_radiation ? 1U : 0U);
  if (record.has_radiation) {
    appendRadiationHeader(out, record.radiation_spectral_sha256, record.radiation_group_count,
                          record.radiation_scale_factor, record.radiation_record);
    for (const std::vector<double>* lane : {&record.radiation_energy_comoving, &record.radiation_flux_x_comoving,
                                            &record.radiation_flux_y_comoving, &record.radiation_flux_z_comoving}) {
      out.u64(static_cast<std::uint64_t>(lane->size()));
      for (const double v : *lane) out.f64(v);
    }
    // v9: photochemistry remainder (length 0 = zero).
    out.u64(static_cast<std::uint64_t>(record.radiation_species_remainder_mass_code.size()));
    for (const double v : record.radiation_species_remainder_mass_code) out.f64(v);
  }
}
}  // namespace

std::vector<std::uint8_t> encodeAmrPatchMigrationRecord(
    const core::AmrPatchMigrationRecord& record) {
  WireWriter out;
  writeAmrPatchRecord(out, record);
  return std::move(out).take();
}

core::AmrPatchMigrationRecord decodeAmrPatchMigrationRecord(
    std::span<const std::uint8_t> bytes) {
  WireReader in(bytes);
  if (in.u32("amr_patch_wire_version") != k_amr_patch_record_wire_version) {
    throw std::runtime_error("unsupported AMR patch migration wire version");
  }
  core::AmrPatchMigrationRecord record;
  record.patch = readAmrPatchFields(in);
  const std::uint64_t gas_count = in.u64("amr_patch_gas_cell_count");
  const auto cell_wire_bytes = sizeof(std::uint32_t) + k_gas_fields_wire_bytes + k_gas_scheduler_wire_bytes;
  if (gas_count > 100'000'000ULL || gas_count > in.remaining() / cell_wire_bytes) {
    throw std::runtime_error("AMR patch migration wire gas-cell count exceeds the packet");
  }
  record.gas_cell_records.reserve(core::checkedIntegralNarrow<std::size_t>(gas_count, "amr_patch_gas_cell_count"));
  for (std::uint64_t i = 0U; i < gas_count; ++i) {
    core::GasCellMigrationRecord gas_record;
    gas_record.owning_rank = in.u32("gas_cell_owning_rank");
    gas_record.fields = readGasFields(in);
    record.gas_cell_records.push_back(std::move(gas_record));
  }
  const std::uint64_t scheduler_count = in.u64("amr_patch_scheduler_record_count");
  if (scheduler_count != gas_count || scheduler_count > in.remaining() / k_gas_scheduler_wire_bytes) {
    throw std::runtime_error("AMR patch migration wire scheduler record count does not match gas-cell count");
  }
  record.gas_cell_scheduler_records.reserve(core::checkedIntegralNarrow<std::size_t>(scheduler_count, "amr_patch_scheduler_record_count"));
  for (std::uint64_t i = 0U; i < scheduler_count; ++i) {
    record.gas_cell_scheduler_records.push_back(readGasSchedulerRecord(in));
  }
  const std::uint64_t pending_count = in.u64("amr_patch_pending_flux_count");
  if (pending_count > 100'000'000ULL || pending_count > in.remaining() / k_pending_flux_wire_bytes) {
    throw std::runtime_error("AMR patch migration wire has unreasonable pending flux-register count");
  }
  record.pending_flux_register_records.reserve(core::checkedIntegralNarrow<std::size_t>(
      pending_count, "amr_patch_pending_flux_count"));
  for (std::uint64_t i = 0U; i < pending_count; ++i) {
    record.pending_flux_register_records.push_back(readPendingFluxRegisterRecord(in));
  }
  const std::uint64_t history_count = in.u64("amr_patch_temporal_history_count");
  if (history_count > 1'000'000ULL || history_count > in.remaining() / k_temporal_history_fixed_wire_bytes) {
    throw std::runtime_error("AMR patch migration wire has unreasonable temporal-history count");
  }
  record.temporal_boundary_history_records.reserve(core::checkedIntegralNarrow<std::size_t>(
      history_count, "amr_patch_temporal_history_count"));
  for (std::uint64_t i = 0U; i < history_count; ++i) {
    record.temporal_boundary_history_records.push_back(readTemporalHistoryRecord(in));
  }
  const std::uint8_t magnetic = in.u8("amr_patch_magnetic_flag");
  if (magnetic > 1U) throw std::runtime_error("AMR patch migration wire magnetic flag is invalid");
  record.has_magnetic_faces = magnetic == 1U;
  if (record.has_magnetic_faces) {
    core::MagneticFacePatchRecord& m = record.magnetic_record;
    const std::uint64_t sha_length = in.u64("magnetic_sha_length");
    if (sha_length > 128U) throw std::runtime_error("AMR patch migration wire magnetic SHA is too long");
    record.magnetic_coefficient_table_sha256.reserve(static_cast<std::size_t>(sha_length));
    for (std::uint64_t i = 0U; i < sha_length; ++i) {
      record.magnetic_coefficient_table_sha256.push_back(static_cast<char>(in.u8("magnetic_sha")));
    }
    m.patch_id = in.u64("magnetic_patch_id");
    m.geometry_generation = in.u64("magnetic_geometry_generation");
    m.level = in.i32("magnetic_level");
    m.nx = in.u32("magnetic_nx");
    m.ny = in.u32("magnetic_ny");
    m.nz = in.u32("magnetic_nz");
    m.origin_x_comoving = in.f64("magnetic_origin_x");
    m.origin_y_comoving = in.f64("magnetic_origin_y");
    m.origin_z_comoving = in.f64("magnetic_origin_z");
    m.cell_width_x_comoving = in.f64("magnetic_width_x");
    m.cell_width_y_comoving = in.f64("magnetic_width_y");
    m.cell_width_z_comoving = in.f64("magnetic_width_z");
    // Pass 09 (M08-01): the magnetic record must describe EXACTLY the decoded
    // gas patch (identity, level, 16-bit lattice dimensions, finite positive
    // geometry) before any face lane is allocated.
    if (m.patch_id != record.patch.patch_id || m.level != record.patch.level ||
        m.geometry_generation == 0U) {
      throw std::runtime_error("AMR patch migration wire magnetic identity does not match its gas patch");
    }
    if (m.nx == 0U || m.ny == 0U || m.nz == 0U || m.nx > 65535U || m.ny > 65535U || m.nz > 65535U ||
        m.nx != record.patch.cell_dim_x || m.ny != record.patch.cell_dim_y || m.nz != record.patch.cell_dim_z) {
      throw std::runtime_error("AMR patch migration wire magnetic dimensions do not match its gas patch");
    }
    for (const double v : {m.origin_x_comoving, m.origin_y_comoving, m.origin_z_comoving}) {
      if (!std::isfinite(v)) throw std::runtime_error("AMR patch migration wire magnetic origin is not finite");
    }
    for (const double v : {m.cell_width_x_comoving, m.cell_width_y_comoving, m.cell_width_z_comoving}) {
      if (!(v > 0.0) || !std::isfinite(v)) {
        throw std::runtime_error("AMR patch migration wire magnetic cell width is invalid");
      }
    }
    const auto nx = static_cast<std::uint64_t>(m.nx);
    const auto ny = static_cast<std::uint64_t>(m.ny);
    const auto nz = static_cast<std::uint64_t>(m.nz);
    const std::array<std::uint64_t, 3> expected{
        core::checkedMemoryBytesMultiply(core::checkedMemoryBytesMultiply(nx + 1U, ny, "magnetic faces"), nz,
                                         "magnetic faces"),
        core::checkedMemoryBytesMultiply(core::checkedMemoryBytesMultiply(nx, ny + 1U, "magnetic faces"), nz,
                                         "magnetic faces"),
        core::checkedMemoryBytesMultiply(core::checkedMemoryBytesMultiply(nx, ny, "magnetic faces"), nz + 1U,
                                         "magnetic faces")};
    // The whole magnetic payload (3 count words + all values) must be present
    // in the remaining packet BEFORE the first lane is allocated, so the
    // decoded capacity is bounded by the already admitted packet bytes.
    const std::uint64_t needed = core::checkedMemoryBytesAdd(
        3U * sizeof(std::uint64_t),
        core::checkedMemoryBytesMultiply(
            core::checkedMemoryBytesAdd(core::checkedMemoryBytesAdd(expected[0], expected[1], "magnetic faces"),
                                        expected[2], "magnetic faces"),
            sizeof(double), "magnetic face bytes"),
        "magnetic payload bytes");
    if (needed > static_cast<std::uint64_t>(bytes.size() - in.offset())) {
      throw std::runtime_error("AMR patch migration wire magnetic payload is truncated");
    }
    std::array<std::vector<double>*, 3> lanes{&record.magnetic_flux_x_comoving,
                                              &record.magnetic_flux_y_comoving,
                                              &record.magnetic_flux_z_comoving};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      const std::uint64_t count = in.u64("magnetic_face_count");
      if (count != expected[axis]) {
        throw std::runtime_error("AMR patch migration wire magnetic face count mismatch");
      }
      lanes[axis]->resize(core::checkedIntegralNarrow<std::size_t>(count, "magnetic_face_count"));
      for (double& v : *lanes[axis]) {
        v = in.f64("magnetic_face_flux");
        if (!std::isfinite(v)) {
          throw std::runtime_error("AMR patch migration wire magnetic face flux is not finite");
        }
      }
    }
  }
  const std::uint8_t radiative = in.u8("amr_patch_radiation_flag");
  if (radiative > 1U) throw std::runtime_error("AMR patch migration wire radiation flag is invalid");
  record.has_radiation = radiative == 1U;
  if (record.has_radiation) {
    const std::uint64_t sha_length = in.u64("radiation_sha_length");
    if (sha_length > 128U) throw std::runtime_error("AMR patch migration wire radiation SHA is too long");
    for (std::uint64_t i = 0U; i < sha_length; ++i) {
      record.radiation_spectral_sha256.push_back(static_cast<char>(in.u8("radiation_sha")));
    }
    record.radiation_group_count = in.u32("radiation_group_count");
    record.radiation_scale_factor = in.f64("radiation_scale_factor");
    if (record.radiation_group_count == 0U || record.radiation_group_count > 4096U ||
        !(record.radiation_scale_factor > 0.0) || !std::isfinite(record.radiation_scale_factor)) {
      throw std::runtime_error("AMR patch migration wire radiation group count or epoch is invalid");
    }
    core::RadiationPatchRecord& r = record.radiation_record;
    r.patch_id = in.u64("radiation_patch_id");
    r.geometry_generation = in.u64("radiation_geometry_generation");
    r.level = in.i32("radiation_level");
    r.nx = in.u32("radiation_nx");
    r.ny = in.u32("radiation_ny");
    r.nz = in.u32("radiation_nz");
    r.origin_x_comoving = in.f64("radiation_origin_x");
    r.origin_y_comoving = in.f64("radiation_origin_y");
    r.origin_z_comoving = in.f64("radiation_origin_z");
    r.cell_width_x_comoving = in.f64("radiation_width_x");
    r.cell_width_y_comoving = in.f64("radiation_width_y");
    r.cell_width_z_comoving = in.f64("radiation_width_z");
    // A05-08: checked dimensions (patch lanes are 16-bit) and checked value
    // count; every lane length is verified against the remaining packet
    // bytes BEFORE it is allocated.
    if (r.nx == 0U || r.ny == 0U || r.nz == 0U || r.nx > 65535U || r.ny > 65535U || r.nz > 65535U) {
      throw std::runtime_error("AMR patch migration wire radiation dimensions are invalid");
    }
    const std::uint64_t expected = core::checkedMemoryBytesMultiply(
        core::checkedMemoryBytesMultiply(static_cast<std::uint64_t>(r.nx) * r.ny, r.nz, "radiation cells"),
        record.radiation_group_count, "radiation values");
    for (std::vector<double>* lane : {&record.radiation_energy_comoving, &record.radiation_flux_x_comoving,
                                      &record.radiation_flux_y_comoving, &record.radiation_flux_z_comoving}) {
      const std::uint64_t count = in.u64("radiation_value_count");
      if (count != expected || count > 1'000'000'000ULL ||
          core::checkedMemoryBytesMultiply(count, sizeof(double), "radiation lane bytes") >
              static_cast<std::uint64_t>(bytes.size() - in.offset())) {
        throw std::runtime_error("AMR patch migration wire radiation value count mismatch");
      }
      lane->resize(core::checkedIntegralNarrow<std::size_t>(count, "radiation_value_count"));
      for (double& v : *lane) v = in.f64("radiation_value");
    }
    const std::uint64_t remainder_count = in.u64("radiation_remainder_count");
    const std::uint64_t remainder_expected =
        expected / record.radiation_group_count * core::RadiationMomentSoa::k_species_remainder_count;
    if (remainder_count != 0U &&
        (remainder_count != remainder_expected ||
         core::checkedMemoryBytesMultiply(remainder_count, sizeof(double), "radiation remainder bytes") >
             static_cast<std::uint64_t>(bytes.size() - in.offset()))) {
      throw std::runtime_error("AMR patch migration wire radiation value count mismatch");
    }
    record.radiation_species_remainder_mass_code.resize(
        core::checkedIntegralNarrow<std::size_t>(remainder_count, "radiation_remainder_count"));
    for (double& v : record.radiation_species_remainder_mass_code) v = in.f64("radiation_remainder");
  }
  if (!in.atEnd()) throw std::runtime_error("AMR patch migration wire record has trailing bytes");
  return record;
}

std::uint64_t fnv1a64(std::span<const std::uint8_t> bytes, std::uint64_t seed) noexcept {
  std::uint64_t hash = seed;
  for (const std::uint8_t byte : bytes) hash = (hash ^ byte) * k_fnv1a64_prime;
  return hash;
}

namespace {

template <typename TRecord, typename TWrite>
[[nodiscard]] RecordWireDigest digestRecord(const TRecord& record, TWrite&& write) {
  WireWriter out = WireWriter::digest();
  write(out, record);
  return RecordWireDigest{.bytes = out.position(), .fnv1a64 = out.digestValue()};
}

template <typename TRecord, typename TWrite>
void encodeRecordRange(const TRecord& record, std::uint64_t offset, std::span<std::uint8_t> range,
                       TWrite&& write) {
  WireWriter out = WireWriter::window(core::checkedIntegralNarrow<std::size_t>(offset, "migration range offset"), range);
  write(out, record);
  if (offset > out.position() || range.size() > out.position() - offset) {
    throw std::out_of_range("migration record range lies outside the record's logical wire image");
  }
}

void writeFragmentHeader(WireWriter& out, std::uint64_t record_sequence, std::uint64_t record_total_bytes,
                         std::uint64_t fragment_offset, std::uint64_t record_digest, std::size_t payload_bytes) {
  if (fragment_offset > record_total_bytes || payload_bytes > record_total_bytes - fragment_offset) {
    throw std::invalid_argument("migration fragment lies outside encoded record extent");
  }
  out.u32(k_fragment_wire_version);
  out.u64(record_sequence);
  out.u64(record_total_bytes);
  out.u64(fragment_offset);
  out.u64(record_digest);
  out.u32(core::checkedIntegralNarrow<std::uint32_t>(payload_bytes, "migration fragment payload bytes"));
}

}  // namespace

RecordWireDigest digestParticleMigrationRecord(const core::ParticleMigrationRecord& record) {
  return digestRecord(record, writeParticleRecord);
}
RecordWireDigest digestAmrPatchMigrationRecord(const core::AmrPatchMigrationRecord& record) {
  return digestRecord(record, writeAmrPatchRecord);
}
RecordWireDigest digestDmoParticleMigrationRecord(const DmoParticleMigrationRecord& record) {
  return digestRecord(record, writeDmoParticleRecord);
}

void encodeParticleMigrationRecordRange(
    const core::ParticleMigrationRecord& record, std::uint64_t offset, std::span<std::uint8_t> out) {
  encodeRecordRange(record, offset, out, writeParticleRecord);
}
void encodeAmrPatchMigrationRecordRange(
    const core::AmrPatchMigrationRecord& record, std::uint64_t offset, std::span<std::uint8_t> out) {
  encodeRecordRange(record, offset, out, writeAmrPatchRecord);
}
void encodeDmoParticleMigrationRecordRange(
    const DmoParticleMigrationRecord& record, std::uint64_t offset, std::span<std::uint8_t> out) {
  encodeRecordRange(record, offset, out, writeDmoParticleRecord);
}

std::vector<std::uint8_t> encodeFragment(
    std::uint64_t record_sequence,
    std::uint64_t record_total_bytes,
    std::uint64_t fragment_offset,
    std::span<const std::uint8_t> payload,
    std::uint64_t record_digest) {
  WireWriter out;
  writeFragmentHeader(out, record_sequence, record_total_bytes, fragment_offset, record_digest, payload.size());
  out.bytes(payload);
  return std::move(out).take();
}

std::span<std::uint8_t> prepareFragment(
    std::vector<std::uint8_t>& buffer,
    std::uint64_t record_sequence,
    std::uint64_t record_total_bytes,
    std::uint64_t fragment_offset,
    std::uint64_t record_digest,
    std::size_t payload_bytes) {
  const std::size_t total = core::checkedSizeAdd(k_fragment_header_bytes, payload_bytes, "migration fragment bytes");
  buffer.resize(total);
  WireWriter header = WireWriter::window(0U, std::span<std::uint8_t>(buffer.data(), k_fragment_header_bytes));
  writeFragmentHeader(header, record_sequence, record_total_bytes, fragment_offset, record_digest, payload_bytes);
  if (header.position() != k_fragment_header_bytes) {
    throw std::logic_error("migration fragment header size contract mismatch");
  }
  return std::span<std::uint8_t>(buffer.data() + k_fragment_header_bytes, payload_bytes);
}

FragmentView decodeFragment(std::span<const std::uint8_t> bytes) {
  WireReader in(bytes);
  if (in.u32("fragment_wire_version") != k_fragment_wire_version) {
    throw std::runtime_error("unsupported migration fragment wire version");
  }
  FragmentView fragment;
  fragment.record_sequence = in.u64("fragment_record_sequence");
  fragment.record_total_bytes = in.u64("fragment_record_total_bytes");
  fragment.fragment_offset = in.u64("fragment_offset");
  fragment.record_digest = in.u64("fragment_record_digest");
  const std::size_t payload_bytes = in.u32("fragment_payload_bytes");
  if (fragment.fragment_offset > fragment.record_total_bytes ||
      payload_bytes > fragment.record_total_bytes - fragment.fragment_offset) {
    throw std::runtime_error("migration fragment metadata exceeds encoded record extent");
  }
  fragment.payload = in.remainingPayload(payload_bytes, "fragment_payload");
  if (!in.atEnd()) throw std::runtime_error("migration fragment has trailing bytes");
  return fragment;
}

bool InboundRecordAssembler::accept(const FragmentView& fragment) {
  if (m_completed) throw std::logic_error("migration inbound record must be released before the next fragment");
  if (!m_active) {
    if (fragment.record_sequence != m_sequence) {
      throw std::runtime_error(
          "migration fragment record sequence is duplicated, reordered or foreign (expected " +
          std::to_string(m_sequence) + ", received " + std::to_string(fragment.record_sequence) + ")");
    }
    if (m_sequence >= m_expected_records) {
      throw std::runtime_error("migration fragment stream carries more records than were agreed");
    }
    if (fragment.fragment_offset != 0U) {
      throw std::runtime_error("migration record stream is missing its leading fragment");
    }
    if (fragment.record_total_bytes == 0U ||
        (m_max_record_bytes != 0U && fragment.record_total_bytes > m_max_record_bytes)) {
      throw std::runtime_error("migration record fragment exceeds its agreed sequence or extent");
    }
    m_buffer.resize(core::checkedIntegralNarrow<std::size_t>(
        fragment.record_total_bytes, "migration inbound record bytes"));
    m_total_bytes = fragment.record_total_bytes;
    m_digest = fragment.record_digest;
    m_received_bytes = 0U;
    m_active = true;
  }
  if (fragment.record_sequence != m_sequence || fragment.record_total_bytes != m_total_bytes ||
      fragment.record_digest != m_digest) {
    throw std::runtime_error("migration fragment sequence/extent/digest contract mismatch");
  }
  if (fragment.fragment_offset != m_received_bytes) {
    throw std::runtime_error(
        "migration fragment offset is duplicated, overlapping or leaves a gap (expected " +
        std::to_string(m_received_bytes) + ", received " + std::to_string(fragment.fragment_offset) + ")");
  }
  if (fragment.payload.empty()) throw std::runtime_error("migration fragment carries no payload");
  if (fragment.payload.size() > m_total_bytes - m_received_bytes) {
    throw std::runtime_error("migration fragment exceeds inbound record assembly capacity");
  }
  std::copy(fragment.payload.begin(), fragment.payload.end(),
            m_buffer.begin() + static_cast<std::ptrdiff_t>(m_received_bytes));
  m_received_bytes += fragment.payload.size();
  if (m_received_bytes != m_total_bytes) return false;
  if (fnv1a64(std::span<const std::uint8_t>(m_buffer)) != m_digest) {
    throw std::runtime_error("migration record failed its digest check: corrupt section rejected before decode");
  }
  m_completed = true;
  return true;
}

std::span<const std::uint8_t> InboundRecordAssembler::completedRecord() const {
  if (!m_completed) throw std::logic_error("migration inbound record is not complete");
  return std::span<const std::uint8_t>(m_buffer);
}

void InboundRecordAssembler::releaseCompleted() {
  if (!m_completed) throw std::logic_error("migration inbound record is not complete");
  std::vector<std::uint8_t>().swap(m_buffer);
  m_completed = false;
  m_active = false;
  ++m_sequence;
  m_total_bytes = 0U;
  m_received_bytes = 0U;
  m_digest = 0U;
}

void InboundRecordAssembler::requireComplete() const {
  if (m_active || m_completed || !m_buffer.empty() || m_sequence != m_expected_records) {
    throw std::runtime_error("migration packet exchange ended with an incomplete record assembly (received " +
                             std::to_string(m_sequence) + " of " + std::to_string(m_expected_records) +
                             " records)");
  }
}

std::size_t estimateParticleMigrationWireUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_particle_index) {
  if (local_particle_index >= state.particles.size()) {
    throw std::out_of_range("particle migration wire estimate local index out of range");
  }
  core::ParticleMigrationRecord representative;
  representative.species_tag = state.particleSpeciesTag(local_particle_index);
  representative.has_scheduler_fields = true;
  representative.has_gravity_softening_value = !state.particle_sidecar.gravity_softening_comoving.empty();
  representative.has_gravity_softening_override =
      state.particle_sidecar.hasGravitySofteningOverride(local_particle_index);
  representative.has_neutrino_density_contrast = !state.particle_sidecar.neutrino_density_contrast.empty();
  const auto species = static_cast<core::ParticleSpecies>(representative.species_tag);
  representative.has_gas_cell_fields = species == core::ParticleSpecies::kGas;
  representative.has_star_fields = species == core::ParticleSpecies::kStar;
  representative.has_black_hole_fields = species == core::ParticleSpecies::kBlackHole;
  representative.has_tracer_fields = species == core::ParticleSpecies::kTracer;
  std::size_t bytes = encodedSize(representative);
  if (representative.has_gas_cell_fields) {
    bytes = core::checkedSizeAdd(bytes, core::checkedSizeMultiply(
        (state.gas_composition.enabled() ? state.gas_composition.packedRowWidth() : 0U), sizeof(double), "gas particle composition wire width"),
        "gas particle composition wire bound");
  }
  for (const core::ModuleSidecarBlock* block : state.sidecars.blocksSortedByName()) {
    if (block == nullptr || !block->isParticleIndexed()) continue;
    bytes = core::checkedSizeAdd(bytes, moduleWireUpperBound(*block), "particle migration module wire upper bound");
  }
  return bytes;
}

std::size_t estimateAmrPatchMigrationWireUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_patch_index) {
  if (local_patch_index >= state.patches.size()) {
    throw std::out_of_range("AMR migration wire estimate patch index out of range");
  }
  const auto cell_count = static_cast<std::size_t>(state.patches.cell_count[local_patch_index]);
  const auto cell_wire_bytes = core::checkedSizeAdd(
      sizeof(std::uint32_t) + k_gas_fields_wire_bytes + k_gas_scheduler_wire_bytes,
      core::checkedSizeMultiply((state.gas_composition.enabled() ? state.gas_composition.packedRowWidth() : 0U), sizeof(double),
                                "AMR gas composition wire width"),
      "AMR gas row wire width");
  std::size_t bytes = core::checkedSizeAdd(k_amr_patch_fixed_wire_bytes,
      core::checkedSizeMultiply(cell_count, cell_wire_bytes, "AMR migration gas wire bound"),
      "AMR patch migration wire bound");
  const std::uint64_t patch_id = state.patches.patch_id[local_patch_index];
  // Pass 06: magnetic face payload (fixed 80 B record header + 3 counts +
  // 8 B per face), exact for the patch's dimensions.
  if (!state.magnetic_faces.empty()) {
    const std::uint64_t nx = state.patches.cell_dim_x[local_patch_index];
    const std::uint64_t ny = state.patches.cell_dim_y[local_patch_index];
    const std::uint64_t nz = state.patches.cell_dim_z[local_patch_index];
    const std::uint64_t faces = (nx + 1U) * ny * nz + nx * (ny + 1U) * nz + nx * ny * (nz + 1U);
    bytes = core::checkedSizeAdd(
        bytes, core::checkedIntegralNarrow<std::size_t>(80U + 24U + 8U + 128U + 8U * faces,
                                                        "magnetic wire bytes"),
        "AMR migration magnetic wire upper bound");
  }
  if (state.radiation.initialized() && !state.radiation.empty()) {
    const auto values = core::checkedSizeMultiply(cell_count, state.radiation.group_count,
                                                 "AMR radiation migration values");
    const auto payload = core::checkedSizeMultiply(values, 4U * sizeof(double),
                                                  "AMR radiation migration lanes");
    // Identity length, group/epoch, geometry, and four lane counts.
    constexpr std::size_t radiation_header = 8U + 4U + 8U + 80U + 32U;
    const auto header = core::checkedSizeAdd(radiation_header,
        state.radiation.spectral_definition_sha256.size(), "AMR radiation migration metadata");
    bytes = core::checkedSizeAdd(bytes, core::checkedSizeAdd(header, payload,
        "AMR radiation wire bound"), "AMR migration wire bound");
    const std::size_t remainder = state.radiation.species_remainder_mass_code.empty() ? 0U
        : core::checkedSizeMultiply(cell_count,
              core::RadiationMomentSoa::k_species_remainder_count * sizeof(double), "AMR radiation remainder");
    bytes = core::checkedSizeAdd(bytes, core::checkedSizeAdd(8U, remainder, "AMR radiation remainder"),
                                 "AMR migration wire bound");
  }
  for (const core::PendingFluxRegisterRecord& pending : state.pending_flux_registers.records()) {
    if (pending.coarse_patch_id == patch_id) {
      bytes = core::checkedSizeAdd(
          bytes, k_pending_flux_wire_bytes,
          "AMR migration pending flux-register wire upper bound");
    }
  }
  for (const core::AmrTemporalBoundaryHistoryRecord& history :
       state.amr_temporal_boundary_history.records()) {
    if (history.patch_id != patch_id) continue;
    const std::size_t cell_bytes = core::checkedSizeMultiply(
        history.cells.size(), k_temporal_history_cell_wire_bytes,
        "AMR migration temporal-history cell wire upper bound");
    bytes = core::checkedSizeAdd(
        bytes,
        core::checkedSizeAdd(
            k_temporal_history_fixed_wire_bytes, cell_bytes,
            "AMR migration temporal-history wire upper bound"),
        "AMR migration wire upper bound");
  }
  return bytes;
}


std::size_t estimateParticleMigrationDynamicHeapUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_particle_index) {
  if (local_particle_index >= state.particles.size()) {
    throw std::out_of_range("particle migration heap estimate local index out of range");
  }
  std::size_t bytes = state.particleSpeciesTag(local_particle_index) ==
      static_cast<std::uint32_t>(core::ParticleSpecies::kGas)
      ? core::checkedSizeMultiply((state.gas_composition.enabled() ? state.gas_composition.packedRowWidth() : 0U), sizeof(double),
                                  "gas particle composition heap width")
      : 0U;
  std::size_t module_count = 0U;
  for (const core::ModuleSidecarBlock* block : state.sidecars.blocksSortedByName()) {
    if (block == nullptr || !block->isParticleIndexed()) continue;
    ++module_count;
    bytes = core::checkedSizeAdd(
        bytes,
        core::checkedSizeAdd(
            block->module_name.size(), block->row_stride_bytes,
            "particle migration module dynamic bytes"),
        "particle migration dynamic heap bytes");
  }
  bytes = core::checkedSizeAdd(
      bytes,
      core::checkedSizeMultiply(
          module_count, sizeof(core::ModuleParticleSidecarPayload),
          "particle migration module payload vector bytes"),
      "particle migration dynamic heap bytes");
  return bytes;
}

std::size_t estimateAmrPatchMigrationDynamicHeapUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_patch_index) {
  if (local_patch_index >= state.patches.size()) {
    throw std::out_of_range("AMR migration heap estimate patch index out of range");
  }
  const std::size_t cell_count = state.patches.cell_count[local_patch_index];
  std::size_t bytes = core::checkedSizeAdd(
      core::checkedSizeMultiply(
          cell_count, sizeof(core::GasCellMigrationRecord),
          "AMR migration gas-cell vector bytes"),
      core::checkedSizeMultiply(
          cell_count, sizeof(core::GasCellSchedulerMigrationRecord),
          "AMR migration scheduler vector bytes"),
      "AMR migration dynamic heap bytes");
  bytes = core::checkedSizeAdd(bytes, core::checkedSizeMultiply(
      core::checkedSizeMultiply(cell_count, (state.gas_composition.enabled() ? state.gas_composition.packedRowWidth() : 0U),
                                "AMR gas composition heap values"),
      sizeof(double), "AMR gas composition heap bytes"), "AMR heap bound");
  const std::uint64_t patch_id = state.patches.patch_id[local_patch_index];
  if (!state.magnetic_faces.empty()) {  // pass 06: three magnetic face vectors
    const std::uint64_t nx = state.patches.cell_dim_x[local_patch_index];
    const std::uint64_t ny = state.patches.cell_dim_y[local_patch_index];
    const std::uint64_t nz = state.patches.cell_dim_z[local_patch_index];
    const std::uint64_t faces = (nx + 1U) * ny * nz + nx * (ny + 1U) * nz + nx * ny * (nz + 1U);
    const auto lanes = core::checkedIntegralNarrow<std::size_t>(8U * faces, "magnetic heap bytes");
    bytes = core::checkedSizeAdd(bytes, core::checkedSizeAdd(lanes,
        state.magnetic_faces.coefficient_table_sha256.size() + 1U, "magnetic heap payload"),
        "AMR migration magnetic heap bytes");
  }
  if (state.radiation.initialized() && !state.radiation.empty()) {
    const auto values = core::checkedSizeMultiply(cell_count, state.radiation.group_count,
                                                 "AMR radiation migration values");
    const auto payload = core::checkedSizeMultiply(values, 4U * sizeof(double),
                                                  "AMR radiation migration lanes");
    bytes = core::checkedSizeAdd(bytes, core::checkedSizeAdd(payload,
        state.radiation.spectral_definition_sha256.size() + 1U, "radiation heap payload"),
        "AMR migration radiation heap bytes");
    if (!state.radiation.species_remainder_mass_code.empty()) {
      bytes = core::checkedSizeAdd(bytes, core::checkedSizeMultiply(cell_count,
          core::RadiationMomentSoa::k_species_remainder_count * sizeof(double), "AMR radiation remainder"),
          "AMR migration radiation heap bytes");
    }
  }
  for (const core::PendingFluxRegisterRecord& pending : state.pending_flux_registers.records()) {
    if (pending.coarse_patch_id == patch_id) {
      bytes = core::checkedSizeAdd(
          bytes, sizeof(core::PendingFluxRegisterRecord),
          "AMR migration pending flux-register vector bytes");
    }
  }
  for (const core::AmrTemporalBoundaryHistoryRecord& history :
       state.amr_temporal_boundary_history.records()) {
    if (history.patch_id != patch_id) continue;
    bytes = core::checkedSizeAdd(
        bytes, sizeof(core::AmrTemporalBoundaryHistoryRecord),
        "AMR migration temporal-history record bytes");
    bytes = core::checkedSizeAdd(
        bytes,
        core::checkedSizeMultiply(
            history.cells.size(), sizeof(core::AmrTemporalBoundaryHistoryCellRecord),
            "AMR migration temporal-history cell vector bytes"),
        "AMR migration temporal-history dynamic heap bytes");
  }
  return bytes;
}

ParticleWireReferenceWidths particleWireReferenceWidths() {
  core::ParticleMigrationRecord dm;
  dm.species_tag = static_cast<std::uint32_t>(core::ParticleSpecies::kDarkMatter);
  dm.has_scheduler_fields = true;
  const std::size_t dm_bytes = encodeParticleMigrationRecord(dm).size();

  core::ParticleMigrationRecord gas = dm;
  gas.species_tag = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
  gas.has_gas_cell_fields = true;
  core::ParticleMigrationRecord star = dm;
  star.species_tag = static_cast<std::uint32_t>(core::ParticleSpecies::kStar);
  star.has_star_fields = true;
  core::ParticleMigrationRecord black_hole = dm;
  black_hole.species_tag = static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole);
  black_hole.has_black_hole_fields = true;
  core::ParticleMigrationRecord tracer = dm;
  tracer.species_tag = static_cast<std::uint32_t>(core::ParticleSpecies::kTracer);
  tracer.has_tracer_fields = true;

  return ParticleWireReferenceWidths{
      .dark_matter_bytes = dm_bytes,
      .gas_extra_bytes = encodeParticleMigrationRecord(gas).size() - dm_bytes,
      .star_extra_bytes = encodeParticleMigrationRecord(star).size() - dm_bytes,
      .black_hole_extra_bytes = encodeParticleMigrationRecord(black_hole).size() - dm_bytes,
      .tracer_extra_bytes = encodeParticleMigrationRecord(tracer).size() - dm_bytes,
  };
}


// ---------------------------------------------------------------------------
// Pass 20B: state-based patch producer and incremental patch decoder.
// ---------------------------------------------------------------------------
namespace {

constexpr std::size_t k_patch_head_bytes = 4U + 90U + 8U;
constexpr std::size_t k_cell_prefix_bytes = sizeof(std::uint32_t) + k_gas_fields_wire_bytes;
constexpr std::size_t k_magnetic_header_bytes = 8U + 8U + 4U + 3U * 4U + 6U * 8U;
constexpr std::size_t k_radiation_header_bytes = 4U + 8U + 8U + 8U + 4U + 3U * 4U + 6U * 8U;
constexpr std::size_t k_max_sha_bytes = 128U;
constexpr std::size_t k_value_batch = 64U;

[[nodiscard]] std::array<std::uint64_t, 3> faceCountsOf(const core::MagneticFacePatchRecord& m) {
  const auto mul = [](std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    return core::checkedMemoryBytesMultiply(core::checkedMemoryBytesMultiply(a, b, "magnetic faces"), c,
                                            "magnetic faces");
  };
  return {mul(m.nx + 1ULL, m.ny, m.nz), mul(m.nx, m.ny + 1ULL, m.nz), mul(m.nx, m.ny, m.nz + 1ULL)};
}

[[nodiscard]] std::uint64_t radiationCountOf(const core::RadiationPatchRecord& r, std::uint32_t groups) {
  return core::checkedMemoryBytesMultiply(
      core::checkedMemoryBytesMultiply(static_cast<std::uint64_t>(r.nx) * r.ny, r.nz, "radiation cells"), groups,
      "radiation values");
}

void writeStatePatchRecord(WireWriter& out, const AmrPatchStateWireSource& source) {
  const core::SimulationState& state = source.state();
  const core::AmrPatchInboundShape shape = source.shape();
  core::AmrPatchMigrationFields patch = state.amrPatchMigrationFieldsForRow(source.patchIndex());
  patch.owning_rank = source.destinationRank();
  const std::uint32_t first_cell = state.patches.first_cell[source.patchIndex()];
  out.u32(k_amr_patch_record_wire_version);
  appendAmrPatchFields(out, patch);
  out.u64(static_cast<std::uint64_t>(shape.cell_count));
  const std::uint64_t cell_bytes = k_cell_prefix_bytes + 8U * source.compositionWidth();
  out.elements(shape.cell_count, cell_bytes, [&](std::uint64_t k) {
    core::GasCellMigrationFields fields =
        state.gasCellMigrationFieldsForRow(first_cell + static_cast<std::uint32_t>(k));
    fields.patch_index = 0U;
    fields.owning_patch_id = patch.patch_id;
    fields.destination_local_cell_row = static_cast<std::uint32_t>(k);
    out.u32(source.destinationRank());
    appendGasFields(out, fields);
  });
  out.u64(static_cast<std::uint64_t>(shape.cell_count));
  const core::HierarchicalTimeBinScheduler& scheduler = source.gasScheduler();
  out.elements(shape.cell_count, k_gas_scheduler_wire_bytes, [&](std::uint64_t k) {
    const std::uint32_t row = first_cell + static_cast<std::uint32_t>(k);
    const auto gas_cell_id = state.gas_cell_identity.gasCellIdForLocalRow(row);
    if (!gas_cell_id.has_value()) {
      throw std::runtime_error("patch migration producer: identity map is missing a cell row");
    }
    appendGasSchedulerRecord(out, core::GasCellSchedulerMigrationRecord{
        .gas_cell_id = *gas_cell_id,
        .bin_index = scheduler.binIndex(row),
        .next_activation_tick = scheduler.nextActivationTick(row),
        .pending_bin_index = scheduler.pendingBinIndex(row),
    });
  });
  out.u64(0U);  // pending flux registers: drained (checked at construction)
  out.u64(0U);  // temporal-boundary histories: drained
  const core::MagneticFacePatchRecord* magnetic = source.magnetic();
  out.u8(magnetic != nullptr ? 1U : 0U);
  if (magnetic != nullptr) {
    appendMagneticHeader(out, state.magnetic_faces.coefficient_table_sha256, *magnetic);
    const std::array<std::uint64_t, 3> counts = faceCountsOf(*magnetic);
    const std::array<const core::AlignedVector<double>*, 3> lanes{
        &state.magnetic_faces.face_flux_x_comoving, &state.magnetic_faces.face_flux_y_comoving,
        &state.magnetic_faces.face_flux_z_comoving};
    const std::array<std::uint64_t, 3> offsets{
        magnetic->flux_x_offset, magnetic->flux_y_offset, magnetic->flux_z_offset};
    for (std::size_t axis = 0U; axis < 3U; ++axis) {
      out.u64(counts[axis]);
      const double* values = lanes[axis]->data() + offsets[axis];
      out.elements(counts[axis], sizeof(double), [&](std::uint64_t i) { out.f64(values[i]); });
    }
  }
  const core::RadiationPatchRecord* radiation = source.radiation();
  out.u8(radiation != nullptr ? 1U : 0U);
  if (radiation != nullptr) {
    const core::RadiationMomentSoa& moments = state.radiation;
    appendRadiationHeader(out, moments.spectral_definition_sha256, moments.group_count, moments.scale_factor,
                          *radiation);
    const std::uint64_t count = radiationCountOf(*radiation, moments.group_count);
    for (const core::AlignedVector<double>* lane :
         {&moments.energy_density_comoving, &moments.flux_x_comoving, &moments.flux_y_comoving,
          &moments.flux_z_comoving}) {
      out.u64(count);
      const double* values = lane->data() + radiation->value_offset;
      out.elements(count, sizeof(double), [&](std::uint64_t i) { out.f64(values[i]); });
    }
    const std::uint64_t remainder_count = moments.species_remainder_mass_code.empty() ? 0U
        : count / moments.group_count * core::RadiationMomentSoa::k_species_remainder_count;
    out.u64(remainder_count);
    const double* remainder = remainder_count == 0U ? nullptr
        : moments.species_remainder_mass_code.data() + moments.speciesRemainderOffset(*radiation);
    out.elements(remainder_count, sizeof(double), [&](std::uint64_t i) { out.f64(remainder[i]); });
  }
}

}  // namespace

AmrPatchStateWireSource::AmrPatchStateWireSource(const core::SimulationState& state,
                                                 const core::HierarchicalTimeBinScheduler& gas_scheduler,
                                                 std::uint32_t patch_index, std::uint32_t destination_rank)
    : m_state(&state), m_scheduler(&gas_scheduler), m_patch_index(patch_index), m_destination(destination_rank) {
  if (patch_index >= state.patches.size()) {
    throw std::out_of_range("patch migration producer: local patch index is out of range");
  }
  if (gas_scheduler.elementCount() != state.cells.size()) {
    throw std::invalid_argument("patch migration producer: gas scheduler size mismatch");
  }
  const std::uint32_t first_cell = state.patches.first_cell[patch_index];
  const std::uint32_t cell_count = state.patches.cell_count[patch_index];
  if (static_cast<std::uint64_t>(first_cell) + cell_count > state.cells.size()) {
    throw std::runtime_error("patch migration producer: patch cell range is outside CellSoa");
  }
  const std::uint64_t patch_id = state.patches.patch_id[patch_index];
  for (const core::PendingFluxRegisterRecord& pending : state.pending_flux_registers.records()) {
    if (pending.coarse_patch_id == patch_id) {
      throw std::logic_error("patch migration producer requires drained AMR flux registers");
    }
  }
  for (const core::AmrTemporalBoundaryHistoryRecord& history : state.amr_temporal_boundary_history.records()) {
    if (history.patch_id == patch_id) {
      throw std::logic_error("patch migration producer requires drained AMR temporal history");
    }
  }
  if (!state.magnetic_faces.empty()) {
    for (const core::MagneticFacePatchRecord& m : state.magnetic_faces.patches) {
      if (m.patch_id != patch_id) continue;
      const std::array<std::uint64_t, 3> counts = faceCountsOf(m);
      if (m.flux_x_offset + counts[0] > state.magnetic_faces.face_flux_x_comoving.size() ||
          m.flux_y_offset + counts[1] > state.magnetic_faces.face_flux_y_comoving.size() ||
          m.flux_z_offset + counts[2] > state.magnetic_faces.face_flux_z_comoving.size()) {
        throw std::runtime_error("patch migration producer: magnetic record exceeds its face lanes");
      }
      m_magnetic = &m;
      break;
    }
    if (m_magnetic == nullptr && cell_count != 0U) {
      throw std::runtime_error("patch migration producer: magnetized state has no face record for a migrating patch");
    }
  }
  if (state.radiation.initialized() && !state.radiation.empty()) {
    for (const core::RadiationPatchRecord& r : state.radiation.patches) {
      if (r.patch_id != patch_id) continue;
      if (r.value_offset + radiationCountOf(r, state.radiation.group_count) >
          state.radiation.energy_density_comoving.size()) {
        throw std::runtime_error("patch migration producer: radiation record exceeds its lanes");
      }
      m_radiation = &r;
      break;
    }
    if (m_radiation == nullptr && cell_count != 0U) {
      throw std::runtime_error("patch migration producer: radiation state has no record for a migrating patch");
    }
  }
  m_composition_width = state.gas_composition.enabled() ? state.gas_composition.packedRowWidth() : 0U;

  const core::AmrPatchMigrationFields fields = state.amrPatchMigrationFieldsForRow(patch_index);
  m_shape.patch_id = fields.patch_id;
  m_shape.cell_count = fields.cell_count;
  m_shape.level = fields.level;
  m_shape.cell_dims = {fields.cell_dim_x, fields.cell_dim_y, fields.cell_dim_z};
  m_shape.has_magnetic_faces = m_magnetic != nullptr;
  m_shape.has_radiation = m_radiation != nullptr;
  m_shape.has_species_remainder =
      m_radiation != nullptr && !state.radiation.species_remainder_mass_code.empty();
  if (state.gas_composition.enabled() && state.gas_composition.sparseStorageEnabled()) {
    for (std::uint32_t k = 0U; k < cell_count; ++k) {
      m_shape.explicit_sparse_rows += state.gas_composition.hasExplicitSparseRow(first_cell + k) ? 1U : 0U;
    }
  }

  const auto add = [](std::uint64_t a, std::uint64_t b) {
    return core::checkedMemoryBytesAdd(a, b, "patch migration wire bytes");
  };
  const auto mul = [](std::uint64_t a, std::uint64_t b) {
    return core::checkedMemoryBytesMultiply(a, b, "patch migration wire bytes");
  };
  std::uint64_t bytes = k_patch_head_bytes;
  bytes = add(bytes, mul(cell_count, k_cell_prefix_bytes + 8U * m_composition_width));
  bytes = add(bytes, add(8U, mul(cell_count, k_gas_scheduler_wire_bytes)));
  bytes = add(bytes, 16U);
  bytes = add(bytes, 1U);
  if (m_magnetic != nullptr) {
    const std::array<std::uint64_t, 3> counts = faceCountsOf(*m_magnetic);
    bytes = add(bytes, 8U + state.magnetic_faces.coefficient_table_sha256.size() + k_magnetic_header_bytes);
    for (const std::uint64_t n : counts) bytes = add(bytes, add(8U, mul(n, sizeof(double))));
  }
  bytes = add(bytes, 1U);
  if (m_radiation != nullptr) {
    const std::uint64_t n = radiationCountOf(*m_radiation, state.radiation.group_count);
    bytes = add(bytes, 8U + state.radiation.spectral_definition_sha256.size() + k_radiation_header_bytes);
    bytes = add(bytes, mul(4U, add(8U, mul(n, sizeof(double)))));
    const std::uint64_t remainder = m_shape.has_species_remainder
        ? n / state.radiation.group_count * core::RadiationMomentSoa::k_species_remainder_count
        : 0U;
    bytes = add(bytes, add(8U, mul(remainder, sizeof(double))));
  }
  m_bytes = bytes;
}

RecordWireDigest AmrPatchStateWireSource::digest() const {
  WireWriter out = WireWriter::digest();
  writeStatePatchRecord(out, *this);
  if (out.position() != m_bytes) {
    throw std::logic_error("patch migration producer: logical length differs from its section layout");
  }
  return RecordWireDigest{.bytes = out.position(), .fnv1a64 = out.digestValue()};
}

void AmrPatchStateWireSource::encodeRange(std::uint64_t offset, std::span<std::uint8_t> out) const {
  if (offset > m_bytes || out.size() > m_bytes - offset) {
    throw std::out_of_range("patch migration producer: range is outside the record");
  }
  if (out.empty()) return;
  WireWriter writer = WireWriter::window(core::checkedIntegralNarrow<std::size_t>(offset, "patch range offset"), out);
  writeStatePatchRecord(writer, *this);
}

AmrPatchStreamDecoder::AmrPatchStreamDecoder(std::size_t composition_width)
    : m_composition_width(composition_width) {
  m_staging.reserve(static_cast<std::size_t>(stagingBytes(composition_width)));
  m_sha.reserve(k_max_sha_bytes);
}

std::uint64_t AmrPatchStreamDecoder::stagingBytes(std::size_t composition_width) noexcept {
  const std::uint64_t cell = k_cell_prefix_bytes + 8U * static_cast<std::uint64_t>(composition_width);
  return std::max<std::uint64_t>({cell, k_max_sha_bytes, k_patch_head_bytes});
}

void AmrPatchStreamDecoder::begin(core::AmrPatchMigrationBuilder& builder, std::size_t slot,
                                  const core::AmrPatchInboundShape& shape, std::uint64_t total_bytes,
                                  std::span<core::GasCellSchedulerMigrationRecord> schedulers) {
  if (m_builder != nullptr) {
    throw std::logic_error("patch migration decoder: previous record is not finished");
  }
  if (schedulers.size() != shape.cell_count) {
    throw std::logic_error("patch migration decoder: scheduler destination does not match the shape");
  }
  m_builder = &builder;
  m_slot = slot;
  m_shape = shape;
  m_schedulers = schedulers;
  m_total = total_bytes;
  m_consumed = 0U;
  m_index = 0U;
  m_lane = 0U;
  m_staging.clear();
  expect(Section::kHead, k_patch_head_bytes);
}

void AmrPatchStreamDecoder::expect(Section section, std::size_t bytes) {
  m_section = section;
  m_need = bytes;
  m_staging.clear();
}

void AmrPatchStreamDecoder::feed(std::span<const std::uint8_t> bytes) {
  if (m_builder == nullptr) {
    throw std::logic_error("patch migration decoder: no active record");
  }
  if (bytes.size() > m_total - m_consumed) {
    throw std::runtime_error("patch migration decoder: record exceeds its declared extent");
  }
  while (!bytes.empty()) {
    if (m_section == Section::kDone) {
      throw std::runtime_error("AMR patch migration wire record has trailing bytes");
    }
    if (m_section == Section::kMagneticValues || m_section == Section::kRadiationValues) {
      consumeValues(bytes);
      continue;
    }
    const std::size_t take = std::min(m_need - m_staging.size(), bytes.size());
    m_staging.insert(m_staging.end(), bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(take));
    bytes = bytes.subspan(take);
    m_consumed += take;
    if (m_staging.size() == m_need) handle();
  }
}

void AmrPatchStreamDecoder::consumeValues(std::span<const std::uint8_t>& bytes) {
  std::array<double, k_value_batch> batch{};
  std::size_t count = 0U;
  const std::uint64_t first = m_value_index;
  // A value split across fragments is completed in the staging buffer first.
  if (!m_staging.empty() || bytes.size() < sizeof(double)) {
    const std::size_t take = std::min(sizeof(double) - m_staging.size(), bytes.size());
    m_staging.insert(m_staging.end(), bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(take));
    bytes = bytes.subspan(take);
    m_consumed += take;
    if (m_staging.size() < sizeof(double)) return;
    WireReader in(m_staging);
    batch[count++] = in.f64("patch_lane_value");
    m_staging.clear();
    ++m_value_index;
  }
  const std::size_t whole = static_cast<std::size_t>(std::min<std::uint64_t>(
      {bytes.size() / sizeof(double), m_values - m_value_index, k_value_batch - count}));
  if (whole != 0U) {
    WireReader in(bytes.subspan(0U, whole * sizeof(double)));
    for (std::size_t i = 0U; i < whole; ++i) batch[count++] = in.f64("patch_lane_value");
    bytes = bytes.subspan(whole * sizeof(double));
    m_consumed += whole * sizeof(double);
    m_value_index += whole;
  }
  if (count != 0U) {
    const std::span<const double> values(batch.data(), count);
    if (m_section == Section::kMagneticValues) {
      m_builder->writeMagneticFaces(m_slot, m_lane, static_cast<std::size_t>(first), values);
    } else {
      m_builder->writeRadiationValues(m_slot, m_lane, static_cast<std::size_t>(first), values);
    }
  }
  if (m_value_index == m_values) nextValueLane();
}

void AmrPatchStreamDecoder::nextValueLane() {
  const bool magnetic = m_section == Section::kMagneticValues;
  ++m_lane;
  if (magnetic && m_lane < 3U) {
    expect(Section::kMagneticCount, sizeof(std::uint64_t));
  } else if (!magnetic && m_lane < 5U) {
    expect(Section::kRadiationCount, sizeof(std::uint64_t));
  } else if (magnetic) {
    enterRadiation();
  } else {
    m_section = Section::kDone;
  }
}

void AmrPatchStreamDecoder::enterRadiation() { expect(Section::kRadiationFlag, 1U); }

void AmrPatchStreamDecoder::handle() {
  WireReader in(m_staging);
  switch (m_section) {
    case Section::kHead: {
      if (in.u32("amr_patch_wire_version") != k_amr_patch_record_wire_version) {
        throw std::runtime_error("unsupported AMR patch migration wire version");
      }
      const core::AmrPatchMigrationFields patch = readAmrPatchFields(in);
      if (in.u64("amr_patch_gas_cell_count") != m_shape.cell_count) {
        throw std::runtime_error("AMR patch migration wire gas-cell count disagrees with its agreed shape");
      }
      m_builder->beginPatch(m_slot, patch);
      m_index = 0U;
      expect(Section::kCellPrefix, k_cell_prefix_bytes);
      return;
    }
    case Section::kCellPrefix:
    case Section::kCellComposition: {
      if (m_section == Section::kCellPrefix) {
        WireReader width_reader(std::span<const std::uint8_t>(m_staging).subspan(m_staging.size() - 4U));
        if (width_reader.u32("gas_composition_payload_width") != m_composition_width) {
          throw std::runtime_error("AMR patch migration wire composition width disagrees with the destination layout");
        }
        if (m_composition_width != 0U) {
          m_section = Section::kCellComposition;
          m_need = k_cell_prefix_bytes + 8U * m_composition_width;
          return;
        }
      }
      const std::uint32_t owning_rank = in.u32("gas_cell_owning_rank");
      const core::GasCellMigrationFields fields = readGasFields(in);
      m_builder->writeCell(m_slot, static_cast<std::uint32_t>(m_index), owning_rank, fields);
      if (++m_index < m_shape.cell_count) {
        expect(Section::kCellPrefix, k_cell_prefix_bytes);
      } else {
        expect(Section::kSchedulerCount, sizeof(std::uint64_t));
      }
      return;
    }
    case Section::kSchedulerCount:
      if (in.u64("amr_patch_scheduler_record_count") != m_shape.cell_count) {
        throw std::runtime_error("AMR patch migration wire scheduler record count does not match gas-cell count");
      }
      m_index = 0U;
      expect(Section::kScheduler, k_gas_scheduler_wire_bytes);
      return;
    case Section::kScheduler:
      m_schedulers[m_index] = readGasSchedulerRecord(in);
      if (++m_index < m_shape.cell_count) {
        expect(Section::kScheduler, k_gas_scheduler_wire_bytes);
      } else {
        expect(Section::kLegacyCounts, 2U * sizeof(std::uint64_t));
      }
      return;
    case Section::kLegacyCounts: {
      const std::uint64_t pending = in.u64("amr_patch_pending_flux_count");
      const std::uint64_t history = in.u64("amr_patch_temporal_history_count");
      if (pending != 0U || history != 0U) {
        throw std::runtime_error("streamed AMR patch migration requires drained registers and history");
      }
      expect(Section::kMagneticFlag, 1U);
      return;
    }
    case Section::kMagneticFlag: {
      const std::uint8_t flag = in.u8("amr_patch_magnetic_flag");
      if (flag > 1U) throw std::runtime_error("AMR patch migration wire magnetic flag is invalid");
      if ((flag == 1U) != m_shape.has_magnetic_faces) {
        throw std::runtime_error("AMR patch migration wire magnetic flag disagrees with its agreed shape");
      }
      if (flag == 1U) {
        expect(Section::kMagneticShaLength, sizeof(std::uint64_t));
      } else {
        enterRadiation();
      }
      return;
    }
    case Section::kMagneticShaLength:
    case Section::kRadiationShaLength: {
      m_sha_length = in.u64("patch_sha_length");
      if (m_sha_length > k_max_sha_bytes) throw std::runtime_error("AMR patch migration wire SHA is too long");
      const bool magnetic = m_section == Section::kMagneticShaLength;
      m_sha.clear();
      if (m_sha_length != 0U) {
        expect(magnetic ? Section::kMagneticSha : Section::kRadiationSha, static_cast<std::size_t>(m_sha_length));
      } else {
        expect(magnetic ? Section::kMagneticHeader : Section::kRadiationHeader,
               magnetic ? k_magnetic_header_bytes : k_radiation_header_bytes);
      }
      return;
    }
    case Section::kMagneticSha:
    case Section::kRadiationSha: {
      const bool magnetic = m_section == Section::kMagneticSha;
      m_sha.assign(m_staging.begin(), m_staging.end());
      expect(magnetic ? Section::kMagneticHeader : Section::kRadiationHeader,
             magnetic ? k_magnetic_header_bytes : k_radiation_header_bytes);
      return;
    }
    case Section::kMagneticHeader: {
      core::MagneticFacePatchRecord m;
      m.patch_id = in.u64("magnetic_patch_id");
      m.geometry_generation = in.u64("magnetic_geometry_generation");
      m.level = in.i32("magnetic_level");
      m.nx = in.u32("magnetic_nx");
      m.ny = in.u32("magnetic_ny");
      m.nz = in.u32("magnetic_nz");
      m.origin_x_comoving = in.f64("magnetic_origin_x");
      m.origin_y_comoving = in.f64("magnetic_origin_y");
      m.origin_z_comoving = in.f64("magnetic_origin_z");
      m.cell_width_x_comoving = in.f64("magnetic_width_x");
      m.cell_width_y_comoving = in.f64("magnetic_width_y");
      m.cell_width_z_comoving = in.f64("magnetic_width_z");
      if (m.nx != m_shape.cell_dims[0] || m.ny != m_shape.cell_dims[1] || m.nz != m_shape.cell_dims[2] ||
          m.patch_id != m_shape.patch_id) {
        throw std::runtime_error("AMR patch migration wire magnetic dimensions do not match its gas patch");
      }
      m_builder->beginMagnetic(m_slot, m, m_sha);
      m_lane = 0U;
      expect(Section::kMagneticCount, sizeof(std::uint64_t));
      return;
    }
    case Section::kMagneticCount:
    case Section::kRadiationCount: {
      const bool magnetic = m_section == Section::kMagneticCount;
      const std::uint64_t count = in.u64("patch_lane_value_count");
      const std::uint64_t nx = m_shape.cell_dims[0];
      const std::uint64_t ny = m_shape.cell_dims[1];
      const std::uint64_t nz = m_shape.cell_dims[2];
      const std::uint64_t expected = magnetic
          ? (m_lane == 0U ? (nx + 1U) * ny * nz : (m_lane == 1U ? nx * (ny + 1U) * nz : nx * ny * (nz + 1U)))
          : (m_lane < 4U ? core::checkedMemoryBytesMultiply(nx * ny * nz, m_radiation_groups, "radiation values")
                         : (m_shape.has_species_remainder
                                ? nx * ny * nz * core::RadiationMomentSoa::k_species_remainder_count
                                : 0U));
      if (count != expected) {
        throw std::runtime_error("AMR patch migration wire value count mismatch");
      }
      m_values = count;
      m_value_index = 0U;
      expect(magnetic ? Section::kMagneticValues : Section::kRadiationValues, 0U);
      if (count == 0U) nextValueLane();
      return;
    }
    case Section::kRadiationFlag: {
      const std::uint8_t flag = in.u8("amr_patch_radiation_flag");
      if (flag > 1U) throw std::runtime_error("AMR patch migration wire radiation flag is invalid");
      if ((flag == 1U) != m_shape.has_radiation) {
        throw std::runtime_error("AMR patch migration wire radiation flag disagrees with its agreed shape");
      }
      if (flag == 1U) {
        expect(Section::kRadiationShaLength, sizeof(std::uint64_t));
      } else {
        m_section = Section::kDone;
      }
      return;
    }
    case Section::kRadiationHeader: {
      m_radiation_groups = in.u32("radiation_group_count");
      const double scale_factor = in.f64("radiation_scale_factor");
      core::RadiationPatchRecord r;
      r.patch_id = in.u64("radiation_patch_id");
      r.geometry_generation = in.u64("radiation_geometry_generation");
      r.level = in.i32("radiation_level");
      r.nx = in.u32("radiation_nx");
      r.ny = in.u32("radiation_ny");
      r.nz = in.u32("radiation_nz");
      r.origin_x_comoving = in.f64("radiation_origin_x");
      r.origin_y_comoving = in.f64("radiation_origin_y");
      r.origin_z_comoving = in.f64("radiation_origin_z");
      r.cell_width_x_comoving = in.f64("radiation_width_x");
      r.cell_width_y_comoving = in.f64("radiation_width_y");
      r.cell_width_z_comoving = in.f64("radiation_width_z");
      if (m_radiation_groups == 0U || m_radiation_groups > 4096U) {
        throw std::runtime_error("AMR patch migration wire radiation group count or epoch is invalid");
      }
      m_builder->beginRadiation(m_slot, r, m_sha, m_radiation_groups, scale_factor);
      m_lane = 0U;
      expect(Section::kRadiationCount, sizeof(std::uint64_t));
      return;
    }
    case Section::kMagneticValues:
    case Section::kRadiationValues:
    case Section::kDone:
      break;
  }
  throw std::logic_error("patch migration decoder: unreachable section");
}

void AmrPatchStreamDecoder::finish() {
  if (m_builder == nullptr || m_section != Section::kDone || m_consumed != m_total) {
    throw std::runtime_error("patch migration decoder: record is truncated");
  }
  m_builder->finishPatch(m_slot);
  m_builder = nullptr;
}

}  // namespace cosmosim::workflows::internal::migration_wire
