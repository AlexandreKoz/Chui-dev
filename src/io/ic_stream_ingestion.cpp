#include "cosmosim/io/ic_reader.hpp"
#include "io/internal/ic_file_set_common.hpp"
#include "io/internal/ic_memory_admission.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/periodic_domain.hpp"
#include "cosmosim/core/simulation_mode.hpp"
#include "io/internal/ic_byte_codec.hpp"
#include "io/internal/ic_canonical_bundle.hpp"
#include "io/internal/ic_conversion_catalog.hpp"
#include "io/internal/ic_hdf5_handle.hpp"
#include "io/internal/ic_reader_session.hpp"
#include "io/internal/ic_record_codec.hpp"
#include "io/internal/ic_stream_ingestion.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

#if COSMOSIM_ENABLE_HDF5
#include <hdf5.h>
#endif
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace cosmosim::io::file_set_internal {

#if COSMOSIM_ENABLE_HDF5
using internal::IcReaderSession;

[[nodiscard]] const IcFieldManifest* findField(
    const IcManifest& manifest,
    std::size_t file_index,
    std::string_view path) {
  const auto it = std::find_if(
      manifest.fields.begin(),
      manifest.fields.end(),
      [&](const IcFieldManifest& field) {
        return field.source_file_index == file_index &&
            field.dataset_path == path;
      });
  return it == manifest.fields.end() ? nullptr : &*it;
}

[[nodiscard]] const IcFieldManifest& requireField(
    const IcManifest& manifest,
    std::size_t file_index,
    std::string_view path) {
  const auto* field = findField(manifest, file_index, path);
  if (field == nullptr) {
    throw std::runtime_error(
        "manifest lacks inspected field " + std::string(path) +
        " for file " + std::to_string(file_index));
  }
  return *field;
}

[[nodiscard]] const IcMissingFieldContract& requireMissingFieldContract(
    const IcManifest& manifest,
    std::size_t file_index,
    std::string_view path) {
  const auto it = std::find_if(
      manifest.missing_field_contracts.begin(),
      manifest.missing_field_contracts.end(),
      [&](const IcMissingFieldContract& contract) {
        return contract.source_file_index == file_index &&
            contract.field_path == path;
      });
  if (it == manifest.missing_field_contracts.end()) {
    throw std::runtime_error(
        "manifest lacks explicit missing-field contract " +
        std::string(path) + " for file " + std::to_string(file_index));
  }
  return *it;
}
[[nodiscard]] double resolveMissingScalarValue(
    const IcMissingFieldContract& contract,
    double dialect_default) {
  if (contract.policy == IcMissingFieldPolicy::kUseConfigValue) {
    return contract.configured_value_code;
  }
  if (contract.policy == IcMissingFieldPolicy::kDialectDefinedDefault) {
    return dialect_default;
  }
  throw std::runtime_error(
      "unsupported resolved missing-field policy for " + contract.field_path);
}

void checkedCounterAdd(
    std::uint64_t& destination,
    std::uint64_t value,
    std::string_view counter_name) {
  if (destination > std::numeric_limits<std::uint64_t>::max() - value) {
    throw std::overflow_error(
        "IC " + std::string(counter_name) + " counter overflow");
  }
  destination += value;
}


void convertValues(
    std::vector<double>& values,
    const IcFieldManifest& field,
    const IcManifest& manifest,
    const core::UnitSystem& target_units) {
  const double factor =
      icFieldConversionMultiplier(field, manifest, target_units);
  for (double& value : values) {
    value *= factor;
    if (!std::isfinite(value)) {
      throw std::runtime_error(
          "non-finite converted value in " + field.dataset_path);
    }
  }
}

[[nodiscard]] std::uint64_t precedingRecordCount(
    const IcManifest& manifest,
    std::size_t file_index,
    std::size_t type_index) {
  std::uint64_t count = 0;
  for (std::size_t file = 0; file < manifest.num_part_this_file.size();
       ++file) {
    for (std::size_t type = 0; type < 6; ++type) {
      if (file == file_index && type == type_index) {
        return count;
      }
      if (count > std::numeric_limits<std::uint64_t>::max() -
                      manifest.num_part_this_file[file][type]) {
        throw std::overflow_error("generated IC ID offset overflow");
      }
      count += manifest.num_part_this_file[file][type];
    }
  }
  throw std::logic_error("invalid file/type offset");
}

[[nodiscard]] double convertedHeaderFieldCode(
    const IcManifest& manifest,
    const IcFieldManifest& field,
    double stored_value,
    const core::UnitSystem& target_units) {
  const double value = stored_value *
      icFieldConversionMultiplier(field, manifest, target_units);
  if (!std::isfinite(value)) {
    throw std::runtime_error(
        "non-finite converted Header value for " + field.dataset_path);
  }
  return value;
}

void validateRecordScientificState(
    ParticleRecord& record,
    IcSpeciesPolicy policy,
    double box_size,
    bool periodic_geometry) {
  if (periodic_geometry) {
    record.x = core::canonicalPeriodicPosition(record.x, box_size);
    record.y = core::canonicalPeriodicPosition(record.y, box_size);
    record.z = core::canonicalPeriodicPosition(record.z, box_size);
  } else if (!std::isfinite(record.x) || !std::isfinite(record.y) ||
             !std::isfinite(record.z)) {
    throw std::runtime_error("IC position components must be finite");
  }
  if (!std::isfinite(record.vx) || !std::isfinite(record.vy) ||
      !std::isfinite(record.vz)) {
    throw std::runtime_error("IC velocity components must be finite");
  }
  if (record.id == 0U) {
    throw std::runtime_error("IC particle ID must be nonzero after external identity normalization");
  }
  if (!std::isfinite(record.mass)) {
    throw std::runtime_error("IC particle mass must be finite");
  }
  if (!(record.mass > 0.0)) {
    throw std::runtime_error("IC particle mass must be positive");
  }
  if (policy == IcSpeciesPolicy::kGas) {
    if (!std::isfinite(record.gas_density) || record.gas_density < 0.0 ||
        !std::isfinite(record.gas_internal_energy) ||
        record.gas_internal_energy < 0.0 ||
        !std::isfinite(record.gas_metallicity) ||
        record.gas_metallicity < 0.0 || record.gas_metallicity > 1.0) {
      throw std::runtime_error(
          "gas density, internal energy, and metallicity must be finite and physical");
    }
  } else if (policy == IcSpeciesPolicy::kStar) {
    if (!std::isfinite(record.star_formation)) {
      throw std::runtime_error("stellar formation time must be finite");
    }
    if (record.star_formation < 0.0) {
      throw std::runtime_error(
          "negative stellar formation time identifies an AREPO wind particle; "
          "gadget_arepo_bridge_v1 does not silently reinterpret wind particles as ordinary stars");
    }
    if (!std::isfinite(record.star_birth_mass) || !(record.star_birth_mass > 0.0) ||
        !std::isfinite(record.star_metallicity) || record.star_metallicity < 0.0) {
      throw std::runtime_error("stellar IC sidecar values are invalid");
    }
  } else if (policy == IcSpeciesPolicy::kBlackHole) {
    if (!std::isfinite(record.bh_mass) || !(record.bh_mass > 0.0) ||
        !std::isfinite(record.bh_mdot) || record.bh_mdot < 0.0) {
      throw std::runtime_error("black-hole sidecar values must be physical");
    }
  } else if (policy == IcSpeciesPolicy::kNeutrino) {
    if (!std::isfinite(record.neutrino_density_contrast) || !(record.neutrino_density_contrast > -1.0)) {
      throw std::runtime_error("neutrino density contrast must be finite and > -1");
    }
  } else if (policy == IcSpeciesPolicy::kTracer) {
    if (record.tracer_parent == 0U ||
        !std::isfinite(record.tracer_fraction) ||
        record.tracer_fraction < 0.0 || record.tracer_fraction > 1.0 ||
        !std::isfinite(record.tracer_last_host_mass) ||
        record.tracer_last_host_mass < 0.0 ||
        !std::isfinite(record.tracer_exchanged_mass)) {
      throw std::runtime_error("tracer IC sidecar values are invalid");
    }
  }
}

[[nodiscard]] std::vector<ParticleRecord> readRecordChunk(
    IcReaderSession& session,
    const Inspection& inspection,
    std::size_t file_index,
    std::size_t type_index,
    std::size_t start,
    std::size_t count,
    const core::SimulationConfig& config,
    const IcImportOptions& options,
    IcImportCounters& counters) {
  static_cast<void>(options);
  const IcManifest& manifest = inspection.manifest;
  const std::string prefix =
      "/PartType" + std::to_string(type_index) + "/";
  const core::UnitSystem target = core::makeUnitSystem(
      config.units.length_unit, config.units.mass_unit,
      config.units.velocity_unit);
  const core::ModePolicy mode_policy = core::buildModePolicy(config.mode);
  const bool periodic_geometry =
      mode_policy.gravity_boundary == core::GravityBoundaryModel::kPeriodicPoisson;
  double box_size = 1.0;
  if (periodic_geometry) {
    box_size = convertedHeaderFieldCode(
        manifest, requireField(manifest, file_index, "/Header/BoxSize"),
        manifest.box_size, target);
  } else if (const auto* box_field =
                 findField(manifest, file_index, "/Header/BoxSize")) {
    box_size = convertedHeaderFieldCode(
        manifest, *box_field, manifest.box_size, target);
  }

  std::vector<double> pos;
  std::vector<double> vel;
  std::vector<double> mass;
  std::vector<double> gas_u;
  std::vector<double> gas_rho;
  std::vector<double> gas_metal;
  std::vector<double> star_time;
  std::vector<double> star_birth;
  std::vector<double> star_metal;
  std::vector<double> bh_mass;
  std::vector<double> bh_mdot;
  std::vector<double> tracer_fraction;
  std::vector<double> tracer_last;
  std::vector<double> tracer_exchange;
  std::vector<double> neutrino_contrast;
  std::vector<std::uint64_t> ids;
  std::vector<std::uint64_t> tracer_parent;
  std::vector<std::uint64_t> tracer_injection;
  std::vector<std::uint64_t> tracer_host64;

  const IcFieldManifest& position_field =
      requireField(manifest, file_index, prefix + "Coordinates");
  readChunkDouble(
      session, position_field, start, count, 3U, pos, counters);
  convertValues(pos, position_field, manifest, target);

  if (const auto* field =
          findField(manifest, file_index, prefix + "Velocities")) {
    readChunkDouble(session, *field, start, count, 3U, vel, counters);
    convertValues(vel, *field, manifest, target);
  } else {
    vel.assign(count * 3U, 0.0);
  }

  if (const auto* field =
          findField(manifest, file_index, prefix + "ParticleIDs")) {
    readChunkU64(session, *field, start, count, ids, counters);
  } else {
    ids.resize(count);
    const std::uint64_t base =
        precedingRecordCount(manifest, file_index, type_index) + start + 1U;
    for (std::size_t i = 0; i < count; ++i) {
      ids[i] = base + i;
    }
  }
  if (inspection.external_id_mapping ==
      IcExternalIdMapping::kZeroPresentPlusOneV1) {
    for (std::size_t i = 0U; i < ids.size(); ++i) {
      if (ids[i] == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error(
            "external ParticleID normalization overflow: file=" +
            manifest.source_files.at(file_index).string() +
            " PartType=" + std::to_string(type_index) +
            " row=" + std::to_string(start + i) +
            " value=UINT64_MAX");
      }
      ids[i] += 1U;
    }
  }


  if (const auto* field =
          findField(manifest, file_index, prefix + "Masses")) {
    readChunkDouble(session, *field, start, count, 1U, mass, counters);
    convertValues(mass, *field, manifest, target);
  } else {
    mass.assign(count, manifest.mass_table[type_index]);
    convertValues(
        mass, requireField(manifest, file_index, "/Header/MassTable"),
        manifest, target);
  }

  const IcSpeciesPolicy policy = manifest.species_policy[type_index];
  if (policy == IcSpeciesPolicy::kGas) {
    if (const auto* field =
            findField(manifest, file_index, prefix + "InternalEnergy")) {
      readChunkDouble(
          session, *field, start, count, 1U, gas_u, counters);
      convertValues(gas_u, *field, manifest, target);
    } else {
      const auto& contract = requireMissingFieldContract(
          manifest, file_index, prefix + "InternalEnergy");
      gas_u.assign(count, resolveMissingScalarValue(contract, 0.0));
    }
    if (const auto* field =
            findField(manifest, file_index, prefix + "Density")) {
      readChunkDouble(
          session, *field, start, count, 1U, gas_rho, counters);
      convertValues(gas_rho, *field, manifest, target);
    } else {
      const auto& contract = requireMissingFieldContract(
          manifest, file_index, prefix + "Density");
      gas_rho.assign(count, resolveMissingScalarValue(contract, 0.0));
    }
    if (const auto* field =
            findField(manifest, file_index, prefix + "Metallicity")) {
      readChunkDouble(
          session, *field, start, count, 1U, gas_metal, counters);
    } else {
      const auto& contract = requireMissingFieldContract(
          manifest, file_index, prefix + "Metallicity");
      gas_metal.assign(count, resolveMissingScalarValue(contract, 0.0));
    }
  }

  if (policy == IcSpeciesPolicy::kStar) {
    if (const auto* field = findField(
            manifest, file_index, prefix + "StellarFormationTime")) {
      readChunkDouble(
          session, *field, start, count, 1U, star_time, counters);
    } else {
      const auto& contract = requireMissingFieldContract(
          manifest, file_index, prefix + "StellarFormationTime");
      star_time.assign(
          count, resolveMissingScalarValue(contract, manifest.scale_factor));
    }
    if (const auto* field =
            findField(manifest, file_index, prefix + "InitialMass")) {
      readChunkDouble(
          session, *field, start, count, 1U, star_birth, counters);
      convertValues(star_birth, *field, manifest, target);
    } else {
      const auto& contract = requireMissingFieldContract(
          manifest, file_index, prefix + "InitialMass");
      if (contract.policy == IcMissingFieldPolicy::kDialectDefinedDefault) {
        star_birth = mass;
      } else {
        star_birth.assign(
            count, resolveMissingScalarValue(contract, 0.0));
      }
    }
    if (const auto* field =
            findField(manifest, file_index, prefix + "Metallicity")) {
      readChunkDouble(
          session, *field, start, count, 1U, star_metal, counters);
    } else {
      const auto& contract = requireMissingFieldContract(
          manifest, file_index, prefix + "Metallicity");
      star_metal.assign(count, resolveMissingScalarValue(contract, 0.0));
    }
  }

  if (policy == IcSpeciesPolicy::kBlackHole) {
    const IcFieldManifest& field =
        requireField(manifest, file_index, prefix + "BH_Mass");
    readChunkDouble(
        session, field, start, count, 1U, bh_mass, counters);
    convertValues(bh_mass, field, manifest, target);
    if (const auto* mdot =
            findField(manifest, file_index, prefix + "BH_Mdot")) {
      readChunkDouble(
          session, *mdot, start, count, 1U, bh_mdot, counters);
      convertValues(bh_mdot, *mdot, manifest, target);
    } else {
      const auto& contract = requireMissingFieldContract(
          manifest, file_index, prefix + "BH_Mdot");
      bh_mdot.assign(count, resolveMissingScalarValue(contract, 0.0));
    }
  }

  if (policy == IcSpeciesPolicy::kTracer) {
    readChunkU64(
        session,
        requireField(manifest, file_index, prefix + "ParentParticleIDs"),
        start, count, tracer_parent, counters);
    if (inspection.external_id_mapping ==
        IcExternalIdMapping::kZeroPresentPlusOneV1) {
      for (std::size_t i = 0; i < tracer_parent.size(); ++i) {
        if (tracer_parent[i] == std::numeric_limits<std::uint64_t>::max()) {
          throw std::runtime_error(
              "external ParentParticleIDs normalization would overflow uint64: file=" +
              manifest.source_files.at(file_index).string() +
              " PartType=" + std::to_string(type_index) +
              " row=" + std::to_string(start + i));
        }
        tracer_parent[i] += 1U;
      }
    }
    readChunkU64(
        session,
        requireField(manifest, file_index, prefix + "InjectionStep"),
        start, count, tracer_injection, counters);
    tracer_host64.assign(count, kInvalidIndex);
    const auto& fraction_field =
        requireField(manifest, file_index, prefix + "MassFractionOfHost");
    readChunkDouble(
        session, fraction_field, start, count, 1U, tracer_fraction,
        counters);
    const auto& last_field =
        requireField(manifest, file_index, prefix + "LastHostMass");
    readChunkDouble(
        session, last_field, start, count, 1U, tracer_last, counters);
    convertValues(tracer_last, last_field, manifest, target);
    const auto& exchange_field = requireField(
        manifest, file_index, prefix + "CumulativeExchangedMass");
    readChunkDouble(
        session, exchange_field, start, count, 1U, tracer_exchange,
        counters);
    convertValues(tracer_exchange, exchange_field, manifest, target);
  }

  if (policy == IcSpeciesPolicy::kNeutrino) {
    neutrino_contrast.assign(count, 0.0);
    if (config.extended.neutrinos.method == core::NeutrinoMethodConfig::kDeltaF) {
      const auto* field = findField(manifest, file_index, prefix + "CHUI_NeutrinoDensityContrast");
      if (field == nullptr) {
        throw std::runtime_error("neutrinos.method=delta_f needs " + prefix + "CHUI_NeutrinoDensityContrast");
      }
      neutrino_contrast.clear();
      readChunkDouble(session, *field, start, count, 1U, neutrino_contrast, counters);
    }
  }

  std::vector<ParticleRecord> records(count);
  for (std::size_t i = 0; i < count; ++i) {
    ParticleRecord& record = records[i];
    record.id = ids[i];
    record.species = speciesTag(policy);
    record.x = pos[i * 3U];
    record.y = pos[i * 3U + 1U];
    record.z = pos[i * 3U + 2U];
    record.vx = vel[i * 3U];
    record.vy = vel[i * 3U + 1U];
    record.vz = vel[i * 3U + 2U];
    record.mass = mass[i];
    if (policy == IcSpeciesPolicy::kGas) {
      record.gas_density = gas_rho[i];
      record.gas_internal_energy = gas_u[i];
      record.gas_metallicity = gas_metal[i];
    } else if (policy == IcSpeciesPolicy::kStar) {
      record.star_formation = star_time[i];
      record.star_birth_mass = star_birth[i];
      record.star_metallicity = star_metal[i];
    } else if (policy == IcSpeciesPolicy::kBlackHole) {
      record.bh_mass = bh_mass[i];
      record.bh_mdot = bh_mdot[i];
    } else if (policy == IcSpeciesPolicy::kTracer) {
      record.tracer_parent = tracer_parent[i];
      record.tracer_injection = tracer_injection[i];
      if (tracer_host64[i] > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error(
            "tracer host cell index exceeds uint32 range");
      }
      record.tracer_host = static_cast<std::uint32_t>(tracer_host64[i]);
      record.tracer_fraction = tracer_fraction[i];
      record.tracer_last_host_mass = tracer_last[i];
      record.tracer_exchanged_mass = tracer_exchange[i];
    } else if (policy == IcSpeciesPolicy::kNeutrino) {
      record.neutrino_density_contrast = neutrino_contrast[i];
    }
    const std::array<double, 3> source_position{record.x, record.y, record.z};
    validateRecordScientificState(record, policy, box_size, periodic_geometry);
    if (periodic_geometry) {
      const std::array<double, 3> canonical_position{record.x, record.y, record.z};
      for (std::size_t axis = 0U; axis < source_position.size(); ++axis) {
        if (source_position[axis] != canonical_position[axis]) {
          checkedCounterAdd(
              counters.periodic_coordinate_components_wrapped, 1U,
              "periodic_coordinate_components_wrapped");
        }
      }
    }
  }

  std::uint64_t staging_bytes = vectorCapacityBytes(records);
  const auto account_vector = [&](const auto& values) {
    checkedCounterAdd(
        staging_bytes, vectorCapacityBytes(values), "peak_staging_bytes");
  };
  account_vector(pos);
  account_vector(vel);
  account_vector(mass);
  account_vector(gas_u);
  account_vector(gas_rho);
  account_vector(gas_metal);
  account_vector(star_time);
  account_vector(star_birth);
  account_vector(star_metal);
  account_vector(bh_mass);
  account_vector(bh_mdot);
  account_vector(tracer_fraction);
  account_vector(tracer_last);
  account_vector(tracer_exchange);
  account_vector(ids);
  account_vector(tracer_parent);
  account_vector(tracer_injection);
  account_vector(tracer_host64);
  counters.peak_staging_bytes =
      std::max(counters.peak_staging_bytes, staging_bytes);
  checkedCounterAdd(counters.records_read, count, "records_read");
  checkedCounterAdd(counters.records_converted, count, "records_converted");
  counters.bytes_read = counters.logical_metadata_bytes_read +
      counters.hash_bytes_read + counters.logical_payload_bytes_read;
  return records;
}

namespace {

struct AppendSpeciesCounts {
  std::size_t gas = 0U;
  std::size_t stars = 0U;
  std::size_t black_holes = 0U;
  std::size_t tracers = 0U;
};

struct AppendRowCursors {
  std::size_t gas = 0U;
  std::size_t stars = 0U;
  std::size_t black_holes = 0U;
  std::size_t tracers = 0U;
};

[[nodiscard]] core::ParticleSpecies recordSpecies(
    const ParticleRecord& record) {
  return static_cast<core::ParticleSpecies>(record.species);
}

[[nodiscard]] AppendSpeciesCounts countAppendSpecies(
    const std::vector<ParticleRecord>& records) {
  AppendSpeciesCounts counts;
  for (const ParticleRecord& record : records) {
    switch (recordSpecies(record)) {
      case core::ParticleSpecies::kGas:
        ++counts.gas;
        break;
      case core::ParticleSpecies::kStar:
        ++counts.stars;
        break;
      case core::ParticleSpecies::kBlackHole:
        ++counts.black_holes;
        break;
      case core::ParticleSpecies::kTracer:
        ++counts.tracers;
        break;
      default:
        break;
    }
  }
  return counts;
}

void requireAppendCursor(
    std::size_t cursor,
    std::size_t end,
    std::string_view species_name) {
  if (cursor >= end) {
    throw std::logic_error(
        "IC append row cursor exceeded reserved " +
        std::string(species_name) + " rows");
  }
}

[[nodiscard]] double conservedGasMetalMassCode(
    const ParticleRecord& record) {
  const double metal_mass_code = record.gas_metallicity * record.mass;
  const double tolerance =
      32.0 * std::numeric_limits<double>::epsilon() *
      std::max(1.0, record.mass);
  if (!std::isfinite(metal_mass_code) || metal_mass_code < 0.0 ||
      metal_mass_code > record.mass + tolerance) {
    throw std::runtime_error(
        "gas metallicity conversion produced a non-physical conserved "
        "metal mass");
  }
  return std::min(metal_mass_code, record.mass);
}

void appendParticleRecord(
    core::SimulationState& state,
    std::size_t particle_index,
    const ParticleRecord& record,
    std::uint32_t owner_rank) {
  state.particles.position_x_comoving[particle_index] = record.x;
  state.particles.position_y_comoving[particle_index] = record.y;
  state.particles.position_z_comoving[particle_index] = record.z;
  state.particles.velocity_x_peculiar[particle_index] = record.vx;
  state.particles.velocity_y_peculiar[particle_index] = record.vy;
  state.particles.velocity_z_peculiar[particle_index] = record.vz;
  state.particles.mass_code[particle_index] = record.mass;
  state.notifyParticleMassMutation();
  state.particles.time_bin[particle_index] = 0U;
  state.particle_sidecar.particle_id[particle_index] = record.id;
  state.particle_sidecar.species_tag[particle_index] = record.species;
  state.particle_sidecar.owning_rank[particle_index] = owner_rank;
  state.particle_sidecar.sfc_key[particle_index] = 0U;
  state.particle_sidecar.particle_flags[particle_index] = 0U;
  state.particle_sidecar.last_drift_time_code[particle_index] = 0.0;
  state.particle_sidecar.last_drift_scale_factor[particle_index] = 1.0;
}

void appendGasRecord(
    core::SimulationState& state,
    std::size_t gas_row,
    const ParticleRecord& record) {
  state.cells.center_x_comoving[gas_row] = record.x;
  state.cells.center_y_comoving[gas_row] = record.y;
  state.cells.center_z_comoving[gas_row] = record.z;
  state.cells.mass_code[gas_row] = record.mass;
  state.cells.time_bin[gas_row] = 0U;
  state.cells.patch_index[gas_row] = 0U;

  state.gas_cells.gas_cell_id[gas_row] = record.id;
  state.gas_cells.parent_particle_id[gas_row] = record.id;
  state.gas_cells.velocity_x_peculiar[gas_row] = record.vx;
  state.gas_cells.velocity_y_peculiar[gas_row] = record.vy;
  state.gas_cells.velocity_z_peculiar[gas_row] = record.vz;
  state.gas_cells.density_code[gas_row] = record.gas_density;
  state.gas_cells.internal_energy_code[gas_row] = record.gas_internal_energy;
  state.gas_cells.metal_mass_code[gas_row] =
      conservedGasMetalMassCode(record);
  state.gas_cells.pressure_code[gas_row] = 0.0;
  state.gas_cells.temperature_code[gas_row] = 0.0;
  state.gas_cells.sound_speed_code[gas_row] = 0.0;
}

void appendStarRecord(
    core::SimulationState& state,
    std::size_t star_row,
    std::size_t particle_index,
    const ParticleRecord& record) {
  state.star_particles.particle_index[star_row] =
      static_cast<std::uint32_t>(particle_index);
  state.star_particles.formation_scale_factor[star_row] =
      record.star_formation;
  state.star_particles.birth_mass_code[star_row] = record.star_birth_mass;
  state.star_particles.metallicity_mass_fraction[star_row] =
      record.star_metallicity;
  state.star_particles.stellar_age_years_last[star_row] = 0.0;
  state.star_particles.stellar_returned_mass_cumulative_code[star_row] = 0.0;
  state.star_particles.stellar_returned_metals_cumulative_code[star_row] = 0.0;
  state.star_particles.stellar_newly_synthesized_metals_cumulative_code[
      star_row] = 0.0;
  state.star_particles.stellar_feedback_energy_cumulative_erg[star_row] = 0.0;
  state.star_particles.enrichment_carry_mass_code[star_row] = 0.0;
  state.star_particles.enrichment_carry_metals_code[star_row] = 0.0;
  state.star_particles.enrichment_carry_feedback_energy_erg[star_row] = 0.0;
  state.star_particles.enrichment_carry_momentum_code[star_row] = 0.0;
  state.star_particles.stellar_deposited_mass_cumulative_code[star_row] = 0.0;
  state.star_particles.stellar_deposited_metals_cumulative_code[star_row] = 0.0;
  state.star_particles.stellar_deposited_feedback_energy_cumulative_erg[
      star_row] = 0.0;
  for (std::size_t channel = 0; channel < 3U; ++channel) {
    state.star_particles.stellar_returned_mass_channel_cumulative_code[
        channel][star_row] = 0.0;
    state.star_particles.stellar_returned_metals_channel_cumulative_code[
        channel][star_row] = 0.0;
    state.star_particles.stellar_feedback_energy_channel_cumulative_erg[
        channel][star_row] = 0.0;
  }
}

void appendBlackHoleRecord(
    core::SimulationState& state,
    std::size_t black_hole_row,
    std::size_t particle_index,
    const ParticleRecord& record) {
  state.black_holes.particle_index[black_hole_row] =
      static_cast<std::uint32_t>(particle_index);
  state.black_holes.host_cell_index[black_hole_row] = kInvalidIndex;
  state.black_holes.subgrid_mass_code[black_hole_row] = record.bh_mass;
  state.black_holes.accretion_rate_code[black_hole_row] = record.bh_mdot;
  state.black_holes.feedback_energy_code[black_hole_row] = 0.0;
  state.black_holes.eddington_ratio[black_hole_row] = 0.0;
  state.black_holes.cumulative_accreted_mass_code[black_hole_row] = 0.0;
  state.black_holes.cumulative_feedback_energy_code[black_hole_row] = 0.0;
  state.black_holes.duty_cycle_active_time_code[black_hole_row] = 0.0;
  state.black_holes.duty_cycle_total_time_code[black_hole_row] = 0.0;
}

void appendTracerRecord(
    core::SimulationState& state,
    std::size_t tracer_row,
    std::size_t particle_index,
    const ParticleRecord& record) {
  state.tracers.particle_index[tracer_row] =
      static_cast<std::uint32_t>(particle_index);
  state.tracers.parent_particle_id[tracer_row] = record.tracer_parent;
  state.tracers.injection_step[tracer_row] = record.tracer_injection;
  state.tracers.host_cell_index[tracer_row] = record.tracer_host;
  state.tracers.mass_fraction_of_host[tracer_row] = record.tracer_fraction;
  state.tracers.last_host_mass_code[tracer_row] =
      record.tracer_last_host_mass;
  state.tracers.cumulative_exchanged_mass_code[tracer_row] =
      record.tracer_exchanged_mass;
}

}  // namespace

// Upper bound per gas cell for the identity records, their two hash indexes and
// the temporary maps built beside them.
constexpr std::uint64_t k_ic_identity_bytes_per_cell = 320U;

void appendRecords(
    core::SimulationState& state,
    const std::vector<ParticleRecord>& records,
    std::uint32_t owner_rank,
    core::MemoryGovernor* governor,
    std::size_t expected_particles,
    std::size_t expected_gas) {
  const std::size_t old_particles = state.particles.size();
  const std::size_t old_gas = state.cells.size();
  const std::size_t old_stars = state.star_particles.size();
  const std::size_t old_black_holes = state.black_holes.size();
  const std::size_t old_tracers = state.tracers.size();
  const AppendSpeciesCounts counts = countAppendSpecies(records);

  if (governor != nullptr) {
    const bool contrast = !state.particle_sidecar.neutrino_density_contrast.empty() ||
        std::any_of(records.begin(), records.end(), [](const ParticleRecord& record) {
          return record.neutrino_density_contrast != 0.0;
        });
    admitIcStateCapacity(
        state, *governor,
        IcStateTargets{.particles = old_particles + records.size(),
                       .gas = old_gas + counts.gas,
                       .stars = old_stars + counts.stars,
                       .black_holes = old_black_holes + counts.black_holes,
                       .tracers = old_tracers + counts.tracers,
                       .neutrino_contrast = contrast},
        IcStateTargets{.particles = expected_particles, .gas = expected_gas});
  }

  state.resizeParticles(old_particles + records.size());
  state.resizeCells(old_gas + counts.gas);
  state.star_particles.resize(old_stars + counts.stars);
  state.black_holes.resize(old_black_holes + counts.black_holes);
  state.tracers.resize(old_tracers + counts.tracers);

  AppendRowCursors cursors{
      .gas = old_gas,
      .stars = old_stars,
      .black_holes = old_black_holes,
      .tracers = old_tracers};
  const AppendRowCursors ends{
      .gas = old_gas + counts.gas,
      .stars = old_stars + counts.stars,
      .black_holes = old_black_holes + counts.black_holes,
      .tracers = old_tracers + counts.tracers};

  for (std::size_t i = 0; i < records.size(); ++i) {
    const ParticleRecord& record = records[i];
    const std::size_t particle_index = old_particles + i;
    appendParticleRecord(state, particle_index, record, owner_rank);
    if (record.neutrino_density_contrast != 0.0) {
      auto& lane = state.particle_sidecar.neutrino_density_contrast;
      if (lane.size() != state.particles.size()) lane.resize(state.particles.size(), 0.0);
      lane[particle_index] = record.neutrino_density_contrast;
    }

    switch (recordSpecies(record)) {
      case core::ParticleSpecies::kGas:
        requireAppendCursor(cursors.gas, ends.gas, "gas");
        appendGasRecord(state, cursors.gas++, record);
        break;
      case core::ParticleSpecies::kStar:
        requireAppendCursor(cursors.stars, ends.stars, "star");
        appendStarRecord(state, cursors.stars++, particle_index, record);
        break;
      case core::ParticleSpecies::kBlackHole:
        requireAppendCursor(
            cursors.black_holes, ends.black_holes, "black-hole");
        appendBlackHoleRecord(
            state, cursors.black_holes++, particle_index, record);
        break;
      case core::ParticleSpecies::kTracer:
        requireAppendCursor(cursors.tracers, ends.tracers, "tracer");
        appendTracerRecord(state, cursors.tracers++, particle_index, record);
        break;
      default:
        break;
    }
  }

  if (cursors.gas != ends.gas || cursors.stars != ends.stars ||
      cursors.black_holes != ends.black_holes ||
      cursors.tracers != ends.tracers) {
    throw std::logic_error(
        "IC append row counts did not match reserved species sidecars");
  }
  if (state.particles.size() != old_particles + records.size() ||
      state.cells.size() != ends.gas ||
      state.star_particles.size() != ends.stars ||
      state.black_holes.size() != ends.black_holes ||
      state.tracers.size() != ends.tracers) {
    throw std::logic_error("IC append postcondition failed");
  }
}

void finalizeImportedState(
    core::SimulationState& state,
    const IcManifest& manifest,
    const core::SimulationConfig& config,
    core::MemoryGovernor* governor) {
  state.metadata.run_name = config.output.run_name;
  state.metadata.scale_factor = manifest.scale_factor;
  const bool delta_f = config.extended.neutrinos.method == core::NeutrinoMethodConfig::kDeltaF;
  // The species index, gas identity map, tracer host map and the validation
  // workspace are reserved together, then the retained part moves to the
  // baseline.
  core::MemoryReservation derived;
  std::uint64_t owned_before = 0U;
  if (governor != nullptr) {
    if (delta_f) {
      admitIcStateCapacity(state, *governor,
          IcStateTargets{.particles = state.particles.size(), .neutrino_contrast = true}, {});
    }
    owned_before = icStateOwnedBytes(state);
    const std::uint64_t particles = state.particles.size();
    const std::uint64_t gas = state.cells.size();
    derived = reserveIcMemory(governor,
        core::checkedMemoryBytesAdd(
            core::checkedMemoryBytesMultiply(particles, 2U * sizeof(std::uint32_t), "IC species index"),
            core::checkedMemoryBytesAdd(
                core::checkedMemoryBytesMultiply(gas, k_ic_identity_bytes_per_cell, "IC gas identity"),
                icIdWorkspaceBytes(state), "IC derived structures"),
            "IC derived structures"),
        "io.ic.derived_structures");
  }
  if (delta_f) {
    state.particle_sidecar.neutrino_density_contrast.resize(state.particles.size(), 0.0);
  }
  state.species.count_by_species = {};
  for (const std::uint32_t species_tag :
       state.particle_sidecar.species_tag) {
    if (species_tag >= state.species.count_by_species.size()) {
      throw std::runtime_error(
          "IC import produced an out-of-range species tag");
    }
    ++state.species.count_by_species[species_tag];
  }
  if (governor != nullptr) {
    for (std::size_t tag = 0U; tag < state.species.count_by_species.size(); ++tag) {
      state.particle_species_index.global_index_by_species[tag].reserve(
          static_cast<std::size_t>(state.species.count_by_species[tag]));
    }
    state.particle_species_index.local_index_by_global.reserve(state.particles.size());
  }
  state.rebuildSpeciesIndex();
  if (state.cells.size() > 0U) {
    state.refreshGasCellIdentityFromParticleOrder();
  }

  if (state.tracers.size() > 0U) {
    std::unordered_map<std::uint64_t, std::uint32_t> gas_row_by_parent;
    gas_row_by_parent.reserve(state.gas_cells.size());
    for (std::size_t row = 0U; row < state.gas_cells.size(); ++row) {
      const std::uint64_t parent_id =
          state.gas_cells.parent_particle_id[row];
      if (parent_id == 0U ||
          !gas_row_by_parent
               .emplace(parent_id, static_cast<std::uint32_t>(row))
               .second) {
        throw std::runtime_error(
            "IC gas parent identities must be nonzero and unique before "
            "tracer attachment");
      }
    }
    for (std::size_t row = 0U; row < state.tracers.size(); ++row) {
      const auto host = gas_row_by_parent.find(
          state.tracers.parent_particle_id[row]);
      if (host == gas_row_by_parent.end()) {
        throw std::runtime_error(
            "IC tracer parent must resolve to a gas cell on the same final "
            "owner rank");
      }
      state.tracers.host_cell_index[row] = host->second;
    }
  }

  if (!state.validateOwnershipInvariants()) {
    throw std::runtime_error(
        "IC import produced invalid species/sidecar/ownership invariants");
  }
  if (governor != nullptr && derived.valid()) {
    derived.reconcileBaselineOwnedAndRelease(core::checkedMemoryBytesAdd(
        governor->snapshot().baseline_owned_bytes, icStateOwnedBytes(state) - owned_before,
        "IC derived structures baseline"));
  }
}

[[nodiscard]] double convertedBoxSizeCode(
    const IcManifest& manifest,
    const core::SimulationConfig& config) {
  const core::UnitSystem target = core::makeUnitSystem(
      config.units.length_unit, config.units.mass_unit,
      config.units.velocity_unit);
  return convertedHeaderFieldCode(
      manifest, requireField(manifest, 0U, "/Header/BoxSize"),
      manifest.box_size, target);
}

void validateRuntimeCosmology(
    const IcManifest& manifest,
    const core::SimulationConfig& config) {
  const core::ModePolicy mode_policy = core::buildModePolicy(config.mode);
  if (!mode_policy.cosmological_comoving_frame) {
    return;
  }
  const double box_code = convertedBoxSizeCode(manifest, config);
  const core::UnitSystem target = core::makeUnitSystem(
      config.units.length_unit,
      config.units.mass_unit,
      config.units.velocity_unit);
  const core::UnitSystem mpc = core::makeUnitSystem("mpc", "msun", "km_s");
  const double box_mpc =
      box_code * target.length_si_per_code / mpc.length_si_per_code;

  const bool matches_runtime =
      nearlyEqual(manifest.scale_factor, config.numerics.a_begin) &&
      nearlyEqual(manifest.omega_matter, config.cosmology.omega_matter) &&
      nearlyEqual(manifest.omega_lambda, config.cosmology.omega_lambda) &&
      nearlyEqual(manifest.hubble_param, config.cosmology.hubble_param) &&
      nearlyEqual(box_mpc, config.cosmology.box_size_x_mpc_comoving) &&
      nearlyEqual(box_mpc, config.cosmology.box_size_y_mpc_comoving) &&
      nearlyEqual(box_mpc, config.cosmology.box_size_z_mpc_comoving);
  if (!matches_runtime) {
    throw std::runtime_error(
        "IC manifest cosmology/BoxSize/start epoch does not match frozen "
        "runtime configuration");
  }
}

void validateSerialCountsAndIds(
    const core::SimulationState& state,
    const IcManifest& manifest) {
  std::uint64_t expected = 0;
  for (const auto count : manifest.num_part_total) {
    if (expected > std::numeric_limits<std::uint64_t>::max() - count) {
      throw std::overflow_error("global particle count overflow");
    }
    expected += count;
  }
  if (state.particles.size() != expected) {
    throw std::runtime_error("IC import particle count mismatch");
  }

  if (!state.validatePersistentParticleIds()) {
    throw std::runtime_error(
        "IC import contains duplicate or zero persistent particle IDs");
  }
}


#endif  // COSMOSIM_ENABLE_HDF5

}  // namespace cosmosim::io::file_set_internal
