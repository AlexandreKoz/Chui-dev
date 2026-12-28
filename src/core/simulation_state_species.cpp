#include "cosmosim/core/amr_patch_migration_builder.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/retained_capacity_transaction.hpp"
#include "cosmosim/core/time_scheduler.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace cosmosim::core {
namespace {

[[nodiscard]] bool migrationPayloadHasExplicitSparseRow(
    const GasCellMigrationFields& fields,
    const GasCompositionSidecar& composition) {
  if (!composition.sparseStorageEnabled()) return false;
  if (fields.composition_payload.size() != composition.packedRowWidth()) {
    throw std::runtime_error(
        "gas-cell migration composition payload width cannot preserve sparse chemistry history");
  }
  return fields.composition_payload.back() != 0.0;
}

// x-fastest lattice position of a patch row, from its cell centre (core cannot
// use the amr helpers). A patch that declares no cell dimensions has only its
// row order to go by.
[[nodiscard]] std::uint64_t patchLatticePosition(
    const CellSoa& cells, const PatchSoa& patches, std::uint32_t patch_row, std::uint32_t row) {
  const std::array<std::uint64_t, 3> dims{
      patches.cell_dim_x[patch_row], patches.cell_dim_y[patch_row], patches.cell_dim_z[patch_row]};
  const std::array<double, 3> origin{patches.origin_x_comoving[patch_row], patches.origin_y_comoving[patch_row],
                                     patches.origin_z_comoving[patch_row]};
  const std::array<double, 3> extent{patches.extent_x_comoving[patch_row], patches.extent_y_comoving[patch_row],
                                     patches.extent_z_comoving[patch_row]};
  if (dims[0] == 0U || dims[1] == 0U || dims[2] == 0U) {
    return row - patches.first_cell[patch_row];
  }
  const std::array<double, 3> point{
      cells.center_x_comoving[row], cells.center_y_comoving[row], cells.center_z_comoving[row]};
  std::array<std::uint64_t, 3> ijk{};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const double t = (point[axis] - origin[axis]) / (extent[axis] / static_cast<double>(dims[axis]));
    if (!(t >= 0.0) || !(t < static_cast<double>(dims[axis]))) {
      return std::numeric_limits<std::uint64_t>::max();  // outside the patch
    }
    ijk[axis] = static_cast<std::uint64_t>(t);
  }
  return ijk[0] + dims[0] * (ijk[1] + dims[1] * ijk[2]);
}

void prepareAdmittedSparseCompositionCandidate(
    GasCompositionSidecar& composition,
    std::size_t active_rows,
    std::string_view owner) {
  if (!composition.sparseStorageEnabled()) return;
  RetainedCapacityTransaction capacity(
      [&composition] { return composition.ownedCapacityBytes(); });
  composition.planSparseRowCapacity(capacity, active_rows);
  // Migration/rebuild callers have already admitted the complete candidate
  // live set. This transaction enforces exact capacities without charging a
  // second overlapping reservation.
  capacity.execute(nullptr, MemoryClass::kCanonicalPersistent, owner);
}

[[nodiscard]] std::size_t findRequiredSidecarRow(
    std::span<const std::uint32_t> particle_indices,
    std::uint32_t particle_index,
    const char* sidecar_name) {
  for (std::size_t row = 0; row < particle_indices.size(); ++row) {
    if (particle_indices[row] == particle_index) {
      return row;
    }
  }
  throw std::runtime_error(std::string("missing required sidecar row for particle migration: ") + sidecar_name);
}

[[nodiscard]] std::optional<std::size_t> findModuleSidecarRowByParticleId(
    const ModuleSidecarBlock& block,
    std::uint64_t particle_id) {
  for (std::size_t row = 0; row < block.particle_id_by_row.size(); ++row) {
    if (block.particle_id_by_row[row] == particle_id) {
      return row;
    }
  }
  return std::nullopt;
}

void appendModuleRowPayload(ModuleSidecarBlock* block, std::uint64_t particle_id, std::span<const std::byte> payload) {
  if (!block->particle_indexed || block->row_stride_bytes == 0U) {
    throw std::invalid_argument("appendModuleRowPayload: destination module sidecar is not particle-indexed");
  }
  if (payload.size() != static_cast<std::size_t>(block->row_stride_bytes)) {
    throw std::invalid_argument("appendModuleRowPayload: payload row size does not match module sidecar stride");
  }
  block->particle_id_by_row.push_back(particle_id);
  block->payload.insert(block->payload.end(), payload.begin(), payload.end());
}

[[nodiscard]] ParticleIdValidationResult validateParticleIdsBoundedExactImpl(
    std::span<const std::uint64_t> particle_ids,
    OwnershipValidationWorkspace& scratch) {
  ParticleIdValidationResult result;
  for (const std::uint64_t id : particle_ids) {
    result.nonzero = result.nonzero && id != 0U;
  }
  if (particle_ids.size() < 2U) {
    return result;
  }

  const std::size_t bucket_capacity = static_cast<std::size_t>(
      OwnershipValidationWorkspace::k_id_validation_workspace_limit_bytes /
      sizeof(std::uint64_t));
  if (bucket_capacity < 2U) {
    throw std::logic_error("particle-ID validation workspace is too small");
  }
  scratch.id_bucket.clear();
  if (scratch.id_bucket.capacity() > bucket_capacity) {
    std::vector<std::uint64_t>{}.swap(scratch.id_bucket);
  }
  scratch.id_bucket.reserve(std::min(bucket_capacity, particle_ids.size()));

  struct Prefix {
    std::uint8_t bits = 0U;
    std::uint64_t value = 0U;
  };
  std::array<Prefix, 65U> pending{};
  std::size_t pending_size = 1U;
  pending[0] = Prefix{};

  const auto matches = [](std::uint64_t id, const Prefix& prefix) noexcept {
    if (prefix.bits == 0U) return true;
    if (prefix.bits == 64U) return id == prefix.value;
    const std::uint64_t mask = (1ULL << prefix.bits) - 1ULL;
    return (id & mask) == prefix.value;
  };

  while (pending_size != 0U) {
    const Prefix prefix = pending[--pending_size];
    std::size_t count = 0U;
    for (const std::uint64_t id : particle_ids) {
      if (matches(id, prefix)) {
        ++count;
        if (count > bucket_capacity) break;
      }
    }
    if (count > bucket_capacity) {
      if (prefix.bits == 64U) {
        result.unique = false;
        scratch.id_bucket.clear();
        return result;
      }
      if (pending_size + 2U > pending.size()) {
        throw std::logic_error("particle-ID validation prefix stack overflow");
      }
      const std::uint8_t child_bits = static_cast<std::uint8_t>(prefix.bits + 1U);
      pending[pending_size++] = Prefix{child_bits, prefix.value | (1ULL << prefix.bits)};
      pending[pending_size++] = Prefix{child_bits, prefix.value};
      continue;
    }

    scratch.id_bucket.clear();
    for (const std::uint64_t id : particle_ids) {
      if (matches(id, prefix)) scratch.id_bucket.push_back(id);
    }
    std::sort(scratch.id_bucket.begin(), scratch.id_bucket.end());
    if (std::adjacent_find(scratch.id_bucket.begin(), scratch.id_bucket.end()) !=
        scratch.id_bucket.end()) {
      result.unique = false;
      scratch.id_bucket.clear();
      return result;
    }
  }
  scratch.id_bucket.clear();
  return result;
}

[[nodiscard]] ParticleSpecies speciesFromTagOrThrow(std::uint32_t species_tag, const char* caller) {
  if (!isValidParticleSpeciesTag(species_tag)) {
    throw std::invalid_argument(std::string(caller) + ": invalid species tag");
  }
  return static_cast<ParticleSpecies>(species_tag);
}

[[nodiscard]] bool moduleRequiresSpeciesMask(
    const ModuleSidecarBlock& block,
    std::uint32_t species_tag,
    const char* caller) {
  return block.requiresSpecies(speciesFromTagOrThrow(species_tag, caller));
}

[[nodiscard]] bool moduleRequirementMatchesRecord(
    const ModuleSidecarRequirement& requirement,
    const ParticleMigrationRecord& record) {
  switch (requirement.kind) {
    case ModuleSidecarRequirementKind::kSparse:
      return false;
    case ModuleSidecarRequirementKind::kSpeciesMask: {
      if (!isValidParticleSpeciesTag(record.species_tag)) {
        return false;
      }
      const std::uint32_t bit = record.species_tag;
      return (requirement.species_mask & (1U << bit)) != 0U;
    }
    case ModuleSidecarRequirementKind::kGasDensityAtLeast:
      return record.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kGas) &&
          record.has_gas_cell_fields &&
          record.gas_cell_fields.density_code >= requirement.threshold_code;
    case ModuleSidecarRequirementKind::kBlackHoleAccretionAtLeast:
      return record.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kBlackHole) &&
          record.has_black_hole_fields &&
          record.black_hole_fields.accretion_rate_code >= requirement.threshold_code;
    case ModuleSidecarRequirementKind::kParticleFlagMask:
      return (record.particle_flags & requirement.particle_flags_mask) == requirement.particle_flags_mask;
  }
  return false;
}

[[nodiscard]] bool moduleRequiresRecord(
    const ModuleSidecarBlock& block,
    const ParticleMigrationRecord& record,
    const char* caller) {
  return moduleRequiresSpeciesMask(block, record.species_tag, caller) ||
      moduleRequirementMatchesRecord(block.requirement, record);
}

void requireValidGasCellMigrationFields(const GasCellMigrationFields& fields, const char* caller) {
  if (fields.gas_cell_id == 0U) {
    throw std::invalid_argument(std::string(caller) + ": gas_cell_id must be nonzero");
  }
  if (fields.has_parent_particle > 1U) {
    throw std::invalid_argument(std::string(caller) + ": has_parent_particle must be 0 or 1");
  }
  if (fields.has_parent_particle == 0U && fields.parent_particle_id != 0U) {
    throw std::invalid_argument(std::string(caller) + ": parent_particle_id must be 0 for parentless cells");
  }
  if (fields.has_parent_particle != 0U && fields.parent_particle_id == 0U) {
    throw std::invalid_argument(std::string(caller) + ": parented cells require a nonzero parent_particle_id");
  }
}

void requireValidAmrPatchMigrationFields(const AmrPatchMigrationFields& fields, const char* caller) {
  if (fields.patch_id == 0U) {
    throw std::invalid_argument(std::string(caller) + ": patch_id must be nonzero");
  }
  if (fields.cell_count == 0U) {
    throw std::invalid_argument(std::string(caller) + ": patch cell_count must be nonzero");
  }
  const bool has_geometry = fields.extent_x_comoving > 0.0 || fields.extent_y_comoving > 0.0 ||
      fields.extent_z_comoving > 0.0 || fields.cell_dim_x != 0U || fields.cell_dim_y != 0U ||
      fields.cell_dim_z != 0U;
  if (has_geometry) {
    if (!(fields.extent_x_comoving > 0.0 && fields.extent_y_comoving > 0.0 &&
          fields.extent_z_comoving > 0.0) ||
        fields.cell_dim_x == 0U || fields.cell_dim_y == 0U || fields.cell_dim_z == 0U) {
      throw std::invalid_argument(std::string(caller) + ": patch geometry fields must be complete");
    }
    const std::size_t dims_product = static_cast<std::size_t>(fields.cell_dim_x) *
        static_cast<std::size_t>(fields.cell_dim_y) * static_cast<std::size_t>(fields.cell_dim_z);
    if (dims_product != fields.cell_count) {
      throw std::invalid_argument(std::string(caller) + ": patch cell dimensions must match cell_count");
    }
  }
}

[[nodiscard]] GasCellMigrationFields gasCellFieldsFromLocalRow(
    const SimulationState& state,
    std::uint32_t row,
    std::uint64_t ghost_hydro_epoch,
    const char* caller) {
  if (row >= state.cells.size()) {
    throw std::out_of_range(std::string(caller) + ": local gas-cell row is out of range");
  }
  // Callers validate the dense identity map once at the operation boundary.
  // Repeating that O(N) validation for every row makes migration packing/rebuild O(N^2).
  const auto* identity = state.gas_cell_identity.findByLocalRow(row);
  if (identity == nullptr) {
    throw std::runtime_error(std::string(caller) + ": gas-cell identity map is missing local row");
  }

  GasCellMigrationFields fields;
  fields.gas_cell_id = identity->gas_cell_id;
  fields.has_parent_particle = identity->parent_particle_id.has_value() ? 1U : 0U;
  fields.parent_particle_id = identity->parent_particle_id.value_or(0U);
  fields.owning_patch_id = identity->owning_patch_id;
  fields.destination_local_cell_row = row;
  fields.gas_cell_identity_generation = state.gasCellIdentityGeneration();
  fields.ghost_hydro_epoch = ghost_hydro_epoch;
  fields.center_x_comoving = state.cells.center_x_comoving[row];
  fields.center_y_comoving = state.cells.center_y_comoving[row];
  fields.center_z_comoving = state.cells.center_z_comoving[row];
  fields.cell_mass_code = state.cells.mass_code[row];
  fields.cell_time_bin = state.cells.time_bin[row];
  fields.patch_index = state.cells.patch_index[row];
  fields.velocity_x_peculiar = state.gas_cells.velocity_x_peculiar[row];
  fields.velocity_y_peculiar = state.gas_cells.velocity_y_peculiar[row];
  fields.velocity_z_peculiar = state.gas_cells.velocity_z_peculiar[row];
  fields.density_code = state.gas_cells.density_code[row];
  fields.pressure_code = state.gas_cells.pressure_code[row];
  fields.internal_energy_code = state.gas_cells.internal_energy_code[row];
  fields.metal_mass_code = state.gas_cells.metal_mass_code[row];
  fields.temperature_code = state.gas_cells.temperature_code[row];
  fields.sound_speed_code = state.gas_cells.sound_speed_code[row];
  if (state.gas_composition.enabled()) {
    // CHUI Part 2: composition travels with the cell by stable identity.
    if (state.gas_composition.gas_cell_id[row] != fields.gas_cell_id) {
      throw std::runtime_error(std::string(caller) +
          ": composition sidecar row is not aligned with the gas-cell identity map");
    }
    fields.composition_payload = state.gas_composition.packRow(row);
  }
  requireValidGasCellMigrationFields(fields, caller);
  return fields;
}

void writeGasCellFieldsToRow(
    const GasCellMigrationFields& fields,
    std::uint32_t row,
    CellSoa& cells,
    GasCellSidecar& gas_cells,
    GasCompositionSidecar& composition) {
  requireValidGasCellMigrationFields(fields, "writeGasCellFieldsToRow");
  composition.unpackRow(row, fields.composition_payload, fields.gas_cell_id);
  cells.center_x_comoving[row] = fields.center_x_comoving;
  cells.center_y_comoving[row] = fields.center_y_comoving;
  cells.center_z_comoving[row] = fields.center_z_comoving;
  cells.mass_code[row] = fields.cell_mass_code;
  cells.time_bin[row] = fields.cell_time_bin;
  cells.patch_index[row] = fields.patch_index;
  gas_cells.gas_cell_id[row] = fields.gas_cell_id;
  gas_cells.parent_particle_id[row] = fields.has_parent_particle != 0U ? fields.parent_particle_id : 0U;
  gas_cells.velocity_x_peculiar[row] = fields.velocity_x_peculiar;
  gas_cells.velocity_y_peculiar[row] = fields.velocity_y_peculiar;
  gas_cells.velocity_z_peculiar[row] = fields.velocity_z_peculiar;
  gas_cells.density_code[row] = fields.density_code;
  gas_cells.pressure_code[row] = fields.pressure_code;
  gas_cells.internal_energy_code[row] = fields.internal_energy_code;
  gas_cells.metal_mass_code[row] = fields.metal_mass_code;
  gas_cells.temperature_code[row] = fields.temperature_code;
  gas_cells.sound_speed_code[row] = fields.sound_speed_code;
}

[[nodiscard]] AmrPatchMigrationFields patchFieldsFromLocalRow(
    const SimulationState& state,
    std::uint32_t patch_index,
    const char* caller) {
  if (patch_index >= state.patches.size()) {
    throw std::out_of_range(std::string(caller) + ": local patch index is out of range");
  }
  AmrPatchMigrationFields fields;
  fields.patch_id = state.patches.patch_id[patch_index];
  fields.parent_patch_id = state.patches.parent_patch_id[patch_index];
  fields.morton_key = state.patches.morton_key[patch_index];
  fields.level = state.patches.level[patch_index];
  fields.owning_rank = state.patches.owning_rank[patch_index];
  fields.cell_count = state.patches.cell_count[patch_index];
  fields.origin_x_comoving = state.patches.origin_x_comoving[patch_index];
  fields.origin_y_comoving = state.patches.origin_y_comoving[patch_index];
  fields.origin_z_comoving = state.patches.origin_z_comoving[patch_index];
  fields.extent_x_comoving = state.patches.extent_x_comoving[patch_index];
  fields.extent_y_comoving = state.patches.extent_y_comoving[patch_index];
  fields.extent_z_comoving = state.patches.extent_z_comoving[patch_index];
  fields.cell_dim_x = state.patches.cell_dim_x[patch_index];
  fields.cell_dim_y = state.patches.cell_dim_y[patch_index];
  fields.cell_dim_z = state.patches.cell_dim_z[patch_index];
  requireValidAmrPatchMigrationFields(fields, caller);
  return fields;
}

void writePatchFieldsToRow(
    const AmrPatchMigrationFields& fields,
    std::uint32_t first_cell,
    std::uint32_t cell_count,
    std::uint32_t patch_index,
    PatchSoa& patches) {
  requireValidAmrPatchMigrationFields(fields, "writePatchFieldsToRow");
  patches.patch_id[patch_index] = fields.patch_id;
  patches.level[patch_index] = fields.level;
  patches.first_cell[patch_index] = first_cell;
  patches.cell_count[patch_index] = cell_count;
  patches.parent_patch_id[patch_index] = fields.parent_patch_id;
  patches.morton_key[patch_index] = fields.morton_key;
  patches.origin_x_comoving[patch_index] = fields.origin_x_comoving;
  patches.origin_y_comoving[patch_index] = fields.origin_y_comoving;
  patches.origin_z_comoving[patch_index] = fields.origin_z_comoving;
  patches.extent_x_comoving[patch_index] = fields.extent_x_comoving;
  patches.extent_y_comoving[patch_index] = fields.extent_y_comoving;
  patches.extent_z_comoving[patch_index] = fields.extent_z_comoving;
  patches.cell_dim_x[patch_index] = fields.cell_dim_x;
  patches.cell_dim_y[patch_index] = fields.cell_dim_y;
  patches.cell_dim_z[patch_index] = fields.cell_dim_z;
  patches.owning_rank[patch_index] = fields.owning_rank;
}

[[nodiscard]] std::vector<GasCellIdentityRecord> gasIdentityRecordsFromSidecars(
    const CellSoa& cells,
    const GasCellSidecar& gas_cells,
    const PatchSoa& patches) {
  std::vector<GasCellIdentityRecord> records;
  records.reserve(gas_cells.size());
  for (std::uint32_t row = 0; row < gas_cells.size(); ++row) {
    const std::uint32_t patch_row = row < cells.patch_index.size() ? cells.patch_index[row] : 0U;
    std::uint64_t owning_patch_id = 0U;
    if (patch_row < patches.patch_id.size()) {
      owning_patch_id = patches.patch_id[patch_row];
    }
    const std::uint64_t mirrored_parent = gas_cells.parent_particle_id[row];
    records.push_back(GasCellIdentityRecord{
        .gas_cell_id = gas_cells.gas_cell_id[row],
        .parent_particle_id = mirrored_parent == 0U
            ? std::optional<std::uint64_t>{}
            : std::optional<std::uint64_t>{mirrored_parent},
        .owning_patch_id = owning_patch_id,
        .local_cell_row = row,
    });
  }
  return records;
}
}  // namespace

ParticleIdValidationResult validateParticleIdsExact(
    std::span<const std::uint64_t> particle_ids,
    OwnershipValidationWorkspace& scratch) {
  return validateParticleIdsBoundedExactImpl(particle_ids, scratch);
}

std::uint64_t SpeciesContainer::totalCount() const noexcept {
  std::uint64_t total = 0;
  for (const auto count : count_by_species) {
    total += count;
  }
  return total;
}

bool SpeciesContainer::isConsistentWith(const ParticleSidecar& sidecar) const noexcept {
  std::array<std::uint64_t, k_particle_species_count> measured{};
  for (const auto tag : sidecar.species_tag) {
    if (!isValidParticleSpeciesTag(tag)) {
      return false;
    }
    ++measured.at(tag);
  }
  return measured == count_by_species;
}

void ParticleSpeciesIndex::rebuild(const ParticleSidecar& sidecar) {
  representation = Representation::kMaterialized;
  identity_count = 0;
  for (auto& indices : global_index_by_species) {
    indices.clear();
  }

  local_index_by_global.resize(sidecar.size());
  for (std::size_t global_index = 0; global_index < sidecar.size(); ++global_index) {
    const auto tag = sidecar.species_tag[global_index];
    if (!isValidParticleSpeciesTag(tag)) {
      throw std::invalid_argument("ParticleSpeciesIndex.rebuild: invalid species tag");
    }
    auto& species_indices = global_index_by_species[tag];
    local_index_by_global[global_index] = checkedLocalParticleRow(
        species_indices.size(), "ParticleSpeciesIndex::rebuild species-local row");
    species_indices.push_back(checkedLocalParticleRow(
        global_index, "ParticleSpeciesIndex::rebuild global particle row"));
  }
}


void ParticleSpeciesIndex::setHomogeneousDmoIdentity(std::uint32_t particle_count) {
  for (auto& indices : global_index_by_species) {
    AlignedVector<std::uint32_t>{}.swap(indices);
  }
  AlignedVector<std::uint32_t>{}.swap(local_index_by_global);
  representation = Representation::kHomogeneousDmoIdentity;
  identity_count = particle_count;
}

std::size_t ParticleSpeciesIndex::count(ParticleSpecies species) const {
  if (representation == Representation::kHomogeneousDmoIdentity) {
    return species == ParticleSpecies::kDarkMatter ? identity_count : 0U;
  }
  return global_index_by_species[particleSpeciesIndex(species)].size();
}

std::span<const std::uint32_t> ParticleSpeciesIndex::globalIndices(ParticleSpecies species) const {
  if (representation == Representation::kHomogeneousDmoIdentity) {
    if (species == ParticleSpecies::kDarkMatter && identity_count != 0U) {
      throw std::logic_error("ParticleSpeciesIndex.globalIndices: homogeneous DMO identity is implicit; iterate [0,count) instead of materializing an identity vector");
    }
    return {};
  }
  return global_index_by_species[particleSpeciesIndex(species)];
}

std::uint32_t ParticleSpeciesIndex::localIndex(std::uint32_t global_index) const {
  if (representation == Representation::kHomogeneousDmoIdentity) {
    if (global_index >= identity_count) throw std::out_of_range("ParticleSpeciesIndex.localIndex: global index out of range");
    return global_index;
  }
  if (global_index >= local_index_by_global.size()) {
    throw std::out_of_range("ParticleSpeciesIndex.localIndex: global index out of range");
  }
  return local_index_by_global[global_index];
}

std::uint32_t ParticleSpeciesIndex::globalIndex(ParticleSpecies species, std::uint32_t local_index) const {
  if (representation == Representation::kHomogeneousDmoIdentity) {
    if (species != ParticleSpecies::kDarkMatter || local_index >= identity_count) {
      throw std::out_of_range("ParticleSpeciesIndex.globalIndex: local index out of range");
    }
    return local_index;
  }
  const auto& species_indices = global_index_by_species[particleSpeciesIndex(species)];
  if (local_index >= species_indices.size()) {
    throw std::out_of_range("ParticleSpeciesIndex.globalIndex: local index out of range");
  }
  return species_indices[local_index];
}


bool SimulationState::compactHomogeneousDmoMetadata(std::uint32_t local_rank) {
  const std::size_t count = particles.size();
  if (!particles.isConsistent() || !particle_sidecar.isConsistent() ||
      particle_sidecar.particle_id.size() != count ||
      (!particle_sidecar.sfc_key.empty() && particle_sidecar.sfc_key.size() != count) ||
      cells.size() != 0U || star_particles.size() != 0U || black_holes.size() != 0U || tracers.size() != 0U ||
      particle_sidecar.species_tag.size() != count || particle_sidecar.particle_flags.size() != count ||
      particle_sidecar.owning_rank.size() != count || particles.time_bin.size() != count ||
      particle_sidecar.last_drift_time_code.size() != count || particle_sidecar.last_drift_scale_factor.size() != count) {
    return false;
  }
  const std::uint32_t dm = static_cast<std::uint32_t>(ParticleSpecies::kDarkMatter);
  if (count == 0U) {
    m_uniform_species_tag = dm;
    m_uniform_particle_flags = 0U;
    m_uniform_owning_rank = local_rank;
    m_uniform_sfc_key = 0U;
    m_sfc_key_is_uniform = true;
    m_common_last_drift_time_code = 0.0;
    m_common_last_drift_scale_factor = 1.0;
  } else {
    m_uniform_particle_flags = particle_sidecar.particle_flags[0];
    m_common_last_drift_time_code = particle_sidecar.last_drift_time_code[0];
    m_common_last_drift_scale_factor = particle_sidecar.last_drift_scale_factor[0];
    m_uniform_sfc_key = particle_sidecar.sfc_key.empty() ? 0U : particle_sidecar.sfc_key[0];
    m_sfc_key_is_uniform = particle_sidecar.sfc_key.empty() ||
        std::all_of(particle_sidecar.sfc_key.begin(), particle_sidecar.sfc_key.end(), [&](std::uint64_t key) { return key == m_uniform_sfc_key; });
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (particle_sidecar.species_tag[i] != dm || particle_sidecar.owning_rank[i] != local_rank ||
        particle_sidecar.particle_flags[i] != m_uniform_particle_flags ||
        particle_sidecar.last_drift_time_code[i] != m_common_last_drift_time_code ||
        particle_sidecar.last_drift_scale_factor[i] != m_common_last_drift_scale_factor) {
      return false;
    }
  }
  m_particle_metadata_representation = ParticleMetadataRepresentation::kHomogeneousDmo;
  m_uniform_species_tag = dm;
  m_uniform_owning_rank = local_rank;
  // Bin mirrors are independent of uniform species/owner/drift metadata.
  // Keep the one-byte lane only when a heterogeneous scheduler requires it.
  if (std::all_of(particles.time_bin.begin(), particles.time_bin.end(), [](std::uint8_t bin) { return bin == 0U; })) {
    AlignedVector<std::uint8_t>{}.swap(particles.time_bin);
  }
  AlignedVector<std::uint32_t>{}.swap(particle_sidecar.species_tag);
  AlignedVector<std::uint32_t>{}.swap(particle_sidecar.particle_flags);
  AlignedVector<std::uint32_t>{}.swap(particle_sidecar.owning_rank);
  AlignedVector<double>{}.swap(particle_sidecar.last_drift_time_code);
  AlignedVector<double>{}.swap(particle_sidecar.last_drift_scale_factor);
  if (m_sfc_key_is_uniform) {
    AlignedVector<std::uint64_t>{}.swap(particle_sidecar.sfc_key);
  }
  particle_species_index.setHomogeneousDmoIdentity(checkedIntegralNarrow<std::uint32_t>(count, "compactHomogeneousDmoMetadata particle count"));
  species.count_by_species.fill(0U);
  species.count_by_species[particleSpeciesIndex(ParticleSpecies::kDarkMatter)] = count;
  return true;
}

std::uint32_t SimulationState::homogeneousDmoParticleFlags() const {
  if (!hasHomogeneousDmoMetadata()) throw std::logic_error("homogeneousDmoParticleFlags requires compact DMO metadata");
  return m_uniform_particle_flags;
}

double SimulationState::homogeneousDmoLastDriftTimeCode() const {
  if (!hasHomogeneousDmoMetadata()) throw std::logic_error("homogeneousDmoLastDriftTimeCode requires compact DMO metadata");
  return m_common_last_drift_time_code;
}

double SimulationState::homogeneousDmoLastDriftScaleFactor() const {
  if (!hasHomogeneousDmoMetadata()) throw std::logic_error("homogeneousDmoLastDriftScaleFactor requires compact DMO metadata");
  return m_common_last_drift_scale_factor;
}

bool SimulationState::homogeneousDmoSfcKeyIsUniform() const {
  if (!hasHomogeneousDmoMetadata()) throw std::logic_error("homogeneousDmoSfcKeyIsUniform requires compact DMO metadata");
  return m_sfc_key_is_uniform;
}

std::uint64_t SimulationState::homogeneousDmoUniformSfcKey() const {
  if (!hasHomogeneousDmoMetadata()) throw std::logic_error("homogeneousDmoUniformSfcKey requires compact DMO metadata");
  return m_uniform_sfc_key;
}

void SimulationState::commitCompactHomogeneousDmoCandidate(
    ParticleSoa&& candidate_particles,
    ParticleSidecar&& candidate_sidecar,
    std::uint32_t local_rank,
    std::uint32_t uniform_particle_flags,
    double common_last_drift_time_code,
    double common_last_drift_scale_factor,
    bool persistent_particle_ids_certified) {
  const std::size_t count = candidate_particles.size();
  if (!hasHomogeneousDmoMetadata() || cells.size() != 0U || star_particles.size() != 0U ||
      black_holes.size() != 0U || tracers.size() != 0U || !candidate_particles.isConsistent() ||
      !candidate_sidecar.isConsistent() || candidate_sidecar.particle_id.size() != count ||
      !candidate_particles.time_bin.empty() || !candidate_sidecar.species_tag.empty() ||
      !candidate_sidecar.particle_flags.empty() || !candidate_sidecar.owning_rank.empty() ||
      !candidate_sidecar.last_drift_time_code.empty() || !candidate_sidecar.last_drift_scale_factor.empty() ||
      !candidate_sidecar.gravity_softening_comoving.empty() || !candidate_sidecar.has_gravity_softening_override.empty() ||
      !candidate_sidecar.neutrino_density_contrast.empty() ||
      (!candidate_sidecar.sfc_key.empty() && candidate_sidecar.sfc_key.size() != count) ||
      !std::isfinite(common_last_drift_time_code) || !std::isfinite(common_last_drift_scale_factor) ||
      common_last_drift_scale_factor <= 0.0) {
    throw std::invalid_argument("compact DMO migration candidate violates canonical representation invariants");
  }
  std::uint64_t uniform_sfc_key = 0U;
  bool sfc_uniform = true;
  if (!candidate_sidecar.sfc_key.empty()) {
    uniform_sfc_key = candidate_sidecar.sfc_key.front();
    sfc_uniform = std::all_of(candidate_sidecar.sfc_key.begin(), candidate_sidecar.sfc_key.end(),
                              [&](std::uint64_t key) { return key == uniform_sfc_key; });
    if (sfc_uniform) AlignedVector<std::uint64_t>{}.swap(candidate_sidecar.sfc_key);
  } else if (count != 0U) {
    uniform_sfc_key = m_uniform_sfc_key;
  }

  using std::swap;
  swap(particles, candidate_particles);
  swap(particle_sidecar, candidate_sidecar);
  m_particle_metadata_representation = ParticleMetadataRepresentation::kHomogeneousDmo;
  m_uniform_species_tag = static_cast<std::uint32_t>(ParticleSpecies::kDarkMatter);
  m_uniform_particle_flags = uniform_particle_flags;
  m_uniform_owning_rank = local_rank;
  m_uniform_sfc_key = uniform_sfc_key;
  m_sfc_key_is_uniform = sfc_uniform;
  m_common_last_drift_time_code = common_last_drift_time_code;
  m_common_last_drift_scale_factor = common_last_drift_scale_factor;
  particle_species_index.setHomogeneousDmoIdentity(
      checkedIntegralNarrow<std::uint32_t>(count, "commitCompactHomogeneousDmoCandidate particle count"));
  species.count_by_species.fill(0U);
  species.count_by_species[particleSpeciesIndex(ParticleSpecies::kDarkMatter)] = count;
  bumpParticleIdentityGeneration();
  if (persistent_particle_ids_certified) {
    m_particle_identity_validation_certificate = ParticleIdentityValidationCertificate{
        .identity_generation = m_particle_identity_generation,
        .particle_count = particle_sidecar.particle_id.size(),
        .local_uniqueness_proven = true,
        .nonzero_ids_proven = true,
    };
  }
  bumpParticleIndexGeneration();
  bumpGravitySourceGeneration();
}

void SimulationState::materializeParticleMetadata() {
  if (!hasHomogeneousDmoMetadata()) return;
  const std::size_t count = particles.size();
  if (particles.time_bin.empty()) particles.time_bin.assign(count, 0U);
  particle_sidecar.species_tag.assign(count, m_uniform_species_tag);
  particle_sidecar.particle_flags.assign(count, m_uniform_particle_flags);
  particle_sidecar.owning_rank.assign(count, m_uniform_owning_rank);
  particle_sidecar.last_drift_time_code.assign(count, m_common_last_drift_time_code);
  particle_sidecar.last_drift_scale_factor.assign(count, m_common_last_drift_scale_factor);
  if (particle_sidecar.sfc_key.empty()) particle_sidecar.sfc_key.assign(count, m_uniform_sfc_key);
  m_particle_metadata_representation = ParticleMetadataRepresentation::kMaterializedGeneric;
  particle_species_index.rebuild(particle_sidecar);
}

std::uint32_t SimulationState::particleSpeciesTag(std::size_t particle_index) const {
  if (particle_index >= particles.size()) throw std::out_of_range("particleSpeciesTag: particle index out of range");
  return hasHomogeneousDmoMetadata() ? m_uniform_species_tag : particle_sidecar.species_tag[particle_index];
}
std::uint32_t SimulationState::particleFlags(std::size_t particle_index) const {
  if (particle_index >= particles.size()) throw std::out_of_range("particleFlags: particle index out of range");
  return hasHomogeneousDmoMetadata() ? m_uniform_particle_flags : particle_sidecar.particle_flags[particle_index];
}
std::uint32_t SimulationState::particleOwningRank(std::size_t particle_index) const {
  if (particle_index >= particles.size()) throw std::out_of_range("particleOwningRank: particle index out of range");
  return hasHomogeneousDmoMetadata() ? m_uniform_owning_rank : particle_sidecar.owning_rank[particle_index];
}
std::uint64_t SimulationState::particleSfcKey(std::size_t particle_index) const {
  if (particle_index >= particles.size()) throw std::out_of_range("particleSfcKey: particle index out of range");
  if (hasHomogeneousDmoMetadata() && m_sfc_key_is_uniform) return m_uniform_sfc_key;
  return particle_sidecar.sfc_key[particle_index];
}
double SimulationState::particleLastDriftTimeCode(std::size_t particle_index) const {
  if (particle_index >= particles.size()) throw std::out_of_range("particleLastDriftTimeCode: particle index out of range");
  return hasHomogeneousDmoMetadata() ? m_common_last_drift_time_code : particle_sidecar.last_drift_time_code[particle_index];
}
double SimulationState::particleLastDriftScaleFactor(std::size_t particle_index) const {
  if (particle_index >= particles.size()) throw std::out_of_range("particleLastDriftScaleFactor: particle index out of range");
  return hasHomogeneousDmoMetadata() ? m_common_last_drift_scale_factor : particle_sidecar.last_drift_scale_factor[particle_index];
}
std::uint8_t SimulationState::particleTimeBin(std::size_t particle_index) const {
  if (particle_index >= particles.size()) throw std::out_of_range("particleTimeBin: particle index out of range");
  return particles.time_bin.empty() && hasHomogeneousDmoMetadata() ? 0U : particles.time_bin[particle_index];
}
void SimulationState::updateAllParticleDriftEpoch(double time_code, double scale_factor) {
  if (!std::isfinite(time_code) || !std::isfinite(scale_factor) || scale_factor <= 0.0) {
    throw std::invalid_argument("updateAllParticleDriftEpoch: invalid drift epoch");
  }
  if (hasHomogeneousDmoMetadata()) {
    m_common_last_drift_time_code = time_code;
    m_common_last_drift_scale_factor = scale_factor;
    return;
  }
  std::fill(particle_sidecar.last_drift_time_code.begin(), particle_sidecar.last_drift_time_code.end(), time_code);
  std::fill(particle_sidecar.last_drift_scale_factor.begin(), particle_sidecar.last_drift_scale_factor.end(), scale_factor);
}

void SimulationState::rebuildSpeciesIndex() {
  if (hasHomogeneousDmoMetadata()) {
    particle_species_index.setHomogeneousDmoIdentity(checkedIntegralNarrow<std::uint32_t>(particles.size(), "rebuildSpeciesIndex DMO identity"));
    return;
  }
  particle_species_index.rebuild(particle_sidecar);
  const auto gas_count = particle_species_index.count(ParticleSpecies::kGas);
  const bool identity_uninitialized = gas_cells.gas_cell_id.empty() ||
      gas_cells.parent_particle_id.empty() ||
      (std::all_of(gas_cells.gas_cell_id.begin(), gas_cells.gas_cell_id.end(), [](std::uint64_t id) { return id == 0; }) &&
       std::all_of(gas_cells.parent_particle_id.begin(), gas_cells.parent_particle_id.end(), [](std::uint64_t id) { return id == 0; }));
  if (gas_count > 0 && gas_count == cells.size() && gas_count == gas_cells.size() && identity_uninitialized) {
    refreshGasCellIdentityFromParticleOrder();
  }
}

bool SimulationState::validateUniqueParticleIds() const {
  if (hasCertifiedUniqueParticleIds()) return true;
  OwnershipValidationWorkspace scratch;
  return validateUniqueParticleIds(scratch);
}

bool SimulationState::validateUniqueParticleIds(
    OwnershipValidationWorkspace& scratch) const {
  if (hasCertifiedUniqueParticleIds()) return true;
  const ParticleIdValidationResult validation =
      validateParticleIdsExact(particle_sidecar.particle_id, scratch);
  if (!validation.unique) return false;
  m_particle_identity_validation_certificate = ParticleIdentityValidationCertificate{
      .identity_generation = m_particle_identity_generation,
      .particle_count = particle_sidecar.particle_id.size(),
      .local_uniqueness_proven = true,
      .nonzero_ids_proven = validation.nonzero,
  };
  return true;
}

bool SimulationState::validatePersistentParticleIds() const {
  if (hasCertifiedPersistentParticleIds()) return true;
  OwnershipValidationWorkspace scratch;
  return validatePersistentParticleIds(scratch);
}

bool SimulationState::validatePersistentParticleIds(
    OwnershipValidationWorkspace& scratch) const {
  if (hasCertifiedPersistentParticleIds()) return true;
  const ParticleIdValidationResult validation =
      validateParticleIdsExact(particle_sidecar.particle_id, scratch);
  if (!validation.unique || !validation.nonzero) return false;
  m_particle_identity_validation_certificate = ParticleIdentityValidationCertificate{
      .identity_generation = m_particle_identity_generation,
      .particle_count = particle_sidecar.particle_id.size(),
      .local_uniqueness_proven = true,
      .nonzero_ids_proven = true,
  };
  return true;
}

ParticleTransferPacket SimulationState::packSpeciesTransferPacket(ParticleSpecies species_tag) const {
  const auto indices = particle_species_index.globalIndices(species_tag);

  ParticleTransferPacket packet;
  packet.species = species_tag;
  packet.particle_id.resize(indices.size());
  packet.position_x_comoving.resize(indices.size());
  packet.position_y_comoving.resize(indices.size());
  packet.position_z_comoving.resize(indices.size());
  packet.velocity_x_peculiar.resize(indices.size());
  packet.velocity_y_peculiar.resize(indices.size());
  packet.velocity_z_peculiar.resize(indices.size());
  packet.mass_code.resize(indices.size());
  packet.time_bin.resize(indices.size());
  packet.owning_rank.resize(indices.size());
  packet.last_drift_time_code.resize(indices.size());
  packet.last_drift_scale_factor.resize(indices.size());

  for (std::size_t i = 0; i < indices.size(); ++i) {
    const auto source = indices[i];
    packet.particle_id[i] = particle_sidecar.particle_id[source];
    packet.position_x_comoving[i] = particles.position_x_comoving[source];
    packet.position_y_comoving[i] = particles.position_y_comoving[source];
    packet.position_z_comoving[i] = particles.position_z_comoving[source];
    packet.velocity_x_peculiar[i] = particles.velocity_x_peculiar[source];
    packet.velocity_y_peculiar[i] = particles.velocity_y_peculiar[source];
    packet.velocity_z_peculiar[i] = particles.velocity_z_peculiar[source];
    packet.mass_code[i] = particles.mass_code[source];
    packet.time_bin[i] = particleTimeBin(source);
    packet.owning_rank[i] = particleOwningRank(source);
    packet.last_drift_time_code[i] = particleLastDriftTimeCode(source);
    packet.last_drift_scale_factor[i] = particleLastDriftScaleFactor(source);
  }

  return packet;
}

namespace {

// Stable identity of a sidecar's host cell (0: hostless).
[[nodiscard]] std::uint64_t hostGasCellId(const SimulationState& state, std::uint32_t host_row, const char* sidecar) {
  if (host_row == kInvalidGasCellRow) {
    return 0U;
  }
  if (host_row >= state.gas_cells.gas_cell_id.size() || state.gas_cells.gas_cell_id[host_row] == 0U) {
    throw std::runtime_error(std::string("particle migration packing: ") + sidecar +
                             " host_cell_index does not name an identified local gas cell");
  }
  return state.gas_cells.gas_cell_id[host_row];
}

// The one layout definition of a particle migration record. Species sidecar
// and module rows are located by the caller (linear for one-shot packing,
// indexed for the bounded streaming source).
template <typename SidecarRow, typename ModuleRow>
[[nodiscard]] ParticleMigrationRecord buildParticleMigrationRecord(
    const SimulationState& state,
    std::uint32_t index,
    std::span<const ModuleSidecarBlock* const> module_blocks,
    const SidecarRow& sidecar_row,
    const ModuleRow& module_row,
    bool include_gas_cell_fields) {
  const auto& particles = state.particles;
  const auto& particle_sidecar = state.particle_sidecar;
  const auto& cells = state.cells;
  const auto& gas_cells = state.gas_cells;
  const auto& gas_cell_identity = state.gas_cell_identity;
  const auto& star_particles = state.star_particles;
  const auto& black_holes = state.black_holes;
  const auto& tracers = state.tracers;
  ParticleMigrationRecord record;
  record.particle_id = particle_sidecar.particle_id[index];
  record.sfc_key = state.particleSfcKey(index);
  record.species_tag = state.particleSpeciesTag(index);
  record.particle_flags = state.particleFlags(index);
  record.owning_rank = state.particleOwningRank(index);
  record.last_drift_time_code = state.particleLastDriftTimeCode(index);
  record.last_drift_scale_factor = state.particleLastDriftScaleFactor(index);
  record.position_x_comoving = particles.position_x_comoving[index];
  record.position_y_comoving = particles.position_y_comoving[index];
  record.position_z_comoving = particles.position_z_comoving[index];
  record.velocity_x_peculiar = particles.velocity_x_peculiar[index];
  record.velocity_y_peculiar = particles.velocity_y_peculiar[index];
  record.velocity_z_peculiar = particles.velocity_z_peculiar[index];
  record.mass_code = particles.mass_code[index];
  record.time_bin = state.particleTimeBin(index);
  if (!particle_sidecar.gravity_softening_comoving.empty()) {
    record.has_gravity_softening_value = true;
    record.gravity_softening_comoving = particle_sidecar.gravity_softening_comoving[index];
  }
  if (particle_sidecar.hasGravitySofteningOverride(index)) {
    record.has_gravity_softening_value = true;
    record.has_gravity_softening_override = true;
  }
  if (!particle_sidecar.neutrino_density_contrast.empty()) {
    record.has_neutrino_density_contrast = true;
    record.neutrino_density_contrast = particle_sidecar.neutrino_density_contrast[index];
  }

  if (record.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kGas)) {
    if (include_gas_cell_fields && (cells.size() != 0 || gas_cells.size() != 0)) {
      const std::vector<std::uint32_t> rows = gas_cell_identity.rowsForParentParticleId(record.particle_id);
      if (rows.size() == 1U) {
        record.has_gas_cell_fields = true;
        record.gas_cell_fields = gasCellFieldsFromLocalRow(
            state,
            rows.front(),
            0U,
            "packParticleMigrationRecords");
      }
    }
  } else if (record.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kStar)) {
    const std::size_t row =
        sidecar_row(ParticleSpecies::kStar, index);
    record.has_star_fields = true;
    record.star_fields.formation_scale_factor = star_particles.formation_scale_factor[row];
    record.star_fields.birth_mass_code = star_particles.birth_mass_code[row];
    record.star_fields.metallicity_mass_fraction = star_particles.metallicity_mass_fraction[row];
    record.star_fields.birth_key = star_particles.birth_key[row];
    record.star_fields.parent_gas_cell_id = star_particles.parent_gas_cell_id[row];
    record.star_fields.birth_tick = star_particles.birth_tick[row];
    record.star_fields.birth_ordinal = star_particles.birth_ordinal[row];
    record.star_fields.stellar_age_years_last = star_particles.stellar_age_years_last[row];
    record.star_fields.stellar_returned_mass_cumulative_code =
        star_particles.stellar_returned_mass_cumulative_code[row];
    record.star_fields.stellar_returned_metals_cumulative_code =
        star_particles.stellar_returned_metals_cumulative_code[row];
    record.star_fields.stellar_newly_synthesized_metals_cumulative_code =
        star_particles.stellar_newly_synthesized_metals_cumulative_code[row];
    record.star_fields.stellar_feedback_energy_cumulative_erg =
        star_particles.stellar_feedback_energy_cumulative_erg[row];
    record.star_fields.enrichment_carry_mass_code = star_particles.enrichment_carry_mass_code[row];
    record.star_fields.enrichment_carry_metals_code = star_particles.enrichment_carry_metals_code[row];
    record.star_fields.enrichment_carry_feedback_energy_erg =
        star_particles.enrichment_carry_feedback_energy_erg[row];
    record.star_fields.enrichment_carry_momentum_code =
        star_particles.enrichment_carry_momentum_code[row];
    record.star_fields.stellar_deposited_mass_cumulative_code =
        star_particles.stellar_deposited_mass_cumulative_code[row];
    record.star_fields.stellar_deposited_metals_cumulative_code =
        star_particles.stellar_deposited_metals_cumulative_code[row];
    record.star_fields.stellar_deposited_feedback_energy_cumulative_erg =
        star_particles.stellar_deposited_feedback_energy_cumulative_erg[row];
    for (std::size_t channel = 0; channel < record.star_fields.stellar_returned_mass_channel_cumulative_code.size();
         ++channel) {
      record.star_fields.stellar_returned_mass_channel_cumulative_code[channel] =
          star_particles.stellar_returned_mass_channel_cumulative_code[channel][row];
      record.star_fields.stellar_returned_metals_channel_cumulative_code[channel] =
          star_particles.stellar_returned_metals_channel_cumulative_code[channel][row];
      record.star_fields.stellar_feedback_energy_channel_cumulative_erg[channel] =
          star_particles.stellar_feedback_energy_channel_cumulative_erg[channel][row];
    }
  } else if (record.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kBlackHole)) {
    const std::size_t row =
        sidecar_row(ParticleSpecies::kBlackHole, index);
    record.has_black_hole_fields = true;
    record.black_hole_fields.host_gas_cell_id =
        hostGasCellId(state, black_holes.host_cell_index[row], "black_holes");
    record.black_hole_fields.subgrid_mass_code = black_holes.subgrid_mass_code[row];
    record.black_hole_fields.accretion_rate_code = black_holes.accretion_rate_code[row];
    record.black_hole_fields.feedback_energy_code = black_holes.feedback_energy_code[row];
    record.black_hole_fields.eddington_ratio = black_holes.eddington_ratio[row];
    record.black_hole_fields.cumulative_accreted_mass_code = black_holes.cumulative_accreted_mass_code[row];
    record.black_hole_fields.cumulative_feedback_energy_code = black_holes.cumulative_feedback_energy_code[row];
    record.black_hole_fields.duty_cycle_active_time_code = black_holes.duty_cycle_active_time_code[row];
    record.black_hole_fields.duty_cycle_total_time_code = black_holes.duty_cycle_total_time_code[row];
  } else if (record.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kTracer)) {
    const std::size_t row = sidecar_row(ParticleSpecies::kTracer, index);
    record.has_tracer_fields = true;
    record.tracer_fields.parent_particle_id = tracers.parent_particle_id[row];
    record.tracer_fields.injection_step = tracers.injection_step[row];
    record.tracer_fields.host_gas_cell_id = hostGasCellId(state, tracers.host_cell_index[row], "tracers");
    record.tracer_fields.mass_fraction_of_host = tracers.mass_fraction_of_host[row];
    record.tracer_fields.last_host_mass_code = tracers.last_host_mass_code[row];
    record.tracer_fields.cumulative_exchanged_mass_code = tracers.cumulative_exchanged_mass_code[row];
  }

  for (const ModuleSidecarBlock* block : module_blocks) {
    if (!block->isParticleIndexed()) {
      continue;
    }
    const auto row = module_row(*block, record.particle_id);
    if (!row.has_value()) {
      if (moduleRequiresRecord(*block, record, "packParticleMigrationRecords")) {
        throw std::invalid_argument(
            "packParticleMigrationRecords: required module sidecar row is missing for migrating particle");
      }
      continue;
    }
    const auto row_payload = block->rowPayload(*row);
    ModuleParticleSidecarPayload module_payload;
    module_payload.module_name = block->module_name;
    module_payload.schema_version = block->schema_version;
    module_payload.row_stride_bytes = block->row_stride_bytes;
    module_payload.required_species_mask = block->required_species_mask;
    module_payload.requirement = block->requirement;
    module_payload.payload.assign(row_payload.begin(), row_payload.end());
    record.module_sidecar_payloads.push_back(std::move(module_payload));
  }

  return record;
}

}  // namespace

std::vector<ParticleMigrationRecord> SimulationState::packParticleMigrationRecordsCore(
    std::span<const std::uint32_t> local_indices) const {
  if (cells.size() != 0U || gas_cells.size() != 0U) {
    this->requireGasCellIdentityMapCoversDenseRows("packParticleMigrationRecords");
  }
  std::vector<ParticleMigrationRecord> records;
  records.reserve(local_indices.size());
  for (const auto index : local_indices) {
    if (index >= particles.size()) {
      throw std::out_of_range("packParticleMigrationRecords: local index out of range");
    }
  }

  const auto module_blocks = sidecars.blocksSortedByName();
  const auto sidecar_row = [this](ParticleSpecies species, std::uint32_t index) {
    if (species == ParticleSpecies::kStar) {
      return findRequiredSidecarRow(star_particles.particle_index, index, "star_particles");
    }
    if (species == ParticleSpecies::kBlackHole) {
      return findRequiredSidecarRow(black_holes.particle_index, index, "black_holes");
    }
    return findRequiredSidecarRow(tracers.particle_index, index, "tracers");
  };
  const auto module_row = [](const ModuleSidecarBlock& block, std::uint64_t particle_id) {
    return findModuleSidecarRowByParticleId(block, particle_id);
  };
  for (const auto index : local_indices) {
    records.push_back(buildParticleMigrationRecord(*this, index, module_blocks, sidecar_row, module_row, true));
  }
  return records;
}

struct ParticleMigrationSource::Impl {
  using SidecarIndex = std::vector<std::pair<std::uint32_t, std::uint32_t>>;  // (particle row, sidecar row)
  struct ModuleIndex {
    const ModuleSidecarBlock* block = nullptr;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> rows;  // (particle id, block row)
  };

  const SimulationState* state = nullptr;
  const HierarchicalTimeBinScheduler* scheduler = nullptr;
  std::vector<const ModuleSidecarBlock*> module_blocks;
  SidecarIndex stars;
  SidecarIndex black_holes;
  SidecarIndex tracers;
  std::vector<ModuleIndex> modules;

  template <typename Key>
  static void sortByKeyThenRow(std::vector<std::pair<Key, std::uint32_t>>& index) {
    std::sort(index.begin(), index.end());  // first occurrence == smallest row
  }

  template <typename Key>
  [[nodiscard]] static std::optional<std::uint32_t> find(
      const std::vector<std::pair<Key, std::uint32_t>>& index, Key key) {
    const auto it = std::lower_bound(index.begin(), index.end(), std::pair<Key, std::uint32_t>{key, 0U});
    if (it == index.end() || it->first != key) return std::nullopt;
    return it->second;
  }

  template <typename Rows>
  static void build(SidecarIndex& index, const Rows& particle_index) {
    index.reserve(particle_index.size());
    for (std::size_t row = 0; row < particle_index.size(); ++row) {
      index.emplace_back(particle_index[row], static_cast<std::uint32_t>(row));
    }
    sortByKeyThenRow(index);
  }
};

std::uint64_t ParticleMigrationSource::indexBytes(const SimulationState& state) {
  std::uint64_t sidecar_rows = checkedMemoryBytesAdd(
      state.star_particles.particle_index.size(),
      checkedMemoryBytesAdd(state.black_holes.particle_index.size(), state.tracers.particle_index.size(),
                            "particle migration source rows"),
      "particle migration source rows");
  std::uint64_t bytes = checkedMemoryBytesMultiply(
      sidecar_rows, sizeof(std::pair<std::uint32_t, std::uint32_t>), "particle migration source index bytes");
  for (const ModuleSidecarBlock* block : state.sidecars.blocksSortedByName()) {
    bytes = checkedMemoryBytesAdd(bytes, sizeof(Impl::ModuleIndex) + sizeof(const ModuleSidecarBlock*),
                                  "particle migration source module bytes");
    bytes = checkedMemoryBytesAdd(
        bytes, checkedMemoryBytesMultiply(block->particle_id_by_row.size(),
                                          sizeof(std::pair<std::uint64_t, std::uint32_t>),
                                          "particle migration source module index bytes"),
        "particle migration source module bytes");
  }
  return checkedMemoryBytesAdd(bytes, sizeof(Impl), "particle migration source bytes");
}

ParticleMigrationSource::ParticleMigrationSource(
    const SimulationState& state, const HierarchicalTimeBinScheduler& scheduler)
    : m_impl(std::make_unique<Impl>()) {
  if (state.cells.size() != 0U || state.gas_cells.size() != 0U) {
    state.requireGasCellIdentityMapCoversDenseRows("ParticleMigrationSource");
  }
  m_impl->state = &state;
  m_impl->scheduler = &scheduler;
  Impl::build(m_impl->stars, state.star_particles.particle_index);
  Impl::build(m_impl->black_holes, state.black_holes.particle_index);
  Impl::build(m_impl->tracers, state.tracers.particle_index);
  const auto blocks = state.sidecars.blocksSortedByName();
  m_impl->module_blocks.assign(blocks.begin(), blocks.end());
  for (const ModuleSidecarBlock* block : m_impl->module_blocks) {
    if (!block->isParticleIndexed()) continue;
    Impl::ModuleIndex index;
    index.block = block;
    index.rows.reserve(block->particle_id_by_row.size());
    for (std::size_t row = 0; row < block->particle_id_by_row.size(); ++row) {
      index.rows.emplace_back(block->particle_id_by_row[row], static_cast<std::uint32_t>(row));
    }
    Impl::sortByKeyThenRow(index.rows);
    m_impl->modules.push_back(std::move(index));
  }
}

ParticleMigrationSource::~ParticleMigrationSource() = default;

ParticleMigrationRecord ParticleMigrationSource::record(std::uint32_t local_index) const {
  const SimulationState& state = *m_impl->state;
  if (local_index >= state.particles.size()) {
    throw std::out_of_range("ParticleMigrationSource: local index out of range");
  }
  const auto sidecar_row = [this](ParticleSpecies species, std::uint32_t index) -> std::size_t {
    const Impl::SidecarIndex& rows = species == ParticleSpecies::kStar ? m_impl->stars
        : species == ParticleSpecies::kBlackHole ? m_impl->black_holes : m_impl->tracers;
    const auto row = Impl::find(rows, index);
    if (!row.has_value()) {
      throw std::runtime_error("missing required sidecar row for particle migration");
    }
    return *row;
  };
  const auto module_row = [this](const ModuleSidecarBlock& block,
                                 std::uint64_t particle_id) -> std::optional<std::size_t> {
    for (const Impl::ModuleIndex& index : m_impl->modules) {
      if (index.block != &block) continue;
      const auto row = Impl::find(index.rows, particle_id);
      if (!row.has_value()) return std::nullopt;
      return static_cast<std::size_t>(*row);
    }
    return std::nullopt;
  };
  ParticleMigrationRecord record = buildParticleMigrationRecord(
      state, local_index, m_impl->module_blocks, sidecar_row, module_row, false);
  attachSchedulerFieldsToParticleMigrationRecords(
      *m_impl->scheduler, state, std::span<const std::uint32_t>(&local_index, 1U),
      std::span<ParticleMigrationRecord>(&record, 1U));
  return record;
}

void SimulationState::commitParticleMigration(const ParticleMigrationCommit& commit) {
  migrateParticles(commit, nullptr);
}

PreparedParticleMigration SimulationState::prepareParticleMigration(const ParticleMigrationCommit& commit) {
  if (!commit.preserve_gas_cell_state || hasHomogeneousDmoMetadata()) {
    throw std::invalid_argument(
        "prepareParticleMigration: staged commits keep gas state and need materialized particle metadata");
  }
  PreparedParticleMigration prepared;
  migrateParticles(commit, &prepared);
  return prepared;
}

void SimulationState::publishParticleMigration(PreparedParticleMigration&& prepared) noexcept {
  static_assert(std::is_nothrow_move_assignable_v<ParticleSoa> && std::is_nothrow_move_assignable_v<ParticleSidecar> &&
                std::is_nothrow_move_assignable_v<StarParticleSidecar> &&
                std::is_nothrow_move_assignable_v<BlackHoleParticleSidecar> &&
                std::is_nothrow_move_assignable_v<TracerParticleSidecar> &&
                std::is_nothrow_move_assignable_v<ParticleSpeciesIndex>);
  particles = std::move(prepared.particles);
  particle_sidecar = std::move(prepared.particle_sidecar);
  star_particles = std::move(prepared.star_particles);
  black_holes = std::move(prepared.black_holes);
  tracers = std::move(prepared.tracers);
  sidecars = std::move(prepared.sidecars);
  particle_species_index = std::move(prepared.particle_species_index);
  species.count_by_species = prepared.count_by_species;
  if (prepared.advance_particle_generations) {
    bumpParticleIdentityGeneration();
  }
  m_particle_identity_validation_certificate = ParticleIdentityValidationCertificate{
      .identity_generation = m_particle_identity_generation,
      .particle_count = particle_sidecar.particle_id.size(),
      .local_uniqueness_proven = true,
      .nonzero_ids_proven = true,
  };
  if (prepared.advance_particle_generations) {
    bumpParticleIndexGeneration();
  }
}

void SimulationState::migrateParticles(const ParticleMigrationCommit& commit, PreparedParticleMigration* prepared) {
  if (commit.world_rank < 0) {
    throw std::invalid_argument("commitParticleMigration: world_rank must be non-negative");
  }
  const std::size_t particle_count = particles.size();
  std::vector<std::uint8_t> outbound_mask(particle_count, 0U);
  for (const auto index : commit.outbound_local_indices) {
    if (index >= particle_count) {
      throw std::out_of_range("commitParticleMigration: outbound index out of range");
    }
    if (outbound_mask[index] != 0U) {
      throw std::invalid_argument("commitParticleMigration: duplicate outbound index");
    }
    if (particle_sidecar.owning_rank[index] != static_cast<std::uint32_t>(commit.world_rank)) {
      throw std::invalid_argument("commitParticleMigration: outbound index is not owned by committing rank");
    }
    outbound_mask[index] = 1U;
  }

  std::vector<std::uint8_t> stale_ghost_mask(particle_count, 0U);
  for (const auto index : commit.stale_local_ghost_indices) {
    if (index >= particle_count) {
      throw std::out_of_range("commitParticleMigration: stale ghost index out of range");
    }
    if (stale_ghost_mask[index] != 0U) {
      throw std::invalid_argument("commitParticleMigration: duplicate stale ghost index");
    }
    if (particle_sidecar.owning_rank[index] == static_cast<std::uint32_t>(commit.world_rank)) {
      throw std::invalid_argument("commitParticleMigration: stale ghost index is owned by committing rank");
    }
    stale_ghost_mask[index] = 1U;
  }

  std::vector<std::uint8_t> remove_mask = outbound_mask;
  for (std::size_t i = 0; i < remove_mask.size(); ++i) {
    if (stale_ghost_mask[i] != 0U) {
      remove_mask[i] = 1U;
    }
  }

  const bool destination_expects_softening_value = commit.destination_softening_expectation.value_or(
      !particle_sidecar.gravity_softening_comoving.empty() ||
      !particle_sidecar.has_gravity_softening_override.empty());
  const bool state_has_gas_state = cells.size() != 0 || gas_cells.size() != 0;
  if (state_has_gas_state) {
    this->requireGasCellIdentityMapCoversDenseRows("commitParticleMigration");
  }

  auto require_inbound_sidecar_contract = [destination_expects_softening_value, &commit](
                                           const ParticleMigrationRecord& inbound) {
    if (!isValidParticleSpeciesTag(inbound.species_tag)) {
      throw std::invalid_argument("commitParticleMigration: inbound record has invalid species tag");
    }

    const auto particle_species = static_cast<ParticleSpecies>(inbound.species_tag);
    const bool requires_star_fields = particle_species == ParticleSpecies::kStar;
    const bool requires_black_hole_fields = particle_species == ParticleSpecies::kBlackHole;
    const bool requires_tracer_fields = particle_species == ParticleSpecies::kTracer;

    if (inbound.has_gas_cell_fields && particle_species != ParticleSpecies::kGas) {
      throw std::invalid_argument(
          "commitParticleMigration: inbound gas-cell hydro fields do not match species tag");
    }
    if (commit.preserve_gas_cell_state && inbound.has_gas_cell_fields) {
      throw std::invalid_argument(
          "commitParticleMigration: gas-cell payloads are forbidden when preserve_gas_cell_state is set");
    }
    if (inbound.has_gas_cell_fields) {
      requireValidGasCellMigrationFields(inbound.gas_cell_fields, "commitParticleMigration");
      if (inbound.gas_cell_fields.has_parent_particle == 0U ||
          inbound.gas_cell_fields.parent_particle_id != inbound.particle_id) {
        throw std::invalid_argument(
            "commitParticleMigration: particle-embedded gas-cell payload must name the migrating parent particle");
      }
    }
    if (inbound.has_star_fields != requires_star_fields) {
      throw std::invalid_argument(
          "commitParticleMigration: inbound star sidecar fields do not match species tag");
    }
    if (inbound.has_black_hole_fields != requires_black_hole_fields) {
      throw std::invalid_argument(
          "commitParticleMigration: inbound black-hole sidecar fields do not match species tag");
    }
    if (inbound.has_tracer_fields != requires_tracer_fields) {
      throw std::invalid_argument(
          "commitParticleMigration: inbound tracer sidecar fields do not match species tag");
    }
    if (destination_expects_softening_value && !inbound.has_gravity_softening_value) {
      throw std::invalid_argument(
          "commitParticleMigration: inbound record is missing required softening value for destination sidecar");
    }
    if (inbound.has_gravity_softening_override && !inbound.has_gravity_softening_value) {
      throw std::invalid_argument(
          "commitParticleMigration: inbound softening override requires an explicit softening value");
    }
    if (inbound.has_scheduler_fields && inbound.scheduler_fields.bin_index != inbound.time_bin) {
      throw std::invalid_argument(
          "commitParticleMigration: inbound time_bin mirror is stale relative to scheduler migration fields");
    }
  };

  std::unordered_set<std::uint64_t> final_particle_ids;
  final_particle_ids.reserve(particle_count + commit.inbound_records.size());
  for (std::size_t i = 0; i < particle_count; ++i) {
    if (remove_mask[i] != 0U) {
      continue;
    }
    if (particle_sidecar.particle_id[i] == 0U) {
      throw std::invalid_argument("commitParticleMigration: kept particle has zero persistent ID");
    }
    if (!final_particle_ids.insert(particle_sidecar.particle_id[i]).second) {
      throw std::invalid_argument("commitParticleMigration: kept particles contain duplicate IDs");
    }
  }
  std::unordered_map<std::string, std::unordered_map<std::uint64_t, const ModuleParticleSidecarPayload*>>
      inbound_module_payloads_by_module;
  for (const auto& inbound : commit.inbound_records) {
    require_inbound_sidecar_contract(inbound);
    if (inbound.owning_rank != static_cast<std::uint32_t>(commit.world_rank)) {
      throw std::invalid_argument("commitParticleMigration: inbound record ownership must equal commit world rank");
    }
    if (inbound.particle_id == 0U) {
      throw std::invalid_argument("commitParticleMigration: inbound record has zero persistent particle ID");
    }
    if (!final_particle_ids.insert(inbound.particle_id).second) {
      throw std::invalid_argument("commitParticleMigration: inbound record would create duplicate particle ID");
    }

    std::unordered_set<std::string> modules_seen_for_particle;
    for (const ModuleParticleSidecarPayload& payload : inbound.module_sidecar_payloads) {
      if (payload.module_name.empty()) {
        throw std::invalid_argument("commitParticleMigration: module sidecar payload has empty module_name");
      }
      if (payload.row_stride_bytes == 0U ||
          payload.payload.size() != static_cast<std::size_t>(payload.row_stride_bytes)) {
        throw std::invalid_argument("commitParticleMigration: module sidecar payload row shape is invalid");
      }
      if (!modules_seen_for_particle.insert(payload.module_name).second) {
        throw std::invalid_argument("commitParticleMigration: duplicate module sidecar payload for one particle");
      }
      if (const ModuleSidecarBlock* local_block = sidecars.find(payload.module_name)) {
        if (!local_block->isParticleIndexed()) {
          throw std::invalid_argument("commitParticleMigration: inbound particle module sidecar targets a non-particle-indexed local block");
        }
        if (local_block->schema_version != payload.schema_version ||
            local_block->row_stride_bytes != payload.row_stride_bytes ||
            local_block->required_species_mask != payload.required_species_mask ||
            local_block->requirement.kind != payload.requirement.kind ||
            local_block->requirement.species_mask != payload.requirement.species_mask ||
            local_block->requirement.particle_flags_mask != payload.requirement.particle_flags_mask ||
            local_block->requirement.threshold_code != payload.requirement.threshold_code) {
          throw std::invalid_argument("commitParticleMigration: inbound module sidecar schema, stride, or required-coverage mismatch");
        }
      }
      auto& rows_by_particle = inbound_module_payloads_by_module[payload.module_name];
      if (!rows_by_particle.emplace(inbound.particle_id, &payload).second) {
        throw std::invalid_argument("commitParticleMigration: duplicate inbound module sidecar payload for particle ID");
      }
    }
  }

  std::vector<std::uint32_t> old_to_new(particle_count, std::numeric_limits<std::uint32_t>::max());
  std::size_t kept_count = 0;
  for (std::size_t i = 0; i < particle_count; ++i) {
    if (remove_mask[i] == 0U) {
      old_to_new[i] = checkedLocalParticleRow(
          kept_count++, "commitParticleMigration kept particle row");
    }
  }

  const std::size_t final_count = kept_count + commit.inbound_records.size();
  ParticleSoa new_particles;
  new_particles.resize(final_count);
  ParticleSidecar new_sidecar;
  new_sidecar.resize(final_count);

  bool has_softening_sidecar = !particle_sidecar.gravity_softening_comoving.empty();
  bool has_softening_override_mask = !particle_sidecar.has_gravity_softening_override.empty();
  for (const auto& inbound : commit.inbound_records) {
    if (inbound.has_gravity_softening_value) {
      has_softening_sidecar = true;
    }
    if (inbound.has_gravity_softening_override) {
      has_softening_sidecar = true;
      has_softening_override_mask = true;
    }
  }
  if (has_softening_sidecar) {
    new_sidecar.gravity_softening_comoving.resize(final_count, 0.0);
  }
  if (has_softening_override_mask) {
    new_sidecar.has_gravity_softening_override.resize(final_count, 0U);
  }
  // Delta-f lane: present on a rank once it holds or receives any row of it. A
  // destination that keeps the lane refuses records that lost it.
  const bool has_contrast_lane = !particle_sidecar.neutrino_density_contrast.empty() ||
      std::any_of(commit.inbound_records.begin(), commit.inbound_records.end(),
                  [](const ParticleMigrationRecord& record) { return record.has_neutrino_density_contrast; });
  if (has_contrast_lane) {
    for (const auto& inbound : commit.inbound_records) {
      if (!inbound.has_neutrino_density_contrast) {
        throw std::invalid_argument(
            "commitParticleMigration: inbound record is missing the delta-f density contrast");
      }
    }
    new_sidecar.neutrino_density_contrast.resize(final_count, 0.0);
  }

  std::size_t write_index = 0;
  for (std::size_t i = 0; i < particle_count; ++i) {
    if (remove_mask[i] != 0U) {
      continue;
    }
    new_particles.position_x_comoving[write_index] = particles.position_x_comoving[i];
    new_particles.position_y_comoving[write_index] = particles.position_y_comoving[i];
    new_particles.position_z_comoving[write_index] = particles.position_z_comoving[i];
    new_particles.velocity_x_peculiar[write_index] = particles.velocity_x_peculiar[i];
    new_particles.velocity_y_peculiar[write_index] = particles.velocity_y_peculiar[i];
    new_particles.velocity_z_peculiar[write_index] = particles.velocity_z_peculiar[i];
    new_particles.mass_code[write_index] = particles.mass_code[i];
    new_particles.time_bin[write_index] = particles.time_bin[i];
    new_sidecar.particle_id[write_index] = particle_sidecar.particle_id[i];
    new_sidecar.sfc_key[write_index] = particle_sidecar.sfc_key[i];
    new_sidecar.species_tag[write_index] = particle_sidecar.species_tag[i];
    new_sidecar.particle_flags[write_index] = particle_sidecar.particle_flags[i];
    new_sidecar.owning_rank[write_index] = particle_sidecar.owning_rank[i];
    new_sidecar.last_drift_time_code[write_index] = particle_sidecar.last_drift_time_code[i];
    new_sidecar.last_drift_scale_factor[write_index] = particle_sidecar.last_drift_scale_factor[i];
    if (has_softening_sidecar) {
      new_sidecar.gravity_softening_comoving[write_index] =
          particle_sidecar.gravity_softening_comoving.empty() ? 0.0 : particle_sidecar.gravity_softening_comoving[i];
    }
    if (has_softening_override_mask && particle_sidecar.hasGravitySofteningOverride(i)) {
      new_sidecar.has_gravity_softening_override[write_index] = 1U;
    }
    if (has_contrast_lane && !particle_sidecar.neutrino_density_contrast.empty()) {
      new_sidecar.neutrino_density_contrast[write_index] = particle_sidecar.neutrino_density_contrast[i];
    }
    ++write_index;
  }

  for (const auto& inbound : commit.inbound_records) {
    new_particles.position_x_comoving[write_index] = inbound.position_x_comoving;
    new_particles.position_y_comoving[write_index] = inbound.position_y_comoving;
    new_particles.position_z_comoving[write_index] = inbound.position_z_comoving;
    new_particles.velocity_x_peculiar[write_index] = inbound.velocity_x_peculiar;
    new_particles.velocity_y_peculiar[write_index] = inbound.velocity_y_peculiar;
    new_particles.velocity_z_peculiar[write_index] = inbound.velocity_z_peculiar;
    new_particles.mass_code[write_index] = inbound.mass_code;
    new_particles.time_bin[write_index] = inbound.time_bin;
    new_sidecar.particle_id[write_index] = inbound.particle_id;
    new_sidecar.sfc_key[write_index] = inbound.sfc_key;
    new_sidecar.species_tag[write_index] = inbound.species_tag;
    new_sidecar.particle_flags[write_index] = inbound.particle_flags;
    new_sidecar.owning_rank[write_index] = inbound.owning_rank;
    new_sidecar.last_drift_time_code[write_index] = inbound.last_drift_time_code;
    new_sidecar.last_drift_scale_factor[write_index] = inbound.last_drift_scale_factor;
    if (has_softening_sidecar && inbound.has_gravity_softening_value) {
      new_sidecar.gravity_softening_comoving[write_index] = inbound.gravity_softening_comoving;
    }
    if (has_softening_override_mask && inbound.has_gravity_softening_override) {
      new_sidecar.has_gravity_softening_override[write_index] = 1U;
    }
    if (has_contrast_lane) {
      new_sidecar.neutrino_density_contrast[write_index] = inbound.neutrino_density_contrast;
    }
    ++write_index;
  }

  std::unordered_map<std::uint64_t, const ParticleMigrationRecord*> inbound_record_by_particle_id;
  inbound_record_by_particle_id.reserve(commit.inbound_records.size());
  bool has_inbound_gas_cell_fields = false;
  for (const auto& inbound : commit.inbound_records) {
    inbound_record_by_particle_id.emplace(inbound.particle_id, &inbound);
    has_inbound_gas_cell_fields = has_inbound_gas_cell_fields || inbound.has_gas_cell_fields;
  }

  CellSoa rebuilt_cells;
  GasCellSidecar rebuilt_gas_cells;
  // Composition rows are rebuilt alongside gas rows (identity-carried payload).
  GasCompositionSidecar rebuilt_composition = gas_composition.emptyLike(0U);
  std::vector<std::uint32_t> old_cell_to_new(cells.size(), kInvalidGasCellRow);
  const bool rebuild_gas_state =
      !commit.preserve_gas_cell_state && (state_has_gas_state || has_inbound_gas_cell_fields);
  if (rebuild_gas_state) {
    std::unordered_set<std::uint64_t> removed_particle_ids;
    removed_particle_ids.reserve(particle_count);
    for (std::size_t i = 0; i < particle_count; ++i) {
      if (remove_mask[i] != 0U) {
        removed_particle_ids.insert(particle_sidecar.particle_id[i]);
      }
    }

    std::vector<GasCellMigrationFields> final_gas_fields;
    final_gas_fields.reserve(checkedSizeAdd(
        cells.size(), commit.inbound_records.size(), "commitParticleMigration gas-cell reserve"));
    std::unordered_set<std::uint64_t> final_gas_cell_ids;
    final_gas_cell_ids.reserve(checkedSizeAdd(
        cells.size(), commit.inbound_records.size(), "migration gas-cell id reserve"));
    for (std::uint32_t row = 0; row < cells.size(); ++row) {
      GasCellMigrationFields fields = gasCellFieldsFromLocalRow(*this, row, 0U, "commitParticleMigration");
      if (fields.has_parent_particle != 0U && removed_particle_ids.contains(fields.parent_particle_id)) {
        continue;
      }
      const std::uint32_t new_row = checkedLocalCellRow(
          final_gas_fields.size(), "commitParticleMigration kept gas-cell row");
      old_cell_to_new[row] = new_row;
      fields.destination_local_cell_row = new_row;
      if (!final_gas_cell_ids.insert(fields.gas_cell_id).second) {
        throw std::invalid_argument("commitParticleMigration: duplicate kept gas_cell_id");
      }
      final_gas_fields.push_back(fields);
    }
    for (const auto& inbound : commit.inbound_records) {
      if (!inbound.has_gas_cell_fields) {
        continue;
      }
      GasCellMigrationFields fields = inbound.gas_cell_fields;
      fields.destination_local_cell_row = checkedLocalCellRow(
          final_gas_fields.size(), "commitParticleMigration inbound gas-cell row");
      if (!final_gas_cell_ids.insert(fields.gas_cell_id).second) {
        throw std::invalid_argument("commitParticleMigration: inbound gas_cell_id duplicates local gas-cell state");
      }
      final_gas_fields.push_back(fields);
    }

    rebuilt_cells.resize(final_gas_fields.size());
    rebuilt_gas_cells.resize(final_gas_fields.size());
    rebuilt_composition = gas_composition.emptyLike(final_gas_fields.size());
    std::size_t active_sparse_rows = 0U;
    for (const auto& fields : final_gas_fields) {
      active_sparse_rows +=
          migrationPayloadHasExplicitSparseRow(fields, rebuilt_composition) ? 1U : 0U;
    }
    prepareAdmittedSparseCompositionCandidate(
        rebuilt_composition, active_sparse_rows,
        "particle_migration.adaptive_chemistry_rows");
    for (std::uint32_t row = 0; row < final_gas_fields.size(); ++row) {
      writeGasCellFieldsToRow(final_gas_fields[row], row, rebuilt_cells, rebuilt_gas_cells, rebuilt_composition);
    }
  }

  auto rebuildStarSidecar = [&](StarParticleSidecar* destination) {
    std::vector<std::uint32_t> kept_rows;
    for (std::size_t row = 0; row < star_particles.size(); ++row) {
      const auto old_particle = star_particles.particle_index[row];
      if (old_particle >= remove_mask.size()) {
        throw std::runtime_error("commitParticleMigration: stale star sidecar index");
      }
      if (remove_mask[old_particle] == 0U) {
        kept_rows.push_back(checkedLocalParticleRow(
            row, "commitParticleMigration sidecar row"));
      }
    }
    const std::size_t inbound_count = static_cast<std::size_t>(std::count_if(
        commit.inbound_records.begin(), commit.inbound_records.end(),
        [](const ParticleMigrationRecord& record) { return record.has_star_fields; }));
    destination->resize(checkedSizeAdd(kept_rows.size(), inbound_count, "commitParticleMigration star rows"));
    for (std::size_t row = 0; row < kept_rows.size(); ++row) {
      const std::size_t source = kept_rows[row];
      const auto old_particle = star_particles.particle_index[source];
      destination->particle_index[row] = old_to_new[old_particle];
      destination->formation_scale_factor[row] = star_particles.formation_scale_factor[source];
      destination->birth_mass_code[row] = star_particles.birth_mass_code[source];
      destination->metallicity_mass_fraction[row] = star_particles.metallicity_mass_fraction[source];
      destination->birth_key[row] = star_particles.birth_key[source];
      destination->parent_gas_cell_id[row] = star_particles.parent_gas_cell_id[source];
      destination->birth_tick[row] = star_particles.birth_tick[source];
      destination->birth_ordinal[row] = star_particles.birth_ordinal[source];
      destination->stellar_age_years_last[row] = star_particles.stellar_age_years_last[source];
      destination->stellar_returned_mass_cumulative_code[row] =
          star_particles.stellar_returned_mass_cumulative_code[source];
      destination->stellar_returned_metals_cumulative_code[row] =
          star_particles.stellar_returned_metals_cumulative_code[source];
      destination->stellar_newly_synthesized_metals_cumulative_code[row] =
          star_particles.stellar_newly_synthesized_metals_cumulative_code[source];
      destination->stellar_feedback_energy_cumulative_erg[row] =
          star_particles.stellar_feedback_energy_cumulative_erg[source];
      destination->enrichment_carry_mass_code[row] = star_particles.enrichment_carry_mass_code[source];
      destination->enrichment_carry_metals_code[row] = star_particles.enrichment_carry_metals_code[source];
      destination->enrichment_carry_feedback_energy_erg[row] =
          star_particles.enrichment_carry_feedback_energy_erg[source];
      destination->enrichment_carry_momentum_code[row] =
          star_particles.enrichment_carry_momentum_code[source];
      destination->stellar_deposited_mass_cumulative_code[row] =
          star_particles.stellar_deposited_mass_cumulative_code[source];
      destination->stellar_deposited_metals_cumulative_code[row] =
          star_particles.stellar_deposited_metals_cumulative_code[source];
      destination->stellar_deposited_feedback_energy_cumulative_erg[row] =
          star_particles.stellar_deposited_feedback_energy_cumulative_erg[source];
      for (std::size_t channel = 0; channel < destination->stellar_returned_mass_channel_cumulative_code.size(); ++channel) {
        destination->stellar_returned_mass_channel_cumulative_code[channel][row] =
            star_particles.stellar_returned_mass_channel_cumulative_code[channel][source];
        destination->stellar_returned_metals_channel_cumulative_code[channel][row] =
            star_particles.stellar_returned_metals_channel_cumulative_code[channel][source];
        destination->stellar_feedback_energy_channel_cumulative_erg[channel][row] =
            star_particles.stellar_feedback_energy_channel_cumulative_erg[channel][source];
      }
    }
    std::size_t row = kept_rows.size();
    for (std::size_t inbound_index = 0; inbound_index < commit.inbound_records.size(); ++inbound_index) {
      const auto& inbound = commit.inbound_records[inbound_index];
      if (!inbound.has_star_fields) {
        continue;
      }
      destination->particle_index[row] = checkedIntegralNarrow<std::uint32_t>(
          checkedSizeAdd(kept_count, inbound_index, "commitParticleMigration star particle index"),
          "commitParticleMigration star particle index");
      destination->formation_scale_factor[row] = inbound.star_fields.formation_scale_factor;
      destination->birth_mass_code[row] = inbound.star_fields.birth_mass_code;
      destination->metallicity_mass_fraction[row] = inbound.star_fields.metallicity_mass_fraction;
      destination->birth_key[row] = inbound.star_fields.birth_key;
      destination->parent_gas_cell_id[row] = inbound.star_fields.parent_gas_cell_id;
      destination->birth_tick[row] = inbound.star_fields.birth_tick;
      destination->birth_ordinal[row] = inbound.star_fields.birth_ordinal;
      destination->stellar_age_years_last[row] = inbound.star_fields.stellar_age_years_last;
      destination->stellar_returned_mass_cumulative_code[row] =
          inbound.star_fields.stellar_returned_mass_cumulative_code;
      destination->stellar_returned_metals_cumulative_code[row] =
          inbound.star_fields.stellar_returned_metals_cumulative_code;
      destination->stellar_newly_synthesized_metals_cumulative_code[row] =
          inbound.star_fields.stellar_newly_synthesized_metals_cumulative_code;
      destination->stellar_feedback_energy_cumulative_erg[row] =
          inbound.star_fields.stellar_feedback_energy_cumulative_erg;
      destination->enrichment_carry_mass_code[row] = inbound.star_fields.enrichment_carry_mass_code;
      destination->enrichment_carry_metals_code[row] = inbound.star_fields.enrichment_carry_metals_code;
      destination->enrichment_carry_feedback_energy_erg[row] =
          inbound.star_fields.enrichment_carry_feedback_energy_erg;
      destination->enrichment_carry_momentum_code[row] =
          inbound.star_fields.enrichment_carry_momentum_code;
      destination->stellar_deposited_mass_cumulative_code[row] =
          inbound.star_fields.stellar_deposited_mass_cumulative_code;
      destination->stellar_deposited_metals_cumulative_code[row] =
          inbound.star_fields.stellar_deposited_metals_cumulative_code;
      destination->stellar_deposited_feedback_energy_cumulative_erg[row] =
          inbound.star_fields.stellar_deposited_feedback_energy_cumulative_erg;
      for (std::size_t channel = 0; channel < inbound.star_fields.stellar_returned_mass_channel_cumulative_code.size();
           ++channel) {
        destination->stellar_returned_mass_channel_cumulative_code[channel][row] =
            inbound.star_fields.stellar_returned_mass_channel_cumulative_code[channel];
        destination->stellar_returned_metals_channel_cumulative_code[channel][row] =
            inbound.star_fields.stellar_returned_metals_channel_cumulative_code[channel];
        destination->stellar_feedback_energy_channel_cumulative_erg[channel][row] =
            inbound.star_fields.stellar_feedback_energy_channel_cumulative_erg[channel];
      }
      ++row;
    }
  };

  // Retained sidecar rows hold old local rows; they move only when this commit
  // rebuilds the cells.
  const auto remap_kept_host = [&](std::uint32_t old_cell_index) -> std::uint32_t {
    if (!rebuild_gas_state || old_cell_index == kInvalidGasCellRow) {
      return old_cell_index;
    }
    if (old_cell_index >= old_cell_to_new.size()) {
      throw std::runtime_error("commitParticleMigration: sidecar host_cell_index is outside old CellSoa");
    }
    const std::uint32_t new_cell_index = old_cell_to_new[old_cell_index];
    if (new_cell_index == kInvalidGasCellRow) {
      throw std::runtime_error("commitParticleMigration: sidecar host gas cell was removed during gas migration");
    }
    return new_cell_index;
  };

  // Inbound hosts arrive as stable gas-cell IDs and resolve against the final
  // cell rows (patch payloads are committed before the particles that use them).
  std::unordered_map<std::uint64_t, std::uint32_t> rebuilt_row_by_gas_cell_id;
  const auto resolve_inbound_host = [&](std::uint64_t gas_cell_id) -> std::uint32_t {
    if (gas_cell_id == 0U) {
      return kInvalidGasCellRow;
    }
    if (rebuild_gas_state) {
      if (rebuilt_row_by_gas_cell_id.empty()) {
        rebuilt_row_by_gas_cell_id.reserve(rebuilt_gas_cells.size());
        for (std::uint32_t row = 0; row < rebuilt_gas_cells.size(); ++row) {
          rebuilt_row_by_gas_cell_id.emplace(rebuilt_gas_cells.gas_cell_id[row], row);
        }
      }
      const auto found = rebuilt_row_by_gas_cell_id.find(gas_cell_id);
      if (found != rebuilt_row_by_gas_cell_id.end()) {
        return found->second;
      }
    } else {
      const auto row = rowForGasCellId(gas_cell_id);
      if (row.has_value() && *row < gas_cells.size() && gas_cells.gas_cell_id[*row] == gas_cell_id) {
        return *row;
      }
    }
    throw std::runtime_error(
        "commitParticleMigration: inbound sidecar host gas cell " + std::to_string(gas_cell_id) +
        " is not resident on the destination rank");
  };

  auto rebuildBlackHoleSidecar = [&](BlackHoleParticleSidecar* destination) {
    std::vector<std::uint32_t> kept_rows;
    for (std::size_t row = 0; row < black_holes.size(); ++row) {
      const auto old_particle = black_holes.particle_index[row];
      if (old_particle >= remove_mask.size()) {
        throw std::runtime_error("commitParticleMigration: stale black-hole sidecar index");
      }
      if (remove_mask[old_particle] == 0U) {
        kept_rows.push_back(checkedLocalParticleRow(
            row, "commitParticleMigration sidecar row"));
      }
    }
    const std::size_t inbound_count = static_cast<std::size_t>(std::count_if(
        commit.inbound_records.begin(), commit.inbound_records.end(),
        [](const ParticleMigrationRecord& record) { return record.has_black_hole_fields; }));
    destination->resize(checkedSizeAdd(kept_rows.size(), inbound_count, "commitParticleMigration black-hole rows"));
    for (std::size_t row = 0; row < kept_rows.size(); ++row) {
      const std::size_t source = kept_rows[row];
      const auto old_particle = black_holes.particle_index[source];
      destination->particle_index[row] = old_to_new[old_particle];
      destination->host_cell_index[row] = remap_kept_host(black_holes.host_cell_index[source]);
      destination->subgrid_mass_code[row] = black_holes.subgrid_mass_code[source];
      destination->accretion_rate_code[row] = black_holes.accretion_rate_code[source];
      destination->feedback_energy_code[row] = black_holes.feedback_energy_code[source];
      destination->eddington_ratio[row] = black_holes.eddington_ratio[source];
      destination->cumulative_accreted_mass_code[row] = black_holes.cumulative_accreted_mass_code[source];
      destination->cumulative_feedback_energy_code[row] = black_holes.cumulative_feedback_energy_code[source];
      destination->duty_cycle_active_time_code[row] = black_holes.duty_cycle_active_time_code[source];
      destination->duty_cycle_total_time_code[row] = black_holes.duty_cycle_total_time_code[source];
    }
    std::size_t row = kept_rows.size();
    for (std::size_t inbound_index = 0; inbound_index < commit.inbound_records.size(); ++inbound_index) {
      const auto& inbound = commit.inbound_records[inbound_index];
      if (!inbound.has_black_hole_fields) {
        continue;
      }
      destination->particle_index[row] = checkedIntegralNarrow<std::uint32_t>(
          checkedSizeAdd(kept_count, inbound_index, "commitParticleMigration black-hole particle index"),
          "commitParticleMigration black-hole particle index");
      destination->host_cell_index[row] = resolve_inbound_host(inbound.black_hole_fields.host_gas_cell_id);
      destination->subgrid_mass_code[row] = inbound.black_hole_fields.subgrid_mass_code;
      destination->accretion_rate_code[row] = inbound.black_hole_fields.accretion_rate_code;
      destination->feedback_energy_code[row] = inbound.black_hole_fields.feedback_energy_code;
      destination->eddington_ratio[row] = inbound.black_hole_fields.eddington_ratio;
      destination->cumulative_accreted_mass_code[row] = inbound.black_hole_fields.cumulative_accreted_mass_code;
      destination->cumulative_feedback_energy_code[row] =
          inbound.black_hole_fields.cumulative_feedback_energy_code;
      destination->duty_cycle_active_time_code[row] = inbound.black_hole_fields.duty_cycle_active_time_code;
      destination->duty_cycle_total_time_code[row] = inbound.black_hole_fields.duty_cycle_total_time_code;
      ++row;
    }
  };

  auto rebuildTracerSidecar = [&](TracerParticleSidecar* destination) {
    std::vector<std::uint32_t> kept_rows;
    for (std::size_t row = 0; row < tracers.size(); ++row) {
      const auto old_particle = tracers.particle_index[row];
      if (old_particle >= remove_mask.size()) {
        throw std::runtime_error("commitParticleMigration: stale tracer sidecar index");
      }
      if (remove_mask[old_particle] == 0U) {
        kept_rows.push_back(checkedLocalParticleRow(
            row, "commitParticleMigration sidecar row"));
      }
    }
    const std::size_t inbound_count = static_cast<std::size_t>(std::count_if(
        commit.inbound_records.begin(), commit.inbound_records.end(),
        [](const ParticleMigrationRecord& record) { return record.has_tracer_fields; }));
    destination->resize(checkedSizeAdd(kept_rows.size(), inbound_count, "commitParticleMigration tracer rows"));
    for (std::size_t row = 0; row < kept_rows.size(); ++row) {
      const std::size_t source = kept_rows[row];
      const auto old_particle = tracers.particle_index[source];
      destination->particle_index[row] = old_to_new[old_particle];
      destination->parent_particle_id[row] = tracers.parent_particle_id[source];
      destination->injection_step[row] = tracers.injection_step[source];
      destination->host_cell_index[row] = remap_kept_host(tracers.host_cell_index[source]);
      destination->mass_fraction_of_host[row] = tracers.mass_fraction_of_host[source];
      destination->last_host_mass_code[row] = tracers.last_host_mass_code[source];
      destination->cumulative_exchanged_mass_code[row] = tracers.cumulative_exchanged_mass_code[source];
    }
    std::size_t row = kept_rows.size();
    for (std::size_t inbound_index = 0; inbound_index < commit.inbound_records.size(); ++inbound_index) {
      const auto& inbound = commit.inbound_records[inbound_index];
      if (!inbound.has_tracer_fields) {
        continue;
      }
      destination->particle_index[row] = checkedIntegralNarrow<std::uint32_t>(
          checkedSizeAdd(kept_count, inbound_index, "commitParticleMigration tracer particle index"),
          "commitParticleMigration tracer particle index");
      destination->parent_particle_id[row] = inbound.tracer_fields.parent_particle_id;
      destination->injection_step[row] = inbound.tracer_fields.injection_step;
      destination->host_cell_index[row] = resolve_inbound_host(inbound.tracer_fields.host_gas_cell_id);
      destination->mass_fraction_of_host[row] = inbound.tracer_fields.mass_fraction_of_host;
      destination->last_host_mass_code[row] = inbound.tracer_fields.last_host_mass_code;
      destination->cumulative_exchanged_mass_code[row] = inbound.tracer_fields.cumulative_exchanged_mass_code;
      ++row;
    }
  };

  StarParticleSidecar rebuilt_star;
  BlackHoleParticleSidecar rebuilt_black_holes;
  TracerParticleSidecar rebuilt_tracers;
  rebuildStarSidecar(&rebuilt_star);
  rebuildBlackHoleSidecar(&rebuilt_black_holes);
  rebuildTracerSidecar(&rebuilt_tracers);
  auto module_requires_final_particle = [&](const ModuleSidecarBlock& block, std::size_t final_particle) {
    ParticleMigrationRecord synthetic;
    synthetic.particle_id = new_sidecar.particle_id[final_particle];
    synthetic.species_tag = new_sidecar.species_tag[final_particle];
    synthetic.particle_flags = new_sidecar.particle_flags[final_particle];
    if (synthetic.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kGas)) {
      for (std::size_t row = 0; row < rebuilt_gas_cells.size(); ++row) {
        if (rebuilt_gas_cells.parent_particle_id[row] == synthetic.particle_id) {
          synthetic.has_gas_cell_fields = true;
          synthetic.gas_cell_fields.parent_particle_id = synthetic.particle_id;
          synthetic.gas_cell_fields.gas_cell_id = rebuilt_gas_cells.gas_cell_id[row];
          synthetic.gas_cell_fields.density_code = rebuilt_gas_cells.density_code[row];
          break;
        }
      }
    } else if (synthetic.species_tag == static_cast<std::uint32_t>(ParticleSpecies::kBlackHole)) {
      for (std::size_t row = 0; row < rebuilt_black_holes.size(); ++row) {
        if (rebuilt_black_holes.particle_index[row] == final_particle) {
          synthetic.has_black_hole_fields = true;
          synthetic.black_hole_fields.accretion_rate_code = rebuilt_black_holes.accretion_rate_code[row];
          break;
        }
      }
    }
    return moduleRequiresRecord(block, synthetic, "commitParticleMigration");
  };

  ModuleSidecarRegistry rebuilt_module_sidecars;
  std::unordered_set<std::string> rebuilt_module_names;
  auto append_particle_indexed_module_rows = [&](const ModuleSidecarBlock& source_block, ModuleSidecarBlock* destination) {
    destination->module_name = source_block.module_name;
    destination->schema_version = source_block.schema_version;
    destination->particle_indexed = true;
    destination->row_stride_bytes = source_block.row_stride_bytes;
    destination->required_species_mask = source_block.required_species_mask;
    destination->requirement = source_block.requirement;
    destination->payload.clear();
    destination->particle_id_by_row.clear();

    const auto inbound_module_it = inbound_module_payloads_by_module.find(source_block.module_name);
    // One hashed id -> first row index per block (was a linear scan per row).
    std::unordered_map<std::uint64_t, std::size_t> source_row_by_particle_id;
    source_row_by_particle_id.reserve(source_block.particle_id_by_row.size());
    for (std::size_t row = 0; row < source_block.particle_id_by_row.size(); ++row) {
      source_row_by_particle_id.emplace(source_block.particle_id_by_row[row], row);
    }
    for (std::size_t final_particle = 0; final_particle < final_count; ++final_particle) {
      const std::uint64_t particle_id = new_sidecar.particle_id[final_particle];
      if (inbound_module_it != inbound_module_payloads_by_module.end()) {
        const auto payload_it = inbound_module_it->second.find(particle_id);
        if (payload_it != inbound_module_it->second.end()) {
          appendModuleRowPayload(destination, particle_id, payload_it->second->payload);
          continue;
        }
      }
      const auto source_row = source_row_by_particle_id.find(particle_id);
      if (source_row != source_row_by_particle_id.end()) {
        appendModuleRowPayload(destination, particle_id, source_block.rowPayload(source_row->second));
        continue;
      }
      if (module_requires_final_particle(source_block, final_particle)) {
        throw std::invalid_argument(
            "commitParticleMigration: required module sidecar row is missing after particle migration");
      }
    }
  };

  std::vector<const ModuleSidecarBlock*> source_blocks = sidecars.blocksSortedByName();
  for (const ModuleSidecarBlock& replacement : commit.replaced_module_blocks) {
    const auto at = std::find_if(source_blocks.begin(), source_blocks.end(), [&](const ModuleSidecarBlock* block) {
      return block->module_name == replacement.module_name;
    });
    if (at != source_blocks.end()) {
      *at = &replacement;
    } else {
      source_blocks.push_back(&replacement);
    }
  }
  for (const ModuleSidecarBlock* block : source_blocks) {
    if (!block->isParticleIndexed()) {
      rebuilt_module_sidecars.upsert(*block);
      rebuilt_module_names.insert(block->module_name);
      continue;
    }
    ModuleSidecarBlock rebuilt_block;
    append_particle_indexed_module_rows(*block, &rebuilt_block);
    rebuilt_module_sidecars.upsert(std::move(rebuilt_block));
    rebuilt_module_names.insert(block->module_name);
  }

  for (const auto& [module_name, payloads_by_particle] : inbound_module_payloads_by_module) {
    if (rebuilt_module_names.contains(module_name)) {
      continue;
    }
    if (payloads_by_particle.empty()) {
      continue;
    }
    const ModuleParticleSidecarPayload* prototype = payloads_by_particle.begin()->second;
    ModuleSidecarBlock rebuilt_block;
    rebuilt_block.module_name = module_name;
    rebuilt_block.schema_version = prototype->schema_version;
    rebuilt_block.particle_indexed = true;
    rebuilt_block.row_stride_bytes = prototype->row_stride_bytes;
    rebuilt_block.required_species_mask = prototype->required_species_mask;
    rebuilt_block.requirement = prototype->requirement;
    for (const auto& [particle_id, payload] : payloads_by_particle) {
      if (payload->schema_version != rebuilt_block.schema_version ||
          payload->row_stride_bytes != rebuilt_block.row_stride_bytes ||
          payload->required_species_mask != rebuilt_block.required_species_mask ||
          payload->requirement.kind != rebuilt_block.requirement.kind ||
          payload->requirement.species_mask != rebuilt_block.requirement.species_mask ||
          payload->requirement.particle_flags_mask != rebuilt_block.requirement.particle_flags_mask ||
          payload->requirement.threshold_code != rebuilt_block.requirement.threshold_code) {
        throw std::invalid_argument("commitParticleMigration: inbound module sidecar payloads disagree on schema, stride, or required coverage");
      }
    }
    for (std::size_t final_particle = 0; final_particle < final_count; ++final_particle) {
      const std::uint64_t particle_id = new_sidecar.particle_id[final_particle];
      const auto payload_it = payloads_by_particle.find(particle_id);
      if (payload_it != payloads_by_particle.end()) {
        appendModuleRowPayload(&rebuilt_block, particle_id, payload_it->second->payload);
        continue;
      }
      if (module_requires_final_particle(rebuilt_block, final_particle)) {
        throw std::invalid_argument(
            "commitParticleMigration: required inbound module sidecar row is missing after particle migration");
      }
    }
    rebuilt_module_sidecars.upsert(std::move(rebuilt_block));
    rebuilt_module_names.insert(module_name);
  }

  if (prepared != nullptr) {
    for (const auto tag : new_sidecar.species_tag) {
      if (!isValidParticleSpeciesTag(tag)) {
        throw std::invalid_argument("commitParticleMigration: invalid species tag in rebuilt sidecar");
      }
      ++prepared->count_by_species[tag];
    }
    prepared->particle_species_index.rebuild(new_sidecar);
    prepared->particles = std::move(new_particles);
    prepared->particle_sidecar = std::move(new_sidecar);
    prepared->star_particles = std::move(rebuilt_star);
    prepared->black_holes = std::move(rebuilt_black_holes);
    prepared->tracers = std::move(rebuilt_tracers);
    prepared->sidecars = std::move(rebuilt_module_sidecars);
    prepared->advance_particle_generations = commit.advance_particle_generations;
    return;
  }

  particles = std::move(new_particles);
  particle_sidecar = std::move(new_sidecar);
  if (rebuild_gas_state) {
    cells = std::move(rebuilt_cells);
    gas_cells = std::move(rebuilt_gas_cells);
    gas_composition = std::move(rebuilt_composition);
    replaceGasCellIdentityRecords(gasIdentityRecordsFromSidecars(cells, gas_cells, patches));
  }
  star_particles = std::move(rebuilt_star);
  black_holes = std::move(rebuilt_black_holes);
  tracers = std::move(rebuilt_tracers);
  sidecars = std::move(rebuilt_module_sidecars);

  species.count_by_species.fill(0);
  for (const auto tag : particle_sidecar.species_tag) {
    if (!isValidParticleSpeciesTag(tag)) {
      throw std::invalid_argument("commitParticleMigration: invalid species tag in rebuilt sidecar");
    }
    ++species.count_by_species[tag];
  }
  rebuildSpeciesIndex();
  if (commit.advance_particle_generations) {
    bumpParticleIdentityGeneration();
  }
  m_particle_identity_validation_certificate = ParticleIdentityValidationCertificate{
      .identity_generation = m_particle_identity_generation,
      .particle_count = particle_sidecar.particle_id.size(),
      .local_uniqueness_proven = true,
      .nonzero_ids_proven = true,
  };
  if (commit.advance_particle_generations) {
    bumpParticleIndexGeneration();
  }
}

std::vector<GasCellMigrationRecord> SimulationState::packGasCellMigrationRecords(
    std::span<const std::uint32_t> local_cell_rows,
    std::uint64_t ghost_hydro_epoch) const {
  this->requireGasCellIdentityMapCoversDenseRows("packGasCellMigrationRecords");
  std::vector<GasCellMigrationRecord> records;
  records.reserve(local_cell_rows.size());
  for (const std::uint32_t row : local_cell_rows) {
    const GasCellMigrationFields fields =
        gasCellFieldsFromLocalRow(*this, row, ghost_hydro_epoch, "packGasCellMigrationRecords");
    std::uint32_t owner_rank = 0U;
    if (fields.patch_index < patches.owning_rank.size()) {
      owner_rank = patches.owning_rank[fields.patch_index];
    }
    records.push_back(GasCellMigrationRecord{
        .owning_rank = owner_rank,
        .fields = fields,
    });
  }
  return records;
}

void SimulationState::commitGasCellMigration(const GasCellMigrationCommit& commit) {
  if (commit.world_rank < 0) {
    throw std::invalid_argument("commitGasCellMigration: world_rank must be non-negative");
  }
  this->requireGasCellIdentityMapCoversDenseRows("commitGasCellMigration");

  std::vector<std::uint8_t> remove_mask(cells.size(), 0U);
  const auto mark_remove = [&](std::uint32_t row, std::string_view label) {
    if (row >= cells.size()) {
      throw std::out_of_range(std::string(label) + ": local gas-cell row is out of range");
    }
    if (remove_mask[row] != 0U) {
      throw std::invalid_argument(std::string(label) + ": duplicate gas-cell row removal");
    }
    remove_mask[row] = 1U;
  };

  for (const std::uint32_t row : commit.outbound_local_cell_rows) {
    mark_remove(row, "commitGasCellMigration outbound");
  }
  for (const GasCellStaleGhostRecord& stale : commit.stale_local_ghost_records) {
    if (stale.gas_cell_identity_generation != commit.expected_gas_cell_identity_generation ||
        stale.ghost_hydro_epoch != commit.expected_ghost_hydro_epoch) {
      throw std::invalid_argument("commitGasCellMigration: stale ghost generation or hydro epoch mismatch");
    }
    if (stale.local_cell_row >= cells.size()) {
      throw std::out_of_range("commitGasCellMigration: stale ghost local row is out of range");
    }
    const auto* identity = gas_cell_identity.findByLocalRow(stale.local_cell_row);
    if (identity == nullptr || identity->gas_cell_id != stale.gas_cell_id) {
      throw std::invalid_argument("commitGasCellMigration: stale ghost gas_cell_id does not match local row");
    }
    mark_remove(stale.local_cell_row, "commitGasCellMigration stale ghost");
  }

  std::size_t removed_count = 0U;
  for (const std::uint8_t removed : remove_mask) {
    removed_count += removed != 0U ? 1U : 0U;
  }
  const std::size_t kept_count = cells.size() - removed_count;
  const std::size_t final_count = checkedLocalCountAdd(
      kept_count,
      commit.inbound_records.size(),
      kMaxLocalCellCount,
      "gas-cell",
      "commitGasCellMigration final cell count");

  std::unordered_set<std::uint64_t> final_gas_cell_ids;
  final_gas_cell_ids.reserve(final_count);
  std::vector<std::uint32_t> old_cell_to_new(cells.size(), kInvalidGasCellRow);
  CellSoa rebuilt_cells;
  GasCellSidecar rebuilt_gas_cells;
  rebuilt_cells.resize(final_count);
  rebuilt_gas_cells.resize(final_count);
  GasCompositionSidecar rebuilt_composition = gas_composition.emptyLike(final_count);
  std::size_t active_sparse_rows = 0U;
  if (gas_composition.sparseStorageEnabled()) {
    for (std::size_t row = 0; row < cells.size(); ++row) {
      if (remove_mask[row] == 0U && gas_composition.hasExplicitSparseRow(row)) {
        ++active_sparse_rows;
      }
    }
    for (const auto& inbound : commit.inbound_records) {
      active_sparse_rows += migrationPayloadHasExplicitSparseRow(
          inbound.fields, rebuilt_composition) ? 1U : 0U;
    }
  }
  prepareAdmittedSparseCompositionCandidate(
      rebuilt_composition, active_sparse_rows,
      "gas_cell_migration.adaptive_chemistry_rows");

  std::size_t write_row = 0U;
  for (std::uint32_t row = 0; row < cells.size(); ++row) {
    if (remove_mask[row] != 0U) {
      continue;
    }
    GasCellMigrationFields fields = gasCellFieldsFromLocalRow(*this, row, 0U, "commitGasCellMigration");
    const std::uint32_t destination_row = checkedLocalCellRow(
        write_row, "commitGasCellMigration kept destination row");
    fields.destination_local_cell_row = destination_row;
    old_cell_to_new[row] = destination_row;
    if (!final_gas_cell_ids.insert(fields.gas_cell_id).second) {
      throw std::invalid_argument("commitGasCellMigration: duplicate kept gas_cell_id");
    }
    writeGasCellFieldsToRow(fields, destination_row, rebuilt_cells, rebuilt_gas_cells, rebuilt_composition);
    ++write_row;
  }
  for (const GasCellMigrationRecord& inbound : commit.inbound_records) {
    if (inbound.owning_rank != static_cast<std::uint32_t>(commit.world_rank)) {
      throw std::invalid_argument("commitGasCellMigration: inbound gas-cell owner rank does not match commit rank");
    }
    requireValidGasCellMigrationFields(inbound.fields, "commitGasCellMigration");
    GasCellMigrationFields fields = inbound.fields;
    const std::uint32_t destination_row = checkedLocalCellRow(
        write_row, "commitGasCellMigration inbound destination row");
    fields.destination_local_cell_row = destination_row;
    if (!final_gas_cell_ids.insert(fields.gas_cell_id).second) {
      throw std::invalid_argument("commitGasCellMigration: inbound gas_cell_id duplicates local gas-cell state");
    }
    writeGasCellFieldsToRow(fields, destination_row, rebuilt_cells, rebuilt_gas_cells, rebuilt_composition);
    ++write_row;
  }
  if (write_row != final_count) {
    throw std::runtime_error("commitGasCellMigration: prepared cell count does not match preflight final count");
  }

  const auto remap_host_cell = [&](std::uint32_t old_cell_index) {
    if (old_cell_index == kInvalidGasCellRow) {
      return kInvalidGasCellRow;
    }
    if (old_cell_index >= old_cell_to_new.size()) {
      throw std::runtime_error("commitGasCellMigration: sidecar host_cell_index is outside old CellSoa");
    }
    const std::uint32_t new_cell_index = old_cell_to_new[old_cell_index];
    if (new_cell_index == kInvalidGasCellRow) {
      throw std::runtime_error("commitGasCellMigration: sidecar host gas cell was removed during migration");
    }
    return new_cell_index;
  };
  auto rebuilt_black_hole_hosts = black_holes.host_cell_index;
  auto rebuilt_tracer_hosts = tracers.host_cell_index;
  for (std::size_t row = 0; row < rebuilt_black_hole_hosts.size(); ++row) {
    rebuilt_black_hole_hosts[row] = remap_host_cell(rebuilt_black_hole_hosts[row]);
  }
  for (std::size_t row = 0; row < rebuilt_tracer_hosts.size(); ++row) {
    rebuilt_tracer_hosts[row] = remap_host_cell(rebuilt_tracer_hosts[row]);
  }

  auto rebuilt_identity_records = gasIdentityRecordsFromSidecars(rebuilt_cells, rebuilt_gas_cells, patches);
  if (gas_cell_identity.generation() == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("commitGasCellMigration: gas-cell identity generation overflow");
  }
  GasCellIdentityMap rebuilt_identity;
  rebuilt_identity.assignWithGeneration(
      std::move(rebuilt_identity_records), gas_cell_identity.generation() + 1U);

  cells = std::move(rebuilt_cells);
  gas_cells = std::move(rebuilt_gas_cells);
  gas_composition = std::move(rebuilt_composition);
  black_holes.host_cell_index = std::move(rebuilt_black_hole_hosts);
  tracers.host_cell_index = std::move(rebuilt_tracer_hosts);
  gas_cell_identity = std::move(rebuilt_identity);
  bumpCellIndexGeneration();
}

std::vector<AmrPatchMigrationRecord> SimulationState::packAmrPatchMigrationRecords(
    std::span<const std::uint32_t> local_patch_indices,
    std::uint64_t ghost_hydro_epoch) const {
  if (!patches.isConsistent()) {
    throw std::runtime_error("packAmrPatchMigrationRecords: PatchSoa is inconsistent");
  }
  this->requireGasCellIdentityMapCoversDenseRows("packAmrPatchMigrationRecords");

  std::vector<AmrPatchMigrationRecord> records;
  records.reserve(local_patch_indices.size());
  for (const std::uint32_t patch_index : local_patch_indices) {
    if (patch_index >= patches.size()) {
      throw std::out_of_range("packAmrPatchMigrationRecords: local patch index is out of range");
    }
    const std::uint32_t first_cell = patches.first_cell[patch_index];
    const std::uint32_t cell_count = patches.cell_count[patch_index];
    if (static_cast<std::uint64_t>(first_cell) + static_cast<std::uint64_t>(cell_count) > cells.size()) {
      throw std::runtime_error("packAmrPatchMigrationRecords: patch cell range is outside CellSoa");
    }

    AmrPatchMigrationRecord record;
    record.patch = patchFieldsFromLocalRow(*this, patch_index, "packAmrPatchMigrationRecords");
    record.gas_cell_records.reserve(cell_count);
    for (std::uint32_t offset = 0; offset < cell_count; ++offset) {
      const std::uint32_t cell_row = first_cell + offset;
      GasCellMigrationFields fields =
          gasCellFieldsFromLocalRow(*this, cell_row, ghost_hydro_epoch, "packAmrPatchMigrationRecords");
      fields.patch_index = 0U;
      fields.owning_patch_id = record.patch.patch_id;
      fields.destination_local_cell_row = offset;
      record.gas_cell_records.push_back(GasCellMigrationRecord{
          .owning_rank = record.patch.owning_rank,
          .fields = fields,
      });
    }
    if (record.gas_cell_records.size() != record.patch.cell_count) {
      throw std::runtime_error("packAmrPatchMigrationRecords: patch payload did not cover every gas-cell row");
    }
    for (const PendingFluxRegisterRecord& pending : pending_flux_registers.records()) {
      if (pending.coarse_patch_id == record.patch.patch_id) {
        record.pending_flux_register_records.push_back(pending);
      }
    }
    for (const AmrTemporalBoundaryHistoryRecord& history :
         amr_temporal_boundary_history.records()) {
      if (history.patch_id == record.patch.patch_id) {
        record.temporal_boundary_history_records.push_back(history);
      }
    }
    // Pass 06: authoritative magnetic face payload of the patch.
    if (!magnetic_faces.empty()) {
      bool found = false;
      for (const MagneticFacePatchRecord& magnetic : magnetic_faces.patches) {
        if (magnetic.patch_id != record.patch.patch_id) {
          continue;
        }
        const auto count = [](std::uint64_t a, std::uint64_t b, std::uint64_t c) {
          return checkedIntegralNarrow<std::size_t>(a * b * c, "packAmrPatchMigrationRecords face count");
        };
        const std::size_t fx = count(magnetic.nx + 1U, magnetic.ny, magnetic.nz);
        const std::size_t fy = count(magnetic.nx, magnetic.ny + 1U, magnetic.nz);
        const std::size_t fz = count(magnetic.nx, magnetic.ny, magnetic.nz + 1U);
        if (magnetic.flux_x_offset + fx > magnetic_faces.face_flux_x_comoving.size() ||
            magnetic.flux_y_offset + fy > magnetic_faces.face_flux_y_comoving.size() ||
            magnetic.flux_z_offset + fz > magnetic_faces.face_flux_z_comoving.size()) {
          throw std::runtime_error("packAmrPatchMigrationRecords: magnetic record exceeds its face lanes");
        }
        record.has_magnetic_faces = true;
        record.magnetic_record = magnetic;
        record.magnetic_coefficient_table_sha256 = magnetic_faces.coefficient_table_sha256;
        const auto slice = [](const AlignedVector<double>& lane, std::uint64_t offset, std::size_t n) {
          return std::vector<double>(lane.begin() + static_cast<std::ptrdiff_t>(offset),
                                     lane.begin() + static_cast<std::ptrdiff_t>(offset + n));
        };
        record.magnetic_flux_x_comoving = slice(magnetic_faces.face_flux_x_comoving, magnetic.flux_x_offset, fx);
        record.magnetic_flux_y_comoving = slice(magnetic_faces.face_flux_y_comoving, magnetic.flux_y_offset, fy);
        record.magnetic_flux_z_comoving = slice(magnetic_faces.face_flux_z_comoving, magnetic.flux_z_offset, fz);
        found = true;
        break;
      }
      if (!found && record.patch.cell_count != 0U) {
        throw std::runtime_error(
            "packAmrPatchMigrationRecords: magnetized state has no face record for a migrating patch");
      }
    }
    // Continuation (F03/I03): authoritative radiation moments of the patch.
    if (radiation.initialized() && !radiation.empty()) {
      bool found = false;
      for (const RadiationPatchRecord& rr : radiation.patches) {
        if (rr.patch_id != record.patch.patch_id) continue;
        const std::size_t n = checkedIntegralNarrow<std::size_t>(
            static_cast<std::uint64_t>(rr.nx) * rr.ny * rr.nz * radiation.group_count, "radiation migration values");
        if (rr.value_offset + n > radiation.energy_density_comoving.size()) {
          throw std::runtime_error("packAmrPatchMigrationRecords: radiation record exceeds its lanes");
        }
        const auto slice = [&](const AlignedVector<double>& lane) {
          return std::vector<double>(lane.begin() + static_cast<std::ptrdiff_t>(rr.value_offset),
                                     lane.begin() + static_cast<std::ptrdiff_t>(rr.value_offset + n));
        };
        record.has_radiation = true;
        record.radiation_record = rr;
        record.radiation_spectral_sha256 = radiation.spectral_definition_sha256;
        record.radiation_group_count = radiation.group_count;
        record.radiation_scale_factor = radiation.scale_factor;
        record.radiation_energy_comoving = slice(radiation.energy_density_comoving);
        record.radiation_flux_x_comoving = slice(radiation.flux_x_comoving);
        record.radiation_flux_y_comoving = slice(radiation.flux_y_comoving);
        record.radiation_flux_z_comoving = slice(radiation.flux_z_comoving);
        if (!radiation.species_remainder_mass_code.empty()) {
          const auto first = radiation.species_remainder_mass_code.begin() +
              static_cast<std::ptrdiff_t>(radiation.speciesRemainderOffset(rr));
          record.radiation_species_remainder_mass_code.assign(
              first, first + static_cast<std::ptrdiff_t>(n / radiation.group_count *
                                                         RadiationMomentSoa::k_species_remainder_count));
        }
        found = true;
        break;
      }
      if (!found && record.patch.cell_count != 0U) {
        throw std::runtime_error("packAmrPatchMigrationRecords: radiation state has no record for a migrating patch");
      }
    }
    records.push_back(std::move(record));
  }
  return records;
}

// Pass 20B (R20-06): the single implementation of the AMR patch migration
// commit. Every destination lane is allocated once from the inbound shapes;
// kept patches are copied row by row and inbound payloads are written in
// place (see amr_patch_migration_builder.hpp).
struct AmrPatchMigrationBuilder::Impl {
  struct Slot {
    AmrPatchInboundShape shape{};
    AmrPatchMigrationFields fields{};
    std::uint32_t patch_row = 0U;
    std::uint32_t first_cell = 0U;
    std::uint32_t cells_written = 0U;
    std::uint32_t sparse_written = 0U;
    bool begun = false;
    bool finished = false;
    bool magnetic_begun = false;
    MagneticFacePatchRecord magnetic{};
    std::array<std::size_t, 3> face_count{};
    std::array<std::size_t, 3> face_written{};
    bool radiation_begun = false;
    RadiationPatchRecord radiation{};
    std::size_t radiation_count = 0U;
    std::array<std::size_t, 5> radiation_written{};  // four moment lanes, then the remainder
    std::vector<PendingFluxRegisterRecord> pending;
    std::vector<AmrTemporalBoundaryHistoryRecord> history;
  };

  SimulationState& state;
  const AmrPatchMigrationCommit& removal;
  std::vector<std::uint8_t> remove_patch;
  std::vector<std::uint8_t> remove_cell;
  std::unordered_set<std::uint64_t> kept_patch_ids;
  std::vector<std::uint32_t> departing_particles;  // sorted
  std::vector<Slot> slots;
  PatchSoa patches;
  CellSoa cells;
  GasCellSidecar gas_cells;
  GasCompositionSidecar composition;
  MagneticFaceSoa magnetic{};
  RadiationMomentSoa radiation{};
  bool magnetized = false;
  bool radiative = false;
  bool published = false;

  Impl(SimulationState& state_in, const AmrPatchMigrationCommit& removal_in)
      : state(state_in), removal(removal_in) {}

  [[nodiscard]] Slot& slot(std::size_t index, const char* operation) {
    if (index >= slots.size()) {
      throw std::out_of_range(std::string("AmrPatchMigrationBuilder: slot out of range in ") + operation);
    }
    Slot& s = slots[index];
    if (s.finished) {
      throw std::logic_error(std::string("AmrPatchMigrationBuilder: finished slot written by ") + operation);
    }
    return s;
  }
  [[nodiscard]] Slot& begunSlot(std::size_t index, const char* operation) {
    Slot& s = slot(index, operation);
    if (!s.begun) {
      throw std::logic_error(std::string("AmrPatchMigrationBuilder: slot not begun before ") + operation);
    }
    return s;
  }
  [[nodiscard]] static std::array<std::size_t, 3> faceCounts(const AmrPatchInboundShape& shape) {
    const auto mul = [](std::uint64_t a, std::uint64_t b, std::uint64_t c) {
      return checkedIntegralNarrow<std::size_t>(
          checkedMemoryBytesMultiply(checkedMemoryBytesMultiply(a, b, "magnetic faces"), c, "magnetic faces"),
          "magnetic face count");
    };
    const std::uint64_t nx = shape.cell_dims[0];
    const std::uint64_t ny = shape.cell_dims[1];
    const std::uint64_t nz = shape.cell_dims[2];
    return {mul(nx + 1U, ny, nz), mul(nx, ny + 1U, nz), mul(nx, ny, nz + 1U)};
  }
};

AmrPatchMigrationBuilder::AmrPatchMigrationBuilder(SimulationState& state,
                                                   const AmrPatchMigrationCommit& removal,
                                                   std::span<const AmrPatchInboundShape> inbound)
    : m_impl(std::make_unique<Impl>(state, removal)) {
  Impl& impl = *m_impl;
  const AmrPatchMigrationCommit& commit = removal;
  if (commit.world_rank < 0) {
    throw std::invalid_argument("commitAmrPatchMigration: world_rank must be non-negative");
  }
  if (!state.patches.isConsistent()) {
    throw std::runtime_error("commitAmrPatchMigration: PatchSoa is inconsistent");
  }
  state.requireGasCellIdentityMapCoversDenseRows("commitAmrPatchMigration");
  impl.departing_particles = commit.departing_particle_indices;
  std::sort(impl.departing_particles.begin(), impl.departing_particles.end());
  if (std::adjacent_find(impl.departing_particles.begin(), impl.departing_particles.end()) !=
      impl.departing_particles.end()) {
    throw std::invalid_argument("commitAmrPatchMigration: duplicate departing particle index");
  }
  if (!impl.departing_particles.empty() && impl.departing_particles.back() >= state.particles.size()) {
    throw std::out_of_range("commitAmrPatchMigration: departing particle index is out of range");
  }

  const PatchSoa& patches = state.patches;
  const CellSoa& cells = state.cells;
  impl.remove_patch.assign(patches.size(), 0U);
  for (const std::uint32_t patch_index : commit.outbound_local_patch_indices) {
    if (patch_index >= patches.size()) {
      throw std::out_of_range("commitAmrPatchMigration: outbound patch index is out of range");
    }
    if (impl.remove_patch[patch_index] != 0U) {
      throw std::invalid_argument("commitAmrPatchMigration: duplicate outbound patch index");
    }
    if (patches.owning_rank[patch_index] != static_cast<std::uint32_t>(commit.world_rank)) {
      throw std::invalid_argument("commitAmrPatchMigration: outbound patch is not owned by committing rank");
    }
    impl.remove_patch[patch_index] = 1U;
  }
  for (const std::uint32_t patch_index : commit.stale_local_ghost_patch_indices) {
    if (patch_index >= patches.size()) {
      throw std::out_of_range("commitAmrPatchMigration: stale ghost patch index is out of range");
    }
    if (impl.remove_patch[patch_index] != 0U) {
      throw std::invalid_argument("commitAmrPatchMigration: duplicate patch removal");
    }
    if (patches.owning_rank[patch_index] == static_cast<std::uint32_t>(commit.world_rank)) {
      throw std::invalid_argument("commitAmrPatchMigration: stale ghost patch is owned by committing rank");
    }
    impl.remove_patch[patch_index] = 1U;
  }

  impl.remove_cell.assign(cells.size(), 0U);
  for (std::uint32_t cell_row = 0; cell_row < cells.size(); ++cell_row) {
    const std::uint32_t patch_index = cells.patch_index[cell_row];
    if (patch_index >= patches.size()) {
      throw std::runtime_error("commitAmrPatchMigration: cell patch_index is outside PatchSoa");
    }
    if (impl.remove_patch[patch_index] != 0U) {
      impl.remove_cell[cell_row] = 1U;
    }
  }

  for (const GasCellStaleGhostRecord& stale : commit.stale_local_ghost_records) {
    if (stale.gas_cell_identity_generation != commit.expected_gas_cell_identity_generation ||
        stale.ghost_hydro_epoch != commit.expected_ghost_hydro_epoch) {
      throw std::invalid_argument("commitAmrPatchMigration: stale gas ghost generation or hydro epoch mismatch");
    }
    if (stale.local_cell_row >= cells.size()) {
      throw std::out_of_range("commitAmrPatchMigration: stale gas ghost local row is out of range");
    }
    const auto* identity = state.gas_cell_identity.findByLocalRow(stale.local_cell_row);
    if (identity == nullptr || identity->gas_cell_id != stale.gas_cell_id) {
      throw std::invalid_argument("commitAmrPatchMigration: stale gas ghost gas_cell_id does not match local row");
    }
    if (impl.remove_cell[stale.local_cell_row] != 0U) {
      throw std::invalid_argument("commitAmrPatchMigration: duplicate gas-cell removal");
    }
    impl.remove_cell[stale.local_cell_row] = 1U;
  }

  impl.kept_patch_ids.reserve(patches.size());
  for (std::uint32_t patch_index = 0; patch_index < patches.size(); ++patch_index) {
    if (impl.remove_patch[patch_index] != 0U) {
      continue;
    }
    if (!impl.kept_patch_ids.insert(patches.patch_id[patch_index]).second) {
      throw std::invalid_argument("commitAmrPatchMigration: kept patches contain duplicate patch_id");
    }
  }
  std::unordered_set<std::uint64_t> final_patch_ids = impl.kept_patch_ids;
  final_patch_ids.reserve(checkedSizeAdd(patches.size(), inbound.size(), "commitAmrPatchMigration patch-id reserve"));
  for (const AmrPatchInboundShape& shape : inbound) {
    if (shape.patch_id == 0U) {
      throw std::invalid_argument("commitAmrPatchMigration: patch_id must be nonzero");
    }
    if (shape.cell_count == 0U) {
      throw std::invalid_argument("commitAmrPatchMigration: patch cell_count must be nonzero");
    }
    if (!final_patch_ids.insert(shape.patch_id).second) {
      throw std::invalid_argument("commitAmrPatchMigration: inbound patch_id duplicates local patch state");
    }
  }

  // Run-wide magnetic identity, never local occupancy (pass 09, M08-04).
  const AmrMagneticMigrationIdentity& identity = commit.magnetic_identity;
  const bool any_inbound_magnetic =
      std::any_of(inbound.begin(), inbound.end(),
                  [](const AmrPatchInboundShape& s) { return s.has_magnetic_faces; });
  if (!identity.specified && !inbound.empty() && (!state.magnetic_faces.empty() || any_inbound_magnetic)) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound patches of a magnetized run require the run-wide magnetic "
        "migration identity");
  }
  const bool removal_only_magnetized = !identity.specified && !state.magnetic_faces.empty();
  impl.magnetized = (identity.specified && identity.enabled) || removal_only_magnetized;
  if (identity.specified && !identity.enabled && (!state.magnetic_faces.empty() || any_inbound_magnetic)) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: magnetic payload or state in a run whose MHD module is disabled");
  }
  if (impl.magnetized) {
    if (!removal_only_magnetized &&
        (!(identity.divergence_tolerance >= 0.0) || !std::isfinite(identity.divergence_tolerance) ||
         !std::isfinite(identity.reference_field) || !identity.lattice_generation)) {
      throw std::invalid_argument("commitAmrPatchMigration: incomplete run-wide magnetic identity");
    }
    if (!removal_only_magnetized && !state.magnetic_faces.empty() &&
        state.magnetic_faces.coefficient_table_sha256 != identity.coefficient_table_sha256) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: local magnetic state disagrees with the run-wide provider identity");
    }
    for (const AmrPatchInboundShape& shape : inbound) {
      if (!shape.has_magnetic_faces) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: inbound patch of a magnetized run carries no magnetic payload");
      }
    }
  } else if (any_inbound_magnetic) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: magnetized inbound patch into an unmagnetized state");
  }
  // A05-07: an enabled zero-work rank (initialized, no local records) keeps
  // its spectral identity and may receive its first radiative patch; a rank
  // without RT identity rejects radiative payloads.
  const bool any_inbound_radiation = std::any_of(inbound.begin(), inbound.end(),
      [](const AmrPatchInboundShape& s) { return s.has_radiation; });
  impl.radiative = state.radiation.initialized() || any_inbound_radiation;
  if (impl.radiative) {
    if (!state.radiation.initialized()) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: radiative inbound patch into a state without radiation (spectral "
          "definition unknown)");
    }
    for (const AmrPatchInboundShape& shape : inbound) {
      if (!shape.has_radiation) {
        throw std::invalid_argument("commitAmrPatchMigration: non-radiative inbound patch into a radiative state");
      }
    }
  }

  // Final layout: kept patches in order, then the inbound slots.
  std::size_t total_cell_count = 0U;
  std::size_t kept_patch_count = 0U;
  for (std::uint32_t patch_index = 0; patch_index < patches.size(); ++patch_index) {
    if (impl.remove_patch[patch_index] != 0U) {
      continue;
    }
    const std::uint32_t first_cell = patches.first_cell[patch_index];
    const std::uint32_t cell_count = patches.cell_count[patch_index];
    if (static_cast<std::uint64_t>(first_cell) + static_cast<std::uint64_t>(cell_count) > cells.size()) {
      throw std::runtime_error("commitAmrPatchMigration: kept patch cell range is outside CellSoa");
    }
    std::size_t kept = 0U;
    for (std::uint32_t offset = 0; offset < cell_count; ++offset) {
      kept += impl.remove_cell[first_cell + offset] == 0U ? 1U : 0U;
    }
    (void)checkedLocalPatchCellCount(kept, "commitAmrPatchMigration kept patch cell count");
    if (patches.cell_dim_x[patch_index] != 0U || patches.cell_dim_y[patch_index] != 0U ||
        patches.cell_dim_z[patch_index] != 0U) {
      const std::size_t dims_product = static_cast<std::size_t>(patches.cell_dim_x[patch_index]) *
          static_cast<std::size_t>(patches.cell_dim_y[patch_index]) *
          static_cast<std::size_t>(patches.cell_dim_z[patch_index]);
      if (dims_product != kept) {
        throw std::runtime_error("commitAmrPatchMigration: kept AMR patch lost cells without a descriptor remap");
      }
    }
    total_cell_count = checkedLocalCountAdd(total_cell_count, kept, kMaxLocalCellCount, "gas-cell",
                                            "commitAmrPatchMigration total final cells");
    ++kept_patch_count;
  }
  impl.slots.resize(inbound.size());
  for (std::size_t i = 0; i < inbound.size(); ++i) {
    Impl::Slot& s = impl.slots[i];
    s.shape = inbound[i];
    s.patch_row = checkedLocalPatchRow(kept_patch_count + i, "commitAmrPatchMigration final patch row");
    s.first_cell = checkedLocalCellRow(total_cell_count, "commitAmrPatchMigration final patch first cell");
    total_cell_count = checkedLocalCountAdd(total_cell_count, inbound[i].cell_count, kMaxLocalCellCount,
                                            "gas-cell", "commitAmrPatchMigration total final cells");
  }
  const std::size_t final_patch_count = checkedSizeAdd(
      kept_patch_count, inbound.size(), "commitAmrPatchMigration patch reserve");
  (void)checkedLocalCount(final_patch_count, kMaxLocalPatchCount, "AMR patch",
                          "commitAmrPatchMigration final patches");

  impl.patches.resize(final_patch_count);
  impl.cells.resize(total_cell_count);
  impl.gas_cells.resize(total_cell_count);
  impl.composition = state.gas_composition.emptyLike(total_cell_count);
  if (impl.composition.sparseStorageEnabled()) {
    std::size_t active_sparse_rows = 0U;
    for (std::uint32_t row = 0; row < cells.size(); ++row) {
      if (impl.remove_cell[row] == 0U) {
        active_sparse_rows += state.gas_composition.hasExplicitSparseRow(row) ? 1U : 0U;
      }
    }
    for (const AmrPatchInboundShape& shape : inbound) {
      if (shape.explicit_sparse_rows > shape.cell_count) {
        throw std::invalid_argument("commitAmrPatchMigration: inbound sparse row count exceeds the patch");
      }
      active_sparse_rows = checkedSizeAdd(active_sparse_rows, shape.explicit_sparse_rows,
                                          "commitAmrPatchMigration sparse rows");
    }
    prepareAdmittedSparseCompositionCandidate(
        impl.composition, active_sparse_rows, "amr_patch_migration.adaptive_chemistry_rows");
  }

  // Kept patches: copied row by row (one transient row at a time).
  std::uint32_t write_cell = 0U;
  std::uint32_t write_patch = 0U;
  for (std::uint32_t patch_index = 0; patch_index < patches.size(); ++patch_index) {
    if (impl.remove_patch[patch_index] != 0U) {
      continue;
    }
    AmrPatchMigrationFields patch = patchFieldsFromLocalRow(state, patch_index, "commitAmrPatchMigration");
    const std::uint32_t first_cell = patches.first_cell[patch_index];
    const std::uint32_t cell_count = patches.cell_count[patch_index];
    std::uint32_t kept = 0U;
    for (std::uint32_t offset = 0; offset < cell_count; ++offset) {
      kept += impl.remove_cell[first_cell + offset] == 0U ? 1U : 0U;
    }
    patch.cell_count = kept;
    writePatchFieldsToRow(patch, write_cell, patch.cell_count, write_patch, impl.patches);
    for (std::uint32_t offset = 0; offset < cell_count; ++offset) {
      const std::uint32_t old_cell = first_cell + offset;
      if (impl.remove_cell[old_cell] != 0U) {
        continue;
      }
      GasCellMigrationFields fields =
          gasCellFieldsFromLocalRow(state, old_cell, 0U, "commitAmrPatchMigration");
      fields.owning_patch_id = patch.patch_id;
      fields.patch_index = write_patch;
      fields.destination_local_cell_row = write_cell;
      writeGasCellFieldsToRow(fields, write_cell, impl.cells, impl.gas_cells, impl.composition);
      ++write_cell;
    }
    ++write_patch;
  }

  // Authoritative magnetic layout: kept records bitwise, outbound removed,
  // inbound slots appended (offsets fixed now).
  if (impl.magnetized) {
    std::unordered_set<std::uint64_t> removed_ids;
    for (std::uint32_t patch_index = 0; patch_index < impl.remove_patch.size(); ++patch_index) {
      if (impl.remove_patch[patch_index] != 0U) removed_ids.insert(patches.patch_id[patch_index]);
    }
    const MagneticFaceSoa& old = state.magnetic_faces;
    impl.magnetic.contract = old.contract;
    impl.magnetic.coefficient_table_sha256 =
        removal_only_magnetized ? old.coefficient_table_sha256 : identity.coefficient_table_sha256;
    impl.magnetic.divergence_max_normalized = old.divergence_max_normalized;
    std::array<std::size_t, 3> totals{};
    std::size_t records = inbound.size();
    for (const MagneticFacePatchRecord& r : old.patches) {
      if (removed_ids.contains(r.patch_id)) continue;
      totals[0] += static_cast<std::size_t>((r.nx + 1ULL) * r.ny * r.nz);
      totals[1] += static_cast<std::size_t>(r.nx * (r.ny + 1ULL) * r.nz);
      totals[2] += static_cast<std::size_t>(r.nx * r.ny * (r.nz + 1ULL));
      ++records;
    }
    const std::array<std::size_t, 3> kept_totals = totals;
    for (Impl::Slot& s : impl.slots) {
      s.face_count = Impl::faceCounts(s.shape);
      s.magnetic.flux_x_offset = totals[0];
      s.magnetic.flux_y_offset = totals[1];
      s.magnetic.flux_z_offset = totals[2];
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        totals[axis] = checkedSizeAdd(totals[axis], s.face_count[axis], "commitAmrPatchMigration face lanes");
      }
    }
    impl.magnetic.face_flux_x_comoving.resize(totals[0]);
    impl.magnetic.face_flux_y_comoving.resize(totals[1]);
    impl.magnetic.face_flux_z_comoving.resize(totals[2]);
    impl.magnetic.patches.reserve(records);
    std::array<std::size_t, 3> cursor{};
    for (const MagneticFacePatchRecord& record : old.patches) {
      if (removed_ids.contains(record.patch_id)) continue;
      const std::size_t fx = static_cast<std::size_t>((record.nx + 1ULL) * record.ny * record.nz);
      const std::size_t fy = static_cast<std::size_t>(record.nx * (record.ny + 1ULL) * record.nz);
      const std::size_t fz = static_cast<std::size_t>(record.nx * record.ny * (record.nz + 1ULL));
      MagneticFacePatchRecord kept = record;
      kept.flux_x_offset = cursor[0];
      kept.flux_y_offset = cursor[1];
      kept.flux_z_offset = cursor[2];
      std::copy_n(old.face_flux_x_comoving.begin() + static_cast<std::ptrdiff_t>(record.flux_x_offset), fx,
                  impl.magnetic.face_flux_x_comoving.begin() + static_cast<std::ptrdiff_t>(cursor[0]));
      std::copy_n(old.face_flux_y_comoving.begin() + static_cast<std::ptrdiff_t>(record.flux_y_offset), fy,
                  impl.magnetic.face_flux_y_comoving.begin() + static_cast<std::ptrdiff_t>(cursor[1]));
      std::copy_n(old.face_flux_z_comoving.begin() + static_cast<std::ptrdiff_t>(record.flux_z_offset), fz,
                  impl.magnetic.face_flux_z_comoving.begin() + static_cast<std::ptrdiff_t>(cursor[2]));
      cursor = {cursor[0] + fx, cursor[1] + fy, cursor[2] + fz};
      impl.magnetic.patches.push_back(kept);
    }
    if (cursor != kept_totals) {
      throw std::logic_error("commitAmrPatchMigration: kept magnetic face layout mismatch");
    }
  }

  // Radiation moments: kept records bitwise, outbound removed (A05: only the
  // outbound list, as before), inbound slots appended.
  if (impl.radiative) {
    std::unordered_set<std::uint64_t> removed_ids;
    for (const std::uint32_t patch_index : commit.outbound_local_patch_indices) {
      removed_ids.insert(patches.patch_id[patch_index]);
    }
    const RadiationMomentSoa& old = state.radiation;
    impl.radiation.contract = old.contract;
    impl.radiation.spectral_profile = old.spectral_profile;
    impl.radiation.spectral_definition_sha256 = old.spectral_definition_sha256;
    impl.radiation.group_count = old.group_count;
    impl.radiation.group_edges_ev = old.group_edges_ev;
    impl.radiation.c_hat_over_c = old.c_hat_over_c;
    impl.radiation.scale_factor = old.scale_factor;
    impl.radiation.speed_of_light_code = old.speed_of_light_code;
    std::size_t total = 0U;
    std::size_t records = inbound.size();
    for (const RadiationPatchRecord& rr : old.patches) {
      if (removed_ids.contains(rr.patch_id)) continue;
      total += static_cast<std::size_t>(rr.nx) * rr.ny * rr.nz * old.group_count;
      ++records;
    }
    for (Impl::Slot& s : impl.slots) {
      s.radiation_count = checkedIntegralNarrow<std::size_t>(
          checkedMemoryBytesMultiply(
              checkedMemoryBytesMultiply(
                  static_cast<std::uint64_t>(s.shape.cell_dims[0]) * s.shape.cell_dims[1],
                  s.shape.cell_dims[2], "inbound radiation cells"),
              old.group_count, "inbound radiation values"),
          "inbound radiation values");
      s.radiation.value_offset = total;
      total = checkedSizeAdd(total, s.radiation_count, "commitAmrPatchMigration radiation lanes");
    }
    impl.radiation.energy_density_comoving.resize(total);
    impl.radiation.flux_x_comoving.resize(total);
    impl.radiation.flux_y_comoving.resize(total);
    impl.radiation.flux_z_comoving.resize(total);
    // Zero where a source holds no remainder.
    const bool remainder = !old.species_remainder_mass_code.empty() ||
        std::any_of(inbound.begin(), inbound.end(),
                    [](const AmrPatchInboundShape& shape) { return shape.has_species_remainder; });
    if (remainder) {
      impl.radiation.species_remainder_mass_code.assign(
          total / old.group_count * RadiationMomentSoa::k_species_remainder_count, 0.0);
    }
    impl.radiation.patches.reserve(records);
    std::size_t cursor = 0U;
    for (const RadiationPatchRecord& rr : old.patches) {
      if (removed_ids.contains(rr.patch_id)) continue;
      const std::size_t n = static_cast<std::size_t>(rr.nx) * rr.ny * rr.nz * old.group_count;
      RadiationPatchRecord kept = rr;
      kept.value_offset = cursor;
      const auto copy = [&](const AlignedVector<double>& from, AlignedVector<double>& to) {
        std::copy_n(from.begin() + static_cast<std::ptrdiff_t>(rr.value_offset), n,
                    to.begin() + static_cast<std::ptrdiff_t>(cursor));
      };
      copy(old.energy_density_comoving, impl.radiation.energy_density_comoving);
      copy(old.flux_x_comoving, impl.radiation.flux_x_comoving);
      copy(old.flux_y_comoving, impl.radiation.flux_y_comoving);
      copy(old.flux_z_comoving, impl.radiation.flux_z_comoving);
      if (!old.species_remainder_mass_code.empty()) {
        std::copy_n(old.species_remainder_mass_code.begin() +
                        static_cast<std::ptrdiff_t>(old.speciesRemainderOffset(rr)),
                    n / old.group_count * RadiationMomentSoa::k_species_remainder_count,
                    impl.radiation.species_remainder_mass_code.begin() +
                        static_cast<std::ptrdiff_t>(cursor / old.group_count *
                                                    RadiationMomentSoa::k_species_remainder_count));
      }
      cursor += n;
      impl.radiation.patches.push_back(kept);
    }
  }
}

AmrPatchMigrationBuilder::~AmrPatchMigrationBuilder() = default;

std::size_t AmrPatchMigrationBuilder::inboundCount() const noexcept { return m_impl->slots.size(); }

std::uint32_t AmrPatchMigrationBuilder::slotFirstCell(std::size_t slot) const {
  return m_impl->slots.at(slot).first_cell;
}

std::uint64_t AmrPatchMigrationBuilder::estimateCandidateBytes(
    const SimulationState& state,
    const AmrPatchMigrationCommit& removal,
    std::span<const AmrPatchInboundShape> inbound) {
  // Upper bound: current rows plus inbound rows (removals only reduce it).
  const auto add = [](std::uint64_t a, std::uint64_t b) {
    return checkedMemoryBytesAdd(a, b, "AMR migration candidate bytes");
  };
  const auto mul = [](std::uint64_t a, std::uint64_t b) {
    return checkedMemoryBytesMultiply(a, b, "AMR migration candidate bytes");
  };
  std::uint64_t patch_rows = add(state.patches.size(), inbound.size());
  std::uint64_t cell_rows = state.cells.size();
  std::uint64_t faces = add(add(state.magnetic_faces.face_flux_x_comoving.size(),
                                state.magnetic_faces.face_flux_y_comoving.size()),
                            state.magnetic_faces.face_flux_z_comoving.size());
  std::uint64_t values = state.radiation.energy_density_comoving.size();
  bool remainder = !state.radiation.species_remainder_mass_code.empty();
  for (const AmrPatchInboundShape& shape : inbound) {
    cell_rows = add(cell_rows, shape.cell_count);
    if (shape.has_magnetic_faces) {
      for (const std::size_t n : Impl::faceCounts(shape)) faces = add(faces, n);
    }
    if (shape.has_radiation) {
      values = add(values, mul(mul(static_cast<std::uint64_t>(shape.cell_dims[0]) * shape.cell_dims[1],
                                   shape.cell_dims[2]), state.radiation.group_count));
    }
    remainder = remainder || shape.has_species_remainder;
  }
  // Per patch row: PatchSoa, masks, ids and sorted-map nodes; per cell row:
  // CellSoa (48), GasCellSidecar (96), identity record and the publish-time
  // id set/map nodes (160), composition dense + metadata + sparse rows.
  constexpr std::uint64_t k_patch_row_bytes = 256U;
  constexpr std::uint64_t k_cell_row_bytes = 48U + 96U + 160U;
  const std::uint64_t lane_bytes = state.gas_composition.enabled()
      ? mul(add(mul(2U, state.gas_composition.laneCount()), 18U), sizeof(double))
      : 0U;
  std::uint64_t bytes = mul(patch_rows, k_patch_row_bytes);
  bytes = add(bytes, mul(cell_rows, add(k_cell_row_bytes, lane_bytes)));
  bytes = add(bytes, mul(faces, sizeof(double)));
  bytes = add(bytes, mul(add(state.magnetic_faces.patches.size(), inbound.size()),
                         sizeof(MagneticFacePatchRecord)));
  bytes = add(bytes, mul(values, 4U * sizeof(double)));
  if (remainder && state.radiation.group_count != 0U) {
    bytes = add(bytes, mul(values / state.radiation.group_count,
                           RadiationMomentSoa::k_species_remainder_count * sizeof(double)));
  }
  bytes = add(bytes, mul(add(state.radiation.patches.size(), inbound.size()), sizeof(RadiationPatchRecord)));
  bytes = add(bytes, mul(add(state.black_holes.size(), state.tracers.size()), sizeof(std::uint32_t)));
  bytes = add(bytes, mul(state.pending_flux_registers.size(), 2U * sizeof(PendingFluxRegisterRecord)));
  bytes = add(bytes, mul(state.amr_temporal_boundary_history.size(),
                         2U * sizeof(AmrTemporalBoundaryHistoryRecord)));
  bytes = add(bytes, mul(removal.outbound_local_patch_indices.size(), 64U));
  return add(bytes, mul(inbound.size(), sizeof(Impl::Slot)));
}

void AmrPatchMigrationBuilder::beginPatch(std::size_t slot, const AmrPatchMigrationFields& fields) {
  Impl& impl = *m_impl;
  Impl::Slot& s = impl.slot(slot, "beginPatch");
  if (s.begun) {
    throw std::logic_error("AmrPatchMigrationBuilder: slot begun twice");
  }
  requireValidAmrPatchMigrationFields(fields, "commitAmrPatchMigration");
  if (fields.owning_rank != static_cast<std::uint32_t>(impl.removal.world_rank)) {
    throw std::invalid_argument("commitAmrPatchMigration: inbound patch owner rank does not match commit rank");
  }
  if (fields.patch_id != s.shape.patch_id || fields.cell_count != s.shape.cell_count ||
      fields.level != s.shape.level || fields.cell_dim_x != s.shape.cell_dims[0] ||
      fields.cell_dim_y != s.shape.cell_dims[1] || fields.cell_dim_z != s.shape.cell_dims[2]) {
    throw std::invalid_argument("commitAmrPatchMigration: inbound patch disagrees with its agreed shape");
  }
  s.fields = fields;
  writePatchFieldsToRow(fields, s.first_cell, fields.cell_count, s.patch_row, impl.patches);
  s.begun = true;
}

void AmrPatchMigrationBuilder::writeCell(std::size_t slot, std::uint32_t local_cell, std::uint32_t owning_rank,
                                         const GasCellMigrationFields& fields) {
  Impl& impl = *m_impl;
  Impl::Slot& s = impl.begunSlot(slot, "writeCell");
  if (local_cell != s.cells_written || local_cell >= s.shape.cell_count) {
    throw std::invalid_argument("commitAmrPatchMigration: inbound patch gas-cell payload count mismatch");
  }
  if (owning_rank != static_cast<std::uint32_t>(impl.removal.world_rank)) {
    throw std::invalid_argument("commitAmrPatchMigration: inbound gas-cell owner rank does not match commit rank");
  }
  requireValidGasCellMigrationFields(fields, "commitAmrPatchMigration");
  if (fields.owning_patch_id != s.fields.patch_id) {
    throw std::invalid_argument("commitAmrPatchMigration: inbound gas-cell owning_patch_id does not match patch");
  }
  if (migrationPayloadHasExplicitSparseRow(fields, impl.composition)) {
    if (s.sparse_written >= s.shape.explicit_sparse_rows) {
      throw std::invalid_argument("commitAmrPatchMigration: inbound patch exceeds its agreed sparse rows");
    }
    ++s.sparse_written;
  }
  const std::uint32_t row = s.first_cell + local_cell;
  GasCellMigrationFields placed = fields;
  placed.patch_index = s.patch_row;
  placed.destination_local_cell_row = row;
  writeGasCellFieldsToRow(placed, row, impl.cells, impl.gas_cells, impl.composition);
  ++s.cells_written;
}

void AmrPatchMigrationBuilder::beginMagnetic(std::size_t slot, const MagneticFacePatchRecord& record,
                                             std::string_view coefficient_table_sha256) {
  Impl& impl = *m_impl;
  Impl::Slot& s = impl.begunSlot(slot, "beginMagnetic");
  if (!impl.magnetized || !s.shape.has_magnetic_faces || s.magnetic_begun) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: unexpected inbound magnetic payload for an unmagnetized slot");
  }
  const AmrMagneticMigrationIdentity& identity = impl.removal.magnetic_identity;
  if (coefficient_table_sha256 != identity.coefficient_table_sha256) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound magnetic patch was produced with a different "
        "coefficient provider table");
  }
  const MagneticFacePatchRecord& r = record;
  const AmrPatchMigrationFields& pf = s.fields;
  if (r.patch_id != pf.patch_id || r.nx != pf.cell_dim_x || r.ny != pf.cell_dim_y || r.nz != pf.cell_dim_z) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound magnetic payload does not match its patch geometry");
  }
  // Corrective pass 04 (A03-05) / pass 09 (M07-11): level, lattice origin and
  // cell widths must equal the gas patch descriptor and the geometry
  // generation must equal the RECOMPUTED lattice identity; tolerances scale
  // with the lattice spacing.
  const double min_width =
      std::min({r.cell_width_x_comoving, r.cell_width_y_comoving, r.cell_width_z_comoving});
  const auto close_origin = [min_width](double a, double b) {
    return std::abs(a - b) <= 1.0e-9 * min_width;
  };
  const auto close = [](double a, double b) {
    return std::abs(a - b) <= 1.0e-12 * std::max(std::abs(a), std::abs(b));
  };
  if (r.level != pf.level || r.geometry_generation == 0U || !(min_width > 0.0) ||
      !close_origin(r.origin_x_comoving, pf.origin_x_comoving) ||
      !close_origin(r.origin_y_comoving, pf.origin_y_comoving) ||
      !close_origin(r.origin_z_comoving, pf.origin_z_comoving) ||
      !close(r.cell_width_x_comoving * r.nx, pf.extent_x_comoving) ||
      !close(r.cell_width_y_comoving * r.ny, pf.extent_y_comoving) ||
      !close(r.cell_width_z_comoving * r.nz, pf.extent_z_comoving) || !(r.cell_width_x_comoving > 0.0) ||
      !(r.cell_width_y_comoving > 0.0) || !(r.cell_width_z_comoving > 0.0)) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound magnetic record level/origin/width/generation disagree with the "
        "patch descriptor");
  }
  std::array<std::int64_t, 3> origin_cell{};
  const std::array<double, 3> origin{r.origin_x_comoving, r.origin_y_comoving, r.origin_z_comoving};
  const std::array<double, 3> width{r.cell_width_x_comoving, r.cell_width_y_comoving, r.cell_width_z_comoving};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const double lattice = (origin[axis] - identity.lattice_origin_comoving[axis]) / width[axis];
    const double rounded = std::nearbyint(lattice);
    if (!std::isfinite(lattice) || std::abs(lattice - rounded) > 1.0e-6 || std::abs(rounded) > 9.0e15) {
      throw std::invalid_argument("commitAmrPatchMigration: inbound magnetic origin is off the AMR lattice");
    }
    origin_cell[axis] = static_cast<std::int64_t>(rounded);
  }
  const std::array<std::int64_t, 3> patch_cells{static_cast<std::int64_t>(r.nx), static_cast<std::int64_t>(r.ny),
                                                static_cast<std::int64_t>(r.nz)};
  if (r.geometry_generation != identity.lattice_generation(r.level, origin_cell, patch_cells)) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound magnetic geometry generation disagrees with its lattice identity");
  }
  const std::uint64_t flux_x_offset = s.magnetic.flux_x_offset;
  const std::uint64_t flux_y_offset = s.magnetic.flux_y_offset;
  const std::uint64_t flux_z_offset = s.magnetic.flux_z_offset;
  s.magnetic = record;
  s.magnetic.flux_x_offset = flux_x_offset;
  s.magnetic.flux_y_offset = flux_y_offset;
  s.magnetic.flux_z_offset = flux_z_offset;
  s.magnetic_begun = true;
}

void AmrPatchMigrationBuilder::writeMagneticFaces(std::size_t slot, std::size_t axis, std::size_t first,
                                                  std::span<const double> values) {
  Impl& impl = *m_impl;
  Impl::Slot& s = impl.begunSlot(slot, "writeMagneticFaces");
  if (!s.magnetic_begun || axis >= 3U || first != s.face_written[axis] ||
      values.size() > s.face_count[axis] - s.face_written[axis]) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound magnetic payload does not match its patch geometry");
  }
  if (!std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); })) {
    throw std::invalid_argument("commitAmrPatchMigration: non-finite inbound magnetic face flux");
  }
  AlignedVector<double>& lane = axis == 0U ? impl.magnetic.face_flux_x_comoving
      : (axis == 1U ? impl.magnetic.face_flux_y_comoving : impl.magnetic.face_flux_z_comoving);
  const std::uint64_t offset = axis == 0U ? s.magnetic.flux_x_offset
      : (axis == 1U ? s.magnetic.flux_y_offset : s.magnetic.flux_z_offset);
  std::copy(values.begin(), values.end(),
            lane.begin() + static_cast<std::ptrdiff_t>(offset + first));
  s.face_written[axis] += values.size();
}

void AmrPatchMigrationBuilder::beginRadiation(std::size_t slot, const RadiationPatchRecord& record,
                                              std::string_view spectral_sha256, std::uint32_t group_count,
                                              double scale_factor) {
  Impl& impl = *m_impl;
  Impl::Slot& s = impl.begunSlot(slot, "beginRadiation");
  if (!impl.radiative || !s.shape.has_radiation || s.radiation_begun) {
    throw std::invalid_argument("commitAmrPatchMigration: unexpected inbound radiation payload");
  }
  const RadiationMomentSoa& local = impl.state.radiation;
  const RadiationPatchRecord& rr = record;
  const AmrPatchMigrationFields& pf = s.fields;
  const auto close = [](double a, double b) {
    return std::abs(a - b) <= 1.0e-12 * std::max({1.0, std::abs(a), std::abs(b)});
  };
  // A05-08: identity, epoch and geometry generation of the moments.
  if (spectral_sha256 != local.spectral_definition_sha256 || group_count != local.group_count ||
      !close(scale_factor, local.scale_factor) || rr.geometry_generation != pf.morton_key ||
      rr.patch_id != pf.patch_id || rr.level != pf.level || rr.nx != pf.cell_dim_x ||
      rr.ny != pf.cell_dim_y || rr.nz != pf.cell_dim_z ||
      !close(rr.origin_x_comoving, pf.origin_x_comoving) || !close(rr.origin_y_comoving, pf.origin_y_comoving) ||
      !close(rr.origin_z_comoving, pf.origin_z_comoving) ||
      !close(rr.cell_width_x_comoving * rr.nx, pf.extent_x_comoving) ||
      !close(rr.cell_width_y_comoving * rr.ny, pf.extent_y_comoving) ||
      !close(rr.cell_width_z_comoving * rr.nz, pf.extent_z_comoving)) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound radiation record disagrees with the spectral definition or patch");
  }
  const std::uint64_t value_offset = s.radiation.value_offset;
  s.radiation = record;
  s.radiation.value_offset = value_offset;
  s.radiation_begun = true;
}

void AmrPatchMigrationBuilder::writeRadiationValues(std::size_t slot, std::size_t lane, std::size_t first,
                                                    std::span<const double> values) {
  Impl& impl = *m_impl;
  Impl::Slot& s = impl.begunSlot(slot, "writeRadiationValues");
  const std::size_t remainder_count = s.shape.has_species_remainder && impl.state.radiation.group_count != 0U
      ? s.radiation_count / impl.state.radiation.group_count * RadiationMomentSoa::k_species_remainder_count
      : 0U;
  const std::size_t lane_count = lane == 4U ? remainder_count : s.radiation_count;
  if (!s.radiation_begun || lane > 4U || first != s.radiation_written[lane] ||
      values.size() > lane_count - s.radiation_written[lane]) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound radiation record disagrees with the spectral definition or patch");
  }
  if (!std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); })) {
    throw std::invalid_argument("commitAmrPatchMigration: non-finite inbound radiation moment");
  }
  if (lane == 0U && !std::all_of(values.begin(), values.end(), [](double v) { return v >= 0.0; })) {
    throw std::invalid_argument("commitAmrPatchMigration: negative inbound radiation energy");
  }
  RadiationMomentSoa& r = impl.radiation;
  if (lane == 4U) {
    std::copy(values.begin(), values.end(),
              r.species_remainder_mass_code.begin() +
                  static_cast<std::ptrdiff_t>(r.speciesRemainderOffset(s.radiation) + first));
    s.radiation_written[lane] += values.size();
    return;
  }
  AlignedVector<double>& target = lane == 0U ? r.energy_density_comoving
      : (lane == 1U ? r.flux_x_comoving : (lane == 2U ? r.flux_y_comoving : r.flux_z_comoving));
  std::copy(values.begin(), values.end(),
            target.begin() + static_cast<std::ptrdiff_t>(s.radiation.value_offset + first));
  s.radiation_written[lane] += values.size();
}

void AmrPatchMigrationBuilder::addPendingFluxRegister(std::size_t slot, const PendingFluxRegisterRecord& record) {
  m_impl->begunSlot(slot, "addPendingFluxRegister").pending.push_back(record);
}

void AmrPatchMigrationBuilder::addTemporalHistory(std::size_t slot, AmrTemporalBoundaryHistoryRecord record) {
  m_impl->begunSlot(slot, "addTemporalHistory").history.push_back(std::move(record));
}

void AmrPatchMigrationBuilder::finishPatch(std::size_t slot) {
  Impl& impl = *m_impl;
  Impl::Slot& s = impl.begunSlot(slot, "finishPatch");
  if (s.cells_written != s.shape.cell_count) {
    throw std::invalid_argument("commitAmrPatchMigration: inbound patch gas-cell payload count mismatch");
  }
  if (impl.magnetized) {
    if (!s.magnetic_begun) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: inbound patch of a magnetized run carries no magnetic payload");
    }
    if (s.face_written != s.face_count) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: inbound magnetic payload does not match its patch geometry");
    }
    // Normative per-cell divergence (REF G03) with the run-wide B_ref and the
    // run tolerance (fail closed on any non-finite term).
    const AmrMagneticMigrationIdentity& identity = impl.removal.magnetic_identity;
    const MagneticFacePatchRecord& r = s.magnetic;
    const std::size_t nx = r.nx;
    const std::size_t ny = r.ny;
    const std::size_t nz = r.nz;
    const double* fx = impl.magnetic.face_flux_x_comoving.data() + r.flux_x_offset;
    const double* fy = impl.magnetic.face_flux_y_comoving.data() + r.flux_y_offset;
    const double* fz = impl.magnetic.face_flux_z_comoving.data() + r.flux_z_offset;
    const std::array<double, 3> width{r.cell_width_x_comoving, r.cell_width_y_comoving, r.cell_width_z_comoving};
    const std::array<double, 3> area{width[1] * width[2], width[0] * width[2], width[0] * width[1]};
    const double area_ref = std::max({area[0], area[1], area[2]});
    double b_ref = identity.reference_field;
    if (!(b_ref >= 0.0)) {
      b_ref = 0.0;
      const std::array<const double*, 3> lanes{fx, fy, fz};
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        for (std::size_t i = 0; i < s.face_count[axis]; ++i) {
          b_ref = std::max(b_ref, std::abs(lanes[axis][i]) / area[axis]);
        }
      }
    }
    for (std::size_t k = 0; k < nz; ++k) {
      for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
          const std::array<double, 6> f{fx[i + (nx + 1U) * (j + ny * k)], fx[(i + 1U) + (nx + 1U) * (j + ny * k)],
                                        fy[i + nx * (j + (ny + 1U) * k)], fy[i + nx * ((j + 1U) + (ny + 1U) * k)],
                                        fz[i + nx * (j + ny * k)], fz[i + nx * (j + ny * (k + 1U))]};
          const double net = (f[1] - f[0]) + (f[3] - f[2]) + (f[5] - f[4]);
          const double magnitude = std::abs(f[0]) + std::abs(f[1]) + std::abs(f[2]) + std::abs(f[3]) +
              std::abs(f[4]) + std::abs(f[5]);
          const double denominator = std::max({magnitude, b_ref * area_ref, 1.0e-30 * area_ref});
          const double measure = std::abs(net) / denominator;
          if (!std::isfinite(measure) || !(measure <= identity.divergence_tolerance)) {
            throw std::invalid_argument(
                "commitAmrPatchMigration: inbound magnetic faces violate the normative divergence contract");
          }
        }
      }
    }
  }
  if (impl.radiative) {
    const std::size_t remainder_count = s.shape.has_species_remainder
        ? s.radiation_count / impl.radiation.group_count * RadiationMomentSoa::k_species_remainder_count
        : 0U;
    if (!s.radiation_begun || s.radiation_written[4] != remainder_count ||
        std::any_of(s.radiation_written.begin(), s.radiation_written.begin() + 4,
                    [&s](std::size_t n) { return n != s.radiation_count; })) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: inbound radiation record disagrees with the spectral definition or patch");
    }
    // A05-08: physical flux cone |F| <= c E (stored F is physical; the
    // reduced G = F c_hat/c obeys |G| <= c_hat E equivalently). Tolerance
    // 1e-10 relative: realizability round-off of the M1 update, never a
    // repair. Checked whenever the RT owner published c (always in
    // production; 0 only in isolated core fixtures).
    const double cc = impl.state.radiation.speed_of_light_code;
    if (cc > 0.0) {
      const std::size_t begin = s.radiation.value_offset;
      for (std::size_t i = begin; i < begin + s.radiation_count; ++i) {
        const double fx = impl.radiation.flux_x_comoving[i];
        const double fy = impl.radiation.flux_y_comoving[i];
        const double fz = impl.radiation.flux_z_comoving[i];
        const double bound = cc * impl.radiation.energy_density_comoving[i] * (1.0 + 1.0e-10);
        if (fx * fx + fy * fy + fz * fz > bound * bound) {
          throw std::invalid_argument("commitAmrPatchMigration: inbound radiation flux violates |F| <= c E");
        }
      }
    }
  }
  // Pending flux registers and temporal history belong to this patch.
  std::unordered_set<std::uint64_t> patch_gas_ids;
  if (!s.pending.empty() || !s.history.empty()) {
    patch_gas_ids.reserve(s.shape.cell_count);
    for (std::uint32_t k = 0; k < s.shape.cell_count; ++k) {
      patch_gas_ids.insert(impl.gas_cells.gas_cell_id[s.first_cell + k]);
    }
  }
  std::unordered_set<std::uint64_t> flux_keys;
  for (const PendingFluxRegisterRecord& pending : s.pending) {
    if (pending.register_key == 0U || pending.coarse_patch_id != s.fields.patch_id ||
        !patch_gas_ids.contains(pending.coarse_gas_cell_id)) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: inbound pending flux register does not belong to the migrated patch");
    }
    if (!flux_keys.insert(pending.register_key).second) {
      throw std::invalid_argument("commitAmrPatchMigration: inbound patch contains duplicate flux-register key");
    }
  }
  if (s.history.size() > 1U) {
    throw std::invalid_argument(
        "commitAmrPatchMigration: inbound patch contains multiple temporal-boundary histories");
  }
  for (const AmrTemporalBoundaryHistoryRecord& history : s.history) {
    if (history.patch_id != s.fields.patch_id || history.cells.size() != s.shape.cell_count) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: inbound temporal-boundary history does not cover the migrated patch");
    }
    std::vector<std::uint8_t> seen_local_cell(history.cells.size(), 0U);
    for (const AmrTemporalBoundaryHistoryCellRecord& history_cell : history.cells) {
      if (history_cell.patch_local_cell >= s.shape.cell_count ||
          !patch_gas_ids.contains(history_cell.gas_cell_id)) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: inbound temporal-boundary history references a foreign gas cell");
      }
      if (seen_local_cell[history_cell.patch_local_cell] != 0U) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: inbound temporal-boundary history duplicates a patch-local cell");
      }
      seen_local_cell[history_cell.patch_local_cell] = 1U;
    }
  }
  s.finished = true;
}

void AmrPatchMigrationBuilder::publish() {
  Impl& impl = *m_impl;
  if (impl.published) {
    throw std::logic_error("AmrPatchMigrationBuilder: published twice");
  }
  for (const Impl::Slot& s : impl.slots) {
    if (!s.finished) {
      throw std::logic_error("AmrPatchMigrationBuilder: publish with an unfinished inbound patch");
    }
  }
  SimulationState& state = impl.state;
  std::unordered_map<std::uint64_t, std::uint32_t> new_row_by_gas_cell_id;
  new_row_by_gas_cell_id.reserve(impl.gas_cells.size());
  for (std::uint32_t row = 0; row < impl.gas_cells.size(); ++row) {
    if (!new_row_by_gas_cell_id.emplace(impl.gas_cells.gas_cell_id[row], row).second) {
      throw std::invalid_argument("commitAmrPatchMigration: duplicate final gas_cell_id");
    }
  }
  const auto remap_host_cell = [&](std::uint32_t old_cell_index, std::uint32_t particle_index) {
    if (old_cell_index == kInvalidGasCellRow) {
      return kInvalidGasCellRow;
    }
    if (old_cell_index >= state.cells.size()) {
      throw std::runtime_error("commitAmrPatchMigration: sidecar host_cell_index is outside old CellSoa");
    }
    const std::uint64_t gas_cell_id = state.gas_cells.gas_cell_id[old_cell_index];
    const auto row_it = new_row_by_gas_cell_id.find(gas_cell_id);
    if (row_it == new_row_by_gas_cell_id.end()) {
      // The particle leaves with this migration and its record already
      // carries the host's gas_cell_id.
      if (std::binary_search(impl.departing_particles.begin(), impl.departing_particles.end(), particle_index)) {
        return kInvalidGasCellRow;
      }
      throw std::runtime_error("commitAmrPatchMigration: sidecar host gas cell was removed during patch migration");
    }
    return row_it->second;
  };
  auto rebuilt_black_hole_hosts = state.black_holes.host_cell_index;
  auto rebuilt_tracer_hosts = state.tracers.host_cell_index;
  for (std::size_t row = 0; row < rebuilt_black_hole_hosts.size(); ++row) {
    rebuilt_black_hole_hosts[row] =
        remap_host_cell(rebuilt_black_hole_hosts[row], state.black_holes.particle_index[row]);
  }
  for (std::size_t row = 0; row < rebuilt_tracer_hosts.size(); ++row) {
    rebuilt_tracer_hosts[row] = remap_host_cell(rebuilt_tracer_hosts[row], state.tracers.particle_index[row]);
  }

  auto rebuilt_identity_records =
      gasIdentityRecordsFromSidecars(impl.cells, impl.gas_cells, impl.patches);
  if (state.gas_cell_identity.generation() == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("commitAmrPatchMigration: gas-cell identity generation overflow");
  }
  GasCellIdentityMap rebuilt_identity;
  rebuilt_identity.assignWithGeneration(
      std::move(rebuilt_identity_records), state.gas_cell_identity.generation() + 1U);
  if (state.cellIndexGeneration() == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("commitAmrPatchMigration: cell-index generation overflow");
  }
  const std::uint64_t rebuilt_cell_index_generation = state.cellIndexGeneration() + 1U;

  std::size_t incoming_pending_count = 0U;
  std::size_t incoming_history_count = 0U;
  for (const Impl::Slot& s : impl.slots) {
    incoming_pending_count = checkedSizeAdd(incoming_pending_count, s.pending.size(),
                                            "commitAmrPatchMigration pending flux count");
    incoming_history_count = checkedSizeAdd(incoming_history_count, s.history.size(),
                                            "commitAmrPatchMigration temporal history count");
  }
  std::vector<PendingFluxRegisterRecord> rebuilt_pending_flux_records;
  rebuilt_pending_flux_records.reserve(checkedSizeAdd(
      state.pending_flux_registers.size(), incoming_pending_count,
      "commitAmrPatchMigration pending flux reserve"));
  std::unordered_set<std::uint64_t> final_flux_keys;
  for (const PendingFluxRegisterRecord& pending : state.pending_flux_registers.records()) {
    if (!impl.kept_patch_ids.contains(pending.coarse_patch_id)) {
      continue;
    }
    if (!final_flux_keys.insert(pending.register_key).second) {
      throw std::invalid_argument("commitAmrPatchMigration: kept pending flux registers contain duplicate key");
    }
    rebuilt_pending_flux_records.push_back(pending);
  }
  for (const Impl::Slot& s : impl.slots) {
    for (const PendingFluxRegisterRecord& pending : s.pending) {
      if (!final_flux_keys.insert(pending.register_key).second) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: inbound pending flux-register key duplicates destination state");
      }
      rebuilt_pending_flux_records.push_back(pending);
    }
  }

  std::vector<AmrTemporalBoundaryHistoryRecord> rebuilt_temporal_history_records;
  rebuilt_temporal_history_records.reserve(checkedSizeAdd(
      state.amr_temporal_boundary_history.size(), incoming_history_count,
      "commitAmrPatchMigration temporal history reserve"));
  std::unordered_set<std::uint64_t> final_history_patch_ids;
  for (const AmrTemporalBoundaryHistoryRecord& history : state.amr_temporal_boundary_history.records()) {
    if (!impl.kept_patch_ids.contains(history.patch_id)) {
      continue;
    }
    if (!final_history_patch_ids.insert(history.patch_id).second) {
      throw std::invalid_argument("commitAmrPatchMigration: kept temporal histories contain duplicate patch_id");
    }
    rebuilt_temporal_history_records.push_back(history);
  }
  for (Impl::Slot& s : impl.slots) {
    for (AmrTemporalBoundaryHistoryRecord& history : s.history) {
      if (!final_history_patch_ids.insert(history.patch_id).second) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: inbound temporal history duplicates destination patch state");
      }
      rebuilt_temporal_history_records.push_back(std::move(history));
    }
  }

  std::unordered_map<std::uint64_t, std::uint32_t> final_patch_row_by_id;
  if (!rebuilt_pending_flux_records.empty() || !rebuilt_temporal_history_records.empty()) {
    final_patch_row_by_id.reserve(impl.patches.size());
    for (std::uint32_t patch_row = 0; patch_row < impl.patches.size(); ++patch_row) {
      final_patch_row_by_id.emplace(impl.patches.patch_id[patch_row], patch_row);
    }
  }
  for (PendingFluxRegisterRecord& pending : rebuilt_pending_flux_records) {
    const auto patch_it = final_patch_row_by_id.find(pending.coarse_patch_id);
    const auto gas_it = new_row_by_gas_cell_id.find(pending.coarse_gas_cell_id);
    if (patch_it == final_patch_row_by_id.end() || gas_it == new_row_by_gas_cell_id.end()) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: pending flux register lost its stable patch/gas target");
    }
    const std::uint32_t gas_row = gas_it->second;
    if (impl.cells.patch_index[gas_row] != patch_it->second) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: pending flux register gas target belongs to a different patch");
    }
    pending.coarse_cell_index = gas_row;
    pending.gas_cell_identity_generation = rebuilt_identity.generation();
    pending.patch_geometry_generation = rebuilt_cell_index_generation;
  }
  for (AmrTemporalBoundaryHistoryRecord& history : rebuilt_temporal_history_records) {
    const auto patch_it = final_patch_row_by_id.find(history.patch_id);
    if (patch_it == final_patch_row_by_id.end()) {
      throw std::invalid_argument("commitAmrPatchMigration: temporal history lost its patch target");
    }
    const std::uint32_t patch_row = patch_it->second;
    if (history.cells.size() != impl.patches.cell_count[patch_row]) {
      throw std::invalid_argument(
          "commitAmrPatchMigration: temporal history no longer covers its patch after migration");
    }
    history.gas_cell_identity_generation = rebuilt_identity.generation();
    for (const AmrTemporalBoundaryHistoryCellRecord& history_cell : history.cells) {
      if (history_cell.patch_local_cell >= impl.patches.cell_count[patch_row]) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: temporal history patch-local cell is out of range after migration");
      }
      // patch_local_cell is an x-fastest lattice position, and a patch may store
      // its rows in any order: find the recorded cell and check where it sits.
      const std::uint32_t first = impl.patches.first_cell[patch_row];
      const GasCellIdentityRecord* cell = rebuilt_identity.findByGasCellId(history_cell.gas_cell_id);
      if (cell == nullptr || cell->local_cell_row < first ||
          cell->local_cell_row - first >= impl.patches.cell_count[patch_row] ||
          patchLatticePosition(impl.cells, impl.patches, patch_row, cell->local_cell_row) !=
              history_cell.patch_local_cell) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: temporal history gas-cell identity changed during migration");
      }
    }
  }

  if (impl.magnetized) {
    for (const Impl::Slot& s : impl.slots) impl.magnetic.patches.push_back(s.magnetic);
    if (!impl.magnetic.isConsistent()) {
      throw std::runtime_error("commitAmrPatchMigration: rebuilt magnetic layout is inconsistent");
    }
  }
  if (impl.radiative) {
    for (const Impl::Slot& s : impl.slots) impl.radiation.patches.push_back(s.radiation);
    if (!impl.radiation.isConsistent()) {
      throw std::runtime_error("commitAmrPatchMigration: rebuilt radiation layout is inconsistent");
    }
  }

  PendingFluxRegisterStore rebuilt_pending_flux_store;
  rebuilt_pending_flux_store.assign(std::move(rebuilt_pending_flux_records));
  AmrTemporalBoundaryHistoryStore rebuilt_temporal_history_store;
  rebuilt_temporal_history_store.assign(std::move(rebuilt_temporal_history_records));

  state.patches = std::move(impl.patches);
  state.cells = std::move(impl.cells);
  state.gas_cells = std::move(impl.gas_cells);
  state.gas_composition = std::move(impl.composition);
  state.black_holes.host_cell_index = std::move(rebuilt_black_hole_hosts);
  state.tracers.host_cell_index = std::move(rebuilt_tracer_hosts);
  state.gas_cell_identity = std::move(rebuilt_identity);
  state.pending_flux_registers = std::move(rebuilt_pending_flux_store);
  state.amr_temporal_boundary_history = std::move(rebuilt_temporal_history_store);
  if (impl.magnetized) {
    state.magnetic_faces = std::move(impl.magnetic);  // pass 06: same commit point
  }
  if (impl.radiative) {
    state.radiation = std::move(impl.radiation);  // continuation F03/I03: same commit point
  }
  state.bumpCellIndexGeneration();
  impl.published = true;
}

void SimulationState::commitAmrPatchMigration(const AmrPatchMigrationCommit& commit) {
  std::vector<AmrPatchInboundShape> shapes;
  shapes.reserve(commit.inbound_records.size());
  for (const AmrPatchMigrationRecord& inbound : commit.inbound_records) {
    requireValidAmrPatchMigrationFields(inbound.patch, "commitAmrPatchMigration");
    if (inbound.gas_cell_records.size() != inbound.patch.cell_count) {
      throw std::invalid_argument("commitAmrPatchMigration: inbound patch gas-cell payload count mismatch");
    }
    AmrPatchInboundShape shape;
    shape.patch_id = inbound.patch.patch_id;
    shape.cell_count = inbound.patch.cell_count;
    shape.level = inbound.patch.level;
    shape.cell_dims = {inbound.patch.cell_dim_x, inbound.patch.cell_dim_y, inbound.patch.cell_dim_z};
    shape.has_magnetic_faces = inbound.has_magnetic_faces;
    shape.has_radiation = inbound.has_radiation;
    shape.has_species_remainder = !inbound.radiation_species_remainder_mass_code.empty();
    for (const GasCellMigrationRecord& gas_record : inbound.gas_cell_records) {
      shape.explicit_sparse_rows +=
          migrationPayloadHasExplicitSparseRow(gas_record.fields, gas_composition) ? 1U : 0U;
    }
    shapes.push_back(shape);
  }
  AmrPatchMigrationBuilder builder(*this, commit, shapes);
  for (std::size_t slot = 0; slot < commit.inbound_records.size(); ++slot) {
    const AmrPatchMigrationRecord& inbound = commit.inbound_records[slot];
    builder.beginPatch(slot, inbound.patch);
    for (std::size_t k = 0; k < inbound.gas_cell_records.size(); ++k) {
      builder.writeCell(slot, static_cast<std::uint32_t>(k), inbound.gas_cell_records[k].owning_rank,
                        inbound.gas_cell_records[k].fields);
    }
    if (inbound.has_magnetic_faces) {
      builder.beginMagnetic(slot, inbound.magnetic_record, inbound.magnetic_coefficient_table_sha256);
      const MagneticFacePatchRecord& r = inbound.magnetic_record;
      if (inbound.magnetic_flux_x_comoving.size() != (r.nx + 1ULL) * r.ny * r.nz ||
          inbound.magnetic_flux_y_comoving.size() != r.nx * (r.ny + 1ULL) * r.nz ||
          inbound.magnetic_flux_z_comoving.size() != r.nx * r.ny * (r.nz + 1ULL)) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: inbound magnetic payload does not match its patch geometry");
      }
      builder.writeMagneticFaces(slot, 0U, 0U, inbound.magnetic_flux_x_comoving);
      builder.writeMagneticFaces(slot, 1U, 0U, inbound.magnetic_flux_y_comoving);
      builder.writeMagneticFaces(slot, 2U, 0U, inbound.magnetic_flux_z_comoving);
    }
    if (inbound.has_radiation) {
      builder.beginRadiation(slot, inbound.radiation_record, inbound.radiation_spectral_sha256,
                             inbound.radiation_group_count, inbound.radiation_scale_factor);
      const RadiationPatchRecord& rr = inbound.radiation_record;
      const std::size_t n = checkedIntegralNarrow<std::size_t>(
          static_cast<std::uint64_t>(rr.nx) * rr.ny * rr.nz * radiation.group_count, "inbound radiation values");
      if (inbound.radiation_energy_comoving.size() != n || inbound.radiation_flux_x_comoving.size() != n ||
          inbound.radiation_flux_y_comoving.size() != n || inbound.radiation_flux_z_comoving.size() != n) {
        throw std::invalid_argument(
            "commitAmrPatchMigration: inbound radiation record disagrees with the spectral definition or patch");
      }
      builder.writeRadiationValues(slot, 0U, 0U, inbound.radiation_energy_comoving);
      builder.writeRadiationValues(slot, 1U, 0U, inbound.radiation_flux_x_comoving);
      builder.writeRadiationValues(slot, 2U, 0U, inbound.radiation_flux_y_comoving);
      builder.writeRadiationValues(slot, 3U, 0U, inbound.radiation_flux_z_comoving);
      if (!inbound.radiation_species_remainder_mass_code.empty()) {
        builder.writeRadiationValues(slot, 4U, 0U, inbound.radiation_species_remainder_mass_code);
      }
    }
    for (const PendingFluxRegisterRecord& pending : inbound.pending_flux_register_records) {
      builder.addPendingFluxRegister(slot, pending);
    }
    for (const AmrTemporalBoundaryHistoryRecord& history : inbound.temporal_boundary_history_records) {
      builder.addTemporalHistory(slot, history);
    }
    builder.finishPatch(slot);
  }
  builder.publish();
}

AmrPatchMigrationFields SimulationState::amrPatchMigrationFieldsForRow(std::uint32_t patch_index) const {
  return patchFieldsFromLocalRow(*this, patch_index, "amrPatchMigrationFieldsForRow");
}

GasCellMigrationFields SimulationState::gasCellMigrationFieldsForRow(std::uint32_t row,
                                                                     std::uint64_t ghost_hydro_epoch) const {
  return gasCellFieldsFromLocalRow(*this, row, ghost_hydro_epoch, "gasCellMigrationFieldsForRow");
}

SimulationState SimulationState::copyAmrRegridCandidate() const {
  SimulationState candidate;
  candidate.cells = cells;
  candidate.gas_cells = gas_cells;
  candidate.gas_cell_identity = gas_cell_identity;
  candidate.patches = patches;
  candidate.magnetic_faces = magnetic_faces;
  candidate.radiation = radiation;
  candidate.pending_flux_registers = pending_flux_registers;
  candidate.amr_temporal_boundary_history = amr_temporal_boundary_history;
  candidate.gas_composition = gas_composition;
  candidate.m_cell_index_generation = m_cell_index_generation;
  candidate.m_gas_thermodynamic_mutation_epoch = m_gas_thermodynamic_mutation_epoch;
  candidate.m_gas_thermodynamic_refresh_epoch = m_gas_thermodynamic_refresh_epoch;
  return candidate;
}

void SimulationState::publishAmrRegridCandidate(SimulationState&& candidate) noexcept {
  cells = std::move(candidate.cells);
  gas_cells = std::move(candidate.gas_cells);
  gas_cell_identity = std::move(candidate.gas_cell_identity);
  patches = std::move(candidate.patches);
  magnetic_faces = std::move(candidate.magnetic_faces);
  radiation = std::move(candidate.radiation);
  pending_flux_registers = std::move(candidate.pending_flux_registers);
  amr_temporal_boundary_history = std::move(candidate.amr_temporal_boundary_history);
  gas_composition = std::move(candidate.gas_composition);
  m_cell_index_generation = candidate.m_cell_index_generation;
  m_gas_thermodynamic_mutation_epoch = candidate.m_gas_thermodynamic_mutation_epoch;
  m_gas_thermodynamic_refresh_epoch = candidate.m_gas_thermodynamic_refresh_epoch;
}

std::uint64_t ModuleSidecarRegistry::PreparedBlock::ownedPayloadBytes() const {
  if (!valid()) return 0U;
  const auto& block = m_existing ? m_block : m_node.mapped();
  return checkedMemoryBytesAdd(block.payload.capacity(),
      checkedMemoryBytesMultiply(block.particle_id_by_row.capacity(), sizeof(std::uint64_t),
                                       "prepared controller ID capacity"),
      "prepared controller payload");
}

}  // namespace cosmosim::core
