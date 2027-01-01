#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <functional>
#include <vector>

#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/core/gas_composition_sidecar.hpp"
#include "cosmosim/core/particle_species.hpp"
#include "cosmosim/core/soa_storage.hpp"

namespace cosmosim::core {

class HierarchicalTimeBinScheduler;

enum class ParticleMetadataRepresentation : std::uint8_t {
  kMaterializedGeneric = 0,
  kHomogeneousDmo = 1,
};


struct ParticleSoa {
  // Authoritative owner for persistent gravity-hot particle truth in SimulationState.
  // Ownership lanes: position_*_comoving, velocity_*_peculiar, mass_code.
  // Deliberately no persistent acceleration lane: force accelerations are transient
  // kernel/workspace outputs and must not become a second persistent truth vector.
  AlignedVector<double> position_x_comoving;
  AlignedVector<double> position_y_comoving;
  AlignedVector<double> position_z_comoving;
  AlignedVector<double> velocity_x_peculiar;
  AlignedVector<double> velocity_y_peculiar;
  AlignedVector<double> velocity_z_peculiar;
  AlignedVector<double> mass_code;
  // Derived mirror of scheduler bin_index for diagnostics/I/O compatibility;
  // exact restart uses scheduler state.
  AlignedVector<std::uint8_t> time_bin;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
};

struct ParticleSidecar {
  // Authoritative persistent metadata owner for particle IDs/species/rank and
  // ownership-adjacent particle metadata outside gravity-hot lanes.
  AlignedVector<std::uint64_t> particle_id;
  // Space-filling-curve key used for locality-preserving reorder/grouping.
  AlignedVector<std::uint64_t> sfc_key;
  // Authoritative species-tag ownership lane.
  AlignedVector<std::uint32_t> species_tag;
  AlignedVector<std::uint32_t> particle_flags;
  // Authoritative owning-rank lane for distributed ownership truth.
  AlignedVector<std::uint32_t> owning_rank;
  // Authoritative particle-position epoch used to predict inactive TreePM sources
  // without mutating persistent particle state during local active-bin refreshes.
  AlignedVector<double> last_drift_time_code;
  AlignedVector<double> last_drift_scale_factor;
  // Optional per-particle gravity softening value sidecar (comoving code units).
  // has_gravity_softening_override is the authoritative override mask. A populated
  // value vector without a populated mask is a materialized diagnostic/default mirror,
  // not independent per-particle override truth.
  AlignedVector<double> gravity_softening_comoving;
  AlignedVector<std::uint8_t> has_gravity_softening_override;
  // Optional delta-f lane (A9): initial neutrino density contrast delta_i, so that
  // f_i = (1 + delta_i) f_ref(q_thermal). Empty unless neutrinos.method=delta_f;
  // zero on rows of other species.
  AlignedVector<double> neutrino_density_contrast;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
  [[nodiscard]] bool hasGravitySofteningOverride(std::size_t particle_index) const;
  [[nodiscard]] double gravitySofteningOverride(std::size_t particle_index) const;
  void setGravitySofteningOverride(std::size_t particle_index, double epsilon_comoving);
  void clearGravitySofteningOverride(std::size_t particle_index);
};

struct CellSoa {
  // Gravity-facing gas-cell skeleton kept separate from hydro thermodynamics.
  AlignedVector<double> center_x_comoving;
  AlignedVector<double> center_y_comoving;
  AlignedVector<double> center_z_comoving;
  AlignedVector<double> mass_code;
  // Derived mirror of scheduler bin_index for diagnostics/I/O compatibility;
  // not persistent authority.
  AlignedVector<std::uint8_t> time_bin;
  AlignedVector<std::uint32_t> patch_index;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
};

struct GasCellSidecar {
  // Persistent gas-cell identity and thermodynamic state excluded from gravity-hot paths.
  // Reconstruction gradients are transient hydro/workspace scratch, not restart truth.
  // gas_cell_id is the stable nonzero identity mirror. parent_particle_id is legacy
  // lineage metadata: a value of zero mirrors a parentless GasCellIdentityRecord.
  // Cell-local velocity lanes are persistent hydro restart truth for parentless or
  // split cells; particle velocities are compatibility mirrors only when a unique
  // local parent particle is present.
  AlignedVector<std::uint64_t> gas_cell_id;
  AlignedVector<std::uint64_t> parent_particle_id;
  AlignedVector<double> velocity_x_peculiar;
  AlignedVector<double> velocity_y_peculiar;
  AlignedVector<double> velocity_z_peculiar;
  AlignedVector<double> density_code;
  // Persistent compatibility/restart caches. Pressure, temperature, and sound
  // speed are not independent conserved authority; hydro/source/scheduler
  // synchronization refreshes them from the accepted thermodynamic state.
  // Removing these lanes requires an explicit restart/schema migration.
  AlignedVector<double> pressure_code;
  AlignedVector<double> internal_energy_code;
  // Conserved gas metal mass. Metallicity is derived as metal_mass_code / cell mass.
  AlignedVector<double> metal_mass_code;
  AlignedVector<double> temperature_code;
  AlignedVector<double> sound_speed_code;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
};

struct StarParticleSidecar {
  // Stellar-formation metadata decoupled from common particle skeleton.
  AlignedVector<std::uint32_t> particle_index;
  AlignedVector<double> formation_scale_factor;
  AlignedVector<double> birth_mass_code;
  AlignedVector<double> metallicity_mass_fraction;
  // Immutable decomposition-invariant birth identity.
  AlignedVector<std::uint64_t> birth_key;
  AlignedVector<std::uint64_t> parent_gas_cell_id;
  AlignedVector<std::uint64_t> birth_tick;
  AlignedVector<std::uint32_t> birth_ordinal;
  // Explicit stellar evolution bookkeeping lanes for auditable enrichment.
  AlignedVector<double> stellar_age_years_last;
  AlignedVector<double> stellar_returned_mass_cumulative_code;
  AlignedVector<double> stellar_returned_metals_cumulative_code;
  // Newly synthesized metals are tracked separately from total ejected metals.
  AlignedVector<double> stellar_newly_synthesized_metals_cumulative_code;
  AlignedVector<double> stellar_feedback_energy_cumulative_erg;
  // Restart- and migration-authoritative unresolved enrichment budgets.
  AlignedVector<double> enrichment_carry_mass_code;
  AlignedVector<double> enrichment_carry_metals_code;
  AlignedVector<double> enrichment_carry_feedback_energy_erg;
  AlignedVector<double> enrichment_carry_momentum_code;
  AlignedVector<double> stellar_deposited_mass_cumulative_code;
  AlignedVector<double> stellar_deposited_metals_cumulative_code;
  AlignedVector<double> stellar_deposited_feedback_energy_cumulative_erg;
  std::array<AlignedVector<double>, 3> stellar_returned_mass_channel_cumulative_code;
  std::array<AlignedVector<double>, 3> stellar_returned_metals_channel_cumulative_code;
  std::array<AlignedVector<double>, 3> stellar_feedback_energy_channel_cumulative_erg;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
};

struct BlackHoleParticleSidecar {
  // Black-hole subgrid metadata sidecar.
  AlignedVector<std::uint32_t> particle_index;
  AlignedVector<std::uint32_t> host_cell_index;
  AlignedVector<double> subgrid_mass_code;
  AlignedVector<double> accretion_rate_code;
  AlignedVector<double> feedback_energy_code;
  AlignedVector<double> eddington_ratio;
  AlignedVector<double> cumulative_accreted_mass_code;
  AlignedVector<double> cumulative_feedback_energy_code;
  AlignedVector<double> duty_cycle_active_time_code;
  AlignedVector<double> duty_cycle_total_time_code;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
};

struct TracerParticleSidecar {
  // Tracer attachment metadata sidecar.
  AlignedVector<std::uint32_t> particle_index;
  AlignedVector<std::uint64_t> parent_particle_id;
  AlignedVector<std::uint64_t> injection_step;
  AlignedVector<std::uint32_t> host_cell_index;
  AlignedVector<double> mass_fraction_of_host;
  AlignedVector<double> last_host_mass_code;
  AlignedVector<double> cumulative_exchanged_mass_code;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
};

inline constexpr std::uint32_t kInvalidGasCellRow = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::size_t kMaxLocalParticleCount = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::size_t kMaxLocalCellCount = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::size_t kMaxLocalPatchCount = std::numeric_limits<std::uint32_t>::max();


[[nodiscard]] inline std::size_t checkedLocalCount(
    std::size_t count,
    std::size_t max_count,
    std::string_view kind,
    std::string_view context) {
  if (count > max_count) {
    throw std::length_error(
        std::string(context) + ": local " + std::string(kind) +
        " count exceeds uint32 index capacity; repartition/redistribute the domain");
  }
  return count;
}

[[nodiscard]] inline std::size_t checkedLocalCountAdd(
    std::size_t lhs,
    std::size_t rhs,
    std::size_t max_count,
    std::string_view kind,
    std::string_view context) {
  const std::size_t total = checkedSizeAdd(lhs, rhs, context);
  return checkedLocalCount(total, max_count, kind, context);
}

[[nodiscard]] inline std::uint32_t checkedLocalRow(
    std::size_t row,
    std::size_t max_count,
    std::string_view kind,
    std::string_view context) {
  if (row >= max_count) {
    throw std::length_error(
        std::string(context) + ": local " + std::string(kind) +
        " row exceeds uint32 row space; repartition/redistribute the domain");
  }
  return checkedIntegralNarrow<std::uint32_t>(row, context);
}

[[nodiscard]] inline std::uint32_t checkedLocalParticleRow(
    std::size_t row,
    std::string_view context) {
  return checkedLocalRow(row, kMaxLocalParticleCount, "particle", context);
}

[[nodiscard]] inline std::uint32_t checkedLocalCellRow(
    std::size_t row,
    std::string_view context) {
  return checkedLocalRow(row, kMaxLocalCellCount, "gas-cell", context);
}

[[nodiscard]] inline std::uint32_t checkedLocalPatchRow(
    std::size_t row,
    std::string_view context) {
  return checkedLocalRow(row, kMaxLocalPatchCount, "AMR patch", context);
}

[[nodiscard]] inline std::uint32_t checkedLocalPatchCellCount(
    std::size_t count,
    std::string_view context) {
  (void)checkedLocalCount(count, kMaxLocalCellCount, "AMR patch cell", context);
  return checkedIntegralNarrow<std::uint32_t>(count, context);
}

struct GasCellIdentityRecord {
  // Design-seam record for future AMR/moving-mesh gas ownership.
  // gas_cell_id is the stable identity and must not be derived from a particle row index.
  // A zero gas_cell_id is reserved as an uninitialized sentinel and is rejected by GasCellIdentityMap.
  std::uint64_t gas_cell_id = 0;
  std::optional<std::uint64_t> parent_particle_id;
  std::uint64_t owning_patch_id = 0;
  std::uint32_t local_cell_row = 0;
};

class GasCellIdentityMap {
 public:
  // Authoritative production row-space for gas-cell identity. Dense local rows remain transient
  // indexing; gas_cell_id is the stable key across reorder, restart, split/merge, and migration.
  // Lookup indices are rebuilt atomically on
  // assign(), and generation() changes after every successful mutation so future production views can
  // reject stale local-row mappings.
  void assign(std::vector<GasCellIdentityRecord> records);
  // Restart-authoritative import path: restore validated records together with
  // the generation value persisted at write time, so stale view checks see the
  // same identity epoch after reload. Normal runtime mutations must keep using
  // assign()/clear(), which bump the generation.
  void assignWithGeneration(std::vector<GasCellIdentityRecord> records, std::uint64_t generation);
  void clear() noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool empty() const noexcept;
  [[nodiscard]] std::uint64_t generation() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
  [[nodiscard]] bool coversDenseLocalRows(std::size_t cell_count) const noexcept;
  void requireCoversDenseLocalRows(std::size_t cell_count, std::string_view caller) const;
  [[nodiscard]] std::span<const GasCellIdentityRecord> records() const noexcept;
  [[nodiscard]] const GasCellIdentityRecord* findByGasCellId(std::uint64_t gas_cell_id) const noexcept;
  [[nodiscard]] const GasCellIdentityRecord* findByLocalRow(std::uint32_t local_cell_row) const noexcept;
  [[nodiscard]] std::optional<std::uint32_t> rowForGasCellId(std::uint64_t gas_cell_id) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> gasCellIdForLocalRow(std::uint32_t local_cell_row) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> parentParticleIdForGasCellId(std::uint64_t gas_cell_id) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> owningPatchIdForGasCellId(std::uint64_t gas_cell_id) const noexcept;
  [[nodiscard]] std::vector<std::uint32_t> rowsForParentParticleId(std::uint64_t parent_particle_id) const;
  [[nodiscard]] std::vector<std::uint32_t> rowsForPatch(std::uint64_t owning_patch_id) const;
  // Exact owned bytes for the canonical record vector plus a conservative
  // bucket/node model for the two derived unordered lookup tables. The latter
  // is intentionally conservative so MemoryGovernor baseline reconciliation
  // does not omit identity-index residency hidden behind std::unordered_map.
  [[nodiscard]] std::uint64_t recordsCurrentSizeBytes() const;
  [[nodiscard]] std::uint64_t recordsOwnedCapacityBytes() const;
  [[nodiscard]] std::uint64_t lookupOwnedBytesConservative() const;

 private:
  bool rebuildLookupTables();

  std::vector<GasCellIdentityRecord> m_records;
  std::unordered_map<std::uint64_t, std::size_t> m_index_by_gas_cell_id;
  std::unordered_map<std::uint32_t, std::size_t> m_index_by_local_row;
  std::uint64_t m_generation = 0;
};

// Build a dense new-row -> old-row remapping by stable gas_cell_id. New cells that are absent from
// old_map are marked with kInvalidGasCellRow so callers must deliberately initialize their hydro state.
[[nodiscard]] std::vector<std::uint32_t> buildGasCellNewToOldRowMap(
    const GasCellIdentityMap& old_map,
    const GasCellIdentityMap& new_map);

struct PatchSoa {
  // AMR patch descriptors and contiguous cell ranges [first_cell, first_cell + cell_count).
  AlignedVector<std::uint64_t> patch_id;
  AlignedVector<std::int32_t> level;
  AlignedVector<std::uint32_t> first_cell;
  AlignedVector<std::uint32_t> cell_count;
  // Restart-authoritative patch geometry. Zero extents/dimensions mark a legacy
  // non-AMR descriptor; production AMR hydro requires these lanes to be populated.
  AlignedVector<std::uint64_t> parent_patch_id;
  AlignedVector<std::uint64_t> morton_key;
  AlignedVector<double> origin_x_comoving;
  AlignedVector<double> origin_y_comoving;
  AlignedVector<double> origin_z_comoving;
  AlignedVector<double> extent_x_comoving;
  AlignedVector<double> extent_y_comoving;
  AlignedVector<double> extent_z_comoving;
  AlignedVector<std::uint16_t> cell_dim_x;
  AlignedVector<std::uint16_t> cell_dim_y;
  AlignedVector<std::uint16_t> cell_dim_z;
  // Authoritative AMR patch owner for distributed rebalancing. Patch payloads remain
  // contiguous in CellSoa; this lane is the ownership contract used by load-balance
  // planning and restart, not transient exchange scratch.
  AlignedVector<std::uint32_t> owning_rank;

  void resize(std::size_t count);
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool isConsistent() const noexcept;
};

// Authoritative persistent face-integrated comoving magnetic flux for MHD runs.
// This is a core-owned storage lane: it records shapes and bytes only, never an
// MHD algorithm or a second cell-centred magnetic authority. The MHD module
// (cosmosim::mhd) reads/writes it through documented offsets. A patch record is
// keyed by (patch_id, geometry_generation); the flux lanes are concatenated per
// axis with the offsets stored in each record. Empty for non-MHD runs.
struct MagneticFacePatchRecord {
  std::uint64_t patch_id = 0U;
  std::uint64_t geometry_generation = 0U;
  std::int32_t level = 0;
  std::uint32_t nx = 0U;
  std::uint32_t ny = 0U;
  std::uint32_t nz = 0U;
  double origin_x_comoving = 0.0;
  double origin_y_comoving = 0.0;
  double origin_z_comoving = 0.0;
  double cell_width_x_comoving = 0.0;
  double cell_width_y_comoving = 0.0;
  double cell_width_z_comoving = 0.0;
  std::uint64_t flux_x_offset = 0U;
  std::uint64_t flux_y_offset = 0U;
  std::uint64_t flux_z_offset = 0U;
};

struct MagneticFaceSoa {
  // Schema contract identifier written to restart/snapshot provenance.
  std::string contract = "chui_mhd_face_flux_v1";
  // Optional SHA-256 of the coefficient/provider table used for the run.
  std::string coefficient_table_sha256;
  // Divergence diagnostic at the last committed step (dimensionless).
  double divergence_max_normalized = 0.0;
  std::vector<MagneticFacePatchRecord> patches;
  // Flat authoritative flux lanes (comoving code units); sizes are inferred
  // from the patch records and must match exactly.
  AlignedVector<double> face_flux_x_comoving;
  AlignedVector<double> face_flux_y_comoving;
  AlignedVector<double> face_flux_z_comoving;

  [[nodiscard]] bool empty() const noexcept {
    return patches.empty() && face_flux_x_comoving.empty() &&
        face_flux_y_comoving.empty() && face_flux_z_comoving.empty();
  }
  void clear() noexcept {
    patches.clear();
    face_flux_x_comoving.clear();
    face_flux_y_comoving.clear();
    face_flux_z_comoving.clear();
    coefficient_table_sha256.clear();
    divergence_max_normalized = 0.0;
  }
  [[nodiscard]] bool isConsistent() const noexcept;
};

// CHUI-RT-BH-AGN-REF-v1 (RT01, amendment A3): authoritative persistent
// radiation moments for on-the-fly multigroup M1 transport. Core-owned
// storage lane only (shapes and bytes; no RT algorithm). One record per
// authoritative LEAF patch, keyed by (patch_id, geometry_generation); cell
// order inside a record is the x-fastest lattice
// index ix + nx (iy + ny iz). Gas rows of a patch may be stored in any order,
// so RT cells are matched to rows by cell centre. Lanes are group-major per patch:
//   value(record, g, c) = lane[record.value_offset + g * ncell + c].
// Stored convention: comoving moment densities E_comov = a^4 E_phys,
// F_comov = a^4 F_phys at PHYSICAL group edges (RT companion section 4);
// scale_factor records the a of the last commit. fp64 only. Empty (zero
// bytes) when radiation is disabled. Covered parents, ghosts and stage
// copies are never stored here.
struct RadiationPatchRecord {
  std::uint64_t patch_id = 0U;
  std::uint64_t geometry_generation = 0U;
  std::int32_t level = 0;
  std::uint32_t nx = 0U;
  std::uint32_t ny = 0U;
  std::uint32_t nz = 0U;
  double origin_x_comoving = 0.0;
  double origin_y_comoving = 0.0;
  double origin_z_comoving = 0.0;
  double cell_width_x_comoving = 0.0;
  double cell_width_y_comoving = 0.0;
  double cell_width_z_comoving = 0.0;
  std::uint64_t value_offset = 0U;  // into each lane; slice length group_count * nx * ny * nz
};

struct RadiationMomentSoa {
  std::string contract = "chui_rt_m1_moments_v1";
  std::string spectral_profile;      // e.g. "ionizing3"
  std::string spectral_definition_sha256;  // hash of edges + within-group shape + quadrature
  std::uint32_t group_count = 0U;
  std::vector<double> group_edges_ev;  // group_count + 1 physical edges (empty for grey)
  double c_hat_over_c = 1.0;
  double scale_factor = 1.0;
  std::vector<RadiationPatchRecord> patches;
  AlignedVector<double> energy_density_comoving;
  AlignedVector<double> flux_x_comoving;
  AlignedVector<double> flux_y_comoving;
  AlignedVector<double> flux_z_comoving;

  // Photochemistry rounding remainder (/state/radiation group v2): the part of
  // each H/He species mass the composition lanes cannot hold, in lane (mass)
  // units. Cell-major, k_species_remainder_count values per radiation cell in
  // the order HI, HII, HeI, HeII, HeIII; see radiation_remainder.hpp. Empty
  // means zero everywhere (grey RT, fresh runs, version 1 checkpoints).
  static constexpr std::size_t k_species_remainder_count = 5U;
  AlignedVector<double> species_remainder_mass_code;

  // First remainder value of a record (value_offset counts cells x groups).
  [[nodiscard]] std::size_t speciesRemainderOffset(const RadiationPatchRecord& record) const noexcept {
    return static_cast<std::size_t>(record.value_offset / group_count) * k_species_remainder_count;
  }

  // Continuation v03 (A05-07): physical speed of light in code units, a
  // configuration MIRROR set by the RT owner each epoch (not persisted; 0 =
  // unknown). Used only to validate the physical flux cone |F| <= c E of
  // inbound migrated moments.
  double speed_of_light_code = 0.0;

  // No local payload (no records and no moment lanes). This is NOT "RT
  // disabled": an enabled zero-work rank is empty() but initialized().
  [[nodiscard]] bool empty() const noexcept {
    return patches.empty() && energy_density_comoving.empty() && flux_x_comoving.empty() &&
        flux_y_comoving.empty() && flux_z_comoving.empty() && species_remainder_mass_code.empty();
  }
  // Continuation v03 (A05-07): RT model identity is present (group count and
  // spectral hash), independent of local cells. Every rank of an RT run is
  // initialized at startup; schema selection, science output, migration and
  // regrid key on this predicate, never on empty().
  [[nodiscard]] bool initialized() const noexcept {
    return group_count > 0U && !spectral_definition_sha256.empty();
  }
  void clear() noexcept {
    patches.clear();
    energy_density_comoving.clear();
    flux_x_comoving.clear();
    flux_y_comoving.clear();
    flux_z_comoving.clear();
    species_remainder_mass_code.clear();
    group_edges_ev.clear();
    spectral_profile.clear();
    spectral_definition_sha256.clear();
    group_count = 0U;
  }
  [[nodiscard]] bool isConsistent() const noexcept;
};

struct SpeciesContainer {
  // Explicit species counts; used as an auditable ownership ledger.
  std::array<std::uint64_t, k_particle_species_count> count_by_species{};

  [[nodiscard]] std::uint64_t totalCount() const noexcept;
  [[nodiscard]] bool isConsistentWith(const ParticleSidecar& sidecar) const noexcept;
};

struct ParticleSpeciesIndex {
  enum class Representation : std::uint8_t { kMaterialized = 0, kHomogeneousDmoIdentity = 1 };
  // Explicit species-local to global particle index mapping for generic states.
  std::array<AlignedVector<std::uint32_t>, k_particle_species_count> global_index_by_species;
  AlignedVector<std::uint32_t> local_index_by_global;
  Representation representation = Representation::kMaterialized;
  std::uint32_t identity_count = 0;

  void rebuild(const ParticleSidecar& sidecar);
  void setHomogeneousDmoIdentity(std::uint32_t particle_count);
  [[nodiscard]] std::size_t count(ParticleSpecies species) const;
  [[nodiscard]] std::span<const std::uint32_t> globalIndices(ParticleSpecies species) const;
  [[nodiscard]] std::uint32_t localIndex(std::uint32_t global_index) const;
  [[nodiscard]] std::uint32_t globalIndex(ParticleSpecies species, std::uint32_t local_index) const;
};

struct StateMetadata {
  // Schema/provenance fields that must remain stable across restart/snapshot workflows.
  std::uint32_t schema_version = 3;
  std::string run_name = "cosmosim_run";
  std::uint64_t normalized_config_hash = 0;
  std::string normalized_config_hash_hex;
  std::uint64_t step_index = 0;
  double scale_factor = 1.0;
  std::string snapshot_stem = "snapshot";
  std::string restart_stem = "restart";

  [[nodiscard]] std::string serialize() const;
  [[nodiscard]] static StateMetadata deserialize(std::string_view text);
};

enum class ModuleSidecarRequirementKind : std::uint8_t {
  kSparse = 0,
  kSpeciesMask = 1,
  kGasDensityAtLeast = 2,
  kBlackHoleAccretionAtLeast = 3,
  kParticleFlagMask = 4,
};

struct ModuleSidecarRequirement {
  // Structured coverage contract for particle-indexed module sidecars.
  // kSparse means optional rows.  kSpeciesMask reproduces the legacy mask.
  // Other predicates are evaluated against the authoritative particle/gas/BH
  // state during pack/commit so modules can require rows only for physically
  // active subsets instead of every particle of a species.
  ModuleSidecarRequirementKind kind = ModuleSidecarRequirementKind::kSparse;
  std::uint32_t species_mask = 0;
  std::uint32_t particle_flags_mask = 0;
  double threshold_code = 0.0;
};

struct ModuleSidecarBlock {
  // Opaque module payload with an independent schema version. Non-particle-indexed
  // blocks are run/module persistent state and are preserved as whole blocks.
  std::string module_name;
  std::uint32_t schema_version = 1;
  std::vector<std::byte> payload;

  // Optional particle-indexed row layout for module-owned persistent particle
  // sidecars. When enabled, each row is keyed by stable particle_id and the
  // corresponding byte slice must migrate with that particle.
  bool particle_indexed = false;
  std::uint32_t row_stride_bytes = 0;
  std::vector<std::uint64_t> particle_id_by_row;

  // Legacy unconditional species mask retained for compatibility. Structured
  // requirement is ORed with this mask when deciding whether a row is required.
  std::uint32_t required_species_mask = 0;
  ModuleSidecarRequirement requirement{};

  [[nodiscard]] bool isParticleIndexed() const noexcept;
  [[nodiscard]] bool requiresSpecies(ParticleSpecies species) const noexcept;
  [[nodiscard]] std::size_t rowCount() const noexcept;
  [[nodiscard]] std::span<const std::byte> rowPayload(std::size_t row) const;
};

struct ModuleParticleSidecarPayload {
  std::string module_name;
  std::uint32_t schema_version = 1;
  std::uint32_t row_stride_bytes = 0;
  std::uint32_t required_species_mask = 0;
  ModuleSidecarRequirement requirement{};
  std::vector<std::byte> payload;
};

namespace detail {
// Pass 18C1 (R18-02): every allocation of the module-sidecar registry
// STRUCTURE (bucket arrays, map nodes, node keys, validation scratch) goes
// through this stateless allocator. While a
// ModuleSidecarRegistry::StructuralGrowthLimit is active on the calling
// thread, a request that would exceed the admitted bytes throws
// MemoryAdmissionError BEFORE operator new is called, so the admission is
// enforced rather than checked after the fact. Without an active limit the
// allocator is plain operator new/delete (legacy callers are unchanged).
[[nodiscard]] void* allocateModuleSidecarRegistryStorage(std::size_t bytes, std::size_t alignment);
void deallocateModuleSidecarRegistryStorage(void* pointer, std::size_t bytes, std::size_t alignment) noexcept;

template <class T>
struct ModuleSidecarRegistryAllocator {
  using value_type = T;
  using is_always_equal = std::true_type;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;
  ModuleSidecarRegistryAllocator() noexcept = default;
  template <class U>
  ModuleSidecarRegistryAllocator(const ModuleSidecarRegistryAllocator<U>&) noexcept {}
  [[nodiscard]] T* allocate(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
    return static_cast<T*>(allocateModuleSidecarRegistryStorage(count * sizeof(T), alignof(T)));
  }
  void deallocate(T* pointer, std::size_t count) noexcept {
    deallocateModuleSidecarRegistryStorage(pointer, count * sizeof(T), alignof(T));
  }
  template <class U>
  friend bool operator==(const ModuleSidecarRegistryAllocator&, const ModuleSidecarRegistryAllocator<U>&) noexcept {
    return true;
  }
};
}  // namespace detail

class ModuleSidecarRegistry {
 private:
  template <class T>
  using StructureAllocator = detail::ModuleSidecarRegistryAllocator<T>;
  using Key = std::basic_string<char, std::char_traits<char>, StructureAllocator<char>>;
  // Pass 09 (M08-02): transparent hashing so find/erase never construct a
  // temporary key (no allocation before a transactional lease).
  struct TransparentStringHash {
    using is_transparent = void;
    [[nodiscard]] std::size_t operator()(std::string_view value) const noexcept {
      return std::hash<std::string_view>{}(value);
    }
  };
  using BlockMap = std::unordered_map<Key, ModuleSidecarBlock, TransparentStringHash, std::equal_to<>,
                                      StructureAllocator<std::pair<const Key, ModuleSidecarBlock>>>;

 public:
  // Pass 18C1 (R18-02): RAII admission window for registry structure
  // growth on the calling thread. Every structure allocation made while it
  // is alive is charged against `admitted_bytes` (monotonically: frees do
  // not refund) and a request that would exceed it throws
  // MemoryAdmissionError before any memory is obtained. Callers hold a
  // governor lease of at least `admitted_bytes` for the whole lifetime of
  // the storage it admits. Limits do not nest (std::logic_error).
  class StructuralGrowthLimit {
   public:
    explicit StructuralGrowthLimit(std::uint64_t admitted_bytes);
    ~StructuralGrowthLimit() noexcept;
    StructuralGrowthLimit(const StructuralGrowthLimit&) = delete;
    StructuralGrowthLimit& operator=(const StructuralGrowthLimit&) = delete;
    StructuralGrowthLimit(StructuralGrowthLimit&&) = delete;
    StructuralGrowthLimit& operator=(StructuralGrowthLimit&&) = delete;
    [[nodiscard]] std::uint64_t admittedBytes() const noexcept { return m_admitted_bytes; }
    [[nodiscard]] std::uint64_t chargedBytes() const noexcept { return m_charged_bytes; }

   private:
    friend void* detail::allocateModuleSidecarRegistryStorage(std::size_t, std::size_t);
    std::uint64_t m_admitted_bytes = 0U;
    std::uint64_t m_charged_bytes = 0U;
  };

  // Insert or replace sidecar payload for a module.
  void upsert(ModuleSidecarBlock block);
  void clear() noexcept;
  // Continuation v03 (A05-09): remove one module block (transactional
  // restore of a block that did not exist before the transaction).
  void erase(std::string_view module_name);
  [[nodiscard]] const ModuleSidecarBlock* find(std::string_view module_name) const;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] std::vector<const ModuleSidecarBlock*> blocksSortedByName() const;

  // Pass 03 (E03) / Pass 18C1 (R18-02): two-phase publication of one module
  // block. prepare() performs EVERY fallible step (validation and, for a
  // module not yet present, construction of the map node AND of a PRIVATE
  // replacement bucket table sized for size()+1) without changing any
  // visible block and without touching the live table: a discarded prepared
  // block therefore leaves no retained growth in the live registry.
  // publish() installs the staged block with no allocation, validation or
  // throw (swap into the existing slot; or relink every live node into the
  // pre-sized private table, insert the staged node, and swap the tables).
  // A prepared block must be published or discarded before any other
  // insertion into this registry; publish() verifies the binding and the
  // slot state with noexcept checks and terminates on a contract violation
  // instead of publishing partially. Element addresses are preserved.
  class PreparedBlock {
   public:
    PreparedBlock() = default;
    PreparedBlock(PreparedBlock&&) noexcept = default;
    PreparedBlock& operator=(PreparedBlock&&) noexcept = default;
    PreparedBlock(const PreparedBlock&) = delete;
    PreparedBlock& operator=(const PreparedBlock&) = delete;
    [[nodiscard]] bool valid() const noexcept { return m_owner != nullptr; }
    [[nodiscard]] std::uint64_t ownedPayloadBytes() const;
    // Exact change of the owner's structuralOwnedBytes() caused by
    // publish(): replacement bucket heap minus the live bucket heap at
    // prepare (the replacement is never smaller) plus the node and its heap
    // key. Zero for an existing module.
    [[nodiscard]] std::uint64_t structuralBytesOnPublish() const noexcept;
    // Physical structure bytes this prepared block holds privately until it
    // is published or destroyed (replacement bucket heap, node, heap key).
    [[nodiscard]] std::uint64_t privateStructuralBytes() const noexcept;

   private:
    friend class ModuleSidecarRegistry;
    const ModuleSidecarRegistry* m_owner = nullptr;
    bool m_existing = false;
    std::size_t m_size_at_prepare = 0U;
    std::size_t m_owner_bucket_count_at_prepare = 0U;
    ModuleSidecarBlock m_block;   // existing module: swapped into the slot
    BlockMap::node_type m_node;   // new module: inserted as a node
    BlockMap m_replacement;       // new module: private pre-sized table
  };
  // Several blocks that must become visible together (RBA-F06). Two blocks
  // prepared one by one for modules not yet present each size their private
  // table for size()+1, so the second publish() cannot follow the first.
  // prepareGroup() performs every fallible step for all of them; publish()
  // then installs all with no allocation, validation or throw. Same rules as
  // PreparedBlock otherwise. Module names in one group must be distinct.
  class PreparedGroup {
   public:
    PreparedGroup() = default;
    PreparedGroup(PreparedGroup&&) noexcept = default;
    PreparedGroup& operator=(PreparedGroup&&) noexcept = default;
    PreparedGroup(const PreparedGroup&) = delete;
    PreparedGroup& operator=(const PreparedGroup&) = delete;
    [[nodiscard]] bool valid() const noexcept { return m_owner != nullptr; }

   private:
    friend class ModuleSidecarRegistry;
    const ModuleSidecarRegistry* m_owner = nullptr;
    std::size_t m_size_at_prepare = 0U;
    std::vector<ModuleSidecarBlock> m_existing;  // swapped into their slots
    std::vector<BlockMap::node_type> m_nodes;    // inserted as new nodes
    BlockMap m_replacement;                      // private table sized for size()+new
  };
  [[nodiscard]] PreparedGroup prepareGroup(std::vector<ModuleSidecarBlock> blocks);
  void publish(PreparedGroup& prepared) noexcept;

  // Legacy entry: structure allocations are charged to the caller's active
  // StructuralGrowthLimit, if any, and are otherwise unbounded.
  [[nodiscard]] PreparedBlock prepare(ModuleSidecarBlock block);
  // Pass 18C1 (R18-02): enforced entry. Every structure allocation of this
  // prepare (validation scratch, replacement table, node, key) is admitted
  // against `admitted_structural_bytes` before it is made; exceeding it
  // throws MemoryAdmissionError with the live registry unchanged.
  [[nodiscard]] PreparedBlock prepare(ModuleSidecarBlock block, std::uint64_t admitted_structural_bytes);
  void publish(PreparedBlock& prepared) noexcept;
  // Pass 18C1: moves a block out of this registry (node extraction; no
  // allocation). Returns std::nullopt when the module is absent. Used to
  // hand a private candidate's controller block to the live registry
  // without a second copy of its payload.
  [[nodiscard]] std::optional<ModuleSidecarBlock> take(std::string_view module_name) noexcept;

  // Pass 17A1 (M16-05/M16-06): retained heap of the registry structure
  // itself (bucket array when heap-allocated, one node per block modelled as
  // value_type plus two links, heap node-key strings; the block's own
  // payload/rows are reported per block). Accounted by
  // collectSimulationMemoryReport as "module_sidecar.registry_structure".
  [[nodiscard]] std::uint64_t structuralOwnedBytes() const noexcept;
  // Pass 18C1: admission bytes for prepare() of a block named `module_name`
  // that is not particle-indexed: the private replacement bucket array
  // (3x the needed count plus 16 slots, covering any conforming growth
  // policy), the node and its key. Zero for an existing module. Enforced by
  // prepare(block, admitted) through the bounded structure allocator.
  [[nodiscard]] std::uint64_t insertionStructuralBoundBytes(std::string_view module_name) const noexcept;
  // insertionStructuralBoundBytes(block.module_name) plus the bounded
  // duplicate-ID validation scratch of a particle-indexed block.
  [[nodiscard]] std::uint64_t structuralAdmissionBytes(const ModuleSidecarBlock& block) const noexcept;
  // Throws MemoryAdmissionError when the structure retained after prepare()
  // grew by more than `admitted_growth_bytes` relative to `structural_before`
  // (verification only; since 18C1 prepare() never grows the live table).
  void checkPreparedStructuralGrowth(std::uint64_t structural_before,
                                     std::uint64_t admitted_growth_bytes) const;

 private:
  BlockMap m_sidecars;
};

// Pass 09 (M08-02): retained heap capacity of one sidecar block (strings,
// payload, particle-id rows) plus its object size; the quantity a
// transactional snapshot of the block must lease.
[[nodiscard]] std::uint64_t moduleSidecarBlockOwnedBytes(const ModuleSidecarBlock& block) noexcept;

struct ParticleTransferPacket {
  // Species-specific transfer packet for MPI or host-device staging.
  ParticleSpecies species = ParticleSpecies::kDarkMatter;
  AlignedVector<std::uint64_t> particle_id;
  AlignedVector<double> position_x_comoving;
  AlignedVector<double> position_y_comoving;
  AlignedVector<double> position_z_comoving;
  AlignedVector<double> velocity_x_peculiar;
  AlignedVector<double> velocity_y_peculiar;
  AlignedVector<double> velocity_z_peculiar;
  AlignedVector<double> mass_code;
  // Derived timestep mirror copied from scheduler authority for transfer locality only.
  // Receiver-side scheduler remap/rebuild must validate or overwrite this lane
  // before exact continuation.
  AlignedVector<std::uint8_t> time_bin;
  AlignedVector<std::uint32_t> owning_rank;
  AlignedVector<double> last_drift_time_code;
  AlignedVector<double> last_drift_scale_factor;
};



struct PendingFluxRegisterRecord {
  std::uint64_t register_key = 0;
  std::uint64_t coarse_patch_id = 0;
  std::uint64_t coarse_gas_cell_id = 0;
  std::size_t coarse_cell_index = 0;
  std::uint8_t level = 0;
  std::uint8_t axis = 0;
  std::uint8_t orientation = 0;
  double expected_area_comov = 0.0;
  double coarse_area_accumulated_comov = 0.0;
  double fine_area_accumulated_comov = 0.0;
  double interval_start_code = 0.0;
  double interval_end_code = 0.0;
  double coarse_dt_code = 0.0;
  std::uint32_t expected_fine_substeps = 1;
  std::uint32_t completed_fine_substeps = 0;
  std::uint64_t fine_substep_coverage_mask = 0;
  std::uint32_t coarse_face_count = 0;
  std::uint32_t fine_face_count = 0;
  std::uint64_t gas_cell_identity_generation = 0;
  std::uint64_t patch_geometry_generation = 0;
  double coarse_mass_flux_integral_code = 0.0;
  double coarse_momentum_x_flux_integral_code = 0.0;
  double coarse_momentum_y_flux_integral_code = 0.0;
  double coarse_momentum_z_flux_integral_code = 0.0;
  double coarse_total_energy_flux_integral_code = 0.0;
  double coarse_metal_mass_flux_integral_code = 0.0;
  double fine_mass_flux_integral_code = 0.0;
  double fine_momentum_x_flux_integral_code = 0.0;
  double fine_momentum_y_flux_integral_code = 0.0;
  double fine_momentum_z_flux_integral_code = 0.0;
  double fine_total_energy_flux_integral_code = 0.0;
  double fine_metal_mass_flux_integral_code = 0.0;

  [[nodiscard]] bool hasCoarseContribution() const noexcept { return coarse_face_count > 0U; }
  [[nodiscard]] bool hasCompleteFineSubstepCoverage() const noexcept {
    return expected_fine_substeps > 0U && completed_fine_substeps >= expected_fine_substeps;
  }
  [[nodiscard]] bool isComplete() const noexcept {
    return hasCoarseContribution() && hasCompleteFineSubstepCoverage();
  }
};

struct AmrTemporalBoundaryHistoryCellRecord {
  // Stable, row-order-independent source identity for one coarse patch cell.
  std::uint64_t gas_cell_id = 0;
  std::size_t patch_local_cell = 0;
  double start_mass_density_comoving = 0.0;
  double start_momentum_density_x_comoving = 0.0;
  double start_momentum_density_y_comoving = 0.0;
  double start_momentum_density_z_comoving = 0.0;
  double start_total_energy_density_comoving = 0.0;
  double start_metal_mass_density_comoving = 0.0;
  double end_mass_density_comoving = 0.0;
  double end_momentum_density_x_comoving = 0.0;
  double end_momentum_density_y_comoving = 0.0;
  double end_momentum_density_z_comoving = 0.0;
  double end_total_energy_density_comoving = 0.0;
  double end_metal_mass_density_comoving = 0.0;
  // P1-55-01 / H02 (restart v25): dual-energy auxiliary internal-energy
  // density rho*e (comoving, same convention as the total energy density) at
  // the interval endpoints, captured from the canonical specific internal
  // energy. Temporal coarse->fine ghosts interpolate it with the SAME alpha
  // as the conserved state. NaN = unknown (e <= 0 at capture, or a history
  // restored from a pre-v25 checkpoint): such ghosts are explicitly invalid
  // and the solver's E - K fallback is counted. Appended last.
  double start_internal_energy_density_comoving = std::numeric_limits<double>::quiet_NaN();
  double end_internal_energy_density_comoving = std::numeric_limits<double>::quiet_NaN();
};

struct AmrTemporalBoundaryHistoryRecord {
  // Persistent coarse-to-fine temporal boundary interval.  Geometry and cell
  // identities are stored explicitly so a restart or dense-row reorder cannot
  // turn a history entry into a positional lookup.
  std::uint64_t patch_id = 0;
  std::uint8_t patch_level = 0;
  std::uint64_t patch_geometry_fingerprint = 0;
  std::uint64_t gas_cell_identity_generation = 0;
  double interval_start_code = 0.0;
  double interval_end_code = 0.0;
  bool end_state_valid = false;
  std::vector<AmrTemporalBoundaryHistoryCellRecord> cells;
};

class AmrTemporalBoundaryHistoryStore {
 public:
  [[nodiscard]] bool empty() const noexcept { return m_records.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return m_records.size(); }
  [[nodiscard]] std::uint64_t currentSizeBytes() const;
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const;
  [[nodiscard]] std::span<const AmrTemporalBoundaryHistoryRecord> records() const noexcept { return m_records; }
  [[nodiscard]] std::span<AmrTemporalBoundaryHistoryRecord> mutableRecords() noexcept { return m_records; }
  void clear() noexcept { m_records.clear(); }
  void assign(std::vector<AmrTemporalBoundaryHistoryRecord> records) noexcept { m_records = std::move(records); }
  // Stable compaction retains the outer allocation, destroys retired nested
  // storage and performs no allocations. Negative level retires every record.
  void eraseLevel(int level) noexcept {
    std::erase_if(m_records, [level](const AmrTemporalBoundaryHistoryRecord& record) noexcept {
      return level < 0 || static_cast<int>(record.patch_level) == level;
    });
  }
  [[nodiscard]] const AmrTemporalBoundaryHistoryRecord* findByPatchId(std::uint64_t patch_id) const noexcept {
    for (const auto& record : m_records) {
      if (record.patch_id == patch_id) {
        return &record;
      }
    }
    return nullptr;
  }
  [[nodiscard]] AmrTemporalBoundaryHistoryRecord* findByPatchId(std::uint64_t patch_id) noexcept {
    for (auto& record : m_records) {
      if (record.patch_id == patch_id) {
        return &record;
      }
    }
    return nullptr;
  }
  AmrTemporalBoundaryHistoryRecord& upsertByPatchId(const AmrTemporalBoundaryHistoryRecord& record) {
    if (auto* existing = findByPatchId(record.patch_id); existing != nullptr) {
      *existing = record;
      return *existing;
    }
    m_records.push_back(record);
    return m_records.back();
  }

 private:
  std::vector<AmrTemporalBoundaryHistoryRecord> m_records;
};

class PendingFluxRegisterStore {
 public:
  [[nodiscard]] bool empty() const noexcept { return m_records.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return m_records.size(); }
  [[nodiscard]] std::uint64_t currentSizeBytes() const;
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const;
  [[nodiscard]] std::span<const PendingFluxRegisterRecord> records() const noexcept { return m_records; }
  [[nodiscard]] std::span<PendingFluxRegisterRecord> mutableRecords() noexcept { return m_records; }
  void clear() noexcept { m_records.clear(); }
  void assign(std::vector<PendingFluxRegisterRecord> records) { m_records = std::move(records); }
  [[nodiscard]] const PendingFluxRegisterRecord* findByRegisterKey(std::uint64_t register_key) const noexcept {
    for (const auto& record : m_records) {
      if (record.register_key == register_key) {
        return &record;
      }
    }
    return nullptr;
  }
  [[nodiscard]] PendingFluxRegisterRecord* findByRegisterKey(std::uint64_t register_key) noexcept {
    for (auto& record : m_records) {
      if (record.register_key == register_key) {
        return &record;
      }
    }
    return nullptr;
  }
  PendingFluxRegisterRecord& upsertByRegisterKey(const PendingFluxRegisterRecord& record) {
    if (auto* existing = findByRegisterKey(record.register_key); existing != nullptr) {
      return *existing;
    }
    m_records.push_back(record);
    return m_records.back();
  }
  void eraseCompletedByKey(std::span<const std::uint64_t> register_keys) {
    m_records.erase(
        std::remove_if(
            m_records.begin(),
            m_records.end(),
            [register_keys](const PendingFluxRegisterRecord& record) {
              return std::find(register_keys.begin(), register_keys.end(), record.register_key) != register_keys.end();
            }),
        m_records.end());
  }
  // Erase records whose register_key has been zeroed (successfully applied).
  // This avoids materializing a separate keys vector during pending reflux
  // application.
  void eraseCompleted() noexcept {
    m_records.erase(
        std::remove_if(
            m_records.begin(),
            m_records.end(),
            [](const PendingFluxRegisterRecord& record) {
              return record.register_key == 0U;
            }),
        m_records.end());
  }

 private:
  std::vector<PendingFluxRegisterRecord> m_records;
};

struct GasCellMigrationFields {
  std::uint64_t gas_cell_id = 0;
  std::uint8_t has_parent_particle = 0;
  std::uint64_t parent_particle_id = 0;
  std::uint64_t owning_patch_id = 0;
  std::uint32_t destination_local_cell_row = kInvalidGasCellRow;
  std::uint64_t gas_cell_identity_generation = 0;
  std::uint64_t ghost_hydro_epoch = 0;
  double center_x_comoving = 0.0;
  double center_y_comoving = 0.0;
  double center_z_comoving = 0.0;
  double cell_mass_code = 0.0;
  std::uint8_t cell_time_bin = 0;
  std::uint32_t patch_index = 0;
  double velocity_x_peculiar = 0.0;
  double velocity_y_peculiar = 0.0;
  double velocity_z_peculiar = 0.0;
  double density_code = 0.0;
  double pressure_code = 0.0;
  double internal_energy_code = 0.0;
  double metal_mass_code = 0.0;
  double temperature_code = 0.0;
  double sound_speed_code = 0.0;
  // CHUI Part 2: packed composition row (GasCompositionSidecar::packRow);
  // empty when composition is disabled, so legacy/DMO records allocate
  // nothing. The width is validated against the receiving layout.
  std::vector<double> composition_payload;
};

struct GasCellMigrationRecord {
  // Standalone gas-cell ownership payload keyed by gas_cell_id. This is separate
  // from ParticleMigrationRecord so parentless and split/merged cells can migrate
  // without inventing a particle parent.
  std::uint32_t owning_rank = 0;
  GasCellMigrationFields fields{};
};

struct GasCellStaleGhostRecord {
  std::uint64_t gas_cell_id = 0;
  std::uint32_t local_cell_row = kInvalidGasCellRow;
  std::uint64_t gas_cell_identity_generation = 0;
  std::uint64_t ghost_hydro_epoch = 0;
};

struct GasCellMigrationCommit {
  int world_rank = 0;
  std::uint64_t expected_gas_cell_identity_generation = 0;
  std::uint64_t expected_ghost_hydro_epoch = 0;
  std::vector<std::uint32_t> outbound_local_cell_rows;
  std::vector<GasCellMigrationRecord> inbound_records;
  std::vector<GasCellStaleGhostRecord> stale_local_ghost_records;
};

struct AmrPatchMigrationFields {
  std::uint64_t patch_id = 0;
  std::uint64_t parent_patch_id = 0;
  std::uint64_t morton_key = 0;
  std::int32_t level = 0;
  std::uint32_t owning_rank = 0;
  std::uint32_t cell_count = 0;
  double origin_x_comoving = 0.0;
  double origin_y_comoving = 0.0;
  double origin_z_comoving = 0.0;
  double extent_x_comoving = 0.0;
  double extent_y_comoving = 0.0;
  double extent_z_comoving = 0.0;
  std::uint16_t cell_dim_x = 0;
  std::uint16_t cell_dim_y = 0;
  std::uint16_t cell_dim_z = 0;
};

struct GasCellSchedulerMigrationRecord {
  std::uint64_t gas_cell_id = 0;
  std::uint8_t bin_index = 0;
  std::uint64_t next_activation_tick = 0;
  std::uint8_t pending_bin_index = 0xFF;
};

struct AmrPatchMigrationRecord {
  // Atomic patch ownership payload. Patch descriptors, every authoritative
  // gas-cell row, scheduler identity, and AMR synchronization state owned by
  // the patch migrate together. Pending reflux records are keyed by the
  // coarse patch/gas-cell identity; temporal histories are keyed by patch_id.
  // Dense-row indices/generations are remapped on destination commit.
  AmrPatchMigrationFields patch{};
  std::vector<GasCellMigrationRecord> gas_cell_records;
  std::vector<GasCellSchedulerMigrationRecord> gas_cell_scheduler_records;
  std::vector<PendingFluxRegisterRecord> pending_flux_register_records;
  std::vector<AmrTemporalBoundaryHistoryRecord> temporal_boundary_history_records;
  // Pass 06 (MHD migration): the AUTHORITATIVE oriented face fluxes of the
  // patch travel with its gas as one ownership transaction. Present iff the
  // source rank holds a magnetic state; the destination refuses a magnetized
  // inbound patch into an unmagnetized state and vice versa. Face values are
  // copied bitwise (shared faces are identical on both owners by the
  // synchronized stepper's reconciliation, so no re-averaging occurs).
  bool has_magnetic_faces = false;
  MagneticFacePatchRecord magnetic_record{};
  // Provider identity of the source layout (restart/bind admission pin), so a
  // destination that held no magnetic state inherits it exactly.
  std::string magnetic_coefficient_table_sha256;
  std::vector<double> magnetic_flux_x_comoving;
  std::vector<double> magnetic_flux_y_comoving;
  std::vector<double> magnetic_flux_z_comoving;
  // Continuation (F03/I03): authoritative RT M1 moments of the patch travel
  // with it (wire v7). Present iff the source holds radiation; the spectral
  // identity must equal the destination's. Lanes are group-major
  // (group_count x cells), bitwise.
  bool has_radiation = false;
  RadiationPatchRecord radiation_record{};
  // Wire v8 (A05-08): radiation epoch (scale factor of the moments) of the
  // source; the destination requires it to equal its own epoch.
  double radiation_scale_factor = 0.0;
  std::string radiation_spectral_sha256;
  std::uint32_t radiation_group_count = 0U;
  std::vector<double> radiation_energy_comoving;
  std::vector<double> radiation_flux_x_comoving;
  std::vector<double> radiation_flux_y_comoving;
  std::vector<double> radiation_flux_z_comoving;
  // Wire v9: photochemistry remainder of the patch (empty = zero).
  std::vector<double> radiation_species_remainder_mass_code;
};

// Pass 09 (M08-04/M07-11): RUN-WIDE magnetic identity of a patch migration.
// Physics enablement and provider identity are never inferred from local
// magnetic-array occupancy or from inbound payloads: an enabled MHD run with
// zero local patches is still magnetized, and a rank receiving its first
// magnetized patch adopts the AGREED provider identity, not the payload's.
struct AmrMagneticMigrationIdentity {
  // False: the caller supplied no identity; any magnetic content (local or
  // inbound) is then refused instead of inferred.
  bool specified = false;
  bool enabled = false;
  // Run-wide agreed coefficient-provider table SHA ("" = constant provider).
  std::string coefficient_table_sha256;
  // Normative divergence acceptance (REF G03): tolerance and run-wide B_ref
  // (max face-derived |Phi_f|/A_f over every rank); b_ref < 0 = per patch.
  double divergence_tolerance = 1.0e-12;
  double reference_field = -1.0;
  // Comoving origin of the integer AMR lattice and the generator of the
  // expected geometry generation (level, lattice origin cell, cells): the
  // inbound record's generation must equal the RECOMPUTED lattice identity.
  std::array<double, 3> lattice_origin_comoving{};
  std::function<std::uint64_t(std::int32_t, const std::array<std::int64_t, 3>&,
                              const std::array<std::int64_t, 3>&)>
      lattice_generation;
};

struct AmrPatchMigrationCommit {
  int world_rank = 0;
  AmrMagneticMigrationIdentity magnetic_identity{};
  std::uint64_t expected_gas_cell_identity_generation = 0;
  std::uint64_t expected_ghost_hydro_epoch = 0;
  std::vector<std::uint32_t> outbound_local_patch_indices;
  std::vector<std::uint32_t> stale_local_ghost_patch_indices;
  // Particle rows that the same migration removes after this patch commit.
  // Their host links leave with them, so a host cell departing here is not an
  // error; every other hosted particle must keep its host cell.
  std::vector<std::uint32_t> departing_particle_indices;
  std::vector<AmrPatchMigrationRecord> inbound_records;
  std::vector<GasCellStaleGhostRecord> stale_local_ghost_records;
};

struct StarParticleMigrationFields {
  double formation_scale_factor = 0.0;
  double birth_mass_code = 0.0;
  double metallicity_mass_fraction = 0.0;
  std::uint64_t birth_key = 0;
  std::uint64_t parent_gas_cell_id = 0;
  std::uint64_t birth_tick = 0;
  std::uint32_t birth_ordinal = 0;
  double stellar_age_years_last = 0.0;
  double stellar_returned_mass_cumulative_code = 0.0;
  double stellar_returned_metals_cumulative_code = 0.0;
  double stellar_newly_synthesized_metals_cumulative_code = 0.0;
  double stellar_feedback_energy_cumulative_erg = 0.0;
  double enrichment_carry_mass_code = 0.0;
  double enrichment_carry_metals_code = 0.0;
  double enrichment_carry_feedback_energy_erg = 0.0;
  double enrichment_carry_momentum_code = 0.0;
  double stellar_deposited_mass_cumulative_code = 0.0;
  double stellar_deposited_metals_cumulative_code = 0.0;
  double stellar_deposited_feedback_energy_cumulative_erg = 0.0;
  std::array<double, 3> stellar_returned_mass_channel_cumulative_code{};
  std::array<double, 3> stellar_returned_metals_channel_cumulative_code{};
  std::array<double, 3> stellar_feedback_energy_channel_cumulative_erg{};
};

// A sidecar's host_cell_index is a rank-local dense gas-cell row and is never
// carried across ranks. Migration carries the host's stable gas_cell_id (0:
// hostless) and the destination resolves it to its own row; the host cell
// must be resident on the destination rank.
struct BlackHoleParticleMigrationFields {
  std::uint64_t host_gas_cell_id = 0;
  double subgrid_mass_code = 0.0;
  double accretion_rate_code = 0.0;
  double feedback_energy_code = 0.0;
  double eddington_ratio = 0.0;
  double cumulative_accreted_mass_code = 0.0;
  double cumulative_feedback_energy_code = 0.0;
  double duty_cycle_active_time_code = 0.0;
  double duty_cycle_total_time_code = 0.0;
};

struct TracerParticleMigrationFields {
  std::uint64_t parent_particle_id = 0;
  std::uint64_t injection_step = 0;
  std::uint64_t host_gas_cell_id = 0;  // see BlackHoleParticleMigrationFields
  double mass_fraction_of_host = 0.0;
  double last_host_mass_code = 0.0;
  double cumulative_exchanged_mass_code = 0.0;
};

struct SchedulerMigrationFields {
  // Scheduler-authoritative lanes for an element keyed by stable particle_id.
  // time_bin in ParticleSoa remains a derived mirror; these fields are the
  // migration payload needed to rebuild exact hierarchical-timestep state.
  std::uint8_t bin_index = 0;
  std::uint64_t next_activation_tick = 0;
  std::uint8_t pending_bin_index = 0xFF;
};

struct ParticleMigrationRecord {
  std::uint64_t particle_id = 0;
  std::uint64_t sfc_key = 0;
  std::uint32_t species_tag = 0;
  std::uint32_t particle_flags = 0;
  std::uint32_t owning_rank = 0;
  double position_x_comoving = 0.0;
  double position_y_comoving = 0.0;
  double position_z_comoving = 0.0;
  double velocity_x_peculiar = 0.0;
  double velocity_y_peculiar = 0.0;
  double velocity_z_peculiar = 0.0;
  double mass_code = 0.0;
  // Derived timestep mirror copied with the migrating particle for diagnostics
  // and legacy transfer consumers. Exact continuation must use scheduler_fields
  // when has_scheduler_fields is true.
  std::uint8_t time_bin = 0;
  bool has_scheduler_fields = false;
  SchedulerMigrationFields scheduler_fields{};
  double last_drift_time_code = 0.0;
  double last_drift_scale_factor = 1.0;
  bool has_gravity_softening_value = false;
  bool has_gravity_softening_override = false;
  double gravity_softening_comoving = 0.0;
  bool has_neutrino_density_contrast = false;
  double neutrino_density_contrast = 0.0;
  bool has_gas_cell_fields = false;
  GasCellMigrationFields gas_cell_fields{};
  bool has_star_fields = false;
  StarParticleMigrationFields star_fields{};
  bool has_black_hole_fields = false;
  BlackHoleParticleMigrationFields black_hole_fields{};
  bool has_tracer_fields = false;
  TracerParticleMigrationFields tracer_fields{};
  std::vector<ModuleParticleSidecarPayload> module_sidecar_payloads;
};

struct ParticleMigrationCommit {
  int world_rank = 0;
  std::vector<std::uint32_t> outbound_local_indices;
  std::vector<ParticleMigrationRecord> inbound_records;
  std::vector<std::uint32_t> stale_local_ghost_indices;
  // Distributed gas/AMR migration paths move gas cells explicitly by
  // gas_cell_id/patch_id. In that mode particle migration must not infer gas
  // authority from optional parent_particle_id compatibility mirrors.
  bool preserve_gas_cell_state = false;
  // Pass 20B: one migration may be applied to a private candidate in bounded
  // batches. Every batch carries the softening-sidecar expectation of the
  // pre-transaction state (unset: derived from the current state, as before),
  // and only the final batch advances the particle identity/index generations,
  // so a batched application stamps the same single epoch as one commit.
  std::optional<bool> destination_softening_expectation;
  bool advance_particle_generations = true;
  // Module blocks that replace (or add to) the local ones as part of this
  // commit, so rows for arriving particles and dropped rows of departing ones
  // publish together with the particle tables (order C6).
  std::vector<ModuleSidecarBlock> replaced_module_blocks;
};

// A fully built, not yet published particle migration (order C6). Only
// commits with preserve_gas_cell_state can be staged: gas state is not part
// of it. Callers may edit the staged particle and sidecar tables before they
// publish.
struct PreparedParticleMigration {
  ParticleSoa particles;
  ParticleSidecar particle_sidecar;
  StarParticleSidecar star_particles;
  BlackHoleParticleSidecar black_holes;
  TracerParticleSidecar tracers;
  ModuleSidecarRegistry sidecars;
  ParticleSpeciesIndex particle_species_index;
  std::array<std::uint64_t, k_particle_species_count> count_by_species{};
  bool advance_particle_generations = true;
};

struct ParticleIdValidationResult {
  bool unique = true;
  bool nonzero = true;
};

struct ParticleIdentityValidationCertificate {
  std::uint64_t identity_generation = std::numeric_limits<std::uint64_t>::max();
  std::size_t particle_count = 0U;
  bool local_uniqueness_proven = false;
  bool nonzero_ids_proven = false;

  [[nodiscard]] bool validFor(
      std::uint64_t generation, std::size_t count, bool require_nonzero) const noexcept {
    return identity_generation == generation && particle_count == count &&
        local_uniqueness_proven && (!require_nonzero || nonzero_ids_proven);
  }
};

// Reusable scratch for exact ownership/ID validation. Particle identity uses a
// fixed-capacity radix bucket rather than population-sized scratch. Cold
// sidecar marker lanes are allocated only when the corresponding sidecar is
// present, and cell_owner exists only when AMR patch ownership must be checked.
struct OwnershipValidationWorkspace {
  static constexpr std::uint64_t k_id_validation_workspace_limit_bytes =
      32ULL * 1024ULL * 1024ULL;

  std::vector<std::uint64_t> id_bucket;
  std::vector<std::uint8_t> star_rows;
  std::vector<std::uint8_t> bh_rows;
  std::vector<std::uint8_t> tracer_rows;
  std::vector<std::uint32_t> cell_owner;

  void resize(
      std::size_t particle_count, std::size_t cell_count,
      bool need_star_rows = false, bool need_bh_rows = false,
      bool need_tracer_rows = false, bool need_cell_owner = false);
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const;
  [[nodiscard]] static std::uint64_t requiredBytes(
      std::size_t particle_count, std::size_t cell_count,
      bool need_star_rows = false, bool need_bh_rows = false,
      bool need_tracer_rows = false, bool need_cell_owner = false,
      bool include_id_validation_workspace = true);
};

// Exact, deterministic particle-ID validation with a population-independent
// CHUI-owned workspace. Callers that already hold a valid identity certificate
// should reuse that evidence instead of invoking this fallback.
[[nodiscard]] ParticleIdValidationResult validateParticleIdsExact(
    std::span<const std::uint64_t> particle_ids,
    OwnershipValidationWorkspace& scratch);

class SimulationState {
 public:
  // Single ownership root for persistent run state.
  ParticleSoa particles;
  ParticleSidecar particle_sidecar;
  CellSoa cells;
  GasCellSidecar gas_cells;
  // Authoritative in-memory gas-cell identity map. During the H2 legacy transition,
  // gas_cells.gas_cell_id and gas_cells.parent_particle_id are compatibility mirrors
  // synchronized from this map for particle-bound import/restart paths.
  GasCellIdentityMap gas_cell_identity;
  PatchSoa patches;
  // Authoritative persistent MHD face-integrated flux (empty for non-MHD runs).
  MagneticFaceSoa magnetic_faces;
  // Authoritative persistent RT moments (empty unless physics.rt_enabled).
  RadiationMomentSoa radiation;
  // Restart-authoritative AMR hydro deferred synchronization state.
  PendingFluxRegisterStore pending_flux_registers;
  // Restart-authoritative coarse temporal boundary intervals retained while
  // local AMR subcycling has fine work outstanding.
  AmrTemporalBoundaryHistoryStore amr_temporal_boundary_history;
  SpeciesContainer species;
  ParticleSpeciesIndex particle_species_index;
  StarParticleSidecar star_particles;
  BlackHoleParticleSidecar black_holes;
  TracerParticleSidecar tracers;
  StateMetadata metadata;
  ModuleSidecarRegistry sidecars;
  // CHUI Part 2 optional element/species/dust/SGS composition, row-aligned
  // with gas rows and identity-mirrored by gas_cell_id (zero allocation when
  // disabled). See gas_composition_sidecar.hpp.
  GasCompositionSidecar gas_composition;

  void resizeParticles(std::size_t count);
  void resizeCells(std::size_t count);
  void resizePatches(std::size_t count);

  [[nodiscard]] bool validateOwnershipInvariants() const;
  [[nodiscard]] bool validateOwnershipInvariants(OwnershipValidationWorkspace& scratch) const;
  [[nodiscard]] bool validateUniqueParticleIds() const;
  [[nodiscard]] bool validateUniqueParticleIds(OwnershipValidationWorkspace& scratch) const;
  [[nodiscard]] bool validatePersistentParticleIds() const;
  [[nodiscard]] bool validatePersistentParticleIds(OwnershipValidationWorkspace& scratch) const;
  [[nodiscard]] const ParticleIdentityValidationCertificate&
  particleIdentityValidationCertificate() const noexcept {
    return m_particle_identity_validation_certificate;
  }
  [[nodiscard]] bool hasCertifiedUniqueParticleIds() const noexcept {
    return m_particle_identity_validation_certificate.validFor(
        m_particle_identity_generation, particles.size(), false);
  }
  // Callers that rewrite particle_sidecar.particle_id in place, without a
  // resize/reorder/migration commit, must call this so cached identity
  // validation certificates are not reused for the mutated lane.
  void notifyParticleIdentityMutation() noexcept { bumpParticleIdentityGeneration(); }
  [[nodiscard]] bool hasCertifiedPersistentParticleIds() const noexcept {
    return m_particle_identity_validation_certificate.validFor(
        m_particle_identity_generation, particles.size(), true);
  }
  void rebuildSpeciesIndex();
  [[nodiscard]] ParticleMetadataRepresentation particleMetadataRepresentation() const noexcept { return m_particle_metadata_representation; }
  [[nodiscard]] bool hasHomogeneousDmoMetadata() const noexcept { return m_particle_metadata_representation == ParticleMetadataRepresentation::kHomogeneousDmo; }
  [[nodiscard]] bool compactHomogeneousDmoMetadata(std::uint32_t local_rank);
  void materializeParticleMetadata();
  [[nodiscard]] std::uint32_t homogeneousDmoParticleFlags() const;
  [[nodiscard]] double homogeneousDmoLastDriftTimeCode() const;
  [[nodiscard]] double homogeneousDmoLastDriftScaleFactor() const;
  [[nodiscard]] bool homogeneousDmoSfcKeyIsUniform() const;
  [[nodiscard]] std::uint64_t homogeneousDmoUniformSfcKey() const;
  // Strong-commit seam for the compact homogeneous-DMO migration transaction.
  // Candidate lanes are fully prepared/validated before this no-allocation swap.
  void commitCompactHomogeneousDmoCandidate(
      ParticleSoa&& candidate_particles,
      ParticleSidecar&& candidate_sidecar,
      std::uint32_t local_rank,
      std::uint32_t uniform_particle_flags,
      double common_last_drift_time_code,
      double common_last_drift_scale_factor,
      bool persistent_particle_ids_certified = false);
  [[nodiscard]] std::uint32_t particleSpeciesTag(std::size_t particle_index) const;
  [[nodiscard]] std::uint32_t particleFlags(std::size_t particle_index) const;
  [[nodiscard]] std::uint32_t particleOwningRank(std::size_t particle_index) const;
  [[nodiscard]] std::uint64_t particleSfcKey(std::size_t particle_index) const;
  [[nodiscard]] double particleLastDriftTimeCode(std::size_t particle_index) const;
  [[nodiscard]] double particleLastDriftScaleFactor(std::size_t particle_index) const;
  [[nodiscard]] std::uint8_t particleTimeBin(std::size_t particle_index) const;
  void updateAllParticleDriftEpoch(double time_code, double scale_factor);
  void refreshGasCellIdentityFromParticleOrder();
  // Puts the particle-bound gas cells in the order new_to_old_cell, moving the
  // parent gas particles with them so both stay in the same order. Refused for
  // a state whose cells are not particle bound or that carries a composition.
  void reorderParticleBoundGasCells(std::span<const std::uint32_t> new_to_old_cell);
  [[nodiscard]] bool gasCellIdentityMatchesParticleOrder() const;
  // Legacy/bootstrap imports only: these construct the authoritative map from
  // old particle-bound or sidecar representations. Normal production mutation
  // must flow in the opposite direction through replaceGasCellIdentityRecords().
  void refreshGasCellIdentityMapFromParticleBoundState();
  void refreshGasCellIdentityMapFromSidecarLanes();

  // Authoritative production mutation path. Records are validated and installed
  // atomically in GasCellIdentityMap, then compatibility lanes are rebuilt from
  // the map. Dense rows remain storage positions only.
  void replaceGasCellIdentityRecords(std::vector<GasCellIdentityRecord> records);
  // Restart-only variant preserving the serialized identity generation.
  void restoreGasCellIdentityRecords(
      std::vector<GasCellIdentityRecord> records,
      std::uint64_t generation);
  // Rebuild compatibility mirror lanes from GasCellIdentityMap. This never
  // imports identity from mirrors and is safe at production boundaries.
  void synchronizeGasCellIdentityCompatibilityMirrors();

  [[nodiscard]] bool gasCellIdentityMapMatchesParticleBoundState() const;
  [[nodiscard]] std::uint64_t gasCellIdentityGeneration() const noexcept;
  void requireGasCellIdentityMapCoversDenseRows(std::string_view caller) const;
  void requireGasCellIdentityMapFresh(std::uint64_t expected_generation, std::string_view caller) const;
  [[nodiscard]] std::optional<std::uint32_t> rowForGasCellId(std::uint64_t gas_cell_id) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> gasCellIdForLocalRow(std::uint32_t local_cell_row) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> parentParticleIdForGasCellId(std::uint64_t gas_cell_id) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> owningPatchIdForGasCellId(std::uint64_t gas_cell_id) const noexcept;
  [[nodiscard]] bool gasCellIdentityMapMatchesSidecarLanes() const;
  void requireParticleBoundGasCellContract(std::string_view caller) const;
  void legacyRequireParticleBoundGasCellContract(std::string_view caller) const;
  [[nodiscard]] std::optional<std::uint64_t> parentParticleIdForGasCellRow(std::uint32_t cell_index) const;
  [[nodiscard]] std::uint32_t gasCellRowForParticleId(std::uint64_t particle_id) const;
  [[nodiscard]] std::uint32_t gasParticleIndexForCellRow(std::uint32_t cell_index) const;

  [[nodiscard]] ParticleTransferPacket packSpeciesTransferPacket(ParticleSpecies species_tag) const;
  [[nodiscard]] std::vector<ParticleMigrationRecord> packParticleMigrationRecords(
      std::span<const std::uint32_t> local_indices,
      const HierarchicalTimeBinScheduler& scheduler) const;
  void commitParticleMigration(const ParticleMigrationCommit& commit);
  // Two-phase form of commitParticleMigration for transactions that vote
  // across ranks: every fallible step happens in prepare, which changes
  // nothing; publish only moves the staged tables in. Nothing may change the
  // particle tables or module blocks between the two.
  [[nodiscard]] PreparedParticleMigration prepareParticleMigration(const ParticleMigrationCommit& commit);
  void publishParticleMigration(PreparedParticleMigration&& prepared) noexcept;
  [[nodiscard]] std::vector<GasCellMigrationRecord> packGasCellMigrationRecords(
      std::span<const std::uint32_t> local_cell_rows,
      std::uint64_t ghost_hydro_epoch = 0) const;
  void commitGasCellMigration(const GasCellMigrationCommit& commit);
  [[nodiscard]] std::vector<AmrPatchMigrationRecord> packAmrPatchMigrationRecords(
      std::span<const std::uint32_t> local_patch_indices,
      std::uint64_t ghost_hydro_epoch = 0) const;
  void commitAmrPatchMigration(const AmrPatchMigrationCommit& commit);
  // Pass 20B: one authoritative row in migration form (the exact fields the
  // patch packer emits), for bounded streaming producers. The caller checks
  // the dense identity map once per operation
  // (requireGasCellIdentityMapCoversDenseRows).
  [[nodiscard]] AmrPatchMigrationFields amrPatchMigrationFieldsForRow(std::uint32_t patch_index) const;
  [[nodiscard]] GasCellMigrationFields gasCellMigrationFieldsForRow(
      std::uint32_t row, std::uint64_t ghost_hydro_epoch = 0) const;
  // Isolated leaf-regrid lanes. Particle authority and unrelated module
  // state stay in the original owner during candidate construction.
  [[nodiscard]] SimulationState copyAmrRegridCandidate() const;
  void publishAmrRegridCandidate(SimulationState&& candidate) noexcept;
  [[nodiscard]] std::uint64_t particleIndexGeneration() const noexcept;
  [[nodiscard]] std::uint64_t cellIndexGeneration() const noexcept;
  // Monotonic identity of authoritative gravity-relevant source state. This
  // is owned by SimulationState, not synthesized from PM refresh sequencing
  // or rank-local dense-row/index generations. Physical source mutations must
  // bump this explicitly at a communicator-consistent workflow boundary.
  [[nodiscard]] std::uint64_t gravitySourceGeneration() const noexcept;
  void bumpGravitySourceGeneration() noexcept;
  // Dense index generations are rank-local cache/view invalidation epochs.
  // Reorder, migration, or empty-rank topology can advance them differently
  // across ranks without changing the communicator-global gravity source epoch.
  void bumpParticleIndexGeneration() noexcept;
  void bumpCellIndexGeneration() noexcept;
  // Rank-local particle mass epoch for mass-derived caches (e.g. the
  // hierarchical encounter criterion's local maximum mass). Advanced by every
  // dense-row change (bumpParticleIndexGeneration: reorder, resize,
  // compaction, migration, population replacement) and by every in-place
  // particle mass write, which must call notifyParticleMassMutation(). Never
  // key a mass cache on particleIndexGeneration() alone: masses can change in
  // place (star formation, black holes, tracers, gas-parent aggregation).
  [[nodiscard]] std::uint64_t particleMassGeneration() const noexcept;
  void notifyParticleMassMutation() noexcept;
  // Gas thermodynamic cache epochs (rank-local, non-persistent; audit F4).
  // GasCellSidecar::pressure_code / sound_speed_code / temperature_code are
  // derived caches of (density, internal energy, composition, closure). A
  // stage that mutates the authoritative thermodynamic inputs outside the
  // hydro primitive store (e.g. feedback deposition) must call
  // notifyGasThermodynamicMutation(); the single refresh contract
  // hydro::refreshGasThermodynamics() calls markGasThermodynamicsRefreshed().
  // Timestep selection refuses to read stale caches.
  [[nodiscard]] std::uint64_t gasThermodynamicMutationEpoch() const noexcept;
  [[nodiscard]] std::uint64_t gasThermodynamicRefreshEpoch() const noexcept;
  void notifyGasThermodynamicMutation() noexcept;
  void markGasThermodynamicsRefreshed() noexcept;
  [[nodiscard]] bool gasThermodynamicCachesFresh() const noexcept;

 private:
  [[nodiscard]] bool validateOwnershipInvariantsImpl(
      OwnershipValidationWorkspace& scratch, bool use_bounded_id_scratch) const;
  [[nodiscard]] std::vector<ParticleMigrationRecord> packParticleMigrationRecordsCore(
      std::span<const std::uint32_t> local_indices) const;

  ParticleMetadataRepresentation m_particle_metadata_representation = ParticleMetadataRepresentation::kMaterializedGeneric;
  std::uint32_t m_uniform_species_tag = static_cast<std::uint32_t>(ParticleSpecies::kDarkMatter);
  std::uint32_t m_uniform_particle_flags = 0U;
  std::uint32_t m_uniform_owning_rank = 0U;
  std::uint64_t m_uniform_sfc_key = 0U;
  bool m_sfc_key_is_uniform = false;
  double m_common_last_drift_time_code = 0.0;
  double m_common_last_drift_scale_factor = 1.0;
  void bumpParticleIdentityGeneration() noexcept;
  void migrateParticles(const ParticleMigrationCommit& commit, PreparedParticleMigration* prepared);

  std::uint64_t m_particle_index_generation = 0;
  std::uint64_t m_particle_mass_generation = 1;
  std::uint64_t m_particle_identity_generation = 1;
  std::uint64_t m_cell_index_generation = 0;
  std::uint64_t m_gravity_source_generation = 1;
  std::uint64_t m_gas_thermodynamic_mutation_epoch = 0;
  std::uint64_t m_gas_thermodynamic_refresh_epoch = 0;
  mutable ParticleIdentityValidationCertificate m_particle_identity_validation_certificate{};
};

// Pass 20B: O(1)-per-particle producer of migration records for bounded
// streaming migration. The gas identity check and the species/module sidecar
// indexes are built once; record() then does not rewalk the state. The state
// and scheduler must not change while the source lives. Gas-cell fields are
// not produced: magnetized migration moves cells only with their AMR patch.
class ParticleMigrationSource {
 public:
  ParticleMigrationSource(const SimulationState& state, const HierarchicalTimeBinScheduler& scheduler);
  ~ParticleMigrationSource();
  ParticleMigrationSource(const ParticleMigrationSource&) = delete;
  ParticleMigrationSource& operator=(const ParticleMigrationSource&) = delete;
  [[nodiscard]] ParticleMigrationRecord record(std::uint32_t local_index) const;
  // Retained index bytes for admission before construction.
  [[nodiscard]] static std::uint64_t indexBytes(const SimulationState& state);

 private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

template <typename T>
inline constexpr bool k_is_canonical_particle_state_owner_v = false;

template <>
inline constexpr bool k_is_canonical_particle_state_owner_v<SimulationState> = true;

}  // namespace cosmosim::core

#include "cosmosim/core/simulation_state_runtime.hpp"
