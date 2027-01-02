#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "cosmosim/analysis/subfind.hpp"

namespace cosmosim::analysis {

// P-04: the halo and subhalo catalogue (cosmosim_halo_catalog_v3).
//
// Groups come from friends-of-friends on dark matter only; each gas element,
// star and black hole joins the group of its nearest dark matter particle
// (Dolag et al. 2009). Each group is split into subhalos by findSubhalos.
inline constexpr std::uint32_t k_halo_catalogue_schema_version = 3;
inline constexpr std::size_t k_min_subhalo_members = 20;  // bound members, all species
// Upper bound of the memory one gathered member costs on the assembling rank,
// from the wire record to the written catalogue.
inline constexpr std::uint64_t k_catalogue_root_bytes_per_member = 1024;
// `id` is the particle ID, or the gas cell ID for gas. Particle IDs use all 64
// bits (stars and black holes born in a run have the top bit set), and a gas
// cell may carry the same number as a particle, so a member is named by its ID
// together with its species.
struct CatalogueRecord {
  std::uint64_t id = 0;
  std::uint32_t species = 0;  // SubfindSpecies
  std::array<double, 3> position_comoving{};
  std::array<double, 3> velocity_peculiar{};
  double mass_code = 0.0;
  double thermal_energy_specific_code = 0.0;
  double softening_comoving = 0.0;
};

struct CatalogueConfig {
  SubfindConfig subfind;  // subfind.unbinding.box_size_comoving must be the periodic box
  double linking_length_factor = 0.2;
  std::size_t min_group_dark_matter = 32;
  std::string run_name;
  std::uint64_t normalized_config_hash = 0;
  std::uint64_t step_index = 0;
  double scale_factor = 1.0;
};

struct CatalogueGroup {
  std::uint64_t group_id = 0;
  std::size_t dark_matter_count = 0;
  std::size_t member_count = 0;
  double mass_code = 0.0;
  std::array<double, 4> mass_by_species_code{};
  std::size_t first_subhalo = 0;
  std::size_t subhalo_count = 0;
};

struct CatalogueSubhalo {
  std::uint64_t subhalo_id = 0;
  std::size_t group = 0;
  std::size_t parent = k_no_subhalo;  // index into the catalogue's subhalos
  std::uint32_t depth = 0;
  std::array<double, 3> centre_comoving{};
  std::array<double, 3> velocity_peculiar{};
  double bound_mass_code = 0.0;
  std::array<double, 4> mass_by_species_code{};
  std::vector<std::uint32_t> member_species;  // same order as member_ids
  std::vector<std::uint64_t> member_ids;      // most bound first; gas: cell ID
  std::uint64_t progenitor_id = 0;            // 0: none
};

struct SubhaloTracers {
  std::uint64_t subhalo_id = 0;
  std::vector<std::uint64_t> ids;  // dark matter, stars and black holes, most bound first
};

struct TracerFile {
  std::uint64_t step_index = 0;
  std::vector<SubhaloTracers> subhalos;
};

struct HaloSubhaloCatalogue {
  CatalogueConfig config;
  std::vector<CatalogueGroup> groups;
  std::vector<CatalogueSubhalo> subhalos;
  std::optional<std::uint64_t> previous_step_index;
  // (subhalo of the previous catalogue, its primary descendant here or 0)
  std::vector<std::array<std::uint64_t, 2>> descendants;
};

// The result does not depend on the order of the records.
[[nodiscard]] HaloSubhaloCatalogue buildHaloCatalogue(std::span<const CatalogueRecord> records,
                                                      const CatalogueConfig& config);

// Fills progenitor_id and descendants from the particle IDs of an earlier catalogue.
void linkToPrevious(HaloSubhaloCatalogue& catalogue, const TracerFile& previous);

// Writes <stem>_step_N.json and <stem>_step_N.tracers into `directory`, each
// through a temporary file and a rename.
void writeHaloCatalogue(const HaloSubhaloCatalogue& catalogue, const std::filesystem::path& directory,
                        const std::string& stem);

// Copies the latest catalogue that readPreviousTracers would link to (tracer file
// and catalogue) from `source` into `destination`, so a run resumed into another
// directory links as the unbroken one does. Does nothing when there is none or
// both are the same directory.
void carryPreviousCatalogue(const std::filesystem::path& source, const std::filesystem::path& destination,
                            const std::string& stem, std::uint64_t before_step, std::uint64_t config_hash);

// The latest tracer file of an earlier step in `directory` that has its
// catalogue and was written with this configuration, if any.
[[nodiscard]] std::optional<TracerFile> readPreviousTracers(const std::filesystem::path& directory,
                                                            const std::string& stem, std::uint64_t before_step,
                                                            std::uint64_t config_hash);

}  // namespace cosmosim::analysis
