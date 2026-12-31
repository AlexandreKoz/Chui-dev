#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/analysis/subhalo_unbinding.hpp"

namespace cosmosim::analysis {

// P-04.01: SUBFIND (Springel, White, Tormen & Kauffmann 2001, section 4) with
// the baryon extension of Dolag, Borgani, Murante & Springel (2009, section 3),
// written from those papers. It splits one FoF group into disjoint,
// self-bound subhalos.

// Dark matter, gas and stars have separate density estimates that are added.
// Black holes are too few for an estimate of their own and share the stars'.
enum class SubfindSpecies : std::uint8_t { kDarkMatter = 0, kGas = 1, kStar = 2, kBlackHole = 3 };

struct SubfindMember {
  UnbindingMember state;  // state.id must be unique within the group
  SubfindSpecies species = SubfindSpecies::kDarkMatter;
};

struct SubfindConfig {
  UnbindingConfig unbinding;           // unbinding.min_bound_count is the minimum subhalo size
  std::size_t density_neighbors = 32;  // per species (Dolag et al. 2009)
  std::size_t saddle_neighbors = 20;   // search set of the excursion (N_ngb)
  std::size_t saddle_links = 3;        // nearest denser members that decide (Dolag et al. 2009)
};

inline constexpr std::size_t k_no_subhalo = static_cast<std::size_t>(-1);

struct Subhalo {
  std::size_t parent = k_no_subhalo;  // index in the result; k_no_subhalo for the main subhalo
  std::uint32_t depth = 0;            // 0 for the main subhalo
  std::vector<std::uint32_t> members;  // input indices, most bound first
  std::array<double, 3> centre_comoving{};
  std::array<double, 3> velocity_peculiar{};
  double bound_mass_code = 0.0;
  std::array<double, 4> mass_by_species_code{};
};

struct SubfindResult {
  // The main subhalo comes first when it exists, the others follow by
  // decreasing size (ties: smallest member ID).
  std::vector<Subhalo> subhalos;
  std::vector<std::size_t> subhalo_of_member;  // per input member; k_no_subhalo if unbound
  std::uint64_t candidate_count = 0;
};

// Adaptive kernel density at every member (code mass per comoving volume).
[[nodiscard]] std::vector<double> subfindDensity(std::span<const SubfindMember> members, const SubfindConfig& config);

// The result does not depend on the order of the input.
[[nodiscard]] SubfindResult findSubhalos(std::span<const SubfindMember> members, const SubfindConfig& config);

}  // namespace cosmosim::analysis
