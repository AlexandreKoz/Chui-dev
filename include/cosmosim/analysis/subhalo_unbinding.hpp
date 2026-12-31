#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cosmosim::analysis {

// P-04.01: iterative gravitational unbinding of one candidate (a group or a
// substructure). Algorithm-independent: the caller chooses the members.
//
// Energy of member i per unit mass, in proper code units:
//   E_i = 0.5 |v_i - v_frame + H a (x_i - x_centre)|^2 + u_i + phi_i
//   phi_i = -G sum_{j != i} m_j / (a sqrt(|x_i - x_j|^2 + max(eps_i, eps_j)^2))
// x and eps are comoving, v is the peculiar velocity a dx/dt, u is the thermal
// energy per unit mass (zero for collisionless members). x_centre is the member
// with the lowest potential and v_frame the mass-weighted mean velocity of the
// members still held. Members with E_i > 0 are removed until none remains or
// fewer than min_bound_count are left.
struct UnbindingMember {
  std::uint64_t id = 0;  // unique within the candidate
  std::array<double, 3> position_comoving{};
  std::array<double, 3> velocity_peculiar{};
  double mass_code = 0.0;
  double thermal_energy_specific_code = 0.0;
  double softening_comoving = 0.0;
};

struct UnbindingConfig {
  double gravitational_constant_code = 0.0;
  double scale_factor = 1.0;
  double hubble_rate_code = 0.0;
  double box_size_comoving = 0.0;  // periodic cube; 0 means not periodic
  std::size_t min_bound_count = 20;
  // At most this share of the unbound members leaves in one pass (at least one),
  // the most unbound first, because the potential changes as they leave.
  double max_removed_fraction_per_pass = 0.25;
  // Candidates up to this size use the exact pair sum, larger ones an octree
  // with monopole nodes and this opening angle.
  std::size_t direct_sum_limit = 2000;
  double tree_opening_angle = 0.5;
};

struct UnbindingResult {
  // Indices into the input, most bound first; empty if the candidate dissolved.
  std::vector<std::uint32_t> bound_indices;
  std::vector<double> bound_energy_specific_code;  // same order
  std::array<double, 3> centre_comoving{};         // lowest-potential member
  std::array<double, 3> velocity_peculiar{};       // mean of the bound members
  double bound_mass_code = 0.0;
  std::uint64_t passes = 0;
};

// The result does not depend on the order of the input. Throws
// std::invalid_argument for non-finite or non-positive input.
[[nodiscard]] UnbindingResult unbindCandidate(std::span<const UnbindingMember> members,
                                              const UnbindingConfig& config);

// Potential per unit mass of every member (proper code units), by the exact sum
// or the octree according to config.direct_sum_limit.
[[nodiscard]] std::vector<double> softenedPotential(std::span<const UnbindingMember> members,
                                                    const UnbindingConfig& config);

}  // namespace cosmosim::analysis
