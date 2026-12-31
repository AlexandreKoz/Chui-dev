// P-04.01 / P-04.02: unbinding and ID matching against cases with known answers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "cosmosim/analysis/subhalo_matching.hpp"
#include "cosmosim/analysis/subhalo_unbinding.hpp"

namespace {

using namespace cosmosim::analysis;

#define REQUIRE(condition)                                                        \
  do {                                                                            \
    if (!(condition)) {                                                           \
      std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, \
                   #condition);                                                   \
      std::exit(1);                                                               \
    }                                                                             \
  } while (false)

[[nodiscard]] UnbindingConfig baseConfig() {
  UnbindingConfig config;
  config.gravitational_constant_code = 1.0;
  config.min_bound_count = 2;
  return config;
}

[[nodiscard]] UnbindingMember member(std::uint64_t id, double x, double vx) {
  UnbindingMember m;
  m.id = id;
  m.position_comoving = {x, 0.0, 0.0};
  m.velocity_peculiar = {vx, 0.0, 0.0};
  m.mass_code = 1.0;
  m.softening_comoving = 1.0e-6;
  return m;
}

// Two unit masses at separation r with relative speed w: in the mean frame each
// has 0.5 (w/2)^2 - G/r, so the pair is bound exactly when w^2 < 8 G / r.
void testBoundPairThreshold() {
  const double escape = std::sqrt(8.0);
  const std::vector<UnbindingMember> bound{member(1, 0.0, 0.0), member(2, 1.0, 0.999 * escape)};
  const std::vector<UnbindingMember> unbound{member(1, 0.0, 0.0), member(2, 1.0, 1.001 * escape)};
  REQUIRE(unbindCandidate(bound, baseConfig()).bound_indices.size() == 2);
  REQUIRE(unbindCandidate(unbound, baseConfig()).bound_indices.empty());
}

// Springel et al. 2001: the Hubble flow is taken about the most bound position and
// velocities about the mean, so for a static pair one member sits at the centre
// and the other moves at H a r_com: it leaves once (H a r_com)^2 > 2 G / (a r_com).
// Gas thermal energy unbinds the pair once u > G / (a r_com).
void testHubbleFlowAndThermalEnergy() {
  const std::vector<UnbindingMember> pair{member(1, 0.0, 0.0), member(2, 1.0, 0.0)};
  UnbindingConfig config = baseConfig();
  config.scale_factor = 0.5;
  config.hubble_rate_code = 0.999 * std::sqrt(2.0 / 0.5) / 0.5;
  REQUIRE(unbindCandidate(pair, config).bound_indices.size() == 2);
  config.hubble_rate_code *= 1.002 / 0.999;
  REQUIRE(unbindCandidate(pair, config).bound_indices.empty());

  std::vector<UnbindingMember> gas = pair;
  gas[0].thermal_energy_specific_code = gas[1].thermal_energy_specific_code = 0.999;
  REQUIRE(unbindCandidate(gas, baseConfig()).bound_indices.size() == 2);
  gas[0].thermal_energy_specific_code = gas[1].thermal_energy_specific_code = 1.001;
  REQUIRE(unbindCandidate(gas, baseConfig()).bound_indices.empty());
}

[[nodiscard]] std::vector<UnbindingMember> coldBallWithInterlopers(std::size_t ball, std::size_t interlopers,
                                                                   double centre_x) {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> u(-0.05, 0.05);
  std::vector<UnbindingMember> members;
  for (std::size_t i = 0; i < ball + interlopers; ++i) {
    UnbindingMember m;
    m.id = 1000 + i;
    double x = centre_x + u(rng);
    x -= std::floor(x);  // wrap into the unit box
    m.position_comoving = {x, 0.5 + u(rng), 0.5 + u(rng)};
    // A stream crossing the ball at several times its escape speed (about 100).
    if (i >= ball) m.velocity_peculiar = {600.0, 0.0, 0.0};
    m.mass_code = 1.0;
    m.softening_comoving = 0.005;
    members.push_back(m);
  }
  return members;
}

void testInterlopersLeaveAndOrderDoesNotMatter() {
  UnbindingConfig config = baseConfig();
  config.box_size_comoving = 1.0;
  config.min_bound_count = 20;
  auto members = coldBallWithInterlopers(200, 20, 0.99);  // crosses the periodic face
  const UnbindingResult first = unbindCandidate(members, config);
  REQUIRE(first.bound_indices.size() == 200);
  REQUIRE(first.bound_mass_code == 200.0);
  for (const std::uint32_t index : first.bound_indices) REQUIRE(members[index].id < 1200);
  REQUIRE(std::is_sorted(first.bound_energy_specific_code.begin(), first.bound_energy_specific_code.end()));
  REQUIRE(first.centre_comoving[0] > 0.9 || first.centre_comoving[0] < 0.1);

  std::vector<std::uint64_t> first_ids;
  for (const std::uint32_t index : first.bound_indices) first_ids.push_back(members[index].id);
  std::shuffle(members.begin(), members.end(), std::mt19937_64(11));
  const UnbindingResult second = unbindCandidate(members, config);
  std::vector<std::uint64_t> second_ids;
  for (const std::uint32_t index : second.bound_indices) second_ids.push_back(members[index].id);
  REQUIRE(first_ids == second_ids);
  REQUIRE(first.bound_energy_specific_code == second.bound_energy_specific_code);

  config.min_bound_count = 201;
  REQUIRE(unbindCandidate(members, config).bound_indices.empty());
}

void testTreePotentialAgreesWithDirectSum() {
  UnbindingConfig config = baseConfig();
  config.box_size_comoving = 1.0;
  const auto members = coldBallWithInterlopers(3000, 0, 0.5);
  config.direct_sum_limit = members.size();
  const std::vector<double> exact = softenedPotential(members, config);
  config.direct_sum_limit = 100;
  config.tree_opening_angle = 1.0e-9;  // never accepts a node: same pairs
  const std::vector<double> opened = softenedPotential(members, config);
  config.tree_opening_angle = 0.5;
  const std::vector<double> tree = softenedPotential(members, config);
  double worst_opened = 0.0;
  double worst_tree = 0.0;
  for (std::size_t i = 0; i < members.size(); ++i) {
    worst_opened = std::max(worst_opened, std::abs(opened[i] / exact[i] - 1.0));
    worst_tree = std::max(worst_tree, std::abs(tree[i] / exact[i] - 1.0));
  }
  std::printf("tree potential: worst relative error %.3e (opened), %.3e (angle 0.5)\n", worst_opened, worst_tree);
  REQUIRE(worst_opened < 1.0e-12);
  REQUIRE(worst_tree < 1.0e-2);
}

void testInvalidInputIsRefused() {
  std::vector<UnbindingMember> pair{member(1, 0.0, 0.0), member(1, 1.0, 0.0)};
  bool refused = false;
  try {
    static_cast<void>(unbindCandidate(pair, baseConfig()));
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  REQUIRE(refused);
}

[[nodiscard]] TracedStructure structure(std::uint64_t id, std::uint64_t first, std::uint64_t count) {
  TracedStructure s;
  s.id = id;
  for (std::uint64_t i = 0; i < count; ++i) s.tracer_ids.push_back(first + i);
  return s;
}

void testMatchingMergerSplitAndUnmatched() {
  // A merger: both earlier structures end up in one.
  std::vector<TracedStructure> previous{structure(10, 0, 30), structure(11, 100, 20), structure(12, 500, 20)};
  TracedStructure merged = structure(20, 0, 30);
  for (std::uint64_t i = 0; i < 20; ++i) merged.tracer_ids.push_back(100 + i);
  const std::vector<TracedStructure> current{structure(21, 900, 20), merged};
  const StructureLinks links = linkStructures(previous, current);
  REQUIRE(links.descendant_of_previous[0] == 1);
  REQUIRE(links.descendant_of_previous[1] == 1);
  REQUIRE(links.descendant_of_previous[2] == k_no_match);  // dissolved
  REQUIRE(links.progenitor_of_current[1] == 0);
  REQUIRE(links.progenitor_of_current[0] == k_no_match);  // new

  // The same pair read backwards is a split with one shared progenitor.
  const StructureLinks split = linkStructures(current, previous);
  REQUIRE(split.progenitor_of_current[0] == 1);
  REQUIRE(split.progenitor_of_current[1] == 1);

  // The most bound core decides, not the particle count.
  const std::vector<TracedStructure> whole{structure(30, 0, 60)};
  const std::vector<TracedStructure> parts{structure(31, 16, 44), structure(32, 0, 16)};
  REQUIRE(linkStructures(whole, parts).descendant_of_previous[0] == 1);

  bool refused = false;
  try {
    static_cast<void>(linkStructures(std::vector<TracedStructure>{structure(1, 0, 3), structure(2, 2, 3)}, current));
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  REQUIRE(refused);
}

}  // namespace

int main() {
  testBoundPairThreshold();
  testHubbleFlowAndThermalEnergy();
  testInterlopersLeaveAndOrderDoesNotMatter();
  testTreePotentialAgreesWithDirectSum();
  testInvalidInputIsRefused();
  testMatchingMergerSplitAndUnmatched();
  return 0;
}
