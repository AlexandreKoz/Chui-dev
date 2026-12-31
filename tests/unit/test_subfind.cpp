// P-04.01: SUBFIND on made-up halos with known answers. Halos are Plummer
// spheres in equilibrium (G = 1), so chance density peaks inside one are not
// self-bound and must not be reported.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <random>
#include <vector>

#include "cosmosim/analysis/subfind.hpp"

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

struct Builder {
  std::vector<SubfindMember> members;
  std::mt19937_64 rng{12345};

  [[nodiscard]] double uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }

  [[nodiscard]] std::array<double, 3> direction() {
    const double z = 2.0 * uniform() - 1.0;
    const double phi = 2.0 * std::numbers::pi * uniform();
    const double s = std::sqrt(1.0 - z * z);
    return {s * std::cos(phi), s * std::sin(phi), z};
  }

  // Aarseth, Henon & Wielen (1974) sampling of a Plummer sphere.
  void plummer(std::size_t count, double total_mass, double a, std::array<double, 3> centre,
               std::array<double, 3> velocity, SubfindSpecies species = SubfindSpecies::kDarkMatter) {
    for (std::size_t i = 0; i < count; ++i) {
      double r = 0.0;
      do {
        r = a / std::sqrt(std::pow(uniform(), -2.0 / 3.0) - 1.0);
      } while (!(r < 8.0 * a));
      double q = 0.0;
      double g = 0.0;
      do {
        q = uniform();
        g = 0.1 * uniform();
      } while (g > q * q * std::pow(1.0 - q * q, 3.5));
      const double speed = q * std::sqrt(2.0 * total_mass / std::sqrt(r * r + a * a));
      add(centre, velocity, r, speed, total_mass / static_cast<double>(count), species);
    }
  }

  void add(std::array<double, 3> centre, std::array<double, 3> velocity, double r, double speed, double mass,
           SubfindSpecies species) {
    SubfindMember m;
    m.state.id = members.size() + 1U;
    m.species = species;
    const auto x = direction();
    const auto v = direction();
    for (std::size_t k = 0; k < 3; ++k) {
      double position = centre[k] + r * x[k];
      position -= std::floor(position);
      m.state.position_comoving[k] = position;
      m.state.velocity_peculiar[k] = velocity[k] + speed * v[k];
    }
    m.state.mass_code = mass;
    m.state.softening_comoving = 0.0004;  // well below the smallest halo here
    members.push_back(m);
  }
};

[[nodiscard]] SubfindConfig config() {
  SubfindConfig c;
  c.unbinding.gravitational_constant_code = 1.0;
  c.unbinding.box_size_comoving = 1.0;
  c.unbinding.min_bound_count = 20;
  return c;
}

// Members of `sub` with input index in [begin, end).
[[nodiscard]] std::size_t countRange(const Subhalo& sub, std::size_t begin, std::size_t end) {
  return static_cast<std::size_t>(std::count_if(sub.members.begin(), sub.members.end(),
                                                [&](std::uint32_t m) { return m >= begin && m < end; }));
}

void testOneHalo() {
  Builder b;
  b.plummer(3000, 1.0, 0.05, {0.999, 0.5, 0.5}, {0.0, 0.0, 0.0});  // across the periodic face
  const SubfindResult r = findSubhalos(b.members, config());
  std::printf("one halo: %zu subhalos from %llu candidates, main has %zu of 3000\n", r.subhalos.size(),
              static_cast<unsigned long long>(r.candidate_count), r.subhalos.at(0).members.size());
  REQUIRE(r.subhalos.size() == 1);
  REQUIRE(r.subhalos[0].parent == k_no_subhalo && r.subhalos[0].depth == 0);
  REQUIRE(r.subhalos[0].members.size() > 2850);
  const double x = r.subhalos[0].centre_comoving[0];
  REQUIRE(x > 0.97 || x < 0.03);
}

// The inner knot sits far enough from its host's core that the core is the larger
// branch at their saddle point; SUBFIND takes the smaller branch as the substructure.
void testHaloInsideHalo(bool nested_twice) {
  Builder b;
  b.plummer(4000, 4.0, 0.08, {0.5, 0.5, 0.5}, {0.0, 0.0, 0.0});
  b.plummer(600, 0.3, 0.012, {0.75, 0.5, 0.5}, {0.0, 2.5, 0.0});
  if (nested_twice) b.plummer(120, 0.02, 0.002, {0.78, 0.5, 0.5}, {0.0, 2.5, 0.3});
  const SubfindResult r = findSubhalos(b.members, config());
  for (const Subhalo& s : r.subhalos) {
    std::printf("  depth %u size %zu: host %zu satellite %zu inner %zu\n", s.depth, s.members.size(),
                countRange(s, 0, 4000), countRange(s, 4000, 4600), countRange(s, 4600, 4720));
  }
  REQUIRE(r.subhalos.size() == (nested_twice ? 3U : 2U));
  REQUIRE(countRange(r.subhalos[0], 0, 4000) > 3700);
  REQUIRE(r.subhalos[1].parent == 0 && r.subhalos[1].depth == 1);
  REQUIRE(countRange(r.subhalos[1], 4000, 4600) > 500);
  REQUIRE(countRange(r.subhalos[1], 0, 4000) < 60);
  if (nested_twice) {
    REQUIRE(r.subhalos[2].parent == 1 && r.subhalos[2].depth == 2);
    REQUIRE(countRange(r.subhalos[2], 4600, 4720) > 90);
  }
}

// A dense knot streaming through far above every escape speed, with no binding
// of its own: it is a density peak, and must be neither a subhalo nor a member.
void testFastFlybyIsRejected() {
  Builder b;
  b.plummer(3000, 1.0, 0.05, {0.5, 0.5, 0.5}, {0.0, 0.0, 0.0});
  for (std::size_t i = 0; i < 150; ++i) {
    b.add({0.56, 0.5, 0.5}, {0.0, 0.0, 0.0}, 0.006 * std::cbrt(b.uniform()), 25.0, 1.0 / 3000.0,
          SubfindSpecies::kDarkMatter);
  }
  const SubfindResult r = findSubhalos(b.members, config());
  std::printf("flyby: %zu subhalos, %llu candidates\n", r.subhalos.size(),
              static_cast<unsigned long long>(r.candidate_count));
  REQUIRE(r.candidate_count >= 1);
  REQUIRE(r.subhalos.size() == 1);
  REQUIRE(countRange(r.subhalos[0], 3000, 3150) == 0);
  for (std::size_t i = 3000; i < 3150; ++i) REQUIRE(r.subhalo_of_member[i] == k_no_subhalo);
}

// Gas and stars are members; hot gas leaves; the input order does not matter.
void testBaryonsThermalEnergyAndOrder() {
  Builder b;
  b.plummer(2000, 1.0, 0.05, {0.5, 0.5, 0.5}, {0.0, 0.0, 0.0});
  b.plummer(500, 0.15, 0.03, {0.5, 0.5, 0.5}, {0.0, 0.0, 0.0}, SubfindSpecies::kGas);
  b.plummer(300, 0.1, 0.01, {0.5, 0.5, 0.5}, {0.0, 0.0, 0.0}, SubfindSpecies::kStar);
  for (std::size_t i = 2000; i < 2100; ++i) b.members[i].state.thermal_energy_specific_code = 1.0e3;
  const SubfindResult r = findSubhalos(b.members, config());
  REQUIRE(r.subhalos.size() == 1);
  REQUIRE(countRange(r.subhalos[0], 2000, 2100) == 0);
  REQUIRE(countRange(r.subhalos[0], 2100, 2500) > 350);
  REQUIRE(countRange(r.subhalos[0], 2500, 2800) > 280);
  const auto& mass = r.subhalos[0].mass_by_species_code;
  REQUIRE(std::abs(mass[0] + mass[1] + mass[2] + mass[3] - r.subhalos[0].bound_mass_code) < 1.0e-12);
  REQUIRE(mass[1] > 0.0 && mass[2] > 0.0);

  std::vector<SubfindMember> shuffled = b.members;
  std::shuffle(shuffled.begin(), shuffled.end(), b.rng);
  const SubfindResult again = findSubhalos(shuffled, config());
  REQUIRE(again.subhalos.size() == r.subhalos.size());
  std::vector<std::uint64_t> first_ids;
  std::vector<std::uint64_t> second_ids;
  for (const std::uint32_t m : r.subhalos[0].members) first_ids.push_back(b.members[m].state.id);
  for (const std::uint32_t m : again.subhalos[0].members) second_ids.push_back(shuffled[m].state.id);
  REQUIRE(first_ids == second_ids);
}

}  // namespace

int main() {
  testOneHalo();
  testHaloInsideHalo(false);
  testHaloInsideHalo(true);
  testFastFlybyIsRejected();
  testBaryonsThermalEnergyAndOrder();
  return 0;
}
