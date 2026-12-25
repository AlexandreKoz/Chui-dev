// Photochemistry rounding remainder: compensated species arithmetic (hydrogen
// and helium), the state consistency rule and its memory report entry.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/radiation/radiation_remainder.hpp"

#define REQUIRE(x)                                                          \
  do {                                                                      \
    if (!(x)) {                                                             \
      std::fprintf(stderr, "%s:%d requirement failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

namespace {

namespace core = cosmosim::core;
using cosmosim::radiation::addWithRemainder;

bool close(double a, double b) { return std::abs(a - b) <= 1.0e-12 * std::abs(b); }

struct Species {
  double value = 0.0;
  double remainder = 0.0;
};

// Many steps, each far below half an ulp of the lanes it leaves and enters.
void testFaintSteps(double ionized_fraction) {
  constexpr int k_steps = 100000;
  const double total = 0.7;
  const double delta = 3.0e-21;
  Species hi{total * (1.0 - ionized_fraction), 0.0};
  Species hii{total * ionized_fraction, 0.0};
  const double hi0 = hi.value;
  const double hii0 = hii.value;
  double plain = hi0;
  double removed = 0.0;
  double gained = 0.0;
  for (int i = 0; i < k_steps; ++i) {
    removed -= addWithRemainder(hi.value, hi.remainder, -delta);
    gained += addWithRemainder(hii.value, hii.remainder, delta);
    plain -= delta;
  }
  const double expected = delta * k_steps;
  REQUIRE(plain == hi0);  // an uncompensated lane records nothing
  REQUIRE(close(removed, expected));
  REQUIRE(close(gained, expected));
  REQUIRE(close((hi0 - hi.value) - hi.remainder, expected));
  REQUIRE(close((hii.value - hii0) + hii.remainder, expected));
  REQUIRE(std::abs(hi.remainder) <= std::numeric_limits<double>::epsilon() * hi.value);
}

void testHeliumChain() {
  constexpr int k_steps = 100000;
  const double first = 4.0e-20;   // HeI -> HeII
  const double second = 1.0e-20;  // HeII -> HeIII
  Species he1{0.1, 0.0};
  Species he2{0.15, 0.0};
  Species he3{0.05, 0.0};
  double to_he2 = 0.0;
  double to_he3 = 0.0;
  for (int i = 0; i < k_steps; ++i) {
    to_he2 -= addWithRemainder(he1.value, he1.remainder, -first);
    (void)addWithRemainder(he2.value, he2.remainder, first);
    (void)addWithRemainder(he2.value, he2.remainder, -second);
    to_he3 += addWithRemainder(he3.value, he3.remainder, second);
  }
  REQUIRE(close(to_he2, first * k_steps));
  REQUIRE(close(to_he3, second * k_steps));
  REQUIRE(close((he2.value - 0.15) + he2.remainder, (first - second) * k_steps));
}

void testNothingClipped() {
  double value = 0.0;
  double remainder = 0.0;
  const double change = addWithRemainder(value, remainder, -1.0e-30);
  REQUIRE(value == 0.0 && remainder == -1.0e-30 && change == -1.0e-30);
  (void)addWithRemainder(value, remainder, 3.0e-30);
  REQUIRE(close(value + remainder, 2.0e-30) && value >= 0.0);
}

void testStateRule() {
  core::RadiationMomentSoa rad;
  rad.group_count = 3U;
  rad.spectral_definition_sha256 = "x";
  core::RadiationPatchRecord record;
  record.nx = record.ny = record.nz = 2U;
  record.cell_width_x_comoving = record.cell_width_y_comoving = record.cell_width_z_comoving = 0.5;
  rad.patches.push_back(record);
  record.patch_id = 1U;
  record.value_offset = 24U;
  rad.patches.push_back(record);
  for (auto* lane : {&rad.energy_density_comoving, &rad.flux_x_comoving, &rad.flux_y_comoving,
                     &rad.flux_z_comoving}) {
    lane->assign(48U, 0.0);
  }
  REQUIRE(rad.isConsistent());  // empty remainder
  REQUIRE(rad.speciesRemainderOffset(rad.patches[1]) == 8U * 5U);
  rad.species_remainder_mass_code.assign(16U * 5U - 1U, 0.0);
  REQUIRE(!rad.isConsistent());
  rad.species_remainder_mass_code.assign(16U * 5U, 0.0);
  REQUIRE(rad.isConsistent());
  core::SimulationState state;
  state.radiation = rad;
  const auto report = core::collectSimulationMemoryReport(state);
  bool reported = false;
  for (const auto& entry : report.entries) reported = reported || entry.label == "rt.species_remainder_mass_code";
  REQUIRE(reported);
}

}  // namespace

int main() {
  testFaintSteps(0.0);
  testFaintSteps(2.0e-4);
  testFaintSteps(0.5);
  testFaintSteps(0.9);
  testHeliumChain();
  testNothingClipped();
  testStateRule();
  return 0;
}
