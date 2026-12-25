// MHD-F3 (order B5): closed periodic energy budget of the non-ideal operators,
// checked against the independently accumulated heating diagnostic. A circular
// transverse mode along x has a cell-centred magnetic energy equal to its face
// energy, so the magnetic loss is an independent measure of the Joule heating.

#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>

#include "mhd_test_fixtures.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"

namespace {

using namespace cosmosim::mhd;
using cosmosim::mhd::test::GasPrimitive;
using cosmosim::mhd::test::TestLevel;
constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_two_pi = 2.0 * std::numbers::pi;

struct Case {
  const char* name;
  double eta_ohmic;
  double eta_hall;
  double eta_ambipolar;
  double dt;
  int steps;
  bool expect_rkl2;
};

void run(const Case& c) {
  cosmosim::core::UnitSystem units{};
  units.length_unit = "cm";
  units.mass_unit = "g";
  units.velocity_unit = "cm/s";
  units.length_si_per_code = 1.0e-2;
  units.mass_si_per_code = 1.0e-3;
  units.velocity_si_per_code = 1.0e-2;
  MhdPhysicalPropertyModel model{};
  model.units = &units;
  model.mean_molecular_weight = 0.6;

  const double delta = 1.0e-4;
  TestLevel level({16, 4, 4}, {16, 4, 4}, {1.0 / 16, 0.25, 0.25},
                  cosmosim::mhd::test::periodicDomain());
  level.initialize([](std::array<double, 3>) { return GasPrimitive{}; }, {1.0e-3, 0.0, 0.0},
                   [delta](MhdAxis axis, std::array<double, 3> start, double length) {
                     // B_y = delta sin kx, B_z = delta cos kx.
                     if (axis == MhdAxis::kZ) {
                       return delta * std::cos(k_two_pi * start[0]) / k_two_pi * length;
                     }
                     if (axis == MhdAxis::kY) {
                       return -delta * std::sin(k_two_pi * start[0]) / k_two_pi * length;
                     }
                     return 0.0;
                   },
                   1.0, k_gamma);
  ConstantMhdCoefficientProvider provider(c.eta_ohmic, c.eta_hall, c.eta_ambipolar);
  const MhdNonIdealRateOperator rate(&provider, model, MhdStiffnessLimits{},
                                     c.eta_ohmic > 0.0, c.eta_hall != 0.0,
                                     c.eta_ambipolar > 0.0);
  MhdLevelAdvanceOptions options{};
  options.nonideal = &rate;
  MhdLevelStepper stepper = level.makeStepper(MhdNumericsPolicy{});
  const MhdConservationBudget begin = stepper.levelBudget(1.0);
  double heating = 0.0;
  std::uint64_t rkl_stages = 0U;
  for (int step = 0; step < c.steps; ++step) {
    MhdStageContext interval = cosmosim::mhd::test::isolatedInterval(step * c.dt, 1.0);
    interval.dt_code = c.dt;
    const MhdLevelAdvanceResult result = stepper.advance(interval, options);
    CHUI_REQUIRE(result.accepted);
    CHUI_REQUIRE(std::abs(result.dt_accepted_code - c.dt) <= 1e-14);
    heating += result.transport.joule_heating_integral;
    rkl_stages += result.transport.rkl_stage_count;
  }
  const MhdConservationBudget end = stepper.levelBudget(1.0);
  const double loss = begin.energy_magnetic - end.energy_magnetic;
  const double gain = (end.energy_thermal - begin.energy_thermal) +
      (end.energy_kinetic - begin.energy_kinetic);
  std::printf("%s: loss=%.6e gain=%.6e heating=%.6e rkl_stages=%llu drift=%.2e\n", c.name, loss,
              gain, heating, static_cast<unsigned long long>(rkl_stages),
              std::abs(end.energy_total - begin.energy_total) / begin.energy_total);
  CHUI_REQUIRE(std::abs(end.energy_total - begin.energy_total) <= 1e-9 * begin.energy_total);
  CHUI_REQUIRE(std::abs(gain - loss) <= 1e-3 * loss);
  CHUI_REQUIRE((rkl_stages > 0U) == c.expect_rkl2);
  if (c.eta_ohmic > 0.0 || c.eta_ambipolar > 0.0) {
    CHUI_REQUIRE(loss > 0.0);
    CHUI_REQUIRE(std::abs(heating - loss) <= 0.02 * loss);
  } else {
    CHUI_REQUIRE(heating == 0.0);  // Hall does no physical heating
  }
}

}  // namespace

int main() {
  run({"ohmic_explicit", 0.05, 0.0, 0.0, 4.0e-3, 10, false});

  run({"ambipolar_explicit", 0.0, 0.0, 0.05, 4.0e-3, 10, false});
  run({"ohmic_rkl2", 1.0, 0.0, 0.0, 8.0e-3, 2, true});
  run({"hall_only", 0.0, 0.05, 0.0, 4.0e-3, 5, false});
  return 0;
}
