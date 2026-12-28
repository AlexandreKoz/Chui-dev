// MHD-F3 (order B5): energy budget of a non-uniform periodic box in an
// expanding (de Sitter, a = e^t) frame. The stepper does not report the
// expansion work, so it is measured from the states as the trapezoidal
// integral of H (2K + 3p + M); the residual must therefore converge at second
// order in dt (the homogeneous exact solution is covered by I09).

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

struct Physics {
  const char* name;
  double eta_ohmic;
  double eta_hall;
  double eta_ambipolar;
};

double residual(const Physics& p, int steps) {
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

  TestLevel level({16, 8, 8}, {16, 8, 8}, {1.0 / 16, 1.0 / 8, 1.0 / 8},
                  cosmosim::mhd::test::periodicDomain());
  level.initialize(
      [](std::array<double, 3> x) {
        GasPrimitive w{};
        w.velocity = {0.2 * std::sin(k_two_pi * x[1]), 0.2 * std::sin(k_two_pi * x[2]),
                      0.2 * std::sin(k_two_pi * x[0])};
        return w;
      },
      {0.3, 0.2, 0.1},
      [](MhdAxis axis, std::array<double, 3> start, double length) {
        const double a = axis == MhdAxis::kX ? std::sin(k_two_pi * start[1])
            : axis == MhdAxis::kY            ? std::sin(k_two_pi * start[2])
                                             : std::sin(k_two_pi * start[0]);
        return 0.02 * a * length;
      },
      1.0, k_gamma);
  ConstantMhdCoefficientProvider provider(p.eta_ohmic, p.eta_hall, p.eta_ambipolar);
  const MhdNonIdealRateOperator rate(&provider, model, MhdStiffnessLimits{}, p.eta_ohmic > 0.0,
                                     p.eta_hall != 0.0, p.eta_ambipolar > 0.0);
  MhdLevelAdvanceOptions options{};
  options.nonideal =
      p.eta_ohmic > 0.0 || p.eta_hall != 0.0 || p.eta_ambipolar > 0.0 ? &rate : nullptr;
  MhdLevelStepper stepper = level.makeStepper(MhdNumericsPolicy{});

  const double hubble = 1.0;
  const double dt = 0.064 / steps;
  const auto work = [hubble](const MhdConservationBudget& b) {
    // 3p = 2 u for gamma = 5/3.
    return hubble * (2.0 * b.energy_kinetic + 2.0 * b.energy_thermal + b.energy_magnetic);
  };
  MhdConservationBudget before = stepper.levelBudget(1.0);
  const double initial = before.energy_total;
  double sum = 0.0;
  for (int step = 0; step < steps; ++step) {
    MhdStageContext interval = cosmosim::mhd::test::isolatedInterval(step * dt, dt);
    interval.comoving_coordinates = true;
    interval.scale_factor = std::exp(step * dt);
    interval.scale_factor_end = std::exp((step + 1) * dt);
    interval.hubble_rate_code = hubble;
    interval.hubble_rate_end_code = hubble;
    const MhdLevelAdvanceResult result = stepper.advance(interval, options);
    CHUI_REQUIRE(result.accepted);
    CHUI_REQUIRE(std::abs(result.dt_accepted_code - dt) <= 1e-14);
    const MhdConservationBudget after = stepper.levelBudget(interval.scale_factor_end);
    sum += after.energy_total - before.energy_total + 0.5 * dt * (work(before) + work(after));
    before = after;
  }
  return std::abs(sum) / initial;
}

}  // namespace

int main() {
  for (const Physics& p : {Physics{"ideal", 0.0, 0.0, 0.0},
                           Physics{"ohm_ambipolar", 0.01, 0.0, 0.01},
                           Physics{"rkl2", 0.5, 0.0, 0.0}, Physics{"all", 0.01, 0.01, 0.01}}) {
    const double coarse = residual(p, 8);
    const double medium = residual(p, 16);
    const double fine = residual(p, 32);
    std::printf("%s: %.3e %.3e %.3e orders %.2f %.2f\n", p.name, coarse, medium, fine,
                std::log2(coarse / medium), std::log2(medium / fine));
    std::fflush(stdout);
    CHUI_REQUIRE(std::log2(coarse / medium) >= 1.8 && std::log2(medium / fine) >= 1.8);
  }
  return 0;
}
