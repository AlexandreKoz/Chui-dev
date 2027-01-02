// MHD equation-of-state verification gate (MHD specification section 9): the
// effective multiphase ISM closure may be used under MHD only if pressure,
// sound-speed derivative, internal-energy target and magnetic energy recovery
// are evaluated consistently. Kernel level; runtime wiring is tested apart.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <numbers>

#include "../../support/test_require.hpp"
#include "mhd_test_fixtures.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_eos.hpp"
#include "cosmosim/physics/effective_multiphase_ism.hpp"

namespace {

using namespace cosmosim::mhd;
namespace physics = cosmosim::physics;
constexpr double k_gamma = 5.0 / 3.0;

bool near(double a, double b, double tolerance) {
  return std::abs(a - b) <= tolerance * std::max(std::abs(a), std::abs(b));
}

std::shared_ptr<const physics::EffectiveMultiphaseEosTable> makeTable() {
  cosmosim::core::PhysicsConfig config;
  config.sf_effective_eos_table_bins = 128;
  config.sf_effective_eos_max_density_ratio = 1.0e5;
  config.sf_effective_supernova_specific_energy_code = 1.0e5;
  const auto units = cosmosim::core::makeUnitSystem("kpc", "msun", "km_s");
  return std::make_shared<const physics::EffectiveMultiphaseEosTable>(
      physics::makeEffectiveMultiphaseEosConfig(config), units,
      physics::makeEffectiveIsmReferenceCoolingProvider(config));
}

MhdPrimitiveState state(double rho, double specific_energy,
                        std::array<double, 3> v = {}, std::array<double, 3> b = {}) {
  MhdPrimitiveState w{};
  w.rho_comoving = rho;
  w.vel_x_peculiar = v[0];
  w.vel_y_peculiar = v[1];
  w.vel_z_peculiar = v[2];
  w.pressure_comoving = (k_gamma - 1.0) * rho * specific_energy;
  w.bx_comoving = b[0];
  w.by_comoving = b[1];
  w.bz_comoving = b[2];
  return w;
}

// Pressure and dP/drho, at two scale factors (the table is in physical density).
void testPressureAndSignalSpeed(const physics::EffectiveIsmThermodynamicClosure& closure) {
  const auto& table = closure.table();
  for (const double a : {1.0, 0.25}) {
    for (const double ratio : {2.0, 30.0, 1.0e3}) {
      const double rho_phys = ratio * table.thresholdDensityPhysCode();
      const double rho = rho_phys * a * a * a;
      const auto entry = table.lookup(rho_phys).entry;
      MhdPrimitiveState w = state(rho, entry.specific_internal_energy_eff_code);
      CHUI_REQUIRE(applyMhdThermodynamicClosure(closure, k_gamma, a, w));
      CHUI_REQUIRE(near(w.forcePressure(),
                        (k_gamma - 1.0) * rho * entry.specific_internal_energy_eff_code, 1.0e-13));
      CHUI_REQUIRE(near(w.eos_bulk_modulus_comoving, rho * entry.signal_speed_squared_code, 1.0e-13));
      // dP/drho of the pressure the solver actually receives (0.08: the
      // table's own finite-difference accuracy at 128 bins).
      const double h = 0.05;
      std::array<double, 2> force{};
      for (std::size_t side = 0; side < 2U; ++side) {
        const double factor = side == 0U ? 1.0 - h : 1.0 + h;
        const double u = table.lookup(factor * rho_phys).entry.specific_internal_energy_eff_code;
        MhdPrimitiveState s = state(factor * rho, u);
        CHUI_REQUIRE(applyMhdThermodynamicClosure(closure, k_gamma, a, s));
        force[side] = s.forcePressure();
      }
      const double derivative = (force[1] - force[0]) / (2.0 * h * rho);
      CHUI_REQUIRE(near(entry.signal_speed_squared_code, derivative, 0.08));
    }
  }
}

// e = (E - K - B^2/2) / rho is what reaches the closure.
void testMagneticEnergyRecovery(const physics::EffectiveIsmThermodynamicClosure& closure) {
  const auto& table = closure.table();
  const double rho = 30.0 * table.thresholdDensityPhysCode();
  const double u = 1.3 * table.lookup(rho).entry.specific_internal_energy_eff_code;
  const std::array<double, 3> v{40.0, -25.0, 10.0};
  const double b_scale = std::sqrt(rho * u);
  const std::array<double, 3> b{0.8 * b_scale, -0.5 * b_scale, 0.3 * b_scale};
  const MhdPrimitiveState w = state(rho, u, v, b);
  MhdPrimitiveState recovered{};
  CHUI_REQUIRE(recoverPrimitive(primitiveToConserved(w, k_gamma), k_gamma, recovered));
  CHUI_REQUIRE(applyMhdThermodynamicClosure(closure, k_gamma, 1.0, recovered));
  CHUI_REQUIRE(near(recovered.pressure_comoving, w.pressure_comoving, 1.0e-12));
  CHUI_REQUIRE(near(recovered.forcePressure(),
                    (k_gamma - 1.0) * rho * table.lookup(rho).entry.specific_internal_energy_eff_code,
                    1.0e-12));
}

// Below the threshold and on the hot branch the state is ideal; a cold state
// above the threshold is raised to the closure pressure.
void testBranches(const physics::EffectiveIsmThermodynamicClosure& closure) {
  const auto& table = closure.table();
  const double rho = 30.0 * table.thresholdDensityPhysCode();
  const double u_eff = table.lookup(rho).entry.specific_internal_energy_eff_code;

  MhdPrimitiveState below = state(0.5 * table.thresholdDensityPhysCode(), u_eff);
  CHUI_REQUIRE(applyMhdThermodynamicClosure(closure, k_gamma, 1.0, below));
  CHUI_REQUIRE(below.eos_pressure_offset_comoving == 0.0 && below.eos_bulk_modulus_comoving == 0.0);

  MhdPrimitiveState hot = state(rho, 1.01 * (1.0 + table.config().hot_excess_tolerance) * u_eff);
  hot.eos_pressure_offset_comoving = 1.0;  // stale fields are cleared
  hot.eos_bulk_modulus_comoving = 1.0;
  CHUI_REQUIRE(applyMhdThermodynamicClosure(closure, k_gamma, 1.0, hot));
  CHUI_REQUIRE(hot.eos_pressure_offset_comoving == 0.0 && hot.eos_bulk_modulus_comoving == 0.0);

  MhdPrimitiveState cold = state(rho, 0.1 * u_eff);
  CHUI_REQUIRE(applyMhdThermodynamicClosure(closure, k_gamma, 1.0, cold));
  CHUI_REQUIRE(near(cold.forcePressure(), (k_gamma - 1.0) * rho * u_eff, 1.0e-13));
  CHUI_REQUIRE(near(cold.pressure_comoving, (k_gamma - 1.0) * rho * 0.1 * u_eff, 1.0e-15));
}

// Uniform state: every solver returns the exact flux, with the closure pressure
// in the force and work terms and the thermal energy inside E. The fast speed
// uses c^2 = dP/drho.
void testFluxesAndFastSpeed(const physics::EffectiveIsmThermodynamicClosure& closure) {
  const auto& table = closure.table();
  const double rho = 30.0 * table.thresholdDensityPhysCode();
  const auto entry = table.lookup(rho).entry;
  const double u = 1.5 * entry.specific_internal_energy_eff_code;
  const double c = std::sqrt(entry.signal_speed_squared_code);
  const std::array<double, 3> v{0.2 * c, -0.3 * c, 0.1 * c};
  const double b_scale = std::sqrt(rho) * c;
  const std::array<double, 3> b{0.7 * b_scale, -0.4 * b_scale, 0.2 * b_scale};
  MhdPrimitiveState w = state(rho, u, v, b);
  CHUI_REQUIRE(applyMhdThermodynamicClosure(closure, k_gamma, 1.0, w));

  const double p = (k_gamma - 1.0) * rho * entry.specific_internal_energy_eff_code;
  const double pb = 0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
  const double energy = rho * u + 0.5 * rho * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + pb;
  const double v_dot_b = v[0] * b[0] + v[1] * b[1] + v[2] * b[2];
  const double momentum_x = rho * v[0] * v[0] + p + pb - b[0] * b[0];
  const double energy_x = (energy + p + pb) * v[0] - b[0] * v_dot_b;

  const auto check = [&](const MhdRiemann::Result& result) {
    CHUI_REQUIRE(result.valid);
    CHUI_REQUIRE(near(result.flux.mass_flux, rho * v[0], 1.0e-11));
    CHUI_REQUIRE(near(result.flux.momentum_flux[0], momentum_x, 1.0e-11));
    CHUI_REQUIRE(near(result.flux.energy_flux, energy_x, 1.0e-11));
  };
  check(MhdRiemann::solve(MhdAxis::kX, w, w, b[0], k_gamma));
  check(MhdRiemann::solveHlle(MhdAxis::kX, w, w, b[0], k_gamma));
  check(firstOrderPositivityFlux(MhdAxis::kX, w, w, b[0], k_gamma));

  const double a2 = entry.signal_speed_squared_code;
  const double va2 = 2.0 * pb / rho;
  const double van2 = b[0] * b[0] / rho;
  const double fast = std::sqrt(0.5 * (a2 + va2 + std::sqrt((a2 + va2) * (a2 + va2) - 4.0 * a2 * van2)));
  CHUI_REQUIRE(near(fastMagnetosonicSpeed(w, k_gamma, MhdAxis::kX), fast, 1.0e-12));
  const MhdSignalBounds bounds = MhdRiemann::signalBounds(MhdAxis::kX, w, w, b[0], k_gamma);
  CHUI_REQUIRE(bounds.valid);
  CHUI_REQUIRE(near(bounds.speed_right, v[0] + fast, 1.0e-12));
}

// A right-moving fast wave across B in a magnetically dominated gas, advanced
// half a period by the level stepper. It moves at sqrt(dP/drho + B^2/rho), and
// the dual-energy entropy lane does its work with P_eff (owner, 1 January 2027):
// dp_thermal = (p + (gamma - 1) P_eff) drho / rho, not gamma p drho / rho.
void testFastWave(const physics::EffectiveIsmThermodynamicClosure& closure) {
  const auto& table = closure.table();
  const double rho0 = 30.0 * table.thresholdDensityPhysCode();
  const auto entry = table.lookup(rho0).entry;
  const double p0 = 0.5 * (k_gamma - 1.0) * rho0 * entry.specific_internal_energy_eff_code;
  const double force0 = 2.0 * p0;
  const double c2 = entry.signal_speed_squared_code;
  const double b0 = std::sqrt(4.0e3 * rho0 * c2);  // thermal energy under 0.1 percent of E
  const double speed = std::sqrt(c2 + b0 * b0 / rho0);
  constexpr double epsilon = 1.0e-4;
  constexpr std::int64_t n = 64;
  const double dx = 1.0 / n;
  const double k = 2.0 * std::numbers::pi;
  const auto profile = [&](std::array<double, 3> x) {
    const double d = epsilon * std::sin(k * x[0]);
    test::GasPrimitive w{};
    w.rho = rho0 * (1.0 + d);
    w.velocity = {speed * d, 0.0, 0.0};
    w.pressure = p0 + (p0 + (k_gamma - 1.0) * force0) * d;
    return w;
  };
  test::TestLevel level({n, 8, 8}, {n, 8, 8}, {dx, dx, dx}, test::periodicDomain());
  // B_y = b0 (1 + d(x)): A_z = -b0 * integral(d).
  const MhdEdgePotential potential = [&](MhdAxis axis, std::array<double, 3> start, double length) {
    return axis == MhdAxis::kZ ? b0 * epsilon * std::cos(k * start[0]) / k * length : 0.0;
  };
  level.initialize(profile, {0.0, b0, 0.0}, potential, 1.0, k_gamma);
  level.enableEntropy(profile, k_gamma);
  MhdNumericsPolicy policy{};
  policy.gamma_adiabatic = k_gamma;
  policy.thermodynamic_closure = &closure;
  MhdLevelStepperConfig config{};
  config.dual_energy = MhdDualEnergyThresholds{};
  MhdLevelStepper stepper = level.makeStepper(policy, config);
  const double duration = 0.5 / speed;
  const int steps = static_cast<int>(std::ceil(duration / (0.2 * dx / speed)));
  const double dt = duration / steps;
  std::uint64_t entropy_selections = 0U;
  for (int step = 0; step < steps; ++step) {
    const MhdLevelAdvanceResult result = stepper.advance(test::isolatedInterval(step * dt, dt), {});
    CHUI_REQUIRE(result.accepted);
    entropy_selections += result.dual_energy.entropy_cells;
  }
  CHUI_REQUIRE(entropy_selections > 0U);
  double density_error = 0.0;
  double entropy_error = 0.0;
  for (std::int64_t i = 0; i < n; ++i) {
    const double d = -epsilon * std::sin(k * (static_cast<double>(i) + 0.5) * dx);
    const double rho = level.cellValue(0U, {i, 3, 3});
    const double thermal = level.cellValue(6U, {i, 3, 3}) * std::pow(rho, k_gamma - 1.0);
    const double expected = p0 + (p0 + (k_gamma - 1.0) * force0) * d;
    density_error = std::max(density_error, std::abs(rho / rho0 - 1.0 - d) / epsilon);
    entropy_error = std::max(entropy_error, std::abs(thermal - expected) / (p0 * epsilon));
  }
  std::printf("fast wave: density %.3g, entropy-lane pressure %.3g (of the amplitude)\n",
              density_error, entropy_error);
  CHUI_REQUIRE(density_error < 0.05);
  CHUI_REQUIRE(entropy_error < 0.1);
}

}  // namespace

int main() {
  const physics::EffectiveIsmThermodynamicClosure closure(makeTable());
  testPressureAndSignalSpeed(closure);
  testMagneticEnergyRecovery(closure);
  testBranches(closure);
  testFluxesAndFastSpeed(closure);
  testFastWave(closure);
  std::puts("unit_mhd_effective_eos: pass");
  return 0;
}
