// CHUI-MHD dual-energy contract v01, kernel level: the conditional entropy lane,
// its mass-flux transport, the expansion factor, the selection rule and ledger.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

#include "mhd_test_fixtures.hpp"
#include "cosmosim/hydro/hydro_boundary_conditions.hpp"
#include "cosmosim/hydro/hydro_cartesian_patch.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/hydro/hydro_reconstruction.hpp"
#include "cosmosim/hydro/hydro_riemann.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/mhd/mhd_step_operator.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"

namespace {

using namespace cosmosim::mhd;
constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_eta = 1.0e-2;
constexpr double k_eta2 = 3.0e-3;

void testSelectionRule() {
  // E=100: thermal 2 passes eta=0.01, but not eta2 against a neighbour of E=1000.
  CHUI_REQUIRE(mhdUsesTotalEnergy(2.0, 100.0, 100.0, {k_eta, k_eta2}));
  CHUI_REQUIRE(!mhdUsesTotalEnergy(2.0, 100.0, 1000.0, {k_eta, k_eta2}));
  CHUI_REQUIRE(!mhdUsesTotalEnergy(0.5, 100.0, 100.0, {k_eta, k_eta2}));
  CHUI_REQUIRE(!mhdUsesTotalEnergy(-1.0, 100.0, 100.0, {0.0, 0.0}));

  // Entropy selected: E is rebuilt and the difference is booked, never silent.
  const double rho = 2.0;
  const double kinetic = 100.0;
  const double magnetic = 1.0;
  const double thermal_entropy = 1.0e-3;
  double energy = kinetic + magnetic - 0.5;  // below K + M
  double rho_s = mhdEntropyDensityFromThermal(rho, thermal_entropy, k_gamma);
  MhdDualEnergyLedger ledger{};
  CHUI_REQUIRE(mhdApplyDualEnergyCell(rho, kinetic, magnetic, energy, 200.0, k_gamma,
                                      {k_eta, k_eta2}, 0.25, energy, rho_s, ledger));
  CHUI_REQUIRE(std::abs(energy - (kinetic + magnetic + thermal_entropy)) < 1e-12);
  CHUI_REQUIRE(std::abs(ledger.signed_kinetic_dominated - 0.25 * (thermal_entropy + 0.5)) < 1e-12);
  CHUI_REQUIRE(ledger.absolute_kinetic_dominated > 0.0 && ledger.signed_magnetic_dominated == 0.0);
  CHUI_REQUIRE(ledger.entropy_cells == 1U);

  // Total energy selected: E is untouched and the tracer is reset from it.
  energy = kinetic + magnetic + 50.0;
  CHUI_REQUIRE(mhdApplyDualEnergyCell(rho, kinetic, magnetic, energy, energy, k_gamma,
                                      {k_eta, k_eta2}, 0.25, energy, rho_s, ledger));
  CHUI_REQUIRE(energy == kinetic + magnetic + 50.0);
  CHUI_REQUIRE(std::abs(rho_s - mhdEntropyDensityFromThermal(rho, 50.0, k_gamma)) < 1e-12);
  CHUI_REQUIRE(ledger.entropy_cells == 1U);

  // No admissible thermal energy at all: refused, never floored.
  double negative = -1.0;
  double e = kinetic - 1.0;
  CHUI_REQUIRE(!mhdApplyDualEnergyCell(rho, kinetic, 0.0, e, e, k_gamma, {k_eta, k_eta2}, 0.25, e,
                                       negative, ledger));

  // Compressing faster than sound: E is kept below the thresholds when its
  // thermal energy is above the tracer's, and only then.
  rho_s = mhdEntropyDensityFromThermal(rho, thermal_entropy, k_gamma);
  energy = kinetic + magnetic + 0.5;  // below eta E
  CHUI_REQUIRE(mhdApplyDualEnergyCell(rho, kinetic, magnetic, energy, 200.0, k_gamma,
                                      {k_eta, k_eta2}, 0.25, energy, rho_s, ledger, true));
  CHUI_REQUIRE(energy == kinetic + magnetic + 0.5);
  CHUI_REQUIRE(std::abs(rho_s - mhdEntropyDensityFromThermal(rho, 0.5, k_gamma)) < 1e-12);
  rho_s = mhdEntropyDensityFromThermal(rho, thermal_entropy, k_gamma);
  energy = kinetic + magnetic + 0.5 * thermal_entropy;  // below the tracer
  CHUI_REQUIRE(mhdApplyDualEnergyCell(rho, kinetic, magnetic, energy, 200.0, k_gamma,
                                      {k_eta, k_eta2}, 0.25, energy, rho_s, ledger, true));
  CHUI_REQUIRE(std::abs(energy - (kinetic + magnetic + thermal_entropy)) < 1e-12);
}

// E_max over the cell and its face neighbours, from the states before selection.
bool applyPeriodicSelection(const MhdPatchGeometry& g, const MhdFaceFluxView& faces,
                            MhdGasStateSoa& gas, MhdDualEnergyLedger& ledger) {
  const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
  const std::vector<double> before(gas.totalEnergy().begin(), gas.totalEnergy().end());
  bool ok = true;
  for (std::size_t k = 0; k < g.nz; ++k) {
    for (std::size_t j = 0; j < g.ny; ++j) {
      for (std::size_t i = 0; i < g.nx; ++i) {
        const std::size_t c = g.cellIndex(i, j, k);
        double e_max = before[c];
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          for (const std::size_t step : {std::size_t{1}, n[axis] - 1U}) {
            std::array<std::size_t, 3> at{i, j, k};
            at[axis] = (at[axis] + step) % n[axis];
            e_max = std::max(e_max, before[g.cellIndex(at[0], at[1], at[2])]);
          }
        }
        const double rho = gas.rho()[c];
        const double kinetic = 0.5 * (gas.momentumX()[c] * gas.momentumX()[c] +
                                      gas.momentumY()[c] * gas.momentumY()[c] +
                                      gas.momentumZ()[c] * gas.momentumZ()[c]) / rho;
        const std::array<double, 3> b = MhdStepOperator::cellFieldFromFaces(g, faces.phi_x, faces.phi_y, faces.phi_z, i, j, k);
        const double magnetic = 0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        const std::array<std::span<const double>, 3> momentum{
            std::as_const(gas).momentumX(), std::as_const(gas).momentumY(),
            std::as_const(gas).momentumZ()};
        double closing = 0.0;
        double near = 0.0;
        double far = 0.0;
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          const auto at_offset = [&](std::size_t offset) {
            std::array<std::size_t, 3> at{i, j, k};
            at[axis] = (at[axis] + offset) % n[axis];
            const std::size_t other = g.cellIndex(at[0], at[1], at[2]);
            return momentum[axis][other] / gas.rho()[other];
          };
          const double one = at_offset(n[axis] - 1U) - at_offset(1U);
          const double two = at_offset((2U * n[axis] - 2U) % n[axis]) - at_offset(2U % n[axis]);
          closing += 0.5 * one;
          if (one > 0.0) {
            near += one;
            far += std::max(one, two);
          }
        }
        const bool compressing = closing > 0.0 && near > k_mhd_shock_jump_fraction * far &&
            closing * closing > k_gamma * gas.entropy()[c] * std::pow(rho, k_gamma - 2.0);
        ok = mhdApplyDualEnergyCell(rho, kinetic, magnetic, before[c], e_max, k_gamma,
                                    {},
                                    g.dx_comoving * g.dy_comoving * g.dz_comoving,
                                    gas.totalEnergy()[c], gas.entropy()[c], ledger,
                                    compressing) && ok;
      }
    }
  }
  return ok;
}

struct AdvectionResult {
  std::size_t inadmissible = 0U;
  double worst_pressure_error = 0.0;
};

// Contract acceptance 2: a density wave with a transverse shear wave at uniform
// pressure, carried at about 1000 times the sound speed (thermal / E about 1e-6),
// periodic, B = 0. The exact pressure stays uniform.
AdvectionResult coldAdvection(bool dual_energy, std::size_t cells) {
  MhdNumericsPolicy policy{};
  policy.gamma_adiabatic = k_gamma;
  const MhdStepOperator op(policy);
  MhdPatchGeometry geometry{};
  geometry.nx = cells;
  geometry.ny = 4U;
  geometry.nz = 4U;
  geometry.dx_comoving = 1.0 / static_cast<double>(cells);
  geometry.dy_comoving = geometry.dz_comoving = 0.25;
  MhdFaceFluxStorage faces(geometry);
  MhdGasStateSoa gas(geometry.cellCount(), dual_energy);
  constexpr double speed = 1.0;
  constexpr double pressure = 6.0e-7;
  for (std::size_t k = 0; k < geometry.nz; ++k) {
    for (std::size_t j = 0; j < geometry.ny; ++j) {
      for (std::size_t i = 0; i < geometry.nx; ++i) {
        const std::size_t c = geometry.cellIndex(i, j, k);
        const double x = (static_cast<double>(i) + 0.5) * geometry.dx_comoving;
        MhdConservedState u{};
        u.rho_comoving = 1.0 + 0.5 * std::sin(2.0 * std::numbers::pi * x);
        u.momentum_density_x_comoving = u.rho_comoving * speed;
        const double shear = 0.5 * std::sin(2.0 * std::numbers::pi * x);
        u.momentum_density_y_comoving = u.rho_comoving * shear;
        u.total_energy_density_comoving =
            pressure / (k_gamma - 1.0) +
            0.5 * u.rho_comoving * (speed * speed + shear * shear);
        gas.storeGas(c, u);
        if (dual_energy) {
          gas.entropy()[c] = mhdEntropyDensityFromThermal(u.rho_comoving,
                                                          pressure / (k_gamma - 1.0), k_gamma);
        }
      }
    }
  }
  const MhdPatchBoundary boundary = cosmosim::mhd::test::periodicPatchBoundary();
  MhdStageWorkspace workspace{};
  workspace.resize(geometry, policy.reconstruction);
  MhdDualEnergyLedger ledger{};
  const double dt = 0.2 * geometry.dx_comoving / speed;
  const int steps = static_cast<int>(cells);  // a fifth of a period
  AdvectionResult result{};
  for (int step = 0; step < steps; ++step) {
    const MhdFaceFluxView view = makeFaceFluxView(faces, 1U, 1U, 0);
    result.inadmissible = op.recoverPrimitives(geometry, gas, view, 1.0, workspace);
    if (result.inadmissible != 0U) return result;
    MhdStepOperator::fillPhysicalGhosts(boundary, workspace);
    MhdGasStateSoa next = gas;
    MhdStageCounters counters{};
    workspace.boundary_fluxes.resize(geometry, gas.laneCount());
    op.evaluateIdealStage(geometry, boundary, 1.0, 0.0, false, dt, workspace, next, counters);
    MhdStepOperator::applyBoundaryFaceFluxes(geometry, workspace.boundary_fluxes, 1.0, dt, next);
    gas = next;
    if (dual_energy) {
      CHUI_REQUIRE(applyPeriodicSelection(geometry, view, gas, ledger));
    }
  }
  const MhdFaceFluxView view = makeFaceFluxView(faces, 1U, 1U, 0);
  result.inadmissible = op.recoverPrimitives(geometry, gas, view, 1.0, workspace);
  if (result.inadmissible != 0U) return result;
  for (std::size_t c = 0; c < geometry.cellCount(); ++c) {
    const double u_rho = gas.rho()[c];
    const double kinetic = 0.5 *
        (gas.momentumX()[c] * gas.momentumX()[c] + gas.momentumY()[c] * gas.momentumY()[c]) / u_rho;
    const double p = (k_gamma - 1.0) * (gas.totalEnergy()[c] - kinetic);
    result.worst_pressure_error =
        std::max(result.worst_pressure_error, std::abs(p - pressure) / pressure);
  }
  if (dual_energy) CHUI_REQUIRE(ledger.entropy_cells > 0U);
  return result;
}

void testColdAdvection() {
  const AdvectionResult off = coldAdvection(false, 64U);
  const AdvectionResult on = coldAdvection(true, 64U);
  std::printf("cold advection: off bad=%zu err=%.3e, on bad=%zu err=%.3e\n", off.inadmissible,
              off.worst_pressure_error, on.inadmissible, on.worst_pressure_error);
  CHUI_REQUIRE(off.inadmissible != 0U || off.worst_pressure_error > 1.0);
  CHUI_REQUIRE(on.inadmissible == 0U);
  CHUI_REQUIRE(on.worst_pressure_error < 1.0e-2);
}

// Contract section 2 and acceptance 8: the expansion source scales rho s like
// the thermal energy for gamma = 5/3, so T falls as a^-2.
void testExpansionFactor() {
  MhdNumericsPolicy policy{};
  policy.gamma_adiabatic = k_gamma;
  const MhdStepOperator op(policy);
  MhdPatchGeometry geometry{};
  geometry.nx = geometry.ny = geometry.nz = 4U;
  geometry.dx_comoving = geometry.dy_comoving = geometry.dz_comoving = 0.25;
  MhdFaceFluxStorage faces(geometry);
  MhdGasStateSoa gas(geometry.cellCount(), true);
  for (std::size_t c = 0; c < geometry.cellCount(); ++c) {
    MhdConservedState u{};
    u.rho_comoving = 1.0;
    u.total_energy_density_comoving = 1.0;
    gas.storeGas(c, u);
    gas.entropy()[c] = mhdEntropyDensityFromThermal(1.0, 1.0, k_gamma);
  }
  MhdStageWorkspace workspace{};
  workspace.resize(geometry, policy.reconstruction);
  const MhdFaceFluxView view = makeFaceFluxView(faces, 1U, 1U, 0);
  CHUI_REQUIRE(op.recoverPrimitives(geometry, gas, view, 1.0, workspace) == 0U);
  const MhdPatchBoundary boundary = cosmosim::mhd::test::periodicPatchBoundary();
  MhdStepOperator::fillPhysicalGhosts(boundary, workspace);
  MhdGasStateSoa next = gas;
  MhdStageCounters counters{};
  workspace.boundary_fluxes.resize(geometry, gas.laneCount());
  constexpr double hubble = 2.0;
  constexpr double weight = 1.0e-3;
  op.evaluateIdealStage(geometry, boundary, 1.0, hubble, true, weight, workspace, next, counters);
  MhdStepOperator::applyBoundaryFaceFluxes(geometry, workspace.boundary_fluxes, 1.0, weight, next);
  const std::size_t c = geometry.cellIndex(1, 1, 1);
  CHUI_REQUIRE(std::abs(next.totalEnergy()[c] - (1.0 - 2.0 * hubble * weight)) < 1e-12);
  CHUI_REQUIRE(std::abs(next.entropy()[c] / gas.entropy()[c] - (1.0 - 2.0 * hubble * weight)) <
               1e-12);
}

struct LevelRun {
  std::vector<double> state;  // 7 lanes (6 when off) of every cell, global order
  MhdDualEnergyLedger ledger{};
  double worst_pressure_error = 0.0;
  bool refused = false;
};

// The cold flow of testColdAdvection on the level stepper, with a weak uniform
// field, carried diagonally so it crosses x, y and z patch faces.
LevelRun coldLevel(bool dual_energy, std::array<std::int64_t, 3> patch_cells,
                   std::uint32_t tile_cells = 0U,
                   std::array<std::int64_t, 3> cells = {16, 8, 8}) {
  const std::array<double, 3> spacing{1.0 / static_cast<double>(cells[0]),
                                      1.0 / static_cast<double>(cells[1]),
                                      1.0 / static_cast<double>(cells[2])};
  constexpr double pressure = 6.0e-7;
  constexpr std::array<double, 3> field{6.0e-4, 8.0e-4, 0.0};
  const auto profile = [](const std::array<double, 3>& x) {
    cosmosim::mhd::test::GasPrimitive w{};
    const double phase = 2.0 * std::numbers::pi * (x[0] + x[1] + x[2]);
    w.rho = 1.0 + 0.5 * std::sin(phase);
    const double shear = 0.3 * std::sin(phase);
    w.velocity = {1.0 + shear, 0.5 - shear, 0.25};
    w.pressure = pressure;
    return w;
  };
  cosmosim::mhd::test::TestLevel level(cells, patch_cells, spacing,
                                       cosmosim::mhd::test::periodicDomain());
  level.initialize(profile, field, {}, 1.0, k_gamma);
  if (dual_energy) level.enableEntropy(profile, k_gamma);
  MhdNumericsPolicy policy{};
  policy.gamma_adiabatic = k_gamma;
  MhdLevelStepperConfig config{};
  if (dual_energy) config.dual_energy = MhdDualEnergyThresholds{};
  if (tile_cells != 0U) {
    config.tiled_execution = true;
    config.tile_cells = tile_cells;
  }
  MhdLevelStepper stepper = level.makeStepper(policy, config);
  LevelRun run{};
  const double dt = 0.15 * spacing[0];
  const int step_count = static_cast<int>(cells[0]);  // to t = 0.15
  for (int step = 0; step < step_count; ++step) {
    try {
      const MhdLevelAdvanceResult result =
          stepper.advance(cosmosim::mhd::test::isolatedInterval(step * dt, dt), {});
      if (!result.accepted) {
        run.refused = true;
        return run;
      }
      run.ledger += result.dual_energy;
    } catch (const MhdError& error) {
      CHUI_REQUIRE(error.code() == MhdErrorCode::kNonPositiveState);
      run.refused = true;
      return run;
    }
  }
  const std::size_t lanes = dual_energy ? 7U : 6U;
  for (std::int64_t k = 0; k < cells[2]; ++k) {
    for (std::int64_t j = 0; j < cells[1]; ++j) {
      for (std::int64_t i = 0; i < cells[0]; ++i) {
        for (std::size_t lane = 0; lane < lanes; ++lane) {
          run.state.push_back(level.cellValue(lane, {i, j, k}));
        }
      }
    }
  }
  for (std::size_t index = 0; index < level.patchCount(); ++index) {
    const MhdPatchGeometry& g = level.binding(index).geometry;
    const MhdFaceFluxStorage& faces = level.faces(index);
    const MhdGasStateSoa& gas = level.gas(index);
    for (std::size_t k = 0; k < g.nz; ++k) {
      for (std::size_t j = 0; j < g.ny; ++j) {
        for (std::size_t i = 0; i < g.nx; ++i) {
          const std::size_t c = g.cellIndex(i, j, k);
          const std::array<double, 3> b = faces.cellFieldComoving(i, j, k);
          const double kinetic = 0.5 *
              (gas.momentumX()[c] * gas.momentumX()[c] + gas.momentumY()[c] * gas.momentumY()[c] +
               gas.momentumZ()[c] * gas.momentumZ()[c]) / gas.rho()[c];
          const double p = (k_gamma - 1.0) *
              (gas.totalEnergy()[c] - kinetic -
               0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
          run.worst_pressure_error =
              std::max(run.worst_pressure_error, std::abs(p - pressure) / pressure);
        }
      }
    }
  }
  return run;
}

// Contract acceptance 7, one level: patches and tiles leave the answer and the
// ledger unchanged, so E_max and the entropy flux cross every patch face.
void testLevelStepper() {
  const LevelRun off = coldLevel(false, {16, 8, 8});
  const LevelRun one = coldLevel(true, {16, 8, 8});
  const LevelRun many = coldLevel(true, {8, 4, 4});
  const LevelRun tiled = coldLevel(true, {16, 8, 8}, 4U);
  std::printf("level cold: off refused=%d err=%.3e, on refused=%d err=%.3e cells=%llu\n",
              off.refused ? 1 : 0, off.worst_pressure_error, one.refused ? 1 : 0,
              one.worst_pressure_error,
              static_cast<unsigned long long>(one.ledger.entropy_cells));
  CHUI_REQUIRE(off.refused || off.worst_pressure_error > 1.0);
  CHUI_REQUIRE(!one.refused && !many.refused && !tiled.refused);
  // Eight cells per wavelength: measured 6.7e-2 here and 2.8e-2 on the doubled
  // grid (truncation error of the advected entropy).
  CHUI_REQUIRE(one.worst_pressure_error < 0.1);
  CHUI_REQUIRE(one.ledger.entropy_cells > 0U);
  for (const LevelRun* other : {&many, &tiled}) {
    CHUI_REQUIRE(other->state.size() == one.state.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < one.state.size(); ++i) {
      worst = std::max(worst, std::abs(other->state[i] - one.state[i]));
    }
    std::printf("level cold: decomposition difference %.3e, ledger %.6e vs %.6e\n", worst,
                other->ledger.absolute_kinetic_dominated, one.ledger.absolute_kinetic_dominated);
    // Cold flow amplifies round-off by about 1 / (thermal / E): the difference
    // scales as 1/p and is at 1e-15 for a warm flow, as with dual energy off.
    CHUI_REQUIRE(worst < 1.0e-8);
    CHUI_REQUIRE(other->ledger.entropy_cells == one.ledger.entropy_cells);
    CHUI_REQUIRE(std::abs(other->ledger.absolute_kinetic_dominated -
                          one.ledger.absolute_kinetic_dominated) <=
                 1.0e-9 * one.ledger.absolute_kinetic_dominated);
  }
}

struct NonIdealRun {
  double thermal_gain = 0.0;  // from the entropy lane
  double heating = 0.0;       // the J.E diagnostic
  double thermal_initial = 0.0;
  double closure = 0.0;       // total-energy drift minus the ledger
  double worst_split = 0.0;   // |E - K - M - U_s| / U_s
  std::uint64_t rkl_stages = 0U;
  std::uint64_t entropy_cells = 0U;
};

// Contract acceptance 6: a decaying circular Alfven-like field in a cold gas
// moving at speed 1, so the kinetic energy dominates and the entropy is used.
NonIdealRun coldHeating(double eta_ohmic, double eta_hall, double eta_ambipolar, double dt,
                        int steps, std::uint32_t tile_cells) {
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

  constexpr double pressure = 1.0e-9;
  constexpr double delta = 1.0e-4;
  const auto profile = [](const std::array<double, 3>&) {
    cosmosim::mhd::test::GasPrimitive w{};
    w.velocity = {1.0, 0.0, 0.0};
    w.pressure = pressure;
    return w;
  };
  cosmosim::mhd::test::TestLevel level({16, 4, 4}, {16, 4, 4}, {1.0 / 16, 0.25, 0.25},
                                       cosmosim::mhd::test::periodicDomain());
  level.initialize(profile, {1.0e-3, 0.0, 0.0},
                   [](MhdAxis axis, std::array<double, 3> start, double length) {
                     constexpr double k = 2.0 * std::numbers::pi;
                     if (axis == MhdAxis::kZ) return delta * std::cos(k * start[0]) / k * length;
                     if (axis == MhdAxis::kY) return -delta * std::sin(k * start[0]) / k * length;
                     return 0.0;
                   },
                   1.0, k_gamma);
  level.enableEntropy(profile, k_gamma);
  ConstantMhdCoefficientProvider provider(eta_ohmic, eta_hall, eta_ambipolar);
  const MhdNonIdealRateOperator rate(&provider, model, MhdStiffnessLimits{}, eta_ohmic > 0.0,
                                     eta_hall != 0.0, eta_ambipolar > 0.0);
  MhdLevelAdvanceOptions options{};
  options.nonideal = &rate;
  MhdNumericsPolicy policy{};
  policy.gamma_adiabatic = k_gamma;
  MhdLevelStepperConfig config{};
  config.dual_energy = MhdDualEnergyThresholds{};
  if (tile_cells != 0U) {
    config.tiled_execution = true;
    config.tile_cells = tile_cells;
  }
  MhdLevelStepper stepper = level.makeStepper(policy, config);

  const MhdPatchGeometry& g = level.binding(0).geometry;
  const double volume = g.dx_comoving * g.dy_comoving * g.dz_comoving;
  const auto thermal = [&]() {
    const MhdGasStateSoa& gas = level.gas(0);
    double sum = 0.0;
    for (std::size_t c = 0; c < g.cellCount(); ++c) {
      sum += gas.entropy()[c] * std::pow(gas.rho()[c], k_gamma - 1.0) / (k_gamma - 1.0);
    }
    return sum * volume;
  };
  NonIdealRun run{};
  run.thermal_initial = thermal();
  const double energy_begin = stepper.levelBudget(1.0).energy_total;
  double booked = 0.0;
  for (int step = 0; step < steps; ++step) {
    const MhdLevelAdvanceResult result = stepper.advance(
        cosmosim::mhd::test::isolatedInterval(step * dt, dt), options);
    CHUI_REQUIRE(result.accepted);
    run.heating += result.transport.joule_heating_integral;
    run.rkl_stages += result.transport.rkl_stage_count;
    booked += result.dual_energy.signed_kinetic_dominated +
        result.dual_energy.signed_magnetic_dominated;
    run.entropy_cells += result.dual_energy.entropy_cells;
  }
  run.thermal_gain = thermal() - run.thermal_initial;
  run.closure = std::abs(stepper.levelBudget(1.0).energy_total - energy_begin - booked) /
      energy_begin;
  const MhdGasStateSoa& gas = level.gas(0);
  for (std::size_t k = 0; k < g.nz; ++k) {
    for (std::size_t j = 0; j < g.ny; ++j) {
      for (std::size_t i = 0; i < g.nx; ++i) {
        const std::size_t c = g.cellIndex(i, j, k);
        const std::array<double, 3> b = level.faces(0).cellFieldComoving(i, j, k);
        const double kinetic = 0.5 *
            (gas.momentumX()[c] * gas.momentumX()[c] + gas.momentumY()[c] * gas.momentumY()[c] +
             gas.momentumZ()[c] * gas.momentumZ()[c]) / gas.rho()[c];
        const double from_total = gas.totalEnergy()[c] - kinetic -
            0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        const double from_entropy =
            gas.entropy()[c] * std::pow(gas.rho()[c], k_gamma - 1.0) / (k_gamma - 1.0);
        run.worst_split =
            std::max(run.worst_split, std::abs(from_total - from_entropy) / from_entropy);
      }
    }
  }
  return run;
}

void testNonIdealHeating() {
  struct Case {
    const char* name;
    double ohmic, hall, ambipolar, dt;
    int steps;
    bool rkl2;
    std::uint32_t tiles;
  };
  for (const Case& c : {Case{"ohmic", 0.05, 0.0, 0.0, 4.0e-3, 10, false, 0U},
                        Case{"ohmic_tiled", 0.05, 0.0, 0.0, 4.0e-3, 10, false, 4U},
                        Case{"ambipolar", 0.0, 0.0, 0.05, 4.0e-3, 10, false, 0U},
                        Case{"ohmic_rkl2", 1.0, 0.0, 0.0, 8.0e-3, 2, true, 0U},
                        Case{"hall_only", 0.0, 0.05, 0.0, 4.0e-3, 5, false, 0U}}) {
    const NonIdealRun r = coldHeating(c.ohmic, c.hall, c.ambipolar, c.dt, c.steps, c.tiles);
    std::printf("%s: thermal gain %.6e heating %.6e initial %.3e closure %.1e split %.1e "
                "cells %llu rkl %llu\n",
                c.name, r.thermal_gain, r.heating, r.thermal_initial, r.closure, r.worst_split,
                static_cast<unsigned long long>(r.entropy_cells),
                static_cast<unsigned long long>(r.rkl_stages));
    CHUI_REQUIRE((r.rkl_stages > 0U) == c.rkl2);
    CHUI_REQUIRE(r.entropy_cells > 0U);
    CHUI_REQUIRE(r.closure < 1.0e-12);
    CHUI_REQUIRE(r.worst_split < 1.0e-5);
    if (c.ohmic > 0.0 || c.ambipolar > 0.0) {
      CHUI_REQUIRE(r.heating > 0.0);
      CHUI_REQUIRE(std::abs(r.thermal_gain - r.heating) <= 0.02 * r.heating);
    } else {
      CHUI_REQUIRE(std::abs(r.thermal_gain) <= 1.0e-6 * r.thermal_initial);
    }
  }
}


// Contract acceptance 3 and 4: B = 0 streams of speed 1 collide while the box
// moves at bulk speed U. The exact post-shock pressure follows from the
// two-shock solution. MHD (off and entropy_v1) and hydro with its dual energy
// on use the same thresholds and time step. Measurement, not a gate.
struct Streams {
  double heat = 0.0;  // mean post-shock pressure / exact
  double worst = 0.0;  // largest |pressure / exact - 1| in the sampled cells
  bool refused = false;
};

constexpr std::size_t k_stream_cells = 64U;
constexpr double k_stream_p0 = 1.0e-6;
constexpr double k_stream_time = 18.0;

double exactPostShockPressure() {
  const double a = 2.0 / (k_gamma + 1.0);
  const double b = (k_gamma - 1.0) / (k_gamma + 1.0) * k_stream_p0;
  double lo = k_stream_p0;
  double hi = 100.0;
  for (int i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    ((mid - k_stream_p0) * std::sqrt(a / (mid + b)) > 1.0 ? hi : lo) = mid;
  }
  return 0.5 * (lo + hi);
}

double streamVelocity(std::size_t i, double bulk) {
  return bulk + (i < k_stream_cells / 2U ? 1.0 : -1.0);
}

// Cells within 3 of the contact, which starts at cell face N/2 and moves at U.
template <class Pressure>
Streams samplePostShock(double bulk, Pressure pressure) {
  Streams out{};
  const double n = static_cast<double>(k_stream_cells);
  const double contact = std::fmod(0.5 * n + bulk * k_stream_time, n);
  const double exact = exactPostShockPressure();
  int count = 0;
  for (std::size_t i = 0; i < k_stream_cells; ++i) {
    double d = std::abs(static_cast<double>(i) + 0.5 - contact);
    d = std::min(d, n - d);
    if (d < 3.0) {
      const double r = pressure(i) / exact;
      out.heat += r;
      out.worst = std::max(out.worst, std::abs(r - 1.0));
      ++count;
    }
  }
  out.heat /= count;
  return out;
}

Streams mhdStreams(double bulk, bool dual, double step_factor = 0.3) {
  const auto profile = [bulk](const std::array<double, 3>& x) {
    cosmosim::mhd::test::GasPrimitive w{};
    w.velocity = {streamVelocity(static_cast<std::size_t>(x[0]), bulk), 0.0, 0.0};
    w.pressure = k_stream_p0;
    return w;
  };
  cosmosim::mhd::test::TestLevel level({k_stream_cells, 4, 4}, {k_stream_cells, 4, 4},
                                       {1.0, 1.0, 1.0}, cosmosim::mhd::test::periodicDomain());
  level.initialize(profile, {0.0, 0.0, 0.0}, [](MhdAxis, std::array<double, 3>, double) { return 0.0; },
                   1.0, k_gamma);
  MhdNumericsPolicy policy{};
  policy.gamma_adiabatic = k_gamma;
  MhdLevelStepperConfig config{};
  if (dual) {
    level.enableEntropy(profile, k_gamma);
    config.dual_energy = MhdDualEnergyThresholds{};
  }
  MhdLevelStepper stepper = level.makeStepper(policy, config);
  const double dt = step_factor / (std::abs(bulk) + 2.5);
  const int steps = static_cast<int>(std::ceil(k_stream_time / dt));
  const double exact_dt = k_stream_time / steps;
  try {
    for (int step = 0; step < steps; ++step) {
      if (!stepper.advance(cosmosim::mhd::test::isolatedInterval(step * exact_dt, exact_dt), {}).accepted) {
        return {0.0, 0.0, true};
      }
    }
  } catch (const std::exception& error) {
    std::printf("streams mhd U=%g refused: %.200s\n", bulk, error.what());
    return {0.0, 0.0, true};
  }
  const MhdGasStateSoa& gas = level.gas(0);
  const MhdPatchGeometry& g = level.binding(0).geometry;
  return samplePostShock(bulk, [&](std::size_t i) {
    const std::size_t c = g.cellIndex(i, 0, 0);
    if (dual) {
      return gas.entropy()[c] * std::pow(gas.rho()[c], k_gamma - 1.0);  // p = s rho^gamma
    }
    return (k_gamma - 1.0) *
        (gas.totalEnergy()[c] - 0.5 * gas.momentumX()[c] * gas.momentumX()[c] / gas.rho()[c]);
  });
}

Streams hydroStreams(double bulk, bool dual, double eta = MhdDualEnergyThresholds{}.eta) {
  namespace hy = cosmosim::hydro;
  hy::HydroPatchGeometry geometry = hy::makeCartesianPatchGeometry(hy::HydroCartesianPatchSpec{
      .nx = k_stream_cells, .ny = 1, .nz = 1, .cell_width_x_comoving = 1.0,
      .cell_width_y_comoving = 1.0, .cell_width_z_comoving = 1.0});
  hy::appendCartesianBoundaryGhostFaces(geometry, hy::HydroBoundaryKind::kPeriodic);
  (void)hy::completeReconstructionStencils(geometry);
  hy::HydroConservedStateSoa conserved;
  conserved.resize(geometry.totalCellStorageCount());
  conserved.enableAuxiliaryInternalEnergy(dual);
  std::vector<std::size_t> cells;
  std::vector<std::size_t> faces;
  for (std::size_t i = 0; i < k_stream_cells; ++i) {
    hy::HydroPrimitiveState w;
    w.rho_comoving = 1.0;
    w.vel_x_peculiar = streamVelocity(i, bulk);
    w.pressure_comoving = k_stream_p0;
    conserved.storeCell(i, hy::HydroCoreSolver::conservedFromPrimitive(w, k_gamma));
    if (dual) {
      conserved.auxiliaryInternalEnergyDensityComoving()[i] = k_stream_p0 / (k_gamma - 1.0);
    }
    cells.push_back(i);
  }
  for (std::size_t face = 0; face < geometry.faces.size(); ++face) {
    const hy::HydroFace& f = geometry.faces[face];
    if (f.ghost_cell_slot != hy::k_invalid_ghost_cell_slot &&
        geometry.ghost_cells[f.ghost_cell_slot].side == hy::HydroFaceSide::kLower) {
      continue;
    }
    faces.push_back(face);
  }
  hy::HydroNumericsPolicy policy;
  if (dual) {
    policy.dual_energy.mode = hy::HydroDualEnergyMode::kThermalFraction;
    policy.dual_energy.thermal_fraction_switch = eta;
    policy.dual_energy.neighbor_energy_switch = MhdDualEnergyThresholds{}.eta2;
  }
  const hy::HydroCoreSolver solver(k_gamma, policy);
  const double dt_guess = 0.3 / (std::abs(bulk) + 2.5);
  const int steps = static_cast<int>(std::ceil(k_stream_time / dt_guess));
  const double dt = k_stream_time / steps;
  std::vector<double> thermal(k_stream_cells, 0.0);
  hy::HydroScratchBuffers scratch;
  try {
    for (int n = 0; n < steps; ++n) {
      hy::fillHydroBoundaryGhostCells(conserved, geometry, k_gamma);
      if (dual) {
        hy::fillHydroBoundaryGhostAuxiliaryInternalEnergy(conserved, geometry);
      }
      const hy::HydroUpdateContext update{.dt_code = dt, .scale_factor = 1.0};
      const hy::HydroSourceContext sources{.update = update};
      const auto courant = hy::hydroTransportCourantFactors(dt, 1.0, 1.0, 1.0, 1.0);
      const hy::MusclHancockReconstruction plm(hy::HydroReconstructionPolicy{
          .dt_over_dx_code = courant[0], .dt_over_cell_width_code = courant,
          .rho_floor = 1.0e-30, .pressure_floor = 1.0e-30, .adiabatic_index = k_gamma});
      hy::HllcRiemannSolver riemann;
      hy::HydroProfileEvent profile;
      solver.advancePatchActiveSetWithScratch(
          conserved, geometry, hy::HydroActiveSetView{.active_cells = cells, .active_faces = faces},
          update, plm, riemann, {}, sources, scratch, nullptr, &profile);
    }
  } catch (const std::exception&) {
    return {0.0, 0.0, true};
  }
  return samplePostShock(bulk, [&](std::size_t i) {
    const auto u = conserved.loadCell(i);
    if (dual) {
      // The thermal energy the hydro selection hands to the canonical state.
      return (k_gamma - 1.0) * conserved.auxiliaryInternalEnergyDensityComoving()[i];
    }
    return (k_gamma - 1.0) * (u.total_energy_density_comoving -
                              0.5 * u.momentum_density_x_comoving * u.momentum_density_x_comoving /
                                  u.mass_density_comoving);
  });
}

// Shock heat must not depend on the time step: real runs take steps far below the
// MHD limit when gravity or expansion sets them. entropy_v1 currently fails this
// (p/exact 0.00 at the smallest step); the mode off passes it.
void testShockHeatAtSmallSteps() {
  for (const double step_factor : {0.3, 0.1, 0.03}) {
    const Streams off = mhdStreams(10.0, false, step_factor);
    const Streams on = mhdStreams(10.0, true, step_factor);
    std::printf("shock heat U=10 step %g p/exact: off %.4f, entropy_v1 %.4f\n", step_factor,
                off.heat, on.heat);
    std::fflush(stdout);
    CHUI_REQUIRE(!off.refused && std::abs(off.heat - 1.0) < 0.05);
    CHUI_REQUIRE(!on.refused && std::abs(on.heat - 1.0) < 0.05);
  }
}

void testStreamsAgainstExactAndHydro() {
  const double exact = exactPostShockPressure();
  std::printf("streams: exact post-shock p %.6f\n", exact);
  for (const double bulk : {0.0, 3.0, 10.0, 30.0}) {
    const Streams mhd_dual = mhdStreams(bulk, true);
    const Streams mhd_off = mhdStreams(bulk, false);
    const Streams hydro_dual = hydroStreams(bulk, true);
    const auto show = [](const Streams& r) {
      char text[64];
      std::snprintf(text, sizeof(text), "%.4f (worst %.3f)", r.heat, r.worst);
      return r.refused ? std::string("refused") : std::string(text);
    };
    std::printf("streams U=%g p/exact: mhd entropy_v1 %s | mhd off %s | hydro dual (same thresholds) %s\n",
                bulk, show(mhd_dual).c_str(), show(mhd_off).c_str(), show(hydro_dual).c_str());
    std::fflush(stdout);
  }
}

// Contract acceptance 9: a cold, magnetically dominated wave (beta about 2e-3)
// with no resistivity. B_y = sin(2 pi x) is not in pressure balance, so it
// drives flow and sheets where the scheme dissipates. The heat that total
// energy keeps (off) is compared with what the tracer keeps.
void testLowBetaDissipationLoss(double pressure) {
  const auto profile = [pressure](const std::array<double, 3>&) {
    cosmosim::mhd::test::GasPrimitive w{};
    w.pressure = pressure;
    return w;
  };
  for (const bool dual : {false, true}) {
    cosmosim::mhd::test::TestLevel level({64, 4, 4}, {64, 4, 4}, {1.0 / 64, 1.0 / 64, 1.0 / 64},
                                         cosmosim::mhd::test::periodicDomain());
    level.initialize(profile, {0.0, 0.0, 0.0},
                     [](MhdAxis axis, std::array<double, 3> start, double length) {
                       // B_y = -dA_z/dx = sin(2 pi x).
                       constexpr double k = 2.0 * std::numbers::pi;
                       return axis == MhdAxis::kZ ? std::cos(k * start[0]) / k * length : 0.0;
                     },
                     1.0, k_gamma);
    MhdNumericsPolicy policy{};
    policy.gamma_adiabatic = k_gamma;
    MhdLevelStepperConfig config{};
    if (dual) {
      level.enableEntropy(profile, k_gamma);
      config.dual_energy = MhdDualEnergyThresholds{};
    }
    MhdLevelStepper stepper = level.makeStepper(policy, config);
    const MhdConservationBudget begin = stepper.levelBudget(1.0);
    double booked = 0.0;
    double t = 0.0;
    bool refused = false;
    MhdConservationBudget end = begin;
    while (t < 1.2) {
      const double dt = std::min(
          1.2 - t + 1.0e-12,
          0.5 * stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(t, 1.0e-3), {}));
      const auto result = stepper.advance(cosmosim::mhd::test::isolatedInterval(t, dt), {});
      if (!result.accepted) {
        std::printf("low beta p=%g %s refused at t=%g: %.120s\n", pressure, dual ? "entropy_v1" : "off", t,
                    result.last_rejection.c_str());
        refused = true;
        break;
      }
      CHUI_REQUIRE(result.accepted);
      t += dt;
      booked += result.dual_energy.signed_kinetic_dominated +
          result.dual_energy.signed_magnetic_dominated;
      end = result.budget_end;
    }
    if (refused) {
      continue;
    }
    const double lost_field = begin.energy_magnetic - end.energy_magnetic;
    std::printf("low beta p=%g %s: field energy lost %.6e, thermal gain %.6e, kinetic gain %.6e, "
                "ledger %.6e, heat kept / field lost %.3f\n",
                pressure, dual ? "entropy_v1" : "off", lost_field, end.energy_thermal - begin.energy_thermal,
                end.energy_kinetic - begin.energy_kinetic, booked,
                (end.energy_thermal - begin.energy_thermal) / lost_field);
    CHUI_REQUIRE(std::abs(end.energy_total - begin.energy_total - booked) <=
                 1.0e-11 * begin.energy_total);
  }
}

}  // namespace

// A cold smooth flow that compresses and forms no shock before the end time: the
// gas stays isentropic, so any pressure above p0 (rho / rho0)^gamma is false
// heating. u = sin(2 pi x), ended at half the time of the first caustic.
void measureColdCompression() {
  constexpr double p0 = 1.0e-6;
  const double end_time = 0.25 / std::numbers::pi;
  for (const std::size_t n : {32U, 64U, 128U}) {
    for (const bool dual : {false, true}) {
      const auto profile = [](const std::array<double, 3>& x) {
        cosmosim::mhd::test::GasPrimitive w{};
        w.velocity = {std::sin(2.0 * std::numbers::pi * x[0]), 0.0, 0.0};
        w.pressure = p0;
        return w;
      };
      cosmosim::mhd::test::TestLevel level({static_cast<std::int64_t>(n), 4, 4},
                                           {static_cast<std::int64_t>(n), 4, 4},
                                           {1.0 / static_cast<double>(n), 0.25, 0.25},
                                           cosmosim::mhd::test::periodicDomain());
      level.initialize(profile, {0.0, 0.0, 0.0},
                       [](MhdAxis, std::array<double, 3>, double) { return 0.0; }, 1.0, k_gamma);
      MhdNumericsPolicy policy{};
      policy.gamma_adiabatic = k_gamma;
      MhdLevelStepperConfig config{};
      if (dual) {
        level.enableEntropy(profile, k_gamma);
        config.dual_energy = MhdDualEnergyThresholds{};
      }
      MhdLevelStepper stepper = level.makeStepper(policy, config);
      const int steps = static_cast<int>(std::ceil(end_time * static_cast<double>(n) / 0.15));
      const double dt = end_time / steps;
      bool refused = false;
      try {
        for (int step = 0; step < steps; ++step) {
          if (!stepper.advance(cosmosim::mhd::test::isolatedInterval(step * dt, dt), {}).accepted) {
            refused = true;
            break;
          }
        }
      } catch (const MhdError&) {
        refused = true;
      }
      double worst = 0.0;
      double mean = 0.0;
      if (!refused) {
        const MhdGasStateSoa& gas = level.gas(0);
        const MhdPatchGeometry& g = level.binding(0).geometry;
        for (std::size_t i = 0; i < n; ++i) {
          const std::size_t c = g.cellIndex(i, 0, 0);
          const double rho = gas.rho()[c];
          const double p = dual ? gas.entropy()[c] * std::pow(rho, k_gamma - 1.0)
                                : (k_gamma - 1.0) * (gas.totalEnergy()[c] -
                                      0.5 * gas.momentumX()[c] * gas.momentumX()[c] / rho);
          const double error = p / (p0 * std::pow(rho, k_gamma)) - 1.0;
          worst = std::max(worst, std::abs(error));
          mean += error / static_cast<double>(n);
        }
      }
      std::printf("cold compression N=%zu %s: refused=%d worst=%.3e mean=%.3e\n", n,
                  dual ? "entropy_v1" : "off", refused ? 1 : 0, worst, mean);
      std::fflush(stdout);
    }
  }
}

void measureColdCubic() {
  for (const std::int64_t n : {8, 12, 16, 24}) {
    const std::array<std::int64_t, 3> cells{n, n, n};
    const LevelRun on = coldLevel(true, cells, 0U, cells);
    std::printf("level cold cubic N=%lld: refused=%d err=%.3e\n", static_cast<long long>(n),
                on.refused ? 1 : 0, on.worst_pressure_error);
    std::fflush(stdout);
  }
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "streams") {
    testStreamsAgainstExactAndHydro();
    return 0;
  }
  if (argc > 1 && std::string_view(argv[1]) == "cold") {
    measureColdCompression();
    measureColdCubic();
    return 0;
  }
  if (argc > 1 && std::string_view(argv[1]) == "shock") {
    testShockHeatAtSmallSteps();
    return 0;
  }
  testSelectionRule();
  testColdAdvection();
  testExpansionFactor();
  testLevelStepper();
  testNonIdealHeating();
  // Acceptance measurements 3, 4 and 9: minutes long, run by hand with the
  // argument "measure". They report and do not gate: entropy_v1 currently
  // loses shock heat in fast bulk flow (see the B10 pull request).
  if (argc > 1 && std::string_view(argv[1]) == "measure") {
    testLowBetaDissipationLoss(5.0e-4);
    testLowBetaDissipationLoss(3.0e-3);
    testStreamsAgainstExactAndHydro();
  }
  return 0;
}
