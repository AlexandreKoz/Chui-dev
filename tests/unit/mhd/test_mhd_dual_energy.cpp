// CHUI-MHD dual-energy contract v01, kernel level: the conditional entropy lane,
// its mass-flux transport, the expansion factor, the selection rule and ledger.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numbers>
#include <vector>

#include "mhd_test_fixtures.hpp"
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
        ok = mhdApplyDualEnergyCell(rho, kinetic, magnetic, before[c], e_max, k_gamma,
                                    {k_eta, k_eta2},
                                    g.dx_comoving * g.dy_comoving * g.dz_comoving,
                                    gas.totalEnergy()[c], gas.entropy()[c], ledger) && ok;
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
                   std::uint32_t tile_cells = 0U) {
  constexpr std::array<std::int64_t, 3> cells{16, 8, 8};
  constexpr std::array<double, 3> spacing{1.0 / 16.0, 1.0 / 8.0, 1.0 / 8.0};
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
  if (dual_energy) config.dual_energy = MhdDualEnergyThresholds{k_eta, k_eta2};
  if (tile_cells != 0U) {
    config.tiled_execution = true;
    config.tile_cells = tile_cells;
  }
  MhdLevelStepper stepper = level.makeStepper(policy, config);
  LevelRun run{};
  const double dt = 0.15 * spacing[0];
  for (int step = 0; step < 16; ++step) {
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
  config.dual_energy = MhdDualEnergyThresholds{k_eta, k_eta2};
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

}  // namespace

int main() {
  testSelectionRule();
  testColdAdvection();
  testExpansionFactor();
  testLevelStepper();
  testNonIdealHeating();
  return 0;
}
