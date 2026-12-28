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
#include "cosmosim/mhd/mhd_step_operator.hpp"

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

}  // namespace

int main() {
  testSelectionRule();
  testColdAdvection();
  testExpansionFactor();
  return 0;
}
