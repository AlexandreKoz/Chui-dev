// CHUI-RT-BH-AGN-REF-v1 V01/V02/V03/V04 radiation core tests: M1 closure
// limits and wave-speed bounds, joint admissible limiter, spectral contract
// identities, frequency-redshift conservation, free-streaming pulse speed,
// grey implicit LTE relaxation conservation, PD-ARS runtime vacuum/energy
// invariants, AMR transfer conservation, VET projection, MC reproducibility.
// NOT RUN in pass 01.
#include "../support/test_require.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/radiation/radiation_amr.hpp"
#include "cosmosim/radiation/radiation_angular.hpp"
#include "cosmosim/radiation/radiation_closure.hpp"
#include "cosmosim/radiation/radiation_cosmology.hpp"
#include "cosmosim/radiation/radiation_matter_coupling.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_spectrum.hpp"
#include "cosmosim/radiation/radiation_transport.hpp"

namespace r = cosmosim::radiation;
namespace c = cosmosim::core;

namespace {

bool close(double a, double b, double rel, double abs_floor = 1.0e-300) {
  return std::abs(a - b) <= std::max(rel * std::max(std::abs(a), std::abs(b)), abs_floor);
}

void testClosureLimits() {
  CHUI_REQUIRE(close(r::m1EddingtonFactor(0.0), 1.0 / 3.0, 1.0e-15));
  CHUI_REQUIRE(close(r::m1EddingtonFactor(1.0), 1.0, 1.0e-15));
  const auto iso = r::m1PressureTensor({3.0, {0.0, 0.0, 0.0}}, 1.0);
  CHUI_REQUIRE(close(iso[0], 1.0, 1.0e-15) && iso[1] == 0.0 && close(iso[8], 1.0, 1.0e-15));
  const auto beam = r::m1PressureTensor({2.0, {0.0, 2.0, 0.0}}, 1.0);
  CHUI_REQUIRE(close(beam[4], 2.0, 1.0e-12) && std::abs(beam[0]) < 1.0e-12);
  // Wave speeds: isotropic +-c/sqrt3; free-streaming beam along x travels at c.
  const auto s_iso = r::m1WaveSpeeds({1.0, {0.0, 0.0, 0.0}}, 0, 1.0);
  CHUI_REQUIRE(close(s_iso.max, 1.0 / std::sqrt(3.0), 1.0e-12));
  const auto s_beam = r::m1WaveSpeeds({1.0, {0.999999, 0.0, 0.0}}, 0, 1.0);
  CHUI_REQUIRE(s_beam.max <= 1.0 && s_beam.max > 0.99);
  // Rotational invariance of the bounds: beam along y probed along y.
  const auto s_beam_y = r::m1WaveSpeeds({1.0, {0.0, 0.999999, 0.0}}, 1, 1.0);
  CHUI_REQUIRE(close(s_beam.max, s_beam_y.max, 1.0e-12));
  // Joint limiter keeps both face states admissible.
  const r::M1State base{1.0, {0.9, 0.0, 0.0}};
  const r::M1State delta{-0.5, {0.5, 0.0, 0.0}};
  const double theta = r::m1AdmissibleFraction(base, delta, 1.0);
  CHUI_REQUIRE(theta < 1.0 && theta > 0.0);
  const r::M1State lim{base.energy + theta * delta.energy, {base.flux[0] + theta * delta.flux[0], 0.0, 0.0}};
  CHUI_REQUIRE(r::m1Admissible(lim, 1.0, 1.0e-10));
}

void testSpectralIdentities() {
  r::SpectralShape bb;
  bb.kind = r::SpectralShapeKind::kBlackbody;
  bb.blackbody_temperature_k = 1.0e5;
  const auto def = r::buildRadiationSpectralDefinition("ionizing3", 100.0, bb);
  CHUI_REQUIRE(def.groupCount() == 3U && def.sha256.size() == 64U);
  CHUI_REQUIRE(close(r::photoionizationCrossSectionCm2(r::RadiationAbsorber::kHI, r::k_ionization_potential_hi_ev),
                     6.30e-18, 1.0e-12));
  CHUI_REQUIRE(r::photoionizationCrossSectionCm2(r::RadiationAbsorber::kHI, 13.0) == 0.0);
  for (const auto& g : def.groups) {
    CHUI_REQUIRE(g.mean_photon_energy_ev > g.lower_ev && g.mean_photon_energy_ev < g.upper_ev);
    for (std::size_t a = 0; a < r::k_radiation_absorber_count; ++a) {
      // sigma_N (E/<h nu>) eps == sigma_E E (exact by construction).
      if (g.sigma_number_cm2[a] > 0.0) {
        CHUI_REQUIRE(close(g.sigma_number_cm2[a] / g.mean_photon_energy_ev * g.absorbed_energy_per_ionization_ev[a],
                           g.sigma_energy_cm2[a], 1.0e-12));
      }
    }
  }
  const auto frac = r::radiationGroupLuminosityFractions(def, bb);
  CHUI_REQUIRE(close(frac[0] + frac[1] + frac[2], 1.0, 1.0e-14));
}

void testRedshiftTransferConservesInteriorEnergy() {
  r::SpectralShape flat;
  const auto def = r::buildRadiationSpectralDefinition("ionizing3", 100.0, flat);
  std::vector<double> e{1.0, 2.0, 3.0}, gx{0.1, 0.2, 0.3}, gy(3, 0.0), gz(3, 0.0);
  r::RadiationRedshiftLedger ledger;
  r::applyFrequencyRedshiftCell(def, 1.0e-3, 1.0, e, gx, gy, gz, 1.0, ledger);
  CHUI_REQUIRE(close(e[0] + e[1] + e[2] + ledger.leaked_comoving_energy, 6.0, 1.0e-14));
  CHUI_REQUIRE(e[2] < 3.0 && ledger.leaked_comoving_energy > 0.0);
}

c::SimulationState makeRadiationState(std::uint32_t n, double extent) {
  c::SimulationState s;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.first_cell[0] = 0U;
  s.patches.cell_count[0] = n * n * n;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = extent;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = static_cast<std::uint16_t>(n);
  s.patches.owning_rank[0] = 0U;
  s.resizeCells(n * n * n);
  return s;
}

void testVacuumAndPulseConservation() {
  auto s = makeRadiationState(16U, 1.0);
  r::SpectralShape flat;
  r::RadiationRuntimeSettings rs;
  rs.spectrum = r::buildRadiationSpectralDefinition("grey", 0.0, flat);
  rs.config.enabled = true;
  rs.config.spectral_profile = c::RtSpectralProfileConfig::kGrey;
  rs.coupling.c_code = 1.0;
  rs.coupling.c_hat_code = 1.0;
  rs.transport.c_hat_code = 1.0;
  rs.transport.boundary = c::RtBoundaryConfig::kPeriodic;
  rs.transport.domain_extent_comoving = {1.0, 1.0, 1.0};
  r::allocateRadiationState(s, rs.spectrum, 1.0, 1.0, 0U);
  CHUI_REQUIRE(s.radiation.isConsistent());
  const r::RadiationRuntime runtime(rs);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.1;
  in.frame_end = cosmosim::physics::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  // Vacuum stays vacuum.
  const auto vac = runtime.advanceInterval(s, in);
  CHUI_REQUIRE(vac.substeps > 0U);
  for (const double v : s.radiation.energy_density_comoving) CHUI_REQUIRE(v == 0.0);
  // Gaussian pulse in a periodic box: total energy conserved by the
  // conservative fluxes (no sources/sinks), state stays admissible.
  double e0 = 0.0;
  for (std::size_t i = 0; i < s.radiation.energy_density_comoving.size(); ++i) {
    const std::uint32_t ix = static_cast<std::uint32_t>(i % 16U);
    const double x = (ix + 0.5) / 16.0 - 0.5;
    s.radiation.energy_density_comoving[i] = 1.0e-6 + std::exp(-x * x / 0.005);
    e0 += s.radiation.energy_density_comoving[i];
  }
  (void)runtime.advanceInterval(s, in);
  double e1 = 0.0;
  for (std::size_t i = 0; i < s.radiation.energy_density_comoving.size(); ++i) {
    e1 += s.radiation.energy_density_comoving[i];
    CHUI_REQUIRE(r::m1Admissible({s.radiation.energy_density_comoving[i],
                                  {s.radiation.flux_x_comoving[i], s.radiation.flux_y_comoving[i],
                                   s.radiation.flux_z_comoving[i]}},
                                 1.0, 1.0e-10));
  }
  CHUI_REQUIRE(close(e0, e1, 1.0e-12));
}

void testGreyImplicitRelaxationConservesEnergy() {
  r::RadiationMatterCell cell;
  cell.density = 1.0;
  cell.specific_internal_energy = 2.0;
  cell.temperature_per_specific_energy = 1.0;  // T = u
  r::RadiationCouplingConstants k;
  k.c_code = 10.0;
  k.c_hat_code = 10.0;
  k.kappa_absorption_code = 5.0;
  k.radiation_constant_code = 1.0e-2;
  double e = 0.01;
  std::array<double, 3> g{0.0, 0.0, 0.0};
  const double total0 = 2.0 + e;
  const auto res = r::solveGreyThermalImplicit(cell, e, g, 10.0, k);
  CHUI_REQUIRE(res.converged);
  CHUI_REQUIRE(close(cell.specific_internal_energy + e, total0, 1.0e-9));
  // Long implicit step approaches LTE: E -> a T^4.
  const double t = cell.specific_internal_energy;
  CHUI_REQUIRE(close(e, 1.0e-2 * t * t * t * t, 1.0e-2));
}

void testAmrTransferConservative() {
  const r::M1State parent{2.0, {0.5, 0.1, 0.0}};
  std::array<std::array<r::M1State, 2>, 3> nb{};
  for (auto& axis : nb) {
    axis[0] = {1.0, {0.2, 0.0, 0.0}};
    axis[1] = {3.0, {0.9, 0.1, 0.0}};
  }
  const auto kids = r::prolongRadiationParent(parent, nb, 1.0);
  const auto back = r::restrictRadiationChildren(kids);
  CHUI_REQUIRE(close(back.energy, parent.energy, 1.0e-14));
  CHUI_REQUIRE(close(back.flux[0], parent.flux[0], 1.0e-14));
  for (const auto& k : kids) CHUI_REQUIRE(r::m1Admissible(k, 1.0, 1.0e-12));
}

void testVetAndMonteCarloReproducibility() {
  // Isotropic samples -> f = I/3.
  std::vector<std::array<double, 3>> dirs{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  const auto vet = r::vetFromAngularSamples(dirs, std::vector<double>(6, 1.0), std::vector<double>(6, 1.0));
  CHUI_REQUIRE(vet.defined && close(vet.f[0], 1.0 / 3.0, 1.0e-12) && close(vet.f[0] + vet.f[4] + vet.f[8], 1.0, 1.0e-12));
  CHUI_REQUIRE(r::radiationCounterRandom(1U, 2U, 3U) == r::radiationCounterRandom(1U, 2U, 3U));
  CHUI_REQUIRE(r::radiationCounterRandom(1U, 2U, 3U) != r::radiationCounterRandom(1U, 2U, 4U));
}

}  // namespace

// Pass 04 v03 (A05-02): coupled photochemistry stage. Every test exercises
// the stage kernel used by RadiationRuntime (not Gamma n0 dt algebra).
namespace {

struct PhotoFixture {
  r::RadiationSpectralDefinition def;
  r::RadiationCouplingConstants k;
  PhotoFixture() {
    r::SpectralShape bb;
    bb.kind = r::SpectralShapeKind::kBlackbody;
    bb.blackbody_temperature_k = 1.0e5;
    def = r::buildRadiationSpectralDefinition("ionizing3", 100.0, bb);
    k.c_code = 1.0;
    k.c_hat_code = 1.0;
    k.length_cm_per_code = 1.0;
    k.energy_density_cgs_per_code = 1.0;
    k.relative_tolerance = 1.0e-13;
    k.max_iterations = 64U;
  }
  [[nodiscard]] double eps(std::size_t g) const { return def.groups[g].mean_photon_energy_ev * r::k_ev_erg; }
};

r::PhotochemistryResult runStage(const PhotoFixture& f, r::PhotochemistryCell& cell, std::vector<double>& n_photons,
                                 std::vector<std::array<double, 3>>& g, double alpha,
                                 const r::RadiationCouplingConstants& k) {
  std::vector<double> e(n_photons.size());
  for (std::size_t i = 0; i < e.size(); ++i) e[i] = n_photons[i] * f.eps(i);
  std::vector<double> scratch(2U * e.size());
  const r::PhotochemistryResult res = r::solvePhotochemistryImplicit(cell, f.def, e, g, alpha, k, scratch);
  for (std::size_t i = 0; i < e.size(); ++i) n_photons[i] = e[i] / f.eps(i);
  return res;
}

// B = n_open counterexample of Audit 05: one HI band, photons = absorbers.
// The frozen-rate conversion ionizes only (1 - e^-1) n0 = 0.632 n0 even with
// exact integration; the coupled stage absorbs min(N, n) asymptotically
// (x = (sqrt(1 + 4 kappa n) - 1)/(2 kappa) remain) with photons == events.
void testCoupledPhotochemistryCounterexample() {
  PhotoFixture f;
  const double n0 = 1.0;
  const double sigma = f.def.groups[0].sigma_number_cm2[0];
  CHUI_REQUIRE(sigma > 0.0 && f.def.groups[0].sigma_number_cm2[1] == 0.0);
  const double alpha = 1.0e8 / (sigma * n0);  // kappa n0 = 1e8
  r::PhotochemistryCell cell;
  cell.absorber_cm3 = {n0, 0.0, 0.0};
  cell.density_code = 1.0;
  std::vector<double> n_ph{n0, 0.0, 0.0};
  std::vector<std::array<double, 3>> g(3, {0.0, 0.0, 0.0});
  const r::PhotochemistryResult res = runStage(f, cell, n_ph, g, alpha, f.k);
  CHUI_REQUIRE(res.converged);
  const double kappa = alpha * sigma;
  const double x_exact = (std::sqrt(1.0 + 4.0 * kappa * n0) - 1.0) / (2.0 * kappa);
  CHUI_REQUIRE(std::abs(cell.absorber_cm3[0] - x_exact) <= 1.0e-8 * x_exact);
  CHUI_REQUIRE(res.events_cm3[0] > 0.999 * n0 && res.events_cm3[0] > (1.0 - std::exp(-1.0)) * n0);
  CHUI_REQUIRE(std::abs(res.events_cm3[0] - res.photons_absorbed_cm3) <= 1.0e-14 * n0);
  CHUI_REQUIRE(std::abs((n0 - n_ph[0]) - res.photons_absorbed_cm3) <= 1.0e-12 * n0);
}

// Saturation: ten photons per atom. Never more ionizations than atoms; the
// unused photons stay in the radiation field.
void testCoupledPhotochemistrySaturation() {
  PhotoFixture f;
  const double sigma = f.def.groups[0].sigma_number_cm2[0];
  r::PhotochemistryCell cell;
  cell.absorber_cm3 = {1.0, 0.0, 0.0};
  cell.density_code = 1.0;
  std::vector<double> n_ph{10.0, 0.0, 0.0};
  std::vector<std::array<double, 3>> g(3, {0.0, 0.0, 0.0});
  const r::PhotochemistryResult res = runStage(f, cell, n_ph, g, 1.0e6 / sigma, f.k);
  CHUI_REQUIRE(res.converged);
  CHUI_REQUIRE(res.events_cm3[0] <= 1.0 && cell.absorber_cm3[0] >= 0.0);
  CHUI_REQUIRE(close(n_ph[0], 10.0 - res.events_cm3[0], 1.0e-12));
  CHUI_REQUIRE(n_ph[0] >= 9.0);
}

// H/He multigroup competition, reduced light speed, flux and energy ledger:
// c/c_hat x photons == events per stage, atoms and charge conserved, the radiation
// energy removed == photoheating + ionization + representation exactly, the
// impulse equals dG / c_hat^2 and its kinetic energy is part of the heating.
void testCoupledPhotochemistryMultigroupLedger() {
  PhotoFixture f;
  r::RadiationCouplingConstants k = f.k;
  k.c_hat_code = 0.1;
  r::PhotochemistryCell cell;
  cell.absorber_cm3 = {1.0e-2, 2.0e-3, 5.0e-4};
  cell.density_code = 2.0;
  cell.momentum_code = {0.01, -0.02, 0.0};
  std::vector<double> n_ph{3.0e-3, 1.0e-3, 4.0e-4};
  std::vector<std::array<double, 3>> g(3, {1.0e-14, 0.0, -2.0e-15});
  const std::vector<double> n_before = n_ph;
  const std::vector<std::array<double, 3>> g_before = g;
  const auto x0 = cell.absorber_cm3;
  const auto p0 = cell.momentum_code;
  const r::PhotochemistryResult res = runStage(f, cell, n_ph, g, 1.0e17, k);
  CHUI_REQUIRE(res.converged);
  double removed = 0.0;
  double removed_erg = 0.0;
  for (std::size_t i = 0; i < 3U; ++i) {
    removed += n_before[i] - n_ph[i];
    removed_erg += (n_before[i] - n_ph[i]) * f.eps(i);
  }
  // Reduced light speed: matter absorbs c/c_hat photons per photon the
  // moments lose (RT specification, E_gas + (c/c_hat) E_rad).
  removed *= k.c_code / k.c_hat_code;
  removed_erg *= k.c_code / k.c_hat_code;
  const double events = res.events_cm3[0] + res.events_cm3[1] + res.events_cm3[2];
  CHUI_REQUIRE(events > 0.0 && std::abs(removed - events) <= 1.0e-12 * events);
  // The differences below cancel most digits of the stored totals; each bound
  // adds the round-off (4 ulp) of the minuend to the relative tolerance.
  constexpr double k_ulp4 = 4.0 * std::numeric_limits<double>::epsilon();
  for (std::size_t s = 0; s < 2U; ++s) {
    CHUI_REQUIRE(std::abs((x0[s] - cell.absorber_cm3[s]) - res.events_cm3[s]) <=
                 1.0e-12 * res.events_cm3[s] + k_ulp4 * x0[s]);
  }
  CHUI_REQUIRE(std::abs((cell.absorber_cm3[2] - x0[2]) - (res.events_cm3[1] - res.events_cm3[2])) <= 1.0e-12 * x0[2]);
  for (double v : cell.absorber_cm3) CHUI_REQUIRE(v >= 0.0);
  const double closure = res.photoheating_erg_cm3 + res.ionization_energy_erg_cm3 + res.representation_energy_erg_cm3;
  CHUI_REQUIRE(std::abs(removed_erg - closure) <= 1.0e-12 * removed_erg);
  for (int i = 0; i < 3; ++i) {
    double dg = 0.0;
    for (std::size_t gr = 0; gr < 3U; ++gr) dg += g_before[gr][i] - g[gr][i];
    const double expect = dg / (k.c_hat_code * k.c_hat_code);
    CHUI_REQUIRE(std::abs((cell.momentum_code[i] - p0[i]) - expect) <= 1.0e-12 * std::abs(expect) + k_ulp4 * std::abs(p0[i]) + 1.0e-30);
  }
  CHUI_REQUIRE(res.pressure_work_erg_cm3 <= res.photoheating_erg_cm3 || res.photoheating_erg_cm3 == 0.0);
}

// Convergence to the continuous coupled solution (pure absorber, N0 = n0):
// n(t) = n0 / (1 + kappa n0 t). Backward-Euler stages converge at first
// order; the error ratio for doubled substeps tends to 2.
void testCoupledPhotochemistryConvergence() {
  PhotoFixture f;
  const double sigma = f.def.groups[0].sigma_number_cm2[0];
  const double n0 = 1.0;
  const double total = 4.0 / (sigma * n0);  // kappa n0 t = 4
  auto run = [&](int m) {
    r::PhotochemistryCell cell;
    cell.absorber_cm3 = {n0, 0.0, 0.0};
    cell.density_code = 1.0;
    std::vector<double> n_ph{n0, 0.0, 0.0};
    std::vector<std::array<double, 3>> g(3, {0.0, 0.0, 0.0});
    double events = 0.0;
    for (int i = 0; i < m; ++i) {
      const auto res = runStage(f, cell, n_ph, g, total / m, f.k);
      CHUI_REQUIRE(res.converged);
      events += res.events_cm3[0];
    }
    CHUI_REQUIRE(std::abs((n0 - n_ph[0]) - events) <= 1.0e-12);
    return std::abs(cell.absorber_cm3[0] - n0 / (1.0 + 4.0));
  };
  const double e1 = run(64);
  const double e2 = run(128);
  CHUI_REQUIRE(e2 < e1 && e1 / e2 > 1.8 && e1 / e2 < 2.2);
}

// Optically thick cell with streaming radiation: absorption scales energy and
// flux by the same small factor, so the output stays on the light cone. Forming
// the flux by subtraction leaves a round-off error of the input flux instead.
void testThickCellKeepsFluxInsideLightCone() {
  PhotoFixture f;
  r::RadiationCouplingConstants k = f.k;
  const std::array<double, 3> dir{0.48, -0.6, 0.64};
  const double sigma = f.def.groups[0].sigma_number_cm2[0];
  for (double fraction : {1.0, 0.01}) {
    k.c_hat_code = fraction;
    for (int step = 0; step <= 8; ++step) {
      r::PhotochemistryCell cell;
      cell.absorber_cm3 = {1.0, 0.0, 0.0};
      cell.density_code = 1.0;
      std::vector<double> n_ph{1.0e-6, 0.0, 0.0};
      std::vector<std::array<double, 3>> g(3, {0.0, 0.0, 0.0});
      for (int i = 0; i < 3; ++i) g[0][i] = k.c_hat_code * n_ph[0] * f.eps(0) * dir[i];
      // Optical depth of the stage from 1e4 to 1e12.
      const double alpha = std::pow(10.0, 4.0 + step) / sigma;
      const r::PhotochemistryResult res = runStage(f, cell, n_ph, g, alpha, k);
      CHUI_REQUIRE(res.converged);
      const double energy = n_ph[0] * f.eps(0);
      CHUI_REQUIRE(energy > 0.0);
      CHUI_REQUIRE(std::hypot(g[0][0], g[0][1], g[0][2]) <= k.c_hat_code * energy * (1.0 + 1.0e-12));
    }
  }
}

// Order C11: a faint cell beside a bright one whose beam leaves it. The
// first-order step used to subtract the two and keep the bright cell's
// round-off, far outside the light cone at any step size.
void testFaintCellBesideLeavingBeam() {
  constexpr std::uint32_t n = 4U;
  const double c_hat = 306.60139378555056;
  auto s = makeRadiationState(n, 1.0);
  r::SpectralShape flat;
  const auto spectrum = r::buildRadiationSpectralDefinition("grey", 0.0, flat);
  r::allocateRadiationState(s, spectrum, 1.0, 1.0, 0U);
  r::RadiationTransportSettings transport;
  transport.boundary = c::RtBoundaryConfig::kPeriodic;
  transport.domain_extent_comoving = {1.0, 1.0, 1.0};
  transport.c_hat_code = c_hat;
  const r::RadiationTopology topology(s.radiation, transport);
  const r::RadiationLevelSolver solver(s.radiation, topology, transport);
  const double h = solver.stableTimeStep(0.3, 1.0);
  for (int axis = 0; axis < 3; ++axis) {
    for (int side : {-1, 1}) {
      // The bright cell is the faint cell's neighbour at `side` along `axis`.
      for (int step = 0; step < 40; ++step) {
        r::RadiationWorkState state;
        state.resize(n * n * n);
        std::fill(state.e.begin(), state.e.end(), 1.0e-83);
        const std::uint32_t stride = axis == 0 ? 1U : (axis == 1 ? n : n * n);
        const std::uint32_t faint = 1U + n * (1U + n);
        const std::uint32_t bright = side > 0 ? faint + stride : faint - stride;
        const double energy = 6.40293682663592824e-59 * (1.0 + 0.0137 * step);
        state.e[bright] = energy;
        std::array<double*, 3> g{&state.gx[bright], &state.gy[bright], &state.gz[bright]};
        for (int d = 0; d < 3; ++d) *g[static_cast<std::size_t>(d)] = 1.0e-6 * (d + 1) * c_hat * energy;
        *g[static_cast<std::size_t>(axis)] = side * c_hat * energy * (1.0 - 1.0e-11);
        r::RadiationWorkState rate;
        r::RadiationStageDiagnostics diag;
        CHUI_REQUIRE(solver.transportRate(state, 1.0, true, rate, diag));
        for (std::size_t i = 0; i < state.size(); ++i) {
          state.e[i] += h * rate.e[i];
          state.gx[i] += h * rate.gx[i];
          state.gy[i] += h * rate.gy[i];
          state.gz[i] += h * rate.gz[i];
        }
        std::uint64_t bad = 0U;
        CHUI_REQUIRE(solver.admissible(state, bad));
      }
    }
  }
}

}  // namespace

int main() {
  testFaintCellBesideLeavingBeam();
  testThickCellKeepsFluxInsideLightCone();
  testCoupledPhotochemistryCounterexample();
  testCoupledPhotochemistrySaturation();
  testCoupledPhotochemistryMultigroupLedger();
  testCoupledPhotochemistryConvergence();
  testClosureLimits();
  testSpectralIdentities();
  testRedshiftTransferConservesInteriorEnergy();
  testVacuumAndPulseConservation();
  testGreyImplicitRelaxationConservesEnergy();
  testAmrTransferConservative();
  testVetAndMonteCarloReproducibility();
  return 0;
}
