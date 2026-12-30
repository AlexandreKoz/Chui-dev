// CHUI-EXT-PHYS-REF-v1 gate VCR (CR01-CR08): advection conservation and gas
// ledger, field-aligned diffusion (row conservation, variance growth 2 kappa t),
// Sharma-Hammett monotonicity at oblique field, RKL2 vs explicit, streaming
// heating balance, two-moment diffusive limit vs one-moment and exact energy
// exchange, power-law reconstruction, adiabatic momentum-space work
// (momentum-space part dE/dt = -(1/3) E div u, number conserved),
// synchrotron cooling vs the analytic solution, injection normalization,
// loss-provider refusal. Expected values are analytic. NOT RUN in pass 01.
#include "../support/test_require.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "cosmosim/cosmic_rays/cosmic_ray_sources.hpp"
#include "cosmosim/cosmic_rays/cosmic_ray_spectral_two_moment.hpp"
#include "cosmosim/cosmic_rays/cosmic_ray_spectrum.hpp"
#include "cosmosim/cosmic_rays/cosmic_ray_transport.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"

namespace cr = cosmosim::cosmic_rays;

namespace {

bool closeRel(double a, double b, double rel) { return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b)); }

struct Medium {
  std::vector<double> ux, uy, uz, bx, by, bz, vs;
  explicit Medium(std::size_t n) : ux(n, 0.0), uy(n, 0.0), uz(n, 0.0), bx(n, 1.0), by(n, 0.0), bz(n, 0.0), vs() {}
  cr::CrMediumView view() const { return {ux, uy, uz, bx, by, bz, vs}; }
};

double sum(const std::vector<double>& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s;
}

// EXT-CR01-T01: periodic advection conserves energy; ledger residual vanishes for uniform u.
void testAdvection() {
  cr::CrGrid grid;
  grid.n = {64, 1, 1};
  grid.dx = {1.0 / 64.0, 1.0, 1.0};
  Medium m(grid.cells());
  std::fill(m.ux.begin(), m.ux.end(), 1.0);
  std::vector<double> e(grid.cells(), 1.0);
  for (std::size_t i = 16; i < 32; ++i) e[i] = 2.0;
  const double total0 = sum(e);
  cr::CrGasExchange gas;
  cr::CrStepLedger ledger;
  const double dt = cr::advectionTimestep(grid, m.view(), 0.5);
  for (int s = 0; s < 20; ++s) cr::advectGrey(grid, e, m.view(), 4.0 / 3.0, dt, gas, ledger);
  CHUI_REQUIRE(closeRel(sum(e), total0, 1.0e-14));
  CHUI_REQUIRE(std::abs(ledger.residual()) < 1.0e-12 * total0 * grid.cellVolume());
  CHUI_REQUIRE(*std::min_element(e.begin(), e.end()) >= 1.0 - 1.0e-14);  // donor cell: no undershoot
}

// EXT-CR02-T01: field along x, kappa_perp = 0: each row conserves its energy,
// and the x variance of a Gaussian grows by 2 kappa t.
void testFieldAlignedDiffusion() {
  cr::CrGrid grid;
  grid.n = {128, 8, 1};
  grid.dx = {1.0 / 128.0, 1.0 / 8.0, 1.0};
  Medium m(grid.cells());
  cr::CrDiffusionModel model;
  model.kappa_parallel = 1.0e-3;
  std::vector<double> e(grid.cells());
  const double sigma0 = 0.05;
  for (std::size_t j = 0; j < 8; ++j) {
    for (std::size_t i = 0; i < 128; ++i) {
      const double x = (i + 0.5) / 128.0 - 0.5;
      e[grid.index(i, j, 0)] = (1.0 + j) * std::exp(-x * x / (2.0 * sigma0 * sigma0));
    }
  }
  std::vector<double> row0(8, 0.0);
  for (std::size_t j = 0; j < 8; ++j) {
    for (std::size_t i = 0; i < 128; ++i) row0[j] += e[grid.index(i, j, 0)];
  }
  const double dt = cr::diffusionExplicitTimestep(grid, model, 0.4);
  const double t_end = 0.5;
  const int steps = static_cast<int>(std::ceil(t_end / dt));
  cr::CrStepLedger ledger;
  for (int s = 0; s < steps; ++s) cr::diffuseExplicit(grid, e, m.view(), model, t_end / steps, ledger);
  for (std::size_t j = 0; j < 8; ++j) {
    double row = 0.0;
    double var = 0.0;
    for (std::size_t i = 0; i < 128; ++i) {
      const double x = (i + 0.5) / 128.0 - 0.5;
      row += e[grid.index(i, j, 0)];
      var += x * x * e[grid.index(i, j, 0)];
    }
    CHUI_REQUIRE(closeRel(row, row0[j], 1.0e-12));
    CHUI_REQUIRE(std::abs(var / row - (sigma0 * sigma0 + 2.0 * model.kappa_parallel * t_end)) < 2.0e-5);
  }
}

// EXT-CR02-T02: oblique field, limited transverse gradients: no new extrema.
void testMonotonicity() {
  cr::CrGrid grid;
  grid.n = {48, 48, 1};
  grid.dx = {1.0 / 48.0, 1.0 / 48.0, 1.0};
  Medium m(grid.cells());
  for (std::size_t c = 0; c < grid.cells(); ++c) {
    m.bx[c] = std::cos(0.5);
    m.by[c] = std::sin(0.5);
  }
  cr::CrDiffusionModel model;
  model.kappa_parallel = 1.0;
  std::vector<double> e(grid.cells(), 1.0);
  for (std::size_t j = 20; j < 28; ++j) {
    for (std::size_t i = 20; i < 28; ++i) e[grid.index(i, j, 0)] = 10.0;
  }
  const double dt = cr::diffusionExplicitTimestep(grid, model, 0.4);
  cr::CrStepLedger ledger;
  const double total0 = sum(e);
  for (int s = 0; s < 100; ++s) cr::diffuseExplicit(grid, e, m.view(), model, dt, ledger);
  CHUI_REQUIRE(*std::min_element(e.begin(), e.end()) >= 1.0 - 1.0e-12);
  CHUI_REQUIRE(*std::max_element(e.begin(), e.end()) <= 10.0 + 1.0e-12);
  CHUI_REQUIRE(closeRel(sum(e), total0, 1.0e-12));
  // EXT-CR02-T03: one RKL2 super-step of 20 explicit steps vs 20 explicit steps.
  std::vector<double> a = e;
  std::vector<double> b = e;
  for (int s = 0; s < 20; ++s) cr::diffuseExplicit(grid, a, m.view(), model, dt, ledger);
  const cr::CrRkl2Report report = cr::diffuseRkl2(grid, b, m.view(), model, 20.0 * dt, 0.4, ledger);
  CHUI_REQUIRE(report.stages >= 2);
  double diff = 0.0;
  double norm = 0.0;
  for (std::size_t c = 0; c < a.size(); ++c) {
    diff += (a[c] - b[c]) * (a[c] - b[c]);
    norm += a[c] * a[c];
  }
  CHUI_REQUIRE(std::sqrt(diff / norm) < 1.0e-3);
  CHUI_REQUIRE(closeRel(sum(b), sum(a), 1.0e-12));
}

// A hot cell on an empty background with an oblique field drives one large RKL2
// super-step negative. The step is then retried in halves; nothing is clipped,
// energy is conserved, and the accept decision is the one all ranks agree on.
void testRkl2Positivity() {
  cr::CrGrid grid;
  grid.n = {32, 32, 1};
  grid.dx = {1.0 / 32.0, 1.0 / 32.0, 1.0};
  Medium m(grid.cells());
  for (std::size_t c = 0; c < grid.cells(); ++c) {
    m.bx[c] = std::cos(0.5236);
    m.by[c] = std::sin(0.5236);
  }
  cr::CrDiffusionModel model;
  model.kappa_parallel = 1.0;
  const double dt_explicit = cr::diffusionExplicitTimestep(grid, model, 0.4);
  for (const double background : {0.0, 1.0e-6}) {
    for (const double ratio : {10.0, 20.0, 100.0, 1000.0}) {
      std::vector<double> e(grid.cells(), background);
      e[grid.index(16, 16, 0)] = 1.0;
      const double total0 = sum(e);
      cr::CrStepLedger ledger;
      const cr::CrRkl2Report report =
          cr::diffuseRkl2(grid, e, m.view(), model, ratio * dt_explicit, 0.4, ledger);
      std::printf("rkl2 background=%g ratio=%g: super_steps=%d retries=%d stages=%d min=%.3e\n", background, ratio,
                  report.super_steps, report.retries, report.stages, *std::min_element(e.begin(), e.end()));
      CHUI_REQUIRE(*std::min_element(e.begin(), e.end()) >= 0.0);
      CHUI_REQUIRE(closeRel(sum(e), total0, 1.0e-12));
      CHUI_REQUIRE(std::abs(ledger.cr_energy_change) <= 1.0e-12 * total0 * grid.cellVolume());
    }
  }
  // Another rank refusing the first attempt makes this one retry as well.
  std::vector<double> smooth(grid.cells(), 1.0);
  smooth[grid.index(16, 16, 0)] = 1.1;
  int asked = 0;
  cr::CrStepLedger ledger;
  const cr::CrRkl2Report report = cr::diffuseRkl2(grid, smooth, m.view(), model, 20.0 * dt_explicit, 0.4, ledger,
                                                  [&asked](bool local) { return ++asked != 2 && local; });
  CHUI_REQUIRE(report.retries == 1 && report.super_steps == 2 && asked == 4);
}

// D3 review of PR 278: ranks with different cell sizes must make the same
// attempts, and an input refused on one rank must be refused on all.
void testRkl2CommonDecisions() {
  cr::CrGrid grid;
  grid.n = {16, 16, 1};
  grid.dx = {1.0, 1.0, 1.0};
  cr::CrDiffusionModel model;
  model.kappa_parallel = 1.0;
  Medium m(grid.cells());
  std::vector<double> e(grid.cells(), 1.0);
  const double own = cr::diffusionExplicitTimestep(grid, model, 0.4);
  cr::CrStepLedger ledger;
  // Another rank has cells half as wide: a quarter of the explicit step.
  CHUI_REQUIRE(cr::diffuseRkl2(grid, e, m.view(), model, own, 0.4, ledger).stages == 1);
  CHUI_REQUIRE(cr::diffuseRkl2(grid, e, m.view(), model, own, 0.4, ledger, {}, own / 4.0).stages > 1);
  e[0] = -1.0;
  int asked = 0;
  bool threw = false;
  try {
    cr::diffuseRkl2(grid, e, m.view(), model, own, 0.4, ledger, [&](bool local) { ++asked; return local; });
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHUI_REQUIRE(threw && asked == 1);
}

// D3 decision 1: deck values are proper cgs; code values are comoving.
void testComovingValues() {
  const cosmosim::core::UnitSystem units = cosmosim::core::makeUnitSystem("mpc", "msun", "km_s");
  cosmosim::core::CosmicRayConfig config;
  config.kappa_parallel_cm2_s = 3.0e28;
  config.kappa_perpendicular_cm2_s = 3.0e26;
  config.weak_field_threshold_gauss = 1.0e-9;
  config.streaming = true;
  config.streaming_length_cm = 3.0e21;
  const cosmosim::mhd::MhdPhysicalPropertyModel property{.units = &units, .mean_molecular_weight = 0.6};
  for (const double a : {1.0, 0.25}) {
    const cr::CrComovingValues v = cr::crComovingValues(units, config, a);
    // Back to proper cgs: kappa_c * a^2 * L^2 / T.
    const double length_cm = units.length_si_per_code * 100.0;
    const double to_cgs = a * a * length_cm * length_cm / units.timeSiPerCode();
    CHUI_REQUIRE(closeRel(v.diffusion.kappa_parallel * to_cgs, 3.0e28, 1e-12));
    CHUI_REQUIRE(closeRel(v.diffusion.kappa_perpendicular * to_cgs, 3.0e26, 1e-12));
    CHUI_REQUIRE(v.diffusion.kappa_isotropic_weak == v.diffusion.kappa_parallel);
    CHUI_REQUIRE(closeRel(v.streaming_length * a * length_cm, 3.0e21, 1e-12));
    // The MHD module reads a comoving field at the threshold as the deck's gauss.
    CHUI_REQUIRE(closeRel(property.evaluate(1.0, 1.0, v.diffusion.weak_field_threshold, a).b_phys_gauss, 1.0e-9, 1e-12));
  }
  config.streaming = false;
  CHUI_REQUIRE(cr::crComovingValues(units, config, 1.0).streaming_length == 0.0);
}

// EXT-CR02-T04: streaming heats the gas by exactly what the CR lose (periodic).
void testStreaming() {
  cr::CrGrid grid;
  grid.n = {64, 1, 1};
  grid.dx = {1.0 / 64.0, 1.0, 1.0};
  Medium m(grid.cells());
  m.vs.assign(grid.cells(), 0.1);
  std::vector<double> e(grid.cells());
  for (std::size_t i = 0; i < 64; ++i) e[i] = 2.0 + std::sin(2.0 * 3.141592653589793 * (i + 0.5) / 64.0);
  cr::CrGasExchange gas;
  cr::CrStepLedger ledger;
  const double dt = cr::streamingTimestep(grid, m.view(), 0.02, 0.4);
  for (int s = 0; s < 50; ++s) cr::streamGrey(grid, e, m.view(), 4.0 / 3.0, 0.02, dt, gas, ledger);
  CHUI_REQUIRE(ledger.streaming_heating > 0.0);
  CHUI_REQUIRE(std::abs(ledger.cr_energy_change + ledger.streaming_heating) < 1.0e-12 * ledger.streaming_heating);
  for (const double h : gas.energy) CHUI_REQUIRE(h >= 0.0);
}

// EXT-CR03-T01: two-moment in the stiff (diffusive) limit reproduces one-moment
// diffusion; energy exchange with the gas is exact.
void testTwoMoment() {
  cr::CrGrid grid;
  grid.n = {128, 1, 1};
  grid.dx = {1.0 / 128.0, 1.0, 1.0};
  Medium m(grid.cells());
  cr::CrTwoMomentSettings settings;
  settings.reduced_speed = 50.0;  // c_r dx / kappa = 39 >> 1: stiff regime
  settings.diffusion.kappa_parallel = 1.0e-2;
  cr::CrTwoMomentState state;
  state.e.resize(grid.cells());
  state.f.assign(grid.cells(), {0.0, 0.0, 0.0});
  std::vector<double> reference(grid.cells());
  for (std::size_t i = 0; i < 128; ++i) {
    const double x = (i + 0.5) / 128.0 - 0.5;
    state.e[i] = 1.0 + std::exp(-x * x / (2.0 * 0.05 * 0.05));
    reference[i] = state.e[i];
  }
  cr::CrTwoMomentReport report;
  const double t_end = 0.05;
  CHUI_REQUIRE(cr::advanceTwoMoment(grid, state, m.view(), settings, t_end, report));
  cr::CrStepLedger ledger;
  cr::CrDiffusionModel model = settings.diffusion;
  const double dt = cr::diffusionExplicitTimestep(grid, model, 0.4);
  const int steps = static_cast<int>(std::ceil(t_end / dt));
  for (int s = 0; s < steps; ++s) cr::diffuseExplicit(grid, reference, m.view(), model, t_end / steps, ledger);
  double diff = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < 128; ++i) {
    diff += (state.e[i] - reference[i]) * (state.e[i] - reference[i]);
    norm += (reference[i] - 1.0) * (reference[i] - 1.0);
  }
  CHUI_REQUIRE(std::sqrt(diff / norm) < 0.03);  // relaxation-time lag O(tau / t)
  CHUI_REQUIRE(std::abs(report.cr_energy_change + report.gas_energy_gain) < 1.0e-12);
}

// EXT-CR04-T01: power-law reconstruction recovers the slope exactly.
void testReconstruction() {
  const double rest = cr::crSpeciesRestEnergyJ(cr::CrSpecies::kProton);
  for (const double q : {-2.0, 0.0, 2.2, 4.5, 8.0}) {
    const double n = cr::powerLawNumber(1.0, 3.0, q, 2.5);
    const double e = cr::powerLawEnergy(1.0, 3.0, q, 2.5, rest);
    const auto bin = cr::reconstructPowerLaw(1.0, 3.0, n, e, rest, -10.0, 15.0);
    CHUI_REQUIRE(std::abs(bin.q - q) < 1.0e-9 && closeRel(bin.f0, 2.5, 1.0e-9) && !bin.clamped);
  }
  // q = 3 limit of the number integral: 4 pi f0 lo^3 ln(hi/lo).
  CHUI_REQUIRE(closeRel(cr::powerLawNumber(1.0, 2.0, 3.0, 1.0), 4.0 * 3.141592653589793 * std::log(2.0), 1.0e-12));
}

// EXT-CR04-T02: adiabatic compression of an ultrarelativistic spectrum well inside
// the grid. The MOMENTUM-SPACE part alone (per fixed volume) conserves number
// and gives dE/dt = A E with A = -div u / 3; the spatial number compression
// (3 A n) is separate, so the total is -(4/3) E div u as for a gamma = 4/3 gas.
void testAdiabaticMomentumSpace() {
  cr::CrSpectralSettings settings;
  settings.species = cr::CrSpecies::kElectron;
  cr::CrSpectralState state(cr::CrMomentumGrid::logarithmic(1.0e1, 1.0e7, 24), settings, 1, nullptr);
  cr::CrInjectionLedger injection;
  cr::injectCosmicRays(state, 0, 1.0, {2.2, 1.0e3, 1.0e5}, injection);
  CHUI_REQUIRE(closeRel(state.totalEnergy(0), 1.0, 1.0e-12));
  const double n0 = state.totalNumber(0);
  const double e0 = state.totalEnergy(0);
  cr::CrMomentumRate rate;
  rate.adiabatic_coefficient = 1.0e-3;  // compression: -div u / 3 > 0
  const double dt = cr::momentumTimestep(state.grid(), rate, 0.005);  // forward-Euler error << tolerance
  const int steps = static_cast<int>(std::ceil(0.9 / (rate.adiabatic_coefficient * dt)));
  cr::CrSpectralLedger ledger;
  for (int s = 0; s < steps; ++s) CHUI_REQUIRE(cr::advanceMomentumSpace(state, 0, rate, dt, ledger));
  CHUI_REQUIRE(closeRel(state.totalNumber(0), n0, 1.0e-12));  // no edge losses: spectrum interior
  const double t = steps * dt;
  // T ~ p m c^2 for p~ >= 1e3 (relative 1e-3 rest-mass correction).
  CHUI_REQUIRE(closeRel(state.totalEnergy(0), e0 * std::exp(rate.adiabatic_coefficient * t), 2.0e-3));
  CHUI_REQUIRE(closeRel(state.totalEnergy(0) - e0, ledger.work, 1.0e-10));
}

// EXT-CR06-T01: synchrotron cooling of a narrow spectrum vs p(t) = p0 / (1 + C p0 t).
void testSynchrotronCooling() {
  const double coefficient = cr::electronRadiativeLossCoefficient(1.0e-9, 0.0);  // 10 microgauss
  CHUI_REQUIRE(coefficient > 0.0);
  cr::CrSpectralSettings settings;
  settings.species = cr::CrSpecies::kElectron;
  cr::CrSpectralState state(cr::CrMomentumGrid::logarithmic(1.0e2, 1.0e6, 80), settings, 1, nullptr);
  cr::CrInjectionLedger injection;
  cr::injectCosmicRays(state, 0, 1.0, {2.0, 4.0e4, 5.0e4}, injection);
  cr::CrMomentumRate rate;
  rate.radiative_coefficient = coefficient;
  const double p0 = 4.5e4;
  const double t_cool = 1.0 / (coefficient * p0);
  const double dt = cr::momentumTimestep(state.grid(), rate, 0.2);
  const int steps = static_cast<int>(std::ceil(t_cool / dt));
  cr::CrSpectralLedger ledger;
  for (int s = 0; s < steps; ++s) CHUI_REQUIRE(cr::advanceMomentumSpace(state, 0, rate, t_cool / steps, ledger));
  // Mean momentum weighted by number ~ p0 / 2 after one cooling time (first-order scheme: 10% band).
  double num = 0.0;
  double pn = 0.0;
  for (std::size_t b = 0; b < state.grid().bins(); ++b) {
    const double pc = std::sqrt(state.grid().edges[b] * state.grid().edges[b + 1]);
    num += state.number(b)[0];
    pn += pc * state.number(b)[0];
  }
  CHUI_REQUIRE(std::abs(pn / num - p0 / 2.0) < 0.1 * p0 / 2.0);
  CHUI_REQUIRE(ledger.work < 0.0);
}

// EXT-CR05-T01: grey proton losses refuse without a table; with a table the
// split between gas heating and escape closes exactly.
void testLosses() {
  std::vector<double> e(4, 1.0);
  std::vector<double> n_e(4, 1.0);
  std::vector<double> heat(4, 0.0);
  cr::CrGreyLossLedger ledger;
  bool threw = false;
  try {
    cr::applyGreyProtonLosses(e, n_e, n_e, 1.0, cr::CrLossProvider{}, heat, 1.0, ledger);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw && e[0] == 1.0);
  const auto table = cr::parseCrLossTable(
      "# schema: chui_cr_loss_rates_v1\n# reference: synthetic test values (not physical)\n"
      "proton_coulomb_cm3_s 2.0e-3\nproton_hadronic_cm3_s 1.0e-3\nhadronic_thermalized_fraction 0.25\n",
      "synthetic");
  cr::applyGreyProtonLosses(e, n_e, n_e, 100.0, cr::CrLossProvider(table), heat, 1.0, ledger);
  CHUI_REQUIRE(closeRel(e[0], std::exp(-3.0e-3 * 100.0), 1.0e-14));
  CHUI_REQUIRE(closeRel(ledger.cr_energy_lost, ledger.gas_heating + ledger.escaping, 1.0e-14));
  CHUI_REQUIRE(closeRel(ledger.escaping / ledger.cr_energy_lost, 0.75 / 3.0, 1.0e-12));
  CHUI_REQUIRE(!cr::CrLossProvider(table).secondaryElectronSource().known());

  // Neutral gas: no free electrons, so no Coulomb loss, but every nucleon still takes hadronic losses.
  std::vector<double> neutral_e(4, 1.0);
  std::vector<double> neutral_heat(4, 0.0);
  const std::vector<double> no_electrons(4, 0.0);
  const std::vector<double> nucleons(4, 2.0);
  cr::CrGreyLossLedger neutral;
  cr::applyGreyProtonLosses(neutral_e, no_electrons, nucleons, 100.0, cr::CrLossProvider(table), neutral_heat, 1.0,
                            neutral);
  CHUI_REQUIRE(closeRel(neutral_e[0], std::exp(-1.0e-3 * 2.0 * 100.0), 1.0e-14));
  CHUI_REQUIRE(closeRel(neutral.gas_heating, 0.25 * neutral.cr_energy_lost, 1.0e-12));
  CHUI_REQUIRE(closeRel(neutral.escaping, 0.75 * neutral.cr_energy_lost, 1.0e-12));
}

// Corrective pass 04 (A01-12): realizability of bin moments; N = 0 with
// E > 0 and means outside the bin are refused; a mean outside the configured
// slope range is reconstructed EXACTLY (energy conserved, counted).
void testBinRealizability() {
  const double rest = cr::crSpeciesRestEnergyJ(cr::CrSpecies::kProton);
  const double lo = 1.0;
  const double hi = 3.0;
  CHUI_REQUIRE(!cr::reconstructPowerLaw(lo, hi, 0.0, 1.0, rest, -10.0, 15.0).realizable);
  const double t_lo = (std::sqrt(2.0) - 1.0) * rest;
  const double t_hi = (std::sqrt(10.0) - 1.0) * rest;
  CHUI_REQUIRE(!cr::crBinRealizable(lo, hi, 1.0, 0.5 * t_lo, rest));
  CHUI_REQUIRE(!cr::crBinRealizable(lo, hi, 1.0, 1.5 * t_hi, rest));
  CHUI_REQUIRE(cr::crBinRealizable(lo, hi, 1.0, 0.5 * (t_lo + t_hi), rest));
  // Steep spectrum outside the configured [q_min, q_max] = [0, 4]: exact.
  const double q = 9.0;
  const double n = cr::powerLawNumber(lo, hi, q, 1.0);
  const double e = cr::powerLawEnergy(lo, hi, q, 1.0, rest);
  const auto bin = cr::reconstructPowerLaw(lo, hi, n, e, rest, 0.0, 4.0);
  CHUI_REQUIRE(bin.realizable && bin.clamped);
  CHUI_REQUIRE(closeRel(cr::powerLawEnergy(lo, hi, bin.q, bin.f0, rest), e, 1.0e-9));
  CHUI_REQUIRE(closeRel(cr::powerLawNumber(lo, hi, bin.q, bin.f0), n, 1.0e-12));
}

// Continuation v02 (A04-01..03): spectral two-moment regression sources.
cr::CrSpectralTwoMomentSettings spectralSettings() {
  cr::CrSpectralTwoMomentSettings settings;
  settings.spectrum.species = cr::CrSpecies::kProton;
  settings.reduced_speed = 50.0;
  settings.diffusion.kappa_reference = 1.0e-2;
  settings.diffusion.p_reference = 1.0;
  settings.diffusion.momentum_index = 0.5;
  return settings;
}

void fillPowerLaw(cr::CrSpectralTwoMomentState& state, std::size_t cells, double slope) {
  const double rest = cr::crSpeciesRestEnergyJ(cr::CrSpecies::kProton);
  const auto& edges = state.grid().edges;
  for (std::size_t b = 0; b < state.bins(); ++b) {
    for (std::size_t c = 0; c < cells; ++c) {
      const double x = (c + 0.5) / static_cast<double>(cells) - 0.5;
      const double amp = 1.0 + std::exp(-x * x / (2.0 * 0.05 * 0.05));
      const double f0 = amp * std::pow(edges[b] / edges[0], -slope);
      state.number(b)[c] = cr::powerLawNumber(edges[b], edges[b + 1U], slope, f0);
      state.energy(b)[c] = cr::powerLawEnergy(edges[b], edges[b + 1U], slope, f0, rest);
    }
  }
}

std::array<double, 2> totals(const cr::CrSpectralTwoMomentState& state, std::size_t bin) {
  double n = 0.0;
  double e = 0.0;
  for (const double v : state.number(bin)) n += v;
  for (const double v : state.energy(bin)) e += v;
  return {n, e};
}

// A04-01: in a COMPRESSIVE/EXPANDING moving medium with streaming and
// diffusion, the spatial operator conserves every bin's number AND energy on
// periodic and reflecting grids (no gas-work sink in the spatial number or
// energy equation); the gas exchange goes to the accumulator only.
void testSpectralSpatialConservation() {
  for (const cr::CrBoundary boundary : {cr::CrBoundary::kPeriodic, cr::CrBoundary::kReflecting}) {
    cr::CrGrid grid;
    grid.n = {64, 1, 1};
    grid.dx = {1.0 / 64.0, 1.0, 1.0};
    grid.boundary = boundary;
    Medium m(grid.cells());
    m.vs.assign(grid.cells(), 0.3);
    for (std::size_t c = 0; c < grid.cells(); ++c) {
      m.ux[c] = 0.5 * std::sin(2.0 * 3.14159265358979323846 * (c + 0.5) / 64.0);  // converging + diverging
    }
    const auto grid_p = cr::CrMomentumGrid::logarithmic(0.5, 50.0, 4);
    cr::CrSpectralTwoMomentState state(grid_p, spectralSettings(), grid.cells(), nullptr);
    fillPowerLaw(state, grid.cells(), 4.5);
    std::vector<std::array<double, 2>> before;
    for (std::size_t b = 0; b < state.bins(); ++b) before.push_back(totals(state, b));
    cr::CrSpectralWorkspace ws(grid.cells(), state.bins(), nullptr);
    cr::CrGasExchange gas;
    gas.resize(grid.cells());
    cr::CrSpectralTwoMomentReport report;
    CHUI_REQUIRE(cr::advanceSpectralTwoMomentSpatial(grid, state, m.view(), 2.0e-3, ws, report, &gas));
    CHUI_REQUIRE(state.realizable(grid));
    for (std::size_t b = 0; b < state.bins(); ++b) {
      const auto after = totals(state, b);
      CHUI_REQUIRE(closeRel(after[0], before[b][0], 1.0e-12) && closeRel(after[1], before[b][1], 1.0e-12));
    }
    // Gas-null path: identical CR state (the exchange is bookkeeping only).
    cr::CrSpectralTwoMomentState again(grid_p, spectralSettings(), grid.cells(), nullptr);
    fillPowerLaw(again, grid.cells(), 4.5);
    cr::CrSpectralTwoMomentReport report2;
    CHUI_REQUIRE(cr::advanceSpectralTwoMomentSpatial(grid, again, m.view(), 2.0e-3, ws, report2, nullptr));
    for (std::size_t b = 0; b < state.bins(); ++b) {
      for (std::size_t c = 0; c < grid.cells(); ++c) CHUI_REQUIRE(again.number(b)[c] == state.number(b)[c]);
    }
  }
}

// Stiff-diffusion limit and momentum dependence: kappa ~ p^0.5 spreads the
// top bin faster than the bottom bin in a static medium.
void testSpectralDiffusionOrdering() {
  cr::CrGrid grid;
  grid.n = {64, 1, 1};
  grid.dx = {1.0 / 64.0, 1.0, 1.0};
  Medium m(grid.cells());
  const auto grid_p = cr::CrMomentumGrid::logarithmic(0.5, 50.0, 4);
  cr::CrSpectralTwoMomentState state(grid_p, spectralSettings(), grid.cells(), nullptr);
  fillPowerLaw(state, grid.cells(), 4.5);
  cr::CrSpectralWorkspace ws(grid.cells(), state.bins(), nullptr);
  cr::CrSpectralTwoMomentReport report;
  CHUI_REQUIRE(cr::advanceSpectralTwoMomentSpatial(grid, state, m.view(), 0.02, ws, report));
  const auto peak = [&](std::size_t b) { return state.number(b)[32] / state.number(b)[0]; };
  CHUI_REQUIRE(peak(state.bins() - 1U) < peak(0));
}

// A04-02: an EMPTY receiving bin gains the donor's directed flux under
// compression (upward transport), the summed number flux is conserved up to
// the ledgered outer-edge loss, both momentum directions are exercised, and
// a refused step leaves state and ledger unchanged.
void testSpectralMomentumFluxTransport() {
  cr::CrGrid grid;
  grid.n = {1, 1, 1};
  grid.dx = {1.0, 1.0, 1.0};
  const auto grid_p = cr::CrMomentumGrid::logarithmic(1.0, 8.0, 3);
  auto settings = spectralSettings();
  settings.reduced_speed = 1.0e6;
  const double rest = cr::crSpeciesRestEnergyJ(cr::CrSpecies::kProton);
  {
    // Cooling (A < 0 via radiative losses): downward transport from the top
    // bin into the EMPTY middle bin.
    cr::CrSpectralTwoMomentState state(grid_p, settings, 1, nullptr);
    const std::size_t donor = 2U;
    const std::size_t receiver = 1U;
    state.number(donor)[0] = cr::powerLawNumber(grid_p.edges[donor], grid_p.edges[donor + 1U], 4.0, 1.0);
    state.energy(donor)[0] = cr::powerLawEnergy(grid_p.edges[donor], grid_p.edges[donor + 1U], 4.0, 1.0, rest);
    state.numberFlux(donor)[0] = {0.3 * state.number(donor)[0], 0.0, 0.0};
    state.energyFlux(donor)[0] = {0.3 * state.energy(donor)[0], 0.0, 0.0};
    Medium m(1);
    cr::CrSpectralWorkspace ws(1, state.bins(), nullptr);
    cr::CrSpectralLedger ledger;
    double flux_before = 0.0;
    for (std::size_t b = 0; b < state.bins(); ++b) flux_before += state.numberFlux(b)[0][0];
    const std::vector<double> radiative{0.05};
    cr::crCenteredMomentumRates(grid, state, m.view(), ws);  // static medium: A = 0, losses only
    CHUI_REQUIRE(cr::advanceSpectralTwoMomentMomentum(grid, state, ws.rate, radiative, 0.5, ws, ledger));
    CHUI_REQUIRE(ledger.radiative < 0.0 && ledger.work == 0.0);  // losses ledgered apart from work
    CHUI_REQUIRE(state.number(receiver)[0] > 0.0);
    CHUI_REQUIRE(state.numberFlux(receiver)[0][0] > 0.0);  // inherited directed flux (was zero)
    double flux_after = 0.0;
    for (std::size_t b = 0; b < state.bins(); ++b) flux_after += state.numberFlux(b)[0][0];
    // Sum of number fluxes changes only through the outer edges (none lost
    // yet at this small step: particles stay inside the grid).
    CHUI_REQUIRE(ledger.number_lost_low > 0.0 || closeRel(flux_after, flux_before, 1.0e-12));
    // Refusal: an enormous step makes a bin unrealizable -> untouched.
    const double n0 = state.number(donor)[0];
    const double lost = ledger.number_lost_low;
    cr::crCenteredMomentumRates(grid, state, m.view(), ws);
    CHUI_REQUIRE(!cr::advanceSpectralTwoMomentMomentum(grid, state, ws.rate, radiative, 1.0e6, ws, ledger));
    CHUI_REQUIRE(state.number(donor)[0] == n0 && ledger.number_lost_low == lost);
  }
  {
    // A donor narrowed to within one step's drift of its downwind edge moves
    // whole into the next bin (the Euler edge flux would overdraw it): N, the
    // directed flux and the ledgered energy budget stay exact.
    cr::CrSpectralTwoMomentState state(grid_p, settings, 1, nullptr);
    const double p_edge = grid_p.edges[2];
    const double t_edge = (std::sqrt(1.0 + p_edge * p_edge) - 1.0) * rest;
    const double n0 = 3.0;
    const double e0 = n0 * t_edge * (1.0 + 1.0e-3);
    state.number(2)[0] = n0;
    state.energy(2)[0] = e0;
    state.numberFlux(2)[0] = {0.3 * n0, 0.0, 0.0};
    state.energyFlux(2)[0] = {0.3 * e0, 0.0, 0.0};
    Medium m(1);
    cr::CrSpectralWorkspace ws(1, state.bins(), nullptr);
    cr::CrSpectralLedger ledger;
    cr::crCenteredMomentumRates(grid, state, m.view(), ws);
    const std::vector<double> radiative{0.02};
    CHUI_REQUIRE(cr::advanceSpectralTwoMomentMomentum(grid, state, ws.rate, radiative, 0.5, ws, ledger));
    CHUI_REQUIRE(state.number(2)[0] == 0.0 && state.energy(2)[0] == 0.0);
    CHUI_REQUIRE(closeRel(state.number(1)[0], n0, 1.0e-14));
    CHUI_REQUIRE(closeRel(state.numberFlux(1)[0][0], 0.3 * n0, 1.0e-14));
    CHUI_REQUIRE(closeRel(e0 + ledger.radiative, state.energy(1)[0], 1.0e-14));
    CHUI_REQUIRE(ledger.radiative < 0.0 && ledger.number_lost_low == 0.0);
  }
  // Compression (A > 0) and expansion (A < 0) in one periodic 4-cell flow
  // u = (0.2, 0, -0.2, 0): cell 1 converges, cell 3 diverges.
  cr::CrGrid four;
  four.n = {4, 1, 1};
  four.dx = {1.0, 1.0, 1.0};
  Medium m4(4);
  m4.ux = {0.2, 0.0, -0.2, 0.0};
  cr::CrSpectralTwoMomentState state(grid_p, settings, 4, nullptr);
  for (std::size_t c = 0; c < 4U; ++c) {
    state.number(0)[c] = cr::powerLawNumber(grid_p.edges[0], grid_p.edges[1], 4.0, 1.0);
    state.energy(0)[c] = cr::powerLawEnergy(grid_p.edges[0], grid_p.edges[1], 4.0, 1.0, rest);
    state.numberFlux(0)[c] = {0.1 * state.number(0)[c], 0.0, 0.0};
  }
  cr::CrSpectralWorkspace ws(4, state.bins(), nullptr);
  cr::CrSpectralLedger ledger;
  cr::crCenteredMomentumRates(four, state, m4.view(), ws);
  CHUI_REQUIRE(cr::advanceSpectralTwoMomentMomentum(four, state, ws.rate, {}, 0.5, ws, ledger));
  CHUI_REQUIRE(state.number(1)[1] > 0.0 && state.numberFlux(1)[1][0] > 0.0);  // compressed cell: upward
  CHUI_REQUIRE(state.number(1)[3] == 0.0);                                    // expanding cell: nothing upward
  CHUI_REQUIRE(ledger.number_lost_low > 0.0);                                 // expansion loses at p_min
}

// A04-03: the workspace descriptor covers the 12 per-cell lanes plus the
// per-bin arrays; at 256^3 the lanes alone are 1.5 GiB (explicit, governed).
void testSpectralWorkspaceDescriptor() {
  const std::uint64_t cells = 256ULL * 256ULL * 256ULL;
  CHUI_REQUIRE(cr::CrSpectralWorkspace::bytesFor(cells, 16) == cells * 18ULL * 8ULL + 16ULL * 42ULL * 8ULL);
  CHUI_REQUIRE(cr::CrSpectralTwoMomentState::bytesFor(16, cells) * 2ULL == 32ULL * 1024ULL * 1024ULL * 1024ULL);
  // Mismatched gas accumulator sizes are refused before any mutation.
  cr::CrGrid grid;
  grid.n = {8, 1, 1};
  grid.dx = {0.125, 1.0, 1.0};
  Medium m(8);
  const auto grid_p = cr::CrMomentumGrid::logarithmic(0.5, 50.0, 2);
  cr::CrSpectralTwoMomentState state(grid_p, spectralSettings(), 8, nullptr);
  fillPowerLaw(state, 8, 4.5);
  cr::CrSpectralWorkspace ws(8, state.bins(), nullptr);
  cr::CrGasExchange wrong;
  wrong.resize(4);
  cr::CrSpectralTwoMomentReport report;
  bool refused = false;
  try {
    (void)cr::advanceSpectralTwoMomentSpatial(grid, state, m.view(), 1.0e-3, ws, report, &wrong);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHUI_REQUIRE(refused && wrong.energy.size() == 4U);
}

// A05-04 (continuation v03): ONE discrete CR/gas exchange. Closed periodic
// box with a finite-flux transient (F^E far from equilibrium), a compressive
// and expanding flow, a CR pressure gradient, streaming, and a weak-field
// patch (|B| below the threshold in a quarter of the cells), with radiative
// losses. The coupled step must satisfy dE_cr + gas - radiative + escaped =
// 0 to round-off, conserve particles up to the ledgered momentum edges, give
// the gas an impulse, and a late (momentum-space) refusal must leave the CR
// state and the gas accumulators bitwise unchanged.
void testSpectralCoupledExchange() {
  cr::CrGrid grid;
  grid.n = {32, 1, 1};
  grid.dx = {1.0 / 32.0, 1.0, 1.0};
  grid.boundary = cr::CrBoundary::kPeriodic;
  Medium m(grid.cells());
  m.vs.assign(grid.cells(), 0.2);
  for (std::size_t c = 0; c < grid.cells(); ++c) {
    m.ux[c] = 0.4 * std::sin(2.0 * 3.14159265358979323846 * (c + 0.5) / 32.0);
    if (c < 8U) m.bx[c] = 1.0e-12;  // weak-field cells
  }
  auto settings = spectralSettings();
  settings.diffusion.weak_field_threshold = 1.0e-6;
  const auto grid_p = cr::CrMomentumGrid::logarithmic(0.5, 50.0, 4);
  cr::CrSpectralTwoMomentState state(grid_p, settings, grid.cells(), nullptr);
  fillPowerLaw(state, grid.cells(), 4.5);
  for (std::size_t b = 0; b < state.bins(); ++b) {
    for (std::size_t c = 0; c < grid.cells(); ++c) {
      const double bump = 1.0 + 0.5 * std::cos(2.0 * 3.14159265358979323846 * (c + 0.5) / 32.0);
      state.number(b)[c] *= bump;  // pressure gradient
      state.energy(b)[c] *= bump;
      state.energyFlux(b)[c] = {0.4 * settings.reduced_speed * state.energy(b)[c] * (c % 2 ? 1.0 : -1.0), 0.0, 0.0};
    }
  }
  CHUI_REQUIRE(state.realizable(grid));
  cr::CrSpectralWorkspace ws(grid.cells(), state.bins(), nullptr);
  cr::CrSpectralPreImage preimage(state, nullptr);
  cr::CrGasExchange gas;
  gas.resize(grid.cells());
  const std::vector<double> radiative(grid.cells(), 0.01);
  const double n0 = state.totalNumber();
  const auto result = cr::advanceSpectralTwoMomentCoupled(grid, state, m.view(), radiative, 1.0e-3, ws, preimage, gas);
  CHUI_REQUIRE(result.accepted);
  CHUI_REQUIRE(result.energy_residual <= 1.0e-11);
  CHUI_REQUIRE(result.ledger.radiative < 0.0);
  const double lost = result.ledger.number_lost_low + result.ledger.number_lost_high;
  CHUI_REQUIRE(closeRel(state.totalNumber() + lost, n0, 1.0e-12));
  double impulse = 0.0;
  for (const double v : gas.momentum_x) impulse += std::abs(v);
  CHUI_REQUIRE(impulse > 0.0);
  // Late refusal: the spatial operator accepts, the momentum operator refuses
  // (enormous radiative coefficient makes a bin unrealizable) -> restore.
  std::vector<double> n_before(state.number(0).begin(), state.number(0).end());
  const std::vector<double> gas_before = gas.energy;
  const std::vector<double> huge(grid.cells(), 1.0e9);
  const auto refused = cr::advanceSpectralTwoMomentCoupled(grid, state, m.view(), huge, 1.0e-3, ws, preimage, gas);
  CHUI_REQUIRE(!refused.accepted);
  for (std::size_t c = 0; c < grid.cells(); ++c) {
    CHUI_REQUIRE(state.number(0)[c] == n_before[c] && gas.energy[c] == gas_before[c]);
  }
}

// D10 (physics audit finding 7): the gas force is minus the CR pressure
// gradient within 5% for a field oblique to the grid, with the gradient along
// the field and across it, and the gas energy gain is that same force times
// the gas velocity.
constexpr double k_two_pi = 2.0 * 3.141592653589793;

struct ObliqueCase {
  std::array<double, 3> b;  // unit field
  double sign;              // wave e(x + sign y)
  double perpendicular_fraction;
};

std::vector<ObliqueCase> obliqueCases() {
  const double s2 = 1.0 / std::sqrt(2.0);
  const double s3 = 1.0 / std::sqrt(3.0);
  std::vector<ObliqueCase> cases;
  for (const double perp : {0.0, 0.1}) {
    cases.push_back({{s2, s2, 0.0}, 1.0, perp});   // gradient along the field
    cases.push_back({{s2, s2, 0.0}, -1.0, perp});  // gradient across the field
    cases.push_back({{s3, s3, s3}, 1.0, perp});    // field also out of the plane
  }
  return cases;
}

cr::CrGrid obliqueGrid() {
  cr::CrGrid grid;
  grid.n = {32, 32, 1};
  grid.dx = {1.0 / 32.0, 1.0 / 32.0, 1.0};
  return grid;
}

double waveAt(const cr::CrGrid& grid, std::size_t c, double sign) {
  const double x = (static_cast<double>(c % grid.n[0]) + 0.5) * grid.dx[0];
  const double y = (static_cast<double>(c / grid.n[0]) + 0.5) * grid.dx[1];
  return k_two_pi * (x + sign * y);
}

// Checks one accumulated exchange against -grad P dt with P = p0 (1 + 0.1 sin).
void requirePressureForce(const cr::CrGrid& grid, const ObliqueCase& k, const cr::CrGasExchange& gas, double p0,
                          double dt, const std::array<double, 3>& u, const char* solver) {
  double diff = 0.0;
  double norm = 0.0;
  for (std::size_t c = 0; c < grid.cells(); ++c) {
    const double gx = p0 * 0.1 * k_two_pi * std::cos(waveAt(grid, c, k.sign));
    const std::array<double, 3> expected{-gx * dt, -k.sign * gx * dt, 0.0};
    const std::array<double, 3> got{gas.momentum_x[c], gas.momentum_y[c], gas.momentum_z[c]};
    for (std::size_t a = 0; a < 3U; ++a) {
      diff += (got[a] - expected[a]) * (got[a] - expected[a]);
      norm += expected[a] * expected[a];
    }
    const double work = u[0] * got[0] + u[1] * got[1] + u[2] * got[2];
    CHUI_REQUIRE(std::abs(gas.energy[c] - work) <= 1.0e-12 * p0 * dt);
  }
  const double error = std::sqrt(diff / norm);
  std::printf("%s b=(%.2f,%.2f,%.2f) wave=(1,%+.0f) kperp/kpar=%.1f: force error %.4f\n", solver, k.b[0], k.b[1],
              k.b[2], k.sign, k.perpendicular_fraction, error);
  CHUI_REQUIRE(error < 0.05);
}

Medium obliqueMedium(const cr::CrGrid& grid, const ObliqueCase& k, const std::array<double, 3>& u) {
  Medium m(grid.cells());
  std::fill(m.ux.begin(), m.ux.end(), u[0]);
  std::fill(m.uy.begin(), m.uy.end(), u[1]);
  std::fill(m.bx.begin(), m.bx.end(), k.b[0]);
  std::fill(m.by.begin(), m.by.end(), k.b[1]);
  std::fill(m.bz.begin(), m.bz.end(), k.b[2]);
  return m;
}

void testGreyObliqueForce() {
  const cr::CrGrid grid = obliqueGrid();
  const std::array<double, 3> u{0.02, 0.01, 0.0};
  const double dt = 1.0e-3;
  for (const ObliqueCase& k : obliqueCases()) {
    const Medium m = obliqueMedium(grid, k, u);
    cr::CrTwoMomentSettings settings;
    settings.reduced_speed = 50.0;
    settings.diffusion.kappa_parallel = 1.0e-2;
    settings.diffusion.kappa_perpendicular = k.perpendicular_fraction * 1.0e-2;
    cr::CrTwoMomentState state;
    state.e.resize(grid.cells());
    state.f.assign(grid.cells(), {0.0, 0.0, 0.0});
    for (std::size_t c = 0; c < grid.cells(); ++c) state.e[c] = 1.0 + 0.1 * std::sin(waveAt(grid, c, k.sign));
    cr::CrTwoMomentReport report;
    cr::CrGasExchange gas;
    // First call relaxes the flux from zero; the second is measured.
    CHUI_REQUIRE(cr::advanceTwoMoment(grid, state, m.view(), settings, dt, report, &gas));
    CHUI_REQUIRE(cr::advanceTwoMoment(grid, state, m.view(), settings, dt, report, &gas));
    CHUI_REQUIRE(std::abs(report.cr_energy_change + report.gas_energy_gain) < 1.0e-12);
    // gas energy = transfer (CR -> gas) = u . impulse.
    requirePressureForce(grid, k, gas, settings.gamma_cr - 1.0, dt, u, "grey");
  }
}

// D10 review finding 1: next to a region with no field, the weak-field
// diffusivity must not leak into the force of the field-aligned faces. The field
// is zero in y >= 0.5 and oblique below; the gas force is still minus the CR
// pressure gradient whatever the weak-field diffusivity is.
void testGreyForceNextToZeroField() {
  cr::CrGrid grid;
  grid.n = {32, 32, 1};
  grid.dx = {1.0 / 32.0, 1.0 / 32.0, 1.0};
  // Small enough that the field-free half relaxes and barely evolves at 100x.
  const double kappa = 1.0e-4;
  Medium m(grid.cells());
  for (std::size_t c = 0; c < grid.cells(); ++c) {
    const double b = c / grid.n[0] < grid.n[1] / 2U ? 1.0 / std::sqrt(2.0) : 0.0;
    m.bx[c] = b;
    m.by[c] = b;
  }
  for (const double weak_over_parallel : {0.0, 1.0, 100.0}) {
    cr::CrTwoMomentSettings settings;
    settings.reduced_speed = 50.0;
    settings.diffusion.kappa_parallel = kappa;
    settings.diffusion.kappa_isotropic_weak = weak_over_parallel * kappa;
    cr::CrTwoMomentState state;
    state.e.resize(grid.cells());
    state.f.assign(grid.cells(), {0.0, 0.0, 0.0});
    for (std::size_t c = 0; c < grid.cells(); ++c) state.e[c] = 1.0 + 0.1 * std::sin(waveAt(grid, c, 0.0));
    cr::CrTwoMomentReport report;
    cr::CrGasExchange gas;
    // Relax the flux (3 kappa / c^2 <= 1.2e-5), then measure one short call.
    for (int call = 0; call < 10; ++call) {
      CHUI_REQUIRE(cr::advanceTwoMoment(grid, state, m.view(), settings, 1.0e-3, report, &gas));
    }
    const std::vector<double> e = state.e;
    const double dt = 1.0e-4;
    CHUI_REQUIRE(cr::advanceTwoMoment(grid, state, m.view(), settings, dt, report, &gas));
    const double p_per_e = settings.gamma_cr - 1.0;
    double diff = 0.0;
    double norm = 0.0;
    for (std::size_t j = 0; j < grid.n[1]; ++j) {
      for (std::size_t i = 0; i < grid.n[0]; ++i) {
        const std::size_t c = grid.index(i, j, 0);
        const double gx = p_per_e * (e[grid.index((i + 1U) % grid.n[0], j, 0)] -
                                     e[grid.index((i + grid.n[0] - 1U) % grid.n[0], j, 0)]) /
                          (2.0 * grid.dx[0]);
        const double gy = p_per_e * (e[grid.index(i, (j + 1U) % grid.n[1], 0)] -
                                     e[grid.index(i, (j + grid.n[1] - 1U) % grid.n[1], 0)]) /
                          (2.0 * grid.dx[1]);
        const double ex = gas.momentum_x[c] + gx * dt;
        const double ey = gas.momentum_y[c] + gy * dt;
        diff += ex * ex + ey * ey;
        norm += (gx * gx + gy * gy) * dt * dt;
      }
    }
    const double error = std::sqrt(diff / norm);
    std::printf("grey zero-field half, kweak/kpar=%.0f: force error %.4f\n", weak_over_parallel, error);
    CHUI_REQUIRE(error < 0.05);
  }
}

void testSpectralObliqueForce() {
  const cr::CrGrid grid = obliqueGrid();
  const std::array<double, 3> u{0.02, 0.01, 0.0};
  const double dt = 1.0e-3;
  const double rest = cr::crSpeciesRestEnergyJ(cr::CrSpecies::kProton);
  for (const ObliqueCase& k : obliqueCases()) {
    const Medium m = obliqueMedium(grid, k, u);
    auto settings = spectralSettings();
    settings.diffusion.perpendicular_fraction = k.perpendicular_fraction;
    const auto grid_p = cr::CrMomentumGrid::logarithmic(0.5, 50.0, 4);
    cr::CrSpectralTwoMomentState state(grid_p, settings, grid.cells(), nullptr);
    for (std::size_t b = 0; b < state.bins(); ++b) {
      for (std::size_t c = 0; c < grid.cells(); ++c) {
        const double f0 =
            (1.0 + 0.1 * std::sin(waveAt(grid, c, k.sign))) * std::pow(grid_p.edges[b] / grid_p.edges[0], -4.5);
        state.number(b)[c] = cr::powerLawNumber(grid_p.edges[b], grid_p.edges[b + 1U], 4.5, f0);
        state.energy(b)[c] = cr::powerLawEnergy(grid_p.edges[b], grid_p.edges[b + 1U], 4.5, f0, rest);
      }
    }
    // Total pressure at unit amplitude (every bin scales with the same wave).
    double p0 = 0.0;
    for (std::size_t b = 0; b < state.bins(); ++b) {
      p0 += state.binPressure(b, 0) / (1.0 + 0.1 * std::sin(waveAt(grid, 0, k.sign)));
    }
    cr::CrSpectralWorkspace ws(grid.cells(), state.bins(), nullptr);
    cr::CrSpectralTwoMomentReport report;
    cr::CrGasExchange first;
    first.resize(grid.cells());
    CHUI_REQUIRE(cr::advanceSpectralTwoMomentSpatial(grid, state, m.view(), dt, ws, report, &first));
    cr::CrGasExchange gas;
    gas.resize(grid.cells());
    CHUI_REQUIRE(cr::advanceSpectralTwoMomentSpatial(grid, state, m.view(), dt, ws, report, &gas));
    // The spatial operator hands the energy exchange to the momentum
    // operator, so compare that lane (rebuilt each call) with u . impulse.
    cr::CrGasExchange measured = gas;
    measured.energy = ws.exchange;
    requirePressureForce(grid, k, measured, p0, dt, u, "spectral");
  }
}

}  // namespace

int main() {
  testGreyObliqueForce();
  testSpectralObliqueForce();
  testGreyForceNextToZeroField();
  testBinRealizability();
  testSpectralCoupledExchange();
  testSpectralSpatialConservation();
  testSpectralDiffusionOrdering();
  testSpectralMomentumFluxTransport();
  testSpectralWorkspaceDescriptor();
  testAdvection();
  testFieldAlignedDiffusion();
  testMonotonicity();
  testRkl2Positivity();
  testComovingValues();
  testRkl2CommonDecisions();
  testStreaming();
  testTwoMoment();
  testReconstruction();
  testAdiabaticMomentumSpace();
  testSynchrotronCooling();
  testLosses();
  return 0;
}
