// CHUI-EXT-PHYS-REF-v1 gates V00/VN/VC (S01, N01): shared cosmological and
// radiation background authority. Expected values are derived independently
// of the implementation (closed-form Fermi-Dirac moments, Einstein-de Sitter
// distances, number-density formula for the nonrelativistic limit).
// NOT RUN in pass 01 (source-only campaign).
#include "../support/test_require.hpp"

#include <cmath>
#include <limits>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/constants.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/time_integration.hpp"

namespace c = cosmosim::core;
namespace k = cosmosim::core::constants;

namespace {

bool closeRel(double a, double b, double rel) { return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b)); }

// EXT-N01-T01: Fermi-Dirac moments, analytic limits and table accuracy.
void testFermiDiracMoments() {
  const double pi4 = std::pow(k::k_pi, 4);
  CHUI_REQUIRE(closeRel(c::fermiDiracEnergyIntegralQuadrature(0.0), 7.0 * pi4 / 120.0, 1.0e-13));
  CHUI_REQUIRE(closeRel(c::fermiDiracPressureIntegralQuadrature(0.0), 7.0 * pi4 / 360.0, 1.0e-13));
  CHUI_REQUIRE(closeRel(c::fermiDiracNumberIntegral(), 1.5 * k::k_zeta_3, 1.0e-15));
  // Table vs direct quadrature across the transition (relative 1e-9).
  for (double y = 1.1e-5; y < 9.0e5; y *= 1.37) {
    CHUI_REQUIRE(closeRel(c::fermiDiracEnergyIntegral(y), c::fermiDiracEnergyIntegralQuadrature(y), 1.0e-9));
    CHUI_REQUIRE(closeRel(c::fermiDiracPressureIntegral(y), c::fermiDiracPressureIntegralQuadrature(y), 1.0e-9));
    // Physical bounds: 0 < P <= rho/3.
    CHUI_REQUIRE(c::fermiDiracPressureIntegral(y) <= c::fermiDiracEnergyIntegral(y) / 3.0 * (1.0 + 1.0e-12));
  }
  // Asymptotic branches agree with quadrature at the table edges.
  CHUI_REQUIRE(closeRel(c::fermiDiracEnergyIntegral(0.5e-5), c::fermiDiracEnergyIntegralQuadrature(0.5e-5), 1.0e-12));
  CHUI_REQUIRE(closeRel(c::fermiDiracEnergyIntegral(2.0e6), c::fermiDiracEnergyIntegralQuadrature(2.0e6), 1.0e-10));
  CHUI_REQUIRE(closeRel(c::fermiDiracPressureIntegral(2.0e6), c::fermiDiracPressureIntegralQuadrature(2.0e6), 1.0e-8));
  // Nonrelativistic limit rho -> m n: I_rho(y)/y -> (3/2) zeta(3).
  CHUI_REQUIRE(closeRel(c::fermiDiracEnergyIntegral(1.0e8) / 1.0e8, 1.5 * k::k_zeta_3, 1.0e-12));
  // Mean momentum <x> = (7 pi^4/120)/((3/2) zeta 3) = 3.1513...
  CHUI_REQUIRE(closeRel(c::fermiDiracMeanMomentumOverTemperature(), (7.0 * pi4 / 120.0) / (1.5 * k::k_zeta_3), 1.0e-15));
  bool threw = false;
  try {
    (void)c::fermiDiracEnergyIntegral(-1.0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

c::CosmologyBackgroundConfig planckLike(double n_ur, std::vector<double> masses, double ratio) {
  c::CosmologyBackgroundConfig cfg;
  cfg.hubble_param = 0.674;
  cfg.omega_matter = 0.315;
  cfg.radiation_species.enabled = true;
  cfg.radiation_species.t_cmb0_k = 2.7255;
  cfg.radiation_species.n_ur = n_ur;
  cfg.radiation_species.ncdm_masses_ev = std::move(masses);
  cfg.radiation_species.ncdm_temperature_ratio = cfg.radiation_species.ncdm_masses_ev.empty() ? 0.0 : ratio;
  // Independent photon density: a_rad T^4 / c^2 / rho_crit0.
  const double h0 = cfg.hubble_param * k::k_hubble_100_km_s_mpc_si;
  const double rho_crit0 = 3.0 * h0 * h0 / (8.0 * k::k_pi * k::k_newton_g_si);
  const double omega_gamma = k::k_radiation_constant_si * std::pow(2.7255, 4) /
                             (k::k_speed_of_light_si * k::k_speed_of_light_si * rho_crit0);
  const double omega_ur = n_ur * 7.0 / 8.0 * std::pow(4.0 / 11.0, 4.0 / 3.0) * omega_gamma;
  cfg.omega_lambda = 1.0 - cfg.omega_matter - omega_gamma - omega_ur;
  return cfg;
}

// EXT-S01-T01: photon density and CMB number density against literature values
// for T = 2.7255 K (Omega_gamma h^2 = 2.4728e-5; n_gamma = 410.7 cm^-3).
void testPhotonBackground() {
  const c::LambdaCdmBackground bg(planckLike(0.0, {}, 0.0));
  const double h2 = 0.674 * 0.674;
  CHUI_REQUIRE(closeRel(bg.photonDensityParameter0() * h2, 2.4728e-5, 2.0e-4));
  CHUI_REQUIRE(closeRel(bg.cmbPhotonNumberDensitySi(1.0) * 1.0e-6, 410.7, 1.0e-3));
  CHUI_REQUIRE(closeRel(bg.cmbTemperatureK(0.25), 4.0 * 2.7255, 1.0e-15));
  CHUI_REQUIRE(closeRel(bg.cmbEnergyDensitySi(0.5), 16.0 * bg.cmbEnergyDensitySi(1.0), 1.0e-14));
  CHUI_REQUIRE(closeRel(bg.eFactor(1.0), 1.0, 1.0e-10));
  // Radiation domination: E^2 a^4 -> Omega_gamma as a -> 0.
  const double a = 1.0e-7;
  CHUI_REQUIRE(closeRel(bg.eFactor(a) * bg.eFactor(a) * std::pow(a, 4), bg.photonDensityParameter0(), 1.0e-3));
  // Disabled background refuses a CMB temperature instead of inventing one.
  bool threw = false;
  try {
    (void)c::LambdaCdmBackground().cmbTemperatureK(1.0);
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// EXT-N01-T02: massive eigenstates — massless and nonrelativistic limits,
// no double counting in Omega_matter, CLASS 93.14 eV reference relation.
void testMassiveNeutrinos() {
  const double ratio = 0.71611;  // CLASS default T_ncdm/T_cmb
  const c::LambdaCdmBackground bg(planckLike(2.0328, {0.06}, ratio));
  CHUI_REQUIRE(bg.massiveNeutrinoCount() == 1U);
  // Massless limit at early times: (7/8) r^4 Omega_gamma a^-4.
  const double a_early = 1.0e-9;
  const double massless = 7.0 / 8.0 * std::pow(ratio, 4) * bg.photonDensityParameter0() / std::pow(a_early, 4);
  CHUI_REQUIRE(closeRel(bg.massiveNeutrinoDensityParameter(0, a_early), massless, 1.0e-6));
  CHUI_REQUIRE(closeRel(bg.massiveNeutrinoPressureParameter(0, a_early), massless / 3.0, 1.0e-6));
  // Nonrelativistic limit today from the number density, independent formula:
  // rho = m * g/(2 pi^2) (k T_nu/(hbar c))^3 (3/2) zeta(3), g = 2.
  const double kt = k::k_boltzmann_si * ratio * 2.7255;
  const double inv_len = kt / (k::k_reduced_planck_si * k::k_speed_of_light_si);
  const double n_nu = 2.0 / (2.0 * k::k_pi * k::k_pi) * inv_len * inv_len * inv_len * 1.5 * k::k_zeta_3;
  const double rho_nr = 0.06 * k::k_electron_volt_si * n_nu / (k::k_speed_of_light_si * k::k_speed_of_light_si);
  // Stabilization II: m*n is only the leading nonrelativistic term. The exact
  // Fermi-Dirac energy density is m n [1 + (1/2) <x^2>/y^2 + O(y^-4)] with
  // <x^2> = I4/I2, I_k = int x^k/(e^x+1) dx = Gamma(k+1)(1-2^-k) zeta(k+1):
  // (1/2) I4/I2 = 6.4697. At y = m/(k T_nu) ~ 357 that is 5.08e-5, five times
  // the 1e-5 contract, so the leading-order-only reference was wrong. The
  // next term is O(y^-4) ~ 1e-9 and the contract is unchanged.
  const double y_today = bg.massiveNeutrinoMassOverTemperature(0, 1.0);
  const double i4 = 24.0 * (15.0 / 16.0) * k::k_zeta_5;
  const double i2 = 2.0 * (3.0 / 4.0) * k::k_zeta_3;
  const double rho_fd = rho_nr * (1.0 + 0.5 * (i4 / i2) / (y_today * y_today));
  CHUI_REQUIRE(closeRel(bg.massiveNeutrinoDensityParameter(0, 1.0), rho_fd / bg.criticalDensity0Si(), 1.0e-5));
  // CLASS convention reference: Omega_ncdm h^2 = m / 93.14 eV (0.1% level).
  CHUI_REQUIRE(closeRel(bg.massiveNeutrinoDensityParameter(0, 1.0) * 0.674 * 0.674, 0.06 / 93.14, 1.0e-3));
  // Omega_cb + Omega_ncdm,0 == Omega_matter exactly (no double counting).
  CHUI_REQUIRE(closeRel(bg.coldMatterDensityParameter0() + bg.totalMassiveNeutrinoDensityParameter(1.0), 0.315, 1.0e-14));
  CHUI_REQUIRE(closeRel(bg.eFactor(1.0), 1.0, 1.0e-10));
  // Validity diagnostic: <p>/(m c) = 3.1514 k T_nu / (m c^2).
  const double beta = bg.massiveNeutrinoMeanMomentumOverMass(0, 1.0);
  CHUI_REQUIRE(closeRel(beta, c::fermiDiracMeanMomentumOverTemperature() * kt / (0.06 * k::k_electron_volt_si), 1.0e-12));
  // Massless-only configuration: a_eq = (Omega_gamma + Omega_ur) / Omega_cb exactly.
  const c::LambdaCdmBackground massless_bg(planckLike(3.046, {}, 0.0));
  const double expected_aeq = (massless_bg.photonDensityParameter0() + massless_bg.masslessNeutrinoDensityParameter0()) /
                              massless_bg.coldMatterDensityParameter0();
  CHUI_REQUIRE(closeRel(massless_bg.matterRadiationEqualityScaleFactor(), expected_aeq, 1.0e-10));
}

// EXT-S01-T02 / V00: disabled species reproduce the legacy formula bit-for-bit
// and refuse inert values; wrong closure names the required Omega_lambda.
void testLegacyEquivalenceAndRefusals() {
  c::CosmologyBackgroundConfig legacy;
  legacy.hubble_param = 0.7;
  legacy.omega_matter = 0.3;
  legacy.omega_lambda = 0.7;
  const c::LambdaCdmBackground bg(legacy);
  for (double a : {0.01, 0.1, 0.5, 1.0}) {
    const double expected = std::sqrt(0.3 / (a * a * a) + 0.7);
    CHUI_REQUIRE(bg.eFactor(a) == expected);
  }
  c::CosmologyBackgroundConfig inert = legacy;
  inert.radiation_species.t_cmb0_k = 2.7255;  // enabled == false
  bool threw = false;
  try {
    const c::LambdaCdmBackground rejected(inert);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
  c::CosmologyBackgroundConfig open_closure = planckLike(3.046, {}, 0.0);
  open_closure.omega_lambda = 0.685;  // ignores radiation
  std::string message;
  try {
    const c::LambdaCdmBackground rejected(open_closure);
  } catch (const std::invalid_argument& error) {
    message = error.what();
  }
  CHUI_REQUIRE(message.find("strict closure requires omega_lambda") != std::string::npos);
  c::CosmologyBackgroundConfig double_count = planckLike(3.046, {}, 0.0);
  double_count.omega_radiation = 9.0e-5;
  threw = false;
  try {
    const c::LambdaCdmBackground rejected(double_count);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// EXT-S01-T03: distances. Einstein-de Sitter chi(a) = 2 c/H0 (1 - sqrt a).
void testDistances() {
  c::CosmologyBackgroundConfig eds;
  eds.hubble_param = 0.7;
  eds.omega_matter = 1.0;
  eds.omega_lambda = 0.0;
  const c::LambdaCdmBackground bg(eds);
  const double dh = k::k_speed_of_light_si / bg.hubble0Si();
  for (double a : {0.9, 0.5, 0.2, 0.05}) {
    const double expected = 2.0 * dh * (1.0 - std::sqrt(a));
    CHUI_REQUIRE(closeRel(bg.comovingDistanceSi(a), expected, 1.0e-9));
    CHUI_REQUIRE(closeRel(bg.angularDiameterDistanceSi(a), a * expected, 1.0e-9));
    CHUI_REQUIRE(closeRel(bg.luminosityDistanceSi(a), expected / a, 1.0e-9));
    CHUI_REQUIRE(closeRel(bg.scaleFactorAtComovingDistanceSi(expected, 0.01), a, 1.0e-9));
  }
  CHUI_REQUIRE(bg.comovingDistanceSi(1.0) == 0.0);
  // EdS conformal time: eta(a) = 2 sqrt(a) / H0.
  CHUI_REQUIRE(closeRel(bg.conformalTimeIntervalSi(0.25, 1.0), 2.0 * (1.0 - 0.5) / bg.hubble0Si(), 1.0e-9));
}

// EXT-S01-T04 / VI: .param.txt admission, normalized round trip and refusals.
std::string cosmologicalDeck(const std::string& extra_cosmology, const std::string& extra_sections) {
  const c::CosmologyBackgroundConfig reference = planckLike(2.0328, {0.06}, 0.71611);
  char lambda[64];
  std::snprintf(lambda, sizeof(lambda), "%.17g", reference.omega_lambda);
  return "[mode]\nmode = cosmo_cube\n[numerics]\na_begin = 0.02\na_end = 0.5\n[cosmology]\nomega_matter = 0.315\n"
         "omega_baryon = 0.049\nhubble_param = 0.674\nomega_lambda = " +
         std::string(lambda) +
         "\nradiation_background = photons_neutrinos\nt_cmb0_k = 2.7255\nn_ur = 2.0328\nncdm_masses_ev = 0.06\n"
         "ncdm_temperature_ratio = 0.71611\n" +
         extra_cosmology + extra_sections;
}

bool rejects(const std::string& text, const std::string& needle) {
  try {
    (void)c::loadFrozenConfigFromString(text, "ext_background_case");
  } catch (const c::ConfigError& error) {
    return std::string(error.what()).find(needle) != std::string::npos;
  }
  return false;
}

void testConfigAdmission() {
  // Isolated decks must disable the periodic-window deconvolution explicitly
  // (docs/configuration.md, "Migration note (isolated/open window
  // deconvolution)"); without it the fixture is rejected for that reason and
  // never reaches the cosmology checks below.
  const std::string isolated = "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n";
  // Disabled default: no new normalized text.
  const auto legacy = c::loadFrozenConfigFromString(isolated, "legacy");
  CHUI_REQUIRE(legacy.normalized_text.find("radiation_background") == std::string::npos);
  CHUI_REQUIRE(legacy.normalized_text.find("[neutrinos]") == std::string::npos);
  // Massive eigenstates without an explicit perturbation treatment are refused.
  CHUI_REQUIRE(rejects(cosmologicalDeck("", ""), "declare the perturbation treatment explicitly"));
  const auto frozen = c::loadFrozenConfigFromString(cosmologicalDeck("", "[neutrinos]\nmethod = background_only\n"), "bg");
  CHUI_REQUIRE(frozen.config.cosmology.radiation_species.enabled);
  CHUI_REQUIRE(frozen.normalized_text.find("radiation_background = photons_neutrinos") != std::string::npos);
  const auto again = c::loadFrozenConfigFromString(frozen.normalized_text, "round_trip");
  CHUI_REQUIRE(again.normalized_text == frozen.normalized_text);
  // The background constructed by the runtime factory equals the reference.
  const c::LambdaCdmBackground runtime(c::cosmologyBackgroundConfigFromSimulation(frozen.config));
  CHUI_REQUIRE(closeRel(runtime.eFactor(0.1), c::LambdaCdmBackground(planckLike(2.0328, {0.06}, 0.71611)).eFactor(0.1), 1.0e-12));
  // Inert keys and unsupported regimes.
  CHUI_REQUIRE(rejects(isolated + "cosmology.t_cmb0_k = 2.7\n", "would have no effect"));
  CHUI_REQUIRE(rejects(isolated + "cosmology.radiation_background = photons_neutrinos\n"
                       "cosmology.t_cmb0_k = 2.7\n", "cosmological comoving mode"));
  std::string early = cosmologicalDeck("", "[neutrinos]\nmethod = background_only\n");
  early.replace(early.find("a_begin = 0.02"), 14, "a_begin = 1e-05");
  CHUI_REQUIRE(rejects(early, "matter-radiation equality"));
  // delta-f is implemented (A9); it is admitted only with an explicit step limit.
  CHUI_REQUIRE(rejects(cosmologicalDeck("", "[neutrinos]\nmethod = delta_f\n"), "particle_max_drift_cells"));
  CHUI_REQUIRE(rejects(cosmologicalDeck("", "[neutrinos]\nmethod = transfer_ratio\n"), "requires neutrinos.table_paths"));
}

}  // namespace

// Corrective pass 04 (A01-01): authoritative inverse of the cosmic-time
// integral and equivalence of a / code-time decks with relativistic species.
void testCosmicTimeInverse() {
  const c::LambdaCdmBackground bg(planckLike(2.0328, {0.06}, 0.71611));
  for (const double a_begin : {1.0e-4, 1.0e-2, 0.02, 0.5}) {
    for (const double a_end_factor : {1.0001, 1.5, 10.0, 50.0}) {
      const double a_end = a_begin * a_end_factor;
      const double dt = bg.cosmicTimeIntervalSi(a_begin, a_end);
      const double inverted = bg.scaleFactorAfterCosmicTimeSi(a_begin, dt);
      CHUI_REQUIRE(closeRel(inverted, a_end, 1.0e-10));
    }
  }
  CHUI_REQUIRE(bg.scaleFactorAfterCosmicTimeSi(0.3, 0.0) == 0.3);
  // Intervals too short for the quadrature to resolve (the scale factor moves
  // by less than a part in 1e12) return a (1 + H dt).
  for (const double elapsed : {1.0e-12, 3.0e-8, 1.0, 1.0e4}) {
    const double a = bg.scaleFactorAfterCosmicTimeSi(1.0, elapsed);
    CHUI_REQUIRE(closeRel(a, 1.0 + bg.hubbleSi(1.0) * elapsed, 1.0e-15));
  }
  bool threw = false;
  try {
    (void)bg.scaleFactorAfterCosmicTimeSi(-1.0, 1.0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
  // Legacy flat matter+Lambda: closed form and numerical inverse agree.
  c::CosmologyBackgroundConfig legacy;
  legacy.hubble_param = 0.7;
  legacy.omega_matter = 0.3;
  legacy.omega_lambda = 0.7;
  const c::LambdaCdmBackground flat(legacy);
  const double dt = flat.cosmicTimeIntervalSi(0.05, 0.8);
  const double q = std::sqrt(0.7 / 0.3);
  const double y = std::asinh(q * std::pow(0.05, 1.5)) + 1.5 * flat.hubble0Si() * std::sqrt(0.7) * dt;
  CHUI_REQUIRE(closeRel(flat.scaleFactorAfterCosmicTimeSi(0.05, dt), std::pow(std::sinh(y) / q, 2.0 / 3.0),
                        1.0e-10));
  CHUI_REQUIRE(closeRel(flat.scaleFactorAfterCosmicTimeSi(0.05, dt), 0.8, 1.0e-10));
}

// Equivalent a-authority and code-time-authority decks with photons and
// neutrinos resolve the same endpoint (the code-time path no longer uses the
// matter+Lambda closed form; high redshift makes the radiation term matter).
void testCodeTimeDeckEquivalence() {
  const auto with_numerics = [](const std::string& numerics) {
    // Massive-neutrino decks must declare their perturbation treatment
    // (testConfigAdmission requires the bare deck to be rejected); this test
    // concerns the background time authority only, hence background_only.
    std::string deck = cosmologicalDeck("", "[neutrinos]\nmethod = background_only\n");
    const std::string legacy = "a_begin = 0.02\na_end = 0.5\n";
    deck.replace(deck.find(legacy), legacy.size(), numerics);
    return deck;
  };
  const auto scale_deck = c::loadFrozenConfigFromString(
      with_numerics("integrator_time_variable = scale_factor\na_begin = 1.0e-3\na_end = 0.02\n"),
      "a_authority");
  char text[256];
  std::snprintf(text, sizeof(text),
                "integrator_time_variable = code_time\na_begin = 1.0e-3\n"
                "t_code_begin = %.17g\nt_code_end = %.17g\n",
                scale_deck.config.numerics.t_code_begin, scale_deck.config.numerics.t_code_end);
  const auto code_deck = c::loadFrozenConfigFromString(with_numerics(text), "code_authority");
  CHUI_REQUIRE(closeRel(code_deck.config.numerics.a_end, 0.02, 1.0e-9));
}

// Continuation v02 (A04-09): the runtime timeline and configuration share
// one time authority in radiation-, matter- and Lambda-dominated epochs, for
// short and long intervals (bitwise: same function).
void testRuntimeTimeAuthority() {
  const c::LambdaCdmBackground bg(planckLike(2.0328, {0.06}, 0.71611));
  for (const double a0 : {1.0e-5, 1.0e-3, 0.3, 0.9}) {
    for (const double frac : {1.0e-6, 0.01, 1.0}) {
      const double dt = frac * bg.cosmicTimeIntervalSi(a0, 2.0 * a0);
      CHUI_REQUIRE(c::advanceScaleFactorByCosmicTime(bg, a0, dt) == bg.scaleFactorAfterCosmicTimeSi(a0, dt));
      // The returned a_end is a binary64 value: it cannot locate the end of a
      // short interval more finely than one ulp, so the recovered interval
      // carries an irreducible relative error ~eps a_end / (a_end - a_begin)
      // (1.4e-10 at a0 = 0.9, frac = 1e-6). The solver contract is 1e-10 on
      // top of that representation floor.
      const double a_end = c::advanceScaleFactorByCosmicTime(bg, a0, dt);
      const double representation_floor =
          2.0 * std::numeric_limits<double>::epsilon() * a_end / (a_end - a0);
      CHUI_REQUIRE(closeRel(bg.cosmicTimeIntervalSi(a0, a_end), dt, 1.0e-10 + representation_floor));
    }
  }
  bool threw = false;
  try {
    (void)bg.scaleFactorAfterCosmicTimeSi(1.0, 1.0e300);
  } catch (const std::overflow_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// Stabilization II WP02: forward cosmic time against independent closed forms
// over many decades, short intervals, the formerly non-converging 1e20 s
// late-time case and the representability boundary.
//  * Einstein-de Sitter: t(a) = 2 a^{3/2} / (3 H0).
//  * Flat matter + Lambda: t(a) = 2/(3 H0 sqrt(OL)) asinh(sqrt(OL/Om) a^{3/2}).
// Short-interval references are evaluated without cancellation
// (expm1/log1p, or the asinh difference identity), so the 1e-10 contract is
// tested against the reference and not against reference round-off.
void testIndependentTimeReferences() {
  c::CosmologyBackgroundConfig eds_config;
  eds_config.hubble_param = 0.7;
  eds_config.omega_matter = 1.0;
  eds_config.omega_lambda = 0.0;
  const c::LambdaCdmBackground eds(eds_config);
  const double h0 = eds.hubble0Si();
  const auto edsInterval = [h0](double a0, double a1) {
    // (2/(3H0)) a0^{3/2} [ (a1/a0)^{3/2} - 1 ] with the bracket via expm1/log1p.
    return 2.0 / (3.0 * h0) * std::pow(a0, 1.5) * std::expm1(1.5 * std::log1p((a1 - a0) / a0));
  };
  for (const double a0 : {1.0e-8, 1.0e-4, 0.01, 1.0, 100.0}) {
    for (const double factor : {1.0 + 1.0e-9, 1.0 + 1.0e-6, 1.01, 2.0, 1.0e3, 1.0e6}) {
      const double a1 = a0 * factor;
      CHUI_REQUIRE(closeRel(eds.cosmicTimeIntervalSi(a0, a1), edsInterval(a0, a1), 1.0e-10));
      CHUI_REQUIRE(closeRel(eds.cosmicTimeIntervalSi(a1, a0), -edsInterval(a0, a1), 1.0e-10));
    }
  }

  c::CosmologyBackgroundConfig lcdm_config;
  lcdm_config.hubble_param = 0.674;
  lcdm_config.omega_matter = 0.315;
  lcdm_config.omega_lambda = 0.685;
  const c::LambdaCdmBackground lcdm(lcdm_config);
  const double h = lcdm.hubble0Si();
  const double ol = 0.685;
  const double q = std::sqrt(ol / 0.315);
  const double pref = 2.0 / (3.0 * h * std::sqrt(ol));
  const auto lcdmInterval = [&](double a0, double a1) {
    // asinh(y1) - asinh(y0) = asinh(y1 sqrt(1+y0^2) - y0 sqrt(1+y1^2)), with
    // y1 - y0 = y0 expm1(1.5 log1p(da/a0)): no cancellation for short intervals.
    const double y0 = q * std::pow(a0, 1.5);
    const double dy = y0 * std::expm1(1.5 * std::log1p((a1 - a0) / a0));
    const double y1 = y0 + dy;
    const double s0 = std::sqrt(1.0 + y0 * y0);
    const double s1 = std::sqrt(1.0 + y1 * y1);
    // y1 s0 - y0 s1 = (y1^2 - y0^2) / (y1 s0 + y0 s1) = dy (y1 + y0) / (y1 s0 + y0 s1).
    return pref * std::asinh(dy * (y1 + y0) / (y1 * s0 + y0 * s1));
  };
  for (const double a0 : {1.0e-6, 1.0e-3, 0.1, 0.9, 10.0}) {
    for (const double factor : {1.0 + 1.0e-9, 1.0 + 1.0e-6, 1.1, 10.0, 1.0e4, 1.0e10}) {
      const double a1 = a0 * factor;
      CHUI_REQUIRE(closeRel(lcdm.cosmicTimeIntervalSi(a0, a1), lcdmInterval(a0, a1), 1.0e-10));
    }
  }
  // Forward/inverse consistency over orders of magnitude of elapsed time,
  // including the late-time interval that previously failed to converge.
  for (const double dt : {1.0e10, 1.0e14, 1.0e17, 1.0e18, 1.0e19, 1.0e20}) {
    const double a_end = lcdm.scaleFactorAfterCosmicTimeSi(0.9, dt);
    CHUI_REQUIRE(std::isfinite(a_end) && a_end > 0.9);
    // One ulp of a_end bounds how finely it can encode the interval end.
    const double representation_floor =
        2.0 * std::numeric_limits<double>::epsilon() * a_end / (a_end - 0.9);
    CHUI_REQUIRE(closeRel(lcdm.cosmicTimeIntervalSi(0.9, a_end), dt, 1.0e-10 + representation_floor));
    CHUI_REQUIRE(closeRel(lcdm.cosmicTimeIntervalSi(0.9, a_end), lcdmInterval(0.9, a_end),
                          1.0e-10 + representation_floor));
  }
  // Late-time asymptote: H -> H0 sqrt(OL), so ln a grows by H0 sqrt(OL) dt.
  const double a_late = lcdm.scaleFactorAfterCosmicTimeSi(0.9, 1.0e20);
  CHUI_REQUIRE(a_late > 1.0e77 && a_late < 1.0e80);
  // Beyond the representable expansion: a distinct overflow_error, not a
  // quadrature failure, both just past the bound and at 1e300 s.
  for (const double dt : {1.0e21, 1.0e300}) {
    bool overflow = false;
    try {
      (void)lcdm.scaleFactorAfterCosmicTimeSi(0.9, dt);
    } catch (const std::overflow_error&) {
      overflow = true;
    }
    CHUI_REQUIRE(overflow);
  }
}

int main() {
  testIndependentTimeReferences();
  testRuntimeTimeAuthority();
  testCosmicTimeInverse();
  testCodeTimeDeckEquivalence();
  testFermiDiracMoments();
  testPhotonBackground();
  testMassiveNeutrinos();
  testLegacyEquivalenceAndRefusals();
  testDistances();
  testConfigAdmission();
  return 0;
}
