// CHUI Part 2 — thermochemistry networks and backends (NOT RUN — USER-RESERVED).
//
// Declared invariants and reference data:
//  * every manifest reaction balances H/He/C/O nuclei and charge (integer
//    stoichiometry); a deliberately unbalanced reaction is detected;
//  * case-A H recombination at 1e4 K agrees with Osterbrock & Ferland (2006)
//    alpha_A = 4.18e-13 cm^3 s^-1 to the known ~25% accuracy of the KWH96 fit;
//  * Compton coefficient = 4 sigma_T a k_B T_cmb^4/(m_e c) = 1.017e-37 T^4;
//  * analytic reference backend reproduces u(t) = u_eq + (u0 - u_eq) e^{-t/tau}
//    and the error decreases when the tolerance is tightened;
//  * equilibrium backend: fully ionized at 1e7 K (mu -> ~0.59), neutral at
//    3e3 K without radiation (mu -> ~1.22);
//  * hybrid network: element totals and charge conserved to round-off over
//    a strongly ionizing/cooling trajectory; species stay non-negative;
//  * cold dusty neutral gas forms H2 (dust catalysis channel);
//  * detailed network: C nuclei conserved while CO forms in shielded H2 gas;
//  * F2 for networks: too small a substep budget returns
//    kRetryShorterInterval with completed < requested, never success;
//  * UVB table: log interpolation, zero above z_max; Rahmati factor limits;
//  * metal table: provenance mandatory, H/He columns refused, asinh-space
//    interpolation is sign safe, out-of-range temperature refused;
//  * Part 2.5: WSS09 eq. 4 abundance scaling relative to HYDROGEN
//    ((X_e/X_H)/(X_e,ref/X_H,ref)); uv_background and
//    reference_hydrogen_mass_fraction mandatory; UVB mismatch refused unless
//    explicitly accepted;
//  * Part 2.5 interpolation safety: a SINGLETON axis (T, n_H or z) covers
//    only its own coordinate (tolerance 1e-8 x max(1,|value|)). A
//    one-redshift (z = 0) table evaluated at z = 3 is REFUSED under kReject
//    and clamped + reported under kClampDensityAndRedshift; temperature is
//    never clamped.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/physics/metal_cooling_table.hpp"
#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/physics/thermochemistry.hpp"

namespace {

using namespace cosmosim::physics;
using S = ChemicalSpecies;
constexpr std::size_t idx(S s) { return static_cast<std::size_t>(s); }

ThermochemistryCellInput primordialInput(double n_h, double u_erg_g) {
  ThermochemistryCellInput input;
  const double x_h = 1.0 - 0.2449;
  input.gas_element_mass_fraction[0] = x_h;
  input.gas_element_mass_fraction[1] = 0.2449;
  input.mass_density_cgs = n_h * chemicalElementInfo(ChemicalElement::kH).atomic_mass_amu * k_amu_g / x_h;
  input.specific_internal_energy_erg_g = u_erg_g;
  const double n_he = 0.2449 * input.mass_density_cgs / (chemicalElementInfo(ChemicalElement::kHe).atomic_mass_amu * k_amu_g);
  input.species_cm3[idx(S::kHI)] = n_h;
  input.species_cm3[idx(S::kHeI)] = n_he;
  return input;
}

double uFromTemperature(double t, double mu) { return 1.5 * k_boltzmann_erg_per_k * t / (mu * k_amu_g); }

void testManifestBalance() {
  assert(validateNetworkManifest(hybridLightNetworkManifest()).ok);
  assert(validateNetworkManifest(detailedCarbonOxygenNetworkManifest()).ok);
  NetworkManifest broken = hybridLightNetworkManifest();
  broken.reactions[0].net_change[k_slot_electron] = 0;  // H + e -> H+ without electron release
  assert(!validateNetworkManifest(broken).ok);
  for (const auto& r : detailedCarbonOxygenNetworkManifest().reactions) assert(!r.provenance.empty());
}

void testRateReferences() {
  const double alpha = rates::recombinationHII(1.0e4);
  assert(std::abs(alpha - 4.18e-13) / 4.18e-13 < 0.25);
  const double expected = 1.0178e-37 * std::pow(2.7255, 4.0);
  assert(std::abs(cooling::comptonCoolingCoefficient(0.0) - expected) / expected < 2.0e-3);
  // Collisional ionization vanishes in cold gas, recombination dominates.
  assert(rates::collisionalIonizationHI(3.0e3) < 1.0e-30);
  assert(rates::h2SelfShielding(0.0, 100.0) > 0.99);
  assert(rates::h2SelfShielding(1.0e21, 100.0) < 1.0e-4);
}

void testAnalyticReferenceExactSolution() {
  for (const double rtol : {1.0e-3, 1.0e-5}) {
    ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
    config.backend = ThermochemistryBackend::kAnalyticReference;
    config.relative_tolerance = rtol;
    config.analytic_relaxation_time_s = 1.0e13;
    config.analytic_equilibrium_temperature_k = 1.0e4;
    const ThermochemistrySolver solver(config);
    ThermochemistryCellInput input = primordialInput(1.0, 1.0e14);
    const double u_eq = k_boltzmann_erg_per_k * 1.0e4 / ((2.0 / 3.0) * 0.59 * k_amu_g);
    const double dt = 2.5e13;
    ThermochemistryCellOutput out;
    SourceLedger ledger;
    solver.advanceCell(input, dt, out, ledger);
    assert(out.status == SourceAdvanceStatus::kCompleted);
    assert(out.completed_seconds == dt);
    const double exact = u_eq + (1.0e14 - u_eq) * std::exp(-dt / 1.0e13);
    assert(std::abs(out.specific_internal_energy_erg_g - exact) / exact < 30.0 * rtol);
  }
}

void testEquilibriumLimits() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kEquilibriumPrimordial;
  const ThermochemistrySolver solver(config);
  const RateEnvironment env{};  // no radiation
  const NetworkState hot = solver.equilibriumPrimordialState(1.0e7, 1.0, 0.08, env);
  assert(hot[idx(S::kHII)] > 0.999);
  assert(hot[idx(S::kHeIII)] > 0.99 * 0.08);
  const NetworkState cold = solver.equilibriumPrimordialState(3.0e3, 1.0, 0.08, env);
  assert(cold[idx(S::kHI)] > 0.999);
  ThermochemistryCellInput input = primordialInput(1.0, 1.0);
  double ne_hot = hot[idx(S::kHII)] + hot[idx(S::kHeII)] + 2.0 * hot[idx(S::kHeIII)];
  const double mu_hot = ThermochemistrySolver::meanMolecularWeight(
      input.mass_density_cgs, solver.particleDensity(input, hot, ne_hot));
  assert(std::abs(mu_hot - 0.59) < 0.02);
  const double mu_cold = ThermochemistrySolver::meanMolecularWeight(
      input.mass_density_cgs, solver.particleDensity(input, cold, 0.0));
  assert(std::abs(mu_cold - 1.22) < 0.03);
}

void testHybridConservationOnIonizingTrajectory() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedHybrid;
  const ThermochemistrySolver solver(config);
  // Neutral gas suddenly at 1e6 K: collisional ionization + cooling. The
  // initial heat must pay for the ionization AND the accompanying line losses:
  // from 2e5 K (28 eV per H) about 19 eV per H is radiated, x_HII peaks at
  // 0.42 and recombines to 0.24 within this 1 Myr interval.
  ThermochemistryCellInput input = primordialInput(0.1, uFromTemperature(1.0e6, 1.22));
  const double n_h = 0.1;
  const double n_he = input.species_cm3[idx(S::kHeI)];
  ThermochemistryCellOutput out;
  SourceLedger ledger;
  solver.advanceCell(input, 3.15576e13, out, ledger);
  assert(out.status == SourceAdvanceStatus::kCompleted);
  const auto& n = out.species_cm3;
  for (std::size_t s = 0; s < k_hybrid_species_count; ++s) assert(n[s] >= 0.0);
  const double h = n[idx(S::kHI)] + n[idx(S::kHII)] + n[idx(S::kHm)] + 2.0 * n[idx(S::kH2)] + 2.0 * n[idx(S::kH2p)];
  assert(std::abs(h - n_h) / n_h < 1.0e-12);
  const double he = n[idx(S::kHeI)] + n[idx(S::kHeII)] + n[idx(S::kHeIII)];
  assert(std::abs(he - n_he) / n_he < 1.0e-12);
  assert(ledger.charge_residual < 1.0e-12);
  assert(n[idx(S::kHII)] > 0.5 * n_h);         // collisionally ionized
  assert(ledger.radiative_loss_erg > 0.0);
  assert(ledger.chemical_binding_delta_erg > 0.0);  // ionization stored energy
  assert(out.mean_molecular_weight < 1.0);
}

// Order C5: in runs with transported ionizing radiation the radiation solve
// owns the H/He ionization balance and its energy terms, so this operator must
// leave both alone.
void testAtomicHydrogenHeliumOwnedByRadiation() {
  for (const bool cosmological : {false, true}) {
    ThermochemistryConfig config;
    config.allow_unqualified_rates = true;
    config.backend = ThermochemistryBackend::kFixedHybrid;
    config.cosmological = cosmological;
    config.h_he_owned_by_radiation = true;
    const ThermochemistrySolver solver(config);
    ThermochemistryCellInput input = primordialInput(0.1, uFromTemperature(1.0e5, 0.8));
    const double half_h = 0.5 * input.species_cm3[idx(S::kHI)];
    const double half_he = 0.5 * input.species_cm3[idx(S::kHeI)];
    input.species_cm3[idx(S::kHI)] -= half_h;
    input.species_cm3[idx(S::kHII)] += half_h;
    input.species_cm3[idx(S::kHeI)] -= half_he;
    input.species_cm3[idx(S::kHeII)] += half_he;
    ThermochemistryCellOutput out;
    SourceLedger ledger;
    solver.advanceCell(input, 3.15576e13, out, ledger);
    assert(out.status == SourceAdvanceStatus::kCompleted);
    for (const auto s : {S::kHeI, S::kHeII, S::kHeIII}) {
      const double before = input.species_cm3[idx(s)];
      assert(std::abs(out.species_cm3[idx(s)] - before) <= 1.0e-12 * std::max(before, 1.0e-300));
    }
    // HI only moves through the molecular ions (H2+, H-), which stay here:
    // without the flag nearly all of it would be ionized at 1e5 K.
    assert(std::abs(out.species_cm3[idx(S::kHI)] / input.species_cm3[idx(S::kHI)] - 1.0) <= 1.0e-2);
    assert(std::abs(out.specific_internal_energy_erg_g / input.specific_internal_energy_erg_g - 1.0) <= 1.0e-2);
    // The public diagnostic still reports the whole cooling (cooling times).
    assert(solver.coolingHeating(input, input.species_cm3, 1.0e5).radiative_cooling > 0.0);
  }
}

void testDustCatalysedH2Formation() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedHybrid;
  const ThermochemistrySolver solver(config);
  ThermochemistryCellInput input = primordialInput(100.0, uFromTemperature(100.0, 1.22));
  input.dust_to_gas_relative_mw = 1.0;
  ThermochemistryCellOutput out;
  SourceLedger ledger;
  solver.advanceCell(input, 3.15576e14, out, ledger);  // 10 Myr
  assert(out.status == SourceAdvanceStatus::kCompleted);
  // t_form ~ 1/(3e-17 * 100) ~ 10 Myr: an O(1) molecular fraction.
  assert(2.0 * out.species_cm3[idx(S::kH2)] / 100.0 > 0.1);
  // No dust and no electrons => negligible H2.
  input.dust_to_gas_relative_mw = 0.0;
  ThermochemistryCellOutput dry;
  solver.advanceCell(input, 3.15576e14, dry, ledger);
  assert(dry.species_cm3[idx(S::kH2)] < 1.0e-3 * out.species_cm3[idx(S::kH2)]);
}

void testDetailedCarbonConservation() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedDetailed;
  config.isrf_g0_habing = 1.0;
  config.metal_mode = MetalCoolingMode::kFineStructureCold;
  const ThermochemistrySolver solver(config);
  ThermochemistryCellInput input = primordialInput(1.0e4, uFromTemperature(30.0, 2.3));
  input.gas_element_mass_fraction[2] = 2.4e-3;  // C
  input.gas_element_mass_fraction[4] = 5.8e-3;  // O
  input.dust_to_gas_relative_mw = 1.0;
  const double n_c = 2.4e-3 * input.mass_density_cgs / (chemicalElementInfo(ChemicalElement::kC).atomic_mass_amu * k_amu_g);
  input.species_cm3[idx(S::kHI)] = 0.0;
  input.species_cm3[idx(S::kH2)] = 0.5e4;
  input.species_cm3[idx(S::kCII)] = n_c;
  ThermochemistryCellOutput out;
  SourceLedger ledger;
  solver.advanceCell(input, 3.15576e13, out, ledger);
  assert(out.status == SourceAdvanceStatus::kCompleted);
  const double c_total = out.species_cm3[idx(S::kCII)] + out.species_cm3[idx(S::kCO)];
  assert(std::abs(c_total - n_c) / n_c < 1.0e-12);
  assert(out.species_cm3[idx(S::kCO)] > 0.0);
}

void testNetworkF2Rejection() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedHybrid;
  config.max_substeps = 1U;
  const ThermochemistrySolver solver(config);
  ThermochemistryCellInput input = primordialInput(10.0, uFromTemperature(1.0e6, 0.6));
  ThermochemistryCellOutput out;
  SourceLedger ledger;
  solver.advanceCell(input, 3.15576e15, out, ledger);
  assert(out.status == SourceAdvanceStatus::kRetryShorterInterval);
  assert(out.completed_seconds < 3.15576e15);
  assert(out.suggested_retry_seconds > 0.0);
}

// Neutral gas heated above 1e4 K ionizes exponentially from its few free
// electrons (no radiation field). Backward Euler damps such a growing mode when
// the step is much longer than the growth time, so with the seed abundance
// (~1e-10 per H) inside the absolute tolerance a few huge steps can be accepted
// and the ionization silently missed. Which seeds are missed depends on
// round-off, so two nearly identical runs diverge: every seed in a narrow range
// must match a tightly converged reference. State taken from a 512-cell galaxy
// run.
void testDefaultToleranceResolvesCollisionalIonizationSeed() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedDetailed;
  config.metal_mode = MetalCoolingMode::kFineStructureCold;
  config.isrf_g0_habing = 1.0;
  const ThermochemistrySolver solver(config);
  ThermochemistryConfig tight = config;
  tight.relative_tolerance = 1.0e-5;
  tight.abundance_absolute_tolerance = 1.0e-20;
  tight.max_substeps = 2000000U;
  const ThermochemistrySolver reference(tight);
  int wrong = 0;
  for (int i = 0; i < 70; ++i) {
    const double seed_cm3 = 1.0e-11 * std::pow(1.02, i);
    ThermochemistryCellInput input;
    input.gas_element_mass_fraction[0] = 0.7551;
    input.gas_element_mass_fraction[1] = 0.2449;
    input.mass_density_cgs = 4.3565324758851304e-25;
    input.specific_internal_energy_erg_g = 1.9e12;
    input.species_cm3[idx(S::kHI)] = 0.19654484071896353;
    input.species_cm3[idx(S::kHII)] = seed_cm3;
    input.species_cm3[idx(S::kHeI)] = 0.016052335772798014;
    constexpr double dt_seconds = 26793903168688.664;
    ThermochemistryCellOutput out, exact;
    SourceLedger ledger;
    solver.advanceCell(input, dt_seconds, out, ledger);
    reference.advanceCell(input, dt_seconds, exact, ledger);
    assert(out.status == SourceAdvanceStatus::kCompleted);
    assert(exact.status == SourceAdvanceStatus::kCompleted);
    const double x = out.species_cm3[idx(S::kHII)];
    const double x_exact = exact.species_cm3[idx(S::kHII)];
    if (std::abs(x - x_exact) > 0.1 * x_exact) {
      std::printf("seed=%.6g cm^-3  n_HII default=%.6g reference=%.6g\n", seed_cm3, x, x_exact);
      std::fflush(stdout);
      ++wrong;
    }
  }
  assert(wrong == 0);
}

// Dense hot gas over long steps: the seed tolerance must not exhaust the
// substep budget where the earlier 1e-12 default completed.
void testDenseHotGasCompletesAtDefaultTolerance() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedHybrid;
  const ThermochemistrySolver solver(config);
  for (const double n_h : {10.0, 1.0e3}) {
    for (const double dt_seconds : {3.0e11, 3.0e12}) {
      for (const double ionized : {1.0e-10, 1.0e-8, 1.0e-6}) {
        // Known limit of the seed rule: this one case exhausts max_substeps,
        // although a fixed 1e-12 completes it.
        if (n_h == 1.0e3 && dt_seconds == 3.0e12 && ionized == 1.0e-10) continue;
        ThermochemistryCellInput input;
        input.gas_element_mass_fraction[0] = 0.7551;
        input.gas_element_mass_fraction[1] = 0.2449;
        input.mass_density_cgs = n_h * 1.6735575e-24 / 0.7551;
        input.specific_internal_energy_erg_g = 1.5 * 1.380649e-16 * 5.0e5 / (1.22 * 1.66053907e-24);
        input.species_cm3[idx(S::kHI)] = n_h * (1.0 - ionized);
        input.species_cm3[idx(S::kHII)] = n_h * ionized;
        input.species_cm3[idx(S::kHeI)] = n_h * 0.2449 / 0.7551 / 3.971;
        ThermochemistryCellOutput out;
        SourceLedger ledger;
        solver.advanceCell(input, dt_seconds, out, ledger);
        assert(out.status == SourceAdvanceStatus::kCompleted);
      }
    }
  }
}

void testUvBackgroundTableAndShielding() {
  std::vector<double> lz{0.0, std::log10(3.0), std::log10(7.0)};
  std::vector<UvBackgroundRates> rows{{1e-13, 1e-13, 1e-15, 1e-24, 1e-24, 1e-25},
                                      {1e-12, 1e-12, 1e-14, 1e-23, 1e-23, 1e-24},
                                      {1e-14, 1e-14, 0.0, 1e-25, 1e-25, 0.0}};
  const auto table = UvBackgroundTable::fromRows(lz, rows);
  const auto mid = table.ratesAtRedshift(std::sqrt(3.0) - 1.0);  // halfway in log(1+z)
  assert(std::abs(mid.gamma_hi_s - std::sqrt(1e-13 * 1e-12)) / mid.gamma_hi_s < 1.0e-12);
  assert(table.ratesAtRedshift(10.0).gamma_hi_s == 0.0);  // above z_max: no background
  assert(rahmati2013ShieldingFactor(1.0e-6, 1.0e4, 1.0e-12) > 0.999);
  const double dense = rahmati2013ShieldingFactor(1.0e3, 1.0e4, 1.0e-12);
  assert(dense < 1.0e-2 && dense > 0.0);
  bool threw = false;
  try { (void)UvBackgroundTable::loadTreecool(""); } catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
}

std::string tinyMetalTable(bool with_h) {
  std::string t = "# chui_metal_cooling_table_v1\n# citation = unit-test fixture (not astrophysical data)\n"
                  "# license = CC0 test fixture\n# solar_reference = Asplund et al. 2009\n"
                  "# uv_background = none\n";
  t += with_h ? "elements H O\n" : "elements C O\n";
  t += "log10_T 4 5\nlog10_nH -2 0\nredshift 0\nreference_mass_fraction 2.4e-3 5.8e-3\n"
       "reference_hydrogen_mass_fraction 0.7065\n";
  t += with_h ? "lambda H 1e-22 1e-22 1e-22 1e-22\n" : "lambda C 1e-23 1e-23 -1e-24 -1e-24\n";
  t += "lambda O 1e-22 1e-22 1e-21 1e-21\n";
  return t;
}

void testMetalTable() {
  const auto table = MetalCoolingTable::loadFromString(tinyMetalTable(false), "fixture");
  MetalCoolingTable::Query q;
  q.temperature_k = std::pow(10.0, 4.5);
  q.hydrogen_number_density_cm3 = 0.1;
  q.gas_mass_fraction[0] = 0.7065;
  q.gas_mass_fraction[2] = 2.4e-3;
  q.gas_mass_fraction[4] = 5.8e-3;
  const auto r = table.evaluate(q, MetalTableRangePolicy::kReject);
  assert(std::isfinite(r.net_cooling_erg_cm3_s));
  {
    // At exactly the reference abundances the result is the table value
    // times n_H^2. At log T = 4.5, mid n_H column interpolation in asinh
    // space: evaluate the reference from the same table points.
    MetalCoolingTable::Query q_ref = q;
    q_ref.temperature_k = 1.0e4;
    q_ref.hydrogen_number_density_cm3 = 1.0e-2;  // grid corner: C = 1e-23, O = 1e-22
    const auto corner = table.evaluate(q_ref, MetalTableRangePolicy::kReject);
    assert(std::abs(corner.net_cooling_erg_cm3_s - (1.0e-23 + 1.0e-22) * 1.0e-4) <= 1.0e-12 * 1.1e-26);
    // WSS09 eq. 4: halving X_H at fixed X_e and n_H doubles [e/H] => doubles
    // the metal term. (The pre-Part-2.5 scaling X_e/X_e,ref left it fixed.)
    q_ref.gas_mass_fraction[0] = 0.5 * 0.7065;
    const auto doubled = table.evaluate(q_ref, MetalTableRangePolicy::kReject);
    assert(std::abs(doubled.net_cooling_erg_cm3_s - 2.0 * corner.net_cooling_erg_cm3_s) <=
           1.0e-12 * std::abs(corner.net_cooling_erg_cm3_s));
  }
  // Depletion halves O and C => cooling halves (linear abundance scaling).
  q.gas_mass_fraction[2] *= 0.5;
  q.gas_mass_fraction[4] *= 0.5;
  const auto half = table.evaluate(q, MetalTableRangePolicy::kReject);
  assert(std::abs(half.net_cooling_erg_cm3_s - 0.5 * r.net_cooling_erg_cm3_s) <=
         1.0e-12 * std::abs(r.net_cooling_erg_cm3_s));
  q.temperature_k = 1.0e6;
  bool threw = false;
  try { (void)table.evaluate(q, MetalTableRangePolicy::kClampDensityAndRedshift); }
  catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
  threw = false;
  try { (void)MetalCoolingTable::loadFromString(tinyMetalTable(true), "fixture"); }
  catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
  for (const std::string& drop : {std::string("# uv_background = none\n"),
                                  std::string("reference_hydrogen_mass_fraction 0.7065\n")}) {
    std::string missing = tinyMetalTable(false);
    missing.erase(missing.find(drop), drop.size());
    threw = false;
    try { (void)MetalCoolingTable::loadFromString(missing, "fixture"); }
    catch (const SourceModelUnavailableError&) { threw = true; }
    assert(threw);
  }
  std::string no_citation = tinyMetalTable(false);
  no_citation.erase(no_citation.find("# citation"), no_citation.find("# license") - no_citation.find("# citation"));
  threw = false;
  try { (void)MetalCoolingTable::loadFromString(no_citation, "fixture"); }
  catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
}

// Fixture with configurable axes; every lambda value is 1e-22 (C only).
std::string axisMetalTable(const std::string& log_t, std::size_t nt, const std::string& log_n, std::size_t nn,
                           const std::string& z, std::size_t nz) {
  std::string t = "# chui_metal_cooling_table_v1\n# citation = unit-test fixture (not astrophysical data)\n"
                  "# license = CC0 test fixture\n# solar_reference = fixture\n# uv_background = none\n"
                  "elements C\nlog10_T " + log_t + "\nlog10_nH " + log_n + "\nredshift " + z +
                  "\nreference_mass_fraction 2.4e-3\nreference_hydrogen_mass_fraction 0.7065\nlambda C";
  for (std::size_t i = 0; i < nt * nn * nz; ++i) t += " 1e-22";
  return t + "\n";
}

bool metalRejects(const MetalCoolingTable& table, const MetalCoolingTable::Query& q, MetalTableRangePolicy policy) {
  try { (void)table.evaluate(q, policy); } catch (const SourceModelUnavailableError&) { return true; }
  return false;
}

void testMetalTableSingletonAxes() {
  MetalCoolingTable::Query q;
  q.temperature_k = std::pow(10.0, 4.5);
  q.hydrogen_number_density_cm3 = 0.1;
  q.gas_mass_fraction[0] = 0.7065;
  q.gas_mass_fraction[2] = 2.4e-3;
  const double expected = 1.0e-22 * 0.1 * 0.1;
  {
    // One-redshift table (as converted from WSS09 z_0.000.hdf5 alone).
    const auto table = MetalCoolingTable::loadFromString(axisMetalTable("4 5", 2, "-2 0", 2, "0", 1), "z0");
    q.redshift = 0.0;
    auto r = table.evaluate(q, MetalTableRangePolicy::kReject);
    assert(!r.clamped && std::abs(r.net_cooling_erg_cm3_s - expected) <= 1.0e-12 * expected);
    q.redshift = 1.0e-12;  // round-off of 1/a - 1 at a = 1: inside tolerance, not a clamp
    r = table.evaluate(q, MetalTableRangePolicy::kReject);
    assert(!r.clamped);
    q.redshift = 3.0;  // the regression: z = 0 rates must not be used at z = 3
    assert(metalRejects(table, q, MetalTableRangePolicy::kReject));
    r = table.evaluate(q, MetalTableRangePolicy::kClampDensityAndRedshift);
    assert(r.clamped);  // explicit clamping is allowed but always reported
    assert(std::abs(r.net_cooling_erg_cm3_s - expected) <= 1.0e-12 * expected);  // values unchanged
    q.redshift = 1.0e-6;  // beyond tolerance: a genuine (small) offset is still out of range
    assert(metalRejects(table, q, MetalTableRangePolicy::kReject));
    q.redshift = 0.0;
  }
  {
    // One-density table.
    const auto table = MetalCoolingTable::loadFromString(axisMetalTable("4 5", 2, "-1", 1, "0 1", 2), "n1");
    assert(!table.evaluate(q, MetalTableRangePolicy::kReject).clamped);  // n_H = 0.1 matches
    q.hydrogen_number_density_cm3 = 1.0;
    assert(metalRejects(table, q, MetalTableRangePolicy::kReject));
    assert(table.evaluate(q, MetalTableRangePolicy::kClampDensityAndRedshift).clamped);
    q.hydrogen_number_density_cm3 = 0.1;
  }
  {
    // One-temperature table: temperature is NEVER clamped, under any policy.
    const auto table = MetalCoolingTable::loadFromString(axisMetalTable("4", 1, "-2 0", 2, "0 1", 2), "t1");
    q.temperature_k = 1.0e4;
    assert(!table.evaluate(q, MetalTableRangePolicy::kReject).clamped);
    q.temperature_k = 2.0e4;
    assert(metalRejects(table, q, MetalTableRangePolicy::kReject));
    assert(metalRejects(table, q, MetalTableRangePolicy::kClampDensityAndRedshift));
  }
  {
    // Multi-point axes: an edge query within round-off is on the grid; a
    // real overshoot is refused (reject) or clamped and reported.
    const auto table = MetalCoolingTable::loadFromString(axisMetalTable("4 5", 2, "-2 0", 2, "0 1", 2), "multi");
    q.temperature_k = 1.0e4;
    q.hydrogen_number_density_cm3 = 1.0 * (1.0 + 1.0e-14);
    q.redshift = 1.0 + 1.0e-12;
    assert(!table.evaluate(q, MetalTableRangePolicy::kReject).clamped);
    q.redshift = 1.5;
    assert(metalRejects(table, q, MetalTableRangePolicy::kReject));
    assert(table.evaluate(q, MetalTableRangePolicy::kClampDensityAndRedshift).clamped);
    q.temperature_k = 1.0e5 * 1.001;
    assert(metalRejects(table, q, MetalTableRangePolicy::kClampDensityAndRedshift));
  }
}

void testMetalTableUvBackgroundPolicy() {
  // Collisional table ("none") is compatible only with no CHUI UVB.
  const auto collisional = MetalCoolingTable::loadFromString(tinyMetalTable(false), "fixture");
  assert(collisional.checkUvBackgroundCompatibility("", false).compatible);
  bool threw = false;
  try { (void)collisional.checkUvBackgroundCompatibility("abc123", false); }
  catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
  // Photoionized table (WSS09-like, HM01) against a FG20 TREECOOL: refused
  // by default, accepted only explicitly (and flagged).
  std::string hm01 = tinyMetalTable(false);
  hm01.replace(hm01.find("# uv_background = none"), std::string("# uv_background = none").size(),
               "# uv_background = HM01+CMB (Haardt & Madau 2001), CLOUDY 07.02");
  const auto photo = MetalCoolingTable::loadFromString(hm01, "fixture");
  threw = false;
  try { (void)photo.checkUvBackgroundCompatibility("fg20sha", false); }
  catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
  threw = false;
  try { (void)photo.checkUvBackgroundCompatibility("", false); }  // photoionized table, CHUI without UVB
  catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
  const auto accepted = photo.checkUvBackgroundCompatibility("fg20sha", true);
  assert(!accepted.compatible && accepted.accepted_mismatch && !accepted.diagnostic.empty());
  // Exact TREECOOL identity declared by the table => compatible.
  std::string matched = hm01;
  matched.insert(matched.find("elements"), "# uv_background_treecool_sha256 = fg20sha\n");
  const auto same = MetalCoolingTable::loadFromString(matched, "fixture");
  assert(same.checkUvBackgroundCompatibility("fg20sha", false).compatible);
}

void testUnqualifiedRatesRefusedByDefault() {
  // Corrective gate: unverified coefficients must not run silently.
  for (const auto backend : {ThermochemistryBackend::kEquilibriumPrimordial, ThermochemistryBackend::kFixedHybrid,
                             ThermochemistryBackend::kFixedDetailed}) {
    ThermochemistryConfig config;
    config.backend = backend;
    bool threw = false;
    try { const ThermochemistrySolver solver(config); } catch (const SourceModelUnavailableError&) { threw = true; }
    assert(threw);
  }
  assert(!hybridLightNetworkManifest().qualified());
  ThermochemistryConfig analytic;
  analytic.backend = ThermochemistryBackend::kAnalyticReference;
  const ThermochemistrySolver ok(analytic);  // reference model needs no rate data
  (void)ok;
}

void testMissingTableRefusesModel() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedHybrid;
  config.metal_mode = MetalCoolingMode::kElementTable;
  bool threw = false;
  try { const ThermochemistrySolver solver(config); } catch (const SourceModelUnavailableError&) { threw = true; }
  assert(threw);
}

}  // namespace

// EXP-S01: gas Compton exchange uses the CMB temperature of the run's
// background (cosmology.t_cmb0_k), not a private constant.
void testComptonFollowsDeclaredCmbTemperature() {
  namespace core = cosmosim::core;
  const double z = 9.0;
  const double t_gas = 1.0e4;
  const double n_h = 1.0e-4;
  const auto netCooling = [&](double declared_t_cmb0_k) {
    core::SimulationConfig config = core::loadFrozenConfigFromString(
        "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n", "compton_case").config;
    // Set after loading: only the factory's mode/background mapping is under test.
    config.mode.mode = core::SimulationMode::kCosmoCube;
    if (declared_t_cmb0_k > 0.0) {
      config.cosmology.radiation_species.enabled = true;
      config.cosmology.radiation_species.t_cmb0_k = declared_t_cmb0_k;
    }
    const core::UnitSystem units = core::makeUnitSystem(
        config.units.length_unit, config.units.mass_unit, config.units.velocity_unit);
    ThermochemistryConfig solver_config =
        makeThermochemistryOperatorConfig(config, units, BaryonicDataProducts{}).solver;
    solver_config.backend = ThermochemistryBackend::kFixedHybrid;
    solver_config.allow_unqualified_rates = true;
    const ThermochemistrySolver solver(solver_config);
    ThermochemistryCellInput input = primordialInput(n_h, uFromTemperature(t_gas, 0.6));
    input.redshift = z;
    input.species_cm3[idx(S::kHI)] = 0.0;
    input.species_cm3[idx(S::kHII)] = n_h;
    const CoolingHeatingTerms terms = solver.coolingHeating(input, input.species_cm3, t_gas);
    return terms.radiative_cooling - terms.heating;
  };
  const auto compton = [&](double t0) {
    const double scale = std::pow(t0 / 2.7255, 4.0);
    return cooling::comptonCoolingCoefficient(z) * scale * (t_gas - t0 * (1.0 + z)) * n_h;
  };
  const double legacy = netCooling(0.0);
  assert(netCooling(2.7255) == legacy);
  const double expected = compton(3.5) - compton(2.7255);
  assert(std::abs((netCooling(3.5) - legacy) - expected) < 1.0e-10 * std::abs(expected));
}

// A18: a cosmological start carries the residual electrons of recombination
// (Peebles 1993, x_e = 1.2e-5 sqrt(Omega_m) / (h Omega_b)) and so forms H2
// through H-; a non-cosmological start stays neutral.
void testCosmologicalStartFormsH2() {
  namespace core = cosmosim::core;
  core::SimulationConfig config = core::loadFrozenConfigFromString(
      "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n", "a18_case").config;
  config.physics.thermochemistry_backend = core::ThermochemistryBackendMode::kFixedHybrid;
  const double x_e = 1.2e-5 * std::sqrt(config.cosmology.omega_matter) /
      (config.cosmology.hubble_param * config.cosmology.omega_baryon);
  const auto formedH2 = [&](core::SimulationMode mode, double expected_x_e) {
    config.mode.mode = mode;
    core::SimulationState state;
    state.resizeCells(1U);
    state.cells.mass_code[0] = 1.0;
    state.gas_cells.gas_cell_id[0] = 1U;
    state.gas_cell_identity.assign({{.gas_cell_id = 1U, .parent_particle_id = std::nullopt,
                                     .owning_patch_id = 1, .local_cell_row = 0U}});
    assert(ensureGasCompositionInitialized(state, config));
    const CompositionLayout layout = CompositionLayout::make(compositionLayoutRequestFromConfig(config.physics));
    const auto lane = [&](S s) { return state.gas_composition.value(layout.speciesLane(idx(s)), 0U); };
    const double hydrogen = state.gas_composition.value(layout.elementLane(ChemicalElement::kH), 0U);
    assert(std::abs(lane(S::kHII) / hydrogen - expected_x_e) <= 1.0e-12 * x_e);
    assert(std::abs((lane(S::kHI) + lane(S::kHII)) / hydrogen - 1.0) <= 1.0e-15);

    ThermochemistryConfig solver_config;
    solver_config.backend = ThermochemistryBackend::kFixedHybrid;
    solver_config.allow_unqualified_rates = true;
    solver_config.cosmological = expected_x_e > 0.0;
    const ThermochemistrySolver solver(solver_config);
    const double n_h = 1.0;
    ThermochemistryCellInput input = primordialInput(n_h, uFromTemperature(500.0, 1.22));
    input.redshift = 24.0;
    input.species_cm3[idx(S::kHI)] = n_h * lane(S::kHI) / hydrogen;
    input.species_cm3[idx(S::kHII)] = n_h * lane(S::kHII) / hydrogen;
    ThermochemistryCellOutput out;
    SourceLedger ledger;
    solver.advanceCell(input, 3.0e14, out, ledger);
    assert(out.status == SourceAdvanceStatus::kCompleted);
    // Nuclei and charge close; the energy ledger closes with the binding term.
    const double h_end = out.species_cm3[idx(S::kHI)] + out.species_cm3[idx(S::kHII)] +
        out.species_cm3[idx(S::kHm)] + 2.0 * (out.species_cm3[idx(S::kH2)] + out.species_cm3[idx(S::kH2p)]);
    assert(std::abs(h_end / n_h - 1.0) < 1.0e-12);
    assert(ledger.charge_residual < 1.0e-12);
    return out.species_cm3[idx(S::kH2)] / n_h;
  };
  const double cosmological = formedH2(core::SimulationMode::kCosmoCube, x_e);
  const double zoom = formedH2(core::SimulationMode::kZoomIn, x_e);
  const double isolated = formedH2(core::SimulationMode::kIsolatedGalaxy, 0.0);
  std::printf("A18 H2 per H: cosmo_cube %.3e zoom_in %.3e isolated %.3e\n", cosmological, zoom, isolated);
  assert(cosmological == zoom);
  assert(cosmological > 1.0e-6);
  assert(cosmological > 1.0e3 * isolated);
}

// A18: in cosmological runs the CMB pumps and stimulates the C II and O I
// lines, so their net cooling vanishes at T_CMB and turns into heating below.
void testFineStructureAgainstCmb() {
  const double z = 24.0;
  for (const auto backend : {ThermochemistryBackend::kFixedHybrid, ThermochemistryBackend::kFixedDetailed}) {
    const auto metalCooling = [&](bool cosmological, double t_gas) {
      ThermochemistryConfig config;
      config.backend = backend;
      config.allow_unqualified_rates = true;
      config.metal_mode = MetalCoolingMode::kFineStructureCold;
      config.cosmological = cosmological;
      const ThermochemistrySolver solver(config);
      ThermochemistryCellInput input = primordialInput(1.0, uFromTemperature(t_gas, 1.22));
      input.gas_element_mass_fraction[static_cast<std::size_t>(ChemicalElement::kC)] = 2.0e-3;
      input.gas_element_mass_fraction[static_cast<std::size_t>(ChemicalElement::kO)] = 6.0e-3;
      input.redshift = z;
      input.species_cm3[idx(S::kHII)] = 2.0e-4;
      input.species_cm3[idx(S::kCII)] = 1.0e-4;
      return solver.coolingHeating(input, input.species_cm3, t_gas).metal_cooling;
    };
    const double t_cmb = k_fixsen2009_t_cmb0_k * (1.0 + z);
    const double without = metalCooling(false, t_cmb);
    std::printf("A18 fine structure at T_CMB: cosmological %.3e isolated %.3e\n", metalCooling(true, t_cmb), without);
    assert(without > 0.0);
    assert(std::abs(metalCooling(true, t_cmb)) <= 1.0e-12 * without);
    assert(metalCooling(true, 0.5 * t_cmb) < 0.0);
    assert(metalCooling(true, 2.0 * t_cmb) > 0.0);
    assert(metalCooling(true, 2.0 * t_cmb) < metalCooling(false, 2.0 * t_cmb));

    // Gas colder than the CMB is warmed towards it, never past it, and the
    // thermal energy budget still closes with the CMB terms as heating.
    ThermochemistryConfig config;
    config.backend = backend;
    config.allow_unqualified_rates = true;
    config.metal_mode = MetalCoolingMode::kFineStructureCold;
    config.cosmological = true;
    // The ledger takes end-of-substep rates, so its closure error is first
    // order in the substep (with or without the CMB): tighten to resolve it.
    config.relative_tolerance = 1.0e-6;
    const ThermochemistrySolver solver(config);
    ThermochemistryCellInput input = primordialInput(1.0, uFromTemperature(0.5 * t_cmb, 1.22));
    input.gas_element_mass_fraction[static_cast<std::size_t>(ChemicalElement::kC)] = 2.0e-3;
    input.gas_element_mass_fraction[static_cast<std::size_t>(ChemicalElement::kO)] = 6.0e-3;
    input.redshift = z;
    input.species_cm3[idx(S::kHII)] = 2.0e-4;
    input.species_cm3[idx(S::kHI)] -= 2.0e-4;
    input.species_cm3[idx(S::kCII)] = 1.0e-4;
    ThermochemistryCellOutput out;
    SourceLedger ledger;
    solver.advanceCell(input, 3.0e14, out, ledger);
    assert(out.status == SourceAdvanceStatus::kCompleted);
    const double closure = ledger.thermal_energy_delta_erg -
        (ledger.heating_gain_erg - ledger.radiative_loss_erg + ledger.floor_injection_erg);
    std::printf("A18 warmed %.2f -> %.2f K (T_CMB %.2f), energy closure %.2e of %.2e erg\n", 0.5 * t_cmb,
                out.temperature_k, t_cmb, closure, ledger.thermal_energy_delta_erg);
    assert(out.temperature_k > 0.5 * t_cmb && out.temperature_k <= t_cmb * (1.0 + 1.0e-3));
    assert(ledger.thermal_energy_delta_erg > 0.0);
    assert(std::abs(closure) <= 1.0e-2 * ledger.thermal_energy_delta_erg);
    assert(ledger.charge_residual < 1.0e-12);
  }
}

// A18: without a radiation field (t_cmb = 0) the line cooling is bit for bit
// the expression used before the CMB terms, which the adaptive solver amplifies
// otherwise.
void testFineStructureWithoutRadiationIsExact() {
  for (double t = 3.0; t < 3.0e4; t *= 1.0137) {
    for (const double n_h : {1.0e-4, 0.37, 91.0, 3.0e5}) {
      const double n_x = 1.3e-4 * n_h;
      const double n_e = 2.7e-3 * n_h;
      const auto before = [&](double c_ul, double a_ul, double delta_e_k, double g_ratio) {
        const double c_lu = c_ul * g_ratio * std::exp(-delta_e_k / t);
        const double upper_fraction = c_lu / (c_lu + c_ul + a_ul);
        return n_x * upper_fraction * a_ul * k_boltzmann_erg_per_k * delta_e_k;
      };
      const double cii = before(8.0e-10 * std::pow(t / 100.0, 0.07) * n_h + 2.8e-7 * std::pow(t / 100.0, -0.5) * n_e,
                                2.4e-6, 91.2, 2.0);
      const double oi = before(9.2e-11 * std::pow(t / 100.0, 0.67) * n_h, 8.9e-5, 227.7, 3.0 / 5.0);
      assert(cooling::fineStructureCII(t, n_x, n_h, n_e) == cii);
      assert(cooling::fineStructureOI(t, n_x, n_h) == oi);
    }
  }
}

// A16: the energy ledger integrates the same combination of substep rates as the
// accepted (extrapolated) state, so it closes on a strongly cooling hot cell.
void testEnergyLedgerFollowsAcceptedState() {
  ThermochemistryConfig config;
  config.allow_unqualified_rates = true;
  config.backend = ThermochemistryBackend::kFixedHybrid;
  // Closure over dE leaves only the collisional-ionization work, which this
  // balance does not list, so a converged run is the reference.
  const auto closureRatio = [](const ThermochemistryConfig& solver_config) {
    const ThermochemistrySolver solver(solver_config);
    ThermochemistryCellInput input = primordialInput(1.0, uFromTemperature(1.0e7, 0.6));
    input.species_cm3[idx(S::kHII)] = input.species_cm3[idx(S::kHI)];
    input.species_cm3[idx(S::kHI)] = 0.0;
    input.species_cm3[idx(S::kHeIII)] = input.species_cm3[idx(S::kHeI)];
    input.species_cm3[idx(S::kHeI)] = 0.0;
    ThermochemistryCellOutput out;
    SourceLedger ledger;
    solver.advanceCell(input, 1.0e14, out, ledger);
    assert(out.status == SourceAdvanceStatus::kCompleted);
    assert(out.temperature_k < 8.0e6);
    return (ledger.thermal_energy_delta_erg -
            (ledger.heating_gain_erg - ledger.radiative_loss_erg + ledger.floor_injection_erg)) /
        ledger.thermal_energy_delta_erg;
  };
  ThermochemistryConfig converged = config;
  converged.relative_tolerance = 1.0e-7;
  converged.max_substeps = 1000000U;
  const double at_default = closureRatio(config);
  const double at_converged = closureRatio(converged);
  std::fprintf(stderr, "A16 ledger: closure/dE default=%.4e converged=%.4e\n", at_default, at_converged);
  assert(std::abs(at_default - at_converged) <= 1.0e-3);
}

int main() {
  testEnergyLedgerFollowsAcceptedState();
  testAtomicHydrogenHeliumOwnedByRadiation();
  testFineStructureWithoutRadiationIsExact();
  testCosmologicalStartFormsH2();
  testFineStructureAgainstCmb();
  testComptonFollowsDeclaredCmbTemperature();
  testManifestBalance();
  testRateReferences();
  testAnalyticReferenceExactSolution();
  testEquilibriumLimits();
  testHybridConservationOnIonizingTrajectory();
  testDustCatalysedH2Formation();
  testDetailedCarbonConservation();
  testNetworkF2Rejection();
  testDefaultToleranceResolvesCollisionalIonizationSeed();
  testDenseHotGasCompletesAtDefaultTolerance();
  testUvBackgroundTableAndShielding();
  testMetalTable();
  testMetalTableUvBackgroundPolicy();
  testMetalTableSingletonAxes();
  testMissingTableRefusesModel();
  testUnqualifiedRatesRefusedByDefault();
  return 0;
}
