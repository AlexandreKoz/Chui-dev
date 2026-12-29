#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "cosmosim/physics/baryon_composition.hpp"

namespace cosmosim::physics {

// ---------------------------------------------------------------------------
// CHUI Part 2 thermochemical network manifest.
//
// Representation
// --------------
// A network state is a vector of NUMBER DENSITIES n_i [cm^-3, proper] over
// the stored species (ChemicalSpecies order). Free electrons are derived by
// charge neutrality, n_e = sum_i q_i n_i (>= 0 enforced by the solver), and
// neutral atomic oxygen in the detailed network is derived as
// n_O = n_O,gas - n_CO. Every reaction carries an explicit net stoichiometric
// change over 12 slots: the stored species, the electron and implicit atomic
// oxygen. validateNetworkManifest() proves for every reaction that the net
// change conserves H, He, C, O nuclei and electric charge exactly (integer
// arithmetic), so the stiff solver conserves them to round-off (backward
// Euler preserves linear invariants of the RHS).
//
// Rate provenance labels
// ----------------------
// Every rate cites its publication and carries a RateVerification status.
// Part 2.5 (scientific provenance pass) checked each coefficient against the
// cited text; the per-rate record (equation/table number, coefficients,
// units, validity range, assumptions, independent reference values) is
// docs/chemistry_rate_provenance.md. Where a channel is not implemented it is
// NAMED in `omitted_channels` — the network does not claim it. Numerical
// validation of the network remains NOT RUN — USER-RESERVED.
// ---------------------------------------------------------------------------

inline constexpr std::size_t k_network_slot_count = k_chemical_species_count + 2U;
inline constexpr std::size_t k_slot_electron = k_chemical_species_count;      // 10
inline constexpr std::size_t k_slot_atomic_oxygen = k_chemical_species_count + 1U;  // 11

enum class ThermochemistryBackend : std::uint8_t {
  // Pre-Part-2 in-solver cooling source (legacy analytic reference law),
  // kept for configuration compatibility; F2-safe integrator.
  kLegacyCooling = 0,
  // REFERENCE ONLY: Newtonian relaxation du/dt = -(u - u_eq)/t_relax + H_0,
  // closed-form solution, for numerical verification.
  kAnalyticReference = 1,
  // Ionization-equilibrium H/He closure (KWH96 method), equilibrium cooling.
  kEquilibriumPrimordial = 2,
  // Non-equilibrium H, H+, H-, H2, H2+, He, He+, He++ network + metal cooling.
  kFixedHybrid = 3,
  // Hybrid + reduced cold C+/CO network (Nelson & Langer 1997 type).
  kFixedDetailed = 4,
};

[[nodiscard]] std::string_view thermochemistryBackendLabel(ThermochemistryBackend backend) noexcept;
[[nodiscard]] ThermochemistryBackend thermochemistryBackendFromLabel(std::string_view label);

// Present CMB temperature [K] (Fixsen 2009), used only when the run declares no
// CMB background (cosmology.radiation_background = none).
inline constexpr double k_fixsen2009_t_cmb0_k = 2.7255;

// Physical environment of one rate evaluation (proper cgs units).
struct RateEnvironment {
  double temperature_k = 1.0e4;
  double hydrogen_nuclei_cm3 = 1.0;       // n_H (all chemical forms)
  double helium_nuclei_cm3 = 0.0;         // n_He (all forms; GA08 eq. 14 critical density)
  double oxygen_gas_nuclei_cm3 = 0.0;     // gas-phase O nuclei (after depletion)
  double carbon_gas_nuclei_cm3 = 0.0;     // gas-phase C nuclei (after depletion)
  // Shielded photo-rates [s^-1] and photoheating per photoionization [erg].
  double gamma_hi_s = 0.0;
  double gamma_hei_s = 0.0;
  double gamma_heii_s = 0.0;
  double heat_hi_erg_s = 0.0;   // eps_HI = q_HI (erg s^-1 per HI atom)
  double heat_hei_erg_s = 0.0;
  double heat_heii_erg_s = 0.0;
  // FUV interstellar radiation field, Habing units (G0 = 1: 1.6e-3 erg cm^-2 s^-1).
  double g0_habing = 0.0;
  double visual_extinction_mag = 0.0;
  double h2_column_cm2 = 0.0;
  // Dust-to-gas ratio relative to the Milky Way value (0.01).
  double dust_to_gas_relative_mw = 0.0;
  double redshift = 0.0;
  double t_cmb0_k = k_fixsen2009_t_cmb0_k;  // T_CMB(z) = t_cmb0_k (1+z)
  // Order C5: runs with transported radiation use case B (on-the-spot)
  // recombination rates and cooling (Hui & Gnedin 1997) in cooling::primordial.
  bool case_b_recombination = false;
  // False: cooling::primordial leaves out the atomic H/He terms (and Compton),
  // which the radiation solve accounts for; H2 terms remain.
  bool atomic_h_he_terms = true;
};

using NetworkState = std::array<double, k_chemical_species_count>;

// Rate function: returns the volumetric reaction rate R [cm^-3 s^-1].
using ReactionRateFunction = double (*)(const RateEnvironment&, const NetworkState&, double n_e);

// Verification status of a coefficient against its publication.
// kUnverifiedTranscription: the primary publication was not accessible and no
// independent compilation was checked; the backend is UNQUALIFIED.
// kDerivedFromConstants: computed from CODATA physical constants only.
// kVerifiedAgainstSource: coefficients, units and validity range checked
// against the cited PRIMARY text (Part 2.5; recorded with equation/table
// numbers in docs/chemistry_rate_provenance.md).
// kVerifiedAgainstSecondarySource: the primary was not accessible; the
// coefficients were checked against a peer-reviewed compilation that
// reproduces them (named in the provenance string). Treated as NOT qualified.
// A manifest is qualified() only if every reaction and cooling channel is
// kVerifiedAgainstSource or kDerivedFromConstants. Even then the thermo-
// chemistry backends stay behind physics.thermochemistry_allow_unqualified_
// rates until the owner's numerical validation (USER-RESERVED) is recorded.
enum class RateVerification : std::uint8_t {
  kUnverifiedTranscription = 0,
  kDerivedFromConstants = 1,
  kVerifiedAgainstSource = 2,
  kVerifiedAgainstSecondarySource = 3,
};
[[nodiscard]] constexpr bool rateVerificationQualifies(RateVerification v) noexcept {
  return v == RateVerification::kVerifiedAgainstSource || v == RateVerification::kDerivedFromConstants;
}
[[nodiscard]] std::string_view rateVerificationLabel(RateVerification v) noexcept;

// One cooling/heating channel of a backend with its own provenance status.
struct CoolingChannelRecord {
  std::string_view id;
  std::string_view description;
  std::string_view provenance;
  RateVerification verification = RateVerification::kUnverifiedTranscription;
};

struct ReactionDefinition {
  std::string_view id;
  std::string_view equation;
  std::string_view provenance;
  // Net change per reaction event over k_network_slot_count slots.
  std::array<std::int8_t, k_network_slot_count> net_change{};
  ReactionRateFunction rate = nullptr;
  double valid_temperature_min_k = 1.0;
  double valid_temperature_max_k = 1.0e9;
  RateVerification verification = RateVerification::kUnverifiedTranscription;
};

struct NetworkManifest {
  ThermochemistryBackend backend = ThermochemistryBackend::kFixedHybrid;
  std::string name;
  std::string version;
  std::size_t species_count = 0;  // stored species slots [0, species_count)
  std::vector<ReactionDefinition> reactions;
  std::vector<std::string> cooling_channels;
  std::vector<std::string> omitted_channels;
  std::string regime;  // validity statement
  // Per-channel provenance of the cooling/heating fits (Part 2.5; replaces the
  // former single cooling_verification field).
  std::vector<CoolingChannelRecord> cooling_records;
  // True only if every reaction and every cooling record qualifies
  // (rateVerificationQualifies). Never true merely because a record exists.
  [[nodiscard]] bool qualified() const noexcept;
};

// Manifests are immutable singletons: one catalog per model, never per cell.
// The equilibrium backend's rate set (R01-R09 + KWH96 cooling + Compton +
// photoheating) is described by its own manifest for provenance reporting.
[[nodiscard]] const NetworkManifest& equilibriumPrimordialManifest();
[[nodiscard]] const NetworkManifest& hybridLightNetworkManifest();
[[nodiscard]] const NetworkManifest& detailedCarbonOxygenNetworkManifest();

struct NetworkValidationReport {
  bool ok = true;
  std::string diagnostic;
};
[[nodiscard]] NetworkValidationReport validateNetworkManifest(const NetworkManifest& manifest);

[[nodiscard]] double electronDensity(const NetworkState& n, std::size_t species_count) noexcept;

// ---------------------------------------------------------------------------
// Rate coefficients (cm^3 s^-1 unless noted). Exposed for unit tests.
// ---------------------------------------------------------------------------
namespace rates {
// Katz, Weinberg & Hernquist (1996, ApJS 105, 19), Table 2 (after Cen 1992),
// verified line by line (Part 2.5). The KWH96 alpha_H+ fit gives
// 5.10e-13 cm^3/s at 1e4 K, i.e. CASE-A-like (Ferland et al. 1992 case A
// 4.30e-13, case B 2.59e-13, as tabulated by Glover & Abel 2008 Table A1).
// CHUI uses these optically thin (case A) rates everywhere; case B for
// self-shielded gas is NOT implemented (named regime limitation).
double collisionalIonizationHI(double t);
double collisionalIonizationHeI(double t);
double collisionalIonizationHeII(double t);
double recombinationHII(double t);        // case A (KWH96 Table 2)
double recombinationHeII(double t);       // radiative, case A
double dielectronicHeII(double t);
double recombinationHeIII(double t);      // case A
// Ferland et al. (1992) case A / case B H+ recombination fits as printed in
// Glover & Abel (2008, MNRAS 388, 1627) Table A1 — used ONLY as independent
// cross-checks of the case convention (not called by the network).
double recombinationHIICaseAFerland1992(double t);
double recombinationHIICaseBFerland1992(double t);
// Order C5: case B set for transported radiation, Hui & Gnedin (1997, MNRAS
// 292, 27; arXiv:astro-ph/9612232) appendix A. H+ is the Ferland et al. (1992)
// fit above (0.7%, 1-1e9 K). He+ is Burgess & Seaton (1960), about 10% from
// 5e3 to 5e5 K (dielectronicHeII is added separately). He++ is the scaled
// hydrogen fit (2%). The *Cooling functions return the thermal energy lost per
// recombination times the coefficient [erg cm^3 s^-1].
double recombinationHeIICaseB(double t);
double recombinationHeIIICaseB(double t);
double recombinationCoolingHIICaseB(double t);
double recombinationCoolingHeIICaseB(double t);
double recombinationCoolingHeIIICaseB(double t);
// Galli & Palla (1998, A&A 335, 403), Table 1 (H3, H5, H8, H7).
double formationHminus(double t);         // H + e -> H- + gamma
double associativeDetachment(double t);   // H- + H -> H2 + e
// GP98 H8; published validity 1 K <= T <= 32000 K. Outside that range the
// value at the nearest limit is held (documented, counted nowhere because
// H2+ formation is negligible above 3.2e4 K).
double formationH2plus(double t);         // H + H+ -> H2+ + gamma
double mutualNeutralization(double t);    // H- + H+ -> 2H (GP98 H7; no range stated)
// Karpas, Anicich & Huntress (1979) as listed by Abel et al. (1997) k10.
double chargeTransferH2plus(double t);    // H2+ + H -> H2 + H+
// Donahue & Shull (1991, ApJ 383, 511) as listed by Abel et al. (1997) k12.
double electronDissociationH2(double t);  // H2 + e -> 2H + e
// Glover & Abel (2008) Table A1 reaction 9, H2 + H -> 3H: v=0 limit
// (Mac Low & Shull 1986) and LTE limit (Lepp & Shull 1983) combined with the
// critical-density blend of GA08 eqs. 13-17. n_h_nuclei = n (hydrogen nuclei
// number density); x_h = n_HI/n, x_h2 = 2 n_H2/n, x_he = n_He/n.
double collisionalDissociationH2ByHLowDensity(double t);
double collisionalDissociationH2ByHLte(double t);
double h2DissociationCriticalDensity(double t, double x_h, double x_h2, double x_he);
double collisionalDissociationH2ByH(double t, double n_h_nuclei, double x_h, double x_h2, double x_he);
// Abel et al. (1997) k18 (Schneider et al. 1994 fit).
double dissociativeRecombinationH2plus(double t);  // H2+ + e -> 2H
// Jura (1975, ApJ 197, 575): R_dust = 3e-17 (D/D_MW) n_H n_HI cm^-3 s^-1
// (UNVERIFIED: primary not accessible during Part 2.5).
double dustH2FormationCoefficient(double dust_to_gas_relative_mw);
// Thermal Doppler parameter of H2 in units of km/s: b5 = sqrt(2 k T / m_H2)
// / 1e5 = sqrt(k T / m_H) / 1e5 = 0.0908 sqrt(T). Thermal only — no
// turbulent broadening is added (documented limitation).
double h2ThermalDopplerB5(double temperature_k);
// Draine & Bertoldi (1996, ApJ 468, 269) eq. 37 H2 self-shielding function.
double h2SelfShielding(double h2_column_cm2, double temperature_k);
}  // namespace rates

// ---------------------------------------------------------------------------
// Volumetric cooling/heating terms [erg cm^-3 s^-1] for a network state.
// Radiative losses leave the gas; chemical terms change the chemical
// potential reservoir (ionization / dissociation energy) and are ledgered
// separately so no reaction heat is counted twice.
// ---------------------------------------------------------------------------
struct CoolingHeatingTerms {
  double radiative_cooling = 0.0;  // excitation, recombination, ff, Compton, H2, metals
  double chemical_cooling = 0.0;   // collisional ionization + dissociation (to binding reservoir)
  double heating = 0.0;            // photoheating, photoelectric, H2 formation
  double metal_cooling = 0.0;      // subset of radiative_cooling (diagnostic)
  bool metal_table_clamped = false;  // metal table queried outside n_H/z range (clamp policy)
  [[nodiscard]] double net() const noexcept { return heating - radiative_cooling - chemical_cooling; }
};

namespace cooling {
// KWH96 Table 1 primordial terms, Hollenbach & McKee (1979) LTE + Galli &
// Palla (1998) low-density H2 cooling, Compton cooling off the CMB
// (T_CMB = env.t_cmb0_k (1+z)).
CoolingHeatingTerms primordial(const RateEnvironment& env, const NetworkState& n,
                               std::size_t species_count, double n_e);
// Fine-structure cooling of C+ (158 um) and O I (63 um), two-level atoms
// with collision rates of Hollenbach & McKee (1989, ApJ 342, 306) Table 8
// (primary not accessible; verified against the KROME compilation, Grassi
// et al. 2014 MNRAS 439 2386, Table B). O I: only the 63 um 3P1->3P2 line,
// Delta E = 227.7 K (hc/lambda for lambda = 63.18 um).
// Net thermal energy the gas gives to the line. With t_cmb_k > 0 the CMB
// blackbody also drives the line (absorption and stimulated emission, photon
// occupation 1/(exp(Delta E / k T_cmb) - 1)): the result is zero at
// t = t_cmb_k and negative (heating) below it. t_cmb_k = 0 is no radiation.
double fineStructureCII(double t, double n_cii, double n_h, double n_e, double t_cmb_k = 0.0);
double fineStructureOI(double t, double n_oi, double n_h, double t_cmb_k = 0.0);
// Photoelectric heating, Bakes & Tielens (1994, ApJ 427, 822) as revised by
// Wolfire et al. (2003, ApJ 587, 278) eqs. 23-24 with the PAH recombination
// parameter phi_PAH = 0.5 (their standard model), scaled by D/D_MW. Grain
// recombination cooling (Wolfire et al. eq. 25) is omitted (named channel).
inline constexpr double k_wolfire2003_phi_pah = 0.5;
double photoelectricHeating(double t, double n_h, double n_e, double g0, double d_rel);
double comptonCoolingCoefficient(double redshift,
                                 double t_cmb0_k = k_fixsen2009_t_cmb0_k);  // erg s^-1 K^-1 per electron
}  // namespace cooling

}  // namespace cosmosim::physics
