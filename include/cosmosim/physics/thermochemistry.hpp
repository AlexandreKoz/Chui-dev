#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/physics/metal_cooling_table.hpp"
#include "cosmosim/physics/metal_ion_network.hpp"
#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/physics/source_interval.hpp"

namespace cosmosim::physics {

// ---------------------------------------------------------------------------
// CHUI Part 2 one-zone thermochemistry (isochoric source step).
//
// Equations (proper cgs, density rho fixed over the source interval):
//   dn_i/dt = sum_r nu_ir R_r(n, T)                       (network backends)
//   du/dt   = [Gamma(n, T) - Lambda_rad(n, T) - Lambda_chem(n, T)] / rho
//   T       = (gamma - 1) rho u / (k_B n_particles),
//   n_particles = sum_i n_i + n_e + n_metal_particles
// with n_e from charge neutrality. The evolved energy is the THERMAL specific
// internal energy u (canonical CHUI authority, GasCellSidecar::
// internal_energy_code). Chemical binding energy (ionization/dissociation) is
// NOT part of u: collisional ionization/dissociation move energy from u into
// the chemical reservoir (Lambda_chem) and the reservoir's change is ledgered
// exactly from the species change (chemical_binding_delta_erg). Radiative
// losses leave the gas. gamma = 5/3 for all particles (H2 rotational modes
// not represented — stated approximation consistent with the hydro EOS).
//
// Integrator: backward (implicit) Euler with a full Newton iteration
// (finite-difference Jacobian, dense LU with partial pivoting on <= 11
// unknowns), local error from step doubling (one step h vs two steps h/2,
// Richardson-corrected solution when positive). Per-component scaled
// tolerances: abundance atol per H nucleus, energy relative. The interval is
// closed EXACTLY (long double clock, last step = remainder). Exhausting
// max_substeps, Newton failure at the minimum step, a non-finite rate or a
// negative species beyond tolerance returns kRetryShorterInterval with the
// completed sub-interval as the legal shorter-step request — never a partial
// success (audit F2). Linear element/charge invariants are preserved by
// backward Euler; a final projection removes round-off and is ledgered.
// ---------------------------------------------------------------------------

enum class MetalCoolingMode : std::uint8_t {
  kNone = 0,
  // C+ 158 um + O I 63 um only (cold gas, T < switch temperature).
  kFineStructureCold = 1,
  // Element table only (BLOCKED BY DATA until supplied).
  kElementTable = 2,
  // Table above the switch temperature, fine structure below, smooth blend
  // over +-0.15 dex (weights sum to one: no double counting).
  kElementTableAndFineStructure = 3,
};

struct ThermochemistryConfig {
  ThermochemistryBackend backend = ThermochemistryBackend::kFixedHybrid;
  double relative_tolerance = 1.0e-4;
  // Per H nucleus. Lowest tolerance used for ionized hydrogen, which is
  // 1e-5 of its value at the start of the step, held between this and 1e-12.
  // Every other species uses max(this, 1e-12).
  double abundance_absolute_tolerance = 1.0e-15;
  std::uint32_t max_substeps = 4096U;
  std::uint32_t max_newton_iterations = 12U;
  double minimum_step_fraction = 1.0e-14;  // of the requested interval
  double temperature_floor_k = 10.0;
  double adiabatic_index = 5.0 / 3.0;
  // Analytic reference (REFERENCE ONLY): du/dt = -(u - u_eq)/t_relax + h0.
  double analytic_relaxation_time_s = 3.15576e13;  // 1 Myr
  double analytic_equilibrium_temperature_k = 1.0e4;
  double analytic_constant_heating_erg_g_s = 0.0;
  // Radiation.
  const UvBackgroundTable* uv_background = nullptr;  // null => no UVB
  bool self_shielding = true;
  double isrf_g0_habing = 0.0;
  // Order C5: true in runs with transported ionizing radiation, where the
  // radiation solve owns H/He ionization, recombination, their cooling and
  // heating (UV background included) and Compton exchange. advanceCell then
  // leaves those alone; molecules, metals and dust stay here.
  bool h_he_owned_by_radiation = false;
  double shielding_length_max_cm = 3.0857e20;  // 100 pc cap on the Jeans length
  // Metals.
  MetalCoolingMode metal_mode = MetalCoolingMode::kNone;
  const MetalCoolingTable* metal_table = nullptr;
  MetalTableRangePolicy metal_table_range = MetalTableRangePolicy::kReject;
  double fine_structure_switch_temperature_k = 1.0e4;
  bool cosmological = false;  // enables the CMB terms: Compton, C II / O I lines
  // Present CMB temperature of the run's background authority.
  double t_cmb0_k = k_fixsen2009_t_cmb0_k;
  // Corrective gate: the equilibrium, hybrid and detailed backends use rate
  // coefficients that are not yet verified against their publications
  // (docs/chemistry_rate_provenance.md). They refuse to run unless the owner
  // explicitly accepts UNQUALIFIED rates; results are then not
  // production-validated science.
  bool allow_unqualified_rates = false;
  // C02 fixed detailed metal-ion reference (fixed_detailed only). When the
  // element set is non-empty the dataset must cover it; the ion ladders own
  // the radiative losses and free electrons of those elements: their
  // contribution is removed from the element cooling table query and the
  // C+ 158um / O I 63um fine-structure channels of covered C/O are replaced
  // by the dataset's per-ion losses (no double counting).
  const MetalIonRateTable* metal_ion_table = nullptr;
  MetalIonElementSet metal_ion_elements{};
};

// CHUI-RT-BH-AGN-REF-v1 amendment A5: local photo-rates of the TRANSPORTED
// radiation field (RT moments of the ionizing groups, frozen over the
// chemistry interval). Additive to the (shielded) UV background, which stays
// the chemistry-owned external field: the two are disjoint BY ORIGIN (RT
// transports only local stellar/AGN sources; admission
// physics.rt_uvb_policy). gamma in s^-1, heat in erg s^-1 per absorber.
struct TransportedPhotoRates {
  bool present = false;
  double gamma_hi_s = 0.0;
  double gamma_hei_s = 0.0;
  double gamma_heii_s = 0.0;
  double heat_hi_erg_s = 0.0;
  double heat_hei_erg_s = 0.0;
  double heat_heii_erg_s = 0.0;
};

struct ThermochemistryCellInput {
  double mass_density_cgs = 1.0e-24;               // proper, gas + dust
  double specific_internal_energy_erg_g = 1.0e12;  // thermal
  // Gas-phase element mass fractions (relative to the total cell mass, dust
  // excluded from these numerators).
  std::array<double, k_chemical_element_count> gas_element_mass_fraction{};
  // Species number densities (network backends); ignored otherwise.
  NetworkState species_cm3{};
  double dust_to_gas_relative_mw = 0.0;
  double redshift = 0.0;
  // C02 operator-split coupling: ion-stage number densities [cm^-3] of the
  // selected ladders, frozen over this light-network/energy solve (packed in
  // MetalIonElementSet::stageOffset order), and the free electrons they add
  // beyond the light network's own charge count (for carbon this is the
  // ladder charge minus the NL97 C+ charge already carried by kCII). For a
  // reduced (hybrid) row of an adaptive run, which has no ladder and does not
  // evolve kCII, it holds the electrons of the stored C+.
  std::array<double, k_metal_ion_stage_capacity> metal_ion_stage_cm3{};
  double metal_ion_electron_cm3 = 0.0;
  TransportedPhotoRates transported_photo{};
};

struct ThermochemistryCellOutput {
  SourceAdvanceStatus status = SourceAdvanceStatus::kCompleted;
  double specific_internal_energy_erg_g = 0.0;
  NetworkState species_cm3{};
  double temperature_k = 0.0;
  double mean_molecular_weight = 0.0;
  double electron_per_hydrogen = 0.0;
  double completed_seconds = 0.0;
  double suggested_retry_seconds = 0.0;
  std::string diagnostic;
  // Cost counters of this solve (diagnostics only; not part of the state).
  // Right-hand-side evaluations of the network, and reads of the UVB table.
  std::uint64_t rate_evaluations = 0;
  std::uint64_t uv_background_lookups = 0;
};

class ThermochemistrySolver {
 public:
  explicit ThermochemistrySolver(ThermochemistryConfig config);

  [[nodiscard]] const ThermochemistryConfig& config() const noexcept { return m_config; }
  [[nodiscard]] std::size_t speciesCount() const noexcept { return m_species_count; }

  // Advance one cell over exactly dt_seconds. Ledger energies are per unit
  // volume [erg cm^-3]; the caller multiplies by the proper cell volume.
  void advanceCell(const ThermochemistryCellInput& input, double dt_seconds,
                   ThermochemistryCellOutput& output, SourceLedger& ledger_per_volume) const;

  // Ionization-equilibrium H/He state at fixed T (KWH96 iteration).
  [[nodiscard]] NetworkState equilibriumPrimordialState(double temperature_k, double n_h, double n_he,
                                                        const RateEnvironment& env) const;
  [[nodiscard]] static double meanMolecularWeight(double mass_density_cgs, double n_particles) noexcept;
  // Total particle number density of a state (species + electrons + metal
  // particles not represented by stored species).
  [[nodiscard]] double particleDensity(const ThermochemistryCellInput& input, const NetworkState& n,
                                       double n_e) const;
  [[nodiscard]] RateEnvironment environment(const ThermochemistryCellInput& input, const NetworkState& n,
                                            double temperature_k) const;
  // Volumetric net heating-cooling for diagnostics/tests.
  [[nodiscard]] CoolingHeatingTerms coolingHeating(const ThermochemistryCellInput& input,
                                                   const NetworkState& n, double temperature_k,
                                                   bool atomic_h_he_terms = true) const;
  // C02 ladder kernel bound to this solver's dataset (null without ions).
  [[nodiscard]] const MetalIonLadderSolver* metalIonSolver() const noexcept {
    return m_metal_ion_solver.get();
  }
  [[nodiscard]] double totalElectronDensity(const ThermochemistryCellInput& input, const NetworkState& n) const;
  // P1-49-02: the ONE authoritative local radiation context of the C02
  // ladder at state (input, n, T): temperature, coupled total electron
  // density (light network + metal ions), redshift and the photo-rate
  // attenuation (MetalIonPhotoAttenuationModel; same local factor as the
  // light-network photo rates in environment()). Used by the ion
  // equilibrium initializer, both ion half-steps and coolingHeating().
  [[nodiscard]] MetalIonEnvironment metalIonEnvironment(const ThermochemistryCellInput& input,
                                                        const NetworkState& n, double temperature_k) const;
  // True when the carbon ladder owns C ionization (stored potential and
  // electrons); the NL97 kCII lane is then the atomic-carbon (non-CO)
  // reservoir of the light network only (P1-49-03/-06).
  [[nodiscard]] bool carbonIonizationOwnedByLadder() const noexcept;

 private:
  // environment() / coolingHeating() with what one advanceCell already knows:
  // the table rates at the cell's redshift (null: read the table) and the
  // environment already built for (input, n, temperature_k).
  [[nodiscard]] RateEnvironment environmentWithRates(const ThermochemistryCellInput& input,
                                                     const NetworkState& n, double temperature_k,
                                                     const UvBackgroundRates* uvb_at_redshift) const;
  [[nodiscard]] CoolingHeatingTerms coolingHeatingInEnvironment(const ThermochemistryCellInput& input,
                                                                const NetworkState& n, double temperature_k,
                                                                RateEnvironment env) const;

  ThermochemistryConfig m_config;
  const NetworkManifest* m_manifest = nullptr;
  std::size_t m_species_count = 0;
  std::shared_ptr<const MetalIonLadderSolver> m_metal_ion_solver;
};

}  // namespace cosmosim::physics
