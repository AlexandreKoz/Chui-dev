#pragma once

// CHUI-RT-BH-AGN-REF-v1, RT companion section 6 "Local nonlinear solve"
// (RT04): local stiff radiation-matter exchange S(U) used by both implicit
// IMEX stages, solving  U - alpha S(U) = U_rhs  cell by cell.
//
// Four-force convention (one authority): matter receives +c G^0 and +G,
// radiation -c_hat G^0 and -c c_hat G (variables E, G = F c_hat/c), so the
// closed exchange invariants are E_gas + (c/c_hat) E and p_gas + F/(c c_hat)
// (full-c balance only for c_hat = c).
//
// Models:
//  * grey thermal REFERENCE (constant opacities, LTE emission a T^4):
//    mixed-frame O(v/c) terms following Krumholz et al. (2007, ApJ 667, 626)
//    as used by He, Wibking & Krumholz (2024):
//      G^0 = rho kP (E - a T^4) + rho (kF - 2 kP) v.F / c^2
//      G   = rho kF F/c - rho kP a T^4 v/c - rho kF (v E + v.P)/c
//    (transcribed; audit 02 must verify every coefficient against the paper).
//    F is eliminated linearly (Eddington tensor D = P/E frozen at the stage
//    right-hand side), leaving a 2x2 damped Newton on (T, E) with backtracking
//    that keeps T > 0 and E >= 0; residuals are scaled per conserved quantity;
//    bounded iterations; on failure the caller rolls back and retries with a
//    smaller dt. No energy floor is ever applied silently.
//  * photochemistry (pass 04 v03, A05-01/02/03): COUPLED photon-number /
//    absorber backward-Euler stage, replacing the former frozen-density
//    absorption + interval-rate cache. Reference method: the RAMSES-RT
//    thermochemistry coupling (Rosdahl et al. 2013, MNRAS 436, 2188, §2-3:
//    photon number N_g per group, number cross sections sigma^N for photon
//    depletion and ionization, sigma^E/sigma^N for photoheating). Reduced
//    light speed follows the energy convention of the RT specification, not
//    RAMSES-RT's photon-number one: the moments attenuate with c_hat, matter
//    absorbs at c, so one photon lost by the moments is c/c_hat ionizations
//    (invariant E_gas + (c/c_hat) E_rad). See solvePhotochemistryImplicit.
//    The ionization events are applied to the canonical composition lanes by
//    the RT commit (no rate cache, no second application by the smooth
//    chemistry, which no longer receives transported photo-rates).
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/radiation/radiation_spectrum.hpp"

namespace cosmosim::radiation {

struct RadiationMatterCell {
  double density = 0.0;                   // proper code density
  double specific_internal_energy = 0.0;  // code
  double temperature_per_specific_energy = 0.0;  // K per code specific energy (cell EOS ratio, frozen)
  std::array<double, 3> velocity{};
};

struct RadiationCouplingConstants {
  double c_code = 0.0;
  double c_hat_code = 0.0;
  double kappa_absorption_code = 0.0;   // area / mass (code)
  double kappa_scattering_code = 0.0;
  double radiation_constant_code = 0.0; // a: energy density code per K^4
  double length_cm_per_code = 1.0;      // proper code length in cm (photoionization opacity)
  double energy_density_cgs_per_code = 1.0;
  double density_cgs_per_code = 1.0;    // proper code density -> g cm^-3
  double time_s_per_code = 1.0;         // F02: code time -> s (photon-conserving rates)
  double relative_tolerance = 1.0e-10;
  std::uint32_t max_iterations = 32U;
};

struct RadiationLocalResult {
  bool converged = true;
  std::uint32_t iterations = 0U;
  double residual = 0.0;
  double gas_energy_change = 0.0;           // proper code energy density (thermal + kinetic) = alpha c G0
  std::array<double, 3> gas_momentum_change{};  // proper code momentum density = alpha G
  // Pass 03 (E04): direct increments (never differences of large totals).
  // rho du = gas_energy_change - (p0 . dp / rho + |dp|^2 / (2 rho)).
  double gas_internal_energy_change = 0.0;
  double radiation_energy_change = 0.0;     // E_end - E_rhs (proper code energy density)
};

// One cell, all groups: E[g], G[g] (proper code energy density and reduced
// flux) are updated in place from their right-hand-side values.
[[nodiscard]] RadiationLocalResult solveGreyThermalImplicit(RadiationMatterCell& cell, double& e_rad,
                                                            std::array<double, 3>& g_rad, double alpha,
                                                            const RadiationCouplingConstants& k);

// ---------------------------------------------------------------------------
// Coupled photochemistry stage (A05-02). One cell, all groups, absorbers
// a in {HI, HeI, HeII} with products {HII, HeII, HeIII}. Proper cgs inside.
//
// Unknowns: absorber densities x_a (cm^-3) at the stage end. With
//   tau_g(x)   = alpha c_hat L sum_a sigma^N_{g,a} x_a          (dimensionless)
//   N_g'(x)    = N_g^rhs / (1 + tau_g(x))                         (photons cm^-3)
//   Gamma_a(x) = alpha c_hat L sum_g sigma^N_{g,a} N_g'(x)       (per absorber)
// the backward-Euler stage is
//   x_HI   (1 + Gamma_HI)   = n_HI^rhs
//   x_HeI  (1 + Gamma_HeI)  = n_HeI^rhs
//   x_HeII (1 + Gamma_HeII) = n_HeII^rhs + Gamma_HeI x_HeI
// (L: cm per proper code length; alpha: stage weight in code time). It is
// solved by a damped Newton iteration in the box 0 <= x <= available
// (bounded iterations; failure => the RT substep is rejected and retried).
// Exactly-once exchange, independent of the iteration error: from the final
// x the per-(group, absorber) photon sinks
//   r_{g,a} = alpha c_hat L sigma^N_{g,a} x_a N_g'(x)
// are formed, each absorber is capped by its available atoms (n_HI^rhs,
// n_HeI^rhs, n_HeII^rhs + HeI events) by scaling its sinks — photons not
// used stay in the radiation field — and BOTH sides are updated from the same
// numbers: N_g^final = N_g^rhs - sum_a e_{g,a}, n_a^final = n_a^rhs - sum_g e_{g,a}
// (+ product). Photon number and atoms are therefore conserved to round-off
// for every cell, group and stage; positivity holds by construction.
// Energy: the radiation loses eps_g per photon (fixed group mean energy, the
// representation of the canonical energy-density lanes); matter receives the
// ionization potential I_a (chemical reservoir) plus the photoheating
// (E_abs,g,a - I_a), E_abs = eps_g sigma^E/sigma^N (RAMSES-RT eq. 3 heating).
// The group-representation difference eps_g - E_abs is NOT hidden: it is
// returned as representation_energy_erg_cm3 and ledgered by the runtime
// (exact energy closure would require a second, number-independent spectral
// moment per group; not claimed). Radiation momentum: the flux is depleted
// with the same absorbed fraction as N_g (isotropic absorbers), and the gas
// receives dp = dG / c_hat^2 (invariant p_gas + F/(c c_hat)); the kinetic
// energy of that impulse is drawn from the photoheating of the same cell
// (gas total energy changes by exactly the photoheating), reported as
// pressure_work_erg_cm3.
struct PhotochemistryCell {
  std::array<double, k_radiation_absorber_count> absorber_cm3{};  // in: rhs, out: stage end (proper)
  double density_code = 0.0;                                      // proper code mass density
  std::array<double, 3> momentum_code{};                          // proper code momentum density (in/out)
  // Order C5 joint H/He chemistry (OPTIONAL, default off). When
  // joint_recombination is true the backward-Euler stage is one solve for the
  // species, the thermal energy and the photons: photo-ionization, collisional
  // ionization (chemistry authority rates) and case B recombination
  // (Hui & Gnedin 1997, plus dielectronic He+), all at the END temperature:
  //   x_HI   + G_HI x_HI   + C_HI n_e x_HI   = n_HI^rhs   + h aHII  n_e HII
  //   x_HeI  + G_HeI x_HeI + C_HeI n_e x_HeI = n_HeI^rhs  + h aHeII n_e x_HeII
  //   x_HeII + ...                           = n_HeII^rhs + (HeI ionizations)
  //                                            + h aHeIII n_e HeIII - h aHeII n_e x_HeII
  //   e = e^rhs + photoheating - impulse kinetic energy
  //       - sum I_a (collisions) - h Lambda(x, T)
  //   T = (2/3) e / (k (n_H + n_He + n_e + n_other))
  // (h: stage weight in seconds). Lambda is cooling::primordial with case B
  // recombination cooling: excitation, recombination, free-free and, when
  // compton_t_cmb0_k > 0, Compton exchange with the CMB. The recombined
  // ionization energy leaves as recombination_emission_erg_cm3.
  // Converged: each species equation's defect <= relative_tolerance x the
  // smaller population it connects, and never below 64 machine epsilons of
  // that equation's own terms (stiff cells).
  bool joint_recombination = false;
  double hydrogen_total_cm3 = 0.0;           // HI + HII
  double helium_total_cm3 = 0.0;             // HeI + HeII + HeIII
  double thermal_energy_erg_cm3 = 0.0;       // in: rhs, out: stage end (proper)
  double other_particles_cm3 = 0.0;          // particles outside H/He ions and electrons
  double extra_electron_cm3 = 0.0;           // electrons donated by other species
  double compton_t_cmb0_k = 0.0;             // 0: no Compton term
  double redshift = 0.0;
  double temperature_k = 0.0;                // out
  // Joint mode: external UV background (not transported here, disjoint from
  // the photon groups by origin): optically thin rates per HI, HeI, HeII
  // [s^-1] and heating per absorber [erg s^-1]. With self_shielding the
  // Rahmati et al. (2013) factor at the solve's temperature multiplies both.
  std::array<double, k_radiation_absorber_count> background_gamma_s{};
  std::array<double, k_radiation_absorber_count> background_heat_erg_s{};
  bool background_self_shielding = false;
};

struct PhotochemistryResult {
  bool converged = false;
  std::uint32_t iterations = 0U;
  double residual = 0.0;
  std::array<double, k_radiation_absorber_count> events_cm3{};    // ionizations = absorbed photons
  double photons_absorbed_cm3 = 0.0;                              // radiation side, sum over groups
  double photoheating_erg_cm3 = 0.0;                              // to gas total energy
  double ionization_energy_erg_cm3 = 0.0;                         // chemical reservoir
  double representation_energy_erg_cm3 = 0.0;                     // sum e (eps_g - E_abs)
  double pressure_work_erg_cm3 = 0.0;                             // kinetic energy of the impulse
  std::array<double, 3> gas_momentum_change{};                    // proper code momentum density
  std::uint32_t capped_absorbers = 0U;                            // availability caps applied
  // Pass 03 (joint recombination; zero unless enabled).
  std::array<double, k_radiation_absorber_count> recombinations_cm3{};  // into HI, HeI, HeII
  double recombination_emission_erg_cm3 = 0.0;
  double transported_ionization_energy_erg_cm3 = 0.0;  // events x I_a: what the photons paid into ionization
  std::array<double, k_radiation_absorber_count> collisions_cm3{};  // collisional ionizations of HI, HeI, HeII
  std::array<double, k_radiation_absorber_count> background_cm3{};  // ionizations by the UV background
  double background_heating_erg_cm3 = 0.0;                          // to the gas, from the UV background
  double collisional_energy_erg_cm3 = 0.0;                          // thermal -> chemical reservoir
  double cooling_energy_erg_cm3 = 0.0;  // radiated thermal energy (signed: Compton may heat)
};

// e_rad / g_rad: proper code energy density and reduced flux per group,
// updated in place from their stage right-hand-side values. `scratch` must
// hold >= 2 x group count doubles (caller-owned, no allocation here).
[[nodiscard]] PhotochemistryResult solvePhotochemistryImplicit(PhotochemistryCell& cell,
                                                               const RadiationSpectralDefinition& spectrum,
                                                               std::span<double> e_rad,
                                                               std::span<std::array<double, 3>> g_rad,
                                                               double alpha, const RadiationCouplingConstants& k,
                                                               std::span<double> scratch);

}  // namespace cosmosim::radiation
