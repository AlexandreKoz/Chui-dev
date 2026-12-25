#pragma once

// CHUI-RT-BH-AGN-REF-v1, BH companion section 7 (P1-BH02/P1-BH03): Kerr
// thin-disk accretion, joint mass/angular-momentum evolution and
// Blandford-Znajek-informed spin extraction.
//
// STATUS: P1 runtime implementation (pass 03). Admitted only with
// physics.bh_allow_unqualified_p1_models=true; NOT QUALIFIED. Coefficient
// provenance: docs/architecture/chui_rt_bh_agn_coefficient_provenance_pass03_v01.md.
//
// Kerr ISCO (Bardeen, Press & Teukolsky 1972), signed a relative to the disk
// angular momentum (a < 0 counter-aligned), r in GM/c^2:
//   Z1 = 1 + (1-a^2)^{1/3}[(1+a)^{1/3} + (1-a)^{1/3}],  Z2 = sqrt(3a^2 + Z1^2)
//   r_isco = 3 + Z2 - sgn(a) sqrt((3-Z1)(3+Z1+2Z2))
//   E_isco = sqrt(1 - 2/(3 r_isco)),  eps = 1 - E_isco
//   l_isco = (r^2 - 2a sqrt(r) + a^2)/(r^{3/4} sqrt(r^{3/2} - 3 sqrt(r) + 2a))  [GM/c]
// Ideal thin disk: dM = E_isco dm0, dJ = l_isco (G M / c) dm0 along the disk
// axis. Integrated in dm0 substeps bounded by a relative mass increment; the
// equilibrium a* -> 1 is approached without overshoot; an update that would
// exceed |a*| = 1 is NOT clipped silently: the excess angular momentum is
// returned as a named saturation term (photon capture is not modelled; the
// Thorne a* = 0.998 cap is a separate, not-implemented model).
//
// BZ jet (Tchekhovskoy, Narayan & McKinney 2010 high-spin form, Gaussian):
//   P = (kappa / (4 pi c)) Phi^2 Omega_H^2 f(Omega_H),  f = 1 + 1.38 x^2 - 9.2 x^4,
//   x = Omega_H r_g / c,  r_H = r_g (1 + sqrt(1 - a^2)),  Omega_H = a c / (2 r_H)
// (coefficients 1.38, -9.2 and kappa are TRANSCRIBED, verification status
// kUnverifiedTranscription). Extraction removes energy AND angular momentum,
// dE = P dt, dJ = P/Omega_F dt with Omega_F = omega_F Omega_H, 0 < omega_F < 1,
// so the horizon area (irreducible mass) never decreases (checked).

#include <array>
#include <cstdint>

namespace cosmosim::physics {

[[nodiscard]] double kerrIscoRadius(double signed_spin);
[[nodiscard]] double kerrIscoEnergy(double signed_spin);
[[nodiscard]] double kerrRadiativeEfficiency(double signed_spin);
[[nodiscard]] double kerrIscoSpecificAngularMomentum(double signed_spin);
[[nodiscard]] double kerrIrreducibleMass(double mass, double spin_magnitude) noexcept;
[[nodiscard]] double kerrHorizonAngularVelocity(double spin_magnitude, double gravitational_radius,
                                                double speed_of_light) noexcept;

struct KerrAccretionInputs {
  double mass_code = 0.0;
  std::array<double, 3> spin_angular_momentum_code{};
  std::array<double, 3> disk_axis{};  // unit vector of the disk angular momentum
  double inner_mass_code = 0.0;       // dm0 reaching the ISCO
  double newton_g_code = 0.0;
  double speed_of_light_code = 0.0;
  double max_relative_mass_step = 1.0e-3;
};

struct KerrAccretionResult {
  double mass_code = 0.0;
  std::array<double, 3> spin_angular_momentum_code{};
  double radiated_energy_code = 0.0;            // (1 - E_isco) dm0 c^2 integrated
  std::array<double, 3> saturation_angular_momentum_code{};  // named excess at |a*| = 1
  std::uint32_t substeps = 0U;
  bool misaligned_rejected = false;            // warp model required (not implemented)
};

// Aligned/counter-aligned ideal thin-disk accretion. Misaligned flows
// (|cos theta| < 1 - 1e-9 with nonzero spin) are rejected: a warp model is
// required and none is pinned.
[[nodiscard]] KerrAccretionResult accreteKerrThinDisk(const KerrAccretionInputs& inputs);

struct BlandfordZnajekInputs {
  double mass_code = 0.0;
  std::array<double, 3> spin_angular_momentum_code{};
  double magnetic_flux_gaussian_code = 0.0;  // Phi_BH in the declared (Gaussian) flux convention
  double kappa = 0.053;                      // geometry factor (split monopole ~ 1/(6 pi)); transcription
  double field_angular_velocity_ratio = 0.5; // omega_F = Omega_F / Omega_H in (0, 1)
  double newton_g_code = 0.0;
  double speed_of_light_code = 0.0;
  double dt_code = 0.0;
};

struct BlandfordZnajekResult {
  double extracted_energy_code = 0.0;
  std::array<double, 3> extracted_angular_momentum_code{};  // removed from the BH (along the spin axis)
  double mass_code = 0.0;                                   // after extraction
  std::array<double, 3> spin_angular_momentum_code{};
  double irreducible_mass_before_code = 0.0;
  double irreducible_mass_after_code = 0.0;
  bool area_theorem_satisfied = true;
};

[[nodiscard]] BlandfordZnajekResult extractBlandfordZnajek(const BlandfordZnajekInputs& inputs);

// ---------------------------------------------------------------------------
// Pass 03 (P1-BH02/BH03/AGN03): runtime spin / accretion-state interval.
//
// Unknowns per substep h (uniform inner rate mdot = dm0/dt):
//   a = c |J| / (G M^2), j = J/|J| (j = j_d when J = 0)
//   alignment (King et al. 2005 via Cenci et al. 2021 eq. 12):
//       s = +1 if j.j_d >= -|J_d| / (2 |J|), else -1 (counter-aligned ISCO)
//       also -1 when j_d is exactly antiparallel to j (the torque below vanishes,
//       so the flow stays counter-aligned whatever |J_d| is)
//   accretion (Fiacconi et al. 2018 eq. 8):  dJ = s |l_isco(s a)| (G M/c) dm0 j
//   binding energy available: B = (1 - E_isco(s a)) dm0 c^2
//   mechanical channels: E_mech = min(f_mech dm0 c^2, B) (flag binding_limited)
//   radiation: thin  E_rad = B - E_mech
//              slim  E_rad = min(L_E A[0.985/(mE/m + B') + 0.015/(mE/m + C)] h,
//                            B - E_mech)
//                    (Madau et al. 2014 eq. 3; mdot_E = 16 L_E/c^2; inputs
//                    clamped to the fit domain 1e-3 <= m/mE <= 500,
//                    0 <= a <= 0.998, and flagged when clamped). Above 500 mdot_E this holds
//                    L/L_E at its value at 500 and advects the rest. Below
//                    1e-3 mdot_E the thin continuation is used, flagged and
//                    counted, NOT validated
//   the trapped remainder B - E_mech - E_rad is advected through the
//   horizon: dM = dm0 - (E_rad + E_mech)/c^2
//   Lense-Thirring alignment (Cenci et al. 2021 eqs. 8-9, |J| conserving):
//     dJ = -(|J| h / tau_gm)[sin(pi/7)(j x j_d) + cos(pi/7) j x (j x j_d)],
//     tau_gm = 0.17 Myr xi^-5/7 alpha^58/35 M6^-2/35 (mdot c^2/L_E)^-32/35 a^5/7
//     (f_Edd/eta = mdot c^2 / L_E); the disk receives -dJ (torque reaction)
//   spin cap |a| <= 0.998 (Thorne 1974); excess J is a named saturation term
//   BZ (optional): Phi = phi_BH (mdot r_g^2 c)^1/2, extractBlandfordZnajek
//     over h (energy and J leave with the jet; area theorem checked).
struct BhSpinIntervalInputs {
  double mass_code = 0.0;
  std::array<double, 3> spin_angular_momentum_code{};
  std::array<double, 3> disk_angular_momentum_code{};
  double inner_mass_code = 0.0;  // dm0 over the interval
  double dt_code = 0.0;
  double newton_g_code = 0.0;
  double speed_of_light_code = 0.0;
  double eddington_luminosity_per_mass_code = 0.0;  // L_E / M (code)
  double msun_per_mass_code = 0.0;
  double myr_per_time_code = 0.0;
  double warp_xi = 0.7;
  double disk_alpha = 0.1;
  bool slim_state = false;
  double mechanical_fraction = 0.0;  // sum of mechanical dm0 c^2 fractions
  bool bz_jet = false;
  double bz_phi = 0.0;               // phi_BH (dimensionless, MAD ~ 47)
  double bz_kappa = 0.053;
  double max_relative_mass_step = 1.0e-3;
  double max_alignment_step = 0.1;   // h / tau_gm per substep
  // Accretion debits J_d by exactly the J the hole gains; when true the inflow
  // is limited to what J_d can supply along that direction (order C2).
  bool limit_to_disk_angular_momentum = true;
  std::uint32_t max_substeps = 100000U;
};

struct BhSpinIntervalResult {
  double mass_code = 0.0;
  std::array<double, 3> spin_angular_momentum_code{};
  std::array<double, 3> disk_torque_reaction_code{};  // = -sum dJ_LT
  // Total change of J_d: minus the accreted J plus the torque reaction.
  std::array<double, 3> disk_angular_momentum_change_code{};
  double accreted_mass_code = 0.0;                    // inner mass actually accreted (<= requested)
  double low_accretion_mass_code = 0.0;               // of it, below 1e-3 mdot_E
  double low_accretion_time_code = 0.0;
  double radiated_energy_code = 0.0;
  double mechanical_energy_code = 0.0;                // after binding limitation
  double requested_mechanical_energy_code = 0.0;
  double binding_energy_code = 0.0;                   // sum (1 - E_isco) dm0 c^2 (thin-disk value)
  double advected_energy_code = 0.0;                  // binding - radiated - mechanical (photon trapping)
  double bz_energy_code = 0.0;
  std::array<double, 3> bz_angular_momentum_code{};   // carried away by the jet
  std::array<double, 3> saturation_angular_momentum_code{};
  double final_signed_spin = 0.0;                     // s a at the end
  std::uint32_t substeps = 0U;
  bool counter_aligned = false;
  bool slim_fit_clamped = false;
  bool binding_limited = false;
  bool substeps_capped = false;
  bool area_theorem_satisfied = true;
};

[[nodiscard]] double madau2014SlimLuminosityRatio(double mdot_over_mdot_edd, double spin, bool* clamped = nullptr);
[[nodiscard]] double cenci2021AlignmentTimeMyr(double xi, double alpha, double mass_msun, double mdot_c2_over_ledd,
                                               double spin);
[[nodiscard]] BhSpinIntervalResult evolveBhSpinInterval(const BhSpinIntervalInputs& inputs);

// Pass 03 (P1-BH04): numerical-relativity remnant of a BH binary.
//  * Final spin: Barausse & Rezzolla 2009 (arXiv:0904.2577) eqs. 1-3, 5,
//    10-11 (vector form; direction along L + S1 + S2 ... per eq. 11 the
//    remnant J is parallel to J(r_isco) = L_isco + S1 + S2).
//  * Radiated energy: Barausse, Morozova & Rezzolla 2012 (arXiv:1206.3803)
//    eq. 18 with p0 = 0.04827, p1 = 0.01707 (erratum NOT checked; gated).
//  * Recoil: NOT implemented (CLZM 2007 xi not fixed by the primary text).
struct BhRemnantInputs {
  double mass1_code = 0.0;  // m1 >= m2 enforced by the caller ordering
  double mass2_code = 0.0;
  std::array<double, 3> spin1_code{};  // angular momenta (code)
  std::array<double, 3> spin2_code{};
  std::array<double, 3> orbital_axis{};  // unit L direction (relative orbit)
  double newton_g_code = 0.0;
  double speed_of_light_code = 0.0;
};
struct BhRemnantResult {
  double mass_code = 0.0;  // m1 + m2 - E_rad/c^2
  std::array<double, 3> spin_angular_momentum_code{};
  double radiated_energy_code = 0.0;
  double final_spin = 0.0;
  std::array<double, 3> capped_angular_momentum_code{};  // excess over the 0.998 cap
  bool valid = true;
};
[[nodiscard]] BhRemnantResult barausseRezzollaRemnant(const BhRemnantInputs& inputs);

}  // namespace cosmosim::physics
