#include "cosmosim/physics/black_hole/bh_spin.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "cosmosim/core/constants.hpp"

namespace cosmosim::physics {
namespace {

constexpr double k_spin_rounding = 1.0e-9;  // tolerated |a| > 1

[[nodiscard]] double norm(const std::array<double, 3>& a) noexcept {
  return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}
void requireSpin(double a) {
  if (!std::isfinite(a) || std::abs(a) > 1.0) {
    throw std::domain_error("Kerr spin parameter must satisfy |a*| <= 1");
  }
}

}  // namespace

double kerrIscoRadius(double a) {
  requireSpin(a);
  const double z1 = 1.0 + std::cbrt(1.0 - a * a) * (std::cbrt(1.0 + a) + std::cbrt(1.0 - a));
  const double z2 = std::sqrt(3.0 * a * a + z1 * z1);
  const double sgn = (a > 0.0) ? 1.0 : (a < 0.0 ? -1.0 : 0.0);
  // (3 - Z1) -> 0 at a -> 1: clamp the product's round-off at zero.
  const double prod = std::max((3.0 - z1) * (3.0 + z1 + 2.0 * z2), 0.0);
  return 3.0 + z2 - sgn * std::sqrt(prod);
}

double kerrIscoEnergy(double a) {
  const double r = kerrIscoRadius(a);
  return std::sqrt(1.0 - 2.0 / (3.0 * r));
}

double kerrRadiativeEfficiency(double a) { return 1.0 - kerrIscoEnergy(a); }

double kerrIscoSpecificAngularMomentum(double a) {
  const double r = kerrIscoRadius(a);
  const double sr = std::sqrt(r);
  const double denom_inner = std::max(r * sr - 3.0 * sr + 2.0 * a, 0.0);
  if (!(denom_inner > 0.0)) {
    // Near-extremal prograde conditioning: r -> 1, numerator and denominator
    // both -> 0; use the analytic extremal limit l -> 2/sqrt(3).
    return 2.0 / std::sqrt(3.0);
  }
  return (r * r - 2.0 * a * sr + a * a) / (std::pow(r, 0.75) * std::sqrt(denom_inner));
}

double kerrIrreducibleMass(double mass, double a) noexcept {
  const double aa = std::min(std::abs(a), 1.0);
  return mass * std::sqrt(0.5 * (1.0 + std::sqrt(1.0 - aa * aa)));
}

double kerrHorizonAngularVelocity(double a, double r_g, double c) noexcept {
  const double aa = std::min(std::abs(a), 1.0);
  const double r_h = r_g * (1.0 + std::sqrt(1.0 - aa * aa));
  return r_h > 0.0 ? aa * c / (2.0 * r_h) : 0.0;
}

KerrAccretionResult accreteKerrThinDisk(const KerrAccretionInputs& in) {
  if (!(in.mass_code > 0.0) || !(in.inner_mass_code >= 0.0) || !(in.newton_g_code > 0.0) ||
      !(in.speed_of_light_code > 0.0) || !(in.max_relative_mass_step > 0.0)) {
    throw std::invalid_argument("accreteKerrThinDisk: invalid inputs");
  }
  if (!(in.speed_of_light_code * norm(in.spin_angular_momentum_code) <=
        (1.0 + k_spin_rounding) * in.newton_g_code * in.mass_code * in.mass_code)) {
    throw std::domain_error("accreteKerrThinDisk: spin |a| > 1 or non-finite");
  }
  const double axis_norm = norm(in.disk_axis);
  if (!(axis_norm > 0.0)) throw std::invalid_argument("accreteKerrThinDisk: undefined disk axis");
  const std::array<double, 3> n{in.disk_axis[0] / axis_norm, in.disk_axis[1] / axis_norm,
                                in.disk_axis[2] / axis_norm};
  KerrAccretionResult out;
  out.mass_code = in.mass_code;
  out.spin_angular_momentum_code = in.spin_angular_momentum_code;
  const double g = in.newton_g_code;
  const double c = in.speed_of_light_code;
  const double j0 = norm(in.spin_angular_momentum_code);
  if (j0 > 0.0) {
    const double cosine = (in.spin_angular_momentum_code[0] * n[0] + in.spin_angular_momentum_code[1] * n[1] +
                           in.spin_angular_momentum_code[2] * n[2]) / j0;
    if (std::abs(cosine) < 1.0 - 1.0e-9) {
      out.misaligned_rejected = true;
      return out;
    }
  }
  double remaining = in.inner_mass_code;
  while (remaining > 0.0) {
    const double m = out.mass_code;
    const double dm0 = std::min(remaining, in.max_relative_mass_step * m);
    const double j_par = out.spin_angular_momentum_code[0] * n[0] + out.spin_angular_momentum_code[1] * n[1] +
        out.spin_angular_momentum_code[2] * n[2];
    const double a = std::clamp(c * j_par / (g * m * m), -1.0, 1.0);
    const double e = kerrIscoEnergy(a);
    const double l = kerrIscoSpecificAngularMomentum(a);
    const double m_new = m + e * dm0;
    const double dj = l * g * m / c * dm0;
    for (std::size_t k = 0; k < 3; ++k) out.spin_angular_momentum_code[k] += dj * n[k];
    out.radiated_energy_code += (1.0 - e) * dm0 * c * c;
    out.mass_code = m_new;
    const double j_max = g * m_new * m_new / c;
    const double j_now = norm(out.spin_angular_momentum_code);
    if (j_now > j_max) {
      const double excess = j_now - j_max;
      for (std::size_t k = 0; k < 3; ++k) {
        const double unit = out.spin_angular_momentum_code[k] / j_now;
        out.saturation_angular_momentum_code[k] += excess * unit;
        out.spin_angular_momentum_code[k] = j_max * unit;
      }
    }
    remaining -= dm0;
    ++out.substeps;
  }
  return out;
}

BlandfordZnajekResult extractBlandfordZnajek(const BlandfordZnajekInputs& in) {
  if (!(in.mass_code > 0.0) || !(in.newton_g_code > 0.0) || !(in.speed_of_light_code > 0.0) || !(in.dt_code >= 0.0) ||
      !(in.field_angular_velocity_ratio > 0.0) || !(in.field_angular_velocity_ratio < 1.0) || !(in.kappa > 0.0)) {
    throw std::invalid_argument("extractBlandfordZnajek: invalid inputs (requires 0 < Omega_F/Omega_H < 1)");
  }
  if (!std::isfinite(in.magnetic_flux_gaussian_code) ||
      !(in.speed_of_light_code * norm(in.spin_angular_momentum_code) <=
        (1.0 + k_spin_rounding) * in.newton_g_code * in.mass_code * in.mass_code)) {
    throw std::domain_error("extractBlandfordZnajek: spin |a| > 1 or non-finite input");
  }
  BlandfordZnajekResult out;
  out.mass_code = in.mass_code;
  out.spin_angular_momentum_code = in.spin_angular_momentum_code;
  const double g = in.newton_g_code;
  const double c = in.speed_of_light_code;
  auto spin_of = [&](double m, const std::array<double, 3>& j) { return std::min(c * norm(j) / (g * m * m), 1.0); };
  out.irreducible_mass_before_code = kerrIrreducibleMass(in.mass_code, spin_of(in.mass_code, in.spin_angular_momentum_code));
  double t = 0.0;
  constexpr int k_max_substeps = 100000;
  for (int step = 0; step < k_max_substeps && t < in.dt_code; ++step) {
    const double m = out.mass_code;
    const double j = norm(out.spin_angular_momentum_code);
    const double a = spin_of(m, out.spin_angular_momentum_code);
    if (!(a > 1.0e-12) || !(j > 0.0)) break;  // zero-spin limit: no extraction
    const double r_g = g * m / (c * c);
    const double omega_h = kerrHorizonAngularVelocity(a, r_g, c);
    const double x = omega_h * r_g / c;
    const double f = 1.0 + 1.38 * x * x - 9.2 * x * x * x * x;
    const double power = in.kappa / (4.0 * core::constants::k_pi * c) * in.magnetic_flux_gaussian_code *
        in.magnetic_flux_gaussian_code * omega_h * omega_h * std::max(f, 0.0);
    if (!(power > 0.0)) break;
    const double omega_f = in.field_angular_velocity_ratio * omega_h;
    // Substep limited to 1% of the current angular momentum.
    const double h = std::min(in.dt_code - t, 0.01 * j * omega_f / power);
    const double de = power * h;
    const double dj = de / omega_f;
    for (std::size_t k = 0; k < 3; ++k) {
      const double unit = out.spin_angular_momentum_code[k] / j;
      out.spin_angular_momentum_code[k] -= dj * unit;
      out.extracted_angular_momentum_code[k] += dj * unit;
    }
    out.mass_code -= de / (c * c);
    out.extracted_energy_code += de;
    t += h;
  }
  out.irreducible_mass_after_code =
      kerrIrreducibleMass(out.mass_code, spin_of(out.mass_code, out.spin_angular_momentum_code));
  out.area_theorem_satisfied =
      out.irreducible_mass_after_code >= out.irreducible_mass_before_code * (1.0 - 1.0e-12);
  return out;
}

namespace {

using V3 = std::array<double, 3>;
[[nodiscard]] double dot3(const V3& a, const V3& b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
[[nodiscard]] V3 cross3(const V3& a, const V3& b) noexcept {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
constexpr double k_thorne_spin_cap = 0.998;
constexpr double k_antiparallel_sine = 1.0e-12;  // rounding-level tilt
constexpr double k_low_accretion_ratio = 1.0e-3;  // mdot / mdot_E, mdot_E = 16 L_E/c^2

[[nodiscard]] bool finite3(const V3& v) noexcept {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

}  // namespace

double madau2014SlimLuminosityRatio(double ratio, double spin, bool* clamped) {
  // Madau, Haardt & Dotti 2014 (arXiv:1402.6995) eq. 3; validity
  // 1e-3 < mdot/mdot_E < 500 and 0 < a < 0.998 (residuals < 7%).
  bool c = false;
  if (!(ratio >= 0.0) || !std::isfinite(ratio) || !std::isfinite(spin)) {
    throw std::invalid_argument("madau2014SlimLuminosityRatio: invalid rate ratio or spin");
  }
  if (ratio == 0.0) return 0.0;
  double r = ratio;
  if (r < 1.0e-3) { r = 1.0e-3; c = true; }
  if (r > 500.0) { r = 500.0; c = true; }
  double a = spin;
  if (a < 0.0) { a = 0.0; c = true; }
  if (a > k_thorne_spin_cap) { a = k_thorne_spin_cap; c = true; }
  const double A = std::pow(0.9663 - 0.9292 * a, -0.5639);
  const double B = std::pow(4.627 - 4.445 * a, -0.5524);
  const double C = std::pow(827.3 - 718.1 * a, -0.7060);
  const double x = 1.0 / r;  // mdot_E / mdot
  double l = A * (0.985 / (x + B) + 0.015 / (x + C));
  // Below the fit floor the luminosity is continued linearly in mdot (thin
  // regime: L proportional to mdot), never extrapolated with the fit.
  if (ratio < 1.0e-3) l *= ratio / 1.0e-3;
  if (clamped != nullptr) *clamped = c;
  return l;
}

double cenci2021AlignmentTimeMyr(double xi, double alpha, double mass_msun, double f_over_eta, double spin) {
  // Cenci et al. 2021 (arXiv:2011.06596) eq. 9.
  if (!(xi > 0.0) || !(alpha > 0.0) || !(mass_msun > 0.0) || !(f_over_eta > 0.0) || !(spin > 0.0)) {
    return std::numeric_limits<double>::infinity();
  }
  return 0.17 * std::pow(xi, -5.0 / 7.0) * std::pow(alpha, 58.0 / 35.0) * std::pow(mass_msun / 1.0e6, -2.0 / 35.0) *
      std::pow(f_over_eta, -32.0 / 35.0) * std::pow(spin, 5.0 / 7.0);
}

BhSpinIntervalResult evolveBhSpinInterval(const BhSpinIntervalInputs& in) {
  if (!(in.mass_code > 0.0) || !(in.inner_mass_code >= 0.0) || !(in.dt_code > 0.0) || !(in.newton_g_code > 0.0) ||
      !(in.speed_of_light_code > 0.0) || !(in.eddington_luminosity_per_mass_code > 0.0) ||
      !(in.msun_per_mass_code > 0.0) || !(in.myr_per_time_code > 0.0) || !(in.mechanical_fraction >= 0.0) ||
      !(in.max_relative_mass_step > 0.0) || !(in.max_alignment_step > 0.0) || in.max_substeps == 0U ||
      !(in.warp_xi > 0.0) || !(in.disk_alpha > 0.0) || (in.bz_jet && (!(in.bz_phi > 0.0) || !(in.bz_kappa > 0.0))) ||
      !std::isfinite(in.mass_code) || !std::isfinite(in.inner_mass_code) || !std::isfinite(in.dt_code) ||
      !finite3(in.spin_angular_momentum_code) || !finite3(in.disk_angular_momentum_code) ||
      !(in.speed_of_light_code * norm(in.spin_angular_momentum_code) <=
        (1.0 + k_spin_rounding) * in.newton_g_code * in.mass_code * in.mass_code)) {
    throw std::invalid_argument("evolveBhSpinInterval: invalid inputs");
  }
  const double g = in.newton_g_code;
  const double c = in.speed_of_light_code;
  const double c2 = c * c;
  BhSpinIntervalResult out;
  out.mass_code = in.mass_code;
  out.spin_angular_momentum_code = in.spin_angular_momentum_code;
  V3 jd = in.disk_angular_momentum_code;
  const double mdot = in.inner_mass_code / in.dt_code;
  auto spinOf = [&](double m, const V3& j) { return c * norm(j) / (g * m * m); };
  // Substep count: mass increment bound and alignment-time bound.
  double n_real = in.inner_mass_code / (in.max_relative_mass_step * in.mass_code);
  {
    const double a0 = std::min(spinOf(in.mass_code, out.spin_angular_momentum_code), 1.0);
    const double f_over_eta = mdot * c2 / (in.eddington_luminosity_per_mass_code * in.mass_code);
    const double tau_myr = cenci2021AlignmentTimeMyr(in.warp_xi, in.disk_alpha, in.mass_code * in.msun_per_mass_code,
                                                     f_over_eta, a0);
    if (std::isfinite(tau_myr) && norm(jd) > 0.0) {
      n_real = std::max(n_real, in.dt_code * in.myr_per_time_code / (in.max_alignment_step * tau_myr));
    }
  }
  std::uint32_t n = static_cast<std::uint32_t>(std::clamp(std::ceil(n_real), 1.0, static_cast<double>(in.max_substeps)));
  if (n_real > static_cast<double>(in.max_substeps)) out.substeps_capped = true;
  const double h = in.dt_code / n;
  const double dm0 = in.inner_mass_code / n;
  for (std::uint32_t k = 0; k < n; ++k) {
    const double m = out.mass_code;
    V3& j = out.spin_angular_momentum_code;
    const double jn = norm(j);
    const double jdn = norm(jd);
    V3 jhat{0.0, 0.0, 0.0};
    if (jn > 0.0) {
      jhat = {j[0] / jn, j[1] / jn, j[2] / jn};
    } else if (jdn > 0.0) {
      jhat = {jd[0] / jdn, jd[1] / jdn, jd[2] / jdn};
    }
    const double a = std::min(spinOf(m, j), 1.0);
    // King et al. 2005 criterion (Cenci et al. 2021 eq. 12).
    double s = 1.0;
    if (jn > 0.0 && jdn > 0.0) {
      const double cosang = dot3(j, jd) / (jn * jdn);
      if (cosang < -jdn / (2.0 * jn)) s = -1.0;
      // Exactly antiparallel: the alignment torque is a cross product and
      // vanishes, so the flow stays counter-aligned whatever |J_d| is.
      if (cosang < 0.0 && norm(cross3(j, jd)) <= k_antiparallel_sine * jn * jdn) s = -1.0;
    }
    const double signed_a = s * a;
    const double e_isco = kerrIscoEnergy(signed_a);
    const double l_isco = std::abs(kerrIscoSpecificAngularMomentum(signed_a));
    // Inflow limit: the disk must hold the angular momentum the hole takes.
    double dm = (jn > 0.0 || jdn > 0.0) ? dm0 : 0.0;
    const double dj_per_mass = s * l_isco * g * m / c;
    if (in.limit_to_disk_angular_momentum && dm > 0.0) {
      const double available = std::max(dot3(jd, jhat) * s, 0.0);
      dm = std::min(dm, available / (l_isco * g * m / c));
    }
    if (dm > 0.0) out.counter_aligned = s < 0.0;
    out.accreted_mass_code += dm;
    // Energy partition of this substep.
    const double binding = (1.0 - e_isco) * dm * c2;
    // Mechanical channels draw on the ISCO binding energy first (they are
    // fractions of dm c^2 by configuration); the radiated part is the thin
    // remainder, or the slim-fit luminosity bounded by that remainder (the
    // difference is advected through the horizon: photon trapping).
    const double requested_mech = in.mechanical_fraction * dm * c2;
    double mech = requested_mech;
    if (mech > binding) {
      mech = binding;
      out.binding_limited = true;
    }
    double radiated = binding - mech;
    // Rate actually accreted in this substep, in units of mdot_E = 16 L_E/c^2.
    const double l_edd = in.eddington_luminosity_per_mass_code * m;
    const double rate_ratio = (dm / h) / (16.0 * l_edd / c2);
    if (dm > 0.0 && rate_ratio < k_low_accretion_ratio) {
      out.low_accretion_mass_code += dm;
      out.low_accretion_time_code += h;
    }
    if (in.slim_state) {
      bool clamped = false;
      const double ratio = madau2014SlimLuminosityRatio(rate_ratio, signed_a, &clamped);
      out.slim_fit_clamped = out.slim_fit_clamped || clamped;
      radiated = std::min(ratio * l_edd * h, binding - mech);
    }
    out.radiated_energy_code += radiated;
    out.mechanical_energy_code += mech;
    out.requested_mechanical_energy_code += requested_mech;
    out.binding_energy_code += binding;
    out.advected_energy_code += binding - radiated - mech;
    out.mass_code = m + dm - (radiated + mech) / c2;
    // Accretion angular momentum (Fiacconi et al. 2018 eq. 8): what the hole
    // gains is debited from the disk.
    if (dm > 0.0) {
      for (std::size_t q = 0; q < 3; ++q) {
        const double dj = dj_per_mass * dm * jhat[q];
        j[q] += dj;
        jd[q] -= dj;
        out.disk_angular_momentum_change_code[q] -= dj;
      }
    }
    // Lense-Thirring / Bardeen-Petterson alignment torque (|J| conserving).
    // The torque uses the disk's supply rate (mdot), so a disk that cannot yet
    // supply accretion still realigns the hole. Skipped for a vanishing J.
    const double jd_now = norm(jd);
    if (norm(j) > 0.0 && jd_now > 0.0 && mdot > 0.0) {
      const V3 jdhat{jd[0] / jd_now, jd[1] / jd_now, jd[2] / jd_now};
      const double f_over_eta = mdot * c2 / (in.eddington_luminosity_per_mass_code * m);
      const double tau = cenci2021AlignmentTimeMyr(in.warp_xi, in.disk_alpha, m * in.msun_per_mass_code, f_over_eta,
                                                   std::max(a, 1.0e-12)) / in.myr_per_time_code;
      if (std::isfinite(tau) && tau > 0.0) {
        const V3 jj = j;
        const double jjn = norm(jj);
        const V3 u{jj[0] / jjn, jj[1] / jjn, jj[2] / jjn};
        const V3 c1 = cross3(u, jdhat);
        const V3 c2v = cross3(u, c1);
        const double sp = std::sin(core::constants::k_pi / 7.0);
        const double cp = std::cos(core::constants::k_pi / 7.0);
        const double w = jjn * std::min(h / tau, in.max_alignment_step);
        V3 djlt{};
        for (std::size_t q = 0; q < 3; ++q) djlt[q] = -w * (sp * c1[q] + cp * c2v[q]);
        for (std::size_t q = 0; q < 3; ++q) j[q] += djlt[q];
        // Restore |J| exactly (the explicit rotation step lengthens it at
        // second order in w); the length change is not a physical torque.
        const double jnew = norm(j);
        if (jnew > 0.0) {
          for (std::size_t q = 0; q < 3; ++q) j[q] *= jjn / jnew;
        }
        // The disk receives the opposite of the rotation actually applied to
        // the hole, so J_bh + J_disk is conserved exactly by the torque.
        for (std::size_t q = 0; q < 3; ++q) {
          const double applied = j[q] - jj[q];
          jd[q] -= applied;
          out.disk_torque_reaction_code[q] -= applied;
          out.disk_angular_momentum_change_code[q] -= applied;
        }
      }
    }
    // Thorne cap.
    {
      const double jmax = k_thorne_spin_cap * g * out.mass_code * out.mass_code / c;
      const double jnow = norm(j);
      if (jnow > jmax) {
        for (std::size_t q = 0; q < 3; ++q) {
          const double unit = j[q] / jnow;
          out.saturation_angular_momentum_code[q] += (jnow - jmax) * unit;
          j[q] = jmax * unit;
        }
      }
    }
    // Spin-powered BZ jet over the same substep.
    if (in.bz_jet && mdot > 0.0 && norm(j) > 0.0) {
      BlandfordZnajekInputs bz;
      bz.mass_code = out.mass_code;
      bz.spin_angular_momentum_code = j;
      const double r_g = g * out.mass_code / c2;
      bz.magnetic_flux_gaussian_code = in.bz_phi * std::sqrt(mdot * r_g * r_g * c);
      bz.kappa = in.bz_kappa;
      bz.field_angular_velocity_ratio = 0.5;
      bz.newton_g_code = g;
      bz.speed_of_light_code = c;
      bz.dt_code = h;
      const BlandfordZnajekResult r = extractBlandfordZnajek(bz);
      out.mass_code = r.mass_code;
      j = r.spin_angular_momentum_code;
      out.bz_energy_code += r.extracted_energy_code;
      for (std::size_t q = 0; q < 3; ++q) out.bz_angular_momentum_code[q] += r.extracted_angular_momentum_code[q];
      out.area_theorem_satisfied = out.area_theorem_satisfied && r.area_theorem_satisfied;
    }
    ++out.substeps;
  }
  {
    const double a_end = std::min(spinOf(out.mass_code, out.spin_angular_momentum_code), 1.0);
    out.final_signed_spin = out.counter_aligned ? -a_end : a_end;
  }
  return out;
}

BhRemnantResult barausseRezzollaRemnant(const BhRemnantInputs& in) {
  BhRemnantResult out;
  const double g = in.newton_g_code;
  const double c = in.speed_of_light_code;
  if (!(in.mass1_code > 0.0) || !(in.mass2_code > 0.0) || !(g > 0.0) || !(c > 0.0)) {
    out.valid = false;
    return out;
  }
  // Order m1 >= m2 (q <= 1).
  const bool swap = in.mass2_code > in.mass1_code;
  const double m1 = swap ? in.mass2_code : in.mass1_code;
  const double m2 = swap ? in.mass1_code : in.mass2_code;
  const V3 s1 = swap ? in.spin2_code : in.spin1_code;
  const V3 s2 = swap ? in.spin1_code : in.spin2_code;
  const double ln = norm(in.orbital_axis);
  if (!(ln > 0.0)) {
    out.valid = false;  // head-on / undefined orbital plane: no fit applies
    return out;
  }
  const V3 lhat{in.orbital_axis[0] / ln, in.orbital_axis[1] / ln, in.orbital_axis[2] / ln};
  const double q = m2 / m1;
  const double nu = q / ((1.0 + q) * (1.0 + q));
  V3 a1{}, a2{};
  for (std::size_t k = 0; k < 3; ++k) {
    a1[k] = c * s1[k] / (g * m1 * m1);
    a2[k] = c * s2[k] / (g * m2 * m2);
  }
  if (!(norm(a1) <= 1.0 + k_spin_rounding) || !(norm(a2) <= 1.0 + k_spin_rounding)) {
    throw std::domain_error("barausseRezzollaRemnant: component spin |a| > 1 or non-finite");
  }
  const double a1n = std::min(norm(a1), 1.0);
  const double a2n = std::min(norm(a2), 1.0);
  const double cos1 = a1n > 0.0 ? dot3(a1, lhat) / a1n : 0.0;
  const double cos2 = a2n > 0.0 ? dot3(a2, lhat) / a2n : 0.0;
  // BR2009 coefficients (eq. 3; t2 from eq. 2).
  constexpr double s4 = -0.1229, s5 = 0.4537, t0 = -2.8904, t2 = -3.5171, t3 = 2.5763;
  const double q2 = q * q;
  const double l_mag = s4 / ((1.0 + q2) * (1.0 + q2)) * (a1n * a1n + a2n * a2n * q2 * q2 + 2.0 * dot3(a1, a2) * q2) +
      (s5 * nu + t0 + 2.0) / (1.0 + q2) * (a1n * cos1 + a2n * q2 * cos2) + 2.0 * std::sqrt(3.0) + t2 * nu +
      t3 * nu * nu;
  V3 afin{};
  for (std::size_t k = 0; k < 3; ++k) {
    afin[k] = (a1[k] + a2[k] * q2 + l_mag * q * lhat[k]) / ((1.0 + q) * (1.0 + q));
  }
  double af = norm(afin);
  V3 clipped{};  // dimensionless spin removed by the cap
  if (af > k_thorne_spin_cap) {
    for (std::size_t k = 0; k < 3; ++k) clipped[k] = afin[k] * (1.0 - k_thorne_spin_cap / af);
    for (double& x : afin) x *= k_thorne_spin_cap / af;
    af = k_thorne_spin_cap;
  }
  // BMR2012 eq. 17-18 radiated energy (erratum not checked).
  constexpr double p0 = 0.04827, p1 = 0.01707;
  const double at = std::clamp((a1n * cos1 + q2 * a2n * cos2) / ((1.0 + q) * (1.0 + q)), -1.0, 1.0);
  const double e_isco = kerrIscoEnergy(at);
  const double e_frac = (1.0 - e_isco) * nu + 4.0 * nu * nu * (4.0 * p0 + 16.0 * p1 * at * (at + 1.0) + e_isco - 1.0);
  const double mtot = m1 + m2;
  out.radiated_energy_code = std::max(e_frac, 0.0) * mtot * c * c;
  out.mass_code = mtot - out.radiated_energy_code / (c * c);
  out.final_spin = af;
  for (std::size_t k = 0; k < 3; ++k) {
    out.capped_angular_momentum_code[k] = clipped[k] * g * out.mass_code * out.mass_code / c;
  }
  for (std::size_t k = 0; k < 3; ++k) out.spin_angular_momentum_code[k] = afin[k] * g * out.mass_code * out.mass_code / c;
  out.valid = std::isfinite(out.mass_code) && out.mass_code > 0.0;
  return out;
}

}  // namespace cosmosim::physics
