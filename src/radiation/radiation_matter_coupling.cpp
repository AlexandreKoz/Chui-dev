#include "cosmosim/radiation/radiation_matter_coupling.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/radiation/radiation_closure.hpp"

namespace cosmosim::radiation {
namespace {

using Vec3 = std::array<double, 3>;
[[nodiscard]] double dot(const Vec3& a, const Vec3& b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

struct GreyEval {
  double r_e = 0.0;
  double r_t = 0.0;
  Vec3 flux{};
  Vec3 momentum_change{};         // alpha G   (direct increment, E04)
  double total_energy_change = 0.0;  // alpha c G0
  double internal_energy_change = 0.0;  // rho du = dEtot - (p0.dp/rho + |dp|^2/(2 rho))
  double specific_energy = 0.0;
  bool valid = true;
};

}  // namespace

RadiationLocalResult solveGreyThermalImplicit(RadiationMatterCell& cell, double& e_rad, Vec3& g_rad, double alpha,
                                              const RadiationCouplingConstants& k) {
  RadiationLocalResult out;
  const double c = k.c_code;
  const double ch = k.c_hat_code;
  const double rho = cell.density;
  if (!(rho > 0.0) || !(cell.temperature_per_specific_energy > 0.0) || !(alpha >= 0.0) || !(e_rad >= 0.0)) {
    throw std::invalid_argument("solveGreyThermalImplicit: invalid cell state");
  }
  const double kp = rho * k.kappa_absorption_code;
  const double kf = rho * (k.kappa_absorption_code + k.kappa_scattering_code);
  const double a_rad = k.radiation_constant_code;
  const Vec3 v = cell.velocity;
  const double e0 = e_rad;
  const Vec3 f0{g_rad[0] * c / ch, g_rad[1] * c / ch, g_rad[2] * c / ch};
  const Vec3 p0{rho * v[0], rho * v[1], rho * v[2]};
  const double u0 = cell.specific_internal_energy;
  const double tpu = cell.temperature_per_specific_energy;
  // Frozen Eddington tensor D = P/E of the right-hand-side state.
  std::array<double, 9> d{};
  {
    const M1State st{e0, f0};
    const std::array<double, 9> p = m1PressureTensor(st, c);
    for (int i = 0; i < 9; ++i) d[i] = e0 > 0.0 ? p[i] / e0 : (i % 4 == 0 ? 1.0 / 3.0 : 0.0);
  }
  auto evaluate = [&](double t, double e) {
    GreyEval ev;
    const double at4 = a_rad * t * t * t * t;
    const Vec3 dv{d[0] * v[0] + d[1] * v[1] + d[2] * v[2], d[3] * v[0] + d[4] * v[1] + d[5] * v[2],
                  d[6] * v[0] + d[7] * v[1] + d[8] * v[2]};
    // Mixed-frame grey four-force to O(v/c) (He, Wibking & Krumholz 2024,
    // arXiv:2407.18304 eqs 5-6; Mihalas & Auer 2001):
    //   G0 = kP (E - aT^4) + (kF - 2 kP) v.F / c^2
    //   G  = kF F / c - kP aT^4 v / c - kF (v.P) / c - (kF - kP) v E / c
    // Pass 03 (E04): the last term previously read  - kF v E / c  (an extra
    // - kP v E / c transcription error, see the coefficient provenance
    // ledger); it is (kF - kP) in both G and the implicit flux update.
    const double denom = 1.0 + alpha * ch * kf;
    for (int i = 0; i < 3; ++i) {
      ev.flux[i] = (f0[i] + alpha * ch * (kp * at4 * v[i] + kf * e * dv[i] + (kf - kp) * v[i] * e)) / denom;
    }
    const double g0 = kp * (e - at4) + (kf - 2.0 * kp) * dot(v, ev.flux) / (c * c);
    Vec3 gm{};
    for (int i = 0; i < 3; ++i) {
      gm[i] = kf * ev.flux[i] / c - kp * at4 * v[i] / c - kf * e * dv[i] / c - (kf - kp) * v[i] * e / c;
    }
    // Pass 03 (E04): direct increments. The thermal update never forms
    // (Etot0 + dE) - |p0 + dp|^2 / (2 rho), which cancels catastrophically
    // when the kinetic energy dominates; it uses
    //   rho du = dE - (p0 . dp / rho + |dp|^2 / (2 rho)).
    for (int i = 0; i < 3; ++i) ev.momentum_change[i] = alpha * gm[i];
    ev.total_energy_change = alpha * c * g0;
    ev.internal_energy_change = ev.total_energy_change -
        (dot(p0, ev.momentum_change) / rho + dot(ev.momentum_change, ev.momentum_change) / (2.0 * rho));
    ev.specific_energy = u0 + ev.internal_energy_change / rho;
    ev.r_e = e - e0 + alpha * ch * g0;
    ev.r_t = t - ev.specific_energy * tpu;
    ev.valid = std::isfinite(ev.r_e) && std::isfinite(ev.r_t) && std::isfinite(ev.total_energy_change) &&
        std::isfinite(ev.internal_energy_change);
    return ev;
  };
  double t = cell.specific_internal_energy * tpu;
  double e = e0;
  const double t_scale = std::max(t, 1.0e-300);
  const double e_scale = std::max({e0, a_rad * t * t * t * t, 1.0e-300});
  auto norm = [&](const GreyEval& ev) { return std::max(std::abs(ev.r_e) / e_scale, std::abs(ev.r_t) / t_scale); };
  GreyEval cur = evaluate(t, e);
  for (out.iterations = 0; out.iterations < k.max_iterations; ++out.iterations) {
    out.residual = norm(cur);
    if (cur.valid && out.residual <= k.relative_tolerance) break;
    // Forward-difference Jacobian (deterministic relative steps).
    const double ht = 1.0e-7 * std::max(t, t_scale * 1.0e-6);
    const double he = 1.0e-7 * std::max(e, e_scale * 1.0e-6);
    const GreyEval et = evaluate(t + ht, e);
    const GreyEval ee = evaluate(t, e + he);
    const double j11 = (et.r_e - cur.r_e) / ht, j12 = (ee.r_e - cur.r_e) / he;
    const double j21 = (et.r_t - cur.r_t) / ht, j22 = (ee.r_t - cur.r_t) / he;
    const double det = j11 * j22 - j12 * j21;
    if (!std::isfinite(det) || det == 0.0) {
      out.converged = false;
      return out;
    }
    const double dt_step = (-cur.r_e * j22 + cur.r_t * j12) / det;
    const double de_step = (-cur.r_t * j11 + cur.r_e * j21) / det;
    double lambda = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 40; ++ls) {
      const double t_try = t + lambda * dt_step;
      const double e_try = e + lambda * de_step;
      if (t_try > 0.0 && e_try >= 0.0) {
        const GreyEval trial = evaluate(t_try, e_try);
        if (trial.valid && (norm(trial) < out.residual || norm(trial) <= k.relative_tolerance)) {
          t = t_try;
          e = e_try;
          cur = trial;
          accepted = true;
          break;
        }
      }
      lambda *= 0.5;
    }
    if (!accepted) {
      out.converged = false;
      return out;
    }
  }
  out.residual = norm(cur);
  if (!(out.residual <= k.relative_tolerance) || !(cur.specific_energy > 0.0)) {
    out.converged = false;
    return out;
  }
  out.converged = true;
  out.gas_energy_change = cur.total_energy_change;
  out.gas_internal_energy_change = cur.internal_energy_change;
  out.gas_momentum_change = cur.momentum_change;
  out.radiation_energy_change = e - e0;
  e_rad = e;
  for (int i = 0; i < 3; ++i) g_rad[i] = cur.flux[i] * ch / c;
  cell.specific_internal_energy = cur.specific_energy;
  for (int i = 0; i < 3; ++i) cell.velocity[i] = v[i] + cur.momentum_change[i] / rho;
  return out;
}

namespace {

constexpr std::array<double, k_radiation_absorber_count> k_absorber_threshold_ev{
    k_ionization_potential_hi_ev, k_ionization_potential_hei_ev, k_ionization_potential_heii_ev};

// Stage residual F(x) of the coupled backward-Euler system (see header) and
// the photon densities N'(x). Returns false on a non-finite evaluation.
struct RecombinationTerms {
  bool enabled = false;
  double h_s = 0.0;      // stage weight [s]
  double n_h = 0.0;      // total H nuclei [cm^-3]
  double n_he = 0.0;     // total He nuclei [cm^-3]
  double a_hii = 0.0;    // [cm^3 s^-1]
  double a_heii = 0.0;   // radiative + dielectronic
  double a_heiii = 0.0;
  // Recombination numbers (per cm^3 over the stage) at state x.
  [[nodiscard]] std::array<double, 3> at(const std::array<double, 3>& x) const noexcept {
    if (!enabled) return {0.0, 0.0, 0.0};
    const double hii = std::max(n_h - x[0], 0.0);
    const double heiii = std::max(n_he - x[1] - x[2], 0.0);
    const double ne = hii + x[2] + 2.0 * heiii;
    return {h_s * a_hii * ne * hii, h_s * a_heii * ne * x[2], h_s * a_heiii * ne * heiii};
  }
};

bool photochemistryResidual(const RadiationSpectralDefinition& sp, std::span<const double> n_rhs,
                            const std::array<double, 3>& b, const std::array<double, 3>& x, double coeff,
                            std::array<double, 3>& gamma, std::array<double, 3>& f,
                            const RecombinationTerms& rec = {}) {
  gamma = {0.0, 0.0, 0.0};
  for (std::size_t g = 0; g < sp.groupCount(); ++g) {
    double tau = 0.0;
    for (std::size_t a = 0; a < 3; ++a) tau += coeff * sp.groups[g].sigma_number_cm2[a] * x[a];
    const double n_new = n_rhs[g] / (1.0 + tau);
    for (std::size_t a = 0; a < 3; ++a) gamma[a] += coeff * sp.groups[g].sigma_number_cm2[a] * n_new;
  }
  const std::array<double, 3> r = rec.at(x);
  f[0] = x[0] * (1.0 + gamma[0]) - b[0] - r[0];
  f[1] = x[1] * (1.0 + gamma[1]) - b[1] - r[1];
  f[2] = x[2] * (1.0 + gamma[2]) - (b[2] + gamma[1] * x[1]) - r[2] + r[1];
  return std::isfinite(f[0]) && std::isfinite(f[1]) && std::isfinite(f[2]);
}

[[nodiscard]] bool solve3(std::array<std::array<double, 3>, 3> m, std::array<double, 3>& rhs) {
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    for (int r = col + 1; r < 3; ++r) {
      if (std::abs(m[r][col]) > std::abs(m[piv][col])) piv = r;
    }
    if (!(std::abs(m[piv][col]) > 0.0)) return false;
    std::swap(m[piv], m[col]);
    std::swap(rhs[piv], rhs[col]);
    for (int r = col + 1; r < 3; ++r) {
      const double f = m[r][col] / m[col][col];
      for (int c = col; c < 3; ++c) m[r][c] -= f * m[col][c];
      rhs[r] -= f * rhs[col];
    }
  }
  for (int r = 2; r >= 0; --r) {
    double s = rhs[r];
    for (int c = r + 1; c < 3; ++c) s -= m[r][c] * rhs[c];
    rhs[r] = s / m[r][r];
  }
  return std::isfinite(rhs[0]) && std::isfinite(rhs[1]) && std::isfinite(rhs[2]);
}

}  // namespace

PhotochemistryResult solvePhotochemistryImplicit(PhotochemistryCell& cell, const RadiationSpectralDefinition& sp,
                                                 std::span<double> e_rad, std::span<std::array<double, 3>> g_rad,
                                                 double alpha, const RadiationCouplingConstants& k,
                                                 std::span<double> scratch) {
  PhotochemistryResult out;
  const std::size_t ng = sp.groupCount();
  if (e_rad.size() != ng || g_rad.size() != ng || scratch.size() < 2U * ng) {
    throw std::invalid_argument("solvePhotochemistryImplicit: group/scratch size mismatch");
  }
  if (!(alpha >= 0.0) || !(k.c_hat_code > 0.0) || !(k.energy_density_cgs_per_code > 0.0) ||
      !(k.length_cm_per_code > 0.0) || !(cell.density_code > 0.0)) {
    throw std::invalid_argument("solvePhotochemistryImplicit: invalid stage constants");
  }
  std::span<double> n_rhs = scratch.subspan(0, ng);
  std::span<double> removed = scratch.subspan(ng, ng);
  for (std::size_t g = 0; g < ng; ++g) {
    const double eps_erg = sp.groups[g].mean_photon_energy_ev * k_ev_erg;
    if (!(eps_erg > 0.0) || !(e_rad[g] >= 0.0) || !std::isfinite(e_rad[g])) {
      throw std::invalid_argument("solvePhotochemistryImplicit: invalid group energy or mean photon energy");
    }
    n_rhs[g] = e_rad[g] * k.energy_density_cgs_per_code / eps_erg;
    removed[g] = 0.0;
  }
  const std::array<double, 3> b = cell.absorber_cm3;
  for (double v : b) {
    if (!(v >= 0.0) || !std::isfinite(v)) throw std::invalid_argument("solvePhotochemistryImplicit: invalid absorber");
  }
  const double coeff = alpha * k.c_hat_code * k.length_cm_per_code;
  RecombinationTerms rec;
  if (cell.joint_recombination) {
    if (!(cell.temperature_k > 0.0) || !(cell.hydrogen_total_cm3 >= b[0]) || !(cell.helium_total_cm3 >= b[1] + b[2]) ||
        !std::isfinite(cell.hydrogen_total_cm3 + cell.helium_total_cm3 + cell.temperature_k)) {
      throw std::invalid_argument("solvePhotochemistryImplicit: invalid joint-recombination totals/temperature");
    }
    rec.enabled = true;
    rec.h_s = alpha * k.time_s_per_code;
    rec.n_h = cell.hydrogen_total_cm3;
    rec.n_he = cell.helium_total_cm3;
    rec.a_hii = physics::rates::recombinationHII(cell.temperature_k);
    rec.a_heii = physics::rates::recombinationHeII(cell.temperature_k) + physics::rates::dielectronicHeII(cell.temperature_k);
    rec.a_heiii = physics::rates::recombinationHeIII(cell.temperature_k);
  }
  const std::array<double, 3> upper = rec.enabled
      ? std::array<double, 3>{rec.n_h, rec.n_he, rec.n_he}
      : std::array<double, 3>{b[0], b[1], b[2] + b[1]};
  const double scale = std::max({b[0] + b[1] + b[2], 1.0e-300});
  std::array<double, 3> x = b;
  std::array<double, 3> gamma{};
  std::array<double, 3> f{};
  if (!photochemistryResidual(sp, n_rhs, b, x, coeff, gamma, f, rec)) return out;
  auto norm = [&](const std::array<double, 3>& v) {
    return std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])}) / scale;
  };
  double res = norm(f);
  const std::uint32_t max_it = std::max<std::uint32_t>(k.max_iterations, 8U);
  while (res > k.relative_tolerance && out.iterations < max_it) {
    ++out.iterations;
    // Finite-difference Jacobian (3 x 3, bounded cost per cell).
    std::array<std::array<double, 3>, 3> jac{};
    for (std::size_t j = 0; j < 3; ++j) {
      std::array<double, 3> xp = x;
      const double hstep = std::max(1.0e-7 * std::abs(x[j]), 1.0e-12 * scale);
      xp[j] += hstep;
      std::array<double, 3> gp{};
      std::array<double, 3> fp{};
      if (!photochemistryResidual(sp, n_rhs, b, xp, coeff, gp, fp, rec)) return out;
      for (std::size_t i = 0; i < 3; ++i) jac[i][j] = (fp[i] - f[i]) / hstep;
    }
    std::array<double, 3> step{-f[0], -f[1], -f[2]};
    if (!solve3(jac, step)) return out;
    double lambda = 1.0;
    bool accepted = false;
    for (int bt = 0; bt < 30; ++bt) {
      std::array<double, 3> xt{};
      for (std::size_t i = 0; i < 3; ++i) xt[i] = std::clamp(x[i] + lambda * step[i], 0.0, upper[i]);
      std::array<double, 3> gt{};
      std::array<double, 3> ft{};
      if (photochemistryResidual(sp, n_rhs, b, xt, coeff, gt, ft, rec) && norm(ft) < res) {
        x = xt;
        gamma = gt;
        f = ft;
        res = norm(ft);
        accepted = true;
        break;
      }
      lambda *= 0.5;
    }
    if (!accepted) break;
  }
  out.residual = res;
  if (!(res <= k.relative_tolerance)) return out;  // converged = false: caller rejects the substep

  // Exactly-once exchange from the final x (see header).
  std::array<double, 3> sink{};
  for (std::size_t g = 0; g < ng; ++g) {
    double tau = 0.0;
    for (std::size_t a = 0; a < 3; ++a) tau += coeff * sp.groups[g].sigma_number_cm2[a] * x[a];
    const double n_new = n_rhs[g] / (1.0 + tau);
    for (std::size_t a = 0; a < 3; ++a) sink[a] += coeff * sp.groups[g].sigma_number_cm2[a] * x[a] * n_new;
  }
  // Recombinations at the final state (exactly once, same numbers on the
  // gas side; joint mode only). They add to the atoms available to the
  // photon sinks of this stage.
  const std::array<double, 3> recomb = rec.at(x);
  std::array<double, 3> cap{1.0, 1.0, 1.0};
  if (sink[0] > b[0] + recomb[0]) cap[0] = (b[0] + recomb[0]) / sink[0];
  if (sink[1] > b[1] + recomb[1]) cap[1] = (b[1] + recomb[1]) / sink[1];
  const double heii_available = b[2] + cap[1] * sink[1] + recomb[2] - recomb[1];
  if (sink[2] > heii_available) cap[2] = heii_available / sink[2];
  for (std::size_t a = 0; a < 3; ++a) {
    if (cap[a] < 1.0) ++out.capped_absorbers;
  }
  const double ch2 = k.c_hat_code * k.c_hat_code;
  for (std::size_t g = 0; g < ng; ++g) {
    double tau = 0.0;
    for (std::size_t a = 0; a < 3; ++a) tau += coeff * sp.groups[g].sigma_number_cm2[a] * x[a];
    const double n_new = n_rhs[g] / (1.0 + tau);
    const double eps_ev = sp.groups[g].mean_photon_energy_ev;
    double removed_g = 0.0;
    for (std::size_t a = 0; a < 3; ++a) {
      const double ev = cap[a] * coeff * sp.groups[g].sigma_number_cm2[a] * x[a] * n_new;
      if (!(ev > 0.0)) continue;
      removed_g += ev;
      out.events_cm3[a] += ev;
      const double e_abs_ev = sp.groups[g].absorbed_energy_per_ionization_ev[a];
      out.ionization_energy_erg_cm3 += ev * k_absorber_threshold_ev[a] * k_ev_erg;
      out.photoheating_erg_cm3 += ev * std::max(e_abs_ev - k_absorber_threshold_ev[a], 0.0) * k_ev_erg;
      out.representation_energy_erg_cm3 +=
          ev * (eps_ev - std::max(e_abs_ev, k_absorber_threshold_ev[a])) * k_ev_erg;
    }
    // removed_g <= n_rhs tau/(1+tau) < n_rhs: never more photons than present.
    removed[g] = removed_g;
    const double keep = n_rhs[g] > 0.0 ? (n_rhs[g] - removed_g) / n_rhs[g] : 1.0;
    e_rad[g] = (n_rhs[g] - removed_g) * eps_ev * k_ev_erg / k.energy_density_cgs_per_code;
    for (int i = 0; i < 3; ++i) {
      const double dg = g_rad[g][i] * (1.0 - keep);
      g_rad[g][i] -= dg;
      out.gas_momentum_change[i] += dg / ch2;
    }
    out.photons_absorbed_cm3 += removed_g;
  }
  cell.absorber_cm3[0] = b[0] - out.events_cm3[0] + recomb[0];
  cell.absorber_cm3[1] = b[1] - out.events_cm3[1] + recomb[1];
  cell.absorber_cm3[2] = b[2] + out.events_cm3[1] - out.events_cm3[2] + recomb[2] - recomb[1];
  out.recombinations_cm3 = recomb;
  out.recombination_emission_erg_cm3 = (recomb[0] * k_absorber_threshold_ev[0] + recomb[1] * k_absorber_threshold_ev[1] +
                                        recomb[2] * k_absorber_threshold_ev[2]) * k_ev_erg;
  out.ionization_energy_erg_cm3 -= out.recombination_emission_erg_cm3;
  for (std::size_t a = 0; a < 3; ++a) {
    // Round-off of the cap (relative 1e-15) only; never a silent floor.
    if (cell.absorber_cm3[a] < 0.0) {
      if (cell.absorber_cm3[a] < -1.0e-12 * scale) {
        out.converged = false;
        return out;
      }
      cell.absorber_cm3[a] = 0.0;
    }
  }
  // Impulse kinetic energy, drawn from the cell's photoheating.
  const double rho = cell.density_code;
  double ke0 = 0.0;
  double ke1 = 0.0;
  for (int i = 0; i < 3; ++i) {
    ke0 += cell.momentum_code[i] * cell.momentum_code[i];
    const double p1 = cell.momentum_code[i] + out.gas_momentum_change[i];
    ke1 += p1 * p1;
    cell.momentum_code[i] = p1;
  }
  out.pressure_work_erg_cm3 = 0.5 * (ke1 - ke0) / rho * k.energy_density_cgs_per_code;
  out.converged = true;
  return out;
}

}  // namespace cosmosim::radiation
