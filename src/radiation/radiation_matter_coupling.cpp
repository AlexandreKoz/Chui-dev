#include "cosmosim/radiation/radiation_matter_coupling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/physics/radiation_background.hpp"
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
// Recombinations and collisional ionizations of one stage at a fixed
// temperature (per cm^3 over the stage). Disabled: pure photo-ionization.
struct ReactionTerms {
  bool enabled = false;
  double h_s = 0.0;      // stage weight [s]
  double n_h = 0.0;      // total H nuclei [cm^-3]
  double n_he = 0.0;     // total He nuclei [cm^-3]
  double n_e_extra = 0.0;
  std::array<double, 3> recombination{};  // [cm^3 s^-1] into HI, HeI, HeII
  std::array<double, 3> collisional{};    // [cm^3 s^-1] out of HI, HeI, HeII

  void setTemperature(double t) {
    namespace rates = physics::rates;
    recombination = {rates::recombinationHIICaseBFerland1992(t),
                     rates::recombinationHeIICaseB(t) + rates::dielectronicHeII(t), rates::recombinationHeIIICaseB(t)};
    collisional = {rates::collisionalIonizationHI(t), rates::collisionalIonizationHeI(t),
                   rates::collisionalIonizationHeII(t)};
  }
  [[nodiscard]] double electrons(const std::array<double, 3>& x) const noexcept {
    return std::max(n_h - x[0], 0.0) + x[2] + 2.0 * std::max(n_he - x[1] - x[2], 0.0) + n_e_extra;
  }
  [[nodiscard]] std::array<double, 3> recombinations(const std::array<double, 3>& x) const noexcept {
    if (!enabled) return {0.0, 0.0, 0.0};
    const double hii = std::max(n_h - x[0], 0.0);
    const double heiii = std::max(n_he - x[1] - x[2], 0.0);
    const double ne = electrons(x);
    return {h_s * recombination[0] * ne * hii, h_s * recombination[1] * ne * x[2],
            h_s * recombination[2] * ne * heiii};
  }
  [[nodiscard]] std::array<double, 3> collisions(const std::array<double, 3>& x) const noexcept {
    if (!enabled) return {0.0, 0.0, 0.0};
    const double ne = electrons(x);
    return {h_s * collisional[0] * ne * x[0], h_s * collisional[1] * ne * x[1], h_s * collisional[2] * ne * x[2]};
  }
};

// Photo-ionizations per absorber over the stage, at the photon densities that
// the absorbers x leave behind.
[[nodiscard]] std::array<double, 3> photoRates(const RadiationSpectralDefinition& sp, std::span<const double> n_rhs,
                                               const std::array<double, 3>& x, double coeff) {
  std::array<double, 3> gamma{};
  for (std::size_t g = 0; g < sp.groupCount(); ++g) {
    double tau = 0.0;
    for (std::size_t a = 0; a < 3; ++a) tau += coeff * sp.groups[g].sigma_number_cm2[a] * x[a];
    const double n_new = n_rhs[g] / (1.0 + tau);
    for (std::size_t a = 0; a < 3; ++a) gamma[a] += coeff * sp.groups[g].sigma_number_cm2[a] * n_new;
  }
  return gamma;
}

bool photochemistryResidual(const RadiationSpectralDefinition& sp, std::span<const double> n_rhs,
                            const std::array<double, 3>& b, const std::array<double, 3>& x, double coeff,
                            std::array<double, 3>& f) {
  const std::array<double, 3> gamma = photoRates(sp, n_rhs, x, coeff);
  f[0] = x[0] * (1.0 + gamma[0]) - b[0];
  f[1] = x[1] * (1.0 + gamma[1]) - b[1];
  f[2] = x[2] * (1.0 + gamma[2]) - (b[2] + gamma[1] * x[1]);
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

// Joint mode, one evaluation at the absorbers x and fixed thermal energy.
// With every rate (photo-ionization, T, n_e) taken at x, the backward-Euler
// species equations are linear: `fixed` is their solution. It is non-negative
// and within the H and He totals for any x, so no cap or clamp is ever
// applied to a solution. `residual` is the equations' own defect at x and
// `limit` what it must not exceed.
struct JointEvaluation {
  std::array<double, 3> fixed{};
  std::array<double, 3> residual{};
  std::array<double, 3> limit{};
  double temperature_k = 0.0;

  [[nodiscard]] bool converged() const noexcept {
    return std::abs(residual[0]) <= limit[0] && std::abs(residual[1]) <= limit[1] &&
        std::abs(residual[2]) <= limit[2];
  }
};

struct JointSystem {
  const RadiationSpectralDefinition& sp;
  std::span<const double> n_rhs;
  std::array<double, 3> b{};
  double coeff = 0.0;
  double thermal_energy_erg_cm3 = 0.0;
  double n_particles_fixed = 0.0;  // particles other than electrons
  double relative_tolerance = 0.0;
  ReactionTerms reactions;
  std::array<double, 3> background_gamma_s{};
  bool background_self_shielding = false;

  // Self-shielding factor of the UV background at temperature t.
  [[nodiscard]] double backgroundShield(double t) const {
    if (!background_self_shielding || !(background_gamma_s[0] > 0.0)) return 1.0;
    return physics::rahmati2013ShieldingFactor(reactions.n_h, t, background_gamma_s[0]);
  }

  // T and the rates use the electrons of x, or *held_ne when it is given (used
  // only while the electron density is being bracketed).
  [[nodiscard]] bool evaluate(const std::array<double, 3>& x, const double* held_ne, JointEvaluation& out) {
    const double ne = held_ne != nullptr ? *held_ne : reactions.electrons(x);
    out.temperature_k = (2.0 / 3.0) * thermal_energy_erg_cm3 /
        (physics::k_boltzmann_erg_per_k * (n_particles_fixed + ne));
    if (!(out.temperature_k > 0.0) || !std::isfinite(out.temperature_k)) return false;
    reactions.setTemperature(out.temperature_k);
    const std::array<double, 3> gamma = photoRates(sp, n_rhs, x, coeff);
    const double h = reactions.h_s;
    std::array<double, 3> ion{};   // out of HI, HeI, HeII
    std::array<double, 3> rec{};   // into HI, HeI, HeII, per parent ion
    const double shield = backgroundShield(out.temperature_k);
    for (std::size_t a = 0; a < 3; ++a) {
      ion[a] = gamma[a] + h * reactions.collisional[a] * ne + h * shield * background_gamma_s[a];
      rec[a] = h * reactions.recombination[a] * ne;
    }
    const double n_h = reactions.n_h;
    const double n_he = reactions.n_he;
    const double heiii_old = std::max(n_he - b[1] - b[2], 0.0);
    out.fixed[0] = (b[0] + rec[0] * n_h) / (1.0 + ion[0] + rec[0]);
    // Helium: HeI <-> HeII <-> HeIII solved directly for HeII.
    const double heii = (b[2] + ion[1] * b[1] / (1.0 + ion[1]) + rec[2] * heiii_old / (1.0 + rec[2])) /
        (1.0 + ion[2] / (1.0 + rec[2]) + rec[1] / (1.0 + ion[1]));
    out.fixed[1] = (b[1] + rec[1] * heii) / (1.0 + ion[1]);
    out.fixed[2] = heii;

    const double hii = std::max(n_h - x[0], 0.0);
    const double heiii = std::max(n_he - x[1] - x[2], 0.0);
    out.residual[0] = x[0] * (1.0 + ion[0]) - b[0] - rec[0] * hii;
    out.residual[1] = x[1] * (1.0 + ion[1]) - b[1] - rec[1] * x[2];
    out.residual[2] = x[2] * (1.0 + ion[2] + rec[1]) - b[2] - ion[1] * x[1] - rec[2] * heiii;
    // The tolerance is relative to the smaller of the populations an equation
    // connects (and never above the absorbers'): a change that is small next
    // to the neutrals can be all of a trace ionization, which collisions then
    // multiply over many substeps. In a stiff cell the terms of an equation are
    // many orders larger and their double precision round-off exceeds that; the
    // limit is never below it.
    constexpr double round_off = 64.0 * std::numeric_limits<double>::epsilon();
    const double absorbers = b[0] + b[1] + b[2];
    auto target = [&](double p, double q) { return relative_tolerance * std::min({p, q, absorbers}); };
    out.limit[0] = std::max(target(x[0], hii), round_off * (b[0] + x[0] * (1.0 + ion[0]) + rec[0] * n_h));
    out.limit[1] = std::max(target(x[1], x[2]), round_off * (b[1] + x[1] * (1.0 + ion[1]) + rec[1] * n_he));
    out.limit[2] = std::max(target(x[2], x[1] + heiii), round_off * (b[2] + x[2] * (1.0 + ion[2] + rec[1]) + ion[1] * x[1] +
                                                 rec[2] * n_he));
    return std::isfinite(out.fixed[0] + out.fixed[1] + out.fixed[2]) &&
        std::isfinite(out.residual[0] + out.residual[1] + out.residual[2]);
  }

  // Damped Newton from x. With the electrons following x it works on
  // x - fixed(x). With them held it works on the equations' residual, which
  // rises with each absorber (more absorbers take more photons in total), so it
  // does not stall where shielding makes fixed(x) steeper than x.
  [[nodiscard]] bool newton(std::array<double, 3>& x, const double* held_ne, std::uint32_t max_it,
                            std::uint32_t& count, JointEvaluation& cur) {
    const double n_total = std::max(reactions.n_h + reactions.n_he, 1.0e-300);
    auto distance = [&](const std::array<double, 3>& at, const JointEvaluation& ev) {
      if (held_ne != nullptr) {
        return (std::abs(ev.residual[0]) + std::abs(ev.residual[1]) + std::abs(ev.residual[2])) / n_total;
      }
      return (std::abs(at[0] - ev.fixed[0]) + std::abs(at[1] - ev.fixed[1]) + std::abs(at[2] - ev.fixed[2])) / n_total;
    };
    if (!evaluate(x, held_ne, cur)) return false;
    for (std::uint32_t it = 0U; !cur.converged() && it < max_it; ++it) {
      ++count;
      std::array<std::array<double, 3>, 3> jac{};
      for (std::size_t j = 0; j < 3; ++j) {
        std::array<double, 3> xp = x;
        double hstep = std::max(1.0e-7 * std::abs(x[j]), 1.0e-12 * n_total);
        // Difference into the feasible set: past a total n_e stops changing.
        const bool beyond = j == 0 ? x[0] + hstep > reactions.n_h : x[1] + x[2] + hstep > reactions.n_he;
        if (beyond && x[j] >= hstep) hstep = -hstep;
        xp[j] += hstep;
        JointEvaluation shifted;
        if (!evaluate(xp, held_ne, shifted)) return false;
        for (std::size_t i = 0; i < 3; ++i) {
          jac[i][j] = held_ne != nullptr ? (shifted.residual[i] - cur.residual[i]) / hstep
                                         : (i == j ? 1.0 : 0.0) - (shifted.fixed[i] - cur.fixed[i]) / hstep;
        }
      }
      std::array<double, 3> step{cur.fixed[0] - x[0], cur.fixed[1] - x[1], cur.fixed[2] - x[2]};
      if (held_ne != nullptr) step = {-cur.residual[0], -cur.residual[1], -cur.residual[2]};
      const bool have_step = solve3(jac, step);
      const double before = distance(x, cur);
      bool accepted = false;
      double lambda = 1.0;
      for (int bt = 0; have_step && bt < 30 && !accepted; ++bt, lambda *= 0.5) {
        std::array<double, 3> xt{};
        for (std::size_t i = 0; i < 3; ++i) xt[i] = std::max(x[i] + lambda * step[i], 0.0);
        xt[0] = std::min(xt[0], reactions.n_h);
        if (xt[1] + xt[2] > reactions.n_he) {
          const double shrink = reactions.n_he / (xt[1] + xt[2]);
          xt[1] *= shrink;
          xt[2] *= shrink;
        }
        JointEvaluation trial;
        if (evaluate(xt, held_ne, trial) && (trial.converged() || distance(xt, trial) < before)) {
          x = xt;
          cur = trial;
          accepted = true;
        }
      }
      if (!accepted) {
        // At round-off the distance cannot fall further; take the linear
        // solution itself, which the next test judges.
        x = cur.fixed;
        if (!evaluate(x, held_ne, cur)) return false;
      }
    }
    return cur.converged();
  }

  // Full-stage solution. Newton from x is tried first. It can fail where
  // collisional ionization runs away within one stage and the solution lies
  // far from the start; the electron density is then bracketed between the
  // start and the first sign change of electrons(species(n_e)) - n_e, which
  // exists because that difference is >= 0 with no electrons from H and He and
  // <= 0 with all of them.
  [[nodiscard]] bool solve(std::array<double, 3>& x, std::uint32_t max_it, std::uint32_t& count,
                           JointEvaluation& cur) {
    std::array<double, 3> trial = x;
    if (newton(trial, nullptr, max_it, count, cur)) {
      x = trial;
      return true;
    }
    const double n_total = std::max(reactions.n_h + reactions.n_he, 1.0e-300);
    const double ne_min = reactions.n_e_extra;
    const double ne_max = ne_min + reactions.n_h + 2.0 * reactions.n_he;
    std::array<double, 3> at = b;
    double excess = 0.0;
    bool solved = false;
    // Species at a held electron density, and whether that already solves the
    // full system.
    auto probe = [&](double ne) -> bool {
      JointEvaluation held;
      if (!newton(at, &ne, max_it, count, held)) return false;
      excess = reactions.electrons(at) - ne;
      if (!evaluate(at, nullptr, cur)) return false;
      solved = cur.converged();
      return true;
    };
    double near = reactions.electrons(b);
    if (!probe(near)) return false;
    double f_near = excess;
    const bool upward = excess > 0.0;
    double step = std::max(std::abs(excess), 1.0e-12 * n_total);
    double far = near;
    double f_far = f_near;
    for (int grow = 0; grow < 200 && !solved; ++grow, step *= 2.0) {
      far = upward ? std::min(near + step, ne_max) : std::max(near - step, ne_min);
      if (!probe(far)) return false;
      f_far = excess;
      if (upward ? f_far <= 0.0 : f_far >= 0.0) break;
      if (far == ne_min || far == ne_max) return false;
      near = far;
      f_near = f_far;
    }
    // Bisection, then Newton on the full system once the bracket is narrow.
    for (int it = 0; it < 200 && !solved; ++it) {
      const double mid = 0.5 * (near + far);
      if (!probe(mid)) return false;
      if ((excess > 0.0) == (f_near > 0.0)) {
        near = mid;
        f_near = excess;
      } else {
        far = mid;
        f_far = excess;
      }
      if (!solved && std::abs(far - near) <= 1.0e-3 * std::max(near, far)) {
        std::array<double, 3> polished = at;
        JointEvaluation full;
        if (newton(polished, nullptr, max_it, count, full)) {
          at = polished;
          cur = full;
          solved = true;
        }
      }
    }
    if (solved) x = at;
    return solved;
  }
};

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
  std::span<double> kept = scratch.subspan(ng, ng);
  const double matter_per_moment = k.c_code / k.c_hat_code;
  for (std::size_t g = 0; g < ng; ++g) {
    const double eps_erg = sp.groups[g].mean_photon_energy_ev * k_ev_erg;
    if (!(eps_erg > 0.0) || !(e_rad[g] >= 0.0) || !std::isfinite(e_rad[g])) {
      throw std::invalid_argument("solvePhotochemistryImplicit: invalid group energy or mean photon energy");
    }
    // Reduced light speed (spec: matter receives c G^0 while the radiation
    // moments evolve with c_hat, invariant E_gas + (c/c_hat) E_rad). Sources
    // credit (c_hat/c) of the emission, so each photon removed from a moment
    // stands for c/c_hat photons absorbed by matter. The solve works in
    // matter photons; the moments are converted back on exit.
    n_rhs[g] = matter_per_moment * e_rad[g] * k.energy_density_cgs_per_code / eps_erg;
    kept[g] = n_rhs[g];
  }
  const std::array<double, 3> b = cell.absorber_cm3;
  for (double v : b) {
    if (!(v >= 0.0) || !std::isfinite(v)) throw std::invalid_argument("solvePhotochemistryImplicit: invalid absorber");
  }
  const double coeff = alpha * k.c_hat_code * k.length_cm_per_code;
  ReactionTerms reactions;
  if (cell.joint_recombination) {
    // Absorbers may exceed their nuclei total only by round-off.
    constexpr double slack = 1.0 + 1.0e-12;
    if (!(cell.thermal_energy_erg_cm3 > 0.0) || !(cell.hydrogen_total_cm3 * slack >= b[0]) ||
        !(cell.helium_total_cm3 * slack >= b[1] + b[2]) || !(cell.other_particles_cm3 >= 0.0) ||
        !std::isfinite(cell.hydrogen_total_cm3 + cell.helium_total_cm3 + cell.thermal_energy_erg_cm3 +
                       cell.extra_electron_cm3)) {
      throw std::invalid_argument("solvePhotochemistryImplicit: invalid joint-chemistry totals/energy");
    }
    reactions.enabled = true;
    reactions.h_s = alpha * k.time_s_per_code;
    reactions.n_h = cell.hydrogen_total_cm3;
    reactions.n_he = cell.helium_total_cm3;
    reactions.n_e_extra = cell.extra_electron_cm3;
  }
  const std::array<double, 3> upper{b[0], b[1], b[2] + b[1]};
  // Without reactions the residual is relative to the absorbers.
  const double scale = std::max({b[0] + b[1] + b[2], 1.0e-300});
  const std::uint32_t max_it = std::max<std::uint32_t>(k.max_iterations, 8U);
  std::array<double, 3> x = b;
  double res = 0.0;
  // Photo-ionization only: damped Newton for the three absorber densities.
  // False: not converged.
  auto solveSpecies = [&]() -> bool {
    auto norm = [&](const std::array<double, 3>& v) {
      return std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])}) / scale;
    };
    std::array<double, 3> f{};
    if (!photochemistryResidual(sp, n_rhs, b, x, coeff, f)) return false;
    res = norm(f);
    for (std::uint32_t it = 0U; res > k.relative_tolerance && it < max_it; ++it) {
      ++out.iterations;
      // Finite-difference Jacobian (3 x 3, bounded cost per cell).
      std::array<std::array<double, 3>, 3> jac{};
      for (std::size_t j = 0; j < 3; ++j) {
        std::array<double, 3> xp = x;
        const double hstep = std::max(1.0e-7 * std::abs(x[j]), 1.0e-12 * scale);
        xp[j] += hstep;
        std::array<double, 3> fp{};
        if (!photochemistryResidual(sp, n_rhs, b, xp, coeff, fp)) return false;
        for (std::size_t i = 0; i < 3; ++i) jac[i][j] = (fp[i] - f[i]) / hstep;
      }
      std::array<double, 3> step{-f[0], -f[1], -f[2]};
      if (!solve3(jac, step)) return false;
      double lambda = 1.0;
      bool accepted = false;
      for (int bt = 0; bt < 30; ++bt) {
        std::array<double, 3> xt{};
        for (std::size_t i = 0; i < 3; ++i) xt[i] = std::clamp(x[i] + lambda * step[i], 0.0, upper[i]);
        std::array<double, 3> ft{};
        if (photochemistryResidual(sp, n_rhs, b, xt, coeff, ft) && norm(ft) < res) {
          x = xt;
          f = ft;
          res = norm(ft);
          accepted = true;
          break;
        }
        lambda *= 0.5;
      }
      if (!accepted) break;
    }
    return res <= k.relative_tolerance;
  };

  // Every exchange of the stage, formed once from the absorber state x (and,
  // in joint mode, the temperature); nothing is mutated here.
  struct Exchange {
    std::array<double, 3> events{};
    std::array<double, 3> collisions{};
    std::array<double, 3> recombinations{};
    std::array<double, 3> caps{1.0, 1.0, 1.0};
    std::array<double, 3> momentum{};
    double photons = 0.0;
    double photoheating = 0.0;
    double ionization = 0.0;
    double representation = 0.0;
    double pressure_work = 0.0;
    double cooling = 0.0;
    double collisional_energy = 0.0;
    std::array<double, 3> background{};
    double background_heat = 0.0;
    double background_energy = 0.0;
  };
  const double rho = cell.density_code;
  const double ch2 = k.c_hat_code * k.c_hat_code;
  auto exchangeAt = [&](double temperature_k) {
    Exchange ex;
    std::array<double, 3> sink{};
    for (std::size_t g = 0; g < ng; ++g) {
      double tau = 0.0;
      for (std::size_t a = 0; a < 3; ++a) tau += coeff * sp.groups[g].sigma_number_cm2[a] * x[a];
      const double n_new = n_rhs[g] / (1.0 + tau);
      for (std::size_t a = 0; a < 3; ++a) sink[a] += coeff * sp.groups[g].sigma_number_cm2[a] * x[a] * n_new;
    }
    auto& cap = ex.caps;
    if (!reactions.enabled) {
      if (sink[0] > b[0]) cap[0] = b[0] / sink[0];
      if (sink[1] > b[1]) cap[1] = b[1] / sink[1];
      const double heii_available = b[2] + cap[1] * sink[1];
      if (sink[2] > heii_available) cap[2] = heii_available / sink[2];
    } else {
      // Reactions at the final state x. The photo-ionizations are fixed by the
      // photons, so each pair of levels is closed on the larger of its
      // recombinations and collisional ionizations: the species then balance
      // exactly and no count is negative.
      reactions.setTemperature(temperature_k);
      const std::array<double, 3> rec = reactions.recombinations(x);
      const std::array<double, 3> coll = reactions.collisions(x);
      const double heiii_old = std::max(reactions.n_he - b[1] - b[2], 0.0);
      const double heiii = std::max(reactions.n_he - x[1] - x[2], 0.0);
      // Recombinations minus collisional ionizations of each stage.
      // Ionizations by the UV background (external photons) are fixed by x.
      const double shield = cell.background_self_shielding && cell.background_gamma_s[0] > 0.0
          ? physics::rahmati2013ShieldingFactor(reactions.n_h, temperature_k, cell.background_gamma_s[0])
          : 1.0;
      for (std::size_t a = 0; a < 3; ++a) {
        ex.background[a] = reactions.h_s * shield * cell.background_gamma_s[a] * x[a];
        ex.background_heat += reactions.h_s * shield * cell.background_heat_erg_s[a] * x[a];
        ex.background_energy += ex.background[a] * k_absorber_threshold_ev[a] * k_ev_erg;
      }
      const std::array<double, 3> net{x[0] - b[0] + sink[0] + ex.background[0],
                                      x[1] - b[1] + sink[1] + ex.background[1],
                                      heiii_old - heiii + sink[2] + ex.background[2]};
      for (std::size_t a = 0; a < 3; ++a) {
        ex.recombinations[a] = net[a] >= 0.0 ? coll[a] + net[a] : rec[a];
        ex.collisions[a] = net[a] >= 0.0 ? coll[a] : rec[a] - net[a];
        ex.collisional_energy += ex.collisions[a] * k_absorber_threshold_ev[a] * k_ev_erg;
      }
    }
    for (std::size_t g = 0; g < ng; ++g) {
      double tau = 0.0;
      for (std::size_t a = 0; a < 3; ++a) tau += coeff * sp.groups[g].sigma_number_cm2[a] * x[a];
      const double n_new = n_rhs[g] / (1.0 + tau);
      const double eps_ev = sp.groups[g].mean_photon_energy_ev;
      double removed_g = 0.0;
      // Photons that stay, formed without subtracting from n_rhs: in an
      // optically thick cell n_rhs - removed loses all precision and leaves
      // |F| > c E, because the flux is scaled by the surviving fraction.
      double kept_g = n_new;
      for (std::size_t a = 0; a < 3; ++a) {
        const double ev = cap[a] * coeff * sp.groups[g].sigma_number_cm2[a] * x[a] * n_new;
        if (!(ev > 0.0)) continue;
        removed_g += ev;
        kept_g += (1.0 - cap[a]) * coeff * sp.groups[g].sigma_number_cm2[a] * x[a] * n_new;
        ex.events[a] += ev;
        const double e_abs_ev = sp.groups[g].absorbed_energy_per_ionization_ev[a];
        ex.ionization += ev * k_absorber_threshold_ev[a] * k_ev_erg;
        ex.photoheating += ev * std::max(e_abs_ev - k_absorber_threshold_ev[a], 0.0) * k_ev_erg;
        ex.representation += ev * (eps_ev - std::max(e_abs_ev, k_absorber_threshold_ev[a])) * k_ev_erg;
      }
      // removed_g <= n_rhs tau/(1+tau) < n_rhs: never more photons than present.
      kept[g] = removed_g > 0.0 ? std::min(kept_g, n_rhs[g]) : n_rhs[g];
      const double keep = n_rhs[g] > 0.0 ? kept[g] / n_rhs[g] : 1.0;
      for (int i = 0; i < 3; ++i) ex.momentum[i] += g_rad[g][i] * (1.0 - keep) / ch2;
      ex.photons += removed_g;
    }
    double ke0 = 0.0;
    double ke1 = 0.0;
    for (int i = 0; i < 3; ++i) {
      ke0 += cell.momentum_code[i] * cell.momentum_code[i];
      const double p1 = cell.momentum_code[i] + ex.momentum[i];
      ke1 += p1 * p1;
    }
    ex.pressure_work = 0.5 * (ke1 - ke0) / rho * k.energy_density_cgs_per_code;
    if (reactions.enabled) {
      physics::RateEnvironment env;
      env.temperature_k = temperature_k;
      env.case_b_recombination = true;
      env.redshift = cell.redshift;
      env.t_cmb0_k = cell.compton_t_cmb0_k;
      physics::NetworkState n{};
      auto at = [&](physics::ChemicalSpecies s) -> double& { return n[static_cast<std::size_t>(s)]; };
      at(physics::ChemicalSpecies::kHI) = x[0];
      at(physics::ChemicalSpecies::kHII) = std::max(reactions.n_h - x[0], 0.0);
      at(physics::ChemicalSpecies::kHeI) = x[1];
      at(physics::ChemicalSpecies::kHeII) = x[2];
      at(physics::ChemicalSpecies::kHeIII) = std::max(reactions.n_he - x[1] - x[2], 0.0);
      const physics::CoolingHeatingTerms terms =
          physics::cooling::primordial(env, n, physics::k_hybrid_species_count, reactions.electrons(x));
      // Collisional ionization is booked above from the capped numbers.
      ex.cooling = reactions.h_s * (terms.radiative_cooling - terms.heating);
    }
    return ex;
  };

  Exchange ex;
  if (!reactions.enabled) {
    if (!solveSpecies()) {
      out.residual = res;
      return out;  // converged = false: caller rejects the substep
    }
    ex = exchangeAt(0.0);
  } else {
    // Outer solve for the thermal energy: g(e) = e - e^rhs - gain(e). The
    // bracket is grown from e^rhs, so the root nearest the start is taken.
    const double e_rhs = cell.thermal_energy_erg_cm3;
    JointSystem joint{sp, n_rhs, b, coeff, 0.0,
                      reactions.n_h + reactions.n_he + cell.other_particles_cm3, k.relative_tolerance, reactions,
                      cell.background_gamma_s, cell.background_self_shielding};
    auto evaluate = [&](double e, double& g) -> bool {
      joint.thermal_energy_erg_cm3 = e;
      JointEvaluation state;
      const bool solved = joint.solve(x, max_it, out.iterations, state);
      res = std::max({std::abs(state.residual[0]), std::abs(state.residual[1]), std::abs(state.residual[2])}) /
          std::max(b[0] + b[1] + b[2], 1.0e-300);
      if (!solved) return false;
      ex = exchangeAt(state.temperature_k);
      cell.temperature_k = state.temperature_k;
      g = e - e_rhs -
          (ex.photoheating + ex.background_heat - ex.pressure_work - ex.collisional_energy - ex.cooling);
      return std::isfinite(g);
    };
    auto closeEnough = [&](double e, double g) { return std::abs(g) <= 1.0e-10 * std::max(e, e_rhs); };
    double lo = e_rhs;
    double hi = e_rhs;
    double g_lo = 0.0;
    double g_hi = 0.0;
    double g = 0.0;
    if (!evaluate(e_rhs, g)) return out;
    double e = e_rhs;
    if (!closeEnough(e, g)) {
      g_lo = g_hi = g;
      bool bracketed = false;
      for (int grow = 0; grow < 200 && !bracketed; ++grow) {
        if (g > 0.0) {
          hi = lo;
          g_hi = g_lo;
          lo *= 0.7;
          if (!evaluate(lo, g_lo)) return out;
          bracketed = g_lo <= 0.0;
        } else {
          lo = hi;
          g_lo = g_hi;
          hi *= 1.5;
          if (!evaluate(hi, g_hi)) return out;
          bracketed = g_hi >= 0.0;
        }
      }
      if (!bracketed) return out;
      // Illinois (modified regula falsi): keeps the bracket.
      int side = 0;
      bool done = false;
      for (int it = 0; it < 100 && !done; ++it) {
        e = hi - g_hi * (hi - lo) / (g_hi - g_lo);
        if (!(e > lo && e < hi)) e = 0.5 * (lo + hi);
        if (!evaluate(e, g)) return out;
        done = closeEnough(e, g) || hi - lo <= 1.0e-12 * hi;
        if (g > 0.0) {
          hi = e;
          g_hi = g;
          if (side == 1) g_lo *= 0.5;
          side = 1;
        } else {
          lo = e;
          g_lo = g;
          if (side == -1) g_hi *= 0.5;
          side = -1;
        }
      }
      if (!done) return out;
    }
    cell.thermal_energy_erg_cm3 =
        e_rhs + ex.photoheating + ex.background_heat - ex.pressure_work - ex.collisional_energy - ex.cooling;
    if (!(cell.thermal_energy_erg_cm3 > 0.0)) return out;
  }
  out.residual = res;

  out.events_cm3 = ex.events;
  out.collisions_cm3 = ex.collisions;
  out.photons_absorbed_cm3 = ex.photons / matter_per_moment;  // moment photons
  out.photoheating_erg_cm3 = ex.photoheating;
  out.ionization_energy_erg_cm3 = ex.ionization + ex.collisional_energy + ex.background_energy;
  out.background_cm3 = ex.background;
  out.background_heating_erg_cm3 = ex.background_heat;
  out.representation_energy_erg_cm3 = ex.representation;
  out.transported_ionization_energy_erg_cm3 = ex.ionization;
  out.collisional_energy_erg_cm3 = ex.collisional_energy;
  out.cooling_energy_erg_cm3 = ex.cooling;
  for (std::size_t a = 0; a < 3; ++a) {
    if (ex.caps[a] < 1.0) ++out.capped_absorbers;
  }
  for (std::size_t g = 0; g < ng; ++g) {
    const double eps_ev = sp.groups[g].mean_photon_energy_ev;
    const double keep = n_rhs[g] > 0.0 ? kept[g] / n_rhs[g] : 1.0;
    e_rad[g] = kept[g] / matter_per_moment * eps_ev * k_ev_erg / k.energy_density_cgs_per_code;
    // Scaled, not reduced by subtraction: in a thick cell keep is tiny and the
    // round-off of the input flux would leave it outside the light cone.
    for (int i = 0; i < 3; ++i) g_rad[g][i] *= keep;
  }
  out.gas_momentum_change = ex.momentum;
  const std::array<double, 3> recomb = ex.recombinations;
  const std::array<double, 3> ionized{out.events_cm3[0] + out.collisions_cm3[0],
                                      out.events_cm3[1] + out.collisions_cm3[1],
                                      out.events_cm3[2] + out.collisions_cm3[2]};
  if (reactions.enabled) {
    cell.absorber_cm3 = x;  // non-negative and within the totals by construction
  } else {
    cell.absorber_cm3[0] = b[0] - ionized[0];
    cell.absorber_cm3[1] = b[1] - ionized[1];
    cell.absorber_cm3[2] = b[2] + ionized[1] - ionized[2];
  }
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
  for (int i = 0; i < 3; ++i) cell.momentum_code[i] += out.gas_momentum_change[i];
  out.pressure_work_erg_cm3 = ex.pressure_work;
  out.converged = true;
  return out;
}

}  // namespace cosmosim::radiation
