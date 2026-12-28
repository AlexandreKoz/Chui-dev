// CHUI-EXT-PHYS-REF-v1 CR04-b spectral two-moment transport. Corrective pass
// 04 (A01-12) rewritten in continuation v02 (A04-01..03): conservative
// spatial moment kernel with no gas-work term, adiabatic/streaming work in
// momentum space, donor flux-moment transport, governed preallocated
// workspace and dry-run/commit atomicity. Source only: NOT_RUN / NOT_QUALIFIED.

#include "cosmosim/cosmic_rays/cosmic_ray_spectral_two_moment.hpp"

#include "internal/cosmic_ray_bin_evacuation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cosmosim::cosmic_rays {
namespace {

constexpr double k_pi = 3.14159265358979323846;
constexpr double k_four_pi = 4.0 * k_pi;

[[nodiscard]] double kineticOf(double p, double rest) { return (std::sqrt(1.0 + p * p) - 1.0) * rest; }

constexpr std::array<double, 8> k_gl16_x{0.0950125098376374, 0.2816035507792589, 0.4580167776572274,
                                         0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
                                         0.9445750230732326, 0.9894009349916499};
constexpr std::array<double, 8> k_gl16_w{0.1894506104550685, 0.1826034150449236, 0.1691565193950025,
                                         0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
                                         0.0622535239386479, 0.0271524594117541};

// int_lo^hi g(p) dp: 4 panels of 16-point Gauss-Legendre in ln p.
template <class G>
[[nodiscard]] double integrateLogP(double lo, double hi, const G& g) {
  const double l0 = std::log(lo);
  const double width = (std::log(hi) - l0) / 4.0;
  double sum = 0.0;
  for (int panel = 0; panel < 4; ++panel) {
    const double mid = l0 + width * (panel + 0.5);
    for (std::size_t i = 0; i < 8U; ++i) {
      for (const double sign : {-1.0, 1.0}) {
        const double p = std::exp(mid + 0.5 * width * sign * k_gl16_x[i]);
        sum += 0.5 * width * k_gl16_w[i] * g(p) * p;
      }
    }
  }
  return sum;
}

[[nodiscard]] std::uint64_t product(std::uint64_t a, std::uint64_t b) {
  return core::checkedMemoryBytesMultiply(a, b, "CR spectral two-moment bytes");
}

// ------------------------------------------------------------ grid helpers
struct Topo {
  const CrGrid& g;
  [[nodiscard]] bool active(std::size_t a) const noexcept { return g.n[a] > 1U; }
  // Neighbour index along axis a by step s (+1/-1). Periodic wraps;
  // reflecting returns the cell itself across the wall (zero difference).
  [[nodiscard]] std::size_t step(std::size_t c, std::size_t a, int s) const noexcept {
    std::array<std::size_t, 3> ijk{c % g.n[0], (c / g.n[0]) % g.n[1], c / (g.n[0] * g.n[1])};
    const std::size_t n = g.n[a];
    if (s > 0) {
      if (ijk[a] + 1U < n) {
        ++ijk[a];
      } else if (g.boundary == CrBoundary::kPeriodic) {
        ijk[a] = 0U;
      }
    } else {
      if (ijk[a] > 0U) {
        --ijk[a];
      } else if (g.boundary == CrBoundary::kPeriodic) {
        ijk[a] = n - 1U;
      }
    }
    return g.index(ijk[0], ijk[1], ijk[2]);
  }
  [[nodiscard]] bool wallFace(std::size_t c, std::size_t a) const noexcept {
    const std::array<std::size_t, 3> ijk{c % g.n[0], (c / g.n[0]) % g.n[1], c / (g.n[0] * g.n[1])};
    return g.boundary == CrBoundary::kReflecting && ijk[a] + 1U == g.n[a];
  }
};

[[nodiscard]] double lane(std::span<const double> v, std::size_t c, double fallback = 0.0) {
  return v.empty() ? fallback : v[c];
}

// Face gradient of scalar s at the + face of c along axis a (neighbour q):
// normal difference and MC-limited transverse differences (Sharma & Hammett
// 2007 limited form, as the CR02 kernel).
[[nodiscard]] std::array<double, 3> faceGradient(const Topo& t, std::span<const double> s, std::size_t c,
                                                 std::size_t q, std::size_t a) {
  std::array<double, 3> g{0.0, 0.0, 0.0};
  g[a] = (s[q] - s[c]) / t.g.dx[a];
  for (std::size_t b = 0; b < 3U; ++b) {
    if (b == a || !t.active(b)) continue;
    const double dx = t.g.dx[b];
    const double c1 = (s[t.step(c, b, +1)] - s[c]) / dx;
    const double c2 = (s[c] - s[t.step(c, b, -1)]) / dx;
    const double q1 = (s[t.step(q, b, +1)] - s[q]) / dx;
    const double q2 = (s[q] - s[t.step(q, b, -1)]) / dx;
    g[b] = mcLimiter(c1, c2, q1, q2);
  }
  return g;
}

[[nodiscard]] std::array<double, 3> unitField(const CrMediumView& m, std::size_t c, std::size_t q, double threshold,
                                              bool& weak) {
  std::array<double, 3> b{0.5 * (lane(m.bx, c) + lane(m.bx, q)), 0.5 * (lane(m.by, c) + lane(m.by, q)),
                          0.5 * (lane(m.bz, c) + lane(m.bz, q))};
  const double mag = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
  weak = !(mag > threshold) || mag == 0.0;
  if (weak) return {0.0, 0.0, 0.0};
  return {b[0] / mag, b[1] / mag, b[2] / mag};
}

struct MomentCoefficients {
  CrDiffusionModel diffusion;
  double reduced_speed = 0.0;
  double cfl = 0.4;
};

// One moment M over dt (in place on m / f), spatial operator S only. The gas
// force uses the (optional) per-cell phi lane; streaming direction uses the
// gradient of the CR pressure lane (all bins stream in the same direction).
// `excess` (cells entries, required with phi) is scratch for H = F_avg - F_eq
// on every + face: the force needs all axes' flux at once (D10).
// Returns false on negativity or a face-limit violation (outputs then
// partially updated: callers use trial lanes only).
// Continuation v03 (A05-04): the energy moment advects ENTHALPY, F^E_eq =
// (E + P) w with (E + P)/E = 1 + phi/3 per cell (`enthalpy`, empty for the
// number moment: F^N_eq = N w). The face exchange w . impulse is computed
// ONCE here and accumulated per cell into `exchange` (energy per volume the
// gas gains over dt); it is NOT applied to the gas energy here: the
// momentum-space operator converts it into the CR work and the gas receives
// exactly that realized work (single discrete transfer authority).
[[nodiscard]] bool momentStep(const Topo& t, std::span<double> m, std::span<std::array<double, 3>> f,
                              std::span<double> updated, const CrMediumView& medium, std::span<const double> pressure,
                              std::span<const double> phi, std::span<const double> enthalpy,
                              const MomentCoefficients& k, double dt, CrGasExchange* gas,
                              std::span<double> exchange, std::span<std::array<double, 3>> excess,
                              CrSpectralTwoMomentReport& report) {
  const CrGrid& grid = t.g;
  const std::size_t n = grid.cells();
  double rate = 0.0;
  for (std::size_t a = 0; a < 3U; ++a) {
    if (t.active(a)) rate += k.reduced_speed / grid.dx[a];
  }
  const std::size_t substeps = std::max<std::size_t>(1U, static_cast<std::size_t>(std::ceil(dt * rate / k.cfl)));
  const double h = dt / static_cast<double>(substeps);
  const double cr2 = k.reduced_speed * k.reduced_speed;
  const bool streaming = !medium.streaming_speed.empty() && !pressure.empty();
  const std::array<std::span<const double>, 3> u{medium.ux, medium.uy, medium.uz};
  for (std::size_t step = 0; step < substeps; ++step) {
    // Everything about the + face of c along a that does not depend on F.
    struct Face {
      std::size_t q = 0;
      std::array<double, 3> b{}, g{};
      bool weak = false;
      double diffusive = 0.0, kappa_n = 0.0, w = 0.0;
    };
    const auto face_at = [&](std::size_t c, std::size_t a) {
      Face face;
      face.q = t.step(c, a, +1);
      const std::size_t q = face.q;
      face.b = unitField(medium, c, q, k.diffusion.weak_field_threshold, face.weak);
      const auto& b = face.b;
      face.g = faceGradient(t, m, c, q, a);
      const auto& g = face.g;
      if (face.weak) {
        face.kappa_n = k.diffusion.kappa_isotropic_weak;
        face.diffusive = -face.kappa_n * g[a];
      } else {
        const double bg = b[0] * g[0] + b[1] * g[1] + b[2] * g[2];
        face.diffusive =
            -k.diffusion.kappa_parallel * b[a] * bg - k.diffusion.kappa_perpendicular * (g[a] - b[a] * bg);
        face.kappa_n =
            b[a] * b[a] * k.diffusion.kappa_parallel + (1.0 - b[a] * b[a]) * k.diffusion.kappa_perpendicular;
      }
      double v_st = 0.0;
      if (streaming && !face.weak) {
        const auto gp = faceGradient(t, pressure, c, q, a);
        const double bgp = b[0] * gp[0] + b[1] * gp[1] + b[2] * gp[2];
        const double vs = 0.5 * (medium.streaming_speed[c] + medium.streaming_speed[q]);
        v_st = -vs * b[a] * (bgp > 0.0 ? 1.0 : (bgp < 0.0 ? -1.0 : 0.0));
      }
      face.w = 0.5 * (lane(u[a], c) + lane(u[a], q)) + v_st;
      return face;
    };
    // 1. Face fluxes: exact relaxation toward the frozen target (in place:
    //    each face update reads only its own previous value and M).
    for (std::size_t c = 0; c < n; ++c) {
      for (std::size_t a = 0; a < 3U; ++a) {
        if (!excess.empty()) excess[c][a] = 0.0;
        if (!t.active(a) || t.wallFace(c, a)) {
          f[c][a] = 0.0;
          continue;
        }
        const Face face = face_at(c, a);
        const std::size_t up = face.w > 0.0 ? c : face.q;
        const double m_up = m[up] * (enthalpy.empty() ? 1.0 : enthalpy[up]);
        const double f_eq = m_up * face.w;
        const double f_target = f_eq + face.diffusive;
        const double f_pre = f[c][a];
        double f_post = f_target;
        double avg_minus_eq = face.diffusive;  // F_avg - F_eq in the instantaneous limit
        if (face.kappa_n > 0.0) {
          const double x = h * cr2 / (3.0 * face.kappa_n);
          f_post = f_target + (f_pre - f_target) * std::exp(-x);
          const double avg_factor = x > 1.0e-12 ? -std::expm1(-x) / x : 1.0 - 0.5 * x;
          avg_minus_eq = face.diffusive + (f_pre - f_target) * avg_factor;
        }
        f[c][a] = f_post;
        if (!excess.empty()) excess[c][a] = avg_minus_eq;
        report.max_speed_ratio = std::max(report.max_speed_ratio, std::abs(face.w) / k.reduced_speed);
      }
    }
    // 1b. Gas impulse and face exchange (M is still the opening value).
    if (!phi.empty() && (gas != nullptr || !exchange.empty())) {
      if (excess.size() != n) throw std::logic_error("CR spectral two-moment: force needs the flux scratch lane");
      // Pressure of the bin, P_b = phi_b M / 3.
      const auto bin_pressure = [&](std::size_t c) { return phi[c] * m[c] / 3.0; };
      for (std::size_t c = 0; c < n; ++c) {
        for (std::size_t a = 0; a < 3U; ++a) {
          if (!t.active(a) || t.wallFace(c, a)) continue;
          const Face face = face_at(c, a);
          const std::size_t q = face.q;
          const double phi_face = 0.5 * (phi[c] + phi[q]);
          double force = 0.0;
          if (face.weak) {
            force = face.kappa_n > 0.0 ? phi_face * excess[c][a] / (3.0 * face.kappa_n) : -phi_face * face.g[a] / 3.0;
          } else {
            std::array<double, 3> big_h{};
            std::array<double, 3> grad_p{};
            for (std::size_t d = 0; d < 3U; ++d) {
              if (d == a) {
                big_h[d] = excess[c][a];
                grad_p[d] = (bin_pressure(q) - bin_pressure(c)) / grid.dx[d];
              } else if (t.active(d)) {
                // Mean of the four d-faces around this a-face.
                double sum_h = 0.0;
                double sum_p = 0.0;
                for (const std::size_t cell : {c, q}) {
                  const std::size_t lo = t.step(cell, d, -1);
                  const std::size_t hi = t.step(cell, d, +1);
                  sum_h += excess[cell][d];
                  if (lo != cell) sum_h += excess[lo][d];  // lo == cell: low wall, zero flux
                  sum_p += (bin_pressure(hi) - bin_pressure(lo)) / (2.0 * grid.dx[d]);
                }
                big_h[d] = 0.25 * sum_h;
                grad_p[d] = 0.5 * sum_p;
              } else {
                const double bg = face.b[0] * face.g[0] + face.b[1] * face.g[1] + face.b[2] * face.g[2];
                big_h[d] = -(k.diffusion.kappa_parallel - k.diffusion.kappa_perpendicular) * face.b[d] * bg;
              }
            }
            if (k.diffusion.kappa_parallel > 0.0) {
              force = obliqueFaceForce(face.b, a, big_h, grad_p, k.diffusion.kappa_parallel, phi_face);
            } else {
              force = -grad_p[a];
            }
          }
          const double impulse = h * force;
          const double energy = face.w * impulse;
          if (gas != nullptr) {
            std::array<std::vector<double>*, 3> mom{&gas->momentum_x, &gas->momentum_y, &gas->momentum_z};
            (*mom[a])[c] += 0.5 * impulse;
            (*mom[a])[q] += 0.5 * impulse;
          }
          if (!exchange.empty()) {
            exchange[c] += 0.5 * energy;
            exchange[q] += 0.5 * energy;
          }
          report.exchange_energy += energy * grid.cellVolume();
        }
      }
    }
    // 2. Conservative moment update (no source term).
    for (std::size_t c = 0; c < n; ++c) {
      double div = 0.0;
      for (std::size_t a = 0; a < 3U; ++a) {
        if (!t.active(a)) continue;
        const std::size_t lo = t.step(c, a, -1);
        const bool wall_low = grid.boundary == CrBoundary::kReflecting && lo == c;
        const double f_low = wall_low ? 0.0 : f[lo][a];
        div += (f[c][a] - f_low) / grid.dx[a];
      }
      updated[c] = m[c] - h * div;
      if (!(updated[c] >= 0.0) || !std::isfinite(updated[c])) return false;
    }
    std::copy(updated.begin(), updated.end(), m.begin());
    ++report.substeps;
  }
  // Face limit |F| <= c_r max(M_c, M_q).
  for (std::size_t c = 0; c < n; ++c) {
    for (std::size_t a = 0; a < 3U; ++a) {
      if (!t.active(a)) continue;
      const std::size_t q = t.step(c, a, +1);
      if (!std::isfinite(f[c][a]) ||
          std::abs(f[c][a]) > k.reduced_speed * std::max(m[c], m[q]) * (1.0 + 1.0e-12) +
                                  std::numeric_limits<double>::min()) {
        return false;
      }
    }
  }
  ++report.moment_steps;
  return true;
}

}  // namespace

// ------------------------------------------------------------ settings/state
CrDiffusionModel CrSpectralDiffusionLaw::at(double p) const {
  if (!(p > 0.0) || !(p_reference > 0.0) || kappa_reference < 0.0 || perpendicular_fraction < 0.0) {
    throw std::invalid_argument("CR spectral diffusion law needs p, p_reference > 0 and kappa >= 0");
  }
  CrDiffusionModel model;
  model.kappa_parallel = kappa_reference * std::pow(p / p_reference, momentum_index);
  model.kappa_perpendicular = perpendicular_fraction * model.kappa_parallel;
  model.weak_field_threshold = weak_field_threshold;
  model.kappa_isotropic_weak = model.kappa_parallel;  // declared weak-field model: isotropic kappa_par
  return model;
}

CrSpectralTwoMomentState::CrSpectralTwoMomentState(CrMomentumGrid grid, CrSpectralTwoMomentSettings settings,
                                                   std::size_t cells, core::MemoryGovernor* governor)
    : m_grid(std::move(grid)), m_settings(settings), m_cells(cells) {
  m_grid.validate();
  if (m_settings.spectrum.representation != CrSpectralRepresentation::kPiecewisePowerLaw) {
    throw std::invalid_argument("spectral two-moment transport needs number AND energy per bin (piecewise power law)");
  }
  if (!(m_settings.reduced_speed > 0.0) || !(m_settings.cfl > 0.0)) {
    throw std::invalid_argument("spectral two-moment transport needs c_r > 0 and cfl > 0");
  }
  const std::uint64_t bytes = bytesFor(m_grid.bins(), cells);
  if (governor != nullptr) {
    m_reservation = governor->reserve(core::MemoryClass::kCanonicalPersistent, bytes, "cosmic_ray_spectral_two_moment");
  }
  const std::size_t values = m_grid.bins() * cells;
  m_number.assign(values, 0.0);
  m_energy.assign(values, 0.0);
  m_number_flux.assign(values, {0.0, 0.0, 0.0});
  m_energy_flux.assign(values, {0.0, 0.0, 0.0});
  if (m_reservation.pending()) m_reservation.commit();
}

std::uint64_t CrSpectralTwoMomentState::bytesFor(std::size_t bins, std::size_t cells) {
  return product(product(product(bins, cells), 8U), sizeof(double));
}

std::span<double> CrSpectralTwoMomentState::number(std::size_t b) { return {m_number.data() + b * m_cells, m_cells}; }
std::span<double> CrSpectralTwoMomentState::energy(std::size_t b) { return {m_energy.data() + b * m_cells, m_cells}; }
std::span<std::array<double, 3>> CrSpectralTwoMomentState::numberFlux(std::size_t b) {
  return {m_number_flux.data() + b * m_cells, m_cells};
}
std::span<std::array<double, 3>> CrSpectralTwoMomentState::energyFlux(std::size_t b) {
  return {m_energy_flux.data() + b * m_cells, m_cells};
}
std::span<const double> CrSpectralTwoMomentState::number(std::size_t b) const {
  return {m_number.data() + b * m_cells, m_cells};
}
std::span<const double> CrSpectralTwoMomentState::energy(std::size_t b) const {
  return {m_energy.data() + b * m_cells, m_cells};
}
std::span<const std::array<double, 3>> CrSpectralTwoMomentState::numberFlux(std::size_t b) const {
  return {m_number_flux.data() + b * m_cells, m_cells};
}
std::span<const std::array<double, 3>> CrSpectralTwoMomentState::energyFlux(std::size_t b) const {
  return {m_energy_flux.data() + b * m_cells, m_cells};
}

CrPowerLawBin CrSpectralTwoMomentState::reconstruct(std::size_t b, std::size_t cell) const {
  return reconstructPowerLaw(m_grid.edges.at(b), m_grid.edges.at(b + 1U), m_number[b * m_cells + cell],
                             m_energy[b * m_cells + cell], crSpeciesRestEnergyJ(m_settings.spectrum.species),
                             m_settings.spectrum.q_min, m_settings.spectrum.q_max);
}

double CrSpectralTwoMomentState::binPressure(std::size_t b, std::size_t cell) const {
  const CrPowerLawBin bin = reconstruct(b, cell);
  if (!bin.realizable) throw std::runtime_error("CR spectral two-moment: unrealizable bin moments");
  if (bin.f0 == 0.0) return 0.0;
  return powerLawPressure(m_grid.edges[b], m_grid.edges[b + 1U], bin.q, bin.f0,
                          crSpeciesRestEnergyJ(m_settings.spectrum.species));
}

double CrSpectralTwoMomentState::totalNumber() const {
  double sum = 0.0;
  for (const double v : m_number) sum += v;
  return sum;
}

double CrSpectralTwoMomentState::totalEnergy() const {
  double sum = 0.0;
  for (const double v : m_energy) sum += v;
  return sum;
}

bool CrSpectralTwoMomentState::realizable(const CrGrid& grid) const {
  if (grid.cells() != m_cells) return false;
  const Topo t{grid};
  const double rest = crSpeciesRestEnergyJ(m_settings.spectrum.species);
  const double c_r = m_settings.reduced_speed;
  for (std::size_t b = 0; b < m_grid.bins(); ++b) {
    const std::size_t base = b * m_cells;
    for (std::size_t c = 0; c < m_cells; ++c) {
      if (!crBinRealizable(m_grid.edges[b], m_grid.edges[b + 1U], m_number[base + c], m_energy[base + c], rest)) {
        return false;
      }
      for (std::size_t a = 0; a < 3U; ++a) {
        if (!t.active(a)) continue;
        const std::size_t q = t.step(c, a, +1);
        const double limit_n = c_r * std::max(m_number[base + c], m_number[base + q]) * (1.0 + 1.0e-12);
        const double limit_e = c_r * std::max(m_energy[base + c], m_energy[base + q]) * (1.0 + 1.0e-12);
        if (!std::isfinite(m_number_flux[base + c][a]) || !std::isfinite(m_energy_flux[base + c][a]) ||
            std::abs(m_number_flux[base + c][a]) > limit_n + std::numeric_limits<double>::min() ||
            std::abs(m_energy_flux[base + c][a]) > limit_e + std::numeric_limits<double>::min()) {
          return false;
        }
      }
    }
  }
  return true;
}

// ------------------------------------------------------------ workspace
std::uint64_t CrSpectralWorkspace::bytesFor(std::size_t cells, std::size_t bins) {
  const std::uint64_t lanes = product(product(cells, k_cell_lanes), sizeof(double));
  // per-bin kappa momenta (2 x bins) + per-cell spectra (cell_a 8 x bins
  // scratch, cell_b 32 x bins: load, mid (work -> loss split), own cell and
  // neighbour) = 42 x bins doubles.
  const std::uint64_t per_bin = product(product(bins, 42U), sizeof(double));
  return core::checkedMemoryBytesAdd(lanes, per_bin, "CR spectral workspace");
}

CrSpectralWorkspace::CrSpectralWorkspace(std::size_t n_cells, std::size_t n_bins, core::MemoryGovernor* governor)
    : cells(n_cells), bins(n_bins) {
  const std::uint64_t bytes = bytesFor(n_cells, n_bins);
  if (governor != nullptr) {
    reservation = governor->reserve(core::MemoryClass::kScratchArena, bytes, "cosmic_ray_spectral_workspace");
  }
  trial_n.assign(n_cells, 0.0);
  trial_e.assign(n_cells, 0.0);
  updated.assign(n_cells, 0.0);
  force_scale.assign(n_cells, 0.0);
  pressure.assign(n_cells, 0.0);
  rate.assign(n_cells, 0.0);
  exchange.assign(n_cells, 0.0);
  enthalpy.assign(n_cells, 1.0);
  staged_gas.resize(n_cells);
  trial_fn.assign(n_cells, {0.0, 0.0, 0.0});
  trial_fe.assign(n_cells, {0.0, 0.0, 0.0});
  kappa_momentum_n.assign(n_bins, 0.0);
  kappa_momentum_e.assign(n_bins, 0.0);
  cell_a.assign(8U * n_bins, 0.0);
  cell_b.assign(32U * n_bins, 0.0);
  if (reservation.pending()) reservation.commit();
}

namespace {

void requireWorkspace(const CrSpectralWorkspace& ws, const CrSpectralTwoMomentState& state, const CrGrid& grid) {
  if (grid.cells() != state.cells() || ws.cells != state.cells() || ws.bins != state.bins()) {
    throw std::invalid_argument("CR spectral workspace/grid/state sizes differ");
  }
  if (grid.boundary == CrBoundary::kOutflow) throw std::invalid_argument("CR spectral transport refuses outflow");
}

void requireGas(const CrGasExchange* gas, std::size_t cells) {
  if (gas == nullptr) return;
  if (gas->energy.size() != cells || gas->momentum_x.size() != cells || gas->momentum_y.size() != cells ||
      gas->momentum_z.size() != cells) {
    throw std::invalid_argument("CR spectral gas exchange accumulators must have one entry per cell");
  }
}

// Total CR pressure per cell (all bins) into ws.pressure.
void fillPressure(const CrSpectralTwoMomentState& state, CrSpectralWorkspace& ws) {
  std::fill(ws.pressure.begin(), ws.pressure.end(), 0.0);
  for (std::size_t b = 0; b < state.bins(); ++b) {
    for (std::size_t c = 0; c < state.cells(); ++c) ws.pressure[c] += state.binPressure(b, c);
  }
}

// Representative momenta of the number and energy moments of bin b
// (domain-aggregated reconstruction; declared finite-bin-width assignment).
[[nodiscard]] std::array<double, 2> representativeMomenta(const CrSpectralTwoMomentState& state, std::size_t b) {
  const double lo = state.grid().edges[b];
  const double hi = state.grid().edges[b + 1U];
  double n = 0.0;
  double e = 0.0;
  for (const double v : state.number(b)) n += v;
  for (const double v : state.energy(b)) e += v;
  const double rest = crSpeciesRestEnergyJ(state.settings().spectrum.species);
  const CrPowerLawBin bin =
      reconstructPowerLaw(lo, hi, n, e, rest, state.settings().spectrum.q_min, state.settings().spectrum.q_max);
  if (!bin.realizable || bin.f0 == 0.0) return {std::sqrt(lo * hi), std::sqrt(lo * hi)};
  const auto f = [&](double p) { return std::pow(p / lo, -bin.q); };
  const double num_w = integrateLogP(lo, hi, [&](double p) { return p * p * f(p); });
  const double num_p = integrateLogP(lo, hi, [&](double p) { return p * p * p * f(p); });
  const double en_w = integrateLogP(lo, hi, [&](double p) { return p * p * f(p) * kineticOf(p, rest); });
  const double en_p = integrateLogP(lo, hi, [&](double p) { return p * p * p * f(p) * kineticOf(p, rest); });
  return {num_w > 0.0 ? num_p / num_w : std::sqrt(lo * hi), en_w > 0.0 ? en_p / en_w : std::sqrt(lo * hi)};
}

}  // namespace

bool advanceSpectralTwoMomentSpatial(const CrGrid& grid, CrSpectralTwoMomentState& state, const CrMediumView& medium,
                                     double dt, CrSpectralWorkspace& ws, CrSpectralTwoMomentReport& report,
                                     CrGasExchange* gas) {
  requireWorkspace(ws, state, grid);
  requireGas(gas, state.cells());
  if (!(dt > 0.0)) throw std::invalid_argument("CR spectral step needs dt > 0");
  const Topo t{grid};
  const std::size_t nb = state.bins();
  const std::size_t nc = state.cells();
  const double rest = crSpeciesRestEnergyJ(state.settings().spectrum.species);
  for (std::size_t b = 0; b < nb; ++b) {
    const auto momenta = representativeMomenta(state, b);
    ws.kappa_momentum_n[b] = momenta[0];
    ws.kappa_momentum_e[b] = momenta[1];
  }
  fillPressure(state, ws);  // streaming direction: grad of the total CR pressure (opening state)
  const auto coefficients = [&](double p) {
    MomentCoefficients k;
    k.diffusion = state.settings().diffusion.at(p);
    k.reduced_speed = state.settings().reduced_speed;
    k.cfl = state.settings().cfl;
    return k;
  };
  const auto fill_phi = [&](std::size_t b) {
    for (std::size_t c = 0; c < nc; ++c) {
      const double e = state.energy(b)[c];
      ws.force_scale[c] = e > 0.0 ? 3.0 * state.binPressure(b, c) / e : 0.0;
      ws.enthalpy[c] = 1.0 + ws.force_scale[c] / 3.0;  // (E + P_b) / E
    }
  };
  // The gas momentum accumulators are touched only in the commit pass; the
  // exchange lane is rebuilt for this call.
  std::fill(ws.exchange.begin(), ws.exchange.end(), 0.0);
  // Phase 1: dry run of every bin and both moments into trial lanes; pair
  // realizability per bin. Nothing outside the workspace changes.
  CrSpectralTwoMomentReport dry{};
  for (std::size_t b = 0; b < nb; ++b) {
    fill_phi(b);
    std::copy(state.number(b).begin(), state.number(b).end(), ws.trial_n.begin());
    std::copy(state.numberFlux(b).begin(), state.numberFlux(b).end(), ws.trial_fn.begin());
    std::copy(state.energy(b).begin(), state.energy(b).end(), ws.trial_e.begin());
    std::copy(state.energyFlux(b).begin(), state.energyFlux(b).end(), ws.trial_fe.begin());
    if (!momentStep(t, ws.trial_n, ws.trial_fn, ws.updated, medium, ws.pressure, {}, {},
                    coefficients(ws.kappa_momentum_n[b]), dt, nullptr, {}, {}, dry) ||
        !momentStep(t, ws.trial_e, ws.trial_fe, ws.updated, medium, ws.pressure, {}, ws.enthalpy,
                    coefficients(ws.kappa_momentum_e[b]), dt, nullptr, {}, {}, dry)) {
      return false;
    }
    for (std::size_t c = 0; c < nc; ++c) {
      if (!crBinRealizable(state.grid().edges[b], state.grid().edges[b + 1U], ws.trial_n[c], ws.trial_e[c], rest)) {
        return false;
      }
    }
  }
  // Phase 2: deterministic recomputation with gas bookkeeping, then commit.
  // Same arithmetic on the same opening values, no allocation: it cannot
  // fail where the dry run succeeded (logic_error otherwise).
  for (std::size_t b = 0; b < nb; ++b) {
    fill_phi(b);
    std::copy(state.number(b).begin(), state.number(b).end(), ws.trial_n.begin());
    std::copy(state.numberFlux(b).begin(), state.numberFlux(b).end(), ws.trial_fn.begin());
    std::copy(state.energy(b).begin(), state.energy(b).end(), ws.trial_e.begin());
    std::copy(state.energyFlux(b).begin(), state.energyFlux(b).end(), ws.trial_fe.begin());
    if (!momentStep(t, ws.trial_n, ws.trial_fn, ws.updated, medium, ws.pressure, {}, {},
                    coefficients(ws.kappa_momentum_n[b]), dt, nullptr, {}, {}, report)) {
      throw std::logic_error("CR spectral two-moment: commit recomputation diverged from the dry run");
    }
    std::copy(ws.trial_n.begin(), ws.trial_n.end(), state.number(b).begin());
    std::copy(ws.trial_fn.begin(), ws.trial_fn.end(), state.numberFlux(b).begin());
    // The published number flux frees trial_fn for the energy pass' force scratch.
    if (!momentStep(t, ws.trial_e, ws.trial_fe, ws.updated, medium, ws.pressure, ws.force_scale, ws.enthalpy,
                    coefficients(ws.kappa_momentum_e[b]), dt, gas, ws.exchange, ws.trial_fn, report)) {
      throw std::logic_error("CR spectral two-moment: commit recomputation diverged from the dry run");
    }
    std::copy(ws.trial_e.begin(), ws.trial_e.end(), state.energy(b).begin());
    std::copy(ws.trial_fe.begin(), ws.trial_fe.end(), state.energyFlux(b).begin());
  }
  return true;
}

namespace {

struct CellOutcome {
  double number_lost_low = 0.0, number_lost_high = 0.0, energy_lost_low = 0.0, energy_lost_high = 0.0;
  double work = 0.0;       // energy change of the WORK sub-operator (exchange with the gas)
  double radiative = 0.0;  // energy change of the LOSS sub-operator (escapes; never to the gas)
  std::uint64_t clamped = 0U;
};

// One momentum-space sub-operator with rate dp~/dt = A p~ - C p~ gamma on
// the cell spectrum `in` (layout [N | E | FN0 FN1 FN2 | FE0 FE1 FE2], blocks
// of nb) into `out`. `scratch` >= 5 nb + 2. `work_sink` receives the in-bin
// energy change sum_b dt W_b. Returns false if any bin becomes unrealizable.
[[nodiscard]] bool momentumSubstep(const CrSpectralTwoMomentState& state, std::span<const double> in, double a_coeff,
                                   double c_coeff, double dt, std::span<double> scratch, std::span<double> out,
                                   CellOutcome& outcome, double& work_sink) {
  const CrMomentumGrid& grid = state.grid();
  const std::size_t nb = grid.bins();
  const double rest = crSpeciesRestEnergyJ(state.settings().spectrum.species);
  const CrMomentumRate rate{a_coeff, c_coeff};
  std::span<double> phi_n = scratch.subspan(0, nb + 1U);
  std::span<double> phi_e = scratch.subspan(nb + 1U, nb + 1U);
  std::span<double> q = scratch.subspan(2U * nb + 2U, nb);
  std::span<double> f0 = scratch.subspan(3U * nb + 2U, nb);
  std::span<double> work = scratch.subspan(4U * nb + 2U, nb);
  for (std::size_t b = 0; b < nb; ++b) {
    const CrPowerLawBin bin = reconstructPowerLaw(grid.edges[b], grid.edges[b + 1U], in[b], in[nb + b], rest,
                                                  state.settings().spectrum.q_min, state.settings().spectrum.q_max);
    if (!bin.realizable) return false;
    if (bin.clamped) ++outcome.clamped;
    q[b] = bin.q;
    f0[b] = bin.f0;
  }
  const auto f_in = [&](std::size_t b, double p) { return f0[b] * std::pow(p / grid.edges[b], -q[b]); };
  for (std::size_t e = 0; e <= nb; ++e) {
    const double p = grid.edges[e];
    const double a = rate(p);
    double f_up = 0.0;
    if (a < 0.0 && e < nb) f_up = f_in(e, p);       // downward from the bin above
    if (a > 0.0 && e > 0U) f_up = f_in(e - 1U, p);  // upward from the bin below
    phi_n[e] = k_four_pi * p * p * f_up * a;
    phi_e[e] = kineticOf(p, rest) * phi_n[e];
    if (!internal::edgeTransferRepresentable(dt * phi_n[e], dt * phi_e[e])) phi_n[e] = phi_e[e] = 0.0;
  }
  for (std::size_t b = 0; b < nb; ++b) {
    const double lo = grid.edges[b];
    const double hi = grid.edges[b + 1U];
    work[b] = f0[b] > 0.0 ? k_four_pi * integrateLogP(lo, hi, [&](double p) {
                return p * p * f_in(b, p) * rest * p / std::sqrt(1.0 + p * p) * rate(p);
              })
                          : 0.0;
  }
  // The slopes are consumed: q becomes the evacuation flag of each bin.
  std::span<double> evacuated = q;
  for (std::size_t b = 0; b < nb; ++b) {
    const double lo = grid.edges[b];
    const double hi = grid.edges[b + 1U];
    const double t_lo = kineticOf(lo, rest);
    const double t_hi = kineticOf(hi, rest);
    evacuated[b] = 0.0;
    if (!internal::binEvacuates(lo, hi, in[b], in[nb + b], dt * work[b], rate(lo), rate(hi), t_lo, t_hi, dt)) continue;
    const bool down = rate(lo) < 0.0;
    const std::size_t edge = down ? b : b + 1U;
    const double t_edge = down ? t_lo : t_hi;
    phi_n[edge] = (down ? -in[b] : in[b]) / dt;
    phi_e[edge] = t_edge * phi_n[edge];
    work[b] = (in[b] * t_edge - in[nb + b]) / dt;
    evacuated[b] = 1.0;
  }
  const auto drift = [&](std::size_t b, std::size_t axis, bool energy) {
    const double m = energy ? in[nb + b] : in[b];
    if (!(m > 0.0)) return 0.0;
    return (energy ? in[(5U + axis) * nb + b] : in[(2U + axis) * nb + b]) / m;
  };
  for (std::size_t b = 0; b < nb; ++b) {
    // An evacuated bin keeps only the inflow through its upwind edge.
    const bool empty = evacuated[b] != 0.0;
    const double up = rate(grid.edges[b]) < 0.0 ? 0.0 : 1.0;  // 1: inflow at the lower edge
    const double n_new = empty ? dt * (up * phi_n[b] - (1.0 - up) * phi_n[b + 1U])
                               : in[b] + dt * (phi_n[b] - phi_n[b + 1U]);
    const double e_new = empty ? dt * (up * phi_e[b] - (1.0 - up) * phi_e[b + 1U])
                               : in[nb + b] + dt * (phi_e[b] - phi_e[b + 1U] + work[b]);
    if (!crBinRealizable(grid.edges[b], grid.edges[b + 1U], n_new, e_new, rest)) return false;
    out[b] = n_new;
    out[nb + b] = e_new;
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      const auto edge_flux = [&](std::size_t e, bool energy) {
        const double phi = energy ? phi_e[e] : phi_n[e];
        if (phi == 0.0) return 0.0;
        const double a = rate(grid.edges[e]);
        if (a > 0.0) return e > 0U ? phi * drift(e - 1U, axis, energy) : 0.0;
        return e < nb ? phi * drift(e, axis, energy) : 0.0;
      };
      const double fn = empty ? dt * (up * edge_flux(b, false) - (1.0 - up) * edge_flux(b + 1U, false))
                              : in[(2U + axis) * nb + b] + dt * (edge_flux(b, false) - edge_flux(b + 1U, false));
      const double fe = empty ? dt * (up * edge_flux(b, true) - (1.0 - up) * edge_flux(b + 1U, true))
                              : in[(5U + axis) * nb + b] + dt * (edge_flux(b, true) - edge_flux(b + 1U, true) +
                                                                 work[b] * drift(b, axis, true));
      if (!std::isfinite(fn) || !std::isfinite(fe)) return false;
      out[(2U + axis) * nb + b] = fn;
      out[(5U + axis) * nb + b] = fe;
    }
  }
  if (phi_n[0] < 0.0) {
    outcome.number_lost_low -= phi_n[0] * dt;
    outcome.energy_lost_low -= phi_e[0] * dt;
  }
  if (phi_n[nb] > 0.0) {
    outcome.number_lost_high += phi_n[nb] * dt;
    outcome.energy_lost_high += phi_e[nb] * dt;
  }
  for (std::size_t b = 0; b < nb; ++b) work_sink += dt * work[b];
  return true;
}

// Cell c: load the spectrum, WORK sub-operator (A only), then LOSS
// sub-operator (C only) — a first-order split whose two energy changes are
// ledgered separately (work -> gas, losses -> radiative/escape ledger).
// Buffers: load, mid, out of 8 nb each; scratch >= 5 nb + 2.
[[nodiscard]] bool cellMomentum(const CrSpectralTwoMomentState& state, std::size_t c, double a_coeff, double c_coeff,
                                double dt, std::span<double> scratch, std::span<double> load, std::span<double> mid,
                                std::span<double> out, CellOutcome& outcome) {
  const std::size_t nb = state.bins();
  for (std::size_t b = 0; b < nb; ++b) {
    load[b] = state.number(b)[c];
    load[nb + b] = state.energy(b)[c];
    for (std::size_t a = 0; a < 3U; ++a) {
      load[(2U + a) * nb + b] = state.numberFlux(b)[c][a];
      load[(5U + a) * nb + b] = state.energyFlux(b)[c][a];
    }
  }
  if (!momentumSubstep(state, load, a_coeff, 0.0, dt, scratch, mid, outcome, outcome.work)) return false;
  if (c_coeff == 0.0) {
    std::copy(mid.begin(), mid.end(), out.begin());
    return true;
  }
  return momentumSubstep(state, mid, 0.0, c_coeff, dt, scratch, out, outcome, outcome.radiative);
}

}  // namespace

void crCenteredMomentumRates(const CrGrid& grid, const CrSpectralTwoMomentState& state, const CrMediumView& m,
                             CrSpectralWorkspace& ws) {
  requireWorkspace(ws, state, grid);
  fillPressure(state, ws);
  const Topo t{grid};
  const std::array<std::span<const double>, 3> u{m.ux, m.uy, m.uz};
  for (std::size_t c = 0; c < grid.cells(); ++c) {
    double div_u = 0.0;
    std::array<double, 3> gp{0.0, 0.0, 0.0};
    for (std::size_t a = 0; a < 3U; ++a) {
      if (!t.active(a)) continue;
      const std::size_t hi = t.step(c, a, +1);
      const std::size_t lo = t.step(c, a, -1);
      const double u_hi = (grid.boundary == CrBoundary::kReflecting && hi == c) ? -lane(u[a], c) : lane(u[a], hi);
      const double u_lo = (grid.boundary == CrBoundary::kReflecting && lo == c) ? -lane(u[a], c) : lane(u[a], lo);
      div_u += (u_hi - u_lo) / (2.0 * grid.dx[a]);
      gp[a] = (ws.pressure[hi] - ws.pressure[lo]) / (2.0 * grid.dx[a]);
    }
    double a_st = 0.0;
    if (!m.streaming_speed.empty() && ws.pressure[c] > 0.0) {
      const std::array<double, 3> b{lane(m.bx, c), lane(m.by, c), lane(m.bz, c)};
      const double mag = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
      if (mag > 0.0) {
        const double bgp = (b[0] * gp[0] + b[1] * gp[1] + b[2] * gp[2]) / mag;
        a_st = -m.streaming_speed[c] * std::abs(bgp) / (3.0 * ws.pressure[c]);
      }
    }
    ws.rate[c] = -div_u / 3.0 + a_st;
  }
}

void crExchangeMomentumRates(const CrGrid& grid, const CrSpectralTwoMomentState& state, double dt,
                             CrSpectralWorkspace& ws) {
  requireWorkspace(ws, state, grid);
  if (!(dt > 0.0)) throw std::invalid_argument("CR exchange rates need dt > 0");
  fillPressure(state, ws);
  for (std::size_t c = 0; c < state.cells(); ++c) {
    // Sum over the spectrum of the work rate is 3 A P_cr: the realized CR
    // work is -exchange (gas gain) to the momentum-space quadrature.
    ws.rate[c] = ws.pressure[c] > 0.0 ? -ws.exchange[c] / (3.0 * ws.pressure[c] * dt) : 0.0;
  }
}

bool advanceSpectralTwoMomentMomentum(const CrGrid& grid, CrSpectralTwoMomentState& state,
                                      std::span<const double> rate_a, std::span<const double> radiative, double dt,
                                      CrSpectralWorkspace& ws, CrSpectralLedger& ledger, CrGasExchange* gas) {
  requireWorkspace(ws, state, grid);
  requireGas(gas, state.cells());
  if (!radiative.empty() && radiative.size() != state.cells()) {
    throw std::invalid_argument("CR radiative coefficients must have one entry per cell");
  }
  if (rate_a.size() != state.cells()) throw std::invalid_argument("CR momentum rates must have one entry per cell");
  if (!(dt > 0.0)) throw std::invalid_argument("CR momentum step needs dt > 0");
  const Topo t{grid};
  const std::size_t nb = state.bins();
  const std::size_t nc = state.cells();
  std::span<double> scratch(ws.cell_a.data(), 8U * nb);
  std::span<double> load(ws.cell_b.data(), 8U * nb);
  std::span<double> mid(ws.cell_b.data() + 8U * nb, 8U * nb);
  std::span<double> own(ws.cell_b.data() + 16U * nb, 8U * nb);
  std::span<double> other(ws.cell_b.data() + 24U * nb, 8U * nb);
  const double c_r = state.settings().reduced_speed;
  // Pass 1+2 (validation, no mutation): every cell realizable and every face
  // limit satisfied with BOTH cells' new moments (neighbours recomputed).
  for (std::size_t c = 0; c < nc; ++c) {
    CellOutcome ignored;
    if (!cellMomentum(state, c, rate_a[c], lane(radiative, c), dt, scratch, load, mid, own, ignored)) return false;
    for (std::size_t a = 0; a < 3U; ++a) {
      if (!t.active(a)) continue;
      const std::size_t q = t.step(c, a, +1);
      if (!cellMomentum(state, q, rate_a[q], lane(radiative, q), dt, scratch, load, mid, other, ignored)) return false;
      for (std::size_t b = 0; b < nb; ++b) {
        const double limit_n = c_r * std::max(own[b], other[b]) * (1.0 + 1.0e-12) + std::numeric_limits<double>::min();
        const double limit_e =
            c_r * std::max(own[nb + b], other[nb + b]) * (1.0 + 1.0e-12) + std::numeric_limits<double>::min();
        if (std::abs(own[(2U + a) * nb + b]) > limit_n || std::abs(own[(5U + a) * nb + b]) > limit_e) return false;
      }
    }
  }
  // Pass 3: commit (cell-local operator: a committed cell never feeds another
  // cell's update; deterministic recomputation cannot fail). The gas gains
  // exactly the CR energy removed by the WORK sub-operator of each cell.
  CellOutcome total;
  for (std::size_t c = 0; c < nc; ++c) {
    CellOutcome cell;
    if (!cellMomentum(state, c, rate_a[c], lane(radiative, c), dt, scratch, load, mid, own, cell)) {
      throw std::logic_error("CR spectral momentum commit diverged from validation");
    }
    for (std::size_t b = 0; b < nb; ++b) {
      state.number(b)[c] = own[b];
      state.energy(b)[c] = own[nb + b];
      for (std::size_t a = 0; a < 3U; ++a) {
        state.numberFlux(b)[c][a] = own[(2U + a) * nb + b];
        state.energyFlux(b)[c][a] = own[(5U + a) * nb + b];
      }
    }
    if (gas != nullptr) gas->energy[c] -= cell.work;
    total.number_lost_low += cell.number_lost_low;
    total.number_lost_high += cell.number_lost_high;
    total.energy_lost_low += cell.energy_lost_low;
    total.energy_lost_high += cell.energy_lost_high;
    total.work += cell.work;
    total.radiative += cell.radiative;
    total.clamped += cell.clamped;
  }
  ledger.number_lost_low += total.number_lost_low;
  ledger.number_lost_high += total.number_lost_high;
  ledger.energy_lost_low += total.energy_lost_low;
  ledger.energy_lost_high += total.energy_lost_high;
  ledger.work += total.work;
  ledger.radiative += total.radiative;
  ledger.clamped_slopes += total.clamped;
  return true;
}

// ---------------------------------------------------------------- coupled
CrSpectralPreImage::CrSpectralPreImage(const CrSpectralTwoMomentState& state, core::MemoryGovernor* governor) {
  const std::uint64_t bytes = CrSpectralTwoMomentState::bytesFor(state.bins(), state.cells());
  if (governor != nullptr) {
    m_reservation = governor->reserve(core::MemoryClass::kPhaseResident, bytes, "cosmic_ray_spectral_preimage");
    m_reservation.commit();
  }
  const std::size_t n = state.bins() * state.cells();
  m_number.resize(n);
  m_energy.resize(n);
  m_number_flux.resize(n);
  m_energy_flux.resize(n);
}

void CrSpectralPreImage::capture(const CrSpectralTwoMomentState& state) {
  const std::size_t nc = state.cells();
  if (m_number.size() != state.bins() * nc) throw std::invalid_argument("CR pre-image size mismatch");
  for (std::size_t b = 0; b < state.bins(); ++b) {
    std::copy(state.number(b).begin(), state.number(b).end(), m_number.begin() + static_cast<std::ptrdiff_t>(b * nc));
    std::copy(state.energy(b).begin(), state.energy(b).end(), m_energy.begin() + static_cast<std::ptrdiff_t>(b * nc));
    std::copy(state.numberFlux(b).begin(), state.numberFlux(b).end(),
              m_number_flux.begin() + static_cast<std::ptrdiff_t>(b * nc));
    std::copy(state.energyFlux(b).begin(), state.energyFlux(b).end(),
              m_energy_flux.begin() + static_cast<std::ptrdiff_t>(b * nc));
  }
}

void CrSpectralPreImage::restore(CrSpectralTwoMomentState& state) const {
  const std::size_t nc = state.cells();
  for (std::size_t b = 0; b < state.bins(); ++b) {
    const auto off = static_cast<std::ptrdiff_t>(b * nc);
    std::copy_n(m_number.begin() + off, nc, state.number(b).begin());
    std::copy_n(m_energy.begin() + off, nc, state.energy(b).begin());
    std::copy_n(m_number_flux.begin() + off, nc, state.numberFlux(b).begin());
    std::copy_n(m_energy_flux.begin() + off, nc, state.energyFlux(b).begin());
  }
}

CrCoupledStepResult advanceSpectralTwoMomentCoupled(const CrGrid& grid, CrSpectralTwoMomentState& state,
                                                    const CrMediumView& medium, std::span<const double> radiative,
                                                    double dt, CrSpectralWorkspace& ws, CrSpectralPreImage& preimage,
                                                    CrGasExchange& gas) {
  requireWorkspace(ws, state, grid);
  requireGas(&gas, state.cells());
  CrCoupledStepResult result;
  const double cr0 = state.totalEnergy() * grid.cellVolume();
  // The gas contributions are staged in the governed workspace lanes and
  // added to `gas` only after BOTH operators succeeded; a momentum-space
  // refusal after the spatial commit restores the pre-image (atomic step).
  ws.staged_gas.resize(state.cells());
  preimage.capture(state);
  if (!advanceSpectralTwoMomentSpatial(grid, state, medium, dt, ws, result.report, &ws.staged_gas)) {
    return result;  // spatial refusal: state and gas untouched (dry run)
  }
  crExchangeMomentumRates(grid, state, dt, ws);
  CrSpectralLedger ledger;
  if (!advanceSpectralTwoMomentMomentum(grid, state, ws.rate, radiative, dt, ws, ledger, &ws.staged_gas)) {
    preimage.restore(state);
    result.report = CrSpectralTwoMomentReport{};
    return result;
  }
  double gas_gain = 0.0;
  for (std::size_t c = 0; c < state.cells(); ++c) {
    gas.momentum_x[c] += ws.staged_gas.momentum_x[c];
    gas.momentum_y[c] += ws.staged_gas.momentum_y[c];
    gas.momentum_z[c] += ws.staged_gas.momentum_z[c];
    gas.energy[c] += ws.staged_gas.energy[c];
    gas_gain += ws.staged_gas.energy[c];
  }
  gas_gain *= grid.cellVolume();
  result.ledger = ledger;
  result.accepted = true;
  // Closed-budget identity (periodic/reflecting, no injection):
  //   dE_cr + gas_gain - radiative + escaped = 0
  // to round-off, because the gas receives exactly the realized WORK, the
  // loss sub-operator's change is ledgered separately and the outer momentum
  // edges are ledgered as escaped energy. No residual is moved anywhere.
  const double cr1 = state.totalEnergy() * grid.cellVolume();
  const double escaped = (ledger.energy_lost_low + ledger.energy_lost_high) * grid.cellVolume();
  const double radiative_change = ledger.radiative * grid.cellVolume();
  result.energy_residual = std::abs((cr1 - cr0) + gas_gain - radiative_change + escaped) /
                           std::max({std::abs(cr0), std::abs(gas_gain), 1.0e-300});
  // Momentum-space quadrature: realized work vs the face exchange that drove
  // it (diagnostic of the A = -Q/(3 P dt) conversion, not a conservation gap).
  result.exchange_quadrature_residual =
      std::abs(result.report.exchange_energy + ledger.work * grid.cellVolume()) /
      std::max(std::abs(result.report.exchange_energy), 1.0e-300);
  return result;
}

}  // namespace cosmosim::cosmic_rays
