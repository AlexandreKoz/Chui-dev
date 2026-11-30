// CHUI-EXT-PHYS-REF-v1 CR04-b spectral two-moment transport (corrective pass
// 04, A01-12). Source only: NOT_RUN / NOT_QUALIFIED.

#include "cosmosim/cosmic_rays/cosmic_ray_spectral_two_moment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cosmosim::cosmic_rays {
namespace {

constexpr double k_pi = 3.14159265358979323846;
constexpr double k_four_pi = 4.0 * k_pi;

[[nodiscard]] double kineticOf(double p, double rest) { return (std::sqrt(1.0 + p * p) - 1.0) * rest; }

// 16-point Gauss-Legendre on [-1, 1] (abscissae/weights, positive half).
constexpr std::array<double, 8> k_gl16_x{0.0950125098376374, 0.2816035507792589, 0.4580167776572274,
                                         0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
                                         0.9445750230732326, 0.9894009349916499};
constexpr std::array<double, 8> k_gl16_w{0.1894506104550685, 0.1826034150449236, 0.1691565193950025,
                                         0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
                                         0.0622535239386479, 0.0271524594117541};

// int_lo^hi g(p) dp with 4 panels of 16-point Gauss-Legendre in ln p.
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
        sum += 0.5 * width * k_gl16_w[i] * g(p) * p;  // dp = p dln p
      }
    }
  }
  return sum;
}

[[nodiscard]] std::uint64_t checkedProduct(std::uint64_t a, std::uint64_t b) {
  return core::checkedMemoryBytesMultiply(a, b, "CR spectral two-moment bytes");
}

}  // namespace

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
  return checkedProduct(checkedProduct(checkedProduct(bins, cells), 8U), sizeof(double));
}

std::uint64_t CrSpectralTwoMomentState::scratchBytesFor(std::size_t cells) {
  // One bin at a time: the kernel scratch (1 + 3 lanes), the dry-run trial
  // copies of both moments (2 x (1 + 3) lanes) and the per-bin gas exchange
  // accumulator (4 lanes) -> 16 lanes x cells.
  return checkedProduct(checkedProduct(cells, 16U), sizeof(double));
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

bool CrSpectralTwoMomentState::realizable() const {
  const double rest = crSpeciesRestEnergyJ(m_settings.spectrum.species);
  const double c = m_settings.reduced_speed;
  for (std::size_t b = 0; b < m_grid.bins(); ++b) {
    for (std::size_t cell = 0; cell < m_cells; ++cell) {
      const double n = m_number[b * m_cells + cell];
      const double e = m_energy[b * m_cells + cell];
      if (!crBinRealizable(m_grid.edges[b], m_grid.edges[b + 1U], n, e, rest)) return false;
      for (std::size_t a = 0; a < 3U; ++a) {
        if (!std::isfinite(m_number_flux[b * m_cells + cell][a]) ||
            !std::isfinite(m_energy_flux[b * m_cells + cell][a])) {
          return false;
        }
      }
    }
  }
  (void)c;  // face-flux limits are checked per step where neighbours are known
  return true;
}

namespace {

// |F| <= c_r max(M_left, M_right) on every + face (periodic/reflecting grid).
[[nodiscard]] bool fluxLimited(const CrGrid& grid, std::span<const double> m,
                               std::span<const std::array<double, 3>> f, double c_r) {
  for (std::size_t k = 0; k < grid.n[2]; ++k) {
    for (std::size_t j = 0; j < grid.n[1]; ++j) {
      for (std::size_t i = 0; i < grid.n[0]; ++i) {
        const std::size_t c = grid.index(i, j, k);
        const std::array<std::size_t, 3> idx{i, j, k};
        for (std::size_t a = 0; a < 3U; ++a) {
          std::array<std::size_t, 3> r = idx;
          r[a] = (idx[a] + 1U) % grid.n[a];
          const double bound = c_r * std::max(m[c], m[grid.index(r[0], r[1], r[2])]) * (1.0 + 1.0e-12);
          if (std::abs(f[c][a]) > bound + std::numeric_limits<double>::min()) return false;
        }
      }
    }
  }
  return true;
}

// Bin-level representative momenta of the number and energy moments from the
// domain-aggregated reconstruction (declared finite-bin-width assignment).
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

// Effective enthalpy index of the bin's energy moment: 1 + P_b / E_b
// (energy-weighted over cells; exact for a cell-independent slope).
[[nodiscard]] double binGamma(const CrSpectralTwoMomentState& state, std::size_t b) {
  double p_sum = 0.0;
  double e_sum = 0.0;
  for (std::size_t cell = 0; cell < state.cells(); ++cell) {
    const double e = state.energy(b)[cell];
    if (e <= 0.0) continue;
    p_sum += state.binPressure(b, cell);
    e_sum += e;
  }
  return e_sum > 0.0 ? 1.0 + p_sum / e_sum : 4.0 / 3.0;
}

// One moment of one bin: copy into scratch, advance; optionally write back.
[[nodiscard]] bool stepMoment(const CrGrid& grid, std::span<double> moment, std::span<std::array<double, 3>> flux,
                              const CrMediumView& medium, const CrTwoMomentSettings& settings, double dt,
                              bool write_back, CrTwoMomentReport& report, CrGasExchange* gas,
                              CrTwoMomentState& scratch) {
  scratch.e.assign(moment.begin(), moment.end());
  scratch.f.assign(flux.begin(), flux.end());
  if (!advanceTwoMoment(grid, scratch, medium, settings, dt, report, gas)) return false;
  for (const double v : scratch.e) {
    if (!(v >= 0.0) || !std::isfinite(v)) return false;
  }
  if (!fluxLimited(grid, scratch.e, scratch.f, settings.reduced_speed)) return false;
  if (write_back) {
    std::copy(scratch.e.begin(), scratch.e.end(), moment.begin());
    std::copy(scratch.f.begin(), scratch.f.end(), flux.begin());
  }
  return true;
}

}  // namespace

bool advanceSpectralTwoMomentSpatial(const CrGrid& grid, CrSpectralTwoMomentState& state, const CrMediumView& medium,
                                     double dt, CrSpectralTwoMomentReport& report, CrGasExchange* gas) {
  if (grid.cells() != state.cells()) throw std::invalid_argument("CR spectral grid differs from the state");
  if (grid.boundary == CrBoundary::kOutflow) throw std::invalid_argument("CR spectral transport refuses outflow");
  const std::size_t nb = state.bins();
  const double rest = crSpeciesRestEnergyJ(state.settings().spectrum.species);
  if (gas != nullptr && gas->energy.size() != state.cells()) gas->resize(state.cells());
  CrTwoMomentState scratch;
  scratch.e.reserve(state.cells());
  scratch.f.reserve(state.cells());
  // Per-bin coefficients from the ACCEPTED opening state (frozen over dt).
  std::vector<CrTwoMomentSettings> number_settings(nb);
  std::vector<CrTwoMomentSettings> energy_settings(nb);
  for (std::size_t b = 0; b < nb; ++b) {
    const auto momenta = representativeMomenta(state, b);
    CrTwoMomentSettings base;
    base.reduced_speed = state.settings().reduced_speed;
    base.cfl = state.settings().cfl;
    number_settings[b] = base;
    number_settings[b].gamma_cr = 1.0;  // F^N_eq = N (u + v_st): no enthalpy term
    number_settings[b].diffusion = state.settings().diffusion.at(momenta[0]);
    energy_settings[b] = base;
    energy_settings[b].gamma_cr = binGamma(state, b);
    energy_settings[b].diffusion = state.settings().diffusion.at(momenta[1]);
  }
  // Phase 1 (dry run): every bin and moment must succeed and remain
  // realizable; nothing is written. Phase 2 recomputes deterministically and
  // writes. The state is therefore untouched on refusal without a second
  // canonical copy (bounded scratch: one moment of one bin).
  for (int phase = 0; phase < 2; ++phase) {
    const bool write = phase == 1;
    CrGasExchange local_gas;
    if (gas != nullptr && write) local_gas.resize(state.cells());
    for (std::size_t b = 0; b < nb; ++b) {
      CrTwoMomentReport r_n;
      CrTwoMomentReport r_e;
      if (!write) {
        // Trial bins must also be pairwise realizable AFTER both moments
        // moved: evaluate both into scratch copies of the bin only.
        std::vector<double> trial_n(state.number(b).begin(), state.number(b).end());
        std::vector<std::array<double, 3>> trial_fn(state.numberFlux(b).begin(), state.numberFlux(b).end());
        if (!stepMoment(grid, trial_n, trial_fn, medium, number_settings[b], dt, true, r_n, nullptr, scratch)) {
          return false;
        }
        std::vector<double> trial_e(state.energy(b).begin(), state.energy(b).end());
        std::vector<std::array<double, 3>> trial_fe(state.energyFlux(b).begin(), state.energyFlux(b).end());
        if (!stepMoment(grid, trial_e, trial_fe, medium, energy_settings[b], dt, true, r_e, nullptr, scratch)) {
          return false;
        }
        for (std::size_t cell = 0; cell < state.cells(); ++cell) {
          if (!crBinRealizable(state.grid().edges[b], state.grid().edges[b + 1U], trial_n[cell], trial_e[cell],
                               rest)) {
            return false;
          }
        }
        continue;
      }
      if (!stepMoment(grid, state.number(b), state.numberFlux(b), medium, number_settings[b], dt, true, r_n, nullptr,
                      scratch) ||
          !stepMoment(grid, state.energy(b), state.energyFlux(b), medium, energy_settings[b], dt, true, r_e,
                      gas != nullptr ? &local_gas : nullptr, scratch)) {
        // Deterministic recomputation of a successful dry run cannot fail.
        throw std::logic_error("CR spectral two-moment: phase-2 recomputation diverged from the dry run");
      }
      report.bin_steps += 2U;
      report.substeps += r_n.substeps + r_e.substeps;
      report.gas_energy_gain += r_e.gas_energy_gain;
      report.max_speed_ratio = std::max({report.max_speed_ratio, r_n.max_speed_ratio, r_e.max_speed_ratio});
      if (gas != nullptr) {
        for (std::size_t cell = 0; cell < state.cells(); ++cell) {
          gas->momentum_x[cell] += local_gas.momentum_x[cell];
          gas->momentum_y[cell] += local_gas.momentum_y[cell];
          gas->momentum_z[cell] += local_gas.momentum_z[cell];
          gas->energy[cell] += local_gas.energy[cell];
          local_gas.momentum_x[cell] = 0.0;
          local_gas.momentum_y[cell] = 0.0;
          local_gas.momentum_z[cell] = 0.0;
          local_gas.energy[cell] = 0.0;
        }
      }
    }
  }
  return true;
}

bool advanceSpectralTwoMomentMomentum(CrSpectralTwoMomentState& state, std::size_t cell, const CrMomentumRate& rate,
                                      double dt, CrSpectralLedger& ledger) {
  const CrMomentumGrid& grid = state.grid();
  const std::size_t nb = grid.bins();
  const double rest = crSpeciesRestEnergyJ(state.settings().spectrum.species);
  std::vector<CrPowerLawBin> recon(nb);
  for (std::size_t b = 0; b < nb; ++b) {
    recon[b] = state.reconstruct(b, cell);
    if (!recon[b].realizable) return false;
    if (recon[b].clamped) ++ledger.clamped_slopes;
  }
  const auto f_in_bin = [&](std::size_t b, double p) {
    return recon[b].f0 * std::pow(p / grid.edges[b], -recon[b].q);
  };
  std::vector<double> phi_n(nb + 1U, 0.0);
  std::vector<double> phi_e(nb + 1U, 0.0);
  for (std::size_t e = 0; e <= nb; ++e) {
    const double p = grid.edges[e];
    const double a = rate(p);
    double f_up = 0.0;
    if (a < 0.0 && e < nb) f_up = f_in_bin(e, p);
    if (a > 0.0 && e > 0U) f_up = f_in_bin(e - 1U, p);
    phi_n[e] = k_four_pi * p * p * f_up * a;
    phi_e[e] = kineticOf(p, rest) * phi_n[e];
  }
  std::vector<double> new_n(nb);
  std::vector<double> new_e(nb);
  double work_total = 0.0;
  for (std::size_t b = 0; b < nb; ++b) {
    const double lo = grid.edges[b];
    const double hi = grid.edges[b + 1U];
    const double work = recon[b].f0 > 0.0
        ? k_four_pi * integrateLogP(lo, hi, [&](double p) {
            return p * p * f_in_bin(b, p) * rest * p / std::sqrt(1.0 + p * p) * rate(p);
          })
        : 0.0;
    new_n[b] = state.number(b)[cell] + dt * (phi_n[b] - phi_n[b + 1U]);
    new_e[b] = state.energy(b)[cell] + dt * (phi_e[b] - phi_e[b + 1U] + work);
    work_total += dt * work;
    if (!crBinRealizable(lo, hi, new_n[b], new_e[b], rest)) return false;
  }
  // Conservative flux remap: the drift velocity F^M / M of each bin is
  // preserved, so the flux moves with its particles; an emptied bin loses its
  // flux. (Face-normal fluxes are rescaled per cell with the cell's moment
  // ratio; the face limit |F| <= c_r max(M) is preserved for ratios <= 1 and
  // re-checked by the next spatial step otherwise.)
  for (std::size_t b = 0; b < nb; ++b) {
    const double old_n = state.number(b)[cell];
    const double old_e = state.energy(b)[cell];
    const double sn = old_n > 0.0 ? new_n[b] / old_n : 0.0;
    const double se = old_e > 0.0 ? new_e[b] / old_e : 0.0;
    for (std::size_t a = 0; a < 3U; ++a) {
      state.numberFlux(b)[cell][a] *= sn;
      state.energyFlux(b)[cell][a] *= se;
    }
    state.number(b)[cell] = new_n[b];
    state.energy(b)[cell] = new_e[b];
  }
  if (phi_n[0] < 0.0) {
    ledger.number_lost_low -= phi_n[0] * dt;
    ledger.energy_lost_low -= phi_e[0] * dt;
  }
  if (phi_n[nb] > 0.0) {
    ledger.number_lost_high += phi_n[nb] * dt;
    ledger.energy_lost_high += phi_e[nb] * dt;
  }
  ledger.work += work_total;
  return true;
}

}  // namespace cosmosim::cosmic_rays
