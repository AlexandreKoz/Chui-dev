// CHUI-EXT-PHYS-REF-v1 N03 massive-neutrino PM source models (source only,
// NOT compiled or executed in pass 01).

#include "cosmosim/neutrinos/neutrino_linear_response.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "cosmosim/core/constants.hpp"
#include "cosmosim/neutrinos/species_power_spectrum.hpp"

namespace cosmosim::neutrinos {
namespace {

namespace k = core::constants;

constexpr double k_char_table_y_max = 50.0;
constexpr double k_char_table_step = 0.01;
constexpr double k_char_x_max = 40.0;  // e^-40 x^4 below 1e-11 of the normalization

[[nodiscard]] double fdOccupation(double x) { return x > 40.0 ? std::exp(-x) / (1.0 + std::exp(-x)) : 1.0 / (std::exp(x) + 1.0); }

struct Gauss16 {
  std::array<double, 16> x{};
  std::array<double, 16> w{};
};

[[nodiscard]] Gauss16 buildGauss16() {
  Gauss16 rule;
  constexpr int n = 16;
  for (int i = 0; i < n; ++i) {
    double x = std::cos(k::k_pi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
    double dp = 0.0;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0;
      double p1 = x;
      for (int kk = 2; kk <= n; ++kk) {
        const double p2 = ((2.0 * kk - 1.0) * x * p1 - (kk - 1.0) * p0) / static_cast<double>(kk);
        p0 = p1;
        p1 = p2;
      }
      dp = static_cast<double>(n) * (x * p1 - p0) / (x * x - 1.0);
      const double step = p1 / dp;
      x -= step;
      if (std::abs(step) < 1.0e-16) break;
    }
    rule.x[static_cast<std::size_t>(i)] = x;
    rule.w[static_cast<std::size_t>(i)] = 2.0 / ((1.0 - x * x) * dp * dp);
  }
  return rule;
}

[[nodiscard]] const Gauss16& gauss16() {
  static const Gauss16 rule = buildGauss16();
  return rule;
}

[[nodiscard]] double sinc(double t) {
  if (std::abs(t) < 1.0e-4) {
    const double t2 = t * t;
    return 1.0 - t2 / 6.0 + t2 * t2 / 120.0;
  }
  return std::sin(t) / t;
}

[[nodiscard]] double characteristicQuadrature(double y) {
  // Panel width <= 1/(1 + y) keeps >= 16 nodes per sin(x y) period.
  const auto panels = static_cast<std::size_t>(std::ceil(k_char_x_max * (1.0 + y)));
  const double width = k_char_x_max / static_cast<double>(panels);
  const Gauss16& rule = gauss16();
  double sum = 0.0;
  for (std::size_t p = 0; p < panels; ++p) {
    const double mid = width * (static_cast<double>(p) + 0.5);
    double panel = 0.0;
    for (std::size_t i = 0; i < 16U; ++i) {
      const double x = mid + 0.5 * width * rule.x[i];
      panel += rule.w[i] * x * x * fdOccupation(x) * sinc(x * y);
    }
    sum += 0.5 * width * panel;
  }
  return sum / (1.5 * k::k_zeta_3);
}

[[nodiscard]] const std::vector<double>& characteristicTable() {
  static const std::vector<double> table = [] {
    const auto n = static_cast<std::size_t>(std::llround(k_char_table_y_max / k_char_table_step)) + 1U;
    std::vector<double> values(n);
    for (std::size_t i = 0; i < n; ++i) values[i] = characteristicQuadrature(k_char_table_step * static_cast<double>(i));
    return values;
  }();
  return table;
}

void appendBytes(std::vector<std::byte>& out, const void* data, std::size_t bytes) {
  const auto* begin = static_cast<const std::byte*>(data);
  out.insert(out.end(), begin, begin + bytes);
}

void appendU64(std::vector<std::byte>& out, std::uint64_t value) { appendBytes(out, &value, sizeof(value)); }
void appendF64(std::vector<std::byte>& out, double value) { appendBytes(out, &value, sizeof(value)); }
void appendVector(std::vector<std::byte>& out, const std::vector<double>& values) {
  appendU64(out, values.size());
  if (!values.empty()) appendBytes(out, values.data(), values.size() * sizeof(double));
}

struct Reader {
  std::span<const std::byte> bytes;
  std::size_t offset = 0;
  void read(void* out, std::size_t n) {
    if (offset + n > bytes.size()) throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar truncated");
    std::memcpy(out, bytes.data() + offset, n);
    offset += n;
  }
  std::uint64_t u64() {
    std::uint64_t v = 0;
    read(&v, sizeof(v));
    return v;
  }
  double f64() {
    double v = 0.0;
    read(&v, sizeof(v));
    return v;
  }
  std::vector<double> vec(std::size_t max_size) {
    const std::uint64_t n = u64();
    if (n > max_size) throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar array too large");
    std::vector<double> v(static_cast<std::size_t>(n));
    if (n > 0) read(v.data(), static_cast<std::size_t>(n) * sizeof(double));
    return v;
  }
  // Pass 05 (M05-06): validate an array header and skip its payload WITHOUT
  // materializing it; returns the element count.
  std::size_t skipVec(std::size_t max_size) {
    const std::uint64_t n = u64();
    if (n > max_size) throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar array too large");
    const std::size_t bytes_needed = static_cast<std::size_t>(n) * sizeof(double);
    if (offset + bytes_needed > this->bytes.size()) {
      throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar truncated");
    }
    offset += bytes_needed;
    return static_cast<std::size_t>(n);
  }
  // Copy a validated array into a vector whose capacity already covers it
  // (no allocation, no throw after validation).
  void vecInto(std::vector<double>& out) {
    const std::uint64_t n = u64();
    out.resize(static_cast<std::size_t>(n));
    if (n > 0) read(out.data(), static_cast<std::size_t>(n) * sizeof(double));
  }
};

[[nodiscard]] std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
  return h;
}

}  // namespace

std::string formatSpeciesSpectrumCsv(const SpeciesSpectrumSnapshot& snapshot, double cold_shot_noise) {
  std::vector<SpectrumBin> cold;
  std::vector<double> ratio;
  for (std::size_t b = 0; b < snapshot.k_h_mpc.size(); ++b) {
    if (!(snapshot.modes[b] > 0.0)) continue;
    cold.push_back(SpectrumBin{.k_center = snapshot.k_h_mpc[b],
                               .power = snapshot.cold_power[b],
                               .modes = static_cast<std::uint64_t>(std::llround(snapshot.modes[b]))});
    ratio.push_back(snapshot.ratio[b]);
  }
  const SpeciesSpectra spectra = crossSpectraFromRatio(cold, ratio, snapshot.neutrino_fraction);
  std::ostringstream out;
  out.precision(17);
  out << "# chui_species_power_spectrum_v1\n# scale_factor = " << snapshot.scale_factor
      << "\n# neutrino_fraction = " << snapshot.neutrino_fraction << "\n# cold_shot_noise = " << cold_shot_noise
      << "\n# k_unit = h/Mpc, power_unit = (Mpc/h)^3, comoving; source = PM mesh, assignment window removed\n"
      << "k_h_mpc,modes,p_cold_cold,p_cold_nu,p_nu_nu,p_total,ratio_nu_cold\n";
  for (std::size_t i = 0; i < cold.size(); ++i) {
    out << spectra.cold_cold[i].k_center << ',' << spectra.cold_cold[i].modes << ',' << spectra.cold_cold[i].power << ','
        << spectra.cold_nu[i].power << ',' << spectra.nu_nu[i].power << ',' << spectra.total[i].power << ',' << ratio[i]
        << '\n';
  }
  return out.str();
}

double fermiDiracCharacteristicFunctionQuadrature(double y) {
  if (!std::isfinite(y) || y < 0.0) throw std::invalid_argument("characteristic function needs y >= 0");
  return characteristicQuadrature(y);
}

double fermiDiracCharacteristicFunction(double y) {
  if (!std::isfinite(y) || y < 0.0) throw std::invalid_argument("characteristic function needs y >= 0");
  if (y > k_char_table_y_max) {
    // int x f sin(xy) dx = 1/(2y^3) + 1/(2y^5) + 3/(2y^7) + O(y^-9) from the
    // Taylor series of f = 1/(e^x+1) at 0; F = that / (y (3/2) zeta(3)).
    const double y2 = y * y;
    const double y4 = y2 * y2;
    return (0.5 / y4 + 0.5 / (y4 * y2) + 1.5 / (y4 * y4)) / (1.5 * k::k_zeta_3);
  }
  const std::vector<double>& table = characteristicTable();
  const double u = y / k_char_table_step;
  const auto last = static_cast<std::ptrdiff_t>(table.size()) - 1;
  auto j = static_cast<std::ptrdiff_t>(std::floor(u));
  j = std::clamp<std::ptrdiff_t>(j, 1, last - 2);
  const double t = u - static_cast<double>(j);
  const double lm1 = -t * (t - 1.0) * (t - 2.0) / 6.0;
  const double l0 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
  const double l1 = -(t + 1.0) * t * (t - 2.0) / 2.0;
  const double l2 = (t + 1.0) * t * (t - 1.0) / 6.0;
  const auto at = [&table](std::ptrdiff_t i) { return table[static_cast<std::size_t>(i)]; };
  return lm1 * at(j - 1) + l0 * at(j) + l1 * at(j + 1) + l2 * at(j + 2);
}

double superconformalTimeIntervalSi(const core::LambdaCdmBackground& background, double a0, double a1) {
  if (!(a0 > 0.0) || !(a1 > 0.0)) throw std::invalid_argument("superconformal time needs a > 0");
  if (a0 == a1) return 0.0;
  // s = int d ln a / (a^2 H), composite 16-point Gauss-Legendre in ln a with
  // panels of width <= 0.01 (smooth integrand; relative error < 1e-14).
  const double l0 = std::log(a0);
  const double l1 = std::log(a1);
  const auto panels = static_cast<std::size_t>(std::max(1.0, std::ceil(std::abs(l1 - l0) / 0.01)));
  const double width = (l1 - l0) / static_cast<double>(panels);
  const Gauss16& rule = gauss16();
  double sum = 0.0;
  for (std::size_t p = 0; p < panels; ++p) {
    const double mid = l0 + width * (static_cast<double>(p) + 0.5);
    double panel = 0.0;
    for (std::size_t i = 0; i < 16U; ++i) {
      const double a = std::exp(mid + 0.5 * width * rule.x[i]);
      panel += rule.w[i] / (a * a * background.hubbleSi(a));
    }
    sum += 0.5 * width * panel;
  }
  return sum;
}

NeutrinoSpectralSource::NeutrinoSpectralSource(const core::LambdaCdmBackground& background,
                                               spectral::BoltzmannTransferSet tables, NeutrinoSourceSettings settings,
                                               const parallel::MpiContext* mpi, core::MemoryGovernor* governor)
    : m_background(background), m_tables(std::move(tables)), m_settings(settings), m_mpi(mpi) {
  using Method = core::NeutrinoMethodConfig;
  if (m_settings.method != Method::kTransferRatio && m_settings.method != Method::kLinearResponse) {
    throw std::invalid_argument("NeutrinoSpectralSource supports transfer_ratio and linear_response only");
  }
  if (m_background.massiveNeutrinoCount() == 0U) {
    throw std::invalid_argument("NeutrinoSpectralSource needs at least one massive eigenstate");
  }
  if (m_settings.k_bins < 8U || !(m_settings.k_min_h_mpc > 0.0) || !(m_settings.k_max_h_mpc > m_settings.k_min_h_mpc) ||
      !(m_settings.hubble_param > 0.0)) {
    throw std::invalid_argument("NeutrinoSpectralSource: invalid k binning");
  }
  if (m_tables.commonKMin() > m_settings.k_min_h_mpc || m_tables.commonKMax() < m_settings.k_max_h_mpc) {
    throw std::invalid_argument("Boltzmann tables do not cover the configured response k range (no extrapolation)");
  }
  const auto& masses = m_background.config().radiation_species.ncdm_masses_ev;
  if (m_settings.method == Method::kLinearResponse) {
    if (m_settings.history_capacity < 16U) throw std::invalid_argument("history capacity must be >= 16");
    const double ratio = m_background.config().radiation_species.ncdm_temperature_ratio;
    const double t_nu0 = ratio * m_background.config().radiation_species.t_cmb0_k;
    for (std::size_t i = 0; i < masses.size(); ++i) {
      const auto same = std::find_if(m_groups.begin(), m_groups.end(), [&](const MassGroup& group) {
        const double m = masses[group.species.front()];
        return std::abs(masses[i] - m) <= 1.0e-12 * m;
      });
      if (same != m_groups.end()) {
        same->species.push_back(i);
        continue;
      }
      m_groups.push_back(MassGroup{
          .species = {i},
          .velocity_scale_m_s =
              k::k_boltzmann_si * t_nu0 * k::k_speed_of_light_si / (masses[i] * k::k_electron_volt_si)});
    }
    if (m_groups.size() > 1U) {
      for (std::size_t e = 0; e < m_tables.epochCount(); ++e) {
        const spectral::BoltzmannTransferEpoch& epoch = m_tables.epoch(e);
        if (epoch.delta_ncdm_species.size() != masses.size() || epoch.theta_ncdm_species.size() != masses.size()) {
          throw std::invalid_argument(
              "linear_response with unequal masses needs per-eigenstate d_ncdm[i] and t_ncdm[i] columns "
              "(class_tk); table '" + epoch.path + "' has none");
        }
        // The columns are matched to ncdm_masses_ev by position and the file
        // carries no masses. A heavier eigenstate clusters at least as much as
        // a lighter one, so the opposite means a wrong column order. Summed
        // over the table so that a single noisy mode cannot decide.
        std::vector<double> clustering(m_groups.size(), 0.0);
        for (std::size_t g = 0; g < m_groups.size(); ++g) {
          for (const double delta : epoch.delta_ncdm_species[m_groups[g].species.front()]) {
            clustering[g] += std::abs(delta);
          }
        }
        for (std::size_t g = 0; g < m_groups.size(); ++g) {
          for (std::size_t h = 0; h < m_groups.size(); ++h) {
            if (masses[m_groups[g].species.front()] > masses[m_groups[h].species.front()] &&
                clustering[g] < clustering[h]) {
              throw std::invalid_argument(
                  "linear_response: table '" + epoch.path + "' has a heavier neutrino eigenstate clustering less "
                  "than a lighter one; check the column order of d_ncdm[i] against cosmology.ncdm_masses_ev");
            }
          }
        }
      }
    }
  } else {
    m_groups.push_back(MassGroup{});  // transfer ratio uses the table total
  }
  m_pm_k_to_si = 1.0 / k::k_megaparsec_si;
  // Corrective pass 04 (A02-02): physics/table identity of the persisted
  // history. A restored history is only meaningful for the SAME transfer
  // tables (SHA-256 of every epoch), background (h, Omega_m, T_cmb, ratio,
  // eigenstate masses) and response binning; schema v2 carries this hash.
  {
    std::uint64_t h = 0x6e752d6964656e74ULL;
    for (std::size_t e = 0; e < m_tables.epochCount(); ++e) {
      for (const char c : m_tables.epoch(e).sha256) h = mix(h, static_cast<unsigned char>(c));
      h = mix(h, std::bit_cast<std::uint64_t>(m_tables.epoch(e).redshift));
    }
    const auto& cfg = m_background.config();
    // Continuation (A04-10): every expansion input of H(a) enters the
    // identity (Lambda, curvature, legacy radiation lane, species switch,
    // massless N_ur), not only the neutrino parameters.
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.omega_lambda));
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.omega_curvature));
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.omega_radiation));
    h = mix(h, cfg.radiation_species.enabled ? 1U : 0U);
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.radiation_species.n_ur));
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.hubble_param));
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.omega_matter));
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.radiation_species.t_cmb0_k));
    h = mix(h, std::bit_cast<std::uint64_t>(cfg.radiation_species.ncdm_temperature_ratio));
    for (const double m : cfg.radiation_species.ncdm_masses_ev) h = mix(h, std::bit_cast<std::uint64_t>(m));
    h = mix(h, static_cast<std::uint64_t>(m_settings.method));
    h = mix(h, m_settings.k_bins);
    h = mix(h, std::bit_cast<std::uint64_t>(m_settings.k_min_h_mpc));
    h = mix(h, std::bit_cast<std::uint64_t>(m_settings.k_max_h_mpc));
    m_identity_hash = h;
  }
  const std::size_t bins = m_settings.k_bins;
  // Corrective pass 04 (A02-04): the complete retained/peak footprint is
  // admitted BEFORE the first allocation of this owner (checked arithmetic):
  //   grids (2 bins + 1) + current ratio/multiplier (2 bins) + initial rows
  //   (2 bins) + opening-row journal (4 bins)                      [all methods]
  //   history capacity x (s, a, amplitude[bins], ratio[bins])     [linear response]
  //   replay journal k_journal_max_saved_entries x (index, s, a, 2 bins)
  //   per-solve workspace: 2 x capacity (amplitude/ratio history columns)
  //     + 4 x bins (power, modes, amplitude, observed index)
  //   serialization transient: the new payload coexists with the retained
  //     sidecar block during storeTo (upsert), i.e. 2 x maximal payload.
  // Cost note: one refresh integrates O(bins x H) history terms; H refreshes
  // with full history cost O(bins x H^2) in total (reference method; no
  // acceleration is admitted before parity).
  {
    using core::checkedMemoryBytesAdd;
    using core::checkedMemoryBytesMultiply;
    const std::uint64_t b = bins;
    const std::uint64_t g = m_groups.size();
    // Extra lanes: per-group initial rows and their journal, and the spectrum
    // snapshot (4 rows).
    std::uint64_t bytes = checkedMemoryBytesMultiply(14U * b + 4U * b * (g - 1U) + 1U, sizeof(double), "neutrino grids");
    // A04-10: the transfer tables are OWNED by this source (moved in by the
    // constructor); their retained lanes are charged to the same owner so the
    // governor sees the provider memory (loaded before construction, admitted
    // here as retained canonical state of the neutrino owner).
    for (std::size_t e = 0; e < m_tables.epochCount(); ++e) {
      const spectral::BoltzmannTransferEpoch& epoch = m_tables.epoch(e);
      const std::uint64_t lanes = static_cast<std::uint64_t>(epoch.k_h_mpc.capacity()) + epoch.delta_cb.capacity() +
                                  epoch.delta_ncdm.capacity() + epoch.theta_cb.capacity() +
                                  epoch.theta_ncdm.capacity();
      std::uint64_t species_lanes = 0U;
      for (const auto& column : epoch.delta_ncdm_species) species_lanes += column.capacity();
      for (const auto& column : epoch.theta_ncdm_species) species_lanes += column.capacity();
      bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(species_lanes, sizeof(double), "neutrino tables"),
                                    "neutrino");
      bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(lanes, sizeof(double), "neutrino tables"),
                                    "neutrino");
    }
    if (m_settings.method == Method::kLinearResponse) {
      const std::uint64_t cap = m_settings.history_capacity;
      const std::uint64_t entry = checkedMemoryBytesMultiply(2U + b * (1U + g), sizeof(double), "neutrino entry");
      bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(entry, cap, "neutrino history"), "neutrino");
      bytes = checkedMemoryBytesAdd(
          bytes, checkedMemoryBytesMultiply(k_journal_max_saved_entries, entry + sizeof(std::size_t), "journal"),
          "neutrino");
      bytes = checkedMemoryBytesAdd(
          bytes, checkedMemoryBytesAdd(checkedMemoryBytesMultiply(1U + g, cap * sizeof(double), "workspace"),
                                       checkedMemoryBytesMultiply(4U + g, b * sizeof(double), "workspace"),
                                       "workspace"),
          "neutrino");
      const std::uint64_t payload = checkedMemoryBytesMultiply(
          16U + 2U * b + 2U * b * g + 2U * cap + checkedMemoryBytesMultiply(cap * (1U + g), b, "payload rows"),
          sizeof(double), "neutrino payload");
      bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(2U, payload, "payload copies"), "neutrino");
    }
    if (governor != nullptr) {
      m_reservation = governor->reserve(core::MemoryClass::kCanonicalPersistent, bytes, k_neutrino_response_module);
    }
  }
  const double ln_lo = std::log(m_settings.k_min_h_mpc);
  const double ln_hi = std::log(m_settings.k_max_h_mpc);
  m_bin_ln_edges.resize(bins + 1U);
  m_bin_k_h_mpc.resize(bins);
  for (std::size_t i = 0; i <= bins; ++i) {
    m_bin_ln_edges[i] = ln_lo + (ln_hi - ln_lo) * static_cast<double>(i) / static_cast<double>(bins);
  }
  for (std::size_t i = 0; i < bins; ++i) m_bin_k_h_mpc[i] = std::exp(0.5 * (m_bin_ln_edges[i] + m_bin_ln_edges[i + 1U]));
  m_current_ratio.assign(bins, 0.0);
  m_current_multiplier.assign(bins, 1.0);
  // Pass 05 (M05-06): the opening-row journal and the rows it restores are
  // reserved for EVERY method (transfer_ratio included), so begin/rollback
  // never allocate; rollback is noexcept and must not reach the allocator.
  const std::size_t groups = m_groups.size();
  m_initial_delta_ratio.reserve(bins * groups);
  m_initial_theta_ratio_s.reserve(bins * groups);
  m_journal_initial_delta_ratio.reserve(bins * groups);
  m_journal_initial_theta_ratio_s.reserve(bins * groups);
  m_spectrum.k_h_mpc.reserve(bins);
  m_spectrum.modes.reserve(bins);
  m_spectrum.cold_power.reserve(bins);
  m_spectrum.ratio.reserve(bins);
  m_journal_current_ratio.reserve(bins);
  m_journal_current_multiplier.reserve(bins);
  if (m_settings.method == Method::kLinearResponse) {
    m_history_s.reserve(m_settings.history_capacity);
    m_history_a.reserve(m_settings.history_capacity);
    m_history_amplitude.reserve(m_settings.history_capacity * bins);
    m_history_ratio.reserve(m_settings.history_capacity * bins * groups);
    m_journal_saved_index.reserve(k_journal_max_saved_entries);
    m_journal_saved_s.reserve(k_journal_max_saved_entries);
    m_journal_saved_a.reserve(k_journal_max_saved_entries);
    m_journal_saved_amplitude.reserve(k_journal_max_saved_entries * bins);
    m_journal_saved_ratio.reserve(k_journal_max_saved_entries * bins * groups);
    // A02-04: per-solve workspaces are members reserved once (no per-solve
    // allocation inside the PM transaction).
    m_work_history_amplitude_ratio.reserve(m_settings.history_capacity);
    m_work_history_ratio.reserve(m_settings.history_capacity * groups);
    m_work_new_row.reserve(bins * groups);
    m_work_power.reserve(bins);
    m_work_modes.reserve(bins);
    m_work_amplitude.reserve(bins);
    m_work_observed.reserve(bins);
  }
  if (m_reservation.pending()) m_reservation.commit();
}

void NeutrinoSpectralSource::beginTransaction() {
  if (m_journal_open) throw std::logic_error("neutrino response transaction is already open");
  if (m_solve_open) throw std::logic_error("neutrino response transaction opened inside a PM solve");
  // Pass 05 (M05-06): strong guarantee. Every journal vector was reserved at
  // construction for its bounded size, so the assigns below cannot allocate;
  // the check makes a violated invariant a refusal BEFORE anything changes.
  if (m_journal_initial_delta_ratio.capacity() < m_initial_delta_ratio.size() ||
      m_journal_initial_theta_ratio_s.capacity() < m_initial_theta_ratio_s.size() ||
      m_journal_current_ratio.capacity() < m_current_ratio.size() ||
      m_journal_current_multiplier.capacity() < m_current_multiplier.size()) {
    throw std::logic_error("neutrino response journal is not pre-reserved (transaction refused)");
  }
  m_journal_size = m_history_s.size();
  m_journal_min_size = m_journal_size;
  m_journal_initial_scale_factor = m_initial_scale_factor;
  // Capacities are reserved at construction for the linear-response method;
  // the transfer-ratio method keeps bins-sized vectors only (assign never
  // exceeds the existing size there either).
  m_journal_initial_delta_ratio.assign(m_initial_delta_ratio.begin(), m_initial_delta_ratio.end());
  m_journal_initial_theta_ratio_s.assign(m_initial_theta_ratio_s.begin(), m_initial_theta_ratio_s.end());
  m_journal_current_ratio.assign(m_current_ratio.begin(), m_current_ratio.end());
  m_journal_current_multiplier.assign(m_current_multiplier.begin(), m_current_multiplier.end());
  m_journal_saved_index.clear();
  m_journal_saved_s.clear();
  m_journal_saved_a.clear();
  m_journal_saved_amplitude.clear();
  m_journal_saved_ratio.clear();
  m_journal_open = true;
}

void NeutrinoSpectralSource::commitTransaction() noexcept {
  m_journal_open = false;
  m_journal_saved_index.clear();
  m_journal_saved_s.clear();
  m_journal_saved_a.clear();
  m_journal_saved_amplitude.clear();
  m_journal_saved_ratio.clear();
}

void NeutrinoSpectralSource::rollbackTransaction() noexcept {
  if (!m_journal_open) return;
  const std::size_t bins = m_bin_k_h_mpc.size();
  const std::size_t row = bins * m_groups.size();
  // 1. Drop every node appended by the rejected attempt.
  const std::size_t keep = m_journal_min_size;
  m_history_s.resize(keep);
  m_history_a.resize(keep);
  m_history_amplitude.resize(keep * bins);
  m_history_ratio.resize(keep * row);
  // 2. Re-append the accepted nodes a replay truncation popped, in index order
  //    (saved in decreasing index order while popping). Capacity is reserved,
  //    so no allocation occurs.
  for (std::size_t n = m_journal_saved_index.size(); n-- > 0U;) {
    m_history_s.push_back(m_journal_saved_s[n]);
    m_history_a.push_back(m_journal_saved_a[n]);
    for (std::size_t b = 0; b < bins; ++b) m_history_amplitude.push_back(m_journal_saved_amplitude[n * bins + b]);
    for (std::size_t b = 0; b < row; ++b) m_history_ratio.push_back(m_journal_saved_ratio[n * row + b]);
  }
  // 3. Opening scalars and rows (initial epoch included: an attempt that was
  //    the first use restores the empty-history status exactly).
  m_initial_scale_factor = m_journal_initial_scale_factor;
  m_initial_delta_ratio.assign(m_journal_initial_delta_ratio.begin(), m_journal_initial_delta_ratio.end());
  m_initial_theta_ratio_s.assign(m_journal_initial_theta_ratio_s.begin(), m_journal_initial_theta_ratio_s.end());
  m_current_ratio.assign(m_journal_current_ratio.begin(), m_journal_current_ratio.end());
  m_current_multiplier.assign(m_journal_current_multiplier.begin(), m_journal_current_multiplier.end());
  m_solve_open = false;
  commitTransaction();
}

std::unique_ptr<NeutrinoSpectralSource> NeutrinoSpectralSource::fromConfig(const core::SimulationConfig& config,
                                                                           const parallel::MpiContext* mpi,
                                                                           core::MemoryGovernor* governor) {
  const core::NeutrinoPerturbationConfig& nu = config.extended.neutrinos;
  if (nu.method != core::NeutrinoMethodConfig::kTransferRatio && nu.method != core::NeutrinoMethodConfig::kLinearResponse) {
    return nullptr;
  }
  const core::LambdaCdmBackground background(core::cosmologyBackgroundConfigFromSimulation(config));
  std::vector<spectral::BoltzmannTransferEpoch> epochs;
  for (std::size_t i = 0; i < nu.table_paths.size(); ++i) {
    spectral::BoltzmannLoadRequest request;
    request.path = nu.table_paths[i];
    request.expected_sha256 = nu.table_sha256.at(i);
    request.format = nu.table_format;
    request.declared_gauge = nu.table_gauge;
    request.declared_redshift = nu.table_redshifts.at(i);
    request.omega_baryon = config.cosmology.omega_baryon;
    epochs.push_back(spectral::loadBoltzmannTransferEpoch(request, background));
  }
  if (nu.method == core::NeutrinoMethodConfig::kLinearResponse) {
    for (const auto& epoch : epochs) {
      if (!epoch.hasVelocities()) {
        throw std::runtime_error("neutrinos.method=linear_response: table '" + epoch.path +
                                 "' has no Newtonian-gauge theta_cb/theta_ncdm (initial velocity term)");
      }
    }
  }
  NeutrinoSourceSettings settings;
  settings.method = nu.method;
  settings.k_bins = nu.response_k_bins;
  settings.history_capacity = nu.response_history_capacity;
  settings.k_min_h_mpc = nu.response_k_min_h_mpc;
  settings.k_max_h_mpc = nu.response_k_max_h_mpc;
  settings.hubble_param = config.cosmology.hubble_param;
  settings.code_length_mpc = 1.0 / core::comovingMpcToCode(config, 1.0);
  settings.omega_baryon = config.cosmology.omega_baryon;
  return std::make_unique<NeutrinoSpectralSource>(background, spectral::BoltzmannTransferSet(std::move(epochs)),
                                                  settings, mpi, governor);
}

double NeutrinoSpectralSource::densityFraction(double scale_factor) const {
  const double omega_nu = m_background.totalMassiveNeutrinoDensityParameter(scale_factor);
  const double omega_cb = m_background.coldMatterDensityParameter0() / (scale_factor * scale_factor * scale_factor);
  return omega_nu / omega_cb;
}

double NeutrinoSpectralSource::superconformalTimeSi(double scale_factor) const {
  // s measured from the first response epoch (only differences enter).
  return superconformalTimeIntervalSi(m_background, m_initial_scale_factor, scale_factor);
}

std::size_t NeutrinoSpectralSource::binIndex(double k_pm) const noexcept {
  if (!(k_pm > 0.0)) return k_no_bin;
  const double ln_k = std::log(k_pm / (m_settings.hubble_param * m_settings.code_length_mpc));
  if (ln_k < m_bin_ln_edges.front() || ln_k >= m_bin_ln_edges.back()) return k_no_bin;
  const double width = (m_bin_ln_edges.back() - m_bin_ln_edges.front()) / static_cast<double>(m_bin_k_h_mpc.size());
  const auto bin = static_cast<std::size_t>((ln_k - m_bin_ln_edges.front()) / width);
  return std::min(bin, m_bin_k_h_mpc.size() - 1U);
}

void NeutrinoSpectralSource::requireWavenumberDomain(double k_min_pm, double k_max_pm) const {
  const double lo = k_min_pm / (m_settings.hubble_param * m_settings.code_length_mpc);
  const double hi = k_max_pm / (m_settings.hubble_param * m_settings.code_length_mpc);
  if (lo < m_settings.k_min_h_mpc || hi > m_settings.k_max_h_mpc) {
    throw std::runtime_error("PM mesh wavenumbers [" + std::to_string(lo) + ", " + std::to_string(hi) +
                             "] h/Mpc exceed neutrinos.response_k_min/max_h_mpc [" +
                             std::to_string(m_settings.k_min_h_mpc) + ", " + std::to_string(m_settings.k_max_h_mpc) +
                             "] (no extrapolation of the neutrino source)");
  }
}

bool NeutrinoSpectralSource::needsObservation() const noexcept {
  return m_settings.method == core::NeutrinoMethodConfig::kLinearResponse && !m_solve_is_rebuild;
}

void NeutrinoSpectralSource::beginSolve(double scale_factor) {
  if (!std::isfinite(scale_factor) || !(scale_factor > 0.0)) throw std::invalid_argument("invalid PM scale factor");
  m_solve_scale_factor = scale_factor;
  m_solve_open = true;
  m_solve_is_rebuild = m_next_solve_is_rebuild &&
      m_settings.method == core::NeutrinoMethodConfig::kLinearResponse && !m_history_a.empty() &&
      m_history_a.back() == scale_factor;
  m_next_solve_is_rebuild = false;
  if (m_settings.method != core::NeutrinoMethodConfig::kLinearResponse || m_solve_is_rebuild) return;
  const std::size_t bins = m_bin_k_h_mpc.size();
  const std::size_t row = bins * m_groups.size();
  // Deterministic replay after a rejected step: entries at a >= current are discarded.
  while (!m_history_a.empty() && m_history_a.back() >= scale_factor) {
    if (m_journal_open && m_history_a.size() <= m_journal_size &&
        m_history_a.size() <= m_journal_min_size) {
      // An ACCEPTED node (present at transaction opening) is about to be
      // popped by replay: journal it so a rollback can restore it.
      if (m_journal_saved_index.size() >= k_journal_max_saved_entries) {
        throw std::runtime_error(
            "neutrino linear-response replay would truncate more accepted history entries than the bounded "
            "rollback journal holds (refused; entries are never dropped)");
      }
      const std::size_t index = m_history_a.size() - 1U;
      m_journal_saved_index.push_back(index);
      m_journal_saved_s.push_back(m_history_s.back());
      m_journal_saved_a.push_back(m_history_a.back());
      m_journal_saved_amplitude.insert(m_journal_saved_amplitude.end(),
                                       m_history_amplitude.end() - static_cast<std::ptrdiff_t>(bins),
                                       m_history_amplitude.end());
      m_journal_saved_ratio.insert(m_journal_saved_ratio.end(),
                                   m_history_ratio.end() - static_cast<std::ptrdiff_t>(row),
                                   m_history_ratio.end());
      m_journal_min_size = index;
    }
    m_history_a.pop_back();
    m_history_s.pop_back();
    m_history_amplitude.resize(m_history_amplitude.size() - bins);
    m_history_ratio.resize(m_history_ratio.size() - row);
  }
  if (m_history_a.empty()) {
    m_initial_scale_factor = scale_factor;
    m_initial_delta_ratio.assign(row, 0.0);
    m_initial_theta_ratio_s.assign(row, 0.0);
    // theta_s = a theta_conformal; CLASS theta in 1/Mpc with c = 1 -> c / Mpc in SI.
    const double theta_unit = scale_factor * k::k_speed_of_light_si / k::k_megaparsec_si;
    for (std::size_t g = 0; g < m_groups.size(); ++g) {
      for (std::size_t b = 0; b < bins; ++b) {
        const double k_h = m_bin_k_h_mpc[b];
        double delta = 0.0;
        double theta = 0.0;
        if (m_groups.size() == 1U) {
          delta = m_tables.ncdmToColdRatio(k_h, scale_factor);
          theta = m_tables.thetaNcdmOverDeltaCold(k_h, scale_factor);
        } else {
          // Equal-mass members share density and pressure: a plain mean.
          for (const std::size_t i : m_groups[g].species) {
            delta += m_tables.speciesToColdRatio(i, k_h, scale_factor);
            theta += m_tables.thetaSpeciesOverDeltaCold(i, k_h, scale_factor);
          }
          delta /= static_cast<double>(m_groups[g].species.size());
          theta /= static_cast<double>(m_groups[g].species.size());
        }
        m_initial_delta_ratio[g * bins + b] = delta;
        m_initial_theta_ratio_s[g * bins + b] = theta_unit * theta;
      }
    }
  }
}

void NeutrinoSpectralSource::finalizeObservation(std::span<const double> local_bin_power,
                                                 std::span<const double> local_bin_modes) {
  if (!m_solve_open) throw std::logic_error("finalizeObservation without beginSolve");
  m_solve_open = false;
  if (m_solve_is_rebuild) return;
  const double a = m_solve_scale_factor;
  if (m_settings.method == core::NeutrinoMethodConfig::kTransferRatio) {
    computeTransferRatio(a);
    return;
  }
  const std::size_t bins = m_bin_k_h_mpc.size();
  if (local_bin_power.size() != bins || local_bin_modes.size() != bins) {
    throw std::logic_error("neutrino response observation has the wrong bin count");
  }
  std::vector<double>& power = m_work_power;
  std::vector<double>& modes = m_work_modes;
  power.assign(local_bin_power.begin(), local_bin_power.end());
  modes.assign(local_bin_modes.begin(), local_bin_modes.end());
  if (m_mpi != nullptr && m_mpi->isEnabled() && m_mpi->worldSize() > 1) {
    m_mpi->allreduceSumDoublesInPlace(power);
    m_mpi->allreduceSumDoublesInPlace(modes);
  }
  // rms amplitude per bin; bins without mesh modes interpolate ln A in ln k
  // between observed bins (growth ratios are smooth in k) and take the nearest
  // observed bin beyond the observed range. At least one bin must be observed.
  // A01-09 label: the per-bin RMS amplitude history assumes the response of
  // each shell is phase-coherent with the cold field (linear, binned,
  // isotropic approximation of the Vlasov response; not exact nonlinear).
  std::vector<double>& amplitude = m_work_amplitude;
  amplitude.assign(bins, 0.0);
  std::vector<std::size_t>& observed = m_work_observed;
  observed.clear();
  for (std::size_t b = 0; b < bins; ++b) {
    if (modes[b] > 0.0 && power[b] > 0.0) {
      amplitude[b] = std::sqrt(power[b] / modes[b]);
      observed.push_back(b);
    }
  }
  if (observed.empty()) {
    throw std::runtime_error("neutrino linear response: no PM mode fell into the response k bins");
  }
  for (std::size_t b = 0; b < bins; ++b) {
    if (amplitude[b] > 0.0) continue;
    const auto upper = std::lower_bound(observed.begin(), observed.end(), b);
    if (upper == observed.begin()) {
      amplitude[b] = amplitude[observed.front()];
    } else if (upper == observed.end()) {
      amplitude[b] = amplitude[observed.back()];
    } else {
      const std::size_t hi = *upper;
      const std::size_t lo = *(upper - 1);
      const double t = (std::log(m_bin_k_h_mpc[b]) - std::log(m_bin_k_h_mpc[lo])) /
                       (std::log(m_bin_k_h_mpc[hi]) - std::log(m_bin_k_h_mpc[lo]));
      amplitude[b] = std::exp((1.0 - t) * std::log(amplitude[lo]) + t * std::log(amplitude[hi]));
    }
  }
  computeLinearResponse(a, amplitude);
}

void NeutrinoSpectralSource::computeTransferRatio(double a) {
  const double f = densityFraction(a);
  for (std::size_t b = 0; b < m_bin_k_h_mpc.size(); ++b) {
    m_current_ratio[b] = m_tables.ncdmToColdRatio(m_bin_k_h_mpc[b], a);
    m_current_multiplier[b] = 1.0 + f * m_current_ratio[b];
  }
}

double NeutrinoSpectralSource::evaluateLinearResponse(std::size_t bin, double s_now, double a_now,
                                                      std::span<const double> s_nodes,
                                                      std::span<const double> a_nodes,
                                                      std::span<const double> amplitude_over_now,
                                                      std::span<const double> ratio_nodes,
                                                      std::size_t group) const {
  const std::size_t groups = m_groups.size();
  if (s_nodes.empty() || s_nodes.size() != a_nodes.size() || s_nodes.size() != amplitude_over_now.size() ||
      s_nodes.size() * groups != ratio_nodes.size() || group >= groups) {
    throw std::invalid_argument("linear response history arrays are inconsistent");
  }
  static_cast<void>(a_now);
  const double k_si = m_bin_k_h_mpc.at(bin) * m_settings.hubble_param * m_pm_k_to_si;
  const double ku0 = k_si * m_groups[group].velocity_scale_m_s;
  const std::size_t initial = group * m_bin_k_h_mpc.size() + bin;
  const double rho_crit0 = m_background.criticalDensity0Si();
  const double omega_cb0 = m_background.coldMatterDensityParameter0();
  const double four_pi_g = 4.0 * k::k_pi * k::k_newton_g_si;
  // Initial free-streaming term (node 0 is the initial epoch s_i).
  const double tau0 = s_now - s_nodes.front();
  double ratio = (m_initial_delta_ratio.at(initial) - m_initial_theta_ratio_s.at(initial) * tau0) *
                 fermiDiracCharacteristicFunction(ku0 * tau0) * amplitude_over_now.front();
  // Gravitational response: trapezoid over the history nodes plus the current
  // endpoint, where the (s - s') weight vanishes.
  const auto integrand = [&](std::size_t j) {
    const double a = a_nodes[j];
    const double lag = s_now - s_nodes[j];
    const double rho_cb = omega_cb0 * rho_crit0 / (a * a * a);
    double nu_source = 0.0;  // sum_h rho_h R_h
    if (groups == 1U) {
      nu_source = m_background.totalMassiveNeutrinoDensityParameter(a) * rho_crit0 * ratio_nodes[j];
    } else {
      for (std::size_t h = 0; h < groups; ++h) {
        nu_source += groupDensityParameter(h, a) * rho_crit0 * ratio_nodes[j * groups + h];
      }
    }
    const double a4 = a * a * a * a;
    return lag * fermiDiracCharacteristicFunction(ku0 * lag) * four_pi_g * a4 * (rho_cb + nu_source) *
           amplitude_over_now[j];
  };
  double integral = 0.0;
  for (std::size_t j = 0; j + 1U < s_nodes.size(); ++j) {
    integral += 0.5 * (s_nodes[j + 1U] - s_nodes[j]) * (integrand(j) + integrand(j + 1U));
  }
  integral += 0.5 * (s_now - s_nodes.back()) * integrand(s_nodes.size() - 1U);  // endpoint value 0
  ratio += integral;
  return ratio;
}

void NeutrinoSpectralSource::computeLinearResponse(double a, std::span<const double> amplitude) {
  const std::size_t bins = m_bin_k_h_mpc.size();
  if (m_history_s.size() >= m_settings.history_capacity) {
    throw std::runtime_error("neutrino linear-response history reached neutrinos.response_history_capacity = " +
                             std::to_string(m_settings.history_capacity) +
                             " entries (refused; entries are never dropped). Raise the capacity.");
  }
  const double s_now = superconformalTimeSi(a);
  const std::size_t n = m_history_s.size();
  const std::size_t groups = m_groups.size();
  std::vector<double>& amp_ratio = m_work_history_amplitude_ratio;
  std::vector<double>& ratios = m_work_history_ratio;
  std::vector<double>& row = m_work_new_row;
  amp_ratio.resize(n);  // capacity reserved at construction (n < capacity)
  ratios.resize(n * groups);
  row.resize(bins * groups);
  for (std::size_t b = 0; b < bins; ++b) {
    for (std::size_t j = 0; j < n; ++j) {
      amp_ratio[j] = m_history_amplitude[j * bins + b] / amplitude[b];
      for (std::size_t g = 0; g < groups; ++g) ratios[j * groups + g] = m_history_ratio[(j * groups + g) * bins + b];
    }
    for (std::size_t g = 0; g < groups; ++g) {
      row[g * bins + b] = n > 0U ? evaluateLinearResponse(b, s_now, a, m_history_s, m_history_a, amp_ratio, ratios, g)
                                 : m_initial_delta_ratio[g * bins + b];
    }
    if (groups == 1U) {
      m_current_ratio[b] = row[b];
    } else {
      double weighted = 0.0;
      double total = 0.0;
      for (std::size_t g = 0; g < groups; ++g) {
        const double omega = groupDensityParameter(g, a);
        weighted += omega * row[g * bins + b];
        total += omega;
      }
      m_current_ratio[b] = weighted / total;
    }
  }
  m_history_s.push_back(s_now);
  m_history_a.push_back(a);
  m_history_amplitude.insert(m_history_amplitude.end(), amplitude.begin(), amplitude.end());
  m_history_ratio.insert(m_history_ratio.end(), row.begin(), row.end());
  const double f = densityFraction(a);
  for (std::size_t b = 0; b < bins; ++b) m_current_multiplier[b] = 1.0 + f * m_current_ratio[b];
}

double NeutrinoSpectralSource::groupDensityParameter(std::size_t group, double scale_factor) const {
  double omega = 0.0;
  for (const std::size_t i : m_groups[group].species) {
    omega += m_background.massiveNeutrinoDensityParameter(i, scale_factor);
  }
  return omega;
}

void NeutrinoSpectralSource::recordSpectrum(std::span<const double> local_bin_power,
                                            std::span<const double> local_bin_modes) {
  const std::size_t bins = m_bin_k_h_mpc.size();
  if (local_bin_power.size() != bins || local_bin_modes.size() != bins) {
    throw std::logic_error("neutrino species spectrum has the wrong bin count");
  }
  m_spectrum.cold_power.assign(local_bin_power.begin(), local_bin_power.end());
  m_spectrum.modes.assign(local_bin_modes.begin(), local_bin_modes.end());
  if (m_mpi != nullptr && m_mpi->isEnabled() && m_mpi->worldSize() > 1) {
    m_mpi->allreduceSumDoublesInPlace(m_spectrum.cold_power);
    m_mpi->allreduceSumDoublesInPlace(m_spectrum.modes);
  }
  // PM length unit cubed -> (Mpc/h)^3.
  const double length = m_settings.code_length_mpc * m_settings.hubble_param;
  for (std::size_t b = 0; b < bins; ++b) {
    m_spectrum.cold_power[b] =
        m_spectrum.modes[b] > 0.0 ? m_spectrum.cold_power[b] / m_spectrum.modes[b] * length * length * length : 0.0;
  }
  const double a = m_solve_scale_factor;
  const double f = densityFraction(a);
  m_spectrum.scale_factor = a;
  m_spectrum.neutrino_fraction = f / (1.0 + f);
  m_spectrum.k_h_mpc.assign(m_bin_k_h_mpc.begin(), m_bin_k_h_mpc.end());
  m_spectrum.ratio.assign(m_current_ratio.begin(), m_current_ratio.end());
}

double NeutrinoSpectralSource::multiplier(double k_pm) const noexcept {
  const double ln_k = std::log(k_pm / (m_settings.hubble_param * m_settings.code_length_mpc));
  const std::size_t bins = m_bin_k_h_mpc.size();
  const double ln_first = std::log(m_bin_k_h_mpc.front());
  const double ln_last = std::log(m_bin_k_h_mpc.back());
  if (!(ln_k > ln_first)) return m_current_multiplier.front();
  if (!(ln_k < ln_last)) return m_current_multiplier.back();
  const double width = (ln_last - ln_first) / static_cast<double>(bins - 1U);
  const double u = (ln_k - ln_first) / width;
  const auto lo = std::min(static_cast<std::size_t>(u), bins - 2U);
  const double t = u - static_cast<double>(lo);
  return (1.0 - t) * m_current_multiplier[lo] + t * m_current_multiplier[lo + 1U];
}

std::uint64_t NeutrinoSpectralSource::fingerprint() const noexcept {
  std::uint64_t h = 0x6e75726573706f6eULL;
  h = mix(h, static_cast<std::uint64_t>(m_settings.method));
  h = mix(h, m_bin_k_h_mpc.size());
  h = mix(h, m_history_s.size());
  if (!m_history_s.empty()) h = mix(h, std::bit_cast<std::uint64_t>(m_history_s.back()));
  h = mix(h, std::bit_cast<std::uint64_t>(m_initial_scale_factor));
  return h;
}

std::size_t NeutrinoSpectralSource::serializedBytes() const noexcept {
  const std::size_t values = m_initial_delta_ratio.size() + m_initial_theta_ratio_s.size() + m_history_s.size() +
                             m_history_a.size() + m_history_amplitude.size() + m_history_ratio.size() +
                             m_current_ratio.size() + m_current_multiplier.size();
  return (6U + 8U + values) * sizeof(double);
}

core::ModuleSidecarBlock NeutrinoSpectralSource::serialize() const {
  core::ModuleSidecarBlock block;
  block.module_name = k_neutrino_response_module;
  block.schema_version =
      m_groups.size() > 1U ? k_neutrino_response_schema_unequal_masses : k_neutrino_response_schema;
  std::vector<std::byte>& out = block.payload;
  // A04-10: one exact allocation (no incremental growth next to the
  // retained sidecar): 3 u64 + 3 f64 header, 8 length-prefixed arrays.
  out.reserve(serializedBytes());
  appendU64(out, static_cast<std::uint64_t>(m_settings.method));
  appendU64(out, m_bin_k_h_mpc.size());
  appendU64(out, m_identity_hash);  // schema v2 (corrective pass 04, A02-02)
  appendF64(out, m_settings.k_min_h_mpc);
  appendF64(out, m_settings.k_max_h_mpc);
  appendF64(out, m_initial_scale_factor);
  appendVector(out, m_initial_delta_ratio);
  appendVector(out, m_initial_theta_ratio_s);
  appendVector(out, m_history_s);
  appendVector(out, m_history_a);
  appendVector(out, m_history_amplitude);
  appendVector(out, m_history_ratio);
  appendVector(out, m_current_ratio);
  appendVector(out, m_current_multiplier);
  return block;
}

void NeutrinoSpectralSource::restore(const core::ModuleSidecarBlock& block) {
  // Schema 2 adds the physics/table identity hash; schema 1 (pass 01-05) is
  // read for compatibility with semantic validation only (its provenance is
  // constrained by the outer checkpoint configuration hash).
  // Unequal masses exist only from schema 4; equal masses end at schema 3.
  const std::uint32_t current =
      m_groups.size() > 1U ? k_neutrino_response_schema_unequal_masses : k_neutrino_response_schema;
  const std::uint32_t oldest = m_groups.size() > 1U ? current : 1U;
  if (block.module_name != k_neutrino_response_module || block.schema_version < oldest ||
      block.schema_version > current || block.particle_indexed) {
    throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar has an incompatible schema");
  }
  // A04-10 migration policy: schema 1 (no identity) and 2 (partial identity)
  // are accepted ONLY when the caller certifies that the outer restart
  // authority verified the normalized configuration hash (restoreLegacy);
  // a plain restore requires the current schema's complete identity.
  if (block.schema_version != current && !m_allow_legacy_identity) {
    throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar schema " +
                             std::to_string(block.schema_version) +
                             " lacks the complete physics identity; restore it only through a restart whose "
                             "configuration hash was verified (restart refused)");
  }
  Reader reader{block.payload, 0U};
  const std::size_t bins = m_bin_k_h_mpc.size();
  if (reader.u64() != static_cast<std::uint64_t>(m_settings.method) || reader.u64() != bins) {
    throw std::runtime_error(std::string(k_neutrino_response_module) +
                             " sidecar was written with a different neutrino method or k binning (restart refused)");
  }
  const std::uint64_t stored_identity = block.schema_version >= 2U ? reader.u64() : m_identity_hash;
  if (block.schema_version == current && stored_identity != m_identity_hash) {
    throw std::runtime_error(std::string(k_neutrino_response_module) +
                             " sidecar was written with different transfer tables, background or response binning "
                             "(identity hash mismatch; restart refused)");
  }
  if (reader.f64() != m_settings.k_min_h_mpc || reader.f64() != m_settings.k_max_h_mpc) {
    throw std::runtime_error(std::string(k_neutrino_response_module) +
                             " sidecar was written with a different k range (restart refused)");
  }
  const std::size_t cap = m_settings.history_capacity;
  // Pass 05 (M05-06): two passes over the payload. Pass 1 validates every
  // header, count and consistency rule without materializing an array (the
  // pass-04 code built four full temporary history copies next to the live
  // history and the serialized sidecar). Pass 2 copies straight into the
  // pre-reserved live vectors; after pass 1 it cannot throw, so a refused
  // sidecar leaves the live history untouched (strong guarantee).
  const std::size_t payload_begin = reader.offset;
  (void)reader.f64();
  const std::size_t row = bins * m_groups.size();
  const std::size_t n_delta = reader.skipVec(row);
  const std::size_t n_theta = reader.skipVec(row);
  const std::size_t n_s = reader.skipVec(cap);
  const std::size_t n_a = reader.skipVec(cap);
  const std::size_t n_amp = reader.skipVec(cap * bins);
  const std::size_t n_ratio = reader.skipVec(cap * row);
  const std::size_t n_current = reader.skipVec(bins);
  const std::size_t n_multiplier = reader.skipVec(bins);
  if (n_a != n_s || n_amp != n_s * bins || n_ratio != n_s * row) {
    throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar history is inconsistent");
  }
  if (n_current != bins || n_multiplier != bins || reader.offset != block.payload.size()) {
    throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar has trailing or missing data");
  }
  // Corrective pass 04 (A02-02): semantic validation in the same no-copy
  // first pass. A non-empty history needs complete initial rows (the first
  // evaluation indexes them) and a positive finite initial epoch; epochs are
  // finite, positive and strictly increasing in a and in s; the
  // amplitudes (divisors of the response) are finite and > 0; ratios and
  // multipliers are finite. Nothing is mutated before all checks pass.
  {
    const auto fail = [](const char* why) {
      throw std::runtime_error(std::string(k_neutrino_response_module) + " sidecar semantically invalid: " + why +
                               " (restart refused)");
    };
    Reader scan{block.payload, payload_begin};
    const double a_initial = scan.f64();
    const auto values = [&scan](auto&& check) {
      const std::uint64_t n = scan.u64();
      for (std::uint64_t i = 0; i < n; ++i) check(static_cast<std::size_t>(i), scan.f64());
    };
    if (n_s > 0U) {
      if (!(a_initial > 0.0) || !std::isfinite(a_initial)) fail("non-positive or non-finite initial epoch");
      if (n_delta != row || n_theta != row) fail("history without complete initial rows");
    }
    values([&](std::size_t, double v) { if (!std::isfinite(v)) fail("non-finite initial delta ratio"); });
    values([&](std::size_t, double v) { if (!std::isfinite(v)) fail("non-finite initial theta ratio"); });
    double previous_s = -std::numeric_limits<double>::infinity();
    values([&](std::size_t, double v) {
      if (!std::isfinite(v) || !(v > previous_s)) fail("superconformal times not finite and strictly increasing");
      previous_s = v;
    });
    double previous_a = 0.0;
    values([&](std::size_t i, double v) {
      if (!std::isfinite(v) || !(v > previous_a)) fail("scale factors not finite, positive and strictly increasing");
      if (i == 0U && n_s > 0U && v < a_initial * (1.0 - 1.0e-12)) fail("first history epoch precedes the initial epoch");
      previous_a = v;
    });
    values([&](std::size_t, double v) { if (!(v > 0.0) || !std::isfinite(v)) fail("non-positive history amplitude"); });
    values([&](std::size_t, double v) { if (!std::isfinite(v)) fail("non-finite history ratio"); });
    values([&](std::size_t, double v) { if (!std::isfinite(v)) fail("non-finite current ratio"); });
    values([&](std::size_t, double v) { if (!(v > 0.0) || !std::isfinite(v)) fail("non-positive current multiplier"); });
  }
  if (m_history_s.capacity() < n_s || m_history_a.capacity() < n_a ||
      m_history_amplitude.capacity() < n_amp || m_history_ratio.capacity() < n_ratio ||
      m_initial_delta_ratio.capacity() < n_delta || m_initial_theta_ratio_s.capacity() < n_theta ||
      m_current_ratio.capacity() < bins || m_current_multiplier.capacity() < bins) {
    throw std::runtime_error(std::string(k_neutrino_response_module) +
                             " sidecar exceeds the reserved history capacity (restart refused)");
  }
  if (m_journal_open || m_solve_open) {
    throw std::logic_error("neutrino history restore inside an open transaction or PM solve (refused)");
  }
  reader.offset = payload_begin;
  m_initial_scale_factor = reader.f64();
  reader.vecInto(m_initial_delta_ratio);
  reader.vecInto(m_initial_theta_ratio_s);
  reader.vecInto(m_history_s);
  reader.vecInto(m_history_a);
  reader.vecInto(m_history_amplitude);
  reader.vecInto(m_history_ratio);
  reader.vecInto(m_current_ratio);
  reader.vecInto(m_current_multiplier);
}

double NeutrinoSpectralSource::lastHistoryScaleFactor() const noexcept {
  return m_history_a.empty() ? 0.0 : m_history_a.back();
}

bool NeutrinoSpectralSource::restoreFrom(const core::ModuleSidecarRegistry& registry,
                                         bool outer_config_hash_verified) {
  m_allow_legacy_identity = outer_config_hash_verified;
  struct Reset {
    bool& flag;
    ~Reset() { flag = false; }
  } reset{m_allow_legacy_identity};
  return restoreFrom(registry);
}

bool NeutrinoSpectralSource::restoreFrom(const core::ModuleSidecarRegistry& registry) {
  const core::ModuleSidecarBlock* block = registry.find(k_neutrino_response_module);
  if (block == nullptr) return false;
  restore(*block);
  return true;
}

}  // namespace cosmosim::neutrinos
