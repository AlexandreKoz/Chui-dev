// EXP-S03-b evolving lightcone. See lightcone_product.hpp for the definitions.

#include "cosmosim/observables/lightcone_product.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "core/internal/sha256.hpp"
#include "cosmosim/core/constants.hpp"
#include "cosmosim/observables/cmb_secondaries.hpp"
#include "cosmosim/observables/fits_writer.hpp"
#include "cosmosim/observables/gas_science_view.hpp"
#include "cosmosim/observables/radio_transfer.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::observables {
namespace {

namespace k = core::constants;
namespace fs = std::filesystem;

constexpr std::size_t k_planes = 4U;  // y, tau, kSZ, DM
constexpr std::size_t k_ray_batch = 64U;
constexpr std::uint64_t k_segment_limit = std::uint64_t{1} << 22U;
constexpr double k_scale_factor_match = 1.0e-10;  // relative; accepted endpoints are reproduced to rounding
constexpr const char* k_manifest_schema = "chui_lightcone_manifest_v1";
constexpr const char* k_summary_schema = "chui_lightcone_summary_v2";
constexpr const char* k_summary_schema_v1 = "chui_lightcone_summary_v1";  // no map checksums

// Gas of one ray segment of one snapshot, sent to the root as raw bytes.
struct Sample {
  std::uint64_t ray = 0;
  std::uint64_t patch_id = 0;
  double s_begin = 0.0;  // comoving code length from the near end of the shell
  double s_end = 0.0;
  double n_e_comoving = 0.0;
  double temperature_k = 0.0;
  double v_radial_m_s = 0.0;
};
static_assert(std::is_trivially_copyable_v<Sample> && sizeof(Sample) == 56U);

template <typename Fn>
void collectively(const parallel::MpiContext* mpi, const char* phase, Fn&& fn) {
  if (mpi == nullptr || !mpi->isEnabled() || mpi->worldSize() <= 1) {
    fn();
    return;
  }
  std::exception_ptr failure;
  try {
    fn();
  } catch (...) {
    failure = std::current_exception();
  }
  mpi->rethrowCollectivePreparationFailure(failure, phase);
}

[[nodiscard]] bool sameScaleFactor(double a, double b) {
  return std::abs(a - b) <= k_scale_factor_match * std::max(std::abs(a), std::abs(b));
}

void syncPath(const fs::path& path) {
#if defined(__unix__) || defined(__APPLE__)
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("lightcone: cannot open '" + path.string() + "' for fsync");
  const int rc = ::fsync(fd);
  ::close(fd);
  if (rc != 0) throw std::runtime_error("lightcone: fsync failed for '" + path.string() + "'");
#else
  (void)path;
#endif
}

void writeText(const fs::path& path, const std::string& text) {
  const fs::path partial = path.string() + ".partial";
  {
    std::ofstream out(partial, std::ios::trunc);
    out << text;
    out.flush();
    if (!out) throw std::runtime_error("lightcone: cannot write '" + path.string() + "'");
  }
  syncPath(partial);
  fs::rename(partial, path);
  syncPath(path.parent_path().empty() ? fs::path(".") : path.parent_path());
}

[[nodiscard]] std::string fileSha256(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("lightcone: cannot read '" + path.string() + "'");
  std::string bytes(static_cast<std::size_t>(fs::file_size(path)), '\0');  // sized once: the reserved amount
  if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
    throw std::runtime_error("lightcone: cannot read '" + path.string() + "'");
  }
  return core::internal::sha256Hex(bytes);
}

[[nodiscard]] std::uint64_t paddedDataBytes(std::uint64_t values) {
  return (values * sizeof(double) + 2879U) / 2880U * 2880U;
}

// One shell FITS file (header blocks and data), as written and as read back.
[[nodiscard]] std::uint64_t shellFileBytes(std::uint64_t rays) {
  return 2880U * 4U + paddedDataBytes(k_planes * rays);
}

constexpr std::array<const char*, k_planes> k_map_names{"compton_y", "tau_e", "ksz_dt_over_t", "dispersion_measure"};

// The shell rows of a manifest written by this configuration.
[[nodiscard]] std::vector<LightconeShellRecord> readManifestRows(const fs::path& path,
                                                                 const std::string& config_hash) {
  std::vector<LightconeShellRecord> shells;
  std::ifstream in(path);
  if (!in) return shells;
  std::string line;
  if (!std::getline(in, line) || line != std::string("schema = ") + k_manifest_schema) {
    throw std::runtime_error("lightcone: unknown manifest schema in '" + path.string() + "'");
  }
  if (!std::getline(in, line) || line != "config_hash = " + config_hash) {
    throw std::runtime_error("lightcone: '" + path.string() +
                             "' belongs to another run configuration (use a distinct stem or directory)");
  }
  while (std::getline(in, line)) {
    if (line.rfind("shell = ", 0) != 0) continue;
    std::istringstream row(line.substr(8));
    LightconeShellRecord shell;
    row >> shell.step >> shell.a_begin >> shell.a_end >> shell.sha256 >> shell.file;
    if (row.fail()) throw std::runtime_error("lightcone: malformed manifest row '" + line + "'");
    shells.push_back(shell);
  }
  return shells;
}

// Whether `shells` follow each other from the emission limit up to the state at `a`.
[[nodiscard]] bool coversUpTo(const std::vector<LightconeShellRecord>& shells, double limit, double a) {
  if (!(a > limit) || sameScaleFactor(a, limit)) return shells.empty();
  double reached = limit;
  for (const LightconeShellRecord& shell : shells) {
    if (!sameScaleFactor(shell.a_begin, reached)) return false;
    reached = shell.a_end;
  }
  return !shells.empty() && sameScaleFactor(reached, a);
}

// Whether a finished lightcone still is what its summary describes. A version 1
// summary holds no checksums, so only the presence and size of its maps count.
[[nodiscard]] bool summaryMatchesMaps(const fs::path& directory, const std::string& stem,
                                      const std::string& config_hash, std::size_t shells, std::uint64_t rays) {
  const fs::path path = directory / (stem + "_lightcone_summary.txt");
  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) return false;
  const bool legacy = line == std::string("schema = ") + k_summary_schema_v1;
  if (!legacy && line != std::string("schema = ") + k_summary_schema) {
    throw std::runtime_error("lightcone: unknown summary schema in '" + path.string() + "'");
  }
  bool config_matches = false;
  bool shells_match = false;
  std::vector<std::pair<std::string, std::string>> rows;  // file, sha256
  while (std::getline(in, line)) {
    config_matches = config_matches || line == "config_hash = " + config_hash;
    shells_match = shells_match || line == "shells = " + std::to_string(shells);
    if (line.rfind("map = ", 0) != 0) continue;
    std::istringstream row(line.substr(6));
    std::string sha256;
    std::string file;
    row >> sha256 >> file;
    rows.emplace_back(file, sha256);
  }
  if (!config_matches || !shells_match) return false;
  for (const char* name : k_map_names) {
    const std::string file = stem + "_lightcone_" + name + ".fits";
    std::error_code error;
    const std::uint64_t bytes = fs::file_size(directory / file, error);
    // one to four header blocks and the data
    if (error || bytes < 2880U + paddedDataBytes(rays) || bytes > 2880U * 4U + paddedDataBytes(rays)) return false;
    if (legacy) continue;
    const auto row = std::find_if(rows.begin(), rows.end(), [&](const auto& r) { return r.first == file; });
    if (row == rows.end() || fileSha256(directory / file) != row->second) return false;
  }
  return true;
}

[[nodiscard]] bool isHealpix(const core::LightconeConfig& lc) {
  return lc.pixelization == core::LightconePixelizationConfig::kHealpixRing;
}

[[nodiscard]] std::uint64_t rayCount(const core::LightconeConfig& lc) {
  const std::uint64_t side = isHealpix(lc) ? lc.healpix_nside : lc.pixels_per_side;
  return (isHealpix(lc) ? 12U : 1U) * side * side;
}

// Pixel axes shared by shell files and final maps.
[[nodiscard]] FitsImage pixelImage(const core::LightconeConfig& lc) {
  FitsImage image;
  if (isHealpix(lc)) {
    FitsAxis axis;
    axis.length = rayCount(lc);
    axis.ctype = "HPXPIX";
    image.axes.push_back(axis);
    image.string_keys.emplace_back("PIXTYPE", "HEALPIX");
    image.string_keys.emplace_back("ORDERING", "RING");
    image.history.push_back("EXP-S03-b lightcone (NOT_QUALIFIED): radial rays to HEALPix pixel centres of the box "
                            "frame, periodic box tiled with fixed orientation, fields linear in a between "
                            "accepted states");
    image.history.push_back("nside=" + std::to_string(lc.healpix_nside) +
                            ";max_redshift=" + std::to_string(lc.max_redshift));
    return image;
  }
  const double t = std::tan(0.5 * lc.field_of_view_deg * k::k_pi / 180.0);
  const std::size_t n = lc.pixels_per_side;
  for (const char* name : {"TAN_E1", "TAN_E2"}) {
    FitsAxis axis;
    axis.length = n;
    axis.ctype = name;
    axis.cunit = "tan";
    axis.crval = -t + t / static_cast<double>(n);
    axis.cdelt = 2.0 * t / static_cast<double>(n);
    image.axes.push_back(axis);
  }
  image.history.push_back("EXP-S03-b lightcone (NOT_QUALIFIED): radial rays, periodic box tiled with fixed "
                          "orientation, fields linear in a between accepted states");
  image.history.push_back("theta_deg=" + std::to_string(lc.axis_theta_deg) + ";phi_deg=" +
                          std::to_string(lc.axis_phi_deg) + ";field_of_view_deg=" +
                          std::to_string(lc.field_of_view_deg) + ";max_redshift=" + std::to_string(lc.max_redshift));
  return image;
}

[[nodiscard]] std::string fitsCard(const std::string& key, const std::string& value) {
  std::string card = key;
  card.resize(8U, ' ');
  if (key != "END") card += "= " + value;
  card.resize(80U, ' ');
  return card;
}

// A full-sky map in the HEALPix FITS convention (empty primary array, then a
// binary table with one double column), as HEALPix readers expect it.
void writeHealpixMap(const fs::path& path, const std::string& name, const FitsImage& image, std::uint32_t nside) {
  const auto number = [](std::uint64_t v) {
    const std::string text = std::to_string(v);
    return std::string(20U - std::min<std::size_t>(20U, text.size()), ' ') + text;
  };
  const auto text = [](const std::string& v) {
    std::string quoted = v;
    if (quoted.size() < 8U) quoted.resize(8U, ' ');
    return "'" + quoted + "'";
  };
  const auto real = [](double v) {
    std::ostringstream out;
    out.precision(13);
    out << std::scientific << std::uppercase << v;
    return std::string(20U - std::min<std::size_t>(20U, out.str().size()), ' ') + out.str();
  };
  const auto block = [](std::string header) {
    header += fitsCard("END", "");
    header.resize((header.size() + 2879U) / 2880U * 2880U, ' ');
    return header;
  };
  const std::uint64_t pixels = image.data.size();
  const std::string primary = block(fitsCard("SIMPLE", std::string(19U, ' ') + "T") + fitsCard("BITPIX", number(8U)) +
                                    fitsCard("NAXIS", number(0U)) + fitsCard("EXTEND", std::string(19U, ' ') + "T"));
  std::string table = fitsCard("XTENSION", text("BINTABLE")) + fitsCard("BITPIX", number(8U)) +
                      fitsCard("NAXIS", number(2U)) + fitsCard("NAXIS1", number(sizeof(double))) +
                      fitsCard("NAXIS2", number(pixels)) + fitsCard("PCOUNT", number(0U)) +
                      fitsCard("GCOUNT", number(1U)) + fitsCard("TFIELDS", number(1U)) +
                      fitsCard("TTYPE1", text(name)) + fitsCard("TFORM1", text("1D")) +
                      fitsCard("TUNIT1", text(image.bunit)) + fitsCard("PIXTYPE", text("HEALPIX")) +
                      fitsCard("ORDERING", text("RING")) + fitsCard("NSIDE", number(nside)) +
                      fitsCard("INDXSCHM", text("IMPLICIT")) + fitsCard("FIRSTPIX", number(0U)) +
                      fitsCard("LASTPIX", number(pixels - 1U)) + fitsCard("OBJECT", text("FULLSKY"));
  for (const auto& [key, value] : image.real_keys) table += fitsCard(key, real(value));
  const fs::path partial = path.string() + ".partial";
  {
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    const std::string header = primary + block(std::move(table));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const double value : image.data) {
      std::uint64_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      char bytes[8];
      for (std::size_t b = 0; b < 8U; ++b) bytes[b] = static_cast<char>((bits >> (56U - 8U * b)) & 0xFFU);
      out.write(bytes, 8);
    }
    const std::string padding(static_cast<std::size_t>(paddedDataBytes(pixels) - pixels * sizeof(double)), '\0');
    out.write(padding.data(), static_cast<std::streamsize>(padding.size()));
    out.flush();
    if (!out) throw std::runtime_error("lightcone: cannot write '" + path.string() + "'");
  }
  fs::rename(partial, path);
}

}  // namespace

LightconeRecorder::LightconeRecorder(const core::SimulationConfig& config, const parallel::MpiContext* mpi)
    : m_mpi(mpi),
      m_config(config),
      m_units(core::makeUnitSystem(config.units.length_unit, config.units.mass_unit, config.units.velocity_unit)),
      m_background(core::cosmologyBackgroundConfigFromSimulation(config)),
      m_a_observer(config.numerics.a_end) {
  const core::LightconeConfig& lc = config.extended.lightcone;
  if (!lc.enabled) throw std::invalid_argument("LightconeRecorder constructed with lightcone.enabled=false");
  const double a_min = 0.999 * std::min({config.numerics.a_begin, emissionLimit(), 0.999});
  m_distance = std::make_unique<lightcone::ComovingDistanceTable>(m_background, a_min);
  m_observer_code = {core::comovingMpcToCode(config, lc.observer_x_mpc_comoving),
                     core::comovingMpcToCode(config, lc.observer_y_mpc_comoving),
                     core::comovingMpcToCode(config, lc.observer_z_mpc_comoving)};
}

double LightconeRecorder::emissionLimit() const noexcept {
  return std::max(m_config.numerics.a_begin, 1.0 / (1.0 + m_config.extended.lightcone.max_redshift));
}

std::filesystem::path LightconeRecorder::manifestPath() const {
  return m_directory / (m_config.extended.lightcone.output_stem + "_lightcone_manifest.txt");
}

bool LightconeRecorder::distributed() const noexcept {
  return m_mpi != nullptr && m_mpi->isEnabled() && m_mpi->worldSize() > 1;
}

bool LightconeRecorder::isRoot() const noexcept { return !distributed() || m_mpi->isRoot(); }

LightconeRecorder::Snapshot LightconeRecorder::capture(const core::SimulationState& state, double a,
                                                       core::MemoryGovernor* governor) const {
  Snapshot snapshot;
  snapshot.a = a;
  const std::optional<std::uint32_t> owner =
      distributed() ? std::optional<std::uint32_t>(static_cast<std::uint32_t>(m_mpi->worldRank())) : std::nullopt;
  std::array<double, 3> lo{1e300, 1e300, 1e300};
  std::array<double, 3> hi{-1e300, -1e300, -1e300};
  double finest = std::numeric_limits<double>::infinity();
  std::vector<std::size_t> owned;
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (state.patches.cell_count[p] == 0U || (owner && state.patches.owning_rank[p] != *owner)) continue;
    owned.push_back(p);
    const std::array<double, 3> origin{state.patches.origin_x_comoving[p], state.patches.origin_y_comoving[p],
                                       state.patches.origin_z_comoving[p]};
    const std::array<double, 3> extent{state.patches.extent_x_comoving[p], state.patches.extent_y_comoving[p],
                                       state.patches.extent_z_comoving[p]};
    const std::array<std::uint32_t, 3> dims{state.patches.cell_dim_x[p], state.patches.cell_dim_y[p],
                                            state.patches.cell_dim_z[p]};
    for (std::size_t ax = 0; ax < 3U; ++ax) {
      lo[ax] = std::min(lo[ax], origin[ax]);
      hi[ax] = std::max(hi[ax], origin[ax] + extent[ax]);
      if (dims[ax] > 0U) finest = std::min(finest, extent[ax] / dims[ax]);
    }
  }
  if (distributed()) {
    for (std::size_t ax = 0; ax < 3U; ++ax) {
      lo[ax] = m_mpi->allreduceMinDouble(lo[ax]);
      hi[ax] = -m_mpi->allreduceMinDouble(-hi[ax]);
    }
    finest = m_mpi->allreduceMinDouble(finest);
  }
  const std::array<double, 3> box = core::boxSizeCode(m_config);
  collectively(m_mpi, "lightcone.geometry", [&] {
    for (std::size_t ax = 0; ax < 3U; ++ax) {
      if (!std::isfinite(finest) || !(std::abs((hi[ax] - lo[ax]) - box[ax]) <= 1.0e-9 * box[ax])) {
        throw std::runtime_error("lightcone: the gas leaf patches must tile the whole periodic box");
      }
      snapshot.domain_origin[ax] = lo[ax];
      snapshot.domain_extent[ax] = hi[ax] - lo[ax];
    }
  });
  snapshot.finest_width = finest;
  collectively(m_mpi, "lightcone.capture", [&] {
    const std::uint64_t geometry_bytes =
        owned.empty() ? 0U
                      : lightcone::LeafGeometry::constructionBytes(state.patches, snapshot.domain_origin,
                                                                   snapshot.domain_extent, owner);
    // cell values held until the next step, plus the accessor's transient volume lane
    const std::uint64_t cell_bytes = core::checkedMemoryBytesMultiply(
        state.cells.size(), sizeof(CellValues) + sizeof(double), "lightcone cell values");
    if (governor != nullptr) {
      snapshot.reservation = governor->reserve(
          core::MemoryClass::kDiagnostic,
          core::checkedMemoryBytesAdd(geometry_bytes, cell_bytes, "lightcone snapshot"), "observables.lightcone_state");
      snapshot.reservation.commit();
    }
    if (owned.empty()) return;
    snapshot.geometry.emplace(lightcone::LeafGeometry::fromPatches(state.patches, snapshot.domain_origin,
                                                                   snapshot.domain_extent,
                                                                   lightcone::RayBoundary::kPeriodic, owner,
                                                                   &state.cells));
    snapshot.cells.resize(state.cells.size());
    const GasScienceAccessor gas(state, m_units, a);
    for (const std::size_t p : owned) {
      for (std::uint32_t c = 0; c < state.patches.cell_count[p]; ++c) {
        const std::size_t row = static_cast<std::size_t>(state.patches.first_cell[p]) + c;
        CellValues& values = snapshot.cells.at(row);
        values.n_e_comoving = gas.electronDensity(row).require("n_e") * a * a * a;
        values.temperature_k = gas.temperature(row).require("T");
        values.velocity_m_s = gas.peculiarVelocity(row);
      }
    }
  });
  return snapshot;
}

void LightconeRecorder::writeManifest() const {
  std::ostringstream text;
  text.precision(17);
  text << "schema = " << k_manifest_schema << "\nconfig_hash = " << m_config_hash
       << "\nobserver_scale_factor = " << m_a_observer << '\n';
  for (const LightconeShellRecord& shell : m_shells) {
    text << "shell = " << shell.step << ' ' << shell.a_begin << ' ' << shell.a_end << ' ' << shell.sha256 << ' '
         << shell.file << '\n';
  }
  writeText(manifestPath(), text.str());
}

void LightconeRecorder::reconcile(std::uint64_t step, double a, core::MemoryGovernor* governor) {
  const fs::path& out = m_directory;
  fs::create_directories(out);
  m_shells.clear();
  m_superseded.clear();
  m_restore.clear();
  m_complete = false;
  m_restored_step = step;
  const std::uint64_t rays = rayCount(m_config.extended.lightcone);
  core::MemoryReservation read_buffer;  // one shell or map file at a time, for its checksum
  if (governor != nullptr) {
    read_buffer = governor->reserve(core::MemoryClass::kDiagnostic, shellFileBytes(rays),
                                    "observables.lightcone_reconcile");
    read_buffer.commit();
  }
  std::vector<LightconeShellRecord> later;
  for (const LightconeShellRecord& shell : readManifestRows(manifestPath(), m_config_hash)) {
    (shell.step <= step ? m_shells : later).push_back(shell);
  }
  const double limit = emissionLimit();
  const std::string& stem = m_config.extended.lightcone.output_stem;
  const bool finished = fs::exists(out / (stem + "_lightcone_summary.txt"));  // written last
  std::string damage;  // why the recorded shells cannot be used
  double reached = limit;
  for (const LightconeShellRecord& shell : m_shells) {
    if (!sameScaleFactor(shell.a_begin, reached)) break;
    if (!fs::exists(out / shell.file) || fileSha256(out / shell.file) != shell.sha256) {
      damage = "lightcone: shell '" + shell.file + "' does not match its recorded SHA-256";
      break;
    }
    reached = shell.a_end;
  }
  // Nothing on disk changes here: the run may still be refused after this.
  if (!damage.empty() || !coversUpTo(m_shells, limit, a)) {
    // An earlier resume may have set aside the shells this state needs.
    if (finished || !recoverSetAside(step, a)) {
      if (!damage.empty()) throw std::runtime_error(damage);
      throw std::runtime_error("lightcone: the recorded shells do not cover the run up to the restored state (a=" +
                               std::to_string(a) + "); resume in the output directory of the original run");
    }
    return;
  }
  const bool at_end = later.empty() && !m_shells.empty() && sameScaleFactor(m_shells.back().a_end, m_a_observer);
  if (finished) {
    if (!at_end) {
      throw std::runtime_error("lightcone: '" + out.string() +
                               "' holds a finished lightcone that this run would replace; move it or use another "
                               "output directory or lightcone.output_stem");
    }
    m_complete = summaryMatchesMaps(out, stem, m_config_hash, m_shells.size(), rays);
    if (m_complete) return;
    m_superseded.push_back(stem + "_lightcone_summary.txt");  // rebuilt from the shells
  }
  if (step == 0U && !later.empty()) {
    throw std::runtime_error("lightcone: '" + out.string() +
                             "' holds shells of an earlier run; resume that run from its checkpoint, or use another "
                             "output directory or lightcone.output_stem");
  }
  for (const LightconeShellRecord& shell : later) m_superseded.push_back(shell.file);
  if (!at_end || finished) {  // maps without a matching summary are replaced
    for (const char* name : k_map_names) m_superseded.push_back(stem + "_lightcone_" + name + ".fits");
  }
}

// Looks through the manifests of earlier set-asides, newest first, for shells
// that reach the restored state. Fills m_shells, m_restore and m_superseded;
// changes nothing on disk.
bool LightconeRecorder::recoverSetAside(std::uint64_t step, double a) {
  const std::string& stem = m_config.extended.lightcone.output_stem;
  const fs::path root = m_directory / (stem + "_lightcone_superseded");
  if (!fs::is_directory(root)) return false;
  std::vector<std::pair<fs::file_time_type, fs::path>> asides;
  for (const auto& entry : fs::directory_iterator(root)) {
    const fs::path manifest = entry.path() / manifestPath().filename();
    if (fs::is_regular_file(manifest)) asides.emplace_back(fs::last_write_time(manifest), entry.path());
  }
  std::sort(asides.rbegin(), asides.rend());
  const std::vector<LightconeShellRecord> live = readManifestRows(manifestPath(), m_config_hash);
  const auto holds = [](const fs::path& path, const std::string& sha256) {
    return fs::is_regular_file(path) && fileSha256(path) == sha256;
  };
  for (const auto& [time, aside] : asides) {
    std::vector<LightconeShellRecord> chosen;
    for (const LightconeShellRecord& shell : readManifestRows(aside / manifestPath().filename(), m_config_hash)) {
      if (shell.step <= step) chosen.push_back(shell);
    }
    if (!coversUpTo(chosen, emissionLimit(), a)) continue;
    std::vector<std::pair<fs::path, std::string>> restore;  // source, file
    std::vector<std::string> replaced;
    bool complete = true;
    for (const LightconeShellRecord& shell : chosen) {
      if (holds(m_directory / shell.file, shell.sha256)) continue;
      // The set-aside that listed it moved only the later shells: look in all.
      fs::path source;
      for (const auto& other : asides) {
        if (holds(other.second / shell.file, shell.sha256)) {
          source = other.second / shell.file;
          break;
        }
      }
      if (source.empty()) {
        complete = false;
        break;
      }
      restore.emplace_back(source, shell.file);
      replaced.push_back(shell.file);
    }
    if (!complete) continue;
    for (const LightconeShellRecord& shell : live) {
      if (std::none_of(chosen.begin(), chosen.end(), [&](const auto& c) { return c.file == shell.file; })) {
        replaced.push_back(shell.file);
      }
    }
    for (const char* name : k_map_names) replaced.push_back(stem + "_lightcone_" + name + ".fits");
    m_shells = std::move(chosen);
    m_restore = std::move(restore);
    m_superseded = std::move(replaced);
    return true;
  }
  return false;
}

// Sets aside what this run replaces, then brings back recovered shells.
void LightconeRecorder::applyPending() {
  setAsideSuperseded();
  if (m_restore.empty()) return;
  for (const auto& [source, file] : m_restore) {
    const fs::path target = m_directory / file;
    const fs::path partial = target.string() + ".partial";
    fs::create_directories(target.parent_path());
    fs::copy_file(source, partial, fs::copy_options::overwrite_existing);
    syncPath(partial);
    fs::rename(partial, target);
    syncPath(target.parent_path());
  }
  m_restore.clear();
  writeManifest();
}

// Moves what a resumed run replaces into its own folder; nothing is deleted.
void LightconeRecorder::setAsideSuperseded() {
  std::vector<std::string> present;
  for (const std::string& file : m_superseded) {
    if (fs::exists(m_directory / file)) present.push_back(file);
  }
  m_superseded.clear();
  if (present.empty()) return;
  const fs::path root = m_directory / (m_config.extended.lightcone.output_stem + "_lightcone_superseded");
  fs::path aside;
  for (std::uint64_t k = 1U; aside.empty() || fs::exists(aside); ++k) {
    aside = root / ("step" + std::to_string(m_restored_step) + "_" + std::to_string(k));
  }
  fs::create_directories(aside);
  if (fs::exists(manifestPath())) fs::copy_file(manifestPath(), aside / manifestPath().filename());
  for (const std::string& file : present) {
    fs::create_directories((aside / file).parent_path());
    fs::rename(m_directory / file, aside / file);
  }
}

void LightconeRecorder::begin(const fs::path& directory, const core::SimulationState& state, std::uint64_t step,
                              double a, core::MemoryGovernor* governor) {
  m_directory = directory;
  m_config_hash = state.metadata.normalized_config_hash_hex;
  m_previous.reset();
  collectively(m_mpi, "lightcone.reconcile", [&] {
    if (isRoot()) reconcile(step, a, governor);
  });
  m_previous = capture(state, a, governor);
}

void LightconeRecorder::record(const core::SimulationState& state, std::uint64_t step, double a_begin, double a_end,
                               core::MemoryGovernor* governor) {
  if (!m_previous.has_value() || !sameScaleFactor(m_previous->a, a_begin) || !(a_end > a_begin)) {
    throw std::logic_error("lightcone: an accepted step does not continue the previously recorded state");
  }
  Snapshot now = capture(state, a_end, governor);
  const Snapshot& before = *m_previous;
  const double a_near = std::min(a_end, m_a_observer);
  const double a_far = std::max(before.a, emissionLimit());
  if (!(a_near > a_far) || sameScaleFactor(a_near, a_far)) {
    m_previous = std::move(now);
    return;
  }

  const core::LightconeConfig& lc = m_config.extended.lightcone;
  const double length_m = m_units.length_si_per_code;
  const double chi_observer = m_distance->comovingDistanceM(m_a_observer);
  const double s_near = std::max(0.0, (m_distance->comovingDistanceM(a_near) - chi_observer) / length_m);
  const double s_far = (m_distance->comovingDistanceM(a_far) - chi_observer) / length_m;
  const double length = s_far - s_near;
  const std::size_t n = lc.pixels_per_side;  // tangent-plane field only
  const auto rays = static_cast<std::size_t>(rayCount(lc));

  const double finest = std::min(before.finest_width, now.finest_width);
  const double crossings = std::ceil(2.0 * length / finest) + 16.0;
  std::uint64_t max_segments = 0U;
  std::size_t batch = std::min(k_ray_batch, rays);
  core::MemoryReservation scratch;
  std::uint64_t headroom = governor != nullptr ? governor->snapshot().headroom_bytes
                                               : std::numeric_limits<std::uint64_t>::max();
  if (distributed()) headroom = m_mpi->allreduceMinUint64(headroom);
  collectively(m_mpi, "lightcone.admission", [&] {
    if (!(crossings < static_cast<double>(k_segment_limit))) {
      throw std::runtime_error("lightcone: one step's shell crosses too many cells (reduce the step or max_redshift)");
    }
    max_segments = static_cast<std::uint64_t>(crossings);
    // Per ray: traced segments, both sample lists (up to five copies on a
    // distributed root) and the integration pieces (two Gauss points each).
    const std::uint64_t per_segment = sizeof(lightcone::RaySegment) +
                                      2U * (distributed() ? 5U : 2U) * sizeof(Sample);
    const std::uint64_t pieces = max_segments * (4U * (sizeof(SzSegment) + sizeof(DispersionSegment)));
    // The shell's planes and, while its checksum is taken, the file just written.
    const std::uint64_t maps = core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesMultiply(rays, k_planes * sizeof(double), "lightcone maps"), shellFileBytes(rays),
        "lightcone maps");
    const auto bytes = [&](std::size_t b) {
      return core::checkedMemoryBytesAdd(
          core::checkedMemoryBytesMultiply(b, max_segments * per_segment, "lightcone ray batch"),
          core::checkedMemoryBytesAdd(pieces, maps, "lightcone scratch"), "lightcone scratch");
    };
    while (batch > 1U && bytes(batch) > headroom) batch /= 2U;
    if (governor != nullptr) {
      scratch = governor->reserve(core::MemoryClass::kDiagnostic, bytes(batch), "observables.lightcone_shell");
      scratch.commit();
    }
  });

  const double theta = lc.axis_theta_deg * k::k_pi / 180.0;
  const double phi = lc.axis_phi_deg * k::k_pi / 180.0;
  const std::array<double, 3> centre = lightcone::unitVectorFromAngles(theta, phi);
  const std::array<double, 3> e1{-std::sin(phi), std::cos(phi), 0.0};
  const std::array<double, 3> e2{centre[1] * e1[2] - centre[2] * e1[1], centre[2] * e1[0] - centre[0] * e1[2],
                                 centre[0] * e1[1] - centre[1] * e1[0]};
  const double half = std::tan(0.5 * lc.field_of_view_deg * k::k_pi / 180.0);
  const auto direction = [&](std::size_t ray) {
    if (isHealpix(lc)) return lightcone::healpixRingPixelDirection(lc.healpix_nside, ray);
    const double u = half * (2.0 * (static_cast<double>(ray % n) + 0.5) / static_cast<double>(n) - 1.0);
    const double v = half * (2.0 * (static_cast<double>(ray / n) + 0.5) / static_cast<double>(n) - 1.0);
    std::array<double, 3> d{};
    double norm = 0.0;
    for (std::size_t ax = 0; ax < 3U; ++ax) {
      d[ax] = centre[ax] + u * e1[ax] + v * e2[ax];
      norm += d[ax] * d[ax];
    }
    for (double& x : d) x /= std::sqrt(norm);
    return d;
  };

  std::vector<double> planes;
  if (isRoot()) planes.assign(k_planes * rays, 0.0);

  const auto sampleSnapshot = [&](const Snapshot& snapshot, std::size_t ray, std::vector<Sample>& samples) {
    if (!snapshot.geometry) return;
    const std::array<double, 3> d = direction(ray);
    std::array<double, 3> start{};
    for (std::size_t ax = 0; ax < 3U; ++ax) start[ax] = m_observer_code[ax] + s_near * d[ax];
    const auto segments = snapshot.geometry->traceOwnedRay(snapshot.geometry->wrap(start), d, length,
                                                           static_cast<std::size_t>(max_segments));
    for (const auto& segment : segments) {
      const CellValues& values = snapshot.cells.at(segment.cell_row);
      samples.push_back({ray, segment.patch_id, segment.s_begin, segment.s_end, values.n_e_comoving,
                         values.temperature_k,
                         values.velocity_m_s[0] * d[0] + values.velocity_m_s[1] * d[1] +
                             values.velocity_m_s[2] * d[2]});
    }
  };

  // Root: brings every rank's samples of one snapshot together, by ray.
  const auto gather = [&](std::vector<Sample>& samples) {
    if (!distributed()) return;
    const std::vector<std::uint8_t> bytes = m_mpi->gatherBytesToRoot(
        {reinterpret_cast<const std::uint8_t*>(samples.data()), samples.size() * sizeof(Sample)});
    collectively(m_mpi, "lightcone.gather", [&] {
      if (!isRoot()) return;
      samples.resize(bytes.size() / sizeof(Sample));
      if (!bytes.empty()) std::memcpy(samples.data(), bytes.data(), samples.size() * sizeof(Sample));
      std::stable_sort(samples.begin(), samples.end(),
                       [](const Sample& x, const Sample& y) { return x.ray < y.ray; });
    });
  };

  // Orders one ray's samples along the path and checks that they tile it.
  const auto order = [&](std::span<const Sample> unordered) {
    std::vector<lightcone::RaySegment> segments(unordered.size());
    for (std::size_t i = 0; i < unordered.size(); ++i) {
      segments[i].patch_id = unordered[i].patch_id;
      segments[i].cell_row = static_cast<std::uint32_t>(i);  // sample index, kept through the sort
      segments[i].s_begin = unordered[i].s_begin;
      segments[i].s_end = unordered[i].s_end;
    }
    lightcone::orderRaySegments(segments);
    const auto& merged = segments;
    lightcone::requireContiguousSegments(merged, length);
    std::vector<Sample> ordered;
    ordered.reserve(merged.size());
    for (const auto& segment : merged) ordered.push_back(unordered[segment.cell_row]);
    return ordered;
  };

  const double gauss = 0.5 / std::sqrt(3.0);
  const double a0 = before.a;
  const auto integrate = [&](const std::vector<Sample>& old_list, const std::vector<Sample>& new_list,
                             std::size_t ray) {
    std::vector<SzSegment> sz;
    std::vector<DispersionSegment> dm;
    sz.reserve(2U * (old_list.size() + new_list.size()));
    dm.reserve(2U * (old_list.size() + new_list.size()));
    std::size_t i = 0;
    std::size_t j = 0;
    double s = 0.0;
    while (i < old_list.size() && j < new_list.size()) {
      const Sample& x = old_list[i];
      const Sample& y = new_list[j];
      const double end = std::min(x.s_end, y.s_end);
      if (end > s) {
        for (const double offset : {0.5 - gauss, 0.5 + gauss}) {
          const double point = s + offset * (end - s);
          const double a = m_distance->scaleFactorAt(chi_observer + (s_near + point) * length_m);
          const double w = std::clamp((a - a0) / (a_end - a0), 0.0, 1.0);
          SzSegment piece;
          piece.path_proper_m = a * 0.5 * (end - s) * length_m;
          piece.electron_density_m3 = ((1.0 - w) * x.n_e_comoving + w * y.n_e_comoving) / (a * a * a);
          piece.electron_temperature_k = (1.0 - w) * x.temperature_k + w * y.temperature_k;
          piece.radial_velocity_m_s = (1.0 - w) * x.v_radial_m_s + w * y.v_radial_m_s;
          sz.push_back(piece);
          DispersionSegment d;
          d.path_proper_m = piece.path_proper_m;
          d.electron_density_m3 = piece.electron_density_m3;
          // observer frame 1 + z_obs = (1 + z)(1 + v_los / c), v_los positive receding
          d.redshift = lightcone::observedRedshift(m_a_observer / a - 1.0, piece.radial_velocity_m_s);
          dm.push_back(d);
        }
        s = end;
      }
      if (x.s_end <= end) ++i;
      if (y.s_end <= end) ++j;
    }
    const SzIntegrals integrals = integrateSz(sz);
    planes[ray] = integrals.compton_y;
    planes[rays + ray] = integrals.optical_depth;
    planes[2U * rays + ray] = integrals.ksz_delta_t_over_t;
    planes[3U * rays + ray] = integrateDispersion(dm).dm_m2;
  };

  for (std::size_t q0 = 0; q0 < rays; q0 += batch) {
    const std::size_t q1 = std::min(rays, q0 + batch);
    std::vector<Sample> old_samples;
    std::vector<Sample> new_samples;
    collectively(m_mpi, "lightcone.trace", [&] {
      for (std::size_t q = q0; q < q1; ++q) {
        sampleSnapshot(before, q, old_samples);
        sampleSnapshot(now, q, new_samples);
      }
    });
    gather(old_samples);
    gather(new_samples);
    collectively(m_mpi, "lightcone.integrate", [&] {
      if (!isRoot()) return;
      std::size_t old_at = 0;
      std::size_t new_at = 0;
      const auto take = [](const std::vector<Sample>& list, std::size_t& at, std::size_t ray) {
        const std::size_t first = at;
        while (at < list.size() && list[at].ray == ray) ++at;
        return std::span<const Sample>(list.data() + first, at - first);
      };
      for (std::size_t q = q0; q < q1; ++q) {
        integrate(order(take(old_samples, old_at, q)), order(take(new_samples, new_at, q)), q);
      }
    });
  }

  collectively(m_mpi, "lightcone.shell_write", [&] {
    if (!isRoot()) return;
    const std::uint64_t shell_bytes = shellFileBytes(rays);
    const std::uint64_t total = (m_shells.size() + 2U) * shell_bytes + (std::uint64_t{1} << 20U);
    if (total > static_cast<std::uint64_t>(lc.max_product_mib) << 20U) {
      throw std::runtime_error("lightcone: the shells would exceed lightcone.max_product_mib = " +
                               std::to_string(lc.max_product_mib) + " MiB");
    }
    applyPending();
    const std::string directory = lc.output_stem + "_lightcone_shells";
    fs::create_directories(m_directory / directory);
    LightconeShellRecord shell;
    shell.step = step;
    shell.a_begin = a_far;
    shell.a_end = a_end;
    shell.file = directory + "/shell_step" + std::to_string(step) + ".fits";
    FitsImage image = pixelImage(lc);
    FitsAxis plane;
    plane.length = k_planes;
    plane.ctype = "PLANE";
    image.axes.push_back(plane);
    image.history.push_back("planes: 1 compton_y, 2 tau_e, 3 ksz screened inside the shell, 4 dm [m^-2]");
    image.real_keys.emplace_back("AEMITMIN", a_far);
    image.real_keys.emplace_back("AEMITMAX", a_near);
    image.data = std::move(planes);
    const fs::path path = m_directory / shell.file;
    writeFitsImage(path.string(), image);
    syncPath(path);
    syncPath(path.parent_path());
    shell.sha256 = fileSha256(path);
    m_shells.push_back(shell);
    writeManifest();
  });
  m_previous = std::move(now);
}

bool LightconeRecorder::finalize(std::uint64_t step, core::MemoryGovernor* governor) {
  m_previous.reset();  // the run is over: give the held state and its lease back
  std::uint64_t complete = 0U;
  collectively(m_mpi, "lightcone.finalize", [&] {
    if (!isRoot() || m_shells.empty() || !sameScaleFactor(m_shells.back().a_end, m_a_observer)) return;
    if (m_complete) {  // finished by an earlier run and unchanged since
      complete = 1U;
      return;
    }
    applyPending();
    const core::LightconeConfig& lc = m_config.extended.lightcone;
    const fs::path& out = m_directory;
    const auto rays = static_cast<std::size_t>(rayCount(lc));
    // The four maps, one shell's planes and the shell file read for its checksum.
    core::MemoryReservation reservation;
    if (governor != nullptr) {
      reservation = governor->reserve(
          core::MemoryClass::kDiagnostic,
          core::checkedMemoryBytesAdd(
              core::checkedMemoryBytesMultiply(rays, 2U * k_planes * sizeof(double), "lightcone final maps"),
              shellFileBytes(rays), "lightcone final maps"),
          "observables.lightcone_maps");
      reservation.commit();
    }
    std::array<std::vector<double>, k_planes> maps;
    for (auto& map : maps) map.assign(rays, 0.0);
    std::vector<double> planes(k_planes * rays);
    // Nearest shell first: its electrons screen everything behind it.
    for (auto shell = m_shells.rbegin(); shell != m_shells.rend(); ++shell) {
      const fs::path path = out / shell->file;
      if (fileSha256(path) != shell->sha256) {
        throw std::runtime_error("lightcone: shell '" + shell->file + "' does not match its recorded SHA-256");
      }
      readFitsDoubles(path.string(), fs::file_size(path) - paddedDataBytes(planes.size()), 0U, planes);
      for (std::size_t q = 0; q < rays; ++q) {
        maps[0][q] += planes[q];
        maps[2][q] += std::exp(-maps[1][q]) * planes[2U * rays + q];
        maps[1][q] += planes[rays + q];
        maps[3][q] += planes[3U * rays + q];
      }
    }
    const std::array<const char*, k_planes> units{"dimensionless", "dimensionless", "dimensionless", "m-2"};
    std::string map_rows;
    for (std::size_t m = 0; m < k_planes; ++m) {
      FitsImage image = pixelImage(lc);
      image.bunit = units[m];
      image.real_keys.emplace_back("OBSSCALE", m_a_observer);
      image.real_keys.emplace_back("AEMITMIN", m_shells.front().a_begin);
      image.data = std::move(maps[m]);
      const std::string file = lc.output_stem + "_lightcone_" + k_map_names[m] + ".fits";
      if (isHealpix(lc)) {
        writeHealpixMap(out / file, k_map_names[m], image, lc.healpix_nside);
      } else {
        writeFitsImage((out / file).string(), image);
      }
      syncPath(out / file);
      map_rows += "map = " + fileSha256(out / file) + ' ' + file + '\n';
    }
    const std::array<double, 3> box = core::boxSizeCode(m_config);
    const double chi_max = m_distance->comovingDistanceM(m_shells.front().a_begin) -
                           m_distance->comovingDistanceM(m_a_observer);
    const auto replication = lightcone::replicationMetadata(
        std::min({box[0], box[1], box[2]}) * m_units.length_si_per_code, chi_max);
    std::ostringstream summary;
    summary.precision(17);
    summary << "schema = " << k_summary_schema << "\nstep = " << step << "\nconfig_hash = " << m_config_hash
            << "\nqualification = NOT_QUALIFIED\nobserver_scale_factor = " << m_a_observer
            << "\nemission_scale_factor_min = " << m_shells.front().a_begin << "\nshells = " << m_shells.size()
            << "\nchi_max_m = " << chi_max << "\nbox_size_m = " << replication.box_size_m
            << "\nreplicas_along_ray = " << replication.replicas_along_ray
            << "\nrepeated_structures = " << (replication.repeated_structures ? "true" : "false")
            << "\nmissing_mode_k_max_per_m = " << replication.missing_mode_k_max_per_m
            << "\nreplication_strategy = " << replication.strategy << '\n';
    if (isHealpix(lc)) summary << "pixelization = healpix_ring\nnside = " << lc.healpix_nside << '\n';
    summary
            << map_rows;
    writeText(out / (lc.output_stem + "_lightcone_summary.txt"), summary.str());
    complete = 1U;
  });
  return distributed() ? m_mpi->allreduceMaxUint64(complete) != 0U : complete != 0U;
}

}  // namespace cosmosim::observables
