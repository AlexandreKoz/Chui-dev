// CHUI-EXT-PHYS-REF-v1 I05 inline observable pipeline (source only, NOT
// compiled or executed in pass 01).

#include "cosmosim/observables/observable_pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#define CHUI_OBSERVABLES_POSIX_DURABLE 1
#else
#define CHUI_OBSERVABLES_POSIX_DURABLE 0
#endif

#include "core/internal/sha256.hpp"
#include "cosmosim/core/constants.hpp"
#include "cosmosim/core/simulation_mode.hpp"
#include "cosmosim/instruments/interferometry.hpp"
#include "cosmosim/lightcone/ray_geometry.hpp"
#include "cosmosim/observables/cmb_secondaries.hpp"
#include "cosmosim/observables/fits_writer.hpp"
#include "cosmosim/observables/gas_science_view.hpp"
#include "cosmosim/observables/radio_transfer.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::observables {
namespace {

namespace k = core::constants;

// Gas state of one ray segment, sampled by the rank that owns the leaf and
// sent to the root as raw bytes (homogeneous ranks). Unselected fields stay 0.
struct RaySample {
  std::uint64_t sightline = 0;  // index inside the current row batch
  std::uint64_t patch_id = 0;
  double s_begin = 0.0;
  double s_end = 0.0;
  double n_hi_m3 = 0.0;
  double temperature_k = 0.0;
  double v_los_m_s = 0.0;
  double n_e_m3 = 0.0;
  double n_hii_m3 = 0.0;
};
static_assert(std::is_trivially_copyable_v<RaySample> && sizeof(RaySample) == 72U);

inline constexpr std::uint64_t k_ray_gather_batch = 64U;

// Runs fn and, with several ranks, makes every rank throw if any rank did.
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

[[nodiscard]] const spectral::AtomicLine& s21cm() { return spectral::hydrogen21cm(); }

[[nodiscard]] std::vector<instruments::Station> loadStationLayout(const std::string& path, const std::string& sha) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open station layout '" + path + "'");
  const std::string bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (core::internal::sha256Hex(bytes) != sha) throw std::runtime_error("station layout SHA-256 mismatch");
  std::vector<instruments::Station> stations;
  std::istringstream stream(bytes);
  std::string line;
  while (std::getline(stream, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    instruments::Station st;
    row >> st.name >> st.enu_m[0] >> st.enu_m[1] >> st.enu_m[2];
    if (row.fail()) throw std::runtime_error("malformed station layout row '" + line + "'");
    stations.push_back(st);
  }
  if (stations.size() < 2U) throw std::runtime_error("station layout needs >= 2 stations");
  return stations;
}

[[nodiscard]] std::string fileName(const core::SimulationConfig& config, const std::string& product, std::uint64_t step) {
  std::ostringstream name;
  name << config.extended.observables.output_stem << '_' << product << "_step" << step;
  return name.str();
}

}  // namespace

ObservablePipeline::ObservablePipeline(const core::SimulationConfig& config, const parallel::MpiContext* mpi,
                                       core::MemoryGovernor* governor)
    : m_mpi(mpi),
      m_config(config),
      m_units(core::makeUnitSystem(config.units.length_unit, config.units.mass_unit, config.units.velocity_unit)),
      m_background(core::buildModePolicy(config.mode).cosmological_comoving_frame
                       ? core::LambdaCdmBackground(core::cosmologyBackgroundConfigFromSimulation(config))
                       : core::LambdaCdmBackground()) {
  const core::ObservablesConfig& o = config.extended.observables;
  if (!o.enabled) throw std::invalid_argument("ObservablePipeline constructed with observables.enabled=false");
  // A04-06 startup reconciliation runs at the first epoch, after the run
  // has claimed the output directory (A05-10 run isolation).
  if (o.hi_cube && o.hi_spin_model == core::HiSpinModelConfig::kCollisionalTable) {
    std::uint64_t file_bytes = 0U;
    collectively(m_mpi, "observables.collision_table_admission", [&] {
      std::error_code size_error;
      const std::uintmax_t size = std::filesystem::file_size(o.hi_collision_table_path, size_error);
      if (size_error) {
        throw std::runtime_error("cannot open 21 cm collision table '" + o.hi_collision_table_path + "'");
      }
      file_bytes = size;
      if (governor != nullptr) {
        // File string, stream copy, one line buffer, and four double columns of
        // at most 4 bytes per text byte while they grow.
        m_collision_table_reservation = governor->reserve(
            core::MemoryClass::kDiagnostic,
            core::checkedMemoryBytesAdd(
                core::checkedMemoryBytesMultiply(file_bytes, 16U, "21 cm collision table"), 4096U,
                "21 cm collision table"),
            "observables.collision_table");
        m_collision_table_reservation.commit();
      }
    });
    collectively(m_mpi, "observables.collision_table", [&] {
      std::ifstream input(o.hi_collision_table_path, std::ios::binary);
      if (!input) throw std::runtime_error("cannot open 21 cm collision table '" + o.hi_collision_table_path + "'");
      std::string bytes(static_cast<std::size_t>(file_bytes), '\0');
      if (!input.read(bytes.data(), static_cast<std::streamsize>(file_bytes)) || input.peek() != EOF) {
        throw std::runtime_error("21 cm collision table changed while it was read");
      }
      if (core::internal::sha256Hex(bytes) != o.hi_collision_table_sha256) {
        throw std::runtime_error("21 cm collision table SHA-256 mismatch");
      }
      m_collision_table =
          std::make_unique<CollisionalCouplingTable>(parseCollisionalCouplingTable(bytes, o.hi_collision_table_path));
    });
    // Keep only what the parsed table retains.
    const CollisionalCouplingTable& table = *m_collision_table;
    m_collision_table_reservation.shrinkTo(
        sizeof(table) + table.sha256.capacity() + table.reference.capacity() +
        (table.temperature_k.capacity() + table.kappa_hh.capacity() + table.kappa_eh.capacity() +
         table.kappa_ph.capacity()) * sizeof(double));
  }
}

bool ObservablePipeline::due(std::uint64_t step) const noexcept {
  const auto interval = m_config.extended.observables.interval_steps;
  return interval > 0U && step % interval == 0U;
}

namespace {

[[nodiscard]] std::uint64_t mul(std::uint64_t a, std::uint64_t b, const char* what) {
  return core::checkedMemoryBytesMultiply(a, b, what);
}
[[nodiscard]] std::uint64_t add(std::uint64_t a, std::uint64_t b, const char* what) {
  return core::checkedMemoryBytesAdd(a, b, what);
}

}  // namespace

std::uint64_t estimateObservableDiskBytes(const core::SimulationConfig& config, std::uint64_t stations,
                                          std::uint64_t channel_batch) {
  const core::ObservablesConfig& o = config.extended.observables;
  const core::InstrumentsConfig& in = config.extended.instruments;
  const std::uint64_t n2 = mul(o.sightlines_per_side, o.sightlines_per_side, "sightlines");
  const auto fits = [&](std::uint64_t values) {
    // Header <= 64 blocks (HISTORY provenance included); data padded.
    const std::uint64_t data = mul(values, sizeof(double), "FITS data");
    return add(64U * 2880U, add(data, 2880U, "FITS padding"), "FITS bytes");
  };
  std::uint64_t bytes = 0U;
  if (o.lyman_alpha_forest) bytes = add(bytes, fits(mul(n2, o.forest_pixels, "forest")), "disk");
  if (o.hi_cube) bytes = add(bytes, fits(mul(n2, o.hi_channels, "cube")), "disk");
  if (o.sz_maps) bytes = add(bytes, mul(3U, fits(n2), "maps"), "disk");
  if (o.dispersion_map) bytes = add(bytes, fits(n2), "disk");
  if (in.enabled && o.hi_cube) {
    const std::uint64_t channels = o.hi_channels;
    if (in.backend == core::InstrumentBackendConfig::kOskarExport) {
      // Per channel: one model file (header <= 512 B) with at most n^2
      // component lines of <= 200 B, plus channels.txt / observation.txt /
      // telescope files (<= 200 B per channel + 256 B per station + 64 KiB).
      bytes = add(bytes, mul(channels, add(512U, mul(n2, 200U, "OSKAR lines"), "OSKAR"), "OSKAR"), "disk");
      bytes = add(bytes, add(mul(channels, 200U, "channels"), add(mul(stations, 256U, "layout"), 65536U, "meta"),
                             "meta"), "disk");
    } else {
      const std::uint64_t baselines = instruments::baselineCount(stations);
      const std::uint64_t batch = std::max<std::uint64_t>(channel_batch, 1U);
      const std::uint64_t records = mul(in.time_steps, (channels + batch - 1U) / batch, "records");
      // header: 64 KiB fixed + <= 512 B per station (Jones provenance line)
      const std::uint64_t header = add(65536U, mul(stations, 512U, "station lines"), "header");
      const std::uint64_t per_record = add(5U * 8U, mul(baselines, 8U + 24U, "baseline metadata"), "record");
      const std::uint64_t samples = mul(mul(baselines, channels, "samples"), in.time_steps, "samples");
      bytes = add(bytes, add(header, add(mul(records, per_record, "records"), mul(samples, 65U, "vis"), "vis"),
                             "vis"), "disk");
    }
  }
  bytes = add(bytes, 1048576U, "summary + manifest");  // <= 1 MiB text products
  return bytes;
}

ObservableMemoryPlan planObservableMemory(const core::SimulationConfig& config, std::uint64_t max_segments,
                                          std::uint64_t station_count, std::uint64_t budget,
                                          std::uint64_t resident_bytes, int world_size) {
  const core::ObservablesConfig& o = config.extended.observables;
  const core::InstrumentsConfig& in = config.extended.instruments;
  ObservableMemoryPlan plan;
  const std::uint64_t n = o.sightlines_per_side;
  if (n == 0U || max_segments == 0U) throw std::invalid_argument("observable plan needs sightlines and segments");
  plan.sightlines_per_side = n;
  plan.max_segments_per_sightline = max_segments;
  plan.sky_component_batch = k_observable_sky_component_batch;
  // Per-sightline transients: traced leaf segments plus the product-specific
  // segment lists (each at most one entry per traced segment).
  std::uint64_t per_segment = sizeof(lightcone::RaySegment);
  if (o.lyman_alpha_forest) per_segment += sizeof(LineSegment);
  if (o.hi_cube) per_segment += sizeof(LineSegment);
  if (o.sz_maps) per_segment += sizeof(SzSegment);
  if (o.dispersion_map) per_segment += sizeof(DispersionSegment);
  // Each sample exists twice on one rank (traced and ordered) and, distributed,
  // up to five times on the root (send, gather round, gathered bytes, decoded
  // records, stable-sort scratch).
  const bool distributed = world_size > 1;
  per_segment += sizeof(lightcone::RaySegment);  // traced list and ordering list, one entry each
  const std::uint64_t sample_bytes = mul(distributed ? 5U : 2U, sizeof(RaySample), "ray sample bytes");
  const std::uint64_t segment_bytes = mul(max_segments, per_segment, "observable sightline segment bytes");
  const std::uint64_t ray_bytes = mul(max_segments, sample_bytes, "observable ray sample bytes");
  std::uint64_t ray_batch = distributed ? std::min<std::uint64_t>(n, k_ray_gather_batch) : 1U;
  const auto sightline_bytes = [&](std::uint64_t batch) {
    return add(segment_bytes, mul(batch, ray_bytes, "observable ray batch"), "observable sightline bytes");
  };
  // Values per sightline written to the streamed products.
  std::uint64_t values = 0;
  if (o.lyman_alpha_forest) values = add(values, o.forest_pixels, "observable values");
  if (o.hi_cube) values = add(values, o.hi_channels, "observable values");
  if (o.sz_maps) values = add(values, 3U, "observable values");
  if (o.dispersion_map) values = add(values, 1U, "observable values");
  const std::uint64_t row_values = mul(n, values, "observable row values");
  const std::uint64_t row_bytes = mul(row_values, sizeof(double), "observable row bytes");
  // Forest pass 2: read-back flux (8), complex FFT lane (16) and two
  // delta/power result lanes (16) per pixel; the persistent estimator holds
  // the PDF counts and two half-length power sums for the whole epoch.
  plan.forest_power_bytes = o.lyman_alpha_forest
      ? add(mul(o.forest_pixels, 40U, "forest read-back bytes"), mul(o.forest_pdf_bins, 16U, "forest PDF result"),
            "forest phase")
      : 0U;
  plan.estimator_bytes = o.lyman_alpha_forest
      ? add(mul(o.forest_pdf_bins, sizeof(double), "PDF counts"), mul(o.forest_pixels, sizeof(double), "power sums"),
            "forest estimator")
      : 0U;
  plan.resident_bytes = add(resident_bytes, plan.estimator_bytes, "observable resident owners");
  const bool instrument = in.enabled && o.hi_cube;
  const std::uint64_t channels = o.hi_channels;
  const auto instrument_bytes = [&](std::uint64_t channel_batch) -> std::uint64_t {
    if (!instrument) return 0U;
    if (in.backend == core::InstrumentBackendConfig::kOskarExport) {
      return add(mul(channel_batch, k_observable_oskar_open_file_bytes, "OSKAR open files"),
                 instruments::skyBatchBytes(plan.sky_component_batch, channel_batch), "OSKAR batch bytes");
    }
    return add(instruments::visibilityBatchBytes(station_count, channel_batch),
               instruments::skyBatchBytes(plan.sky_component_batch, channel_batch), "RIME batch bytes");
  };
  const auto peak = [&](std::uint64_t rows, std::uint64_t channel_batch) {
    const std::uint64_t compute = add(sightline_bytes(ray_batch), mul(rows, row_bytes, "observable batch"),
                                      "observable compute phase");
    const std::uint64_t phase = std::max({compute, add(segment_bytes, plan.forest_power_bytes, "forest phase"),
                                          instrument_bytes(channel_batch)});
    return add(phase, plan.resident_bytes, "observable peak");
  };
  std::uint64_t rows = std::min<std::uint64_t>(n, 64U);
  std::uint64_t channel_batch = instrument ? std::min<std::uint64_t>(channels, 1024U) : 0U;
  // Deterministic halving: rows first, then channels; values never change.
  while (peak(rows, channel_batch) > budget) {
    if (rows > 1U) {
      rows /= 2U;
    } else if (ray_batch > 1U) {
      ray_batch /= 2U;
    } else if (channel_batch > 1U) {
      channel_batch /= 2U;
    } else {
      throw std::runtime_error(
          "observables: the minimal batch (one sightline row, one channel) needs " +
          std::to_string(peak(1U, instrument ? 1U : 0U)) + " bytes but the governed headroom is " +
          std::to_string(budget) + " bytes; the product is refused before allocation");
    }
  }
  plan.rows_per_batch = rows;
  plan.ray_batch = ray_batch;
  plan.sightline_bytes = sightline_bytes(ray_batch);
  plan.visibility_channel_batch = channel_batch;
  plan.oskar_channel_batch = channel_batch;
  plan.row_batch_bytes = mul(rows, row_bytes, "observable batch");
  plan.instrument_bytes = instrument_bytes(channel_batch);
  plan.peak_bytes = peak(rows, channel_batch);
  return plan;
}

std::filesystem::path ObservablePipeline::stagingRoot() const {
  return std::filesystem::path(m_config.output.output_directory) / ".chui_observables_staging";
}

bool ObservablePipeline::distributed() const noexcept {
  return m_mpi != nullptr && m_mpi->isEnabled() && m_mpi->worldSize() > 1;
}

bool ObservablePipeline::writesProducts() const noexcept { return !distributed() || m_mpi->isRoot(); }

void ObservablePipeline::discardStaged() noexcept {
  if (!m_staged_step.has_value()) return;
  if (writesProducts()) {
    std::error_code ignored;
    std::filesystem::remove_all(stagingRoot() / ("step" + std::to_string(*m_staged_step)), ignored);
  }
  m_staged_step.reset();
  m_staged_files.clear();
  m_staged_generation.clear();
  m_staged_moved = false;
}

namespace {

// Manifest name of an accepted epoch, and its generation directories
// "<stem>_epoch_step<N>_gen<G>".
[[nodiscard]] std::string epochPrefix(const core::SimulationConfig& config, std::uint64_t step) {
  return config.extended.observables.output_stem + "_epoch_step" + std::to_string(step) + "_gen";
}

[[nodiscard]] std::string readManifestGeneration(const std::filesystem::path& manifest) {
  std::ifstream in(manifest);
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("generation = ", 0) == 0) return line.substr(13);
  }
  return {};
}

// Continuation v03 (A05-10): flush file contents (or a directory entry) to
// stable storage. POSIX: fsync of the file / directory descriptor. Elsewhere
// no portable directory sync exists; the guarantee is then limited to
// process-crash recovery (documented, never claimed as power-loss safe).
void syncPath(const std::filesystem::path& path) {
#if CHUI_OBSERVABLES_POSIX_DURABLE
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("observables: cannot open '" + path.string() + "' for fsync");
  const int rc = ::fsync(fd);
  ::close(fd);
  if (rc != 0) throw std::runtime_error("observables: fsync failed for '" + path.string() + "'");
#else
  (void)path;
#endif
}

}  // namespace

// Continuation v03 (A05-10): one output directory belongs to one run
// configuration. The first epoch writes <stem>_observables_owner.txt with
// the normalized configuration hash (exclusive create); a different hash is
// refused (a restart of the same run reuses it). Recovery may then remove
// unreferenced generations of THIS stem only.
void ObservablePipeline::claimOutputOwnership(const std::string& config_hash) {
  namespace fs = std::filesystem;
  const fs::path out(m_config.output.output_directory);
  fs::create_directories(out);
  const fs::path owner = out / (m_config.extended.observables.output_stem + "_observables_owner.txt");
  std::error_code ec;
  if (fs::exists(owner, ec)) {
    std::ifstream in(owner);
    std::string line;
    std::getline(in, line);
    if (line != "config_hash = " + config_hash) {
      throw std::runtime_error("observables: output directory '" + out.string() + "' with stem '" +
                               m_config.extended.observables.output_stem +
                               "' belongs to another run configuration; refused (use a distinct stem or directory)");
    }
    return;
  }
  {
    std::ofstream file(owner.string() + ".partial", std::ios::trunc);
    file << "config_hash = " << config_hash << '\n';
    file.flush();
    if (!file) throw std::runtime_error("observables: cannot write the output ownership record");
  }
  syncPath(owner.string() + ".partial");
  fs::rename(owner.string() + ".partial", owner);
  syncPath(out);
}

// Continuation (A04-06): durable accepted-epoch publication.
//  1. The whole staged epoch directory is renamed in ONE operation into an
//     immutable generation directory <stem>_epoch_step<N>_gen<G> (G strictly
//     larger than every existing generation of that step): readers never see
//     a partially moved family, and an existing generation is never mutated.
//  2. The manifest <stem>_manifest_step<N>.txt is written to .partial and
//     atomically RENAMED over any previous manifest of the step; it names the
//     generation, its members and the accepted-state provenance (step, scale
//     factor, normalized configuration hash). A family is complete iff the
//     manifest references it.
//  3. Generations of the step no longer referenced are removed.
// A failure after (1) leaves m_staged_moved set, so a retry resumes at (2)
// (idempotent). Startup recovery (recoverOrphans) removes stale staging and
// unreferenced generations left by a crash.
// Continuation v03 (A05-10): before the manifest switch every member is
// validated (exists, regular file) and fsynced, then the generation
// directory and the output directory; the manifest is fsynced before its
// rename and the directory after it, and only then are superseded
// generations removed. On POSIX this gives power-loss durability of the
// published family; elsewhere (no directory fsync) the guarantee is limited
// to process-crash recovery. Disk quota: max_product_mib bounds ONE staged
// epoch; while a re-accepted step is republished the previous generation of
// that step coexists until the manifest switch (transient peak <= 2 x the
// epoch bound for that step only).
void ObservablePipeline::publishStaged() {
  if (!m_staged_step.has_value()) return;
  collectively(m_mpi, "observables.publish", [&] {
    if (writesProducts()) publishStagedFiles();
  });
  m_staged_step.reset();
  m_staged_files.clear();
  m_staged_generation.clear();
  m_staged_moved = false;
}

void ObservablePipeline::publishStagedFiles() {
  namespace fs = std::filesystem;
  const std::uint64_t step = *m_staged_step;
  const fs::path out(m_config.output.output_directory);
  const std::string prefix = epochPrefix(m_config, step);
  if (!m_staged_moved) {
    std::uint64_t next = 1U;
    for (const auto& entry : fs::directory_iterator(out)) {
      const std::string name = entry.path().filename().string();
      if (name.rfind(prefix, 0) == 0) {
        const std::string digits = name.substr(prefix.size());
        if (!digits.empty() && std::all_of(digits.begin(), digits.end(), [](unsigned char c) { return std::isdigit(c); })) {
          next = std::max<std::uint64_t>(next, std::stoull(digits) + 1U);
        }
      }
    }
    m_staged_generation = prefix + std::to_string(next);
    fs::rename(stagingRoot() / ("step" + std::to_string(step)), out / m_staged_generation);
    m_staged_moved = true;
  }
  for (const std::string& name : m_staged_files) {
    const fs::path member = out / m_staged_generation / name;
    std::error_code ec;
    // A member is a file, or a folder product (the OSKAR export) holding files.
    std::size_t files = 0U;
    if (fs::is_directory(member, ec)) {
      for (const auto& entry : fs::recursive_directory_iterator(member)) {
        syncPath(entry.path());
        if (entry.is_regular_file()) ++files;
      }
    } else if (fs::is_regular_file(member, ec)) {
      files = 1U;
    }
    if (files == 0U) {
      throw std::runtime_error("observables: staged member '" + member.string() + "' is missing; not published");
    }
    syncPath(member);
  }
  syncPath(out / m_staged_generation);
  syncPath(out);
  std::ostringstream manifest;
  manifest.precision(17);
  manifest << "schema = chui_observables_manifest_v2\nstep = " << step << "\ngeneration = " << m_staged_generation
           << "\nscale_factor = " << m_staged_scale_factor << "\nconfig_hash = " << m_staged_config_hash
           << "\nqualification = NOT_QUALIFIED\n";
  for (const std::string& name : m_staged_files) manifest << "member = " << m_staged_generation << '/' << name << '\n';
  const fs::path manifest_path = out / (fileName(m_config, "manifest", step) + ".txt");
  {
    std::ofstream file(manifest_path.string() + ".partial", std::ios::trunc);
    file << manifest.str();
    file.flush();
    if (!file) throw std::runtime_error("cannot write observables manifest '" + manifest_path.string() + "'");
  }
  syncPath(manifest_path.string() + ".partial");
  fs::rename(manifest_path.string() + ".partial", manifest_path);  // atomic replace of a prior manifest
  syncPath(out);  // the switch is durable before superseded generations go
  std::error_code ignored;
  for (const auto& entry : fs::directory_iterator(out, ignored)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind(prefix, 0) == 0 && name != m_staged_generation) fs::remove_all(entry.path(), ignored);
  }
}

void ObservablePipeline::recoverOrphans() {
  namespace fs = std::filesystem;
  const fs::path out(m_config.output.output_directory);
  std::error_code ec;
  if (!fs::exists(out, ec)) return;
  // Staged epochs of a previous process were never published: the restart
  // resumes from a checkpoint and regenerates any epoch it accepts again.
  fs::remove_all(stagingRoot(), ec);
  // Generations not referenced by their step's manifest (crash between the
  // directory rename and the manifest rename) are removed.
  const std::string stem = m_config.extended.observables.output_stem + "_epoch_step";
  for (const auto& entry : fs::directory_iterator(out, ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind(stem, 0) != 0) continue;
    const auto gen = name.find("_gen");
    if (gen == std::string::npos) continue;
    const std::string step_text = name.substr(stem.size(), gen - stem.size());
    if (step_text.empty() || !std::all_of(step_text.begin(), step_text.end(), [](unsigned char c) { return std::isdigit(c); })) {
      continue;
    }
    const fs::path manifest = out / (fileName(m_config, "manifest", std::stoull(step_text)) + ".txt");
    if (!fs::exists(manifest, ec) || readManifestGeneration(manifest) != name) fs::remove_all(entry.path(), ec);
  }
}

ObservablePipelineReport ObservablePipeline::execute(const core::SimulationState& state, std::uint64_t step,
                                                     double a, core::MemoryGovernor* governor) {
  namespace fs = std::filesystem;
  // A newer epoch supersedes an unpublished one only through the analysis
  // runtime (publish or discard first); never silently.
  if (m_staged_step.has_value()) {
    throw std::logic_error("observables: a staged epoch must be published or discarded before the next one");
  }
  ObservablePipelineReport report;
  report.step = step;
  const core::ObservablesConfig& o = m_config.extended.observables;
  const core::InstrumentsConfig& in = m_config.extended.instruments;
  const bool cosmological = core::buildModePolicy(m_config.mode).cosmological_comoving_frame;
  const bool parallel_run = distributed();
  const bool root = writesProducts();
  const std::optional<std::uint32_t> owner =
      parallel_run ? std::optional<std::uint32_t>(static_cast<std::uint32_t>(m_mpi->worldRank())) : std::nullopt;
  // Domain = bounding box of the populated leaves (periodic box for cosmological runs).
  std::array<double, 3> lo{1e300, 1e300, 1e300};
  std::array<double, 3> hi{-1e300, -1e300, -1e300};
  double min_spacing_axis = std::numeric_limits<double>::infinity();
  const std::size_t axis = static_cast<std::size_t>(o.los_axis);
  std::uint64_t populated = 0;
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (state.patches.cell_count[p] == 0U || (owner && state.patches.owning_rank[p] != *owner)) continue;
    ++populated;
    const std::array<double, 3> origin{state.patches.origin_x_comoving[p], state.patches.origin_y_comoving[p],
                                       state.patches.origin_z_comoving[p]};
    const std::array<double, 3> extent{state.patches.extent_x_comoving[p], state.patches.extent_y_comoving[p],
                                       state.patches.extent_z_comoving[p]};
    const std::array<std::uint32_t, 3> dims{state.patches.cell_dim_x[p], state.patches.cell_dim_y[p],
                                            state.patches.cell_dim_z[p]};
    for (std::size_t ax = 0; ax < 3U; ++ax) {
      lo[ax] = std::min(lo[ax], origin[ax]);
      hi[ax] = std::max(hi[ax], origin[ax] + extent[ax]);
    }
    if (dims[axis] > 0U) min_spacing_axis = std::min(min_spacing_axis, extent[axis] / dims[axis]);
  }
  if (parallel_run) {
    for (std::size_t ax = 0; ax < 3U; ++ax) {
      lo[ax] = m_mpi->allreduceMinDouble(lo[ax]);
      hi[ax] = -m_mpi->allreduceMinDouble(-hi[ax]);
    }
    min_spacing_axis = m_mpi->allreduceMinDouble(min_spacing_axis);
    populated = m_mpi->allreduceSumUint64(populated);
  }
  if (!(hi[0] > lo[0]) || !std::isfinite(min_spacing_axis)) {
    throw std::runtime_error("observables: no populated leaf patch (no gas geometry)");
  }
  const std::array<double, 3> extent{hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
  // Segment bound per sightline: cells crossed along the axis at the finest
  // spacing plus patch-boundary splits, capped by the tracer limit.
  constexpr std::uint64_t k_trace_limit = std::uint64_t{1} << 22U;
  const double crossings = std::ceil(extent[axis] / min_spacing_axis);
  const std::uint64_t max_segments = std::min<std::uint64_t>(
      k_trace_limit,
      add(static_cast<std::uint64_t>(std::min(crossings, 9.0e18)), add(mul(populated, 2U, "segments"), 16U, "s"),
          "segments"));

  // A04-04: provider data (station layout: file bytes + parsed records) is
  // admitted before it is loaded; the geometry construction peak and the
  // accessor volume lane are planned as epoch-long resident owners.
  std::uint64_t provider_bytes = 0U;
  collectively(m_mpi, "observables.provider_size", [&] {
    if (in.enabled && o.hi_cube && root) {
      std::error_code size_error;
      const std::uintmax_t layout_size = std::filesystem::file_size(in.station_layout_path, size_error);
      if (size_error) throw std::runtime_error("cannot stat station layout '" + in.station_layout_path + "'");
      // bytes string + istringstream copy + at most one Station per 8 bytes of text
      provider_bytes = add(mul(layout_size, 2U, "layout text"),
                           mul(layout_size / 8U + 1U, sizeof(instruments::Station) + 32U, "stations"), "providers");
    }
  });
  const std::uint64_t geometry_bytes = lightcone::LeafGeometry::constructionBytes(state.patches, lo, extent, owner);
  std::uint64_t resident = add(add(provider_bytes, geometry_bytes, "observable residents"),
                                     mul(state.cells.size(), sizeof(double), "science accessor volumes"),
                                     "observable residents");
  std::uint64_t headroom = governor != nullptr ? governor->snapshot().headroom_bytes
                                               : std::numeric_limits<std::uint64_t>::max();
  core::MemoryReservation provider_reservation;
  std::vector<instruments::Station> stations;
  collectively(m_mpi, "observables.providers", [&] {
    if (governor != nullptr && provider_bytes > 0U) {
      provider_reservation = governor->reserve(core::MemoryClass::kDiagnostic, provider_bytes,
                                               "observables.provider_station_layout");
      provider_reservation.commit();
    }
    if (in.enabled && o.hi_cube && root) {
      stations = loadStationLayout(in.station_layout_path, in.station_layout_sha256);
    }
    // A05-10: actual capacity reconciliation of the provider allocation; the
    // provider lease stays alive (continuous ownership) and the epoch lease
    // below covers only the remainder of the plan peak.
    if (provider_reservation.valid() &&
        mul(stations.capacity(), sizeof(instruments::Station), "station capacity") > provider_bytes) {
      throw std::runtime_error("observables: station layout capacity exceeds its admitted provider bytes");
    }
  });
  // Every rank plans from the same inputs, so batches and refusals agree.
  std::uint64_t station_count = stations.size();
  if (parallel_run) {
    station_count = m_mpi->allreduceMaxUint64(station_count);
    headroom = m_mpi->allreduceMinUint64(headroom);
    resident = m_mpi->allreduceMaxUint64(resident);
  }
  const ObservableMemoryPlan plan = planObservableMemory(m_config, max_segments, station_count, headroom, resident,
                                                         parallel_run ? m_mpi->worldSize() : 1);
  // A04-05: on-disk quota with the ACTUAL station count and batching, before
  // any product is written (distinct from the RAM plan).
  const std::uint64_t disk_limit = mul(o.max_product_mib, 1048576U, "observables disk limit");
  const std::uint64_t disk_bound = estimateObservableDiskBytes(m_config, station_count, plan.visibility_channel_batch);
  if (disk_bound > disk_limit) {
    throw std::runtime_error("observables: epoch products may occupy up to " + std::to_string(disk_bound) +
                             " bytes on disk, above observables.max_product_mib = " +
                             std::to_string(o.max_product_mib) + " MiB; refused before writing (raise the explicit "
                             "limit; resolution and channels are never reduced)");
  }
  // The plan peak already contains the resident owners (geometry, providers,
  // accessor volume lane, forest estimator).
  const std::uint64_t epoch_bytes = plan.peak_bytes;
  core::MemoryReservation reservation;
  collectively(m_mpi, "observables.admission", [&] {
    if (governor != nullptr) {
      if (epoch_bytes > headroom) {
        throw std::runtime_error("observables: epoch needs " + std::to_string(epoch_bytes) +
                                 " bytes but the governed headroom is " + std::to_string(headroom) +
                                 " bytes; refused before allocation");
      }
      const std::uint64_t held = provider_reservation.valid() ? provider_bytes : 0U;
      if (epoch_bytes > held) {
        reservation = governor->reserve(core::MemoryClass::kDiagnostic, epoch_bytes - held,
                                        "observables.pipeline_epoch");
        reservation.commit();
      }
    }
  });
  report.admitted_peak_bytes = epoch_bytes;
  report.rows_per_batch = plan.rows_per_batch;
  report.visibility_channel_batch = plan.visibility_channel_batch;

  // A rank without leaves builds no geometry but joins every collective.
  std::optional<lightcone::LeafGeometry> geometry;
  std::optional<GasScienceAccessor> gas_accessor;
  collectively(m_mpi, "observables.geometry", [&] {
    if (geometry_bytes > 0U) {
      geometry.emplace(lightcone::LeafGeometry::fromPatches(
          state.patches, lo, extent, cosmological ? lightcone::RayBoundary::kPeriodic : lightcone::RayBoundary::kOpen,
          owner, &state.cells));
    }
    gas_accessor.emplace(state, m_units, a);
  });
  const GasScienceAccessor& gas = *gas_accessor;
  const double length_m = m_units.length_si_per_code;
  const std::size_t t1 = (axis + 1U) % 3U;
  const std::size_t t2 = (axis + 2U) % 3U;
  const std::size_t n = o.sightlines_per_side;
  std::array<double, 3> dir{0.0, 0.0, 0.0};
  dir[axis] = 1.0;
  const double hubble = cosmological ? m_background.hubbleSi(a) : 0.0;
  const double redshift = 1.0 / a - 1.0;
  const double los_length_code = extent[axis];
  const double t_cmb = cosmological && m_config.cosmology.radiation_species.enabled ? m_background.cmbTemperatureK(a) : 0.0;
  const ChannelQuadrature quadrature{};

  const fs::path epoch_dir = stagingRoot() / ("step" + std::to_string(step));
  m_staged_step = step;
  m_staged_files.clear();
  m_staged_generation.clear();
  m_staged_moved = false;
  m_staged_scale_factor = a;
  m_staged_config_hash = state.metadata.normalized_config_hash_hex;
  try {
    collectively(m_mpi, "observables.staging", [&] {
      if (!root) return;
      fs::remove_all(epoch_dir);  // a stale staged epoch of a rejected attempt
      fs::create_directories(epoch_dir);
      if (!m_recovered) {
        claimOutputOwnership(m_staged_config_hash);
        recoverOrphans();
        // recoverOrphans() removes the whole staging root.
        fs::create_directories(epoch_dir);
      }
    });
  } catch (...) {
    discardStaged();
    throw;
  }
  m_recovered = true;
  report.staging_directory = epoch_dir.string();
  const std::string provenance = gas.provenance() + ";a=" + std::to_string(a) + ";los_axis=" +
                                 core::losAxisConfigToString(o.los_axis) + ";sightlines_per_side=" + std::to_string(n) +
                                 ";geometry=leaf_patches;finite_volume=periodic_box_no_replication" +
                                 ";spectral=channel_integrated_composite_gauss_legendre";
  try {
    const auto stagedPath = [&](const std::string& product, const std::string& extension) {
      const std::string name = fileName(m_config, product, step) + extension;
      m_staged_files.push_back(name);
      report.written_files.push_back((epoch_dir / name).string());
      return (epoch_dir / name).string();
    };
    const auto transverse_axes = [&](FitsImage& image) {
      for (const std::size_t t : {t1, t2}) {
        FitsAxis ax;
        ax.length = n;
        ax.ctype = "COMOV_" + std::string(1, static_cast<char>('X' + t));
        ax.cunit = "code_length";
        ax.crpix = 1.0;
        ax.crval = lo[t] + 0.5 * extent[t] / static_cast<double>(n);
        ax.cdelt = extent[t] / static_cast<double>(n);
        image.axes.push_back(ax);
      }
      // A01-14: the transverse axes are LINEAR simulation-frame coordinates,
      // not a celestial WCS; the unit conversion is recorded explicitly.
      image.real_keys.emplace_back("LUNITM", length_m);
      image.string_keys.emplace_back("WCSCLASS", "LINEAR_SIMULATION_FRAME");
    };
    const auto decorate = [&](const std::string& product, FitsImage& image) {
      image.history.push_back("CHUI-EXT-PHYS-REF-v1 " + product + " (corrective pass 04 source, NOT_QUALIFIED)");
      image.history.push_back(provenance);
      image.real_keys.emplace_back("SCALEFAC", a);
      image.real_keys.emplace_back("ZSNAP", redshift);
    };
    VelocityAxis forest_axis;
    std::unique_ptr<FitsStreamWriter> forest_writer;
    if (o.lyman_alpha_forest) {
      forest_axis.u_min = 0.0;
      forest_axis.u_max = a * hubble * los_length_code * length_m;
      forest_axis.pixels = o.forest_pixels;
      forest_axis.periodic = true;
      FitsImage image;
      FitsAxis vel;
      vel.length = o.forest_pixels;
      vel.ctype = "VELO";
      vel.cunit = "m/s";
      vel.crval = forest_axis.center(0);
      vel.cdelt = forest_axis.width();
      image.axes.push_back(vel);
      FitsAxis los;
      los.length = n * n;
      los.ctype = "SIGHTLIN";
      image.axes.push_back(los);
      image.bunit = "transmitted_flux";
      image.history.push_back(std::string("profile=") + core::forestProfileConfigToString(o.forest_profile) +
                              ";flux=channel_average_of_exp(-tau)");
      decorate("lya_flux", image);
      collectively(m_mpi, "observables.open_forest", [&] {
        if (root) forest_writer = std::make_unique<FitsStreamWriter>(stagedPath("lya_flux", ".fits"), image);
      });
    }
    VelocityAxis hi_axis;
    std::unique_ptr<FitsStreamWriter> hi_writer;
    if (o.hi_cube) {
      hi_axis.u_min = -o.hi_velocity_half_width_km_s * 1.0e3;
      hi_axis.u_max = o.hi_velocity_half_width_km_s * 1.0e3;
      hi_axis.pixels = o.hi_channels;
      hi_axis.periodic = false;
      FitsImage image;
      FitsAxis vel;
      vel.length = o.hi_channels;
      vel.ctype = "VRAD";
      vel.cunit = "m/s";
      vel.crval = hi_axis.center(0);
      vel.cdelt = hi_axis.width();
      image.axes.push_back(vel);
      transverse_axes(image);
      image.bunit = "K";
      // A01-14 spectral metadata: radio velocity relative to the box centre
      // (Hubble flow + peculiar), rest frequency of the 21 cm line.
      image.real_keys.emplace_back("RESTFRQ", s21cm().rest_frequency_hz);
      image.string_keys.emplace_back("SPECSYS", "SOURCE");
      image.string_keys.emplace_back("VELDEF", "RADIO");
      image.history.push_back(std::string("spin=") + core::hiSpinModelConfigToString(o.hi_spin_model) +
                              ";transfer=" + core::hiTransferConfigToString(o.hi_transfer) +
                              ";channel=average_of_emergent_T_b");
      decorate("hi_cube", image);
      collectively(m_mpi, "observables.open_hi_cube", [&] {
        if (root) hi_writer = std::make_unique<FitsStreamWriter>(stagedPath("hi_cube", ".fits"), image);
      });
    }
    std::array<std::unique_ptr<FitsStreamWriter>, 4> map_writers;  // y, tau, ksz, dm
    const auto open_map = [&](std::size_t slot, const std::string& product, const std::string& unit,
                              const std::string& note) {
      FitsImage image;
      transverse_axes(image);
      image.bunit = unit;
      if (!note.empty()) image.history.push_back(note);
      decorate(product, image);
      collectively(m_mpi, "observables.open_map", [&] {
        if (root) map_writers[slot] = std::make_unique<FitsStreamWriter>(stagedPath(product, ".fits"), image);
      });
    };
    if (o.sz_maps) {
      open_map(0, "compton_y", "dimensionless", "");
      open_map(1, "tau_e", "dimensionless", "");
      open_map(2, "ksz_dt_over_t", "dimensionless",
               "kSZ: optically thin SNAPSHOT projection with exp(-tau(<s)) screening along the sightline; "
               "not a lightcone kSZ map (C03 partial)");
    }
    if (o.dispersion_map) {
      open_map(3, "dispersion_measure", "m-2", "RM not produced: no magnetic-field sample attached");
    }
    const LineProfileModel forest_model =
        o.forest_profile == core::ForestProfileConfig::kVoigt ? LineProfileModel::kVoigt : LineProfileModel::kDopplerOnly;
    ForestEnsembleEstimator forest_estimator(o.lyman_alpha_forest ? forest_axis : VelocityAxis{0.0, 1.0, 1, false},
                                             std::max<std::size_t>(o.forest_pdf_bins, 1U));
    const HiTransferModel hi_model = o.hi_transfer == core::HiTransferConfig::kFullOpticalDepth
                                         ? HiTransferModel::kFullOpticalDepth
                                         : HiTransferModel::kOpticallyThin;
    // Row-batch buffers (admitted in plan.row_batch_bytes).
    std::vector<double> forest_rows;
    std::vector<double> hi_rows;
    std::array<std::vector<double>, 4> map_rows;
    // Samples one locally owned segment (selected products only).
    const auto sample = [&](const lightcone::RaySegment& seg, std::uint64_t sightline) {
      const std::size_t row = seg.cell_row;
      RaySample r;
      r.sightline = sightline;
      r.patch_id = seg.patch_id;
      r.s_begin = seg.s_begin;
      r.s_end = seg.s_end;
      const auto v = gas.peculiarVelocity(row);
      r.v_los_m_s = v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2];
      if (o.lyman_alpha_forest || o.hi_cube) {
        r.n_hi_m3 = gas.neutralHydrogenDensity(row).require("n_HI");
        r.temperature_k = gas.temperature(row).require("T");
        if (o.hi_cube && o.hi_spin_model != core::HiSpinModelConfig::kSaturatedKinetic) {
          r.n_e_m3 = gas.electronDensity(row).require("n_e");
          r.n_hii_m3 = gas.protonDensity(row).require("n_HII");
        }
      }
      if (o.sz_maps) {
        r.n_e_m3 = gas.electronDensity(row).require("n_e");
        r.temperature_k = gas.temperature(row).require("T");
      }
      if (o.dispersion_map) r.n_e_m3 = gas.electronDensity(row).require("n_e");
      return r;
    };
    // Line, SZ and dispersion transfer of one sightline from its ordered samples.
    const auto transfer = [&](std::span<const RaySample> ordered, std::size_t local) {
      report.segments += ordered.size();
      // A04-04: exact capacities (the plan counts max_segments per list).
      std::vector<LineSegment> forest_segments;
      std::vector<LineSegment> hi_segments;
      std::vector<SzSegment> sz_segments;
      std::vector<DispersionSegment> dm_segments;
      if (o.lyman_alpha_forest) forest_segments.reserve(ordered.size());
      if (o.hi_cube) hi_segments.reserve(ordered.size());
      if (o.sz_maps) sz_segments.reserve(ordered.size());
      if (o.dispersion_map) dm_segments.reserve(ordered.size());
      for (const RaySample& r : ordered) {
        const double path = a * (r.s_end - r.s_begin) * length_m;
        const double v_los = r.v_los_m_s;
        if (o.lyman_alpha_forest || o.hi_cube) {
          LineSegment line;
          line.path_proper_m = path;
          line.absorber_density_m3 = r.n_hi_m3;
          line.temperature_k = r.temperature_k;
          if (o.lyman_alpha_forest) {
            LineSegment f = line;
            f.velocity_begin_m_s = a * hubble * r.s_begin * length_m + v_los;
            f.velocity_end_m_s = a * hubble * r.s_end * length_m + v_los;
            forest_segments.push_back(f);
          }
          if (o.hi_cube) {
            LineSegment h = line;
            const double centre = 0.5 * los_length_code;
            h.velocity_begin_m_s = a * hubble * (r.s_begin - centre) * length_m + v_los;
            h.velocity_end_m_s = a * hubble * (r.s_end - centre) * length_m + v_los;
            if (o.hi_spin_model == core::HiSpinModelConfig::kSaturatedKinetic) {
              h.spin_temperature_k = line.temperature_k;
            } else {
              SpinTemperatureInputs sin;
              sin.kinetic_temperature_k = line.temperature_k;
              sin.radiation_temperature_k = t_cmb;
              sin.collisional_coupling = m_collision_table->coupling(
                  line.temperature_k, t_cmb, line.absorber_density_m3, r.n_e_m3, r.n_hii_m3);
              sin.lyman_alpha_coupling = 0.0;  // no admitted Ly-a coupling provider (L03 spin coupling FAIL_CLOSED)
              h.spin_temperature_k = spinTemperature(sin);
            }
            hi_segments.push_back(h);
          }
        }
        if (o.sz_maps) {
          SzSegment sz;
          sz.path_proper_m = path;
          sz.electron_density_m3 = r.n_e_m3;
          sz.electron_temperature_k = r.temperature_k;
          sz.radial_velocity_m_s = v_los;  // observer at -infinity along -dir: +dir recedes
          sz_segments.push_back(sz);
        }
        if (o.dispersion_map) {
          DispersionSegment d;
          d.path_proper_m = path;
          d.electron_density_m3 = r.n_e_m3;
          d.redshift = cosmological ? redshift : 0.0;
          dm_segments.push_back(d);
        }
      }
      if (o.lyman_alpha_forest) {
        const std::vector<double> flux = lymanAlphaChannelFlux(forest_segments, forest_axis, forest_model, quadrature);
        forest_estimator.accumulateMean(flux);
        std::copy(flux.begin(), flux.end(), forest_rows.begin() + static_cast<std::ptrdiff_t>(local * o.forest_pixels));
      }
      if (o.hi_cube) {
        const double background = cosmological ? t_cmb : 0.0;
        const auto tb = hiChannelBrightnessTemperature(hi_segments, hi_axis, hi_model, background, quadrature);
        for (std::size_t c = 0; c < tb.size(); ++c) {
          hi_rows[local * o.hi_channels + c] = cosmological ? (tb[c] - background) / (1.0 + redshift) : tb[c];
        }
      }
      if (o.sz_maps) {
        const SzIntegrals sz = integrateSz(sz_segments);
        map_rows[0][local] = sz.compton_y;
        map_rows[1][local] = sz.optical_depth;
        map_rows[2][local] = sz.ksz_delta_t_over_t;
      }
      if (o.dispersion_map) map_rows[3][local] = integrateDispersion(dm_segments).dm_m2;
    };
    // Root: orders the segments sampled on one ray and checks that they tile it.
    const auto order = [&](std::span<const RaySample> unordered) {
      std::vector<lightcone::RaySegment> segments(unordered.size());
      for (std::size_t s_index = 0; s_index < unordered.size(); ++s_index) {
        segments[s_index].patch_id = unordered[s_index].patch_id;
        segments[s_index].cell_row = static_cast<std::uint32_t>(s_index);  // sample index, kept through the sort
        segments[s_index].s_begin = unordered[s_index].s_begin;
        segments[s_index].s_end = unordered[s_index].s_end;
      }
      lightcone::orderRaySegments(segments);
      const auto& merged = segments;
      lightcone::requireContiguousSegments(merged, los_length_code);
      if (merged.size() > plan.max_segments_per_sightline) {
        throw std::runtime_error("observables: a sightline exceeds its admitted segment capacity");
      }
      std::vector<RaySample> ordered;
      ordered.reserve(merged.size());
      for (const auto& seg : merged) ordered.push_back(unordered[seg.cell_row]);
      return ordered;
    };
    for (std::size_t j0 = 0; j0 < n; j0 += plan.rows_per_batch) {
      const std::size_t j1 = std::min<std::size_t>(n, j0 + plan.rows_per_batch);
      const std::size_t batch = (j1 - j0) * n;
      collectively(m_mpi, "observables.row_buffers", [&] {
        if (!root) return;
        if (o.lyman_alpha_forest) forest_rows.assign(batch * o.forest_pixels, 0.0);
        if (o.hi_cube) hi_rows.assign(batch * o.hi_channels, 0.0);
        for (std::size_t m = 0; m < 4U; ++m) {
          if (map_writers[m] != nullptr) map_rows[m].assign(batch, 0.0);
        }
      });
      for (std::size_t q0 = 0; q0 < batch; q0 += plan.ray_batch) {
        const std::size_t q1 = std::min<std::size_t>(batch, q0 + plan.ray_batch);
        std::vector<RaySample> samples;
        collectively(m_mpi, "observables.trace", [&] {
          if (!geometry) return;
          if (parallel_run) samples.reserve((q1 - q0) * plan.max_segments_per_sightline);
          for (std::size_t q = q0; q < q1; ++q) {
            std::array<double, 3> start = lo;
            start[t1] = lo[t1] + (static_cast<double>(q % n) + 0.5) / static_cast<double>(n) * extent[t1];
            start[t2] = lo[t2] + (static_cast<double>(j0 + q / n) + 0.5) / static_cast<double>(n) * extent[t2];
            // One tracer for every rank count, so a sightline lying in a face
            // falls on the same side of it on one rank and on several.
            const auto segments =
                geometry->traceOwnedRay(start, dir, los_length_code, plan.max_segments_per_sightline);
            if (!parallel_run) samples.reserve(segments.size());
            for (const auto& seg : segments) samples.push_back(sample(seg, q));
          }
        });
        report.sightlines += q1 - q0;
        if (parallel_run) {
          const std::vector<std::uint8_t> gathered = m_mpi->gatherBytesToRoot(
              {reinterpret_cast<const std::uint8_t*>(samples.data()), samples.size() * sizeof(RaySample)});
          collectively(m_mpi, "observables.gather", [&] {
            if (!root) return;
            std::vector<RaySample>().swap(samples);
            samples.resize(gathered.size() / sizeof(RaySample));
            if (!gathered.empty()) std::memcpy(samples.data(), gathered.data(), samples.size() * sizeof(RaySample));
            std::stable_sort(samples.begin(), samples.end(),
                             [](const RaySample& x, const RaySample& y) { return x.sightline < y.sightline; });
          });
        }
        collectively(m_mpi, "observables.transfer", [&] {
          if (!root) return;
          std::size_t begin = 0;
          for (std::size_t q = q0; q < q1; ++q) {
            std::size_t end = begin;
            while (end < samples.size() && samples[end].sightline == q) ++end;
            const std::span<const RaySample> own(samples.data() + begin, end - begin);
            transfer(order(own), q);  // also refuses a hole in the tiling
            begin = end;
          }
        });
      }
      collectively(m_mpi, "observables.append", [&] {
        if (forest_writer) forest_writer->append(forest_rows);
        if (hi_writer) hi_writer->append(hi_rows);
        for (std::size_t m = 0; m < 4U; ++m) {
          if (map_writers[m] != nullptr) map_writers[m]->append(map_rows[m]);
        }
      });
    }
    collectively(m_mpi, "observables.products", [&] {
      if (!root) return;
      // Release the row buffers before the instrument phase (admitted as
      // alternative phases, not simultaneously).
      std::vector<double>().swap(forest_rows);
      std::vector<double>().swap(hi_rows);
      for (auto& rows : map_rows) std::vector<double>().swap(rows);
      const std::uint64_t forest_header = forest_writer ? forest_writer->headerBytes() : 0U;
      const std::uint64_t hi_header = hi_writer ? hi_writer->headerBytes() : 0U;
      if (forest_writer) forest_writer->finish();
      if (hi_writer) hi_writer->finish();
      for (auto& writer : map_writers) {
        if (writer != nullptr) writer->finish();
      }
      // A01-05 pass 2: common-mean flux contrast from the staged flux product.
      ForestEnsembleEstimator::Result forest;
      if (o.lyman_alpha_forest) {
        forest_estimator.finalizeMean();
        const std::string flux_path = (epoch_dir / (fileName(m_config, "lya_flux", step) + ".fits")).string();
        std::vector<double> flux(o.forest_pixels);
        for (std::size_t s_index = 0; s_index < n * n; ++s_index) {
          readFitsDoubles(flux_path, forest_header, static_cast<std::uint64_t>(s_index) * o.forest_pixels, flux);
          forest_estimator.accumulatePower(flux);
        }
        forest = forest_estimator.result();
      }
      // O01/O02: observe the staged HI cube with the virtual interferometer.
      if (in.enabled && o.hi_cube) {
        const double deg = k::k_pi / 180.0;
        const double distance_m = cosmological ? m_background.transverseComovingDistanceSi(a)
                                               : in.source_distance_mpc * k::k_megaparsec_si / a;
        if (!(distance_m > 0.0)) throw std::runtime_error("instruments: zero distance to the cube (a = 1 snapshot?)");
        const double pixel_rad_x = extent[t1] / static_cast<double>(n) * length_m / distance_m;
        const double pixel_rad_y = extent[t2] / static_cast<double>(n) * length_m / distance_m;
        const double nu_rest = s21cm().rest_frequency_hz;
        const std::size_t channels = o.hi_channels;
        std::vector<double> edges(channels + 1U);
        for (std::size_t c = 0; c <= channels; ++c) {
          const double u_edge = hi_axis.u_min + hi_axis.width() * static_cast<double>(channels - c);
          edges[c] = nu_rest / (1.0 + (cosmological ? redshift : 0.0)) * (1.0 - u_edge / k::k_speed_of_light_si);
        }
        instruments::ObservationSettings obs;
        obs.phase_centre_ra_rad = in.phase_centre_ra_deg * deg;
        obs.longitude_rad = in.longitude_deg * deg;
        obs.latitude_rad = in.latitude_deg * deg;
        obs.phase_centre_dec_rad = in.phase_centre_dec_deg * deg;
        obs.hour_angle_start_rad = in.hour_angle_start_deg * deg;
        obs.integration_s = in.integration_s;
        obs.time_steps = in.time_steps;
        obs.time_subsamples = in.time_subsamples;
        obs.frequencies = spectral::FrequencyAxis(edges, in.channel_subsamples);
        obs.sefd_jy = in.sefd_jy;
        obs.noise_seed = in.noise_seed;
        obs.beam.model = static_cast<instruments::BeamModel>(in.beam);
        obs.beam.fwhm_rad = in.beam_fwhm_deg * deg;
        obs.beam.reference_hz = in.beam_reference_mhz * 1.0e6;
        obs.beam.dish_diameter_m = in.dish_diameter_m;
        // Sky provider over the staged cube: pixel p = j n + i, frequency
        // channel c <-> velocity channel C-1-c (ascending frequency). One
        // contiguous read per pixel per channel batch.
        const std::string cube_path = (epoch_dir / (fileName(m_config, "hi_cube", step) + ".fits")).string();
        const auto edges_copy = obs.frequencies;
        instruments::SkyBatchProvider sky;
        sky.component_count = n * n;
        sky.fill = [&, cube_path](std::size_t k0, std::size_t k1, std::size_t c0, std::size_t c1,
                                  std::vector<instruments::SkyComponent>& out) {
          std::vector<double> spectrum(c1 - c0);
          for (std::size_t pixel = k0; pixel < k1; ++pixel) {
            const std::size_t j = pixel / n;
            const std::size_t i = pixel % n;
            readFitsDoubles(cube_path, hi_header,
                            static_cast<std::uint64_t>(pixel) * channels + (channels - c1), spectrum);
            instruments::SkyComponent comp;
            comp.l = (static_cast<double>(i) + 0.5 - 0.5 * static_cast<double>(n)) * pixel_rad_x;
            comp.m = (static_cast<double>(j) + 0.5 - 0.5 * static_cast<double>(n)) * pixel_rad_y;
            comp.stokes_per_channel.resize(c1 - c0);
            bool any = false;
            for (std::size_t c = c0; c < c1; ++c) {
              const double t_b = spectrum[c1 - 1U - c];  // velocity channel C-1-c within the read window
              const double nu = edges_copy.centerHz(c);
              // Rayleigh-Jeans: S = 2 k T_b nu^2 Omega / c^2, in Jy.
              const double s_jy = 2.0 * k::k_boltzmann_si * t_b * nu * nu * pixel_rad_x * pixel_rad_y /
                                  (k::k_speed_of_light_si * k::k_speed_of_light_si) * 1.0e26;
              comp.stokes_per_channel[c - c0] = {s_jy, 0.0, 0.0, 0.0};
              any = any || s_jy != 0.0;
            }
            if (any) out.push_back(std::move(comp));
          }
        };
        instruments::RimeBatchPolicy policy;
        policy.channel_batch = plan.visibility_channel_batch;
        policy.component_batch = plan.sky_component_batch;
        if (in.backend == core::InstrumentBackendConfig::kOskarExport) {
          const std::string name = fileName(m_config, "oskar_inputs", step);
          m_staged_files.push_back(name);
          report.written_files.push_back((epoch_dir / name).string());
          instruments::OskarObservationMetadata meta;
          meta.phase_centre_ra_rad = in.phase_centre_ra_deg * deg;
          meta.phase_centre_dec_rad = obs.phase_centre_dec_rad;
          meta.longitude_rad = in.longitude_deg * deg;
          meta.latitude_rad = obs.latitude_rad;
          meta.hour_angle_start_rad = obs.hour_angle_start_rad;
          meta.integration_s = obs.integration_s;
          meta.time_steps = obs.time_steps;
          meta.frequencies = obs.frequencies;
          meta.beam_description = "model=" + std::to_string(static_cast<int>(obs.beam.model)) +
                                  ";fwhm_rad=" + std::to_string(obs.beam.fwhm_rad) +
                                  ";reference_hz=" + std::to_string(obs.beam.reference_hz) +
                                  ";dish_m=" + std::to_string(obs.beam.dish_diameter_m);
          meta.provenance = provenance + ";sky=hi_cube_rayleigh_jeans";
          instruments::exportOskarSpectralInputs((epoch_dir / name).string(), stations, sky, meta, policy);
        } else {
          const std::string vis_path = stagedPath("visibilities", ".chuivis");
          instruments::NativeVisibilityWriter writer(vis_path, stations, obs, provenance + ";sky=hi_cube_rayleigh_jeans");
          const instruments::RimeReport rime = instruments::simulateVisibilitiesDirectStreamed(
              stations, sky, obs, policy, [&writer](const instruments::VisibilityBatch& batch) { writer.consume(batch); });
          writer.finish();
          static_cast<void>(rime);
        }
      }
      // Text summary (statistics and provenance).
      std::ostringstream summary;
      summary.precision(17);
      summary << "schema = chui_observables_summary_v2\nstep = " << step << "\nscale_factor = " << a
              << "\nprovenance = " << provenance << "\nqualification = NOT_QUALIFIED\n"
              << "admitted_peak_bytes = " << plan.peak_bytes << "\nrows_per_batch = " << plan.rows_per_batch
              << "\nvisibility_channel_batch = " << plan.visibility_channel_batch << '\n';
      if (o.lyman_alpha_forest) {
        summary << "lya_estimator = common_ensemble_mean\nlya_sightlines = " << forest.sightlines
                << "\nlya_valid_pixels = " << forest.valid_pixels << "\nlya_mean_flux = " << forest.mean_flux
                << "\nlya_flux_pdf =";
        for (const double v : forest.flux_pdf) summary << ' ' << v;
        summary << "\nlya_power_k_s_per_m =";
        for (const double v : forest.power_k_s_per_m) summary << ' ' << v;
        summary << "\nlya_power_defined = " << (forest.power_defined ? "true" : "false") << "\nlya_power_m_per_s =";
        for (const double v : forest.power_m_per_s) summary << ' ' << v;
        summary << "\nlya_per_skewer_mean_power_m_per_s =";
        for (const double v : forest.per_skewer_power_m_per_s) summary << ' ' << v;
        summary << "\nlya_per_skewer_sightlines = " << forest.per_skewer_power_sightlines
                << "\nlya_per_skewer_zero_mean_skipped = " << forest.per_skewer_zero_mean_skipped << '\n';
      }
      const std::string summary_path = stagedPath("summary", ".txt");
      {
        std::ofstream out(summary_path + ".partial", std::ios::trunc);
        out << summary.str();
        if (!out) throw std::runtime_error("cannot write observables summary '" + summary_path + "'");
      }
      fs::rename(summary_path + ".partial", summary_path);
      // A04-05: verify the ACTUAL staged bytes against the explicit quota.
      std::uint64_t staged = 0U;
      for (const auto& entry : fs::recursive_directory_iterator(epoch_dir)) {
        if (entry.is_regular_file()) staged = add(staged, entry.file_size(), "staged bytes");
      }
      if (staged > disk_limit) {
        throw std::runtime_error("observables: staged epoch occupies " + std::to_string(staged) +
                                 " bytes, above observables.max_product_mib (bound defect; epoch discarded)");
      }
    });
  } catch (...) {
    discardStaged();
    throw;
  }
  return report;
}

}  // namespace cosmosim::observables
