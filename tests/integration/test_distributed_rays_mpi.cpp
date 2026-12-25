// D1 (EXP-S03-a, EXP-A06-09): the observable pipeline on 1, 2 and 4 ranks.
// Unit box of leaf patches: eight level-0 4^3 octants with octant 0 refined
// into eight level-1 4^3 patches, so sightlines cross coarse/fine and rank
// faces. Leaves are dealt round-robin to ranks; a second case leaves the last
// rank without any leaf. The root also runs the single-rank pipeline on the
// whole tiling, and every published FITS product must agree value by value.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "core/internal/sha256.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/observables/observable_pipeline.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace core = cosmosim::core;
namespace obs = cosmosim::observables;
namespace par = cosmosim::parallel;
namespace ph = cosmosim::physics;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "rank " << rank << " FAILED: " << what << '\n';
  }
}

struct Leaf {
  std::uint64_t id;
  int level;
  std::array<double, 3> origin;
  double extent;
};

std::vector<Leaf> tiling() {
  std::vector<Leaf> leaves;
  std::uint64_t id = 1;
  for (int o = 1; o < 8; ++o) {
    leaves.push_back({id++, 0, {0.5 * (o & 1), 0.5 * ((o >> 1) & 1), 0.5 * ((o >> 2) & 1)}, 0.5});
  }
  for (int o = 0; o < 8; ++o) {
    leaves.push_back({id++, 1, {0.25 * (o & 1), 0.25 * ((o >> 1) & 1), 0.25 * ((o >> 2) & 1)}, 0.25});
  }
  return leaves;
}

// State holding `leaves`; gas values depend only on the cell centre. Dense rows
// of a patch may be stored in any order: `z_fastest` is the D1 layout.
core::SimulationState build(const std::vector<Leaf>& leaves, int owner, bool z_fastest = false) {
  core::SimulationState state;
  const std::size_t cells = 64U * leaves.size();
  state.resizeCells(cells);
  state.patches.resize(leaves.size());
  core::GasCompositionLayoutDescriptor layout;
  layout.layout_version = 1;
  layout.layout_signature = 1;
  layout.layout_name = "test_hybrid_species";
  layout.lane_count = static_cast<std::uint32_t>(ph::k_hybrid_species_count) + 1U;
  layout.species_lane_count = static_cast<std::uint32_t>(ph::k_hybrid_species_count);
  layout.element_lane_begin = layout.species_lane_count;
  layout.element_lane_count = 1;
  state.gas_composition.configure(layout, cells);
  for (std::size_t p = 0; p < leaves.size(); ++p) {
    const Leaf& leaf = leaves[p];
    state.patches.patch_id[p] = leaf.id;
    state.patches.level[p] = leaf.level;
    state.patches.owning_rank[p] = static_cast<std::uint32_t>(owner);
    state.patches.first_cell[p] = static_cast<std::uint32_t>(64U * p);
    state.patches.cell_count[p] = 64U;
    state.patches.origin_x_comoving[p] = leaf.origin[0];
    state.patches.origin_y_comoving[p] = leaf.origin[1];
    state.patches.origin_z_comoving[p] = leaf.origin[2];
    state.patches.extent_x_comoving[p] = state.patches.extent_y_comoving[p] = state.patches.extent_z_comoving[p] =
        leaf.extent;
    state.patches.cell_dim_x[p] = state.patches.cell_dim_y[p] = state.patches.cell_dim_z[p] = 4;
    for (std::size_t c = 0; c < 64U; ++c) {
      const std::size_t row = 64U * p + (z_fastest ? c / 16U + 4U * ((c / 4U) % 4U) + 16U * (c % 4U) : c);
      const double x = leaf.origin[0] + (static_cast<double>(c % 4U) + 0.5) * leaf.extent / 4.0;
      const double y = leaf.origin[1] + (static_cast<double>((c / 4U) % 4U) + 0.5) * leaf.extent / 4.0;
      const double z = leaf.origin[2] + (static_cast<double>(c / 16U) + 0.5) * leaf.extent / 4.0;
      state.cells.center_x_comoving[row] = x;
      state.cells.center_y_comoving[row] = y;
      state.cells.center_z_comoving[row] = z;
      const double wave = 1.0 + 0.5 * std::sin(6.0 * x) * std::cos(5.0 * y) + 0.3 * z;
      state.gas_cells.temperature_code[row] = 1.0e4 * wave;
      state.gas_cells.velocity_x_peculiar[row] = 40.0 * std::sin(7.0 * z);
      state.gas_cells.velocity_y_peculiar[row] = 30.0 * std::cos(3.0 * x);
      state.gas_cells.velocity_z_peculiar[row] = 20.0 * std::sin(4.0 * x + y);
      const double volume = std::pow(leaf.extent / 4.0, 3);
      for (std::uint32_t lane = 0; lane < layout.lane_count; ++lane) {
        state.gas_composition.setValue(lane, row, 1.0e-6 * volume * wave * (1.0 + lane));
      }
    }
  }
  return state;
}

core::SimulationConfig makeConfig(const fs::path& out, int axis) {
  auto config = core::makeUnvalidatedSimulationConfigForTests();
  config.output.output_directory = out.string();
  auto& o = config.extended.observables;
  o.enabled = true;
  o.interval_steps = 1;
  o.sightlines_per_side = 9;  // crosses the 64-sightline gather batch
  o.los_axis = static_cast<core::LosAxisConfig>(axis);
  o.lyman_alpha_forest = true;
  o.forest_pixels = 64;
  o.hi_cube = true;
  o.hi_channels = 16;
  o.hi_velocity_half_width_km_s = 200.0;
  o.sz_maps = true;
  o.dispersion_map = true;
  return config;
}

std::vector<double> fitsValues(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::size_t data = 0;
  for (std::size_t card = 0; card + 80U <= bytes.size(); card += 80U) {
    if (bytes.compare(card, 8, "END     ") == 0) {
      data = (card / 2880U + 1U) * 2880U;
      break;
    }
  }
  std::vector<double> values;
  for (std::size_t at = data; data != 0U && at + 8U <= bytes.size(); at += 8U) {
    std::uint64_t big = 0;
    for (int b = 0; b < 8; ++b) big = (big << 8) | static_cast<unsigned char>(bytes[at + static_cast<std::size_t>(b)]);
    double v = 0.0;
    std::memcpy(&v, &big, 8U);
    values.push_back(v);
  }
  return values;
}

// The published generation directory of step 1.
fs::path generation(const fs::path& out, const obs::ObservablePipelineReport&) {
  for (const auto& entry : fs::directory_iterator(out)) {
    if (entry.is_directory() && entry.path().filename().string().find("_epoch_step1_gen") != std::string::npos) {
      return entry.path();
    }
  }
  return {};
}

void compare(const fs::path& reference, const fs::path& distributed, int rank) {
  require(!reference.empty() && !distributed.empty(), "both runs published a generation", rank);
  if (reference.empty() || distributed.empty()) return;
  std::size_t products = 0;
  for (const auto& entry : fs::directory_iterator(reference)) {
    if (entry.path().extension() != ".fits") continue;
    ++products;
    const auto a = fitsValues(entry.path());
    const auto b = fitsValues(distributed / entry.path().filename());
    require(!a.empty() && a.size() == b.size(), "same size " + entry.path().filename().string(), rank);
    if (a.size() != b.size()) continue;
    double scale = 0.0;
    for (const double v : a) scale = std::max(scale, std::abs(v));
    require(std::isfinite(scale) && scale > 0.0, "nonzero reference " + entry.path().filename().string(), rank);
    std::size_t differing = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (std::abs(a[i] - b[i]) > 1.0e-10 * scale) ++differing;
    }
    require(differing == 0U, std::to_string(differing) + " values differ in " + entry.path().filename().string(), rank);
  }
  require(products == 6U, "six FITS products compared", rank);
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  (void)argc;
  (void)argv;
#endif
  {
    const par::MpiContext mpi;
    const int rank = mpi.worldRank();
    const int size = std::max(1, mpi.worldSize());
    const std::vector<Leaf> all = tiling();
    const fs::path base = fs::temp_directory_path() / ("chui_distributed_rays_np" + std::to_string(size));
    if (mpi.isRoot()) fs::remove_all(base);
    for (int axis = 0; axis < 3; ++axis) {
      for (const bool empty_rank : {false, true}) {
        if (empty_rank && size == 1) continue;
        const int owners = empty_rank ? size - 1 : size;
        std::vector<Leaf> mine;
        for (std::size_t i = 0; i < all.size(); ++i) {
          if (static_cast<int>(i % static_cast<std::size_t>(owners)) == rank) mine.push_back(all[i]);
        }
        const std::string tag = "axis" + std::to_string(axis) + (empty_rank ? "_empty" : "");
        const fs::path ref_dir = base / (tag + "_reference");
        const fs::path dist_dir = base / (tag + "_distributed");
        try {
          // z-fastest rows against the x-fastest single-rank reference.
          const core::SimulationState local = build(mine, rank, true);
          core::MemoryGovernor governor;
          obs::ObservablePipeline pipeline(makeConfig(dist_dir, axis), &mpi);
          const auto report = pipeline.execute(local, 1, 0.5, &governor);
          pipeline.publishStaged();
          if (mpi.isRoot()) {
            obs::ObservablePipeline single(makeConfig(ref_dir, axis));
            const auto reference = single.execute(build(all, 0), 1, 0.5);
            single.publishStaged();
            compare(generation(ref_dir, reference), generation(dist_dir, report), rank);
          }
        } catch (const std::exception& error) {
          require(false, tag + ": " + error.what(), rank);
        }
      }
    }
    // A leaf nobody owns is refused on every rank, never skipped.
    if (size > 1) {
      std::vector<Leaf> mine;
      for (std::size_t i = 1; i < all.size(); ++i) {
        if (static_cast<int>(i % static_cast<std::size_t>(size)) == rank) mine.push_back(all[i]);
      }
      bool refused = false;
      try {
        obs::ObservablePipeline pipeline(makeConfig(base / "gap", 0), &mpi);
        (void)pipeline.execute(build(mine, rank), 1, 0.5);
      } catch (const std::exception& error) {
        refused = std::string(error.what()).find("gap") != std::string::npos;
      }
      require(refused, "a missing owner is reported as a gap on every rank", rank);
    }
    // Sightlines lying in cell and leaf faces of a box that is not a power of
    // two: every rank count must put them on the same side of each face.
    if (size > 1) {
      std::vector<Leaf> scaled = all;
      for (Leaf& leaf : scaled) {
        for (double& x : leaf.origin) x *= 0.7;
        leaf.extent *= 0.7;
      }
      std::vector<Leaf> mine;
      for (std::size_t i = 0; i < scaled.size(); ++i) {
        if (static_cast<int>(i % static_cast<std::size_t>(size)) == rank) mine.push_back(scaled[i]);
      }
      for (int axis = 0; axis < 3; ++axis) {
        for (const int per_side : {8, 14}) {
          const std::string tag = "faces" + std::to_string(axis) + "_" + std::to_string(per_side);
          try {
            auto config = makeConfig(base / (tag + "_distributed"), axis);
            config.extended.observables.sightlines_per_side = static_cast<std::uint32_t>(per_side);
            obs::ObservablePipeline pipeline(config, &mpi);
            const auto report = pipeline.execute(build(mine, rank), 1, 0.5);
            pipeline.publishStaged();
            if (mpi.isRoot()) {
              config.output.output_directory = (base / (tag + "_reference")).string();
              obs::ObservablePipeline single(config);
              const auto reference = single.execute(build(scaled, 0), 1, 0.5);
              single.publishStaged();
              compare(generation(base / (tag + "_reference"), reference),
                      generation(base / (tag + "_distributed"), report), rank);
            }
          } catch (const std::exception& error) {
            require(false, tag + ": " + error.what(), rank);
          }
        }
      }
    }
    // The OSKAR export is a folder product: it publishes with its manifest.
    {
      std::vector<Leaf> mine;
      for (std::size_t i = 0; i < all.size(); ++i) {
        if (static_cast<int>(i % static_cast<std::size_t>(size)) == rank) mine.push_back(all[i]);
      }
      const fs::path dir = base / "oskar";
      const fs::path layout = base / "oskar_layout.txt";
      const std::string stations = "a 0 0 0\nb 100 0 0\nc 0 100 0\n";
      if (mpi.isRoot()) {
        fs::create_directories(base);
        std::ofstream(layout) << stations;
      }
      (void)mpi.allreduceSumUint64(0U);  // the layout exists before anyone reads it
      try {
        auto config = makeConfig(dir, 2);
        auto& in = config.extended.instruments;
        in.enabled = true;
        in.backend = core::InstrumentBackendConfig::kOskarExport;
        in.station_layout_path = layout.string();
        in.station_layout_sha256 = core::internal::sha256Hex(stations);
        in.source_distance_mpc = 10.0;
        in.time_steps = 2;
        config.mode.mode = core::SimulationMode::kIsolatedGalaxy;
        config.extended.observables.lyman_alpha_forest = false;
        obs::ObservablePipeline pipeline(config, &mpi);
        (void)pipeline.execute(build(mine, rank), 1, 1.0);
        pipeline.publishStaged();
        if (mpi.isRoot()) {
          require(fs::exists(dir / "observables_manifest_step1.txt"), "OSKAR epoch has a manifest", rank);
          const fs::path published = generation(dir, {});
          require(!published.empty() &&
                      fs::is_regular_file(published / "observables_oskar_inputs_step1" / "sky_model_ch0.osm"),
                  "OSKAR export published", rank);
        }
      } catch (const std::exception& error) {
        require(false, std::string("OSKAR: ") + error.what(), rank);
      }
    }
    // Failures that only the root can hit are raised on every rank.
    if (size > 1) {
      std::vector<Leaf> mine;
      for (std::size_t i = 0; i < all.size(); ++i) {
        if (static_cast<int>(i % static_cast<std::size_t>(size)) == rank) mine.push_back(all[i]);
      }
      const auto refusal = [&](const core::SimulationConfig& config) -> std::string {
        try {
          obs::ObservablePipeline pipeline(config, &mpi);
          (void)pipeline.execute(build(mine, rank), 1, 0.5);
        } catch (const std::exception& error) {
          return error.what();
        }
        return {};
      };
      auto layout = makeConfig(base / "layout", 0);
      layout.extended.instruments.enabled = true;
      layout.extended.instruments.station_layout_path = "/nonexistent/layout.txt";
      require(refusal(layout).find("cannot stat station layout") != std::string::npos,
              "a missing station layout is reported on every rank", rank);
      auto stem = makeConfig(base / "stem", 0);
      stem.extended.observables.output_stem.assign(219, 's');  // the DM map file name exceeds NAME_MAX
      require(refusal(stem).find("cannot open FITS output") != std::string::npos,
              "a product that cannot be created is reported on every rank", rank);
      require(mpi.allreduceSumUint64(1U) == static_cast<std::uint64_t>(size), "ranks still in step", rank);
    }
    if (mpi.isRoot() && g_failures == 0) fs::remove_all(base);
    g_failures = static_cast<int>(mpi.allreduceSumUint64(static_cast<std::uint64_t>(g_failures)));
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
