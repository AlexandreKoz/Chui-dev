// D5 (EXP-S03-b): the evolving lightcone on 1, 2 and 4 ranks.
//
// Recorder cases drive LightconeRecorder with states at chosen scale factors in
// an Einstein-de Sitter background, where uniform gas has closed-form maps:
// with H = H0 a^-3/2 the proper electron column from a0 to 1 is
// n c/H0 (2/3)(a0^-3/2 - 1), n the comoving electron density.
// Workflow cases run the production reference workflow with [lightcone]: every
// accepted step records one shell, a rejected and retried step records once,
// and a restarted run reproduces the maps of an unbroken one. The same holds
// with MHD. Resume cases: shells set aside by an interrupted older resume come
// back, and a finished summary is checked against its maps. HEALPix cases cover
// the full-sky pixelization.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/constants.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/observables/fits_writer.hpp"
#include "cosmosim/observables/gas_science_view.hpp"
#include "cosmosim/observables/lightcone_product.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/mpi_test_workspace.hpp"
#include "../support/multirank_snapshot_layout.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace core = cosmosim::core;
namespace obs = cosmosim::observables;
namespace par = cosmosim::parallel;
namespace ph = cosmosim::physics;
namespace wf = cosmosim::workflows;
namespace k = cosmosim::core::constants;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
int g_rank = 0;

void require(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failures;
    std::cerr << "rank " << g_rank << " FAILED: " << what << '\n';
  }
}

constexpr double k_box = 400.0;  // code length (Mpc)
constexpr std::size_t k_pixels = 5U;

struct Leaf {
  std::uint64_t id;
  int level;
  std::array<double, 3> origin;  // in units of the box
  double extent;
};

// Eight 4^3 octants; `refined` splits octant 0 into eight level-1 patches.
std::vector<Leaf> tiling(bool refined) {
  std::vector<Leaf> leaves;
  std::uint64_t id = 1;
  for (int o = refined ? 1 : 0; o < 8; ++o) {
    leaves.push_back({id++, 0, {0.5 * (o & 1), 0.5 * ((o >> 1) & 1), 0.5 * ((o >> 2) & 1)}, 0.5});
  }
  for (int o = 0; refined && o < 8; ++o) {
    leaves.push_back({id++, 1, {0.25 * (o & 1), 0.25 * ((o >> 1) & 1), 0.25 * ((o >> 2) & 1)}, 0.25});
  }
  return leaves;
}

// Gas of one accepted state, as functions of the comoving position (box units).
struct Gas {
  std::function<double(const std::array<double, 3>&)> density_factor = [](const auto&) { return 1.0; };
  std::function<double(const std::array<double, 3>&)> temperature_k = [](const auto&) { return 1.0e6; };
  std::function<std::array<double, 3>(const std::array<double, 3>&)> velocity =
      [](const auto&) { return std::array<double, 3>{0.0, 0.0, 0.0}; };
};

// Comoving species mass per comoving volume; fixes the electron density.
constexpr double k_mass_density = 4.0e11;  // code mass per code volume

core::SimulationState build(const std::vector<Leaf>& leaves, const Gas& gas, int owner) {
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
  if (cells > 0U) state.gas_composition.configure(layout, cells);
  state.metadata.normalized_config_hash_hex = "lightcone_test";
  for (std::size_t p = 0; p < leaves.size(); ++p) {
    const Leaf& leaf = leaves[p];
    state.patches.patch_id[p] = leaf.id;
    state.patches.level[p] = leaf.level;
    state.patches.owning_rank[p] = static_cast<std::uint32_t>(owner);
    state.patches.first_cell[p] = static_cast<std::uint32_t>(64U * p);
    state.patches.cell_count[p] = 64U;
    state.patches.origin_x_comoving[p] = k_box * leaf.origin[0];
    state.patches.origin_y_comoving[p] = k_box * leaf.origin[1];
    state.patches.origin_z_comoving[p] = k_box * leaf.origin[2];
    state.patches.extent_x_comoving[p] = state.patches.extent_y_comoving[p] = state.patches.extent_z_comoving[p] =
        k_box * leaf.extent;
    state.patches.cell_dim_x[p] = state.patches.cell_dim_y[p] = state.patches.cell_dim_z[p] = 4;
    for (std::size_t c = 0; c < 64U; ++c) {
      const std::size_t row = 64U * p + c;
      const std::array<double, 3> x{leaf.origin[0] + (static_cast<double>(c % 4U) + 0.5) * leaf.extent / 4.0,
                                    leaf.origin[1] + (static_cast<double>((c / 4U) % 4U) + 0.5) * leaf.extent / 4.0,
                                    leaf.origin[2] + (static_cast<double>(c / 16U) + 0.5) * leaf.extent / 4.0};
      state.cells.center_x_comoving[row] = k_box * x[0];
      state.cells.center_y_comoving[row] = k_box * x[1];
      state.cells.center_z_comoving[row] = k_box * x[2];
      state.gas_cells.temperature_code[row] = gas.temperature_k(x);
      const std::array<double, 3> v = gas.velocity(x);
      state.gas_cells.velocity_x_peculiar[row] = v[0];
      state.gas_cells.velocity_y_peculiar[row] = v[1];
      state.gas_cells.velocity_z_peculiar[row] = v[2];
      const double volume = std::pow(k_box * leaf.extent / 4.0, 3);
      for (std::uint32_t lane = 0; lane < layout.lane_count; ++lane) {
        state.gas_composition.setValue(lane, row, k_mass_density * volume * gas.density_factor(x) * (1.0 + lane));
      }
    }
  }
  return state;
}

core::SimulationConfig makeConfig(double a_begin) {
  auto config = core::makeUnvalidatedSimulationConfigForTests();
  config.mode.mode = core::SimulationMode::kCosmoCube;
  config.cosmology.omega_matter = 1.0;
  config.cosmology.omega_lambda = 0.0;
  config.cosmology.omega_baryon = 0.05;
  const double code_per_mpc = core::comovingMpcToCode(config, 1.0);
  config.cosmology.box_size_x_mpc_comoving = config.cosmology.box_size_y_mpc_comoving =
      config.cosmology.box_size_z_mpc_comoving = k_box / code_per_mpc;
  config.numerics.a_begin = a_begin;
  config.numerics.a_end = 1.0;
  auto& lc = config.extended.lightcone;
  lc.enabled = true;
  lc.pixels_per_side = k_pixels;
  lc.field_of_view_deg = 40.0;
  lc.axis_theta_deg = 63.0;
  lc.axis_phi_deg = 27.0;
  lc.observer_x_mpc_comoving = 0.31 * k_box / code_per_mpc;
  lc.observer_y_mpc_comoving = 0.47 * k_box / code_per_mpc;
  lc.observer_z_mpc_comoving = 0.19 * k_box / code_per_mpc;
  lc.max_redshift = 10.0;
  return config;
}

std::vector<double> fitsValues(const fs::path& path, std::size_t count = k_pixels * k_pixels) {
  std::ifstream in(path, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::size_t data = 0;
  bool empty_array = false;
  for (std::size_t card = 0; card + 80U <= bytes.size(); card += 80U) {
    empty_array = empty_array || bytes.compare(card, 30, "NAXIS   =                    0") == 0;
    if (bytes.compare(card, 8, "END     ") == 0) {
      data = (card / 2880U + 1U) * 2880U;
      if (!empty_array) break;
      empty_array = false;  // the data belong to the table header that follows
      card = data - 80U;
      data = 0;
    }
  }
  if (data == 0U) return {};
  std::vector<double> values(count);
  obs::readFitsDoubles(path.string(), data, 0U, values);
  return values;
}

// Every lightcone product under a run directory, by relative path.
std::map<std::string, std::string> lightconeFiles(const fs::path& directory) {
  std::map<std::string, std::string> files;
  if (!fs::exists(directory)) return files;
  for (const auto& entry : fs::recursive_directory_iterator(directory)) {
    const std::string name = fs::relative(entry.path(), directory).generic_string();
    if (!entry.is_regular_file() || name.rfind("lightcone_lightcone_", 0) != 0) continue;
    std::ifstream in(entry.path(), std::ios::binary);
    files[name] = std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  }
  return files;
}

const std::array<const char*, 4> k_maps{"compton_y", "tau_e", "ksz_dt_over_t", "dispersion_measure"};

std::array<std::vector<double>, 4> readMaps(const fs::path& directory, std::size_t count = k_pixels * k_pixels) {
  std::array<std::vector<double>, 4> maps;
  for (std::size_t m = 0; m < 4U; ++m) maps[m] = fitsValues(directory / (std::string("lightcone_lightcone_") + k_maps[m] + ".fits"), count);
  return maps;
}

void compareMaps(const fs::path& a, const fs::path& b, double tolerance, const std::string& what,
                 std::size_t count = k_pixels * k_pixels, bool compare_ksz = true) {
  const auto x = readMaps(a, count);
  const auto y = readMaps(b, count);
  for (std::size_t m = 0; m < 4U; ++m) {
    if (m == 2U && !compare_ksz) continue;
    require(!x[m].empty() && x[m].size() == y[m].size(), what + ": both wrote " + k_maps[m]);
    if (x[m].size() != y[m].size()) continue;
    double scale = 0.0;
    for (const double v : x[m]) scale = std::max(scale, std::abs(v));
    for (std::size_t i = 0; i < x[m].size(); ++i) {
      if (std::abs(x[m][i] - y[m][i]) > tolerance * scale) {
        require(false, what + ": " + k_maps[m] + " differs");
        break;
      }
    }
  }
}

// Which leaves this rank owns in the state at step `step`.
struct Layout {
  int owners = 1;
  bool rotate = false;  // ownership moves between steps
  bool regrid = false;  // odd steps refine octant 0
};

core::SimulationState stateAt(std::size_t step, const Gas& gas, const Layout& layout, int rank) {
  const std::vector<Leaf> all = tiling(layout.regrid && step % 2U == 1U);
  std::vector<Leaf> mine;
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (static_cast<int>((i + (layout.rotate ? step : 0U)) % static_cast<std::size_t>(layout.owners)) == rank) {
      mine.push_back(all[i]);
    }
  }
  return build(mine, gas, rank);
}

using GasAt = std::function<Gas(double)>;

// Records the steps first+1 .. last of `a`, then finalizes.
void record(obs::LightconeRecorder& recorder, const fs::path& directory, const std::vector<double>& a,
            const GasAt& gas, const Layout& layout, int rank, std::size_t first, std::size_t last) {
  static core::MemoryGovernor governor;  // outlives the recorders, which hold leases
  recorder.begin(directory, stateAt(first, gas(a[first]), layout, rank), first, a[first], &governor);
  for (std::size_t s = first + 1U; s <= last; ++s) {
    recorder.record(stateAt(s, gas(a[s]), layout, rank), s, a[s - 1U], a[s], &governor);
  }
  (void)recorder.finalize(last);
}

struct Analytic {
  double hubble_distance_m = 0.0;  // c / H0
  double n_e = 0.0;                // comoving electron density
  double column(double a0) const { return n_e * hubble_distance_m * (2.0 / 3.0) * (std::pow(a0, -1.5) - 1.0); }
};

Analytic analytic(const core::SimulationConfig& config) {
  Analytic out;
  const core::LambdaCdmBackground background(core::cosmologyBackgroundConfigFromSimulation(config));
  require(std::abs(background.hubbleSi(0.5) / background.hubbleSi(1.0) - std::pow(0.5, -1.5)) < 1.0e-12,
          "the test background is Einstein-de Sitter");
  out.hubble_distance_m = k::k_speed_of_light_si / background.hubbleSi(1.0);
  const auto units = core::makeUnitSystem(config.units.length_unit, config.units.mass_unit, config.units.velocity_unit);
  const core::SimulationState state = build(tiling(false), Gas{}, 0);
  out.n_e = obs::GasScienceAccessor(state, units, 1.0).electronDensity(0U).require("n_e");
  return out;
}

void requireUniform(const std::vector<double>& map, double expected, double tolerance, const std::string& what,
                    std::size_t count = k_pixels * k_pixels) {
  require(map.size() == count, what + ": written");
  for (const double v : map) {
    if (!(std::abs(v - expected) <= tolerance * std::abs(expected))) {
      std::ostringstream text;
      text.precision(12);
      text << what << ": " << v << " expected " << expected;
      require(false, text.str());
      return;
    }
  }
}

void recorderCases(const par::MpiContext& mpi, const fs::path& base) {
  const int rank = g_rank;
  const int size = std::max(1, mpi.worldSize());
  const double a0 = 0.8;
  const std::vector<double> steps{a0, 0.83, 0.88, 0.9, 0.96, 1.0};
  const auto config = makeConfig(a0);
  const Analytic exact = analytic(config);
  const double me_c2 = k::k_electron_mass_si * k::k_speed_of_light_si * k::k_speed_of_light_si;
  const double temperature = 1.0e6;
  const double tau = k::k_thomson_cross_section_si * exact.column(a0);
  require(tau > 0.05 && tau < 3.0, "the test column exercises kSZ screening, tau = " + std::to_string(tau));
  const double dm = exact.n_e * exact.hubble_distance_m * 2.0 * (std::pow(a0, -0.5) - 1.0);

  // 1. Uniform static gas: closed forms, for any subdivision, with regrid and
  //    ownership changing between steps and a rank left without leaves.
  const GasAt uniform = [](double) { return Gas{}; };
  const std::vector<std::pair<std::string, Layout>> layouts{
      {"uniform", {size, false, false}},
      {"uniform_migrating", {size, true, false}},
      {"uniform_regrid", {size, true, true}},
      {"uniform_empty_rank", {std::max(1, size - 1), false, false}}};
  for (const auto& [name, layout] : layouts) {
    const fs::path dir = base / name;
    obs::LightconeRecorder recorder(config, &mpi);
    record(recorder, dir, steps, uniform, layout, rank, 0U, steps.size() - 1U);
    if (rank != 0) continue;
    const auto maps = readMaps(dir);
    requireUniform(maps[0], tau * k::k_boltzmann_si * temperature / me_c2, 1.0e-7, name + " y");
    requireUniform(maps[1], tau, 1.0e-7, name + " tau");
    requireUniform(maps[3], dm, 1.0e-7, name + " dm");
    for (const double v : maps[2]) require(v == 0.0, name + ": no velocity, no kSZ");
    require(fs::exists(dir / "lightcone_lightcone_summary.txt"), name + ": summary written");
  }

  // 2. Temperature linear in a is interpolated exactly; a uniform velocity
  //    gives the screened kSZ across shells.
  {
    const GasAt heating = [a0, temperature](double a) {
      Gas gas;
      gas.temperature_k = [a, a0, temperature](const auto&) { return temperature * (1.0 + 2.0 * (a - a0)); };
      gas.velocity = [](const auto&) { return std::array<double, 3>{300.0, -100.0, 200.0}; };
      return gas;
    };
    const fs::path dir = base / "linear";
    obs::LightconeRecorder recorder(config, &mpi);
    record(recorder, dir, steps, heating, {size, true, false}, rank, 0U, steps.size() - 1U);
    if (rank == 0) {
      const auto maps = readMaps(dir);
      const double alpha = temperature * (1.0 - 2.0 * a0);
      const double beta = 2.0 * temperature;
      const double integral = exact.n_e * exact.hubble_distance_m *
                              (alpha * (2.0 / 3.0) * (std::pow(a0, -1.5) - 1.0) +
                               beta * 2.0 * (std::pow(a0, -0.5) - 1.0));
      requireUniform(maps[0], k::k_thomson_cross_section_si * k::k_boltzmann_si * integral / me_c2, 1.0e-7,
                     "linear-in-a y");
      const auto units =
          core::makeUnitSystem(config.units.length_unit, config.units.mass_unit, config.units.velocity_unit);
      const double half = std::tan(20.0 * k::k_pi / 180.0);
      const double theta = 63.0 * k::k_pi / 180.0;
      const double phi = 27.0 * k::k_pi / 180.0;
      const std::array<double, 3> n{std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi),
                                    std::cos(theta)};
      const std::array<double, 3> e1{-std::sin(phi), std::cos(phi), 0.0};
      const std::array<double, 3> e2{n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2],
                                     n[0] * e1[1] - n[1] * e1[0]};
      for (std::size_t q = 0; q < k_pixels * k_pixels; ++q) {
        const double u = half * (2.0 * (static_cast<double>(q % k_pixels) + 0.5) / k_pixels - 1.0);
        const double v = half * (2.0 * (static_cast<double>(q / k_pixels) + 0.5) / k_pixels - 1.0);
        std::array<double, 3> d{};
        for (std::size_t ax = 0; ax < 3U; ++ax) d[ax] = n[ax] + u * e1[ax] + v * e2[ax];
        const double norm = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        const double v_r = (300.0 * d[0] - 100.0 * d[1] + 200.0 * d[2]) / norm * units.velocity_si_per_code;
        const double expected = -v_r / k::k_speed_of_light_si * (-std::expm1(-tau));
        require(std::abs(maps[2][q] - expected) <= 1.0e-7 * std::abs(expected), "screened kSZ of pixel " +
                                                                                    std::to_string(q));
        // Observer frame 1 + z_obs = (1 + z)(1 + v_los / c): a receding column has a smaller DM.
        const double expected_dm = dm / (1.0 + v_r / k::k_speed_of_light_si);
        require(std::abs(maps[3][q] - expected_dm) <= 1.0e-7 * expected_dm,
                "DM of pixel " + std::to_string(q) + " carries the line-of-sight velocity");
      }
    }
  }

  // 3. A structured, evolving field agrees between this rank count and one rank.
  const GasAt evolving = [](double a) {
    Gas gas;
    gas.density_factor = [a](const auto& x) { return 1.0 + 0.5 * a * std::sin(6.0 * x[0]) * std::cos(5.0 * x[1]); };
    gas.temperature_k = [a](const auto& x) { return 1.0e6 * a * (1.5 + std::sin(7.0 * x[2])); };
    gas.velocity = [a](const auto& x) {
      return std::array<double, 3>{300.0 * a * std::sin(7.0 * x[2]), 200.0 * std::cos(3.0 * x[0]), 100.0 * x[1]};
    };
    return gas;
  };
  const fs::path reference = base / "evolving_reference";
  if (rank == 0) {
    obs::LightconeRecorder recorder(config);
    record(recorder, reference, steps, evolving, {1, false, true}, 0, 0U, steps.size() - 1U);
  }
  for (const bool empty_rank : {false, true}) {
    const fs::path dir = base / (empty_rank ? "evolving_empty" : "evolving");
    obs::LightconeRecorder recorder(config, &mpi);
    record(recorder, dir, steps, evolving, {empty_rank ? std::max(1, size - 1) : size, true, true}, rank, 0U,
           steps.size() - 1U);
    if (rank == 0) compareMaps(reference, dir, 1.0e-10, dir.filename().string());
  }

  // 4. Restart from step 2 after step 3 had already been recorded.
  {
    const Layout layout{size, false, false};
    const fs::path dir = base / "restart";
    {
      obs::LightconeRecorder recorder(config, &mpi);
      record(recorder, dir, steps, evolving, layout, rank, 0U, 3U);
      if (rank == 0) require(recorder.shells().size() == 3U, "three shells before the interruption");
    }
    const std::string stale = lightconeFiles(dir)["lightcone_lightcone_shells/shell_step3.fits"];
    const fs::path unbroken = base / "unbroken";
    obs::LightconeRecorder whole(config, &mpi);
    record(whole, unbroken, steps, evolving, layout, rank, 0U, steps.size() - 1U);
    obs::LightconeRecorder resumed(config, &mpi);
    record(resumed, dir, steps, evolving, layout, rank, 2U, steps.size() - 1U);
    if (rank == 0) {
      require(resumed.shells().size() == steps.size() - 1U, "one shell per step after the restart");
      compareMaps(unbroken, dir, 1.0e-13, "restarted against unbroken");
      require(lightconeFiles(dir)["lightcone_lightcone_superseded/step2_1/lightcone_lightcone_shells/shell_step3.fits"] ==
                  stale,
              "the shell replaced by the restart is kept aside");
    }
    const auto refused = [&](const core::SimulationConfig& c, const fs::path& where, std::size_t step,
                             const std::string& text) {
      try {
        obs::LightconeRecorder recorder(c, &mpi);
        recorder.begin(where, stateAt(step, evolving(steps[step]), layout, rank), step, steps[step]);
      } catch (const std::exception& error) {
        return std::string(error.what()).find(text) != std::string::npos;
      }
      return false;
    };
    // A finished lightcone is never replaced by another run in its directory.
    const auto finished = lightconeFiles(dir);
    for (const std::size_t step : {std::size_t{0}, std::size_t{2}}) {
      require(refused(config, dir, step, "finished lightcone"),
              "a run restarting at step " + std::to_string(step) + " leaves a finished lightcone alone");
    }
    obs::LightconeRecorder at_end(config, &mpi);
    record(at_end, dir, steps, evolving, layout, rank, steps.size() - 1U, steps.size() - 1U);
    (void)mpi.allreduceSumUint64(0U);
    require(rank != 0 || lightconeFiles(dir) == finished, "a finished lightcone is byte for byte unchanged");
    require(refused(config, base / "nothing_here", 3U, "do not cover"), "a resume without shells is refused");
    core::SimulationState other = stateAt(3U, evolving(steps[3]), layout, rank);
    other.metadata.normalized_config_hash_hex = "another_run";
    bool foreign = false;
    try {
      obs::LightconeRecorder recorder(config, &mpi);
      recorder.begin(dir, other, 3U, steps[3]);
    } catch (const std::exception& error) {
      foreign = std::string(error.what()).find("another run configuration") != std::string::npos;
    }
    require(foreign, "another configuration's manifest is refused");
    if (rank == 0) std::ofstream(dir / "lightcone_lightcone_shells" / "shell_step1.fits", std::ios::app) << 'x';
    require(refused(config, dir, 3U, "SHA-256"), "a damaged shell is refused");
  }

  // 4b. Resume an interrupted run from an older checkpoint, stop after one step
  //     (what an output overwrite guard does), then resume from the newest
  //     checkpoint: the shells set aside come back without a manual copy.
  {
    const Layout layout{size, false, false};
    const fs::path unbroken = base / "unbroken";  // written by case 4
    const auto attempt = [&](const std::string& name, auto&& body) {
      try {
        body();
      } catch (const std::exception& error) {
        require(false, name + ": " + error.what());
      }
    };
    static core::MemoryGovernor governor;
    const auto interrupt = [&](const fs::path& dir, std::size_t recorded, std::size_t older) {
      obs::LightconeRecorder first(config, &mpi);  // no finalize: the run was stopped
      first.begin(dir, stateAt(0U, evolving(steps[0]), layout, rank), 0U, steps[0], &governor);
      for (std::size_t s = 1U; s <= recorded; ++s) {
        first.record(stateAt(s, evolving(steps[s]), layout, rank), s, steps[s - 1U], steps[s], &governor);
      }
      obs::LightconeRecorder again(config, &mpi);
      again.begin(dir, stateAt(older, evolving(steps[older]), layout, rank), older, steps[older], &governor);
      again.record(stateAt(older + 1U, evolving(steps[older + 1U]), layout, rank), older + 1U, steps[older],
                   steps[older + 1U], &governor);
    };

    const fs::path mid = base / "recover_mid";
    attempt("resume from the newest checkpoint", [&] {
      interrupt(mid, 3U, 1U);
      obs::LightconeRecorder newest(config, &mpi);
      record(newest, mid, steps, evolving, layout, rank, 3U, steps.size() - 1U);
      if (rank == 0) {
        require(newest.shells().size() == steps.size() - 1U, "one shell per step after the recovery");
        compareMaps(unbroken, mid, 1.0e-13, "recovered against unbroken");
      }
    });

    // The same with a checkpoint at the observer: no step is left to record.
    const fs::path end = base / "recover_end";
    attempt("resume from the final checkpoint", [&] {
      interrupt(end, steps.size() - 1U, 2U);
      obs::LightconeRecorder newest(config, &mpi);
      record(newest, end, steps, evolving, layout, rank, steps.size() - 1U, steps.size() - 1U);
      if (rank == 0) compareMaps(unbroken, end, 1.0e-13, "recovered at the observer against unbroken");
    });

    // A set-aside shell that was damaged is never brought back.
    const fs::path bad = base / "recover_damaged";
    attempt("set up the damaged case", [&] { interrupt(bad, 3U, 1U); });
    if (rank == 0) {
      std::ofstream(bad / "lightcone_lightcone_superseded" / "step1_1" / "lightcone_lightcone_shells" /
                        "shell_step3.fits",
                    std::ios::app)
          << 'x';
    }
    (void)mpi.allreduceSumUint64(0U);
    bool refused = false;
    try {
      obs::LightconeRecorder newest(config, &mpi);
      newest.begin(bad, stateAt(3U, evolving(steps[3]), layout, rank), 3U, steps[3]);
    } catch (const std::exception& error) {
      refused = std::string(error.what()).find("do not cover") != std::string::npos;
    }
    require(refused, "a damaged set-aside shell does not fill the gap");

    // 4c. A finished summary is checked against its maps.
    const fs::path dir = base / "unbroken";
    const std::size_t last = steps.size() - 1U;
    const auto resumeAtEnd = [&] {
      obs::LightconeRecorder recorder(config, &mpi);
      record(recorder, dir, steps, evolving, layout, rank, last, last);
      (void)mpi.allreduceSumUint64(0U);
    };
    const auto before = lightconeFiles(dir);
    // Every rank has listed the files before rank 0 changes them.
    (void)mpi.allreduceSumUint64(0U);
    const std::string tau_name = "lightcone_lightcone_tau_e.fits";
    const std::string y_name = "lightcone_lightcone_compton_y.fits";
    const std::string summary_name = "lightcone_lightcone_summary.txt";
    if (rank == 0) {
      std::fstream tau(dir / tau_name, std::ios::in | std::ios::out | std::ios::binary);
      tau.seekp(2880);
      tau.put('\x7f');
    }
    if (rank == 0) fs::remove(dir / y_name);
    (void)mpi.allreduceSumUint64(0U);
    attempt("resume a finished run with damaged maps", resumeAtEnd);
    if (rank == 0) {
      auto after = lightconeFiles(dir);
      require(after[tau_name] == before.at(tau_name), "an altered map is rebuilt from the shells");
      require(after[y_name] == before.at(y_name), "a missing map is rebuilt from the shells");
      require(after.count("lightcone_lightcone_superseded/step5_1/" + tau_name) == 1U,
              "the altered map is kept aside");
    }
    // A summary written before map checksums existed: accepted as it is while
    // the maps are complete, rebuilt when one is missing.
    if (rank == 0) {
      std::ifstream in(dir / summary_name);
      std::string text;
      std::string line;
      while (std::getline(in, line)) {
        if (line.rfind("map = ", 0) == 0) continue;
        if (line == "schema = chui_lightcone_summary_v2") line = "schema = chui_lightcone_summary_v1";
        text += line + '\n';
      }
      std::ofstream(dir / summary_name, std::ios::trunc) << text;
    }
    (void)mpi.allreduceSumUint64(0U);
    const auto legacy = lightconeFiles(dir);
    attempt("resume a finished version 1 lightcone", resumeAtEnd);
    require(rank != 0 || lightconeFiles(dir) == legacy, "a complete version 1 lightcone is left unchanged");
    if (rank == 0) fs::remove(dir / y_name);
    (void)mpi.allreduceSumUint64(0U);
    attempt("resume a version 1 lightcone with a missing map", resumeAtEnd);
    require(rank != 0 || lightconeFiles(dir)[y_name] == before.at(y_name), "version 1: a missing map is rebuilt");
  }

  // 5. A refused memory reservation stops every rank before anything is written.
  {
    bool stopped = false;
    try {
      core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 4096U});
      obs::LightconeRecorder recorder(config, &mpi);
      recorder.begin(base / "small", stateAt(0U, Gas{}, {size, false, false}, rank), 0U, a0, &governor);
    } catch (const std::exception&) {
      stopped = true;
    }
    require(stopped, "a 4 KiB governor refuses the lightcone state on every rank");
  }

  // 6. Writing the maps is admitted by the governor too.
  {
    const Layout layout{size, false, false};
    const fs::path dir = base / "small_maps";
    static core::MemoryGovernor governor;  // outlives the recorder, which holds leases
    core::MemoryGovernor small(core::MemoryGovernorPolicy{.hard_limit_bytes = 4096U});
    obs::LightconeRecorder recorder(config, &mpi);
    recorder.begin(dir, stateAt(0U, Gas{}, layout, rank), 0U, a0, &governor);
    for (std::size_t s = 1U; s < steps.size(); ++s) {
      recorder.record(stateAt(s, Gas{}, layout, rank), s, steps[s - 1U], steps[s], &governor);
    }
    bool stopped = false;
    try {
      (void)recorder.finalize(steps.size() - 1U, &small);
    } catch (const std::exception&) {
      stopped = true;
    }
    require(stopped, "a 4 KiB governor refuses the final maps on every rank");
    require(rank != 0 || !fs::exists(dir / "lightcone_lightcone_compton_y.fits"), "no map is written when refused");
  }
}

// HEALPix full sky: every pixel of a uniform gas has the analytic column, the
// kSZ follows each pixel centre, and ranks, regrid and restart do not matter.
void healpixCases(const par::MpiContext& mpi, const fs::path& base) {
  const int rank = g_rank;
  const int size = std::max(1, mpi.worldSize());
  const double a0 = 0.8;
  const std::vector<double> steps{a0, 0.83, 0.88, 0.9, 0.96, 1.0};
  constexpr std::uint32_t nside = 3U;
  constexpr std::size_t pixels = 12U * nside * nside;
  auto config = makeConfig(a0);
  const Analytic exact = analytic(config);
  auto& lc = config.extended.lightcone;
  lc.pixelization = core::LightconePixelizationConfig::kHealpixRing;
  lc.healpix_nside = nside;
  lc.pixels_per_side = 0U;
  lc.field_of_view_deg = lc.axis_theta_deg = lc.axis_phi_deg = 0.0;

  const double me_c2 = k::k_electron_mass_si * k::k_speed_of_light_si * k::k_speed_of_light_si;
  const double tau = k::k_thomson_cross_section_si * exact.column(a0);
  const GasAt moving = [](double) {
    Gas gas;
    gas.velocity = [](const auto&) { return std::array<double, 3>{300.0, -100.0, 200.0}; };
    return gas;
  };
  const fs::path uniform = base / "uniform";
  obs::LightconeRecorder recorder(config, &mpi);
  record(recorder, uniform, steps, moving, {size, true, true}, rank, 0U, steps.size() - 1U);
  if (rank == 0) {
    const auto maps = readMaps(uniform, pixels);
    requireUniform(maps[0], tau * k::k_boltzmann_si * 1.0e6 / me_c2, 1.0e-7, "healpix y", pixels);
    requireUniform(maps[1], tau, 1.0e-7, "healpix tau", pixels);
    const auto units =
        core::makeUnitSystem(config.units.length_unit, config.units.mass_unit, config.units.velocity_unit);
    for (std::size_t p = 0; p < maps[2].size(); ++p) {
      const auto d = cosmosim::lightcone::healpixRingPixelDirection(nside, p);
      const double v_r = (300.0 * d[0] - 100.0 * d[1] + 200.0 * d[2]) * units.velocity_si_per_code;
      const double expected = -v_r / k::k_speed_of_light_si * (-std::expm1(-tau));
      require(std::abs(maps[2][p] - expected) <= 1.0e-7 * std::abs(expected),
              "healpix kSZ of pixel " + std::to_string(p));
    }
  }

  const GasAt evolving = [](double a) {
    Gas gas;
    gas.density_factor = [a](const auto& x) { return 1.0 + 0.5 * a * std::sin(6.0 * x[0]) * std::cos(5.0 * x[1]); };
    gas.temperature_k = [a](const auto& x) { return 1.0e6 * a * (1.5 + std::sin(7.0 * x[2])); };
    return gas;
  };
  const fs::path reference = base / "reference";
  if (rank == 0) {
    obs::LightconeRecorder single(config);
    record(single, reference, steps, evolving, {1, false, true}, 0, 0U, steps.size() - 1U);
  }
  const fs::path distributed = base / "distributed";
  obs::LightconeRecorder many(config, &mpi);
  record(many, distributed, steps, evolving, {size, true, true}, rank, 0U, steps.size() - 1U);
  if (rank == 0) compareMaps(reference, distributed, 1.0e-10, "healpix across ranks", pixels);
}

// ------------------------------------------------------- production workflow

constexpr double k_a_begin = 0.5;
constexpr double k_a_end = 0.502;

std::string deck(const std::string& name, int world_size, int retries, const std::string& extra = "") {
  std::ostringstream s;
  s << "schema_version = 1\n\n"
       "[units]\nlength_unit = mpc\nmass_unit = msun\nvelocity_unit = km_s\ncoordinate_frame = comoving\n\n"
       "[mode]\nmode = cosmo_cube\nic_file = generated\nzoom_high_res_region = false\n"
       "hydro_boundary = periodic\ngravity_boundary = periodic\n\n"
       "[cosmology]\nomega_matter = 0.31\nomega_lambda = 0.69\nomega_baryon = 0.0486\n"
       "hubble_param = 0.677\nsigma8 = 0.81\nscalar_index_ns = 0.966\nbox_size = 8 mpc\n\n"
       "[numerics]\na_begin = " << k_a_begin << "\na_end = " << k_a_end
    << "\nmax_global_steps = 16\nhierarchical_max_rung = 0\nglobal_step_max_retries = " << retries
    << "\ntreepm_pm_grid = 8\ntreepm_asmth_cells = 1.25\ntreepm_rcut_cells = 3.9\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n\n"
       "[physics]\nenable_cooling = true\nenable_star_formation = false\nenable_feedback = false\n"
       "enable_stellar_evolution = false\nmetal_species_mode = core_elements\nuv_background_model = none\n"
       "thermochemistry_allow_unqualified_rates = true\nthermochemistry_backend = fixed_hybrid\n\n"
    << extra <<
       "[lightcone]\nenabled = true\npixels_per_side = " << k_pixels
    << "\nfield_of_view_deg = 30\naxis_theta_deg = 40\naxis_phi_deg = 15\nmax_redshift = 3\n\n[output]\n";
  if (world_size > 1) s << cosmosim::test_support::k_multirank_snapshot_layout;
  s << "run_name = " << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = "
    << world_size
    << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = false\n";
  return s.str();
}

// Eight root patches of 4^3 cells tiling the 8 Mpc box. With several ranks the
// lower four belong to rank 0 and the upper four to rank 1; further ranks start
// without any patch.
core::SimulationState workflowState(int world_size) {
  constexpr std::uint32_t n = 4U;
  constexpr std::uint32_t cells = n * n * n;
  constexpr double width = 4.0;  // half the 8 Mpc box
  core::SimulationState state;
  state.resizeCells(8U * cells);
  state.resizePatches(8U);
  std::vector<core::GasCellIdentityRecord> ids;
  for (std::uint32_t p = 0; p < 8U; ++p) {
    const std::array<double, 3> origin{width * (p & 1U), width * ((p >> 1U) & 1U), width * ((p >> 2U) & 1U)};
    state.patches.patch_id[p] = 9101U + p;
    state.patches.first_cell[p] = p * cells;
    state.patches.cell_count[p] = cells;
    state.patches.owning_rank[p] = world_size > 1 && p >= 4U ? 1U : 0U;
    state.patches.origin_x_comoving[p] = origin[0];
    state.patches.origin_y_comoving[p] = origin[1];
    state.patches.origin_z_comoving[p] = origin[2];
    state.patches.extent_x_comoving[p] = state.patches.extent_y_comoving[p] = state.patches.extent_z_comoving[p] =
        width;
    state.patches.cell_dim_x[p] = state.patches.cell_dim_y[p] = state.patches.cell_dim_z[p] = n;
    for (std::uint32_t c = 0; c < cells; ++c) {
      const std::uint32_t row = p * cells + c;
      const double dx = width / n;
      state.cells.center_x_comoving[row] = origin[0] + (c % n + 0.5) * dx;
      state.cells.center_y_comoving[row] = origin[1] + ((c / n) % n + 0.5) * dx;
      state.cells.center_z_comoving[row] = origin[2] + (c / (n * n) + 0.5) * dx;
      const double rho = 6.0e9 * (1.0 + 0.05 * std::sin(0.8 * state.cells.center_x_comoving[row]));
      state.cells.mass_code[row] = rho * dx * dx * dx;
      state.cells.patch_index[row] = p;
      state.gas_cells.gas_cell_id[row] = 20000U + row;
      state.gas_cells.density_code[row] = rho;
      state.gas_cells.velocity_x_peculiar[row] = 5.0;
      state.gas_cells.velocity_y_peculiar[row] = -3.0;
      state.gas_cells.internal_energy_code[row] = 150.0;
      state.gas_cells.pressure_code[row] = (2.0 / 3.0) * rho * 150.0;
      state.gas_cells.temperature_code[row] = 7.0e3;
      state.gas_cells.sound_speed_code[row] = 12.9;
      ids.push_back({.gas_cell_id = 20000U + row, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 9101U + p, .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

// The same box as two slabs of 8 x 16 x 16 cubic cells: patches small enough
// for this test do not fit the MHD bytes-per-active-cell limit. The second slab
// belongs to rank 1; further ranks start without any patch.
core::SimulationState slabState(int world_size) {
  constexpr std::uint32_t nx = 8U;
  constexpr std::uint32_t n = 16U;
  constexpr std::uint32_t cells = nx * n * n;
  constexpr double dx = 0.5;
  core::SimulationState state;
  state.resizeCells(2U * cells);
  state.resizePatches(2U);
  std::vector<core::GasCellIdentityRecord> ids;
  for (std::uint32_t p = 0; p < 2U; ++p) {
    state.patches.patch_id[p] = 9101U + p;
    state.patches.first_cell[p] = p * cells;
    state.patches.cell_count[p] = cells;
    state.patches.owning_rank[p] = world_size > 1 ? p : 0U;
    state.patches.origin_x_comoving[p] = dx * nx * p;
    state.patches.extent_x_comoving[p] = dx * nx;
    state.patches.extent_y_comoving[p] = state.patches.extent_z_comoving[p] = dx * n;
    state.patches.cell_dim_x[p] = nx;
    state.patches.cell_dim_y[p] = state.patches.cell_dim_z[p] = n;
    for (std::uint32_t c = 0; c < cells; ++c) {
      const std::uint32_t row = p * cells + c;
      state.cells.center_x_comoving[row] = dx * nx * p + (c % nx + 0.5) * dx;
      state.cells.center_y_comoving[row] = ((c / nx) % n + 0.5) * dx;
      state.cells.center_z_comoving[row] = (c / (nx * n) + 0.5) * dx;
      const double rho = 6.0e9 * (1.0 + 0.05 * std::sin(0.8 * state.cells.center_x_comoving[row]));
      state.cells.mass_code[row] = rho * dx * dx * dx;
      state.cells.patch_index[row] = p;
      state.gas_cells.gas_cell_id[row] = 20000U + row;
      state.gas_cells.density_code[row] = rho;
      state.gas_cells.velocity_x_peculiar[row] = 5.0;
      state.gas_cells.velocity_y_peculiar[row] = -3.0;
      state.gas_cells.internal_energy_code[row] = 150.0;
      state.gas_cells.pressure_code[row] = (2.0 / 3.0) * rho * 150.0;
      state.gas_cells.temperature_code[row] = 7.0e3;
      state.gas_cells.sound_speed_code[row] = 12.9;
      ids.push_back({.gas_cell_id = 20000U + row, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 9101U + p, .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

struct Manifest {
  std::vector<std::uint64_t> steps;
  std::vector<double> a_begin;
  std::vector<double> a_end;
};

Manifest readManifest(const fs::path& directory) {
  Manifest out;
  std::ifstream in(directory / "lightcone_lightcone_manifest.txt");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("shell = ", 0) != 0) continue;
    std::istringstream row(line.substr(8));
    std::uint64_t step = 0;
    double begin = 0.0;
    double end = 0.0;
    row >> step >> begin >> end;
    out.steps.push_back(step);
    out.a_begin.push_back(begin);
    out.a_end.push_back(end);
  }
  return out;
}

void requireOneShellPerStep(const Manifest& m, std::uint64_t completed, const std::string& what) {
  require(m.steps.size() == completed, what + ": one shell per accepted step, got " + std::to_string(m.steps.size()) +
                                           " for " + std::to_string(completed));
  for (std::size_t i = 0; i < m.steps.size(); ++i) {
    require(m.steps[i] == i + 1U, what + ": steps recorded once and in order");
    require(std::abs(m.a_begin[i] - (i == 0U ? k_a_begin : m.a_end[i - 1U])) <= 1.0e-12,
            what + ": shells are contiguous");
  }
}

void workflowCases(const par::MpiContext& mpi, const fs::path& base) {
  const int size = std::max(1, mpi.worldSize());
  const core::SimulationState initial = workflowState(size);
  const auto frozen = [&](int retries) {
    return core::loadFrozenConfigFromString(deck("run", size, retries), "lightcone_workflow");
  };
  const double dt = 0.25 * (frozen(1).config.numerics.t_code_end - frozen(1).config.numerics.t_code_begin);
  const wf::ReferenceWorkflowRunner runner(frozen(1));

  const auto whole = runner.run(base / "whole", {.dt_time_code = dt, .write_outputs = true,
                                                 .initial_state_override = &initial});
  const fs::path whole_dir = base / "whole" / "run";

  // The lightcone only reads: the same run without it ends in the same state.
  std::string plain_deck = deck("run", size, 1);
  const std::size_t from = plain_deck.find("[lightcone]");
  plain_deck.erase(from, plain_deck.find("[output]") - from);
  const auto plain = wf::ReferenceWorkflowRunner(core::loadFrozenConfigFromString(plain_deck, "lightcone_off"))
                         .run(base / "plain", {.dt_time_code = dt, .write_outputs = true,
                                               .initial_state_override = &initial});
  require(plain.final_state_digest == whole.final_state_digest, "the lightcone leaves the evolution unchanged");
  if (g_rank == 0) {
    const Manifest m = readManifest(whole_dir);
    requireOneShellPerStep(m, whole.completed_steps, "workflow");
    require(!m.a_end.empty() && std::abs(m.a_end.back() - k_a_end) <= 1.0e-10 * k_a_end,
            "the run reaches the observer, a = " + std::to_string(m.a_end.empty() ? 0.0 : m.a_end.back()));
    const auto maps = readMaps(whole_dir);
    for (std::size_t i = 0; i < maps[0].size(); ++i) {
      require(maps[0][i] > 0.0 && maps[1][i] > 0.0 && maps[3][i] > 0.0, "workflow maps are positive");
    }
    require(!maps[0].empty(), "workflow wrote the final maps");
  }

  // A rejected step is retried at half the interval and recorded once.
  const auto retried = runner.run(
      base / "retried", {.dt_time_code = dt, .write_outputs = true, .initial_state_override = &initial,
                         .global_step_test_reject_point = wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf,
                         .global_step_test_reject_step = 1U,
                         .global_step_test_reject_rank = size - 1});
  if (g_rank == 0) {
    requireOneShellPerStep(readManifest(base / "retried" / "run"), retried.completed_steps, "retried");
    require(retried.completed_steps > whole.completed_steps, "the rejected step was retried at a shorter interval");
    compareMaps(whole_dir, base / "retried" / "run", 1.0e-3, "retried against unbroken");
  }

  // A second run into a finished directory is refused and changes nothing.
  const auto rerunRefused = [&](const fs::path& where, const std::string& text, const std::string& what) {
    const auto before = lightconeFiles(where / "run");
    (void)mpi.allreduceSumUint64(0U);
    bool refused = false;
    try {
      (void)runner.run(where, {.dt_time_code = dt, .write_outputs = true, .initial_state_override = &initial});
    } catch (const std::exception& error) {
      refused = std::string(error.what()).find(text) != std::string::npos;
      if (!refused) std::cerr << "rank " << g_rank << " " << what << ": " << error.what() << '\n';
    }
    (void)mpi.allreduceSumUint64(0U);
    require(refused, what + ": refused by the lightcone");
    require(g_rank != 0 || lightconeFiles(where / "run") == before, what + ": lightcone files unchanged");
  };
  rerunRefused(base / "whole", "finished lightcone", "rerun of a finished run");

  // Stop after two steps, resume from the checkpoint into the same directory.
  const auto first = runner.run(base / "resumed", {.dt_time_code = dt, .write_outputs = true,
                                                   .initial_state_override = &initial, .max_steps_override = 2U});
  if (g_rank == 0) {
    require(readManifest(base / "resumed" / "run").steps.size() == 2U, "two shells at the interruption");
    require(!fs::exists(base / "resumed" / "run" / "lightcone_lightcone_compton_y.fits"),
            "no final maps before the run reaches the observer");
  }
  rerunRefused(base / "resumed", "earlier run", "rerun over an interrupted run");
  const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  const auto second = runner.run(base / "resumed", {.dt_time_code = dt, .write_outputs = true,
                                                    .restart_state_override = &checkpoint});
  if (g_rank == 0) {
    requireOneShellPerStep(readManifest(base / "resumed" / "run"), first.completed_steps + second.completed_steps,
                           "resumed");
    compareMaps(whole_dir, base / "resumed" / "run", 1.0e-12, "resumed against unbroken");
  }
}

// The full-sky lightcone reached from a parameter file: restart and the
// finished-summary check, and the keys that would have no effect are refused.
void healpixWorkflowCases(const par::MpiContext& mpi, const fs::path& base) {
  const int size = std::max(1, mpi.worldSize());
  const core::SimulationState initial = workflowState(size);
  constexpr std::size_t pixels = 48U;
  const std::string tangent =
      "pixels_per_side = 5\nfield_of_view_deg = 30\naxis_theta_deg = 40\naxis_phi_deg = 15\n";
  const auto healpixDeck = [&](const std::string& keys) {
    std::string text = deck("run", size, 1);
    const std::size_t at = text.find(tangent);
    require(at != std::string::npos, "the tangent-plane keys are in the deck");
    if (at != std::string::npos) text.replace(at, tangent.size(), keys);
    return text;
  };
  const std::string keys = "pixelization = healpix_ring\nhealpix_nside = 2\n";
  for (const auto& [bad, message] : std::vector<std::pair<std::string, std::string>>{
           {"pixelization = healpix_ring\n", "healpix_nside in [1, 1024]"},
           {"pixelization = healpix_ring\nhealpix_nside = 2048\n", "healpix_nside in [1, 1024]"},
           {keys + "pixels_per_side = 5\n", "would have no effect"},
           {tangent + "healpix_nside = 2\n", "has no effect without"}}) {
    std::string what = "accepted";
    try {
      (void)core::loadFrozenConfigFromString(healpixDeck(bad), "healpix_refused");
    } catch (const std::exception& error) {
      what = error.what();
    }
    require(what.find(message) != std::string::npos, "refusal '" + message + "', got: " + what);
  }

  const auto frozen = core::loadFrozenConfigFromString(healpixDeck(keys), "lightcone_healpix");
  require(frozen.normalized_text.find("pixelization = healpix_ring") != std::string::npos,
          "the normalized dump records the pixelization");
  require(core::loadFrozenConfigFromString(deck("run", size, 1), "tangent").normalized_text.find("healpix") ==
              std::string::npos,
          "a tangent-plane dump, and so its hash, is unchanged");
  const double dt = 0.25 * (frozen.config.numerics.t_code_end - frozen.config.numerics.t_code_begin);
  const wf::ReferenceWorkflowRunner runner(frozen);
  const auto whole = runner.run(base / "whole", {.dt_time_code = dt, .write_outputs = true,
                                                 .initial_state_override = &initial});
  const auto first = runner.run(base / "resumed", {.dt_time_code = dt, .write_outputs = true,
                                                   .initial_state_override = &initial, .max_steps_override = 2U});
  const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  const auto second = runner.run(base / "resumed", {.dt_time_code = dt, .write_outputs = true,
                                                    .restart_state_override = &checkpoint});
  if (g_rank == 0) {
    requireOneShellPerStep(readManifest(base / "whole" / "run"), whole.completed_steps, "healpix");
    require(first.completed_steps + second.completed_steps == whole.completed_steps, "healpix resumed to the end");
    const auto maps = readMaps(base / "whole" / "run", pixels);
    require(maps[0].size() == pixels, "healpix maps written");
    for (std::size_t i = 0; i < maps[0].size(); ++i) {
      require(maps[0][i] > 0.0 && maps[1][i] > 0.0 && maps[3][i] > 0.0, "healpix maps are positive");
    }
    compareMaps(base / "whole" / "run", base / "resumed" / "run", 1.0e-12, "healpix resumed against unbroken",
                pixels);
  }

  // The summary check covers the HEALPix tables too.
  const fs::path dir = base / "whole" / "run";
  const auto before = lightconeFiles(dir);
  // Every rank has listed the files before rank 0 changes them.
  (void)mpi.allreduceSumUint64(0U);
  if (g_rank == 0) fs::remove(dir / "lightcone_lightcone_tau_e.fits");
  (void)mpi.allreduceSumUint64(0U);
  const auto end = cosmosim::io::readRestartCheckpointHdf5(whole.restart_path);
  (void)runner.run(base / "whole", {.dt_time_code = dt, .write_outputs = false, .restart_state_override = &end});
  if (g_rank == 0) {
    auto after = lightconeFiles(dir);
    require(after["lightcone_lightcone_tau_e.fits"] == before.at("lightcone_lightcone_tau_e.fits"),
            "a missing HEALPix map is rebuilt");
  }
}

// A uniform seed field along x, comoving.
std::string mhdSections(double b_x) {
  std::ostringstream s;
  s << "[mhd]\nenabled = true\nreconstruction = plm_mc\n\n[mhd_performance]\nactive_batch_target_patches = 1\n\n"
       "[mhd_io]\ninitial_field_seed = uniform\ninitial_field_uniform_b_x_comoving = "
    << b_x << "\n\n";
  return s.str();
}

// The lightcone with an MHD run: the recorder only reads, records each accepted
// step once, restarts, and its gas temperature holds no magnetic energy.
void mhdWorkflowCases(const par::MpiContext& mpi, const fs::path& base) {
  const int size = std::max(1, mpi.worldSize());
  const core::SimulationState initial = slabState(size);
  const std::string mhd = mhdSections(1.0e-6);
  const auto frozen = core::loadFrozenConfigFromString(deck("run", size, 1, mhd), "lightcone_mhd");
  require(frozen.config.mhd.enabled, "the deck enables MHD");
  const double dt = 0.25 * (frozen.config.numerics.t_code_end - frozen.config.numerics.t_code_begin);
  const wf::ReferenceWorkflowRunner runner(frozen);
  const auto options = [&](const core::SimulationState& state) {
    return wf::ReferenceWorkflowOptions{.dt_time_code = dt, .write_outputs = true, .initial_state_override = &state};
  };

  const auto whole = runner.run(base / "whole", options(initial));
  const fs::path whole_dir = base / "whole" / "run";
  std::string plain_deck = deck("run", size, 1, mhd);
  const std::size_t from = plain_deck.find("[lightcone]");
  plain_deck.erase(from, plain_deck.find("[output]") - from);
  const auto plain = wf::ReferenceWorkflowRunner(core::loadFrozenConfigFromString(plain_deck, "lightcone_mhd_off"))
                         .run(base / "plain", options(initial));
  require(plain.final_state_digest == whole.final_state_digest, "MHD: the lightcone leaves the evolution unchanged");
  if (g_rank == 0) {
    requireOneShellPerStep(readManifest(whole_dir), whole.completed_steps, "MHD");
    const auto maps = readMaps(whole_dir);
    require(!maps[0].empty(), "MHD wrote the final maps");
    for (std::size_t i = 0; i < maps[0].size(); ++i) {
      require(maps[0][i] > 0.0 && maps[1][i] > 0.0 && maps[3][i] > 0.0, "MHD maps are positive");
    }
  }

  auto reject = options(initial);
  reject.global_step_test_reject_point = wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf;
  reject.global_step_test_reject_step = 1U;
  reject.global_step_test_reject_rank = size - 1;
  const auto retried = runner.run(base / "retried", reject);
  if (g_rank == 0) {
    requireOneShellPerStep(readManifest(base / "retried" / "run"), retried.completed_steps, "MHD retried");
    require(retried.completed_steps > whole.completed_steps, "MHD: the rejected step was retried");
    compareMaps(whole_dir, base / "retried" / "run", 1.0e-3, "MHD retried against unbroken");
  }

  auto stop = options(initial);
  stop.max_steps_override = 2U;
  const auto first = runner.run(base / "resumed", stop);
  const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  (void)runner.run(base / "resumed",
                   {.dt_time_code = dt, .write_outputs = true, .restart_state_override = &checkpoint});
  if (g_rank == 0) compareMaps(whole_dir, base / "resumed" / "run", 1.0e-12, "MHD resumed against unbroken");

  // Uniform gas at rest: a uniform field exerts no force, so the maps cannot
  // depend on its strength unless magnetic energy leaked into the temperature.
  // The strong field's energy, B^2/(2a), is about a tenth of the thermal
  // energy rho u = 9e11 (code units): a leak of one part in 1e7 of it would
  // show. It is not larger because the MHD step evolves total energy with a
  // second-order scheme, so the temperature carries a truncation error of about
  // (da/a)^3 / 2 = 5e-10 per step times the ratio of the two energies.
  constexpr double k_strong_b = 3.0e5;
  static_assert(0.5 * k_strong_b * k_strong_b / k_a_begin > 0.05 * 6.0e9 * 150.0);
  core::SimulationState rest = initial;
  for (std::size_t row = 0; row < rest.cells.size(); ++row) {
    const double mass = 6.0e9 * 0.125;  // 0.5 Mpc cells
    rest.cells.mass_code[row] = mass;
    rest.gas_cells.density_code[row] = 6.0e9;
    rest.gas_cells.velocity_x_peculiar[row] = 0.0;
    rest.gas_cells.velocity_y_peculiar[row] = 0.0;
    rest.gas_cells.pressure_code[row] = (2.0 / 3.0) * 6.0e9 * 150.0;
  }
  for (const auto& [name, b_x] : {std::pair<const char*, double>{"rest_weak", 1.0e-8}, {"rest_unit", 1.0}, {"rest_strong", k_strong_b}}) {
    (void)wf::ReferenceWorkflowRunner(
        core::loadFrozenConfigFromString(deck("run", size, 1, mhdSections(b_x)), name))
        .run(base / name, options(rest));
  }
  if (g_rank == 0) {
    // All four maps, between two fields far below the thermal energy.
    compareMaps(base / "rest_weak" / "run", base / "rest_unit" / "run", 1.0e-9,
                "MHD: maps independent of a weak force-free field");
    compareMaps(base / "rest_weak" / "run", base / "rest_strong" / "run", 1.0e-9,
                "MHD: maps independent of a force-free field", k_pixels * k_pixels, false);
    // kSZ is zero for gas at rest; what is left is round-off, so it is bounded
    // against the optical depth (v/c < 1e-15) and not compared with itself.
    for (const char* name : {"rest_weak", "rest_strong"}) {
      const auto maps = readMaps(base / name / "run");
      for (std::size_t i = 0; i < maps[2].size() && i < maps[1].size(); ++i) {
        require(std::abs(maps[2][i]) <= 1.0e-15 * maps[1][i], std::string(name) + ": gas at rest has no kSZ");
      }
    }
  }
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
    g_rank = mpi.worldRank();
    const int size = std::max(1, mpi.worldSize());
    const fs::path base = fs::temp_directory_path() / ("chui_lightcone_np" + std::to_string(size));
    if (mpi.isRoot()) fs::remove_all(base);
    (void)mpi.allreduceSumUint64(0U);
    try {
      recorderCases(mpi, base / "recorder");
      workflowCases(mpi, base / "workflow");
      mhdWorkflowCases(mpi, base / "mhd");
      healpixCases(mpi, base / "healpix");
      healpixWorkflowCases(mpi, base / "healpix_workflow");
    } catch (const std::exception& error) {
      std::cerr << "rank " << g_rank << " FAILED: " << error.what() << std::endl;
#if COSMOSIM_ENABLE_MPI
      MPI_Abort(MPI_COMM_WORLD, 1);
#endif
      return 1;
    }
    g_failures = static_cast<int>(mpi.allreduceSumUint64(static_cast<std::uint64_t>(g_failures)));
    if (mpi.isRoot() && g_failures == 0) fs::remove_all(base);
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
