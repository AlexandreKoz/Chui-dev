// A12: gravity work on gas from the mass flux of the gas update
// (numerics.gas_gravity_work = mass_flux, Springel 2010 eq. 94).
//
// A warm, self-gravitating gas blob collapses on a uniform 8^3 patch. The total
// energy (thermal + kinetic + Plummer potential summed over cell pairs) must
// drift less than with the velocity kick alone. No expansion, no sources.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/test_require.hpp"
#include "../support/test_temp_workspace.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace {

namespace co = cosmosim::core;
namespace wf = cosmosim::workflows;

constexpr std::uint32_t k_n = 8U;
constexpr double k_box = 8.0;            // kpc
constexpr double k_softening = 0.1;      // kpc
constexpr double k_g = 4.3009172706e-6;  // kpc (km/s)^2 / Msun

std::string configText(const std::string& name, const std::string& method, std::uint32_t steps, double t_end,
                       const std::string& numerics) {
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[cosmology]\nbox_size_x = "
    << k_box << "\nbox_size_y = " << k_box << "\nbox_size_z = " << k_box
    << "\n\n[numerics]\ntime_begin_code = 0.0\ntime_end_code = " << t_end << "\nmax_global_steps = " << steps
    << "\nhierarchical_max_rung = 0\ntreepm_pm_grid = 16\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "gravity_softening = "
    << k_softening << " kpc\n" << numerics;
  if (!method.empty()) s << "gas_gravity_work = " << method << '\n';
  s << "\n[physics]\nenable_star_formation = false\nenable_feedback = false\nenable_stellar_evolution = false\nenable_cooling = false\n"
       "\n[output]\nrun_name = "
    << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = " << steps << "\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = 1\n"
       "omp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = false\n";
  return s.str();
}

// p^3 root patches of (8/p)^3 cells each. The blob sits at `centre` on each axis.
co::SimulationState makeState(std::uint32_t p, double centre) {
  const std::uint32_t n = k_n / p;
  const std::uint32_t cells = n * n * n;
  const double dx = k_box / k_n;
  co::SimulationState state;
  state.resizeCells(p * p * p * cells);
  state.resizePatches(p * p * p);
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::uint32_t k = 0; k < p * p * p; ++k) {
    const std::array<std::uint32_t, 3> at{k % p, (k / p) % p, k / (p * p)};
    state.patches.patch_id[k] = 7001U + k;
    state.patches.first_cell[k] = k * cells;
    state.patches.cell_count[k] = cells;
    state.patches.owning_rank[k] = 0;
    state.patches.origin_x_comoving[k] = at[0] * n * dx;
    state.patches.origin_y_comoving[k] = at[1] * n * dx;
    state.patches.origin_z_comoving[k] = at[2] * n * dx;
    state.patches.extent_x_comoving[k] = n * dx;
    state.patches.extent_y_comoving[k] = n * dx;
    state.patches.extent_z_comoving[k] = n * dx;
    state.patches.cell_dim_x[k] = static_cast<std::uint16_t>(n);
    state.patches.cell_dim_y[k] = static_cast<std::uint16_t>(n);
    state.patches.cell_dim_z[k] = static_cast<std::uint16_t>(n);
    for (std::uint32_t c = 0; c < cells; ++c) {
      const std::uint32_t row = k * cells + c;
      const double x = state.patches.origin_x_comoving[k] + (c % n + 0.5) * dx;
      const double y = state.patches.origin_y_comoving[k] + ((c / n) % n + 0.5) * dx;
      const double z = state.patches.origin_z_comoving[k] + (c / (n * n) + 0.5) * dx;
      const double r2 = (x - centre) * (x - centre) + (y - centre) * (y - centre) + (z - centre) * (z - centre);
      const double density = 1.0e6 + 2.0e8 * std::exp(-r2 / (2.0 * 1.2 * 1.2));
      const double u = 5000.0;
      state.cells.center_x_comoving[row] = x;
      state.cells.center_y_comoving[row] = y;
      state.cells.center_z_comoving[row] = z;
      state.cells.mass_code[row] = density * dx * dx * dx;
      state.cells.patch_index[row] = k;
      state.gas_cells.gas_cell_id[row] = 8001U + row;
      state.gas_cells.density_code[row] = density;
      state.gas_cells.internal_energy_code[row] = u;
      state.gas_cells.pressure_code[row] = (2.0 / 3.0) * density * u;
      state.gas_cells.temperature_code[row] = u;
      state.gas_cells.sound_speed_code[row] = std::sqrt((10.0 / 9.0) * u);
      ids.push_back({.gas_cell_id = 8001U + row, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 7001U + k, .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

struct Energy {
  double thermal = 0.0;
  double kinetic = 0.0;
  double potential = 0.0;
  double mass = 0.0;
  [[nodiscard]] double total() const { return thermal + kinetic + potential; }
};

Energy energyOf(const co::SimulationState& state) {
  Energy e;
  // Leaf cells only: covered coarse cells duplicate their children's mass.
  std::vector<std::uint64_t> parents;
  for (std::size_t p = 0; p < state.patches.size(); ++p) parents.push_back(state.patches.parent_patch_id[p]);
  std::vector<std::size_t> leaf;
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    const std::uint64_t id = state.patches.patch_id[state.cells.patch_index[row]];
    if (std::find(parents.begin(), parents.end(), id) == parents.end()) leaf.push_back(row);
  }
  const std::size_t n = leaf.size();
  for (std::size_t a = 0; a < n; ++a) {
    const std::size_t i = leaf[a];
    const double m = state.cells.mass_code[i];
    const double vx = state.gas_cells.velocity_x_peculiar[i];
    const double vy = state.gas_cells.velocity_y_peculiar[i];
    const double vz = state.gas_cells.velocity_z_peculiar[i];
    e.mass += m;
    e.thermal += m * state.gas_cells.internal_energy_code[i];
    e.kinetic += 0.5 * m * (vx * vx + vy * vy + vz * vz);
    for (std::size_t b = a + 1U; b < n; ++b) {
      const std::size_t j = leaf[b];
      const double dx = state.cells.center_x_comoving[i] - state.cells.center_x_comoving[j];
      const double dy = state.cells.center_y_comoving[i] - state.cells.center_y_comoving[j];
      const double dz = state.cells.center_z_comoving[i] - state.cells.center_z_comoving[j];
      e.potential -= k_g * m * state.cells.mass_code[j] /
          std::sqrt(dx * dx + dy * dy + dz * dz + k_softening * k_softening);
    }
  }
  return e;
}

cosmosim::io::RestartReadResult runTo(
    const std::filesystem::path& root, const std::string& name, const std::string& method, std::uint32_t steps,
    double dt, const std::string& numerics, const co::SimulationState& initial) {
  const auto frozen = co::loadFrozenConfigFromString(
      configText(name, method, steps, dt * steps, numerics), name);
  wf::ReferenceWorkflowOptions options;
  options.write_outputs = true;
  options.initial_state_override = &initial;
  options.dt_time_code = dt;
  const auto report = wf::ReferenceWorkflowRunner(frozen).run(root / name, options);
  auto read = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  CHUI_REQUIRE(read.integrator_state.step_index == steps);
  return read;
}

// Relative energy drift |E(end) - E(reference)| / |potential|. With refinement the
// reference is the state after the first regrid (step 2), because splitting a
// cell changes the discrete potential energy by itself.
double drift(const std::filesystem::path& root, const std::string& name, const std::string& method,
             std::uint32_t steps, const std::string& numerics = "") {
  constexpr double t_end = 0.004;
  const bool refined = !numerics.empty();
  const co::SimulationState initial = refined ? makeState(4U, 4.0) : makeState(1U, 4.0);
  const double dt = t_end / steps;
  const Energy before = refined
      ? energyOf(runTo(root, name + "_reference", method, 2U, dt, numerics, initial).state)
      : energyOf(initial);
  const auto read = runTo(root, name, method, steps, dt, numerics, initial);
  const Energy after = energyOf(read.state);
  const double value = std::abs(after.total() - before.total()) / std::abs(before.potential);
  std::printf("%s steps=%u cells=%zu patches=%zu drift=%.6e dE_th=%.4e dE_kin=%.4e dU=%.4e mass_change=%.3e\n",
              name.c_str(), steps, read.state.cells.size(), read.state.patches.size(), value,
              after.thermal - before.thermal, after.kinetic - before.kinetic,
              after.potential - before.potential, (after.mass - before.mass) / before.mass);
  std::fflush(stdout);
  return value;
}

// A run stopped half way and resumed from its checkpoint ends in the same gas
// state: the ledger is rebuilt by the first half kick after the restart.
void checkRestart(const std::filesystem::path& root, const std::string& numerics) {
  constexpr std::uint32_t steps = 20;
  constexpr double dt = 0.004 / 40;
  const co::SimulationState initial = makeState(4U, 4.0);
  const auto whole = runTo(root, "restart_whole", "mass_flux", steps, dt, numerics, initial);
  std::string text = configText("restart_split", "mass_flux", steps, dt * steps, numerics);
  const std::string interval = "snapshot_interval_steps = " + std::to_string(steps) + "\n";
  text.replace(text.find(interval), interval.size(),
               "snapshot_interval_steps = " + std::to_string(steps / 2) + "\n");
  const auto frozen = co::loadFrozenConfigFromString(text, "restart_split");
  const wf::ReferenceWorkflowRunner runner(frozen);
  const auto first = runner.run(root / "restart_split_first",
                                {.dt_time_code = dt, .write_outputs = true,
                                 .initial_state_override = &initial, .max_steps_override = steps / 2});
  const auto middle = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  CHUI_REQUIRE(middle.integrator_state.step_index == steps / 2);
  const auto second = runner.run(root / "restart_split_second",
                                 {.dt_time_code = dt, .write_outputs = true,
                                  .restart_state_override = &middle, .max_steps_override = steps / 2});
  const auto end = cosmosim::io::readRestartCheckpointHdf5(second.restart_path);
  CHUI_REQUIRE(end.integrator_state.step_index == steps);
  CHUI_REQUIRE(end.state.cells.size() == whole.state.cells.size());
  double worst = 0.0;
  for (std::size_t row = 0; row < end.state.cells.size(); ++row) {
    const double u = whole.state.gas_cells.internal_energy_code[row];
    worst = std::max(worst, std::abs(end.state.gas_cells.internal_energy_code[row] - u) / u);
  }
  std::printf("restart: cells=%zu max relative internal-energy difference %.3e\n", end.state.cells.size(), worst);
  std::fflush(stdout);
  CHUI_REQUIRE(worst == 0.0);
}

// Combinations that are not built or tested are refused at load.
void checkRefusals() {
  const std::array<std::pair<const char*, const char*>, 2> cases{
      {{"mpi_ranks_expected = 1\n", "mpi_ranks_expected = 2\n"}, {"[physics]\n", "[mhd]\nenabled = true\n\n[physics]\n"}}};
  for (const auto& [from, to] : cases) {
    std::string text = configText("refused", "mass_flux", 1, 1.0e-4, "");
    const std::size_t at = text.find(from);
    CHUI_REQUIRE(at != std::string::npos);
    text.replace(at, std::string_view(from).size(), to);
    bool refused = false;
    try {
      static_cast<void>(co::loadFrozenConfigFromString(text, "refused"));
    } catch (const co::ConfigError& error) {
      std::printf("refused with: %s\n", error.what());
      std::fflush(stdout);
      refused = std::string(error.what()).find("mass_flux") != std::string::npos;
    }
    CHUI_REQUIRE(refused);
  }
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  static_cast<void>(argc);
  static_cast<void>(argv);
#endif
  checkRefusals();
  const auto workspace = cosmosim::test_support::TestTempWorkspace::createProcessLocal("gas_gravity_work");
  const std::filesystem::path root = workspace.root();
  const double kick = drift(root, "velocity_kick", "velocity_kick", 40);
  const double flux = drift(root, "mass_flux", "mass_flux", 40);
  const double kick_half = drift(root, "velocity_kick_half", "velocity_kick", 80);
  const double flux_half = drift(root, "mass_flux_half", "mass_flux", 80);
  // Refined centre: coarse-fine faces, reflux and subcycled fine cells.
  // Refinement starts after step 1, so the energy reference stays the same.
  std::string refined =
      "amr_regrid_mode = automatic\namr_regrid_interval_steps = 2\namr_max_level = 1\n"
      "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = 1.0e8\namr_derefine_hysteresis = 0.01\n";
  const double kick_amr = drift(root, "velocity_kick_amr", "velocity_kick", 40, refined);
  const double flux_amr = drift(root, "mass_flux_amr", "mass_flux", 40, refined);
  refined += "amr_time_stepping = recursive_subcycling\n";
  const double kick_sub = drift(root, "velocity_kick_sub", "velocity_kick", 40, refined);
  const double flux_sub = drift(root, "mass_flux_sub", "mass_flux", 40, refined);
  checkRestart(root, refined);
  std::printf("ratio %.3f half-step ratio %.3f\n", flux / kick, flux_half / kick_half);
  std::printf("amr ratio %.3f subcycled ratio %.3f\n", flux_amr / kick_amr, flux_sub / kick_sub);
  std::fflush(stdout);
  CHUI_REQUIRE(flux < 0.5 * kick);
  CHUI_REQUIRE(flux_half < 0.5 * kick_half);
  CHUI_REQUIRE(flux_amr < 0.2 * kick_amr);  // 0.43 without the reflux moment, 0.10 with it
  CHUI_REQUIRE(flux_sub < 0.2 * kick_sub);
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return 0;
}
