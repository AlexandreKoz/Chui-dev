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

co::SimulationState makeState() {
  constexpr std::uint32_t cells = k_n * k_n * k_n;
  const double dx = k_box / k_n;
  co::SimulationState state;
  state.resizeCells(cells);
  state.resizePatches(1);
  state.patches.patch_id[0] = 7001;
  state.patches.first_cell[0] = 0;
  state.patches.cell_count[0] = cells;
  state.patches.owning_rank[0] = 0;
  state.patches.extent_x_comoving[0] = k_box;
  state.patches.extent_y_comoving[0] = k_box;
  state.patches.extent_z_comoving[0] = k_box;
  state.patches.cell_dim_x[0] = k_n;
  state.patches.cell_dim_y[0] = k_n;
  state.patches.cell_dim_z[0] = k_n;
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::uint32_t row = 0; row < cells; ++row) {
    const double x = (row % k_n + 0.5) * dx;
    const double y = ((row / k_n) % k_n + 0.5) * dx;
    const double z = (row / (k_n * k_n) + 0.5) * dx;
    const double r2 = (x - 4.0) * (x - 4.0) + (y - 4.0) * (y - 4.0) + (z - 4.0) * (z - 4.0);
    const double density = 1.0e6 + 2.0e8 * std::exp(-r2 / (2.0 * 1.5 * 1.5));
    const double u = 5000.0;
    state.cells.center_x_comoving[row] = x;
    state.cells.center_y_comoving[row] = y;
    state.cells.center_z_comoving[row] = z;
    state.cells.mass_code[row] = density * dx * dx * dx;
    state.cells.patch_index[row] = 0;
    state.gas_cells.gas_cell_id[row] = 8001U + row;
    state.gas_cells.density_code[row] = density;
    state.gas_cells.internal_energy_code[row] = u;
    state.gas_cells.pressure_code[row] = (2.0 / 3.0) * density * u;
    state.gas_cells.temperature_code[row] = u;
    state.gas_cells.sound_speed_code[row] = std::sqrt((10.0 / 9.0) * u);
    ids.push_back({.gas_cell_id = 8001U + row, .parent_particle_id = std::nullopt,
                   .owning_patch_id = 7001, .local_cell_row = row});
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

// Relative energy drift |E(t) - E(0)| / |potential(0)|.
double drift(const std::filesystem::path& root, const std::string& name, const std::string& method,
             std::uint32_t steps, const std::string& numerics = "") {
  constexpr double t_end = 0.004;
  const auto frozen = co::loadFrozenConfigFromString(configText(name, method, steps, t_end, numerics), name);
  const co::SimulationState initial = makeState();
  wf::ReferenceWorkflowOptions options;
  options.write_outputs = true;
  options.initial_state_override = &initial;
  options.dt_time_code = t_end / steps;
  const auto report = wf::ReferenceWorkflowRunner(frozen).run(root / name, options);
  const auto read = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  CHUI_REQUIRE(read.integrator_state.step_index == steps);
  const Energy before = energyOf(initial);
  const Energy after = energyOf(read.state);
  const double value = std::abs(after.total() - before.total()) / std::abs(before.potential);
  std::printf("%s steps=%u drift=%.6e dE_th=%.4e dE_kin=%.4e dU=%.4e mass_change=%.3e\n", name.c_str(), steps,
              value, after.thermal - before.thermal, after.kinetic - before.kinetic,
              after.potential - before.potential, (after.mass - before.mass) / before.mass);
  std::fflush(stdout);
  return value;
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  static_cast<void>(argc);
  static_cast<void>(argv);
#endif
  const auto workspace = cosmosim::test_support::TestTempWorkspace::createProcessLocal("gas_gravity_work");
  const std::filesystem::path root = workspace.root();
  const double kick = drift(root, "velocity_kick", "velocity_kick", 40);
  const double flux = drift(root, "mass_flux", "mass_flux", 40);
  const double kick_half = drift(root, "velocity_kick_half", "velocity_kick", 80);
  const double flux_half = drift(root, "mass_flux_half", "mass_flux", 80);
  // Refined centre: coarse-fine faces, reflux and subcycled fine cells.
  // Refinement starts after step 1, so the energy reference stays the same.
  std::string refined =
      "amr_regrid_mode = automatic\namr_regrid_interval_steps = 1\namr_max_level = 1\n"
      "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = 6.0e7\namr_derefine_hysteresis = 0.01\n";
  const double kick_amr = drift(root, "velocity_kick_amr", "velocity_kick", 40, refined);
  const double flux_amr = drift(root, "mass_flux_amr", "mass_flux", 40, refined);
  refined += "amr_time_stepping = recursive_subcycling\n";
  const double kick_sub = drift(root, "velocity_kick_sub", "velocity_kick", 40, refined);
  const double flux_sub = drift(root, "mass_flux_sub", "mass_flux", 40, refined);
  std::printf("ratio %.3f half-step ratio %.3f\n", flux / kick, flux_half / kick_half);
  std::printf("amr ratio %.3f subcycled ratio %.3f\n", flux_amr / kick_amr, flux_sub / kick_sub);
  std::fflush(stdout);
  CHUI_REQUIRE(flux < 0.5 * kick);
  CHUI_REQUIRE(flux_half < 0.5 * kick_half);
  CHUI_REQUIRE(flux_amr < 0.5 * kick_amr);
  CHUI_REQUIRE(flux_sub < 0.5 * kick_sub);
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return 0;
}
