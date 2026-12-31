// A12: gas softening that follows the cell size (AREPO's way), used by both the
// gas gravity force and the gas gravity time-step limit.
//
// Three 0.001 kpc gas cells have r_cell = 0.001 (3/4pi)^(1/3) kpc. A run with the
// factor 2.5 and a 1e-6 kpc floor must equal a run with that softening fixed in the
// deck, and must differ from a run that keeps the floor.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numbers>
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

std::string configText(const std::string& name, double gas_softening_kpc, double cell_factor) {
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 1.0\nmax_global_steps = 2\n"
       "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "gravity_softening = 0.000001 kpc\ngravity_softening_gas = "
    << gas_softening_kpc << " kpc\n";
  if (cell_factor > 0.0) {
    s << "gravity_softening_gas_cell_factor = " << cell_factor << '\n';
  }
  s << "\n[physics]\nenable_star_formation = false\nenable_feedback = false\nenable_stellar_evolution = false\n"
       "\n[output]\nrun_name = "
    << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = 1\n"
       "omp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = false\n";
  return s.str();
}

co::SimulationState makeState() {
  co::SimulationState state;
  state.resizeCells(3);
  state.resizePatches(1);
  state.patches.patch_id[0] = 7001;
  state.patches.first_cell[0] = 0;
  state.patches.cell_count[0] = 3;
  state.patches.owning_rank[0] = 0;
  state.patches.extent_x_comoving[0] = 0.003;
  state.patches.extent_y_comoving[0] = 0.001;
  state.patches.extent_z_comoving[0] = 0.001;
  state.patches.cell_dim_x[0] = 3;
  state.patches.cell_dim_y[0] = 1;
  state.patches.cell_dim_z[0] = 1;
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::uint32_t row = 0; row < 3; ++row) {
    state.cells.center_x_comoving[row] = 0.0005 + 0.001 * row;
    state.cells.center_y_comoving[row] = 0.0005;
    state.cells.center_z_comoving[row] = 0.0005;
    state.cells.mass_code[row] = 1.0e6;
    state.cells.patch_index[row] = 0;
    state.gas_cells.gas_cell_id[row] = 8001U + row;
    state.gas_cells.density_code[row] = 1.0e15;
    state.gas_cells.pressure_code[row] = 1.0;
    state.gas_cells.internal_energy_code[row] = 1.0e-6;
    state.gas_cells.temperature_code[row] = 100.0;
    state.gas_cells.sound_speed_code[row] = 1.0e-6;
    ids.push_back({.gas_cell_id = 8001U + row, .parent_particle_id = std::nullopt,
                   .owning_patch_id = 7001, .local_cell_row = row});
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

cosmosim::io::RestartReadResult run(
    const std::filesystem::path& root, const std::string& name, double gas_softening_kpc, double factor) {
  const auto frozen = co::loadFrozenConfigFromString(configText(name, gas_softening_kpc, factor), name);
  const co::SimulationState initial = makeState();
  wf::ReferenceWorkflowOptions options;
  options.write_outputs = true;
  options.initial_state_override = &initial;
  const auto report = wf::ReferenceWorkflowRunner(frozen).run(root / name, options);
  return cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
}

bool near(double a, double b) { return std::abs(a - b) <= 1.0e-12 * std::max(std::abs(a), std::abs(b)); }

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  static_cast<void>(argc);
  static_cast<void>(argv);
#endif
  const auto workspace = cosmosim::test_support::TestTempWorkspace::createProcessLocal("gas_cell_softening");
  const std::filesystem::path root = workspace.root();
  const double cell_softening_kpc = 2.5 * 0.001 * std::cbrt(3.0 / (4.0 * std::numbers::pi_v<double>));

  const auto by_cell = run(root, "by_cell", 0.000001, 2.5);
  const auto fixed_equal = run(root, "fixed_equal", cell_softening_kpc, 0.0);
  const auto floor_only = run(root, "floor_only", 0.000001, 0.0);

  std::printf("time by_cell=%.17g fixed_equal=%.17g floor_only=%.17g\n",
              by_cell.integrator_state.current_time_code, fixed_equal.integrator_state.current_time_code,
              floor_only.integrator_state.current_time_code);
  for (std::size_t row = 0; row < 3; ++row) {
    std::printf("vx[%zu] by_cell=%.17g fixed_equal=%.17g floor_only=%.17g\n", row,
                by_cell.state.gas_cells.velocity_x_peculiar[row],
                fixed_equal.state.gas_cells.velocity_x_peculiar[row],
                floor_only.state.gas_cells.velocity_x_peculiar[row]);
  }
  std::fflush(stdout);
  // Cells wider than the TreePM envelope allows are capped at 0.20 r_s; without
  // the cap this run would be refused.
  const auto capped = run(root, "capped", 0.000001, 1.0e15);
  CHUI_REQUIRE(capped.integrator_state.step_index >= 1U);
  // Time-step limit and force both use the cell-size softening.
  CHUI_REQUIRE(near(by_cell.integrator_state.current_time_code, fixed_equal.integrator_state.current_time_code));
  // The middle cell's force cancels to near zero, so velocities are compared on
  // the scale of the outer cells.
  const double velocity_scale = std::abs(fixed_equal.state.gas_cells.velocity_x_peculiar[0]);
  for (std::size_t row = 0; row < 3; ++row) {
    CHUI_REQUIRE(std::abs(by_cell.state.gas_cells.velocity_x_peculiar[row] -
                          fixed_equal.state.gas_cells.velocity_x_peculiar[row]) <= 1.0e-12 * velocity_scale);
  }
  CHUI_REQUIRE(by_cell.integrator_state.current_time_code > floor_only.integrator_state.current_time_code);
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return 0;
}
