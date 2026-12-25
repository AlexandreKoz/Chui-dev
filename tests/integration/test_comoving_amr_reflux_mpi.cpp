// Whole workflow steps on a static two-level grid at a != 1. Four patches in a
// periodic row alternate coarse and fine, so on 2 and 4 ranks every coarse/fine
// face has its two sides on different ranks.
//
// "conserve": gas and metal mass stay at their initial totals to round-off.
// "retry": a step rejected on one rank and retried at half the interval equals
// a clean run at that interval.
#include <mpi.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/mpi_test_workspace.hpp"
#include "../support/multirank_snapshot_layout.hpp"
#include "../support/test_require.hpp"

namespace {

namespace co = cosmosim::core;
namespace wf = cosmosim::workflows;

constexpr double L = 0.001;
constexpr double k_dt = 1.0e-6;
constexpr std::uint32_t k_patches = 4U;
constexpr double k_roundoff_tol = 1.0e-12;

std::string configText(const std::string& name, int world_size, double a_begin) {
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = comoving\n\n[mode]\nmode = zoom_in\nic_file = generated\n"
       "zoom_high_res_region = false\n\n"
       "[cosmology]\nbox_size_x = " << k_patches * L << "\nbox_size_y = " << L << "\nbox_size_z = " << L
    << "\n\n[numerics]\na_begin = " << a_begin
    << "\ntime_begin_code = 0.0\ntime_end_code = 0.001\nmax_global_steps = 3\n"
       "hierarchical_max_rung = 0\nglobal_step_max_retries = 1\n"
       "treepm_pm_grid_nx = 64\ntreepm_pm_grid_ny = 16\ntreepm_pm_grid_nz = 16\ntreepm_asmth_cells = 1.5\ntreepm_rcut_cells = 4.5\n"
       "treepm_enable_window_deconvolution = false\ntreepm_update_cadence_steps = 1\n"
       "treepm_allow_diagnostic_naive_dft = true\ngravity_softening = 0.00001 kpc\n"
       "amr_regrid_mode = off\namr_max_level = 1\n\n"
       "[physics]\nenable_star_formation = false\nenable_stellar_evolution = false\nenable_feedback = false\n"
       "enable_black_hole_agn = false\nenable_tracers = false\nenable_cooling = false\n\n[output]\n";
  if (world_size > 1) s << cosmosim::test_support::k_multirank_snapshot_layout;
  s << "run_name = " << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = "
    << world_size
    << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = false\n";
  return s.str();
}

// Even patches are level 0 (4^3 cells), odd patches level 1 (8^3 cells).
co::SimulationState makeState(int world_size) {
  co::SimulationState state;
  state.resizeCells(2U * (64U + 512U));
  state.resizePatches(k_patches);
  std::vector<co::GasCellIdentityRecord> ids;
  std::uint32_t row = 0;
  for (std::uint32_t p = 0; p < k_patches; ++p) {
    const std::uint32_t level = p % 2U;
    const std::uint32_t n = level == 0U ? 4U : 8U;
    const double dx = L / n;
    state.patches.patch_id[p] = 9101U + p;
    state.patches.parent_patch_id[p] = level == 0U ? 0U : 9100U + p;
    state.patches.level[p] = level;
    state.patches.first_cell[p] = row;
    state.patches.cell_count[p] = n * n * n;
    state.patches.owning_rank[p] = p % static_cast<std::uint32_t>(world_size);
    state.patches.origin_x_comoving[p] = p * L;
    state.patches.extent_x_comoving[p] = L;
    state.patches.extent_y_comoving[p] = L;
    state.patches.extent_z_comoving[p] = L;
    state.patches.cell_dim_x[p] = static_cast<std::uint16_t>(n);
    state.patches.cell_dim_y[p] = static_cast<std::uint16_t>(n);
    state.patches.cell_dim_z[p] = static_cast<std::uint16_t>(n);
    for (std::uint32_t c = 0; c < n * n * n; ++c, ++row) {
      const double x = p * L + (c % n + 0.5) * dx;
      const double y = ((c / n) % n + 0.5) * dx;
      const double z = (c / (n * n) + 0.5) * dx;
      const double phase = 2.0 * 3.14159265358979323846 / L;
      const double density = 1.0e8 * (1.0 + 0.3 * std::sin(phase * (0.25 * x + y)) + 0.2 * std::cos(phase * z));
      state.cells.center_x_comoving[row] = x;
      state.cells.center_y_comoving[row] = y;
      state.cells.center_z_comoving[row] = z;
      state.cells.mass_code[row] = density * dx * dx * dx;
      state.cells.patch_index[row] = p;
      state.gas_cells.gas_cell_id[row] = 9301U + row;
      state.gas_cells.density_code[row] = density;
      state.gas_cells.internal_energy_code[row] = 1.0;
      state.gas_cells.pressure_code[row] = (2.0 / 3.0) * density;
      state.gas_cells.temperature_code[row] = 100.0;
      state.gas_cells.sound_speed_code[row] = std::sqrt(10.0 / 9.0);
      state.gas_cells.velocity_x_peculiar[row] = 1.0 + 0.3 * std::sin(phase * (0.25 * x));
      state.gas_cells.velocity_y_peculiar[row] = 0.2 * std::cos(phase * y);
      state.gas_cells.metal_mass_code[row] = (0.02 + 0.01 * std::cos(phase * y)) * state.cells.mass_code[row];
      ids.push_back({.gas_cell_id = 9301U + row, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 9101U + p, .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

struct Masses {
  double gas = 0.0;
  double metal = 0.0;
};

Masses totalMasses(const co::SimulationState& state) {
  Masses total;
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    total.gas += state.cells.mass_code[row];
    total.metal += state.gas_cells.metal_mass_code[row];
  }
  return total;
}

void requireSame(const cosmosim::io::RestartReadResult& a, const cosmosim::io::RestartReadResult& b) {
  const auto same = [](const auto& x, const auto& y) {
    CHUI_REQUIRE(x.size() == y.size());
    for (std::size_t i = 0; i < x.size(); ++i) CHUI_REQUIRE(x[i] == y[i]);
  };
  CHUI_REQUIRE(a.integrator_state.step_index == b.integrator_state.step_index);
  CHUI_REQUIRE(a.integrator_state.current_time_code == b.integrator_state.current_time_code);
  CHUI_REQUIRE(a.integrator_state.current_scale_factor == b.integrator_state.current_scale_factor);
  same(a.state.cells.mass_code, b.state.cells.mass_code);
  same(a.state.gas_cells.gas_cell_id, b.state.gas_cells.gas_cell_id);
  same(a.state.gas_cells.density_code, b.state.gas_cells.density_code);
  same(a.state.gas_cells.internal_energy_code, b.state.gas_cells.internal_energy_code);
  same(a.state.gas_cells.velocity_x_peculiar, b.state.gas_cells.velocity_x_peculiar);
  same(a.state.gas_cells.velocity_y_peculiar, b.state.gas_cells.velocity_y_peculiar);
  same(a.state.gas_cells.velocity_z_peculiar, b.state.gas_cells.velocity_z_peculiar);
  same(a.state.gas_cells.metal_mass_code, b.state.gas_cells.metal_mass_code);
  CHUI_REQUIRE(a.state.pending_flux_registers.empty() && b.state.pending_flux_registers.empty());
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  try {
    const std::string mode = argc > 1 ? argv[1] : "conserve";
    const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("comoving_amr_reflux_" + mode);
    const std::filesystem::path root = workspace.root();
    const co::SimulationState initial = makeState(world_size);
    const Masses expected = totalMasses(initial);
    for (const double a_begin : {0.5, 0.1}) {
      const std::string tag = mode + (a_begin > 0.2 ? "_a05" : "_a01");
      const wf::ReferenceWorkflowRunner runner(
          co::loadFrozenConfigFromString(configText(tag, world_size, a_begin), tag));
      if (mode == "conserve") {
        const auto report = runner.run(root / tag, {.dt_time_code = k_dt, .write_outputs = true,
                                                    .initial_state_override = &initial, .max_steps_override = 3U});
        const auto read = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
        CHUI_REQUIRE(read.integrator_state.step_index == 3U);
        CHUI_REQUIRE(read.integrator_state.current_scale_factor < 0.9);
        const Masses local = totalMasses(read.state);
        double total[2] = {local.gas, local.metal};
        MPI_Allreduce(MPI_IN_PLACE, total, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double gas_error = std::abs(total[0] - expected.gas) / expected.gas;
        const double metal_error = std::abs(total[1] - expected.metal) / expected.metal;
        if (rank == 0) {
          std::printf("np=%d a=%.2f relative error: gas mass %.2e, metal mass %.2e\n", world_size, a_begin,
                      gas_error, metal_error);
          std::fflush(stdout);
        }
        CHUI_REQUIRE(gas_error < k_roundoff_tol);
        CHUI_REQUIRE(metal_error < k_roundoff_tol);
      } else {
        CHUI_REQUIRE(mode == "retry");
        const auto clean = runner.run(root / (tag + "_clean"),
                                      {.dt_time_code = 0.5 * k_dt, .write_outputs = true,
                                       .initial_state_override = &initial, .max_steps_override = 1U});
        const auto clean_read = cosmosim::io::readRestartCheckpointHdf5(clean.restart_path);
        for (const auto point : {wf::GlobalStepTestRejectPoint::kAfterHydro,
                                 wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf}) {
          const std::string name = tag + (point == wf::GlobalStepTestRejectPoint::kAfterHydro ? "_hydro" : "_source");
          const auto retried = runner.run(
              root / name, {.dt_time_code = k_dt, .write_outputs = true, .initial_state_override = &initial,
                            .max_steps_override = 1U, .global_step_test_reject_point = point,
                            .global_step_test_reject_step = 0U,
                            .global_step_test_reject_rank = world_size - 1});
          requireSame(cosmosim::io::readRestartCheckpointHdf5(retried.restart_path), clean_read);
          if (rank == 0) {
            std::printf("np=%d a=%.2f %s: retried step equals the clean half step\n", world_size, a_begin,
                        name.c_str());
            std::fflush(stdout);
          }
        }
      }
    }
    MPI_Barrier(MPI_COMM_WORLD);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] %s\n", rank, error.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  MPI_Finalize();
  return 0;
}
