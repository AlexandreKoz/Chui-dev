// Recursive AMR subcycling with a rank that holds no gas: the run must finish
// with every rank in the same collectives, refluxing across the ranks that do.
//
// "predictive": the same run with automatic regridding and the stellar-forecast
// refinement on, whose patch lookup every rank enters.
// "crowded": predictive, with more young stars than cells in one cell, so the
// forced-row list must hold each host cell once to stay within its admission.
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
// Fewer patches than ranks leaves ranks without gas: one patch (one level) on 2
// ranks, a coarse and a fine patch on 4.
std::uint32_t patchCount(int world_size) { return world_size == 2 ? 1U : 2U; }
constexpr double k_mass_tol = 1.0e-12;

std::string configText(const std::string& name, int world_size, bool predictive) {
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = periodic\ngravity_boundary = isolated_monopole\n\n"
       "[cosmology]\nbox_size_x = " << patchCount(world_size) * L << "\nbox_size_y = " << L << "\nbox_size_z = " << L
    << "\n\n[numerics]\namr_time_stepping = recursive_subcycling\ntime_begin_code = 0.0\ntime_end_code = 0.001\nmax_global_steps = 3\n"
       "hierarchical_max_rung = 0\nglobal_step_max_retries = 1\n"
       "treepm_pm_grid_nx = " << 16U * patchCount(world_size) << "\ntreepm_pm_grid_ny = 16\ntreepm_pm_grid_nz = 16\ntreepm_asmth_cells = 1.5\ntreepm_rcut_cells = 4.5\n"
       "treepm_enable_window_deconvolution = false\ntreepm_update_cadence_steps = 1\n"
       "treepm_allow_diagnostic_naive_dft = true\ngravity_softening = 0.00001 kpc\n"
       "amr_max_level = 1\namr_regrid_mode = "
    << (predictive ? "automatic\namr_predictive_feedback_age_years = 1.0e6" : "off") << "\n\n"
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
  const std::uint32_t patches = patchCount(world_size);
  state.resizeCells(patches == 1U ? 64U : 64U + 512U);
  state.resizePatches(patches);
  std::vector<co::GasCellIdentityRecord> ids;
  std::uint32_t row = 0;
  for (std::uint32_t p = 0; p < patches; ++p) {
    const std::uint32_t level = p % 2U;
    const std::uint32_t n = level == 0U ? 4U : 8U;
    const double dx = L / n;
    state.patches.patch_id[p] = 9101U + p;
    state.patches.parent_patch_id[p] = level == 0U ? 0U : 9100U + p;
    state.patches.level[p] = level;
    state.patches.first_cell[p] = row;
    state.patches.cell_count[p] = n * n * n;
    state.patches.owning_rank[p] = p;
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

// Young stars in the first cell of rank 0's patch, more than that rank has cells.
void addCrowdedStars(co::SimulationState& state) {
  constexpr std::size_t count = 700U;
  state.resizeParticles(count);
  state.star_particles.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    state.particles.position_x_comoving[i] = L / 8.0;
    state.particles.position_y_comoving[i] = L / 8.0;
    state.particles.position_z_comoving[i] = L / 8.0;
    state.particles.mass_code[i] = 1.0e-3;
    state.particle_sidecar.particle_id[i] = i + 1U;
    state.particle_sidecar.sfc_key[i] = i + 1U;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(co::ParticleSpecies::kStar);
    state.particle_sidecar.owning_rank[i] = 0U;
    state.star_particles.particle_index[i] = static_cast<std::uint32_t>(i);
    state.star_particles.formation_scale_factor[i] = 1.0;
    state.star_particles.birth_mass_code[i] = 1.0e-3;
    state.star_particles.birth_key[i] = i + 1U;
    state.star_particles.stellar_age_years_last[i] = 1.0e3;
  }
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kStar)] = count;
  state.rebuildSpeciesIndex();
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  try {
    CHUI_REQUIRE(world_size == 2 || world_size == 4);
    const bool crowded = argc > 1 && std::string(argv[1]) == "crowded";
    const bool predictive = crowded || (argc > 1 && std::string(argv[1]) == "predictive");
    const auto workspace = cosmosim::test_support::createMpiSharedWorkspace(
        crowded ? "amr_subcycling_empty_rank_crowded"
                : predictive ? "amr_subcycling_empty_rank_predictive" : "amr_subcycling_empty_rank");
    co::SimulationState initial = makeState(world_size);
    if (crowded) addCrowdedStars(initial);
    const wf::ReferenceWorkflowRunner runner(
        co::loadFrozenConfigFromString(configText("empty_rank", world_size, predictive), "empty_rank"));
    const auto report = runner.run(workspace.root() / "run",
                                   {.dt_time_code = k_dt, .write_outputs = true,
                                    .initial_state_override = &initial, .max_steps_override = 3U});
    const auto read = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
    CHUI_REQUIRE(read.integrator_state.step_index == 3U);
    CHUI_REQUIRE(read.state.pending_flux_registers.empty());
    // The case only means something if some rank really holds no gas.
    const std::uint64_t local_empty = read.state.cells.size() == 0U ? 1U : 0U;
    std::uint64_t empty_ranks = 0U;
    MPI_Allreduce(&local_empty, &empty_ranks, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    // The crowded case's particles move the gas during the startup decomposition.
    if (!crowded) CHUI_REQUIRE(empty_ranks == static_cast<std::uint64_t>(world_size) - patchCount(world_size));

    double expected = 0.0;
    for (std::size_t row = 0; row < initial.cells.size(); ++row) expected += initial.cells.mass_code[row];
    // Totals over all ranks, printed so runs on different rank counts can be compared.
    double total[3] = {0.0, 0.0, 0.0};
    for (std::size_t row = 0; row < read.state.cells.size(); ++row) {
      const double mass = read.state.cells.mass_code[row];
      total[0] += mass;
      total[1] += mass * read.state.gas_cells.velocity_x_peculiar[row];
      total[2] += mass * read.state.gas_cells.internal_energy_code[row];
    }
    MPI_Allreduce(MPI_IN_PLACE, total, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double mass_error = std::abs(total[0] - expected) / expected;
    if (rank == 0) {
      std::printf("np=%d gas mass error %.2e, totals mass %.15e momentum_x %.15e thermal %.15e\n", world_size,
                  mass_error, total[0], total[1], total[2]);
      std::fflush(stdout);
    }
    CHUI_REQUIRE(mass_error < k_mass_tol);
    MPI_Barrier(MPI_COMM_WORLD);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] %s\n", rank, error.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  MPI_Finalize();
  return 0;
}
