// Order B18: a run resumed from a checkpoint in which one rank holds only dark
// matter must still be able to move gas to that rank. The restart reader
// compacted that rank's particle metadata on its own, although the compact
// dark-matter representation holds only for a run with no gas on any rank.
#include <mpi.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <sstream>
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
constexpr double L = 0.001;
constexpr double k_dt = 1.0e-10;
constexpr std::uint64_t k_steps = 8U;
constexpr std::size_t k_particles = 32U;

std::string configText(int world_size) {
  std::ostringstream s;
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[cosmology]\nbox_size_x = 0.001\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.0000001\nmax_global_steps = 8\n"
       "hierarchical_max_rung = 0\ntreepm_pm_grid_nx = 16\ntreepm_pm_grid_ny = 16\n"
       "treepm_pm_grid_nz = 16\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "gravity_softening = 0.00001 kpc\n\n[physics]\nenable_star_formation = false\n"
       "enable_stellar_evolution = false\nenable_feedback = false\nenable_black_hole_agn = false\n"
       "enable_tracers = false\nenable_cooling = false\n\n[output]\n";
  if (world_size > 1) s << cosmosim::test_support::k_multirank_snapshot_layout;
  s << "run_name = gasfree_restart\noutput_directory = out\noutput_stem = snapshot\n"
       "restart_stem = restart\nsnapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\n"
       "mpi_ranks_expected = " << world_size
    << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = " << "true\n"
       "decomposition_rebalance_imbalance_trigger = 1.0\n";
  return s.str();
}

// Slabs of light, nearly pressureless gas, all on rank 0 at first. With this
// many small patches the balancer empties a rank of gas and later gives it some.
void addGas(co::SimulationState& state) {
  constexpr std::uint32_t n = 2U, per = n * n * n;
  const std::uint32_t patches = 16U;
  state.resizeCells(per * patches);
  state.resizePatches(patches);
  std::vector<co::GasCellIdentityRecord> ids;
  const double half = L / 2.0;
  for (std::uint32_t p = 0; p < patches; ++p) {
    state.patches.patch_id[p] = 9101U + p;
    state.patches.first_cell[p] = p * per;
    state.patches.cell_count[p] = per;
    state.patches.owning_rank[p] = 0U;
    const double w = L / patches, ox = p * w, oy = 0.0, oz = 0.0;
    state.patches.origin_x_comoving[p] = ox;
    state.patches.origin_y_comoving[p] = oy;
    state.patches.origin_z_comoving[p] = oz;
    state.patches.extent_x_comoving[p] = w;
    state.patches.extent_y_comoving[p] = L;
    state.patches.extent_z_comoving[p] = L;
    state.patches.cell_dim_x[p] = n;
    state.patches.cell_dim_y[p] = n;
    state.patches.cell_dim_z[p] = n;
    const double dx = w / n, dy = L / n;
    for (std::uint32_t c = 0; c < per; ++c) {
      const std::uint32_t r = p * per + c;
      state.cells.center_x_comoving[r] = ox + (c % n + 0.5) * dx;
      state.cells.center_y_comoving[r] = oy + ((c / n) % n + 0.5) * dy;
      state.cells.center_z_comoving[r] = oz + (c / (n * n) + 0.5) * dy;
      state.cells.mass_code[r] = 1.0e15 * dx * dy * dy;
      state.cells.patch_index[r] = p;
      state.gas_cells.gas_cell_id[r] = 9301U + r;
      state.gas_cells.density_code[r] = 1.0e15;
      state.gas_cells.pressure_code[r] = 1.0e3;
      state.gas_cells.internal_energy_code[r] = 1.0e-3;
      state.gas_cells.temperature_code[r] = 100.0;
      state.gas_cells.sound_speed_code[r] = 1.0e-3;
      ids.push_back({.gas_cell_id = 9301U + r, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 9101U + p, .local_cell_row = r});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
}

// Every rank builds the same global state; the workflow keeps the rows it owns.
co::SimulationState makeState() {
  co::SimulationState state;
  state.resizeParticles(k_particles);
  std::uint64_t seed = 1U;
  const auto uniform = [&seed]() {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(seed >> 11U) * 0x1.0p-53;
  };
  for (std::size_t i = 0; i < k_particles; ++i) {
    state.particles.position_x_comoving[i] = (0.1 + 0.8 * uniform()) * L;
    state.particles.position_y_comoving[i] = (0.1 + 0.8 * uniform()) * L;
    state.particles.position_z_comoving[i] = (0.1 + 0.8 * uniform()) * L;
    state.particles.mass_code[i] = 1.0e6;
    state.particle_sidecar.particle_id[i] = i + 1U;
    state.particle_sidecar.sfc_key[i] = i + 1U;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(co::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[i] = 0U;
  }
  addGas(state);
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kDarkMatter)] = k_particles;
  state.rebuildSpeciesIndex();
  return state;
}

std::filesystem::path checkpointPath(const std::filesystem::path& last, std::uint64_t step) {
  std::string name = last.filename().string();
  const std::size_t digit = name.find("restart_") + 8U;
  name.replace(digit, 3U, "00" + std::to_string(step));
  return last.parent_path() / name;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  {
    auto workspace = cosmosim::test_support::createMpiSharedWorkspace("restart_gasfree_rank");
    const auto frozen = co::loadFrozenConfigFromString(configText(world_size), "gasfree_restart");
    cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
    const co::SimulationState initial = makeState();
    const auto report = runner.run(workspace.path("direct"), cosmosim::workflows::ReferenceWorkflowOptions{
        .dt_time_code = k_dt, .write_outputs = true, .initial_state_override = &initial,
        .max_steps_override = k_steps});

    // The first checkpoint in which this or another rank holds no gas.
    std::uint64_t from = 0U;
    cosmosim::io::RestartReadResult checkpoint;
    for (std::uint64_t step = 1U; step < k_steps && from == 0U; ++step) {
      checkpoint = cosmosim::io::readRestartCheckpointHdf5(checkpointPath(report.restart_path, step));
      unsigned long long fewest = checkpoint.state.cells.size();
      MPI_Allreduce(MPI_IN_PLACE, &fewest, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
      if (fewest == 0U) from = step;
    }
    CHUI_REQUIRE(from != 0U);
    const bool was_gas_free = checkpoint.state.cells.size() == 0U;

    const auto resumed_report = runner.run(workspace.path("resumed"),
        cosmosim::workflows::ReferenceWorkflowOptions{.dt_time_code = k_dt, .write_outputs = true,
            .restart_state_override = &checkpoint, .max_steps_override = k_steps - from});
    const auto resumed = cosmosim::io::readRestartCheckpointHdf5(resumed_report.restart_path);
    CHUI_REQUIRE(resumed.integrator_state.step_index == k_steps);
    // The resumed run really did give the gas-free rank some gas.
    int received = was_gas_free && resumed.state.cells.size() > 0U ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &received, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    CHUI_REQUIRE(received == 1);
    unsigned long long cells = resumed.state.cells.size();
    MPI_Allreduce(MPI_IN_PLACE, &cells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    CHUI_REQUIRE(cells == 128U);
    MPI_Barrier(MPI_COMM_WORLD);
  }
  MPI_Finalize();
  return 0;
}
