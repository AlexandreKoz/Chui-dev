// Order B19: particle migration in a run with only dark matter moves rows
// between ranks but changes no gravity source, so the long-range PM field stays
// reusable. The run must finish and refresh that field as often as a run that
// never migrates.
#include <mpi.h>

#include <cstdint>
#include <set>
#include <sstream>
#include <string>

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
constexpr std::uint64_t k_steps = 4U;
constexpr std::size_t k_particles = 256U;

std::string configText(int world_size, bool rebalance) {
  std::ostringstream s;
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[cosmology]\nbox_size_x = 0.001\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.00000001\nmax_global_steps = 4\n"
       "hierarchical_max_rung = 0\ntreepm_pm_grid_nx = 16\ntreepm_pm_grid_ny = 16\n"
       "treepm_pm_grid_nz = 16\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "gravity_softening = 0.00001 kpc\n\n[physics]\nenable_star_formation = false\n"
       "enable_stellar_evolution = false\nenable_feedback = false\nenable_black_hole_agn = false\n"
       "enable_tracers = false\nenable_cooling = false\n\n[output]\n";
  if (world_size > 1) s << cosmosim::test_support::k_multirank_snapshot_layout;
  s << "run_name = dmo_migration\noutput_directory = out\noutput_stem = snapshot\n"
       "restart_stem = restart\nsnapshot_interval_steps = 4\nwrite_restarts = true\n\n[parallel]\n"
       "mpi_ranks_expected = " << world_size
    << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = " << (rebalance ? "true" : "false") << "\n"
       "decomposition_rebalance_imbalance_trigger = 1.0\n";
  return s.str();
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
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kDarkMatter)] = k_particles;
  state.rebuildSpeciesIndex();
  return state;
}

struct RunResult {
  cosmosim::io::RestartReadResult checkpoint;
  std::uint64_t field_version = 0U;
};

RunResult runOnce(const std::filesystem::path& directory, int world_size, bool rebalance) {
  const auto frozen = co::loadFrozenConfigFromString(configText(world_size, rebalance), "dmo_migration");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const co::SimulationState initial = makeState();
  const auto report = runner.run(directory, cosmosim::workflows::ReferenceWorkflowOptions{
      .dt_time_code = k_dt, .write_outputs = true, .initial_state_override = &initial,
      .max_steps_override = k_steps});
  RunResult result;
  result.checkpoint = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  result.field_version = result.checkpoint.integrator_state.pm_sync_state.fieldVersion();
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int world_size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  {
    auto workspace = cosmosim::test_support::createMpiSharedWorkspace("dmo_migration_pm_reuse");
    const RunResult still = runOnce(workspace.path("still"), world_size, false);
    const RunResult moved = runOnce(workspace.path("moved"), world_size, true);

    CHUI_REQUIRE(moved.checkpoint.integrator_state.step_index == k_steps);
    CHUI_REQUIRE(moved.field_version == still.field_version);

    // The rebalanced run really did move particles, and lost or copied none.
    unsigned long long local = moved.checkpoint.state.particles.size();
    unsigned long long still_local = still.checkpoint.state.particles.size();
    unsigned long long changed = local != still_local ? 1ULL : 0ULL;
    MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    CHUI_REQUIRE(changed == 1ULL);
    unsigned long long count = local;
    unsigned long long id_sum = 0U;
    for (const std::uint64_t id : moved.checkpoint.state.particle_sidecar.particle_id) id_sum += id;
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &id_sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    CHUI_REQUIRE(count == k_particles);
    CHUI_REQUIRE(id_sum == k_particles * (k_particles + 1U) / 2U);
    MPI_Barrier(MPI_COMM_WORLD);
  }
  MPI_Finalize();
  return 0;
}
