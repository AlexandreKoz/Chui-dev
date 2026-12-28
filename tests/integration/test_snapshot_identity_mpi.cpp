// Order A15: ParticleIDs stay one set across gas cells and the other particles,
// on every rank. A multi-rank single-file snapshot with a repeated ID is not
// published, and a checkpoint that already holds one is not resumed.
#include <mpi.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
constexpr double k_dt = 1.0e-9;

std::string configText(const std::string& name, int world_size, bool star_formation = true) {
  std::ostringstream s;
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.00000001\nmax_global_steps = 4\n"
       "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "global_step_max_retries = 1\n\n"
       "[physics]\nenable_star_formation = " << (star_formation ? "true" : "false") << "\nstar_formation_model = adaptive_bound_jeans\n"
       "sf_epsilon_ff = 1.0\nsf_bound_alpha_vir_max = 1.0\nsf_require_converging_flow = true\n"
       "sf_collapse_timescale = minimum_free_fall_or_compression\nsf_jeans_mass_floor_code = 100.0\n"
       "sf_star_particle_mass_policy = fixed\nsf_target_star_particle_mass_code = 100.0\n"
       "sf_min_star_particle_mass_code = 1.0\nsf_max_star_particle_mass_code = 1000000.0\n"
       "sf_max_spawn_particles_per_cell_step = 8\nsf_max_fractional_mass_conversion = 0.25\n"
       "sf_min_remaining_gas_fraction = 0.01\nsf_min_remaining_gas_mass_code = 1.0\n"
       "sf_temperature_safety_ceiling_k = 0.0\nsf_stochastic_spawning = false\nsf_random_seed = 987654321\n"
       "sf_effective_t_star_at_threshold = 1.0e-9 code\n";
  if (!star_formation) s << "enable_feedback = false\nenable_stellar_evolution = false\n";
  s << "\n[output]\n";
  if (world_size > 1) s << cosmosim::test_support::k_multirank_snapshot_layout;
  s << "run_name = " << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = "
    << world_size
    << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = false\n";
  return s.str();
}

co::SimulationState makeState() {
  co::SimulationState state;
  state.resizeParticles(3);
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
  const std::array<double, 3> velocity_x{1.0, 0.0, -1.0};
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::size_t row = 0; row < 3; ++row) {
    const std::uint64_t particle_id = 5001 + row;
    state.particles.position_x_comoving[row] = 0.0005 + 0.001 * static_cast<double>(row);
    state.particles.position_y_comoving[row] = 0.0005;
    state.particles.position_z_comoving[row] = 0.0005;
    state.particles.velocity_x_peculiar[row] = velocity_x[row];
    state.particles.mass_code[row] = 1.0e6;
    state.particle_sidecar.particle_id[row] = particle_id;
    state.particle_sidecar.sfc_key[row] = particle_id;
    state.particle_sidecar.species_tag[row] = static_cast<std::uint32_t>(co::ParticleSpecies::kGas);
    state.particle_sidecar.owning_rank[row] = 0;
    state.cells.center_x_comoving[row] = state.particles.position_x_comoving[row];
    state.cells.center_y_comoving[row] = 0.0005;
    state.cells.center_z_comoving[row] = 0.0005;
    state.cells.mass_code[row] = 1.0e6;
    state.cells.patch_index[row] = 0;
    state.gas_cells.gas_cell_id[row] = 8001 + row;
    state.gas_cells.parent_particle_id[row] = particle_id;
    state.gas_cells.density_code[row] = 1.0e15;
    state.gas_cells.pressure_code[row] = 1.0e3;
    state.gas_cells.internal_energy_code[row] = 1.0e-3;
    state.gas_cells.temperature_code[row] = 100.0;
    state.gas_cells.sound_speed_code[row] = 1.0e-3;
    state.gas_cells.velocity_x_peculiar[row] = velocity_x[row];
    state.gas_cells.metal_mass_code[row] = 2.0e4;
    ids.push_back({.gas_cell_id = 8001 + row, .parent_particle_id = particle_id, .owning_patch_id = 7001,
                   .local_cell_row = static_cast<std::uint32_t>(row)});
  }
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kGas)] = 3;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

// The gas state plus one dark matter particle on the last rank, numbered like a
// gas cell of rank 0: what a refinement wrote before PR 205.
co::SimulationState makeStateWithRepeatedId(int world_size) {
  const co::SimulationState gas = makeState();
  co::SimulationState state = makeState();
  state.resizeParticles(4);
  for (std::size_t row = 0; row < 3; ++row) {
    state.particles.position_x_comoving[row] = gas.particles.position_x_comoving[row];
    state.particles.position_y_comoving[row] = gas.particles.position_y_comoving[row];
    state.particles.position_z_comoving[row] = gas.particles.position_z_comoving[row];
    state.particles.velocity_x_peculiar[row] = gas.particles.velocity_x_peculiar[row];
    state.particles.mass_code[row] = gas.particles.mass_code[row];
    state.particle_sidecar.particle_id[row] = gas.particle_sidecar.particle_id[row];
    state.particle_sidecar.sfc_key[row] = gas.particle_sidecar.sfc_key[row];
    state.particle_sidecar.species_tag[row] = gas.particle_sidecar.species_tag[row];
    state.particle_sidecar.owning_rank[row] = 0;
  }
  state.particles.position_x_comoving[3] = 0.0025;
  state.particles.position_y_comoving[3] = 0.0008;
  state.particles.position_z_comoving[3] = 0.0008;
  state.particles.mass_code[3] = 1.0e6;
  state.particle_sidecar.particle_id[3] = 8002;
  state.particle_sidecar.sfc_key[3] = 8002;
  state.particle_sidecar.species_tag[3] = static_cast<std::uint32_t>(co::ParticleSpecies::kDarkMatter);
  state.particle_sidecar.owning_rank[3] = static_cast<std::uint32_t>(world_size - 1);
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kGas)] = 3;
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kDarkMatter)] = 1;
  state.rebuildSpeciesIndex();
  return state;
}

// True when every rank threw.
template <class Fn>
bool refusedOnEveryRank(Fn&& fn, const char* what) {
  int local = 0;
  try {
    fn();
  } catch (const std::exception& error) {
    std::printf("refused (%s): %s\n", what, error.what());
    local = std::string(error.what()).find("ParticleIDs") != std::string::npos ? 1 : 0;
  }
  int all = 0;
  MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return all == 1;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  try {
    const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("snapshot_identity");
    const std::filesystem::path root = workspace.root();
    const co::SimulationState initial = makeStateWithRepeatedId(world_size);
    const auto run = [&](const std::string& name, std::string config, wf::ReferenceWorkflowOptions options) {
      const auto frozen = co::loadFrozenConfigFromString(config, name);
      return wf::ReferenceWorkflowRunner(frozen).run(root / name, options);
    };
    if (world_size > 1) {
      // Every rank must refuse the single-file snapshot before publishing it.
      const std::string single = configText("single", world_size, false);
      CHUI_REQUIRE(refusedOnEveryRank(
          [&] {
            static_cast<void>(run("single", single,
                                  {.dt_time_code = k_dt, .write_outputs = true,
                                   .initial_state_override = &initial, .max_steps_override = 1}));
          },
          "single-file write"));
      int published = 0;
      if (std::filesystem::exists(root / "single")) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root / "single")) {
          if (entry.path().filename().string().starts_with("snapshot") && entry.path().extension() == ".hdf5") {
            ++published;
          }
        }
      }
      CHUI_REQUIRE(published == 0);
    }
    // A checkpoint as old code could leave it: written here with distinct IDs,
    // then given the repeated one on the rank that holds the dark matter.
    co::SimulationState distinct = makeStateWithRepeatedId(world_size);
    distinct.particle_sidecar.particle_id[3] = 9000;
    distinct.particle_sidecar.sfc_key[3] = 9000;
    const std::string config = configText("first", world_size, false);
    const auto first = run("first", config,
                           {.dt_time_code = k_dt, .write_outputs = true,
                            .initial_state_override = &distinct, .max_steps_override = 1});
    auto read = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
    const auto repeat = [](auto& ids) {
      for (auto& id : ids) {
        if (id == 9000) id = 8002;
      }
    };
    repeat(read.state.particle_sidecar.particle_id);
    repeat(read.gravity_force_cache.particle_id);
    CHUI_REQUIRE(refusedOnEveryRank(
        [&] {
          static_cast<void>(run("first", config,
                                {.dt_time_code = k_dt, .write_outputs = false,
                                 .restart_state_override = &read, .max_steps_override = 1}));
        },
        "resume"));
    MPI_Barrier(MPI_COMM_WORLD);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return 0;
}
