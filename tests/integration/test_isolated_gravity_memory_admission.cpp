// A24: an isolated run whose budget does not cover the isolated/open PM work
// area is refused by the gravity reservation, before the solve allocates it.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "../support/test_require.hpp"
#include "cosmosim/cosmosim.hpp"

namespace {

namespace co = cosmosim::core;
namespace wf = cosmosim::workflows;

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

// The 96^3 grid needs about 400 MB of work area on its doubled grid.
std::string configText(std::uint64_t budget_bytes) {
  return "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
         "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
         "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
         "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.00000001\nmax_global_steps = 1\n"
         "hierarchical_max_rung = 0\ntreepm_pm_grid = 96\ngravity_softening = 0.000002 kpc\n"
         "treepm_enable_window_deconvolution = false\ntreepm_allow_diagnostic_naive_dft = true\n\n"
         "[output]\nrun_name = isolated_gravity_memory_admission\noutput_directory = out\n\n"
         "[parallel]\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
         "isolated_pm_root_workspace_limit_bytes = 1073741824\nprocess_memory_safety_reserve_bytes = 0\nprocess_memory_budget_bytes = " + std::to_string(budget_bytes) + "\n";
}

}  // namespace

int main() {
  const std::filesystem::path root =
      std::filesystem::current_path() / "integration_outputs" / "isolated_gravity_memory_admission";
  std::filesystem::remove_all(root);
  const co::SimulationState initial = makeState();
  const auto run = [&](std::uint64_t budget_bytes) {
    const auto frozen = co::loadFrozenConfigFromString(configText(budget_bytes), "isolated_gravity_memory_admission");
    static_cast<void>(wf::ReferenceWorkflowRunner(frozen).run(
        root, {.dt_time_code = 1.0e-9, .write_outputs = false, .initial_state_override = &initial,
               .max_steps_override = 1}));
  };
  std::string refusal;
  try {
    run(150000000U);
  } catch (const std::exception& error) {
    refusal = error.what();
  }
  std::printf("refusal: %s\n", refusal.c_str());
  std::fflush(stdout);
  CHUI_REQUIRE(refusal.find("owner=gravity.gravity_kick_pre") != std::string::npos);
  // The same deck runs once the budget covers the work area.
  run(1500000000U);
  return 0;
}
