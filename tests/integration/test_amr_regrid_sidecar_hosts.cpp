// Black-hole and tracer host links through automatic AMR regrid in the
// production workflow (ADR-SIDECAR-HOST-001). The regrid runs as a private
// candidate that holds no particles, so this covers the publication remap.
// Patch A splits ahead of host patch B, so B's cell row moves; the links must
// follow it and the black-hole heat must still reach B. Derefinement is covered
// by unit_amr_production_regrid: the workflow cannot yet continue past one.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/test_require.hpp"

namespace {

namespace co = cosmosim::core;
constexpr double L = 0.001;

std::string config(const std::string& name) {
  std::ostringstream s;
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.000000003\nmax_global_steps = 3\n"
       "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\ngravity_softening = 0.00001 kpc\n";
  s << "amr_regrid_mode = automatic\namr_max_level = 1\namr_refine_jeans_cells = 0\n"
       "amr_refine_cell_mass_code = 30000000.0\namr_derefine_hysteresis = 0.01\n";
  s << "\n[physics]\nenable_star_formation = true\nsf_min_remaining_gas_mass_code = 1.0e30\nenable_stellar_evolution = false\nenable_feedback = true\n"
       "enable_black_hole_agn = true\nenable_tracers = true\nenable_cooling = false\n\n[output]\nrun_name = " << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = 1\n"
       "omp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n";
  return s.str();
}

// Patches A = [0,L)^3 and B = [L,2L); the black hole and the tracer sit in B and
// are hosted by B's cell (gas_cell_id 9302). A heavy A refines.
co::SimulationState makeState(double density_a, double hole_mass) {
  co::SimulationState state;
  state.resizeParticles(4);
  state.resizeCells(2);
  state.resizePatches(2);
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::uint32_t k = 0; k < 2U; ++k) {
    const double density = k == 0U ? density_a : 1.0e15;
    const double mass = density * L * L * L;
    state.patches.patch_id[k] = 9101U + k;
    state.patches.first_cell[k] = k;
    state.patches.cell_count[k] = 1U;
    state.patches.origin_x_comoving[k] = k * L;
    state.patches.extent_x_comoving[k] = L;
    state.patches.extent_y_comoving[k] = L;
    state.patches.extent_z_comoving[k] = L;
    state.patches.cell_dim_x[k] = 1U;
    state.patches.cell_dim_y[k] = 1U;
    state.patches.cell_dim_z[k] = 1U;
    state.particles.position_x_comoving[k] = (k + 0.5) * L;
    state.particles.position_y_comoving[k] = 0.5 * L;
    state.particles.position_z_comoving[k] = 0.5 * L;
    state.particles.mass_code[k] = mass;
    state.particle_sidecar.particle_id[k] = 9201U + k;
    state.particle_sidecar.species_tag[k] = static_cast<std::uint32_t>(co::ParticleSpecies::kGas);
    state.cells.center_x_comoving[k] = (k + 0.5) * L;
    state.cells.center_y_comoving[k] = 0.5 * L;
    state.cells.center_z_comoving[k] = 0.5 * L;
    state.cells.mass_code[k] = mass;
    state.cells.patch_index[k] = k;
    state.gas_cells.gas_cell_id[k] = 9301U + k;
    state.gas_cells.parent_particle_id[k] = 9201U + k;
    state.gas_cells.density_code[k] = density;
    state.gas_cells.pressure_code[k] = 1.0e3;
    state.gas_cells.internal_energy_code[k] = 1.0e-3;
    state.gas_cells.temperature_code[k] = 100.0;
    state.gas_cells.sound_speed_code[k] = 1.0e-3;
    state.gas_cells.metal_mass_code[k] = 0.02 * mass;
    ids.push_back({.gas_cell_id = 9301U + k, .parent_particle_id = 9201U + k,
                   .owning_patch_id = 9101U + k, .local_cell_row = k});
  }
  const co::ParticleSpecies extra[2] = {co::ParticleSpecies::kBlackHole, co::ParticleSpecies::kTracer};
  for (std::uint32_t e = 0; e < 2U; ++e) {
    const std::uint32_t i = 2U + e;
    state.particles.position_x_comoving[i] = 1.5 * L;
    state.particles.position_y_comoving[i] = 0.5 * L;
    state.particles.position_z_comoving[i] = 0.5 * L;
    state.particles.mass_code[i] = e == 0U ? hole_mass : 1.0;
    state.particle_sidecar.particle_id[i] = 9203U + e;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(extra[e]);
  }
  for (std::uint32_t i = 0; i < 4U; ++i) state.particle_sidecar.sfc_key[i] = state.particle_sidecar.particle_id[i];
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kGas)] = 2;
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kBlackHole)] = 1;
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kTracer)] = 1;
  state.black_holes.resize(1);
  state.black_holes.particle_index[0] = 2U;
  state.black_holes.host_cell_index[0] = 1U;
  state.black_holes.subgrid_mass_code[0] = hole_mass;
  state.tracers.resize(1);
  state.tracers.particle_index[0] = 3U;
  state.tracers.parent_particle_id[0] = 9202U;
  state.tracers.host_cell_index[0] = 1U;
  state.tracers.mass_fraction_of_host[0] = 1.0e-6;
  state.tracers.last_host_mass_code[0] = 1.0e6;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

co::SimulationState run(const std::filesystem::path& root, const std::string& name,
                        const co::SimulationState& initial) {
  const auto frozen = co::loadFrozenConfigFromString(config(name), name);
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const auto report = runner.run(root, cosmosim::workflows::ReferenceWorkflowOptions{
      .dt_time_code = 1.0e-9, .write_outputs = true, .initial_state_override = &initial, .max_steps_override = 3});
  return cosmosim::io::readRestartCheckpointHdf5(report.restart_path).state;
}

void testRefineKeepsHosts(const std::filesystem::path& root) {
  const co::SimulationState s = run(root, "refine", makeState(8.0e16, 1.0e10));
  CHUI_REQUIRE(s.patches.size() == 9U && s.cells.size() == 9U);
  const std::uint32_t hole = s.black_holes.host_cell_index.at(0);
  CHUI_REQUIRE(s.gas_cells.gas_cell_id.at(hole) == 9302U);
  CHUI_REQUIRE(s.gas_cells.gas_cell_id.at(s.tracers.host_cell_index.at(0)) == 9302U);
  CHUI_REQUIRE(s.black_holes.cumulative_accreted_mass_code.at(0) > 0.0);
  double hottest_other = 0.0;
  for (std::uint32_t row = 0; row < s.cells.size(); ++row) {
    if (row != hole) hottest_other = std::max(hottest_other, s.gas_cells.internal_energy_code[row]);
  }
  CHUI_REQUIRE(s.gas_cells.internal_energy_code[hole] > 100.0 * hottest_other);
}

}  // namespace

int main() {
  const std::filesystem::path root = "integration_outputs/amr_regrid_sidecar_hosts";
  std::filesystem::remove_all(root);
  testRefineKeepsHosts(root);
  return 0;
}
