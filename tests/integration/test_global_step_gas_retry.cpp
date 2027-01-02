// Order A2 (BAR-B02, MHD-F8): a global step with gas that is rejected after
// hydro, after the second source half or after a star forms is rolled back and
// retried at half the interval. The result must equal a clean run at that
// interval: no star, event or output happens twice.
//
// Three converging gas cells form stars in the first step. The rejection is
// forced on one rank through ReferenceWorkflowOptions and reaches every rank
// through the production collective vote.
#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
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

// A bar of gas particles that all start on rank 0, so the runtime rebalance
// moves some of them to other ranks between steps while their cells stay.
co::SimulationState barState(std::size_t count, int world_size) {
  co::SimulationState state;
  state.resizeParticles(count);
  state.resizeCells(count);
  const std::size_t per_patch = count / 4U;
  state.resizePatches(4);
  for (std::size_t k = 0; k < 4U; ++k) {
    state.patches.patch_id[k] = 7001 + k;
    state.patches.first_cell[k] = static_cast<std::uint32_t>(k * per_patch);
    state.patches.cell_count[k] = static_cast<std::uint32_t>(per_patch);
    state.patches.owning_rank[k] = world_size > 1 && k == 3U ? 1U : 0U;
    state.patches.origin_x_comoving[k] = 0.001 * static_cast<double>(k * per_patch);
    state.patches.extent_x_comoving[k] = 0.001 * static_cast<double>(per_patch);
    state.patches.extent_y_comoving[k] = 0.001;
    state.patches.extent_z_comoving[k] = 0.001;
    state.patches.cell_dim_x[k] = static_cast<std::uint16_t>(per_patch);
    state.patches.cell_dim_y[k] = 1;
    state.patches.cell_dim_z[k] = 1;
  }
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::size_t row = 0; row < count; ++row) {
    const std::uint64_t particle_id = 5001 + row;
    const double x = 0.0005 + 0.001 * static_cast<double>(row);
    state.particles.position_x_comoving[row] = x;
    state.particles.position_y_comoving[row] = 0.0005;
    state.particles.position_z_comoving[row] = 0.0005;
    state.particles.mass_code[row] = 1.0e6;
    state.particle_sidecar.particle_id[row] = particle_id;
    state.particle_sidecar.sfc_key[row] = particle_id;
    state.particle_sidecar.species_tag[row] = static_cast<std::uint32_t>(co::ParticleSpecies::kGas);
    state.cells.center_x_comoving[row] = x;
    state.cells.center_y_comoving[row] = 0.0005;
    state.cells.center_z_comoving[row] = 0.0005;
    state.cells.mass_code[row] = 1.0e6;
    state.cells.patch_index[row] = static_cast<std::uint32_t>(row / per_patch);
    state.particle_sidecar.owning_rank[row] = state.patches.owning_rank[row / per_patch];
    state.gas_cells.gas_cell_id[row] = 8001 + row;
    state.gas_cells.parent_particle_id[row] = particle_id;
    state.gas_cells.density_code[row] = 1.0e15;
    state.gas_cells.pressure_code[row] = 1.0e3;
    state.gas_cells.internal_energy_code[row] = 1.0e-3;
    state.gas_cells.temperature_code[row] = 100.0;
    state.gas_cells.sound_speed_code[row] = 1.0e-3;
    ids.push_back({.gas_cell_id = 8001 + row, .parent_particle_id = particle_id, .owning_patch_id = 7001 + row / per_patch,
                   .local_cell_row = static_cast<std::uint32_t>(row)});
  }
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kGas)] = count;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

// A row of 1 or 4 root patches along x with n^3 cells each, for the regrid and
// magnetized cases. With 4 roots the dense first patch splits at step 3.
constexpr double L = 0.001;

std::string patchConfig(const std::string& name, int world_size, bool mhd, std::uint32_t n,
                        bool composition = false) {
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[cosmology]\nbox_size_x = " << (mhd ? L : 4.0 * L) << "\nbox_size_y = " << L << "\nbox_size_z = " << L
    << "\n\n[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.00000001\nmax_global_steps = 7\n"
       "hierarchical_max_rung = 0\nglobal_step_max_retries = 1\n"
    << (mhd ? "treepm_pm_grid_nx = 32\ntreepm_pm_grid_ny = 32\ntreepm_pm_grid_nz = 32\n"
              "treepm_asmth_cells = 0.5\ntreepm_rcut_cells = 1.5\n"
            : "treepm_pm_grid_nx = 4\ntreepm_pm_grid_ny = 4\ntreepm_pm_grid_nz = 4\n")
    << "treepm_enable_window_deconvolution = false\ntreepm_update_cadence_steps = 1\n"
       "treepm_allow_diagnostic_naive_dft = true\ngravity_softening = " << (mhd ? "0.000002" : "0.00001")
    << " kpc\namr_regrid_mode = " << (mhd ? "off" : "automatic") << "\n";
  if (!mhd) {
    s << "amr_regrid_interval_steps = 3\namr_max_level = 1\namr_refine_jeans_cells = 0\n"
         "amr_refine_cell_mass_code = " << 3.0e7 / (n * n * n) << "\namr_derefine_hysteresis = 0.01\n";
  }
  s << "\n[physics]\nenable_star_formation = false\nenable_stellar_evolution = false\nenable_feedback = false\n"
       "enable_black_hole_agn = false\nenable_tracers = false\nenable_cooling = "
    << (composition ? "true" : "false") << "\n";  // a Part 2 backend requires cooling
  if (composition) {
    s << "thermochemistry_backend = fixed_hybrid\nthermochemistry_allow_unqualified_rates = true\n"
         "uv_background_model = none\nmetal_species_mode = core_elements\n";
  }
  if (mhd) {
    s << "\n[mhd]\nenabled = true\nreconstruction = plm_mc\n\n[mhd_performance]\nactive_batch_target_patches = 1\n\n"
         "[mhd_io]\ninitial_field_seed = uniform\ninitial_field_uniform_b_x_comoving = 0.125\n";
  }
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

co::SimulationState patchState(int world_size, std::uint32_t roots, std::uint32_t n) {
  const std::uint32_t cells = n * n * n;
  const double dx = L / n;
  co::SimulationState state;
  state.resizeCells(roots * cells);
  state.resizePatches(roots);
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::uint32_t k = 0; k < roots; ++k) {
    const double density = k == 0U ? 8.0e16 : 1.0e15;
    state.patches.patch_id[k] = 9101U + k;
    state.patches.first_cell[k] = k * cells;
    state.patches.cell_count[k] = cells;
    state.patches.owning_rank[k] = world_size > 1 && k > 0U ? 1U : 0U;
    state.patches.origin_x_comoving[k] = k * L;
    state.patches.extent_x_comoving[k] = L;
    state.patches.extent_y_comoving[k] = L;
    state.patches.extent_z_comoving[k] = L;
    state.patches.cell_dim_x[k] = static_cast<std::uint16_t>(n);
    state.patches.cell_dim_y[k] = static_cast<std::uint16_t>(n);
    state.patches.cell_dim_z[k] = static_cast<std::uint16_t>(n);
    for (std::uint32_t c = 0; c < cells; ++c) {
      const std::uint32_t row = k * cells + c;
      state.cells.center_x_comoving[row] = k * L + (c % n + 0.5) * dx;
      state.cells.center_y_comoving[row] = ((c / n) % n + 0.5) * dx;
      state.cells.center_z_comoving[row] = (c / (n * n) + 0.5) * dx;
      state.cells.mass_code[row] = density * dx * dx * dx;
      state.cells.patch_index[row] = k;
      state.gas_cells.gas_cell_id[row] = 9301U + row;
      state.gas_cells.density_code[row] = density;
      state.gas_cells.pressure_code[row] = 1.0e3;
      state.gas_cells.internal_energy_code[row] = 1.0e-3;
      state.gas_cells.temperature_code[row] = 100.0;
      state.gas_cells.sound_speed_code[row] = 1.0e-3;
      ids.push_back({.gas_cell_id = 9301U + row, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 9101U + k, .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  return state;
}

wf::ReferenceWorkflowReport runOnce(const std::filesystem::path& root, const std::string& name, int world_size,
                                    wf::ReferenceWorkflowOptions options, bool star_formation = true) {
  const auto frozen = co::loadFrozenConfigFromString(configText(name, world_size, star_formation), name);
  const co::SimulationState initial = makeState();
  options.write_outputs = true;
  options.initial_state_override = &initial;
  return wf::ReferenceWorkflowRunner(frozen).run(root / name, options);
}

// Exact comparison of everything a step publishes on this rank.
void requireSame(const cosmosim::io::RestartReadResult& a, const cosmosim::io::RestartReadResult& b) {
  int lane = 0;
  const auto same = [&lane](const auto& x, const auto& y) {
    ++lane;
    CHUI_REQUIRE(x.size() == y.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!(x[i] == y[i])) std::printf("DIFF lane=%d i=%zu %.17g %.17g\n", lane, i, double(x[i]), double(y[i]));
      CHUI_REQUIRE(x[i] == y[i]);
    }
  };
  const co::SimulationState& s = a.state;
  const co::SimulationState& t = b.state;
  CHUI_REQUIRE(a.integrator_state.step_index == b.integrator_state.step_index);
  CHUI_REQUIRE(a.integrator_state.current_time_code == b.integrator_state.current_time_code);
  same(s.particle_sidecar.particle_id, t.particle_sidecar.particle_id);
  same(s.particles.position_x_comoving, t.particles.position_x_comoving);
  same(s.particles.velocity_x_peculiar, t.particles.velocity_x_peculiar);
  same(s.particles.mass_code, t.particles.mass_code);
  same(s.cells.mass_code, t.cells.mass_code);
  same(s.gas_cells.gas_cell_id, t.gas_cells.gas_cell_id);
  same(s.gas_cells.velocity_x_peculiar, t.gas_cells.velocity_x_peculiar);
  same(s.gas_cells.density_code, t.gas_cells.density_code);
  same(s.gas_cells.internal_energy_code, t.gas_cells.internal_energy_code);
  same(s.gas_cells.metal_mass_code, t.gas_cells.metal_mass_code);
  same(s.patches.patch_id, t.patches.patch_id);
  same(s.magnetic_faces.face_flux_x_comoving, t.magnetic_faces.face_flux_x_comoving);
  same(s.magnetic_faces.face_flux_y_comoving, t.magnetic_faces.face_flux_y_comoving);
  same(s.magnetic_faces.face_flux_z_comoving, t.magnetic_faces.face_flux_z_comoving);
  for (const char* module : {"star_formation", "stellar_evolution"}) {
    const auto text = [module](const co::SimulationState& state) {
      const auto* block = state.sidecars.find(module);
      if (block == nullptr) return std::string();
      std::istringstream lines(std::string(reinterpret_cast<const char*>(block->payload.data()), block->payload.size()));
      std::string kept;
      // The configuration hash names the run, which differs between the two.
      for (std::string line; std::getline(lines, line);) {
        if (!line.starts_with("configuration_hash=")) kept += line + "\n";
      }
      return kept;
    };
    CHUI_REQUIRE(text(s) == text(t));
  }
  same(s.star_particles.birth_key, t.star_particles.birth_key);
  same(s.star_particles.birth_mass_code, t.star_particles.birth_mass_code);
  same(a.gravity_force_cache.particle_accel_x_comoving, b.gravity_force_cache.particle_accel_x_comoving);
  same(a.gravity_force_cache.cell_accel_x_comoving, b.gravity_force_cache.cell_accel_x_comoving);
}

// Exact comparison by particle and gas-cell ID, for runs where particles move
// between ranks. A particle away from its cell's rank does not receive the
// cell's mass and velocity yet (PR 195), so those two are compared only for
// particles that sit with their cell in both runs. Gas cell 8001+i belongs to
// particle 5001+i.
void requireSameById(const co::SimulationState& a, const co::SimulationState& b, std::size_t count) {
  constexpr std::size_t k_fields = 10U;
  const auto gather = [count](const co::SimulationState& state) {
    std::vector<double> values(count * k_fields, 0.0);
    for (std::size_t row = 0; row < state.cells.size(); ++row) {
      double* v = &values[(state.gas_cells.gas_cell_id[row] - 8001U) * k_fields];
      v[0] = state.cells.mass_code[row];
      v[1] = state.gas_cells.velocity_x_peculiar[row];
      v[2] = state.gas_cells.density_code[row];
      v[3] = state.gas_cells.internal_energy_code[row];
      v[4] = 1.0;  // cells with this ID
    }
    MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    std::vector<double> particles(count * k_fields, 0.0);
    std::map<std::uint64_t, bool> local_cell;
    for (std::size_t row = 0; row < state.cells.size(); ++row) local_cell[state.gas_cells.gas_cell_id[row] - 8001U] = true;
    for (std::size_t p = 0; p < state.particles.size(); ++p) {
      const std::uint64_t i = state.particle_sidecar.particle_id[p] - 5001U;
      double* v = &particles[i * k_fields];
      v[5] = state.particles.position_x_comoving[p];
      v[6] = 1.0;  // particles with this ID
      if (local_cell.contains(i)) {
        v[7] = 1.0;
        v[8] = state.particles.mass_code[p];
        v[9] = state.particles.velocity_x_peculiar[p];
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, particles.data(), static_cast<int>(particles.size()), MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] += particles[i];
    return values;
  };
  const std::vector<double> x = gather(a);
  const std::vector<double> y = gather(b);
  for (std::size_t i = 0; i < count; ++i) {
    CHUI_REQUIRE(x[i * k_fields + 4U] == 1.0 && y[i * k_fields + 4U] == 1.0);
    CHUI_REQUIRE(x[i * k_fields + 6U] == 1.0 && y[i * k_fields + 6U] == 1.0);
    for (const std::size_t f : {0U, 1U, 2U, 3U, 5U}) CHUI_REQUIRE(x[i * k_fields + f] == y[i * k_fields + f]);
    if (x[i * k_fields + 7U] == 1.0 && y[i * k_fields + 7U] == 1.0) {
      CHUI_REQUIRE(x[i * k_fields + 8U] == y[i * k_fields + 8U]);
      CHUI_REQUIRE(x[i * k_fields + 9U] == y[i * k_fields + 9U]);
    }
  }
}

// Rejects the last step of `steps` and compares with `steps - 1` full steps
// followed by one step at half the interval.
void runPatchCase(const std::filesystem::path& root, const std::string& name, int rank, int world_size, bool mhd,
                  std::uint64_t steps,
                  wf::GlobalStepTestRejectPoint point = wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf,
                  bool composition = false, bool gravity_limited = false) {
  // Order A15 (review of A20): with a gravity timestep eta this small the
  // gravity limit, not the requested interval, sets every step of the refined gas.
  const double k_patch_dt = gravity_limited ? 1.0e-8 : 1.0e-10;
  const std::uint32_t n = composition ? 24U : (mhd ? 36U : 4U);
  std::string config = patchConfig(name, world_size, mhd, n, composition);
  if (gravity_limited) {
    const std::string anchor = "hierarchical_max_rung = 0\n";
    config.insert(config.find(anchor) + anchor.size(), "gravity_timestep_eta = 0.0002\n");
  }
  const auto frozen = co::loadFrozenConfigFromString(config, name);
  const wf::ReferenceWorkflowRunner runner(frozen);
  const co::SimulationState initial = patchState(world_size, mhd ? 1U : 4U, n);
  if (rank == 0) std::printf("case %s np=%d\n", name.c_str(), world_size);
  std::fflush(stdout);
  const auto opening = runner.run(root / (name + "_opening"),
                                  {.dt_time_code = k_patch_dt, .write_outputs = true,
                                   .initial_state_override = &initial, .max_steps_override = steps - 1U});
  const auto opening_read = cosmosim::io::readRestartCheckpointHdf5(opening.restart_path);
  if (gravity_limited) {
    // The first step of a fresh run obeys the limit too (A20), and the five-step
    // case resumes from a state that has already been refined.
    const auto first = runner.run(root / (name + "_first"),
                                  {.dt_time_code = k_patch_dt, .write_outputs = true,
                                   .initial_state_override = &initial, .max_steps_override = 1});
    const double first_dt =
        cosmosim::io::readRestartCheckpointHdf5(first.restart_path).integrator_state.dt_time_code;
    CHUI_REQUIRE(first_dt > 0.0 && first_dt < 0.5 * k_patch_dt);
    int patches = static_cast<int>(opening_read.state.patches.size());
    MPI_Allreduce(MPI_IN_PLACE, &patches, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    CHUI_REQUIRE(steps < 5U || patches > 4);
  }
  double clean_dt = 0.5 * k_patch_dt;
  if (gravity_limited) {
    const auto probe = runner.run(root / (name + "_probe"),
                                  {.dt_time_code = k_patch_dt, .write_outputs = true,
                                   .restart_state_override = &opening_read, .max_steps_override = 1});
    // The step size itself: a difference of two times is off by rounding.
    const double limited_dt = cosmosim::io::readRestartCheckpointHdf5(probe.restart_path).integrator_state.dt_time_code;
    if (rank == 0) std::printf("gravity-limited dt=%g requested=%g\n", limited_dt, k_patch_dt);
    CHUI_REQUIRE(limited_dt > 0.0 && limited_dt < 0.5 * k_patch_dt);
    clean_dt = 0.5 * limited_dt;
  }
  const auto clean = runner.run(root / (name + "_clean"),
                                {.dt_time_code = clean_dt, .write_outputs = true,
                                 .restart_state_override = &opening_read, .max_steps_override = 1});
  const auto retried = runner.run(
      root / name, {.dt_time_code = k_patch_dt, .write_outputs = true, .initial_state_override = &initial,
                    .max_steps_override = steps,
                    .global_step_test_reject_point = point,
                    .global_step_test_reject_step = steps - 1U,
                    .global_step_test_reject_rank = world_size - 1});
  // The retry copy is taken, and released before output and rebalancing.
  CHUI_REQUIRE(retried.global_step_rollback_captured_bytes > 0U);
  CHUI_REQUIRE(retried.global_step_rollback_bytes_held_after_accept == 0U);
  const auto read = cosmosim::io::readRestartCheckpointHdf5(retried.restart_path);
  const auto clean_read = cosmosim::io::readRestartCheckpointHdf5(clean.restart_path);
  if (!mhd && world_size == 1 && steps == 3U) CHUI_REQUIRE(read.state.patches.size() > 4U);  // the rejected step regridded
  if (mhd) {  // ranks without a patch hold no faces
    int faces = read.state.magnetic_faces.face_flux_x_comoving.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &faces, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    CHUI_REQUIRE(faces == 1);
  }
  requireSame(read, clean_read);
}

struct Case {
  const char* name;
  wf::GlobalStepTestRejectPoint point;
  std::uint64_t step;
};

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  try {
    const std::string mode = argc > 1 ? argv[1] : "sources";
    if (mode != "sources") {
      const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("global_step_gas_retry_" + mode);
      if (mode == "regrid") {
        // Step 3 splits the dense patch; its rejection must undo the regrid.
        runPatchCase(workspace.root(), "regrid", rank, world_size, false, 3U);
      } else if (mode == "gravity") {
        // Refined gas with the gravity limit binding, rejected at the regrid
        // step, after a restart-resumed clean reference.
        runPatchCase(workspace.root(), "gravity_regrid", rank, world_size, false, 5U,
                     wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf, false, /*gravity_limited=*/true);
        runPatchCase(workspace.root(), "gravity_hydro", rank, world_size, false, 2U,
                     wf::GlobalStepTestRejectPoint::kAfterHydro, false, /*gravity_limited=*/true);
        // A restart written right after a rebalance carries no force (the rows
        // moved). The resumed run and the run that never stopped must still
        // choose the same gravity-limited step.
        const std::filesystem::path root = workspace.root();
        std::string config = configText("moved_restart", world_size, false);
        const std::string off = "decomposition_runtime_rebalance_enabled = false";
        config.replace(config.find(off), off.size(),
                       "decomposition_runtime_rebalance_enabled = true\ndecomposition_rebalance_imbalance_trigger = 1.0");
        const std::string anchor = "hierarchical_max_rung = 0\n";
        config.insert(config.find(anchor) + anchor.size(), "gravity_timestep_eta = 0.000000001\n");
        const auto frozen = co::loadFrozenConfigFromString(config, "moved_restart");
        const wf::ReferenceWorkflowRunner runner(frozen);
        const co::SimulationState initial = barState(1024U, world_size);
        for (std::uint64_t steps = 1; steps <= 3; ++steps) {
          const std::string tag = "moved_" + std::to_string(steps);
          const auto opening = runner.run(root / (tag + "_opening"), {.dt_time_code = k_dt, .write_outputs = true,
              .initial_state_override = &initial, .max_steps_override = steps});
          const auto opening_read = cosmosim::io::readRestartCheckpointHdf5(opening.restart_path);
          const auto direct = runner.run(root / (tag + "_direct"), {.dt_time_code = k_dt, .write_outputs = true,
              .initial_state_override = &initial, .max_steps_override = steps + 1U});
          const auto resumed = runner.run(root / (tag + "_resumed"), {.dt_time_code = k_dt, .write_outputs = true,
              .restart_state_override = &opening_read, .max_steps_override = 1});
          const auto direct_read = cosmosim::io::readRestartCheckpointHdf5(direct.restart_path);
          const auto resumed_read = cosmosim::io::readRestartCheckpointHdf5(resumed.restart_path);
          if (rank == 0) {
            std::printf("case %s np=%d saved_force=%d direct dt=%.17g resumed dt=%.17g\n", tag.c_str(), world_size,
                        int(opening_read.gravity_force_cache.valid), direct_read.integrator_state.dt_time_code,
                        resumed_read.integrator_state.dt_time_code);
          }
          std::fflush(stdout);
          CHUI_REQUIRE(direct_read.integrator_state.dt_time_code < 0.5 * k_dt);
          CHUI_REQUIRE(resumed_read.integrator_state.dt_time_code == direct_read.integrator_state.dt_time_code);
          CHUI_REQUIRE(resumed_read.integrator_state.current_time_code == direct_read.integrator_state.current_time_code);
          requireSameById(resumed_read.state, direct_read.state, 1024U);
        }
      } else if (mode == "hydro") {
        // Hydro and gravity only, rejected on a later step without a regrid.
        runPatchCase(workspace.root(), "hydro_after_hydro", rank, world_size, false, 2U,
                     wf::GlobalStepTestRejectPoint::kAfterHydro);
        runPatchCase(workspace.root(), "hydro_after_sources", rank, world_size, false, 2U);
        // A rebalance that moves gas particles between steps empties the force
        // cache, so the retried first kick solves again on the reused mesh.
        const std::filesystem::path root = workspace.root();
        const auto text = [world_size](const std::string& name) {
          std::string config = configText(name, world_size, false);
          const std::string off = "decomposition_runtime_rebalance_enabled = false";
          config.replace(config.find(off), off.size(),
                         "decomposition_runtime_rebalance_enabled = true\ndecomposition_rebalance_imbalance_trigger = 1.0");
          return config;
        };
        const co::SimulationState initial = barState(1024U, world_size);
        const auto run = [&](const std::string& name, wf::ReferenceWorkflowOptions options) {
          const auto frozen = co::loadFrozenConfigFromString(text(name), name);
          options.write_outputs = true;
          options.initial_state_override = &initial;
          return wf::ReferenceWorkflowRunner(frozen).run(root / name, options);
        };
        const auto first = run("moved_first", {.dt_time_code = k_dt, .max_steps_override = 1});
        const auto first_read = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
        const auto frozen = co::loadFrozenConfigFromString(text("moved_first"), "moved_first");
        const auto clean = wf::ReferenceWorkflowRunner(frozen).run(
            root / "moved_clean", {.dt_time_code = 0.5 * k_dt, .write_outputs = true,
                                   .restart_state_override = &first_read, .max_steps_override = 1});
        const auto clean_read = cosmosim::io::readRestartCheckpointHdf5(clean.restart_path);
        for (const auto point : {wf::GlobalStepTestRejectPoint::kAfterHydro,
                                 wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf}) {
          const std::string name = point == wf::GlobalStepTestRejectPoint::kAfterHydro ? "moved_after_hydro"
                                                                                      : "moved_after_sources";
          if (rank == 0) std::printf("case %s np=%d\n", name.c_str(), world_size);
          std::fflush(stdout);
          const auto retried = run(name, {.dt_time_code = k_dt, .max_steps_override = 2,
                                          .global_step_test_reject_point = point,
                                          .global_step_test_reject_step = 1U,
                                          .global_step_test_reject_rank = world_size - 1});
          const auto read = cosmosim::io::readRestartCheckpointHdf5(retried.restart_path);
          CHUI_REQUIRE(read.integrator_state.step_index == clean_read.integrator_state.step_index);
          CHUI_REQUIRE(read.integrator_state.current_time_code == clean_read.integrator_state.current_time_code);
          requireSameById(read.state, clean_read.state, 1024U);
        }
      } else {
        CHUI_REQUIRE(mode == "mhd");
        runPatchCase(workspace.root(), "mhd", rank, world_size, true, 2U);
        // With composition the donor exchange runs under the MHD communication
        // budget (default 64 MiB), which gravity's TreePM buffers must not fill.
        if (world_size == 4) {
          runPatchCase(workspace.root(), "mhd_composition", rank, world_size, true, 2U,
                       wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf, /*composition=*/true);
        }
      }
      MPI_Barrier(MPI_COMM_WORLD);
    } else {
      const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("global_step_gas_retry");
      const std::filesystem::path root = workspace.root();
      // The last rank rejects: on several ranks it owns no gas.
      const int reject_rank = world_size - 1;

      // Clean references at half the step. The second-step cases continue from a
      // full first step, then run the second step at half the interval.
      const auto clean_first = runOnce(root, "clean_first", world_size,
                                       {.dt_time_code = 0.5 * k_dt, .max_steps_override = 1});
      const auto clean_first_read = cosmosim::io::readRestartCheckpointHdf5(clean_first.restart_path);
      CHUI_REQUIRE(world_size > 1 || clean_first_read.state.star_particles.size() > 0U);
      const auto full_first = runOnce(root, "full_first", world_size,
                                      {.dt_time_code = k_dt, .max_steps_override = 1});
      const auto after_full_first = cosmosim::io::readRestartCheckpointHdf5(full_first.restart_path);
      const auto frozen = co::loadFrozenConfigFromString(configText("full_first", world_size), "full_first");
      const auto clean_second = wf::ReferenceWorkflowRunner(frozen).run(
          root / "clean_second",
          {.dt_time_code = 0.5 * k_dt, .write_outputs = true, .restart_state_override = &after_full_first,
           .max_steps_override = 1});
      const auto clean_second_read = cosmosim::io::readRestartCheckpointHdf5(clean_second.restart_path);

      const Case cases[] = {
          {"after_hydro", wf::GlobalStepTestRejectPoint::kAfterHydro, 0U},
          {"after_sources", wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf, 0U},
          {"after_star", wf::GlobalStepTestRejectPoint::kAfterStarFormation, 0U},
          {"after_hydro_step2", wf::GlobalStepTestRejectPoint::kAfterHydro, 1U},
          {"after_sources_step2", wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf, 1U},
      };
      for (const Case& c : cases) {
        if (rank == 0) std::printf("case %s np=%d\n", c.name, world_size);
        std::fflush(stdout);
        const auto retried = runOnce(root, c.name, world_size,
                                     {.dt_time_code = k_dt,
                                      .max_steps_override = c.step + 1U,
                                      .global_step_test_reject_point = c.point,
                                      .global_step_test_reject_step = c.step,
                                      .global_step_test_reject_rank = reject_rank});
        const auto read = cosmosim::io::readRestartCheckpointHdf5(retried.restart_path);
        requireSame(read, c.step == 0U ? clean_first_read : clean_second_read);
      }

      // A resource refusal is never retried.
      bool stopped = false;
      try {
        (void)runOnce(root, "fatal", world_size,
                      {.dt_time_code = k_dt,
                       .max_steps_override = 1,
                       .global_step_test_reject_point = wf::GlobalStepTestRejectPoint::kAfterHydro,
                       .global_step_test_reject_rank = reject_rank,
                       .global_step_test_reject_fatal = true});
      } catch (const std::runtime_error& error) {
        stopped = std::string(error.what()).find("not retryable") != std::string::npos;
      }
      CHUI_REQUIRE(stopped);
      MPI_Barrier(MPI_COMM_WORLD);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] %s\n", rank, error.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  MPI_Finalize();
  return 0;
}
