// Order C12 (RBA-K14): a .param.txt run whose black holes radiate through an AGN
// spectrum table, direct and resumed from a checkpoint. The default table is
// TEST-ONLY (flat L_nu from 1 eV to 1 keV). To run the real table:
//   test_integration_rt_source_tables_run <AGN table> <sha256> <ionizing fraction>
//     [<SSP SED> <SSP luminosities> <L1/L0> <L2/L0> at age zero and Z = 0.002]
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

namespace core = cosmosim::core;

namespace {

void runDeck(int size, int rank, const std::string& table_path, const std::string& table_sha256,
             double ionizing_fraction) {
#if COSMOSIM_ENABLE_HDF5
  constexpr double L = 0.001;
  const std::string deck =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
      "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
      "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
      "[cosmology]\nbox_size_x = 0.001\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
      "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 4.0e-9\nmax_global_steps = 4\n"
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
      "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
      "gravity_softening = 0.00001 kpc\n\n[physics]\n"
      "enable_black_hole_agn = true\nbh_engine_model = reference_v1\n"
      "bh_supply_model = bondi\nbh_disk_viscous_time_years = 1.0e7\n"
      "bh_kernel_radius_min_kpc_phys = 0.001\nbh_kernel_radius_max_kpc_phys = 0.001\n"
      "bh_kernel_target_gas_mass_code = 1.0e8\nagn_feedback_model = channels_v1\n"
      "agn_thermal_efficiency = 0.005\n"
      // The black hole's light goes to radiation transport through the table.
      "agn_radiation_coupling = rt_transport\nrt_enabled = true\nrt_agn_sources = true\n"
      "rt_opacity_model = photoionization\nrt_spectrum_upper_edge_ev = 100\nrt_source_shape = sed_table\n"
      "rt_agn_sed_table_path = " + table_path + "\nrt_agn_sed_table_sha256 = " + table_sha256 + "\n"
      "rt_c_fraction = 0.01\nrt_boundary = periodic\n"
      "enable_cooling = true\nthermochemistry_backend = fixed_hybrid\nmetal_species_mode = core_elements\n"
      "uv_background_model = none\nthermochemistry_allow_unqualified_rates = true\n\n[output]\n"
      "run_name = c12_agn_np" + std::to_string(size) + "\noutput_directory = out\noutput_stem = snapshot\nsnapshot_layout = sharded\n"
      "restart_stem = restart\nsnapshot_interval_steps = 0\nsnapshot_interval_time_code = 1.0e-9\n"
      "write_restarts = true\n\n[parallel]\nmpi_ranks_expected = " + std::to_string(size) +
      "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
      "decomposition_runtime_rebalance_enabled = false\n";

  core::SimulationState state;
  state.resizeParticles(2);
  state.resizeCells(1);
  state.resizePatches(1);
  const double mass = 1.0e15 * L * L * L;
  state.patches.patch_id[0] = 9101U;
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = 1U;
  state.patches.extent_x_comoving[0] = state.patches.extent_y_comoving[0] = state.patches.extent_z_comoving[0] = L;
  state.patches.cell_dim_x[0] = state.patches.cell_dim_y[0] = state.patches.cell_dim_z[0] = 1U;
  for (std::uint32_t i = 0; i < 2U; ++i) {
    state.particles.position_x_comoving[i] = state.particles.position_y_comoving[i] =
        state.particles.position_z_comoving[i] = 0.5 * L;
    state.particle_sidecar.particle_id[i] = 9201U + i;
    state.particle_sidecar.sfc_key[i] = 9201U + i;
  }
  state.particles.mass_code[0] = mass;
  state.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
  state.particles.mass_code[1] = 1.0e10;
  state.particle_sidecar.species_tag[1] = static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole);
  state.cells.center_x_comoving[0] = state.cells.center_y_comoving[0] = state.cells.center_z_comoving[0] = 0.5 * L;
  state.cells.mass_code[0] = mass;
  state.cells.patch_index[0] = 0U;
  state.gas_cells.gas_cell_id[0] = 9301U;
  state.gas_cells.parent_particle_id[0] = 9201U;
  state.gas_cells.density_code[0] = 1.0e15;
  state.gas_cells.pressure_code[0] = 1.0e3;
  state.gas_cells.internal_energy_code[0] = 1.0e-3;
  state.gas_cells.temperature_code[0] = 100.0;
  state.gas_cells.sound_speed_code[0] = 1.0e-3;
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = 1;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kBlackHole)] = 1;
  state.black_holes.resize(1);
  state.black_holes.particle_index[0] = 1U;
  state.black_holes.host_cell_index[0] = 0U;
  state.black_holes.subgrid_mass_code[0] = 1.0e10;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(
      {{.gas_cell_id = 9301U, .parent_particle_id = 9201U, .owning_patch_id = 9101U, .local_cell_row = 0U}});
  {
    cosmosim::physics::BlackHoleEngineStore store(state);
    cosmosim::physics::BlackHoleEngineRecord record{};
    record.horizon_mass_code = 1.0e10;
    record.pending_radiation_energy_code = 1.0;  // to be emitted through the table
    store.put(9202U, record);
    state.sidecars.upsert(store.buildBlock(state));
  }

  const auto frozen = core::loadFrozenConfigFromString(deck, "c12_agn_deck");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::filesystem::path root = "integration_outputs/c12_agn_np" + std::to_string(size);
  if (rank == 0) std::filesystem::remove_all(root);
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  cosmosim::workflows::ReferenceWorkflowOptions direct_options;
  direct_options.dt_time_code = 1.0e-9;
  direct_options.initial_state_override = &state;
  direct_options.max_steps_override = 4U;
  const auto direct = runner.run(root / "direct", direct_options);
  cosmosim::workflows::ReferenceWorkflowOptions first_options;
  first_options.dt_time_code = 1.0e-9;
  first_options.initial_state_override = &state;
  first_options.max_steps_override = 2U;
  const auto first = runner.run(root / "first", first_options);
  CHUI_REQUIRE(!first.restart_path.empty());
  const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  cosmosim::workflows::ReferenceWorkflowOptions resume_options;
  resume_options.restart_state_override = &checkpoint;
  resume_options.dt_time_code = 1.0e-9;
  resume_options.max_steps_override = 2U;
  const auto resumed = runner.run(root / "resumed", resume_options);
  CHUI_REQUIRE(direct.final_state_digest == resumed.final_state_digest);
  CHUI_REQUIRE(!direct.restart_path.empty());
  const auto last = cosmosim::io::readRestartCheckpointHdf5(direct.restart_path);
  double delivered = 0.0;
  double escaped = 0.0;
  const cosmosim::physics::BlackHoleEngineStore store(last.state);
  for (const std::uint64_t id : store.ids()) {  // each rank holds its own black holes
    delivered += store.get(id).cumulative_rt_delivered_energy_code;
    escaped += store.get(id).cumulative_escaped_radiation_energy_code;
  }
  double sums[2] = {delivered, escaped};
#if COSMOSIM_ENABLE_MPI
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (rank == 0) std::cout << "c12: delivered " << sums[0] << " escaped " << sums[1] << "\n";
  CHUI_REQUIRE(sums[0] > 0.0);
  CHUI_REQUIRE(std::abs(sums[0] / (sums[0] + sums[1]) - ionizing_fraction) <= 1.0e-4 * ionizing_fraction);
#else
  (void)size, (void)rank, (void)table_path, (void)table_sha256, (void)ionizing_fraction;
#endif
}

// A star in a cosmological box radiates through the stellar tables. The gas is
// so thin that absorption is negligible, so the radiation stored in each group
// stays in the ratio of the group luminosities of the table.
void runStellarDeck(int size, int rank, const std::string& sed_path, const std::string& lum_path,
                    const std::array<double, 2>& group_ratio) {
#if COSMOSIM_ENABLE_HDF5
  constexpr double L = 1.0;
  const std::string deck =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n\n"
      "[mode]\nmode = cosmo_cube\nic_file = generated\nzoom_high_res_region = false\n\n"
      "[cosmology]\nbox_size_x = 1.0\nbox_size_y = 1.0\nbox_size_z = 1.0\n\n"
      "[numerics]\na_begin = 0.2\na_end = 0.3\nmax_global_steps = 2\n"
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 16\ntreepm_enable_window_deconvolution = false\n"
      "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
      "gravity_softening = 0.00001 kpc\n\n[physics]\nenable_star_formation = true\n"
      "rt_enabled = true\nrt_stellar_sources = true\nrt_opacity_model = photoionization\n"
      "rt_spectrum_upper_edge_ev = 100\nrt_source_shape = sed_table\n"
      "rt_stellar_sed_table_path = " + sed_path + "\nrt_stellar_sed_table_sha256 = " +
      cosmosim::physics::sha256FileHex(sed_path) + "\nrt_stellar_luminosity_table_path = " + lum_path +
      "\nrt_stellar_luminosity_table_sha256 = " + cosmosim::physics::sha256FileHex(lum_path) +
      "\nrt_boundary = periodic\n"
      "enable_cooling = true\nthermochemistry_backend = fixed_hybrid\nmetal_species_mode = core_elements\n"
      "uv_background_model = none\nthermochemistry_allow_unqualified_rates = true\n\n[output]\n"
      "run_name = c12_star_np" + std::to_string(size) + "\noutput_directory = out\noutput_stem = snapshot\n"
      "snapshot_layout = sharded\nrestart_stem = restart\nsnapshot_interval_steps = 1\n"
      "write_restarts = true\n\n[parallel]\nmpi_ranks_expected = " + std::to_string(size) +
      "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
      "decomposition_runtime_rebalance_enabled = false\n";

  core::SimulationState state;
  state.resizeParticles(2);
  state.resizeCells(1);
  state.resizePatches(1);
  const double mass = 1.0e-2 * L * L * L;
  state.patches.patch_id[0] = 9101U;
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = 1U;
  state.patches.extent_x_comoving[0] = state.patches.extent_y_comoving[0] = state.patches.extent_z_comoving[0] = L;
  state.patches.cell_dim_x[0] = state.patches.cell_dim_y[0] = state.patches.cell_dim_z[0] = 1U;
  for (std::uint32_t i = 0; i < 2U; ++i) {
    state.particles.position_x_comoving[i] = state.particles.position_y_comoving[i] =
        state.particles.position_z_comoving[i] = 0.5 * L;
    state.particle_sidecar.particle_id[i] = 9201U + i;
    state.particle_sidecar.sfc_key[i] = 9201U + i;
  }
  state.particles.mass_code[0] = mass;
  state.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
  state.particles.mass_code[1] = 1.0e3;
  state.particle_sidecar.species_tag[1] = static_cast<std::uint32_t>(core::ParticleSpecies::kStar);
  state.cells.center_x_comoving[0] = state.cells.center_y_comoving[0] = state.cells.center_z_comoving[0] = 0.5 * L;
  state.cells.mass_code[0] = mass;
  state.cells.patch_index[0] = 0U;
  state.gas_cells.gas_cell_id[0] = 9301U;
  state.gas_cells.parent_particle_id[0] = 9201U;
  state.gas_cells.density_code[0] = 1.0e-2;
  state.gas_cells.pressure_code[0] = 1.0e-2;
  state.gas_cells.internal_energy_code[0] = 1.5;
  state.gas_cells.temperature_code[0] = 100.0;
  state.gas_cells.sound_speed_code[0] = 1.0;
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = 1;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kStar)] = 1;
  state.star_particles.resize(1);
  state.star_particles.particle_index[0] = 1U;
  state.star_particles.formation_scale_factor[0] = 0.2;  // newborn: the age-zero row
  state.star_particles.birth_mass_code[0] = 1.0e3;
  state.star_particles.metallicity_mass_fraction[0] = 0.002;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(
      {{.gas_cell_id = 9301U, .parent_particle_id = 9201U, .owning_patch_id = 9101U, .local_cell_row = 0U}});

  const auto frozen = core::loadFrozenConfigFromString(deck, "c12_star_deck");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::filesystem::path root = "integration_outputs/c12_star_np" + std::to_string(size);
  if (rank == 0) std::filesystem::remove_all(root);
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  cosmosim::workflows::ReferenceWorkflowOptions options;
  options.dt_time_code = 1.0e-6;
  options.initial_state_override = &state;
  options.max_steps_override = 2U;
  const auto report = runner.run(root / "direct", options);
  CHUI_REQUIRE(!report.restart_path.empty());
  const auto last = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  const auto& rad = last.state.radiation;
  CHUI_REQUIRE(rad.group_count == 3U);
  double sums[3] = {0.0, 0.0, 0.0};
  const std::size_t cells = rad.energy_density_comoving.size() / 3U;
  for (std::size_t c = 0; c < cells; ++c) {
    for (std::size_t g = 0; g < 3U; ++g) sums[g] += rad.energy_density_comoving[c * 3U + g];
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (rank == 0) std::cout << "c12: stellar group energies " << sums[0] << " " << sums[1] << " " << sums[2] << "\n";
  CHUI_REQUIRE(sums[0] > 0.0);
  CHUI_REQUIRE(std::abs(sums[1] / sums[0] - group_ratio[0]) <= 1.0e-3 * group_ratio[0]);
  CHUI_REQUIRE(std::abs(sums[2] / sums[0] - group_ratio[1]) <= 1.0e-3 * group_ratio[1]);
#else
  (void)size, (void)rank, (void)sed_path, (void)lum_path, (void)group_ratio;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  int rank = 0;
  int size = 1;
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
  std::string path;
  std::string sha256;
  double fraction = (100.0 - 13.598434) / 999.0;
  if (argc > 3) {
    path = argv[1];
    sha256 = argv[2];
    fraction = std::atof(argv[3]);
  } else {
    const std::string text =
        "# schema: chui_agn_sed_table_v1\n# source: TEST-ONLY synthetic flat spectrum\n1.0 1.0\n1000.0 1.0\n";
    path = std::filesystem::absolute("integration_outputs/c12_test_only_agn_sed_np" + std::to_string(size) + ".txt").string();
    if (rank == 0) {
      std::filesystem::create_directories("integration_outputs");
      std::ofstream(path, std::ios::binary) << text;
    }
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  if (sha256.empty()) sha256 = cosmosim::physics::sha256FileHex(path);
  runDeck(size, rank, path, sha256, fraction);
  if (argc <= 3) {
    const std::string sed = std::filesystem::absolute("integration_outputs/c12_test_only_ssp_sed_np" +
                                                      std::to_string(size) + ".txt").string();
    const std::string lum = std::filesystem::absolute("integration_outputs/c12_test_only_ssp_lum_np" +
                                                      std::to_string(size) + ".txt").string();
    if (rank == 0) {
      std::ofstream(sed, std::ios::binary)
          << "# schema: chui_ssp_sed_table_v1\n# source: TEST-ONLY synthetic flat spectrum\n1.0 1.0\n1000.0 1.0\n";
      std::ofstream out(lum, std::ios::binary);
      out << "# schema: chui_ssp_group_luminosity_v1\n# source: TEST-ONLY synthetic\n# imf: none\n"
             "# group_edges_ev: 13.598434,24.587389,54.417765,100\n# metallicities: 1e-5,0.02\n"
             "# columns: age_yr metallicity group L_erg_s_per_msun Q_photons_s_per_msun\n";
      for (const char* age : {"0", "2e10"}) {
        for (const char* z : {"1e-5", "0.02"}) {
          out << age << ' ' << z << " 0 1e33 1e44\n" << age << ' ' << z << " 1 2e33 1e44\n"
              << age << ' ' << z << " 2 4e33 1e43\n";
        }
      }
    }
#if COSMOSIM_ENABLE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    runStellarDeck(size, rank, sed, lum, {2.0, 4.0});
  } else if (argc > 7) {
    runStellarDeck(size, rank, argv[4], argv[5], {std::atof(argv[6]), std::atof(argv[7])});
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return 0;
}
