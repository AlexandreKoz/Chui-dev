// Order C11: an ionization front from a black hole into dense gas, run from a
// .param.txt file. Used to stop with "substep failed after 16 retries": the
// first-order transport step left round-off of a bright neighbour in a far
// cell, outside the light cone, and no smaller step removed it.
// Arguments: hydrogen number density in cm^-3, rt_c_fraction, interval in Myr.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

namespace {
namespace core = cosmosim::core;

int runDeck(double n_h, double c_fraction, double interval_myr, int rank, int size) {
#if COSMOSIM_ENABLE_HDF5
  constexpr std::uint32_t n = 8U;
  constexpr double L = 1.0;                       // kpc: 125 pc cells
  const double rho = 3.25e7 * n_h;                // msun / kpc^3
  const double dt = interval_myr / 977.79;        // code time unit is kpc / (km/s)
  std::ostringstream tag;
  tag << "n" << n_h << "_c" << c_fraction << "_np" << size;
  std::ostringstream text;
  text.precision(12);
  text << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
          "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
          "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
          "[cosmology]\nbox_size_x = 1.0\nbox_size_y = 1.0\nbox_size_z = 1.0\n\n"
          "[numerics]\ntime_begin_code = 0.0\ntime_end_code = "
       << 8.0 * dt
       << "\nmax_global_steps = 8\nhierarchical_max_rung = 0\ntreepm_pm_grid = 8\n"
          "treepm_enable_window_deconvolution = false\ntreepm_allow_diagnostic_naive_dft = true\n"
          "gravity_softening = 0.01 kpc\n\n[physics]\nrt_c_fraction = "
       << c_fraction
       << "\nenable_cooling = true\nthermochemistry_backend = fixed_hybrid\nmetal_species_mode = core_elements\n"
          "uv_background_model = none\nthermochemistry_allow_unqualified_rates = true\n"
          "rt_enabled = true\nrt_opacity_model = photoionization\nrt_spectrum_upper_edge_ev = 100\n"
          "rt_source_shape = blackbody_reference\nrt_allow_reference_models = true\nrt_boundary = periodic\n"
          "rt_agn_sources = true\nenable_black_hole_agn = true\nbh_engine_model = reference_v1\n"
          "bh_supply_model = bondi\nbh_disk_viscous_time_years = 1.0e7\nbh_kernel_radius_min_kpc_phys = 0.2\n"
          "bh_kernel_radius_max_kpc_phys = 0.4\nbh_kernel_target_gas_mass_code = 1.0e8\n"
          "agn_feedback_model = channels_v1\nagn_radiation_coupling = rt_transport\n"
          "agn_refinement_enabled = false\n\n[output]\nrun_name = c11_"
       << tag.str()
       << "\nsnapshot_layout = sharded\noutput_directory = integration_outputs\noutput_stem = snapshot\n"
          "restart_stem = restart\nsnapshot_interval_steps = 0\nsnapshot_interval_time_code = "
       << dt << "\nwrite_restarts = true\nrestart_interval_steps = 1\n\n[parallel]\nmpi_ranks_expected = " << size
       << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
          "decomposition_runtime_rebalance_enabled = false\n";

  core::SimulationState state;  // replicated: the startup partition takes each rank's share
  {
    const std::size_t cells = n * n * n;
    const std::size_t bh = cells;  // the black hole row, after the gas
    state.resizeParticles(cells + 1U);
    state.resizeCells(cells);
    state.resizePatches(8);
    const double dx = L / n;
    const std::size_t h = n / 2, pc = h * h * h;
    std::vector<core::GasCellIdentityRecord> identities;
    std::uint32_t i = 0;
    for (std::uint32_t p = 0; p < 8; ++p) {
      state.patches.patch_id[p] = 9101U + p;
      state.patches.first_cell[p] = i;
      state.patches.cell_count[p] = static_cast<std::uint32_t>(pc);
      state.patches.extent_x_comoving[p] = state.patches.extent_y_comoving[p] =
          state.patches.extent_z_comoving[p] = L / 2;
      state.patches.origin_x_comoving[p] = (p & 1) * L / 2;
      state.patches.origin_y_comoving[p] = ((p >> 1) & 1) * L / 2;
      state.patches.origin_z_comoving[p] = ((p >> 2) & 1) * L / 2;
      state.patches.cell_dim_x[p] = state.patches.cell_dim_y[p] = state.patches.cell_dim_z[p] = h;
      for (std::uint32_t c = 0; c < pc; ++c, ++i) {
        const std::array<double, 3> x{state.patches.origin_x_comoving[p] + (c % h + 0.5) * dx,
                                      state.patches.origin_y_comoving[p] + (c / h % h + 0.5) * dx,
                                      state.patches.origin_z_comoving[p] + (c / (h * h) + 0.5) * dx};
        state.particles.position_x_comoving[i] = state.cells.center_x_comoving[i] = x[0];
        state.particles.position_y_comoving[i] = state.cells.center_y_comoving[i] = x[1];
        state.particles.position_z_comoving[i] = state.cells.center_z_comoving[i] = x[2];
        state.particles.mass_code[i] = state.cells.mass_code[i] = rho * dx * dx * dx;
        state.particle_sidecar.particle_id[i] = state.particle_sidecar.sfc_key[i] = 9201U + i;
        state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
        state.cells.patch_index[i] = p;
        state.gas_cells.gas_cell_id[i] = 9301U + i;
        state.gas_cells.parent_particle_id[i] = 9201U + i;
        state.gas_cells.density_code[i] = rho;
        state.gas_cells.internal_energy_code[i] = 1.0;  // cold, neutral
        state.gas_cells.pressure_code[i] = rho * 2.0 / 3.0;
        state.gas_cells.temperature_code[i] = 100.0;
        state.gas_cells.sound_speed_code[i] = 1.0;
        identities.push_back({.gas_cell_id = 9301U + i, .parent_particle_id = 9201U + i,
                              .owning_patch_id = 9101U + p, .local_cell_row = i});
      }
    }
    state.particles.position_x_comoving[bh] = state.particles.position_y_comoving[bh] =
        state.particles.position_z_comoving[bh] = 0.5 * L + 0.01;
    state.particles.mass_code[bh] = 1.0e3;
    state.particle_sidecar.particle_id[bh] = state.particle_sidecar.sfc_key[bh] = 1000000U;
    state.particle_sidecar.species_tag[bh] = static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole);
    state.species.count_by_species.fill(0);
    state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = cells;
    state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kBlackHole)] = 1U;
    state.black_holes.resize(1);
    state.black_holes.particle_index[0] = static_cast<std::uint32_t>(bh);
    state.black_holes.host_cell_index[0] = 7U * static_cast<std::uint32_t>(pc);
    state.black_holes.subgrid_mass_code[0] = 1.0e3;
    state.rebuildSpeciesIndex();
    state.replaceGasCellIdentityRecords(identities);
    // The hole starts with stored radiative energy, which it emits over the
    // first interval: 5e48 photons per second of about 20 eV (1 code energy
    // unit is 1.989e43 erg).
    cosmosim::physics::BlackHoleEngineStore store(state);
    cosmosim::physics::BlackHoleEngineRecord record{};
    record.horizon_mass_code = 1.0e3;
    record.pending_radiation_energy_code = 2.5e8 * interval_myr;
    record.last_kernel_radius_proper_code = 0.2;
    store.put(1000000U, record);
    state.sidecars.upsert(store.buildBlock(state));
  }

  const auto frozen = core::loadFrozenConfigFromString(text.str(), "c11_dense_front");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::filesystem::path root = "integration_outputs/c11_" + tag.str();
  if (rank == 0) std::filesystem::remove_all(root);
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  // One step forms the front; two more, resumed from its checkpoint, run the
  // faint tail after the source has gone out.
  cosmosim::workflows::ReferenceWorkflowOptions options;
  options.dt_time_code = dt;
  options.initial_state_override = &state;
  options.max_steps_override = 1U;
  const auto first = runner.run(root / "first", options);
  if (first.restart_path.empty()) throw std::runtime_error("no checkpoint was written");
  const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  cosmosim::workflows::ReferenceWorkflowOptions resume;
  resume.dt_time_code = dt;
  resume.restart_state_override = &checkpoint;
  resume.max_steps_override = 2U;
  const auto resumed = runner.run(root / "resumed", resume);
  if (rank == 0) std::cout << "c11 " << tag.str() << ": digest " << resumed.final_state_digest << "\n";
  // The source did shine: the gas starts at x_HII = 1e-10. Cells are far
  // wider than the front, so the cell average stays small; far gas is neutral.
  core::SimulationState restored = checkpoint.state;
  const auto layout = cosmosim::physics::CompositionLayout::make(
      cosmosim::physics::compositionLayoutRequestFromConfig(frozen.config.physics));
  cosmosim::physics::restoreGasCompositionFromModuleSidecar(restored, layout);
  using Sp = cosmosim::physics::ChemicalSpecies;
  double x_max = 0.0;
  double x_min = 1.0;
  for (std::uint32_t row = 0; row < restored.cells.size(); ++row) {
    const double hi = restored.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(Sp::kHI)), row);
    const double hii = restored.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(Sp::kHII)), row);
    x_max = std::max(x_max, hii / (hi + hii));
    x_min = std::min(x_min, hii / (hi + hii));
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Allreduce(MPI_IN_PLACE, &x_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &x_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
  if (rank == 0) std::cout << "c11 " << tag.str() << ": x_HII " << x_min << " to " << x_max << "\n";
  if (!(x_max > 1.0e-6 && x_min < 1.0e-8)) {
    std::cerr << "[rank " << rank << "] FAILED: no front around the source\n";
    return 1;
  }
#else
  (void)n_h; (void)c_fraction; (void)interval_myr; (void)rank; (void)size;
#endif
  return 0;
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
  int status = 1;
  try {
    if (argc != 4) throw std::invalid_argument("usage: n_h_cm3 rt_c_fraction interval_myr");
    status = runDeck(std::atof(argv[1]), std::atof(argv[2]), std::atof(argv[3]), rank, size);
  } catch (const std::exception& e) {
    std::cerr << "[rank " << rank << "] " << e.what() << "\n";
  }
#if COSMOSIM_ENABLE_MPI
  if (status != 0 && size > 1) MPI_Abort(MPI_COMM_WORLD, status);
  MPI_Finalize();
#endif
  return status;
}
