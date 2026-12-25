// Rank-boundary ghost cells must not depend on the storage order of a patch's
// dense rows. A global 4x4x16 periodic lattice is split into eight z-slab patches,
// shared among the ranks, and every patch stores its rows z-fastest (not the x-fastest lattice
// order). The accepted gas state at 2 and 4 ranks must match the 1-rank run,
// which writes the reference file used by the multi-rank runs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "../support/multirank_snapshot_layout.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "../support/mpi_test_workspace.hpp"

namespace {

namespace core = cosmosim::core;

constexpr std::uint32_t k_nx = 4U;
constexpr std::uint32_t k_ny = 4U;
constexpr std::uint32_t k_nz = 16U;
constexpr std::uint32_t k_cells = k_nx * k_ny * k_nz;
constexpr double k_dx = 0.125;
constexpr std::uint32_t k_patches = 8U;
// Small enough that self-gravity is negligible beside the pressure gradients.
constexpr double k_density_scale = 1.0e-10;
constexpr std::size_t k_fields = 6U;  // density, vx, vy, vz, internal energy, metal mass fraction

std::string configText(int world_size, bool metal_diffusion) {
  std::ostringstream stream;
  stream << "schema_version = 1\n\n[mode]\nmode = cosmo_cube\nic_file = generated\nhydro_boundary = periodic\n\n"
         << "[cosmology]\nbox_size_x = 0.5\nbox_size_y = 0.5\nbox_size_z = 2.0\n\n"
         << "[numerics]\ntime_begin_code = 0.01\ntime_end_code = 0.0102\nmax_global_steps = 2\n"
         << "hierarchical_max_rung = 0\ntreepm_pm_grid_nx = 8\ntreepm_pm_grid_ny = 8\ntreepm_pm_grid_nz = 32\n"
         << "treepm_asmth_cells = 1.25\ntreepm_rcut_cells = 3.9\ntreepm_update_cadence_steps = 1\n\n"
         << "[physics]\nenable_cooling = " << (metal_diffusion ? "true" : "false") << "\nenable_star_formation = false\nenable_feedback = false\n"
         << "enable_stellar_evolution = false\nenable_black_hole_agn = false\nenable_tracers = false\n"
         << "enable_metal_diffusion = " << (metal_diffusion ? "true\nmetal_diffusion_model = smagorinsky\nmetal_diffusion_coefficient = 1.0\n"
                                                       "metal_species_mode = core_elements\nthermochemistry_backend = analytic_reference\nuv_background_model = none\n"
 : "false\n") << "\n"
         << "[output]\n" << cosmosim::test_support::k_multirank_snapshot_layout
         << "run_name = amr_ghost_row_order\noutput_directory = integration_outputs\noutput_stem = snapshot\n"
         << "restart_stem = restart\nsnapshot_interval_steps = 1\nwrite_restarts = true\n\n"
         << "[parallel]\nmpi_ranks_expected = " << world_size << "\n"
         << "decomposition_runtime_rebalance_enabled = false\n";
  return stream.str();
}

core::SimulationState makeState(int world_size) {
  core::SimulationState state;
  state.resizeParticles(k_cells);
  state.resizeCells(k_cells);
  constexpr std::uint32_t slab = k_nz / k_patches;
  state.resizePatches(k_patches);
  state.metadata.run_name = "amr_ghost_row_order";
  state.metadata.snapshot_stem = "snapshot";
  state.metadata.restart_stem = "restart";
  state.species.count_by_species.fill(0U);
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = k_cells;

  std::vector<core::GasCellIdentityRecord> records;
  std::uint32_t row = 0U;
  for (std::uint32_t patch = 0U; patch < k_patches; ++patch) {
    state.patches.patch_id[patch] = 9001U + patch;
    state.patches.level[patch] = 0;
    state.patches.first_cell[patch] = row;
    state.patches.cell_count[patch] = k_nx * k_ny * slab;
    const std::uint32_t owner = patch * static_cast<std::uint32_t>(world_size) / k_patches;
    state.patches.owning_rank[patch] = owner;
    state.patches.origin_x_comoving[patch] = 0.0;
    state.patches.origin_y_comoving[patch] = 0.0;
    state.patches.origin_z_comoving[patch] = k_dx * static_cast<double>(patch * slab);
    state.patches.extent_x_comoving[patch] = k_dx * k_nx;
    state.patches.extent_y_comoving[patch] = k_dx * k_ny;
    state.patches.extent_z_comoving[patch] = k_dx * static_cast<double>(slab);
    state.patches.cell_dim_x[patch] = k_nx;
    state.patches.cell_dim_y[patch] = k_ny;
    state.patches.cell_dim_z[patch] = static_cast<std::uint16_t>(slab);
    for (std::uint32_t i = 0U; i < k_nx; ++i) {
      for (std::uint32_t j = 0U; j < k_ny; ++j) {
        for (std::uint32_t k = patch * slab; k < (patch + 1U) * slab; ++k, ++row) {  // z-fastest rows
          const std::uint64_t id = 1U + i + k_nx * (j + k_ny * k);
          const double x = k_dx * (i + 0.5);
          const double y = k_dx * (j + 0.5);
          const double z = k_dx * (k + 0.5);
          const double px = 4.0 * std::numbers::pi * x;  // one period over the 0.5 box
          const double py = 4.0 * std::numbers::pi * y;
          const double pz = std::numbers::pi * z;  // one period over the 2.0 box
          const double rho = k_density_scale * (1.0 + 0.2 * std::sin(px) + 0.1 * std::sin(py) + 0.07 * std::cos(pz));
          const double internal_energy = 1.5 + 0.2 * std::cos(px + py) + 0.1 * std::sin(pz);
          const double pressure = (5.0 / 3.0 - 1.0) * rho * internal_energy;
          state.particle_sidecar.particle_id[row] = id;
          state.particle_sidecar.sfc_key[row] = row;
          state.particle_sidecar.species_tag[row] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
          state.particle_sidecar.owning_rank[row] = owner;
          state.particles.position_x_comoving[row] = x;
          state.particles.position_y_comoving[row] = y;
          state.particles.position_z_comoving[row] = z;
          state.particles.mass_code[row] = rho * k_dx * k_dx * k_dx;
          state.particles.time_bin[row] = 0U;
          state.cells.center_x_comoving[row] = x;
          state.cells.center_y_comoving[row] = y;
          state.cells.center_z_comoving[row] = z;
          state.cells.mass_code[row] = state.particles.mass_code[row];
          state.cells.patch_index[row] = patch;
          state.cells.time_bin[row] = 0U;
          state.gas_cells.density_code[row] = rho;
          state.gas_cells.pressure_code[row] = pressure;
          state.gas_cells.internal_energy_code[row] = internal_energy;
          state.gas_cells.temperature_code[row] = internal_energy;
          state.gas_cells.metal_mass_code[row] =
              (0.02 + 0.01 * std::sin(pz) + 0.005 * std::sin(py)) * state.cells.mass_code[row];
          state.gas_cells.sound_speed_code[row] = std::sqrt((5.0 / 3.0) * pressure / rho);
          state.gas_cells.velocity_x_peculiar[row] = 0.1 * std::sin(py) + 0.05 * std::cos(px);
          state.gas_cells.velocity_y_peculiar[row] = 0.08 * std::sin(pz);
          state.gas_cells.velocity_z_peculiar[row] = 0.06 * std::sin(px);
          records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 70000U + id,
              .parent_particle_id = id, .owning_patch_id = state.patches.patch_id[patch], .local_cell_row = row});
        }
      }
    }
  }
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(records));
  return state;
}

// Hydrogen, helium and oxygen lanes consistent with each cell's metal mass.
void addComposition(core::SimulationState& state, const core::SimulationConfig& config) {
  namespace ph = cosmosim::physics;
  const ph::CompositionLayout layout =
      ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(config.physics));
  ph::enableGasComposition(state, layout, {});
  auto& sidecar = state.gas_composition;
  for (std::uint32_t row = 0U; row < k_cells; ++row) {
    for (std::size_t lane = 0U; lane < sidecar.laneCount(); ++lane) sidecar.setValue(lane, row, 0.0);
    const double mass = state.cells.mass_code[row];
    const double metals = state.gas_cells.metal_mass_code[row];
    sidecar.setValue(layout.elementLane(ph::ChemicalElement::kH), row, 0.76 * (mass - metals));
    sidecar.setValue(layout.elementLane(ph::ChemicalElement::kHe), row, 0.24 * (mass - metals));
    sidecar.setValue(layout.elementLane(ph::ChemicalElement::kO), row, metals);
  }
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI && COSMOSIM_ENABLE_HDF5
  MPI_Init(nullptr, nullptr);
  int world_size = 1;
  int world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  if (argc < 2 || argc > 3 || k_patches % static_cast<std::uint32_t>(world_size) != 0U) {
    std::cerr << "usage: test_amr_ghost_row_order_mpi <reference-file> [metal-diffusion], at 1, 2, 4 or 8 ranks\n";
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  const std::filesystem::path reference_path = argv[1];
  const bool metal_diffusion = argc == 3;

  const auto config =
      core::loadFrozenConfigFromString(configText(world_size, metal_diffusion), "test_amr_ghost_row_order_mpi");
  core::SimulationState initial = makeState(world_size);
  // Multi-rank diffusion transports the element lanes, so it needs the composition sidecar.
  if (metal_diffusion) addComposition(initial, config.config);
  auto workspace = cosmosim::test_support::createMpiSharedWorkspace("cosmosim_amr_ghost_row_order");
  cosmosim::workflows::ReferenceWorkflowRunner runner(config);
  const auto report = runner.run(workspace.root() / "run", cosmosim::workflows::ReferenceWorkflowOptions{
      .write_outputs = true, .initial_state_override = &initial, .max_steps_override = 2});
  const auto restart = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);

  // Owned cells only, placed by stable gas-cell ID, then summed across ranks.
  std::vector<double> local(k_cells * k_fields, 0.0);
  std::vector<double> local_count(k_cells, 0.0);
  const core::SimulationState& state = restart.state;
  for (std::size_t p = 0U; p < state.patches.size(); ++p) {
    if (state.patches.owning_rank[p] != static_cast<std::uint32_t>(world_rank)) continue;
    for (std::uint32_t offset = 0U; offset < state.patches.cell_count[p]; ++offset) {
      const std::size_t row = state.patches.first_cell[p] + offset;
      const std::size_t cell = state.gas_cells.gas_cell_id[row] - 70001U;
      const std::array<double, k_fields> values{state.gas_cells.density_code[row] / k_density_scale,
          state.gas_cells.velocity_x_peculiar[row], state.gas_cells.velocity_y_peculiar[row],
          state.gas_cells.velocity_z_peculiar[row], state.gas_cells.internal_energy_code[row],
          state.gas_cells.metal_mass_code[row] / state.cells.mass_code[row]};
      std::copy(values.begin(), values.end(), local.begin() + static_cast<std::ptrdiff_t>(cell * k_fields));
      local_count[cell] += 1.0;
    }
  }
  std::vector<double> global(local.size(), 0.0);
  std::vector<double> global_count(k_cells, 0.0);
  MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(local_count.data(), global_count.data(), static_cast<int>(k_cells), MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);

  int failures = 0;
  for (const double count : global_count) failures += count == 1.0 ? 0 : 1;
  if (world_size == 1) {
    std::ofstream out(reference_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(global.data()),
              static_cast<std::streamsize>(global.size() * sizeof(double)));
    failures += out ? 0 : 1;
  } else {
    std::vector<double> reference(global.size(), 0.0);
    std::ifstream in(reference_path, std::ios::binary);
    in.read(reinterpret_cast<char*>(reference.data()),
            static_cast<std::streamsize>(reference.size() * sizeof(double)));
    failures += in ? 0 : 1;
    double worst = 0.0;
    for (std::size_t i = 0U; i < global.size(); ++i) worst = std::max(worst, std::abs(global[i] - reference[i]));
    if (world_rank == 0) std::cout << "ranks=" << world_size << " max |difference| from 1 rank = " << worst << '\n';
    failures += worst <= 1.0e-10 ? 0 : 1;
    // The comparison means nothing unless ghost cells really crossed ranks.
    const std::uint64_t received = cosmosim::parallel::MpiContext{}.allreduceSumUint64(
        report.final_hydro_directed_amr_patch_cell_records_received);
    if (world_rank == 0) std::cout << "remote ghost cell records = " << received << '\n';
    failures += received > 0U ? 0 : 1;
  }
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
  return failures == 0 ? 0 : 1;
#else
  (void)argc;
  (void)argv;
  return 0;
#endif
}
