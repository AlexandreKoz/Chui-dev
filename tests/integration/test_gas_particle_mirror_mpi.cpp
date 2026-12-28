// A gas particle mirrors the mass and velocity of its gas cell. Startup places a
// patch and the particles of its cells independently, so on 2 and 4 ranks many
// particles live on another rank than their cell. After an accepted step every
// particle must still match its cell. A second case splits one parent's cells
// over several ranks, as refinement can.
#include <cstdio>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "../support/multirank_snapshot_layout.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "workflows/internal/gas_cell_ownership.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "../support/mpi_test_workspace.hpp"

namespace {

namespace core = cosmosim::core;

constexpr std::uint32_t k_nx = 4U;
constexpr std::uint32_t k_ny = 4U;
constexpr std::uint32_t k_nz = 16U;
constexpr std::uint32_t k_patches = 1U;
constexpr std::size_t k_cells = k_nx * k_ny * k_nz;
constexpr double k_dx = 0.125;
constexpr double k_density_scale = 1.0e-10;

std::string configText(int world_size) {
  std::ostringstream stream;
  stream << "schema_version = 1\n\n[mode]\nmode = cosmo_cube\nic_file = generated\nhydro_boundary = periodic\n\n"
         << "[cosmology]\nbox_size_x = 0.5\nbox_size_y = 0.5\nbox_size_z = 2.0\n\n"
         << "[numerics]\ntime_begin_code = 0.01\ntime_end_code = 0.0102\nmax_global_steps = 2\n"
         << "hierarchical_max_rung = 0\ntreepm_pm_grid_nx = 8\ntreepm_pm_grid_ny = 8\ntreepm_pm_grid_nz = 32\n"
         << "treepm_asmth_cells = 1.25\ntreepm_rcut_cells = 3.9\ntreepm_update_cadence_steps = 1\n\n"
         << "[physics]\nenable_cooling = false\nenable_star_formation = false\nenable_feedback = false\n"
         << "enable_stellar_evolution = false\nenable_black_hole_agn = false\nenable_tracers = false\n\n"
         << "[output]\n" << cosmosim::test_support::k_multirank_snapshot_layout
         << "run_name = gas_particle_mirror\noutput_directory = integration_outputs\noutput_stem = snapshot\n"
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
  state.metadata.run_name = "gas_particle_mirror";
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
    const std::uint32_t owner = 0U * static_cast<std::uint32_t>(world_size);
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

// Rank 0 holds parent particle 5 and no cells; every other rank holds one of its
// cells (mass = rank, x velocity = 10 * rank).
[[nodiscard]] bool splitLineageSumsOverRanks(int world_size, int world_rank) {
  core::SimulationState state;
  if (world_rank == 0) {
    state.resizeParticles(1U);
    state.particle_sidecar.particle_id[0] = 5U;
    state.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
    state.particle_sidecar.owning_rank[0] = 0U;
    state.particles.mass_code[0] = 100.0;
    state.species.count_by_species.fill(0U);
    state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = 1U;
    state.rebuildSpeciesIndex();
  } else {
    state.resizeCells(1U);
    state.resizePatches(1U);
    state.patches.patch_id[0] = 100U + static_cast<std::uint64_t>(world_rank);
    state.patches.first_cell[0] = 0U;
    state.patches.cell_count[0] = 1U;
    state.patches.owning_rank[0] = static_cast<std::uint32_t>(world_rank);
    state.cells.patch_index[0] = 0U;
    state.cells.mass_code[0] = static_cast<double>(world_rank);
    state.gas_cells.velocity_x_peculiar[0] = 10.0 * world_rank;
    state.gas_cells.gas_cell_id[0] = 200U + static_cast<std::uint64_t>(world_rank);
    state.gas_cells.parent_particle_id[0] = 5U;
    state.replaceGasCellIdentityRecords({{.gas_cell_id = state.gas_cells.gas_cell_id[0], .parent_particle_id = 5U,
                                          .owning_patch_id = state.patches.patch_id[0], .local_cell_row = 0U}});
  }
  core::MemoryGovernor governor({.hard_limit_bytes = 1U << 20U});
  cosmosim::workflows::internal::reconcileParentParticleCompatibilityMirrors(
      state, cosmosim::parallel::MpiContext{}, &governor, "split lineage test");
  if (world_rank != 0 || world_size == 1) return true;
  // Rank 0 has particles and no cells: its row map is still admitted first.
  bool row_map_admitted = false;
  for (const core::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
    if (owner.label == "parallel.parent_particle_mirror.local" && owner.peak_live_bytes != 0U) {
      row_map_admitted = true;
    }
  }
  if (!row_map_admitted) {
    std::fprintf(stderr, "particle row map built without a memory reservation\n");
    return false;
  }
  double mass = 0.0;
  double momentum = 0.0;
  for (int rank = 1; rank < world_size; ++rank) {
    mass += rank;
    momentum += 10.0 * rank * rank;
  }
  return state.particles.mass_code[0] == mass && state.particles.velocity_x_peculiar[0] == momentum / mass;
}

}  // namespace

int main() {
#if COSMOSIM_ENABLE_MPI && COSMOSIM_ENABLE_HDF5
  MPI_Init(nullptr, nullptr);
  int world_size = 1;
  int world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  const bool split_ok = splitLineageSumsOverRanks(world_size, world_rank);
  const core::SimulationState initial = makeState(world_size);
  auto workspace = cosmosim::test_support::createMpiSharedWorkspace("cosmosim_gas_particle_mirror");
  cosmosim::workflows::ReferenceWorkflowRunner runner(
      core::loadFrozenConfigFromString(configText(world_size), "test_gas_particle_mirror_mpi"));
  const auto report = runner.run(workspace.root() / "run", cosmosim::workflows::ReferenceWorkflowOptions{
      .write_outputs = true, .initial_state_override = &initial, .max_steps_override = 2});
  const auto restart = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  const core::SimulationState& state = restart.state;

  // Per gas lineage: particle and cell mass and x velocity, and owning rank + 1.
  constexpr std::size_t k_fields = 6U;
  std::vector<double> local(k_cells * k_fields, 0.0);
  std::vector<double> global(local.size(), 0.0);
  for (std::size_t row = 0U; row < state.cells.size(); ++row) {
    const std::size_t i = (state.gas_cells.gas_cell_id[row] - 70001U) * k_fields;
    local[i] = state.cells.mass_code[row];
    local[i + 1U] = state.gas_cells.velocity_x_peculiar[row];
    local[i + 2U] = world_rank + 1;
  }
  for (std::size_t p = 0U; p < state.particles.size(); ++p) {
    const std::size_t i = (state.particle_sidecar.particle_id[p] - 1U) * k_fields;
    local[i + 3U] = state.particles.mass_code[p];
    local[i + 4U] = state.particles.velocity_x_peculiar[p];
    local[i + 5U] = world_rank + 1;
  }
  MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  std::size_t separated = 0U;
  std::size_t stale = 0U;
  std::size_t changed = 0U;
  for (std::size_t c = 0U; c < k_cells; ++c) {
    const double* v = &global[c * k_fields];
    separated += v[2] != v[5] ? 1U : 0U;
    stale += (v[3] != v[0] || std::abs(v[4] - v[1]) > 1.0e-15) ? 1U : 0U;
    changed += v[0] != initial.cells.mass_code[c] ? 1U : 0U;
  }
  const bool failed = !split_ok || stale != 0U || changed == 0U || (world_size > 1 && separated == 0U);
  if (world_rank == 0) {
    std::cout << "ranks=" << world_size << " separated=" << separated << " stale=" << stale
              << " cells with changed mass=" << changed
              << " split lineage ok=" << split_ok << '\n';
  }
  MPI_Finalize();
  return failed ? 1 : 0;
#else
  return 0;
#endif
}
