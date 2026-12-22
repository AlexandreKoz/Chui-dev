#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "../support/multirank_snapshot_layout.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#include "../support/mpi_test_workspace.hpp"
#endif

namespace {

// Patch 9001 (one unit cube, parentless gas) and patch 9002 (two unit cubes,
// every cell sharing parent particle 5001) tile the 3x1x1 periodic box. Four
// cells per unit length keep every extent wider than the PPM stencil.
constexpr std::uint16_t k_unit_cells = 4U;
constexpr std::uint32_t k_parentless_cells = 64U;
constexpr std::uint32_t k_shared_parent_cells = 128U;
constexpr std::uint32_t k_cell_count = k_parentless_cells + k_shared_parent_cells;

std::string configText(int world_size) {
  std::ostringstream stream;
  stream << "schema_version = 1\n\n";
  stream << "[mode]\n";
  stream << "mode = cosmo_cube\n";
  stream << "ic_file = generated\n\n";
  // Periodic AMR hydro requires the leaves to tile the whole box.
  stream << "[cosmology]\nbox_size_x = 3.0\nbox_size_y = 1.0\nbox_size_z = 1.0\n\n";
  stream << "[numerics]\n";
  stream << "time_begin_code = 0.01\n";
  stream << "time_end_code = 0.0103\n";
  stream << "max_global_steps = 2\n";
  stream << "hierarchical_max_rung = 0\n";
  stream << "treepm_pm_grid_nx = 24\ntreepm_pm_grid_ny = 8\ntreepm_pm_grid_nz = 8\n";
  stream << "treepm_asmth_cells = 1.25\n";
  // This ownership test uses a deliberately small mesh; keep r_cut < L/2.
  stream << "treepm_rcut_cells = 3.9\n";
  stream << "treepm_update_cadence_steps = 1\n\n";
  // This fixture qualifies migration/identity conservation, not source
  // physics.  The global defaults enable cooling/SF/feedback/evolution, which
  // legitimately change gas and metal mass between checkpoints.
  stream << "[physics]\n";
  stream << "enable_cooling = false\n";
  stream << "enable_star_formation = false\n";
  stream << "enable_feedback = false\n";
  stream << "enable_stellar_evolution = false\n";
  stream << "enable_black_hole_agn = false\n";
  stream << "enable_tracers = false\n";
  stream << "enable_metal_diffusion = false\n\n";
  stream << "[output]\n" << cosmosim::test_support::k_multirank_snapshot_layout;
  stream << "run_name = distributed_gas_cell_migration_mpi\n";
  stream << "output_directory = integration_outputs\n";
  stream << "output_stem = snapshot\n";
  stream << "restart_stem = restart\n";
  stream << "snapshot_interval_steps = 1\n";
  stream << "write_restarts = true\n\n";
  stream << "[parallel]\n";
  stream << "mpi_ranks_expected = " << world_size << "\n";
  stream << "decomposition_runtime_rebalance_enabled = true\n";
  stream << "decomposition_rebalance_imbalance_trigger = 1.0\n";
  stream << "decomposition_rebalance_memory_trigger = 1.0\n";
  stream << "decomposition_rebalance_max_migrated_load_fraction = 1.0\n";
  return stream.str();
}

cosmosim::core::SimulationState makeState() {
  namespace core = cosmosim::core;
  core::SimulationState state;
  state.resizeParticles(2);
  state.resizeCells(k_cell_count);
  state.resizePatches(2);
  state.metadata.run_name = "distributed_gas_cell_migration_mpi";
  state.metadata.snapshot_stem = "snapshot";
  state.metadata.restart_stem = "restart";

  state.species.count_by_species.fill(0U);
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = 1U;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kDarkMatter)] = 1U;

  state.particle_sidecar.particle_id = {5001U, 6001U};
  state.particle_sidecar.sfc_key = {10U, 90U};
  state.particle_sidecar.species_tag = {
      static_cast<std::uint32_t>(core::ParticleSpecies::kGas),
      static_cast<std::uint32_t>(core::ParticleSpecies::kDarkMatter)};
  state.particle_sidecar.owning_rank = {0U, 0U};
  state.particles.position_x_comoving = {2.0, 0.25};
  state.particles.position_y_comoving = {0.50, 0.50};
  state.particles.position_z_comoving = {0.50, 0.50};
  state.particles.mass_code = {2.0, 4.0};
  state.rebuildSpeciesIndex();

  state.patches.patch_id = {9001U, 9002U};
  state.patches.level = {0, 0};
  state.patches.first_cell = {0U, k_parentless_cells};
  state.patches.cell_count = {k_parentless_cells, k_shared_parent_cells};
  state.patches.owning_rank = {0U, 0U};
  state.patches.origin_x_comoving = {0.0, 1.0};
  state.patches.origin_y_comoving = {0.0, 0.0};
  state.patches.origin_z_comoving = {0.0, 0.0};
  state.patches.extent_x_comoving = {1.0, 2.0};
  state.patches.extent_y_comoving = {1.0, 1.0};
  state.patches.extent_z_comoving = {1.0, 1.0};
  state.patches.cell_dim_x = {k_unit_cells, 2U * k_unit_cells};
  state.patches.cell_dim_y = {k_unit_cells, k_unit_cells};
  state.patches.cell_dim_z = {k_unit_cells, k_unit_cells};

  std::vector<core::GasCellIdentityRecord> records;
  records.reserve(k_cell_count);
  for (std::uint32_t row = 0; row < k_cell_count; ++row) {
    const std::uint32_t patch = row < k_parentless_cells ? 0U : 1U;
    const std::uint32_t local = row - state.patches.first_cell[patch];
    const std::uint32_t nx = state.patches.cell_dim_x[patch];
    const std::uint32_t ny = state.patches.cell_dim_y[patch];
    const double cell_dx = state.patches.extent_x_comoving[patch] / static_cast<double>(nx);
    const double cell_dy = state.patches.extent_y_comoving[patch] / static_cast<double>(ny);
    const double cell_dz = state.patches.extent_z_comoving[patch] /
        static_cast<double>(state.patches.cell_dim_z[patch]);
    state.cells.center_x_comoving[row] =
        state.patches.origin_x_comoving[patch] + (static_cast<double>(local % nx) + 0.5) * cell_dx;
    state.cells.center_y_comoving[row] = (static_cast<double>((local / nx) % ny) + 0.5) * cell_dy;
    state.cells.center_z_comoving[row] = (static_cast<double>(local / (nx * ny)) + 0.5) * cell_dz;
    // Three unit cubes with distinct density and pressure.
    const auto cube = static_cast<std::size_t>(state.cells.center_x_comoving[row]);
    const double density = std::array{1.0, 1.2, 0.9}[cube];
    const double cell_volume = cell_dx * cell_dy * cell_dz;
    state.cells.mass_code[row] = density * cell_volume;
    state.cells.patch_index[row] = patch;
    state.gas_cells.density_code[row] = density;
    state.gas_cells.pressure_code[row] = 1.0 + 0.1 * static_cast<double>(cube);
    state.gas_cells.internal_energy_code[row] = 2.5;
    state.gas_cells.temperature_code[row] = 1.0;
    state.gas_cells.sound_speed_code[row] = 1.0;
    state.gas_cells.metal_mass_code[row] = 0.02 * state.cells.mass_code[row];
    records.push_back(core::GasCellIdentityRecord{
        .gas_cell_id = 8001U + row,
        .parent_particle_id = patch == 0U ? std::nullopt : std::optional<std::uint64_t>{5001U},
        .owning_patch_id = state.patches.patch_id[patch],
        .local_cell_row = row,
    });
  }
  state.replaceGasCellIdentityRecords(std::move(records));
  assert(state.validateOwnershipInvariants());
  return state;
}

}  // namespace

int main() {
#if COSMOSIM_ENABLE_MPI && COSMOSIM_ENABLE_HDF5
  MPI_Init(nullptr, nullptr);
  int world_size = 1;
  int world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  if (world_size != 2) {
    MPI_Finalize();
    return 0;
  }

  // The serialized migration wire format is larger than this ceiling even for
  // an empty peer packet, so production migration must execute more than one
  // bounded Alltoallv payload round without changing ownership/identity truth.
  assert(::setenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES", "256", 1) == 0);

  const auto frozen = cosmosim::core::loadFrozenConfigFromString(
      configText(world_size),
      "test_distributed_gas_cell_migration_mpi");
  const auto initial_state = makeState();
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  auto workspace = cosmosim::test_support::createMpiSharedWorkspace(
      "cosmosim_distributed_gas_cell_migration_mpi");
  const std::filesystem::path& root = workspace.root();
  const auto first_report = runner.run(
      root / "first",
      cosmosim::workflows::ReferenceWorkflowOptions{
          .write_outputs = true,
          .initial_state_override = &initial_state,
          .max_steps_override = 1});
  assert(first_report.restart_roundtrip_ok);
  const auto first_restart = cosmosim::io::readRestartCheckpointHdf5(first_report.restart_path);
  first_restart.state.requireGasCellIdentityMapCoversDenseRows("distributed gas-cell MPI first restart");

  const bool has_parentless = first_restart.state.gas_cell_identity.findByGasCellId(8001U) != nullptr;
  const bool has_shared_parent =
      first_restart.state.gas_cell_identity.rowsForParentParticleId(5001U).size() == k_shared_parent_cells;
  const std::uint64_t global_parentless = cosmosim::parallel::MpiContext{}.allreduceSumUint64(has_parentless ? 1U : 0U);
  const std::uint64_t global_shared_parent =
      cosmosim::parallel::MpiContext{}.allreduceSumUint64(has_shared_parent ? 1U : 0U);
  assert(global_parentless == 1U);
  assert(global_shared_parent == 1U);

  const auto resumed_report = runner.run(
      root / "resumed",
      cosmosim::workflows::ReferenceWorkflowOptions{
          .write_outputs = true,
          .restart_state_override = &first_restart,
          .max_steps_override = 1});
  assert(resumed_report.restart_roundtrip_ok);
  const auto resumed_restart = cosmosim::io::readRestartCheckpointHdf5(resumed_report.restart_path);
  resumed_restart.state.requireGasCellIdentityMapCoversDenseRows("distributed gas-cell MPI resumed restart");

  const std::uint64_t local_cell_count = resumed_restart.state.cells.size();
  const std::uint64_t global_cell_count = cosmosim::parallel::MpiContext{}.allreduceSumUint64(local_cell_count);
  assert(global_cell_count == k_cell_count);
  double local_metal_mass = 0.0;
  for (const double metal_mass_code : resumed_restart.state.gas_cells.metal_mass_code) {
    local_metal_mass += metal_mass_code;
  }
  const double global_metal_mass = cosmosim::parallel::MpiContext{}.allreduceSumDouble(local_metal_mass);
  double expected_global_metal_mass = 0.0;
  for (const double metal_mass_code : initial_state.gas_cells.metal_mass_code) {
    expected_global_metal_mass += metal_mass_code;
  }
  if (!(std::abs(global_metal_mass - expected_global_metal_mass) < 1.0e-12)) {
    std::fprintf(stderr,
        "gas-cell migration metal mass: rank=%d local=%.17g global=%.17g "
        "initial_expected=%.17g delta=%.17g\n", world_rank,
        local_metal_mass, global_metal_mass, expected_global_metal_mass,
        global_metal_mass - expected_global_metal_mass);
  }
  assert(std::abs(global_metal_mass - expected_global_metal_mass) < 1.0e-12);
  assert(::unsetenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES") == 0);
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
#endif
  return 0;
}
