// BAR-H01: no parameter-file run takes the fixed-Cartesian (uniform) hydro path,
// whose allocations are not admitted. Startup gives every Cartesian gas state a
// root AMR patch (materializeRootHydroPatchIfMissing), fresh or resumed, so the
// serial run below, with no AMR key, must use the production AMR path.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <hdf5.h>
#include <mpi.h>

#include "cosmosim/core/config.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/test_require.hpp"

namespace {

void writeAttribute(hid_t group, const char* name, hid_t type, const void* value, hsize_t count) {
  const hid_t space = count == 0U ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &count, nullptr);
  const hid_t attribute = H5Acreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(attribute >= 0 && H5Awrite(attribute, type, value) >= 0);
  H5Aclose(attribute);
  H5Sclose(space);
}

void writeDataset(hid_t group, const char* name, hid_t type, const void* values, hsize_t rows, hsize_t columns) {
  const std::array<hsize_t, 2> shape{rows, columns};
  const hid_t space = H5Screate_simple(columns == 1U ? 1 : 2, shape.data(), nullptr);
  const hid_t dataset = H5Dcreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(dataset >= 0 && H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0);
  H5Dclose(dataset);
  H5Sclose(space);
}

// 8^3 gas particles on a lattice, converging along x with a density gradient,
// and 4^3 dark matter particles.
void writeGasIc(const std::filesystem::path& directory) {
  constexpr std::uint32_t n = 8U;
  constexpr double box = 0.002;  // kpc
  constexpr double dx = box / n;
  constexpr std::size_t count = static_cast<std::size_t>(n) * n * n;
  std::vector<double> position;
  std::vector<double> velocity;
  std::vector<double> mass;
  std::vector<double> density;
  const std::vector<double> energy(count, 1.0e-3);
  std::vector<std::uint64_t> id;
  for (std::uint32_t k = 0; k < n; ++k) {
    for (std::uint32_t j = 0; j < n; ++j) {
      for (std::uint32_t i = 0; i < n; ++i) {
        const double x = (i + 0.5) * dx;
        const double rho = 8.0e16 * (1.0 + 0.25 * x / box);
        position.insert(position.end(), {x, (j + 0.5) * dx, (k + 0.5) * dx});
        velocity.insert(velocity.end(), {x < 0.5 * box ? 1.0 : -1.0, 0.0, 0.0});
        mass.push_back(rho * dx * dx * dx);
        density.push_back(rho);
        id.push_back(1U + id.size());  // gas IDs 1..512
      }
    }
  }
  const hid_t file =
      H5Fcreate((directory / "amr_gas_ics.hdf5").c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t header = H5Gcreate2(file, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  const std::array<std::uint32_t, 6> here{count, 64, 0, 0, 0, 0};
  const std::array<std::uint64_t, 6> total{count, 64, 0, 0, 0, 0};
  const std::array<double, 6> mass_table{};
  const double one = 1.0;
  const double zero = 0.0;
  const std::int32_t files = 1;
  const double omega_matter = 0.31;
  const double omega_lambda = 0.69;
  const double hubble = 0.677;
  writeAttribute(header, "NumPart_ThisFile", H5T_NATIVE_UINT32, here.data(), 6);
  writeAttribute(header, "NumPart_Total", H5T_NATIVE_UINT64, total.data(), 6);
  writeAttribute(header, "MassTable", H5T_NATIVE_DOUBLE, mass_table.data(), 6);
  writeAttribute(header, "Time", H5T_NATIVE_DOUBLE, &one, 0);
  writeAttribute(header, "Redshift", H5T_NATIVE_DOUBLE, &zero, 0);
  writeAttribute(header, "BoxSize", H5T_NATIVE_DOUBLE, &box, 0);
  writeAttribute(header, "NumFilesPerSnapshot", H5T_NATIVE_INT32, &files, 0);
  writeAttribute(header, "Omega0", H5T_NATIVE_DOUBLE, &omega_matter, 0);
  writeAttribute(header, "OmegaLambda", H5T_NATIVE_DOUBLE, &omega_lambda, 0);
  writeAttribute(header, "HubbleParam", H5T_NATIVE_DOUBLE, &hubble, 0);
  H5Gclose(header);
  const hid_t gas = H5Gcreate2(file, "PartType0", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  writeDataset(gas, "Coordinates", H5T_NATIVE_DOUBLE, position.data(), count, 3);
  writeDataset(gas, "Velocities", H5T_NATIVE_DOUBLE, velocity.data(), count, 3);
  writeDataset(gas, "ParticleIDs", H5T_NATIVE_UINT64, id.data(), count, 1);
  writeDataset(gas, "Masses", H5T_NATIVE_DOUBLE, mass.data(), count, 1);
  writeDataset(gas, "Density", H5T_NATIVE_DOUBLE, density.data(), count, 1);
  writeDataset(gas, "InternalEnergy", H5T_NATIVE_DOUBLE, energy.data(), count, 1);
  H5Gclose(gas);
  std::vector<double> dm_position;
  std::vector<std::uint64_t> dm_id;
  for (std::uint32_t k = 0; k < 4U; ++k) {
    for (std::uint32_t j = 0; j < 4U; ++j) {
      for (std::uint32_t i = 0; i < 4U; ++i) {
        dm_position.insert(dm_position.end(), {(i + 0.3) * 2.0 * dx, (j + 0.3) * 2.0 * dx, (k + 0.3) * 2.0 * dx});
        dm_id.push_back(1001U + dm_id.size());
      }
    }
  }
  const std::vector<double> dm_velocity(dm_position.size(), 0.0);
  const std::vector<double> dm_mass(dm_id.size(), 1.0e6);
  const hid_t dm = H5Gcreate2(file, "PartType1", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  writeDataset(dm, "Coordinates", H5T_NATIVE_DOUBLE, dm_position.data(), dm_id.size(), 3);
  writeDataset(dm, "Velocities", H5T_NATIVE_DOUBLE, dm_velocity.data(), dm_id.size(), 3);
  writeDataset(dm, "ParticleIDs", H5T_NATIVE_UINT64, dm_id.data(), dm_id.size(), 1);
  writeDataset(dm, "Masses", H5T_NATIVE_DOUBLE, dm_mass.data(), dm_id.size(), 1);
  H5Gclose(dm);
  CHUI_REQUIRE(H5Fclose(file) >= 0);
}

const char* const k_deck = R"DECK(schema_version = 1

[units]
length_unit = kpc
mass_unit = msun
velocity_unit = km_s
coordinate_frame = physical

[mode]
mode = isolated_galaxy
ic_file = amr_gas_ics.hdf5
ic_convention = gadget_arepo_bridge_v1
ic_bridge_source_length_unit_to_si = 3.0856775814913673e19
ic_bridge_source_mass_unit_to_si = 1.98847e30
ic_bridge_source_velocity_unit_to_si = 1000
ic_bridge_coordinate_frame = comoving
ic_bridge_velocity_convention = physical_peculiar
ic_bridge_length_hubble_exponent = 0
ic_bridge_length_scale_factor_exponent = 0
ic_bridge_mass_hubble_exponent = 0
ic_bridge_mass_scale_factor_exponent = 0
ic_bridge_velocity_hubble_exponent = 0
ic_bridge_velocity_scale_factor_exponent = 0
zoom_high_res_region = false
hydro_boundary = open
gravity_boundary = isolated_monopole

[cosmology]
box_size = 0.002 kpc

[numerics]
time_begin_code = 0.0
time_end_code = 0.00000001
max_global_steps = 4
hierarchical_max_rung = 0
global_step_max_retries = 0
treepm_pm_grid = 8
treepm_enable_window_deconvolution = false
treepm_update_cadence_steps = 1
treepm_allow_diagnostic_naive_dft = true
gravity_softening = 0.00001 kpc

[physics]
enable_cooling = false
enable_star_formation = false
enable_stellar_evolution = false
enable_feedback = false
enable_black_hole_agn = false
enable_tracers = false

[output]
run_name = fixed_grid_gate
output_directory = out
output_stem = snapshot
restart_stem = restart
snapshot_interval_steps = 1
write_restarts = true

[parallel]
mpi_ranks_expected = 1
omp_threads = 1
gpu_devices = 0
deterministic_reduction = true
decomposition_runtime_rebalance_enabled = false
)DECK";

void requireProductionAmrPath(const cosmosim::workflows::ReferenceWorkflowReport& report) {
  CHUI_REQUIRE(report.completed_steps > 0U);
  std::ifstream in(report.profiler_json_path);
  const std::string profile((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  CHUI_REQUIRE(profile.find("hydro.amr.geometry_retained") != std::string::npos);
  CHUI_REQUIRE(profile.find("hydro_uniform_path_steps") == std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "chui_hydro_fixed_grid_gate";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    writeGasIc(root);
    std::filesystem::current_path(root);
    const auto frozen = cosmosim::core::loadFrozenConfigFromString(k_deck, "fixed_grid_gate");
    const cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
    const auto first = runner.run(root, {.dt_time_code = 1.0e-10, .write_outputs = true, .max_steps_override = 2U});
    requireProductionAmrPath(first);
    const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
    requireProductionAmrPath(runner.run(root / "resumed", {.dt_time_code = 1.0e-10, .write_outputs = true, .restart_state_override = &checkpoint}));
    std::filesystem::current_path(std::filesystem::temp_directory_path());
    std::filesystem::remove_all(root);
  }
  MPI_Finalize();
  return 0;
}
