// Lifecycle harness on a .param.txt gas deck: AMR regrid, 1/2/4 ranks, a
// rejected and retried step, restart and snapshot readback.
//
// The fault modes break one stage on purpose and must fail; they are registered
// as tests that expect that failure.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <hdf5.h>
#include <mpi.h>

#include "../support/lifecycle_harness.hpp"
#include "../support/test_require.hpp"

namespace lc = cosmosim::test_support::lifecycle;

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

// Gas mass of the whole box: cell mass is conserved by hydro and by AMR
// transfer with open boundaries over these few short steps.
double gasMass(const lc::Record& record) {
  double mass = 0.0;
  for (const auto& [key, value] : record) {
    if (key.first == "cell.mass") mass += value;
  }
  return mass;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string fault = argc > 2 && std::string(argv[2]) != "compare" ? argv[2] : "";

  lc::LifecycleCase test_case;
  test_case.name = "lifecycle_amr_gas";
  test_case.deck = CHUI_LIFECYCLE_DECK_DIR "/amr_gas.param.txt";
  test_case.write_inputs = writeGasIc;
  test_case.dt_time_code = 1.0e-10;
  test_case.steps = 4;
  test_case.restart_step = 2;
  test_case.retry_step = 1;  // the step that regrids
  // Rank counts change the order of reductions and FFT sums, so values agree to
  // round-off, not bit for bit (largest measured difference 3.3e-12).
  test_case.ranks.fallback.relative = 1.0e-11;
  test_case.refusals.push_back({.name = "memory_budget",
                                .overrides = {{"parallel", "process_memory_budget_bytes", "1048576"}},
                                .message = "memory reservation rejected"});
  double initial_mass = 0.0;
  test_case.check = [&initial_mass](const lc::StageView& view) {
    const double mass = gasMass(view.global);
    if (view.label == "direct") initial_mass = mass;
    CHUI_REQUIRE(std::abs(mass - initial_mass) <= 1.0e-6 * initial_mass);
  };

  // Breaking a stage on purpose: each of these must fail.
  if (fault == "break_regrid") {
    test_case.overrides.push_back({"numerics", "amr_regrid_mode", "off"});
  } else if (fault == "break_retry") {
    test_case.retry_points = {cosmosim::workflows::GlobalStepTestRejectPoint::kAfterStarFormation};
  } else if (fault == "break_ranks") {
    // A result that depends on the rank count. Every run at one rank count
    // agrees with itself, so only the comparison of rank counts can see it.
    test_case.record_extra = [](const cosmosim::io::RestartReadResult&, lc::Record& record) {
      int rank = 0;
      int size = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      MPI_Comm_size(MPI_COMM_WORLD, &size);
      if (rank == 0) record[{"self_test.rank_count", "run"}] = size;  // one entry per run
    };
  } else if (!fault.empty()) {
    // One value of one product is moved, on rank 0.
    test_case.damage_for_self_test = [fault](const std::string& label, int /*world_size*/,
                                             cosmosim::io::RestartReadResult& checkpoint,
                                             cosmosim::io::SnapshotReadResult& snapshot) {
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank != 0) return;
      const auto nudge = [](double& value) { value = std::nextafter(value, 2.0 * value); };
      // The resume must start from a different conserved state.
      if (fault == "break_restart" && label == "restart_opening") {
        checkpoint.state.gas_cells.density_code.at(0) *= 1.0 + 1.0e-9;
      } else if (fault == "break_readback" && label == "direct") {
        nudge(snapshot.state.gas_cells.density_code.at(0));
      }
    };
  }
  return lc::runLifecycle(test_case, argc, argv);
}
