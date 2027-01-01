// B13: ideal MHD with the effective multiphase ISM through the lifecycle
// harness: a .param.txt deck on 1, 2 and 4 ranks with AMR regrid, a rejected
// and retried step, restart, snapshot readback and a memory refusal.
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <hdf5.h>

#include "../support/lifecycle_gas_ic.hpp"
#include "../support/lifecycle_harness.hpp"
#include "../support/test_require.hpp"

namespace lc = cosmosim::test_support::lifecycle;

namespace {

// 16^3 gas particles (the smallest root grid the MHD memory limit admits on
// these rank counts) converging along x with a density gradient.
void writeIc(const std::filesystem::path& directory) {
  constexpr std::uint32_t n = 16U;
  constexpr double box = 1.0;  // kpc
  constexpr double dx = box / n;
  constexpr std::size_t count = static_cast<std::size_t>(n) * n * n;
  std::vector<double> position;
  std::vector<double> velocity;
  std::vector<double> mass;
  std::vector<double> density;
  const std::vector<double> energy(count, 100.0);  // (km/s)^2
  std::vector<std::uint64_t> id;
  for (std::uint32_t k = 0; k < n; ++k) {
    for (std::uint32_t j = 0; j < n; ++j) {
      for (std::uint32_t i = 0; i < n; ++i) {
        const double x = (i + 0.5) * dx;
        const double rho = 3.0e7 * (1.0 + 0.25 * x / box);
        position.insert(position.end(), {x, (j + 0.5) * dx, (k + 0.5) * dx});
        velocity.insert(velocity.end(), {x < 0.5 * box ? 1.0 : -1.0, 0.0, 0.0});
        mass.push_back(rho * dx * dx * dx);
        density.push_back(rho);
        id.push_back(1U + id.size());
      }
    }
  }
  const hid_t file = H5Fcreate((directory / "mhd_ism_ics.hdf5").c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t header = H5Gcreate2(file, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  const std::array<std::uint32_t, 6> here{count, 0, 0, 0, 0, 0};
  const std::array<std::uint64_t, 6> total{count, 0, 0, 0, 0, 0};
  const std::array<double, 6> mass_table{};
  const double one = 1.0;
  const double zero = 0.0;
  const std::int32_t files = 1;
  const double omega_matter = 0.31;
  const double omega_lambda = 0.69;
  const double hubble = 0.677;
  lc::writeAttribute(header, "NumPart_ThisFile", H5T_NATIVE_UINT32, here.data(), 6);
  lc::writeAttribute(header, "NumPart_Total", H5T_NATIVE_UINT64, total.data(), 6);
  lc::writeAttribute(header, "MassTable", H5T_NATIVE_DOUBLE, mass_table.data(), 6);
  lc::writeAttribute(header, "Time", H5T_NATIVE_DOUBLE, &one, 0);
  lc::writeAttribute(header, "Redshift", H5T_NATIVE_DOUBLE, &zero, 0);
  lc::writeAttribute(header, "BoxSize", H5T_NATIVE_DOUBLE, &box, 0);
  lc::writeAttribute(header, "NumFilesPerSnapshot", H5T_NATIVE_INT32, &files, 0);
  lc::writeAttribute(header, "Omega0", H5T_NATIVE_DOUBLE, &omega_matter, 0);
  lc::writeAttribute(header, "OmegaLambda", H5T_NATIVE_DOUBLE, &omega_lambda, 0);
  lc::writeAttribute(header, "HubbleParam", H5T_NATIVE_DOUBLE, &hubble, 0);
  H5Gclose(header);
  const hid_t gas = H5Gcreate2(file, "PartType0", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  lc::writeDataset(gas, "Coordinates", H5T_NATIVE_DOUBLE, position.data(), count, 3);
  lc::writeDataset(gas, "Velocities", H5T_NATIVE_DOUBLE, velocity.data(), count, 3);
  lc::writeDataset(gas, "ParticleIDs", H5T_NATIVE_UINT64, id.data(), count, 1);
  lc::writeDataset(gas, "Masses", H5T_NATIVE_DOUBLE, mass.data(), count, 1);
  lc::writeDataset(gas, "Density", H5T_NATIVE_DOUBLE, density.data(), count, 1);
  lc::writeDataset(gas, "InternalEnergy", H5T_NATIVE_DOUBLE, energy.data(), count, 1);
  H5Gclose(gas);
  CHUI_REQUIRE(H5Fclose(file) >= 0);
}

}  // namespace

int main(int argc, char** argv) {
  lc::LifecycleCase test_case;
  test_case.name = "lifecycle_mhd_effective_ism";
  test_case.deck = CHUI_LIFECYCLE_DECK_DIR "/mhd_effective_ism.param.txt";
  test_case.write_inputs = writeIc;
  test_case.dt_time_code = 1.0e-5;
  test_case.steps = 4;
  test_case.restart_step = 2;
  test_case.retry_step = 1;  // the step that regrids
  test_case.refusals.push_back({.name = "memory_budget",
                                .overrides = {{"parallel", "process_memory_budget_bytes", "1048576"},
                                              {"parallel", "process_memory_safety_reserve_bytes", "0"}},
                                .message = "memory reservation rejected"});
  double initial_mass = 0.0;
  test_case.check = [&](const lc::StageView& view) {
    double mass = 0.0;
    for (const auto& [key, value] : view.global) {
      if (key.first == "cell.mass") mass += value;
    }
    if (view.label == "direct") initial_mass = mass;
    CHUI_REQUIRE(std::abs(mass - initial_mass) <= 1.0e-6 * initial_mass);
    // The closure really acted: a star-forming cell stores the slope of the
    // effective pressure as its sound speed, not the perfect gas one.
    const auto& gas = view.checkpoint.state.gas_cells;
    std::size_t effective = 0U;
    for (std::size_t row = 0; row < view.checkpoint.state.cells.size(); ++row) {
      const double ideal = std::sqrt((5.0 / 3.0) * gas.pressure_code[row] / gas.density_code[row]);
      CHUI_REQUIRE(std::isfinite(gas.sound_speed_code[row]) && gas.sound_speed_code[row] > 0.0);
      if (std::abs(gas.sound_speed_code[row] - ideal) > 1.0e-3 * ideal) ++effective;
    }
    CHUI_REQUIRE(view.checkpoint.state.cells.size() == 0U || effective > 0U);
  };
  return lc::runLifecycle(test_case, argc, argv);
}
