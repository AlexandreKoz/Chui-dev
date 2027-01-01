// EXP-S03-a: sightline products of a real .param.txt run through the lifecycle:
// AMR regrid, 1/2/4 ranks, retry, restart and FITS output readback. The gas
// deck and omissions are those of test_lifecycle_amr_gas.cpp; only the Part 2
// species backend and [observables] are added.
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <stdexcept>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include <hdf5.h>
#include <mpi.h>

#include "../support/lifecycle_harness.hpp"
#include "../support/test_require.hpp"

namespace lc = cosmosim::test_support::lifecycle;
namespace fs = std::filesystem;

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

// Every published FITS product of a run, by file name (the name carries the
// step). The pipeline writes them beside the run's output directory.
std::map<std::string, std::string> fitsProducts(const fs::path& directory) {
  std::map<std::string, std::string> out;
  for (const auto& entry : fs::recursive_directory_iterator(directory)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".fits" ||
        entry.path().string().find("staging") != std::string::npos) {
      continue;
    }
    std::ifstream in(entry.path(), std::ios::binary);
    CHUI_REQUIRE(out.emplace(entry.path().filename().string(),
                             std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()))
                     .second);
  }
  return out;
}

// Header cards that name the run rather than the data.
std::string dataUnits(const std::string& fits) {
  std::size_t at = 0;
  for (; at + 80U <= fits.size(); at += 80U) {
    if (fits.compare(at, 3U, "END") == 0) break;
  }
  return fits.substr((at / 2880U + 1U) * 2880U);
}

// The values of the primary FITS image (-64 or -32 bit big-endian floats).
std::vector<double> mapValues(const std::string& fits) {
  const auto card = [&fits](const std::string& key) {
    for (std::size_t at = 0; at + 80U <= fits.size(); at += 80U) {
      if (fits.compare(at, key.size(), key) == 0) return std::stol(fits.substr(at + 10U, 20U));
      if (fits.compare(at, 3U, "END") == 0) break;
    }
    throw std::runtime_error("FITS card missing: " + key);
  };
  const long bitpix = card("BITPIX  ");
  CHUI_REQUIRE(bitpix == -64 || bitpix == -32);
  const std::size_t width = bitpix == -64 ? 8U : 4U;
  std::size_t count = 1U;
  for (long axis = 1; axis <= card("NAXIS   "); ++axis) {
    count *= static_cast<std::size_t>(card("NAXIS" + std::to_string(axis) + std::string(2, ' ')));
  }
  const std::string data = dataUnits(fits);
  CHUI_REQUIRE(data.size() >= count * width);
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::uint64_t bits = 0U;
    for (std::size_t b = 0; b < width; ++b) {
      bits = (bits << 8U) | static_cast<unsigned char>(data[i * width + b]);
    }
    out[i] = width == 8U ? std::bit_cast<double>(bits)
                         : static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits)));
  }
  return out;
}

// The harness compares the state across rank counts, not other products, so
// the maps of the direct runs are compared here, after all three have run.
int compareMapsAcrossRanks(const fs::path& work) {
  const auto one = fitsProducts(work / "np1" / "direct");
  CHUI_REQUIRE(one.size() == 16U);
  for (const char* ranks : {"np2", "np4"}) {
    const auto other = fitsProducts(work / ranks / "direct");
    CHUI_REQUIRE(other.size() == one.size());
    for (const auto& [name, bytes] : one) {
      CHUI_REQUIRE(other.contains(name));
      const auto expected = mapValues(bytes);
      const auto actual = mapValues(other.at(name));
      CHUI_REQUIRE(expected.size() == actual.size());
      double peak = 0.0;
      for (const double value : expected) peak = std::max(peak, std::abs(value));
      CHUI_REQUIRE(peak > 0.0);
      // Round-off of the reduction order, as in the ranks comparison.
      for (std::size_t i = 0; i < expected.size(); ++i) {
        CHUI_REQUIRE(std::abs(actual[i] - expected[i]) <= 1.0e-11 * peak);
      }
    }
    std::cout << "observable maps: np1 and " << ranks << " agree\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[2]) == "maps") return compareMapsAcrossRanks(argv[1]);
  lc::LifecycleCase test_case;
  test_case.name = "lifecycle_observables";
  test_case.deck = CHUI_LIFECYCLE_DECK_DIR "/amr_gas.param.txt";
  test_case.write_inputs = writeGasIc;
  test_case.overrides = {
      {"physics", "thermochemistry_backend", "fixed_detailed"},
      {"physics", "metal_species_mode", "core_elements"},
      {"physics", "enable_cooling", "true"},
      {"physics", "uv_background_model", "none"},
      {"physics", "thermochemistry_allow_unqualified_rates", "true"},
      {"observables", "enabled", "true"},
      {"observables", "interval_steps", "1"},
      {"observables", "sightlines_per_side", "8"},
      {"observables", "sz_maps", "true"},
      {"observables", "dispersion_map", "true"},
  };
  test_case.dt_time_code = 1.0e-10;
  test_case.steps = 4;
  test_case.restart_step = 2;
  test_case.retry_step = 1;
  test_case.regrid_dt_time_code = 1.0e-24;
  test_case.regrid.fallback = {.relative = 1.0e-12, .reason = "round-off of the AMR transfer sums"};
  for (const char* axis : {"conserved.momentum_x", "conserved.momentum_y", "conserved.momentum_z"}) {
    test_case.regrid.fields[axis] = {.relative = 1.0e-12, .absolute = 1.0e-6,
                                     .reason = "round-off; y and z momentum are zero in the initial gas"};
  }
  test_case.ranks.fallback = {.relative = 1.0e-11,
                              .reason = "rank counts change the order of reductions and FFT sums"};
  // What the science snapshot and its reader do not carry.
  const std::string no_patches = "the snapshot stores no AMR patch table; OwningPatchIDs is compared as a dataset";
  const std::string derived = "a derived diagnostic the reader does not load; star formation is off in this deck";
  test_case.readback_omits = {
      {"patch.*", no_patches},
      {"cell.level", no_patches},
      {"cell.patch_index", no_patches},
      {"gas_mirror.*",
       "gas is written from the cells and compared as cell.*; the particle rows that mirror it are not written"},
      {"cell.identity_local_row", "the merged snapshot numbers cell rows over all ranks"},
      {"particle.owning_rank", "the merged snapshot reader puts every particle on rank 0"},
      {"species.count_1", "the reader counts one gas particle for every cell"},
      {"particle.last_drift_time", "the snapshot does not store drift epochs"},
      {"metadata.config_hash*", "the reader keeps the configuration hash in its provenance, not in the state"},
      {"metadata.step_index", "the reader does not restore the step index into the state"},
      {"dataset:PartType0/StarFormationRate", derived},
      {"dataset:PartType0/ColdCloudMassFraction", derived},
      {"dataset:PartType0/EffectivePressure", derived},
      {"dataset:PartType0/EffectiveInternalEnergy", derived},
      {"dataset:PartType0/IsOnEffectiveEos", derived},
  };
  // What depends on the rank count by design. Every other field is compared.
  const std::string own_patches = "each rank builds its own root patches, so the patch layout follows the rank count";
  const std::string placement = "which rank holds an item depends on the rank count";
  test_case.rank_omits = {
      {"cell.gas_cell_id", "gas cell IDs come from per-rank ID windows"},
      {"cell.identity_local_row", "a row number is local to its rank"},
      {"cell.identity_patch_id", own_patches},
      {"cell.patch_index", own_patches},
      {"patch.*", own_patches},
      {"gas_mirror.owning_rank", placement},
      {"particle.owning_rank", placement},
      {"gravity_state.owning_rank_by_item", placement},
      {"gravity_state.slab_begin", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.slab_end", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.world_size", "it is the rank count"},
      {"metadata.config_hash*", "the deck states mpi_ranks_expected, so its hash differs"},
  };
  test_case.readback_omits.push_back({"dataset:PartType0/CHUI_MeanMolecularWeight",
                                      "mu is derived and a checkpoint does not store it"});
  test_case.ranks.fields["composition.last_error_estimate"] = {
      .relative = 1.0e-6, .reason = "a small difference of abundances, which magnifies round-off (measured 1.6e-7)"};
  test_case.ranks.fields["composition.last_element_fraction_residual"] = {
      .absolute = 1.0e-14, .reason = "the round-off left over from a sum of fractions that is 1 (measured 6e-16)"};
  // Measured: one dark matter x velocity that nearly cancels (3.1e-5, against
  // gas velocities of order 1) differs by 3.9e-16 between 1 and 2 ranks.
  test_case.ranks.fields["particle.velocity_x"] = {
      .relative = 1.0e-11, .absolute = 1.0e-14,
      .reason = "round-off of the reduction order on a velocity that nearly cancels"};
  test_case.refusals.push_back({.name = "memory_budget",
                                .overrides = {{"parallel", "process_memory_budget_bytes", "1048576"},
                                              {"parallel", "process_memory_safety_reserve_bytes", "0"}},
                                .message = "memory reservation rejected"});
  std::map<std::string, std::string> direct;
  std::map<std::string, std::map<std::string, std::string>> retried;
  std::size_t retries_compared = 0;
  test_case.check = [&](const lc::StageView& view) {
    if (view.rank != 0) return;
    const auto products = fitsProducts(view.output_directory.parent_path());
    CHUI_REQUIRE(!products.empty());
    if (view.label == "direct") {
      direct = products;
      CHUI_REQUIRE(direct.size() == 16U);  // four maps at each of four steps
      return;
    }
    // A step retried after a rejection publishes the maps of a clean step at
    // the accepted dt (the harness runs "retry_X" and then "retry_X_clean").
    if (view.label.ends_with("_clean")) {
      const std::string name = view.label.substr(0, view.label.size() - 6U);
      // The clean run resumes before the retried step, so it holds that step only.
      CHUI_REQUIRE(retried.contains(name) && products.size() == 4U);
      for (const auto& [file, bytes] : products) {
        CHUI_REQUIRE(retried.at(name).contains(file));
        CHUI_REQUIRE(dataUnits(bytes) == dataUnits(retried.at(name).at(file)));
      }
      ++retries_compared;
    } else if (view.label.starts_with("retry_after")) {
      retried.emplace(view.label, products);
    }
    // A resumed run publishes the steps after the restart, identical in data to
    // the uninterrupted run.
    if (view.label == "restart_resumed") {
      CHUI_REQUIRE(products.size() == 8U);
      for (const auto& [name, bytes] : products) {
        CHUI_REQUIRE(direct.contains(name));
        CHUI_REQUIRE(dataUnits(bytes) == dataUnits(direct.at(name)));
      }
    }
  };
  const int status = lc::runLifecycle(test_case, argc, argv);
  int rank = 0;  // the harness finalizes MPI, so ask the launcher
  if (const char* value = std::getenv("OMPI_COMM_WORLD_RANK")) rank = std::stoi(value);
  CHUI_REQUIRE(status != 0 || rank != 0 || argc != 2 || retries_compared > 0U);
  return status;
}
