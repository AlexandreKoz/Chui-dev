// RBA-K08: the four AGN channels (thermal, kick, wind, jet) of one black hole
// from a .param.txt deck through AMR refinement, 1/2/4 ranks, a rejected and
// retried step, restart and snapshot readback.
//
// With CHUI_LIFECYCLE_TORQUE (RBA-K03) the lower half of the box is cold, the
// supply is Bondi for the hot gas plus gravitational torque for the cold disk,
// and both phases must be in reach of the hole. With CHUI_LIFECYCLE_SUPPRESSED
// the hot gas supply is the angular-momentum suppressed Bondi rate.
// With CHUI_LIFECYCLE_SEEDING (RBA-K05) the box starts without a black hole and
// with one dark matter clump; halo_fof seeding makes the hole from its densest
// gas cell in the first step, before the AMR refines.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <hdf5.h>
#include <mpi.h>

#include "cosmosim/physics/black_hole/bh_engine_state.hpp"

#include "../support/lifecycle_harness.hpp"
#include "../support/test_require.hpp"

namespace lc = cosmosim::test_support::lifecycle;

namespace {

#ifdef CHUI_LIFECYCLE_SEEDING
constexpr std::uint32_t k_clump = 48U;
#endif

#ifdef CHUI_LIFECYCLE_SEEDING
// Gas cells and every other particle (dark matter, stars, black holes).
double totalMass(const lc::Record& record) {
  double mass = 0.0;
  for (const auto& [key, value] : record) {
    if (key.first == "cell.mass" || key.first == "particle.mass") mass += value;
  }
  return mass;
}

std::size_t blackHoles(const lc::Record& record) {
  std::size_t count = 0U;
  for (const auto& [key, value] : record) {
    if (key.first == "particle.species" &&
        value == static_cast<double>(cosmosim::core::ParticleSpecies::kBlackHole)) ++count;
  }
  return count;
}
#endif

#if defined(CHUI_LIFECYCLE_THREE_LEVEL)
constexpr const char* k_name = "lifecycle_amr_gas_three_level";
#elif defined(CHUI_LIFECYCLE_ADAPTIVE)
// A25 (BAR-C03): the same case with adaptive chemistry and its shadow evidence
// under recursive AMR stepping. Half the gas is warm and stays reduced, the
// cold half is promoted.
constexpr const char* k_name = "lifecycle_amr_gas_adaptive";
#elif defined(CHUI_LIFECYCLE_HALO)
// P-04: the same case, linking length 1.0 so the dark matter lattice is one group and every snapshot gets
// a halo and subhalo catalogue with dark matter and AMR gas cells as members.
constexpr const char* k_name = "lifecycle_halo_catalogue";
#elif defined(CHUI_LIFECYCLE_BLOCKS)
// A33: the root grid in blocks of 4 cells and one cell over the mass threshold.
// Only its block refines (at step 2), derefines (at step 4) and refines again
// (at step 6), with the same patches on every rank count.
constexpr const char* k_name = "lifecycle_amr_gas_blocks";
#elif defined(CHUI_LIFECYCLE_SPECIES)
// The same case with tracked species, so a gas composition goes through every
// stage.
constexpr const char* k_name = "lifecycle_amr_gas_species";
#else
constexpr const char* k_name = "lifecycle_amr_gas";
#endif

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

void writeAgnIc(const std::filesystem::path& directory) {
  constexpr std::uint32_t n = 8U;
  constexpr double box = 0.002;  // kpc
  constexpr double dx = box / n;
  constexpr std::size_t count = static_cast<std::size_t>(n) * n * n;
  std::vector<double> position;
  std::vector<double> velocity;
  std::vector<double> mass;
  std::vector<double> density;
  std::vector<double> energy(count, 1.0e3);  // hot gas: the Bondi supply draws on it
  std::vector<std::uint64_t> id;
  for (std::uint32_t k = 0; k < n; ++k) {
    for (std::uint32_t j = 0; j < n; ++j) {
      for (std::uint32_t i = 0; i < n; ++i) {
        const double x = (i + 0.5) * dx;
        const double rho = 8.0e10 * (1.0 + 0.25 * x / box);
        position.insert(position.end(), {x, (j + 0.5) * dx, (k + 0.5) * dx});
        // Rotating and converging about the centre: the disk gets an axis. The box
        // also drifts along z, so no momentum component is round-off alone.
        const double cx = (x - 0.5 * box) / box;
        const double cy = ((j + 0.5) * dx - 0.5 * box) / box;
        velocity.insert(velocity.end(), {-4.0 * cy - 2.0 * cx, 4.0 * cx - 2.0 * cy, 1.0});
        mass.push_back(rho * dx * dx * dx);
        density.push_back(rho);
#ifdef CHUI_LIFECYCLE_TORQUE
        if (k < n / 2U) energy[id.size()] = 1.0e-3;  // cold, rotating: the torque supply's disk
#endif
        id.push_back(1U + id.size());  // gas IDs 1..512
      }
    }
  }
  const hid_t file =
      H5Fcreate((directory / "amr_gas_ics.hdf5").c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t header = H5Gcreate2(file, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
#ifdef CHUI_LIFECYCLE_SEEDING
  const std::array<std::uint32_t, 6> here{count, 64 + k_clump, 0, 0, 0, 0};
  const std::array<std::uint64_t, 6> total{count, 64 + k_clump, 0, 0, 0, 0};
#else
  const std::array<std::uint32_t, 6> here{count, 64, 0, 0, 0, 1};
  const std::array<std::uint64_t, 6> total{count, 64, 0, 0, 0, 1};
#endif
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
#ifdef CHUI_LIFECYCLE_SEEDING
  // One clump, far tighter than the linking length, beside the box centre.
  for (std::uint32_t c = 0U; c < k_clump; ++c) {
    dm_position.insert(dm_position.end(), {0.49 * box + 2.0e-6 * static_cast<double>(c % 4U),
                                           0.48 * box + 2.0e-6 * static_cast<double>(c / 4U % 4U),
                                           0.47 * box + 2.0e-6 * static_cast<double>(c / 16U)});
    dm_id.push_back(2001U + c);
  }
#endif
  std::vector<double> dm_velocity(dm_position.size(), 0.0);
  for (std::size_t i = 2U; i < dm_velocity.size(); i += 3U) dm_velocity[i] = 1.0;
  const std::vector<double> dm_mass(dm_id.size(), 1.0);
  const hid_t dm = H5Gcreate2(file, "PartType1", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  writeDataset(dm, "Coordinates", H5T_NATIVE_DOUBLE, dm_position.data(), dm_id.size(), 3);
  writeDataset(dm, "Velocities", H5T_NATIVE_DOUBLE, dm_velocity.data(), dm_id.size(), 3);
  writeDataset(dm, "ParticleIDs", H5T_NATIVE_UINT64, dm_id.data(), dm_id.size(), 1);
  writeDataset(dm, "Masses", H5T_NATIVE_DOUBLE, dm_mass.data(), dm_id.size(), 1);
  H5Gclose(dm);
#ifndef CHUI_LIFECYCLE_SEEDING
  // One black hole beside the box centre, off every cell symmetry plane.
  const std::array<double, 3> bh_position{0.49 * box, 0.48 * box, 0.47 * box};
  const std::array<double, 3> bh_velocity{0.0, 0.0, 1.0};
  const std::uint64_t bh_id = 9999U;
  const double bh_mass = 60.0;
  const double bh_rate = 0.0;
  const hid_t bh = H5Gcreate2(file, "PartType5", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  writeDataset(bh, "Coordinates", H5T_NATIVE_DOUBLE, bh_position.data(), 1, 3);
  writeDataset(bh, "Velocities", H5T_NATIVE_DOUBLE, bh_velocity.data(), 1, 3);
  writeDataset(bh, "ParticleIDs", H5T_NATIVE_UINT64, &bh_id, 1, 1);
  writeDataset(bh, "Masses", H5T_NATIVE_DOUBLE, &bh_mass, 1, 1);
  writeDataset(bh, "BH_Mass", H5T_NATIVE_DOUBLE, &bh_mass, 1, 1);
  writeDataset(bh, "BH_Mdot", H5T_NATIVE_DOUBLE, &bh_rate, 1, 1);
  H5Gclose(bh);
#endif
  CHUI_REQUIRE(H5Fclose(file) >= 0);
}

// The largest value of each channel budget over the run's history rows.
std::map<std::string, double> channelBudgets(const std::filesystem::path& directory) {
  std::map<std::string, double> out;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
    if (entry.path().filename().string().rfind("agn_source_history_step", 0) != 0) continue;
    std::ifstream input(entry.path());
    std::string line;
    std::getline(input, line);
    std::vector<std::string> names;
    std::stringstream header(line);
    for (std::string name; std::getline(header, name, ',');) names.push_back(name);
    while (std::getline(input, line)) {
      std::stringstream row(line);
      std::size_t column = 0U;
      for (std::string cell; std::getline(row, cell, ','); ++column) {
        if (column >= names.size()) break;
        for (const char* name : {"thermal_code", "kinetic_budget_code", "jet_budget_code", "wind_budget_code"}) {
          if (names[column] == name) out[name] = std::max(out[name], std::stod(cell));
        }
      }
    }
  }
  return out;
}

// The black hole record and the star formation counters as values, so that rank
// counts can be compared. Their raw bytes are still compared exactly across
// restart, retry and regrid.
void recordModuleValues(const cosmosim::io::RestartReadResult& checkpoint, lc::Record& record) {
  using cosmosim::physics::BlackHoleEngineRecord;
  constexpr std::size_t k_words = sizeof(BlackHoleEngineRecord) / sizeof(double);
  const cosmosim::physics::BlackHoleEngineStore store(checkpoint.state);
  for (const std::uint64_t id : store.ids()) {
    const BlackHoleEngineRecord engine = store.get(id);
    std::array<double, k_words> value{};
    std::array<std::uint64_t, k_words> bits{};
    std::memcpy(value.data(), &engine, sizeof(engine));
    std::memcpy(bits.data(), &engine, sizeof(engine));
    const auto put = [&](const std::string& field, std::size_t word, double number) {
      record[{field, std::to_string(id) + ":" + std::to_string(word)}] = number;
    };
    const auto word_of = [](std::size_t offset) { return offset / sizeof(double); };
    std::array<bool, k_words> done{};
    const auto integers = [&](std::size_t first, std::size_t last) {
      for (std::size_t w = first; w <= last; ++w) {
        put("bh.integer", w, static_cast<double>(bits[w]));
        record[{lc::k_exact_marker, "bh.integer"}] = 1.0;
        done[w] = true;
      }
    };
    integers(word_of(offsetof(BlackHoleEngineRecord, interval_index)),
             word_of(offsetof(BlackHoleEngineRecord, flags)));
    integers(word_of(offsetof(BlackHoleEngineRecord, radiation_emission_cursor)),
             word_of(offsetof(BlackHoleEngineRecord, schema2_reserved)));
    // Vectors: length, and direction cosines. A component that cancels to
    // round-off is judged against the vector it belongs to.
    for (const std::size_t offset :
         {offsetof(BlackHoleEngineRecord, disk_angular_momentum_code),
          offsetof(BlackHoleEngineRecord, spin_angular_momentum_code),
          offsetof(BlackHoleEngineRecord, radiated_angular_momentum_code),
          offsetof(BlackHoleEngineRecord, jet_angular_momentum_code),
          offsetof(BlackHoleEngineRecord, wind_angular_momentum_code),
          offsetof(BlackHoleEngineRecord, untracked_angular_momentum_code),
          offsetof(BlackHoleEngineRecord, merger_unresolved_angular_momentum_code),
          offsetof(BlackHoleEngineRecord, gw_momentum_code),
          offsetof(BlackHoleEngineRecord, mass_defect_momentum_code)}) {
      const std::size_t w = word_of(offset);
      const double length = std::hypot(value[w], value[w + 1U], value[w + 2U]);
      put("bh.vector_length", w, length);
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        put("bh.vector_direction", w + axis, length > 0.0 ? value[w + axis] / length : 0.0);
        done[w + axis] = true;
      }
    }
    // Unmet supply is the difference of two nearly equal masses.
    const std::size_t unmet = word_of(offsetof(BlackHoleEngineRecord, cumulative_unmet_supply_mass_code));
    const double requested = engine.cumulative_supply_requested_mass_code;
    put("bh.unmet_fraction", unmet, requested > 0.0 ? value[unmet] / requested : value[unmet]);
    done[unmet] = true;
#ifdef CHUI_LIFECYCLE_SUPPRESSED
    // The suppressed hole accretes so little that this ledger is mostly the
    // rounding of the cell energies it is a difference of.
    const std::size_t deposited = word_of(offsetof(BlackHoleEngineRecord, cumulative_deposited_energy_code));
    put("bh.deposited_energy", deposited, value[deposited]);
    done[deposited] = true;
#elif defined(CHUI_LIFECYCLE_SEEDING)
    // A seeded hole accretes so little that two ledgers are mostly the rounding
    // of the larger numbers they are differences of.
    const std::size_t deposited = word_of(offsetof(BlackHoleEngineRecord, cumulative_deposited_energy_code));
    const std::size_t dissipated = word_of(offsetof(BlackHoleEngineRecord, cumulative_capture_dissipation_code));
    put("bh.deposited_energy", deposited, value[deposited]);
    put("bh.capture_dissipation", dissipated, value[dissipated]);
    done[deposited] = true;
    done[dissipated] = true;
#endif
    for (std::size_t w = 0; w < k_words; ++w) {
      if (!done[w]) put("bh.value", w, value[w]);
    }
  }

  // Every rank counts its own cells: counts and masses add up over ranks.
  std::map<std::string, std::string> lines;
  if (const auto* block = checkpoint.state.sidecars.find("star_formation"); block != nullptr) {
    std::stringstream text(
        std::string(reinterpret_cast<const char*>(block->payload.data()), block->payload.size()));
    for (std::string line; std::getline(text, line);) {
      const std::size_t split = line.find('=');
      if (split != std::string::npos) lines[line.substr(0, split)] = line.substr(split + 1U);
    }
  }
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  for (const auto& [name, text] : lines) {
    const std::size_t dot = name.find('.');
    const std::string base = dot == std::string::npos ? name : name.substr(dot + 1U);
    if (name == "configuration_hash") continue;
    if (!lines.contains("latest." + base)) {
      if (rank == 0) {
        record[{"star_formation.setting", name + "=" + text}] = 1.0;
        record[{lc::k_exact_marker, "star_formation.setting"}] = 1.0;
      }
      continue;
    }
    double value = std::stod(text);
    const bool least = base.starts_with("minimum_") || base.starts_with("effective_min_");
    const bool most = base.starts_with("maximum_") || base.starts_with("effective_max_");
    const MPI_Op op = least ? MPI_MIN : most ? MPI_MAX : MPI_SUM;
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, op, MPI_COMM_WORLD);
    if (rank == 0) record[{"star_formation.counter", name}] = value;
  }
}

}  // namespace

int main(int argc, char** argv) {
  lc::LifecycleCase test_case;
#ifdef CHUI_LIFECYCLE_TORQUE
  test_case.name = "lifecycle_bh_torque";
  test_case.overrides = {{"physics", "bh_supply_model", "bondi_torque"},
                         {"physics", "bh_torque_epsilon", "0.1"}};
#elif defined(CHUI_LIFECYCLE_SUPPRESSED)
  test_case.name = "lifecycle_bh_suppressed";
  test_case.overrides = {{"physics", "bh_supply_model", "bondi_angular_suppressed"},
                         {"physics", "bh_angular_suppression_c_visc", "1.0e6"}};
#elif defined(CHUI_LIFECYCLE_SPIN)
  test_case.name = "lifecycle_bh_spin";
  test_case.overrides = {{"physics", "bh_spin_model", "kerr_thin_disk"},
                         {"physics", "bh_allow_unqualified_p1_models", "true"},
                         {"physics", "bh_mass_ledger", "relativistic_defect"}};
#elif defined(CHUI_LIFECYCLE_INSTANTANEOUS)
  test_case.name = "lifecycle_bh_instantaneous";
  test_case.overrides = {{"physics", "bh_disk_model", "instantaneous"},
                         {"physics", "bh_disk_viscous_time_years", "0"},
                         {"physics", "bh_disk_wind_loading", "0"},
                         // A wind needs disk wind mass, which the comparator has none of.
                         {"physics", "agn_wind_efficiency", "0"},
                         // The jet is left out too: against infalling gas its
                         // energy-constrained momentum stays finite however small
                         // the energy, so a release inside the regrid measurement
                         // differs between the two meshes. The other cases cover it.
                         {"physics", "agn_jet_efficiency", "0"}};
#elif defined(CHUI_LIFECYCLE_SEEDING)
  test_case.name = "lifecycle_bh_seeding";
  test_case.overrides = {{"physics", "bh_enable_seeding", "true"},
                         {"physics", "bh_seed_model", "halo_fof"},
                         {"physics", "bh_seed_cadence_steps", "1"},
                         {"physics", "bh_seed_halo_mass_threshold_code", "1.0e-6"},
                         {"physics", "bh_seed_mass_code", "0.5"},
                         {"analysis", "halo_fof_linking_length_factor", "0.2"},
                         {"analysis", "halo_fof_min_group_size", "2"},
                         // The clump is tight enough for the tree's multipoles to
                         // depend on each rank's tree. Open every node, so rank
                         // counts compare the same pair sums.
                         {"numerics", "treepm_tree_opening_theta", "1.0e-6"}};
#else
  test_case.name = "lifecycle_agn";
#endif
  test_case.deck = CHUI_LIFECYCLE_DECK_DIR "/agn.param.txt";
  test_case.write_inputs = writeAgnIc;
  test_case.dt_time_code = 1.0e-10;
  test_case.steps = 4;
  test_case.restart_step = 2;
  test_case.retry_step = 1;  // the step that regrids
  test_case.regrid_dt_time_code = 1.0e-24;
  test_case.regrid.fallback = {.relative = 1.0e-12, .reason = "round-off of the AMR transfer sums"};
  test_case.ranks.fallback = {.relative = 1.0e-11,
                              .reason = "rank counts change the order of reductions and FFT sums"};
  for (const char* field : {"bh.vector_direction", "bh.unmet_fraction"}) {
    test_case.ranks.fields[field] = {.absolute = 1.0e-11,
                                     .reason = "a ratio to the vector or request it belongs to, so the same "
                                               "round-off bound as the other fields"};
  }
#ifdef CHUI_LIFECYCLE_SUPPRESSED
  // Sum of per cell energy changes: one ulp of a support cell's energy (1.25e3).
  test_case.ranks.fields["bh.deposited_energy"] = {.relative = 1.0e-11, .absolute = 2.3e-13,
                                                   .reason = "a difference of cell energies near 1.25e3"};
#elif defined(CHUI_LIFECYCLE_SEEDING)
  // Sum of per cell energy changes: one ulp of a support cell's energy (1.25e3).
  test_case.ranks.fields["bh.deposited_energy"] = {.relative = 1.0e-11, .absolute = 2.3e-13,
                                                   .reason = "a difference of cell energies near 1.25e3"};
  // Kinetic energy before minus after capture, both near 1.
  test_case.ranks.fields["bh.capture_dissipation"] = {.relative = 1.0e-11, .absolute = 2.3e-16,
                                                      .reason = "a difference of kinetic energies near 1"};
#endif
  test_case.record_extra = recordModuleValues;
  // What the science snapshot and its reader do not carry.
  const std::string no_patches = "the snapshot stores no AMR patch table; OwningPatchIDs is compared as a dataset";
  const std::string derived = "a derived diagnostic the reader does not load; no star forms in these steps";
  const std::string module_state =
      "restart state of a module, not part of the science snapshot; the restart stage compares it";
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
      {"sidecar.chui_bh_engine_v1*", module_state},
      {"sidecar.chui_source_interval_v1*", module_state},
      {"sidecar.star_formation*", module_state},
      {"dataset:PartType0/StarFormationRate", derived},
      {"dataset:PartType0/ColdCloudMassFraction", derived},
      {"dataset:PartType0/EffectivePressure", derived},
      {"dataset:PartType0/EffectiveInternalEnergy", derived},
      {"dataset:PartType0/IsOnEffectiveEos", derived},
  };
#ifdef CHUI_LIFECYCLE_SEEDING
  // The seeded hole has a sort key and a registry entry the science snapshot
  // does not hold, and a nonzero rate that passes through solar masses a year.
  test_case.readback_omits.push_back({"particle.sfc_key*", "a derived sort key the snapshot does not store"});
  test_case.readback_omits.push_back({"sidecar.chui_bh_seed_cores_v1*", module_state});
#endif
#if defined(CHUI_LIFECYCLE_TORQUE) || defined(CHUI_LIFECYCLE_SUPPRESSED) || defined(CHUI_LIFECYCLE_SEEDING)
  test_case.readback.fields["bh.accretion_rate"] = {.relative = 4.0e-16,
                                                    .reason = "one unit conversion there and back"};
#endif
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
      {"sidecar.chui_bh_engine_v1.row", "raw bytes; bh.* compares the record value by value"},
      {"sidecar.star_formation", "raw text with per-rank counts; star_formation.* compares the totals"},
  };
  test_case.refusals.push_back({.name = "memory_budget",
                                .overrides = {{"parallel", "process_memory_budget_bytes", "1048576"},
                                              {"parallel", "process_memory_safety_reserve_bytes", "0"}},
                                .message = "memory reservation rejected"});
#ifdef CHUI_LIFECYCLE_SEEDING
  double first_mass = 0.0;
  test_case.check = [&](const lc::StageView& view) {
    // One seed in the one clump, however often the step is repeated; the gas it
    // takes moves into the hole.
    CHUI_REQUIRE(blackHoles(view.global) == 1U);
    if (view.label == "direct") {
      first_mass = totalMass(view.global);
      CHUI_REQUIRE(view.checkpoint.state.sidecars.find("chui_bh_seed_cores_v1") != nullptr);
    }
    if (first_mass > 0.0) CHUI_REQUIRE(std::abs(totalMass(view.global) - first_mass) <= 1.0e-6 * first_mass);
  };
#else
  test_case.check = [&](const lc::StageView& view) {
    if (view.rank != 0 || view.label != "direct") return;
#ifdef CHUI_LIFECYCLE_TORQUE
    const cosmosim::physics::BlackHoleEngineStore store(view.checkpoint.state);
    for (const std::uint64_t id : store.ids()) {
      // Each cell is in one phase; both phases are in reach and the hole is fed.
      const auto engine = store.get(id);
      CHUI_REQUIRE(engine.last_hot_gas_mass_code > 0.0 && engine.last_cold_gas_mass_code > 0.0);
      CHUI_REQUIRE(engine.last_supply_rate_code > 0.0 && engine.cumulative_withdrawn_mass_code > 0.0);
    }
#endif
#if !defined(CHUI_LIFECYCLE_TORQUE) && !defined(CHUI_LIFECYCLE_SUPPRESSED)
    // RBA-K04 and K22: the disk state the restart and resume stages compare is
    // populated, not zero.
    const cosmosim::physics::BlackHoleEngineStore disks(view.checkpoint.state);
    for (const std::uint64_t id : disks.ids()) {
      const auto engine = disks.get(id);
      const auto length = [](const std::array<double, 3>& v) { return std::hypot(v[0], v[1], v[2]); };
      CHUI_REQUIRE(engine.cumulative_withdrawn_mass_code > 0.0 && engine.cumulative_inner_inflow_mass_code > 0.0);
#ifdef CHUI_LIFECYCLE_INSTANTANEOUS
      // The comparator keeps no reservoir: everything taken goes inward.
      CHUI_REQUIRE(engine.disk_mass_code == 0.0 && engine.cumulative_disk_wind_mass_code == 0.0);
      CHUI_REQUIRE(length(engine.disk_angular_momentum_code) == 0.0);
      CHUI_REQUIRE(std::abs(engine.cumulative_inner_inflow_mass_code - engine.cumulative_withdrawn_mass_code) <=
                   1.0e-12 * engine.cumulative_withdrawn_mass_code);
#else
      CHUI_REQUIRE(engine.disk_mass_code > 0.0 && engine.cumulative_disk_wind_mass_code > 0.0);
      CHUI_REQUIRE(length(engine.disk_angular_momentum_code) > 0.0);
#endif
#ifdef CHUI_LIFECYCLE_SPIN
      CHUI_REQUIRE(length(engine.spin_angular_momentum_code) > 0.0);
      CHUI_REQUIRE(engine.cumulative_mass_defect_code > 0.0);
#endif
    }
#endif
    const auto budgets = channelBudgets(view.output_directory.parent_path());
    // Every channel released energy in the run.
    for (const char* name : {"thermal_code", "kinetic_budget_code", "jet_budget_code", "wind_budget_code"}) {
#ifdef CHUI_LIFECYCLE_INSTANTANEOUS
      if (std::string_view(name) == "wind_budget_code" || std::string_view(name) == "jet_budget_code") continue;
#endif
      CHUI_REQUIRE(budgets.contains(name) && budgets.at(name) > 0.0);
    }
  };
#endif
  return lc::runLifecycle(test_case, argc, argv);
}
