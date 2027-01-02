// Lifecycle harness on a .param.txt gas deck: AMR regrid, 1/2/4 ranks, a
// rejected and retried step, restart and snapshot readback.
//
// The fault modes break one stage on purpose and must fail; they are registered
// as tests that expect that failure.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <hdf5.h>
#include <mpi.h>

#include "../support/lifecycle_harness.hpp"
#include "../support/test_require.hpp"

namespace lc = cosmosim::test_support::lifecycle;

namespace {

#if defined(CHUI_LIFECYCLE_THREE_LEVEL)
constexpr const char* k_name = "lifecycle_amr_gas_three_level";
#elif defined(CHUI_LIFECYCLE_ADAPTIVE) && defined(CHUI_LIFECYCLE_BLOCKS)
// BAR-C03: the adaptive case below on the root blocks, so refined cells are
// also derefined.
constexpr const char* k_name = "lifecycle_amr_gas_adaptive_derefined";
#elif defined(CHUI_LIFECYCLE_ADAPTIVE) && defined(CHUI_LIFECYCLE_CLUSTER)
constexpr const char* k_name = "lifecycle_amr_gas_adaptive_cluster";
#elif defined(CHUI_LIFECYCLE_ADAPTIVE) && defined(CHUI_LIFECYCLE_COSMO)
constexpr const char* k_name = "lifecycle_amr_gas_adaptive_cosmo";
#elif defined(CHUI_LIFECYCLE_ADAPTIVE) && defined(CHUI_LIFECYCLE_ZOOM)
constexpr const char* k_name = "lifecycle_amr_gas_adaptive_zoom";
#elif defined(CHUI_LIFECYCLE_ADAPTIVE)
// A25 (BAR-C03): the same case with adaptive chemistry and its shadow evidence
// under recursive AMR stepping. Half the gas is warm and stays reduced, the
// cold half is promoted.
constexpr const char* k_name = "lifecycle_amr_gas_adaptive";
#elif defined(CHUI_LIFECYCLE_HALO) && defined(CHUI_LIFECYCLE_BLOCKS)
// P-04, items 7 and 8: the halo case on fixed root blocks, where patches and gas
// cell IDs match on every rank count, through refinement, derefinement and
// refinement again. Every member ID, gas included, must match across ranks.
constexpr const char* k_name = "lifecycle_halo_catalogue_blocks";
#elif defined(CHUI_LIFECYCLE_HALO)
// P-04: the same case, linking length 1.0 so the dark matter lattice is one group and every snapshot gets
// a halo and subhalo catalogue with dark matter and AMR gas cells as members.
constexpr const char* k_name = "lifecycle_halo_catalogue";
#elif defined(CHUI_LIFECYCLE_BLOCKS_LATE)
// A29: the root-block case below, restarted after the derefinement instead of
// from the refined blocks.
constexpr const char* k_name = "lifecycle_amr_gas_blocks_derefined";
#elif defined(CHUI_LIFECYCLE_BLOCKS)
// A33: the root grid in blocks of 4 cells and two cells over the mass threshold.
// Only their blocks refine (at step 2), derefine (at step 4) and refine again
// (at step 6), with the same patches and gas cell IDs on every rank count (A29).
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
  std::vector<double> energy(count, 1.0e-3);
#ifdef CHUI_LIFECYCLE_ADAPTIVE
  for (std::size_t i = 0; i < count; ++i) {
    // About 3400 K: above the promotion bound and with little cooling. Much
    // hotter gas at this density cools so fast that the solver's substep choice
    // turns round-off between rank counts into percent differences.
    if (i % n >= n / 2U) energy[i] = 35.0;
  }
#endif
  std::vector<std::uint64_t> id;
  for (std::uint32_t k = 0; k < n; ++k) {
    for (std::uint32_t j = 0; j < n; ++j) {
      for (std::uint32_t i = 0; i < n; ++i) {
        const double x = (i + 0.5) * dx;
        double rho = 8.0e16 * (1.0 + 0.25 * x / box);
#ifdef CHUI_LIFECYCLE_BLOCKS
        // Two blocks far apart, so that on 2 and 4 ranks two ranks refine at
        // once and the new IDs show whether they depend on the rank count (A29).
        if ((i == 1U && j == 1U && k == 1U) || (i == 5U && j == 5U && k == 5U)) rho *= 8.0;
#endif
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

#ifdef CHUI_LIFECYCLE_ADAPTIVE
// What a run leaves behind, read back from disk: the evidence event of the run
// records, the controller sidecar of the checkpoint and both chemistry fidelities.
void requireAdaptiveEvidence(const lc::StageView& view) {
  const auto* block = view.checkpoint.state.sidecars.find("chui_adaptive_chemistry_control_v1");
  CHUI_REQUIRE(block != nullptr);
  const std::string sidecar(reinterpret_cast<const char*>(block->payload.data()), block->payload.size());
#if defined(CHUI_LIFECYCLE_COSMO) || defined(CHUI_LIFECYCLE_ZOOM)
  // The near zero step of the regrid measurement does not move the scale factor,
  // so the chemistry interval is empty and the controller holds.
  if (view.label.rfind("regrid_", 0) == 0 && view.label != "regrid_before") {
    CHUI_REQUIRE(sidecar.find("\nlast_bias_update=held_no_samples\n") != std::string::npos);
    return;
  }
#endif
  CHUI_REQUIRE(sidecar.find("\nlast_bias_update=updated\n") != std::string::npos);
  CHUI_REQUIRE(sidecar.find("\nlast_global_shadow_distinct_cells=64\n") != std::string::npos);
  CHUI_REQUIRE(sidecar.find("\nlast_global_shadow_cell_digest=") != std::string::npos);
  std::ifstream input(view.output_directory / "operational_events.json");
  const std::string events((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  CHUI_REQUIRE(events.find("\"sources.chemistry_shadow_evidence\"") != std::string::npos);
  CHUI_REQUIRE(events.find("\"chosen_cells\": \"64\"") != std::string::npos);
  CHUI_REQUIRE(events.find("\"evidence_decision\": \"updated\"") != std::string::npos);
  bool detailed = false;
  bool reduced = false;
  for (const auto& [key, value] : view.global) {
    if (key.first != "composition.chemistry_model_tag") continue;
    detailed = detailed || value == 0.0;
    reduced = reduced || value == 1.0;
  }
  CHUI_REQUIRE(detailed && reduced);
}
#endif

#ifdef CHUI_LIFECYCLE_HALO
// Every snapshot has a catalogue: one group holding all 64 dark matter
// particles and at least one bound subhalo with dark matter and gas. For one
// step, every run, rank count, retried and resumed, writes the same members.
void requireHaloCatalogue(const lc::StageView& view, const std::filesystem::path& work) {
  if (view.rank != 0 || view.snapshot == nullptr) return;
  const std::uint64_t step = view.checkpoint.integrator_state.step_index;
  // Rank 0's run directory; the catalogue sits in the directory all ranks share.
  const std::filesystem::path path = view.output_directory.parent_path() / k_name / "analysis" /
      ("halo_catalog_step_" + std::to_string(step) + ".json");
  std::ifstream input(path);
  CHUI_REQUIRE(input.good());
  const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  // Restart links. The resumed run writes into its own directory, so the
  // catalogues of the run it resumes are copied there first, as if it had
  // resumed in place. Its last catalogue, links included, is the direct run's.
  const std::filesystem::path labels = view.output_directory.parent_path().parent_path();
  if (view.label == "restart_opening") {
    std::filesystem::create_directories(labels / "restart_resumed" / k_name);
    std::filesystem::copy(path.parent_path(), labels / "restart_resumed" / k_name / "analysis",
                          std::filesystem::copy_options::recursive);
  }
  if (view.label == "restart_resumed") {
    // The final step, and the one before it: that one links across the restart.
    for (const std::uint64_t at_step : {step - 1U, step}) {
      const std::filesystem::path name = "halo_catalog_step_" + std::to_string(at_step) + ".json";
      std::ifstream resumed(path.parent_path() / name);
      std::ifstream direct(labels / "direct" / k_name / "analysis" / name);
      CHUI_REQUIRE(resumed.good() && direct.good());
      const std::string got((std::istreambuf_iterator<char>(resumed)), std::istreambuf_iterator<char>());
      const std::string expected((std::istreambuf_iterator<char>(direct)), std::istreambuf_iterator<char>());
      CHUI_REQUIRE(got == expected);
      CHUI_REQUIRE(got.find("\"previous_step_index\":" + std::to_string(at_step - 1U)) != std::string::npos);
      CHUI_REQUIRE(got.find("\"descendants\":[[") != std::string::npos);
    }
  }
  // A rejected and retried step publishes one catalogue, of the accepted step.
  // The retried run has the catalogues of its accepted steps and no other, links
  // to its last accepted one, and holds what the clean run at the accepted step
  // length holds. The clean run starts from a checkpoint in memory, so it has no
  // earlier catalogue and its links are empty. Checked by whichever of the pair
  // is seen second.
  if (view.label.rfind("retry_after_", 0) == 0) {
    const std::string clean = view.label.ends_with("_clean") ? view.label : view.label + "_clean";
    const std::filesystem::path faulted_files = labels / clean.substr(0, clean.size() - 6U) / k_name / "analysis";
    const std::filesystem::path clean_files = labels / clean / k_name / "analysis";
    const std::string last = "halo_catalog_step_" + std::to_string(step) + ".json";
    if (std::filesystem::exists(faulted_files / last) && std::filesystem::exists(clean_files / last)) {
      std::size_t files = 0U;
      for (const auto& entry : std::filesystem::directory_iterator(faulted_files)) {
        static_cast<void>(entry);
        ++files;
      }
      CHUI_REQUIRE(files == 2U * step);
      const auto read = [&last](const std::filesystem::path& directory) {
        std::ifstream file(directory / last, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
      };
      const auto unlinked = [](std::string catalogue) {
        catalogue = std::regex_replace(catalogue, std::regex("\"progenitor_id\":[0-9]+"), "");
        catalogue = std::regex_replace(catalogue, std::regex("\"previous_step_index\":[a-z0-9]+"), "");
        const std::size_t at = catalogue.find("\"descendants\":");
        CHUI_REQUIRE(at != std::string::npos);
        const std::size_t close = catalogue.find("]]", at);
        const std::size_t empty = catalogue.find("[]", at);
        CHUI_REQUIRE(std::min(close, empty) != std::string::npos);
        catalogue.erase(at, std::min(close, empty) + 2U - at);
        return catalogue;
      };
      const std::string retried = read(faulted_files);
      CHUI_REQUIRE(unlinked(retried) == unlinked(read(clean_files)));
      CHUI_REQUIRE(retried.find("\"previous_step_index\":" + std::to_string(step - 1U) + ",") != std::string::npos);
      std::ofstream(work / ("catalogue_retry_compared_" + clean)) << files << '\n';
    }
  }
  CHUI_REQUIRE(text.find("\"format\":\"cosmosim_halo_catalog_v3\"") != std::string::npos);
  CHUI_REQUIRE(text.find("\"dark_matter_count\":64,") != std::string::npos);
  CHUI_REQUIRE(text.find("\"depth\":0,") != std::string::npos);
  bool dark_member = false;
  bool gas_member = false;
  for (std::size_t at = text.find("\"member_species\":["); at != std::string::npos;
       at = text.find("\"member_species\":[", at + 1U)) {
    const std::string listed = text.substr(at + 18U, text.find(']', at + 18U) - at - 18U);
    dark_member = dark_member || listed.find('0') != std::string::npos;
    gas_member = gas_member || listed.find('1') != std::string::npos;
  }
  CHUI_REQUIRE(dark_member && gas_member);
  // The size of every subhalo and its dark matter members. Which of two
  // mirror-symmetric gas cells of this lattice goes to which subhalo depends on
  // round-off that differs between rank counts; exact membership across ranks is
  // checked on made-up halos in test_halo_catalogue_mpi.cpp.
  const auto listOf = [&text](std::size_t at, std::size_t key) {
    std::vector<std::uint64_t> values;
    std::istringstream stream(text.substr(at + key, text.find(']', at + key) - at - key));
    for (std::string token; std::getline(stream, token, ',');) values.push_back(std::stoull(token));
    return values;
  };
  std::string members;
  std::size_t ids_at = text.find("\"member_ids\":[");
  for (std::size_t at = text.find("\"member_species\":["); at != std::string::npos;
       at = text.find("\"member_species\":[", at + 1U), ids_at = text.find("\"member_ids\":[", ids_at + 1U)) {
    const std::vector<std::uint64_t> species_of = listOf(at, 18U);
    const std::vector<std::uint64_t> ids = listOf(ids_at, 14U);
    CHUI_REQUIRE(species_of.size() == ids.size());
    std::vector<std::uint64_t> dark;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (species_of[i] == 0U) dark.push_back(ids[i]);
    }
#ifdef CHUI_LIFECYCLE_BLOCKS
    std::vector<std::uint64_t> gas;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (species_of[i] == 1U) gas.push_back(ids[i]);
    }
    std::sort(gas.begin(), gas.end());
    for (const std::uint64_t id : gas) members += " g" + std::to_string(id);
#endif
    std::sort(dark.begin(), dark.end());
    members += std::to_string(ids.size()) + ':';
    for (const std::uint64_t id : dark) members += ' ' + std::to_string(id);
    members += '\n';
  }
  const bool refined = view.label.rfind("regrid", 0) == 0;
  if (refined) return;  // those runs use another step length or mesh
#ifdef CHUI_LIFECYCLE_BLOCKS
  // Here the retried step length moves ties on this lattice; the retried run is
  // held to its clean run above.
  if (view.label.rfind("retry_after_", 0) == 0) return;
#endif
  const std::filesystem::path reference = work / ("catalogue_members_step_" + std::to_string(step) + ".txt");
  if (std::filesystem::exists(reference)) {
    std::ifstream stored(reference);
    const std::string expected((std::istreambuf_iterator<char>(stored)), std::istreambuf_iterator<char>());
    CHUI_REQUIRE(expected == members);
  } else {
    std::ofstream(reference) << members;
  }
}
#endif

#ifdef CHUI_LIFECYCLE_BLOCKS
// A29: the ranks comparison sees the last step only, so the IDs given at the
// earlier regrids are fixed here, the same for every rank count. The initial
// particle and cell IDs end at 1064. New IDs go to the parents in patch ID
// order: the block in the low corner of the box before the one in the high.
void requireNewCellIds(const lc::Record& record, std::uint64_t first, std::size_t per_block) {
  std::array<std::size_t, 2> found{};
  for (const auto& [key, value] : record) {
    if (key.first != "cell.gas_cell_id" || value <= 1064.0) continue;
    const std::size_t block = std::stod(key.second.substr(1U)) < 0.001 ? 0U : 1U;
    const std::uint64_t id = static_cast<std::uint64_t>(value);
    CHUI_REQUIRE(id >= first + block * per_block && id < first + (block + 1U) * per_block);
    ++found[block];
  }
  CHUI_REQUIRE(found[0] == per_block && found[1] == per_block);
}
#endif

// One value of one product of one run is changed, on rank 0 (on every cell for
// the faults that scale a field).
struct Damage {
  const char* fault;
  const char* label;  // the run whose product is changed
  void (*apply)(cosmosim::io::RestartReadResult&, cosmosim::io::SnapshotReadResult&);
};

template <class Lane>
void scale(Lane& lane, double factor) {
  for (auto& value : lane) value *= factor;
}

using Checkpoint = cosmosim::io::RestartReadResult;
using Snapshot = cosmosim::io::SnapshotReadResult;

// The first lane of the first row of the composition block: a header of 24
// bytes, then the gas cell ID and the row's values.
void changeFirstSpeciesLane(Checkpoint& checkpoint) {
  const cosmosim::core::ModuleSidecarBlock* found = checkpoint.state.sidecars.find("chui_gas_composition_v1");
  CHUI_REQUIRE(found != nullptr);
  cosmosim::core::ModuleSidecarBlock block = *found;
  constexpr std::size_t at = 24U + sizeof(std::uint64_t);
  double value = 0.0;
  std::memcpy(&value, block.payload.data() + at, sizeof(value));
  value *= 1.001;
  std::memcpy(block.payload.data() + at, &value, sizeof(value));
  checkpoint.state.sidecars.upsert(std::move(block));
}

const std::array k_damage{
    Damage{"break_restart", "restart_opening",
           [](Checkpoint& c, Snapshot&) { c.state.gas_cells.density_code.at(0) *= 1.0 + 1.0e-9; }},
    Damage{"break_restart_energy", "restart_resumed",
           [](Checkpoint& c, Snapshot&) { scale(c.state.gas_cells.internal_energy_code, 1.0 + 1.0e-9); }},
    Damage{"break_restart_force", "restart_resumed",
           [](Checkpoint& c, Snapshot&) { c.gravity_force_cache.cell_accel_y_comoving.at(0) += 1.0; }},
    Damage{"break_restart_scheduler", "restart_resumed",
           [](Checkpoint& c, Snapshot&) { c.scheduler_state.current_tick += 1U; }},
    Damage{"break_retry_cell_velocity", "retry_after_hydro",
           [](Checkpoint& c, Snapshot&) { scale(c.state.gas_cells.velocity_x_peculiar, 1.0 + 1.0e-9); }},
    Damage{"break_retry_particle_velocity", "retry_after_sources",
           [](Checkpoint& c, Snapshot&) { scale(c.state.particles.velocity_x_peculiar, 1.0 + 1.0e-9); }},
    Damage{"break_retry_temperature", "retry_after_sources",
           [](Checkpoint& c, Snapshot&) { c.state.gas_cells.temperature_code.at(0) += 1.0; }},
    Damage{"break_readback", "direct",
           [](Checkpoint&, Snapshot& s) {
             double& value = s.state.gas_cells.density_code.at(0);
             value = std::nextafter(value, 2.0 * value);
           }},
    Damage{"break_readback_velocity", "direct",
           [](Checkpoint&, Snapshot& s) { scale(s.state.gas_cells.velocity_x_peculiar, 2.0); }},
    Damage{"break_readback_pressure", "direct",
           [](Checkpoint&, Snapshot& s) { scale(s.state.gas_cells.pressure_code, 3.0); }},
    Damage{"break_readback_metals", "direct",
           [](Checkpoint&, Snapshot& s) {
             for (std::size_t row = 0; row < s.state.cells.size(); ++row) {
               s.state.gas_cells.metal_mass_code[row] = 0.5 * s.state.cells.mass_code[row];
             }
           }},
    Damage{"break_readback_sound_speed", "direct",
           [](Checkpoint&, Snapshot& s) { scale(s.state.gas_cells.sound_speed_code, 1.0 + 1.0e-9); }},
    Damage{"break_species_restart", "restart_resumed",
           [](Checkpoint& c, Snapshot&) { changeFirstSpeciesLane(c); }},
    Damage{"break_species_readback", "direct", [](Checkpoint& c, Snapshot&) { changeFirstSpeciesLane(c); }},
    Damage{"break_regrid_momentum", "regrid_refined",
           [](Checkpoint& c, Snapshot&) { scale(c.state.gas_cells.velocity_x_peculiar, 1.5); }},
    Damage{"break_regrid_energy", "regrid_refined",
           [](Checkpoint& c, Snapshot&) { scale(c.state.gas_cells.internal_energy_code, 1.001); }},
};

std::function<void(const std::string&, int, Checkpoint&, Snapshot&)> damage(const std::string& fault) {
  for (const Damage& entry : k_damage) {
    if (fault != entry.fault) continue;
    return [entry](const std::string& label, int /*world_size*/, Checkpoint& checkpoint, Snapshot& snapshot) {
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0 && label == entry.label) entry.apply(checkpoint, snapshot);
    };
  }
  throw std::runtime_error("unknown self test " + fault);
}

}  // namespace

int main(int argc, char** argv) {
  // <exe> <work dir> [fault] or <exe> <work dir> compare [fault]
  const bool comparing = argc > 2 && std::string(argv[2]) == "compare";
  const int at = comparing ? 3 : 2;
  const std::string fault = argc > at ? argv[at] : "";

  lc::LifecycleCase test_case;
  test_case.name = k_name;
  test_case.deck = CHUI_LIFECYCLE_DECK_DIR "/amr_gas.param.txt";
  test_case.write_inputs = writeGasIc;
  test_case.dt_time_code = 1.0e-10;
  test_case.steps = 4;
  test_case.restart_step = 2;
  test_case.retry_step = 1;  // the step that regrids
  // Rank counts change the order of reductions and FFT sums, so values agree to
  // round-off, not bit for bit (largest measured difference 3.3e-12).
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
#if defined(CHUI_LIFECYCLE_COSMO) || defined(CHUI_LIFECYCLE_ZOOM)
  test_case.readback_omits.push_back({"particle.last_drift_scale_factor", "the snapshot does not store drift epochs"});
  test_case.readback_omits.push_back(
      {"metadata.scale_factor", "a checkpoint does not store it; a resumed run takes it from the integrator"});
  for (const char* field : {"cell.density", "cell.pressure", "particle.mass", "particle.position_y",
                            "particle.position_z"}) {
    test_case.readback.fields[field] = {.relative = 4.0e-16, .reason = "one unit conversion there and back"};
  }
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
  };
  test_case.refusals.push_back({.name = "memory_budget",
                                .overrides = {{"parallel", "process_memory_budget_bytes", "1048576"},
                                              {"parallel", "process_memory_safety_reserve_bytes", "0"}},
                                .message = "memory reservation rejected"});
#ifdef CHUI_LIFECYCLE_ADAPTIVE
  // A finite budget, so a full governor can be arranged; nothing is near it.
  test_case.overrides.push_back({"parallel", "process_memory_budget_bytes", "17179869184"});
  // Each reservation of the row on its own: one rank's governor is full when it
  // is asked for, every rank refuses, and the files of the run it resumed stay.
  for (const char* owner : {"sources.chemistry_shadow.evidence_candidates",
                            "sources.chemistry_shadow.evidence_sample", "sources.baryonic_stage.staged_rows",
                            "sources.baryonic_stage.adaptive_chemistry_rows"}) {
    test_case.refusals.push_back({.name = owner,
                                  .fault = std::string("refuse.") + owner + ":0",
                                  .message = "memory reservation rejected",
                                  // Sparse rows are added when cells are first promoted,
                                  // which only a run from the start does.
                                  .resume_after_steps =
                                      std::string_view(owner).ends_with("adaptive_chemistry_rows") ? 0U : 2U});
  }
#endif
#ifdef CHUI_LIFECYCLE_BLOCKS
  for (const auto& [key, value] : {std::pair{"amr_root_block_cells", "4"},
                                   std::pair{"amr_refine_cell_mass_code", "4000000.0"},
                                   std::pair{"amr_derefine_hysteresis", "0.5"}}) {
    test_case.overrides.push_back({"numerics", key, value});
  }
  test_case.steps = 6;
#ifdef CHUI_LIFECYCLE_BLOCKS_LATE
  // The restart opens after the derefinement and resumes into the refinement.
  test_case.restart_step = 4;
#endif
  // Open boundaries let gas flow in; shorter steps keep six of them within the
  // mass check of this case.
  test_case.dt_time_code = 1.0e-11;
  // Patches now follow the deck, not the rank count: all of them are compared.
  test_case.rank_omits = {
      {"cell.identity_local_row", "a row number is local to its rank"},
      {"cell.patch_index", "a patch row number is local to its rank"},
      {"patch.first_cell", "a row number is local to its rank"},
      {"patch.owning_rank", placement},
      {"gas_mirror.owning_rank", placement},
      {"particle.owning_rank", placement},
      {"gravity_state.owning_rank_by_item", placement},
      {"gravity_state.slab_begin", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.slab_end", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.world_size", "it is the rank count"},
      {"metadata.config_hash*", "the deck states mpi_ranks_expected, so its hash differs"},
  };
#endif
  double initial_mass = 0.0;
#ifdef CHUI_LIFECYCLE_HALO
  for (const auto& [key, value] : {std::pair{"enable_halo_workflow", "true"},
                                   std::pair{"halo_fof_min_group_size", "32"},
                                   std::pair{"halo_fof_linking_length_factor", "1.0"}}) {
    test_case.overrides.push_back({"analysis", key, value});
  }
  const std::filesystem::path work = argv[1];
#endif
  test_case.check = [&](const lc::StageView& view) {
#ifdef CHUI_LIFECYCLE_HALO
    requireHaloCatalogue(view, work);
#endif
    const double mass = gasMass(view.global);
    if (view.label == "direct") initial_mass = mass;
    CHUI_REQUIRE(std::abs(mass - initial_mass) <= 1.0e-6 * initial_mass);
#ifdef CHUI_LIFECYCLE_BLOCKS
    std::size_t cells = 0U;
    for (const auto& [key, value] : view.global) cells += key.first == "cell.mass" ? 1U : 0U;
    // Two blocks of 64 cells refined into 512 each; the other six stay.
    if (view.label == "regrid_refined") CHUI_REQUIRE(cells == 1408U);
    if (view.label == "direct") CHUI_REQUIRE(cells == 1408U);
    if (view.label == "regrid_before") CHUI_REQUIRE(cells == 512U);
    // Step 2: two blocks refined. Step 4: both derefined.
    if (view.label == "regrid_refined") requireNewCellIds(view.global, 1065U, 512U);
#ifdef CHUI_LIFECYCLE_BLOCKS_LATE
    if (view.label == "restart_opening") requireNewCellIds(view.global, 2089U, 64U);
#endif
#endif
#ifdef CHUI_LIFECYCLE_ADAPTIVE
    requireAdaptiveEvidence(view);
#endif
  };

#if defined(CHUI_LIFECYCLE_SPECIES) || defined(CHUI_LIFECYCLE_ADAPTIVE)
  for (const auto& [key, value] : std::array<std::array<const char*, 2>, 5>{{
           {"thermochemistry_backend", "fixed_detailed"},
           {"metal_species_mode", "core_elements"},
           {"enable_cooling", "true"},
           {"uv_background_model", "none"},
           {"thermochemistry_allow_unqualified_rates", "true"}}}) {
    test_case.overrides.push_back({"physics", key, value});
  }
#endif
#ifdef CHUI_LIFECYCLE_CLUSTER
  test_case.overrides.push_back({"mode", "mode", "isolated_cluster"});
#endif
#if defined(CHUI_LIFECYCLE_COSMO) || defined(CHUI_LIFECYCLE_ZOOM)
#ifdef CHUI_LIFECYCLE_COSMO
  test_case.overrides.push_back({"mode", "mode", "cosmo_cube"});
#else
  test_case.overrides.push_back({"mode", "mode", "zoom_in"});
  // cosmo_cube cuts the root grid into 8-cell blocks by default; zoom_in keeps
  // one root patch per rank, where refinement depends on the rank count
  // (docs/configuration.md, amr_root_block_cells).
  test_case.overrides.push_back({"numerics", "amr_root_block_cells", "8"});
#endif
  test_case.overrides.push_back({"units", "coordinate_frame", "comoving"});
  // The start epoch and cosmology of the IC file: a = 1.
  test_case.overrides.push_back({"numerics", "a_begin", "1.0"});
  test_case.overrides.push_back({"cosmology", "omega_matter", "0.31"});
  test_case.overrides.push_back({"cosmology", "omega_lambda", "0.69"});
  test_case.overrides.push_back({"cosmology", "hubble_param", "0.677"});
  test_case.overrides.push_back({"mode", "hydro_boundary", "periodic"});
  test_case.overrides.push_back({"mode", "gravity_boundary", "periodic"});
  // The short-range cutoff of the periodic split must fit half of the 8 cell grid.
  test_case.overrides.push_back({"numerics", "treepm_asmth_cells", "1.0"});
  test_case.overrides.push_back({"numerics", "treepm_rcut_cells", "3.5"});
#endif
#ifdef CHUI_LIFECYCLE_ADAPTIVE
  for (const auto& [key, value] : std::array<std::array<const char*, 2>, 5>{{
           {"chemistry_adaptive_selection", "local_v1"},
           {"chemistry_adaptive_min_dwell_years", "0"},
           {"chemistry_shadow_sample_fraction", "1.0"},
           {"chemistry_shadow_max_cells", "100000"},
           {"chemistry_shadow_interval_evidence_cells", "64"}}}) {
    test_case.overrides.push_back({"physics", key, value});
  }
  test_case.overrides.push_back({"numerics", "amr_time_stepping", "recursive_subcycling"});
#endif
#if defined(CHUI_LIFECYCLE_SPECIES) || defined(CHUI_LIFECYCLE_ADAPTIVE)
  test_case.readback_omits.push_back({"dataset:PartType0/CHUI_MeanMolecularWeight",
                                      "mu is derived and a checkpoint does not store it"});
  test_case.ranks.fields["composition.last_error_estimate"] = {
      .relative = 1.0e-6, .reason = "a small difference of abundances, which magnifies round-off (measured 1.6e-7)"};
  test_case.ranks.fields["composition.last_element_fraction_residual"] = {
      .absolute = 1.0e-14, .reason = "the round-off left over from a sum of fractions that is 1 (measured 6e-16)"};
  test_case.ranks.fields["particle.velocity_x"] = {
      .relative = 1.0e-11, .absolute = 1.0e-15,
      .reason = "round-off; one slow dark matter particle differs by 4e-16"};
#endif
#ifdef CHUI_LIFECYCLE_ADAPTIVE
  // This deck reaches smaller estimates than the species case, where round-off is
  // a larger part of them: measured 3.4e-5 relative and 1.6e-13 absolute between
  // rank counts.
  test_case.ranks.fields["composition.last_error_estimate"] = {
      .relative = 1.0e-6,
      .absolute = 1.0e-12,
      .reason = "a small difference of abundances, which magnifies round-off (measured 1.6e-13 absolute)"};
  // The controller sidecar, line by line. The record otherwise holds its text as
  // one hash, which the one round-off sized line would break between rank counts.
  test_case.record_extra = [](const cosmosim::io::RestartReadResult& read, lc::Record& record) {
    const auto* block = read.state.sidecars.find("chui_adaptive_chemistry_control_v1");
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    // Every rank holds the same text; a record key may come from one rank only.
    if (block == nullptr || rank != 0) return;
    std::istringstream lines(std::string(reinterpret_cast<const char*>(block->payload.data()), block->payload.size()));
    for (std::string line; std::getline(lines, line);) {
      const auto equals = line.find('=');
      CHUI_REQUIRE(equals != std::string::npos);
      // FNV-1a of the printed value, kept to 52 bits so the record holds it exactly.
      std::uint64_t hash = 1469598103934665603ULL;
      for (const char c : line.substr(equals + 1U)) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
      record[{"chemistry_control." + line.substr(0U, equals), "all"}] = static_cast<double>(hash >> 12U);
    }
  };
  test_case.rank_omits.push_back(
      {"sidecar.chui_adaptive_chemistry_control_v1", "compared line by line as chemistry_control.*"});
  test_case.rank_omits.push_back({"chemistry_control.last_global_shadow_max_relative_species_difference",
                                  "a round-off sized difference (3.9e-15, 3.7e-15, 4.0e-15 on 1, 2, 4 ranks)"});
#endif
#ifdef CHUI_LIFECYCLE_ADAPTIVE
  for (const char* key : {"sidecar.chui_adaptive_chemistry_control_v1",
                          "sidecar.chui_adaptive_chemistry_control_v1.schema_version"}) {
    test_case.readback_omits.push_back(
        {key, "restart state the science snapshot does not carry; the check reads it from the checkpoint"});
  }
#endif
#ifdef CHUI_LIFECYCLE_THREE_LEVEL
  // Two refinements, so the run holds three levels on 1, 2 and 4 ranks.
  for (const auto& [key, value] : std::array<std::array<const char*, 2>, 4>{{
           {"amr_max_level", "2"},
           {"amr_regrid_interval_steps", "1"},
           {"amr_refine_cell_mass_code", "175000.0"},
           // The default cutoff (6.25 cells) is exactly a distance between
           // cell centres on the second refined level, so round-off decides
           // whether such a pair counts.
           {"treepm_rcut_cells", "6.2"}}}) {
    test_case.overrides.push_back({"numerics", key, value});
  }
  test_case.regrid_step = 1;
  test_case.min_amr_level = 2;  // fails if only one refinement is built
  // Owner-approved floor (2026-12-30): components that nearly cancel differ by
  // summation round-off; 1e-4 is about 1e-14 of the largest cell force.
  for (const char* axis : {"force.cell_x", "force.cell_y", "force.cell_z"}) {
    test_case.ranks.fields[axis] = {.relative = 1.0e-11, .absolute = 1.0e-4,
                                    .reason = "round-off of cell forces that nearly cancel"};
  }
#endif
  // Breaking a stage or the case on purpose: each of these must fail.
  if (fault == "break_regrid") {
    test_case.overrides.push_back({"numerics", "amr_regrid_mode", "off"});
  } else if (fault == "break_retry") {
    test_case.retry_points = {cosmosim::workflows::GlobalStepTestRejectPoint::kAfterStarFormation};
    test_case.retry_points_reason = "self test";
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
  } else if (fault == "weak_level") {
    test_case.min_amr_level = 0;
  } else if (fault == "weak_tolerance") {
    test_case.restart.fallback.relative = 1.0e30;
  } else if (fault == "weak_omission") {
    test_case.rank_omits.push_back({"cell.density", ""});
  } else if (fault == "weak_unknown_omission") {
    test_case.restart_omits.push_back({"cell.no_such_field", "self test"});
  } else if (fault == "weak_refusals") {
    test_case.refusals.clear();
  } else if (fault == "weak_check") {
    test_case.check = {};
  } else if (fault == "weak_retry_point") {
    test_case.retry_points = {cosmosim::workflows::GlobalStepTestRejectPoint::kAfterHydro};
  } else if (fault == "stale_records") {
    test_case.overrides.push_back({"numerics", "amr_regrid_max_operations", "63"});
  } else if (!fault.empty()) {
    test_case.damage_for_self_test = damage(fault);
  }
  return lc::runLifecycle(test_case, argc, argv);
}
