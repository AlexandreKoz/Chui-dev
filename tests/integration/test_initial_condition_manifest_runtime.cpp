#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <iterator>

#include <hdf5.h>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/gravity/pm_solver.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/neutrinos/neutrino_particles.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/io/ic_reader.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "workflows/internal/initial_condition_runtime.hpp"

namespace {

class Hdf5Handle {
 public:
  explicit Hdf5Handle(hid_t value = -1) : m_value(value) {}
  Hdf5Handle(const Hdf5Handle&) = delete;
  Hdf5Handle& operator=(const Hdf5Handle&) = delete;
  Hdf5Handle(Hdf5Handle&& other) noexcept : m_value(other.m_value) {
    other.m_value = -1;
  }
  ~Hdf5Handle() {
    if (m_value < 0) return;
    const H5I_type_t type = H5Iget_type(m_value);
    if (type == H5I_FILE) H5Fclose(m_value);
    else if (type == H5I_GROUP) H5Gclose(m_value);
    else if (type == H5I_DATASET) H5Dclose(m_value);
    else if (type == H5I_DATASPACE) H5Sclose(m_value);
    else if (type == H5I_ATTR) H5Aclose(m_value);
  }
  [[nodiscard]] hid_t get() const noexcept { return m_value; }

 private:
  hid_t m_value = -1;
};

template <typename T>
void writeAttributeScalar(
    hid_t group, const char* name, hid_t file_type, hid_t memory_type,
    const T& value) {
  Hdf5Handle space(H5Screate(H5S_SCALAR));
  Hdf5Handle attribute(H5Acreate2(
      group, name, file_type, space.get(), H5P_DEFAULT, H5P_DEFAULT));
  assert(attribute.get() >= 0);
  assert(H5Awrite(attribute.get(), memory_type, &value) >= 0);
}

template <typename T>
void writeAttributeArray6(
    hid_t group, const char* name, hid_t file_type, hid_t memory_type,
    const std::array<T, 6>& values) {
  hsize_t dimensions[1]{6U};
  Hdf5Handle space(H5Screate_simple(1, dimensions, nullptr));
  Hdf5Handle attribute(H5Acreate2(
      group, name, file_type, space.get(), H5P_DEFAULT, H5P_DEFAULT));
  assert(attribute.get() >= 0);
  assert(H5Awrite(attribute.get(), memory_type, values.data()) >= 0);
}

template <typename T>
void writeDataset1d(
    hid_t group, const char* name, hid_t file_type, hid_t memory_type,
    const T* values, std::size_t count) {
  hsize_t dimensions[1]{static_cast<hsize_t>(count)};
  Hdf5Handle space(H5Screate_simple(1, dimensions, nullptr));
  Hdf5Handle dataset(H5Dcreate2(
      group, name, file_type, space.get(), H5P_DEFAULT, H5P_DEFAULT,
      H5P_DEFAULT));
  assert(dataset.get() >= 0);
  assert(H5Dwrite(
      dataset.get(), memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >=
      0);
}

void writeGasSource(const std::filesystem::path& path) {
  Hdf5Handle file(H5Fcreate(
      path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
  Hdf5Handle header(H5Gcreate2(
      file.get(), "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  std::array<std::int32_t, 6> local{1, 0, 0, 0, 0, 0};
  std::array<std::uint32_t, 6> total{1, 0, 0, 0, 0, 0};
  std::array<std::uint32_t, 6> high{};
  std::array<double, 6> mass_table{};
  writeAttributeArray6(
      header.get(), "NumPart_ThisFile", H5T_STD_I32LE, H5T_NATIVE_INT32,
      local);
  writeAttributeArray6(
      header.get(), "NumPart_Total", H5T_STD_U32LE, H5T_NATIVE_UINT32,
      total);
  writeAttributeArray6(
      header.get(), "NumPart_Total_HighWord", H5T_STD_U32LE,
      H5T_NATIVE_UINT32, high);
  writeAttributeArray6(
      header.get(), "MassTable", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      mass_table);
  const double time = 1.0;
  const double redshift = 0.0;
  const double box_size = 50.0;
  const double omega_matter = 0.315;
  const double omega_lambda = 0.685;
  const double hubble_param = 0.674;
  const std::int32_t file_count = 1;
  writeAttributeScalar(
      header.get(), "Time", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, time);
  writeAttributeScalar(
      header.get(), "Redshift", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      redshift);
  writeAttributeScalar(
      header.get(), "BoxSize", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      box_size);
  writeAttributeScalar(
      header.get(), "Omega0", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      omega_matter);
  writeAttributeScalar(
      header.get(), "OmegaLambda", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      omega_lambda);
  writeAttributeScalar(
      header.get(), "HubbleParam", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      hubble_param);
  writeAttributeScalar(
      header.get(), "NumFilesPerSnapshot", H5T_STD_I32LE,
      H5T_NATIVE_INT32, file_count);

  Hdf5Handle gas(H5Gcreate2(
      file.get(), "/PartType0", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  const std::array<double, 3> coordinates{1.0, 2.0, 3.0};
  const std::array<double, 3> velocities{4.0, 0.0, 0.0};
  hsize_t vector_dimensions[2]{1U, 3U};
  Hdf5Handle vector_space(H5Screate_simple(2, vector_dimensions, nullptr));
  Hdf5Handle position(H5Dcreate2(
      gas.get(), "Coordinates", H5T_IEEE_F64LE, vector_space.get(),
      H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  Hdf5Handle velocity(H5Dcreate2(
      gas.get(), "Velocities", H5T_IEEE_F64LE, vector_space.get(),
      H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  assert(H5Dwrite(
      position.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
      coordinates.data()) >= 0);
  assert(H5Dwrite(
      velocity.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
      velocities.data()) >= 0);
  const double mass = 2.0;
  const double internal_energy = 5.0;
  const std::uint64_t id = 101U;
  writeDataset1d(
      gas.get(), "Masses", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &mass, 1U);
  writeDataset1d(
      gas.get(), "ParticleIDs", H5T_STD_U64LE, H5T_NATIVE_UINT64, &id, 1U);
  writeDataset1d(
      gas.get(), "InternalEnergy", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      &internal_energy, 1U);
}

std::string directConfigText(const std::filesystem::path& source) {
  return
      "[mode]\nmode = zoom_in\nic_file = " + source.string() +
      "\nic_convention = gadget_arepo_bridge_v1\n"
      "ic_bridge_source_length_unit_to_si = 3.0856775814913673e22\n"
      "ic_bridge_source_mass_unit_to_si = 1.98847e30\n"
      "ic_bridge_source_velocity_unit_to_si = 1000\n"
      "ic_bridge_coordinate_frame = comoving\n"
      "ic_bridge_velocity_convention = physical_peculiar\n"
      "ic_bridge_length_hubble_exponent = 0\n"
      "ic_bridge_length_scale_factor_exponent = 0\n"
      "ic_bridge_mass_hubble_exponent = 0\n"
      "ic_bridge_mass_scale_factor_exponent = 0\n"
      "ic_bridge_velocity_hubble_exponent = 0\n"
      "ic_bridge_velocity_scale_factor_exponent = 0\n"
      "ic_gas_density_policy = use_config_value\n"
      "ic_gas_density_value_code = 7.5\n";
}

// A9 (EXP-N04): 64 dark-matter particles and 64 neutrino particles at rest on
// two interleaved lattices, with the background density of each component.
constexpr double k_nu_box_mpc = 50.0;
constexpr double k_nu_a_begin = 0.02;

std::string neutrinoConfigText(const std::filesystem::path& source, const std::filesystem::path& root,
                               const std::string& method) {
  std::string text = directConfigText(source);
  text.replace(text.find("mode = zoom_in"), 14U, "mode = cosmo_cube");
  return text +
      "[cosmology]\nomega_matter = 0.315\nomega_lambda = 0.684920430346181\nomega_baryon = 0.049\n"
      "hubble_param = 0.674\nradiation_background = photons_neutrinos\nt_cmb0_k = 2.7255\nn_ur = 2.0328\n"
      "ncdm_masses_ev = 0.06\nncdm_temperature_ratio = 0.71611\nbox_size = 50.0\n"
      "[numerics]\na_begin = 0.02\na_end = 1.0\nmax_global_steps = 2\ntreepm_pm_grid = 16\n"
      "[physics]\nenable_cooling = false\nenable_star_formation = false\nenable_feedback = false\n"
      "enable_stellar_evolution = false\n"
      "[analysis]\nscience_light_interval_steps = 1\n"
      "[neutrinos]\nmethod = " + method + "\nparticle_max_drift_cells = 0.5\nprofile_bins = 4\nspectrum_mesh = 8\n"
      "profile_r_min_mpc_comoving = 1.0\nprofile_r_max_mpc_comoving = 10.0\n"
      "[output]\nrun_name = nu_" + method + "\noutput_directory = " + root.string() +
      "\nsnapshot_interval_steps = 1\nwrite_restarts = true\n";
}

// uniform: both lattices undisturbed and zero contrast, so no force acts and
// every delta-f weight is exactly zero.
void writeNeutrinoSource(const std::filesystem::path& path, const cosmosim::core::SimulationConfig& config,
                         bool uniform = false) {
  namespace core = cosmosim::core;
  const core::LambdaCdmBackground background(core::cosmologyBackgroundConfigFromSimulation(config));
  const core::UnitSystem units = core::makeUnitSystem(
      config.units.length_unit, config.units.mass_unit, config.units.velocity_unit);
  const double box_m = k_nu_box_mpc * 3.0856775814913673e22;
  const double volume = box_m * box_m * box_m;
  // Source units are 1.98847e30 kg.
  const double cold_mass =
      background.coldMatterDensityParameter0() * background.criticalDensity0Si() * volume / 64.0 / 1.98847e30;
  const double nu_mass = cosmosim::neutrinos::neutrinoRestMassDensitySi(
      0.06, config.cosmology.radiation_species.ncdm_temperature_ratio * 2.7255) * volume / 64.0 / 1.98847e30;

  Hdf5Handle file(H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
  Hdf5Handle header(H5Gcreate2(file.get(), "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  const std::array<std::int32_t, 6> local{0, 64, 64, 0, 0, 0};
  const std::array<std::uint32_t, 6> total{0, 64, 64, 0, 0, 0};
  const std::array<std::uint32_t, 6> high{};
  const std::array<double, 6> mass_table{};
  writeAttributeArray6(header.get(), "NumPart_ThisFile", H5T_STD_I32LE, H5T_NATIVE_INT32, local);
  writeAttributeArray6(header.get(), "NumPart_Total", H5T_STD_U32LE, H5T_NATIVE_UINT32, total);
  writeAttributeArray6(header.get(), "NumPart_Total_HighWord", H5T_STD_U32LE, H5T_NATIVE_UINT32, high);
  writeAttributeArray6(header.get(), "MassTable", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, mass_table);
  const std::array<std::pair<const char*, double>, 6> scalars{{{"Time", k_nu_a_begin},
      {"Redshift", 1.0 / k_nu_a_begin - 1.0}, {"BoxSize", k_nu_box_mpc}, {"Omega0", 0.315},
      {"OmegaLambda", 0.684920430346181}, {"HubbleParam", 0.674}}};
  for (const auto& [name, value] : scalars) {
    writeAttributeScalar(header.get(), name, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, value);
  }
  const std::int32_t file_count = 1;
  writeAttributeScalar(header.get(), "NumFilesPerSnapshot", H5T_STD_I32LE, H5T_NATIVE_INT32, file_count);

  for (int type = 1; type <= 2; ++type) {
    const std::string group_name = "/PartType" + std::to_string(type);
    Hdf5Handle group(H5Gcreate2(file.get(), group_name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    std::array<double, 192> positions{};
    const std::array<double, 192> velocities{};
    std::array<double, 64> masses{};
    std::array<std::uint64_t, 64> ids{};
    for (std::size_t i = 0; i < 64U; ++i) {
      const double offset = type == 1 ? 0.25 : 0.75;
      positions[3U * i] = (static_cast<double>(i % 4U) + offset) * k_nu_box_mpc / 4.0;
      positions[3U * i + 1U] = (static_cast<double>((i / 4U) % 4U) + offset) * k_nu_box_mpc / 4.0;
      positions[3U * i + 2U] = (static_cast<double>(i / 16U) + offset) * k_nu_box_mpc / 4.0;
      // Half of the dark matter forms one tight clump, so there is a halo.
      if (!uniform && type == 1 && i < 32U) {
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          positions[3U * i + axis] = 25.0 + 0.4 * static_cast<double>((i >> (2U * axis)) % 4U);
        }
      }
      masses[i] = type == 1 ? cold_mass : nu_mass;
      ids[i] = static_cast<std::uint64_t>(type) * 1000U + i;
    }
    const hsize_t dims[2]{64U, 3U};
    Hdf5Handle space(H5Screate_simple(2, dims, nullptr));
    Hdf5Handle position(H5Dcreate2(group.get(), "Coordinates", H5T_IEEE_F64LE, space.get(),
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    Hdf5Handle velocity(H5Dcreate2(group.get(), "Velocities", H5T_IEEE_F64LE, space.get(),
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    assert(H5Dwrite(position.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, positions.data()) >= 0);
    assert(H5Dwrite(velocity.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, velocities.data()) >= 0);
    writeDataset1d(group.get(), "Masses", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, masses.data(), 64U);
    writeDataset1d(group.get(), "ParticleIDs", H5T_STD_U64LE, H5T_NATIVE_UINT64, ids.data(), 64U);
    if (type == 2) {
      std::array<double, 64> contrast{};
      contrast.fill(uniform ? 0.0 : 0.25);
      writeDataset1d(group.get(), "CHUI_NeutrinoDensityContrast", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
                     contrast.data(), 64U);
    }
  }
}

// The thermal velocities are added once at start, the delta-f lane is read only
// for delta_f, and a full run takes its steps.
// The delta-f weights the gravity solve really deposits (read back from the
// operational events of a run). With no perturbation they are zero at every
// force evaluation of the first step: kick, force refresh and second kick.
void checkUniformDeltaFWeights(const std::filesystem::path& root) {
  namespace core = cosmosim::core;
  const std::filesystem::path source = root / "nu_uniform.hdf5";
  std::string text = neutrinoConfigText(source, root, "delta_f");
  const auto name = text.find("run_name = nu_delta_f");
  text.replace(name, std::string("run_name = nu_delta_f").size(), "run_name = nu_uniform");
  const auto frozen = core::loadFrozenConfigFromString(text, "nu_uniform");
  writeNeutrinoSource(source, frozen.config, true);
  cosmosim::workflows::ReferenceWorkflowOptions one_step;
  one_step.max_steps_override = 1U;
  const auto report = cosmosim::workflows::ReferenceWorkflowRunner(frozen).run(root / "uniform", one_step);
  std::ifstream events(report.operational_report_json_path);
  const std::string json((std::istreambuf_iterator<char>(events)), std::istreambuf_iterator<char>());
  const std::string key = "\"max_abs_weight\": \"";
  std::size_t solves = 0U;
  for (std::size_t at = json.find(key); at != std::string::npos; at = json.find(key, at + 1U)) {
    const double weight = std::stod(json.substr(at + key.size()));
    std::printf("uniform delta_f solve %zu max_abs_weight=%.3e\n", solves, weight);
    assert(weight < 1.0e-12);
    ++solves;
  }
  assert(solves >= 2U);
}

void checkNeutrinoParticles(const std::filesystem::path& root,
                            const cosmosim::workflows::RuntimeServices& services) {
  namespace core = cosmosim::core;
  for (const std::string method : {"particles", "delta_f"}) {
    const std::filesystem::path source = root / ("nu_" + method + ".hdf5");
    const std::string text = neutrinoConfigText(source, root, method);
    const auto frozen = core::loadFrozenConfigFromString(text, "nu_" + method);
    writeNeutrinoSource(source, frozen.config);
    const cosmosim::workflows::internal::InitialConditionRuntime runtime(frozen, services);
    const std::filesystem::path run_directory = root / ("nu_materialize_" + method);
    std::filesystem::create_directories(run_directory);
    const auto started = runtime.materialize(cosmosim::workflows::ReferenceWorkflowOptions{}, run_directory);
    const core::SimulationState& state = started.state;
    assert(state.particles.size() == 128U);
    const auto model = cosmosim::neutrinos::makeNeutrinoParticleModel(frozen.config);
    std::size_t neutrino_count = 0U;
    for (std::size_t i = 0; i < state.particles.size(); ++i) {
      const bool neutrino = state.particle_sidecar.species_tag[i] ==
          static_cast<std::uint32_t>(core::ParticleSpecies::kNeutrino);
      const double ux = state.particles.velocity_x_peculiar[i];
      const double uy = state.particles.velocity_y_peculiar[i];
      const double uz = state.particles.velocity_z_peculiar[i];
      if (!neutrino) {
        assert(ux == 0.0 && uy == 0.0 && uz == 0.0);
        continue;
      }
      ++neutrino_count;
      const std::uint64_t id = state.particle_sidecar.particle_id[i];
      const auto thermal = model.thermalVelocityCode(id, k_nu_a_begin);
      assert(ux == thermal[0] && uy == thermal[1] && uz == thermal[2]);
      if (method == "delta_f") {
        assert(state.particle_sidecar.neutrino_density_contrast.at(i) == 0.25);
        const double weight = model.weight(id, ux * ux + uy * uy + uz * uz, k_nu_a_begin, 0.25);
        assert(std::abs(weight - 0.2) < 1.0e-12);
      }
    }
    assert(neutrino_count == 64U);
    assert(method == "delta_f" || state.particle_sidecar.neutrino_density_contrast.empty());

    const cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
    const auto report = runner.run(root / ("nu_run_" + method), cosmosim::workflows::ReferenceWorkflowOptions{});
    assert(report.completed_steps == 2U);
    assert(report.restart_roundtrip_ok && report.snapshot_roundtrip_ok);
    assert(report.global_particle_count == 128U);
    // The halo profile is written at every accepted step with its header.
    const std::filesystem::path diagnostics = root / ("nu_run_" + method) / ("nu_" + method) / "diagnostics";
    std::ifstream profile(diagnostics / "neutrino_halo_profile_step00000002.csv");
    std::string header;
    assert(std::getline(profile, header) && header.find("chui_neutrino_halo_profile_v1") != std::string::npos);
    std::size_t rows = 0U;
    for (std::string line; std::getline(profile, line);) {
      rows += !line.empty() && line[0] >= '0' && line[0] <= '9' ? 1U : 0U;
    }
    assert(rows >= 5U);  // the central ball and four shells of at least one halo

    // Spectra: four bins, and the delta-f weight 0.2 of the initial state
    // barely moves in two tiny steps.
    std::ifstream spectrum(diagnostics / "neutrino_particle_spectrum_step00000002.csv");
    std::size_t bins = 0U;
    double weight_mean = 0.0;
    for (std::string line; std::getline(spectrum, line);) {
      if (line.rfind("# weight_mean = ", 0) == 0U) weight_mean = std::stod(line.substr(16U));
      bins += !line.empty() && line[0] >= '0' && line[0] <= '9' ? 1U : 0U;
    }
    assert(bins == 4U);
    assert(method == "particles" ? weight_mean == 1.0 : std::abs(weight_mean - 0.2) < 0.05);

    // Stop after one step and resume: same final state as the uninterrupted
    // two-step run, with the delta-f lane carried by the checkpoint.
    cosmosim::workflows::ReferenceWorkflowOptions first_half;
    first_half.max_steps_override = 1U;
    const auto first = runner.run(root / ("nu_first_" + method), first_half);
    const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
    assert(checkpoint.state.species.count_by_species[
               static_cast<std::size_t>(core::ParticleSpecies::kNeutrino)] == 64U);
    assert(method == "particles" ? checkpoint.state.particle_sidecar.neutrino_density_contrast.empty()
                                 : checkpoint.state.particle_sidecar.neutrino_density_contrast.size() == 128U);
    cosmosim::workflows::ReferenceWorkflowOptions second_half;
    second_half.max_steps_override = 1U;
    second_half.restart_state_override = &checkpoint;
    const auto resumed = runner.run(root / ("nu_resumed_" + method), second_half);
    assert(resumed.final_state_digest == report.final_state_digest);
  }
}

void writeManifestRuntimeConfig(
    const std::filesystem::path& path,
    std::string_view optional_ic_file = {}) {
  std::ofstream output(path);
  output << "[mode]\nmode = zoom_in\n";
  if (!optional_ic_file.empty()) {
    output << "ic_file = " << optional_ic_file << "\n";
  }
  output << "ic_convention = manifest_v1\n"
         << "ic_manifest_file = source.audit.json\n"
         << "\n[output]\nrun_name = manifest_runtime_test\n"
         << "output_directory = outputs\n";
}

}  // namespace

#if COSMOSIM_ENABLE_MPI
// Under mpiexec (CTest _mpi_np2/_np4): the neutrino run with stop and resume
// and a rejected, retried step on several ranks.
int runNeutrinoRanks(int world_size, int world_rank) {
  namespace core = cosmosim::core;
  const std::filesystem::path root =
      std::filesystem::current_path() / ("manifest_runtime_ranks_tmp_np" + std::to_string(world_size));
  if (world_rank == 0) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  for (const std::string method : {"particles", "delta_f"}) {
    const std::filesystem::path source = root / ("nu_" + method + ".hdf5");
    std::string text = neutrinoConfigText(source, root, method);
    text += "[parallel]\nmpi_ranks_expected = " + std::to_string(world_size) + "\n";
    const auto frozen = core::loadFrozenConfigFromString(text, "nu_" + method);
    if (world_rank == 0) writeNeutrinoSource(source, frozen.config);
    MPI_Barrier(MPI_COMM_WORLD);
    const cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
    const auto full = runner.run(root / ("run_" + method), cosmosim::workflows::ReferenceWorkflowOptions{});
    assert(full.completed_steps == 2U && full.global_particle_count == 128U);
    assert(full.restart_roundtrip_ok && full.snapshot_roundtrip_ok);

    cosmosim::workflows::ReferenceWorkflowOptions one_step;
    one_step.max_steps_override = 1U;
    const auto first = runner.run(root / ("first_" + method), one_step);
    const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
    one_step.restart_state_override = &checkpoint;
    const auto resumed = runner.run(root / ("resumed_" + method), one_step);
    assert(resumed.final_state_digest == full.final_state_digest);

    // A rejected first step is rolled back and retried at half the interval,
    // with every neutrino particle and its lane intact.
    const auto retry_frozen = core::loadFrozenConfigFromString(
        text + "[numerics]\nglobal_step_max_retries = 1\n", "nu_retry_" + method);
    cosmosim::workflows::ReferenceWorkflowOptions reject;
    reject.global_step_test_reject_point =
        cosmosim::workflows::GlobalStepTestRejectPoint::kAfterSecondSourceHalf;
    const auto retried = cosmosim::workflows::ReferenceWorkflowRunner(retry_frozen).run(root / ("retry_" + method), reject);
    assert(retried.completed_steps == 2U && retried.global_particle_count == 128U);
    assert(retried.final_time_code < full.final_time_code);  // the first step was halved
    assert(retried.restart_roundtrip_ok);
    if (world_rank == 0) {
      std::printf("np=%d method=%s final_state_digest=%llu\n", world_size, method.c_str(),
                  static_cast<unsigned long long>(full.final_state_digest));
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (world_rank == 0) std::filesystem::remove_all(root);
  return 0;
}

#endif

int main(int argc, char**) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(nullptr, nullptr);
  struct MpiGuard { ~MpiGuard() { MPI_Finalize(); } } mpi_guard;
  int world_size = 1;
  int world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  // Any argument selects the rank run on one rank too.
  if (world_size > 1 || argc > 1) return runNeutrinoRanks(world_size, world_rank);
#endif
  const std::filesystem::path root =
      std::filesystem::current_path() / "manifest_runtime_test_tmp";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const std::filesystem::path source = root / "source.hdf5";
  const std::filesystem::path manifest_path = root / "source.audit.json";
  writeGasSource(source);

  const auto direct_frozen = cosmosim::core::loadFrozenConfigFromString(
      directConfigText(source), "direct_manifest_seed");
  const auto direct = cosmosim::io::readGadgetArepoHdf5Ic(
      source, direct_frozen.config);
  assert(direct.report.manifest.has_value());
  auto manifest = *direct.report.manifest;
  manifest.source_files = {source.filename()};
  cosmosim::io::writeIcManifestJson(manifest, manifest_path);

  const std::filesystem::path runtime_config = root / "runtime.param.txt";
  writeManifestRuntimeConfig(runtime_config);
  const auto frozen = cosmosim::core::loadFrozenConfigFromFile(runtime_config);
  assert(
      frozen.config.mode.ic_gas_density_policy ==
      cosmosim::core::InitialConditionMissingFieldPolicy::kReject);
  assert(frozen.config.mode.ic_file == "generated");

  cosmosim::parallel::MpiContext mpi_context(false, 1, 0);
  cosmosim::core::ProfilerSession profiler(false);
  const cosmosim::workflows::RuntimeServices services{
      .mpi_context = mpi_context,
      .profiler = profiler,
      .deterministic_execution = true};
  const cosmosim::workflows::internal::InitialConditionRuntime runtime(
      frozen, services);
  const std::filesystem::path runtime_run_directory = root / "run";
  std::filesystem::create_directories(runtime_run_directory);
  const auto started = runtime.materialize(
      cosmosim::workflows::ReferenceWorkflowOptions{}, runtime_run_directory);
  assert(started.state.particles.size() == 1U);
  assert(started.state.gas_cells.size() == 1U);
  assert(
      started.import_report.provenance_authority ==
      "supplied_manifest_v1");
  assert(started.state.gas_cells.density_code[0] == 7.5);
  assert(
      started.state.gas_cells.density_code ==
      direct.state.gas_cells.density_code);
  assert(started.import_report.manifest.has_value());
  const auto contract = std::find_if(
      started.import_report.manifest->missing_field_contracts.begin(),
      started.import_report.manifest->missing_field_contracts.end(),
      [](const cosmosim::io::IcMissingFieldContract& value) {
        return value.field_path == "/PartType0/Density";
      });
  assert(contract !=
      started.import_report.manifest->missing_field_contracts.end());
  assert(
      contract->policy ==
      cosmosim::io::IcMissingFieldPolicy::kUseConfigValue);
  assert(contract->configured_value_code == 7.5);

  const std::filesystem::path conflicting_config =
      root / "runtime_conflicting.param.txt";
  writeManifestRuntimeConfig(conflicting_config, "different.hdf5");
  const auto conflicting =
      cosmosim::core::loadFrozenConfigFromFile(conflicting_config);
  const cosmosim::workflows::internal::InitialConditionRuntime
      conflicting_runtime(conflicting, services);
  bool conflict_rejected = false;
  try {
    const std::filesystem::path conflicting_run_directory =
        root / "conflicting_run";
    std::filesystem::create_directories(conflicting_run_directory);
    (void)conflicting_runtime.materialize(
        cosmosim::workflows::ReferenceWorkflowOptions{},
        conflicting_run_directory);
  } catch (const std::invalid_argument& error) {
    conflict_rejected =
        std::string(error.what()).find("conflicting mode.ic_file") !=
        std::string::npos;
  }
  assert(conflict_rejected);

  // Neutrino runs need the TreePM backend; a build without FFTW skips them.
  if (cosmosim::gravity::treePmSupportedByBuild()) {
    checkUniformDeltaFWeights(root);
    checkNeutrinoParticles(root, services);
#if COSMOSIM_ENABLE_MPI
    // Stop and resume plus a rejected, retried step (the rank run on one rank).
    runNeutrinoRanks(1, 0);
#endif
  }

  std::filesystem::remove_all(root);
  return 0;
}
