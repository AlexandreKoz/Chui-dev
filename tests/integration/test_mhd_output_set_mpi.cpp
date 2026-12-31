// CHUI MHD Pass 20C (R20-07): a magnetized state through the PRODUCTION
// runtime output caller (writeRuntimeOutputs -> maybeWriteOutputs), read back
// with the production readers, at np1/2/4 (unequal patch counts; the last
// rank of a multi-rank world owns no gas).
//
// Cases: sharded v7 with /MHD/FaceFlux on and off; collective single-file v7
// where the build supports it; MHD disabled (v6 / v25); MHD with radiation
// moments (v28); exact checkpoint restart through set admission; node-pool
// pressure; the MP08 8 MiB chunk staging cap.
//
// Restart set faults: a one-rank failure at every commit phase, refusal to
// overwrite, stale partial and pre-contract files, reader refusal of missing,
// altered, duplicated, stale and foreign members, and /state/mhd corruption.
//
// The state is a hand-built admissible magnetized state: no MHD interval is
// advanced, so nothing here qualifies evolution (Pass 21A/21B).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../support/mhd_composition_fixture.hpp"
#include "../support/mpi_test_workspace.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/node_memory_admission.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/provenance.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/gravity/pm_solver.hpp"
#include "cosmosim/io/mhd_restart_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/io/snapshot_hdf5.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/parallel/node_memory_pool.hpp"
#include "cosmosim/workflows/analysis_runtime.hpp"
#include "cosmosim/workflows/gravity_runtime.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "io/internal/file_sha256.hpp"
#include "io/internal/transactional_file.hpp"
#include "workflows/internal/output_restart_runtime.hpp"

#include <hdf5.h>
#include <mpi.h>
#if defined(__linux__)
#include <sys/inotify.h>
#include <unistd.h>
#endif

namespace {

namespace core = cosmosim::core;
namespace io = cosmosim::io;
namespace parallel = cosmosim::parallel;
namespace workflows = cosmosim::workflows;
namespace fixture = mhd_composition_fixture;

constexpr std::uint16_t k_leaf = 4U;
constexpr std::uint32_t k_leaf_cells = 4U * 4U * 4U;
constexpr double k_scale_factor = 0.5;
constexpr double k_time_code = 0.25;
constexpr std::uint64_t k_step = 7U;
constexpr std::uint64_t k_mib = 1024ULL * 1024ULL;

int g_rank = 0;
int g_size = 1;

std::size_t patchesOfRank(int rank, int size) {
  if (size == 1) return 2U;
  return rank == size - 1 ? 0U : static_cast<std::size_t>(rank) + 1U;
}

std::size_t firstPatchOfRank(int rank, int size) {
  std::size_t first = 0U;
  for (int r = 0; r < rank; ++r) first += patchesOfRank(r, size);
  return first;
}

void barrier() {
  MPI_Barrier(MPI_COMM_WORLD);
}

std::string broadcastString(std::string value) {
  unsigned long long length = value.size();
  MPI_Bcast(&length, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  value.resize(static_cast<std::size_t>(length));
  if (length != 0U) MPI_Bcast(value.data(), static_cast<int>(length), MPI_CHAR, 0, MPI_COMM_WORLD);
  return value;
}

// Exactly solenoidal per patch: B_x uniform (shared x faces agree), B_y a
// function of (i,k), B_z of (i,j). The values have no short binary form, so a
// bitwise comparison detects any conversion.
core::MagneticFaceSoa facesOfRank(int rank, int size, const std::string& table_sha) {
  core::MagneticFaceSoa faces{};
  faces.coefficient_table_sha256 = table_sha;
  const double width = 1.0 / static_cast<double>(k_leaf);
  const double area = width * width;
  const std::size_t n = k_leaf;
  for (std::size_t p = 0; p < patchesOfRank(rank, size); ++p) {
    const std::size_t global_patch = firstPatchOfRank(rank, size) + p;
    core::MagneticFacePatchRecord r{};
    r.patch_id = 1U + global_patch;
    r.geometry_generation = 1U;
    r.level = 0;
    r.nx = r.ny = r.nz = k_leaf;
    r.cell_width_x_comoving = r.cell_width_y_comoving = r.cell_width_z_comoving = width;
    r.origin_x_comoving = static_cast<double>(global_patch);
    r.flux_x_offset = faces.face_flux_x_comoving.size();
    r.flux_y_offset = faces.face_flux_y_comoving.size();
    r.flux_z_offset = faces.face_flux_z_comoving.size();
    faces.face_flux_x_comoving.insert(faces.face_flux_x_comoving.end(), (n + 1U) * n * n, 0.5 * area);
    for (std::size_t k = 0; k < n; ++k) {
      for (std::size_t j = 0; j <= n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
          faces.face_flux_y_comoving.push_back(
              area * 0.2 * std::sin(1.3 * static_cast<double>(i + 4U * global_patch) + 0.7 * static_cast<double>(k)));
        }
      }
    }
    for (std::size_t k = 0; k <= n; ++k) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
          faces.face_flux_z_comoving.push_back(
              area * 0.1 * std::cos(0.9 * static_cast<double>(i + 4U * global_patch) + 1.1 * static_cast<double>(j)));
        }
      }
    }
    faces.patches.push_back(r);
  }
  return faces;
}

core::SimulationState makeState(const core::FrozenConfig& frozen, bool magnetized, const std::string& table_sha) {
  const std::size_t patch_count = patchesOfRank(g_rank, g_size);
  const std::size_t cell_count = patch_count * k_leaf_cells;
  core::SimulationState state;
  state.resizeCells(cell_count);
  state.resizePatches(patch_count);
  const double width = 1.0 / static_cast<double>(k_leaf);
  std::vector<core::GasCellIdentityRecord> records;
  records.reserve(cell_count);
  for (std::size_t p = 0; p < patch_count; ++p) {
    const std::size_t global_patch = firstPatchOfRank(g_rank, g_size) + p;
    const cosmosim::amr::PatchDescriptor descriptor{
        .patch_id = 1U + global_patch, .parent_patch_id = 0U, .level = 0U, .morton_key = 1U + global_patch,
        .origin_comov = {static_cast<double>(global_patch), 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
        .cell_dims = {k_leaf, k_leaf, k_leaf}};
    cosmosim::amr::writePatchDescriptorToStateRow(state, p, descriptor);
    state.patches.first_cell[p] = static_cast<std::uint32_t>(p * k_leaf_cells);
    state.patches.cell_count[p] = k_leaf_cells;
    state.patches.owning_rank[p] = g_rank;
    for (std::uint32_t c = 0; c < k_leaf_cells; ++c) {
      const std::size_t row = p * k_leaf_cells + c;
      const std::size_t i = c % k_leaf;
      const std::size_t j = (c / k_leaf) % k_leaf;
      const std::size_t k = c / (static_cast<std::size_t>(k_leaf) * k_leaf);
      const double rho = 1.0 + 0.1 * width * static_cast<double>(i);
      state.cells.center_x_comoving[row] = static_cast<double>(global_patch) + width * (static_cast<double>(i) + 0.5);
      state.cells.center_y_comoving[row] = width * (static_cast<double>(j) + 0.5);
      state.cells.center_z_comoving[row] = width * (static_cast<double>(k) + 0.5);
      state.cells.patch_index[row] = static_cast<std::uint32_t>(p);
      state.cells.mass_code[row] = rho * width * width * width;
      const std::uint64_t id = 1000U + global_patch * k_leaf_cells + c;
      state.gas_cells.gas_cell_id[row] = id;
      state.gas_cells.density_code[row] = rho;
      state.gas_cells.pressure_code[row] = 1.0;
      state.gas_cells.internal_energy_code[row] = 1.5 / rho;
      state.gas_cells.velocity_x_peculiar[row] = 0.05;
      state.gas_cells.sound_speed_code[row] = std::sqrt((5.0 / 3.0) / rho);
      records.push_back(core::GasCellIdentityRecord{
          .gas_cell_id = id, .parent_particle_id = std::nullopt, .owning_patch_id = 1U + global_patch,
          .local_cell_row = static_cast<std::uint32_t>(row)});
    }
  }
  state.gas_cell_identity.assign(std::move(records));
  if (magnetized) state.magnetic_faces = facesOfRank(g_rank, g_size, table_sha);
  state.metadata.scale_factor = k_scale_factor;
  state.metadata.step_index = k_step;
  state.metadata.normalized_config_hash_hex = frozen.provenance.config_hash_hex;
  return state;
}

// Grey M1 moments on the same leaves (zero patches on a rank without gas, but
// still initialized, as every rank of an RT run is).
void addRadiation(core::SimulationState& state, bool remainder) {
  core::RadiationMomentSoa& moments = state.radiation;
  moments.spectral_profile = "grey";
  moments.spectral_definition_sha256 = std::string(64U, 'a');
  moments.group_count = 1U;
  moments.scale_factor = k_scale_factor;
  for (const core::MagneticFacePatchRecord& face : state.magnetic_faces.patches) {
    core::RadiationPatchRecord r{};
    r.patch_id = face.patch_id;
    r.geometry_generation = face.geometry_generation;
    r.level = face.level;
    r.nx = face.nx;
    r.ny = face.ny;
    r.nz = face.nz;
    r.origin_x_comoving = face.origin_x_comoving;
    r.cell_width_x_comoving = r.cell_width_y_comoving = r.cell_width_z_comoving = face.cell_width_x_comoving;
    r.value_offset = moments.energy_density_comoving.size();
    moments.patches.push_back(r);
    for (std::uint32_t c = 0; c < k_leaf_cells; ++c) {
      const double energy = 1.0 + std::sin(static_cast<double>(c + k_leaf_cells * face.patch_id));
      moments.energy_density_comoving.push_back(energy);
      moments.flux_x_comoving.push_back(0.1 * energy);
      moments.flux_y_comoving.push_back(0.0);
      moments.flux_z_comoving.push_back(0.0);
      for (int s = 0; remainder && s < 5; ++s) {
        moments.species_remainder_mass_code.push_back(1.0e-24 * static_cast<double>(s + 1) * energy);
      }
    }
  }
}

core::IntegratorState makeIntegratorState(std::uint64_t step) {
  core::IntegratorState integrator;
  integrator.current_time_code = k_time_code;
  integrator.current_scale_factor = k_scale_factor;
  integrator.current_redshift = 1.0 / k_scale_factor - 1.0;
  integrator.time_si_per_code = 3.0856775814913673e16;
  integrator.dt_time_code = 0.001;
  integrator.step_index = step;
  integrator.current_boundary_kind = core::StepBoundaryKind::kCheckpointPoint;
  integrator.last_completed_boundary_kind = core::StepBoundaryKind::kCheckpointPoint;
  integrator.last_completed_restart_safe = true;
  return integrator;
}

class FixtureGravity final : public workflows::GravityRestartStateProvider {
 public:
  FixtureGravity(const core::SimulationConfig& config, const parallel::MpiContext& mpi)
      : m_shape{static_cast<std::size_t>(config.numerics.treepm_pm_grid_nx),
                static_cast<std::size_t>(config.numerics.treepm_pm_grid_ny),
                static_cast<std::size_t>(config.numerics.treepm_pm_grid_nz)},
        m_topology(parallel::buildDistributedExecutionTopology(
            m_shape.nx, m_shape.ny, m_shape.nz, mpi, config.parallel.mpi_ranks_expected, config.parallel.gpu_devices,
            false, 0, "slab")) {}
  [[nodiscard]] std::uint64_t decompositionEpoch() const noexcept override { return 1U; }
  [[nodiscard]] const cosmosim::gravity::PmGridShape& pmGridShape() const noexcept override { return m_shape; }
  [[nodiscard]] const parallel::DistributedExecutionTopology& runtimeTopology() const noexcept override {
    return m_topology;
  }
  [[nodiscard]] io::GravityForceCachePersistentView restartForceCacheView(
      const core::SimulationState&) const override {
    return {};
  }

 private:
  cosmosim::gravity::PmGridShape m_shape;
  parallel::DistributedExecutionTopology m_topology;
};

class FixtureAnalysis final : public workflows::AnalysisRuntime {
 public:
  void audit(workflows::AnalysisStageView&) override {}
  void executeDiagnostics(workflows::AnalysisStageView&) override {}
  [[nodiscard]] std::uint64_t estimateRequiredIncrementalBytes(
      const core::SimulationState&, std::uint64_t) const override {
    return 0U;
  }
  [[nodiscard]] std::string optionalCadenceProvenance() const override { return {}; }
  void finalizePending(std::uint64_t, double, double) override {}
};

struct OutputOptions {
  std::string layout = "sharded";
  bool face_flux = true;
  bool magnetized = true;
  bool radiation = false;
  bool remainder = true;  // radiation: carry a photochemistry remainder
  int ranks = 0;  // parallel.mpi_ranks_expected; 0 = the world size
  bool structural = false;  // output.snapshot_verification = structural
};

core::FrozenConfig makeConfig(const OutputOptions& options, const std::filesystem::path& table) {
  std::string text(fixture::k_base_config);
  const auto insert = [&](const std::string& section, const std::string& line) {
    const std::size_t at = text.find(section);
    CHUI_REQUIRE(at != std::string::npos);
    text.insert(at + section.size(), line);
  };
  insert("[output]\n", "snapshot_layout = " + options.layout + "\n");
  if (options.structural) insert("[output]\n", "snapshot_verification = structural\n");
  if (!options.magnetized) {
    text.erase(text.find("[mhd]\n"));
  } else {
    insert("[mhd_io]\n", std::string("output_face_flux = ") + (options.face_flux ? "true" : "false") + "\n");
    if (options.radiation) {
      // The only admissible combined profile is ideal RMHD: no table.
      const std::string nonideal = "mhd_ref_nonideal_v01";
      text.replace(text.find(nonideal), nonideal.size(), "mhd_ref_ideal_v01");
    } else {
      text += "\n[mhd_nonideal]\nenabled = true\nohmic_enabled = true\ncoefficient_provider = table\n"
              "coefficient_table_path = " + table.string() + "\ncomposition_id = solar\ngrain_model_id = none\n";
    }
  }
  if (options.radiation) {
    text += "\n[physics]\nenable_cooling = false\nrt_enabled = true\nrt_rmhd_coupling = ideal_reference\nrt_spectral_profile = grey\nrt_opacity_model = constant_reference\n"
            "rt_constant_absorption_cm2_g = 1.0e-16\nrt_allow_reference_models = true\nrt_boundary = periodic\n";
  }
  text += "\n[parallel]\nmpi_ranks_expected = " + std::to_string(options.ranks > 0 ? options.ranks : g_size) + "\n";
  return core::loadFrozenConfigFromString(text, "mhd_output_set");
}

struct Outputs {
  workflows::ReferenceWorkflowReport report;
  bool flushed = false;
};

Outputs writeOutputs(
    const core::FrozenConfig& frozen,
    const core::SimulationState& state,
    const parallel::MpiContext& mpi,
    core::MemoryGovernor& governor,
    const std::filesystem::path& case_directory,
    bool snapshot_due,
    bool checkpoint_due,
    std::uint64_t step = k_step) {
  Outputs outputs;
  outputs.report.shared_run_directory = case_directory / "run";
  char suffix[16];
  std::snprintf(suffix, sizeof(suffix), "_rank%03d", g_rank);
  outputs.report.run_directory = mpi.worldSize() > 1 ? case_directory / (std::string("run") + suffix)
                                            : outputs.report.shared_run_directory;
  std::filesystem::create_directories(outputs.report.run_directory);
  core::ProfilerSession profiler(false);
  const workflows::RuntimeServices services{
      .mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
  const FixtureGravity gravity(frozen.config, mpi);
  const FixtureAnalysis analysis;
  core::HierarchicalTimeBinScheduler scheduler(0U);
  scheduler.reset(0U, 0U, 8U);
  core::HierarchicalTimeBinScheduler gas_scheduler(0U);
  gas_scheduler.reset(static_cast<std::uint32_t>(state.cells.size()), 0U, 8U);
  outputs.flushed = workflows::internal::writeRuntimeOutputs(
      frozen, state, makeIntegratorState(step), scheduler, gas_scheduler, gravity, analysis, services, outputs.report,
      profiler, snapshot_due, checkpoint_due, 10U);
  return outputs;
}

std::unique_ptr<core::MemoryGovernor> makeGovernor(const core::SimulationState& state) {
  auto governor = std::make_unique<core::MemoryGovernor>(core::MemoryGovernorPolicy{});
  governor->setBaselineOwnedBytes(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
  return governor;
}

bool idle(const core::MemoryGovernor& governor) {
  const core::MemoryGovernorSnapshot snapshot = governor.snapshot();
  return snapshot.reserved_bytes == 0U && snapshot.committed_bytes == 0U;
}

// --- HDF5 readback helpers ----------------------------------------------
struct File {
  hid_t id;
  explicit File(const std::filesystem::path& path) : id(H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)) {
    CHUI_REQUIRE(id >= 0);
  }
  ~File() { H5Fclose(id); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
};

std::string stringAttribute(hid_t file, const char* object, const char* name) {
  const hid_t attribute = H5Aopen_by_name(file, object, name, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(attribute >= 0);
  const hid_t type = H5Aget_type(attribute);
  std::string value;
  if (H5Tis_variable_str(type) > 0) {
    char* text = nullptr;
    CHUI_REQUIRE(H5Aread(attribute, type, static_cast<void*>(&text)) >= 0);
    value = text != nullptr ? text : "";
    H5free_memory(text);
  } else {
    value.resize(H5Tget_size(type));
    CHUI_REQUIRE(H5Aread(attribute, type, value.data()) >= 0);
    value.resize(std::strlen(value.c_str()));
  }
  H5Tclose(type);
  H5Aclose(attribute);
  return value;
}

std::uint64_t u64Attribute(hid_t file, const char* object, const char* name) {
  const hid_t attribute = H5Aopen_by_name(file, object, name, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(attribute >= 0);
  std::uint64_t value = 0U;
  CHUI_REQUIRE(H5Aread(attribute, H5T_NATIVE_UINT64, &value) >= 0);
  H5Aclose(attribute);
  return value;
}

void requireSameFaces(const core::MagneticFaceSoa& read, const core::MagneticFaceSoa& expected) {
  CHUI_REQUIRE(read.patches.size() == expected.patches.size());
  for (std::size_t p = 0; p < expected.patches.size(); ++p) {
    const auto& a = read.patches[p];
    const auto& b = expected.patches[p];
    CHUI_REQUIRE(a.patch_id == b.patch_id && a.level == b.level && a.geometry_generation == b.geometry_generation);
    CHUI_REQUIRE(a.nx == b.nx && a.ny == b.ny && a.nz == b.nz);
    CHUI_REQUIRE(a.origin_x_comoving == b.origin_x_comoving && a.cell_width_x_comoving == b.cell_width_x_comoving);
    CHUI_REQUIRE(a.flux_x_offset == b.flux_x_offset && a.flux_y_offset == b.flux_y_offset &&
                 a.flux_z_offset == b.flux_z_offset);
  }
  // Bitwise f64.
  CHUI_REQUIRE(read.face_flux_x_comoving == expected.face_flux_x_comoving);
  CHUI_REQUIRE(read.face_flux_y_comoving == expected.face_flux_y_comoving);
  CHUI_REQUIRE(read.face_flux_z_comoving == expected.face_flux_z_comoving);
}

core::MagneticFaceSoa readFaceGroup(const std::filesystem::path& path, const std::string& table_sha) {
  const File file(path);
  io::MhdRestartExpectation expected;
  expected.reference_contract = std::string(io::k_mhd_restart_reference_contract);
  expected.coefficient_table_sha256 = table_sha;
  expected.scale_factor = k_scale_factor;
  io::MhdRestartGroupMetadata metadata;
  return io::readMhdRestartGroup(static_cast<std::int64_t>(file.id), expected, &metadata, "/MHD/FaceFlux");
}

// All ranks' faces in rank order: the collective group's global layout.
core::MagneticFaceSoa globalFaces(const std::string& table_sha) {
  core::MagneticFaceSoa all{};
  all.coefficient_table_sha256 = table_sha;
  for (int rank = 0; rank < g_size; ++rank) {
    core::MagneticFaceSoa part = facesOfRank(rank, g_size, table_sha);
    for (auto record : part.patches) {
      record.flux_x_offset += all.face_flux_x_comoving.size();
      record.flux_y_offset += all.face_flux_y_comoving.size();
      record.flux_z_offset += all.face_flux_z_comoving.size();
      all.patches.push_back(record);
    }
    all.face_flux_x_comoving.insert(all.face_flux_x_comoving.end(), part.face_flux_x_comoving.begin(),
                                    part.face_flux_x_comoving.end());
    all.face_flux_y_comoving.insert(all.face_flux_y_comoving.end(), part.face_flux_y_comoving.begin(),
                                    part.face_flux_y_comoving.end());
    all.face_flux_z_comoving.insert(all.face_flux_z_comoving.end(), part.face_flux_z_comoving.begin(),
                                    part.face_flux_z_comoving.end());
  }
  return all;
}

void requireSnapshot(
    const Outputs& outputs,
    const OutputOptions& options,
    const core::SimulationState& state,
    const std::string& table_sha,
    bool collective) {
  CHUI_REQUIRE(outputs.flushed);
  CHUI_REQUIRE(outputs.report.snapshot_roundtrip_ok);
  const io::SnapshotMemberInspection member = io::inspectSnapshotMemberHdf5(outputs.report.snapshot_path);
  CHUI_REQUIRE(member.schema_version == (options.magnetized ? 7U : 6U));
  {
    const File file(outputs.report.snapshot_path);
    CHUI_REQUIRE((H5Lexists(file.id, "/MHD", H5P_DEFAULT) > 0) == options.magnetized);
    if (!options.magnetized) return;
    CHUI_REQUIRE(stringAttribute(file.id, "/Header", "CoefficientTableSha256") == table_sha);
    CHUI_REQUIRE(stringAttribute(file.id, "/Header", "CoefficientProvider") == (table_sha.empty() ? "none" : "table"));
    CHUI_REQUIRE((H5Lexists(file.id, "/MHD/FaceFlux", H5P_DEFAULT) > 0) == options.face_flux);
  }
  if (options.face_flux) {
    requireSameFaces(readFaceGroup(outputs.report.snapshot_path, table_sha),
                     collective ? globalFaces(table_sha) : state.magnetic_faces);
  }
}

#if COSMOSIM_ENABLE_HDF5
// A checkpoint of /state/radiation version 1 (no remainder dataset) still loads,
// with a zero (empty) remainder. An empty remainder adds nothing to the payload
// digest, so relabelling the group reproduces the version 1 layout.
void requireVersionOneLoads(const std::filesystem::path& restart_path) {
  const std::filesystem::path copy = restart_path.parent_path() / "radiation_group_v1.hdf5";
  std::filesystem::copy_file(restart_path, copy);
  {
    const hid_t file = H5Fopen(copy.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    CHUI_REQUIRE(file >= 0);
    CHUI_REQUIRE(H5Ldelete(file, "/state/radiation/species_remainder_mass_code", H5P_DEFAULT) >= 0);
    const hid_t group = H5Gopen2(file, "/state/radiation", H5P_DEFAULT);
    CHUI_REQUIRE(group >= 0);
    const hid_t attribute = H5Aopen(group, "schema_version", H5P_DEFAULT);
    CHUI_REQUIRE(attribute >= 0);
    std::uint32_t version = 0U;
    CHUI_REQUIRE(H5Aread(attribute, H5T_NATIVE_UINT32, &version) >= 0 && version == 2U);
    version = 1U;
    CHUI_REQUIRE(H5Awrite(attribute, H5T_NATIVE_UINT32, &version) >= 0);
    H5Aclose(attribute);
    H5Gclose(group);
    H5Fclose(file);
  }
  const io::RestartReadResult old = io::readRestartCheckpointHdf5(copy);
  CHUI_REQUIRE(old.payload_integrity_verified);
  CHUI_REQUIRE(old.state.radiation.species_remainder_mass_code.empty());
  CHUI_REQUIRE(!old.state.radiation.energy_density_comoving.empty());
}
#endif

void requireRestart(
    const Outputs& outputs,
    const OutputOptions& options,
    const core::FrozenConfig& frozen,
    const core::SimulationState& state,
    const parallel::MpiContext& mpi) {
  CHUI_REQUIRE(outputs.report.restart_roundtrip_executed);
  const io::RestartReadResult restart = io::readRestartCheckpointHdf5(outputs.report.restart_path);
  CHUI_REQUIRE(restart.payload_integrity_verified);
  CHUI_REQUIRE(restart.diagnostics.restart_schema_version ==
               (options.radiation ? 28U : options.magnetized ? 26U : 25U));
  CHUI_REQUIRE(restart.restart_set.has_value() == (g_size > 1));
  if (restart.restart_set) {
    CHUI_REQUIRE(restart.restart_set->member_count == static_cast<std::uint32_t>(g_size));
    CHUI_REQUIRE(restart.restart_set->member_index == static_cast<std::uint32_t>(g_rank));
  }
  CHUI_REQUIRE(restart.state.cells.size() == state.cells.size());
  CHUI_REQUIRE(std::equal(state.cells.mass_code.begin(), state.cells.mass_code.end(),
                          restart.state.cells.mass_code.begin(), restart.state.cells.mass_code.end()));
  if (options.magnetized) {
    requireSameFaces(restart.state.magnetic_faces, state.magnetic_faces);
    CHUI_REQUIRE(restart.state.magnetic_faces.coefficient_table_sha256 ==
                 state.magnetic_faces.coefficient_table_sha256);
  } else {
    CHUI_REQUIRE(restart.state.magnetic_faces.empty());
  }
  if (options.radiation) {
    CHUI_REQUIRE(restart.state.radiation.energy_density_comoving == state.radiation.energy_density_comoving);
    CHUI_REQUIRE(restart.state.radiation.flux_x_comoving == state.radiation.flux_x_comoving);
    CHUI_REQUIRE(restart.state.radiation.species_remainder_mass_code == state.radiation.species_remainder_mass_code);
  }
#if COSMOSIM_ENABLE_HDF5
  if (options.radiation && !options.remainder && g_size == 1) requireVersionOneLoads(outputs.report.restart_path);
#endif
  workflows::internal::validateRestartResumeTopologyOrThrow(restart, frozen.config, frozen, mpi);
}

// One output case in its own directory, governor baseline = state capacity.
void runCase(
    const std::string& name,
    const OutputOptions& options,
    const std::filesystem::path& root,
    const std::filesystem::path& table,
    const std::string& table_sha,
    const parallel::MpiContext& mpi) {
  const core::FrozenConfig frozen = makeConfig(options, table);
  CHUI_REQUIRE((frozen.config.output.snapshot_verification == core::SnapshotVerificationPolicy::kStructural) ==
               options.structural);
  const std::string provider_sha = options.radiation ? std::string() : table_sha;
  core::SimulationState state = makeState(frozen, options.magnetized, provider_sha);
  if (options.radiation) addRadiation(state, options.remainder);
  const auto owned_governor = makeGovernor(state);
  core::MemoryGovernor& governor = *owned_governor;
  const Outputs outputs = writeOutputs(frozen, state, mpi, governor, root / name, true, true);
  const bool collective = options.layout == "single" && g_size > 1;
  requireSnapshot(outputs, options, state, provider_sha, collective);
  requireRestart(outputs, options, frozen, state, mpi);
  CHUI_REQUIRE(idle(governor));
  barrier();
  if (g_rank == 0) std::cerr << "[case] " << name << " ok\n";
}

struct Attempt {
  bool threw = false;
  std::uint64_t rejections = 0U;
  Outputs outputs;
};

// Node admission: every rank's staging draws from one node pool. A pool too
// small for the 8 MiB face staging of every rank still publishes exact data
// with shrunken pieces; an exhausted pool refuses on every rank and publishes
// nothing.
void testNodePressure(
    const std::filesystem::path& root,
    const std::filesystem::path& table,
    const std::string& table_sha,
    const parallel::MpiContext& mpi) {
  // The collective face writer is the large adaptive consumer; it exists only
  // where ranks share one file.
#if COSMOSIM_HDF5_PARALLEL
  const bool collective = g_size > 1;
#else
  const bool collective = false;
#endif
  const OutputOptions options{.layout = collective ? "single" : "sharded"};
  const core::FrozenConfig frozen = makeConfig(options, table);
  const core::SimulationState state = makeState(frozen, true, table_sha);
  const std::uint64_t baseline =
      core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
  const auto attempt = [&](const std::string& name, std::uint64_t free_bytes) {
    // Capacity = every rank's live state plus `free_bytes` shared by the node.
    std::uint64_t node_baseline = baseline;
    unsigned long long local = baseline;
    unsigned long long sum = 0ULL;
    MPI_Allreduce(&local, &sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    node_baseline = sum;
    parallel::NodeSharedMemoryPool pool(mpi, node_baseline + free_bytes);
    CHUI_REQUIRE(pool.established());
    const auto owned_governor = makeGovernor(state);
    core::MemoryGovernor& governor = *owned_governor;
    governor.attachNodePool(&pool.pool());
    bool threw = false;
    Outputs outputs;
    try {
      outputs = writeOutputs(frozen, state, mpi, governor, root / name, true, false);
    } catch (const std::exception&) {
      threw = true;
    }
    CHUI_REQUIRE(idle(governor));
    const std::uint64_t rejections = governor.snapshot().rejection_count;
    governor.detachNodePool();
    barrier();
    return Attempt{.threw = threw, .rejections = rejections, .outputs = std::move(outputs)};
  };

  const auto ample = attempt("pressure_ample", 512U * k_mib);
  CHUI_REQUIRE(!ample.threw && ample.rejections == 0U);
  requireSnapshot(ample.outputs, options, state, table_sha, collective);

  if (collective) {
    // One MiB per rank for the partition readback plus one MiB of slack:
    // far below the 8 MiB per rank the face writer asks for first.
    const auto tight = attempt("pressure_tight", (static_cast<std::uint64_t>(g_size) + 1U) * k_mib);
    CHUI_REQUIRE(!tight.threw);
    requireSnapshot(tight.outputs, options, state, table_sha, collective);
    std::uint64_t any_rejections = tight.rejections;
    unsigned long long local = tight.rejections;
    unsigned long long sum = 0ULL;
    MPI_Allreduce(&local, &sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    any_rejections = sum;
    CHUI_REQUIRE(any_rejections > 0U);  // staging had to shrink to fit
  }

  const auto exhausted = attempt("pressure_exhausted", 64U);
  CHUI_REQUIRE(exhausted.threw);
  CHUI_REQUIRE(!std::filesystem::exists(root / "pressure_exhausted" / "run" / "snapshots" / "snapshot_007.complete"));
  if (g_rank == 0) std::cerr << "[case] node pressure ok\n";
}

// MP08: chunk staging never exceeds 8 MiB, whatever chunk row count is asked.
void testStagingCap(const std::filesystem::path& root) {
  if (g_rank != 0) return;
  constexpr std::size_t k_particles = 60000U;
  core::SimulationState state;
  state.resizeParticles(k_particles);
  for (std::size_t i = 0; i < k_particles; ++i) {
    state.particle_sidecar.particle_id[i] = i + 1U;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kDarkMatter);
    state.particles.position_x_comoving[i] = 1.0e-5 * static_cast<double>(i);
    state.particles.mass_code[i] = 1.0;
  }
  state.rebuildSpeciesIndex();
  core::SimulationConfig config = core::makeUnvalidatedSimulationConfigForTests();
  io::SnapshotWritePayload payload;
  payload.state = &state;
  payload.config = &config;
  payload.normalized_config_text = "schema_version=1\n";
  payload.provenance = core::makeProvenanceRecord("cap_config", "cap_sha", 0, payload.normalized_config_text);
  core::MemoryGovernor governor{core::MemoryGovernorPolicy{}};
  payload.memory_governor = &governor;
  io::SnapshotIoPolicy policy;
  policy.chunk_particle_count = 1U << 20U;
  std::filesystem::create_directories(root / "cap");
  const auto path = root / "cap" / "cap.hdf5";
  io::writeScienceSnapshotHdf5(path, payload, policy);
  const File file(path);
  const std::uint64_t peak = u64Attribute(file.id, "/Header", "CHUIPeakStagingBytes");
  CHUI_REQUIRE(peak <= 8U * k_mib);
  CHUI_REQUIRE(peak > 7U * k_mib);  // the cap, not the population, limited it
  CHUI_REQUIRE(idle(governor));
  std::cerr << "[case] staging cap ok peak=" << peak << "\n";
}

// --- restart set faults ---------------------------------------------------
std::string readText(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

bool allRanks(bool local) {
  int value = local ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&value, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return global == 1;
}

// Every path of one rank's restart attempt in a case directory.
struct SetPaths {
  std::filesystem::path member;
  std::filesystem::path staged;
  std::filesystem::path marker;
};

SetPaths setPaths(const std::filesystem::path& case_directory, std::uint64_t step, int rank) {
  char index[8];
  std::snprintf(index, sizeof(index), "%03llu", static_cast<unsigned long long>(step));
  char suffix[16];
  std::snprintf(suffix, sizeof(suffix), "_rank%03d", rank);
  SetPaths paths;
  paths.member = g_size > 1
      ? case_directory / (std::string("run") + suffix) / ("restart_" + std::string(index) + suffix + ".hdf5")
      : case_directory / "run" / ("restart_" + std::string(index) + ".hdf5");
  paths.staged = paths.member.string() + ".staged";
  paths.marker = case_directory / "run" / ("restart_" + std::string(index) + ".complete");
  return paths;
}

// Error text of a failing call; empty when it succeeds.
template <typename F>
std::string errorOf(F&& fn) {
  try {
    fn();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

bool contains(const std::string& text, const std::string& code) { return text.find(code) != std::string::npos; }

// Records whether a name ever appeared in a directory, however briefly: a
// reader that looked at that moment would have seen it.
class AppearanceWatch {
 public:
  AppearanceWatch(const std::filesystem::path& directory, std::string name) : m_name(std::move(name)) {
#if defined(__linux__)
    m_fd = ::inotify_init1(IN_NONBLOCK);
    CHUI_REQUIRE(m_fd >= 0);
    CHUI_REQUIRE(::inotify_add_watch(m_fd, directory.c_str(), IN_CREATE | IN_MOVED_TO) >= 0);
#else
    static_cast<void>(directory);
#endif
  }
  AppearanceWatch(const AppearanceWatch&) = delete;
  AppearanceWatch& operator=(const AppearanceWatch&) = delete;
  ~AppearanceWatch() {
#if defined(__linux__)
    ::close(m_fd);
#endif
  }
  bool appeared() {
#if defined(__linux__)
    alignas(inotify_event) char buffer[4096];
    for (ssize_t size = ::read(m_fd, buffer, sizeof(buffer)); size > 0; size = ::read(m_fd, buffer, sizeof(buffer))) {
      for (ssize_t at = 0; at < size;) {
        const auto* event = reinterpret_cast<const inotify_event*>(buffer + at);
        if (event->len != 0U && m_name == event->name) m_seen = true;
        at += static_cast<ssize_t>(sizeof(inotify_event) + event->len);
      }
    }
#endif
    return m_seen;
  }

 private:
  std::string m_name;
  int m_fd = -1;
  bool m_seen = false;
};

// MHD-C20-01: a failure before and after every file sync, rename and directory
// sync of a checkpoint. Before the commit rename (the marker's, or the file's
// own in a serial run) nothing of the attempt may remain; from it on, the new
// checkpoint is complete, readable and kept.
void testPublicationFaults(
    const std::filesystem::path& directory,
    const std::function<std::string(std::uint64_t)>& checkpoint,
    const std::function<void()>& requirePriorIntact,
    const std::vector<int>& fault_ranks) {
  namespace txn = io::internal;
  // Steps after those of the cases below.
  std::uint64_t step = k_step + 10U;
  // This rank's publication points of one clean checkpoint, in order.
  struct Point {
    txn::PublicationPoint point;
    bool marker;
  };
  std::vector<Point> points;
  txn::setPublicationTestHook([&](txn::PublicationPoint point, const std::filesystem::path& path) {
    if (path.filename().string().rfind("restart_", 0) == 0) {
      points.push_back({point, path.extension() == ".complete"});
    }
  });
  const std::string clean = checkpoint(step);
  txn::setPublicationTestHook({});
  CHUI_REQUIRE(clean.empty());

  for (const int fault_rank : fault_ranks) {
    int count = static_cast<int>(points.size());
    MPI_Bcast(&count, 1, MPI_INT, fault_rank, MPI_COMM_WORLD);
    // Rank 0 alone publishes the marker (.part -> staged -> final), so it has
    // more points than the other ranks; only a serial run has no marker.
    CHUI_REQUIRE(count >= (g_size == 1 ? 8 : fault_rank == 0 ? 16 : 8));
    for (int target = 0; target < count; ++target) {
      ++step;
      const SetPaths paths = setPaths(directory, step, g_rank);
      AppearanceWatch marker_watch(paths.marker.parent_path(), paths.marker.filename().string());
      int reached = 0;
      int committed_here = 0;
      txn::setPublicationTestHook([&](txn::PublicationPoint point, const std::filesystem::path& path) {
        if (g_rank != fault_rank || path.filename().string().rfind("restart_", 0) != 0) return;
        if (reached++ != target) return;
        const bool commit = g_size > 1 ? path.extension() == ".complete"
                                       : path.filename() == paths.member.filename();
        committed_here = commit && (point == txn::PublicationPoint::kAfterRename ||
                                    point == txn::PublicationPoint::kAfterDirectorySync);
        throw std::runtime_error("injected publication fault");
      });
      barrier();
      const std::string message = checkpoint(step);
      txn::setPublicationTestHook({});
      CHUI_REQUIRE(allRanks(!message.empty()));
      int committed = 0;
      MPI_Allreduce(&committed_here, &committed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      CHUI_REQUIRE(allRanks(!std::filesystem::exists(paths.staged)));
      CHUI_REQUIRE(allRanks(!std::filesystem::exists(paths.marker.string() + ".staged")));
      CHUI_REQUIRE(allRanks(std::filesystem::exists(paths.member) == (committed != 0)));
      CHUI_REQUIRE(allRanks(std::filesystem::exists(paths.marker) == (committed != 0 && g_size > 1)));
      CHUI_REQUIRE(allRanks(marker_watch.appeared() == (committed != 0 && g_size > 1)));
      requirePriorIntact();
      barrier();
      if (committed != 0) {
        // Kept and accepted, never overwritten; a later step works.
        const io::RestartReadResult kept = io::readRestartCheckpointHdf5(paths.member);
        CHUI_REQUIRE(kept.restart_set.has_value() == (g_size > 1));
        barrier();
        if (g_size > 1) CHUI_REQUIRE(allRanks(!checkpoint(step).empty()));
        ++step;
      }
      CHUI_REQUIRE(checkpoint(step).empty());  // same-runtime retry
      (void)io::readRestartCheckpointHdf5(setPaths(directory, step, g_rank).member);
      barrier();
    }
    if (g_rank == 0) std::cerr << "[publication faults] rank " << fault_rank << " points " << count << " ok\n";
  }
}

// A14: refuses one acquisition size, so that only the manifest metadata
// reservation of one rank can fail.
class RefusingSizePool final : public core::NodeMemoryPool {
 public:
  // `allow` matching requests pass first: attaching acquires the baseline,
  // which can have the same size as the reservation to refuse.
  explicit RefusingSizePool(std::uint64_t refused, int allow = 0)
      : m_inner(std::uint64_t{1} << 62U), m_refused(refused), m_allow(allow) {}
  [[nodiscard]] bool tryAcquire(std::uint64_t bytes) noexcept override {
    return !refuses(bytes) && m_inner.tryAcquire(bytes);
  }
  [[nodiscard]] bool tryAcquireBelow(std::uint64_t bytes, std::uint64_t limit) noexcept override {
    return !refuses(bytes) && m_inner.tryAcquireBelow(bytes, limit);
  }
  void forceAcquire(std::uint64_t bytes) noexcept override { m_inner.forceAcquire(bytes); }
  void release(std::uint64_t bytes) noexcept override { m_inner.release(bytes); }
  [[nodiscard]] std::uint64_t capacityBytes() const noexcept override { return m_inner.capacityBytes(); }
  [[nodiscard]] std::uint64_t usedBytes() const noexcept override { return m_inner.usedBytes(); }

 private:
  [[nodiscard]] bool refuses(std::uint64_t bytes) noexcept { return bytes == m_refused && m_allow-- <= 0; }

  core::ProcessLocalNodeMemoryPool m_inner;
  std::uint64_t m_refused = 0U;
  int m_allow = 0;
};

// MHD-C20-04: the completion marker and the independent set validation that
// follow the readback reserve their member metadata and the global ID proof on
// the root; a refusal there fails every rank and leaves no accepted set.
void testSnapshotValidationAdmission(
    const std::filesystem::path& root,
    const std::filesystem::path& table,
    const std::string& table_sha,
    const parallel::MpiContext& mpi) {
  const core::FrozenConfig frozen = makeConfig(OutputOptions{}, table);
  const core::SimulationState state = makeState(frozen, true, table_sha);
  const std::uint64_t id_bytes = mpi.allreduceSumUint64(state.cells.size()) * sizeof(std::uint64_t);
  const auto owned_governor = makeGovernor(state);
  core::MemoryGovernor& governor = *owned_governor;
  const Outputs written = writeOutputs(frozen, state, mpi, governor, root / "validation", true, false);
  CHUI_REQUIRE(idle(governor));
  std::uint64_t ids_peak = 0U;
  std::uint64_t metadata_peak = 0U;
  std::uint64_t stream_peak = 0U;
  for (const core::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
    if (owner.label == "io.snapshot.validation_ids") ids_peak = owner.peak_live_bytes;
    if (owner.label == "io.snapshot.set_metadata") metadata_peak = owner.peak_live_bytes;
    if (owner.label == "io.snapshot.validation_stream") stream_peak = owner.peak_live_bytes;
  }
  CHUI_REQUIRE(allRanks(g_rank != 0 || (ids_peak == id_bytes && metadata_peak > 0U)));
  // The chunk buffer: three doubles a row, for every row below the chunk size.
  CHUI_REQUIRE(allRanks(g_rank != 0 || stream_peak == 3U * id_bytes));
  barrier();
  // Refusing size 0 would also refuse empty leases on the other ranks.
  RefusingSizePool pool(g_rank == 0 ? id_bytes : ~std::uint64_t{0});
  governor.attachNodePool(&pool);
  const std::string message = errorOf([&]() {
    (void)writeOutputs(frozen, state, mpi, governor, root / "validation_refused", true, false);
  });
  governor.detachNodePool();
  CHUI_REQUIRE(allRanks(!message.empty()));
  if (g_rank == 0) {
    std::cerr << "[validation] " << message << '\n';
    CHUI_REQUIRE(message.find("snapshot validation failed") != std::string::npos);
  }
  CHUI_REQUIRE(idle(governor));
  barrier();
  CHUI_REQUIRE(!std::filesystem::exists(
      root / "validation_refused" / "run" / "snapshots" / written.report.snapshot_set_path.filename()));
  barrier();
  // A rejected snapshot leaves nothing that blocks a retry in the same folder.
  (void)writeOutputs(frozen, state, mpi, governor, root / "validation_refused", true, false);
  CHUI_REQUIRE(idle(governor));
  barrier();
  // One rank: a refused readback reservation comes after the file is written.
  if (mpi.worldSize() == 1) {
    std::uint64_t readback_bytes = 0U;
    for (const core::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
      if (owner.label == "io.snapshot.readback") readback_bytes = owner.peak_live_bytes;
    }
    CHUI_REQUIRE(readback_bytes > 0U);
    // Attaching acquires the baseline; let that pass if the sizes happen to match.
    RefusingSizePool readback_pool(
        readback_bytes, readback_bytes == governor.snapshot().baseline_owned_bytes ? 1 : 0);
    governor.attachNodePool(&readback_pool);
    const std::string refused = errorOf([&]() {
      (void)writeOutputs(frozen, state, mpi, governor, root / "readback_refused", true, false);
    });
    governor.detachNodePool();
    CHUI_REQUIRE(!refused.empty());
    (void)writeOutputs(frozen, state, mpi, governor, root / "readback_refused", true, false);
    CHUI_REQUIRE(idle(governor));
  }
}

void testRestartSetFaults(
    const std::filesystem::path& root,
    const std::filesystem::path& table,
    const std::string& table_sha,
    const parallel::MpiContext& mpi) {
  const OutputOptions options{};
  const core::FrozenConfig frozen = makeConfig(options, table);
  const core::SimulationState state = makeState(frozen, true, table_sha);
  const auto owned_governor = makeGovernor(state);
  core::MemoryGovernor& governor = *owned_governor;
  const std::filesystem::path directory = root / "faults";
  const auto checkpoint = [&](std::uint64_t step) {
    const std::string message =
        errorOf([&]() { (void)writeOutputs(frozen, state, mpi, governor, directory, false, true, step); });
    CHUI_REQUIRE(idle(governor));
    barrier();
    return message;
  };
  const bool distributed = g_size > 1;
  const SetPaths prior = setPaths(directory, k_step, g_rank);
  CHUI_REQUIRE(checkpoint(k_step).empty());
  CHUI_REQUIRE(std::filesystem::exists(prior.marker) == distributed);
  const std::string prior_marker = readText(prior.marker);
  const std::string prior_member = io::internal::sha256FileHex(prior.member);
  const auto requirePriorIntact = [&]() {
    CHUI_REQUIRE(readText(prior.marker) == prior_marker);
    CHUI_REQUIRE(io::internal::sha256FileHex(prior.member) == prior_member);
    const io::RestartReadResult restart = io::readRestartCheckpointHdf5(prior.member);
    CHUI_REQUIRE(restart.restart_set.has_value() == distributed);
  };

  // 0. A14: the manifest metadata is reserved before the offers are gathered;
  // a refusal on one rank fails every rank and publishes nothing.
  if (distributed) {
    std::uint64_t metadata_bytes = 0U;
    for (const core::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
      if (owner.label == "restart.set_manifest_metadata") metadata_bytes = owner.peak_live_bytes;
    }
    CHUI_REQUIRE(metadata_bytes > prior_marker.size());
    const SetPaths refused_paths = setPaths(directory, k_step + 1U, g_rank);
    RefusingSizePool pool(g_rank == g_size - 1 ? metadata_bytes : 0U);
    governor.attachNodePool(&pool);
    const std::string message = checkpoint(k_step + 1U);
    governor.detachNodePool();
    CHUI_REQUIRE(allRanks(!message.empty()));
    CHUI_REQUIRE(allRanks(!std::filesystem::exists(refused_paths.member)));
    CHUI_REQUIRE(allRanks(!std::filesystem::exists(refused_paths.staged)));
    CHUI_REQUIRE(allRanks(!std::filesystem::exists(refused_paths.marker)));
    requirePriorIntact();
    barrier();
  }

  // 0b. MHD-C20-01: the acceptance check reserves the completion marker before
  // reading it; a refusal on one rank refuses that rank and keeps no lease.
  if (distributed) {
    const io::RestartReadResult read = io::readRestartCheckpointHdf5(prior.member);
    const std::optional<io::RestartSetDeclaration> declaration = io::inspectRestartSetDeclaration(prior.member);
    CHUI_REQUIRE(declaration.has_value());
    const auto accept = [&]() {
      (void)io::verifyRestartSetMember(
          prior.member, *declaration, read.payload_integrity_sha256_hex, read.diagnostics.restart_schema_name,
          read.diagnostics.restart_schema_version, read.normalized_config_hash_hex,
          read.integrator_state.step_index, &governor);
    };
    // The restart reader (what resume calls) passes its governor to the check.
    core::MemoryGovernor reader_governor{core::MemoryGovernorPolicy{}};
    (void)io::readRestartCheckpointHdf5(prior.member, io::RestartReadPolicy{.memory_governor = &reader_governor});
    std::uint64_t reader_bytes = 0U;
    for (const core::MemoryOwnerTelemetry& owner : reader_governor.ownerTelemetry()) {
      if (owner.label == "restart.set_marker_read") reader_bytes = owner.peak_live_bytes;
    }
    CHUI_REQUIRE(reader_bytes > prior_marker.size());
    CHUI_REQUIRE(idle(reader_governor));
    accept();
    std::uint64_t read_bytes = 0U;
    for (const core::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
      if (owner.label == "restart.set_marker_read") read_bytes = owner.peak_live_bytes;
    }
    CHUI_REQUIRE(read_bytes > prior_marker.size());
    CHUI_REQUIRE(idle(governor));
    RefusingSizePool pool(g_rank == g_size - 1 ? prior_marker.size() + 4096U : 0U);
    governor.attachNodePool(&pool);
    const std::string message = errorOf(accept);
    governor.detachNodePool();
    CHUI_REQUIRE(message.empty() == (g_rank != g_size - 1));
    CHUI_REQUIRE(idle(governor));
    requirePriorIntact();
    barrier();
  }

  // 1. One-rank failure at every commit phase: every rank throws, nothing of
  // the attempt remains, the earlier checkpoint is untouched, retry succeeds.
  std::vector<std::string> phases{"restart_set_preflight", "restart_member_write", "restart_member_verify",
                                  "restart_member_publish"};
  if (distributed) {
    phases.insert(phases.end(), {"restart_set_offer", "restart_set_agreement", "restart_set_marker",
                                 "restart_set_acceptance", "restart_set_commit"});
  }
  std::vector<int> fault_ranks{0};
  if (distributed) fault_ranks.push_back(g_size - 1);  // the rank without gas
  const std::uint64_t attempt_step = k_step + 1U;
  const SetPaths attempted = setPaths(directory, attempt_step, g_rank);
  for (const std::string& phase : phases) {
    for (const int fault_rank : fault_ranks) {
      const std::string specification = phase + ":" + std::to_string(fault_rank);
      AppearanceWatch marker_watch(attempted.marker.parent_path(), attempted.marker.filename().string());
      barrier();
      CHUI_REQUIRE(::setenv("COSMOSIM_MPI_TEST_FAULT", specification.c_str(), 1) == 0);
      const std::string message = checkpoint(attempt_step);
      CHUI_REQUIRE(::unsetenv("COSMOSIM_MPI_TEST_FAULT") == 0);
      CHUI_REQUIRE(allRanks(!message.empty()));
      // MHD-C20-01: a failed attempt never showed readers a completion marker.
      CHUI_REQUIRE(allRanks(!marker_watch.appeared()));
      CHUI_REQUIRE(allRanks(!std::filesystem::exists(attempted.member)));
      CHUI_REQUIRE(allRanks(!std::filesystem::exists(attempted.staged)));
      CHUI_REQUIRE(allRanks(!std::filesystem::exists(attempted.marker)));
      requirePriorIntact();
      barrier();
      CHUI_REQUIRE(checkpoint(attempt_step).empty());  // same-runtime retry
      CHUI_REQUIRE(std::filesystem::exists(attempted.member));
      (void)io::readRestartCheckpointHdf5(attempted.member);
      barrier();
      std::filesystem::remove(attempted.member);
      if (g_rank == 0) std::filesystem::remove(attempted.marker);
      barrier();
      if (g_rank == 0) std::cerr << "[fault] " << specification << " ok\n";
    }
  }

  testPublicationFaults(directory, checkpoint, requirePriorIntact, fault_ranks);

  // 2. A serial run replaces its own checkpoint as before (transactionally);
  // an accepted set is never overwritten.
  if (!distributed) {
    // A failed replacement leaves the earlier file byte-identical.
    CHUI_REQUIRE(::setenv("COSMOSIM_MPI_TEST_FAULT", "restart_member_verify:0", 1) == 0);
    CHUI_REQUIRE(!checkpoint(k_step).empty());
    CHUI_REQUIRE(::unsetenv("COSMOSIM_MPI_TEST_FAULT") == 0);
    requirePriorIntact();
    CHUI_REQUIRE(!std::filesystem::exists(prior.staged));
    CHUI_REQUIRE(checkpoint(k_step).empty());
    return;
  }
  const std::string refused = checkpoint(k_step);
  CHUI_REQUIRE(allRanks(!refused.empty()));
  CHUI_REQUIRE(g_rank != 0 || contains(refused, "refusing to overwrite an accepted restart set"));
  requirePriorIntact();
  barrier();

  // 3. Stale partial files of a dead attempt do not block or leak.
  const std::uint64_t stale_step = k_step + 2U;
  const SetPaths stale = setPaths(directory, stale_step, g_rank);
  std::ofstream(stale.staged) << "partial";
  CHUI_REQUIRE(checkpoint(stale_step).empty());
  CHUI_REQUIRE(!std::filesystem::exists(stale.staged));
  (void)io::readRestartCheckpointHdf5(stale.member);
  barrier();

  // 4. A complete pre-contract checkpoint (no declaration) at a member's final
  // name is an accepted checkpoint and is not replaced.
  const std::uint64_t legacy_step = k_step + 3U;
  const SetPaths legacy = setPaths(directory, legacy_step, g_rank);
  std::string legacy_digest;
  if (g_rank == g_size - 1) {
    const parallel::MpiContext serial(false, 1, 0);
    OutputOptions serial_options{};
    serial_options.ranks = 1;
    const core::FrozenConfig serial_frozen = makeConfig(serial_options, table);
    const Outputs written = writeOutputs(
        serial_frozen, state, serial, governor, root / "legacy_source", false, true, legacy_step);
    CHUI_REQUIRE(!io::inspectRestartSetDeclaration(written.report.restart_path).has_value());
    std::filesystem::create_directories(legacy.member.parent_path());
    std::filesystem::copy_file(written.report.restart_path, legacy.member);
    legacy_digest = io::internal::sha256FileHex(legacy.member);
  }
  barrier();
  const std::string kept = checkpoint(legacy_step);
  CHUI_REQUIRE(allRanks(!kept.empty()));
  CHUI_REQUIRE(g_rank != g_size - 1 || contains(kept, "without a set declaration"));
  CHUI_REQUIRE(allRanks(!std::filesystem::exists(legacy.marker)));
  CHUI_REQUIRE(g_rank != g_size - 1 || io::internal::sha256FileHex(legacy.member) == legacy_digest);
  barrier();

  // 5. Resume admission across ranks: each rank read its own accepted member;
  // any mixture is refused on every rank.
  const io::RestartReadResult own = io::readRestartCheckpointHdf5(prior.member);
  const auto resume = [&](const std::function<void(io::RestartReadResult&)>& alter) {
    io::RestartReadResult restart = io::readRestartCheckpointHdf5(prior.member);
    alter(restart);
    return errorOf([&]() {
      workflows::internal::validateRestartResumeTopologyOrThrow(restart, frozen.config, frozen, mpi);
    });
  };
  CHUI_REQUIRE(allRanks(resume([](io::RestartReadResult&) {}).empty()));
  const int odd = g_size - 1;
  CHUI_REQUIRE(allRanks(contains(resume([&](io::RestartReadResult& r) {
    if (g_rank == odd) r.restart_set.reset();
  }), "RESTART_SET_MISMATCH")));
  CHUI_REQUIRE(allRanks(contains(resume([&](io::RestartReadResult& r) {
    if (g_rank == odd) r.restart_set->member_index = 0U;  // duplicated member
  }), "RESTART_SET_MISMATCH")));
  CHUI_REQUIRE(allRanks(contains(resume([&](io::RestartReadResult& r) {
    r.restart_set->member_count += 1U;  // set of another world size
  }), "RESTART_SET_MISMATCH")));
  CHUI_REQUIRE(allRanks(contains(resume([&](io::RestartReadResult& r) {
    if (g_rank == odd) r.restart_set->set_digest_hex.assign(64U, '0');  // another set
  }), "RESTART_SET_MISMATCH")));
  barrier();
  // A different configuration cannot resume this set.
  OutputOptions other_options{};
  other_options.face_flux = false;
  const core::FrozenConfig other = makeConfig(other_options, table);
  CHUI_REQUIRE(allRanks(!errorOf([&]() {
    workflows::internal::validateRestartResumeTopologyOrThrow(own, other.config, other, mpi);
  }).empty()));
  barrier();

  if (g_rank != 0) {
    barrier();
    return;
  }
  // 6. Reader refusals on altered copies of the whole run tree (the marker and
  // members name each other relatively, so a moved tree stays valid).
  const auto altered = [&](const std::string& name) {
    const std::filesystem::path copy = root / ("faults_" + name);
    std::filesystem::copy(directory, copy, std::filesystem::copy_options::recursive);
    return copy;
  };
  const auto member = [](const std::filesystem::path& copy, int rank) {
    return setPaths(copy, k_step, rank).member;
  };
  const auto read_error = [](const std::filesystem::path& path) {
    return errorOf([&]() { (void)io::readRestartCheckpointHdf5(path); });
  };
  CHUI_REQUIRE(read_error(member(altered("intact"), 0)).empty());

  std::filesystem::path copy = altered("missing_member");
  std::filesystem::remove(member(copy, odd));
  CHUI_REQUIRE(contains(read_error(member(copy, 0)), "RESTART_SET_INCOMPLETE"));

  copy = altered("no_marker");  // e.g. a crash between publication and marker
  std::filesystem::remove(setPaths(copy, k_step, 0).marker);
  CHUI_REQUIRE(contains(read_error(member(copy, 0)), "RESTART_SET_NOT_ACCEPTED"));
  const io::RestartReadResult inspected = io::readRestartCheckpointHdf5(
      member(copy, 0), io::RestartReadPolicy{.require_accepted_set = false});
  CHUI_REQUIRE(inspected.payload_integrity_verified && !inspected.restart_set.has_value());

  copy = altered("edited_marker");
  {
    const std::filesystem::path marker = setPaths(copy, k_step, 0).marker;
    std::string text = readText(marker);
    text[text.find("generation_id=") + 14U] ^= 1;
    std::ofstream(marker, std::ios::binary | std::ios::trunc) << text;
    CHUI_REQUIRE(contains(read_error(member(copy, 0)), "RESTART_SET_MALFORMED"));
    std::ofstream(marker, std::ios::binary | std::ios::trunc) << text.substr(0U, text.size() / 2U);
    CHUI_REQUIRE(contains(read_error(member(copy, 0)), "RESTART_SET_MALFORMED"));
  }

  copy = altered("duplicated_member");
  std::filesystem::copy_file(member(copy, 0), member(copy, odd), std::filesystem::copy_options::overwrite_existing);
  CHUI_REQUIRE(contains(read_error(member(copy, odd)), "RESTART_SET_MISMATCH"));

  copy = altered("foreign_member");  // a member of another step's set
  std::filesystem::copy_file(setPaths(copy, stale_step, odd).member, member(copy, odd),
                             std::filesystem::copy_options::overwrite_existing);
  CHUI_REQUIRE(contains(read_error(member(copy, odd)), "RESTART_SET_MISMATCH"));

  // 7. /state/mhd corruption is caught by the member's integrity digest, with
  // or without set admission.
  const auto corrupted = [&](const std::string& name, const std::function<void(hid_t)>& damage) {
    const std::filesystem::path path = member(altered(name), 0);
    const hid_t file = H5Fopen(path.string().c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    CHUI_REQUIRE(file >= 0);
    damage(file);
    CHUI_REQUIRE(H5Fclose(file) >= 0);
    CHUI_REQUIRE(!read_error(path).empty());
    CHUI_REQUIRE(!errorOf([&]() {
      (void)io::readRestartCheckpointHdf5(path, io::RestartReadPolicy{.require_accepted_set = false});
    }).empty());
  };
  corrupted("flux_value", [](hid_t file) {
    const hid_t set = H5Dopen2(file, "/state/mhd/face_flux_y_comoving", H5P_DEFAULT);
    const hid_t space = H5Dget_space(set);
    std::vector<double> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
    CHUI_REQUIRE(H5Dread(set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
    values[1] += 1.0e-3;
    CHUI_REQUIRE(H5Dwrite(set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
    H5Sclose(space);
    H5Dclose(set);
  });
  corrupted("face_offset", [](hid_t file) {
    const hid_t set = H5Dopen2(file, "/state/mhd/face_offset_x", H5P_DEFAULT);
    const hid_t space = H5Dget_space(set);
    std::vector<std::uint64_t> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
    CHUI_REQUIRE(H5Dread(set, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
    values.back() -= 1U;
    CHUI_REQUIRE(H5Dwrite(set, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
    H5Sclose(space);
    H5Dclose(set);
  });
  corrupted("flux_shape", [](hid_t file) {
    CHUI_REQUIRE(H5Ldelete(file, "/state/mhd/face_flux_z_comoving", H5P_DEFAULT) >= 0);
    const hsize_t extent = 1U;
    const hid_t space = H5Screate_simple(1, &extent, nullptr);
    const hid_t set = H5Dcreate2(file, "/state/mhd/face_flux_z_comoving", H5T_IEEE_F64LE, space, H5P_DEFAULT,
                                 H5P_DEFAULT, H5P_DEFAULT);
    CHUI_REQUIRE(set >= 0);
    H5Dclose(set);
    H5Sclose(space);
  });
  corrupted("table_identity", [](hid_t file) {
    CHUI_REQUIRE(H5Adelete_by_name(file, "/state/mhd", "coefficient_table_sha256", H5P_DEFAULT) >= 0);
    const hid_t group = H5Gopen2(file, "/state/mhd", H5P_DEFAULT);
    fixture::writeAttribute(group, "coefficient_table_sha256", std::string(64U, '0'));
    H5Gclose(group);
  });
  std::cerr << "[case] restart set faults ok\n";
  barrier();
}

void run() {
  const parallel::MpiContext mpi;
  CHUI_REQUIRE(mpi.worldSize() == g_size);
  const auto workspace = cosmosim::test_support::createMpiSharedWorkspace(
      "cosmosim_mhd_output_set_np" + std::to_string(g_size));
  const std::filesystem::path root = workspace.root();
  std::string table_sha;
  if (g_rank == 0) {
    const fixture::TableSpec table = fixture::writeTable(
        core::UnitSystem{}, 1.0e-2, "chui_pass20c_output_table_np" + std::to_string(g_size));
    std::filesystem::copy_file(table.path, root / "table.hdf5");
    std::filesystem::remove(table.path);
    table_sha = io::internal::sha256FileHex(root / "table.hdf5");
  }
  table_sha = broadcastString(table_sha);
  barrier();
  const std::filesystem::path table = root / "table.hdf5";
  CHUI_REQUIRE(table_sha.size() == 64U);

  runCase("sharded_face_on", {.layout = "sharded", .face_flux = true}, root, table, table_sha, mpi);
  runCase("sharded_face_off", {.layout = "sharded", .face_flux = false}, root, table, table_sha, mpi);
  // The structural policy replaces the full member readback with header checks;
  // the magnetic verification of each member still runs.
  runCase("structural_face_on", {.layout = "sharded", .face_flux = true, .structural = true}, root, table,
          table_sha, mpi);
  runCase("structural_face_off", {.layout = "sharded", .face_flux = false, .structural = true}, root, table,
          table_sha, mpi);
#if COSMOSIM_HDF5_PARALLEL
  runCase("single_face_on", {.layout = "single", .face_flux = true}, root, table, table_sha, mpi);
  runCase("single_face_off", {.layout = "single", .face_flux = false}, root, table, table_sha, mpi);
#endif
  runCase("disabled", {.layout = "sharded", .face_flux = false, .magnetized = false}, root, table, table_sha, mpi);
  runCase("radiation", {.layout = "sharded", .face_flux = true, .radiation = true}, root, table, table_sha, mpi);
  testSnapshotValidationAdmission(root, table, table_sha, mpi);
  runCase("radiation_no_remainder", {.layout = "sharded", .face_flux = true, .radiation = true, .remainder = false},
          root, table, table_sha, mpi);
  testNodePressure(root, table, table_sha, mpi);
  testStagingCap(root);
  testRestartSetFaults(root, table, table_sha, mpi);
  barrier();  // every rank is done with the workspace before it is removed
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &g_size);
  int status = 0;
  try {
    run();
  } catch (const std::exception& error) {
    std::cerr << "[rank " << g_rank << "] FAILED: " << error.what() << "\n";
    status = 1;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return status;
}
