// A24: the roundtrip readback of a snapshot is covered by its reservation,
// measured against the bytes the reader really allocates.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <malloc.h>

#include "../../src/workflows/internal/output_restart_runtime.hpp"
#include "../support/test_require.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/workflows/analysis_runtime.hpp"
#include "cosmosim/workflows/output_restart_runtime.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/io/snapshot_hdf5.hpp"

namespace {

// Live and peak C++ heap bytes, counted by the replaced operator new below.
std::atomic<std::int64_t> g_live{0};
std::atomic<std::int64_t> g_peak{0};

void* counted(std::size_t size, std::size_t alignment) {
  void* pointer = nullptr;
  if (alignment <= alignof(std::max_align_t)) {
    pointer = std::malloc(size == 0U ? 1U : size);
  } else if (posix_memalign(&pointer, alignment, size == 0U ? 1U : size) != 0) {
    pointer = nullptr;
  }
  if (pointer == nullptr) throw std::bad_alloc();
  const std::int64_t live = g_live += static_cast<std::int64_t>(malloc_usable_size(pointer));
  std::int64_t peak = g_peak.load();
  while (live > peak && !g_peak.compare_exchange_weak(peak, live)) {
  }
  return pointer;
}

void release(void* pointer) noexcept {
  if (pointer == nullptr) return;
  g_live -= static_cast<std::int64_t>(malloc_usable_size(pointer));
  std::free(pointer);
}

}  // namespace

void* operator new(std::size_t size) { return counted(size, 0U); }
void* operator new[](std::size_t size) { return counted(size, 0U); }
void* operator new(std::size_t size, std::align_val_t a) { return counted(size, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t size, std::align_val_t a) { return counted(size, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }

namespace {

constexpr std::size_t k_axis = 16U;
// Large enough that the fixed buffer term cannot hide a small factor.
constexpr std::size_t k_large_axis = 64U;

// A gas-only periodic lattice with no patch row, so loading has to build one.
// Gas blocks of `block`^3 cells as level-0 patches tiling the box. With
// block == k_axis this is the single root patch.
cosmosim::core::SimulationState gasBlocks(double box, std::size_t block) {
  const std::size_t n = k_axis * k_axis * k_axis;
  const std::size_t per_axis = k_axis / block;
  const std::size_t patches = per_axis * per_axis * per_axis;
  const std::size_t cells_per_patch = block * block * block;
  cosmosim::core::SimulationState state;
  state.resizeParticles(n);
  state.resizeCells(n);
  state.resizePatches(patches);
  state.species.count_by_species.fill(0U);
  state.species.count_by_species[static_cast<std::size_t>(cosmosim::core::ParticleSpecies::kGas)] = n;
  const double width = box / static_cast<double>(k_axis);
  std::vector<cosmosim::core::GasCellIdentityRecord> records;
  records.reserve(n);
  std::size_t row = 0;
  for (std::size_t patch = 0; patch < patches; ++patch) {
    const std::size_t px = patch % per_axis, py = (patch / per_axis) % per_axis, pz = patch / (per_axis * per_axis);
    state.patches.patch_id[patch] = patch + 1U;
    state.patches.level[patch] = 0;
    state.patches.first_cell[patch] = static_cast<std::uint32_t>(row);
    state.patches.cell_count[patch] = static_cast<std::uint32_t>(cells_per_patch);
    state.patches.owning_rank[patch] = 0U;
    state.patches.origin_x_comoving[patch] = static_cast<double>(px * block) * width;
    state.patches.origin_y_comoving[patch] = static_cast<double>(py * block) * width;
    state.patches.origin_z_comoving[patch] = static_cast<double>(pz * block) * width;
    state.patches.extent_x_comoving[patch] = static_cast<double>(block) * width;
    state.patches.extent_y_comoving[patch] = static_cast<double>(block) * width;
    state.patches.extent_z_comoving[patch] = static_cast<double>(block) * width;
    state.patches.cell_dim_x[patch] = static_cast<std::uint16_t>(block);
    state.patches.cell_dim_y[patch] = static_cast<std::uint16_t>(block);
    state.patches.cell_dim_z[patch] = static_cast<std::uint16_t>(block);
    for (std::size_t local = 0; local < cells_per_patch; ++local, ++row) {
      const double x = (static_cast<double>(px * block + local % block) + 0.5) * width;
      const double y = (static_cast<double>(py * block + (local / block) % block) + 0.5) * width;
      const double z = (static_cast<double>(pz * block + local / (block * block)) + 0.5) * width;
      state.particle_sidecar.particle_id[row] = row + 1U;
      state.particle_sidecar.species_tag[row] = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kGas);
      state.particle_sidecar.owning_rank[row] = 0U;
      state.particles.position_x_comoving[row] = x;
      state.particles.position_y_comoving[row] = y;
      state.particles.position_z_comoving[row] = z;
      state.particles.mass_code[row] = 1.0;
      state.cells.center_x_comoving[row] = x;
      state.cells.center_y_comoving[row] = y;
      state.cells.center_z_comoving[row] = z;
      state.cells.mass_code[row] = 1.0;
      state.cells.patch_index[row] = static_cast<std::uint32_t>(patch);
      state.gas_cells.gas_cell_id[row] = n + row + 1U;
      state.gas_cells.parent_particle_id[row] = row + 1U;
      records.push_back({.gas_cell_id = n + row + 1U, .parent_particle_id = row + 1U,
                         .owning_patch_id = patch + 1U, .local_cell_row = static_cast<std::uint32_t>(row)});
    }
  }
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(records));
  state.gas_cells.density_code.assign(n, 1.0);
  state.gas_cells.pressure_code.assign(n, 1.0);
  state.gas_cells.internal_energy_code.assign(n, 1.0);
  state.gas_cells.temperature_code.assign(n, 1.0e4);
  state.gas_cells.sound_speed_code.assign(n, 1.0);
  return state;
}

// Dark matter only: no gas cells at all.
cosmosim::core::SimulationState darkMatter(double box, std::size_t axis) {
  const std::size_t n = axis * axis * axis;
  cosmosim::core::SimulationState state;
  state.resizeParticles(n);
  state.species.count_by_species.fill(0U);
  state.species.count_by_species[static_cast<std::size_t>(cosmosim::core::ParticleSpecies::kDarkMatter)] = n;
  const double width = box / static_cast<double>(axis);
  for (std::size_t i = 0; i < n; ++i) {
    state.particle_sidecar.particle_id[i] = i + 1U;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[i] = 0U;
    state.particles.position_x_comoving[i] = (static_cast<double>(i % axis) + 0.5) * width;
    state.particles.position_y_comoving[i] = (static_cast<double>((i / axis) % axis) + 0.5) * width;
    state.particles.position_z_comoving[i] = (static_cast<double>(i / (axis * axis)) + 0.5) * width;
    state.particles.mass_code[i] = 1.0;
  }
  state.rebuildSpeciesIndex();
  return state;
}

class NoGravity final : public cosmosim::workflows::GravityRestartStateProvider {
 public:
  [[nodiscard]] std::uint64_t decompositionEpoch() const noexcept override { return 1U; }
  [[nodiscard]] const cosmosim::gravity::PmGridShape& pmGridShape() const noexcept override { return m_shape; }
  [[nodiscard]] const cosmosim::parallel::DistributedExecutionTopology& runtimeTopology() const noexcept override {
    return m_topology;
  }
  [[nodiscard]] cosmosim::io::GravityForceCachePersistentView restartForceCacheView(
      const cosmosim::core::SimulationState&) const override {
    return {};
  }

 private:
  cosmosim::gravity::PmGridShape m_shape{9U, 9U, 9U};
  cosmosim::parallel::DistributedExecutionTopology m_topology;
};

class NoAnalysis final : public cosmosim::workflows::AnalysisRuntime {
 public:
  void audit(cosmosim::workflows::AnalysisStageView&) override {}
  void executeDiagnostics(cosmosim::workflows::AnalysisStageView&) override {}
  [[nodiscard]] std::uint64_t estimateRequiredIncrementalBytes(
      const cosmosim::core::SimulationState&, std::uint64_t) const override {
    return 0U;
  }
  [[nodiscard]] std::string optionalCadenceProvenance() const override { return {}; }
  void finalizePending(std::uint64_t, double, double) override {}
};

}  // namespace

int main() {
  const auto frozen = cosmosim::core::loadFrozenConfigFromString(
      "schema_version = 1\n\n[mode]\nmode = zoom_in\nic_file = generated\nzoom_high_res_region = false\n"
      "\n[numerics]\ntime_begin_code = 0.01\ntime_end_code = 0.0101\nmax_global_steps = 1\n"
      "treepm_pm_grid = 9\ntreepm_asmth_cells = 1.75\ntreepm_rcut_cells = 3.9\n"
      "treepm_allow_diagnostic_naive_dft = true\n\n[output]\nrun_name = snapshot_readback_memory_admission\n"
      "output_directory = integration_outputs\noutput_stem = snapshot\nsnapshot_interval_steps = 1\n",
      "snapshot_readback_memory_admission");
  const std::filesystem::path output = std::filesystem::current_path() / "integration_outputs" /
      "snapshot_readback_memory_admission";
  const double box = frozen.config.cosmology.box_size_x_mpc_comoving;
  // A run keeps homogeneous dark matter's identity lanes compact, so the live
  // state is far smaller than what the reader rebuilds.
  cosmosim::core::SimulationState compact = darkMatter(box, k_large_axis);
  CHUI_REQUIRE(compact.compactHomogeneousDmoMetadata(0U));
  const std::pair<const char*, cosmosim::core::SimulationState> cases[] = {
      {"gas", gasBlocks(box, k_axis)}, {"dark_matter", std::move(compact)}};
  cosmosim::parallel::MpiContext mpi;
  bool covered = true;
  for (const auto& [name, state] : cases) {
    std::filesystem::remove_all(output);
    std::filesystem::create_directories(output);
    cosmosim::core::MemoryGovernor governor(cosmosim::core::MemoryGovernorPolicy{});
    governor.setBaselineOwnedBytes(cosmosim::core::memoryReportBaselineOwnedBytes(
        cosmosim::core::collectSimulationMemoryReport(state)));
    cosmosim::core::ProfilerSession profiler(false);
    const cosmosim::workflows::RuntimeServices services{
        .mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
    const NoGravity gravity;
    const NoAnalysis analysis;
    cosmosim::core::HierarchicalTimeBinScheduler scheduler(0U);
    scheduler.reset(0U, 0U, 8U);
    cosmosim::core::HierarchicalTimeBinScheduler gas_scheduler(0U);
    gas_scheduler.reset(static_cast<std::uint32_t>(state.cells.size()), 0U, 8U);
    cosmosim::core::IntegratorState integrator;
    integrator.current_time_code = 0.01;
    integrator.current_scale_factor = 0.01;
    integrator.current_redshift = 99.0;
    integrator.time_si_per_code = 3.0856775814913673e16;
    integrator.dt_time_code = 0.0001;
    integrator.step_index = 1U;
    cosmosim::workflows::ReferenceWorkflowReport report;
    report.run_directory = output;
    report.shared_run_directory = output;
    static_cast<void>(cosmosim::workflows::internal::writeRuntimeOutputs(
        frozen, state, integrator, scheduler, gas_scheduler, gravity, analysis, services, report,
        profiler, true, false, 1U));

    std::uint64_t reserved = 0U;
    for (const auto& owner : governor.ownerTelemetry()) {
      if (owner.label == "io.snapshot.readback") reserved = owner.peak_live_bytes;
    }
    cosmosim::io::SnapshotReadOptions read_options;
    read_options.require_complete_chui_set = false;
    const std::int64_t before = g_live.load();
    g_peak = before;
    {
      const auto read = cosmosim::io::readGadgetArepoSnapshotHdf5(report.snapshot_path, frozen.config, read_options);
      CHUI_REQUIRE(read.state.particles.size() != 0U);
    }
    const std::int64_t used = g_peak.load() - before;
    std::printf("%s readback: used=%lld reserved=%llu datasets=%llu state=%llu\n", name,
        static_cast<long long>(used), static_cast<unsigned long long>(reserved),
        static_cast<unsigned long long>(cosmosim::io::snapshotDatasetBytesHdf5(report.snapshot_path)),
        static_cast<unsigned long long>(cosmosim::core::memoryReportBaselineOwnedBytes(
            cosmosim::core::collectSimulationMemoryReport(state))));
    covered = covered && reserved > 0U && used <= static_cast<std::int64_t>(reserved);
  }
  std::fflush(stdout);
  CHUI_REQUIRE(covered);
  return 0;
}
