// A24: the working copies one restart write builds are reserved before they
// are built, measured against the bytes the write really allocates.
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

#include "../support/test_require.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"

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

}  // namespace

int main() {
  const auto frozen = cosmosim::core::loadFrozenConfigFromString(
      "schema_version = 1\n\n[mode]\nmode = zoom_in\nic_file = generated\nzoom_high_res_region = false\n"
      "\n[numerics]\ntime_begin_code = 0.01\ntime_end_code = 0.0101\nmax_global_steps = 1\n"
      "treepm_pm_grid = 9\ntreepm_asmth_cells = 1.75\ntreepm_rcut_cells = 3.9\n"
      "treepm_allow_diagnostic_naive_dft = true\n\n[output]\nrun_name = restart_write_memory_admission\n"
      "output_directory = integration_outputs\noutput_stem = snapshot\nrestart_stem = restart\n"
      "write_restarts = true\nrestart_interval_steps = 1\n",
      "restart_write_memory_admission");
  const std::filesystem::path output = std::filesystem::current_path() / "integration_outputs";
  std::filesystem::remove_all(output / "restart_write_memory_admission");
  const auto source = gasBlocks(frozen.config.cosmology.box_size_x_mpc_comoving, k_axis);
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  cosmosim::workflows::ReferenceWorkflowOptions options;
  options.initial_state_override = &source;
  const auto report = runner.run(output, options);
  auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);

  cosmosim::core::HierarchicalTimeBinScheduler particles(checkpoint.scheduler_state.max_bin);
  particles.importPersistentState(checkpoint.scheduler_state);
  cosmosim::core::HierarchicalTimeBinScheduler cells(checkpoint.gas_cell_scheduler_state.max_bin);
  cells.importPersistentState(checkpoint.gas_cell_scheduler_state);
  cosmosim::io::RestartWritePayload payload;
  payload.persistent_state.simulation_state = &checkpoint.state;
  payload.integrator_state = &checkpoint.integrator_state;
  payload.scheduler = &particles;
  payload.gas_cell_scheduler = &cells;
  payload.gravity_force_cache = &checkpoint.gravity_force_cache;
  payload.provenance = checkpoint.provenance;
  payload.normalized_config_text = checkpoint.normalized_config_text;
  payload.normalized_config_hash_hex = checkpoint.normalized_config_hash_hex;
  payload.distributed_gravity_state = checkpoint.distributed_gravity_state;
  payload.output_cadence_state = checkpoint.output_cadence_state;
  payload.stochastic_state = checkpoint.stochastic_state;

  cosmosim::core::MemoryGovernor governor;
  const std::int64_t before = g_live.load();
  g_peak = before;
  cosmosim::io::writeRestartCheckpointHdf5(
      output / "rewrite.hdf5", payload, cosmosim::io::RestartWritePolicy{.memory_governor = &governor});
  const std::int64_t used = g_peak.load() - before;
  const std::uint64_t reserved = governor.snapshot().peak_accounted_bytes;
  std::printf("restart write: cells=%zu used=%lld reserved=%llu\n", checkpoint.state.cells.size(),
      static_cast<long long>(used), static_cast<unsigned long long>(reserved));
  std::fflush(stdout);
  CHUI_REQUIRE(used <= static_cast<std::int64_t>(reserved));
  CHUI_REQUIRE(governor.snapshot().baseline_owned_bytes == 0U);

  // A budget that cannot hold the copies refuses before anything is written.
  cosmosim::core::MemoryGovernor small(cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = 1024U});
  bool refused = false;
  try {
    cosmosim::io::writeRestartCheckpointHdf5(
        output / "refused.hdf5", payload, cosmosim::io::RestartWritePolicy{.memory_governor = &small});
  } catch (const cosmosim::core::MemoryAdmissionError&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(!std::filesystem::exists(output / "refused.hdf5"));

  // The read that --resume performs reserves at least what it allocates.
  cosmosim::core::MemoryGovernor reader_governor;
  const std::int64_t read_before = g_live.load();
  g_peak = read_before;
  {
    const auto again = cosmosim::io::readRestartCheckpointHdf5(
        report.restart_path, cosmosim::io::RestartReadPolicy{.memory_governor = &reader_governor});
    CHUI_REQUIRE(!again.state.cells.center_x_comoving.empty());
  }
  const std::int64_t read_used = g_peak.load() - read_before;
  const std::uint64_t read_reserved = reader_governor.snapshot().peak_accounted_bytes;
  std::printf("restart read: used=%lld reserved=%llu\n", static_cast<long long>(read_used),
      static_cast<unsigned long long>(read_reserved));
  std::fflush(stdout);
  CHUI_REQUIRE(read_used <= static_cast<std::int64_t>(read_reserved));

  // Module payloads are not in the row dimensions; the reservation covers them.
  checkpoint.state.sidecars.upsert(
      {.module_name = "memory_probe", .schema_version = 1U, .payload = std::vector<std::byte>(8U * 1024U * 1024U)});
  cosmosim::io::writeRestartCheckpointHdf5(output / "sidecar.hdf5", payload, cosmosim::io::RestartWritePolicy{});
  cosmosim::core::MemoryGovernor sidecar_governor;
  const std::int64_t sidecar_before = g_live.load();
  g_peak = sidecar_before;
  {
    const auto again = cosmosim::io::readRestartCheckpointHdf5(
        output / "sidecar.hdf5", cosmosim::io::RestartReadPolicy{.memory_governor = &sidecar_governor});
    CHUI_REQUIRE(again.state.sidecars.find("memory_probe") != nullptr);
  }
  const std::int64_t sidecar_used = g_peak.load() - sidecar_before;
  const std::uint64_t sidecar_reserved = sidecar_governor.snapshot().peak_accounted_bytes;
  std::printf("restart read with module sidecar: used=%lld reserved=%llu\n", static_cast<long long>(sidecar_used),
      static_cast<unsigned long long>(sidecar_reserved));
  std::fflush(stdout);
  CHUI_REQUIRE(sidecar_used <= static_cast<std::int64_t>(sidecar_reserved));
  return 0;
}
