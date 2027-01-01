#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <span>
#include <string_view>
#include <vector>

#include "../../src/core/internal/sha256.hpp"
#include "../support/multirank_snapshot_layout.hpp"
#include "../support/test_require.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/workflows/runtime_module_registry.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#include "../support/mpi_test_workspace.hpp"
#endif

namespace {

[[nodiscard]] std::uint64_t xorRangeOneToN(std::uint64_t n) {
  switch (n & 3ULL) {
    case 0ULL: return n;
    case 1ULL: return 1ULL;
    case 2ULL: return n + 1ULL;
    default: return 0ULL;
  }
}

std::vector<cosmosim::core::TimeBinSchedulerIdentityRecord> schedulerSeedForRank(int world_rank) {
  std::vector<cosmosim::core::TimeBinSchedulerIdentityRecord> records;
  records.reserve(42U);
  for (std::uint64_t particle_id = 1ULL; particle_id <= 42ULL; ++particle_id) {
    records.push_back(cosmosim::core::TimeBinSchedulerIdentityRecord{
        .element_id = particle_id,
        .bin_index = 0U,
        .next_activation_tick = 0ULL,
        .pending_bin_index = cosmosim::core::HierarchicalTimeBinScheduler::k_unset_pending_bin,
    });
  }
  return records;
}

std::string buildConfigText(
    int cadence_steps,
    int mpi_ranks_expected,
    std::string_view run_name = "reference_workflow_distributed_treepm_mpi",
    bool write_restarts = false,
    int snapshot_interval_steps = 1,
    bool rebalance_enabled = true) {
  std::stringstream stream;
  stream << "schema_version = 1\n\n";
  stream << "[mode]\n";
  stream << "mode = zoom_in\n";
  stream << "ic_file = generated\n";
  stream << "zoom_high_res_region = false\n\n";
  stream << "[numerics]\n";
  stream << "time_begin_code = 0.01\n";
  stream << "time_end_code = 0.0102\n";
  stream << "max_global_steps = 2\n";
  stream << "hierarchical_max_rung = 0\n";
  stream << "treepm_pm_grid = 16\n";
  stream << "treepm_asmth_cells = 1.5\n";
  stream << "treepm_rcut_cells = 4.5\n";
  stream << "treepm_update_cadence_steps = " << cadence_steps << "\n";
  stream << "treepm_tree_exchange_batch_bytes = 256\n\n";
  stream << "[physics]\n";
  stream << "enable_cooling = false\n";
  stream << "enable_star_formation = false\n";
  stream << "enable_feedback = false\n";
  stream << "enable_stellar_evolution = false\n\n";
  stream << "[output]\n" << cosmosim::test_support::k_multirank_snapshot_layout;
  stream << "run_name = " << run_name << "\n";
  stream << "output_directory = integration_outputs\n";
  stream << "output_stem = snapshot\n";
  stream << "restart_stem = restart\n";
  stream << "snapshot_interval_steps = " << snapshot_interval_steps << "\n";
  stream << "write_restarts = " << (write_restarts ? "true" : "false") << "\n\n";
  stream << "[parallel]\n";
  stream << "mpi_ranks_expected = " << mpi_ranks_expected << "\n";
  stream << "omp_threads = 1\n";
  stream << "gpu_devices = 0\n";
  stream << "decomposition_runtime_rebalance_enabled = " << (rebalance_enabled ? "true" : "false") << "\n";
  return stream.str();
}

#if COSMOSIM_ENABLE_MPI
// Sums captured spectrum bins of the deposited density; multiplier one.
class SpectrumCaptureHook final : public cosmosim::gravity::PmSpectralSourceHook {
 public:
  static constexpr std::size_t k_bins = 4U;
  void beginSolve(double) override {}
  bool needsObservation() const noexcept override { return false; }
  std::size_t binCount() const noexcept override { return k_bins; }
  std::size_t binIndex(double k) const noexcept override {
    return std::min(static_cast<std::size_t>(k / 15.0), k_bins - 1U);
  }
  void finalizeObservation(std::span<const double>, std::span<const double>) override {}
  bool needsSpectrum() const noexcept override { return true; }
  void recordSpectrum(std::span<const double> p, std::span<const double> m) override {
    power.assign(p.begin(), p.end());
    modes.assign(m.begin(), m.end());
  }
  void requireWavenumberDomain(double, double) const override {}
  double multiplier(double) const noexcept override { return 1.0; }
  std::uint64_t fingerprint() const noexcept override { return 7U; }
  std::vector<double> power;
  std::vector<double> modes;
};

// A8: the rank-local captured bins of a slab-decomposed solve sum to the bins
// of a full-domain serial solve of the same particles.
void checkDistributedSpectrumCapture(int world_size, int world_rank) {
  const cosmosim::gravity::PmGridShape shape{16, 16, 16};
  std::vector<double> x, y, z, mass, local_x, local_y, local_z, local_mass;
  for (int i = 0; i < 97; ++i) {
    x.push_back(std::fmod(0.137 * i + 0.011, 1.0));
    y.push_back(std::fmod(0.291 * i + 0.053, 1.0));
    z.push_back(std::fmod(0.419 * i + 0.007, 1.0));
    mass.push_back(1.0 + 0.01 * i);
    if (i % world_size == world_rank) {
      local_x.push_back(x.back());
      local_y.push_back(y.back());
      local_z.push_back(z.back());
      local_mass.push_back(mass.back());
    }
  }
  cosmosim::gravity::PmSolveOptions options;
  options.box_size_mpc_comoving = 1.0;
  SpectrumCaptureHook distributed, serial;

  cosmosim::gravity::PmGridStorage local_grid(
      shape, cosmosim::parallel::makePmSlabLayout(16, 16, 16, world_size, world_rank));
  cosmosim::gravity::PmSolver local_solver(shape);
  options.spectral_source_hook = &distributed;
  local_solver.assignDensity(local_grid, local_x, local_y, local_z, local_mass, options, nullptr);
  local_solver.solvePoissonPeriodic(local_grid, options, nullptr);

  cosmosim::gravity::PmGridStorage full_grid(shape);
  cosmosim::gravity::PmSolver full_solver(shape);
  options.spectral_source_hook = &serial;
  full_solver.assignDensity(full_grid, x, y, z, mass, options, nullptr);
  full_solver.solvePoissonPeriodic(full_grid, options, nullptr);

  std::vector<double> power(SpectrumCaptureHook::k_bins), modes(SpectrumCaptureHook::k_bins);
  MPI_Allreduce(distributed.power.data(), power.data(), static_cast<int>(power.size()), MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(distributed.modes.data(), modes.data(), static_cast<int>(modes.size()), MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  for (std::size_t i = 0; i < power.size(); ++i) {
    CHUI_REQUIRE(serial.modes[i] > 0.0);
    CHUI_REQUIRE(modes[i] == serial.modes[i]);
    CHUI_REQUIRE(std::abs(power[i] - serial.power[i]) <= 1.0e-10 * serial.power[i]);
  }
}

// A linear-response deck whose synthetic transfer tables rank zero writes into
// `root`. `numerics` completes the [numerics] section; `extra` is appended.
std::string neutrinoDeck(const std::filesystem::path& root, int world_rank, int world_size,
                         const std::string& numerics, const std::string& extra) {
  namespace fs = std::filesystem;
  std::string paths, hashes;
  for (const int redshift : {10, 8}) {
    std::ostringstream table;
    table << "# z=" << redshift << "\n# 1:k (h/Mpc)  2:d_cdm  3:d_b  4:d_ncdm[0]  5:t_cdm  6:t_b  7:t_ncdm[0]\n";
    for (const double k : {1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0}) table << k << " 1 1 0.5 0 0 0\n";
    const fs::path path = root / ("z" + std::to_string(redshift) + "_tk.dat");
    if (world_rank == 0) std::ofstream(path, std::ios::binary) << table.str();
    paths += (paths.empty() ? "" : ", ") + path.string();
    hashes += (hashes.empty() ? "" : ", ") + cosmosim::core::internal::sha256Hex(table.str());
  }
  MPI_Barrier(MPI_COMM_WORLD);
  const std::string deck =
      "schema_version = 1\n[mode]\nmode = cosmo_cube\nic_file = generated\n"
      "[cosmology]\nomega_matter = 0.315\nomega_lambda = 0.68492043034618089\nomega_baryon = 0.049\n"
      "hubble_param = 0.674\nradiation_background = photons_neutrinos\nt_cmb0_k = 2.7255\nn_ur = 2.0328\n"
      "ncdm_masses_ev = 0.1\nncdm_temperature_ratio = 0.71611\nbox_size = 500.0\n"
      "[numerics]\na_begin = 0.1\na_end = 0.101\nhierarchical_max_rung = 0\n"
      "treepm_pm_grid = 16\n" + numerics +
      "[physics]\nenable_cooling = false\nenable_star_formation = false\nenable_feedback = false\n"
      "enable_stellar_evolution = false\n"
      "[neutrinos]\nmethod = linear_response\ntable_format = class_tk\ntable_gauge = newtonian\n"
      "table_paths = " + paths + "\ntable_sha256 = " + hashes + "\ntable_redshifts = 10, 8\n"
      "response_k_bins = 8\nresponse_history_capacity = 64\nresponse_max_mean_velocity_c = 0.1\n"
      "response_k_min_h_mpc = 0.005\nresponse_k_max_h_mpc = 3.0\n"
      "[output]\n" + std::string(cosmosim::test_support::k_multirank_snapshot_layout) +
      "run_name = a8_np2\noutput_directory = " + root.string() + "\noutput_stem = snapshot\n"
      "restart_stem = restart\nsnapshot_interval_steps = 1\nwrite_restarts = false\n"
      "[parallel]\nmpi_ranks_expected = " + std::to_string(world_size) + "\nomp_threads = 1\ngpu_devices = 0\n" + extra;
  return deck;
}

// A8: a two-rank linear-response run completes (the spectra stage is collective)
// and writes the species spectra. The transfer table is synthetic.
void checkDistributedNeutrinoSpectraRun(int world_rank, int world_size) {
  namespace fs = std::filesystem;
  const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("a8_neutrino_np2");
  const fs::path root = workspace.root();
  const std::string deck = neutrinoDeck(root, world_rank, world_size, "max_global_steps = 2\n", "");
  const auto frozen = cosmosim::core::loadFrozenConfigFromString(deck, "a8_neutrino_np2");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const auto report = runner.run(root / "run", cosmosim::workflows::ReferenceWorkflowOptions{});
  CHUI_REQUIRE(report.completed_steps == 2);
  MPI_Barrier(MPI_COMM_WORLD);
  std::size_t spectra = 0U;
  for (const auto& entry : fs::recursive_directory_iterator(root)) {
    if (entry.path().filename().string().rfind("species_power_spectrum_pm", 0) == 0U) ++spectra;
  }
  CHUI_REQUIRE(spectra >= 2U);
  MPI_Barrier(MPI_COMM_WORLD);
}
// One gas z-slab patch of 16 x 16 x (16 / ranks) cells per rank beside 64
// dark-matter particles. Every rank passes the same global state.
cosmosim::core::SimulationState magnetizedSlabState(int world_size) {
  namespace c = cosmosim::core;
  constexpr std::uint32_t n = 16U;
  const std::uint32_t slab = n / static_cast<std::uint32_t>(world_size);
  const std::uint32_t per_rank = n * n * slab;
  constexpr double box = 500.0;
  const double dx = box / n;
  c::SimulationState state;
  state.resizeParticles(64U);
  for (std::uint32_t i = 0; i < 64U; ++i) {
    const double z = (i / 16U + 0.5) * 125.0;
    state.particle_sidecar.particle_id[i] = 1001U + i;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(c::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[i] = static_cast<std::uint32_t>(z / (box / world_size));
    state.particles.position_x_comoving[i] = (i % 4U + 0.5) * 125.0 + 3.0 * std::sin(1.5707963267948966 * (i % 4U));
    state.particles.position_y_comoving[i] = ((i / 4U) % 4U + 0.5) * 125.0;
    state.particles.position_z_comoving[i] = z;
    state.particles.mass_code[i] = 1.0e5;
  }
  state.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kDarkMatter)] = 64U;
  const std::uint32_t cells = per_rank * static_cast<std::uint32_t>(world_size);
  state.resizeCells(cells);
  state.resizePatches(static_cast<std::size_t>(world_size));
  for (std::uint32_t p = 0; p < static_cast<std::uint32_t>(world_size); ++p) {
    state.patches.patch_id[p] = 9101U + p;
    state.patches.morton_key[p] = 9101U + p;
    state.patches.owning_rank[p] = p;
    state.patches.first_cell[p] = p * per_rank;
    state.patches.cell_count[p] = per_rank;
    state.patches.origin_z_comoving[p] = p * box / world_size;
    state.patches.extent_x_comoving[p] = box;
    state.patches.extent_y_comoving[p] = box;
    state.patches.extent_z_comoving[p] = box / world_size;
    state.patches.cell_dim_x[p] = n;
    state.patches.cell_dim_y[p] = n;
    state.patches.cell_dim_z[p] = slab;
  }
  std::vector<c::GasCellIdentityRecord> ids;
  for (std::uint32_t row = 0; row < cells; ++row) {
    state.cells.center_x_comoving[row] = (row % n + 0.5) * dx;
    state.cells.center_y_comoving[row] = ((row / n) % n + 0.5) * dx;
    state.cells.center_z_comoving[row] = (row / (n * n) + 0.5) * dx;
    const double density = 1.0e-3 * (1.0 + 0.1 * std::sin(6.283185307179586 * state.cells.center_x_comoving[row] / box));
    state.cells.mass_code[row] = density * dx * dx * dx;
    state.cells.patch_index[row] = row / per_rank;
    state.gas_cells.gas_cell_id[row] = 9301U + row;
    state.gas_cells.density_code[row] = density;
    state.gas_cells.pressure_code[row] = 1.0e-1;
    state.gas_cells.internal_energy_code[row] = 150.0;
    state.gas_cells.temperature_code[row] = 1.0e4;
    state.gas_cells.sound_speed_code[row] = 13.0;
    ids.push_back({.gas_cell_id = 9301U + row, .parent_particle_id = std::nullopt,
                   .owning_patch_id = 9101U + row / per_rank, .local_cell_row = row});
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  state.rebuildSpeciesIndex();
  return state;
}

// A8: MHD with a linear-response source on two ranks. A restart continues bit
// for bit and a rejected global step equals a restart that takes half the step.
void checkDistributedMagnetizedRestartAndRetry(int world_rank, int world_size) {
  namespace wf = cosmosim::workflows;
  namespace fs = std::filesystem;
  const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("a8_neutrino_mhd_np2");
  const fs::path root = workspace.root();
  const std::string deck = neutrinoDeck(
      root, world_rank, world_size, "max_global_steps = 4\nglobal_step_max_retries = 1\n",
      "[mhd]\nenabled = true\n[mhd_io]\ninitial_field_seed = uniform\ninitial_field_uniform_b_x_comoving = 0.001\n");
  std::string mhd_deck = deck;
  const std::string agn_anchor = "enable_cooling = false\n";
  mhd_deck.replace(mhd_deck.find(agn_anchor), agn_anchor.size(), agn_anchor + "enable_black_hole_agn = false\n");
  const std::string restarts_off = "write_restarts = false\n";
  mhd_deck.replace(mhd_deck.find(restarts_off), restarts_off.size(), "write_restarts = true\n");
  const auto frozen = cosmosim::core::loadFrozenConfigFromString(mhd_deck, "a8_neutrino_mhd_np2");
  const wf::ReferenceWorkflowRunner runner(frozen);
  const auto initial = magnetizedSlabState(world_size);
  constexpr double k_dt = 2.0e-6;

  const auto run = [&](const std::string& out, double dt, const cosmosim::io::RestartReadResult* restart,
                       std::uint64_t steps, bool reject) {
    wf::ReferenceWorkflowOptions options;
    options.dt_time_code = dt;
    options.write_outputs = true;
    options.initial_state_override = restart == nullptr ? &initial : nullptr;
    options.restart_state_override = restart;
    options.max_steps_override = steps;
    if (reject) {
      options.global_step_test_reject_point = wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf;
      options.global_step_test_reject_step = 1U;
    }
    const auto report = runner.run(root / out, options);
    CHUI_REQUIRE(report.restart_roundtrip_ok);
    MPI_Barrier(MPI_COMM_WORLD);
    return cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  };
  const auto same = [](const cosmosim::io::RestartReadResult& a, const cosmosim::io::RestartReadResult& b) {
    CHUI_REQUIRE(a.integrator_state.current_time_code == b.integrator_state.current_time_code);
    CHUI_REQUIRE(!a.state.gas_cells.density_code.empty());
    CHUI_REQUIRE(a.state.gas_cells.density_code.size() == b.state.gas_cells.density_code.size());
    for (std::size_t i = 0; i < a.state.gas_cells.density_code.size(); ++i) {
      CHUI_REQUIRE(a.state.gas_cells.density_code[i] == b.state.gas_cells.density_code[i]);
    }
    const auto* left = a.state.sidecars.find("chui_neutrino_response_v1");
    const auto* right = b.state.sidecars.find("chui_neutrino_response_v1");
    CHUI_REQUIRE(left != nullptr && right != nullptr);
    CHUI_REQUIRE(left->payload == right->payload);
  };
  const auto opening = run("opening", k_dt, nullptr, 1U, false);
  same(run("full", k_dt, nullptr, 2U, false), run("resumed", k_dt, &opening, 1U, false));
  same(run("retried", k_dt, nullptr, 2U, true), run("half", 0.5 * k_dt, &opening, 1U, false));
  MPI_Barrier(MPI_COMM_WORLD);
}

#endif

}  // namespace

int main() {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(nullptr, nullptr);
  int world_size = 1;
  int world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  if (world_size != 2) {
    MPI_Finalize();
    return 0;
  }

  const std::string config_text = buildConfigText(/*cadence_steps=*/1, world_size);
  const cosmosim::core::FrozenConfig frozen =
      cosmosim::core::loadFrozenConfigFromString(config_text, "test_reference_workflow_distributed_treepm_mpi");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  cosmosim::workflows::ReferenceWorkflowOptions options;
  options.write_outputs = false;
  std::uint64_t local_drift_grants = 0U;
  options.register_runtime_modules = [&](cosmosim::workflows::RuntimeModuleRegistry& registry) {
    using namespace cosmosim::workflows;
    local_drift_grants = 0U;
    for (const auto& module : registry.descriptors()) for (const auto& task : module.stage_tasks) {
      if (task.task_id != "time.drift_particles") continue;
      for (const auto access : task.resources) {
        if ((access.resource == RuntimeResourceKey::kParticlePosition || access.resource == RuntimeResourceKey::kParticleVelocity) &&
            access.mode == RuntimeResourceAccessMode::kReadWrite) ++local_drift_grants;
        if (access.resource == RuntimeResourceKey::kMigrationOwnership && access.mode == RuntimeResourceAccessMode::kRead) ++local_drift_grants;
      }
    }
  };
  options.initial_particle_scheduler_identity_records = schedulerSeedForRank(world_rank);
  const cosmosim::workflows::ReferenceWorkflowReport report = runner.run(options);
  // Registration is not itself an MPI protocol phase.  Keep the callback
  // rank-local and perform consensus only after every rank has returned from
  // the workflow, so these test-only reductions cannot interleave with runtime
  // collectives.
  std::uint64_t minimum_drift_grants = 0U, maximum_drift_grants = 0U;
  MPI_Allreduce(&local_drift_grants, &minimum_drift_grants, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&local_drift_grants, &maximum_drift_grants, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  assert(minimum_drift_grants == 3U && maximum_drift_grants == 3U);

  assert(report.completed_steps == 2);
  assert(report.world_size == world_size);
  assert(report.world_rank == world_rank);
  assert(report.global_particle_count == 42ULL);
  assert(report.global_cell_count == 6ULL);
  assert(report.global_particle_id_sum == (42ULL * 43ULL) / 2ULL);
  assert(report.global_particle_id_xor == xorRangeOneToN(42ULL));
  assert(report.local_particle_ids_unique);
  assert(report.global_particle_partition_identity_match);
  assert(report.treepm_update_cadence_steps == 1);
  assert(report.treepm_long_range_refresh_count == 5);
  assert(report.treepm_long_range_reuse_count == 0);
  assert(report.treepm_cadence_records.size() == 5U);
  const std::vector<std::uint64_t> expected_field_versions{1ULL, 2ULL, 3ULL, 4ULL, 5ULL};
  const std::vector<std::uint64_t> expected_field_built_steps{0ULL, 0ULL, 0ULL, 1ULL, 1ULL};
  const std::vector<bool> expected_refresh_flags{true, true, true, true, true};
  const std::vector<std::string> expected_stage_names{
      "gravity_kick_pre", "force_refresh", "gravity_kick_post",
      "force_refresh", "gravity_kick_post"};
  const std::vector<std::string> expected_refresh_reasons{
      "initial_force_bootstrap", "scheduled_force_refresh_stage",
      "source_mutation_force_refresh", "scheduled_force_refresh_stage",
      "source_mutation_force_refresh"};
  for (std::size_t i = 0; i < report.treepm_cadence_records.size(); ++i) {
    const auto& record = report.treepm_cadence_records[i];
    assert(record.gravity_kick_opportunity == i + 1U);
    assert(record.stage_name == expected_stage_names[i]);
    assert(record.field_version == expected_field_versions[i]);
    assert(record.field_built_step_index == expected_field_built_steps[i]);
    assert(record.refreshed_long_range_field == expected_refresh_flags[i]);
    assert(record.pm_refresh_reason == expected_refresh_reasons[i]);
    assert(record.field_age_in_kick_opportunities == 0U);
    assert(record.active_particles_kicked + record.inactive_particles_skipped == report.local_particle_count);
  }
  assert(frozen.config.parallel.decomposition_runtime_rebalance_enabled);


  std::vector<std::uint64_t> gathered_opportunity(report.treepm_cadence_records.size(), 0ULL);
  std::vector<std::uint64_t> gathered_field_version(report.treepm_cadence_records.size(), 0ULL);
  std::vector<std::uint64_t> gathered_last_refresh_opportunity(report.treepm_cadence_records.size(), 0ULL);
  std::vector<std::uint64_t> gathered_refresh_flag(report.treepm_cadence_records.size(), 0ULL);
  for (std::size_t i = 0; i < report.treepm_cadence_records.size(); ++i) {
    gathered_opportunity[i] = report.treepm_cadence_records[i].gravity_kick_opportunity;
    gathered_field_version[i] = report.treepm_cadence_records[i].field_version;
    gathered_last_refresh_opportunity[i] = report.treepm_cadence_records[i].last_refresh_opportunity;
    gathered_refresh_flag[i] = report.treepm_cadence_records[i].refreshed_long_range_field ? 1ULL : 0ULL;
  }

  std::vector<std::uint64_t> reduced_opportunity(gathered_opportunity.size(), 0ULL);
  std::vector<std::uint64_t> reduced_field_version(gathered_field_version.size(), 0ULL);
  std::vector<std::uint64_t> reduced_last_refresh_opportunity(gathered_last_refresh_opportunity.size(), 0ULL);
  std::vector<std::uint64_t> reduced_refresh_flag(gathered_refresh_flag.size(), 0ULL);
  MPI_Allreduce(
      gathered_opportunity.data(),
      reduced_opportunity.data(),
      static_cast<int>(gathered_opportunity.size()),
      MPI_UINT64_T,
      MPI_SUM,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      gathered_field_version.data(),
      reduced_field_version.data(),
      static_cast<int>(gathered_field_version.size()),
      MPI_UINT64_T,
      MPI_SUM,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      gathered_last_refresh_opportunity.data(),
      reduced_last_refresh_opportunity.data(),
      static_cast<int>(gathered_last_refresh_opportunity.size()),
      MPI_UINT64_T,
      MPI_SUM,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      gathered_refresh_flag.data(),
      reduced_refresh_flag.data(),
      static_cast<int>(gathered_refresh_flag.size()),
      MPI_UINT64_T,
      MPI_SUM,
      MPI_COMM_WORLD);

  for (std::size_t i = 0; i < report.treepm_cadence_records.size(); ++i) {
    assert(reduced_opportunity[i] == gathered_opportunity[i] * static_cast<std::uint64_t>(world_size));
    assert(reduced_field_version[i] == gathered_field_version[i] * static_cast<std::uint64_t>(world_size));
    assert(
        reduced_last_refresh_opportunity[i] ==
        gathered_last_refresh_opportunity[i] * static_cast<std::uint64_t>(world_size));
    assert(reduced_refresh_flag[i] == gathered_refresh_flag[i] * static_cast<std::uint64_t>(world_size));
  }

  std::vector<std::uint64_t> local_active_by_boundary(report.treepm_cadence_records.size(), 0ULL);
  for (std::size_t i = 0; i < report.treepm_cadence_records.size(); ++i) {
    local_active_by_boundary[i] = report.treepm_cadence_records[i].active_particles_kicked;
  }
  std::vector<std::uint64_t> active_by_rank_and_boundary(
      static_cast<std::size_t>(world_size) * local_active_by_boundary.size(), 0ULL);
  MPI_Allgather(
      local_active_by_boundary.data(),
      static_cast<int>(local_active_by_boundary.size()),
      MPI_UINT64_T,
      active_by_rank_and_boundary.data(),
      static_cast<int>(local_active_by_boundary.size()),
      MPI_UINT64_T,
      MPI_COMM_WORLD);
  // Production workflow time integration is intentionally rung-0-only until
  // per-particle KDK epochs exist. Both nonempty ownership ranks must therefore
  // contribute active work at every rank-coordinated force boundary. Empty-
  // target collective behavior is covered by the dedicated PM/TreePM fixtures,
  // not manufactured through a mixed-bin production schedule.
  for (std::size_t boundary = 0; boundary < local_active_by_boundary.size(); ++boundary) {
    const std::uint64_t rank_zero_active = active_by_rank_and_boundary[boundary];
    const std::uint64_t rank_one_active =
        active_by_rank_and_boundary[local_active_by_boundary.size() + boundary];
    assert(rank_zero_active > 0ULL);
    assert(rank_one_active > 0ULL);
  }

  cosmosim::parallel::DistributedRestartState invalid_restart_state;
  invalid_restart_state.world_size = world_size;
  invalid_restart_state.pm_grid_nx = 16;
  invalid_restart_state.pm_grid_ny = 16;
  invalid_restart_state.pm_grid_nz = 16;
  invalid_restart_state.pm_decomposition_mode = "slab";
  invalid_restart_state.pm_update_cadence_steps = 0;
  invalid_restart_state.gravity_kick_opportunity = 1;
  invalid_restart_state.last_long_range_refresh_opportunity = 2;
  invalid_restart_state.long_range_field_version = 0;
  invalid_restart_state.pm_slab_begin_x_by_rank.resize(static_cast<std::size_t>(world_size), 0);
  invalid_restart_state.pm_slab_end_x_by_rank.resize(static_cast<std::size_t>(world_size), 0);
  for (int rank = 0; rank < world_size; ++rank) {
    const auto slab = cosmosim::parallel::pmOwnedXRangeForRank(16, world_size, rank);
    invalid_restart_state.pm_slab_begin_x_by_rank[static_cast<std::size_t>(rank)] = slab.begin_x;
    invalid_restart_state.pm_slab_end_x_by_rank[static_cast<std::size_t>(rank)] = slab.end_x;
  }
  const cosmosim::parallel::MpiContext runtime_context(
      /*is_enabled=*/world_size > 1,
      world_size,
      world_rank);
  const auto compatibility = cosmosim::parallel::evaluateDistributedRestartCompatibility(
      invalid_restart_state,
      cosmosim::parallel::buildDistributedExecutionTopology(
          /*global_nx=*/16,
          /*global_ny=*/16,
          /*global_nz=*/16,
          runtime_context,
          /*mpi_ranks_expected=*/world_size,
          /*configured_gpu_devices=*/0,
          /*cuda_runtime_available=*/false,
          /*visible_device_count=*/0,
          /*pm_decomposition_mode=*/"slab"));
  assert(!compatibility.compatible());
  assert(!compatibility.pm_cadence_steps_match);
  assert(!compatibility.gravity_kick_state_match);
  assert(!compatibility.long_range_field_state_match);

  const std::uint64_t local_digest = report.final_state_digest;
  std::vector<std::uint64_t> gathered_digest(static_cast<std::size_t>(world_size), 0ULL);
  MPI_Allgather(&local_digest, 1, MPI_UINT64_T, gathered_digest.data(), 1, MPI_UINT64_T, MPI_COMM_WORLD);
  for (const std::uint64_t digest : gathered_digest) {
    assert(digest != 0ULL);
  }

  const std::uint64_t local_particle_count = report.local_particle_count;
  std::vector<std::uint64_t> gathered_particle_count(static_cast<std::size_t>(world_size), 0ULL);
  MPI_Allgather(&local_particle_count, 1, MPI_UINT64_T, gathered_particle_count.data(), 1, MPI_UINT64_T, MPI_COMM_WORLD);
  std::uint64_t reduced_particle_count = 0ULL;
  MPI_Allreduce(&local_particle_count, &reduced_particle_count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  assert(reduced_particle_count == report.global_particle_count);
  bool all_ranks_hold_full_state = true;
  for (const std::uint64_t count : gathered_particle_count) {
    all_ranks_hold_full_state = all_ranks_hold_full_state && (count == report.global_particle_count);
  }
  assert(!all_ranks_hold_full_state);

  const std::uint64_t local_cell_count = report.local_cell_count;
  std::uint64_t reduced_cell_count = 0ULL;
  MPI_Allreduce(&local_cell_count, &reduced_cell_count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  assert(reduced_cell_count == report.global_cell_count);

  const std::uint64_t local_id_sum = report.local_particle_id_sum;
  std::uint64_t reduced_id_sum = 0ULL;
  MPI_Allreduce(&local_id_sum, &reduced_id_sum, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  assert(reduced_id_sum == report.global_particle_id_sum);

  const std::uint64_t local_id_xor = report.local_particle_id_xor;
  std::uint64_t reduced_id_xor = 0ULL;
  MPI_Allreduce(&local_id_xor, &reduced_id_xor, 1, MPI_UINT64_T, MPI_BXOR, MPI_COMM_WORLD);
  assert(reduced_id_xor == report.global_particle_id_xor);

  const cosmosim::parallel::LocalOwnershipIdentitySummary reduced_identity{
      .local_owned_count = reduced_particle_count,
      .local_particle_id_sum = reduced_id_sum,
      .local_particle_id_xor = reduced_id_xor,
      .local_particle_ids_unique = report.local_particle_ids_unique,
  };
  assert(cosmosim::parallel::partitionIdentityMatchesGeneratedSet(
      reduced_identity,
      /*expected_global_count=*/42ULL,
      /*expected_particle_id_sum=*/(42ULL * 43ULL) / 2ULL,
      /*expected_particle_id_xor=*/xorRangeOneToN(42ULL)));

  // P2 geometry lifecycle on the required two-rank TreePM run: published
  // top-domain routing geometry must never take a fallback path for covered
  // sources, and the P1 residual pair identity must hold solve by solve with
  // a nonzero incoming remote contribution under distributed execution.
  {
    std::ifstream events_file(report.operational_report_json_path);
    assert(events_file.good());
    std::stringstream events_buffer;
    events_buffer << events_file.rdbuf();
    const std::string treepm_events = events_buffer.str();
    assert(treepm_events.find("\"event_kind\": \"gravity.treepm_let\"") != std::string::npos);
    assert(treepm_events.find("\"domain_geometry_fallback_used\": \"false\"") != std::string::npos);
    assert(treepm_events.find("\"domain_geometry_fallback_reason\": \"none\"") != std::string::npos);
    assert(treepm_events.find("\"domain_geometry_uncovered_source_count\": \"0\"") != std::string::npos);

    auto extractPayloadValues = [](const std::string& text, std::string_view key) {
      std::vector<std::string> values;
      const std::string needle = "\"" + std::string(key) + "\": \"";
      std::size_t pos = 0U;
      while ((pos = text.find(needle, pos)) != std::string::npos) {
        const std::size_t begin = pos + needle.size();
        const std::size_t end = text.find('"', begin);
        if (end == std::string::npos) {
          break;
        }
        values.push_back(text.substr(begin, end - begin));
        pos = end + 1U;
      }
      return values;
    };
    const std::vector<std::string> totals =
        extractPayloadValues(treepm_events, "total_pair_evaluations");
    const std::vector<std::string> locals =
        extractPayloadValues(treepm_events, "local_pair_evaluations");
    const std::vector<std::string> remotes =
        extractPayloadValues(treepm_events, "remote_pair_evaluations");
    assert(totals.size() == 5U);
    assert(locals.size() == totals.size());
    assert(remotes.size() == totals.size());
    std::uint64_t incoming_remote_pairs = 0ULL;
    for (std::size_t i = 0U; i < totals.size(); ++i) {
      assert(std::stoull(totals[i]) ==
             std::stoull(locals[i]) + std::stoull(remotes[i]));
      incoming_remote_pairs += std::stoull(remotes[i]);
    }
    assert(incoming_remote_pairs > 0ULL);
  }

  // Startup admission under an impossible budget is collective on every rank.
  // At one byte the generated initial state is the first governed allocation.
  // With room for it, the compact startup planner's transient live set (P5) is
  // next, and must reject with the production owner tag before any planner
  // population is allocated.
  {
    const auto refusalForBudget = [&](std::uint64_t budget_bytes) {
      std::string budget_config =
          buildConfigText(/*cadence_steps=*/1, world_size,
                          "treepm_mpi_startup_planner_budget_reject");
      budget_config += "process_memory_safety_reserve_bytes = 0\n";
      budget_config += "process_memory_budget_bytes = " + std::to_string(budget_bytes) + "\n";
      const cosmosim::core::FrozenConfig budget_frozen =
          cosmosim::core::loadFrozenConfigFromString(
              budget_config, "test_reference_workflow_treepm_mpi_startup_budget");
      cosmosim::workflows::ReferenceWorkflowRunner budget_runner(budget_frozen);
      cosmosim::workflows::ReferenceWorkflowOptions budget_options;
      budget_options.write_outputs = false;
      budget_options.initial_particle_scheduler_identity_records =
          schedulerSeedForRank(world_rank);
      try {
        (void)budget_runner.run(budget_options);
      } catch (const std::runtime_error& ex) {
        std::cout << "budget " << budget_bytes << ": " << ex.what() << std::endl;
        return std::string(ex.what());
      }
      return std::string();
    };
    const std::string at_one_byte = refusalForBudget(1U);
    assert(at_one_byte.find("memory reservation rejected") != std::string::npos);
    assert(at_one_byte.find("hard_limit_bytes=1 ") != std::string::npos);
    assert(at_one_byte.find("owner=workflow.generated_ic ") != std::string::npos);
    const std::string after_ic = refusalForBudget(48000U);
    assert(after_ic.find("memory reservation rejected") != std::string::npos);
    assert(after_ic.find("hard_limit_bytes=48000 ") != std::string::npos);
    assert(after_ic.find("owner=parallel.decomposition.startup_planner") !=
           std::string::npos);
  }

#if COSMOSIM_ENABLE_HDF5
  {
    auto workspace = cosmosim::test_support::createMpiSharedWorkspace(
        "cosmosim_treepm_mpi_restart_continuation");
    const std::filesystem::path& root = workspace.root();
    const std::string direct_config_text = buildConfigText(
        /*cadence_steps=*/1,
        world_size,
        "treepm_mpi_direct_continuation",
        /*write_restarts=*/true,
        /*snapshot_interval_steps=*/1,
        /*rebalance_enabled=*/false);
    const cosmosim::core::FrozenConfig direct_frozen =
        cosmosim::core::loadFrozenConfigFromString(
            direct_config_text,
            "test_reference_workflow_distributed_treepm_mpi_direct");
    cosmosim::workflows::ReferenceWorkflowRunner direct_runner(direct_frozen);
    cosmosim::workflows::ReferenceWorkflowOptions direct_options;
    direct_options.write_outputs = true;
    direct_options.max_steps_override = 2;
    // Output-writing scenarios must share one output root across ranks:
    // snapshot_layout=auto resolves to a collective single-file MPI write in
    // Parallel-HDF5 builds, which requires every rank to open the same
    // collective snapshot path. Per-rank roots would give each rank a
    // different path (rank N's shared snapshot directory is only created by
    // rank 0), and the mismatched MPI_File_open collectives deadlock inside
    // OpenMPI ompio. Restart files remain per-rank via the rankNNN-suffixed
    // run directory.
    const cosmosim::workflows::ReferenceWorkflowReport direct_report =
        direct_runner.run(root / "direct", direct_options);
    assert(direct_report.restart_roundtrip_executed);
    assert(direct_report.restart_roundtrip_ok);

    const std::string restart_config_text = buildConfigText(
        /*cadence_steps=*/1,
        world_size,
        "treepm_mpi_restart_continuation",
        /*write_restarts=*/true,
        /*snapshot_interval_steps=*/1,
        /*rebalance_enabled=*/false);
    const cosmosim::core::FrozenConfig restart_frozen =
        cosmosim::core::loadFrozenConfigFromString(
            restart_config_text,
            "test_reference_workflow_distributed_treepm_mpi_restart");
    cosmosim::workflows::ReferenceWorkflowRunner restart_runner(restart_frozen);
    cosmosim::workflows::ReferenceWorkflowOptions first_options;
    first_options.write_outputs = true;
    first_options.max_steps_override = 1;
    const cosmosim::workflows::ReferenceWorkflowReport first_report =
        restart_runner.run(root / "first", first_options);
    assert(first_report.restart_roundtrip_executed);
    assert(first_report.restart_roundtrip_ok);
    assert(!first_report.restart_path.empty());
    if (world_size > 1) {
      assert(first_report.restart_path.filename().string().find("_rank") != std::string::npos);
    }

    const cosmosim::io::RestartReadResult first_restart =
        cosmosim::io::readRestartCheckpointHdf5(first_report.restart_path);
    assert(first_restart.distributed_gravity_state.world_size == world_size);
    assert(first_restart.distributed_gravity_state.pm_slab_begin_x_by_rank.size() ==
           static_cast<std::size_t>(world_size));
    const cosmosim::parallel::PmSlabRange local_slab =
        cosmosim::parallel::pmOwnedXRangeForRank(16, world_size, world_rank);
    assert(first_restart.distributed_gravity_state.pm_slab_begin_x_by_rank[world_rank] == local_slab.begin_x);
    assert(first_restart.distributed_gravity_state.pm_slab_end_x_by_rank[world_rank] == local_slab.end_x);

    // A2 regression: feed the production restart path deliberately rank-local
    // PM-validity evidence. Rank 1 requests an initial PM repair while rank 0
    // still considers the checkpoint field valid. The MPI-aware time
    // coordinator must turn that evidence into one shared directive before
    // GravityRuntime reaches any branch-dependent TreePM collective.
    cosmosim::io::RestartReadResult rank_local_pm_validity_restart = first_restart;
    if (world_rank == 1) {
      rank_local_pm_validity_restart.integrator_state.pm_long_range_field_valid = false;
    }
    cosmosim::workflows::ReferenceWorkflowOptions cadence_consensus_options;
    cadence_consensus_options.write_outputs = false;
    cadence_consensus_options.restart_state_override = &rank_local_pm_validity_restart;
    cadence_consensus_options.max_steps_override = 1;
    const cosmosim::workflows::ReferenceWorkflowReport cadence_consensus_report =
        restart_runner.run(root / "rank_local_pm_validity_consensus", cadence_consensus_options);
    assert(cadence_consensus_report.completed_steps == 1U);
    assert(!cadence_consensus_report.treepm_cadence_records.empty());
    const auto& consensus_record = cadence_consensus_report.treepm_cadence_records.front();
    assert(consensus_record.stage_name == "gravity_kick_pre");
    assert(consensus_record.pm_refresh_reason == "initial_force_bootstrap");
    assert(consensus_record.refreshed_long_range_field);

    const std::uint64_t local_consensus_values[] = {
        consensus_record.gravity_kick_opportunity,
        consensus_record.field_version,
        consensus_record.last_refresh_opportunity,
        consensus_record.refreshed_long_range_field ? 1ULL : 0ULL,
    };
    std::uint64_t reduced_consensus_values[4] = {};
    MPI_Allreduce(
        local_consensus_values,
        reduced_consensus_values,
        4,
        MPI_UINT64_T,
        MPI_SUM,
        MPI_COMM_WORLD);
    for (std::size_t i = 0U; i < 4U; ++i) {
      assert(
          reduced_consensus_values[i] ==
          local_consensus_values[i] * static_cast<std::uint64_t>(world_size));
    }

    cosmosim::workflows::ReferenceWorkflowOptions resumed_options;
    resumed_options.write_outputs = true;
    resumed_options.restart_state_override = &first_restart;
    resumed_options.max_steps_override = 1;
    const cosmosim::workflows::ReferenceWorkflowReport resumed_report =
        restart_runner.run(root / "resumed", resumed_options);
    assert(resumed_report.restart_roundtrip_executed);
    assert(resumed_report.restart_roundtrip_ok);
    assert(resumed_report.completed_steps == 1U);
    assert(resumed_report.global_particle_count == direct_report.global_particle_count);
    assert(resumed_report.global_particle_id_sum == direct_report.global_particle_id_sum);
    assert(resumed_report.global_particle_id_xor == direct_report.global_particle_id_xor);
    assert(resumed_report.final_state_digest == direct_report.final_state_digest);

    cosmosim::io::RestartReadResult mismatched_world_restart = first_restart;
    mismatched_world_restart.distributed_gravity_state.world_size = world_size + 1;
    bool rank_count_resume_threw = false;
    try {
      cosmosim::workflows::ReferenceWorkflowOptions bad_options;
      bad_options.write_outputs = false;
      bad_options.restart_state_override = &mismatched_world_restart;
      bad_options.max_steps_override = 1;
      (void)restart_runner.run(root / "bad_rank_count", bad_options);
    } catch (const std::runtime_error& ex) {
      const std::string message = ex.what();
      rank_count_resume_threw =
          message.find("restart topology validation failed") != std::string::npos &&
          message.find("world_size mismatch") != std::string::npos;
    }
    assert(rank_count_resume_threw);

    MPI_Barrier(MPI_COMM_WORLD);
  }
#endif

  checkDistributedSpectrumCapture(world_size, world_rank);
  checkDistributedNeutrinoSpectraRun(world_rank, world_size);
  checkDistributedMagnetizedRestartAndRetry(world_rank, world_size);

  MPI_Finalize();
#endif
  return 0;
}
