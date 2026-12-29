// Order A6 (BAR-B06): the adaptive chemistry controller learns from a set of
// cells chosen once per global step. Production workflow runs with the shadow
// reference on; the committed controller sidecar is the observable.
//
// Modes: "learn" (more evaluations in the interval than the per-stage cap),
// "ranks" (same chosen cells and bias on every rank count, after a retry and
// after a restart), "cap" (a cut sample holds the bias).
#include <mpi.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/gas_composition_sidecar.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/mpi_test_workspace.hpp"
#include "../support/multirank_snapshot_layout.hpp"
#include "../support/test_require.hpp"

namespace {

namespace co = cosmosim::core;
namespace wf = cosmosim::workflows;

constexpr double k_dt = 1.0e-6;
constexpr std::size_t k_cells = 32U;
constexpr std::uint64_t k_first_cell_id = 8001U;
constexpr const char* k_sidecar = "chui_adaptive_chemistry_control_v1";

std::string configText(const std::string& name, int world_size, std::uint32_t stage_cap,
                       std::uint32_t evidence_cells) {
  std::ostringstream s;
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.001\nmax_global_steps = 4\n"
       "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "global_step_max_retries = 1\n\n"
       "[physics]\nenable_star_formation = false\nenable_stellar_evolution = false\nenable_feedback = false\n"
       "enable_black_hole_agn = false\nenable_tracers = false\nenable_cooling = true\n"
       "thermochemistry_backend = fixed_detailed\nchemistry_adaptive_selection = local_v1\n"
       "thermochemistry_allow_unqualified_rates = true\nuv_background_model = none\n"
       "metal_species_mode = core_elements\n"
       "chemistry_shadow_sample_fraction = 1.0\nchemistry_shadow_max_cells = " << stage_cap << "\n";
  if (evidence_cells != 0U) s << "chemistry_shadow_interval_evidence_cells = " << evidence_cells << "\n";
  s << "\n[output]\n";
  if (world_size > 1) s << cosmosim::test_support::k_multirank_snapshot_layout;
  s << "run_name = " << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = "
    << world_size
    << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = false\n";
  return s.str();
}

// A row of warm, diffuse gas cells in four patches; with more than one rank the
// last patch is on rank 1. The controller starts at bias 2, so that learning
// from agreement (-0.25) or disagreement (+0.5) is visible.
co::SimulationState makeState(int world_size) {
  co::SimulationState state;
  state.resizeParticles(k_cells);
  state.resizeCells(k_cells);
  const std::size_t per_patch = k_cells / 4U;
  state.resizePatches(4);
  for (std::size_t k = 0; k < 4U; ++k) {
    state.patches.patch_id[k] = 7001 + k;
    state.patches.first_cell[k] = static_cast<std::uint32_t>(k * per_patch);
    state.patches.cell_count[k] = static_cast<std::uint32_t>(per_patch);
    state.patches.owning_rank[k] = world_size > 1 && k == 3U ? 1U : 0U;
    state.patches.origin_x_comoving[k] = 0.001 * static_cast<double>(k * per_patch);
    state.patches.extent_x_comoving[k] = 0.001 * static_cast<double>(per_patch);
    state.patches.extent_y_comoving[k] = 0.001;
    state.patches.extent_z_comoving[k] = 0.001;
    state.patches.cell_dim_x[k] = static_cast<std::uint16_t>(per_patch);
    state.patches.cell_dim_y[k] = 1;
    state.patches.cell_dim_z[k] = 1;
  }
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::size_t row = 0; row < k_cells; ++row) {
    const std::uint64_t particle_id = 5001 + row;
    const double x = 0.0005 + 0.001 * static_cast<double>(row);
    state.particles.position_x_comoving[row] = x;
    state.particles.position_y_comoving[row] = 0.0005;
    state.particles.position_z_comoving[row] = 0.0005;
    state.particles.mass_code[row] = 1.0e-2;
    state.particle_sidecar.particle_id[row] = particle_id;
    state.particle_sidecar.sfc_key[row] = particle_id;
    state.particle_sidecar.species_tag[row] = static_cast<std::uint32_t>(co::ParticleSpecies::kGas);
    state.cells.center_x_comoving[row] = x;
    state.cells.center_y_comoving[row] = 0.0005;
    state.cells.center_z_comoving[row] = 0.0005;
    state.cells.mass_code[row] = 1.0e-2;
    state.cells.patch_index[row] = static_cast<std::uint32_t>(row / per_patch);
    state.particle_sidecar.owning_rank[row] = state.patches.owning_rank[row / per_patch];
    state.gas_cells.gas_cell_id[row] = k_first_cell_id + row;
    state.gas_cells.parent_particle_id[row] = particle_id;
    state.gas_cells.density_code[row] = 1.0e7;
    state.gas_cells.pressure_code[row] = 6.0e8;
    state.gas_cells.internal_energy_code[row] = 100.0;
    state.gas_cells.temperature_code[row] = 1.0e4;
    state.gas_cells.sound_speed_code[row] = 10.0;
    state.gas_cells.metal_mass_code[row] = 1.34e-4;
    ids.push_back({.gas_cell_id = k_first_cell_id + row, .parent_particle_id = particle_id,
                   .owning_patch_id = 7001 + row / per_patch, .local_cell_row = static_cast<std::uint32_t>(row)});
  }
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kGas)] = k_cells;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(ids));
  const std::string payload = "module=chui_adaptive_chemistry_control\npromotion_bias=2\n";
  co::ModuleSidecarBlock block;
  block.module_name = k_sidecar;
  block.schema_version = 1U;
  for (const char c : payload) block.payload.push_back(static_cast<std::byte>(c));
  state.sidecars.upsert(std::move(block));
  return state;
}

struct Run {
  const std::filesystem::path& root;
  int world_size;
  std::uint32_t stage_cap;
  std::uint32_t evidence_cells;

  [[nodiscard]] cosmosim::io::RestartReadResult operator()(const std::string& name,
                                                           wf::ReferenceWorkflowOptions options) const {
    // One frozen configuration per (cap, budget), so that a run can resume
    // another run's checkpoint.
    const std::string run_name = "a6_" + std::to_string(stage_cap) + "_" + std::to_string(evidence_cells);
    const auto frozen =
        co::loadFrozenConfigFromString(configText(run_name, world_size, stage_cap, evidence_cells), run_name);
    const co::SimulationState initial = makeState(world_size);
    options.write_outputs = true;
    if (options.restart_state_override == nullptr) options.initial_state_override = &initial;
    const auto report = wf::ReferenceWorkflowRunner(frozen).run(root / name, options);
    return cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  }
};

std::string sidecarText(const cosmosim::io::RestartReadResult& read) {
  const auto* block = read.state.sidecars.find(k_sidecar);
  CHUI_REQUIRE(block != nullptr);
  return std::string(reinterpret_cast<const char*>(block->payload.data()), block->payload.size());
}

std::string value(const std::string& text, const std::string& key) {
  const auto position = text.find("\n" + key + "=");
  if (position == std::string::npos) return "(absent)";
  const auto begin = position + key.size() + 2U;
  return text.substr(begin, text.find('\n', begin) - begin);
}

// The cells the rule must choose in `step`: the lowest keys hash("<id>:<step>"),
// computed here independently of the production code.
std::uint64_t expectedDigest(std::uint64_t step, std::size_t budget) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> keys;
  for (std::uint64_t id = k_first_cell_id; id < k_first_cell_id + k_cells; ++id) {
    keys.emplace_back(co::fnv1a64(std::to_string(id) + ":" + std::to_string(step)), id);
  }
  std::sort(keys.begin(), keys.end());
  std::uint64_t digest = 0U;
  for (std::size_t i = 0; i < budget; ++i) digest ^= co::fnv1a64(std::to_string(keys[i].second) + ":0");
  return digest;
}

void say(int rank, const char* label, const std::string& text) {
  if (rank == 0) std::printf("--- %s\n%s", label, text.c_str());
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  try {
    const std::string mode = argc > 1 ? argv[1] : "learn";
    const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("chemistry_evidence_" + mode);
    const wf::ReferenceWorkflowOptions one_step{.dt_time_code = k_dt, .max_steps_override = 1};
    if (mode == "learn") {
      // 32 cells, cap 40: each stage is complete (at most 32 solves), but the
      // interval has 64 evaluations.
      const Run run{workspace.root(), world_size, 40U, 0U};
      const std::string text = sidecarText(run("learn", one_step));
      say(rank, "learn", text);
      CHUI_REQUIRE(value(text, "promotion_bias") != "2");
      CHUI_REQUIRE(value(text, "last_bias_update") == "updated");
      CHUI_REQUIRE(value(text, "last_global_shadow_distinct_cells") == "32");
      CHUI_REQUIRE(value(text, "last_global_shadow_evaluations") == "64");
    } else if (mode == "ranks") {
      // Budget 10 of 32 qualifying cells: the lowest keys over all ranks.
      const Run run{workspace.root(), world_size, 40U, 10U};
      const auto first = run("first", one_step);
      const std::string first_text = sidecarText(first);
      say(rank, "first step", first_text);
      CHUI_REQUIRE(value(first_text, "promotion_bias") == "2.5");
      CHUI_REQUIRE(value(first_text, "last_bias_update") == "updated");
      CHUI_REQUIRE(value(first_text, "last_global_shadow_distinct_cells") == "10");
      CHUI_REQUIRE(value(first_text, "last_global_shadow_evaluations") == "20");
      CHUI_REQUIRE(value(first_text, "last_global_shadow_cell_digest") == std::to_string(expectedDigest(0U, 10U)));

      const std::string straight = sidecarText(run("straight", {.dt_time_code = k_dt, .max_steps_override = 2}));
      say(rank, "two steps", straight);
      CHUI_REQUIRE(value(straight, "promotion_bias") == "3");
      CHUI_REQUIRE(value(straight, "last_global_shadow_cell_digest") == std::to_string(expectedDigest(1U, 10U)));

      // Restart after one step.
      wf::ReferenceWorkflowOptions resume = one_step;
      resume.restart_state_override = &first;
      CHUI_REQUIRE(sidecarText(run("resumed", resume)) == straight);

      // A rejected first step is retried at half the step: one controller
      // update, equal to a clean run at that step.
      const std::string clean = sidecarText(run("clean_half", {.dt_time_code = 0.5 * k_dt, .max_steps_override = 1}));
      const std::string retried = sidecarText(
          run("retried", {.dt_time_code = k_dt,
                          .max_steps_override = 1,
                          .global_step_test_reject_point = wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf,
                          .global_step_test_reject_step = 0U,
                          .global_step_test_reject_rank = world_size - 1}));
      say(rank, "retried", retried);
      CHUI_REQUIRE(retried == clean);
      CHUI_REQUIRE(value(retried, "promotion_bias") == "2.5");
    } else {
      CHUI_REQUIRE(mode == "cap");
      // One solve per rank and stage cannot cover 10 chosen cells on 1 to 4 ranks.
      const Run run{workspace.root(), world_size, 1U, 10U};
      const std::string text = sidecarText(run("cap", one_step));
      say(rank, "cap", text);
      CHUI_REQUIRE(value(text, "promotion_bias") == "2");
      CHUI_REQUIRE(value(text, "last_bias_update") == "held_stage_cap");
    }
    MPI_Barrier(MPI_COMM_WORLD);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] %s\n", rank, error.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  MPI_Finalize();
  return 0;
}
