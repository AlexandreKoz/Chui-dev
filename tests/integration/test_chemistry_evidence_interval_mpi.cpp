// Order A6 (BAR-B06): the adaptive chemistry controller learns from a set of
// cells chosen once per global step. Production workflow runs with the shadow
// reference on; the committed controller sidecar is the observable.
//
// Modes: "learn" (more evaluations in the interval than the per-stage cap),
// "ranks" (same chosen cells and bias on every rank count, after a retry and
// after a restart), "cap" (a cut sample holds the bias), "budget" (more chosen
// cells than the stage cap holds the bias on every rank count).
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
#include "../support/chemistry_sample_key.hpp"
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
       "[cosmology]\nbox_size_x = 0.004\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.001\nmax_global_steps = 4\n"
       "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "gravity_softening = 0.00001 kpc\nglobal_step_max_retries = 1\n\n"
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

// Warm, diffuse gas in four patches along x, eight cells each. The patches are
// shared out evenly, so 2 and 4 ranks each hold part of the cells. The
// controller starts at bias 2, so that learning from agreement (-0.25) or
// disagreement (+0.5) is visible. Here the two networks agree: since A25 the
// reduced one keeps the electrons of its stored C+.
constexpr double L = 0.001;
constexpr std::size_t k_patches = 4U;

co::SimulationState makeState(int world_size) {
  constexpr std::uint32_t n = 2U;
  const double dx = L / n;
  const std::size_t per_patch = k_cells / k_patches;
  co::SimulationState state;
  state.resizeCells(k_cells);
  state.resizePatches(k_patches);
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::size_t k = 0; k < k_patches; ++k) {
    state.patches.patch_id[k] = 9101U + k;
    state.patches.first_cell[k] = static_cast<std::uint32_t>(k * per_patch);
    state.patches.cell_count[k] = static_cast<std::uint32_t>(per_patch);
    state.patches.owning_rank[k] = static_cast<std::uint32_t>(k * static_cast<std::size_t>(world_size) / k_patches);
    state.patches.origin_x_comoving[k] = static_cast<double>(k) * L;
    state.patches.extent_x_comoving[k] = L;
    state.patches.extent_y_comoving[k] = L;
    state.patches.extent_z_comoving[k] = L;
    state.patches.cell_dim_x[k] = n;
    state.patches.cell_dim_y[k] = n;
    state.patches.cell_dim_z[k] = n;
    for (std::uint32_t c = 0; c < per_patch; ++c) {
      const auto row = static_cast<std::uint32_t>(k * per_patch + c);
      const double mass = 1.0e7 * dx * dx * dx;
      state.cells.center_x_comoving[row] = static_cast<double>(k) * L + (c % n + 0.5) * dx;
      state.cells.center_y_comoving[row] = ((c / n) % n + 0.5) * dx;
      state.cells.center_z_comoving[row] = (c / (n * n) + 0.5) * dx;
      state.cells.mass_code[row] = mass;
      state.cells.patch_index[row] = static_cast<std::uint32_t>(k);
      state.gas_cells.gas_cell_id[row] = k_first_cell_id + row;
      state.gas_cells.density_code[row] = 1.0e7;
      state.gas_cells.pressure_code[row] = 6.0e8;
      state.gas_cells.internal_energy_code[row] = 100.0;
      state.gas_cells.temperature_code[row] = 1.0e4;
      state.gas_cells.sound_speed_code[row] = 10.0;
      state.gas_cells.metal_mass_code[row] = 0.0134 * mass;
      ids.push_back({.gas_cell_id = k_first_cell_id + row, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 9101U + k, .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  const std::string payload = "module=chui_adaptive_chemistry_control\npromotion_bias=2\n";
  co::ModuleSidecarBlock block;
  block.module_name = k_sidecar;
  block.schema_version = 1U;
  for (const char c : payload) block.payload.push_back(static_cast<std::byte>(c));
  state.sidecars.upsert(std::move(block));
  return state;
}

// The cases only mean something if the cells stay spread over the ranks.
void requireSpread(const cosmosim::io::RestartReadResult& read, int world_size) {
  const std::uint64_t local = read.state.cells.size();
  std::uint64_t fewest = 0U;
  std::uint64_t total = 0U;
  MPI_Allreduce(&local, &fewest, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&local, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  CHUI_REQUIRE(total == k_cells);
  CHUI_REQUIRE(fewest == k_cells / static_cast<std::uint64_t>(world_size));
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
    const auto read = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
    requireSpread(read, world_size);
    return read;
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
    keys.emplace_back(cosmosim::test_support::chemistrySampleKey(std::to_string(id) + ":" + std::to_string(step)), id);
  }
  std::sort(keys.begin(), keys.end());
  std::uint64_t digest = 0U;
  for (std::size_t i = 0; i < budget; ++i) digest ^= cosmosim::test_support::chemistrySampleKey(std::to_string(keys[i].second) + ":0");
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
      CHUI_REQUIRE(value(first_text, "promotion_bias") == "1.75");
      CHUI_REQUIRE(value(first_text, "last_bias_update") == "updated");
      CHUI_REQUIRE(value(first_text, "last_global_shadow_distinct_cells") == "10");
      CHUI_REQUIRE(value(first_text, "last_global_shadow_evaluations") == "20");
      CHUI_REQUIRE(value(first_text, "last_global_shadow_cell_digest") == std::to_string(expectedDigest(0U, 10U)));

      const std::string straight = sidecarText(run("straight", {.dt_time_code = k_dt, .max_steps_override = 2}));
      say(rank, "two steps", straight);
      CHUI_REQUIRE(value(straight, "promotion_bias") == "1.5");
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
      CHUI_REQUIRE(value(retried, "promotion_bias") == "1.75");
    } else if (mode == "budget") {
      // 32 chosen cells, budget 40 above a stage cap of 12. One rank cuts its
      // stages and four ranks (8 cells each) do not; the decision must agree.
      const Run run{workspace.root(), world_size, 12U, 40U};
      const std::string text = sidecarText(run("budget", one_step));
      say(rank, "budget", text);
      CHUI_REQUIRE(value(text, "promotion_bias") == "2");
      CHUI_REQUIRE(value(text, "last_bias_update") == "held_stage_cap");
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
