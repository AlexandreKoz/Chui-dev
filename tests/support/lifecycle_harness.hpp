#pragma once

// Reusable lifecycle test: one .param.txt deck is run through AMR regrid, a
// rejected and retried step, restart and output readback at the rank count the
// executable is launched with, and the runs at different rank counts are
// compared afterwards. See docs/lifecycle_test.md.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/io/snapshot_hdf5.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "lifecycle_record.hpp"

namespace cosmosim::test_support::lifecycle {

enum class Stage : std::uint8_t {
  kDirect,
  kRegrid,
  kRestart,
  kRetry,
  kReadback,
  kRanks,
  kRefusal,
};

[[nodiscard]] std::string_view stageName(Stage stage);

// Replaces the value of `key` in `[section]`, or adds it. Every override is
// printed, so a reviewer sees how the run differs from the deck file.
struct DeckOverride {
  std::string section;
  std::string key;
  std::string value;
};

// A value passes when |a - b| <= absolute + relative * max(|a|, |b|).
// The default is exact equality. A wider tolerance needs a reason, and both are
// printed. Counts, IDs and digests are always exact.
struct Tolerance {
  double relative = 0.0;
  double absolute = 0.0;
  std::string reason{};
};

// Per field (the names of Record); `fallback` covers fields not listed.
struct Tolerances {
  Tolerance fallback{};
  std::map<std::string, Tolerance> fields{};
  [[nodiscard]] Tolerance of(const std::string& field) const {
    const auto it = fields.find(field);
    return it == fields.end() ? fallback : it->second;
  }
};

// A field a comparison leaves out: a name, or a prefix ending in '*'. The
// reason is required and printed. A name that matches nothing fails the run.
struct Omission {
  std::string field;
  std::string reason;
};
using Omissions = std::vector<Omission>;

struct StageView {
  Stage stage;
  std::string label;  // e.g. "direct", "retry_after_hydro"
  int rank;
  int world_size;
  const core::FrozenConfig& config;
  const workflows::ReferenceWorkflowReport& report;
  // This rank's checkpoint of the last step.
  const io::RestartReadResult& checkpoint;
  // The last snapshot, all ranks merged, as read back from disk.
  const io::SnapshotReadResult* snapshot;
  // This run's own directory: snapshots, checkpoints and any other product.
  const std::filesystem::path& output_directory;
  // The state of every rank at the last checkpoint.
  const Record& global;
};

struct Refusal {
  std::string name;
  std::vector<DeckOverride> overrides;
  // "phase:rank" for the COSMOSIM_MPI_TEST_FAULT seam; empty for none.
  std::string fault;
  // Every rank must fail with a message that contains this.
  std::string message;
  // 0: from the start. Otherwise a good run of this many steps is made first,
  // the refused run resumes from it, and its files must stay unchanged.
  std::uint64_t resume_after_steps = 0;
};

struct LifecycleCase {
  std::string name;
  std::filesystem::path deck;  // a .param.txt file
  std::vector<DeckOverride> overrides;

  // Writes the files the deck names (ICs, tables) into the run directory, where
  // a copy of the deck is placed. Rank 0 only, before any run.
  std::function<void(const std::filesystem::path& deck_directory)> write_inputs;
  // Only when the deck cannot build its own initial state.
  std::function<core::SimulationState(const core::FrozenConfig&, int world_size)> initial_state;

  std::uint64_t steps = 4;
  std::uint64_t restart_step = 2;  // resume from the checkpoint of this step
  std::uint64_t retry_step = 2;    // 0-based step that is rejected once
  double dt_time_code = 0.0;       // 0: the deck's own step
  std::vector<workflows::GlobalStepTestRejectPoint> retry_points{
      workflows::GlobalStepTestRejectPoint::kAfterHydro,
      workflows::GlobalStepTestRejectPoint::kAfterSecondSourceHalf};

  // Regrid stage: the step (1-based) at which the deck refines. The run must
  // hold a finer level after it than before it, reach at least min_amr_level,
  // and conserve mass, momentum, total energy, metals and composition in every
  // cell that was refined, against the same step with regrid off.
  std::uint64_t regrid_step = 2;
  // The step of the two runs the conservation sums come from; 0: dt_time_code.
  // A very small one leaves only the refinement between them: forces act on
  // fine and coarse cells differently over a finite step.
  double regrid_dt_time_code = 0.0;
  int min_amr_level = 1;  // at least 1
  // Required when retry_points leaves out AfterHydro or AfterSecondSourceHalf.
  std::string retry_points_reason{};

  // Every stored field is compared unless it is named here.
  Omissions regrid_omits{};  // conserved sums: "conserved.*"
  Omissions restart_omits{};
  Omissions retry_omits{};
  Omissions readback_omits{};
  Omissions rank_omits{};

  Tolerances regrid{};
  Tolerances restart{};
  Tolerances retry{};
  Tolerances readback{};
  Tolerances ranks{};

  std::vector<Refusal> refusals;

  // "Not applicable" stages with the quoted reason from the specification. An
  // empty reason is an error. The reviewer must agree with each one.
  std::map<Stage, std::string> not_applicable;

  // Extra state to compare in every stage (for example a module sidecar). Each
  // rank adds only the entities it owns: a key may come from one rank only.
  std::function<void(const io::RestartReadResult&, Record&)> record_extra;
  // Budgets and fields. Called after each run of each stage; throw to fail.
  std::function<void(const StageView&)> check;
  // Required when `check` is not set.
  std::string no_check_reason{};

  // Only for showing that a stage can fail: changes what a run produced, after
  // it is read from disk and before it is compared or resumed from.
  std::function<void(const std::string& label, int world_size, io::RestartReadResult& checkpoint,
                     io::SnapshotReadResult& snapshot)>
      damage_for_self_test;
};

// Entry point of the test executable.
//   <exe> <work dir>            run every stage at this rank count
//   <exe> <work dir> compare    compare the rank counts found in <work dir>
int runLifecycle(const LifecycleCase& test_case, int argc, char** argv);

// Fails with the first differences, naming field and entity. Exposed so a case
// can compare its own records. Omissions are applied by the caller's stage.
void requireSameRecords(const Record& expected, const Record& actual, const Tolerances& tolerances,
                        const std::string& label);

}  // namespace cosmosim::test_support::lifecycle
