#include "lifecycle_harness.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>

#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "lifecycle_snapshot.hpp"
#include "multirank_snapshot_layout.hpp"

namespace cosmosim::test_support::lifecycle {
namespace {

namespace co = cosmosim::core;
namespace wf = cosmosim::workflows;
namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("lifecycle: " + message); }

void require(bool condition, const std::string& message) {
  if (!condition) fail(message);
}

struct World {
  int rank = 0;
  int size = 1;
};

std::string hex(double value) {
  char buffer[40];
  std::snprintf(buffer, sizeof(buffer), "%a", value);
  return buffer;
}

// ----- deck -----

std::string trimmed(const std::string& text) {
  const auto first = text.find_first_not_of(" \t\r");
  if (first == std::string::npos) return {};
  return text.substr(first, text.find_last_not_of(" \t\r") - first + 1U);
}

std::string applyOverride(const std::string& deck, const DeckOverride& change) {
  std::istringstream in(deck);
  std::ostringstream out;
  std::string line;
  std::string section;
  bool written = false;
  bool section_seen = false;
  const std::string added = change.key + " = " + change.value + "\n";
  while (std::getline(in, line)) {
    const std::string text = trimmed(line);
    if (!text.empty() && text.front() == '[') {
      if (section == change.section && !written) {
        out << added;
        written = true;
      }
      section = text.substr(1U, text.find(']') - 1U);
      section_seen = section_seen || section == change.section;
    } else if (section == change.section && trimmed(text.substr(0U, text.find('='))) == change.key &&
               text.find('=') != std::string::npos) {
      if (!written) out << added;
      written = true;
      continue;
    }
    out << line << '\n';
  }
  if (!written) {
    if (!section_seen) out << "\n[" << change.section << "]\n";
    out << added;
  }
  return out.str();
}

std::string readText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  require(in.good(), "cannot read " + path.string());
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// ----- records -----

// The gas composition of a state. A checkpoint holds it as a module sidecar,
// which this restores with the run's configured layout.
std::optional<co::GasCompositionSidecar> compositionOf(const co::SimulationState& state,
                                                       const co::FrozenConfig& config) {
  if (state.gas_composition.enabled()) return state.gas_composition;
  if (!cosmosim::physics::part2ThermochemistrySelected(config.config.physics)) return std::nullopt;
  auto restored = cosmosim::physics::buildRestoredGasComposition(
      state,
      cosmosim::physics::CompositionLayout::make(
          cosmosim::physics::compositionLayoutRequestFromConfig(config.config.physics)),
      nullptr);
  if (!restored.has_value()) return std::nullopt;
  return std::move(restored->sidecar);
}

// Everything this rank's checkpoint holds.
Record localRecord(const LifecycleCase& test_case, const cosmosim::io::RestartReadResult& checkpoint,
                   const co::FrozenConfig& config, const World& world) {
  Record record;
  const auto composition = compositionOf(checkpoint.state, config);
  recordState(checkpoint.state, world.rank, composition ? &*composition : nullptr, record);
  recordCheckpoint(checkpoint, world.rank, record);
  if (test_case.record_extra) test_case.record_extra(checkpoint, record);
  return record;
}

std::string serialize(const Record& record) {
  std::string text;
  for (const auto& [key, value] : record) text += key.first + '\t' + key.second + '\t' + hex(value) + '\n';
  return text;
}

void parseInto(const std::string& text, Record& record) {
  std::istringstream lines(text);
  for (std::string line; std::getline(lines, line);) {
    const auto a = line.find('\t');
    const auto b = line.find('\t', a + 1U);
    require(a != std::string::npos && b != std::string::npos, "bad record line");
    record[Key{line.substr(0U, a), line.substr(a + 1U, b - a - 1U)}] = std::strtod(line.c_str() + b + 1U, nullptr);
  }
}

// Every rank gets the entries of all ranks.
Record gathered(const Record& local, const World& world) {
  const std::string mine = serialize(local);
  int length = static_cast<int>(mine.size());
  std::vector<int> lengths(static_cast<std::size_t>(world.size));
  MPI_Allgather(&length, 1, MPI_INT, lengths.data(), 1, MPI_INT, MPI_COMM_WORLD);
  std::vector<int> offsets(lengths.size(), 0);
  for (std::size_t r = 1; r < lengths.size(); ++r) offsets[r] = offsets[r - 1U] + lengths[r - 1U];
  std::string all(static_cast<std::size_t>(offsets.back() + lengths.back()), '\0');
  MPI_Allgatherv(mine.data(), length, MPI_CHAR, all.data(), lengths.data(), offsets.data(), MPI_CHAR,
                 MPI_COMM_WORLD);
  Record record;
  for (std::size_t r = 0; r < lengths.size(); ++r) {
    Record from_rank;
    parseInto(all.substr(static_cast<std::size_t>(offsets[r]), static_cast<std::size_t>(lengths[r])), from_rank);
    mergeInto(from_rank, record);
  }
  collapseRankValues(world.size, record);
  return record;
}

// ----- what a case leaves out -----

bool matches(const std::string& pattern, const std::string& field) {
  if (!pattern.empty() && pattern.back() == '*') {
    return field.starts_with(pattern.substr(0U, pattern.size() - 1U));
  }
  return field == pattern;
}

// The omissions of one stage, over all its comparisons.
class Excluded {
 public:
  Excluded(std::string stage, const Omissions& omissions)
      : m_stage(std::move(stage)), m_omissions(omissions), m_values(omissions.size(), 0U) {}

  Record apply(const Record& record) {
    Record kept;
    for (const auto& entry : record) {
      const std::string& field = entry.first.first;
      bool omitted = false;
      for (std::size_t i = 0; i < m_omissions.size() && field != k_exact_marker; ++i) {
        if (matches(m_omissions[i].field, field)) {
          ++m_values[i];
          omitted = true;
          break;
        }
      }
      if (!omitted) kept.insert(entry);
    }
    return kept;
  }

  void compare(const Record& expected, const Record& actual, const Tolerances& tolerances, const std::string& label) {
    const Record left = apply(expected);
    const Record right = apply(actual);
    requireSameRecords(left, right, tolerances, label);
    m_compared += left.size();
  }

  // Prints what was left out and fails on a name that matched nothing.
  std::size_t finish(bool print) const {
    for (std::size_t i = 0; i < m_omissions.size(); ++i) {
      require(m_values[i] > 0U, m_stage + ": the omission '" + m_omissions[i].field + "' matches no field");
      if (print) {
        std::printf("  NOT COMPARED %s: %s (%zu values) -- \"%s\"\n", m_stage.c_str(), m_omissions[i].field.c_str(),
                    m_values[i], m_omissions[i].reason.c_str());
      }
    }
    return m_compared;
  }

 private:
  std::string m_stage;
  const Omissions& m_omissions;
  std::vector<std::size_t> m_values;
  std::size_t m_compared = 0;
};

// Refuses the ways a case could pass while checking less, unless it says why,
// and returns one line for every one it does.
std::vector<std::string> weakenings(const LifecycleCase& test_case) {
  std::vector<std::string> lines;
  require(!test_case.name.empty() && test_case.steps >= 2U, "the case needs a name and at least two steps");
  require(!test_case.not_applicable.contains(Stage::kDirect), "the direct run cannot be skipped");
  for (const auto& [stage, reason] : test_case.not_applicable) {
    require(!trimmed(reason).empty(), "not applicable needs a quoted reason: " + std::string(stageName(stage)));
    lines.push_back("NOT APPLICABLE " + std::string(stageName(stage)) + ": " + reason);
  }
  if (!test_case.not_applicable.contains(Stage::kRegrid)) {
    require(test_case.min_amr_level >= 1, "min_amr_level must be at least 1; mark regrid not applicable instead");
    require(test_case.regrid_step >= 1U && test_case.regrid_step <= test_case.steps,
            "regrid_step must be inside the run");
  }
  if (!test_case.not_applicable.contains(Stage::kRetry)) {
    require(!test_case.retry_points.empty(), "no retry point; mark retry not applicable instead");
    for (const auto point : {wf::GlobalStepTestRejectPoint::kAfterHydro,
                             wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf}) {
      if (std::find(test_case.retry_points.begin(), test_case.retry_points.end(), point) !=
          test_case.retry_points.end()) {
        continue;
      }
      require(!trimmed(test_case.retry_points_reason).empty(), "leaving out a retry point needs retry_points_reason");
      lines.push_back("NOT TESTED a default retry point: " + test_case.retry_points_reason);
      break;
    }
  }
  require(!test_case.refusals.empty() || test_case.not_applicable.contains(Stage::kRefusal),
          "no refusal is listed; mark refusal not applicable with the reason");
  for (const Refusal& refusal : test_case.refusals) {
    require(!refusal.message.empty(), "refusal " + refusal.name + " accepts any error: give its message");
  }
  if (!test_case.check) {
    require(!trimmed(test_case.no_check_reason).empty(), "a case without a check needs no_check_reason");
    lines.push_back("NO CHECK OF ITS OWN: " + test_case.no_check_reason);
  }
  const std::array<std::pair<const char*, const Omissions*>, 5> omissions{{{"regrid", &test_case.regrid_omits},
                                                                           {"restart", &test_case.restart_omits},
                                                                           {"retry", &test_case.retry_omits},
                                                                           {"readback", &test_case.readback_omits},
                                                                           {"ranks", &test_case.rank_omits}}};
  for (const auto& [stage, list] : omissions) {
    for (const Omission& omission : *list) {
      require(!trimmed(omission.reason).empty() && !omission.field.empty() && omission.field != "*",
              std::string(stage) + ": an omission needs a field and a quoted reason: '" + omission.field + "'");
      lines.push_back(std::string("LEFT OUT of ") + stage + ": " + omission.field + " -- \"" + omission.reason +
                      "\"");
    }
  }
  const std::array<std::pair<const char*, const Tolerances*>, 5> tolerances{{{"regrid", &test_case.regrid},
                                                                             {"restart", &test_case.restart},
                                                                             {"retry", &test_case.retry},
                                                                             {"readback", &test_case.readback},
                                                                             {"ranks", &test_case.ranks}}};
  for (const auto& [stage, set] : tolerances) {
    const auto add = [&, name = stage](const std::string& field, const Tolerance& tolerance) {
      if (tolerance.relative == 0.0 && tolerance.absolute == 0.0) return;
      require(!trimmed(tolerance.reason).empty(), std::string(name) + ": a tolerance needs a reason: " + field);
      char values[80];
      std::snprintf(values, sizeof(values), "relative=%.3g absolute=%.3g", tolerance.relative, tolerance.absolute);
      lines.push_back(std::string("TOLERANCE in ") + name + " for " + field + ": " + values + " -- \"" +
                      tolerance.reason + "\"");
    };
    add("every field", set->fallback);
    for (const auto& [field, tolerance] : set->fields) add(field, tolerance);
  }
  if (test_case.regrid_dt_time_code != 0.0 && !test_case.not_applicable.contains(Stage::kRegrid)) {
    char values[64];
    std::snprintf(values, sizeof(values), "%.3g", test_case.regrid_dt_time_code);
    lines.push_back(std::string("REGRID CONSERVATION is measured with a step of ") + values);
  }
  if (test_case.initial_state) lines.emplace_back("INITIAL STATE is built by the case, not by the deck");
  if (test_case.damage_for_self_test) lines.emplace_back("SELF TEST: the case changes what the runs produced");
  return lines;
}

// Changes when the executable or the case's deck changes, so records left by
// another build or case are not compared.
std::string stamp(const LifecycleCase& test_case, const char* executable) {
  const fs::path path = fs::canonical(executable);
  std::string text = readText(test_case.deck);
  for (const DeckOverride& change : test_case.overrides) text = applyOverride(text, change);
  return std::to_string(fs::file_size(path)) + " " +
      std::to_string(fs::last_write_time(path).time_since_epoch().count()) + " " +
      std::to_string(std::hash<std::string>{}(text + std::to_string(test_case.steps)));
}

// ----- runs -----

struct Run {
  wf::ReferenceWorkflowReport report;
  cosmosim::io::RestartReadResult checkpoint;
  std::optional<cosmosim::io::SnapshotReadResult> snapshot;
  std::vector<fs::path> snapshot_files;
  Record global;
};

class Lifecycle {
 public:
  Lifecycle(const LifecycleCase& test_case, fs::path work, World world, std::string record_stamp)
      : m_case(test_case), m_work(std::move(work)), m_world(world),
        m_root(m_work / ("np" + std::to_string(world.size))), m_stamp(std::move(record_stamp)) {}

  void runAll();

 private:
  [[nodiscard]] bool wanted(Stage stage) const { return !m_case.not_applicable.contains(stage); }
  void say(const std::string& text) const {
    if (m_world.rank == 0) {
      std::printf("[lifecycle %s np=%d] %s\n", m_case.name.c_str(), m_world.size, text.c_str());
      std::fflush(stdout);
    }
  }
  [[nodiscard]] std::string deckText(const std::vector<DeckOverride>& extra) const;
  [[nodiscard]] co::FrozenConfig config(const std::string& file_name, const std::vector<DeckOverride>& extra) const;
  Run execute(Stage stage, const std::string& label, wf::ReferenceWorkflowOptions options,
              const co::FrozenConfig* config_override = nullptr);
  void regrid(const Run& direct);
  void restart(const Run& direct);
  void retry();
  void readback(const Run& direct) const;
  void refusals();

  const LifecycleCase& m_case;
  fs::path m_work;
  World m_world;
  fs::path m_root;
  std::string m_stamp;
  std::unique_ptr<co::FrozenConfig> m_config;
  co::SimulationState m_initial;
};

std::string Lifecycle::deckText(const std::vector<DeckOverride>& extra) const {
  std::vector<DeckOverride> changes = m_case.overrides;
  changes.push_back({"numerics", "max_global_steps", std::to_string(m_case.steps)});
  changes.push_back({"output", "run_name", m_case.name});
  changes.push_back({"output", "output_directory", "out"});
  changes.push_back({"output", "snapshot_interval_steps", "1"});
  changes.push_back({"output", "write_restarts", "true"});
  if (m_world.size > 1 && *cosmosim::test_support::k_multirank_snapshot_layout != '\0') {
    changes.push_back({"output", "snapshot_layout", "sharded"});
  }
  changes.push_back({"parallel", "mpi_ranks_expected", std::to_string(m_world.size)});
  changes.insert(changes.end(), extra.begin(), extra.end());
  std::string text = readText(m_case.deck);
  for (const DeckOverride& change : changes) text = applyOverride(text, change);
  return text;
}

// The copy of the deck goes beside the inputs, so relative paths resolve.
co::FrozenConfig Lifecycle::config(const std::string& file_name, const std::vector<DeckOverride>& extra) const {
  const fs::path path = m_root / "inputs" / file_name;
  const std::string text = deckText(extra);
  if (m_world.rank == 0) std::ofstream(path, std::ios::binary) << text;
  MPI_Barrier(MPI_COMM_WORLD);
  return co::loadFrozenConfigFromString(text, path.string());
}

Run Lifecycle::execute(Stage stage, const std::string& label, wf::ReferenceWorkflowOptions options,
                       const co::FrozenConfig* config_override) {
  const co::FrozenConfig& frozen = config_override != nullptr ? *config_override : *m_config;
  say("run " + label);
  const fs::path directory = m_root / label;
  options.write_outputs = true;
  if (options.restart_state_override == nullptr && m_case.initial_state) {
    options.initial_state_override = &m_initial;
  }
  if (options.dt_time_code == 0.0) options.dt_time_code = m_case.dt_time_code;
  Run run;
  run.report = wf::ReferenceWorkflowRunner(frozen).run(directory, options);
  MPI_Barrier(MPI_COMM_WORLD);
  require(!run.report.restart_path.empty(), label + ": no checkpoint was written");
  run.checkpoint = cosmosim::io::readRestartCheckpointHdf5(run.report.restart_path);
  const fs::path snapshot =
      fs::exists(run.report.snapshot_set_path) ? run.report.snapshot_set_path : run.report.snapshot_path;
  require(!snapshot.empty() && fs::exists(snapshot), label + ": no snapshot was written");
  run.snapshot = cosmosim::io::readCosmoSimScienceSnapshotHdf5(snapshot, frozen.config);
  const std::string stem = snapshot.stem().string();
  for (const auto& entry : fs::directory_iterator(snapshot.parent_path())) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with(stem) && entry.path().extension() == ".hdf5") run.snapshot_files.push_back(entry.path());
  }
  std::sort(run.snapshot_files.begin(), run.snapshot_files.end());
  if (m_case.damage_for_self_test) {
    m_case.damage_for_self_test(label, m_world.size, run.checkpoint, *run.snapshot);
  }
  run.global = gathered(localRecord(m_case, run.checkpoint, frozen, m_world), m_world);
  if (m_case.check) {
    m_case.check(StageView{.stage = stage, .label = label, .rank = m_world.rank, .world_size = m_world.size,
                           .config = frozen, .report = run.report, .checkpoint = run.checkpoint,
                           .snapshot = &*run.snapshot, .output_directory = run.report.run_directory,
                           .global = run.global});
  }
  MPI_Barrier(MPI_COMM_WORLD);
  return run;
}

int finestLevel(const Record& record) {
  int level = 0;
  for (const auto& [key, value] : record) {
    if (key.first == "patch.level") level = std::max(level, static_cast<int>(value));
  }
  return level;
}

// Cell boxes and conserved contents of this rank's cells, keyed by centre.
Record conservedCells(const co::SimulationState& state, const co::FrozenConfig& config) {
  Record record;
  const auto composition = compositionOf(state, config);
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    const std::string at = cellPoint(state, row);
    const std::size_t p = state.cells.patch_index[row];
    const double mass = state.cells.mass_code[row];
    const std::array<double, 3> v{state.gas_cells.velocity_x_peculiar[row], state.gas_cells.velocity_y_peculiar[row],
                                  state.gas_cells.velocity_z_peculiar[row]};
    record[{"half.x", at}] = 0.5 * state.patches.extent_x_comoving[p] / state.patches.cell_dim_x[p];
    record[{"half.y", at}] = 0.5 * state.patches.extent_y_comoving[p] / state.patches.cell_dim_y[p];
    record[{"half.z", at}] = 0.5 * state.patches.extent_z_comoving[p] / state.patches.cell_dim_z[p];
    record[{"centre.x", at}] = state.cells.center_x_comoving[row];
    record[{"centre.y", at}] = state.cells.center_y_comoving[row];
    record[{"centre.z", at}] = state.cells.center_z_comoving[row];
    record[{"conserved.mass", at}] = mass;
    record[{"conserved.momentum_x", at}] = mass * v[0];
    record[{"conserved.momentum_y", at}] = mass * v[1];
    record[{"conserved.momentum_z", at}] = mass * v[2];
    record[{"conserved.energy", at}] =
        mass * (state.gas_cells.internal_energy_code[row] + 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    record[{"conserved.metal_mass", at}] = state.gas_cells.metal_mass_code[row];
    if (composition) {
      const std::vector<double> lanes = composition->packRow(row);
      // The extensive lanes; packRow ends with per-row metadata.
      for (std::size_t lane = 0; lane < composition->descriptor().lane_count; ++lane) {
        record[{"conserved.lane_" + std::to_string(lane), at}] = lanes.at(lane);
      }
    }
  }
  return record;
}

// Adds each fine cell's contents to the coarse cell that holds its centre.
Record summedInto(const Record& coarse, const Record& fine, std::size_t& refined_cells) {
  struct Box {
    std::string name;
    std::array<double, 3> centre{};
    std::array<double, 3> half{};
    std::size_t children = 0;
  };
  const std::array<const char*, 3> axes{"x", "y", "z"};
  const auto read = [&](const Record& record, const std::string& group, const std::string& at) {
    std::array<double, 3> v{};
    for (std::size_t d = 0; d < 3U; ++d) v[d] = record.at({group + axes[d], at});
    return v;
  };
  std::vector<Box> boxes;
  Record sums;
  for (const auto& [key, value] : coarse) {
    if (key.first != "conserved.mass") continue;
    boxes.push_back({key.second, read(coarse, "centre.", key.second), read(coarse, "half.", key.second)});
  }
  std::map<std::string, std::size_t> box_of_cell;
  for (const auto& [key, value] : fine) {
    if (key.first != "conserved.mass") continue;
    const std::array<double, 3> at = read(fine, "centre.", key.second);
    for (std::size_t b = 0; b < boxes.size(); ++b) {
      bool inside = true;
      for (std::size_t d = 0; d < 3U; ++d) {
        inside = inside && std::abs(at[d] - boxes[b].centre[d]) < boxes[b].half[d];
      }
      if (inside) {
        box_of_cell[key.second] = b;
        ++boxes[b].children;
        break;
      }
    }
    require(box_of_cell.contains(key.second), "regrid: a cell lies outside the cells before refinement");
  }
  for (const auto& [key, value] : fine) {
    if (!key.first.starts_with("conserved.")) continue;
    sums[{key.first, boxes[box_of_cell.at(key.second)].name}] += value;
  }
  for (const Box& box : boxes) {
    if (box.children > 1U) ++refined_cells;
  }
  return sums;
}

void Lifecycle::regrid(const Run& direct) {
  std::map<int, std::size_t> patches_by_level;
  for (const auto& [key, value] : direct.global) {
    if (key.first == "patch.level") ++patches_by_level[static_cast<int>(value)];
  }
  std::string text = "regrid: patches by level";
  for (const auto& [level, count] : patches_by_level) {
    text += " L" + std::to_string(level) + "=" + std::to_string(count);
  }
  say(text);
  require(finestLevel(direct.global) >= m_case.min_amr_level,
          "regrid: no patch reached level " + std::to_string(m_case.min_amr_level));

  // The refinement has to happen during the run, at regrid_step.
  int level_before = 0;
  if (m_case.regrid_step > 1U) {
    const Run before = execute(Stage::kRegrid, "regrid_before", {.max_steps_override = m_case.regrid_step - 1U});
    level_before = finestLevel(before.global);
  }
  const Run refined = execute(Stage::kRegrid, "regrid_refined",
                              {.dt_time_code = m_case.regrid_dt_time_code, .max_steps_override = m_case.regrid_step});
  require(finestLevel(refined.global) > level_before,
          "regrid: step " + std::to_string(m_case.regrid_step) + " added no finer level (level " +
              std::to_string(level_before) + " before it)");
  const co::FrozenConfig off = config("regrid_off.param.txt", {{"numerics", "amr_regrid_mode", "off"}});
  const Run unrefined =
      execute(Stage::kRegrid, "regrid_unrefined",
              {.dt_time_code = m_case.regrid_dt_time_code, .max_steps_override = m_case.regrid_step}, &off);

  const Record coarse = gathered(conservedCells(unrefined.checkpoint.state, off), m_world);
  const Record fine = gathered(conservedCells(refined.checkpoint.state, *m_config), m_world);
  std::size_t refined_cells = 0;
  const Record after = summedInto(coarse, fine, refined_cells);
  require(refined_cells > 0U, "regrid: no cell was split at regrid_step");
  Record before_refinement;
  for (const auto& entry : coarse) {
    if (entry.first.first.starts_with("conserved.")) before_refinement.insert(entry);
  }
  Excluded excluded("regrid", m_case.regrid_omits);
  excluded.compare(before_refinement, after, m_case.regrid, "regrid conservation");
  const std::size_t compared = excluded.finish(m_world.rank == 0);
  say("regrid: " + std::to_string(refined_cells) + " cells split at step " + std::to_string(m_case.regrid_step) +
      ", contents conserved (" + std::to_string(compared) + " values)");
}

void Lifecycle::restart(const Run& direct) {
  require(m_case.restart_step > 0U && m_case.restart_step < m_case.steps, "restart_step must be inside the run");
  const Run opening = execute(Stage::kRestart, "restart_opening", {.max_steps_override = m_case.restart_step});
  const Run resumed = execute(Stage::kRestart, "restart_resumed",
                              {.restart_state_override = &opening.checkpoint,
                               .max_steps_override = m_case.steps - m_case.restart_step});
  Excluded excluded("restart", m_case.restart_omits);
  excluded.compare(direct.global, resumed.global, m_case.restart, "restart");
  const std::size_t compared = excluded.finish(m_world.rank == 0);
  say("restart: resumed run equals the direct run (" + std::to_string(compared) + " values)");
}

void Lifecycle::retry() {
  const std::uint64_t step = m_case.retry_step;
  require(step < m_case.steps, "retry_step must be inside the run");
  std::optional<Run> opening;
  if (step > 0U) opening = execute(Stage::kRetry, "retry_opening", {.max_steps_override = step});
  const Run nominal = execute(Stage::kRetry, "retry_nominal", {.max_steps_override = step + 1U});
  const double nominal_dt = nominal.checkpoint.integrator_state.dt_time_code;
  Excluded excluded("retry", m_case.retry_omits);
  for (const wf::GlobalStepTestRejectPoint point : m_case.retry_points) {
    const std::string name = point == wf::GlobalStepTestRejectPoint::kAfterHydro ? "after_hydro"
        : point == wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf         ? "after_sources"
                                                                                 : "after_star_formation";
    // The last rank votes to reject; the others follow through the collective.
    const Run retried = execute(Stage::kRetry, "retry_" + name,
                                {.max_steps_override = step + 1U,
                                 .global_step_test_reject_point = point,
                                 .global_step_test_reject_step = step,
                                 .global_step_test_reject_rank = m_world.size - 1});
    const double accepted_dt = retried.checkpoint.integrator_state.dt_time_code;
    require(accepted_dt > 0.0 && accepted_dt < nominal_dt,
            "retry " + name + ": the step was not rejected (dt " + std::to_string(accepted_dt) + " of " +
                std::to_string(nominal_dt) + ")");
    wf::ReferenceWorkflowOptions clean{.dt_time_code = accepted_dt, .max_steps_override = 1};
    if (opening) clean.restart_state_override = &opening->checkpoint;
    const Run reference = execute(Stage::kRetry, "retry_" + name + "_clean", clean);
    require(reference.checkpoint.integrator_state.dt_time_code == accepted_dt,
            "retry " + name + ": the clean run did not take the accepted step");
    excluded.compare(reference.global, retried.global, m_case.retry, "retry " + name);
    say("retry " + name + ": retried step equals a clean step at the accepted dt");
  }
  const std::size_t compared = excluded.finish(m_world.rank == 0);
  say("retry: " + std::to_string(compared) + " values compared");
}

// What the snapshot holds, as read from disk, must equal the state at that step.
void Lifecycle::readback(const Run& direct) const {
  Record from_state;
  const auto composition = compositionOf(direct.checkpoint.state, *m_config);
  const co::GasCompositionSidecar* lanes = composition ? &*composition : nullptr;
  recordState(direct.checkpoint.state, m_world.rank, lanes, from_state);
  // The reader loads no composition: its datasets are compared below.
  std::erase_if(from_state, [](const auto& entry) { return entry.first.first.starts_with("composition."); });
  Record from_files;
  recordState(direct.snapshot->state, 0, nullptr, from_files);
  collapseRankValues(1, from_files);
  recordSnapshotDatasets(direct.snapshot_files, direct.checkpoint.state, lanes,
                         direct.checkpoint.state.metadata.scale_factor, from_state, from_files);
  from_state = gathered(from_state, m_world);
  Excluded excluded("readback", m_case.readback_omits);
  excluded.compare(from_state, from_files, m_case.readback, "readback");
  const std::size_t compared = excluded.finish(m_world.rank == 0);
  say("readback: the snapshot read from disk equals the state (" + std::to_string(compared) + " values)");
}

std::map<std::string, std::string> fileContents(const fs::path& directory) {
  std::map<std::string, std::string> files;
  if (!fs::exists(directory)) return files;
  for (const auto& entry : fs::recursive_directory_iterator(directory)) {
    if (entry.is_regular_file()) files.emplace(entry.path().string(), readText(entry.path()));
  }
  return files;
}

void Lifecycle::refusals() {
  const co::FrozenConfig& base = *m_config;
  for (const Refusal& refusal : m_case.refusals) {
    say("run refusal_" + refusal.name);
    const fs::path directory = m_root / ("refusal_" + refusal.name);
    std::optional<Run> good;
    if (refusal.resume_after_steps > 0U) {
      good = execute(Stage::kRefusal, "refusal_" + refusal.name + "_good",
                     {.max_steps_override = refusal.resume_after_steps});
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const auto before = good ? fileContents(good->report.run_directory) : std::map<std::string, std::string>{};
    const co::FrozenConfig frozen = config("refusal_" + refusal.name + ".param.txt", refusal.overrides);
    wf::ReferenceWorkflowOptions options{.dt_time_code = m_case.dt_time_code, .write_outputs = true};
    if (good) {
      options.restart_state_override = &good->checkpoint;
      options.max_steps_override = 1;
    } else if (m_case.initial_state) {
      options.initial_state_override = &m_initial;
    }
    if (!refusal.fault.empty()) setenv("COSMOSIM_MPI_TEST_FAULT", refusal.fault.c_str(), 1);
    std::string message;
    try {
      (void)wf::ReferenceWorkflowRunner(frozen).run(directory, options);
    } catch (const std::exception& error) {
      message = error.what();
    }
    if (!refusal.fault.empty()) unsetenv("COSMOSIM_MPI_TEST_FAULT");
    int refused = !message.empty() && message.find(refusal.message) != std::string::npos ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &refused, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    require(refused == 1, "refusal " + refusal.name + ": expected '" + refusal.message + "' on every rank, got '" +
                              message + "'");
    MPI_Barrier(MPI_COMM_WORLD);
    const std::string snapshot_stem = base.config.output.output_stem + "_";
    const std::string restart_stem = base.config.output.restart_stem + "_";
    for (const auto& [path, unused] : fileContents(directory)) {
      const std::string file = fs::path(path).filename().string();
      require(!file.starts_with(snapshot_stem) && !file.starts_with(restart_stem),
              "refusal " + refusal.name + ": wrote " + path);
    }
    if (good) {
      require(fileContents(good->report.run_directory) == before,
              "refusal " + refusal.name + ": changed the earlier run's files");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    say("refusal " + refusal.name + ": refused on every rank, nothing written; " + message);
  }
}

void Lifecycle::runAll() {
  const std::vector<std::string> weaker = weakenings(m_case);
  const auto list = [&] {
    say("this case checks less than the default in " + std::to_string(weaker.size()) + " places");
    for (const std::string& line : weaker) say("  " + line);
  };
  list();
  if (m_world.rank == 0) {
    fs::remove_all(m_root);
    fs::create_directories(m_root / "inputs");
    if (m_case.write_inputs) m_case.write_inputs(m_root / "inputs");
  }
  MPI_Barrier(MPI_COMM_WORLD);
  for (const DeckOverride& change : m_case.overrides) {
    say("override [" + change.section + "] " + change.key + " = " + change.value);
  }
  m_config = std::make_unique<co::FrozenConfig>(config("deck.param.txt", {}));
  if (m_case.initial_state) m_initial = m_case.initial_state(*m_config, m_world.size);

  const Run direct = execute(Stage::kDirect, "direct", {});
  require(direct.checkpoint.integrator_state.step_index == m_case.steps, "the direct run stopped early");
  if (wanted(Stage::kRegrid)) regrid(direct);
  if (wanted(Stage::kReadback)) readback(direct);
  if (wanted(Stage::kRestart)) restart(direct);
  if (wanted(Stage::kRetry)) retry();
  if (wanted(Stage::kRefusal)) refusals();
  if (wanted(Stage::kRanks) && m_world.rank == 0) {
    std::ofstream(m_root / "ranks.record", std::ios::binary) << m_stamp << '\n' << serialize(direct.global);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  list();
  say("PASS");
}

void compareRankCounts(const LifecycleCase& test_case, const fs::path& work, const std::string& record_stamp) {
  const std::vector<std::string> weaker = weakenings(test_case);
  if (test_case.not_applicable.contains(Stage::kRanks)) {
    std::printf("NOT APPLICABLE ranks: %s\n", test_case.not_applicable.at(Stage::kRanks).c_str());
    return;
  }
  const auto path = [&](int size) { return work / ("np" + std::to_string(size)) / "ranks.record"; };
  const auto load = [&](int size) {
    std::string text = readText(path(size));
    const auto end = text.find('\n');
    require(end != std::string::npos && text.substr(0U, end) == record_stamp,
            "ranks: " + path(size).string() + " was left by another build or case; run that rank count again");
    Record record;
    parseInto(text.substr(end + 1U), record);
    return record;
  };
  const Record one = load(1);
  Excluded excluded("ranks", test_case.rank_omits);
  for (const int size : {2, 4}) {
    excluded.compare(one, load(size), test_case.ranks, "ranks 1 vs " + std::to_string(size));
    std::printf("[lifecycle %s] ranks: np=%d equals np=1\n", test_case.name.c_str(), size);
  }
  const std::size_t compared = excluded.finish(true);
  std::printf("[lifecycle %s] ranks: %zu values compared\n", test_case.name.c_str(), compared);
  // Each comparison uses the records of the runs made for it.
  for (const int size : {1, 2, 4}) fs::remove(path(size));
}

}  // namespace

std::string_view stageName(Stage stage) {
  switch (stage) {
    case Stage::kDirect: return "direct";
    case Stage::kRegrid: return "regrid";
    case Stage::kRestart: return "restart";
    case Stage::kRetry: return "retry";
    case Stage::kReadback: return "readback";
    case Stage::kRanks: return "ranks";
    case Stage::kRefusal: return "refusal";
  }
  return "unknown";
}

void requireSameRecords(const Record& expected, const Record& actual, const Tolerances& tolerances,
                        const std::string& label) {
  std::ostringstream differences;
  differences.precision(17);
  std::size_t count = 0;
  std::map<std::string, std::size_t> by_field;
  const auto report = [&](const Key& key, const std::string& what) {
    ++by_field[key.first];
    if (++count <= 8U) differences << "\n  " << key.first << " [" << key.second << "] " << what;
  };
  const auto exact = [&](const std::string& field) {
    return expected.contains({k_exact_marker, field}) || actual.contains({k_exact_marker, field});
  };
  for (const auto& [key, value] : expected) {
    if (key.first == k_exact_marker) continue;
    const auto it = actual.find(key);
    if (it == actual.end()) {
      report(key, "is missing");
      continue;
    }
    const Tolerance tolerance = exact(key.first) ? Tolerance{} : tolerances.of(key.first);
    const double other = it->second;
    const double bound =
        tolerance.absolute + tolerance.relative * std::max(std::abs(value), std::abs(other));
    if (!(value == other || std::abs(value - other) <= bound)) {
      std::ostringstream what;
      what.precision(17);
      what << "expected " << value << " got " << other << " allowed " << bound;
      report(key, what.str());
    }
  }
  for (const auto& entry : actual) {
    if (entry.first.first != k_exact_marker && !expected.contains(entry.first)) report(entry.first, "is extra");
  }
  require(!expected.empty(), label + ": nothing to compare");
  std::string fields;
  for (const auto& [field, n] : by_field) fields += " " + field + "(" + std::to_string(n) + ")";
  require(count == 0U,
          label + ": " + std::to_string(count) + " differences" + differences.str() + "\n  by field:" + fields);
}

int runLifecycle(const LifecycleCase& test_case, int argc, char** argv) {
  MPI_Init(&argc, &argv);
  World world;
  MPI_Comm_rank(MPI_COMM_WORLD, &world.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world.size);
  try {
    require(argc > 1, "usage: <exe> <work dir> [compare]");
    const fs::path work = fs::absolute(argv[1]);
    if (argc > 2 && std::string_view(argv[2]) == "compare") {
      compareRankCounts(test_case, work, stamp(test_case, argv[0]));
    } else {
      Lifecycle(test_case, work, world, stamp(test_case, argv[0])).runAll();
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] %s\n", world.rank, error.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  MPI_Finalize();
  return 0;
}

}  // namespace cosmosim::test_support::lifecycle
