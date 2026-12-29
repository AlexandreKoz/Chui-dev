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

#include "cosmosim/mhd/mhd_runtime_adapter.hpp"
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

// Twelve digits: the same place computed from another patch decomposition can
// differ in the last bit.
std::string point(double x, double y, double z) {
  char buffer[80];
  std::snprintf(buffer, sizeof(buffer), "%.12g,%.12g,%.12g", x, y, z);
  return buffer;
}

std::string cellEntity(const co::SimulationState& state, std::size_t row) {
  return point(state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
               state.cells.center_z_comoving[row]);
}

std::string patchEntity(const co::SimulationState& state, std::size_t p) {
  return "L" + std::to_string(state.patches.level[p]) + "," +
      point(state.patches.origin_x_comoving[p], state.patches.origin_y_comoving[p],
            state.patches.origin_z_comoving[p]);
}

void put(Record& record, const std::string& field, const std::string& entity, double value) {
  require(record.emplace(Key{field, entity}, value).second, "duplicate entity " + field + " " + entity);
}

void putShared(Record& record, const std::string& field, const std::string& entity, double value) {
  const auto [it, added] = record.emplace(Key{field, entity}, value);
  require(added || std::abs(it->second - value) <= 1.0e-12 * std::max(std::abs(it->second), std::abs(value)),
          "patches disagree on " + field + " " + entity);
}

// Gas is compared through its cells; the particle rows that mirror gas are not
// written to snapshots.
struct EntityView {
  const co::SimulationState& state;
  bool skip_gas_particles = false;
};

EntityView withoutGasParticles(const co::SimulationState& state) { return {state, true}; }

// Particles and gas cells of one state.
void recordEntities(const EntityView& view, Record& record) {
  const co::SimulationState& state = view.state;
  for (std::size_t p = 0; p < state.particles.size(); ++p) {
    if (view.skip_gas_particles &&
        state.particleSpeciesTag(p) == static_cast<std::uint32_t>(co::ParticleSpecies::kGas)) {
      continue;
    }
    const std::string id = std::to_string(state.particle_sidecar.particle_id[p]);
    put(record, "particle.position_x", id, state.particles.position_x_comoving[p]);
    put(record, "particle.position_y", id, state.particles.position_y_comoving[p]);
    put(record, "particle.position_z", id, state.particles.position_z_comoving[p]);
    put(record, "particle.velocity_x", id, state.particles.velocity_x_peculiar[p]);
    put(record, "particle.velocity_y", id, state.particles.velocity_y_peculiar[p]);
    put(record, "particle.velocity_z", id, state.particles.velocity_z_peculiar[p]);
    put(record, "particle.mass", id, state.particles.mass_code[p]);
  }
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    const std::string at = cellEntity(state, row);
    put(record, "cell.gas_cell_id", at, static_cast<double>(state.gas_cells.gas_cell_id[row]));
    put(record, "cell.mass", at, state.cells.mass_code[row]);
    put(record, "cell.density", at, state.gas_cells.density_code[row]);
    put(record, "cell.pressure", at, state.gas_cells.pressure_code[row]);
    put(record, "cell.internal_energy", at, state.gas_cells.internal_energy_code[row]);
    put(record, "cell.velocity_x", at, state.gas_cells.velocity_x_peculiar[row]);
    put(record, "cell.velocity_y", at, state.gas_cells.velocity_y_peculiar[row]);
    put(record, "cell.velocity_z", at, state.gas_cells.velocity_z_peculiar[row]);
    put(record, "cell.metal_mass", at, state.gas_cells.metal_mass_code[row]);
    if (state.patches.size() > 0U) {
      put(record, "cell.level", at, static_cast<double>(state.patches.level[state.cells.patch_index[row]]));
    }
  }
}

// Everything the checkpoint holds that the harness compares.
Record localRecord(const LifecycleCase& test_case, const cosmosim::io::RestartReadResult& checkpoint,
                   const World& world) {
  const co::SimulationState& state = checkpoint.state;
  Record record;
  recordEntities({state}, record);
  if (world.rank == 0) {
    put(record, "run.step_index", "run", static_cast<double>(checkpoint.integrator_state.step_index));
    put(record, "run.time", "run", checkpoint.integrator_state.current_time_code);
    put(record, "run.scale_factor", "run", checkpoint.integrator_state.current_scale_factor);
  }
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    const std::string at = patchEntity(state, p);
    put(record, "patch.patch_id", at, static_cast<double>(state.patches.patch_id[p]));
    put(record, "patch.level", at, static_cast<double>(state.patches.level[p]));
    put(record, "patch.cell_count", at, static_cast<double>(state.patches.cell_count[p]));
  }
  if (state.gas_composition.enabled()) {
    for (std::size_t row = 0; row < state.cells.size(); ++row) {
      const std::vector<double> lanes = state.gas_composition.packRow(row);
      for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
        put(record, "cell.composition_" + std::to_string(lane), cellEntity(state, row), lanes[lane]);
      }
    }
  }
  // A face is named by its axis, level and centre. Two patches that share a
  // face must hold the same flux.
  for (const co::MagneticFacePatchRecord& patch : state.magnetic_faces.patches) {
    std::size_t p = 0;
    while (p < state.patches.size() && state.patches.patch_id[p] != patch.patch_id) ++p;
    require(p < state.patches.size(), "magnetic faces without a patch");
    const mhd::MhdPatchGeometry geometry = mhd::magneticPatchGeometry(patch);
    const std::string level = "L" + std::to_string(state.patches.level[p]) + ",";
    const std::array<double, 3> origin{state.patches.origin_x_comoving[p], state.patches.origin_y_comoving[p],
                                       state.patches.origin_z_comoving[p]};
    const std::array<double, 3> width{geometry.dx_comoving, geometry.dy_comoving, geometry.dz_comoving};
    const std::array<std::size_t, 3> cells{geometry.nx, geometry.ny, geometry.nz};
    const auto lane = [&](std::size_t axis, const char* field, const auto& values, std::size_t offset) {
      std::array<std::size_t, 3> extent = cells;
      ++extent[axis];
      std::size_t index = offset;
      for (std::size_t k = 0; k < extent[2]; ++k) {
        for (std::size_t j = 0; j < extent[1]; ++j) {
          for (std::size_t i = 0; i < extent[0]; ++i, ++index) {
            const std::array<std::size_t, 3> at{i, j, k};
            std::array<double, 3> centre{};
            for (std::size_t d = 0; d < 3U; ++d) {
              centre[d] = origin[d] + (static_cast<double>(at[d]) + (d == axis ? 0.0 : 0.5)) * width[d];
            }
            putShared(record, field, level + point(centre[0], centre[1], centre[2]), values[index]);
          }
        }
      }
    };
    lane(0U, "face.flux_x", state.magnetic_faces.face_flux_x_comoving, patch.flux_x_offset);
    lane(1U, "face.flux_y", state.magnetic_faces.face_flux_y_comoving, patch.flux_y_offset);
    lane(2U, "face.flux_z", state.magnetic_faces.face_flux_z_comoving, patch.flux_z_offset);
  }
  for (std::size_t s = 0; s < state.star_particles.size(); ++s) {
    const std::string id =
        std::to_string(state.particle_sidecar.particle_id[state.star_particles.particle_index[s]]);
    put(record, "star.birth_mass", id, state.star_particles.birth_mass_code[s]);
    put(record, "star.formation_scale_factor", id, state.star_particles.formation_scale_factor[s]);
    put(record, "star.metallicity", id, state.star_particles.metallicity_mass_fraction[s]);
  }
  const auto& forces = checkpoint.gravity_force_cache;
  if (forces.valid) {
    for (std::size_t i = 0; i < forces.particle_id.size() && i < forces.particle_accel_x_comoving.size(); ++i) {
      const std::string id = std::to_string(forces.particle_id[i]);
      put(record, "force.particle_x", id, forces.particle_accel_x_comoving[i]);
      put(record, "force.particle_y", id, forces.particle_accel_y_comoving[i]);
      put(record, "force.particle_z", id, forces.particle_accel_z_comoving[i]);
    }
    std::map<std::uint64_t, std::size_t> row_of_cell;
    for (std::size_t row = 0; row < state.cells.size(); ++row) row_of_cell.emplace(state.gas_cells.gas_cell_id[row], row);
    for (std::size_t i = 0; i < forces.gas_cell_id.size() && i < forces.cell_accel_x_comoving.size(); ++i) {
      const auto found = row_of_cell.find(forces.gas_cell_id[i]);
      require(found != row_of_cell.end(), "cached force for an unknown gas cell");
      const std::string id = cellEntity(state, found->second);
      put(record, "force.cell_x", id, forces.cell_accel_x_comoving[i]);
      put(record, "force.cell_y", id, forces.cell_accel_y_comoving[i]);
      put(record, "force.cell_z", id, forces.cell_accel_z_comoving[i]);
    }
  }
  // Module sidecars are compared by digest, rank by rank. The configuration
  // hash line names the run and is left out.
  for (const co::ModuleSidecarBlock* block : state.sidecars.blocksSortedByName()) {
    std::istringstream lines(
        std::string(reinterpret_cast<const char*>(block->payload.data()), block->payload.size()));
    std::string kept;
    for (std::string line; std::getline(lines, line);) {
      if (!line.starts_with("configuration_hash=")) kept += line + "\n";
    }
    put(record, "sidecar." + block->module_name, "rank" + std::to_string(world.rank),
        static_cast<double>(std::hash<std::string>{}(kept) >> 12U));
  }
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
    const std::string field = line.substr(0U, a);
    const std::string entity = line.substr(a + 1U, b - a - 1U);
    const double value = std::strtod(line.c_str() + b + 1U, nullptr);
    if (field.starts_with("face.")) {
      putShared(record, field, entity, value);
    } else {
      put(record, field, entity, value);
    }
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
  parseInto(all, record);
  return record;
}

Record without(const Record& record, const std::vector<std::string>& excluded, const std::string& prefix = {}) {
  Record kept;
  for (const auto& entry : record) {
    const std::string& field = entry.first.first;
    if (std::find(excluded.begin(), excluded.end(), field) != excluded.end()) continue;
    if (!prefix.empty() && field.starts_with(prefix)) continue;
    kept.insert(entry);
  }
  return kept;
}

// ----- runs -----

struct Run {
  wf::ReferenceWorkflowReport report;
  cosmosim::io::RestartReadResult checkpoint;
  std::optional<cosmosim::io::SnapshotReadResult> snapshot;
  Record global;
};

class Lifecycle {
 public:
  Lifecycle(const LifecycleCase& test_case, fs::path work, World world)
      : m_case(test_case), m_work(std::move(work)), m_world(world),
        m_root(m_work / ("np" + std::to_string(world.size))) {}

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
  Run execute(Stage stage, const std::string& label, wf::ReferenceWorkflowOptions options);
  void regrid(const Run& direct) const;
  void restart(const Run& direct);
  void retry();
  void readback(const Run& direct) const;
  void refusals();

  const LifecycleCase& m_case;
  fs::path m_work;
  World m_world;
  fs::path m_root;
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

Run Lifecycle::execute(Stage stage, const std::string& label, wf::ReferenceWorkflowOptions options) {
  say("run " + label);
  const fs::path directory = m_root / label;
  options.write_outputs = true;
  if (options.restart_state_override == nullptr && m_case.initial_state) {
    options.initial_state_override = &m_initial;
  }
  if (options.dt_time_code == 0.0) options.dt_time_code = m_case.dt_time_code;
  Run run;
  run.report = wf::ReferenceWorkflowRunner(*m_config).run(directory, options);
  MPI_Barrier(MPI_COMM_WORLD);
  require(!run.report.restart_path.empty(), label + ": no checkpoint was written");
  run.checkpoint = cosmosim::io::readRestartCheckpointHdf5(run.report.restart_path);
  const fs::path snapshot =
      fs::exists(run.report.snapshot_set_path) ? run.report.snapshot_set_path : run.report.snapshot_path;
  require(!snapshot.empty() && fs::exists(snapshot), label + ": no snapshot was written");
  run.snapshot = cosmosim::io::readCosmoSimScienceSnapshotHdf5(snapshot, m_config->config);
  if (m_case.damage_for_self_test) {
    m_case.damage_for_self_test(label, m_world.size, run.checkpoint, *run.snapshot);
  }
  run.global = gathered(localRecord(m_case, run.checkpoint, m_world), m_world);
  if (m_case.check) {
    m_case.check(StageView{.stage = stage, .label = label, .rank = m_world.rank, .world_size = m_world.size,
                           .config = *m_config, .report = run.report, .checkpoint = run.checkpoint,
                           .snapshot = &*run.snapshot, .output_directory = run.report.run_directory,
                           .global = run.global});
  }
  MPI_Barrier(MPI_COMM_WORLD);
  return run;
}

void Lifecycle::regrid(const Run& direct) const {
  std::map<int, std::size_t> patches_by_level;
  for (const auto& [key, value] : direct.global) {
    if (key.first == "patch.level") ++patches_by_level[static_cast<int>(value)];
  }
  std::string text = "regrid: patches by level";
  for (const auto& [level, count] : patches_by_level) {
    text += " L" + std::to_string(level) + "=" + std::to_string(count);
  }
  say(text);
  require(!patches_by_level.empty() && patches_by_level.rbegin()->first >= m_case.min_amr_level,
          "regrid: no patch reached level " + std::to_string(m_case.min_amr_level));
}

void Lifecycle::restart(const Run& direct) {
  require(m_case.restart_step > 0U && m_case.restart_step < m_case.steps, "restart_step must be inside the run");
  const Run opening = execute(Stage::kRestart, "restart_opening", {.max_steps_override = m_case.restart_step});
  const Run resumed = execute(Stage::kRestart, "restart_resumed",
                              {.restart_state_override = &opening.checkpoint,
                               .max_steps_override = m_case.steps - m_case.restart_step});
  requireSameRecords(direct.global, resumed.global, m_case.restart, "restart");
  say("restart: resumed run equals the direct run");
}

void Lifecycle::retry() {
  const std::uint64_t step = m_case.retry_step;
  require(step < m_case.steps, "retry_step must be inside the run");
  std::optional<Run> opening;
  if (step > 0U) opening = execute(Stage::kRetry, "retry_opening", {.max_steps_override = step});
  const Run nominal = execute(Stage::kRetry, "retry_nominal", {.max_steps_override = step + 1U});
  const double nominal_dt = nominal.checkpoint.integrator_state.dt_time_code;
  require(!m_case.retry_points.empty(), "no retry point");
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
    requireSameRecords(reference.global, retried.global, m_case.retry, "retry " + name);
    say("retry " + name + ": retried step equals a clean step at the accepted dt");
  }
}

// What the merged snapshot holds must equal the state at that step. Gas is
// written from the cells; the other species from the particles.
void Lifecycle::readback(const Run& direct) const {
  Record from_state;
  Record from_snapshot;
  recordEntities(withoutGasParticles(direct.checkpoint.state), from_state);
  from_state = gathered(from_state, m_world);
  recordEntities(withoutGasParticles(direct.snapshot->state), from_snapshot);
  const std::set<std::string> in_snapshot{
      "particle.position_x", "particle.position_y",  "particle.position_z", "particle.velocity_x",
      "particle.velocity_y", "particle.velocity_z",  "particle.mass",       "cell.gas_cell_id",
      "cell.mass",           "cell.density",         "cell.internal_energy"};
  const auto keep = [&in_snapshot](const Record& record) {
    Record kept;
    for (const auto& entry : record) {
      if (in_snapshot.contains(entry.first.first)) kept.insert(entry);
    }
    return kept;
  };
  requireSameRecords(keep(from_state), keep(from_snapshot), m_case.readback, "readback");
  say("readback: the snapshot read from disk equals the state (" + std::to_string(keep(from_state).size()) +
      " values)");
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
  require(!m_case.name.empty() && m_case.steps >= 2U, "the case needs a name and at least two steps");
  require(wanted(Stage::kDirect), "the direct run cannot be skipped");
  for (const auto& [stage, reason] : m_case.not_applicable) {
    require(!trimmed(reason).empty(), "not applicable needs a quoted reason: " + std::string(stageName(stage)));
    say("NOT APPLICABLE " + std::string(stageName(stage)) + ": " + reason);
  }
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
  if (!m_case.refusals.empty() && wanted(Stage::kRefusal)) refusals();
  if (wanted(Stage::kRanks) && m_world.rank == 0) {
    std::ofstream(m_root / "ranks.record", std::ios::binary) << serialize(direct.global);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  say("PASS");
}

void compareRankCounts(const LifecycleCase& test_case, const fs::path& work) {
  if (test_case.not_applicable.contains(Stage::kRanks)) {
    std::printf("NOT APPLICABLE ranks: %s\n", test_case.not_applicable.at(Stage::kRanks).c_str());
    return;
  }
  const auto load = [&](int size) {
    Record record;
    parseInto(readText(work / ("np" + std::to_string(size)) / "ranks.record"), record);
    return without(record, test_case.rank_dependent_fields, "sidecar.");
  };
  const Record one = load(1);
  for (const int size : {2, 4}) {
    requireSameRecords(one, load(size), test_case.ranks, "ranks 1 vs " + std::to_string(size));
    std::printf("[lifecycle %s] ranks: np=%d equals np=1 (%zu values)\n", test_case.name.c_str(), size, one.size());
  }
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
  const auto report = [&](const Key& key, const std::string& what) {
    if (++count <= 8U) differences << "\n  " << key.first << " [" << key.second << "] " << what;
  };
  for (const auto& [key, value] : expected) {
    const auto it = actual.find(key);
    if (it == actual.end()) {
      report(key, "is missing");
      continue;
    }
    const Tolerance tolerance = tolerances.of(key.first);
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
    if (!expected.contains(entry.first)) report(entry.first, "is extra");
  }
  require(!expected.empty(), label + ": nothing to compare");
  require(count == 0U, label + ": " + std::to_string(count) + " differences" + differences.str());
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
      compareRankCounts(test_case, work);
    } else {
      Lifecycle(test_case, work, world).runAll();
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
