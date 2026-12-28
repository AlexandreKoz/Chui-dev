// Order A1 (BAR-B01, MHD-C20-03): every surviving or new gas cell gets exactly
// its gravity kick across an automatic AMR regrid, on 1, 2 and 4 ranks, with and
// without MHD, and across a restart.
//
// Two root patches A = [0,L)^3 and B = [L,2L) live on ranks 0 and 1 (ranks 2 and
// 3 stay empty). B starts refined. With amr_regrid_interval_steps = 2 the run
// splits A at step 2 and merges B at step 4, so every stable gas_cell_id is
// replaced while the global cell count returns to its initial value.
//
// The check uses only checkpoints. Pressure forces are negligible and the
// prolongation is piecewise constant, so for each cell, matched by stable ID and
// geometry between the checkpoints of steps n and n+1:
//   v[n+1] = <v[n] + (dt/2) a[n]> + (dt/2) a[n+1]
// where <> is the mass-weighted mean over the step-n cells that the step-(n+1)
// cell came from. A missed, doubled or misassigned kick breaks the balance.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_patch_indexing.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/mpi_test_workspace.hpp"
#include "../support/multirank_snapshot_layout.hpp"
#include "../support/test_require.hpp"

namespace {

namespace co = cosmosim::core;
constexpr double L = 0.001;
// Small enough that momentum advection stays far below the kick-balance bound.
constexpr double k_dt = 1.0e-10;
// Regrid every third step: the first step may migrate patches, which drops the
// cached force that the balance needs, so the first checked transition is 2->3.
constexpr std::uint64_t k_interval = 3U;
constexpr std::uint64_t k_steps = 7U;
constexpr std::size_t k_first_checked = 1U;  // history index of step 2
// Cells per patch edge: the MHD reconstruction and the distributed AMR ghost
// exchange both need patches at least this deep.
// Magnetized patches also have to fit the MHD per-cell memory limit, which
// small patches exceed through their ghost zones.
std::uint16_t g_n = 4U;
std::uint32_t cellsPerPatch() { return std::uint32_t{g_n} * g_n * g_n; }

// Root patches in a row along x: "merge" has A and refined B, "split" has four
// coarse patches so the initial decomposition spreads them over ranks.
constexpr std::uint32_t k_split_roots = 4U;

std::string configText(const std::string& name, int world_size, bool mhd) {
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[cosmology]\nbox_size_x = 0.004\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
       "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.00000001\nmax_global_steps = 7\n"
       "hierarchical_max_rung = 0\n"
    // The magnetized case needs large patches, so give it a fine mesh: that
    // shortens the tree force range and keeps the run time reasonable.
    << (mhd ? "treepm_pm_grid_nx = 128\ntreepm_pm_grid_ny = 32\ntreepm_pm_grid_nz = 32\n"
              // Force accuracy does not enter the kick balance.
              "treepm_asmth_cells = 0.5\ntreepm_rcut_cells = 1.5\n"
            : "treepm_pm_grid_nx = 4\ntreepm_pm_grid_ny = 4\ntreepm_pm_grid_nz = 4\n")
    << "treepm_enable_window_deconvolution = false\n"
       "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
       "gravity_softening = " << (mhd ? "0.000002" : "0.00001") << " kpc\namr_regrid_mode = automatic\namr_regrid_interval_steps = 3\n"
       "amr_max_level = 1\namr_refine_jeans_cells = 0\namr_refine_cell_mass_code = "
    << 3.0e7 / cellsPerPatch() << "\n"
       "amr_derefine_hysteresis = 0.01\n";
  if (mhd) s << "global_step_max_retries = 1\n";
  s << "\n[physics]\nenable_star_formation = false\nenable_stellar_evolution = false\nenable_feedback = false\n"
       "enable_black_hole_agn = false\nenable_tracers = false\nenable_cooling = false\n";
  if (mhd) {
    // A uniform field exerts no force, so the kick balance stays the same.
    s << "\n[mhd]\nenabled = true\nreconstruction = plm_mc\n\n[mhd_performance]\nactive_batch_target_patches = 1\n\n[mhd_io]\ninitial_field_seed = uniform\n"
         "initial_field_uniform_b_x_comoving = 0.125\n";
  }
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

constexpr std::uint64_t k_reserved_id = 0x8000000000000001ULL;

// Gas is numbered before dark matter (the usual GADGET order): a particle just
// above the highest cell ID must not be reused by a regrid. The second particle
// sits in the reserved upper half used by stars and black holes formed in a run,
// which must not move the start of the new cell IDs. Both live away from A, on
// the last owning rank, and are too light to affect the kick balance.
void addDarkMatter(co::SimulationState& state, int world_size) {
  std::uint64_t max_cell = 0U;
  for (const std::uint64_t id : state.gas_cells.gas_cell_id) max_cell = std::max(max_cell, id);
  state.resizeParticles(2U);
  const std::array<std::uint64_t, 2> ids{max_cell + 10U, k_reserved_id};
  for (std::size_t i = 0; i < ids.size(); ++i) {
    state.particles.position_x_comoving[i] = 1.25 * L + 0.5 * L * static_cast<double>(i);
    state.particles.position_y_comoving[i] = 0.5 * L;
    state.particles.position_z_comoving[i] = 0.5 * L;
    state.particles.mass_code[i] = 1.0e-6;
    state.particle_sidecar.particle_id[i] = ids[i];
    state.particle_sidecar.sfc_key[i] = ids[i];
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(co::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[i] = world_size > 1 ? 1U : 0U;
  }
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kDarkMatter)] = 2;
  state.rebuildSpeciesIndex();
}

void refineB(co::SimulationState& state) {
  co::MemoryGovernor governor;
  governor.setBaselineOwnedBytes(co::memoryReportBaselineOwnedBytes(co::collectSimulationMemoryReport(state)));
  cosmosim::amr::ProductionAmrHydroOptions options;
  options.regrid_memory_governor = &governor;
  (void)cosmosim::amr::refineProductionPatchInSimulationState(
      state, cosmosim::amr::patchDescriptorFromStateRow(state, 1U), options);
}

// Every rank builds the same global state; the workflow keeps the rows it owns.
co::SimulationState makeState(int world_size, bool b_refined) {
  co::SimulationState state;
  const std::uint32_t roots = b_refined ? 2U : k_split_roots;
  state.resizeCells(roots * cellsPerPatch());
  state.resizePatches(roots);
  std::vector<co::GasCellIdentityRecord> ids;
  const double dx = L / g_n;
  for (std::uint32_t k = 0; k < roots; ++k) {
    const std::uint32_t owner = world_size > 1 && k > 0U ? 1U : 0U;
    const double density = k == 0U ? 8.0e16 : 1.0e15;
    state.patches.patch_id[k] = 9101U + k;
    state.patches.first_cell[k] = k * cellsPerPatch();
    state.patches.cell_count[k] = cellsPerPatch();
    state.patches.owning_rank[k] = owner;
    state.patches.origin_x_comoving[k] = k * L;
    state.patches.extent_x_comoving[k] = L;
    state.patches.extent_y_comoving[k] = L;
    state.patches.extent_z_comoving[k] = L;
    state.patches.cell_dim_x[k] = g_n;
    state.patches.cell_dim_y[k] = g_n;
    state.patches.cell_dim_z[k] = g_n;
    for (std::uint32_t c = 0; c < cellsPerPatch(); ++c) {
      const std::uint32_t row = k * cellsPerPatch() + c;
      const double x = k * L + (c % g_n + 0.5) * dx;
      const double y = ((c / g_n) % g_n + 0.5) * dx;
      const double z = (c / (std::uint32_t{g_n} * g_n) + 0.5) * dx;
      const double mass = density * dx * dx * dx;
      state.cells.center_x_comoving[row] = x;
      state.cells.center_y_comoving[row] = y;
      state.cells.center_z_comoving[row] = z;
      state.cells.mass_code[row] = mass;
      state.cells.patch_index[row] = k;
      state.gas_cells.gas_cell_id[row] = 9301U + row;
      state.gas_cells.density_code[row] = density;
      state.gas_cells.pressure_code[row] = 1.0e3;
      state.gas_cells.internal_energy_code[row] = 1.0e-3;
      state.gas_cells.temperature_code[row] = 100.0;
      state.gas_cells.sound_speed_code[row] = 1.0e-3;
      ids.push_back({.gas_cell_id = 9301U + row, .parent_particle_id = std::nullopt,
                     .owning_patch_id = 9101U + k, .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));

  if (b_refined) refineB(state);
  addDarkMatter(state, world_size);
  return state;
}

struct Cell {
  std::uint64_t id = 0;
  std::uint64_t rank = 0;
  std::array<double, 3> center{};
  double width = 0.0;
  double mass = 0.0;
  std::array<double, 3> velocity{};
  std::array<double, 3> accel{};
};
static_assert(sizeof(Cell) == 13U * sizeof(double));

// The global leaf cells of one checkpoint, with the cached force matched by ID.
std::vector<Cell> gather(const cosmosim::io::RestartReadResult& restart, int rank, int world_size) {
  const co::SimulationState& s = restart.state;
  const auto& cache = restart.gravity_force_cache;
  CHUI_REQUIRE(restart.gas_cell_scheduler_state.bin_index.size() == s.cells.size());
  std::map<std::uint64_t, std::size_t> cache_row;
  for (std::size_t i = 0; i < cache.gas_cell_id.size(); ++i) cache_row.emplace(cache.gas_cell_id[i], i);

  std::vector<Cell> local;
  for (std::size_t p = 0; p < s.patches.size(); ++p) {
    if (s.patches.owning_rank[p] != static_cast<std::uint32_t>(rank)) continue;
    for (std::uint32_t c = 0; c < s.patches.cell_count[p]; ++c) {
      const std::uint32_t row = s.patches.first_cell[p] + c;
      const std::uint64_t id = s.gas_cells.gas_cell_id.at(row);
      const auto it = cache_row.find(id);
      std::array<double, 3> accel{};  // zero: no cached force (see kickResidual)
      if (cache.valid) {
        CHUI_REQUIRE(it != cache_row.end());
        const std::size_t a = it->second;
        accel = {cache.cell_accel_x_comoving.at(a), cache.cell_accel_y_comoving.at(a),
                 cache.cell_accel_z_comoving.at(a)};
      }
      local.push_back(Cell{
          .id = id,
          .rank = static_cast<std::uint64_t>(rank),
          .center = {s.cells.center_x_comoving[row], s.cells.center_y_comoving[row], s.cells.center_z_comoving[row]},
          .width = s.patches.extent_x_comoving[p] / s.patches.cell_dim_x[p],
          .mass = s.cells.mass_code[row],
          .velocity = {s.gas_cells.velocity_x_peculiar[row], s.gas_cells.velocity_y_peculiar[row],
                       s.gas_cells.velocity_z_peculiar[row]},
          .accel = accel});
    }
  }

  const int local_bytes = static_cast<int>(local.size() * sizeof(Cell));
  std::vector<int> counts(static_cast<std::size_t>(world_size), 0);
  std::vector<int> offsets(static_cast<std::size_t>(world_size), 0);
  MPI_Allgather(&local_bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int total = 0;
  for (int r = 0; r < world_size; ++r) {
    offsets[static_cast<std::size_t>(r)] = total;
    total += counts[static_cast<std::size_t>(r)];
  }
  std::vector<Cell> global(static_cast<std::size_t>(total) / sizeof(Cell));
  MPI_Allgatherv(local.data(), local_bytes, MPI_BYTE, global.data(), counts.data(), offsets.data(), MPI_BYTE,
                 MPI_COMM_WORLD);
  std::sort(global.begin(), global.end(), [](const Cell& l, const Cell& r) { return l.id < r.id; });
  for (std::size_t i = 1; i < global.size(); ++i) CHUI_REQUIRE(global[i - 1U].id != global[i].id);
  return global;
}

std::set<std::uint64_t> idsOf(const std::vector<Cell>& cells) {
  std::set<std::uint64_t> ids;
  for (const Cell& cell : cells) ids.insert(cell.id);
  return ids;
}

// No particle ID may be reused by a gas cell, on any rank.
void requireDisjointParticleIds(const co::SimulationState& s, const std::vector<Cell>& cells, int world_size) {
  const auto& local = s.particle_sidecar.particle_id;
  const int local_count = static_cast<int>(local.size());
  std::vector<int> counts(static_cast<std::size_t>(world_size), 0);
  std::vector<int> offsets(static_cast<std::size_t>(world_size), 0);
  MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int total = 0;
  for (int r = 0; r < world_size; ++r) {
    offsets[static_cast<std::size_t>(r)] = total;
    total += counts[static_cast<std::size_t>(r)];
  }
  CHUI_REQUIRE(total == 2);
  std::vector<std::uint64_t> particles(static_cast<std::size_t>(total));
  MPI_Allgatherv(local.data(), local_count, MPI_UINT64_T, particles.data(), counts.data(), offsets.data(),
                 MPI_UINT64_T, MPI_COMM_WORLD);
  const std::set<std::uint64_t> cell_ids = idsOf(cells);
  for (const std::uint64_t id : particles) CHUI_REQUIRE(!cell_ids.contains(id));
  for (const std::uint64_t id : cell_ids) CHUI_REQUIRE(id < k_reserved_id);
}

// Leaf cells looked up by geometry, so that the checks stay near linear in the
// cell count (the magnetized case has several hundred thousand cells).
using CellKey = std::array<long long, 4>;

CellKey keyOf(const std::array<double, 3>& point, double width) {
  return {std::llround(std::log2(width / L) * 1.0e3),
          static_cast<long long>(std::floor(point[0] / width)), static_cast<long long>(std::floor(point[1] / width)),
          static_cast<long long>(std::floor(point[2] / width))};
}

std::map<CellKey, const Cell*> indexByPosition(const std::vector<Cell>& cells) {
  std::map<CellKey, const Cell*> index;
  for (const Cell& cell : cells) CHUI_REQUIRE(index.emplace(keyOf(cell.center, cell.width), &cell).second);
  return index;
}

// The cells of the earlier step that `cell` came from: the same region, its
// coarser parent, or its eight finer children.
std::vector<const Cell*> sourcesOf(const std::map<CellKey, const Cell*>& before, const Cell& cell) {
  for (const double width : {cell.width, 2.0 * cell.width}) {
    const auto it = before.find(keyOf(cell.center, width));
    if (it != before.end()) return {it->second};
  }
  std::vector<const Cell*> children;
  for (int child = 0; child < 8; ++child) {
    std::array<double, 3> center = cell.center;
    for (int d = 0; d < 3; ++d) center[d] += ((child >> d) & 1 ? 0.25 : -0.25) * cell.width;
    const auto it = before.find(keyOf(center, 0.5 * cell.width));
    CHUI_REQUIRE(it != before.end());
    children.push_back(it->second);
  }
  return children;
}

double norm(const std::array<double, 3>& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// Returns the largest kick-balance residual relative to one half kick.
double kickResidual(const std::vector<Cell>& before, const std::vector<Cell>& after) {
  const double h = 0.5 * k_dt;
  double worst = 0.0;
  const std::map<CellKey, const Cell*> index = indexByPosition(before);
  for (const Cell& cell : after) {
    std::array<double, 3> momentum{};
    double weight = 0.0;
    for (const Cell* source_cell : sourcesOf(index, cell)) {
      const Cell& source = *source_cell;
      CHUI_REQUIRE(norm(source.accel) > 0.0);
      for (std::size_t d = 0; d < 3U; ++d) momentum[d] += source.mass * (source.velocity[d] + h * source.accel[d]);
      weight += source.mass;
    }
    CHUI_REQUIRE(weight > 0.0);
    std::array<double, 3> error{};
    for (std::size_t d = 0; d < 3U; ++d) {
      error[d] = cell.velocity[d] - (momentum[d] / weight + h * cell.accel[d]);
    }
    CHUI_REQUIRE(norm(cell.accel) > 0.0);
    worst = std::max(worst, norm(error) / (h * norm(cell.accel)));
  }
  return worst;
}

// Largest difference in velocity between cells of two runs, matched by position,
// relative to the largest speed.
double velocityDifference(const std::vector<Cell>& a, const std::vector<Cell>& b) {
  CHUI_REQUIRE(a.size() == b.size());
  double scale = 0.0;
  double worst = 0.0;
  const std::map<CellKey, const Cell*> index = indexByPosition(b);
  for (const Cell& cell : a) {
    const auto found = index.find(keyOf(cell.center, cell.width));
    CHUI_REQUIRE(found != index.end());
    const Cell* match = found->second;
    scale = std::max(scale, norm(cell.velocity));
    worst = std::max(worst, norm({cell.velocity[0] - match->velocity[0], cell.velocity[1] - match->velocity[1],
                                  cell.velocity[2] - match->velocity[2]}));
  }
  CHUI_REQUIRE(scale > 0.0);
  return worst / scale;
}

void writeReference(const std::filesystem::path& path, const std::vector<Cell>& cells) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(cells.data()), static_cast<std::streamsize>(cells.size() * sizeof(Cell)));
  CHUI_REQUIRE(out.good());
}

std::vector<Cell> readReference(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  CHUI_REQUIRE(in.good());
  std::vector<Cell> cells(static_cast<std::size_t>(in.tellg()) / sizeof(Cell));
  in.seekg(0);
  in.read(reinterpret_cast<char*>(cells.data()), static_cast<std::streamsize>(cells.size() * sizeof(Cell)));
  return cells;
}

// The checkpoint of another step of the same run: the same file name with the
// zero-padded step number after "restart_" replaced.
std::filesystem::path checkpointPath(const std::filesystem::path& last, std::uint64_t step) {
  std::string name = last.filename().string();
  const std::size_t begin = name.find('_') + 1U;
  const std::size_t end = name.find_first_not_of("0123456789", begin);
  std::string digits = std::to_string(step);
  CHUI_REQUIRE(begin > 0U && end != std::string::npos && digits.size() <= end - begin);
  digits.insert(0U, end - begin - digits.size(), '0');
  name.replace(begin, end - begin, digits);
  return last.parent_path() / name;
}

void runCase(bool mhd, bool b_refined, int rank, int world_size, const std::filesystem::path& root,
             const std::filesystem::path& reference_dir) {
  const std::string name = std::string(mhd ? "mhd" : "gas") + (b_refined ? "_merge" : "_split");
  const auto frozen = co::loadFrozenConfigFromString(configText(name, world_size, mhd), name);
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const co::SimulationState initial = makeState(world_size, b_refined);

  // One uninterrupted run; it leaves a checkpoint for every step.
  const auto report = runner.run(root / name, cosmosim::workflows::ReferenceWorkflowOptions{
      .dt_time_code = k_dt, .write_outputs = true, .initial_state_override = &initial,
      .max_steps_override = k_steps});
  std::vector<std::vector<Cell>> history;
  cosmosim::io::RestartReadResult after_refine;
  for (std::uint64_t step = 1U; step <= k_steps; ++step) {
    auto restart = cosmosim::io::readRestartCheckpointHdf5(checkpointPath(report.restart_path, step));
    CHUI_REQUIRE(restart.integrator_state.step_index == step);
    history.push_back(gather(restart, rank, world_size));
    requireDisjointParticleIds(restart.state, history.back(), world_size);
    if (step == k_interval) after_refine = std::move(restart);
  }

  // "merge": 9 patches, A splits at step 3 (16), B merges at step 6 (9), so
  // every ID is replaced. "split": only A splits (4 -> 11).
  const std::size_t before = b_refined ? 9U : k_split_roots;
  const std::size_t split = b_refined ? 16U : k_split_roots + 7U;
  const std::size_t after = b_refined ? 9U : split;
  for (std::size_t i = 0; i < history.size(); ++i) {
    const std::uint64_t step = i + 1U;
    const std::size_t patches = step < k_interval ? before : (step < 2U * k_interval ? split : after);
    CHUI_REQUIRE(history[i].size() == patches * cellsPerPatch());
  }
  if (b_refined) {
    const std::set<std::uint64_t> last = idsOf(history.back());
    for (const std::uint64_t id : idsOf(history.front())) CHUI_REQUIRE(!last.contains(id));
  }
  std::map<std::uint64_t, std::size_t> per_rank;
  for (const Cell& cell : history[k_interval - 1U]) ++per_rank[cell.rank];
  if (rank == 0) {
    for (const auto& [owner, count] : per_rank) {
      std::printf("%s np=%d rank %llu holds %zu cells\n", name.c_str(), world_size,
                  static_cast<unsigned long long>(owner), count);
    }
    std::fflush(stdout);
  }
  // "split" keeps coarse gas next to fine A across a rank boundary. In "merge" a
  // split octet family is brought together on one rank, leaving others empty.
  if (!b_refined && world_size > 1) CHUI_REQUIRE(per_rank.size() > 1U);

  for (std::size_t n = k_first_checked; n + 1U < history.size(); ++n) {
    const double residual = kickResidual(history[n], history[n + 1U]);
    if (rank == 0) std::printf("%s np=%d step %zu->%zu kick residual %.3e\n", name.c_str(), world_size, n + 1U,
                               n + 2U, residual);
    std::fflush(stdout);
    CHUI_REQUIRE(residual < 1.0e-4);
  }

  // A regrid's new cells get IDs above every ID that was live before it, so a
  // retired ID is not issued again.
  for (std::size_t i = 1; i < history.size(); ++i) {
    const std::set<std::uint64_t> previous = idsOf(history[i - 1U]);
    const std::set<std::uint64_t> current = idsOf(history[i]);
    for (const std::uint64_t id : current) CHUI_REQUIRE(previous.contains(id) || id > *previous.rbegin());
  }

  // Resume from the checkpoint written right after the split. A magnetized step
  // is slow, so that case resumes for one step only.
  const std::uint64_t resume_steps = mhd ? 1U : k_steps - k_interval;
  const auto resumed_report = runner.run(root / (name + "resumed"), cosmosim::workflows::ReferenceWorkflowOptions{
      .dt_time_code = k_dt, .write_outputs = true, .restart_state_override = &after_refine,
      .max_steps_override = resume_steps});
  const auto resumed = gather(cosmosim::io::readRestartCheckpointHdf5(resumed_report.restart_path), rank, world_size);
  const std::vector<Cell>& uninterrupted = history.at(k_interval + resume_steps - 1U);
  CHUI_REQUIRE(idsOf(resumed) == idsOf(uninterrupted));
  const double restart_difference = velocityDifference(uninterrupted, resumed);
  if (rank == 0) std::printf("%s np=%d restart difference %.3e\n", name.c_str(), world_size, restart_difference);
  CHUI_REQUIRE(restart_difference < 1.0e-12);

  const std::filesystem::path reference = reference_dir / (name + ".bin");
  if (world_size == 1) {
    writeReference(reference, history.back());
  } else {
    const double rank_difference = velocityDifference(readReference(reference), history.back());
    if (rank == 0) std::printf("%s np=%d difference from one rank %.3e\n", name.c_str(), world_size, rank_difference);
    CHUI_REQUIRE(rank_difference < 1.0e-8);
  }
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  try {
    // argv[1]: "gas" or "mhd".
    const bool mhd = argc > 1 && std::string(argv[1]) == "mhd";
    if (mhd) g_n = 36U;
    {
      const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("amr_regrid_kick_mpi");
      // Magnetized patches are large (see g_n), so only "merge", which both
      // splits and merges, is run with MHD.
      for (const bool b_refined : {false, true}) {
        if (mhd && !b_refined) continue;
        runCase(mhd, b_refined, rank, world_size, workspace.root(), "integration_outputs/amr_regrid_kick_reference");
      }
      MPI_Barrier(MPI_COMM_WORLD);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] %s\n", rank, error.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  MPI_Finalize();
  return 0;
}
