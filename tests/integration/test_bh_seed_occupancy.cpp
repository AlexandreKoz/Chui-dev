// Order A31: a halo is seeded once. Halos are friends-of-friends groups of the
// dark matter; a halo that holds a black hole, or half of the core particles
// remembered for an earlier seed, is not seeded again. Every case runs on the
// given rank count and on one rank, and the registry must be the same.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/black_hole/bh_seed_provider.hpp"
#include "cosmosim/physics/star_formation.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "workflows/internal/rt_bh_agn_bridge.hpp"

namespace {

namespace core = cosmosim::core;
namespace par = cosmosim::parallel;
namespace phys = cosmosim::physics;

constexpr int k_n = 8;
constexpr double k_box = 8.0;

int g_failures = 0;
void require(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failures;
    std::cerr << "FAILED: " << what << "\n";
  }
}

struct Particle {
  std::uint64_t id;
  std::array<double, 3> x;
  bool star = false;  // a 5e10 star; dark matter particles are 2e6
};

// 40 dark matter particles on a 5 x 4 x 2 lattice (spacing 0.2) around `centre`:
// wide enough that gas cell centres lie inside it.
std::vector<Particle> clump(std::uint64_t first_id, std::array<double, 3> centre) {
  std::vector<Particle> out;
  for (std::uint64_t i = 0; i < 40U; ++i) {
    out.push_back({first_id + i,
                   {centre[0] - 0.4 + 0.2 * static_cast<double>(i % 5),
                    centre[1] - 0.3 + 0.2 * static_cast<double>((i / 5) % 4),
                    centre[2] - 0.1 + 0.2 * static_cast<double>(i / 20)}});
  }
  return out;
}

std::vector<Particle> join(std::vector<Particle> a, const std::vector<Particle>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// The part of a uniform gas box and of the dark matter in this rank's x slab.
// `shift` rotates the slabs between ranks, as a redistribution would.
core::SimulationState makeState(const std::vector<Particle>& dark, int rank, int size, int shift = 0) {
  core::SimulationState s;
  const double dx = k_box / k_n;
  const int slab = (rank + shift) % size;
  const int nx = k_n / size;
  const std::size_t cells = static_cast<std::size_t>(nx) * k_n * k_n;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U + static_cast<std::uint64_t>(slab);
  s.patches.cell_count[0] = static_cast<std::uint32_t>(cells);
  s.patches.origin_x_comoving[0] = slab * nx * dx;
  s.patches.extent_x_comoving[0] = nx * dx;
  s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = k_box;
  s.patches.cell_dim_x[0] = static_cast<std::uint32_t>(nx);
  s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = k_n;
  s.patches.owning_rank[0] = static_cast<std::uint32_t>(rank);
  s.resizeCells(cells);
  std::vector<core::GasCellIdentityRecord> ids(cells);
  std::size_t r = 0;
  for (int k = 0; k < k_n; ++k) {
    for (int j = 0; j < k_n; ++j) {
      for (int i = slab * nx; i < (slab + 1) * nx; ++i, ++r) {
        const auto id = static_cast<std::uint64_t>(1 + i + k_n * (j + k_n * k));
        s.cells.center_x_comoving[r] = (i + 0.5) * dx;
        s.cells.center_y_comoving[r] = (j + 0.5) * dx;
        s.cells.center_z_comoving[r] = (k + 0.5) * dx;
        const double mass = 1.0e7 * (1.0 + 1.0e-4 * static_cast<double>(id));
        s.cells.mass_code[r] = mass;
        s.cells.patch_index[r] = 0U;
        s.gas_cells.density_code[r] = mass / (dx * dx * dx);
        s.gas_cells.internal_energy_code[r] = 1.0e4;
        s.gas_cells.temperature_code[r] = 1.0e6;
        s.gas_cells.sound_speed_code[r] = 1.0e2;
        s.gas_cells.gas_cell_id[r] = id;
        s.gas_cells.metal_mass_code[r] = 0.02 * mass;
        ids[r].gas_cell_id = id;
        ids[r].local_cell_row = static_cast<std::uint32_t>(r);
        ids[r].owning_patch_id = s.patches.patch_id[0];
      }
    }
  }
  s.gas_cell_identity.assign(std::move(ids));
  s.synchronizeGasCellIdentityCompatibilityMirrors();
  const phys::CompositionLayout layout = phys::CompositionLayout::make({});
  s.gas_composition.configure(layout.descriptor(), cells);
  for (std::size_t c = 0; c < cells; ++c) {
    const double m = s.cells.mass_code[c];
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kH), c, 0.74 * m);
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kHe), c, 0.24 * m);
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kO), c, 0.02 * m);
  }
  std::vector<Particle> mine;
  for (const Particle& p : dark) {
    if (std::min(size - 1, static_cast<int>(p.x[0] / (k_box / size))) == slab) mine.push_back(p);
  }
  s.resizeParticles(mine.size());
  for (std::size_t i = 0; i < mine.size(); ++i) {
    s.particles.position_x_comoving[i] = mine[i].x[0];
    s.particles.position_y_comoving[i] = mine[i].x[1];
    s.particles.position_z_comoving[i] = mine[i].x[2];
    s.particles.mass_code[i] = mine[i].star ? 5.0e10 : 2.0e6;
    s.particle_sidecar.particle_id[i] = mine[i].id;
    const auto species = mine[i].star ? core::ParticleSpecies::kStar : core::ParticleSpecies::kDarkMatter;
    s.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(species);
    s.particle_sidecar.owning_rank[i] = static_cast<std::uint32_t>(rank);
    ++s.species.count_by_species[static_cast<std::size_t>(species)];
    if (mine[i].star) {
      const std::size_t row = s.star_particles.size();
      s.star_particles.resize(row + 1U);
      s.star_particles.particle_index[row] = static_cast<std::uint32_t>(i);
    }
  }
  s.rebuildSpeciesIndex();
  return s;
}

core::SimulationConfig config(int ranks, double threshold, bool include_gas, bool include_stars = true) {
  const std::string text =
      "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n"
      "cosmology.box_size = 8.0 mpc\nnumerics.gravity_softening = 100.0 kpc\n"
      "physics.enable_black_hole_agn = true\nphysics.bh_engine_model = reference_v1\n"
      "physics.bh_supply_model = bondi\nphysics.agn_feedback_model = channels_v1\n"
      "physics.bh_kernel_radius_min_kpc_phys = 500.0\nphysics.bh_kernel_radius_max_kpc_phys = 1500.0\n"
      "physics.bh_kernel_target_gas_mass_code = 5.0e7\nphysics.bh_disk_viscous_time_years = 1.0e6\n"
      "physics.bh_enable_seeding = true\nphysics.bh_seed_model = halo_fof\nphysics.bh_seed_cadence_steps = 1\n"
      "physics.bh_seed_mass_code = 1.0e5\nanalysis.halo_fof_min_group_size = 16\n"
      "physics.bh_seed_halo_mass_threshold_code = " + std::to_string(threshold) + "\n" +
      "analysis.halo_include_gas = " + (include_gas ? "true" : "false") + "\n" +
      "analysis.halo_include_stars = " + (include_stars ? "true" : "false") + "\n" +
      "parallel.mpi_ranks_expected = " + std::to_string(ranks) + "\n";
  return core::loadFrozenConfigFromString(text, "a31_bridge").config;
}

// IDs equal to the birth keys: the same on every rank count.
class KeyIdRegistry final : public phys::ParticleIdPrecommit {
 public:
  bool fail_growth = false;
  std::vector<std::uint64_t> precommit(const core::SimulationState&, std::span<const std::uint64_t> keys) override {
    return {keys.begin(), keys.end()};
  }
  void preparePopulationGrowth(core::SimulationState&, std::size_t, core::ParticleSpecies) override {
    if (fail_growth) throw std::runtime_error("injected growth failure");
  }
};

struct Event {
  double threshold = 1.0e7;
  bool include_gas = true;
  bool include_stars = true;
  bool fail_growth = false;
  core::MemoryGovernor* governor = nullptr;
  std::string* refusal = nullptr;
};

std::uint64_t sum(const par::MpiContext& mpi, std::uint64_t value) {
  return mpi.worldSize() > 1 ? mpi.allreduceSumUint64(value) : value;
}

// New black holes over all ranks; -1 if the event was refused.
long seedingEvent(core::SimulationState& state, const par::MpiContext& mpi, std::uint64_t step, Event event = {}) {
  const core::SimulationConfig cfg = config(std::max(1, mpi.worldSize()), event.threshold, event.include_gas,
                                            event.include_stars);
  const core::UnitSystem units =
      core::makeUnitSystem(cfg.units.length_unit, cfg.units.mass_unit, cfg.units.velocity_unit);
  const double box = core::comovingMpcToCode(cfg, cfg.cosmology.box_size_mpc_comoving);
  cosmosim::workflows::internal::RtBhAgnSourceBridge bridge(cfg, units, mpi, {box, box, box}, true);
  bridge.setMemoryGovernor(event.governor);
  core::HierarchicalTimeBinScheduler scheduler(2);
  scheduler.reset(static_cast<std::uint32_t>(state.particles.size()), 0U, 0U);
  const std::vector<std::uint8_t> owned(state.cells.size(), 1U);
  KeyIdRegistry ids;
  ids.fail_growth = event.fail_growth;
  cosmosim::workflows::internal::RtBhAgnEpochInputs in;
  in.time_begin_code = 1.0e-3 * static_cast<double>(step - 1U);
  in.time_end_code = 1.0e-3 * static_cast<double>(step);
  in.physical_seconds = 1.0e-3 * units.timeSiPerCode();
  in.step_index = step;
  in.interval_index = step;
  in.owned_leaf_mask = owned;
  in.particle_scheduler = &scheduler;
  in.id_precommit = &ids;
  try {
    return static_cast<long>(sum(mpi, bridge.executeDiscreteEpoch(state, in).seeded));
  } catch (const std::exception& e) {
    if (event.refusal != nullptr) *event.refusal = e.what();
    else if (!event.fail_growth) std::cerr << "epoch failed: " << e.what() << "\n";
    return -1;
  }
}

std::vector<std::byte> registryBytes(const core::SimulationState& state) {
  const core::ModuleSidecarBlock* block = state.sidecars.find(phys::k_bh_seed_cores_module);
  return block == nullptr ? std::vector<std::byte>{} : block->payload;
}

// A later state of the same run: the particles moved, the registry kept, and no
// black hole near any halo.
core::SimulationState later(const core::SimulationState& before, const std::vector<Particle>& dark,
                            const par::MpiContext& mpi, int shift = 0) {
  core::SimulationState s = makeState(dark, mpi.worldRank(), std::max(1, mpi.worldSize()), shift);
  if (const auto* block = before.sidecars.find(phys::k_bh_seed_cores_module)) s.sidecars.upsert(*block);
  return s;
}

const std::array<double, 3> k_a{2.0, 2.0, 2.0};  // on a 2- and 4-rank slab face
const std::array<double, 3> k_b{6.0, 6.0, 6.0};  // another face

// The registry after every case, for the comparison between rank counts.
std::vector<std::byte> run(const par::MpiContext& mpi) {
  const int rank = mpi.worldRank();
  const int size = std::max(1, mpi.worldSize());
  const auto at = [&](const std::string& what) { return "ranks=" + std::to_string(size) + ": " + what; };
  const std::vector<Particle> one = clump(1000U, k_a);

  // The black hole leaves its halo's group.
  core::SimulationState state = makeState(one, rank, size);
  require(seedingEvent(state, mpi, 1U) == 1, at("the halo is seeded once"));
  const auto records = phys::bhSeedCoreRecords(state);
  require(records.size() == 1U && records[0].particle_ids.size() == 32U, at("one core of 32 particles"));
  for (std::size_t b = 0; b < state.black_holes.size(); ++b) {
    const std::uint32_t p = state.black_holes.particle_index[b];
    state.particles.position_x_comoving[p] = 4.5;
    state.particles.position_y_comoving[p] = 4.5;
    state.particles.position_z_comoving[p] = 0.5;
  }
  require(seedingEvent(state, mpi, 2U) == 0, at("a black hole that left does not free its halo"));
  if (records.size() != 1U) return {};
  const std::vector<std::byte> after_one = registryBytes(state);

  // Redistribution: the same halo on other ranks.
  core::SimulationState moved = later(state, one, mpi, 1);
  require(seedingEvent(moved, mpi, 3U) == 0, at("no second seed after the halo changes rank"));
  require(registryBytes(moved) == after_one, at("the registry survives redistribution unchanged"));

  // Fragmentation: the halo keeps 16 or 15 of its 32 core particles; the rest
  // fly off one by one.
  for (const std::size_t kept : {std::size_t{16U}, std::size_t{15U}}) {
    std::vector<Particle> torn = one;
    std::size_t gone = 0U;
    for (std::size_t c = kept; c < records[0].particle_ids.size(); ++c, ++gone) {
      Particle& p = torn.at(records[0].particle_ids[c] - 1000U);
      p.x = {0.5 + static_cast<double>(gone % 7U), 5.0 + 1.5 * static_cast<double>(gone / 7U % 2U),
             0.5 + 1.5 * static_cast<double>(gone / 14U)};
    }
    core::SimulationState s = later(state, torn, mpi);
    const long expected = kept >= 16U ? 0 : 1;
    require(seedingEvent(s, mpi, 4U) == expected,
            at("halo keeping " + std::to_string(kept) + " core particles seeds " + std::to_string(expected)));
  }

  // Two seeded halos merge, then separate again (a fly-by); a third never
  // seeded halo still gets its seed.
  const std::vector<Particle> other = clump(2000U, k_b);
  core::SimulationState pair = makeState(join(one, other), rank, size);
  require(seedingEvent(pair, mpi, 1U) == 2, at("two halos, two seeds"));
  core::SimulationState merged = later(pair, join(one, clump(2000U, {3.0, 2.0, 2.0})), mpi);
  require(seedingEvent(merged, mpi, 2U) == 0, at("no seed in the merger of two seeded halos"));
  core::SimulationState split = later(merged, join(one, other), mpi);
  require(seedingEvent(split, mpi, 3U) == 0, at("no seed after they separate"));
  core::SimulationState third = later(split, join(join(one, other), clump(3000U, {6.0, 2.0, 2.0})), mpi);
  require(seedingEvent(third, mpi, 4U) == 1, at("a new halo is still seeded"));

  // A refused event publishes nothing; the retried event seeds once.
  core::SimulationState retried = makeState(one, rank, size);
  Event refused;
  refused.fail_growth = true;
  require(seedingEvent(retried, mpi, 1U, refused) == -1, at("the event is refused"));
  require(registryBytes(retried).empty() && retried.black_holes.size() == 0U, at("nothing was published"));
  require(seedingEvent(retried, mpi, 1U) == 1, at("the retry seeds once"));
  require(registryBytes(retried) == after_one, at("the retried registry equals an undisturbed one"));

  // The halo finder's arrays are admitted before they are built: under a small
  // limit every rank refuses, naming them, and nothing is published.
  core::MemoryGovernor small_limit(core::MemoryGovernorPolicy{.hard_limit_bytes = 4096U});
  std::string refusal;
  Event starved;
  starved.governor = &small_limit;
  starved.refusal = &refusal;
  core::SimulationState refused_state = makeState(one, rank, size);
  require(seedingEvent(refused_state, mpi, 1U, starved) == -1, at("the halo finder is refused"));
  require(refusal.find("bh.seed.halo_fof") != std::string::npos, at("the refusal names the halo finder: " + refusal));
  require(registryBytes(refused_state).empty() && refused_state.black_holes.size() == 0U,
          at("nothing was published under the small limit"));
  require(small_limit.snapshot().committed_bytes == 0U, at("no reservation is left behind"));

  // So is the second set of particle tables that the seeding commit builds: a
  // limit that admits the finder and not that copy refuses on every rank, also
  // on ranks whose own copy would fit. Large module rows make the copy big;
  // the finder does not read them.
  core::SimulationState heavy_rows = makeState(one, rank, size);
  core::ModuleSidecarBlock ballast;
  ballast.module_name = "test_ballast";
  ballast.particle_indexed = true;
  ballast.row_stride_bytes = 65536U;
  ballast.particle_id_by_row.assign(heavy_rows.particle_sidecar.particle_id.begin(),
                                    heavy_rows.particle_sidecar.particle_id.end());
  ballast.payload.resize(ballast.particle_id_by_row.size() * ballast.row_stride_bytes);
  heavy_rows.sidecars.upsert(ballast);
  core::MemoryGovernor finder_only(core::MemoryGovernorPolicy{.hard_limit_bytes = 1U << 20U});
  Event no_room;
  no_room.governor = &finder_only;
  no_room.refusal = &refusal;
  refusal.clear();
  require(seedingEvent(heavy_rows, mpi, 1U, no_room) == -1, at("the staged tables are refused"));
  if (mpi.worldSize() == 1) {
    require(refusal.find("bh.seed.staged_tables") != std::string::npos,
            at("the refusal names the staged tables: " + refusal));
  }
  require(refusal.find("bh.seed.halo_fof") == std::string::npos, at("the halo finder was admitted: " + refusal));
  require(registryBytes(heavy_rows).empty() && heavy_rows.black_holes.size() == 0U,
          at("nothing was published without room for the staged tables"));
  require(finder_only.snapshot().committed_bytes == 0U, at("no reservation is left after the refused copy"));
  core::MemoryGovernor roomy(core::MemoryGovernorPolicy{.hard_limit_bytes = 1U << 26U});
  no_room.governor = &roomy;
  require(seedingEvent(heavy_rows, mpi, 1U, no_room) == 1, at("with room the retry seeds once"));
  require(roomy.snapshot().committed_bytes == 0U, at("the staged admission is released"));

  // The threshold applies to the total group mass, whatever the halo
  // catalogue output includes: the dark matter (8e7) is below 1e8, with its gas
  // (about 5e9) it is above, and nothing reaches 1e12.
  for (const bool include_gas : {true, false}) {
    const std::string name = include_gas ? "gas listed" : "gas left out of the catalogue";
    Event between;
    between.threshold = 1.0e8;
    between.include_gas = include_gas;
    core::SimulationState light = makeState(one, rank, size);
    require(seedingEvent(light, mpi, 1U, between) == 1, at(name + ": the total mass is above the threshold"));
    Event above = between;
    above.threshold = 1.0e12;
    core::SimulationState heavy = makeState(one, rank, size);
    require(seedingEvent(heavy, mpi, 1U, above) == 0, at(name + ": the total mass is below the threshold"));
  }
  // Stars count too: 2e10 is above dark matter and gas, below them plus a star.
  std::vector<Particle> with_star = one;
  with_star.push_back({4000U, {2.05, 2.05, 2.05}, true});
  Event stars;
  stars.threshold = 2.0e10;
  core::SimulationState without = makeState(one, rank, size);
  require(seedingEvent(without, mpi, 1U, stars) == 0, at("without a star the halo is below the threshold"));
  for (const bool include_stars : {true, false}) {
    stars.include_stars = include_stars;
    core::SimulationState starry = makeState(with_star, rank, size);
    require(seedingEvent(starry, mpi, 1U, stars) == 1, at("the star mass counts towards the threshold"));
  }

  // Gas without dark matter is no halo.
  core::SimulationState empty = makeState({}, rank, size);
  require(seedingEvent(empty, mpi, 1U) == 0, at("no halo without dark matter"));

  return registryBytes(third);
}

// The registry is part of the native restart: a run resumed from a .param.txt
// deck keeps the one core, and seeds no second black hole.
void testWorkflowRestart(int rank, int size) {
#if COSMOSIM_ENABLE_HDF5
  const std::string deck =
      std::string() +
      "schema_version = 1\n"
      "\n"
      "[mode]\n"
      "mode = isolated_galaxy\n"
      "ic_file = generated\n"
      "ic_convention = generated\n"
      "\n"
      "[numerics]\n"
      "time_begin_code = 0.0\n"
      "time_end_code = 6.0e-4\n"
      "max_global_steps = 8\n"
      "hierarchical_max_rung = 0\n"
      "gravity_solver = treepm\n"
      "hydro_solver = godunov_fv\n"
      "treepm_pm_grid = 16\n"
      "treepm_asmth_cells = 4.0\n"
      "treepm_rcut_cells = 7.0\n"
      "gravity_softening = 1500.0 kpc\n"
      "treepm_enable_window_deconvolution = false\n"
      "\n"
      "[physics]\n"
      "enable_black_hole_agn = true\n"
      "bh_engine_model = reference_v1\n"
      "bh_supply_model = bondi\n"
      "bh_kernel_radius_min_kpc_phys = 500.0\n"
      "bh_kernel_radius_max_kpc_phys = 20000.0\n"
      "bh_kernel_target_gas_mass_code = 1.0e-3\n"
      "bh_disk_model = scalar_reservoir\n"
      "bh_disk_viscous_time_years = 1.0e7\n"
      "bh_dynamics_model = unresolved_chandrasekhar\n"
      "bh_df_neighbor_count = 8\n"
      "bh_enable_seeding = true\n"
      "bh_seed_model = halo_fof\n"
      "bh_seed_cadence_steps = 2\n"
      "bh_seed_halo_mass_threshold_code = 1.0e-6\n"
      "bh_seed_mass_code = 1.0e3\n"
      "agn_feedback_model = channels_v1\n"
      "agn_thermal_efficiency = 0.005\n"
      "\n"
      "[analysis]\n"
      "enable_halo_workflow = false\n"
      "halo_fof_linking_length_factor = 0.2\n"
      "halo_fof_min_group_size = 2\n"
      "\n"
      "[output]\n"
      "run_name = a31_restart_np" + std::to_string(size) + "\n"
      "output_directory = integration_outputs\n"
      "output_stem = snapshot\n"
      "restart_stem = restart\n"
      "snapshot_interval_steps = 0\n"
      "snapshot_interval_time_code = 1.0e-4\n"
      "write_restarts = true\n"
      "\n"
      "[parallel]\n"
      "mpi_ranks_expected = " + std::to_string(size) + "\n"
      "omp_threads = 1\n"
      "gpu_devices = 0\n"
      "deterministic_reduction = true\n";
  const auto frozen = core::loadFrozenConfigFromString(deck, "a31_restart_deck");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::filesystem::path root = "integration_outputs/a31_restart_np" + std::to_string(size);
  if (rank == 0) std::filesystem::remove_all(root);
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  cosmosim::workflows::ReferenceWorkflowOptions options;
  options.max_steps_override = 4U;
  const auto first = runner.run(root / "first", options);
  require(!first.restart_path.empty(), "restart: a checkpoint was written");
  if (first.restart_path.empty()) return;
  const auto checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  options.restart_state_override = &checkpoint;
  const auto resumed = runner.run(root / "resumed", options);
  require(!resumed.restart_path.empty(), "restart: the resumed run wrote a checkpoint");
  if (resumed.restart_path.empty()) return;
  const auto final_state = cosmosim::io::readRestartCheckpointHdf5(resumed.restart_path);
  const par::MpiContext mpi;
  for (const auto* state : {&checkpoint.state, &final_state.state}) {
    require(phys::bhSeedCoreRecords(*state).size() == 1U, "restart: one remembered core");
    std::uint64_t holes = 0U;
    for (const std::uint32_t tag : state->particle_sidecar.species_tag) {
      holes += tag == static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole) ? 1U : 0U;
    }
    require(sum(mpi, holes) == 1U, "restart: one black hole");
  }
  require(registryBytes(final_state.state) == registryBytes(checkpoint.state), "restart: registry unchanged");
#else
  (void)rank;
  (void)size;
#endif
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  (void)argc;
  (void)argv;
#endif
  {
    const par::MpiContext mpi;
    const std::vector<std::byte> distributed = run(mpi);
    if (mpi.worldSize() > 1) {
      // Every rank also runs the whole population alone.
      const par::MpiContext serial(false, 1, 0);
      require(run(serial) == distributed, "the registry does not depend on the rank count");
    }
    testWorkflowRestart(mpi.worldRank(), std::max(1, mpi.worldSize()));
  }
  const int status = g_failures == 0 ? 0 : 1;
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return status;
}
