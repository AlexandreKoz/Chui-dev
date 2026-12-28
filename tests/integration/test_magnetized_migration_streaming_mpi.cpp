// Pass 20B (R20-04/06): magnetized production migration driver test.
//
// Enters through the production owner MigrationBalanceRuntime::rebalance with
// MHD enabled and a REAL MemoryGovernor. Rank 0 owns every patch and every
// particle (all other ranks are zero-work), so the compact planner must move
// AMR patches (with f64 CT faces, gas composition and both schedulers) and
// particles (with star sidecars) through the streaming path.
//
// Oracle (independent of the encoder): every owned element's words are read
// straight from the state lanes, digested (FNV-1a over the exact bits),
// keyed by stable ID, gathered to all ranks and compared before and after. Ownership fields must name the
// holding rank and every ID must exist exactly once.
//
// Cases: fault-free; a logical patch record above a low cap and above the
// 64 MiB default cap; injected faults (control, admission, candidate, first
// and midstream rounds, proof stream, final accounting) and a real governor
// refusal, each with exact rollback and canonical same-runtime retry. One
// rank runs as the no-op control.
//
// All-field cases add black holes and tracers with host gas cells, a
// particle-indexed module sidecar, radiation moments and adaptive sparse
// composition, through the magnetized and the unmagnetized path and through
// startup placement. Half the hosts sit in the other patch than the particle's
// position, so the particle planner alone would separate them from their host.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/retained_capacity_transaction.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/workflows/migration_balance_runtime.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"
#include "workflows/internal/migration_wire.hpp"

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace par = cosmosim::parallel;
namespace ph = cosmosim::physics;
namespace wf = cosmosim::workflows;
namespace wi = cosmosim::workflows::internal;

int g_failures = 0;
void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

struct Shape {
  std::uint32_t patches = 2U;   // slabs along x, one 2n x n x n patch each
  std::uint32_t n = 32U;        // cells per transverse axis (MP02 rejects small-patch ghost overhead)
  std::uint32_t particles = 256U;
  std::uint32_t stars = 16U;
  std::uint32_t cap_mib = 64U;
  bool record_exceeds_cap = false;  // one logical patch record > the cap
  bool cap_refusal = false;         // the cap cannot hold the proof index
  bool all_fields = false;          // hosted BH/tracers and the optional sidecars
  bool magnetized = true;           // false: the unmagnetized record path
  bool replicated = false;          // every rank holds everything (startup)
};

core::SimulationConfig makeConfig(int world_size, const Shape& shape) {
  auto config = core::makeUnvalidatedSimulationConfigForTests();
  config.mhd.enabled = shape.magnetized;
  // The magnetized update has no legacy cooling source; that combination is refused.
  if (shape.magnetized) config.physics.enable_cooling = false;
  config.mhd.io.initial_field_seed = core::MhdInitialFieldSeedConfigMode::kUniform;
  config.mhd.io.initial_field_uniform_b_x_comoving = 0.125;
  config.mhd.performance.mhd_comm_budget_mib_per_rank = shape.cap_mib;
  config.numerics.global_step_max_retries = 1;
  config.numerics.hierarchical_max_rung = 0;
  config.parallel.mpi_ranks_expected = world_size;
  config.parallel.decomposition_runtime_rebalance_enabled = true;
  config.parallel.decomposition_rebalance_imbalance_trigger = 1.0;
  config.parallel.decomposition_rebalance_memory_trigger = 1.0;
  config.parallel.decomposition_rebalance_max_migrated_load_fraction = 1.0;
  config.cosmology.box_size_x_mpc_comoving = static_cast<double>(shape.patches);
  config.cosmology.box_size_y_mpc_comoving = 1.0;
  config.cosmology.box_size_z_mpc_comoving = 1.0;
  return config;
}

struct Fixture {
  core::SimulationState state;
  core::HierarchicalTimeBinScheduler particles{3U};
  core::HierarchicalTimeBinScheduler gas{3U};
};

// Host cell of a hosted particle: even rows host in the patch at the
// particle's position, odd rows in the mirrored patch.
std::uint32_t hostCell(std::uint32_t i, const Shape& shape, std::uint32_t patch_cells) {
  const auto home = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(i) * shape.patches / shape.particles);
  const std::uint32_t patch = i % 2U == 0U ? home : shape.patches - 1U - home;
  return patch * patch_cells + 3U + i % 5U;
}

void addModuleSidecar(core::SimulationState& state) {
  if (state.particles.size() == 0U) return;
  core::ModuleSidecarBlock block;
  block.module_name = "migration_test_module";
  block.schema_version = 3U;
  block.particle_indexed = true;
  block.row_stride_bytes = 4U;
  for (std::size_t i = 0U; i < state.particles.size(); ++i) {
    const std::uint64_t id = state.particle_sidecar.particle_id[i];
    block.particle_id_by_row.push_back(id);
    for (int k = 0; k < 4; ++k) block.payload.push_back(static_cast<std::byte>((id >> (8 * k)) & 0xFFU));
  }
  state.sidecars.upsert(std::move(block));
}

void addRadiation(core::SimulationState& state, const Shape& shape, const std::array<double, 3>& width, double slab) {
  auto& r = state.radiation;
  r.spectral_profile = "migration_test_two_group";
  r.spectral_definition_sha256 = std::string(64U, 'a');
  r.group_count = 2U;
  r.scale_factor = 1.0;
  const std::uint32_t n = shape.n;
  const std::uint64_t patch_values = 2ULL * (2ULL * n) * n * n;  // groups x cells
  std::uint64_t offset = 0U;
  for (std::size_t p = 0U; p < state.patches.size(); ++p) {
    core::RadiationPatchRecord record;
    record.patch_id = 1U + p;
    record.geometry_generation = 1U + p;  // the patch morton key
    record.nx = 2U * n;
    record.ny = n;
    record.nz = n;
    record.origin_x_comoving = slab * static_cast<double>(p);
    record.cell_width_x_comoving = width[0];
    record.cell_width_y_comoving = width[1];
    record.cell_width_z_comoving = width[2];
    record.value_offset = offset;
    offset += patch_values;
    r.patches.push_back(record);
  }
  r.energy_density_comoving.resize(offset);
  r.flux_x_comoving.resize(offset);
  r.flux_y_comoving.resize(offset);
  r.flux_z_comoving.resize(offset);
  for (std::uint64_t v = 0U; v < offset; ++v) {
    r.energy_density_comoving[v] = 1.0 + 1.0e-7 * static_cast<double>(v % 100003U);
    r.flux_x_comoving[v] = 1.0e-3 * static_cast<double>(v % 7U);
    r.flux_y_comoving[v] = -1.0e-4 * static_cast<double>(v % 5U);
    r.flux_z_comoving[v] = 1.0e-5 * static_cast<double>(v % 3U);
  }
  // The photochemistry remainder moves with its cell; the unmagnetized cases
  // keep it empty (zero).
  if (shape.magnetized) {
    r.species_remainder_mass_code.resize(offset / r.group_count * 5U);
    for (std::uint64_t v = 0U; v < r.species_remainder_mass_code.size(); ++v) {
      r.species_remainder_mass_code[v] = 1.0e-24 * static_cast<double>(v % 1009U);
    }
  }
}

// Rank 0 holds everything; peers hold nothing but the same layout.
Fixture makeFixture(const core::SimulationConfig& config, const par::MpiContext& mpi, const Shape& shape) {
  const int rank = mpi.worldRank();
  Fixture f;
  auto& state = f.state;
  const auto box = core::boxSizeCode(config);
  const double slab = box[0] / static_cast<double>(shape.patches);
  const std::uint32_t n = shape.n;
  const std::uint32_t nx = 2U * n;
  const std::uint32_t patch_cells = nx * n * n;
  const bool holds = rank == 0 || shape.replicated;
  const std::uint32_t patch_count = holds ? shape.patches : 0U;
  const std::uint32_t cells = patch_count * patch_cells;
  state.resizeCells(cells);
  state.resizePatches(patch_count);
  std::vector<core::GasCellIdentityRecord> ids;
  ids.reserve(cells);
  const std::array<double, 3> width{slab / nx, box[1] / n, box[2] / n};
  constexpr double gamma = 5.0 / 3.0;
  for (std::uint32_t p = 0U; p < patch_count; ++p) {
    const std::uint64_t patch_id = 1U + p;
    const auto side = static_cast<std::uint16_t>(n);
    amr::writePatchDescriptorToStateRow(state, p,
        amr::PatchDescriptor{.patch_id = patch_id, .parent_patch_id = 0U, .level = 0U, .morton_key = patch_id,
                             .origin_comov = {slab * p, 0.0, 0.0}, .extent_comov = {slab, box[1], box[2]},
                             .cell_dims = {static_cast<std::uint16_t>(nx), side, side}});
    state.patches.first_cell[p] = p * patch_cells;
    state.patches.cell_count[p] = patch_cells;
    state.patches.owning_rank[p] = 0U;
    for (std::uint32_t c = 0U; c < patch_cells; ++c) {
      const std::uint32_t row = p * patch_cells + c;
      const std::uint64_t id = 100000U + row;
      const std::uint32_t i = c % nx;
      const std::uint32_t j = (c / nx) % n;
      const std::uint32_t k = c / (nx * n);
      const double rho = 1.0 + 1.0e-4 * static_cast<double>(i) + 1.0e-6 * static_cast<double>(row % 97U);
      state.cells.center_x_comoving[row] = slab * p + (i + 0.5) * width[0];
      state.cells.center_y_comoving[row] = (j + 0.5) * width[1];
      state.cells.center_z_comoving[row] = (k + 0.5) * width[2];
      state.cells.patch_index[row] = p;
      state.cells.mass_code[row] = rho * width[0] * width[1] * width[2];
      state.gas_cells.gas_cell_id[row] = id;
      state.gas_cells.density_code[row] = rho;
      state.gas_cells.pressure_code[row] = 1.0;
      state.gas_cells.internal_energy_code[row] = 1.0 / ((gamma - 1.0) * rho);
      state.gas_cells.velocity_x_peculiar[row] = 0.25;
      state.gas_cells.sound_speed_code[row] = std::sqrt(gamma / rho);
      state.gas_cells.temperature_code[row] = 10.0 + static_cast<double>(row % 13U);
      ids.push_back({.gas_cell_id = id, .parent_particle_id = std::nullopt,
                     .owning_patch_id = patch_id, .local_cell_row = row});
    }
  }
  state.gas_cell_identity.assign(std::move(ids));
  const std::uint32_t particle_count = holds ? shape.particles : 0U;
  state.resizeParticles(particle_count);
  state.species.count_by_species.fill(0U);
  const std::uint32_t star_stride = particle_count == 0U ? 1U : std::max(1U, particle_count / shape.stars);
  const std::uint32_t stars = particle_count == 0U ? 0U : (particle_count + star_stride - 1U) / star_stride;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kStar)] = stars;
  const auto speciesOf = [&](std::uint32_t i) {
    if (i % star_stride == 0U) return core::ParticleSpecies::kStar;
    if (shape.all_fields && i % 7U == 1U) return core::ParticleSpecies::kBlackHole;
    if (shape.all_fields && i % 5U == 2U) return core::ParticleSpecies::kTracer;
    return core::ParticleSpecies::kDarkMatter;
  };
  std::uint32_t holes = 0U;
  std::uint32_t tracers = 0U;
  for (std::uint32_t i = 0U; i < particle_count; ++i) {
    holes += speciesOf(i) == core::ParticleSpecies::kBlackHole ? 1U : 0U;
    tracers += speciesOf(i) == core::ParticleSpecies::kTracer ? 1U : 0U;
  }
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kBlackHole)] = holes;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kTracer)] = tracers;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kDarkMatter)] =
      particle_count - stars - holes - tracers;
  state.star_particles.resize(stars);
  state.black_holes.resize(holes);
  state.tracers.resize(tracers);
  std::uint32_t hole_row = 0U;
  std::uint32_t tracer_row = 0U;
  std::uint32_t star_row = 0U;
  for (std::uint32_t i = 0U; i < particle_count; ++i) {
    const bool star = i % star_stride == 0U;
    state.particle_sidecar.particle_id[i] = 5000U + i;
    state.particle_sidecar.sfc_key[i] = i;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(speciesOf(i));
    state.particle_sidecar.owning_rank[i] = 0U;
    state.particle_sidecar.particle_flags[i] = i % 3U;
    state.particles.position_x_comoving[i] = box[0] * (static_cast<double>(i) + 0.5) / particle_count;
    // Near y=z=0 so particles interleave with the patches along the SFC.
    state.particles.position_y_comoving[i] = width[1] * 0.5;
    state.particles.position_z_comoving[i] = width[2] * 0.5;
    state.particles.velocity_x_peculiar[i] = 0.01 * static_cast<double>(i % 11U);
    state.particles.mass_code[i] = 1.0e-3;
    if (star) {
      state.star_particles.particle_index[star_row] = i;
      state.star_particles.birth_mass_code[star_row] = 0.5 + i;
      state.star_particles.formation_scale_factor[star_row] = 0.1 + 0.001 * i;
      state.star_particles.birth_key[star_row] = 900000U + i;
      ++star_row;
    }
    if (speciesOf(i) == core::ParticleSpecies::kBlackHole) {
      auto& b = state.black_holes;
      b.particle_index[hole_row] = i;
      b.host_cell_index[hole_row] = hostCell(i, shape, patch_cells);
      b.subgrid_mass_code[hole_row] = 1.5 + i;
      b.accretion_rate_code[hole_row] = 0.25 + i;
      b.feedback_energy_code[hole_row] = 0.125 + i;
      b.eddington_ratio[hole_row] = 0.01 * (i % 50U);
      b.cumulative_accreted_mass_code[hole_row] = 2.0 * i;
      b.cumulative_feedback_energy_code[hole_row] = 3.0 * i;
      b.duty_cycle_active_time_code[hole_row] = 4.0 * i;
      b.duty_cycle_total_time_code[hole_row] = 5.0 * i;
      ++hole_row;
    } else if (speciesOf(i) == core::ParticleSpecies::kTracer) {
      auto& t = state.tracers;
      t.particle_index[tracer_row] = i;
      t.parent_particle_id[tracer_row] = 700000U + i;
      t.injection_step[tracer_row] = 11U + i;
      t.host_cell_index[tracer_row] = hostCell(i, shape, patch_cells);
      t.mass_fraction_of_host[tracer_row] = 1.0e-3 * (i % 100U);
      t.last_host_mass_code[tracer_row] = 0.75 + i;
      t.cumulative_exchanged_mass_code[tracer_row] = 0.5 * i;
      ++tracer_row;
    }
  }
  state.rebuildSpeciesIndex();
  if (shape.all_fields) {
    addModuleSidecar(state);
    addRadiation(state, shape, width, slab);
  }

  f.particles.reset(particle_count, 0U, 0U);
  f.gas.reset(cells, 0U, 0U);
  for (std::uint32_t i = 0U; i < particle_count; ++i) {
    const auto bin = static_cast<std::uint8_t>(i % 3U);
    f.particles.setElementBin(i, bin, 0U);
    state.particles.time_bin[i] = f.particles.binIndex(i);
  }
  for (std::uint32_t row = 0U; row < cells; ++row) {
    f.gas.setElementBin(row, static_cast<std::uint8_t>(row % 2U), 0U);
  }
  core::syncGasCellTimeBinMirrorsFromGasCellScheduler(f.gas, state);

  if (shape.magnetized) {
    core::MemoryGovernor setup(core::MemoryGovernorPolicy{.hard_limit_bytes = 6ULL << 30U});
    wi::MhdRuntimeBridge bridge(config, mpi, &setup, core::UnitSystem{});
    const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, box, core::BoundaryCondition::kPeriodic};
    bridge.ensureMagneticState(state, core::IntegratorState{}, domain, true);
  }
  // Composition is enabled after seeding: the migration path under test does
  // not run the stepper, whose MP02 512 B/active-cell admission rejects this
  // small composition fixture (measured 529 B/cell with 64x32x32 patches).
  ph::CompositionLayoutRequest request = ph::compositionLayoutRequestFromConfig(config.physics);
  if (shape.all_fields) {
    request.network = ph::CompositionNetworkKind::kDetailedCarbonOxygen;
    request.dust = ph::CompositionDustKind::kTwoReservoirV1;
    request.sgs_energy = true;
    request.adaptive_sparse_detailed = true;
  }
  const ph::CompositionLayout layout = ph::CompositionLayout::make(request);
  ph::enableGasComposition(state, layout, {});
  auto& composition = state.gas_composition;
  if (composition.sparseStorageEnabled() && cells != 0U) {
    core::RetainedCapacityTransaction plan([&composition] { return composition.ownedCapacityBytes(); });
    composition.planSparseRowCapacity(plan, cells / 5U + 2U);
    plan.execute(nullptr, core::MemoryClass::kCanonicalPersistent, "test.sparse_rows");
  }
  for (std::uint32_t row = 0U; row < cells; ++row) {
    for (std::size_t l = 0U; l < composition.laneCount(); ++l) {
      // Sparse (adaptive) lanes are activated on every fifth row only.
      if (!composition.laneStoredDensely(l) && row % 5U != 0U) continue;
      composition.setValue(l, row, 1.0e-3 * static_cast<double>((row * 7U + l * 3U) % 101U));
    }
    if (shape.all_fields) {
      composition.chemistry_model_tag[row] = static_cast<std::uint8_t>(row % 5U == 0U);
      composition.ism_regime_tag[row] = static_cast<std::uint8_t>(row % 3U == 0U);
      composition.model_dwell_years[row] = 10.0 + row % 19U;
      composition.ism_regime_dwell_years[row] = 20.0 + row % 23U;
    }
    composition.mean_molecular_weight[row] = 0.6 + 1.0e-4 * static_cast<double>(row % 17U);
  }
  return f;
}

std::uint64_t transactionBaseline(const Fixture& f) {
  const std::array reports{core::collectSimulationMemoryReport(f.state),
                           core::collectSchedulerMemoryReport(f.particles, f.gas)};
  return core::memoryReportBaselineOwnedBytes(core::mergeMemoryReports(reports));
}

// --- oracle ------------------------------------------------------------
using Words = std::vector<std::uint64_t>;
void put(Words& w, double v) { w.push_back(std::bit_cast<std::uint64_t>(v)); }
void put(Words& w, std::uint64_t v) { w.push_back(v); }

// Stable identity of a sidecar's host; a host row is valid only if it names a
// cell of a patch held here.
std::uint64_t hostIdentity(const core::SimulationState& state, std::uint32_t row, int rank, bool& ownership_ok) {
  if (row == core::kInvalidGasCellRow) return 0U;
  if (row >= state.cells.size() || state.cells.patch_index[row] >= state.patches.size() ||
      state.patches.owning_rank[state.cells.patch_index[row]] != static_cast<std::uint32_t>(rank)) {
    ownership_ok = false;
    return ~std::uint64_t{0};
  }
  return state.gas_cells.gas_cell_id[row];
}

// Families 6 (black hole) and 7 (tracer), keyed by the particle's stable ID.
template <typename Record>
void serializeHostedSidecars(const core::SimulationState& state, int rank, bool& ownership_ok, const Record& record) {
  const auto& b = state.black_holes;
  for (std::size_t s = 0U; s < b.size(); ++s) {
    Words v;
    put(v, hostIdentity(state, b.host_cell_index[s], rank, ownership_ok));
    for (const auto* lane : {&b.subgrid_mass_code, &b.accretion_rate_code, &b.feedback_energy_code,
                             &b.eddington_ratio, &b.cumulative_accreted_mass_code,
                             &b.cumulative_feedback_energy_code, &b.duty_cycle_active_time_code,
                             &b.duty_cycle_total_time_code}) {
      put(v, (*lane)[s]);
    }
    record(6U, state.particle_sidecar.particle_id.at(b.particle_index[s]), v);
  }
  const auto& t = state.tracers;
  for (std::size_t s = 0U; s < t.size(); ++s) {
    Words v;
    put(v, t.parent_particle_id[s]);
    put(v, t.injection_step[s]);
    put(v, hostIdentity(state, t.host_cell_index[s], rank, ownership_ok));
    put(v, t.mass_fraction_of_host[s]);
    put(v, t.last_host_mass_code[s]);
    put(v, t.cumulative_exchanged_mass_code[s]);
    record(7U, state.particle_sidecar.particle_id.at(t.particle_index[s]), v);
  }
}

[[nodiscard]] double expectedMu(std::uint64_t gas_cell_id) {
  return 0.6 + 1.0e-4 * static_cast<double>((gas_cell_id - 100000U) % 17U);
}

[[nodiscard]] std::uint64_t digestWords(const Words& words) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const std::uint64_t word : words) {
    for (int byte = 0; byte < 8; ++byte) {
      hash ^= (word >> (8 * byte)) & 0xFFULL;
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

// Triples [family, id, digest] of every element this rank holds.
Words serialize(const Fixture& f, int rank, bool& ownership_ok) {
  const auto& state = f.state;
  Words out;
  const auto record = [&out](std::uint64_t family, std::uint64_t id, const Words& values) {
    out.push_back(family);
    out.push_back(id);
    out.push_back(digestWords(values));
  };
  for (std::size_t i = 0U; i < state.particles.size(); ++i) {
    Words v;
    ownership_ok = ownership_ok && state.particle_sidecar.owning_rank[i] == static_cast<std::uint32_t>(rank);
    put(v, state.particles.position_x_comoving[i]);
    put(v, state.particles.position_y_comoving[i]);
    put(v, state.particles.position_z_comoving[i]);
    put(v, state.particles.velocity_x_peculiar[i]);
    put(v, state.particles.velocity_y_peculiar[i]);
    put(v, state.particles.velocity_z_peculiar[i]);
    put(v, state.particles.mass_code[i]);
    put(v, static_cast<std::uint64_t>(state.particles.time_bin[i]));
    put(v, state.particle_sidecar.sfc_key[i]);
    put(v, static_cast<std::uint64_t>(state.particle_sidecar.species_tag[i]));
    put(v, static_cast<std::uint64_t>(state.particle_sidecar.particle_flags[i]));
    put(v, state.particle_sidecar.last_drift_time_code[i]);
    put(v, state.particle_sidecar.last_drift_scale_factor[i]);
    const auto row = static_cast<std::uint32_t>(i);
    put(v, static_cast<std::uint64_t>(f.particles.binIndex(row)));
    put(v, f.particles.nextActivationTick(row));
    put(v, static_cast<std::uint64_t>(f.particles.pendingBinIndex(row)));
    record(1U, state.particle_sidecar.particle_id[i], v);
  }
  for (std::size_t s = 0U; s < state.star_particles.size(); ++s) {
    Words v;
    put(v, state.star_particles.birth_mass_code[s]);
    put(v, state.star_particles.formation_scale_factor[s]);
    put(v, state.star_particles.birth_key[s]);
    record(2U, state.particle_sidecar.particle_id.at(state.star_particles.particle_index[s]), v);
  }
  serializeHostedSidecars(state, rank, ownership_ok, record);
  for (const auto* block : state.sidecars.blocksSortedByName()) {
    for (std::size_t m = 0U; m < block->particle_id_by_row.size(); ++m) {
      Words v;
      put(v, static_cast<std::uint64_t>(block->schema_version));
      for (std::uint32_t k = 0U; k < block->row_stride_bytes; ++k) {
        put(v, static_cast<std::uint64_t>(block->payload[m * block->row_stride_bytes + k]));
      }
      record(8U, block->particle_id_by_row[m], v);
    }
  }
  for (const auto& entry : state.radiation.patches) {
    const auto& r = state.radiation;
    Words v;
    put(v, entry.geometry_generation);
    put(v, static_cast<std::uint64_t>(entry.nx));
    put(v, entry.origin_x_comoving);
    put(v, entry.cell_width_x_comoving);
    const std::uint64_t count = static_cast<std::uint64_t>(r.group_count) * entry.nx * entry.ny * entry.nz;
    for (std::uint64_t i = entry.value_offset; i < entry.value_offset + count; ++i) {
      put(v, r.energy_density_comoving.at(i));
      put(v, r.flux_x_comoving.at(i));
      put(v, r.flux_y_comoving.at(i));
      put(v, r.flux_z_comoving.at(i));
    }
    const std::uint64_t cells = count / r.group_count;
    for (std::uint64_t i = 0U; i < cells * 5U; ++i) {
      put(v, r.species_remainder_mass_code.empty()
                 ? 0.0 : r.species_remainder_mass_code.at(r.speciesRemainderOffset(entry) + i));
    }
    record(9U, entry.patch_id, v);
  }
  for (std::size_t p = 0U; p < state.patches.size(); ++p) {
    Words v;
    ownership_ok = ownership_ok && state.patches.owning_rank[p] == static_cast<std::uint32_t>(rank);
    put(v, static_cast<std::uint64_t>(state.patches.level[p]));
    put(v, state.patches.origin_x_comoving[p]);
    put(v, state.patches.extent_x_comoving[p]);
    put(v, static_cast<std::uint64_t>(state.patches.cell_count[p]));
    put(v, static_cast<std::uint64_t>(state.patches.cell_dim_x[p]));
    record(3U, state.patches.patch_id[p], v);
    for (std::uint32_t c = 0U; c < state.patches.cell_count[p]; ++c) {
      const std::uint32_t row = state.patches.first_cell[p] + c;
      Words w;
      ownership_ok = ownership_ok && state.cells.patch_index[row] == p;
      put(w, state.patches.patch_id[p]);
      put(w, static_cast<std::uint64_t>(c));
      put(w, state.cells.center_x_comoving[row]);
      put(w, state.cells.center_y_comoving[row]);
      put(w, state.cells.center_z_comoving[row]);
      put(w, state.cells.mass_code[row]);
      put(w, state.gas_cells.density_code[row]);
      put(w, state.gas_cells.pressure_code[row]);
      put(w, state.gas_cells.internal_energy_code[row]);
      put(w, state.gas_cells.velocity_x_peculiar[row]);
      put(w, state.gas_cells.velocity_y_peculiar[row]);
      put(w, state.gas_cells.velocity_z_peculiar[row]);
      put(w, state.gas_cells.sound_speed_code[row]);
      put(w, state.gas_cells.temperature_code[row]);
      for (std::size_t l = 0U; l < state.gas_composition.laneCount(); ++l) {
        put(w, state.gas_composition.value(l, row));
      }
      // mu is a derived cache: a rebuilt row may only hold "unknown" (NaN).
      const double mu = state.gas_composition.mean_molecular_weight[row];
      ownership_ok = ownership_ok && (std::isnan(mu) || mu == expectedMu(state.gas_cells.gas_cell_id[row]));
      if (!state.gas_composition.chemistry_model_tag.empty()) {
        put(w, static_cast<std::uint64_t>(state.gas_composition.hasExplicitSparseRow(row)));
        put(w, static_cast<std::uint64_t>(state.gas_composition.chemistry_model_tag[row]));
        put(w, static_cast<std::uint64_t>(state.gas_composition.ism_regime_tag[row]));
        put(w, state.gas_composition.model_dwell_years[row]);
        put(w, state.gas_composition.ism_regime_dwell_years[row]);
      }
      put(w, static_cast<std::uint64_t>(state.cells.time_bin[row]));
      put(w, static_cast<std::uint64_t>(f.gas.binIndex(row)));
      put(w, f.gas.nextActivationTick(row));
      record(4U, state.gas_cells.gas_cell_id[row], w);
    }
  }
  const auto& faces = state.magnetic_faces;
  for (const auto& m : faces.patches) {
    Words v;
    put(v, m.geometry_generation);
    put(v, static_cast<std::uint64_t>(m.nx));
    const std::size_t fx = (m.nx + 1ULL) * m.ny * m.nz;
    const std::size_t fy = m.nx * (m.ny + 1ULL) * m.nz;
    const std::size_t fz = m.nx * m.ny * (m.nz + 1ULL);
    for (std::size_t i = 0U; i < fx; ++i) put(v, faces.face_flux_x_comoving.at(m.flux_x_offset + i));
    for (std::size_t i = 0U; i < fy; ++i) put(v, faces.face_flux_y_comoving.at(m.flux_y_offset + i));
    for (std::size_t i = 0U; i < fz; ++i) put(v, faces.face_flux_z_comoving.at(m.flux_z_offset + i));
    record(5U, m.patch_id, v);
  }
  return out;
}

using Global = std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t>;

Global gatherGlobal(const Fixture& f, const par::MpiContext& mpi, bool& ownership_ok) {
  const Words local = serialize(f, mpi.worldRank(), ownership_ok);
  Words all = local;
#if COSMOSIM_ENABLE_MPI
  const int size = mpi.worldSize();
  std::vector<int> counts(static_cast<std::size_t>(size), 0);
  const int mine = static_cast<int>(local.size());
  MPI_Allgather(&mine, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  std::vector<int> offsets(counts.size(), 0);
  for (std::size_t r = 1U; r < counts.size(); ++r) offsets[r] = offsets[r - 1U] + counts[r - 1U];
  all.assign(static_cast<std::size_t>(offsets.back() + counts.back()), 0U);
  MPI_Allgatherv(local.data(), mine, MPI_UINT64_T, all.data(), counts.data(), offsets.data(), MPI_UINT64_T,
                 MPI_COMM_WORLD);
#endif
  Global global;
  for (std::size_t at = 0U; at < all.size(); at += 3U) {
    ownership_ok = global.emplace(std::make_pair(all[at], all[at + 1U]), all[at + 2U]).second && ownership_ok;
  }
  return global;
}

// The streaming source must produce exactly the bytes of the existing record
// encoder for the same destination (no wire-schema change).
void checkWireByteIdentity(const Fixture& f, std::size_t patch, int rank) {
  constexpr std::uint32_t destination = 1U;
  const auto patch_index = static_cast<std::uint32_t>(patch);
  auto records = f.state.packAmrPatchMigrationRecords(std::span<const std::uint32_t>(&patch_index, 1U));
  require(records.size() == 1U, "byte identity: one record", rank);
  auto& record = records.front();
  record.patch.owning_rank = destination;
  std::vector<std::uint32_t> rows;
  for (std::uint32_t c = 0U; c < f.state.patches.cell_count[patch]; ++c) {
    rows.push_back(f.state.patches.first_cell[patch] + c);
  }
  for (const auto& entry : core::exportGasCellSchedulerIdentityRecords(f.gas, f.state, rows)) {
    record.gas_cell_scheduler_records.push_back(core::GasCellSchedulerMigrationRecord{
        .gas_cell_id = entry.element_id, .bin_index = entry.bin_index,
        .next_activation_tick = entry.next_activation_tick, .pending_bin_index = entry.pending_bin_index});
  }
  for (auto& gas : record.gas_cell_records) {
    gas.owning_rank = destination;
    gas.fields.patch_index = 0U;
    gas.fields.owning_patch_id = record.patch.patch_id;
  }
  const std::vector<std::uint8_t> encoded = wi::migration_wire::encodeAmrPatchMigrationRecord(record);
  const wi::migration_wire::AmrPatchStateWireSource source(f.state, f.gas, patch_index, destination);
  require(source.bytes() == encoded.size(), "byte identity: length " + std::to_string(source.bytes()) +
                                                " vs " + std::to_string(encoded.size()), rank);
  std::uint64_t fnv = 14695981039346656037ULL;
  for (const std::uint8_t byte : encoded) fnv = (fnv ^ byte) * 1099511628211ULL;
  const auto digest = source.digest();
  require(digest.bytes == encoded.size() && digest.fnv1a64 == fnv, "byte identity: digest", rank);
  std::vector<std::uint8_t> range;
  bool identical = source.bytes() == encoded.size();
  // Full coverage in uneven ranges, then isolated out-of-order ranges.
  for (std::size_t at = 0U; identical && at < encoded.size();) {
    range.assign(std::min<std::size_t>(1U + (at * 7U) % 65521U, encoded.size() - at), 0U);
    source.encodeRange(at, range);
    identical = std::memcmp(range.data(), encoded.data() + at, range.size()) == 0;
    at += range.size();
  }
  for (std::size_t probe = 0U; identical && probe < 64U; ++probe) {
    const std::size_t at = (probe * 2654435761ULL) % encoded.size();
    range.assign(std::min<std::size_t>(1U + probe * 13U, encoded.size() - at), 0U);
    source.encodeRange(at, range);
    identical = std::memcmp(range.data(), encoded.data() + at, range.size()) == 0;
  }
  require(identical, "byte identity: every range matches the record encoder", rank);
}

struct Outcome {
  bool threw = false;
  std::string message;
};

Outcome attempt(const wi::MigrationBalanceRuntime& runtime, Fixture& f, std::uint64_t step) {
  Outcome outcome;
  const std::vector<std::uint64_t> expected(f.state.particle_sidecar.particle_id.begin(),
                                            f.state.particle_sidecar.particle_id.end());
  try {
    (void)runtime.rebalance(f.state, f.particles, f.gas, par::DecompositionRuntimeMeasurements{},
                            std::vector<std::uint32_t>{}, expected, step, 1.0);
  } catch (const std::exception& error) {
    outcome.threw = true;
    outcome.message = error.what();
  }
  return outcome;
}

std::uint64_t ownerPeak(const core::MemoryGovernor& governor, const std::string& prefix) {
  std::uint64_t total = 0U;
  for (const auto& owner : governor.ownerTelemetry()) {
    if (owner.label.rfind(prefix, 0U) == 0U) total += owner.peak_live_bytes;
  }
  return total;
}

// One case: fault-free (fault empty) or injected rejection + canonical retry.
// Returns the accepted global image.
Global runCase(const par::MpiContext& mpi, const std::string& label, const Shape& shape,
               const std::string& fault, const Global* canonical) {
  const int rank = mpi.worldRank();
  const auto config = makeConfig(mpi.worldSize(), shape);
  Fixture f = makeFixture(config, mpi, shape);
  core::ProfilerSession profiler(true);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 6ULL << 30U});
  governor.setBaselineOwnedBytes(transactionBaseline(f));
  const wf::RuntimeServices services{.mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
  const wi::MigrationBalanceRuntime runtime(config, services);

  if (shape.record_exceeds_cap) {
    std::uint64_t record_bytes = 0U;
    if (rank == 0) record_bytes = wi::migration_wire::AmrPatchStateWireSource(f.state, f.gas, 0U, 1U).bytes();
    record_bytes = mpi.allreduceSumUint64(record_bytes);
    if (rank == 0) std::cout << label << ": logical patch record " << record_bytes << " bytes, cap "
                             << shape.cap_mib << " MiB\n";
    require(record_bytes > (static_cast<std::uint64_t>(shape.cap_mib) << 20U),
            label + ": one logical patch record exceeds the communication cap", rank);
  }
  if (label == "standard" && rank == 0) {
    for (std::size_t patch = 0U; patch < f.state.patches.size(); ++patch) checkWireByteIdentity(f, patch, rank);
  }
  bool ownership_ok = true;
  const Global before = gatherGlobal(f, mpi, ownership_ok);
  require(ownership_ok, label + ": fixture ownership is consistent", rank);

  if (shape.cap_refusal) {
    // A real admission refusal after the candidate is built: the exact-proof
    // index does not fit the configured cap. Old authority must survive.
    bool local_ok = true;
    const Words image = serialize(f, rank, local_ok);
    const Outcome rejected = attempt(runtime, f, 1U);
    require(mpi.allreduceMinUint64(rejected.threw ? 1U : 0U) == 1U &&
                mpi.allreduceMaxUint64(rejected.message.find("communication cap") != std::string::npos ? 1U : 0U) == 1U,
            label + ": rank-matched cap refusal: " + rejected.message, rank);
    const auto snapshot = governor.snapshot();
    require(serialize(f, rank, local_ok) == image && snapshot.committed_bytes == 0U && snapshot.reserved_bytes == 0U,
            label + ": refusal preserved state and leases", rank);
    return before;
  }

  if (!fault.empty()) {
    const bool refuse_admission = fault == "governor_refusal";
    bool local_ok = true;
    const Words image = serialize(f, rank, local_ok);
    const std::uint64_t baseline = governor.snapshot().baseline_owned_bytes;
    const std::uint64_t particle_generation = f.state.particleIndexGeneration();
    const std::uint64_t cell_generation = f.state.cellIndexGeneration();
    core::MemoryReservation blocker;
    if (refuse_admission) {
      // Leave less headroom than one candidate on the receiving rank only.
      if (rank == mpi.worldSize() - 1) {
        blocker = governor.reserve(core::MemoryClass::kPhaseResident,
                                   governor.snapshot().headroom_bytes - (std::uint64_t{48} << 20U),
                                   "test.admission_blocker");
      }
    } else {
      setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
    }
    const Outcome rejected = attempt(runtime, f, 1U);
    unsetenv("COSMOSIM_MPI_TEST_FAULT");
    blocker.release();
    require(mpi.allreduceMinUint64(rejected.threw ? 1U : 0U) == 1U,
            label + ": rank-matched rejection (" + fault + ")", rank);
    const std::string phase = refuse_admission ? std::string("headroom") : fault.substr(0U, fault.find(':'));
    require(mpi.allreduceMaxUint64(rejected.message.find(phase) != std::string::npos ? 1U : 0U) == 1U,
            label + ": injected fault reached (" + fault + "): " + rejected.message, rank);
    const auto snapshot = governor.snapshot();
    const bool unchanged = serialize(f, rank, local_ok) == image && snapshot.baseline_owned_bytes == baseline &&
        snapshot.committed_bytes == 0U && snapshot.reserved_bytes == 0U &&
        f.state.particleIndexGeneration() == particle_generation &&
        f.state.cellIndexGeneration() == cell_generation &&
        f.particles.elementCount() == f.state.particles.size() && f.gas.elementCount() == f.state.cells.size();
    require(mpi.allreduceMaxUint64(unchanged ? 0U : 1U) == 0U,
            label + ": rejection preserved state, schedulers, generations and leases (" + fault + ")", rank);
  }

  const Outcome accepted = attempt(runtime, f, 2U);
  require(mpi.allreduceMaxUint64(accepted.threw ? 1U : 0U) == 0U,
          label + ": migration accepted: " + accepted.message, rank);
  if (mpi.allreduceMaxUint64(accepted.threw ? 1U : 0U) != 0U) return before;

  ownership_ok = true;
  const Global after = gatherGlobal(f, mpi, ownership_ok);
  require(mpi.allreduceMaxUint64(ownership_ok ? 0U : 1U) == 0U,
          label + ": every element exists once and names its holding rank", rank);
  require(after == before, label + ": every owned record is bit-identical after migration", rank);
  if (after != before && rank == 0) {
    for (const auto& [key, digest] : before) {
      const auto found = after.find(key);
      if (found != after.end() && found->second == digest) continue;
      std::cerr << "first mismatch: family " << key.first << " id " << key.second
                << (found == after.end() ? " (record lost)" : " (fields changed)") << "\n";
      break;
    }
  }
  require(!canonical || after == *canonical, label + ": retry reproduced the canonical image", rank);
  if (mpi.worldSize() == 1) return after;  // no peer: nothing may move
  const std::uint64_t moved_cells = mpi.allreduceSumUint64(rank == 0 ? 0U : f.state.cells.size());
  require(moved_cells != 0U, label + ": AMR patches actually moved off rank 0", rank);
  if (shape.all_fields) {
    const std::uint64_t moved_hosted = mpi.allreduceSumUint64(
        rank == 0 ? 0U : f.state.black_holes.size() + f.state.tracers.size());
    require(moved_hosted != 0U, label + ": hosted particles followed their host cells off rank 0", rank);
  }
  const auto snapshot = governor.snapshot();
  require(snapshot.committed_bytes == 0U && snapshot.reserved_bytes == 0U, label + ": leases released", rank);
  require(f.particles.elementCount() == f.state.particles.size() &&
              f.gas.elementCount() == f.state.cells.size(),
          label + ": schedulers match the migrated populations", rank);
  if (!shape.magnetized) return after;  // no streaming owner on the record path
  const std::uint64_t cap = static_cast<std::uint64_t>(shape.cap_mib) * 1024U * 1024U;
  const std::uint64_t stream_peak = ownerPeak(governor, "parallel.migration.stream_");
  if (rank == 0) std::cout << label << ": particles " << shape.particles << ", streaming retained peak "
                           << stream_peak << " of cap " << cap << " bytes\n";
  require(stream_peak != 0U && stream_peak <= cap,
          label + ": streaming retained peak " + std::to_string(stream_peak) + " within the cap " +
              std::to_string(cap), rank);
  return after;
}

// Startup placement of a replicated state: every hosted particle must start on
// its host patch's owner with the same host cell.
void runStartupCase(const par::MpiContext& mpi, const std::string& label) {
  const int rank = mpi.worldRank();
  Shape shape{};
  shape.all_fields = true;
  shape.magnetized = false;
  shape.replicated = true;
  const auto config = makeConfig(mpi.worldSize(), shape);
  Fixture f = makeFixture(config, mpi, shape);
  core::ProfilerSession profiler(true);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 6ULL << 30U});
  governor.setBaselineOwnedBytes(transactionBaseline(f));
  const wf::RuntimeServices services{.mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
  const wi::MigrationBalanceRuntime runtime(config, services);

  const auto links = [&](bool& ownership_ok, int holder) {
    Words out;
    serializeHostedSidecars(f.state, holder, ownership_ok,
                            [&out](std::uint64_t family, std::uint64_t id, const Words& values) {
                              out.push_back(family);
                              out.push_back(id);
                              out.push_back(digestWords(values));
                            });
    return out;
  };
  bool ownership_ok = true;
  const Words before = links(ownership_ok, 0);  // replicated, all owned by rank 0
  require(ownership_ok && !before.empty(), label + ": replicated fixture hosts are valid", rank);

  std::string message;
  try {
    runtime.initializeOwnership(f.state);
  } catch (const std::exception& error) {
    message = error.what();
  }
  require(mpi.allreduceMaxUint64(message.empty() ? 0U : 1U) == 0U,
          label + ": startup placement accepted: " + message, rank);
  if (mpi.allreduceMaxUint64(message.empty() ? 0U : 1U) != 0U) return;

  ownership_ok = true;
  const Words local = links(ownership_ok, rank);
  require(mpi.allreduceMaxUint64(ownership_ok ? 0U : 1U) == 0U,
          label + ": every hosted particle shares a rank with its host cell", rank);
  // Order-independent exactly-once comparison of the (family, id, digest) set.
  std::uint64_t local_count = local.size() / 3U;
  std::uint64_t local_sum = 0U;
  for (std::size_t at = 0U; at < local.size(); at += 3U) {
    local_sum += digestWords(Words{local[at], local[at + 1U], local[at + 2U]});
  }
  std::uint64_t expected_sum = 0U;
  for (std::size_t at = 0U; at < before.size(); at += 3U) {
    expected_sum += digestWords(Words{before[at], before[at + 1U], before[at + 2U]});
  }
  require(mpi.allreduceSumUint64(local_count) == before.size() / 3U &&
              mpi.allreduceSumUint64(local_sum) == expected_sum,
          label + ": every host link survives exactly once", rank);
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
    const int rank = mpi.worldRank();
    try {
      const Shape standard{};
      if (mpi.worldSize() == 1) {
        (void)runCase(mpi, "single-rank", standard, "", nullptr);
        const std::uint64_t failures = static_cast<std::uint64_t>(g_failures);
        std::cout << "magnetized migration streaming: " << failures << " failure(s)\n";
#if COSMOSIM_ENABLE_MPI
        MPI_Finalize();
#endif
        return failures == 0U ? 0 : 1;
      }
      const Global canonical = runCase(mpi, "standard", standard, "", nullptr);
      // Cap below one logical patch record. The exact-proof index is
      // population-scale and counts against the same cap, so the cap stays
      // above it. Enough particles for several bounded commit batches.
      Shape low_cap{};
      low_cap.particles = 4000U;
      low_cap.cap_mib = 8U;
      low_cap.record_exceeds_cap = true;
      (void)runCase(mpi, "cap-below-record", low_cap, "", nullptr);
      if (mpi.worldSize() == 2) {
        // A larger population under the same cap stays within it.
        Shape more{low_cap};
        more.particles = 16000U;
        (void)runCase(mpi, "population-4x", more, "", nullptr);
      }
      Shape refused{};
      refused.cap_mib = 1U;
      refused.cap_refusal = true;
      (void)runCase(mpi, "cap-refusal", refused, "", nullptr);
      if (mpi.worldSize() == 2) {
        // Representative default cap (64 MiB) with a larger logical record.
        Shape default_cap{};
        default_cap.n = 48U;
        default_cap.record_exceeds_cap = true;
        (void)runCase(mpi, "record-above-default-cap", default_cap, "", nullptr);
      }
      Shape all_fields{};
      all_fields.all_fields = true;
      const Global all_canonical = runCase(mpi, "all-fields", all_fields, "", nullptr);
      for (const std::string& fault : {"migration_candidate_build:" + std::to_string(mpi.worldSize() - 1),
                                       std::string("migration_final_accounting:0")}) {
        (void)runCase(mpi, "all-fields-fault", all_fields, fault, &all_canonical);
      }
      Shape unmagnetized{all_fields};
      unmagnetized.magnetized = false;
      (void)runCase(mpi, "all-fields-unmagnetized", unmagnetized, "", nullptr);
      runStartupCase(mpi, "all-fields-startup");
      const std::string first = ":0";
      const std::string last = ":" + std::to_string(mpi.worldSize() - 1);
      for (const std::string& fault : {"migration_control_local_sizing" + last,
                                       "migration_control_after_exchange" + first,
                                       "migration_candidate_build" + first, "migration_candidate_build" + last,
                                       "migration_stream_send" + first, "migration_stream_receive" + last,
                                       "migration_stream_midstream" + last, "migration_proof_stream" + first,
                                       "migration_final_accounting" + first, "migration_final_accounting" + last,
                                       std::string("governor_refusal")}) {
        (void)runCase(mpi, "fault", standard, fault, &canonical);
      }
    } catch (const std::exception& error) {
      ++g_failures;
      std::cerr << "[rank " << rank << "] unexpected exception: " << error.what() << "\n";
    }
    const std::uint64_t failures = mpi.allreduceSumUint64(static_cast<std::uint64_t>(g_failures));
    if (rank == 0) std::cout << "magnetized migration streaming: " << failures << " failure(s)\n";
    g_failures = static_cast<int>(failures);
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
