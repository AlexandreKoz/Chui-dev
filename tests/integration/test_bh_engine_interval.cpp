// CHUI-RT-BH-AGN-REF-v1 V05/V07/V08 (engine-level) integration test: one
// accepted source interval of the reference BH engine on a uniform leaf patch
// followed by AGN thermal injection, through the production classes and the
// serial support exchange. Checks the closed mass/momentum ledgers, the
// disk/horizon split, the exact pending-budget debit and the restartable
// module sidecar. Order C2 adds the closed angular momentum,
// merger budget, refusal and old-schema cases.
#include "../support/test_allocation_counter.hpp"
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <numeric>
#include <utility>
#include <vector>

#include "cosmosim/physics/agn/agn_refinement_queue.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/physics/agn/agn_injection.hpp"
#include "cosmosim/physics/black_hole/bh_engine.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/black_hole/bh_lifecycle.hpp"
#include "cosmosim/physics/black_hole/bh_merger.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/physics/black_hole/bh_seed_provider.hpp"
#include "cosmosim/physics/black_hole/bh_spin.hpp"
#include "cosmosim/physics/star_formation.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

namespace p = cosmosim::physics;
namespace c = cosmosim::core;

namespace {

constexpr std::uint32_t k_n = 8U;
constexpr double k_extent = 4.0;  // kpc (code length)

c::SimulationState makeState() {
  c::SimulationState s;
  const std::size_t cells = static_cast<std::size_t>(k_n) * k_n * k_n;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.level[0] = 0;
  s.patches.first_cell[0] = 0U;
  s.patches.cell_count[0] = static_cast<std::uint32_t>(cells);
  s.patches.parent_patch_id[0] = 0U;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = k_extent;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = k_n;
  s.patches.owning_rank[0] = 0U;
  s.resizeCells(cells);
  const double dx = k_extent / k_n;
  for (std::uint32_t k = 0; k < k_n; ++k)
    for (std::uint32_t j = 0; j < k_n; ++j)
      for (std::uint32_t i = 0; i < k_n; ++i) {
        const std::size_t r = i + k_n * (j + k_n * k);
        s.cells.center_x_comoving[r] = (i + 0.5) * dx;
        s.cells.center_y_comoving[r] = (j + 0.5) * dx;
        s.cells.center_z_comoving[r] = (k + 0.5) * dx;
        s.cells.mass_code[r] = 1.0e7;
        s.cells.patch_index[r] = 0U;
        s.gas_cells.density_code[r] = 1.0e7 / (dx * dx * dx);
        s.gas_cells.internal_energy_code[r] = 1.0e4;     // (km/s)^2
        s.gas_cells.temperature_code[r] = 1.0e6;          // hot: Bondi phase
        s.gas_cells.sound_speed_code[r] = 1.0e2;
        s.gas_cells.velocity_x_peculiar[r] = 10.0;
        s.gas_cells.gas_cell_id[r] = 1U + r;
      }
  std::vector<c::GasCellIdentityRecord> ids(cells);
  for (std::uint32_t r = 0; r < cells; ++r) {
    ids[r].gas_cell_id = 1U + r;
    ids[r].local_cell_row = r;
    ids[r].owning_patch_id = 1U;
  }
  s.gas_cell_identity.assign(std::move(ids));
  s.synchronizeGasCellIdentityCompatibilityMirrors();
  s.resizeParticles(1);
  s.particles.position_x_comoving[0] = s.particles.position_y_comoving[0] = s.particles.position_z_comoving[0] = 2.0;
  s.particles.mass_code[0] = 1.0e7;
  s.particle_sidecar.particle_id[0] = 99U;
  s.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
  s.black_holes.resize(1);
  s.black_holes.particle_index[0] = 0U;
  s.black_holes.subgrid_mass_code[0] = 1.0e7;
  s.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kBlackHole)] = 1U;
  s.rebuildSpeciesIndex();
  return s;
}

double gasMass(const c::SimulationState& s) {
  return std::accumulate(s.cells.mass_code.begin(), s.cells.mass_code.end(), 0.0);
}
double gasMomentumX(const c::SimulationState& s) {
  double sum = 0.0;
  for (std::size_t r = 0; r < s.cells.size(); ++r) sum += s.cells.mass_code[r] * s.gas_cells.velocity_x_peculiar[r];
  return sum;
}
double gasEnergy(const c::SimulationState& s) {
  double sum = 0.0;
  for (std::size_t r = 0; r < s.cells.size(); ++r) {
    const double v = s.gas_cells.velocity_x_peculiar[r];
    sum += s.cells.mass_code[r] * (s.gas_cells.internal_energy_code[r] + 0.5 * v * v);
  }
  return sum;
}

void testIntervalLedgersClose() {
  auto state = makeState();
  const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
  c::PhysicsConfig physics;
  physics.enable_black_hole_agn = true;
  physics.bh_engine.model = c::BhEngineModelConfig::kReferenceV1;
  physics.bh_engine.supply_model = c::BhSupplyModelConfig::kBondi;
  physics.bh_engine.kernel_radius_min_kpc_phys = 0.5;
  physics.bh_engine.kernel_radius_max_kpc_phys = 1.5;
  physics.bh_engine.kernel_target_gas_mass_code = 5.0e7;
  physics.bh_engine.disk_viscous_time_years = 1.0e6;
  physics.bh_engine.disk_wind_loading = 0.0;
  physics.agn.model = c::AgnFeedbackModelConfig::kChannelsV1;
  physics.agn.thermal_efficiency = 0.01;
  const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
  const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(physics, units, 0.1, box, 1.0e-20));
  p::LocalBhSupportExchange exchange;
  p::BhIntervalContext ctx;
  ctx.frame = p::ProperFrameContext::isolated(units);
  ctx.time_begin_code = 0.0;
  ctx.time_end_code = 1.0e-3;
  ctx.dt_proper_code = 1.0e-3;
  ctx.interval_index = 1U;
  const double m0 = gasMass(state) + state.particles.mass_code[0];
  const double p0 = gasMomentumX(state) + state.particles.mass_code[0] * state.particles.velocity_x_peculiar[0];
  // RBA-K08: the per-cell recipient lists of the withdrawal are admitted.
  c::MemoryGovernor engine_governor{c::MemoryGovernorPolicy{}};
  ctx.memory_governor = &engine_governor;
  const auto report = engine.advanceInterval(state, ctx, exchange);
  ctx.memory_governor = nullptr;
  std::uint64_t withdrawal_bytes = 0U;
  for (const c::MemoryOwnerTelemetry& owner : engine_governor.ownerTelemetry()) {
    if (owner.label == "bh.engine.recipients") withdrawal_bytes = owner.peak_live_bytes;
  }
  CHUI_REQUIRE(withdrawal_bytes >= p::SourceTransactionBatch::bytesPerRecipient());
  CHUI_REQUIRE(engine_governor.snapshot().committed_bytes == 0U);
  CHUI_REQUIRE(report.local_black_holes == 1U);
  CHUI_REQUIRE(report.withdrawn_mass_code > 0.0);
  CHUI_REQUIRE(report.withdrawn_mass_code <= report.requested_mass_code * (1.0 + 1.0e-12));
  const double m1 = gasMass(state) + state.particles.mass_code[0] + report.mass_defect_code;
  CHUI_REQUIRE(std::abs(m1 - m0) <= 1.0e-12 * m0);  // legacy ledger: defect == 0
  const double p1 = gasMomentumX(state) + state.particles.mass_code[0] * state.particles.velocity_x_peculiar[0];
  CHUI_REQUIRE(std::abs(p1 - p0) <= 1.0e-12 * std::abs(p0));
  const p::BlackHoleEngineStore store(state);
  const p::BlackHoleEngineRecord rec = store.get(99U);
  CHUI_REQUIRE(std::abs(state.particles.mass_code[0] - rec.dynamicalMassCode()) <= 1.0e-12 * rec.dynamicalMassCode());
  CHUI_REQUIRE(rec.pending_thermal_energy_code > 0.0);
  CHUI_REQUIRE(rec.horizon_mass_code > 1.0e7);
  // Order A15: the reported interval budget carries the horizon mass gain.
  CHUI_REQUIRE(report.budgets.size() == 1U);
  CHUI_REQUIRE(std::abs(report.budgets[0].horizon_mass_increment_code - (rec.horizon_mass_code - 1.0e7)) <=
               1.0e-12 * rec.horizon_mass_code);
  CHUI_REQUIRE(report.budgets[0].horizon_mass_increment_code > 0.0);

  // AGN thermal channel: exact budget debit and energy closure.
  auto agn_physics = physics.agn;
  agn_physics.refinement_enabled = true;  // RBA-K10: the queue block is admitted too
  const p::AgnFeedbackInjector injector(agn_physics);
  p::AgnInjectionContext actx;
  actx.frame = ctx.frame;
  actx.time_end_code = ctx.time_end_code;
  actx.interval_index = 1U;
  actx.box = box;
  const double e_before = gasEnergy(state);
  const double pending = rec.pending_thermal_energy_code;
  // The owner lists are reserved first: a refusal changes nothing.
  c::MemoryGovernor tight{c::MemoryGovernorPolicy{.hard_limit_bytes = 64U}};
  actx.memory_governor = &tight;
  bool refused = false;
  try {
    (void)injector.apply(state, actx, exchange);
  } catch (const std::exception&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(gasEnergy(state) == e_before);
  CHUI_REQUIRE(p::BlackHoleEngineStore(state).get(99U).pending_thermal_energy_code == pending);
  // A budget that holds the owner lists but not the recipient cells: refused
  // before any cell or record changes (RBA-K08).
  c::MemoryGovernor lists_only{c::MemoryGovernorPolicy{.hard_limit_bytes = 4096U}};
  actx.memory_governor = &lists_only;
  std::string refusal;
  try {
    (void)injector.apply(state, actx, exchange);
  } catch (const std::exception& error) {
    refusal = error.what();
  }
  CHUI_REQUIRE(refusal.find("bh.agn_injection.recipients") != std::string::npos);
  CHUI_REQUIRE(gasEnergy(state) == e_before);
  CHUI_REQUIRE(p::BlackHoleEngineStore(state).get(99U).pending_thermal_energy_code == pending);
  c::MemoryGovernor governor{c::MemoryGovernorPolicy{}};
  actx.memory_governor = &governor;
  const auto agn = injector.apply(state, actx, exchange);
  std::uint64_t recipient_bytes = 0U;
  for (const c::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
    if (owner.label == "bh.agn_injection.recipients") recipient_bytes = owner.peak_live_bytes;
  }
  // One entry per support cell, all of it covered.
  CHUI_REQUIRE(agn.source_history.size() == 1U && agn.source_history[0].support_cells > 0.0);
  CHUI_REQUIRE(recipient_bytes == static_cast<std::uint64_t>(agn.source_history[0].support_cells) *
               p::SourceTransactionBatch::bytesPerRecipient());
  std::uint64_t owner_bytes = 0U;
  for (const c::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
    if (owner.label == "bh.agn_injection.owner_lists") owner_bytes = owner.peak_live_bytes;
  }
  std::uint64_t queue_bytes = 0U;
  for (const c::MemoryOwnerTelemetry& owner : governor.ownerTelemetry()) {
    if (owner.label == "bh.agn_injection.refinement_queue") queue_bytes = owner.peak_live_bytes;
  }
  CHUI_REQUIRE(queue_bytes == state.black_holes.size() * sizeof(p::AgnRefinementQueueRecord));
  CHUI_REQUIRE(owner_bytes > sizeof(p::BhSupportQuery) + sizeof(p::BlackHoleEngineRecord));
  CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);
  CHUI_REQUIRE(agn.sources == 1U);
  CHUI_REQUIRE(std::abs(gasEnergy(state) - e_before - pending) <= 1.0e-10 * pending);
  CHUI_REQUIRE(p::BlackHoleEngineStore(state).get(99U).pending_thermal_energy_code <= 1.0e-12 * pending);
  CHUI_REQUIRE(agn.max_energy_closure_residual <= 1.0e-10);
}

// C2: closed disk + hole system and a moving binary merger, with the Kerr spin
// model. Supply is switched off (alpha = 0) so the budgets are closed.
c::PhysicsConfig spinPhysics() {
  c::PhysicsConfig physics;
  physics.enable_black_hole_agn = true;
  physics.bh_alpha_bondi = 0.0;
  physics.bh_engine.model = c::BhEngineModelConfig::kReferenceV1;
  physics.bh_engine.supply_model = c::BhSupplyModelConfig::kBondi;
  physics.bh_engine.disk_model = c::BhDiskModelConfig::kScalarReservoir;
  physics.bh_engine.mass_ledger = c::BhMassLedgerConfig::kRelativisticDefect;
  physics.bh_engine.spin_model = c::BhSpinModelConfig::kKerrThinDisk;
  physics.bh_engine.kernel_radius_min_kpc_phys = 0.5;
  physics.bh_engine.kernel_radius_max_kpc_phys = 1.5;
  physics.bh_engine.kernel_target_gas_mass_code = 5.0e7;
  physics.bh_engine.disk_viscous_time_years = 1.0e6;
  physics.bh_engine.disk_wind_loading = 0.0;
  return physics;
}

p::BhIntervalContext spinContext(const c::UnitSystem& units) {
  p::BhIntervalContext ctx;
  ctx.frame = p::ProperFrameContext::isolated(units);
  ctx.time_begin_code = 0.0;
  ctx.time_end_code = 1.0e-3;
  ctx.dt_proper_code = 1.0e-3;
  ctx.interval_index = 1U;
  return ctx;
}

double norm3(const std::array<double, 3>& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

std::array<double, 3> totalAngularMomentum(const p::BlackHoleEngineRecord& r) {
  std::array<double, 3> t{};
  for (std::size_t k = 0; k < 3; ++k) {
    t[k] = r.disk_angular_momentum_code[k] + r.spin_angular_momentum_code[k] + r.wind_angular_momentum_code[k] +
        r.radiated_angular_momentum_code[k] + r.jet_angular_momentum_code[k] + r.untracked_angular_momentum_code[k] +
        r.merger_unresolved_angular_momentum_code[k];
  }
  return t;
}

void testDiskAndHoleAngularMomentumCloses() {
  auto state = makeState();
  const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
  const auto ctx = spinContext(units);
  const double g = ctx.frame.newtonGCode();
  const double cl = ctx.frame.speedOfLightCode();
  p::BlackHoleEngineRecord rec{};
  rec.horizon_mass_code = 1.0e7;
  rec.disk_mass_code = 1.0e5;
  const double unit_j = g * 1.0e7 / cl * 1.0e5;  // (GM/c) dm
  rec.spin_angular_momentum_code = {0.0, 0.0, 0.3 * g * 1.0e14 / cl};
  rec.disk_angular_momentum_code = {0.0, 0.0, 100.0 * unit_j};
  rec.flags = p::kBhFlagInitialized;
  state.particles.mass_code[0] = rec.dynamicalMassCode();
  p::BlackHoleEngineStore store(state);
  store.put(99U, rec);
  store.store(state);
  const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
  const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(spinPhysics(), units, 0.1, box, 1.0e-20));
  p::LocalBhSupportExchange exchange;
  const auto report = engine.advanceInterval(state, ctx, exchange);
  CHUI_REQUIRE(report.inner_mass_code > 0.0);
  const auto out = p::BlackHoleEngineStore(state).get(99U);
  const double before = rec.spin_angular_momentum_code[2] + rec.disk_angular_momentum_code[2];
  CHUI_REQUIRE(std::abs(totalAngularMomentum(out)[2] - before) <= 1.0e-10 * before);
}

// Zero, retrograde, near-maximal and tilted spins, with a disk wind, slim
// state and the no-spin model: the vector budget and the mass budget close.
void testAngularMomentumBudgetCases() {
  struct Case {
    double spin;
    std::array<double, 3> disk;  // in units of (GM/c) * 1e5
    double wind;
    bool spin_model;
    bool slim;
  };
  const std::vector<Case> cases{{0.0, {0.0, 0.0, 100.0}, 0.5, true, false},
                                {0.9, {0.0, 0.0, -0.5}, 0.0, true, false},
                                {0.998, {0.0, 0.0, 100.0}, 0.5, true, false},
                                {0.5, {60.0, -30.0, 80.0}, 0.5, true, true},
                                {0.3, {0.0, 0.0, 1.0e-3}, 0.0, true, false},
                                {0.3, {10.0, 20.0, 100.0}, 0.5, false, false}};
  for (const Case& cs : cases) {
    auto state = makeState();
    const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
    const auto ctx = spinContext(units);
    const double g = ctx.frame.newtonGCode();
    const double cl = ctx.frame.speedOfLightCode();
    p::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = 1.0e7;
    rec.disk_mass_code = 1.0e5;
    rec.spin_angular_momentum_code = {0.0, 0.0, cs.spin * g * 1.0e14 / cl};
    for (std::size_t k = 0; k < 3; ++k) rec.disk_angular_momentum_code[k] = cs.disk[k] * g * 1.0e7 / cl * 1.0e5;
    rec.flags = p::kBhFlagInitialized;
    state.particles.mass_code[0] = rec.dynamicalMassCode();
    p::BlackHoleEngineStore store(state);
    store.put(99U, rec);
    store.store(state);
    auto physics = spinPhysics();
    physics.bh_engine.disk_wind_loading = cs.wind;
    if (!cs.spin_model) physics.bh_engine.spin_model = c::BhSpinModelConfig{};
    if (cs.slim) physics.bh_engine.accretion_state_model = c::BhAccretionStateModelConfig::kThinSlimMadau2014;
    const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
    const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(physics, units, 0.1, box, 1.0e-20));
    p::LocalBhSupportExchange exchange;
    const auto report = engine.advanceInterval(state, ctx, exchange);
    const auto out = p::BlackHoleEngineStore(state).get(99U);
    const auto before = totalAngularMomentum(rec);
    const auto after = totalAngularMomentum(out);
    const double scale = norm3(rec.disk_angular_momentum_code) + norm3(rec.spin_angular_momentum_code);
    for (std::size_t k = 0; k < 3; ++k) CHUI_REQUIRE(std::abs(after[k] - before[k]) <= 1.0e-10 * scale);
    // Mass: particle + defect + pending wind already on the particle.
    CHUI_REQUIRE(std::abs(state.particles.mass_code[0] + report.mass_defect_code - rec.dynamicalMassCode()) <=
                 1.0e-12 * rec.dynamicalMassCode());
    if (cs.disk[2] == 1.0e-3) {
      CHUI_REQUIRE(report.held_inflow_mass_code > 0.0);
      CHUI_REQUIRE((out.flags & p::kBhFlagInflowLimitedByDisk) != 0U);
    }
    if (cs.spin == 0.998) CHUI_REQUIRE(norm3(out.radiated_angular_momentum_code) > 0.0);
  }
}

// Invalid input is refused before any state changes.
void testInvalidInputRefused() {
  for (int bad = 0; bad < 3; ++bad) {
    auto state = makeState();
    const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
    const auto ctx = spinContext(units);
    p::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = bad == 0 ? -1.0 : 1.0e7;
    rec.disk_mass_code = 1.0e5;
    if (bad == 1) rec.disk_angular_momentum_code[0] = std::nan("");
    if (bad == 2) rec.spin_angular_momentum_code[2] = 2.0 * ctx.frame.newtonGCode() * 1.0e14 / ctx.frame.speedOfLightCode();
    p::BlackHoleEngineStore store(state);
    store.put(99U, rec);
    store.store(state);
    const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
    const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(spinPhysics(), units, 0.1, box, 1.0e-20));
    p::LocalBhSupportExchange exchange;
    const double mass = state.particles.mass_code[0];
    const double gas = gasMass(state);
    bool refused = false;
    try {
      (void)engine.advanceInterval(state, ctx, exchange);
    } catch (const std::exception&) {
      refused = true;
    }
    CHUI_REQUIRE(refused);
    CHUI_REQUIRE(state.particles.mass_code[0] == mass && gasMass(state) == gas);
    CHUI_REQUIRE(p::BlackHoleEngineStore(state).get(99U).disk_mass_code == rec.disk_mass_code);
  }
}

// Schema-1 and schema-2 rows load with zero ledgers.
void testOldRecordSchemasLoad() {
  for (const std::uint32_t schema : {p::k_bh_engine_schema_v1, p::k_bh_engine_schema_v2, p::k_bh_engine_schema_v3}) {
    auto state = makeState();
    p::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = 1.0e7;
    rec.disk_mass_code = 3.0;
    p::BlackHoleEngineStore store(state);
    store.put(99U, rec);
    store.store(state);
    c::ModuleSidecarBlock block = *state.sidecars.find(p::k_bh_engine_module);
    block.schema_version = schema;
    block.row_stride_bytes = static_cast<std::uint32_t>(
        schema == p::k_bh_engine_schema_v1       ? p::k_bh_engine_record_v1_bytes
            : schema == p::k_bh_engine_schema_v2 ? p::k_bh_engine_record_v2_bytes
                                                 : p::k_bh_engine_record_v3_bytes);
    block.payload.resize(block.row_stride_bytes);
    state.sidecars.upsert(std::move(block));
    const auto loaded = p::BlackHoleEngineStore(state).get(99U);
    CHUI_REQUIRE(loaded.horizon_mass_code == 1.0e7 && loaded.disk_mass_code == 3.0);
    CHUI_REQUIRE(loaded.gw_energy_code == 0.0 && loaded.held_inflow_mass_code == 0.0);
    CHUI_REQUIRE(loaded.captured_metal_mass_code == 0.0 && loaded.captured_element_mass_code[0] == 0.0);
  }
}

c::SimulationState makeBinaryState(double cl, double g) {
  auto state = makeState();
  state.resizeParticles(2);
  state.black_holes.resize(2);
  p::BlackHoleEngineStore store(state);
  const double m[2] = {1.0e7, 5.0e6};
  for (std::size_t i = 0; i < 2; ++i) {
    const double sign = i == 0U ? -1.0 : 1.0;
    state.particles.position_x_comoving[i] = 2.0 + sign * 0.03;
    state.particles.position_y_comoving[i] = state.particles.position_z_comoving[i] = 2.0;
    state.particles.velocity_x_peculiar[i] = 100.0 - sign * 5.0;
    state.particles.velocity_y_peculiar[i] = 50.0 + sign * 5.0;
    state.particles.velocity_z_peculiar[i] = 20.0;
    state.particles.mass_code[i] = m[i];
    state.particle_sidecar.particle_id[i] = 99U + i;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
    state.black_holes.particle_index[i] = static_cast<std::uint32_t>(i);
    state.black_holes.subgrid_mass_code[i] = m[i];
    p::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = m[i];
    rec.spin_angular_momentum_code = {0.0, 0.0, 0.4 * g * m[i] * m[i] / cl};
    rec.flags = p::kBhFlagInitialized;
    store.put(99U + i, rec);
  }
  state.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kBlackHole)] = 2U;
  state.rebuildSpeciesIndex();
  store.store(state);
  return state;
}

void testMovingBinaryMergerBudgetCloses() {
  const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
  const auto ctx = spinContext(units);
  auto state = makeBinaryState(ctx.frame.speedOfLightCode(), ctx.frame.newtonGCode());
  auto physics = spinPhysics();
  physics.bh_engine.merger_model = c::BhMergerModelConfig::kBoundPair;
  const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
  const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(physics, units, 0.1, box, 1.0e-20));
  p::LocalBhSupportExchange exchange;
  std::array<double, 3> momentum{};
  double kinetic = 0.0;
  double mass = 0.0;
  auto velocity = [&](std::size_t i) {
    return std::array<double, 3>{state.particles.velocity_x_peculiar[i], state.particles.velocity_y_peculiar[i],
                                 state.particles.velocity_z_peculiar[i]};
  };
  for (std::size_t i = 0; i < 2; ++i) {
    const double m = state.particles.mass_code[i];
    mass += m;
    for (std::size_t k = 0; k < 3; ++k) momentum[k] += m * velocity(i)[k];
    kinetic += 0.5 * m * norm3(velocity(i)) * norm3(velocity(i));
  }
  const auto report = engine.advanceInterval(state, ctx, exchange);
  CHUI_REQUIRE(report.mergers == 1U);
  CHUI_REQUIRE(report.merger_radiated_energy_code > 0.0);
  const auto out = p::BlackHoleEngineStore(state).get(99U);
  const double cl = ctx.frame.speedOfLightCode();
  const double m_out = state.particles.mass_code[0];
  CHUI_REQUIRE(std::abs(m_out + out.gw_energy_code / (cl * cl) - mass) <= 1.0e-12 * mass);
  for (std::size_t k = 0; k < 3; ++k) {
    CHUI_REQUIRE(std::abs(m_out * velocity(0)[k] + out.gw_momentum_code[k] - momentum[k]) <=
                 1.0e-10 * norm3(momentum));
  }
  const double kinetic_out = 0.5 * m_out * norm3(velocity(0)) * norm3(velocity(0));
  CHUI_REQUIRE(std::abs(kinetic_out + out.cumulative_capture_dissipation_code - kinetic) <= 1.0e-10 * kinetic);
}

// Merger angular momentum: zero, retrograde and near-maximal spins, and head-on.
void testMergerAngularMomentumCases() {
  const double g = 1.0;
  const double cl = 100.0;
  for (const double spin : {0.0, -0.7, 0.998}) {
    for (const bool head_on : {false, true}) {
      for (const bool fit : {false, true}) {
        p::BhBinaryMergerInputs in;
        in.survivor.horizon_mass_code = in.survivor_mass_code = 2.0;
        in.absorbed.horizon_mass_code = in.absorbed_mass_code = 1.0;
        in.survivor.spin_angular_momentum_code = {0.0, 0.0, spin * g * 4.0 / cl};
        in.absorbed.spin_angular_momentum_code = {0.0, 0.0, spin * g * 1.0 / cl};
        in.relative_position_proper = {1.0, 0.0, 0.0};
        in.relative_velocity = head_on ? std::array<double, 3>{-0.5, 0.0, 0.0}
                                       : std::array<double, 3>{-0.1, 0.5, 0.2};
        in.centre_of_mass_velocity = {3.0, 2.0, 1.0};
        in.newton_g_code = g;
        in.speed_of_light_code = cl;
        in.apply_remnant_fit = fit;
        const auto out = p::mergeBlackHoleBinary(in);
        CHUI_REQUIRE(out.head_on == head_on);
        CHUI_REQUIRE(out.nr_remnant == (fit && !head_on));
        const double mu = 2.0 / 3.0;
        const auto& r = in.relative_position_proper;
        const auto& v = in.relative_velocity;
        const std::array<double, 3> orbital{mu * (r[1] * v[2] - r[2] * v[1]), mu * (r[2] * v[0] - r[0] * v[2]),
                                            mu * (r[0] * v[1] - r[1] * v[0])};
        const auto total = totalAngularMomentum(out.record);
        for (std::size_t k = 0; k < 3; ++k) {
          const double expected = orbital[k] + in.survivor.spin_angular_momentum_code[k] +
              in.absorbed.spin_angular_momentum_code[k];
          CHUI_REQUIRE(std::abs(total[k] - expected) <= 1.0e-12);
        }
        CHUI_REQUIRE(norm3(out.record.spin_angular_momentum_code) <=
                     0.998 * g * out.record.horizon_mass_code * out.record.horizon_mass_code / cl * (1.0 + 1.0e-12));
      }
    }
  }
  p::BhBinaryMergerInputs bad;
  bad.survivor.horizon_mass_code = bad.survivor_mass_code = 1.0;
  bad.absorbed.horizon_mass_code = bad.absorbed_mass_code = 1.0;
  bad.newton_g_code = 1.0;  // missing speed of light
  bool refused = false;
  try {
    (void)p::mergeBlackHoleBinary(bad);
  } catch (const std::domain_error&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
}

// Review finding 1: a disk that drains to empty must stay a valid record.
void testDrainedDiskStaysValid() {
  for (const double disk_mass : {3.0e3, 1.0e4, 7.0e4, 3.0e5}) {
    for (const double viscous_years : {1.0e3, 1.0e4}) {
      auto state = makeState();
      const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
      auto ctx = spinContext(units);
      const double g = ctx.frame.newtonGCode();
      const double cl = ctx.frame.speedOfLightCode();
      p::BlackHoleEngineRecord rec{};
      rec.horizon_mass_code = 1.0e7;
      rec.disk_mass_code = disk_mass;
      rec.flags = p::kBhFlagInitialized;
      rec.spin_angular_momentum_code = {0.0, 0.0, 0.3 * g * 1.0e14 / cl};
      rec.disk_angular_momentum_code = {0.0, 0.0, 100.0 * g * 1.0e7 / cl * disk_mass};
      state.particles.mass_code[0] = rec.dynamicalMassCode();
      p::BlackHoleEngineStore store(state);
      store.put(99U, rec);
      store.store(state);
      auto physics = spinPhysics();
      physics.bh_engine.disk_viscous_time_years = viscous_years;
      const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
      const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(physics, units, 0.1, box, 1.0e-20));
      p::LocalBhSupportExchange exchange;
      for (int i = 0; i < 20; ++i) {
        ctx.interval_index = static_cast<std::uint64_t>(i + 1);
        ctx.time_begin_code = i * 1.0e-3;
        ctx.time_end_code = (i + 1) * 1.0e-3;
        (void)engine.advanceInterval(state, ctx, exchange);
        CHUI_REQUIRE(p::BlackHoleEngineStore(state).get(99U).disk_mass_code >= 0.0);
      }
    }
  }
}

// Review finding 2: an exactly retrograde disk holding far more angular
// momentum than the hole is accreted (on the retrograde ISCO).
void testExactlyRetrogradeDiskAccretes() {
  auto in = p::BhSpinIntervalInputs{};
  in.mass_code = 1.0;
  in.newton_g_code = 1.0;
  in.speed_of_light_code = 1.0;
  in.eddington_luminosity_per_mass_code = 1.0;
  in.msun_per_mass_code = 1.0e6;
  in.myr_per_time_code = 1.0;
  in.dt_code = 1.0;
  in.spin_angular_momentum_code = {0.0, 0.0, 0.3};
  in.disk_angular_momentum_code = {0.0, 0.0, -10.0};  // |J_d| >> 2 |J|
  in.inner_mass_code = 0.02;
  const auto out = p::evolveBhSpinInterval(in);
  CHUI_REQUIRE(std::abs(out.accreted_mass_code - 0.02) <= 1.0e-12);
  CHUI_REQUIRE(out.counter_aligned);
  CHUI_REQUIRE(out.spin_angular_momentum_code[2] < 0.3);
  CHUI_REQUIRE(std::abs(out.spin_angular_momentum_code[2] + out.disk_angular_momentum_change_code[2] - 0.3) <= 1.0e-12);
}

// Review finding 3: invalid particle and record values are refused before any
// state changes.
void testInvalidParticleAndLedgerRefused() {
  for (int bad = 0; bad < 7; ++bad) {
    auto state = makeState();
    const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
    const auto ctx = spinContext(units);
    p::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = 1.0e7;
    rec.disk_mass_code = 1.0e5;
    if (bad == 4) rec.pending_thermal_energy_code = std::nan("");
    if (bad == 5) rec.gw_energy_code = std::nan("");
    if (bad == 6) rec.disk_metal_mass_code = std::nan("");
    p::BlackHoleEngineStore store(state);
    store.put(99U, rec);
    store.store(state);
    if (bad == 0) state.particles.velocity_x_peculiar[0] = std::nan("");
    if (bad == 1) state.particles.mass_code[0] = -1.0;
    if (bad == 2) state.particles.mass_code[0] = std::nan("");
    if (bad == 3) state.particles.position_y_comoving[0] = std::nan("");
    const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
    const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(spinPhysics(), units, 0.1, box, 1.0e-20));
    p::LocalBhSupportExchange exchange;
    const double mass = state.particles.mass_code[0];
    const double gas = gasMass(state);
    bool refused = false;
    try {
      (void)engine.advanceInterval(state, ctx, exchange);
    } catch (const std::exception&) {
      refused = true;
    }
    CHUI_REQUIRE(refused);
    CHUI_REQUIRE(gasMass(state) == gas);
    CHUI_REQUIRE(std::isnan(mass) || state.particles.mass_code[0] == mass);
    CHUI_REQUIRE(p::BlackHoleEngineStore(state).get(99U).mass_defect_momentum_code[0] == 0.0);
  }
}

// Decision point 3: the spin above 0.998 clipped inside the remnant fit is
// booked as radiated, not as unresolved inspiral.
void testRemnantCapExcessIsRadiated() {
  p::BhBinaryMergerInputs in;
  const double cl = 100.0;
  in.survivor.horizon_mass_code = in.survivor_mass_code = 2.0;
  in.absorbed.horizon_mass_code = in.absorbed_mass_code = 0.1;
  in.survivor.spin_angular_momentum_code = {0.0, 0.0, 0.998 * 4.0 / cl};
  in.absorbed.spin_angular_momentum_code = {0.0, 0.0, 0.998 * 0.01 / cl};
  in.relative_position_proper = {1.0, 0.0, 0.0};
  in.relative_velocity = {0.0, 0.5, 0.0};
  in.newton_g_code = 1.0;
  in.speed_of_light_code = cl;
  in.apply_remnant_fit = true;
  p::BhRemnantInputs fit;
  fit.mass1_code = 2.0;
  fit.mass2_code = 0.1;
  fit.spin1_code = in.survivor.spin_angular_momentum_code;
  fit.spin2_code = in.absorbed.spin_angular_momentum_code;
  fit.orbital_axis = {0.0, 0.0, 1.0};
  fit.newton_g_code = 1.0;
  fit.speed_of_light_code = cl;
  CHUI_REQUIRE(std::abs(p::barausseRezzollaRemnant(fit).final_spin - 0.998) <= 1.0e-12);  // the fit is clipped
  CHUI_REQUIRE(p::mergeBlackHoleBinary(in).record.radiated_angular_momentum_code[2] > 0.0);
}

// RBA-F07, through the production workflow: the AGN request is the only
// refinement trigger. Patch B (the hole, support radius 0.3 L) is wider than
// the target 0.6 L and must split; patch A does not touch the support. The
// split children have no cell centre inside the support, and the derefine pass
// must still not merge them.
void testAgnRegridRefinesAndKeepsSupport() {
  constexpr double L = 0.001;
  const std::string text =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
      "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
      "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
      "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.000000003\nmax_global_steps = 3\n"
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
      "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
      "gravity_softening = 0.00001 kpc\namr_regrid_mode = automatic\namr_max_level = 1\n"
      "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = 1.0e30\n\n[physics]\nenable_cooling = false\nenable_black_hole_agn = true\n"
      "bh_engine_model = reference_v1\nbh_supply_model = bondi\nbh_disk_viscous_time_years = 1.0e7\n"
      "bh_kernel_radius_min_kpc_phys = 0.0003\nbh_kernel_radius_max_kpc_phys = 0.0003\n"
      "bh_kernel_target_gas_mass_code = 1.0e8\nagn_feedback_model = channels_v1\n"
      "agn_thermal_mode = reservoir\nagn_thermal_delta_t_k = 1.0e12\nagn_thermal_efficiency = 0.005\n"
      "agn_refinement_enabled = true\nagn_refinement_injection_cells = 1\n\n[output]\n"
      "run_name = agn_regrid\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
      "write_restarts = false\n\n[parallel]\nmpi_ranks_expected = 1\nomp_threads = 1\ngpu_devices = 0\n"
      "deterministic_reduction = true\n";

  c::SimulationState state;
  state.resizeParticles(3);
  state.resizeCells(2);
  state.resizePatches(2);
  std::vector<c::GasCellIdentityRecord> ids;
  for (std::uint32_t k = 0; k < 2U; ++k) {
    const double density = 1.0e15;
    const double mass = density * L * L * L;
    state.patches.patch_id[k] = 9101U + k;
    state.patches.first_cell[k] = k;
    state.patches.cell_count[k] = 1U;
    state.patches.origin_x_comoving[k] = k * L;
    state.patches.extent_x_comoving[k] = state.patches.extent_y_comoving[k] = state.patches.extent_z_comoving[k] = L;
    state.patches.cell_dim_x[k] = state.patches.cell_dim_y[k] = state.patches.cell_dim_z[k] = 1U;
    state.particles.position_x_comoving[k] = (k + 0.5) * L;
    state.particles.position_y_comoving[k] = state.particles.position_z_comoving[k] = 0.5 * L;
    state.particles.mass_code[k] = mass;
    state.particle_sidecar.particle_id[k] = 9201U + k;
    state.particle_sidecar.species_tag[k] = static_cast<std::uint32_t>(c::ParticleSpecies::kGas);
    state.cells.center_x_comoving[k] = (k + 0.5) * L;
    state.cells.center_y_comoving[k] = state.cells.center_z_comoving[k] = 0.5 * L;
    state.cells.mass_code[k] = mass;
    state.cells.patch_index[k] = k;
    state.gas_cells.gas_cell_id[k] = 9301U + k;
    state.gas_cells.parent_particle_id[k] = 9201U + k;
    state.gas_cells.density_code[k] = density;
    state.gas_cells.pressure_code[k] = 1.0e3;
    state.gas_cells.internal_energy_code[k] = 1.0e-3;
    state.gas_cells.temperature_code[k] = 100.0;
    state.gas_cells.sound_speed_code[k] = 1.0e-3;
    ids.push_back({.gas_cell_id = 9301U + k, .parent_particle_id = 9201U + k,
                   .owning_patch_id = 9101U + k, .local_cell_row = k});
  }
  state.particles.position_x_comoving[2] = 1.5 * L;
  state.particles.position_y_comoving[2] = state.particles.position_z_comoving[2] = 0.5 * L;
  state.particles.mass_code[2] = 1.0e10;
  state.particle_sidecar.particle_id[2] = 9203U;
  state.particle_sidecar.species_tag[2] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
  for (std::uint32_t i = 0; i < 3U; ++i) state.particle_sidecar.sfc_key[i] = state.particle_sidecar.particle_id[i];
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kGas)] = 2;
  state.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kBlackHole)] = 1;
  state.black_holes.resize(1);
  state.black_holes.particle_index[0] = 2U;
  state.black_holes.host_cell_index[0] = 1U;
  state.black_holes.subgrid_mass_code[0] = 1.0e10;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(ids));
  // A thermal reservoir that never reaches its heating threshold, so the hole
  // has a pending mechanical budget at every step.
  {
    p::BlackHoleEngineStore store(state);
    p::BlackHoleEngineRecord record{};
    record.horizon_mass_code = 1.0e10;
    record.pending_thermal_energy_code = 1.0;
    store.put(9203U, record);
    state.sidecars.upsert(store.buildBlock(state));
  }

  const auto frozen = c::loadFrozenConfigFromString(text, "agn_regrid");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const auto report = runner.run("integration_outputs/agn_regrid",
      cosmosim::workflows::ReferenceWorkflowOptions{.dt_time_code = 1.0e-9, .write_outputs = false,
                                                    .initial_state_override = &state, .max_steps_override = 3U});
  std::fprintf(stderr, "AGN regrid: %llu gas cells\n", static_cast<unsigned long long>(report.local_cell_count));
  CHUI_REQUIRE(report.local_cell_count == 9U);
}

// Arms the allocation counter at every vote, so the count after
// advanceInterval() is what was allocated after the last one.
class VoteCountingExchange final : public p::BhSupportExchange {
 public:
  std::vector<p::BhSupportQuery> routeQueries(std::span<const p::BhSupportQuery> q) override {
    return m_local.routeQueries(q);
  }
  std::vector<p::BhSupportReply> returnReplies(std::span<const p::BhSupportReply> r) override {
    return m_local.returnReplies(r);
  }
  bool allAgree(bool local_ok) override {
    chui_test::armAllocationCounter();
    return local_ok;
  }
  std::uint32_t worldRank() const noexcept override { return 0U; }

 private:
  p::LocalBhSupportExchange m_local;
};

// RBA-F06: withdrawal, owner records and sidecar publish with no allocation
// after the unanimous vote.
void testNoAllocationAfterWithdrawalVote() {
  auto state = makeState();
  const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
  const auto ctx = spinContext(units);
  auto physics = spinPhysics();
  physics.bh_alpha_bondi = 100.0;
  const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
  const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(physics, units, 0.1, box, 1.0e-20));
  VoteCountingExchange exchange;
  const auto report = engine.advanceInterval(state, ctx, exchange);
  const std::size_t allocations = chui_test::disarmAllocationCounter();
  CHUI_REQUIRE(report.withdrawn_mass_code > 0.0);
  CHUI_REQUIRE(!report.touched_gas_rows.empty());
  CHUI_REQUIRE(allocations == 0U);
}

// RBA-K08: the per-black-hole lists and the friction samples (which grow with
// the particles inside the friction sphere) are reserved before they are built,
// and a refusal leaves the state unchanged.
void testEngineBuffersAreReserved() {
  const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
  auto physics = spinPhysics();
  physics.bh_alpha_bondi = 100.0;
  physics.bh_engine.dynamics_model = c::BhDynamicsModelConfig::kUnresolvedChandrasekhar;
  physics.bh_engine.df_neighbor_count = 8U;
  const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
  const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(physics, units, 0.1, box, 1.0e-20));
  constexpr std::size_t k_matter = 64U;
  std::uint64_t recipient_bytes = 0U;
  const auto makeFrictionState = [&] {
    auto state = makeState();
    state.resizeParticles(1U + k_matter);
    for (std::size_t p = 1; p <= k_matter; ++p) {
      state.particles.position_x_comoving[p] = 2.0 + 1.0e-3 * static_cast<double>(p);
      state.particles.position_y_comoving[p] = state.particles.position_z_comoving[p] = 2.0;
      state.particles.velocity_x_peculiar[p] = static_cast<double>(p % 7U);
      state.particles.mass_code[p] = 1.0e5;
      state.particle_sidecar.particle_id[p] = 100U + p;
      state.particle_sidecar.species_tag[p] = static_cast<std::uint32_t>(c::ParticleSpecies::kDarkMatter);
      state.particle_sidecar.owning_rank[p] = 0U;
    }
    state.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kDarkMatter)] = k_matter;
    state.rebuildSpeciesIndex();
    return state;
  };
  {
    auto state = makeFrictionState();
    c::MemoryGovernor governor(c::MemoryGovernorPolicy{.hard_limit_bytes = 1U << 26});
    auto ctx = spinContext(units);
    ctx.memory_governor = &governor;
    p::LocalBhSupportExchange exchange;
    (void)engine.advanceInterval(state, ctx, exchange);
    std::uint64_t owner_lists = 0U;
    std::uint64_t samples = 0U;
    for (const auto& owner : governor.ownerTelemetry()) {
      if (owner.label == "bh.engine.owner_lists") owner_lists = owner.peak_live_bytes;
      if (owner.label == "bh.engine.friction_samples") samples = owner.peak_live_bytes;
      if (owner.label == "bh.engine.recipients") recipient_bytes = owner.peak_live_bytes;
    }
    CHUI_REQUIRE(owner_lists > 0U);
    // Each of the 64 matter particles is matched once and may be answered once.
    CHUI_REQUIRE(samples == 2U * k_matter * 56U);  // 56 B per sample, ranked and answered
  }
  // A budget that holds the lists, the per-hole ones and the recipient cells,
  // but not the samples.
  auto state = makeFrictionState();
  const double mass_before = state.particles.mass_code[0];
  const double energy_before = gasEnergy(state);
  c::MemoryGovernor governor(c::MemoryGovernorPolicy{.hard_limit_bytes = 4096U + recipient_bytes});
  auto ctx = spinContext(units);
  ctx.memory_governor = &governor;
  p::LocalBhSupportExchange exchange;
  bool refused = false;
  try {
    (void)engine.advanceInterval(state, ctx, exchange);
  } catch (const p::BhCollectiveFailure& failure) {
    refused = failure.phase() == "bh.friction.sample";
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(state.particles.mass_code[0] == mass_before);
  CHUI_REQUIRE(gasEnergy(state) == energy_before);
}

// RBA-F06: the owner check refuses a postimage that lost any conserved
// quantity, and accepts the one that did not.
void testAccretionOwnerCheckCatchesAWrongRecord() {
  p::BhAccretionOwnerImage good;
  good.before.horizon_mass_code = 1.0e7;
  good.particle_mass_before_code = 1.0e7;
  good.withdrawn.mass_code = 1.0e3;
  good.withdrawn.total_energy_code = 5.0e6;
  good.withdrawn.momentum_code = {1.0e4, 0.0, 0.0};
  good.withdrawn.angular_momentum_code = {0.0, 0.0, 2.0e5};
  good.withdrawn.element_mass_code[0] = 7.6e2;
  good.withdrawn.metal_mass_code = 2.0e1;
  good.after = good.before;
  good.after.disk_mass_code = 1.0e3;
  good.after.cumulative_captured_gas_energy_code = 5.0e6;
  good.after.disk_angular_momentum_code = {0.0, 0.0, 2.0e5};
  good.after.disk_element_mass_code[0] = 7.6e2;
  good.after.disk_metal_mass_code = 2.0e1;
  good.velocity_after = {1.0e4 / 1.0001e7, 0.0, 0.0};
  std::string failure;
  CHUI_REQUIRE(p::bhAccretionOwnerCloses(good, nullptr, &failure));
  const auto refused = [&](auto&& damage, const char* what) {
    p::BhAccretionOwnerImage bad = good;
    damage(bad);
    failure.clear();
    CHUI_REQUIRE(!p::bhAccretionOwnerCloses(bad, nullptr, &failure));
    CHUI_REQUIRE(failure.find(what) != std::string::npos);
  };
  refused([](auto& i) { i.after.disk_mass_code -= 1.0; }, "mass");
  refused([](auto& i) { i.after.cumulative_captured_gas_energy_code -= 1.0; }, "energy");
  refused([](auto& i) { i.velocity_after[0] *= 0.999; }, "momentum");
  refused([](auto& i) { i.after.disk_angular_momentum_code[2] *= 0.999; }, "angular momentum");
  refused([](auto& i) { i.after.disk_element_mass_code[0] -= 1.0; }, "element");
  refused([](auto& i) { i.after.disk_metal_mass_code -= 1.0; }, "metal");
}

// Order C6: fails the `fail_at`-th vote, standing in for a peer rank that
// failed at that stage.
class FailingVoteExchange final : public p::BhSupportExchange {
 public:
  explicit FailingVoteExchange(int fail_at) : m_fail_at(fail_at) {}
  std::vector<p::BhSupportQuery> routeQueries(std::span<const p::BhSupportQuery> q) override {
    return m_local.routeQueries(q);
  }
  std::vector<p::BhSupportReply> returnReplies(std::span<const p::BhSupportReply> r) override {
    return m_local.returnReplies(r);
  }
  bool allAgree(bool local_ok) override { return local_ok && m_votes++ != m_fail_at; }
  std::uint32_t worldRank() const noexcept override { return 0U; }
  [[nodiscard]] bool fired() const noexcept { return m_votes > m_fail_at; }

 private:
  p::LocalBhSupportExchange m_local;
  int m_fail_at = 0;
  int m_votes = 0;
};

c::SimulationState makeSeedingState() {
  auto state = makeState();
  p::BlackHoleEngineStore store(state);
  p::BlackHoleEngineRecord rec{};
  rec.horizon_mass_code = 1.0e7;
  rec.flags = p::kBhFlagInitialized;
  store.put(99U, rec);
  store.store(state);
  const auto layout = p::CompositionLayout::make({});
  state.gas_composition.configure(layout.descriptor(), state.cells.size());
  for (std::size_t r = 0; r < state.cells.size(); ++r) {
    const double m = state.cells.mass_code[r];
    state.gas_composition.setValue(layout.elementLane(p::ChemicalElement::kH), r, 0.74 * m);
    state.gas_composition.setValue(layout.elementLane(p::ChemicalElement::kO), r, 0.02 * m);
    state.gas_cells.metal_mass_code[r] = 0.02 * m;
  }
  return state;
}

std::array<double, 4> gasInventory(const c::SimulationState& state) {
  const auto layout = p::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  std::array<double, 4> total{};
  for (std::size_t r = 0; r < state.cells.size(); ++r) {
    total[0] += state.cells.mass_code[r];
    total[1] += state.gas_composition.value(layout.elementLane(p::ChemicalElement::kH), r);
    total[2] += state.gas_composition.value(layout.elementLane(p::ChemicalElement::kO), r);
    total[3] += state.gas_cells.metal_mass_code[r];
  }
  return total;
}

// What seeding takes from the gas is on the new BH: mass, elements, metals.
// A failed vote at any stage leaves state and scheduler untouched.
void testSeedingCarriesCompositionAndIsAtomic() {
  p::BhHaloSeedCandidate candidate;
  candidate.halo_key = 7U;
  candidate.halo_mass_code = 1.0e12;
  p::BhSeedingParameters par;
  par.halo_mass_threshold_code = 1.0;
  par.seed_mass_code = 1.0e5;
  for (int fail_at = 0;; ++fail_at) {
    auto state = makeSeedingState();
    candidate.donor_gas_cell_id = state.gas_cells.gas_cell_id[3];
    const auto before = gasInventory(state);
    const auto block = state.sidecars.find(p::k_bh_engine_module)->payload;
    c::HierarchicalTimeBinScheduler scheduler(2);
    scheduler.reset(1U, 0U, 0U);
    p::LocalParticleIdRegistry registry;
    FailingVoteExchange exchange(fail_at);
    bool threw = false;
    try {
      auto prepared = p::prepareHaloSeeding(state, {&candidate, 1}, par, 1U, 1U, 0.0, registry, exchange, &scheduler);
      p::publishHaloSeeding(state, prepared, &scheduler);
    } catch (const std::exception&) {
      threw = true;
    }
    CHUI_REQUIRE(threw == exchange.fired());
    if (threw) {
      CHUI_REQUIRE(gasInventory(state) == before);
      CHUI_REQUIRE(state.particles.size() == 1U && state.black_holes.size() == 1U);
      CHUI_REQUIRE(state.sidecars.find(p::k_bh_engine_module)->payload == block);
      CHUI_REQUIRE(scheduler.elementCount() == 1U);
      continue;
    }
    CHUI_REQUIRE(fail_at >= 3);  // select, stage and publish_prepare all vote
    CHUI_REQUIRE(state.particles.size() == 2U && scheduler.elementCount() == 2U);
    const auto after = gasInventory(state);
    const auto record = p::BlackHoleEngineStore(state).get(state.particle_sidecar.particle_id[1]);
    const std::array<double, 4> gained{
        state.particles.mass_code[1],
        record.captured_element_mass_code[static_cast<std::size_t>(p::ChemicalElement::kH)],
        record.captured_element_mass_code[static_cast<std::size_t>(p::ChemicalElement::kO)],
        record.captured_metal_mass_code};
    for (std::size_t i = 0; i < 4; ++i) {
      CHUI_REQUIRE(gained[i] > 0.0 && std::abs(before[i] - after[i] - gained[i]) <= 1.0e-12 * before[i]);
    }
    CHUI_REQUIRE(record.disk_metal_mass_code == 0.0 && record.disk_mass_code == 0.0);
    break;
  }
}

// A failed vote at any stage of a merging interval leaves both holes in place.
void testMergerVoteFailureKeepsBothHoles() {
  const auto units = c::makeUnitSystem("kpc", "msun", "km_s");
  const auto ctx = spinContext(units);
  auto physics = spinPhysics();
  physics.bh_engine.merger_model = c::BhMergerModelConfig::kBoundPair;
  const p::PeriodicBox box{{k_extent, k_extent, k_extent}, true};
  const p::BlackHoleEngine engine(p::makeBlackHoleEngineParameters(physics, units, 0.1, box, 1.0e-20));
  int refused = 0;
  for (int fail_at = 0;; ++fail_at) {
    auto state = makeBinaryState(ctx.frame.speedOfLightCode(), ctx.frame.newtonGCode());
    FailingVoteExchange exchange(fail_at);
    bool threw = false;
    try {
      (void)engine.advanceInterval(state, ctx, exchange);
    } catch (const std::exception&) {
      threw = true;
    }
    // Not every vote is a failure vote: the pair-arbitration convergence vote
    // only repeats a round when answered "no".
    CHUI_REQUIRE(!threw || exchange.fired());
    if (!threw) {
      CHUI_REQUIRE(state.particles.size() == 1U);
      if (!exchange.fired()) break;
      continue;
    }
    ++refused;
    CHUI_REQUIRE(state.particles.size() == 2U && state.black_holes.size() == 2U);
    const p::BlackHoleEngineStore store(state);
    CHUI_REQUIRE(store.has(99U) && store.has(100U));
    CHUI_REQUIRE(p::retiredParticleIds(state).empty());
  }
  CHUI_REQUIRE(refused >= 3);
}

}  // namespace

int main(int argc, char** argv) {
  testAccretionOwnerCheckCatchesAWrongRecord();
  testNoAllocationAfterWithdrawalVote();
  testEngineBuffersAreReserved();
  testIntervalLedgersClose();
  testDiskAndHoleAngularMomentumCloses();
  testAngularMomentumBudgetCases();
  testInvalidInputRefused();
  testOldRecordSchemasLoad();
  testMovingBinaryMergerBudgetCloses();
  testMergerAngularMomentumCases();
  testSeedingCarriesCompositionAndIsAtomic();
  testMergerVoteFailureKeepsBothHoles();
  testAgnRegridRefinesAndKeepsSupport();
  const std::string only = argc > 1 ? argv[1] : "";
  if (only.empty() || only == "drain") testDrainedDiskStaysValid();
  if (only.empty() || only == "retro") testExactlyRetrogradeDiskAccretes();
  if (only.empty() || only == "invalid") testInvalidParticleAndLedgerRefused();
  if (only.empty() || only == "cap") testRemnantCapExcessIsRadiated();
  return 0;
}
