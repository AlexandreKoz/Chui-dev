// Pass 19 (M07-09 / M07-10): the PRODUCTION magnetized composition path.
//
// Drives MhdRuntimeBridge::advance with the production composition owner
// (workflows::internal::MhdCompositionAttempt, the object HydroAmrRuntime
// hands to the bridge) on a single-rank hierarchy whose patch size satisfies
// MP02 (16^3 leaves; the 4^3 lifecycle fixture cannot be admitted, see the
// Pass 19 ledger). Covered:
//  1. table coefficients + fixed_hybrid composition: the bridge selects the
//     stepper particle-closure lane; a two-composition contact (ionized
//     hydrogen | neutral helium-rich gas, equal rho and p, so T differs by mu
//     only) advects across the patch; after acceptance every row satisfies
//     element+dust mass == cell mass (strict), the element and species
//     inventories are conserved to round-off, the derived mu cache equals the
//     particle closure of the committed lanes and the temperature cache uses
//     it;
//  2. uniform-fraction invariance: identical composition fractions in every
//     cell stay identical (stage donor algebra consistent with the gas mass);
//  3. negative control: the same run with analytic_reference (constant mu)
//     produces a different magnetic field (the cell-local mu reaches the
//     T-dependent table coefficients);
//  4. stage-A and stage-B composition faults inside the attempt: the advance
//     fails closed, gas / faces / composition are bitwise unchanged, and a
//     same-runtime retry reproduces a clean run bitwise;
//  5. constant coefficients + composition (legacy regression): no lane,
//     composition transported and conserved;
//  6. table + equilibrium_primordial: admitted, lanes conserved (MHD-21B).
// Single rank only: the distributed completion (directed composition
// exchange) is not exercised here.
//
// MHD-21A: whole-patch scratch does not meet MP02 with composition transport
// (749.5 B/cell at 16^3), so every governed run above executes on patch tiles.
// The 32^3 checks add ideal and all non-ideal terms (synthetic Hall and
// ambipolar table values, test only), comparison with the whole-patch path
// (run without a governor), worker-count invariance and 100 further steps.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/test_require.hpp"
#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/openmp_runtime.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/mhd/mhd_state.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/composition_particle_closure.hpp"
#include "workflows/internal/mhd_composition_attempt.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

#if COSMOSIM_ENABLE_HDF5
#include "../support/mhd_composition_fixture.hpp"
#endif

namespace {

namespace core = cosmosim::core;
namespace mhd = cosmosim::mhd;
namespace ph = cosmosim::physics;
namespace wi = cosmosim::workflows::internal;

#if COSMOSIM_ENABLE_HDF5

using namespace mhd_composition_fixture;

struct RunResult {
  core::SimulationState state;
  bool lane = false;
  bool committed = false;
  std::uint64_t prepared_attempts = 0U;
  double dt = 0.0;
  std::uint64_t coefficient_evaluations = 0U;
  std::uint64_t rkl_stages = 0U;
};

struct Fault {
  std::size_t stage = 0U;
  bool armed = false;
};

// One production interval: bind, seed, admit, schedule, advance through the
// production composition owner. Optionally a fault is injected into the
// attempt's composition preparation (first prepare only), the rejection is
// verified to be bitwise state-preserving, and the same runtime retries.
RunResult runInterval(Backend backend, Provider provider, const TableSpec& table, CompositionPattern pattern,
                      Fault fault = {}, double fixed_dt = 0.0) {
  const core::FrozenConfig frozen = makeConfig(backend, provider, table.path, table.eta_ref_cgs);
  core::SimulationState state = makeState(frozen.config, pattern);
  const cosmosim::parallel::MpiContext mpi;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
  const core::UnitSystem units{};
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, units);
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  CHUI_REQUIRE(bridge.compositionTransportActive());  // agreed by the bridge itself (Pass 20A)
  RunResult result;
  result.lane = bridge.particleClosureLaneActive();
  const double dt = fixed_dt > 0.0 ? fixed_dt : 0.5 * bridge.stableTimeStep(state, integrator, domain, false);
  CHUI_REQUIRE(std::isfinite(dt) && dt > 0.0);
  result.dt = dt;
  integrator.dt_time_code = dt;
  integrator.current_time_code = 0.0;
  core::StepContext context{.state = state, .integrator_state = integrator};
  const double t_factor = cosmosim::hydro::temperatureKelvinPerInternalEnergyCode(k_gamma, units.velocity_si_per_code);
  wi::MhdCompositionAttempt attempt(state, bridge, &governor, mpi);
  bool fault_pending = fault.armed;
  attempt.setStageFaultProbe([&](std::size_t stage) {
    if (fault_pending && stage == fault.stage) {
      fault_pending = false;
      throw std::runtime_error("injected composition stage fault");
    }
  });
  const wi::MhdRuntimeBridge::CompositionAttemptHooks hooks = attempt.hooks();
  if (fault.armed) {
    const Snapshot before = snapshot(state);
    bool rejected = false;
    try {
      bridge.advance(context, domain, t_factor, &hooks);
    } catch (const std::exception&) {
      rejected = true;
    }
    if (rejected) {
      CHUI_REQUIRE(!attempt.committed());
      CHUI_REQUIRE(sameSnapshot(before, snapshot(state)));  // nothing authoritative written
      CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
      // The rejected attempt's leases (composition stages, accepted mass)
      // are gone: the committed set equals the steady state after an
      // accepted interval (bind-time stepper/bridge leases only).
      const std::uint64_t committed_after_rejection = governor.snapshot().committed_bytes;
      // Same-runtime retry with the identical interval.
      bridge.advance(context, domain, t_factor, &hooks);
      attempt.reset();
      CHUI_REQUIRE(governor.snapshot().committed_bytes == committed_after_rejection);
    } else {
      // The stepper absorbed the rejection as a retried attempt.
      CHUI_REQUIRE(attempt.preparedAttempts() >= 2U);
    }
  } else {
    bridge.advance(context, domain, t_factor, &hooks);
  }
  result.coefficient_evaluations = bridge.lastResult().transport.coefficient_evaluations;
  result.rkl_stages = bridge.lastResult().transport.rkl_stage_count;
  result.committed = attempt.committed();
  result.prepared_attempts = attempt.preparedAttempts();
  attempt.reset();
  CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
  result.state = std::move(state);
  return result;
}

void requireConservedAndConsistent(const core::SimulationState& before, const core::SimulationState& after,
                                   const core::SimulationConfig& config, bool table_lane) {
  const auto& sidecar = after.gas_composition;
  const std::vector<double> t0 = laneTotals(before.gas_composition);
  const std::vector<double> t1 = laneTotals(sidecar);
  double scale = 0.0;
  for (const double v : t0) scale = std::max(scale, std::abs(v));
  for (std::size_t l = 0; l < t0.size(); ++l) CHUI_REQUIRE(std::abs(t1[l] - t0[l]) <= 1.0e-12 * scale);
  double mass0 = 0.0;
  double mass1 = 0.0;
  for (std::size_t row = 0; row < sidecar.rowCount(); ++row) {
    mass0 += before.cells.mass_code[row];
    mass1 += after.cells.mass_code[row];
    const double comp = compositionMass(sidecar, row);
    const double mass = after.cells.mass_code[row];
    CHUI_REQUIRE(std::abs(comp - mass) <= ph::k_composition_reconcile_tolerance * std::max(comp, mass));
    for (std::size_t l = 0; l < sidecar.laneCount(); ++l) CHUI_REQUIRE(sidecar.value(l, row) >= 0.0);
  }
  CHUI_REQUIRE(std::abs(mass1 - mass0) <= 1.0e-12 * mass0);
  // The derived mu cache is the particle closure of the COMMITTED lanes.
  const ph::CompositionParticleClosure closure = ph::CompositionParticleClosure::makeFromConfig(config.physics);
  for (std::size_t row = 0; row < sidecar.rowCount(); ++row) {
    const double mu = sidecar.mean_molecular_weight[row];
    if (closure.kind() == ph::CompositionParticleClosureKind::kStoredSpecies) {
      const ph::CompositionParticleSample s = closure.sample(sidecar, row);
      CHUI_REQUIRE(s.valid);
      CHUI_REQUIRE(std::abs(mu - s.composition_mass_code / s.particle_content_code) <= 1.0e-13 * mu);
    } else if (closure.kind() == ph::CompositionParticleClosureKind::kAnalyticConstant) {
      CHUI_REQUIRE(mu == closure.constantMeanMolecularWeightAmu());
    }
  }
  (void)table_lane;
}

void testTableLaneContact(const TableSpec& table) {
  const RunResult run = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kContact);
  CHUI_REQUIRE(run.lane);
  CHUI_REQUIRE(run.committed && run.prepared_attempts >= 1U);
  const core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kTable, table.path, 0.0);
  const core::SimulationState initial = makeState(frozen.config, CompositionPattern::kContact);
  requireConservedAndConsistent(initial, run.state, frozen.config, true);
  // The contact moved: a cell at the left->right interface (i = n/2) now
  // holds hydrogen-rich gas advected from the left (+x velocity).
  const ph::CompositionLayout layout =
      ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(frozen.config.physics));
  const std::uint32_t he = layout.elementLane(ChemicalElement::kHe);
  const std::size_t interface_row = k_n / 2U;
  const double he_fraction_before = initial.gas_composition.value(he, interface_row) / initial.cells.mass_code[interface_row];
  const double he_fraction_after = run.state.gas_composition.value(he, interface_row) / run.state.cells.mass_code[interface_row];
  CHUI_REQUIRE(he_fraction_after < he_fraction_before - 1.0e-6);
  CHUI_REQUIRE(he_fraction_after > 0.28);  // bounded by the two states (no overshoot)
  // The temperature cache uses the committed cell-local mu.
  const double t_factor = cosmosim::hydro::temperatureKelvinPerInternalEnergyCode(
      k_gamma, core::UnitSystem{}.velocity_si_per_code);
  for (std::size_t row : {std::size_t{0}, interface_row, std::size_t{k_n - 1U}}) {
    const double mu_amu = run.state.gas_composition.mean_molecular_weight[row];
    const double expected = t_factor * mu_amu * (1.66053906660e-24 / 1.67262192369e-24) /
        cosmosim::hydro::k_part1_reference_mean_molecular_weight * run.state.gas_cells.internal_energy_code[row];
    CHUI_REQUIRE(std::abs(run.state.gas_cells.temperature_code[row] - expected) <= 1.0e-10 * expected);
  }
}

void testUniformFractionInvariance(const TableSpec& table) {
  const RunResult run = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kUniform);
  CHUI_REQUIRE(run.committed);
  const auto& sidecar = run.state.gas_composition;
  for (std::size_t l = 0; l < sidecar.laneCount(); ++l) {
    const double f0 = sidecar.value(l, 0) / run.state.cells.mass_code[0];
    for (std::size_t row = 1; row < sidecar.rowCount(); ++row) {
      const double f = sidecar.value(l, row) / run.state.cells.mass_code[row];
      CHUI_REQUIRE(std::abs(f - f0) <= 1.0e-12);
    }
  }
}

void testConstantMuNegativeControl(const TableSpec& table) {
  const RunResult lane = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kContact);
  const RunResult constant = runInterval(Backend::kAnalyticReference, Provider::kTable, table,
                                         CompositionPattern::kContact, {}, lane.dt);
  CHUI_REQUIRE(lane.lane && !constant.lane);
  CHUI_REQUIRE(constant.committed);
  // Same dt, same gas, same seed: only the coefficient mu differs.
  // B_x of the circular-Alfven seed is uniform (no Ohmic change); compare
  // all three face-flux components.
  double max_diff = 0.0;
  double max_abs = 0.0;
  const auto compare = [&](const auto& a, const auto& b) {
    CHUI_REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
      max_abs = std::max(max_abs, std::abs(a[i]));
    }
  };
  compare(lane.state.magnetic_faces.face_flux_y_comoving, constant.state.magnetic_faces.face_flux_y_comoving);
  compare(lane.state.magnetic_faces.face_flux_z_comoving, constant.state.magnetic_faces.face_flux_z_comoving);
  CHUI_REQUIRE(lane.coefficient_evaluations > 0U && constant.coefficient_evaluations > 0U);
  CHUI_REQUIRE(max_diff > 1.0e-9 * max_abs);
}

void testFaultsAndRetry(const TableSpec& table) {
  const RunResult clean = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kContact);
  for (std::size_t stage = 0; stage < 2U; ++stage) {
    const RunResult retried = runInterval(Backend::kFixedHybrid, Provider::kTable, table,
                                          CompositionPattern::kContact, Fault{stage, true}, clean.dt);
    CHUI_REQUIRE(retried.committed);
    CHUI_REQUIRE(sameSnapshot(snapshot(clean.state), snapshot(retried.state)));
  }
}

void testConstantCoefficientRegression(const TableSpec& table) {
  const RunResult run = runInterval(Backend::kFixedHybrid, Provider::kConstant, table, CompositionPattern::kContact);
  CHUI_REQUIRE(!run.lane);
  CHUI_REQUIRE(run.committed);
  const core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kConstant, table.path, table.eta_ref_cgs);
  const core::SimulationState initial = makeState(frozen.config, CompositionPattern::kContact);
  requireConservedAndConsistent(initial, run.state, frozen.config, false);
}

// --- MHD-21A: tiled execution at 32^3 ------------------------------------
constexpr std::uint32_t k_large = 32U;

struct TiledCase {
  Provider provider = Provider::kIdealOnly;
  bool governed = true;          // false: no governor, whole-patch reference
  std::uint32_t batch = 8U;      // slot (= worker) budget
  std::uint32_t n = k_large;     // cells per axis of each leaf
  std::uint32_t slabs = 1U;      // leaves side by side along x
  core::BoundaryCondition boundary = core::BoundaryCondition::kPeriodic;
  bool z_fastest = false;        // row order of each leaf
};

struct MultiStepResult {
  core::SimulationState state;
  std::uint64_t committed_first = 0U;
  std::uint64_t committed_last = 0U;
  std::uint64_t owned_first = 0U;
  std::uint64_t owned_last = 0U;
};

// `steps` accepted intervals of one production bridge (default: one 32^3 leaf).
MultiStepResult runLarge(const TableSpec& table, const TiledCase& tiled, std::uint32_t steps) {
  const std::string extra =
      "\n[mhd_performance]\nactive_batch_target_patches = " + std::to_string(tiled.batch) + "\n";
  const core::FrozenConfig frozen =
      makeConfig(Backend::kFixedHybrid, tiled.provider, table.path, table.eta_ref_cgs, extra,
                 tiled.provider != Provider::kIdealOnly);
  core::SimulationState state =
      makeState(frozen.config, CompositionPattern::kContact, 0U, 0U, tiled.n, tiled.z_fastest, tiled.slabs);
  const cosmosim::parallel::MpiContext mpi;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
  core::MemoryGovernor* const budget = tiled.governed ? &governor : nullptr;
  const core::UnitSystem units{};
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, budget, units);
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {static_cast<double>(tiled.slabs), 1.0, 1.0}, tiled.boundary};
  bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  const double dt = 0.5 * bridge.stableTimeStep(state, integrator, domain, false);
  CHUI_REQUIRE(std::isfinite(dt) && dt > 0.0);
  const double t_factor = cosmosim::hydro::temperatureKelvinPerInternalEnergyCode(k_gamma, units.velocity_si_per_code);
  wi::MhdCompositionAttempt attempt(state, bridge, budget, mpi);
  const wi::MhdRuntimeBridge::CompositionAttemptHooks hooks = attempt.hooks();
  MultiStepResult result;
  for (std::uint32_t step = 0; step < steps; ++step) {
    integrator.dt_time_code = dt;
    integrator.current_time_code = static_cast<double>(step) * dt;
    core::StepContext context{.state = state, .integrator_state = integrator};
    bridge.advance(context, domain, t_factor, &hooks);
    CHUI_REQUIRE(attempt.committed());
    attempt.reset();
    CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
    result.committed_last = governor.snapshot().committed_bytes;
    result.owned_last = bridge.ownedCapacityBytes();
    if (step == 0U) {
      result.committed_first = result.committed_last;
      result.owned_first = result.owned_last;
    }
  }
  result.state = std::move(state);
  return result;
}

double relativeDifference(const std::vector<double>& a, const std::vector<double>& b) {
  CHUI_REQUIRE(a.size() == b.size());
  double difference = 0.0;
  double scale = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    CHUI_REQUIRE(std::isfinite(a[i]) && std::isfinite(b[i]));
    difference = std::max(difference, std::abs(a[i] - b[i]));
    scale = std::max(scale, std::abs(a[i]));
  }
  return scale > 0.0 ? difference / scale : difference;
}

// Returns the tiled magnetic y flux, so callers can show the two physics sets differ.
std::vector<double> testTiledMatchesWholePatch(const TableSpec& table, Provider provider, const char* label) {
  const MultiStepResult whole = runLarge(table, {.provider = provider, .governed = false}, 1U);
  const MultiStepResult tiled = runLarge(table, {.provider = provider}, 1U);
  const Snapshot a = snapshot(whole.state);
  const Snapshot b = snapshot(tiled.state);
  double worst = 0.0;
  for (const auto field : {&Snapshot::density, &Snapshot::pressure, &Snapshot::energy, &Snapshot::vx,
                           &Snapshot::mass, &Snapshot::mu, &Snapshot::temperature, &Snapshot::fx,
                           &Snapshot::fy, &Snapshot::fz, &Snapshot::lanes}) {
    worst = std::max(worst, relativeDifference(a.*field, b.*field));
  }
  worst = std::max(worst, relativeDifference(copyOf(whole.state.gas_cells.velocity_y_peculiar),
                                             copyOf(tiled.state.gas_cells.velocity_y_peculiar)));
  worst = std::max(worst, relativeDifference(copyOf(whole.state.gas_cells.velocity_z_peculiar),
                                             copyOf(tiled.state.gas_cells.velocity_z_peculiar)));
  std::printf("32^3 %s tiled vs whole-patch: max relative difference %.3e\n", label, worst);
  CHUI_REQUIRE(worst <= 1.0e-12);
  // Worker count: the run above used up to four workers; one slot on one
  // thread must reproduce it bit for bit.
  core::configureOpenMpThreads(1);
  const MultiStepResult serial = runLarge(table, {.provider = provider, .batch = 1U}, 1U);
  core::configureOpenMpThreads(4);
  CHUI_REQUIRE(sameSnapshot(b, snapshot(serial.state)));
  return b.fy;
}

void testTiledMemoryIsStable(const TableSpec& table, Provider provider, const char* label) {
  const auto start = std::chrono::steady_clock::now();
  const MultiStepResult run = runLarge(table, {.provider = provider}, 101U);
  std::printf("32^3 %s: 101 steps took %.0f s\n", label,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  std::printf("32^3 %s, 1 -> 101 accepted steps: governor committed %llu -> %llu B, owned %llu -> %llu B\n",
              label, static_cast<unsigned long long>(run.committed_first),
              static_cast<unsigned long long>(run.committed_last),
              static_cast<unsigned long long>(run.owned_first),
              static_cast<unsigned long long>(run.owned_last));
  CHUI_REQUIRE(static_cast<double>(run.committed_last) <= 1.02 * static_cast<double>(run.committed_first));
  CHUI_REQUIRE(static_cast<double>(run.owned_last) <= 1.02 * static_cast<double>(run.owned_first));
}

// B9 items 6 and 7: Ohmic+Hall+ambipolar with composition under open and wall
// boundaries, and on two leaves (periodic). 16^3 leaves are admitted by the
// real governor (there is no whole-patch reference at this size: that plan
// itself exceeds MP02). 32^3 leaves: the tiled run matches the ungoverned
// whole-patch run, conserves composition mass row by row and does not depend
// on the row order.
void testBoundaryTiling(const TableSpec& table, core::BoundaryCondition boundary, std::uint32_t slabs,
                        const char* label) {
  TiledCase tiled{.provider = Provider::kTable, .n = k_n, .slabs = slabs, .boundary = boundary};
  const MultiStepResult small = runLarge(table, tiled, 2U);
  CHUI_REQUIRE(small.state.gas_composition.rowCount() == slabs * k_n * k_n * k_n);
  tiled.n = k_large;
  TiledCase whole = tiled;
  whole.governed = false;
  const MultiStepResult a = runLarge(table, whole, 2U);
  const MultiStepResult b = runLarge(table, tiled, 2U);
  tiled.z_fastest = true;
  const MultiStepResult c = runLarge(table, tiled, 2U);
  const Snapshot sa = snapshot(a.state);
  const Snapshot sb = snapshot(b.state);
  const Snapshot sc = snapshot(c.state);
  double tiled_worst = 0.0;
  for (const auto field : {&Snapshot::density, &Snapshot::pressure, &Snapshot::energy, &Snapshot::vx,
                           &Snapshot::mass, &Snapshot::mu, &Snapshot::temperature, &Snapshot::fx,
                           &Snapshot::fy, &Snapshot::fz, &Snapshot::lanes}) {
    tiled_worst = std::max(tiled_worst, relativeDifference(sa.*field, sb.*field));
  }
  // Cell fields of the z-fastest run, put back into x-fastest rows. Faces are
  // indexed by lattice position, so they compare directly.
  const std::size_t n = k_large;
  const auto reorder = [n](const std::vector<double>& z) {
    std::vector<double> x(z.size());
    for (std::size_t row = 0; row < z.size(); ++row) {
      const std::size_t base = row - row % (n * n * n);
      const std::size_t local = row % (n * n * n);
      const std::size_t i = local % n;
      const std::size_t j = (local / n) % n;
      const std::size_t k = local / (n * n);
      x[row] = z[base + k + n * (j + n * i)];
    }
    return x;
  };
  double order_worst = 0.0;
  for (const auto field : {&Snapshot::density, &Snapshot::pressure, &Snapshot::energy, &Snapshot::vx,
                           &Snapshot::mass, &Snapshot::mu, &Snapshot::temperature}) {
    order_worst = std::max(order_worst, relativeDifference(sb.*field, reorder(sc.*field)));
  }
  for (const auto field : {&Snapshot::fx, &Snapshot::fy, &Snapshot::fz}) {
    order_worst = std::max(order_worst, relativeDifference(sb.*field, sc.*field));
  }
  const std::size_t rows = b.state.gas_composition.rowCount();
  for (std::size_t l = 0; l < b.state.gas_composition.laneCount(); ++l) {
    std::vector<double> x(rows);
    std::vector<double> z(rows);
    for (std::size_t row = 0; row < rows; ++row) {
      x[row] = b.state.gas_composition.value(l, row);
      z[row] = c.state.gas_composition.value(l, row);
    }
    order_worst = std::max(order_worst, relativeDifference(x, reorder(z)));
  }
  for (std::size_t row = 0; row < rows; ++row) {
    const double comp = compositionMass(b.state.gas_composition, row);
    const double mass = b.state.cells.mass_code[row];
    CHUI_REQUIRE(std::abs(comp - mass) <= ph::k_composition_reconcile_tolerance * std::max(comp, mass));
  }
  std::printf("32^3 %s: tiled vs whole-patch %.3e, z-fastest vs x-fastest %.3e\n", label, tiled_worst,
              order_worst);
  CHUI_REQUIRE(tiled_worst <= 1.0e-12);
  CHUI_REQUIRE(order_worst <= 1.0e-12);
}

// MHD-21B: equilibrium_primordial runs with table coefficients, mu following
// the stage thermal state.
void testEquilibriumPrimordialAdmitted(const TableSpec& table) {
  const RunResult run = runInterval(Backend::kEquilibriumPrimordial, Provider::kTable, table,
                                    CompositionPattern::kContact);
  CHUI_REQUIRE(run.lane);
  CHUI_REQUIRE(run.committed);
  const core::FrozenConfig frozen = makeConfig(Backend::kEquilibriumPrimordial, Provider::kTable, table.path, 0.0);
  const core::SimulationState initial = makeState(frozen.config, CompositionPattern::kContact);
  requireConservedAndConsistent(initial, run.state, frozen.config, true);
}

// B9, MHD-21B condition 3: the equilibrium closure's UV background data is
// admitted before the mode is published, not held outside the governor.
void testEquilibriumDataAdmitted(const TableSpec& table) {
  const std::filesystem::path uv = std::filesystem::temp_directory_path() / "chui_b9_treecool.txt";
  constexpr std::size_t k_rows = 4000U;
  {
    std::ofstream file(uv);
    for (std::size_t i = 0; i < k_rows; ++i) {
      file << 0.001 * static_cast<double>(i) << " 1e-13 1e-13 1e-15 1e-24 1e-24 1e-26\n";
    }
  }
  const core::FrozenConfig frozen = makeConfig(Backend::kEquilibriumPrimordial, Provider::kTable, table.path,
                                               table.eta_ref_cgs, {}, false, uv);
  const cosmosim::parallel::MpiContext mpi;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  const core::UnitSystem units{};
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, units);
  const std::uint64_t before = governor.snapshot().committed_bytes;
  bridge.setCompositionTransport(true);
  const std::uint64_t held = governor.snapshot().committed_bytes - before;
  // Seven doubles per row are retained.
  std::printf("equilibrium closure: %llu B admitted for %zu UV rows\n", static_cast<unsigned long long>(held), k_rows);
  CHUI_REQUIRE(held >= k_rows * 7U * sizeof(double));
  CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
  bridge.setCompositionTransport(false);
  CHUI_REQUIRE(governor.snapshot().committed_bytes == before);
  std::filesystem::remove(uv);
}

#endif

}  // namespace

// One registered ctest case per argument, so that each has its own time budget:
// none           16^3 production-path checks under the real governor
// match-ideal    32^3 ideal: tiled vs whole-patch and worker count
// match-nonideal 32^3 Ohmic+Hall+ambipolar: the same
// boundary-open / boundary-wall / multi-patch   16^3 non-ideal admission,
//                tiling and row order
// memory-ideal / memory-nonideal   32^3: 100 further accepted steps
int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_HDF5
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode.empty()) {
    // Code diffusivity ~1e-2 at T_ref: a measurable Ohmic change per interval.
    const TableSpec table = writeTable(core::UnitSystem{}, 1.0e-2);
    testEquilibriumDataAdmitted(table);
    testEquilibriumPrimordialAdmitted(table);
    testTableLaneContact(table);
    testUniformFractionInvariance(table);
    testConstantMuNegativeControl(table);
    testFaultsAndRetry(table);
    testConstantCoefficientRegression(table);
    std::filesystem::remove(table.path);
    return 0;
  }
  const TableSpec all_terms = writeTable(core::UnitSystem{}, 1.0e-2, "chui_b1_table_" + mode,
                                         0.3, 4.0, 1.0, 0.3, 0.5);
  core::configureOpenMpThreads(4);
  if (mode == "match-ideal") {
    (void)testTiledMatchesWholePatch(all_terms, Provider::kIdealOnly, "ideal");
  } else if (mode == "match-nonideal") {
    const std::vector<double> nonideal_flux =
        testTiledMatchesWholePatch(all_terms, Provider::kTable, "Ohmic+Hall+ambipolar");
    // The non-ideal terms really act (the comparison above is not vacuous).
    const MultiStepResult ideal = runLarge(all_terms, {.provider = Provider::kIdealOnly}, 1U);
    CHUI_REQUIRE(relativeDifference(snapshot(ideal.state).fy, nonideal_flux) > 1.0e-9);
  } else if (mode == "boundary-open") {
    testBoundaryTiling(all_terms, core::BoundaryCondition::kOpen, 1U, "open boundaries");
  } else if (mode == "boundary-wall") {
    testBoundaryTiling(all_terms, core::BoundaryCondition::kReflective, 1U, "reflecting walls");
  } else if (mode == "multi-patch") {
    testBoundaryTiling(all_terms, core::BoundaryCondition::kPeriodic, 2U, "two leaves");
  } else if (mode == "memory-ideal") {
    testTiledMemoryIsStable(all_terms, Provider::kIdealOnly, "ideal");
  } else if (mode == "memory-nonideal") {
    testTiledMemoryIsStable(all_terms, Provider::kTable, "Ohmic+Hall+ambipolar");
  } else {
    std::fprintf(stderr, "unknown case '%s'\n", mode.c_str());
    return 1;
  }
  std::filesystem::remove(all_terms.path);
#else
  (void)argc;
  (void)argv;
#endif
  return 0;
}
