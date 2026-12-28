// Pass 20A (R20-01/02/03): the agreed composition mode, the private attempt and
// the prepare -> accept -> publish transaction of the magnetized composition
// path, serial and on real MPI ranks (run with 1, 2 and 4 processes; the last
// rank of a 4-process run owns no gas).
//
//  A1  the bridge and the production HydroAmrRuntime see the run's composition
//      at the first (or first restarted) timestep candidate WITHOUT any manual
//      setCompositionTransport(): the table's temperature axis covers either
//      only the cell-local mu or only the reference mu, so a wrong mu leaves
//      the table. Table + composition is refused on every rank of a multi-rank
//      run, and a rank without its sidecar refuses every rank, before any
//      magnetic state is seeded or a stepper is bound.
//  A2  attempt leases bound the real buffers and are gone after a rejection;
//      a sparse-row capacity growth that precedes a later rejection stays and
//      stays charged; a terminal communicator fault keeps its type.
//  A3  a local failure on ONE rank in stage A, stage B, the particle closure or
//      the publication preparation rejects the interval on every rank with
//      gas, faces, composition, mu, T and accepted telemetry bitwise
//      unchanged, and the same-runtime retry reproduces the clean run bitwise.
//
// Evidence class: except for the governed forecast and the accepted-mass growth
// (ideal MHD) the bridge runs WITHOUT a MemoryGovernor, so MP02 admission is
// not evaluated. This is transaction and coupling evidence; the governed
// table + composition run is integration_mhd_composition_production_path.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../support/scoped_allocation_failure.hpp"
#include "../support/test_require.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

#if COSMOSIM_ENABLE_HDF5

#include "../support/mhd_composition_fixture.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/retained_capacity_transaction.hpp"
#include "cosmosim/core/simulation_mode.hpp"
#include "cosmosim/core/stage_transaction.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/mhd/mhd_validation.hpp"
#include "cosmosim/physics/composition_particle_closure.hpp"
#include "cosmosim/workflows/hydro_amr_runtime.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "workflows/internal/mhd_composition_attempt.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

namespace {

using namespace mhd_composition_fixture;
namespace parallel = cosmosim::parallel;
namespace wf = cosmosim::workflows;
namespace wi = cosmosim::workflows::internal;

int leafCount(const parallel::MpiContext& mpi) { return std::min(mpi.worldSize(), 3); }

// Real one-rank failure injection must not strand a peer: every requirement on
// a distributed case is evaluated through this vote.
void requireEverywhere(const parallel::MpiContext& mpi, bool ok, const char* what) {
  const std::uint64_t failed = mpi.allreduceSumUint64(ok ? 0U : 1U);
  if (failed != 0U) {
    std::fprintf(stderr, "rank %d: %s (%llu rank(s) failed, here %s)\n", mpi.worldRank(), what,
                 static_cast<unsigned long long>(failed), ok ? "ok" : "FAILED");
    throw std::runtime_error(what);
  }
}

std::vector<double> gatherDoubles(const parallel::MpiContext& mpi, const std::vector<double>& local) {
  std::vector<std::uint8_t> bytes(local.size() * sizeof(double));
  if (!bytes.empty()) std::memcpy(bytes.data(), local.data(), bytes.size());
  if (!mpi.isEnabled() || mpi.worldSize() == 1) return local;
  const std::vector<std::uint8_t> all = mpi.allgatherBytesBounded(bytes);
  std::vector<double> out(all.size() / sizeof(double));
  if (!out.empty()) std::memcpy(out.data(), all.data(), all.size());
  return out;
}

// Reference distributed completion of one stage (what the runtime's directed
// exchange computes), over plain allgathers: records are [id, lanes...].
void completeStage(core::SimulationState& state, const parallel::MpiContext& mpi,
                   ph::CompositionFluxAccumulator* flux, std::span<const double> stage_a_delta,
                   bool intermediate) {
  const auto& sidecar = state.gas_composition;
  const std::size_t rows = sidecar.enabled() ? sidecar.rowCount() : 0U;
  const auto voted = [&](const char* phase, const std::function<void()>& work) {
    std::exception_ptr failure;
    try { work(); } catch (...) { failure = std::current_exception(); }
    mpi.rethrowCollectivePreparationFailure(failure, phase);
  };
  std::vector<double> ids;
  voted("test donor requests", [&]() {
    if (flux == nullptr) return;
    for (const std::uint64_t id : flux->requiredRemoteDonorIds()) ids.push_back(static_cast<double>(id));
  });
  const std::vector<double> requested = gatherDoubles(mpi, ids);
  // Every rank has the same layout; an empty rank needs only its lane count.
  const std::size_t lanes = static_cast<std::size_t>(
      mpi.allreduceMaxUint64(sidecar.enabled() ? sidecar.laneCount() : 0U));
  std::vector<double> answers;
  voted("test donor fractions", [&]() {
    const auto& d = sidecar.descriptor();
    for (const double id : requested) {
      const auto row = state.rowForGasCellId(static_cast<std::uint64_t>(id));
      if (!row.has_value()) continue;
      const auto value = [&](std::size_t l) {
        return sidecar.value(l, *row) + (stage_a_delta.empty() ? 0.0 : stage_a_delta[l * rows + *row]);
      };
      double mass = 0.0;
      for (std::uint32_t l = 0; l < d.element_lane_count; ++l) mass += value(d.element_lane_begin + l);
      for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) mass += value(d.dust_lane_begin + l);
      answers.push_back(id);
      for (std::size_t l = 0; l < lanes; ++l) answers.push_back(value(l) / mass);
    }
  });
  const std::vector<double> fractions = gatherDoubles(mpi, answers);
  std::vector<double> outbound;
  voted("test deferred preparation", [&]() {
    if (flux == nullptr) return;
    std::vector<std::pair<std::uint64_t, std::size_t>> index;
    for (std::size_t at = 0; at < fractions.size(); at += lanes + 1U) {
      index.emplace_back(static_cast<std::uint64_t>(fractions[at]), at + 1U);
    }
    std::sort(index.begin(), index.end());
    index.erase(std::unique(index.begin(), index.end(), [](const auto& a, const auto& b) { return a.first == b.first; }),
                index.end());
    std::vector<std::uint64_t> donor_ids;
    std::vector<double> table;
    for (const auto& [id, at] : index) {
      if (std::find(ids.begin(), ids.end(), static_cast<double>(id)) == ids.end()) continue;
      donor_ids.push_back(id);
      table.insert(table.end(), fractions.begin() + static_cast<std::ptrdiff_t>(at),
                   fractions.begin() + static_cast<std::ptrdiff_t>(at + lanes));
    }
    CHUI_REQUIRE(donor_ids.size() == ids.size());
    flux->setRemoteDonorFractions(donor_ids, table, lanes);
    flux->prepareDeferred(state);
    for (const auto& correction : flux->outboundRemoteCorrections()) {
      outbound.push_back(static_cast<double>(correction.gas_cell_id));
      outbound.insert(outbound.end(), correction.lane_delta_code.begin(), correction.lane_delta_code.end());
    }
  });
  const std::vector<double> corrections = gatherDoubles(mpi, outbound);
  voted("test correction application", [&]() {
    if (flux == nullptr) return;
    for (std::size_t at = 0; at < corrections.size(); at += lanes + 1U) {
      const auto id = static_cast<std::uint64_t>(corrections[at]);
      if (!state.rowForGasCellId(id).has_value()) continue;
      flux->addInboundCorrection(state, id, std::span<const double>(corrections).subspan(at + 1U, lanes));
    }
    if (!stage_a_delta.empty()) flux->addScaledDelta(stage_a_delta, +0.5);
    flux->validatePrepared(state);
    if (!intermediate) wi::admitCompositionSparseActivation(state, *flux, nullptr, "test.sparse_rows");
  });
}

// One rank's bridge, state and composition owner.
struct Rig {
  const parallel::MpiContext& mpi;
  core::FrozenConfig frozen;
  core::SimulationState state;
  core::UnitSystem units{};
  std::unique_ptr<wi::MhdRuntimeBridge> bridge;
  std::unique_ptr<wi::MhdCompositionAttempt> attempt;
  core::IntegratorState integrator{};
  wi::MhdDomainSpec domain{};

  Rig(const parallel::MpiContext& context, core::FrozenConfig config, CompositionPattern pattern,
      core::MemoryGovernor* attempt_governor = nullptr)
      : mpi(context), frozen(std::move(config)) {
    const int leaves = leafCount(mpi);
    if (mpi.worldRank() < leaves) {
      state = makeState(frozen.config, pattern, static_cast<std::uint32_t>(mpi.worldRank()),
                        static_cast<std::uint32_t>(mpi.worldRank()));
    }
    domain = {{0.0, 0.0, 0.0}, {static_cast<double>(leaves), 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
    bridge = std::make_unique<wi::MhdRuntimeBridge>(frozen.config, mpi, nullptr, units);
    makeAttempt(attempt_governor);
  }
  void makeAttempt(core::MemoryGovernor* governor) {
    wi::MhdCompositionAttempt::DistributedCompletion completion;
    if (mpi.isEnabled() && mpi.worldSize() > 1) {
      completion = [this](ph::CompositionFluxAccumulator* flux, const wi::MhdCompositionAttempt::RemoteOwnerMap&,
                          std::span<const double> stage_a_delta, bool intermediate) {
        completeStage(state, mpi, flux, stage_a_delta, intermediate);
      };
    }
    attempt = std::make_unique<wi::MhdCompositionAttempt>(state, *bridge, governor, mpi, std::move(completion));
  }
  double temperatureFactor() const {
    return cosmosim::hydro::temperatureKelvinPerInternalEnergyCode(k_gamma, units.velocity_si_per_code);
  }
  double seedAndForecast() {
    bridge->ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
    return bridge->stableTimeStep(state, integrator, domain, false);
  }
  void advance(double dt, bool with_hooks = true) {
    integrator.dt_time_code = dt;
    integrator.current_time_code = 0.0;
    core::StepContext context{.state = state, .integrator_state = integrator};
    const wi::MhdRuntimeBridge::CompositionAttemptHooks hooks = attempt->hooks();
    bridge->advance(context, domain, temperatureFactor(), with_hooks ? &hooks : nullptr);
  }
};

core::FrozenConfig constantConfig(const TableSpec& table, Backend backend = Backend::kFixedHybrid) {
  return makeConfig(backend, Provider::kConstant, table.path, table.eta_ref_cgs);
}

template <class Exception = std::exception, class Work>
std::optional<std::string> refusalOf(Work&& work) {
  try {
    work();
  } catch (const Exception& error) {
    return std::string(error.what());
  }
  return std::nullopt;
}

bool contains(const std::optional<std::string>& text, const char* what) {
  return text.has_value() && text->find(what) != std::string::npos;
}

// ---------------------------------------------------------------------------
// A1: mode before the first forecast
// ---------------------------------------------------------------------------

void testModeAgreedAtFirstEntry(const parallel::MpiContext& mpi, const TableSpec& table) {
  Rig rig(mpi, constantConfig(table), CompositionPattern::kContact);
  CHUI_REQUIRE(!rig.bridge->compositionTransportActive());
  const double dt = rig.seedAndForecast();
  // Every rank, the one without gas included, holds the same mode.
  requireEverywhere(mpi, rig.bridge->compositionTransportActive() && !rig.bridge->particleClosureLaneActive() &&
                             std::isfinite(dt) && dt > 0.0,
                    "composition mode agreed before the first forecast");
  requireEverywhere(mpi, mpi.allreduceMinDouble(dt) == -mpi.allreduceMinDouble(-dt), "one timestep candidate");
  const std::uint64_t generation = rig.bridge->hierarchyGeneration();
  if (mpi.worldSize() == 1) {
    // Idempotent: an unchanged mode performs no allocation at all.
    const cosmosim::test_support::ScopedAllocationFailure any_allocation_fails(0);
    rig.bridge->prepareCompositionMode(rig.state);
  } else {
    rig.bridge->prepareCompositionMode(rig.state);
  }
  CHUI_REQUIRE(rig.bridge->hierarchyGeneration() == generation);
  CHUI_REQUIRE(rig.bridge->stableTimeStep(rig.state, rig.integrator, rig.domain, false) == dt);
  CHUI_REQUIRE(rig.bridge->hierarchyGeneration() == generation);  // no rebind either
}

// A failed rebuild on one rank publishes the new mode on none.
void testModePreparationFailureIsAgreed(const parallel::MpiContext& mpi, const TableSpec& table) {
  Rig rig(mpi, constantConfig(table), CompositionPattern::kContact);
  const int faulty = std::min(1, mpi.worldSize() - 1);
  std::optional<std::string> refusal;
  {
    std::optional<cosmosim::test_support::ScopedAllocationFailure> failure;
    if (mpi.worldRank() == faulty) failure.emplace(0, sizeof(double) * rig.state.gas_composition.laneCount());
    refusal = refusalOf([&]() { rig.bridge->setCompositionTransport(true); });
  }
  requireEverywhere(mpi, refusal.has_value() && !rig.bridge->compositionTransportActive(),
                    "one-rank closure allocation failure refuses every rank");
  (void)rig.seedAndForecast();
  requireEverywhere(mpi, rig.bridge->compositionTransportActive(), "the next preparation succeeds");
}

void testMissingSidecarRefusedEverywhere(const parallel::MpiContext& mpi, const TableSpec& table) {
  Rig rig(mpi, constantConfig(table), CompositionPattern::kContact);
  const core::GasCompositionSidecar kept = rig.state.gas_composition;
  if (mpi.worldRank() == 0) rig.state.gas_composition = core::GasCompositionSidecar{};
  if (mpi.worldSize() > 1) {
    const auto refusal = refusalOf([&]() { (void)rig.seedAndForecast(); });
    requireEverywhere(mpi, refusal.has_value() && rig.state.magnetic_faces.patches.empty(),
                      "a gas rank without composition refuses every rank before seeding");
  } else {
    // Table coefficients of a Part-2 run have no default mu.
    Rig lane(mpi, makeConfig(Backend::kFixedHybrid, Provider::kTable, table.path, 0.0), CompositionPattern::kContact);
    lane.state.gas_composition = core::GasCompositionSidecar{};
    CHUI_REQUIRE(contains(refusalOf([&]() { (void)lane.seedAndForecast(); }), "MHD_UNSUPPORTED_PHYSICS"));
    CHUI_REQUIRE(lane.state.magnetic_faces.patches.empty());
  }
  rig.state.gas_composition = kept;
  requireEverywhere(mpi, rig.seedAndForecast() > 0.0, "the restored state is admitted");
}

void testDistributedTableRefusedBeforeBind(const parallel::MpiContext& mpi, const TableSpec& table) {
  Rig rig(mpi, makeConfig(Backend::kFixedHybrid, Provider::kTable, table.path, 0.0), CompositionPattern::kContact);
  const Snapshot before = snapshot(rig.state);
  const auto refusal = refusalOf([&]() { (void)rig.seedAndForecast(); });
  requireEverywhere(mpi, contains(refusal, "MHD_UNSUPPORTED_PHYSICS") || (refusal.has_value() && mpi.worldRank() != 0),
                    "table coefficients with composition refused on every rank");
  requireEverywhere(mpi, rig.state.magnetic_faces.patches.empty() && !rig.bridge->compositionTransportActive() &&
                             sameSnapshot(before, snapshot(rig.state)),
                    "the refusal precedes seeding and binding");
}

// The production owner exactly as the TimeCoordinator drives it.
struct RuntimeRig {
  core::FrozenConfig frozen;
  core::ModePolicy policy;
  core::ProfilerSession profiler{};
  wf::RuntimeServices services;
  std::unique_ptr<wf::HydroAmrRuntime> runtime;
  core::IntegratorState integrator{};
  RuntimeRig(const parallel::MpiContext& mpi, core::FrozenConfig config, core::MemoryGovernor* governor)
      : frozen(std::move(config)), policy(core::buildModePolicy(frozen.config.mode)),
        services{.mpi_context = mpi, .profiler = profiler, .memory_governor = governor},
        runtime(wf::makeHydroAmrRuntime(frozen.config, policy, services)) {}
  double firstForecast(core::SimulationState& state) {
    runtime->initializeMagneticState(state, integrator);
    return runtime->magnetizedStableTimeStep(state, integrator, false);
  }
};

core::FrozenConfig unitBoxConfig(const TableSpec& table) {
  core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kTable, table.path, 0.0);
  frozen.config.cosmology.box_size_mpc_comoving = 1.0;
  frozen.config.cosmology.box_size_x_mpc_comoving = 1.0;
  frozen.config.cosmology.box_size_y_mpc_comoving = 1.0;
  frozen.config.cosmology.box_size_z_mpc_comoving = 1.0;
  return frozen;
}

void testFirstForecastSeesCellLocalMu(const parallel::MpiContext& mpi) {
  // Helium-rich neutral gas has mu ~ 2.3 amu; the Part-1 reference is 0.59.
  // The gas is uniform, so every sampled T belongs to one of the two mu.
  // The production owner converts with the CONFIGURED units.
  const core::UnitsConfig unit_names = makeConfig(Backend::kFixedHybrid, Provider::kConstant, {}, 0.0).config.units;
  const core::UnitSystem units =
      core::makeUnitSystem(unit_names.length_unit, unit_names.mass_unit, unit_names.velocity_unit);
  const TableSpec neutral = writeTable(units, 1.0e-2, "chui_pass20a_table_neutral", 1.8, 2.8, 0.0);
  const TableSpec reference = writeTable(units, 1.0e-2, "chui_pass20a_table_reference", 0.5, 0.7, 0.0);
  const core::FrozenConfig config = unitBoxConfig(neutral);
  core::SimulationState state = makeState(config.config, CompositionPattern::kUniformNeutral);
  RuntimeRig fresh(mpi, unitBoxConfig(neutral), nullptr);
  const double dt = fresh.firstForecast(state);
  CHUI_REQUIRE(std::isfinite(dt) && dt > 0.0);
  CHUI_REQUIRE(!state.magnetic_faces.patches.empty());
  // The owner also re-derived the mu cache of the rows it was handed.
  const auto closure = ph::CompositionParticleClosure::makeFromConfig(config.config.physics);
  const ph::CompositionParticleSample sample = closure.sample(state.gas_composition, 0U);
  CHUI_REQUIRE(sample.valid);
  const double mu = sample.composition_mass_code / sample.particle_content_code;
  CHUI_REQUIRE(state.gas_composition.mean_molecular_weight[0] == mu && mu > 1.8 && mu < 2.8);
  {
    // Discrimination: the reference-mu table must refuse the same state.
    core::SimulationState other = makeState(config.config, CompositionPattern::kUniformNeutral);
    RuntimeRig wrong(mpi, unitBoxConfig(reference), nullptr);
    CHUI_REQUIRE(refusalOf([&]() { (void)wrong.firstForecast(other); }).has_value());
  }
  // Restart: only the module block carries the composition, the mu cache is not
  // persisted. A NEW runtime must reproduce the forecast bitwise.
  const std::vector<double> temperature = copyOf(state.gas_cells.temperature_code);
  ph::packGasCompositionIntoModuleSidecar(state);
  core::SimulationState restarted = state;
  restarted.gas_composition = core::GasCompositionSidecar{};
  std::fill(restarted.gas_cells.temperature_code.begin(), restarted.gas_cells.temperature_code.end(), 0.0);
  RuntimeRig resumed(mpi, unitBoxConfig(neutral), nullptr);
  CHUI_REQUIRE(resumed.firstForecast(restarted) == dt);
  CHUI_REQUIRE(restarted.gas_composition.enabled());
  CHUI_REQUIRE(sameBits(copyOf(restarted.gas_composition.mean_molecular_weight),
                        copyOf(state.gas_composition.mean_molecular_weight)));
  CHUI_REQUIRE(sameBits(copyOf(restarted.gas_cells.temperature_code), temperature));
  std::filesystem::remove(neutral.path);
  std::filesystem::remove(reference.path);
}

// MHD-21A: the governed production owner admits table + composition under MP02
// (kernels on patch tiles) and its forecast equals the ungoverned whole-patch
// one. The table is built with the CONFIGURED units the owner converts with.
// (Before tiled execution this case asserted the MP02 refusal; that refusal
// came before any coefficient was sampled.)
void testGovernedForecastIsAdmitted(const parallel::MpiContext& mpi) {
  const core::UnitsConfig unit_names = makeConfig(Backend::kFixedHybrid, Provider::kConstant, {}, 0.0).config.units;
  const core::UnitSystem units =
      core::makeUnitSystem(unit_names.length_unit, unit_names.mass_unit, unit_names.velocity_unit);
  const TableSpec table = writeTable(units, 1.0e-2, "chui_b1_table_governed_forecast", 0.3, 4.0, 1.0);
  const auto forecast = [&](core::MemoryGovernor* governor, core::SimulationState& state) {
    RuntimeRig rig(mpi, unitBoxConfig(table), governor);
    const double dt = rig.firstForecast(state);
    if (governor != nullptr) CHUI_REQUIRE(governor->snapshot().reserved_bytes == 0U);
    return dt;
  };
  core::SimulationState whole = makeState(unitBoxConfig(table).config, CompositionPattern::kContact);
  const double expected = forecast(nullptr, whole);
  core::SimulationState state = makeState(unitBoxConfig(table).config, CompositionPattern::kContact);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(
      core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
  const double dt = forecast(&governor, state);
  CHUI_REQUIRE(std::isfinite(dt) && dt > 0.0);
  CHUI_REQUIRE(std::abs(dt - expected) <= 1.0e-12 * expected);
  std::filesystem::remove(table.path);
}

// ---------------------------------------------------------------------------
// A2 / A3: one-rank failures reject the interval everywhere
// ---------------------------------------------------------------------------

struct CleanRun {
  Snapshot start;
  Snapshot end;
  double dt = 0.0;
};

bool sameTelemetry(const wi::MhdRuntimeTelemetry& t, std::uint64_t accepted) {
  return t.accepted_intervals == accepted &&
      (accepted != 0U || (t.boundary_mass_out_comoving == 0.0 && t.boundary_gas_energy_out_comoving == 0.0 &&
                          t.boundary_poynting_energy_out_comoving == 0.0));
}

CleanRun cleanRun(const parallel::MpiContext& mpi, const core::FrozenConfig& config) {
  Rig rig(mpi, config, CompositionPattern::kContact);
  CleanRun clean;
  clean.dt = 0.5 * rig.seedAndForecast();
  clean.start = snapshot(rig.state);
  const std::vector<double> before = rig.state.gas_composition.enabled()
      ? laneTotals(rig.state.gas_composition) : std::vector<double>{};
  rig.advance(clean.dt);
  clean.end = snapshot(rig.state);
  requireEverywhere(mpi, rig.attempt->committed() == rig.state.gas_composition.enabled() &&
                             sameTelemetry(rig.bridge->telemetry(), 1U),
                    "clean interval accepted and composition committed");
  // Global lane inventories (periodic domain) and per-row mass agreement.
  std::vector<double> after = rig.state.gas_composition.enabled()
      ? laneTotals(rig.state.gas_composition) : std::vector<double>{};
  const std::size_t lanes = static_cast<std::size_t>(mpi.allreduceMaxUint64(after.size()));
  std::vector<double> total_before(lanes, 0.0);
  std::vector<double> total_after(lanes, 0.0);
  double scale = 0.0;
  for (std::size_t l = 0; l < lanes; ++l) {
    total_before[l] = mpi.allreduceSumDouble(l < before.size() ? before[l] : 0.0);
    total_after[l] = mpi.allreduceSumDouble(l < after.size() ? after[l] : 0.0);
    scale = std::max(scale, std::abs(total_before[l]));
  }
  bool conserved = true;
  for (std::size_t l = 0; l < lanes; ++l) {
    conserved = conserved && std::abs(total_after[l] - total_before[l]) <= 1.0e-12 * scale;
  }
  bool consistent = true;
  const auto& sidecar = rig.state.gas_composition;
  const auto closure = ph::CompositionParticleClosure::makeFromConfig(rig.frozen.config.physics);
  for (std::uint32_t row = 0; row < rig.state.cells.size(); ++row) {
    const double mass = rig.state.cells.mass_code[row];
    const ph::CompositionParticleSample s = closure.sample(sidecar, row);
    const double mu = sidecar.mean_molecular_weight[row];
    consistent = consistent && std::abs(compositionMass(sidecar, row) - mass) <= 1.0e-12 * mass && s.valid &&
        mu == s.composition_mass_code / s.particle_content_code &&
        rig.state.gas_cells.temperature_code[row] ==
            cosmosim::hydro::gasTemperatureFactor(rig.state, row, rig.temperatureFactor()) *
                rig.state.gas_cells.internal_energy_code[row];
  }
  requireEverywhere(mpi, conserved, "global composition inventories conserved");
  requireEverywhere(mpi, consistent, "mu and T caches are those of the committed composition");
  requireEverywhere(mpi, mpi.allreduceSumUint64(sameSnapshot(clean.start, clean.end) ? 0U : 1U) ==
                             static_cast<std::uint64_t>(leafCount(mpi)),
                    "the interval changed every leaf");
  return clean;
}

enum class OneRankFault { kStageA, kStageB, kClosure, kPublication, kMissingHooks };

void testOneRankFault(const parallel::MpiContext& mpi, const core::FrozenConfig& config, const CleanRun& clean,
                      OneRankFault fault, int faulty) {
  Rig rig(mpi, config, CompositionPattern::kContact);
  rig.bridge->ensureMagneticState(rig.state, rig.integrator, rig.domain, /*allow_seed=*/true);
  requireEverywhere(mpi, sameSnapshot(clean.start, snapshot(rig.state)), "deterministic start state");
  const bool here = mpi.worldRank() == faulty;
  bool armed = here;
  rig.attempt->setStageFaultProbe([&](std::size_t stage) {
    if (armed && ((fault == OneRankFault::kStageA && stage == 0U) || (fault == OneRankFault::kStageB && stage == 1U))) {
      throw std::runtime_error("injected composition stage failure");
    }
  });
  const std::uint32_t hi = rig.state.gas_composition.enabled()
      ? ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(rig.frozen.config.physics))
            .speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHI))
      : 0U;
  const double kept_hi = here && rig.state.gas_composition.enabled() ? rig.state.gas_composition.value(hi, 7U) : 0.0;
  const auto kept_temperature = rig.state.gas_cells.temperature_code;
  if (here && fault == OneRankFault::kClosure) {
    // H nuclei of one cell vanish from the species lanes: element masses, and
    // so the transported mass, stay exact; only the particle census fails.
    rig.state.gas_composition.setValue(hi, 7U, 0.0);
    rig.state.gas_composition.setValue(hi + 1U, 7U, 0.0);
  }
  const double kept_hii = clean.start.lanes.empty() ? 0.0 : clean.start.lanes[(hi + 1U) * rig.state.cells.size() + 7U];
  if (here && fault == OneRankFault::kPublication) rig.state.gas_cells.temperature_code.pop_back();
  const Snapshot before = snapshot(rig.state);
  const auto refusal = refusalOf([&]() { rig.advance(clean.dt, !(here && fault == OneRankFault::kMissingHooks)); });
  requireEverywhere(mpi, refusal.has_value(), "a one-rank failure rejects the interval on every rank");
  requireEverywhere(mpi, sameSnapshot(before, snapshot(rig.state)), "nothing was published on any rank");
  requireEverywhere(mpi, !rig.attempt->committed() && sameTelemetry(rig.bridge->telemetry(), 0U),
                    "no accepted telemetry");
  armed = false;
  if (here && fault == OneRankFault::kClosure) {
    rig.state.gas_composition.setValue(hi, 7U, kept_hi);
    rig.state.gas_composition.setValue(hi + 1U, 7U, kept_hii);
  }
  rig.state.gas_cells.temperature_code = kept_temperature;
  rig.advance(clean.dt);
  requireEverywhere(mpi, sameSnapshot(clean.end, snapshot(rig.state)), "same-runtime retry equals the clean run");
  requireEverywhere(mpi, sameTelemetry(rig.bridge->telemetry(), 1U), "one accepted interval");
}

void testTerminalFaultKeepsItsType(const parallel::MpiContext& mpi, const core::FrozenConfig& config,
                                   const CleanRun& clean) {
  // A terminal fault is never voted: rank 0 alone reports it and returns.
  if (mpi.worldRank() == 0) {
    bool terminal = false;
    try {
      mpi.rethrowCollectivePreparationFailure(
          std::make_exception_ptr(parallel::MpiCommunicatorFault("mock communicator fault")), "mock phase");
    } catch (const core::TerminalCommunicatorFault&) {
      terminal = true;
    }
    CHUI_REQUIRE(terminal);
  }
  // Through accumulator, attempt hook, stepper and bridge, on every rank.
  Rig rig(mpi, config, CompositionPattern::kContact);
  rig.bridge->ensureMagneticState(rig.state, rig.integrator, rig.domain, /*allow_seed=*/true);
  rig.attempt = std::make_unique<wi::MhdCompositionAttempt>(
      rig.state, *rig.bridge, nullptr, mpi,
      [](ph::CompositionFluxAccumulator*, const wi::MhdCompositionAttempt::RemoteOwnerMap&, std::span<const double>,
         bool) { throw parallel::MpiCommunicatorFault("mock communicator fault in the donor exchange"); });
  const Snapshot before = snapshot(rig.state);
  bool terminal = false;
  try {
    rig.advance(clean.dt);
  } catch (const core::TerminalCommunicatorFault&) {
    terminal = true;
  }
  requireEverywhere(mpi, terminal, "terminal fault type preserved through the attempt");
  requireEverywhere(mpi, sameSnapshot(before, snapshot(rig.state)) && sameTelemetry(rig.bridge->telemetry(), 0U),
                    "local rollback without publication");
}

// The attempt's own leases (the bridge stays ungoverned, see the header).
void testAttemptLeases(const parallel::MpiContext& mpi, const core::FrozenConfig& config, const CleanRun& clean) {
  constexpr std::uint64_t k_limit = 1ULL << 30U;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = k_limit});
  Rig rig(mpi, config, CompositionPattern::kContact, &governor);
  rig.bridge->ensureMagneticState(rig.state, rig.integrator, rig.domain, /*allow_seed=*/true);
  const std::uint64_t delta_bytes = ph::CompositionFluxAccumulator::deltaBufferBytes(
      rig.state.gas_composition.laneCount(), rig.state.cells.size());
  std::uint64_t held_after_stage_a = 0U;
  core::MemoryReservation hog;
  bool starve = true;
  rig.attempt->setStageFaultProbe([&](std::size_t stage) {
    if (stage != 1U) return;
    held_after_stage_a = governor.snapshot().committed_bytes;
    if (!starve) return;
    // Leave room for one delta but not for the stage-B records on top of it.
    hog = governor.reserve(core::MemoryClass::kDiagnostic, governor.snapshot().headroom_bytes - delta_bytes, "test.hog");
    hog.commit();
  });
  const Snapshot before = snapshot(rig.state);
  bool refused = false;
  try {
    rig.advance(clean.dt);
  } catch (const core::StageTransactionRejected& rejection) {
    // The preparation vote carries text, not a type, so the kind is the generic
    // kInvalidState: terminal for the interval exactly like kResourceRefused.
    refused = rejection.kind() != core::StageRejectionKind::kNumericalRetry &&
        std::string(rejection.what()).find("owner=mhd.composition_transport.stage_b_buffers") != std::string::npos;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(sameSnapshot(before, snapshot(rig.state)));
  CHUI_REQUIRE(governor.snapshot().committed_bytes == hog.bytes() && governor.snapshot().reserved_bytes == 0U);
  // Stage A had already returned its record storage: only its delta (and the
  // element budget / vector rounding) stayed charged.
  CHUI_REQUIRE(held_after_stage_a >= delta_bytes && held_after_stage_a <= delta_bytes + 4096U);
  hog.release();
  starve = false;
  rig.advance(clean.dt);
  CHUI_REQUIRE(sameSnapshot(clean.end, snapshot(rig.state)));
  CHUI_REQUIRE(governor.snapshot().committed_bytes >= 2U * delta_bytes);  // both stage deltas until reset
  rig.attempt->reset();
  CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U && governor.snapshot().reserved_bytes == 0U);
}

// Sparse C+/CO rows: transport from one explicit row makes its neighbours
// explicit. The capacity is admitted before acceptance; a later rejection keeps
// and keeps charging it, while every value stays bitwise that of the start.
void testSparseGrowthSurvivesLaterRejection(const parallel::MpiContext& mpi, const TableSpec& table) {
  const core::FrozenConfig config = constantConfig(table, Backend::kAdaptiveDetailed);
  const auto layout = ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(config.config.physics));
  const std::uint32_t carbon = layout.elementLane(ChemicalElement::kC);
  const std::uint32_t hydrogen = layout.elementLane(ChemicalElement::kH);
  const std::uint32_t cii = layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kCII));
  const auto addCarbon = [&](core::SimulationState& state) {
    auto& sidecar = state.gas_composition;
    for (std::size_t row = 0; row < sidecar.rowCount(); ++row) {
      const double dm = 1.0e-3 * state.cells.mass_code[row];
      sidecar.addValue(hydrogen, row, -dm);
      sidecar.addValue(carbon, row, dm);
    }
    core::RetainedCapacityTransaction one_row([]() { return std::uint64_t{0U}; });
    sidecar.planSparseRowCapacity(one_row, 1U);
    one_row.execute(nullptr, core::MemoryClass::kCanonicalPersistent, "test.sparse_rows");
    sidecar.setValue(cii, 5U, 0.25e-3 * state.cells.mass_code[5]);  // row 5: mostly neutral carbon
  };
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  Rig rig(mpi, config, CompositionPattern::kContact, &governor);
  addCarbon(rig.state);
  auto& sidecar = rig.state.gas_composition;
  CHUI_REQUIRE(sidecar.sparseActiveRowCount() == 1U);
  const double dt = 0.5 * rig.seedAndForecast();
  governor.setBaselineOwnedBytes(
      core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(rig.state)));
  const std::uint64_t capacity = sidecar.ownedCapacityBytes();
  const std::uint64_t baseline = governor.snapshot().baseline_owned_bytes;
  const auto kept_temperature = rig.state.gas_cells.temperature_code;
  rig.state.gas_cells.temperature_code.pop_back();  // refused by the publication preparation
  const Snapshot before = snapshot(rig.state);
  CHUI_REQUIRE(refusalOf([&]() { rig.advance(dt); }).has_value());
  CHUI_REQUIRE(sameSnapshot(before, snapshot(rig.state)));
  CHUI_REQUIRE(sidecar.sparseActiveRowCount() == 1U);  // no row was activated ...
  const std::uint64_t grown = sidecar.ownedCapacityBytes();
  CHUI_REQUIRE(grown > capacity);                      // ... but its capacity exists
  CHUI_REQUIRE(governor.snapshot().baseline_owned_bytes == baseline + (grown - capacity));
  // The attempt was refused after its preparation: its deltas are live and
  // charged until the owner drops them.
  CHUI_REQUIRE(governor.snapshot().committed_bytes > 0U);
  rig.attempt->reset();
  CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U && governor.snapshot().reserved_bytes == 0U);
  CHUI_REQUIRE(governor.snapshot().baseline_owned_bytes == baseline + (grown - capacity));
  rig.state.gas_cells.temperature_code = kept_temperature;
  rig.advance(dt);
  CHUI_REQUIRE(rig.attempt->committed());
  CHUI_REQUIRE(sidecar.sparseActiveRowCount() > 1U);
  CHUI_REQUIRE(sidecar.ownedCapacityBytes() == grown);  // the retry reuses it
  CHUI_REQUIRE(governor.snapshot().baseline_owned_bytes == baseline + (grown - capacity));
}

// The bridge's retained accepted-mass buffer grows with the hierarchy (one
// 48^3 leaf replaced by a 56^3 one) while the old buffer is live. Ideal MHD with composition
// passes MP02, so this case runs fully governed. A refused growth frees the old
// buffer together with its lease, publishes nothing and is repeatable.
void testAcceptedMassGrowthRefusal(const parallel::MpiContext& mpi) {
  const core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kIdealOnly, {}, 0.0);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 30U});
  const core::UnitSystem units{};
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, units);
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  const auto bind = [&](core::SimulationState& state) {
    core::IntegratorState integrator{};
    bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
    return 0.5 * bridge.stableTimeStep(state, integrator, domain, false);
  };
  const auto step = [&](core::SimulationState& state, double dt) {
    core::IntegratorState integrator{};
    integrator.dt_time_code = dt;
    core::StepContext context{.state = state, .integrator_state = integrator};
    wi::MhdCompositionAttempt attempt(state, bridge, &governor, mpi, {});
    const wi::MhdRuntimeBridge::CompositionAttemptHooks hooks = attempt.hooks();
    bridge.advance(context, domain, 1.0, &hooks);
    CHUI_REQUIRE(attempt.committed());
  };
  const auto rebase = [&](const core::SimulationState& state) {
    governor.setBaselineOwnedBytes(
        core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
  };
  constexpr std::uint32_t k_small = 48U;  // smaller leaves exceed MP02 (512 B per active cell)
  constexpr std::uint32_t k_large = 56U;
  constexpr std::uint64_t k_small_bytes = k_small * k_small * k_small * sizeof(double);
  constexpr std::uint64_t k_large_bytes = k_large * k_large * k_large * sizeof(double);
  core::SimulationState small = makeState(frozen.config, CompositionPattern::kContact, 0U, 0U, k_small);
  rebase(small);
  const double dt_small = bind(small);
  // Binding reserves the stepper's phase and scratch bytes; the first interval
  // commits them. Their sum is what the bound hierarchy costs.
  const auto accounted = [&governor]() {
    return governor.snapshot().committed_bytes + governor.snapshot().reserved_bytes;
  };
  const std::uint64_t bound_small = accounted();
  step(small, dt_small);
  CHUI_REQUIRE(accounted() == bound_small + k_small_bytes);  // the buffer, nothing per attempt
  step(small, dt_small);
  CHUI_REQUIRE(accounted() == bound_small + k_small_bytes);

  core::SimulationState large = makeState(frozen.config, CompositionPattern::kContact, 0U, 0U, k_large);
  rebase(large);
  const double dt = bind(large);
  const std::uint64_t bound = accounted();  // includes the live old buffer
  const Snapshot before = snapshot(large);
  {
    // Even after the old lease is returned the replacement does not fit.
    core::MemoryReservation hog = governor.reserve(
        core::MemoryClass::kDiagnostic, governor.snapshot().headroom_bytes - (k_large_bytes - k_small_bytes) / 2U,
        "test.hog");
    hog.commit();
    for (int repeat = 0; repeat < 2; ++repeat) {
      CHUI_REQUIRE(contains(refusalOf([&]() { step(large, dt); }),
                            "owner=mhd.composition_transport.accepted_mass"));
      CHUI_REQUIRE(sameSnapshot(before, snapshot(large)));
      CHUI_REQUIRE(accounted() == bound - k_small_bytes + hog.bytes());  // neither old nor new
      CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
    }
  }
  CHUI_REQUIRE(bridge.telemetry().accepted_intervals == 2U);
  step(large, dt);
  CHUI_REQUIRE(bridge.telemetry().accepted_intervals == 3U);
  CHUI_REQUIRE(accounted() == bound - k_small_bytes + k_large_bytes);
}

// Table lane with cell-local mu: the same transaction, serial seam.
void testTableLaneTransaction(const parallel::MpiContext& mpi, const TableSpec& table) {
  const core::FrozenConfig config = makeConfig(Backend::kFixedHybrid, Provider::kTable, table.path, 0.0);
  const CleanRun clean = cleanRun(mpi, config);
  Rig rig(mpi, config, CompositionPattern::kContact);
  (void)rig.seedAndForecast();
  CHUI_REQUIRE(rig.bridge->compositionTransportActive() && rig.bridge->particleClosureLaneActive());
  testOneRankFault(mpi, config, clean, OneRankFault::kStageB, 0);
  testOneRankFault(mpi, config, clean, OneRankFault::kPublication, 0);
}

// The composition buffers have their own limit, (16L+188) B per active cell
// plus (16L+152) B per remote cell and 32L B of lane scratch. One rank over it
// refuses the interval everywhere before a stage buffer exists; the retry runs.
void testMemoryContract(const parallel::MpiContext& mpi, const core::FrozenConfig& config, const CleanRun& clean) {
  CHUI_REQUIRE(wi::mhdCompositionLimitBytes(19U, 1000U, 10U) == 1000U * 492U + 10U * 456U + 32U * 19U);
  CHUI_REQUIRE(wi::mhdCompositionLimitBytes(0U, 0U, 0U) == 0U);
  Rig rig(mpi, config, CompositionPattern::kContact);
  (void)rig.seedAndForecast();
  if (mpi.worldRank() == 0) rig.attempt->setMemoryContractCeilingForTest(1U);
  const auto refusal = refusalOf([&]() { rig.advance(clean.dt); });
  requireEverywhere(mpi, refusal.has_value() && !rig.attempt->committed() &&
                             sameSnapshot(clean.start, snapshot(rig.state)),
                    "one rank over the composition memory contract refuses every rank");
  CHUI_REQUIRE(mpi.worldRank() != 0 || contains(refusal, "composition transport memory contract"));
  rig.attempt->setMemoryContractCeilingForTest(~std::uint64_t{0});
  rig.advance(clean.dt);
  requireEverywhere(mpi, sameSnapshot(clean.end, snapshot(rig.state)), "the retry matches the clean interval");
  const wi::MhdCompositionMemoryContract& contract = rig.attempt->memoryContract();
  requireEverywhere(mpi, contract.need_bytes <= contract.limit_bytes &&
                             (!rig.state.gas_composition.enabled() || contract.need_bytes > 0U),
                    "the accepted interval is inside the contract");
}

// The thinnest legal patch: 2^3 cells with PLM has 4.5 face records per cell,
// the most any patch can have. The limit must admit it.
void testThinPatchInsideContract(const parallel::MpiContext& mpi) {
  core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kIdealOnly, {}, 0.0);
  frozen.config.mhd.reconstruction = core::MhdReconstructionConfigMode::kPlmMc;
  const core::UnitSystem units{};
  core::SimulationState state = makeState(frozen.config, CompositionPattern::kContact, 0U, 0U, 2U);
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, nullptr, units);
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  core::IntegratorState integrator{};
  bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  integrator.dt_time_code = 0.5 * bridge.stableTimeStep(state, integrator, domain, false);
  core::StepContext context{.state = state, .integrator_state = integrator};
  wi::MhdCompositionAttempt attempt(state, bridge, nullptr, mpi, {});
  const wi::MhdRuntimeBridge::CompositionAttemptHooks hooks = attempt.hooks();
  bridge.advance(context, domain, 1.0, &hooks);
  CHUI_REQUIRE(attempt.committed());
  CHUI_REQUIRE(attempt.memoryContract().need_bytes <= attempt.memoryContract().limit_bytes);
}

int run(const parallel::MpiContext& mpi, bool governed_case) {
  if (governed_case) {
    testAcceptedMassGrowthRefusal(mpi);
    return 0;
  }
  const TableSpec table = writeTable(
      core::UnitSystem{}, 1.0e-2,
      "chui_pass20a_table_np" + std::to_string(mpi.worldSize()) + "_rank" + std::to_string(mpi.worldRank()));
  const core::FrozenConfig constant = constantConfig(table);
  testModeAgreedAtFirstEntry(mpi, table);
  testModePreparationFailureIsAgreed(mpi, table);
  testMissingSidecarRefusedEverywhere(mpi, table);
  const CleanRun clean = cleanRun(mpi, constant);
  const int last = mpi.worldSize() - 1;  // without gas on four ranks
  testOneRankFault(mpi, constant, clean, OneRankFault::kStageA, last);
  testOneRankFault(mpi, constant, clean, OneRankFault::kStageB, std::min(1, last));
  testOneRankFault(mpi, constant, clean, OneRankFault::kClosure, 0);
  testOneRankFault(mpi, constant, clean, OneRankFault::kPublication, std::min(1, last));
  testOneRankFault(mpi, constant, clean, OneRankFault::kMissingHooks, last);
  testTerminalFaultKeepsItsType(mpi, constant, clean);
  testMemoryContract(mpi, constant, clean);
  if (mpi.worldSize() > 1) {
    testDistributedTableRefusedBeforeBind(mpi, table);
  } else {
    testFirstForecastSeesCellLocalMu(mpi);
    testGovernedForecastIsAdmitted(mpi);
    testAttemptLeases(mpi, constant, clean);
    testSparseGrowthSurvivesLaterRejection(mpi, table);
    testTableLaneTransaction(mpi, table);
    testThinPatchInsideContract(mpi);
  }
  std::filesystem::remove(table.path);
  return 0;
}

}  // namespace

#endif

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#endif
  (void)argc;
  (void)argv;
  int status = 0;
#if COSMOSIM_ENABLE_HDF5
  try {
    const parallel::MpiContext mpi;
    status = run(mpi, argc > 1 && std::string(argv[1]) == "governed");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "test_mhd_composition_transaction_mpi: %s\n", error.what());
    status = 1;
#if COSMOSIM_ENABLE_MPI
    MPI_Abort(MPI_COMM_WORLD, status);
#endif
  }
#else
  std::fprintf(stderr, "SKIPPED: the transport-table fixture needs HDF5\n");
  status = 77;  // CTest SKIP_RETURN_CODE: nothing was run
#endif
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return status;
}
