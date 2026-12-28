// Pass 20A (R20-03): the derived mean-molecular-weight cache and the
// temperature mirror are pure functions of the committed composition lanes.
//
//  * every GasThermodynamicRefreshPolicy with a mu closure re-derives mu
//    BEFORE T for exactly the rows it refreshes;
//  * rows recreated by migration (packRow/unpackRow) or by a restart (module
//    sidecar round trip) have an unknown mu; the cache guard re-derives the
//    bitwise pre-event mu and T, once per layout event, and leaves valid rows
//    and rows without a lane closure untouched;
//  * the metal mirror and the authoritative lanes are never written.

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "../support/test_require.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/retained_capacity_transaction.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/composition_particle_closure.hpp"
#include "workflows/internal/gas_composition_cache.hpp"

namespace {

namespace core = cosmosim::core;
namespace hydro = cosmosim::hydro;
namespace ph = cosmosim::physics;
using ph::ChemicalElement;
using ph::ChemicalSpecies;

constexpr double k_factor = 1.0e4;  // K per code specific energy at the reference mu

core::PhysicsConfig physicsFor(core::ThermochemistryBackendMode backend) {
  core::PhysicsConfig physics{};
  physics.thermochemistry_backend = backend;
  return physics;
}

// Row r: hydrogen with ionized fraction r / rows, plus helium.
core::SimulationState makeState(std::uint32_t rows, const core::PhysicsConfig& physics) {
  core::SimulationState state;
  state.resizeCells(rows);
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < rows; ++row) {
    state.cells.mass_code[row] = 1.0;
    state.gas_cells.gas_cell_id[row] = 700U + row;
    state.gas_cells.density_code[row] = 1.0;
    state.gas_cells.internal_energy_code[row] = 1.0 + row;
    records.push_back({.gas_cell_id = 700U + row, .parent_particle_id = std::nullopt,
                       .owning_patch_id = 1, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  const auto layout = ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(physics));
  ph::enableGasComposition(state, layout, {});
  auto& sidecar = state.gas_composition;
  for (std::uint32_t row = 0; row < rows; ++row) {
    for (std::size_t l = 0; l < sidecar.laneCount(); ++l) sidecar.setValue(l, row, 0.0);
    sidecar.setValue(layout.elementLane(ChemicalElement::kH), row, 0.75);
    sidecar.setValue(layout.elementLane(ChemicalElement::kHe), row, 0.25);
    if (sidecar.descriptor().species_lane_count == 0U) continue;
    const double ionized = 0.75 * row / rows;
    sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHII)), row, ionized);
    sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHI)), row, 0.75 - ionized);
    sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHeI)), row, 0.25);
  }
  return state;
}

std::vector<double> lanesOf(const core::SimulationState& state) {
  std::vector<double> values;
  for (std::size_t row = 0; row < state.gas_composition.rowCount(); ++row) {
    const std::vector<double> packed = state.gas_composition.packRow(row);
    values.insert(values.end(), packed.begin(), packed.end());
  }
  return values;
}

hydro::GasThermodynamicRefreshPolicy policyFor(const ph::CompositionParticleClosure* closure) {
  hydro::GasThermodynamicRefreshPolicy policy{};
  policy.adiabatic_index = 5.0 / 3.0;
  policy.temperature_k_per_internal_energy_code = k_factor;
  policy.mean_molecular_weight = closure;
  return policy;
}

// Independent oracle (amu): one particle per nucleus plus free electrons.
double oracleMu(std::uint32_t row, std::uint32_t rows) {
  const double h = ph::chemicalSpeciesInfo(ChemicalSpecies::kHI).mass_amu;
  const double he = ph::chemicalSpeciesInfo(ChemicalSpecies::kHeI).mass_amu;
  const double ionized = 0.75 * row / rows;
  return 1.0 / ((0.75 + ionized) / h + 0.25 / he);
}

double oracleTemperature(double mu_amu, double u) {
  return k_factor * u * mu_amu * (1.66053906660e-24 / 1.67262192369e-24) /
      hydro::k_part1_reference_mean_molecular_weight;
}

bool close(double a, double b) { return std::abs(a - b) <= 1.0e-13 * std::abs(b); }

void testRefreshRederivesMuBeforeTemperature() {
  constexpr std::uint32_t k_rows = 4U;
  const core::PhysicsConfig physics = physicsFor(core::ThermochemistryBackendMode::kFixedHybrid);
  const auto closure = ph::CompositionParticleClosure::makeFromConfig(physics);
  core::SimulationState state = makeState(k_rows, physics);
  auto& sidecar = state.gas_composition;
  for (std::size_t row = 0; row < k_rows; ++row) sidecar.mean_molecular_weight[row] = 7.0;  // stale
  const std::vector<double> lanes = lanesOf(state);
  // Without a closure (legacy callers) the cache is taken as it is.
  (void)hydro::refreshGasThermodynamicCell(state, 1U, policyFor(nullptr));
  CHUI_REQUIRE(sidecar.mean_molecular_weight[1] == 7.0);
  CHUI_REQUIRE(close(state.gas_cells.temperature_code[1], oracleTemperature(7.0, 2.0)));
  // With it: mu and T of the touched rows only.
  const std::vector<hydro::GasThermodynamicTouch> touched{{.cell_row = 1U, .internal_energy_before_code = 2.0}};
  (void)hydro::refreshGasThermodynamics(state, touched, policyFor(&closure));
  CHUI_REQUIRE(close(sidecar.mean_molecular_weight[1], oracleMu(1U, k_rows)));
  CHUI_REQUIRE(close(state.gas_cells.temperature_code[1], oracleTemperature(oracleMu(1U, k_rows), 2.0)));
  CHUI_REQUIRE(sidecar.mean_molecular_weight[2] == 7.0);
  (void)hydro::refreshAllGasThermodynamics(state, policyFor(&closure));
  for (std::uint32_t row = 0; row < k_rows; ++row) {
    CHUI_REQUIRE(close(sidecar.mean_molecular_weight[row], oracleMu(row, k_rows)));
    CHUI_REQUIRE(close(state.gas_cells.temperature_code[row], oracleTemperature(oracleMu(row, k_rows), 1.0 + row)));
  }
  CHUI_REQUIRE(lanes == lanesOf(state));
}

void testLayoutEventsRederiveExactly() {
  constexpr std::uint32_t k_rows = 5U;
  const core::PhysicsConfig physics = physicsFor(core::ThermochemistryBackendMode::kFixedHybrid);
  const auto closure = ph::CompositionParticleClosure::makeFromConfig(physics);
  core::SimulationState state = makeState(k_rows, physics);
  (void)hydro::refreshAllGasThermodynamics(state, policyFor(&closure));
  auto& sidecar = state.gas_composition;
  const std::vector<double> mu(sidecar.mean_molecular_weight.begin(), sidecar.mean_molecular_weight.end());
  const std::vector<double> temperature(state.gas_cells.temperature_code.begin(),
                                        state.gas_cells.temperature_code.end());
  cosmosim::workflows::internal::GasCompositionCacheGuard guard;
  auto report = guard.rederiveAfterLayoutEvent(state, closure, k_factor);
  CHUI_REQUIRE(report.scanned && report.rederived == 0U && report.unresolved == 0U);
  CHUI_REQUIRE(!guard.rederiveAfterLayoutEvent(state, closure, k_factor).scanned);  // no event, no scan
  // Migration: a received row is rebuilt from its packed lanes.
  const std::vector<double> payload = sidecar.packRow(3U);
  sidecar.unpackRow(3U, payload, 703U);
  state.gas_cells.temperature_code[3] = -1.0;
  sidecar.mean_molecular_weight[2] = 5.0;  // a valid cache is not the guard's to change
  CHUI_REQUIRE(std::isnan(sidecar.mean_molecular_weight[3]));
  state.bumpCellIndexGeneration();
  report = guard.rederiveAfterLayoutEvent(state, closure, k_factor);
  CHUI_REQUIRE(report.scanned && report.rederived == 1U && report.unresolved == 0U);
  CHUI_REQUIRE(sidecar.mean_molecular_weight[3] == mu[3] && state.gas_cells.temperature_code[3] == temperature[3]);
  CHUI_REQUIRE(sidecar.mean_molecular_weight[2] == 5.0);
  sidecar.mean_molecular_weight[2] = mu[2];
  // Restart: the lanes survive in the module block, the cache does not.
  ph::packGasCompositionIntoModuleSidecar(state);
  sidecar = core::GasCompositionSidecar{};
  CHUI_REQUIRE(!guard.rederiveAfterLayoutEvent(state, closure, k_factor).scanned);
  CHUI_REQUIRE(!ph::ensureGasCompositionInitialized(state, physics));  // restored, not initialized
  for (std::uint32_t row = 0; row < k_rows; ++row) {
    CHUI_REQUIRE(std::isnan(sidecar.mean_molecular_weight[row]));
    state.gas_cells.temperature_code[row] = -1.0;
  }
  report = guard.rederiveAfterLayoutEvent(state, closure, k_factor);
  CHUI_REQUIRE(report.rederived == k_rows && report.unresolved == 0U);
  for (std::uint32_t row = 0; row < k_rows; ++row) {
    CHUI_REQUIRE(sidecar.mean_molecular_weight[row] == mu[row]);
    CHUI_REQUIRE(state.gas_cells.temperature_code[row] == temperature[row]);
  }
}

// equilibrium_primordial has no lane closure: the unknown mu stays unknown
// (counted), it is never replaced by a default.
void testUnresolvedStaysUnknown() {
  const core::PhysicsConfig physics = physicsFor(core::ThermochemistryBackendMode::kEquilibriumPrimordial);
  const auto closure = ph::CompositionParticleClosure::makeFromConfig(physics);
  core::SimulationState state = makeState(2U, physics);
  auto& sidecar = state.gas_composition;
  sidecar.mean_molecular_weight[0] = std::numeric_limits<double>::quiet_NaN();
  sidecar.mean_molecular_weight[1] = 1.2;
  state.gas_cells.temperature_code[0] = 42.0;
  cosmosim::workflows::internal::GasCompositionCacheGuard guard;
  const auto report = guard.rederiveAfterLayoutEvent(state, closure, k_factor);
  CHUI_REQUIRE(report.scanned && report.rederived == 0U && report.unresolved == 1U);
  CHUI_REQUIRE(std::isnan(sidecar.mean_molecular_weight[0]) && sidecar.mean_molecular_weight[1] == 1.2);
  CHUI_REQUIRE(state.gas_cells.temperature_code[0] == 42.0);
}

// BAR-B04: composition creation and restart restore are admitted by the
// memory governor before anything is allocated.
core::SimulationState makeBareState(std::uint32_t rows) {
  core::SimulationState state;
  state.resizeCells(rows);
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < rows; ++row) {
    state.cells.mass_code[row] = 1.0;
    state.gas_cells.gas_cell_id[row] = 900U + row;
    records.push_back({.gas_cell_id = 900U + row, .parent_particle_id = std::nullopt,
                       .owning_patch_id = 1, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  return state;
}

bool refusedBeforeAllocation(core::SimulationState& state, const core::PhysicsConfig& physics,
                             std::uint64_t limit) {
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = limit});
  try {
    (void)ph::ensureGasCompositionInitialized(state, physics, &governor);
  } catch (const core::MemoryAdmissionError&) {
    const auto snapshot = governor.snapshot();
    return !state.gas_composition.enabled() && state.gas_composition.ownedCapacityBytes() == 0U &&
        snapshot.reserved_bytes == 0U && snapshot.committed_bytes == 0U &&
        snapshot.baseline_owned_bytes == 0U;
  }
  return false;
}

// Success keeps exactly the retained capacity in the governor baseline.
std::uint64_t admitAndMeasure(core::SimulationState& state, const core::PhysicsConfig& physics,
                              bool expect_initialized) {
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1U << 26U});
  governor.setBaselineOwnedBytes(1000U);
  CHUI_REQUIRE(ph::ensureGasCompositionInitialized(state, physics, &governor) == expect_initialized);
  const std::uint64_t owned = state.gas_composition.ownedCapacityBytes();
  const auto snapshot = governor.snapshot();
  CHUI_REQUIRE(snapshot.baseline_owned_bytes == 1000U + owned);
  CHUI_REQUIRE(snapshot.reserved_bytes == 0U && snapshot.committed_bytes == 0U);
  CHUI_REQUIRE(snapshot.peak_accounted_bytes >= 1000U + owned);
  return owned;
}

void testCompositionAdmission(const core::PhysicsConfig& physics, std::uint32_t rows,
                              bool explicit_sparse_row) {
  core::SimulationState state = makeBareState(rows);
  CHUI_REQUIRE(rows == 0U || refusedBeforeAllocation(state, physics, 64U));  // zero rows need no bytes
  const std::uint64_t owned = admitAndMeasure(state, physics, true);
  CHUI_REQUIRE(owned > 0U || rows == 0U);
  auto& sidecar = state.gas_composition;
  // The reservation is sized before allocating, so the forecast must be exact.
  CHUI_REQUIRE(owned == core::GasCompositionSidecar::forecastCapacityBytes(
                            sidecar.descriptor(), sidecar.sparseLaneCount(), rows, 0U));
  if (explicit_sparse_row) {
    CHUI_REQUIRE(sidecar.sparseStorageEnabled());
    cosmosim::core::RetainedCapacityTransaction capacity([&sidecar] { return sidecar.ownedCapacityBytes(); });
    sidecar.planSparseRowCapacity(capacity, 1U);
    capacity.execute(nullptr, core::MemoryClass::kCanonicalPersistent, "test.sparse");
    sidecar.activateSparseRow(1U);
    sidecar.setValue(sidecar.sparseLaneBegin(), 1U, 0.25);
  }
  const std::vector<double> row = rows > 1U ? sidecar.packRow(1U) : std::vector<double>{};
  ph::packGasCompositionIntoModuleSidecar(state);
  sidecar = core::GasCompositionSidecar{};
  CHUI_REQUIRE(rows == 0U || refusedBeforeAllocation(state, physics, 64U));  // zero rows need no bytes
  const std::uint64_t restored = admitAndMeasure(state, physics, false);
  CHUI_REQUIRE(rows == 0U || restored >= owned);
  CHUI_REQUIRE(sidecar.rowCount() == rows);
  if (rows > 1U) {
    const std::vector<double> after = sidecar.packRow(1U);
    for (std::size_t i = 0; i < row.size(); ++i) {
      CHUI_REQUIRE(after[i] == row[i] || (std::isnan(after[i]) && std::isnan(row[i])));
    }
  }
}

void testCompositionAdmissionCases() {
  const core::PhysicsConfig dense = physicsFor(core::ThermochemistryBackendMode::kFixedHybrid);
  testCompositionAdmission(dense, 4096U, false);
  testCompositionAdmission(dense, 0U, false);
  core::PhysicsConfig sparse = physicsFor(core::ThermochemistryBackendMode::kFixedDetailed);
  sparse.chemistry_adaptive_selection = core::ChemistryAdaptiveSelectionConfig::kLocalV1;
  testCompositionAdmission(sparse, 4096U, true);
  // A run without Part 2 composition reserves and allocates nothing.
  core::SimulationState state = makeBareState(8U);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 64U});
  CHUI_REQUIRE(!ph::ensureGasCompositionInitialized(state, core::PhysicsConfig{}, &governor));
  CHUI_REQUIRE(governor.snapshot().peak_reserved_bytes == 0U && !state.gas_composition.enabled());
}

// BAR-B04: the composition image written for a restart is admitted before it
// is allocated, and the governor baseline follows its replacement.
void testRestartImageAdmission() {
  const core::PhysicsConfig physics = physicsFor(core::ThermochemistryBackendMode::kFixedHybrid);
  core::SimulationState state = makeBareState(4096U);
  (void)ph::ensureGasCompositionInitialized(state, physics);
  const std::uint64_t width = state.gas_composition.packedRowWidth();
  const std::uint64_t image_bytes = 24U + 4096U * (sizeof(std::uint64_t) + width * sizeof(double));
  const auto image = [&state] { return state.sidecars.find(ph::k_gas_composition_module); };

  core::MemoryGovernor small(core::MemoryGovernorPolicy{.hard_limit_bytes = image_bytes - 1U});
  bool refused = false;
  try {
    ph::packGasCompositionIntoModuleSidecar(state, &small);
  } catch (const core::MemoryAdmissionError&) {
    refused = true;
  }
  CHUI_REQUIRE(refused && image() == nullptr);
  CHUI_REQUIRE(small.snapshot().reserved_bytes == 0U && small.snapshot().committed_bytes == 0U);

  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1U << 26U});
  governor.setBaselineOwnedBytes(1000U);
  ph::packGasCompositionIntoModuleSidecar(state, &governor);
  CHUI_REQUIRE(image() != nullptr && image()->payload.size() == image_bytes);
  CHUI_REQUIRE(image()->payload.capacity() == image_bytes);
  CHUI_REQUIRE(governor.snapshot().baseline_owned_bytes == 1000U + image_bytes);
  // The next checkpoint replaces the image: old and new coexist while it is
  // built, and only the new one stays in the baseline.
  ph::packGasCompositionIntoModuleSidecar(state, &governor);
  const auto snapshot = governor.snapshot();
  CHUI_REQUIRE(snapshot.baseline_owned_bytes == 1000U + image_bytes);
  CHUI_REQUIRE(snapshot.peak_accounted_bytes >= 1000U + 2U * image_bytes);
  CHUI_REQUIRE(snapshot.reserved_bytes == 0U && snapshot.committed_bytes == 0U);
}

// A18: only a fresh cosmological start gets the residual electrons. A
// checkpointed composition is restored as written, never re-seeded.
void testResumeKeepsCheckpointedElectrons() {
  core::SimulationConfig config = core::loadFrozenConfigFromString(
      "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n", "a18_resume").config;
  config.physics = physicsFor(core::ThermochemistryBackendMode::kFixedHybrid);
  config.mode.mode = core::SimulationMode::kCosmoCube;
  core::SimulationState state = makeBareState(4U);
  (void)ph::ensureGasCompositionInitialized(state, config.physics);  // neutral, as before A18
  const std::vector<double> before = lanesOf(state);
  ph::packGasCompositionIntoModuleSidecar(state);
  state.gas_composition = core::GasCompositionSidecar{};
  CHUI_REQUIRE(!ph::ensureGasCompositionInitialized(state, config));  // restored, not initialized
  const std::vector<double> after = lanesOf(state);
  CHUI_REQUIRE(after.size() == before.size());
  for (std::size_t i = 0; i < after.size(); ++i) {
    CHUI_REQUIRE(after[i] == before[i] || (std::isnan(after[i]) && std::isnan(before[i])));
  }
}

}  // namespace

int main() {
  testResumeKeepsCheckpointedElectrons();
  testRestartImageAdmission();
  testCompositionAdmissionCases();
  testRefreshRederivesMuBeforeTemperature();
  testLayoutEventsRederiveExactly();
  testUnresolvedStaysUnknown();
  return 0;
}
