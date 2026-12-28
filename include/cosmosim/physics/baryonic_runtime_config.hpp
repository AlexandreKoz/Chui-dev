#pragma once

#include <memory>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/physics/ism_dust_sgs.hpp"
#include "cosmosim/physics/metal_cooling_table.hpp"
#include "cosmosim/physics/metal_ion_network.hpp"
#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/physics/thermochemistry_operator.hpp"

namespace cosmosim::core {
class SimulationState;
}

namespace cosmosim::physics {

// ---------------------------------------------------------------------------
// CHUI Part 2 translation of validated core::PhysicsConfig into physics
// objects. Resolved ONCE at runtime construction (never inside cell loops).
// ---------------------------------------------------------------------------
[[nodiscard]] ThermochemistryBackend thermochemistryBackendFromConfig(const core::PhysicsConfig& physics);
[[nodiscard]] bool part2ThermochemistrySelected(const core::PhysicsConfig& physics);
[[nodiscard]] CompositionLayoutRequest compositionLayoutRequestFromConfig(const core::PhysicsConfig& physics);
[[nodiscard]] PrimordialCompositionPolicy primordialPolicyFromConfig(const core::PhysicsConfig& physics);
// cosmo_cube and zoom_in: the runs whose thermochemistry couples to the CMB.
[[nodiscard]] bool cosmologicalThermochemistry(const core::SimulationConfig& config) noexcept;
// Residual free electrons per H nucleus of a cosmological start,
// x_e = 1.2e-5 sqrt(Omega_m) / (h Omega_b) (Peebles 1993, as quoted by Abel et
// al. 1997, arXiv:astro-ph/9706262); zero in other runs. Throws when the
// cosmology gives no fraction in [0, 1].
[[nodiscard]] double initialElectronsPerHydrogen(const core::SimulationConfig& config);

// The overloads taking the whole SimulationConfig are the ones a run must use:
// a fresh composition then carries initialElectronsPerHydrogen(config). The
// PhysicsConfig overloads know no cosmology and create neutral gas. Neither
// changes a composition that is present or restored from a checkpoint.
//
// Idempotent: enables the composition sidecar with the configured layout on
// a state whose gas carries none yet (fresh initial conditions), using the
// explicit primordial + solar-pattern initialization policy; verifies the
// layout when it is already present (e.g. restored from a restart). No-op
// when Part 2 composition is not selected. Returns true if it initialized.
bool ensureGasCompositionInitialized(core::SimulationState& state, const core::PhysicsConfig& physics,
                                     core::MemoryGovernor* governor = nullptr);

// The same operation in two steps, for callers that must agree a refusal
// across ranks before anything is published. prepare reserves every byte with
// the governor before allocating and leaves the state untouched; publish moves
// the built sidecar into the state and adds it to the governor baseline.
struct GasCompositionInitialization {
  bool required = false;     // a built sidecar is waiting for publication
  bool initialized = false;  // fresh creation (not a restart restore)
  core::MemoryReservation persistent;  // declared before the storage it covers, so it outlives it
  core::GasCompositionSidecar sidecar;
};
[[nodiscard]] GasCompositionInitialization prepareGasCompositionInitialization(
    const core::SimulationState& state, const core::PhysicsConfig& physics, core::MemoryGovernor* governor);
[[nodiscard]] GasCompositionInitialization prepareGasCompositionInitialization(
    const core::SimulationState& state, const core::SimulationConfig& config, core::MemoryGovernor* governor);
bool ensureGasCompositionInitialized(core::SimulationState& state, const core::SimulationConfig& config,
                                     core::MemoryGovernor* governor = nullptr);
void publishGasCompositionInitialization(core::SimulationState& state, GasCompositionInitialization&& prepared,
                                         core::MemoryGovernor* governor);

// Data products owned by the runtime (immutable, shared across cells).
struct BaryonicDataProducts {
  std::shared_ptr<const UvBackgroundTable> uv_background;
  std::shared_ptr<const MetalCoolingTable> metal_cooling_table;
  // C02 metal-ion ladder dataset (schema chui_metal_ion_rates_v1), loaded
  // only when physics.chemistry_metal_ion_elements != none.
  std::shared_ptr<const MetalIonRateTable> metal_ion_rate_table;
  // Part 2.5: metal-table / CHUI UVB compatibility decision (only meaningful
  // when metal_cooling_table is loaded). An accepted mismatch is recorded in
  // the normalized configuration (metal_cooling_accept_uv_background_mismatch
  // = true is part of the config hash) and in this diagnostic.
  UvBackgroundCompatibility uv_background_compatibility;
};
// Loads every external data file required by the configuration. Missing or
// corrupt data throw SourceModelUnavailableError with acquisition guidance;
// nothing is synthesized.
[[nodiscard]] BaryonicDataProducts loadBaryonicDataProducts(const core::PhysicsConfig& physics);

[[nodiscard]] ThermochemistryOperatorConfig makeThermochemistryOperatorConfig(
    const core::SimulationConfig& config, const core::UnitSystem& units, const BaryonicDataProducts& data);

[[nodiscard]] IsmRegimeConfig makeIsmRegimeConfig(const core::PhysicsConfig& physics);
[[nodiscard]] DustConfig makeDustConfig(const core::PhysicsConfig& physics);
[[nodiscard]] SgsConfig makeSgsConfig(const core::PhysicsConfig& physics);

}  // namespace cosmosim::physics
