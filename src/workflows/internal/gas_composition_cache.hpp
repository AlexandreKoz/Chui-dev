#pragma once

// Pass 20A (R20-03): owner rule of the derived gas composition caches.
//
//   mu cache  = particle closure of the COMMITTED composition lanes
//   T  mirror = gasTemperatureFactor(mu) * u
//
// Every owner that commits composition lanes re-derives the rows it wrote
// (hydro::GasThermodynamicRefreshPolicy::mean_molecular_weight, the MHD
// publication, the hydro/AMR composition commits, element diffusion). What
// remains are the layout events that recreate rows without a composition
// commit: restart restore, migration unpack, AMR restriction/prolongation.
// They leave mu unknown (NaN, never persisted), and this guard re-derives
// exactly those rows, once per layout event, before a consumer reads them.
// Because the rule is a pure function of the persisted lanes, a restarted or
// migrated row gets the value it had before. There is no second mu lane.

#include <cstddef>
#include <cstdint>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"

namespace cosmosim::workflows::internal {

struct GasCompositionCacheReport {
  bool scanned = false;        // false: no layout event since the last call
  std::size_t rederived = 0U;  // rows whose unknown mu (and T) was re-derived
  std::size_t unresolved = 0U; // rows without a lane closure (stay unknown)
};

class GasCompositionCacheGuard {
 public:
  // Rank-local, allocation-free. O(1) when no layout event happened.
  GasCompositionCacheReport rederiveAfterLayoutEvent(
      core::SimulationState& state, const hydro::GasMeanMolecularWeightClosure& closure,
      double temperature_k_per_internal_energy_code) noexcept;

 private:
  bool m_seen = false;
  std::uint64_t m_cell_index_generation = 0U;
  std::uint64_t m_gas_identity_generation = 0U;
  std::size_t m_rows = 0U;
};

}  // namespace cosmosim::workflows::internal
