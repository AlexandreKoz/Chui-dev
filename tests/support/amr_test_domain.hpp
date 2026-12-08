#pragma once

// Declares the global AMR hierarchy domain on ProductionAmrHydroOptions for
// standalone tests, mirroring what production does (hydro_amr_runtime passes
// the collectively reduced patch-hierarchy bounding box). Since P1-55-02 a
// deep or edge stencil ghost may use the physical closure only beyond a
// DECLARED non-periodic domain wall; with the domain undeclared (extent 0)
// such ghosts fail closed as missing interface data. Tests that drive
// advanceProductionAmrHydro directly on a non-periodic hierarchy must
// therefore declare the domain explicitly.

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::tests {

inline void declareAmrHierarchyDomain(const core::SimulationState& state,
                                      amr::ProductionAmrHydroOptions& options) {
  const auto& p = state.patches;
  if (p.patch_id.empty()) {
    throw std::invalid_argument("declareAmrHierarchyDomain: state has no AMR patches");
  }
  std::array<double, 3> lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::infinity()};
  std::array<double, 3> hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};
  for (std::size_t i = 0; i < p.patch_id.size(); ++i) {
    const std::array<double, 3> origin{p.origin_x_comoving[i], p.origin_y_comoving[i], p.origin_z_comoving[i]};
    const std::array<double, 3> extent{p.extent_x_comoving[i], p.extent_y_comoving[i], p.extent_z_comoving[i]};
    for (std::size_t a = 0; a < 3U; ++a) {
      lo[a] = std::min(lo[a], origin[a]);
      hi[a] = std::max(hi[a], origin[a] + extent[a]);
    }
  }
  options.domain_origin_comoving = lo;
  options.domain_extent_comoving = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
}

}  // namespace cosmosim::tests
