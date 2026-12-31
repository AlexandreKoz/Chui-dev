#pragma once

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/workflows/runtime_services.hpp"

namespace cosmosim::workflows::internal {

// P-04: when analysis.enable_halo_workflow is set, writes the halo and subhalo
// catalogue of an accepted state beside its science snapshot. Collective: every
// rank calls it; a failure on any rank fails all of them.
void writeHaloCatalogueIfEnabled(const core::SimulationConfig& config, const core::SimulationState& state,
                                 const core::IntegratorState& integrator_state, const RuntimeServices& services,
                                 const std::filesystem::path& shared_run_directory);

}  // namespace cosmosim::workflows::internal
