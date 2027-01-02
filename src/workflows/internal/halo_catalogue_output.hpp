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

// A resume into another output directory takes over the catalogue the next one
// links to: the latest up to the checkpoint's step, found beside the checkpoint.
// Collective.
void carryHaloCatalogueAcrossResume(const core::SimulationConfig& config, const parallel::MpiContext& mpi,
                                    const std::filesystem::path& checkpoint_path,
                                    const std::filesystem::path& shared_run_directory,
                                    std::uint64_t resumed_step, std::uint64_t config_hash);

}  // namespace cosmosim::workflows::internal
