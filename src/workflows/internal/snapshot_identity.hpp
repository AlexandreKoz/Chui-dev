#pragma once

#include <string_view>

namespace cosmosim::core {
class MemoryGovernor;
struct SimulationState;
}

namespace cosmosim::parallel {
class MpiContext;
}

namespace cosmosim::workflows::internal {

// Gas cell IDs and the IDs of every other particle are written as one
// ParticleIDs set. Refuses on every rank if one repeats anywhere in the run
// (gas particle rows mirror their cell and are not counted twice). Collective.
void requireUniqueSnapshotParticleIds(
    const core::SimulationState& state,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view context);

}  // namespace cosmosim::workflows::internal
