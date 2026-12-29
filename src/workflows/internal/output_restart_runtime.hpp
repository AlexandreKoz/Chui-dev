#pragma once

#include <string_view>

#include "cosmosim/workflows/output_restart_runtime.hpp"

namespace cosmosim::core {
class HierarchicalTimeBinScheduler;
struct IntegratorState;
class ProfilerSession;
struct FrozenConfig;
struct SimulationConfig;
struct SimulationState;
}

namespace cosmosim::io {
struct GravityForceCachePersistentState;
struct OutputCadencePersistentState;
struct RestartReadResult;
}

namespace cosmosim::parallel {
struct DistributedExecutionTopology;
class MpiContext;
}

namespace cosmosim::core {
class MemoryGovernor;
}

namespace cosmosim::workflows::internal {

void validateRestartResumeTopologyOrThrow(
    const io::RestartReadResult& restart,
    const core::SimulationConfig& config,
    const core::FrozenConfig& frozen_config,
    const parallel::MpiContext& mpi_context);

// Gas cell IDs and the IDs of every other particle are written as one
// ParticleIDs set. Refuses on every rank if one repeats anywhere in the run
// (gas particle rows mirror their cell and are not counted twice). Collective.
void requireUniqueSnapshotParticleIds(
    const core::SimulationState& state,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view context);

// The production output path of one boundary (science snapshot and/or restart
// checkpoint), callable by integration tests without a stage view. Collective.
// `snapshot_interval_steps` is the step cadence the checkpoint persists.
bool writeRuntimeOutputs(
    const core::FrozenConfig& frozen_config,
    const core::SimulationState& state,
    const core::IntegratorState& integrator_state,
    const core::HierarchicalTimeBinScheduler& scheduler,
    const core::HierarchicalTimeBinScheduler& gas_cell_scheduler,
    const workflows::GravityRestartStateProvider& gravity_state,
    const workflows::AnalysisRuntime& analysis_state,
    const workflows::RuntimeServices& services,
    ReferenceWorkflowReport& report,
    core::ProfilerSession& profiler,
    bool snapshot_due,
    bool checkpoint_due,
    std::uint64_t snapshot_interval_steps);

}  // namespace cosmosim::workflows::internal
