#include "workflows/internal/snapshot_identity.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {

void requireUniqueSnapshotParticleIds(
    const core::SimulationState& state,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view context) {
  std::vector<std::uint64_t> ids;
  core::MemoryReservation ids_reservation;
  std::exception_ptr failure;
  try {
    const std::size_t capacity = state.cells.size() + state.particles.size();
    if (memory_governor != nullptr && capacity != 0U) {
      ids_reservation = memory_governor->reserve(
          core::MemoryClass::kDiagnostic, capacity * sizeof(std::uint64_t),
          "workflow.output.snapshot_particle_ids");
      ids_reservation.commit();
    }
    ids.reserve(capacity);
    ids.assign(state.gas_cells.gas_cell_id.begin(), state.gas_cells.gas_cell_id.end());
    for (std::size_t row = 0; row < state.particles.size(); ++row) {
      // A single-species rank keeps no species lane.
      if (state.particleSpeciesTag(row) !=
          static_cast<std::uint32_t>(core::ParticleSpecies::kGas)) {
        ids.push_back(state.particle_sidecar.particle_id[row]);
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "snapshot ParticleIDs gathering");
  // Sized to the IDs: a small run does not need the 64 MiB default, which a
  // tight memory budget may refuse.
  const std::uint64_t global_ids = mpi_context.allreduceSumUint64(static_cast<std::uint64_t>(ids.size()));
  const std::uint64_t workspace_bytes = std::clamp<std::uint64_t>(
      std::min<std::uint64_t>(global_ids, parallel::k_exact_ownership_validation_workspace_limit_bytes / 64U) * 64U,
      // One thirty-second of the workspace holds the per-rank counters.
      std::max<std::uint64_t>(
          parallel::k_exact_ownership_min_workspace_bytes,
          32U * (64U * static_cast<std::uint64_t>(mpi_context.worldSize()) + 4096U)),
      parallel::k_exact_ownership_validation_workspace_limit_bytes);
  const parallel::ExactOwnershipPartitionReport report =
      parallel::validateExactGlobalOwnershipPartition(mpi_context, ids, ids, memory_governor, workspace_bytes);
  if (report.duplicate_count != 0U) {
    // The count is reduced over all ranks, so every rank throws here.
    throw std::runtime_error(
        std::string(context) + ": " + std::to_string(report.duplicate_count) +
        " ParticleIDs are repeated between gas cells and particles");
  }
}

}  // namespace cosmosim::workflows::internal
