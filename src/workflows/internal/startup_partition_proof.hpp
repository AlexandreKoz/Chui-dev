#pragma once

// Pass 20B (R20-04): exact startup ownership proof. Startup placement is a
// removal-only filter of a replicated initial state, so the proof needs no
// gather: (1) collectively, every rank compares its own (family, stable ID,
// intended owner) records bit for bit with rank 0's, in fixed chunks; (2)
// locally, each rank's retained set equals exactly the records planned for it.
// Together: every entity is retained once, by its planned owner.

#include <cstdint>
#include <string_view>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {

// Records per broadcast chunk; three 64-bit words each.
inline constexpr std::uint64_t k_startup_proof_chunk_records = 4096U;

// Collective over the communicator. `include_owner` false compares identity
// only (before planning). Throws the same message on every rank; the state is
// not modified.
void requireExactReplicatedStartupRecords(
    const core::SimulationState& state,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* governor,
    bool include_owner,
    std::string_view disagreement_message);

// The stable IDs this rank is planned to retain, taken before compaction.
struct StartupRetention {
  std::vector<std::uint64_t> particle_ids;
  std::vector<std::uint64_t> patch_ids;
  std::vector<std::uint64_t> gas_cell_ids;
  [[nodiscard]] static std::uint64_t bytesUpperBound(const core::SimulationState& state);
};

[[nodiscard]] StartupRetention planStartupRetention(
    const core::SimulationState& state, std::uint32_t world_rank);

// Local. Throws unless the compacted state holds exactly the planned IDs, each
// once, and every retained particle and patch names this rank as owner.
void requireStartupRetention(
    const core::SimulationState& state, std::uint32_t world_rank, const StartupRetention& planned);

}  // namespace cosmosim::workflows::internal
