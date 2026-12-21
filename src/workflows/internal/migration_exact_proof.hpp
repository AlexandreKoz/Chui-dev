#pragma once

#include <cstdint>
#include <string_view>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {

// Pass 17A2 (M16-04): exact distributed proof that a candidate produced by a
// PURE migration (ownership relocation only, no regrid, no solver update)
// preserved every owned authoritative record.
//
// For each record family (owned particles, owned gas cells, owned AMR patches,
// authoritative magnetic face-flux patch records) the proof runs two exact
// global multiset comparisons through the bounded-workspace
// parallel::validateExactGlobalOwnershipPartition (allreduced verdict):
//
//  1. stable-ID coverage: the global multiset of owned stable IDs after the
//     migration equals the multiset before it (no duplicate, missing or extra
//     owner; this is the global ID/plan bijection, never a hash);
//  2. field coverage: the same comparison over per-record keys that mix the
//     stable ID with the bit patterns of every relocation-invariant field
//     (positions, velocities, mass, gas conserved/primitive lanes, patch
//     geometry, every magnetic face flux in deterministic lane order). A
//     record whose fields changed in flight appears as one missing plus one
//     extra key. The field key is a 64-bit mixing fingerprint, so field
//     equality carries a 2^-64 per-record collision probability; identity
//     coverage (step 1) is exact and does not rely on it.
//
// The coefficient/provider table identity of the magnetic payload must be
// unchanged locally and the verdict of that check is voted collectively.
// Scheduler-lane identity is proven by the caller (scheduler records are
// owned by the HierarchicalTimeBinScheduler, not the state).
//
// Collective contract: every rank must call this with the same family
// layout; local preparation failures are voted before each comparison.
// Key scratch is admitted through the governor (kScratchArena) before it is
// allocated and is released between families, so the peak is two key lanes
// of the largest local family plus the validator's fixed workspace.
struct PureMigrationProofReport {
  std::uint64_t global_particle_count = 0U;
  std::uint64_t global_gas_cell_count = 0U;
  std::uint64_t global_patch_count = 0U;
  std::uint64_t global_magnetic_patch_count = 0U;
};

[[nodiscard]] PureMigrationProofReport provePureMigrationExact(
    const core::SimulationState& before,
    const core::SimulationState& after,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view caller);

}  // namespace cosmosim::workflows::internal
