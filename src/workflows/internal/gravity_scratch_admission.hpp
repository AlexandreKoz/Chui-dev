#pragma once

// Stabilization II (WP05): collective exception boundary for the TreePM
// all-particle index scratch.
//
// Contract. Whether the scratch is needed is rank-local (active subset,
// identity-target request), so the phase first votes whether it runs at all
// (one allreduce). If it runs, EVERY rank-local operation that can throw is
// performed BEFORE the single collective failure vote:
//   * governed scratch admission (MemoryGovernor refusal, bad_alloc),
//   * extent validation of the admitted view,
//   * representability of every local index in the uint32 local-index lane
//     (checked once, up front, against `max_local_index`),
//   * the index fill itself.
// After the vote nothing can throw, so either every rank returns with its
// scratch filled (or untouched when it needed none) or every rank throws:
// the failing rank rethrows its own exception, peers throw a collective
// "aborted because N peer rank(s) reported failure" error. No rank can enter
// the next collective of the TreePM sequence alone.
//
// Formerly the extent check and a per-index uint32 overflow check ran after
// the vote, so a rank-local throw there let the peers proceed into the next
// collective (deadlock).

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

#include "cosmosim/core/simulation_state_runtime.hpp"
#include "cosmosim/workflows/runtime_services.hpp"

namespace cosmosim::workflows::internal {

inline constexpr std::uint64_t k_gravity_local_index_max =
    std::numeric_limits<std::uint32_t>::max();

// Returns true when this rank's scratch was (re)filled. `workspace` may be
// null only when `local_admission_needed` is false. `max_local_index` is the
// largest index the local-index lane can hold (production: UINT32_MAX; tests
// lower it to exercise the representability failure without 2^32 rows).
bool admitAllParticleIndexScratchCollective(
    const RuntimeServices& services,
    bool local_admission_needed,
    core::TransientStepWorkspace* workspace,
    std::size_t particle_count,
    std::string_view phase_name,
    std::uint64_t max_local_index = k_gravity_local_index_max);

}  // namespace cosmosim::workflows::internal
