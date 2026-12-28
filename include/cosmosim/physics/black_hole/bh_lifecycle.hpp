#pragma once

// CHUI-RT-BH-AGN-REF-v1 pass 02 (A03): authoritative BH population lifecycle.
//
// A merger retires the absorbed particle ID. Retirement is a population
// EVENT, not a mirror-synchronization hint: the retired ID is
//  (1) recorded in the rank-local retired-ID lineage ledger (run-persistent
//      module block chui_bh_retired_ids_v1, carried by native restart), so
//      the particle-ID registry keeps it OCCUPIED forever (never reused), and
//  (2) reported through StepContext::retired_particle_ids so the
//      TimeCoordinator removes it exactly once from the distributed
//      expected-ID ledger (collective, shard-independent; see
//      applyRetiredParticleIdsToExpectedShard).
// Births use the existing newly_created_particle_ids path.

#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::core {
class SimulationState;
}

namespace cosmosim::physics {

inline constexpr const char* k_bh_retired_ids_module = "chui_bh_retired_ids_v1";
inline constexpr std::uint32_t k_bh_retired_ids_schema = 1U;

// Sorted unique retired particle IDs recorded on this rank (empty if none).
[[nodiscard]] std::vector<std::uint64_t> retiredParticleIds(const core::SimulationState& state);

// Append retired IDs (duplicates of an already retired ID are refused: a
// particle is retired exactly once). The ledger stays sorted.
[[nodiscard]] core::ModuleSidecarBlock buildRetiredParticleIdBlock(const core::SimulationState& state,
                                                                   std::span<const std::uint64_t> added);
void appendRetiredParticleIds(core::SimulationState& state, std::span<const std::uint64_t> ids);

}  // namespace cosmosim::physics
