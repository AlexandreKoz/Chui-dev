#pragma once

// Pass 03 (E06/E07): typed, persistent AGN injection-adequacy refinement
// requests.
//
// Authority: ONE live authority, the run-persistent (non-particle-indexed)
// module sidecar `chui_agn_refinement_queue_v1` in SimulationState. It is
//  * written only by AgnFeedbackInjector::apply, inside the AGN transaction
//    (prepared before the collective vote, published with the AGN postimage);
//  * read by the AMR regrid planner (hydro_amr_runtime) at the next regrid;
//  * restored by the whole-step rollback with SimulationState (E07: a
//    rejected trial cannot leave its requests behind, a retried step sees the
//    pre-step queue) and persisted by native restart through the existing
//    ModuleSidecarBlock machinery (E07: a restarted run regrids from the same
//    requests the uninterrupted run would use).
// Every AGN evaluation REPLACES the rank-local queue (requests of resolved
// supports disappear: completion), so the queue never grows without bound;
// its size is at most the number of local BHs.
//
// Regrid policy (RBA-F07): the planner intersects every leaf patch box with
// each request's support sphere (periodic minimum image). There is no sample
// lattice and no point budget, so no cell can be skipped. For a patch with
// cell width w and level l that intersects a support:
//   goal = min(l + 1, max_level)  if w > required      (too coarse)
//   goal = l                      else if 2 w > required (at target: keep)
// and, for the 2:1 face balance, a face neighbour of a patch with goal g gets
// goal >= g - 1, recursively. A refine pass selects patches with l < goal (so
// a patch at or below the target width is refined only if balance needs it);
// a derefine pass protects patches with l <= goal (merging them would exceed
// the target width or undo a balance buffer). At max_level a too-coarse patch
// is not selected for refinement and the AGN unresolved policy applies.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/physics/agn/agn_injection.hpp"

namespace cosmosim::core {
class SimulationState;
struct ModuleSidecarBlock;
}

namespace cosmosim::physics {

inline constexpr const char* k_agn_refinement_queue_module = "chui_agn_refinement_queue_v1";
inline constexpr std::uint32_t k_agn_refinement_queue_schema = 1U;

// Fixed-layout persistent row (bytes are the schema).
struct AgnRefinementQueueRecord {
  std::uint64_t bh_id = 0U;
  std::uint64_t interval_index = 0U;
  std::array<double, 3> position_stored{};
  double support_radius_stored = 0.0;
  double required_cell_width_stored = 0.0;
  double coarsest_cell_width_stored = 0.0;
  double required_cell_width_proper = 0.0;
  double coarsest_cell_width_proper = 0.0;
  double unresolved_mass_fraction = 0.0;
  std::uint64_t reserved = 0U;
};

[[nodiscard]] core::ModuleSidecarBlock buildAgnRefinementQueueBlock(std::span<const AgnRefinementRequest> requests);
[[nodiscard]] std::vector<AgnRefinementRequest> loadAgnRefinementQueue(const core::SimulationState& state);

// The queue's raw bytes (empty when absent), after the same schema and size
// checks as loadAgnRefinementQueue and without allocating. Borrowed from state.
[[nodiscard]] std::span<const std::byte> agnRefinementQueuePayload(const core::SimulationState& state);

// Decodes concatenated queue records (a sidecar payload, or the payloads of
// several ranks). Throws std::runtime_error on a partial record.
[[nodiscard]] std::vector<AgnRefinementRequest> decodeAgnRefinementQueue(std::span<const std::byte> payload);

// One leaf patch, in stored coordinates. Trivially copyable so ranks can
// exchange it.
struct AgnRefinementPatch {
  std::uint64_t patch_id = 0U;
  std::array<double, 3> origin_stored{};
  std::array<double, 3> extent_stored{};
  double cell_width_stored = 0.0;  // coarsest of the three axes
  std::int32_t level = 0;
  std::int32_t reserved = 0;
};

enum class AgnRefinementPass : std::uint8_t { kRefine = 0, kDerefine = 1 };

// Sorted patch IDs that a refine pass must refine, or a derefine pass must not
// merge (see the header comment). `patches` must hold every leaf patch of
// every rank, so the result does not depend on the decomposition.
// `periodic_extent_stored` is 0 on a non-periodic axis. Throws
// std::invalid_argument on non-finite or non-positive geometry.
[[nodiscard]] std::vector<std::uint64_t> selectAgnRefinementPatches(
    std::span<const AgnRefinementRequest> requests, std::span<const AgnRefinementPatch> patches,
    const std::array<double, 3>& periodic_extent_stored, AgnRefinementPass pass, int max_level);

}  // namespace cosmosim::physics
