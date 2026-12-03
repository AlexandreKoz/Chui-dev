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
// Regrid policy (E06): instead of the pass-02 seven-point heuristic, the
// planner covers the support with a cubic lattice of spacing
//   s = max(required_width, coarsest_width / 2, (V_box / max_points)^(1/3))
// over the cube of half-width R + (sqrt(3)/2) w_coarse, keeping lattice
// points within that distance of the centre. Every leaf cell of width
// w >= 2 s whose centre lies in the support (the positive-weight recipient
// set) contains at least one kept lattice point, so all the coarsest
// recipients are forced at every regrid; repeated regrids refine the
// support progressively until no recipient is wider than required
// (termination: the coarsest width halves at least once per accepted
// regrid). The point budget per request is bounded (max_points); when the
// budget forces s above coarsest/2 the request is recorded as
// budget_limited (explicit admission, never silent).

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
inline constexpr std::size_t k_agn_refinement_max_points_per_request = 4096U;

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

struct AgnRefinementLattice {
  std::vector<std::array<double, 3>> points_stored;  // NOT wrapped (the caller applies its boundary policy)
  bool budget_limited = false;
};
// Lattice cover of one request (see the header comment). Throws
// std::invalid_argument on non-finite or non-positive geometry.
[[nodiscard]] AgnRefinementLattice agnRefinementLatticeCover(const AgnRefinementRequest& request,
                                                             std::size_t max_points);

}  // namespace cosmosim::physics
