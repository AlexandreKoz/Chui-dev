#pragma once

// Campaign II WP06: the ONE descriptor of the batch-slot non-ideal workspace
// lanes, shared by the production level-stepper planner/allocator
// (MhdLevelStepper::planMemory / ensureAllocated) and the standalone patch
// estimator (estimatePatchMemory). Before this header the estimator kept a
// private copy of the pre-pass-05 lane model (coefficient lanes charged in
// addition to their donor signal lanes), so the two MP02 figures diverged.

#include <algorithm>
#include <array>
#include <cstddef>

#include "cosmosim/mhd/mhd_state.hpp"
#include "cosmosim/mhd/mhd_step_operator.hpp"

namespace cosmosim::mhd::internal {

// Lane descriptor of the batch-slot non-ideal workspace as MhdLevelStepper
// uses it (MhdNonIdealWorkspace::resize(geometry, false)):
//   [0, 3)  eta_ohmic, eta_hall, eta_ambipolar on cells -1..n: (n+2)^3
//           NOT owned by the non-ideal workspace: they live in three donor
//           face-signal lanes of the same slot (NonIdealCoefficientLease)
//   [3, 9)  boundary_energy [axis][side]: n_t1 n_t2
inline constexpr std::size_t k_nonideal_coefficient_lanes = 3U;
inline constexpr std::size_t k_nonideal_slot_lanes = k_nonideal_coefficient_lanes + 6U;
// Donor signal lanes (MhdStageWorkspaceLayout order): speed_plus[x],
// speed_minus[x], induction_correction[x][0].
inline constexpr std::array<std::size_t, k_nonideal_coefficient_lanes> k_coefficient_donor_lanes{
    MhdStageWorkspaceLayout::k_signal_begin + 0U, MhdStageWorkspaceLayout::k_signal_begin + 1U,
    MhdStageWorkspaceLayout::k_signal_begin + 2U};

[[nodiscard]] inline std::array<std::size_t, k_nonideal_slot_lanes> nonIdealSlotCounts(
    const MhdPatchGeometry& g) {
  std::array<std::size_t, k_nonideal_slot_lanes> counts{};
  const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
  const std::size_t padded = (n[0] + 2U) * (n[1] + 2U) * (n[2] + 2U);
  counts[0] = counts[1] = counts[2] = padded;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::size_t plane = n[(axis + 1U) % 3U] * n[(axis + 2U) % 3U];
    counts[3U + 2U * axis] = plane;
    counts[4U + 2U * axis] = plane;
  }
  return counts;
}

// Fold the coefficient lanes into their donor signal lanes (per-lane max) and
// clear them from the non-ideal count list: the retained slot model.
inline void foldCoefficientLanesIntoSignals(MhdStageWorkspaceLayout& layout,
                                            std::array<std::size_t, k_nonideal_slot_lanes>& counts) {
  for (std::size_t lane = 0; lane < k_nonideal_coefficient_lanes; ++lane) {
    const std::size_t donor = k_coefficient_donor_lanes[lane];
    layout.counts[donor] = std::max(layout.counts[donor], counts[lane]);
    counts[lane] = 0U;
  }
}

}  // namespace cosmosim::mhd::internal
