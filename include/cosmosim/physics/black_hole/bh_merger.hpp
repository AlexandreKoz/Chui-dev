#pragma once

// CHUI-RT-BH-AGN-REF-v1, BH companion section 8 (BH07): bound-pair mergers.
//
// Criteria (all required; proximity alone is prohibited):
//  1. proximity  r_proper < f_merge * eps_proper (eps = larger pair softening),
//  2. bound in the softened two-body potential consistent with the gravity
//     softening scale: E = mu |dv|^2/2 - G M1 M2 / sqrt(r^2 + eps^2) < 0
//     (Plummer-equivalent; the repository's spline softening differs inside
//     eps by an O(1) factor, documented as an approximation of the criterion),
//  3. converging (dr . dv < 0) or unresolved (r < eps).
// Local tidal context is NOT evaluated in pass 01 (recorded gap). Pairs are
// selected deterministically and disjointly: most-bound first, ties by
// (min id, max id). The survivor is the more massive member (tie: lower id);
// it receives mass, momentum (centre of mass), disk, pending budgets and
// lineage. The Newtonian merger conserves the tracked mass and momentum; it
// does not claim a gravitational-wave remnant. See mergeBlackHoleBinary for the
// remnant and loss budget. Recoil is not applied.

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/rt_bh_agn_frame.hpp"

namespace cosmosim::physics {

struct BhMergerCandidate {
  std::uint64_t particle_id = 0U;
  std::uint32_t local_bh_row = 0U;
  std::uint32_t owner_rank = 0U;
  std::array<double, 3> position_stored{};
  std::array<double, 3> velocity_peculiar{};
  double dynamical_mass_code = 0.0;
  double softening_proper = 0.0;
};

struct BhMergerPair {
  std::uint64_t survivor_id = 0U;
  std::uint64_t absorbed_id = 0U;
  std::uint32_t survivor_index = 0U;  // indices into the candidate span
  std::uint32_t absorbed_index = 0U;
  double binding_energy_code = 0.0;
  double separation_proper = 0.0;
};

struct BhMergerCriteria {
  double radius_softening_factor = 2.0;
  double newton_g_code = 0.0;
};

[[nodiscard]] bool bhPairMergeEligible(const BhMergerCandidate& a, const BhMergerCandidate& b,
                                       const BhMergerCriteria& criteria, const ProperFrameContext& frame,
                                       const PeriodicBox& box, double* binding_energy_out = nullptr,
                                       double* separation_out = nullptr) noexcept;

// O(n^2) over the local candidate set (BH counts are sparse; candidates are
// pre-filtered by the caller's proximity buckets). Deterministic, disjoint.
[[nodiscard]] std::vector<BhMergerPair> selectDisjointMergerPairs(std::span<const BhMergerCandidate> candidates,
                                                                  const BhMergerCriteria& criteria,
                                                                  const ProperFrameContext& frame,
                                                                  const PeriodicBox& box);

// Order C6: the same selection when the candidates are spread over ranks.
// Each rank passes the BHs it owns; candidates go only to ranks whose BH box
// lies within the merge radius. A pair is accepted when each is the other's
// best remaining partner, which repeated to exhaustion yields the set that
// selectDisjointMergerPairs gives on the whole population. Collective; the
// result holds one entry per LOCAL BH that merges.
struct BhDistributedMergerMatch {
  std::uint64_t local_id = 0U;
  std::uint64_t partner_id = 0U;
  std::uint32_t local_index = 0U;  // into the local candidate span
  std::uint32_t partner_rank = 0U;
  bool local_survives = false;
};
class BhSupportExchange;
[[nodiscard]] std::vector<BhDistributedMergerMatch> selectDistributedMergerPairs(
    std::span<const BhMergerCandidate> local, const BhMergerCriteria& criteria, const ProperFrameContext& frame,
    const PeriodicBox& box, BhSupportExchange& exchange);

// Combine engine records (survivor receives everything; extensive sums).
[[nodiscard]] BlackHoleEngineRecord mergeBlackHoleEngineRecords(const BlackHoleEngineRecord& survivor,
                                                                const BlackHoleEngineRecord& absorbed,
                                                                std::uint64_t absorbed_id);

// Order C2: one binary merger with its full budget. The remnant keeps the
// centre-of-mass velocity; GW energy E and momentum (E/c^2) v_cm are booked;
// orbital plus spin angular momentum not kept by the remnant is booked as
// unresolved inspiral plus GW loss (0.998 cap excess as radiated). Zero
// orbital angular momentum: spins summed, labelled head-on. No recoil (C8).
// Invalid input throws; it never falls back to the simple merger.
struct BhBinaryMergerInputs {
  BlackHoleEngineRecord survivor{};
  BlackHoleEngineRecord absorbed{};
  std::uint64_t absorbed_id = 0U;
  double survivor_mass_code = 0.0;  // particle (dynamical) masses
  double absorbed_mass_code = 0.0;
  std::array<double, 3> relative_position_proper{};  // absorbed - survivor
  std::array<double, 3> relative_velocity{};         // absorbed - survivor
  std::array<double, 3> centre_of_mass_velocity{};
  double newton_g_code = 0.0;
  double speed_of_light_code = 0.0;
  bool apply_remnant_fit = false;  // BR2009/BMR2012 (spin model active)
};
struct BhBinaryMergerResult {
  BlackHoleEngineRecord record{};
  double radiated_energy_code = 0.0;
  bool nr_remnant = false;
  bool head_on = false;
};
[[nodiscard]] BhBinaryMergerResult mergeBlackHoleBinary(const BhBinaryMergerInputs& inputs);

// P1-BH03 (binary delay building block): Peters (1964) circular-orbit GW
// inspiral time t = (5/256) c^5 a^4 / (G^3 m1 m2 (m1 + m2)). Eccentric
// enhancement, stellar/gas hardening and NR remnant/recoil fits are NOT
// implemented (no pinned fits; FAIL_CLOSED for binary-delay admission).
[[nodiscard]] double petersCircularInspiralTime(double separation, double m1, double m2, double newton_g,
                                                double speed_of_light) noexcept;

}  // namespace cosmosim::physics
