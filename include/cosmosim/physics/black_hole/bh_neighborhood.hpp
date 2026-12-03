#pragma once

// CHUI-RT-BH-AGN-REF-v1, BH03/AGN02 support infrastructure: owned-leaf
// geometry, a bounded proximity filter and the owner-target support exchange
// shared by the BH supply, withdrawal and AGN injection rounds.
//
// Protocol (memory/performance companion section 5; AGN companion section 3):
// the BH owner issues a compact POD query per BH and round; the exchange
// delivers it ONLY to ranks whose owned-leaf bounding box intersects the
// query sphere (the local rank included); each participant evaluates the
// query over its OWNED LEAF cells (never ghosts or covered parents) and
// returns a fixed-size sufficient-statistic reply to the origin rank. No
// global recipient list, no root-global BH or cell catalog, no all-rank gas
// copy. Rounds are collective: every rank calls every round (empty ranks
// participate with empty sets). The serial implementation is the identity.
//
// Cost: one O(N_owned_leaf) pass per round with O(1) bucket lookups; work and
// scratch scale with the number of (cell, query) matches, not N_BH x N_cell.

#include <array>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cosmosim/physics/black_hole/bh_supply.hpp"
#include "cosmosim/physics/rt_bh_agn_frame.hpp"
#include "cosmosim/physics/source_transaction.hpp"

namespace cosmosim::core {
class SimulationState;
}

namespace cosmosim::physics {

// Half widths (stored coordinates) of a gas row from its patch geometry;
// falls back to a cube of volume m/rho for non-AMR descriptors. Returns
// false when neither is available.
[[nodiscard]] bool bhCellHalfWidthStored(const core::SimulationState& state, std::uint32_t row,
                                         std::array<double, 3>& half_width_stored) noexcept;

enum class BhSupportRound : std::uint32_t {
  kRadiusBins = 0,
  kKernelStatistics = 1,
  kCounterRotation = 2,
  kWithdrawal = 3,
  kAgnStatistics = 4,
  kAgnCommit = 5,
  // Pass 02 (D01/D03): distributed radiation-source routing rounds.
  kRtAgnStatistics = 6,
  kRtAgnDeposit = 7,
  kRtStellarLocate = 8,
  kRtStellarDeposit = 9,
};

inline constexpr std::size_t k_bh_query_parameter_count = 32U;  // pass 02: +8 AGN slots (A05/A11/A14)
inline constexpr std::size_t k_bh_reply_accumulator_count = 48U;

// Trivially copyable wire record (serialized with memcpy by the MPI exchange).
struct BhSupportQuery {
  std::uint64_t bh_id = 0U;
  std::uint64_t query_index = 0U;   // owner-local slot
  std::uint32_t origin_rank = 0U;
  BhSupportRound round = BhSupportRound::kRadiusBins;
  std::array<double, 3> position_stored{};
  std::array<double, 3> velocity_peculiar{};
  double support_radius_stored = 0.0;   // query sphere (stored coordinates)
  double kernel_radius_proper = 0.0;    // kernel h (proper)
  std::array<double, k_bh_kernel_radius_bins> radius_bins_proper{};
  std::array<double, 3> axis{};
  std::array<double, 3> bulk_velocity{};
  double bh_mass_code = 0.0;
  std::array<double, k_bh_query_parameter_count> parameters{};  // round-specific (documented per round)
};

struct BhSupportReply {
  std::uint64_t bh_id = 0U;
  std::uint64_t query_index = 0U;
  BhSupportRound round = BhSupportRound::kRadiusBins;
  std::uint32_t responder_rank = 0U;
  BhRadiusBinSums bins{};
  BhKernelStatistics stats{};
  ConservedIncrement transferred{};  // actual committed gas increment (withdrawal: gas -> BH sign convention below)
  std::array<double, k_bh_reply_accumulator_count> accumulators{};  // round-specific sums
  std::uint64_t rows = 0U;
};

// Collective owner-target exchange. Pass 03 (E02): routeQueries and
// returnReplies are COLLECTIVE and internally guarded (pack -> agree ->
// all-to-all -> decode -> agree); they either return on every rank or throw
// BhCollectiveFailure on every rank.
class BhSupportExchange {
 public:
  virtual ~BhSupportExchange() = default;
  // Deliver every query to each rank whose owned domain intersects its
  // sphere; returns the queries this rank must evaluate (deterministic order:
  // origin rank, then query_index).
  [[nodiscard]] virtual std::vector<BhSupportQuery> routeQueries(std::span<const BhSupportQuery> local_queries) = 0;
  // Return replies to their origin ranks; returns the replies addressed to
  // this rank (deterministic order: query_index, then responder rank).
  [[nodiscard]] virtual std::vector<BhSupportReply> returnReplies(std::span<const BhSupportReply> replies) = 0;
  // Unanimous vote (logical AND over all ranks).
  [[nodiscard]] virtual bool allAgree(bool local_ok) = 0;
  [[nodiscard]] virtual std::uint32_t worldRank() const noexcept = 0;
};

// ---------------------------------------------------------------------------
// Pass 03 (E02): collective failure protocol of the support rounds.
//
// Contract. Every function that enters a collective is COLLECTIVE: all ranks
// call it in the same order with the same phase sequence, including ranks
// with zero queries. Rank-local work between two collectives (allocation,
// packing, decoding, bounds/identity checks, provider evaluation) runs inside
// collectiveStage(): its exception is caught locally, the verdict is agreed
// (unanimous AND) BEFORE the next collective, and on any failure EVERY rank
// throws BhCollectiveFailure at the same protocol point. No rank therefore
// ever enters a collective that a peer has abandoned, and no caller may enter
// a further collective after a local early return. MPI communicator errors
// themselves follow the existing unrecoverable-failure policy (no rank-loss
// recovery is promised). A stage failure before publication leaves every
// live state untouched because stages only read canonical state.
class BhCollectiveFailure : public std::runtime_error {
 public:
  BhCollectiveFailure(std::string phase, bool local, const std::string& detail)
      : std::runtime_error("collective stage '" + phase + "' failed " +
                           (local ? "on this rank: " + detail : std::string("on a peer rank")) +
                           " (agreed by all ranks; no state was published)"),
        m_phase(std::move(phase)),
        m_local(local) {}
  [[nodiscard]] const std::string& phase() const noexcept { return m_phase; }
  [[nodiscard]] bool local() const noexcept { return m_local; }

 private:
  std::string m_phase;
  bool m_local = false;
};

// Test-only rank-local fault injection: when armed, the stage whose phase
// name equals `phase` throws on `rank` (or on every rank when rank < 0)
// inside its guarded region. `remaining` limits the number of injections.
struct BhCollectiveFaultInjection {
  std::string phase;
  std::int64_t rank = -1;
  std::uint64_t remaining = 1U;
};
void setBhCollectiveFaultInjectionForTesting(std::optional<BhCollectiveFaultInjection> injection);
// Throws std::runtime_error("injected ...") when the armed injection matches.
void bhMaybeInjectCollectiveFault(std::string_view phase, std::uint32_t rank);
// Number of collective stages executed by this process since the last reset
// (tests compare it across ranks to prove identical round schedules).
[[nodiscard]] std::uint64_t bhCollectiveStageCounter() noexcept;
void resetBhCollectiveStageCounterForTesting() noexcept;
void bhCountCollectiveStage() noexcept;

class BhSupportExchange;

// Run rank-local `fn` under the protocol above; returns its result on all
// ranks when every rank succeeded, otherwise throws on all ranks.
template <typename Fn>
auto collectiveStage(BhSupportExchange& exchange, std::string_view phase, Fn&& fn);

// Serial identity exchange (single rank).
class LocalBhSupportExchange final : public BhSupportExchange {
 public:
  [[nodiscard]] std::vector<BhSupportQuery> routeQueries(std::span<const BhSupportQuery> local_queries) override;
  [[nodiscard]] std::vector<BhSupportReply> returnReplies(std::span<const BhSupportReply> replies) override;
  [[nodiscard]] bool allAgree(bool local_ok) override { return local_ok; }
  [[nodiscard]] std::uint32_t worldRank() const noexcept override { return 0U; }
};

template <typename Fn>
auto collectiveStage(BhSupportExchange& exchange, std::string_view phase, Fn&& fn) {
  using Result = std::invoke_result_t<Fn&>;
  bhCountCollectiveStage();
  std::string local_error;
  if constexpr (std::is_void_v<Result>) {
    try {
      bhMaybeInjectCollectiveFault(phase, exchange.worldRank());
      fn();
    } catch (const std::exception& e) {
      local_error = e.what();
      if (local_error.empty()) local_error = "unspecified exception";
    } catch (...) {
      local_error = "non-standard exception";
    }
    if (!exchange.allAgree(local_error.empty())) {
      throw BhCollectiveFailure(std::string(phase), !local_error.empty(), local_error);
    }
  } else {
    std::optional<Result> result;
    try {
      bhMaybeInjectCollectiveFault(phase, exchange.worldRank());
      result.emplace(fn());
    } catch (const std::exception& e) {
      local_error = e.what();
      if (local_error.empty()) local_error = "unspecified exception";
      result.reset();
    } catch (...) {
      local_error = "non-standard exception";
      result.reset();
    }
    if (!exchange.allAgree(local_error.empty())) {
      throw BhCollectiveFailure(std::string(phase), !local_error.empty(), local_error);
    }
    return std::move(*result);
  }
}

// Bounded spatial bucket lookup of query spheres (stored coordinates).
class BhProximityFilter {
 public:
  BhProximityFilter(std::span<const BhSupportQuery> queries, const PeriodicBox& box);
  // Indices of queries whose sphere contains `position`; `out` is cleared.
  void matches(const std::array<double, 3>& position, std::vector<std::uint32_t>& out) const;
  [[nodiscard]] bool empty() const noexcept { return m_queries.empty(); }

 private:
  [[nodiscard]] std::int64_t bucketKey(std::int64_t ix, std::int64_t iy, std::int64_t iz) const noexcept;
  [[nodiscard]] std::array<std::int64_t, 3> bucketOf(const std::array<double, 3>& p) const noexcept;

  std::span<const BhSupportQuery> m_queries;
  PeriodicBox m_box;
  double m_bucket = 1.0;
  std::array<std::int64_t, 3> m_bucket_count{1, 1, 1};
  std::unordered_map<std::int64_t, std::vector<std::uint32_t>> m_buckets;
};

// Owned-leaf row predicate: empty mask means every row is an owned leaf.
struct BhOwnedLeafView {
  std::span<const std::uint8_t> owned_leaf_mask;
  [[nodiscard]] bool owned(std::size_t row) const noexcept {
    return owned_leaf_mask.empty() || (row < owned_leaf_mask.size() && owned_leaf_mask[row] != 0U);
  }
};

}  // namespace cosmosim::physics
