#include "cosmosim/parallel/distributed_memory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <streambuf>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "parallel/internal/distributed_memory_support.hpp"

#if defined(COSMOSIM_ENABLE_MPI) && COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace cosmosim::parallel {
namespace {

using internal::injectMpiTestFault;

void validateTransferDescriptor(
    const GhostTransferDescriptor& descriptor,
    GhostTransferRole expected_role,
    int expected_peer_rank,
    std::size_t expected_neighbor_slot,
    std::span<const std::uint32_t> expected_indices) {
  if (descriptor.role != expected_role) {
    throw std::invalid_argument("ghost transfer descriptor role does not match container");
  }
  if (descriptor.peer_rank != expected_peer_rank) {
    throw std::invalid_argument("ghost transfer descriptor peer_rank does not match neighbor slot");
  }
  if (descriptor.neighbor_slot != expected_neighbor_slot) {
    throw std::invalid_argument("ghost transfer descriptor neighbor_slot mismatch");
  }
  if (descriptor.local_indices.size() != expected_indices.size() ||
      !std::equal(descriptor.local_indices.begin(), descriptor.local_indices.end(), expected_indices.begin())) {
    throw std::invalid_argument("ghost transfer descriptor indices drift from canonical plan indices");
  }
  if (expected_role == GhostTransferRole::kOutboundSend &&
      descriptor.intent != GhostTransferIntent::kGhostRefreshRequest &&
      descriptor.intent != GhostTransferIntent::kOwnershipMigrationSend) {
    throw std::invalid_argument("outbound transfer intent must be ghost refresh request or migration send");
  }
  if (expected_role == GhostTransferRole::kInboundReceive &&
      descriptor.intent != GhostTransferIntent::kGhostRefreshReceiveStaging &&
      descriptor.intent != GhostTransferIntent::kOwnershipMigrationReceiveStaging) {
    throw std::invalid_argument("inbound transfer intent must be receive-staging intent");
  }
  if (descriptor.local_indices.empty() &&
      !(expected_role == GhostTransferRole::kOutboundSend &&
        descriptor.intent == GhostTransferIntent::kGhostRefreshRequest)) {
    throw std::invalid_argument("ghost transfer descriptor local_indices must be non-empty");
  }
  if (descriptor.intent == GhostTransferIntent::kGhostRefreshRequest ||
      descriptor.intent == GhostTransferIntent::kGhostRefreshReceiveStaging) {
    if (descriptor.expected_post_transfer_residency != LocalIndexResidency::kGhost) {
      throw std::invalid_argument("ghost refresh transfers must keep ghost post-transfer residency");
    }
  }
}

}  // namespace
namespace {

// Validates the bounded-transfer limits and returns L = min(mpi_count_limit,
// floor(round_count_limit / W)). Shared by the cursor and the shape probe so
// the legacy planner, the cursor and the admission arithmetic agree exactly.
std::size_t boundedPerPeerLimit(std::size_t peers, std::size_t mpi_count_limit,
                                std::size_t round_count_limit) {
  if (mpi_count_limit == 0U ||
      mpi_count_limit > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "bounded MPI planner count limit must be within classic MPI int range");
  }
  if (round_count_limit == 0U || round_count_limit > mpi_count_limit) {
    throw std::invalid_argument(
        "bounded MPI planner round limit must be positive and no larger than the MPI count limit");
  }
  if (peers == 0U) return 0U;
  if (peers > round_count_limit) {
    throw std::invalid_argument(
        "bounded MPI planner round limit is too small to address every participant safely");
  }
  const std::size_t limit = std::min(mpi_count_limit, round_count_limit / peers);
  if (limit == 0U) {
    throw std::invalid_argument("bounded MPI planner computed a zero per-peer round limit");
  }
  return limit;
}

// Allocation-free shape of a bounded transfer: round count R, round-0
// aggregate (the maximum round), logical total. Used for admission BEFORE any
// cursor/buffer allocation.
struct BoundedRoundShape {
  std::size_t per_peer_limit = 0U;
  std::size_t round_count = 0U;
  std::size_t max_round_count = 0U;
  std::size_t logical_total = 0U;
};

BoundedRoundShape boundedRoundShape(std::span<const std::size_t> counts,
                                    std::size_t mpi_count_limit,
                                    std::size_t round_count_limit) {
  BoundedRoundShape shape;
  shape.per_peer_limit = boundedPerPeerLimit(counts.size(), mpi_count_limit, round_count_limit);
  for (const std::size_t count : counts) {
    shape.logical_total =
        core::checkedSizeAdd(shape.logical_total, count, "bounded MPI logical prefix");
    const std::size_t peer_rounds =
        count / shape.per_peer_limit + (count % shape.per_peer_limit == 0U ? 0U : 1U);
    shape.round_count = std::max(shape.round_count, peer_rounds);
    shape.max_round_count = core::checkedSizeAdd(
        shape.max_round_count, std::min(shape.per_peer_limit, count), "bounded MPI round aggregate");
  }
  if (shape.max_round_count > round_count_limit || shape.max_round_count > mpi_count_limit) {
    throw std::overflow_error("bounded MPI round aggregate exceeds representability limit");
  }
  return shape;
}

}  // namespace

void BoundedMpiRoundCursor::reset(std::span<const std::size_t> logical_counts,
                                  std::size_t mpi_count_limit,
                                  std::size_t round_count_limit) {
  const BoundedRoundShape shape =
      boundedRoundShape(logical_counts, mpi_count_limit, round_count_limit);
  // Resize only (no shrink): repeated resets with the same world size reuse
  // the same O(W) storage.
  m_layout.counts.resize(logical_counts.size(), 0);
  m_layout.displacements.resize(logical_counts.size(), 0);
  m_layout.logical_offsets.resize(logical_counts.size(), 0U);
  m_layout.round_count = 0U;
  m_counts = logical_counts;
  m_per_peer_limit = shape.per_peer_limit;
  m_round_count = shape.round_count;
  m_max_round_count = shape.max_round_count;
  m_logical_total = shape.logical_total;
}

const BoundedMpiRoundLayout& BoundedMpiRoundCursor::layout(std::size_t round) {
  std::size_t total = 0U;
  for (std::size_t peer = 0; peer < m_counts.size(); ++peer) {
    const std::size_t count_p = m_counts[peer];
    // r L may overflow only for absurd r; saturate (offset is clamped to c_p).
    const std::size_t start =
        (m_per_peer_limit != 0U && round > count_p / m_per_peer_limit) ? count_p
                                                                        : std::min(count_p, round * m_per_peer_limit);
    const std::size_t count = std::min(m_per_peer_limit, count_p - start);
    // total <= max_round_count <= INT_MAX (validated in reset): no narrowing loss.
    m_layout.logical_offsets[peer] = start;
    m_layout.displacements[peer] = static_cast<int>(total);
    m_layout.counts[peer] = static_cast<int>(count);
    total += count;
  }
  m_layout.round_count = total;
  return m_layout;
}

std::uint64_t BoundedMpiRoundCursor::storageBytes(std::size_t peers) {
  return core::checkedMemoryBytesMultiply(static_cast<std::uint64_t>(peers),
                                          2U * sizeof(int) + sizeof(std::size_t),
                                          "bounded MPI round cursor storage");
}

BoundedMpiTransferPlan planBoundedMpiTransferRounds(
    std::span<const std::size_t> logical_counts,
    std::size_t mpi_count_limit,
    std::size_t round_count_limit) {
  // LEGACY materialisation over the on-demand cursor (identical layouts).
  BoundedMpiTransferPlan plan;
  plan.logical_counts.assign(logical_counts.begin(), logical_counts.end());
  plan.logical_displacements.resize(logical_counts.size(), 0U);
  BoundedMpiRoundCursor cursor;
  cursor.reset(plan.logical_counts, mpi_count_limit, round_count_limit);
  if (logical_counts.empty()) return plan;
  std::size_t prefix = 0U;
  for (std::size_t peer = 0; peer < logical_counts.size(); ++peer) {
    plan.logical_displacements[peer] = prefix;
    prefix += logical_counts[peer];  // checked by reset()
  }
  plan.logical_total_count = cursor.logicalTotalCount();
  plan.per_peer_count_limit = cursor.perPeerCountLimit();
  plan.rounds.reserve(cursor.roundCount());
  for (std::size_t round = 0; round < cursor.roundCount(); ++round) {
    plan.rounds.push_back(cursor.layout(round));
  }
  return plan;
}

std::size_t mpiTransportRoundLimitBytes() {
#if COSMOSIM_ENABLE_TESTS
  const char* raw = std::getenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES");
  if (raw != nullptr && *raw != '\0') {
    try {
      const unsigned long long parsed = std::stoull(raw);
      if (parsed > 0ULL && parsed <= static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
        return static_cast<std::size_t>(parsed);
      }
    } catch (...) {
      // Invalid test-only overrides fall back to the production-safe default.
    }
  }
#endif
  return k_default_mpi_transport_round_bytes;
}

namespace {

// Pass 11 (M10-01/M10-05), reworked in Pass 13 (M12-01/M10-05/M12-03): one
// collective implementation behind the legacy, governed and streaming bounded
// all-to-all entry points. Every rank executes the identical sequence:
//   [agree: pre-count admission + count arrays]
//   -> MPI_Alltoall(counts)
//   -> [agree: allocation-free round shape + complete live-set cap +
//       governor admission, THEN cursor/round-buffer/receive allocation]
//   -> allreduce(round count) -> R rounds of MPI_Alltoallv
//   -> [streaming: agree deferred consumer failure].
// Round layouts are regenerated on demand by two O(W) cursors; no structure
// proportional to the number of rounds is ever built. The send side is a
// caller-owned span view: the transport never copies whole payloads.
enum class AlltoallSinkMode : std::uint8_t { kFull = 0, kStreaming = 1 };

using SendView = std::span<const std::span<const std::uint8_t>>;

std::uint64_t countArrayBytes(std::size_t world) {
  return core::checkedMemoryBytesMultiply(static_cast<std::uint64_t>(world),
                                          2U * sizeof(std::size_t),
                                          "bounded all-to-all count arrays");
}

void throwOverCap(const GovernedAlltoallOptions& options, std::uint64_t live, const char* phase) {
  throw core::MemoryAdmissionError(
      std::string("bounded all-to-all communication live set (") + phase + ") " +
      std::to_string(live) + " bytes exceeds the communication cap " +
      std::to_string(options.communication_cap_bytes) + " bytes (" + std::string(options.owner) +
      ")");
}

std::uint64_t boundedAlltoallImpl(
    const MpiContext& mpi_context,
    SendView send_view,
    const GovernedAlltoallOptions* options,
    AlltoallSinkMode mode,
    std::vector<std::vector<std::uint8_t>>* full_payloads,
    core::MemoryReservation* lease,
    const AlltoallFragmentConsumer* consumer) {
  static_assert(sizeof(std::size_t) == sizeof(std::uint64_t),
                "bounded all-to-all exchanges size_t counts as MPI_UINT64_T");
  const int world_size = mpi_context.worldSize();
  if (world_size <= 0) {
    throw std::invalid_argument("bounded byte all-to-all requires positive world size");
  }
  const std::size_t world = static_cast<std::size_t>(world_size);
  const std::uint64_t extra_live =
      options == nullptr
          ? 0U
          : core::checkedMemoryBytesAdd(options->coexisting_bytes, options->consumer_staging_bytes,
                                        "bounded all-to-all caller live set");
  const auto reserve = [&](core::MemoryReservation& target, std::uint64_t bytes) {
    if (options == nullptr || options->governor == nullptr || bytes == 0U) return;
    target = options->governor->reserve(core::MemoryClass::kCommunication, bytes, options->owner);
    target.commit();
  };
  if (!mpi_context.isEnabled()) {
    if (world_size != 1 || send_view.size() != 1U) {
      throw std::runtime_error(
          "bounded byte all-to-all requires MPI when world size exceeds one");
    }
    const std::uint64_t self = send_view.front().size();
    const std::uint64_t resident = mode == AlltoallSinkMode::kFull ? self : 0U;
    std::uint64_t live = core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesAdd(self, resident, "bounded all-to-all live set"), extra_live,
        "bounded all-to-all live set");
    if (options != nullptr && options->communication_cap_bytes != 0U &&
        live > options->communication_cap_bytes) {
      throwOverCap(*options, live, "serial");
    }
    if (lease != nullptr) reserve(*lease, resident);
    if (mode == AlltoallSinkMode::kFull) {
      full_payloads->assign(1U, std::vector<std::uint8_t>(send_view.front().begin(),
                                                          send_view.front().end()));
    } else if (consumer != nullptr && *consumer && self != 0U) {
      (*consumer)(0U, 0U, send_view.front());
    }
    return live;
  }
#if defined(COSMOSIM_ENABLE_MPI) && COSMOSIM_ENABLE_MPI
  // ---- Phase A: pre-count admission, then count arrays (agreed). ----------
  core::MemoryReservation metadata_lease;  // counts; whole exchange lifetime
  std::vector<std::size_t> send_counts;
  std::vector<std::size_t> recv_counts;
  std::uint64_t send_total = 0U;
  std::exception_ptr local_failure;
  try {
    if (send_view.size() != world) {
      throw std::invalid_argument(
          "bounded byte all-to-all payload rank extent must match MPI world size");
    }
    for (const auto& payload : send_view) {
      send_total = core::checkedMemoryBytesAdd(send_total, payload.size(),
                                               "bounded all-to-all send total");
    }
    const std::uint64_t pre_live = core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesAdd(send_total, extra_live, "bounded all-to-all live set"),
        countArrayBytes(world), "bounded all-to-all live set");
    if (options != nullptr && options->communication_cap_bytes != 0U &&
        pre_live > options->communication_cap_bytes) {
      throwOverCap(*options, pre_live, "pre-count");
    }
    reserve(metadata_lease, countArrayBytes(world));
    send_counts.resize(world, 0U);
    recv_counts.resize(world, 0U);
    for (std::size_t rank = 0; rank < world; ++rank) send_counts[rank] = send_view[rank].size();
    injectMpiTestFault(mpi_context, "alltoall_pre_count");
  } catch (...) {
    local_failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(
      local_failure, "bounded byte all-to-all pre-count preparation");

  if (MPI_Alltoall(send_counts.data(), 1, MPI_UINT64_T, recv_counts.data(), 1, MPI_UINT64_T,
                   MPI_COMM_WORLD) != MPI_SUCCESS) {
    throw std::runtime_error("bounded byte all-to-all count exchange failed");
  }

  // ---- Phase B: allocation-free shape, full live set, admission, THEN
  //      cursor / round-buffer / receive allocation (agreed). --------------
  core::MemoryReservation round_lease;  // round buffers + cursors
  BoundedMpiRoundCursor send_cursor;
  BoundedMpiRoundCursor recv_cursor;
  std::vector<std::uint8_t> send_round_buffer;
  std::vector<std::uint8_t> recv_round_buffer;
  std::uint64_t live_set = 0U;
  std::size_t local_rounds = 0U;
  local_failure = nullptr;
  try {
    const std::size_t round_limit = mpiTransportRoundLimitBytes();
    const std::size_t int_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const BoundedRoundShape send_shape = boundedRoundShape(send_counts, int_limit, round_limit);
    const BoundedRoundShape recv_shape = boundedRoundShape(recv_counts, int_limit, round_limit);
    const std::uint64_t recv_total = recv_shape.logical_total;
    const std::uint64_t transport_bytes =
        streamingAlltoallTransportBytes(world, send_shape.max_round_count, recv_shape.max_round_count);
    const std::uint64_t resident = mode == AlltoallSinkMode::kFull ? recv_total : 0U;
    live_set = core::checkedMemoryBytesAdd(send_total, extra_live, "bounded all-to-all live set");
    live_set = core::checkedMemoryBytesAdd(live_set, resident, "bounded all-to-all live set");
    live_set = core::checkedMemoryBytesAdd(live_set, transport_bytes, "bounded all-to-all live set");
    if (options != nullptr && options->communication_cap_bytes != 0U &&
        live_set > options->communication_cap_bytes) {
      throwOverCap(*options, live_set, "post-count");
    }
    // The count arrays are already held by metadata_lease.
    const std::uint64_t round_bytes = transport_bytes - countArrayBytes(world);
    reserve(round_lease, round_bytes);
    if (lease != nullptr) reserve(*lease, resident);
    // Allocation strictly after admission.
    send_cursor.reset(send_counts, int_limit, round_limit);
    recv_cursor.reset(recv_counts, int_limit, round_limit);
    if (mode == AlltoallSinkMode::kFull) {
      full_payloads->assign(world, {});
      for (std::size_t rank = 0; rank < world; ++rank) (*full_payloads)[rank].resize(recv_counts[rank]);
    }
    send_round_buffer.resize(send_cursor.maxRoundCount());
    recv_round_buffer.resize(recv_cursor.maxRoundCount());
    local_rounds = std::max(send_cursor.roundCount(), recv_cursor.roundCount());
    injectMpiTestFault(mpi_context, "alltoall_post_count");
  } catch (...) {
    local_failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(
      local_failure, "bounded byte all-to-all payload preparation");

  const std::uint64_t global_round_count =
      mpi_context.allreduceMaxUint64(static_cast<std::uint64_t>(local_rounds));
  std::exception_ptr consumer_failure;
  for (std::uint64_t round_index = 0U; round_index < global_round_count; ++round_index) {
    const std::size_t round = static_cast<std::size_t>(round_index);
    const BoundedMpiRoundLayout& send_round = send_cursor.layout(round);
    const BoundedMpiRoundLayout& recv_round = recv_cursor.layout(round);
    for (std::size_t peer = 0; peer < world; ++peer) {
      const std::size_t count = static_cast<std::size_t>(send_round.counts[peer]);
      if (count == 0U) continue;
      std::memcpy(send_round_buffer.data() + static_cast<std::size_t>(send_round.displacements[peer]),
                  send_view[peer].data() + send_round.logical_offsets[peer], count);
    }
    if (MPI_Alltoallv(
            send_round_buffer.empty() ? nullptr : send_round_buffer.data(),
            send_round.counts.data(), send_round.displacements.data(), MPI_BYTE,
            recv_round_buffer.empty() ? nullptr : recv_round_buffer.data(),
            recv_round.counts.data(), recv_round.displacements.data(), MPI_BYTE,
            MPI_COMM_WORLD) != MPI_SUCCESS) {
      throw std::runtime_error("bounded byte all-to-all payload exchange failed");
    }
    for (std::size_t peer = 0; peer < world; ++peer) {
      const std::size_t count = static_cast<std::size_t>(recv_round.counts[peer]);
      if (count == 0U) continue;
      const std::uint8_t* fragment =
          recv_round_buffer.data() + static_cast<std::size_t>(recv_round.displacements[peer]);
      if (mode == AlltoallSinkMode::kFull) {
        std::memcpy((*full_payloads)[peer].data() + recv_round.logical_offsets[peer], fragment, count);
      } else if (consumer_failure == nullptr && consumer != nullptr && *consumer) {
        try {
          (*consumer)(peer, recv_round.logical_offsets[peer],
                      std::span<const std::uint8_t>(fragment, count));
        } catch (...) {
          consumer_failure = std::current_exception();  // keep the collective sequence
        }
      }
    }
  }
  if (mode == AlltoallSinkMode::kStreaming) {
    mpi_context.rethrowCollectivePreparationFailure(
        consumer_failure, "bounded byte all-to-all streaming consumption");
  }
  return live_set;
#else
  (void)options;
  (void)mode;
  (void)full_payloads;
  (void)lease;
  (void)consumer;
  (void)reserve;
  throw std::runtime_error(
      "bounded byte all-to-all requires an MPI-enabled build");
#endif
}

// Span view over a legacy vector-of-vectors (O(W) spans; no payload copies).
std::vector<std::span<const std::uint8_t>> viewOf(
    const std::vector<std::vector<std::uint8_t>>& payloads) {
  std::vector<std::span<const std::uint8_t>> view;
  view.reserve(payloads.size());
  for (const auto& payload : payloads) view.emplace_back(payload);
  return view;
}

}  // namespace

std::uint64_t streamingAlltoallTransportBytes(
    std::size_t world, std::uint64_t max_send_round, std::uint64_t max_recv_round) {
  std::uint64_t bytes = core::checkedMemoryBytesAdd(max_send_round, max_recv_round,
                                                    "bounded all-to-all round buffers");
  bytes = core::checkedMemoryBytesAdd(bytes, countArrayBytes(world), "bounded all-to-all transport");
  const std::uint64_t cursors = core::checkedMemoryBytesMultiply(
      BoundedMpiRoundCursor::storageBytes(world), 2U, "bounded all-to-all cursors");
  return core::checkedMemoryBytesAdd(bytes, cursors, "bounded all-to-all transport");
}

std::vector<std::vector<std::uint8_t>> exchangeBoundedAlltoallBytes(
    const MpiContext& mpi_context,
    const std::vector<std::vector<std::uint8_t>>& send_payloads) {
  std::vector<std::vector<std::uint8_t>> payloads;
  const auto view = viewOf(send_payloads);
  (void)boundedAlltoallImpl(mpi_context, view, nullptr, AlltoallSinkMode::kFull, &payloads,
                            nullptr, nullptr);
  return payloads;
}

GovernedAlltoallResult exchangeGovernedAlltoallBytes(
    const MpiContext& mpi_context,
    const std::vector<std::vector<std::uint8_t>>& send_payloads,
    const GovernedAlltoallOptions& options) {
  GovernedAlltoallResult result;
  const auto view = viewOf(send_payloads);
  result.live_set_bytes = boundedAlltoallImpl(mpi_context, view, &options, AlltoallSinkMode::kFull,
                                              &result.payloads, &result.lease, nullptr);
  return result;
}

std::uint64_t exchangeStreamingAlltoallBytes(
    const MpiContext& mpi_context,
    const std::vector<std::vector<std::uint8_t>>& send_payloads,
    const GovernedAlltoallOptions& options,
    const AlltoallFragmentConsumer& consumer) {
  const auto view = viewOf(send_payloads);
  return boundedAlltoallImpl(mpi_context, view, &options, AlltoallSinkMode::kStreaming, nullptr,
                             nullptr, &consumer);
}

std::uint64_t exchangeStreamingAlltoallSpans(
    const MpiContext& mpi_context,
    std::span<const std::span<const std::uint8_t>> send_view,
    const GovernedAlltoallOptions& options,
    const AlltoallFragmentConsumer& consumer) {
  return boundedAlltoallImpl(mpi_context, send_view, &options, AlltoallSinkMode::kStreaming,
                             nullptr, nullptr, &consumer);
}

std::vector<DecompositionItem> gatherDecompositionItemsAcrossRanks(
    const MpiContext& mpi_context,
    std::span<const DecompositionItem> local_items) {
  static_assert(std::is_trivially_copyable_v<DecompositionItem>);
  if (mpi_context.worldSize() == 1) {
    return std::vector<DecompositionItem>(local_items.begin(), local_items.end());
  }
  if (!mpi_context.isEnabled()) {
    throw std::runtime_error("multi-rank decomposition item gather requires MPI to be enabled");
  }
#if defined(COSMOSIM_ENABLE_MPI) && COSMOSIM_ENABLE_MPI
  std::size_t local_byte_count = 0U;
  std::exception_ptr local_preparation_failure;
  try {
    local_byte_count = core::checkedSizeMultiply(
        local_items.size(), sizeof(DecompositionItem),
        "decomposition item gather local byte count");
  } catch (...) {
    local_preparation_failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(
      local_preparation_failure,
      "decomposition item gather local byte framing");

  const auto local_bytes = std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(local_items.data()),
      local_byte_count);
  const std::vector<std::uint8_t> recv_bytes =
      mpi_context.allgatherBytesBounded(local_bytes);

  std::vector<DecompositionItem> gathered;
  std::exception_ptr local_reassembly_failure;
  try {
    if (recv_bytes.size() % sizeof(DecompositionItem) != 0U) {
      throw std::runtime_error(
          "decomposition item gather returned a non-record-aligned byte count");
    }
    gathered.resize(recv_bytes.size() / sizeof(DecompositionItem));
    if (!recv_bytes.empty()) {
      std::memcpy(gathered.data(), recv_bytes.data(), recv_bytes.size());
    }
  } catch (...) {
    local_reassembly_failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(
      local_reassembly_failure,
      "decomposition item gather receive reassembly");
  return gathered;
#else
  throw std::runtime_error("multi-rank decomposition item gather requires an MPI build");
#endif
}

GhostExchangePlan buildGhostExchangePlan(
    int world_rank,
    std::span<const LocalGhostDescriptor> local_ghost_descriptors,
    std::size_t bytes_per_ghost) {
  if (bytes_per_ghost == 0) {
    throw std::invalid_argument("bytes_per_ghost must be positive");
  }
  GhostExchangePlan plan;
  std::vector<int> owners;
  owners.reserve(local_ghost_descriptors.size());

  bool has_epoch = false;
  GhostLayerEpoch common_epoch{};
  for (const LocalGhostDescriptor descriptor : local_ghost_descriptors) {
    if (!has_epoch) {
      common_epoch = descriptor.epoch;
      has_epoch = true;
    } else if (!descriptor.epoch.matches(common_epoch)) {
      throw std::invalid_argument("ghost descriptors in one exchange plan must share a common epoch");
    }
    if (descriptor.owning_rank < 0) {
      throw std::invalid_argument("ghost owner rank must be non-negative");
    }
    if (descriptor.residency == LocalIndexResidency::kOwned) {
      if (descriptor.owning_rank != world_rank) {
        throw std::invalid_argument("owned local index must have world_rank ownership");
      }
      continue;
    }
    if (descriptor.owning_rank == world_rank) {
      throw std::invalid_argument("ghost local index cannot be owned by world_rank");
    }
    owners.push_back(descriptor.owning_rank);
  }

  plan.epoch = common_epoch;
  plan.exchange_sequence = common_epoch.ghost_sync_epoch;
  std::sort(owners.begin(), owners.end());
  owners.erase(std::unique(owners.begin(), owners.end()), owners.end());

  plan.neighbor_ranks = owners;
  plan.send_local_indices_by_neighbor.assign(owners.size(), {});
  plan.recv_local_indices_by_neighbor.assign(owners.size(), {});
  plan.outbound_transfers.assign(owners.size(), {});
  plan.inbound_transfers.assign(owners.size(), {});

  for (std::uint32_t local_index = 0; local_index < local_ghost_descriptors.size(); ++local_index) {
    const LocalGhostDescriptor descriptor = local_ghost_descriptors[local_index];
    if (descriptor.residency == LocalIndexResidency::kOwned) {
      continue;
    }
    const auto it = std::lower_bound(owners.begin(), owners.end(), descriptor.owning_rank);
    if (it == owners.end() || *it != descriptor.owning_rank) {
      throw std::logic_error("owner rank map mismatch");
    }
    const std::size_t neighbor_slot = static_cast<std::size_t>(std::distance(owners.begin(), it));
    plan.recv_local_indices_by_neighbor[neighbor_slot].push_back(local_index);
  }

  for (std::size_t i = 0; i < owners.size(); ++i) {
    // Descriptor-only planning can identify local ghost import slots, but not the peer-owned
    // source rows that must be exported back. Keep outbound payload indices empty rather than
    // pretending the local ghost rows themselves are valid send sources.
    plan.send_local_indices_by_neighbor[i].clear();
    plan.outbound_transfers[i] = GhostTransferDescriptor{
        .role = GhostTransferRole::kOutboundSend,
        .intent = GhostTransferIntent::kGhostRefreshRequest,
        .peer_rank = owners[i],
        .neighbor_slot = i,
        .expected_post_transfer_residency = LocalIndexResidency::kGhost,
        .local_indices = plan.send_local_indices_by_neighbor[i],
    };
    plan.inbound_transfers[i] = GhostTransferDescriptor{
        .role = GhostTransferRole::kInboundReceive,
        .intent = GhostTransferIntent::kGhostRefreshReceiveStaging,
        .peer_rank = owners[i],
        .neighbor_slot = i,
        .expected_post_transfer_residency = LocalIndexResidency::kGhost,
        .local_indices = plan.recv_local_indices_by_neighbor[i],
    };
    plan.recv_bytes +=
        static_cast<std::uint64_t>(plan.recv_local_indices_by_neighbor[i].size()) * bytes_per_ghost;
    plan.send_bytes +=
        static_cast<std::uint64_t>(plan.send_local_indices_by_neighbor[i].size()) * bytes_per_ghost;
  }

  validateGhostExchangePlan(plan);
  return plan;
}

GhostExchangePlan buildGhostExchangePlan(
    int world_rank,
    std::span<const int> ghost_owner_rank_by_local_index,
    std::size_t bytes_per_ghost) {
  std::vector<LocalGhostDescriptor> descriptors;
  descriptors.reserve(ghost_owner_rank_by_local_index.size());
  for (const int owner_rank : ghost_owner_rank_by_local_index) {
    descriptors.push_back(LocalGhostDescriptor{
        .residency = (owner_rank == world_rank) ? LocalIndexResidency::kOwned : LocalIndexResidency::kGhost,
        .owning_rank = owner_rank,
    });
  }
  return buildGhostExchangePlan(world_rank, descriptors, bytes_per_ghost);
}

GhostExchangePlan buildExplicitGhostExchangePlan(
    int world_rank,
    std::span<const int> neighbor_ranks,
    std::span<const std::vector<std::uint32_t>> send_local_indices_by_neighbor,
    std::span<const std::vector<std::uint32_t>> recv_local_indices_by_neighbor,
    std::size_t bytes_per_ghost,
    const GhostLayerEpoch& epoch,
    bool enable_nonblocking_overlap) {
  if (world_rank < 0) {
    throw std::invalid_argument("world_rank must be non-negative");
  }
  if (bytes_per_ghost == 0) {
    throw std::invalid_argument("bytes_per_ghost must be positive");
  }
  if (neighbor_ranks.size() != send_local_indices_by_neighbor.size() ||
      neighbor_ranks.size() != recv_local_indices_by_neighbor.size()) {
    throw std::invalid_argument("explicit ghost exchange plan container sizes must match");
  }

  GhostExchangePlan plan;
  plan.neighbor_ranks.assign(neighbor_ranks.begin(), neighbor_ranks.end());
  plan.send_local_indices_by_neighbor.assign(
      send_local_indices_by_neighbor.begin(), send_local_indices_by_neighbor.end());
  plan.recv_local_indices_by_neighbor.assign(
      recv_local_indices_by_neighbor.begin(), recv_local_indices_by_neighbor.end());
  plan.outbound_transfers.resize(neighbor_ranks.size());
  plan.inbound_transfers.resize(neighbor_ranks.size());
  plan.epoch = epoch;
  plan.exchange_sequence = epoch.ghost_sync_epoch;
  plan.uses_blocking_exchange = true;
  plan.nonblocking_overlap_enabled = enable_nonblocking_overlap;

  for (std::size_t i = 0; i < neighbor_ranks.size(); ++i) {
    if (neighbor_ranks[i] < 0 || neighbor_ranks[i] == world_rank) {
      throw std::invalid_argument("explicit ghost exchange neighbor rank must be a remote non-negative rank");
    }
    plan.outbound_transfers[i] = GhostTransferDescriptor{
        .role = GhostTransferRole::kOutboundSend,
        .intent = GhostTransferIntent::kGhostRefreshRequest,
        .peer_rank = neighbor_ranks[i],
        .neighbor_slot = i,
        .expected_post_transfer_residency = LocalIndexResidency::kGhost,
        .local_indices = plan.send_local_indices_by_neighbor[i],
    };
    plan.inbound_transfers[i] = GhostTransferDescriptor{
        .role = GhostTransferRole::kInboundReceive,
        .intent = GhostTransferIntent::kGhostRefreshReceiveStaging,
        .peer_rank = neighbor_ranks[i],
        .neighbor_slot = i,
        .expected_post_transfer_residency = LocalIndexResidency::kGhost,
        .local_indices = plan.recv_local_indices_by_neighbor[i],
    };
    plan.send_bytes += static_cast<std::uint64_t>(plan.send_local_indices_by_neighbor[i].size()) * bytes_per_ghost;
    plan.recv_bytes += static_cast<std::uint64_t>(plan.recv_local_indices_by_neighbor[i].size()) * bytes_per_ghost;
  }

  validateGhostExchangePlan(plan);
  return plan;
}

void validateGhostExchangePlan(const GhostExchangePlan& plan) {
  if (!plan.uses_blocking_exchange && !plan.nonblocking_overlap_enabled) {
    throw std::invalid_argument("ghost exchange plan must expose either the default blocking path or an explicit overlap path");
  }
  if (plan.nonblocking_overlap_enabled && !plan.uses_blocking_exchange) {
    throw std::invalid_argument("nonblocking ghost exchange overlap must share the blocking ownership contract");
  }
  const std::size_t neighbor_count = plan.neighbor_ranks.size();
  if (plan.send_local_indices_by_neighbor.size() != neighbor_count ||
      plan.recv_local_indices_by_neighbor.size() != neighbor_count ||
      plan.outbound_transfers.size() != neighbor_count ||
      plan.inbound_transfers.size() != neighbor_count) {
    throw std::invalid_argument("ghost exchange plan containers must have matching neighbor counts");
  }
  for (std::size_t i = 0; i < neighbor_count; ++i) {
    if (i > 0 && plan.neighbor_ranks[i - 1] >= plan.neighbor_ranks[i]) {
      throw std::invalid_argument("ghost exchange plan neighbor_ranks must be strictly increasing");
    }
    validateTransferDescriptor(
        plan.outbound_transfers[i],
        GhostTransferRole::kOutboundSend,
        plan.neighbor_ranks[i],
        i,
        plan.send_local_indices_by_neighbor[i]);
    validateTransferDescriptor(
        plan.inbound_transfers[i],
        GhostTransferRole::kInboundReceive,
        plan.neighbor_ranks[i],
        i,
        plan.recv_local_indices_by_neighbor[i]);
  }
}

void validateGhostTransferAgainstResidency(
    const GhostTransferDescriptor& descriptor,
    std::span<const LocalGhostDescriptor> local_ghost_descriptors,
    int world_rank) {
  if (world_rank < 0) {
    throw std::invalid_argument("world_rank must be non-negative");
  }
  const bool sparse_demand_descriptors = std::any_of(
      local_ghost_descriptors.begin(), local_ghost_descriptors.end(),
      [](const LocalGhostDescriptor& local) {
        return local.local_index != std::numeric_limits<std::uint32_t>::max();
      });
  const auto find_descriptor = [&](std::uint32_t local_index) -> const LocalGhostDescriptor* {
    if (!sparse_demand_descriptors) {
      return local_index < local_ghost_descriptors.size()
          ? &local_ghost_descriptors[local_index]
          : nullptr;
    }
    const auto it = std::find_if(
        local_ghost_descriptors.begin(), local_ghost_descriptors.end(),
        [local_index](const LocalGhostDescriptor& local) {
          return local.local_index == local_index;
        });
    return it == local_ghost_descriptors.end() ? nullptr : &*it;
  };

  for (const std::uint32_t local_index : descriptor.local_indices) {
    const LocalGhostDescriptor* local = find_descriptor(local_index);
    if (descriptor.role == GhostTransferRole::kOutboundSend) {
      // In demand-scaled mode descriptors exist only for remote-owned ghost
      // rows, so an absent descriptor proves this canonical row is locally
      // authoritative. Legacy dense tables retain their explicit owned row.
      if (local == nullptr) {
        if (sparse_demand_descriptors) {
          continue;
        }
        throw std::out_of_range("ghost transfer descriptor local index out of residency table range");
      }
      if (local->residency != LocalIndexResidency::kOwned || local->owning_rank != world_rank) {
        throw std::invalid_argument("outbound ghost or migration payload must be packed from authoritative local state");
      }
    } else {
      if (descriptor.intent == GhostTransferIntent::kGhostRefreshReceiveStaging) {
        if (local == nullptr || local->residency != LocalIndexResidency::kGhost ||
            local->owning_rank == world_rank) {
          throw std::invalid_argument("ghost refresh receive staging must unpack into remote-owned ghost slots");
        }
      } else if (descriptor.intent == GhostTransferIntent::kOwnershipMigrationReceiveStaging) {
        if (descriptor.expected_post_transfer_residency != LocalIndexResidency::kOwned) {
          throw std::invalid_argument("ownership migration receive staging must produce owned local state");
        }
      }
    }
  }
}

void validateBlockingGhostExchangeContracts(
    const GhostExchangePlan& plan,
    std::span<const LocalGhostDescriptor> local_ghost_descriptors,
    int world_rank,
    const GhostLayerEpoch& expected_epoch) {
  validateGhostExchangePlan(plan);
  if (!plan.uses_blocking_exchange) {
    throw std::invalid_argument("default ghost exchange path must be blocking and correctness-first");
  }
  if (!plan.epoch.matches(expected_epoch)) {
    throw std::invalid_argument("ghost exchange plan epoch is stale for the current decomposition/sync generation");
  }
  for (const GhostTransferDescriptor& descriptor : plan.outbound_transfers) {
    validateGhostTransferAgainstResidency(descriptor, local_ghost_descriptors, world_rank);
  }
  for (const GhostTransferDescriptor& descriptor : plan.inbound_transfers) {
    validateGhostTransferAgainstResidency(descriptor, local_ghost_descriptors, world_rank);
  }
}



}  // namespace cosmosim::parallel
