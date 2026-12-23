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
#include <memory>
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
  if (logical_counts.size() > m_layout_capacity) {
    const auto peers = logical_counts.size();
    auto counts = std::make_unique_for_overwrite<int[]>(peers);
    auto displacements = std::make_unique_for_overwrite<int[]>(peers);
    auto offsets = std::make_unique_for_overwrite<std::size_t[]>(peers);
    m_layout_counts = std::move(counts);
    m_layout_displacements = std::move(displacements);
    m_layout_offsets = std::move(offsets);
    m_layout_capacity = peers;
  }
  m_counts = logical_counts;
  m_per_peer_limit = shape.per_peer_limit;
  m_round_count = shape.round_count;
  m_max_round_count = shape.max_round_count;
  m_logical_total = shape.logical_total;
}

BoundedMpiRoundView BoundedMpiRoundCursor::layout(std::size_t round) noexcept {
  std::size_t total = 0U;
  for (std::size_t peer = 0; peer < m_counts.size(); ++peer) {
    const std::size_t count_p = m_counts[peer];
    // r L may overflow only for absurd r; saturate (offset is clamped to c_p).
    const std::size_t start =
        (m_per_peer_limit != 0U && round > count_p / m_per_peer_limit) ? count_p
                                                                        : std::min(count_p, round * m_per_peer_limit);
    const std::size_t count = std::min(m_per_peer_limit, count_p - start);
    // total <= max_round_count <= INT_MAX (validated in reset): no narrowing loss.
    m_layout_offsets[peer] = start;
    m_layout_displacements[peer] = static_cast<int>(total);
    m_layout_counts[peer] = static_cast<int>(count);
    total += count;
  }
  const auto peers = m_counts.size();
  return {{m_layout_counts.get(), peers}, {m_layout_displacements.get(), peers},
          {m_layout_offsets.get(), peers}, total};
}

std::uint64_t BoundedMpiRoundCursor::storageBytes(std::size_t peers) {
  return core::checkedMemoryBytesMultiply(static_cast<std::uint64_t>(peers),
                                          2U * sizeof(int) + sizeof(std::size_t),
                                          "bounded MPI round cursor storage");
}

std::uint64_t BoundedMpiRoundCursor::capacityBytes() const {
  return storageBytes(m_layout_capacity);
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
    const auto layout = cursor.layout(round);
    plan.rounds.push_back({
        {layout.counts.begin(), layout.counts.end()},
        {layout.displacements.begin(), layout.displacements.end()},
        {layout.logical_offsets.begin(), layout.logical_offsets.end()}, layout.round_count});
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

enum class AlltoallSinkMode : std::uint8_t { kFull, kStreaming };

using BytePayloads = std::vector<std::vector<std::uint8_t>>;
using ByteSpans = std::span<const std::span<const std::uint8_t>>;

std::uint64_t vectorStorageBytes(const BytePayloads& payloads) {
  auto bytes = core::checkedMemoryBytesMultiply(
      payloads.capacity(), sizeof(BytePayloads::value_type), "all-to-all payload table");
  for (const auto& payload : payloads) {
    bytes = core::checkedMemoryBytesAdd(bytes, payload.capacity(), "all-to-all payload storage");
  }
  return bytes;
}

// The vector wrapper borrows its existing table. No span-table allocation
// occurs at collective entry.
class SendView {
 public:
  explicit SendView(const BytePayloads& payloads) noexcept : m_payloads(&payloads) {}
  explicit SendView(ByteSpans spans) noexcept : m_spans(spans) {}

  std::size_t size() const noexcept {
    return m_payloads != nullptr ? m_payloads->size() : m_spans.size();
  }
  std::span<const std::uint8_t> operator[](std::size_t peer) const noexcept {
    return m_payloads != nullptr ? std::span<const std::uint8_t>((*m_payloads)[peer])
                                 : m_spans[peer];
  }
  std::uint64_t storageBytes(const GovernedAlltoallOptions& options) const {
    if (m_payloads == nullptr) {
      if (!options.span_storage_bytes.has_value()) {
        throw std::invalid_argument("bounded all-to-all requires span backing and table capacity");
      }
      const auto table_bytes = core::checkedMemoryBytesMultiply(
          m_spans.size(), sizeof(std::span<const std::uint8_t>), "all-to-all span descriptors");
      if (*options.span_storage_bytes < table_bytes) {
        throw std::invalid_argument("bounded all-to-all span descriptor table is underdeclared");
      }
      if (options.require_caller_admission || !options.backing_allocations.empty()) {
        validateBacking(options, table_bytes);
      }
      for (const auto payload : m_spans) {
        if (payload.size() > *options.span_storage_bytes) {
          throw std::invalid_argument("bounded all-to-all span exceeds declared storage");
        }
      }
      return *options.span_storage_bytes;
    }
    return vectorStorageBytes(*m_payloads);
  }

 private:
  void validateBacking(const GovernedAlltoallOptions& options, std::uint64_t table_bytes) const {
    const auto contains = [](std::span<const std::uint8_t> range,
                             std::span<const std::uint8_t> item) {
      const auto base = reinterpret_cast<std::uintptr_t>(range.data());
      const auto address = reinterpret_cast<std::uintptr_t>(item.data());
      return address >= base && address - base <= range.size() &&
          item.size() <= range.size() - (address - base);
    };
    std::uint64_t declared = table_bytes;
    for (std::size_t n = 0U; n < options.backing_allocations.size(); ++n) {
      const auto block = options.backing_allocations[n];
      if (block.empty()) continue;
      declared = core::checkedMemoryBytesAdd(declared, block.size(), "all-to-all backing allocations");
      for (std::size_t j = 0U; j < n; ++j) {
        const auto other = options.backing_allocations[j];
        if (other.empty()) continue;
        const auto a = reinterpret_cast<std::uintptr_t>(block.data());
        const auto b = reinterpret_cast<std::uintptr_t>(other.data());
        if (a >= b ? a - b < other.size() : b - a < block.size()) {
          throw std::invalid_argument("overlapping declared all-to-all backing allocations");
        }
      }
    }
    if (*options.span_storage_bytes < declared) {
      throw std::invalid_argument("bounded all-to-all unique storage is underdeclared");
    }
    for (const auto payload : m_spans) {
      if (payload.empty()) continue;
      if (std::none_of(options.backing_allocations.begin(), options.backing_allocations.end(),
                       [&](const auto block) { return contains(block, payload); })) {
        throw std::invalid_argument("all-to-all payload has no declared backing allocation");
      }
    }
    if (!options.require_caller_admission) return;
    if (options.governor == nullptr) throw std::invalid_argument("verified caller storage requires a governor");
    const auto covered = [&](const core::MemoryReservation* lease) -> std::uint64_t {
      if (lease == nullptr) return 0U;
      if (!lease->covers(*options.governor, core::MemoryClass::kCommunication, lease->bytes())) {
        throw std::invalid_argument("all-to-all caller lease belongs to a different governor or class");
      }
      if (lease == options.transport_minimum) {
        throw std::invalid_argument("all-to-all caller storage aliases its transport lease");
      }
      return lease->bytes();
    };
    const auto meta = covered(options.caller_metadata);
    const auto values = options.caller_metadata == options.caller_values ? 0U : covered(options.caller_values);
    const auto live = core::checkedMemoryBytesAdd(
        *options.span_storage_bytes, core::checkedMemoryBytesAdd(options.coexisting_bytes,
            options.consumer_staging_bytes, "caller staging"), "all-to-all caller storage");
    if (live > core::checkedMemoryBytesAdd(meta, values, "all-to-all caller lease coverage")) {
      throw std::invalid_argument("all-to-all caller reservations do not cover declared live storage");
    }
  }

  const BytePayloads* m_payloads = nullptr;
  ByteSpans m_spans;
};

std::uint64_t countArrayBytes(std::size_t world) {
  return core::checkedMemoryBytesMultiply(world, 2U * sizeof(std::size_t),
                                          "bounded all-to-all count arrays");
}

std::uint64_t receiveStorageBytes(std::size_t world, std::uint64_t bytes) {
  return core::checkedMemoryBytesAdd(
      bytes,
      core::checkedMemoryBytesMultiply(world, sizeof(std::span<std::uint8_t>),
                                       "bounded all-to-all receive table"),
      "bounded all-to-all receive storage");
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
    BytePayloads* legacy_payloads,
    ExactAlltoallPayloads* full_payloads,
    core::MemoryReservation* lease,
    AlltoallFragmentConsumer consumer) {
  static_assert(sizeof(std::size_t) == sizeof(std::uint64_t),
                "bounded all-to-all exchanges size_t counts as MPI_UINT64_T");
  const int world_size = mpi_context.worldSize();
  const auto world = static_cast<std::size_t>(std::max(world_size, 0));
  const auto add = [](std::uint64_t a, std::uint64_t b) {
    return core::checkedMemoryBytesAdd(a, b, "bounded all-to-all live set");
  };
  const auto callerBytes = [&]() -> std::uint64_t {
    if (world == 0U || send_view.size() != world) {
      throw std::invalid_argument("bounded byte all-to-all payload rank extent must match world size");
    }
    if (options == nullptr) return 0U;  // legacy explicitly ungoverned entry point
    if (options->governor == nullptr &&
        (!options->allow_cap_only || options->communication_cap_bytes == 0U)) {
      throw std::invalid_argument("bounded all-to-all needs a governor or explicit cap-only mode");
    }
    return add(send_view.storageBytes(*options),
               add(options->coexisting_bytes, options->consumer_staging_bytes));
  };
  const auto requireCap = [&](std::uint64_t live, const char* phase) {
    if (options != nullptr && options->communication_cap_bytes != 0U &&
        live > options->communication_cap_bytes) {
      throwOverCap(*options, live, phase);
    }
  };
  const auto notePeak = [&](std::uint64_t bytes) noexcept {
    if (options != nullptr && options->attempted_peak_bytes != nullptr) {
      auto& peak = *options->attempted_peak_bytes;
      peak = std::max(peak, bytes);
    }
  };
  const auto reserve = [&](core::MemoryReservation& target, std::uint64_t bytes) {
    if (options == nullptr || options->governor == nullptr || bytes == 0U) return;
    target = options->governor->reserve(core::MemoryClass::kCommunication, bytes, options->owner);
    target.commit();
  };

  if (!mpi_context.isEnabled()) {
    if (world != 1U) {
      throw std::runtime_error("bounded byte all-to-all requires MPI when world size exceeds one");
    }
    const auto caller_bytes = callerBytes();
    if (options != nullptr && options->transport_minimum != nullptr) {
      throw std::invalid_argument("serial all-to-all owns no transport minimum");
    }
    const auto self = send_view[0U];
    const auto resident = mode == AlltoallSinkMode::kFull ? receiveStorageBytes(1U, self.size()) : 0U;
    const auto live = add(caller_bytes, resident);
    requireCap(live, "serial");
    if (lease != nullptr) reserve(*lease, resident);
    notePeak(live);
    if (legacy_payloads != nullptr) {
      legacy_payloads->resize(1U);
      legacy_payloads->front().assign(self.begin(), self.end());
    } else if (full_payloads != nullptr) {
      const std::array counts{self.size()};
      full_payloads->allocate(counts);
      std::copy(self.begin(), self.end(), full_payloads->writable(0U).begin());
    } else if (consumer && !self.empty()) {
      consumer(0U, 0U, self);
    }
    return live;
  }
#if defined(COSMOSIM_ENABLE_MPI) && COSMOSIM_ENABLE_MPI
  const bool direct_send = options != nullptr && options->direct_send;
  core::MemoryReservation metadata_lease;
  std::unique_ptr<std::size_t[]> send_counts;
  std::unique_ptr<std::size_t[]> recv_counts;
  std::uint64_t caller_bytes = 0U;
  std::uint64_t count_bytes = 0U;
  std::uint64_t prepaid = 0U;
  std::exception_ptr local_failure;
  try {
    injectMpiTestFault(mpi_context, "alltoall_wrapper");
    caller_bytes = callerBytes();
    count_bytes = countArrayBytes(world);
    requireCap(add(caller_bytes, count_bytes), "pre-count");
    if (options != nullptr && options->transport_minimum != nullptr) {
      const auto& minimum = *options->transport_minimum;
      if (options->governor == nullptr ||
          !minimum.covers(*options->governor, core::MemoryClass::kCommunication, count_bytes)) {
        throw std::invalid_argument("bounded all-to-all transport minimum has no matching coverage");
      }
      prepaid = minimum.bytes();
    } else {
      reserve(metadata_lease, count_bytes);
    }
    notePeak(add(caller_bytes, prepaid != 0U ? prepaid : count_bytes));
    send_counts = std::make_unique_for_overwrite<std::size_t[]>(world);
    recv_counts = std::make_unique_for_overwrite<std::size_t[]>(world);
    for (std::size_t rank = 0; rank < world; ++rank) send_counts[rank] = send_view[rank].size();
    injectMpiTestFault(mpi_context, "alltoall_pre_count");
  } catch (...) {
    local_failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(
      local_failure, "bounded byte all-to-all pre-count preparation");

  if (MPI_Alltoall(send_counts.get(), 1, MPI_UINT64_T, recv_counts.get(), 1, MPI_UINT64_T,
                   MPI_COMM_WORLD) != MPI_SUCCESS) {
    throw MpiCommunicatorFault("bounded byte all-to-all count exchange failed");
  }

  const std::span<const std::size_t> sends(send_counts.get(), world);
  const std::span<const std::size_t> receives(recv_counts.get(), world);
  constexpr auto int_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  const auto wireBytes = [&](std::size_t limit) {
    return add(direct_send ? 0U : boundedRoundShape(sends, int_limit, limit).max_round_count,
               boundedRoundShape(receives, int_limit, limit).max_round_count);
  };
  std::uint64_t cursor_bytes = 0U;
  std::uint64_t resident = 0U;
  const auto prepaid_round = prepaid == 0U ? 0U : prepaid - count_bytes;
  std::size_t per_peer = 0U;
  local_failure = nullptr;
  try {
    const auto limit = std::max(world, mpiTransportRoundLimitBytes());
    per_peer = boundedPerPeerLimit(world, int_limit, limit);
    const auto recv_total = boundedRoundShape(receives, int_limit, limit).logical_total;
    if (mode == AlltoallSinkMode::kFull) resident = receiveStorageBytes(world, recv_total);
    if (direct_send && world > int_limit / 2U) {
      throw std::overflow_error("direct byte exchange request count exceeds MPI int");
    }
    cursor_bytes = (direct_send ? directAlltoallTransportBytes(world, 0U)
                                : streamingAlltoallTransportBytes(world, 0U, 0U)) - count_bytes;
    const auto minimum_wire = wireBytes(world);
    if (prepaid != 0U && prepaid_round != add(cursor_bytes, minimum_wire)) {
      throw std::invalid_argument("bounded all-to-all transport minimum disagrees with exchanged counts");
    }
    const auto fixed = add(add(caller_bytes, count_bytes), add(cursor_bytes, resident));
    requireCap(fixed, "post-count metadata");
    auto credit = options != nullptr && options->communication_cap_bytes != 0U
        ? options->communication_cap_bytes - fixed
        : std::numeric_limits<std::uint64_t>::max();
    if (options != nullptr && options->governor != nullptr) {
      const auto headroom = options->governor->availableAdmissionBytes();
      const auto uncovered_cursor = prepaid_round == 0U ? cursor_bytes : 0U;
      const auto new_fixed = add(uncovered_cursor, resident);
      // Node headroom is an advisory snapshot. If it looks too small,
      // still try the minimum using an actual matched reservation below.
      const auto extra = headroom > new_fixed ? headroom - new_fixed : 0U;
      const auto held_wire = prepaid_round == 0U ? 0U : minimum_wire;
      const auto max_credit = std::numeric_limits<std::uint64_t>::max();
      credit = std::min(credit, extra > max_credit - held_wire ? max_credit : extra + held_wire);
    }
    requireCap(add(fixed, minimum_wire), "minimum wire round");
    if (minimum_wire > credit) per_peer = 1U;
    if (wireBytes(per_peer * world) > credit) {
      std::size_t lower = 1U;
      while (lower < per_peer) {
        const auto middle = lower + (per_peer - lower + 1U) / 2U;
        if (wireBytes(middle * world) <= credit) lower = middle;
        else per_peer = middle - 1U;
      }
    }
  } catch (...) {
    local_failure = std::current_exception();
  }
  core::MemoryReservation round_lease;
  if (options != nullptr) {
    mpi_context.rethrowCollectivePreparationFailure(
        local_failure, "bounded byte all-to-all round credit");
    per_peer = static_cast<std::size_t>(mpi_context.allreduceMinUint64(per_peer));

    // Node credit may be claimed by peers after the advisory read. Hold
    // successful votes until the decision, then retry with less wire memory.
    for (;;) {
      local_failure = nullptr;
      bool refused = false;
      try {
        if (lease != nullptr && !lease->valid()) reserve(*lease, resident);
        notePeak(add(add(caller_bytes, count_bytes), add(prepaid_round, resident)));
        const auto round_bytes = add(cursor_bytes, wireBytes(per_peer * world));
        const auto admitted_live = add(add(caller_bytes, count_bytes), add(resident, round_bytes));
        reserve(round_lease, round_bytes - prepaid_round);
        notePeak(admitted_live);
      } catch (const core::MemoryAdmissionError&) {
        refused = true;
        if (per_peer == 1U) local_failure = std::current_exception();
      } catch (...) {
        local_failure = std::current_exception();
      }
      mpi_context.rethrowCollectivePreparationFailure(
          local_failure, "bounded byte all-to-all round admission");
      if (mpi_context.allreduceMaxUint64(refused ? 1U : 0U) == 0U) break;
      round_lease.release();
      if (lease != nullptr) lease->release();
      per_peer = std::max<std::size_t>(1U, per_peer / 2U);
    }
  }

  BoundedMpiRoundCursor send_cursor;
  BoundedMpiRoundCursor recv_cursor;
  std::unique_ptr<std::uint8_t[]> send_round_buffer;
  std::unique_ptr<std::uint8_t[]> recv_round_buffer;
  std::unique_ptr<MPI_Request[]> direct_requests;
  std::uint64_t live_set = 0U;
  std::size_t local_rounds = 0U;
  try {
    if (local_failure) std::rethrow_exception(local_failure);
    const auto limit = per_peer * world;
    send_cursor.reset(sends, int_limit, limit);
    recv_cursor.reset(receives, int_limit, limit);
    if (legacy_payloads != nullptr) {
      legacy_payloads->resize(world);
      for (std::size_t peer = 0; peer < world; ++peer) (*legacy_payloads)[peer].resize(receives[peer]);
    } else if (full_payloads != nullptr) {
      full_payloads->allocate(receives);
    }
    if (direct_send) {
      direct_requests = std::make_unique_for_overwrite<MPI_Request[]>(2U * world);
    } else if (send_cursor.maxRoundCount() != 0U) {
      send_round_buffer = std::make_unique_for_overwrite<std::uint8_t[]>(send_cursor.maxRoundCount());
    }
    if (recv_cursor.maxRoundCount() != 0U) {
      recv_round_buffer = std::make_unique_for_overwrite<std::uint8_t[]>(recv_cursor.maxRoundCount());
    }
    const auto transport = direct_send ? directAlltoallTransportBytes(world, recv_cursor.maxRoundCount()) :
        streamingAlltoallTransportBytes(world, send_cursor.maxRoundCount(), recv_cursor.maxRoundCount());
    live_set = add(add(caller_bytes, resident), transport);
    notePeak(live_set);
    local_rounds = std::max(send_cursor.roundCount(), recv_cursor.roundCount());
    injectMpiTestFault(mpi_context, "alltoall_post_count");
  } catch (...) {
    local_failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(
      local_failure, "bounded byte all-to-all payload preparation");

  const auto global_round_count = mpi_context.allreduceMaxUint64(local_rounds);
  std::exception_ptr consumer_failure;
  for (std::uint64_t round_index = 0U; round_index < global_round_count; ++round_index) {
    const auto& send_round = send_cursor.layout(static_cast<std::size_t>(round_index));
    const auto& recv_round = recv_cursor.layout(static_cast<std::size_t>(round_index));
    if (direct_send) {
      // Each round waits on every request before the caller can mutate its
      // backing or before another transport round uses this tag.
      constexpr int direct_tag = 27615;
      int request_count = 0;
      for (std::size_t peer = 0; peer < world; ++peer) {
        if (recv_round.counts[peer] == 0) continue;
        if (MPI_Irecv(recv_round_buffer.get() + recv_round.displacements[peer],
                      recv_round.counts[peer], MPI_BYTE, static_cast<int>(peer), direct_tag,
                      MPI_COMM_WORLD, &direct_requests[request_count++]) != MPI_SUCCESS) {
          throw MpiCommunicatorFault("direct byte exchange receive posting failed");
        }
      }
      for (std::size_t peer = 0; peer < world; ++peer) {
        if (send_round.counts[peer] == 0) continue;
        if (MPI_Isend(send_view[peer].data() + send_round.logical_offsets[peer],
                      send_round.counts[peer], MPI_BYTE, static_cast<int>(peer), direct_tag,
                      MPI_COMM_WORLD, &direct_requests[request_count++]) != MPI_SUCCESS) {
          throw MpiCommunicatorFault("direct byte exchange send posting failed");
        }
      }
      if (MPI_Waitall(request_count, direct_requests.get(), MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
        throw MpiCommunicatorFault("direct byte exchange completion failed");
      }
    } else {
      for (std::size_t peer = 0; peer < world; ++peer) {
        const auto count = static_cast<std::size_t>(send_round.counts[peer]);
        if (count == 0U) continue;
        std::memcpy(send_round_buffer.get() + send_round.displacements[peer],
                    send_view[peer].data() + send_round.logical_offsets[peer], count);
      }
      if (MPI_Alltoallv(send_round_buffer.get(), send_round.counts.data(),
                        send_round.displacements.data(), MPI_BYTE,
                        recv_round_buffer.get(), recv_round.counts.data(),
                        recv_round.displacements.data(), MPI_BYTE, MPI_COMM_WORLD) != MPI_SUCCESS) {
        throw MpiCommunicatorFault("bounded byte all-to-all payload exchange failed");
      }
    }
    for (std::size_t peer = 0; peer < world; ++peer) {
      const auto count = static_cast<std::size_t>(recv_round.counts[peer]);
      if (count == 0U) continue;
      const auto* fragment = recv_round_buffer.get() + recv_round.displacements[peer];
      if (legacy_payloads != nullptr || full_payloads != nullptr) {
        auto* destination = legacy_payloads != nullptr ? (*legacy_payloads)[peer].data() :
            full_payloads->writable(peer).data();
        std::memcpy(destination + recv_round.logical_offsets[peer], fragment, count);
      } else if (!consumer_failure && consumer) {
        try {
          consumer(peer, recv_round.logical_offsets[peer], {fragment, count});
        } catch (...) {
          consumer_failure = std::current_exception();
        }
      }
    }
  }
  if (mode == AlltoallSinkMode::kStreaming) {
    mpi_context.rethrowCollectivePreparationFailure(
        consumer_failure, "bounded byte all-to-all fragment consumption");
  }
  return live_set;
#else
  (void)reserve;
  throw std::runtime_error("bounded byte all-to-all requires an MPI-enabled build");
#endif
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

std::uint64_t directAlltoallTransportBytes(std::size_t world, std::uint64_t max_recv_round) {
  auto bytes = streamingAlltoallTransportBytes(world, 0U, max_recv_round);
#if defined(COSMOSIM_ENABLE_MPI) && COSMOSIM_ENABLE_MPI
  bytes = core::checkedMemoryBytesAdd(bytes,
      core::checkedMemoryBytesMultiply(world, 2U * sizeof(MPI_Request), "direct MPI request table"),
      "direct MPI staging");
#endif
  return bytes;
}

std::vector<std::vector<std::uint8_t>> exchangeBoundedAlltoallBytes(
    const MpiContext& mpi_context,
    const std::vector<std::vector<std::uint8_t>>& send_payloads) {
  std::vector<std::vector<std::uint8_t>> payloads;
  const SendView view(send_payloads);
  (void)boundedAlltoallImpl(mpi_context, view, nullptr, AlltoallSinkMode::kFull, &payloads,
                            nullptr, nullptr, {});
  return payloads;
}

GovernedAlltoallResult exchangeGovernedAlltoallBytes(
    const MpiContext& mpi_context,
    const std::vector<std::vector<std::uint8_t>>& send_payloads,
    const GovernedAlltoallOptions& options) {
  GovernedAlltoallResult result;
  const SendView view(send_payloads);
  result.live_set_bytes = boundedAlltoallImpl(mpi_context, view, &options, AlltoallSinkMode::kFull, nullptr,
                                              &result.payloads, &result.lease, {});
  return result;
}

std::uint64_t exchangeStreamingAlltoallBytes(
    const MpiContext& mpi_context,
    const std::vector<std::vector<std::uint8_t>>& send_payloads,
    const GovernedAlltoallOptions& options,
    const AlltoallFragmentConsumer& consumer) {
  const SendView view(send_payloads);
  return boundedAlltoallImpl(mpi_context, view, &options, AlltoallSinkMode::kStreaming, nullptr,
                             nullptr, nullptr, consumer);
}

std::uint64_t exchangeStreamingAlltoallSpans(
    const MpiContext& mpi_context,
    std::span<const std::span<const std::uint8_t>> send_view,
    const GovernedAlltoallOptions& options,
    const AlltoallFragmentConsumer& consumer) {
  return boundedAlltoallImpl(mpi_context, SendView(send_view), &options, AlltoallSinkMode::kStreaming,
                             nullptr, nullptr, nullptr, consumer);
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
