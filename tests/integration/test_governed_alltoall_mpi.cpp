// Pass 13B source fixtures. Run with 1, 2 and 4 ranks.
// Covers serial fallback, physical storage, adaptive MPI credit, matched
// preparation rejection and commitment lifetime. NOT_RUN.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

#include "../support/test_require.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/node_memory_admission.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/parallel/node_memory_pool.hpp"

namespace {

using cosmosim::core::MemoryGovernor;
using cosmosim::core::MemoryGovernorPolicy;
namespace par = cosmosim::parallel;

std::vector<std::vector<std::uint8_t>> makeSend(int rank, int world, bool zero_work) {
  std::vector<std::vector<std::uint8_t>> send(static_cast<std::size_t>(world));
  if (zero_work) return send;
  for (int peer = 0; peer < world; ++peer) {
    const std::size_t n = 1000U + 37U * static_cast<std::size_t>(rank) + 11U * static_cast<std::size_t>(peer);
    send[static_cast<std::size_t>(peer)].resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      send[static_cast<std::size_t>(peer)][i] = static_cast<std::uint8_t>((rank * 31 + peer * 7 + i) & 0xFFU);
    }
  }
  return send;
}

bool allThrew(const par::MpiContext& mpi, bool local_threw) {
  return mpi.allreduceSumUint64(local_threw ? 1U : 0U) == static_cast<std::uint64_t>(mpi.worldSize());
}

// Byte `offset` of the shared payload sent by `source` (Pass 13 fixtures).
std::uint8_t sharedByte(std::size_t source, std::size_t offset) {
  return static_cast<std::uint8_t>((source * 131U + offset * 7U + (offset >> 8U)) & 0xFFU);
}

std::vector<std::uint8_t> makeShared(int rank, std::size_t bytes) {
  std::vector<std::uint8_t> payload(bytes);
  for (std::size_t i = 0; i < bytes; ++i) payload[i] = sharedByte(static_cast<std::size_t>(rank), i);
  return payload;
}

std::uint64_t spanStorage(const std::vector<std::uint8_t>& shared,
                          const std::vector<std::span<const std::uint8_t>>& view) {
  return shared.capacity() + view.capacity() * sizeof(view.front());
}

std::uint64_t vectorStorage(const std::vector<std::vector<std::uint8_t>>& payloads) {
  std::uint64_t bytes = payloads.capacity() * sizeof(payloads.front());
  for (const auto& payload : payloads) bytes += payload.capacity();
  return bytes;
}

void testSerial() {
  const par::MpiContext serial(false, 1, 0);
  std::vector<std::vector<std::uint8_t>> send{{1U, 2U, 3U}};
  send.reserve(5U);
  send.front().reserve(512U);
  MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = 4096U});
  const auto resident = sizeof(std::span<std::uint8_t>) + send.front().size();
  const auto cap = vectorStorage(send) + resident;
  auto result = par::exchangeGovernedAlltoallBytes(
      serial, send, {.governor = &governor, .communication_cap_bytes = cap});
  CHUI_REQUIRE(result.payloads.size() == send.size());
  CHUI_REQUIRE(std::ranges::equal(result.payloads[0U], send[0U]));
  CHUI_REQUIRE(result.live_set_bytes == cap);
  CHUI_REQUIRE(result.lease.bytes() == resident);
  CHUI_REQUIRE(governor.snapshot().peak_accounted_bytes == resident);
  result = {};
  CHUI_REQUIRE(governor.snapshot().accounted_bytes == 0U);
  const auto streamed = par::exchangeStreamingAlltoallBytes(
      serial, send, {.governor = &governor, .communication_cap_bytes = vectorStorage(send)},
      [&](std::size_t source, std::size_t offset, std::span<const std::uint8_t> fragment) {
        CHUI_REQUIRE(source == 0U && offset == 0U && fragment.size() == 3U);
        CHUI_REQUIRE(std::equal(fragment.begin(), fragment.end(), send.front().begin()));
      });
  CHUI_REQUIRE(streamed == vectorStorage(send));
}

void testLargeCursor() {
  const std::array<std::size_t, 4> counts{std::size_t{1} << 42U, 0U, 19U, 1U};
  par::BoundedMpiRoundCursor cursor;
  cursor.reset(counts, 64U, 16U);
  CHUI_REQUIRE(cursor.roundCount() == (std::size_t{1} << 40U));
  const auto& layout = cursor.layout(0U);
  CHUI_REQUIRE(layout.counts[0] == 4 && layout.counts[1] == 0);
  CHUI_REQUIRE(cursor.capacityBytes() == par::BoundedMpiRoundCursor::storageBytes(counts.size()));
  const auto* data = layout.counts.data();
  const auto& last = cursor.layout(cursor.roundCount() - 1U);
  CHUI_REQUIRE(last.counts.data() == data);
  CHUI_REQUIRE(last.logical_offsets[0] == counts[0] - 4U && last.round_count == 4U);
}

void requireAll(const par::MpiContext& mpi, bool ok, const char* detail) {
  if (mpi.allreduceMaxUint64(ok ? 0U : 1U) != 0U) throw std::runtime_error(detail);
}

void testVerifiedCallerAndNodePool(const par::MpiContext& mpi) {
  const auto world = static_cast<std::size_t>(mpi.worldSize());
  constexpr std::size_t payload_size = 257U;
  const auto caller_bytes = payload_size + world * sizeof(std::span<const std::uint8_t>);
  const auto minimum = par::directAlltoallTransportBytes(world, world);
  const auto exact_limit = caller_bytes + minimum;
  const auto node_limit = static_cast<std::uint64_t>(mpi.localSize()) *
      (caller_bytes + par::directAlltoallTransportBytes(world, 8U * world));
  par::NodeSharedMemoryPool shared_pool(mpi, node_limit);
  const bool pooled = shared_pool.established() && shared_pool.usesMpiSharedWindow() && mpi.localSize() > 1;
  {
    MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes =
        pooled ? exact_limit + (1U << 20U) : exact_limit});
    if (pooled) governor.attachNodePool(&shared_pool.pool());
    {
      auto caller = governor.reserve(cosmosim::core::MemoryClass::kCommunication,
                                     caller_bytes, "test.caller_backing");
      caller.commit();
      auto data = std::make_unique_for_overwrite<std::uint8_t[]>(payload_size);
      auto view = std::make_unique<std::span<const std::uint8_t>[]>(world);
      const std::array backing{std::span<const std::uint8_t>(data.get(), payload_size)};
      for (std::size_t n = 0U; n < payload_size; ++n) data[n] = sharedByte(mpi.worldRank(), n);
      for (std::size_t peer = 0U; peer < world; ++peer) view[peer] = backing[0];
      auto token = governor.reserve(cosmosim::core::MemoryClass::kCommunication, minimum, "test.minimum");
      token.commit();
      std::size_t delivered = 0U;
      std::size_t largest = 0U;
      bool correct = true;
      std::uint64_t peak = 0U;
      par::GovernedAlltoallOptions options{
          .governor = &governor, .span_storage_bytes = caller_bytes, .transport_minimum = &token,
          .direct_send = true, .attempted_peak_bytes = &peak,
          .backing_allocations = backing, .caller_metadata = &caller, .require_caller_admission = true};
      const auto consumer = [&](std::size_t source, std::size_t offset, std::span<const std::uint8_t> bytes) {
        largest = std::max(largest, bytes.size());
        delivered += bytes.size();
        for (std::size_t n = 0U; n < bytes.size(); ++n) {
          correct = correct && bytes[n] == sharedByte(source, offset + n);
        }
        if (pooled) correct = correct && shared_pool.pool().usedBytes() <= node_limit;
      };
      const auto input = std::span(view.get(), world);
      const auto live = par::exchangeStreamingAlltoallSpans(mpi, input, options, consumer);
      requireAll(mpi, delivered == world * payload_size && correct && peak >= live &&
          governor.snapshot().accounted_bytes == exact_limit &&
          (pooled ? largest <= 8U : (largest == 1U && live == exact_limit)),
          "direct spans exceeded credit, were copied or lost bytes");
      // One rank supplies an admission token for caller storage that is not
      // its own, then one rank underdeclares the backing and table.
      for (int defect = 0; defect < 3; ++defect) {
        auto invalid = options;
        if (mpi.isRoot()) {
          if (defect == 0) invalid.caller_metadata = &token;
          if (defect == 1) invalid.span_storage_bytes = caller_bytes - 1U;
          if (defect == 2) invalid.backing_allocations = {};
        }
        bool refused = false;
        try {
          (void)par::exchangeStreamingAlltoallSpans(mpi, input, invalid, {});
        } catch (const std::exception&) {
          refused = true;
        }
        requireAll(mpi, refused && governor.snapshot().accounted_bytes == exact_limit,
                   "caller preflight failed to reject collectively");
      }

      peak = 0U;
      bool refused = false;
      try {
        (void)par::exchangeStreamingAlltoallSpans(mpi, input, options,
            [&](std::size_t, std::size_t offset, std::span<const std::uint8_t>) {
              if (mpi.isRoot() && offset > 0U) throw std::runtime_error("late direct receive fault");
            });
      } catch (const std::exception&) {
        refused = true;
      }
      requireAll(mpi, refused && peak >= exact_limit &&
          governor.snapshot().accounted_bytes == exact_limit, "rejected attempt lost peak or leaked admission");
    }
    requireAll(mpi, governor.snapshot().accounted_bytes == 0U, "caller storage leaked after retirement");
    requireAll(mpi, !pooled || shared_pool.pool().usedBytes() == 0U, "node pool retained an expired lease");
  }
}

}  // namespace

int main(int argc, char** argv) {
  // Force several rounds even for the small payloads above.
  setenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES", "256", 1);
  MPI_Init(&argc, &argv);
  int exit_code = 0;
  {
    const par::MpiContext mpi;
    const int rank = mpi.worldRank();
    const int world = mpi.worldSize();
    try {
      testSerial();
      testLargeCursor();
      const bool zero_work = world > 2 && rank == 1;  // (6)
      const auto send = makeSend(rank, world, zero_work);
#define CHUI_REQUIRE_ALL(condition) requireAll(mpi, (condition), #condition)
      // (1) equivalence with the legacy exchange + lease coverage.
      MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = 64ULL << 20U});
      const auto legacy = par::exchangeBoundedAlltoallBytes(mpi, send);
      {
        par::GovernedAlltoallResult governed = par::exchangeGovernedAlltoallBytes(
            mpi, send, par::GovernedAlltoallOptions{.governor = &governor, .owner = "test.governed"});
        CHUI_REQUIRE_ALL(governed.payloads.size() == legacy.size());
        std::uint64_t received = 0U;
        for (std::size_t peer = 0U; peer < legacy.size(); ++peer) {
          CHUI_REQUIRE_ALL(std::ranges::equal(governed.payloads[peer], legacy[peer]));
          received += governed.payloads[peer].size();
        }
        CHUI_REQUIRE_ALL(governed.lease.bytes() >= received);
        CHUI_REQUIRE_ALL(governor.snapshot().committed_bytes >= received);
        CHUI_REQUIRE_ALL(governed.live_set_bytes >= received);
      }
      CHUI_REQUIRE_ALL(governor.snapshot().committed_bytes == 0U);  // released with the payloads

      // (2) cap below the live set: rejected everywhere.
      bool threw = false;
      try {
        (void)par::exchangeGovernedAlltoallBytes(
            mpi, send, par::GovernedAlltoallOptions{.governor = &governor, .communication_cap_bytes = 64U});
      } catch (const std::exception&) {
        threw = true;
      }
      CHUI_REQUIRE_ALL(allThrew(mpi, threw));

      // (3) asymmetric headroom: only rank 0 has a tiny governor.
      MemoryGovernor tiny(MemoryGovernorPolicy{.hard_limit_bytes = 16U});
      threw = false;
      try {
        (void)par::exchangeGovernedAlltoallBytes(
            mpi, send, par::GovernedAlltoallOptions{.governor = rank == 0 ? &tiny : &governor});
      } catch (const std::exception&) {
        threw = true;
      }
      // With one rank the exchange may still be admitted if it receives
      // nothing; otherwise every rank must have rejected together.
      if (world > 1) CHUI_REQUIRE_ALL(allThrew(mpi, threw));

      // (4) streaming reassembly through bounded fragments.
      std::vector<std::vector<std::uint8_t>> rebuilt(static_cast<std::size_t>(world));
      std::size_t max_fragment = 0U;
      (void)par::exchangeStreamingAlltoallBytes(
          mpi, send, par::GovernedAlltoallOptions{.governor = &governor},
          [&](std::size_t source, std::size_t offset, std::span<const std::uint8_t> fragment) {
            max_fragment = std::max(max_fragment, fragment.size());
            auto& target = rebuilt[source];
            if (target.size() < offset + fragment.size()) target.resize(offset + fragment.size());
            std::copy(fragment.begin(), fragment.end(), target.begin() + static_cast<std::ptrdiff_t>(offset));
          });
      if (world > 1) {
        CHUI_REQUIRE_ALL(max_fragment <= par::mpiTransportRoundLimitBytes());
        for (int peer = 0; peer < world; ++peer) {
          CHUI_REQUIRE_ALL(peer == rank ||
              rebuilt[static_cast<std::size_t>(peer)] == legacy[static_cast<std::size_t>(peer)]);
        }
      }

      // (5) a consumer failure on the last rank is agreed by every rank.
      threw = false;
      try {
        (void)par::exchangeStreamingAlltoallBytes(
            mpi, send, par::GovernedAlltoallOptions{.governor = &governor},
            [&](std::size_t, std::size_t, std::span<const std::uint8_t>) {
              if (rank == world - 1) throw std::runtime_error("injected consumer failure");
            });
      } catch (const std::exception&) {
        threw = true;
      }
      if (world > 1) CHUI_REQUIRE_ALL(allThrew(mpi, threw));
      // ---------------- Pass 13 ----------------
      const auto self = static_cast<std::size_t>(rank);
      const auto world_size = static_cast<std::size_t>(world);
      // (7) One shared payload, W views; incremental verification only.
      {
        const std::vector<std::uint8_t> shared = makeShared(rank, 5000U + 13U * self);
        std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
        std::vector<std::size_t> next(world_size, 0U);
        view.reserve(world_size + 9U);  // next expected offset per source
        std::size_t mismatches = 0U;
        std::size_t largest = 0U;
        bool committed_during = true;
        const auto shared_live = par::exchangeStreamingAlltoallSpans(
            mpi, view, {.governor = &governor,
                        .consumer_staging_bytes = next.capacity() * sizeof(next.front()),
                        .owner = "test.spans", .span_storage_bytes = spanStorage(shared, view)},
            [&](std::size_t source, std::size_t offset, std::span<const std::uint8_t> fragment) {
              committed_during = committed_during && governor.snapshot().committed_bytes > 0U;  // (11)
              largest = std::max(largest, fragment.size());
              if (offset != next[source]) ++mismatches;
              for (std::size_t i = 0; i < fragment.size(); ++i) {
                if (fragment[i] != sharedByte(source, offset + i)) ++mismatches;
              }
              next[source] = offset + fragment.size();
            });
        std::vector<std::vector<std::uint8_t>> independent(world_size, shared);
        independent.reserve(world_size + 11U);
        for (auto& payload : independent) payload.reserve(payload.size() + 123U);
        const auto separate_live = par::exchangeStreamingAlltoallBytes(
            mpi, independent, {.governor = &governor,
                               .consumer_staging_bytes = next.capacity() * sizeof(next.front())}, {});
        const auto shared_fixed = spanStorage(shared, view);
        CHUI_REQUIRE_ALL(separate_live - vectorStorage(independent) == shared_live - shared_fixed);
        CHUI_REQUIRE_ALL(separate_live > shared_live);
        CHUI_REQUIRE_ALL(mismatches == 0U);
        CHUI_REQUIRE_ALL(committed_during);
        CHUI_REQUIRE_ALL(largest <= par::mpiTransportRoundLimitBytes());
        for (std::size_t source = 0; source < world_size && world > 1; ++source) {
          CHUI_REQUIRE_ALL(next[source] == 5000U + 13U * source);
        }
        CHUI_REQUIRE_ALL(governor.snapshot().committed_bytes == 0U);  // (11) released on success
      }
      // (8) Growing message size at a fixed capacity.
      {
        const std::uint64_t cap = 96U * 1024U;
        const std::uint64_t coexisting = 1024U;
        const std::uint64_t staging = 512U;
        std::uint64_t transport_part = 0U;
        for (std::size_t bytes = 256U; bytes <= 64U * 1024U; bytes *= 2U) {
          const std::vector<std::uint8_t> shared = makeShared(rank, bytes);
          std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
          bool threw = false;
          std::uint64_t live = 0U;
          try {
            live = par::exchangeStreamingAlltoallSpans(
                mpi, view,
                par::GovernedAlltoallOptions{.governor = &governor,
                                             .communication_cap_bytes = cap,
                                             .coexisting_bytes = coexisting,
                                             .consumer_staging_bytes = staging,
                                             .owner = "test.growing",
                                             .span_storage_bytes = spanStorage(shared, view)},
                [](std::size_t, std::size_t, std::span<const std::uint8_t>) {});
          } catch (const std::exception&) {
            threw = true;
          }
          CHUI_REQUIRE_ALL(mpi.allreduceSumUint64(threw ? 1U : 0U) % static_cast<std::uint64_t>(world) == 0U);
          CHUI_REQUIRE_ALL(governor.snapshot().committed_bytes == 0U);
          CHUI_REQUIRE_ALL(!threw);
          CHUI_REQUIRE_ALL(live <= cap);
          const auto send_total = spanStorage(shared, view);
          CHUI_REQUIRE_ALL(live >= send_total + coexisting + staging);
          const std::uint64_t part = live - send_total - coexisting - staging;
          // Transport-owned bytes: round buffers <= 2 x round limit + O(W)
          // layout, whatever the message size.
          CHUI_REQUIRE_ALL(part <= par::streamingAlltoallTransportBytes(
                                   world_size, par::mpiTransportRoundLimitBytes(),
                                   par::mpiTransportRoundLimitBytes()));
          if (bytes >= 4U * par::mpiTransportRoundLimitBytes()) {
            CHUI_REQUIRE_ALL(transport_part == 0U || part == transport_part);
          }
          if (bytes >= 4U * par::mpiTransportRoundLimitBytes()) transport_part = part;
        }
      }
      // (9) Asymmetric consumer staging over the cap on the last rank only.
      {
        const std::vector<std::uint8_t> shared = makeShared(rank, 1024U);
        std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
        std::size_t delivered = 0U;
        bool threw = false;
        try {
          (void)par::exchangeStreamingAlltoallSpans(
              mpi, view,
              par::GovernedAlltoallOptions{
                  .governor = &governor,
                  .communication_cap_bytes = 1U << 20U,
                  .consumer_staging_bytes = rank == world - 1 ? (2U << 20U) : 0U,
                  .owner = "test.asymmetric_staging",
                  .span_storage_bytes = spanStorage(shared, view)},
              [&](std::size_t, std::size_t, std::span<const std::uint8_t> fragment) {
                delivered += fragment.size();
              });
        } catch (const std::exception&) {
          threw = true;
        }
        CHUI_REQUIRE_ALL(allThrew(mpi, threw));
        CHUI_REQUIRE_ALL(delivered == 0U);  // rejected before any payload round
        CHUI_REQUIRE_ALL(governor.snapshot().committed_bytes == 0U);
      }
      // (10) One-rank local preparation failure at each fallible seam.
      for (const char* seam : {"alltoall_wrapper", "alltoall_pre_count", "alltoall_post_count"}) {
        const std::string spec = std::string(seam) + ":" + std::to_string(world - 1);
        setenv("COSMOSIM_MPI_TEST_FAULT", spec.c_str(), 1);
        const std::vector<std::uint8_t> shared = makeShared(rank, 2048U);
        std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
        std::size_t delivered = 0U;
        bool threw = false;
        try {
          (void)par::exchangeStreamingAlltoallSpans(
              mpi, view, par::GovernedAlltoallOptions{.governor = &governor, .owner = "test.seam",
                                                    .span_storage_bytes = spanStorage(shared, view)},
              [&](std::size_t, std::size_t, std::span<const std::uint8_t> fragment) {
                delivered += fragment.size();
              });
        } catch (const std::exception&) {
          threw = true;
        }
        unsetenv("COSMOSIM_MPI_TEST_FAULT");
        CHUI_REQUIRE_ALL(allThrew(mpi, threw));
        CHUI_REQUIRE_ALL(delivered == 0U);
        CHUI_REQUIRE_ALL(governor.snapshot().committed_bytes == 0U);
      }
      // (11) Release after a consumer failure (fixture (5) re-run on spans).
      {
        const std::vector<std::uint8_t> shared = makeShared(rank, 3000U);
        std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
        bool threw = false;
        try {
          (void)par::exchangeStreamingAlltoallSpans(
              mpi, view, par::GovernedAlltoallOptions{.governor = &governor, .owner = "test.fail",
                                                    .span_storage_bytes = spanStorage(shared, view)},
              [&](std::size_t, std::size_t, std::span<const std::uint8_t>) {
                if (rank == 0) throw std::runtime_error("injected consumer failure");
              });
        } catch (const std::exception&) {
          threw = true;
        }
        if (world > 1) CHUI_REQUIRE_ALL(allThrew(mpi, threw));
        CHUI_REQUIRE_ALL(governor.snapshot().committed_bytes == 0U);
      }

      // Overflow in the caller descriptor must agree before the count exchange.
      {
        bool rejected = false;
        try {
          (void)par::exchangeStreamingAlltoallBytes(
              mpi, send, {.governor = &governor,
                          .coexisting_bytes = rank == 0 ? std::numeric_limits<std::uint64_t>::max() : 0U,
                          .consumer_staging_bytes = 1U}, {});
        } catch (const std::exception&) {
          rejected = true;
        }
        CHUI_REQUIRE_ALL(allThrew(mpi, rejected));
        CHUI_REQUIRE_ALL(governor.snapshot().accounted_bytes == 0U);
      }
      testVerifiedCallerAndNodePool(mpi);
      // The communicator is still usable in lock-step afterwards.
      CHUI_REQUIRE_ALL(mpi.allreduceSumUint64(1U) == static_cast<std::uint64_t>(world));
#undef CHUI_REQUIRE_ALL
    } catch (const std::exception& error) {
      std::cerr << "rank " << rank << ": " << error.what() << "\n";
      exit_code = 1;
    }
  }
  MPI_Finalize();
  return exit_code;
}
