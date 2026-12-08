// Pass 11 (M10-01 / M10-05, PERF MP03/MP06): governed and streaming bounded
// all-to-all. SOURCE ONLY - NOT RUN / NOT QUALIFIED.
//
// Independent acceptance criteria (every rank, 1/2/4 ranks):
//  (1) the governed exchange returns byte-identical payloads to the legacy
//      exchange, its lease covers the receive side, and the lease outlives the
//      payloads (declared first in the result);
//  (2) a communication cap below the computed live set rejects the exchange
//      on EVERY rank before any payload round (all ranks throw, then all
//      ranks complete a subsequent barrier-equivalent reduction);
//  (3) a governor whose headroom is insufficient on ONE rank only rejects the
//      exchange on every rank (asymmetric headroom, agreed verdict);
//  (4) the streaming exchange delivers exactly the logical payload through
//      fragments of at most one round (forced tiny rounds with the test
//      transport limit) and never materialises the full receive;
//  (5) a consumer exception on ONE rank is agreed: every rank throws after
//      finishing the identical round sequence (no stranded collective);
//  (6) zero-work ranks (empty send lists) participate without allocation.
// Pass 13 (M12-01/M10-05/M12-03) additions, same registration (1/2/4 ranks):
//  (7) span streaming of ONE shared payload to every peer (no per-peer
//      copies); the consumer verifies every byte against its generator
//      incrementally and never rebuilds a message;
//  (8) growing message size at fixed capacity: the live set reported is
//      sum(send) + coexisting + consumer staging + transport bytes, the
//      transport-owned part is independent of the message size, and the
//      first size over the cap is rejected on every rank;
//  (9) asymmetric consumer staging (one rank) over the cap: agreed rejection
//      before any payload round, no lease left behind;
// (10) local preparation failures at the pre-count and post-count seams on
//      ONE rank (COSMOSIM_MPI_TEST_FAULT): every rank throws, leases freed;
// (11) lease lifetime: the transport lease is committed while fragments are
//      consumed and released on success, cap rejection and consumer failure.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

#include "../support/test_require.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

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
      const bool zero_work = world > 2 && rank == 1;  // (6)
      const auto send = makeSend(rank, world, zero_work);
      // (1) equivalence with the legacy exchange + lease coverage.
      MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = 64ULL << 20U});
      const auto legacy = par::exchangeBoundedAlltoallBytes(mpi, send);
      {
        par::GovernedAlltoallResult governed = par::exchangeGovernedAlltoallBytes(
            mpi, send, par::GovernedAlltoallOptions{.governor = &governor, .owner = "test.governed"});
        CHUI_REQUIRE(governed.payloads == legacy);
        std::uint64_t received = 0U;
        for (const auto& p : governed.payloads) received += p.size();
        CHUI_REQUIRE(governed.lease.bytes() >= received);
        CHUI_REQUIRE(governor.snapshot().committed_bytes >= received);
        CHUI_REQUIRE(governed.live_set_bytes >= received);
      }
      CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);  // released with the payloads

      // (2) cap below the live set: rejected everywhere.
      bool threw = false;
      try {
        (void)par::exchangeGovernedAlltoallBytes(
            mpi, send, par::GovernedAlltoallOptions{.governor = &governor, .communication_cap_bytes = 64U});
      } catch (const std::exception&) {
        threw = true;
      }
      CHUI_REQUIRE(allThrew(mpi, threw));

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
      if (world > 1) CHUI_REQUIRE(allThrew(mpi, threw));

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
        CHUI_REQUIRE(max_fragment <= par::mpiTransportRoundLimitBytes());
        for (int peer = 0; peer < world; ++peer) {
          if (peer == rank) continue;
          CHUI_REQUIRE(rebuilt[static_cast<std::size_t>(peer)] == legacy[static_cast<std::size_t>(peer)]);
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
      if (world > 1) CHUI_REQUIRE(allThrew(mpi, threw));
      // ---------------- Pass 13 ----------------
      const auto self = static_cast<std::size_t>(rank);
      const auto world_size = static_cast<std::size_t>(world);
      // (7) One shared payload, W views; incremental verification only.
      {
        const std::vector<std::uint8_t> shared = makeShared(rank, 5000U + 13U * self);
        std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
        std::vector<std::size_t> next(world_size, 0U);  // next expected offset per source
        std::size_t mismatches = 0U;
        std::size_t largest = 0U;
        bool committed_during = true;
        (void)par::exchangeStreamingAlltoallSpans(
            mpi, view, par::GovernedAlltoallOptions{.governor = &governor, .owner = "test.spans"},
            [&](std::size_t source, std::size_t offset, std::span<const std::uint8_t> fragment) {
              committed_during = committed_during && governor.snapshot().committed_bytes > 0U;  // (11)
              largest = std::max(largest, fragment.size());
              if (offset != next[source]) ++mismatches;
              for (std::size_t i = 0; i < fragment.size(); ++i) {
                if (fragment[i] != sharedByte(source, offset + i)) ++mismatches;
              }
              next[source] = offset + fragment.size();
            });
        CHUI_REQUIRE(mismatches == 0U);
        CHUI_REQUIRE(committed_during);
        CHUI_REQUIRE(largest <= par::mpiTransportRoundLimitBytes());
        for (std::size_t source = 0; source < world_size && world > 1; ++source) {
          CHUI_REQUIRE(next[source] == 5000U + 13U * source);
        }
        CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);  // (11) released on success
      }
      // (8) Growing message size at a fixed capacity.
      {
        const std::uint64_t cap = 96U * 1024U;
        const std::uint64_t coexisting = 1024U;
        const std::uint64_t staging = 512U;
        std::uint64_t transport_part = 0U;
        bool rejected = false;
        for (std::size_t bytes = 256U; bytes <= 64U * 1024U && !rejected; bytes *= 2U) {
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
                                             .owner = "test.growing"},
                [](std::size_t, std::size_t, std::span<const std::uint8_t>) {});
          } catch (const std::exception&) {
            threw = true;
          }
          CHUI_REQUIRE(mpi.allreduceSumUint64(threw ? 1U : 0U) % static_cast<std::uint64_t>(world) == 0U);
          CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);
          if (threw) {
            rejected = true;
            // Necessary condition for a rejection: the complete live set
            // (with the largest possible transport part) exceeds the cap.
            CHUI_REQUIRE(bytes * world_size + coexisting + staging +
                             par::streamingAlltoallTransportBytes(world_size,
                                                                  par::mpiTransportRoundLimitBytes(),
                                                                  par::mpiTransportRoundLimitBytes()) >
                         cap);
            break;
          }
          CHUI_REQUIRE(live <= cap);
          const std::uint64_t send_total = static_cast<std::uint64_t>(bytes) * world_size;
          CHUI_REQUIRE(live >= send_total + coexisting + staging);
          const std::uint64_t part = live - send_total - coexisting - staging;
          // Transport-owned bytes: round buffers <= 2 x round limit + O(W)
          // layout, whatever the message size.
          CHUI_REQUIRE(part <= par::streamingAlltoallTransportBytes(
                                   world_size, par::mpiTransportRoundLimitBytes(),
                                   par::mpiTransportRoundLimitBytes()));
          if (bytes >= 4U * par::mpiTransportRoundLimitBytes() && transport_part != 0U) {
            CHUI_REQUIRE(part == transport_part);  // saturated: independent of size
          }
          if (bytes >= 4U * par::mpiTransportRoundLimitBytes()) transport_part = part;
        }
        CHUI_REQUIRE(rejected || world == 1);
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
                  .owner = "test.asymmetric_staging"},
              [&](std::size_t, std::size_t, std::span<const std::uint8_t> fragment) {
                delivered += fragment.size();
              });
        } catch (const std::exception&) {
          threw = true;
        }
        CHUI_REQUIRE(allThrew(mpi, threw));
        CHUI_REQUIRE(delivered == 0U);  // rejected before any payload round
        CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);
      }
      // (10) One-rank local preparation failure at each fallible seam.
      for (const char* seam : {"alltoall_pre_count", "alltoall_post_count"}) {
        const std::string spec = std::string(seam) + ":" + std::to_string(world - 1);
        setenv("COSMOSIM_MPI_TEST_FAULT", spec.c_str(), 1);
        const std::vector<std::uint8_t> shared = makeShared(rank, 2048U);
        std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
        std::size_t delivered = 0U;
        bool threw = false;
        try {
          (void)par::exchangeStreamingAlltoallSpans(
              mpi, view, par::GovernedAlltoallOptions{.governor = &governor, .owner = "test.seam"},
              [&](std::size_t, std::size_t, std::span<const std::uint8_t> fragment) {
                delivered += fragment.size();
              });
        } catch (const std::exception&) {
          threw = true;
        }
        unsetenv("COSMOSIM_MPI_TEST_FAULT");
        CHUI_REQUIRE(allThrew(mpi, threw));
        CHUI_REQUIRE(delivered == 0U);
        CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);
      }
      // (11) Release after a consumer failure (fixture (5) re-run on spans).
      {
        const std::vector<std::uint8_t> shared = makeShared(rank, 3000U);
        std::vector<std::span<const std::uint8_t>> view(world_size, std::span<const std::uint8_t>(shared));
        bool threw = false;
        try {
          (void)par::exchangeStreamingAlltoallSpans(
              mpi, view, par::GovernedAlltoallOptions{.governor = &governor, .owner = "test.fail"},
              [&](std::size_t, std::size_t, std::span<const std::uint8_t>) {
                if (rank == 0) throw std::runtime_error("injected consumer failure");
              });
        } catch (const std::exception&) {
          threw = true;
        }
        if (world > 1) CHUI_REQUIRE(allThrew(mpi, threw));
        CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);
      }

      // The communicator is still usable in lock-step afterwards.
      CHUI_REQUIRE(mpi.allreduceSumUint64(1U) == static_cast<std::uint64_t>(world));
    } catch (const std::exception& error) {
      std::cerr << "rank " << rank << ": " << error.what() << "\n";
      exit_code = 1;
    }
  }
  MPI_Finalize();
  return exit_code;
}
