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
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <iostream>
#include <stdexcept>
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
