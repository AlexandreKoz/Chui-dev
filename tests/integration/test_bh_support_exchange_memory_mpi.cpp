// RBA-K08: the black-hole and AGN support exchange admits its buffers.
#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include <mpi.h>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/rt_bh_agn_bridge.hpp"
#include "../support/test_require.hpp"

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  {
    const cosmosim::parallel::MpiContext mpi;
    const auto ranks = static_cast<std::uint64_t>(mpi.worldSize());
    cosmosim::core::SimulationState state;
    state.resizeCells(1);
    state.cells.center_x_comoving[0] = 0.5 + mpi.worldRank();
    state.cells.center_y_comoving[0] = 0.5;
    state.cells.center_z_comoving[0] = 0.5;
    state.cells.mass_code[0] = 1.0;
    state.gas_cells.density_code[0] = 1.0;
    const std::vector<std::uint8_t> owned{1U};
    cosmosim::physics::PeriodicBox box;
    box.extent = {8.0, 1.0, 1.0};
    box.periodic = false;
    cosmosim::core::MemoryGovernor governor{cosmosim::core::MemoryGovernorPolicy{}};
    cosmosim::workflows::internal::MpiBhSupportExchange exchange(mpi, state, owned, box);
    exchange.setMemoryGovernor(&governor);

    constexpr std::uint64_t per_rank = 100U;
    std::vector<cosmosim::physics::BhSupportQuery> queries(per_rank);
    for (std::uint64_t i = 0; i < per_rank; ++i) {
      queries[i].query_index = i;
      queries[i].origin_rank = static_cast<std::uint32_t>(mpi.worldRank());
      queries[i].position_stored = {0.5, 0.5, 0.5};
      queries[i].support_radius_stored = 100.0;  // reaches every rank box
    }
    const auto routed = exchange.routeQueries(queries);
    CHUI_REQUIRE(routed.size() == per_rank * ranks);
    std::vector<cosmosim::physics::BhSupportReply> replies(routed.size());
    for (std::size_t i = 0; i < routed.size(); ++i) replies[i].query_index = routed[i].query_index;
    const auto returned = exchange.returnReplies(replies);
    CHUI_REQUIRE(returned.size() == per_rank * ranks);

    std::uint64_t query_bytes = 0U;
    std::uint64_t reply_bytes = 0U;
    for (const auto& owner : governor.ownerTelemetry()) {
      if (owner.label == std::string_view("bh.support_exchange.queries")) query_bytes = owner.peak_live_bytes;
      if (owner.label == std::string_view("bh.support_exchange.replies")) reply_bytes = owner.peak_live_bytes;
    }
    CHUI_REQUIRE(query_bytes >= 2U * routed.size() * sizeof(cosmosim::physics::BhSupportQuery));
    CHUI_REQUIRE(reply_bytes >= returned.size() * sizeof(cosmosim::physics::BhSupportReply));

    // A refusal is agreed on every rank before the next collective.
    cosmosim::core::MemoryGovernor tiny{cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = 1024U}};
    cosmosim::workflows::internal::MpiBhSupportExchange refused(mpi, state, owned, box);
    refused.setMemoryGovernor(&tiny);
    bool rejected = false;
    try {
      (void)refused.routeQueries(queries);
    } catch (const std::exception&) {
      rejected = true;
    }
    CHUI_REQUIRE(rejected);
  }
  MPI_Finalize();
  return 0;
}
