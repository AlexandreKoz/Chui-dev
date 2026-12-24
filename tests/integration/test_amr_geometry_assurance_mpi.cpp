// Pass 20B (R20-04): distributed AMR leaf-tiling proof with elected corner
// owners. Every rank holds a strided share of the patches; no rank gathers the
// corner measure. Exact tilings are accepted, a hole and an overlap that
// compensates a hole (equal summed volume) are rejected with the same verdict
// on every rank, the communication cap refuses collectively, and every lease
// is released.
#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/amr_geometry_assurance.hpp"

namespace {

namespace core = cosmosim::core;
namespace par = cosmosim::parallel;
namespace wi = cosmosim::workflows::internal;

int g_failures = 0;
void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

struct Box {
  std::array<double, 3> origin{};
  double width = 0.0;
  int level = 0;
};

// 6^3 level-0 boxes on the unit cube, one of them refined into octants.
std::vector<Box> tiling() {
  constexpr int n = 6;
  const double h = 1.0 / n;
  std::vector<Box> boxes;
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (i == 2 && j == 3 && k == 1) {
          for (int c = 0; c < 8; ++c) {
            boxes.push_back(Box{{i * h + 0.5 * h * (c & 1), j * h + 0.5 * h * ((c >> 1) & 1),
                                 k * h + 0.5 * h * ((c >> 2) & 1)}, 0.5 * h, 1});
          }
          continue;
        }
        boxes.push_back(Box{{i * h, j * h, k * h}, h, 0});
      }
    }
  }
  return boxes;
}

core::SimulationState localState(const std::vector<Box>& boxes, const par::MpiContext& mpi) {
  const auto size = static_cast<std::size_t>(mpi.worldSize());
  const auto rank = static_cast<std::size_t>(mpi.worldRank());
  std::vector<std::size_t> mine;
  for (std::size_t i = rank; i < boxes.size(); i += size) mine.push_back(i);
  core::SimulationState state;
  state.resizePatches(mine.size());
  for (std::size_t row = 0U; row < mine.size(); ++row) {
    const Box& box = boxes[mine[row]];
    auto& p = state.patches;
    p.patch_id[row] = mine[row] + 1U;
    p.level[row] = box.level;
    p.first_cell[row] = 0U;
    p.cell_count[row] = 64U;
    p.owning_rank[row] = static_cast<std::uint32_t>(rank);
    p.parent_patch_id[row] = 0U;
    p.morton_key[row] = mine[row] + 1U;
    p.origin_x_comoving[row] = box.origin[0];
    p.origin_y_comoving[row] = box.origin[1];
    p.origin_z_comoving[row] = box.origin[2];
    p.extent_x_comoving[row] = box.width;
    p.extent_y_comoving[row] = box.width;
    p.extent_z_comoving[row] = box.width;
    p.cell_dim_x[row] = 4U;
    p.cell_dim_y[row] = 4U;
    p.cell_dim_z[row] = 4U;
  }
  return state;
}

void runCase(const par::MpiContext& mpi, const std::string& label, const std::vector<Box>& boxes,
             const std::string& expected_error, std::uint64_t cap) {
  const int rank = mpi.worldRank();
  const core::SimulationState state = localState(boxes, mpi);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 30U});
  wi::AmrGeometryAssurance assurance;
  const wi::AmrGeometryAssurancePolicy policy{.require_explicit_geometry = true,
                                              .periodic = true,
                                              .periodic_box_extent_comoving = {1.0, 1.0, 1.0},
                                              .communication_cap_bytes = cap};
  std::string message;
  wi::AmrGeometryAssuranceResult result;
  try {
    result = assurance.assure(state, mpi, &governor, policy, "distributed " + label);
  } catch (const std::exception& error) {
    message = error.what();
  }
  if (expected_error.empty()) {
    require(message.empty(), label + ": accepted: " + message, rank);
    require(result.declared && result.populated_patches == boxes.size(), label + ": domain declared", rank);
  } else {
    require(mpi.allreduceMinUint64(message.empty() ? 0U : 1U) == 1U, label + ": rejected everywhere", rank);
    require(message.find(expected_error) != std::string::npos, label + ": diagnostic '" + message + "'", rank);
    // The verdict text is identical on every rank (cap refusals are local first).
    if (cap == 0U) {
      std::uint64_t digest = 1469598103934665603ULL;
      for (const char ch : message) digest = (digest ^ static_cast<unsigned char>(ch)) * 1099511628211ULL;
      require(mpi.allreduceMinUint64(digest) == mpi.allreduceMaxUint64(digest), label + ": same verdict", rank);
    }
  }
  const auto snapshot = governor.snapshot();
  require(snapshot.committed_bytes == 0U && snapshot.reserved_bytes == 0U, label + ": leases released", rank);
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  (void)argc;
  (void)argv;
#endif
  {
    const par::MpiContext mpi;
    const int rank = mpi.worldRank();
    try {
      const std::vector<Box> exact = tiling();
      runCase(mpi, "exact", exact, "", 0U);
      runCase(mpi, "exact-capped", exact, "", 1ULL << 20U);
      std::vector<Box> hole = exact;
      hole.erase(hole.begin() + 100);
      runCase(mpi, "hole", hole, "leave a hole", 0U);
      std::vector<Box> overlap_and_hole = exact;
      overlap_and_hole[100].origin = overlap_and_hole[101].origin;
      runCase(mpi, "overlap-compensating-hole", overlap_and_hole, "overlap AND leave a hole", 0U);
      std::vector<Box> overlap = exact;
      overlap.push_back(exact[0]);
      runCase(mpi, "overlap", overlap, "overlap (summed volume exceeds", 0U);
      // One rank communicates nothing, so only distributed runs can refuse.
      if (mpi.worldSize() > 1) runCase(mpi, "cap-refusal", exact, "communication cap", 64U);
    } catch (const std::exception& error) {
      ++g_failures;
      std::cerr << "[rank " << rank << "] unexpected exception: " << error.what() << "\n";
    }
    const std::uint64_t failures = mpi.allreduceSumUint64(static_cast<std::uint64_t>(g_failures));
    if (rank == 0) std::cout << "distributed AMR geometry assurance: " << failures << " failure(s)\n";
    g_failures = static_cast<int>(failures);
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}
