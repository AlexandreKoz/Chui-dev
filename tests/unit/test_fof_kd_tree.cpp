// Order A31: the seeding search tree finds the exact nearest particle and holds
// no more memory than it reserves.
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "../support/test_require.hpp"
#include "workflows/internal/fof_kd_tree.hpp"

namespace {

using cosmosim::workflows::internal::FofKdTree;
namespace phys = cosmosim::physics;

std::uint64_t g_state = 1U;
double uniform() {
  g_state = g_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<double>(g_state >> 11) * 0x1.0p-53;
}

// Half uniform, half in small clumps, with some coincident particles.
std::vector<std::array<double, 3>> particles(std::size_t count) {
  std::vector<std::array<double, 3>> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    for (double& x : out[i]) x = i % 2U == 0U ? uniform() : 0.25 * static_cast<double>(i % 7U) + 1.0e-3 * uniform();
    if (i % 11U == 3U && i > 0U) out[i] = out[i - 1U];
  }
  return out;
}

void testMemory() {
  // Median splits leave 4 or 5 particles in a leaf for these counts.
  for (const std::size_t count : {std::size_t{1}, std::size_t{9}, std::size_t{4096}, std::size_t{36864},
                                  std::size_t{100000}}) {
    const FofKdTree tree(particles(count), phys::PeriodicBox{{1.0, 1.0, 1.0}, true});
    std::cout << count << " particles: peak " << tree.peakBytes() << " bytes, reserved "
              << FofKdTree::reservedBytes(count) << std::endl;
    CHUI_REQUIRE(tree.peakBytes() <= FofKdTree::reservedBytes(count));
  }
}

void testNearest() {
  for (const bool periodic : {true, false}) {
    const phys::PeriodicBox box{{1.0, 1.0, 1.0}, periodic};
    const auto at = particles(3000U);
    const FofKdTree tree(at, box);
    const auto squared = [&](const std::array<double, 3>& a, const std::array<double, 3>& b) {
      const auto d = box.delta(a, b);
      return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    };
    for (std::size_t q = 0; q < 2000U; ++q) {
      const std::array<double, 3> x = q % 5U == 0U ? at[q] : std::array<double, 3>{uniform(), uniform(), uniform()};
      double best = std::numeric_limits<double>::max();
      std::uint32_t found = 0U;
      const auto take = [&](std::uint32_t slot) {
        const double r2 = squared(x, at[slot]);
        if (r2 < best || (r2 == best && slot < found)) {
          best = r2;
          found = slot;
        }
      };
      tree.nearest(x, best, take);
      const double tree_best = best;
      const std::uint32_t tree_found = found;
      best = std::numeric_limits<double>::max();
      for (std::uint32_t slot = 0; slot < at.size(); ++slot) take(slot);
      CHUI_REQUIRE(tree_best == best && tree_found == found);
    }
  }
}

}  // namespace

int main() {
  testNearest();
  testMemory();
  return 0;
}
