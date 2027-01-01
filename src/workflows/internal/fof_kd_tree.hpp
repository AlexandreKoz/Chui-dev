#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/physics/rt_bh_agn_frame.hpp"

namespace cosmosim::workflows::internal {

// k-d tree over the local dark matter for nearest-particle searches. Its cost
// does not depend on how clustered the particles are. visit() is offered every
// particle that can be as near as `bound`, which the caller lowers as it goes,
// so the result is the exact minimum of the caller's own distance and tie rule.
class FofKdTree {
 public:
  FofKdTree(std::vector<std::array<double, 3>> positions, const physics::PeriodicBox& box) : m_box(box) {
    // Bounds are built from wrapped positions; the slack covers that rounding.
    m_entries.reserve(positions.size());
    for (std::uint32_t slot = 0; slot < positions.size(); ++slot) {
      m_entries.push_back(Entry{m_box.wrap(positions[slot]), slot});
    }
    for (std::size_t a = 0; a < 3; ++a) m_scale = std::max(m_scale, std::abs(m_box.extent[a]));
    if (!m_entries.empty()) {
      // A median split of more than k_leaf particles leaves at least k_leaf / 2
      // in each half, so there are fewer than count / 2 + 1 nodes.
      m_nodes.reserve(m_entries.size() / 2U + 1U);
      build(0U, static_cast<std::uint32_t>(m_entries.size()));
    }
  }

  // What the caller admits before building a tree of `count` particles, and
  // what the build holds at its peak (the positions handed in included).
  [[nodiscard]] static std::uint64_t reservedBytes(std::size_t count) {
    // Per particle: position 24, entry 32, half a 64-byte node; plus one node.
    return core::checkedMemoryBytesAdd(core::checkedMemoryBytesMultiply(count, 88U, "halo_fof tree"),
                                       sizeof(Node), "halo_fof tree");
  }
  [[nodiscard]] std::uint64_t peakBytes() const {
    return m_entries.size() * sizeof(std::array<double, 3>) + m_entries.capacity() * sizeof(Entry) +
           m_nodes.capacity() * sizeof(Node);
  }

  template <typename Visit>
  void nearest(const std::array<double, 3>& x, const double& bound, Visit&& visit) const {
    if (m_nodes.empty()) return;
    const std::array<double, 3> at = m_box.wrap(x);
    const auto limit = [&] { return bound * (1.0 + 1.0e-9) + 1.0e-18 * m_scale * m_scale; };
    std::array<std::pair<double, std::uint32_t>, 128> stack;  // depth is below 2 * 32
    std::size_t top = 0U;
    stack[top++] = {distance2(m_nodes[0], at), 0U};
    while (top > 0U) {
      const auto [near, index] = stack[--top];
      if (near > limit()) continue;
      const Node& node = m_nodes[index];
      if (node.right == 0U) {
        for (std::uint32_t i = node.begin; i < node.end; ++i) visit(m_entries[i].slot);
        continue;
      }
      std::pair<double, std::uint32_t> first{distance2(m_nodes[index + 1U], at), index + 1U};
      std::pair<double, std::uint32_t> second{distance2(m_nodes[node.right], at), node.right};
      if (second.first < first.first) std::swap(first, second);
      stack[top++] = second;
      stack[top++] = first;  // the nearer child is visited first
    }
  }

 private:
  static constexpr std::uint32_t k_leaf = 8U;
  struct Entry {
    std::array<double, 3> position;
    std::uint32_t slot;
  };
  struct Node {
    std::array<double, 3> low;
    std::array<double, 3> high;
    std::uint32_t begin;
    std::uint32_t end;
    std::uint32_t right;  // 0: leaf; the left child follows its parent
  };

  std::uint32_t build(std::uint32_t begin, std::uint32_t end) {
    Node node{m_entries[begin].position, m_entries[begin].position, begin, end, 0U};
    for (std::uint32_t i = begin + 1U; i < end; ++i) {
      for (std::size_t a = 0; a < 3; ++a) {
        node.low[a] = std::min(node.low[a], m_entries[i].position[a]);
        node.high[a] = std::max(node.high[a], m_entries[i].position[a]);
      }
    }
    const auto index = static_cast<std::uint32_t>(m_nodes.size());
    m_nodes.push_back(node);
    if (end - begin <= k_leaf) return index;
    std::size_t axis = 0U;
    for (std::size_t a = 1; a < 3; ++a) {
      if (node.high[a] - node.low[a] > node.high[axis] - node.low[axis]) axis = a;
    }
    const std::uint32_t middle = begin + (end - begin) / 2U;
    std::nth_element(m_entries.begin() + begin, m_entries.begin() + middle, m_entries.begin() + end,
                     [axis](const Entry& l, const Entry& r) { return l.position[axis] < r.position[axis]; });
    build(begin, middle);
    const std::uint32_t right = build(middle, end);
    m_nodes[index].right = right;
    return index;
  }

  // Squared distance from a point to a node's bounds, minimum image if periodic.
  [[nodiscard]] double distance2(const Node& node, const std::array<double, 3>& at) const {
    double sum = 0.0;
    for (std::size_t a = 0; a < 3; ++a) {
      if (at[a] >= node.low[a] && at[a] <= node.high[a]) continue;
      double d = at[a] < node.low[a] ? node.low[a] - at[a] : at[a] - node.high[a];
      const double length = m_box.extent[a];
      if (m_box.periodic && length > 0.0) {
        d = std::min(d, at[a] < node.low[a] ? at[a] + length - node.high[a] : node.low[a] + length - at[a]);
        d = std::max(d, 0.0);
      }
      sum += d * d;
    }
    return sum;
  }

  physics::PeriodicBox m_box;
  double m_scale = 0.0;
  std::vector<Entry> m_entries;
  std::vector<Node> m_nodes;
};

}  // namespace cosmosim::workflows::internal
