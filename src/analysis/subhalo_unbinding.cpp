#include "cosmosim/analysis/subhalo_unbinding.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cosmosim::analysis {
namespace {

using Vec3 = std::array<double, 3>;

[[nodiscard]] double minimumImage(double delta, double box) {
  return box > 0.0 ? delta - box * std::nearbyint(delta / box) : delta;
}

// Octree over unwrapped positions. A node either splits into up to eight
// children or is a leaf holding a few members.
class PotentialTree {
 public:
  PotentialTree(std::span<const Vec3> positions, std::span<const double> mass, std::span<const double> softening)
      : m_positions(positions), m_mass(mass), m_softening(softening), m_order(positions.size()) {
    std::iota(m_order.begin(), m_order.end(), 0U);
    Vec3 low = positions.front();
    Vec3 high = positions.front();
    for (const Vec3& p : positions) {
      for (std::size_t k = 0; k < 3; ++k) {
        low[k] = std::min(low[k], p[k]);
        high[k] = std::max(high[k], p[k]);
      }
    }
    double half = 0.0;
    Vec3 centre{};
    for (std::size_t k = 0; k < 3; ++k) {
      centre[k] = 0.5 * (low[k] + high[k]);
      half = std::max(half, 0.5 * (high[k] - low[k]));
    }
    build(0U, static_cast<std::uint32_t>(positions.size()), centre, half, 0U);
  }

  // sum_j m_j / sqrt(r^2 + eps^2) over all members except `target`.
  [[nodiscard]] double inverseDistanceSum(std::uint32_t target, double opening_angle) const {
    return walk(0U, target, opening_angle);
  }

 private:
  static constexpr std::uint32_t k_leaf_size = 8U;
  static constexpr std::uint32_t k_max_depth = 48U;  // coincident members end here

  struct Node {
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
    Vec3 centre{};
    Vec3 centre_of_mass{};
    double half = 0.0;
    double mass = 0.0;
    double softening_max = 0.0;
    std::array<std::int64_t, 8> child{-1, -1, -1, -1, -1, -1, -1, -1};
    bool leaf = true;
  };

  std::size_t build(std::uint32_t begin, std::uint32_t end, const Vec3& centre, double half, std::uint32_t depth) {
    const std::size_t index = m_nodes.size();
    m_nodes.push_back(Node{.begin = begin, .end = end, .centre = centre, .half = half});
    Node node = m_nodes[index];
    for (std::uint32_t i = begin; i < end; ++i) {
      const std::uint32_t p = m_order[i];
      node.mass += m_mass[p];
      node.softening_max = std::max(node.softening_max, m_softening[p]);
      for (std::size_t k = 0; k < 3; ++k) node.centre_of_mass[k] += m_mass[p] * m_positions[p][k];
    }
    for (double& value : node.centre_of_mass) value /= node.mass;
    if (end - begin > k_leaf_size && depth < k_max_depth && half > 0.0) {
      node.leaf = false;
      // Partition the range into octants: x, then y, then z.
      std::array<std::uint32_t, 9> bounds{};
      bounds[0] = begin;
      bounds[8] = end;
      const auto split = [&](std::uint32_t first, std::uint32_t last, std::size_t axis) {
        const auto middle = std::stable_partition(
            m_order.begin() + first, m_order.begin() + last,
            [&](std::uint32_t p) { return m_positions[p][axis] < centre[axis]; });
        return static_cast<std::uint32_t>(middle - m_order.begin());
      };
      bounds[4] = split(bounds[0], bounds[8], 0U);
      bounds[2] = split(bounds[0], bounds[4], 1U);
      bounds[6] = split(bounds[4], bounds[8], 1U);
      for (std::size_t octant = 0; octant < 8U; octant += 2U) {
        bounds[octant + 1U] = split(bounds[octant], bounds[octant + 2U], 2U);
      }
      for (std::size_t octant = 0; octant < 8U; ++octant) {
        if (bounds[octant] == bounds[octant + 1U]) continue;
        const Vec3 child_centre{centre[0] + ((octant & 4U) != 0U ? 0.5 : -0.5) * half,
                                centre[1] + ((octant & 2U) != 0U ? 0.5 : -0.5) * half,
                                centre[2] + ((octant & 1U) != 0U ? 0.5 : -0.5) * half};
        node.child[octant] = static_cast<std::int64_t>(
            build(bounds[octant], bounds[octant + 1U], child_centre, 0.5 * half, depth + 1U));
      }
    }
    m_nodes[index] = node;
    return index;
  }

  [[nodiscard]] double pairTerm(std::uint32_t target, const Vec3& source, double mass, double softening) const {
    double r2 = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
      const double d = m_positions[target][k] - source[k];
      r2 += d * d;
    }
    const double eps = std::max(m_softening[target], softening);
    return mass / std::sqrt(r2 + eps * eps);
  }

  [[nodiscard]] double walk(std::size_t index, std::uint32_t target, double opening_angle) const {
    const Node& node = m_nodes[index];
    bool inside = true;
    double distance2 = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
      inside = inside && std::abs(m_positions[target][k] - node.centre[k]) <= node.half;
      const double d = m_positions[target][k] - node.centre_of_mass[k];
      distance2 += d * d;
    }
    const double size = 2.0 * node.half;
    if (!inside && size * size < opening_angle * opening_angle * distance2) {
      return pairTerm(target, node.centre_of_mass, node.mass, node.softening_max);
    }
    double sum = 0.0;
    if (node.leaf) {
      for (std::uint32_t i = node.begin; i < node.end; ++i) {
        const std::uint32_t p = m_order[i];
        if (p != target) sum += pairTerm(target, m_positions[p], m_mass[p], m_softening[p]);
      }
      return sum;
    }
    for (const std::int64_t child : node.child) {
      if (child >= 0) sum += walk(static_cast<std::size_t>(child), target, opening_angle);
    }
    return sum;
  }

  std::span<const Vec3> m_positions;
  std::span<const double> m_mass;
  std::span<const double> m_softening;
  std::vector<std::uint32_t> m_order;
  std::vector<Node> m_nodes;
};

void validate(std::span<const UnbindingMember> members, const UnbindingConfig& config) {
  if (!(config.gravitational_constant_code > 0.0) || !(config.scale_factor > 0.0) ||
      !std::isfinite(config.hubble_rate_code) || !(config.box_size_comoving >= 0.0) ||
      !(config.max_removed_fraction_per_pass > 0.0 && config.max_removed_fraction_per_pass <= 1.0) ||
      !(config.tree_opening_angle > 0.0)) {
    throw std::invalid_argument("unbinding configuration is invalid");
  }
  if (members.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("unbinding candidate exceeds the uint32 index range");
  }
  for (const UnbindingMember& m : members) {
    bool finite = std::isfinite(m.mass_code) && std::isfinite(m.thermal_energy_specific_code) &&
        std::isfinite(m.softening_comoving);
    for (std::size_t k = 0; k < 3; ++k) {
      finite = finite && std::isfinite(m.position_comoving[k]) && std::isfinite(m.velocity_peculiar[k]);
    }
    if (!finite || !(m.mass_code > 0.0) || m.thermal_energy_specific_code < 0.0 || !(m.softening_comoving > 0.0)) {
      throw std::invalid_argument("unbinding member needs finite state, positive mass and positive softening");
    }
  }
}

// Positions of the listed members unwrapped around the first of them.
[[nodiscard]] std::vector<Vec3> unwrappedPositions(std::span<const UnbindingMember> members,
                                                   std::span<const std::uint32_t> rows, double box) {
  std::vector<Vec3> positions(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    for (std::size_t k = 0; k < 3; ++k) {
      const double anchor = members[rows.front()].position_comoving[k];
      positions[i][k] = anchor + minimumImage(members[rows[i]].position_comoving[k] - anchor, box);
    }
  }
  return positions;
}

[[nodiscard]] std::vector<double> potentialOfRows(std::span<const UnbindingMember> members,
                                                  std::span<const std::uint32_t> rows,
                                                  std::span<const Vec3> positions,
                                                  const UnbindingConfig& config) {
  const std::size_t n = rows.size();
  std::vector<double> sum(n, 0.0);
  if (n <= config.direct_sum_limit) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1U; j < n; ++j) {
        double r2 = 0.0;
        for (std::size_t k = 0; k < 3; ++k) {
          const double d = positions[i][k] - positions[j][k];
          r2 += d * d;
        }
        const double eps = std::max(members[rows[i]].softening_comoving, members[rows[j]].softening_comoving);
        const double inverse = 1.0 / std::sqrt(r2 + eps * eps);
        sum[i] += members[rows[j]].mass_code * inverse;
        sum[j] += members[rows[i]].mass_code * inverse;
      }
    }
  } else {
    std::vector<double> mass(n);
    std::vector<double> softening(n);
    for (std::size_t i = 0; i < n; ++i) {
      mass[i] = members[rows[i]].mass_code;
      softening[i] = members[rows[i]].softening_comoving;
    }
    const PotentialTree tree(positions, mass, softening);
    for (std::size_t i = 0; i < n; ++i) {
      sum[i] = tree.inverseDistanceSum(static_cast<std::uint32_t>(i), config.tree_opening_angle);
    }
  }
  const double factor = -config.gravitational_constant_code / config.scale_factor;
  for (double& value : sum) value *= factor;
  return sum;
}

}  // namespace

std::vector<double> softenedPotential(std::span<const UnbindingMember> members, const UnbindingConfig& config) {
  validate(members, config);
  if (members.empty()) return {};
  std::vector<std::uint32_t> rows(members.size());
  std::iota(rows.begin(), rows.end(), 0U);
  const std::vector<Vec3> positions = unwrappedPositions(members, rows, config.box_size_comoving);
  return potentialOfRows(members, rows, positions, config);
}

UnbindingResult unbindCandidate(std::span<const UnbindingMember> members, const UnbindingConfig& config) {
  validate(members, config);
  UnbindingResult result;
  std::vector<std::uint32_t> rows(members.size());
  std::iota(rows.begin(), rows.end(), 0U);
  // Canonical order, so every sum is the same for any input order.
  std::sort(rows.begin(), rows.end(),
            [&](std::uint32_t a, std::uint32_t b) { return members[a].id < members[b].id; });
  for (std::size_t i = 1; i < rows.size(); ++i) {
    if (members[rows[i]].id == members[rows[i - 1U]].id) {
      throw std::invalid_argument("unbinding candidate holds a duplicate member ID");
    }
  }
  const std::size_t minimum = std::max<std::size_t>(config.min_bound_count, 1U);
  while (rows.size() >= minimum) {
    ++result.passes;
    const std::vector<Vec3> positions = unwrappedPositions(members, rows, config.box_size_comoving);
    const std::vector<double> potential = potentialOfRows(members, rows, positions, config);
    const std::size_t centre = static_cast<std::size_t>(
        std::min_element(potential.begin(), potential.end()) - potential.begin());
    Vec3 velocity{};
    double mass = 0.0;
    for (const std::uint32_t row : rows) {
      mass += members[row].mass_code;
      for (std::size_t k = 0; k < 3; ++k) velocity[k] += members[row].mass_code * members[row].velocity_peculiar[k];
    }
    for (double& value : velocity) value /= mass;

    std::vector<double> energy(rows.size());
    std::vector<std::size_t> unbound;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const UnbindingMember& m = members[rows[i]];
      double speed2 = 0.0;
      for (std::size_t k = 0; k < 3; ++k) {
        const double v = m.velocity_peculiar[k] - velocity[k] +
            config.hubble_rate_code * config.scale_factor * (positions[i][k] - positions[centre][k]);
        speed2 += v * v;
      }
      energy[i] = 0.5 * speed2 + m.thermal_energy_specific_code + potential[i];
      if (energy[i] > 0.0) unbound.push_back(i);
    }

    if (unbound.empty()) {
      std::vector<std::size_t> by_energy(rows.size());
      std::iota(by_energy.begin(), by_energy.end(), 0U);
      std::stable_sort(by_energy.begin(), by_energy.end(),
                       [&](std::size_t a, std::size_t b) { return energy[a] < energy[b]; });
      for (const std::size_t i : by_energy) {
        result.bound_indices.push_back(rows[i]);
        result.bound_energy_specific_code.push_back(energy[i]);
      }
      result.centre_comoving = members[rows[centre]].position_comoving;
      result.velocity_peculiar = velocity;
      result.bound_mass_code = mass;
      return result;
    }

    std::stable_sort(unbound.begin(), unbound.end(),
                     [&](std::size_t a, std::size_t b) { return energy[a] > energy[b]; });
    const std::size_t removed = std::max<std::size_t>(
        1U, static_cast<std::size_t>(config.max_removed_fraction_per_pass * static_cast<double>(unbound.size())));
    std::vector<std::uint8_t> keep(rows.size(), 1U);
    for (std::size_t i = 0; i < removed; ++i) keep[unbound[i]] = 0U;
    std::size_t next = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (keep[i] != 0U) rows[next++] = rows[i];
    }
    rows.resize(next);
  }
  return result;
}

}  // namespace cosmosim::analysis
