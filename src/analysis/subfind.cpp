#include "cosmosim/analysis/subfind.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace cosmosim::analysis {
namespace {

using Vec3 = std::array<double, 3>;

// k-d tree for exact nearest neighbours of unwrapped positions.
class NeighborTree {
 public:
  NeighborTree(std::span<const Vec3> positions, std::vector<std::uint32_t> rows)
      : m_positions(positions), m_rows(std::move(rows)), m_axis(m_rows.size(), 0U) {
    build(0U, m_rows.size());
  }

  [[nodiscard]] std::size_t size() const { return m_rows.size(); }

  // The k nearest rows to `point` other than `excluded`, nearest first, as
  // (squared distance, row). Equal distances are ordered by row.
  void nearest(const Vec3& point, std::size_t k, std::uint32_t excluded,
               std::vector<std::pair<double, std::uint32_t>>& found) const {
    found.clear();
    if (k == 0U) return;
    search(0U, m_rows.size(), point, k, excluded, found);
    std::sort_heap(found.begin(), found.end());
  }

 private:
  void build(std::size_t begin, std::size_t end) {
    if (end - begin <= 1U) return;
    Vec3 low = m_positions[m_rows[begin]];
    Vec3 high = low;
    for (std::size_t i = begin; i < end; ++i) {
      for (std::size_t a = 0; a < 3; ++a) {
        low[a] = std::min(low[a], m_positions[m_rows[i]][a]);
        high[a] = std::max(high[a], m_positions[m_rows[i]][a]);
      }
    }
    std::uint8_t axis = 0U;
    for (std::uint8_t a = 1U; a < 3U; ++a) {
      if (high[a] - low[a] > high[axis] - low[axis]) axis = a;
    }
    const std::size_t middle = begin + (end - begin) / 2U;
    std::nth_element(m_rows.begin() + static_cast<std::ptrdiff_t>(begin),
                     m_rows.begin() + static_cast<std::ptrdiff_t>(middle),
                     m_rows.begin() + static_cast<std::ptrdiff_t>(end), [&](std::uint32_t l, std::uint32_t r) {
                       return m_positions[l][axis] < m_positions[r][axis] ||
                           (m_positions[l][axis] == m_positions[r][axis] && l < r);
                     });
    m_axis[middle] = axis;
    build(begin, middle);
    build(middle + 1U, end);
  }

  void search(std::size_t begin, std::size_t end, const Vec3& point, std::size_t k, std::uint32_t excluded,
              std::vector<std::pair<double, std::uint32_t>>& heap) const {
    if (begin >= end) return;
    const std::size_t middle = begin + (end - begin) / 2U;
    const std::uint32_t row = m_rows[middle];
    if (row != excluded) {
      double r2 = 0.0;
      for (std::size_t a = 0; a < 3; ++a) {
        const double d = point[a] - m_positions[row][a];
        r2 += d * d;
      }
      const std::pair<double, std::uint32_t> entry{r2, row};
      if (heap.size() < k) {
        heap.push_back(entry);
        std::push_heap(heap.begin(), heap.end());
      } else if (entry < heap.front()) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = entry;
        std::push_heap(heap.begin(), heap.end());
      }
    }
    const double offset = point[m_axis[middle]] - m_positions[row][m_axis[middle]];
    const bool left_first = offset <= 0.0;
    search(left_first ? begin : middle + 1U, left_first ? middle : end, point, k, excluded, heap);
    if (heap.size() < k || offset * offset <= heap.front().first) {
      search(left_first ? middle + 1U : begin, left_first ? end : middle, point, k, excluded, heap);
    }
  }

  std::span<const Vec3> m_positions;
  std::vector<std::uint32_t> m_rows;
  std::vector<std::uint8_t> m_axis;
};

// Cubic spline kernel with compact support h.
[[nodiscard]] double kernel(double r, double h) {
  const double q = r / h;
  const double norm = 8.0 / (std::numbers::pi * h * h * h);
  if (q < 0.5) return norm * (1.0 - 6.0 * q * q + 6.0 * q * q * q);
  if (q < 1.0) return norm * 2.0 * (1.0 - q) * (1.0 - q) * (1.0 - q);
  return 0.0;
}

// Positions unwrapped around the member with the smallest ID.
[[nodiscard]] std::vector<Vec3> unwrap(std::span<const SubfindMember> members, double box) {
  std::size_t anchor = 0;
  for (std::size_t i = 1; i < members.size(); ++i) {
    if (members[i].state.id < members[anchor].state.id) anchor = i;
  }
  std::vector<Vec3> positions(members.size());
  for (std::size_t i = 0; i < members.size(); ++i) {
    for (std::size_t a = 0; a < 3; ++a) {
      const double origin = members[anchor].state.position_comoving[a];
      double d = members[i].state.position_comoving[a] - origin;
      if (box > 0.0) d -= box * std::nearbyint(d / box);
      positions[i][a] = origin + d;
    }
  }
  return positions;
}

[[nodiscard]] std::vector<double> densityOf(std::span<const SubfindMember> members, std::span<const Vec3> positions,
                                            const SubfindConfig& config) {
  std::vector<double> density(members.size(), 0.0);
  std::vector<std::pair<double, std::uint32_t>> found;
  for (std::size_t population = 0; population < 3U; ++population) {
    std::vector<std::uint32_t> rows;
    for (std::uint32_t i = 0; i < members.size(); ++i) {
      const auto species = static_cast<std::size_t>(members[i].species);
      if (std::min<std::size_t>(species, 2U) == population) rows.push_back(i);
    }
    if (rows.empty()) continue;
    const NeighborTree tree(positions, std::move(rows));
    for (std::size_t i = 0; i < members.size(); ++i) {
      tree.nearest(positions[i], config.density_neighbors, static_cast<std::uint32_t>(members.size()), found);
      // The softening is the smallest smoothing length, so coincident members stay finite.
      const double h = std::max(std::sqrt(found.back().first), members[i].state.softening_comoving);
      for (const auto& [r2, row] : found) density[i] += members[row].state.mass_code * kernel(std::sqrt(r2), h);
    }
  }
  return density;
}

// Candidates of the excursion set, in the order their saddle points are met
// (falling density). Candidates are nested or disjoint.
[[nodiscard]] std::vector<std::vector<std::uint32_t>> findCandidates(std::span<const SubfindMember> members,
                                                                     std::span<const Vec3> positions,
                                                                     std::span<const double> density,
                                                                     const SubfindConfig& config) {
  const std::size_t n = members.size();
  std::vector<std::uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0U);
  std::sort(order.begin(), order.end(), [&](std::uint32_t l, std::uint32_t r) {
    return density[l] > density[r] || (density[l] == density[r] && members[l].state.id < members[r].state.id);
  });
  std::vector<std::uint32_t> rows(n);
  std::iota(rows.begin(), rows.end(), 0U);
  const NeighborTree tree(positions, std::move(rows));

  constexpr std::size_t none = static_cast<std::size_t>(-1);
  std::vector<std::size_t> group_of(n, none);
  std::vector<std::vector<std::uint32_t>> groups;
  std::vector<std::vector<std::uint32_t>> candidates;
  const std::size_t minimum = config.unbinding.min_bound_count;
  std::vector<std::pair<double, std::uint32_t>> found;
  std::vector<std::size_t> touched;
  for (const std::uint32_t i : order) {
    tree.nearest(positions[i], config.saddle_neighbors, i, found);
    touched.clear();
    std::size_t links = 0;
    for (const auto& [r2, row] : found) {
      if (group_of[row] == none) continue;  // less dense: not yet added
      if (std::find(touched.begin(), touched.end(), group_of[row]) == touched.end()) touched.push_back(group_of[row]);
      if (++links == config.saddle_links) break;
    }
    if (touched.empty()) {
      group_of[i] = groups.size();
      groups.push_back({i});
      continue;
    }
    // A saddle point if several groups meet: the largest carries on, each
    // smaller branch is a candidate.
    std::stable_sort(touched.begin(), touched.end(),
                     [&](std::size_t l, std::size_t r) { return groups[l].size() > groups[r].size(); });
    const std::size_t target = touched.front();
    for (std::size_t b = 1; b < touched.size(); ++b) {
      std::vector<std::uint32_t>& branch = groups[touched[b]];
      if (branch.size() >= minimum) candidates.push_back(branch);
      for (const std::uint32_t row : branch) group_of[row] = target;
      groups[target].insert(groups[target].end(), branch.begin(), branch.end());
      branch.clear();
    }
    group_of[i] = target;
    groups[target].push_back(i);
  }
  // Parts never joined through the neighbour lists: all but the largest are
  // candidates of their own.
  std::size_t largest = 0;
  for (std::size_t g = 1; g < groups.size(); ++g) {
    if (groups[g].size() > groups[largest].size()) largest = g;
  }
  for (std::size_t g = 0; g < groups.size(); ++g) {
    if (g != largest && groups[g].size() >= minimum) candidates.push_back(groups[g]);
  }
  return candidates;
}

[[nodiscard]] std::vector<std::uint32_t> unbindRows(std::span<const SubfindMember> members,
                                                    std::span<const std::uint32_t> rows,
                                                    const UnbindingConfig& config, UnbindingResult* out = nullptr) {
  std::vector<UnbindingMember> input;
  input.reserve(rows.size());
  for (const std::uint32_t row : rows) input.push_back(members[row].state);
  UnbindingResult result = unbindCandidate(input, config);
  std::vector<std::uint32_t> bound;
  bound.reserve(result.bound_indices.size());
  for (const std::uint32_t index : result.bound_indices) bound.push_back(rows[index]);
  if (out != nullptr) *out = std::move(result);
  return bound;
}

}  // namespace

std::vector<double> subfindDensity(std::span<const SubfindMember> members, const SubfindConfig& config) {
  if (config.density_neighbors == 0U) throw std::invalid_argument("SUBFIND needs density neighbours");
  if (members.empty()) return {};
  const std::vector<Vec3> positions = unwrap(members, config.unbinding.box_size_comoving);
  return densityOf(members, positions, config);
}

SubfindResult findSubhalos(std::span<const SubfindMember> members, const SubfindConfig& config) {
  if (config.density_neighbors == 0U || config.saddle_links == 0U || config.saddle_neighbors < config.saddle_links ||
      config.unbinding.min_bound_count < 2U) {
    throw std::invalid_argument("SUBFIND configuration is invalid");
  }
  SubfindResult result;
  result.subhalo_of_member.assign(members.size(), k_no_subhalo);
  if (members.empty()) return result;

  // Work in ID order, so that nothing depends on the order of the input.
  std::vector<std::uint32_t> input_row(members.size());
  std::iota(input_row.begin(), input_row.end(), 0U);
  std::sort(input_row.begin(), input_row.end(), [&](std::uint32_t l, std::uint32_t r) {
    return members[l].state.id < members[r].state.id;
  });
  std::vector<SubfindMember> sorted;
  sorted.reserve(members.size());
  for (const std::uint32_t row : input_row) sorted.push_back(members[row]);
  for (std::size_t i = 1; i < sorted.size(); ++i) {
    if (sorted[i].state.id == sorted[i - 1U].state.id) {
      throw std::invalid_argument("SUBFIND group holds a duplicate member ID");
    }
  }

  const std::vector<Vec3> positions = unwrap(sorted, config.unbinding.box_size_comoving);
  const std::vector<double> density = densityOf(sorted, positions, config);
  const std::vector<std::vector<std::uint32_t>> candidates = findCandidates(sorted, positions, density, config);
  result.candidate_count = candidates.size();

  // Low-density saddles first, so a nested candidate claims its members after
  // the one that holds it.
  constexpr std::size_t none = static_cast<std::size_t>(-1);
  std::vector<std::size_t> label(sorted.size(), none);
  for (std::size_t c = candidates.size(); c-- > 0;) {
    for (const std::uint32_t row : unbindRows(sorted, candidates[c], config.unbinding)) label[row] = c;
  }
  // The disjoint sets are checked once more.
  std::vector<std::vector<std::uint32_t>> owned(candidates.size());
  for (std::uint32_t row = 0; row < sorted.size(); ++row) {
    if (label[row] != none) owned[label[row]].push_back(row);
  }
  struct Found {
    std::size_t candidate = static_cast<std::size_t>(-1);  // none: the main subhalo
    std::vector<std::uint32_t> rows;
    UnbindingResult state;
  };
  std::vector<Found> subs;
  std::vector<std::uint8_t> taken(sorted.size(), 0U);
  for (std::size_t c = 0; c < candidates.size(); ++c) {
    Found found{.candidate = c, .rows = {}, .state = {}};
    found.rows = unbindRows(sorted, owned[c], config.unbinding, &found.state);
    if (found.rows.empty()) continue;
    for (const std::uint32_t row : found.rows) taken[row] = 1U;
    subs.push_back(std::move(found));
  }
  // Everything left is offered to the main subhalo.
  std::vector<std::uint32_t> rest;
  for (std::uint32_t row = 0; row < sorted.size(); ++row) {
    if (taken[row] == 0U) rest.push_back(row);
  }
  Found main;
  main.rows = unbindRows(sorted, rest, config.unbinding, &main.state);
  const bool has_main = !main.rows.empty();

  std::sort(subs.begin(), subs.end(), [&](const Found& l, const Found& r) {
    if (l.rows.size() != r.rows.size()) return l.rows.size() > r.rows.size();
    return *std::min_element(l.rows.begin(), l.rows.end()) < *std::min_element(r.rows.begin(), r.rows.end());
  });
  if (has_main) subs.insert(subs.begin(), std::move(main));

  // The parent is the smallest surviving candidate that holds this one.
  std::vector<std::vector<std::uint32_t>> holds(subs.size());
  for (std::size_t s = 0; s < subs.size(); ++s) {
    if (subs[s].candidate == none) continue;
    holds[s] = candidates[subs[s].candidate];
    std::sort(holds[s].begin(), holds[s].end());
  }
  result.subhalos.resize(subs.size());
  for (std::size_t s = 0; s < subs.size(); ++s) {
    Subhalo& out = result.subhalos[s];
    if (subs[s].candidate != none) {
      const std::vector<std::uint32_t>& mine = candidates[subs[s].candidate];
      std::size_t parent = has_main ? 0U : k_no_subhalo;
      std::size_t parent_size = static_cast<std::size_t>(-1);
      for (std::size_t other = 0; other < subs.size(); ++other) {
        if (other == s || subs[other].candidate == none) continue;
        const std::size_t other_size = candidates[subs[other].candidate].size();
        if (other_size > mine.size() && other_size < parent_size && std::binary_search(holds[other].begin(), holds[other].end(), mine.front())) {
          parent = other;
          parent_size = other_size;
        }
      }
      out.parent = parent;
    }
    out.centre_comoving = subs[s].state.centre_comoving;
    out.velocity_peculiar = subs[s].state.velocity_peculiar;
    out.bound_mass_code = subs[s].state.bound_mass_code;
    for (const std::uint32_t row : subs[s].rows) {
      out.members.push_back(input_row[row]);
      out.mass_by_species_code[static_cast<std::size_t>(sorted[row].species)] += sorted[row].state.mass_code;
      result.subhalo_of_member[input_row[row]] = s;
    }
  }
  for (Subhalo& sub : result.subhalos) {
    std::size_t up = sub.parent;
    while (up != k_no_subhalo) {
      ++sub.depth;
      up = result.subhalos[up].parent;
    }
  }
  return result;
}

}  // namespace cosmosim::analysis
