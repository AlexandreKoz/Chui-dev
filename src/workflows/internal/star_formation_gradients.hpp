#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::workflows::internal {

// ---------------------------------------------------------------------------
// CHUI Part 2 audit repair (supplementary risk "star-formation boundary
// gradients"). The former per-patch derivative assumed dense storage order
// equalled patch-local order and, at patch edges, silently used one-sided
// in-patch differences even when a same-level neighbour patch, a periodic
// image or a coarser cell existed.
//
// This index locates the true face neighbour of any local gas cell by
// GEOMETRY: every local leaf cell is keyed by (level, integer lattice
// coordinates of its centre at that level's cell width). The neighbour
// along +-axis is searched at the same level, then at the next coarser level
// (coarse/fine interface), then (Stabilization II, WP03) as the complete
// 2x2x2 block of next-FINER cells covering the same-level neighbour volume:
// its value is the volume average of those eight equal-volume cells, located
// at their common centre (the same-level neighbour centre). Without this a
// coarse leaf bordering a refined region never had a neighbour there and was
// permanently ineligible. An incomplete finer block (deeper refinement, a
// remote block not imported) stays MISSING (NaN). Periodic modes wrap the query point into the box.
// Differences use the actual centre separation, so unequal spacings across
// coarse/fine interfaces are handled. Outcomes per side:
//   found                -> used;
//   outside a physical (open/reflective) boundary -> one-sided difference;
//   missing otherwise (remote rank / unsupported topology) -> the gradient is
//   reported UNAVAILABLE (NaN); it is never treated as zero.
// Memory: one sorted (key,row) vector of 24 B per local cell per stage.
// ---------------------------------------------------------------------------
class StarFormationNeighborIndex {
 public:
  struct Entry {
    std::uint64_t key = 0;
    std::uint32_t row = 0;
    std::uint32_t level = 0;
  };

  // `box_origin`/`box_extent` bound the domain. Periodic: the box is
  // [0, L) (periodic AMR convention) and box_origin must be zero.
  // Non-periodic (Stabilization II, WP03): the physical walls are the faces of
  // the PROVEN AMR leaf-tiling bounding box (amr_geometry_coverage.hpp: the
  // only legal non-periodic walls), not [0, configured box): a query beyond a
  // wall of a domain smaller than the configured box is a physical boundary
  // (one-sided difference), never a missing neighbour (NaN, ineligible).
  StarFormationNeighborIndex(const core::SimulationState& state, bool periodic, std::array<double, 3> box_extent,
                             std::span<const std::uint8_t> leaf_mask,
                             std::array<double, 3> box_origin = {0.0, 0.0, 0.0})
      : m_state(state), m_periodic(periodic), m_box(box_extent), m_origin(box_origin) {
    if (periodic && (box_origin[0] != 0.0 || box_origin[1] != 0.0 || box_origin[2] != 0.0)) {
      throw std::invalid_argument("StarFormationNeighborIndex: periodic boxes are anchored at the origin");
    }
    m_entries.reserve(state.cells.size());
    for (std::uint32_t row = 0; row < state.cells.size(); ++row) {
      if (!leaf_mask.empty() && (row >= leaf_mask.size() || leaf_mask[row] == 0U)) continue;
      const auto width = cellWidth(row);
      if (!(width[0] > 0.0)) continue;
      const std::uint32_t level = levelOf(row);
      const std::array<double, 3> center{state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
                                         state.cells.center_z_comoving[row]};
      m_entries.push_back(Entry{latticeKey(level, center, width), row, level});
      m_width_by_level_x.resize(std::max<std::size_t>(m_width_by_level_x.size(), level + 1U), 0.0);
      m_width_by_level_x[level] = width[0];
      m_width_by_level_y.resize(m_width_by_level_x.size(), 0.0);
      m_width_by_level_z.resize(m_width_by_level_x.size(), 0.0);
      m_width_by_level_y[level] = width[1];
      m_width_by_level_z[level] = width[2];
    }
    std::sort(m_entries.begin(), m_entries.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key || (a.key == b.key && a.row < b.row); });
  }

  // CHUI Part 3: remote (other-rank) leaf cells adjacent to local patches,
  // imported from the directed AMR boundary exchange at the step-start state.
  // With them, a neighbour on another rank is FOUND (not NaN), so gradients
  // and stochastic birth decisions do not depend on the decomposition.
  struct RemoteCell {
    std::array<double, 3> center{};
    std::array<double, 3> width{};
    std::uint32_t level = 0;
    std::array<double, 3> velocity{};
  };
  void addRemoteCells(std::vector<RemoteCell> cells) {
    m_remote = std::move(cells);
    const std::uint32_t base = static_cast<std::uint32_t>(m_state.cells.size());
    for (std::uint32_t i = 0; i < m_remote.size(); ++i) {
      const RemoteCell& cell = m_remote[i];
      if (!(cell.width[0] > 0.0)) continue;
      m_entries.push_back(Entry{latticeKey(cell.level, cell.center, cell.width), base + i, cell.level});
      m_width_by_level_x.resize(std::max<std::size_t>(m_width_by_level_x.size(), cell.level + 1U), 0.0);
      m_width_by_level_y.resize(m_width_by_level_x.size(), 0.0);
      m_width_by_level_z.resize(m_width_by_level_x.size(), 0.0);
      m_width_by_level_x[cell.level] = cell.width[0];
      m_width_by_level_y[cell.level] = cell.width[1];
      m_width_by_level_z[cell.level] = cell.width[2];
    }
    std::sort(m_entries.begin(), m_entries.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key || (a.key == b.key && a.row < b.row); });
  }
  [[nodiscard]] std::size_t remoteCellCount() const noexcept { return m_remote.size(); }

  struct Gradient {
    std::array<std::array<double, 3>, 3> velocity{};
    bool valid = false;
    bool used_coarser_neighbor = false;
    bool used_finer_neighbor = false;
    bool used_one_sided = false;
  };

  // Velocity gradient (physical spacing = comoving * length_to_physical).
  [[nodiscard]] Gradient velocityGradient(std::uint32_t row, double length_to_physical) const {
    Gradient g;
    const auto width = cellWidth(row);
    if (!(width[0] > 0.0)) return g;
    const std::array<std::span<const double>, 3> v{m_state.gas_cells.velocity_x_peculiar,
                                                   m_state.gas_cells.velocity_y_peculiar,
                                                   m_state.gas_cells.velocity_z_peculiar};
    const std::array<double, 3> center{m_state.cells.center_x_comoving[row], m_state.cells.center_y_comoving[row],
                                       m_state.cells.center_z_comoving[row]};
    const std::uint32_t level = levelOf(row);
    for (int axis = 0; axis < 3; ++axis) {
      double x_minus = 0.0, x_plus = 0.0;
      // r_* only flags "neighbour found" (0) vs missing; values live in u_*.
      std::uint32_t r_minus = core::kInvalidGasCellRow, r_plus = core::kInvalidGasCellRow;
      std::array<double, 3> u_minus{}, u_plus{};
      bool minus_physical = false, plus_physical = false;
      for (int side = -1; side <= 1; side += 2) {
        std::array<double, 3> query = center;
        query[axis] += side * width[axis];
        bool outside_physical = false;
        if (!wrapOrFlag(query, axis, outside_physical)) {
          (side < 0 ? minus_physical : plus_physical) = outside_physical;
          continue;
        }
        bool coarser = false;
        std::array<double, 3> nb_velocity{};
        double nb_coordinate = 0.0;
        const std::uint32_t nb = find(query, level, coarser);
        if (nb != core::kInvalidGasCellRow) {
          g.used_coarser_neighbor = g.used_coarser_neighbor || coarser;
          for (int c = 0; c < 3; ++c) nb_velocity[static_cast<std::size_t>(c)] = velocityOf(nb, c, v);
          nb_coordinate = coordinate(nb, axis);
        } else if (finerBlockAverage(query, level, width, v, nb_velocity)) {
          g.used_finer_neighbor = true;
          nb_coordinate = query[axis];
        } else {
          continue;
        }
        // Separation along the axis with the periodic minimum image.
        double dxc = nb_coordinate - center[axis];
        if (m_periodic && m_box[axis] > 0.0) {
          dxc -= m_box[axis] * std::round(dxc / m_box[axis]);
          // Two cells across the box: the one neighbour is exactly half a box
          // away through both faces, where the minimum image is ambiguous.
          // The neighbour lies on the side of the face it was found through.
          if (side * dxc < 0.0) dxc += side * m_box[axis];
        }
        if (side < 0) { r_minus = 0U; u_minus = nb_velocity; x_minus = dxc; }
        else { r_plus = 0U; u_plus = nb_velocity; x_plus = dxc; }
      }
      for (int c = 0; c < 3; ++c) {
        const auto cc = static_cast<std::size_t>(c);
        double derivative = std::numeric_limits<double>::quiet_NaN();
        const double f0 = v[cc][row];
        if (r_minus != core::kInvalidGasCellRow && r_plus != core::kInvalidGasCellRow && x_plus > x_minus) {
          derivative = (u_plus[cc] - u_minus[cc]) / ((x_plus - x_minus) * length_to_physical);
        } else if (r_plus != core::kInvalidGasCellRow && minus_physical && x_plus > 0.0) {
          derivative = (u_plus[cc] - f0) / (x_plus * length_to_physical);
          g.used_one_sided = true;
        } else if (r_minus != core::kInvalidGasCellRow && plus_physical && x_minus < 0.0) {
          // Backward difference (f(x0) - f(x0 + x_minus)) / (0 - x_minus):
          // x_minus < 0 is the signed offset of the lower neighbour. The
          // former division by x_minus itself flipped the sign of every
          // upper-wall gradient (Stabilization II, WP03: a mirror-symmetric
          // converging flow was diverging at its upper wall only).
          derivative = (f0 - u_minus[cc]) / (-x_minus * length_to_physical);
          g.used_one_sided = true;
        } else if (axisCollapsed(axis) || (minus_physical && plus_physical)) {
          // Genuinely lower-dimensional domain along this axis (a single
          // periodic cell, or both faces on physical boundaries): no
          // resolvable gradient. A MISSING neighbour that is not a physical
          // boundary never reaches this branch (stays NaN).
          derivative = 0.0;
        }
        g.velocity[c][axis] = derivative;
      }
    }
    g.valid = true;
    for (const auto& row_g : g.velocity) {
      for (const double d : row_g) g.valid = g.valid && std::isfinite(d);
    }
    return g;
  }

  [[nodiscard]] std::size_t entryBytes() const noexcept { return m_entries.capacity() * sizeof(Entry); }

 private:
  [[nodiscard]] std::array<double, 3> cellWidth(std::uint32_t row) const {
    if (row >= m_state.cells.patch_index.size()) return {0.0, 0.0, 0.0};
    const std::uint32_t p = m_state.cells.patch_index[row];
    if (p >= m_state.patches.size()) return {0.0, 0.0, 0.0};
    const auto& patches = m_state.patches;
    if (patches.cell_dim_x[p] == 0U || patches.cell_dim_y[p] == 0U || patches.cell_dim_z[p] == 0U) return {0.0, 0.0, 0.0};
    return {patches.extent_x_comoving[p] / patches.cell_dim_x[p], patches.extent_y_comoving[p] / patches.cell_dim_y[p],
            patches.extent_z_comoving[p] / patches.cell_dim_z[p]};
  }
  [[nodiscard]] std::uint32_t levelOf(std::uint32_t row) const {
    const std::uint32_t p = m_state.cells.patch_index[row];
    return p < m_state.patches.size() ? static_cast<std::uint32_t>(std::max(m_state.patches.level[p], 0)) : 0U;
  }
  [[nodiscard]] double velocityOf(std::uint32_t row, int c, const std::array<std::span<const double>, 3>& v) const {
    if (row >= m_state.cells.size()) return m_remote.at(row - m_state.cells.size()).velocity[static_cast<std::size_t>(c)];
    return v[static_cast<std::size_t>(c)][row];
  }
  [[nodiscard]] double coordinate(std::uint32_t row, int axis) const {
    if (row >= m_state.cells.size()) return m_remote.at(row - m_state.cells.size()).center[static_cast<std::size_t>(axis)];
    return axis == 0 ? m_state.cells.center_x_comoving[row]
                     : (axis == 1 ? m_state.cells.center_y_comoving[row] : m_state.cells.center_z_comoving[row]);
  }
  [[nodiscard]] bool axisCollapsed(int axis) const {
    // A periodic box axis covered by a single cell at level 0 has no gradient.
    return m_periodic && axis < 3 && !m_width_by_level_x.empty() &&
        std::abs((axis == 0 ? m_width_by_level_x[0] : axis == 1 ? m_width_by_level_y[0] : m_width_by_level_z[0]) -
                 m_box[axis]) <= 1.0e-12 * m_box[axis];
  }
  // Periodic: wrap into [0, L). Non-periodic: false when the query is
  // outside the box (physical boundary) — flagged so one-sided is legal.
  [[nodiscard]] bool wrapOrFlag(std::array<double, 3>& q, int axis, bool& outside_physical) const {
    if (m_box[axis] <= 0.0) return true;
    if (m_periodic) {
      q[axis] -= m_box[axis] * std::floor(q[axis] / m_box[axis]);
      return true;
    }
    if (q[axis] < m_origin[axis] || q[axis] >= m_origin[axis] + m_box[axis]) {
      outside_physical = true;
      return false;
    }
    return true;
  }
  [[nodiscard]] static std::uint64_t pack(std::uint32_t level, std::int64_t i, std::int64_t j, std::int64_t k) {
    const auto u = [](std::int64_t x) { return static_cast<std::uint64_t>(x + (1LL << 19)) & 0xFFFFFULL; };
    return (static_cast<std::uint64_t>(level & 0xFU) << 60U) | (u(i) << 40U) | (u(j) << 20U) | u(k);
  }
  [[nodiscard]] std::uint64_t latticeKey(std::uint32_t level, const std::array<double, 3>& p,
                                         const std::array<double, 3>& w) const {
    return pack(level, static_cast<std::int64_t>(std::floor(p[0] / w[0])),
                static_cast<std::int64_t>(std::floor(p[1] / w[1])), static_cast<std::int64_t>(std::floor(p[2] / w[2])));
  }
  [[nodiscard]] std::uint32_t lookup(std::uint64_t key) const {
    const auto it = std::lower_bound(m_entries.begin(), m_entries.end(), key,
                                     [](const Entry& e, std::uint64_t k) { return e.key < k; });
    return (it != m_entries.end() && it->key == key) ? it->row : core::kInvalidGasCellRow;
  }
  [[nodiscard]] std::uint32_t find(const std::array<double, 3>& q, std::uint32_t level, bool& coarser) const {
    coarser = false;
    for (std::int64_t lv = level; lv >= 0 && lv + 2 > static_cast<std::int64_t>(level); --lv) {
      const std::size_t l = static_cast<std::size_t>(lv);
      if (l >= m_width_by_level_x.size() || !(m_width_by_level_x[l] > 0.0)) continue;
      const std::array<double, 3> w{m_width_by_level_x[l], m_width_by_level_y[l], m_width_by_level_z[l]};
      const std::uint32_t row = lookup(latticeKey(static_cast<std::uint32_t>(l), q, w));
      if (row != core::kInvalidGasCellRow) {
        coarser = l < level;
        return row;
      }
    }
    return core::kInvalidGasCellRow;
  }

  // Volume average of the eight next-finer cells covering the same-level cell
  // volume centred at `q` (cell width `w`). All eight must be present (local
  // or imported remote); otherwise false (missing, never zero).
  [[nodiscard]] bool finerBlockAverage(const std::array<double, 3>& q, std::uint32_t level,
                                       const std::array<double, 3>& w,
                                       const std::array<std::span<const double>, 3>& v,
                                       std::array<double, 3>& out) const {
    const std::size_t fine = static_cast<std::size_t>(level) + 1U;
    if (fine >= m_width_by_level_x.size() || !(m_width_by_level_x[fine] > 0.0)) return false;
    const std::array<double, 3> fw{m_width_by_level_x[fine], m_width_by_level_y[fine], m_width_by_level_z[fine]};
    for (std::size_t a = 0; a < 3U; ++a) {
      // Only the documented 2:1 refinement ratio is supported.
      if (std::abs(2.0 * fw[a] - w[a]) > 1.0e-9 * w[a]) return false;
    }
    std::array<double, 3> sum{0.0, 0.0, 0.0};
    for (int k = 0; k < 2; ++k) {
      for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
          const std::array<double, 3> sub{q[0] + (i == 0 ? -0.25 : 0.25) * w[0],
                                          q[1] + (j == 0 ? -0.25 : 0.25) * w[1],
                                          q[2] + (k == 0 ? -0.25 : 0.25) * w[2]};
          const std::uint32_t row = lookup(latticeKey(static_cast<std::uint32_t>(fine), sub, fw));
          if (row == core::kInvalidGasCellRow) return false;
          for (int c = 0; c < 3; ++c) sum[static_cast<std::size_t>(c)] += velocityOf(row, c, v);
        }
      }
    }
    for (std::size_t c = 0; c < 3U; ++c) out[c] = 0.125 * sum[c];
    return true;
  }

  const core::SimulationState& m_state;
  bool m_periodic = false;
  std::array<double, 3> m_box{};
  std::array<double, 3> m_origin{};
  std::vector<Entry> m_entries;
  std::vector<double> m_width_by_level_x, m_width_by_level_y, m_width_by_level_z;
  std::vector<RemoteCell> m_remote;
};

}  // namespace cosmosim::workflows::internal
