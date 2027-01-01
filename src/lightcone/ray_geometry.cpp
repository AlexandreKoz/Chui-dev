// CHUI-EXT-PHYS-REF-v1 S03 leaf ray service (source only, NOT compiled in pass 01).

#include "cosmosim/lightcone/ray_geometry.hpp"

#include "cosmosim/amr/amr_patch_indexing.hpp"  // header-only lookup; no amr link dependency

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace cosmosim::lightcone {
namespace {

[[nodiscard]] bool contains(const LeafPatch& leaf, const std::array<double, 3>& p) noexcept {
  for (std::size_t a = 0; a < 3U; ++a) {
    if (!(p[a] >= leaf.origin[a]) || !(p[a] < leaf.origin[a] + leaf.extent[a])) return false;
  }
  return true;
}

void requireRay(const std::array<double, 3>& d, double max_length, std::size_t max_segments) {
  const double norm = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  if (!(std::abs(norm - 1.0) < 1.0e-12)) throw std::invalid_argument("ray direction must be a unit vector");
  if (!(max_length > 0.0) || max_segments == 0U) throw std::invalid_argument("ray needs positive length and capacity");
}

}  // namespace

LeafGeometry::LeafGeometry(std::vector<LeafPatch> leaves, std::array<double, 3> domain_origin,
                           std::array<double, 3> domain_extent, RayBoundary boundary, std::size_t buckets_per_axis)
    : m_leaves(std::move(leaves)), m_origin(domain_origin), m_extent(domain_extent), m_boundary(boundary) {
  if (m_leaves.empty()) throw std::invalid_argument("LeafGeometry needs at least one leaf patch");
  for (std::size_t a = 0; a < 3U; ++a) {
    if (!std::isfinite(m_origin[a]) || !(m_extent[a] > 0.0)) throw std::invalid_argument("invalid ray domain");
  }
  m_finest_width = std::numeric_limits<double>::infinity();
  for (const LeafPatch& leaf : m_leaves) {
    std::size_t cells = 1;
    for (std::size_t a = 0; a < 3U; ++a) {
      if (leaf.dims[a] == 0U || !(leaf.extent[a] > 0.0)) throw std::invalid_argument("leaf patch without geometry");
      if (leaf.origin[a] < m_origin[a] - 1.0e-12 * m_extent[a] ||
          leaf.origin[a] + leaf.extent[a] > m_origin[a] + m_extent[a] * (1.0 + 1.0e-12)) {
        throw std::invalid_argument("leaf patch " + std::to_string(leaf.patch_id) + " lies outside the ray domain");
      }
      m_finest_width = std::min(m_finest_width, leaf.extent[a] / static_cast<double>(leaf.dims[a]));
      cells *= leaf.dims[a];
    }
    m_cell_count += cells;
  }
  if (buckets_per_axis == 0U) {
    const double target = std::cbrt(static_cast<double>(m_leaves.size())) * 2.0;
    buckets_per_axis = static_cast<std::size_t>(std::clamp(target, 1.0, 256.0));
  }
  m_buckets = buckets_per_axis;
  const std::size_t total = m_buckets * m_buckets * m_buckets;
  std::vector<std::uint32_t> counts(total + 1U, 0U);
  const auto range = [&](const LeafPatch& leaf, std::size_t a, std::size_t& lo, std::size_t& hi) {
    const double width = m_extent[a] / static_cast<double>(m_buckets);
    const double l = (leaf.origin[a] - m_origin[a]) / width;
    const double h = (leaf.origin[a] + leaf.extent[a] - m_origin[a]) / width;
    lo = static_cast<std::size_t>(std::clamp(std::floor(l), 0.0, static_cast<double>(m_buckets - 1U)));
    hi = static_cast<std::size_t>(std::clamp(std::ceil(h) - 1.0, 0.0, static_cast<double>(m_buckets - 1U)));
  };
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      for (std::size_t i = 1; i <= total; ++i) counts[i] += counts[i - 1U];
      m_bucket_begin = counts;
      m_bucket_leaves.assign(counts.back(), 0U);
      m_candidates.reserve(counts.back());
      std::fill(counts.begin(), counts.end(), 0U);
    }
    for (std::size_t l = 0; l < m_leaves.size(); ++l) {
      std::array<std::size_t, 3> lo{};
      std::array<std::size_t, 3> hi{};
      for (std::size_t a = 0; a < 3U; ++a) range(m_leaves[l], a, lo[a], hi[a]);
      for (std::size_t i = lo[0]; i <= hi[0]; ++i) {
        for (std::size_t j = lo[1]; j <= hi[1]; ++j) {
          for (std::size_t k = lo[2]; k <= hi[2]; ++k) {
            const std::size_t b = (i * m_buckets + j) * m_buckets + k;
            if (pass == 0) {
              ++counts[b + 1U];
            } else {
              m_bucket_leaves[m_bucket_begin[b] + counts[b]++] = static_cast<std::uint32_t>(l);
            }
          }
        }
      }
    }
  }
}

std::uint64_t LeafGeometry::constructionBytes(const core::PatchSoa& patches, std::array<double, 3> origin,
                                             std::array<double, 3> extent, std::optional<std::uint32_t> owner_rank) {
  const auto selected = [&](std::size_t p) {
    return patches.cell_count[p] != 0U && (!owner_rank || patches.owning_rank[p] == *owner_rank);
  };
  const auto add = [](std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) throw std::overflow_error("leaf geometry bytes overflow");
    return a + b;
  };
  const auto mul = [](std::uint64_t a, std::uint64_t b) {
    if (b != 0U && a > std::numeric_limits<std::uint64_t>::max() / b) {
      throw std::overflow_error("leaf geometry bytes overflow");
    }
    return a * b;
  };
  std::uint64_t leaves = 0U;
  std::uint64_t rows_end = 0U;  // extent of the lattice-to-row map
  for (std::size_t p = 0; p < patches.size(); ++p) {
    if (!selected(p)) continue;
    ++leaves;
    rows_end = std::max(rows_end, static_cast<std::uint64_t>(patches.first_cell[p]) + patches.cell_count[p]);
  }
  if (leaves == 0U) return 0U;
  // Same default bucket rule as the constructor.
  const double target = std::cbrt(static_cast<double>(leaves)) * 2.0;
  const std::uint64_t buckets = static_cast<std::uint64_t>(std::clamp(target, 1.0, 256.0));
  std::uint64_t incidences = 0U;
  for (std::size_t p = 0; p < patches.size(); ++p) {
    if (!selected(p)) continue;
    const std::array<double, 3> o{patches.origin_x_comoving[p], patches.origin_y_comoving[p],
                                  patches.origin_z_comoving[p]};
    const std::array<double, 3> e{patches.extent_x_comoving[p], patches.extent_y_comoving[p],
                                  patches.extent_z_comoving[p]};
    std::uint64_t span = 1U;
    for (std::size_t a = 0; a < 3U; ++a) {
      const double width = extent[a] / static_cast<double>(buckets);
      const double lo = std::clamp(std::floor((o[a] - origin[a]) / width), 0.0, static_cast<double>(buckets - 1U));
      const double hi =
          std::clamp(std::ceil((o[a] + e[a] - origin[a]) / width) - 1.0, 0.0, static_cast<double>(buckets - 1U));
      span = mul(span, static_cast<std::uint64_t>(hi - lo) + 1U);
    }
    incidences = add(incidences, span);
  }
  const std::uint64_t total = mul(mul(buckets, buckets), buckets);
  std::uint64_t bytes = mul(mul(leaves, sizeof(LeafPatch)), 2U);            // built list + member
  bytes = add(bytes, mul(mul(total + 1U, sizeof(std::uint32_t)), 2U));     // counts + m_bucket_begin
  bytes = add(bytes, mul(mul(incidences, sizeof(std::uint32_t)), 2U));  // bucket lists + tracing scratch
  bytes = add(bytes, mul(rows_end, sizeof(std::uint32_t)));
  return bytes;
}

LeafGeometry LeafGeometry::fromPatches(const core::PatchSoa& patches, std::array<double, 3> domain_origin,
                                       std::array<double, 3> domain_extent, RayBoundary boundary,
                                       std::optional<std::uint32_t> owner_rank, const core::CellSoa* cells) {
  std::vector<LeafPatch> leaves;
  for (std::size_t p = 0; p < patches.size(); ++p) {
    if (patches.cell_count[p] == 0U) continue;  // metadata-only parent: never a leaf
    if (owner_rank && patches.owning_rank[p] != *owner_rank) continue;
    LeafPatch leaf;
    leaf.patch_id = patches.patch_id[p];
    leaf.level = patches.level[p];
    leaf.origin = {patches.origin_x_comoving[p], patches.origin_y_comoving[p], patches.origin_z_comoving[p]};
    leaf.extent = {patches.extent_x_comoving[p], patches.extent_y_comoving[p], patches.extent_z_comoving[p]};
    leaf.dims = {patches.cell_dim_x[p], patches.cell_dim_y[p], patches.cell_dim_z[p]};
    leaf.first_cell = patches.first_cell[p];
    if (leaf.dims[0] == 0U || leaf.extent[0] == 0.0) {
      throw std::invalid_argument("patch " + std::to_string(leaf.patch_id) +
                                  " carries the legacy undeclared geometry; rays need restart-authoritative patch "
                                  "geometry");
    }
    if (static_cast<std::uint64_t>(leaf.dims[0]) * leaf.dims[1] * leaf.dims[2] != patches.cell_count[p]) {
      throw std::invalid_argument("patch cell_count disagrees with its cell dimensions");
    }
    leaves.push_back(leaf);
  }
  LeafGeometry geometry(std::move(leaves), domain_origin, domain_extent, boundary);
  if (cells == nullptr) return geometry;
  std::size_t rows_end = 0U;
  for (const LeafPatch& leaf : geometry.m_leaves) {
    const std::size_t count = static_cast<std::size_t>(leaf.dims[0]) * leaf.dims[1] * leaf.dims[2];
    rows_end = std::max(rows_end, leaf.first_cell + count);
  }
  if (rows_end > cells->size()) throw std::out_of_range("patch cell range exceeds the cell rows");
  constexpr std::uint32_t unset = std::numeric_limits<std::uint32_t>::max();
  geometry.m_rows.assign(rows_end, unset);
  for (const LeafPatch& leaf : geometry.m_leaves) {
    amr::PatchDescriptor patch;
    patch.patch_id = leaf.patch_id;
    patch.origin_comov = leaf.origin;
    patch.extent_comov = leaf.extent;
    for (std::size_t a = 0; a < 3U; ++a) patch.cell_dims[a] = static_cast<std::uint16_t>(leaf.dims[a]);
    const std::uint32_t count = leaf.dims[0] * leaf.dims[1] * leaf.dims[2];
    for (std::uint32_t row = leaf.first_cell; row < leaf.first_cell + count; ++row) {
      const std::size_t slot =
          leaf.first_cell + amr::patchLocalCellForPoint(patch,
                                                        {cells->center_x_comoving[row], cells->center_y_comoving[row],
                                                         cells->center_z_comoving[row]},
                                                        "leaf ray geometry")
                                .linear_index;
      if (geometry.m_rows[slot] != unset) {
        throw std::runtime_error("patch " + std::to_string(leaf.patch_id) +
                                 ": cell centres do not cover its lattice");
      }
      geometry.m_rows[slot] = row;
    }
  }
  return geometry;
}

LeafGeometry LeafGeometry::uniformGrid(std::array<std::uint32_t, 3> dims, std::array<double, 3> domain_origin,
                                       std::array<double, 3> domain_extent, RayBoundary boundary) {
  LeafPatch leaf;
  leaf.patch_id = 0;
  leaf.origin = domain_origin;
  leaf.extent = domain_extent;
  leaf.dims = dims;
  leaf.first_cell = 0;
  return LeafGeometry({leaf}, domain_origin, domain_extent, boundary, 1U);
}

std::size_t LeafGeometry::bucketOf(const std::array<double, 3>& p) const noexcept {
  std::array<std::size_t, 3> b{};
  for (std::size_t a = 0; a < 3U; ++a) {
    const double u = (p[a] - m_origin[a]) / m_extent[a] * static_cast<double>(m_buckets);
    b[a] = static_cast<std::size_t>(std::clamp(std::floor(u), 0.0, static_cast<double>(m_buckets - 1U)));
  }
  return (b[0] * m_buckets + b[1]) * m_buckets + b[2];
}

bool LeafGeometry::locate(const std::array<double, 3>& point, LeafCellRef& out) const {
  const std::size_t b = bucketOf(point);
  for (std::uint32_t i = m_bucket_begin[b]; i < m_bucket_begin[b + 1U]; ++i) {
    const std::uint32_t l = m_bucket_leaves[i];
    const LeafPatch& leaf = m_leaves[l];
    if (!contains(leaf, point)) continue;
    out.leaf = l;
    for (std::size_t a = 0; a < 3U; ++a) {
      const double width = leaf.extent[a] / static_cast<double>(leaf.dims[a]);
      const double u = std::floor((point[a] - leaf.origin[a]) / width);
      out.ijk[a] = static_cast<std::uint32_t>(std::clamp(u, 0.0, static_cast<double>(leaf.dims[a] - 1U)));
    }
    out.cell_row = rowOf(leaf, out.ijk);
    return true;
  }
  return false;
}

std::array<double, 3> LeafGeometry::wrap(const std::array<double, 3>& p) const noexcept {
  std::array<double, 3> q = p;
  for (std::size_t a = 0; a < 3U; ++a) {
    const double rel = (q[a] - m_origin[a]) / m_extent[a];
    q[a] = m_origin[a] + (rel - std::floor(rel)) * m_extent[a];
    if (q[a] >= m_origin[a] + m_extent[a]) q[a] = m_origin[a];
  }
  return q;
}

std::array<double, 3> LeafGeometry::cellCenter(const LeafCellRef& ref) const {
  const LeafPatch& leaf = m_leaves.at(ref.leaf);
  std::array<double, 3> c{};
  for (std::size_t a = 0; a < 3U; ++a) {
    c[a] = leaf.origin[a] + (static_cast<double>(ref.ijk[a]) + 0.5) * leaf.extent[a] / static_cast<double>(leaf.dims[a]);
  }
  return c;
}

double LeafGeometry::cellWidth(std::uint32_t leaf, std::size_t axis) const {
  const LeafPatch& patch = m_leaves.at(leaf);
  return patch.extent.at(axis) / static_cast<double>(patch.dims.at(axis));
}

std::uint32_t LeafGeometry::rowOf(const LeafPatch& leaf, const std::array<std::uint32_t, 3>& ijk) const noexcept {
  const std::uint32_t slot = leaf.first_cell + ijk[0] + leaf.dims[0] * (ijk[1] + leaf.dims[1] * ijk[2]);
  return m_rows.empty() ? slot : m_rows[slot];
}

std::uint64_t LeafGeometry::indexBytes() const noexcept {
  return (m_bucket_begin.size() + m_bucket_leaves.size() + m_candidates.capacity()) * sizeof(std::uint32_t) + m_leaves.size() * sizeof(LeafPatch) +
         m_rows.size() * sizeof(std::uint32_t);
}

std::span<const std::uint32_t> LeafGeometry::leavesAlong(const std::array<double, 3>& origin,
                                                     const std::array<double, 3>& d, const std::array<bool, 3>& parallel,
                                                     double s_begin, double s_end) const {
  const auto last = static_cast<std::int64_t>(m_buckets) - 1;
  std::array<std::int64_t, 3> index{};
  std::array<double, 3> next{};
  for (std::size_t a = 0; a < 3U; ++a) {
    const double width = m_extent[a] / static_cast<double>(m_buckets);
    const double x = origin[a] + (parallel[a] ? 0.0 : s_begin * d[a]);
    index[a] = std::clamp(static_cast<std::int64_t>(std::floor((x - m_origin[a]) / width)), std::int64_t{0}, last);
    next[a] = std::numeric_limits<double>::infinity();
    if (!parallel[a]) {
      next[a] = (m_origin[a] + static_cast<double>(index[a] + (d[a] > 0.0 ? 1 : 0)) * width - origin[a]) / d[a];
    }
  }
  // One straight piece crosses each bucket at most once, so it lists at most
  // every bucket-leaf incidence: the capacity reserved at construction.
  std::vector<std::uint32_t>& leaves = m_candidates;
  leaves.clear();
  for (;;) {
    const auto b = static_cast<std::size_t>((index[0] * (last + 1) + index[1]) * (last + 1) + index[2]);
    leaves.insert(leaves.end(), m_bucket_leaves.begin() + m_bucket_begin[b],
                  m_bucket_leaves.begin() + m_bucket_begin[b + 1U]);
    const std::size_t a = next[0] <= next[1] ? (next[0] <= next[2] ? 0U : 2U) : (next[1] <= next[2] ? 1U : 2U);
    if (!(next[a] < s_end)) break;
    index[a] += d[a] > 0.0 ? 1 : -1;
    if (index[a] < 0 || index[a] > last) break;
    next[a] += m_extent[a] / static_cast<double>(m_buckets) / std::abs(d[a]);
  }
  std::sort(leaves.begin(), leaves.end());
  leaves.erase(std::unique(leaves.begin(), leaves.end()), leaves.end());
  return leaves;
}

std::vector<RaySegment> LeafGeometry::traceOwnedRay(const std::array<double, 3>& start,
                                                    const std::array<double, 3>& d, double max_length,
                                                    std::size_t max_segments) const {
  requireRay(d, max_length, max_segments);
  const bool periodic = m_boundary == RayBoundary::kPeriodic;
  // Face comparisons and dropped pieces stay below the 1e-12 coverage tolerance.
  const double face_slack = 1.0e-13 * std::max({m_extent[0], m_extent[1], m_extent[2]});
  const double shortest = 1.0e-13 * max_length;
  const std::array<double, 3> first = periodic ? wrap(start) : start;
  std::array<bool, 3> parallel{};
  std::array<double, 3> offset{};  // periodic image of the box the ray is in
  for (std::size_t a = 0; a < 3U; ++a) {
    // A component that cannot move the ray across a face slack never crosses one.
    parallel[a] = std::abs(d[a]) * max_length <= face_slack;
    if (!periodic && (first[a] < m_origin[a] || first[a] >= m_origin[a] + m_extent[a])) return {};
  }
  std::vector<RaySegment> segments;
  segments.reserve(max_segments);  // the caller's admitted capacity, never grown
  double s_begin = 0.0;
  while (s_begin < max_length) {
    // Position in the current image is origin + s d. A parallel axis is shifted
    // by the slack, so a ray lying in a face belongs to exactly one side.
    std::array<double, 3> origin{};
    std::array<double, 3> domain_exit{};
    double s_end = max_length;
    for (std::size_t a = 0; a < 3U; ++a) {
      origin[a] = first[a] - offset[a] * m_extent[a] + (parallel[a] ? face_slack : 0.0);
      if (parallel[a] && periodic && origin[a] >= m_origin[a] + m_extent[a]) origin[a] -= m_extent[a];
      domain_exit[a] = std::numeric_limits<double>::infinity();
      if (!parallel[a]) {
        domain_exit[a] = (m_origin[a] + (d[a] > 0.0 ? m_extent[a] : 0.0) - origin[a]) / d[a];
        s_end = std::min(s_end, domain_exit[a]);
      }
    }
    const std::size_t piece_first = segments.size();
    if (s_end > s_begin) {
      for (const std::uint32_t l : leavesAlong(origin, d, parallel, s_begin, s_end)) {
        traceLeaf(l, origin, d, parallel, s_begin, s_end, shortest, max_segments, segments);
      }
      std::sort(segments.begin() + static_cast<std::ptrdiff_t>(piece_first), segments.end(),
                [](const RaySegment& x, const RaySegment& y) {
                  return x.s_begin != y.s_begin ? x.s_begin < y.s_begin : x.patch_id < y.patch_id;
                });
    }
    if (!periodic || !(s_end < max_length)) break;
    for (std::size_t a = 0; a < 3U; ++a) {
      if (domain_exit[a] <= s_end) offset[a] += d[a] > 0.0 ? 1.0 : -1.0;
    }
    s_begin = std::max(s_begin, s_end);
  }
  return segments;
}

void LeafGeometry::traceLeaf(std::uint32_t l, const std::array<double, 3>& origin, const std::array<double, 3>& d,
                             const std::array<bool, 3>& parallel, double s_begin, double s_end, double shortest,
                             std::size_t max_segments, std::vector<RaySegment>& segments) const {
  const LeafPatch& leaf = m_leaves[l];
  const double slack = 1.0e-13 * std::max({m_extent[0], m_extent[1], m_extent[2]});
  double s = s_begin;
  double exit = s_end;
  for (std::size_t a = 0; a < 3U; ++a) {
    if (parallel[a]) {
      // origin already carries the slack: half-open [lo, hi) on every face.
      if (!(origin[a] >= leaf.origin[a] && origin[a] < leaf.origin[a] + leaf.extent[a])) return;
      continue;
    }
    const double t0 = (leaf.origin[a] - origin[a]) / d[a];
    const double t1 = (leaf.origin[a] + leaf.extent[a] - origin[a]) / d[a];
    s = std::max(s, std::min(t0, t1));
    exit = std::min(exit, std::max(t0, t1));
  }
  if (!(exit > s)) return;
  // Exact cell walk from the entry: every face crossing is a face distance.
  std::array<std::int64_t, 3> ijk{};
  std::array<double, 3> next{};
  std::array<double, 3> width{};
  const auto faceDistance = [&](std::size_t a) {
    const std::int64_t face = ijk[a] + (d[a] > 0.0 ? 1 : 0);
    return (leaf.origin[a] + static_cast<double>(face) * width[a] - origin[a]) / d[a];
  };
  for (std::size_t a = 0; a < 3U; ++a) {
    width[a] = leaf.extent[a] / static_cast<double>(leaf.dims[a]);
    const double x = origin[a] + (parallel[a] ? 0.0 : s * d[a]);
    const auto last = static_cast<std::int64_t>(leaf.dims[a]) - 1;
    ijk[a] = std::clamp(static_cast<std::int64_t>(std::floor((x - leaf.origin[a]) / width[a])), std::int64_t{0}, last);
    next[a] = std::numeric_limits<double>::infinity();
    if (parallel[a]) continue;
    next[a] = faceDistance(a);
    while (next[a] <= s && ijk[a] != (d[a] > 0.0 ? last : 0)) {  // entry on a cell face
      ijk[a] += d[a] > 0.0 ? 1 : -1;
      next[a] = faceDistance(a);
    }
  }
  while (s < exit) {
    const double t = std::min({exit, next[0], next[1], next[2]});
    if (t - s > shortest) {
      if (segments.size() >= max_segments) {
        throw std::runtime_error("ray exceeded max_segments = " + std::to_string(max_segments) +
                                 " (bounded ray buffer; raise the capacity or shorten the ray)");
      }
      RaySegment segment;
      segment.patch_id = leaf.patch_id;
      segment.cell_row = rowOf(leaf, {static_cast<std::uint32_t>(ijk[0]), static_cast<std::uint32_t>(ijk[1]),
                                      static_cast<std::uint32_t>(ijk[2])});
      segment.leaf = l;
      segment.s_begin = s;
      segment.s_end = t;
      std::array<double, 3> mid{};
      for (std::size_t a = 0; a < 3U; ++a) {
        mid[a] = origin[a] + (parallel[a] ? -slack : 0.5 * (s + t) * d[a]);
      }
      segment.midpoint = m_boundary == RayBoundary::kPeriodic ? wrap(mid) : mid;
      segments.push_back(segment);
    }
    for (std::size_t a = 0; a < 3U; ++a) {
      if (next[a] <= t) {
        ijk[a] += d[a] > 0.0 ? 1 : -1;
        if (ijk[a] < 0 || ijk[a] >= static_cast<std::int64_t>(leaf.dims[a])) return;
        next[a] = faceDistance(a);
      }
    }
    s = std::max(s, t);
  }
}

std::vector<RaySegment> LeafGeometry::traceStraightRay(const std::array<double, 3>& start,
                                                       const std::array<double, 3>& d, double max_length,
                                                       std::size_t max_segments) const {
  requireRay(d, max_length, max_segments);
  std::vector<RaySegment> segments;
  const double nudge = 1.0e-6 * m_finest_width;
  std::array<double, 3> pos = start;
  if (m_boundary == RayBoundary::kPeriodic) pos = wrap(pos);
  double s = 0.0;
  while (s < max_length) {
    std::array<double, 3> probe{pos[0] + nudge * d[0], pos[1] + nudge * d[1], pos[2] + nudge * d[2]};
    if (m_boundary == RayBoundary::kPeriodic) {
      probe = wrap(probe);
    } else {
      bool outside = false;
      for (std::size_t a = 0; a < 3U; ++a) {
        outside = outside || probe[a] < m_origin[a] || probe[a] >= m_origin[a] + m_extent[a];
      }
      if (outside) break;  // open boundary: the ray leaves the domain
    }
    LeafCellRef ref;
    if (!locate(probe, ref)) {
      throw std::runtime_error("ray probe fell into a hole of the leaf tiling (geometry contract violated)");
    }
    const LeafPatch& leaf = m_leaves[ref.leaf];
    double t_exit = std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < 3U; ++a) {
      if (d[a] == 0.0) continue;
      const double width = leaf.extent[a] / static_cast<double>(leaf.dims[a]);
      // Cell faces in the (possibly wrapped) frame of the probe; shift so the
      // distance is measured from `pos` consistently with the probe image.
      const double image_shift = probe[a] - (pos[a] + nudge * d[a]);
      const double lower = leaf.origin[a] + static_cast<double>(ref.ijk[a]) * width - image_shift;
      const double upper = lower + width;
      const double t = d[a] > 0.0 ? (upper - pos[a]) / d[a] : (lower - pos[a]) / d[a];
      t_exit = std::min(t_exit, t);
    }
    if (!(t_exit > 0.0)) t_exit = nudge;  // degenerate tie: advance deterministically
    const double t = std::min(t_exit, max_length - s);
    if (segments.size() >= max_segments) {
      throw std::runtime_error("ray exceeded max_segments = " + std::to_string(max_segments) +
                               " (bounded ray buffer; raise the capacity or shorten the ray)");
    }
    RaySegment segment;
    segment.patch_id = leaf.patch_id;
    segment.cell_row = ref.cell_row;
    segment.leaf = ref.leaf;
    segment.s_begin = s;
    segment.s_end = s + t;
    std::array<double, 3> mid{pos[0] + 0.5 * t * d[0], pos[1] + 0.5 * t * d[1], pos[2] + 0.5 * t * d[2]};
    segment.midpoint = m_boundary == RayBoundary::kPeriodic ? wrap(mid) : mid;
    segments.push_back(segment);
    for (std::size_t a = 0; a < 3U; ++a) pos[a] += t * d[a];
    s += t;
  }
  return segments;
}

std::vector<RaySegment> mergeRankSegments(std::vector<std::vector<RaySegment>> per_rank) {
  std::vector<RaySegment> merged;
  for (auto& list : per_rank) merged.insert(merged.end(), list.begin(), list.end());
  orderRaySegments(merged);
  return merged;
}

void orderRaySegments(std::vector<RaySegment>& merged) {
  std::sort(merged.begin(), merged.end(), [](const RaySegment& a, const RaySegment& b) {
    if (a.s_begin != b.s_begin) return a.s_begin < b.s_begin;
    if (a.patch_id != b.patch_id) return a.patch_id < b.patch_id;
    return a.cell_row < b.cell_row;
  });
  const double scale = merged.empty() ? 0.0 : merged.back().s_end;
  for (std::size_t i = 1; i < merged.size(); ++i) {
    if (merged[i].s_begin < merged[i - 1U].s_end - 1.0e-12 * scale) {
      throw std::runtime_error("ray segments from different ranks overlap (two owners of one path interval)");
    }
  }
}

void requireContiguousSegments(std::span<const RaySegment> merged, double length) {
  const double tolerance = 1.0e-12 * length;
  double covered = 0.0;
  for (const RaySegment& segment : merged) {
    if (segment.s_begin > covered + tolerance) break;
    covered = std::max(covered, segment.s_end);
  }
  if (covered < length - tolerance) {
    throw std::runtime_error("ray segments leave a gap at s = " + std::to_string(covered) + " of " +
                             std::to_string(length) + " (a leaf has no owner rank)");
  }
}

std::array<double, 3> unitVectorFromAngles(double theta, double phi) {
  return {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)};
}

std::array<double, 3> healpixRingPixelDirection(std::uint32_t nside, std::uint64_t pixel) {
  const std::uint64_t n = nside;
  const std::uint64_t count = 12U * n * n;
  if (n == 0U || n > (std::uint64_t{1} << 24U) || pixel >= count) {
    throw std::invalid_argument("HEALPix pixel outside 12 nside^2");
  }
  const std::uint64_t cap = 2U * n * (n - 1U);  // pixels of one polar cap
  const double nd = static_cast<double>(n);
  const double half_pi = 0.5 * 3.14159265358979323846;
  double z = 0.0;
  double one_minus_abs_z = 0.0;
  double phi = 0.0;
  if (pixel < cap || pixel >= count - cap) {
    const bool south = pixel >= cap;
    // Count from the nearer pole; ring i holds 4 i pixels.
    const std::uint64_t q = south ? count - 1U - pixel : pixel;
    const auto i = static_cast<std::uint64_t>(0.5 * (1.0 + std::sqrt(static_cast<double>(1U + 2U * q))));
    const std::uint64_t from_pole = q - 2U * i * (i - 1U);
    const std::uint64_t j = south ? 4U * i - 1U - from_pole : from_pole;  // 0-based, in increasing phi
    const double id = static_cast<double>(i);
    one_minus_abs_z = id * id / (3.0 * nd * nd);
    z = (south ? -1.0 : 1.0) * (1.0 - one_minus_abs_z);
    phi = (static_cast<double>(j) + 0.5) * half_pi / id;
  } else {
    const std::uint64_t q = pixel - cap;
    const std::uint64_t i = q / (4U * n) + n;  // ring from the +z pole
    const std::uint64_t j = q % (4U * n);
    z = 2.0 * (2.0 * nd - static_cast<double>(i)) / (3.0 * nd);
    one_minus_abs_z = 1.0 - std::abs(z);
    // Rings alternate between starting on phi = 0 and half a pixel after it.
    phi = (static_cast<double>(j) + (((i + n) & 1U) != 0U ? 0.0 : 0.5)) * half_pi / nd;
  }
  const double sin_theta = std::sqrt(one_minus_abs_z * (2.0 - one_minus_abs_z));
  return {sin_theta * std::cos(phi), sin_theta * std::sin(phi), z};
}

}  // namespace cosmosim::lightcone
