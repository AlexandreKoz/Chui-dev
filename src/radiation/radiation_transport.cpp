#include "cosmosim/radiation/radiation_transport.hpp"

#include <algorithm>
#include <unordered_map>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <map>
#include <utility>

#include "cosmosim/radiation/radiation_closure.hpp"

namespace cosmosim::radiation {
namespace {

using Vec3 = std::array<double, 3>;

[[nodiscard]] std::uint32_t dim(const core::RadiationPatchRecord& r, int a) noexcept {
  return a == 0 ? r.nx : (a == 1 ? r.ny : r.nz);
}
[[nodiscard]] double width(const core::RadiationPatchRecord& r, int a) noexcept {
  return a == 0 ? r.cell_width_x_comoving : (a == 1 ? r.cell_width_y_comoving : r.cell_width_z_comoving);
}
[[nodiscard]] double origin(const core::RadiationPatchRecord& r, int a) noexcept {
  return a == 0 ? r.origin_x_comoving : (a == 1 ? r.origin_y_comoving : r.origin_z_comoving);
}
[[nodiscard]] std::uint32_t cellIndex(const core::RadiationPatchRecord& r, std::uint32_t i, std::uint32_t j,
                                      std::uint32_t k) noexcept {
  return i + r.nx * (j + r.ny * k);
}
[[nodiscard]] std::uint32_t ncell(const core::RadiationPatchRecord& r) noexcept { return r.nx * r.ny * r.nz; }

// Transverse axes of a slab normal to `a`.
// Remote record metadata wire: u64 patch_id, i32 level, 3 u32 dims, 3 f64
// origin, 3 f64 width (rank segmentation by u32 rank + u32 count headers).
constexpr std::uint64_t kRemoteRecordBytes = 8U + 4U + 12U + 48U + 48U;

template <class T>
void putPod(std::vector<std::uint8_t>& out, const T& v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  out.insert(out.end(), p, p + sizeof(T));
}
template <class T>
T getPod(const std::vector<std::uint8_t>& in, std::size_t& offset) {
  if (offset + sizeof(T) > in.size()) throw std::runtime_error("RT distributed topology: truncated payload");
  T v{};
  std::memcpy(&v, in.data() + offset, sizeof(T));
  offset += sizeof(T);
  return v;
}

void transverse(int a, int& u, int& v) noexcept {
  u = (a + 1) % 3;
  v = (a + 2) % 3;
  if (u > v) std::swap(u, v);
}

[[nodiscard]] double mcSlope(double left, double centre, double right) noexcept {
  const double a = centre - left;
  const double b = right - centre;
  if (a * b <= 0.0) return 0.0;
  const double s = a > 0.0 ? 1.0 : -1.0;
  return s * std::min({2.0 * std::abs(a), 2.0 * std::abs(b), 0.5 * std::abs(a + b)});
}

[[nodiscard]] std::uint64_t faceKey(std::uint32_t record, std::uint32_t cell, int axis, int side) noexcept {
  return (static_cast<std::uint64_t>(record) << 34U) | (static_cast<std::uint64_t>(cell) << 3U) |
      (static_cast<std::uint64_t>(axis) << 1U) | static_cast<std::uint64_t>(side);
}

}  // namespace

RadiationTopology::BucketGrid RadiationTopology::bucketGrid(const core::RadiationMomentSoa& moments) {
  std::vector<RecordInfo> records;
  records.reserve(moments.patches.size());
  for (const core::RadiationPatchRecord& r : moments.patches) records.push_back(RecordInfo{r, {}});
  return bucketGridOf(records);
}

RadiationTopology::BucketGrid RadiationTopology::bucketGridOf(const std::vector<RecordInfo>& records) {
  BucketGrid grid;
  if (records.empty()) return grid;
  std::array<double, 3> lo{1e300, 1e300, 1e300};
  std::array<double, 3> hi{-1e300, -1e300, -1e300};
  std::array<double, 3> finest{1e300, 1e300, 1e300};
  for (const RecordInfo& info : records) {
    const core::RadiationPatchRecord& r = info.record;
    for (int d = 0; d < 3; ++d) {
      const double extent = width(r, d) * dim(r, d);
      lo[d] = std::min(lo[d], origin(r, d));
      hi[d] = std::max(hi[d], origin(r, d) + extent);
      finest[d] = std::min(finest[d], extent);
    }
  }
  const double limit = std::max(64.0, 8.0 * static_cast<double>(records.size()));
  std::array<double, 3> w = finest;
  for (;;) {
    double total = 1.0;
    for (int d = 0; d < 3; ++d) total *= std::max(1.0, std::ceil((hi[d] - lo[d]) / w[d]));
    if (total <= limit) break;
    for (double& x : w) x *= 2.0;
  }
  grid.origin = lo;
  grid.width = w;
  for (int d = 0; d < 3; ++d) {
    grid.count[d] = static_cast<std::uint32_t>(std::max(1.0, std::ceil((hi[d] - lo[d]) / w[d])));
  }
  return grid;
}

std::uint64_t RadiationTopology::distributedBytesBound(std::uint64_t global_records, std::uint64_t local_ghosts,
                                                       std::uint32_t groups) {
  const auto mul = [](std::uint64_t a, std::uint64_t b) {
    if (b != 0U && a > std::numeric_limits<std::uint64_t>::max() / b) throw std::overflow_error("RT halo bytes");
    return a * b;
  };
  const auto add = [](std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) throw std::overflow_error("RT halo bytes");
    return a + b;
  };
  const std::uint64_t directory = mul(global_records, 2U * (kRemoteRecordBytes + sizeof(RecordInfo)));
  const std::uint64_t slots = mul(local_ghosts, 8U);
  const std::uint64_t halo = mul(mul(slots, groups), 4U * sizeof(double));
  const std::uint64_t lists = mul(slots, 2U * (sizeof(std::uint64_t) + 2U * sizeof(std::uint32_t)));
  return add(add(directory, mul(halo, 3U)), lists);  // halo + send/recv payload copies
}

std::array<std::uint32_t, 6> RadiationTopology::bucketRange(const BucketGrid& grid,
                                                            const core::RadiationPatchRecord& r) {
  std::array<std::uint32_t, 6> range{};
  for (int d = 0; d < 3; ++d) {
    const double a = (origin(r, d) - grid.origin[d]) / grid.width[d];
    const double b = (origin(r, d) + width(r, d) * dim(r, d) - grid.origin[d]) / grid.width[d];
    const auto clamp = [&](double x) {
      return static_cast<std::uint32_t>(std::clamp<double>(std::floor(x), 0.0, grid.count[d] - 1.0));
    };
    range[static_cast<std::size_t>(d)] = clamp(a);
    range[static_cast<std::size_t>(d) + 3U] = clamp(std::nextafter(b, -1e300));
  }
  return range;
}

std::uint64_t RadiationTopology::constructionBytes(const core::RadiationMomentSoa& moments) {
  const auto checked_add = [](std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) throw std::overflow_error("RT topology bytes overflow");
    return a + b;
  };
  const auto checked_mul = [](std::uint64_t a, std::uint64_t b) {
    if (b != 0U && a > std::numeric_limits<std::uint64_t>::max() / b) {
      throw std::overflow_error("RT topology bytes overflow");
    }
    return a * b;
  };
  std::uint64_t ghosts = 0U;
  std::uint64_t faces = 0U;
  for (const core::RadiationPatchRecord& r : moments.patches) {
    for (int a = 0; a < 3; ++a) {
      int u = 0;
      int v = 0;
      transverse(a, u, v);
      const std::uint64_t slab = checked_mul(dim(r, u), dim(r, v));
      ghosts = checked_add(ghosts, checked_mul(4U, slab));
      faces = checked_add(faces, checked_mul(2U, slab));
    }
  }
  const BucketGrid grid = bucketGrid(moments);
  std::uint64_t entries = 0U;
  for (const core::RadiationPatchRecord& r : moments.patches) {
    const auto range = bucketRange(grid, r);
    entries = checked_add(entries, checked_mul(checked_mul(range[3] - range[0] + 1U, range[4] - range[1] + 1U),
                                               range[5] - range[2] + 1U));
  }
  std::uint64_t bytes = checked_mul(moments.patches.size(), sizeof(RecordInfo));
  bytes = checked_add(bytes, checked_mul(ghosts, sizeof(GhostSource)));
  bytes = checked_add(bytes, checked_mul(faces, sizeof(std::uint64_t)));
  bytes = checked_add(bytes, checked_mul(grid.buckets() + 1U, sizeof(std::uint64_t)));
  bytes = checked_add(bytes, checked_mul(entries, sizeof(std::uint32_t)));
  return bytes;
}

RadiationTopology::RadiationTopology(const core::RadiationMomentSoa& moments, const RadiationTransportSettings& s)
    : m_settings(s) {
  if (!moments.isConsistent()) throw std::invalid_argument("RadiationTopology: inconsistent radiation moments");
  m_records.reserve(moments.patches.size());
  for (const core::RadiationPatchRecord& rec : moments.patches) {
    RecordInfo info;
    info.record = rec;
    m_records.push_back(info);
  }
  m_local_count = m_records.size();
  m_groups = moments.group_count;
  const int world_rank = s.mpi != nullptr ? s.mpi->worldRank() : 0;
  m_owner.assign(m_local_count, world_rank);
  if (s.mpi != nullptr && s.mpi->isEnabled() && s.mpi->worldSize() > 1) {
    m_mpi = s.mpi;
    // F01 remote directory: all ranks gather record METADATA once (bounded
    // allgather), and each keeps only remote records that overlap its local
    // records dilated by two cells of the coarsest local width (ghost layers
    // 1-2 of every local record, ratio-2 balanced), with periodic images.
    std::vector<std::uint8_t> local;
    putPod(local, static_cast<std::uint32_t>(world_rank));
    putPod(local, static_cast<std::uint32_t>(m_local_count));
    for (const RecordInfo& info : m_records) {
      const core::RadiationPatchRecord& r = info.record;
      putPod(local, r.patch_id);
      putPod(local, static_cast<std::int32_t>(r.level));
      putPod(local, r.nx);
      putPod(local, r.ny);
      putPod(local, r.nz);
      for (int d = 0; d < 3; ++d) putPod(local, origin(r, d));
      for (int d = 0; d < 3; ++d) putPod(local, width(r, d));
    }
    const std::vector<std::uint8_t> all = s.mpi->allgatherBytesBounded(local);
    std::array<double, 3> lo{1e300, 1e300, 1e300};
    std::array<double, 3> hi{-1e300, -1e300, -1e300};
    for (const RecordInfo& info : m_records) {
      for (int d = 0; d < 3; ++d) {
        const double margin = 2.0 * 2.0 * width(info.record, d);  // two ghost layers at a coarser neighbour
        lo[d] = std::min(lo[d], origin(info.record, d) - margin);
        hi[d] = std::max(hi[d], origin(info.record, d) + width(info.record, d) * dim(info.record, d) + margin);
      }
    }
    const bool periodic_box = s.boundary == core::RtBoundaryConfig::kPeriodic;
    std::size_t offset = 0;
    while (offset < all.size()) {
      const auto rank = static_cast<int>(getPod<std::uint32_t>(all, offset));
      const auto count = getPod<std::uint32_t>(all, offset);
      for (std::uint32_t i = 0; i < count; ++i) {
        core::RadiationPatchRecord r{};
        r.patch_id = getPod<std::uint64_t>(all, offset);
        r.level = getPod<std::int32_t>(all, offset);
        r.nx = getPod<std::uint32_t>(all, offset);
        r.ny = getPod<std::uint32_t>(all, offset);
        r.nz = getPod<std::uint32_t>(all, offset);
        r.origin_x_comoving = getPod<double>(all, offset);
        r.origin_y_comoving = getPod<double>(all, offset);
        r.origin_z_comoving = getPod<double>(all, offset);
        r.cell_width_x_comoving = getPod<double>(all, offset);
        r.cell_width_y_comoving = getPod<double>(all, offset);
        r.cell_width_z_comoving = getPod<double>(all, offset);
        if (rank == world_rank || m_local_count == 0U) continue;
        bool overlaps = true;
        for (int d = 0; d < 3 && overlaps; ++d) {
          bool axis = false;
          const double period = s.domain_extent_comoving[d];
          for (const double shift : {-1.0, 0.0, 1.0}) {
            if (shift != 0.0 && (!periodic_box || !(period > 0.0))) continue;
            const double a0 = origin(r, d) + shift * period;
            const double a1 = a0 + width(r, d) * dim(r, d);
            axis = axis || (a1 > lo[d] && a0 < hi[d]);
          }
          overlaps = axis;
        }
        if (!overlaps) continue;
        m_records.push_back(RecordInfo{r, {}});
        m_owner.push_back(rank);
      }
    }
    m_recv_slots.assign(static_cast<std::size_t>(s.mpi->worldSize()), {});
    m_send_cells.assign(static_cast<std::size_t>(s.mpi->worldSize()), {});
  }
  // A01-10 / A04-07 bucket index over local AND retained remote records.
  // The incidence total is counted (checked) BEFORE the entry array is
  // allocated, and entries are placed with the offsets themselves as write
  // cursors (shifted back afterwards), so the construction peak equals the
  // retained layout counted by constructionBytes (no temporary cursor copy).
  // Cost scales with record-bucket incidences and bucket occupancy, not
  // strictly O(records) for pathological tilings.
  m_bucket_grid = bucketGridOf(m_records);
  const std::uint64_t bucket_count = m_bucket_grid.buckets();
  if (bucket_count >= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("RadiationTopology: bucket count exceeds size_t");
  }
  m_bucket_offsets.assign(static_cast<std::size_t>(bucket_count) + 1U, 0U);
  const auto bucket_id = [&](std::uint32_t i, std::uint32_t j, std::uint32_t k) {
    return (static_cast<std::size_t>(k) * m_bucket_grid.count[1] + j) * m_bucket_grid.count[0] + i;
  };
  std::uint64_t incidences = 0U;
  for (const RecordInfo& info : m_records) {
    const auto range = bucketRange(m_bucket_grid, info.record);
    for (std::uint32_t k = range[2]; k <= range[5]; ++k)
      for (std::uint32_t j = range[1]; j <= range[4]; ++j)
        for (std::uint32_t i = range[0]; i <= range[3]; ++i) {
          ++m_bucket_offsets[bucket_id(i, j, k) + 1U];
          if (++incidences == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("RadiationTopology: record-bucket incidences overflow");
          }
        }
  }
  for (std::size_t b = 1; b < m_bucket_offsets.size(); ++b) {
    if (m_bucket_offsets[b - 1U] > std::numeric_limits<std::uint64_t>::max() - m_bucket_offsets[b]) {
      throw std::overflow_error("RadiationTopology: bucket prefix sum overflow");
    }
    m_bucket_offsets[b] += m_bucket_offsets[b - 1U];
  }
  if (m_bucket_offsets.back() != incidences ||
      incidences > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::logic_error("RadiationTopology: bucket incidence count mismatch");
  }
  m_bucket_records.assign(static_cast<std::size_t>(incidences), 0U);
  for (std::uint32_t ri = 0; ri < m_records.size(); ++ri) {
    const auto range = bucketRange(m_bucket_grid, m_records[ri].record);
    for (std::uint32_t k = range[2]; k <= range[5]; ++k)
      for (std::uint32_t j = range[1]; j <= range[4]; ++j)
        for (std::uint32_t i = range[0]; i <= range[3]; ++i) {
          m_bucket_records[static_cast<std::size_t>(m_bucket_offsets[bucket_id(i, j, k)]++)] = ri;
        }
  }
  for (std::size_t b = m_bucket_offsets.size() - 1U; b > 0U; --b) m_bucket_offsets[b] = m_bucket_offsets[b - 1U];
  m_bucket_offsets[0] = 0U;
  const bool periodic = s.boundary == core::RtBoundaryConfig::kPeriodic;
  std::uint64_t cursor = 0U;
  for (std::size_t li = 0; li < m_local_count; ++li) {
    RecordInfo& info = m_records[li];
    for (int a = 0; a < 3; ++a) {
      int u = 0;
      int v = 0;
      transverse(a, u, v);
      info.slab_offset[a] = cursor;
      cursor += 4ULL * dim(info.record, u) * dim(info.record, v);  // 2 sides x 2 layers
    }
  }
  m_ghosts.resize(cursor);
  std::unordered_map<std::uint64_t, std::uint32_t> slot_of;  // (record << 32 | cell) -> halo slot
  const auto slotFor = [&](std::uint32_t record, std::uint32_t cell) {
    const std::uint64_t key = (static_cast<std::uint64_t>(record) << 32U) | cell;
    const auto it = slot_of.find(key);
    if (it != slot_of.end()) return it->second;
    const auto slot = static_cast<std::uint32_t>(m_slot_source.size());
    m_slot_source.emplace_back(record, cell);
    m_recv_slots.at(static_cast<std::size_t>(m_owner[record])).push_back(slot);
    slot_of.emplace(key, slot);
    return slot;
  };
  for (std::uint32_t ri = 0; ri < m_local_count; ++ri) {
    const core::RadiationPatchRecord& r = m_records[ri].record;
    for (int a = 0; a < 3; ++a) {
      int ua = 0;
      int va = 0;
      transverse(a, ua, va);
      for (int side = 0; side < 2; ++side) {
        for (int layer = 0; layer < 2; ++layer) {
          for (std::uint32_t iu = 0; iu < dim(r, ua); ++iu) {
            for (std::uint32_t iv = 0; iv < dim(r, va); ++iv) {
              const std::int64_t ia = side == 0 ? -1 - layer : static_cast<std::int64_t>(dim(r, a)) + layer;
              Vec3 p{};
              p[a] = origin(r, a) + (static_cast<double>(ia) + 0.5) * width(r, a);
              p[ua] = origin(r, ua) + (iu + 0.5) * width(r, ua);
              p[va] = origin(r, va) + (iv + 0.5) * width(r, va);
              GhostSource g;
              bool outside = false;
              for (int d = 0; d < 3; ++d) {
                const double lo = s.domain_origin_comoving[d];
                const double hi = lo + s.domain_extent_comoving[d];
                if (s.domain_extent_comoving[d] > 0.0 && (p[d] < lo || p[d] > hi)) {
                  if (periodic) {
                    p[d] -= s.domain_extent_comoving[d] * std::floor((p[d] - lo) / s.domain_extent_comoving[d]);
                  } else {
                    outside = true;
                  }
                }
              }
              auto interior_cell = [&](std::int64_t along) {
                std::uint32_t idx[3] = {0U, 0U, 0U};
                idx[a] = static_cast<std::uint32_t>(along);
                idx[ua] = iu;
                idx[va] = iv;
                return cellIndex(r, idx[0], idx[1], idx[2]);
              };
              if (outside) {
                if (s.boundary == core::RtBoundaryConfig::kReflecting) {
                  g.kind = GhostSource::Kind::kReflecting;
                  g.reflect_axis = static_cast<std::int8_t>(a);
                  g.record = ri;
                  g.cells[0] = interior_cell(side == 0 ? layer : static_cast<std::int64_t>(dim(r, a)) - 1 - layer);
                } else {
                  g.kind = GhostSource::Kind::kOutflow;
                  g.record = ri;
                  g.cells[0] = interior_cell(side == 0 ? 0 : static_cast<std::int64_t>(dim(r, a)) - 1);
                }
              } else {
                const std::int64_t q = findContainingRecord(p, r.level);
                if (q < 0) throw std::runtime_error("RadiationTopology: leaf tiling has a gap at a ghost cell");
                const core::RadiationPatchRecord& rq = m_records[static_cast<std::size_t>(q)].record;
                auto cell_of = [&](const core::RadiationPatchRecord& rr, const Vec3& pt) {
                  std::uint32_t idx[3];
                  for (int d = 0; d < 3; ++d) {
                    const double t = (pt[d] - origin(rr, d)) / width(rr, d);
                    idx[d] = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
                        static_cast<std::int64_t>(std::floor(t)), 0, static_cast<std::int64_t>(dim(rr, d)) - 1));
                  }
                  return cellIndex(rr, idx[0], idx[1], idx[2]);
                };
                if (static_cast<std::size_t>(q) >= m_local_count) {
                  // F01 remote source: halo slots on the owner rank.
                  g.kind = GhostSource::Kind::kRemote;
                  g.record = static_cast<std::uint32_t>(q);
                  if (rq.level == r.level) {
                    g.relation = 0U;
                    g.cells[0] = slotFor(static_cast<std::uint32_t>(q), cell_of(rq, p));
                  } else if (rq.level < r.level) {
                    if (r.level - rq.level != 1) throw std::runtime_error("RadiationTopology: tiling is not 2:1 balanced");
                    g.relation = 1U;
                    g.cells[0] = slotFor(static_cast<std::uint32_t>(q), cell_of(rq, p));
                  } else {
                    if (rq.level - r.level != 1) throw std::runtime_error("RadiationTopology: tiling is not 2:1 balanced");
                    g.relation = 2U;
                    g.cell_count = 8U;
                    std::uint32_t n = 0U;
                    for (int cx = -1; cx <= 1; cx += 2) {
                      for (int cy = -1; cy <= 1; cy += 2) {
                        for (int cz = -1; cz <= 1; cz += 2) {
                          const Vec3 pc{p[0] + 0.25 * cx * width(r, 0), p[1] + 0.25 * cy * width(r, 1),
                                        p[2] + 0.25 * cz * width(r, 2)};
                          const std::int64_t qc = findContainingRecord(pc, rq.level);
                          if (qc < 0 || static_cast<std::size_t>(qc) < m_local_count) {
                            throw std::runtime_error(
                                "RadiationTopology: ratio-2 children of a ghost mix local and remote owners");
                          }
                          g.cells[n++] = slotFor(static_cast<std::uint32_t>(qc),
                                                 cell_of(m_records[static_cast<std::size_t>(qc)].record, pc));
                        }
                      }
                    }
                    if (layer == 0) {
                      std::uint32_t idx[3];
                      idx[a] = side == 0 ? 0U : dim(r, a) - 1U;
                      idx[ua] = iu;
                      idx[va] = iv;
                      m_coarse_fine_faces.push_back(faceKey(ri, cellIndex(r, idx[0], idx[1], idx[2]), a, side));
                    }
                  }
                } else if (rq.level == r.level) {
                  g.kind = GhostSource::Kind::kSameLevel;
                  g.record = static_cast<std::uint32_t>(q);
                  g.cells[0] = cell_of(rq, p);
                } else if (rq.level < r.level) {
                  if (r.level - rq.level != 1) throw std::runtime_error("RadiationTopology: tiling is not 2:1 balanced");
                  g.kind = GhostSource::Kind::kCoarser;
                  g.record = static_cast<std::uint32_t>(q);
                  g.cells[0] = cell_of(rq, p);
                } else {
                  if (rq.level - r.level != 1) throw std::runtime_error("RadiationTopology: tiling is not 2:1 balanced");
                  // Eight ratio-2 children of the ghost cell; all must lie in
                  // ONE finer record for this pass-01 representation.
                  g.kind = GhostSource::Kind::kFiner;
                  g.record = static_cast<std::uint32_t>(q);
                  g.cell_count = 8U;
                  std::uint32_t n = 0U;
                  for (int cx = -1; cx <= 1; cx += 2) {
                    for (int cy = -1; cy <= 1; cy += 2) {
                      for (int cz = -1; cz <= 1; cz += 2) {
                        const Vec3 pc{p[0] + 0.25 * cx * width(r, 0), p[1] + 0.25 * cy * width(r, 1),
                                      p[2] + 0.25 * cz * width(r, 2)};
                        if (findContainingRecord(pc, rq.level) != q) {
                          throw std::runtime_error(
                              "RadiationTopology: ratio-2 children of a coarse ghost span several fine records");
                        }
                        g.cells[n++] = cell_of(rq, pc);
                      }
                    }
                  }
                  if (layer == 0) {
                    std::uint32_t idx[3];
                    idx[a] = side == 0 ? 0U : dim(r, a) - 1U;
                    idx[ua] = iu;
                    idx[va] = iv;
                    m_coarse_fine_faces.push_back(faceKey(ri, cellIndex(r, idx[0], idx[1], idx[2]), a, side));
                  }
                }
              }
              const std::uint64_t slab = m_records[ri].slab_offset[a] +
                  (static_cast<std::uint64_t>(side * 2 + layer) * dim(r, ua) + iu) * dim(r, va) + iv;
              m_ghosts[slab] = g;
            }
          }
        }
      }
    }
  }
  std::sort(m_coarse_fine_faces.begin(), m_coarse_fine_faces.end());
  if (m_mpi != nullptr) {
    // F01 request exchange (once per topology): each rank tells every owner
    // which (patch_id, cell) values it needs, in slot order.
    const std::size_t world = static_cast<std::size_t>(m_mpi->worldSize());
    std::vector<std::vector<std::uint8_t>> requests(world);
    for (std::size_t rank = 0; rank < world; ++rank) {
      for (const std::uint32_t slot : m_recv_slots[rank]) {
        const auto [record, cell] = m_slot_source[slot];
        putPod(requests[rank], m_records[record].record.patch_id);
        putPod(requests[rank], cell);
      }
    }
    const auto received = parallel::exchangeBoundedAlltoallBytes(*m_mpi, requests);
    for (std::size_t rank = 0; rank < world && rank < received.size(); ++rank) {
      std::size_t offset = 0;
      while (offset < received[rank].size()) {
        const auto patch_id = getPod<std::uint64_t>(received[rank], offset);
        const auto cell = getPod<std::uint32_t>(received[rank], offset);
        const std::int64_t local = localRecordByPatchId(patch_id);
        if (local < 0 || cell >= ncell(m_records[static_cast<std::size_t>(local)].record)) {
          throw std::runtime_error("RadiationTopology: halo request for a cell this rank does not own");
        }
        m_send_cells[rank].emplace_back(static_cast<std::uint32_t>(local), cell);
      }
    }
    m_halo.assign(m_slot_source.size() * m_groups * 4U, 0.0);
  }
}

std::int64_t RadiationTopology::localRecordByPatchId(std::uint64_t patch_id) const {
  for (std::size_t i = 0; i < m_local_count; ++i) {
    if (m_records[i].record.patch_id == patch_id) return static_cast<std::int64_t>(i);
  }
  return -1;
}

void RadiationTopology::exchangeHalo(const RadiationWorkState& st, std::uint32_t groups) const {
  if (m_mpi == nullptr) return;
  if (groups != m_groups) throw std::logic_error("RadiationTopology: halo group count mismatch");
  const std::size_t world = static_cast<std::size_t>(m_mpi->worldSize());
  std::vector<std::vector<std::uint8_t>> payloads(world);
  for (std::size_t rank = 0; rank < world; ++rank) {
    payloads[rank].reserve(m_send_cells[rank].size() * groups * 4U * sizeof(double));
    for (const auto& [record, cell] : m_send_cells[rank]) {
      const core::RadiationPatchRecord& r = m_records[record].record;
      for (std::uint32_t g = 0; g < groups; ++g) {
        const std::size_t k = r.value_offset + static_cast<std::size_t>(g) * ncell(r) + cell;
        putPod(payloads[rank], st.e[k]);
        putPod(payloads[rank], st.gx[k]);
        putPod(payloads[rank], st.gy[k]);
        putPod(payloads[rank], st.gz[k]);
      }
    }
  }
  const auto received = parallel::exchangeBoundedAlltoallBytes(*m_mpi, payloads);
  for (std::size_t rank = 0; rank < world; ++rank) {
    const std::size_t expected = m_recv_slots[rank].size() * groups * 4U * sizeof(double);
    if (rank >= received.size() || received[rank].size() != expected) {
      throw std::runtime_error("RadiationTopology: halo payload size mismatch");
    }
    std::size_t offset = 0;
    for (const std::uint32_t slot : m_recv_slots[rank]) {
      for (std::uint32_t g = 0; g < groups; ++g) {
        for (int q = 0; q < 4; ++q) m_halo[(static_cast<std::size_t>(slot) * groups + g) * 4U + q] = getPod<double>(received[rank], offset);
      }
    }
  }
}

std::int64_t RadiationTopology::findContainingRecord(const std::array<double, 3>& p, int preferred_level) const {
  std::int64_t best = -1;
  if (m_records.empty()) return best;
  std::array<std::uint32_t, 3> cell{};
  for (int d = 0; d < 3; ++d) {
    const double t = (p[d] - m_bucket_grid.origin[d]) / m_bucket_grid.width[d];
    if (!(t >= 0.0) || t >= static_cast<double>(m_bucket_grid.count[d])) return best;
    cell[static_cast<std::size_t>(d)] = static_cast<std::uint32_t>(t);
  }
  const std::size_t bucket =
      (static_cast<std::size_t>(cell[2]) * m_bucket_grid.count[1] + cell[1]) * m_bucket_grid.count[0] + cell[0];
  for (std::uint64_t e = m_bucket_offsets[bucket]; e < m_bucket_offsets[bucket + 1U]; ++e) {
    const std::size_t i = m_bucket_records[e];
    const core::RadiationPatchRecord& r = m_records[i].record;
    bool inside = true;
    for (int d = 0; d < 3 && inside; ++d) {
      const double lo = origin(r, d);
      const double hi = lo + width(r, d) * dim(r, d);
      inside = p[d] > lo && p[d] < hi;
    }
    if (inside) {
      if (r.level == preferred_level) return static_cast<std::int64_t>(i);
      best = static_cast<std::int64_t>(i);
    }
  }
  return best;
}

const RadiationTopology::GhostSource& RadiationTopology::ghost(std::uint32_t record, int axis, int side, int layer,
                                                               std::uint32_t u, std::uint32_t v) const {
  const core::RadiationPatchRecord& r = m_records[record].record;
  int ua = 0;
  int va = 0;
  transverse(axis, ua, va);
  const std::uint64_t slab = m_records[record].slab_offset[axis] +
      (static_cast<std::uint64_t>(side * 2 + layer) * dim(r, ua) + u) * dim(r, va) + v;
  return m_ghosts[slab];
}

bool RadiationTopology::faceIsCoarseFine(std::uint32_t record, std::uint32_t cell, int axis, int side) const {
  return std::binary_search(m_coarse_fine_faces.begin(), m_coarse_fine_faces.end(), faceKey(record, cell, axis, side));
}

RadiationLevelSolver::RadiationLevelSolver(const core::RadiationMomentSoa& moments, const RadiationTopology& topology,
                                           RadiationTransportSettings settings)
    : m_moments(moments), m_topology(topology), m_settings(settings), m_groups(moments.group_count) {
  if (!(m_settings.c_hat_code > 0.0)) throw std::invalid_argument("RadiationLevelSolver: c_hat must be > 0");
}

double RadiationLevelSolver::stableTimeStep(double cfl, double a) const {
  double best = std::numeric_limits<double>::infinity();
  for (const core::RadiationPatchRecord& r : m_moments.patches) {
    const double s = m_settings.c_hat_code *
        (1.0 / (a * r.cell_width_x_comoving) + 1.0 / (a * r.cell_width_y_comoving) + 1.0 / (a * r.cell_width_z_comoving));
    best = std::min(best, cfl / s);
  }
  return best;
}

bool RadiationLevelSolver::admissible(const RadiationWorkState& st, std::uint64_t& bad) const {
  bad = 0U;
  for (std::size_t i = 0; i < st.size(); ++i) {
    const M1State m{st.e[i], {st.gx[i], st.gy[i], st.gz[i]}};
    if (!m1Admissible(m, m_settings.c_hat_code, 1.0e-12)) ++bad;
  }
  return bad == 0U;
}

bool RadiationLevelSolver::transportRate(const RadiationWorkState& st, double inv_a, bool first_order,
                                         RadiationWorkState& rate, RadiationStageDiagnostics& diag) const {
  const double c = m_settings.c_hat_code;
  const auto& recs = m_moments.patches;
  rate.resize(st.size());
  using Kind = RadiationTopology::GhostSource::Kind;
  // Value of (record, group, cell) or of a ghost slab entry.
  auto load = [&](std::uint32_t ri, std::uint32_t g, std::uint32_t cell) {
    const core::RadiationPatchRecord& r = recs[ri];
    const std::size_t k = r.value_offset + static_cast<std::size_t>(g) * ncell(r) + cell;
    return M1State{st.e[k], {st.gx[k], st.gy[k], st.gz[k]}};
  };
  // F01: refresh remote ghost sources first (collective on every rank).
  m_topology.exchangeHalo(st, m_groups);
  auto ghostValue = [&](const RadiationTopology::GhostSource& gs, std::uint32_t g) {
    if (gs.kind == Kind::kRemote) {
      M1State sum{};
      for (std::uint32_t n = 0; n < gs.cell_count; ++n) {
        const auto v = m_topology.haloSlot(gs.cells[n], g);
        sum.energy += v[0] / gs.cell_count;
        for (int d = 0; d < 3; ++d) sum.flux[d] += v[1 + d] / gs.cell_count;
      }
      return sum;
    }
    if (gs.kind == Kind::kFiner) {
      M1State sum{};
      for (std::uint32_t n = 0; n < gs.cell_count; ++n) {
        const M1State m = load(gs.record, g, gs.cells[n]);
        sum.energy += m.energy / gs.cell_count;
        for (int d = 0; d < 3; ++d) sum.flux[d] += m.flux[d] / gs.cell_count;
      }
      return sum;
    }
    M1State m = load(gs.record, g, gs.cells[0]);
    if (gs.kind == Kind::kReflecting) m.flux[gs.reflect_axis] = -m.flux[gs.reflect_axis];
    return m;
  };
  // Cell along axis a at signed index ia (others fixed), in or out of record.
  auto valueAlong = [&](std::uint32_t ri, std::uint32_t g, int a, std::int64_t ia, std::uint32_t iu, std::uint32_t iv,
                        int ua, int va) {
    const core::RadiationPatchRecord& r = recs[ri];
    const std::int64_t n = dim(r, a);
    if (ia >= 0 && ia < n) {
      std::uint32_t idx[3];
      idx[a] = static_cast<std::uint32_t>(ia);
      idx[ua] = iu;
      idx[va] = iv;
      return load(ri, g, cellIndex(r, idx[0], idx[1], idx[2]));
    }
    const int side = ia < 0 ? 0 : 1;
    const int layer = ia < 0 ? static_cast<int>(-1 - ia) : static_cast<int>(ia - n);
    return ghostValue(m_topology.ghost(ri, a, side, std::min(layer, 1), iu, iv), g);
  };
  auto reconstruct = [&](const M1State& l, const M1State& m, const M1State& r, M1State& minus, M1State& plus) {
    if (first_order) {
      minus = m;
      plus = m;
      return;
    }
    M1State half{};
    half.energy = 0.5 * mcSlope(l.energy, m.energy, r.energy);
    for (int d = 0; d < 3; ++d) half.flux[d] = 0.5 * mcSlope(l.flux[d], m.flux[d], r.flux[d]);
    M1State neg{-half.energy, {-half.flux[0], -half.flux[1], -half.flux[2]}};
    const double theta = std::min(m1AdmissibleFraction(m, half, c), m1AdmissibleFraction(m, neg, c));
    plus.energy = m.energy + theta * half.energy;
    minus.energy = m.energy - theta * half.energy;
    for (int d = 0; d < 3; ++d) {
      plus.flux[d] = m.flux[d] + theta * half.flux[d];
      minus.flux[d] = m.flux[d] - theta * half.flux[d];
    }
  };
  bool finite = true;
  auto riemann = [&](const M1State& left, const M1State& right, int a) {
    const auto fl = m1PhysicalFlux(left, a, c);
    const auto fr = m1PhysicalFlux(right, a, c);
    const std::array<double, 4> ul{left.energy, left.flux[0], left.flux[1], left.flux[2]};
    const std::array<double, 4> ur{right.energy, right.flux[0], right.flux[1], right.flux[2]};
    std::array<double, 4> f{};
    const bool use_hll = !first_order && m_settings.riemann == core::RtRiemannSolverConfig::kHll;
    if (use_hll) {
      const M1WaveSpeeds sl = m1WaveSpeeds(left, a, c);
      const M1WaveSpeeds sr = m1WaveSpeeds(right, a, c);
      const double s_l = std::min(sl.min, sr.min);
      const double s_r = std::max(sl.max, sr.max);
      if (s_l >= 0.0) return fl;
      if (s_r <= 0.0) return fr;
      bool ok = s_r > s_l;
      for (int q = 0; q < 4 && ok; ++q) {
        f[q] = (s_r * fl[q] - s_l * fr[q] + s_l * s_r * (ur[q] - ul[q])) / (s_r - s_l);
        ok = std::isfinite(f[q]);
      }
      if (ok) return f;
      ++diag.hll_fallback_faces;
    }
    for (int q = 0; q < 4; ++q) {
      f[q] = 0.5 * (fl[q] + fr[q]) - 0.5 * c * (ur[q] - ul[q]);
      if (!std::isfinite(f[q])) finite = false;
    }
    return f;
  };
  // Face flux between signed cells (ia-1, ia) along a.
  auto faceFlux = [&](std::uint32_t ri, std::uint32_t g, int a, std::int64_t ia, std::uint32_t iu, std::uint32_t iv,
                      int ua, int va) {
    const M1State lm2 = valueAlong(ri, g, a, ia - 2, iu, iv, ua, va);
    const M1State lm1 = valueAlong(ri, g, a, ia - 1, iu, iv, ua, va);
    const M1State l0 = valueAlong(ri, g, a, ia, iu, iv, ua, va);
    const M1State lp1 = valueAlong(ri, g, a, ia + 1, iu, iv, ua, va);
    M1State left_minus, left_plus, right_minus, right_plus;
    reconstruct(lm2, lm1, l0, left_minus, left_plus);
    reconstruct(lm1, l0, lp1, right_minus, right_plus);
    return riemann(left_plus, right_minus, a);
  };

  // Pre-pass: fine fluxes on coarse/fine faces, accumulated into the coarse
  // register (area ratio 1/4 for ratio-2 refinement).
  std::map<std::pair<std::uint64_t, std::uint32_t>, std::array<double, 4>> reg;
  // F01 cross-rank reflux: fine faces whose coarse neighbour is remote send
  // their quarter-area contributions to the coarse owner.
  std::vector<std::vector<std::uint8_t>> outbound;
  if (m_topology.distributed()) outbound.assign(static_cast<std::size_t>(m_settings.mpi->worldSize()), {});
  for (std::uint32_t ri = 0; ri < recs.size(); ++ri) {
    const core::RadiationPatchRecord& r = recs[ri];
    for (int a = 0; a < 3; ++a) {
      int ua = 0;
      int va = 0;
      transverse(a, ua, va);
      for (int side = 0; side < 2; ++side) {
        for (std::uint32_t iu = 0; iu < dim(r, ua); ++iu) {
          for (std::uint32_t iv = 0; iv < dim(r, va); ++iv) {
            const auto& gs = m_topology.ghost(ri, a, side, 0, iu, iv);
            if (gs.kind == Kind::kRemote && gs.relation == 1U) {
              const auto [coarse_record, coarse_cell] = m_topology.slotSource(gs.cells[0]);
              const int owner = m_topology.recordOwner(coarse_record);
              const std::uint64_t coarse_patch = m_topology.recordAt(coarse_record).patch_id;
              for (std::uint32_t g = 0; g < m_groups; ++g) {
                const std::int64_t face = side == 0 ? 0 : static_cast<std::int64_t>(dim(r, a));
                const auto f = faceFlux(ri, g, a, face, iu, iv, ua, va);
                auto& out = outbound.at(static_cast<std::size_t>(owner));
                putPod(out, coarse_patch);
                putPod(out, coarse_cell);
                putPod(out, static_cast<std::int32_t>(a));
                putPod(out, static_cast<std::int32_t>(1 - side));
                putPod(out, g);
                for (int q = 0; q < 4; ++q) putPod(out, 0.25 * f[q]);
              }
              continue;
            }
            if (gs.kind != Kind::kCoarser) continue;
            for (std::uint32_t g = 0; g < m_groups; ++g) {
              const std::int64_t face = side == 0 ? 0 : static_cast<std::int64_t>(dim(r, a));
              const auto f = faceFlux(ri, g, a, face, iu, iv, ua, va);
              const auto key = std::make_pair(faceKey(gs.record, gs.cells[0], a, 1 - side), g);
              auto& acc = reg[key];
              for (int q = 0; q < 4; ++q) acc[q] += 0.25 * f[q];
            }
          }
        }
      }
    }
  }
  if (m_topology.distributed()) {
    const auto inbound = parallel::exchangeBoundedAlltoallBytes(*m_settings.mpi, outbound);
    for (const auto& bytes : inbound) {
      std::size_t offset = 0;
      while (offset < bytes.size()) {
        const auto patch = getPod<std::uint64_t>(bytes, offset);
        const auto cell = getPod<std::uint32_t>(bytes, offset);
        const auto axis = getPod<std::int32_t>(bytes, offset);
        const auto side = getPod<std::int32_t>(bytes, offset);
        const auto g = getPod<std::uint32_t>(bytes, offset);
        const std::int64_t local = m_topology.localRecordByPatchId(patch);
        if (local < 0) throw std::runtime_error("RadiationLevelSolver: reflux contribution for a non-local coarse record");
        auto& acc = reg[std::make_pair(faceKey(static_cast<std::uint32_t>(local), cell, axis, side), g)];
        for (int q = 0; q < 4; ++q) acc[q] += getPod<double>(bytes, offset);
      }
    }
  }
  // Main pass: divergence per record with shared/replaced faces.
  for (std::uint32_t ri = 0; ri < recs.size(); ++ri) {
    const core::RadiationPatchRecord& r = recs[ri];
    for (std::uint32_t g = 0; g < m_groups; ++g) {
      const std::size_t base = r.value_offset + static_cast<std::size_t>(g) * ncell(r);
      for (std::uint32_t c0 = 0; c0 < ncell(r); ++c0) {
        rate.e[base + c0] = 0.0;
        rate.gx[base + c0] = 0.0;
        rate.gy[base + c0] = 0.0;
        rate.gz[base + c0] = 0.0;
      }
      for (int a = 0; a < 3; ++a) {
        int ua = 0;
        int va = 0;
        transverse(a, ua, va);
        const double factor = inv_a / width(r, a);
        for (std::uint32_t iu = 0; iu < dim(r, ua); ++iu) {
          for (std::uint32_t iv = 0; iv < dim(r, va); ++iv) {
            for (std::int64_t face = 0; face <= static_cast<std::int64_t>(dim(r, a)); ++face) {
              std::array<double, 4> f{};
              const int side = face == 0 ? 0 : 1;
              bool replaced = false;
              if (face == 0 || face == static_cast<std::int64_t>(dim(r, a))) {
                std::uint32_t idx[3];
                idx[a] = face == 0 ? 0U : dim(r, a) - 1U;
                idx[ua] = iu;
                idx[va] = iv;
                const std::uint32_t cell = cellIndex(r, idx[0], idx[1], idx[2]);
                if (m_topology.faceIsCoarseFine(ri, cell, a, side)) {
                  const auto it = reg.find(std::make_pair(faceKey(ri, cell, a, side), g));
                  if (it == reg.end()) throw std::logic_error("RadiationLevelSolver: missing fine flux register");
                  f = it->second;
                  replaced = true;
                }
              }
              if (!replaced) f = faceFlux(ri, g, a, face, iu, iv, ua, va);
              if (face == 0 || face == static_cast<std::int64_t>(dim(r, a))) {
                const auto& gs = m_topology.ghost(ri, a, side, 0, iu, iv);
                if (gs.kind == Kind::kOutflow || gs.kind == Kind::kReflecting) {
                  const double area = width(r, ua) * width(r, va);
                  diag.boundary_energy_outflow_code += (side == 1 ? f[0] : -f[0]) * area;
                }
              }
              auto apply = [&](std::int64_t cell_along, double sign) {
                if (cell_along < 0 || cell_along >= static_cast<std::int64_t>(dim(r, a))) return;
                std::uint32_t idx[3];
                idx[a] = static_cast<std::uint32_t>(cell_along);
                idx[ua] = iu;
                idx[va] = iv;
                const std::size_t k = base + cellIndex(r, idx[0], idx[1], idx[2]);
                rate.e[k] += sign * factor * f[0];
                rate.gx[k] += sign * factor * f[1];
                rate.gy[k] += sign * factor * f[2];
                rate.gz[k] += sign * factor * f[3];
              };
              apply(face - 1, -1.0);  // flux leaves the left cell
              apply(face, +1.0);      // and enters the right cell
            }
          }
        }
      }
    }
  }
  return finite;
}

}  // namespace cosmosim::radiation
