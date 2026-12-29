#include "cosmosim/radiation/radiation_transport.hpp"

#include <algorithm>
#include <unordered_map>
#include <cstring>
#include <exception>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <map>
#include <utility>

#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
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

// First-order (global Lax-Friedrichs, wave speed c) flux, split by the side
// that sends it: flux = P(left) - M(right), with P, M = (c U +- A(U)) / 2 and
// A the M1 physical flux. Both are admissible states for an admissible U, but
// the subtraction can cancel almost completely (a beam leaving the receiver)
// and leave only round-off of the sender in E and F independently, far outside
// the light cone of a much fainter receiver. Put each half back on the cone:
// it is a property of the sender alone, so both sides of the face see the same.
[[nodiscard]] std::array<double, 4> firstOrderHalfFlux(const M1State& st, int axis, double c,
                                                       double direction) noexcept {
  const auto a = m1PhysicalFlux(st, axis, c);
  const std::array<double, 4> u{st.energy, st.flux[0], st.flux[1], st.flux[2]};
  std::array<double, 4> h{};
  for (int q = 0; q < 4; ++q) h[q] = 0.5 * (c * u[q] + direction * a[q]);
  if (h[0] <= 0.0) return {};
  const double norm = std::hypot(h[1], h[2], h[3]);
  const double limit = c * h[0];
  if (norm > limit) {
    for (int q = 1; q < 4; ++q) h[q] *= limit / norm;
  }
  return h;
}

// What a face adds to the cell on each side of it (per unit area over width).
struct FaceGain {
  std::array<double, 4> left{};
  std::array<double, 4> right{};
};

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

void RadiationTopology::buildGhosts(const RadiationTransportSettings& s, int /*world_rank*/) {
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
                    if (layer == 0) ++m_remote_fine_faces;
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
                          if (qc < 0 || m_records[static_cast<std::size_t>(qc)].record.level != rq.level) {
                            throw std::runtime_error("RadiationTopology: ratio-2 child of a ghost not found");
                          }
                          // A05-08: local children of a mixed-ownership ghost
                          // use self slots (filled from the local state).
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
                      ++m_remote_coarse_faces;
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
                  // Eight ratio-2 children of the ghost cell. When they all
                  // lie in ONE local finer record the direct kFiner form is
                  // used; otherwise (children in several records, local
                  // and/or remote: A05-08 mixed ownership) every child is
                  // read through a halo or self slot (kRemote, relation 2).
                  std::array<std::int64_t, 8> child{};
                  std::array<Vec3, 8> child_point{};
                  bool single = true;
                  bool any_remote = false;
                  std::uint32_t n = 0U;
                  for (int cx = -1; cx <= 1; cx += 2) {
                    for (int cy = -1; cy <= 1; cy += 2) {
                      for (int cz = -1; cz <= 1; cz += 2) {
                        const Vec3 pc{p[0] + 0.25 * cx * width(r, 0), p[1] + 0.25 * cy * width(r, 1),
                                      p[2] + 0.25 * cz * width(r, 2)};
                        const std::int64_t qc = findContainingRecord(pc, rq.level);
                        if (qc < 0 || m_records[static_cast<std::size_t>(qc)].record.level != rq.level) {
                          throw std::runtime_error("RadiationTopology: ratio-2 child of a coarse ghost not found");
                        }
                        single = single && qc == q;
                        any_remote = any_remote || static_cast<std::size_t>(qc) >= m_local_count;
                        child_point[n] = pc;
                        child[n++] = qc;
                      }
                    }
                  }
                  g.record = static_cast<std::uint32_t>(q);
                  g.cell_count = 8U;
                  if (single) {
                    g.kind = GhostSource::Kind::kFiner;
                    for (std::uint32_t m = 0; m < 8U; ++m) g.cells[m] = cell_of(rq, child_point[m]);
                  } else {
                    g.kind = GhostSource::Kind::kRemote;
                    g.relation = 2U;
                    for (std::uint32_t m = 0; m < 8U; ++m) {
                      const auto qc = static_cast<std::uint32_t>(child[m]);
                      g.cells[m] = slotFor(qc, cell_of(m_records[qc].record, child_point[m]));
                    }
                  }
                  if (layer == 0) {
                    std::uint32_t idx[3];
                    idx[a] = side == 0 ? 0U : dim(r, a) - 1U;
                    idx[ua] = iu;
                    idx[va] = iv;
                    m_coarse_fine_faces.push_back(faceKey(ri, cellIndex(r, idx[0], idx[1], idx[2]), a, side));
                    if (any_remote) ++m_remote_coarse_faces;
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
}

RadiationTopology::RadiationTopology(const core::RadiationMomentSoa& moments, const RadiationTransportSettings& s)
    : m_settings(s) {
  // Continuation v03 (A05-05/A05-06/A05-08): construction is split into
  // collective-safe phases. Every rank-local admission, validation, count and
  // reservation runs in a LOCAL phase whose verdict is agreed by all ranks
  // before the next collective (metadata allgather, request alltoall). A
  // failure on any rank makes EVERY rank throw at the same phase boundary, so
  // no peer is left inside a collective and nothing outside the (unfinished)
  // topology was mutated. Memory: each phase reserves its exact counted bytes
  // (checked arithmetic) in the governor BEFORE allocating; the leases live
  // as long as the topology (continuous lease, no handoff gap).
  const bool dist = s.mpi != nullptr && s.mpi->isEnabled() && s.mpi->worldSize() > 1;
  const int world_rank = s.mpi != nullptr ? s.mpi->worldRank() : 0;
  const std::size_t world = dist ? static_cast<std::size_t>(s.mpi->worldSize()) : 1U;
  const auto agreeOrThrow = [&](const char* phase, const std::string& error) {
    bool ok = error.empty();
    if (dist) ok = s.mpi->allreduceMaxUint64(ok ? 0U : 1U) == 0U;
    if (!ok) {
      throw std::runtime_error(std::string("RadiationTopology: collective ") + phase + " refused" +
                               (error.empty() ? std::string(" on a peer rank") : ": " + error));
    }
  };
  const auto lease = [&](std::uint64_t bytes, const char* owner) {
    if (s.governor == nullptr || bytes == 0U) return;
    core::MemoryReservation r = s.governor->reserve(core::MemoryClass::kPhaseResident, bytes, owner);
    r.commit();
    m_leases.push_back(std::move(r));
  };
  using core::checkedMemoryBytesAdd;
  using core::checkedMemoryBytesMultiply;

  // Phase A (local): identity, local records, metadata payload.
  std::string error;
  std::vector<std::uint8_t> local;
  try {
    if (!moments.isConsistent()) throw std::invalid_argument("inconsistent radiation moments");
    m_groups = moments.group_count;
    const std::uint64_t record_bytes =
        checkedMemoryBytesMultiply(moments.patches.size(), sizeof(RecordInfo) + sizeof(int) + 16U, "RT records");
    const std::uint64_t payload_bytes =
        dist ? checkedMemoryBytesAdd(8U, checkedMemoryBytesMultiply(moments.patches.size(), kRemoteRecordBytes,
                                                                    "RT metadata"), "RT metadata")
             : 0U;
    lease(checkedMemoryBytesAdd(record_bytes, payload_bytes, "RT topology phase A"), "radiation.topology.records");
    m_records.reserve(moments.patches.size());
    for (const core::RadiationPatchRecord& rec : moments.patches) {
      if (rec.nx == 0U || rec.ny == 0U || rec.nz == 0U) throw std::invalid_argument("record without dimensions");
      RecordInfo info;
      info.record = rec;
      m_records.push_back(info);
    }
    m_local_count = m_records.size();
    m_owner.assign(m_local_count, world_rank);
    m_local_by_id.reserve(m_local_count);
    for (std::size_t i = 0; i < m_local_count; ++i) m_local_by_id.emplace_back(m_records[i].record.patch_id, i);
    std::sort(m_local_by_id.begin(), m_local_by_id.end());
    for (std::size_t i = 1; i < m_local_by_id.size(); ++i) {
      if (m_local_by_id[i].first == m_local_by_id[i - 1U].first) throw std::invalid_argument("duplicate patch id");
    }
    if (dist) {
      local.reserve(static_cast<std::size_t>(payload_bytes));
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
    }
  } catch (const std::exception& e) {
    error = e.what();
  }
  agreeOrThrow("metadata admission", error);

  // Collective 1: bounded metadata allgather (record METADATA only, never
  // moments). Global directory replication of metadata is admitted
  // explicitly here (A05-06): global_records x 136 B per rank for the gather
  // buffer, retained neighbours filtered below.
  std::vector<std::uint8_t> all;
  if (dist) {
    m_mpi = s.mpi;
    // The gather buffer is admitted from the agreed global record count
    // BEFORE the allgather allocates it.
    const std::uint64_t global_records = s.mpi->allreduceSumUint64(m_local_count);
    error.clear();
    try {
      lease(checkedMemoryBytesAdd(checkedMemoryBytesMultiply(world, 8U, "RT gather"),
                                  checkedMemoryBytesMultiply(global_records, kRemoteRecordBytes, "RT gather"),
                                  "RT gather"),
            "radiation.topology.gather");
    } catch (const std::exception& e) {
      error = e.what();
    }
    agreeOrThrow("metadata gather admission", error);
    all = s.mpi->allgatherBytesBounded(local);
    std::vector<std::uint8_t>().swap(local);
  }

  // Phase B (local): decode + filter, counted expanded topology, ghosts.
  error.clear();
  std::vector<std::vector<std::uint8_t>> requests;
  try {
    if (dist) {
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
      // Two passes: count the retained remote records (validated decode),
      // reserve, then append — the retained set is never grown unadmitted.
      for (int pass = 0; pass < 2; ++pass) {
        std::size_t offset = 0;
        std::uint64_t kept = 0U;
        std::vector<std::uint8_t> seen_rank(world, 0U);
        while (offset < all.size()) {
          const auto rank = getPod<std::uint32_t>(all, offset);
          const auto count = getPod<std::uint32_t>(all, offset);
          if (rank >= world || seen_rank[rank] != 0U) throw std::runtime_error("malformed metadata directory");
          seen_rank[rank] = 1U;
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
            if (r.nx == 0U || r.ny == 0U || r.nz == 0U || !(r.cell_width_x_comoving > 0.0) ||
                !(r.cell_width_y_comoving > 0.0) || !(r.cell_width_z_comoving > 0.0)) {
              throw std::runtime_error("malformed remote record metadata");
            }
            if (static_cast<int>(rank) == world_rank || m_local_count == 0U) continue;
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
            ++kept;
            if (pass == 1) {
              m_records.push_back(RecordInfo{r, {}});
              m_owner.push_back(static_cast<int>(rank));
            }
          }
        }
        if (pass == 0) {
          lease(checkedMemoryBytesMultiply(kept, sizeof(RecordInfo) + sizeof(int), "RT retained records"),
                "radiation.topology.retained");
          m_records.reserve(m_local_count + static_cast<std::size_t>(kept));
          m_owner.reserve(m_local_count + static_cast<std::size_t>(kept));
        }
      }
      std::vector<std::uint8_t>().swap(all);
    }
    m_recv_slots.assign(world, {});
    if (dist) m_send_cells.assign(world, {});
    // A01-10 / A04-07 bucket index over local AND retained remote records
    // (A05-06: counted from the EXPANDED record set, reserved before the
    // CSR arrays are allocated).
    m_bucket_grid = bucketGridOf(m_records);
    const std::uint64_t bucket_count = m_bucket_grid.buckets();
    if (bucket_count >= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error("bucket count exceeds size_t");
    }
    std::uint64_t incidences = 0U;
    for (const RecordInfo& info : m_records) {
      const auto range = bucketRange(m_bucket_grid, info.record);
      incidences = checkedMemoryBytesAdd(
          incidences,
          checkedMemoryBytesMultiply(checkedMemoryBytesMultiply(range[3] - range[0] + 1U, range[4] - range[1] + 1U,
                                                                "RT incidences"),
                                     range[5] - range[2] + 1U, "RT incidences"),
          "RT incidences");
    }
    if (incidences > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error("record-bucket incidences exceed size_t");
    }
    std::uint64_t ghosts = 0U;
    for (std::size_t li = 0; li < m_local_count; ++li) {
      for (int a = 0; a < 3; ++a) {
        int u = 0;
        int v = 0;
        transverse(a, u, v);
        ghosts = checkedMemoryBytesAdd(
            ghosts, checkedMemoryBytesMultiply(4U, checkedMemoryBytesMultiply(dim(m_records[li].record, u),
                                                                              dim(m_records[li].record, v), "RT slab"),
                                               "RT slab"),
            "RT ghosts");
      }
    }
    // Slots: at most 8 children per ghost; each slot costs its source pair,
    // its receive index, one map node (conservative 48 B) and 12 request bytes.
    const std::uint64_t slot_bound = checkedMemoryBytesMultiply(ghosts, 8U, "RT slots");
    std::uint64_t bytes = checkedMemoryBytesMultiply(bucket_count + 1U, sizeof(std::uint64_t), "RT buckets");
    bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(incidences, sizeof(std::uint32_t), "RT CSR"),
                                  "RT CSR");
    bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(ghosts, sizeof(GhostSource), "RT ghosts"),
                                  "RT ghosts");
    bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(ghosts / 2U, sizeof(std::uint64_t), "RT cf"),
                                  "RT cf faces");
    bytes = checkedMemoryBytesAdd(
        bytes, checkedMemoryBytesMultiply(slot_bound, 8U + 4U + 48U + (dist ? 12U : 0U), "RT slots"), "RT slots");
    lease(bytes, "radiation.topology.index");
    m_bucket_offsets.assign(static_cast<std::size_t>(bucket_count) + 1U, 0U);
    const auto bucket_id = [&](std::uint32_t i, std::uint32_t j, std::uint32_t k) {
      return (static_cast<std::size_t>(k) * m_bucket_grid.count[1] + j) * m_bucket_grid.count[0] + i;
    };
    for (const RecordInfo& info : m_records) {
      const auto range = bucketRange(m_bucket_grid, info.record);
      for (std::uint32_t k = range[2]; k <= range[5]; ++k)
        for (std::uint32_t j = range[1]; j <= range[4]; ++j)
          for (std::uint32_t i = range[0]; i <= range[3]; ++i) ++m_bucket_offsets[bucket_id(i, j, k) + 1U];
    }
    for (std::size_t b = 1; b < m_bucket_offsets.size(); ++b) m_bucket_offsets[b] += m_bucket_offsets[b - 1U];
    if (m_bucket_offsets.back() != incidences) throw std::logic_error("bucket incidence count mismatch");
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
    buildGhosts(s, world_rank);
    if (dist) {
      requests.assign(world, {});
      for (std::size_t rank = 0; rank < world; ++rank) {
        if (static_cast<int>(rank) == world_rank) continue;  // self slots are never requested
        requests[rank].reserve(m_recv_slots[rank].size() * 12U);
        for (const std::uint32_t slot : m_recv_slots[rank]) {
          const auto [record, cell] = m_slot_source[slot];
          putPod(requests[rank], m_records[record].record.patch_id);
          putPod(requests[rank], cell);
        }
      }
    }
  } catch (const std::exception& e) {
    error = e.what();
  }
  agreeOrThrow("topology construction", error);

  // Collective 2 (distributed): request exchange, then Phase C (local):
  // validated decode, independently counted halo/reflux capacities.
  std::vector<std::vector<std::uint8_t>> received;
  if (dist) received = parallel::exchangeBoundedAlltoallBytes(*m_mpi, requests);
  error.clear();
  try {
    std::uint64_t send_cells = 0U;
    for (std::size_t rank = 0; rank < received.size(); ++rank) {
      if (received[rank].size() % 12U != 0U) throw std::runtime_error("malformed halo request payload");
      send_cells = checkedMemoryBytesAdd(send_cells, received[rank].size() / 12U, "RT send cells");
    }
    const std::uint64_t value_bytes = checkedMemoryBytesMultiply(m_groups, 4U * sizeof(double), "RT value");
    std::uint64_t remote_slots = 0U;
    for (std::size_t rank = 0; rank < m_recv_slots.size(); ++rank) {
      if (static_cast<int>(rank) != world_rank) remote_slots += m_recv_slots[rank].size();
    }
    // Retained: halo values, send lists. Per stage (bounded, simultaneous):
    // send + receive halo payloads and their exchange copies (x2), outbound
    // and inbound reflux records (56 B per (face, group) contribution).
    std::uint64_t bytes = checkedMemoryBytesMultiply(m_slot_source.size(), value_bytes, "RT halo");
    bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(send_cells, 8U, "RT send list"), "RT send list");
    bytes = checkedMemoryBytesAdd(
        bytes,
        checkedMemoryBytesMultiply(2U, checkedMemoryBytesMultiply(send_cells + remote_slots, value_bytes, "RT halo"),
                                   "RT halo payload"),
        "RT halo payload");
    const std::uint64_t reflux = checkedMemoryBytesMultiply(
        checkedMemoryBytesAdd(m_remote_fine_faces, checkedMemoryBytesMultiply(m_remote_coarse_faces, 4U, "RT reflux"),
                              "RT reflux"),
        checkedMemoryBytesMultiply(m_groups, 2U * 56U, "RT reflux"), "RT reflux");
    bytes = checkedMemoryBytesAdd(bytes, reflux, "RT reflux");
    lease(bytes, "radiation.topology.halo");
    m_stage_payload_bound = bytes;
    for (std::size_t rank = 0; rank < received.size(); ++rank) {
      if (static_cast<int>(rank) == world_rank) continue;
      m_send_cells[rank].reserve(received[rank].size() / 12U);
      std::size_t offset = 0;
      while (offset < received[rank].size()) {
        const auto patch_id = getPod<std::uint64_t>(received[rank], offset);
        const auto cell = getPod<std::uint32_t>(received[rank], offset);
        const std::int64_t li = localRecordByPatchId(patch_id);
        if (li < 0 || cell >= ncell(m_records[static_cast<std::size_t>(li)].record)) {
          throw std::runtime_error("halo request for a cell this rank does not own");
        }
        m_send_cells[rank].emplace_back(static_cast<std::uint32_t>(li), cell);
      }
    }
    m_halo.assign(m_slot_source.size() * m_groups * 4U, 0.0);
  } catch (const std::exception& e) {
    error = e.what();
  }
  agreeOrThrow("halo request decode", error);
}

std::int64_t RadiationTopology::localRecordByPatchId(std::uint64_t patch_id) const {
  const auto it = std::lower_bound(m_local_by_id.begin(), m_local_by_id.end(),
                                   std::make_pair(patch_id, std::size_t{0}));
  if (it == m_local_by_id.end() || it->first != patch_id) return -1;
  return static_cast<std::int64_t>(it->second);
}

bool RadiationTopology::exchangeHalo(const RadiationWorkState& st, std::uint32_t groups) const {
  if (groups != m_groups) throw std::logic_error("RadiationTopology: halo group count mismatch");
  const int self = m_mpi != nullptr ? m_mpi->worldRank() : 0;
  // Self slots (A05-08 mixed ownership): local children of a ghost that also
  // has remote (or several local) children are served from the local state.
  const auto fill = [&](std::uint32_t slot, std::uint32_t record, std::uint32_t cell) {
    const core::RadiationPatchRecord& r = m_records[record].record;
    for (std::uint32_t g = 0; g < groups; ++g) {
      const std::size_t k = r.value_offset + static_cast<std::size_t>(g) * ncell(r) + cell;
      double* out = m_halo.data() + (static_cast<std::size_t>(slot) * groups + g) * 4U;
      out[0] = st.e[k];
      out[1] = st.gx[k];
      out[2] = st.gy[k];
      out[3] = st.gz[k];
    }
  };
  if (static_cast<std::size_t>(self) < m_recv_slots.size()) {
    for (const std::uint32_t slot : m_recv_slots[static_cast<std::size_t>(self)]) {
      const auto [record, cell] = m_slot_source[slot];
      fill(slot, record, cell);
    }
  }
  if (m_mpi == nullptr) return true;
  const std::size_t world = static_cast<std::size_t>(m_mpi->worldSize());
  std::vector<std::vector<std::uint8_t>> payloads;
  // Order C3: a packing failure on one rank is agreed before the exchange.
  std::exception_ptr pack_failure;
  try {
    physics::bhMaybeInjectCollectiveFault("radiation.halo.pack", static_cast<std::uint32_t>(self));
    payloads.resize(world);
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
  } catch (...) {
    pack_failure = std::current_exception();
  }
  m_mpi->rethrowCollectivePreparationFailure(pack_failure, "radiation.halo.pack");
  const auto received = parallel::exchangeBoundedAlltoallBytes(*m_mpi, payloads);
  // Decode failures are reported (false), never thrown past the caller's
  // collective agreement (A05-05).
  bool ok = received.size() == world;
  for (std::size_t rank = 0; rank < world && ok; ++rank) {
    if (static_cast<int>(rank) == self) continue;
    const std::size_t expected = m_recv_slots[rank].size() * groups * 4U * sizeof(double);
    if (received[rank].size() != expected) {
      ok = false;
      break;
    }
    std::size_t offset = 0;
    for (const std::uint32_t slot : m_recv_slots[rank]) {
      for (std::uint32_t g = 0; g < groups; ++g) {
        for (int q = 0; q < 4; ++q) {
          const double v = getPod<double>(received[rank], offset);
          ok = ok && std::isfinite(v);
          m_halo[(static_cast<std::size_t>(slot) * groups + g) * 4U + q] = v;
        }
      }
    }
  }
  return ok;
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
  using Kind = RadiationTopology::GhostSource::Kind;
  // Value of (record, group, cell) or of a ghost slab entry.
  auto load = [&](std::uint32_t ri, std::uint32_t g, std::uint32_t cell) {
    const core::RadiationPatchRecord& r = recs[ri];
    const std::size_t k = r.value_offset + static_cast<std::size_t>(g) * ncell(r) + cell;
    return M1State{st.e[k], {st.gx[k], st.gy[k], st.gz[k]}};
  };
  // F01: refresh remote ghost sources first (collective on every rank). A
  // malformed payload is reported through the return value so that every
  // rank still reaches the caller's collective verdict (A05-05).
  bool exchange_ok = m_topology.exchangeHalo(st, m_groups);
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
    const bool use_hll = m_settings.riemann == core::RtRiemannSolverConfig::kHll;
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
  // Face between signed cells (ia-1, ia) along a. Second order: one flux,
  // leaving the left cell and entering the right one. First order: each cell
  // gains its neighbour's half flux here, and loses c U once per axis (added
  // after the face loop), so the update is a sum of admissible states and
  // never a difference of large ones.
  auto faceGain = [&](std::uint32_t ri, std::uint32_t g, int a, std::int64_t ia, std::uint32_t iu, std::uint32_t iv,
                      int ua, int va) {
    const M1State lm1 = valueAlong(ri, g, a, ia - 1, iu, iv, ua, va);
    const M1State l0 = valueAlong(ri, g, a, ia, iu, iv, ua, va);
    FaceGain gain;
    if (first_order) {
      gain.left = firstOrderHalfFlux(l0, a, c, -1.0);
      gain.right = firstOrderHalfFlux(lm1, a, c, 1.0);
      for (int q = 0; q < 4; ++q) {
        if (!std::isfinite(gain.left[q]) || !std::isfinite(gain.right[q])) finite = false;
      }
      return gain;
    }
    const M1State lm2 = valueAlong(ri, g, a, ia - 2, iu, iv, ua, va);
    const M1State lp1 = valueAlong(ri, g, a, ia + 1, iu, iv, ua, va);
    M1State left_minus, left_plus, right_minus, right_plus;
    reconstruct(lm2, lm1, l0, left_minus, left_plus);
    reconstruct(lm1, l0, lp1, right_minus, right_plus);
    gain.right = riemann(left_plus, right_minus, a);
    for (int q = 0; q < 4; ++q) gain.left[q] = -gain.right[q];
    return gain;
  };

  // Pre-pass: fine fluxes on coarse/fine faces, accumulated into the coarse
  // register (area ratio 1/4 for ratio-2 refinement).
  // A05-08: every register counts its contributions; a coarse face is used
  // only with EXACTLY four quarter-area fine contributions (ratio-2), so a
  // missing or duplicated (local or remote) contribution is rejected before
  // any rate is formed.
  std::map<std::pair<std::uint64_t, std::uint32_t>, std::array<double, 5>> reg;
  // F01 cross-rank reflux: fine faces whose coarse neighbour is remote send
  // their quarter-area contributions to the coarse owner.
  std::vector<std::vector<std::uint8_t>> outbound;
  // Order C3: this pre-pass allocates (rate lanes, registers, payloads), so its
  // verdict is agreed before the reflux exchange.
  std::exception_ptr prepass_failure;
  try {
    if (m_topology.distributed()) {
      physics::bhMaybeInjectCollectiveFault("radiation.reflux.pack",
                                            static_cast<std::uint32_t>(m_settings.mpi->worldRank()));
      outbound.assign(static_cast<std::size_t>(m_settings.mpi->worldSize()), {});
    }
    rate.resize(st.size());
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
                  const FaceGain gain = faceGain(ri, g, a, face, iu, iv, ua, va);
                  // The coarse cell lies below this face (side 0) or above it.
                  const auto& f = side == 0 ? gain.left : gain.right;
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
                const FaceGain gain = faceGain(ri, g, a, face, iu, iv, ua, va);
                const auto& f = side == 0 ? gain.left : gain.right;
                const auto key = std::make_pair(faceKey(gs.record, gs.cells[0], a, 1 - side), g);
                auto& acc = reg[key];
                for (int q = 0; q < 4; ++q) acc[q] += 0.25 * f[q];
                acc[4] += 1.0;
              }
            }
          }
        }
      }
    }
  } catch (...) {
    if (!m_topology.distributed()) throw;
    prepass_failure = std::current_exception();
  }
  if (m_topology.distributed()) {
    m_settings.mpi->rethrowCollectivePreparationFailure(prepass_failure, "radiation.reflux.pack");
    const auto inbound = parallel::exchangeBoundedAlltoallBytes(*m_settings.mpi, outbound);
    constexpr std::size_t k_record = 8U + 4U + 4U + 4U + 4U + 4U * sizeof(double);
    for (const auto& bytes : inbound) {
      if (bytes.size() % k_record != 0U) {
        exchange_ok = false;
        break;
      }
      std::size_t offset = 0;
      while (offset < bytes.size() && exchange_ok) {
        const auto patch = getPod<std::uint64_t>(bytes, offset);
        const auto cell = getPod<std::uint32_t>(bytes, offset);
        const auto axis = getPod<std::int32_t>(bytes, offset);
        const auto side = getPod<std::int32_t>(bytes, offset);
        const auto g = getPod<std::uint32_t>(bytes, offset);
        std::array<double, 4> f{};
        for (int q = 0; q < 4; ++q) f[q] = getPod<double>(bytes, offset);
        const std::int64_t local = m_topology.localRecordByPatchId(patch);
        // Validated key: a local coarse record, an existing cell, a declared
        // coarse/fine face, a configured group and finite values.
        if (local < 0 || axis < 0 || axis > 2 || side < 0 || side > 1 || g >= m_groups ||
            cell >= ncell(m_topology.recordAt(static_cast<std::uint32_t>(local))) ||
            !m_topology.faceIsCoarseFine(static_cast<std::uint32_t>(local), cell, axis, side) ||
            !std::isfinite(f[0] + f[1] + f[2] + f[3])) {
          exchange_ok = false;
          break;
        }
        auto& acc = reg[std::make_pair(faceKey(static_cast<std::uint32_t>(local), cell, axis, side), g)];
        for (int q = 0; q < 4; ++q) acc[q] += f[q];
        acc[4] += 1.0;
      }
    }
  }
  for (const auto& [key, acc] : reg) {
    if (acc[4] != 4.0) exchange_ok = false;  // missing or duplicate fine contribution
  }
  if (!exchange_ok) {
    diag.exchange_rejected = true;
    return false;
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
              FaceGain gain;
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
                  if (it == reg.end()) {
                    diag.exchange_rejected = true;
                    return false;  // missing register: never silently use the coarse flux
                  }
                  // Only the coarse cell of this record takes it.
                  (side == 0 ? gain.right : gain.left) = std::array<double, 4>{it->second[0], it->second[1], it->second[2],
                                                          it->second[3]};
                  replaced = true;
                }
              }
              if (!replaced) gain = faceGain(ri, g, a, face, iu, iv, ua, va);
              if (face == 0 || face == static_cast<std::int64_t>(dim(r, a))) {
                const auto& gs = m_topology.ghost(ri, a, side, 0, iu, iv);
                if (gs.kind == Kind::kOutflow || gs.kind == Kind::kReflecting) {
                  // Pass 03 (E01): the divergence applied below is
                  // (inv_a / width) f, so the volume-integrated loss rate is
                  // inv_a f area (the former ledger omitted inv_a).
                  const double area = width(r, ua) * width(r, va) * inv_a;
                  const double sgn = side == 1 ? 1.0 : -1.0;
                  // Net flux towards +axis.
                  std::array<double, 4> f = gain.right;
                  if (first_order) {
                    for (int q = 0; q < 4; ++q) f[q] -= gain.left[q];
                  }
                  diag.boundary_energy_outflow_code += sgn * f[0] * area;
                  for (int q = 0; q < 3; ++q) diag.boundary_flux_outflow_code[q] += sgn * f[q + 1] * area;
                }
              }
              auto apply = [&](std::int64_t cell_along, const std::array<double, 4>& add) {
                if (cell_along < 0 || cell_along >= static_cast<std::int64_t>(dim(r, a))) return;
                std::uint32_t idx[3];
                idx[a] = static_cast<std::uint32_t>(cell_along);
                idx[ua] = iu;
                idx[va] = iv;
                const std::size_t k = base + cellIndex(r, idx[0], idx[1], idx[2]);
                rate.e[k] += factor * add[0];
                rate.gx[k] += factor * add[1];
                rate.gy[k] += factor * add[2];
                rate.gz[k] += factor * add[3];
              };
              apply(face - 1, gain.left);
              apply(face, gain.right);
            }
          }
        }
      }
      if (first_order) {
        // The cell's own two half fluxes per axis add up to c U exactly.
        const double decay = c * inv_a * (1.0 / width(r, 0) + 1.0 / width(r, 1) + 1.0 / width(r, 2));
        for (std::uint32_t c0 = 0; c0 < ncell(r); ++c0) {
          rate.e[base + c0] -= decay * st.e[base + c0];
          rate.gx[base + c0] -= decay * st.gx[base + c0];
          rate.gy[base + c0] -= decay * st.gy[base + c0];
          rate.gz[base + c0] -= decay * st.gz[base + c0];
        }
      }
    }
  }
  return finite;
}

}  // namespace cosmosim::radiation
