// CHUI-EXT-PHYS-REF-v1 gates VI/VC/VL (S03): leaf ray traversal (ordering,
// path-length closure, AMR leaves, covered-parent exclusion, ties, periodic
// and open boundaries, hole and capacity refusal), rank segment merging,
// comoving-distance tables, lightcone shells, replication and temporal
// interpolation. Expected values are analytic. NOT RUN in pass 01.
#include "../support/test_require.hpp"

#include <iostream>
#include <cstdlib>
#include <new>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cosmosim/core/constants.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/lightcone/lightcone_plan.hpp"
#include "cosmosim/lightcone/ray_geometry.hpp"

namespace lc = cosmosim::lightcone;
namespace c = cosmosim::core;

namespace {
bool g_count_allocations = false;
std::size_t g_allocated_blocks = 0;
std::size_t g_largest_block = 0;
}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations) {
    ++g_allocated_blocks;
    if (size > g_largest_block) g_largest_block = size;
  }
  if (void* p = std::malloc(size != 0U ? size : 1U)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

bool closeAbs(double a, double b, double tol) { return std::abs(a - b) <= tol; }

// EXT-S03-T01: axis-aligned periodic ray through a uniform 4^3 grid.
void testUniformAxisRay() {
  const auto geometry = lc::LeafGeometry::uniformGrid({4, 4, 4}, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kPeriodic);
  const auto segments = geometry.traceStraightRay({0.05, 0.3, 0.6}, {1, 0, 0}, 1.0, 64);
  CHUI_REQUIRE(segments.size() == 5U);
  const double expected_length[5] = {0.2, 0.25, 0.25, 0.25, 0.05};
  const std::uint32_t expected_ix[5] = {0, 1, 2, 3, 0};
  double total = 0.0;
  for (std::size_t i = 0; i < 5U; ++i) {
    CHUI_REQUIRE(closeAbs(segments[i].length(), expected_length[i], 1.0e-12));
    CHUI_REQUIRE(segments[i].cell_row == expected_ix[i] + 4U * (1U + 4U * 2U));
    if (i > 0) CHUI_REQUIRE(closeAbs(segments[i].s_begin, segments[i - 1].s_end, 0.0));
    total += segments[i].length();
  }
  CHUI_REQUIRE(closeAbs(total, 1.0, 1.0e-14));
}

// EXT-S03-T02: oblique ray, midpoints lie in their cells, lengths close.
void testObliqueRay() {
  const auto geometry = lc::LeafGeometry::uniformGrid({8, 8, 8}, {0, 0, 0}, {2, 2, 2}, lc::RayBoundary::kPeriodic);
  const double n = std::sqrt(1.0 + 4.0 + 9.0);
  const std::array<double, 3> d{1.0 / n, 2.0 / n, 3.0 / n};
  const auto segments = geometry.traceStraightRay({0.1, 0.2, 0.3}, d, 7.5, 4096);
  double total = 0.0;
  for (const auto& seg : segments) {
    lc::LeafCellRef ref;
    CHUI_REQUIRE(geometry.locate(seg.midpoint, ref));
    CHUI_REQUIRE(ref.cell_row == seg.cell_row);
    CHUI_REQUIRE(seg.length() > 0.0);
    total += seg.length();
  }
  CHUI_REQUIRE(closeAbs(total, 7.5, 1.0e-12));
  // A ray exactly along a grid edge resolves ties deterministically (two runs identical).
  const auto a = geometry.traceStraightRay({0.25, 0.25, 0.1}, {0, 0, 1}, 1.0, 64);
  const auto b = geometry.traceStraightRay({0.25, 0.25, 0.1}, {0, 0, 1}, 1.0, 64);
  CHUI_REQUIRE(a.size() == b.size());
  for (std::size_t i = 0; i < a.size(); ++i) CHUI_REQUIRE(a[i].cell_row == b[i].cell_row);
}

// EXT-S03-T03: two-level leaf tiling through PatchSoa with a metadata-only
// parent that must never be traversed; open boundary; hole and capacity.
void testAmrLeavesAndRefusals() {
  c::PatchSoa patches;
  patches.resize(3);
  // Parent covering the whole domain (cell_count 0: metadata only).
  const auto set = [&](std::size_t p, std::uint64_t id, int level, std::array<double, 3> o, std::array<double, 3> e,
                       std::array<std::uint16_t, 3> dims, std::uint32_t first, std::uint32_t count) {
    patches.patch_id[p] = id;
    patches.level[p] = level;
    patches.origin_x_comoving[p] = o[0];
    patches.origin_y_comoving[p] = o[1];
    patches.origin_z_comoving[p] = o[2];
    patches.extent_x_comoving[p] = e[0];
    patches.extent_y_comoving[p] = e[1];
    patches.extent_z_comoving[p] = e[2];
    patches.cell_dim_x[p] = dims[0];
    patches.cell_dim_y[p] = dims[1];
    patches.cell_dim_z[p] = dims[2];
    patches.first_cell[p] = first;
    patches.cell_count[p] = count;
  };
  set(0, 100, 0, {0, 0, 0}, {1, 1, 1}, {2, 2, 2}, 0, 0);          // parent (not a leaf)
  set(1, 101, 1, {0, 0, 0}, {0.5, 1, 1}, {2, 4, 4}, 0, 32);       // fine left half
  set(2, 102, 0, {0.5, 0, 0}, {0.5, 1, 1}, {1, 2, 2}, 32, 4);     // coarse right half
  const auto geometry = lc::LeafGeometry::fromPatches(patches, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kOpen);
  CHUI_REQUIRE(geometry.leafCount() == 2U && geometry.cellCount() == 36U);
  const auto segments = geometry.traceStraightRay({0.01, 0.1, 0.1}, {1, 0, 0}, 10.0, 64);
  CHUI_REQUIRE(segments.size() == 3U);  // two fine cells, one coarse cell, then the open face
  CHUI_REQUIRE(segments[0].patch_id == 101U && segments[2].patch_id == 102U);
  CHUI_REQUIRE(closeAbs(segments[2].s_end, 0.99, 1.0e-12));
  CHUI_REQUIRE(segments[2].cell_row == 32U);
  // Hole: remove the right half -> probe in an uncovered region throws.
  const auto holey = lc::LeafGeometry({geometry.leaf(0)}, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kOpen);
  bool threw = false;
  try {
    (void)holey.traceStraightRay({0.01, 0.1, 0.1}, {1, 0, 0}, 10.0, 64);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
  threw = false;
  try {
    (void)geometry.traceStraightRay({0.01, 0.1, 0.1}, {1, 0, 0}, 10.0, 2);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// EXT-S03-T04: merging per-rank segment lists and overlap refusal.
void testMerge() {
  const auto geometry = lc::LeafGeometry::uniformGrid({4, 4, 4}, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kPeriodic);
  const auto all = geometry.traceStraightRay({0.05, 0.3, 0.6}, {1, 0, 0}, 1.0, 64);
  std::vector<lc::RaySegment> rank0{all[1], all[3]};
  std::vector<lc::RaySegment> rank1{all[0], all[2], all[4]};
  const auto merged = lc::mergeRankSegments({rank1, rank0});
  CHUI_REQUIRE(merged.size() == all.size());
  for (std::size_t i = 0; i < all.size(); ++i) CHUI_REQUIRE(merged[i].s_begin == all[i].s_begin);
  bool threw = false;
  try {
    (void)lc::mergeRankSegments({std::vector<lc::RaySegment>{all[1]}, std::vector<lc::RaySegment>{all[1]}});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// D1 (EXP-S03-a): leaves split between two owners. Each owner traces only its
// own leaves; merged by s they equal the full trace (axis and oblique rays,
// periodic wrap), and dropping one owner is reported as a gap.
void testOwnedSubsets() {
  std::vector<lc::LeafPatch> leaves;
  for (std::uint32_t o = 0; o < 8U; ++o) {
    lc::LeafPatch leaf;
    leaf.patch_id = o + 1U;
    leaf.origin = {0.5 * (o & 1U), 0.5 * ((o >> 1U) & 1U), 0.5 * ((o >> 2U) & 1U)};
    leaf.extent = {0.5, 0.5, 0.5};
    leaf.dims = {o == 0U ? 4U : 2U, o == 0U ? 4U : 2U, o == 0U ? 4U : 2U};  // one finer leaf
    leaf.first_cell = 64U * o;
    leaves.push_back(leaf);
  }
  const lc::LeafGeometry full(leaves, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kPeriodic);
  std::vector<lc::LeafPatch> first;
  std::vector<lc::LeafPatch> second;
  for (std::size_t i = 0; i < leaves.size(); ++i) (i % 3U == 0U ? first : second).push_back(leaves[i]);
  const lc::LeafGeometry a(first, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kPeriodic);
  const lc::LeafGeometry b(second, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kPeriodic);
  const double n = std::sqrt(14.0);
  for (const std::array<double, 3>& d :
       {std::array<double, 3>{1, 0, 0}, std::array<double, 3>{0, 0, 1}, std::array<double, 3>{1 / n, 2 / n, 3 / n}}) {
    for (const std::array<double, 3>& start :
         {std::array<double, 3>{0.0, 0.1, 0.2}, std::array<double, 3>{0.6, 0.7, 0.05}}) {
      const auto expected = full.traceStraightRay(start, d, 2.5, 256);
      const auto merged = lc::mergeRankSegments({a.traceOwnedRay(start, d, 2.5, 256),
                                                 b.traceOwnedRay(start, d, 2.5, 256)});
      lc::requireContiguousSegments(merged, 2.5);
      // Slivers below the coverage tolerance are not physical segments.
      std::vector<lc::RaySegment> real;
      for (const auto& seg : merged) {
        if (seg.length() > 1.0e-11) real.push_back(seg);
      }
      std::size_t e = 0;
      for (const auto& seg : expected) {
        if (seg.length() <= 1.0e-11) continue;
        CHUI_REQUIRE(e < real.size());
        CHUI_REQUIRE(real[e].patch_id == seg.patch_id);
        CHUI_REQUIRE(closeAbs(real[e].s_begin, seg.s_begin, 1.0e-12) && closeAbs(real[e].s_end, seg.s_end, 1.0e-12));
        ++e;
      }
      CHUI_REQUIRE(e == real.size());
      bool gap = false;
      try {
        lc::requireContiguousSegments(a.traceOwnedRay(start, d, 2.5, 256), 2.5);
      } catch (const std::runtime_error&) {
        gap = true;
      }
      CHUI_REQUIRE(gap);
    }
  }
}

// D1 review: rays through leaf edges and corners must terminate and, merged
// over two owners, give the full trace's path length in every cell.
void testOwnedEdgeAndCornerRays() {
  std::vector<lc::LeafPatch> leaves;
  for (std::uint32_t o = 0; o < 8U; ++o) {
    lc::LeafPatch leaf;
    leaf.patch_id = o + 1U;
    leaf.origin = {0.5 * (o & 1U), 0.5 * ((o >> 1U) & 1U), 0.5 * ((o >> 2U) & 1U)};
    leaf.extent = {0.5, 0.5, 0.5};
    leaf.dims = {4U, 4U, 4U};
    leaf.first_cell = 64U * o;
    leaves.push_back(leaf);
  }
  constexpr double k_length = 2.5;
  for (const auto boundary : {lc::RayBoundary::kPeriodic, lc::RayBoundary::kOpen}) {
    const lc::LeafGeometry full(leaves, {0, 0, 0}, {1, 1, 1}, boundary);
    for (const unsigned mask : {0x02U, 0x55U, 0x69U, 0x0FU, 0x80U}) {
      std::vector<lc::LeafPatch> first;
      std::vector<lc::LeafPatch> second;
      for (std::size_t i = 0; i < leaves.size(); ++i) ((mask >> i) & 1U ? first : second).push_back(leaves[i]);
      const lc::LeafGeometry a(first, {0, 0, 0}, {1, 1, 1}, boundary);
      const lc::LeafGeometry b(second, {0, 0, 0}, {1, 1, 1}, boundary);
      for (int code = 0; code < 27; ++code) {
        std::array<double, 3> d{double(code % 3 - 1), double(code / 3 % 3 - 1), double(code / 9 - 1)};
        const double norm = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (norm == 0.0) continue;
        for (double& v : d) v /= norm;
        for (const double x : {0.0, 0.125, 0.5, 0.625}) {
          for (const double y : {0.0, 0.625}) {
            for (const double z : {0.125, 0.625}) {
              const std::array<double, 3> start{x, y, z};
              std::vector<double> difference(512, 0.0);
              for (const auto& seg : full.traceStraightRay(start, d, k_length, 256)) {
                difference[seg.cell_row] += seg.length();
              }
              const auto merged = lc::mergeRankSegments(
                  {a.traceOwnedRay(start, d, k_length, 256), b.traceOwnedRay(start, d, k_length, 256)});
              if (!merged.empty()) {
                const double end = merged.back().s_end;  // open rays leave the box early
                lc::requireContiguousSegments(merged, end);
              }
              for (const auto& seg : merged) difference[seg.cell_row] -= seg.length();
              for (const double v : difference) CHUI_REQUIRE(std::abs(v) <= 1.0e-9);
            }
          }
        }
      }
    }
  }
}

// Rays passing closer to a leaf edge than any probe step: every tiny piece has
// one owner, so two owners tile the ray and match the full trace's total.
void testOwnedNearEdgeRays() {
  for (const double box : {1.0, 0.7}) {
    const double h = box / 3.0;
    std::vector<lc::LeafPatch> first;
    std::vector<lc::LeafPatch> second;
    std::vector<lc::LeafPatch> all;
    for (std::uint32_t o = 0; o < 27U; ++o) {
      lc::LeafPatch leaf;
      leaf.patch_id = o + 1U;
      leaf.origin = {h * (o % 3U), h * ((o / 3U) % 3U), h * (o / 9U)};
      leaf.extent = {h, h, h};
      leaf.dims = {4U, 4U, 4U};
      leaf.first_cell = 64U * o;
      all.push_back(leaf);
      (o == 4U ? second : first).push_back(leaf);
    }
    for (const auto boundary : {lc::RayBoundary::kOpen, lc::RayBoundary::kPeriodic}) {
      const std::array<double, 3> extent{box, box, box};
      const lc::LeafGeometry full(all, {0, 0, 0}, extent, boundary);
      const lc::LeafGeometry a(first, {0, 0, 0}, extent, boundary);
      const lc::LeafGeometry b(second, {0, 0, 0}, extent, boundary);
      for (const double offset : {1e-6, 3e-8, 1e-9, 1e-11, 0.0, -1e-9, -3e-8}) {
        for (const double z : {0.1 * box, h}) {
          const std::array<double, 3> start{0.5 * h, 0.5 * h - offset * box, z};
          const std::array<double, 3> d{std::sqrt(0.5), std::sqrt(0.5), 0.0};
          const double length = 2.5 * box;
          const auto expected = full.traceStraightRay(start, d, length, 512);
          const auto merged = lc::mergeRankSegments(
              {a.traceOwnedRay(start, d, length, 512), b.traceOwnedRay(start, d, length, 512)});
          lc::requireContiguousSegments(merged, expected.back().s_end);
          CHUI_REQUIRE(closeAbs(merged.back().s_end, expected.back().s_end, 1.0e-12 * box));
          std::vector<double> difference(64U * 27U, 0.0);
          for (const auto& seg : expected) difference[seg.cell_row] += seg.length();
          for (const auto& seg : merged) difference[seg.cell_row] -= seg.length();
          // The full trace folds pieces below its probe step into the next cell.
          for (const double v : difference) CHUI_REQUIRE(std::abs(v) <= 2.0e-6 * box);
        }
      }
    }
  }
}

// EXP-S03-a: a ray's only allocation is its segment list at the admitted
// capacity, and the index bytes admitted at construction cover the tracing
// scratch, so no candidate list is allocated uncharged while rays run.
void testOwnedRayAllocatesOnlyAdmittedSegments() {
  constexpr std::size_t k_max_segments = 512;
  const auto geometry = lc::LeafGeometry::uniformGrid({8, 8, 8}, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kPeriodic);
  const std::array<double, 3> d{2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0};
  g_allocated_blocks = 0;
  g_largest_block = 0;
  g_count_allocations = true;
  const auto segments = geometry.traceOwnedRay({0.01, 0.02, 0.03}, d, 3.0, k_max_segments);
  g_count_allocations = false;
  CHUI_REQUIRE(segments.size() > 8U);
  CHUI_REQUIRE(segments.capacity() == k_max_segments);
  CHUI_REQUIRE(g_allocated_blocks == 1U && g_largest_block == k_max_segments * sizeof(lc::RaySegment));
}

// EXP-S03-a: ordering one ray's segments for a product uses only the list the
// memory plan counted: it sorts in place and allocates nothing.
void testOrderingOneRayAllocatesNothing() {
  const auto geometry = lc::LeafGeometry::uniformGrid({8, 8, 8}, {0, 0, 0}, {1, 1, 1}, lc::RayBoundary::kPeriodic);
  auto segments = geometry.traceOwnedRay({0.01, 0.02, 0.03}, {2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0}, 3.0, 512);
  std::reverse(segments.begin(), segments.end());
  g_allocated_blocks = 0;
  g_count_allocations = true;
  lc::orderRaySegments(segments);
  g_count_allocations = false;
  std::cout << "ordering one ray: " << g_allocated_blocks << " allocations\n";
  CHUI_REQUIRE(g_allocated_blocks == 0U);
  lc::requireContiguousSegments(segments, 3.0);
}

// EXT-S03-T05: comoving distances (EdS analytic), shells, replication, time weights.
void testLightconePlan() {
  c::CosmologyBackgroundConfig eds;
  eds.hubble_param = 0.7;
  eds.omega_matter = 1.0;
  eds.omega_lambda = 0.0;
  const c::LambdaCdmBackground bg(eds);
  const lc::ComovingDistanceTable table(bg, 0.05, 4096);
  const double dh = cosmosim::core::constants::k_speed_of_light_si / bg.hubble0Si();
  for (double a : {0.06, 0.1, 0.33, 0.77, 1.0}) {
    const double expected = 2.0 * dh * (1.0 - std::sqrt(a));
    CHUI_REQUIRE(std::abs(table.comovingDistanceM(a) - expected) <= 1.0e-8 * dh);
    if (a < 1.0) CHUI_REQUIRE(std::abs(table.scaleFactorAt(expected) - a) <= 1.0e-8 * a);
  }
  const std::vector<double> snaps{0.2, 0.25, 0.5, 1.0};
  const auto shells = lc::planLightconeShells(table, snaps);
  CHUI_REQUIRE(shells.size() == 4U);
  for (std::size_t i = 1; i < shells.size(); ++i) CHUI_REQUIRE(shells[i].chi_outer_m == shells[i - 1].chi_inner_m);
  CHUI_REQUIRE(shells.back().chi_inner_m == 0.0 && shells.back().a_inner == 1.0);
  const auto meta = lc::replicationMetadata(3.0e24, 1.0e26);
  CHUI_REQUIRE(meta.replicas_along_ray == 34U && meta.repeated_structures);
  const auto w = lc::temporalWeights(snaps, 0.375);
  CHUI_REQUIRE(w.lower_snapshot == 1U && w.upper_snapshot == 2U && std::abs(w.upper_weight - 0.5) < 1.0e-14);
  bool threw = false;
  try {
    (void)lc::temporalWeights(snaps, 0.1);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
  CHUI_REQUIRE(std::abs(lc::observedRedshift(1.0, 0.0) - 1.0) < 1.0e-15);
}

}  // namespace

// HEALPix RING pixel holding a direction (the inverse of the function under
// test, after Gorski et al. 2005).
std::uint64_t healpixRingPixelOf(std::uint32_t nside, const std::array<double, 3>& d) {
  const double pi = std::acos(-1.0);
  const std::int64_t n = nside;
  const double z = d[2];
  double phi = std::atan2(d[1], d[0]);
  if (phi < 0.0) phi += 2.0 * pi;
  const double tt = phi / (0.5 * pi);
  if (std::abs(z) <= 2.0 / 3.0) {
    const double t1 = n * (0.5 + tt);
    const double t2 = n * z * 0.75;
    const auto jp = static_cast<std::int64_t>(std::floor(t1 - t2));
    const auto jm = static_cast<std::int64_t>(std::floor(t1 + t2));
    const std::int64_t ring = n + 1 + jp - jm;
    const std::int64_t shift = 1 - (ring & 1);
    const std::int64_t in_ring = ((jp + jm - n + shift + 1) / 2) % (4 * n);
    return static_cast<std::uint64_t>(2 * n * (n - 1) + (ring - 1) * 4 * n + in_ring);
  }
  const double tp = tt - std::floor(tt);
  const double scale = n * std::sqrt(3.0 * (1.0 - std::abs(z)));
  const std::int64_t ring = static_cast<std::int64_t>(tp * scale) + static_cast<std::int64_t>((1.0 - tp) * scale) + 1;
  const std::int64_t in_ring = static_cast<std::int64_t>(tt * ring) % (4 * ring);
  return static_cast<std::uint64_t>(z > 0.0 ? 2 * ring * (ring - 1) + in_ring : 12 * n * n - 2 * ring * (ring + 1) + in_ring);
}

void testHealpixRing() {
  struct Reference {
    std::uint32_t nside;
    std::uint64_t pixel;
    double x, y, z;
  };
  // Pixel centres from healpy pix2vec (RING).
  const Reference references[] = {
      {1U, 0U, 0.52704627669472992, 0.52704627669472981, 0.66666666666666663},
      {1U, 4U, 1, 0, 0},
      {1U, 11U, 0.52704627669472981, -0.52704627669473003, -0.66666666666666663},
      {2U, 3U, 0.28259708263021954, -0.28259708263021965, 0.91666666666666663},
      {2U, 4U, 0.68861914590532136, 0.28523538954376126, 0.66666666666666663},
      {2U, 27U, 0.92387953251128618, -0.38268343236509123, 0},
      {3U, 17U, -0.71995860293500324, 0.19291232624027402, 0.66666666666666663},
      {3U, 53U, -0.86602540378443849, 0.50000000000000033, 0},
      {4U, 100U, 0.19509032201612742, -0.98078528040323065, 0},
      {4U, 191U, 0.14358384116760656, -0.14358384116760661, -0.97916666666666663},
      {64U, 12345U, -0.13757518772515365, -0.85502810931710815, 0.5},
      {64U, 49151U, 0.0090209144195130854, -0.0090209144195130889, -0.99991861979166663},
  };
  for (const Reference& r : references) {
    const auto d = lc::healpixRingPixelDirection(r.nside, r.pixel);
    CHUI_REQUIRE(std::abs(d[0] - r.x) < 1.0e-14 && std::abs(d[1] - r.y) < 1.0e-14 && std::abs(d[2] - r.z) < 1.0e-14);
  }
  for (const std::uint32_t nside : {1U, 2U, 3U, 4U, 5U, 8U, 16U, 63U}) {
    const std::uint64_t count = 12ULL * nside * nside;
    bool inverts = true;
    for (std::uint64_t p = 0; p < count; ++p) {
      inverts = inverts && healpixRingPixelOf(nside, lc::healpixRingPixelDirection(nside, p)) == p;
    }
    CHUI_REQUIRE(inverts);
  }
  bool refused = false;
  try {
    (void)lc::healpixRingPixelDirection(2U, 48U);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
}

int main() {
  testHealpixRing();
  testUniformAxisRay();
  testObliqueRay();
  testAmrLeavesAndRefusals();
  testMerge();
  testOwnedSubsets();
  testOwnedEdgeAndCornerRays();
  testOwnedNearEdgeRays();
  testOwnedRayAllocatesOnlyAdmittedSegments();
  testOrderingOneRayAllocatesNothing();
  testLightconePlan();
  return 0;
}
