#pragma once

// CHUI-EXT-PHYS-REF-v1 S03: read-only leaf ray service shared by every
// observable (Ly-a forest, HI 21 cm, continuum/Stokes, SZ, DM/RM). It never
// mutates simulation state; it maps rays onto the AMR LEAF tiling.
//
// Geometry contract
//   * Leaves are the populated patches (cell_count > 0) of core::PatchSoa;
//     metadata-only parents own no cells, so covered parents can never be
//     traversed (no double counting). A patch owns the rows from first_cell.
//     With `cells` given to fromPatches they may be stored in any order: each
//     row is located by its cell centre (amr::patchLocalCellForPoint). Without
//     it they must follow amr::linearPatchCellIndex order i + nx (j + ny k).
//   * Point location uses a uniform bucket index over the domain (each leaf
//     listed in every bucket it overlaps): O(1) expected per lookup instead
//     of a scan over all patches. Leaves are half-open boxes [lo, hi).
//   * A ray is traced in COMOVING length s from its start point along a unit
//     direction. At every face crossing the next cell is located at the probe
//     point p + nudge d (nudge = 1e-6 of the finest cell width), so ties on
//     faces/edges/corners resolve deterministically toward the direction of
//     travel. Segments are emitted in strictly increasing s.
//   * Boundaries: kPeriodic wraps the position into the domain (replicated
//     boxes along long rays); kOpen terminates the ray at the domain face.
//   * A hole in the tiling (no leaf contains a probe point inside the domain)
//     throws (traceStraightRay): the geometry contract (exact tiling, amr_geometry_coverage) is
//     violated and no observable may silently skip volume.
//   * Capacity: at most `max_segments` segments per ray; reaching the limit
//     throws (bounded memory; never truncates silently).
// MPI: each rank builds the geometry of its locally owned leaves (owner_rank
// filter) and traces with traceOwnedRay. It uses no probe step: every entry and
// exit is an exact face distance, so even a piece far shorter than the nudge of
// traceStraightRay (a ray passing next to an edge) has exactly one owner, and
// parts of the ray that other ranks own produce no segment. The ray owner orders all ranks' segments with
// mergeRankSegments and verifies with requireContiguousSegments that they tile
// the whole ray (no overlap, no gap) before any ordered transfer.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::lightcone {

enum class RayBoundary : std::uint8_t { kPeriodic = 0, kOpen = 1 };

struct LeafPatch {
  std::uint64_t patch_id = 0;
  std::int32_t level = 0;
  std::array<double, 3> origin{};
  std::array<double, 3> extent{};
  std::array<std::uint32_t, 3> dims{};
  std::uint32_t first_cell = 0;
};

struct LeafCellRef {
  std::uint32_t leaf = 0;
  std::uint32_t cell_row = 0;
  std::array<std::uint32_t, 3> ijk{};
};

struct RaySegment {
  std::uint64_t patch_id = 0;  // global leaf identity (rank-independent)
  std::uint32_t cell_row = 0;  // rank-local row of the cell in CellSoa
  std::uint32_t leaf = 0;      // rank-local leaf index
  double s_begin = 0.0;  // comoving length along the ray from its start
  double s_end = 0.0;
  std::array<double, 3> midpoint{};  // wrapped comoving position
  [[nodiscard]] double length() const noexcept { return s_end - s_begin; }
};

class LeafGeometry {
 public:
  LeafGeometry(std::vector<LeafPatch> leaves, std::array<double, 3> domain_origin, std::array<double, 3> domain_extent,
               RayBoundary boundary, std::size_t buckets_per_axis = 0);
  // Populated patches of a SimulationState (legacy undeclared geometry is refused).
  // Continuation (A04-04): exact peak bytes of fromPatches() for these
  // patches WITHOUT allocating: leaf descriptors (built list + moved copy),
  // the two bucket count/offset vectors, the bucket-leaf incidences and the
  // equally large tracing scratch.
  // With `owner_rank`, only patches whose owning_rank matches are leaves.
  // Includes the lattice-to-row map that fromPatches() builds from `cells`.
  [[nodiscard]] static std::uint64_t constructionBytes(const core::PatchSoa& patches,
                                                       std::array<double, 3> domain_origin,
                                                       std::array<double, 3> domain_extent,
                                                       std::optional<std::uint32_t> owner_rank = std::nullopt);
  // Throws when no leaf is selected: a rank without leaves builds no geometry.
  [[nodiscard]] static LeafGeometry fromPatches(const core::PatchSoa& patches, std::array<double, 3> domain_origin,
                                                std::array<double, 3> domain_extent, RayBoundary boundary,
                                                std::optional<std::uint32_t> owner_rank = std::nullopt,
                                                const core::CellSoa* cells = nullptr);
  // A single uniform n_x x n_y x n_z grid filling the domain (rows 0..N-1).
  [[nodiscard]] static LeafGeometry uniformGrid(std::array<std::uint32_t, 3> dims, std::array<double, 3> domain_origin,
                                                std::array<double, 3> domain_extent, RayBoundary boundary);

  [[nodiscard]] bool locate(const std::array<double, 3>& point, LeafCellRef& out) const;
  [[nodiscard]] std::vector<RaySegment> traceStraightRay(const std::array<double, 3>& start,
                                                         const std::array<double, 3>& unit_direction,
                                                         double max_length, std::size_t max_segments) const;
  // Allocates only the returned list, at capacity max_segments.
  // Exact segments inside this geometry's leaves, which may cover only part of
  // the domain; in increasing s. Pieces shorter than 1e-13 max_length are
  // dropped. Unlike traceStraightRay, a piece shorter than the probe nudge is
  // reported in its own cell, not folded into the next one.
  [[nodiscard]] std::vector<RaySegment> traceOwnedRay(const std::array<double, 3>& start,
                                                      const std::array<double, 3>& unit_direction, double max_length,
                                                      std::size_t max_segments) const;
  [[nodiscard]] std::size_t leafCount() const noexcept { return m_leaves.size(); }
  [[nodiscard]] std::size_t cellCount() const noexcept { return m_cell_count; }
  [[nodiscard]] const LeafPatch& leaf(std::size_t i) const { return m_leaves.at(i); }
  [[nodiscard]] double finestCellWidth() const noexcept { return m_finest_width; }
  [[nodiscard]] std::array<double, 3> domainOrigin() const noexcept { return m_origin; }
  [[nodiscard]] std::array<double, 3> domainExtent() const noexcept { return m_extent; }
  [[nodiscard]] RayBoundary boundary() const noexcept { return m_boundary; }
  [[nodiscard]] std::uint64_t indexBytes() const noexcept;
  [[nodiscard]] std::array<double, 3> wrap(const std::array<double, 3>& p) const noexcept;
  // Cell center of a located cell (comoving).
  [[nodiscard]] std::array<double, 3> cellCenter(const LeafCellRef& ref) const;
  [[nodiscard]] double cellWidth(std::uint32_t leaf, std::size_t axis) const;

 private:
  // Dense row of lattice cell ijk of a leaf.
  [[nodiscard]] std::uint32_t rowOf(const LeafPatch& leaf, const std::array<std::uint32_t, 3>& ijk) const noexcept;
  [[nodiscard]] std::size_t bucketOf(const std::array<double, 3>& p) const noexcept;
  // Leaves listed in any bucket the ray piece [s_begin, s_end] of one periodic image crosses.
  // Returns a view of m_candidates, valid until the next call.
  [[nodiscard]] std::span<const std::uint32_t> leavesAlong(const std::array<double, 3>& origin,
                                                       const std::array<double, 3>& d,
                                                       const std::array<bool, 3>& parallel, double s_begin,
                                                       double s_end) const;
  // Appends the cell segments of that piece inside leaf `l`.
  void traceLeaf(std::uint32_t l, const std::array<double, 3>& origin, const std::array<double, 3>& d,
                 const std::array<bool, 3>& parallel, double s_begin, double s_end, double shortest,
                 std::size_t max_segments, std::vector<RaySegment>& segments) const;
  std::vector<LeafPatch> m_leaves;
  std::array<double, 3> m_origin{};
  std::array<double, 3> m_extent{};
  RayBoundary m_boundary = RayBoundary::kPeriodic;
  std::size_t m_buckets = 1;
  std::vector<std::uint32_t> m_bucket_begin;  // CSR offsets, size buckets^3 + 1
  std::vector<std::uint32_t> m_bucket_leaves;
  // Tracing scratch, reserved at construction so tracing allocates no candidate
  // list. One geometry is therefore traced by one thread at a time.
  mutable std::vector<std::uint32_t> m_candidates;
  std::vector<std::uint32_t> m_rows;  // lattice slot -> dense row; empty: identity
  std::size_t m_cell_count = 0;
  double m_finest_width = 0.0;
};

// Merges per-rank segment lists of one ray into increasing s (ties broken by
// patch id so the order is rank-count independent); throws on overlap (two
// owners of one path interval, relative tolerance 1e-12 of the ray length).
[[nodiscard]] std::vector<RaySegment> mergeRankSegments(std::vector<std::vector<RaySegment>> per_rank);

// The same order and overlap check on one list, in place: no allocation, so a
// caller's admitted segment list is the only one.
void orderRaySegments(std::vector<RaySegment>& segments);

// Throws unless the merged segments of one ray cover [0, length] without a gap
// (relative tolerance 1e-12 of the length): a missing owner is never skipped.
void requireContiguousSegments(std::span<const RaySegment> merged, double length);

// Unit vector from spherical angles (theta from +z, phi from +x toward +y).
[[nodiscard]] std::array<double, 3> unitVectorFromAngles(double theta, double phi);

// Unit vector to the centre of a HEALPix pixel in the RING scheme (Gorski et
// al. 2005), 0 <= pixel < 12 nside^2: rings of constant z from the +z pole,
// each ordered in increasing phi from +x toward +y.
[[nodiscard]] std::array<double, 3> healpixRingPixelDirection(std::uint32_t nside, std::uint64_t pixel);

}  // namespace cosmosim::lightcone
