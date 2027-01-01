#pragma once

// MHD-21A: tile decomposition of one patch's kernel evaluations. A tile is a
// box of the patch's cells; the kernels run on a tile-sized geometry inside a
// tile-sized batch slot, while every level-resident image stays patch-sized.
// Ownership: each cell belongs to one tile; a face or edge shared by two tiles
// is stored by the lower tile index.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cosmosim/mhd/mhd_geometry.hpp"

namespace cosmosim::mhd::internal {

// Tile extents per axis lie in [target, 2 target) (or the patch extent when it
// is smaller). The smallest target is thinner than the ghost depth: a tile's
// ghosts come from the patch coordinate map and the halo plan, both of which
// reach past a neighbouring tile and past a physical side (B15).
inline constexpr std::size_t k_min_tile_cells = 2U;
inline constexpr std::size_t k_max_tile_cells = 32U;
// Largest local index range of one tile axis including 3 ghosts per side.
inline constexpr std::size_t k_max_tile_extent = 2U * k_max_tile_cells + 6U;

[[nodiscard]] inline std::size_t tileCountAlong(std::size_t cells, std::size_t target) noexcept {
  return std::max<std::size_t>(1U, cells / target);
}

// Cell range [first, first + count) of tile `index` of `tiles` along an axis.
[[nodiscard]] inline std::array<std::size_t, 2> tileRange(std::size_t cells, std::size_t tiles,
                                                          std::size_t index) noexcept {
  const std::size_t first = index * cells / tiles;
  return {first, (index + 1U) * cells / tiles - first};
}

// Patch coordinate (and tangential parity) behind each local coordinate
// -ghost .. extent+ghost-1 of a tile along one axis. Physical sides of the
// patch reduce to an interior coordinate (periodic wrap, open clamp, wall
// mirror); neighbour sides keep the out-of-patch coordinate, whose value the
// halo plan supplies.
struct TileAxisMap {
  std::ptrdiff_t ghost = 0;
  std::ptrdiff_t end = 0;  // extent + ghost
  std::array<std::ptrdiff_t, k_max_tile_extent> patch{};
  std::array<bool, k_max_tile_extent> mirrored{};

  [[nodiscard]] std::ptrdiff_t at(std::ptrdiff_t local) const noexcept {
    return patch[static_cast<std::size_t>(local + ghost)];
  }
  [[nodiscard]] bool odd(std::ptrdiff_t local) const noexcept {
    return mirrored[static_cast<std::size_t>(local + ghost)];
  }
};

[[nodiscard]] inline TileAxisMap makeTileAxisMap(std::size_t first, std::size_t count,
                                                 std::size_t patch_cells, std::size_t ghost,
                                                 MhdBoundaryKind lower,
                                                 MhdBoundaryKind upper) noexcept {
  TileAxisMap map{};
  map.ghost = static_cast<std::ptrdiff_t>(ghost);
  map.end = static_cast<std::ptrdiff_t>(count + ghost);
  const auto n = static_cast<std::ptrdiff_t>(patch_cells);
  for (std::ptrdiff_t local = -map.ghost; local < map.end; ++local) {
    std::ptrdiff_t p = static_cast<std::ptrdiff_t>(first) + local;
    bool mirrored = false;
    if (p < 0 || p >= n) {
      switch (p < 0 ? lower : upper) {
        case MhdBoundaryKind::kPeriodic:
          p = ((p % n) + n) % n;
          break;
        case MhdBoundaryKind::kOpen:
          p = p < 0 ? 0 : n - 1;
          break;
        case MhdBoundaryKind::kReflectingConductingWall:
          p = p < 0 ? -1 - p : 2 * n - 1 - p;
          mirrored = true;
          break;
        default:
          break;
      }
    }
    map.patch[static_cast<std::size_t>(local + map.ghost)] = p;
    map.mirrored[static_cast<std::size_t>(local + map.ghost)] = mirrored;
  }
  return map;
}

// Local coordinates in [begin, end) whose patch coordinate lies in [lo, hi).
struct TileLocalList {
  std::size_t count = 0U;
  std::array<std::ptrdiff_t, k_max_tile_extent> local{};
  std::array<std::ptrdiff_t, k_max_tile_extent> patch{};
};

[[nodiscard]] inline TileLocalList tileLocalsIn(const TileAxisMap& map, std::ptrdiff_t begin,
                                                std::ptrdiff_t end, std::int64_t lo,
                                                std::int64_t hi) noexcept {
  TileLocalList list{};
  for (std::ptrdiff_t local = begin; local < end; ++local) {
    const std::ptrdiff_t p = map.at(local);
    if (p >= lo && p < hi) {
      list.local[list.count] = local;
      list.patch[list.count] = p;
      ++list.count;
    }
  }
  return list;
}

}  // namespace cosmosim::mhd::internal
