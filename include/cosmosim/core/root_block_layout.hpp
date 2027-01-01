#pragma once

// Fixed-size root grid blocks (numerics.amr_root_block_cells, order A33).
//
// The root grid is cut into cubes of `block_cells` cells a side. The cut
// depends only on the box, the global gas cell count and the deck, never on
// the rank count, so refinement decided per patch is the same on any number
// of ranks. The gas must be a lattice of cubic cells that fills the box from
// its origin; anything else is refused.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cosmosim::core {

struct RootBlockLayout {
  std::array<std::uint64_t, 3> cells{};   // root cells per axis
  std::array<std::uint64_t, 3> blocks{};  // blocks per axis
  std::uint32_t block_cells = 0;
  double cell_width = 0.0;

  [[nodiscard]] std::uint64_t blockCount() const noexcept { return blocks[0] * blocks[1] * blocks[2]; }

  // Cell index along one axis of a cell centre; refuses an off-lattice centre.
  [[nodiscard]] std::uint64_t cellIndex(double center, std::size_t axis) const {
    const double scaled = center / cell_width - 0.5;
    const double rounded = std::nearbyint(scaled);
    if (!(std::abs(scaled - rounded) <= 1.0e-6) || rounded < 0.0 ||
        rounded >= static_cast<double>(cells[axis])) {
      throw std::runtime_error(
          "numerics.amr_root_block_cells: a gas cell centre is not on the cubic lattice that fills the box");
    }
    return static_cast<std::uint64_t>(rounded);
  }

  // Blocks are numbered with x slowest, so contiguous ranges are compact slabs.
  [[nodiscard]] std::uint64_t blockOrdinal(double x, double y, double z) const {
    const std::uint64_t i = cellIndex(x, 0) / block_cells;
    const std::uint64_t j = cellIndex(y, 1) / block_cells;
    const std::uint64_t k = cellIndex(z, 2) / block_cells;
    return (i * blocks[1] + j) * blocks[2] + k;
  }

  // Initial owner of a block: equal runs of block numbers.
  [[nodiscard]] int blockOwner(std::uint64_t ordinal, int world_size) const noexcept {
    return static_cast<int>(ordinal * static_cast<std::uint64_t>(world_size) / blockCount());
  }
};

[[nodiscard]] inline RootBlockLayout makeRootBlockLayout(
    const std::array<double, 3>& box, std::uint64_t global_gas_cells, std::uint32_t block_cells) {
  const double volume = box[0] * box[1] * box[2];
  if (block_cells == 0U || global_gas_cells == 0U || !(volume > 0.0)) {
    throw std::runtime_error("numerics.amr_root_block_cells needs a box and gas cells");
  }
  RootBlockLayout layout;
  layout.block_cells = block_cells;
  layout.cell_width = std::cbrt(volume / static_cast<double>(global_gas_cells));
  std::uint64_t product = 1U;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const double count = box[axis] / layout.cell_width;
    const double rounded = std::nearbyint(count);
    if (!(rounded >= 1.0) || !(std::abs(count - rounded) <= 1.0e-6 * rounded)) {
      throw std::runtime_error(
          "numerics.amr_root_block_cells: the gas cells do not form a lattice of cubic cells filling the box");
    }
    layout.cells[axis] = static_cast<std::uint64_t>(rounded);
    if (layout.cells[axis] % block_cells != 0U) {
      throw std::runtime_error(
          "numerics.amr_root_block_cells = " + std::to_string(block_cells) +
          " does not divide the root grid of " + std::to_string(layout.cells[axis]) + " cells");
    }
    layout.blocks[axis] = layout.cells[axis] / block_cells;
    product *= layout.cells[axis];
  }
  if (product != global_gas_cells) {
    throw std::runtime_error(
        "numerics.amr_root_block_cells: the gas cell count does not fill the cubic lattice of the box");
  }
  return layout;
}

}  // namespace cosmosim::core
