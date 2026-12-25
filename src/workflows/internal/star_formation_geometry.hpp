#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_patch_indexing.hpp"
#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::workflows::internal {

struct StarFormationPatchCellGeometry {
  bool valid = false;
  std::uint32_t patch_index = 0;
  std::uint32_t local_index = 0;
  std::uint32_t nx = 0;
  std::uint32_t ny = 0;
  std::uint32_t nz = 0;
  std::uint32_t first_cell = 0;
  double dx_stored = 0.0;
  double dy_stored = 0.0;
  double dz_stored = 0.0;
};

[[nodiscard]] inline StarFormationPatchCellGeometry starFormationPatchCellGeometry(
    const core::SimulationState& state,
    std::uint32_t cell_index) {
  StarFormationPatchCellGeometry geometry;
  if (cell_index >= state.cells.size() || cell_index >= state.cells.patch_index.size()) {
    return geometry;
  }
  const std::uint32_t patch_index = state.cells.patch_index[cell_index];
  if (patch_index >= state.patches.size()) {
    return geometry;
  }
  const std::uint32_t first_cell = state.patches.first_cell[patch_index];
  const std::uint32_t cell_count = state.patches.cell_count[patch_index];
  if (cell_index < first_cell || cell_index >= first_cell + cell_count) {
    return geometry;
  }
  const std::uint32_t nx = state.patches.cell_dim_x[patch_index];
  const std::uint32_t ny = state.patches.cell_dim_y[patch_index];
  const std::uint32_t nz = state.patches.cell_dim_z[patch_index];
  const double extent_x = state.patches.extent_x_comoving[patch_index];
  const double extent_y = state.patches.extent_y_comoving[patch_index];
  const double extent_z = state.patches.extent_z_comoving[patch_index];
  if (nx == 0U || ny == 0U || nz == 0U || !(extent_x > 0.0) || !(extent_y > 0.0) ||
      !(extent_z > 0.0) || static_cast<std::uint64_t>(nx) * ny * nz != cell_count) {
    return geometry;
  }
  const std::uint32_t local_index = cell_index - first_cell;
  geometry.valid = true;
  geometry.patch_index = patch_index;
  geometry.local_index = local_index;
  geometry.nx = nx;
  geometry.ny = ny;
  geometry.nz = nz;
  geometry.first_cell = first_cell;
  geometry.dx_stored = extent_x / static_cast<double>(nx);
  geometry.dy_stored = extent_y / static_cast<double>(ny);
  geometry.dz_stored = extent_z / static_cast<double>(nz);
  return geometry;
}

// Dense rows of a patch may be stored in any order. A slot is first_cell plus the
// x-fastest lattice index, located by the geometry of the cell centre.
struct StarFormationLatticeRows {
  std::vector<std::uint32_t> row_by_slot;
  std::vector<std::uint32_t> slot_by_row;
};

[[nodiscard]] inline StarFormationLatticeRows buildStarFormationLatticeRows(
    const core::SimulationState& state) {
  constexpr std::uint32_t k_unset = std::numeric_limits<std::uint32_t>::max();
  StarFormationLatticeRows lattice;
  lattice.row_by_slot.assign(state.cells.size(), k_unset);
  lattice.slot_by_row.assign(state.cells.size(), k_unset);
  for (std::uint32_t row = 0U; row < state.cells.size(); ++row) {
    const StarFormationPatchCellGeometry geometry = starFormationPatchCellGeometry(state, row);
    if (!geometry.valid) {
      continue;
    }
    const std::uint32_t slot = geometry.first_cell + static_cast<std::uint32_t>(
        amr::patchLocalCellForRow(
            state, amr::patchDescriptorFromStateRow(state, geometry.patch_index), row,
            "star-formation patch gradient").linear_index);
    if (lattice.row_by_slot[slot] != k_unset) {
      throw std::runtime_error(
          "star-formation patch gradient: cell centres do not cover the patch lattice");
    }
    lattice.row_by_slot[slot] = row;
    lattice.slot_by_row[row] = slot;
  }
  return lattice;
}

[[nodiscard]] inline double starFormationDerivativeAtCell(
    std::span<const double> field,
    const StarFormationPatchCellGeometry& geometry,
    int axis,
    double physical_spacing,
    std::uint32_t center_row,
    const StarFormationLatticeRows& lattice) {
  if (!(physical_spacing > 0.0) || center_row >= field.size() || !geometry.valid ||
      center_row >= lattice.slot_by_row.size() ||
      lattice.slot_by_row[center_row] >= lattice.row_by_slot.size()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const std::uint32_t local = lattice.slot_by_row[center_row] - geometry.first_cell;
  std::uint32_t stride = 1U;
  std::uint32_t dimension = geometry.nx;
  if (axis == 1) {
    stride = geometry.nx;
    dimension = geometry.ny;
  } else if (axis == 2) {
    stride = geometry.nx * geometry.ny;
    dimension = geometry.nz;
  }
  const std::uint32_t coordinate = (local / stride) % (dimension == 0U ? 1U : dimension);
  if (dimension <= 1U) {
    return 0.0;
  }

  const auto row_with_axis = [&](std::uint32_t value) {
    return lattice.row_by_slot[geometry.first_cell + local - coordinate * stride + value * stride];
  };

  if (coordinate > 0U && coordinate + 1U < dimension) {
    const std::uint32_t left = row_with_axis(coordinate - 1U);
    const std::uint32_t right = row_with_axis(coordinate + 1U);
    if (left >= field.size() || right >= field.size()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return (field[right] - field[left]) / (2.0 * physical_spacing);
  }
  if (coordinate == 0U) {
    const std::uint32_t right = row_with_axis(1U);
    return right < field.size() ? (field[right] - field[center_row]) / physical_spacing
                                : std::numeric_limits<double>::quiet_NaN();
  }
  const std::uint32_t left = row_with_axis(coordinate - 1U);
  return left < field.size() ? (field[center_row] - field[left]) / physical_spacing
                             : std::numeric_limits<double>::quiet_NaN();
}

[[nodiscard]] inline bool starFormationPatchIsLeaf(
    const core::SimulationState& state,
    std::uint32_t patch_index,
    std::span<const std::uint64_t> patch_ids_with_children) {
  if (patch_index >= state.patches.size()) {
    return true;
  }
  return !std::binary_search(patch_ids_with_children.begin(),
      patch_ids_with_children.end(), state.patches.patch_id[patch_index]);
}

}  // namespace cosmosim::workflows::internal
