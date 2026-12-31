#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#include "cosmosim/core/config.hpp"

namespace cosmosim::workflows::internal {

// Gas gravitational softening that follows the cell size, as in AREPO
// (Springel 2010, arXiv:0901.4107; IllustrisTNG uses factor 2.5):
//   epsilon = factor * r_cell, r_cell = (3 V / 4 pi)^(1/3), comoving.
// The configured gas softening is the floor. The ceiling is the certified
// periodic TreePM envelope epsilon <= 0.20 r_s; it is never exceeded unless the
// floor itself does, which config validation refuses.
[[nodiscard]] inline double gasCellSofteningComoving(
    const std::array<double, 3>& cell_width_comoving,
    double factor,
    double floor_comoving,
    double ceiling_comoving) {
  const double volume = cell_width_comoving[0] * cell_width_comoving[1] * cell_width_comoving[2];
  const double radius = std::cbrt(3.0 * volume / (4.0 * std::numbers::pi_v<double>));
  return std::max(floor_comoving, std::min(factor * radius, ceiling_comoving));
}

// 0.20 r_s with r_s = treepm_asmth_cells * cbrt(PM cell volume), the same split
// scale the gravity runtime and config validation use.
[[nodiscard]] inline double gasCellSofteningCeilingComoving(const core::SimulationConfig& config) {
  const std::array<double, 3> box = core::boxSizeCode(config);
  const double mesh_spacing = std::cbrt(
      (box[0] / static_cast<double>(config.numerics.treepm_pm_grid_nx)) *
      (box[1] / static_cast<double>(config.numerics.treepm_pm_grid_ny)) *
      (box[2] / static_cast<double>(config.numerics.treepm_pm_grid_nz)));
  return 0.20 * (config.numerics.treepm_asmth_cells * mesh_spacing);
}

}  // namespace cosmosim::workflows::internal
