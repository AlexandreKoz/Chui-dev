#pragma once

// Shock sensor of mhd.dual_energy = entropy_shock_v1
// (chui_mhd_dual_energy_contract_v01.md, section 8).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace cosmosim::mhd::internal {

inline constexpr int k_shock_sensor_reach = 3;               // cells read along each axis
inline constexpr double k_shock_sensor_density_ratio = 1.5;  // owner, 2027-01-01

// velocity(component, axis, offset) and density(axis, offset) read the cell at
// `offset` cells along `axis`, offsets -3..3. Any non-finite value (a cell that
// does not exist) means "no shock".
template <class Velocity, class Density>
[[nodiscard]] bool isShockCell(const Velocity& velocity, const Density& density,
                               const std::array<double, 3>& spacing, double sound_speed) {
  std::array<std::array<double, 3>, 3> gradient{};
  double largest_change = 0.0;
  for (std::size_t component = 0; component < 3U; ++component) {
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      double low = velocity(component, axis, 0);
      double high = low;
      for (int offset = -k_shock_sensor_reach; offset <= k_shock_sensor_reach; ++offset) {
        const double value = velocity(component, axis, offset);
        if (!std::isfinite(value)) {
          return false;
        }
        low = std::min(low, value);
        high = std::max(high, value);
      }
      largest_change = std::max(largest_change, high - low);
      gradient[component][axis] =
          (velocity(component, axis, 1) - velocity(component, axis, -1)) / (2.0 * spacing[axis]);
    }
  }
  const double divergence = gradient[0][0] + gradient[1][1] + gradient[2][2];
  const double curl = std::hypot(gradient[2][1] - gradient[1][2], gradient[0][2] - gradient[2][0],
                                 gradient[1][0] - gradient[0][1]);
  // The direction of strongest compression stands in for the shock normal.
  std::size_t d = 0U;
  for (std::size_t axis = 1U; axis < 3U; ++axis) {
    if (gradient[axis][axis] < gradient[d][d]) {
      d = axis;
    }
  }
  if (!(-divergence * spacing[d] > sound_speed && -divergence > curl)) {
    return false;
  }
  // A narrow jump: most of the normal velocity change within +-3 cells sits
  // within +-1, and it dominates every velocity change nearby.
  const double wide = velocity(d, d, -3) - velocity(d, d, 3);
  const double narrow = velocity(d, d, -1) - velocity(d, d, 1);
  if (!(wide > 0.0 && narrow > 0.5 * largest_change)) {
    return false;
  }
  const double behind = density(d, -2);
  const double ahead = density(d, 2);
  return std::max(behind, ahead) > k_shock_sensor_density_ratio * std::min(behind, ahead);
}

}  // namespace cosmosim::mhd::internal
