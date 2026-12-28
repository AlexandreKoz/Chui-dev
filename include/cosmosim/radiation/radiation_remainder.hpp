#pragma once

// Compensated species updates for photochemistry. A composition lane holds a
// species mass in one double, so a change below half an ulp of the lane is
// lost when it is added. The part a lane cannot hold is kept in a second
// double (the remainder, persisted with the radiation state): the species is
// value + remainder. Requires IEEE evaluation order (no -ffast-math).

namespace cosmosim::radiation {

// Adds delta to the pair (value, remainder). On return value is the rounded
// species mass and remainder what value cannot represent. A pair whose total
// is below zero keeps it in the remainder with value 0: nothing is clipped.
// Returns the change of (value + remainder) actually recorded.
inline double addWithRemainder(double& value, double& remainder, double delta) noexcept {
  const double value0 = value;
  const double remainder0 = remainder;
  // Two-sum of value and delta: sum + error == value + delta exactly.
  const double sum = value + delta;
  const double virtual_delta = sum - value;
  const double error = (value - (sum - virtual_delta)) + (delta - virtual_delta);
  const double low = error + remainder;
  value = sum + low;
  remainder = low - (value - sum);
  if (value < 0.0) {
    remainder += value;
    value = 0.0;
  }
  // Differences first: both are small against the lane.
  return (value - value0) + (remainder - remainder0);
}

}  // namespace cosmosim::radiation
