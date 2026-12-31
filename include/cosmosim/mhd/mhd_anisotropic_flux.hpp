#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

// Limited symmetric anisotropic diffusion flux of Sharma & Hammett (2007,
// J. Comput. Phys. 227, 123), shared by the uniform-grid cosmic ray kernels and
// the MHD level stepper so that there is one implementation (contract CR02).
namespace cosmosim::mhd {

// Monotonized-central limiter of the four one-sided transverse differences of
// the two cells sharing a face.
[[nodiscard]] inline double limitedTransverseSlope(double a, double b, double c, double d) noexcept {
  const bool all_positive = a > 0.0 && b > 0.0 && c > 0.0 && d > 0.0;
  const bool all_negative = a < 0.0 && b < 0.0 && c < 0.0 && d < 0.0;
  if (!all_positive && !all_negative) return 0.0;
  const double magnitude = std::min({2.0 * std::abs(a), 2.0 * std::abs(b), 2.0 * std::abs(c), 2.0 * std::abs(d),
                                     std::abs(a + b + c + d) / 4.0});
  return all_positive ? magnitude : -magnitude;
}

// Flux along `axis` through a face with cell-averaged field `b_face` and
// gradient `gradient`. A field no stronger than `weak_field_threshold` has no
// usable direction: the flux is then isotropic with `kappa_weak`.
[[nodiscard]] inline double anisotropicFaceFlux(const std::array<double, 3>& b_face,
                                                const std::array<double, 3>& gradient, std::size_t axis,
                                                double kappa_parallel, double kappa_perpendicular,
                                                double kappa_weak, double weak_field_threshold) noexcept {
  const double magnitude =
      std::sqrt(b_face[0] * b_face[0] + b_face[1] * b_face[1] + b_face[2] * b_face[2]);
  if (!(magnitude > weak_field_threshold) || magnitude == 0.0) {
    return -kappa_weak * gradient[axis];
  }
  const std::array<double, 3> b{b_face[0] / magnitude, b_face[1] / magnitude, b_face[2] / magnitude};
  const double along = b[0] * gradient[0] + b[1] * gradient[1] + b[2] * gradient[2];
  return -kappa_parallel * b[axis] * along - kappa_perpendicular * (gradient[axis] - b[axis] * along);
}

}  // namespace cosmosim::mhd
