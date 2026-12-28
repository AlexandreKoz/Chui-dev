// Pass 09 (M07-01, M07-02, M07-05, F2, F3) verification SOURCE for the
// composite constrained ratio-two magnetic prolongation and the normative
// divergence measure. NOT_RUN: written in a source-only campaign; no build or
// execution evidence exists for this file.
//
// Covered contracts:
//   * prescribed (existing fine) subfaces with non-linear (twist) content are
//     reproduced exactly and the interior solve stays solenoidal;
//   * two same-level parents sharing a plane produce bitwise-identical shared
//     subfaces even with DIFFERENT interior fallback decisions;
//   * anisotropic cells (flux form, aspect ratio never enters);
//   * restriction o prolongation = identity;
//   * prescribed authority that does not sum to the parent face is rejected;
//   * NaN / Inf never pass the normative divergence measure.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "../../support/test_require.hpp"
#include "cosmosim/mhd/mhd_amr.hpp"
#include "cosmosim/mhd/mhd_geometry.hpp"

namespace {

using cosmosim::mhd::MhdAmrSynchronizer;
using cosmosim::mhd::MhdEdgeEmfStorage;
using cosmosim::mhd::MhdFaceFluxStorage;
using cosmosim::mhd::MhdNormativeDivergence;
using cosmosim::mhd::MhdPatchGeometry;
using cosmosim::mhd::MhdProlongationConstraints;
using cosmosim::mhd::MhdProlongationFaceMode;

constexpr double k_tolerance = 1.0e-12;

MhdPatchGeometry patch(std::array<std::size_t, 3> n, std::array<double, 3> spacing,
                       std::array<double, 3> origin) {
  MhdPatchGeometry g{};
  g.nx = n[0];
  g.ny = n[1];
  g.nz = n[2];
  g.dx_comoving = spacing[0];
  g.dy_comoving = spacing[1];
  g.dz_comoving = spacing[2];
  g.origin_x_comoving = origin[0];
  g.origin_y_comoving = origin[1];
  g.origin_z_comoving = origin[2];
  return g;
}

// Smooth vector potential evaluated at GLOBAL edge-centre coordinates, so two
// patches sharing faces compute bitwise-identical shared fluxes.
double potential(std::size_t component, double x, double y, double z) {
  switch (component) {
    case 0: return 0.3 * std::sin(1.7 * y + 0.4 * z) + 0.05 * x * y;
    case 1: return 0.2 * std::cos(1.3 * z + 0.9 * x) + 0.11 * z * z;
    default: return 0.25 * std::sin(2.1 * x - 0.6 * y) + 0.07 * x * y * z;
  }
}

// Phi = C(A) (discrete curl of edge-integrated potential): exactly solenoidal.
MhdFaceFluxStorage solenoidal(const MhdPatchGeometry& g) {
  MhdFaceFluxStorage faces(g);
  MhdEdgeEmfStorage a(g);
  for (std::size_t k = 0; k <= g.nz; ++k) {
    for (std::size_t j = 0; j <= g.ny; ++j) {
      for (std::size_t i = 0; i <= g.nx; ++i) {
        const double x = g.origin_x_comoving + static_cast<double>(i) * g.dx_comoving;
        const double y = g.origin_y_comoving + static_cast<double>(j) * g.dy_comoving;
        const double z = g.origin_z_comoving + static_cast<double>(k) * g.dz_comoving;
        if (i < g.nx) {
          a.emfX()[g.edgeIndexX(i, j, k)] = potential(0, x + 0.5 * g.dx_comoving, y, z) * g.dx_comoving;
        }
        if (j < g.ny) {
          a.emfY()[g.edgeIndexY(i, j, k)] = potential(1, x, y + 0.5 * g.dy_comoving, z) * g.dy_comoving;
        }
        if (k < g.nz) {
          a.emfZ()[g.edgeIndexZ(i, j, k)] = potential(2, x, y, z + 0.5 * g.dz_comoving) * g.dz_comoving;
        }
      }
    }
  }
  // Phi <- Phi - dt C(E) with dt = -1 gives Phi = C(A).
  cosmosim::mhd::applyConstrainedTransportUpdate(g, faces.fluxX(), faces.fluxY(), faces.fluxZ(),
                                                 a.emfX(), a.emfY(), a.emfZ(), -1.0);
  return faces;
}

MhdNormativeDivergence measure(const std::array<MhdFaceFluxStorage, 8>& children) {
  MhdNormativeDivergence d{};
  double b_ref = 0.0;
  for (const auto& c : children) {
    b_ref = std::max(b_ref, cosmosim::mhd::maxFaceDerivedField(c.geometry(), c.fluxX(), c.fluxY(),
                                                                 c.fluxZ()));
  }
  for (const auto& c : children) {
    cosmosim::mhd::accumulateNormativeDivergence(c.geometry(), c.fluxX(), c.fluxY(), c.fluxZ(),
                                                 b_ref, d);
  }
  return d;
}

// Upper-x plane of a parent (axis 0, side 1): t1 = y, t2 = z.
void testPrescribedTwistAuthority() {
  const MhdPatchGeometry g = patch({4, 4, 4}, {0.25, 0.25, 0.25}, {0.0, 0.0, 0.0});
  const MhdFaceFluxStorage parent = solenoidal(g);
  MhdProlongationConstraints constraints{};
  auto& plane = constraints.planes[1];
  plane.mode = MhdProlongationFaceMode::kPrescribed;
  plane.prescribed_mask.assign(g.ny * g.nz, 1U);
  plane.prescribed_flux.assign(4U * g.ny * g.nz, 0.0);
  for (std::size_t b = 0; b < g.nz; ++b) {
    for (std::size_t a = 0; a < g.ny; ++a) {
      const double phi = parent.faceFluxX(g.nx, a, b);
      const double eps = 0.01 * (1.0 + static_cast<double>(a + 3U * b));
      for (std::size_t q = 0; q < 4U; ++q) {
        const double s1 = (q & 1U) != 0U ? 1.0 : -1.0;
        const double s2 = (q >> 1U) != 0U ? 1.0 : -1.0;
        // Zero-sum perturbation with slope AND bilinear twist content.
        const double value = 0.25 * phi + eps * (0.7 * s1 - 0.2 * s2 + 0.9 * s1 * s2);
        plane.prescribed_flux[(2U * a + (q & 1U)) + 2U * g.ny * (2U * b + (q >> 1U))] = value;
      }
    }
  }
  std::array<MhdFaceFluxStorage, 8> children{};
  const auto result = MhdAmrSynchronizer::prolongFaceFluxesConstrained(
      g, parent.fluxX(), parent.fluxY(), parent.fluxZ(), constraints, children, k_tolerance);
  CHUI_REQUIRE(result.ok);
  CHUI_REQUIRE(measure(children).within(k_tolerance));
  // Prescribed subfaces are reproduced exactly on the children's upper-x plane.
  for (std::size_t c = 1U; c < 8U; c += 2U) {  // di = 1 children
    const std::size_t dj = (c >> 1U) & 1U;
    const std::size_t dk = c >> 2U;
    const MhdFaceFluxStorage& child = children[c];
    for (std::size_t k = 0; k < g.nz; ++k) {
      for (std::size_t j = 0; j < g.ny; ++j) {
        const std::size_t f1 = dj * g.ny + j;
        const std::size_t f2 = dk * g.nz + k;
        CHUI_REQUIRE(child.faceFluxX(g.nx, j, k) == plane.prescribed_flux[f1 + 2U * g.ny * f2]);
      }
    }
  }
  // Restriction recovers the parent exactly (subfaces sum to parent faces).
  MhdFaceFluxStorage restored(g);
  MhdAmrSynchronizer::restrictFaceFluxes(g, restored.fluxX(), restored.fluxY(), restored.fluxZ(),
                                         children);
  for (std::size_t i = 0; i < parent.fluxX().size(); ++i) {
    CHUI_REQUIRE(std::abs(restored.fluxX()[i] - parent.fluxX()[i]) <= 1.0e-14);
  }
  // Inconsistent authority (sum != parent face) is refused.
  plane.prescribed_flux[0] += 1.0e-3;
  const auto bad = MhdAmrSynchronizer::prolongFaceFluxesConstrained(
      g, parent.fluxX(), parent.fluxY(), parent.fluxZ(), constraints, children, k_tolerance);
  CHUI_REQUIRE(!bad.ok);
}

// Two same-level parents P | Q sharing the plane x = 1, refining together with
// DIFFERENT interior fallback: the shared subfaces must be bitwise identical.
void testSimultaneousNeighboursAgree() {
  const MhdPatchGeometry gp = patch({4, 4, 4}, {0.25, 0.25, 0.25}, {0.0, 0.0, 0.0});
  const MhdPatchGeometry gq = patch({4, 4, 4}, {0.25, 0.25, 0.25}, {1.0, 0.0, 0.0});
  const MhdFaceFluxStorage p = solenoidal(gp);
  const MhdFaceFluxStorage q = solenoidal(gq);
  MhdProlongationConstraints cp{};
  MhdProlongationConstraints cq{};
  cq.zero_interior_slopes = true;  // Q needed the interior fallback, P did not
  std::array<MhdFaceFluxStorage, 8> pc{};
  std::array<MhdFaceFluxStorage, 8> qc{};
  CHUI_REQUIRE(MhdAmrSynchronizer::prolongFaceFluxesConstrained(gp, p.fluxX(), p.fluxY(), p.fluxZ(),
                                                                cp, pc, k_tolerance)
                   .ok);
  CHUI_REQUIRE(MhdAmrSynchronizer::prolongFaceFluxesConstrained(gq, q.fluxX(), q.fluxY(), q.fluxZ(),
                                                                cq, qc, k_tolerance)
                   .ok);
  for (std::size_t c = 0; c < 8U; c += 2U) {  // P upper-x children vs Q lower-x children
    const MhdFaceFluxStorage& left = pc[c + 1U];
    const MhdFaceFluxStorage& right = qc[c];
    for (std::size_t k = 0; k < gp.nz; ++k) {
      for (std::size_t j = 0; j < gp.ny; ++j) {
        CHUI_REQUIRE(left.faceFluxX(gp.nx, j, k) == right.faceFluxX(0, j, k));
      }
    }
  }
  CHUI_REQUIRE(measure(pc).within(k_tolerance));
  CHUI_REQUIRE(measure(qc).within(k_tolerance));
}

void testAnisotropicCells() {
  const MhdPatchGeometry g = patch({4, 6, 2}, {0.1, 0.37, 1.9}, {0.2, -0.4, 1.0});
  const MhdFaceFluxStorage parent = solenoidal(g);
  std::array<MhdFaceFluxStorage, 8> children{};
  const auto result = MhdAmrSynchronizer::prolongFaceFluxesConstrained(
      g, parent.fluxX(), parent.fluxY(), parent.fluxZ(), MhdProlongationConstraints{}, children,
      k_tolerance);
  CHUI_REQUIRE(result.ok);
  CHUI_REQUIRE(measure(children).within(k_tolerance));
}

// MHD-F1: boundary data that is a pure checkerboard on the two parent faces
// normal to axis a, with zero field on the other four, carries no current along a
// at the parent centre. The interior fine edges there must reproduce that for
// non-cubic cells (Toth-Roe); divergence alone does not fix this freedom.
void testInteriorCurlOnNonCubicCells() {
  const std::array<double, 3> spacing{0.1, 0.37, 1.9};
  const MhdPatchGeometry g = patch({2, 2, 2}, spacing, {0.0, 0.0, 0.0});
  const MhdFaceFluxStorage parent(g);  // zero parent flux on every face
  const double amplitude = 0.3;
  for (std::size_t a = 0; a < 3U; ++a) {
    const std::size_t u = (a + 1U) % 3U;
    const std::size_t v = (a + 2U) % 3U;
    MhdProlongationConstraints constraints{};
    auto& plane = constraints.planes[2U * a];
    plane.prescribed_mask.assign(4U, 1U);
    plane.prescribed_flux.assign(16U, 0.0);
    for (std::size_t q = 0; q < 16U; ++q) {
      const std::size_t f1 = q % 4U;
      const std::size_t f2 = q / 4U;
      plane.prescribed_flux[q] = ((f1 + f2) % 2U == 0U) ? amplitude : -amplitude;
    }
    std::array<MhdFaceFluxStorage, 8> children{};
    CHUI_REQUIRE(MhdAmrSynchronizer::prolongFaceFluxesConstrained(
                     g, parent.fluxX(), parent.fluxY(), parent.fluxZ(), constraints, children,
                     k_tolerance)
                     .ok);
    const std::array<double, 3> d{0.5 * spacing[0], 0.5 * spacing[1], 0.5 * spacing[2]};
    for (const MhdFaceFluxStorage& child : {children[0]}) {
      const auto field = [&](std::size_t axis, const std::array<std::size_t, 3>& c) {
        const double area = d[(axis + 1U) % 3U] * d[(axis + 2U) % 3U];
        const double flux = axis == 0U ? child.faceFluxX(c[0], c[1], c[2])
                            : axis == 1U ? child.faceFluxY(c[0], c[1], c[2])
                                         : child.faceFluxZ(c[0], c[1], c[2]);
        return flux / area;
      };
      // Curl along a on the interior fine edge at (u, v) = (1, 1).
      std::array<std::size_t, 3> lo_u{};
      lo_u[u] = 1U;  // u-normal face below the edge in v
      std::array<std::size_t, 3> hi_u = lo_u;
      hi_u[v] = 1U;
      std::array<std::size_t, 3> lo_v{};
      lo_v[v] = 1U;
      std::array<std::size_t, 3> hi_v = lo_v;
      hi_v[u] = 1U;
      const double dv_du = (field(v, hi_v) - field(v, lo_v)) / d[u];
      const double du_dv = (field(u, hi_u) - field(u, lo_u)) / d[v];
      CHUI_REQUIRE(std::abs(dv_du) + std::abs(du_dv) > 1.0e-3);  // non-trivial interior field
      CHUI_REQUIRE(std::abs(dv_du - du_dv) <= 1.0e-12 * (std::abs(dv_du) + std::abs(du_dv)));
    }
  }
}

// MHD-F1: a solenoidal linear field (uniform current) is reproduced on every
// fine face, including the parent's edge cells, so no current appears at patch
// edges. Regrid prolongs each parent from its own faces only.
void testLinearFieldUpToPatchEdges() {
  for (const std::array<std::size_t, 3> cells :
       {std::array<std::size_t, 3>{4, 6, 8}, std::array<std::size_t, 3>{2, 4, 2}}) {
    const MhdPatchGeometry g = patch(cells, {0.1, 0.37, 1.9}, {0.2, -0.4, 1.0});
    // B = (0.3 + 0.7 y - 0.2 z, -0.1 + 0.4 z + 0.9 x, 0.2 - 0.6 x + 0.5 y).
    const auto fill = [](MhdFaceFluxStorage& faces) {
      const MhdPatchGeometry& p = faces.geometry();
      const std::array<double, 3> d{p.dx_comoving, p.dy_comoving, p.dz_comoving};
      const std::array<double, 3> o{p.origin_x_comoving, p.origin_y_comoving, p.origin_z_comoving};
      const std::array<std::size_t, 3> n{p.nx, p.ny, p.nz};
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        std::span<double> lane = axis == 0U ? faces.fluxX()
                                            : (axis == 1U ? faces.fluxY() : faces.fluxZ());
        std::array<std::size_t, 3> extent = n;
        ++extent[axis];
        for (std::size_t k = 0; k < extent[2]; ++k) {
          for (std::size_t j = 0; j < extent[1]; ++j) {
            for (std::size_t i = 0; i < extent[0]; ++i) {
              const std::array<std::size_t, 3> c{i, j, k};
              std::array<double, 3> x{};
              for (std::size_t a = 0; a < 3U; ++a) {
                x[a] = o[a] + (static_cast<double>(c[a]) + (a == axis ? 0.0 : 0.5)) * d[a];
              }
              const std::array<double, 3> b{0.3 + 0.7 * x[1] - 0.2 * x[2],
                                            -0.1 + 0.4 * x[2] + 0.9 * x[0],
                                            0.2 - 0.6 * x[0] + 0.5 * x[1]};
              lane[i + extent[0] * (j + extent[1] * k)] =
                  b[axis] * d[(axis + 1U) % 3U] * d[(axis + 2U) % 3U];
            }
          }
        }
      }
    };
    MhdFaceFluxStorage parent(g);
    fill(parent);
    std::array<MhdFaceFluxStorage, 8> children{};
    CHUI_REQUIRE(MhdAmrSynchronizer::prolongFaceFluxesConstrained(
                     g, parent.fluxX(), parent.fluxY(), parent.fluxZ(), MhdProlongationConstraints{},
                     children, k_tolerance)
                     .ok);
    for (const MhdFaceFluxStorage& child : children) {
      MhdFaceFluxStorage exact(child.geometry());
      fill(exact);
      for (std::size_t i = 0; i < child.fluxX().size(); ++i) {
        CHUI_REQUIRE(std::abs(child.fluxX()[i] - exact.fluxX()[i]) <= 1.0e-12);
      }
      for (std::size_t i = 0; i < child.fluxY().size(); ++i) {
        CHUI_REQUIRE(std::abs(child.fluxY()[i] - exact.fluxY()[i]) <= 1.0e-12);
      }
      for (std::size_t i = 0; i < child.fluxZ().size(); ++i) {
        CHUI_REQUIRE(std::abs(child.fluxZ()[i] - exact.fluxZ()[i]) <= 1.0e-12);
      }
    }
  }
}

void testNonFiniteRejected() {
  const MhdPatchGeometry g = patch({2, 2, 2}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
  MhdFaceFluxStorage faces = solenoidal(g);
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    for (const double poison : {std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity()}) {
      MhdFaceFluxStorage bad = faces;
      std::span<double> lane = axis == 0U ? bad.fluxX() : (axis == 1U ? bad.fluxY() : bad.fluxZ());
      lane[1] = poison;
      MhdNormativeDivergence d{};
      cosmosim::mhd::accumulateNormativeDivergence(g, bad.fluxX(), bad.fluxY(), bad.fluxZ(), 1.0, d);
      CHUI_REQUIRE(!d.finite() && !d.within(1.0));
      CHUI_REQUIRE(!(cosmosim::mhd::maxNormalizedFaceDivergence(g, bad.fluxX(), bad.fluxY(),
                                                                bad.fluxZ(), 1.0) <= 1.0));
      CHUI_REQUIRE(!std::isfinite(
          cosmosim::mhd::maxFaceDerivedField(g, bad.fluxX(), bad.fluxY(), bad.fluxZ())));
      std::array<MhdFaceFluxStorage, 8> children{};
      CHUI_REQUIRE(!MhdAmrSynchronizer::prolongFaceFluxesConstrained(
                        g, bad.fluxX(), bad.fluxY(), bad.fluxZ(), MhdProlongationConstraints{},
                        children, k_tolerance)
                        .ok);
    }
  }
}

}  // namespace

int main() {
  testPrescribedTwistAuthority();
  testSimultaneousNeighboursAgree();
  testAnisotropicCells();
  testInteriorCurlOnNonCubicCells();
  testLinearFieldUpToPatchEdges();
  testNonFiniteRejected();
  return 0;
}
