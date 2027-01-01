#include "cosmosim/amr/amr_production_regrid.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "amr/internal/amr_periodic_topology.hpp"
#include "cosmosim/amr/amr_patch_indexing.hpp"
#include "cosmosim/core/checked_arithmetic.hpp"

namespace cosmosim::amr {
namespace {

constexpr double k_tol = 1.0e-10;

[[nodiscard]] std::size_t cellCount(const PatchDescriptor& patch) {
  return checkedPatchCellCount(patch, "production AMR regrid");
}

[[nodiscard]] double minCellWidth(const PatchDescriptor& patch) {
  double width = std::numeric_limits<double>::infinity();
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    width = std::min(width, patch.extent_comov[axis] / static_cast<double>(patch.cell_dims[axis]));
  }
  return width;
}

// Face contact on any of the six sides (periodic minimum image on periodic
// axes), with positive-area transverse overlap.
[[nodiscard]] bool patchesTouch(
    const PatchDescriptor& a, const PatchDescriptor& b, const internal::AmrPeriodicFrame& frame) {
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const double a_lo = a.origin_comov[axis];
    const double a_hi = a_lo + a.extent_comov[axis];
    const double b_lo = b.origin_comov[axis];
    const double b_hi = b_lo + b.extent_comov[axis];
    const double scale = std::max({1.0, std::abs(a_hi), std::abs(b_hi)});
    const bool contact =
        std::abs(internal::minImageDifference(frame, axis, a_lo, b_hi)) <= k_tol * scale ||
        std::abs(internal::minImageDifference(frame, axis, a_hi, b_lo)) <= k_tol * scale;
    if (!contact) {
      continue;
    }
    bool overlap = true;
    for (std::size_t other = 0; other < 3U && overlap; ++other) {
      if (other == axis) continue;
      const double lo = std::max(a.origin_comov[other], b.origin_comov[other]);
      const double hi = std::min(a.origin_comov[other] + a.extent_comov[other],
                                 b.origin_comov[other] + b.extent_comov[other]);
      overlap = hi - lo > k_tol * std::max(1.0, std::abs(hi));
    }
    if (overlap) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool quiescent(const core::SimulationState& state) {
  return state.amr_temporal_boundary_history.empty() && state.pending_flux_registers.empty();
}

// R1 indicator helpers (in-patch face neighbours, one-sided at patch faces).
struct PhysicsIndicatorValues {
  double cooling_resolution = 0.0;  // N_req dx_phys / (c_s t_cool); > 1 => refine (mandatory)
  double metallicity = 0.0;
  double species = 0.0;
  double vorticity = 0.0;
};

[[nodiscard]] double pairJump(double rho, double pressure, double rho_o, double p_o) {
  const double rho_min = std::max(std::min(rho, rho_o), 1.0e-300);
  const double p_min = std::max(std::min(pressure, p_o), 1.0e-300);
  return std::max(std::abs(rho - rho_o) / rho_min, std::abs(pressure - p_o) / p_min);
}

constexpr std::size_t k_face_base = 12U;  // lo[3], h[3], rho, p, Z, v[3]

[[nodiscard]] double metallicityOf(const core::SimulationState& state, std::uint32_t row) {
  const double mass = state.cells.mass_code[row];
  return mass > 0.0 ? std::max(state.gas_cells.metal_mass_code[row], 0.0) / mass : 0.0;
}

[[nodiscard]] std::size_t speciesLanes(
    const core::SimulationState& state, const ProductionAmrRegridPolicy& policy) {
  const auto& comp = state.gas_composition;
  return policy.physics.species_jump > 0.0 && comp.enabled() ? comp.descriptor().species_lane_count : 0U;
}

[[nodiscard]] double trackedGasMass(const core::GasCompositionSidecar& comp, std::uint32_t row) {
  double mass = 0.0;
  const auto& d = comp.descriptor();
  for (std::uint32_t l = 0; l < d.element_lane_count; ++l) mass += comp.value(d.element_lane_begin + l, row);
  for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) mass += comp.value(d.dust_lane_begin + l, row);
  return mass;
}

// Boundary cells of every rank, looked up by position on the finest lattice.
// Widths are the base cell width times a power of two (2:1 refinement).
class FaceNeighbours {
 public:
  FaceNeighbours(std::span<const double> own, std::span<const double> remote, std::size_t stride,
                 const ProductionAmrRegridPolicy& policy) {
    m_reference.fill(std::numeric_limits<double>::infinity());
    m_unit.fill(std::numeric_limits<double>::infinity());
    const std::array<std::span<const double>, 2> sets{own, remote};
    for (const auto set : sets) {
      for (std::size_t at = 0; at + stride <= set.size(); at += stride) {
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          m_reference[axis] = std::min(m_reference[axis], set[at + axis]);
          m_unit[axis] = std::min(m_unit[axis], set[at + 3U + axis]);
        }
      }
    }
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      m_period[axis] = policy.periodic
          ? std::llround(policy.periodic_box_extent_comoving[axis] / m_unit[axis]) : 0;
    }
    m_cells.reserve((own.size() + remote.size()) / std::max<std::size_t>(stride, 1U));
    for (const auto set : sets) {
      for (std::size_t at = 0; at + stride <= set.size(); at += stride) {
        const double* cell = set.data() + at;
        m_cells.push_back({key(units(cell, cell + 3U), scale(cell + 3U)), cell});
      }
    }
    std::sort(m_cells.begin(), m_cells.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key; });
  }

  // Calls fn(record) for every cell of another patch across the face of the
  // cell (lo, h) on the given axis and side: one cell of the same or twice the
  // width, or four of half the width.
  template <class Fn>
  void across(const std::array<double, 3>& lo, const std::array<double, 3>& h,
              std::size_t axis, int side, Fn&& fn) const {
    const std::array<std::int64_t, 3> at = units(lo.data(), h.data());
    const std::int64_t own = scale(h.data());
    std::array<std::int64_t, 3> size{};
    for (std::size_t a = 0; a < 3U; ++a) size[a] = std::llround(h[a] / m_unit[a]);
    const std::int64_t beyond = side > 0 ? at[axis] + size[axis] : at[axis] - 1;
    for (const std::int64_t width : {own, own * 2}) {
      std::array<std::int64_t, 3> probe = at;
      probe[axis] = beyond;
      for (std::size_t a = 0; a < 3U; ++a) {
        const std::int64_t t = size[a] / own * width;
        probe[a] = floorDivide(wrap(probe[a], a), t) * t;
      }
      if (const double* cell = find(probe, width)) {
        fn(cell);
        return;
      }
    }
    if (own < 2) return;
    const std::size_t u = (axis + 1U) % 3U, v = (axis + 2U) % 3U;
    for (const std::int64_t du : {std::int64_t{0}, size[u] / 2}) {
      for (const std::int64_t dv : {std::int64_t{0}, size[v] / 2}) {
        std::array<std::int64_t, 3> probe = at;
        probe[axis] = wrap(side > 0 ? beyond : at[axis] - size[axis] / 2, axis);
        probe[u] += du;
        probe[v] += dv;
        if (const double* cell = find(probe, own / 2)) fn(cell);
      }
    }
  }

 private:
  using Key = std::array<std::int64_t, 4>;
  struct Entry {
    Key key{};
    const double* cell = nullptr;
  };
  [[nodiscard]] static Key key(const std::array<std::int64_t, 3>& at, std::int64_t width) {
    return {at[0], at[1], at[2], width};
  }
  [[nodiscard]] static std::int64_t floorDivide(std::int64_t value, std::int64_t divisor) {
    return value / divisor - (value % divisor < 0 ? 1 : 0);
  }
  [[nodiscard]] std::int64_t wrap(std::int64_t value, std::size_t axis) const {
    const std::int64_t n = m_period[axis];
    return n > 0 ? ((value % n) + n) % n : value;
  }
  [[nodiscard]] std::array<std::int64_t, 3> units(const double* lo, const double* /*h*/) const {
    std::array<std::int64_t, 3> at{};
    for (std::size_t a = 0; a < 3U; ++a) {
      at[a] = wrap(std::llround((lo[a] - m_reference[a]) / m_unit[a]), a);
    }
    return at;
  }
  [[nodiscard]] std::int64_t scale(const double* h) const { return std::llround(h[0] / m_unit[0]); }
  [[nodiscard]] const double* find(const std::array<std::int64_t, 3>& at, std::int64_t width) const {
    const Key wanted = key(at, width);
    const auto found = std::lower_bound(m_cells.begin(), m_cells.end(), wanted,
        [](const Entry& e, const Key& k) { return e.key < k; });
    return found != m_cells.end() && found->key == wanted ? found->cell : nullptr;
  }
  std::array<double, 3> m_reference{};
  std::array<double, 3> m_unit{};
  std::array<std::int64_t, 3> m_period{};
  std::vector<Entry> m_cells;
};

[[nodiscard]] std::array<double, 3> patchCellWidths(const PatchDescriptor& patch) {
  std::array<double, 3> h{};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    h[axis] = patch.extent_comov[axis] / static_cast<double>(patch.cell_dims[axis]);
  }
  return h;
}

[[nodiscard]] PhysicsIndicatorValues physicsIndicators(
    const core::SimulationState& state, const PatchDescriptor& patch, std::span<const std::uint32_t> rows,
    std::size_t cell, double width, const ProductionAmrRegridPolicy& policy,
    const FaceNeighbours* faces) {
  const PhysicsRefinementIndicators& ind = policy.physics;
  PhysicsIndicatorValues out;
  const std::size_t nx = patch.cell_dims[0], ny = patch.cell_dims[1], nz = patch.cell_dims[2];
  const std::size_t i = cell % nx, j = (cell / nx) % ny, k = cell / (nx * ny);
  const std::uint32_t row = rows[cell];
  const double a = policy.scale_factor > 0.0 ? policy.scale_factor : 1.0;
  const double cs = std::max(state.gas_cells.sound_speed_code[row], 0.0);
  if (ind.cooling_length_cells > 0.0 && row < ind.cooling_time_code.size()) {
    const double t_cool = ind.cooling_time_code[row];
    if (std::isfinite(t_cool) && t_cool > 0.0 && cs > 0.0) {
      out.cooling_resolution = ind.cooling_length_cells * a * width / (cs * t_cool);
    }
  }
  const auto& comp = state.gas_composition;
  const bool species = ind.species_jump > 0.0 && comp.enabled() && comp.descriptor().species_lane_count > 0U;
  const double z_row = metallicityOf(state, row);
  const double m_row = species ? trackedGasMass(comp, row) : 0.0;
  const auto metallicity_step = [&](double z_o) {
    out.metallicity = std::max(out.metallicity,
                               std::abs(z_row - z_o) / std::max({z_row, z_o, ind.metallicity_floor}));
  };
  const auto visit = [&](std::size_t ii, std::size_t jj, std::size_t kk) {
    const std::uint32_t other = rows[ii + nx * (jj + ny * kk)];
    if (ind.metallicity_jump > 0.0) metallicity_step(metallicityOf(state, other));
    if (species) {
      const double m_o = trackedGasMass(comp, other);
      if (m_row > 0.0 && m_o > 0.0) {
        const auto& d = comp.descriptor();
        for (std::uint32_t l = 0; l < d.species_lane_count; ++l) {
          const std::uint32_t lane = d.species_lane_begin + l;
          out.species = std::max(out.species, std::abs(comp.value(lane, row) / m_row - comp.value(lane, other) / m_o));
        }
      }
    }
  };
  if (i > 0U) visit(i - 1U, j, k);
  if (i + 1U < nx) visit(i + 1U, j, k);
  if (j > 0U) visit(i, j - 1U, k);
  if (j + 1U < ny) visit(i, j + 1U, k);
  if (k > 0U) visit(i, j, k - 1U);
  if (k + 1U < nz) visit(i, j, k + 1U);
  const std::array<std::size_t, 3> idx{i, j, k};
  const std::array<std::size_t, 3> dims{nx, ny, nz};
  const std::array<double, 3> h = patchCellWidths(patch);
  std::array<double, 3> lo_corner{};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    lo_corner[axis] = patch.origin_comov[axis] + static_cast<double>(idx[axis]) * h[axis];
  }
  // Across the patch faces of this cell. face_velocity[axis][side] is the mean
  // over the cells found there, face_distance the centre separation.
  std::array<std::array<std::array<double, 3>, 2>, 3> face_velocity{};
  std::array<std::array<double, 2>, 3> face_distance{};
  if (faces != nullptr) {
    const std::size_t lanes = speciesLanes(state, policy);
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      for (std::size_t side = 0; side < 2U; ++side) {
        if (side == 0U ? idx[axis] > 0U : idx[axis] + 1U < dims[axis]) continue;
        std::size_t count = 0U;
        faces->across(lo_corner, h, axis, side == 0U ? -1 : 1, [&](const double* other) {
          if (ind.metallicity_jump > 0.0) metallicity_step(other[8]);
          if (species && m_row > 0.0) {
            const auto& d = comp.descriptor();
            for (std::size_t l = 0; l < lanes; ++l) {
              const double fraction = other[k_face_base + l];
              if (!std::isfinite(fraction)) continue;
              out.species = std::max(out.species, std::abs(comp.value(
                  d.species_lane_begin + static_cast<std::uint32_t>(l), row) / m_row - fraction));
            }
          }
          for (std::size_t c = 0; c < 3U; ++c) face_velocity[axis][side][c] += other[9U + c];
          face_distance[axis][side] += 0.5 * (h[axis] + other[3U + axis]);
          ++count;
        });
        if (count > 0U) {
          for (double& value : face_velocity[axis][side]) value /= static_cast<double>(count);
          face_distance[axis][side] /= static_cast<double>(count);
        }
      }
    }
  }
  if (ind.vorticity > 0.0 && cs > 0.0) {
    // Central differences, across patch faces too; one-sided at a domain face.
    const std::array<std::span<const double>, 3> v{state.gas_cells.velocity_x_peculiar,
                                                   state.gas_cells.velocity_y_peculiar,
                                                   state.gas_cells.velocity_z_peculiar};
    std::array<std::array<double, 3>, 3> grad{};  // grad[component][axis]
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      std::array<std::array<double, 3>, 2> value{};
      double span = 0.0;
      for (std::size_t side = 0; side < 2U; ++side) {
        std::array<std::size_t, 3> at = idx;
        const bool inside = side == 0U ? idx[axis] > 0U : idx[axis] + 1U < dims[axis];
        if (inside) {
          at[axis] = side == 0U ? at[axis] - 1U : at[axis] + 1U;
          span += h[axis];
        } else if (face_distance[axis][side] > 0.0) {
          value[side] = face_velocity[axis][side];
          span += face_distance[axis][side];
          continue;
        }
        const std::uint32_t other = rows[at[0] + nx * (at[1] + ny * at[2])];
        for (std::size_t c = 0; c < 3U; ++c) value[side][c] = v[c][other];
      }
      if (!(span > 0.0)) continue;
      for (std::size_t c = 0; c < 3U; ++c) grad[c][axis] = (value[1][c] - value[0][c]) / span;
    }
    const double wx = grad[2][1] - grad[1][2];
    const double wy = grad[0][2] - grad[2][0];
    const double wz = grad[1][0] - grad[0][1];
    out.vorticity = std::sqrt(wx * wx + wy * wy + wz * wz) * width / cs;
  }
  return out;
}

[[nodiscard]] RefinementDecision patchDecision(
    const core::SimulationState& state,
    const PatchDescriptor& patch,
    const ProductionAmrRegridPolicy& policy,
    bool& forced,
    const FaceNeighbours* faces,
    bool* mandatory_refine = nullptr,
    double* optional_benefit = nullptr) {
  const std::vector<std::uint32_t> rows =
      rowsForPatchLocalCellOrder(state, patch, "production AMR regrid indicator");
  const double width = minCellWidth(patch);
  const double a = policy.scale_factor > 0.0 ? policy.scale_factor : 1.0;
  bool refine_any = false;
  bool derefine_all = true;
  forced = false;
  if (mandatory_refine != nullptr) *mandatory_refine = false;
  if (optional_benefit != nullptr) *optional_benefit = 0.0;
  if (policy.physics.cooling_length_cells > 0.0 && policy.physics.cooling_time_code.size() < state.cells.size()) {
    throw std::invalid_argument("production AMR regrid: cooling-length criterion needs one cooling time per gas row");
  }
  for (std::size_t cell = 0; cell < rows.size(); ++cell) {
    const std::uint32_t row = rows[cell];
    if (!policy.forced_refine_rows.empty() &&
        std::binary_search(policy.forced_refine_rows.begin(), policy.forced_refine_rows.end(), row)) {
      forced = true;
      if (optional_benefit != nullptr) {
        *optional_benefit = std::numeric_limits<double>::infinity();
      }
      refine_any = true;
      derefine_all = false;
      continue;
    }
    double jump = amrRegridJumpIndicator(state, patch, rows, cell);
    if (faces != nullptr && policy.criteria.use_gradient_indicator) {
      const std::array<double, 3> h = patchCellWidths(patch);
      const std::array<std::size_t, 3> dims{patch.cell_dims[0], patch.cell_dims[1], patch.cell_dims[2]};
      const std::array<std::size_t, 3> idx{
          cell % dims[0], (cell / dims[0]) % dims[1], cell / (dims[0] * dims[1])};
      std::array<double, 3> lo{};
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        lo[axis] = patch.origin_comov[axis] + static_cast<double>(idx[axis]) * h[axis];
      }
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        for (const int side : {-1, 1}) {
          if (side < 0 ? idx[axis] > 0U : idx[axis] + 1U < dims[axis]) continue;
          faces->across(lo, h, axis, side, [&](const double* other) {
            jump = std::max(jump, pairJump(state.gas_cells.density_code[row],
                                           state.gas_cells.pressure_code[row], other[6], other[7]));
          });
        }
      }
    }
    const CellMetrics metrics{
        // Comoving Jeans length c_s sqrt(pi a / (G rho_com)): feed rho_com / a.
        .density_code = state.gas_cells.density_code[row] / a,
        .pressure_code = state.gas_cells.pressure_code[row],
        .sound_speed_code = state.gas_cells.sound_speed_code[row],
        .gradient_indicator = jump,
        .particle_count = 0U};
    RefinementCriteria criteria = policy.criteria;
    criteria.use_particle_count = false;
    // MANDATORY part: Jeans (+ mass below). OPTIONAL part: jump indicator.
    RefinementCriteria mandatory_criteria = criteria;
    mandatory_criteria.use_mass_threshold = false;
    mandatory_criteria.use_gradient_indicator = false;
    RefinementDecision mandatory = mandatory_criteria.use_jeans_condition
        ? RefinementEvaluator::evaluateCell(metrics, width, mandatory_criteria)
        : RefinementDecision::kDerefine;
    // Mass criterion on the comoving cell mass rho_com dx^3 (not rho/a).
    if (criteria.use_mass_threshold) {
      const double cell_mass = state.gas_cells.density_code[row] * width * width * width;
      if (cell_mass > criteria.mass_threshold_code) {
        mandatory = RefinementDecision::kRefine;
      } else if (mandatory == RefinementDecision::kDerefine &&
                 cell_mass > criteria.mass_threshold_code * criteria.derefine_hysteresis) {
        mandatory = RefinementDecision::kKeep;
      }
    }
    const PhysicsIndicatorValues physics = physicsIndicators(state, patch, rows, cell, width, policy, faces);
    const double hysteresis = criteria.derefine_hysteresis;
    if (policy.physics.cooling_length_cells > 0.0) {
      if (physics.cooling_resolution > 1.0) {
        mandatory = RefinementDecision::kRefine;
      } else if (mandatory == RefinementDecision::kDerefine && physics.cooling_resolution > hysteresis) {
        mandatory = RefinementDecision::kKeep;
      }
    }
    RefinementDecision optional = RefinementDecision::kDerefine;
    const auto apply_optional = [&](bool enabled, double value, double threshold) {
      if (!enabled) return;
      if (optional_benefit != nullptr && threshold > 0.0) {
        *optional_benefit = std::max(*optional_benefit, value / threshold);
      }
      if (value > threshold) {
        optional = RefinementDecision::kRefine;
      } else if (optional == RefinementDecision::kDerefine && value > threshold * hysteresis) {
        optional = RefinementDecision::kKeep;
      }
    };
    apply_optional(criteria.use_gradient_indicator, metrics.gradient_indicator, criteria.gradient_threshold);
    apply_optional(policy.physics.metallicity_jump > 0.0, physics.metallicity, policy.physics.metallicity_jump);
    apply_optional(policy.physics.species_jump > 0.0, physics.species, policy.physics.species_jump);
    apply_optional(policy.physics.vorticity > 0.0, physics.vorticity, policy.physics.vorticity);
    if (mandatory == RefinementDecision::kRefine && mandatory_refine != nullptr) *mandatory_refine = true;
    const RefinementDecision decision =
        (mandatory == RefinementDecision::kRefine || optional == RefinementDecision::kRefine)
        ? RefinementDecision::kRefine
        : (mandatory == RefinementDecision::kKeep || optional == RefinementDecision::kKeep)
            ? RefinementDecision::kKeep : RefinementDecision::kDerefine;
    if (decision == RefinementDecision::kRefine) {
      refine_any = true;
      derefine_all = false;
    } else if (decision == RefinementDecision::kKeep) {
      derefine_all = false;
    }
  }
  if (refine_any) return RefinementDecision::kRefine;
  if (derefine_all) return RefinementDecision::kDerefine;
  return RefinementDecision::kKeep;
}

[[nodiscard]] std::uint64_t optionalMpiFaceCellCost(
    const PatchDescriptor& patch,
    std::span<const PatchDescriptor> remote,
    const internal::AmrPeriodicFrame& frame) {
  bool remote_interface = false;
  for (const PatchDescriptor& other : remote) {
    remote_interface = remote_interface || patchesTouch(patch, other, frame);
  }
  if (!remote_interface) return 0U;
  const std::size_t nx = patch.cell_dims[0];
  const std::size_t ny = patch.cell_dims[1];
  const std::size_t nz = patch.cell_dims[2];
  const std::size_t faces = core::checkedSizeAdd(
      core::checkedSizeAdd(
          core::checkedSizeMultiply(nx, ny, "AMR xy face cells"),
          core::checkedSizeMultiply(nx, nz, "AMR xz face cells"),
          "AMR boundary face cells"),
      core::checkedSizeMultiply(ny, nz, "AMR yz face cells"),
      "AMR boundary face cells");
  return static_cast<std::uint64_t>(
      core::checkedSizeMultiply(2U, faces, "AMR boundary face cells"));
}

}  // namespace

double amrRegridJumpIndicator(
    const core::SimulationState& state,
    const PatchDescriptor& patch,
    std::span<const std::uint32_t> patch_local_rows,
    std::size_t patch_cell) {
  const std::size_t nx = patch.cell_dims[0];
  const std::size_t ny = patch.cell_dims[1];
  const std::size_t nz = patch.cell_dims[2];
  const std::size_t i = patch_cell % nx;
  const std::size_t j = (patch_cell / nx) % ny;
  const std::size_t k = patch_cell / (nx * ny);
  const std::uint32_t row = patch_local_rows[patch_cell];
  const double rho = state.gas_cells.density_code[row];
  const double pressure = state.gas_cells.pressure_code[row];
  double indicator = 0.0;
  const auto visit = [&](std::size_t ii, std::size_t jj, std::size_t kk) {
    const std::uint32_t other = patch_local_rows[ii + nx * (jj + ny * kk)];
    const double rho_o = state.gas_cells.density_code[other];
    const double p_o = state.gas_cells.pressure_code[other];
    indicator = std::max(indicator, pairJump(rho, pressure, rho_o, p_o));
  };
  if (i > 0U) visit(i - 1U, j, k);
  if (i + 1U < nx) visit(i + 1U, j, k);
  if (j > 0U) visit(i, j - 1U, k);
  if (j + 1U < ny) visit(i, j + 1U, k);
  if (k > 0U) visit(i, j, k - 1U);
  if (k + 1U < nz) visit(i, j, k + 1U);
  return indicator;
}

// Benefit per cell-step, larger first, infinite benefit ahead of any finite one.
// Returns a negative value when lhs goes first, positive when rhs does.
[[nodiscard]] int compareOptionalValue(
    double lhs_benefit, std::uint64_t lhs_cell_steps,
    double rhs_benefit, std::uint64_t rhs_cell_steps) {
  const bool lhs_inf = !std::isfinite(lhs_benefit);
  const bool rhs_inf = !std::isfinite(rhs_benefit);
  if (lhs_inf != rhs_inf) return lhs_inf ? -1 : 1;
  const long double lhs_ratio = static_cast<long double>(lhs_benefit) /
      static_cast<long double>(std::max<std::uint64_t>(lhs_cell_steps, 1U));
  const long double rhs_ratio = static_cast<long double>(rhs_benefit) /
      static_cast<long double>(std::max<std::uint64_t>(rhs_cell_steps, 1U));
  if (lhs_ratio == rhs_ratio) return 0;
  return lhs_ratio > rhs_ratio ? -1 : 1;
}

bool productionAmrUsesFaceNeighbours(const ProductionAmrRegridPolicy& policy) {
  return policy.criteria.use_gradient_indicator || policy.physics.metallicity_jump > 0.0 ||
      policy.physics.species_jump > 0.0 || policy.physics.vorticity > 0.0;
}

std::size_t productionAmrFaceCellStride(
    const core::SimulationState& state, const ProductionAmrRegridPolicy& policy) {
  return k_face_base + speciesLanes(state, policy);
}

std::uint64_t productionAmrFaceExchangeBytes(
    std::uint64_t local_cells, std::uint64_t global_cells, std::size_t stride) {
  // During the allgather: the send copy (L), the result vector, the transport's
  // gathered bytes and its receive buffer (3 G). While planning: the send copy,
  // the result and the planner's own copy (2 L + G) and one index entry a cell.
  constexpr std::uint64_t k_index_bytes = 5U * sizeof(std::uint64_t);
  const std::uint64_t copies = core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesMultiply(global_cells, 3U, "AMR face-cell copies"),
      core::checkedMemoryBytesMultiply(local_cells, 2U, "AMR face-cell copies"),
      "AMR face-cell copies");
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesMultiply(copies, stride * sizeof(double), "AMR face-cell payload"),
      core::checkedMemoryBytesMultiply(
          core::checkedMemoryBytesAdd(local_cells, global_cells, "AMR face-cell index"),
          k_index_bytes, "AMR face-cell index"),
      "AMR face-cell exchange");
}

namespace {
template <class Fn>
void forEachFaceCell(const core::SimulationState& state, Fn&& fn) {
  if (!hasProductionAmrHydroCoverage(state)) return;
  for (const PatchDescriptor& patch : buildProductionAmrPatchDescriptors(state)) {
    const std::size_t nx = patch.cell_dims[0], ny = patch.cell_dims[1], nz = patch.cell_dims[2];
    for (std::size_t cell = 0; cell < cellCount(patch); ++cell) {
      const std::array<std::size_t, 3> idx{cell % nx, (cell / nx) % ny, cell / (nx * ny)};
      if (idx[0] == 0U || idx[0] + 1U == nx || idx[1] == 0U || idx[1] + 1U == ny ||
          idx[2] == 0U || idx[2] + 1U == nz) {
        fn(patch, cell, idx);
      }
    }
  }
}
}  // namespace

std::size_t countProductionAmrFaceCells(const core::SimulationState& state) {
  std::size_t count = 0U;
  forEachFaceCell(state, [&](const PatchDescriptor&, std::size_t, const std::array<std::size_t, 3>&) {
    ++count;
  });
  return count;
}

void appendProductionAmrFaceCells(
    const core::SimulationState& state, const ProductionAmrRegridPolicy& policy,
    std::vector<double>& out) {
  const std::size_t lanes = speciesLanes(state, policy);
  std::uint64_t patch_id = 0U;
  std::vector<std::uint32_t> rows;
  forEachFaceCell(state, [&](const PatchDescriptor& patch, std::size_t cell,
                             const std::array<std::size_t, 3>& idx) {
    if (rows.empty() || patch.patch_id != patch_id) {
      rows = rowsForPatchLocalCellOrder(state, patch, "production AMR regrid face cells");
      patch_id = patch.patch_id;
    }
    const std::uint32_t row = rows[cell];
    const std::array<double, 3> h = patchCellWidths(patch);
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      out.push_back(patch.origin_comov[axis] + static_cast<double>(idx[axis]) * h[axis]);
    }
    out.insert(out.end(), h.begin(), h.end());
    out.push_back(state.gas_cells.density_code[row]);
    out.push_back(state.gas_cells.pressure_code[row]);
    out.push_back(metallicityOf(state, row));
    out.push_back(state.gas_cells.velocity_x_peculiar[row]);
    out.push_back(state.gas_cells.velocity_y_peculiar[row]);
    out.push_back(state.gas_cells.velocity_z_peculiar[row]);
    if (lanes > 0U) {
      const auto& comp = state.gas_composition;
      const double mass = trackedGasMass(comp, row);
      const auto& d = comp.descriptor();
      for (std::size_t l = 0; l < lanes; ++l) {
        out.push_back(mass > 0.0
            ? comp.value(d.species_lane_begin + static_cast<std::uint32_t>(l), row) / mass
            : std::numeric_limits<double>::quiet_NaN());
      }
    }
  });
}

std::vector<std::uint64_t> selectProductionAmrOptionalPatchIds(
    std::vector<ProductionAmrOptionalRank> candidates, std::size_t budget,
    bool rank_by_value) {
  std::sort(candidates.begin(), candidates.end(),
            [rank_by_value](const ProductionAmrOptionalRank& lhs, const ProductionAmrOptionalRank& rhs) {
              if (rank_by_value) {
                if (lhs.forced != rhs.forced) return lhs.forced > rhs.forced;
                const int value = compareOptionalValue(
                    lhs.benefit, lhs.incremental_cell_steps, rhs.benefit, rhs.incremental_cell_steps);
                if (value != 0) return value < 0;
                if (lhs.churn_cells != rhs.churn_cells) return lhs.churn_cells < rhs.churn_cells;
              }
              return lhs.patch_id < rhs.patch_id;
            });
  std::vector<std::uint64_t> ids;
  for (std::size_t index = 0U; index < std::min(budget, candidates.size()); ++index) {
    ids.push_back(candidates[index].patch_id);
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

ProductionAmrRegridPlan planProductionAmrRegrid(
    const core::SimulationState& state,
    std::span<const PatchDescriptor> remote_neighbor_patches,
    const ProductionAmrRegridPolicy& policy) {
  ProductionAmrRegridPlan plan;
  if (!hasProductionAmrHydroCoverage(state)) {
    return plan;
  }
  if (!quiescent(state)) {
    plan.skipped_not_quiescent = true;
    return plan;
  }
  if (!std::is_sorted(policy.forced_refine_rows.begin(), policy.forced_refine_rows.end())) {
    throw std::invalid_argument("production AMR regrid forced_refine_rows must be sorted");
  }
  const internal::AmrPeriodicFrame frame =
      internal::makeAmrPeriodicFrame(policy.periodic, policy.periodic_box_extent_comoving);
  std::vector<PatchDescriptor> local = buildProductionAmrPatchDescriptors(state);
  std::sort(local.begin(), local.end(),
            [](const PatchDescriptor& l, const PatchDescriptor& r) { return l.patch_id < r.patch_id; });
  std::vector<PatchDescriptor> all = local;
  all.insert(all.end(), remote_neighbor_patches.begin(), remote_neighbor_patches.end());

  const auto neighbourLevelsAtLeast = [&](const PatchDescriptor& patch, int min_level,
                                          const std::vector<std::uint64_t>& exclude) {
    for (const PatchDescriptor& other : all) {
      if (other.patch_id == patch.patch_id ||
          std::find(exclude.begin(), exclude.end(), other.patch_id) != exclude.end()) {
        continue;
      }
      if (patchesTouch(patch, other, frame) && static_cast<int>(other.level) < min_level) {
        return false;
      }
    }
    return true;
  };
  const auto neighbourLevelsAtMost = [&](const PatchDescriptor& patch, int max_level,
                                         const std::vector<std::uint64_t>& exclude) {
    for (const PatchDescriptor& other : all) {
      if (other.patch_id == patch.patch_id ||
          std::find(exclude.begin(), exclude.end(), other.patch_id) != exclude.end()) {
        continue;
      }
      if (patchesTouch(patch, other, frame) && static_cast<int>(other.level) > max_level) {
        return false;
      }
    }
    return true;
  };

  const auto inBalanceSet = [&](std::uint64_t id) {
    return std::binary_search(
        policy.balance_refine_patch_ids.begin(), policy.balance_refine_patch_ids.end(), id);
  };

  const auto admittedAcrossRanks = [&](std::uint64_t id) {
    return !policy.restrict_optional_patch_ids ||
        std::binary_search(policy.admitted_optional_patch_ids.begin(),
                           policy.admitted_optional_patch_ids.end(), id);
  };

  std::vector<double> own_face_cells;
  std::optional<FaceNeighbours> face_neighbours;
  if (productionAmrUsesFaceNeighbours(policy)) {
    own_face_cells.reserve(
        countProductionAmrFaceCells(state) * productionAmrFaceCellStride(state, policy));
    appendProductionAmrFaceCells(state, policy, own_face_cells);
    face_neighbours.emplace(own_face_cells, policy.remote_face_cells,
                            productionAmrFaceCellStride(state, policy), policy);
  }
  const FaceNeighbours* faces = face_neighbours ? &*face_neighbours : nullptr;

  // One operation per target patch: the planner below visits each local leaf
  // exactly once, so a duplicated descriptor would duplicate an operation and
  // its ID reservation. Fail closed on corrupt patch metadata instead.
  for (std::size_t index = 1U; index < local.size(); ++index) {
    if (local[index].patch_id == local[index - 1U].patch_id) {
      throw std::logic_error(
          "production AMR regrid found duplicate local patch id " +
          std::to_string(local[index].patch_id));
    }
  }

  if (policy.pass == AmrRegridPassKind::kRefineOnly) {
    // R1/V02: single deterministic candidate planner. Every local leaf is
    // classified once; mandatory (resolution) requests are ranked first by
    // patch id and bypass every optional ceiling (max_operations and the V02
    // cell-step/MPI-face/churn/memory budgets); optional requests are ranked
    // by V02 benefit/cost when enabled (else by patch id) and consume only
    // the remaining optional budget. Memory pressure for mandatory work is
    // handled by the admitted transactional applier, never by silently
    // violating a hard scientific resolution criterion.
    struct Candidate {
      bool mandatory = false;
      bool forced = false;
      const PatchDescriptor* patch = nullptr;
      double benefit = 0.0;
      std::uint64_t incremental_cell_steps = 0U;
      std::uint64_t mpi_face_cells = 0U;
      std::uint64_t churn_cells = 0U;
      std::uint64_t memory_bytes = 0U;
    };
    const auto multiply_u64 = [](std::uint64_t a, std::uint64_t b, const char* label) {
      if (a != 0U && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error(std::string(label) + " overflow");
      }
      return a * b;
    };
    std::vector<Candidate> candidates;
    for (const PatchDescriptor& patch : local) {
      bool forced = false;
      bool mandatory = false;
      double benefit = 0.0;
      const bool wanted = patchDecision(state, patch, policy, forced, faces, &mandatory, &benefit) ==
          RefinementDecision::kRefine;
      const bool for_balance = inBalanceSet(patch.patch_id);
      if (!wanted && !for_balance) continue;
      mandatory = mandatory || for_balance;
      const std::uint64_t parent_cells = cellCount(patch);
      const std::uint64_t incremental = multiply_u64(parent_cells, 7U, "AMR incremental cell-step cost");
      const std::uint64_t churn = multiply_u64(parent_cells, 9U, "AMR churn cost");
      candidates.push_back(Candidate{
          .mandatory = mandatory,
          .forced = forced,
          .patch = &patch,
          .benefit = benefit,
          .incremental_cell_steps = incremental,
          .mpi_face_cells = mandatory
              ? 0U
              : optionalMpiFaceCellCost(
                    patch, remote_neighbor_patches, frame),
          .churn_cells = churn,
          .memory_bytes = multiply_u64(
              incremental,
              policy.optional_control.estimated_bytes_per_cell,
              "AMR incremental memory cost")});
      if (mandatory) ++plan.mandatory_refine_requests; else ++plan.optional_refine_requests;
    }
    const bool rank_by_optional_value = policy.optional_control.enabled;
    std::stable_sort(candidates.begin(), candidates.end(), [rank_by_optional_value](
                         const Candidate& lhs, const Candidate& rhs) {
      if (lhs.mandatory != rhs.mandatory) return lhs.mandatory;
      if (lhs.mandatory) return lhs.patch->patch_id < rhs.patch->patch_id;
      if (!rank_by_optional_value) {
        return lhs.patch->patch_id < rhs.patch->patch_id;
      }
      if (lhs.forced != rhs.forced) return lhs.forced;
      const int value = compareOptionalValue(
          lhs.benefit, lhs.incremental_cell_steps, rhs.benefit, rhs.incremental_cell_steps);
      if (value != 0) return value < 0;
      if (lhs.mpi_face_cells != rhs.mpi_face_cells) return lhs.mpi_face_cells < rhs.mpi_face_cells;
      if (lhs.churn_cells != rhs.churn_cells) return lhs.churn_cells < rhs.churn_cells;
      return lhs.patch->patch_id < rhs.patch->patch_id;
    });
    std::size_t admitted_optional_operations = 0U;
    std::uint64_t admitted_mandatory_memory_bytes = 0U;
    const auto exceeds = [](std::uint64_t used, std::uint64_t cost, std::uint64_t limit) {
      return used > limit || cost > limit - used;
    };
    const auto add_cost = [](std::uint64_t& total, std::uint64_t cost, const char* label) {
      if (cost > std::numeric_limits<std::uint64_t>::max() - total) {
        throw std::overflow_error(std::string(label) + " overflow");
      }
      total += cost;
    };
    for (const Candidate& candidate : candidates) {
      const bool mandatory = candidate.mandatory;
      const PatchDescriptor& patch = *candidate.patch;
      ++plan.refine_requests;
      // A mandatory request that cannot be emitted is COUNTED, never
      // dropped silently: the runtime reduces these counters across ranks and
      // fails collectively (hydro_amr_runtime.cpp, runAutomaticAmrRegrid), so
      // no rank throws alone while its peers enter the regrid collectives.
      if (patch.level >= policy.max_level) {
        ++plan.blocked_by_max_level;
        if (mandatory) ++plan.mandatory_blocked_by_max_level;
        continue;
      }
      bool balanced = true;
      for (const PatchDescriptor& other : all) {
        if (other.patch_id == patch.patch_id || other.level >= patch.level ||
            !patchesTouch(patch, other, frame) || inBalanceSet(other.patch_id)) {
          continue;
        }
        balanced = false;
        if (mandatory) plan.balance_blockers.push_back(other.patch_id);
      }
      if (!balanced) {
        ++plan.blocked_by_balance;
        if (mandatory) ++plan.mandatory_blocked_by_balance;
        continue;
      }
      const bool below_force_resolution = policy.gravity_softening_code > 0.0 &&
          0.5 * minCellWidth(patch) < policy.gravity_softening_code;
      if (below_force_resolution &&
          policy.force_resolution_action ==
              AmrForceResolutionAction::kLimitOptionalRejectMandatory) {
        if (mandatory) {
          throw std::runtime_error(
              "mandatory AMR refinement of patch " + std::to_string(patch.patch_id) +
              " would make gas resolution finer than configured gravitational softening");
        }
        ++plan.optional_blocked_by_force_resolution;
        continue;
      }
      const std::uint64_t admitted_memory_bytes =
          admitted_mandatory_memory_bytes >
                  std::numeric_limits<std::uint64_t>::max() -
                      plan.optional_admitted_memory_bytes
          ? std::numeric_limits<std::uint64_t>::max()
          : admitted_mandatory_memory_bytes +
                plan.optional_admitted_memory_bytes;
      const bool resource_truncated = !mandatory && policy.optional_control.enabled &&
          ((std::isfinite(candidate.benefit) &&
            candidate.benefit < policy.optional_control.benefit_floor) ||
           exceeds(plan.optional_admitted_cell_steps, candidate.incremental_cell_steps,
                   policy.optional_control.cell_step_budget) ||
           exceeds(plan.optional_admitted_mpi_face_cells, candidate.mpi_face_cells,
                   policy.optional_control.mpi_face_cell_budget) ||
           exceeds(plan.optional_admitted_churn_cells, candidate.churn_cells,
                   policy.optional_control.churn_cell_budget) ||
           exceeds(admitted_memory_bytes, candidate.memory_bytes,
                   policy.optional_control.memory_budget_bytes));
      const bool below_floor = policy.optional_control.enabled &&
          std::isfinite(candidate.benefit) &&
          candidate.benefit < policy.optional_control.benefit_floor;
      if (!mandatory && !below_floor) {
        plan.optional_candidates.push_back(ProductionAmrOptionalRank{
            .patch_id = patch.patch_id,
            .benefit = candidate.benefit,
            .incremental_cell_steps = candidate.incremental_cell_steps,
            .churn_cells = candidate.churn_cells,
            .forced = candidate.forced ? 1U : 0U});
      }
      if (!mandatory &&
          (admitted_optional_operations >= policy.max_operations || resource_truncated ||
           !admittedAcrossRanks(patch.patch_id))) {
        ++plan.truncated_by_budget;
        ++plan.optional_truncated_by_budget;
        continue;
      }
      if (below_force_resolution) {
        ++plan.refined_below_gravity_softening;
      }
      const std::size_t cells = core::checkedSizeMultiply(cellCount(patch), 8U, "regrid refine cells");
      plan.operations.push_back(ProductionAmrRegridOperation{
          .kind = AmrRegridOperationKind::kRefine, .patch = patch,
          .new_patch_ids = 8U, .new_gas_cell_ids = cells,
          .optional_benefit = mandatory ? 0.0 : candidate.benefit,
          .incremental_cell_steps = candidate.incremental_cell_steps,
          .mpi_face_cells = candidate.mpi_face_cells,
          .churn_cells = candidate.churn_cells,
          .estimated_memory_bytes = candidate.memory_bytes});
      if (mandatory) {
        add_cost(admitted_mandatory_memory_bytes, candidate.memory_bytes,
                 "AMR mandatory memory cost");
      } else {
        ++admitted_optional_operations;
        ++plan.optional_admitted_operations;
        add_cost(plan.optional_admitted_cell_steps, candidate.incremental_cell_steps,
                 "AMR admitted cell-step cost");
        add_cost(plan.optional_admitted_mpi_face_cells, candidate.mpi_face_cells,
                 "AMR admitted MPI-face cost");
        add_cost(plan.optional_admitted_churn_cells, candidate.churn_cells,
                 "AMR admitted churn cost");
        add_cost(plan.optional_admitted_memory_bytes, candidate.memory_bytes,
                 "AMR admitted memory cost");
        if (plan.optional_min_admitted_benefit == 0.0 ||
            candidate.benefit < plan.optional_min_admitted_benefit) {
          plan.optional_min_admitted_benefit = candidate.benefit;
        }
      }
    }
  } else {
    // Group local leaves by parent id (deterministic: std::map ordered by id).
    std::map<std::uint64_t, std::vector<PatchDescriptor>> octets;
    for (const PatchDescriptor& patch : local) {
      if (patch.parent_patch_id != 0U && patch.level > 0U) {
        octets[patch.parent_patch_id].push_back(patch);
      }
    }
    std::map<std::uint64_t, std::size_t> remote_children;
    for (const PatchDescriptor& remote : remote_neighbor_patches) {
      if (remote.parent_patch_id != 0U) ++remote_children[remote.parent_patch_id];
    }
    for (const auto& [parent_id, children] : octets) {
      bool all_derefine = true;
      for (const PatchDescriptor& child : children) {
        bool forced = false;
        if (patchDecision(state, child, policy, forced, faces) != RefinementDecision::kDerefine) {
          all_derefine = false;
          break;
        }
      }
      if (!all_derefine) {
        continue;
      }
      ++plan.derefine_requests;
      // G2.2: runtime migration co-locates octet families (enforceAmrFamilyColocation),
      // so a split family is transient and is retried after the next migration
      // boundary rather than being a permanent derefinement barrier.
      if (children.size() != 8U || remote_children.contains(parent_id)) {
        ++plan.skipped_remote_sibling;
        continue;
      }
      const std::uint8_t child_level = children.front().level;
      bool consistent = true;
      std::array<double, 3> origin{std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity()};
      for (const PatchDescriptor& child : children) {
        consistent = consistent && child.level == child_level &&
            child.cell_dims == children.front().cell_dims;
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          consistent = consistent && std::abs(child.extent_comov[axis] - children.front().extent_comov[axis]) <=
              k_tol * std::max(1.0, children.front().extent_comov[axis]);
          origin[axis] = std::min(origin[axis], child.origin_comov[axis]);
        }
      }
      if (!consistent) {
        ++plan.skipped_remote_sibling;
        continue;
      }
      PatchDescriptor parent = children.front();
      parent.patch_id = parent_id;
      parent.level = static_cast<std::uint8_t>(child_level - 1U);
      parent.origin_comov = origin;
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        parent.extent_comov[axis] = 2.0 * children.front().extent_comov[axis];
      }
      // Inverse of the refine morton rule child = parent * 8 + octant + 1.
      const auto lowest = std::min_element(children.begin(), children.end(),
          [](const PatchDescriptor& l, const PatchDescriptor& r) { return l.morton_key < r.morton_key; });
      parent.morton_key = lowest->morton_key == 0U ? 0U : (lowest->morton_key - 1U) / 8U;
      // Leaves store only their immediate parent. The grandparent link of the
      // reconstructed parent is recovered from a same-level sibling of the
      // parent (same morton group, local or remote) that is still a leaf. If
      // no such sibling exists (all siblings refined) the link is unknown and
      // stays 0: this parent can then not be derefined further until the
      // link becomes recoverable (documented limitation; never a wrong id).
      parent.parent_patch_id = 0U;
      if (parent.level > 0U && parent.morton_key != 0U) {
        const std::uint64_t group = (parent.morton_key - 1U) / 8U;
        for (const PatchDescriptor& other : all) {
          if (other.level == parent.level && other.morton_key != 0U &&
              (other.morton_key - 1U) / 8U == group && other.parent_patch_id != 0U) {
            parent.parent_patch_id = other.parent_patch_id;
            break;
          }
        }
      }
      std::vector<std::uint64_t> exclude;
      for (const PatchDescriptor& child : children) exclude.push_back(child.patch_id);
      if (!neighbourLevelsAtMost(parent, static_cast<int>(child_level), exclude)) {
        ++plan.blocked_by_balance;
        continue;
      }
      plan.optional_candidates.push_back(ProductionAmrOptionalRank{.patch_id = parent_id});
      if (plan.operations.size() >= policy.max_operations || !admittedAcrossRanks(parent_id)) {
        ++plan.truncated_by_budget;
        continue;
      }
      plan.operations.push_back(ProductionAmrRegridOperation{
          .kind = AmrRegridOperationKind::kDerefine, .patch = parent,
          .new_patch_ids = 0U, .new_gas_cell_ids = cellCount(parent)});
    }
  }
  // Coarser patches are refined first, before the finer neighbours that need them.
  if (!policy.balance_refine_patch_ids.empty()) {
    std::stable_sort(plan.operations.begin(), plan.operations.end(),
                     [](const ProductionAmrRegridOperation& a, const ProductionAmrRegridOperation& b) {
                       return a.patch.level < b.patch.level;
                     });
  }
  for (const ProductionAmrRegridOperation& operation : plan.operations) {
    plan.required_patch_ids = core::checkedSizeAdd(plan.required_patch_ids, operation.new_patch_ids,
                                                   "regrid patch ids");
    plan.required_gas_cell_ids = core::checkedSizeAdd(plan.required_gas_cell_ids, operation.new_gas_cell_ids,
                                                      "regrid gas ids");
  }
  return plan;
}

ProductionAmrRegridIdWindow rankStripedAmrRegridIdWindow(
    std::uint64_t global_max_patch_id,
    std::uint64_t global_max_gas_cell_id,
    int rank,
    int world_size,
    std::uint64_t patch_ids_per_rank,
    std::uint64_t gas_cell_ids_per_rank) {
  if (rank < 0 || world_size <= 0 || rank >= world_size) {
    throw std::invalid_argument("rankStripedAmrRegridIdWindow: invalid rank");
  }
  const auto stripe = [&](std::uint64_t global_max, std::uint64_t per_rank) {
    const std::uint64_t r = static_cast<std::uint64_t>(rank);
    const std::uint64_t ranks = static_cast<std::uint64_t>(world_size);
    if (per_rank == 0U) {
      return global_max + 1U;
    }
    if (per_rank > (std::numeric_limits<std::uint64_t>::max() - global_max - 1U) / ranks) {
      throw std::overflow_error("rankStripedAmrRegridIdWindow: id space exhausted");
    }
    return global_max + 1U + r * per_rank;
  };
  // The upper half of the gas-cell range belongs to particles born during a run
  // (stars, black holes). The whole window of every rank must stay below it, so
  // every rank refuses the same plan.
  constexpr std::uint64_t k_generated_id_tag = std::uint64_t{1} << 63U;
  if (gas_cell_ids_per_rank != 0U && global_max_gas_cell_id < k_generated_id_tag &&
      gas_cell_ids_per_rank >
          (k_generated_id_tag - global_max_gas_cell_id - 1U) / static_cast<std::uint64_t>(world_size)) {
    throw std::overflow_error(
        "rankStripedAmrRegridIdWindow: new gas cell IDs would enter the upper half reserved for particles "
        "born during a run");
  }
  return ProductionAmrRegridIdWindow{
      .first_patch_id = stripe(global_max_patch_id, patch_ids_per_rank),
      .patch_id_count = patch_ids_per_rank,
      .first_gas_cell_id = stripe(global_max_gas_cell_id, gas_cell_ids_per_rank),
      .gas_cell_id_count = gas_cell_ids_per_rank};
}

ProductionAmrRegridIdWindow rankIndependentAmrRegridIdWindow(
    std::uint64_t global_max_patch_id,
    std::uint64_t global_max_gas_cell_id,
    const ProductionAmrRegridPlan& plan,
    std::span<ProductionAmrRegridIdRequest> all_requests) {
  std::sort(all_requests.begin(), all_requests.end(),
            [](const ProductionAmrRegridIdRequest& a, const ProductionAmrRegridIdRequest& b) {
              return a.parent_patch_id < b.parent_patch_id;
            });
  constexpr std::uint64_t k_generated_id_tag = std::uint64_t{1} << 63U;
  ProductionAmrRegridIdWindow window;
  window.patch_id_count = plan.required_patch_ids;
  window.gas_cell_id_count = plan.required_gas_cell_ids;
  window.operation_ids.resize(plan.operations.size());
  std::uint64_t next_patch = global_max_patch_id + 1U;
  std::uint64_t next_cell = global_max_gas_cell_id + 1U;
  std::size_t found = 0U;
  for (std::size_t i = 0; i < all_requests.size(); ++i) {
    const ProductionAmrRegridIdRequest& request = all_requests[i];
    if (i > 0U && all_requests[i - 1U].parent_patch_id == request.parent_patch_id) {
      throw std::runtime_error("rankIndependentAmrRegridIdWindow: two operations name one parent patch");
    }
    for (std::size_t op = 0; op < plan.operations.size(); ++op) {
      if (plan.operations[op].patch.patch_id == request.parent_patch_id) {
        window.operation_ids[op] = {next_patch, next_cell};
        ++found;
        break;
      }
    }
    if (request.patch_ids > std::numeric_limits<std::uint64_t>::max() - next_patch) {
      throw std::overflow_error("rankIndependentAmrRegridIdWindow: id space exhausted");
    }
    next_patch += request.patch_ids;
    // The upper half of the gas-cell range belongs to particles born during a run.
    if (global_max_gas_cell_id < k_generated_id_tag && request.gas_cell_ids > k_generated_id_tag - next_cell) {
      throw std::overflow_error(
          "rankIndependentAmrRegridIdWindow: new gas cell IDs would enter the upper half reserved for particles "
          "born during a run");
    }
    next_cell += request.gas_cell_ids;
  }
  if (found != plan.operations.size()) {
    throw std::runtime_error("rankIndependentAmrRegridIdWindow: a local operation has no request");
  }
  if (!window.operation_ids.empty()) {
    window.first_patch_id = window.operation_ids.front().first_patch_id;
    window.first_gas_cell_id = window.operation_ids.front().first_gas_cell_id;
  }
  return window;
}

ProductionAmrRegridSummary applyProductionAmrRegridPlan(
    core::SimulationState& state,
    const ProductionAmrRegridPlan& plan,
    const ProductionAmrRegridIdWindow& window,
    const ProductionAmrHydroOptions& options) {
  ProductionAmrRegridSummary summary;
  if (plan.operations.empty()) {
    return summary;
  }
  if (plan.required_patch_ids > window.patch_id_count ||
      plan.required_gas_cell_ids > window.gas_cell_id_count) {
    throw std::runtime_error("production AMR regrid plan exceeds its identity window (fail closed)");
  }
  std::uint64_t next_patch_id = window.first_patch_id;
  std::uint64_t next_gas_cell_id = window.first_gas_cell_id;
  const auto accumulate = [&summary](const ProductionAmrRegridDiagnostics& d) {
    summary.created_gas_cells += d.created_gas_cell_count;
    summary.retired_gas_cells += d.retired_gas_cell_count;
    summary.mass_change_code += d.conserved_mass_after - d.conserved_mass_before;
    summary.momentum_x_change_code += d.conserved_momentum_x_after - d.conserved_momentum_x_before;
    summary.momentum_y_change_code += d.conserved_momentum_y_after - d.conserved_momentum_y_before;
    summary.momentum_z_change_code += d.conserved_momentum_z_after - d.conserved_momentum_z_before;
    summary.total_energy_change_code += d.conserved_total_energy_after - d.conserved_total_energy_before;
  };
  if (!window.operation_ids.empty() && window.operation_ids.size() != plan.operations.size()) {
    throw std::runtime_error("production AMR regrid identity window does not match the plan");
  }
  for (std::size_t index = 0; index < plan.operations.size(); ++index) {
    const ProductionAmrRegridOperation& operation = plan.operations[index];
    if (!window.operation_ids.empty()) {
      next_patch_id = window.operation_ids[index].first_patch_id;
      next_gas_cell_id = window.operation_ids[index].first_gas_cell_id;
    }
    if (operation.kind == AmrRegridOperationKind::kRefine) {
      const auto diagnostics = refineProductionPatchInSimulationState(
          state, operation.patch, next_patch_id, next_gas_cell_id, options);
      next_patch_id += operation.new_patch_ids;
      next_gas_cell_id += operation.new_gas_cell_ids;
      ++summary.applied_refinements;
      accumulate(diagnostics);
    } else {
      const auto diagnostics = derefineProductionPatchInSimulationState(
          state, operation.patch, next_gas_cell_id, options);
      next_gas_cell_id += operation.new_gas_cell_ids;
      ++summary.applied_derefinements;
      accumulate(diagnostics);
    }
  }
  return summary;
}

}  // namespace cosmosim::amr
