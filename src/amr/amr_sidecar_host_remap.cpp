#include "cosmosim/amr/amr_sidecar_host_remap.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace cosmosim::amr {
namespace {

using Point = std::array<double, 3>;

// Pulls the lookup point off the old cell's faces, so that rounding in the
// replacement patch bounds cannot move it into a neighbour of the old cell.
constexpr double k_face_margin = 1.0e-6;

Point patchOrigin(const core::SimulationState& s, std::size_t p) {
  return {s.patches.origin_x_comoving[p], s.patches.origin_y_comoving[p], s.patches.origin_z_comoving[p]};
}
Point patchExtent(const core::SimulationState& s, std::size_t p) {
  return {s.patches.extent_x_comoving[p], s.patches.extent_y_comoving[p], s.patches.extent_z_comoving[p]};
}
std::array<std::uint32_t, 3> patchDims(const core::SimulationState& s, std::size_t p) {
  return {s.patches.cell_dim_x[p], s.patches.cell_dim_y[p], s.patches.cell_dim_z[p]};
}
Point cellCentre(const core::SimulationState& s, std::uint32_t row) {
  return {s.cells.center_x_comoving[row], s.cells.center_y_comoving[row], s.cells.center_z_comoving[row]};
}

// The finest cell containing the point. Only reached for cells the regrid has
// just written, whose rows are x-fastest; kept patches resolve by gas cell ID.
std::optional<std::uint32_t> cellContaining(const core::SimulationState& s, const Point& point) {
  std::optional<std::uint32_t> found;
  std::uint8_t found_level = 0U;
  for (std::size_t p = 0U; p < s.patches.size(); ++p) {
    if (found.has_value() && s.patches.level[p] <= found_level) continue;
    const Point origin = patchOrigin(s, p);
    const Point extent = patchExtent(s, p);
    const auto dims = patchDims(s, p);
    std::array<std::size_t, 3> ijk{};
    bool inside = true;
    for (std::size_t axis = 0U; axis < 3U && inside; ++axis) {
      inside = dims[axis] != 0U && point[axis] >= origin[axis] && point[axis] < origin[axis] + extent[axis];
      if (inside) {
        ijk[axis] = std::min<std::size_t>(dims[axis] - 1U,
            static_cast<std::size_t>((point[axis] - origin[axis]) / (extent[axis] / dims[axis])));
      }
    }
    if (!inside) continue;
    const std::size_t local = ijk[0] + dims[0] * (ijk[1] + dims[1] * ijk[2]);
    if (local >= s.patches.cell_count[p]) continue;
    found = static_cast<std::uint32_t>(s.patches.first_cell[p] + local);
    found_level = s.patches.level[p];
  }
  return found;
}

std::uint32_t replacementRow(const core::SimulationState& before, const core::SimulationState& after,
                             std::uint32_t old_row, std::uint32_t particle_index) {
  if (old_row >= before.cells.size() || particle_index >= before.particles.size() ||
      before.cells.patch_index[old_row] >= before.patches.size()) {
    throw std::runtime_error("regrid sidecar host remap: sidecar row does not name a local particle and patch cell");
  }
  const std::uint64_t gas_cell_id = before.gas_cells.gas_cell_id[old_row];
  const Point centre = cellCentre(before, old_row);
  if (const auto row = after.rowForGasCellId(gas_cell_id);
      row.has_value() && *row < after.cells.size() && cellCentre(after, *row) == centre) {
    return *row;
  }
  const std::size_t patch = before.cells.patch_index[old_row];
  const Point extent = patchExtent(before, patch);
  const auto dims = patchDims(before, patch);
  const Point position{before.particles.position_x_comoving[particle_index],
                       before.particles.position_y_comoving[particle_index],
                       before.particles.position_z_comoving[particle_index]};
  Point point{};
  for (std::size_t axis = 0U; axis < 3U; ++axis) {
    if (dims[axis] == 0U) throw std::runtime_error("regrid sidecar host remap: host patch has no cell dimensions");
    const double half = 0.5 * (1.0 - k_face_margin) * extent[axis] / dims[axis];
    point[axis] = std::clamp(position[axis], centre[axis] - half, centre[axis] + half);
  }
  const auto row = cellContaining(after, point);
  if (!row.has_value()) {
    throw std::runtime_error("regrid sidecar host remap: no replacement cell covers host gas cell " +
                             std::to_string(gas_cell_id));
  }
  return *row;
}

template <typename Sidecar>
std::vector<std::uint32_t> remapHosts(const core::SimulationState& before, const core::SimulationState& after,
                                      const Sidecar& sidecar) {
  std::vector<std::uint32_t> hosts(sidecar.host_cell_index.begin(), sidecar.host_cell_index.end());
  for (std::size_t i = 0U; i < hosts.size(); ++i) {
    if (hosts[i] == core::kInvalidGasCellRow) continue;
    hosts[i] = replacementRow(before, after, hosts[i], sidecar.particle_index[i]);
  }
  return hosts;
}

}  // namespace

std::uint64_t sidecarHostRemapScratchBytes(const core::SimulationState& before) {
  return (static_cast<std::uint64_t>(before.black_holes.size()) + before.tracers.size()) * sizeof(std::uint32_t);
}

SidecarHostRemap planSidecarHostRemap(const core::SimulationState& before, const core::SimulationState& after) {
  return {.black_hole_hosts = remapHosts(before, after, before.black_holes),
          .tracer_hosts = remapHosts(before, after, before.tracers)};
}

void publishSidecarHostRemap(core::SimulationState& state, const SidecarHostRemap& remap) noexcept {
  std::copy(remap.black_hole_hosts.begin(), remap.black_hole_hosts.end(), state.black_holes.host_cell_index.begin());
  std::copy(remap.tracer_hosts.begin(), remap.tracer_hosts.end(), state.tracers.host_cell_index.begin());
}

}  // namespace cosmosim::amr
