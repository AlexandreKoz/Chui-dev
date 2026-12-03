#include "cosmosim/physics/agn/agn_refinement_queue.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::physics {

static_assert(std::is_trivially_copyable_v<AgnRefinementQueueRecord>,
              "AgnRefinementQueueRecord bytes are the persistent chui_agn_refinement_queue_v1 schema");

core::ModuleSidecarBlock buildAgnRefinementQueueBlock(std::span<const AgnRefinementRequest> requests) {
  core::ModuleSidecarBlock block;
  block.module_name = k_agn_refinement_queue_module;
  block.schema_version = k_agn_refinement_queue_schema;
  block.particle_indexed = false;
  block.payload.resize(requests.size() * sizeof(AgnRefinementQueueRecord));
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const AgnRefinementRequest& r = requests[i];
    AgnRefinementQueueRecord rec;
    rec.bh_id = r.bh_id;
    rec.interval_index = r.interval_index;
    rec.position_stored = r.position_stored;
    rec.support_radius_stored = r.support_radius_stored;
    rec.required_cell_width_stored = r.required_cell_width_stored;
    rec.coarsest_cell_width_stored = r.coarsest_cell_width_stored;
    rec.required_cell_width_proper = r.required_cell_width_proper;
    rec.coarsest_cell_width_proper = r.current_cell_width_proper;
    rec.unresolved_mass_fraction = r.unresolved_mass_fraction;
    std::memcpy(block.payload.data() + i * sizeof(rec), &rec, sizeof(rec));
  }
  return block;
}

std::vector<AgnRefinementRequest> loadAgnRefinementQueue(const core::SimulationState& state) {
  std::vector<AgnRefinementRequest> out;
  const core::ModuleSidecarBlock* block = state.sidecars.find(k_agn_refinement_queue_module);
  if (block == nullptr) return out;
  if (block->particle_indexed || block->schema_version != k_agn_refinement_queue_schema ||
      block->payload.size() % sizeof(AgnRefinementQueueRecord) != 0U) {
    throw std::runtime_error("chui_agn_refinement_queue_v1 has an incompatible schema/size (never reinterpreted)");
  }
  const std::size_t n = block->payload.size() / sizeof(AgnRefinementQueueRecord);
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    AgnRefinementQueueRecord rec;
    std::memcpy(&rec, block->payload.data() + i * sizeof(rec), sizeof(rec));
    AgnRefinementRequest r;
    r.bh_id = rec.bh_id;
    r.interval_index = rec.interval_index;
    r.position_stored = rec.position_stored;
    r.support_radius_stored = rec.support_radius_stored;
    r.required_cell_width_stored = rec.required_cell_width_stored;
    r.coarsest_cell_width_stored = rec.coarsest_cell_width_stored;
    r.required_cell_width_proper = rec.required_cell_width_proper;
    r.current_cell_width_proper = rec.coarsest_cell_width_proper;
    r.unresolved_mass_fraction = rec.unresolved_mass_fraction;
    out.push_back(r);
  }
  return out;
}

AgnRefinementLattice agnRefinementLatticeCover(const AgnRefinementRequest& r, std::size_t max_points) {
  const double radius = r.support_radius_stored;
  const double req = r.required_cell_width_stored;
  const double coarse = r.coarsest_cell_width_stored;
  if (!(radius > 0.0) || !(req > 0.0) || !(coarse > 0.0) || !std::isfinite(radius) || !std::isfinite(req) ||
      !std::isfinite(coarse) || max_points == 0U) {
    throw std::invalid_argument("agnRefinementLatticeCover: invalid request geometry");
  }
  AgnRefinementLattice out;
  const double reach = radius + 0.5 * std::sqrt(3.0) * coarse;
  double s = std::max(req, 0.5 * coarse);
  const double s_budget = std::cbrt(8.0 * reach * reach * reach / static_cast<double>(max_points));
  if (s_budget > s) {
    s = s_budget;
    out.budget_limited = s > 0.5 * coarse;
  }
  const auto n = static_cast<long long>(std::ceil(reach / s));
  out.points_stored.reserve(std::min<std::size_t>(max_points, static_cast<std::size_t>((2 * n + 1) * (2 * n + 1) * (2 * n + 1))));
  const double reach2 = reach * reach;
  for (long long i = -n; i <= n; ++i) {
    for (long long j = -n; j <= n; ++j) {
      for (long long k = -n; k <= n; ++k) {
        const double dx = static_cast<double>(i) * s;
        const double dy = static_cast<double>(j) * s;
        const double dz = static_cast<double>(k) * s;
        if (dx * dx + dy * dy + dz * dz > reach2) continue;
        if (out.points_stored.size() >= max_points) {
          out.budget_limited = true;
          return out;
        }
        out.points_stored.push_back({r.position_stored[0] + dx, r.position_stored[1] + dy, r.position_stored[2] + dz});
      }
    }
  }
  return out;
}

}  // namespace cosmosim::physics
