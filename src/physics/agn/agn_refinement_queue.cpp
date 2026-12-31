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

std::span<const std::byte> agnRefinementQueuePayload(const core::SimulationState& state) {
  const core::ModuleSidecarBlock* block = state.sidecars.find(k_agn_refinement_queue_module);
  if (block == nullptr) return {};
  if (block->particle_indexed || block->schema_version != k_agn_refinement_queue_schema ||
      block->payload.size() % sizeof(AgnRefinementQueueRecord) != 0U) {
    throw std::runtime_error("chui_agn_refinement_queue_v1 has an incompatible schema/size (never reinterpreted)");
  }
  return block->payload;
}

std::vector<AgnRefinementRequest> loadAgnRefinementQueue(const core::SimulationState& state) {
  const std::span<const std::byte> payload = agnRefinementQueuePayload(state);
  return decodeAgnRefinementQueue(payload);
}

std::vector<AgnRefinementRequest> decodeAgnRefinementQueue(std::span<const std::byte> payload) {
  if (payload.size() % sizeof(AgnRefinementQueueRecord) != 0U) {
    throw std::runtime_error("chui_agn_refinement_queue_v1 payload holds a partial record");
  }
  const std::size_t n = payload.size() / sizeof(AgnRefinementQueueRecord);
  std::vector<AgnRefinementRequest> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    AgnRefinementQueueRecord rec;
    std::memcpy(&rec, payload.data() + i * sizeof(rec), sizeof(rec));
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

namespace {

constexpr double k_contact_tolerance = 1.0e-10;

double minimumImage(double delta, double period) {
  return period > 0.0 ? delta - period * std::round(delta / period) : delta;
}

// Closed sphere against closed box.
bool intersectsSupport(const AgnRefinementPatch& patch, const AgnRefinementRequest& r,
                       const std::array<double, 3>& period) {
  double distance2 = 0.0;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const double half = 0.5 * patch.extent_stored[axis];
    const double delta = minimumImage(patch.origin_stored[axis] + half - r.position_stored[axis], period[axis]);
    const double gap = std::max(0.0, std::abs(delta) - half);
    distance2 += gap * gap;
  }
  return distance2 <= r.support_radius_stored * r.support_radius_stored;
}

// Face contact, the relation the production planner balances over.
bool sharesFace(const AgnRefinementPatch& a, const AgnRefinementPatch& b, const std::array<double, 3>& period) {
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const double a_lo = a.origin_stored[axis];
    const double a_hi = a_lo + a.extent_stored[axis];
    const double b_lo = b.origin_stored[axis];
    const double b_hi = b_lo + b.extent_stored[axis];
    const double tolerance = k_contact_tolerance * std::max({1.0, std::abs(a_hi), std::abs(b_hi)});
    if (std::abs(minimumImage(a_lo - b_hi, period[axis])) > tolerance &&
        std::abs(minimumImage(a_hi - b_lo, period[axis])) > tolerance) {
      continue;
    }
    bool overlap = true;
    for (std::size_t other = 0; other < 3U && overlap; ++other) {
      if (other == axis) continue;
      const double lo = std::max(a.origin_stored[other], b.origin_stored[other]);
      const double hi = std::min(a.origin_stored[other] + a.extent_stored[other],
                                 b.origin_stored[other] + b.extent_stored[other]);
      overlap = hi - lo > k_contact_tolerance * std::max(1.0, std::abs(hi));
    }
    if (overlap) return true;
  }
  return false;
}

}  // namespace

std::vector<std::uint64_t> selectAgnRefinementPatches(std::span<const AgnRefinementRequest> requests,
                                                      std::span<const AgnRefinementPatch> patches,
                                                      const std::array<double, 3>& periodic_extent_stored,
                                                      AgnRefinementPass pass, int max_level) {
  const auto positive = [](double v) { return std::isfinite(v) && v > 0.0; };
  for (const AgnRefinementRequest& r : requests) {
    if (!positive(r.support_radius_stored) || !positive(r.required_cell_width_stored) ||
        !std::isfinite(r.position_stored[0]) || !std::isfinite(r.position_stored[1]) ||
        !std::isfinite(r.position_stored[2])) {
      throw std::invalid_argument("selectAgnRefinementPatches: invalid request geometry");
    }
  }
  std::vector<int> goal(patches.size(), -1);
  int highest = -1;
  for (std::size_t i = 0; i < patches.size(); ++i) {
    const AgnRefinementPatch& patch = patches[i];
    if (!positive(patch.cell_width_stored) || !positive(patch.extent_stored[0]) ||
        !positive(patch.extent_stored[1]) || !positive(patch.extent_stored[2]) || patch.level < 0 ||
        !std::isfinite(patch.origin_stored[0]) || !std::isfinite(patch.origin_stored[1]) ||
        !std::isfinite(patch.origin_stored[2])) {
      throw std::invalid_argument("selectAgnRefinementPatches: invalid patch geometry");
    }
    for (const AgnRefinementRequest& r : requests) {
      const bool too_coarse = patch.cell_width_stored > r.required_cell_width_stored;
      if (!too_coarse && !(2.0 * patch.cell_width_stored > r.required_cell_width_stored)) continue;
      if (!intersectsSupport(patch, r, periodic_extent_stored)) continue;
      goal[i] = std::max(goal[i], too_coarse ? std::max(patch.level, std::min(patch.level + 1, max_level))
                                             : patch.level);
    }
    highest = std::max(highest, goal[i]);
  }
  // Balance buffers, highest goal first so each patch is final when visited.
  // A goal below 2 constrains no neighbour.
  for (int g = highest; g >= 2; --g) {
    for (std::size_t i = 0; i < patches.size(); ++i) {
      if (goal[i] != g) continue;
      for (std::size_t j = 0; j < patches.size(); ++j) {
        if (goal[j] < g - 1 && sharesFace(patches[i], patches[j], periodic_extent_stored)) goal[j] = g - 1;
      }
    }
  }
  std::vector<std::uint64_t> selected;
  for (std::size_t i = 0; i < patches.size(); ++i) {
    const int level = patches[i].level;
    if (pass == AgnRefinementPass::kRefine ? level < goal[i] : level <= goal[i]) {
      selected.push_back(patches[i].patch_id);
    }
  }
  std::sort(selected.begin(), selected.end());
  return selected;
}

}  // namespace cosmosim::physics
