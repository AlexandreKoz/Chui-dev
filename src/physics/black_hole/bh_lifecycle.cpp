#include "cosmosim/physics/black_hole/bh_lifecycle.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::physics {

std::vector<std::uint64_t> retiredParticleIds(const core::SimulationState& state) {
  const core::ModuleSidecarBlock* block = state.sidecars.find(k_bh_retired_ids_module);
  if (block == nullptr) return {};
  if (block->particle_indexed || block->schema_version != k_bh_retired_ids_schema ||
      block->payload.size() % sizeof(std::uint64_t) != 0U) {
    throw std::runtime_error("chui_bh_retired_ids_v1 block has an incompatible schema/layout");
  }
  std::vector<std::uint64_t> ids(block->payload.size() / sizeof(std::uint64_t));
  if (!ids.empty()) std::memcpy(ids.data(), block->payload.data(), block->payload.size());
  if (!std::is_sorted(ids.begin(), ids.end()) || std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
    throw std::runtime_error("chui_bh_retired_ids_v1 ledger is not sorted/unique");
  }
  return ids;
}

core::ModuleSidecarBlock buildRetiredParticleIdBlock(const core::SimulationState& state,
                                                     std::span<const std::uint64_t> added) {
  std::vector<std::uint64_t> ids = retiredParticleIds(state);
  ids.reserve(ids.size() + added.size());
  for (const std::uint64_t id : added) {
    if (id == 0U) throw std::invalid_argument("appendRetiredParticleIds: zero particle id");
    ids.push_back(id);
  }
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
    throw std::logic_error("appendRetiredParticleIds: a particle id was retired twice (exactly-once violation)");
  }
  core::ModuleSidecarBlock block;
  block.module_name = k_bh_retired_ids_module;
  block.schema_version = k_bh_retired_ids_schema;
  block.particle_indexed = false;
  block.payload.resize(ids.size() * sizeof(std::uint64_t));
  if (!ids.empty()) std::memcpy(block.payload.data(), ids.data(), block.payload.size());
  return block;
}

void appendRetiredParticleIds(core::SimulationState& state, std::span<const std::uint64_t> added) {
  if (added.empty()) return;
  state.sidecars.upsert(buildRetiredParticleIdBlock(state, added));
}

}  // namespace cosmosim::physics
