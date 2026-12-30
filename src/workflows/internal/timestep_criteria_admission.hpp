#pragma once

// A24: admission of the storage the timestep selection builds on every call
// (gas CFL metadata, parent-particle and lattice row maps, patch geometry).

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::workflows::internal {

// Test seam: called with true once the storage is reserved, before any of it is
// allocated, and with false when it has been freed.
using TimestepCriteriaObserver = void (*)(bool entering, std::uint64_t reserved_bytes);
inline TimestepCriteriaObserver g_timestep_criteria_observer = nullptr;

// Upper bound on the storage one call builds. Patch geometry is built one patch
// at a time, so its large per-cell cost applies to the largest patch only (all
// cells when there is at most one). Measured: about 40 bytes per particle,
// 100 per cell, and 1000 per cell of the patch being built;
// test_integration_timestep_memory_admission checks it.
[[nodiscard]] inline std::uint64_t timestepCriteriaBytes(const core::SimulationState& state) {
  std::uint64_t largest_patch = 0U;
  for (std::size_t patch = 0; patch < state.patches.size(); ++patch) {
    largest_patch = std::max<std::uint64_t>(largest_patch, state.patches.cell_count[patch]);
  }
  if (state.patches.size() == 0U) largest_patch = state.cells.size();
  const auto term = [](std::uint64_t count, std::uint64_t width) {
    return core::checkedMemoryBytesMultiply(count, width, "timestep criteria storage");
  };
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesAdd(term(state.particles.size(), 64U), term(state.cells.size(), 128U),
                                  "timestep criteria storage"),
      core::checkedMemoryBytesAdd(term(largest_patch, 1100U), 65536U, "timestep criteria storage"),
      "timestep criteria storage");
}

}  // namespace cosmosim::workflows::internal
