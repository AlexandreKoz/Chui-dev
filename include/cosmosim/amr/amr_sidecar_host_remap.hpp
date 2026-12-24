#pragma once

#include <cstdint>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::amr {

// Black-hole and tracer host_cell_index values are gas-cell rows, and a regrid
// replaces the rows (ADR-SIDECAR-HOST-001). The new rows are planned while the
// old and new cell topologies both exist, then published with the new one.
struct SidecarHostRemap {
  std::vector<std::uint32_t> black_hole_hosts;
  std::vector<std::uint32_t> tracer_hosts;
};

// Host bytes the plan retains, for memory admission (0: nothing to plan).
[[nodiscard]] std::uint64_t sidecarHostRemapScratchBytes(const core::SimulationState& before);

// `before` holds the particles, sidecars and old cells; only the cells,
// gas-cell identity and patches of `after` are read. A surviving host cell is
// followed by gas_cell_id. A split or merged host is replaced by the new cell
// containing the particle position limited to the old host cell, that is, the
// nearest replacement when the particle has left its host. Throws, mutating
// nothing, when a hosted particle has no replacement cell.
[[nodiscard]] SidecarHostRemap planSidecarHostRemap(
    const core::SimulationState& before, const core::SimulationState& after);

// `state` must hold the sidecars the plan was made from.
void publishSidecarHostRemap(core::SimulationState& state, const SidecarHostRemap& remap) noexcept;

}  // namespace cosmosim::amr
