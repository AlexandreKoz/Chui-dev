#pragma once

#include <cstdint>

namespace cosmosim::workflows::internal {

// Bytes the roundtrip readback of a science snapshot needs, from the bytes the
// live state owns (A24). The reader rebuilds a state, its identity maps and
// staging lanes: measured at up to 2.1 times the state on refined gas.
[[nodiscard]] constexpr std::uint64_t snapshotReadbackBytes(std::uint64_t state_bytes) noexcept {
  return state_bytes * 2U + state_bytes / 4U + 256U * 1024U;
}

}  // namespace cosmosim::workflows::internal
