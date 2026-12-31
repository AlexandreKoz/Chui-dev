#pragma once

#include <algorithm>
#include <cstdint>

namespace cosmosim::workflows::internal {

// Bytes the roundtrip readback of a science snapshot needs (A24). The reader
// rebuilds a full state, its identity maps and staging lanes from the file, so
// what it needs follows the file's datasets: a run may hold far less, as with
// compact dark matter. Measured: up to 2.72 times the dataset bytes, and up to
// 2.1 times the live state on refined gas.
[[nodiscard]] constexpr std::uint64_t snapshotReadbackBytes(
    std::uint64_t state_bytes, std::uint64_t dataset_bytes) noexcept {
  return std::max(state_bytes * 2U + state_bytes / 4U, dataset_bytes * 3U) + 256U * 1024U;
}

}  // namespace cosmosim::workflows::internal
