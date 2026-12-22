#pragma once

#include "cosmosim/core/build_config.hpp"

namespace cosmosim::test_support {

// [output] line for multi-rank fixtures. The default single-file layout is a
// collective Parallel-HDF5 write and fails closed in MPI + serial-HDF5 builds,
// whose supported layout is one shard per rank. Empty (default layout) otherwise.
#if COSMOSIM_ENABLE_MPI && COSMOSIM_ENABLE_HDF5 && !COSMOSIM_HDF5_PARALLEL
inline constexpr const char* k_multirank_snapshot_layout = "snapshot_layout = sharded\n";
#else
inline constexpr const char* k_multirank_snapshot_layout = "";
#endif

}  // namespace cosmosim::test_support
