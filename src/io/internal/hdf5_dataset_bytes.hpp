#pragma once

#include <cstdint>
#include <limits>

#include <hdf5.h>

namespace cosmosim::io::internal {

#if H5_VERSION_GE(1, 12, 0)
using Hdf5ObjectInfo = H5O_info2_t;
#else
using Hdf5ObjectInfo = H5O_info_t;
#endif

// Sum over every dataset of the file of element count times element width.
// Returns false if the file cannot be walked or the sum is implausible.
[[nodiscard]] inline bool hdf5DatasetLogicalBytes(hid_t file, std::uint64_t& bytes) {
  struct Total {
    std::uint64_t bytes = 0U;
    bool failed = false;
  } total;
  const auto visit = [](hid_t root, const char* name, const Hdf5ObjectInfo* info, void* data) -> herr_t {
    if (info->type != H5O_TYPE_DATASET) return 0;
    auto& sum = *static_cast<Total*>(data);
    const hid_t dataset = H5Dopen2(root, name, H5P_DEFAULT);
    const hid_t space = dataset >= 0 ? H5Dget_space(dataset) : -1;
    const hid_t type = dataset >= 0 ? H5Dget_type(dataset) : -1;
    const hssize_t points = space >= 0 ? H5Sget_simple_extent_npoints(space) : -1;
    const std::size_t width = type >= 0 ? H5Tget_size(type) : 0U;
    if (type >= 0) H5Tclose(type);
    if (space >= 0) H5Sclose(space);
    if (dataset >= 0) H5Dclose(dataset);
    if (points < 0 || width == 0U ||
        static_cast<std::uint64_t>(points) > (std::numeric_limits<std::uint64_t>::max() / 8U - sum.bytes) / width) {
      sum.failed = true;
      return 1;
    }
    sum.bytes += static_cast<std::uint64_t>(points) * width;
    return 0;
  };
#if H5_VERSION_GE(1, 12, 0)
  const herr_t status = H5Ovisit3(file, H5_INDEX_NAME, H5_ITER_NATIVE, visit, &total, H5O_INFO_BASIC);
#else
  const herr_t status = H5Ovisit(file, H5_INDEX_NAME, H5_ITER_NATIVE, visit, &total);
#endif
  bytes = total.bytes;
  return status >= 0 && !total.failed;
}

}  // namespace cosmosim::io::internal
