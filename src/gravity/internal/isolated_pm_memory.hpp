#pragma once

#include <cstddef>
#include <cstdint>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/gravity/pm_solver.hpp"

namespace cosmosim::gravity::internal {

// Root-rank bytes of the isolated/open PM solve: the gathered density (slab
// runs only), the doubled grid (three complex lanes and one real lane) and the
// four full-grid fields it scatters back. The solver's configured guard and the
// gravity memory estimate both use this.
[[nodiscard]] inline std::uint64_t isolatedPmRootWorkspaceBytes(
    const PmGridShape& shape,
    bool distributed_slabs) {
  constexpr const char* k_context = "isolated PM root workspace";
  const std::size_t cells = core::checkedSizeMultiply(
      core::checkedSizeMultiply(shape.nx, shape.ny, k_context), shape.nz, k_context);
  const std::size_t padded_cells = core::checkedSizeMultiply(cells, 8U, k_context);
  // Per physical cell: four double fields, plus one gathered density.
  const std::size_t cell_bytes = (distributed_slabs ? 5U : 4U) * sizeof(double);
  // Per padded cell: three complex<double> lanes and one double lane.
  constexpr std::size_t k_padded_cell_bytes = 7U * sizeof(double);
  return core::checkedMemoryBytesAdd(
      static_cast<std::uint64_t>(core::checkedSizeMultiply(cells, cell_bytes, k_context)),
      static_cast<std::uint64_t>(
          core::checkedSizeMultiply(padded_cells, k_padded_cell_bytes, k_context)),
      k_context);
}

}  // namespace cosmosim::gravity::internal
