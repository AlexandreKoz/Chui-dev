#pragma once

// The datasets of a science snapshot that the snapshot reader does not load.

#include <filesystem>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "lifecycle_record.hpp"

namespace cosmosim::test_support::lifecycle {

// Walks every dataset of the snapshot files. Those the reader loads are compared
// through it. The composition lanes, OwningPatchIDs and /MHD/FaceFlux are read
// here and compared with the state. Any other dataset is added to `from_files`
// as "dataset:<path>" with no counterpart, so a case must name it.
// `expected` gets this rank's values; `from_files` covers the whole run.
void recordSnapshotDatasets(const std::vector<std::filesystem::path>& members, const core::SimulationState& state,
                            const core::GasCompositionSidecar* composition, double scale_factor, Record& expected,
                            Record& from_files);

}  // namespace cosmosim::test_support::lifecycle
