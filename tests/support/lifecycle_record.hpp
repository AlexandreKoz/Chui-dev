#pragma once

// Every stored field of a run as named values, so that the lifecycle harness
// compares all of them unless a case names what it leaves out.

#include <cstddef>
#include <map>
#include <string>
#include <utility>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"

namespace cosmosim::test_support::lifecycle {

// {field, entity}. An entity is a particle ID, a cell or face centre, a patch
// (level and origin), or for run-wide values "all" or "rank<r>".
using Key = std::pair<std::string, std::string>;
using Record = std::map<Key, double>;

// Marks a field that holds counts, IDs or digests: tolerances never apply.
inline constexpr const char* k_exact_marker = "!exact";

// The centre of a place, as used in entity names, and of one cell.
[[nodiscard]] std::string point(double x, double y, double z);
[[nodiscard]] std::string cellPoint(const core::SimulationState& state, std::size_t row);

// The state of this rank. Gas rows of the particle table are "gas_mirror.*".
// `composition` is the run's gas composition, or null when it has none.
void recordState(const core::SimulationState& state, int rank, const core::GasCompositionSidecar* composition,
                 Record& record);
void recordMagneticFaces(const core::SimulationState& state, int rank, Record& record);

// The checkpoint fields that are not part of SimulationState.
void recordCheckpoint(const io::RestartReadResult& checkpoint, int rank, Record& record);

// Adds the entries of one rank's record to another. Magnetic faces that two
// patches share must agree.
void mergeInto(const Record& from, Record& into);

// A run-wide value that every rank holds becomes "all"; one that differs stays
// per rank, so a comparison across rank counts reports it.
void collapseRankValues(int world_size, Record& record);

}  // namespace cosmosim::test_support::lifecycle
