#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cosmosim::analysis {

// P-04.02: links between the structures of two catalogues, from particle IDs.
// The score of the particle at binding rank r (0 = most bound) is
// 1 / (1 + r^0.5) for r < 16 and zero beyond (Springel et al. 2021,
// eq. 112-114). The primary descendant of an earlier structure is the later one
// holding the most of its score; the primary progenitor of a later structure is
// the earlier one holding the most of its score.
//
// Policy: several earlier structures may share a primary descendant (a merger).
// Several later structures may share a primary progenitor (a split). A
// structure with no tracer in any other keeps k_no_match (dissolved or new);
// no link is ever made from position or list order.
inline constexpr std::size_t k_no_match = static_cast<std::size_t>(-1);
inline constexpr std::size_t k_matching_core_count = 16;

struct TracedStructure {
  std::uint64_t id = 0;
  // Collisionless member IDs, most bound first. Gas is excluded: its cells do
  // not keep an identity through refinement.
  std::vector<std::uint64_t> tracer_ids;
};

struct StructureLinks {
  std::vector<std::size_t> descendant_of_previous;  // index into current
  std::vector<std::size_t> progenitor_of_current;   // index into previous
};

// Throws std::invalid_argument if a particle is in two structures of one list.
// Equal scores go to the structure with the smaller id.
[[nodiscard]] StructureLinks linkStructures(std::span<const TracedStructure> previous,
                                            std::span<const TracedStructure> current);

}  // namespace cosmosim::analysis
