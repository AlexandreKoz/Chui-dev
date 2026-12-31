#include "cosmosim/analysis/subhalo_matching.hpp"

#include <cmath>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace cosmosim::analysis {
namespace {

[[nodiscard]] std::unordered_map<std::uint64_t, std::size_t> ownerByParticle(
    std::span<const TracedStructure> structures) {
  std::unordered_map<std::uint64_t, std::size_t> owner;
  for (std::size_t s = 0; s < structures.size(); ++s) {
    for (const std::uint64_t id : structures[s].tracer_ids) {
      if (!owner.emplace(id, s).second) {
        throw std::invalid_argument("a particle belongs to two structures of one catalogue");
      }
    }
  }
  return owner;
}

[[nodiscard]] std::vector<std::size_t> bestMatches(
    std::span<const TracedStructure> from, std::span<const TracedStructure> to,
    const std::unordered_map<std::uint64_t, std::size_t>& owner_in_to) {
  std::vector<std::size_t> match(from.size(), k_no_match);
  for (std::size_t s = 0; s < from.size(); ++s) {
    std::map<std::size_t, double> score;
    const std::size_t core_count = std::min(from[s].tracer_ids.size(), k_matching_core_count);
    for (std::size_t rank = 0; rank < core_count; ++rank) {
      const auto it = owner_in_to.find(from[s].tracer_ids[rank]);
      if (it != owner_in_to.end()) score[it->second] += 1.0 / (1.0 + std::sqrt(static_cast<double>(rank)));
    }
    double best = 0.0;
    for (const auto& [candidate, value] : score) {
      if (value > best || (value == best && match[s] != k_no_match && to[candidate].id < to[match[s]].id)) {
        best = value;
        match[s] = candidate;
      }
    }
  }
  return match;
}

}  // namespace

StructureLinks linkStructures(std::span<const TracedStructure> previous,
                              std::span<const TracedStructure> current) {
  const auto owner_previous = ownerByParticle(previous);
  const auto owner_current = ownerByParticle(current);
  return StructureLinks{.descendant_of_previous = bestMatches(previous, current, owner_current),
                        .progenitor_of_current = bestMatches(current, previous, owner_previous)};
}

}  // namespace cosmosim::analysis
