#include "workflows/internal/startup_partition_proof.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>

#include "cosmosim/core/checked_arithmetic.hpp"

namespace cosmosim::workflows::internal {
namespace {

constexpr std::uint64_t k_no_patch = ~std::uint64_t{0};
constexpr std::size_t k_words = 3U;
using Record = std::array<std::uint64_t, k_words>;

struct RecordCounts {
  std::uint64_t particles = 0U;
  std::uint64_t patches = 0U;
  std::uint64_t cells = 0U;
  [[nodiscard]] std::uint64_t total() const noexcept { return particles + patches + cells; }
};

[[nodiscard]] RecordCounts countRecords(const core::SimulationState& state) {
  if (state.particle_sidecar.particle_id.size() < state.particles.size() || !state.patches.isConsistent() ||
      state.gas_cells.gas_cell_id.size() < state.cells.size()) {
    throw std::runtime_error("startup partition proof requires consistent particle, patch and cell lanes");
  }
  return RecordCounts{state.particles.size(), state.patches.size(), state.cells.size()};
}

// (family | cell_count << 8, stable ID, owner or owning patch). No allocation.
[[nodiscard]] Record recordAt(const core::SimulationState& state, const RecordCounts& counts,
                              std::uint64_t index, bool include_owner) noexcept {
  if (index < counts.particles) {
    const auto row = static_cast<std::size_t>(index);
    const std::uint64_t owner = include_owner && row < state.particle_sidecar.owning_rank.size()
        ? state.particle_sidecar.owning_rank[row] : 0U;
    return Record{1U, state.particle_sidecar.particle_id[row], owner};
  }
  if (index < counts.particles + counts.patches) {
    const auto row = static_cast<std::size_t>(index - counts.particles);
    const std::uint64_t owner = include_owner && row < state.patches.owning_rank.size()
        ? state.patches.owning_rank[row] : 0U;
    return Record{2U | (static_cast<std::uint64_t>(state.patches.cell_count[row]) << 8U),
                  state.patches.patch_id[row], owner};
  }
  const auto row = static_cast<std::size_t>(index - counts.particles - counts.patches);
  const std::uint32_t patch = row < state.cells.patch_index.size() ? state.cells.patch_index[row] : 0U;
  return Record{3U, state.gas_cells.gas_cell_id[row],
                patch < counts.patches ? state.patches.patch_id[patch] : k_no_patch};
}

void sortUnique(std::vector<std::uint64_t>& ids, const char* what) {
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
    throw std::runtime_error(std::string("startup partition proof: duplicate ") + what + " ID");
  }
}

[[nodiscard]] bool cellRetained(const core::SimulationState& state, std::size_t row,
                                std::uint32_t world_rank) noexcept {
  const std::uint32_t patch = row < state.cells.patch_index.size() ? state.cells.patch_index[row] : 0U;
  return patch >= state.patches.size() || patch >= state.patches.owning_rank.size() ||
         state.patches.owning_rank[patch] == world_rank;
}

}  // namespace

void requireExactReplicatedStartupRecords(
    const core::SimulationState& state,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* governor,
    bool include_owner,
    std::string_view disagreement_message) {
  constexpr std::size_t chunk_bytes = k_startup_proof_chunk_records * sizeof(Record);
  core::MemoryReservation lease;
  std::vector<Record> chunk;
  RecordCounts counts;
  std::exception_ptr failure;
  try {
    counts = countRecords(state);
    if (governor != nullptr) {
      // Root: its chunk and the broadcast result; peers: the received chunk.
      lease = governor->reserve(core::MemoryClass::kCommunication, 2U * chunk_bytes,
                                "parallel.decomposition.startup_proof");
      lease.commit();
    }
    chunk.resize(k_startup_proof_chunk_records);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "startup exact partition proof admission");

  const bool is_root = mpi_context.worldRank() == 0;
  Record header{counts.total(), counts.particles, counts.patches};
  const std::vector<std::uint8_t> root_header = mpi_context.broadcastBytesFromRoot(
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(header.data()), is_root ? sizeof(header) : 0U), 0);
  Record expected{};
  bool agree = root_header.size() == sizeof(expected);
  if (agree) std::memcpy(expected.data(), root_header.data(), sizeof(expected));
  agree = agree && expected == header;
  const std::uint64_t root_total = root_header.size() == sizeof(expected) ? expected[0] : 0U;
  for (std::uint64_t first = 0U; first < root_total; first += k_startup_proof_chunk_records) {
    const auto n = static_cast<std::size_t>(std::min(k_startup_proof_chunk_records, root_total - first));
    if (is_root) {
      for (std::size_t i = 0U; i < n; ++i) chunk[i] = recordAt(state, counts, first + i, include_owner);
    }
    const std::vector<std::uint8_t> received = mpi_context.broadcastBytesFromRoot(
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(chunk.data()),
                                      is_root ? n * sizeof(Record) : 0U), 0);
    if (is_root || !agree) continue;
    agree = received.size() == n * sizeof(Record);
    for (std::size_t i = 0U; agree && i < n; ++i) {
      const Record mine = recordAt(state, counts, first + i, include_owner);
      agree = std::memcmp(mine.data(), received.data() + i * sizeof(Record), sizeof(Record)) == 0;
    }
  }
  if (mpi_context.allreduceMaxUint64(agree ? 0U : 1U) != 0U) {
    throw std::runtime_error(std::string(disagreement_message));
  }
}

std::uint64_t StartupRetention::bytesUpperBound(const core::SimulationState& state) {
  const std::uint64_t entries = core::checkedMemoryBytesAdd(
      state.particles.size(), core::checkedMemoryBytesAdd(state.patches.size(), state.cells.size(),
                                                          "startup retention entries"),
      "startup retention entries");
  // The planned lists plus one same-sized comparison list.
  return core::checkedMemoryBytesMultiply(entries, 2U * sizeof(std::uint64_t), "startup retention bytes");
}

StartupRetention planStartupRetention(const core::SimulationState& state, std::uint32_t world_rank) {
  const RecordCounts counts = countRecords(state);
  StartupRetention planned;
  planned.particle_ids.reserve(counts.particles);
  for (std::size_t i = 0U; i < counts.particles; ++i) {
    if (state.particle_sidecar.owning_rank.at(i) == world_rank) {
      planned.particle_ids.push_back(state.particle_sidecar.particle_id[i]);
    }
  }
  planned.patch_ids.reserve(counts.patches);
  for (std::size_t p = 0U; p < counts.patches; ++p) {
    if (state.patches.owning_rank.at(p) == world_rank) planned.patch_ids.push_back(state.patches.patch_id[p]);
  }
  planned.gas_cell_ids.reserve(counts.cells);
  for (std::size_t c = 0U; c < counts.cells; ++c) {
    if (cellRetained(state, c, world_rank)) planned.gas_cell_ids.push_back(state.gas_cells.gas_cell_id[c]);
  }
  sortUnique(planned.particle_ids, "particle");
  sortUnique(planned.patch_ids, "patch");
  sortUnique(planned.gas_cell_ids, "gas cell");
  return planned;
}

void requireStartupRetention(
    const core::SimulationState& state, std::uint32_t world_rank, const StartupRetention& planned) {
  const RecordCounts counts = countRecords(state);
  const auto require = [](bool ok, const char* what) {
    if (!ok) {
      throw std::runtime_error(
          std::string("startup ownership filtering lost or duplicated ") + what +
          " (initialization abandoned unpublished)");
    }
  };
  require(counts.particles == planned.particle_ids.size(), "particles");
  require(counts.patches == planned.patch_ids.size(), "AMR patches");
  require(counts.cells == planned.gas_cell_ids.size(), "gas cells");
  std::vector<std::uint64_t> retained;
  retained.reserve(std::max({counts.particles, counts.patches, counts.cells}));
  for (std::size_t i = 0U; i < counts.particles; ++i) {
    require(state.particle_sidecar.owning_rank.at(i) == world_rank, "particle ownership");
    retained.push_back(state.particle_sidecar.particle_id[i]);
  }
  std::sort(retained.begin(), retained.end());
  require(retained == planned.particle_ids, "particles");
  retained.clear();
  for (std::size_t p = 0U; p < counts.patches; ++p) {
    require(state.patches.owning_rank.at(p) == world_rank, "AMR patch ownership");
    retained.push_back(state.patches.patch_id[p]);
  }
  std::sort(retained.begin(), retained.end());
  require(retained == planned.patch_ids, "AMR patches");
  retained.assign(state.gas_cells.gas_cell_id.begin(),
                  state.gas_cells.gas_cell_id.begin() + static_cast<std::ptrdiff_t>(counts.cells));
  std::sort(retained.begin(), retained.end());
  require(retained == planned.gas_cell_ids, "gas cells");
}

}  // namespace cosmosim::workflows::internal
