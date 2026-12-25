#include "workflows/internal/gas_cell_ownership.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cosmosim::workflows::internal {

AuthoritativeGasGravitySource authoritativeGasGravitySource(
    const core::SimulationState& state,
    std::uint32_t cell_row,
    std::string_view caller) {
  if (cell_row >= state.cells.size()) {
    throw std::out_of_range(
        std::string(caller) + ": authoritative gas gravity row is outside CellSoa");
  }
  const double x = state.cells.center_x_comoving[cell_row];
  const double y = state.cells.center_y_comoving[cell_row];
  const double z = state.cells.center_z_comoving[cell_row];
  const double mass = state.cells.mass_code[cell_row];
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
      !std::isfinite(mass) || mass < 0.0) {
    throw std::runtime_error(
        std::string(caller) +
        ": authoritative gas gravity source has non-finite coordinates or negative/non-finite mass");
  }
  return AuthoritativeGasGravitySource{
      .cell_row = cell_row,
      .x_comoving = x,
      .y_comoving = y,
      .z_comoving = z,
      .mass_code = mass,
  };
}

AuthoritativeGravitySourceRows selectAuthoritativeGravitySourceRows(
    const core::SimulationState& state,
    std::uint32_t world_rank,
    std::uint32_t world_size,
    std::string_view caller) {
  state.requireGasCellIdentityMapCoversDenseRows(caller);
  AuthoritativeGravitySourceRows rows;
  rows.particle_rows.reserve(state.particles.size());
  rows.gas_cell_rows.reserve(state.cells.size());

  const std::uint32_t gas_species_tag =
      static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
  for (std::size_t particle_row = 0; particle_row < state.particles.size(); ++particle_row) {
    if (state.particleSpeciesTag(particle_row) == gas_species_tag) {
      continue;
    }
    if (state.particleOwningRank(particle_row) != world_rank) {
      continue;
    }
    if (particle_row > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error(std::string(caller) +
          ": local particle row exceeds the compact gravity row contract");
    }
    rows.particle_rows.push_back(static_cast<std::uint32_t>(particle_row));
  }

  std::unordered_set<std::uint64_t> patch_ids_with_children;
  patch_ids_with_children.reserve(state.patches.size());
  for (std::size_t patch_index = 0; patch_index < state.patches.size(); ++patch_index) {
    const std::uint64_t parent_id = state.patches.parent_patch_id[patch_index];
    if (parent_id != 0U) {
      patch_ids_with_children.insert(parent_id);
    }
  }

  for (std::size_t cell_row = 0; cell_row < state.cells.size(); ++cell_row) {
    const std::uint32_t patch_index = state.cells.patch_index[cell_row];
    bool is_owned_leaf = true;
    if (patch_index < state.patches.size()) {
      is_owned_leaf = state.patches.owning_rank[patch_index] == world_rank &&
          !patch_ids_with_children.contains(state.patches.patch_id[patch_index]);
    } else if (world_size > 1U) {
      throw std::runtime_error(std::string(caller) +
          ": distributed authoritative gas gravity requires every gas cell to reference an owning AMR patch");
    }
    if (!is_owned_leaf) {
      continue;
    }
    if (cell_row > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error(std::string(caller) +
          ": local gas-cell row exceeds the compact gravity row contract");
    }
    rows.gas_cell_rows.push_back(static_cast<std::uint32_t>(cell_row));
  }
  return rows;
}

ParticleRowById buildParticleRowById(
    const core::SimulationState& state) {
  ParticleRowById row_by_id;
  row_by_id.reserve(state.particles.size());
  for (std::uint32_t row = 0; row < state.particles.size(); ++row) {
    const auto [_, inserted] = row_by_id.emplace(
        state.particle_sidecar.particle_id[row], row);
    if (!inserted) {
      throw std::runtime_error(
          "gas-cell ownership lookup encountered a duplicate local particle ID");
    }
  }
  return row_by_id;
}

std::optional<std::uint32_t> parentParticleRowForGasCellRow(
    const core::SimulationState& state,
    std::uint32_t cell_row,
    const ParticleRowById& particle_row_by_id,
    std::string_view caller) {
  const auto* record = state.gas_cell_identity.findByLocalRow(cell_row);
  if (record == nullptr) {
    throw std::runtime_error(
        std::string(caller) +
        ": gas-cell identity map is missing a dense local row");
  }
  if (!record->parent_particle_id.has_value()) {
    return std::nullopt;
  }
  const auto parent_it = particle_row_by_id.find(*record->parent_particle_id);
  if (parent_it == particle_row_by_id.end()) {
    return std::nullopt;
  }
  return parent_it->second;
}

const core::GasCellIdentityRecord& gasCellIdentityRecordForLocalRow(
    const core::SimulationState& state,
    std::uint32_t cell_row,
    std::string_view caller) {
  const auto* record = state.gas_cell_identity.findByLocalRow(cell_row);
  if (record == nullptr) {
    throw std::runtime_error(
        std::string(caller) +
        ": gas-cell identity map is missing a dense local row");
  }
  return *record;
}

std::uint32_t gasCellOwnerRankForLocalRow(
    const core::SimulationState& state,
    std::uint32_t cell_row,
    const ParticleRowById& particle_row_by_id,
    std::string_view caller) {
  if (cell_row >= state.cells.size()) {
    throw std::out_of_range(
        std::string(caller) + ": gas-cell row is outside CellSoa");
  }
  const std::uint32_t patch_index = state.cells.patch_index[cell_row];
  if (patch_index < state.patches.size()) {
    if (patch_index >= state.patches.owning_rank.size()) {
      throw std::runtime_error(
          std::string(caller) +
          ": patch owning-rank lane is shorter than patch table");
    }
    return state.patches.owning_rank[patch_index];
  }

  const auto& identity =
      gasCellIdentityRecordForLocalRow(state, cell_row, caller);
  if (!identity.parent_particle_id.has_value()) {
    throw std::runtime_error(
        std::string(caller) +
        ": parentless gas cell has no valid patch owner");
  }
  const auto parent_it = particle_row_by_id.find(*identity.parent_particle_id);
  if (parent_it == particle_row_by_id.end()) {
    throw std::runtime_error(
        std::string(caller) +
        ": gas-cell parent_particle_id is not a local particle");
  }
  if (parent_it->second >= state.particle_sidecar.owning_rank.size()) {
    throw std::runtime_error(
        std::string(caller) +
        ": gas-cell parent row is outside owning-rank metadata");
  }
  return state.particleOwningRank(parent_it->second);
}

void synchronizeParentParticleCompatibilityMirrors(
    core::SimulationState& state,
    std::uint32_t world_rank,
    std::string_view caller) {
  state.requireGasCellIdentityMapCoversDenseRows(caller);
  const ParticleRowById particle_row_by_id = buildParticleRowById(state);

  struct ParentMirrorAccumulator {
    double mass_code = 0.0;
    double momentum_x_code = 0.0;
    double momentum_y_code = 0.0;
    double momentum_z_code = 0.0;
  };

  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> rows_by_parent;
  for (std::uint32_t cell_row = 0; cell_row < state.cells.size(); ++cell_row) {
    if (gasCellOwnerRankForLocalRow(
            state, cell_row, particle_row_by_id, caller) != world_rank) {
      continue;
    }
    const auto parent_row = parentParticleRowForGasCellRow(
        state, cell_row, particle_row_by_id, caller);
    if (parent_row.has_value()) {
      rows_by_parent[*parent_row].push_back(cell_row);
    }
  }

  for (auto& [parent_row, rows] : rows_by_parent) {
    std::sort(
        rows.begin(), rows.end(),
        [&](std::uint32_t lhs, std::uint32_t rhs) {
          return gasCellIdentityRecordForLocalRow(state, lhs, caller).gas_cell_id <
              gasCellIdentityRecordForLocalRow(state, rhs, caller).gas_cell_id;
        });
    ParentMirrorAccumulator aggregate;
    for (const std::uint32_t cell_row : rows) {
      const double mass_code = state.cells.mass_code[cell_row];
      aggregate.mass_code += mass_code;
      aggregate.momentum_x_code +=
          mass_code * state.gas_cells.velocity_x_peculiar[cell_row];
      aggregate.momentum_y_code +=
          mass_code * state.gas_cells.velocity_y_peculiar[cell_row];
      aggregate.momentum_z_code +=
          mass_code * state.gas_cells.velocity_z_peculiar[cell_row];
    }
    if (aggregate.mass_code > 0.0) {
      state.particles.mass_code[parent_row] = aggregate.mass_code;
      state.notifyParticleMassMutation();
      state.particles.velocity_x_peculiar[parent_row] =
          aggregate.momentum_x_code / aggregate.mass_code;
      state.particles.velocity_y_peculiar[parent_row] =
          aggregate.momentum_y_code / aggregate.mass_code;
      state.particles.velocity_z_peculiar[parent_row] =
          aggregate.momentum_z_code / aggregate.mass_code;
    }
  }
}

namespace {

// gas_cell_id == 0 registers the sender as the holder of parent_id.
struct ParentMirrorRecord {
  std::uint64_t parent_id = 0U;
  std::uint64_t gas_cell_id = 0U;
  double mass_code = 0.0;
  double momentum_x_code = 0.0;
  double momentum_y_code = 0.0;
  double momentum_z_code = 0.0;
};
static_assert(std::is_trivially_copyable_v<ParentMirrorRecord>);

[[nodiscard]] ParentMirrorRecord parentMirrorRecordForCell(
    const core::SimulationState& state, std::uint32_t cell_row, std::uint64_t parent_id) {
  const double mass_code = state.cells.mass_code[cell_row];
  return ParentMirrorRecord{
      .parent_id = parent_id,
      .gas_cell_id = state.gas_cells.gas_cell_id[cell_row],
      .mass_code = mass_code,
      .momentum_x_code = mass_code * state.gas_cells.velocity_x_peculiar[cell_row],
      .momentum_y_code = mass_code * state.gas_cells.velocity_y_peculiar[cell_row],
      .momentum_z_code = mass_code * state.gas_cells.velocity_z_peculiar[cell_row]};
}

void appendParentMirrorRecord(std::vector<std::uint8_t>& bytes, const ParentMirrorRecord& record) {
  const auto* begin = reinterpret_cast<const std::uint8_t*>(&record);
  bytes.insert(bytes.end(), begin, begin + sizeof(ParentMirrorRecord));
}

template <class Consume>
void forEachParentMirrorRecord(const parallel::ExactAlltoallPayloads& payloads, Consume&& consume) {
  for (std::size_t peer = 0; peer < payloads.size(); ++peer) {
    const std::span<const std::uint8_t> bytes = payloads[peer];
    if (bytes.size() % sizeof(ParentMirrorRecord) != 0U) {
      throw std::runtime_error("parent mirror exchange: truncated record stream");
    }
    for (std::size_t offset = 0; offset < bytes.size(); offset += sizeof(ParentMirrorRecord)) {
      ParentMirrorRecord record;
      std::memcpy(&record, bytes.data() + offset, sizeof(ParentMirrorRecord));
      consume(peer, record);
    }
  }
}

}  // namespace

void reconcileParentParticleCompatibilityMirrors(
    core::SimulationState& state,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view caller) {
  const auto world_size = static_cast<std::uint64_t>(mpi_context.worldSize());
  const auto world_rank = static_cast<std::uint32_t>(std::max(mpi_context.worldRank(), 0));
  std::exception_ptr failure;
  const auto agree = [&]() {
    mpi_context.rethrowCollectivePreparationFailure(failure, caller);
  };

  // Local pass first; it is complete for every parent whose cells are all here.
  // It also builds the census of cells whose parent particle is elsewhere.
  std::uint64_t remote_cells = 0U;
  ParticleRowById particle_row_by_id;
  core::MemoryReservation local_reservation;
  try {
    // A rank with particles and no cells still builds the row map below when
    // some other rank needs the exchange, so it admits that map here too.
    if (memory_governor != nullptr &&
        (state.cells.size() != 0U || (world_size > 1U && state.particles.size() != 0U))) {
      // Row map plus the local pass's per-parent row lists (node containers).
      local_reservation = memory_governor->reserve(
          core::MemoryClass::kCommunication,
          core::checkedMemoryBytesAdd(
              core::checkedMemoryBytesMultiply(state.particles.size(), 96U, "parent mirror row map"),
              core::checkedMemoryBytesMultiply(state.cells.size(), 96U, "parent mirror row lists"),
              "parent mirror local scratch"),
          "parallel.parent_particle_mirror.local");
      local_reservation.commit();
    }
    if (state.cells.size() != 0U) {
      synchronizeParentParticleCompatibilityMirrors(state, world_rank, caller);
      if (world_size > 1U) {
        particle_row_by_id = buildParticleRowById(state);
        for (std::uint32_t cell_row = 0; cell_row < state.cells.size(); ++cell_row) {
          const auto* record = state.gas_cell_identity.findByLocalRow(cell_row);
          if (record != nullptr && record->parent_particle_id.has_value() &&
              !particle_row_by_id.contains(*record->parent_particle_id) &&
              gasCellOwnerRankForLocalRow(state, cell_row, particle_row_by_id, caller) == world_rank) {
            ++remote_cells;
          }
        }
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  if (world_size == 1U) {
    if (failure) std::rethrow_exception(failure);
    return;
  }
  agree();
  if (mpi_context.allreduceSumUint64(remote_cells) == 0U) {
    return;  // every parent sits with its cells: the local pass is exact
  }

  // Rendezvous by parent ID: holders register, ranks with a remote parent's
  // cells send them, and the rendezvous forwards each cell to the holder.
  const std::uint32_t gas_species_tag = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
  parallel::GovernedAlltoallOptions options;
  options.governor = memory_governor;
  options.allow_cap_only = memory_governor == nullptr;
  options.communication_cap_bytes =
      memory_governor == nullptr ? std::numeric_limits<std::uint64_t>::max() : 0U;
  options.owner = "parallel.parent_particle_mirror.exchange";

  std::vector<std::vector<std::uint8_t>> outbound;
  core::MemoryReservation request_reservation;
  try {
    if (particle_row_by_id.empty()) particle_row_by_id = buildParticleRowById(state);
    std::vector<std::size_t> counts(world_size, 0U);
    const auto for_each_request = [&](auto&& emit) {
      for (std::uint32_t row = 0; row < state.particles.size(); ++row) {
        if (state.particleSpeciesTag(row) == gas_species_tag) {
          emit(ParentMirrorRecord{.parent_id = state.particle_sidecar.particle_id[row]});
        }
      }
      for (std::uint32_t cell_row = 0; cell_row < state.cells.size(); ++cell_row) {
        const auto* record = state.gas_cell_identity.findByLocalRow(cell_row);
        if (record != nullptr && record->parent_particle_id.has_value() &&
            !particle_row_by_id.contains(*record->parent_particle_id) &&
            gasCellOwnerRankForLocalRow(state, cell_row, particle_row_by_id, caller) == world_rank) {
          emit(parentMirrorRecordForCell(state, cell_row, *record->parent_particle_id));
        }
      }
    };
    for_each_request([&](const ParentMirrorRecord& r) { ++counts[r.parent_id % world_size]; });
    std::uint64_t total = 0U;
    for (const std::size_t count : counts) total += count;
    if (memory_governor != nullptr && total != 0U) {
      request_reservation = memory_governor->reserve(
          core::MemoryClass::kCommunication,
          core::checkedMemoryBytesMultiply(total, sizeof(ParentMirrorRecord), "parent mirror requests"),
          "parallel.parent_particle_mirror.requests");
      request_reservation.commit();
    }
    outbound.resize(world_size);
    for (std::size_t rank = 0; rank < world_size; ++rank) {
      outbound[rank].reserve(counts[rank] * sizeof(ParentMirrorRecord));
    }
    for_each_request([&](const ParentMirrorRecord& r) {
      appendParentMirrorRecord(outbound[r.parent_id % world_size], r);
    });
  } catch (...) {
    failure = std::current_exception();
  }
  agree();
  parallel::GovernedAlltoallResult requests =
      parallel::exchangeGovernedAlltoallBytes(mpi_context, outbound, options);
  outbound = {};
  request_reservation = {};

  core::MemoryReservation forward_reservation;
  try {
    std::size_t received = 0U;
    for (std::size_t peer = 0; peer < requests.payloads.size(); ++peer) {
      received += requests.payloads[peer].size() / sizeof(ParentMirrorRecord);
    }
    if (memory_governor != nullptr && received != 0U) {
      forward_reservation = memory_governor->reserve(
          core::MemoryClass::kCommunication,
          core::checkedMemoryBytesMultiply(
              received, sizeof(ParentMirrorRecord) + 64U, "parent mirror rendezvous"),
          "parallel.parent_particle_mirror.rendezvous");
      forward_reservation.commit();
    }
    std::unordered_map<std::uint64_t, std::size_t> holder_by_parent;
    holder_by_parent.reserve(received);
    forEachParentMirrorRecord(requests.payloads, [&](std::size_t peer, const ParentMirrorRecord& r) {
      if (r.gas_cell_id == 0U) holder_by_parent.emplace(r.parent_id, peer);
    });
    outbound.resize(world_size);
    forEachParentMirrorRecord(requests.payloads, [&](std::size_t, const ParentMirrorRecord& r) {
      if (r.gas_cell_id == 0U) return;
      const auto holder = holder_by_parent.find(r.parent_id);
      if (holder != holder_by_parent.end()) appendParentMirrorRecord(outbound[holder->second], r);
    });
  } catch (...) {
    failure = std::current_exception();
  }
  agree();
  requests = {};
  parallel::GovernedAlltoallResult contributions =
      parallel::exchangeGovernedAlltoallBytes(mpi_context, outbound, options);
  outbound = {};
  forward_reservation = {};

  core::MemoryReservation apply_reservation;
  try {
    std::size_t received = 0U;
    for (std::size_t peer = 0; peer < contributions.payloads.size(); ++peer) {
      received += contributions.payloads[peer].size() / sizeof(ParentMirrorRecord);
    }
    if (received != 0U) {
      if (memory_governor != nullptr) {
        apply_reservation = memory_governor->reserve(
            core::MemoryClass::kCommunication,
            core::checkedMemoryBytesMultiply(
                core::checkedSizeAdd(received, state.cells.size(), "parent mirror apply records"),
                sizeof(ParentMirrorRecord) + 64U, "parent mirror apply"),
            "parallel.parent_particle_mirror.apply");
        apply_reservation.commit();
      }
      std::vector<ParentMirrorRecord> records;
      records.reserve(received + state.cells.size());
      std::unordered_set<std::uint64_t> split_parents;
      forEachParentMirrorRecord(contributions.payloads, [&](std::size_t, const ParentMirrorRecord& r) {
        records.push_back(r);
        split_parents.insert(r.parent_id);
      });
      // This rank's own cells of the same parents complete the sums.
      for (std::uint32_t cell_row = 0; cell_row < state.cells.size(); ++cell_row) {
        const auto* record = state.gas_cell_identity.findByLocalRow(cell_row);
        if (record != nullptr && record->parent_particle_id.has_value() &&
            split_parents.contains(*record->parent_particle_id) &&
            gasCellOwnerRankForLocalRow(state, cell_row, particle_row_by_id, caller) == world_rank) {
          records.push_back(parentMirrorRecordForCell(state, cell_row, *record->parent_particle_id));
        }
      }
      std::sort(records.begin(), records.end(), [](const auto& l, const auto& r) {
        return l.parent_id != r.parent_id ? l.parent_id < r.parent_id : l.gas_cell_id < r.gas_cell_id;
      });
      for (std::size_t first = 0; first < records.size();) {
        ParentMirrorRecord sum{.parent_id = records[first].parent_id};
        std::size_t last = first;
        for (; last < records.size() && records[last].parent_id == sum.parent_id; ++last) {
          sum.mass_code += records[last].mass_code;
          sum.momentum_x_code += records[last].momentum_x_code;
          sum.momentum_y_code += records[last].momentum_y_code;
          sum.momentum_z_code += records[last].momentum_z_code;
        }
        first = last;
        const auto holder = particle_row_by_id.find(sum.parent_id);
        if (holder == particle_row_by_id.end() || !(sum.mass_code > 0.0)) continue;
        const std::uint32_t row = holder->second;
        state.particles.mass_code[row] = sum.mass_code;
        state.particles.velocity_x_peculiar[row] = sum.momentum_x_code / sum.mass_code;
        state.particles.velocity_y_peculiar[row] = sum.momentum_y_code / sum.mass_code;
        state.particles.velocity_z_peculiar[row] = sum.momentum_z_code / sum.mass_code;
      }
      state.notifyParticleMassMutation();
    }
  } catch (...) {
    failure = std::current_exception();
  }
  agree();
}

}  // namespace cosmosim::workflows::internal
