#include "workflows/internal/migration_stream_exchange.hpp"

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/checked_arithmetic.hpp"
#include "parallel/internal/distributed_memory_support.hpp"
#include "workflows/internal/migration_wire.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace cosmosim::workflows::internal {
namespace {

namespace wire = migration_wire;

// Per peer: particle count, patch count, largest particle wire and heap upper
// bounds, inbound patch gas cells.
constexpr std::size_t k_control_lanes = 5U;
// Per outbound patch: patch_id, cell_count, level, dims, flags, explicit
// sparse rows, logical wire bytes, destination rank.
constexpr std::size_t k_manifest_words = 8U;
// Conservative per-row capacity of one rebuilt particle generation (SoA,
// sidecar, species sidecars, identity sets and remap tables).
constexpr std::uint64_t k_particle_row_bytes = 256U;

[[nodiscard]] std::uint64_t add(std::uint64_t a, std::uint64_t b) {
  return core::checkedMemoryBytesAdd(a, b, "streaming migration bytes");
}
[[nodiscard]] std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
  return core::checkedMemoryBytesMultiply(a, b, "streaming migration bytes");
}
[[nodiscard]] std::size_t narrow(std::uint64_t value) {
  return core::checkedIntegralNarrow<std::size_t>(value, "streaming migration size");
}

template <typename Operation>
void voteLocal(const parallel::MpiContext& mpi, std::string_view phase, const Operation& operation) {
  std::exception_ptr failure;
  try {
    operation();
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, phase);
}

[[nodiscard]] core::MemoryReservation reserveBytes(
    core::MemoryGovernor* governor, core::MemoryClass memory_class, std::uint64_t bytes, std::string_view owner) {
  core::MemoryReservation lease;
  if (governor != nullptr && bytes != 0U) {
    lease = governor->reserve(memory_class, bytes, owner);
    lease.commit();
  }
  return lease;
}

void exchangeControlLanes(const parallel::MpiContext& mpi, std::span<const std::uint64_t> send,
                          std::span<std::uint64_t> recv) {
#if COSMOSIM_ENABLE_MPI
  if (MPI_Alltoall(send.data(), static_cast<int>(k_control_lanes), MPI_UINT64_T, recv.data(),
                   static_cast<int>(k_control_lanes), MPI_UINT64_T, MPI_COMM_WORLD) != MPI_SUCCESS) {
    throw parallel::MpiCommunicatorFault("streaming migration control MPI_Alltoall failed");
  }
  (void)mpi;
#else
  (void)mpi;
  (void)send;
  (void)recv;
  throw std::runtime_error("streaming migration requires an MPI-enabled build");
#endif
}

void putU64(std::vector<std::uint8_t>& out, std::uint64_t value) {
  for (unsigned shift = 0U; shift < 64U; shift += 8U) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
  }
}
[[nodiscard]] std::uint64_t getU64(std::span<const std::uint8_t> in, std::size_t word) {
  std::uint64_t value = 0U;
  for (unsigned byte = 0U; byte < 8U; ++byte) {
    value |= static_cast<std::uint64_t>(in[word * 8U + byte]) << (8U * byte);
  }
  return value;
}

[[nodiscard]] std::uint64_t capacityOf(const std::vector<std::vector<std::uint8_t>>& payloads) {
  std::uint64_t total = 0U;
  for (const auto& payload : payloads) total = add(total, payload.capacity());
  return total;
}

// Matched bounded rounds: each rank emits at most one fragment per peer into
// its preallocated buffer, then consumes what it received. Both sides vote
// before the next collective.
template <typename Pending, typename Emit, typename Accept>
void runFramedRounds(const parallel::MpiContext& mpi, std::string_view phase,
                     std::vector<std::vector<std::uint8_t>>& send_payloads, const Pending& pending,
                     const Emit& emit, const Accept& accept, MigrationExchangeStats& stats) {
  const std::size_t rank_count = send_payloads.size();
  while (true) {
    bool local_pending = false;
    for (std::size_t peer = 0U; peer < rank_count; ++peer) local_pending = local_pending || pending(peer);
    if (mpi.allreduceMaxUint64(local_pending ? 1U : 0U) == 0U) break;
    voteLocal(mpi, phase, [&]() {
      for (std::size_t peer = 0U; peer < rank_count; ++peer) {
        send_payloads[peer].clear();
        if (!pending(peer)) continue;
        emit(peer, send_payloads[peer]);
        stats.wire_bytes_sent = add(stats.wire_bytes_sent, send_payloads[peer].size());
      }
      parallel::internal::injectMpiTestFault(mpi, "migration_stream_send");
      if (stats.physical_exchange_rounds != 0U) parallel::internal::injectMpiTestFault(mpi, "migration_stream_midstream");
      stats.packet_send_capacity_bytes = std::max(stats.packet_send_capacity_bytes, capacityOf(send_payloads));
    });
    const auto received = parallel::exchangeBoundedAlltoallBytes(mpi, send_payloads);
    voteLocal(mpi, phase, [&]() {
      stats.packet_receive_capacity_bytes = std::max(stats.packet_receive_capacity_bytes, capacityOf(received));
      ++stats.physical_exchange_rounds;
      for (std::size_t peer = 0U; peer < rank_count; ++peer) {
        if (received[peer].empty()) continue;
        stats.wire_bytes_received = add(stats.wire_bytes_received, received[peer].size());
        accept(peer, std::span<const std::uint8_t>(received[peer]));
      }
      parallel::internal::injectMpiTestFault(mpi, "migration_stream_receive");
    });
  }
}

struct PatchSendPeer {
  std::vector<wire::AmrPatchStateWireSource> sources;
  std::size_t next = 0U;
  std::uint64_t offset = 0U;
  wire::RecordWireDigest digest{};
};

struct PatchReceivePeer {
  std::size_t first_slot = 0U;
  std::size_t slot_count = 0U;
  std::size_t next = 0U;
  std::uint64_t offset = 0U;
  std::uint64_t declared_digest = 0U;
  std::uint64_t running_digest = wire::k_fnv1a64_offset_basis;
  bool active = false;
  std::unique_ptr<wire::AmrPatchStreamDecoder> decoder;
};

struct ParticleSendPeer {
  std::vector<std::uint32_t> indices;
  std::size_t next = 0U;
  std::uint64_t offset = 0U;
  wire::RecordWireDigest digest{};
  std::optional<core::ParticleMigrationRecord> record;
};

}  // namespace

StreamingMigrationResult streamMagnetizedMigration(
    const StreamingMigrationRequest& request,
    std::vector<core::TimeBinSchedulerIdentityRecord>& gas_scheduler_records,
    std::vector<core::TimeBinSchedulerIdentityRecord>& particle_scheduler_records) {
  const parallel::MpiContext& mpi = request.mpi_context;
  const core::SimulationState& source = request.source_state;
  core::SimulationState& candidate = request.candidate;
  StreamingMigrationResult result;

  const std::size_t rank_count = static_cast<std::size_t>(std::max(mpi.worldSize(), 0));
  const std::uint32_t self = static_cast<std::uint32_t>(request.world_rank);
  const std::size_t composition_width =
      source.gas_composition.enabled() ? source.gas_composition.packedRowWidth() : 0U;

  // ---- local outbound description, admitted before it is allocated --------
  std::uint64_t admitted = 0U;
  std::uint64_t cap_left = 0U;
  const auto requireWithinCap = [&](std::uint64_t bytes, std::string_view what) {
    const std::uint64_t total = add(add(request.live_communication_bytes, admitted), bytes);
    if (total > request.communication_cap_bytes) {
      throw core::MemoryAdmissionError(
          "migration " + std::string(what) + " exhausts the MHD communication cap: " + std::to_string(total) +
          " > " + std::to_string(request.communication_cap_bytes) + " bytes");
    }
  };

  std::vector<std::uint64_t> control_send;
  std::vector<std::uint64_t> control_recv;
  std::vector<PatchSendPeer> patch_send;
  std::vector<ParticleSendPeer> particle_send;
  std::vector<std::vector<std::uint8_t>> manifest_send;
  core::MemoryReservation control_lease;
  voteLocal(mpi, "streaming migration outbound description", [&]() {
    parallel::internal::injectMpiTestFault(mpi, "migration_control_local_sizing");
    if (rank_count < 2U || request.world_rank < 0 || static_cast<std::size_t>(request.world_rank) >= rank_count ||
        request.outbound_particle_indices.size() != request.outbound_particle_targets.size() ||
        request.outbound_patch_indices.size() != request.outbound_patch_targets.size()) {
      throw std::invalid_argument("streaming migration: invalid request extents");
    }
    const std::uint64_t outbound_patches = request.outbound_patch_indices.size();
    const std::uint64_t outbound_particles = request.outbound_particle_indices.size();
    std::uint64_t bytes = mul(rank_count,
        2U * k_control_lanes * sizeof(std::uint64_t) + sizeof(PatchSendPeer) + sizeof(ParticleSendPeer) +
        sizeof(PatchReceivePeer) + 4U * sizeof(std::vector<std::uint8_t>) + 256U);
    bytes = add(bytes, mul(outbound_patches,
        sizeof(wire::AmrPatchStateWireSource) + k_manifest_words * sizeof(std::uint64_t)));
    bytes = add(bytes, mul(outbound_particles, sizeof(std::uint32_t)));
    requireWithinCap(bytes, "outbound description");
    control_lease = reserveBytes(request.governor, core::MemoryClass::kCommunication, bytes,
                                 "parallel.migration.stream_control");
    admitted = add(admitted, bytes);

    if (!source.patches.isConsistent()) {
      throw std::runtime_error("streaming migration: PatchSoa is inconsistent");
    }
    source.requireGasCellIdentityMapCoversDenseRows("streamMagnetizedMigration");
    control_send.assign(rank_count * k_control_lanes, 0U);
    control_recv.assign(rank_count * k_control_lanes, 0U);
    patch_send.resize(rank_count);
    particle_send.resize(rank_count);
    manifest_send.resize(rank_count);

    std::vector<std::uint64_t> per_peer(rank_count, 0U);
    const auto countTargets = [&](std::span<const std::uint32_t> targets) {
      std::fill(per_peer.begin(), per_peer.end(), 0U);
      for (const std::uint32_t target : targets) {
        if (target >= rank_count || target == self) {
          throw std::invalid_argument("streaming migration: outbound target is not a peer rank");
        }
        ++per_peer[target];
      }
    };
    countTargets(request.outbound_patch_targets);
    for (std::size_t peer = 0U; peer < rank_count; ++peer) patch_send[peer].sources.reserve(narrow(per_peer[peer]));
    countTargets(request.outbound_particle_targets);
    for (std::size_t peer = 0U; peer < rank_count; ++peer) particle_send[peer].indices.reserve(narrow(per_peer[peer]));

    for (std::size_t i = 0U; i < request.outbound_patch_indices.size(); ++i) {
      const std::uint32_t target = request.outbound_patch_targets[i];
      patch_send[target].sources.emplace_back(
          source, request.source_gas_scheduler, request.outbound_patch_indices[i], target);
    }
    for (std::size_t i = 0U; i < request.outbound_particle_indices.size(); ++i) {
      const std::uint32_t target = request.outbound_particle_targets[i];
      const std::uint32_t index = request.outbound_particle_indices[i];
      particle_send[target].indices.push_back(index);
      std::uint64_t* const lanes = control_send.data() + target * k_control_lanes;
      lanes[0] += 1U;
      lanes[2] = std::max<std::uint64_t>(lanes[2], wire::estimateParticleMigrationWireUpperBoundBytes(source, index));
      lanes[3] = std::max<std::uint64_t>(
          lanes[3], wire::estimateParticleMigrationDynamicHeapUpperBoundBytes(source, index));
    }
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      std::uint64_t* const lanes = control_send.data() + peer * k_control_lanes;
      lanes[1] = patch_send[peer].sources.size();
      manifest_send[peer].reserve(patch_send[peer].sources.size() * k_manifest_words * sizeof(std::uint64_t));
      for (const wire::AmrPatchStateWireSource& patch : patch_send[peer].sources) {
        const core::AmrPatchInboundShape shape = patch.shape();
        lanes[4] = add(lanes[4], shape.cell_count);
        auto& out = manifest_send[peer];
        putU64(out, shape.patch_id);
        putU64(out, shape.cell_count);
        putU64(out, static_cast<std::uint64_t>(static_cast<std::int64_t>(shape.level)));
        putU64(out, static_cast<std::uint64_t>(shape.cell_dims[0]) |
                        (static_cast<std::uint64_t>(shape.cell_dims[1]) << 16U) |
                        (static_cast<std::uint64_t>(shape.cell_dims[2]) << 32U));
        putU64(out, (shape.has_magnetic_faces ? 1U : 0U) | (shape.has_radiation ? 2U : 0U) |
                        (shape.has_species_remainder ? 4U : 0U));
        putU64(out, shape.explicit_sparse_rows);
        putU64(out, patch.bytes());
        putU64(out, peer);
      }
    }
  });
  exchangeControlLanes(mpi, control_send, control_recv);

  // ---- inbound manifest -----------------------------------------------------
  std::uint64_t inbound_patches = 0U;
  std::uint64_t inbound_particles = 0U;
  std::uint64_t inbound_cells = 0U;
  core::MemoryReservation manifest_lease;
  voteLocal(mpi, "streaming migration inbound manifest admission", [&]() {
    parallel::internal::injectMpiTestFault(mpi, "migration_control_after_exchange");
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      const std::uint64_t* const lanes = control_recv.data() + peer * k_control_lanes;
      inbound_particles = add(inbound_particles, lanes[0]);
      inbound_patches = add(inbound_patches, lanes[1]);
      inbound_cells = add(inbound_cells, lanes[4]);
    }
    const std::uint64_t bytes = mul(inbound_patches,
        k_manifest_words * sizeof(std::uint64_t) + sizeof(core::AmrPatchInboundShape) + sizeof(std::uint64_t) +
        sizeof(std::size_t));
    requireWithinCap(bytes, "inbound manifest");
    manifest_lease = reserveBytes(request.governor, core::MemoryClass::kCommunication, bytes,
                                  "parallel.migration.stream_manifest");
    admitted = add(admitted, bytes);
  });
  auto manifest_recv = parallel::exchangeBoundedAlltoallBytes(mpi, manifest_send);

  std::vector<core::AmrPatchInboundShape> shapes;
  std::vector<std::uint64_t> shape_wire_bytes;
  std::vector<std::size_t> scheduler_offset;
  std::vector<PatchReceivePeer> patch_receive;
  voteLocal(mpi, "streaming migration inbound manifest", [&]() {
    shapes.reserve(narrow(inbound_patches));
    shape_wire_bytes.reserve(narrow(inbound_patches));
    scheduler_offset.reserve(narrow(inbound_patches));
    patch_receive.resize(rank_count);
    std::uint64_t cells = 0U;
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      const std::uint64_t count = control_recv[peer * k_control_lanes + 1U];
      const std::span<const std::uint8_t> payload(manifest_recv[peer]);
      if (payload.size() != mul(count, k_manifest_words * sizeof(std::uint64_t))) {
        throw std::runtime_error("streaming migration: patch manifest length disagrees with its count");
      }
      patch_receive[peer].first_slot = shapes.size();
      patch_receive[peer].slot_count = narrow(count);
      for (std::size_t i = 0U; i < narrow(count); ++i) {
        const std::size_t base = i * k_manifest_words;
        core::AmrPatchInboundShape shape;
        shape.patch_id = getU64(payload, base);
        shape.cell_count = core::checkedIntegralNarrow<std::uint32_t>(getU64(payload, base + 1U), "patch cells");
        shape.level = core::checkedIntegralNarrow<std::int32_t>(
            static_cast<std::int64_t>(getU64(payload, base + 2U)), "patch level");
        const std::uint64_t dims = getU64(payload, base + 3U);
        shape.cell_dims = {static_cast<std::uint16_t>(dims & 0xffffU),
                           static_cast<std::uint16_t>((dims >> 16U) & 0xffffU),
                           static_cast<std::uint16_t>((dims >> 32U) & 0xffffU)};
        const std::uint64_t flags = getU64(payload, base + 4U);
        shape.has_magnetic_faces = (flags & 1U) != 0U;
        shape.has_radiation = (flags & 2U) != 0U;
        shape.has_species_remainder = (flags & 4U) != 0U;
        shape.explicit_sparse_rows =
            core::checkedIntegralNarrow<std::uint32_t>(getU64(payload, base + 5U), "patch sparse rows");
        const std::uint64_t bytes = getU64(payload, base + 6U);
        const std::uint64_t dims_product = static_cast<std::uint64_t>(shape.cell_dims[0]) *
            shape.cell_dims[1] * shape.cell_dims[2];
        if (getU64(payload, base + 7U) != self || flags > 7U || (shape.has_species_remainder && !shape.has_radiation) || bytes == 0U || shape.cell_count == 0U ||
            ((shape.has_magnetic_faces || shape.has_radiation || dims_product != 0U) &&
             dims_product != shape.cell_count)) {
          throw std::runtime_error("streaming migration: invalid patch manifest entry");
        }
        scheduler_offset.push_back(narrow(cells));
        cells = add(cells, shape.cell_count);
        shapes.push_back(shape);
        shape_wire_bytes.push_back(bytes);
      }
    }
    if (shapes.size() != inbound_patches || cells != inbound_cells) {
      throw std::runtime_error("streaming migration: patch manifest does not match the announced totals");
    }
    manifest_recv.clear();
    manifest_recv.shrink_to_fit();
    manifest_send.clear();
    manifest_send.shrink_to_fit();
  });

  // ---- one cap ledger for the stream buffers --------------------------------
  std::uint64_t particle_record_bytes = sizeof(core::ParticleMigrationRecord);
  std::uint64_t outbound_record_bytes = sizeof(core::ParticleMigrationRecord);
  std::uint64_t staging = 0U;
  voteLocal(mpi, "streaming migration staging sizing", [&]() {
    std::uint64_t inbound_heap = 0U;
    std::uint64_t outbound_heap = 0U;
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      inbound_heap = std::max(inbound_heap, control_recv[peer * k_control_lanes + 3U]);
      outbound_heap = std::max(outbound_heap, control_send[peer * k_control_lanes + 3U]);
    }
    particle_record_bytes = add(particle_record_bytes, inbound_heap);
    outbound_record_bytes = add(outbound_record_bytes, outbound_heap);
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      if (!particle_send[peer].indices.empty()) staging = add(staging, outbound_record_bytes);
      if (control_recv[peer * k_control_lanes] != 0U) {
        staging = add(staging, control_recv[peer * k_control_lanes + 2U]);
      }
      if (patch_receive[peer].slot_count != 0U) {
        staging = add(staging, wire::AmrPatchStreamDecoder::stagingBytes(composition_width) + 128U +
                                   sizeof(wire::AmrPatchStreamDecoder));
      }
    }
    if (inbound_particles != 0U) staging = add(staging, particle_record_bytes);  // decode
    const std::uint64_t floor_bytes = add(staging, inbound_particles != 0U ? particle_record_bytes : 0U);
    requireWithinCap(floor_bytes, "stream staging and one particle record");
    cap_left = request.communication_cap_bytes - add(add(request.live_communication_bytes, admitted), floor_bytes);
  });
  // Send and receive packets plus the transport's internal round copies: four
  // times the aggregate round size. One eighth of the remaining credit, the
  // same value on every rank.
  const std::uint64_t round_bytes = mpi.allreduceMinUint64(
      std::min<std::uint64_t>(cap_left / 8U, parallel::mpiTransportRoundLimitBytes()));
  wire::PacketCapacityPlan packet{};
  std::uint64_t batch_capacity = 0U;
  std::vector<std::vector<std::uint8_t>> send_payloads;
  core::MemoryReservation stream_lease;
  voteLocal(mpi, "streaming migration wire admission", [&]() {
    packet = wire::planPacketCapacity(narrow(round_bytes), rank_count);
    std::uint64_t bytes = add(mul(4U, packet.aggregate_packet_bytes), staging);
    requireWithinCap(bytes, "stream wire");
    if (inbound_particles != 0U) {
      const std::uint64_t credit =
          request.communication_cap_bytes - add(add(request.live_communication_bytes, admitted), bytes);
      const std::uint64_t budget = std::min(credit, request.communication_cap_bytes / 4U);
      batch_capacity = std::min<std::uint64_t>(
          inbound_particles, std::max<std::uint64_t>(1U, budget / particle_record_bytes));
      bytes = add(bytes, mul(batch_capacity, particle_record_bytes));
      requireWithinCap(bytes, "particle batch");
    }
    stream_lease = reserveBytes(request.governor, core::MemoryClass::kCommunication, bytes,
                                "parallel.migration.stream_buffers");
    admitted = add(admitted, bytes);
    send_payloads.resize(rank_count);
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      if (!patch_send[peer].sources.empty() || !particle_send[peer].indices.empty()) {
        send_payloads[peer].reserve(packet.per_peer_packet_bytes);
      }
    }
  });
  result.communication_admitted_bytes = admitted;
  result.round_bytes = round_bytes;
  result.particle_batch_capacity = batch_capacity;

  // ---- candidate lanes -------------------------------------------------------
  core::AmrPatchMigrationCommit removal;
  std::vector<core::GasCellSchedulerMigrationRecord> inbound_gas_schedulers;
  std::optional<core::AmrPatchMigrationBuilder> builder;
  const bool patch_change = !request.outbound_patch_indices.empty() || inbound_patches != 0U;
  voteLocal(mpi, "streaming migration candidate admission", [&]() {
    parallel::internal::injectMpiTestFault(mpi, "migration_candidate_build");
    removal.world_rank = request.world_rank;
    removal.magnetic_identity = request.magnetic_identity;
    std::uint64_t bytes = add(request.baseline_bytes,
        core::AmrPatchMigrationBuilder::estimateCandidateBytes(candidate, removal, shapes));
    const std::uint64_t final_particles = add(candidate.particles.size(), inbound_particles);
    std::uint64_t module_bytes = 0U;
    for (const core::ModuleSidecarBlock* block : candidate.sidecars.blocksSortedByName()) {
      module_bytes = add(module_bytes, add(block->payload.size(),
                                           mul(block->particle_id_by_row.size(), 3U * sizeof(std::uint64_t))));
    }
    bytes = add(bytes, mul(final_particles, k_particle_row_bytes));
    // The builder's departing-particle list and its copy in `removal`.
    bytes = add(bytes, mul(request.outbound_particle_indices.size(), 2U * sizeof(std::uint32_t)));
    bytes = add(bytes, add(mul(module_bytes, 2U),
                           mul(inbound_particles, particle_record_bytes - sizeof(core::ParticleMigrationRecord))));
    bytes = add(bytes, mul(add(candidate.cells.size(), inbound_cells),
                           2U * sizeof(core::TimeBinSchedulerIdentityRecord)));
    bytes = add(bytes, mul(inbound_cells, sizeof(core::GasCellSchedulerMigrationRecord)));
    bytes = add(bytes, mul(final_particles,
                           sizeof(core::TimeBinSchedulerIdentityRecord) + sizeof(std::uint64_t)));
    result.candidate_reservation = reserveBytes(request.governor, core::MemoryClass::kPhaseResident, bytes,
                                                "parallel.migration.streaming_candidate");
    result.candidate_admitted_bytes = bytes;
    removal.outbound_local_patch_indices.assign(
        request.outbound_patch_indices.begin(), request.outbound_patch_indices.end());
    removal.departing_particle_indices.assign(
        request.outbound_particle_indices.begin(), request.outbound_particle_indices.end());
    inbound_gas_schedulers.resize(narrow(inbound_cells));
    gas_scheduler_records.reserve(core::checkedSizeAdd(
        gas_scheduler_records.size(), narrow(inbound_cells), "streaming migration gas scheduler records"));
    if (patch_change) builder.emplace(candidate, removal, shapes);
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      if (patch_receive[peer].slot_count != 0U) {
        patch_receive[peer].decoder = std::make_unique<wire::AmrPatchStreamDecoder>(composition_width);
      }
    }
  });

  // ---- patches: state ranges -> wire -> candidate lanes ----------------------
  runFramedRounds(
      mpi, "streaming migration patch exchange", send_payloads,
      [&](std::size_t peer) { return patch_send[peer].next < patch_send[peer].sources.size(); },
      [&](std::size_t peer, std::vector<std::uint8_t>& buffer) {
        PatchSendPeer& cursor = patch_send[peer];
        const wire::AmrPatchStateWireSource& patch = cursor.sources[cursor.next];
        if (cursor.offset == 0U) cursor.digest = patch.digest();
        const std::uint64_t remaining = cursor.digest.bytes - cursor.offset;
        const std::size_t bytes = narrow(std::min<std::uint64_t>(remaining, packet.fragment_payload_bytes));
        const std::span<std::uint8_t> payload = wire::prepareFragment(
            buffer, cursor.next, cursor.digest.bytes, cursor.offset, cursor.digest.fnv1a64, bytes);
        patch.encodeRange(cursor.offset, payload);
        cursor.offset += bytes;
        if (cursor.offset == cursor.digest.bytes) {
          ++cursor.next;
          cursor.offset = 0U;
        }
      },
      [&](std::size_t peer, std::span<const std::uint8_t> payload) {
        PatchReceivePeer& cursor = patch_receive[peer];
        const wire::FragmentView fragment = wire::decodeFragment(payload);
        if (cursor.next >= cursor.slot_count) {
          throw std::runtime_error("streaming migration: more patch records than announced");
        }
        const std::size_t slot = cursor.first_slot + cursor.next;
        const std::uint64_t total = shape_wire_bytes[slot];
        if (fragment.record_sequence != cursor.next || fragment.record_total_bytes != total) {
          throw std::runtime_error("streaming migration: patch fragment sequence or extent mismatch");
        }
        if (!cursor.active) {
          if (fragment.fragment_offset != 0U) {
            throw std::runtime_error("streaming migration: patch record does not start at offset zero");
          }
          cursor.decoder->begin(
              *builder, slot, shapes[slot], total,
              std::span<core::GasCellSchedulerMigrationRecord>(inbound_gas_schedulers)
                  .subspan(scheduler_offset[slot], shapes[slot].cell_count));
          cursor.declared_digest = fragment.record_digest;
          cursor.running_digest = wire::k_fnv1a64_offset_basis;
          cursor.offset = 0U;
          cursor.active = true;
        } else if (fragment.record_digest != cursor.declared_digest ||
                   fragment.fragment_offset != cursor.offset) {
          throw std::runtime_error("streaming migration: patch fragment gap, duplicate or foreign record");
        }
        if (fragment.payload.empty() || fragment.payload.size() > total - cursor.offset) {
          throw std::runtime_error("streaming migration: patch fragment exceeds its record");
        }
        cursor.running_digest = wire::fnv1a64(fragment.payload, cursor.running_digest);
        cursor.decoder->feed(fragment.payload);
        cursor.offset += fragment.payload.size();
        if (cursor.offset == total) {
          if (cursor.running_digest != cursor.declared_digest) {
            throw std::runtime_error("streaming migration: patch record digest mismatch");
          }
          cursor.decoder->finish();
          cursor.active = false;
          ++cursor.next;
        }
      },
      result.patch_stats);

  voteLocal(mpi, "streaming migration patch candidate", [&]() {
    for (const PatchReceivePeer& cursor : patch_receive) {
      if (cursor.active || cursor.next != cursor.slot_count) {
        throw std::runtime_error("streaming migration: announced patch records did not all arrive");
      }
    }
    if (builder) builder->publish();
    builder.reset();
    for (const core::GasCellSchedulerMigrationRecord& record : inbound_gas_schedulers) {
      gas_scheduler_records.push_back(core::TimeBinSchedulerIdentityRecord{
          .element_id = record.gas_cell_id,
          .bin_index = record.bin_index,
          .next_activation_tick = record.next_activation_tick,
          .pending_bin_index = record.pending_bin_index,
      });
    }
    inbound_gas_schedulers.clear();
    inbound_gas_schedulers.shrink_to_fit();
  });

  // ---- particles: one packed record per peer out, bounded batches in --------
  std::vector<wire::InboundRecordAssembler> assembly;
  std::vector<core::ParticleMigrationRecord> batch;
  std::uint64_t received_particles = 0U;
  bool outbound_applied = false;
  // The softening expectation of the pre-transaction candidate, held constant
  // over every batch.
  const bool softening_expected = !candidate.particle_sidecar.gravity_softening_comoving.empty() ||
      !candidate.particle_sidecar.has_gravity_softening_override.empty();
  const bool particle_change = !request.outbound_particle_indices.empty() || inbound_particles != 0U;
  const auto applyBatch = [&](bool final_batch) {
    core::ParticleMigrationCommit commit;
    commit.world_rank = request.world_rank;
    if (!outbound_applied) {
      commit.outbound_local_indices.assign(
          request.outbound_particle_indices.begin(), request.outbound_particle_indices.end());
    }
    commit.inbound_records = std::move(batch);
    commit.preserve_gas_cell_state = true;
    commit.destination_softening_expectation = softening_expected;
    commit.advance_particle_generations = final_batch;
    candidate.commitParticleMigration(commit);
    outbound_applied = true;
    ++result.particle_commit_batches;
    batch = std::move(commit.inbound_records);  // reuse the admitted capacity
    batch.clear();
  };
  core::MemoryReservation source_index_lease;
  std::optional<core::ParticleMigrationSource> particle_source;
  voteLocal(mpi, "streaming migration particle preparation", [&]() {
    if (!request.outbound_particle_indices.empty()) {
      const std::uint64_t index_bytes = core::ParticleMigrationSource::indexBytes(source);
      requireWithinCap(index_bytes, "particle source index");
      source_index_lease = reserveBytes(request.governor, core::MemoryClass::kCommunication, index_bytes,
                                        "parallel.migration.stream_particle_index");
      admitted = add(admitted, index_bytes);
      result.communication_admitted_bytes = admitted;
      particle_source.emplace(source, request.source_scheduler);
    }
    assembly.reserve(rank_count);
    for (std::size_t peer = 0U; peer < rank_count; ++peer) {
      assembly.emplace_back(control_recv[peer * k_control_lanes], control_recv[peer * k_control_lanes + 2U]);
    }
    batch.reserve(narrow(batch_capacity));
    particle_scheduler_records.reserve(core::checkedSizeAdd(
        particle_scheduler_records.size(), narrow(inbound_particles), "streaming migration scheduler records"));
  });
  runFramedRounds(
      mpi, "streaming migration particle exchange", send_payloads,
      [&](std::size_t peer) { return particle_send[peer].next < particle_send[peer].indices.size(); },
      [&](std::size_t peer, std::vector<std::uint8_t>& buffer) {
        ParticleSendPeer& cursor = particle_send[peer];
        if (!cursor.record) {
          core::ParticleMigrationRecord packed = particle_source->record(cursor.indices[cursor.next]);
          packed.owning_rank = static_cast<std::uint32_t>(peer);  // gas cells travel only in the patch payload
          cursor.record = std::move(packed);
          cursor.digest = wire::digestParticleMigrationRecord(*cursor.record);
          if (cursor.digest.bytes == 0U || cursor.digest.bytes > control_send[peer * k_control_lanes + 2U]) {
            throw std::runtime_error("streaming migration: particle record exceeded its agreed extent");
          }
        }
        const std::uint64_t remaining = cursor.digest.bytes - cursor.offset;
        const std::size_t bytes = narrow(std::min<std::uint64_t>(remaining, packet.fragment_payload_bytes));
        const std::span<std::uint8_t> payload = wire::prepareFragment(
            buffer, cursor.next, cursor.digest.bytes, cursor.offset, cursor.digest.fnv1a64, bytes);
        wire::encodeParticleMigrationRecordRange(*cursor.record, cursor.offset, payload);
        cursor.offset += bytes;
        if (cursor.offset == cursor.digest.bytes) {
          ++cursor.next;
          cursor.offset = 0U;
          cursor.record.reset();
        }
      },
      [&](std::size_t peer, std::span<const std::uint8_t> payload) {
        wire::InboundRecordAssembler& records = assembly[peer];
        if (!records.accept(wire::decodeFragment(payload))) return;
        core::ParticleMigrationRecord record = wire::decodeParticleMigrationRecord(records.completedRecord());
        records.releaseCompleted();
        if (record.owning_rank != self) {
          throw std::runtime_error("streaming migration delivered a particle to the wrong destination rank");
        }
        if (!record.has_scheduler_fields) {
          throw std::runtime_error("runtime particle migration payload is missing scheduler authority");
        }
        particle_scheduler_records.push_back(core::TimeBinSchedulerIdentityRecord{
            .element_id = record.particle_id,
            .bin_index = record.scheduler_fields.bin_index,
            .next_activation_tick = record.scheduler_fields.next_activation_tick,
            .pending_bin_index = record.scheduler_fields.pending_bin_index,
        });
        batch.push_back(std::move(record));
        ++received_particles;
        if (batch.size() >= batch_capacity && received_particles < inbound_particles) applyBatch(false);
      },
      result.particle_stats);

  voteLocal(mpi, "streaming migration particle candidate", [&]() {
    for (const auto& records : assembly) records.requireComplete();
    if (received_particles != inbound_particles) {
      throw std::runtime_error("streaming migration: announced particle records did not all arrive");
    }
    if (particle_change) applyBatch(true);
  });

  const std::uint64_t retained = add(add(staging, mul(batch_capacity, particle_record_bytes)),
                                     add(add(control_lease.bytes(), manifest_lease.bytes()),
                                         source_index_lease.bytes()));
  result.particle_stats.record_assembly_capacity_bytes = staging;
  result.patch_stats.record_assembly_capacity_bytes = staging;
  result.communication_high_water_bytes = add(retained, mul(2U, std::max(
      add(result.patch_stats.packet_send_capacity_bytes, result.patch_stats.packet_receive_capacity_bytes),
      add(result.particle_stats.packet_send_capacity_bytes, result.particle_stats.packet_receive_capacity_bytes))));
  result.patch_stats.communication_high_water_bytes = result.communication_high_water_bytes;
  result.particle_stats.communication_high_water_bytes = result.communication_high_water_bytes;
  result.inbound_particle_count = inbound_particles;
  result.inbound_patch_count = inbound_patches;
  return result;
}

}  // namespace cosmosim::workflows::internal
