#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_scheduler.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {

// Pass 18C2 (R18-05, M16-04): exact distributed proof that a candidate
// produced by a PURE migration (ownership relocation only: no regrid, no
// solver update) realises the accepted migration PLAN and preserves every
// authoritative bit of every relocated AND unchanged record.
//
// Independent oracle (not the migration wire encoder and not a digest):
// every rank walks its OWNED records of the BEFORE state and, for each, emits
// a canonical record (family, stable id, planned destination rank, body
// words) read directly from the canonical SoA lanes. Records whose planned
// destination is the local rank are compared locally; the others are streamed
// in bounded chunks to their planned destination through the governed
// streaming all-to-all (parallel::exchangeStreamingAlltoallBytes) under the
// caller's explicit communication cap. The destination compares each body
// word, as it arrives, against the canonical words of its own AFTER row with
// the same (family, id), without ever assembling a record. It rejects:
//   * a record addressed to another rank (wrong planned owner),
//   * a (family, id) absent from its owned AFTER rows (missing / wrong rank
//     with an unchanged global ID set),
//   * a second record for the same AFTER row (duplicate),
//   * a body word count or any body word that differs (changed field bit,
//     including an energy-preserving face-flux change),
//   * a stream that ends inside a record (short) or carries trailing bytes,
//   * any owned AFTER row that no record covered (extra / unplanned row).
// The verdict is agreed collectively (all ranks, including empty ones).
//
// Canonical body coverage (bit patterns, deterministic order):
//   particle:   position xyz, peculiar velocity xyz, mass, sfc key, species
//               tag, flags, last-drift time and scale factor, softening mask
//               and override value, particle-scheduler bin / next activation /
//               pending bin, star / black-hole / tracer sidecar rows (every
//               lane except the row-relative particle_index; host cells are
//               associated by stable gas_cell_id), and every particle-indexed
//               module sidecar row that exists for the particle (module name,
//               schema, stride, payload bytes).
//   gas cell:   centre xyz, mass, owning patch id (stable association),
//               parent particle id, cell velocity xyz, density, internal
//               energy, metal mass, identity-map parent and owning patch,
//               gas-scheduler bin / next activation / pending bin, and the
//               full composition row (every lane value and every metadata
//               lane) when the composition sidecar is enabled.
//               Pressure, temperature and sound speed are refreshed caches by
//               contract (GasCellSidecar) and are not compared.
//   AMR patch:  level, parent id, Morton key, cell count, origin, extent,
//               cell dimensions.
//   magnetic:   geometry generation, level, dimensions, origin, cell widths
//               and the complete x/y/z f64 integrated face lanes (checked
//               offsets/extents).
//   radiation:  geometry generation, level, dimensions, origin, widths and
//               the energy-density and x/y/z flux slices (checked extents).
// Row-relative indices (first_cell, patch_index, particle_index, flux and
// value offsets) and owner lanes are not body words: owners are proven
// against the plan, row indices are re-derived on each side.
//
// Provider identity (run-wide, every rank including empty and newly
// populated ones): the magnetic contract and coefficient-table SHA held by
// every rank with magnetic records before or after must be byte-identical
// across the run and equal to `agreed_magnetic_provider_sha256` when the
// caller supplies it; the radiation model identity (contract, spectral
// profile and definition SHA, group count) likewise.
//
// Memory: one lease (MemoryClass::kCommunication) is reserved BEFORE any
// proof buffer and destroyed AFTER all of them. It covers the destination-
// sorted record index (8 B per owned before-record), the after-row lookup
// (16 B per owned after-row), the coverage bitmaps, the per-peer send chunks
// and per-peer decoder state. These bytes are declared as coexisting storage
// to the transport, which enforces `communication_cap_bytes` over the whole
// live set (proof metadata + send chunks + its own count/layout/round
// storage). Decoder state per peer is O(1) (header carry + one row cursor).
struct MigrationProofPlan {
  // Planned destination rank per BEFORE particle row / patch row. Empty span:
  // every owned record is planned to stay on its current rank. Rows that are
  // not owned by this rank are ignored.
  std::span<const std::uint32_t> particle_destination;
  std::span<const std::uint32_t> patch_destination;
};

struct MigrationProofSchedulers {
  const core::HierarchicalTimeBinScheduler* before_particles = nullptr;
  const core::HierarchicalTimeBinScheduler* after_particles = nullptr;
  const core::HierarchicalTimeBinScheduler* before_gas = nullptr;
  const core::HierarchicalTimeBinScheduler* after_gas = nullptr;
};

struct MigrationProofOptions {
  // Explicit aggregate communication cap for the proof live set (0: governor
  // headroom only). Production passes the configured MHD per-rank cap.
  std::uint64_t communication_cap_bytes = 0U;
  // Non-empty: every magnetic holder must carry exactly this provider SHA.
  std::string_view agreed_magnetic_provider_sha256{};
  bool require_agreed_magnetic_provider = false;
};

struct PureMigrationProofReport {
  std::uint64_t global_particle_count = 0U;
  std::uint64_t global_gas_cell_count = 0U;
  std::uint64_t global_patch_count = 0U;
  std::uint64_t global_magnetic_patch_count = 0U;
  std::uint64_t global_radiation_patch_count = 0U;
  // Local evidence: records streamed to / compared from peers, the proof's
  // agreed chunk size and the lease held for the proof's own live set.
  std::uint64_t local_records_sent = 0U;
  std::uint64_t local_records_compared = 0U;
  std::uint64_t chunk_bytes = 0U;
  std::uint64_t proof_lease_bytes = 0U;
  std::uint64_t exchange_rounds = 0U;
};

[[nodiscard]] PureMigrationProofReport provePureMigrationExact(
    const core::SimulationState& before,
    const core::SimulationState& after,
    const MigrationProofPlan& plan,
    const MigrationProofSchedulers& schedulers,
    const MigrationProofOptions& options,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view caller);

// Compatibility entry (Pass 17A2 signature): identity plan (every owned
// record stays on its current rank), no scheduler comparison.
[[nodiscard]] PureMigrationProofReport provePureMigrationExact(
    const core::SimulationState& before,
    const core::SimulationState& after,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view caller);

}  // namespace cosmosim::workflows::internal
