#pragma once

#include "cosmosim/core/amr_patch_migration_builder.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cosmosim::workflows::internal {

// Traffic and retained-capacity counters of one migration exchange.
struct MigrationExchangeStats {
  std::uint64_t packet_send_capacity_bytes = 0U;
  std::uint64_t packet_receive_capacity_bytes = 0U;
  std::uint64_t record_assembly_capacity_bytes = 0U;
  std::uint64_t communication_high_water_bytes = 0U;
  std::uint64_t wire_bytes_sent = 0U;
  std::uint64_t wire_bytes_received = 0U;
  std::uint64_t physical_exchange_rounds = 0U;
};

// Pass 20B (R20-06 / M16-02/03, M07-01/02, MP03/06): the magnetized migration
// transport. Outbound patches and particles are produced directly from the
// unchanged source state (checked byte ranges); inbound patches are decoded
// incrementally into the preallocated candidate lanes of
// core::AmrPatchMigrationBuilder, and inbound particles are applied in bounded
// batches. No native record population, encoded image or full receive buffer
// exists. The candidate is private: any failure leaves the source untouched.
struct StreamingMigrationRequest {
  const core::SimulationState& source_state;
  const core::HierarchicalTimeBinScheduler& source_scheduler;
  const core::HierarchicalTimeBinScheduler& source_gas_scheduler;
  core::SimulationState& candidate;
  int world_rank = 0;
  // Sorted local rows and their parallel destination ranks (never the local
  // rank).
  std::span<const std::uint32_t> outbound_particle_indices{};
  std::span<const std::uint32_t> outbound_particle_targets{};
  std::span<const std::uint32_t> outbound_patch_indices{};
  std::span<const std::uint32_t> outbound_patch_targets{};
  const core::AmrMagneticMigrationIdentity& magnetic_identity;
  // The one configured MHD communication cap and the communication bytes the
  // caller already holds live against it.
  std::uint64_t communication_cap_bytes = 0U;
  std::uint64_t live_communication_bytes = 0U;
  // State + scheduler capacity before the transaction (bounds the coexisting
  // candidate rebuild).
  std::uint64_t baseline_bytes = 0U;
  core::MemoryGovernor* governor = nullptr;
  const parallel::MpiContext& mpi_context;
};

struct StreamingMigrationResult {
  MigrationExchangeStats patch_stats{};
  MigrationExchangeStats particle_stats{};
  std::uint64_t inbound_particle_count = 0U;
  std::uint64_t inbound_patch_count = 0U;
  std::uint64_t communication_admitted_bytes = 0U;
  std::uint64_t communication_high_water_bytes = 0U;
  std::uint64_t round_bytes = 0U;
  std::uint64_t particle_batch_capacity = 0U;
  std::uint64_t particle_commit_batches = 0U;
  std::uint64_t candidate_admitted_bytes = 0U;
  // kPhaseResident lease of the candidate rebuild; the caller publishes the
  // accepted baseline from it (or lets it release on rejection).
  core::MemoryReservation candidate_reservation;
};

// Collective. Scheduler identity records of kept elements go in; the records
// of inbound elements are appended (the caller rebuilds both schedulers).
[[nodiscard]] StreamingMigrationResult streamMagnetizedMigration(
    const StreamingMigrationRequest& request,
    std::vector<core::TimeBinSchedulerIdentityRecord>& gas_scheduler_records,
    std::vector<core::TimeBinSchedulerIdentityRecord>& particle_scheduler_records);

}  // namespace cosmosim::workflows::internal
