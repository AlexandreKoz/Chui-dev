#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/io/ic_reader.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "io/internal/ic_record_codec.hpp"

namespace cosmosim::io::distributed_audit_internal {

struct CompensatedMassAccumulator {
  double sum = 0.0;
  double correction = 0.0;

  void add(double value);
  [[nodiscard]] double value() const noexcept { return sum; }
};

struct SpeciesMassAuditResult {
  double source_mass = 0.0;
  double final_mass = 0.0;
  double absolute_delta = 0.0;
  double relative_delta = 0.0;
  double tolerance = 0.0;
  bool within_tolerance = false;
};

[[nodiscard]] SpeciesMassAuditResult evaluateSpeciesMassAudit(
    double source_mass,
    double final_mass,
    double relative_tolerance = 1.0e-12);

#if COSMOSIM_ENABLE_HDF5 && COSMOSIM_ENABLE_MPI

[[nodiscard]] int ownerForX(double x, double box_size, int world_size);

[[nodiscard]] std::uint64_t nestedByteCapacity(
    const std::vector<std::vector<std::uint8_t>>& buckets);

void validateChunkCoverage(
    const parallel::MpiContext& mpi_context,
    std::size_t file_index,
    std::size_t type_index,
    std::size_t start,
    std::size_t count,
    int reader_rank);

[[nodiscard]] std::uint64_t exactDistributedChunkReconciliation(
    const parallel::MpiContext& mpi_context,
    std::span<const internal::IcParticleRecord> source_records,
    std::span<const internal::IcParticleRecord> final_records,
    IcImportCounters& counters);

[[nodiscard]] std::uint64_t exactDistributedIdAudit(
    const parallel::MpiContext& mpi_context,
    std::span<const std::uint64_t> local_ids,
    std::size_t batch_count,
    const std::filesystem::path& scratch_root,
    IcImportCounters& counters);

void validateDistributedTotals(
    const parallel::MpiContext& mpi_context,
    const core::SimulationState& state,
    const IcManifest& manifest,
    const std::array<double, core::k_particle_species_count>& local_source_mass);

#endif

}  // namespace cosmosim::io::distributed_audit_internal
