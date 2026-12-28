#pragma once

// CHUI-EXT-PHYS-REF-v1 I05: inline read-only observable pipeline.
//   .param.txt [observables] -> ObservablesConfig (validated) ->
//   AnalysisRuntime::executeDiagnostics (cadence observables.interval_steps)
//   -> ObservablePipeline::execute(state) -> lightcone::LeafGeometry over the
//   populated patches + GasScienceAccessor -> line/SZ/DM kernels -> FITS
//   products and a provenance summary.
// Products (axis-aligned parallel sightlines, sightlines_per_side^2):
//   lyman_alpha_forest: channel-integrated flux image [pixel, sightline] +
//            ensemble mean flux / PDF / common-mean P_F(k) (A01-05/A01-06);
//   hi_cube: channel-averaged brightness-temperature cube, FITS axis order
//            [VRAD channel (fastest), x, y] so sightlines stream in order
//            (delta T_b observer frame in cosmological runs, T_b above zero
//            background otherwise);
//   sz_maps: Compton-y, tau_e, optically thin snapshot kSZ Delta T/T images;
//   dispersion_map: DM image (RM only when a magnetic sample is attached).
// The pipeline never mutates the state; any unavailable input refuses with
// the provider reason (no zero substitution).
//
// Distributed rays (D1, EXP-S03-a): each rank traces its owned leaves and
// samples the gas on them; the root orders one bounded batch of sightlines at
// a time, checks that the segments tile each ray (no overlap, no gap) and runs
// the unchanged line/SZ/DM kernels. Only the root writes and publishes files.
// With MPI, execute() and publishStaged() are COLLECTIVE: every rank calls
// them in the same order, and a failure on one rank is raised on all.
//
// Corrective pass 04:
//  * A01-02 memory: every population-scale buffer is planned with checked
//    arithmetic (planObservableMemory) and admitted through the process
//    MemoryGovernor BEFORE allocation. Sightlines are processed in row
//    batches and FITS products are STREAMED (FitsStreamWriter); the HI cube
//    is never resident. The interferometer pulls its sky from the staged
//    cube in fixed component batches and emits (time, channel-batch)
//    visibility records. Memory pressure only reduces the row and channel
//    batch sizes, which do not change any value; the component batch is a
//    fixed constant (deterministic summation order).
//  * A01-03: multichannel OSKAR export is frequency resolved (one sky model
//    per channel); the first-channel flat-spectrum export is refused.
//  * A02-05 / A04-06: products are written to a per-epoch STAGING directory
//    and published only after the analysis runtime knows the global step was
//    accepted: one atomic rename into an immutable generation directory
//    <stem>_epoch_step<N>_gen<G>, then an atomically replaced manifest
//    (chui_observables_manifest_v2) naming the generation, members and the
//    accepted-state provenance. A family is complete iff the manifest
//    references it; startup removes stale staging and orphan generations.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/observables/line_transfer.hpp"

namespace cosmosim::parallel {
class MpiContext;
}

namespace cosmosim::observables {

struct ObservablePipelineReport {
  std::uint64_t step = 0;
  std::uint64_t sightlines = 0;
  std::uint64_t segments = 0;
  std::uint64_t admitted_peak_bytes = 0;
  std::uint64_t rows_per_batch = 0;
  std::uint64_t visibility_channel_batch = 0;
  std::string staging_directory;
  std::vector<std::string> written_files;  // staged paths (published names after publication)
};

// Deterministic memory plan of one pipeline epoch (checked arithmetic).
struct ObservableMemoryPlan {
  std::uint64_t sightlines_per_side = 0;
  std::uint64_t max_segments_per_sightline = 0;
  std::uint64_t rows_per_batch = 0;            // sightline rows (of n sightlines) per batch
  std::uint64_t visibility_channel_batch = 0;  // channels per visibility record
  std::uint64_t sky_component_batch = 0;       // fixed (deterministic order)
  std::uint64_t oskar_channel_batch = 0;       // simultaneously open per-channel sky files
  std::uint64_t ray_batch = 0;                 // sightlines exchanged per gather (1 on a single rank)
  std::uint64_t sightline_bytes = 0;           // segment storage of one sightline plus the ray batch samples
  std::uint64_t row_batch_bytes = 0;           // streamed product buffers of one row batch
  std::uint64_t forest_power_bytes = 0;        // pass-2 read-back of one sightline + FFT
  std::uint64_t instrument_bytes = 0;          // visibility batch + sky batch (or OSKAR batch)
  std::uint64_t estimator_bytes = 0;           // persistent forest ensemble estimator
  std::uint64_t resident_bytes = 0;            // geometry + providers + accessor (all phases)
  std::uint64_t peak_bytes = 0;
};

inline constexpr std::uint64_t k_observable_sky_component_batch = 4096U;
inline constexpr std::uint64_t k_observable_oskar_open_file_bytes = 65536U;

// Largest batches whose peak fits `budget_bytes` (UINT64_MAX = unlimited).
// Throws core::MemoryAdmissionError-compatible std::runtime_error when even
// one sightline row / one channel does not fit; std::overflow_error on
// arithmetic overflow. Never reduces resolution or channel count.
// Continuation (A04-04): `resident_bytes` are the epoch-long owners that
// coexist with every phase (LeafGeometry construction peak, loaded provider
// data such as the station layout, the science accessor volume lane); they
// are added to each phase. The forest phase counts the read-back flux, the
// FFT lane, result copies and the persistent ensemble estimator.
[[nodiscard]] ObservableMemoryPlan planObservableMemory(const core::SimulationConfig& config,
                                                        std::uint64_t max_segments_per_sightline,
                                                        std::uint64_t station_count, std::uint64_t budget_bytes,
                                                        std::uint64_t resident_bytes = 0U, int world_size = 1);

// Continuation (A04-05): checked UPPER BOUND of the on-disk bytes of one epoch
// for the actual station count and channel batching: FITS headers + padded
// data units, the native visibility header (per-station Jones lines) and
// every (time, channel batch) record including its per-baseline metadata,
// the per-channel OSKAR sky/text products (<= 200 B per component line),
// summary and manifest. Enforced against observables.max_product_mib before
// any product is written; the staged bytes are verified again before
// publication.
[[nodiscard]] std::uint64_t estimateObservableDiskBytes(const core::SimulationConfig& config,
                                                        std::uint64_t station_count,
                                                        std::uint64_t channel_batch);

class ObservablePipeline {
 public:
  // `mpi` (not owned, must outlive the pipeline) is required when the state is
  // one rank's part of a distributed run; null means the state is complete.
  // The 21 cm collision table is loaded here and admitted from `governor`
  // (not owned, must outlive the pipeline) before it is read; a refusal on one
  // rank is raised on all.
  explicit ObservablePipeline(const core::SimulationConfig& config, const parallel::MpiContext* mpi = nullptr,
                              core::MemoryGovernor* governor = nullptr);
  [[nodiscard]] bool due(std::uint64_t step) const noexcept;
  // Computes the epoch into a STAGING directory (nothing is visible in the
  // output directory). `governor` may be null only in unit fixtures.
  ObservablePipelineReport execute(const core::SimulationState& state, std::uint64_t step, double scale_factor,
                                   core::MemoryGovernor* governor = nullptr);
  // A02-05 product-family transaction over the staged epoch.
  [[nodiscard]] std::optional<std::uint64_t> stagedStep() const noexcept { return m_staged_step; }
  void publishStaged();
  void discardStaged() noexcept;

 private:
  [[nodiscard]] std::filesystem::path stagingRoot() const;
  [[nodiscard]] bool distributed() const noexcept;
  [[nodiscard]] bool writesProducts() const noexcept;  // single rank, or the root
  void publishStagedFiles();

  const parallel::MpiContext* m_mpi = nullptr;

  core::SimulationConfig m_config;
  core::UnitSystem m_units;
  core::LambdaCdmBackground m_background;
  core::MemoryReservation m_collision_table_reservation;  // outlives the table
  std::unique_ptr<CollisionalCouplingTable> m_collision_table;
  std::optional<std::uint64_t> m_staged_step;
  std::vector<std::string> m_staged_files;  // file names relative to the staging epoch directory
  // A04-06 publication transaction state.
  std::string m_staged_generation;
  bool m_staged_moved = false;
  // Continuation v03 (A05-10): output-directory ownership claimed (run
  // isolation) and startup recovery performed, both at the first epoch when
  // the accepted-state configuration hash is known.
  bool m_recovered = false;
  void claimOutputOwnership(const std::string& config_hash);
  double m_staged_scale_factor = 0.0;
  std::string m_staged_config_hash;
  void recoverOrphans();
};

}  // namespace cosmosim::observables
