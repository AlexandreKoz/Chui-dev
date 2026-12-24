#pragma once

// Pass 20B (R20-06): bounded donor phase of the magnetized composition
// transport. Requests, donor-fraction responses and owner corrections move in
// windows whose size is derived from the MHD communication cap; fragments are
// parsed as they arrive and land directly in the private accumulator. No rank
// holds another peer's chunk records, and no full response or correction wire
// population is built.
//
// Collective. Every rank of the communicator calls with the same sequence,
// stage and epoch, with or without cells. A failure is agreed on every rank
// before any composition state is published (the accumulator is private to the
// caller's attempt and is discarded with it).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/composition_transport.hpp"

namespace cosmosim::workflows::internal {

enum class CompositionStreamKind : std::uint32_t { kRequest = 1U, kResponse = 2U, kCorrection = 3U };

struct CompositionDonorStreamOptions {
  core::MemoryGovernor* governor = nullptr;
  std::uint64_t communication_cap_bytes = 0U;  // the MHD per-rank cap; nonzero
  std::uint64_t coexisting_bytes = 0U;         // live communication-induced storage
  std::uint64_t sequence = 0U;                 // step index
  std::uint32_t stage = 0U;                    // 0: stage A, 1: stage B
  std::uint64_t epoch = 0U;                    // agreed hierarchy epoch
  // Test seam: mutate one rank's encoded payload before it is sent.
  std::function<void(CompositionStreamKind, std::span<std::uint8_t>)> tamper{};
};

struct CompositionDonorStreamStats {
  std::uint64_t donor_window_entries = 0U;       // entries per peer per round
  std::uint64_t correction_window_entries = 0U;  // entries per peer per round
  std::uint64_t donor_rounds = 0U;
  std::uint64_t correction_rounds = 0U;
  std::uint64_t logical_sent_bytes = 0U;
  std::uint64_t peak_stream_buffer_bytes = 0U;  // this owner's leased buffers
  std::uint64_t peak_attempted_bytes = 0U;      // buffers + coexisting + transport
};

// Sorted (gas_cell_id, owner rank).
using CompositionRemoteOwners = std::span<const std::pair<std::uint64_t, int>>;

// Fills flux's remote donor table with the fractions of sidecar + donor base
// delta (lanes x rows, or empty), evaluated by each donor's owner.
void streamCompositionDonorFractions(
    const parallel::MpiContext& mpi_context,
    const core::SimulationState& state,
    physics::CompositionFluxAccumulator* flux,
    CompositionRemoteOwners remote_owner,
    std::span<const double> donor_base_delta,
    const CompositionDonorStreamOptions& options,
    CompositionDonorStreamStats& stats);

// Delivers flux's outbound corrections to their owners and applies inbound
// ones to flux, in (source rank, gas_cell_id) order for any cap.
void streamCompositionCorrections(
    const parallel::MpiContext& mpi_context,
    const core::SimulationState& state,
    physics::CompositionFluxAccumulator* flux,
    CompositionRemoteOwners remote_owner,
    const CompositionDonorStreamOptions& options,
    CompositionDonorStreamStats& stats);

// One stage of the magnetized completion, as the production runtime runs it:
// donor fractions of sidecar + stage_a_delta, private deferred preparation,
// corrections, the stage-B half reversal of stage_a_delta, validation and (for
// the final stage) sparse-row admission. Nothing is committed.
void completeBoundedCompositionTransport(
    const parallel::MpiContext& mpi_context,
    core::SimulationState& state,
    physics::CompositionFluxAccumulator* flux,
    CompositionRemoteOwners remote_owner,
    std::span<const double> stage_a_delta,
    bool intermediate,
    const CompositionDonorStreamOptions& options,
    CompositionDonorStreamStats& stats,
    const std::function<void(const physics::CompositionFluxAccumulator&)>& on_donor_table = {});

}  // namespace cosmosim::workflows::internal
