#pragma once

// Pass 19 (M07-09 / M07-10): the private, stage-consistent SSPRK2 composition
// update of ONE magnetized interval attempt, owned by the hydro/AMR runtime
// and handed to MhdRuntimeBridge::advance as CompositionAttemptHooks.
//
//   prepare (inside the attempt, after the ideal SSPRK2 stage, all ranks):
//     stage A: D_A from the stage-0 face mass integrals I^(0), donors M^n;
//              validated (positivity), NOT committed;
//     stage B: D_B from I^(1), donors M^(1) = M^n + D_A (local rows through
//              CompositionFluxAccumulator::setStageBaseDelta, remote donors
//              through the distributed completion evaluated on sidecar + D_A);
//              prepared delta = D_B + D_A/2, validated STRICTLY against the
//              attempt-end gas mass; sparse activation admitted before commit.
//   commit (bridge store, after gas publication; noexcept):
//     M^{n+1} = M^n + D_A/2 + D_B, then the metal-mass mirror.
//
// Ownership (pass 20A, R20-02): each stage lease is reserved before its
// buffers and bounds ALL of them (records, delta, remote donors, outbound
// corrections, element budget) by their exact counts; after a stage's
// preparation the dead buffers are freed and the lease shrinks to the actual
// capacity. Buffers are always destroyed before their lease. The optional
// sparse-row activation grows canonical storage before acceptance: if a later
// step rejects the attempt the values are unchanged but the reserved CAPACITY
// stays, and stays charged to the process baseline
// (core::RetainedCapacityTransaction); it is not rolled back.
// A rejected / retried attempt calls prepare() again, which discards both
// accumulators and their leases first; the authoritative sidecar is never
// written before commit().
//
// The single-rank path is complete here. A multi-rank run supplies the
// distributed completion (the runtime's directed composition exchange) which
// must perform the deferred prepare, remote donor/correction exchange,
// stage-A half addition (stage B) and validation collectively.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/physics/composition_transport.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

namespace cosmosim::parallel {
class MpiContext;
}

namespace cosmosim::workflows::internal {

// M01: composition transport may turn implicit adaptive-sparse rows into
// explicit ones. That retained growth is admitted against the canonical
// memory class BEFORE commit; a refusal is a MemoryAdmissionError raised
// before any canonical mutation.
void admitCompositionSparseActivation(core::SimulationState& state,
                                      const physics::CompositionFluxAccumulator& flux,
                                      core::MemoryGovernor* governor,
                                      std::string_view owner_label);

// Memory contract of the composition transport buffers (stage records and
// deltas, accepted gas mass, remote donor rows and the owner map). It is a
// limit of its own, beside MHD's 512 B per active cell (MP02), and is not
// configurable:
//   (16 L + 188) B per active cell + (16 L + 152) B per remote donor cell
//   + 32 L B of fixed lane scratch per rank,          L = composition lanes.
// 188 covers the thinnest legal patch (2^3 with PLM: 4.5 face records a cell).
[[nodiscard]] std::uint64_t mhdCompositionLimitBytes(std::size_t lanes, std::uint64_t active_cells,
                                                     std::uint64_t remote_cells);

struct MhdCompositionMemoryContract {
  std::uint64_t need_bytes = 0U;   // peak of the stage B coexistence on this rank
  std::uint64_t limit_bytes = 0U;
};

class MhdCompositionAttempt {
 public:
  using RemoteOwnerMap = std::vector<std::pair<std::uint64_t, int>>;
  // Distributed completion of one stage (deferred prepare + remote exchange
  // + optional stage-A half addition + validation; collective). Arguments:
  // flux (nullptr on a rank without composition), remote owners, the stage-A
  // prepared delta (empty for stage A; added with +1/2 and used as the donor
  // base for stage B), and whether this is the intermediate stage A.
  using DistributedCompletion = std::function<void(physics::CompositionFluxAccumulator* flux,
                                                   const RemoteOwnerMap& remote_owner,
                                                   std::span<const double> stage_a_delta,
                                                   bool intermediate)>;
  // Test seam only (production leaves it empty): called on every rank at the
  // start of each stage's local preparation; a throw is a stage failure that
  // goes through the collective preparation vote.
  using StageFaultProbe = std::function<void(std::size_t stage)>;

  MhdCompositionAttempt(core::SimulationState& state, MhdRuntimeBridge& bridge,
                        core::MemoryGovernor* governor, const parallel::MpiContext& mpi,
                        DistributedCompletion distributed = {});
  MhdCompositionAttempt(const MhdCompositionAttempt&) = delete;
  MhdCompositionAttempt& operator=(const MhdCompositionAttempt&) = delete;
  ~MhdCompositionAttempt() { reset(); }

  // Hooks bound to this object (it must outlive the bridge advance call).
  [[nodiscard]] MhdRuntimeBridge::CompositionAttemptHooks hooks();
  void reset() noexcept;

  [[nodiscard]] bool committed() const noexcept { return m_committed; }
  [[nodiscard]] const physics::CompositionTransportCommitReport& lastCommit() const noexcept {
    return m_last_commit;
  }
  // Number of prepare() calls (one per attempt that reached the hook).
  [[nodiscard]] std::uint64_t preparedAttempts() const noexcept { return m_prepared_attempts; }
  void setStageFaultProbe(StageFaultProbe probe) { m_fault_probe = std::move(probe); }
  // The contract as evaluated by the last prepare() on this rank.
  [[nodiscard]] const MhdCompositionMemoryContract& memoryContract() const noexcept { return m_contract; }
  // Test seam only: can lower the contract limit, never raise it.
  void setMemoryContractCeilingForTest(std::uint64_t bytes) noexcept { m_contract_ceiling = bytes; }

 private:
  std::span<const double> prepare(std::span<const double> accepted_mass);
  std::span<const double> prepareStages(std::span<const double> accepted_mass);
  void commit() noexcept;
  void requirePublishableLayout() const;
  void requireMemoryContract();
  void settleStage(physics::CompositionFluxAccumulator& flux, core::MemoryReservation& reservation,
                   std::uint64_t admitted_bytes, std::size_t stage);

  core::SimulationState& m_state;
  MhdRuntimeBridge& m_bridge;
  core::MemoryGovernor* m_governor = nullptr;
  const parallel::MpiContext& m_mpi;
  DistributedCompletion m_distributed;
  StageFaultProbe m_fault_probe;
  core::MemoryReservation m_stage_a_reservation;  // declared before what it covers
  core::MemoryReservation m_stage_b_reservation;
  std::unique_ptr<physics::CompositionFluxAccumulator> m_stage_a;
  std::unique_ptr<physics::CompositionFluxAccumulator> m_stage_b;
  RemoteOwnerMap m_remote_owner;
  MhdCompositionMemoryContract m_contract{};
  std::uint64_t m_contract_ceiling = ~std::uint64_t{0};
  physics::CompositionTransportCommitReport m_last_commit{};
  bool m_committed = false;
  std::uint64_t m_prepared_attempts = 0U;
};

}  // namespace cosmosim::workflows::internal
