#pragma once
// Corrective pass 04 (A03-05) / continuation v02 (A04-08): collective
// all-or-nothing production regrid transaction.
//
// Protocol (every rank enters every step; collective verdicts via
// MpiContext::allreduceMaxUint64):
//   1. A rank with local operations captures a governed pre-image of every
//      authoritative lane a regrid may mutate (cells, gas sidecar, identity,
//      patches, magnetic faces, composition, flux registers, temporal
//      boundary history) BEFORE its first operation. Admission failure on
//      any rank refuses the plan before mutation.
//   2. apply(): local application (per-operation transactions inside).
//   3. accept(): final acceptance work that must succeed for the regrid to be
//      published (global leaf-tiling proof, controller-state publication;
//      it must validate before it writes).
//   Continuation v03 (A05-09): EVERY rank (also ranks without local
//   operations) snapshots the named controller sidecar blocks before apply,
//   because accept() publishes them on all ranks; a rejection restores (or
//   erases) them on every rank. Radiation remap is a no-op on ranks whose
//   tiling did not change (remapRadiationAfterRegrid), so a rank without
//   local operations mutates no authoritative lane before acceptance.
//   A failure in 2 or 3 on ANY rank restores the pre-image on every rank
//   (after_restore() then drops derived caches such as the MHD hierarchy
//   binding) and the original or a peer-rejection exception is rethrown on
//   every rank. The pre-image lease is released only after the collective
//   acceptance. On restore the process baseline is reconciled from the
//   MEASURED capacity of the restored lanes.

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <string>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {

// Pass 09 (M08-02): the pre-image only restores lanes; the governor
// baseline is reconciled ONCE, by the transaction, after every authoritative
// component (lanes AND controller sidecars) has been restored, on every rank.
// Member order: the lease is declared FIRST so it is destroyed LAST, after
// the copied lanes it covers have been released.
class RegridPreImage {
 public:
  void capture(const core::SimulationState& state, core::MemoryGovernor* governor);
  void restoreLanes(core::SimulationState& state);
  void releaseLease() noexcept { m_reservation.release(); }
  void release() noexcept;
  [[nodiscard]] bool armed() const noexcept { return m_armed; }

 private:
  core::MemoryReservation m_reservation;
  bool m_armed = false;
  core::CellSoa m_cells;
  core::GasCellSidecar m_gas_cells;
  core::GasCellIdentityMap m_gas_cell_identity;
  core::PatchSoa m_patches;
  core::MagneticFaceSoa m_magnetic_faces;
  core::GasCompositionSidecar m_gas_composition;
  core::PendingFluxRegisterStore m_pending_flux_registers;
  core::AmrTemporalBoundaryHistoryStore m_amr_temporal_boundary_history;
  core::RadiationMomentSoa m_radiation;  // continuation F03
  core::AlignedVector<std::uint32_t> m_black_hole_hosts;  // apply() remaps these rows
  core::AlignedVector<std::uint32_t> m_tracer_hosts;
};

struct CollectiveRegridHooks {
  std::function<void()> apply;
  std::function<void()> accept;
  std::function<void()> after_restore;
  // Module sidecar blocks that accept() may publish on every rank.
  std::vector<std::string> controller_sidecars;
};

// All-rank snapshot of named controller sidecar blocks (A05-09). Pass 09
// (M08-02): the lease covers the full retained capacity of the copies (names,
// payload, particle-id rows, the pair vector) and is taken BEFORE any copy;
// lookups never allocate (transparent registry hashing). The lease is
// declared first so it outlives the copied blocks.
class ControllerSidecarSnapshot {
 public:
  void capture(const core::SimulationState& state, const std::vector<std::string>& names,
               core::MemoryGovernor* governor);
  void restore(core::SimulationState& state);
  void release() noexcept;
  // Report-accounted bytes (payload + particle-id rows, as
  // collectSimulationMemoryReport) of the named LIVE blocks; absent = 0.
  [[nodiscard]] static std::uint64_t liveOwnedBytes(const core::SimulationState& state,
                                                    const std::vector<std::string>& names) noexcept;

 private:
  core::MemoryReservation m_reservation;
  std::vector<std::pair<std::string, std::optional<core::ModuleSidecarBlock>>> m_blocks;
};

// Returns normally only when every rank applied and accepted the plan.
// Pass 09 (M08-02/M08-03): every rank measures its state before the
// transaction; a rejection restores lanes, then controller sidecars, then
// reconciles the governor baseline from the MEASURED restored state on every
// rank (also ranks without local operations), and only then releases the
// leases. An accepted transaction reconciles the controller sidecar capacity
// change it published. With has_local_operations == false on every rank the
// same unit is the transactional controller-only publication (all-no-op
// regrid): apply may be empty and accept publishes the controller state.
void runCollectiveRegridTransaction(core::SimulationState& state, const parallel::MpiContext& mpi,
                                    core::MemoryGovernor* governor, bool has_local_operations,
                                    const CollectiveRegridHooks& hooks);

// Synchronous borrowed stage. A distributed stage must protect its own
// internal collective transitions. Local stages have no MPI calls.
class CandidateRegridStage {
 public:
  template<class Operation>
  CandidateRegridStage(std::string_view name, const Operation& operation) noexcept
      : m_name(name), m_operation(std::addressof(operation)),
        m_call([](const void* object, core::SimulationState& state) {
          (*static_cast<const Operation*>(object))(state);
        }) {}
  [[nodiscard]] std::string_view name() const noexcept { return m_name; }
  void operator()(core::SimulationState& state) const { m_call(m_operation, state); }

 private:
  std::string_view m_name;
  const void* m_operation;
  void (*m_call)(const void*, core::SimulationState&);
};

// Borrowed controller stage (C20-02). It writes ONE record into the fixed
// buffer it is given and returns the length; it sees no state, so it cannot
// grow governed storage. The transaction builds the named sidecar block from
// those bytes, after admitting them. A length beyond the buffer is refused.
// The writer must not allocate: whatever it captures, its only output is the
// buffer.
// Local only (no MPI calls).
class CandidateRegridRecordStage {
 public:
  static constexpr std::size_t k_capacity_bytes = 8U * 1024U;

  template<class Writer>
  CandidateRegridRecordStage(std::uint32_t schema_version, const Writer& writer) noexcept
      : m_schema_version(schema_version), m_writer(std::addressof(writer)),
        m_call([](const void* object, std::span<char> out) -> std::size_t {
          return (*static_cast<const Writer*>(object))(out);
        }) {}
  [[nodiscard]] std::uint32_t schemaVersion() const noexcept { return m_schema_version; }
  [[nodiscard]] std::size_t operator()(std::span<char> out) const { return m_call(m_writer, out); }

 private:
  std::uint32_t m_schema_version;
  const void* m_writer;
  std::size_t (*m_call)(const void*, std::span<char>);
};

// Global topology work has a private copy of the affected lanes on EVERY
// rank. Controller-only work prepares only its named block.
// Bytes the next step is known to hold on top of the governor baseline, given
// the candidate and the report-owned size of the simulation state alone after
// publication (not the whole baseline, which also covers meshes and module
// buffers). It must be a lower bound, so that a run that fits is never refused:
// reservations that are only sized mid-step are left out.
using CandidateRegridNextStepBytes = std::function<std::uint64_t(
    const core::SimulationState& candidate, std::uint64_t state_bytes_after_publication)>;

void runCandidateRegridTransaction(
    core::SimulationState& state, const parallel::MpiContext& mpi,
    core::MemoryGovernor* governor, bool topology_work,
    std::span<const CandidateRegridStage> stages,
    const CandidateRegridRecordStage& controller, std::string_view controller_name,
    const CandidateRegridNextStepBytes& next_step_bytes = {});

}  // namespace cosmosim::workflows::internal
