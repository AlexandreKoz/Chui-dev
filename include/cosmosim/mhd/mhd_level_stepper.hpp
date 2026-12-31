#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cosmosim/core/byte_fragment_consumer.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/mhd/mhd_geometry.hpp"
#include "cosmosim/mhd/mhd_memory.hpp"
#include "cosmosim/mhd/mhd_state.hpp"
#include "cosmosim/mhd/mhd_step_operator.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"

namespace cosmosim::mhd {

// One authoritative LOCAL patch of a synchronized leaf hierarchy. Gas and face
// storage are owned by the caller (ultimately core::SimulationState); the
// stepper only holds views plus its own governed scratch and rollback images.
struct MhdLevelPatchBinding {
  std::uint64_t patch_id = 0U;
  std::uint64_t geometry_generation = 0U;
  std::int32_t level = 0;
  // Lower corner in the integer cell lattice of `level` (level L lattice has
  // 2^(L - base_level) times the base-level cell count per axis).
  std::array<std::int64_t, 3> origin_cell{};
  MhdPatchGeometry geometry{};
  MhdGasStateSoa* gas = nullptr;
  MhdFaceFluxMutableView faces{};
  // Owning MPI rank; must equal the transport rank for a local binding.
  std::int32_t owner_rank = 0;
};

// Descriptor of a patch owned by ANOTHER rank (global topology directory
// entry; no storage). Every rank must pass the same global directory
// (local bindings + remote descriptors) so exchange plans agree exactly.
struct MhdRemotePatchDescriptor {
  std::uint64_t patch_id = 0U;
  std::uint64_t geometry_generation = 0U;
  std::int32_t level = 0;
  std::array<std::int64_t, 3> origin_cell{};
  std::array<std::int64_t, 3> cells{};
  std::int32_t owner_rank = 0;
};

// Rectangular domain of the BASE level with physical boundary kinds per axis.
// Allowed: kPeriodic (both sides), kOpen, kReflectingConductingWall. Finer
// levels cover the same physical domain with ratio-2 lattices.
struct MhdLevelDomain {
  std::array<std::int64_t, 3> cells{};
  std::array<MhdBoundaryKind, 3> lower{MhdBoundaryKind::kPeriodic, MhdBoundaryKind::kPeriodic,
                                       MhdBoundaryKind::kPeriodic};
  std::array<MhdBoundaryKind, 3> upper{MhdBoundaryKind::kPeriodic, MhdBoundaryKind::kPeriodic,
                                       MhdBoundaryKind::kPeriodic};
  std::int32_t base_level = 0;
  // Comoving position of the lattice origin (patch comoving origins must equal
  // origin_comoving + origin_cell * spacing).
  std::array<double, 3> origin_comoving{};
};

// Collective transport used for remote halo, owner reconciliation and
// coarse/fine override payloads, and for collective error agreement. The MHD
// module never calls MPI directly (core-only dependency); the workflow layer
// supplies an implementation on top of parallel::exchangeBoundedAlltoallBytes.
// Every method is COLLECTIVE: all ranks of the hierarchy call it in the same
// order (zero-patch ranks included).
struct MhdStreamingExchangeLimits {
  std::uint64_t communication_cap_bytes = 0U;
  std::uint64_t coexisting_bytes = 0U;
  std::uint64_t span_storage_bytes = 0U;
  core::MemoryGovernor* governor = nullptr;
  const core::MemoryReservation* transport_minimum = nullptr;
  bool allow_cap_only = false;
  std::uint64_t* attempted_peak_bytes = nullptr;
  std::span<const std::uint8_t> send_backing;
  const core::MemoryReservation* caller_metadata = nullptr;
  const core::MemoryReservation* caller_values = nullptr;
};

using MhdFragmentConsumer = core::ByteFragmentConsumer;

class MhdHaloTransport {
 public:
  virtual ~MhdHaloTransport() = default;
  [[nodiscard]] virtual int rank() const noexcept = 0;
  [[nodiscard]] virtual int size() const noexcept = 0;
  // LEGACY full exchange: send[r] = payload for rank r (send[rank()] is
  // ignored). Returns recv[r]. Retained for external callers; the governed
  // MHD level stepper no longer uses it (Pass 13).
  [[nodiscard]] virtual std::vector<std::vector<std::uint8_t>> exchange(
      const std::vector<std::vector<std::uint8_t>>& send) = 0;
  // Pass 13: bounded STREAMING exchange (production MHD path). send has one
  // span per rank (send[rank()] is never delivered; spans may alias). The
  // receive side is never materialised: every received byte is handed to the
  // consumer in bounded fragments. Collective contract: every rank calls it
  // (also with all-empty spans); a local preparation failure, cap rejection
  // or consumer exception on ANY rank makes the call throw on EVERY rank
  // after an identical collective sequence, so the next collective stays
  // matched. Consumer side effects of a failed exchange are the caller's to
  // discard (they must only touch candidate/staging storage).
  // Pass 20A (R20-02): a failure of the communicator itself is reported, by
  // this call and by every reduction below, as core::TerminalCommunicatorFault.
  // The stepper rethrows that type unchanged and never enters a further vote,
  // exchange or retry for it (it still restores its local rollback image).
  virtual std::uint64_t exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                                 const MhdStreamingExchangeLimits& limits,
                                 const MhdFragmentConsumer& consumer) = 0;
  // Transport-owned fixed metadata and smallest wire round for the
  // indicated number of nonempty peers. In-process transports may borrow
  // the caller's storage and therefore have no additional capacity.
  [[nodiscard]] virtual std::uint64_t minimumStreamingBytes(
      std::size_t, std::size_t) const { return 0U; }
  [[nodiscard]] virtual std::uint64_t allreduceMaxUint64(std::uint64_t value) = 0;
  [[nodiscard]] virtual double allreduceMinDouble(double value) = 0;
  [[nodiscard]] virtual double allreduceMaxDouble(double value) = 0;
  virtual void allreduceSumDoubles(std::span<double> values) = 0;
};

// Single-rank transport (no communication).
class MhdSerialHaloTransport final : public MhdHaloTransport {
 public:
  [[nodiscard]] int rank() const noexcept override { return 0; }
  [[nodiscard]] int size() const noexcept override { return 1; }
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> exchange(
      const std::vector<std::vector<std::uint8_t>>& send) override;
  std::uint64_t exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                         const MhdStreamingExchangeLimits& limits,
                         const MhdFragmentConsumer& consumer) override;
  [[nodiscard]] std::uint64_t allreduceMaxUint64(std::uint64_t value) override { return value; }
  [[nodiscard]] double allreduceMinDouble(double value) override { return value; }
  [[nodiscard]] double allreduceMaxDouble(double value) override { return value; }
  void allreduceSumDoubles(std::span<double>) override {}
};

// Timeline sampler supplied by the authoritative cosmological timeline owner:
// returns (a, H) at a time inside the requested interval. Used only by the
// standalone kInternalTimeline retry mode.
using MhdTimelineSampler = std::function<std::pair<double, double>(double time_code)>;

// Who owns the retry of a rejected interval.
//  * kExternal (default, mandatory in production): a retryable failure rolls
//    back every patch and returns accepted=false with dt_suggested_code; the
//    outer scheduler owns the timeline and retries the WHOLE interval
//    (including KDK/source state). The stepper never commits a shortened
//    interval on its own.
//  * kInternalTimeline: standalone/reference use only (tests, benchmarks):
//    the stepper halves dt and retries internally, using the supplied
//    timeline sampler or a constant timeline.
enum class MhdRetryMode : std::uint8_t { kExternal = 0, kInternalTimeline = 1 };

// Grey cosmic ray anisotropic diffusion (contract CR02), advanced with RKL2
// (Meyer, Balsara & Aslam 2014, J. Comput. Phys. 257, 594) in a half step
// either side of the ideal stage, so it never sets the global step. Every stage
// replaces coarse-face fluxes by the fine ones (conservative refinement, Berger
// & Colella 1989), so the total is conserved across levels. Values are proper,
// in code units; the stepper converts them with the scale factor
// (kappa_c = kappa / a^2, |B_c| threshold = a^2 B). Weak field: isotropic
// kappa_parallel.
struct MhdCosmicRayDiffusion {
  double kappa_parallel = 0.0;
  double kappa_perpendicular = 0.0;
  double weak_field_threshold = 0.0;  // proper |B|
  double cfl = 0.5;                   // explicit bound cfl / (2 kappa sum dx^-2)
};

struct MhdLevelStepperConfig {
  // Upper bound on simultaneously active patch workspaces (PERF section 6:
  // at most eight 32^3-equivalent patches by default).
  std::uint32_t batch_patches = 8U;
  MhdRetryMode retry_mode = MhdRetryMode::kExternal;
  // Non-owning; nullptr selects MhdSerialHaloTransport. Must outlive the stepper.
  MhdHaloTransport* transport = nullptr;
  // Production: advance()/estimateStableTimeStep() refuse to allocate before
  // admitMemory() succeeded.
  bool require_memory_admission = false;
  // Dual-energy contract v01: thresholds when mhd.dual_energy = entropy_v1,
  // empty when off. Every bound gas state must then carry the entropy lane
  // (and must not otherwise), with the same setting on every rank.
  std::optional<MhdDualEnergyThresholds> dual_energy{};
  // GLOBAL hierarchy epoch written into every exchange payload header and
  // checked by the receiver (MHD_MPI_EPOCH_MISMATCH on disagreement). Pass 04
  // (M03-01): the value MUST be identical on every rank of the hierarchy - a
  // deterministic digest of the canonical globally sorted descriptor
  // directory (integer lattice boxes, levels, patch ids, owners) mixed with a
  // collectively committed rebuild generation - and never a rank-local cache
  // key (local cell count / local patch hash). The per-exchange stage/attempt
  // sequence is carried separately in the phase word. When
  // verify_hierarchy_epoch is true the constructor's caller has collectively
  // verified agreement; the stepper additionally recomputes its own digest
  // of the global directory (MhdLevelStepper::directoryDigest) and the
  // bridge compares both before admission.
  std::uint64_t hierarchy_epoch = 0U;
  // Pass 04 (M03-04): optional governor used to pre-admit the item-list /
  // halo-plan metadata BEFORE it is allocated in the constructor. The bound
  // is derived from the exact neighbour hits of every local patch (see
  // topologyItemBytesBound); the actual capacity is checked against it after
  // planning and the reservation is handed over to admitMemory().
  core::MemoryGovernor* topology_governor = nullptr;
  // Combined retained peer metadata, caller staging and transport capacity.
  // PERF section 8.1 uses a 64 MiB default and a 128 MiB explicit maximum.
  std::uint64_t comm_budget_bytes = k_mhd_default_comm_budget_bytes_per_rank;
  // Test-only rank-local failure injection at agreed preparation and
  // deferred fragment-consumption seams. Production leaves this empty.
  std::function<void(std::string_view seam)> test_fault_injection{};
  // Pass 19 (M07-09): carry the stage-consistent composition particle
  // closure x = P / M_c (physics::CompositionParticleClosure) through every
  // coefficient sample: two level-resident lanes per local cell (P, M_c),
  // a tenth halo value per ghost/sample cell (direct: P / M_c of the source
  // cell; restricted: sum P / sum M_c over the eight fine cells, i.e. the
  // extensive restriction; coarse->fine prolongation: piecewise constant
  // from the coarse centre; physical ghosts: mirrored source cell) and the
  // padded MhdPrimitivePatch::inverse_mu_amu lane per batch slot. Fixed at
  // construction (it changes the halo layout). Production enables it only
  // for temperature-dependent coefficients with an active composition;
  // false keeps the pre-pass-19 layout and memory exactly.
  bool particle_closure_lane = false;
  // Grey cosmic ray energy: every bound gas state must then carry the lane
  // (and must not otherwise), with the same setting on every rank. It is
  // advected with the gas (donor cell) and dilutes with expansion; it takes no
  // work from and gives no force to the gas here. false keeps the layout and
  // memory exactly.
  bool cosmic_ray_lane = false;
  // Needs cosmic_ray_lane; the same values on every rank.
  std::optional<MhdCosmicRayDiffusion> cosmic_ray_diffusion{};
  // MHD-21A: allow admitMemory() to run the kernels tile by tile when the
  // whole-patch plan does not fit the MP02 per-cell cap or the governor. The
  // level-resident images, halo exchange, stage barriers, owners and rollback
  // are unchanged; only the batch scratch shrinks. false (default) keeps the
  // whole-patch reference execution.
  bool tiled_execution = false;
  // With tiled_execution: 0 lets admitMemory() choose (whole patch first, then
  // 16 and 8 cells per axis); 4..32 forces that tile size from construction
  // (tests and measurements).
  std::uint32_t tile_cells = 0U;
};

struct MhdLevelAdvanceOptions {
  // nullptr selects the ideal profile (no non-ideal allocation or work).
  const MhdNonIdealRateOperator* nonideal = nullptr;
  MhdTimelineSampler timeline{};
  // When true, the time-integrated edge EMF of the whole accepted interval
  // (all D/H/I/H/D stages, SSPRK2 weights and RKL2 recurrence) is produced per
  // patch: Phi_end = Phi_begin - C(I).
  bool produce_edge_integrals = false;
  // When true, the accepted-interval boundary-plane flux integrals are
  // produced per patch: gas I_gas = sum_stage w F/a (six lanes; the cell
  // update is -/+ I/dx) and non-ideal Poynting energy I_E = sum_stage w F_E,
  // combined with exactly the SSPRK2 / explicit / RKL2 / Hall recurrences
  // that act on the state. External register input and boundary-energy audit.
  bool produce_boundary_flux_integrals = false;
  // Pass 05 (M03-02/M04-02): when true, the accepted-interval comoving MASS
  // flux integral of EVERY face of every local patch is produced,
  // PER SSPRK2 STAGE (pass 06): I^(0) = dt F0/a0 and I^(1) = (dt/2) F1/a1
  // (per unit face area), so the consumer applies stage-specific donors.
  // Interior faces come from
  // the patch sweep, boundary faces from the owner-RECONCILED records (so a
  // shared face carries one value on both sides and a coarse face equals the
  // sum of its fine faces). mass moved through face f in +axis direction =
  // I_f * A_f. Consumer: the conservative composition owner
  // (physics::CompositionFluxAccumulator). Three face lanes per patch,
  // level-resident, planned and admitted like every other family.
  bool produce_face_mass_integrals = false;
  // Pass 19 (M07-09, particle_closure_lane steppers only; required there):
  // fills the closure lanes of local patch `index` (one value per cell, the
  // patch's cell order) with the INTERVAL-START composition: P (particle
  // content, code mass / amu) and M_c (composition mass). Called after
  // allocation by estimateStableTimeStep() and at the start of EVERY advance
  // attempt (so a retried attempt restarts from M^n exactly). Rank-local; a
  // failure is agreed collectively and rejects the call/attempt.
  std::function<void(std::size_t index, std::span<double> particle, std::span<double> mass)>
      particle_closure_start{};
  // MHD-21B (particle_closure_lane steppers only, optional): a closure whose
  // particle number depends on the stage thermal state (ionization
  // equilibrium). Returns x = P / M_c [1 / amu] of local patch `index`, cell
  // `cell`, from its current comoving density and pressure. Called for every
  // local cell before each halo exchange and coefficient sampling, which
  // replaces P = x * M_c; M_c stays as the start/post-ideal hooks wrote it.
  // Rank-local; a throw rejects the call/attempt collectively.
  std::function<double(std::size_t index, std::size_t cell, double rho_comoving, double pressure_comoving,
                       double scale_factor)>
      particle_closure_inverse_mu{};
  // Pass 19 (M07-09/M07-10): COLLECTIVE hook entered by every rank inside
  // each attempt, after the ideal SSPRK2 stage (whose per-stage face mass
  // integrals faceMassIntegral() then describes) and before the second
  // Hall/diffusion halves. It may rewrite the closure lanes (through
  // particleClosureLanes()) with the post-ideal composition; it must not
  // publish authoritative state and must make every failure collective
  // (a throw rejects the attempt with exact rollback on every rank).
  std::function<void()> post_ideal_stage{};
  // Pass 20A (R20-03): COLLECTIVE hook entered by every rank inside each
  // attempt after the accepted-state validation and end-of-interval budget
  // and immediately BEFORE acceptance. It reads the candidate gas/faces and
  // the accepted-interval integrals; it is the owner's last opportunity to
  // refuse (normative divergence, publication admissibility, prepared
  // composition). A throw on any rank rejects the attempt on every rank with
  // the exact face/gas rollback. It must not publish authoritative state:
  // the owner publishes after advance() returns accepted, without failing.
  std::function<void()> pre_accept_stage{};
};

// Pass 05 (M03-02): what lies on the other side of one boundary face of a
// local patch, derived from the global leaf topology.
struct MhdBoundaryFaceNeighbour {
  enum class Kind : std::uint8_t {
    kPhysical = 0,   // open / wall domain boundary (zero-gradient donor)
    kSameLevel = 1,  // leaf of the same level (incl. periodic image / self)
    kCoarser = 2,    // this face is a FINE face of a coarse/fine interface
    kCovered = 3,    // this face is a COARSE face covered by finer leaves
  };
  Kind kind = Kind::kPhysical;
  std::uint64_t patch_id = 0U;   // neighbour leaf (kSameLevel, kCoarser)
  std::int32_t owner_rank = -1;
  std::array<std::int64_t, 3> cell{};  // cell index inside the neighbour leaf
};

struct MhdLevelAdvanceResult {
  bool accepted = false;
  double dt_requested_code = 0.0;
  double dt_accepted_code = 0.0;
  // When !accepted: the owner must re-issue at most this interval.
  double dt_suggested_code = 0.0;
  std::int32_t retry_count = 0;
  std::uint32_t rejected_attempts = 0U;
  std::string last_rejection;
  // Counters of the ACCEPTED attempt only (physics budgets).
  MhdStageCounters ideal{};
  MhdTransportStageDiagnostics transport{};
  // Cosmic ray diffusion of the accepted attempt: operator evaluations (RKL2
  // stages or explicit steps), super-steps halved to stay non-negative, and the
  // share of CR energy in cells at or below the weak-field threshold.
  std::int64_t cosmic_ray_diffusion_stages = 0;
  std::int64_t cosmic_ray_diffusion_retries = 0;
  double cosmic_ray_weak_field_fraction = 0.0;
  // Counters over every attempt, accepted or rolled back (cost accounting).
  MhdStageCounters ideal_attempted{};
  MhdTransportStageDiagnostics transport_attempted{};
  std::uint64_t ideal_stage_evaluations_attempted = 0U;
  std::uint64_t ideal_stage_evaluations_accepted = 0U;
  std::uint64_t ghost_prolongation_slope_fallbacks = 0U;
  // Dual-energy ledger of the accepted attempt, all ranks: each stage's entries
  // weighted as that stage enters the final state (SSPRK2: 1/2, then 1).
  MhdDualEnergyLedger dual_energy{};
  double fallback_fraction = 0.0;
  bool fallback_fraction_gate_exceeded = false;
  MhdConservationBudget budget_begin{};
  MhdConservationBudget budget_end{};
  double divergence_max_normalized = 0.0;
  std::uint64_t scratch_capacity_bytes = 0U;
  std::uint64_t mpi_bytes_sent = 0U;
  std::uint64_t mpi_bytes_received = 0U;
  std::uint64_t exchange_phases = 0U;
  // Pass 04 (M03-05/MP12): bounded exchange rounds executed (>= phases when
  // the per-rank communication budget splits a phase).
  std::uint64_t exchange_rounds = 0U;
  // Pass 05 (M05-02/MP03/MP12): largest per-round communication high water
  // observed during this call (measured send capacity + received payload
  // bytes + modelled transport round buffers and metadata).
  std::uint64_t communication_peak_bytes = 0U;
};

// Honest resource plan of a stepper (PERF sections 4-9). Level-resident bytes
// are unavoidable per local patch for a synchronized stage (rollback image,
// stage-0 image, stage increment, edge EMF, boundary records, non-ideal and
// super-stepping lanes, optional integrals, remote halo imports); batch
// scratch is the reusable tile-local workspace of `batch_patches` slots.
struct MhdLevelMemoryPlan {
  std::uint64_t level_resident_bytes = 0U;
  std::uint64_t batch_scratch_bytes = 0U;
  std::uint64_t topology_bytes = 0U;
  // Effective combined communication ceiling. Per-round reservations are
  // created on demand under this bound.
  std::uint64_t communication_bytes = 0U;
  std::uint64_t canonical_face_flux_bytes = 0U;
  std::uint64_t active_cells = 0U;
  std::uint32_t batch_patches = 0U;
  // Pass 05 (M05-01): retained face-signal bytes of ONE batch slot (twelve
  // lanes: speed+/speed-/two R-UCT corrections per normal), reported so tests
  // can compare the plan against MhdFaceSignalPatch::ownedCapacityBytes().
  std::uint64_t slot_signal_bytes = 0U;
  // Exact fixed peer metadata. Wire and decoder value staging are transient.
  std::uint64_t communication_pool_bytes = 0U;
  // Pass 09 (M07-07): MHD phase-resident trial images owned OUTSIDE the
  // stepper but co-resident with it (bridge gas staging, ...), supplied by
  // their owner through MhdResourceLimits; part of the MP02 live set, never
  // charged twice to the governor (their owner holds the lease).
  std::uint64_t external_phase_resident_bytes = 0U;
  // Pass 09 (M07-07): cells of the SMALLEST concurrently active batch (the
  // denominator of the batch scratch: scratch is never diluted over cells
  // that are not in the active batch).
  std::uint64_t batch_active_cells = 0U;
  // MHD-21A: planned tile size per axis (0 = whole patches). With tiles,
  // batch_patches counts batch slots, and batch_active_cells is the smallest
  // local patch: a patch is active while its tiles are processed.
  std::uint32_t tile_cells = 0U;
  [[nodiscard]] std::uint64_t phasePlusScratchBytes() const noexcept {
    return level_resident_bytes + external_phase_resident_bytes + batch_scratch_bytes;
  }
  // MP02 measure: level-resident images (stepper + external) per local cell
  // (every local cell is active in a synchronized interval) PLUS the batch
  // scratch per cell of the active batch.
  [[nodiscard]] double bytesPerActiveCell() const noexcept {
    if (active_cells == 0U) {
      return 0.0;
    }
    const double resident = static_cast<double>(level_resident_bytes + external_phase_resident_bytes) /
        static_cast<double>(active_cells);
    const std::uint64_t batch_cells = batch_active_cells == 0U ? active_cells : batch_active_cells;
    return resident + static_cast<double>(batch_scratch_bytes) / static_cast<double>(batch_cells);
  }
};

// Pass 05 (M05-01/M05-02): measured retained capacity by family, for direct
// comparison with MhdLevelMemoryPlan (level_resident_bytes,
// batch_scratch_bytes, slot_signal_bytes, communication_pool_bytes).
struct MhdLevelCapacityBreakdown {
  std::uint64_t level_resident_bytes = 0U;
  std::uint64_t batch_scratch_bytes = 0U;
  std::uint64_t max_slot_signal_bytes = 0U;
  std::uint64_t communication_bytes = 0U;
};

// Synchronized MHD interval owner for a LEAF-TILED patch hierarchy (one or
// more ratio-2 levels, arbitrary rectangular patch extents, nonzero origins,
// sparse fine coverage, local and remote patches, zero-patch ranks).
//
// Ownership contract (CHUI-MHD-REF v1.0 sections 5.2, 6.1, 7.3-7.5, 8.5, 15):
//  * All levels advance with ONE common dt and common stage times
//    (synchronized AMR sweeps, amr.mhd_subcycling=false). One interval =
//    D(dt/2) H(dt/2) I(dt) H(dt/2) D(dt/2); the stepper is the single committer.
//  * Every stage reads only the immutable stage state (canonical gas + faces);
//    patch kernels run in bounded batches whose results go to per-patch stage
//    increments, so a batch can never read an already-updated neighbour.
//  * Ghost data: same-level leaves copy, finer leaves restrict (conserved
//    average + summed face flux), coarser leaves prolong (minmod-limited
//    primitives; divergence-irrelevant ghost faces by face sampling). Remote
//    ghost data are exchanged once per stage through the transport.
//  * Shared same-level faces, edges, gas and Poynting boundary records have
//    one deterministic owner (lowest (patch_id, local coordinates)); coarse
//    interface records, edges and faces take the fine-side values (mean of the
//    four fine records, sum of the two fine edges, sum of the four fine faces).
//    Gas mass/momentum/energy and magnetic flux are therefore conserved and
//    D*C = 0 holds on the composite leaf complex at every stage.
//  * Any failure restores every local patch from preallocated rollback images
//    with no-throw copies (RAII); collective error agreement precedes every
//    exchange so all ranks roll back together. Retryable failures are handed
//    to the owner (kExternal) or retried internally (kInternalTimeline).
//  * Distributed recursive subcycling is NOT implemented here (fail closed at
//    the workflow; REF 7.4 tier mhd_ref_amr_subcycled).
class MhdLevelStepper {
 public:
  MhdLevelStepper(MhdNumericsPolicy policy, MhdLevelDomain domain,
                  std::vector<MhdLevelPatchBinding> patches,
                  std::vector<MhdRemotePatchDescriptor> remote_patches = {},
                  MhdLevelStepperConfig config = {});
  // Not copyable or movable: the stepper holds views into caller storage and
  // a pointer to its own serial transport. Hold it by value at a fixed
  // address or through std::unique_ptr (prvalue initialization is fine).
  MhdLevelStepper(const MhdLevelStepper&) = delete;
  MhdLevelStepper& operator=(const MhdLevelStepper&) = delete;
  MhdLevelStepper(MhdLevelStepper&&) = delete;
  MhdLevelStepper& operator=(MhdLevelStepper&&) = delete;
  ~MhdLevelStepper() = default;

  // Local patches, in the order supplied.
  [[nodiscard]] std::size_t patchCount() const noexcept { return m_local.size(); }
  [[nodiscard]] std::size_t globalPatchCount() const noexcept { return m_topo.size(); }
  [[nodiscard]] std::int32_t levelCount() const noexcept { return m_level_count; }
  [[nodiscard]] const MhdLevelPatchBinding& binding(std::size_t index) const {
    return m_local.at(index).binding;
  }
  [[nodiscard]] const MhdPatchBoundary& patchBoundary(std::size_t index) const {
    return m_local.at(index).boundary;
  }
  // Time-integrated edge EMF of the last accepted interval (only when the
  // interval ran with produce_edge_integrals).
  [[nodiscard]] const MhdEdgeEmfStorage& edgeIntegral(std::size_t index) const;
  // Accepted-interval boundary flux integrals (produce_boundary_flux_integrals).
  [[nodiscard]] const MhdBoundaryFaceFluxes& boundaryGasFluxIntegral(std::size_t index) const;
  [[nodiscard]] const MhdBoundaryFaceEnergyFluxes& boundaryEnergyFluxIntegral(
      std::size_t index) const;
  // Number of coarse/fine interface faces whose coarse records are overridden.
  [[nodiscard]] std::uint64_t coarseFineInterfaceFaceCount() const noexcept {
    return m_interface_face_count;
  }

  // COLLECTIVE.
  [[nodiscard]] MhdLevelAdvanceResult advance(const MhdStageContext& interval,
                                              const MhdLevelAdvanceOptions& options);

  // COLLECTIVE scheduler candidate (rank-global minimum): ideal fast CFL and,
  // with non-ideal active, the largest interval whose Hall subcycle and RKL2
  // stage forecasts respect the per-interval cost caps. Never mutates
  // canonical gas or face state (scratch only; admitted scratch when the
  // stepper requires admission).
  [[nodiscard]] double estimateStableTimeStep(const MhdStageContext& interval,
                                              const MhdLevelAdvanceOptions& options);

  // COLLECTIVE read-only validation of the canonical composite state: shared
  // same-level face mirrors and coarse interface faces versus the sum of fine
  // faces. Returns the rank-global maximum normalized mismatch; throws
  // MHD_INVALID_FIELD when it exceeds roundoff. Nothing is written.
  double validateCanonicalConsistency();

  // COLLECTIVE (rank-global sums; divergence is the rank-global maximum).
  [[nodiscard]] MhdConservationBudget levelBudget(double scale_factor);
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept;
  // Pass 05 (M05-01/M05-02): measured retained capacity by family (level
  // resident, batch scratch, largest slot signal set, communication staging
  // and round-partition metadata) for comparison with planMemory().
  [[nodiscard]] MhdLevelCapacityBreakdown measuredCapacity() const noexcept;
  // Pass 05 (M03-02): accepted face mass integrals of local patch `index`
  // (valid after an accepted advance with produce_face_mass_integrals).
  // Pass 06: stage 0 holds I^(0) = dt F(U^n)/a_n (the FULL first forward-
  // Euler stage), stage 1 holds I^(1) = (dt/2) F(U^(1))/a_{n+1}; the accepted
  // gas update is rho^{n+1} - rho^n = -div(I^(0)/2 + I^(1)).
  [[nodiscard]] const std::array<MhdDoubleArray, 3>& faceMassIntegral(std::size_t index,
                                                                      std::size_t stage) const;
  // Pass 05 (M03-02): neighbours of every boundary face of local patch
  // `index`, appended in the order (axis, side, t2, t1) with t1/t2 the cyclic
  // successors of axis; `out` is cleared first (caller-admitted storage of
  // 2 sum_a n_t1 n_t2 entries).
  void boundaryFaceNeighbours(std::size_t index, std::vector<MhdBoundaryFaceNeighbour>& out) const;
  // Pass 19: whether this stepper carries the particle-closure lanes, and the
  // active (P, M_c) lanes of local patch `index` (empty spans otherwise). The
  // values sampled by the coefficient evaluation of the current stage.
  [[nodiscard]] bool particleClosureLane() const noexcept { return m_config.particle_closure_lane; }
  [[nodiscard]] std::pair<std::span<double>, std::span<double>> particleClosureLanes(std::size_t index);
  // Pass 04 (M03-01): deterministic digest of the GLOBAL sorted directory
  // (level, patch_id, integer lattice box, owner rank) - identical on every
  // rank that was given the same global hierarchy; zero-patch ranks
  // included. Integer words only (no struct padding, no floating bits).
  [[nodiscard]] std::uint64_t directoryDigest() const noexcept { return m_directory_digest; }
  [[nodiscard]] std::uint64_t hierarchyEpoch() const noexcept { return m_config.hierarchy_epoch; }

  [[nodiscard]] MhdLevelMemoryPlan planMemory(const MhdLevelAdvanceOptions& mode,
                                              const MhdResourceLimits& limits = {}) const;
  // Governed admission of every stepper allocation BEFORE it exists (PERF
  // sections 5-9): level-resident state as kPhaseResident, batch scratch as
  // kScratchArena, topology metadata as kPhaseResident, exchange buffers as
  // kCommunication, all checked against the 512 B/active-cell cap and the
  // communication budget. Refusal throws MHD_MEMORY_BUDGET_EXCEEDED with no
  // state mutated. After admission, advance() rejects any mode needing more
  // than was admitted and commits measured capacity after first allocation.
  void admitMemory(core::MemoryGovernor& governor, const MhdLevelAdvanceOptions& mode,
                   const MhdResourceLimits& limits = {});
  [[nodiscard]] std::uint64_t attemptedCommunicationPeakBytes() const noexcept {
    return m_comm_peak_bytes;
  }
  [[nodiscard]] bool memoryAdmitted() const noexcept { return m_admission.admitted(); }

 private:
  static constexpr std::size_t k_npos = static_cast<std::size_t>(-1);

  // ---- Topology --------------------------------------------------------
  struct Box {
    std::array<std::int64_t, 3> lo{};
    std::array<std::int64_t, 3> hi{};
    [[nodiscard]] bool empty() const noexcept {
      return lo[0] >= hi[0] || lo[1] >= hi[1] || lo[2] >= hi[2];
    }
    [[nodiscard]] std::int64_t volume() const noexcept {
      return empty() ? 0 : (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    }
  };

  struct TopoPatch {
    std::uint64_t patch_id = 0U;
    std::uint64_t geometry_generation = 0U;
    std::int32_t level = 0;
    std::int32_t owner_rank = 0;
    Box box{};
    std::size_t local = k_npos;
  };

  enum class ItemKind : std::uint8_t {
    // Halo (stage state -> ghost cells / ghost staggered faces / samples).
    kGhostCellDirect = 0,
    kGhostCellRestricted,
    kGhostFaceDirect,
    kGhostFaceRestricted,
    kSampleCellDirect,
    kSampleCellRestricted,
    kSampleFaceDirect,
    // Same-level owner reconciliation (src = owner candidate).
    kFaceOwner,
    kEdgeOwner,
    kGasRecordOwner,
    kEnergyRecordOwner,
    // Coarse <- fine interface overrides (src = fine leaf).
    kFaceFine,
    kEdgeFine,
    kGasRecordFine,
    kEnergyRecordFine,
  };

  // A box-to-box exchange item. Index boxes are in the DESTINATION patch's
  // local coordinates of the item family (cells; faces with the node along
  // `axis`; edges with the cell along `axis` and nodes along the others).
  // Source local coordinates: src = scale * dst + src_offset.
  struct Item {
    ItemKind kind = ItemKind::kGhostCellDirect;
    std::uint8_t axis = 0U;
    std::uint8_t scale = 1U;
    // Pass 13 (M07-06): receive-ordering class of a write-list item (fills
    // existing padding; sizeof(Item) is unchanged). 0 = the item's
    // destination region overlaps no other item's destination or source
    // footprint in its list, so its remote values may be applied as soon as
    // they are decoded (commutes exactly with every other item). 1 = it
    // must be applied in list order (staged until the post-round pass).
    // 2 = source dependency: isolate the write so later packing sees it.
    std::uint8_t ordered = 0U;
    std::uint32_t src = 0U;
    std::uint32_t dst = 0U;
    Box dst_box{};
    std::array<std::int64_t, 3> src_offset{};
    // Halo items with a remote source: offset (doubles) in the destination's
    // import buffer. Sample items: slot index in the destination sample table.
    std::uint64_t import_offset = 0U;
    std::uint32_t slot = 0U;
    // Pass 05 (M05-02): position of the item in its destination's halo plan
    // (planHalo order, computed identically on every rank from the global
    // topology); the rank-invariant sub-key of the halo exchange rounds.
    std::uint32_t ordinal = 0U;
  };

  // Prolonged ghost cell of a fine patch from coarse samples.
  struct ProlongCell {
    MhdIndex3 dst{};
    std::int32_t center = -1;
    std::array<std::int32_t, 6> neighbour{-1, -1, -1, -1, -1, -1};  // (axis, -/+)
    std::array<std::int8_t, 3> half{};  // -1 lower fine half, +1 upper
  };
  // Prolonged ghost staggered face of a fine patch from coarse face samples.
  struct ProlongFace {
    std::uint8_t axis = 0U;
    MhdIndex3 dst{};
    std::int32_t first = -1;
    std::int32_t second = -1;  // >= 0: odd node, mean of first/second
  };

  struct HaloPlan {
    std::vector<Item> items;            // ghost boxes + samples, deterministic order
    std::vector<ProlongCell> prolong_cells;
    std::vector<ProlongFace> prolong_faces;
    std::uint32_t cell_sample_count = 0U;
    std::uint32_t face_sample_count = 0U;
    std::uint64_t import_doubles = 0U;  // remote-source values
  };

  // ---- Per-local-patch runtime -----------------------------------------
  // Gas lanes per cell and per boundary-face record: 6, or 7 with rho s.
  std::size_t m_gas_lanes = MhdGasStateSoa::k_lane_count;
  std::size_t m_record_width = MhdGasStateSoa::k_lane_count;  // gas lanes, plus the CR face pressure
  // While set, halo cell values carry total energy in the pressure slot.
  bool m_halo_energy_mode = false;
  MhdDualEnergyLedger m_attempt_dual_energy{};

  struct PatchRuntime {
    MhdLevelPatchBinding binding{};
    MhdPatchBoundary boundary{};
    std::uint32_t topo = 0U;
    HaloPlan halo{};
    MhdDoubleArray halo_import;
    // Level-resident synchronized-stage state.
    MhdGasStateSoa rollback_gas{};
    std::array<MhdDoubleArray, 3> rollback_faces{};
    MhdGasStateSoa stage0_gas{};  // pass 06: never allocated (see stage0_energy)
    // Pass 06: the D/H operators write ONLY the energy lane (and faces), so the
    // stage-0 image needs its own energy lane only; rho, momentum and metal
    // equal the rollback image at every stage-0 snapshot.
    MhdDoubleArray stage0_energy{};
    std::array<MhdDoubleArray, 3> stage0_faces{};
    MhdGasStateSoa increment{};
    MhdEdgeEmfStorage emf{};
    MhdBoundaryFaceFluxes records{};
    // Non-ideal level-resident lanes.
    MhdDoubleArray energy_rate;
    MhdBoundaryFaceEnergyFluxes energy_records{};
    // Cosmic ray diffusion RKL2: Y_0, Y_{j-2}, L(Y_0) and L(Y_{j-1}).
    MhdDoubleArray cr_y0;
    MhdDoubleArray cr_yjm2;
    MhdDoubleArray cr_rate0;
    MhdDoubleArray cr_rate;
    // Dual energy: rho s follows the same stage combination as the energy,
    // with rate (gamma - 1) rho^(1 - gamma) J.E (all empty when off).
    MhdDoubleArray stage0_entropy{};
    MhdDoubleArray entropy_rate{};
    MhdDoubleArray yjm2_entropy{};
    MhdDoubleArray entropy_rate_y0{};
    std::array<MhdDoubleArray, 3> yjm2_faces{};
    MhdDoubleArray yjm2_energy;
    MhdDoubleArray energy_rate_y0;
    MhdEdgeEmfStorage emf_y0{};
    // Optional accepted-interval integrals (edge EMF and boundary fluxes).
    MhdEdgeEmfStorage integral{};
    MhdEdgeEmfStorage stage0_integral{};
    MhdEdgeEmfStorage yjm2_integral{};
    MhdBoundaryFaceFluxes gas_integral{};
    MhdBoundaryFaceFluxes stage0_gas_integral{};
    MhdBoundaryFaceEnergyFluxes energy_integral{};
    MhdBoundaryFaceEnergyFluxes stage0_energy_integral{};
    MhdBoundaryFaceEnergyFluxes yjm2_energy_integral{};
    MhdBoundaryFaceEnergyFluxes energy_records_y0{};
    MhdBoundaryFaceEnergyFluxes rollback_energy_integral{};
    MhdBoundaryFaceFluxes rollback_gas_integral{};
    // Pass 06: accepted face mass per SSPRK2 stage [stage][axis].
    std::array<std::array<MhdDoubleArray, 3>, 2> mass_integral{};
    // Pass 19: particle-closure lanes (P, M_c) per cell (particle_closure_lane).
    MhdDoubleArray closure_particle{};
    MhdDoubleArray closure_mass{};
  };

  // Reusable batch workspace (one per active slot).
  struct BatchSlot {
    MhdStageWorkspace workspace{};
    MhdNonIdealWorkspace nonideal{};
    MhdDoubleArray cell_samples;  // m_cell_values (9, or 10 with the closure) lanes per sample
    MhdDoubleArray face_samples;
    std::vector<double> values;   // local halo item values (capacity retained)
    MhdStageCounters counters{};
    MhdTransportStageDiagnostics transport{};
    std::uint64_t slope_fallbacks = 0U;
    std::array<double, 2> cosmic_tally{};  // weak-field and total CR energy
    double stable_dt = 0.0;
    // MHD-21A: tile-sized kernel outputs (unused with whole patches).
    MhdGasStateSoa tile_increment{};
    MhdEdgeEmfStorage tile_emf{};
    MhdBoundaryFaceFluxes tile_records{};
    MhdDoubleArray tile_energy_rate;
    std::array<MhdDoubleArray, 3> tile_mass{};
  };

  // MHD-21A: one box of a local patch's cells.
  struct Tile {
    std::size_t patch = 0U;
    std::array<std::size_t, 3> first{};
    std::array<std::size_t, 3> cells{};
  };

  enum class NonIdealPhase : std::uint8_t { kEmf = 0, kEnergy = 1 };

  // Topology construction (mhd_level_topology.cpp).
  void buildTopology(std::vector<MhdRemotePatchDescriptor> remote);
  void buildSpatialIndex();
  [[nodiscard]] std::array<std::int64_t, 3> levelCells(std::int32_t level) const noexcept;
  [[nodiscard]] bool periodicAxis(std::size_t axis) const noexcept;
  // Patches of `level` whose (shifted) box intersects `query`, with the
  // periodic image shift; deterministic order (patch_id ascending, shift).
  void queryLevel(std::int32_t level, const Box& query,
                  std::vector<std::pair<std::uint32_t, std::array<std::int64_t, 3>>>& out) const;
  [[nodiscard]] std::int64_t findCellHolder(std::int32_t level,
                                            const std::array<std::int64_t, 3>& cell,
                                            std::array<std::int64_t, 3>& shift) const;
  void planHalo(std::uint32_t topo_index, HaloPlan& plan) const;
  void planReconciliation();
  void planCrossLevel();
  void finalizeItemLists();
  // Pass 13: receive-ordering classification of write lists (Item::ordered).
  void classifyReceiveOrdering(std::vector<Item>& list) const;
  [[nodiscard]] MhdPatchBoundary boundaryForPatch(const TopoPatch& patch) const;

  // Exchange framework.
  // Pass 13 (M07-06/M12-03): `direct` maps a remote item to its governed
  // destination storage (double*, values in (k, j, i) order) when values may
  // be decoded straight into it (halo import buffers), or nullptr.
  template <class Packer, class Applier, class Direct>
  void runItems(std::uint64_t phase_id, std::span<const Item> items, Packer&& pack,
                Applier&& apply, Direct&& direct, bool remote_only);
  template <class Packer, class Applier, class Direct>
  bool runItemsRound(std::uint64_t phase_word, std::span<const Item> items, Packer&& pack,
                     Applier&& apply, Direct&& direct, bool remote_only);
  // Pass 13: incremental per-source decoder of one streaming round (O(W)
  // retained; no received payload is ever materialised).
  struct PeerDecoder {
    std::array<std::uint8_t, 32> header{};  // k_header_words x 8 bytes
    std::array<std::uint8_t, 8> carry{};    // partial double across fragments
    std::uint32_t header_bytes = 0U;
    std::uint32_t carry_bytes = 0U;
    std::uint64_t logical_bytes = 0U;     // bytes consumed (next expected offset)
    std::uint64_t expected_values = 0U;   // receiver plan
    std::uint64_t decoded_values = 0U;
    std::size_t item = 0U;                // round-local index of the current item
    std::size_t next_scan = 0U;           // first round-local index not yet opened
    std::size_t item_values = 0U;
    std::size_t item_position = 0U;
    double* target = nullptr;             // current item destination
    std::uint8_t mode = 0U;               // 0 none, 1 direct, 2 ordered stage, 3 scratch
    std::uint64_t ordered_base = 0U;      // staging offsets (doubles)
    std::uint64_t ordered_cursor = 0U;
    std::uint64_t scratch_base = 0U;      // == end of the ordered region
    std::uint64_t scratch_values = 0U;
    std::uint64_t ordered_read = 0U;      // post-round list-order read cursor
  };
  // The planner elects one boundary at a time, in rank-invariant item
  // order. A large item is subdivided on demand without a retained plan.
  using RoundKey = std::array<std::uint64_t, 12>;
  [[nodiscard]] RoundKey roundKey(std::uint64_t phase_id, const Item& item) const noexcept;
  [[nodiscard]] RoundKey minimumRoundKey(RoundKey key);
  [[nodiscard]] bool exchangeItemCrossesRank(const Item& item) const noexcept;
  [[nodiscard]] std::uint64_t communicationCredit() const;
  [[nodiscard]] std::uint64_t communicationMetadataBytes() const;
  [[nodiscard]] std::size_t maxLocalExchangeValues() const;
  void injectFault(std::string_view seam) const;
  [[nodiscard]] std::uint64_t communicationCapacityBytes() const noexcept;

  struct ExchangePeer {
    PeerDecoder decoder;
    std::size_t send_begin = 0U;
    std::uint64_t send_values = 0U;
    std::size_t send_cursor = 0U;
  };
  struct CommunicationWorkspace {
    core::MemoryReservation lease;
    std::unique_ptr<ExchangePeer[]> peers;
    std::unique_ptr<std::span<const std::uint8_t>[]> views;
  };
  [[nodiscard]] CommunicationWorkspace makeCommunicationWorkspace(
      core::MemoryGovernor* governor, std::uint64_t cap) const;
  void agree(const std::exception_ptr& local_failure, std::string_view phase);
  template <class Fn>
  void collective(std::string_view phase, Fn&& fn);
  [[nodiscard]] std::uint64_t topologyCapacityBytes() const noexcept;
  void exchangeHalo(double scale_factor);
  void computeItemValues(const Item& item, double scale_factor, std::span<std::byte> out) const;
  [[nodiscard]] static std::size_t itemElementCount(const Item& item);
  [[nodiscard]] std::size_t itemValueCount(const Item& item) const;
  // Dual-energy selection on the current gas and face state (no-op when off).
  void selectDualEnergy(double scale_factor, double ledger_weight);
  // Largest total energy over each cell and its face neighbours, written into
  // `patch.increment.totalEnergy()` (free between stages).
  void neighbourhoodEnergy(std::size_t patch_index, BatchSlot& slot, double scale_factor);

  // Batch processing.
  template <class Fn>
  void forEachLocalPatchBatched(Fn&& fn);
  void prepareSlot(std::size_t patch, BatchSlot& slot, double scale_factor);
  void cosmicRayDiffusionHalf(const MhdStageContext& sub, MhdLevelAdvanceResult& result);
  // Fills patch.cr_rate with -div F of the current cosmic ray lane, coarse-fine
  // fluxes matched. Accumulates the weak-field energy when `tally` is true.
  void cosmicRayDiffusionRate(double scale_factor, bool tally);
  void cosmicRayFaceRates(std::size_t patch, BatchSlot& slot, const MhdPatchGeometry& shape,
                          const std::array<std::size_t, 3>& first, double scale_factor, bool tally);
  [[nodiscard]] double prolongedCosmicRay(const ProlongCell& recipe, const BatchSlot& slot) const noexcept;
  void fillExternalGhosts(std::size_t patch, BatchSlot& slot, double scale_factor);
  template <class Fn>
  void forEachBatched(std::size_t count, Fn&& fn);
  [[nodiscard]] MhdPrimitiveState prolongedPrimitive(const ProlongCell& recipe,
                                                     const BatchSlot& slot,
                                                     std::uint64_t& fallbacks) const;

  // MHD-21A tiled execution.
  void setTiling(std::size_t tile_cells, std::size_t slot_count);
  [[nodiscard]] bool narrowTiling();
  [[nodiscard]] MhdPatchGeometry tileGeometry(const Tile& tile) const noexcept;
  // Per-lane largest slot shape of a patch: the patch itself, or its largest tile.
  [[nodiscard]] MhdPatchGeometry slotGeometry(const PatchRuntime& patch) const noexcept;
  [[nodiscard]] MhdPatchBoundary tileBoundary(const Tile& tile) const noexcept;
  void prepareTile(const Tile& tile, BatchSlot& slot, double scale_factor);
  void evaluateIdealTile(const Tile& tile, BatchSlot& slot, std::size_t stage, double weight,
                         double scale_factor, double hubble, bool expansion);
  void evaluateNonIdealEmfTile(const Tile& tile, BatchSlot& slot, MhdNonIdealOperatorKind kind,
                               double scale_factor);
  void applyNonIdealEnergyTile(const Tile& tile, BatchSlot& slot, double scale_factor);
  void applyPatchEdgeRules();

  // Reconciliation and overrides (collective).
  void reconcileGasRecords();
  void reconcileEnergyRecords();
  void reconcileEdges();
  void reconcileFaces(bool compare_only, double* max_mismatch);
  void applyItemsWrite(std::span<const Item> items, std::uint64_t phase_id);

  // Transaction.
  void ensureAllocated(const MhdLevelAdvanceOptions& options);
  void snapshotRollback();
  void restoreRollback() noexcept;
  void snapshotStage0(bool gas_all_lanes);
  // Pass 05 (M05-01): stage-0 gas lane (the rollback image itself in an
  // ideal-only interval, the separate stage-0 image otherwise).
  [[nodiscard]] std::span<const double> stage0GasLane(const PatchRuntime& patch,
                                                      std::size_t lane) const noexcept;
  [[nodiscard]] std::span<const double> stage0Energy(const PatchRuntime& patch) const noexcept;
  // Pass 06 (PERF single-patch RKL2 admission): when every local patch has
  // its own batch slot, the patch's RKL2 L(Y_0) EMF lives in three idle
  // y-normal signal lanes of that slot for the duration of one RKL2 cycle.
  [[nodiscard]] bool rklEmfLentFromSlots() const noexcept;
  // Lend (throws before swapping anything if a lane is too small) / return
  // (noexcept) the slot lanes.
  void lendRklEmf();
  void returnRklEmf() noexcept;
  void combineMagnetic(PatchRuntime& patch, double alpha, double beta);
  void applyCt(PatchRuntime& patch, const MhdEdgeEmfStorage& emf, double weight);

  // Operators.
  void idealStage(double alpha, double beta, double weight, double scale_factor,
                  double hubble, bool expansion, MhdStageCounters& counters,
                  MhdLevelAdvanceResult& result);
  void idealSsprk2(const MhdStageContext& interval, MhdStageCounters& counters,
                   MhdLevelAdvanceResult& result);
  [[nodiscard]] double evaluateNonIdealRate(MhdNonIdealOperatorKind kind, double scale_factor,
                              double time_weight,
                                            MhdTransportStageDiagnostics& diagnostics,
                                            MhdLevelAdvanceResult& result);
  void explicitNonIdealSubstep(MhdNonIdealOperatorKind kind, const MhdStageContext& sub,
                               MhdTransportStageDiagnostics& diagnostics,
                               MhdLevelAdvanceResult& result);
  void rkl2Cycle(const MhdStageContext& sub, std::int32_t stages,
                 MhdTransportStageDiagnostics& diagnostics, MhdLevelAdvanceResult& result);
  void diffusionHalf(const MhdStageContext& sub, MhdTransportStageDiagnostics& diagnostics,
                     MhdLevelAdvanceResult& result);
  void hallHalf(const MhdStageContext& sub, MhdTransportStageDiagnostics& diagnostics,
                MhdLevelAdvanceResult& result);
  void forecastNonIdeal(const MhdStageContext& interval,
                        MhdTransportStageDiagnostics& diagnostics, MhdLevelAdvanceResult& result,
                        bool enforce_caps);
  void validateAccepted(double scale_factor, MhdLevelAdvanceResult& result);
  void requireModeAdmitted(const MhdLevelAdvanceOptions& options) const;
  [[nodiscard]] std::span<double> faceLane(PatchRuntime& patch, std::size_t axis) noexcept;
  [[nodiscard]] std::span<const double> faceLane(const PatchRuntime& patch,
                                                 std::size_t axis) const noexcept;

  MhdNumericsPolicy m_policy;
  MhdStepOperator m_operator;
  MhdLevelDomain m_domain;
  MhdLevelStepperConfig m_config;
  MhdSerialHaloTransport m_serial_transport{};
  MhdHaloTransport* m_transport = nullptr;
  std::int32_t m_level_count = 1;
  std::int32_t m_max_level = 0;

  // The phase/topology leases outlive the arrays they cover.
  MhdMemoryAdmission m_admission{};
  core::MemoryReservation m_topology_reservation{};
  core::MemoryGovernor* m_admission_governor = nullptr;

  std::vector<TopoPatch> m_topo;                       // sorted (level, patch_id)
  std::vector<PatchRuntime> m_local;                   // caller order
  // Sparse spatial index per level: sorted (bin key, topo index).
  std::vector<std::vector<std::pair<std::array<std::int64_t, 3>, std::uint32_t>>> m_bins;
  std::vector<std::array<std::int64_t, 3>> m_bin_size;
  // Phase item lists (only items with a local source or a local destination).
  std::vector<Item> m_halo_items;          // remote-source halo values (exchange only)
  std::vector<Item> m_face_self_items;
  std::vector<Item> m_face_cross_items;
  std::vector<Item> m_edge_self_items;
  std::vector<Item> m_edge_cross_items;
  std::vector<Item> m_record_self_items;    // gas + energy share geometry
  std::vector<Item> m_record_cross_items;
  std::vector<Item> m_face_fine_items;
  std::vector<std::vector<Item>> m_edge_fine_items;   // by coarse level, descending use
  std::vector<Item> m_record_fine_items;
  // Energy-record variants (same geometry, one value per face).
  std::vector<Item> m_energy_self_items;
  std::vector<Item> m_energy_cross_items;
  std::vector<Item> m_energy_fine_items;
  std::uint64_t m_interface_face_count = 0U;

  std::vector<BatchSlot> m_slots;
  std::vector<Tile> m_tiles;           // MHD-21A: empty = whole patches
  std::size_t m_tile_cells = 0U;       // 0 = whole patches
  std::vector<double> m_exchange_scratch;
  CommunicationWorkspace m_communication;
  std::uint64_t m_communication_cap = 0U;
  std::uint64_t m_comm_peak_bytes = 0U;
  std::uint64_t m_phase_counter = 0U;
  std::uint64_t m_exchange_round_count = 0U;  // telemetry: rounds executed
  std::uint64_t m_bytes_sent = 0U;
  std::uint64_t m_bytes_received = 0U;
  std::uint64_t m_exchange_phases = 0U;
  double m_compare_max = 0.0;

  // Interval-scoped state.
  const MhdNonIdealRateOperator* m_nonideal = nullptr;
  bool m_track_integral = false;
  bool m_track_flux_integrals = false;
  bool m_stage0_aliases_rollback = false;  // pass 05: ideal-only interval
  bool m_track_mass_integrals = false;     // pass 05: composition producer
  // Pass 19: values per halo cell (9 primitives, + x = P / M_c with the
  // particle-closure lane). Fixed at construction.
  std::size_t m_cell_values = 9U;  // 9 gas, then closure, then cosmic rays
  [[nodiscard]] std::size_t crValueOffset() const noexcept {
    return m_config.particle_closure_lane ? 10U : 9U;
  }
  // options.particle_closure_inverse_mu of the current advance/forecast.
  std::function<double(std::size_t, std::size_t, double, double, double)> m_closure_inverse_mu{};
  void refreshStateDependentClosure(double scale_factor);
  void fillParticleClosureStart(const MhdLevelAdvanceOptions& options);
  void fillInteriorParticleClosure(std::size_t patch_index, BatchSlot& slot) const noexcept;
  bool m_allocated_mass_integrals = false;
  bool m_allocated_nonideal = false;
  bool m_allocated_super = false;
  bool m_allocated_integral = false;
  bool m_allocated_flux_integrals = false;
  double m_forecast_dt_diffusion = 0.0;
  double m_forecast_dt_hall = 0.0;
  std::int64_t m_interval_rkl_stages = 0;
  std::int64_t m_interval_hall_subcycles = 0;
  std::uint64_t m_directory_digest = 0U;
  MhdLevelAdvanceOptions m_admitted_mode{};
  bool m_admitted_nonideal = false;
  bool m_admitted_super = false;
  bool m_admission_committed = false;
};

}  // namespace cosmosim::mhd
