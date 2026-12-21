#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace cosmosim::core {

class NodeMemoryPool;

// A requested allocation would exceed the configured hard ceiling.
// Only this rejection, not allocation failure or invalid scientific state,
// may be interpreted as a reason to defer best-effort optional work.
class MemoryAdmissionError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class MemoryClass : std::uint8_t {
  kCanonicalPersistent = 0,
  kPersistentCache = 1,
  kPhaseResident = 2,
  kScratchArena = 3,
  kCommunication = 4,
  kDiagnostic = 5,
  kExternalRuntime = 6,
  kCount = 7,
};

enum class MemoryPressure : std::uint8_t {
  kGreen = 0,
  kAmber = 1,
  kRed = 2,
  kTrip = 3,
};

[[nodiscard]] std::size_t memoryClassIndex(MemoryClass memory_class) noexcept;
[[nodiscard]] std::string_view memoryClassLabel(MemoryClass memory_class) noexcept;
[[nodiscard]] std::string_view memoryPressureLabel(MemoryPressure pressure) noexcept;

// Checked helpers are public because memory-policy construction occurs at the
// workflow composition boundary as well as inside the governor itself.
[[nodiscard]] std::uint64_t checkedMemoryBytesAdd(
    std::uint64_t lhs,
    std::uint64_t rhs,
    std::string_view context);
// Corrective pass 04: checked product for element-count x element-size
// admission arithmetic (throws std::overflow_error).
[[nodiscard]] std::uint64_t checkedMemoryBytesMultiply(
    std::uint64_t lhs,
    std::uint64_t rhs,
    std::string_view context);

struct MemoryGovernorPolicy {
  // Zero preserves the repository's existing unlimited process-budget
  // semantics. Accounting and high-water telemetry remain active.
  std::uint64_t hard_limit_bytes = 0U;
  // Opaque library/runtime memory that is intentionally reserved outside
  // CHUI-owned container accounting (MPI/FFTW/HDF5/allocator/backend).
  std::uint64_t external_runtime_reserve_bytes = 0U;
  // Known owned staging that policy permits to overlap the resident runtime
  // even though it is not yet a governed physical allocation in M1B.
  std::uint64_t planned_overlap_reserve_bytes = 0U;
  // Must match parallel.process_memory_safety_margin_fraction. The governor
  // applies the same multiplicative rule as the pre-run DMO process estimate.
  double safety_margin_fraction = 0.0;
  // Internal policy only; no second user-visible configuration surface.
  std::uint16_t amber_basis_points = 8500U;
  std::uint16_t red_basis_points = 9500U;
};

struct DeterministicBatchSizingPolicy {
  std::uint64_t requested_max_items = 1U;
  std::uint64_t bytes_per_item = 1U;
  // Bytes that must coexist with the selected batch (for example a spatial
  // index rebuild or the opposite-direction communication buffer).
  std::uint64_t fixed_reserve_bytes = 0U;
  std::uint64_t minimum_items = 1U;
  std::uint64_t alignment_items = 1U;
  // Fraction of currently reported headroom this kernel may consume. 10000
  // means all available headroom; communication paths commonly use 5000 so
  // send and receive sides can coexist deterministically.
  std::uint16_t headroom_use_basis_points = 10000U;
};

struct DeterministicBatchSizingResult {
  std::uint64_t selected_items = 0U;
  std::uint64_t selected_bytes = 0U;
  std::uint64_t usable_headroom_bytes = 0U;
  bool constrained_by_headroom = false;
};

// A reusable workspace is already charged to the governor when retained.
// Growing a vector requires the entire replacement allocation to coexist
// with its old capacity. A temporary workspace has retained_capacity_items=0.
struct DeterministicBatchWorkspace {
  std::uint64_t bytes_per_item = 0U;
  std::uint64_t retained_capacity_items = 0U;
};

struct MemoryGovernorSnapshot {
  std::uint64_t hard_limit_bytes = 0U;
  std::uint64_t baseline_owned_bytes = 0U;
  std::uint64_t external_runtime_reserve_bytes = 0U;
  std::uint64_t planned_overlap_reserve_bytes = 0U;
  std::uint64_t committed_bytes = 0U;
  std::uint64_t reserved_bytes = 0U;
  // Raw accounted demand before the configured multiplicative safety margin.
  std::uint64_t accounted_bytes = 0U;
  // Accounted demand after applying the same safety-margin rule used by
  // pre-run process memory estimation.
  std::uint64_t safety_adjusted_accounted_bytes = 0U;
  // Additional raw bytes that can be admitted while preserving the safety
  // margin. Unlimited mode reports UINT64_MAX.
  std::uint64_t headroom_bytes = 0U;
  std::uint64_t peak_committed_bytes = 0U;
  std::uint64_t peak_reserved_bytes = 0U;
  std::uint64_t peak_accounted_bytes = 0U;
  std::uint64_t rejection_count = 0U;
  MemoryPressure pressure = MemoryPressure::kGreen;
  std::array<std::uint64_t, static_cast<std::size_t>(MemoryClass::kCount)>
      committed_by_class{};
  std::array<std::uint64_t, static_cast<std::size_t>(MemoryClass::kCount)>
      reserved_by_class{};
};

// Bounded per-owner telemetry. The governor keeps at most
// k_memory_owner_telemetry_slots distinct owner labels (first come, first
// served); later labels are aggregated in the final "<other>" slot, so the
// table never grows and reservation never allocates for telemetry.
inline constexpr std::size_t k_memory_owner_telemetry_slots = 64U;
inline constexpr std::size_t k_memory_owner_label_capacity = 63U;

struct MemoryOwnerTelemetry {
  std::string label;
  // Reserved + committed bytes currently live for this owner.
  std::uint64_t live_bytes = 0U;
  std::uint64_t peak_live_bytes = 0U;
  std::uint64_t reservation_count = 0U;
  std::uint64_t rejection_count = 0U;
};

[[nodiscard]] DeterministicBatchSizingResult selectDeterministicBatchSize(
    const MemoryGovernorSnapshot& snapshot,
    const DeterministicBatchSizingPolicy& policy);

// Deterministic multi-workspace sizing. selected_bytes is the incremental
// replacement/temporary allocation requirement, excluding fixed_reserve_bytes.
// The caller must hold the corresponding physical reservations until release.
[[nodiscard]] DeterministicBatchSizingResult selectDeterministicBatchSizeForWorkspaces(
    const MemoryGovernorSnapshot& snapshot,
    const DeterministicBatchSizingPolicy& policy,
    std::span<const DeterministicBatchWorkspace> workspaces);

class MemoryGovernor;

class MemoryReservation final {
 public:
  MemoryReservation() noexcept = default;
  ~MemoryReservation() noexcept;

  MemoryReservation(const MemoryReservation&) = delete;
  MemoryReservation& operator=(const MemoryReservation&) = delete;

  MemoryReservation(MemoryReservation&& other) noexcept;
  MemoryReservation& operator=(MemoryReservation&& other) noexcept;

  [[nodiscard]] bool valid() const noexcept;
  [[nodiscard]] bool pending() const noexcept;
  [[nodiscard]] bool committed() const noexcept;
  [[nodiscard]] std::uint64_t bytes() const noexcept;
  [[nodiscard]] MemoryClass memoryClass() const noexcept;
  [[nodiscard]] bool covers(const MemoryGovernor& governor, MemoryClass memory_class,
                            std::uint64_t bytes) const noexcept;

  // Transitions a pending reservation into physical commitment. Calling this
  // more than once is a logic error.
  void commit();
  // Atomically replaces the governor baseline with the caller-measured retained
  // capacity and releases this committed reservation under the same governor
  // lock. This transfers accounting authority without a transient double-count
  // or unaccounted gap when phase allocations become retained cache/state.
  void reconcileBaselineOwnedAndRelease(std::uint64_t baseline_owned_bytes);
  // Explicit release is idempotent. Destruction after release is harmless.
  // Pass 17A1 (M16-06): while a PreparedBaselineTransfer borrows this
  // reservation it is pinned; releasing, moving from/into or destroying a
  // pinned reservation is a lifetime contract violation and terminates
  // (these operations are noexcept and a silent release would let the
  // prepared token publish against freed accounting).
  void release() noexcept;
  // Pass 18C1 (R18-01): infallible post-publication fallback. When the exact
  // retained measure of storage that is ALREADY published cannot be
  // computed (allocation or arithmetic failure after a collective commit),
  // the committed charge is moved into the baseline under the governor lock
  // (a relabel: accounted, node and limit totals are unchanged; no
  // validation, acquisition, allocation or throw). Accounting stays
  // conservative (over-charged by at most the unused balance) and published
  // storage is never left uncharged. A pending lease is simply released; a
  // pinned lease terminates (as release() does).
  void retainInBaselineAfterPublication() noexcept;
  // Pass 18C3 (R18-08, M10-04): shrink a held lease in place to `bytes`
  // without a release/reacquire gap. The difference is returned to the
  // governor (owner, node-pool and class totals) under the governor lock; the
  // lease stays held at the smaller size in its current pending/committed
  // state. A request that is not smaller is a no-op; `bytes == 0` releases.
  // Callers shrink only after the storage it covers can no longer exceed the
  // new size (the lease must still outlive the allocation). A pinned lease
  // terminates (as release() does).
  void shrinkTo(std::uint64_t bytes) noexcept;
  [[nodiscard]] bool pinnedByPreparedTransfer() const noexcept { return m_pinned_by_transfer; }

 private:
  friend class MemoryGovernor;
  enum class State : std::uint8_t {
    kInert = 0,
    kPending = 1,
    kCommitted = 2,
    kReleased = 3,
  };

  MemoryReservation(
      MemoryGovernor* governor,
      MemoryClass memory_class,
      std::uint64_t bytes,
      std::uint16_t owner_slot) noexcept;

  MemoryGovernor* m_governor = nullptr;
  MemoryClass m_memory_class = MemoryClass::kCanonicalPersistent;
  std::uint64_t m_bytes = 0U;
  State m_state = State::kInert;
  std::uint16_t m_owner_slot = 0U;
  bool m_pinned_by_transfer = false;
};

// Prepared under the governor lock after every replacement allocation is
// admitted. While live it excludes other baseline publications, but normal
// reservations can proceed. Publish only after the replaced storage is gone.
// Pass 17A1 (M16-06) lifetime contract: a token from prepareBaselineCommit
// owns its replacement lease and releases it when cancelled (destroyed
// unpublished); declare the token BEFORE the protected candidate storage so
// the storage is destroyed first. A token from prepareBaselineTransfer
// borrows and pins its lease; the lease must outlive the token (enforced:
// see MemoryReservation::release) and is unpinned on publish or cancel.
class PreparedBaselineCommit {
 public:
  PreparedBaselineCommit() noexcept = default;
  ~PreparedBaselineCommit() noexcept;
  PreparedBaselineCommit(PreparedBaselineCommit&& other) noexcept;
  PreparedBaselineCommit& operator=(PreparedBaselineCommit&&) = delete;
  PreparedBaselineCommit(const PreparedBaselineCommit&) = delete;
  PreparedBaselineCommit& operator=(const PreparedBaselineCommit&) = delete;
  void publish() noexcept;

 private:
  friend class MemoryGovernor;
  PreparedBaselineCommit(MemoryGovernor& governor, std::uint64_t bytes,
                         MemoryReservation&& replacement) noexcept;
  MemoryGovernor* m_governor = nullptr;
  std::uint64_t m_baseline_bytes = 0U;
  MemoryReservation m_replacement;
  MemoryReservation* m_borrowed_replacement = nullptr;
};

class MemoryGovernor final {
 public:
  explicit MemoryGovernor(MemoryGovernorPolicy policy = {});
  // Returns any bytes still held in an attached node pool.
  ~MemoryGovernor();

  MemoryGovernor(const MemoryGovernor&) = delete;
  MemoryGovernor& operator=(const MemoryGovernor&) = delete;
  MemoryGovernor(MemoryGovernor&&) = delete;
  MemoryGovernor& operator=(MemoryGovernor&&) = delete;

  [[nodiscard]] MemoryReservation reserve(
      MemoryClass memory_class,
      std::uint64_t requested_bytes,
      std::string_view owner);

  // Best-effort admission for OPTIONAL work (sampled diagnostics such as the
  // C04 shadow). Identical to reserve() except that it is refused
  // (MemoryAdmissionError) unless the prospective safety-adjusted total stays
  // strictly inside the GREEN band (below the amber threshold) of a finite
  // hard limit, so optional work never consumes the headroom band that
  // mandatory physics may still need in the same stage (v10 §5.1/§5.2).
  // Unlimited policies behave like reserve(). The node pool still applies.
  [[nodiscard]] MemoryReservation reserveBestEffort(
      MemoryClass memory_class,
      std::uint64_t requested_bytes,
      std::string_view owner);

  // Optional-work reclaimer (at most one per governor). When reserve() of any
  // class other than kDiagnostic would be refused, the governor calls the
  // reclaimer OUTSIDE its lock (only on the thread that registered it, never
  // re-entrantly) and retries the reservation once if it released anything.
  // The reclaimer must only drop best-effort reservations, must not reserve
  // and must not communicate; it returns the bytes it released. Rejections
  // that trigger a successful reclaim are still counted.
  using BestEffortReclaimer = std::function<std::uint64_t()>;
  void setBestEffortReclaimer(BestEffortReclaimer reclaimer, std::thread::id owner_thread);
  void clearBestEffortReclaimer() noexcept;
  [[nodiscard]] std::uint64_t bestEffortReclaimCount() const;

  // Reconciles physical memory already owned outside governor-managed
  // commitments. Callers must exclude MemoryEntry ranges flagged as governed
  // commitments, otherwise the same byte range would be double-counted.
  void setBaselineOwnedBytes(std::uint64_t baseline_owned_bytes);
  // Pass 11 (M10-09): two-phase baseline publication for collective
  // transactions. validateBaselineOwnedBytes performs every checked
  // computation setBaselineOwnedBytes would perform (and throws on overflow)
  // WITHOUT mutating the governor; it is called inside a collectively agreed
  // stage. publishValidatedBaselineOwnedBytes is the no-throw commit used
  // after global acceptance: it performs the same update with saturating
  // high-water arithmetic. Committed/reserved bytes may only DECREASE between
  // the two calls (lease releases), so a validated value cannot overflow at
  // publication.
  void validateBaselineOwnedBytes(std::uint64_t baseline_owned_bytes) const;
  void publishValidatedBaselineOwnedBytes(std::uint64_t baseline_owned_bytes) noexcept;

  // Unlike measured-resident reconciliation, this never force-acquires
  // node capacity. The existing baseline plus committed replacement lease
  // must already cover the result. The check also verifies current peak
  // coexistence against process and node hard limits.
  [[nodiscard]] PreparedBaselineCommit prepareBaselineCommit(
      std::uint64_t baseline_owned_bytes, MemoryReservation&& replacement = {});
  // Transfer only the net growth. The borrowed lease retains its unused
  // balance for still-live workspace and must outlive the token; it is
  // pinned until the token is published or destroyed. A lease that is
  // already pinned by another token is rejected (std::logic_error).
  [[nodiscard]] PreparedBaselineCommit prepareBaselineTransfer(
      std::uint64_t baseline_owned_bytes, MemoryReservation& replacement);
  // Candidate scope cleanup after its private allocations have been freed.
  // This operation may only reduce the current physical baseline.
  void retireCandidateBaseline(std::uint64_t previous_baseline) noexcept;

  [[nodiscard]] MemoryGovernorSnapshot snapshot() const;
  // Advisory process-and-node credit. reserve() is the authority under contention.
  [[nodiscard]] std::uint64_t availableAdmissionBytes() const;
  [[nodiscard]] const MemoryGovernorPolicy& policy() const noexcept;
  // Diagnostic-boundary copy of the bounded per-owner table (allocates the
  // returned vector; never call from a hot path).
  [[nodiscard]] std::vector<MemoryOwnerTelemetry> ownerTelemetry() const;

  // Attach a node-shared accounting pool (shared_pool admission). From then
  // on every governed byte of this rank (baseline + external/overlap reserves
  // + reservations) is also held in the pool, so co-located ranks can never
  // jointly exceed the pool capacity. Attaching acquires the currently
  // accounted bytes and throws MemoryAdmissionError if the pool cannot hold
  // them. The pool must outlive the governor or be detached first; detach
  // returns every held byte. Not thread-safe against concurrent attach.
  void attachNodePool(NodeMemoryPool* pool);
  void detachNodePool() noexcept;
  [[nodiscard]] std::uint64_t nodePoolHeldBytes() const;

 private:
  friend class MemoryReservation;
  friend class PreparedBaselineCommit;
  void publishPreparedCommit(PreparedBaselineCommit& prepared) noexcept;
  void cancelPreparedCommit(PreparedBaselineCommit& prepared) noexcept;
  void requireBaselinePublicationAvailableLocked() const;
  void validateCommitCoverageLocked(std::uint64_t baseline_owned_bytes,
                                    const MemoryReservation& replacement);

  struct OwnerSlot {
    std::array<char, k_memory_owner_label_capacity + 1U> label{};
    std::uint64_t live_bytes = 0U;
    std::uint64_t peak_live_bytes = 0U;
    std::uint64_t reservation_count = 0U;
    std::uint64_t rejection_count = 0U;
    bool used = false;
  };

  [[nodiscard]] MemoryReservation reserveImpl(
      MemoryClass memory_class, std::uint64_t requested_bytes, std::string_view owner, bool best_effort);
  [[nodiscard]] std::uint16_t ownerSlotLocked(std::string_view owner) noexcept;
  void releaseOwnerBytesLocked(std::uint16_t owner_slot, std::uint64_t bytes) noexcept;
  void releaseNodePoolBytesLocked(std::uint64_t bytes) noexcept;
  void adjustNodePoolForBaselineLocked(std::uint64_t old_baseline, std::uint64_t new_baseline) noexcept;
  void commitReservation(MemoryClass memory_class, std::uint64_t bytes);
  void releasePendingReservation(
      MemoryClass memory_class, std::uint64_t bytes, std::uint16_t owner_slot) noexcept;
  void releaseCommittedReservation(
      MemoryClass memory_class, std::uint64_t bytes, std::uint16_t owner_slot) noexcept;
  void retainCommittedReservationInBaseline(
      MemoryClass memory_class, std::uint64_t bytes, std::uint16_t owner_slot) noexcept;
  void reconcileBaselineAndReleaseCommittedReservation(
      MemoryClass memory_class,
      std::uint64_t bytes,
      std::uint64_t baseline_owned_bytes,
      std::uint16_t owner_slot);

  [[nodiscard]] std::uint64_t rawAccountedBytesLocked() const;
  [[nodiscard]] std::uint64_t safetyAdjustedBytes(std::uint64_t raw_bytes) const;
  [[nodiscard]] std::uint64_t headroomBytesLocked(std::uint64_t raw_bytes) const;
  [[nodiscard]] MemoryPressure pressureForAdjustedBytes(
      std::uint64_t adjusted_bytes) const noexcept;
  void updatePeakAccountedLocked();

  MemoryGovernorPolicy m_policy;
  mutable std::mutex m_mutex;
  std::uint64_t m_baseline_owned_bytes = 0U;
  bool m_baseline_commit_pending = false;
  std::uint64_t m_committed_bytes = 0U;
  std::uint64_t m_reserved_bytes = 0U;
  std::uint64_t m_peak_committed_bytes = 0U;
  std::uint64_t m_peak_reserved_bytes = 0U;
  std::uint64_t m_peak_accounted_bytes = 0U;
  std::uint64_t m_rejection_count = 0U;
  std::array<std::uint64_t, static_cast<std::size_t>(MemoryClass::kCount)>
      m_committed_by_class{};
  std::array<std::uint64_t, static_cast<std::size_t>(MemoryClass::kCount)>
      m_reserved_by_class{};
  std::array<OwnerSlot, k_memory_owner_telemetry_slots> m_owner_slots{};
  NodeMemoryPool* m_node_pool = nullptr;
  std::uint64_t m_node_pool_held_bytes = 0U;
  BestEffortReclaimer m_reclaimer;
  std::thread::id m_reclaimer_thread{};
  bool m_reclaiming = false;
  std::uint64_t m_reclaim_count = 0U;
};

}  // namespace cosmosim::core
