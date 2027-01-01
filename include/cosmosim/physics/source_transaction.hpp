#pragma once

// CHUI-RT-BH-AGN-REF-v1, shared contract B02: typed conservative source
// transactions for BH accretion/seeding/mergers, AGN injection and RT matter
// exchange (master design section 5; AGN companion section 3).
//
// Lifecycle (exactly once):
//   plan -> prepare (aggregate per recipient row, check identity, epoch,
//   finiteness, floors and positivity on a scratch image; NO state mutation)
//   -> validate (ledger closure of every plan against its declared source
//   increment) -> authorize (unanimous participant vote supplied by the
//   caller; a single-rank caller passes the local verdict) -> commit (apply
//   every aggregated row delta once, in ascending stable gas_cell_id order).
// A failed prepare/validate/authorize leaves canonical state untouched. A
// commit that is entered after authorization cannot fail for state reasons
// (prepare proved admissibility on the identical aggregated deltas); any
// exception thrown afterwards is a fatal internal error and the workflow must
// recover from the last committed checkpoint (no partial-continue path).
//
// Conservation convention (identical to MechanicalFeedbackDeposition::commit):
//   m' = m + dm,  p' = m v + dp,  E' = m (u + |v|^2/2) + dE_total,
//   v' = p'/m',   u' = (E' - |p'|^2/(2 m'))/m'.
// Withdrawal of a fraction f (dm = -f m, dp = -f p, dE = -f E) leaves u, v
// unchanged. Composition lanes are scaled (withdrawal) or incremented
// (injection) consistently with the element increments; the legacy total
// metal lane is updated when the composition sidecar is disabled.
// Magnetic face flux is never touched by a gas transaction (MHD owns it; the
// sink policy is recorded by the caller).
//
// Diagnostics use the actually committed increments, never requested ones.
//
// Pass 02 (A09) — independent donor authorization:
//  * A plan may declare a DonorImage: the donor's reservoir totals before and
//    after the event, computed by the donor OWNER from its own state (BH
//    engine record, pending budget, disk), never as the negative of the gas
//    delta. validate() checks after - before == source_increment component by
//    component (mass, momentum, energy, elements, angular momentum when
//    declared), that no declared non-negative reservoir is overdrawn, and the
//    donor owner version against an optional version provider (stale plans).
//  * Replay protection across batches/restarts: an optional cursor provider
//    returns the last COMMITTED interval of (source, channel); plans at or
//    before it are rejected (exactly-once event semantics; cursors persist in
//    the donor's restart truth, e.g. chui_bh_engine_v1 schema 2).
//  * Element closure is checked like mass; angular momentum when the plan
//    sets check_angular_momentum. Negative element increments are only legal
//    through withdrawal_fraction (lane-derived), never as free debits.
//  * Every container used by commit() is sized in prepare(): commit performs
//    no allocation after authorization (no-fail commit), and records the
//    pre-commit specific internal energy of each touched row so dependent
//    thermodynamic caches can be refreshed by the single refresh contract.
//  * RBA-F06: every plan declares a donor image or an owner-side check.

#include <array>
#include <compare>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "cosmosim/physics/baryon_composition.hpp"

namespace cosmosim::core {
class SimulationState;
}

namespace cosmosim::physics {

enum class SourceChannel : std::uint8_t {
  kBhAccretionWithdrawal = 0,
  kBhSeedConversion = 1,
  kBhMerger = 2,
  kBhDynamicalFrictionReaction = 3,
  kAgnThermal = 4,
  kAgnKinetic = 5,
  kAgnWind = 6,
  kAgnJet = 7,
  kAgnMagnetic = 8,
  kAgnNozzle = 9,
  kRtMatterExchange = 10,
};

[[nodiscard]] const char* sourceChannelLabel(SourceChannel channel) noexcept;

struct SourceTransactionId {
  std::uint64_t source_id = 0U;        // stable BH particle ID / patch ID / event key
  std::uint64_t interval_index = 0U;   // accepted source-interval ordinal
  SourceChannel channel = SourceChannel::kBhAccretionWithdrawal;
  std::uint32_t sequence = 0U;         // deterministic per (source, interval, channel)
  auto operator<=>(const SourceTransactionId&) const = default;
};

// Integrated conserved increment in canonical code units (mass_code,
// momentum mass_code*velocity_code, energy mass_code*velocity_code^2).
struct ConservedIncrement {
  double mass_code = 0.0;
  std::array<double, 3> momentum_code{};
  std::array<double, 3> angular_momentum_code{};  // about the declared source point
  double total_energy_code = 0.0;                 // thermal + kinetic (no rest mass)
  std::array<double, k_chemical_element_count> element_mass_code{};
  double metal_mass_code = 0.0;                   // legacy total-metal lane
  // C14: injected jet material (part of mass_code). Passive label, no ledger
  // of its own; ignored when the composition layout has no jet tracer lane.
  double jet_tracer_mass_code = 0.0;

  ConservedIncrement& operator+=(const ConservedIncrement& rhs);
  [[nodiscard]] ConservedIncrement negated() const;
};

// Signed increment for one recipient (or donor) gas cell, addressed by
// stable identity. `local_row` is a prepared cache validated against
// gas_cell_id in prepare(); it is never trusted across epochs.
struct GasCellIncrement {
  std::uint64_t gas_cell_id = 0U;
  std::uint32_t local_row = 0U;
  ConservedIncrement delta{};
  // Withdrawal fraction (0..1) when the increment is a uniform removal; the
  // composition sidecar row is then scaled by (1 - fraction) and the
  // element_mass_code/metal increments are derived from the lanes in
  // prepare() (the caller sets mass/momentum/energy consistently).
  double withdrawal_fraction = 0.0;
  // C14: a momentum jet pushed this cell, so all of the gas it held before the
  // deposit counts as jet material. Idempotent across overlapping sources.
  bool tag_jet_material = false;
};

// Donor reservoir totals (same units as ConservedIncrement) before/after the
// event, evaluated independently by the donor owner.
struct DonorImage {
  bool declared = false;
  std::uint64_t owner_version = 0U;  // donor version at planning (e.g. BH record event_sequence)
  ConservedIncrement before{};
  ConservedIncrement after{};
  // Reservoir components that must stay >= 0 after the event (overdraw).
  bool nonnegative_mass = true;
  bool nonnegative_energy = true;
  bool nonnegative_elements = true;
};

enum class TransactionPhase : std::uint8_t {
  kPlanned = 0,
  kPrepared = 1,
  kValidated = 2,
  kAuthorized = 3,
  kCommitted = 4,
  kRejected = 5,
};

struct SourceTransactionPlan {
  SourceTransactionId id{};
  std::uint64_t topology_epoch = 0U;   // SimulationState::cellIndexGeneration() at planning
  std::uint32_t owner_rank = 0U;
  double evaluation_scale_factor = 1.0;
  double intended_time_code = 0.0;
  std::vector<GasCellIncrement> cells;
  // Increment received by the source object (BH / disk / pending budget /
  // radiation) so that sum(cells) + source_increment == external_increment.
  ConservedIncrement source_increment{};
  // Explicitly declared external budget (e.g. AGN energy drawn from the BH
  // engine ledger, radiation energy absorbed). Zero for closed transfers.
  ConservedIncrement external_increment{};
  // Pass 02 (A09): independent donor image and closure options.
  DonorImage donor{};
  // RBA-F06: source_increment is often derived from the negated gas delta, so
  // its ledger closure alone cannot fail. validate() refuses a plan that
  // neither declares a donor image nor is owner_gated: the producer checks the
  // source owner's staged postimage itself, before the commit vote.
  bool owner_gated = false;
  bool check_angular_momentum = false;
  // Tolerances (relative to the transferred magnitude, with absolute floors).
  double relative_tolerance = 1.0e-12;
  std::uint64_t reserved_scratch_bytes = 0U;
};

struct TransactionFloors {
  double mass_floor_code = 1.0e-20;
  double specific_internal_energy_floor_code = 0.0;
};

struct SourceTransactionReport {
  TransactionPhase phase = TransactionPhase::kPlanned;
  std::string failure;               // empty unless rejected
  std::uint64_t plans = 0U;
  std::uint64_t touched_rows = 0U;
  ConservedIncrement committed_to_gas{};      // actual summed gas increments
  ConservedIncrement committed_to_sources{};  // actual summed source increments
  double max_relative_closure_residual = 0.0;
};

// Pass 02 (A09): independent donor check shared by single-rank batches and
// owner-side distributed checks (AGN owner gate, RT emission receipts).
// Returns false when after - before != received_by_source (relative residual
// > tolerance, all components incl. elements and angular momentum) or a
// declared non-negative reservoir is overdrawn.
[[nodiscard]] bool donorImageCloses(const DonorImage& donor, const ConservedIncrement& received_by_source,
                                    double relative_tolerance, double* residual = nullptr,
                                    std::string* failure = nullptr);

// Pre-commit thermodynamic input of a touched row (A10 / A09 no-fail commit).
struct SourceTouchedRow {
  std::uint32_t row = 0U;
  double internal_energy_before_code = 0.0;
};

// Optional authorities consulted by prepare() (pure reads).
using SourceReplayCursorProvider =
    std::function<bool(std::uint64_t source_id, SourceChannel channel, std::uint64_t& last_committed_interval)>;
using SourceDonorVersionProvider = std::function<bool(std::uint64_t source_id, std::uint64_t& current_version)>;

// Deterministic batch of plans sharing one legal mutation epoch.
class SourceTransactionBatch {
 public:
  explicit SourceTransactionBatch(TransactionFloors floors = {});

  // Pass 02 (A09): replay cursor and donor version authorities (optional).
  void setReplayCursorProvider(SourceReplayCursorProvider provider) { m_cursor = std::move(provider); }
  void setDonorVersionProvider(SourceDonorVersionProvider provider) { m_version = std::move(provider); }

  // Bytes one recipient cell occupies from planning to commit: its entry in a
  // plan, its row in prepare() (built, then merged) and its commit records.
  // Producers reserve this before they build their plans.
  [[nodiscard]] static std::size_t bytesPerRecipient() noexcept;

  void add(SourceTransactionPlan plan);
  [[nodiscard]] std::size_t size() const noexcept { return m_plans.size(); }
  [[nodiscard]] std::span<const SourceTransactionPlan> plans() const noexcept { return m_plans; }
  [[nodiscard]] TransactionPhase phase() const noexcept { return m_phase; }

  // Rows commit() will touch; valid after prepare(). Callers reserve their own
  // row lists with it before the commit vote.
  [[nodiscard]] std::size_t preparedRowCount() const noexcept { return m_rows.size(); }

  // Pure checks; returns false (and sets the report failure) on rejection.
  [[nodiscard]] bool prepare(const core::SimulationState& state);
  [[nodiscard]] bool validate();
  // `participants_agree` is the caller-supplied unanimous vote (allreduce of
  // the local verdict). Passing false rejects the batch on every rank.
  [[nodiscard]] bool authorize(bool participants_agree);
  // Apply aggregated deltas exactly once; returns touched rows (sorted).
  std::vector<std::uint32_t> commit(core::SimulationState& state);

  [[nodiscard]] const SourceTransactionReport& report() const noexcept { return m_report; }
  // Rows touched by the last commit with their pre-commit specific internal
  // energy (sorted by row; storage sized in prepare()).
  [[nodiscard]] std::span<const SourceTouchedRow> touchedRows() const noexcept { return m_touched_rows; }

 private:
  struct RowAggregate {
    std::uint64_t gas_cell_id = 0U;
    std::uint32_t row = 0U;
    ConservedIncrement delta{};
    double retained_fraction = 1.0;  // product of (1 - withdrawal_fraction)
    bool tag_jet_material = false;
  };
  void reject(std::string reason);

  TransactionFloors m_floors;
  SourceReplayCursorProvider m_cursor;
  SourceDonorVersionProvider m_version;
  std::vector<SourceTransactionPlan> m_plans;
  std::vector<RowAggregate> m_rows;
  std::optional<CompositionLayout> m_layout;     // built in prepare(): commit() does not allocate
  std::vector<std::uint32_t> m_touched;          // sized in prepare()
  std::vector<SourceTouchedRow> m_touched_rows;  // sized in prepare()
  TransactionPhase m_phase = TransactionPhase::kPlanned;
  SourceTransactionReport m_report;
};

}  // namespace cosmosim::physics
