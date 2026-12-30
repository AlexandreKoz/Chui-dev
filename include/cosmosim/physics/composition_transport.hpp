#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "cosmosim/core/gas_composition_sidecar.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"

namespace cosmosim::core {
class SimulationState;
class MemoryGovernor;
}

namespace cosmosim::physics {

// ---------------------------------------------------------------------------
// Conservative composition advection (CHUI Part 2).
//
// Update law (consistent multi-fluid advection, Plewa & Mueller 1999, A&A
// 342, 179, first-order donor concentration): for every final hydro face with
// mass transfer dm (owner -> neighbor), each extensive lane s moves
//     dM_s = dm * X_s(donor),   X_s = M_s / sum_e,d M   (step-start state)
// with donor = owner if dm >= 0 else neighbor. Because sum_s X_s = 1 over the
// element+dust lanes, the composition mass changes by exactly the hydro mass
// transfer, so composition and gas mass stay consistent; every lane is
// conserved face by face (antisymmetric pairs). The SGS energy lane is
// advected the same way with X = E_sgs / M (specific SGS energy).
//
// Ownership of a face update:
//  * real/real (incl. periodic wrapped targets): both sides updated here.
//  * real/ghost: only the real side; the neighbouring patch updates its own
//    cell from its own advance (same-level faces carry identical fluxes).
//  * AMR coarse register faces (role kCoarse): the coarse side is NOT updated
//    from the coarse flux; the fine patch's kFine faces apply the mirrored
//    transfer to the coarse cell (coarse_gas_cell_id). This is the
//    composition reflux: the coarse cell receives exactly the fine-face
//    transfers, so lanes are conserved across coarse/fine interfaces.
//  * imported MPI ghosts / remote AMR sources: FAIL CLOSED (Part 3 owns
//    distributed composition ghosts); a precise diagnostic is thrown.
// Deferred application: records are applied once at stage end with the
// step-start donor fractions, so patch iteration order cannot change results.
// Positivity: an outflow never exceeds the donor mass under the hydro CFL;
// the apply step verifies non-negativity and refuses (throws) otherwise.
// Operator split with level-clock sources (patch 51, T02): under recursive
// AMR the composition sidecar is advanced by level-local chemistry and
// element diffusion DURING the hierarchy sweep, while this accumulator is
// prepared once after it. Donor fractions are read at prepare time (the
// current, post-source sidecar, locally and for remote donors), so the
// composition frame sees  [sources + diffusion]  then  [advection]  with
// consistent fractions (a Lie split of the composition operator; hydro mass
// itself is advanced by the solver). Admissibility of that order: element
// diffusion conserves each cell's composition gas mass exactly (sum of
// fractions = 1 on both sides of every face) and, under its stable
// subcycle, keeps every fraction inside the range of its face neighbours
// (discrete maximum principle). The outflow of lane s from donor d is
// F_d X_s,d <= M_s,d whenever F_d <= M_d, a condition on the hydro mass
// only, identical before and after diffusion; diffusion therefore cannot
// create a negative lane here. The remaining condition (cumulative outflow
// of the deferred interval <= donor composition mass) is the deferred
// donor-cell CFL contract, checked exactly in validatePrepared and refused
// collectively before any commit (no clamp, no partial publication).
// ---------------------------------------------------------------------------
// Pass 09 (M07-10): relative composition/gas mass mismatch admitted as a
// round-off correction at a final (stage-B) commit. Anything larger is a
// transport defect or an unbudgeted floor and is REJECTED by
// validatePrepared() before mutation (never hidden by normalization).
inline constexpr double k_composition_reconcile_tolerance = 1.0e-10;
// Pass 19 (M07-10): admissible |factor - 1| of a round-off normalization.
// The strict check bounds |comp - mass| / max(comp, mass) by the reconcile
// tolerance, so mass / comp - 1 <= tol / (1 - tol) < 2 tol.
inline constexpr double k_composition_normalization_band = 2.0 * k_composition_reconcile_tolerance;
static_assert(k_composition_normalization_band == core::GasCompositionSidecar::k_roundoff_normalization_band,
              "composition round-off band must match the core sidecar default");
// Negative transported values above -1e-12 x cell mass are clipped to zero
// and ACCOUNTED; anything more negative is rejected by validatePrepared().
inline constexpr double k_composition_clip_tolerance = 1.0e-12;

struct CompositionTransportCommitReport {
  double max_relative_mismatch = 0.0;   // before reconciliation
  double reconciled_mass_code = 0.0;    // signed mass added to match hydro
  std::uint64_t reconciled_rows = 0U;   // rows with mismatch > 1e-10 (always 0 after pass 09)
  // Pass 09 (M07-10): explicit positivity ledger (mass removed by clipping
  // round-off negatives to zero; counted per value).
  double positivity_clipped_mass_code = 0.0;
  std::uint64_t positivity_clipped_values = 0U;
  // Pass 19 (M07-10): reconciliation ledger split by direction. Withdrawals
  // (factor < 1) use scaleRow; gains (factor > 1) are admitted only as the
  // bounded round-off normalization (anything larger is refused by
  // validatePrepared() before mutation, strict or legacy). Each reconciled
  // row is scaled by ONE factor across every lane, so species/ionization
  // ratios (and therefore charge per unit mass and the particle closure mu)
  // are invariant; the signed species-lane mass change is recorded here and
  // the element/dust changes enter the element budget.
  double withdrawn_mass_code = 0.0;            // <= 0, sum over factor < 1 rows
  double roundoff_normalized_mass_code = 0.0;  // >= 0, sum over factor > 1 rows
  std::uint64_t roundoff_normalized_rows = 0U;
  double reconciled_species_mass_code = 0.0;   // signed species-lane change
};

class CompositionFluxAccumulator final : public hydro::HydroFaceMassFluxSink {
 public:
  static constexpr std::uint32_t k_unresolved = std::numeric_limits<std::uint32_t>::max();

  explicit CompositionFluxAccumulator(const core::SimulationState& state);

  // Begin one patch advance. dense_row_by_real_cell maps the geometry's real
  // rows [0, cellCount) to SimulationState dense rows. Ghost rows are resolved
  // through ghost_origin_gas_cell_id (indexed by ghost slot; 0 = use owner).
  void beginAdvance(const hydro::HydroPatchGeometry& geometry,
                    std::span<const std::uint32_t> dense_row_by_real_cell,
                    std::span<const std::uint64_t> ghost_origin_gas_cell_id_by_slot) override;
  void endAdvance() noexcept override;

  void recordFaceMassTransfer(std::size_t face_index, std::size_t owner_cell,
                              std::size_t neighbor_cell, double mass_transfer_code) override;

  // Pass 05 (M03-02/M04-02): the same face transfer for a producer that is
  // not a hydro::HydroPatchGeometry sweep - the MHD level stepper, whose
  // accepted SSPRK2-weighted face mass integrals are already reconciled
  // between owners (identical value on both sides of a shared face) and
  // across coarse/fine interfaces. Each side is EITHER a dense local row OR
  // the stable gas_cell_id of a remote cell; `update` says whether this
  // record changes that side (same-level patch-boundary faces update only the
  // recording side, fine faces of a coarse/fine interface also update the
  // coarse cell, a coarse face covered by fine faces is not recorded). The
  // donor is the owner side for mass >= 0, else the neighbour side, with the
  // step-start (SSPRK2 stage-0) fractions - the same update law as above.
  struct ResolvedSide {
    std::uint32_t row = k_unresolved;
    std::uint64_t remote_id = 0U;
    bool update = false;
  };
  void recordResolvedTransfer(const ResolvedSide& owner, const ResolvedSide& neighbor,
                              double mass_owner_to_neighbor_code);

  // Two-phase application, usable inside StageTransaction:
  //  prepare(): may throw; builds the lane deltas from the UNMODIFIED
  //    step-start sidecar and validates positivity. No state mutation.
  //  commit(): adds the deltas, then reconciles each row with the hydro cell
  //    mass (density-floor mass or round-off) by scaling with the row's own
  //    composition; the reconciled mass is ledgered in the report.
  void prepare(const core::SimulationState& state);

  // CHUI Part 3 distributed composition (see parallel/composition_exchange.hpp).
  // Sorted unique stable ids of remote (non-local) cells that are donors or
  // conservative targets of recorded face transfers.
  [[nodiscard]] std::vector<std::uint64_t> requiredRemoteDonorIds() const;
  // Remote sides of the borrowed records, duplicates included, counted without
  // allocating: the exact capacity requiredRemoteDonorIds() reserves, so a
  // caller can admit that memory first.
  [[nodiscard]] std::size_t remoteDonorReferenceCount() const noexcept;
  // A14: the same ids in a list that never holds more than
  // min(references, 2 x remote_cell_count) entries. Face records repeat an id
  // once per stage and subcycle, so the reference count is not bounded by the
  // geometry; the distinct remote cells are. Throws if the records name more
  // distinct ids than remote_cell_count.
  [[nodiscard]] std::vector<std::uint64_t> requiredRemoteDonorIds(std::size_t remote_cell_count) const;
  // Bytes of that list plus, per distinct donor, one request record of
  // request_record_bytes and the retained remote rows (remoteCellBytes).
  [[nodiscard]] static std::uint64_t remoteDonorListBytes(std::size_t references, std::size_t remote_cell_count,
                                                          std::size_t lanes, std::size_t request_record_bytes);
  // Admits remoteDonorListBytes() before any of it is allocated: refused
  // (std::runtime_error) above limit_bytes, and reserved from the governor.
  [[nodiscard]] core::MemoryReservation admitRemoteDonorList(std::size_t remote_cell_count, std::size_t lanes,
                                                             std::size_t request_record_bytes,
                                                             std::uint64_t limit_bytes,
                                                             core::MemoryGovernor* governor) const;
  // Remote donor lane mass fractions (row-major, `lanes` per id, ids sorted
  // unique). Must cover every id returned by requiredRemoteDonorIds() whose
  // side is a donor; a missing donor fails closed in prepare.
  void setRemoteDonorFractions(std::span<const std::uint64_t> sorted_ids,
                               std::span<const double> fractions_row_major,
                               std::size_t lanes);
  // Pass 20B: in-place form for bounded streaming. Takes the sorted unique
  // donor ids and returns the lanes-wide rows to fill (initially NaN).
  [[nodiscard]] std::span<double> beginRemoteDonorFractions(std::vector<std::uint64_t> sorted_ids,
                                                            std::size_t lanes);
  [[nodiscard]] std::span<const std::uint64_t> remoteDonorIds() const noexcept { return m_remote_ids; }
  [[nodiscard]] std::span<const double> remoteDonorFractionTable() const noexcept { return m_remote_fractions; }
  // Two-phase prepare for the distributed path: deltas and outbound remote
  // corrections are computed, inbound corrections from other ranks are added,
  // then the complete local delta is validated (positivity, finiteness).
  void prepareDeferred(const core::SimulationState& state);
  struct RemoteCorrection {
    std::uint64_t gas_cell_id = 0U;
    std::vector<double> lane_delta_code;
  };
  [[nodiscard]] const std::vector<RemoteCorrection>& outboundRemoteCorrections() const noexcept {
    return m_outbound;
  }
  void addInboundCorrection(const core::SimulationState& state, std::uint64_t gas_cell_id,
                            std::span<const double> lane_delta_code);
  void validatePrepared(const core::SimulationState& state);
  // Exact number of currently implicit sparse rows whose transported state
  // must become explicit at commit. Valid after validatePrepared().
  [[nodiscard]] std::size_t sparseRowsToActivate(const core::SimulationState& state) const;
  CompositionTransportCommitReport commit(core::SimulationState& state) noexcept;

  // Pass 06 (M03-02, stage-consistent SSPRK2 composition). The gas update
  //   rho^{n+1} = rho^n + (1/2) L(U^n) + (1/2) L(U^(1)),  U^(1) = U^n + L(U^n)
  // is mirrored for every lane with STAGE donors:
  //   stage A: M^(1) = M^n + D_A,  D_A = sum_f m_f^(0) X(donor of m_f^(0), M^n)
  //            (commit as an INTERMEDIATE state: no hydro-mass reconciliation,
  //            the applied delta D_A is retained),
  //   stage B: M^{n+1} = M^(1) - D_A/2 + D_B,
  //            D_B = sum_f (m_f^(1)/2) X(donor of m_f^(1), M^(1)),
  // i.e. exactly M^n + D_A/2 + D_B = (M^n + M^(1) + 2 D_B)/2, a convex SSPRK2
  // combination of two forward-Euler donor-cell steps whose donor follows the
  // sign of EACH stage's accepted face mass flux (flow reversal between stages
  // is represented, never collapsed into a net transfer).
  void setIntermediateCommit(bool intermediate) noexcept { m_intermediate = intermediate; }
  // Pass 09 (M07-10): strict conservation (reject mismatch beyond round-off
  // before mutation; reconcile only the round-off band). Enabled by the MHD
  // stage-resolved composition owner; the legacy hydro path keeps its
  // ledgered floor reconciliation unchanged.
  void setStrictConservation(bool strict) noexcept { m_strict = strict; }
  // Pass 09 (M07-10): per-element (then per-dust-lane) mass change of the
  // last commit including the reconciliation and positivity corrections
  // (sized by validatePrepared, filled without allocation by commit).
  [[nodiscard]] std::span<const double> elementBudget() const noexcept {
    return {m_element_change.data(), m_element_change.size()};
  }
  // Delta applied by the last intermediate commit (lanes x rows, row-major
  // by lane), valid until the next prepare.
  [[nodiscard]] std::span<const double> retainedDelta() const noexcept { return m_retained; }
  // Add scale * delta to the prepared delta (before validatePrepared).
  void addScaledDelta(std::span<const double> delta, double scale);
  // Pass 19 (M07-09/M07-10, private stage sequence): donor fractions of LOCAL
  // donors are evaluated on sidecar + base (lanes x rows, row-major by lane)
  // instead of the sidecar alone, so stage B can use the PRIVATE stage-A state
  // M^(1) = M^n + D_A without an intermediate sidecar commit. The span must
  // stay valid until prepareDeferred()/prepare() returns. Empty = sidecar.
  void setStageBaseDelta(std::span<const double> base) noexcept { m_base = base; }
  // Pass 19: accepted hydro mass per dense row used by validatePrepared()
  // (strict check, legacy prevalidation) and commit() reconciliation instead
  // of state.cells.mass_code, so a transport prepared INSIDE an MHD attempt
  // (before publication) is checked against the attempt's end mass. The span
  // must stay valid until commit(). Empty = state.cells.mass_code.
  void setAcceptedGasMass(std::span<const double> mass_by_row) noexcept { m_accepted_mass = mass_by_row; }
  // Pass 19: the prepared (not yet committed) delta, valid after
  // validatePrepared() and until commit()/the next prepare.
  [[nodiscard]] std::span<const double> preparedDelta() const noexcept {
    return m_prepared ? std::span<const double>(m_delta) : std::span<const double>{};
  }
  [[nodiscard]] bool prepared() const noexcept { return m_prepared; }

  [[nodiscard]] std::size_t recordCount() const noexcept { return m_records.size(); }
  void reserve(std::size_t records) { m_records.reserve(records); }
  // Actual retained capacity of EVERY owned buffer (face records, lane delta,
  // retained stage delta, remote donor table, outbound corrections, element
  // budget): the phase-resident transport buffer the caller admits through
  // the MemoryGovernor. (Before pass 20A only records + delta were counted.)
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept;
  // Pass 20A (R20-02): free the storage that no longer has a reader, so the
  // owner can shrink its lease. Records are dead after prepareDeferred()/
  // prepare(); the donor table and the outbound corrections are dead once the
  // corrections were exported (distributed preparation finished).
  void releaseRecordStorage() noexcept;
  // Admits and reserves room for that many more face records. The reservation
  // lives until releaseRecordStorage() or destruction.
  void reserveFaceRecords(std::size_t maximum_new_records, core::MemoryGovernor* governor) override;
  void releaseRemoteStorage() noexcept;
  // Bytes of one face record / of one remote cell's retained rows (donor
  // fractions, outbound correction) for an admission bound evaluated before
  // any allocation. The remote term includes the sorted-map node of the
  // deterministic outbound accumulation.
  [[nodiscard]] static constexpr std::uint64_t recordBytes() noexcept { return sizeof(Record); }
  [[nodiscard]] static constexpr std::uint64_t remoteCellBytes(std::size_t lanes) noexcept {
    constexpr std::uint64_t k_map_node_bytes = 64U + sizeof(std::uint64_t) + sizeof(std::vector<double>);
    return sizeof(std::uint64_t) + sizeof(RemoteCorrection) + k_map_node_bytes +
        2U * static_cast<std::uint64_t>(lanes) * sizeof(double);
  }
  // Element budget + one donor-fraction row (the lane-count scratch).
  [[nodiscard]] static constexpr std::uint64_t laneScratchBytes(std::size_t lanes) noexcept {
    return 2U * static_cast<std::uint64_t>(lanes) * sizeof(double);
  }
  [[nodiscard]] static std::uint64_t deltaBufferBytes(std::size_t lanes, std::size_t rows) noexcept {
    return static_cast<std::uint64_t>(lanes) * rows * sizeof(double);
  }

 private:
  struct Record {
    std::uint32_t owner_row = k_unresolved;     // dense row of face owner side
    std::uint32_t neighbor_row = k_unresolved;  // dense row of neighbor side
    double mass = 0.0;                          // owner -> neighbor
    std::uint8_t update_owner = 0;
    std::uint8_t update_neighbor = 0;
    // Part 3: stable id of a side that lives on another rank (0 = local).
    std::uint64_t owner_remote_id = 0U;
    std::uint64_t neighbor_remote_id = 0U;
  };
  [[nodiscard]] std::uint32_t resolveRow(std::size_t storage_row, bool& is_real,
                                         std::uint64_t& remote_id) const;
  void accumulateDeltas(const core::SimulationState& state);
  [[nodiscard]] const double* remoteFractions(std::uint64_t gas_cell_id) const;

  const core::SimulationState& m_state;
  core::MemoryReservation m_record_reservation;
  const hydro::HydroPatchGeometry* m_geometry = nullptr;
  std::span<const std::uint32_t> m_dense_row_by_real_cell;
  std::span<const std::uint64_t> m_ghost_origin_by_slot;
  std::vector<Record> m_records;
  std::vector<double> m_delta;
  bool m_prepared = false;
  std::vector<std::uint64_t> m_remote_ids;
  std::vector<double> m_remote_fractions;
  std::size_t m_remote_lanes = 0U;
  std::vector<RemoteCorrection> m_outbound;
  bool m_intermediate = false;
  bool m_strict = false;
  std::vector<double> m_element_change;
  std::vector<double> m_retained;
  std::span<const double> m_base;
  std::span<const double> m_accepted_mass;
  [[nodiscard]] double acceptedMass(const core::SimulationState& state, std::size_t row) const noexcept;
};

}  // namespace cosmosim::physics
