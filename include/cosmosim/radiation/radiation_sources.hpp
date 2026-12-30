#pragma once

// CHUI-RT-BH-AGN-REF-v1, RT companion section 7 / AGN companion section 5
// (RT07, AGN01): time-integrated radiation sources.
//
// Pass 02 rewrite (A07, D01, D02, D03):
//
// AGN. The radiative budget accumulated by the BH engine in
// chui_bh_engine_v1::pending_radiation_energy_code (accretion powered, never
// recomputed from BH mass) is emitted EXACTLY ONCE over the accepted
// interval through an immutable QUOTE -> collective RT commit -> RECEIPT
// protocol:
//   1. planAgnRadiationSources (collective, round kRtAgnStatistics): the BH
//      owner quotes its pending energy WITHOUT mutating the record (event ID
//      = (BH id, interval); records whose radiation cursor already covers the
//      interval are not quoted: no replay). Each rank owning radiation-record
//      cells inside the physical kernel support (any rank, any partition,
//      periodic images included) returns the partial volume-weighted kernel
//      sum and its exact recipient-cell count. The global weight is the sum
//      over all owners, so the spatial deposition is independent of the rank
//      layout. Every rank learns its EXACT local deposit count
//      (recipient cells x positive groups) for a reservation before growth.
//   2. fillAgnRadiationSources (collective, round kRtAgnDeposit): each owner
//      of recipient cells fills its local deposits from the globally
//      normalized weights w_i = omega_i / sum_j omega_j (sum w = 1):
//      rate_g,i = L f_g w_i / V_i,phys (a^4 comoving), L = E / dt.
//   3. commitAgnRadiationReceipts (owner-local, called only after the RT
//      interval committed on EVERY rank): debits exactly the quoted energy,
//      validated by the independent donor image (no overdraw, version match),
//      advances the radiation emission cursor and the receipted-delivery
//      ledger. A rejected/retried RT interval leaves pending energy, event
//      ID and cursor untouched. A BH with no positive support keeps its
//      budget (held, flagged) and is never debited.
// Isotropic in the source rest frame (no net emitted momentum; moving-source
// recoil O(v/c) is a named neglected term).
//
// Stellar. planStellarRadiationSources / fillStellarRadiationSources route a
// star's time-integrated group energies to the rank owning the radiation leaf
// cell that CONTAINS the star (stellar particle ownership need not equal
// hydro leaf ownership); deterministic tie-break = lowest owning rank. A star
// whose position is contained in no leaf on any rank is refused (genuinely
// outside the domain). Zero-work ranks participate with empty sets.
//
// No round allocates per-source x per-cell staging: deposits are counted,
// reserved by the caller, then filled; weights are recomputed, not stored.

#include <cstdint>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/physics/rt_bh_agn_frame.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"

namespace cosmosim::radiation {

struct AgnEmissionQuote {
  std::uint64_t bh_id = 0U;
  std::uint64_t interval_index = 0U;
  std::uint64_t owner_version = 0U;     // record event_sequence at quote time
  double pending_energy_before = 0.0;   // donor image (pending radiation energy)
  double quoted_energy_code = 0.0;      // physical proper code energy emitted over the interval
  double global_weight_sum = 0.0;       // sum over all ranks of omega_i
  std::uint64_t global_recipient_cells = 0U;
  bool held_no_support = false;
  std::array<double, 3> position_stored{};
  double kernel_radius_proper = 0.0;
};

struct AgnRadiationSourcePlan {
  std::uint64_t interval_index = 0U;
  std::vector<AgnEmissionQuote> quotes;  // owner-local
  std::uint64_t local_deposit_count = 0U;  // deposits this rank creates in fill (exact)
  std::uint32_t positive_groups = 0U;
  // Sum of the group fractions: the part of each quote that enters the
  // radiation groups. The rest is receipted as escaped radiation.
  double transported_fraction = 1.0;
};

struct AgnRadiationSourceReport {
  std::uint64_t sources = 0U;
  std::uint64_t held_no_support = 0U;
  std::uint64_t replay_skipped = 0U;
  double emitted_energy_code = 0.0;  // proper code energy QUOTED for the interval (debited only on receipt)
};

struct AgnRadiationReceiptReport {
  std::uint64_t receipts = 0U;
  std::uint64_t held = 0U;
  double debited_energy_code = 0.0;
  double escaped_energy_code = 0.0;  // debited but outside the radiation groups
  double max_donor_residual = 0.0;
};

// Collective (every rank, identical call sequence).
[[nodiscard]] AgnRadiationSourcePlan planAgnRadiationSources(const core::SimulationState& state,
                                                             const std::vector<double>& group_fractions,
                                                             const physics::ProperFrameContext& frame,
                                                             const physics::PeriodicBox& box,
                                                             std::uint64_t interval_index,
                                                             physics::BhSupportExchange& exchange);
// Collective. `deposits` must have capacity for plan.local_deposit_count more
// records (reserved by the caller through the governor); exceeding it throws.
[[nodiscard]] AgnRadiationSourceReport fillAgnRadiationSources(const core::SimulationState& state,
                                                               const AgnRadiationSourcePlan& plan,
                                                               const std::vector<double>& group_fractions,
                                                               const physics::ProperFrameContext& frame,
                                                               const physics::PeriodicBox& box, double dt_proper_code,
                                                               physics::BhSupportExchange& exchange,
                                                               std::vector<RadiationSourceDeposit>& deposits);
// Owner-local; call ONLY after the RT interval committed collectively.
// Pass 03 (E03): two-phase donor receipt. prepare is LOCAL, reads only, and
// performs every fallible step (record lookup, stale owner version, replay
// cursor, donor closure, sidecar serialization, bucket reservation); it must
// run BEFORE the joint RT+donor commit vote. publish is noexcept and must run
// in the same publication phase as RadiationRuntime::publishInterval, with
// no other sidecar mutation in between. commitAgnRadiationReceipts is the
// non-atomic convenience composition kept for serial unit tests only.
struct AgnRadiationReceiptStage {
  AgnRadiationReceiptReport report;
  core::ModuleSidecarRegistry::PreparedBlock sidecar;
};
[[nodiscard]] AgnRadiationReceiptStage prepareAgnRadiationReceipts(core::SimulationState& state,
                                                                   const AgnRadiationSourcePlan& plan);
void publishAgnRadiationReceipts(core::SimulationState& state, AgnRadiationReceiptStage& stage) noexcept;
[[nodiscard]] AgnRadiationReceiptReport commitAgnRadiationReceipts(core::SimulationState& state,
                                                                   const AgnRadiationSourcePlan& plan);

// Stellar routing (see header comment). `group_energy_code` holds, per local
// star (same order as `star_rows`), the integrated physical group energies of
// the interval (proper code energy), evaluated by the star owner.
struct StellarEmissionRequest {
  std::uint32_t star_row = 0U;
  std::array<double, 3> position_stored{};
  std::vector<double> group_energy_code;
};
struct StellarRoutingPlan {
  std::vector<StellarEmissionRequest> requests;  // owner-local
  std::vector<std::uint32_t> chosen_rank;         // per request: lowest owning rank of the containing leaf
  std::uint64_t local_deposit_count = 0U;         // deposits this rank creates in fill (exact)
  std::uint64_t outside_domain = 0U;              // stars contained in no leaf on any rank (refused)
};
[[nodiscard]] StellarRoutingPlan planStellarRadiationSources(const core::SimulationState& state,
                                                             std::vector<StellarEmissionRequest> requests,
                                                             const physics::PeriodicBox& box,
                                                             physics::BhSupportExchange& exchange);
void fillStellarRadiationSources(const core::SimulationState& state, const StellarRoutingPlan& plan,
                                 const physics::ProperFrameContext& frame, const physics::PeriodicBox& box,
                                 double dt_proper_code, physics::BhSupportExchange& exchange,
                                 std::vector<RadiationSourceDeposit>& deposits);

// Locate the record/cell of this rank's radiation records containing
// `position_stored` (periodic wrap applied by the caller). Returns false when
// no local record contains it.
[[nodiscard]] bool locateRadiationCell(const core::RadiationMomentSoa& rad, const std::array<double, 3>& position_stored,
                                       std::uint32_t& record, std::uint32_t& cell);

}  // namespace cosmosim::radiation
