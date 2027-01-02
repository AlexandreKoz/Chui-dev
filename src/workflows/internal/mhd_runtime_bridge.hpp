#pragma once

// Workflow-side composition of the CHUI-MHD-REF-v1 synchronized reference path
// (pass 02, UNVALIDATED source; never compiled or run in the source-only
// campaign). See docs/architecture/chui_mhd_implementation_pass02_status.md.
//
// Ownership:
//  * core::SimulationState::gas_cells (density, peculiar velocity, specific
//    internal energy, metal mass) stays the gas authority; the bridge stages
//    a comoving conserved copy (E_c = rho e + K + B_c^2/(2a)) only for the
//    duration of one kHydroUpdate and writes it back after acceptance.
//  * core::SimulationState::magnetic_faces is the single magnetic authority.
//  * The leaf AMR tiling of core::SimulationState::patches (explicit patch
//    geometry) is the topology; the bridge never creates or moves patches.
//  * The global timestep scheduler and the global-step retry transaction of
//    the TimeCoordinator own dt and retries: a rejected MHD interval is
//    returned as StageTransactionRejected(kNumericalRetry) with nothing
//    committed (MhdRetryMode::kExternal).

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_amr.hpp"
#include "cosmosim/mhd/mhd_geometry.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/mhd/mhd_runtime_adapter.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/composition_particle_closure.hpp"
#include "cosmosim/physics/composition_transport.hpp"

namespace cosmosim::workflows::internal {

struct MhdDomainSpec {
  std::array<double, 3> origin_comoving{};
  std::array<double, 3> extent_comoving{};
  core::BoundaryCondition boundary = core::BoundaryCondition::kPeriodic;
};

// Pass 09 (M07-11): the ONE lattice identity of a magnetic face record
// (level, integer lattice origin, cells), shared by the directory, regrid,
// IC import and migration acceptance.
[[nodiscard]] std::uint64_t magneticLatticeGeneration(
    std::int32_t level, const std::array<std::int64_t, 3>& origin_cell,
    const std::array<std::int64_t, 3>& cells) noexcept;

// Pass 09 (M08-04): COLLECTIVE run-wide magnetic migration identity from the
// configuration (enablement, tolerance) and the run-wide agreed state
// (provider SHA agreed among ranks holding magnetic patches and delivered to
// zero-work ranks, run-wide B_ref, lattice origin). Every rank calls it.
[[nodiscard]] core::AmrMagneticMigrationIdentity agreeMagneticMigrationIdentity(
    const core::SimulationState& state, const core::SimulationConfig& config,
    const parallel::MpiContext& mpi);

// Pure local scans followed by an agreed global mass and total-energy check.
void validateMagnetizedTopologyConservation(
    const core::SimulationState& before, const core::SimulationState& candidate,
    const parallel::MpiContext& mpi, double scale_factor, double relative_tolerance);

// MhdHaloTransport on top of the existing bounded MPI byte all-to-all and the
// MpiContext reductions (no second MPI layer).
class MpiMhdHaloTransport final : public mhd::MhdHaloTransport {
 public:
  explicit MpiMhdHaloTransport(const parallel::MpiContext& mpi_context) noexcept
      : m_mpi(mpi_context) {}
  [[nodiscard]] int rank() const noexcept override;
  [[nodiscard]] int size() const noexcept override;
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> exchange(
      const std::vector<std::vector<std::uint8_t>>& send) override;
  // Pass 13: production path - parallel::exchangeStreamingAlltoallSpans
  // (on-demand rounds, no full receive, agreed cap/consumer failure).
  std::uint64_t exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                         const mhd::MhdStreamingExchangeLimits& limits,
                         const mhd::MhdFragmentConsumer& consumer) override;
  [[nodiscard]] std::uint64_t minimumStreamingBytes(
      std::size_t sending_peers, std::size_t receiving_peers) const override;
  [[nodiscard]] std::uint64_t allreduceMaxUint64(std::uint64_t value) override;
  [[nodiscard]] double allreduceMinDouble(double value) override;
  [[nodiscard]] double allreduceMaxDouble(double value) override;
  void allreduceSumDoubles(std::span<double> values) override;

 private:
  const parallel::MpiContext& m_mpi;
};

struct MhdRuntimeTelemetry {
  std::uint64_t accepted_intervals = 0U;
  std::uint64_t rejected_intervals = 0U;
  std::uint64_t ideal_stage_evaluations_attempted = 0U;
  std::uint64_t ideal_stage_evaluations_accepted = 0U;
  std::uint64_t hlld_fallback_faces = 0U;
  std::uint64_t first_order_faces = 0U;
  std::uint64_t hall_subcycles = 0U;
  std::uint64_t rkl_stages = 0U;
  std::uint64_t rkl_cycles = 0U;
  std::uint64_t mpi_bytes_sent = 0U;
  std::uint64_t mpi_bytes_received = 0U;
  std::uint64_t ghost_prolongation_slope_fallbacks = 0U;
  std::uint64_t scratch_capacity_bytes = 0U;
  std::uint64_t staging_capacity_bytes = 0U;
  // Pass 11 (M10-08): REF G03 NORMATIVE accepted-state divergence of the
  // last accepted interval (rank-agreed): per cell
  //   r = |sum oriented Phi| / max(sum |Phi|, B_ref A_ref, eps A_ref),
  // B_ref = run-wide max_f |Phi_f|/A_f, A_ref = max face area of the cell's
  // patch. divergence_max_normalized IS this normative maximum.
  double divergence_max_normalized = 0.0;
  double divergence_rms_normalized = 0.0;
  std::uint64_t divergence_cells = 0U;
  std::uint64_t divergence_nonfinite_cells = 0U;
  double divergence_reference_field = 0.0;
  double divergence_run_max_normalized = 0.0;  // max over all accepted intervals
  // The stepper's stricter patch-local guard (|net| / patch max |Phi|),
  // labelled separately; NOT evidence of G03.
  double local_guard_divergence_max = 0.0;
  double last_dt_accepted_code = 0.0;
  double last_magnetic_energy = 0.0;
  double last_total_energy = 0.0;
  // Pass 04 (M03-12/14): accepted physical (open/wall) boundary budget,
  // rank-global, comoving code units; cumulative over accepted intervals and
  // the last interval. Zero for fully periodic domains.
  double boundary_mass_out_comoving = 0.0;
  double boundary_gas_energy_out_comoving = 0.0;
  double boundary_poynting_energy_out_comoving = 0.0;
  double last_boundary_mass_out_comoving = 0.0;
  double last_boundary_energy_out_comoving = 0.0;
  // Attempt accounting (MP12): every advance() entry, including rejections.
  std::uint64_t attempted_intervals = 0U;
  std::uint64_t exchange_rounds = 0U;
  std::uint64_t exchange_phases = 0U;
  // Pass 05 (M05-02/MP12): run-wide maximum of the per-interval exchange
  // round communication high water reported by the stepper.
  std::uint64_t communication_peak_bytes = 0U;
  // Pass 06 (M03-07): magnetized regrid accounting (rank-local, cumulative).
  std::uint64_t regrid_refinements = 0U;
  std::uint64_t regrid_derefinements = 0U;
  std::uint64_t regrid_zero_slope_fallbacks = 0U;
  double regrid_magnetic_energy_change = 0.0;   // sum of (M_after - M_before)
  double regrid_thermal_energy_change = 0.0;    // compensating thermal change
  double regrid_max_divergence = 0.0;
};

class MhdRuntimeBridge {
 public:
  enum class Purpose { kEvolve, kValidateMigratedState };
  MhdRuntimeBridge(const core::SimulationConfig& config, const parallel::MpiContext& mpi_context,
                   core::MemoryGovernor* memory_governor, const core::UnitSystem& units,
                   Purpose purpose = Purpose::kEvolve);
  ~MhdRuntimeBridge();
  MhdRuntimeBridge(const MhdRuntimeBridge&) = delete;
  MhdRuntimeBridge& operator=(const MhdRuntimeBridge&) = delete;

  // COLLECTIVE. Ensure the authoritative magnetic state matches the current
  // leaf topology. Fresh start (empty magnetic state at step 0): build the
  // face layout from the real patch topology and seed it with the configured
  // Phi = Phi_uniform + C(A). Restart / later steps: validate only (never
  // reseed); an empty or stale magnetic state fails closed.
  //
  // Pass 04 (M03-11): seeding is permitted ONLY when allow_seed is true, i.e.
  // from HydroAmrRuntime::initializeMagneticState at the legal pre-step
  // boundary (TimeCoordinator, before the first retry capture, scheduler
  // candidate or output). The timestep candidate and kHydroUpdate call it with
  // allow_seed = false and refuse an uninitialized magnetic state.
  //
  // Pass 20A (R20-01): its FIRST action is prepareCompositionMode(state), so
  // initialization, the first (or first restarted) scheduler forecast and
  // every update bind and admit the stepper with the run's actual composition
  // mode and particle closure; no lane-free plan of a composition run exists.
  void ensureMagneticState(core::SimulationState& state, const core::IntegratorState& integrator,
                           const MhdDomainSpec& domain, bool allow_seed = false);

  // COLLECTIVE scheduler candidate (rank-global): fast-magnetosonic CFL and
  // non-ideal cost-bound candidates at the current state; +infinity on an
  // empty hierarchy. Never mutates canonical state.
  [[nodiscard]] double stableTimeStep(core::SimulationState& state,
                                      const core::IntegratorState& integrator,
                                      const MhdDomainSpec& domain, bool cosmological);

  // COLLECTIVE kHydroUpdate for magnetized runs: one synchronized
  // D/H/I/H/D interval over [t, t + dt] at the timeline endpoints. On
  // rejection nothing is written and StageTransactionRejected is thrown.
  //
  // Pass 19 (M07-09/M07-10): with composition transport active the caller
  // supplies the private composition owner. prepare() is entered by EVERY
  // rank inside every stepper attempt, after the ideal SSPRK2 stage
  // (MhdLevelAdvanceOptions::post_ideal_stage); it receives the attempt-end
  // gas mass per dense row (exactly the mass the store will publish) and
  // returns the prepared final lanes x rows delta (empty on a rank without
  // composition). It must make every failure collective and must not write
  // the sidecar. commit() is called once, after acceptance and the gas
  // store, before the temperature refresh; it must not throw.
  //
  // Pass 20A (R20-03): PREPARE -> ACCEPT -> PUBLISH. Everything that can fail
  // (boundary budget reduction, normative divergence, admissibility of every
  // published row, prepared composition and particle closure) runs inside the
  // attempt before its acceptance (MhdLevelAdvanceOptions::pre_accept_stage)
  // and is voted; a refusal on any rank restores faces and gas exactly and
  // leaves state, sidecar and accepted telemetry untouched on every rank.
  // After acceptance only noexcept, allocation-free writes remain.
  struct CompositionAttemptHooks {
    std::function<std::span<const double>(std::span<const double> accepted_mass_by_row)> prepare;
    std::function<void()> commit;
  };
  void advance(core::StepContext& context, const MhdDomainSpec& domain,
               double temperature_k_per_internal_energy_code,
               const CompositionAttemptHooks* composition = nullptr);

  [[nodiscard]] const MhdRuntimeTelemetry& telemetry() const noexcept { return m_telemetry; }
  [[nodiscard]] const mhd::MhdLevelAdvanceResult& lastResult() const noexcept { return m_last; }
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept;
  // Corrective pass 04 (A03-05): drop the bound hierarchy (directory, epoch,
  // exchange plans) after a collective regrid rollback restored an earlier
  // topology; the next bind rebuilds it from the authoritative state.
  void invalidateHierarchyBinding() noexcept { m_stepper.reset(); }
  struct RegridBindingCheckpoint {
    MhdRuntimeTelemetry telemetry;
    std::uint64_t epoch;
    std::uint64_t generation;
  };
  [[nodiscard]] RegridBindingCheckpoint checkpointRegridBinding() const noexcept {
    return {m_telemetry, m_hierarchy_epoch, m_hierarchy_generation};
  }
  void discardRegridBinding(const RegridBindingCheckpoint& previous) noexcept {
    invalidateHierarchyBinding();
    m_telemetry = previous.telemetry;
    m_hierarchy_epoch = previous.epoch;
    m_hierarchy_generation = previous.generation;
  }
  // Pass 04 (M03-01): globally agreed wire epoch of the bound hierarchy
  // (identical on every rank, zero-patch ranks included); 0 before bind.
  [[nodiscard]] std::uint64_t hierarchyEpoch() const noexcept { return m_hierarchy_epoch; }
  // Pass 20B: retained remote-neighbour metadata of the composition transport,
  // live during its donor phase and charged against the communication cap.
  [[nodiscard]] std::uint64_t compositionMetadataBytes() const noexcept {
    return m_composition_reservation.valid() ? m_composition_reservation.bytes() : 0U;
  }
  [[nodiscard]] std::uint64_t hierarchyGeneration() const noexcept { return m_hierarchy_generation; }

  // Pass 05 (M03-02/M04-02): conservative composition transport with the
  // accepted MHD mass flux. A mode change forces a rebind, so the stepper is
  // re-admitted with (or without) the three face-mass integral lanes.
  //
  // Pass 19 (M07-09): with temperature-dependent (table) coefficients the
  // single composition particle closure (physics::CompositionParticleClosure,
  // built from the configuration so every rank agrees) is routed into the
  // coefficient sampling: stored-species backends get the stepper's
  // particle-closure lanes (cell-local, stage-consistent mu incl. ghosts),
  // analytic_reference its constant mu; equilibrium_primordial stays refused
  // (MHD_UNSUPPORTED_PHYSICS, no lane closure of mu(T)).
  //
  // Pass 20A (R20-01): COLLECTIVE and idempotent. The one authority of the
  // run-wide composition mode: composition is transported when ANY rank holds
  // an enabled sidecar, and every rank (zero-row ranks included) then uses the
  // same closure, lanes and mu. Refused by a vote, before any bind: a rank
  // whose gas rows have no aligned sidecar of the configured layout, a
  // Part-2 run with table coefficients but no composition state (there is no
  // default mu for it), and the unsupported combinations above. The closure
  // and rate operator are rebuilt (leased, privately, before the vote) only
  // when the mode changes; an unchanged mode allocates nothing.
  void prepareCompositionMode(const core::SimulationState& state);
  // The same preparation for an explicitly requested, COLLECTIVE-uniform mode
  // without looking at a state (configuration verdict only). The mode is
  // re-derived from the state by the next ensureMagneticState().
  void setCompositionTransport(bool enabled);
  [[nodiscard]] bool compositionTransportActive() const noexcept { return m_composition_transport; }
  [[nodiscard]] const physics::CompositionParticleClosure& particleClosure() const noexcept {
    return m_closure;
  }
  // True when coefficient sampling reads the stepper particle-closure lanes.
  [[nodiscard]] bool particleClosureLaneActive() const noexcept { return m_closure_lane; }
  // Rank-LOCAL, fallible (the caller agrees the failure before any
  // collective): one CompositionFluxAccumulator record per face transfer of
  // the LAST ACCEPTED interval - interior faces update both cells,
  // same-level patch-boundary faces only the local side (the neighbouring
  // leaf records its own side from the same reconciled integral), fine faces
  // of a coarse/fine interface also the coarse cell (local row or remote
  // stable id -> outbound correction), coarse faces covered by fine leaves
  // nothing, physical boundaries use the cell itself as zero-gradient donor.
  // `remote_cell_owner` receives the sorted (gas_cell_id, owner rank) table
  // of every remote cell referenced.
  // Pass 06 (M03-07/M03-09): PRODUCTION magnetized regrid. Applies every
  // operation of an admitted rank-local refine/derefine plan as ONE gas +
  // magnetic transaction per operation:
  //   refine   parent leaf -> 8 children: divergence-free ratio-two
  //            prolongation (MhdAmrSynchronizer::prolongFaceFluxes; zero-slope
  //            fallback), gas copied piecewise-constantly by the AMR owner,
  //            then per parent cell U_child' = U - (<M_fine> - M_parent) so the
  //            total gas+magnetic energy of every parent cell is conserved; a
  //            non-positive U' after the fallback refuses BEFORE any mutation.
  //   derefine 8 sibling leaves -> parent: exact oriented restriction
  //            (restrictFaceFluxes, sibling-interface consistency verified),
  //            gas averaged by the AMR owner, U_parent' = U + (<M_fine> - M_par)
  //            >= U (convexity: the lost magnetic energy becomes heat).
  // The candidate magnetic layout is built and validated BEFORE the gas
  // operation; the magnetic commit is a noexcept move followed by noexcept
  // thermal updates, so after any exception gas and magnetic state are those
  // of the last fully committed operation (both consistent). New records carry
  // the lattice generation used by the directory, so the next bind rebuilds
  // the global directory, epoch, topology and every communication plan.
  // Rank-local; the caller agrees failures collectively.
  [[nodiscard]] amr::ProductionAmrRegridSummary applyMagnetizedRegridPlan(
      core::SimulationState& state, const amr::ProductionAmrRegridPlan& plan,
      const amr::ProductionAmrRegridIdWindow& window, const amr::ProductionAmrHydroOptions& options,
      double scale_factor);
  // Pass 09 (M07-01/M07-05): COLLECTIVE acceptance of a magnetized regrid
  // candidate, called from the collective regrid transaction's accept() on
  // every rank BEFORE the pre-image is released: rebinds the candidate
  // hierarchy (global directory, topology, owner plans), proves strict
  // shared-face / coarse-face consistency (MhdLevelStepper::
  // validateCanonicalConsistency) and the NORMATIVE run-wide divergence
  // measure (REF G03 normalizer, finite checks, max + RMS). Any failure on
  // any rank throws on every rank, so the transaction restores the pre-image.
  void acceptMagnetizedRegrid(core::SimulationState& state, const MhdDomainSpec& domain);
  // Pass 09: run-wide B_ref (max face-derived |Phi_f|/A_f) of the bound or
  // current magnetic state. COLLECTIVE.
  [[nodiscard]] double runWideReferenceField(const core::SimulationState& state);
  // Pass 11 (M10-08): COLLECTIVE REF G03 measure of the current magnetic
  // state (run-wide B_ref, per-cell normative ratio, global max / RMS /
  // valid-cell count / non-finite count). Every rank, zero-work included.
  [[nodiscard]] mhd::MhdNormativeDivergence globalNormativeDivergence(
      const core::SimulationState& state);

  // Remote leaves of the bound global directory as AMR descriptors (2:1
  // balance input of the regrid planner on magnetized runs).
  [[nodiscard]] std::vector<amr::PatchDescriptor> remoteLeafDescriptors() const;

  // Pass 20A (R20-02): admission bound, evaluated before any allocation, of
  // everything buildCompositionTransfers() and the later (distributed)
  // preparation of one stage retain besides the lanes x rows delta: one
  // record per leaf face, the element budget and, per remote donor cell, the
  // owner entry, its donor fractions and one outbound correction.
  [[nodiscard]] std::uint64_t compositionTransferStorageBytes(std::size_t lanes,
                                                              bool include_owner_map = true) const;
  // Cells of the bound local patches, and remote donor cells of this rank.
  [[nodiscard]] std::uint64_t activeCellCount() const noexcept;
  [[nodiscard]] std::uint64_t compositionRemoteCellCount() const noexcept { return m_remote_cells.size(); }
  // Pass 06: `stage` selects the SSPRK2 stage (0: dt F(U^n)/a_n with donors
  // at U^n; 1: (dt/2) F(U^(1))/a_{n+1} with donors at the stage-A state).
  [[nodiscard]] std::unique_ptr<physics::CompositionFluxAccumulator> buildCompositionTransfers(
      const core::SimulationState& state,
      std::vector<std::pair<std::uint64_t, int>>& remote_cell_owner, std::size_t stage) const;

 private:
  struct LocalPatch {
    std::uint64_t patch_id = 0U;
    std::uint64_t geometry_generation = 0U;
    std::int32_t level = 0;
    std::array<std::int64_t, 3> origin_cell{};
    mhd::MhdPatchGeometry geometry{};
    std::vector<std::uint32_t> rows;  // patch-local cell -> dense gas row
    std::size_t face_record = 0U;
    mhd::MhdGasStateSoa gas{};
    // Pass 20A: candidate faces validated by preparePublication() (spans into
    // the canonical face lanes; valid until the attempt returns).
    mhd::MhdFaceFluxView accepted_faces{};
  };

  // Pass 20A (R20-03): everything the publication of an accepted interval
  // needs, computed and agreed before the acceptance. Plain values only.
  // The effective multiphase ISM under MHD (specification section 9).
  // `closure` enters the solver, the time step and every thermodynamic cache
  // refresh; `relaxation` applies the internal-energy target to one published
  // leaf row of an accepted interval, before its caches are refreshed. Both
  // must outlive the bridge; set once, before the first bind.
 public:
  using EffectiveRelaxation =
      std::function<void(core::SimulationState& state, std::uint32_t row, double volume_comoving)>;
  void setThermodynamicClosure(const hydro::HydroThermodynamicClosure* closure,
                               EffectiveRelaxation relaxation) {
    m_policy.thermodynamic_closure = closure;
    m_relaxation = std::move(relaxation);
  }

 private:
  EffectiveRelaxation m_relaxation{};

  struct PublicationPlan {
    hydro::GasThermodynamicRefreshPolicy refresh{};
    double scale_factor_end = 1.0;
    std::array<double, 3> boundary{0.0, 0.0, 0.0};  // mass, gas energy, Poynting energy out
    mhd::MhdNormativeDivergence normative{};
    bool ready = false;
  };

  void bind(core::SimulationState& state, const MhdDomainSpec& domain);
  void buildDirectory(const core::SimulationState& state, const MhdDomainSpec& domain);
  void seedFreshField(core::SimulationState& state, const MhdDomainSpec& domain,
                      double scale_factor);
  void bindFaces(core::SimulationState& state);
  // COLLECTIVE (one vote): gas staging of every bound leaf plus the attempt
  // options, whose callbacks may allocate. Nothing local runs between that
  // vote and the stepper's first collective.
  [[nodiscard]] mhd::MhdLevelAdvanceOptions loadAttempt(const core::SimulationState& state,
                                                        double scale_factor,
                                                        PublicationPlan* publication);
  [[nodiscard]] mhd::MhdLevelAdvanceOptions advanceOptions() const;
  // Pass 19: advanceOptions() plus the interval-start closure provider and
  // (advance only) the post-ideal private composition hook.
  // Pass 20A: `publication` (advance only) also installs the pre-acceptance
  // publication preparation.
  [[nodiscard]] mhd::MhdLevelAdvanceOptions attemptOptions(const core::SimulationState& state,
                                                           PublicationPlan* publication);
  // Pass 20A (R20-01): collective mode change; `state` may be null.
  void applyCompositionMode(bool enabled, const core::SimulationState* state);
  // Rank-local mode verdict on the bound state's composition rows (throws).
  void requireCompositionRows(const core::SimulationState& state, bool enabled,
                              const physics::CompositionParticleClosure& closure) const;
  // Frees the composition neighbour caches, THEN their lease.
  void releaseCompositionBindings() noexcept;
  // Frees the attempt-end mass buffer, THEN its lease.
  void releaseAcceptedMass() noexcept;
  // Pass 20A (R20-03): COLLECTIVE pre-acceptance preparation / noexcept
  // post-acceptance publication of one interval.
  void preparePublication(const core::SimulationState& state, PublicationPlan& plan);
  void publishAcceptedInterval(core::SimulationState& state, const PublicationPlan& plan) noexcept;
  void fillParticleClosure(const core::SimulationState& state, std::size_t index,
                           std::span<const double> delta, std::span<double> particle,
                           std::span<double> mass) const;
  void runPostIdealComposition(const core::SimulationState& state);
  void refreshMeanMolecularWeightCache(core::SimulationState& state) const noexcept;
  // Rank-LOCAL cache key only (stepper reuse); never sent on the wire.
  [[nodiscard]] std::uint64_t topologyFingerprint(const core::SimulationState& state) const;
  // COLLECTIVE: every rank must hold the same value or all ranks throw.
  void agreeHierarchyValue(std::uint64_t value, std::string_view what);
  // Pass 05 (M03-02): COLLECTIVE, at bind. Boundary-face neighbour maps of
  // every local leaf and the stable gas_cell_id of every REMOTE face-adjacent
  // cell (requested from its owner with two bounded all-to-all exchanges;
  // every local preparation is agreed before each exchange). Admitted before
  // allocation; the lease lives as long as the cache.
  void resolveCompositionNeighbours(const core::SimulationState& state);
  // Pass 09 (M07-01): one refine operation of the composite constrained
  // magnetic transfer plan (built collectively BEFORE any mutation).
  struct CompositeRefineEntry {
    std::size_t operation = 0U;
    std::uint64_t parent_id = 0U;
    std::int32_t level = 0;
    std::array<std::int64_t, 3> origin_cell{};
    mhd::MhdPatchGeometry geometry{};
    mhd::MhdProlongationConstraints constraints{};
    // Same-level neighbour refining in the SAME plan across each plane with
    // the identical plane rectangle (partner), or with a different rectangle
    // (forced constant split on both sides, a symmetric rule).
    std::array<std::uint64_t, 6> partner_id{};
    std::array<std::int32_t, 6> partner_owner{};
    std::array<std::uint8_t, 6> partner_plane{};
    std::array<bool, 6> has_partner{};
    std::array<bool, 6> forced_constant{};
    std::array<bool, 6> demoted{};  // coordinated fallback agreed with the partner
    std::array<bool, 6> remote_demotions{};
    bool fallback = false;           // ladder level 1 (zero interior slopes)
    bool dirty = true;
  };
  // Pass 11 (M10-01): the retained all-plan constraint set travels with
  // its governing leases. Leases are declared first so they are destroyed
  // after the entries they cover. metadata_lease covers the leaf table,
  // entry table, coverage table and refine-id index; constraint_lease covers
  // every retained per-plane prescribed mask, four prescribed fine fluxes per
  // coarse face and the per-face coverage counters, summed over ALL entries
  // and ALL constrained planes (not a per-operation maximum).
  // Pass 11 (M10-01/M10-05): the configured per-rank MHD communication
  // envelope (PERF MP03, default 64 MiB) applied to every bridge-owned
  // collective exchange (regrid authority, replies, demotion notices).
  [[nodiscard]] std::uint64_t commCapBytes() const noexcept;
  struct CompositeRefinePlan {
    core::MemoryReservation metadata_lease;
    core::MemoryReservation constraint_lease;
    std::vector<CompositeRefineEntry> entries;
    std::uint64_t metadata_bytes = 0U;
    std::uint64_t constraint_bytes = 0U;
  };
  [[nodiscard]] CompositeRefinePlan planCompositeRefinement(
      const core::SimulationState& state, const amr::ProductionAmrRegridPlan& plan,
      double scale_factor, double b_ref, std::array<mhd::MhdFaceFluxStorage, 8>& children,
      std::vector<double>& delta_m);
  [[nodiscard]] bool evaluateCompositeRefinement(const core::SimulationState& state,
                                                 const CompositeRefineEntry& entry, bool fallback,
                                                 double scale_factor, double b_ref,
                                                 std::array<mhd::MhdFaceFluxStorage, 8>& children,
                                                 std::vector<double>& delta_m);
  struct RemoteCellIdentity {
    std::uint64_t patch_id = 0U;
    std::uint64_t cell = 0U;  // linear index inside the remote leaf
    std::uint64_t gas_cell_id = 0U;
    std::int32_t owner_rank = -1;
  };

  const core::SimulationConfig& m_config;
  const parallel::MpiContext& m_mpi;
  core::MemoryGovernor* m_governor = nullptr;
  // A03-04: true for table (temperature-dependent) non-ideal coefficients.
  bool m_temperature_dependent_coefficients = false;
  core::UnitSystem m_units;
  MpiMhdHaloTransport m_transport;
  mhd::MhdNumericsPolicy m_policy{};
  // Pass 05 (M05-04): admitted BEFORE the table provider is constructed and
  // declared before it, so the lease outlives the provider's storage.
  core::MemoryReservation m_provider_reservation{};
  std::unique_ptr<mhd::MhdCoefficientProvider> m_provider;
  std::unique_ptr<mhd::MhdNonIdealRateOperator> m_rate;
  mhd::MhdLevelDomain m_level_domain{};
  // Pass 20A (R20-02): every lease below is declared BEFORE the storage it
  // covers, so destruction frees the storage first.
  // Pass 04 (M03-04): row-map metadata admitted before allocation.
  core::MemoryReservation m_row_map_reservation{};
  core::MemoryReservation m_staging_reservation{};
  std::vector<LocalPatch> m_patches;
  std::vector<mhd::MhdRemotePatchDescriptor> m_remote;
  std::unique_ptr<mhd::MhdLevelStepper> m_stepper;
  std::uint64_t m_fingerprint = 0U;
  // Pass 09: domain of the last bind (regrid planning rebinds a stale
  // hierarchy collectively before reading the directory).
  MhdDomainSpec m_bound_domain{};
  bool m_has_bound_domain = false;
  // Global wire epoch = digest(canonical global directory) (+) collectively
  // committed rebuild generation (pass 04, M03-01).
  std::uint64_t m_hierarchy_epoch = 0U;
  std::uint64_t m_hierarchy_generation = 0U;
  std::uint64_t m_directory_digest = 0U;
  std::int32_t m_finest_level = 0;
  std::array<double, 3> m_base_spacing{};
  const double* m_bound_face_data = nullptr;
  std::uint64_t m_bound_identity_generation = 0U;
  mhd::MhdLevelAdvanceResult m_last{};
  MhdRuntimeTelemetry m_telemetry{};
  bool m_warned_unqualified = false;
  [[nodiscard]] bool dualEnergy() const noexcept {
    return m_config.mhd.dual_energy != core::MhdDualEnergyConfigMode::kOff;
  }
  [[nodiscard]] std::uint64_t gasStagingLanes() const noexcept { return dualEnergy() ? 7U : 6U; }
  void recordDualEnergyLedger(core::SimulationState& state) noexcept;
  // Pass 05 (M03-02): composition producer state (bind-scoped caches).
  bool m_composition_transport = false;
  bool m_composition_mode_prepared = false;  // pass 20A: mode agreed at least once
  core::MemoryReservation m_composition_reservation{};
  std::vector<std::vector<mhd::MhdBoundaryFaceNeighbour>> m_face_neighbours;
  std::vector<RemoteCellIdentity> m_remote_cells;  // sorted (patch_id, cell)
  // Pass 19 (M07-09/M07-10): composition particle closure and the private
  // in-attempt composition state of the current advance(). The lease covers
  // the closure weight vectors and the mode's rate operator.
  core::MemoryReservation m_closure_reservation{};
  physics::CompositionParticleClosure m_closure{};
  bool m_closure_lane = false;
  // MHD-21B: equilibrium_primordial stores no species, so mu follows the stage
  // thermal state through the chemistry solver. Built with the mode; the delta
  // is the post-ideal composition of the current attempt (empty before it).
  struct EquilibriumClosure {
    physics::BaryonicDataProducts data;
    physics::ThermochemistryOperatorConfig config;
    std::unique_ptr<physics::ThermochemistrySolver> solver;
    physics::CompositionLayout layout;
  };
  [[nodiscard]] double equilibriumInverseMu(const core::SimulationState& state, std::size_t index,
                                            std::size_t cell, double rho_comoving, double pressure_comoving,
                                            double scale_factor) const;
  std::unique_ptr<EquilibriumClosure> m_equilibrium;
  std::span<const double> m_equilibrium_delta{};
  const CompositionAttemptHooks* m_attempt_hooks = nullptr;
  bool m_attempt_open = false;      // buildCompositionTransfers allowed (inside the hook)
  bool m_attempt_prepared = false;  // a prepared composition awaits commit
  // Attempt-end gas mass per dense row (lease declared before the buffer).
  core::MemoryReservation m_accepted_mass_reservation{};
  std::vector<double> m_accepted_mass;
};

}  // namespace cosmosim::workflows::internal
