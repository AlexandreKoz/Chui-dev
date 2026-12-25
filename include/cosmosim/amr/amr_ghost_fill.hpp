#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "cosmosim/amr/amr_hydro_geometry.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"

namespace cosmosim::amr {

enum class AmrGhostSourceResidency : std::uint8_t {
  kLocal,
  kRemoteReadOnly,
};

struct AmrHydroGhostFillPatch {
  AmrHydroPatchGeometry* geometry = nullptr;
  hydro::HydroConservedStateSoa* conserved = nullptr;
  AmrGhostSourceResidency residency = AmrGhostSourceResidency::kLocal;
  std::uint64_t ghost_hydro_epoch = 0;
  std::uint64_t expected_ghost_hydro_epoch = 0;
  // The finite-volume solver consumes ghost states before MUSCL-Hancock
  // reconstruction.  ghost_fill_time_code is therefore the step-start time
  // for the patch update, not an implicit predictor half-time.
  double target_state_time_code = 0.0;
  double ghost_fill_time_code = 0.0;
  double source_current_state_time_code = 0.0;
  const core::AmrTemporalBoundaryHistoryStore* temporal_boundary_history = nullptr;
  // Legacy dense-remote coverage mask retained only for compatibility with
  // validation callers that still provide a fully materialized remote patch.
  // Production distributed hydro uses AmrHydroSparseGhostSource instead.
  std::span<const std::uint8_t> available_real_cells;
  bool enable_temporal_coarse_to_fine = false;
  bool requires_ghost_fill = true;
  // CHUI Part 3: periodic box extent of the patch coordinate frame. All zero
  // (default) = non-periodic. When set, ghost probe points and fine-to-coarse
  // ghost volumes of THIS target are canonicalized into [0, L) so neighbours
  // across the periodic box boundary resolve to their real (local or remote)
  // patch instead of being treated as missing.
  std::array<double, 3> periodic_box_extent_comoving{0.0, 0.0, 0.0};
  // P1-HYDRO-02: physical (domain) boundary condition of the hierarchy. Used
  // only for deep stencil-only layers (ghost_layer > 1) of an interface
  // ghost column whose probe leaves every patch, i.e. a non-periodic domain
  // edge behind a neighbour patch thinner than the stencil. kReflective
  // mirrors the column across that wall (normal momentum reversed, exactly
  // the physical reflective closure); every other kind keeps the zero-gradient
  // continuation (the open/outflow closure). Appended last so existing
  // designated initializers keep their meaning; default preserves old callers.
  hydro::HydroBoundaryKind physical_boundary_kind = hydro::HydroBoundaryKind::kOpen;
  // P1-55-02: declared global (hierarchy) domain [origin, origin + extent)
  // in the patch coordinate frame, per axis. A deep or edge stencil ghost may
  // use the physical closure on a NON-periodic axis only beyond a wall of
  // this domain; any other unresolved stencil cell is an in-domain missing
  // source and fails closed. A face classified kPhysical must lie on a
  // declared wall (otherwise neighbour metadata is missing and the fill
  // fails). Extent 0 on an axis = undeclared: only a target face that is
  // itself kPhysical counts as a wall there (standalone/validation callers).
  // Appended last; defaults preserve existing designated initializers.
  std::array<double, 3> domain_origin_comoving{0.0, 0.0, 0.0};
  std::array<double, 3> domain_extent_comoving{0.0, 0.0, 0.0};
  // I01 / BAR-B03 ISM regime of donor-built ghosts. Active when the TARGET
  // provides `ghost_closure` (one record per ghost slot, default-initialized);
  // then the target also needs `closure_context` (closure, scale factor,
  // redshift) and every local source `ism_regime_tag_by_row` (the composition
  // tag lane, indexed by state row). Sparse remote donors carry their own tag.
  // Ghosts whose donors share a tag get that gate; otherwise the record holds
  // the donor-averaged pressure and signal speed (see HydroGhostClosure).
  std::span<hydro::HydroGhostClosure> ghost_closure;
  std::span<const std::uint8_t> ism_regime_tag_by_row;
  const hydro::HydroSourceContext* closure_context = nullptr;
  hydro::HydroDualEnergyPolicy dual_energy{};
};

// P1-55-01 / H02 dual-energy contract of fillAmrHydroGhostCells: when the
// target SoA has its auxiliary internal-energy lane enabled, every ghost row
// receives rho*e formed by exactly the operator that formed its conserved
// state (single-source injection, equal-volume fine->coarse mean, temporal
// (1-alpha)/alpha blend from the persistent history, sparse MPI owner rho*e,
// physical/closure copy or mirror). Callers must initialize the target's and
// every local source's REAL-cell auxiliary lane with rho*e from the canonical
// specific internal energy (NaN = unknown). A ghost touching any unknown
// source is stored as NaN (explicitly invalid; the solver uses E - K and
// counts it). Without an enabled lane on the target nothing is written.

struct AmrHydroSparseRemoteCell {
  std::uint32_t patch_local_cell = 0U;
  std::uint64_t gas_cell_id = 0U;
  hydro::HydroConservedState conserved{};
  // H02/G3.1: the owner's canonical SPECIFIC internal energy (code units).
  // The ghost filler forms this cell's auxiliary density as
  // conserved.mass_density_comoving * internal_energy_code and averages /
  // interpolates that density with the conserved state (P1-55-01). A
  // temporally interpolated remote cell stores (interpolated rho*e) /
  // (interpolated rho) so the product is the interpolated density. NaN =
  // unknown (every ghost touching it is marked invalid, counted).
  double internal_energy_code = std::numeric_limits<double>::quiet_NaN();
  // I01: the owner's authoritative ISM regime tag (0 resolved, 1 effective);
  // k_amr_remote_ism_regime_tag_unknown when the owner carries none.
  std::uint8_t ism_regime_tag = 0xFFU;
};
inline constexpr std::uint8_t k_amr_remote_ism_regime_tag_unknown = 0xFFU;

struct AmrHydroSparseGhostSource {
  const PatchDescriptor* patch = nullptr;
  int owner_rank = 0;
  std::uint64_t ghost_hydro_epoch = 0U;
  std::uint64_t expected_ghost_hydro_epoch = 0U;
  double source_current_state_time_code = 0.0;
  std::span<const AmrHydroSparseRemoteCell> cells;
};

struct AmrHydroGhostFillDiagnostics {
  std::size_t physical_ghosts_filled = 0;
  std::size_t same_level_ghosts_filled = 0;
  std::size_t coarse_to_fine_ghosts_filled = 0;
  std::size_t fine_to_coarse_ghosts_filled = 0;
  std::size_t temporal_coarse_to_fine_ghosts_filled = 0;
  std::size_t temporal_endpoint_ghosts_filled = 0;
  std::size_t skipped_remote_ghosts = 0;
  std::size_t stale_epoch_rejections = 0;
  std::size_t temporal_same_level_mismatch_rejections = 0;
  std::size_t temporal_history_missing_rejections = 0;
  std::size_t temporal_history_invalid_rejections = 0;
  std::size_t temporal_time_out_of_range_rejections = 0;
  std::size_t temporal_fine_to_coarse_misalignment_rejections = 0;
  std::size_t temporal_geometry_mismatch_rejections = 0;
  std::size_t temporal_identity_mismatch_rejections = 0;
  std::size_t missing_source_records = 0;
  std::size_t unresolved_ghosts = 0;
  // Deep stencil-only layers continued by zero gradient (domain edge behind a
  // thin neighbour patch): counted reconstruction-order reductions.
  std::size_t deep_layer_extrapolated_ghosts = 0;
  // Deep stencil-only layers behind a reflective domain wall filled by the
  // exact mirror image of the column (not an order reduction).
  std::size_t deep_layer_reflected_ghosts = 0;
  // P1-HYDRO-02 edge stencil ghosts: filled (any route), filled through the
  // physical domain closure on at least one crossed axis (open copy or
  // reflective mirror: exact, not an order reduction), and the counted
  // degenerate subset (reflective mirror depth exceeds the patch extent, the
  // only edge case that falls back to zero-gradient continuation).
  std::size_t edge_stencil_ghosts_filled = 0;
  std::size_t edge_stencil_physical_closures = 0;
  // Retired by P2-55-03 (thin-patch reflective mirrors are now resolved
  // through the neighbour patch beyond the opposite face, or rejected). Kept
  // for telemetry/ABI compatibility; never incremented.
  std::size_t edge_stencil_degenerate_closures = 0;
  // P1-55-02 distinct closure/rejection telemetry. Valid physical closures are
  // deep_layer_extrapolated_ghosts (open wall), deep_layer_reflected_ghosts
  // (reflective wall) and edge_stencil_physical_closures; stale remote data is
  // stale_epoch_rejections. The rejections below always throw.
  std::size_t in_domain_missing_source_rejections = 0;
  std::size_t unsupported_closure_geometry_rejections = 0;
  std::size_t physical_face_inside_domain_rejections = 0;
  // P1-55-01: ghost rows whose auxiliary rho*e was transferred with the same
  // operator as the conserved state, and rows explicitly marked invalid (NaN)
  // because a contributing source had no auxiliary value.
  std::size_t auxiliary_internal_energy_ghosts_transferred = 0;
  std::size_t auxiliary_internal_energy_ghosts_invalid = 0;
};

[[nodiscard]] std::uint64_t amrPatchGeometryFingerprint(const PatchDescriptor& patch);

// Capture the start/end conserved states for coarse patches participating in a
// local AMR subcycle.  The history is persistent state: callers may checkpoint
// after the coarse advance and resume fine substeps using the same records.
void captureAmrTemporalBoundaryHistoryStart(
    core::SimulationState& state,
    std::span<const PatchDescriptor> patches,
    double interval_start_code,
    double adiabatic_index, core::MemoryGovernor* governor = nullptr);
void captureAmrTemporalBoundaryHistoryEnd(
    core::SimulationState& state,
    std::span<const PatchDescriptor> patches,
    double interval_end_code,
    double adiabatic_index, core::MemoryGovernor* governor = nullptr);
void retireAmrTemporalBoundaryHistory(core::SimulationState& state, core::MemoryGovernor* governor = nullptr);

// CHUI Part 3 Milestone I: nested per-level intervals for recursive
// subcycling (>= 3 levels). StartForLevel captures only level-`level` coarse
// sources and refuses if that level already has an open interval; records of
// other levels are preserved. EndForLevel completes only that level (level
// -1 = all, the historical behaviour); RetireLevel removes only that level.
// Start/end build admitted candidates and publish once. Any allocation,
// identity, geometry, state or admission failure preserves every old record.
// Retirement allocates no record storage; pass the same governor used at
// capture to reconcile released nested capacities. Defaults preserve callers.
void captureAmrTemporalBoundaryHistoryStartForLevel(
    core::SimulationState& state, std::span<const PatchDescriptor> patches, int level,
    double interval_start_code, double adiabatic_index, core::MemoryGovernor* governor = nullptr);
void captureAmrTemporalBoundaryHistoryEndForLevel(
    core::SimulationState& state, std::span<const PatchDescriptor> patches, int level,
    double interval_end_code, double adiabatic_index, core::MemoryGovernor* governor = nullptr);
void retireAmrTemporalBoundaryHistoryLevel(
    core::SimulationState& state, int level, core::MemoryGovernor* governor = nullptr);


// A single reusable selection is sufficient: at most one record per source
// cell can contribute to any ghost. No theoretical refinement-volume bitmap
// or per-candidate cell-index vector is materialized.
[[nodiscard]] std::uint64_t amrGhostFillScratchBytes(
    std::span<const AmrHydroGhostFillPatch> patches,
    std::span<const AmrHydroSparseGhostSource> remote_sources);

[[nodiscard]] AmrHydroGhostFillDiagnostics fillAmrHydroGhostCells(
    std::span<AmrHydroGhostFillPatch> patches,
    std::span<const AmrHydroSparseGhostSource> remote_sources,
    double adiabatic_index, core::MemoryGovernor* governor);

[[nodiscard]] AmrHydroGhostFillDiagnostics fillAmrHydroGhostCells(
    std::span<AmrHydroGhostFillPatch> patches,
    double adiabatic_index);

[[nodiscard]] AmrHydroGhostFillDiagnostics fillAmrHydroGhostCells(
    std::span<AmrHydroGhostFillPatch> patches,
    std::span<const AmrHydroSparseGhostSource> remote_sources,
    double adiabatic_index);

}  // namespace cosmosim::amr
