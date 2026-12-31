#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/gravity/gravity_communication_arena.hpp"
#include "cosmosim/gravity/gravity_state_identity.hpp"
#include "cosmosim/gravity/pm_solver.hpp"
#include "cosmosim/gravity/tree_gravity.hpp"
#include "cosmosim/gravity/tree_pm_split_kernel.hpp"

namespace cosmosim::gravity {

// Short-range exchange wire record widths. The coordinator's host packet
// structs are layout-compatible with these widths on supported ABIs; that
// identity is compile-time enforced by static_assert next to the packet
// definitions in tree_pm_coupling.cpp, so a padding change on a supported ABI
// fails the build instead of silently letting wire bytes stand in for host
// object bytes. Gravity memory estimation reuses the same constants so
// protocol and budget arithmetic cannot drift apart.
inline constexpr std::size_t kTreePmShortRangeRequestWireBytes = 96U;
inline constexpr std::size_t kTreePmShortRangeResponseWireBytes = 88U;
inline constexpr std::size_t kTreePmResidualBlockSize = 64U;
inline constexpr std::size_t k_tree_pm_leaf_lanes = 16U;
// One bounded scratch block per worker, allocated before traversal. No source
// duplication proportional to N. Contributions are summed in original order.
struct alignas(64) TreePmLeafScratch {
  std::array<double, k_tree_pm_leaf_lanes> dx, dy, dz, mass, epsilon2;
  std::array<double, k_tree_pm_leaf_lanes> r2, softened, coefficient, ax, ay, az;
  std::array<std::uint8_t, k_tree_pm_leaf_lanes> valid;
};
// One bundle per worker; no pair/node hot-path atomics or shared cache lines.
struct alignas(64) TreePmTraversalCounters {
  std::uint64_t visited_nodes = 0;
  std::uint64_t accepted_nodes = 0;  // compatibility: leaves + internal nodes
  std::uint64_t opened_nodes = 0;
  std::uint64_t direct_pair_evaluations = 0;
  std::uint64_t cutoff_pruned_nodes = 0;
  std::uint64_t cutoff_skipped_pairs = 0;
  std::uint64_t remote_pairs_pruned_by_bounds = 0;
  std::uint64_t accepted_internal_multipoles = 0;
  std::uint64_t accepted_leaves = 0;
  std::uint64_t selected_mac_rejections = 0;
  std::uint64_t relative_mac_rejections = 0;
  std::uint64_t skipped_geometry_evaluations = 0;  // COM/envelope/softening not tested
  std::uint64_t skipped_mac_evaluations = 0;  // fast accounting only; never a pass
  std::uint64_t maximum_angle_rejections = 0;
  std::uint64_t strict_envelope_rejections = 0;
  std::uint64_t softening_rejections = 0;
  std::uint64_t near_node_rejections = 0;
  std::uint64_t cutoff_containment_rejections = 0;
  std::uint64_t geometric_history_fallbacks = 0;
  std::uint64_t targets = 0;
  // Eligible targets with an installed table, not per-pair interpolation hits.
  std::uint64_t residual_lookup_targets = 0;
  // Targets selecting AVX2 leaf staging, not a count of vectorized pairs.
  std::uint64_t simd_leaf_targets = 0;
  // Opt-in group walk effectiveness (local owned targets only). Groups and
  // grouped targets count successful shared interaction lists; fallback
  // targets were evaluated by the per-target walk although the group walk was
  // active for the solve, split by first failing per-group condition.
  std::uint64_t group_walk_groups = 0;
  std::uint64_t group_walk_grouped_targets = 0;
  std::uint64_t group_walk_target_group_size_max = 0;
  std::uint64_t group_walk_fallback_targets = 0;
  std::uint64_t group_walk_fallback_no_leaf = 0;
  std::uint64_t group_walk_fallback_softening = 0;
  std::uint64_t group_walk_fallback_history = 0;
  std::uint64_t group_walk_fallback_geometry = 0;
  // Per-target source-leaf culling: candidate leaves listed for a target,
  // leaves rejected by the conservative periodic AABB-to-target distance, and
  // source particles in the surviving leaves (the vectorized loop length).
  std::uint64_t group_walk_candidate_leaves = 0;
  std::uint64_t group_walk_culled_leaves = 0;
  std::uint64_t group_walk_candidate_particles = 0;
  // Largest per-worker interaction-list entry count observed (scratch high-water).
  std::uint64_t group_walk_list_entries_max = 0;
  // Summed logical-block work time; no per-target clock reads.
  double elapsed_work_ms = 0.0;
  double block_work_ms_max = 0.0;
};
inline constexpr std::size_t kTreePmResidualCounterBytes = sizeof(TreePmTraversalCounters);
// Optional worker scratch, separate from the aligned hot counter bundle.
inline constexpr std::size_t kTreePmResidualSpatialCounterBytes =
    2U * sizeof(std::array<std::uint64_t, parallel::k_spatial_work_bin_count>);

// Why TreePM declined the installed authoritative top-domain geometry and
// used the conservative local-tree root packet instead.
enum class TreePmDomainGeometryFallbackReason : std::uint32_t {
  kNone = 0,
  kNoGeometryInstalled = 1,
  kStaleSourceGeneration = 2,
  kDecompositionEpochMismatch = 3,
  kSourceCoverageFailure = 4,
  kGeometryPreparationFailure = 5,
  kCollectivePeerFallback = 6,
};

[[nodiscard]] inline const char* treePmDomainGeometryFallbackReasonName(
    TreePmDomainGeometryFallbackReason reason) noexcept {
  switch (reason) {
    case TreePmDomainGeometryFallbackReason::kNone:
      return "none";
    case TreePmDomainGeometryFallbackReason::kNoGeometryInstalled:
      return "no_geometry_installed";
    case TreePmDomainGeometryFallbackReason::kStaleSourceGeneration:
      return "stale_source_generation";
    case TreePmDomainGeometryFallbackReason::kDecompositionEpochMismatch:
      return "decomposition_epoch_mismatch";
    case TreePmDomainGeometryFallbackReason::kSourceCoverageFailure:
      return "source_coverage_failure";
    case TreePmDomainGeometryFallbackReason::kGeometryPreparationFailure:
      return "geometry_preparation_failure";
    case TreePmDomainGeometryFallbackReason::kCollectivePeerFallback:
      return "collective_peer_fallback";
  }
  return "unknown";
}

// Shared compact active-set view for force accumulation ownership.
struct TreePmForceAccumulatorView {
  // By default each active index identifies a local source particle and its
  // coordinates are read from the source arrays. When all three explicit
  // target-position spans are present, they are authoritative instead;
  // UINT32_MAX then denotes a target with no local source/self identity.
  std::span<const TreeLocalIndex> active_particle_index;
  std::span<double> accel_x_comoving;
  std::span<double> accel_y_comoving;
  std::span<double> accel_z_comoving;
  // Optional previous total-acceleration magnitude used by the relative
  // force-error MAC. Missing or non-finite entries select the deterministic
  // COM-distance fallback for that target.
  std::span<const double> previous_acceleration_magnitude_code{};
  std::span<const double> target_pos_x_comoving{};
  std::span<const double> target_pos_y_comoving{};
  std::span<const double> target_pos_z_comoving{};
  // Optional compact PM-only output, captured before the residual is added.
  // All three spans must cover the active set. Empty for ordinary KDK.
  std::span<double> long_range_accel_x_comoving{};
  std::span<double> long_range_accel_y_comoving{};
  std::span<double> long_range_accel_z_comoving{};
  // Optional source-indexed Tree-only lanes. Each active source row is reset
  // and accumulated directly, avoiding subtraction of nearly equal PM/total
  // values. Requires indexed local source targets, not independent positions.
  std::span<double> short_range_accel_x_comoving{};
  std::span<double> short_range_accel_y_comoving{};
  std::span<double> short_range_accel_z_comoving{};
  // Optional source-indexed encounter lane (same extent contract as the
  // Tree-only lanes): the squared comoving separation of the nearest distinct
  // direct-summed source inside r_cut, +infinity when none. Each active row is
  // reset to +infinity and min-combined across local and remote tree parts.
  // Consumed by the hierarchical encounter timestep criterion.
  std::span<double> short_range_nearest_pair_r2_comoving{};

  void reset() const;
  void addToActiveSlot(std::size_t active_slot, double ax_comoving, double ay_comoving, double az_comoving) const;
  void addShortRangeToActiveSlot(std::size_t active_slot, double ax_comoving, double ay_comoving, double az_comoving) const;
  void noteNearestPairToActiveSlot(std::size_t active_slot, double nearest_pair_r2_comoving) const;
};

enum class TreePmAcceptancePolicy : std::uint8_t {
  kStrictReference,
  kAdaptiveRelative,
};

// Error estimate compared with alpha*|a_previous| by the adaptive policy.
// kResidualDerivative: second-order proxy with derivatives of the screened
//   residual kernel (residualAccuracyProxy); conservative, one erf/exp per test.
// kRelativeMonopole: classic relative criterion G M l^2 <= alpha |a| r^4
//   (the leading monopole truncation scale); multiplies only. For accepted
//   quadrupoles it overestimates the remaining error, so alpha must be
//   calibrated by measured force errors, not read as an error bound.
enum class TreePmAdaptiveErrorEstimator : std::uint8_t {
  kResidualDerivative,
  kRelativeMonopole,
};

// Treatment of internal nodes that straddle the short-range cutoff sphere in
// the adaptive policy (the strict reference always contains).
// kContainNode: an accepted node must lie entirely inside r_cut; straddling
//   nodes are opened down to leaves and individual pairs are truncated.
// kComDistance: a straddling node may pass the MAC and is evaluated at its
//   COM distance; it contributes nothing when that distance exceeds r_cut.
//   Mass of an accepted node beyond r_cut then feeds the residual kernel
//   untruncated, where the residual is already the small Gaussian tail.
enum class TreePmCutoffNodePolicy : std::uint8_t {
  kContainNode,
  kComDistance,
};

// Per-worker interaction-list storage for the opt-in TreePM group walk.
// Accepted source leaves are kept one entry per leaf (not merged) so each
// target can cull leaves whose cell lies entirely beyond r_cut. The leaf
// geometry lanes hold the leaf cell center as a minimum-image offset from the
// group center and the leaf cell half width; they are bounded by the list
// length (no O(N) copy) and reused across groups.
struct TreePmGroupWalkWorkerScratch {
  std::vector<TreeLocalIndex> multipole_nodes;
  std::vector<TreeLocalIndex> range_begin;
  std::vector<TreeLocalIndex> range_end;
  std::vector<double> leaf_offset_x;
  std::vector<double> leaf_offset_y;
  std::vector<double> leaf_offset_z;
  std::vector<double> leaf_half_size;
};

// Why the requested group walk was not used for a solve. kActive means the
// shared-list path ran; individual groups may still fall back (see
// TreePmTraversalCounters::group_walk_fallback_*).
enum class TreePmGroupWalkStatus : std::uint32_t {
  kNotRequested = 0,
  kActive = 1,
  kNoLocalTree = 2,
  kIncompatiblePolicy = 3,
  kNonUniformSourceSoftening = 4,
  kGaussianTableUnavailable = 5,
  kCutoffOutsideTable = 6,
  kSpatialWorkHistoryEnabled = 7,
  kLookupScalingUnrepresentable = 8,
};

[[nodiscard]] inline const char* treePmGroupWalkStatusName(TreePmGroupWalkStatus status) noexcept {
  switch (status) {
    case TreePmGroupWalkStatus::kNotRequested: return "not_requested";
    case TreePmGroupWalkStatus::kActive: return "active";
    case TreePmGroupWalkStatus::kNoLocalTree: return "no_local_tree";
    case TreePmGroupWalkStatus::kIncompatiblePolicy: return "incompatible_policy";
    case TreePmGroupWalkStatus::kNonUniformSourceSoftening: return "non_uniform_source_softening";
    case TreePmGroupWalkStatus::kGaussianTableUnavailable: return "gaussian_table_unavailable";
    case TreePmGroupWalkStatus::kCutoffOutsideTable: return "cutoff_outside_table";
    case TreePmGroupWalkStatus::kSpatialWorkHistoryEnabled: return "spatial_work_history_enabled";
    case TreePmGroupWalkStatus::kLookupScalingUnrepresentable: return "lookup_scaling_unrepresentable";
  }
  return "unknown";
}

struct TreePmOptions {
  PmSolveOptions pm_options{};
  TreeGravityOptions tree_options{};
  TreePmSplitPolicy split_policy{};
  TreePmAcceptancePolicy acceptance_policy = TreePmAcceptancePolicy::kStrictReference;
  double adaptive_maximum_opening_angle = 0.25;
  TreePmAdaptiveErrorEstimator adaptive_error_estimator = TreePmAdaptiveErrorEstimator::kResidualDerivative;
  TreePmCutoffNodePolicy cutoff_node_policy = TreePmCutoffNodePolicy::kContainNode;
  // Opt-in group walk (docs/tree_pm_coupling.md): one tree walk per leaf of
  // active targets with a group-conservative relative_monopole criterion and
  // a vectorized Gaussian-table pair kernel. Effective only for the local
  // adaptive relative_monopole path with uniform softening and Gaussian pair
  // lookup; other cases use the per-target walk.
  bool group_walk_enabled = false;
  // Target grouping for the group walk. 0 keeps the legacy grouping (the
  // active targets of one source-tree leaf). N > 0 groups up to N consecutive
  // tree-order targets inside one residual block, closing a group early when
  // its AABB would exceed group_walk_max_extent_cutoff_fraction * r_cut on any
  // axis, so groups stay spatially coherent independent of tree leaf size.
  std::size_t group_walk_target_group_size = 0;
  double group_walk_max_extent_cutoff_fraction = 0.5;
  // Opt-in until force qualification; affects direct leaf pairs only.
  bool gaussian_pair_lookup_enabled = false;
  bool full_residual_lookup_enabled = false;
  bool leaf_simd_enabled = false;
  // Shared analytic derivatives for accepted multipoles only. The adaptive
  // MAC keeps its established analytic error proxy independently of this flag.
  bool radial_coefficients_enabled = false;
  // True retains overlapping forensic rejection counters. False skips MAC work
  // after an independent failed guard and increments skipped_mac_evaluations.
  bool full_mac_diagnostics = true;
  // Production and diagnostic target scheduling. Default remains 64.
  std::size_t residual_block_size = kTreePmResidualBlockSize;
  bool spatial_work_history_enabled = false;
  // Exact snapshot reuse and certified motion refit are independent policies.
  bool identical_source_tree_reuse_enabled = false;
  bool topology_refit_enabled = false;
  // Nonzero certifies unchanged dense source-row identity. Rank-local token,
  // not a collective generation; unknown/reordered views reject motion refit.
  std::uint64_t source_layout_generation = 0U;
  // Nonzero certifies that every source row's mass is unchanged while this
  // rank-local token (and the mass lane extent/address) is unchanged; the
  // uniform-mass test of the tree-order gather is then reused instead of
  // rescanning the lane each solve. 0 = unknown: scan every solve.
  std::uint64_t source_mass_generation = 0U;
  // Integrator split operator: evaluate ONLY the complementary short-range
  // force, without interpolating or reusing a stale PM field. Long-range kicks
  // have separate synchronized endpoint authority in hierarchical KDK.
  bool short_range_only = false;
  // Diagnostic-only global reductions (empty source/target rank counts).
  // Collective when true; the runtime disables them on hierarchical fine
  // ticks so no collective runs per tick solely for telemetry.
  bool reduce_global_diagnostics = true;
  // Experimental PM reuse (core::TreePmPmReusePolicy::kStaleWithinCadence):
  // admit a long-range field built from an earlier source generation / force
  // epoch, provided field version, decomposition epoch, build scale factor,
  // mesh, split and boundary all match. False keeps exact-state reuse only.
  bool allow_stale_long_range_field = false;
  bool enable_zoom_long_range_correction = false;
  PmGridShape zoom_focused_pm_shape{};
  // Signed point masses that act through the periodic mesh only, without the
  // Gaussian split, and are never tree sources (neutrino particles, A9).
  // `enabled` is rank-uniform; the spans are this rank's rows. Read on
  // long-range refreshes, whose force then holds both contributions.
  struct MeshOnlySources {
    bool enabled = false;
    std::span<const double> pos_x_comoving;
    std::span<const double> pos_y_comoving;
    std::span<const double> pos_z_comoving;
    std::span<const double> mass_code;
  };
  MeshOnlySources mesh_only_sources{};
  std::span<const std::uint8_t> source_is_high_res;
  std::span<const std::uint8_t> active_is_high_res;
  double zoom_region_center_x_comoving = 0.0;
  double zoom_region_center_y_comoving = 0.0;
  double zoom_region_center_z_comoving = 0.0;
  double zoom_region_radius_comoving = 0.0;
  double zoom_contamination_radius_comoving = 0.0;
  // Runtime identity carried by every distributed short-range request and
  // response. The workflow owns these epochs; the coordinator owns only its
  // per-instance exchange sequence.
  DecompositionEpoch decomposition_epoch{};
  // Authoritative compact top-domain geometry owned by src/parallel. Empty is
  // an explicit lower-capability fallback to the derived local tree-root
  // envelope used by older/reduced workflow paths.
  std::span<const parallel::TopDomainLeaf> authoritative_domain_leaves;
  // Monotonic identity of the physical source snapshot represented by a PM
  // field. Reuse is legal only when this generation still matches. The
  // workflow owns this token; it must advance when source positions/masses or
  // source membership change.
  GravitySourceGeneration source_generation{};
  // Source generation the installed authoritative top-domain leaves were
  // refit against. TreePM uses authoritative geometry only when this equals
  // source_generation; otherwise it falls back conservatively and reports
  // TreePmDomainGeometryFallbackReason::kStaleSourceGeneration.
  GravitySourceGeneration authoritative_geometry_source_generation{};
  PmFieldVersion pm_field_version{};
  ForceEvaluationEpoch force_epoch{};
  std::uint64_t tree_exchange_batch_bytes = 4ULL * 1024ULL * 1024ULL;
  std::uint64_t zoom_high_res_allgather_limit_bytes = 256ULL * 1024ULL * 1024ULL;
};

struct TreePmDiagnostics {
  TreePmTraversalCounters local_traversal{};
  TreePmTraversalCounters incoming_traversal{};
  std::array<double, parallel::k_spatial_work_bin_count> spatial_work_per_target{};
  std::uint64_t spatial_work_history_solves = 0;
  // Group-walk selection for this solve: requested flag and the
  // TreePmGroupWalkStatus value (kActive when the shared-list path ran).
  std::uint64_t group_walk_requested = 0;
  std::uint64_t group_walk_status = 0;
  // Nonempty worker-region summaries for the current force only. Work time
  // is summed logical-block time, not an additive force-phase wall timer.
  std::uint64_t worker_region_count = 0;
  double worker_targets_min = 0.0;
  double worker_targets_max = 0.0;
  double worker_visits_max = 0.0;
  double worker_pairs_max = 0.0;
  double worker_multipoles_max = 0.0;
  double worker_work_ms_min = 0.0;
  double worker_work_ms_max = 0.0;
  double worker_work_ms_sum = 0.0;
  std::uint64_t local_source_count = 0;
  std::uint64_t local_active_target_count = 0;
  std::uint64_t empty_source_rank_count = 0;
  std::uint64_t empty_target_rank_count = 0;
  // 1 when the two empty-rank counts above are global (one diagnostic
  // reduction); 0 when TreePmOptions::reduce_global_diagnostics skipped it
  // and they are rank-local.
  std::uint64_t global_diagnostics_reduced = 0;
  std::uint64_t local_tree_node_count = 0;
  std::uint64_t remote_hierarchy_packet_count = 0;
  std::uint64_t communicating_peer_count = 0;
  std::uint64_t top_level_domain_leaf_count = 0;
  std::uint64_t authoritative_domain_leaf_count = 0;
  // Authoritative top-domain geometry lifecycle for this force solve.
  std::uint64_t domain_geometry_source_generation = 0;
  std::uint64_t current_gravity_source_generation = 0;
  std::uint64_t domain_geometry_fresh = 0;
  std::uint64_t domain_geometry_fallback_used = 0;
  std::uint64_t domain_geometry_fallback_reason = 0;
  std::uint64_t domain_geometry_uncovered_source_count = 0;
  std::uint64_t domain_hierarchy_node_count = 0;
  std::uint64_t domain_cache_hit_count = 0;
  std::uint64_t domain_cache_miss_count = 0;
  std::uint64_t graph_cache_hit_count = 0;
  std::uint64_t graph_cache_miss_count = 0;
  // Hits served by a cached symmetric graph whose peers strictly cover the
  // current request set (subset reuse), included in graph_cache_hit_count.
  std::uint64_t graph_cache_superset_hit_count = 0;
  // Group-walk leaf map rebuilt (new tree topology) versus reused across a
  // certified refit or identical-source reuse, for this solve.
  std::uint64_t topology_cache_rebuilds = 0;
  std::uint64_t topology_cache_reuses = 0;
  // Uniform-mass test of the tree-order gather: full lane scans versus
  // certified reuse (TreePmOptions::source_mass_generation).
  std::uint64_t mass_uniformity_scans = 0;
  std::uint64_t mass_uniformity_reuses = 0;
  // 1 when the tree-order mass lane was released for a uniform population.
  std::uint64_t uniform_source_mass_lane_released = 0;
  std::uint64_t let_candidate_peer_count = 0;
  std::uint64_t let_exported_target_count = 0;
  std::uint64_t let_imported_target_count = 0;
  std::uint64_t let_wire_bytes_sent = 0;
  std::uint64_t let_wire_bytes_received = 0;
  // Compatibility alias: four-wire-buffer high-water only.
  std::uint64_t let_high_water_bytes = 0;
  std::uint64_t let_wire_buffer_high_water_bytes = 0;
  std::uint64_t let_known_workspace_high_water_bytes = 0;
  std::uint64_t communication_arena_capacity_bytes = 0;
  std::uint64_t communication_arena_logical_high_water_bytes = 0;
  // Per-phase logical high-water (PM density, PM halo, PM interpolation, Tree
  // exchange), capacity growth events at idle boundaries, and retained
  // capacity never used by any phase on this rank.
  std::array<std::uint64_t, 4> communication_arena_phase_high_water_bytes{};
  std::uint64_t communication_arena_growth_events = 0;
  std::uint64_t communication_arena_unused_bytes = 0;
  // Workload-planned PM routing phase arena bytes versus the configured
  // worst-case ceiling (send+receive) for density and interpolation.
  std::uint64_t pm_density_routing_planned_bytes = 0;
  std::uint64_t pm_interpolation_routing_planned_bytes = 0;
  std::uint64_t pm_density_routing_ceiling_bytes = 0;
  std::uint64_t pm_interpolation_routing_ceiling_bytes = 0;
  double exported_targets_per_requested_target = 0.0;
  double let_discovery_ms = 0.0;
  double let_graph_setup_ms = 0.0;
  double let_communication_ms = 0.0;
  double let_overlap_local_work_ms = 0.0;
  double let_communication_wait_ms = 0.0;
  double let_overlap_efficiency = 0.0;
  // Incoming short-range remote-phase timer split. The compute timer
  // surrounds only validated incoming target force evaluation against this
  // rank's local tree; request decode/validation and response encode/pack are
  // separate timers, as are consensus and response exchange. The compatibility
  // alias let_remote_traversal_ms carries incoming compute only and never
  // decode+validation+hash+tree+encode as "traversal."
  double let_remote_traversal_ms = 0.0;
  double incoming_request_decode_validation_ms = 0.0;
  double incoming_remote_target_compute_ms = 0.0;
  double incoming_response_encode_pack_ms = 0.0;
  // Response count/displacement layout and response payload buffer sizing.
  double protocol_validation_ms = 0.0;
  double protocol_consensus_ms = 0.0;
  double response_exchange_ms = 0.0;
  std::uint64_t pm_solve_count = 0;
  std::uint64_t pm_reuse_count = 0;
  // Logical left+right halo values per scalar force component (not XYZ total).
  std::uint64_t pm_halo_value_count = 0;
  std::uint64_t pm_local_nx = 0;
  std::uint64_t pm_local_ny = 0;
  std::uint64_t pm_local_nz = 0;
  double mesh_spacing_comoving = 0.0;
  double asmth_cells = 0.0;
  double rcut_cells = 0.0;
  double split_scale_comoving = 0.0;
  double cutoff_radius_comoving = 0.0;
  double short_range_factor_at_split = 0.0;
  double long_range_factor_at_split = 0.0;
  double short_range_factor_at_cutoff = 0.0;
  double long_range_factor_at_cutoff = 0.0;
  double composition_error_at_split = 0.0;
  double max_relative_composition_error = 0.0;
  std::uint64_t residual_pruned_nodes = 0;
  std::uint64_t residual_pair_skips_cutoff = 0;
  // Exact pair-evaluation truth: residual_pair_evaluations =
  // local_pair_evaluations + incoming_remote_pair_evaluations. Local counts
  // targets owned by this rank; incoming counts remote targets evaluated
  // against this rank's tree. tree_profile.particle_particle_interactions
  // remains the combined residual total for downstream profile consumers.
  std::uint64_t residual_pair_evaluations = 0;
  std::uint64_t local_pair_evaluations = 0;
  std::uint64_t incoming_remote_pair_evaluations = 0;
  std::uint64_t residual_remote_request_packets = 0;
  std::uint64_t residual_remote_response_packets = 0;
  std::uint64_t residual_remote_request_bytes = 0;
  std::uint64_t residual_remote_response_bytes = 0;
  std::uint64_t residual_remote_request_batches = 0;
  std::uint64_t residual_remote_peer_participations = 0;
  std::uint64_t residual_remote_targets_with_requests = 0;
  std::uint64_t residual_remote_targets_without_requests = 0;
  std::uint64_t residual_remote_pairs_pruned_by_bounds = 0;
  // OpenMP residual execution provenance for this solve. Scratch high-water is
  // the retained contiguous worker-stack capacity, not a per-target estimate.
  std::uint64_t openmp_compiled = 0;
  std::uint64_t openmp_configured_workers = 0;
  std::uint64_t openmp_observed_workers = 0;
  std::uint64_t residual_local_target_count = 0;
  std::uint64_t residual_incoming_target_count = 0;
  std::uint64_t residual_worker_scratch_high_water_bytes = 0;
  std::uint64_t residual_remote_request_packets_max_peer = 0;
  std::uint64_t residual_remote_response_packets_max_peer = 0;
  double residual_remote_request_packet_imbalance_ratio = 0.0;
  std::uint64_t zoom_high_res_source_count = 0;
  std::uint64_t zoom_low_res_source_count = 0;
  std::uint64_t zoom_low_res_contamination_count = 0;
  std::uint64_t zoom_high_res_allgather_bytes = 0;
  std::uint64_t zoom_high_res_allgather_limit_bytes = 0;
  double zoom_low_res_contamination_mass_code = 0.0;
  double force_l2_pm_global = 0.0;
  double force_l2_pm_zoom_correction = 0.0;
  double force_l2_tree_short_range = 0.0;
  double force_l2_tree_short_range_local = 0.0;
  double force_l2_tree_short_range_remote = 0.0;
  double force_l2_total = 0.0;
  // Periodic TreePM builds its transient tree in one contiguous, seam-safe
  // unwrapped frame per axis. These root diagnostics make that geometry
  // contract directly testable without exposing mutable tree storage.
  double tree_root_half_size_comoving = 0.0;
  double tree_root_com_x_comoving = 0.0;
  double tree_root_com_y_comoving = 0.0;
  double tree_root_com_z_comoving = 0.0;
};

struct TreePmProfileEvent {
  PmProfileEvent pm_profile{};
  TreeGravityProfile tree_profile{};
  double tree_short_range_ms = 0.0;
  double coupling_overhead_ms = 0.0;
  double source_preprocess_ms = 0.0;
  double let_discovery_ms = 0.0;
  double let_graph_setup_ms = 0.0;
  double let_communication_ms = 0.0;
  double let_overlap_local_work_ms = 0.0;
  double let_communication_wait_ms = 0.0;
  double let_overlap_efficiency = 0.0;
  double remote_traversal_ms = 0.0;
  double incoming_request_decode_validation_ms = 0.0;
  double incoming_remote_target_compute_ms = 0.0;
  double incoming_response_encode_pack_ms = 0.0;
  double protocol_validation_ms = 0.0;
  double protocol_consensus_ms = 0.0;
  double response_exchange_ms = 0.0;
};

// Thin coordinator that makes TreePM ownership explicit and auditable.
class TreePmCoordinator {
 public:
  // Call only between solves. Release optional governed acceleration storage
  // when the next mandatory phase needs more headroom. Scientific state and
  // installed tree/PM generations are unaffected.
  void trimOptionalAccelerationCaches(std::uint64_t required_headroom_bytes);
  // Transactional rollback (multirate PM cycle rejection; call only between
  // solves, collectively on every rank). Drops the source-history-dependent
  // tree state so the next solve performs a full build from the restored
  // positions: the built tree (identical-source reuse and certified motion
  // refit candidates) and the topology-keyed order/leaf maps. Content-keyed
  // caches stay valid and are retained: LET domain leaves and hierarchy
  // (geometry fingerprint), the sparse peer graph (communication topology
  // only; payloads are exchanged every solve) and the uniform-mass
  // certificate (mass lanes are frozen inside a cycle). The long-range field
  // is not touched: no PM refresh occurs inside a cycle, so the mesh still
  // describes the restored cycle-opening sources.
  void invalidateSourceHistoryForRollback() noexcept;
  explicit TreePmCoordinator(PmGridShape pm_shape);
  TreePmCoordinator(PmGridShape pm_shape, parallel::PmSlabLayout pm_layout);
  TreePmCoordinator(
      PmGridShape pm_shape,
      parallel::PmSlabLayout pm_layout,
      parallel::MpiContext mpi_context,
      core::MemoryGovernor* memory_governor = nullptr);
  // Called once the retained tree node capacity is in the caller's baseline.
  void releaseTreeNodeAdmission() noexcept { m_tree_solver.releaseNodeAdmission(); }
  ~TreePmCoordinator();

  [[nodiscard]] const parallel::PmSlabLayout& slabLayout() const noexcept;
  [[nodiscard]] bool ownsFullPmDomain() const noexcept;
  [[nodiscard]] const parallel::PmSlabHaloExchangeResult& lastPmSlabHaloExchange() const noexcept;
  [[nodiscard]] core::MemoryReport memoryReport() const;
  // Explicitly release cached MPI-owned communicators while the MPI session is active.
  // Normal application/benchmark lifecycle must call this before MPI_Finalize; the
  // destructor retains only a noexcept emergency fallback.
  void shutdownMpiResources();

  void solveActiveSetWithPmCadence(
      std::span<const double> pos_x_comoving,
      std::span<const double> pos_y_comoving,
      std::span<const double> pos_z_comoving,
      std::span<const double> mass_code,
      const TreePmForceAccumulatorView& accumulator,
      const TreePmOptions& options,
      bool refresh_long_range_field,
      TreePmProfileEvent* profile = nullptr,
      TreePmDiagnostics* diagnostics = nullptr,
      const TreeSofteningView& softening_view = {});

  void solveActiveSet(
      std::span<const double> pos_x_comoving,
      std::span<const double> pos_y_comoving,
      std::span<const double> pos_z_comoving,
      std::span<const double> mass_code,
      const TreePmForceAccumulatorView& accumulator,
      const TreePmOptions& options,
      TreePmProfileEvent* profile = nullptr,
      TreePmDiagnostics* diagnostics = nullptr,
      const TreeSofteningView& softening_view = {});

 private:
  core::MemoryGovernor* m_memory_governor = nullptr;
  core::MemoryReservation m_residual_table_commitment;
  std::unique_ptr<const TreePmResidualCoefficientTable> m_residual_table;
  core::MemoryReservation m_gaussian_table_commitment;
  std::unique_ptr<const TreePmGaussianCoefficientTable> m_gaussian_table;
  core::MemoryReservation m_worker_leaf_commitment;
  std::unique_ptr<TreePmLeafScratch[]> m_worker_leaf_storage;
  std::size_t m_worker_leaf_capacity = 0U;
  // Per-target-family residual traversal bundle. The coordinator maintains
  // one instance for locally owned targets and one for incoming remote
  // targets so pair evaluations can be reported without double counting.
  using ResidualTraversalCounters = TreePmTraversalCounters;
   static_assert(sizeof(ResidualTraversalCounters) == kTreePmResidualCounterBytes,
                 "TreePM residual counter storage contract changed");

  // Prepared once before traversal only when spatial feedback is enabled.
  // Owned targets accumulate here across batches; incoming targets never do.
  struct alignas(64) ResidualSpatialWorkCounters {
    std::array<std::uint64_t, parallel::k_spatial_work_bin_count> spatial_work{};
    std::array<std::uint64_t, parallel::k_spatial_work_bin_count> spatial_targets{};
  };
  static_assert(sizeof(ResidualSpatialWorkCounters) == kTreePmResidualSpatialCounterBytes,
                "TreePM spatial worker scratch storage contract changed");

  void evaluateShortRangeResidual(
      std::span<const double> pos_x_comoving,
      std::span<const double> pos_y_comoving,
      std::span<const double> pos_z_comoving,
      std::span<const double> mass_code,
      const TreePmForceAccumulatorView& accumulator,
      const TreePmOptions& options,
       const TreeSofteningView& softening_view,
       bool distributed_payload_communication_required,
       TreeGravityProfile* tree_profile);


  struct ResidualTraversalStats {
    TreePmDiagnostics traversal_summary{};
    std::uint64_t pruned_nodes = 0;
    std::uint64_t pair_skips_cutoff = 0;
    // Exact identity: pair_evaluations =
    // local_pair_evaluations + incoming_remote_pair_evaluations.
    std::uint64_t pair_evaluations = 0;
    std::uint64_t local_pair_evaluations = 0;
    std::uint64_t incoming_remote_pair_evaluations = 0;
    std::uint64_t remote_request_packets = 0;
    std::uint64_t remote_response_packets = 0;
    std::uint64_t remote_hierarchy_packets = 0;
    std::uint64_t communicating_peer_count = 0;
    std::uint64_t top_level_domain_leaf_count = 0;
     std::uint64_t authoritative_domain_leaf_count = 0;
     std::uint64_t domain_geometry_source_generation = 0;
     std::uint64_t current_gravity_source_generation = 0;
     std::uint64_t domain_geometry_fresh = 0;
     std::uint64_t domain_geometry_fallback_used = 0;
     std::uint64_t domain_geometry_fallback_reason = 0;
     std::uint64_t domain_geometry_uncovered_source_count = 0;
     std::uint64_t domain_hierarchy_node_count = 0;

    std::uint64_t domain_cache_hit_count = 0;
    std::uint64_t domain_cache_miss_count = 0;
    std::uint64_t graph_cache_hit_count = 0;
    std::uint64_t graph_cache_miss_count = 0;
    std::uint64_t graph_cache_superset_hit_count = 0;
    std::uint64_t topology_cache_rebuilds = 0;
    std::uint64_t topology_cache_reuses = 0;
    std::uint64_t mass_uniformity_scans = 0;
    std::uint64_t mass_uniformity_reuses = 0;
    std::uint64_t let_candidate_peer_count = 0;
    std::uint64_t let_exported_target_count = 0;
    std::uint64_t let_imported_target_count = 0;
    std::uint64_t let_wire_bytes_sent = 0;
    std::uint64_t let_wire_bytes_received = 0;
    // Compatibility alias: four-wire-buffer high-water only.
    std::uint64_t let_high_water_bytes = 0;
    std::uint64_t let_wire_buffer_high_water_bytes = 0;
    std::uint64_t let_known_workspace_high_water_bytes = 0;
    double let_discovery_ms = 0.0;
    double let_graph_setup_ms = 0.0;
    double let_communication_ms = 0.0;
    double let_overlap_local_work_ms = 0.0;
    double let_communication_wait_ms = 0.0;
    double let_overlap_efficiency = 0.0;
    double let_remote_traversal_ms = 0.0;
    double incoming_request_decode_validation_ms = 0.0;
    double incoming_remote_target_compute_ms = 0.0;
    double incoming_response_encode_pack_ms = 0.0;
    double protocol_validation_ms = 0.0;
    double protocol_consensus_ms = 0.0;
    double response_exchange_ms = 0.0;
    std::uint64_t remote_request_bytes = 0;
    std::uint64_t remote_response_bytes = 0;
    std::uint64_t remote_request_batches = 0;
    std::uint64_t remote_peer_participations = 0;
    std::uint64_t remote_targets_with_requests = 0;
    std::uint64_t remote_targets_without_requests = 0;
    std::uint64_t remote_pairs_pruned_by_bounds = 0;
    std::uint64_t incoming_remote_target_evaluations = 0;
    std::uint64_t openmp_observed_workers = 0;
    std::uint64_t remote_request_packets_max_peer = 0;
    std::uint64_t remote_response_packets_max_peer = 0;
    double remote_request_packet_imbalance_ratio = 0.0;
    double local_short_range_sum_sq = 0.0;
    double remote_short_range_sum_sq = 0.0;
  };

  PmGridShape m_shape;
  parallel::MpiContext m_mpi_context;
  PmGridStorage m_grid;
  // Allocated on the first solve with mesh-only sources.
  std::unique_ptr<PmGridStorage> m_mesh_only_grid;
  PmSolver m_pm_solver;
  TreeGravitySolver m_tree_solver;
  // Bounded derived planner feedback; survives ownership changes because bins
  // address fixed coordinates. Never force truth or restart continuation state.
  std::array<double, parallel::k_spatial_work_bin_count> m_spatial_work_history{};
  std::array<double, parallel::k_spatial_work_bin_count> m_spatial_target_history{};
  std::uint64_t m_spatial_work_history_solves = 0;
  DecompositionEpoch m_tree_decomposition_epoch{};
  PmBoundaryCondition m_tree_boundary = PmBoundaryCondition::kPeriodic;
  std::array<double, 6U> m_source_coordinate_bounds{};
  std::array<double, 6U> m_node_coordinate_bounds{};
  std::array<double, 3U> m_tree_box_lengths{};
  std::array<double, 3U> m_tree_unwrap_anchor{};
  std::uint64_t m_tree_source_layout_generation = 0U;

  // Periodic tree-build coordinates are transient derived state. PM assignment
  // and particle truth continue to use the caller-owned wrapped coordinates.
  std::vector<double> m_tree_source_x_comoving;
  std::vector<double> m_tree_source_y_comoving;
  std::vector<double> m_tree_source_z_comoving;

  // Residual-traversal locality lanes: caller-owned wrapped source positions
  // and masses gathered into tree (Morton) order, plus the row -> tree-order
  // position map used to visit local targets in tree order. Derived scratch,
  // regathered on every residual evaluation; never authoritative or persisted.
  std::vector<double> m_tree_ordered_source_x_comoving;
  std::vector<double> m_tree_ordered_source_y_comoving;
  std::vector<double> m_tree_ordered_source_z_comoving;
  // Empty (capacity released) when every source carries the same mass; the
  // kernels then read m_tree_ordered_source_uniform_mass_code instead.
  std::vector<double> m_tree_ordered_source_mass_code;
  bool m_tree_ordered_source_mass_uniform = false;
  double m_tree_ordered_source_uniform_mass_code = 0.0;
  // Uniform-mass certificate keyed by TreePmOptions::source_mass_generation.
  std::uint64_t m_mass_uniformity_generation = 0U;
  std::size_t m_mass_uniformity_extent = 0U;
  const double* m_mass_uniformity_data = nullptr;
  bool m_mass_uniformity_result = false;
  double m_mass_uniformity_value = 0.0;
  std::vector<std::uint32_t> m_tree_order_position_by_row;
  std::vector<std::uint32_t> m_target_visit_order;
  // Stable two-pass radix sort scratch for large target visit orders.
  std::vector<std::uint32_t> m_target_visit_scratch;
  std::vector<std::size_t> m_target_visit_histogram;
  // Remote group walk: Morton-ordered incoming LET target slots (per peer batch).
  std::vector<std::uint32_t> m_incoming_group_order;
  std::vector<std::uint64_t> m_incoming_group_keys;
  // Group walk: tree-order position -> containing leaf, and per-worker lists.
  std::vector<TreeLocalIndex> m_leaf_of_tree_position;
  // Topology-derived maps survive certified refits: they are rebuilt only when
  // TreeGravitySolver::topologyGeneration() or the ordered extent changes.
  std::uint64_t m_leaf_map_topology_generation = 0U;
  std::uint64_t m_order_map_topology_generation = 0U;
  std::size_t m_order_map_extent = 0U;
  std::vector<TreePmGroupWalkWorkerScratch> m_worker_group_scratch;

  // Zoom correction is optional and owns compact lanes only while the selected
  // profile enables it. Ordinary source-index targets alias authoritative
  // source coordinates and PM writes directly into the active force buffer.
  std::vector<double> m_active_zoom_corr_ax_comoving;
  std::vector<double> m_active_zoom_corr_ay_comoving;
  std::vector<double> m_active_zoom_corr_az_comoving;
  std::array<std::uint64_t, 3> m_zoom_corr_high_water_bytes{};
  // One physical rank-local backing allocation reused by the mutually
  // exclusive PM density, halo, PM interpolation, and short-range Tree
  // communication phases. Logical protocol storage is phase-local and
  // arena-backed; persistent topology/cache state remains outside it.
  GravityCommunicationArena m_communication_arena;
  // Last planned PM routing phase bytes: density, interpolation, and the
  // configured (P-1) x per-peer ceilings they replaced.
  std::array<std::uint64_t, 4> m_last_routing_plan_bytes{};
  std::uint64_t m_tree_exchange_logical_high_water_bytes = 0U;

  // Contiguous OpenMP residual DFS slots: worker_count * (1 + 7 * max_depth)
  // TreeLocalIndex entries. Retained between residual evaluations so the
  // MemoryGovernor sees one stable high-water instead of per-call growth.
  std::vector<TreeLocalIndex> m_worker_stack_storage;
  std::uint64_t m_worker_stack_high_water_bytes = 0;
  std::vector<ResidualTraversalCounters> m_worker_counter_storage;
  std::uint64_t m_worker_counter_high_water_bytes = 0;
  std::vector<ResidualSpatialWorkCounters> m_worker_spatial_counter_storage;
  std::uint64_t m_worker_spatial_counter_high_water_bytes = 0;
  std::vector<double> m_block_sum_sq_storage;
  std::uint64_t m_block_sum_sq_high_water_bytes = 0;
  ResidualTraversalStats m_last_residual_stats;
  parallel::PmSlabHaloExchangeResult m_last_pm_slab_halo_exchange{};
  std::uint64_t m_pm_halo_exchange_sequence = 0;
  std::uint64_t m_tree_exchange_sequence = 0;
  struct LetDomainCache {
    bool valid = false;
    DecompositionEpoch decomposition_epoch{};
    int world_size = 1;
    std::uint64_t local_geometry_fingerprint = 0U;
    std::uint64_t geometry_fingerprint = 0U;
    bool authoritative_geometry = false;
    std::vector<parallel::TreePseudoParticlePacket> top_level_domain_leaves;
  } m_let_domain_cache;
  struct LetDomainHierarchyCacheOpaque;
  std::unique_ptr<LetDomainHierarchyCacheOpaque> m_let_domain_hierarchy_cache;
  struct SparsePeerGraphCacheOpaque;
  std::unique_ptr<SparsePeerGraphCacheOpaque> m_sparse_peer_graph_cache;
  struct LongRangeFieldValidity {
    bool valid = false;
    DecompositionEpoch decomposition_epoch{};
    GravitySourceGeneration source_generation{};
    PmFieldVersion pm_field_version{};
    ForceEvaluationEpoch last_force_epoch{};
    double scale_factor = 0.0;
    double gravitational_constant_code = 0.0;
    double split_scale_comoving = 0.0;
    double box_size_x_comoving = 0.0;
    double box_size_y_comoving = 0.0;
    double box_size_z_comoving = 0.0;
    PmAssignmentScheme assignment_scheme = PmAssignmentScheme::kCic;
    PmBoundaryCondition boundary_condition = PmBoundaryCondition::kPeriodic;
    core::PmDecompositionMode decomposition_mode = core::PmDecompositionMode::kSlab;
    bool window_deconvolution = false;
  } m_long_range_field_validity;
};

[[nodiscard]] TreePmDiagnostics computeTreePmDiagnostics(const TreePmSplitPolicy& split_policy);

}  // namespace cosmosim::gravity
