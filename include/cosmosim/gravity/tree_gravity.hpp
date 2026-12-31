#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/gravity/gravity_state_identity.hpp"
#include "cosmosim/gravity/tree_ordering.hpp"
#include "cosmosim/gravity/tree_softening.hpp"

namespace cosmosim::gravity {

class TreePmCoordinator;

inline constexpr std::uint32_t kMaximumTreeDepth = 64U;

enum class TreeOpeningCriterion {
  kBarnesHutGeometric,
  kBarnesHutComDistance,
  kRelativeForceError,
};

enum class TreeMultipoleOrder {
  kMonopole = 0,
  kQuadrupole = 2,
};

struct TreeGravityOptions {
  // Keep the direct solver API aligned with the typed production-config
  // default certified by the periodic Ewald validation suite.
  double opening_theta = 0.7;
  TreeOpeningCriterion opening_criterion = TreeOpeningCriterion::kBarnesHutComDistance;
  TreeMultipoleOrder multipole_order = TreeMultipoleOrder::kQuadrupole;
  double gravitational_constant_code = 1.0;
  std::size_t max_leaf_size = 16;
  TreeSofteningPolicy softening{};
  // Relative force-error MAC parameters. For a node of mass M and width l,
  // accept when G M l^2 <= alpha max(|a_prev|, a_floor) r^4.
  double relative_force_tolerance = 0.005;
  double relative_force_acceleration_floor_code = 1.0e-30;
};

struct TreeGravityProfile {
  double build_ms = 0.0;
  double multipole_ms = 0.0;
  double traversal_ms = 0.0;
  std::uint64_t build_count = 0;
  std::uint64_t multipole_refresh_count = 0;
  std::uint64_t visited_nodes = 0;
  std::uint64_t accepted_nodes = 0;
  std::uint64_t opened_nodes = 0;
  std::uint64_t particle_particle_interactions = 0;
  double average_interactions_per_target = 0.0;
  std::uint64_t traversed_target_count = 0;
  std::uint64_t estimated_node_reserve = 0;
  std::uint64_t actual_node_count = 0;
  std::uint64_t node_capacity_high_water = 0;
  double morton_ordering_ms = 0.0;
  double topology_build_ms = 0.0;
  double source_identity_ms = 0.0;
  double source_softening_ms = 0.0;
  std::uint64_t source_identity_used_generation = 0;
  std::uint64_t maximum_depth = 0;
  std::uint64_t accepted_internal_multipoles = 0;
  std::uint64_t accepted_leaves = 0;
  std::uint64_t selected_mac_rejections = 0;
  std::uint64_t relative_mac_rejections = 0;
  std::uint64_t skipped_mac_evaluations = 0;
  std::uint64_t maximum_angle_rejections = 0;
  std::uint64_t strict_envelope_rejections = 0;
  std::uint64_t softening_rejections = 0;
  std::uint64_t near_node_rejections = 0;
  std::uint64_t cutoff_containment_rejections = 0;
  std::uint64_t geometric_history_fallbacks = 0;
  std::uint64_t reuse_attempted = 0;
  std::uint64_t reuse_accepted = 0;  // compatibility: identical reuse or motion refit
  std::uint64_t refit_attempted = 0;
  std::uint64_t refit_accepted = 0;
  std::uint64_t refit_rejected = 0;
  double geometry_preparation_ms = 0.0;
  // 0=disabled; 1=no valid tree; 2=source identity changed/unavailable;
  // 3=ownership/frame changed; 4=build options/softening changed; 5=identical reuse;
  // 6=certified motion refit; 7=original leaf escape; 8=row layout unknown/changed.
  std::uint64_t rebuild_reason = 0;
  double full_rebuild_ms = 0.0;  // inclusive periodic prep + build + multipoles
  double topology_validity_ms = 0.0;
  double refit_ms = 0.0;
};

// Compact SoA tree node representation with fixed 8-way child fanout sidecars.
struct TreeNodeSoa {
  std::vector<double> center_x_comoving;
  std::vector<double> center_y_comoving;
  std::vector<double> center_z_comoving;
  std::vector<double> half_size_comoving;
  std::vector<double> mass_code;
  std::vector<double> com_x_comoving;
  std::vector<double> com_y_comoving;
  std::vector<double> com_z_comoving;
  // Symmetric, traceless quadrupole tensor components Q_ij around each node COM.
  std::vector<double> quad_xx;
  std::vector<double> quad_xy;
  std::vector<double> quad_xz;
  std::vector<double> quad_yy;
  std::vector<double> quad_yz;
  std::vector<double> quad_zz;
  // Trace of the raw second central moment I_ij = sum(m * dx_i * dx_j).
  // The trace is redundant for an unsoftened 1/r harmonic kernel, but is
  // required to evaluate a true second-order expansion of softened and
  // TreePM-screened kernels.
  std::vector<double> second_moment_trace;
  std::vector<double> softening_min_comoving;
  std::vector<double> softening_max_comoving;
  // Diagnostic index of the first direct child root created for this node.
  // Direct children are not guaranteed contiguous because recursive insertion
  // interleaves descendants; traversal must use child_index.
  std::vector<TreeLocalIndex> child_base;
  std::vector<std::uint8_t> child_count;
  std::vector<TreeLocalIndex> child_index;
  std::vector<TreeLocalIndex> particle_begin;
  std::vector<TreeLocalCount> particle_count;

  [[nodiscard]] std::size_t size() const;
  void clear();
  void reserve(std::size_t count, bool include_quadrupoles = true);
  void appendMemoryReport(core::MemoryReportBuilder& builder) const;
};

class TreeGravitySolver {
 public:
  // The node count depends on the particle distribution, so a build that needs
  // more than the leaf-count model counts its nodes first and reserves them
  // under `gravity.tree.nodes` before allocating. The reservation is held until
  // releaseNodeAdmission(), which the caller invokes once the retained node
  // capacity is in its memory baseline.
  void setMemoryGovernor(core::MemoryGovernor* governor) noexcept { m_memory_governor = governor; }
  void releaseNodeAdmission() noexcept { m_node_admissions.clear(); }

  struct TreeGravitySourceView {
    std::span<const double> pos_x_comoving;
    std::span<const double> pos_y_comoving;
    std::span<const double> pos_z_comoving;
    std::span<const double> mass_code;
    // Non-zero generations are the preferred production contract. They must
    // identify the exact immutable source state used to build the tree. A zero
    // generation selects the legacy content-fingerprint fallback.
    GravitySourceGeneration source_generation{};
  };

  struct TreeGravityTargetView {
    std::span<const TreeLocalIndex> active_particle_index;
    std::span<double> accel_x_comoving;
    std::span<double> accel_y_comoving;
    std::span<double> accel_z_comoving;
    // Optional magnitude of the previous total acceleration for each active
    // target. An empty span, or a non-finite entry, selects the deterministic
    // COM-distance fallback for that target.
    std::span<const double> previous_acceleration_magnitude_code{};
  };

  TreeGravitySolver() = default;

  void build(
      const TreeGravitySourceView& source_view,
      const TreeGravityOptions& options,
      TreeGravityProfile* profile = nullptr,
      const TreeSofteningView& softening_view = {});

  void build(
      std::span<const double> pos_x_comoving,
      std::span<const double> pos_y_comoving,
      std::span<const double> pos_z_comoving,
      std::span<const double> mass_code,
      const TreeGravityOptions& options,
      TreeGravityProfile* profile = nullptr,
      const TreeSofteningView& softening_view = {},
      GravitySourceGeneration source_generation = {});

  void evaluateActiveSet(
      const TreeGravitySourceView& source_view,
      const TreeGravityTargetView& target_view,
      const TreeGravityOptions& options,
      TreeGravityProfile* profile = nullptr,
      const TreeSofteningView& softening_view = {}) const;

  void evaluateActiveSet(
      std::span<const double> pos_x_comoving,
      std::span<const double> pos_y_comoving,
      std::span<const double> pos_z_comoving,
      std::span<const double> mass_code,
      std::span<const TreeLocalIndex> active_particle_index,
      std::span<double> accel_x_comoving,
      std::span<double> accel_y_comoving,
      std::span<double> accel_z_comoving,
      const TreeGravityOptions& options,
      TreeGravityProfile* profile = nullptr,
      const TreeSofteningView& softening_view = {},
      std::span<const double> previous_acceleration_magnitude_code = {},
      GravitySourceGeneration source_generation = {}) const;

  [[nodiscard]] const TreeNodeSoa& nodes() const;
  // Motion refit preserves the legal leaf permutation and clears logical
  // Morton keys; keys describe a full build, never current refitted positions.
  [[nodiscard]] const TreeMortonOrdering& ordering() const;
  [[nodiscard]] TreeBuildGeneration treeBuildGeneration() const noexcept;
  // Identity of the node topology and leaf permutation (sorted_particle_index,
  // node particle ranges, child slots). Advances on every full build only; a
  // certified motion refit (refitWithinOriginalLeafCells) and identical-source
  // reuse keep it. 0 means no valid topology. Caches derived purely from
  // topology (leaf-of-position, row-to-tree-position maps) key on this value.
  [[nodiscard]] std::uint64_t topologyGeneration() const noexcept;
  [[nodiscard]] bool canReuseIdenticalSource(
      std::size_t source_count, GravitySourceGeneration generation,
      const TreeGravityOptions& options) const noexcept;
  // Caller must certify unchanged dense source-row membership/ownership and
  // coordinate frame. Motion is admitted only inside the original octant leaf
  // cells, reconstructed from the build root and child slots without a sidecar.
  // A failed membership check leaves the tree untouched; a successful refit
  // refreshes bounding cubes and all moments before publishing the generation.
  [[nodiscard]] bool refitWithinOriginalLeafCells(
      const TreeGravitySourceView& sources, const TreeGravityOptions& options,
      TreeGravityProfile* profile = nullptr);
  // Build-time resolved source softening. Uniform source populations retain
  // one scalar; heterogeneous policies retain the exact materialized lane.
  // Worker-safe residual evaluation consumes this representation-aware view
  // instead of re-entering throwing resolvers on the hot path.
  [[nodiscard]] ResolvedSourceSofteningView resolvedSourceSoftening() const noexcept;
  // Compatibility view for callers that specifically inspect the materialized
  // lane. It is empty when the build-time representation is uniform.
  [[nodiscard]] std::span<const double> resolvedSourceSofteningEpsilon() const noexcept;
  // Maximum octree depth recorded at build. Used to size bounded residual
  // traversal stacks as S = 1 + 7 * depth without per-target growth.
  [[nodiscard]] std::uint32_t maxDepth() const noexcept;
  void appendMemoryReport(core::MemoryReportBuilder& builder) const;

 private:
  friend class TreePmCoordinator;

  struct ConstructionScratchView {
    std::span<std::uint64_t> key_primary;
    std::span<std::uint64_t> key_scratch;
  };

  [[nodiscard]] ConstructionScratchView beginConstructionWorkspace(
      std::size_t source_count);
  [[nodiscard]] bool built() const;
  void admitNodes(std::size_t node_count, std::size_t modeled_nodes, bool include_quadrupoles);
  [[nodiscard]] TreeLocalIndex buildNodeRecursive(
      std::span<const double> pos_x_comoving,
      std::span<const double> pos_y_comoving,
      std::span<const double> pos_z_comoving,
      std::span<const double> mass_code,
      TreeLocalCount begin,
      TreeLocalCount end,
      double center_x_comoving,
      double center_y_comoving,
      double center_z_comoving,
      double half_size_comoving,
      std::uint32_t depth,
      const TreeGravityOptions& options);
  void accumulateMultipoles(
      std::span<const double> pos_x_comoving,
      std::span<const double> pos_y_comoving,
      std::span<const double> pos_z_comoving,
      std::span<const double> mass_code,
      TreeLocalIndex node_index,
      TreeMultipoleOrder multipole_order);

  TreeNodeSoa m_nodes;
  TreeMortonOrdering m_ordering;
  std::vector<std::uint64_t> m_morton_key_scratch;
  ResolvedSourceSofteningRepresentation m_source_softening_representation =
      ResolvedSourceSofteningRepresentation::kUniform;
  double m_uniform_source_softening_epsilon_comoving = 0.0;
  std::vector<double> m_source_softening_epsilon_comoving;
  std::vector<TreeLocalIndex> m_construction_index_scratch;
  std::size_t m_build_source_count = 0;
  GravitySourceGeneration m_build_source_generation{};
  TreeBuildGeneration m_tree_build_generation{};
  std::uint64_t m_topology_generation = 0U;
  std::uint64_t m_topology_generation_counter = 0U;
  std::size_t m_node_capacity_high_water = 0U;
  core::MemoryGovernor* m_memory_governor = nullptr;
  std::vector<core::MemoryReservation> m_node_admissions;
  // Nodes with index below the limit are stored; the rest are only counted.
  std::size_t m_node_limit = 0U;
  std::size_t m_node_count = 0U;
  std::uint32_t m_max_depth = 0U;
  std::uint64_t m_build_source_fingerprint = 0;
  TreeMultipoleOrder m_build_multipole_order = TreeMultipoleOrder::kMonopole;
  std::size_t m_build_max_leaf_size = 0;
  TreeSofteningPolicy m_build_softening{};
  double m_topology_root_x = 0.0;
  double m_topology_root_y = 0.0;
  double m_topology_root_z = 0.0;
  double m_topology_root_half_size = 0.0;
  std::size_t m_construction_source_count = 0U;
  bool m_construction_in_progress = false;
  bool m_build_valid = false;
};

}  // namespace cosmosim::gravity
