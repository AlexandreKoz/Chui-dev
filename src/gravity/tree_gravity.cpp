#include "cosmosim/gravity/tree_gravity.hpp"
#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/core/build_config.hpp"

#include <algorithm>
#include <bit>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// shared hot tree interaction invariants
#include "internal/tree_interaction_common.hpp"

namespace cosmosim::gravity {
namespace {

struct OctantSpan {
  TreeLocalCount begin = 0;
  TreeLocalCount end = 0;
};

[[nodiscard]] std::uint64_t sourceFingerprint(
    std::span<const double> pos_x_comoving,
    std::span<const double> pos_y_comoving,
    std::span<const double> pos_z_comoving,
    std::span<const double> mass_code) noexcept {
  // FNV-1a over the exact source bits. This is intentionally only the legacy
  // safety path; production workflow callers should provide a non-zero source
  // generation and avoid an O(N) validation scan on every traversal.
  std::uint64_t hash = 1469598103934665603ULL;
  const auto mix = [&hash](std::uint64_t value) {
    hash ^= value;
    hash *= 1099511628211ULL;
  };
  mix(static_cast<std::uint64_t>(pos_x_comoving.size()));
  for (std::size_t i = 0; i < pos_x_comoving.size(); ++i) {
    mix(std::bit_cast<std::uint64_t>(pos_x_comoving[i]));
    mix(std::bit_cast<std::uint64_t>(pos_y_comoving[i]));
    mix(std::bit_cast<std::uint64_t>(pos_z_comoving[i]));
    mix(std::bit_cast<std::uint64_t>(mass_code[i]));
  }
  return hash;
}

[[nodiscard]] std::uint8_t octantForParticle(
    double x_comoving,
    double y_comoving,
    double z_comoving,
    double center_x_comoving,
    double center_y_comoving,
    double center_z_comoving) {
  const std::uint8_t ox = x_comoving >= center_x_comoving ? 1U : 0U;
  const std::uint8_t oy = y_comoving >= center_y_comoving ? 1U : 0U;
  const std::uint8_t oz = z_comoving >= center_z_comoving ? 1U : 0U;
  return static_cast<std::uint8_t>((ox << 2U) | (oy << 1U) | oz);
}

void validateInputSpans(
    std::span<const double> pos_x_comoving,
    std::span<const double> pos_y_comoving,
    std::span<const double> pos_z_comoving,
    std::span<const double> mass_code) {
  if (pos_x_comoving.size() != pos_y_comoving.size() || pos_x_comoving.size() != pos_z_comoving.size() ||
      pos_x_comoving.size() != mass_code.size()) {
    throw std::invalid_argument("Tree gravity requires equal particle span lengths");
  }
  for (std::size_t i = 0; i < mass_code.size(); ++i) {
    if (!std::isfinite(pos_x_comoving[i]) || !std::isfinite(pos_y_comoving[i]) ||
        !std::isfinite(pos_z_comoving[i]) || !std::isfinite(mass_code[i]) ||
        mass_code[i] < 0.0) {
      throw std::invalid_argument(
          "Tree gravity requires finite coordinates and finite non-negative masses");
    }
  }
}

[[nodiscard]] bool sourceSofteningIsProvablyUniform(
    const TreeSofteningView& softening_view) noexcept {
  // Eligibility is deliberately structural and conservative: an explicit
  // source epsilon lane or override mask keeps the exact materialized path,
  // even if a particular mask happens to contain no active overrides. Species
  // softening has effect only when source species tags are present. The
  // borrowed homogeneous-DMO path supplies none of these population lanes, so
  // uniformity is established without an O(N) discovery scan.
  return softening_view.source_particle_epsilon_comoving.empty() &&
      softening_view.source_particle_epsilon_override_mask.empty() &&
      (!softening_view.species_policy.enabled ||
       softening_view.source_species_tag.empty());
}

void validateOptions(const TreeGravityOptions& options) {
  if (!std::isfinite(options.opening_theta) || options.opening_theta <= 0.0 ||
      !std::isfinite(options.relative_force_tolerance) || options.relative_force_tolerance <= 0.0 ||
      !std::isfinite(options.relative_force_acceleration_floor_code) ||
      options.relative_force_acceleration_floor_code <= 0.0 ||
      !std::isfinite(options.gravitational_constant_code) || options.gravitational_constant_code <= 0.0 ||
      !std::isfinite(options.softening.epsilon_comoving) || options.softening.epsilon_comoving < 0.0 ||
      options.softening.kernel != TreeSofteningKernel::kPlummer ||
      options.max_leaf_size == 0) {
    throw std::invalid_argument("Invalid tree gravity options");
  }

  switch (options.opening_criterion) {
    case TreeOpeningCriterion::kBarnesHutGeometric:
    case TreeOpeningCriterion::kBarnesHutComDistance:
    case TreeOpeningCriterion::kRelativeForceError:
      break;
    default:
      throw std::invalid_argument("Invalid tree gravity opening criterion");
  }
  switch (options.multipole_order) {
    case TreeMultipoleOrder::kMonopole:
    case TreeMultipoleOrder::kQuadrupole:
      break;
    default:
      throw std::invalid_argument("Invalid tree gravity multipole order");
  }
}

[[nodiscard]] std::array<double, 3> monopolePlusQuadrupoleAccel(
    const TreeNodeSoa& nodes,
    TreeLocalIndex node_index,
    double dx,
    double dy,
    double dz,
    double target_softening_comoving,
    const TreeGravityOptions& options) {
  const double r2 = dx * dx + dy * dy + dz * dz;
  const double pair_epsilon =
      combineSofteningPairEpsilonUnchecked(nodes.softening_max_comoving[node_index], target_softening_comoving);
  const double eps2 = pair_epsilon * pair_epsilon;
  const double denom = std::max(r2 + eps2, 1.0e-30);

  const double inv_r3 = 1.0 / (denom * std::sqrt(denom));

  const double gm = options.gravitational_constant_code * nodes.mass_code[node_index];
  double ax = gm * inv_r3 * dx;
  double ay = gm * inv_r3 * dy;
  double az = gm * inv_r3 * dz;

  if (options.multipole_order != TreeMultipoleOrder::kQuadrupole) {
    return {ax, ay, az};
  }

  const double qxx = nodes.quad_xx[node_index];
  const double qxy = nodes.quad_xy[node_index];
  const double qxz = nodes.quad_xz[node_index];
  const double qyy = nodes.quad_yy[node_index];
  const double qyz = nodes.quad_yz[node_index];
  const double qzz = nodes.quad_zz[node_index];


  // Expand g_i(d) = d_i (|d|^2 + eps^2)^(-3/2) through second
  // order about the node COM.  Q alone is sufficient only for a harmonic
  // unsoftened kernel; the trace lane supplies the isotropic second moment
  // needed by the softened kernel.
  const double moment_trace = nodes.second_moment_trace[node_index];
  const double mxx = (qxx + moment_trace) / 3.0;
  const double mxy = qxy / 3.0;
  const double mxz = qxz / 3.0;
  const double myy = (qyy + moment_trace) / 3.0;
  const double myz = qyz / 3.0;
  const double mzz = (qzz + moment_trace) / 3.0;
  const double mdx = mxx * dx + mxy * dy + mxz * dz;
  const double mdy = mxy * dx + myy * dy + myz * dz;
  const double mdz = mxz * dx + myz * dy + mzz * dz;
  const double dmd = dx * mdx + dy * mdy + dz * mdz;
  const double r = std::sqrt(std::max(r2, 1.0e-30));
  const double radial_first = -3.0 * r / (denom * denom * std::sqrt(denom));
  const double radial_second =
      -3.0 / (denom * denom * std::sqrt(denom)) +
      15.0 * r2 / (denom * denom * denom * std::sqrt(denom));
  const double first_over_r = radial_first / r;
  const double contracted_radial = radial_second / r2 - radial_first / (r2 * r);
  const double correction_scale = options.gravitational_constant_code;
  ax += correction_scale *
      (mdx * first_over_r + 0.5 * moment_trace * dx * first_over_r +
       0.5 * dx * dmd * contracted_radial);
  ay += correction_scale *
      (mdy * first_over_r + 0.5 * moment_trace * dy * first_over_r +
       0.5 * dy * dmd * contracted_radial);
  az += correction_scale *
      (mdz * first_over_r + 0.5 * moment_trace * dz * first_over_r +
       0.5 * dz * dmd * contracted_radial);
  return {ax, ay, az};
}

void pushChildrenNearFirst(
    const TreeNodeSoa& nodes,
    TreeLocalIndex node_index,
    double px,
    double py,
    double pz,
    std::vector<TreeLocalIndex>& stack) {
  std::array<std::pair<double, TreeLocalIndex>, 8> child_dist2{};
  std::size_t count = 0;
  const std::size_t child_offset = static_cast<std::size_t>(node_index) * 8U;
  for (std::uint8_t octant = 0; octant < 8U; ++octant) {
    const TreeLocalIndex child = nodes.child_index[child_offset + octant];
    if (child == kInvalidTreeLocalIndex) {
      continue;
    }
    const double dx = nodes.center_x_comoving[child] - px;
    const double dy = nodes.center_y_comoving[child] - py;
    const double dz = nodes.center_z_comoving[child] - pz;
    child_dist2[count++] = {dx * dx + dy * dy + dz * dz, child};
  }

  std::sort(child_dist2.begin(), child_dist2.begin() + static_cast<std::ptrdiff_t>(count),
      [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
  for (std::size_t i = count; i > 0; --i) {
    stack.push_back(child_dist2[i - 1].second);
  }
}

}  // namespace

std::size_t TreeNodeSoa::size() const {
  return center_x_comoving.size();
}

void TreeNodeSoa::clear() {
  center_x_comoving.clear();
  center_y_comoving.clear();
  center_z_comoving.clear();
  half_size_comoving.clear();
  mass_code.clear();
  com_x_comoving.clear();
  com_y_comoving.clear();
  com_z_comoving.clear();
  quad_xx.clear();
  quad_xy.clear();
  quad_xz.clear();
  quad_yy.clear();
  quad_yz.clear();
  quad_zz.clear();
  second_moment_trace.clear();
  softening_min_comoving.clear();
  softening_max_comoving.clear();
  child_base.clear();
  child_count.clear();
  child_index.clear();
  particle_begin.clear();
  particle_count.clear();
}

void TreeNodeSoa::reserve(std::size_t count, bool include_quadrupoles) {
  center_x_comoving.reserve(count);
  center_y_comoving.reserve(count);
  center_z_comoving.reserve(count);
  half_size_comoving.reserve(count);
  mass_code.reserve(count);
  com_x_comoving.reserve(count);
  com_y_comoving.reserve(count);
  com_z_comoving.reserve(count);
  if (include_quadrupoles) {
    quad_xx.reserve(count);
    quad_xy.reserve(count);
    quad_xz.reserve(count);
    quad_yy.reserve(count);
    quad_yz.reserve(count);
    quad_zz.reserve(count);
    second_moment_trace.reserve(count);
  } else {
    // Quadrupoles are cold state for monopole builds. Release a previous
    // quadrupole build's retained capacity rather than charging every future
    // monopole traversal for lanes it cannot read.
    std::vector<double>{}.swap(quad_xx);
    std::vector<double>{}.swap(quad_xy);
    std::vector<double>{}.swap(quad_xz);
    std::vector<double>{}.swap(quad_yy);
    std::vector<double>{}.swap(quad_yz);
    std::vector<double>{}.swap(quad_zz);
    std::vector<double>{}.swap(second_moment_trace);
  }
  softening_min_comoving.reserve(count);
  softening_max_comoving.reserve(count);
  child_base.reserve(count);
  child_count.reserve(count);
  child_index.reserve(count * 8U);
  particle_begin.reserve(count);
  particle_count.reserve(count);
}


void TreeNodeSoa::appendMemoryReport(core::MemoryReportBuilder& builder) const {
  const auto add = [&builder](std::string label, const auto& container) {
    const std::uint64_t bytes = core::ownedCapacityBytesForContainer(container);
    builder.addEntry(core::MemoryEntry{.subsystem = core::MemorySubsystem::kTree,
                                       .lifetime = core::MemoryLifetime::kTransient,
                                       .label = std::move(label),
                                       .current_size_bytes = core::currentSizeBytesForContainer(container),
                                       .owned_capacity_bytes = bytes,
                                       .high_water_bytes = 0U,
                                       .estimated_next_step_bytes = 0U,
                                       .uncertainty_note = "historical lane high-water is not retained after optional lane release; solver reports node-capacity high-water separately"});
  };
  add("tree.nodes.center_x_comoving", center_x_comoving);
  add("tree.nodes.center_y_comoving", center_y_comoving);
  add("tree.nodes.center_z_comoving", center_z_comoving);
  add("tree.nodes.half_size_comoving", half_size_comoving);
  add("tree.nodes.mass_code", mass_code);
  add("tree.nodes.com_x_comoving", com_x_comoving);
  add("tree.nodes.com_y_comoving", com_y_comoving);
  add("tree.nodes.com_z_comoving", com_z_comoving);
  add("tree.nodes.quad_xx", quad_xx);
  add("tree.nodes.quad_xy", quad_xy);
  add("tree.nodes.quad_xz", quad_xz);
  add("tree.nodes.quad_yy", quad_yy);
  add("tree.nodes.quad_yz", quad_yz);
  add("tree.nodes.quad_zz", quad_zz);
  add("tree.nodes.second_moment_trace", second_moment_trace);
  add("tree.nodes.softening_min_comoving", softening_min_comoving);
  add("tree.nodes.softening_max_comoving", softening_max_comoving);
  add("tree.nodes.child_base", child_base);
  add("tree.nodes.child_count", child_count);
  add("tree.nodes.child_index", child_index);
  add("tree.nodes.particle_begin", particle_begin);
  add("tree.nodes.particle_count", particle_count);
}

void TreeGravitySolver::build(
    const TreeGravitySourceView& source_view,
    const TreeGravityOptions& options,
    TreeGravityProfile* profile,
    const TreeSofteningView& softening_view) {
  build(
      source_view.pos_x_comoving,
      source_view.pos_y_comoving,
      source_view.pos_z_comoving,
      source_view.mass_code,
      options,
      profile,
      softening_view,
      source_view.source_generation);
}

void TreeGravitySolver::build(
    std::span<const double> pos_x_comoving,
    std::span<const double> pos_y_comoving,
    std::span<const double> pos_z_comoving,
    std::span<const double> mass_code,
    const TreeGravityOptions& options,
    TreeGravityProfile* profile,
    const TreeSofteningView& softening_view,
    GravitySourceGeneration source_generation) {
  const auto build_start = std::chrono::steady_clock::now();
  validateInputSpans(pos_x_comoving, pos_y_comoving, pos_z_comoving, mass_code);
  validateOptions(options);
  if (pos_x_comoving.size() > static_cast<std::size_t>(kInvalidTreeLocalIndex)) {
    throw std::overflow_error("Tree gravity source count exceeds the 32-bit tree-index contract");
  }
  if (!softening_view.source_particle_epsilon_comoving.empty() &&
      softening_view.source_particle_epsilon_comoving.size() != pos_x_comoving.size()) {
    throw std::invalid_argument("Tree gravity source softening sidecar size must match source particle count");
  }
  if (!softening_view.source_particle_epsilon_override_mask.empty() &&
      softening_view.source_particle_epsilon_override_mask.size() != pos_x_comoving.size()) {
    throw std::invalid_argument("Tree gravity source softening override mask size must match source particle count");
  }
  if (!softening_view.source_species_tag.empty() && softening_view.source_species_tag.size() != pos_x_comoving.size()) {
    throw std::invalid_argument("Tree gravity source species sidecar size must match source particle count");
  }

  if (!m_construction_in_progress ||
      m_construction_source_count != pos_x_comoving.size()) {
    (void)beginConstructionWorkspace(pos_x_comoving.size());
  } else {
    // Periodic TreePM preprocessing may already have borrowed the construction
    // key lanes. The previous build was invalidated at that borrow boundary;
    // keep the same capacities and start topology construction from empty
    // nodes without reacquiring population-scale storage.
    m_build_valid = false;
    m_nodes.clear();
    m_max_depth = 0U;
  }

  const auto identity_start = std::chrono::steady_clock::now();
  m_build_source_count = pos_x_comoving.size();
  m_build_source_generation = source_generation;
  m_build_source_fingerprint = !source_generation.valid()
      ? sourceFingerprint(pos_x_comoving, pos_y_comoving, pos_z_comoving, mass_code)
      : 0U;
  const auto identity_stop = std::chrono::steady_clock::now();
  m_build_multipole_order = options.multipole_order;
  m_build_max_leaf_size = options.max_leaf_size;
  m_build_softening = options.softening;

  if (sourceSofteningIsProvablyUniform(softening_view)) {
    m_source_softening_representation =
        ResolvedSourceSofteningRepresentation::kUniform;
    m_uniform_source_softening_epsilon_comoving =
        validatedSofteningEpsilon(
            options.softening.epsilon_comoving,
            "uniform source softening");
    // Uniform mode must physically release any population-sized lane retained
    // by a previous heterogeneous build. swap() guarantees capacity == 0.
    std::vector<double>{}.swap(m_source_softening_epsilon_comoving);
  } else {
    m_source_softening_representation =
        ResolvedSourceSofteningRepresentation::kMaterialized;
    m_source_softening_epsilon_comoving.resize(pos_x_comoving.size());
    for (std::size_t i = 0; i < pos_x_comoving.size(); ++i) {
      m_source_softening_epsilon_comoving[i] =
          resolveSourceSofteningEpsilon(i, options.softening, softening_view);
    }
  }
  const auto ordering_start = std::chrono::steady_clock::now();
  buildMortonOrderingInPlace(
      pos_x_comoving,
      pos_y_comoving,
      pos_z_comoving,
      m_ordering,
      m_morton_key_scratch,
      m_construction_index_scratch);
  const auto ordering_stop = std::chrono::steady_clock::now();
  if (pos_x_comoving.empty()) {
    const TreeBuildGeneration next_generation =
        nextGravityIdentity(m_tree_build_generation, "Tree build generation overflow");
    m_tree_build_generation = next_generation;
    m_topology_generation = ++m_topology_generation_counter;
    m_construction_in_progress = false;
    m_build_valid = true;
    if (profile != nullptr) {
      *profile = {};
      profile->build_count = 1U;
      profile->source_identity_ms =
          std::chrono::duration<double, std::milli>(identity_stop - identity_start).count();
      profile->source_softening_ms =
          std::chrono::duration<double, std::milli>(ordering_start - identity_stop).count();
      profile->source_identity_used_generation = source_generation.valid() ? 1U : 0U;
      profile->morton_ordering_ms =
          std::chrono::duration<double, std::milli>(ordering_stop - ordering_start).count();
      profile->build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_start).count();
    }
    return;
  }

  const TreeBounds bounds = computeTreeBounds(pos_x_comoving, pos_y_comoving, pos_z_comoving);
  const double max_extent = std::max(bounds.maxExtentComoving(), 1.0e-10);
  const double center_x_comoving = 0.5 * (bounds.min_x_comoving + bounds.max_x_comoving);
  const double center_y_comoving = 0.5 * (bounds.min_y_comoving + bounds.max_y_comoving);
  const double center_z_comoving = 0.5 * (bounds.min_z_comoving + bounds.max_z_comoving);
  m_topology_root_x = center_x_comoving;
  m_topology_root_y = center_y_comoving;
  m_topology_root_z = center_z_comoving;
  m_topology_root_half_size = 0.5 * max_extent * (1.0 + 1.0e-8);

  // A full octree with non-trivial leaf occupancy needs O(N/leaf_size) nodes,
  // not 2*N nodes. Seed from the expected leaf count and the previous build's
  // actual capacity high-water; std::vector growth remains the correctness
  // fallback for adversarial clustered geometry.
  const std::size_t leaf_estimate =
      (pos_x_comoving.size() + options.max_leaf_size - 1U) / options.max_leaf_size;
  const std::size_t structural_estimate = leaf_estimate > ((std::numeric_limits<std::size_t>::max() - 1U) / 2U)
      ? pos_x_comoving.size()
      : 1U + 2U * leaf_estimate;
  // `m_nodes.clear()` deliberately retains vector capacity between rebuilds.
  // Re-reserving the previous *capacity plus headroom* on every build creates
  // an artificial geometric ratchet even when the topology is unchanged
  // (a two-particle tree could eventually exhaust memory after enough
  // timesteps).  Reuse the observed retained capacity as-is; vector growth
  // during an actually larger/adversarial build remains the correctness and
  // headroom mechanism.
  const std::size_t reserve_nodes = std::max(
      std::max<std::size_t>(1U, structural_estimate),
      m_node_capacity_high_water);
  m_nodes.reserve(reserve_nodes, options.multipole_order == TreeMultipoleOrder::kQuadrupole);
  const auto topology_start = std::chrono::steady_clock::now();
  const auto build_topology = [&](std::size_t node_limit) {
    m_node_limit = node_limit;
    m_node_count = 0U;
    m_max_depth = 0U;
    static_cast<void>(buildNodeRecursive(
        pos_x_comoving,
        pos_y_comoving,
        pos_z_comoving,
        mass_code,
        0,
        checkedTreeLocalIndex(m_ordering.sorted_particle_index.size(), "tree ordering exceeds local index policy"),
        center_x_comoving,
        center_y_comoving,
        center_z_comoving,
        0.5 * max_extent * (1.0 + 1.0e-8),
        0U,
        options));
  };
  build_topology(reserve_nodes);
  if (m_node_count > reserve_nodes) {
    // The model was too small for this distribution. Nothing beyond it was
    // allocated: admit the counted nodes, then build again. The partition pass
    // is stable, so the second build sees the same ordering.
    const std::size_t node_count = m_node_count;
    const bool quadrupoles = options.multipole_order == TreeMultipoleOrder::kQuadrupole;
    admitNodes(node_count, reserve_nodes, quadrupoles);
    m_nodes.clear();
    m_nodes.reserve(node_count, quadrupoles);
    build_topology(node_count);
  }
  if (m_max_depth > kMaximumTreeDepth) {
    throw std::overflow_error("Tree gravity maximum depth contract exceeded after build");
  }
  const auto topology_stop = std::chrono::steady_clock::now();
  m_node_capacity_high_water = std::max(m_node_capacity_high_water, m_nodes.center_x_comoving.capacity());

  const auto multipole_start = std::chrono::steady_clock::now();
  accumulateMultipoles(pos_x_comoving, pos_y_comoving, pos_z_comoving, mass_code, 0, options.multipole_order);
  const auto multipole_stop = std::chrono::steady_clock::now();
  const TreeBuildGeneration next_generation =
      nextGravityIdentity(m_tree_build_generation, "Tree build generation overflow");
  m_tree_build_generation = next_generation;
  m_topology_generation = ++m_topology_generation_counter;
  m_construction_in_progress = false;
  m_build_valid = true;

  if (profile != nullptr) {
    profile->build_count = 1U;
    profile->multipole_refresh_count = 1U;
    profile->build_ms = std::chrono::duration<double, std::milli>(multipole_start - build_start).count();
    profile->multipole_ms = std::chrono::duration<double, std::milli>(multipole_stop - multipole_start).count();
    profile->morton_ordering_ms =
        std::chrono::duration<double, std::milli>(ordering_stop - ordering_start).count();
    profile->topology_build_ms =
        std::chrono::duration<double, std::milli>(topology_stop - topology_start).count();
    profile->source_identity_ms =
        std::chrono::duration<double, std::milli>(identity_stop - identity_start).count();
    profile->source_softening_ms =
        std::chrono::duration<double, std::milli>(ordering_start - identity_stop).count();
    profile->source_identity_used_generation = source_generation.valid() ? 1U : 0U;
    profile->maximum_depth = m_max_depth;
    profile->estimated_node_reserve = static_cast<std::uint64_t>(reserve_nodes);
    profile->actual_node_count = static_cast<std::uint64_t>(m_nodes.size());
    profile->node_capacity_high_water = static_cast<std::uint64_t>(m_node_capacity_high_water);
  }
}

void TreeGravitySolver::evaluateActiveSet(
    const TreeGravitySourceView& source_view,
    const TreeGravityTargetView& target_view,
    const TreeGravityOptions& options,
    TreeGravityProfile* profile,
    const TreeSofteningView& softening_view) const {
  evaluateActiveSet(
      source_view.pos_x_comoving,
      source_view.pos_y_comoving,
      source_view.pos_z_comoving,
      source_view.mass_code,
      target_view.active_particle_index,
      target_view.accel_x_comoving,
      target_view.accel_y_comoving,
      target_view.accel_z_comoving,
      options,
      profile,
      softening_view,
      target_view.previous_acceleration_magnitude_code,
      source_view.source_generation);
}

void TreeGravitySolver::evaluateActiveSet(
    std::span<const double> pos_x_comoving,
    std::span<const double> pos_y_comoving,
    std::span<const double> pos_z_comoving,
    std::span<const double> mass_code,
    std::span<const TreeLocalIndex> active_particle_index,
    std::span<double> accel_x_comoving,
    std::span<double> accel_y_comoving,
    std::span<double> accel_z_comoving,
    const TreeGravityOptions& options,
    TreeGravityProfile* profile,
    const TreeSofteningView& softening_view,
    std::span<const double> previous_acceleration_magnitude_code,
    GravitySourceGeneration source_generation) const {
  validateInputSpans(pos_x_comoving, pos_y_comoving, pos_z_comoving, mass_code);
  validateOptions(options);
  if (!built()) {
    throw std::runtime_error("Tree must be built before traversal");
  }
  if (pos_x_comoving.size() != m_build_source_count) {
    throw std::invalid_argument(
        "Tree traversal source count differs from the source state used to build the tree");
  }
  if (m_build_source_generation.valid()) {
    if (!source_generation.valid() || source_generation != m_build_source_generation) {
      throw std::invalid_argument(
          "Tree traversal source generation differs from the source state used to build the tree");
    }
  } else {
    if (sourceFingerprint(pos_x_comoving, pos_y_comoving, pos_z_comoving, mass_code) !=
        m_build_source_fingerprint) {
      throw std::invalid_argument(
          "Tree traversal source content differs from the legacy source state used to build the tree");
    }
    // Legacy callers without a generation token pay an O(N) identity check
    // only when the current policy cannot prove the same uniform scalar.
    // This preserves stale-build detection without recreating epsilon[N].
    if (m_source_softening_representation ==
        ResolvedSourceSofteningRepresentation::kUniform &&
        sourceSofteningIsProvablyUniform(softening_view)) {
      if (validatedSofteningEpsilon(
              options.softening.epsilon_comoving,
              "legacy uniform source softening") !=
          m_uniform_source_softening_epsilon_comoving) {
        throw std::invalid_argument(
            "Tree traversal source softening differs from the legacy source state used to build the tree");
      }
    } else {
      const ResolvedSourceSofteningView build_softening =
          resolvedSourceSoftening();
      for (std::size_t source_index = 0;
           source_index < pos_x_comoving.size();
           ++source_index) {
        if (resolveSourceSofteningEpsilon(
                source_index, options.softening, softening_view) !=
            build_softening.epsilonAt(source_index)) {
          throw std::invalid_argument(
              "Tree traversal source softening differs from the legacy source state used to build the tree");
        }
      }
    }
  }
  if (options.multipole_order != m_build_multipole_order ||
      options.max_leaf_size != m_build_max_leaf_size ||
      options.softening.kernel != m_build_softening.kernel ||
      options.softening.epsilon_comoving != m_build_softening.epsilon_comoving) {
    throw std::invalid_argument(
        "Tree traversal options changed a build-time topology/multipole/softening contract; rebuild the tree");
  }
  if (active_particle_index.size() != accel_x_comoving.size() || active_particle_index.size() != accel_y_comoving.size() ||
      active_particle_index.size() != accel_z_comoving.size()) {
    throw std::invalid_argument("Active-set and acceleration spans must match");
  }
  if (!previous_acceleration_magnitude_code.empty() &&
      previous_acceleration_magnitude_code.size() != active_particle_index.size()) {
    throw std::invalid_argument("Previous acceleration magnitude span must match the active-set size");
  }
  if (!softening_view.target_particle_epsilon_comoving.empty() &&
      softening_view.target_particle_epsilon_comoving.size() != active_particle_index.size()) {
    throw std::invalid_argument("Tree gravity target softening sidecar size must match active-set size");
  }
  if (!softening_view.target_particle_epsilon_override_mask.empty() &&
      softening_view.target_particle_epsilon_override_mask.size() != active_particle_index.size()) {
    throw std::invalid_argument("Tree gravity target softening override mask size must match active-set size");
  }
  if (!softening_view.target_species_tag.empty() &&
      softening_view.target_species_tag.size() != active_particle_index.size()) {
    throw std::invalid_argument("Tree gravity target species sidecar size must match active-set size");
  }
  for (const std::uint32_t species_tag : softening_view.source_species_tag) {
    if (!core::isValidParticleSpeciesTag(species_tag)) {
      throw std::invalid_argument("Tree gravity source species sidecar contains an invalid species tag");
    }
  }
  for (const std::uint32_t species_tag : softening_view.target_species_tag) {
    if (!core::isValidParticleSpeciesTag(species_tag)) {
      throw std::invalid_argument("Tree gravity target species sidecar contains an invalid species tag");
    }
  }
  if (softening_view.species_policy.enabled) {
    for (const double epsilon : softening_view.species_policy.epsilon_comoving_by_species) {
      if (!std::isfinite(epsilon) || epsilon < 0.0) {
        throw std::invalid_argument("Tree gravity species softening requires finite non-negative values");
      }
    }
  }

  const ValidatedTargetSofteningView validated_target_softening{
      .target_epsilon_comoving = softening_view.target_particle_epsilon_comoving,
      .target_override_mask = softening_view.target_particle_epsilon_override_mask,
      .target_species_tag = softening_view.target_species_tag,
      .resolved_source_softening = resolvedSourceSoftening(),
      .source_species_tag = softening_view.source_species_tag,
      .fallback = options.softening,
      .species_policy_enabled = softening_view.species_policy.enabled,
      .species_epsilon_comoving = softening_view.species_policy.epsilon_comoving_by_species,
  };
  for (std::size_t active_i = 0; active_i < active_particle_index.size(); ++active_i) {
    const TreeLocalIndex particle_index = active_particle_index[active_i];
    if (particle_index >= pos_x_comoving.size()) {
      throw std::out_of_range("Active particle index exceeds particle count");
    }
    const double checked_softening = targetSofteningEpsilonUnchecked(
        active_i, particle_index, validated_target_softening);
    if (!std::isfinite(checked_softening) || checked_softening < 0.0) {
      throw std::invalid_argument(
          "Tree gravity target softening resolution must be finite and non-negative");
    }
  }

  const auto traversal_start = std::chrono::steady_clock::now();
  const bool uniform_source_softening =
      m_source_softening_representation ==
      ResolvedSourceSofteningRepresentation::kUniform;
  const double* source_softening_base = uniform_source_softening
      ? &m_uniform_source_softening_epsilon_comoving
      : m_source_softening_epsilon_comoving.data();
  const std::size_t source_softening_stride =
      uniform_source_softening ? 0U : 1U;
  std::uint64_t accepted_nodes = 0;
  std::uint64_t opened_nodes = 0;
  std::uint64_t visited_nodes = 0;
  std::uint64_t pp_interactions = 0;

#if COSMOSIM_HAVE_OPENMP
#pragma omp parallel reduction(+ : accepted_nodes, opened_nodes, visited_nodes, pp_interactions)
#endif
  {
    std::vector<TreeLocalIndex> stack;
    stack.reserve(256);

#if COSMOSIM_HAVE_OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
    for (std::ptrdiff_t active_slot = 0;
         active_slot < static_cast<std::ptrdiff_t>(active_particle_index.size());
         ++active_slot) {
      const std::size_t active_i = static_cast<std::size_t>(active_slot);
      const TreeLocalIndex particle_index = active_particle_index[active_i];
      const double px = pos_x_comoving[particle_index];
      const double py = pos_y_comoving[particle_index];
      const double pz = pos_z_comoving[particle_index];
      const double target_softening_comoving = targetSofteningEpsilonUnchecked(
          active_i, particle_index, validated_target_softening);
      const bool previous_acceleration_supplied = !previous_acceleration_magnitude_code.empty();
      const double previous_acceleration_code = previous_acceleration_supplied
          ? previous_acceleration_magnitude_code[active_i]
          : 0.0;
      const bool previous_acceleration_available =
          previous_acceleration_supplied && std::isfinite(previous_acceleration_code);

      double ax = 0.0;
      double ay = 0.0;
      double az = 0.0;

      stack.clear();
      stack.push_back(0U);

      while (!stack.empty()) {
        const TreeLocalIndex node_index = stack.back();
        stack.pop_back();
        ++visited_nodes;

        const double dx = m_nodes.com_x_comoving[node_index] - px;
        const double dy = m_nodes.com_y_comoving[node_index] - py;
        const double dz = m_nodes.com_z_comoving[node_index] - pz;
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double half_size = m_nodes.half_size_comoving[node_index];
        const double center_dx = m_nodes.center_x_comoving[node_index] - m_nodes.com_x_comoving[node_index];
        const double center_dy = m_nodes.center_y_comoving[node_index] - m_nodes.com_y_comoving[node_index];
        const double center_dz = m_nodes.center_z_comoving[node_index] - m_nodes.com_z_comoving[node_index];
        const double com_offset = std::sqrt(center_dx * center_dx + center_dy * center_dy + center_dz * center_dz);
        const bool is_leaf = m_nodes.child_count[node_index] == 0;
        const bool target_inside_node = !is_leaf &&
            internal::targetInsideNodeAabbFromCenterDelta(
                px - m_nodes.center_x_comoving[node_index],
                py - m_nodes.center_y_comoving[node_index],
                pz - m_nodes.center_z_comoving[node_index],
                half_size);
        const bool accept = internal::acceptNodeByCommonTreePolicy(
            internal::TreeNodeAcceptanceInput{
                .is_leaf = is_leaf,
                .target_inside_node = target_inside_node,
                .half_size = half_size,
                .com_center_offset = com_offset,
                .node_mass_code = m_nodes.mass_code[node_index],
                .r2 = r2,
                .previous_acceleration_available = previous_acceleration_available,
                .previous_acceleration_magnitude_code = previous_acceleration_code,
                .target_softening_comoving = target_softening_comoving,
                .node_softening_min_comoving = m_nodes.softening_min_comoving[node_index],
                .node_softening_max_comoving = m_nodes.softening_max_comoving[node_index],
            },
            options);

        if (accept) {
          ++accepted_nodes;
          if (is_leaf) {
            const TreeLocalCount begin = m_nodes.particle_begin[node_index];
            const TreeLocalCount leaf_end = begin + m_nodes.particle_count[node_index];
            for (TreeLocalIndex sorted_i = begin; sorted_i < leaf_end; ++sorted_i) {
              const TreeLocalIndex source_index = m_ordering.sorted_particle_index[sorted_i];
              if (source_index == particle_index) {
                continue;
              }
              const double sx = pos_x_comoving[source_index] - px;
              const double sy = pos_y_comoving[source_index] - py;
              const double sz = pos_z_comoving[source_index] - pz;
              const double sr2 = sx * sx + sy * sy + sz * sz;
              const double source_softening_comoving =
                  source_softening_base[
                      static_cast<std::size_t>(source_index) *
                      source_softening_stride];
              const double pair_epsilon = combineSofteningPairEpsilonUnchecked(
                  source_softening_comoving, target_softening_comoving);
              const double factor = options.gravitational_constant_code * mass_code[source_index] *
                  softenedInvR3Unchecked(sr2, pair_epsilon);
              ax += factor * sx;
              ay += factor * sy;
              az += factor * sz;
              ++pp_interactions;
            }
          } else {
            const auto contrib = monopolePlusQuadrupoleAccel(
                m_nodes, node_index, dx, dy, dz, target_softening_comoving, options);
            ax += contrib[0];
            ay += contrib[1];
            az += contrib[2];
          }
        } else {
          ++opened_nodes;
          pushChildrenNearFirst(m_nodes, node_index, px, py, pz, stack);
        }
      }

      accel_x_comoving[active_i] = ax;
      accel_y_comoving[active_i] = ay;
      accel_z_comoving[active_i] = az;
    }
  }

  if (profile != nullptr) {
    profile->visited_nodes += visited_nodes;
    profile->accepted_nodes += accepted_nodes;
    profile->opened_nodes += opened_nodes;
    profile->particle_particle_interactions += pp_interactions;
    profile->traversed_target_count += static_cast<std::uint64_t>(active_particle_index.size());
    profile->traversal_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - traversal_start).count();
    if (profile->traversed_target_count > 0U) {
      profile->average_interactions_per_target =
          static_cast<double>(profile->particle_particle_interactions) /
          static_cast<double>(profile->traversed_target_count);
    }
  }
}

const TreeNodeSoa& TreeGravitySolver::nodes() const {
  if (!m_build_valid) {
    throw std::runtime_error("Tree nodes are not valid while a rebuild is in progress");
  }
  return m_nodes;
}

const TreeMortonOrdering& TreeGravitySolver::ordering() const {
  if (!m_build_valid) {
    throw std::runtime_error("Tree ordering is not valid while a rebuild is in progress");
  }
  return m_ordering;
}

std::uint64_t TreeGravitySolver::topologyGeneration() const noexcept {
  return m_build_valid && !m_construction_in_progress ? m_topology_generation : 0U;
}

TreeBuildGeneration TreeGravitySolver::treeBuildGeneration() const noexcept {
  return m_tree_build_generation;
}

bool TreeGravitySolver::canReuseIdenticalSource(
    std::size_t source_count, GravitySourceGeneration generation,
    const TreeGravityOptions& options) const noexcept {
  return m_build_valid && !m_construction_in_progress && generation.valid() &&
      generation.value != std::numeric_limits<std::uint64_t>::max() &&
      m_source_softening_representation == ResolvedSourceSofteningRepresentation::kUniform &&
      generation == m_build_source_generation && source_count == m_build_source_count &&
      options.multipole_order == m_build_multipole_order &&
      options.max_leaf_size == m_build_max_leaf_size &&
      options.softening.kernel == m_build_softening.kernel &&
      options.softening.epsilon_comoving == m_build_softening.epsilon_comoving;
}

bool TreeGravitySolver::refitWithinOriginalLeafCells(
    const TreeGravitySourceView& sources, const TreeGravityOptions& options,
    TreeGravityProfile* profile) {
  const auto validity_start = std::chrono::steady_clock::now();
  validateInputSpans(sources.pos_x_comoving, sources.pos_y_comoving,
      sources.pos_z_comoving, sources.mass_code);
  validateOptions(options);
  if (!m_build_valid || m_construction_in_progress || m_nodes.size() == 0U ||
      !sources.source_generation.valid() || !m_build_source_generation.valid() ||
      sources.source_generation.value == std::numeric_limits<std::uint64_t>::max() ||
      sources.source_generation.value < m_build_source_generation.value ||
      sources.pos_x_comoving.size() != m_build_source_count ||
      m_source_softening_representation != ResolvedSourceSofteningRepresentation::kUniform ||
      options.multipole_order != m_build_multipole_order ||
      options.max_leaf_size != m_build_max_leaf_size ||
      options.softening.kernel != m_build_softening.kernel ||
      options.softening.epsilon_comoving != m_build_softening.epsilon_comoving) {
    return false;
  }
  // Original child octants, not refitted bounding cubes, define membership.
  // Strict inequalities reject boundary ties and numerical rounding ambiguity.
  // This is a geometric proof of unchanged membership, not a displacement
  // heuristic or equality-of-N shortcut. Recursion uses bounded build depth.
  const auto valid_membership = [&](auto&& self, TreeLocalIndex node,
      double cx, double cy, double cz, double h) -> bool {
    if (m_nodes.child_count[node] == 0U) {
      const TreeLocalCount begin = m_nodes.particle_begin[node];
      const TreeLocalCount end = begin + m_nodes.particle_count[node];
      for (TreeLocalCount slot = begin; slot < end; ++slot) {
        const auto row = m_ordering.sorted_particle_index[slot];
        if (!std::isfinite(sources.mass_code[row]) || sources.mass_code[row] < 0.0) {
          throw std::invalid_argument("tree refit requires finite nonnegative source mass");
        }
        if (!(std::abs(sources.pos_x_comoving[row] - cx) < h &&
              std::abs(sources.pos_y_comoving[row] - cy) < h &&
              std::abs(sources.pos_z_comoving[row] - cz) < h)) return false;
      }
      return true;
    }
    for (std::size_t octant = 0U; octant < 8U; ++octant) {
      const auto child = m_nodes.child_index[static_cast<std::size_t>(node) * 8U + octant];
      if (child == kInvalidTreeLocalIndex) continue;
      const double ch = 0.5 * h;
      if (!self(self, child, cx + ((octant & 4U) ? ch : -ch),
          cy + ((octant & 2U) ? ch : -ch), cz + ((octant & 1U) ? ch : -ch), ch)) return false;
    }
    return true;
  };
  const bool membership_ok = valid_membership(valid_membership, 0U,
      m_topology_root_x, m_topology_root_y, m_topology_root_z, m_topology_root_half_size);
  if (profile != nullptr) profile->topology_validity_ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validity_start).count();
  if (!membership_ok) return false;
  const auto refit_start = std::chrono::steady_clock::now();
  const auto next_generation = nextGravityIdentity(m_tree_build_generation, "Tree refit generation overflow");
  m_build_valid = false;
  // Preorder construction guarantees all descendants have larger indices.
  // Refit bottom-up into existing cube lanes; no second tree or node scratch.
  for (std::size_t reverse = m_nodes.size(); reverse > 0U; --reverse) {
    const std::size_t node = reverse - 1U;
    std::array<double, 3U> lower{std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    std::array<double, 3U> upper{-lower[0], -lower[1], -lower[2]};
    const auto include = [&](double x, double y, double z, double h) {
      const std::array<double, 3U> center{x, y, z};
      for (std::size_t axis = 0U; axis < 3U; ++axis) {
        lower[axis] = std::min(lower[axis], center[axis] - h);
        upper[axis] = std::max(upper[axis], center[axis] + h);
      }
    };
    if (m_nodes.child_count[node] == 0U) {
      const TreeLocalCount begin = m_nodes.particle_begin[node];
      const TreeLocalCount end = begin + m_nodes.particle_count[node];
      for (TreeLocalCount slot = begin; slot < end; ++slot) {
        const auto row = m_ordering.sorted_particle_index[slot];
        include(sources.pos_x_comoving[row], sources.pos_y_comoving[row], sources.pos_z_comoving[row], 0.0);
      }
    } else {
      for (std::size_t octant = 0U; octant < 8U; ++octant) {
        const auto child = m_nodes.child_index[node * 8U + octant];
        if (child != kInvalidTreeLocalIndex) include(m_nodes.center_x_comoving[child],
            m_nodes.center_y_comoving[child], m_nodes.center_z_comoving[child], m_nodes.half_size_comoving[child]);
      }
    }
    const double cx = 0.5 * (lower[0] + upper[0]);
    const double cy = 0.5 * (lower[1] + upper[1]);
    const double cz = 0.5 * (lower[2] + upper[2]);
    // Outward rounding ensures containment even when midpoint subtraction
    // rounds asymmetrically. Cubes may overlap: membership still comes from
    // the immutable original octants, while force guards use these envelopes.
    const double h = std::max({cx - lower[0], upper[0] - cx, cy - lower[1],
        upper[1] - cy, cz - lower[2], upper[2] - cz, 1.0e-12});
    m_nodes.center_x_comoving[node] = cx;
    m_nodes.center_y_comoving[node] = cy;
    m_nodes.center_z_comoving[node] = cz;
    m_nodes.half_size_comoving[node] = std::nextafter(h, std::numeric_limits<double>::infinity());
    m_nodes.com_x_comoving[node] = cx;
    m_nodes.com_y_comoving[node] = cy;
    m_nodes.com_z_comoving[node] = cz;
    if (options.multipole_order == TreeMultipoleOrder::kQuadrupole) {
      m_nodes.quad_xx[node] = m_nodes.quad_xy[node] = m_nodes.quad_xz[node] = 0.0;
      m_nodes.quad_yy[node] = m_nodes.quad_yz[node] = m_nodes.quad_zz[node] = 0.0;
      m_nodes.second_moment_trace[node] = 0.0;
    }
  }
  const auto multipole_start = std::chrono::steady_clock::now();
  accumulateMultipoles(sources.pos_x_comoving, sources.pos_y_comoving,
      sources.pos_z_comoving, sources.mass_code, 0U, options.multipole_order);
  // The permutation is legal leaf membership, not a new Morton ordering.
  // Never expose stale coordinate keys as current after a motion refit.
  m_ordering.morton_key.clear();
  m_build_source_generation = sources.source_generation;
  m_build_source_fingerprint = 0U;
  m_tree_build_generation = next_generation;
  m_build_valid = true;
  if (profile != nullptr) {
    profile->refit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - refit_start).count();
    profile->multipole_refresh_count = 1U;
    profile->multipole_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - multipole_start).count();
  }
  return true;
}

ResolvedSourceSofteningView TreeGravitySolver::resolvedSourceSoftening() const noexcept {
  return ResolvedSourceSofteningView{
      .representation = m_source_softening_representation,
      .source_count = m_build_source_count,
      .uniform_epsilon_comoving = m_uniform_source_softening_epsilon_comoving,
      .materialized_epsilon_comoving = m_source_softening_epsilon_comoving,
  };
}

std::span<const double> TreeGravitySolver::resolvedSourceSofteningEpsilon() const noexcept {
  return m_source_softening_epsilon_comoving;
}

std::uint32_t TreeGravitySolver::maxDepth() const noexcept {
  return m_max_depth;
}

TreeGravitySolver::ConstructionScratchView TreeGravitySolver::beginConstructionWorkspace(
    std::size_t source_count) {
  if (source_count > static_cast<std::size_t>(kInvalidTreeLocalIndex)) {
    throw std::overflow_error(
        "Tree construction workspace exceeds the 32-bit tree-index contract");
  }

  // The first workspace borrow is the rebuild invalidation boundary. Retained
  // capacities survive, but no caller may treat the previous nodes/ordering as
  // authoritative while these lanes are being overwritten.
  m_build_valid = false;
  m_construction_in_progress = false;
  m_nodes.clear();
  m_max_depth = 0U;

  m_ordering.sorted_particle_index.resize(source_count);
  m_ordering.morton_key.resize(source_count);
  m_morton_key_scratch.resize(source_count);
  m_construction_index_scratch.resize(source_count);

  m_construction_source_count = source_count;
  m_construction_in_progress = true;
  // A new topology is being built: topology-keyed caches must not match.
  m_topology_generation = 0U;
  return ConstructionScratchView{
      .key_primary = m_ordering.morton_key,
      .key_scratch = m_morton_key_scratch,
  };
}

void TreeGravitySolver::appendMemoryReport(core::MemoryReportBuilder& builder) const {
  m_nodes.appendMemoryReport(builder);
  const auto add = [&builder](
                       core::MemorySubsystem subsystem,
                       std::string label,
                       const auto& container,
                       std::string note) {
    const std::uint64_t capacity_bytes = core::ownedCapacityBytesForContainer(container);
    builder.addEntry(core::MemoryEntry{.subsystem = subsystem,
                                       .lifetime = core::MemoryLifetime::kTransient,
                                       .label = std::move(label),
                                       .current_size_bytes = core::currentSizeBytesForContainer(container),
                                       .owned_capacity_bytes = capacity_bytes,
                                       .high_water_bytes = capacity_bytes,
                                       .estimated_next_step_bytes = 0U,
                                       .uncertainty_note = std::move(note)});
  };
  add(
      core::MemorySubsystem::kTree,
      "tree.ordering.sorted_particle_index",
      m_ordering.sorted_particle_index,
      "retained final permutation; capacity reused across warm rebuilds");
  add(
      core::MemorySubsystem::kScratch,
      "tree.construction.key_primary",
      m_ordering.morton_key,
      "one physical uint64 lane reused by periodic sorting and build Morton keys; logical keys cleared on motion refit");
  add(
      core::MemorySubsystem::kScratch,
      "tree.construction.key_scratch",
      m_morton_key_scratch,
      "one physical uint64 lane reused by periodic and Morton stable-radix passes");
  add(
      core::MemorySubsystem::kScratch,
      "tree.construction.index_scratch",
      m_construction_index_scratch,
      "one physical TreeLocalIndex lane reused by Morton radix indexing then recursive partitioning");
  add(
      core::MemorySubsystem::kTree,
      "tree.source_softening",
      m_source_softening_epsilon_comoving,
      m_source_softening_representation ==
              ResolvedSourceSofteningRepresentation::kUniform
          ? "uniform source softening is represented by one scalar; population lane capacity is zero"
          : "heterogeneous source softening retains the exact resolved epsilon lane");
}

bool TreeGravitySolver::built() const {
  return m_build_valid && !m_nodes.center_x_comoving.empty();
}

void TreeGravitySolver::admitNodes(
    std::size_t node_count,
    std::size_t modeled_nodes,
    bool include_quadrupoles) {
  if (m_memory_governor == nullptr) return;
  constexpr std::size_t k_child_slot_bytes = 8U * sizeof(TreeLocalIndex);
  // Center, half size, mass, center of mass and the softening envelope.
  const std::size_t node_bytes = (10U + (include_quadrupoles ? 7U : 0U)) * sizeof(double) +
      2U * sizeof(TreeLocalIndex) + sizeof(std::uint8_t) + sizeof(TreeLocalCount) + k_child_slot_bytes;
  // The nodes beyond the model, plus the largest lane, which exists twice while
  // it is moved to the larger allocation.
  const std::uint64_t bytes = core::checkedMemoryBytesAdd(
      static_cast<std::uint64_t>(core::checkedSizeMultiply(
          node_count - modeled_nodes, node_bytes, "tree node bytes")),
      static_cast<std::uint64_t>(core::checkedSizeMultiply(
          modeled_nodes, k_child_slot_bytes, "tree node move bytes")),
      "tree node admission bytes");
  auto reservation = m_memory_governor->reserve(
      core::MemoryClass::kPhaseResident, bytes, "gravity.tree.nodes");
  reservation.commit();
  m_node_admissions.push_back(std::move(reservation));
}

TreeLocalIndex TreeGravitySolver::buildNodeRecursive(
    std::span<const double> pos_x_comoving,
    std::span<const double> pos_y_comoving,
    std::span<const double> pos_z_comoving,
    std::span<const double> mass_code,
    TreeLocalIndex begin,
    TreeLocalIndex end,
    double center_x_comoving,
    double center_y_comoving,
    double center_z_comoving,
    double half_size_comoving,
    std::uint32_t depth,
    const TreeGravityOptions& options) {
  (void)mass_code;
  if (depth > kMaximumTreeDepth) {
    throw std::overflow_error("Tree gravity maximum depth contract exceeded");
  }
  if (m_node_count >= static_cast<std::size_t>(kInvalidTreeLocalIndex)) {
    throw std::overflow_error("Tree node count exceeds the 32-bit node-index contract");
  }
  m_max_depth = std::max(m_max_depth, depth);
  const TreeLocalIndex node_index = checkedTreeLocalIndex(m_node_count, "tree node count exceeds local index policy");
  const bool stored = m_node_count < m_node_limit;
  ++m_node_count;
  if (stored) {
    m_nodes.center_x_comoving.push_back(center_x_comoving);
    m_nodes.center_y_comoving.push_back(center_y_comoving);
    m_nodes.center_z_comoving.push_back(center_z_comoving);
    m_nodes.half_size_comoving.push_back(half_size_comoving);
    m_nodes.mass_code.push_back(0.0);
    m_nodes.com_x_comoving.push_back(center_x_comoving);
    m_nodes.com_y_comoving.push_back(center_y_comoving);
    m_nodes.com_z_comoving.push_back(center_z_comoving);
    if (options.multipole_order == TreeMultipoleOrder::kQuadrupole) {
      m_nodes.quad_xx.push_back(0.0);
      m_nodes.quad_xy.push_back(0.0);
      m_nodes.quad_xz.push_back(0.0);
      m_nodes.quad_yy.push_back(0.0);
      m_nodes.quad_yz.push_back(0.0);
      m_nodes.quad_zz.push_back(0.0);
      m_nodes.second_moment_trace.push_back(0.0);
    }
    m_nodes.softening_min_comoving.push_back(std::numeric_limits<double>::infinity());
    m_nodes.softening_max_comoving.push_back(0.0);
    m_nodes.child_base.push_back(0U);
    m_nodes.child_count.push_back(0U);
    for (std::uint8_t i = 0; i < 8U; ++i) {
      m_nodes.child_index.push_back(kInvalidTreeLocalIndex);
    }
    m_nodes.particle_begin.push_back(begin);
    m_nodes.particle_count.push_back(end - begin);
   }

  if ((end - begin) <= options.max_leaf_size || half_size_comoving <= 1.0e-12) {
    return node_index;
  }

  std::array<TreeLocalCount, 8> octant_count{};
  for (TreeLocalCount i = begin; i < end; ++i) {
    const TreeLocalIndex particle = m_ordering.sorted_particle_index[i];
    const std::uint8_t octant = octantForParticle(
        pos_x_comoving[particle], pos_y_comoving[particle], pos_z_comoving[particle], center_x_comoving, center_y_comoving,
        center_z_comoving);
    ++octant_count[octant];
  }

  std::array<TreeLocalCount, 9> octant_offsets{};
  octant_offsets[0] = begin;
  for (std::size_t i = 0; i < 8; ++i) {
    octant_offsets[i + 1] = octant_offsets[i] + octant_count[i];
  }

  if (m_construction_index_scratch.size() < m_ordering.sorted_particle_index.size()) {
    throw std::logic_error("Tree partition workspace is smaller than the source ordering");
  }
  std::array<TreeLocalCount, 8> cursor{};
  for (std::size_t i = 0; i < 8; ++i) {
    cursor[i] = octant_offsets[i];
  }

  for (TreeLocalCount i = begin; i < end; ++i) {
    const TreeLocalIndex particle = m_ordering.sorted_particle_index[i];
    const std::uint8_t octant = octantForParticle(
        pos_x_comoving[particle], pos_y_comoving[particle], pos_z_comoving[particle], center_x_comoving, center_y_comoving,
        center_z_comoving);
    m_construction_index_scratch[cursor[octant]++] = particle;
  }

  std::copy(
      m_construction_index_scratch.begin() + begin,
      m_construction_index_scratch.begin() + end,
      m_ordering.sorted_particle_index.begin() + begin);

  const TreeLocalIndex child_base = checkedTreeLocalIndex(m_node_count, "tree child base exceeds local index policy");
  std::uint8_t non_empty_children = 0;
  const std::size_t child_slot_offset = static_cast<std::size_t>(node_index) * 8U;

  for (std::uint8_t octant = 0; octant < 8U; ++octant) {
    const TreeLocalIndex child_begin = octant_offsets[octant];
    const TreeLocalIndex child_end = octant_offsets[octant + 1];
    if (child_begin == child_end) {
      continue;
    }

    const double child_half = 0.5 * half_size_comoving;
    const double child_center_x = center_x_comoving + ((octant & 4U) != 0U ? child_half : -child_half);
    const double child_center_y = center_y_comoving + ((octant & 2U) != 0U ? child_half : -child_half);
    const double child_center_z = center_z_comoving + ((octant & 1U) != 0U ? child_half : -child_half);

    const TreeLocalIndex built_child_index = buildNodeRecursive(
        pos_x_comoving,
        pos_y_comoving,
        pos_z_comoving,
        mass_code,
        child_begin,
        child_end,
        child_center_x,
        child_center_y,
        child_center_z,
        child_half,
        depth + 1U,
        options);
    if (stored) m_nodes.child_index[child_slot_offset + octant] = built_child_index;
    ++non_empty_children;
  }

  if (stored) {
    m_nodes.child_base[node_index] = child_base;
    m_nodes.child_count[node_index] = non_empty_children;
  }
  return node_index;
}

void TreeGravitySolver::accumulateMultipoles(
    std::span<const double> pos_x_comoving,
    std::span<const double> pos_y_comoving,
    std::span<const double> pos_z_comoving,
    std::span<const double> mass_code,
    TreeLocalIndex node_index,
    TreeMultipoleOrder multipole_order) {
  if (m_nodes.child_count[node_index] == 0U) {
    const TreeLocalCount begin = m_nodes.particle_begin[node_index];
    const TreeLocalCount end = begin + m_nodes.particle_count[node_index];
    double total_mass = 0.0;
    double wx = 0.0;
    double wy = 0.0;
    double wz = 0.0;
    if (m_source_softening_representation ==
        ResolvedSourceSofteningRepresentation::kUniform) {
      m_nodes.softening_min_comoving[node_index] =
          m_uniform_source_softening_epsilon_comoving;
      m_nodes.softening_max_comoving[node_index] =
          m_uniform_source_softening_epsilon_comoving;
    }
    for (TreeLocalCount i = begin; i < end; ++i) {
      const TreeLocalIndex particle = m_ordering.sorted_particle_index[i];
      const double m = mass_code[particle];
      if (m_source_softening_representation ==
          ResolvedSourceSofteningRepresentation::kMaterialized) {
        m_nodes.softening_min_comoving[node_index] =
            std::min(
                m_nodes.softening_min_comoving[node_index],
                m_source_softening_epsilon_comoving[particle]);
        m_nodes.softening_max_comoving[node_index] =
            std::max(
                m_nodes.softening_max_comoving[node_index],
                m_source_softening_epsilon_comoving[particle]);
      }
      total_mass += m;
      wx += m * pos_x_comoving[particle];
      wy += m * pos_y_comoving[particle];
      wz += m * pos_z_comoving[particle];
    }
    m_nodes.mass_code[node_index] = total_mass;
    if (total_mass > 0.0) {
      m_nodes.com_x_comoving[node_index] = wx / total_mass;
      m_nodes.com_y_comoving[node_index] = wy / total_mass;
      m_nodes.com_z_comoving[node_index] = wz / total_mass;
    }
    if (multipole_order == TreeMultipoleOrder::kQuadrupole && total_mass > 0.0) {
      const double cx = m_nodes.com_x_comoving[node_index];
      const double cy = m_nodes.com_y_comoving[node_index];
      const double cz = m_nodes.com_z_comoving[node_index];
      double i_xx = 0.0;
      double i_xy = 0.0;
      double i_xz = 0.0;
      double i_yy = 0.0;
      double i_yz = 0.0;
      double i_zz = 0.0;
      for (TreeLocalCount i = begin; i < end; ++i) {
        const TreeLocalIndex particle = m_ordering.sorted_particle_index[i];
        const double m = mass_code[particle];
        const double rx = pos_x_comoving[particle] - cx;
        const double ry = pos_y_comoving[particle] - cy;
        const double rz = pos_z_comoving[particle] - cz;
        i_xx += m * rx * rx;
        i_xy += m * rx * ry;
        i_xz += m * rx * rz;
        i_yy += m * ry * ry;
        i_yz += m * ry * rz;
        i_zz += m * rz * rz;
      }
      const double trace = i_xx + i_yy + i_zz;
      m_nodes.second_moment_trace[node_index] = trace;
      m_nodes.quad_xx[node_index] = 3.0 * i_xx - trace;
      m_nodes.quad_xy[node_index] = 3.0 * i_xy;
      m_nodes.quad_xz[node_index] = 3.0 * i_xz;
      m_nodes.quad_yy[node_index] = 3.0 * i_yy - trace;
      m_nodes.quad_yz[node_index] = 3.0 * i_yz;
      m_nodes.quad_zz[node_index] = 3.0 * i_zz - trace;
    }
    return;
  }

  double total_mass = 0.0;
  double wx = 0.0;
  double wy = 0.0;
  double wz = 0.0;

  // Root branches own disjoint nodes and source ranges. Each subtree keeps
  // the serial arithmetic order; the join completes all children before the
  // parent combines them in canonical octant order. At most eight work items,
  // no level table, duplicate tree or per-source/node atomic updates.
  const bool root_children_prepared = node_index == 0U;
  if (root_children_prepared) {
#if COSMOSIM_HAVE_OPENMP
#pragma omp parallel for schedule(static) if(m_nodes.size() >= 256U)
#endif
    for (int octant = 0; octant < 8; ++octant) {
      const TreeLocalIndex child = m_nodes.child_index[static_cast<std::size_t>(octant)];
      if (child != kInvalidTreeLocalIndex) {
        accumulateMultipoles(pos_x_comoving, pos_y_comoving, pos_z_comoving,
            mass_code, child, multipole_order);
      }
    }
  }
  const std::size_t child_offset = static_cast<std::size_t>(node_index) * 8U;
  for (std::uint8_t octant = 0; octant < 8U; ++octant) {
    const TreeLocalIndex child = m_nodes.child_index[child_offset + octant];
    if (child == kInvalidTreeLocalIndex) {
      continue;
    }
    if (!root_children_prepared) {
      accumulateMultipoles(pos_x_comoving, pos_y_comoving, pos_z_comoving, mass_code, child, multipole_order);
    }
    m_nodes.softening_min_comoving[node_index] =
        std::min(m_nodes.softening_min_comoving[node_index], m_nodes.softening_min_comoving[child]);
    m_nodes.softening_max_comoving[node_index] =
        std::max(m_nodes.softening_max_comoving[node_index], m_nodes.softening_max_comoving[child]);
    total_mass += m_nodes.mass_code[child];
    wx += m_nodes.mass_code[child] * m_nodes.com_x_comoving[child];
    wy += m_nodes.mass_code[child] * m_nodes.com_y_comoving[child];
    wz += m_nodes.mass_code[child] * m_nodes.com_z_comoving[child];
  }

  m_nodes.mass_code[node_index] = total_mass;
  if (total_mass > 0.0) {
    m_nodes.com_x_comoving[node_index] = wx / total_mass;
    m_nodes.com_y_comoving[node_index] = wy / total_mass;
    m_nodes.com_z_comoving[node_index] = wz / total_mass;
  }

  if (multipole_order != TreeMultipoleOrder::kQuadrupole || total_mass <= 0.0) {
    return;
  }

  const double cx = m_nodes.com_x_comoving[node_index];
  const double cy = m_nodes.com_y_comoving[node_index];
  const double cz = m_nodes.com_z_comoving[node_index];

  double qxx = 0.0;
  double qxy = 0.0;
  double qxz = 0.0;
  double qyy = 0.0;
  double qyz = 0.0;
  double qzz = 0.0;
  double second_moment_trace = 0.0;

  for (std::uint8_t octant = 0; octant < 8U; ++octant) {
    const TreeLocalIndex child = m_nodes.child_index[child_offset + octant];
    if (child == kInvalidTreeLocalIndex) {
      continue;
    }
    const double dx = m_nodes.com_x_comoving[child] - cx;
    const double dy = m_nodes.com_y_comoving[child] - cy;
    const double dz = m_nodes.com_z_comoving[child] - cz;
    const double m = m_nodes.mass_code[child];
    const double d2 = dx * dx + dy * dy + dz * dz;

    qxx += m_nodes.quad_xx[child] + m * (3.0 * dx * dx - d2);
    qxy += m_nodes.quad_xy[child] + m * (3.0 * dx * dy);
    qxz += m_nodes.quad_xz[child] + m * (3.0 * dx * dz);
    qyy += m_nodes.quad_yy[child] + m * (3.0 * dy * dy - d2);
    qyz += m_nodes.quad_yz[child] + m * (3.0 * dy * dz);
    qzz += m_nodes.quad_zz[child] + m * (3.0 * dz * dz - d2);
    second_moment_trace += m_nodes.second_moment_trace[child] + m * d2;
  }

  m_nodes.quad_xx[node_index] = qxx;
  m_nodes.quad_xy[node_index] = qxy;
  m_nodes.quad_xz[node_index] = qxz;
  m_nodes.quad_yy[node_index] = qyy;
  m_nodes.quad_yz[node_index] = qyz;
  m_nodes.quad_zz[node_index] = qzz;
  m_nodes.second_moment_trace[node_index] = second_moment_trace;
}

}  // namespace cosmosim::gravity
