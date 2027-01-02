// B11 (MHD-F1): magnetized regrid plans that refine and derefine together, and
// derefinement of a cold magnetized group, through the production bridge.
//
// Lattice: one 32^3 root on the unit box, split into eight level-1 leaves that
// are distributed over the ranks. X is the octant at the origin and Y its +x
// neighbour, so with two or more ranks they have different owners.
//
//  mixed: X is refined; then ONE plan derefines X's children and refines Y. Y's
//    prescribed authority comes from leaves that the same plan removes. Both
//    operation orders must give the same hierarchy, faces and gas.
//  cold: X's children hold a solenoidal cell-scale field whose restriction has
//    more magnetic energy than the fine cells, in gas with almost no thermal
//    energy. Derefining would need a negative internal energy (REF 7.2, G07:
//    all patches stay positively admissible), so nothing of the kind may be
//    committed on any rank.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mpi.h>

#include "../support/test_require.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"
#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_geometry.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace mhd = cosmosim::mhd;
namespace wi = cosmosim::workflows::internal;
using cosmosim::parallel::MpiContext;

constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_two_pi = 6.283185307179586476925286766559;
constexpr std::uint16_t k_leaf = 32U;
constexpr std::uint32_t k_cells = 32U * 32U * 32U;

const char* k_config = R"(
[units]
length_unit = mpc
coordinate_frame = comoving

[mode]
mode = zoom_in
ic_file = zoom_ics.hdf5
ic_convention = gadget_arepo_bridge_v1
ic_bridge_source_length_unit_to_si = 3.0856775814913673e19
ic_bridge_source_mass_unit_to_si = 1.98847e30
ic_bridge_source_velocity_unit_to_si = 1000
ic_bridge_coordinate_frame = comoving
ic_bridge_velocity_convention = physical_peculiar
ic_bridge_length_hubble_exponent = 0
ic_bridge_length_scale_factor_exponent = 0
ic_bridge_mass_hubble_exponent = 0
ic_bridge_mass_scale_factor_exponent = 0
ic_bridge_velocity_hubble_exponent = 0
ic_bridge_velocity_scale_factor_exponent = 0
zoom_high_res_region = true
zoom_region_file = region_zoom.hdf5
zoom_region_radius = 1.0

[cosmology]
box_size = 50000 kpc
omega_matter = 0.31
omega_lambda = 0.69

[numerics]
global_step_max_retries = 1
t_code_begin = 0.0
t_code_end = 1.0
gravity_softening = 2.5 kpc

[output]
output_stem = snapshot
restart_stem = restart

[physics]
enable_cooling = false

[mhd]
enabled = true

[mhd_io]
initial_field_seed = uniform
initial_field_uniform_b_x_comoving = 0.4
)";

void requireAll(const MpiContext& mpi, bool condition, const char* message) {
  if (mpi.allreduceMaxUint64(condition ? 0U : 1U) != 0U) throw std::runtime_error(message);
}

core::SimulationState makeRoot(const std::array<double, 3>& extent, double pressure) {
  core::SimulationState state;
  state.resizeCells(k_cells);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U,
                                  .morton_key = 1U, .origin_comov = {0.0, 0.0, 0.0},
                                  .extent_comov = {extent[0], extent[1], extent[2]},
                                  .cell_dims = {k_leaf, k_leaf, k_leaf}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = k_cells;
  state.patches.owning_rank[0] = 0;
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < k_cells; ++row) {
    const std::array<std::size_t, 3> c{row % k_leaf, (row / k_leaf) % k_leaf,
                                       row / (k_leaf * k_leaf)};
    state.cells.center_x_comoving[row] = extent[0] * (c[0] + 0.5) / k_leaf;
    state.cells.center_y_comoving[row] = extent[1] * (c[1] + 0.5) / k_leaf;
    state.cells.center_z_comoving[row] = extent[2] * (c[2] + 0.5) / k_leaf;
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] =
        extent[0] * extent[1] * extent[2] / static_cast<double>(k_cells);
    state.gas_cells.gas_cell_id[row] = 100U + row;
    state.gas_cells.density_code[row] = 1.0;
    state.gas_cells.pressure_code[row] = pressure;
    state.gas_cells.internal_energy_code[row] = pressure / (k_gamma - 1.0);
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma * pressure);
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 100U + row,
                                                  .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  return state;
}

// A periodic, fully three-dimensional solenoidal field.
void setTwistedField(core::SimulationState& state, const std::array<double, 3>& extent) {
  const auto record = state.magnetic_faces.patches.at(0U);
  const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(record);
  const mhd::MhdEdgePotential potential = [&extent](mhd::MhdAxis axis, std::array<double, 3> x,
                                                    double length) {
    x[static_cast<std::size_t>(axis)] += 0.5 * length;
    const std::array<double, 3> t{k_two_pi * x[0] / extent[0], k_two_pi * x[1] / extent[1],
                                  k_two_pi * x[2] / extent[2]};
    const std::size_t a = static_cast<std::size_t>(axis);
    return 0.02 * (a + 1U) * std::sin(t[0] + 0.3 * a) * std::cos(t[1] + a) *
           std::sin(t[2] + 0.7) * length;
  };
  const auto lane = [](auto& values, std::size_t offset, std::size_t count) {
    return std::span<double>(values).subspan(offset, count);
  };
  (void)mhd::seedFaceFlux(
      g, {0.4, 0.05, 0.02}, potential,
      lane(state.magnetic_faces.face_flux_x_comoving, record.flux_x_offset, g.faceCountX()),
      lane(state.magnetic_faces.face_flux_y_comoving, record.flux_y_offset, g.faceCountY()),
      lane(state.magnetic_faces.face_flux_z_comoving, record.flux_z_offset, g.faceCountZ()));
}

// Lattice position of a patch (level and origin), independent of patch IDs.
std::array<double, 4> key(const core::SimulationState& state, std::size_t p) {
  const auto d = amr::patchDescriptorFromStateRow(state, static_cast<std::uint32_t>(p));
  return {static_cast<double>(d.level), d.origin_comov[0], d.origin_comov[1], d.origin_comov[2]};
}

std::size_t find(const core::SimulationState& state, const std::array<double, 4>& wanted) {
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (key(state, p) == wanted) return p;
  }
  return state.patches.size();
}

mhd::MhdPatchGeometry geometryOf(const core::SimulationState& state, std::size_t p) {
  for (const auto& r : state.magnetic_faces.patches) {
    if (r.patch_id == state.patches.patch_id[p]) return mhd::magneticPatchGeometry(r);
  }
  throw std::runtime_error("patch has no magnetic record");
}

std::array<std::vector<double>, 3> faceLanes(const core::SimulationState& state, std::size_t p) {
  for (const auto& r : state.magnetic_faces.patches) {
    if (r.patch_id != state.patches.patch_id[p]) continue;
    const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(r);
    const auto copy = [](const auto& values, std::size_t offset, std::size_t count) {
      return std::vector<double>(values.begin() + static_cast<std::ptrdiff_t>(offset),
                                 values.begin() + static_cast<std::ptrdiff_t>(offset + count));
    };
    return {copy(state.magnetic_faces.face_flux_x_comoving, r.flux_x_offset, g.faceCountX()),
            copy(state.magnetic_faces.face_flux_y_comoving, r.flux_y_offset, g.faceCountY()),
            copy(state.magnetic_faces.face_flux_z_comoving, r.flux_z_offset, g.faceCountZ())};
  }
  throw std::runtime_error("patch has no magnetic record");
}

std::vector<double> gasValues(const core::SimulationState& state, std::size_t p) {
  std::vector<double> out;
  const std::uint32_t first = state.patches.first_cell[p];
  for (std::uint32_t row = first; row < first + state.patches.cell_count[p]; ++row) {
    out.push_back(state.gas_cells.density_code[row]);
    out.push_back(state.gas_cells.internal_energy_code[row]);
  }
  return out;
}

double maxDifference(const std::vector<double>& a, const std::vector<double>& b) {
  CHUI_REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<double>::infinity();
    }
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

// A distributed hierarchy driven through the bridge's production regrid.
struct Run {
  const MpiContext& mpi;
  std::array<double, 3> extent;
  core::SimulationState state;
  core::MemoryGovernor governor{core::MemoryGovernorPolicy{}};
  std::unique_ptr<wi::MhdRuntimeBridge> bridge;
  core::IntegratorState integrator{};
  wi::MhdDomainSpec domain;
  std::array<double, 4> x_key{1.0, 0.0, 0.0, 0.0};
  std::array<double, 4> y_key{};
  amr::PatchDescriptor x_descriptor{};  // X's owner only

  Run(const core::FrozenConfig& frozen, const MpiContext& context,
      const std::array<double, 3>& box, double pressure, bool twisted)
      : mpi(context), extent(box), state(makeRoot(box, pressure)),
        domain{{0.0, 0.0, 0.0}, box, core::BoundaryCondition::kPeriodic} {
    y_key = {1.0, 0.5 * extent[0], 0.0, 0.0};
    const MpiContext serial(false, 1, 0);
    const auto baseline = [this] {
      return core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
    };
    governor.setBaselineOwnedBytes(baseline());
    {
      // Replicated on every rank: seed and split the root into eight leaves.
      wi::MhdRuntimeBridge setup(frozen.config, serial, &governor, core::UnitSystem{});
      setup.ensureMagneticState(state, integrator, domain, true);
      if (twisted) setTwistedField(state, extent);
      (void)regrid(serial, setup, {refineOperation(find(state, key(state, 0U)))});
    }
    CHUI_REQUIRE(state.patches.size() == 8U);
    core::AmrPatchMigrationCommit commit{};
    commit.world_rank = mpi.worldRank();
    commit.magnetic_identity = wi::agreeMagneticMigrationIdentity(state, frozen.config, mpi);
    for (std::size_t p = 0; p < state.patches.size(); ++p) {
      const auto k = key(state, p);
      const int octant = (k[1] > 0.0 ? 1 : 0) + (k[2] > 0.0 ? 2 : 0) + (k[3] > 0.0 ? 4 : 0);
      state.patches.owning_rank[p] = static_cast<std::uint32_t>(mpi.worldRank());
      if (octant % mpi.worldSize() != mpi.worldRank()) {
        commit.outbound_local_patch_indices.push_back(static_cast<std::uint32_t>(p));
      }
    }
    if (mpi.worldSize() > 1) state.commitAmrPatchMigration(commit);
    governor.setBaselineOwnedBytes(baseline());
    bridge = std::make_unique<wi::MhdRuntimeBridge>(frozen.config, mpi, &governor, core::UnitSystem{});
    bridge->ensureMagneticState(state, integrator, domain, false);
    // Refine X (level 2 under it).
    const std::size_t x = find(state, x_key);
    if (x < state.patches.size()) {
      x_descriptor = amr::patchDescriptorFromStateRow(state, static_cast<std::uint32_t>(x));
      (void)apply({refineOperation(x)});
    } else {
      (void)apply({});
    }
    rebind();
  }

  amr::ProductionAmrRegridOperation refineOperation(std::size_t p) const {
    amr::ProductionAmrRegridOperation op{};
    op.kind = amr::AmrRegridOperationKind::kRefine;
    op.patch = amr::patchDescriptorFromStateRow(state, static_cast<std::uint32_t>(p));
    op.new_patch_ids = 8U;
    op.new_gas_cell_ids = 8U * k_cells;
    return op;
  }

  amr::ProductionAmrRegridOperation derefineXOperation() const {
    amr::ProductionAmrRegridOperation op{};
    op.kind = amr::AmrRegridOperationKind::kDerefine;
    op.patch = x_descriptor;
    op.new_gas_cell_ids = k_cells;
    return op;
  }

  // Collective over `context`; each rank lists the operations it owns.
  amr::ProductionAmrRegridSummary regrid(const MpiContext& context, wi::MhdRuntimeBridge& owner,
              const std::vector<amr::ProductionAmrRegridOperation>& operations) {
    std::uint64_t max_patch = 0U;
    std::uint64_t max_cell = 0U;
    for (const auto id : state.patches.patch_id) max_patch = std::max(max_patch, id);
    for (const auto id : state.gas_cells.gas_cell_id) max_cell = std::max(max_cell, id);
    max_patch = context.allreduceMaxUint64(max_patch);
    max_cell = context.allreduceMaxUint64(max_cell);
    amr::ProductionAmrRegridPlan plan{};
    for (const auto& op : operations) {
      plan.operations.push_back(op);
      plan.required_patch_ids += op.new_patch_ids;
      plan.required_gas_cell_ids += op.new_gas_cell_ids;
    }
    amr::ProductionAmrHydroOptions options{};
    options.adiabatic_index = k_gamma;
    options.regrid_memory_governor = &governor;
    const auto window = amr::rankStripedAmrRegridIdWindow(
        max_patch, max_cell, context.worldRank(), context.worldSize(), 16U, 16U * k_cells);
    return owner.applyMagnetizedRegridPlan(state, plan, window, options, 1.0);
  }

  amr::ProductionAmrRegridSummary apply(
      const std::vector<amr::ProductionAmrRegridOperation>& operations) {
    return regrid(mpi, *bridge, operations);
  }

  void rebind() { (void)bridge->stableTimeStep(state, integrator, domain, false); }

  // Lowest internal energy of any local cell.
  double minimumInternalEnergy() const {
    double minimum = std::numeric_limits<double>::infinity();
    for (std::size_t row = 0; row < state.cells.size(); ++row) {
      minimum = std::min(minimum, state.gas_cells.internal_energy_code[row]);
    }
    return minimum;
  }
};

// Relative mismatch between the faces of the level-1 leaf X that touch level-2
// or level-1 neighbours is covered by acceptMagnetizedRegrid; this measures
// divergence per leaf.
double maximumDivergence(const core::SimulationState& state) {
  double divergence = 0.0;
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    const auto lanes = faceLanes(state, p);
    const mhd::MhdPatchGeometry g = geometryOf(state, p);
    divergence = std::max(divergence, mhd::maxNormalizedFaceDivergence(
        g, lanes[0], lanes[1], lanes[2],
        mhd::magneticDivergenceNormalizer(g, lanes[0], lanes[1], lanes[2])));
  }
  return divergence;
}

void testMixedRefineAndDerefine(const MpiContext& mpi) {
  const core::FrozenConfig frozen = core::loadFrozenConfigFromString(k_config, "mhd_mixed_regrid");
  const std::array<double, 3> extent{1.0, 1.25, 1.5};  // non-cubic cells
  const MpiContext serial(false, 1, 0);
  const auto mixed = [](Run& run, bool derefine_first) {
    std::vector<amr::ProductionAmrRegridOperation> operations;
    if (run.x_descriptor.patch_id != 0U) operations.push_back(run.derefineXOperation());
    const std::size_t y = find(run.state, run.y_key);
    if (y < run.state.patches.size()) {
      operations.push_back(run.refineOperation(y));
      if (!derefine_first && operations.size() == 2U) std::swap(operations[0], operations[1]);
    }
    const core::SimulationState before = run.state;
    const auto summary = run.apply(operations);
    requireAll(run.mpi, summary.skipped_nonpositive_derefinements == 0U &&
                   run.mpi.allreduceSumUint64(summary.applied_derefinements) == 1U &&
                   run.mpi.allreduceSumUint64(summary.applied_refinements) == 1U,
               "mixed regrid did not apply one derefinement and one refinement");
    // Shared faces, coarse/fine flux sums and run-wide divergence.
    run.bridge->acceptMagnetizedRegrid(run.state, run.domain);
    wi::validateMagnetizedTopologyConservation(before, run.state, run.mpi, 1.0, 1.0e-12);
    run.rebind();
  };
  Run reference(frozen, serial, extent, 1.0, true);
  mixed(reference, true);
  // Eight level-1 leaves, Y replaced by eight level-2 leaves.
  CHUI_REQUIRE(reference.state.patches.size() == 15U);
  CHUI_REQUIRE(find(reference.state, reference.x_key) < reference.state.patches.size());
  CHUI_REQUIRE(find(reference.state, reference.y_key) == reference.state.patches.size());

  for (const bool derefine_first : {true, false}) {
    Run run(frozen, mpi, extent, 1.0, true);
    mixed(run, derefine_first);
    requireAll(mpi, mpi.allreduceSumUint64(run.state.patches.size()) == 15U,
               "mixed regrid produced the wrong leaf count");
    double face_difference = 0.0;
    double gas_difference = 0.0;
    bool found = true;
    for (std::size_t p = 0; p < run.state.patches.size(); ++p) {
      const std::size_t q = find(reference.state, key(run.state, p));
      if (q == reference.state.patches.size()) {
        found = false;
        continue;
      }
      const auto lanes = faceLanes(run.state, p);
      const auto expected = faceLanes(reference.state, q);
      for (std::size_t a = 0; a < 3U; ++a) {
        face_difference = std::max(face_difference, maxDifference(lanes[a], expected[a]));
      }
      gas_difference = std::max(gas_difference,
                                maxDifference(gasValues(run.state, p), gasValues(reference.state, q)));
    }
    const double divergence = maximumDivergence(run.state);
    std::cout << "rank " << mpi.worldRank() << " mixed derefine_first=" << derefine_first
              << ": face diff " << face_difference << ", gas diff " << gas_difference
              << ", divergence " << divergence << ", min u " << run.minimumInternalEnergy() << '\n';
    requireAll(mpi, found, "mixed regrid produced a leaf the one-rank run does not have");
    requireAll(mpi, divergence <= 1.0e-12, "mixed regrid divergence exceeds 1e-12");
    requireAll(mpi, run.minimumInternalEnergy() > 0.0, "mixed regrid left a non-positive cell");
    requireAll(mpi, face_difference <= 1.0e-13 && gas_difference <= 1.0e-13,
               "mixed regrid differs between rank counts or operation orders");
  }
}

// Adds to X's eight children the field of A_z = amplitude dy (-1)^I g(J) on the
// fine lattice of X, zero on X's boundary, so no flux through that boundary
// changes. B_x gains amplitude (-1)^I s(J) with s = +1, +1, -1, -1.
void addCellScaleField(Run& run, double amplitude) {
  constexpr std::size_t k_fine = 2U * k_leaf;
  const std::array<double, 4> g{-1.0, 0.0, 1.0, 0.0};
  for (std::size_t p = 0; p < run.state.patches.size(); ++p) {
    const auto k = key(run.state, p);
    if (k[0] != 2.0 || k[1] >= 0.5 * run.extent[0] || k[2] >= 0.5 * run.extent[1] ||
        k[3] >= 0.5 * run.extent[2]) {
      continue;
    }
    const std::size_t ox = k[1] > 0.0 ? k_leaf : 0U;
    const std::size_t oy = k[2] > 0.0 ? k_leaf : 0U;
    const mhd::MhdPatchGeometry geometry = geometryOf(run.state, p);
    const auto potential = [&](std::size_t i, std::size_t j) {
      const std::size_t gi = ox + i;
      const std::size_t gj = oy + j;
      if (gi == 0U || gj == 0U || gi == k_fine || gj == k_fine) return 0.0;
      return amplitude * geometry.dy_comoving * (gi % 2U == 0U ? 1.0 : -1.0) * g[gj % 4U];
    };
    for (const auto& record : run.state.magnetic_faces.patches) {
      if (record.patch_id != run.state.patches.patch_id[p]) continue;
      for (std::size_t kk = 0; kk < geometry.nz; ++kk) {
        for (std::size_t j = 0; j < geometry.ny; ++j) {
          for (std::size_t i = 0; i <= geometry.nx; ++i) {
            run.state.magnetic_faces.face_flux_x_comoving[record.flux_x_offset +
                geometry.faceIndexX(i, j, kk)] +=
                (potential(i, j + 1U) - potential(i, j)) * geometry.dz_comoving;
          }
        }
        for (std::size_t j = 0; j <= geometry.ny; ++j) {
          for (std::size_t i = 0; i < geometry.nx; ++i) {
            run.state.magnetic_faces.face_flux_y_comoving[record.flux_y_offset +
                geometry.faceIndexY(i, j, kk)] -=
                (potential(i + 1U, j) - potential(i, j)) * geometry.dz_comoving;
          }
        }
      }
    }
  }
}

void testColdDerefinementStaysPositive(const MpiContext& mpi) {
  const core::FrozenConfig frozen = core::loadFrozenConfigFromString(k_config, "mhd_cold_regrid");
  // Internal energy 0.015 against magnetic energy densities of order one.
  Run run(frozen, mpi, {1.0, 1.0, 1.0}, 0.01, false);
  addCellScaleField(run, 1.0);
  run.rebind();
  requireAll(mpi, maximumDivergence(run.state) <= 1.0e-12, "fixture field is not solenoidal");
  requireAll(mpi, run.minimumInternalEnergy() > 0.0, "fixture starts with a non-positive cell");
  // One plan: the derefinement that cannot be done, then a refinement of Y that
  // must still happen.
  std::vector<amr::ProductionAmrRegridOperation> operations;
  const bool owns_x = run.x_descriptor.patch_id != 0U;
  if (owns_x) operations.push_back(run.derefineXOperation());
  const std::size_t y = find(run.state, run.y_key);
  if (y < run.state.patches.size()) operations.push_back(run.refineOperation(y));
  std::vector<std::pair<std::array<double, 4>, std::array<std::vector<double>, 3>>> faces_before;
  std::vector<std::vector<double>> gas_before;
  for (std::size_t p = 0; p < run.state.patches.size(); ++p) {
    if (run.state.patches.level[p] != 2U) continue;
    faces_before.emplace_back(key(run.state, p), faceLanes(run.state, p));
    gas_before.push_back(gasValues(run.state, p));
  }
  const core::SimulationState before = run.state;
  const auto summary = run.apply(operations);
  run.bridge->acceptMagnetizedRegrid(run.state, run.domain);
  // REF G07: total energy within 1e-9.
  wi::validateMagnetizedTopologyConservation(before, run.state, run.mpi, 1.0, 1.0e-9);
  bool kept = true;
  for (std::size_t n = 0; n < faces_before.size(); ++n) {
    const std::size_t p = find(run.state, faces_before[n].first);
    kept = kept && p < run.state.patches.size() &&
        faceLanes(run.state, p) == faces_before[n].second && gasValues(run.state, p) == gas_before[n];
  }
  const double minimum = run.minimumInternalEnergy();
  std::cout << "rank " << mpi.worldRank() << " cold derefinement: min u " << minimum
            << ", skipped " << summary.skipped_nonpositive_derefinements << '\n';
  requireAll(mpi, minimum > 0.0, "derefinement committed a non-positive internal energy");
  requireAll(mpi, summary.skipped_nonpositive_derefinements == (owns_x ? 1U : 0U) &&
                 summary.applied_derefinements == 0U,
             "the inadmissible derefinement was not skipped and counted");
  requireAll(mpi, kept, "a skipped derefinement changed the fine leaves");
  requireAll(mpi, mpi.allreduceSumUint64(run.state.patches.size()) == 22U,
             "the rest of the plan was not applied");
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int exit_code = 0;
  {
    const MpiContext mpi;
    const std::string_view selected = argc > 1 ? argv[1] : "mixed";
    try {
      if (selected == "cold") {
        testColdDerefinementStaysPositive(mpi);
      } else {
        testMixedRefineAndDerefine(mpi);
      }
    } catch (const std::exception& error) {
      std::cerr << "rank " << mpi.worldRank() << ": " << error.what() << '\n';
      exit_code = 1;
    }
  }
  MPI_Finalize();
  return exit_code;
}
