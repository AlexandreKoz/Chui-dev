// CHUI Part 3 Checkpoint B — automatic production regrid and distributed
// composition transport.
// STATUS: written as source only. NOT RUN — USER-RESERVED.
//
// Invariants (exact up to roundoff unless stated):
//  1. Refine -> derefine of a patch carrying a composition sidecar (hybrid
//     species, two dust reservoirs, SGS energy) conserves mass, momentum,
//     total energy and EVERY composition lane total; each child inherits its
//     parent's lane mass fractions (piecewise-constant prolongation); the
//     derefined parent's lanes equal the sum of its children. Relative 1e-12.
//  2. The planner refines on the density/pressure jump indicator, derefines a
//     uniform octet, honours max_level, and blocks a refinement that would
//     break the 2:1 face balance with a (remote) coarser neighbour.
//  3. A regrid refused by memory admission leaves the hierarchy and the
//     composition sidecar bit-identical (no partial mutation).
//  4. Rank-striped id windows are disjoint and above the global maxima.
//  5. Distributed composition accumulator: a remote ghost donor is requested
//     by stable id, single-rank prepare() fails closed without its fractions,
//     inflow uses exactly the remote fractions, and a fine-side mirrored
//     transfer onto a REMOTE coarse cell becomes an outbound correction equal
//     and opposite to the local change (zero net lane change across ranks).
//  6. Black-hole and tracer host rows follow the cells through refine and
//     derefine (ADR-SIDECAR-HOST-001).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/amr/amr_sidecar_host_remap.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/composition_transport.hpp"
#include "../support/test_require.hpp"

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace hy = cosmosim::hydro;
namespace ph = cosmosim::physics;

constexpr double k_gamma = 5.0 / 3.0;

core::SimulationState makeRootState(bool jump) {
  core::SimulationState state;
  state.resizeCells(8U);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U, .morton_key = 1U,
                                  .origin_comov = {0.0, 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
                                  .cell_dims = {2U, 2U, 2U}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = 8U;
  state.patches.owning_rank[0] = 0;
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < 8U; ++row) {
    const std::size_t i = row % 2U;
    const std::size_t j = (row / 2U) % 2U;
    const std::size_t k = row / 4U;
    const double rho = jump && i == 1U ? 4.0 : 1.0;
    const double pressure = jump && i == 1U ? 2.0 : 1.0;
    state.cells.center_x_comoving[row] = 0.25 + 0.5 * static_cast<double>(i);
    state.cells.center_y_comoving[row] = 0.25 + 0.5 * static_cast<double>(j);
    state.cells.center_z_comoving[row] = 0.25 + 0.5 * static_cast<double>(k);
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] = rho * 0.125;
    state.gas_cells.gas_cell_id[row] = 100U + row;
    state.gas_cells.density_code[row] = rho;
    state.gas_cells.pressure_code[row] = pressure;
    state.gas_cells.internal_energy_code[row] = pressure / ((k_gamma - 1.0) * rho);
    state.gas_cells.velocity_x_peculiar[row] = 0.1 * static_cast<double>(row);
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma * pressure / rho);
    state.gas_cells.metal_mass_code[row] = 0.01 * (1.0 + static_cast<double>(row)) * state.cells.mass_code[row];
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 100U + row, .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  ph::enableGasComposition(state, ph::CompositionLayout::make({
      .network = ph::CompositionNetworkKind::kHybridLight,
      .dust = ph::CompositionDustKind::kTwoReservoirV1,
      .sgs_energy = true}), {});
  return state;
}

amr::ProductionAmrHydroOptions regridOptions(const core::SimulationState& state, core::MemoryGovernor& governor) {
  governor.setBaselineOwnedBytes(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
  amr::ProductionAmrHydroOptions options;
  options.adiabatic_index = k_gamma;
  options.regrid_memory_governor = &governor;
  return options;
}

std::vector<double> laneTotals(const core::SimulationState& state) {
  std::vector<double> totals(state.gas_composition.laneCount(), 0.0);
  for (std::size_t lane = 0; lane < totals.size(); ++lane) {
    for (const double v : state.gas_composition.lane(lane)) totals[lane] += v;
  }
  return totals;
}

bool close(double a, double b, double rel) {
  return std::abs(a - b) <= rel * std::max({1.0e-300, std::abs(a), std::abs(b)});
}

amr::ProductionAmrRegridPolicy jumpPolicy(amr::AmrRegridPassKind pass) {
  amr::ProductionAmrRegridPolicy policy;
  policy.criteria.use_mass_threshold = false;
  policy.criteria.use_jeans_condition = false;
  policy.criteria.use_particle_count = false;
  policy.criteria.use_gradient_indicator = true;
  policy.criteria.gradient_threshold = 0.5;
  policy.criteria.derefine_hysteresis = 0.5;
  policy.max_level = 3U;
  policy.pass = pass;
  return policy;
}

void testRefineDerefineConservesHydroAndComposition() {
  core::SimulationState state = makeRootState(true);
  const std::vector<double> lanes_before = laneTotals(state);
  // Give one row a distinct chemistry tag and dwell (restriction rule check).
  state.gas_composition.chemistry_model_tag[3] = 2U;
  state.gas_composition.model_dwell_years[3] = 5.0;
  core::MemoryGovernor governor;
  const auto plan = amr::planProductionAmrRegrid(state, {}, jumpPolicy(amr::AmrRegridPassKind::kRefineOnly));
  CHUI_REQUIRE(plan.operations.size() == 1U);
  CHUI_REQUIRE(plan.operations[0].kind == amr::AmrRegridOperationKind::kRefine);
  const auto window = amr::rankStripedAmrRegridIdWindow(1U, 107U, 0, 1, plan.required_patch_ids, plan.required_gas_cell_ids);
  const auto summary = amr::applyProductionAmrRegridPlan(state, plan, window, regridOptions(state, governor));
  CHUI_REQUIRE(summary.applied_refinements == 1U);
  CHUI_REQUIRE(state.patches.size() == 8U && state.cells.size() == 64U);
  CHUI_REQUIRE(std::abs(summary.mass_change_code) < 1.0e-13);
  CHUI_REQUIRE(std::abs(summary.momentum_x_change_code) < 1.0e-13);
  CHUI_REQUIRE(std::abs(summary.total_energy_change_code) < 1.0e-12);
  const std::vector<double> lanes_refined = laneTotals(state);
  for (std::size_t lane = 0; lane < lanes_before.size(); ++lane) {
    CHUI_REQUIRE(close(lanes_refined[lane], lanes_before[lane], 1.0e-12));
  }
  state.gas_composition.requireAlignedWith(state.gas_cells.gas_cell_id, "test refined alignment");

  // Uniformize so that every child allows derefinement, keeping lane totals.
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    state.gas_cells.density_code[row] = 2.0;
    state.gas_cells.pressure_code[row] = 1.0;
  }
  const auto deplan = amr::planProductionAmrRegrid(state, {}, jumpPolicy(amr::AmrRegridPassKind::kDerefineOnly));
  CHUI_REQUIRE(deplan.operations.size() == 1U);
  CHUI_REQUIRE(deplan.operations[0].kind == amr::AmrRegridOperationKind::kDerefine);
  CHUI_REQUIRE(deplan.operations[0].patch.patch_id == 1U);
  std::uint64_t max_cell = 0U;
  for (const auto id : state.gas_cells.gas_cell_id) max_cell = std::max(max_cell, id);
  const auto dewindow = amr::rankStripedAmrRegridIdWindow(9U, max_cell, 0, 1, 0U, deplan.required_gas_cell_ids);
  core::MemoryGovernor governor2;
  (void)amr::applyProductionAmrRegridPlan(state, deplan, dewindow, regridOptions(state, governor2));
  CHUI_REQUIRE(state.patches.size() == 1U && state.cells.size() == 8U);
  const std::vector<double> lanes_after = laneTotals(state);
  for (std::size_t lane = 0; lane < lanes_before.size(); ++lane) {
    CHUI_REQUIRE(close(lanes_after[lane], lanes_before[lane], 1.0e-12));
  }
  // Restriction metadata: most detailed tag survives, mu becomes unknown.
  bool saw_detailed = false;
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    saw_detailed = saw_detailed || state.gas_composition.chemistry_model_tag[row] == 2U;
    CHUI_REQUIRE(std::isnan(state.gas_composition.mean_molecular_weight[row]));
  }
  CHUI_REQUIRE(saw_detailed);
}

// Refining a large leaf conserves every lane: the check must not trip on the
// roundoff of its own summation over ~1e5 child rows.
void testLargeLeafRefineKeepsLaneInventory() {
  constexpr std::uint32_t side = 24U;
  constexpr std::uint32_t count = side * side * side;
  core::SimulationState state;
  state.resizeCells(count);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U, .morton_key = 1U,
                                  .origin_comov = {0.0, 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
                                  .cell_dims = {side, side, side}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = count;
  state.patches.owning_rank[0] = 0;
  std::vector<core::GasCellIdentityRecord> records;
  records.reserve(count);
  const double width = 1.0 / side;
  for (std::uint32_t row = 0; row < count; ++row) {
    state.cells.center_x_comoving[row] = (row % side + 0.5) * width;
    state.cells.center_y_comoving[row] = ((row / side) % side + 0.5) * width;
    state.cells.center_z_comoving[row] = (row / (side * side) + 0.5) * width;
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] = 0.1;
    state.gas_cells.gas_cell_id[row] = 100U + row;
    state.gas_cells.density_code[row] = 0.1 * count;
    state.gas_cells.pressure_code[row] = 1.0;
    state.gas_cells.internal_energy_code[row] = 1.0 / ((k_gamma - 1.0) * 0.1 * count);
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma / (0.1 * count));
    state.gas_cells.metal_mass_code[row] = 0.001;
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 100U + row, .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  ph::enableGasComposition(state, ph::CompositionLayout::make({
      .network = ph::CompositionNetworkKind::kHybridLight,
      .dust = ph::CompositionDustKind::kTwoReservoirV1,
      .sgs_energy = true}), {});
  // Long double totals: an independent, more accurate reference than the code's.
  const auto totals = [](const core::SimulationState& s) {
    std::vector<long double> sums(s.gas_composition.laneCount(), 0.0L);
    for (std::size_t lane = 0; lane < sums.size(); ++lane) {
      for (const double v : s.gas_composition.lane(lane)) sums[lane] += v;
    }
    return sums;
  };
  const auto before = totals(state);
  core::MemoryGovernor governor;
  (void)amr::refineProductionPatchInSimulationState(state, root, regridOptions(state, governor));
  CHUI_REQUIRE(state.cells.size() == 8U * count);
  const auto after = totals(state);
  for (std::size_t lane = 0; lane < before.size(); ++lane) {
    CHUI_REQUIRE(close(static_cast<double>(after[lane]), static_cast<double>(before[lane]), 1.0e-13));
  }
}

void testMemoryRefusalLeavesStateUntouched() {
  core::SimulationState state = makeRootState(true);
  const std::vector<double> lanes_before = laneTotals(state);
  const std::vector<std::uint64_t> ids_before(state.gas_cells.gas_cell_id.begin(), state.gas_cells.gas_cell_id.end());
  const auto plan = amr::planProductionAmrRegrid(state, {}, jumpPolicy(amr::AmrRegridPassKind::kRefineOnly));
  const std::uint64_t baseline = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
  core::MemoryGovernor tight(core::MemoryGovernorPolicy{.hard_limit_bytes = baseline + 64U});
  const auto window = amr::rankStripedAmrRegridIdWindow(1U, 107U, 0, 1, plan.required_patch_ids, plan.required_gas_cell_ids);
  bool refused = false;
  try {
    (void)amr::applyProductionAmrRegridPlan(state, plan, window, regridOptions(state, tight));
  } catch (const core::MemoryAdmissionError&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(state.cells.size() == 8U && state.patches.size() == 1U);
  CHUI_REQUIRE(std::equal(ids_before.begin(), ids_before.end(), state.gas_cells.gas_cell_id.begin()));
  const std::vector<double> lanes_after = laneTotals(state);
  for (std::size_t lane = 0; lane < lanes_before.size(); ++lane) {
    CHUI_REQUIRE(lanes_after[lane] == lanes_before[lane]);
  }
}

void testBalanceAndMaxLevel() {
  core::SimulationState state = makeRootState(true);
  // A remote coarser neighbour (level 0) next to a local level-1 patch blocks
  // refinement of the local patch (would create a 2-level jump).
  amr::writePatchDescriptorToStateRow(state, 0U, amr::PatchDescriptor{
      .patch_id = 1U, .parent_patch_id = 0U, .level = 1U, .morton_key = 1U,
      .origin_comov = {0.0, 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0}, .cell_dims = {2U, 2U, 2U}});
  const amr::PatchDescriptor remote{.patch_id = 77U, .parent_patch_id = 0U, .level = 0U, .morton_key = 9U,
                                    .origin_comov = {1.0, 0.0, 0.0}, .extent_comov = {2.0, 2.0, 2.0},
                                    .cell_dims = {2U, 2U, 2U}};
  const auto blocked = amr::planProductionAmrRegrid(
      state, std::span<const amr::PatchDescriptor>(&remote, 1U), jumpPolicy(amr::AmrRegridPassKind::kRefineOnly));
  CHUI_REQUIRE(blocked.operations.empty() && blocked.blocked_by_balance == 1U);
  auto capped = jumpPolicy(amr::AmrRegridPassKind::kRefineOnly);
  capped.max_level = 1U;
  const auto at_max = amr::planProductionAmrRegrid(state, {}, capped);
  CHUI_REQUIRE(at_max.operations.empty() && at_max.blocked_by_max_level == 1U);
}

void testRankStripedWindowsAreDisjoint() {
  const auto w0 = amr::rankStripedAmrRegridIdWindow(100U, 5000U, 0, 4, 16U, 512U);
  const auto w3 = amr::rankStripedAmrRegridIdWindow(100U, 5000U, 3, 4, 16U, 512U);
  CHUI_REQUIRE(w0.first_patch_id == 101U && w0.first_gas_cell_id == 5001U);
  CHUI_REQUIRE(w3.first_patch_id == 101U + 3U * 16U && w3.first_gas_cell_id == 5001U + 3U * 512U);
}

// Order A15: new cell IDs never reach the upper half of the range, which belongs
// to particles born during a run. A particle ID just below 2^63 raises the
// global maximum there, so the window is refused instead of crossing over.
void testWindowNeverEntersGeneratedIdHalf() {
  constexpr std::uint64_t k_half = std::uint64_t{1} << 63U;
  const auto last = amr::rankStripedAmrRegridIdWindow(1U, k_half - 1U - 4U * 512U, 3, 4, 16U, 512U);
  CHUI_REQUIRE(last.first_gas_cell_id + last.gas_cell_id_count == k_half);
  for (const std::uint64_t global_max : {k_half - 1U, k_half - 2U, k_half - 4U * 512U}) {
    for (int rank = 0; rank < 4; ++rank) {
      bool refused = false;
      try {
        static_cast<void>(amr::rankStripedAmrRegridIdWindow(1U, global_max, rank, 4, 16U, 512U));
      } catch (const std::overflow_error&) {
        refused = true;
      }
      CHUI_REQUIRE(refused);
    }
  }
}

// Root patches A = [0,1)^3 (refined and derefined) and B = [1,2)x[0,1)^2, with
// hosted black holes and tracers in both and one hostless tracer.
core::SimulationState makeHostedState() {
  core::SimulationState state = makeRootState(false);
  state.gas_composition = {};
  state.resizeCells(16U);
  state.resizePatches(2U);
  const amr::PatchDescriptor b{.patch_id = 2U, .parent_patch_id = 0U, .level = 0U, .morton_key = 2U,
                               .origin_comov = {1.0, 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
                               .cell_dims = {2U, 2U, 2U}};
  amr::writePatchDescriptorToStateRow(state, 1U, b);
  state.patches.first_cell[1] = 8U;
  state.patches.cell_count[1] = 8U;
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < 16U; ++row) {
    if (row >= 8U) {
      state.cells.center_x_comoving[row] = 1.25 + 0.5 * static_cast<double>(row % 2U);
      state.cells.center_y_comoving[row] = 0.25 + 0.5 * static_cast<double>((row / 2U) % 2U);
      state.cells.center_z_comoving[row] = 0.25 + 0.5 * static_cast<double>((row - 8U) / 4U);
      state.cells.patch_index[row] = 1U;
      state.cells.mass_code[row] = 0.125;
      state.gas_cells.gas_cell_id[row] = 100U + row;
      state.gas_cells.density_code[row] = 1.0;
      state.gas_cells.pressure_code[row] = 1.0;
      state.gas_cells.internal_energy_code[row] = 1.0 / (k_gamma - 1.0);
      state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma);
    }
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 100U + row, .parent_particle_id = std::nullopt,
        .owning_patch_id = row < 8U ? 1U : 2U, .local_cell_row = row % 8U});
  }
  for (std::uint32_t row = 0; row < 16U; ++row) records[row].local_cell_row = row;
  state.gas_cell_identity.assign(std::move(records));

  // Black holes: in B (kept), in A inside its host, in A outside its host.
  // Tracers: in A inside its host, hostless.
  const std::array<std::array<double, 3>, 5> position{{
      {1.6, 0.6, 0.6}, {0.4, 0.1, 0.3}, {0.9, 0.1, 0.1}, {0.6, 0.6, 0.9}, {0.2, 0.2, 0.2}}};
  state.resizeParticles(5U);
  for (std::uint32_t i = 0; i < 5U; ++i) {
    state.particles.position_x_comoving[i] = position[i][0];
    state.particles.position_y_comoving[i] = position[i][1];
    state.particles.position_z_comoving[i] = position[i][2];
    state.particles.mass_code[i] = 1.0;
    state.particle_sidecar.particle_id[i] = 900U + i;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(
        i < 3U ? core::ParticleSpecies::kBlackHole : core::ParticleSpecies::kTracer);
  }
  state.species.count_by_species = {};
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kBlackHole)] = 3U;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kTracer)] = 2U;
  state.black_holes.resize(3U);
  state.tracers.resize(2U);
  const std::array<std::uint32_t, 3> hole_hosts{15U, 0U, 0U};  // B's last cell; A's cell 0
  for (std::uint32_t b_row = 0; b_row < 3U; ++b_row) {
    state.black_holes.particle_index[b_row] = b_row;
    state.black_holes.host_cell_index[b_row] = hole_hosts[b_row];
  }
  state.tracers.particle_index[0] = 3U;
  state.tracers.host_cell_index[0] = 7U;  // A's cell (1,1,1)
  state.tracers.particle_index[1] = 4U;
  state.tracers.host_cell_index[1] = core::kInvalidGasCellRow;
  state.rebuildSpeciesIndex();
  return state;
}

bool hostCentreIs(const core::SimulationState& state, std::uint32_t row, double x, double y, double z) {
  return row < state.cells.size() && close(state.cells.center_x_comoving[row], x, 1.0e-12) &&
      close(state.cells.center_y_comoving[row], y, 1.0e-12) && close(state.cells.center_z_comoving[row], z, 1.0e-12);
}

void testRegridMovesSidecarHostLinks() {
  core::SimulationState state = makeHostedState();
  CHUI_REQUIRE(state.validateOwnershipInvariants());
  const amr::PatchDescriptor a = amr::patchDescriptorFromStateRow(state, 0U);

  // A replacement topology that covers nothing is refused without mutation.
  bool refused = false;
  try {
    (void)amr::planSidecarHostRemap(state, core::SimulationState{});
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHUI_REQUIRE(refused && state.black_holes.host_cell_index[0] == 15U);

  core::MemoryGovernor governor;
  (void)amr::refineProductionPatchInSimulationState(state, a, regridOptions(state, governor));
  CHUI_REQUIRE(state.cells.size() == 72U);
  const auto& holes = state.black_holes.host_cell_index;
  // The host in the untouched patch keeps its identity although its row moved.
  CHUI_REQUIRE(holes[0] != 15U && state.gas_cells.gas_cell_id[holes[0]] == 115U);
  // A split host: the child holding the particle, else the nearest child.
  CHUI_REQUIRE(hostCentreIs(state, holes[1], 0.375, 0.125, 0.375));
  CHUI_REQUIRE(hostCentreIs(state, holes[2], 0.375, 0.125, 0.125));
  CHUI_REQUIRE(hostCentreIs(state, state.tracers.host_cell_index[0], 0.625, 0.625, 0.875));
  CHUI_REQUIRE(state.tracers.host_cell_index[1] == core::kInvalidGasCellRow);
  CHUI_REQUIRE(state.validateOwnershipInvariants());

  core::MemoryGovernor second;
  (void)amr::derefineProductionPatchInSimulationState(state, a, regridOptions(state, second));
  CHUI_REQUIRE(state.cells.size() == 16U);
  CHUI_REQUIRE(state.gas_cells.gas_cell_id[holes[0]] == 115U);
  CHUI_REQUIRE(hostCentreIs(state, holes[1], 0.25, 0.25, 0.25));
  CHUI_REQUIRE(hostCentreIs(state, holes[2], 0.25, 0.25, 0.25));
  CHUI_REQUIRE(hostCentreIs(state, state.tracers.host_cell_index[0], 0.75, 0.75, 0.75));
  CHUI_REQUIRE(state.tracers.host_cell_index[1] == core::kInvalidGasCellRow);
}

// The host lookup must follow cell geometry, not row order: derefinement returns
// hosts to a parent patch whose rows are stored z-fastest.
void testRegridHostRemapFollowsGeometryNotRowOrder() {
  core::SimulationState state = makeHostedState();
  for (const auto& [a, b] : {std::pair<std::uint32_t, std::uint32_t>{1U, 4U}, {3U, 6U}}) {
    std::swap(state.cells.center_x_comoving[a], state.cells.center_x_comoving[b]);
    std::swap(state.cells.center_z_comoving[a], state.cells.center_z_comoving[b]);
  }
  state.black_holes.host_cell_index[2] = 4U;  // now the cell at (0.75, 0.25, 0.25)
  const amr::PatchDescriptor a = amr::patchDescriptorFromStateRow(state, 0U);
  core::MemoryGovernor governor;
  (void)amr::refineProductionPatchInSimulationState(state, a, regridOptions(state, governor));
  const auto& holes = state.black_holes.host_cell_index;
  CHUI_REQUIRE(hostCentreIs(state, holes[2], 0.875, 0.125, 0.125));
  core::MemoryGovernor second;
  (void)amr::derefineProductionPatchInSimulationState(state, a, regridOptions(state, second));
  CHUI_REQUIRE(hostCentreIs(state, holes[2], 0.75, 0.25, 0.25));
}

// Minimal two-cell geometry with one imported ghost (slot 0) beyond cell 1.
hy::HydroPatchGeometry twoCellGeometry(hy::HydroFluxRegisterFaceRole role, std::uint64_t coarse_id) {
  hy::HydroPatchGeometry g;
  g.nx = 2U; g.ny = 1U; g.nz = 1U;
  g.cell_width_x_comoving = 0.5; g.cell_width_y_comoving = 1.0; g.cell_width_z_comoving = 1.0;
  g.cell_volume_comoving = 0.5;
  g.faces.push_back(hy::HydroFace{.owner_cell = 0, .neighbor_cell = 1, .area_comoving = 1.0});
  g.faces.push_back(hy::HydroFace{.owner_cell = 1, .neighbor_cell = 2, .ghost_cell_slot = 0, .area_comoving = 1.0});
  g.ghost_cells.push_back(hy::HydroGhostCell{.owner_real_cell = 1, .source_real_cell = 1, .ghost_cell = 2,
                                            .ghost_slot = 0, .boundary_kind = hy::HydroBoundaryKind::kImportedMpi});
  g.flux_register_faces.resize(2);
  g.flux_register_faces[1].role = role;
  g.flux_register_faces[1].coarse_gas_cell_id = coarse_id;
  return g;
}

void testDistributedCompositionAccumulator() {
  core::SimulationState state = makeRootState(false);
  const std::size_t lanes = state.gas_composition.laneCount();
  std::vector<std::uint32_t> dense{0U, 1U};
  const std::vector<std::uint64_t> remote_origin{9999U};  // not local
  // (a) inflow from a remote same-level ghost donor.
  {
    const auto g = twoCellGeometry(hy::HydroFluxRegisterFaceRole::kNone, 0U);
    ph::CompositionFluxAccumulator accumulator(state);
    accumulator.beginAdvance(g, dense, remote_origin);
    accumulator.recordFaceMassTransfer(1, 1, hy::k_invalid_cell_index, -1.0e-3);  // ghost -> cell 1
    accumulator.endAdvance();
    CHUI_REQUIRE(accumulator.requiredRemoteDonorIds() == std::vector<std::uint64_t>{9999U});
    bool refused = false;
    try { accumulator.prepare(state); } catch (const std::runtime_error&) { refused = true; }
    CHUI_REQUIRE(refused);
  }
  {
    const auto g = twoCellGeometry(hy::HydroFluxRegisterFaceRole::kNone, 0U);
    ph::CompositionFluxAccumulator accumulator(state);
    accumulator.beginAdvance(g, dense, remote_origin);
    accumulator.recordFaceMassTransfer(1, 1, hy::k_invalid_cell_index, -1.0e-3);
    accumulator.endAdvance();
    std::vector<double> fractions(lanes, 0.0);
    fractions[0] = 1.0;  // pure lane-0 donor: inflow must add only to lane 0
    const std::vector<std::uint64_t> ids{9999U};
    accumulator.setRemoteDonorFractions(ids, fractions, lanes);
    const double lane0_before = state.gas_composition.value(0U, 1U);
    const double lane1_before = state.gas_composition.value(1U, 1U);
    accumulator.prepareDeferred(state);
    CHUI_REQUIRE(accumulator.outboundRemoteCorrections().empty());
    // Production order: the accepted hydro mass is final before
    // validatePrepared() (Pass 19 legacy gain check uses it).
    state.cells.mass_code[1] += 1.0e-3;
    accumulator.validatePrepared(state);
    (void)accumulator.commit(state);
    // Reconciliation rescales by (m + dm)/(m + dm) == 1 here.
    CHUI_REQUIRE(close(state.gas_composition.value(0U, 1U), lane0_before + 1.0e-3, 1.0e-12));
    CHUI_REQUIRE(close(state.gas_composition.value(1U, 1U), lane1_before, 1.0e-12));
  }
  // (b) fine-side mirrored transfer onto a REMOTE coarse cell 8888.
  {
    core::SimulationState fresh = makeRootState(false);
    const auto g = twoCellGeometry(hy::HydroFluxRegisterFaceRole::kFine, 8888U);
    ph::CompositionFluxAccumulator accumulator(fresh);
    accumulator.beginAdvance(g, dense, remote_origin);
    const double dm = 2.0e-4;  // fine cell 1 -> remote coarse cell
    accumulator.recordFaceMassTransfer(1, 1, hy::k_invalid_cell_index, dm);
    accumulator.endAdvance();
    const std::vector<std::uint64_t> needed = accumulator.requiredRemoteDonorIds();
    CHUI_REQUIRE(std::find(needed.begin(), needed.end(), 8888U) != needed.end());
    accumulator.setRemoteDonorFractions({}, {}, lanes);  // donor is local (outflow)
    std::vector<double> local_before(lanes);
    for (std::size_t l = 0; l < lanes; ++l) local_before[l] = fresh.gas_composition.value(l, 1U);
    accumulator.prepareDeferred(fresh);
    const auto& outbound = accumulator.outboundRemoteCorrections();
    CHUI_REQUIRE(outbound.size() == 1U && outbound[0].gas_cell_id == 8888U);
    fresh.cells.mass_code[1] -= dm;  // accepted hydro mass first (production order)
    accumulator.validatePrepared(fresh);
    (void)accumulator.commit(fresh);
    for (std::size_t l = 0; l < lanes; ++l) {
      const double local_change = fresh.gas_composition.value(l, 1U) - local_before[l];
      CHUI_REQUIRE(std::abs(local_change + outbound[0].lane_delta_code[l]) <=
                   1.0e-12 * std::max(1.0e-300, std::abs(outbound[0].lane_delta_code[l])) + 1.0e-18);
    }
  }
}

// R1 (A03): physics-aware indicators in the production planner.
//  * metallicity, species and vorticity interfaces are OPTIONAL requests;
//  * the cooling length is MANDATORY and blocks derefinement inside the
//    hysteresis band; a zero budget truncates and REPORTS a mandatory request;
//  * each indicator is inactive (no request) for uniform data.
amr::ProductionAmrRegridPolicy physicsPolicy(amr::AmrRegridPassKind pass) {
  amr::ProductionAmrRegridPolicy policy = jumpPolicy(pass);
  policy.criteria.use_gradient_indicator = false;
  return policy;
}

void makeUniform(core::SimulationState& state) {
  for (std::uint32_t row = 0; row < 8U; ++row) {
    state.gas_cells.metal_mass_code[row] = 0.01 * state.cells.mass_code[row];
    state.gas_cells.velocity_x_peculiar[row] = 0.0;
  }
}

void testPhysicsIndicators() {
  {  // metallicity interface (row-dependent Z in makeRootState)
    core::SimulationState state = makeRootState(false);
    auto policy = physicsPolicy(amr::AmrRegridPassKind::kRefineOnly);
    policy.physics.metallicity_jump = 0.5;
    const auto plan = amr::planProductionAmrRegrid(state, {}, policy);
    CHUI_REQUIRE(plan.operations.size() == 1U && plan.optional_refine_requests == 1U &&
                 plan.mandatory_refine_requests == 0U);
    makeUniform(state);
    CHUI_REQUIRE(amr::planProductionAmrRegrid(state, {}, policy).operations.empty());
  }
  {  // vorticity: shear v_y(x) gives curl_z = dv_y/dx
    core::SimulationState state = makeRootState(false);
    makeUniform(state);
    auto policy = physicsPolicy(amr::AmrRegridPassKind::kRefineOnly);
    policy.physics.vorticity = 0.1;
    CHUI_REQUIRE(amr::planProductionAmrRegrid(state, {}, policy).operations.empty());
    for (std::uint32_t row = 0; row < 8U; ++row) {
      state.gas_cells.velocity_y_peculiar[row] = (row % 2U == 1U) ? 0.5 : 0.0;  // |w| dx / c_s ~ 0.39
    }
    const auto plan = amr::planProductionAmrRegrid(state, {}, policy);
    CHUI_REQUIRE(plan.operations.size() == 1U && plan.optional_refine_requests == 1U);
  }
  {  // species interface on the hybrid composition sidecar
    core::SimulationState state = makeRootState(false);
    makeUniform(state);
    auto policy = physicsPolicy(amr::AmrRegridPassKind::kRefineOnly);
    // Initial species fractions differ by <~0.06 (metallicity-dependent H/He
    // split from makeRootState); 0.15 separates that from the 0.3 jump below.
    policy.physics.species_jump = 0.15;
    CHUI_REQUIRE(amr::planProductionAmrRegrid(state, {}, policy).operations.empty());
    const auto& d = state.gas_composition.descriptor();
    CHUI_REQUIRE(d.species_lane_count > 0U);
    double gas = 0.0;
    for (std::uint32_t l = 0; l < d.element_lane_count; ++l) gas += state.gas_composition.value(d.element_lane_begin + l, 0U);
    state.gas_composition.lane(d.species_lane_begin)[0] += 0.3 * gas;  // indicator only; not conservation data
    CHUI_REQUIRE(amr::planProductionAmrRegrid(state, {}, policy).optional_refine_requests == 1U);
  }
  {  // cooling length (mandatory) and its derefinement guard
    core::SimulationState state = makeRootState(false);
    makeUniform(state);
    std::vector<double> t_cool(8U, std::numeric_limits<double>::infinity());
    auto policy = physicsPolicy(amr::AmrRegridPassKind::kRefineOnly);
    policy.physics.cooling_length_cells = 4.0;
    policy.physics.cooling_time_code = t_cool;
    CHUI_REQUIRE(amr::planProductionAmrRegrid(state, {}, policy).operations.empty());
    // c_s t_cool = 0.5 dx  => resolution 4 dx / (0.5 dx) = 8 > 1: refine.
    const double cs = state.gas_cells.sound_speed_code[3];
    t_cool[3] = 0.5 * 0.5 / cs;
    policy.physics.cooling_time_code = t_cool;
    const auto plan = amr::planProductionAmrRegrid(state, {}, policy);
    CHUI_REQUIRE(plan.operations.size() == 1U && plan.mandatory_refine_requests == 1U);
    policy.max_operations = 0U;
    const auto starved = amr::planProductionAmrRegrid(state, {}, policy);
    CHUI_REQUIRE(starved.operations.size() == 1U);
    CHUI_REQUIRE(starved.mandatory_truncated_by_budget == 0U);
    CHUI_REQUIRE(starved.optional_truncated_by_budget == 0U);
    // A hard criterion at max_level is reported explicitly rather than being
    // confused with an optional resource-budget truncation.
    policy.max_level = 0U;
    const auto capped = amr::planProductionAmrRegrid(state, {}, policy);
    CHUI_REQUIRE(capped.operations.empty());
    CHUI_REQUIRE(capped.mandatory_blocked_by_max_level == 1U);
    // Missing per-row cooling times are an error, not a silent no-op.
    policy.physics.cooling_time_code = {};
    bool refused = false;
    try { (void)amr::planProductionAmrRegrid(state, {}, policy); } catch (const std::invalid_argument&) { refused = true; }
    CHUI_REQUIRE(refused);
  }
}

// A33: one optional budget over all blocks must keep the planner's ranking,
// not the patch ID.
void testOneBudgetKeepsBenefitRanking() {
  core::SimulationState state;
  state.resizeCells(16U);
  state.resizePatches(2U);
  std::vector<core::GasCellIdentityRecord> identity;
  for (std::uint32_t p = 0U; p < 2U; ++p) {
    amr::writePatchDescriptorToStateRow(state, p, {.patch_id = p + 1U, .parent_patch_id = 0U, .level = 0U,
        .morton_key = p, .origin_comov = {static_cast<double>(p), 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
        .cell_dims = {2U, 2U, 2U}});
    state.patches.first_cell[p] = 8U * p;
    state.patches.cell_count[p] = 8U;
    state.patches.owning_rank[p] = 0U;
    for (std::uint32_t r = 0U; r < 8U; ++r) {
      const std::uint32_t row = 8U * p + r;
      const std::uint32_t i = r % 2U;
      // Patch 2 has the much bigger metallicity jump.
      const double metallicity = i == 1U ? (p == 0U ? 0.03 : 0.30) : 0.01;
      state.cells.center_x_comoving[row] = p + 0.25 + 0.5 * i;
      state.cells.center_y_comoving[row] = 0.25 + 0.5 * ((r / 2U) % 2U);
      state.cells.center_z_comoving[row] = 0.25 + 0.5 * (r / 4U);
      state.cells.patch_index[row] = p;
      state.cells.mass_code[row] = 0.125;
      state.gas_cells.gas_cell_id[row] = 100U + row;
      state.gas_cells.density_code[row] = 1.0;
      state.gas_cells.pressure_code[row] = 1.0;
      state.gas_cells.internal_energy_code[row] = 1.5;
      state.gas_cells.metal_mass_code[row] = metallicity * 0.125;
      identity.push_back({.gas_cell_id = 100U + row, .parent_particle_id = std::nullopt,
                          .owning_patch_id = p + 1U, .local_cell_row = row});
    }
  }
  state.gas_cell_identity.assign(std::move(identity));

  amr::ProductionAmrRegridPolicy policy;
  policy.criteria.use_mass_threshold = false;
  policy.criteria.use_jeans_condition = false;
  policy.criteria.use_particle_count = false;
  policy.criteria.use_gradient_indicator = false;
  policy.physics.metallicity_jump = 0.005;
  policy.max_level = 2;
  policy.pass = amr::AmrRegridPassKind::kRefineOnly;
  const auto unlimited = std::numeric_limits<std::uint64_t>::max();
  policy.optional_control = {.enabled = true, .benefit_floor = 1.0, .memory_budget_bytes = unlimited,
      .estimated_bytes_per_cell = 1U, .cell_step_budget = unlimited, .mpi_face_cell_budget = unlimited,
      .churn_cell_budget = unlimited};
  policy.max_operations = std::numeric_limits<std::size_t>::max();

  const auto all = amr::planProductionAmrRegrid(state, {}, policy);
  CHUI_REQUIRE(all.optional_candidates.size() == 2U);
  const std::vector<std::uint64_t> admitted =
      amr::selectProductionAmrOptionalPatchIds(all.optional_candidates, 1U, true);
  policy.restrict_optional_patch_ids = true;
  policy.admitted_optional_patch_ids = admitted;
  const auto plan = amr::planProductionAmrRegrid(state, {}, policy);
  CHUI_REQUIRE(plan.operations.size() == 1U);
  CHUI_REQUIRE(plan.operations.front().patch.patch_id == 2U);

  // Forced first, then benefit per cell-step, churn and ID; gather order is irrelevant.
  const std::vector<amr::ProductionAmrOptionalRank> ranks{
      {.patch_id = 4U, .benefit = 9.0, .incremental_cell_steps = 1U},
      {.patch_id = 3U, .benefit = 2.0, .incremental_cell_steps = 1U, .forced = 1U},
      {.patch_id = 2U, .benefit = 9.0, .incremental_cell_steps = 1U},
      {.patch_id = 1U, .benefit = 3.0, .incremental_cell_steps = 1U}};
  CHUI_REQUIRE((amr::selectProductionAmrOptionalPatchIds(ranks, 2U, true) == std::vector<std::uint64_t>{2U, 3U}));
  CHUI_REQUIRE((amr::selectProductionAmrOptionalPatchIds(ranks, 2U, false) == std::vector<std::uint64_t>{1U, 2U}));
}

// A33: a jump that sits exactly on a patch face must be flagged, whether the
// other patch is on this rank or another one.
void testJumpOnPatchFaceIsFlagged() {
  const auto make = [](std::initializer_list<std::uint32_t> patches) {
    core::SimulationState state;
    state.resizeCells(8U * patches.size());
    state.resizePatches(patches.size());
    std::vector<core::GasCellIdentityRecord> identity;
    std::uint32_t slot = 0U;
    for (const std::uint32_t p : patches) {
      amr::writePatchDescriptorToStateRow(state, slot, {.patch_id = p + 1U, .parent_patch_id = 0U, .level = 0U,
          .morton_key = p, .origin_comov = {static_cast<double>(p), 0.0, 0.0},
          .extent_comov = {1.0, 1.0, 1.0}, .cell_dims = {2U, 2U, 2U}});
      state.patches.first_cell[slot] = 8U * slot;
      state.patches.cell_count[slot] = 8U;
      state.patches.owning_rank[slot] = 0U;
      for (std::uint32_t r = 0U; r < 8U; ++r) {
        const std::uint32_t row = 8U * slot + r;
        state.cells.center_x_comoving[row] = p + 0.25 + 0.5 * (r % 2U);
        state.cells.center_y_comoving[row] = 0.25 + 0.5 * ((r / 2U) % 2U);
        state.cells.center_z_comoving[row] = 0.25 + 0.5 * (r / 4U);
        state.cells.patch_index[row] = slot;
        state.cells.mass_code[row] = 0.125;
        state.gas_cells.gas_cell_id[row] = 100U + 8U * p + r;
        state.gas_cells.density_code[row] = p == 0U ? 1.0 : 3.0;  // uniform inside each patch
        state.gas_cells.pressure_code[row] = 1.0;
        state.gas_cells.internal_energy_code[row] = 1.5;
        identity.push_back({.gas_cell_id = 100U + 8U * p + r, .parent_particle_id = std::nullopt,
                            .owning_patch_id = p + 1U, .local_cell_row = row});
      }
      ++slot;
    }
    state.gas_cell_identity.assign(std::move(identity));
    return state;
  };
  amr::ProductionAmrRegridPolicy policy;
  policy.criteria.use_mass_threshold = false;
  policy.criteria.use_jeans_condition = false;
  policy.criteria.use_particle_count = false;
  policy.criteria.use_gradient_indicator = true;
  policy.criteria.gradient_threshold = 0.5;
  policy.max_level = 2;
  policy.pass = amr::AmrRegridPassKind::kRefineOnly;

  // Both patches on one rank.
  const auto both = amr::planProductionAmrRegrid(make({0U, 1U}), {}, policy);
  CHUI_REQUIRE(both.operations.size() == 2U);

  // One patch per rank: the other rank's boundary cells come through the policy.
  const auto left = make({0U});
  const auto right = make({1U});
  CHUI_REQUIRE(amr::planProductionAmrRegrid(left, {}, policy).operations.empty());
  std::vector<double> face_cells;
  amr::appendProductionAmrFaceCells(right, policy, face_cells);
  CHUI_REQUIRE(face_cells.size() ==
               amr::countProductionAmrFaceCells(right) * amr::productionAmrFaceCellStride(right, policy));
  policy.remote_face_cells = face_cells;
  const auto remote = amr::planProductionAmrRegrid(left, {}, policy);
  CHUI_REQUIRE(remote.operations.size() == 1U);
}

// A33: the reservation must cover every copy alive during the allgather
// (send, result, gathered and receive buffer), on any rank count.
void testFaceExchangeReservationCoversTransport() {
  constexpr std::size_t stride = 12U;
  constexpr std::uint64_t local = 1000U;
  for (const std::uint64_t ranks : {1U, 2U, 4U, 64U}) {
    const std::uint64_t global = ranks * local;
    CHUI_REQUIRE(amr::productionAmrFaceExchangeBytes(local, global, stride) >=
                 (3U * global + local) * stride * sizeof(double));
  }
}

}  // namespace

int main() {
  testFaceExchangeReservationCoversTransport();
  testJumpOnPatchFaceIsFlagged();
  testOneBudgetKeepsBenefitRanking();
  testPhysicsIndicators();
  testRefineDerefineConservesHydroAndComposition();
  testLargeLeafRefineKeepsLaneInventory();
  testMemoryRefusalLeavesStateUntouched();
  testBalanceAndMaxLevel();
  testRankStripedWindowsAreDisjoint();
  testWindowNeverEntersGeneratedIdHalf();
  testRegridMovesSidecarHostLinks();
  testRegridHostRemapFollowsGeometryNotRowOrder();
  testDistributedCompositionAccumulator();
  return 0;
}
