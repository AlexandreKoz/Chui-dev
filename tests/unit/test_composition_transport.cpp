// CHUI Part 2 — conservative composition advection (NOT RUN — USER-RESERVED).
//
// Invariants:
//  * uniform-velocity / uniform-pressure contact on a periodic 4-cell patch
//    (HLLC exact => donor cell): every element lane moves with dm * X_donor,
//    crossing the periodic box face exactly like an interior face;
//  * every lane is globally conserved to round-off;
//  * after commit the composition mass equals the hydro cell mass
//    (consistency: sum_s X_s = 1) — no reconciliation mass needed;
//  * application is independent of record order (step-start donors);
//  * an imported MPI ghost refuses (Part 3 boundary) instead of dropping lanes;
//  * coarse/fine: a kCoarse face does not update the coarse cell; the fine
//    face mirrors exactly its own transfer onto the coarse cell (reflux).
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "cosmosim/amr/amr_hydro_geometry.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/hydro/hydro_boundary_conditions.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/hydro/hydro_reconstruction.hpp"
#include "cosmosim/hydro/hydro_riemann.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/composition_transport.hpp"
#include "cosmosim/physics/agn/agn_refinement_queue.hpp"
#include "cosmosim/workflows/hydro_amr_runtime.hpp"
#include "../support/test_require.hpp"

namespace {

namespace hy = cosmosim::hydro;
namespace ph = cosmosim::physics;
constexpr double k_gamma = 5.0 / 3.0;
constexpr std::uint32_t k_nx = 4U;

cosmosim::core::SimulationState makeState() {
  cosmosim::core::SimulationState state;
  state.resizeCells(k_nx);
  state.resizePatches(1);
  state.patches.patch_id[0] = 7;
  state.patches.first_cell[0] = 0;
  state.patches.cell_count[0] = k_nx;
  state.patches.morton_key[0] = 7;
  state.patches.extent_x_comoving[0] = 1.0;
  state.patches.extent_y_comoving[0] = 0.25;
  state.patches.extent_z_comoving[0] = 0.25;
  state.patches.cell_dim_x[0] = k_nx;
  state.patches.cell_dim_y[0] = 1;
  state.patches.cell_dim_z[0] = 1;
  std::vector<cosmosim::core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < k_nx; ++row) {
    const double rho = 1.0 + 0.25 * static_cast<double>(row);
    state.cells.center_x_comoving[row] = (static_cast<double>(row) + 0.5) * 0.25;
    state.cells.center_y_comoving[row] = 0.125;
    state.cells.center_z_comoving[row] = 0.125;
    state.cells.mass_code[row] = rho * 0.25 * 0.25 * 0.25;
    state.gas_cells.gas_cell_id[row] = 500U + row;
    state.gas_cells.density_code[row] = rho;
    state.gas_cells.internal_energy_code[row] = 1.0 / ((k_gamma - 1.0) * rho);
    state.gas_cells.pressure_code[row] = 1.0;
    state.gas_cells.velocity_x_peculiar[row] = 0.5;
    // Strongly varying metallicity so donor selection is visible.
    state.gas_cells.metal_mass_code[row] = (0.001 + 0.01 * row) * state.cells.mass_code[row];
    records.push_back({.gas_cell_id = 500U + row, .parent_particle_id = std::nullopt,
                       .owning_patch_id = 7, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  return state;
}

cosmosim::amr::PatchDescriptor descriptor() {
  cosmosim::amr::PatchDescriptor patch;
  patch.patch_id = 7;
  patch.origin_comov = {0.0, 0.0, 0.0};
  patch.extent_comov = {1.0, 0.25, 0.25};
  patch.cell_dims = {static_cast<std::uint16_t>(k_nx), 1, 1};
  return patch;
}

void testPeriodicDonorCellCompositionAdvection() {
  auto state = makeState();
  const auto layout = ph::CompositionLayout::make(
      {.network = ph::CompositionNetworkKind::kHybridLight, .jet_tracer = true});
  ph::enableGasComposition(state, layout, {});
  // C14: one cell of pure jet material; advection must keep the total and
  // every cell's fraction in [0, 1].
  const std::uint32_t jet_lane = layout.descriptor().jet_tracer_lane;
  state.gas_composition.setValue(jet_lane, 1U, state.cells.mass_code[1]);
  const double jet_total_before = state.cells.mass_code[1];

  cosmosim::amr::AmrHydroGeometryOptions options;
  options.physical_boundary_kind = hy::HydroBoundaryKind::kPeriodic;
  const auto patch_geometry = cosmosim::amr::buildAmrHydroPatchGeometry(state, descriptor(), options);
  const hy::HydroPatchGeometry& geometry = patch_geometry.geometry;
  hy::HydroConservedStateSoa conserved = cosmosim::amr::loadAmrHydroConservedState(state, patch_geometry, k_gamma);
  hy::fillHydroBoundaryGhostCells(conserved, geometry, k_gamma);
  std::vector<std::size_t> active_cells;
  for (std::size_t c = 0; c < geometry.cellCount(); ++c) active_cells.push_back(c);
  std::vector<std::size_t> active_faces;
  for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
    const hy::HydroFace& face = geometry.faces[f];
    if (face.ghost_cell_slot != hy::k_invalid_ghost_cell_slot &&
        geometry.ghost_cells[face.ghost_cell_slot].side == hy::HydroFaceSide::kLower) {
      continue;  // box face evaluated once (upper copy)
    }
    active_faces.push_back(f);
  }
  std::vector<std::uint32_t> dense(k_nx);
  for (std::uint32_t r = 0; r < k_nx; ++r) dense[r] = r;

  const std::uint32_t o_lane = layout.elementLane(ph::ChemicalElement::kO);
  std::vector<double> o_before(k_nx), mass_before(k_nx);
  double o_total_before = 0.0;
  for (std::uint32_t r = 0; r < k_nx; ++r) {
    o_before[r] = state.gas_composition.value(o_lane, r);
    mass_before[r] = state.cells.mass_code[r];
    o_total_before += o_before[r];
  }

  ph::CompositionFluxAccumulator accumulator(state);
  hy::HydroSourceContext source_context{.update = {.dt_code = 0.1, .scale_factor = 1.0}};
  source_context.face_mass_flux_sink = &accumulator;
  accumulator.beginAdvance(geometry, dense, {});
  const hy::HydroCoreSolver solver(k_gamma);
  const hy::PiecewiseConstantReconstruction pcm;
  hy::HllcRiemannSolver riemann;
  hy::HydroScratchBuffers scratch;
  solver.advancePatchActiveSetWithScratch(
      conserved, geometry, hy::HydroActiveSetView{.active_cells = active_cells, .active_faces = active_faces},
      source_context.update, pcm, riemann, {}, source_context, scratch, nullptr, nullptr);
  accumulator.endAdvance();
  CHUI_REQUIRE(accumulator.recordCount() == k_nx);  // 3 interior + 1 periodic box face

  // Store hydro mass back (what the runtime commit does).
  for (std::uint32_t r = 0; r < k_nx; ++r) {
    state.cells.mass_code[r] = conserved.loadCell(r).mass_density_comoving * geometry.cell_volume_comoving;
  }
  accumulator.prepare(state);
  const auto report = accumulator.commit(state);
  CHUI_REQUIRE(report.max_relative_mismatch < 1.0e-12);

  const double nu = 0.5 * 0.1 / 0.25;
  double o_total_after = 0.0;
  for (std::uint32_t r = 0; r < k_nx; ++r) {
    const std::uint32_t up = (r + k_nx - 1U) % k_nx;
    // dm_in = nu * M_up, dm_out = nu * M_r; donor fractions of step start.
    const double expected = o_before[r] - nu * mass_before[r] * (o_before[r] / mass_before[r]) +
        nu * mass_before[up] * (o_before[up] / mass_before[up]);
    CHUI_REQUIRE(std::abs(state.gas_composition.value(o_lane, r) - expected) < 1.0e-14);
    o_total_after += state.gas_composition.value(o_lane, r);
    CHUI_REQUIRE(std::abs(ph::compositionGasMass(state.gas_composition, r) - state.cells.mass_code[r]) <
                 1.0e-13 * state.cells.mass_code[r]);
  }
  CHUI_REQUIRE(std::abs(o_total_after - o_total_before) < 1.0e-16);
  double jet_total_after = 0.0;
  for (std::uint32_t r = 0; r < k_nx; ++r) {
    const double jet = state.gas_composition.value(jet_lane, r);
    CHUI_REQUIRE(jet >= 0.0 && jet <= state.cells.mass_code[r] * (1.0 + 1.0e-13));
    jet_total_after += jet;
  }
  CHUI_REQUIRE(state.gas_composition.value(jet_lane, 2U) > 0.0);  // carried downstream
  CHUI_REQUIRE(std::abs(jet_total_after - jet_total_before) < 1.0e-16);
}

// Physical-boundary ghosts: only a periodic face may name the cell on the
// opposite side of the patch as its source. Open and reflective ghosts copy the
// boundary-adjacent cell, so their stable source identity is that owner.
void testBoundaryGhostSourceIdentity() {
  const auto state = makeState();
  for (const auto kind : {hy::HydroBoundaryKind::kOpen, hy::HydroBoundaryKind::kReflective,
                          hy::HydroBoundaryKind::kPeriodic}) {
    cosmosim::amr::AmrHydroGeometryOptions options;
    options.physical_boundary_kind = kind;
    const auto view = cosmosim::amr::buildAmrHydroPatchGeometry(state, descriptor(), options);
    std::size_t x_faces = 0U;
    for (const auto& ghost : view.ghosts) {
      if (ghost.ghost_layer != 1U) continue;
      const hy::HydroGhostCell& cell = view.geometry.ghost_cells.at(ghost.ghost_slot);
      if (cell.axis != hy::HydroFaceAxis::kX) continue;
      ++x_faces;
      const std::size_t expected = kind == hy::HydroBoundaryKind::kPeriodic
          ? (cell.owner_real_cell == 0U ? k_nx - 1U : 0U)
          : cell.owner_real_cell;
      CHUI_REQUIRE(ghost.source_gas_cell_id == view.gas_cell_ids.at(expected));
    }
    CHUI_REQUIRE(x_faces == 2U);
  }
}

// Inflow through an open x boundary carries the composition of the edge cell
// (zero gradient), not of the cell at the other end of the patch. The donor
// identities are passed exactly as the AMR orchestrator passes them.
void testOpenBoundaryInflowCompositionAdvection() {
  auto state = makeState();
  const auto layout = ph::CompositionLayout::make(
      {.network = ph::CompositionNetworkKind::kHybridLight});
  ph::enableGasComposition(state, layout, {});

  cosmosim::amr::AmrHydroGeometryOptions options;
  options.physical_boundary_kind = hy::HydroBoundaryKind::kOpen;
  const auto patch_geometry = cosmosim::amr::buildAmrHydroPatchGeometry(state, descriptor(), options);
  const hy::HydroPatchGeometry& geometry = patch_geometry.geometry;
  hy::HydroConservedStateSoa conserved = cosmosim::amr::loadAmrHydroConservedState(state, patch_geometry, k_gamma);
  hy::fillHydroBoundaryGhostCells(conserved, geometry, k_gamma);
  std::vector<std::size_t> active_cells;
  for (std::size_t c = 0; c < geometry.cellCount(); ++c) active_cells.push_back(c);
  std::vector<std::size_t> active_faces;
  for (std::size_t f = 0; f < geometry.faces.size(); ++f) active_faces.push_back(f);
  std::vector<std::uint32_t> dense(k_nx);
  for (std::uint32_t r = 0; r < k_nx; ++r) dense[r] = r;
  std::vector<std::uint64_t> origins(geometry.ghost_cells.size(), 0U);
  for (const auto& ghost : patch_geometry.ghosts) origins.at(ghost.ghost_slot) = ghost.source_gas_cell_id;

  const std::uint32_t o_lane = layout.elementLane(ph::ChemicalElement::kO);
  const std::uint32_t h_lane = layout.elementLane(ph::ChemicalElement::kH);
  std::vector<double> o_before(k_nx), mass_before(k_nx);
  for (std::uint32_t r = 0; r < k_nx; ++r) {
    // Make the oxygen fraction differ between the two ends of the patch,
    // keeping the element total of the row equal to its gas mass.
    const double moved = 0.2 * r * state.gas_composition.value(o_lane, r);
    state.gas_composition.setValue(o_lane, r, state.gas_composition.value(o_lane, r) - moved);
    state.gas_composition.setValue(h_lane, r, state.gas_composition.value(h_lane, r) + moved);
    o_before[r] = state.gas_composition.value(o_lane, r);
    mass_before[r] = state.cells.mass_code[r];
  }

  ph::CompositionFluxAccumulator accumulator(state);
  hy::HydroSourceContext source_context{.update = {.dt_code = 0.1, .scale_factor = 1.0}};
  source_context.face_mass_flux_sink = &accumulator;
  accumulator.beginAdvance(geometry, dense, origins);
  const hy::HydroCoreSolver solver(k_gamma);
  const hy::PiecewiseConstantReconstruction pcm;
  hy::HllcRiemannSolver riemann;
  hy::HydroScratchBuffers scratch;
  solver.advancePatchActiveSetWithScratch(
      conserved, geometry, hy::HydroActiveSetView{.active_cells = active_cells, .active_faces = active_faces},
      source_context.update, pcm, riemann, {}, source_context, scratch, nullptr, nullptr);
  accumulator.endAdvance();
  for (std::uint32_t r = 0; r < k_nx; ++r) {
    state.cells.mass_code[r] = conserved.loadCell(r).mass_density_comoving * geometry.cell_volume_comoving;
  }
  accumulator.prepare(state);
  const auto report = accumulator.commit(state);
  CHUI_REQUIRE(report.max_relative_mismatch < 1.0e-12);

  const double nu = 0.5 * 0.1 / 0.25;
  for (std::uint32_t r = 0; r < k_nx; ++r) {
    const std::uint32_t up = r == 0U ? 0U : r - 1U;  // open face: the edge cell itself
    const double expected = o_before[r] - nu * o_before[r] + nu * o_before[up];
    CHUI_REQUIRE(std::abs(state.gas_composition.value(o_lane, r) - expected) < 1.0e-14);
  }
}

// Hand-built 2-cell geometry with one ghost for the boundary cases.
hy::HydroPatchGeometry makeTwoCellGeometry(hy::HydroBoundaryKind ghost_kind,
                                           hy::HydroFluxRegisterFaceRole role) {
  hy::HydroPatchGeometry g;
  g.nx = 2; g.ny = 1; g.nz = 1;
  g.cell_volume_comoving = 1.0;
  g.faces.push_back(hy::HydroFace{.owner_cell = 0, .neighbor_cell = 1, .area_comoving = 1.0});
  g.faces.push_back(hy::HydroFace{.owner_cell = 1, .neighbor_cell = 2, .ghost_cell_slot = 0, .area_comoving = 1.0});
  g.ghost_cells.push_back(hy::HydroGhostCell{.owner_real_cell = 1, .source_real_cell = 1, .ghost_cell = 2,
                                            .ghost_slot = 0, .boundary_kind = ghost_kind});
  g.flux_register_faces.resize(2);
  g.flux_register_faces[1].role = role;
  g.flux_register_faces[1].coarse_gas_cell_id = 502U;
  return g;
}

void testImportedGhostRefuses() {
  auto state = makeState();
  ph::enableGasComposition(state, ph::CompositionLayout::make({}), {});
  const auto g = makeTwoCellGeometry(hy::HydroBoundaryKind::kImportedMpi, hy::HydroFluxRegisterFaceRole::kNone);
  std::vector<std::uint32_t> dense{0U, 1U};
  ph::CompositionFluxAccumulator accumulator(state);
  accumulator.beginAdvance(g, dense, {});
  bool threw = false;
  try { accumulator.recordFaceMassTransfer(1, 1, 2, 1.0e-3); } catch (const std::runtime_error&) { threw = true; }
  CHUI_REQUIRE(threw);
}

void testFineFaceMirrorsOntoCoarseCell() {
  auto state = makeState();
  const auto layout = ph::CompositionLayout::make({});
  ph::enableGasComposition(state, layout, {});
  // Fine patch: cells 0,1; ghost slot 0 sourced from coarse cell 502 (row 2).
  const auto g = makeTwoCellGeometry(hy::HydroBoundaryKind::kInterior, hy::HydroFluxRegisterFaceRole::kFine);
  std::vector<std::uint32_t> dense{0U, 1U};
  std::vector<std::uint64_t> origins{502U};
  const std::uint32_t o_lane = layout.elementLane(ph::ChemicalElement::kO);
  double total_before = 0.0;
  for (std::uint32_t r = 0; r < k_nx; ++r) total_before += state.gas_composition.value(o_lane, r);
  const double x1 = state.gas_composition.value(o_lane, 1) / ph::compositionGasMass(state.gas_composition, 1);
  const double o2 = state.gas_composition.value(o_lane, 2);
  ph::CompositionFluxAccumulator accumulator(state);
  accumulator.beginAdvance(g, dense, origins);
  const double dm = 1.0e-4;  // fine cell 1 -> coarse cell 2
  accumulator.recordFaceMassTransfer(1, 1, hy::k_invalid_cell_index, dm);
  accumulator.endAdvance();
  // Coarse side on the coarse patch: role kCoarse must not update.
  auto coarse = makeTwoCellGeometry(hy::HydroBoundaryKind::kInterior, hy::HydroFluxRegisterFaceRole::kCoarse);
  std::vector<std::uint32_t> coarse_dense{2U, 3U};
  const std::vector<std::uint64_t> coarse_origins{501U};
  accumulator.beginAdvance(coarse, coarse_dense, coarse_origins);
  accumulator.recordFaceMassTransfer(1, 1, hy::k_invalid_cell_index, -2.0 * dm);
  accumulator.endAdvance();
  CHUI_REQUIRE(accumulator.recordCount() == 1U);
  state.cells.mass_code[1] -= dm;
  state.cells.mass_code[2] += dm;
  accumulator.prepare(state);
  (void)accumulator.commit(state);
  CHUI_REQUIRE(std::abs(state.gas_composition.value(o_lane, 2) - (o2 + dm * x1)) < 1.0e-16);
  double total_after = 0.0;
  for (std::uint32_t r = 0; r < k_nx; ++r) total_after += state.gas_composition.value(o_lane, r);
  CHUI_REQUIRE(std::abs(total_after - total_before) < 1.0e-17);
}

void testRecordOrderIndependence() {
  auto a = makeState();
  auto b = makeState();
  const auto layout = ph::CompositionLayout::make({});
  ph::enableGasComposition(a, layout, {});
  ph::enableGasComposition(b, layout, {});
  hy::HydroPatchGeometry g;
  g.nx = 4; g.ny = 1; g.nz = 1; g.cell_volume_comoving = 1.0;
  for (std::size_t c = 0; c + 1 < 4; ++c) {
    g.faces.push_back(hy::HydroFace{.owner_cell = c, .neighbor_cell = c + 1, .area_comoving = 1.0});
  }
  std::vector<std::uint32_t> dense{0U, 1U, 2U, 3U};
  ph::CompositionFluxAccumulator fa(a), fb(b);
  fa.beginAdvance(g, dense, {});
  fb.beginAdvance(g, dense, {});
  const double transfers[3] = {1.0e-3, -2.0e-3, 5.0e-4};
  for (std::size_t f = 0; f < 3; ++f) fa.recordFaceMassTransfer(f, f, f + 1, transfers[f]);
  for (std::size_t f = 3; f-- > 0;) fb.recordFaceMassTransfer(f, f, f + 1, transfers[f]);
  fa.endAdvance(); fb.endAdvance();
  for (auto* s : {&a, &b}) {
    s->cells.mass_code[0] -= transfers[0];
    s->cells.mass_code[1] += transfers[0] - transfers[1];
    s->cells.mass_code[2] += transfers[1] - transfers[2];
    s->cells.mass_code[3] += transfers[2];
  }
  fa.prepare(a); (void)fa.commit(a);
  fb.prepare(b); (void)fb.commit(b);
  for (std::size_t l = 0; l < a.gas_composition.laneCount(); ++l) {
    for (std::uint32_t r = 0; r < 4; ++r) {
      CHUI_REQUIRE(a.gas_composition.value(l, r) == b.gas_composition.value(l, r));
    }
  }
}

// Pass 05 (M03-02): resolved transfers as produced by the MHD level stepper
// (accepted SSPRK2 face mass integrals). Interior face: both sides; a
// same-level boundary face: recording side only (the neighbour leaf records
// its own side from the identical reconciled integral); a fine face of a
// coarse/fine interface: fine + coarse; a physical open face: the cell itself
// is the zero-gradient donor. Every lane is conserved except the physical
// outflow, which removes exactly dm * X(cell); composition mass matches the
// hydro mass after commit; a malformed side refuses. NOT_RUN.
void testResolvedTransfersFromMhdProducer() {
  auto state = makeState();
  const auto layout = ph::CompositionLayout::make({});
  ph::enableGasComposition(state, layout, {});
  using Side = ph::CompositionFluxAccumulator::ResolvedSide;
  const std::uint32_t o_lane = layout.elementLane(ph::ChemicalElement::kO);
  double total_before = 0.0;
  for (std::uint32_t r = 0; r < k_nx; ++r) total_before += state.gas_composition.value(o_lane, r);
  const double x0 = state.gas_composition.value(o_lane, 0) / ph::compositionGasMass(state.gas_composition, 0);
  ph::CompositionFluxAccumulator accumulator(state);
  const double interior = 2.0e-4;   // 0 -> 1, interior face of one leaf
  const double shared = -1.0e-4;    // leaf A cell 1 | leaf B cell 2 (2 -> 1)
  const double fine = 1.5e-4;       // fine cell 2 -> coarse cell 3 (fine face)
  const double open = 5.0e-5;       // cell 0 -> outside through an open face
  accumulator.recordResolvedTransfer(Side{0U, 0U, true}, Side{1U, 0U, true}, interior);
  // Shared same-level face, recorded once from each leaf with its own side.
  accumulator.recordResolvedTransfer(Side{1U, 0U, true}, Side{2U, 0U, false}, shared);
  accumulator.recordResolvedTransfer(Side{1U, 0U, false}, Side{2U, 0U, true}, shared);
  accumulator.recordResolvedTransfer(Side{2U, 0U, true}, Side{3U, 0U, true}, fine);
  accumulator.recordResolvedTransfer(Side{0U, 0U, true}, Side{0U, 0U, false}, open);
  state.cells.mass_code[0] -= interior + open;
  state.cells.mass_code[1] += interior - shared;  // shared < 0: mass moves 2 -> 1
  state.cells.mass_code[2] += shared - fine;
  state.cells.mass_code[3] += fine;
  accumulator.prepare(state);
  const ph::CompositionTransportCommitReport report = accumulator.commit(state);
  CHUI_REQUIRE(report.max_relative_mismatch < 1.0e-12);
  double total_after = 0.0;
  for (std::uint32_t r = 0; r < k_nx; ++r) total_after += state.gas_composition.value(o_lane, r);
  CHUI_REQUIRE(std::abs(total_after - (total_before - open * x0)) < 1.0e-16);
  bool refused = false;
  try {
    accumulator.recordResolvedTransfer(Side{0U, 77U, true}, Side{1U, 0U, true}, 1.0e-6);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
}


// Pass 06 (M03-02): stage-consistent SSPRK2 composition with FLOW REVERSAL.
// Stage A moves m0 from cell 0 to cell 1 (donor 0 at M^n); stage B moves
// m1/2 back from cell 1 to cell 0 (donor 1 at the stage-A state M^(1)). The
// final lanes must equal M^n + D_A/2 + D_B exactly as computed independently
// here (a net-transfer/step-start-donor update would differ), every lane
// total is conserved, and the composition mass matches the hydro mass.
void testStageConsistentCompositionWithFlowReversal() {
  auto state = makeState();
  const auto layout = ph::CompositionLayout::make({});
  ph::enableGasComposition(state, layout, {});
  using Side = ph::CompositionFluxAccumulator::ResolvedSide;
  const std::uint32_t o_lane = layout.elementLane(ph::ChemicalElement::kO);
  const double m0 = 4.0e-4;   // stage A: 0 -> 1 (full forward-Euler stage)
  const double m1 = 6.0e-4;   // stage B: (dt/2) F1 A moves 1 -> 0
  const double g0 = ph::compositionGasMass(state.gas_composition, 0);
  const double g1 = ph::compositionGasMass(state.gas_composition, 1);
  const double o0 = state.gas_composition.value(o_lane, 0);
  const double o1 = state.gas_composition.value(o_lane, 1);
  // Independent expectation.
  const double o0_stage = o0 - m0 * o0 / g0;
  const double o1_stage = o1 + m0 * o0 / g0;
  const double g1_stage = g1 + m0;
  const double x1_stage = o1_stage / g1_stage;
  const double expected0 = o0 - 0.5 * m0 * o0 / g0 + m1 * x1_stage;
  const double expected1 = o1 + 0.5 * m0 * o0 / g0 - m1 * x1_stage;
  ph::CompositionFluxAccumulator stage_a(state);
  stage_a.recordResolvedTransfer(Side{0U, 0U, true}, Side{1U, 0U, true}, m0);
  stage_a.setIntermediateCommit(true);
  stage_a.prepareDeferred(state);
  stage_a.validatePrepared(state);
  (void)stage_a.commit(state);
  CHUI_REQUIRE(std::abs(state.gas_composition.value(o_lane, 0) - o0_stage) < 1.0e-18);
  ph::CompositionFluxAccumulator stage_b(state);
  stage_b.recordResolvedTransfer(Side{0U, 0U, true}, Side{1U, 0U, true}, -m1);
  stage_b.prepareDeferred(state);
  stage_b.addScaledDelta(stage_a.retainedDelta(), -0.5);
  // Hydro mass of the accepted SSPRK2 update: m0/2 + m1 net back to cell 0.
  // Production order: the accepted hydro state precedes validatePrepared,
  // which checks the prepared composition against that accepted mass.
  state.cells.mass_code[0] += -0.5 * m0 + m1;
  state.cells.mass_code[1] += 0.5 * m0 - m1;
  stage_b.validatePrepared(state);
  const ph::CompositionTransportCommitReport report = stage_b.commit(state);
  CHUI_REQUIRE(report.max_relative_mismatch < 1.0e-12);
  CHUI_REQUIRE(std::abs(state.gas_composition.value(o_lane, 0) - expected0) <=
               1.0e-15 * std::abs(expected0));
  CHUI_REQUIRE(std::abs(state.gas_composition.value(o_lane, 1) - expected1) <=
               1.0e-15 * std::abs(expected1));
  CHUI_REQUIRE(std::abs((state.gas_composition.value(o_lane, 0) + state.gas_composition.value(o_lane, 1)) -
                        (o0 + o1)) < 1.0e-18);
}

// Pass 09 (M07-10), NOT RUN: strict conservation rejects a composition/gas
// mass mismatch beyond round-off BEFORE mutation (no hidden normalization),
// and an accepted strict commit ledgers per-element changes that sum to the
// (zero) net transported mass.
void testStrictConservationRejectsMismatchBeforeMutation() {
  auto state = makeState();
  const auto layout = ph::CompositionLayout::make({});
  ph::enableGasComposition(state, layout, {});
  using Side = ph::CompositionFluxAccumulator::ResolvedSide;
  const std::uint32_t o_lane = layout.elementLane(ph::ChemicalElement::kO);
  const double m0 = 3.0e-4;
  const double o0 = state.gas_composition.value(o_lane, 0);
  {
    ph::CompositionFluxAccumulator flux(state);
    flux.setStrictConservation(true);
    flux.recordResolvedTransfer(Side{0U, 0U, true}, Side{1U, 0U, true}, m0);
    flux.prepareDeferred(state);
    // Hydro mass deliberately inconsistent with the composition transfer.
    state.cells.mass_code[0] -= 2.0 * m0;
    state.cells.mass_code[1] += 2.0 * m0;
    bool rejected = false;
    try {
      flux.validatePrepared(state);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    CHUI_REQUIRE(rejected);
    CHUI_REQUIRE(state.gas_composition.value(o_lane, 0) == o0);  // nothing mutated
    state.cells.mass_code[0] += m0;  // now consistent: net -m0 / +m0
    state.cells.mass_code[1] -= m0;
    flux.validatePrepared(state);
    const ph::CompositionTransportCommitReport report = flux.commit(state);
    CHUI_REQUIRE(report.max_relative_mismatch <= ph::k_composition_reconcile_tolerance);
    CHUI_REQUIRE(report.positivity_clipped_values == 0U);
    double net = 0.0;
    for (const double change : flux.elementBudget()) net += change;
    CHUI_REQUIRE(std::abs(net) <= 1.0e-15);
  }
}

// Pass 11 (M10-06): the strict validator classifies EVERY row; the zero-mass
// escape of pass 09 is gone. Independent acceptance criteria:
//   positive gas mass + zero tracked composition -> rejected,
//   zero gas mass + positive tracked composition -> rejected,
//   negative or non-finite gas mass               -> rejected,
//   zero gas mass + zero tracked composition      -> admitted,
// and a rejection never mutates the composition sidecar.
void zeroTrackedRow(cosmosim::core::SimulationState& state, std::size_t row) {
  const auto& d = state.gas_composition.descriptor();
  for (std::uint32_t l = 0; l < d.element_lane_count; ++l) {
    state.gas_composition.setValue(d.element_lane_begin + l, row, 0.0);
  }
  for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) {
    state.gas_composition.setValue(d.dust_lane_begin + l, row, 0.0);
  }
}

bool strictRejects(cosmosim::core::SimulationState& state) {
  ph::CompositionFluxAccumulator flux(state);
  flux.setStrictConservation(true);
  flux.prepareDeferred(state);
  try {
    flux.validatePrepared(state);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

void testStrictConservationClassifiesZeroMassRows() {
  const auto layout = ph::CompositionLayout::make({});
  {  // positive gas mass, zero tracked composition
    auto state = makeState();
    ph::enableGasComposition(state, layout, {});
    zeroTrackedRow(state, 2U);
    const double before = state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kO), 1U);
    CHUI_REQUIRE(strictRejects(state));
    CHUI_REQUIRE(state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kO), 1U) == before);
  }
  {  // zero gas mass, positive tracked composition
    auto state = makeState();
    ph::enableGasComposition(state, layout, {});
    state.cells.mass_code[3] = 0.0;
    CHUI_REQUIRE(strictRejects(state));
  }
  {  // negative gas mass
    auto state = makeState();
    ph::enableGasComposition(state, layout, {});
    state.cells.mass_code[1] = -1.0e-6;
    CHUI_REQUIRE(strictRejects(state));
  }
  {  // non-finite gas mass
    auto state = makeState();
    ph::enableGasComposition(state, layout, {});
    state.cells.mass_code[0] = std::numeric_limits<double>::quiet_NaN();
    CHUI_REQUIRE(strictRejects(state));
  }
  {  // exactly evacuated row (zero / zero) is admitted and commits unchanged
    auto state = makeState();
    ph::enableGasComposition(state, layout, {});
    zeroTrackedRow(state, 3U);
    state.cells.mass_code[3] = 0.0;
    ph::CompositionFluxAccumulator flux(state);
    flux.setStrictConservation(true);
    flux.prepareDeferred(state);
    flux.validatePrepared(state);
    const ph::CompositionTransportCommitReport report = flux.commit(state);
    CHUI_REQUIRE(report.reconciled_mass_code == 0.0);
    CHUI_REQUIRE(state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kO), 3U) == 0.0);
  }
}

// A14: the remote donor list is bounded by the distinct remote cells, not by
// the face references (which grow with stages and subcycles), and is admitted
// before it is allocated.
void testRemoteDonorListIsAdmitted() {
  auto state = makeState();
  ph::enableGasComposition(state, ph::CompositionLayout::make({}), {});
  const std::size_t lanes = state.gas_composition.laneCount();
  ph::CompositionFluxAccumulator accumulator(state);
  using Side = ph::CompositionFluxAccumulator::ResolvedSide;
  Side local;
  local.row = 0U;
  local.update = true;
  Side remote;
  remote.update = true;
  for (std::uint32_t repeat = 0; repeat < 100U; ++repeat) {
    remote.remote_id = 9001U + repeat % 2U;
    accumulator.recordResolvedTransfer(local, remote, 1.0e-6);
  }
  CHUI_REQUIRE(accumulator.remoteDonorReferenceCount() == 100U);
  const auto ids = accumulator.requiredRemoteDonorIds(2U);
  CHUI_REQUIRE(ids == accumulator.requiredRemoteDonorIds());
  CHUI_REQUIRE(ids.capacity() <= 4U);
  bool threw = false;
  try { (void)accumulator.requiredRemoteDonorIds(1U); } catch (const std::runtime_error&) { threw = true; }
  CHUI_REQUIRE(threw);

  constexpr std::size_t k_request = 16U;
  const std::uint64_t need = ph::CompositionFluxAccumulator::remoteDonorListBytes(100U, 2U, lanes, k_request);
  CHUI_REQUIRE(need >= 4U * sizeof(std::uint64_t) +
                           2U * (k_request + ph::CompositionFluxAccumulator::remoteCellBytes(lanes)));
  CHUI_REQUIRE(need == ph::CompositionFluxAccumulator::remoteDonorListBytes(100000U, 2U, lanes, k_request));
  CHUI_REQUIRE(ph::CompositionFluxAccumulator::remoteDonorListBytes(0U, 2U, lanes, k_request) == 0U);

  cosmosim::core::MemoryGovernor governor;
  {
    const auto lease = accumulator.admitRemoteDonorList(2U, lanes, k_request, need, &governor);
    CHUI_REQUIRE(lease.bytes() == need);
    CHUI_REQUIRE(governor.snapshot().reserved_bytes + governor.snapshot().committed_bytes == need);
  }
  threw = false;
  try { (void)accumulator.admitRemoteDonorList(2U, lanes, k_request, need - 1U, &governor); }
  catch (const std::runtime_error&) { threw = true; }
  CHUI_REQUIRE(threw);
  cosmosim::core::MemoryGovernor small{cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = need - 1U}};
  threw = false;
  try { (void)accumulator.admitRemoteDonorList(2U, lanes, k_request, need, &small); }
  catch (const cosmosim::core::MemoryAdmissionError&) { threw = true; }
  CHUI_REQUIRE(threw);
}

// A14: the AGN refinement admission includes the bounded all-gather's round
// receive buffer, which coexists with the gathered bytes.
void testAgnRefinementAdmissionCountsReceiveBuffer() {
  namespace wf = cosmosim::workflows;
  constexpr std::uint64_t k_requests = 1000U;
  constexpr std::uint64_t k_patches = 10U;
  const std::uint64_t patch_bytes = k_patches * sizeof(ph::AgnRefinementPatch);
  const std::uint64_t serial = wf::agnRefinementAdmissionBytes(k_requests, k_patches, 100U, 0U);
  CHUI_REQUIRE(wf::agnRefinementAdmissionBytes(k_requests, k_patches, 100U, 1U << 20U) - serial ==
               std::max<std::uint64_t>(k_requests, patch_bytes));
  CHUI_REQUIRE(wf::agnRefinementAdmissionBytes(k_requests, k_patches, 100U, 256U) - serial == 256U);
  // RBA-K10: the forced row list is sized to the rows already forced plus the
  // matches, so up to two entries per cell.
  CHUI_REQUIRE(wf::agnRefinementAdmissionBytes(k_requests, k_patches, 101U, 0U) - serial ==
               2U * sizeof(std::uint32_t));
}

}  // namespace

int main() {
  testStrictConservationRejectsMismatchBeforeMutation();
  testStrictConservationClassifiesZeroMassRows();
  testPeriodicDonorCellCompositionAdvection();
  testOpenBoundaryInflowCompositionAdvection();
  testBoundaryGhostSourceIdentity();
  testImportedGhostRefuses();
  testFineFaceMirrorsOntoCoarseCell();
  testRecordOrderIndependence();
  testResolvedTransfersFromMhdProducer();
  testStageConsistentCompositionWithFlowReversal();
  testRemoteDonorListIsAdmitted();
  testAgnRefinementAdmissionCountsReceiveBuffer();
  return 0;
}
