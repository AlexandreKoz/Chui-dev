// CHUI MHD pass 06: PRODUCTION lifecycle of the magnetic state through the
// real workflow bridge and core ownership transactions. NOT_RUN (source-only
// campaign); every threshold is the REF/PERF one.
//
//  G07 / I08 (single rank): fresh seed -> magnetized REFINE through
//    MhdRuntimeBridge::applyMagnetizedRegridPlan (the production regrid
//    caller) -> eight children with per-patch divergence <= 1e-12, total
//    (thermal + kinetic + magnetic) energy and mass conserved to 1e-12,
//    rebind (new directory/epoch/topology) and a stable-timestep candidate on
//    the new hierarchy -> DEREFINE back -> parent faces equal the original
//    faces to roundoff (restriction o prolongation = identity), energy
//    conserved (magnetic loss appears as heat).
//  Migration: core::SimulationState::packAmrPatchMigrationRecords carries the
//    authoritative faces; the source commit removes them, the destination
//    commit (initially unmagnetized) installs them bitwise with the provider
//    SHA; an unmagnetized inbound patch into a magnetized state is refused.
//  Certified IC (HDF5 builds): a chui_mhd_face_flux_ic_v1 file is imported
//    through the bridge's fresh-start path; a file with a wrong a_initial or a
//    divergent face set is refused before any mutation.
//  /MHD/FaceFlux (HDF5 builds): optional science face-flux group roundtrip.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "../support/test_require.hpp"
#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/io/mhd_restart_state.hpp"
#include "cosmosim/io/snapshot_hdf5.hpp"
#include "cosmosim/core/provenance.hpp"
#include "cosmosim/mhd/mhd_geometry.hpp"
#include "cosmosim/mhd/mhd_induction.hpp"
#include "cosmosim/mhd/mhd_runtime_adapter.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

#if COSMOSIM_ENABLE_HDF5
#include <hdf5.h>
#endif

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace mhd = cosmosim::mhd;
namespace wi = cosmosim::workflows::internal;

constexpr double k_gamma = 5.0 / 3.0;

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
)";

// Leaf edge of the fixtures that bind a governed bridge: smaller leaves exceed
// the MP02 per-active-cell budget (ghost-zone overhead) and are refused.
constexpr std::uint16_t k_governed_leaf = 32U;
constexpr std::uint32_t k_governed_cells = 32U * 32U * 32U;
constexpr std::uint64_t k_first_cell_id = 100U;

// One n^3 root leaf on the unit periodic box (production-AMR coverage).
core::SimulationState makeRoot(std::uint16_t n = 4U, bool z_fastest = false) {
  const std::uint32_t cells = static_cast<std::uint32_t>(n) * n * n;
  const double width = 1.0 / static_cast<double>(n);
  core::SimulationState state;
  state.resizeCells(cells);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U,
                                  .morton_key = 1U, .origin_comov = {0.0, 0.0, 0.0},
                                  .extent_comov = {1.0, 1.0, 1.0}, .cell_dims = {n, n, n}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = cells;
  state.patches.owning_rank[0] = 0;
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < cells; ++row) {
    const std::size_t slow = row / (static_cast<std::uint32_t>(n) * n);
    const std::size_t i = z_fastest ? slow : row % n;
    const std::size_t j = (row / n) % n;
    const std::size_t k = z_fastest ? row % n : slow;
    const std::uint32_t lattice = static_cast<std::uint32_t>(i + n * (j + n * k));
    const double rho = 1.0 + 0.4 * width * static_cast<double>(i);
    const double pressure = 1.0;
    state.cells.center_x_comoving[row] = width * (static_cast<double>(i) + 0.5);
    state.cells.center_y_comoving[row] = width * (static_cast<double>(j) + 0.5);
    state.cells.center_z_comoving[row] = width * (static_cast<double>(k) + 0.5);
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] = rho / static_cast<double>(cells);
    state.gas_cells.gas_cell_id[row] = k_first_cell_id + lattice;
    state.gas_cells.density_code[row] = rho;
    state.gas_cells.pressure_code[row] = pressure;
    state.gas_cells.internal_energy_code[row] = pressure / ((k_gamma - 1.0) * rho);
    state.gas_cells.velocity_x_peculiar[row] = 0.05;
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma * pressure / rho);
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = k_first_cell_id + lattice,
                                                  .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  return state;
}

core::FrozenConfig seededConfig(const std::string& extra) {
  return core::loadFrozenConfigFromString(
      std::string(k_config) + "\n[mhd_io]\n" + extra + "\n", "mhd_production_lifecycle");
}

// Total thermal + kinetic + magnetic energy and mass of the whole state.
std::array<double, 2> totals(const core::SimulationState& state, double a) {
  double energy = 0.0;
  double mass = 0.0;
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    const std::uint32_t first = state.patches.first_cell[p];
    const std::uint32_t count = state.patches.cell_count[p];
    const double volume = state.patches.extent_x_comoving[p] * state.patches.extent_y_comoving[p] *
        state.patches.extent_z_comoving[p] / static_cast<double>(count);
    std::size_t record = state.magnetic_faces.patches.size();
    for (std::size_t r = 0; r < state.magnetic_faces.patches.size(); ++r) {
      if (state.magnetic_faces.patches[r].patch_id == state.patches.patch_id[p]) record = r;
    }
    CHUI_REQUIRE(record != state.magnetic_faces.patches.size());
    const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(state.magnetic_faces.patches[record]);
    mhd::MhdFaceFluxStorage faces(g);
    const auto& r = state.magnetic_faces.patches[record];
    std::copy_n(state.magnetic_faces.face_flux_x_comoving.begin() + static_cast<std::ptrdiff_t>(r.flux_x_offset),
                faces.fluxX().size(), faces.fluxX().begin());
    std::copy_n(state.magnetic_faces.face_flux_y_comoving.begin() + static_cast<std::ptrdiff_t>(r.flux_y_offset),
                faces.fluxY().size(), faces.fluxY().begin());
    std::copy_n(state.magnetic_faces.face_flux_z_comoving.begin() + static_cast<std::ptrdiff_t>(r.flux_z_offset),
                faces.fluxZ().size(), faces.fluxZ().begin());
    for (std::uint32_t c = 0; c < count; ++c) {
      const std::uint32_t row = first + c;
      const double rho = state.gas_cells.density_code[row];
      const double vx = state.gas_cells.velocity_x_peculiar[row];
      const double vy = state.gas_cells.velocity_y_peculiar[row];
      const double vz = state.gas_cells.velocity_z_peculiar[row];
      const std::size_t i = c % g.nx;
      const std::size_t j = (c / g.nx) % g.ny;
      const std::size_t k = c / (g.nx * g.ny);
      const std::array<double, 3> b = faces.cellFieldComoving(i, j, k);
      energy += volume * (rho * state.gas_cells.internal_energy_code[row] +
                          0.5 * rho * (vx * vx + vy * vy + vz * vz) +
                          0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / a);
      mass += volume * rho;
    }
  }
  return {energy, mass};
}

std::uint64_t stateBaseline(const core::SimulationState& state) {
  return core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
}

// Corrective pass 04 (A03-01/A03-02): the governed process baseline must
// equal the measured SimulationState capacity after every committed
// operation (the fixture starts from equality and owns no other retained
// state), and the operation must not
// leak committed leases: committed bytes may only be the bridge's bind-time
// leases (row map, staging, stepper), never more than before the operation.
// The only legal pending reservation is the admission of a bound stepper,
// which it commits when its first interval allocates (stepper_bound); a
// regrid drops the stepper, so nothing may stay pending after one.
void requireGovernorOwnsState(const core::MemoryGovernor& governor, const core::SimulationState& state,
                              std::uint64_t committed_bound = std::numeric_limits<std::uint64_t>::max(),
                              bool stepper_bound = false) {
  const core::MemoryGovernorSnapshot snapshot = governor.snapshot();
  CHUI_REQUIRE(snapshot.baseline_owned_bytes == stateBaseline(state));
  CHUI_REQUIRE((snapshot.reserved_bytes != 0U) == stepper_bound);
  CHUI_REQUIRE(snapshot.committed_bytes <= committed_bound);
}

amr::ProductionAmrRegridIdWindow firstRefinementWindow() {
  return amr::rankStripedAmrRegridIdWindow(1U, k_first_cell_id + k_governed_cells - 1U, 0, 1, 8U,
                                           8U * k_governed_cells);
}

void testMagnetizedRegridThroughBridge() {
  const core::FrozenConfig frozen = seededConfig(
      "initial_field_seed = circular_alfven\n"
      "initial_field_uniform_b_x_comoving = 0.5\n"
      "initial_field_amplitude_comoving = 0.1\n"
      "initial_field_length_comoving = 1.0");
  core::SimulationState state = makeRoot(k_governed_leaf);
  const cosmosim::parallel::MpiContext mpi;
  // A03-01: production regrid admission requires the process governor; the
  // fixture uses a real one whose baseline is the actual state capacity
  // BEFORE the seed and the regrid, attached to the bridge and the options.
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(stateBaseline(state));
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, core::UnitSystem{});
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  requireGovernorOwnsState(governor, state, std::numeric_limits<std::uint64_t>::max(), /*stepper_bound=*/true);
  CHUI_REQUIRE(state.magnetic_faces.patches.size() == 1U);
  const core::MagneticFaceSoa original = state.magnetic_faces;
  const std::array<double, 2> before = totals(state, 1.0);

  amr::ProductionAmrRegridPlan plan{};
  amr::ProductionAmrRegridOperation refine{};
  refine.kind = amr::AmrRegridOperationKind::kRefine;
  refine.patch = amr::patchDescriptorFromStateRow(state, 0U);
  refine.new_patch_ids = 8U;
  refine.new_gas_cell_ids = 8U * k_governed_cells;
  plan.operations.push_back(refine);
  plan.required_patch_ids = 8U;
  plan.required_gas_cell_ids = 8U * k_governed_cells;
  const auto window = firstRefinementWindow();
  amr::ProductionAmrHydroOptions options{};
  options.adiabatic_index = k_gamma;
  options.regrid_memory_governor = &governor;
  const std::uint64_t committed_before = governor.snapshot().committed_bytes;
  const auto summary = bridge.applyMagnetizedRegridPlan(state, plan, window, options, 1.0);
  CHUI_REQUIRE(summary.applied_refinements == 1U);
  requireGovernorOwnsState(governor, state, committed_before);
  CHUI_REQUIRE(state.patches.size() == 8U && state.magnetic_faces.patches.size() == 8U);
  mhd::validateMagneticFaceSoa(state.magnetic_faces);
  for (const core::MagneticFacePatchRecord& r : state.magnetic_faces.patches) {
    const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(r);
    const auto view = std::span<const double>(state.magnetic_faces.face_flux_x_comoving);
    const auto x = view.subspan(r.flux_x_offset, g.faceCountX());
    const auto y = std::span<const double>(state.magnetic_faces.face_flux_y_comoving)
                       .subspan(r.flux_y_offset, g.faceCountY());
    const auto z = std::span<const double>(state.magnetic_faces.face_flux_z_comoving)
                       .subspan(r.flux_z_offset, g.faceCountZ());
    const double normalizer = mhd::magneticDivergenceNormalizer(g, x, y, z);
    CHUI_REQUIRE(mhd::maxNormalizedFaceDivergence(g, x, y, z, normalizer) <= 1.0e-12);
  }
  const std::array<double, 2> refined = totals(state, 1.0);
  CHUI_REQUIRE(std::abs(refined[0] - before[0]) <= 1.0e-12 * std::abs(before[0]));
  CHUI_REQUIRE(std::abs(refined[1] - before[1]) <= 1.0e-12 * before[1]);
  // Rebind on the new hierarchy: directory, epoch, topology, strict entry
  // consistency of the coarse/fine-free 8-leaf tiling, timestep candidate.
  const double dt = bridge.stableTimeStep(state, integrator, domain, false);
  CHUI_REQUIRE(dt > 0.0 && std::isfinite(dt));
  CHUI_REQUIRE(bridge.hierarchyGeneration() >= 2U);

  // Derefine back to the root.
  amr::ProductionAmrRegridPlan deplan{};
  amr::ProductionAmrRegridOperation derefine{};
  derefine.kind = amr::AmrRegridOperationKind::kDerefine;
  derefine.patch = amr::patchDescriptorFromStateRow(core::SimulationState{makeRoot(k_governed_leaf)}, 0U);
  derefine.new_gas_cell_ids = k_governed_cells;
  deplan.operations.push_back(derefine);
  deplan.required_gas_cell_ids = k_governed_cells;
  std::uint64_t max_cell = 0U;
  for (const auto id : state.gas_cells.gas_cell_id) max_cell = std::max(max_cell, id);
  const auto dewindow = amr::rankStripedAmrRegridIdWindow(9U, max_cell, 0, 1, 0U, k_governed_cells);
  const std::uint64_t committed_before_derefine = governor.snapshot().committed_bytes;
  (void)bridge.applyMagnetizedRegridPlan(state, deplan, dewindow, options, 1.0);
  CHUI_REQUIRE(state.patches.size() == 1U && state.magnetic_faces.patches.size() == 1U);
  requireGovernorOwnsState(governor, state, committed_before_derefine);
  const auto& restored = state.magnetic_faces;
  for (std::size_t i = 0; i < original.face_flux_x_comoving.size(); ++i) {
    CHUI_REQUIRE(std::abs(restored.face_flux_x_comoving[i] - original.face_flux_x_comoving[i]) <=
                 1.0e-14 * 0.6);
  }
  const std::array<double, 2> after = totals(state, 1.0);
  CHUI_REQUIRE(std::abs(after[0] - before[0]) <= 1.0e-12 * std::abs(before[0]));
  CHUI_REQUIRE(std::abs(after[1] - before[1]) <= 1.0e-12 * before[1]);
}

// The order in which a patch stores its gas rows is not physics. One very cold
// cell sits where refinement takes the most thermal energy: the admissibility
// check must read that cell, or negative internal energy is committed.
void testRefinementCheckFollowsCellPositions() {
  const core::FrozenConfig frozen = seededConfig(
      "initial_field_seed = circular_alfven\n"
      "initial_field_uniform_b_x_comoving = 0.5\n"
      "initial_field_amplitude_comoving = 0.1\n"
      "initial_field_length_comoving = 1.0");
  auto refined = [&](bool z_fastest) {
    core::SimulationState state = makeRoot(k_governed_leaf, z_fastest);
    const cosmosim::parallel::MpiContext mpi;
    core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
    governor.setBaselineOwnedBytes(stateBaseline(state));
    wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, core::UnitSystem{});
    core::IntegratorState integrator{};
    const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
    bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
    const std::size_t cold = z_fastest ? k_governed_leaf * k_governed_leaf : 1U;  // lattice cell (1,0,0)
    state.gas_cells.internal_energy_code[cold] = 1.0e-10;
    state.gas_cells.pressure_code[cold] = 1.0e-10 * (k_gamma - 1.0) * state.gas_cells.density_code[cold];
    amr::ProductionAmrRegridPlan plan{};
    amr::ProductionAmrRegridOperation refine{};
    refine.kind = amr::AmrRegridOperationKind::kRefine;
    refine.patch = amr::patchDescriptorFromStateRow(state, 0U);
    refine.new_patch_ids = 8U;
    refine.new_gas_cell_ids = 8U * k_governed_cells;
    plan.operations.push_back(refine);
    plan.required_patch_ids = 8U;
    plan.required_gas_cell_ids = 8U * k_governed_cells;
    amr::ProductionAmrHydroOptions options{};
    options.adiabatic_index = k_gamma;
    options.regrid_memory_governor = &governor;
    const auto summary = bridge.applyMagnetizedRegridPlan(state, plan, firstRefinementWindow(), options, 1.0);
    CHUI_REQUIRE(summary.applied_refinements == 1U);
    return state;
  };
  const core::SimulationState x = refined(false);
  const core::SimulationState z = refined(true);
  CHUI_REQUIRE(x.cells.size() == z.cells.size());
  for (std::size_t row = 0; row < x.cells.size(); ++row) {
    CHUI_REQUIRE(z.gas_cells.internal_energy_code[row] > 0.0);
    CHUI_REQUIRE(x.gas_cells.internal_energy_code[row] == z.gas_cells.internal_energy_code[row]);
  }
}

// A03-02: two refinements in ONE plan. The second operation's admission
// re-checks the governor baseline against the state capacity, which already
// contains the first operation's grown magnetic layout; a missing magnetic
// handoff would trip the stale-baseline guard here.
#if COSMOSIM_ENABLE_HDF5
// MHD-C20-04: the readback of a science snapshot on a refined hierarchy (level
// 1 and level 2 patches) accepts a clean file and rejects a changed value of a
// coarse or a fine patch, in the cell field and in the face flux.
void requireSnapshotReadbackOfMixedLevels(const core::FrozenConfig& frozen, const core::SimulationState& state) {
  core::SimulationConfig config = frozen.config;
  config.mhd.io.output_face_flux = true;
  cosmosim::io::SnapshotWritePayload payload;
  payload.state = &state;
  payload.config = &config;
  payload.normalized_config_text = frozen.normalized_text;
  payload.provenance = core::makeProvenanceRecord("c20_04_config", "c20_04_sha", 0, frozen.normalized_text);
  payload.set_member.generation_id = "c20_04_refined";
  payload.mhd_coefficient_table_sha256 = state.magnetic_faces.coefficient_table_sha256;

  // The first and the last patch row differ in level.
  std::uint8_t first_level = state.patches.level.front();
  std::uint8_t last_level = state.patches.level.back();
  CHUI_REQUIRE(first_level != last_level);

  const std::filesystem::path path = std::filesystem::temp_directory_path() / "chui_c20_04_refined.hdf5";
  const auto accepts = [&](const char* dataset, bool last_row) {
    cosmosim::io::writeScienceSnapshotHdf5(path, payload);
    if (dataset != nullptr) {
      const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      const hid_t set = H5Dopen2(file, dataset, H5P_DEFAULT);
      CHUI_REQUIRE(file >= 0 && set >= 0);
      const hid_t space = H5Dget_space(set);
      hsize_t extent[2] = {1U, 1U};
      H5Sget_simple_extent_dims(space, extent, nullptr);
      const hsize_t start[2] = {last_row ? extent[0] - 1U : 0U, 0U};
      const hsize_t count[2] = {1U, 1U};
      CHUI_REQUIRE(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, count, nullptr) >= 0);
      const hsize_t one = 1U;
      const hid_t memory = H5Screate_simple(1, &one, nullptr);
      double value = 0.0;
      CHUI_REQUIRE(H5Dread(set, H5T_NATIVE_DOUBLE, memory, space, H5P_DEFAULT, &value) >= 0);
      value += 1.0;
      CHUI_REQUIRE(H5Dwrite(set, H5T_NATIVE_DOUBLE, memory, space, H5P_DEFAULT, &value) >= 0);
      H5Sclose(memory);
      H5Sclose(space);
      H5Dclose(set);
      H5Fclose(file);
    }
    try {
      cosmosim::io::verifyScienceSnapshotMagneticOutputHdf5(path, payload);
    } catch (const std::exception&) {
      return false;
    }
    return true;
  };
  CHUI_REQUIRE(accepts(nullptr, false));
  for (const char* dataset : {"/PartType0/MagneticField", "/MHD/FaceFlux/face_flux_x_comoving"}) {
    CHUI_REQUIRE(!accepts(dataset, false));
    CHUI_REQUIRE(!accepts(dataset, true));
  }
  std::filesystem::remove(path);
}
#endif

void testTwoRefinementsInOnePlan() {
  const core::FrozenConfig frozen = seededConfig(
      "initial_field_seed = uniform\ninitial_field_uniform_b_x_comoving = 0.4\n"
      "initial_field_uniform_b_z_comoving = 0.1");
  core::SimulationState state = makeRoot(k_governed_leaf);
  const cosmosim::parallel::MpiContext mpi;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(stateBaseline(state));
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, core::UnitSystem{});
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  bridge.ensureMagneticState(state, integrator, domain, true);
  amr::ProductionAmrHydroOptions options{};
  options.adiabatic_index = k_gamma;
  options.regrid_memory_governor = &governor;
  {
    amr::ProductionAmrRegridPlan plan{};
    amr::ProductionAmrRegridOperation refine{};
    refine.kind = amr::AmrRegridOperationKind::kRefine;
    refine.patch = amr::patchDescriptorFromStateRow(state, 0U);
    refine.new_patch_ids = 8U;
    refine.new_gas_cell_ids = 8U * k_governed_cells;
    plan.operations.push_back(refine);
    plan.required_patch_ids = 8U;
    plan.required_gas_cell_ids = 8U * k_governed_cells;
    const std::uint64_t committed_before_first = governor.snapshot().committed_bytes;
    (void)bridge.applyMagnetizedRegridPlan(
        state, plan, firstRefinementWindow(), options, 1.0);
    requireGovernorOwnsState(governor, state, committed_before_first);
  }
  (void)bridge.stableTimeStep(state, integrator, domain, false);  // rebind
  amr::ProductionAmrRegridPlan plan{};
  for (std::size_t p = 0; p < 2U; ++p) {
    amr::ProductionAmrRegridOperation refine{};
    refine.kind = amr::AmrRegridOperationKind::kRefine;
    refine.patch = amr::patchDescriptorFromStateRow(state, p);
    refine.new_patch_ids = 8U;
    refine.new_gas_cell_ids = 8U * k_governed_cells;  // 8 ratio-two children x k_governed_leaf^3 cells
    plan.operations.push_back(refine);
  }
  plan.required_patch_ids = 16U;
  plan.required_gas_cell_ids = 16U * k_governed_cells;
  std::uint64_t max_patch = 0U;
  for (const auto id : state.patches.patch_id) max_patch = std::max(max_patch, id);
  std::uint64_t max_cell = 0U;
  for (const auto id : state.gas_cells.gas_cell_id) max_cell = std::max(max_cell, id);
  const std::uint64_t committed_before_second = governor.snapshot().committed_bytes;
  const auto summary = bridge.applyMagnetizedRegridPlan(
      state, plan, amr::rankStripedAmrRegridIdWindow(max_patch, max_cell, 0, 1, 16U, 16U * k_governed_cells),
      options, 1.0);
  CHUI_REQUIRE(summary.applied_refinements == 2U);
  CHUI_REQUIRE(state.magnetic_faces.patches.size() == 6U + 16U);
  requireGovernorOwnsState(governor, state, committed_before_second);
#if COSMOSIM_ENABLE_HDF5
  requireSnapshotReadbackOfMixedLevels(frozen, state);
#endif
}

// A03-01 negative fixture: insufficient budget. The governor admits the
// current state but not the regrid lifetimes; the refinement is refused
// before any mutation (gas topology, faces and baseline unchanged).
void testMagnetizedRegridRejectedOnLowHeadroom() {
  const core::FrozenConfig frozen = seededConfig(
      "initial_field_seed = uniform\ninitial_field_uniform_b_x_comoving = 0.3");
  core::SimulationState state = makeRoot(k_governed_leaf);
  const cosmosim::parallel::MpiContext mpi;
  core::MemoryGovernor sizing(core::MemoryGovernorPolicy{});
  sizing.setBaselineOwnedBytes(stateBaseline(state));
  std::uint64_t bind_leases = 0U;
  {
    wi::MhdRuntimeBridge seed_bridge(frozen.config, mpi, &sizing, core::UnitSystem{});
    core::IntegratorState integrator{};
    const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
                                   core::BoundaryCondition::kPeriodic};
    seed_bridge.ensureMagneticState(state, integrator, domain, true);
    (void)seed_bridge.stableTimeStep(state, integrator, domain, false);
    // Bind-time leases (row map, staging, and the stepper admission, which
    // stays pending until its first interval) the limited bridge needs.
    bind_leases = sizing.snapshot().committed_bytes + sizing.snapshot().reserved_bytes;
  }
  const std::uint64_t live = stateBaseline(state);
  // Room for the live state and the bind leases plus 1 KiB: the regrid's
  // face scratch and replacement layout cannot fit.
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = live + bind_leases + 1024U});
  governor.setBaselineOwnedBytes(live);
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, core::UnitSystem{});
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  (void)bridge.stableTimeStep(state, integrator, domain, false);  // bind, never reseed
  const core::MagneticFaceSoa faces_before = state.magnetic_faces;
  const std::uint64_t pending_before = governor.snapshot().reserved_bytes;
  amr::ProductionAmrRegridPlan plan{};
  amr::ProductionAmrRegridOperation refine{};
  refine.kind = amr::AmrRegridOperationKind::kRefine;
  refine.patch = amr::patchDescriptorFromStateRow(state, 0U);
  refine.new_patch_ids = 8U;
  refine.new_gas_cell_ids = 8U * k_governed_cells;
  plan.operations.push_back(refine);
  plan.required_patch_ids = 8U;
  plan.required_gas_cell_ids = 8U * k_governed_cells;
  amr::ProductionAmrHydroOptions options{};
  options.adiabatic_index = k_gamma;
  options.regrid_memory_governor = &governor;
  bool refused = false;
  try {
    (void)bridge.applyMagnetizedRegridPlan(
        state, plan, firstRefinementWindow(), options, 1.0);
  } catch (const std::exception&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(state.patches.size() == 1U && state.magnetic_faces.patches.size() == 1U);
  CHUI_REQUIRE(state.magnetic_faces.face_flux_x_comoving == faces_before.face_flux_x_comoving);
  CHUI_REQUIRE(governor.snapshot().baseline_owned_bytes == live);
  CHUI_REQUIRE(governor.snapshot().reserved_bytes == pending_before);
  // A bridge without the shared governor is refused (A03-02 ownership).
  amr::ProductionAmrHydroOptions foreign = options;
  core::MemoryGovernor other(core::MemoryGovernorPolicy{});
  foreign.regrid_memory_governor = &other;
  refused = false;
  try {
    (void)bridge.applyMagnetizedRegridPlan(
        state, plan, firstRefinementWindow(), foreign, 1.0);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
}

void testMagneticPatchMigrationCommit() {
  const core::FrozenConfig frozen = seededConfig(
      "initial_field_seed = uniform\ninitial_field_uniform_b_x_comoving = 0.3\n"
      "initial_field_uniform_b_y_comoving = -0.2");
  core::SimulationState source = makeRoot();
  const cosmosim::parallel::MpiContext mpi;
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, nullptr, core::UnitSystem{});
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  bridge.ensureMagneticState(source, integrator, domain, true);
  const core::MagneticFaceSoa faces_before = source.magnetic_faces;
  const std::uint32_t index = 0U;
  std::vector<core::AmrPatchMigrationRecord> records =
      source.packAmrPatchMigrationRecords(std::span<const std::uint32_t>(&index, 1));
  CHUI_REQUIRE(records.size() == 1U && records[0].has_magnetic_faces);
  CHUI_REQUIRE(records[0].magnetic_flux_x_comoving.size() == 5U * 4U * 4U);
  // Destination (rank 1, no magnetic state yet).
  records[0].patch.owning_rank = 1U;
  for (auto& gas : records[0].gas_cell_records) gas.owning_rank = 1U;
  core::SimulationState destination;
  // Pass 09 (M08-04): the run-wide identity is agreed collectively from the
  // configuration and the run state (here: the source rank holds the field);
  // the empty destination adopts it, never the payload's.
  const core::AmrMagneticMigrationIdentity identity =
      wi::agreeMagneticMigrationIdentity(source, frozen.config, mpi);
  CHUI_REQUIRE(identity.specified && identity.enabled);
  // Without the run-wide identity an inbound magnetic patch is refused.
  {
    core::AmrPatchMigrationCommit unspecified{};
    unspecified.world_rank = 1;
    unspecified.inbound_records = records;
    core::SimulationState empty;
    bool refused_unspecified = false;
    try {
      empty.commitAmrPatchMigration(unspecified);
    } catch (const std::invalid_argument&) {
      refused_unspecified = true;
    }
    CHUI_REQUIRE(refused_unspecified && empty.magnetic_faces.patches.empty());
  }
  // A disabled run refuses magnetic payloads; a provider mismatch is refused;
  // a stale lattice generation is refused.
  for (int variant = 0; variant < 3; ++variant) {
    core::AmrPatchMigrationCommit bad{};
    bad.world_rank = 1;
    bad.magnetic_identity = identity;
    bad.inbound_records = records;
    if (variant == 0) bad.magnetic_identity.enabled = false;
    if (variant == 1) bad.magnetic_identity.coefficient_table_sha256 = "different-provider";
    if (variant == 2) bad.inbound_records[0].magnetic_record.geometry_generation ^= 0x10U;
    core::SimulationState empty;
    bool refused_variant = false;
    try {
      empty.commitAmrPatchMigration(bad);
    } catch (const std::invalid_argument&) {
      refused_variant = true;
    }
    CHUI_REQUIRE(refused_variant && empty.magnetic_faces.patches.empty());
  }
  core::AmrPatchMigrationCommit inbound{};
  inbound.world_rank = 1;
  inbound.magnetic_identity = identity;
  inbound.inbound_records = records;
  destination.commitAmrPatchMigration(inbound);
  CHUI_REQUIRE(destination.magnetic_faces.patches.size() == 1U);
  CHUI_REQUIRE(destination.magnetic_faces.coefficient_table_sha256 ==
               faces_before.coefficient_table_sha256);
  CHUI_REQUIRE(std::equal(destination.magnetic_faces.face_flux_y_comoving.begin(),
                          destination.magnetic_faces.face_flux_y_comoving.end(),
                          faces_before.face_flux_y_comoving.begin()));
  // Source: the outbound patch's faces leave with it.
  core::AmrPatchMigrationCommit outbound{};
  outbound.world_rank = 0;
  outbound.magnetic_identity = identity;
  outbound.outbound_local_patch_indices = {0U};
  source.commitAmrPatchMigration(outbound);
  CHUI_REQUIRE(source.magnetic_faces.patches.empty());
  // An unmagnetized inbound patch into a magnetized state is refused.
  core::AmrPatchMigrationRecord bare = records[0];
  bare.has_magnetic_faces = false;
  bare.patch.patch_id = 77U;
  bool refused = false;
  try {
    core::AmrPatchMigrationCommit bad{};
    bad.world_rank = 1;
    bad.magnetic_identity = identity;
    bad.inbound_records = {bare};
    destination.commitAmrPatchMigration(bad);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
}

#if COSMOSIM_ENABLE_HDF5
void writeIcFile(const std::filesystem::path& path, const core::MagneticFaceSoa& faces,
                 double scale_factor) {
  const hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t root = H5Gopen2(file, "/", H5P_DEFAULT);
  const std::string contract(cosmosim::io::k_mhd_face_flux_ic_contract);
  const hid_t type = H5Tcopy(H5T_C_S1);
  H5Tset_size(type, contract.size());
  const hid_t space = H5Screate(H5S_SCALAR);
  const hid_t attribute = H5Acreate2(root, "ic_contract", type, space, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(attribute, type, contract.data());
  H5Aclose(attribute);
  H5Sclose(space);
  H5Tclose(type);
  H5Gclose(root);
  cosmosim::io::MhdRestartGroupMetadata metadata{};
  metadata.reference_contract = std::string(cosmosim::io::k_mhd_restart_reference_contract);
  metadata.coefficient_table_sha256 = faces.coefficient_table_sha256;
  metadata.scale_factor = scale_factor;
  cosmosim::io::writeMhdRestartGroup(static_cast<std::int64_t>(file), faces, metadata);
  H5Fclose(file);
}

void testCertifiedFaceFluxImportAndFaceFluxOutput() {
  // Reference field from a seeded run.
  const core::FrozenConfig seed = seededConfig(
      "initial_field_seed = circular_alfven\ninitial_field_uniform_b_x_comoving = 0.5\n"
      "initial_field_amplitude_comoving = 0.1\ninitial_field_length_comoving = 1.0");
  core::SimulationState reference = makeRoot();
  const cosmosim::parallel::MpiContext mpi;
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  {
    wi::MhdRuntimeBridge bridge(seed.config, mpi, nullptr, core::UnitSystem{});
    bridge.ensureMagneticState(reference, integrator, domain, true);
  }
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "chui_mhd_ic_import";
  std::filesystem::create_directories(dir);
  const std::filesystem::path good = dir / "good.hdf5";
  const std::filesystem::path wrong_epoch = dir / "wrong_epoch.hdf5";
  writeIcFile(good, reference.magnetic_faces, 1.0);
  writeIcFile(wrong_epoch, reference.magnetic_faces, 0.5);
  // Import: bitwise identical authoritative faces.
  {
    const core::FrozenConfig imported = seededConfig(
        "initial_field_seed = imported_face_flux\ninitial_field_path = " + good.string());
    core::SimulationState state = makeRoot();
    wi::MhdRuntimeBridge bridge(imported.config, mpi, nullptr, core::UnitSystem{});
    bridge.ensureMagneticState(state, integrator, domain, true);
    CHUI_REQUIRE(state.magnetic_faces.face_flux_x_comoving.size() ==
                 reference.magnetic_faces.face_flux_x_comoving.size());
    CHUI_REQUIRE(std::equal(state.magnetic_faces.face_flux_z_comoving.begin(),
                            state.magnetic_faces.face_flux_z_comoving.end(),
                            reference.magnetic_faces.face_flux_z_comoving.begin()));
  }
  // Wrong cosmological epoch: refused, nothing installed.
  {
    const core::FrozenConfig imported = seededConfig(
        "initial_field_seed = imported_face_flux\ninitial_field_path = " + wrong_epoch.string());
    core::SimulationState state = makeRoot();
    wi::MhdRuntimeBridge bridge(imported.config, mpi, nullptr, core::UnitSystem{});
    bool refused = false;
    try {
      bridge.ensureMagneticState(state, integrator, domain, true);
    } catch (const std::exception&) {
      refused = true;
    }
    CHUI_REQUIRE(refused);
    CHUI_REQUIRE(state.magnetic_faces.empty());
  }
  // Pass 09 (M07-04/M07-05): fail-closed import fixtures. Each file is the
  // good file with ONE corruption written directly through HDF5 (the writer
  // itself refuses non-finite authority). Every import must be refused with
  // NOTHING installed.
  {
    const auto poison = [&](const std::filesystem::path& target, const char* dataset_name,
                            hsize_t index, auto value, hid_t memory_type) {
      std::filesystem::copy_file(good, target, std::filesystem::copy_options::overwrite_existing);
      const hid_t file = H5Fopen(target.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      CHUI_REQUIRE(file >= 0);
      const hid_t dataset = H5Dopen2(file, (std::string("/state/mhd/") + dataset_name).c_str(), H5P_DEFAULT);
      CHUI_REQUIRE(dataset >= 0);
      const hid_t file_space = H5Dget_space(dataset);
      const hsize_t one = 1;
      H5Sselect_hyperslab(file_space, H5S_SELECT_SET, &index, nullptr, &one, nullptr);
      const hid_t memory_space = H5Screate_simple(1, &one, nullptr);
      CHUI_REQUIRE(H5Dwrite(dataset, memory_type, memory_space, file_space, H5P_DEFAULT, &value) >= 0);
      H5Sclose(memory_space);
      H5Sclose(file_space);
      H5Dclose(dataset);
      H5Fclose(file);
    };
    const auto refused = [&](const std::filesystem::path& target) {
      const core::FrozenConfig imported = seededConfig(
          "initial_field_seed = imported_face_flux\ninitial_field_path = " + target.string());
      core::SimulationState state = makeRoot();
      wi::MhdRuntimeBridge bridge(imported.config, mpi, nullptr, core::UnitSystem{});
      bool threw = false;
      try {
        bridge.ensureMagneticState(state, integrator, domain, true);
      } catch (const std::exception&) {
        threw = true;
      }
      return threw && state.magnetic_faces.empty();
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    int case_index = 0;
    for (const char* lane : {"face_flux_x_comoving", "face_flux_y_comoving", "face_flux_z_comoving"}) {
      for (const double poison_value : {nan, inf, -inf}) {
        const std::filesystem::path target = dir / ("poison_" + std::to_string(case_index++) + ".hdf5");
        poison(target, lane, 7U, poison_value, H5T_NATIVE_DOUBLE);
        CHUI_REQUIRE(refused(target));  // NaN in every orientation, +-Inf
      }
    }
    // Non-solenoidal: one interior x face perturbed.
    {
      const std::filesystem::path target = dir / "divergent.hdf5";
      const double original = reference.magnetic_faces.face_flux_x_comoving[9];
      poison(target, "face_flux_x_comoving", 9U, original + 1.0e-3, H5T_NATIVE_DOUBLE);
      CHUI_REQUIRE(refused(target));
    }
    // Malformed offsets (terminal and interior), missing patch, duplicate id.
    {
      const std::filesystem::path target = dir / "bad_offset.hdf5";
      poison(target, "face_offset_x", 1U, std::uint64_t{3}, H5T_NATIVE_UINT64);
      CHUI_REQUIRE(refused(target));
      const std::filesystem::path origin = dir / "bad_offset_origin.hdf5";
      poison(origin, "face_offset_y", 0U, std::uint64_t{1}, H5T_NATIVE_UINT64);
      CHUI_REQUIRE(refused(origin));
      const std::filesystem::path missing = dir / "missing_patch.hdf5";
      poison(missing, "patch_id", 0U, std::uint64_t{0xDEADBEEFULL}, H5T_NATIVE_UINT64);
      CHUI_REQUIRE(refused(missing));
      const std::filesystem::path stale = dir / "stale_generation.hdf5";
      poison(stale, "geometry_generation", 0U, std::uint64_t{0x5ULL}, H5T_NATIVE_UINT64);
      CHUI_REQUIRE(refused(stale));
    }
    // Locally solenoidal but incompatible with its (periodic) neighbour: a
    // +delta circulation chain from the lower x plane through the y faces to
    // the upper y plane keeps every cell solenoidal while the periodic shared
    // faces disagree; the transactional acceptance must refuse it.
    {
      core::MagneticFaceSoa chained = reference.magnetic_faces;
      const core::MagneticFacePatchRecord& r = chained.patches[0];
      const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(r);
      const double delta = 1.0e-3;
      chained.face_flux_x_comoving[r.flux_x_offset + g.faceIndexX(0, 0, 0)] += delta;
      for (std::size_t j = 1; j <= g.ny; ++j) {
        chained.face_flux_y_comoving[r.flux_y_offset + g.faceIndexY(0, j, 0)] += delta;
      }
      const std::filesystem::path target = dir / "incompatible.hdf5";
      writeIcFile(target, chained, 1.0);
      CHUI_REQUIRE(refused(target));
    }
  }
  // /MHD/FaceFlux readback (optional v7 science output group).
  {
    const std::filesystem::path out = dir / "face_flux_output.hdf5";
    const hid_t file = H5Fcreate(out.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    cosmosim::io::MhdRestartGroupMetadata metadata{};
    metadata.reference_contract = std::string(cosmosim::io::k_mhd_restart_reference_contract);
    metadata.scale_factor = 1.0;
    cosmosim::io::writeMhdRestartGroup(static_cast<std::int64_t>(file), reference.magnetic_faces,
                                       metadata, "/MHD/FaceFlux");
    cosmosim::io::MhdRestartExpectation expected{};
    expected.reference_contract = metadata.reference_contract;
    const core::MagneticFaceSoa back = cosmosim::io::readMhdRestartGroup(
        static_cast<std::int64_t>(file), expected, nullptr, "/MHD/FaceFlux");
    H5Fclose(file);
    CHUI_REQUIRE(back.patches.size() == reference.magnetic_faces.patches.size());
    CHUI_REQUIRE(std::equal(back.face_flux_x_comoving.begin(), back.face_flux_x_comoving.end(),
                            reference.magnetic_faces.face_flux_x_comoving.begin()));
  }
  std::filesystem::remove_all(dir);
}
#endif

// The same magnetized interval at a = 0.1 with one code length = 1 Mpc and
// = 1 kpc (scale = 1000). Mass and velocity units are fixed, so lengths scale
// by s, densities and pressures by s^-3, B_code by s^-3/2 and times by s.
struct ScaledInterval {
  core::SimulationState state;
  double dt = 0.0;
};

ScaledInterval runScaledInterval(double s) {
  const double volume = s * s * s;
  const double field = 1.0 / std::sqrt(volume);
  std::ostringstream seed;
  seed.precision(17);
  seed << "initial_field_seed = circular_alfven\ninitial_field_uniform_b_x_comoving = " << 0.5 * field
       << "\ninitial_field_amplitude_comoving = " << 0.1 * field
       << "\ninitial_field_length_comoving = " << s;
  const core::FrozenConfig frozen = seededConfig(seed.str());
  ScaledInterval result{.state = makeRoot(k_governed_leaf)};
  core::SimulationState& state = result.state;
  state.patches.extent_x_comoving[0] *= s;
  state.patches.extent_y_comoving[0] *= s;
  state.patches.extent_z_comoving[0] *= s;
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    state.cells.center_x_comoving[row] *= s;
    state.cells.center_y_comoving[row] *= s;
    state.cells.center_z_comoving[row] *= s;
    state.gas_cells.density_code[row] /= volume;
    state.gas_cells.pressure_code[row] /= volume;
  }
  const cosmosim::parallel::MpiContext mpi;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(stateBaseline(state));
  core::UnitSystem units{};
  units.length_si_per_code /= s;
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, units);
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {s, s, s}, core::BoundaryCondition::kPeriodic};
  core::IntegratorState integrator{};
  integrator.current_scale_factor = 0.1;
  bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  result.dt = 0.5 * bridge.stableTimeStep(state, integrator, domain, /*cosmological=*/true);
  integrator.dt_time_code = result.dt;
  core::StepContext context{.state = state, .integrator_state = integrator};
  context.timeline_step.cosmological = true;
  context.timeline_step.dt_time_code = result.dt;
  context.timeline_step.scale_factor_begin = 0.1;
  context.timeline_step.scale_factor_end = 0.1005;
  // a_dot / a of this interval, a rate: scales by 1/s through dt.
  context.timeline_step.hubble_begin_code = 0.005 / result.dt;
  context.timeline_step.hubble_end_code = 0.005 / result.dt;
  bridge.advance(context, domain, 1.0);
  return result;
}

void testIntervalIsUnitInvariantAtHighRedshift() {
  constexpr double s = 1000.0;
  constexpr double volume = s * s * s;
  const ScaledInterval mpc = runScaledInterval(1.0);
  const ScaledInterval kpc = runScaledInterval(s);
  const auto close = [](double a, double b, double scale) { return std::abs(a - b) <= 1.0e-12 * scale; };
  CHUI_REQUIRE(close(kpc.dt / s, mpc.dt, mpc.dt));
  const auto& a = mpc.state.gas_cells;
  const auto& b = kpc.state.gas_cells;
  bool moved = false;
  for (std::size_t row = 0; row < mpc.state.cells.size(); ++row) {
    CHUI_REQUIRE(close(b.density_code[row] * volume, a.density_code[row], a.density_code[row]));
    CHUI_REQUIRE(close(b.pressure_code[row] * volume, a.pressure_code[row], a.pressure_code[row]));
    CHUI_REQUIRE(close(b.velocity_x_peculiar[row], a.velocity_x_peculiar[row], a.sound_speed_code[row]));
    CHUI_REQUIRE(close(b.velocity_y_peculiar[row], a.velocity_y_peculiar[row], a.sound_speed_code[row]));
    CHUI_REQUIRE(close(b.velocity_z_peculiar[row], a.velocity_z_peculiar[row], a.sound_speed_code[row]));
    moved = moved || std::abs(a.velocity_y_peculiar[row]) > 1.0e-6;
  }
  CHUI_REQUIRE(moved);
  // Face flux = B * area: s^-3/2 * s^2 = s^1/2.
  const auto& fa = mpc.state.magnetic_faces.face_flux_y_comoving;
  const auto& fb = kpc.state.magnetic_faces.face_flux_y_comoving;
  CHUI_REQUIRE(fa.size() == fb.size() && !fa.empty());
  double largest = 0.0;
  for (const double value : fa) largest = std::max(largest, std::abs(value));
  CHUI_REQUIRE(largest > 0.0);
  for (std::size_t i = 0; i < fa.size(); ++i) CHUI_REQUIRE(close(fb[i] / std::sqrt(s), fa[i], largest));
}

// B10: the dual-energy tracer is rebuilt from the persisted internal energy,
// so a run continued from the canonical state (which is what a restart holds:
// gas lanes, face fluxes and the ledger sidecar) by a fresh bridge is bitwise
// the run that was not interrupted. Cold supersonic flow, so the selection
// takes the tracer.
void testDualEnergyThroughBridge(const std::string& mode) {
  const core::FrozenConfig frozen = core::loadFrozenConfigFromString(
      std::string(k_config) +
          "dual_energy = " + mode + "\n[mhd_io]\ninitial_field_seed = circular_alfven\n"
          "initial_field_uniform_b_x_comoving = 0.05\ninitial_field_amplitude_comoving = 0.01\n"
          "initial_field_length_comoving = 1.0\n",
      "mhd_dual_lifecycle");
  const cosmosim::parallel::MpiContext mpi;
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  core::SimulationState state = makeRoot(k_governed_leaf);
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    const double rho = state.gas_cells.density_code[row];
    state.gas_cells.pressure_code[row] = 1.0e-7;
    state.gas_cells.internal_energy_code[row] = 1.0e-7 / ((k_gamma - 1.0) * rho);
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma * 1.0e-7 / rho);
    state.gas_cells.velocity_x_peculiar[row] = 1.0;
    state.gas_cells.velocity_y_peculiar[row] = 0.1 * std::sin(6.283185307179586 * state.cells.center_x_comoving[row]);
  }
  core::IntegratorState integrator{};
  integrator.current_scale_factor = 1.0;
  const auto step = [&](wi::MhdRuntimeBridge& bridge, core::SimulationState& target, double dt) {
    integrator.dt_time_code = dt;
    core::StepContext context{.state = target, .integrator_state = integrator};
    context.timeline_step.dt_time_code = dt;
    context.timeline_step.scale_factor_begin = 1.0;
    context.timeline_step.scale_factor_end = 1.0;
    bridge.advance(context, domain, 1.0);
  };
  wi::MhdRuntimeBridge first(frozen.config, mpi, nullptr, core::UnitSystem{});
  first.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  const double dt = 0.5 * first.stableTimeStep(state, integrator, domain, /*cosmological=*/false);
  step(first, state, dt);
  const core::ModuleSidecarBlock* ledger = state.sidecars.find("mhd_dual_energy_ledger");
  CHUI_REQUIRE(ledger != nullptr);
  const auto text = [](const core::ModuleSidecarBlock& block) {
    return std::string(reinterpret_cast<const char*>(block.payload.data()), block.payload.size());
  };
  CHUI_REQUIRE(text(*ledger).find("\nqualification=standard\n") != std::string::npos);
  CHUI_REQUIRE(text(*ledger).find("\nentropy_cell_selections=0\n") == std::string::npos);
  core::SimulationState resumed = state;
  step(first, state, dt);
  wi::MhdRuntimeBridge second(frozen.config, mpi, nullptr, core::UnitSystem{});
  second.ensureMagneticState(resumed, integrator, domain, /*allow_seed=*/false);
  step(second, resumed, dt);
  const auto same = [](const auto& a, const auto& b) { return std::equal(a.begin(), a.end(), b.begin(), b.end()); };
  CHUI_REQUIRE(same(state.gas_cells.density_code, resumed.gas_cells.density_code));
  CHUI_REQUIRE(same(state.gas_cells.internal_energy_code, resumed.gas_cells.internal_energy_code));
  CHUI_REQUIRE(same(state.gas_cells.velocity_x_peculiar, resumed.gas_cells.velocity_x_peculiar));
  CHUI_REQUIRE(same(state.magnetic_faces.face_flux_x_comoving, resumed.magnetic_faces.face_flux_x_comoving));
  CHUI_REQUIRE(text(*state.sidecars.find("mhd_dual_energy_ledger")) ==
               text(*resumed.sidecars.find("mhd_dual_energy_ledger")));
  for (const double u : state.gas_cells.internal_energy_code) CHUI_REQUIRE(u > 0.0 && std::isfinite(u));
}

}  // namespace

int main() {
#if !COSMOSIM_ENABLE_HDF5
  // Production contract (runtime_capabilities.cpp): MHD is refused in builds
  // without HDF5, because restart v26 / snapshot v7 are its only magnetic
  // persistence authorities. Report SKIP instead of a spurious failure.
  return 77;
#else
  testMagnetizedRegridThroughBridge();
  testRefinementCheckFollowsCellPositions();
  testTwoRefinementsInOnePlan();
  testMagnetizedRegridRejectedOnLowHeadroom();
  testMagneticPatchMigrationCommit();
  testCertifiedFaceFluxImportAndFaceFluxOutput();
  testIntervalIsUnitInvariantAtHighRedshift();
  testDualEnergyThroughBridge("entropy_v1");
  testDualEnergyThroughBridge("entropy_shock_v1");
  return 0;
#endif
}
