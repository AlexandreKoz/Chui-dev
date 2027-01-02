#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/mhd/mhd_geometry.hpp"
#include "cosmosim/mhd/mhd_induction.hpp"
#include "cosmosim/mhd/mhd_riemann.hpp"
#include "cosmosim/mhd/mhd_state.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"
#include "cosmosim/mhd/mhd_validation.hpp"

namespace cosmosim::mhd {

enum class MhdReconstructionMode : std::uint8_t { kPlmMc = 0, kPpm = 1 };
enum class MhdTimeIntegrator : std::uint8_t { kSsprk2 = 0 };
enum class MhdDivergencePolicy : std::uint8_t { kStrictCt = 0 };
enum class MhdEmfScheme : std::uint8_t { kUctHll = 0 };
enum class MhdSpatialMethod : std::uint8_t { kFiniteVolumeUnsplit = 0 };
enum class MhdMagneticRepresentation : std::uint8_t { kFaceFluxCt = 0 };

[[nodiscard]] std::string_view mhdReconstructionName(MhdReconstructionMode mode) noexcept;

// Ghost depth required by each reconstruction (CHUI-MHD-REF v1.0 section 6.2):
// PLM-MC needs cells i-1..i+1 for the face states of cell i and the face sweep
// reconstructs cells -1..n, hence 2 ghost layers; bounded PPM needs i-2..i+2,
// hence 3. The UCT-HLL builder needs 2 (MC corner slopes at cell -1).
[[nodiscard]] constexpr std::size_t mhdGhostCells(MhdReconstructionMode mode) noexcept {
  return mode == MhdReconstructionMode::kPpm ? 3U : 2U;
}
inline constexpr std::size_t k_mhd_staggered_tangential_ghost = 2U;

struct MhdNumericsPolicy {
  MhdReconstructionMode reconstruction = MhdReconstructionMode::kPpm;
  MhdRiemann::Solver riemann = MhdRiemann::Solver::kHlld;
  MhdEmfScheme emf_scheme = MhdEmfScheme::kUctHll;
  MhdTimeIntegrator time_integrator = MhdTimeIntegrator::kSsprk2;
  MhdDivergencePolicy divergence_policy = MhdDivergencePolicy::kStrictCt;
  // Calorically perfect gas. REF-v1 certification uses 5/3; the runtime
  // adapter rejects any EOS whose MHD-compatible closure is not established.
  double gamma_adiabatic = k_mhd_gamma_default;
  double cfl_ideal = 0.30;
  std::int32_t max_step_retries = 8;
  double fallback_fraction_limit = 0.001;
  double floor_energy_fraction_limit = 1.0e-8;
  // Post-step strict-CT divergence acceptance (G03 normalization).
  double divergence_tolerance = 1.0e-11;
  bool deterministic = true;
  MhdStiffnessLimits stiffness{};
  // Gas thermodynamic closure (the effective multiphase ISM), applied to every
  // face and cell state the gas gate admits; null is the calorically perfect
  // gas. Not owned; must outlive the operator.
  const hydro::HydroThermodynamicClosure* thermodynamic_closure = nullptr;

  [[nodiscard]] std::size_t ghostCells() const noexcept { return mhdGhostCells(reconstruction); }
};

// Gas patch state (comoving conserved). In MHD mode the energy lane is the
// single authoritative total energy E_c = rho_c e + K_c + B_c^2/(2a); the
// cell-centred B_c entering M_c is always re-derived from the authoritative
// face fluxes, never stored here.
class MhdGasStateSoa final {
 public:
  static constexpr std::size_t k_lane_count = 6U;
  // Optional lanes follow the six, in this order and only when present: the
  // dual-energy entropy lane (contract v01, rho s), then the grey cosmic ray
  // energy density (comoving volume).
  static constexpr std::size_t k_max_lane_count = 8U;
  // Boundary-face records hold one value per lane and, with cosmic rays, the
  // face CR pressure (for the gas work, refluxed with the force).
  static constexpr std::size_t k_max_record_width = k_max_lane_count + 1U;

  MhdGasStateSoa() = default;
  explicit MhdGasStateSoa(std::size_t cell_count, bool with_entropy = false, bool with_cosmic_rays = false);
  void resize(std::size_t cell_count);
  // Sets which optional lanes exist, then resizes (used before allocation).
  void resize(std::size_t cell_count, bool with_entropy, bool with_cosmic_rays = false);
  [[nodiscard]] std::size_t size() const noexcept { return m_rho.size(); }
  [[nodiscard]] bool hasEntropy() const noexcept { return m_with_entropy; }
  [[nodiscard]] std::size_t laneCount() const noexcept {
    return k_lane_count + (m_with_entropy ? 1U : 0U) + (m_with_cosmic_rays ? 1U : 0U);
  }
  [[nodiscard]] std::size_t recordWidth() const noexcept { return laneCount() + (hasCosmicRays() ? 1U : 0U); }
  [[nodiscard]] bool hasCosmicRays() const noexcept { return m_with_cosmic_rays; }
  // Empty without cosmic rays, which then allocate nothing.
  [[nodiscard]] std::span<double> cosmicRayEnergy() noexcept { return m_cosmic_ray.span(); }
  [[nodiscard]] std::span<const double> cosmicRayEnergy() const noexcept { return m_cosmic_ray.span(); }
  // Empty without the entropy lane, which then allocates nothing.
  [[nodiscard]] std::span<double> entropy() noexcept { return m_entropy.span(); }
  [[nodiscard]] std::span<const double> entropy() const noexcept { return m_entropy.span(); }
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept;

  [[nodiscard]] std::span<double> rho() noexcept { return m_rho.span(); }
  [[nodiscard]] std::span<const double> rho() const noexcept { return m_rho.span(); }
  [[nodiscard]] std::span<double> momentumX() noexcept { return m_mx.span(); }
  [[nodiscard]] std::span<const double> momentumX() const noexcept { return m_mx.span(); }
  [[nodiscard]] std::span<double> momentumY() noexcept { return m_my.span(); }
  [[nodiscard]] std::span<const double> momentumY() const noexcept { return m_my.span(); }
  [[nodiscard]] std::span<double> momentumZ() noexcept { return m_mz.span(); }
  [[nodiscard]] std::span<const double> momentumZ() const noexcept { return m_mz.span(); }
  [[nodiscard]] std::span<double> totalEnergy() noexcept { return m_energy.span(); }
  [[nodiscard]] std::span<const double> totalEnergy() const noexcept { return m_energy.span(); }
  [[nodiscard]] std::span<double> metalMass() noexcept { return m_metal.span(); }
  [[nodiscard]] std::span<const double> metalMass() const noexcept { return m_metal.span(); }
  [[nodiscard]] std::span<double> lane(std::size_t index) noexcept;
  [[nodiscard]] std::span<const double> lane(std::size_t index) const noexcept;

  // Gas lanes only (rho, m, E, metal density); the B lanes of the returned
  // MhdConservedState are zero and must be filled from face fluxes.
  [[nodiscard]] MhdConservedState loadGas(std::size_t cell) const noexcept;
  void storeGas(std::size_t cell, const MhdConservedState& state) noexcept;
  void copyFrom(const MhdGasStateSoa& other);
  // this = alpha * lhs + beta * rhs (all lanes, cell-wise).
  void assignLinearCombination(double alpha, const MhdGasStateSoa& lhs,
                               double beta, const MhdGasStateSoa& rhs);

 private:
  MhdDoubleArray m_rho;
  MhdDoubleArray m_mx;
  MhdDoubleArray m_my;
  MhdDoubleArray m_mz;
  MhdDoubleArray m_energy;
  MhdDoubleArray m_metal;
  MhdDoubleArray m_entropy;
  MhdDoubleArray m_cosmic_ray;
  bool m_with_entropy = false;
  bool m_with_cosmic_rays = false;
};

// Numerical gas fluxes on the six patch-boundary face planes. A boundary face
// flux is not applied by the patch sweep: the level stepper reconciles each
// shared logical face from its deterministic owner (identical flux on both
// sides, exact conservation) and then applies it. Storage is O(patch surface).
// View of the stage-state gas that owns the cells a flux application updates.
// `first` is the offset of those cells inside `geometry` (a tile's origin).
struct MhdStageVelocity {
  const MhdGasStateSoa* gas = nullptr;
  const MhdPatchGeometry* geometry = nullptr;
  std::array<std::size_t, 3> first{};
  [[nodiscard]] double operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t axis) const noexcept {
    const std::size_t cell = geometry->cellIndex(first[0] + i, first[1] + j, first[2] + k);
    return gas->lane(1U + axis)[cell] / gas->lane(0U)[cell];
  }
};

struct MhdBoundaryFaceFluxes {
  static constexpr std::size_t k_values_per_face = MhdGasStateSoa::k_lane_count;
  std::size_t nx = 0;
  std::size_t ny = 0;
  std::size_t nz = 0;
  // Values stored per face: the gas lane count of the patch (6, or 7 with rho s).
  std::size_t width = k_values_per_face;
  // [axis][side]: side 0 = lower plane (face index 0), 1 = upper (index n).
  std::array<std::array<MhdDoubleArray, 2>, 3> values{};

  void resize(const MhdPatchGeometry& geometry, std::size_t values_per_face = k_values_per_face);
  [[nodiscard]] std::size_t faceCount(std::size_t axis) const noexcept;
  // Tangential coordinates (t1, t2) are the cyclic successors of `axis`.
  [[nodiscard]] double* at(std::size_t axis, std::size_t side, std::size_t t1,
                           std::size_t t2) noexcept;
  [[nodiscard]] const double* at(std::size_t axis, std::size_t side, std::size_t t1,
                                 std::size_t t2) const noexcept;
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept;
};

// Dual-energy contract v01 (mhd.dual_energy = entropy_v1 or entropy_shock_v1).
struct MhdDualEnergyThresholds {
  double eta = 1.0e-3;   // local: U_E >= eta E
  double eta2 = 1.0e-3;  // neighbourhood: U_E >= eta2 max(E over cell and face neighbours)
  // entropy_shock_v1: cells the shock sensor flags keep U_E when it exceeds the
  // entropy value (contract section 8). Needs PPM (three ghost layers).
  bool shock_sensor = false;
};

// Every energy change the selection makes, in energy (density times volume),
// split by the larger of the kinetic and magnetic energy of the cell.
struct MhdDualEnergyLedger {
  double signed_kinetic_dominated = 0.0;
  double absolute_kinetic_dominated = 0.0;
  double signed_magnetic_dominated = 0.0;
  double absolute_magnetic_dominated = 0.0;
  std::uint64_t entropy_cells = 0U;

  MhdDualEnergyLedger& operator+=(const MhdDualEnergyLedger& rhs) noexcept;
};

[[nodiscard]] bool mhdUsesTotalEnergy(double thermal_from_total, double total_energy,
                                      double neighbourhood_energy,
                                      const MhdDualEnergyThresholds& thresholds) noexcept;
// rho s, s = p / rho^gamma, for a thermal energy density p / (gamma - 1).
[[nodiscard]] double mhdEntropyDensityFromThermal(double rho, double thermal, double gamma) noexcept;
// Selection for one cell after a stage. Either resets rho s from E (E kept), or
// rebuilds E from rho s and books the difference times `volume`. Returns false,
// leaving both untouched, when the entropy energy is not finite and positive.
[[nodiscard]] bool mhdApplyDualEnergyCell(double rho, double kinetic, double magnetic,
                                          double total_energy_before, double neighbourhood_energy,
                                          double gamma, const MhdDualEnergyThresholds& thresholds,
                                          double volume, double& total_energy,
                                          double& entropy_density,
                                          MhdDualEnergyLedger& ledger) noexcept;

struct MhdStageCounters {
  std::uint64_t faces_solved = 0U;
  std::uint64_t hlle_fallback_faces = 0U;
  std::uint64_t first_order_faces = 0U;
  std::uint64_t ppm_characteristic_fallback_cells = 0U;
  std::uint64_t edges_built = 0U;

  MhdStageCounters& operator+=(const MhdStageCounters& rhs) noexcept;
};

// Patch-local phase workspace. One instance per active patch; reused across
// SSPRK2 stages, RKL stages and Hall subcycles (stage count never multiplies
// residency). All lanes are MhdDoubleArray with retained capacity accounted
// by ownedCapacityBytes().
// Pass 05 (M05-01): the ONE lane descriptor of MhdStageWorkspace. Allocation
// (MhdStageWorkspace::resize/reserve), the standalone patch estimator
// (estimatePatchMemory) and the level-stepper planner
// (MhdLevelStepper::planMemory) all derive their lane counts from
// mhdStageWorkspaceLayout(), so a new scratch lane cannot be allocated without
// being planned. Lane order (fixed):
//   [0, 9)    primitives rho, vx, vy, vz, p, bx, by, bz, metal: (n+2g)^3
//   [9, 12)   staggered normal field, axis a: (n_a+1)(n_t1+2gt)(n_t2+2gt)
//   [12, 24)  face signals, axis a x {speed+, speed-, R-UCT corr t1, t2}:
//             (n_a+1)(n_t1+2)(n_t2+2)        (MhdFaceSignalPatch)
//   [24, 27)  stage EMF edges x, y, z        (0 when outputs are borrowed)
//   [27, 33)  boundary gas flux records [axis][side]: 6 n_t1 n_t2
//                                             (0 when outputs are borrowed)
// "Borrowed outputs": the level stepper lends each patch's level-resident EMF
// and boundary-record storage to the batch workspace for the duration of one
// evaluation (MhdStageWorkspace::borrows_edge_outputs), so a batch slot owns
// no EMF/record lanes of its own (they were duplicated before pass 05).
struct MhdStageWorkspaceLayout {
  static constexpr std::size_t k_primitive_lanes = 9U;
  static constexpr std::size_t k_staggered_lanes = 3U;
  static constexpr std::size_t k_signal_lanes = 3U * MhdFaceSignalPatch::k_lanes_per_normal;
  static constexpr std::size_t k_emf_lanes = 3U;
  static constexpr std::size_t k_boundary_lanes = 6U;
  static constexpr std::size_t k_primitive_begin = 0U;
  static constexpr std::size_t k_staggered_begin = k_primitive_begin + k_primitive_lanes;
  static constexpr std::size_t k_signal_begin = k_staggered_begin + k_staggered_lanes;
  static constexpr std::size_t k_emf_begin = k_signal_begin + k_signal_lanes;
  static constexpr std::size_t k_boundary_begin = k_emf_begin + k_emf_lanes;
  static constexpr std::size_t k_lane_count = k_boundary_begin + k_boundary_lanes;

  std::array<std::size_t, k_lane_count> counts{};
  bool owns_edge_outputs = true;

  // Per-lane maximum (the retained capacity of a reusable slot that serves
  // several patch shapes: every MhdDoubleArray keeps its largest size).
  void maxWith(const MhdStageWorkspaceLayout& other) noexcept;
  // Sum of mhdAlignedLaneBytes(count) over all lanes (checked arithmetic).
  [[nodiscard]] std::uint64_t alignedBytes() const;
  [[nodiscard]] std::uint64_t signalBytes() const;
};

// Pass 05 (M03-02/M04-02): optional accumulation target of the face MASS flux
// of one ideal stage, for the conservative composition owner. For every
// INTERIOR face of the patch (0 < f < n_a), evaluateIdealStage adds
//   faces[a][face_index] += factor * F_rho,face        (factor = w / a_stage)
// i.e. exactly the per-unit-area comoving mass that the gas update moves
// through that face in this stage (the cell update is -/+ factor F / dx_a).
// Boundary faces (f = 0, n_a) are NOT written here: their applied flux is the
// owner-RECONCILED record, added by the level stepper after reconciliation.
// Spans use the MhdFaceFluxStorage face layout (faceIndexX/Y/Z).
struct MhdFaceMassIntegralTarget {
  std::array<std::span<double>, 3> faces{};
  double factor = 0.0;
};

[[nodiscard]] MhdStageWorkspaceLayout mhdStageWorkspaceLayout(
    const MhdPatchGeometry& geometry, MhdReconstructionMode reconstruction,
    bool owns_edge_outputs = true);

struct MhdStageWorkspace {
  MhdPrimitivePatch primitives{};
  MhdStaggeredFieldPatch staggered{};
  MhdFaceSignalPatch signals{};
  MhdEdgeEmfStorage emf{};
  MhdBoundaryFaceFluxes boundary_fluxes{};
  // Pass 05 (M05-01): when true, resize() never allocates `emf` or
  // `boundary_fluxes`; the owner swaps a patch's own storage in for one
  // evaluation and swaps it back (noexcept) afterwards.
  bool borrows_edge_outputs = false;
  // Pass 06: three y-normal signal lanes are lent to a patch's RKL2 L(Y_0)
  // EMF for one RKL2 cycle; resize() must then leave `signals` untouched.
  bool signals_lent = false;

  void resize(const MhdPatchGeometry& geometry, MhdReconstructionMode reconstruction);
  // Allocate every lane ONCE at the layout's count (or keep a larger retained
  // capacity) and leave the sub-structures unshaped, so later resize() calls
  // for any shape covered by the layout never reallocate (no transient
  // old+new replacement coexistence while a slot grows shape by shape).
  void reserve(const MhdStageWorkspaceLayout& layout);
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept;
};

// Bounded face states of one cell along one axis (characteristic PPM or
// primitive PLM-MC). `lower`/`upper` are the cell's values at its lower and
// upper faces in the global frame; magnetic lanes are B_eff.
struct MhdCellFaceStates {
  MhdPrimitiveState lower{};
  MhdPrimitiveState upper{};
};

// Ideal-MHD reference patch kernels (CHUI-MHD-REF v1.0 section 6). There is no
// per-face virtual dispatch or allocation; algorithm selection happens before
// the face loops. These kernels never commit a step on their own: the
// interval-level owner (MhdLevelStepper) holds the rollback image, the retry
// policy and the shared-face/edge reconciliation.
class MhdStepOperator {
 public:
  explicit MhdStepOperator(MhdNumericsPolicy policy = {});

  [[nodiscard]] const MhdNumericsPolicy& policy() const noexcept { return m_policy; }

  // Recover interior primitives (B lanes = B_eff) and the interior staggered
  // normal field B_eff from the gas state and authoritative face fluxes at the
  // stage scale factor. Returns the number of inadmissible cells (rho<=0,
  // thermal<=0, Z outside [0,1], or non-finite); no floor is applied.
  [[nodiscard]] std::size_t recoverPrimitives(const MhdPatchGeometry& geometry,
                                              const MhdGasStateSoa& gas,
                                              const MhdFaceFluxView& faces,
                                              double scale_factor,
                                              MhdStageWorkspace& workspace) const;

  // Single-cell primitive recovery with exactly the arithmetic of
  // recoverPrimitives (used by the level stepper to sample neighbour, finer
  // and coarser leaves for ghost data). Returns false for an inadmissible
  // state; never floors.
  [[nodiscard]] bool recoverCellPrimitive(const MhdConservedState& gas,
                                          const std::array<double, 3>& b_comoving,
                                          double scale_factor,
                                          MhdPrimitiveState& out) const noexcept;
  // Cell-centred comoving field B_c from authoritative face fluxes
  // (arithmetic mean of the two bordering face fields per axis).
  [[nodiscard]] static std::array<double, 3> cellFieldFromFaces(
      const MhdPatchGeometry& geometry, std::span<const double> phi_x,
      std::span<const double> phi_y, std::span<const double> phi_z, std::size_t i,
      std::size_t j, std::size_t k) noexcept;

  // Fill ghost cells and staggered ghost rows for every patch side whose kind
  // is physical (periodic self-wrap, open, conducting wall). kNeighborPatch
  // sides must already have been filled by the level stepper.
  static void fillPhysicalGhosts(const MhdPatchBoundary& boundary, MhdStageWorkspace& workspace);

  // One SSPRK2 operator evaluation L(Y) at stage scale factor `a_stage` and
  // Hubble rate `hubble_stage`, applied with `flux_weight` (= dt for stage 1,
  // dt/2 for stage 2) into `gas_target`:
  //   gas_target[cell] += flux_weight * ( -div(F)/a + S_expansion )
  // for all INTERIOR faces; patch-boundary faces are recorded in
  // workspace.boundary_fluxes for owner reconciliation. The UCT-HLL edge EMF
  // rate is left in workspace.emf (not yet applied). Workspace primitives and
  // staggered fields must hold the stage state with ghosts filled.
  // Throws MhdError(kNonPositiveState) when no admissible flux exists at a
  // face (HLLD -> HLLE -> first-order cell-average Rusanov all failed).
  void evaluateIdealStage(const MhdPatchGeometry& geometry,
                          const MhdPatchBoundary& boundary,
                          double a_stage,
                          double hubble_stage,
                          bool apply_expansion_source,
                          double flux_weight,
                          MhdStageWorkspace& workspace,
                          MhdGasStateSoa& gas_target,
                          MhdStageCounters& counters,
                          const MhdFaceMassIntegralTarget* mass_integral = nullptr) const;

  // Apply the (reconciled) boundary-face gas fluxes:
  //   lower plane f=0  -> cell 0       gains +w F/(a dx)
  //   upper plane f=n  -> cell n-1     loses -w F/(a dx)
  // With cosmic rays, `stage_velocity` must view the stage-state gas of the
  // boundary cells (their -u . grad P work).
  static void applyBoundaryFaceFluxes(const MhdPatchGeometry& geometry,
                                      const MhdBoundaryFaceFluxes& fluxes,
                                      double a_stage,
                                      double flux_weight,
                                      MhdGasStateSoa& gas_target,
                                      const MhdStageVelocity* stage_velocity = nullptr);

  // Fast-magnetosonic CFL candidate: dt <= cfl / max_cell sum_axis
  // (|u_axis| + c_f,axis) / (a dx_axis) with physical signal speeds from
  // (rho_c, p_c, B_eff). Throws MHD_NONPOSITIVE_STATE for an inadmissible cell
  // (never silently skipped).
  [[nodiscard]] double estimateIdealTimeStep(const MhdPatchGeometry& geometry,
                                             const MhdGasStateSoa& gas,
                                             const MhdFaceFluxView& faces,
                                             double scale_factor,
                                             double cfl,
                                             std::span<const double> eos_gate = {}) const;

  // Conservative budget of a patch (comoving volume integrals; magnetic energy
  // uses B_c^2/(2a) at the supplied scale factor).
  [[nodiscard]] MhdConservationBudget patchBudget(const MhdPatchGeometry& geometry,
                                                  const MhdGasStateSoa& gas,
                                                  const MhdFaceFluxView& faces,
                                                  double scale_factor) const;

  // Characteristic PPM (bounded, Colella-Woodward limiting in the MHD
  // primitive eigenbasis of the cell) or primitive PLM-MC face states of cell
  // `cell` along `axis`. Returns false only for an inadmissible cell; a
  // characteristic projection that is singular or yields a non-positive face
  // density/pressure falls back to PLM-MC for that cell (counted).
  [[nodiscard]] bool reconstructCell(const MhdPrimitivePatch& primitives,
                                     const MhdIndex3& cell,
                                     MhdAxis axis,
                                     MhdCellFaceStates& states,
                                     std::uint64_t* characteristic_fallbacks,
                                     double eigen_gamma = 0.0) const;

  // Scalar one-dimensional limiters, exposed for unit tests. Both return
  // {value at lower face, value at upper face} of the centre cell. PLM-MC uses
  // only (c_minus, c, c_plus); scalar PPM uses all five values.
  [[nodiscard]] static std::pair<double, double> reconstructPlmMc(
      double c_minus, double c, double c_plus) noexcept;
  [[nodiscard]] static std::pair<double, double> reconstructPpmScalar(
      double c_minus2, double c_minus, double c, double c_plus, double c_plus2) noexcept;

  // Apply physical ghost rules to the padded primitive cache (exposed for
  // tests): periodic wrap; open zero-gradient; conducting wall with odd
  // wall-normal velocity, even wall-normal field and odd wall-tangential field.
  static void fillGhostPrimitives(const MhdPatchBoundary& boundary, MhdPrimitivePatch& primitives);

 private:
  MhdNumericsPolicy m_policy;
};

}  // namespace cosmosim::mhd
