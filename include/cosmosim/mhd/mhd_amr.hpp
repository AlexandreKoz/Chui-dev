#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "cosmosim/mhd/mhd_induction.hpp"
#include "cosmosim/mhd/mhd_state.hpp"
#include "cosmosim/mhd/mhd_step_operator.hpp"

namespace cosmosim::mhd {

// One coarse/fine synchronization interval. Register entries are meaningful
// only for an exactly matching interval identity.
struct MhdAmrIntervalId {
  std::int32_t coarse_level = 0;
  double time_begin_code = 0.0;
  double time_end_code = 0.0;
  std::uint64_t coarse_geometry_generation = 0U;
  std::uint64_t hierarchy_epoch = 0U;
  std::int32_t owner_rank = 0;

  friend bool operator==(const MhdAmrIntervalId&, const MhdAmrIntervalId&) = default;
};

// Full geometric key of a coarse interface edge: never a hash identity.
struct MhdCoarseEdgeKey {
  std::uint64_t coarse_patch_id = 0U;
  MhdAxis axis = MhdAxis::kX;
  // Coarse-patch-local edge lattice coordinates (cell index along `axis`,
  // node indices along the two tangential axes).
  std::int64_t i = 0;
  std::int64_t j = 0;
  std::int64_t k = 0;

  friend auto operator<=>(const MhdCoarseEdgeKey&, const MhdCoarseEdgeKey&) = default;
};

// Sparse, pre-declared, time-integrated EMF reflux register for one coarse
// patch and one synchronization interval (CHUI-MHD-REF v1.0 section 7.3).
//
// Every coarse edge on the coarse/fine interface is DECLARED before stepping
// (bounded capacity, computed from topology). During the interval it must
// receive exactly one time-integrated coarse contribution I_coarse and, for
// each of its two collinear fine edge segments, exactly one time-integrated
// contribution per fine substep (1 for synchronized levels, 2 for ratio-2
// subcycling). Contributions are accumulated immediately into the record
// (no N_substeps x N_edges history). finalize() rejects any gap, duplicate,
// unknown key or interval mismatch with MHD_AMR_REGISTER_INCOMPLETE.
class MhdEmfRegister {
 public:
  struct Record {
    MhdCoarseEdgeKey key{};
    double integrated_coarse = 0.0;
    double integrated_fine = 0.0;
    std::uint32_t fine_coverage_mask = 0U;  // bit (segment * substeps + substep)
    bool coarse_present = false;
  };

  MhdEmfRegister() = default;

  // Binds the interval and fine substep count (1..8). Clears prior state.
  void bindInterval(const MhdAmrIntervalId& interval, std::uint64_t coarse_patch_id,
                    std::uint64_t coarse_geometry_generation, std::int32_t fine_substeps);
  // Declare the interface edge set (sorted, unique enforced). Capacity is
  // reserved once here; contributions never grow the register.
  void declareInterfaceEdges(std::span<const MhdCoarseEdgeKey> keys);
  void addCoarse(const MhdAmrIntervalId& interval, const MhdCoarseEdgeKey& key,
                 double integrated_emf);
  void addFine(const MhdAmrIntervalId& interval, const MhdCoarseEdgeKey& key,
               std::int32_t fine_segment, std::int32_t fine_substep, double integrated_emf);
  // Verify complete coverage; throws MHD_AMR_REGISTER_INCOMPLETE.
  void finalize() const;
  void clear() noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return m_records.size(); }
  [[nodiscard]] std::span<const Record> records() const noexcept {
    return {m_records.data(), m_records.size()};
  }
  [[nodiscard]] const MhdAmrIntervalId& interval() const noexcept { return m_interval; }
  [[nodiscard]] bool bound() const noexcept { return m_bound; }
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept;

 private:
  [[nodiscard]] Record& locate(const MhdAmrIntervalId& interval, const MhdCoarseEdgeKey& key);

  std::vector<Record> m_records;
  MhdAmrIntervalId m_interval{};
  std::uint64_t m_coarse_patch_id = 0U;
  std::uint64_t m_coarse_geometry_generation = 0U;
  std::int32_t m_fine_substeps = 1;
  bool m_bound = false;
  bool m_declared = false;
};

// Pass 09 (M07-01/F2): boundary authority of one parent-patch plane in a
// COMPOSITE constrained prolongation. Plane index = 2 * axis + side
// (side 0 = lower, 1 = upper).
enum class MhdProlongationFaceMode : std::uint8_t {
  // Face-local linear split from MC-limited in-plane slopes of the parent face
  // field (slope zero at the patch edge). Deterministic from the plane data
  // alone, so two same-level parents refining together that share the
  // identical plane rectangle produce identical subfaces.
  kInPlaneSlopes = 0,
  // Piecewise-constant split Phi/4 (coordinated fallback).
  kConstant = 1,
  // Existing fine authority: subfaces of an already refined neighbour are
  // prescribed per coarse face (mask) and never reconstructed.
  kPrescribed = 2,
};

struct MhdProlongationPlaneConstraint {
  MhdProlongationFaceMode mode = MhdProlongationFaceMode::kInPlaneSlopes;
  // Prescribed fine authority (any mode; kPrescribed = mask present and the
  // remaining faces split by in-plane slopes; kConstant = remaining faces
  // split piecewise-constantly). A masked face is ALWAYS prescribed.
  // Plane lattice (t1 = axis+1, t2 = axis+2 cyclic):
  // prescribed_mask[a + n_t1 * b] != 0 marks coarse face (a, b) prescribed;
  // prescribed_flux[(2a+q1) + 2 n_t1 (2b+q2)] is the fine subface flux.
  // Faces without the mask bit use the in-plane slope split.
  std::vector<std::uint8_t> prescribed_mask;
  std::vector<double> prescribed_flux;
};

struct MhdProlongationConstraints {
  std::array<MhdProlongationPlaneConstraint, 6> planes{};
  // Fallback: parent faces INSIDE the patch use the constant split.
  bool zero_interior_slopes = false;
  // Run-wide B_ref of the normative divergence measure (REF G03); a negative
  // value means "derive from the parent patch" (standalone use).
  double b_ref = -1.0;
};

// Ratio-two AMR magnetic transfer and reflux-curl (sections 7.2-7.3).
//
// Child layout: a parent patch of (nx, ny, nz) cells (all even) is covered by
// eight children of the SAME (nx, ny, nz) shape at half spacing; child index
// = di + 2*(dj + 2*dk) covers parent cells [d*n/2, (d+1)*n/2) per axis.
class MhdAmrSynchronizer {
 public:
  static constexpr std::int32_t k_refinement_ratio = 2;

  [[nodiscard]] static MhdPatchGeometry childGeometry(const MhdPatchGeometry& parent,
                                                      std::int32_t child_index);

  struct TransferResult {
    bool ok = false;
    bool used_zero_slope_fallback = false;
    double max_cell_divergence_residual = 0.0;
    double magnetic_energy_change = 0.0;
    std::string detail;
  };

  // Exactly conservative oriented restriction: each parent face equals the sum
  // of the four fine subfaces covering it, each counted exactly once. A parent
  // face on an internal sibling interface is read from one child and verified
  // against the other (mismatch -> MHD_INVALID_FIELD, nothing written).
  static void restrictFaceFluxes(const MhdPatchGeometry& parent_geometry,
                                 std::span<double> parent_phi_x,
                                 std::span<double> parent_phi_y,
                                 std::span<double> parent_phi_z,
                                 const std::array<MhdFaceFluxStorage, 8>& children);

  // Divergence-free ratio-two prolongation (Balsara 2001 reconstruction, which
  // for ratio two coincides with the Toth & Roe 2002 compatible formulas):
  // inside each parent cell the field is the unique solenoidal polynomial
  //   B_x = a0 + ax x + ay y + az z + axx x^2 + axy x y + axz x z (cyclic),
  // matching on every parent face its mean and limited (MC) transverse slopes.
  // Fine face fluxes are exact integrals of that polynomial, so every fine
  // cell has zero discrete divergence when the parent cell does, fine
  // subfaces sum exactly to their parent face, and the shared subfaces of
  // sibling cells agree by construction (face-local data). With
  // `zero_slopes` the transverse slopes are zero (lower-order fallback).
  // Inputs must be finite with parent divergence <= tolerance.
  static TransferResult prolongFaceFluxes(const MhdPatchGeometry& parent_geometry,
                                          std::span<const double> parent_phi_x,
                                          std::span<const double> parent_phi_y,
                                          std::span<const double> parent_phi_z,
                                          std::array<MhdFaceFluxStorage, 8>& children,
                                          double divergence_tolerance = 1.0e-12,
                                          bool zero_slopes = false);

  // Pass 09 (M07-01, M07-02, F2): COMPOSITE constrained ratio-two
  // prolongation (Toth & Roe 2002 in exact flux form).
  //   1. The 24 fine boundary subfaces of every parent cell are fixed first:
  //      faces inside the patch by the face-local limited split (or constant
  //      when zero_interior_slopes), faces on the six patch planes by the
  //      plane constraint (prescribed fine authority, in-plane slopes or
  //      constant). Prescribed subfaces must sum to the parent face within the
  //      divergence tolerance, otherwise the transfer fails.
  //   2. The 12 interior fine faces solve the 8 fine-cell flux balances. With
  //      s_x,s_y,s_z = +-1 the fine-cell signs, P_d = (F_d+ - F_d-)/2 and
  //      Q_d = (F_d+ + F_d-)/2 - u_d expanded in the multilinear basis of the
  //      two transverse signs, the balances are (indices cyclic)
  //        q0_d = -(p2_{d+1} + p1_{d+2}),
  //        q1_d + q2_{d+1} = -p12_{d+2},   q12_x + q12_y + q12_z = 0,
  //      plus p0_x + p0_y + p0_z = 0 (parent cell divergence). The five free
  //      circulation modes are fixed by the Toth & Roe choice q12_d = 0 and,
  //      with w_d(t) = h_t^2 / (h_d^2 + h_t^2) for cell widths h,
  //        q1_d = -w_d(d+1) p12_{d+2},   q2_{d+1} = -w_{d+1}(d) p12_{d+2},
  //      which is the even split -p12_{d+2}/2 only for equal widths. For
  //      face-linear boundary data p12 = 0 and the result reduces EXACTLY to
  //      the Balsara (2001) solenoidal polynomial used before pass 09.
  //   3. Streaming normative divergence check of every fine cell (no
  //      cell-sized scratch). Children are written IN PLACE (resized only when
  //      their geometry differs): on failure their content is unspecified, so
  //      callers pass candidate scratch, never authoritative storage.
  static TransferResult prolongFaceFluxesConstrained(
      const MhdPatchGeometry& parent_geometry, std::span<const double> parent_phi_x,
      std::span<const double> parent_phi_y, std::span<const double> parent_phi_z,
      const MhdProlongationConstraints& constraints,
      std::array<MhdFaceFluxStorage, 8>& children, double divergence_tolerance = 1.0e-12);

  // Transactional gas + magnetic prolongation. Gas mass, momentum and metals
  // are copied piecewise-constant (exactly conservative). Total energy is
  // conserved exactly per parent cell: the fine magnetic energy changes by
  // Delta M = mean(M_fine) - M_parent, and the parent thermal energy is
  // re-allocated as U' = U - Delta M uniformly over its children. If U' <= 0
  // the zero-slope magnetic split is tried; if still inadmissible the
  // transfer fails and NOTHING is written to the outputs.
  static TransferResult prolongPatch(const MhdPatchGeometry& parent_geometry,
                                     const MhdGasStateSoa& parent_gas,
                                     const MhdFaceFluxView& parent_faces,
                                     double scale_factor,
                                     double gamma_adiabatic,
                                     std::array<MhdFaceFluxStorage, 8>& children_faces,
                                     std::array<MhdGasStateSoa, 8>& children_gas,
                                     double divergence_tolerance = 1.0e-12);

  // Transactional restriction: faces by unique oriented sum, gas by volume
  // averaging of every conserved lane (total energy included, so aggregate
  // energy is exact); the parent thermal energy U = E - K - M(restricted B)
  // must stay positive or the transfer fails without writing.
  static TransferResult restrictPatch(const MhdPatchGeometry& parent_geometry,
                                      const std::array<MhdFaceFluxStorage, 8>& children_faces,
                                      const std::array<MhdGasStateSoa, 8>& children_gas,
                                      double scale_factor,
                                      double gamma_adiabatic,
                                      MhdGasStateSoa& parent_gas,
                                      std::span<double> parent_phi_x,
                                      std::span<double> parent_phi_y,
                                      std::span<double> parent_phi_z);

  // Phi_coarse <- Phi_coarse - C(I_fine - I_coarse) on the declared interface
  // edges of a finalized register (curl correction, never an overwrite).
  static void applyRefluxCurl(const MhdPatchGeometry& coarse_geometry,
                              std::span<double> coarse_phi_x,
                              std::span<double> coarse_phi_y,
                              std::span<double> coarse_phi_z,
                              const MhdEmfRegister& reflux_register);

  [[nodiscard]] static double magneticEnergySum(const MhdPatchGeometry& geometry,
                                                std::span<const double> phi_x,
                                                std::span<const double> phi_y,
                                                std::span<const double> phi_z,
                                                double scale_factor);

  // Net oriented flux through the two boundary planes of each axis.
  [[nodiscard]] static std::array<double, 3> netBoundaryFlux(
      const MhdPatchGeometry& geometry,
      std::span<const double> phi_x,
      std::span<const double> phi_y,
      std::span<const double> phi_z);
};

// Upper bound on register records for one coarse patch: every edge of the
// coarse patch boundary shell. Computed before stepping so admission never
// depends on runtime growth.
[[nodiscard]] std::uint64_t mhdEmfRegisterBound(const MhdPatchGeometry& coarse_geometry);

}  // namespace cosmosim::mhd
