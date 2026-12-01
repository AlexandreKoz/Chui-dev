#pragma once
// CHUI-EXT-PHYS-REF-v1 CR04-b: spectral TWO-MOMENT cosmic-ray transport.
// Corrective pass 04 (A01-12) and continuation v02 (A04-01..03).
//
// State. Per species and momentum bin b (p~ = p/(m c) edges), per cell:
//   N_b  number density,   F^N_b  number flux   (3 face-normal lanes, + faces)
//   E_b  kinetic energy,   F^E_b  energy flux   (3 face-normal lanes, + faces)
// = eight FP64 lanes per bin per cell (bytesFor: 256^3 x 16 bins x 8 x 8 B =
// 16 GiB per species, 32 GiB for protons + electrons). Scalar spectra
// (CrSpectralState) are a separate comparator, never equated with this state.
//
// Equations (fluid frame quantities, lab-frame fluxes; isotropic Eddington
// closure P_M = M/3 for the second angular moment of each bin; reduced signal
// speed c_r; recalled lead: Hopkins, Squire & Butsky 2022 MNRAS 509, 3779 and
// Thomas & Pfrommer 2019 for the grey closure). For M in {N_b, E_b}:
//   SPATIAL (operator S):
//     d M/dt + div F^M = 0
//     d F^M/dt + (c_r^2/3) grad M = -(c_r^2/3) K_M^-1 (F^M - M w),   w = u + v_st
//   i.e. relaxation of F^M toward F^M_target = M w - K_M grad M with time
//   tau = 3 K_M / c_r^2 (exact exponential update for the frozen target).
//   There is NO gas-work or exchange term in the spatial number OR energy
//   equation: with closed (periodic/reflecting) boundaries sum_cells M is
//   conserved to roundoff for both moments (A04-01).
//   MOMENTUM SPACE (operator P, per cell): dp~/dt = A p~ - C p~ gamma with
//     A = -(div u)/3 + (v_st . grad P_cr) / (3 P_cr)
//   (adiabatic work and streaming losses: summed over the spectrum the energy
//   rate is 3 A P_cr = -P_cr div u + v_st . grad P_cr), C = radiative losses.
//   Conservative upwind power-law edge fluxes for (N, E) plus in-bin work.
//   GAS EXCHANGE (accumulated by S, applied by the caller to the gas):
//     force density f = sum_b (phi_b / 3) K_E^-1 (F^E_b - E_b w),
//     phi_b = 3 P_b / E_b (=1 ultrarelativistic), diffusive limit f = -grad P;
//     gas energy gain (u + v_st) . f (work + streaming heating). The CR side
//     loses the same energy through P (adiabatic/streaming A); the two
//     discretizations differ at truncation level, so the step ledger reports
//     the global residual instead of hiding it.
//   Flux-moment momentum transport (A04-02): flux moments are carried by the
//   particles that cross bin edges. With donor drift r^M_d = F^M_d / M_d
//   (donor = upwind bin of the edge), the edge flux of F^M is Phi_M(edge) r^M_d
//   and the in-bin work changes F^E by W_b r^E_b. A receiving bin (empty or
//   not) gains the donor's directed flux; sum_b F^N_b changes only through
//   the outer momentum edges (ledgered). Closure assumption (declared): the
//   particles crossing an edge carry the donor bin's mean drift; the owner
//   cell's momentum rate is applied to its + face fluxes.
// Realizability (checked before commit; refusal leaves state and ledgers
// unchanged): (N_b, E_b) per crBinRealizable, M >= 0, and per face
// |F^M| <= c_r max(M_left, M_right).
// Memory (A04-03): every buffer is owned by CrSpectralWorkspace, admitted
// through the MemoryGovernor and allocated BEFORE any mutation; the solver
// never allocates. Atomicity: a dry run over every bin validates the step,
// then a deterministic recomputation commits it into the state (same
// arithmetic, no allocation, so it cannot diverge from the dry run).
// Not here (explicit blockers): runtime CR-MHD stage (CR01), AMR/MPI halos
// and reflux (CR07), injection/secondaries (CR05).

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/cosmic_rays/cosmic_ray_spectrum.hpp"
#include "cosmosim/cosmic_rays/cosmic_ray_transport.hpp"

namespace cosmosim::cosmic_rays {

struct CrSpectralDiffusionLaw {
  double kappa_reference = 0.0;        // L^2/T at p_reference
  double p_reference = 1.0;            // p~ of the reference
  double momentum_index = 0.5;         // delta in kappa ~ p^delta
  double perpendicular_fraction = 0.0; // kappa_perp / kappa_par
  double weak_field_threshold = 0.0;
  [[nodiscard]] CrDiffusionModel at(double p) const;
};

struct CrSpectralTwoMomentSettings {
  CrSpectralSettings spectrum{};
  double reduced_speed = 0.0;  // c_r
  double cfl = 0.4;
  CrSpectralDiffusionLaw diffusion{};
};

class CrSpectralTwoMomentState {
 public:
  CrSpectralTwoMomentState(CrMomentumGrid grid, CrSpectralTwoMomentSettings settings, std::size_t cells,
                           core::MemoryGovernor* governor);
  [[nodiscard]] static std::uint64_t bytesFor(std::size_t bins, std::size_t cells);

  [[nodiscard]] const CrMomentumGrid& grid() const noexcept { return m_grid; }
  [[nodiscard]] const CrSpectralTwoMomentSettings& settings() const noexcept { return m_settings; }
  [[nodiscard]] std::size_t cells() const noexcept { return m_cells; }
  [[nodiscard]] std::size_t bins() const noexcept { return m_grid.bins(); }
  [[nodiscard]] std::span<double> number(std::size_t bin);
  [[nodiscard]] std::span<double> energy(std::size_t bin);
  [[nodiscard]] std::span<std::array<double, 3>> numberFlux(std::size_t bin);
  [[nodiscard]] std::span<std::array<double, 3>> energyFlux(std::size_t bin);
  [[nodiscard]] std::span<const double> number(std::size_t bin) const;
  [[nodiscard]] std::span<const double> energy(std::size_t bin) const;
  [[nodiscard]] std::span<const std::array<double, 3>> numberFlux(std::size_t bin) const;
  [[nodiscard]] std::span<const std::array<double, 3>> energyFlux(std::size_t bin) const;
  [[nodiscard]] CrPowerLawBin reconstruct(std::size_t bin, std::size_t cell) const;
  [[nodiscard]] double binPressure(std::size_t bin, std::size_t cell) const;
  [[nodiscard]] double totalNumber() const;
  [[nodiscard]] double totalEnergy() const;
  // Joint realizability: every bin pair, finite fluxes, and the face limit
  // |F^M| <= c_r max(M_left, M_right) on `grid` (A04-02).
  [[nodiscard]] bool realizable(const CrGrid& grid) const;

 private:
  CrMomentumGrid m_grid;
  CrSpectralTwoMomentSettings m_settings;
  std::size_t m_cells = 0;
  core::MemoryReservation m_reservation;
  std::vector<double> m_number;
  std::vector<double> m_energy;
  std::vector<std::array<double, 3>> m_number_flux;
  std::vector<std::array<double, 3>> m_energy_flux;
};

// A04-03: the complete scratch of one spectral step, allocated once BEFORE
// any mutation under governor admission. Lanes per cell (FP64):
//   trial N, trial E               2
//   trial F^N, trial F^E           6
//   updated moment                 1
//   force scale phi_b              1
//   total CR pressure P_cr         1
//   momentum rate A                1
// = 12 lanes x cells, plus per-bin coefficient arrays and two per-cell spectra
// workspaces of 8 x bins doubles (momentum step). The gas exchange accumulators
// (4 lanes) are owned by the caller (CrGasExchange) and are size-validated.
struct CrSpectralWorkspace {
  static constexpr std::uint64_t k_cell_lanes = 12U;
  CrSpectralWorkspace(std::size_t cells, std::size_t bins, core::MemoryGovernor* governor);
  [[nodiscard]] static std::uint64_t bytesFor(std::size_t cells, std::size_t bins);

  // Owned buffers (sizes fixed at construction; the solver only overwrites).
  std::size_t cells = 0;
  std::size_t bins = 0;
  core::MemoryReservation reservation;
  std::vector<double> trial_n, trial_e, updated, force_scale, pressure, rate;
  std::vector<std::array<double, 3>> trial_fn, trial_fe;
  std::vector<double> kappa_momentum_n, kappa_momentum_e;  // per bin
  std::vector<double> cell_a, cell_b;                      // 8 x bins each (per-cell spectra)
};

struct CrSpectralTwoMomentReport {
  std::size_t moment_steps = 0;
  std::size_t substeps = 0;
  double gas_energy_gain = 0.0;   // volume integrated, this call
  double max_speed_ratio = 0.0;   // max |w| / c_r
  std::uint64_t slopes_outside_configured_bounds = 0U;
};

// Spatial operator S over dt for every bin and both moments. Returns false
// with the state AND `gas` unchanged when any substep would make a moment
// negative, a bin unrealizable or a face flux exceed c_r max(M). `gas` (may
// be null) must have cells() entries per lane; contributions are ADDED.
[[nodiscard]] bool advanceSpectralTwoMomentSpatial(const CrGrid& grid, CrSpectralTwoMomentState& state,
                                                   const CrMediumView& medium, double dt,
                                                   CrSpectralWorkspace& workspace, CrSpectralTwoMomentReport& report,
                                                   CrGasExchange* gas = nullptr);

// Momentum-space operator P over dt for every cell: adiabatic + streaming
// rate A from the medium and the CR pressure, radiative coefficient C per
// cell (empty span = no radiative losses), donor flux-moment transport.
// Returns false with the state and `ledger` unchanged on any realizability
// or face-limit failure.
[[nodiscard]] bool advanceSpectralTwoMomentMomentum(const CrGrid& grid, CrSpectralTwoMomentState& state,
                                                    const CrMediumView& medium,
                                                    std::span<const double> radiative_coefficient, double dt,
                                                    CrSpectralWorkspace& workspace, CrSpectralLedger& ledger);

}  // namespace cosmosim::cosmic_rays
