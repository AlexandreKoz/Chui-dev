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
//   GAS EXCHANGE — continuation v03 (A05-04), ONE discrete transfer:
//     The energy moment advects enthalpy: F^E_eq = (E_b + P_b) w (Hopkins,
//     Squire & Butsky 2022 form of the CR energy flux), the number moment
//     N_b w. Force density on the gas f = sum_b f_b, phi_b = 3 P_b / E_b,
//     H_b = F^E_b - F^E_eq,b: along the field the flux-based force
//     (phi_b / 3) b (b . H_b) / kappa_par, across it minus the full gradient
//     of the bin pressure (D10; see obliqueFaceForce in the grey header).
//     Diffusive limit across the field f = -grad P_cr exactly, along it
//     -sum_b (P_b / E_b) b (b . grad E_b); for a spectrum of uniform shape
//     both are -grad P_cr, so the continuum CR energy equation reads d e/dt + div(e w) = -P div u +
//     v_st . grad P (adiabatic + streaming) with gas gain w . f.
//     Discretely the face exchange Q_c = sum_faces w . impulse / 2 per cell is
//     computed ONCE by S (one weak-field criterion, the face one) and NOT
//     applied to the gas there. The momentum-space operator P is then driven
//     by A_c = -Q_c / (3 P_cr,c dt) (crExchangeMomentumRates; replaces the
//     independent centred div u / grad P estimate) and the gas receives
//     EXACTLY the CR energy removed by P's work sub-operator in that cell
//     (gas.energy -= work_c). Radiative/escaping losses run as a separate
//     sub-operator (C only) with their own ledger (CrSpectralLedger::
//     radiative) and never reach the gas. Closed boxes therefore satisfy
//     dE_cr + gas_gain - radiative + escaped = 0 to round-off; the
//     difference between Q and the realized work is the momentum-space
//     quadrature of 3 A P and is reported, never moved into the gas.
//     The centred estimate (crCenteredMomentumRates) remains a standalone
//     comparator for momentum-space-only tests and is never combined with S.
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
//   trial F^N, trial F^E           6   (commit: trial F^N is then the flux scratch of the force)
//   updated moment                 1
//   force scale phi_b              1
//   total CR pressure P_cr         1
//   momentum rate A                1
//   face exchange Q, enthalpy ratio            2   (v03, A05-04)
//   staged gas impulse (3) + energy (1)        4   (v03 coupled-step staging)
// = 18 lanes x cells, plus per-bin coefficient arrays and per-cell spectra
// (cell_a 8 x bins scratch, cell_b 32 x bins: load, mid, own, neighbour).
struct CrSpectralWorkspace {
  static constexpr std::uint64_t k_cell_lanes = 18U;
  CrSpectralWorkspace(std::size_t cells, std::size_t bins, core::MemoryGovernor* governor);
  [[nodiscard]] static std::uint64_t bytesFor(std::size_t cells, std::size_t bins);

  // Owned buffers (sizes fixed at construction; the solver only overwrites).
  std::size_t cells = 0;
  std::size_t bins = 0;
  core::MemoryReservation reservation;
  std::vector<double> trial_n, trial_e, updated, force_scale, pressure, rate;
  std::vector<double> exchange, enthalpy;  // v03: face exchange per cell, (E+P_b)/E of the bin in flight
  CrGasExchange staged_gas;               // v03: coupled-step staging (committed only on acceptance)
  std::vector<std::array<double, 3>> trial_fn, trial_fe;
  std::vector<double> kappa_momentum_n, kappa_momentum_e;  // per bin
  std::vector<double> cell_a, cell_b;                      // 8 x bins each (per-cell spectra)
};

struct CrSpectralTwoMomentReport {
  std::size_t moment_steps = 0;
  std::size_t substeps = 0;
  double exchange_energy = 0.0;   // v03: volume-integrated face exchange Q (drives P; gas gets the realized work)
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

// Momentum-space rates A per cell into workspace.rate:
//  * crExchangeMomentumRates: A = -Q/(3 P_cr dt) from the face exchange of
//    the preceding spatial operator (the coupled authority, A05-04);
//  * crCenteredMomentumRates: -(div u)/3 + v_st . grad P/(3P) from centred
//    differences (standalone comparator; never combined with S).
void crExchangeMomentumRates(const CrGrid& grid, const CrSpectralTwoMomentState& state, double dt,
                             CrSpectralWorkspace& workspace);
void crCenteredMomentumRates(const CrGrid& grid, const CrSpectralTwoMomentState& state, const CrMediumView& medium,
                             CrSpectralWorkspace& workspace);

// Momentum-space operator P over dt for every cell: WORK sub-operator with
// rate_a (one entry per cell), then LOSS sub-operator with the radiative
// coefficient C per cell (empty span = none), donor flux-moment transport.
// `gas` (may be null) receives exactly -work per cell. Returns false with
// the state, `ledger` and `gas` unchanged on any realizability or face-limit
// failure.
[[nodiscard]] bool advanceSpectralTwoMomentMomentum(const CrGrid& grid, CrSpectralTwoMomentState& state,
                                                    std::span<const double> rate_a,
                                                    std::span<const double> radiative_coefficient, double dt,
                                                    CrSpectralWorkspace& workspace, CrSpectralLedger& ledger,
                                                    CrGasExchange* gas = nullptr);

// Governed pre-image of the spectral state (8 lanes x bins x cells, the
// irreducible rollback term of the ATOMIC coupled step; admitted once and
// reused across steps).
class CrSpectralPreImage {
 public:
  CrSpectralPreImage(const CrSpectralTwoMomentState& state, core::MemoryGovernor* governor);
  void capture(const CrSpectralTwoMomentState& state);
  void restore(CrSpectralTwoMomentState& state) const;

 private:
  core::MemoryReservation m_reservation;
  std::vector<double> m_number, m_energy;
  std::vector<std::array<double, 3>> m_number_flux, m_energy_flux;
};

struct CrCoupledStepResult {
  bool accepted = false;
  CrSpectralTwoMomentReport report{};
  CrSpectralLedger ledger{};
  double energy_residual = 0.0;               // |dE_cr + gas - radiative + escaped| / scale
  double exchange_quadrature_residual = 0.0;  // |Q + realized work| / |Q|
};

// Atomic coupled step (A05-04): S (with the face exchange), exchange rates,
// P (work -> gas, losses separate). Any refusal leaves the state and `gas`
// unchanged (pre-image restore after a late momentum-space refusal).
[[nodiscard]] CrCoupledStepResult advanceSpectralTwoMomentCoupled(const CrGrid& grid, CrSpectralTwoMomentState& state,
                                                                  const CrMediumView& medium,
                                                                  std::span<const double> radiative_coefficient,
                                                                  double dt, CrSpectralWorkspace& workspace,
                                                                  CrSpectralPreImage& preimage, CrGasExchange& gas);

}  // namespace cosmosim::cosmic_rays
