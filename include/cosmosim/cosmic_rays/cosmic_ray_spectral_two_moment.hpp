#pragma once
// CHUI-EXT-PHYS-REF-v1 CR04-b / corrective pass 04 (A01-12): spectral
// TWO-MOMENT cosmic-ray transport. Per species s and momentum bin b the
// conserved state is FOUR moments with INDEPENDENT flux vectors:
//   N_sb  number density,            F^N_sb  number flux  (3 face-normal lanes)
//   E_sb  kinetic energy density,    F^E_sb  energy flux  (3 face-normal lanes)
// i.e. eight FP64 lanes per bin per species per cell (256^3 cells x 2 species
// x 16 bins x 8 lanes x 8 B = 32 GiB canonical; see bytesFor()). Scalar
// spectra (CrSpectralState) are a separate comparator and are never equated
// with this state.
//
// Spatial transport (per bin, per moment; recalled lead: Hopkins, Squire &
// Butsky 2022 MNRAS 509, 3779 spectral two-moment form; Thomas & Pfrommer 2019
// for the grey two-moment closure) reuses the CR03 DERIVED two-moment
// operator (advanceTwoMoment) with moment-specific closure and transport
// coefficients:
//   d M/dt + div F^M = 0,
//   d F^M/dt + (c_r^2/3) grad M = -(c_r^2/3) K_M^-1 (F^M - F^M_eq),
//   F^N_eq = N (u + v_st),  F^E_eq = (E + P_b)(u + v_st),
//   K_M = kappa(p_M) [b b + f_perp (I - b b)],  kappa(p) = kappa_ref (p/p_ref)^delta,
// where p_N is the number-weighted and p_E the energy-weighted mean momentum
// of the bin's reconstructed power law (so N and E diffuse with their OWN
// coefficients and fluxes), and P_b the bin pressure from the reconstruction
// (no grey 4/3 assumption): gamma_b = 1 + P_b / E_b enters the energy
// enthalpy flux. The gas impulse and energy exchange of each moment are
// accumulated (number moments exchange nothing with the gas; the energy
// moment's exchange is the CR03 ledger).
// Momentum-space transport (adiabatic, losses) acts on (N, E) per cell with
// the conservative upwind power-law scheme of advanceMomentumSpace; the flux
// moments are remapped CONSERVATIVELY with their moment: for every bin the
// drift velocity F^M/M is preserved (fluxes move with the particles), and a
// bin emptied by the remap loses its flux exactly.
// Realizability (checked after every substep; violation -> refused step,
// state untouched): (N, E) realizable per crBinRealizable, and per face
// |F^M| <= c_r max(M_left, M_right) (flux-limited M1 bound).
// Not implemented here (explicit blockers): runtime CR-MHD stage ownership
// (CR01), AMR/MPI halos and reflux (CR07), injection/secondary providers
// (CR05). The kernel works on one uniform patch (CrGrid).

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
  // Canonical bytes: bins x cells x 8 lanes x 8 B (checked).
  [[nodiscard]] static std::uint64_t bytesFor(std::size_t bins, std::size_t cells);
  // Bounded scratch of one bin step (kernel, dry-run trial copies of both
  // moments, gas accumulator): 16 lanes x cells.
  [[nodiscard]] static std::uint64_t scratchBytesFor(std::size_t cells);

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
  [[nodiscard]] double totalNumber() const;   // sum over bins and cells (per-volume x cells)
  [[nodiscard]] double totalEnergy() const;
  // True if every bin pair is realizable and every face flux is limited.
  [[nodiscard]] bool realizable() const;

 private:
  CrMomentumGrid m_grid;
  CrSpectralTwoMomentSettings m_settings;
  std::size_t m_cells = 0;
  core::MemoryReservation m_reservation;
  std::vector<double> m_number;                     // [bin * cells + cell]
  std::vector<double> m_energy;
  std::vector<std::array<double, 3>> m_number_flux;  // face-normal + faces
  std::vector<std::array<double, 3>> m_energy_flux;
};

struct CrSpectralTwoMomentReport {
  std::size_t bin_steps = 0;
  std::size_t substeps = 0;
  double gas_energy_gain = 0.0;
  double max_speed_ratio = 0.0;
  std::uint64_t slopes_outside_configured_bounds = 0U;
};

// Spatial transport of every bin and both moments over dt. Returns false
// with the state UNTOUCHED if any bin step or the realizability check fails
// (the caller retries with a smaller interval). The caller admits
// scratchBytesFor(cells) before the call.
[[nodiscard]] bool advanceSpectralTwoMomentSpatial(const CrGrid& grid, CrSpectralTwoMomentState& state,
                                                   const CrMediumView& medium, double dt,
                                                   CrSpectralTwoMomentReport& report, CrGasExchange* gas = nullptr);

// Momentum-space step of one cell (adiabatic + losses) with conservative
// flux remap. Returns false with the cell untouched on a realizability
// failure.
[[nodiscard]] bool advanceSpectralTwoMomentMomentum(CrSpectralTwoMomentState& state, std::size_t cell,
                                                    const CrMomentumRate& rate, double dt, CrSpectralLedger& ledger);

}  // namespace cosmosim::cosmic_rays
