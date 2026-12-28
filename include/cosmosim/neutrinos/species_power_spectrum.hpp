#pragma once

// CHUI-EXT-PHYS-REF-v1 N05: species-resolved density statistics on a periodic
// reference mesh (serial post-processing; uses spectral::fft3d).
//
//   delta_X(x) = rho_X(x) / rho_bar_X - 1 on an n^3 CIC mesh, with rho_bar_X
//   the BACKGROUND mean of the species (for delta-f markers the analytic
//   background density, never the signed marker sum).
//   P_XY(k) = V <Re(delta_X,k delta_Y,k^*)> / N^2 averaged in |k| shells,
//   each mode divided by the CIC window W(k)^2 = prod_i sinc^4(k_i dx / 2)
//   when deconvolution is requested.
//   Total matter: P_m = f_cb^2 P_cb,cb + 2 f_cb f_nu P_cb,nu + f_nu^2 P_nu,nu,
//   f_X = rho_bar_X / (rho_bar_cb + rho_bar_nu).
//   Noise: ordinary particles P_shot = V sum m_i^2 / (sum m_i)^2; delta-f
//   markers P_noise = V sum (w_i m_i)^2 / M_bg^2 with M_bg = rho_bar_nu V.
// Linear-response / transfer-ratio neutrino fields are not sampled: their
// spectra follow exactly from P_nu,nu = R^2 P_cb,cb and P_cb,nu = R P_cb,cb
// (crossSpectraFromRatio), so the estimator family is selected explicitly
// and never substituted silently.

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cosmosim::neutrinos {

struct SpeciesMesh {
  std::size_t n = 0;
  double box_size = 0.0;                       // same length unit as positions
  std::vector<double> delta;                   // n^3 row-major density contrast
};

// CIC deposit of (signed) masses; mean_density_per_volume is the background
// mean used to form the contrast. Positions are wrapped periodically.
[[nodiscard]] SpeciesMesh depositCloudInCell(std::span<const std::array<double, 3>> positions,
                                             std::span<const double> masses, std::size_t n, double box_size,
                                             double mean_density_per_volume);

struct SpectrumBin {
  double k_center = 0.0;   // 2 pi / length unit
  double power = 0.0;      // length^3
  std::uint64_t modes = 0;
};

[[nodiscard]] std::vector<SpectrumBin> crossPowerSpectrum(const SpeciesMesh& a, const SpeciesMesh& b,
                                                          std::size_t bins, bool deconvolve_cic);

struct SpeciesSpectra {
  std::vector<SpectrumBin> cold_cold;
  std::vector<SpectrumBin> cold_nu;
  std::vector<SpectrumBin> nu_nu;
  std::vector<SpectrumBin> total;
};

[[nodiscard]] SpeciesSpectra combineSpeciesSpectra(std::vector<SpectrumBin> cold_cold, std::vector<SpectrumBin> cold_nu,
                                                   std::vector<SpectrumBin> nu_nu, double f_nu);
// Linear-response/transfer-ratio family: P_cn = R P_cc, P_nn = R^2 P_cc with
// R evaluated at each bin center through `ratio_at_k`.
[[nodiscard]] SpeciesSpectra crossSpectraFromRatio(const std::vector<SpectrumBin>& cold_cold,
                                                   std::span<const double> ratio_per_bin, double f_nu);

[[nodiscard]] double shotNoisePower(std::span<const double> masses, double box_volume);
[[nodiscard]] double deltaFNoisePower(std::span<const double> signed_masses, double background_mass, double box_volume);

// ---------------------------------------------------- halo neutrino profiles
// Sums over one spherical shell around one centre; additive across ranks.
struct NeutrinoShellSums {
  double count = 0.0;    // markers in the shell
  double mass = 0.0;     // sum of (signed) estimator masses
  double mass_sq = 0.0;  // sum of their squares, for the noise estimate
};

// Shell 0 is the ball r < edges[0]; shell i is [edges[i-1], edges[i]).
[[nodiscard]] std::vector<double> logarithmicShellEdges(double r_min, double r_max, std::size_t bins);

// Accumulates the local markers into out[centre * edges.size() + shell] on a
// periodic box (minimum image). edges.back() must not exceed half the smallest side.
void accumulateHaloShells(std::span<const std::array<double, 3>> centres,
                          std::span<const std::array<double, 3>> positions, std::span<const double> masses,
                          const std::array<double, 3>& box, std::span<const double> edges,
                          std::span<NeutrinoShellSums> out);

// CSV "chui_neutrino_halo_profile_v1". mean_density is the comoving background
// neutrino density. density_contrast is mass / (V rho) - 1 for particles and
// mass / (V rho) for delta-f markers, whose background is analytic; noise is
// sqrt(sum m^2) / (V rho). resolved = 0 marks shells inside one PM cell.
[[nodiscard]] std::string formatHaloProfileCsv(std::span<const std::uint64_t> halo_ids,
                                               std::span<const double> edges,
                                               std::span<const NeutrinoShellSums> sums, double mean_density,
                                               bool delta_f, double pm_cell_size, double scale_factor);

// ----------------------------------------- particle / delta-f run spectra
struct NeutrinoWeightStatistics {
  double count = 0.0;
  double sum = 0.0;
  double sum_sq = 0.0;
  double minimum = 0.0;
  double maximum = 0.0;
};

// CSV "chui_neutrino_particle_spectrum_v1". Noise powers are reported, not
// subtracted; weights are 1 for ordinary particles.
[[nodiscard]] std::string formatParticleSpectrumCsv(const SpeciesSpectra& spectra, bool delta_f,
                                                    double scale_factor, double f_nu, double cold_noise,
                                                    double neutrino_noise,
                                                    const NeutrinoWeightStatistics& weights);

}  // namespace cosmosim::neutrinos
