#pragma once

// CHUI-EXT-PHYS-REF-v1, I02: typed options for the extended-physics campaign
// (massive-neutrino perturbation methods, cosmic rays, observables and
// instruments). Keys live in the authoritative `.param.txt` sections
// [neutrinos], [cosmic_rays], [observables] and [instruments]; the
// relativistic *background* species live in [cosmology] (CosmologyConfig).
//
// Disabled defaults reproduce the predecessor behaviour exactly: the
// normalized dump emits a section only when its model is enabled (config hash
// and restart admission of existing runs unchanged) and any non-default value
// on a disabled model is rejected as an inert key. Admission
// (validateExtendedPhysicsConfig, src/core/config_extended_physics.cpp)
// distinguishes: integrated unqualified paths (admitted), reference kernels
// whose runtime integration edge is missing (refused with the exact edge), and
// research exclusions (no key exists).

#include <cstdint>
#include <string>
#include <vector>

namespace cosmosim::core {

// --------------------------------------------------------------- neutrinos
enum class NeutrinoMethodConfig : std::uint8_t {
  kNone = 0,             // no massive-neutrino perturbation treatment
  kBackgroundOnly = 1,   // N01: homogeneous FD background only (requires cosmology.radiation_background)
  kTransferRatio = 2,    // N03a: instantaneous T_nu/T_cb ratio from versioned Boltzmann tables
  kLinearResponse = 3,   // N03b: time-dependent Newtonian linear response to the evolving potential
  kParticles = 4,        // N04: ordinary collisionless particles
  kDeltaF = 5,           // N04: weighted delta-f particles
};
enum class BoltzmannTableFormatConfig : std::uint8_t {
  kChuiV1 = 0,        // chui_boltzmann_transfer_v1 (self-describing metadata header)
  kClassTk = 1,       // CLASS *_tk.dat (column names from the header line)
  kCambTransfer = 2,  // CAMB transfer output, 13-column layout of CAMB >= 1.0
};
enum class BoltzmannGaugeConfig : std::uint8_t { kSynchronous = 0, kNewtonian = 1 };

struct NeutrinoPerturbationConfig {
  NeutrinoMethodConfig method = NeutrinoMethodConfig::kNone;
  BoltzmannTableFormatConfig table_format = BoltzmannTableFormatConfig::kChuiV1;
  BoltzmannGaugeConfig table_gauge = BoltzmannGaugeConfig::kSynchronous;
  std::vector<std::string> table_paths;     // one file per redshift (ascending a)
  std::vector<std::string> table_sha256;    // 64-hex per file, same order
  std::vector<double> table_redshifts;      // declared redshift per file (verified vs header when present)
  std::uint32_t response_k_bins = 64U;      // logarithmic |k| bins of the response history
  std::uint32_t response_history_capacity = 4096U;  // bounded history (refuse, never drop)
  double response_max_mean_velocity_c = 0.0;  // validity: <|p|>/(m c) at the start must be below (required)
  double response_k_min_h_mpc = 0.0;        // response table domain (required, > 0)
  double response_k_max_h_mpc = 0.0;        // must cover the PM Nyquist wavenumber
  // N04 particles / delta_f only.
  double particle_max_drift_cells = 0.0;    // required: rms neutrino move per step in PM cells
  std::uint64_t particle_seed = 1U;         // thermal momentum sampling, keyed by particle ID
  // N05 halo neutrino profiles (profile_bins = 0 disables them).
  // N05 particle / delta-f spectra on a cubic reference mesh (0 disables them).
  std::uint32_t spectrum_mesh = 0U;
  std::uint32_t profile_bins = 0U;          // logarithmic shells between r_min and r_max
  double profile_r_min_mpc_comoving = 0.0;
  double profile_r_max_mpc_comoving = 0.0;
  bool operator==(const NeutrinoPerturbationConfig&) const = default;
};

// ------------------------------------------------------------- cosmic rays
enum class CosmicRayModelConfig : std::uint8_t {
  kNone = 0,
  kGrey = 1,        // CR01/CR02 kernels exist; runtime stage missing (refused)
  kTwoMoment = 2,   // CR03 kernels exist; runtime stage missing (refused)
  kSpectral = 3,    // CR04-CR06 kernels exist; runtime stage missing (refused)
};

// The keys after `model` belong to model = grey: all required unless noted,
// no physics default.
struct CosmicRayConfig {
  CosmicRayModelConfig model = CosmicRayModelConfig::kNone;
  double kappa_parallel_cm2_s = 0.0;       // proper
  double kappa_perpendicular_cm2_s = 0.0;  // proper
  double weak_field_threshold_gauss = 0.0;  // proper field strength
  bool streaming = false;                   // optional, default off
  double streaming_length_cm = 0.0;         // proper; only with streaming
  double supernova_energy_fraction = 0.0;   // of the total supernova energy
  double agn_thermal_energy_fraction = 0.0;
  bool losses_from_table = false;           // losses = table | none
  std::string loss_table_path;
  std::string loss_table_sha256;
  bool operator==(const CosmicRayConfig&) const = default;
};

// ------------------------------------------------------------- observables
enum class LosAxisConfig : std::uint8_t { kX = 0, kY = 1, kZ = 2 };
enum class ForestProfileConfig : std::uint8_t { kVoigt = 0, kDopplerOnly = 1 };
enum class HiSpinModelConfig : std::uint8_t {
  kSaturatedKinetic = 0,   // named shortcut T_s = T_K
  kCollisionalTable = 1,   // x_c from chui_21cm_collision_rates_v1 (+ T_cmb from S01)
};
enum class HiTransferConfig : std::uint8_t { kFullOpticalDepth = 0, kOpticallyThin = 1 };

// Inline (analysis-cadence) read-only observables over axis-aligned parallel
// sightlines of the current state (observables/observable_pipeline.hpp).
struct ObservablesConfig {
  bool enabled = false;
  std::uint32_t interval_steps = 0U;
  LosAxisConfig los_axis = LosAxisConfig::kZ;
  std::uint32_t sightlines_per_side = 0U;
  std::string output_stem = "observables";
  bool lyman_alpha_forest = false;
  ForestProfileConfig forest_profile = ForestProfileConfig::kVoigt;
  std::uint32_t forest_pixels = 0U;
  std::uint32_t forest_pdf_bins = 20U;
  bool hi_cube = false;
  HiSpinModelConfig hi_spin_model = HiSpinModelConfig::kSaturatedKinetic;
  HiTransferConfig hi_transfer = HiTransferConfig::kFullOpticalDepth;
  std::uint32_t hi_channels = 0U;
  double hi_velocity_half_width_km_s = 0.0;
  std::string hi_collision_table_path;
  std::string hi_collision_table_sha256;
  bool sz_maps = false;
  bool dispersion_map = false;
  // Corrective pass 04 (A01-02): explicit on-disk size limit of one epoch's
  // products (MiB). Default 65536 MiB = 64 GiB.
  std::uint32_t max_product_mib = 65536U;
  bool operator==(const ObservablesConfig&) const = default;
};

// ------------------------------------------------------------- instruments
enum class InstrumentBackendConfig : std::uint8_t {
  kDirectRime = 0,    // O02 CPU reference (integrated)
  kOskarExport = 1,   // O01 input export for an external OSKAR run (not executed)
  kAccelerated = 2,   // O03 GPU/NUFFT/matrix backends: refused (FAIL_CLOSED)
};
enum class InstrumentBeamConfig : std::uint8_t { kNone = 0, kGaussian = 1, kAiry = 2 };

// Virtual interferometer observing the observables.hi_cube product of the
// same analysis step (instruments/interferometry.hpp).
struct InstrumentsConfig {
  bool enabled = false;
  InstrumentBackendConfig backend = InstrumentBackendConfig::kDirectRime;
  std::string station_layout_path;      // text: name E N U [m] per line
  std::string station_layout_sha256;
  double latitude_deg = 0.0;
  double longitude_deg = 0.0;
  double phase_centre_ra_deg = 0.0;
  double phase_centre_dec_deg = 0.0;
  double hour_angle_start_deg = 0.0;
  double integration_s = 0.0;
  std::uint32_t time_steps = 0U;
  std::uint32_t time_subsamples = 1U;
  std::uint32_t channel_subsamples = 1U;
  double sefd_jy = 0.0;
  std::uint64_t noise_seed = 1U;
  InstrumentBeamConfig beam = InstrumentBeamConfig::kNone;
  double beam_fwhm_deg = 0.0;
  double beam_reference_mhz = 0.0;
  double dish_diameter_m = 0.0;
  double source_distance_mpc = 0.0;     // isolated runs only (angular scale of the cube)
  bool operator==(const InstrumentsConfig&) const = default;
};

// ---------------------------------------------------------------- lightcone
// Evolving lightcone accumulated during the run (observables/lightcone_product.hpp):
// radial rays over a square field of view from one observer at numerics.a_end.
// Lightcone ray set: a square gnomonic field, or every HEALPix pixel (full sky).
enum class LightconePixelizationConfig : std::uint8_t { kTangentPlane = 0, kHealpixRing = 1 };

[[nodiscard]] std::string lightconePixelizationConfigToString(LightconePixelizationConfig value);

struct LightconeConfig {
  bool enabled = false;
  double observer_x_mpc_comoving = 0.0;
  double observer_y_mpc_comoving = 0.0;
  double observer_z_mpc_comoving = 0.0;
  double axis_theta_deg = 0.0;  // field-of-view centre, angle from +z
  double axis_phi_deg = 0.0;    // angle from +x toward +y
  double field_of_view_deg = 0.0;  // full side of the square field, (0, 120]
  std::uint32_t pixels_per_side = 0U;
  LightconePixelizationConfig pixelization = LightconePixelizationConfig::kTangentPlane;
  std::uint32_t healpix_nside = 0U;  // healpix_ring only
  double max_redshift = 0.0;  // emission redshift limit, seen from z = 0
  std::string output_stem = "lightcone";
  std::uint32_t max_product_mib = 65536U;
  bool operator==(const LightconeConfig&) const = default;
};

struct ExtendedPhysicsConfig {
  NeutrinoPerturbationConfig neutrinos;
  CosmicRayConfig cosmic_rays;
  ObservablesConfig observables;
  InstrumentsConfig instruments;
  LightconeConfig lightcone;
  bool operator==(const ExtendedPhysicsConfig&) const = default;
};

[[nodiscard]] std::string neutrinoMethodConfigToString(NeutrinoMethodConfig value);
[[nodiscard]] std::string boltzmannTableFormatConfigToString(BoltzmannTableFormatConfig value);
[[nodiscard]] std::string boltzmannGaugeConfigToString(BoltzmannGaugeConfig value);
[[nodiscard]] std::string cosmicRayModelConfigToString(CosmicRayModelConfig value);
[[nodiscard]] std::string losAxisConfigToString(LosAxisConfig value);
[[nodiscard]] std::string forestProfileConfigToString(ForestProfileConfig value);
[[nodiscard]] std::string hiSpinModelConfigToString(HiSpinModelConfig value);
[[nodiscard]] std::string hiTransferConfigToString(HiTransferConfig value);
[[nodiscard]] std::string instrumentBackendConfigToString(InstrumentBackendConfig value);
[[nodiscard]] std::string instrumentBeamConfigToString(InstrumentBeamConfig value);

}  // namespace cosmosim::core
