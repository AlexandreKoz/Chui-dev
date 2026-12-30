// CHUI-EXT-PHYS-REF-v1 I02: [cosmic_rays], [observables] and [instruments]
// typed options. Source-only pass 01: NOT compiled or executed.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>

#include "cosmosim/core/simulation_mode.hpp"

#include "core/internal/config_extended_physics.hpp"

namespace cosmosim::core {
namespace {

template <typename E>
struct SectionChoice {
  std::string_view name;
  E value;
};

[[nodiscard]] std::string lowerTrimmedValue(const std::string& raw) {
  std::size_t b = 0;
  std::size_t e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  std::string out = raw.substr(b, e - b);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

template <typename E, std::size_t N>
[[nodiscard]] E parseSectionChoice(const std::string& raw, const std::string& key,
                                   const std::array<SectionChoice<E>, N>& table) {
  const std::string lower = lowerTrimmedValue(raw);
  for (const auto& entry : table) {
    if (entry.name == lower) return entry.value;
  }
  std::string allowed;
  for (const auto& entry : table) {
    if (!allowed.empty()) allowed += ", ";
    allowed += std::string(entry.name);
  }
  throw ConfigError("key '" + key + "': invalid value '" + raw + "' (allowed: " + allowed + ")");
}

template <typename E, std::size_t N>
[[nodiscard]] std::string sectionChoiceToString(E value, const std::array<SectionChoice<E>, N>& table,
                                                const char* type_name) {
  for (const auto& entry : table) {
    if (entry.value == value) return std::string(entry.name);
  }
  throw ConfigError(std::string("unhandled ") + type_name + " enum value during serialization");
}

void requireSection(bool condition, const std::string& message) {
  if (!condition) throw ConfigError(message);
}

inline constexpr std::array<SectionChoice<CosmicRayModelConfig>, 4> k_cosmic_ray_model_names{{
    {"none", CosmicRayModelConfig::kNone},
    {"grey", CosmicRayModelConfig::kGrey},
    {"two_moment", CosmicRayModelConfig::kTwoMoment},
    {"spectral", CosmicRayModelConfig::kSpectral},
}};

inline constexpr std::array<SectionChoice<LosAxisConfig>, 3> k_los_axis_names{{
    {"x", LosAxisConfig::kX}, {"y", LosAxisConfig::kY}, {"z", LosAxisConfig::kZ}}};
inline constexpr std::array<SectionChoice<LightconePixelizationConfig>, 2> k_lightcone_pixelization_names{{
    {"tangent_plane", LightconePixelizationConfig::kTangentPlane},
    {"healpix_ring", LightconePixelizationConfig::kHealpixRing}}};
inline constexpr std::array<SectionChoice<ForestProfileConfig>, 2> k_forest_profile_names{{
    {"voigt", ForestProfileConfig::kVoigt}, {"doppler_only", ForestProfileConfig::kDopplerOnly}}};
inline constexpr std::array<SectionChoice<HiSpinModelConfig>, 2> k_hi_spin_model_names{{
    {"saturated_kinetic", HiSpinModelConfig::kSaturatedKinetic},
    {"collisional_table", HiSpinModelConfig::kCollisionalTable}}};
inline constexpr std::array<SectionChoice<HiTransferConfig>, 2> k_hi_transfer_names{{
    {"full_optical_depth", HiTransferConfig::kFullOpticalDepth}, {"optically_thin", HiTransferConfig::kOpticallyThin}}};

inline constexpr std::array<SectionChoice<InstrumentBackendConfig>, 3> k_instrument_backend_names{{
    {"direct_rime", InstrumentBackendConfig::kDirectRime},
    {"oskar_export", InstrumentBackendConfig::kOskarExport},
    {"accelerated", InstrumentBackendConfig::kAccelerated}}};
inline constexpr std::array<SectionChoice<InstrumentBeamConfig>, 3> k_instrument_beam_names{{
    {"none", InstrumentBeamConfig::kNone}, {"gaussian", InstrumentBeamConfig::kGaussian}, {"airy", InstrumentBeamConfig::kAiry}}};

[[nodiscard]] bool parseSectionBool(const std::string& raw, const std::string& key) {
  const std::string v = lowerTrimmedValue(raw);
  if (v == "true") return true;
  if (v == "false") return false;
  throw ConfigError("key '" + key + "': invalid boolean value '" + raw + "'");
}

[[nodiscard]] std::uint32_t parseSectionUint(const std::string& raw, const std::string& key) {
  const std::string v = lowerTrimmedValue(raw);
  if (v.empty() || v.size() > 10U || !std::all_of(v.begin(), v.end(), [](unsigned char c) { return std::isdigit(c); })) {
    throw ConfigError("key '" + key + "': invalid unsigned integer '" + raw + "'");
  }
  const unsigned long long value = std::stoull(v);
  if (value > 0xFFFFFFFFULL) throw ConfigError("key '" + key + "': value exceeds 32-bit range");
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] double parseSectionDouble(const std::string& raw, const std::string& key) {
  const std::string v = lowerTrimmedValue(raw);
  char* end = nullptr;
  const double value = std::strtod(v.c_str(), &end);
  if (v.empty() || end != v.c_str() + static_cast<std::ptrdiff_t>(v.size()) || !std::isfinite(value)) {
    throw ConfigError("key '" + key + "': invalid finite floating-point value '" + raw + "'");
  }
  return value;
}

[[nodiscard]] std::string trimmedValue(const std::string& raw) {
  std::size_t b = 0;
  std::size_t e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  return raw.substr(b, e - b);
}

// Empty means "not set": every [cosmic_rays] key after `model` has no default.
void parseCosmicRaySection(const internal::ExtendedKeyLookup& lookup, CosmicRayConfig& cr) {
  const auto raw = [&](const char* name) { return trimmedValue(lookup(std::string("cosmic_rays.") + name)); };
  if (cr.model != CosmicRayModelConfig::kGrey) {
    if (cr.model != CosmicRayModelConfig::kNone) return;  // refused by validation
    for (const char* name : {"kappa_parallel_cm2_s", "kappa_perpendicular_cm2_s", "weak_field_threshold_gauss",
                             "streaming", "streaming_length_cm", "supernova_energy_fraction",
                             "agn_thermal_energy_fraction", "losses", "loss_table_path", "loss_table_sha256"}) {
      requireSection(raw(name).empty(), std::string("cosmic_rays.") + name +
                                            " would have no effect with cosmic_rays.model=none; remove it");
    }
    return;
  }
  const auto required = [&](const char* name) {
    const std::string value = raw(name);
    requireSection(!value.empty(), std::string("cosmic_rays.model=grey needs cosmic_rays.") + name + " (no default)");
    return value;
  };
  const auto number = [&](const char* name) {
    return parseSectionDouble(required(name), std::string("cosmic_rays.") + name);
  };
  const auto non_negative = [&](const char* name) {
    const double value = number(name);
    requireSection(value >= 0.0, std::string("cosmic_rays.") + name + " must be >= 0");
    return value;
  };
  const auto positive = [&](const char* name) {
    const double value = number(name);
    requireSection(value > 0.0, std::string("cosmic_rays.") + name + " must be > 0");
    return value;
  };
  const auto fraction = [&](const char* name) {
    const double value = number(name);
    requireSection(value >= 0.0 && value <= 1.0, std::string("cosmic_rays.") + name + " must lie in [0, 1]");
    return value;
  };
  cr.kappa_parallel_cm2_s = non_negative("kappa_parallel_cm2_s");
  cr.kappa_perpendicular_cm2_s = non_negative("kappa_perpendicular_cm2_s");
  cr.weak_field_threshold_gauss = positive("weak_field_threshold_gauss");
  cr.streaming = !raw("streaming").empty() && parseSectionBool(raw("streaming"), "cosmic_rays.streaming");
  if (cr.streaming) {
    cr.streaming_length_cm = positive("streaming_length_cm");
  } else {
    requireSection(raw("streaming_length_cm").empty(),
                   "cosmic_rays.streaming_length_cm would have no effect without cosmic_rays.streaming=true");
  }
  cr.supernova_energy_fraction = fraction("supernova_energy_fraction");
  cr.agn_thermal_energy_fraction = fraction("agn_thermal_energy_fraction");
  const std::string losses = lowerTrimmedValue(required("losses"));
  requireSection(losses == "table" || losses == "none",
                 "key 'cosmic_rays.losses': invalid value '" + losses + "' (allowed: table, none)");
  cr.losses_from_table = losses == "table";
  if (cr.losses_from_table) {
    cr.loss_table_path = required("loss_table_path");
    cr.loss_table_sha256 = required("loss_table_sha256");
  } else {
    requireSection(raw("loss_table_path").empty() && raw("loss_table_sha256").empty(),
                   "cosmic_rays.loss_table_path and _sha256 would have no effect with cosmic_rays.losses=none");
  }
}

}  // namespace

std::string losAxisConfigToString(LosAxisConfig value) { return sectionChoiceToString(value, k_los_axis_names, "LosAxisConfig"); }
std::string lightconePixelizationConfigToString(LightconePixelizationConfig value) {
  return sectionChoiceToString(value, k_lightcone_pixelization_names, "LightconePixelizationConfig");
}
std::string forestProfileConfigToString(ForestProfileConfig value) {
  return sectionChoiceToString(value, k_forest_profile_names, "ForestProfileConfig");
}
std::string hiSpinModelConfigToString(HiSpinModelConfig value) {
  return sectionChoiceToString(value, k_hi_spin_model_names, "HiSpinModelConfig");
}
std::string hiTransferConfigToString(HiTransferConfig value) {
  return sectionChoiceToString(value, k_hi_transfer_names, "HiTransferConfig");
}

std::string instrumentBackendConfigToString(InstrumentBackendConfig value) {
  return sectionChoiceToString(value, k_instrument_backend_names, "InstrumentBackendConfig");
}
std::string instrumentBeamConfigToString(InstrumentBeamConfig value) {
  return sectionChoiceToString(value, k_instrument_beam_names, "InstrumentBeamConfig");
}

std::string cosmicRayModelConfigToString(CosmicRayModelConfig value) {
  return sectionChoiceToString(value, k_cosmic_ray_model_names, "CosmicRayModelConfig");
}

namespace internal {

const std::vector<ExtendedKeyDefault>& extendedPhysicsSectionKeyDefaults() {
  static const std::vector<ExtendedKeyDefault> keys = {
      {"cosmic_rays.model", "none"},
      {"cosmic_rays.kappa_parallel_cm2_s", ""},
      {"cosmic_rays.kappa_perpendicular_cm2_s", ""},
      {"cosmic_rays.weak_field_threshold_gauss", ""},
      {"cosmic_rays.streaming", ""},
      {"cosmic_rays.streaming_length_cm", ""},
      {"cosmic_rays.supernova_energy_fraction", ""},
      {"cosmic_rays.agn_thermal_energy_fraction", ""},
      {"cosmic_rays.losses", ""},
      {"cosmic_rays.loss_table_path", ""},
      {"cosmic_rays.loss_table_sha256", ""},
      {"observables.enabled", "false"},
      {"observables.interval_steps", "0"},
      {"observables.los_axis", "z"},
      {"observables.sightlines_per_side", "0"},
      {"observables.output_stem", "observables"},
      {"observables.lyman_alpha_forest", "false"},
      {"observables.forest_profile", "voigt"},
      {"observables.forest_pixels", "0"},
      {"observables.forest_pdf_bins", "20"},
      {"observables.hi_cube", "false"},
      {"observables.hi_spin_model", "saturated_kinetic"},
      {"observables.hi_transfer", "full_optical_depth"},
      {"observables.hi_channels", "0"},
      {"observables.hi_velocity_half_width_km_s", "0"},
      {"observables.hi_collision_table_path", ""},
      {"observables.hi_collision_table_sha256", ""},
      {"observables.sz_maps", "false"},
      {"observables.dispersion_map", "false"},
      {"observables.max_product_mib", "65536"},
      {"instruments.enabled", "false"},
      {"instruments.backend", "direct_rime"},
      {"instruments.station_layout_path", ""},
      {"instruments.station_layout_sha256", ""},
      {"instruments.latitude_deg", "0"},
      {"instruments.longitude_deg", "0"},
      {"instruments.phase_centre_ra_deg", "0"},
      {"instruments.phase_centre_dec_deg", "0"},
      {"instruments.hour_angle_start_deg", "0"},
      {"instruments.integration_s", "0"},
      {"instruments.time_steps", "0"},
      {"instruments.time_subsamples", "1"},
      {"instruments.channel_subsamples", "1"},
      {"instruments.sefd_jy", "0"},
      {"instruments.noise_seed", "1"},
      {"instruments.beam", "none"},
      {"instruments.beam_fwhm_deg", "0"},
      {"instruments.beam_reference_mhz", "0"},
      {"instruments.dish_diameter_m", "0"},
      {"instruments.source_distance_mpc", "0"},
      {"lightcone.enabled", "false"},
      {"lightcone.observer_x_mpc_comoving", "0"},
      {"lightcone.observer_y_mpc_comoving", "0"},
      {"lightcone.observer_z_mpc_comoving", "0"},
      {"lightcone.axis_theta_deg", "0"},
      {"lightcone.axis_phi_deg", "0"},
      {"lightcone.field_of_view_deg", "0"},
      {"lightcone.pixels_per_side", "0"},
      {"lightcone.pixelization", "tangent_plane"},
      {"lightcone.healpix_nside", "0"},
      {"lightcone.max_redshift", "0"},
      {"lightcone.output_stem", "lightcone"},
      {"lightcone.max_product_mib", "65536"},
  };
  return keys;
}

void parseExtendedPhysicsSectionsAfterNeutrinos(const ExtendedKeyLookup& lookup, SimulationConfig& config) {
  config.extended.cosmic_rays.model =
      parseSectionChoice(lookup("cosmic_rays.model"), "cosmic_rays.model", k_cosmic_ray_model_names);
  parseCosmicRaySection(lookup, config.extended.cosmic_rays);
  ObservablesConfig& o = config.extended.observables;
  o.enabled = parseSectionBool(lookup("observables.enabled"), "observables.enabled");
  o.interval_steps = parseSectionUint(lookup("observables.interval_steps"), "observables.interval_steps");
  o.los_axis = parseSectionChoice(lookup("observables.los_axis"), "observables.los_axis", k_los_axis_names);
  o.sightlines_per_side = parseSectionUint(lookup("observables.sightlines_per_side"), "observables.sightlines_per_side");
  o.output_stem = trimmedValue(lookup("observables.output_stem"));
  o.lyman_alpha_forest = parseSectionBool(lookup("observables.lyman_alpha_forest"), "observables.lyman_alpha_forest");
  o.forest_profile =
      parseSectionChoice(lookup("observables.forest_profile"), "observables.forest_profile", k_forest_profile_names);
  o.forest_pixels = parseSectionUint(lookup("observables.forest_pixels"), "observables.forest_pixels");
  o.forest_pdf_bins = parseSectionUint(lookup("observables.forest_pdf_bins"), "observables.forest_pdf_bins");
  o.hi_cube = parseSectionBool(lookup("observables.hi_cube"), "observables.hi_cube");
  o.hi_spin_model =
      parseSectionChoice(lookup("observables.hi_spin_model"), "observables.hi_spin_model", k_hi_spin_model_names);
  o.hi_transfer = parseSectionChoice(lookup("observables.hi_transfer"), "observables.hi_transfer", k_hi_transfer_names);
  o.hi_channels = parseSectionUint(lookup("observables.hi_channels"), "observables.hi_channels");
  o.hi_velocity_half_width_km_s =
      parseSectionDouble(lookup("observables.hi_velocity_half_width_km_s"), "observables.hi_velocity_half_width_km_s");
  o.hi_collision_table_path = trimmedValue(lookup("observables.hi_collision_table_path"));
  o.hi_collision_table_sha256 = trimmedValue(lookup("observables.hi_collision_table_sha256"));
  o.sz_maps = parseSectionBool(lookup("observables.sz_maps"), "observables.sz_maps");
  o.dispersion_map = parseSectionBool(lookup("observables.dispersion_map"), "observables.dispersion_map");
  o.max_product_mib = parseSectionUint(lookup("observables.max_product_mib"), "observables.max_product_mib");
  InstrumentsConfig& in = config.extended.instruments;
  const auto key = [](const char* name) { return std::string("instruments.") + name; };
  in.enabled = parseSectionBool(lookup(key("enabled")), key("enabled"));
  in.backend = parseSectionChoice(lookup(key("backend")), key("backend"), k_instrument_backend_names);
  in.station_layout_path = trimmedValue(lookup(key("station_layout_path")));
  in.station_layout_sha256 = trimmedValue(lookup(key("station_layout_sha256")));
  in.latitude_deg = parseSectionDouble(lookup(key("latitude_deg")), key("latitude_deg"));
  in.longitude_deg = parseSectionDouble(lookup(key("longitude_deg")), key("longitude_deg"));
  in.phase_centre_ra_deg = parseSectionDouble(lookup(key("phase_centre_ra_deg")), key("phase_centre_ra_deg"));
  in.phase_centre_dec_deg = parseSectionDouble(lookup(key("phase_centre_dec_deg")), key("phase_centre_dec_deg"));
  in.hour_angle_start_deg = parseSectionDouble(lookup(key("hour_angle_start_deg")), key("hour_angle_start_deg"));
  in.integration_s = parseSectionDouble(lookup(key("integration_s")), key("integration_s"));
  in.time_steps = parseSectionUint(lookup(key("time_steps")), key("time_steps"));
  in.time_subsamples = parseSectionUint(lookup(key("time_subsamples")), key("time_subsamples"));
  in.channel_subsamples = parseSectionUint(lookup(key("channel_subsamples")), key("channel_subsamples"));
  in.sefd_jy = parseSectionDouble(lookup(key("sefd_jy")), key("sefd_jy"));
  in.noise_seed = parseSectionUint(lookup(key("noise_seed")), key("noise_seed"));
  in.beam = parseSectionChoice(lookup(key("beam")), key("beam"), k_instrument_beam_names);
  in.beam_fwhm_deg = parseSectionDouble(lookup(key("beam_fwhm_deg")), key("beam_fwhm_deg"));
  in.beam_reference_mhz = parseSectionDouble(lookup(key("beam_reference_mhz")), key("beam_reference_mhz"));
  in.dish_diameter_m = parseSectionDouble(lookup(key("dish_diameter_m")), key("dish_diameter_m"));
  in.source_distance_mpc = parseSectionDouble(lookup(key("source_distance_mpc")), key("source_distance_mpc"));
  LightconeConfig& lc = config.extended.lightcone;
  const auto number = [&](const char* name) {
    const std::string full = std::string("lightcone.") + name;
    return parseSectionDouble(lookup(full), full);
  };
  lc.enabled = parseSectionBool(lookup("lightcone.enabled"), "lightcone.enabled");
  lc.observer_x_mpc_comoving = number("observer_x_mpc_comoving");
  lc.observer_y_mpc_comoving = number("observer_y_mpc_comoving");
  lc.observer_z_mpc_comoving = number("observer_z_mpc_comoving");
  lc.axis_theta_deg = number("axis_theta_deg");
  lc.axis_phi_deg = number("axis_phi_deg");
  lc.field_of_view_deg = number("field_of_view_deg");
  lc.pixels_per_side = parseSectionUint(lookup("lightcone.pixels_per_side"), "lightcone.pixels_per_side");
  lc.pixelization = parseSectionChoice(lookup("lightcone.pixelization"), "lightcone.pixelization",
                                       k_lightcone_pixelization_names);
  lc.healpix_nside = parseSectionUint(lookup("lightcone.healpix_nside"), "lightcone.healpix_nside");
  lc.max_redshift = number("max_redshift");
  lc.output_stem = trimmedValue(lookup("lightcone.output_stem"));
  lc.max_product_mib = parseSectionUint(lookup("lightcone.max_product_mib"), "lightcone.max_product_mib");
}

void appendExtendedPhysicsSectionsAfterNeutrinos(NormalizedConfigStream& stream, const ExtendedPhysicsConfig& extended) {
  if (extended.cosmic_rays.model != CosmicRayModelConfig::kNone) {
    stream << "\n[cosmic_rays]\n";
    const CosmicRayConfig& cr = extended.cosmic_rays;
    stream << "model = " << cosmicRayModelConfigToString(cr.model) << '\n';
    if (cr.model == CosmicRayModelConfig::kGrey) {
      stream << "kappa_parallel_cm2_s = " << cr.kappa_parallel_cm2_s << '\n';
      stream << "kappa_perpendicular_cm2_s = " << cr.kappa_perpendicular_cm2_s << '\n';
      stream << "weak_field_threshold_gauss = " << cr.weak_field_threshold_gauss << '\n';
      stream << "streaming = " << (cr.streaming ? "true" : "false") << '\n';
      if (cr.streaming) stream << "streaming_length_cm = " << cr.streaming_length_cm << '\n';
      stream << "supernova_energy_fraction = " << cr.supernova_energy_fraction << '\n';
      stream << "agn_thermal_energy_fraction = " << cr.agn_thermal_energy_fraction << '\n';
      stream << "losses = " << (cr.losses_from_table ? "table" : "none") << '\n';
      if (cr.losses_from_table) {
        stream << "loss_table_path = " << cr.loss_table_path << '\n';
        stream << "loss_table_sha256 = " << cr.loss_table_sha256 << '\n';
      }
    }
  }
  const ObservablesConfig& o = extended.observables;
  if (o.enabled) {
    stream << "\n[observables]\n";
    stream << "enabled = true\n";
    stream << "interval_steps = " << o.interval_steps << '\n';
    stream << "los_axis = " << losAxisConfigToString(o.los_axis) << '\n';
    stream << "sightlines_per_side = " << o.sightlines_per_side << '\n';
    stream << "output_stem = " << o.output_stem << '\n';
    stream << "lyman_alpha_forest = " << (o.lyman_alpha_forest ? "true" : "false") << '\n';
    stream << "forest_profile = " << forestProfileConfigToString(o.forest_profile) << '\n';
    stream << "forest_pixels = " << o.forest_pixels << '\n';
    stream << "forest_pdf_bins = " << o.forest_pdf_bins << '\n';
    stream << "hi_cube = " << (o.hi_cube ? "true" : "false") << '\n';
    stream << "hi_spin_model = " << hiSpinModelConfigToString(o.hi_spin_model) << '\n';
    stream << "hi_transfer = " << hiTransferConfigToString(o.hi_transfer) << '\n';
    stream << "hi_channels = " << o.hi_channels << '\n';
    stream << "hi_velocity_half_width_km_s = " << o.hi_velocity_half_width_km_s << '\n';
    stream << "hi_collision_table_path = " << o.hi_collision_table_path << '\n';
    stream << "hi_collision_table_sha256 = " << o.hi_collision_table_sha256 << '\n';
    stream << "sz_maps = " << (o.sz_maps ? "true" : "false") << '\n';
    stream << "dispersion_map = " << (o.dispersion_map ? "true" : "false") << '\n';
    stream << "max_product_mib = " << o.max_product_mib << '\n';
  }
  const InstrumentsConfig& in = extended.instruments;
  if (in.enabled) {
    stream << "\n[instruments]\nenabled = true\n";
    stream << "backend = " << instrumentBackendConfigToString(in.backend) << '\n';
    stream << "station_layout_path = " << in.station_layout_path << '\n';
    stream << "station_layout_sha256 = " << in.station_layout_sha256 << '\n';
    stream << "latitude_deg = " << in.latitude_deg << '\n';
    stream << "longitude_deg = " << in.longitude_deg << '\n';
    stream << "phase_centre_ra_deg = " << in.phase_centre_ra_deg << '\n';
    stream << "phase_centre_dec_deg = " << in.phase_centre_dec_deg << '\n';
    stream << "hour_angle_start_deg = " << in.hour_angle_start_deg << '\n';
    stream << "integration_s = " << in.integration_s << '\n';
    stream << "time_steps = " << in.time_steps << '\n';
    stream << "time_subsamples = " << in.time_subsamples << '\n';
    stream << "channel_subsamples = " << in.channel_subsamples << '\n';
    stream << "sefd_jy = " << in.sefd_jy << '\n';
    stream << "noise_seed = " << in.noise_seed << '\n';
    stream << "beam = " << instrumentBeamConfigToString(in.beam) << '\n';
    stream << "beam_fwhm_deg = " << in.beam_fwhm_deg << '\n';
    stream << "beam_reference_mhz = " << in.beam_reference_mhz << '\n';
    stream << "dish_diameter_m = " << in.dish_diameter_m << '\n';
    stream << "source_distance_mpc = " << in.source_distance_mpc << '\n';
  }
  const LightconeConfig& lc = extended.lightcone;
  if (lc.enabled) {
    stream << "\n[lightcone]\nenabled = true\n";
    stream << "observer_x_mpc_comoving = " << lc.observer_x_mpc_comoving << '\n';
    stream << "observer_y_mpc_comoving = " << lc.observer_y_mpc_comoving << '\n';
    stream << "observer_z_mpc_comoving = " << lc.observer_z_mpc_comoving << '\n';
    stream << "axis_theta_deg = " << lc.axis_theta_deg << '\n';
    stream << "axis_phi_deg = " << lc.axis_phi_deg << '\n';
    stream << "field_of_view_deg = " << lc.field_of_view_deg << '\n';
    stream << "pixels_per_side = " << lc.pixels_per_side << '\n';
    if (lc.pixelization == LightconePixelizationConfig::kHealpixRing) {
      stream << "pixelization = " << lightconePixelizationConfigToString(lc.pixelization) << '\n';
      stream << "healpix_nside = " << lc.healpix_nside << '\n';
    }
    stream << "max_redshift = " << lc.max_redshift << '\n';
    stream << "output_stem = " << lc.output_stem << '\n';
    stream << "max_product_mib = " << lc.max_product_mib << '\n';
  }
}

void validateExtendedPhysicsSectionsAfterNeutrinos(const SimulationConfig& config) {
  const CosmicRayConfig& cr = config.extended.cosmic_rays;
  if (cr.model != CosmicRayModelConfig::kNone) {
    requireSection(config.mhd.enabled,
                   "cosmic_rays.model=" + cosmicRayModelConfigToString(cr.model) +
                       " needs the CT magnetic-field authority (mhd.enabled=true) for field-aligned transport");
    requireSection(false,
                   "cosmic_rays.model=" + cosmicRayModelConfigToString(cr.model) +
                       ": the transport, spectral, loss and injection kernels exist (cosmosim/cosmic_rays/*) but the "
                       "MHD level stepper has no CR stage; CR state is not allocated on AMR patches, not carried "
                       "through halo/EMF exchange, regrid, migration or restart, and no SN/AGN feedback budget "
                       "debits CR energy (FAIL_CLOSED; see the extended-physics ledger, CR07)");
  }
  const LightconeConfig& lc = config.extended.lightcone;
  if (!lc.enabled) {
    requireSection(lc == LightconeConfig{},
                   "lightcone.enabled=false but other [lightcone] keys differ from their defaults; those keys would "
                   "have no effect. Remove them or set lightcone.enabled=true");
  } else {
    requireSection(buildModePolicy(config.mode).cosmological_comoving_frame,
                   "lightcone needs a cosmological comoving run");
    requireSection(config.numerics.integrator_time_variable == IntegratorTimeVariable::kScaleFactor ||
                       config.numerics.integrator_time_variable == IntegratorTimeVariable::kLogScaleFactor,
                   "lightcone places the observer at numerics.a_end: integrate in scale_factor or log_scale_factor");
    requireSection(config.numerics.a_end <= 1.0 && config.numerics.a_begin < config.numerics.a_end,
                   "lightcone needs numerics.a_begin < numerics.a_end <= 1");
    requireSection(config.physics.thermochemistry_backend == ThermochemistryBackendMode::kFixedHybrid ||
                       config.physics.thermochemistry_backend == ThermochemistryBackendMode::kFixedDetailed,
                   "lightcone needs species-resolved composition lanes (n_e): use "
                   "physics.thermochemistry_backend=fixed_hybrid or fixed_detailed. Other backends store no species "
                   "and no electron density is substituted");
    requireSection(config.numerics.hierarchical_max_rung == 0,
                   "lightcone records gas runs, which require numerics.hierarchical_max_rung=0");
    if (lc.pixelization == LightconePixelizationConfig::kHealpixRing) {
      // 12 * 1024^2 rays, within the 4096^2 bound of the square field.
      requireSection(lc.healpix_nside >= 1U && lc.healpix_nside <= 1024U,
                     "lightcone.pixelization=healpix_ring needs lightcone.healpix_nside in [1, 1024]");
      requireSection(lc.pixels_per_side == 0U && lc.field_of_view_deg == 0.0 && lc.axis_theta_deg == 0.0 &&
                         lc.axis_phi_deg == 0.0,
                     "lightcone.pixelization=healpix_ring covers the full sky: pixels_per_side, field_of_view_deg and "
                     "the axis angles would have no effect; remove them");
    } else {
      requireSection(lc.healpix_nside == 0U,
                     "lightcone.healpix_nside has no effect without lightcone.pixelization=healpix_ring");
      requireSection(lc.pixels_per_side >= 1U && lc.pixels_per_side <= 4096U,
                     "lightcone.pixels_per_side must lie in [1, 4096]");
      requireSection(lc.field_of_view_deg > 0.0 && lc.field_of_view_deg <= 120.0,
                     "lightcone.field_of_view_deg must lie in (0, 120] (gnomonic square field)");
      requireSection(lc.axis_theta_deg >= 0.0 && lc.axis_theta_deg <= 180.0 && std::abs(lc.axis_phi_deg) <= 360.0,
                     "lightcone.axis_theta_deg must lie in [0, 180] and axis_phi_deg in [-360, 360]");
    }
    requireSection(lc.max_redshift > 0.0 && 1.0 / (1.0 + lc.max_redshift) < config.numerics.a_end,
                   "lightcone.max_redshift must reach beyond the observer: 1/(1+max_redshift) < numerics.a_end");
    requireSection(!lc.output_stem.empty() && lc.output_stem.find('/') == std::string::npos &&
                       lc.output_stem.find("..") == std::string::npos,
                   "lightcone.output_stem must be a plain file stem (no path separators)");
    requireSection(lc.max_product_mib >= 1U, "lightcone.max_product_mib must be >= 1");
  }
  const InstrumentsConfig& in = config.extended.instruments;
  if (!in.enabled) {
    requireSection(in == InstrumentsConfig{},
                   "instruments.enabled=false but other [instruments] keys differ from their defaults; those keys "
                   "would have no effect. Remove them or set instruments.enabled=true");
  } else {
    requireSection(in.backend != InstrumentBackendConfig::kAccelerated,
                   "instruments.backend=accelerated: no GPU direct-sum, NUFFT or antenna-matrix backend exists and no "
                   "accuracy comparison against the direct reference has been made (FAIL_CLOSED; use direct_rime)");
    requireSection(config.extended.observables.enabled && config.extended.observables.hi_cube,
                   "instruments observe the observables.hi_cube product of the same step; enable it");
    requireSection(!in.station_layout_path.empty() && in.station_layout_sha256.size() == 64U,
                   "instruments require station_layout_path and a 64-hex station_layout_sha256 (no array is bundled)");
    requireSection(std::abs(in.latitude_deg) <= 90.0 && std::abs(in.phase_centre_dec_deg) <= 90.0,
                   "instruments latitude/declination must lie in [-90, 90] degrees");
    requireSection(in.integration_s > 0.0 && in.time_steps >= 1U && in.time_subsamples >= 1U &&
                       in.channel_subsamples >= 1U && in.channel_subsamples <= 64U,
                   "instruments need integration_s > 0, time_steps >= 1 and subsamples in [1, 64]");
    requireSection(in.sefd_jy >= 0.0, "instruments.sefd_jy must be >= 0 (0 = noiseless)");
    if (in.beam == InstrumentBeamConfig::kGaussian) {
      requireSection(in.beam_fwhm_deg > 0.0 && in.beam_reference_mhz > 0.0,
                     "instruments.beam=gaussian requires beam_fwhm_deg and beam_reference_mhz > 0 (no default beam)");
    } else if (in.beam == InstrumentBeamConfig::kAiry) {
      requireSection(in.dish_diameter_m > 0.0, "instruments.beam=airy requires dish_diameter_m > 0");
    }
    const bool cosmological_run = buildModePolicy(config.mode).cosmological_comoving_frame;
    requireSection(cosmological_run ? in.source_distance_mpc == 0.0 : in.source_distance_mpc > 0.0,
                   "instruments.source_distance_mpc must be > 0 for isolated runs (angular scale of the cube) and 0 "
                   "for cosmological runs (the S01 transverse comoving distance is used)");
  }
  const ObservablesConfig& o = config.extended.observables;
  if (!o.enabled) {
    requireSection(o == ObservablesConfig{},
                   "observables.enabled=false but other [observables] keys differ from their defaults; those keys "
                   "would have no effect. Remove them or set observables.enabled=true");
    return;
  }
  requireSection(o.interval_steps >= 1U, "observables.interval_steps must be >= 1");
  requireSection(o.sightlines_per_side >= 1U && o.sightlines_per_side <= 4096U,
                 "observables.sightlines_per_side must lie in [1, 4096]");
  requireSection(!o.output_stem.empty() && o.output_stem.find('/') == std::string::npos &&
                     o.output_stem.find("..") == std::string::npos,
                 "observables.output_stem must be a plain file stem (no path separators)");
  requireSection(o.lyman_alpha_forest || o.hi_cube || o.sz_maps || o.dispersion_map,
                 "observables.enabled=true requires at least one product (lyman_alpha_forest, hi_cube, sz_maps, "
                 "dispersion_map)");
  requireSection(config.physics.thermochemistry_backend != ThermochemistryBackendMode::kLegacyCooling,
                 "observables need species-resolved composition lanes (n_HI, n_e) from a Part 2 thermochemistry "
                 "backend; the legacy cooling path carries no species and no value is substituted");
  // Corrective pass 04 (A01-02): explicit output-size policy. The products
  // are streamed (bounded RAM), but their on-disk size is the deck's choice;
  // a deck whose epoch would exceed observables.max_product_mib is refused at
  // admission instead of discovering an 8 TiB cube at run time. Checked
  // 128-bit-free arithmetic: every factor is <= 2^32, products are bounded
  // step by step against the limit.
  requireSection(o.max_product_mib >= 1U, "observables.max_product_mib must be >= 1");
  {
    const long double n2 = static_cast<long double>(o.sightlines_per_side) * o.sightlines_per_side;
    long double values = 0.0L;
    if (o.lyman_alpha_forest) values += n2 * o.forest_pixels;
    if (o.hi_cube) values += n2 * o.hi_channels;
    if (o.sz_maps) values += 3.0L * n2;
    if (o.dispersion_map) values += n2;
    long double bytes = values * 8.0L;
    const InstrumentsConfig& in = config.extended.instruments;
    if (in.enabled && o.hi_cube && in.backend == InstrumentBackendConfig::kDirectRime) {
      // Stations are not known before the layout is read: this is a LOWER
      // bound (one baseline). The authoritative check runs when the epoch
      // starts with the actual station count (estimateObservableDiskBytes,
      // A04-05) and the staged bytes are verified before publication.
      bytes += static_cast<long double>(in.time_steps) * o.hi_channels * 65.0L;
    }
    const long double limit = static_cast<long double>(o.max_product_mib) * 1048576.0L;
    requireSection(bytes <= limit,
                   "observables products of one epoch would occupy more than observables.max_product_mib MiB on "
                   "disk; reduce sightlines/channels/pixels or raise the explicit limit");
  }
  const bool cosmological = buildModePolicy(config.mode).cosmological_comoving_frame;
  if (o.lyman_alpha_forest) {
    requireSection(cosmological, "observables.lyman_alpha_forest needs a cosmological comoving run (Hubble velocity axis)");
    requireSection(o.forest_pixels >= 16U && (o.forest_pixels & (o.forest_pixels - 1U)) == 0U,
                   "observables.forest_pixels must be a power of two >= 16 (1-D flux power spectrum)");
    requireSection(o.forest_pdf_bins >= 2U && o.forest_pdf_bins <= 65536U,
                   "observables.forest_pdf_bins must lie in [2, 65536] (A04-04: bounded estimator memory)");
  }
  if (o.hi_cube) {
    requireSection(o.hi_channels >= 1U && o.hi_channels <= 65536U, "observables.hi_channels must lie in [1, 65536]");
    requireSection(o.hi_velocity_half_width_km_s > 0.0, "observables.hi_velocity_half_width_km_s must be > 0");
    if (cosmological) {
      requireSection(config.cosmology.radiation_species.enabled,
                     "observables.hi_cube in a cosmological run needs the CMB background T_cmb(a) "
                     "(cosmology.radiation_background=photons_neutrinos); no independent CMB temperature exists");
    }
    if (o.hi_spin_model == HiSpinModelConfig::kCollisionalTable) {
      requireSection(cosmological, "observables.hi_spin_model=collisional_table needs T_gamma(z) (cosmological run)");
      requireSection(!o.hi_collision_table_path.empty() && o.hi_collision_table_sha256.size() == 64U,
                     "observables.hi_spin_model=collisional_table requires hi_collision_table_path and a 64-hex "
                     "hi_collision_table_sha256 (schema chui_21cm_collision_rates_v1; no kappa_10 is bundled)");
    } else {
      requireSection(o.hi_collision_table_path.empty() && o.hi_collision_table_sha256.empty(),
                     "observables.hi_collision_table_* set with hi_spin_model=saturated_kinetic (inert keys)");
    }
  }
}

}  // namespace internal
}  // namespace cosmosim::core
