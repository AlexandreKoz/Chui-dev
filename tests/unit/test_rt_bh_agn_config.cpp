// CHUI-RT-BH-AGN-REF-v1 B04 admission tests (V04 disabled equivalence, V05/V07
// admission). NOT RUN in pass 01.
#include "../support/test_require.hpp"

#include <string>

#include "cosmosim/core/config.hpp"

namespace {

using cosmosim::core::ConfigError;
using cosmosim::core::loadFrozenConfigFromString;

// Isolated gravity has no periodic assignment window (docs/configuration.md).
const std::string k_base = "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n";

bool rejects(const std::string& text, const std::string& needle) {
  try {
    (void)loadFrozenConfigFromString(text, "rt_bh_agn_case");
  } catch (const ConfigError& error) {
    return std::string(error.what()).find(needle) != std::string::npos;
  }
  return false;
}

void testDisabledDefaultsKeepNormalizedTextUnchanged() {
  const auto frozen = loadFrozenConfigFromString(k_base, "defaults");
  CHUI_REQUIRE(frozen.normalized_text.find("rt_enabled") == std::string::npos);
  CHUI_REQUIRE(frozen.normalized_text.find("bh_engine_model") == std::string::npos);
  CHUI_REQUIRE(frozen.normalized_text.find("agn_feedback_model") == std::string::npos);
  CHUI_REQUIRE(!frozen.config.physics.rt.enabled);
  CHUI_REQUIRE(frozen.config.physics.bh_engine.model == cosmosim::core::BhEngineModelConfig::kLegacyHostCell);
}

void testInertKeysRejected() {
  CHUI_REQUIRE(rejects(k_base + "physics.rt_cfl = 0.2\n", "physics.rt_enabled=false"));
  CHUI_REQUIRE(rejects(k_base + "physics.bh_torque_epsilon = 0.1\n", "legacy_host_cell"));
  CHUI_REQUIRE(rejects(k_base + "physics.agn_thermal_efficiency = 0.01\n", "legacy_thermal_host"));
}

std::string referenceEngine() {
  return k_base +
      "physics.enable_black_hole_agn = true\n"
      "physics.bh_engine_model = reference_v1\n"
      "physics.bh_supply_model = bondi\n"
      "physics.bh_kernel_radius_min_kpc_phys = 0.1\n"
      "physics.bh_kernel_radius_max_kpc_phys = 1.0\n"
      "physics.bh_kernel_target_gas_mass_code = 1.0e-3\n"
      "physics.bh_disk_viscous_time_years = 1.0e6\n"
      "physics.agn_feedback_model = channels_v1\n"
      "physics.agn_thermal_efficiency = 0.015\n";
}

void testReferenceEngineAdmittedAndRoundTrips() {
  const auto frozen = loadFrozenConfigFromString(referenceEngine(), "reference_engine");
  CHUI_REQUIRE(frozen.config.physics.bh_engine.model == cosmosim::core::BhEngineModelConfig::kReferenceV1);
  CHUI_REQUIRE(frozen.normalized_text.find("bh_engine_model = reference_v1") != std::string::npos);
  CHUI_REQUIRE(frozen.normalized_text.find("agn_feedback_model = channels_v1") != std::string::npos);
  const auto again = loadFrozenConfigFromString(frozen.normalized_text, "round_trip");
  CHUI_REQUIRE(again.normalized_text == frozen.normalized_text);
}

void testReferenceEngineRefusals() {
  // Torque without explicit epsilon (no default calibration).
  std::string torque = referenceEngine();
  torque.replace(torque.find("bh_supply_model = bondi"), std::string("bh_supply_model = bondi").size(),
                 "bh_supply_model = bondi_torque");
  CHUI_REQUIRE(rejects(torque, "bh_torque_epsilon"));
  // Legacy-only feedback keys with the reference engine.
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.bh_epsilon_f = 0.05\n", "legacy_host_cell-only"));
  // P1 models refused.
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.bh_spin_model = kerr_thin_disk\n", "P1"));
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.agn_magnetic_injection = true\n", "P1"));
  // Wind without a mass origin.
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.agn_wind_efficiency = 0.01\nphysics.agn_wind_velocity_km_s = 1000\n",
                       "bh_disk_wind_loading"));
  // Superluminal-domain jet rejected, not capped (pass 02 A11: the velocity
  // key only exists for the velocity-constrained mass-loaded jet model).
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.agn_jet_efficiency = 0.01\nphysics.agn_jet_model = mass_loaded_disk\n"
                                           "physics.bh_disk_wind_loading = 1.0\nphysics.agn_jet_velocity_km_s = 2.0e5\n",
                       "nonrelativistic"));
  // An energy-constrained jet with an explicit (inert) velocity is refused.
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.agn_jet_efficiency = 0.01\nphysics.agn_jet_velocity_km_s = 1.0e4\n",
                       "momentum_entrainment"));
}

// Order C6: the distributed provider and the two former single-rank features
// are admitted on several ranks; the serial provider stays single-rank.
void testBlackHoleRankAdmission() {
  const std::string seeding = referenceEngine() +
      "physics.bh_enable_seeding = true\nphysics.bh_seed_cadence_steps = 4\n"
      "physics.bh_seed_halo_mass_threshold_code = 1.0\nphysics.bh_seed_mass_code = 1.0e-4\n";
  const std::string ranks = "parallel.mpi_ranks_expected = 4\n";
  const auto frozen = loadFrozenConfigFromString(
      seeding + "physics.bh_seed_model = halo_fof\nphysics.bh_dynamics_model = unresolved_chandrasekhar\n"
                "physics.bh_merger_model = bound_pair\n" + ranks,
      "c6_ranks");
  CHUI_REQUIRE(frozen.config.physics.bh_engine.seed_model == cosmosim::core::BhSeedModelConfig::kHaloFof);
  CHUI_REQUIRE(frozen.normalized_text.find("bh_seed_model = halo_fof\n") != std::string::npos);
  CHUI_REQUIRE(loadFrozenConfigFromString(frozen.normalized_text, "c6_reload").normalized_text ==
               frozen.normalized_text);
  CHUI_REQUIRE(rejects(seeding + "physics.bh_seed_model = halo_fof_serial\n" + ranks, "single-rank provider"));
  std::string no_cadence = seeding + "physics.bh_seed_model = halo_fof\n";
  no_cadence.replace(no_cadence.find("seed_cadence_steps = 4"), std::string("seed_cadence_steps = 4").size(),
                     "seed_cadence_steps = 0");
  CHUI_REQUIRE(rejects(no_cadence, "bh_seed_cadence_steps"));
  // Order A31: the seeded-halo core settings have defaults, survive the
  // normalized dump and are range checked.
  CHUI_REQUIRE(frozen.config.physics.bh_engine.seed_core_particles == 32U);
  CHUI_REQUIRE(frozen.config.physics.bh_engine.seed_core_retention == 0.5);
  const std::string seeded = seeding + "physics.bh_seed_model = halo_fof\n";
  const auto custom = loadFrozenConfigFromString(
      seeded + "physics.bh_seed_core_particles = 12\nphysics.bh_seed_core_retention = 0.25\n" + ranks, "a31_core");
  CHUI_REQUIRE(custom.config.physics.bh_engine.seed_core_particles == 12U);
  CHUI_REQUIRE(custom.config.physics.bh_engine.seed_core_retention == 0.25);
  CHUI_REQUIRE(loadFrozenConfigFromString(custom.normalized_text, "a31_reload").normalized_text ==
               custom.normalized_text);
  CHUI_REQUIRE(rejects(seeded + "physics.bh_seed_core_particles = 0\n", "bh_seed_core_particles"));
  CHUI_REQUIRE(rejects(seeded + "physics.bh_seed_core_retention = 0\n", "bh_seed_core_retention"));
  CHUI_REQUIRE(rejects(seeded + "physics.bh_seed_core_retention = 1.5\n", "bh_seed_core_retention"));
}

void testRadiationAdmission() {
  const std::string rt = k_base + "physics.rt_enabled = true\n";
  CHUI_REQUIRE(rejects(rt + "physics.rt_transport = vet\nphysics.rt_spectrum_upper_edge_ev = 100\n", "P1"));
  CHUI_REQUIRE(rejects(rt, "54.4"));  // ionizing3 needs an explicit upper edge
  // Order C5: photoionization is admitted, with a species-evolving backend and
  // cooling; not yet together with MHD.
  const std::string ionizing = rt + "physics.rt_spectrum_upper_edge_ev = 100\n";
  CHUI_REQUIRE(rejects(ionizing, "species-evolving thermochemistry"));
  const std::string grey = k_base +
      "physics.enable_cooling = false\n"
      "physics.rt_enabled = true\n"
      "physics.rt_spectral_profile = grey\n"
      "physics.rt_opacity_model = constant_reference\n"
      "physics.rt_constant_absorption_cm2_g = 0.4\n"
      "physics.rt_allow_reference_models = true\n"
      "physics.rt_boundary = outflow\n";
  const auto frozen = loadFrozenConfigFromString(grey, "grey_reference");
  CHUI_REQUIRE(frozen.config.physics.rt.enabled);
  CHUI_REQUIRE(frozen.normalized_text.find("rt_spectral_profile = grey") != std::string::npos);
  CHUI_REQUIRE(rejects(grey + "physics.rt_c_fraction = 1.5\n", "(0, 1]"));
}

}  // namespace

int main() {
  testDisabledDefaultsKeepNormalizedTextUnchanged();
  testInertKeysRejected();
  testReferenceEngineAdmittedAndRoundTrips();
  testReferenceEngineRefusals();
  testBlackHoleRankAdmission();
  testRadiationAdmission();
  return 0;
}
