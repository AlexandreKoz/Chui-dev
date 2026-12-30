// CHUI-EXT-PHYS-REF-v1 gates V00/VI (I02): the example decks of
// configs/extended_physics load, normalize and round-trip; disabled sections
// emit no text; every refused capability names its missing edge; inert keys
// are rejected. NOT RUN in pass 01 (source-only campaign).
#include "../support/test_require.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "cosmosim/core/config.hpp"

namespace c = cosmosim::core;

namespace {

const std::filesystem::path k_decks = std::filesystem::path(COSMOSIM_SOURCE_DIR) / "configs" / "extended_physics";

std::string readFile(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

bool rejects(const std::string& text, const std::string& needle) {
  try {
    (void)c::loadFrozenConfigFromString(text, "ext_phys_case");
  } catch (const c::ConfigError& error) {
    return std::string(error.what()).find(needle) != std::string::npos;
  }
  return false;
}

// EXT-I02-T01: decks admitted (the linear-response deck is admitted at config
// level; its tables are verified when the gravity runtime is built).
void testDecks() {
  for (const char* name : {"neutrino_background_dmo.param.txt", "neutrino_linear_response_dmo.param.txt",
                           "isolated_galaxy_hi_cube_rime.param.txt"}) {
    const auto frozen = c::loadFrozenConfigFromFile(k_decks / name);
    const auto again = c::loadFrozenConfigFromString(frozen.normalized_text, "round_trip");
    CHUI_REQUIRE(again.normalized_text == frozen.normalized_text);
  }
  const auto hi = c::loadFrozenConfigFromFile(k_decks / "isolated_galaxy_hi_cube_rime.param.txt");
  CHUI_REQUIRE(hi.config.extended.observables.hi_cube && hi.config.extended.instruments.enabled);
  CHUI_REQUIRE(hi.normalized_text.find("[instruments]") != std::string::npos);
}

// D3: the grey cosmic ray keys have no default and are checked before the
// runtime refusal (mhd.enabled is the first thing validation asks for).
void testGreyCosmicRayKeys(const std::string& base) {
  const std::vector<std::pair<std::string, std::string>> keys = {
      {"kappa_parallel_cm2_s", "3e28"},      {"kappa_perpendicular_cm2_s", "3e26"},
      {"weak_field_threshold_gauss", "1e-9"}, {"supernova_energy_fraction", "0.1"},
      {"agn_thermal_energy_fraction", "0"},   {"losses", "none"}};
  const auto deck = [&](const std::string& skip, const std::string& extra) {
    std::string text = base + "cosmic_rays.model = grey\n" + extra;
    for (const auto& [key, value] : keys) {
      if (key != skip) text += "cosmic_rays." + key + " = " + value + "\n";
    }
    return text;
  };
  CHUI_REQUIRE(rejects(deck("", ""), "mhd.enabled=true"));  // complete key set
  for (const auto& [key, value] : keys) {
    CHUI_REQUIRE(rejects(deck(key, ""), "needs cosmic_rays." + key));
    CHUI_REQUIRE(rejects(base + "cosmic_rays." + key + " = " + value + "\n", "would have no effect"));
  }
  CHUI_REQUIRE(rejects(deck("kappa_parallel_cm2_s", "cosmic_rays.kappa_parallel_cm2_s = -1\n"), "must be >= 0"));
  CHUI_REQUIRE(rejects(deck("weak_field_threshold_gauss", "cosmic_rays.weak_field_threshold_gauss = 0\n"), "must be > 0"));
  CHUI_REQUIRE(rejects(deck("supernova_energy_fraction", "cosmic_rays.supernova_energy_fraction = 1.5\n"), "[0, 1]"));
  CHUI_REQUIRE(rejects(deck("", "cosmic_rays.streaming = true\n"), "needs cosmic_rays.streaming_length_cm"));
  CHUI_REQUIRE(rejects(deck("", "cosmic_rays.streaming_length_cm = 1e18\n"), "would have no effect"));
  CHUI_REQUIRE(rejects(deck("losses", "cosmic_rays.losses = table\n"), "needs cosmic_rays.loss_table_path"));
  CHUI_REQUIRE(rejects(deck("", "cosmic_rays.loss_table_path = x\n"), "would have no effect"));
}

// EXT-I02-T02 / V00: disabled sections and refusals.
void testRefusals() {
  const std::string base = "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n";
  const auto legacy = c::loadFrozenConfigFromString(base, "legacy");
  for (const char* section : {"[neutrinos]", "[cosmic_rays]", "[observables]", "[instruments]"}) {
    CHUI_REQUIRE(legacy.normalized_text.find(section) == std::string::npos);
  }
  CHUI_REQUIRE(rejects(base + "observables.forest_pixels = 64\n", "would have no effect"));
  CHUI_REQUIRE(rejects(base + "instruments.sefd_jy = 10\n", "would have no effect"));
  CHUI_REQUIRE(rejects(base + "cosmic_rays.model = spectral\n", "mhd.enabled=true"));
  testGreyCosmicRayKeys(base);
  CHUI_REQUIRE(rejects(base + "observables.enabled = true\nobservables.interval_steps = 1\n"
                              "observables.sightlines_per_side = 4\nobservables.sz_maps = true\n", "legacy cooling"));
  // Part 2 base (species lanes) from the repository deck.
  const std::string obs = readFile(std::filesystem::path(COSMOSIM_SOURCE_DIR) / "configs" / "chui_part2" /
                                   "isolated_galaxy_part2.param.txt") +
                          "\nobservables.enabled = true\nobservables.interval_steps = 1\nobservables.sightlines_per_side = 4\n";
  CHUI_REQUIRE(rejects(obs, "at least one product"));
  // D1: distributed leaf rays admit several ranks.
  std::string ranks = obs + "observables.sz_maps = true\n";
  const std::string one_rank = "mpi_ranks_expected = 1\n";
  ranks.replace(ranks.find(one_rank), one_rank.size(), "mpi_ranks_expected = 4\n");
  (void)c::loadFrozenConfigFromString(ranks, "distributed_observables");
  CHUI_REQUIRE(rejects(obs + "observables.lyman_alpha_forest = true\nobservables.forest_pixels = 64\n", "cosmological"));
  CHUI_REQUIRE(rejects(obs + "observables.hi_cube = true\nobservables.hi_channels = 8\n"
                             "observables.hi_velocity_half_width_km_s = 100\ninstruments.enabled = true\n"
                             "instruments.backend = accelerated\n", "FAIL_CLOSED"));
  // Corrective pass 04 (A01-02): explicit output-size policy refuses an
  // epoch larger than observables.max_product_mib before any run-time work.
  std::string big = obs;
  big.replace(big.find("observables.sightlines_per_side = 4\n"), std::string("observables.sightlines_per_side = 4\n").size(),
              "observables.sightlines_per_side = 4096\n");
  CHUI_REQUIRE(rejects(big + "observables.hi_cube = true\nobservables.hi_channels = 65536\n"
                             "observables.hi_velocity_half_width_km_s = 100\n",
                       "max_product_mib"));
  // A17 (owner's choice, 2026-12-29): neutrino PM response with the focused
  // zoom correction is admitted; the neutrino term stays on the global mesh.
  std::string focused = readFile(k_decks / "neutrino_linear_response_dmo.param.txt");
  focused.replace(focused.find("mode = cosmo_cube"), std::string("mode = cosmo_cube").size(),
                  "mode = zoom_in\nzoom_high_res_region = true\nzoom_region_file = zoom_region.dat\nzoom_region_radius = 1.0\n"
                  "zoom_long_range_strategy = global_coarse_plus_focused_highres_correction\n"
                  "zoom_focused_pm_grid_nx = 16\nzoom_focused_pm_grid_ny = 16\nzoom_focused_pm_grid_nz = 16");
  CHUI_REQUIRE(c::loadFrozenConfigFromString(focused, "zoom_neutrinos").config.mode.zoom_long_range_strategy ==
               c::ZoomLongRangeStrategy::kGlobalCoarsePlusFocusedHighResCorrection);
}

// A9 (EXP-N04): neutrino particle and delta-f methods are admitted from a deck,
// round-trip, and state their step limit explicitly.
void testNeutrinoParticleAdmission() {
  // Neutrinos come from the IC file, so the deck names one (not opened here).
  std::string deck = readFile(k_decks / "neutrino_background_dmo.param.txt");
  const std::string mode = "mode = cosmo_cube";
  deck.replace(deck.find(mode), mode.size(), mode + "\nic_file = neutrinos.hdf5\nic_convention = chui_canonical_v1");
  // Anchored at a line start: the deck header comment also names the method.
  const std::string background = "\nmethod = background_only";
  for (const std::string method : {"particles", "delta_f"}) {
    std::string text = deck;
    text.replace(text.find(background), background.size(),
                 "\nmethod = " + method + "\nparticle_max_drift_cells = 0.5");
    const auto frozen = c::loadFrozenConfigFromString(text, "particle_" + method);
    CHUI_REQUIRE(frozen.normalized_text.find("method = " + method) != std::string::npos);
    CHUI_REQUIRE(c::loadFrozenConfigFromString(frozen.normalized_text, "round_trip").normalized_text ==
                 frozen.normalized_text);
    // No default step limit, and no hierarchical stepping yet.
    std::string unlimited = deck;
    unlimited.replace(unlimited.find(background), background.size(), "\nmethod = " + method);
    CHUI_REQUIRE(rejects(unlimited, "particle_max_drift_cells"));
    std::string hierarchical = text;
    hierarchical.replace(hierarchical.find("a_end = 1.0"), 11U, "a_end = 1.0\nhierarchical_max_rung = 2");
    CHUI_REQUIRE(rejects(hierarchical, "hierarchical"));
  }
}

}  // namespace

int main() {
  testNeutrinoParticleAdmission();
  testDecks();
  testRefusals();
  return 0;
}
