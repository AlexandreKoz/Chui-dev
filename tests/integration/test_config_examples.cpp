#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/gravity/pm_solver.hpp"
#include "cosmosim/workflows/runtime_capabilities.hpp"

#include "../support/test_temp_workspace.hpp"

namespace {

void checkExample(const std::filesystem::path& path, cosmosim::core::SimulationMode expected_mode) {
  const auto frozen = cosmosim::core::loadFrozenConfigFromFile(path);
  assert(frozen.config.mode.mode == expected_mode);
  assert(!frozen.config.output.run_name.empty());
  assert(!frozen.provenance.config_hash_hex.empty());
  assert(frozen.config.numerics.treepm_pm_grid > 0);
  assert(frozen.config.numerics.treepm_pm_grid_nx > 0);
  assert(frozen.config.numerics.treepm_pm_grid_ny > 0);
  assert(frozen.config.numerics.treepm_pm_grid_nz > 0);
  assert(frozen.config.numerics.treepm_asmth_cells > 0.0);
  assert(frozen.config.numerics.treepm_rcut_cells > 0.0);
  assert(frozen.config.numerics.treepm_update_cadence_steps >= 1);
  assert(frozen.normalized_text.find("treepm_pm_grid_nx = ") != std::string::npos);
  assert(frozen.normalized_text.find("treepm_pm_grid = ") == std::string::npos);

  const auto workspace =
      cosmosim::test_support::TestTempWorkspace::createProcessLocal(
          "cosmosim_config_test_" + frozen.config.output.run_name);
  const std::filesystem::path run_dir = workspace.root();
  cosmosim::core::writeNormalizedConfigSnapshot(frozen, run_dir);
  assert(std::filesystem::exists(run_dir / "normalized_config.param.txt"));
}

void checkEveryStarFormingProfileSelectsModel(const std::filesystem::path& config_root) {
  for (const auto& entry : std::filesystem::recursive_directory_iterator(config_root)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".txt") continue;
    std::ifstream stream(entry.path());
    std::ostringstream content;
    content << stream.rdbuf();
    const std::string text = content.str();
    if (text.find("enable_star_formation = true") != std::string::npos) {
      assert(text.find("star_formation_model = ") != std::string::npos);
    }
  }
}

// The decks of the earlier CHUI-AREPO cosmological comparison runs: 10 h^-1 Mpc
// comoving boxes, h = 0.67742, one code length = 1 comoving Mpc. Their code
// lengths must stay bitwise what they were before configured lengths were
// converted explicitly.
void checkArepoComparisonDeck(const std::filesystem::path& path, double softening_kpc) {
  std::ifstream stream(path);
  std::ostringstream text;
  text << stream.rdbuf();
  std::string deck = text.str();
  const std::size_t threads = deck.find("omp_threads = ");
  assert(threads != std::string::npos);
  deck.replace(threads, deck.find('\n', threads) - threads, "omp_threads = 1");
  const auto config = cosmosim::core::loadFrozenConfigFromString(deck, path.filename().string()).config;
  assert(config.units.coordinate_frame == cosmosim::core::CoordinateFrame::kComoving);
  assert(config.cosmology.hubble_param == 0.67742);
  assert(config.mode.ic_bridge_source_length_unit_to_si == 3.0856775814913673e22);
  assert(config.mode.ic_bridge_length_hubble_exponent == -1.0);
  assert(config.mode.ic_bridge_length_scale_factor_exponent == 0.0);
  assert(config.mode.ic_bridge_mass_hubble_exponent == -1.0);
  assert(config.mode.ic_bridge_velocity_convention ==
         cosmosim::core::InitialConditionVelocityConvention::kGadgetArepoStoredPeculiar);
  for (const double length : cosmosim::core::boxSizeCode(config)) {
    assert(length == 14.761890702961235);
    assert(length * config.cosmology.hubble_param == 10.0);
  }
  assert(cosmosim::core::comovingKpcToCode(config, config.numerics.gravity_softening_kpc_comoving) ==
         config.numerics.gravity_softening_kpc_comoving * 1.0e-3);
  assert(std::abs(config.numerics.gravity_softening_kpc_comoving - softening_kpc) < 1.0e-12);
}

// A16, physics audit finding 3: shipped decks with gas must not fall back to the
// one-line legacy_cooling law.
void checkGasDecksUsePartTwoCooling(const std::filesystem::path& config_root) {
  const std::vector<std::string> decks = {
      "cosmo_cube.param.txt",
      "cosmo_cube/cube_effective_multiphase_tng_like_v01.param.txt",
      "isolated_galaxy/disk_effective_multiphase_tng_like_v01.param.txt",
      "zoom_in.param.txt",
      "zoom_in/zoom_adaptive_bound_jeans_v01.param.txt",
      "validation_phase3/phase3_zoom_validation.param.txt",
      "isolated_galaxy.param.txt",
      "isolated_cluster.param.txt",
      "minimal_cosmosim.param.txt",
      "adaptive_bound_jeans_isolated_galaxy.param.txt",
      "isolated_galaxy/disk_adaptive_bound_jeans_v01.param.txt",
      "isolated_galaxy/metals_scalar_diffusion_n064_v01.param.txt",
      "isolated_galaxy/metals_scalar_no_diffusion_n064_v01.param.txt",
      "rt_bh_agn/isolated_cluster_reference_bh_agn.param.txt"};
  bool all_moved = true;
  for (const std::string& deck : decks) {
    const auto config = cosmosim::core::loadFrozenConfigFromFile(config_root / deck).config;
    if (!config.physics.enable_cooling ||
        config.physics.thermochemistry_backend !=
            cosmosim::core::ThermochemistryBackendMode::kEquilibriumPrimordial) {
      std::fprintf(stderr, "deck does not use equilibrium_primordial cooling: %s\n", deck.c_str());
      all_moved = false;
    }
  }
  if (!all_moved) std::abort();

  // The moved cosmological decks shield dense gas from the UV background, as the
  // final decks do (owner's choice).
  for (const char* deck : {"cosmo_cube.param.txt", "cosmo_cube/cube_effective_multiphase_tng_like_v01.param.txt",
                           "zoom_in.param.txt", "zoom_in/zoom_adaptive_bound_jeans_v01.param.txt",
                           "validation_phase3/phase3_zoom_validation.param.txt", "minimal_cosmosim.param.txt"}) {
    const auto config = cosmosim::core::loadFrozenConfigFromFile(config_root / deck).config;
    if (config.physics.self_shielding_model != cosmosim::core::SelfShieldingModel::kRahmati13Like) {
      std::fprintf(stderr, "deck does not use rahmati13_like self-shielding: %s\n", deck);
      std::abort();
    }
  }

  // The default stays legacy_cooling and says so when a run would use it.
  const auto warned = [&](const std::string& deck) {
    for (const std::string& note :
         cosmosim::core::loadFrozenConfigFromFile(config_root / deck).provenance.deprecation_warnings) {
      if (note.find("legacy_cooling") != std::string::npos) return true;
    }
    return false;
  };
  if (!warned("legacy/star_formation_legacy_threshold_v01.param.txt") || warned("isolated_galaxy.param.txt")) {
    std::fprintf(stderr, "legacy_cooling warning is missing or raised for a moved deck\n");
    std::abort();
  }
}

// The shipped RMHD and RT/BH/AGN decks must pass typed config load and runtime
// capability admission. This does not run them: the RMHD decks still need 3D
// initial conditions and a magnetic seed (see each deck header).
void checkAdmittedDeck(const std::filesystem::path& path) {
  const auto frozen = cosmosim::core::loadFrozenConfigFromFile(path);
  // A build without a TreePM backend refuses every TreePM deck here.
  if (!cosmosim::gravity::treePmSupportedByBuild()) return;
  const auto report = cosmosim::workflows::buildRuntimeCapabilityReport(frozen.config);
  try {
    cosmosim::workflows::validateRequestedRuntimeCapabilities(frozen.config, report);
  } catch (const std::invalid_argument& error) {
    // MHD restart and output need HDF5; only that build refusal is accepted.
    const bool missing_hdf5 =
        std::string(error.what()).find("MHD requires an HDF5-enabled build") != std::string::npos;
    assert(missing_hdf5);
    (void)missing_hdf5;
  }
}

void checkRmhdAndRtBhAgnDecks(const std::filesystem::path& config_root) {
  checkAdmittedDeck(config_root / "rmhd/grey_rmhd_reference.param.txt");
  checkAdmittedDeck(config_root / "rmhd/grey_rmhd_rsla_reference.param.txt");
  checkAdmittedDeck(config_root / "rmhd/isolated_cluster_agn_rmhd_proposed.param.txt");
  checkAdmittedDeck(config_root / "rt_bh_agn/grey_rhd_reference_rt.param.txt");
  checkAdmittedDeck(config_root / "rt_bh_agn/isolated_cluster_reference_bh_agn.param.txt");
  // The zoom deck is a template: its initial conditions are not in the
  // repository, so their unit and frame convention is not declared.
  bool refused_for_ic_convention = false;
  try {
    (void)cosmosim::core::loadFrozenConfigFromFile(
        config_root / "rmhd/cosmological_zoom_grey_rmhd_proposed.param.txt");
  } catch (const cosmosim::core::ConfigError& error) {
    refused_for_ic_convention =
        std::string(error.what()).find("mode.ic_convention is required") != std::string::npos;
  }
  assert(refused_for_ic_convention);
  (void)refused_for_ic_convention;
}

}  // namespace

// The cosmological gas decks start with cold, fast-moving gas, whose thermal
// energy the total-energy update alone cannot resolve (owner's choice of eta).
// The MHD deck is excluded: MHD requires dual energy off.
void checkCosmologicalGasDecksUseDualEnergy(const std::filesystem::path& config_root) {
  for (const char* name : {"cosmo_cube", "cosmo_cube/cube_effective_multiphase_tng_like_v01",
                           "chui_part2/cosmo_cube_part2", "chui_part3/cosmo_cube_part3",
                           "chui_final/cosmo_cube_final", "chui_final/cosmo_cube_wss09_experimental_final",
                           "cosmo_cube/cube_run0_v01"}) {
    const auto frozen =
        cosmosim::core::loadFrozenConfigFromFile(config_root / (std::string(name) + ".param.txt"));
    assert(frozen.config.numerics.hydro_dual_energy ==
           cosmosim::core::HydroDualEnergyConfigMode::kThermalFraction);
    assert(frozen.config.numerics.hydro_dual_energy_eta == 1.0e-2);
  }
}

// RUN 0 refines by cell mass (owner's choice): 8 times the mean starting gas cell
// mass of its 64^3 grid, with the Jeans rule off.
void checkRun0RefinesByCellMass(const std::filesystem::path& config_root) {
  const auto config =
      cosmosim::core::loadFrozenConfigFromFile(config_root / "cosmo_cube/cube_run0_v01.param.txt").config;
  const double h = config.cosmology.hubble_param;
  const double box = config.cosmology.box_size_x_mpc_comoving;
  // Critical density 2.77537e11 h^2 Msun/Mpc^3.
  const double mean_cell_mass =
      2.77537e11 * h * h * config.cosmology.omega_baryon * box * box * box / (64.0 * 64.0 * 64.0);
  assert(config.numerics.amr_refine_jeans_cells == 0.0);
  assert(std::abs(config.numerics.amr_refine_cell_mass_code / (8.0 * mean_cell_mass) - 1.0) < 1.0e-3);
  (void)mean_cell_mass;
}

// RUN 1 loads with ideal MHD and the effective multiphase ISM (order B13); the
// same deck with non-ideal MHD is still refused. Its black-hole seed values are
// the owner's h^-1 figures converted to Msun.
void checkRun1DeckAdmitsMhdEffectiveIsm(const std::filesystem::path& config_root) {
  const std::filesystem::path deck = config_root / "cosmo_cube/cube_run1_v01.param.txt";
  std::ifstream input(deck);
  std::stringstream text;
  text << input.rdbuf();
  assert(text.str().find("bh_seed_halo_mass_threshold_code = 7.38552437e10") != std::string::npos);
  assert(text.str().find("bh_seed_mass_code = 1.18168390e6") != std::string::npos);
  assert(std::abs(7.38552437e10 * 0.677 / 5.0e10 - 1.0) < 1.0e-6);
  assert(std::abs(1.18168390e6 * 0.677 / 8.0e5 - 1.0) < 1.0e-6);
  const auto config = cosmosim::core::loadFrozenConfigFromFile(deck).config;
  assert(config.mhd.enabled && !config.mhd.nonideal.enabled);
  (void)config;
  std::string nonideal = text.str();
  const std::string ideal_profile = "reference_profile = mhd_ref_ideal_v01";
  const std::size_t at = nonideal.find(ideal_profile);
  assert(at != std::string::npos);
  nonideal.replace(at, ideal_profile.size(), "reference_profile = mhd_ref_nonideal_v01");
  nonideal += "\n[mhd_nonideal]\nenabled = true\nohmic_enabled = true\ncoefficient_provider = constant\n"
              "eta_ohmic_phys_cgs = 1.0\n";
  bool refused_for_mhd_eos = false;
  try {
    (void)cosmosim::core::loadFrozenConfigFromString(nonideal, "run1_nonideal");
  } catch (const cosmosim::core::ConfigError& error) {
    refused_for_mhd_eos = std::string(error.what()).find("effective multiphase ISM") != std::string::npos;
  }
  assert(refused_for_mhd_eos);
  (void)refused_for_mhd_eos;
}

// Gas at z = 24 is near 12 K, so these decks must not floor it at the default
// 100 K (owner's choice of 1 K).
void checkNewerCosmologicalDecksKeepColdGas(const std::filesystem::path& config_root) {
  for (const char* name : {"chui_part2/cosmo_cube_part2", "chui_part3/cosmo_cube_part3",
                           "chui_final/cosmo_cube_final", "chui_final/cosmo_cube_wss09_experimental_final",
                           "cosmo_cube/cube_run0_v01"}) {
    const auto frozen =
        cosmosim::core::loadFrozenConfigFromFile(config_root / (std::string(name) + ".param.txt"));
    assert(frozen.config.physics.temperature_floor_k == 1.0);
  }
}

int main() {
  checkRun1DeckAdmitsMhdEffectiveIsm(std::filesystem::path(COSMOSIM_SOURCE_DIR) / "configs");
  checkRun0RefinesByCellMass(std::filesystem::path(COSMOSIM_SOURCE_DIR) / "configs");
  checkNewerCosmologicalDecksKeepColdGas(std::filesystem::path(COSMOSIM_SOURCE_DIR) / "configs");
  const std::filesystem::path source_dir = COSMOSIM_SOURCE_DIR;
  checkCosmologicalGasDecksUseDualEnergy(source_dir / "configs");
  checkArepoComparisonDeck(source_dir / "configs/chui_firstlight_32_smoke.param.txt", 15.0);
  checkArepoComparisonDeck(source_dir / "configs/treepm_evolved_snapshot_fast.param.txt", 15.0);
  checkArepoComparisonDeck(
      source_dir / "configs/performance/dmo_128_pm256_performance_unqualified.param.txt", 3.0);
  checkEveryStarFormingProfileSelectsModel(source_dir / "configs");
  checkGasDecksUsePartTwoCooling(source_dir / "configs");
  checkRmhdAndRtBhAgnDecks(source_dir / "configs");
  checkExample(source_dir / "configs/cosmo_cube.param.txt", cosmosim::core::SimulationMode::kCosmoCube);
#ifdef _OPENMP
  checkExample(
      source_dir / "configs/chui_firstlight_32_smoke.param.txt",
      cosmosim::core::SimulationMode::kCosmoCube);
  const auto firstlight = cosmosim::core::loadFrozenConfigFromFile(
      source_dir / "configs/chui_firstlight_32_smoke.param.txt");
#else
  {
    // A non-OpenMP build must fail closed on the example's four-thread team
    // request, exactly as core config documents.
    bool thread_team_rejected = false;
    try {
      (void)cosmosim::core::loadFrozenConfigFromFile(
          source_dir / "configs/chui_firstlight_32_smoke.param.txt");
    } catch (const cosmosim::core::ConfigError& error) {
      thread_team_rejected =
          std::string(error.what()).find(
              "parallel.omp_threads > 1 requires a binary built with OpenMP support") !=
          std::string::npos;
    }
    assert(thread_team_rejected);
  }
  // Reload with a serial team size so every remaining firstlight invariant is
  // still exercised on a non-OpenMP build.
  const auto firstlight = cosmosim::core::loadFrozenConfigFromString(
      [&] {
        std::ifstream firstlight_stream(
            source_dir / "configs/chui_firstlight_32_smoke.param.txt");
        std::ostringstream firstlight_text;
        firstlight_text << firstlight_stream.rdbuf();
        std::string serial_team_text = firstlight_text.str();
        const std::size_t team_position = serial_team_text.find("omp_threads = 4");
        assert(team_position != std::string::npos);
        serial_team_text.replace(team_position, std::string("omp_threads = 4").size(),
                                 "omp_threads = 1");
        return serial_team_text;
      }(),
      "chui_firstlight_32_smoke");
#endif
  const auto firstlight_reparsed = cosmosim::core::loadFrozenConfigFromString(
      firstlight.normalized_text, "chui_firstlight_32_smoke_normalized");
  assert(firstlight_reparsed.normalized_text == firstlight.normalized_text);
  assert(firstlight_reparsed.provenance.config_hash_hex ==
         firstlight.provenance.config_hash_hex);
  assert(firstlight.config.mode.ic_bridge_source_length_unit_to_si ==
         3.0856775814913673e22);
  assert(firstlight.config.cosmology.box_size_x_mpc_comoving ==
         14.761890702961235);
  assert(firstlight.config.cosmology.box_size_x_mpc_comoving *
             firstlight.config.cosmology.hubble_param ==
         10.0);
  assert(firstlight.config.numerics.a_begin == 0.04);
  assert(firstlight.config.numerics.a_end == 0.041);
  checkExample(source_dir / "configs/zoom_in.param.txt", cosmosim::core::SimulationMode::kZoomIn);
  assert(cosmosim::core::loadFrozenConfigFromFile(source_dir / "configs/zoom_in.param.txt").config.physics.star_formation_model == cosmosim::core::StarFormationModelKind::kAdaptiveBoundJeans);
  assert(cosmosim::core::loadFrozenConfigFromFile(source_dir / "configs/cosmo_cube.param.txt").config.physics.star_formation_model == cosmosim::core::StarFormationModelKind::kEffectiveMultiphaseTngLike);
  checkExample(source_dir / "configs/isolated_galaxy.param.txt", cosmosim::core::SimulationMode::kIsolatedGalaxy);
  checkExample(source_dir / "configs/isolated_cluster.param.txt", cosmosim::core::SimulationMode::kIsolatedCluster);
  checkExample(
      source_dir / "configs/release/release_smoke_cosmo_cube.param.txt",
      cosmosim::core::SimulationMode::kCosmoCube);
  checkExample(
      source_dir / "configs/release/release_smoke_zoom_in.param.txt",
      cosmosim::core::SimulationMode::kZoomIn);
  checkExample(
      source_dir / "configs/release/release_smoke_isolated_galaxy.param.txt",
      cosmosim::core::SimulationMode::kIsolatedGalaxy);
  {
    // Measured fast TreePM continuation deck (docs/tree_pm_coupling.md).
    const auto fast = cosmosim::core::loadFrozenConfigFromFile(
        source_dir / "configs/treepm_evolved_snapshot_fast.param.txt");
    const auto& n = fast.config.numerics;
    assert(n.treepm_pm_grid_nx == 128 && n.treepm_pm_grid_ny == 128 && n.treepm_pm_grid_nz == 128);
    assert(n.treepm_adaptive_acceptance_enabled);
    assert(n.treepm_adaptive_error_estimator == cosmosim::core::TreePmAdaptiveErrorEstimator::kRelativeMonopole);
    assert(n.treepm_cutoff_node_policy == cosmosim::core::TreePmCutoffNodePolicy::kComDistance);
    assert(n.treepm_tree_relative_force_tolerance == 0.0025);
    assert(n.treepm_adaptive_maximum_opening_angle == 1.0);
    assert(n.hierarchical_max_rung == 0);
    assert(n.treepm_group_walk_enabled);
    assert(!n.treepm_leaf_simd_enabled && !n.treepm_full_residual_lookup_enabled);
    (void)n;
  }
  {
    // Unqualified DMO performance profile (docs/tree_pm_coupling.md). Every
    // performance choice is explicit in the deck, never a changed default.
    const auto perf = cosmosim::core::loadFrozenConfigFromFile(
        source_dir / "configs/performance/dmo_128_pm256_performance_unqualified.param.txt");
    const auto& n = perf.config.numerics;
    assert(n.treepm_pm_grid_nx == 256 && n.treepm_pm_grid_ny == 256 && n.treepm_pm_grid_nz == 256);
    assert(n.treepm_group_walk_enabled && n.treepm_group_walk_target_size == 32);
    assert(n.treepm_tree_max_leaf_size == 8);
    assert(n.treepm_tree_relative_force_tolerance == 0.0025);
    assert(n.gravity_timestep_eta == 0.2);
    assert(!perf.config.parallel.decomposition_spatial_work_enabled);
    assert(perf.config.analysis.run_health_interval_steps == 8);
    assert(perf.config.output.restart_interval_steps == 1024);
    assert(perf.config.output.snapshot_verification ==
           cosmosim::core::SnapshotVerificationPolicy::kStructural);
    (void)n;
  }
  return 0;
}
