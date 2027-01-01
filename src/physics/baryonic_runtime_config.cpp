#include "cosmosim/physics/baryonic_runtime_config.hpp"

#include <cmath>
#include <stdexcept>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::physics {

ThermochemistryBackend thermochemistryBackendFromConfig(const core::PhysicsConfig& physics) {
  switch (physics.thermochemistry_backend) {
    case core::ThermochemistryBackendMode::kLegacyCooling: return ThermochemistryBackend::kLegacyCooling;
    case core::ThermochemistryBackendMode::kAnalyticReference: return ThermochemistryBackend::kAnalyticReference;
    case core::ThermochemistryBackendMode::kEquilibriumPrimordial: return ThermochemistryBackend::kEquilibriumPrimordial;
    case core::ThermochemistryBackendMode::kFixedHybrid: return ThermochemistryBackend::kFixedHybrid;
    case core::ThermochemistryBackendMode::kFixedDetailed: return ThermochemistryBackend::kFixedDetailed;
  }
  throw std::invalid_argument("unhandled thermochemistry backend");
}

bool part2ThermochemistrySelected(const core::PhysicsConfig& physics) {
  return physics.thermochemistry_backend != core::ThermochemistryBackendMode::kLegacyCooling;
}

CompositionLayoutRequest compositionLayoutRequestFromConfig(const core::PhysicsConfig& physics) {
  CompositionLayoutRequest request;
  switch (physics.thermochemistry_backend) {
    case core::ThermochemistryBackendMode::kFixedHybrid:
      request.network = CompositionNetworkKind::kHybridLight;
      break;
    case core::ThermochemistryBackendMode::kFixedDetailed:
      request.network = CompositionNetworkKind::kDetailedCarbonOxygen;
      break;
    default:
      request.network = CompositionNetworkKind::kElementsOnly;
      break;
  }
  request.dust = physics.dust_model == core::DustModelConfig::kTwoReservoirV1
      ? CompositionDustKind::kTwoReservoirV1
      : CompositionDustKind::kNone;
  request.sgs_energy = physics.sgs_turbulence_model == core::SgsTurbulenceModelConfig::kBudgetedV1;
  request.jet_tracer = physics.agn.jet_tracer;
  request.adaptive_sparse_detailed =
      physics.chemistry_adaptive_selection == core::ChemistryAdaptiveSelectionConfig::kLocalV1;
  request.metal_ion_element_mask =
      MetalIonElementSet::parse(physics.chemistry_metal_ion_elements).mask();
  return request;
}

PrimordialCompositionPolicy primordialPolicyFromConfig(const core::PhysicsConfig& physics) {
  return PrimordialCompositionPolicy{.helium_mass_fraction = physics.chemistry_primordial_helium_mass_fraction};
}

bool cosmologicalThermochemistry(const core::SimulationConfig& config) noexcept {
  return config.mode.mode == core::SimulationMode::kCosmoCube ||
      config.mode.mode == core::SimulationMode::kZoomIn;
}

double initialElectronsPerHydrogen(const core::SimulationConfig& config) {
  if (!cosmologicalThermochemistry(config)) return 0.0;
  const core::CosmologyConfig& c = config.cosmology;
  const double x_e = 1.2e-5 * std::sqrt(c.omega_matter) / (c.hubble_param * c.omega_baryon);
  if (!(x_e >= 0.0) || x_e > 1.0) {
    throw std::invalid_argument(
        "the residual electron fraction of a cosmological start needs cosmology.omega_matter, "
        "cosmology.hubble_param and cosmology.omega_baryon that give 0 <= x_e <= 1");
  }
  return x_e;
}

namespace {
GasCompositionInitialization prepareComposition(
    const core::SimulationState& state, const core::PhysicsConfig& physics,
    const core::SimulationConfig* cosmology_config, core::MemoryGovernor* governor) {
  GasCompositionInitialization result;
  if (!part2ThermochemistrySelected(physics)) {
    if (state.gas_composition.enabled()) {
      throw std::runtime_error(
          "state carries a CHUI gas composition sidecar but the configuration selects legacy_cooling; "
          "resuming element-resolved state with element tracking disabled would discard it");
    }
    return result;
  }
  const CompositionLayout layout = CompositionLayout::make(compositionLayoutRequestFromConfig(physics));
  if (state.gas_composition.enabled()) {
    if (!(state.gas_composition.descriptor() == layout.descriptor()) ||
        state.gas_composition.sparseStorageEnabled() != layout.sparseDetailedStorage()) {
      throw std::runtime_error(
          "state already carries composition layout '" + state.gas_composition.descriptor().layout_name +
          "' but '" + layout.descriptor().layout_name +
          "' or a different adaptive storage policy was requested; an explicit, versioned conversion "
          "is required");
    }
    return result;
  }
  auto built = buildRestoredGasComposition(state, layout, governor);
  if (!built.has_value()) {
    PrimordialCompositionPolicy policy = primordialPolicyFromConfig(physics);
    // Only the network layouts store H+; others need no cosmology here.
    if (cosmology_config != nullptr && layout.descriptor().species_lane_count > 0U) {
      policy.electrons_per_hydrogen = initialElectronsPerHydrogen(*cosmology_config);
    }
    built = buildInitialGasComposition(state, layout, policy, governor);
    result.initialized = true;
  }
  result.required = true;
  result.sidecar = std::move(built->sidecar);
  result.persistent = std::move(built->lease);
  return result;
}
}  // namespace

GasCompositionInitialization prepareGasCompositionInitialization(
    const core::SimulationState& state, const core::PhysicsConfig& physics, core::MemoryGovernor* governor) {
  return prepareComposition(state, physics, nullptr, governor);
}

GasCompositionInitialization prepareGasCompositionInitialization(
    const core::SimulationState& state, const core::SimulationConfig& config, core::MemoryGovernor* governor) {
  return prepareComposition(state, config.physics, &config, governor);
}

void publishGasCompositionInitialization(core::SimulationState& state, GasCompositionInitialization&& prepared,
                                         core::MemoryGovernor* governor) {
  if (!prepared.required) return;
  state.gas_composition = std::move(prepared.sidecar);
  if (governor != nullptr && prepared.persistent.valid()) {
    prepared.persistent.reconcileBaselineOwnedAndRelease(core::checkedMemoryBytesAdd(
        governor->snapshot().baseline_owned_bytes, state.gas_composition.ownedCapacityBytes(),
        "gas composition baseline"));
  }
  prepared.required = false;
}

bool ensureGasCompositionInitialized(core::SimulationState& state, const core::PhysicsConfig& physics,
                                     core::MemoryGovernor* governor) {
  GasCompositionInitialization prepared = prepareGasCompositionInitialization(state, physics, governor);
  const bool initialized = prepared.initialized;
  publishGasCompositionInitialization(state, std::move(prepared), governor);
  return initialized;
}

bool ensureGasCompositionInitialized(core::SimulationState& state, const core::SimulationConfig& config,
                                     core::MemoryGovernor* governor) {
  GasCompositionInitialization prepared = prepareGasCompositionInitialization(state, config, governor);
  const bool initialized = prepared.initialized;
  publishGasCompositionInitialization(state, std::move(prepared), governor);
  return initialized;
}

BaryonicDataProducts loadBaryonicDataProducts(const core::PhysicsConfig& physics) {
  BaryonicDataProducts data;
  if (physics.uv_background_model == core::UvBackgroundModel::kTreecoolTable) {
    data.uv_background = std::make_shared<const UvBackgroundTable>(
        UvBackgroundTable::loadTreecool(physics.uv_background_table_path, physics.uv_background_table_sha256));
  }
  if (physics.metal_cooling_mode == core::MetalCoolingModeConfig::kElementTable ||
      physics.metal_cooling_mode == core::MetalCoolingModeConfig::kElementTableAndFineStructure) {
    data.metal_cooling_table = std::make_shared<const MetalCoolingTable>(
        MetalCoolingTable::loadFromFile(physics.metal_cooling_table_path, physics.metal_cooling_table_sha256));
    // Throws on a refused UVB mismatch (Part 2.5 policy).
    data.uv_background_compatibility = data.metal_cooling_table->checkUvBackgroundCompatibility(
        data.uv_background != nullptr ? data.uv_background->provenance().sha256_hex : std::string(),
        physics.metal_cooling_accept_uv_background_mismatch);
  }
  const MetalIonElementSet ion_elements = MetalIonElementSet::parse(physics.chemistry_metal_ion_elements);
  if (!ion_elements.empty()) {
    const std::string actual_sha256 = sha256FileHex(physics.metal_ion_rate_table_path);
    if (actual_sha256 != physics.metal_ion_rate_table_sha256) {
      throw std::runtime_error(
          "metal-ion rate table '" + physics.metal_ion_rate_table_path + "' has SHA-256 " + actual_sha256 +
          " but physics.metal_ion_rate_table_sha256 = " + physics.metal_ion_rate_table_sha256);
    }
    data.metal_ion_rate_table = std::make_shared<const MetalIonRateTable>(
        MetalIonRateTable::loadFromFile(physics.metal_ion_rate_table_path, ion_elements));
  }
  return data;
}

ThermochemistryOperatorConfig makeThermochemistryOperatorConfig(
    const core::SimulationConfig& config, const core::UnitSystem& units, const BaryonicDataProducts& data) {
  const core::PhysicsConfig& p = config.physics;
  ThermochemistryOperatorConfig op;
  ThermochemistryConfig& s = op.solver;
  s.backend = thermochemistryBackendFromConfig(p);
  s.relative_tolerance = p.thermochemistry_relative_tolerance;
  s.abundance_absolute_tolerance = p.thermochemistry_abundance_absolute_tolerance;
  s.max_substeps = p.thermochemistry_max_substeps;
  s.max_newton_iterations = p.thermochemistry_max_newton_iterations;
  s.temperature_floor_k = p.temperature_floor_k;
  s.analytic_relaxation_time_s = p.thermochemistry_analytic_relaxation_time_years * k_seconds_per_year;
  s.analytic_equilibrium_temperature_k = p.thermochemistry_analytic_equilibrium_temperature_k;
  s.uv_background = data.uv_background.get();
  s.self_shielding = p.self_shielding_model != core::SelfShieldingModel::kNone;
  s.isrf_g0_habing = p.isrf_g0_habing;
  s.shielding_length_max_cm = p.chemistry_shielding_length_max_pc * 3.0856775814913673e18;
  switch (p.metal_cooling_mode) {
    case core::MetalCoolingModeConfig::kNone: s.metal_mode = MetalCoolingMode::kNone; break;
    case core::MetalCoolingModeConfig::kFineStructureCold: s.metal_mode = MetalCoolingMode::kFineStructureCold; break;
    case core::MetalCoolingModeConfig::kElementTable: s.metal_mode = MetalCoolingMode::kElementTable; break;
    case core::MetalCoolingModeConfig::kElementTableAndFineStructure:
      s.metal_mode = MetalCoolingMode::kElementTableAndFineStructure;
      break;
  }
  s.metal_table = data.metal_cooling_table.get();
  s.metal_table_range = p.metal_cooling_table_range == core::MetalCoolingTableRangeConfig::kReject
      ? MetalTableRangePolicy::kReject
      : MetalTableRangePolicy::kClampDensityAndRedshift;
  s.fine_structure_switch_temperature_k = p.metal_cooling_switch_temperature_k;
  s.metal_ion_table = data.metal_ion_rate_table.get();
  s.metal_ion_elements = MetalIonElementSet::parse(p.chemistry_metal_ion_elements);
  s.allow_unqualified_rates = p.thermochemistry_allow_unqualified_rates;
  s.cosmological = cosmologicalThermochemistry(config);
  // Order C5: with transported ionizing radiation the joint radiation solve
  // owns atomic H/He (UV background included).
  s.h_he_owned_by_radiation =
      p.rt.enabled && p.rt.opacity_model == core::RtOpacityModelConfig::kPhotoionization;
  // S01: a declared CMB background is the single temperature authority.
  if (config.cosmology.radiation_species.enabled) s.t_cmb0_k = config.cosmology.radiation_species.t_cmb0_k;
  op.units.velocity_code_to_cm_s = units.velocity_si_per_code * 100.0;
  op.units.length_code_to_cm = units.length_si_per_code * 100.0;
  op.units.mass_code_to_g = units.mass_si_per_code * 1000.0;
  op.units.density_code_to_cgs = op.units.mass_code_to_g / (op.units.length_code_to_cm * op.units.length_code_to_cm *
                                                            op.units.length_code_to_cm);
  op.units.comoving = config.units.coordinate_frame == core::CoordinateFrame::kComoving;
  op.metallicity_scaled_dust_proxy = p.chemistry_metallicity_scaled_dust_proxy;
  op.adaptive.enabled = p.chemistry_adaptive_selection == core::ChemistryAdaptiveSelectionConfig::kLocalV1;
  op.adaptive.cold_temperature_k = p.chemistry_adaptive_cold_temperature_k;
  op.adaptive.dense_n_h_cm3 = p.chemistry_adaptive_dense_nh_cm3;
  op.adaptive.hysteresis_fraction = p.chemistry_adaptive_hysteresis_fraction;
  op.adaptive.minimum_dwell_years = p.chemistry_adaptive_min_dwell_years;
  op.adaptive.cooling_time_ratio = p.chemistry_adaptive_cooling_time_ratio;
  op.adaptive.error_estimate_threshold =
      p.chemistry_adaptive_error_estimate_threshold;
  op.adaptive.residual_fraction_threshold =
      p.chemistry_adaptive_residual_fraction_threshold;
  op.shadow.sample_fraction = p.chemistry_shadow_sample_fraction;
  op.shadow.max_cells = p.chemistry_shadow_max_cells;
  op.shadow.interval_evidence_cells = p.chemistry_shadow_interval_evidence_cells;
  return op;
}

IsmRegimeConfig makeIsmRegimeConfig(const core::PhysicsConfig& p) {
  return IsmRegimeConfig{.effective_threshold_n_h_cm3 = p.sf_effective_n_h_threshold_cgs,
                         .jeans_resolution_cells = p.ism_jeans_resolution_cells,
                         .hysteresis_fraction = p.ism_regime_hysteresis_fraction,
                         .minimum_dwell_years = p.ism_regime_min_dwell_years};
}

DustConfig makeDustConfig(const core::PhysicsConfig& p) {
  return DustConfig{.accretion_timescale_ref_s = p.dust_accretion_timescale_ref_years * k_seconds_per_year,
                    .sputtering_timescale_ref_s = p.dust_sputtering_timescale_ref_years * k_seconds_per_year,
                    .sn_swept_mass_per_1e51_erg_g = p.dust_sn_swept_mass_msun * k_solar_mass_g,
                    .sn_destruction_efficiency = p.dust_sn_destruction_efficiency,
                    .agb_condensation_efficiency = p.dust_agb_condensation_efficiency,
                    .cc_condensation_efficiency = p.dust_cc_condensation_efficiency};
}

SgsConfig makeSgsConfig(const core::PhysicsConfig& p) {
  return SgsConfig{
      .dissipation_coefficient = p.sgs_dissipation_coefficient,
      .eddy_viscosity_coefficient = p.sgs_eddy_viscosity_coefficient};
}

}  // namespace cosmosim::physics
