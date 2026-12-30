#include "cosmosim/physics/composition_particle_closure.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/composition_transport.hpp"
#include "cosmosim/physics/metal_ion_network.hpp"
#include "cosmosim/physics/thermochemistry_operator.hpp"

namespace cosmosim::physics {
namespace {

// analytic_reference thermochemistry writes this constant (amu) as the
// derived mean molecular weight of every committed row (thermochemistry.cpp
// k_reference_mu_ionized); it is the model's definition, not a fallback.
constexpr double k_analytic_reference_mu_amu = 0.59;
// Electron content may round to a tiny negative value (H- dominated test
// states); larger negatives are an invalid chemical state.
constexpr double k_electron_roundoff = 1.0e-12;

}  // namespace

CompositionParticleClosure CompositionParticleClosure::makeFromConfig(const core::PhysicsConfig& physics) {
  if (!part2ThermochemistrySelected(physics)) {
    return CompositionParticleClosure{};  // no composition: Part-1 reference
  }
  return make(physics, CompositionLayout::make(compositionLayoutRequestFromConfig(physics)).descriptor());
}

CompositionParticleClosure CompositionParticleClosure::make(
    const core::PhysicsConfig& physics, const core::GasCompositionLayoutDescriptor& descriptor) {
  CompositionParticleClosure closure;
  if (!descriptor.enabled()) {
    closure.m_kind = CompositionParticleClosureKind::kReferenceNoComposition;
    return closure;
  }
  if (!part2ThermochemistrySelected(physics)) {
    throw std::invalid_argument(
        "composition particle closure: an active composition sidecar requires a Part-2 thermochemistry backend");
  }
  const CompositionLayoutRequest request = compositionLayoutRequestFromConfig(physics);
  const CompositionLayout layout = CompositionLayout::make(request);
  if (!(layout.descriptor() == descriptor)) {
    throw std::invalid_argument("composition particle closure: sidecar layout '" + descriptor.layout_name +
                                "' does not match the configured thermochemistry layout '" +
                                layout.descriptor().layout_name + "'");
  }
  closure.m_lane_count = descriptor.lane_count;
  closure.m_layout_signature = descriptor.layout_signature;
  closure.m_element_begin = descriptor.element_lane_begin;
  closure.m_element_count = descriptor.element_lane_count;
  closure.m_dust_begin = descriptor.dust_lane_begin;
  closure.m_dust_count = descriptor.dust_lane_count;
  closure.m_sgs_lane = descriptor.sgs_energy_lane;
  closure.m_species_begin = descriptor.species_lane_begin;
  switch (physics.thermochemistry_backend) {
    case core::ThermochemistryBackendMode::kAnalyticReference:
      closure.m_kind = CompositionParticleClosureKind::kAnalyticConstant;
      closure.m_constant_mu_amu = k_analytic_reference_mu_amu;
      return closure;
    case core::ThermochemistryBackendMode::kEquilibriumPrimordial:
      closure.m_kind = CompositionParticleClosureKind::kUnsupported;
      closure.m_refusal =
          "thermochemistry_backend=equilibrium_primordial stores element lanes only; its species (and hence the "
          "particle number and mu) are equilibrium functions of the temperature that is being sampled, so a "
          "temperature-dependent coefficient table would need an implicit T(mu(T)) closure that the composition "
          "model does not define";
      return closure;
    case core::ThermochemistryBackendMode::kFixedHybrid:
    case core::ThermochemistryBackendMode::kFixedDetailed:
      break;
    default:
      throw std::invalid_argument("composition particle closure: unknown thermochemistry backend");
  }
  closure.m_kind = CompositionParticleClosureKind::kStoredSpecies;
  closure.m_row_tagged = request.adaptive_sparse_detailed;
  closure.m_detailed_default = request.network == CompositionNetworkKind::kDetailedCarbonOxygen;
  const std::size_t lanes = descriptor.lane_count;
  closure.m_weight_detailed.assign(lanes, 0.0);
  closure.m_electron_detailed.assign(lanes, 0.0);
  closure.m_weight_hybrid.assign(lanes, 0.0);
  closure.m_electron_hybrid.assign(lanes, 0.0);
  const auto add = [&](std::vector<double>& weight, std::vector<double>& electron, std::uint32_t lane,
                       double particles_per_amu, double electrons_per_amu) {
    weight.at(lane) += particles_per_amu + electrons_per_amu;
    electron.at(lane) += electrons_per_amu;
  };
  closure.m_species_count =
      std::min<std::uint32_t>(descriptor.species_lane_count, static_cast<std::uint32_t>(k_chemical_species_count));
  for (std::size_t s = 0; s < closure.m_species_count; ++s) {
    const ChemicalSpeciesInfo& info = chemicalSpeciesInfo(static_cast<ChemicalSpecies>(s));
    closure.m_hydrogen_per_species[s] = static_cast<double>(info.n_h) *
        chemicalElementInfo(ChemicalElement::kH).atomic_mass_amu / info.mass_amu;
    closure.m_helium_per_species[s] = static_cast<double>(info.n_he) *
        chemicalElementInfo(ChemicalElement::kHe).atomic_mass_amu / info.mass_amu;
  }
  // Light species (both row kinds).
  for (std::size_t s = 0; s < k_hybrid_species_count && s < descriptor.species_lane_count; ++s) {
    const ChemicalSpeciesInfo& info = chemicalSpeciesInfo(static_cast<ChemicalSpecies>(s));
    const std::uint32_t lane = layout.speciesLane(s);
    add(closure.m_weight_detailed, closure.m_electron_detailed, lane, 1.0 / info.mass_amu,
        static_cast<double>(info.charge) / info.mass_amu);
    add(closure.m_weight_hybrid, closure.m_electron_hybrid, lane, 1.0 / info.mass_amu,
        static_cast<double>(info.charge) / info.mass_amu);
  }
  // Gas-phase metal nuclei (both row kinds).
  for (std::size_t e = 2; e < k_chemical_element_count; ++e) {
    const double amu = chemicalElementInfo(static_cast<ChemicalElement>(e)).atomic_mass_amu;
    const std::uint32_t lane = layout.elementLane(static_cast<ChemicalElement>(e));
    add(closure.m_weight_detailed, closure.m_electron_detailed, lane, 1.0 / amu, 0.0);
    add(closure.m_weight_hybrid, closure.m_electron_hybrid, lane, 1.0 / amu, 0.0);
  }
  if (closure.m_detailed_default) {
    const ChemicalSpeciesInfo& cii = chemicalSpeciesInfo(ChemicalSpecies::kCII);
    const ChemicalSpeciesInfo& co = chemicalSpeciesInfo(ChemicalSpecies::kCO);
    const MetalIonElementSet ions = MetalIonElementSet::fromMask(request.metal_ion_element_mask);
    // C+: the nucleus is counted by the carbon element lane; its electron
    // belongs to the NL97 species unless a carbon ladder owns it. A reduced row
    // keeps the electrons of its stored C+; with a carbon ladder that lane is
    // all atomic carbon, so neither row kind counts it.
    if (!ions.contains(MetalIonElement::kC)) {
      const std::uint32_t lane = layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kCII));
      const double electrons = static_cast<double>(cii.charge) / cii.mass_amu;
      add(closure.m_weight_detailed, closure.m_electron_detailed, lane, 0.0, electrons);
      add(closure.m_weight_hybrid, closure.m_electron_hybrid, lane, 0.0, electrons);
    }
    // CO: one particle for two nuclei already counted by the element lanes.
    add(closure.m_weight_detailed, closure.m_electron_detailed,
        layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kCO)), -1.0 / co.mass_amu, 0.0);
    for (std::size_t m = 0; m < k_metal_ion_element_count; ++m) {
      const auto element = static_cast<MetalIonElement>(m);
      if (!ions.contains(element)) continue;
      const double amu = chemicalElementInfo(chemicalElementOf(element)).atomic_mass_amu;
      const std::size_t offset = ions.stageOffset(element);
      for (std::size_t k = 1; k < metalIonStageCount(element); ++k) {
        add(closure.m_weight_detailed, closure.m_electron_detailed,
            layout.ionStageLane(offset + k), 0.0, static_cast<double>(k) / amu);
      }
    }
  } else {
    closure.m_weight_detailed = closure.m_weight_hybrid;
    closure.m_electron_detailed = closure.m_electron_hybrid;
  }
  return closure;
}

bool CompositionParticleClosure::refreshMeanMolecularWeight(core::GasCompositionSidecar& sidecar,
                                                            std::span<const std::uint32_t> rows) const noexcept {
  if (!sidecar.enabled() || !matchesLayout(sidecar.descriptor())) return false;
  if (m_kind != CompositionParticleClosureKind::kStoredSpecies &&
      m_kind != CompositionParticleClosureKind::kAnalyticConstant) {
    return false;
  }
  const std::size_t count = std::min(sidecar.rowCount(), sidecar.mean_molecular_weight.size());
  const auto refresh = [&](std::size_t row) {
    if (row >= count) return;
    double mu = m_constant_mu_amu;
    if (m_kind == CompositionParticleClosureKind::kStoredSpecies) {
      const CompositionParticleSample s = sample(sidecar, row);
      mu = s.valid ? s.composition_mass_code / s.particle_content_code
                   : std::numeric_limits<double>::quiet_NaN();
    }
    sidecar.mean_molecular_weight[row] = mu;
  };
  if (rows.empty()) {
    for (std::size_t row = 0; row < count; ++row) refresh(row);
  } else {
    for (const std::uint32_t row : rows) refresh(row);
  }
  return true;
}

double CompositionParticleClosure::laneWeight(std::size_t lane, std::uint8_t chemistry_tag) const noexcept {
  if (m_kind != CompositionParticleClosureKind::kStoredSpecies || lane >= m_weight_detailed.size()) return 0.0;
  const bool hybrid = m_row_tagged ? chemistry_tag == k_chemistry_tag_hybrid : !m_detailed_default;
  return hybrid ? m_weight_hybrid[lane] : m_weight_detailed[lane];
}

CompositionParticleSample CompositionParticleClosure::sample(const core::GasCompositionSidecar& sidecar,
                                                             std::size_t row,
                                                             std::span<const double> delta) const noexcept {
  using Defect = CompositionParticleDefect;
  CompositionParticleSample out;
  const auto refuse = [&out](Defect defect) {
    out.valid = false;
    out.defect = defect;
    return out;
  };
  if (m_kind == CompositionParticleClosureKind::kReferenceNoComposition ||
      m_kind == CompositionParticleClosureKind::kUnsupported || !sidecar.enabled() ||
      row >= sidecar.rowCount() || sidecar.laneCount() != m_lane_count) {
    return refuse(Defect::kLayout);
  }
  const std::size_t rows = sidecar.rowCount();
  if (!delta.empty() && delta.size() != static_cast<std::size_t>(m_lane_count) * rows) {
    return refuse(Defect::kLayout);
  }
  const bool stored_species = m_kind == CompositionParticleClosureKind::kStoredSpecies;
  bool hybrid = !m_detailed_default;
  if (stored_species && m_row_tagged) {
    if (sidecar.chemistry_model_tag.size() != rows) return refuse(Defect::kLayout);
    const std::uint8_t tag = sidecar.chemistry_model_tag[row];
    if (tag != k_chemistry_tag_detailed && tag != k_chemistry_tag_hybrid) return refuse(Defect::kInvalidTag);
    hybrid = tag == k_chemistry_tag_hybrid;
  }
  // sidecar.value() is noexcept-safe for in-range indices except for an
  // unaligned sparse identity; guard with a catch-all to keep the contract.
  try {
    const std::vector<double>& weight = hybrid ? m_weight_hybrid : m_weight_detailed;
    const std::vector<double>& electron = hybrid ? m_electron_hybrid : m_electron_detailed;
    double mass = 0.0;
    double particles = 0.0;
    double electrons = 0.0;
    double worst_negative = 0.0;
    double species_hydrogen = 0.0;
    double species_helium = 0.0;
    for (std::uint32_t l = 0; l < m_lane_count; ++l) {
      if (l == m_sgs_lane) continue;
      const double base = sidecar.value(l, row);
      const double value = delta.empty() ? base : base + delta[static_cast<std::size_t>(l) * rows + row];
      if (!std::isfinite(value)) return refuse(Defect::kNonFiniteLane);
      if (value < 0.0) {
        worst_negative = std::min(worst_negative, value);
        continue;  // evaluated as zero when inside the clip band (checked below)
      }
      if ((l >= m_element_begin && l - m_element_begin < m_element_count) ||
          (l >= m_dust_begin && l - m_dust_begin < m_dust_count)) {
        mass += value;
      }
      if (!stored_species) continue;
      particles += weight[l] * value;
      electrons += electron[l] * value;
      if (l >= m_species_begin && l - m_species_begin < m_species_count) {
        species_hydrogen += m_hydrogen_per_species[l - m_species_begin] * value;
        species_helium += m_helium_per_species[l - m_species_begin] * value;
      }
    }
    if (!std::isfinite(mass) || !(mass > 0.0)) return refuse(Defect::kNoMass);
    out.composition_mass_code = mass;
    // validatePrepared() bounds negatives by the ACCEPTED mass, which agrees
    // with M_c to the reconcile tolerance.
    const double clip_band = delta.empty()
        ? 0.0
        : k_composition_clip_tolerance * (1.0 + k_composition_normalization_band) * mass;
    if (worst_negative < -clip_band) return refuse(Defect::kNegativeLane);
    if (!stored_species) {
      out.particle_content_code = mass / m_constant_mu_amu;
      out.electron_content_code = 0.0;
    } else {
      const auto element = [&](ChemicalElement e) {
        const std::size_t lane = m_element_begin + static_cast<std::size_t>(e);
        const double base = sidecar.value(lane, row);
        return std::max(delta.empty() ? base : base + delta[lane * rows + row], 0.0);
      };
      const double census_band = k_composition_species_census_tolerance * mass;
      if (!(std::abs(species_hydrogen - element(ChemicalElement::kH)) <= census_band) ||
          !(std::abs(species_helium - element(ChemicalElement::kHe)) <= census_band)) {
        return refuse(Defect::kSpeciesCensus);
      }
      out.particle_content_code = particles;
      out.electron_content_code = electrons;
      if (!std::isfinite(electrons) || electrons < -k_electron_roundoff * std::abs(particles)) {
        return refuse(Defect::kElectronCensus);
      }
    }
    if (!std::isfinite(out.particle_content_code) || !(out.particle_content_code > 0.0)) {
      return refuse(Defect::kNoParticles);
    }
    out.valid = true;
    out.defect = Defect::kNone;
  } catch (...) {
    return refuse(Defect::kLayout);
  }
  return out;
}

}  // namespace cosmosim::physics
