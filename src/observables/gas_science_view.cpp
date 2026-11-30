// CHUI-EXT-PHYS-REF-v1 read-only science accessor (source only, NOT compiled
// or executed in pass 01).

#include "cosmosim/observables/gas_science_view.hpp"

#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include "cosmosim/core/constants.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/metal_ion_network.hpp"

namespace cosmosim::observables {
namespace {

namespace k = core::constants;
namespace ph = physics;

// Corrective pass 04 (A01-04): the species particle masses, charges and slot
// order are the authoritative physics::ChemicalSpeciesInfo catalogue (the
// SAME neutral-atomic-weight convention the composition lanes are written
// with), never a private table.
[[nodiscard]] const ph::ChemicalSpeciesInfo& slotInfo(std::size_t slot) {
  if (slot >= ph::k_chemical_species_count) {
    throw std::out_of_range("species slot outside the chemical species catalogue");
  }
  return ph::chemicalSpeciesInfo(static_cast<ph::ChemicalSpecies>(slot));
}

}  // namespace

GasScienceAccessor::GasScienceAccessor(const core::SimulationState& state, const core::UnitSystem& units,
                                       double scale_factor)
    : m_state(state), m_units(units), m_a(scale_factor), m_rows(state.cells.size()) {
  m_units.validate();
  if (!(scale_factor > 0.0)) throw std::invalid_argument("science accessor needs a > 0");
  if (state.gas_cells.size() != m_rows) throw std::invalid_argument("gas sidecar rows differ from cell rows");
  const auto& d = state.gas_composition.descriptor();
  if (state.gas_composition.enabled() && state.gas_composition.rowCount() == m_rows) {
    // Exact layout: only the hybrid (8) and detailed C/O (10) species
    // manifests are representable; any other count is refused, never
    // reinterpreted. Ion ladders require their element set reconstruction.
    if (d.species_lane_count == ph::k_hybrid_species_count ||
        d.species_lane_count == ph::k_detailed_species_count) {
      m_species_begin = d.species_lane_begin;
      m_species_count = d.species_lane_count;
      m_element_begin = d.element_lane_begin;
      if (d.ion_lane_count > 0U) {
        if (d.species_lane_count != ph::k_detailed_species_count) {
          m_layout_refusal = "metal-ion ladder lanes without the detailed C/O network";
        } else {
          m_ion_lane_begin = d.ion_lane_begin;
          try {
            m_ion_mask = ph::MetalIonElementSet::fromStageCount(d.ion_lane_count).mask();
          } catch (const std::exception& error) {
            m_layout_refusal = std::string("metal-ion ladder lane count is not a C/O/Si/Fe subset: ") +
                               error.what();
          }
        }
      }
    } else if (d.species_lane_count != 0U) {
      m_layout_refusal = "composition layout with " + std::to_string(d.species_lane_count) +
                         " species lanes is not a representable network (8 or 10)";
    } else {
      m_layout_refusal = "composition layout carries elements only (no species lanes)";
    }
  } else {
    m_layout_refusal = "no species-resolved composition layout in state";
  }
  m_row_volume_comoving_code.assign(m_rows, 0.0);
  const core::PatchSoa& patches = state.patches;
  for (std::size_t p = 0; p < patches.size(); ++p) {
    if (patches.cell_count[p] == 0U) continue;
    if (patches.cell_dim_x[p] == 0U || patches.extent_x_comoving[p] == 0.0) {
      throw std::invalid_argument("science accessor: patch with legacy undeclared geometry (no cell volume)");
    }
    const double volume = patches.extent_x_comoving[p] / patches.cell_dim_x[p] * patches.extent_y_comoving[p] /
                          patches.cell_dim_y[p] * patches.extent_z_comoving[p] / patches.cell_dim_z[p];
    for (std::uint32_t c = 0; c < patches.cell_count[p]; ++c) {
      const std::size_t row = static_cast<std::size_t>(patches.first_cell[p]) + c;
      if (row >= m_rows) throw std::out_of_range("patch cell range exceeds the cell rows");
      m_row_volume_comoving_code[row] = volume;
    }
  }
}

double GasScienceAccessor::properVolume(std::size_t row) const {
  const double v = m_row_volume_comoving_code.at(row);
  if (!(v > 0.0)) throw std::runtime_error("cell row has no leaf-patch volume");
  const double l = m_units.length_si_per_code;
  return v * l * l * l * m_a * m_a * m_a;
}

spectral::ProviderValue GasScienceAccessor::speciesDensity(std::size_t row, std::size_t slot) const {
  if (m_species_begin == k_no_species) {
    return spectral::ProviderValue::unavailable(m_layout_refusal);
  }
  if (slot >= m_species_count) {
    // The species is not part of the configured network: it is ABSENT from
    // the model, which for the hybrid network means C+/CO are not tracked.
    return spectral::ProviderValue::unavailable("species slot not carried by the configured network");
  }
  const double mass_code = m_state.gas_composition.value(m_species_begin + slot, row);
  if (!std::isfinite(mass_code) || mass_code < 0.0) {
    return spectral::ProviderValue::unavailable("negative or non-finite species mass lane");
  }
  if (mass_code == 0.0) return spectral::ProviderValue::physicalZero();
  const double mass_kg = mass_code * m_units.mass_si_per_code;
  return spectral::ProviderValue::available(
      mass_kg / (slotInfo(slot).mass_amu * k::k_atomic_mass_unit_si) / properVolume(row));
}

spectral::ProviderValue GasScienceAccessor::neutralHydrogenDensity(std::size_t row) const {
  return speciesDensity(row, static_cast<std::size_t>(ph::ChemicalSpecies::kHI));
}

spectral::ProviderValue GasScienceAccessor::protonDensity(std::size_t row) const {
  return speciesDensity(row, static_cast<std::size_t>(ph::ChemicalSpecies::kHII));
}

// Charge accounting identical to the thermochemistry authority
// (physics::electronDensity over every stored species, plus the C02 metal-ion
// ladder electrons with the C+ double count removed, cf.
// ThermochemistryOperator::refreshMetalIonInput). `power` = 1 gives n_e,
// `power` = 2 gives sum_i Z_i^2 n_i (free-free). Every lane must be valid.
spectral::ProviderValue GasScienceAccessor::chargeMoment(std::size_t row, int power) const {
  if (!m_layout_refusal.empty()) return spectral::ProviderValue::unavailable(m_layout_refusal);
  if (m_species_begin == k_no_species) return spectral::ProviderValue::unavailable("no species layout");
  double total = 0.0;
  double n_cii = 0.0;
  double n_co = 0.0;
  for (std::size_t slot = 0; slot < m_species_count; ++slot) {
    const spectral::ProviderValue n = speciesDensity(row, slot);
    if (!n.known()) return n;
    const int charge = slotInfo(slot).charge;
    if (slot == static_cast<std::size_t>(ph::ChemicalSpecies::kCII)) n_cii = n.value;
    if (slot == static_cast<std::size_t>(ph::ChemicalSpecies::kCO)) n_co = n.value;
    total += (power == 1 ? static_cast<double>(charge) : static_cast<double>(charge * charge)) * n.value;
  }
  if (m_ion_mask != 0U) {
    const ph::MetalIonElementSet set = ph::MetalIonElementSet::fromMask(m_ion_mask);
    for (std::size_t e = 0; e < ph::k_metal_ion_element_count; ++e) {
      const auto element = static_cast<ph::MetalIonElement>(e);
      if (!set.contains(element)) continue;
      const ph::ChemicalElement chemical = ph::chemicalElementOf(element);
      const double element_mass = m_state.gas_composition.value(
          m_element_begin + static_cast<std::size_t>(chemical), row);
      if (!std::isfinite(element_mass) || element_mass < 0.0) {
        return spectral::ProviderValue::unavailable("negative or non-finite element lane");
      }
      double nuclei = element_mass * m_units.mass_si_per_code /
          (ph::chemicalElementInfo(chemical).atomic_mass_amu * k::k_atomic_mass_unit_si) / properVolume(row);
      if (chemical == ph::ChemicalElement::kC || chemical == ph::ChemicalElement::kO) nuclei -= n_co;
      nuclei = std::max(nuclei, 0.0);
      const std::size_t offset = set.stageOffset(element);
      const std::size_t stages = ph::metalIonStageCount(element);
      double sum = 0.0;
      double moment = 0.0;
      for (std::size_t stage = 0; stage < stages; ++stage) {
        const double m = m_state.gas_composition.value(m_ion_lane_begin + offset + stage, row);
        if (!std::isfinite(m) || m < 0.0) {
          return spectral::ProviderValue::unavailable("negative or non-finite metal-ion stage lane");
        }
        sum += m;
        moment += (power == 1 ? static_cast<double>(stage) : static_cast<double>(stage * stage)) * m;
      }
      if (nuclei > 0.0 && !(sum > 0.0)) {
        // The thermochemistry owner initializes such a row from ionization
        // equilibrium inside its own radiation context; the observable cannot
        // reproduce that state, so the electron budget is UNKNOWN.
        return spectral::ProviderValue::unavailable("metal-ion ladder without stage history for this row");
      }
      if (sum > 0.0) total += nuclei * moment / sum;
      if (element == ph::MetalIonElement::kC && m_species_count > static_cast<std::size_t>(ph::ChemicalSpecies::kCII)) {
        total -= n_cii;  // C+ already counted once by the species network (Z = Z^2 = 1)
      }
    }
  }
  if (!std::isfinite(total) || total < 0.0) {
    return spectral::ProviderValue::unavailable("charge accounting gives a negative or non-finite density");
  }
  return total == 0.0 ? spectral::ProviderValue::physicalZero() : spectral::ProviderValue::available(total);
}

spectral::ProviderValue GasScienceAccessor::electronDensity(std::size_t row) const {
  return chargeMoment(row, 1);
}

spectral::ProviderValue GasScienceAccessor::ionZ2Density(std::size_t row) const {
  return chargeMoment(row, 2);
}

spectral::ProviderValue GasScienceAccessor::temperature(std::size_t row) const {
  const double t = m_state.gas_cells.temperature_code.at(row);
  if (!(t > 0.0) || !std::isfinite(t)) return spectral::ProviderValue::unavailable("temperature cache not positive");
  return spectral::ProviderValue::available(t);
}

std::array<double, 3> GasScienceAccessor::peculiarVelocity(std::size_t row) const {
  const double v = m_units.velocity_si_per_code;
  return {m_state.gas_cells.velocity_x_peculiar.at(row) * v, m_state.gas_cells.velocity_y_peculiar.at(row) * v,
          m_state.gas_cells.velocity_z_peculiar.at(row) * v};
}

void GasScienceAccessor::attachMagneticField(std::span<const double> bx, std::span<const double> by,
                                             std::span<const double> bz) {
  if (bx.size() != m_rows || by.size() != m_rows || bz.size() != m_rows) {
    throw std::invalid_argument("magnetic field samples must match the cell rows");
  }
  m_bx = bx;
  m_by = by;
  m_bz = bz;
}

std::array<double, 3> GasScienceAccessor::magneticField(std::size_t row) const {
  if (m_bx.empty()) throw std::runtime_error("magnetic field unavailable (no CT authority sample attached)");
  return {m_bx[row], m_by[row], m_bz[row]};
}

std::string GasScienceAccessor::provenance() const {
  std::ostringstream text;
  text << "gas_science_accessor_v1;a=" << m_a << ";species=" << (hasSpecies() ? "composition_lanes" : "unavailable")
       << ";magnetic=" << (hasMagneticField() ? "attached" : "unavailable") << ";electrons=thermochemistry_charge_accounting_species_plus_metal_ion_ladders";
  return text.str();
}

}  // namespace cosmosim::observables
