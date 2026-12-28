#include "cosmosim/physics/effective_multiphase_ism.hpp"

#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/physics/thermochemistry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cosmosim::physics {
namespace {

constexpr double k_proton_mass_kg = 1.67262192369e-27;
constexpr double k_boltzmann_j_per_k = 1.380649e-23;
constexpr double k_small = 1.0e-30;

[[nodiscard]] double stableColdFraction(double y) {
  if (!std::isfinite(y) || y <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  // Algebraically equivalent to 1 + 1/(2y) - sqrt(1/y + 1/(4y^2)),
  // but avoids catastrophic cancellation for y << 1.
  const double root = std::sqrt(1.0 + 4.0 * y);
  return std::clamp((root - 1.0) / (root + 1.0), 0.0, 1.0);
}

// The equilibrium solve and the primordial rates belong to the thermochemistry
// module, which refuses its equilibrium backend without an explicit opt-in
// until its numerical validation is recorded. The table takes the rate set on
// purpose (owner's decision, order A13), so it opts in here.
[[nodiscard]] const ThermochemistrySolver& hotPhaseEquilibriumSolver() {
  static const ThermochemistrySolver solver = [] {
    ThermochemistryConfig config;
    config.backend = ThermochemistryBackend::kEquilibriumPrimordial;
    config.allow_unqualified_rates = true;
    return ThermochemistrySolver(config);
  }();
  return solver;
}

struct HotPhaseCooling {
  double particle_density_cm3 = 0.0;
  double net_cooling_erg_cm3_s = 0.0;  // volumetric, positive when cooling
};

[[nodiscard]] HotPhaseCooling hotPhaseCooling(double temperature_k, double n_h, double hydrogen_mass_fraction) {
  RateEnvironment env;
  env.temperature_k = temperature_k;
  env.hydrogen_nuclei_cm3 = n_h;
  env.helium_nuclei_cm3 = n_h * (1.0 - hydrogen_mass_fraction) / (4.0 * hydrogen_mass_fraction);
  const NetworkState state = hotPhaseEquilibriumSolver().equilibriumPrimordialState(
      temperature_k, env.hydrogen_nuclei_cm3, env.helium_nuclei_cm3, env);
  const auto density = [&state](ChemicalSpecies species) { return state[static_cast<std::size_t>(species)]; };
  const double n_e = density(ChemicalSpecies::kHII) + density(ChemicalSpecies::kHeII) +
      2.0 * density(ChemicalSpecies::kHeIII);
  const CoolingHeatingTerms terms = cooling::primordial(env, state, k_hybrid_species_count, n_e);
  return {env.hydrogen_nuclei_cm3 + env.helium_nuclei_cm3 + n_e, -terms.net()};
}

[[nodiscard]] std::uint64_t fnvMix(std::uint64_t hash, std::uint64_t value) {
  for (int byte_index = 0; byte_index < 8; ++byte_index) {
    hash ^= (value >> (8 * byte_index)) & 0xffULL;
    hash *= 1099511628211ULL;
  }
  return hash;
}

[[nodiscard]] std::uint64_t hashDouble(std::uint64_t hash, double value) {
  return fnvMix(hash, std::bit_cast<std::uint64_t>(value));
}

}  // namespace

EffectiveMultiphaseEosTable::EffectiveMultiphaseEosTable(
    EffectiveMultiphaseEosConfig config,
    core::UnitSystem units,
    CoolingRateProvider cooling_provider)
    : m_config(std::move(config)),
      m_units(std::move(units)),
      m_cooling_provider(std::move(cooling_provider)) {
  if (m_config.n_h_threshold_cgs <= 0.0 || m_config.hydrogen_mass_fraction <= 0.0 ||
      m_config.hydrogen_mass_fraction > 1.0 || m_config.t_star_at_threshold_code <= 0.0 ||
      m_config.evaporation_factor_at_threshold <= 0.0 || m_config.q_eos < 0.0 ||
      m_config.q_eos > 1.0 || m_config.massive_star_fraction < 0.0 ||
      m_config.massive_star_fraction >= 1.0 || m_config.table_bins < 8U ||
      m_config.max_density_ratio <= 1.0 || m_config.adiabatic_index <= 1.0) {
    throw std::invalid_argument("EffectiveMultiphaseEosTable received invalid configuration");
  }
  m_threshold_density_cgs =
      m_config.n_h_threshold_cgs * (k_proton_mass_kg * 1.0e3) /
      m_config.hydrogen_mass_fraction;
  m_threshold_density_phys_code = m_units.densitySiToCode(m_threshold_density_cgs * 1.0e3);
  if (!std::isfinite(m_threshold_density_phys_code) || m_threshold_density_phys_code <= 0.0) {
    throw std::invalid_argument("EffectiveMultiphaseEosTable threshold conversion is invalid");
  }
  build();
}

const EffectiveMultiphaseEosConfig& EffectiveMultiphaseEosTable::config() const noexcept {
  return m_config;
}

const core::UnitSystem& EffectiveMultiphaseEosTable::units() const noexcept { return m_units; }

double EffectiveMultiphaseEosTable::thresholdDensityPhysCode() const noexcept {
  return m_threshold_density_phys_code;
}

double EffectiveMultiphaseEosTable::thresholdDensityCgs() const noexcept {
  return m_threshold_density_cgs;
}

double EffectiveMultiphaseEosTable::specificInternalEnergyFromTemperatureCode(
    double temperature_k,
    double mean_molecular_weight) const {
  if (temperature_k <= 0.0 || mean_molecular_weight <= 0.0) {
    throw std::invalid_argument("effective EOS temperature conversion requires positive inputs");
  }
  const double u_si = k_boltzmann_j_per_k * temperature_k /
      ((m_config.adiabatic_index - 1.0) * mean_molecular_weight * k_proton_mass_kg);
  return u_si / (m_units.velocity_si_per_code * m_units.velocity_si_per_code);
}

EffectiveMultiphaseEosEntry EffectiveMultiphaseEosTable::evaluateDirect(
    double density_phys_code) const {
  EffectiveMultiphaseEosEntry entry;
  entry.density_phys_code = density_phys_code;
  entry.density_ratio = density_phys_code / m_threshold_density_phys_code;
  if (!std::isfinite(entry.density_ratio) || entry.density_ratio < 1.0) {
    return entry;
  }

  const double u_cold = specificInternalEnergyFromTemperatureCode(
      m_config.cold_phase_temperature_k, m_config.mean_molecular_weight_cold);
  const double u_iso = specificInternalEnergyFromTemperatureCode(
      m_config.isothermal_temperature_k, m_config.mean_molecular_weight_ionized);
  entry.star_formation_timescale_code = m_config.t_star_at_threshold_code /
      std::sqrt(entry.density_ratio);
  const double evaporation = m_config.evaporation_factor_at_threshold *
      std::pow(entry.density_ratio, m_config.evaporation_density_exponent);
  entry.specific_internal_energy_hot_code = u_cold +
      m_config.supernova_specific_energy_code / (1.0 + evaporation);

  const double hot_temperature_k = std::max(
      m_config.cold_phase_temperature_k,
      entry.specific_internal_energy_hot_code *
          m_units.velocity_si_per_code * m_units.velocity_si_per_code *
          (m_config.adiabatic_index - 1.0) *
          m_config.mean_molecular_weight_ionized * k_proton_mass_kg /
          k_boltzmann_j_per_k);
  const double n_h = m_config.n_h_threshold_cgs * entry.density_ratio;
  const HotPhaseCooling hot = hotPhaseCooling(hot_temperature_k, n_h, m_config.hydrogen_mass_fraction);
  if (!std::isfinite(hot.net_cooling_erg_cm3_s) || hot.net_cooling_erg_cm3_s <= 0.0) {
    return entry;
  }
  const double thermal_energy_density_erg_cm3 =
      1.5 * hot.particle_density_cm3 * k_boltzmann_erg_per_k * hot_temperature_k;
  const double cooling_time_s = thermal_energy_density_erg_cm3 / hot.net_cooling_erg_cm3_s;
  entry.cooling_timescale_code = cooling_time_s / m_units.timeSiPerCode();

  const double beta = m_config.massive_star_fraction;
  const double denominator = beta * m_config.supernova_specific_energy_code -
      (1.0 - beta) * u_cold;
  if (!std::isfinite(denominator) || denominator <= 0.0 ||
      !std::isfinite(entry.cooling_timescale_code) || entry.cooling_timescale_code <= 0.0) {
    return entry;
  }
  const double y = (entry.star_formation_timescale_code / entry.cooling_timescale_code) *
      entry.specific_internal_energy_hot_code / denominator;
  entry.cold_mass_fraction = stableColdFraction(y);
  if (!std::isfinite(entry.cold_mass_fraction)) {
    return entry;
  }
  const double u_full = (1.0 - entry.cold_mass_fraction) *
      entry.specific_internal_energy_hot_code + entry.cold_mass_fraction * u_cold;
  entry.specific_internal_energy_eff_code =
      m_config.q_eos * u_full + (1.0 - m_config.q_eos) * u_iso;
  entry.pressure_phys_code = (m_config.adiabatic_index - 1.0) *
      entry.density_phys_code * entry.specific_internal_energy_eff_code;
  entry.valid = std::isfinite(entry.specific_internal_energy_eff_code) &&
      entry.specific_internal_energy_eff_code > 0.0 &&
      std::isfinite(entry.pressure_phys_code) && entry.pressure_phys_code > 0.0;
  return entry;
}

void EffectiveMultiphaseEosTable::build() {
  m_entries.clear();
  m_entries.reserve(m_config.table_bins);
  const double log_max = std::log(m_config.max_density_ratio);
  for (std::uint32_t index = 0; index < m_config.table_bins; ++index) {
    const double fraction = static_cast<double>(index) /
        static_cast<double>(m_config.table_bins - 1U);
    const double ratio = std::exp(fraction * log_max);
    EffectiveMultiphaseEosEntry entry = evaluateDirect(m_threshold_density_phys_code * ratio);
    if (!entry.valid) {
      throw std::runtime_error("effective multiphase EOS table construction produced invalid equilibrium");
    }
    m_entries.push_back(entry);
  }
  normalizeThresholdContinuity();
  computeSignalSpeedDerivative();
  computeHash();
}

void EffectiveMultiphaseEosTable::normalizeThresholdContinuity() {
  const double u_iso = specificInternalEnergyFromTemperatureCode(
      m_config.isothermal_temperature_k, m_config.mean_molecular_weight_ionized);
  const double offset = u_iso - m_entries.front().specific_internal_energy_eff_code;
  const double u_cold = specificInternalEnergyFromTemperatureCode(
      m_config.cold_phase_temperature_k, m_config.mean_molecular_weight_cold);
  for (EffectiveMultiphaseEosEntry& entry : m_entries) {
    entry.specific_internal_energy_eff_code = std::max(
        entry.specific_internal_energy_eff_code + offset, u_cold);
    entry.pressure_phys_code = (m_config.adiabatic_index - 1.0) *
        entry.density_phys_code * entry.specific_internal_energy_eff_code;
  }
}

void EffectiveMultiphaseEosTable::computeSignalSpeedDerivative() {
  for (std::size_t index = 0; index < m_entries.size(); ++index) {
    const std::size_t left = index == 0 ? 0 : index - 1;
    const std::size_t right = index + 1 >= m_entries.size() ? m_entries.size() - 1 : index + 1;
    const double density_delta = m_entries[right].density_phys_code - m_entries[left].density_phys_code;
    double derivative = density_delta > 0.0
        ? (m_entries[right].pressure_phys_code - m_entries[left].pressure_phys_code) / density_delta
        : 0.0;
    if (!std::isfinite(derivative) || derivative <= 0.0) {
      derivative = m_config.adiabatic_index * m_entries[index].pressure_phys_code /
          std::max(m_entries[index].density_phys_code, k_small);
    }
    m_entries[index].signal_speed_squared_code = std::max(derivative, k_small);
  }
}

EffectiveMultiphaseEosLookup EffectiveMultiphaseEosTable::lookup(double density_phys_code) const {
  // CHUI Part 2 audit repair (supplementary risk "EOS table edges"):
  //  * u_eff is interpolated linearly in ln(rho) inside the table, and the
  //    signal speed is the EXACT derivative of the same interpolant,
  //      c^2 = dP/drho = (gamma - 1) (u + du/dln rho),
  //    instead of an independently interpolated finite-difference node value
  //    (which was inconsistent with the reconstructed pressure);
  //  * above the tabulated density the former code CLAMPED u to the last node
  //    (a silent P ~ rho extrapolation with a mismatched sound speed). It now
  //    continues the last segment's power law u ~ rho^s, s = max(0, slope),
  //    flags `extrapolated`, and keeps P and c^2 consistent and positive;
  //  * below the threshold the closure does not apply (unchanged), and the
  //    threshold node equals the isothermal anchor (continuity, unchanged).
  EffectiveMultiphaseEosLookup result;
  if (!std::isfinite(density_phys_code) || density_phys_code < m_threshold_density_phys_code) {
    return result;
  }
  result.above_threshold = true;
  const double gm1 = m_config.adiabatic_index - 1.0;
  const double ratio = density_phys_code / m_threshold_density_phys_code;
  const double log_max = std::log(m_config.max_density_ratio);
  const std::size_t last = m_entries.size() - 1U;
  const double node_step = log_max / static_cast<double>(last);
  const double position = std::log(ratio) / node_step;
  std::size_t left = 0U;
  double fraction = 0.0;
  if (ratio >= m_config.max_density_ratio) {
    left = last - 1U;
    fraction = position - static_cast<double>(left);  // > 1: extrapolation along the last segment
    result.extrapolated = ratio > m_config.max_density_ratio;
  } else {
    left = std::min<std::size_t>(static_cast<std::size_t>(std::floor(position)), last - 1U);
    fraction = std::clamp(position - static_cast<double>(left), 0.0, 1.0);
  }
  const std::size_t right = left + 1U;
  const EffectiveMultiphaseEosEntry& a = m_entries[left];
  const EffectiveMultiphaseEosEntry& b = m_entries[right];
  const auto lerp = [&](double x, double y) { return x + std::clamp(fraction, 0.0, 1.0) * (y - x); };
  double u = 0.0;
  double du_dlnrho = 0.0;
  if (!result.extrapolated) {
    u = a.specific_internal_energy_eff_code +
        fraction * (b.specific_internal_energy_eff_code - a.specific_internal_energy_eff_code);
    du_dlnrho = (b.specific_internal_energy_eff_code - a.specific_internal_energy_eff_code) / node_step;
  } else {
    const double slope = std::max(0.0,
        std::log(std::max(b.specific_internal_energy_eff_code, k_small) /
                 std::max(a.specific_internal_energy_eff_code, k_small)) / node_step);
    u = b.specific_internal_energy_eff_code * std::pow(ratio / m_config.max_density_ratio, slope);
    du_dlnrho = slope * u;
  }
  double c_squared = gm1 * (u + du_dlnrho);
  if (!std::isfinite(c_squared) || c_squared <= 0.0) {
    c_squared = m_config.adiabatic_index * gm1 * u;  // positive fallback (decreasing u segment)
  }
  result.entry = EffectiveMultiphaseEosEntry{
      .density_phys_code = density_phys_code,
      .density_ratio = ratio,
      .cold_mass_fraction = std::clamp(result.extrapolated ? b.cold_mass_fraction
                                                           : lerp(a.cold_mass_fraction, b.cold_mass_fraction),
                                       0.0, 1.0),
      .specific_internal_energy_hot_code = result.extrapolated ? b.specific_internal_energy_hot_code
          : lerp(a.specific_internal_energy_hot_code, b.specific_internal_energy_hot_code),
      .specific_internal_energy_eff_code = u,
      .pressure_phys_code = gm1 * density_phys_code * u,
      .signal_speed_squared_code = std::max(c_squared, k_small),
      .star_formation_timescale_code = m_config.t_star_at_threshold_code / std::sqrt(ratio),
      .cooling_timescale_code = result.extrapolated ? b.cooling_timescale_code
          : lerp(a.cooling_timescale_code, b.cooling_timescale_code),
      .valid = a.valid && b.valid,
  };
  result.valid = result.entry.valid && std::isfinite(u) && u > 0.0 &&
      result.entry.signal_speed_squared_code > 0.0;
  return result;
}

std::span<const EffectiveMultiphaseEosEntry> EffectiveMultiphaseEosTable::entries() const noexcept {
  return m_entries;
}

void EffectiveMultiphaseEosTable::computeHash() {
  std::uint64_t hash = 1469598103934665603ULL;
  hash = fnvMix(hash, kEffectiveMultiphaseEosSchemaVersion);
  for (const char c : m_config.parameter_set) hash = fnvMix(hash, static_cast<unsigned char>(c));
  hash = hashDouble(hash, m_threshold_density_phys_code);
  hash = hashDouble(hash, m_config.q_eos);
  hash = hashDouble(hash, m_config.massive_star_fraction);
  hash = fnvMix(hash, m_entries.size());
  for (const EffectiveMultiphaseEosEntry& entry : m_entries) {
    hash = hashDouble(hash, entry.density_phys_code);
    hash = hashDouble(hash, entry.cold_mass_fraction);
    hash = hashDouble(hash, entry.specific_internal_energy_eff_code);
    hash = hashDouble(hash, entry.pressure_phys_code);
    hash = hashDouble(hash, entry.signal_speed_squared_code);
    hash = hashDouble(hash, entry.star_formation_timescale_code);
  }
  m_table_hash = hash == 0U ? 1U : hash;
}

std::uint64_t EffectiveMultiphaseEosTable::tableHash() const noexcept { return m_table_hash; }

std::string EffectiveMultiphaseEosTable::tableHashHex() const {
  std::ostringstream stream;
  stream << std::hex << std::setw(16) << std::setfill('0') << m_table_hash;
  return stream.str();
}

std::string EffectiveMultiphaseEosTable::coolingReferenceDescription() const {
  return "primordial_collisional_equilibrium_kwh96_z0_metallicity0_uv=none";
}

std::uint64_t effectiveMultiphaseEosTableBytes(std::uint32_t table_bins) {
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesMultiply(table_bins, sizeof(EffectiveMultiphaseEosEntry), "effective ISM table"),
      sizeof(EffectiveMultiphaseEosTable), "effective ISM table");
}

std::shared_ptr<const EffectiveMultiphaseEosTable> makeAdmittedEffectiveMultiphaseEosTable(
    EffectiveMultiphaseEosConfig config, core::UnitSystem units, CoolingRateProvider cooling_provider,
    core::MemoryGovernor* governor) {
  struct Admitted {
    core::MemoryReservation reservation;  // declared first: released after the table
    std::optional<EffectiveMultiphaseEosTable> table;
  };
  auto admitted = std::make_shared<Admitted>();
  if (governor != nullptr) {
    admitted->reservation = governor->reserve(core::MemoryClass::kPersistentCache,
                                              effectiveMultiphaseEosTableBytes(config.table_bins),
                                              "physics.effective_multiphase_ism.table");
    admitted->reservation.commit();
  }
  admitted->table.emplace(std::move(config), std::move(units), std::move(cooling_provider));
  const EffectiveMultiphaseEosTable* table = &*admitted->table;
  return {std::move(admitted), table};
}

EffectiveIsmThermodynamicClosure::EffectiveIsmThermodynamicClosure(
    EffectiveMultiphaseEosTable table)
    : m_table(std::make_shared<const EffectiveMultiphaseEosTable>(std::move(table))) {}

EffectiveIsmThermodynamicClosure::EffectiveIsmThermodynamicClosure(
    std::shared_ptr<const EffectiveMultiphaseEosTable> table)
    : m_table(std::move(table)) {
  if (m_table == nullptr) {
    throw std::invalid_argument("effective ISM thermodynamic closure requires an EOS table");
  }
}

hydro::HydroThermodynamicClosureResult EffectiveIsmThermodynamicClosure::evaluate(
    std::size_t cell_index,
    const hydro::HydroConservedState& conserved,
    const hydro::HydroPrimitiveState& ideal_primitive,
    double scale_factor,
    double redshift) const {
  (void)cell_index;
  (void)redshift;
  hydro::HydroThermodynamicClosureResult result{
      .pressure_comoving = ideal_primitive.pressure_comoving,
      .signal_speed_squared_code = ideal_primitive.signal_speed_squared_code,
      .target_specific_internal_energy_code = ideal_primitive.specific_internal_energy_code,
      .uses_effective_ism = false,
      .valid = true,
  };
  const double a = std::max(scale_factor, 1.0e-12);
  const double density_phys_code = conserved.mass_density_comoving / (a * a * a);
  const EffectiveMultiphaseEosLookup equilibrium = m_table->lookup(density_phys_code);
  if (!equilibrium.above_threshold || !equilibrium.valid) {
    return result;
  }
  result.target_specific_internal_energy_code = equilibrium.entry.specific_internal_energy_eff_code;
  const bool hot_above_eos = ideal_primitive.specific_internal_energy_code >
      equilibrium.entry.specific_internal_energy_eff_code *
          (1.0 + m_table->config().hot_excess_tolerance);
  if (hot_above_eos) {
    return result;
  }
  result.pressure_comoving = (m_table->config().adiabatic_index - 1.0) *
      conserved.mass_density_comoving * equilibrium.entry.specific_internal_energy_eff_code;
  result.signal_speed_squared_code = equilibrium.entry.signal_speed_squared_code;
  result.uses_effective_ism = true;
  result.valid = std::isfinite(result.pressure_comoving) && result.pressure_comoving > 0.0 &&
      std::isfinite(result.signal_speed_squared_code) && result.signal_speed_squared_code > 0.0;
  return result;
}

const EffectiveMultiphaseEosTable& EffectiveIsmThermodynamicClosure::table() const noexcept {
  return *m_table;
}

EffectiveIsmEnergyRelaxationSource::EffectiveIsmEnergyRelaxationSource(
    const EffectiveIsmThermodynamicClosure& closure)
    : m_closure(closure) {}

hydro::HydroConservedState EffectiveIsmEnergyRelaxationSource::sourceForCell(
    std::size_t cell_index,
    const hydro::HydroConservedState& conserved,
    const hydro::HydroPrimitiveState& primitive,
    const hydro::HydroSourceContext& context) const {
  hydro::HydroConservedState source;
  if (!hydro::effectiveClosureAllowed(context, cell_index)) {
    return source;  // resolved regime owns this cell (CHUI Part 2 regime gate)
  }
  const hydro::HydroThermodynamicClosureResult closure = m_closure.evaluate(
      cell_index,
      conserved,
      primitive,
      context.update.scale_factor,
      context.redshift);
  // CHUI Part 2 audit repair (supplementary risk "relaxation + cooling
  // double count"): the relaxation acts ONLY on cells the closure places in
  // the effective regime. Gas hot above the EOS (closure.uses_effective_ism
  // false) is resolved gas whose thermal evolution belongs to the ordinary
  // cooling source; the former finite-timescale branch also relaxed it
  // downward, so both the cooling source and this source removed its energy.
  if (!closure.uses_effective_ism) {
    return source;
  }
  const double target_u = closure.target_specific_internal_energy_code;
  const double actual_u = primitive.specific_internal_energy_code;
  if (!std::isfinite(target_u) || target_u <= 0.0 || !std::isfinite(actual_u) || actual_u <= 0.0 ||
      context.update.dt_code <= 0.0) {
    return source;
  }

  double adjustment_fraction = 1.0;
  if (m_closure.table().config().relaxation == core::EffectiveIsmEosRelaxation::kFiniteTimescale) {
    const double timescale = m_closure.table().config().relaxation_timescale_code;
    if (timescale <= 0.0) return source;
    adjustment_fraction = -std::expm1(-context.update.dt_code / timescale);
  }

  double delta_u = 0.0;
  if (actual_u < target_u) {
    delta_u = adjustment_fraction * (target_u - actual_u);
  } else if (m_closure.table().config().relaxation == core::EffectiveIsmEosRelaxation::kFiniteTimescale &&
      actual_u > target_u * (1.0 + m_closure.table().config().hot_excess_tolerance)) {
    delta_u = adjustment_fraction * (target_u - actual_u);
  }
  if (delta_u == 0.0) return source;

  const double delta_energy_density = conserved.mass_density_comoving * delta_u;
  source.total_energy_density_comoving = delta_energy_density / context.update.dt_code;
  // Audit F7: the ledger is an integrated code energy,
  //   Delta E_code = rho_comoving * Delta u * V_comoving  (= m_gas * Delta u),
  // so it is invariant under refinement (one parent vs eight children) and
  // correct for unequal-volume AMR cells. The cell volume is the authoritative
  // patch geometry volume injected by HydroCoreSolver.
  if (!(context.cell_volume_comoving > 0.0) || !std::isfinite(context.cell_volume_comoving)) {
    throw std::invalid_argument(
        "effective-ISM energy ledger requires HydroSourceContext::cell_volume_comoving > 0 "
        "(integrated energy = rho_comoving * delta_u * V_comoving)");
  }
  const double delta_energy_code = delta_energy_density * context.cell_volume_comoving;
  if (delta_energy_code > 0.0) {
    m_ledger.energy_added_code += delta_energy_code;
  } else {
    m_ledger.energy_removed_code += -delta_energy_code;
  }
  m_ledger.net_energy_adjustment_code += delta_energy_code;
  ++m_ledger.adjusted_cell_count;
  return source;
}

void EffectiveIsmEnergyRelaxationSource::resetLedger() const noexcept { m_ledger = {}; }
EffectiveIsmEnergyLedger EffectiveIsmEnergyRelaxationSource::ledger() const noexcept { return m_ledger; }

EffectiveMultiphaseEosConfig makeEffectiveMultiphaseEosConfig(
    const core::PhysicsConfig& physics_config) {
  return EffectiveMultiphaseEosConfig{
      .parameter_set = physics_config.sf_effective_parameter_set,
      .hydrogen_mass_fraction = 0.76,
      .n_h_threshold_cgs = physics_config.sf_effective_n_h_threshold_cgs,
      .min_baryon_overdensity = physics_config.sf_effective_min_baryon_overdensity,
      .t_star_at_threshold_code = physics_config.sf_effective_t_star_at_threshold_code,
      .evaporation_factor_at_threshold = physics_config.sf_effective_evaporation_factor_at_threshold,
      .evaporation_density_exponent = physics_config.sf_effective_evaporation_density_exponent,
      .cold_phase_temperature_k = physics_config.sf_effective_cold_phase_temperature_k,
      .supernova_specific_energy_code = physics_config.sf_effective_supernova_specific_energy_code,
      .massive_star_fraction = physics_config.sf_effective_massive_star_fraction,
      .q_eos = physics_config.sf_effective_q_eos,
      .isothermal_temperature_k = physics_config.sf_effective_isothermal_temperature_k,
      .hot_excess_tolerance = physics_config.sf_effective_hot_excess_tolerance,
      .relaxation = physics_config.sf_effective_eos_relaxation,
      .relaxation_timescale_code = physics_config.sf_effective_eos_relaxation_timescale_code,
      .table_bins = physics_config.sf_effective_eos_table_bins,
      .max_density_ratio = physics_config.sf_effective_eos_max_density_ratio,
      .birth_mass_convention = physics_config.sf_effective_birth_mass_convention,
      .feedback_coupling = physics_config.sf_effective_feedback_coupling,
  };
}

CoolingRateProvider makeEffectiveIsmReferenceCoolingProvider(
    const core::PhysicsConfig& physics_config) {
  CoolingModelConfig config;
  // A tabulated UV background gives per-ion rates that this z = 0 hot-phase
  // reference cannot use. It applies no UV heating then (owner's choice); the
  // thermochemistry source still applies the table to the gas.
  config.uv_background_model =
      physics_config.uv_background_model == core::UvBackgroundModel::kTreecoolTable
          ? core::UvBackgroundModel::kNone
          : physics_config.uv_background_model;
  config.self_shielding_model = physics_config.self_shielding_model;
  config.temperature_floor_k = physics_config.temperature_floor_k;
  config.enable_metal_line_cooling = false;
  return CoolingRateProvider(config);
}

}  // namespace cosmosim::physics
