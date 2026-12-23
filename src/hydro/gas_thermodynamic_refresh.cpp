#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace cosmosim::hydro {
namespace {

constexpr double k_small = 1.0e-30;

void validatePolicy(const GasThermodynamicRefreshPolicy& policy) {
  if (!(policy.adiabatic_index > 1.0) || !std::isfinite(policy.adiabatic_index)) {
    throw std::invalid_argument("gas thermodynamic refresh requires adiabatic_index > 1");
  }
  if (!(policy.density_floor_code >= 0.0) || !(policy.pressure_floor_code >= 0.0)) {
    throw std::invalid_argument("gas thermodynamic refresh requires non-negative floors");
  }
  if (!(policy.scale_factor > 0.0) || !std::isfinite(policy.scale_factor)) {
    throw std::invalid_argument("gas thermodynamic refresh requires finite scale_factor > 0");
  }
}

struct RefreshedCell {
  double pressure = 0.0;
  double sound_speed = 0.0;
  bool effective = false;
  bool floored = false;
};

[[nodiscard]] RefreshedCell evaluateCell(
    const core::SimulationState& state,
    std::size_t row,
    const GasThermodynamicRefreshPolicy& policy) {
  const auto& gas = state.gas_cells;
  const double rho = std::max(gas.density_code[row], std::max(policy.density_floor_code, k_small));
  const double u = std::max(gas.internal_energy_code[row], 0.0);
  const double vx = gas.velocity_x_peculiar[row];
  const double vy = gas.velocity_y_peculiar[row];
  const double vz = gas.velocity_z_peculiar[row];
  RefreshedCell result;
  result.pressure = (policy.adiabatic_index - 1.0) * rho * u;
  double c_squared = policy.adiabatic_index * result.pressure / rho;
  // CHUI Part 2: with an enabled composition sidecar the ISM regime tag owns
  // the decision; resolved-regime rows never receive the effective closure.
  const bool regime_allows_closure = ismRegimeAllowsEffectiveClosure(state, row) != 0U;
  if (policy.closure != nullptr && regime_allows_closure) {
    HydroPrimitiveState ideal;
    ideal.rho_comoving = rho;
    ideal.vel_x_peculiar = vx;
    ideal.vel_y_peculiar = vy;
    ideal.vel_z_peculiar = vz;
    ideal.pressure_comoving = std::max(result.pressure, k_small);
    ideal.specific_internal_energy_code = std::max(u, k_small);
    ideal.signal_speed_squared_code = std::max(c_squared, k_small);
    const double cell_mass = row < state.cells.mass_code.size() ? state.cells.mass_code[row] : 0.0;
    ideal.metallicity_mass_fraction = cell_mass > 0.0
        ? std::clamp(gas.metal_mass_code[row] / cell_mass, 0.0, 1.0)
        : 0.0;
    HydroConservedState conserved;
    conserved.mass_density_comoving = rho;
    conserved.momentum_density_x_comoving = rho * vx;
    conserved.momentum_density_y_comoving = rho * vy;
    conserved.momentum_density_z_comoving = rho * vz;
    conserved.total_energy_density_comoving = rho * u + 0.5 * rho * (vx * vx + vy * vy + vz * vz);
    conserved.metal_mass_density_comoving = rho * ideal.metallicity_mass_fraction;
    const HydroThermodynamicClosureResult closure = policy.closure->evaluate(
        row, conserved, ideal, policy.scale_factor, policy.redshift);
    if (closure.valid && closure.pressure_comoving > 0.0 && closure.signal_speed_squared_code > 0.0) {
      result.pressure = closure.pressure_comoving;
      c_squared = closure.signal_speed_squared_code;
      result.effective = closure.uses_effective_ism;
    }
  }
  if (result.pressure < policy.pressure_floor_code) {
    result.pressure = policy.pressure_floor_code;
    c_squared = std::max(c_squared, policy.adiabatic_index * result.pressure / rho);
    result.floored = true;
  }
  result.sound_speed = std::sqrt(std::max(c_squared, 0.0));
  return result;
}

void accumulate(GasThermodynamicRefreshReport& report, const RefreshedCell& cell, double old_sound_speed) {
  ++report.refreshed_cells;
  if (cell.effective) {
    ++report.effective_closure_cells;
  }
  if (cell.floored) {
    ++report.pressure_floor_cells;
  }
  if (old_sound_speed > 0.0 && std::isfinite(old_sound_speed)) {
    report.max_sound_speed_increase_ratio =
        std::max(report.max_sound_speed_increase_ratio, cell.sound_speed / old_sound_speed);
  }
  report.max_sound_speed_code = std::max(report.max_sound_speed_code, cell.sound_speed);
}

}  // namespace

bool ismRegimeGateActive(const core::SimulationState& state) noexcept {
  return state.gas_composition.enabled();
}

std::uint8_t ismRegimeAllowsEffectiveClosure(const core::SimulationState& state, std::size_t row) noexcept {
  if (!ismRegimeGateActive(state)) return 1U;
  if (row >= state.gas_composition.rowCount() || row >= state.gas_composition.ism_regime_tag.size()) return 0U;
  return state.gas_composition.ism_regime_tag[row] == core::k_gas_ism_regime_effective ? 1U : 0U;
}

bool ismRegimeSelfGhost(const HydroGhostCell& ghost) noexcept {
  return ghost.mutation_rights == HydroGhostMutationRights::kWritablePhysicalBoundaryScratch &&
      ghost.boundary_kind != HydroBoundaryKind::kImportedMpi &&
      ghost.boundary_kind != HydroBoundaryKind::kInterior;
}

bool buildIsmRegimeGate(const core::SimulationState& state, const HydroPatchGeometry& geometry,
                        std::span<const std::uint32_t> dense_row_by_real_cell, std::vector<std::uint8_t>& gate) {
  if (!ismRegimeGateActive(state)) {
    gate.clear();
    return false;
  }
  const std::size_t real_count = geometry.cellCount();
  gate.assign(geometry.totalCellStorageCount(), k_ism_regime_gate_unknown_origin);
  for (std::size_t row = 0; row < real_count && row < gate.size(); ++row) {
    gate[row] = row < dense_row_by_real_cell.size()
        ? ismRegimeAllowsEffectiveClosure(state, dense_row_by_real_cell[row])
        : 0U;
  }
  for (const HydroGhostCell& ghost : geometry.ghost_cells) {
    const bool self_ghost = ismRegimeSelfGhost(ghost);
    const std::size_t source = ghost.source_real_cell < real_count ? ghost.source_real_cell : ghost.owner_real_cell;
    if (self_ghost && ghost.ghost_cell < gate.size() && source < real_count) {
      gate[ghost.ghost_cell] = gate[source];
    }
  }
  return true;
}

double temperatureKelvinPerInternalEnergyCode(
    double adiabatic_index, double velocity_si_per_code, double mean_molecular_weight) {
  constexpr double k_proton_mass_kg = 1.67262192369e-27;
  constexpr double k_boltzmann_j_per_k = 1.380649e-23;
  if (!(adiabatic_index > 1.0) || !(velocity_si_per_code > 0.0) || !(mean_molecular_weight > 0.0)) {
    throw std::invalid_argument(
        "temperature conversion requires gamma > 1, a positive velocity unit and mu > 0");
  }
  return (adiabatic_index - 1.0) * mean_molecular_weight * k_proton_mass_kg /
      k_boltzmann_j_per_k * velocity_si_per_code * velocity_si_per_code;
}

// CHUI Part 2: composition-dependent temperature. When the gas composition
// sidecar carries a valid mean molecular weight for the row (written by the
// thermochemistry commit, in units of the atomic mass unit), T uses that mu
// instead of the Part 1 reference mu = 0.59; otherwise the reference factor
// applies (plain hydro / legacy runs are unchanged).
double gasTemperatureFactor(const core::SimulationState& state, std::size_t row, double base) noexcept {
  const auto& composition = state.gas_composition;
  if (base > 0.0 && composition.enabled() && row < composition.rowCount()) {
    const double mu_amu = composition.mean_molecular_weight[row];
    if (std::isfinite(mu_amu) && mu_amu > 0.0) {
      constexpr double k_amu_over_proton_mass = 1.66053906660e-24 / 1.67262192369e-24;
      return base * mu_amu * k_amu_over_proton_mass / k_part1_reference_mean_molecular_weight;
    }
  }
  return base;
}

void refreshGasTemperatureMirror(core::SimulationState& state, std::span<const std::uint32_t> rows,
                                 double reference_factor) noexcept {
  if (!(reference_factor > 0.0)) return;
  auto& gas = state.gas_cells;
  const std::size_t count = std::min(gas.temperature_code.size(), gas.internal_energy_code.size());
  const auto refresh = [&](std::size_t row) {
    gas.temperature_code[row] =
        gasTemperatureFactor(state, row, reference_factor) * std::max(gas.internal_energy_code[row], 0.0);
  };
  if (rows.empty()) {
    for (std::size_t row = 0; row < count; ++row) refresh(row);
    return;
  }
  for (const std::uint32_t row : rows) {
    if (row < count) refresh(row);
  }
}

namespace {
// Pass 20A: mu before T (see GasThermodynamicRefreshPolicy).
void rederiveMeanMolecularWeight(core::SimulationState& state, std::size_t row,
                                 const GasThermodynamicRefreshPolicy& policy) noexcept {
  if (policy.mean_molecular_weight == nullptr || !state.gas_composition.enabled()) return;
  const auto dense_row = static_cast<std::uint32_t>(row);
  (void)policy.mean_molecular_weight->refreshMeanMolecularWeight(
      state.gas_composition, std::span<const std::uint32_t>(&dense_row, 1U));
}
}  // namespace

GasThermodynamicRefreshReport refreshGasThermodynamics(
    core::SimulationState& state,
    std::span<const GasThermodynamicTouch> touched_cells,
    const GasThermodynamicRefreshPolicy& policy) {
  validatePolicy(policy);
  const std::size_t gas_count = state.gas_cells.size();
  for (const GasThermodynamicTouch& touch : touched_cells) {
    if (touch.cell_row >= gas_count) {
      throw std::out_of_range("gas thermodynamic refresh touch row is outside GasCellSidecar");
    }
  }
  GasThermodynamicRefreshReport report;
  auto& gas = state.gas_cells;
  for (const GasThermodynamicTouch& touch : touched_cells) {
    const std::size_t row = touch.cell_row;
    const RefreshedCell cell = evaluateCell(state, row, policy);
    rederiveMeanMolecularWeight(state, row, policy);
    accumulate(report, cell, gas.sound_speed_code[row]);
    gas.pressure_code[row] = cell.pressure;
    gas.sound_speed_code[row] = cell.sound_speed;
    const double u_new = gas.internal_energy_code[row];
    if (policy.temperature_k_per_internal_energy_code > 0.0) {
      gas.temperature_code[row] =
          gasTemperatureFactor(state, row, policy.temperature_k_per_internal_energy_code) * std::max(u_new, 0.0);
    } else if (touch.internal_energy_before_code > 0.0 && gas.temperature_code[row] > 0.0 && u_new > 0.0) {
      gas.temperature_code[row] *= u_new / touch.internal_energy_before_code;
    } else {
      ++report.temperature_unscaled_cells;
    }
  }
  state.markGasThermodynamicsRefreshed();
  return report;
}

bool refreshGasThermodynamicCell(
    core::SimulationState& state,
    std::size_t row,
    const GasThermodynamicRefreshPolicy& policy) {
  if (row >= state.gas_cells.size()) {
    throw std::out_of_range("gas thermodynamic cell refresh row is outside GasCellSidecar");
  }
  const RefreshedCell cell = evaluateCell(state, row, policy);
  rederiveMeanMolecularWeight(state, row, policy);
  auto& gas = state.gas_cells;
  gas.pressure_code[row] = cell.pressure;
  gas.sound_speed_code[row] = cell.sound_speed;
  if (policy.temperature_k_per_internal_energy_code > 0.0) {
    gas.temperature_code[row] = gasTemperatureFactor(state, row, policy.temperature_k_per_internal_energy_code) *
        std::max(gas.internal_energy_code[row], 0.0);
  }
  return cell.effective;
}

GasThermodynamicRefreshReport refreshAllGasThermodynamics(
    core::SimulationState& state,
    const GasThermodynamicRefreshPolicy& policy) {
  validatePolicy(policy);
  GasThermodynamicRefreshReport report;
  auto& gas = state.gas_cells;
  for (std::size_t row = 0; row < gas.size(); ++row) {
    const RefreshedCell cell = evaluateCell(state, row, policy);
    rederiveMeanMolecularWeight(state, row, policy);
    accumulate(report, cell, gas.sound_speed_code[row]);
    gas.pressure_code[row] = cell.pressure;
    gas.sound_speed_code[row] = cell.sound_speed;
    if (policy.temperature_k_per_internal_energy_code > 0.0) {
      gas.temperature_code[row] = gasTemperatureFactor(state, row, policy.temperature_k_per_internal_energy_code) *
          std::max(gas.internal_energy_code[row], 0.0);
    } else {
      ++report.temperature_unscaled_cells;
    }
  }
  state.markGasThermodynamicsRefreshed();
  return report;
}

}  // namespace cosmosim::hydro
