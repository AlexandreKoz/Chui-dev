#include "cosmosim/mhd/mhd_eos.hpp"

#include <cmath>

namespace cosmosim::mhd {

bool applyMhdThermodynamicClosure(const hydro::HydroThermodynamicClosure& closure,
                                  double gamma_adiabatic,
                                  double scale_factor,
                                  MhdPrimitiveState& state,
                                  double closure_weight) {
  state.eos_pressure_offset_comoving = 0.0;
  state.eos_bulk_modulus_comoving = 0.0;
  if (closure_weight == 0.0) {
    return true;
  }
  const double rho = state.rho_comoving;
  const double thermal_pressure = state.pressure_comoving;
  if (!(rho > 0.0) || !(thermal_pressure > 0.0) || !(gamma_adiabatic > 1.0) ||
      !(scale_factor > 0.0) || !(closure_weight > 0.0) || !(closure_weight <= 1.0)) {
    return false;
  }
  hydro::HydroPrimitiveState ideal{};
  ideal.rho_comoving = rho;
  ideal.vel_x_peculiar = state.vel_x_peculiar;
  ideal.vel_y_peculiar = state.vel_y_peculiar;
  ideal.vel_z_peculiar = state.vel_z_peculiar;
  ideal.pressure_comoving = thermal_pressure;
  ideal.specific_internal_energy_code = thermal_pressure / ((gamma_adiabatic - 1.0) * rho);
  ideal.signal_speed_squared_code = gamma_adiabatic * thermal_pressure / rho;
  ideal.metallicity_mass_fraction = state.metallicity_mass_fraction;
  hydro::HydroConservedState conserved{};
  conserved.mass_density_comoving = rho;
  conserved.momentum_density_x_comoving = rho * state.vel_x_peculiar;
  conserved.momentum_density_y_comoving = rho * state.vel_y_peculiar;
  conserved.momentum_density_z_comoving = rho * state.vel_z_peculiar;
  conserved.total_energy_density_comoving = rho * ideal.specific_internal_energy_code +
      0.5 * rho * (state.vel_x_peculiar * state.vel_x_peculiar +
                   state.vel_y_peculiar * state.vel_y_peculiar +
                   state.vel_z_peculiar * state.vel_z_peculiar);
  conserved.metal_mass_density_comoving = rho * state.metallicity_mass_fraction;
  const hydro::HydroThermodynamicClosureResult result =
      closure.evaluate(0U, conserved, ideal, scale_factor, 1.0 / scale_factor - 1.0);
  if (!result.valid || !(result.pressure_comoving > 0.0) ||
      !std::isfinite(result.pressure_comoving) || !(result.signal_speed_squared_code > 0.0) ||
      !std::isfinite(result.signal_speed_squared_code)) {
    return false;
  }
  if (result.uses_effective_ism) {
    state.eos_pressure_offset_comoving =
        closure_weight * (result.pressure_comoving - thermal_pressure);
    state.eos_bulk_modulus_comoving = closure_weight * rho * result.signal_speed_squared_code +
        (1.0 - closure_weight) * gamma_adiabatic * thermal_pressure;
  }
  return true;
}

}  // namespace cosmosim::mhd
