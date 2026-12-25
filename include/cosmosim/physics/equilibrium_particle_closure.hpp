#pragma once

// Temperature and particle content of gas in ionization equilibrium at a given
// specific internal energy (thermochemistry_backend=equilibrium_primordial).
//
// The species are not stored: T solves T = (gamma - 1) u rho / (k n(T)), where
// n(T) counts the particles of the ionization-equilibrium H/He state at T (plus
// electrons and the metal nuclei of the cell). The rates, radiation background,
// self-shielding and root finder are those of ThermochemistrySolver, which uses
// the same function in its own chemistry step.

#include "cosmosim/physics/thermochemistry.hpp"

namespace cosmosim::physics {

// `specific_internal_energy_erg_g` is the value to invert; the composition,
// density, redshift and dust of `input` set the equilibrium state. `state`
// receives the species number densities [cm^-3] at the returned temperature.
[[nodiscard]] double equilibriumTemperatureK(const ThermochemistrySolver& solver, double adiabatic_index,
                                             const ThermochemistryCellInput& input,
                                             double specific_internal_energy_erg_g, NetworkState& state);

// Mean molecular weight [amu per particle, electrons included] of that state.
[[nodiscard]] double equilibriumMeanMolecularWeightAmu(const ThermochemistrySolver& solver,
                                                       double adiabatic_index,
                                                       const ThermochemistryCellInput& input,
                                                       double specific_internal_energy_erg_g);

}  // namespace cosmosim::physics
