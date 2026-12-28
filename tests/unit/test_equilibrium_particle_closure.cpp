// MHD-21B: mean molecular weight of ionization-equilibrium gas at a given
// internal energy (no UV background), against
//  * the fully ionized and fully neutral H/He limits, and
//  * an independent nested bisection written from the collisional ionization
//    balance with the same published rate coefficients.

#include <cmath>
#include <cstddef>

#include "../support/test_require.hpp"
#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/physics/equilibrium_particle_closure.hpp"

namespace {

namespace ph = cosmosim::physics;

constexpr double k_boltzmann = 1.380649e-16;
constexpr double k_amu = 1.66053906660e-24;
constexpr double k_x = 0.76;
constexpr double k_y = 0.24;
constexpr double k_gm1 = 2.0 / 3.0;

struct Ionization {
  double particles_cm3 = 0.0;
};

// Collisional equilibrium at fixed T: each ratio depends on T only.
Ionization atTemperature(double t, double n_h, double n_he) {
  namespace r = ph::rates;
  const double x_hp = r::collisionalIonizationHI(t) / (r::collisionalIonizationHI(t) + r::recombinationHII(t));
  const double up1 = r::collisionalIonizationHeI(t) / (r::recombinationHeII(t) + r::dielectronicHeII(t));
  const double up2 = r::collisionalIonizationHeII(t) / r::recombinationHeIII(t);
  const double denominator = 1.0 + up1 + up1 * up2;
  const double electrons = x_hp * n_h + (up1 + 2.0 * up1 * up2) / denominator * n_he;
  return {n_h + n_he + electrons};
}

double independentMu(double u, double rho, double n_h, double n_he) {
  double lo = 1.0;
  double hi = 1.0e10;
  for (int i = 0; i < 200; ++i) {
    const double t = std::sqrt(lo * hi);
    if (k_gm1 * u * rho / (k_boltzmann * atTemperature(t, n_h, n_he).particles_cm3) > t) {
      lo = t;
    } else {
      hi = t;
    }
  }
  return rho / (atTemperature(std::sqrt(lo * hi), n_h, n_he).particles_cm3 * k_amu);
}

}  // namespace

int main() {
  ph::ThermochemistryConfig config;
  config.backend = ph::ThermochemistryBackend::kEquilibriumPrimordial;
  config.allow_unqualified_rates = true;
  const ph::ThermochemistrySolver solver(config);
  const double m_h = ph::chemicalElementInfo(ph::ChemicalElement::kH).atomic_mass_amu;
  const double m_he = ph::chemicalElementInfo(ph::ChemicalElement::kHe).atomic_mass_amu;
  const double rho = 1.0e-24;
  ph::ThermochemistryCellInput input;
  input.mass_density_cgs = rho;
  input.gas_element_mass_fraction[0] = k_x;
  input.gas_element_mass_fraction[1] = k_y;
  const double n_h = k_x * rho / (m_h * k_amu);
  const double n_he = k_y * rho / (m_he * k_amu);
  const auto mu_at = [&](double u) {
    return ph::equilibriumMeanMolecularWeightAmu(solver, config.adiabatic_index, input, u);
  };

  // u [erg/g] of about 1e8 K (fully ionized) and 1e2 K (fully neutral).
  const double ionized = rho / ((2.0 * n_h + 3.0 * n_he) * k_amu);
  const double neutral = rho / ((n_h + n_he) * k_amu);
  CHUI_REQUIRE(std::abs(mu_at(2.0e16) - ionized) <= 1.0e-4 * ionized);
  CHUI_REQUIRE(std::abs(mu_at(1.0e10) - neutral) <= 1.0e-6 * neutral);

  // Through the hydrogen and helium ionization transitions.
  double previous = neutral * (1.0 + 1.0e-6);
  for (double u = 1.0e11; u <= 1.0e14; u *= 1.7) {
    const double mu = mu_at(u);
    const double expected = independentMu(u, rho, n_h, n_he);
    CHUI_REQUIRE(std::abs(mu - expected) <= 1.0e-8 * expected);
    CHUI_REQUIRE(mu <= previous);
    previous = mu;
  }

  // The returned temperature closes the energy relation.
  ph::NetworkState state{};
  const double u = 3.0e12;
  const double t = ph::equilibriumTemperatureK(solver, config.adiabatic_index, input, u, state);
  const double n = solver.particleDensity(input, state, solver.totalElectronDensity(input, state));
  CHUI_REQUIRE(std::abs(k_gm1 * u * rho / (k_boltzmann * n) - t) <= 1.0e-8 * t);
  return 0;
}
