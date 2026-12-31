// A32: cost of one thermochemistry solve in the state that stalled the RUN 0
// probe: cold neutral gas at z = 7.4 when the UV background reaches it, over one
// global step of about 1.2 Myr.
//
// Invariants:
//  * the UVB table is read once per cell solve (the redshift does not change);
//  * rates at the start of an implicit step are evaluated once, not again for
//    every step length tried from that state;
//  * the result is that of the solver before this change (reference values
//    recorded from it): the saving changes no equation, rate or tolerance.
//
// The UVB rows are SYNTHETIC round numbers for this test, not a published table.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/physics/thermochemistry.hpp"

namespace {

using namespace cosmosim::physics;
using S = ChemicalSpecies;
constexpr std::size_t idx(S s) { return static_cast<std::size_t>(s); }

void require(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    std::exit(1);
  }
}

void requireClose(double value, double reference, double scale, const char* what) {
  if (!(std::abs(value - reference) <= 1.0e-8 * scale)) {
    std::fprintf(stderr, "FAILED: %s: %.17g, reference %.17g\n", what, value, reference);
    std::exit(1);
  }
}

}  // namespace

int main() {
  const UvBackgroundRates rates{4.0e-13, 2.0e-13, 1.0e-15, 2.0e-24, 2.0e-24, 1.0e-26};
  const UvBackgroundTable uvb = UvBackgroundTable::fromRows({0.0, 1.0}, {rates, rates});

  ThermochemistryConfig config;
  config.backend = ThermochemistryBackend::kFixedHybrid;
  config.allow_unqualified_rates = true;
  config.temperature_floor_k = 1.0;
  config.uv_background = &uvb;
  config.metal_mode = MetalCoolingMode::kFineStructureCold;
  config.cosmological = true;
  const ThermochemistrySolver solver(config);

  const double x_h = 0.752;
  const double n_h = 2.0e-4;
  ThermochemistryCellInput input;
  input.redshift = 7.35;
  input.gas_element_mass_fraction[0] = x_h;
  input.gas_element_mass_fraction[1] = 1.0 - x_h;
  input.mass_density_cgs = n_h * chemicalElementInfo(ChemicalElement::kH).atomic_mass_amu * k_amu_g / x_h;
  input.specific_internal_energy_erg_g = 2.0e9;
  const double n_he = (1.0 - x_h) * input.mass_density_cgs /
      (chemicalElementInfo(ChemicalElement::kHe).atomic_mass_amu * k_amu_g);
  input.species_cm3[idx(S::kHII)] = 2.0e-4 * n_h;
  input.species_cm3[idx(S::kHI)] = n_h - input.species_cm3[idx(S::kHII)];
  input.species_cm3[idx(S::kHeI)] = n_he;

  ThermochemistryCellOutput output;
  SourceLedger ledger;
  solver.advanceCell(input, 3.7e13, output, ledger);
  require(output.status == SourceAdvanceStatus::kCompleted, "the interval completes");

  std::printf("substeps=%llu rejected=%llu newton_iterations=%llu rate_evaluations=%llu uvb_lookups=%llu\n",
              static_cast<unsigned long long>(ledger.accepted_substeps),
              static_cast<unsigned long long>(ledger.rejected_substeps),
              static_cast<unsigned long long>(ledger.newton_iterations),
              static_cast<unsigned long long>(output.rate_evaluations),
              static_cast<unsigned long long>(output.uv_background_lookups));
  std::printf("u=%.17g xHII=%.17g xHeII=%.17g radiative=%.17g heating=%.17g\n", output.specific_internal_energy_erg_g,
              output.species_cm3[idx(S::kHII)] / n_h, output.species_cm3[idx(S::kHeII)] / n_h,
              ledger.radiative_loss_erg, ledger.heating_gain_erg);

  require(output.uv_background_lookups == 1U, "one UVB table read per cell solve");
  // Without reuse every Newton iteration costs one evaluation per unknown plus
  // one (species + energy + 1), and the initial step estimate costs one.
  const std::uint64_t per_iteration = solver.speciesCount() + 2U;
  require(output.rate_evaluations < 1U + per_iteration * ledger.newton_iterations,
          "start-of-step rates are reused");

  requireClose(output.specific_internal_energy_erg_g, 2629426578262.7661, 2629426578262.7661, "thermal energy");
  requireClose(output.species_cm3[idx(S::kHII)] / n_h, 0.99976730108501, 1.0, "H+ fraction");
  requireClose(output.species_cm3[idx(S::kHeII)] / n_h, 0.080413851908151632, 1.0, "He+ fraction");
  requireClose(ledger.radiative_loss_erg, 4.4894793353205081e-18, 4.4894793353205081e-18, "radiative loss");
  requireClose(ledger.heating_gain_erg, 1.1740656084866376e-15, 1.1740656084866376e-15, "heating gain");
  return 0;
}
