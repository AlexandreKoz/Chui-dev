#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <utility>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/physics/effective_multiphase_ism.hpp"

namespace {

bool nearlyEqual(double a, double b, double tolerance = 1.0e-8) {
  return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

cosmosim::physics::EffectiveMultiphaseEosTable makeTable(double q_eos = 0.3) {
  cosmosim::core::PhysicsConfig physics;
  physics.sf_effective_q_eos = q_eos;
  physics.sf_effective_eos_table_bins = 128;
  physics.sf_effective_eos_max_density_ratio = 1.0e5;
  physics.sf_effective_supernova_specific_energy_code = 1.0e5;
  const auto units = cosmosim::core::makeUnitSystem("kpc", "msun", "km_s");
  return cosmosim::physics::EffectiveMultiphaseEosTable(
      cosmosim::physics::makeEffectiveMultiphaseEosConfig(physics),
      units,
      cosmosim::physics::makeEffectiveIsmReferenceCoolingProvider(physics));
}

void testThresholdAndDensityScaling() {
  const auto table = makeTable();
  assert(table.thresholdDensityPhysCode() > 0.0);
  assert(table.thresholdDensityCgs() > 0.0);
  const auto below = table.lookup(0.99 * table.thresholdDensityPhysCode());
  assert(!below.above_threshold);
  const auto threshold = table.lookup(table.thresholdDensityPhysCode());
  const auto dense = table.lookup(100.0 * table.thresholdDensityPhysCode());
  assert(threshold.above_threshold && threshold.valid);
  assert(dense.above_threshold && dense.valid);
  assert(nearlyEqual(
      dense.entry.star_formation_timescale_code,
      threshold.entry.star_formation_timescale_code / 10.0,
      2.0e-3));
  assert(dense.entry.cold_mass_fraction >= 0.0 && dense.entry.cold_mass_fraction <= 1.0);
  assert(dense.entry.pressure_phys_code > 0.0);
  assert(dense.entry.signal_speed_squared_code > 0.0);
}

void testTableDeterminismMonotonicityAndDerivative() {
  const auto first = makeTable();
  const auto second = makeTable();
  assert(first.tableHash() == second.tableHash());
  assert(!first.tableHashHex().empty());
  const auto entries = first.entries();
  assert(entries.size() == 128U);
  for (std::size_t i = 0; i < entries.size(); ++i) {
    assert(entries[i].valid);
    assert(entries[i].cold_mass_fraction >= 0.0 && entries[i].cold_mass_fraction <= 1.0);
    assert(entries[i].pressure_phys_code > 0.0);
    assert(entries[i].signal_speed_squared_code > 0.0);
    if (i > 0U) {
      assert(entries[i].density_phys_code > entries[i - 1U].density_phys_code);
      assert(entries[i].pressure_phys_code >= entries[i - 1U].pressure_phys_code);
    }
  }
  const std::size_t mid = entries.size() / 2U;
  const double finite_difference =
      (entries[mid + 1U].pressure_phys_code - entries[mid - 1U].pressure_phys_code) /
      (entries[mid + 1U].density_phys_code - entries[mid - 1U].density_phys_code);
  assert(nearlyEqual(entries[mid].signal_speed_squared_code, finite_difference, 0.08));
}

void testQeosLimitsAndThresholdContinuity() {
  const auto iso = makeTable(0.0);
  const auto softened = makeTable(0.3);
  const auto full = makeTable(1.0);
  const double density = 10.0 * iso.thresholdDensityPhysCode();
  const auto a = iso.lookup(density);
  const auto b = softened.lookup(density);
  const auto c = full.lookup(density);
  assert(a.valid && b.valid && c.valid);
  const double lo = std::min(a.entry.specific_internal_energy_eff_code,
                             c.entry.specific_internal_energy_eff_code);
  const double hi = std::max(a.entry.specific_internal_energy_eff_code,
                             c.entry.specific_internal_energy_eff_code);
  assert(b.entry.specific_internal_energy_eff_code >= lo);
  assert(b.entry.specific_internal_energy_eff_code <= hi);
  const auto just_above = softened.lookup(
      softened.thresholdDensityPhysCode() * (1.0 + 1.0e-8));
  assert(just_above.valid);
  const double u_iso = softened.specificInternalEnergyFromTemperatureCode(
      softened.config().isothermal_temperature_k,
      softened.config().mean_molecular_weight_ionized);
  assert(nearlyEqual(just_above.entry.specific_internal_energy_eff_code, u_iso, 2.0e-3));
}

void testHydroClosureAndEnergyLedger() {
  auto table = makeTable();
  const double rho_phys = 10.0 * table.thresholdDensityPhysCode();
  const auto equilibrium = table.lookup(rho_phys);
  assert(equilibrium.valid);
  cosmosim::physics::EffectiveIsmThermodynamicClosure closure(std::move(table));

  cosmosim::hydro::HydroPrimitiveState primitive;
  primitive.rho_comoving = rho_phys;
  primitive.specific_internal_energy_code = 0.5 * equilibrium.entry.specific_internal_energy_eff_code;
  primitive.pressure_comoving = (5.0 / 3.0 - 1.0) * primitive.rho_comoving *
      primitive.specific_internal_energy_code;
  primitive.signal_speed_squared_code = (5.0 / 3.0) * primitive.pressure_comoving /
      primitive.rho_comoving;
  const auto conserved = cosmosim::hydro::HydroCoreSolver::conservedFromPrimitive(primitive, 5.0 / 3.0);
  const auto result = closure.evaluate(0U, conserved, primitive, 1.0, 0.0);
  assert(result.valid && result.uses_effective_ism);
  assert(nearlyEqual(result.target_specific_internal_energy_code,
                     equilibrium.entry.specific_internal_energy_eff_code, 2.0e-3));
  assert(result.signal_speed_squared_code > 0.0);

  cosmosim::physics::EffectiveIsmEnergyRelaxationSource source(closure);
  cosmosim::hydro::HydroSourceContext context{
      .update = cosmosim::hydro::HydroUpdateContext{.dt_code = 0.25, .scale_factor = 1.0},
      .redshift = 0.0};
  // Audit F7 contract: the ledger integrates over the authoritative volume.
  context.cell_volume_comoving = 1.0;
  const auto delta = source.sourceForCell(0U, conserved, primitive, context);
  assert(delta.total_energy_density_comoving > 0.0);
  const auto ledger = source.ledger();
  assert(ledger.adjusted_cell_count == 1U);
  assert(ledger.energy_added_code > 0.0);
  assert(ledger.energy_removed_code == 0.0);
  assert(nearlyEqual(ledger.net_energy_adjustment_code, ledger.energy_added_code));

  auto hot = primitive;
  hot.specific_internal_energy_code = equilibrium.entry.specific_internal_energy_eff_code * 3.0;
  hot.pressure_comoving = (5.0 / 3.0 - 1.0) * hot.rho_comoving * hot.specific_internal_energy_code;
  hot.signal_speed_squared_code = (5.0 / 3.0) * hot.pressure_comoving / hot.rho_comoving;
  const auto hot_conserved = cosmosim::hydro::HydroCoreSolver::conservedFromPrimitive(hot, 5.0 / 3.0);
  const auto hot_result = closure.evaluate(0U, hot_conserved, hot, 1.0, 0.0);
  assert(!hot_result.uses_effective_ism);
  assert(nearlyEqual(hot_result.pressure_comoving, hot.pressure_comoving));
}

void testClosureSharesReadOnlyTable() {
  auto table = std::make_shared<const cosmosim::physics::EffectiveMultiphaseEosTable>(
      makeTable());
  cosmosim::physics::EffectiveIsmThermodynamicClosure closure(table);
  assert(&closure.table() == table.get());
  assert(closure.table().tableHash() == table->tableHash());
}

// A tabulated (TREECOOL) UV background gives ionization and heating rates per
// ion, which this z = 0 hot-phase reference cannot use: it applies no UV
// heating instead of refusing at startup.
void testReferenceCoolingWithTabulatedUvBackground() {
  cosmosim::core::PhysicsConfig physics;
  physics.uv_background_model = cosmosim::core::UvBackgroundModel::kTreecoolTable;
  const auto provider = cosmosim::physics::makeEffectiveIsmReferenceCoolingProvider(physics);
  const auto rates = provider.lookupRates(cosmosim::physics::CoolingRateQuery{
      .temperature_k = 1.0e6, .hydrogen_number_density_cgs = 0.1, .metallicity_mass_fraction = 0.0, .redshift = 0.0});
  assert(rates.heating_rate_erg_cm3_s == 0.0);
  assert(rates.cooling_rate_erg_cm3_s > 0.0);
}

// Springel & Hernquist (2003), Figure 1: mass-weighted effective temperature
// against density over the threshold, read from the figure's vector curve. The
// figure has no softening (q_EOS = 1) and t* = 2.1 Gyr; the energy, cooling and
// threshold are the code defaults.
void testDefaultModelFollowsSpringelHernquistFigure1() {
  cosmosim::core::PhysicsConfig physics;
  physics.sf_effective_q_eos = 1.0;
  const auto units = cosmosim::core::makeUnitSystem("kpc", "msun", "km_s");
  physics.sf_effective_t_star_at_threshold_code = 2.1 * 3.15576e16 / units.timeSiPerCode();
  const cosmosim::physics::EffectiveMultiphaseEosTable table(
      cosmosim::physics::makeEffectiveMultiphaseEosConfig(physics),
      units,
      cosmosim::physics::makeEffectiveIsmReferenceCoolingProvider(physics));
  const double u_1e4 = table.specificInternalEnergyFromTemperatureCode(
      1.0e4, table.config().mean_molecular_weight_ionized);
  bool within = true;
  for (const auto& [ratio, figure_k] : {std::pair{1.0e1, 9.78e4}, std::pair{1.0e2, 3.16e5},
                                        std::pair{1.0e3, 7.19e5}, std::pair{1.0e4, 9.94e5},
                                        std::pair{1.0e5, 7.67e5}}) {
    const auto point = table.lookup(ratio * table.thresholdDensityPhysCode());
    assert(point.valid);
    const double temperature_k = 1.0e4 * point.entry.specific_internal_energy_eff_code / u_1e4;
    const double error_dex = std::log10(temperature_k / figure_k);
    std::printf("density/threshold %8.0f  T_eff %.3g K  figure %.3g K  error %+.3f dex\n",
                ratio, temperature_k, figure_k, error_dex);
    within = within && std::abs(error_dex) < 0.1;
  }
  std::fflush(stdout);
  assert(within);
}

// A14: the table is reserved before it is built and stays reserved while owned.
void testTableIsAdmitted() {
  cosmosim::core::PhysicsConfig physics;
  const auto config = cosmosim::physics::makeEffectiveMultiphaseEosConfig(physics);
  const auto units = cosmosim::core::makeUnitSystem("kpc", "msun", "km_s");
  const auto provider = cosmosim::physics::makeEffectiveIsmReferenceCoolingProvider(physics);
  const std::uint64_t bytes = cosmosim::physics::effectiveMultiphaseEosTableBytes(config.table_bins);
  assert(bytes >= config.table_bins * sizeof(cosmosim::physics::EffectiveMultiphaseEosEntry));
  const auto live = [](const cosmosim::core::MemoryGovernor& governor) {
    const auto snapshot = governor.snapshot();
    return snapshot.reserved_bytes + snapshot.committed_bytes;
  };
  cosmosim::core::MemoryGovernor governor;
  auto table = cosmosim::physics::makeAdmittedEffectiveMultiphaseEosTable(config, units, provider, &governor);
  auto second_owner = table;
  table.reset();
  assert(live(governor) == bytes);
  assert(second_owner->entries().size() == config.table_bins);
  second_owner.reset();
  assert(live(governor) == 0U);
  cosmosim::core::MemoryGovernor small{cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = bytes - 1U}};
  bool refused = false;
  try {
    (void)cosmosim::physics::makeAdmittedEffectiveMultiphaseEosTable(config, units, provider, &small);
  } catch (const cosmosim::core::MemoryAdmissionError&) {
    refused = true;
  }
  assert(refused);
}

}  // namespace

int main() {
  testDefaultModelFollowsSpringelHernquistFigure1();
  testReferenceCoolingWithTabulatedUvBackground();
  testThresholdAndDensityScaling();
  testTableDeterminismMonotonicityAndDerivative();
  testQeosLimitsAndThresholdContinuity();
  testHydroClosureAndEnergyLedger();
  testClosureSharesReadOnlyTable();
  testTableIsAdmitted();
  return 0;
}
