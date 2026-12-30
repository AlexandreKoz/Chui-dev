// A25 (BAR-C03), what v10 asks of the switching: conservative and hysteretic,
// never by temperature alone, history kept through switching. The thresholds
// are the defaults: T 3000 K, n_H 1 cm^-3, hysteresis 0.3.
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/stage_transaction.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_source_stage.hpp"
#include "../support/test_require.hpp"

namespace {

namespace core = cosmosim::core;
namespace physics = cosmosim::physics;
using S = physics::ChemicalSpecies;

constexpr std::uint8_t k_detailed = physics::k_chemistry_tag_detailed;
constexpr std::uint8_t k_hybrid = physics::k_chemistry_tag_hybrid;
constexpr double k_year_s = 3.15576e7;

physics::CompositionLayout layout() {
  return physics::CompositionLayout::make({.network = physics::CompositionNetworkKind::kDetailedCarbonOxygen});
}

std::size_t lane(S species) { return layout().speciesLane(static_cast<std::size_t>(species)); }

physics::ThermochemistryOperatorConfig config() {
  physics::ThermochemistryOperatorConfig c;
  c.solver.backend = physics::ThermochemistryBackend::kFixedDetailed;
  c.solver.allow_unqualified_rates = true;
  c.units.density_code_to_cgs = 1.6726e-24;  // code density 1 ~ n_H 0.76
  c.units.velocity_code_to_cm_s = 1.0e5;
  c.units.length_code_to_cm = 3.0857e21;
  c.units.mass_code_to_g = 1.989e33;
  c.adaptive.enabled = true;
  return c;
}

// One gas cell at about the given temperature and hydrogen density.
core::SimulationState cell(double temperature_k, double n_h_cm3, std::uint8_t tag) {
  core::SimulationState state;
  state.resizeCells(1);
  state.gas_cells.gas_cell_id[0] = 77U;
  state.cells.mass_code[0] = 1.0;
  state.gas_cells.density_code[0] = n_h_cm3 / 0.76;
  // u[(km/s)^2] = T k / ((gamma - 1) mu m_u 1e10), mu = 1.22
  state.gas_cells.internal_energy_code[0] = temperature_k / 98.0;
  state.gas_cells.temperature_code[0] = temperature_k;
  state.gas_cells.metal_mass_code[0] = 0.0134;
  physics::enableGasComposition(state, layout(), {});
  state.gas_composition.mean_molecular_weight[0] = 1.22;
  state.gas_composition.chemistry_model_tag[0] = tag;
  state.gas_composition.model_dwell_years[0] = 5.0e6;
  return state;
}

physics::ChemistryFidelityDecision decide(const core::SimulationState& state,
                                          const physics::ThermochemistryOperatorConfig& c = config()) {
  const physics::ThermochemistryOperator chemistry(c, layout());
  const physics::SourceInterval interval{.physical_seconds = 100.0 * k_year_s, .evaluation_scale_factor = 1.0};
  return chemistry.decideChemistryFidelity(state, interval, 0U);
}

void testNeverByTemperatureAlone() {
  // Cold but diffuse stays reduced; hot but dense stays detailed.
  CHUI_REQUIRE(decide(cell(100.0, 1.0e-3, k_hybrid)).tag == k_hybrid);
  CHUI_REQUIRE(decide(cell(1.0e5, 100.0, k_detailed)).tag == k_detailed);
  // Both together switch.
  CHUI_REQUIRE(decide(cell(100.0, 100.0, k_hybrid)).promoted);
  CHUI_REQUIRE(decide(cell(1.0e5, 1.0e-3, k_detailed)).demoted);
}

void testHysteresis() {
  // Between T (1 - h) and T (1 + h) a cell keeps the fidelity it has.
  for (const double temperature : {2500.0, 3500.0}) {
    CHUI_REQUIRE(decide(cell(temperature, temperature < 3000.0 ? 100.0 : 1.0e-3, k_hybrid)).tag == k_hybrid);
    CHUI_REQUIRE(decide(cell(temperature, 1.0e-3, k_detailed)).tag == k_detailed);
  }
  // The same between n_H (1 - h) and n_H (1 + h).
  CHUI_REQUIRE(decide(cell(100.0, 1.1, k_hybrid)).tag == k_hybrid);
  CHUI_REQUIRE(decide(cell(1.0e5, 0.9, k_detailed)).tag == k_detailed);
}

void testConservative() {
  // Demotion waits for the dwell time, promotion does not.
  auto fresh = cell(1.0e5, 1.0e-3, k_detailed);
  fresh.gas_composition.model_dwell_years[0] = 0.0;
  const auto held = decide(fresh);
  CHUI_REQUIRE(held.tag == k_detailed && held.held_by_dwell && !held.demoted);
  auto cold = cell(100.0, 100.0, k_hybrid);
  cold.gas_composition.model_dwell_years[0] = 0.0;
  CHUI_REQUIRE(decide(cold).promoted);
  // A molecular indicator alone keeps a hot, diffuse cell detailed.
  auto molecular = cell(1.0e5, 1.0e-3, k_detailed);
  molecular.gas_composition.setValue(lane(S::kH2), 0, 0.01);
  CHUI_REQUIRE(decide(molecular).tag == k_detailed);
}

void advance(core::SimulationState& state) {
  const physics::ThermochemistryOperator chemistry(config(), layout());
  physics::BaryonicSourceStage stage(chemistry, {});
  const physics::SourceInterval interval{.physical_seconds = 100.0 * k_year_s, .evaluation_scale_factor = 1.0};
  core::StageTransaction transaction("test.chemistry_switching", nullptr);
  CHUI_REQUIRE(transaction.prepare([&] { stage.prepare(state, interval, {}); }));
  CHUI_REQUIRE(transaction.validate(true, core::StageRejectionKind::kNone, {}));
  (void)transaction.commit([&] { (void)stage.commit(state); });
}

// The molecular and singly ionized carbon of a cell survive demotion and are
// what a later promotion starts from.
void testHistoryKept() {
  auto state = cell(1.0e5, 1.0e-3, k_detailed);
  auto& composition = state.gas_composition;
  const double carbon = composition.value(layout().elementLane(physics::ChemicalElement::kC), 0);
  CHUI_REQUIRE(carbon > 0.0);
  const double co = 1.0e-8 * carbon;  // below the demotion bound
  composition.setValue(lane(S::kCO), 0, co);
  composition.setValue(lane(S::kCII), 0, carbon - co);
  advance(state);
  CHUI_REQUIRE(composition.chemistry_model_tag[0] == k_hybrid);
  CHUI_REQUIRE(composition.model_dwell_years[0] == 0.0);
  CHUI_REQUIRE(composition.value(lane(S::kCO), 0) == co);
  CHUI_REQUIRE(composition.value(lane(S::kCII), 0) == carbon - co);
  advance(state);  // one more reduced interval
  CHUI_REQUIRE(composition.value(lane(S::kCO), 0) == co);
  CHUI_REQUIRE(composition.value(lane(S::kCII), 0) == carbon - co);
  state.gas_cells.internal_energy_code[0] = 100.0 / 98.0;
  state.gas_cells.density_code[0] = 100.0 / 0.76;
  CHUI_REQUIRE(decide(state).promoted);
}

// A reduced cell still stores its C+, so it keeps the C+ electrons (NL97): they
// are what starts the ionization of hot neutral gas.
void testReducedCellKeepsCarbonElectrons() {
  auto detailed = cell(1.0e5, 1.0e-2, k_detailed);
  detailed.gas_composition.model_dwell_years[0] = 0.0;  // held detailed by the dwell time
  auto reduced = cell(1.0e5, 1.0e-2, k_hybrid);
  auto adaptive = config();
  adaptive.adaptive.minimum_dwell_years = 1.0e6;
  for (core::SimulationState* state : {&detailed, &reduced}) {
    const physics::ThermochemistryOperator chemistry(adaptive, layout());
    physics::BaryonicSourceStage stage(chemistry, {});
    const physics::SourceInterval interval{.physical_seconds = 1000.0 * k_year_s, .evaluation_scale_factor = 1.0};
    core::StageTransaction transaction("test.chemistry_switching", nullptr);
    CHUI_REQUIRE(transaction.prepare([&] { stage.prepare(*state, interval, {}); }));
    CHUI_REQUIRE(transaction.validate(true, core::StageRejectionKind::kNone, {}));
    (void)transaction.commit([&] { (void)stage.commit(*state); });
  }
  CHUI_REQUIRE(detailed.gas_composition.chemistry_model_tag[0] == k_detailed);
  CHUI_REQUIRE(reduced.gas_composition.chemistry_model_tag[0] == k_hybrid);
  const double h_plus = detailed.gas_composition.value(lane(S::kHII), 0);
  CHUI_REQUIRE(h_plus > 0.0);
  CHUI_REQUIRE(std::abs(reduced.gas_composition.value(lane(S::kHII), 0) - h_plus) <= 0.01 * h_plus);
}

}  // namespace

int main() {
  testNeverByTemperatureAlone();
  testHysteresis();
  testConservative();
  testHistoryKept();
  testReducedCellKeepsCarbonElectrons();
  return 0;
}
