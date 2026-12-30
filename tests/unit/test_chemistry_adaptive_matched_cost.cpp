// A25 (BAR-C03) item 5: adaptive chemistry against the fixed detailed network
// on the same cells and intervals. A recorded measurement: it prints the error
// and the cost. It asserts no accuracy bound, because the specification gives
// none; it only requires that both runs complete, that the adaptive run used
// both fidelities and that every difference is finite.
// Arguments: [intervals] [timing passes]. The registered test makes 5 and 1 to
// stay short; the table in docs/swarm/orders/a25.md is from `20 3`.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/stage_transaction.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_source_stage.hpp"
#include "../support/test_require.hpp"

namespace {

namespace core = cosmosim::core;
namespace physics = cosmosim::physics;
using S = physics::ChemicalSpecies;

constexpr std::size_t k_side = 32U;  // densities x temperatures
constexpr std::size_t k_cells = k_side * k_side;
constexpr double k_interval_years = 1.0e3;

physics::CompositionLayout layout() {
  return physics::CompositionLayout::make({.network = physics::CompositionNetworkKind::kDetailedCarbonOxygen});
}

physics::ThermochemistryOperatorConfig config(bool adaptive) {
  physics::ThermochemistryOperatorConfig c;
  c.solver.backend = physics::ThermochemistryBackend::kFixedDetailed;
  c.solver.allow_unqualified_rates = true;
  c.units.density_code_to_cgs = 1.6726e-24;
  c.units.velocity_code_to_cm_s = 1.0e5;
  c.units.length_code_to_cm = 3.0857e21;
  c.units.mass_code_to_g = 1.989e33;
  c.adaptive.enabled = adaptive;
  return c;
}

// A fixed grid of states, n_H from 1e-2 to 1e3 cm^-3 and T from 30 to 1e5 K.
core::SimulationState makeState() {
  core::SimulationState state;
  state.resizeCells(k_cells);
  for (std::size_t r = 0; r < k_cells; ++r) {
    const double n_h = std::pow(10.0, -2.0 + 5.0 * static_cast<double>(r % k_side) / (k_side - 1U));
    const double temperature = 30.0 * std::pow(1.0e5 / 30.0, static_cast<double>(r / k_side) / (k_side - 1U));
    state.gas_cells.gas_cell_id[r] = 1U + r;
    state.cells.mass_code[r] = 1.0;
    state.gas_cells.density_code[r] = n_h / 0.76;
    state.gas_cells.internal_energy_code[r] = temperature / 98.0;
    state.gas_cells.temperature_code[r] = temperature;
    state.gas_cells.metal_mass_code[r] = 0.0134;
  }
  physics::enableGasComposition(state, layout(), {});
  for (std::size_t r = 0; r < k_cells; ++r) {
    state.gas_composition.mean_molecular_weight[r] = 1.22;
    state.gas_composition.model_dwell_years[r] = 5.0e6;  // past the minimum dwell, free to demote
  }
  return state;
}

struct Result {
  core::SimulationState state;
  double seconds = 0.0;
  std::uint64_t substeps = 0U;
  std::uint64_t newton = 0U;
  std::uint64_t reduced_cell_intervals = 0U;
};

Result run(bool adaptive, std::size_t intervals) {
  Result result;
  result.state = makeState();
  const physics::ThermochemistryOperator chemistry(config(adaptive), layout());
  const physics::SourceInterval interval{.physical_seconds = k_interval_years * 3.15576e7,
                                         .evaluation_scale_factor = 1.0};
  for (std::size_t i = 0; i < intervals; ++i) {
    physics::BaryonicSourceStage stage(chemistry, {});
    core::StageTransaction transaction("test.chemistry_matched_cost", nullptr);
    const auto begin = std::chrono::steady_clock::now();
    CHUI_REQUIRE(transaction.prepare([&] { stage.prepare(result.state, interval, {}); }));
    CHUI_REQUIRE(transaction.validate(true, core::StageRejectionKind::kNone, {}));
    (void)transaction.commit([&] { (void)stage.commit(result.state); });
    result.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const physics::BaryonicSourceStageReport& report = stage.lastCommittedReport();
    result.substeps += report.chemistry.accepted_substeps;
    result.newton += report.chemistry.newton_iterations;
    result.reduced_cell_intervals += report.adaptive.hybrid_cells;
  }
  return result;
}

void print(const char* name, std::vector<double> difference) {
  double sum = 0.0;
  for (const double d : difference) {
    CHUI_REQUIRE(std::isfinite(d));
    sum += d;
  }
  std::sort(difference.begin(), difference.end());
  std::printf("%-34s mean %.3e  median %.3e  p99 %.3e  max %.3e\n", name, sum / difference.size(),
              difference[difference.size() / 2U], difference[difference.size() * 99U / 100U], difference.back());
}

}  // namespace

int main(int argc, char** argv) {
  const std::size_t intervals = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 5U;
  const int passes = argc > 2 ? std::atoi(argv[2]) : 1;
  CHUI_REQUIRE(intervals > 0U && passes > 0);
  // Alternate the order and keep the fastest pass, against timing noise.
  Result fixed = run(false, intervals);
  Result adaptive = run(true, intervals);
  for (int pass = 1; pass < passes; ++pass) {
    fixed.seconds = std::min(fixed.seconds, run(false, intervals).seconds);
    adaptive.seconds = std::min(adaptive.seconds, run(true, intervals).seconds);
  }
  std::vector<double> energy, electrons, h2, co;
  const auto species = [](const core::SimulationState& s, S which, std::size_t r) {
    return s.gas_composition.value(layout().speciesLane(static_cast<std::size_t>(which)), r);
  };
  for (std::size_t r = 0; r < k_cells; ++r) {
    const double u_fixed = fixed.state.gas_cells.internal_energy_code[r];
    energy.push_back(std::abs(adaptive.state.gas_cells.internal_energy_code[r] - u_fixed) / u_fixed);
    const double hydrogen = fixed.state.gas_composition.value(
        layout().elementLane(physics::ChemicalElement::kH), r);
    const double carbon = fixed.state.gas_composition.value(
        layout().elementLane(physics::ChemicalElement::kC), r);
    // Mass fractions of the element held in H+, H2 and CO.
    electrons.push_back(std::abs(species(adaptive.state, S::kHII, r) - species(fixed.state, S::kHII, r)) / hydrogen);
    h2.push_back(std::abs(species(adaptive.state, S::kH2, r) - species(fixed.state, S::kH2, r)) / hydrogen);
    co.push_back(std::abs(species(adaptive.state, S::kCO, r) - species(fixed.state, S::kCO, r)) / carbon);
  }
  CHUI_REQUIRE(adaptive.reduced_cell_intervals > 0U);
  CHUI_REQUIRE(adaptive.reduced_cell_intervals < k_cells * intervals);
  std::printf("cells %zu, intervals %zu of %.0f yr, reduced cell-intervals %llu of %zu\n", k_cells, intervals,
              k_interval_years, static_cast<unsigned long long>(adaptive.reduced_cell_intervals),
              k_cells * intervals);
  print("internal energy, relative", energy);
  print("H+ fraction of hydrogen, absolute", electrons);
  print("H2 fraction of hydrogen, absolute", h2);
  print("CO fraction of carbon, absolute", co);
  for (const auto& [name, result] : {std::pair<const char*, const Result*>{"fixed detailed", &fixed},
                                     {"adaptive", &adaptive}}) {
    std::printf("%-16s seconds %.4f  accepted substeps %llu  newton iterations %llu\n", name, result->seconds,
                static_cast<unsigned long long>(result->substeps), static_cast<unsigned long long>(result->newton));
  }
  return 0;
}
