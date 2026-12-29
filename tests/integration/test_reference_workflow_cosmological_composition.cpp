// A16 (A18 leftover): a fresh cosmological run driven through the workflow must
// create its composition with the residual electrons of the start, not as
// neutral gas. The workflow reaches this through the collective pre-step
// composition admission in hydro_amr_runtime.cpp.
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "reference_workflow_hydro_test_fixture.hpp"
#include "../support/test_temp_workspace.hpp"

int main() {
#if !COSMOSIM_ENABLE_HDF5
  return 77;
#else
  namespace core = cosmosim::core;
  namespace physics = cosmosim::physics;
  namespace fixture = cosmosim::test::workflow_hydro_fixture;
  constexpr std::array<std::uint32_t, fixture::k_cell_count> rows{{0, 1, 2, 3, 4, 5, 6, 7}};

  const std::string deck = fixture::makeConfigText("a16_cosmological_composition") +
      "\n[physics]\nenable_cooling = true\nthermochemistry_backend = fixed_hybrid\n"
      "thermochemistry_allow_unqualified_rates = true\nmetal_species_mode = core_elements\n"
      "uv_background_model = none\n";
  const auto frozen = core::loadFrozenConfigFromString(deck, "a16_cosmological_composition");
  const auto state = fixture::makeState(rows);
  auto workspace = cosmosim::test_support::TestTempWorkspace::createUniqueDirectory(
      "reference_workflow_cosmological_composition");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const auto report = runner.run(
      workspace.root(), cosmosim::workflows::ReferenceWorkflowOptions{
                            .write_outputs = true, .initial_state_override = &state, .max_steps_override = 1});
  const auto restart = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);

  const core::CosmologyConfig& c = frozen.config.cosmology;
  const double x_e = 1.2e-5 * std::sqrt(c.omega_matter) / (c.hubble_param * c.omega_baryon);
  const auto layout = physics::CompositionLayout::make(
      physics::compositionLayoutRequestFromConfig(frozen.config.physics));
  const auto restored = physics::buildRestoredGasComposition(restart.state, layout, nullptr);
  if (!restored.has_value() || report.completed_steps != 1U) {
    std::fprintf(stderr, "no checkpointed composition, or completed_steps=%llu\n",
                 static_cast<unsigned long long>(report.completed_steps));
    return 1;
  }
  const auto& composition = restored->sidecar;
  int failures = 0;
  for (std::uint32_t row = 0; row < fixture::k_cell_count; ++row) {
    const double hydrogen =
        composition.value(layout.elementLane(physics::ChemicalElement::kH), row);
    const double ionized = composition.value(
        layout.speciesLane(static_cast<std::size_t>(physics::ChemicalSpecies::kHII)), row);
    // The gas is too tenuous to recombine measurably in this one short step.
    if (!(std::abs(ionized / hydrogen - x_e) <= 1.0e-3 * x_e)) {
      std::fprintf(stderr, "row %u: HII/H = %.6e, expected %.6e\n", row, ionized / hydrogen, x_e);
      ++failures;
    }
  }
  std::printf("A16 cosmological start through the workflow: x_e expected %.6e\n", x_e);
  return failures == 0 ? 0 : 1;
#endif
}
