// A24: the patch-path hydro sweep admits the composition transport delta buffer
// (lanes x cells doubles) before it fills it. The run owns its governor, so the
// test observes the reservations by wrapping MemoryGovernor::reserve at link
// time (GNU ld --wrap, see CMakeLists.txt).
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/composition_transport.hpp"
#include "reference_workflow_hydro_test_fixture.hpp"
#include "../support/test_temp_workspace.hpp"

namespace core = cosmosim::core;

namespace {
std::vector<std::uint64_t> g_delta_requests;
}

extern "C" core::MemoryReservation __real__ZN8cosmosim4core14MemoryGovernor7reserveENS0_11MemoryClassEmSt17basic_string_viewIcSt11char_traitsIcEE(
    core::MemoryGovernor*, core::MemoryClass, std::uint64_t, std::string_view);

extern "C" core::MemoryReservation __wrap__ZN8cosmosim4core14MemoryGovernor7reserveENS0_11MemoryClassEmSt17basic_string_viewIcSt11char_traitsIcEE(
    core::MemoryGovernor* governor, core::MemoryClass memory_class, std::uint64_t bytes, std::string_view owner) {
  if (owner == "hydro.amr.composition_delta_buffer") g_delta_requests.push_back(bytes);
  return __real__ZN8cosmosim4core14MemoryGovernor7reserveENS0_11MemoryClassEmSt17basic_string_viewIcSt11char_traitsIcEE(
      governor, memory_class, bytes, owner);
}

int main() {
#if !COSMOSIM_ENABLE_HDF5
  return 77;
#else
  namespace physics = cosmosim::physics;
  namespace fixture = cosmosim::test::workflow_hydro_fixture;
  constexpr std::array<std::uint32_t, fixture::k_cell_count> rows{{0, 1, 2, 3, 4, 5, 6, 7}};

  const std::string deck = fixture::makeConfigText("a24_composition_delta") +
      "\n[physics]\nenable_cooling = true\nthermochemistry_backend = fixed_hybrid\n"
      "thermochemistry_allow_unqualified_rates = true\nmetal_species_mode = core_elements\n"
      "uv_background_model = none\n[cosmology]\nbox_size = 1.0 mpc\n";
  const auto frozen = core::loadFrozenConfigFromString(deck, "a24_composition_delta");
  auto state = fixture::makeState(rows);
  // Explicit geometry for the fixture's 2x2x2 unit patch selects the patch path.
  state.patches.extent_x_comoving[0] = state.patches.extent_y_comoving[0] = state.patches.extent_z_comoving[0] = 1.0;
  state.patches.cell_dim_x[0] = state.patches.cell_dim_y[0] = state.patches.cell_dim_z[0] = 2U;
  auto workspace = cosmosim::test_support::TestTempWorkspace::createUniqueDirectory("composition_delta_admission");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const auto report = runner.run(
      workspace.root(), cosmosim::workflows::ReferenceWorkflowOptions{
                            .write_outputs = false, .initial_state_override = &state, .max_steps_override = 1});

  const std::uint64_t expected = physics::CompositionFluxAccumulator::deltaBufferBytes(
      physics::CompositionLayout::make(physics::compositionLayoutRequestFromConfig(frozen.config.physics))
          .descriptor().lane_count,
      fixture::k_cell_count);
  if (report.completed_steps != 1U || g_delta_requests.empty()) {
    std::fprintf(stderr, "steps=%llu composition delta reservations=%zu\n",
                 static_cast<unsigned long long>(report.completed_steps), g_delta_requests.size());
    return 1;
  }
  for (const std::uint64_t bytes : g_delta_requests) {
    if (bytes != expected) {
      std::fprintf(stderr, "reserved %llu, delta buffer is %llu\n", static_cast<unsigned long long>(bytes),
                   static_cast<unsigned long long>(expected));
      return 1;
    }
  }
  return 0;
#endif
}
