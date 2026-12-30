// A24: memory the workflow builds after loading is reserved before it is
// allocated, and each reservation covers the real bytes.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "../support/test_require.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/workflows/gravity_runtime.hpp"

namespace {

std::string deck(const std::string& run_name, double t_end, int steps) {
  std::ostringstream out;
  out << "schema_version = 1\n\n[mode]\nmode = zoom_in\nic_file = generated\nzoom_high_res_region = false\n\n"
         "[numerics]\ntime_begin_code = 0.01\ntime_end_code = "
      << t_end << "\nmax_global_steps = " << steps
      << "\nhierarchical_max_rung = 0\ngravity_softening_gas = 2.0 kpc\n"
         "treepm_pm_grid = 9\ntreepm_asmth_cells = 1.75\ntreepm_rcut_cells = 3.9\n"
         "treepm_allow_diagnostic_naive_dft = true\n\n[output]\nrun_name = "
      << run_name
      << "\noutput_directory = integration_outputs\noutput_stem = snapshot\nrestart_stem = restart\n"
         "write_restarts = true\nrestart_interval_steps = 1\n";
  return out.str();
}

// The value of `key` in the first event of `kind`.
std::uint64_t eventValue(const std::filesystem::path& events, const std::string& kind, const std::string& key) {
  std::ifstream in(events);
  std::stringstream buffer;
  buffer << in.rdbuf();
  const std::string text = buffer.str();
  const auto event = text.find(kind);
  CHUI_REQUIRE(event != std::string::npos);
  const auto name = text.find('"' + key + '"', event);
  CHUI_REQUIRE(name != std::string::npos);
  const auto digit = text.find_first_of("0123456789", name + key.size() + 2U);
  return std::stoull(text.substr(digit));
}

void checkEvents(const std::filesystem::path& events) {
  const auto admitted = eventValue(events, "memory.startup_snapshot", "admitted_baseline_bytes");
  const auto measured = eventValue(events, "memory.startup_snapshot", "measured_state_bytes");
  std::printf("startup: admitted=%llu measured=%llu\n",
      static_cast<unsigned long long>(admitted), static_cast<unsigned long long>(measured));
  CHUI_REQUIRE(measured <= admitted);
}

void softeningLane() {
  auto config = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  config.numerics.gravity_softening_kpc_comoving = 1.0;
  config.numerics.gravity_softening_gas_kpc_comoving = 2.0;
  cosmosim::core::SimulationState state;
  state.resizeParticles(1000U);

  cosmosim::core::MemoryGovernor small(cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = 100U});
  bool refused = false;
  try {
    cosmosim::workflows::initializeGravityState(state, config, &small);
  } catch (const cosmosim::core::MemoryAdmissionError&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(state.particle_sidecar.gravity_softening_comoving.empty());

  cosmosim::core::MemoryGovernor governor;
  cosmosim::workflows::initializeGravityState(state, config, &governor);
  CHUI_REQUIRE(state.particle_sidecar.gravity_softening_comoving.size() == 1000U);
  CHUI_REQUIRE(governor.snapshot().baseline_owned_bytes >=
                    state.particle_sidecar.gravity_softening_comoving.capacity() * sizeof(double));
}

}  // namespace

int main() {
  softeningLane();

  const std::filesystem::path output = std::filesystem::current_path() / "integration_outputs";
  std::filesystem::remove_all(output / "startup_memory_admission");
  cosmosim::workflows::ReferenceWorkflowRunner first(cosmosim::core::loadFrozenConfigFromString(
      deck("startup_memory_admission", 0.0102, 2), "startup_memory_admission"));
  const auto report = first.run(output, {});
  checkEvents(report.run_directory / "operational_events.json");

  // The state copy made on resume is admitted too.
  std::filesystem::path checkpoint;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(report.run_directory)) {
    if (entry.path().extension() == ".hdf5" &&
        entry.path().filename().string().starts_with("restart")) {
      if (checkpoint.empty() || entry.path() < checkpoint) checkpoint = entry.path();
    }
  }
  CHUI_REQUIRE(!checkpoint.empty());
  cosmosim::workflows::ReferenceWorkflowRunner second(cosmosim::core::loadFrozenConfigFromString(
      deck("startup_memory_admission", 0.0102, 2), "startup_memory_admission"));
  cosmosim::workflows::ReferenceWorkflowOptions resume;
  resume.resume_checkpoint_path = checkpoint;
  const auto resumed = second.run(output, resume);
  checkEvents(resumed.run_directory / "operational_events.json");
  // The checkpoint the runner read stays in memory until startup ends, so it
  // counts against the limit beside the live state.
  const auto events = resumed.run_directory / "operational_events.json";
  const auto held = eventValue(events, "memory.startup_snapshot", "resumed_checkpoint_bytes");
  const auto live = eventValue(events, "memory.startup_snapshot", "measured_state_bytes");
  const auto reserved = eventValue(events, "memory.startup_snapshot", "resumed_checkpoint_reserved_bytes");
  std::printf("resume: checkpoint=%llu reserved=%llu live=%llu\n", static_cast<unsigned long long>(held),
      static_cast<unsigned long long>(reserved), static_cast<unsigned long long>(live));
  CHUI_REQUIRE(held > live / 2U);
  CHUI_REQUIRE(reserved >= held);
  return 0;
}
