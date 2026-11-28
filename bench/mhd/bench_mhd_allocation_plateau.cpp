// CHUI-MHD-PERF-v1 MP05 / MP12 harness (pass 05): 100-interval allocation
// plateau of the GOVERNED synchronized level stepper, with process RSS/PSS
// and governor-accounting deltas per interval. Emits one JSON document on
// stdout. Source written, NOT EXECUTED in the source-only campaign; no
// threshold is asserted here - the plateau verdict (zero retained-capacity
// and governor-charge growth after interval 1; RSS growth bounded by the
// allocator noise floor reported alongside) is evaluated by the owner from
// the emitted series.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../../tests/unit/mhd/mhd_test_fixtures.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"

namespace {

using namespace cosmosim::mhd;
using cosmosim::mhd::test::GasPrimitive;
using cosmosim::mhd::test::TestLevel;
constexpr double k_two_pi = 6.283185307179586476925286766559;

// Linux /proc readers (0 when unavailable; reported, never invented).
std::uint64_t procKiB(const char* path, const std::string& key) {
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind(key, 0) == 0) {
      std::istringstream fields(line.substr(key.size()));
      std::uint64_t kib = 0U;
      fields >> kib;
      return kib;
    }
  }
  return 0U;
}

}  // namespace

int main() {
  TestLevel level({64, 32, 32}, {32, 32, 32}, {1.0 / 64.0, 1.0 / 32.0, 1.0 / 32.0},
                  cosmosim::mhd::test::periodicDomain());
  level.initialize(
      [](std::array<double, 3> x) {
        GasPrimitive w{};
        w.rho = 1.0 + 0.1 * std::sin(k_two_pi * x[0]);
        w.pressure = 0.6;
        w.velocity = {0.2, 0.0, 0.0};
        return w;
      },
      {0.3, 0.2, 0.1}, circularAlfvenPotential(0.05, 0.5), 1.0, 5.0 / 3.0);
  MhdLevelStepperConfig config{};
  config.require_memory_admission = true;
  config.batch_patches = 1U;
  MhdLevelStepper stepper = level.makeStepper(MhdNumericsPolicy{}, config);
  cosmosim::core::MemoryGovernor governor(cosmosim::core::MemoryGovernorPolicy{});
  stepper.admitMemory(governor, {});
  const MhdLevelMemoryPlan plan = stepper.planMemory({});
  std::ostringstream series;
  double time = 0.0;
  for (int interval_index = 0; interval_index < 100; ++interval_index) {
    MhdStageContext interval = cosmosim::mhd::test::isolatedInterval(time, 1.0);
    interval.dt_code = 0.5 * stepper.estimateStableTimeStep(interval, {});
    const MhdLevelAdvanceResult result = stepper.advance(interval, {});
    const cosmosim::core::MemoryGovernorSnapshot snapshot = governor.snapshot();
    const std::uint64_t rss_kib = procKiB("/proc/self/status", "VmRSS:");
    const std::uint64_t pss_kib = procKiB("/proc/self/smaps_rollup", "Pss:");
    series << (interval_index == 0 ? "" : ",") << "{\"interval\":" << interval_index
           << ",\"accepted\":" << (result.accepted ? "true" : "false")
           << ",\"retained_capacity_bytes\":" << stepper.ownedCapacityBytes()
           << ",\"governor_committed_bytes\":" << snapshot.committed_bytes
           << ",\"governor_reserved_bytes\":" << snapshot.reserved_bytes
           << ",\"rss_kib\":" << rss_kib << ",\"pss_kib\":" << pss_kib
           << ",\"accounting_delta_bytes\":"
           << static_cast<long long>(rss_kib * 1024ULL) -
                  static_cast<long long>(snapshot.committed_bytes)
           << "}";
    if (!result.accepted) {
      break;
    }
    time += result.dt_accepted_code;
  }
  std::cout << "{\"harness\":\"mhd_allocation_plateau_v1\",\"gate\":\"MP05/MP12\","
            << "\"status\":\"measured_local_only\",\"plan_phase_plus_scratch_bytes\":"
            << plan.phasePlusScratchBytes() << ",\"plan_bytes_per_active_cell\":"
            << plan.bytesPerActiveCell() << ",\"series\":[" << series.str() << "]}\n";
  return 0;
}
