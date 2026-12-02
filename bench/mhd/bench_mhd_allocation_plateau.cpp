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
#include <stdexcept>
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

int main(int argc, char** argv) {
  // Pass 09 (M07-08): qualified MP05/MP11 campaign semantics.
  //   * The governor is constructed BEFORE the stepper (it must outlive every
  //     retained lease the stepper holds) and has a FINITE hard limit
  //     (default 42 GiB safe host ceiling, overridable by argv[1] in MiB).
  //   * Exactly 100 ACCEPTED intervals are required; a rejected or incomplete
  //     campaign exits non-zero.
  //   * Warm-up: intervals [0, 10). Plateau: retained capacity, governor
  //     committed bytes and (when available) RSS over [10, 100) may not grow
  //     by more than 2% over their value at interval 10.
  // Raw per-interval evidence is printed as JSON in every case.
  constexpr int k_required_intervals = 100;
  constexpr int k_warmup_intervals = 10;
  constexpr double k_plateau_growth_limit = 0.02;
  std::uint64_t limit_bytes = 42ULL * 1024ULL * 1024ULL * 1024ULL;
  if (argc > 1) {
    limit_bytes = std::stoull(argv[1]) * 1024ULL * 1024ULL;
  }
  cosmosim::core::MemoryGovernor governor(
      cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = limit_bytes});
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
  stepper.admitMemory(governor, {});
  const MhdLevelMemoryPlan plan = stepper.planMemory({});
  std::ostringstream series;
  double time = 0.0;
  int accepted = 0;
  bool rejected = false;
  std::uint64_t capacity_ref = 0U;
  std::uint64_t committed_ref = 0U;
  std::uint64_t rss_ref = 0U;
  double max_capacity_growth = 0.0;
  double max_committed_growth = 0.0;
  double max_rss_growth = 0.0;
  const auto growth = [](std::uint64_t value, std::uint64_t reference) {
    return reference == 0U ? (value == 0U ? 0.0 : 1.0)
                           : (static_cast<double>(value) - static_cast<double>(reference)) /
            static_cast<double>(reference);
  };
  for (int interval_index = 0; interval_index < k_required_intervals; ++interval_index) {
    MhdStageContext interval = cosmosim::mhd::test::isolatedInterval(time, 1.0);
    interval.dt_code = 0.5 * stepper.estimateStableTimeStep(interval, {});
    MhdLevelAdvanceResult result{};
    try {
      result = stepper.advance(interval, {});
    } catch (const std::exception& error) {
      std::cerr << "interval " << interval_index << " threw: " << error.what() << "\n";
      rejected = true;
      break;
    }
    const cosmosim::core::MemoryGovernorSnapshot snapshot = governor.snapshot();
    const std::uint64_t rss_kib = procKiB("/proc/self/status", "VmRSS:");
    const std::uint64_t pss_kib = procKiB("/proc/self/smaps_rollup", "Pss:");
    const std::uint64_t capacity = stepper.ownedCapacityBytes();
    series << (interval_index == 0 ? "" : ",") << "{\"interval\":" << interval_index
           << ",\"accepted\":" << (result.accepted ? "true" : "false")
           << ",\"retained_capacity_bytes\":" << capacity
           << ",\"governor_committed_bytes\":" << snapshot.committed_bytes
           << ",\"governor_reserved_bytes\":" << snapshot.reserved_bytes
           << ",\"governor_peak_committed_bytes\":" << snapshot.peak_committed_bytes
           << ",\"rss_kib\":" << rss_kib << ",\"pss_kib\":" << pss_kib
           << ",\"accounting_delta_bytes\":"
           << static_cast<long long>(rss_kib * 1024ULL) -
                  static_cast<long long>(snapshot.committed_bytes)
           << "}";
    if (!result.accepted) {
      rejected = true;
      break;
    }
    ++accepted;
    if (interval_index == k_warmup_intervals) {
      capacity_ref = capacity;
      committed_ref = snapshot.committed_bytes;
      rss_ref = rss_kib;
    } else if (interval_index > k_warmup_intervals) {
      max_capacity_growth = std::max(max_capacity_growth, growth(capacity, capacity_ref));
      max_committed_growth =
          std::max(max_committed_growth, growth(snapshot.committed_bytes, committed_ref));
      if (rss_ref != 0U) {
        max_rss_growth = std::max(max_rss_growth, growth(rss_kib, rss_ref));
      }
    }
    time += result.dt_accepted_code;
  }
  const bool complete = !rejected && accepted == k_required_intervals;
  const bool plateau = max_capacity_growth <= k_plateau_growth_limit &&
      max_committed_growth <= k_plateau_growth_limit && max_rss_growth <= k_plateau_growth_limit;
  const bool qualified = complete && plateau;
  std::cout << "{\"harness\":\"mhd_allocation_plateau_v2\",\"gate\":\"MP05/MP11/MP12\","
            << "\"status\":\"" << (qualified ? "plateau_passed_local" : "FAILED") << "\","
            << "\"hard_limit_bytes\":" << limit_bytes << ",\"accepted_intervals\":" << accepted
            << ",\"required_intervals\":" << k_required_intervals
            << ",\"warmup_intervals\":" << k_warmup_intervals
            << ",\"max_capacity_growth\":" << max_capacity_growth
            << ",\"max_committed_growth\":" << max_committed_growth
            << ",\"max_rss_growth\":" << max_rss_growth
            << ",\"plan_phase_plus_scratch_bytes\":" << plan.phasePlusScratchBytes()
            << ",\"plan_bytes_per_active_cell\":" << plan.bytesPerActiveCell() << ",\"series\":["
            << series.str() << "]}\n";
  // The stepper (lease holder) is destroyed before the governor (reverse
  // declaration order).
  return qualified ? 0 : 1;
}
