// CHUI-MHD-PERF-v1 MP05 / MP11 / MP12 harness (pass 05, revised pass 11):
// allocation plateau of the GOVERNED synchronized level stepper over a
// documented 10-interval warm-up followed by 100 accepted MEASURED intervals,
// with governor high-water, process RSS/HWM/PSS and untracked deltas per
// interval. Emits one JSON document on stdout and exits non-zero unless the
// 2% high-water plateau holds. Source written, NOT EXECUTED (source-only
// campaign); a local pass is not MP05/MP11 qualification.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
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

// Pass 11 (M10-07): parse a strictly positive MiB count; zero, negative,
// non-numeric or overflowing input is rejected (no unlimited governor).
static std::uint64_t parsePositiveMiB(const char* text, const char* what) {
  if (text == nullptr || *text == '\0' || *text == '-') {
    throw std::invalid_argument(std::string(what) + ": a positive MiB count is required");
  }
  char* end = nullptr;
  errno = 0;
  const unsigned long long mib = std::strtoull(text, &end, 10);
  constexpr std::uint64_t k_mib = 1024ULL * 1024ULL;
  if (errno != 0 || end == text || *end != '\0' || mib == 0ULL ||
      mib > std::numeric_limits<std::uint64_t>::max() / k_mib) {
    throw std::invalid_argument(std::string(what) + ": invalid or zero MiB count '" + text + "'");
  }
  return static_cast<std::uint64_t>(mib) * k_mib;
}

int main(int argc, char** argv) {
  // Pass 11 (M10-07) qualified MP05/MP11 campaign semantics (PERF §15):
  //   * The governor is constructed BEFORE the stepper (it must outlive every
  //     retained lease the stepper holds) with a strictly positive finite hard
  //     limit (default 42 GiB safe host ceiling; argv[1] in MiB, zero rejected)
  //     and an explicit external-runtime reserve (default 512 MiB; argv[2] in
  //     MiB, zero rejected for qualification).
  //   * k_warmup_intervals accepted warm-up intervals are run FIRST and are
  //     NOT counted; THEN exactly k_measured_intervals = 100 accepted measured
  //     intervals follow (110 accepted intervals in total). Any rejection or
  //     an incomplete campaign exits non-zero.
  //   * The reference values are taken at the end of the last warm-up
  //     interval. Over the 100 measured intervals, the HIGH-WATER of (a) the
  //     stepper retained capacity, (b) the governor peak accounted bytes
  //     (monotone process high-water, so the in-interval transient peak is
  //     captured, not only the post-interval retained value), (c) the
  //     governor peak reserved bytes and (d) when available VmHWM may not
  //     exceed the reference by more than 2%.
  // Raw per-interval evidence is printed as JSON in every case; unavailable
  // /proc values are emitted as null, never as fabricated zeroes.
  constexpr int k_warmup_intervals = 10;
  constexpr int k_measured_intervals = 100;
  constexpr int k_total_intervals = k_warmup_intervals + k_measured_intervals;
  constexpr double k_plateau_growth_limit = 0.02;
  std::uint64_t limit_bytes = 42ULL * 1024ULL * 1024ULL * 1024ULL;
  std::uint64_t external_reserve_bytes = 512ULL * 1024ULL * 1024ULL;
  try {
    if (argc > 1) limit_bytes = parsePositiveMiB(argv[1], "hard limit");
    if (argc > 2) external_reserve_bytes = parsePositiveMiB(argv[2], "external runtime reserve");
    if (external_reserve_bytes >= limit_bytes) {
      throw std::invalid_argument("external runtime reserve must be smaller than the hard limit");
    }
  } catch (const std::exception& error) {
    std::cerr << "bench_mhd_allocation_plateau: " << error.what() << "\n";
    std::cout << "{\"harness\":\"mhd_allocation_plateau_v3\",\"status\":\"INVALID_ARGUMENTS\"}\n";
    return 2;
  }
  cosmosim::core::MemoryGovernor governor(cosmosim::core::MemoryGovernorPolicy{
      .hard_limit_bytes = limit_bytes, .external_runtime_reserve_bytes = external_reserve_bytes});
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
  int accepted_warmup = 0;
  int accepted_measured = 0;
  bool rejected = false;
  std::uint64_t capacity_ref = 0U, peak_accounted_ref = 0U, peak_reserved_ref = 0U, hwm_ref = 0U;
  std::uint64_t capacity_hwm = 0U, peak_accounted_hwm = 0U, peak_reserved_hwm = 0U, vm_hwm = 0U;
  bool proc_available = true;
  const auto growth = [](std::uint64_t value, std::uint64_t reference) {
    return reference == 0U ? (value == 0U ? 0.0 : 1.0)
                           : (static_cast<double>(value) - static_cast<double>(reference)) /
            static_cast<double>(reference);
  };
  const auto json_kib = [](std::uint64_t kib) {
    return kib == 0U ? std::string("null") : std::to_string(kib);
  };
  for (int interval_index = 0; interval_index < k_total_intervals; ++interval_index) {
    const bool warmup = interval_index < k_warmup_intervals;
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
    const std::uint64_t hwm_kib = procKiB("/proc/self/status", "VmHWM:");
    const std::uint64_t pss_kib = procKiB("/proc/self/smaps_rollup", "Pss:");
    proc_available = proc_available && hwm_kib != 0U;
    const std::uint64_t capacity = stepper.ownedCapacityBytes();
    series << (interval_index == 0 ? "" : ",") << "{\"interval\":" << interval_index
           << ",\"phase\":\"" << (warmup ? "warmup" : "measured") << "\""
           << ",\"accepted\":" << (result.accepted ? "true" : "false")
           << ",\"retained_capacity_bytes\":" << capacity
           << ",\"governor_committed_bytes\":" << snapshot.committed_bytes
           << ",\"governor_reserved_bytes\":" << snapshot.reserved_bytes
           << ",\"governor_peak_accounted_bytes\":" << snapshot.peak_accounted_bytes
           << ",\"governor_peak_reserved_bytes\":" << snapshot.peak_reserved_bytes
           << ",\"rss_kib\":" << json_kib(rss_kib) << ",\"hwm_kib\":" << json_kib(hwm_kib)
           << ",\"pss_kib\":" << json_kib(pss_kib) << ",\"untracked_delta_bytes\":"
           << (rss_kib == 0U ? std::string("null")
                             : std::to_string(static_cast<long long>(rss_kib * 1024ULL) -
                                              static_cast<long long>(snapshot.committed_bytes)))
           << "}";
    if (!result.accepted) {
      rejected = true;
      break;
    }
    if (warmup) {
      ++accepted_warmup;
      if (interval_index + 1 == k_warmup_intervals) {
        capacity_ref = capacity;
        peak_accounted_ref = snapshot.peak_accounted_bytes;
        peak_reserved_ref = snapshot.peak_reserved_bytes;
        hwm_ref = hwm_kib;
      }
    } else {
      ++accepted_measured;
      capacity_hwm = std::max(capacity_hwm, capacity);
      peak_accounted_hwm = std::max(peak_accounted_hwm, snapshot.peak_accounted_bytes);
      peak_reserved_hwm = std::max(peak_reserved_hwm, snapshot.peak_reserved_bytes);
      vm_hwm = std::max(vm_hwm, hwm_kib);
    }
    time += result.dt_accepted_code;
  }
  const bool complete = !rejected && accepted_warmup == k_warmup_intervals &&
      accepted_measured == k_measured_intervals;
  const double capacity_growth = growth(capacity_hwm, capacity_ref);
  const double accounted_growth = growth(peak_accounted_hwm, peak_accounted_ref);
  const double reserved_growth = growth(peak_reserved_hwm, peak_reserved_ref);
  const double hwm_growth = proc_available ? growth(vm_hwm, hwm_ref) : 0.0;
  const bool plateau = capacity_growth <= k_plateau_growth_limit &&
      accounted_growth <= k_plateau_growth_limit && reserved_growth <= k_plateau_growth_limit &&
      hwm_growth <= k_plateau_growth_limit;
  // Without process HWM the local verdict is accounting-only and is reported
  // as such; it cannot qualify MP05 (measured process memory is required).
  const bool qualified = complete && plateau;
  std::cout << "{\"harness\":\"mhd_allocation_plateau_v3\",\"gate\":\"MP05/MP11/MP12\","
            << "\"status\":\""
            << (!qualified ? "FAILED"
                           : (proc_available ? "plateau_passed_local"
                                             : "plateau_passed_accounting_only_process_hwm_unavailable"))
            << "\",\"hard_limit_bytes\":" << limit_bytes
            << ",\"external_runtime_reserve_bytes\":" << external_reserve_bytes
            << ",\"warmup_intervals\":" << k_warmup_intervals
            << ",\"accepted_warmup_intervals\":" << accepted_warmup
            << ",\"required_measured_intervals\":" << k_measured_intervals
            << ",\"accepted_measured_intervals\":" << accepted_measured
            << ",\"capacity_hwm_growth\":" << capacity_growth
            << ",\"governor_peak_accounted_growth\":" << accounted_growth
            << ",\"governor_peak_reserved_growth\":" << reserved_growth
            << ",\"process_hwm_growth\":"
            << (proc_available ? std::to_string(hwm_growth) : std::string("null"))
            << ",\"plan_phase_plus_scratch_bytes\":" << plan.phasePlusScratchBytes()
            << ",\"plan_bytes_per_active_cell\":" << plan.bytesPerActiveCell() << ",\"series\":["
            << series.str() << "]}\n";
  // The stepper (lease holder) is destroyed before the governor (reverse
  // declaration order).
  return qualified ? 0 : 1;
}
