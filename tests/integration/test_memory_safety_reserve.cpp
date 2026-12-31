// A24: one safety reserve covers the memory CHUI does not reserve array by array.
// It is admitted at startup and checked against measured peak memory at the end.
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "cosmosim/core/config.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

namespace {

cosmosim::core::FrozenConfig deck(const std::string& name, const std::string& parallel) {
  return cosmosim::core::loadFrozenConfigFromString(
      "schema_version = 1\n\n[mode]\nmode = zoom_in\nic_file = generated\nzoom_high_res_region = false\n"
      "\n[numerics]\ntime_begin_code = 0.01\ntime_end_code = 0.0101\nmax_global_steps = 1\n"
      "treepm_pm_grid = 9\ntreepm_asmth_cells = 1.75\ntreepm_rcut_cells = 3.9\n"
      "treepm_allow_diagnostic_naive_dft = true\n\n[output]\nrun_name = " + name +
          "\noutput_directory = integration_outputs\noutput_stem = snapshot\n" + parallel,
      name);
}

std::string read(const std::filesystem::path& path) {
  std::ifstream stream(path);
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

}  // namespace

int main() {
  const std::filesystem::path output = std::filesystem::current_path() / "integration_outputs" / "safety_reserve";
  std::filesystem::remove_all(output);

  // A limit smaller than the default 256 MiB reserve is refused at startup, by name.
  bool refused = false;
  try {
    const auto small = deck("reserve_refused", "\n[parallel]\nprocess_memory_budget_bytes = 209715200\n");
    static_cast<void>(cosmosim::workflows::ReferenceWorkflowRunner(small).run(output, {}));
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("workflow.safety_reserve") != std::string::npos;
  }
  assert(refused);

  // The same limit runs once the deck sets its own reserve.
  const auto own = deck("reserve_own",
      "\n[parallel]\nprocess_memory_budget_bytes = 209715200\nprocess_memory_safety_reserve_bytes = 0\n");
  static_cast<void>(cosmosim::workflows::ReferenceWorkflowRunner(own).run(output, {}));

  // The default reserve is admitted and compared with measured peak memory.
  const auto plain = deck("reserve_default", "");
  assert(plain.normalized_text.find("\nprocess_memory_safety_reserve_bytes = 268435456\n") != std::string::npos);
  const auto report = cosmosim::workflows::ReferenceWorkflowRunner(plain).run(output, {});
  const std::string events = read(report.operational_report_json_path);
  assert(events.find("memory.safety_reserve_check") != std::string::npos);
  assert(events.find("268435456") != std::string::npos);
  assert(events.find("measured_peak_rss_bytes") != std::string::npos);
  return 0;
}
