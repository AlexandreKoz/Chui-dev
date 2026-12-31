#include "cosmosim/workflows/runtime_capabilities.hpp"
#include "cosmosim/workflows/hydro_amr_runtime.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/io/ic_reader.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

void testCapabilityTruth() {
  auto config = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  config.numerics.hierarchical_max_rung = 0;
  const auto report = cosmosim::workflows::buildRuntimeCapabilityReport(config);
  const auto& openmp = report.require("openmp_execution");
#if COSMOSIM_HAVE_OPENMP
  assert(openmp.compiled);
  assert(openmp.runtime_available);
#else
  assert(!openmp.compiled);
#endif
  assert(report.require("production_fof_halo_finder").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kSupported);
  assert(report.require("production_fft_power_spectrum").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kSupported);
  // P-04: implemented; scientific comparison with another finder is pending.
  assert(report.require("bound_subhalo_finder").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kProvisional);
  assert(report.require("fixed_global_timestep").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kSupported);
  // Source-implemented collisionless DMO block KDK; qualification pending
  // (docs/time_integration.md), hence provisional rather than supported.
  assert(report.require("production_hierarchical_local_timestep").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kProvisional);
  assert(report.require("production_hydro_cooling").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kSupported);
  assert(report.require("production_hydro_cooling").active == config.physics.enable_cooling);
  assert(report.require("black_hole_seeding_candidate_provider").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kUnsupported);
  assert(report.require("distributed_metal_diffusion").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kUnsupported);
#if COSMOSIM_ENABLE_HDF5 && COSMOSIM_ENABLE_MPI
  assert(report.require("distributed_ic_import").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kProvisional);
#else
  assert(report.require("distributed_ic_import").status ==
         cosmosim::workflows::RuntimeCapabilityStatus::kUnsupported);
#endif
  const auto canonical_status =
      report.require("canonical_external_ic_import").status;
  const auto multifile_status =
      report.require("multifile_external_ic_import").status;
  assert(canonical_status == multifile_status);
  assert(canonical_status !=
         cosmosim::workflows::RuntimeCapabilityStatus::kProvisional);
#if COSMOSIM_ENABLE_HDF5
  const auto& canonical_detail =
      report.require("canonical_external_ic_import").detail;
  const std::string manifest_version_contract =
      "manifest v" + std::to_string(cosmosim::io::kIcAuditManifestSchemaVersion);
  assert(canonical_detail.find(manifest_version_contract) != std::string::npos);
  assert(canonical_detail.find("source-chunk-to-canonical") !=
         std::string::npos);
#endif
  cosmosim::workflows::validateRequestedRuntimeCapabilities(config, report);

  // Provisional hierarchical KDK is runtime-available, so requesting it is
  // accepted (its maturity is reported, not rejected).
  config.numerics.hierarchical_max_rung = 1;
  assert(report.require("production_hierarchical_local_timestep").runtime_available);
  cosmosim::workflows::validateRequestedRuntimeCapabilities(config, report);
  config.numerics.hierarchical_max_rung = 0;

  auto bh_seeding = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  bh_seeding.physics.enable_black_hole_agn = true;
  bh_seeding.physics.bh_enable_seeding = true;
  const auto bh_report = cosmosim::workflows::buildRuntimeCapabilityReport(bh_seeding);
  bool threw = false;
  try {
    cosmosim::workflows::validateRequestedRuntimeCapabilities(bh_seeding, bh_report);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);

  auto distributed_diffusion = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  distributed_diffusion.physics.enable_metal_diffusion = true;
  distributed_diffusion.parallel.mpi_ranks_expected = 2;
  const auto diffusion_report =
      cosmosim::workflows::buildRuntimeCapabilityReport(distributed_diffusion);
  threw = false;
  try {
    cosmosim::workflows::validateRequestedRuntimeCapabilities(
        distributed_diffusion, diffusion_report);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);
}

void testPowerSpectrumCapabilitySchedulingTruth() {
  auto blocked = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  blocked.analysis.enable_diagnostics = true;
  blocked.analysis.diagnostics_execution_policy =
      cosmosim::core::AnalysisConfig::DiagnosticsExecutionPolicy::kRunHealthAndLightScience;
  const auto blocked_report = cosmosim::workflows::buildRuntimeCapabilityReport(blocked);
  const auto& blocked_fft = blocked_report.require("production_fft_power_spectrum");
  assert(blocked_fft.requested);
  assert(!blocked_fft.eligible);
  assert(!blocked_fft.scheduled);
  assert(!blocked_fft.active);
  assert(blocked_fft.implementation_maturity ==
         cosmosim::workflows::RuntimeImplementationMaturity::kProductionScalable);
  assert(blocked_fft.scientific_maturity ==
         cosmosim::workflows::RuntimeScientificMaturity::kProvisional);
  assert(blocked_fft.scalability ==
         cosmosim::workflows::RuntimeScalabilityClass::kScalableFft);

  auto allowed = blocked;
  allowed.analysis.diagnostics_execution_policy =
      cosmosim::core::AnalysisConfig::DiagnosticsExecutionPolicy::kAllIncludingProvisional;
  const auto allowed_report = cosmosim::workflows::buildRuntimeCapabilityReport(allowed);
  const auto& allowed_fft = allowed_report.require("production_fft_power_spectrum");
  assert(allowed_fft.requested);
  assert(allowed_fft.eligible);
  assert(allowed_fft.scheduled);
  assert(allowed_fft.active);
}

void testJsonSerialization() {
  const auto config = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  const auto report = cosmosim::workflows::buildRuntimeCapabilityReport(config);
  const std::string json =
      cosmosim::workflows::serializeRuntimeCapabilityReportJson(report);
  assert(json.find("\"schema_version\": 3") != std::string::npos);
  assert(json.find("\"name\": \"rank_remappable_restart\"") !=
         std::string::npos);
  assert(json.find("\"status\": \"unsupported\"") !=
         std::string::npos);

  const auto path = std::filesystem::current_path() /
      "chui_runtime_capabilities_test.json";
  cosmosim::workflows::writeRuntimeCapabilityReportJson(report, path);
  std::ifstream input(path, std::ios::binary);
  const std::string readback{
      std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  assert(readback == json);
  std::filesystem::remove(path);
}

// Unlike assert, this also checks in release builds.
void require(bool condition, const char* what) {
  if (!condition) throw std::runtime_error(std::string("requirement failed: ") + what);
}

std::string admissionRefusal(const cosmosim::core::SimulationConfig& config) {
  try {
    cosmosim::workflows::validateRequestedRuntimeCapabilities(
        config, cosmosim::workflows::buildRuntimeCapabilityReport(config));
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return {};
}

// The magnetized update never applies the legacy in-solver cooling source, so
// that combination would silently run without cooling.
void testMhdLegacyCoolingRefused() {
  auto config = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  config.numerics.hierarchical_max_rung = 0;
  config.numerics.global_step_max_retries = 1;
  config.mhd.enabled = true;
  config.physics.enable_cooling = true;
  config.physics.thermochemistry_backend =
      cosmosim::core::ThermochemistryBackendMode::kLegacyCooling;
  const std::string refusal =
      cosmosim::workflows::mhdProductionDispatchRefusal(config, cosmosim::core::ModePolicy{});
  require(refusal.find("legacy_cooling") != std::string::npos, "MHD refuses legacy cooling");
  require(admissionRefusal(config).find("legacy_cooling") != std::string::npos,
          "startup admission reports the legacy cooling refusal");

  auto without_cooling = config;
  without_cooling.physics.enable_cooling = false;
  require(admissionRefusal(without_cooling).find("legacy_cooling") == std::string::npos,
          "MHD without cooling is not refused for cooling");
  auto part2 = config;
  part2.physics.thermochemistry_backend =
      cosmosim::core::ThermochemistryBackendMode::kAnalyticReference;
  require(admissionRefusal(part2).find("legacy_cooling") == std::string::npos,
          "a Part 2 backend is not refused");
  auto hydro = config;
  hydro.mhd.enabled = false;
  require(admissionRefusal(hydro).empty(), "nonmagnetic legacy cooling stays admitted");
}

// The collective single-file science codec has no radiation layout, so such a
// run would otherwise fail at its first snapshot.
void testMultiRankRadiationSingleFileRefused() {
  auto config = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  config.numerics.hierarchical_max_rung = 0;
  config.physics.rt.enabled = true;
  config.parallel.mpi_ranks_expected = 2;
  for (const auto layout : {cosmosim::core::ScienceSnapshotLayout::kAuto,
                            cosmosim::core::ScienceSnapshotLayout::kSingle}) {
    config.output.snapshot_layout = layout;
    require(admissionRefusal(config).find("output.snapshot_layout=sharded") != std::string::npos,
            "multi-rank radiation with a single-file layout names sharded as the workaround");
  }
  config.output.snapshot_layout = cosmosim::core::ScienceSnapshotLayout::kSharded;
  require(admissionRefusal(config).empty(), "sharded multi-rank radiation stays admitted");
  config.output.snapshot_layout = cosmosim::core::ScienceSnapshotLayout::kAuto;
  config.parallel.mpi_ranks_expected = 1;
  require(admissionRefusal(config).empty(), "single-rank radiation stays admitted");
  config.parallel.mpi_ranks_expected = 2;
  config.physics.rt.enabled = false;
  require(admissionRefusal(config).empty(), "multi-rank runs without radiation stay admitted");
}

}  // namespace

int main() {
  testCapabilityTruth();
  testMhdLegacyCoolingRefused();
  testMultiRankRadiationSingleFileRefused();
  testPowerSpectrumCapabilitySchedulingTruth();
  testJsonSerialization();
  return 0;
}
