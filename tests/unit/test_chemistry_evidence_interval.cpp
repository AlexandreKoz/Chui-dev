// Order A6 (BAR-B06): the parts of the interval evidence rule that need no
// run: the two settings, restart compatibility of the new key, the learn/hold
// decision and the operator's use of a chosen sample.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/gas_composition_sidecar.hpp"
#include "cosmosim/core/provenance.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/thermochemistry_operator.hpp"
#include "../support/chemistry_sample_key.hpp"
#include "../support/test_require.hpp"

namespace {

namespace co = cosmosim::core;
namespace p = cosmosim::physics;

void testSettings() {
  const auto defaults = co::loadFrozenConfigFromString("[mode]\nmode = zoom_in\n", "a6");
  CHUI_REQUIRE(defaults.config.physics.chemistry_shadow_interval_evidence_cells == 0U);
  const auto set = co::loadFrozenConfigFromString(
      "[mode]\nmode = zoom_in\n[physics]\nchemistry_shadow_max_cells = 8\n"
      "chemistry_shadow_interval_evidence_cells = 100\n", "a6");
  CHUI_REQUIRE(set.config.physics.chemistry_shadow_max_cells == 8U);
  CHUI_REQUIRE(set.config.physics.chemistry_shadow_interval_evidence_cells == 100U);
  CHUI_REQUIRE(set.normalized_text.find("\nchemistry_shadow_interval_evidence_cells = 100\n") != std::string::npos);
}

// A checkpoint written before the key resumes with its default and no other value.
void testRestartWithoutEvidenceKey() {
  const auto refusal = [](const std::string& physics) -> std::string {
    const auto current = co::loadFrozenConfigFromString("[mode]\nmode = zoom_in\n[physics]\n" + physics, "a6");
    cosmosim::io::RestartReadResult old;
    old.normalized_config_text = current.normalized_text;
    const auto position = old.normalized_config_text.find("\nchemistry_shadow_interval_evidence_cells = ");
    CHUI_REQUIRE(position != std::string::npos);
    old.normalized_config_text.erase(position, old.normalized_config_text.find('\n', position + 1U) - position);
    old.normalized_config_hash_hex = co::stableConfigHashHex(old.normalized_config_text);
    old.provenance = co::makeProvenanceRecord(old.normalized_config_hash_hex, "test", 0, old.normalized_config_text);
    old.payload_integrity_verified = true;
    try {
      (void)cosmosim::io::restartConfigurationCompatibilityRecord(old, current);
      return "";
    } catch (const std::exception& error) {
      return error.what();
    }
  };
  CHUI_REQUIRE(refusal("").empty());
  CHUI_REQUIRE(refusal("chemistry_shadow_interval_evidence_cells = 5\n")
                   .find("chemistry_shadow_interval_evidence_cells") != std::string::npos);
}

void testDecision() {
  using D = p::ChemistryEvidenceDecision;
  CHUI_REQUIRE(p::decideChemistryEvidence(0U, 0U, 3U, 3U, 3U) == D::kUpdate);
  CHUI_REQUIRE(p::decideChemistryEvidence(1U, 0U, 3U, 3U, 3U) == D::kHeldReferenceFailure);
  CHUI_REQUIRE(p::decideChemistryEvidence(0U, 1U, 3U, 3U, 3U) == D::kHeldStageCap);
  CHUI_REQUIRE(p::decideChemistryEvidence(0U, 0U, 0U, 0U, 3U) == D::kHeldNoSamples);
  // More chosen cells than the cap, although no stage was cut.
  CHUI_REQUIRE(p::decideChemistryEvidence(0U, 0U, 3U, 4U, 3U) == D::kHeldStageCap);
  CHUI_REQUIRE(p::decideChemistryEvidence(1U, 0U, 3U, 4U, 3U) == D::kHeldStageCap);
  CHUI_REQUIRE(p::chemistryEvidenceDecisionName(D::kHeldReferenceFailure) == "held_reference_failure");
}

// The `count` cells with the lowest keys in `step`, as the runtime chooses them.
std::vector<std::uint64_t> lowestKeyIds(std::uint64_t step, std::size_t count) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> keys;
  for (std::uint64_t id = 1U; id <= 1000U; ++id) keys.emplace_back(p::chemistryShadowSampleKey(id, step), id);
  std::sort(keys.begin(), keys.end());
  std::vector<std::uint64_t> ids;
  for (std::size_t i = 0; i < count; ++i) ids.push_back(keys[i].second);
  std::sort(ids.begin(), ids.end());
  return ids;
}

// A25 item 6: the step must change which cells are chosen. Out of 1000 cells,
// two independent choices of 100 share 10 on average.
void testSampleChangesWithStep() {
  for (std::uint64_t step = 0U; step < 40U; ++step) {
    const auto now = lowestKeyIds(step, 100U);
    const auto next = lowestKeyIds(step + 1U, 100U);
    std::vector<std::uint64_t> common;
    std::set_intersection(now.begin(), now.end(), next.begin(), next.end(), std::back_inserter(common));
    if (common.size() >= 30U) {
      std::fprintf(stderr, "steps %llu and %llu share %zu of 100 chosen cells\n",
                   static_cast<unsigned long long>(step), static_cast<unsigned long long>(step + 1U), common.size());
    }
    CHUI_REQUIRE(common.size() < 30U);
  }
}

void testSampleKey() {
  // The key is a hash of "<id>:<step>": FNV-1a, then the MurmurHash3 finalizer.
  CHUI_REQUIRE(p::chemistryShadowSampleKey(9000U, 11U) == cosmosim::test_support::chemistrySampleKey("9000:11"));
  CHUI_REQUIRE(p::chemistryShadowSampleQualifies(0U, 0.5));
  CHUI_REQUIRE(!p::chemistryShadowSampleQualifies(~std::uint64_t{0}, 0.5));
  CHUI_REQUIRE(!p::chemistryShadowSampleQualifies(0U, 0.0));
}

}  // namespace

int main() {
  testSettings();
  testRestartWithoutEvidenceKey();
  testDecision();
  testSampleKey();
  testSampleChangesWithStep();
  return 0;
}
