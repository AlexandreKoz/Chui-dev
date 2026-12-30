// Order A6 (BAR-B06): the parts of the interval evidence rule that need no
// run: the two settings, restart compatibility of the new key, the learn/hold
// decision and the operator's use of a chosen sample.
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/gas_composition_sidecar.hpp"
#include "cosmosim/core/provenance.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/thermochemistry_operator.hpp"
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

void testSampleKey() {
  // The key text is unchanged: hash("<id>:<step>").
  CHUI_REQUIRE(p::chemistryShadowSampleKey(9000U, 11U) == co::fnv1a64("9000:11"));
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
  return 0;
}
