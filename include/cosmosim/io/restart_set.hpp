#pragma once

// Pass 20C (R20-07): set-level acceptance of a distributed (world size > 1)
// restart checkpoint.
//
// A rank file of such a checkpoint declares, inside its integrity-protected
// provenance text, the set it belongs to. The set is accepted only when the
// marker `<restart_stem>_<step>.complete` in the shared run directory lists
// every member with its size and payload SHA-256; writing that marker is the
// single commit point. A declaring member without a matching marker is not a
// checkpoint. Checkpoints without a declaration (serial runs and files written
// before this contract) are unchanged.
//
// The marker names members relative to its own directory and every member
// names the marker relative to its own directory, so a run tree can be moved
// as a whole. All members must be visible to the reader (shared filesystem).

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cosmosim::io {

inline constexpr std::string_view k_restart_set_contract = "chui_restart_set_v1";

// What a rank file says about its set.
struct RestartSetDeclaration {
  std::string generation_id;
  std::uint32_t member_count = 0;
  std::uint32_t member_index = 0;
  std::string marker_relative_path;  // relative to the member's directory
};

struct RestartSetMemberRecord {
  std::uint32_t member_index = 0;
  std::string relative_path;  // relative to the marker's directory
  std::uint64_t file_size = 0;
  std::string payload_sha256_hex;
};

struct RestartSetManifest {
  std::string generation_id;
  std::uint32_t member_count = 0;
  std::uint64_t step_index = 0;
  std::uint64_t time_code_bits = 0;  // exact bit pattern of the epoch
  std::string schema_name;
  std::uint32_t schema_version = 0;
  std::string config_hash_hex;
  std::vector<RestartSetMemberRecord> members;  // member_index order
};

// Receipt attached to a restart read once the member's set was accepted.
struct RestartSetReceipt {
  std::string generation_id;
  std::uint32_t member_count = 0;
  std::uint32_t member_index = 0;
  std::string set_digest_hex;  // digest of the accepted marker
};

// Rank-independent identity of one set attempt.
[[nodiscard]] std::string restartSetGenerationId(
    std::string_view config_hash_hex,
    std::uint64_t step_index,
    double time_code,
    std::uint32_t member_count);

// Lines appended to ProvenanceRecord::derived_runtime_state by the writer.
[[nodiscard]] std::string restartSetDeclarationText(const RestartSetDeclaration& declaration);
// Empty when the text declares no set; throws on a malformed declaration.
[[nodiscard]] std::optional<RestartSetDeclaration> parseRestartSetDeclaration(
    std::string_view derived_runtime_state);

// Transactionally publishes the marker. Refuses an incomplete or inconsistent
// manifest; does not check the member files (see verifyRestartSetMember).
void writeRestartSetMarker(
    const std::filesystem::path& marker_path,
    const RestartSetManifest& manifest,
    bool durable_publication = true);

// Acceptance check of one member whose own payload has already been verified:
// the marker is intact and agrees with the declaration and with this file, and
// every listed member exists with its listed size. Throws RESTART_SET_* on any
// disagreement. Other members' payloads are verified by whoever reads them.
[[nodiscard]] RestartSetReceipt verifyRestartSetMember(
    const std::filesystem::path& member_path,
    const RestartSetDeclaration& declaration,
    std::string_view payload_sha256_hex,
    std::string_view schema_name,
    std::uint32_t schema_version,
    std::string_view config_hash_hex,
    std::uint64_t step_index);

// Publishes a verified, closed staged member under its final name.
void publishStagedRestartMember(
    const std::filesystem::path& staged_path,
    const std::filesystem::path& final_path,
    bool durable_publication = true);

}  // namespace cosmosim::io
