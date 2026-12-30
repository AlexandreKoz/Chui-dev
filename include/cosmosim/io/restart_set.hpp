#pragma once

// Pass 20C (R20-07): set-level acceptance of a distributed (world size > 1)
// restart checkpoint.
//
// A rank file of such a checkpoint declares, inside its integrity-protected
// provenance text, the set it belongs to. The set is accepted only when the
// marker `<restart_stem>_<step>.complete` in the shared run directory lists
// every member with its size and payload SHA-256. The writer first stages the
// marker as `<marker>.staged`, which no reader opens, has every rank check its
// member against it, and only then renames it. That rename is the single
// commit point: nothing withdraws a set afterwards. A declaring member without
// a matching marker is not a checkpoint. Checkpoints without a declaration (serial runs and files written
// before this contract) are unchanged.
//
// The marker names members relative to its own directory and every member
// names the marker relative to its own directory, so a run tree can be moved
// as a whole.
//
// Filesystem assumptions: every rank sees the same run tree (shared
// filesystem); renaming within one directory is atomic; a file that was closed
// by one rank is seen complete by another that opens it after a later
// collective; and fsync of a file and of its directory makes them durable.
// Entries of newly created parent directories are not synced separately.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cosmosim::core {
class MemoryGovernor;
}

namespace cosmosim::io {

inline constexpr std::string_view k_restart_set_contract = "chui_restart_set_v1";
// Appended to the marker's name while the set is not yet accepted.
inline constexpr std::string_view k_restart_set_staged_suffix = ".staged";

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

// Upper bound of the manifest metadata one rank holds while it commits a set
// of member_count members whose longest member offer is max_offer_bytes:
// gathered offers and their round buffer, the decoded manifest, the marker
// text and the acceptance check's parse of it.
[[nodiscard]] std::uint64_t restartSetMetadataBytes(std::uint32_t member_count, std::uint64_t max_offer_bytes);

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
// With a governor the marker is reserved before it is read.
[[nodiscard]] RestartSetReceipt verifyRestartSetMember(
    const std::filesystem::path& member_path,
    const RestartSetDeclaration& declaration,
    std::string_view payload_sha256_hex,
    std::string_view schema_name,
    std::uint32_t schema_version,
    std::string_view config_hash_hex,
    std::uint64_t step_index,
    core::MemoryGovernor* governor = nullptr);

// The same check against the marker staged at `<declared marker>.staged`: the
// writer's last check of its member before the set is committed. The receipt is
// not an acceptance.
[[nodiscard]] RestartSetReceipt verifyStagedRestartSetMember(
    const std::filesystem::path& member_path,
    const RestartSetDeclaration& declaration,
    std::string_view payload_sha256_hex,
    std::string_view schema_name,
    std::uint32_t schema_version,
    std::string_view config_hash_hex,
    std::uint64_t step_index);

// Path of member `member_index` of an accepted set, read from its completion
// marker. Refuses a set written by a different number of ranks. The member
// itself is checked when it is read. With a governor the marker's parse is
// reserved while it lives.
[[nodiscard]] std::filesystem::path restartSetMemberPath(
    const std::filesystem::path& marker_path,
    std::uint32_t member_index,
    std::uint32_t world_size,
    core::MemoryGovernor* governor = nullptr);

// Commits a set: renames `<marker_path>.staged` to marker_path. Returns false
// if the marker has its final name but that rename may not be durable (the set
// is accepted and must be kept); throws only if nothing was renamed.
[[nodiscard]] bool commitRestartSetMarker(
    const std::filesystem::path& marker_path,
    std::string* durability_error,
    bool durable_publication = true);

// Publishes a verified, closed staged member under its final name.
void publishStagedRestartMember(
    const std::filesystem::path& staged_path,
    const std::filesystem::path& final_path,
    bool durable_publication = true);

}  // namespace cosmosim::io
