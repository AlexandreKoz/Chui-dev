#include "cosmosim/io/restart_set.hpp"

#include <array>
#include <algorithm>
#include <bit>
#include <charconv>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>

#include "core/internal/sha256.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "io/internal/transactional_file.hpp"

namespace cosmosim::io {
namespace {

constexpr std::string_view k_prefix = "restart_set.";
constexpr std::string_view k_digest_key = "set_digest_sha256=";
// One member needs well under 512 bytes; this bounds a corrupt marker.
constexpr std::uint64_t k_marker_bytes_per_member = 4096U;
constexpr std::uint32_t k_max_members = 1U << 16U;

[[noreturn]] void reject(const std::string& code, const std::string& what) {
  throw std::runtime_error(code + ": " + what);
}

[[nodiscard]] std::uint64_t parseUnsigned(const std::string& text, const std::string& key) {
  std::uint64_t value = 0U;
  const char* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (text.empty() || result.ec != std::errc{} || result.ptr != end) {
    reject("RESTART_SET_MALFORMED", "'" + key + "' is not an unsigned integer");
  }
  return value;
}

void requireAtom(std::string_view value, std::string_view key) {
  if (value.empty() || value.find('\n') != std::string_view::npos ||
      value.find('\r') != std::string_view::npos) {
    reject("RESTART_SET_MALFORMED", "'" + std::string(key) + "' is empty or contains a line break");
  }
}

// Strict key=value lines; a repeated key is corruption.
[[nodiscard]] std::map<std::string, std::string> parseLines(std::string_view text) {
  std::map<std::string, std::string> values;
  std::size_t begin = 0U;
  while (begin < text.size()) {
    std::size_t end = text.find('\n', begin);
    if (end == std::string_view::npos) end = text.size();
    const std::string_view line = text.substr(begin, end - begin);
    begin = end + 1U;
    if (line.empty()) continue;
    const std::size_t separator = line.find('=');
    if (separator == std::string_view::npos) reject("RESTART_SET_MALFORMED", "line without '='");
    if (!values.emplace(std::string(line.substr(0U, separator)),
                        std::string(line.substr(separator + 1U))).second) {
      reject("RESTART_SET_MALFORMED", "repeated key '" + std::string(line.substr(0U, separator)) + "'");
    }
  }
  return values;
}

[[nodiscard]] const std::string& field(
    const std::map<std::string, std::string>& values, const std::string& key) {
  const auto found = values.find(key);
  if (found == values.end()) reject("RESTART_SET_MALFORMED", "missing key '" + key + "'");
  return found->second;
}

[[nodiscard]] std::uint32_t narrow32(std::uint64_t value, const std::string& key) {
  if (value > 0xffffffffULL) reject("RESTART_SET_MALFORMED", "'" + key + "' is out of range");
  return static_cast<std::uint32_t>(value);
}

void validateManifest(const RestartSetManifest& manifest) {
  requireAtom(manifest.generation_id, "generation_id");
  requireAtom(manifest.schema_name, "schema_name");
  requireAtom(manifest.config_hash_hex, "config_hash_hex");
  if (manifest.member_count == 0U || manifest.member_count > k_max_members ||
      manifest.members.size() != manifest.member_count) {
    reject("RESTART_SET_INCOMPLETE", "member list does not match member_count");
  }
  std::map<std::string, std::uint32_t> paths;
  for (std::uint32_t index = 0U; index < manifest.member_count; ++index) {
    const RestartSetMemberRecord& member = manifest.members[index];
    requireAtom(member.relative_path, "member path");
    if (member.member_index != index) {
      reject("RESTART_SET_INCOMPLETE", "member indices are not the range 0..member_count-1");
    }
    if (member.file_size == 0U || member.payload_sha256_hex.size() != 64U) {
      reject("RESTART_SET_MALFORMED", "member size or payload digest is invalid");
    }
    if (!paths.emplace(member.relative_path, index).second) {
      reject("RESTART_SET_MALFORMED", "two members name the same file");
    }
  }
}

struct ReadMarker {
  RestartSetManifest manifest;
  std::string digest_hex;
};

// The marker grows with the world size. A caller with a governor reserves the
// text and then its parse before either exists; `leases` keeps them charged for
// as long as the returned manifest lives.
[[nodiscard]] ReadMarker readMarker(
    const std::filesystem::path& path,
    core::MemoryGovernor* governor = nullptr,
    std::array<core::MemoryReservation, 2>* leases = nullptr) {
  const auto admit = [&](std::size_t lane, std::uint64_t bytes) {
    if (governor == nullptr || leases == nullptr) return;
    (*leases)[lane] =
        governor->reserve(core::MemoryClass::kCommunication, bytes, "restart.set_marker_read");
    (*leases)[lane].commit();
  };
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error) || error) {
    reject("RESTART_SET_NOT_ACCEPTED",
           "no completion marker '" + path.string() + "' (the set was never accepted)");
  }
  const std::uint64_t size = std::filesystem::file_size(path, error);
  if (error || size == 0U || size > k_marker_bytes_per_member * k_max_members) {
    reject("RESTART_SET_MALFORMED", "unreadable completion marker '" + path.string() + "'");
  }
  admit(0U, size + 4096U);
  std::string text(static_cast<std::size_t>(size), '\0');
  std::ifstream input(path, std::ios::binary);
  if (!input.read(text.data(), static_cast<std::streamsize>(size))) {
    reject("RESTART_SET_MALFORMED", "failed to read completion marker '" + path.string() + "'");
  }
  // Body copy, key map (one node and two strings per line) and manifest.
  const auto lines = static_cast<std::uint64_t>(std::count(text.begin(), text.end(), '\n'));
  admit(1U, 3U * size + lines * (128U + sizeof(RestartSetMemberRecord)) + 4096U);
  const std::size_t digest_at = text.rfind(k_digest_key);
  if (digest_at == std::string::npos) reject("RESTART_SET_MALFORMED", "completion marker has no digest");
  const std::string_view body = std::string_view(text).substr(0U, digest_at);
  std::string digest = text.substr(digest_at + k_digest_key.size());
  while (!digest.empty() && (digest.back() == '\n' || digest.back() == '\r')) digest.pop_back();
  if (digest.size() != 64U || core::internal::sha256Hex(std::string(body)) != digest) {
    reject("RESTART_SET_MALFORMED", "completion marker digest mismatch (truncated or edited)");
  }
  const auto values = parseLines(body);
  if (field(values, "schema") != k_restart_set_contract) {
    reject("RESTART_SET_MALFORMED", "unsupported completion marker schema");
  }
  ReadMarker marker;
  marker.digest_hex = std::move(digest);
  RestartSetManifest& manifest = marker.manifest;
  manifest.generation_id = field(values, "generation_id");
  manifest.member_count = narrow32(parseUnsigned(field(values, "member_count"), "member_count"), "member_count");
  if (manifest.member_count == 0U || manifest.member_count > k_max_members) {
    reject("RESTART_SET_MALFORMED", "implausible member_count");
  }
  if (manifest.member_count > lines) {
    reject("RESTART_SET_MALFORMED", "member_count exceeds the marker's lines");
  }
  manifest.step_index = parseUnsigned(field(values, "step_index"), "step_index");
  manifest.time_code_bits = parseUnsigned(field(values, "time_code_bits"), "time_code_bits");
  manifest.schema_name = field(values, "schema_name");
  manifest.schema_version =
      narrow32(parseUnsigned(field(values, "schema_version"), "schema_version"), "schema_version");
  manifest.config_hash_hex = field(values, "config_hash_hex");
  manifest.members.resize(manifest.member_count);
  for (std::uint32_t index = 0U; index < manifest.member_count; ++index) {
    const std::string prefix = "member." + std::to_string(index) + ".";
    RestartSetMemberRecord& member = manifest.members[index];
    member.member_index = index;
    member.relative_path = field(values, prefix + "path");
    member.file_size = parseUnsigned(field(values, prefix + "file_size"), prefix + "file_size");
    member.payload_sha256_hex = field(values, prefix + "payload_sha256");
  }
  validateManifest(manifest);
  return marker;
}

[[nodiscard]] RestartSetReceipt verifyMemberAgainstMarker(
    std::string_view marker_suffix,
    const std::filesystem::path& member_path,
    const RestartSetDeclaration& declaration,
    std::string_view payload_sha256_hex,
    std::string_view schema_name,
    std::uint32_t schema_version,
    std::string_view config_hash_hex,
    std::uint64_t step_index,
    core::MemoryGovernor* governor = nullptr) {
  const std::filesystem::path member = std::filesystem::absolute(member_path).lexically_normal();
  std::filesystem::path marker_path =
      (member.parent_path() / declaration.marker_relative_path).lexically_normal();
  marker_path += marker_suffix;
  std::array<core::MemoryReservation, 2> leases;  // outlive the marker
  const ReadMarker marker = readMarker(marker_path, governor, &leases);
  const RestartSetManifest& manifest = marker.manifest;
  if (manifest.generation_id != declaration.generation_id ||
      manifest.member_count != declaration.member_count) {
    reject("RESTART_SET_MISMATCH", "file and completion marker belong to different sets");
  }
  if (manifest.schema_name != schema_name || manifest.schema_version != schema_version ||
      manifest.config_hash_hex != config_hash_hex || manifest.step_index != step_index) {
    reject("RESTART_SET_MISMATCH", "file schema, configuration or epoch differs from its accepted set");
  }
  for (const RestartSetMemberRecord& record : manifest.members) {
    const std::filesystem::path listed =
        (marker_path.parent_path() / record.relative_path).lexically_normal();
    std::error_code error;
    const std::uint64_t size = std::filesystem::is_regular_file(listed, error) && !error
        ? std::filesystem::file_size(listed, error)
        : 0U;
    if (error || size == 0U) {
      reject("RESTART_SET_INCOMPLETE",
             "member " + std::to_string(record.member_index) + " is missing: " + listed.string());
    }
    if (size != record.file_size) {
      reject("RESTART_SET_MISMATCH",
             "member " + std::to_string(record.member_index) + " changed size since acceptance");
    }
  }
  const RestartSetMemberRecord& own = manifest.members[declaration.member_index];
  const std::filesystem::path own_listed =
      (marker_path.parent_path() / own.relative_path).lexically_normal();
  std::error_code equivalent_error;
  if (!std::filesystem::equivalent(own_listed, member, equivalent_error) || equivalent_error) {
    reject("RESTART_SET_MISMATCH", "this file is not the one the set accepted as member " +
                                       std::to_string(declaration.member_index));
  }
  if (own.payload_sha256_hex != payload_sha256_hex) {
    reject("RESTART_SET_MISMATCH", "stale or replaced member: payload digest differs from the accepted set");
  }
  return RestartSetReceipt{
      .generation_id = manifest.generation_id,
      .member_count = manifest.member_count,
      .member_index = declaration.member_index,
      .set_digest_hex = marker.digest_hex,
  };
}

}  // namespace

std::string restartSetGenerationId(
    std::string_view config_hash_hex,
    std::uint64_t step_index,
    double time_code,
    std::uint32_t member_count) {
  return core::internal::sha256Hex(
      std::string(k_restart_set_contract) + "|" + std::string(config_hash_hex) + "|" +
      std::to_string(step_index) + "|" + std::to_string(std::bit_cast<std::uint64_t>(time_code)) + "|" +
      std::to_string(member_count));
}

std::string restartSetDeclarationText(const RestartSetDeclaration& declaration) {
  requireAtom(declaration.generation_id, "generation_id");
  requireAtom(declaration.marker_relative_path, "marker path");
  if (declaration.member_count < 2U || declaration.member_index >= declaration.member_count) {
    reject("RESTART_SET_MALFORMED", "a declared set has at least two members and a valid member index");
  }
  const std::string prefix(k_prefix);
  return prefix + "contract=" + std::string(k_restart_set_contract) + "\n" +
      prefix + "generation_id=" + declaration.generation_id + "\n" +
      prefix + "member_count=" + std::to_string(declaration.member_count) + "\n" +
      prefix + "member_index=" + std::to_string(declaration.member_index) + "\n" +
      prefix + "marker=" + declaration.marker_relative_path + "\n";
}

std::optional<RestartSetDeclaration> parseRestartSetDeclaration(std::string_view derived_runtime_state) {
  std::string lines;
  std::size_t begin = 0U;
  while (begin < derived_runtime_state.size()) {
    std::size_t end = derived_runtime_state.find('\n', begin);
    if (end == std::string_view::npos) end = derived_runtime_state.size();
    const std::string_view line = derived_runtime_state.substr(begin, end - begin);
    begin = end + 1U;
    if (line.starts_with(k_prefix)) {
      lines.append(line);
      lines.push_back('\n');
    }
  }
  if (lines.empty()) return std::nullopt;
  const auto values = parseLines(lines);
  const std::string prefix(k_prefix);
  if (field(values, prefix + "contract") != k_restart_set_contract) {
    reject("RESTART_SET_MALFORMED", "unsupported restart set contract");
  }
  RestartSetDeclaration declaration;
  declaration.generation_id = field(values, prefix + "generation_id");
  declaration.member_count = narrow32(
      parseUnsigned(field(values, prefix + "member_count"), "member_count"), "member_count");
  declaration.member_index = narrow32(
      parseUnsigned(field(values, prefix + "member_index"), "member_index"), "member_index");
  declaration.marker_relative_path = field(values, prefix + "marker");
  (void)restartSetDeclarationText(declaration);  // same admissibility rules as the writer
  return declaration;
}

std::uint64_t restartSetMetadataBytes(std::uint32_t member_count, std::uint64_t max_offer_bytes) {
  constexpr const char* k_what = "restart set manifest metadata";
  const auto mul = [](std::uint64_t a, std::uint64_t b) { return core::checkedMemoryBytesMultiply(a, b, k_what); };
  const auto add = [](std::uint64_t a, std::uint64_t b) { return core::checkedMemoryBytesAdd(a, b, k_what); };
  const std::uint64_t offers = mul(member_count, max_offer_bytes);
  // A member's marker lines repeat its offer's values behind their keys.
  const std::uint64_t marker = add(mul(member_count, add(max_offer_bytes, 256U)), 512U);
  // Offers: gathered, round buffer, decoder's text copy and two manifests'
  // strings. Marker: body, written copy, read-back, digest copy and key map.
  // Per member: two manifest records, the parsers' strings and map nodes.
  return add(add(mul(5U, offers), mul(5U, marker)),
             add(mul(member_count, 2U * sizeof(RestartSetMemberRecord) + 1024U), 4096U));
}

void writeRestartSetMarker(
    const std::filesystem::path& marker_path,
    const RestartSetManifest& manifest,
    bool durable_publication) {
  validateManifest(manifest);
  std::string body = "schema=" + std::string(k_restart_set_contract) + "\n";
  body += "generation_id=" + manifest.generation_id + "\n";
  body += "member_count=" + std::to_string(manifest.member_count) + "\n";
  body += "step_index=" + std::to_string(manifest.step_index) + "\n";
  body += "time_code_bits=" + std::to_string(manifest.time_code_bits) + "\n";
  body += "schema_name=" + manifest.schema_name + "\n";
  body += "schema_version=" + std::to_string(manifest.schema_version) + "\n";
  body += "config_hash_hex=" + manifest.config_hash_hex + "\n";
  for (const RestartSetMemberRecord& member : manifest.members) {
    const std::string prefix = "member." + std::to_string(member.member_index) + ".";
    body += prefix + "path=" + member.relative_path + "\n";
    body += prefix + "file_size=" + std::to_string(member.file_size) + "\n";
    body += prefix + "payload_sha256=" + member.payload_sha256_hex + "\n";
  }
  internal::writeTextFileTransactionally(
      marker_path,
      body + std::string(k_digest_key) + core::internal::sha256Hex(body) + "\n",
      durable_publication ? internal::FileDurability::kDurablePublication
                          : internal::FileDurability::kAtomicVisibility);
}

RestartSetReceipt verifyRestartSetMember(
    const std::filesystem::path& member_path,
    const RestartSetDeclaration& declaration,
    std::string_view payload_sha256_hex,
    std::string_view schema_name,
    std::uint32_t schema_version,
    std::string_view config_hash_hex,
    std::uint64_t step_index,
    core::MemoryGovernor* governor) {
  return verifyMemberAgainstMarker(
      {}, member_path, declaration, payload_sha256_hex, schema_name, schema_version, config_hash_hex, step_index,
      governor);
}

RestartSetReceipt verifyStagedRestartSetMember(
    const std::filesystem::path& member_path,
    const RestartSetDeclaration& declaration,
    std::string_view payload_sha256_hex,
    std::string_view schema_name,
    std::uint32_t schema_version,
    std::string_view config_hash_hex,
    std::uint64_t step_index) {
  return verifyMemberAgainstMarker(
      k_restart_set_staged_suffix, member_path, declaration, payload_sha256_hex, schema_name, schema_version, config_hash_hex, step_index);
}

std::filesystem::path restartSetMemberPath(
    const std::filesystem::path& marker_path,
    std::uint32_t member_index,
    std::uint32_t world_size,
    core::MemoryGovernor* governor) {
  core::MemoryReservation lease;
  std::error_code error;
  const std::uint64_t size = std::filesystem::file_size(marker_path, error);
  if (governor != nullptr && !error && size <= k_marker_bytes_per_member * k_max_members) {
    // Text, body copy, key map and member records.
    lease = governor->reserve(
        core::MemoryClass::kCommunication, 8U * size + 4096U, "restart.set_marker_resume");
    lease.commit();
  }
  const ReadMarker marker = readMarker(marker_path);
  if (marker.manifest.member_count != world_size || member_index >= world_size) {
    reject("RESTART_SET_MISMATCH", "the set was written by " +
                                       std::to_string(marker.manifest.member_count) + " ranks, this run has " +
                                       std::to_string(world_size));
  }
  return (marker_path.parent_path() / marker.manifest.members[member_index].relative_path).lexically_normal();
}

bool commitRestartSetMarker(
    const std::filesystem::path& marker_path,
    std::string* durability_error,
    bool durable_publication) {
  std::filesystem::path staged_path = marker_path;
  staged_path += k_restart_set_staged_suffix;
  try {
    internal::atomicReplaceFile(
        staged_path, marker_path,
        durable_publication ? internal::FileDurability::kDurablePublication
                            : internal::FileDurability::kAtomicVisibility);
  } catch (const internal::PublishedButNotDurableError& error) {
    if (durability_error != nullptr) *durability_error = error.what();
    return false;
  }
  return true;
}

void publishStagedRestartMember(
    const std::filesystem::path& staged_path,
    const std::filesystem::path& final_path,
    bool durable_publication) {
  internal::atomicReplaceFile(
      staged_path, final_path,
      durable_publication ? internal::FileDurability::kDurablePublication
                          : internal::FileDurability::kAtomicVisibility);
}

}  // namespace cosmosim::io
