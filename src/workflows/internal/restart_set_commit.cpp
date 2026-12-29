#include "workflows/internal/restart_set_commit.hpp"

#include <bit>
#include <charconv>
#include <cstdint>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "io/internal/transactional_file.hpp"
#include "parallel/internal/distributed_memory_support.hpp"

namespace cosmosim::workflows::internal {
namespace {

constexpr std::string_view k_staged_suffix = ".staged";
constexpr std::size_t k_record_fields = 10U;

void removeQuietly(const std::filesystem::path& path) noexcept {
  std::error_code ignored;
  std::filesystem::remove(path, ignored);
}

[[nodiscard]] std::filesystem::path normalizedAbsolute(const std::filesystem::path& path) {
  return std::filesystem::absolute(path).lexically_normal();
}

// One member's staged and verified identity, as exchanged between ranks.
struct MemberOffer {
  std::string member_index, relative_path, file_size, payload_sha256, generation_id, schema_name,
      schema_version, config_hash, step_index, time_bits;
};

[[nodiscard]] std::string encodeOffer(const MemberOffer& offer) {
  std::string text;
  for (const std::string* value :
       {&offer.member_index, &offer.relative_path, &offer.file_size, &offer.payload_sha256,
        &offer.generation_id, &offer.schema_name, &offer.schema_version, &offer.config_hash,
        &offer.step_index, &offer.time_bits}) {
    if (value->find_first_of("\t\n\r") != std::string::npos) {
      throw std::runtime_error("RESTART_SET_MALFORMED: member field contains a separator");
    }
    text += *value;
    text.push_back('\t');
  }
  text.back() = '\n';
  return text;
}

// Every rank decodes the same gathered bytes, so every rank reaches the same
// verdict: exactly world_size offers, one per index, one common identity.
[[nodiscard]] io::RestartSetManifest buildManifest(
    std::span<const std::uint8_t> gathered, std::uint32_t member_count) {
  const std::string text(gathered.begin(), gathered.end());
  io::RestartSetManifest manifest;
  manifest.member_count = member_count;
  manifest.members.resize(member_count);
  std::vector<bool> seen(member_count, false);
  std::uint32_t offers = 0U;
  std::size_t begin = 0U;
  while (begin < text.size()) {
    const std::size_t end = text.find('\n', begin);
    if (end == std::string::npos) throw std::runtime_error("RESTART_SET_MALFORMED: truncated member offer");
    std::vector<std::string> fields;
    std::size_t at = begin;
    while (at <= end) {
      std::size_t stop = text.find('\t', at);
      if (stop == std::string::npos || stop > end) stop = end;
      fields.push_back(text.substr(at, stop - at));
      at = stop + 1U;
    }
    begin = end + 1U;
    if (fields.size() != k_record_fields) throw std::runtime_error("RESTART_SET_MALFORMED: member offer fields");
    const auto number = [](const std::string& value) {
      std::uint64_t result = 0U;
      const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
      if (value.empty() || parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::runtime_error("RESTART_SET_MALFORMED: member offer number");
      }
      return result;
    };
    const std::uint64_t index = number(fields[0]);
    if (index >= member_count || seen[index]) {
      throw std::runtime_error("RESTART_SET_INCOMPLETE: duplicate or out-of-world member index");
    }
    const std::string generation = fields[4];
    const std::string schema_name = fields[5];
    const auto schema_version = static_cast<std::uint32_t>(number(fields[6]));
    const std::string config_hash = fields[7];
    const std::uint64_t step = number(fields[8]);
    const std::uint64_t time_bits = number(fields[9]);
    if (offers == 0U) {
      manifest.generation_id = generation;
      manifest.schema_name = schema_name;
      manifest.schema_version = schema_version;
      manifest.config_hash_hex = config_hash;
      manifest.step_index = step;
      manifest.time_code_bits = time_bits;
    } else if (manifest.generation_id != generation || manifest.schema_name != schema_name ||
               manifest.schema_version != schema_version || manifest.config_hash_hex != config_hash ||
               manifest.step_index != step || manifest.time_code_bits != time_bits) {
      throw std::runtime_error(
          "RESTART_SET_MISMATCH: ranks disagree on the checkpoint epoch, schema or configuration");
    }
    seen[index] = true;
    manifest.members[index] = io::RestartSetMemberRecord{
        .member_index = static_cast<std::uint32_t>(index),
        .relative_path = fields[1],
        .file_size = number(fields[2]),
        .payload_sha256_hex = fields[3]};
    ++offers;
  }
  if (offers != member_count) throw std::runtime_error("RESTART_SET_INCOMPLETE: a rank offered no member");
  return manifest;
}

}  // namespace

RestartCommitResult commitRestartCheckpoint(const RestartCommitRequest& request) {
  const workflows::RuntimeServices& services = request.services;
  const parallel::MpiContext& mpi = services.mpi_context;
  io::RestartWritePayload& payload = request.payload;
  const bool distributed = request.world_size > 1;
  const bool root = request.world_rank == 0;
  if (request.world_size < 1 || request.world_rank < 0 || request.world_rank >= request.world_size ||
      (distributed && (!mpi.isEnabled() || mpi.worldSize() != request.world_size))) {
    throw std::invalid_argument("restart commit: world size and rank do not match the communicator");
  }

  RestartCommitResult result;
  std::filesystem::path member_path;
  std::filesystem::path staged_path;
  std::filesystem::path marker_path;
  std::filesystem::path staged_marker_path;
  io::RestartSetDeclaration declaration;
  MemberOffer offer;
  core::MemoryReservation metadata_reservation;  // outlives the manifest
  io::RestartSetManifest manifest;
  bool published = false;

  const auto removeStaged = [&]() noexcept {
    removeQuietly(staged_path);
    if (distributed && root && !staged_marker_path.empty()) removeQuietly(staged_marker_path);
  };
  // Only used before the commit point, and only removes files created by this
  // attempt. A serial member's rename is its commit, so it is never removed.
  const auto discard = [&]() noexcept {
    if (distributed && published) removeQuietly(member_path);
    removeStaged();
  };
  const auto stage = [&](std::string_view phase, auto&& body) {
    std::exception_ptr failure;
    try {
      parallel::internal::injectMpiTestFault(mpi, phase);
      body();
    } catch (...) {
      failure = std::current_exception();
    }
    try {
      FailureCoordinator(services).rethrowCollectiveFailure(failure, phase);
    } catch (const core::TerminalCommunicatorFault&) {
      // Local files only; whether a marker exists decides what a reader sees.
      removeStaged();
      throw;
    } catch (...) {
      discard();
      throw;
    }
  };

  stage("restart_set_preflight", [&]() {
    member_path = normalizedAbsolute(request.member_path);
    staged_path = std::filesystem::path(member_path.string() + std::string(k_staged_suffix));
    if (!distributed) return;
    const std::filesystem::path shared = normalizedAbsolute(request.shared_run_directory);
    marker_path = shared / request.marker_filename;
    staged_marker_path = marker_path;
    staged_marker_path += io::k_restart_set_staged_suffix;
    if (root) {
      std::filesystem::create_directories(shared);
      if (std::filesystem::exists(marker_path)) {
        throw std::runtime_error(
            "refusing to overwrite an accepted restart set: remove '" + marker_path.string() +
            "' deliberately to replace it");
      }
    }
    // A complete checkpoint written before the set contract has no marker;
    // it is still a prior accepted checkpoint and is never replaced.
    if (std::filesystem::exists(member_path)) {
      bool legacy = false;
      try {
        legacy = !io::inspectRestartSetDeclaration(member_path).has_value();
      } catch (const std::exception&) {
        legacy = false;  // unreadable: not a usable checkpoint
      }
      if (legacy) {
        throw std::runtime_error(
            "refusing to overwrite an existing checkpoint without a set declaration: '" +
            member_path.string() + "'");
      }
    }
    declaration.generation_id = io::restartSetGenerationId(
        payload.normalized_config_hash_hex, payload.integrator_state->step_index,
        payload.integrator_state->current_time_code, static_cast<std::uint32_t>(request.world_size));
    declaration.member_count = static_cast<std::uint32_t>(request.world_size);
    declaration.member_index = static_cast<std::uint32_t>(request.world_rank);
    declaration.marker_relative_path =
        marker_path.lexically_relative(member_path.parent_path()).generic_string();
    payload.provenance.derived_runtime_state += io::restartSetDeclarationText(declaration);
  });

  stage("restart_member_write", [&]() {
    io::writeRestartCheckpointHdf5(
        staged_path, payload, io::RestartWritePolicy{.memory_governor = services.memory_governor});
  });

  stage("restart_member_verify", [&]() {
    result.verification = io::verifyRestartCheckpointHdf5(
        staged_path, payload, io::RestartVerificationPolicy{.memory_governor = services.memory_governor});
    if (!result.verification.ok) {
      throw std::runtime_error(
          "restart checkpoint streaming verification failed at field '" + result.verification.failed_field +
          "': " + result.verification.detail);
    }
    if (!distributed) return;
    offer.member_index = std::to_string(declaration.member_index);
    offer.relative_path = member_path.lexically_relative(marker_path.parent_path()).generic_string();
    offer.file_size = std::to_string(std::filesystem::file_size(staged_path));
    offer.payload_sha256 = result.verification.payload_sha256_hex;
    offer.generation_id = declaration.generation_id;
    offer.schema_name = result.verification.schema_name;
    offer.schema_version = std::to_string(result.verification.schema_version);
    offer.config_hash = payload.normalized_config_hash_hex;
    offer.step_index = std::to_string(payload.integrator_state->step_index);
    offer.time_bits = std::to_string(std::bit_cast<std::uint64_t>(payload.integrator_state->current_time_code));
  });

  if (distributed) {
    std::vector<std::uint8_t> local_offer;
    std::vector<std::uint8_t> gathered;
    stage("restart_set_offer", [&]() {
      const std::string text = encodeOffer(offer);
      local_offer.assign(text.begin(), text.end());
    });
    // The gathered offers, the manifest and the marker grow with the world
    // size; they are reserved before the gather, and a refusal is collective.
    const std::uint64_t max_offer = mpi.allreduceMaxUint64(local_offer.size());
    stage("restart_set_metadata_admission", [&]() {
      if (services.memory_governor == nullptr) return;
      metadata_reservation = services.memory_governor->reserve(
          core::MemoryClass::kCommunication,
          io::restartSetMetadataBytes(static_cast<std::uint32_t>(request.world_size), max_offer),
          "restart.set_manifest_metadata");
      metadata_reservation.commit();
    });
    try {
      gathered = mpi.allgatherBytesBounded(local_offer);
    } catch (const core::TerminalCommunicatorFault&) {
      removeQuietly(staged_path);
      throw;
    } catch (...) {
      discard();  // agreed inside the gather: every rank reaches this
      throw;
    }
    stage("restart_set_agreement", [&]() {
      manifest = buildManifest(gathered, static_cast<std::uint32_t>(request.world_size));
    });
  }

  stage("restart_member_publish", [&]() {
    try {
      io::publishStagedRestartMember(staged_path, member_path);
    } catch (const io::internal::PublishedButNotDurableError&) {
      published = true;
      throw;
    }
    published = true;
  });

  if (!distributed) return result;

  stage("restart_set_marker", [&]() {
    if (root) io::writeRestartSetMarker(staged_marker_path, manifest);
  });
  // Each rank checks its member against the staged marker the way a restart
  // will, which also fails closed when the ranks do not share the run
  // directory. No reader opens the staged name.
  stage("restart_set_acceptance", [&]() {
    (void)io::verifyStagedRestartSetMember(
        member_path, declaration, result.verification.payload_sha256_hex,
        result.verification.schema_name, result.verification.schema_version,
        payload.normalized_config_hash_hex, payload.integrator_state->step_index);
  });
  // The last agreement before the commit point; nothing of its own to do.
  stage("restart_set_commit", []() {});

  // Only rank 0 learns the outcome of the rename, so no rank may remove
  // anything until it knows it.
  constexpr std::uint64_t k_not_committed = 0U;
  constexpr std::uint64_t k_committed = 1U;
  constexpr std::uint64_t k_committed_unsynced = 2U;
  std::uint64_t outcome = k_not_committed;
  std::exception_ptr failure;
  if (root) {
    try {
      std::string durability_error;
      if (io::commitRestartSetMarker(marker_path, &durability_error)) {
        outcome = k_committed;
      } else {
        outcome = k_committed_unsynced;
        failure = std::make_exception_ptr(
            std::runtime_error("RESTART_SET_DURABILITY_UNCONFIRMED: " + durability_error));
      }
    } catch (...) {
      failure = std::current_exception();
    }
  }
  outcome = mpi.allreduceMaxUint64(outcome);
  if (outcome == k_not_committed) discard();
  if (outcome != k_committed) {
    FailureCoordinator(services).rethrowCollectiveFailure(
        failure, outcome == k_committed_unsynced ? "RESTART_SET_DURABILITY_UNCONFIRMED" : "restart_set_commit");
  }
  result.set_marker_path = marker_path;
  return result;
}

}  // namespace cosmosim::workflows::internal
