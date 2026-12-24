#pragma once

// Pass 20C (R20-07): transactional publication of one restart checkpoint step.
// Collective over every rank of the run. See cosmosim/io/restart_set.hpp for
// the acceptance contract.

#include <filesystem>

#include "cosmosim/io/restart_checkpoint.hpp"

namespace cosmosim::workflows {
struct RuntimeServices;
}

namespace cosmosim::workflows::internal {

struct RestartCommitRequest {
  const workflows::RuntimeServices& services;
  std::filesystem::path member_path;           // final name of this rank's file
  std::filesystem::path shared_run_directory;  // holds the set marker
  std::filesystem::path marker_filename;
  // provenance.derived_runtime_state gains this member's set declaration.
  io::RestartWritePayload& payload;
  int world_size = 1;
  int world_rank = 0;
};

struct RestartCommitResult {
  io::RestartVerificationResult verification;
  std::filesystem::path set_marker_path;  // empty for a single-rank run
};

// Order: agreed preflight; write and verify a staged file on every rank; agree
// the complete member set; publish the final names; rank 0 writes the marker
// (the commit point); every rank accepts its member as a reader would. A
// failure at any step before acceptance removes only files this attempt
// created, leaves earlier accepted sets untouched and throws on every rank. A
// terminal communicator fault is rethrown without another collective.
//
// Fault points (tests): restart_set_preflight, restart_member_write,
// restart_member_verify, restart_set_agreement, restart_member_publish,
// restart_set_marker, restart_set_acceptance.
[[nodiscard]] RestartCommitResult commitRestartCheckpoint(const RestartCommitRequest& request);

}  // namespace cosmosim::workflows::internal
