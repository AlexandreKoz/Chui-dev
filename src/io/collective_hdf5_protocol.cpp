#include "io/internal/collective_hdf5_protocol.hpp"

#include "cosmosim/core/build_config.hpp"

#include <cstdlib>
#include <cstring>
#include <string>

#if COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
#include <mpi.h>
#endif

namespace cosmosim::io::internal {
namespace {

thread_local int t_scope_depth = 0;
thread_local bool t_abandoned = false;

[[nodiscard]] int worldRankOrZero() noexcept {
#if COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
  int initialized = 0;
  if (MPI_Initialized(&initialized) != MPI_SUCCESS || initialized == 0) return 0;
  int rank = 0;
  if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) != MPI_SUCCESS) return -1;
  return rank;
#else
  return 0;
#endif
}

// Parses COSMOSIM_MPI_TEST_FAULT=<prefix><point>:<rank> without allocating.
[[nodiscard]] bool faultSpecificationMatches(const char* prefix, const char* point) noexcept {
#if COSMOSIM_ENABLE_TESTS
  const char* raw = std::getenv("COSMOSIM_MPI_TEST_FAULT");
  if (raw == nullptr || *raw == '\0' || point == nullptr) return false;
  const std::size_t prefix_length = std::strlen(prefix);
  const std::size_t point_length = std::strlen(point);
  const char* separator = std::strrchr(raw, ':');
  if (separator == nullptr) return false;
  const std::size_t name_length = static_cast<std::size_t>(separator - raw);
  if (name_length != prefix_length + point_length) return false;
  if (std::strncmp(raw, prefix, prefix_length) != 0) return false;
  if (std::strncmp(raw + prefix_length, point, point_length) != 0) return false;
  char* end = nullptr;
  const long configured = std::strtol(separator + 1, &end, 10);
  if (end == separator + 1 || *end != '\0') return false;
  return configured == static_cast<long>(worldRankOrZero());
#else
  (void)prefix;
  (void)point;
  return false;
#endif
}

}  // namespace

bool collectiveHdf5HandlesAbandoned() noexcept { return t_abandoned; }

CollectiveHdf5Scope::CollectiveHdf5Scope() noexcept { ++t_scope_depth; }

CollectiveHdf5Scope::~CollectiveHdf5Scope() {
  --t_scope_depth;
  if (t_scope_depth <= 0) {
    t_scope_depth = 0;
    t_abandoned = false;
  }
}

void abandonDivergedCollectiveHdf5(const char* phase, std::string_view detail) {
  t_abandoned = true;
  std::string message = "COLLECTIVE_HDF5_DIVERGED: a matched collective HDF5 operation returned "
                        "different statuses on different ranks during ";
  message += phase;
  if (!detail.empty()) {
    message += " (";
    message.append(detail.data(), detail.size());
    message += ")";
  }
  message += "; HDF5 handles abandoned without further collective operations (terminal; no "
             "recovery is attempted)";
  throw CollectiveHdf5DivergenceFault(message);
}

void injectCollectiveHdf5TestFault(const char* point) {
  if (faultSpecificationMatches("", point)) {
    throw std::runtime_error(std::string("test-only injected collective HDF5 preparation failure at ") +
                             point);
  }
}

bool collectiveHdf5StatusFaultArmed(const char* point) noexcept {
  return faultSpecificationMatches("divergence_", point);
}

std::uint64_t collectiveDescriptorMix(std::uint64_t hash, const void* data, std::size_t size) noexcept {
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

CollectiveVerdict collectiveHdf5Vote(bool local_failed, std::uint64_t descriptor) {
  CollectiveVerdict verdict;
#if COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
  std::uint64_t lanes[4] = {local_failed ? 0U : 1U, local_failed ? 1U : 0U, descriptor, ~descriptor};
  std::uint64_t reduced[4] = {0U, 0U, 0U, 0U};
  if (MPI_Allreduce(lanes, reduced, 4, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS) {
    throw parallel::MpiCommunicatorFault("collective HDF5 agreement MPI_Allreduce failed");
  }
  verdict.any_failed = reduced[0] == 0U;
  verdict.all_failed = reduced[1] == 1U;
  // min(h) == ~min(~h) iff every rank contributed the same h.
  verdict.descriptor_mismatch = reduced[2] != ~reduced[3];
#else
  verdict.any_failed = local_failed;
  verdict.all_failed = local_failed;
  (void)descriptor;
#endif
  return verdict;
}

CollectiveHdf5Protocol::CollectiveHdf5Protocol(bool collective) noexcept : m_collective(collective) {
#if !(COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL)
  m_collective = false;
#endif
}

std::uint64_t CollectiveHdf5Protocol::sequenced(std::uint64_t descriptor) noexcept {
  return collectiveDescriptorMixU64(descriptor, m_operation);
}

void CollectiveHdf5Protocol::finishPrepare(const char* point, std::string_view detail,
                                           std::uint64_t descriptor, std::exception_ptr local) {
  ++m_operation;
  ++m_votes;
  const CollectiveVerdict verdict = collectiveHdf5Vote(local != nullptr, sequenced(descriptor));
  if (local != nullptr) std::rethrow_exception(local);
  if (verdict.descriptor_mismatch) {
    // Detected BEFORE the matched call: symmetric, safe common cleanup.
    std::string message = "collective HDF5 operation sequence or metadata differs across ranks at ";
    message += point;
    message += " (";
    message.append(detail.data(), detail.size());
    message += "); refusing before the matched call";
    throw std::runtime_error(message);
  }
  if (verdict.any_failed) {
    std::string message = "collective HDF5 output rejected on a peer rank during ";
    message += point;
    message += " (";
    message.append(detail.data(), detail.size());
    message += ")";
    throw std::runtime_error(message);
  }
}

void CollectiveHdf5Protocol::finishCall(const char* point, std::string_view detail,
                                        std::uint64_t descriptor, int status) {
  if (!m_collective) {
    if (status < 0) {
      std::string message = "HDF5 operation failed during ";
      message += point;
      message += " (";
      message.append(detail.data(), detail.size());
      message += ")";
      throw std::runtime_error(message);
    }
    return;
  }
  bool failed = status < 0;
  if (!failed && !m_status_fault_fired && collectiveHdf5StatusFaultArmed(point)) {
    m_status_fault_fired = true;
    failed = true;
  }
  ++m_votes;
  const CollectiveVerdict verdict = collectiveHdf5Vote(failed, sequenced(descriptor));
  if (verdict.descriptor_mismatch || (verdict.any_failed && !verdict.all_failed)) {
    abandonDivergedCollectiveHdf5(point, detail);
  }
  if (verdict.all_failed) {
    std::string message = "matched collective HDF5 call failed on every rank during ";
    message += point;
    message += " (";
    message.append(detail.data(), detail.size());
    message += "); symmetric rejection, agreed cleanup";
    throw std::runtime_error(message);
  }
}

void CollectiveHdf5Protocol::agree(const char* point, std::string_view detail, std::exception_ptr local,
                                   std::uint64_t descriptor) {
  if (!m_collective) {
    if (local != nullptr) std::rethrow_exception(local);
    return;
  }
  try {
    injectCollectiveHdf5TestFault(point);
  } catch (...) {
    if (local == nullptr) local = std::current_exception();
  }
  if (descriptor == 0U) {
    descriptor = collectiveDescriptorMix(collectiveDescriptorSeed(), std::string_view(point));
  }
  finishPrepare(point, detail, descriptor, local);
}

}  // namespace cosmosim::io::internal
