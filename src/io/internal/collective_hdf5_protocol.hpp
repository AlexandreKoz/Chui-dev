#pragma once

// Pass 18C3 (R18-07, M16-08, M07-03, M12-04): matched-operation protocol for
// collective (Parallel-HDF5) files.
//
// Contract (every rank, identical order):
//   prepare  - LOCAL work only (names, paths, dataspaces, datatypes, value
//              copies, staging, conversions, error storage). Its outcome is
//              agreed together with an operation descriptor (kind, name,
//              metadata, operation index) BEFORE any rank enters the matched
//              HDF5 call, so a local fault or a rank whose metadata or
//              operation sequence differs is rejected symmetrically.
//   call     - exactly one matched collective HDF5 call returning a status.
//              Between the call returning and the vote nothing allocates
//              (the status is an int on the stack, the phase is a literal).
//              All ranks failed  -> symmetric rejection, identical handle sets,
//                                   agreed common cleanup is safe.
//              Some ranks failed -> the HDF5 handle/metadata state DIVERGED:
//                                   every rank abandons (never closes) its
//                                   handles and throws
//                                   CollectiveHdf5DivergenceFault, a typed
//                                   terminal fault. No further collective HDF5
//                                   operation is entered on that file.
//   agree    - agreement of a deferred local failure (independent raw-data
//              I/O and staging between two matched calls).
// Messages are constructed only after the vote. In non-collective mode
// (serial or rank-local files) prepare/call execute directly and throw
// locally, preserving the earlier behaviour.
//
// No MPI process-loss recovery is claimed: every agreement assumes every
// rank reaches it.

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cosmosim::io::internal {

// Typed terminal fault: a matched collective HDF5 operation returned different
// statuses on different ranks (or the operation sequence diverged after a
// call). Derives from MpiCommunicatorFault so the workflow failure
// coordinators rethrow it without entering another agreement, and the run
// terminates.
class CollectiveHdf5DivergenceFault : public parallel::MpiCommunicatorFault {
 public:
  using parallel::MpiCommunicatorFault::MpiCommunicatorFault;
};

// Handle abandonment after a divergence. While set, CHUI HDF5 handle wrappers
// drop their identifier instead of issuing a (collective) close. The flag is
// scoped by CollectiveHdf5Scope: it is cleared when the OUTERMOST scope on the
// thread ends, so nested writers cannot clear it for an enclosing file.
[[nodiscard]] bool collectiveHdf5HandlesAbandoned() noexcept;

class CollectiveHdf5Scope {
 public:
  CollectiveHdf5Scope() noexcept;
  ~CollectiveHdf5Scope();
  CollectiveHdf5Scope(const CollectiveHdf5Scope&) = delete;
  CollectiveHdf5Scope& operator=(const CollectiveHdf5Scope&) = delete;
};

// Marks the handles abandoned and throws the typed terminal fault.
[[noreturn]] void abandonDivergedCollectiveHdf5(const char* phase, std::string_view detail);

// Test-only local fault injection: COSMOSIM_MPI_TEST_FAULT=<point>:<world rank>
// throws std::runtime_error on the configured rank (no-op without tests).
void injectCollectiveHdf5TestFault(const char* point);
// Test-only status divergence: COSMOSIM_MPI_TEST_FAULT=divergence_<point>:<rank>
// makes the configured rank REPORT a failed status after a successful matched
// call (exercises the terminal path; the real call succeeded everywhere).
[[nodiscard]] bool collectiveHdf5StatusFaultArmed(const char* point) noexcept;

[[nodiscard]] constexpr std::uint64_t collectiveDescriptorSeed() noexcept {
  return 1469598103934665603ULL;
}
[[nodiscard]] std::uint64_t collectiveDescriptorMix(std::uint64_t hash, const void* data,
                                                    std::size_t size) noexcept;
[[nodiscard]] inline std::uint64_t collectiveDescriptorMix(std::uint64_t hash,
                                                           std::string_view text) noexcept {
  hash = collectiveDescriptorMix(hash, text.data(), text.size());
  const std::uint64_t length = text.size();
  return collectiveDescriptorMix(hash, &length, sizeof(length));
}
[[nodiscard]] inline std::uint64_t collectiveDescriptorMixU64(std::uint64_t hash,
                                                              std::uint64_t value) noexcept {
  return collectiveDescriptorMix(hash, &value, sizeof(value));
}

// One agreed verdict: MIN over four uint64 lanes (failure-any, failure-all,
// descriptor, complement of descriptor) in a single MPI_Allreduce.
struct CollectiveVerdict {
  bool any_failed = false;
  bool all_failed = false;
  bool descriptor_mismatch = false;
};
// Collective over MPI_COMM_WORLD when MPI+Parallel-HDF5 is compiled; local
// verdict otherwise. A failing MPI_Allreduce throws MpiCommunicatorFault.
[[nodiscard]] CollectiveVerdict collectiveHdf5Vote(bool local_failed, std::uint64_t descriptor);

class CollectiveHdf5Protocol {
 public:
  explicit CollectiveHdf5Protocol(bool collective) noexcept;

  [[nodiscard]] bool collective() const noexcept { return m_collective; }
  [[nodiscard]] std::uint64_t operationCount() const noexcept { return m_operation; }
  [[nodiscard]] std::uint64_t voteCount() const noexcept { return m_votes; }

  template <typename F>
  void prepare(const char* point, std::string_view detail, std::uint64_t descriptor, F&& fn) {
    if (!m_collective) {
      fn();
      return;
    }
    std::exception_ptr local;
    try {
      fn();
      injectCollectiveHdf5TestFault(point);
    } catch (...) {
      local = std::current_exception();
    }
    finishPrepare(point, detail, descriptor, local);
  }

  // `fn` performs exactly one matched collective HDF5 call and returns its
  // status (negative = failure). It must not throw; an exception is treated
  // as a failed status.
  template <typename F>
  void call(const char* point, std::string_view detail, std::uint64_t descriptor, F&& fn) {
    int status = -1;
    try {
      status = static_cast<int>(fn());
    } catch (...) {
      status = -1;
    }
    finishCall(point, detail, descriptor, status);
  }

  // `descriptor == 0` uses the point name; a nonzero descriptor also agrees
  // rank-uniform structural decisions (preflight digest).
  void agree(const char* point, std::string_view detail, std::exception_ptr local,
             std::uint64_t descriptor = 0U);

 private:
  [[nodiscard]] std::uint64_t sequenced(std::uint64_t descriptor) noexcept;
  void finishPrepare(const char* point, std::string_view detail, std::uint64_t descriptor,
                     std::exception_ptr local);
  void finishCall(const char* point, std::string_view detail, std::uint64_t descriptor, int status);

  CollectiveHdf5Scope m_scope;
  bool m_collective = false;
  bool m_status_fault_fired = false;
  std::uint64_t m_operation = 0U;
  std::uint64_t m_votes = 0U;
};

}  // namespace cosmosim::io::internal
