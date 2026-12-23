#pragma once

#include <exception>
#include <stdexcept>

namespace cosmosim::core {

// Pass 20A (R20-02): a communicator / process-level fault raised by a
// transport call itself, as distinct from a rank-local application failure or
// an admission refusal. The communicator state is undefined afterwards, so no
// layer may enter another vote, reduction or exchange for it: every failure
// coordinator, transaction and retry loop rethrows it UNCHANGED (local,
// non-communicating rollback of private or in-place state is still allowed).
// It is never retryable and CHUI claims no rank-loss recovery: the run must
// terminate.
//
// The type lives in core so that solver modules which only see an abstract
// transport (mhd::MhdHaloTransport) can recognise it without depending on the
// parallel module; parallel::MpiCommunicatorFault derives from it.
class TerminalCommunicatorFault : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// True when `failure` holds a TerminalCommunicatorFault (or a derived type).
// Never allocates and never throws.
[[nodiscard]] inline bool isTerminalCommunicatorFault(const std::exception_ptr& failure) noexcept {
  if (failure == nullptr) return false;
  try {
    std::rethrow_exception(failure);
  } catch (const TerminalCommunicatorFault&) {
    return true;
  } catch (...) {
    return false;
  }
}

// Leave an agreement path before it votes: rethrows a terminal fault as is.
inline void rethrowTerminalCommunicatorFault(const std::exception_ptr& failure) {
  if (isTerminalCommunicatorFault(failure)) std::rethrow_exception(failure);
}

}  // namespace cosmosim::core
