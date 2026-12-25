// M01 / C04-05 best-effort admission and optional-work reclaim fixture.
// NOT COMPILED OR RUN in this handoff (the owner reserves build/test stages).
//
// v10 §5.1/§5.2: optional diagnostics cannot reserve mandatory-physics RAM
// and are deferred first on refusal. reserveBestEffort() is refused outside
// the GREEN band of a finite hard limit; a refused mandatory reserve()
// invokes the registered reclaimer once (registering thread only, never for
// kDiagnostic, never re-entrantly) and retries.
#include <cassert>
#include <cstdint>
#include <optional>
#include <thread>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/node_memory_admission.hpp"

namespace {

using cosmosim::core::MemoryAdmissionError;
using cosmosim::core::MemoryClass;
using cosmosim::core::MemoryGovernor;
using cosmosim::core::MemoryGovernorPolicy;
using cosmosim::core::MemoryReservation;

constexpr std::uint64_t k_limit = 1000U;  // amber at 850 bytes (default 8500 bp)

[[nodiscard]] MemoryGovernor makeGovernor() {
  return MemoryGovernor(MemoryGovernorPolicy{.hard_limit_bytes = k_limit});
}

void checkBestEffortBand() {
  MemoryGovernor governor = makeGovernor();
  // Inside the green band: admitted.
  MemoryReservation small = governor.reserveBestEffort(MemoryClass::kDiagnostic, 400U, "test.optional.small");
  // Would reach amber (400 + 500 = 900 >= 850): refused although below the hard limit.
  bool refused = false;
  try {
    (void)governor.reserveBestEffort(MemoryClass::kDiagnostic, 500U, "test.optional.large");
  } catch (const MemoryAdmissionError&) {
    refused = true;
  }
  assert(refused);
  // A mandatory reservation of the same size is still admitted (below the hard limit).
  MemoryReservation mandatory = governor.reserve(MemoryClass::kScratchArena, 500U, "test.mandatory");
  (void)small;
  (void)mandatory;
  // Unlimited policy: best effort behaves like reserve().
  MemoryGovernor unlimited;
  MemoryReservation any = unlimited.reserveBestEffort(MemoryClass::kDiagnostic, 1U << 30U, "test.unlimited");
  (void)any;
}

void checkReclaimBeforeMandatoryRefusal() {
  MemoryGovernor governor = makeGovernor();
  std::optional<MemoryReservation> optional_work;
  optional_work.emplace(governor.reserveBestEffort(MemoryClass::kDiagnostic, 800U, "test.optional"));
  std::uint64_t calls = 0U;
  governor.setBestEffortReclaimer(
      [&] {
        ++calls;
        const bool had = optional_work.has_value();
        optional_work.reset();  // releases the 800 bytes
        return had ? std::uint64_t{800U} : std::uint64_t{0U};
      },
      std::this_thread::get_id());
  // 800 + 600 > 1000: refused, reclaimer releases the optional bytes, retry admitted.
  MemoryReservation mandatory = governor.reserve(MemoryClass::kPhaseResident, 600U, "test.mandatory");
  (void)mandatory;
  assert(calls == 1U);
  assert(!optional_work.has_value());
  assert(governor.bestEffortReclaimCount() == 1U);

  // Nothing left to reclaim: the refusal propagates.
  bool refused = false;
  try {
    (void)governor.reserve(MemoryClass::kPhaseResident, 600U, "test.mandatory.second");
  } catch (const MemoryAdmissionError&) {
    refused = true;
  }
  assert(refused);
  assert(calls == 2U);

  // Diagnostics never trigger the reclaimer.
  refused = false;
  try {
    (void)governor.reserve(MemoryClass::kDiagnostic, 600U, "test.diagnostic");
  } catch (const MemoryAdmissionError&) {
    refused = true;
  }
  assert(refused);
  assert(calls == 2U);

  // Another thread never runs the reclaimer (its owner is single-threaded).
  bool other_refused = false;
  std::thread other([&] {
    try {
      (void)governor.reserve(MemoryClass::kPhaseResident, 600U, "test.other_thread");
    } catch (const MemoryAdmissionError&) {
      other_refused = true;
    }
  });
  other.join();
  assert(other_refused);
  assert(calls == 2U);

  governor.clearBestEffortReclaimer();
}

// Unlimited per-rank policy with a node-shared pool: best-effort work is
// banded against the NODE budget (two co-located governors).
void checkBestEffortNodeBand() {
  cosmosim::core::ProcessLocalNodeMemoryPool pool(1000U);  // node amber at 850
  {
    MemoryGovernor rank_a;  // unlimited per rank
    MemoryGovernor rank_b;
    rank_a.attachNodePool(&pool);
    rank_b.attachNodePool(&pool);
    MemoryReservation mandatory = rank_a.reserve(MemoryClass::kPhaseResident, 700U, "test.node.mandatory");
    MemoryReservation small = rank_b.reserveBestEffort(MemoryClass::kDiagnostic, 100U, "test.node.small");
    bool refused = false;
    try {
      (void)rank_b.reserveBestEffort(MemoryClass::kDiagnostic, 100U, "test.node.over_band");  // 900 >= 850
    } catch (const MemoryAdmissionError&) {
      refused = true;
    }
    assert(refused);
    // Mandatory work may still use the band up to the node capacity.
    MemoryReservation more = rank_a.reserve(MemoryClass::kPhaseResident, 150U, "test.node.mandatory2");
    (void)mandatory;
    (void)small;
    (void)more;
    rank_a.detachNodePool();
    rank_b.detachNodePool();
  }
}

// BAR-B05: another rank may take node memory between the green-band test and
// the take. This pool reproduces that interleaving deterministically.
class RacingNodePool final : public cosmosim::core::NodeMemoryPool {
 public:
  explicit RacingNodePool(std::uint64_t capacity) : m_inner(capacity) {}
  void armPeer(std::uint64_t bytes) { m_peer_bytes = bytes; }
  [[nodiscard]] bool tryAcquire(std::uint64_t bytes) noexcept override { return m_inner.tryAcquire(bytes); }
  // Not marked override so the fixture also builds against a pool interface
  // without a conditional take.
  [[nodiscard]] bool tryAcquireBelow(std::uint64_t bytes, std::uint64_t limit) noexcept {
    runPeer();
    return takeBelow(m_inner, bytes, limit);
  }
  void forceAcquire(std::uint64_t bytes) noexcept override { m_inner.forceAcquire(bytes); }
  void release(std::uint64_t bytes) noexcept override { m_inner.release(bytes); }
  [[nodiscard]] std::uint64_t capacityBytes() const noexcept override { return m_inner.capacityBytes(); }
  [[nodiscard]] std::uint64_t usedBytes() const noexcept override {
    const std::uint64_t used = m_inner.usedBytes();
    runPeer();  // the reader's value is stale from here on
    return used;
  }

 private:
  template <class Pool>
  static bool takeBelow(Pool& pool, std::uint64_t bytes, std::uint64_t limit) noexcept {
    if constexpr (requires { pool.tryAcquireBelow(bytes, limit); }) {
      return pool.tryAcquireBelow(bytes, limit);
    } else {
      return pool.tryAcquire(bytes);
    }
  }
  void runPeer() const noexcept {
    const std::uint64_t bytes = m_peer_bytes;
    m_peer_bytes = 0U;
    (void)m_inner.tryAcquire(bytes);
  }
  mutable cosmosim::core::ProcessLocalNodeMemoryPool m_inner;
  mutable std::uint64_t m_peer_bytes = 0U;
};

void checkBestEffortNodeBandIsAtomic() {
  RacingNodePool pool(1000U);  // node amber at 850
  MemoryGovernor rank_a;
  rank_a.attachNodePool(&pool);
  MemoryReservation mandatory = rank_a.reserve(MemoryClass::kPhaseResident, 700U, "test.race.mandatory");
  pool.armPeer(100U);  // the peer takes 100 while this rank decides
  bool refused = false;
  try {
    MemoryReservation optional = rank_a.reserveBestEffort(MemoryClass::kDiagnostic, 100U, "test.race.optional");
    (void)optional;
  } catch (const MemoryAdmissionError&) {
    refused = true;
  }
  assert(refused);
  assert(pool.usedBytes() == 800U);  // only the two legitimate holders
  // The hard limit for mandatory work is unchanged.
  MemoryReservation rest = rank_a.reserve(MemoryClass::kPhaseResident, 200U, "test.race.to_capacity");
  assert(pool.usedBytes() == 1000U);
  mandatory.release();
  rest.release();
  rank_a.detachNodePool();
}

}  // namespace

int main() {
  checkBestEffortNodeBandIsAtomic();
  checkBestEffortBand();
  checkReclaimBeforeMandatoryRefusal();
  checkBestEffortNodeBand();
  return 0;
}
