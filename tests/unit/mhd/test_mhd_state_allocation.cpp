// WP01 regression: MhdDoubleArray / mhdAlignedLaneBytes allocation arithmetic
// and exception safety.
//
// Contract under test (include/cosmosim/core/checked_arithmetic.hpp):
//  * byte capacity = round_up(count * sizeof(double), 64), computed with
//    checked multiplication and checked rounding;
//  * no request may exceed k_max_object_size_bytes (PTRDIFF_MAX);
//  * an impossible request throws a catchable exception BEFORE allocating, is
//    never reported as a small or zero byte count, and a rejected resize
//    leaves the existing array (data, size, capacity) unchanged.
// Every extreme size below is rejected by arithmetic before any allocation is
// attempted, so the test is safe under ASan/UBSan and on small hosts.
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../../support/test_require.hpp"
#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/mhd/mhd_state.hpp"

namespace {

using cosmosim::core::k_max_object_size_bytes;
using cosmosim::mhd::MhdDoubleArray;
using cosmosim::mhd::mhdAlignedLaneBytes;

constexpr std::size_t k_size_max = std::numeric_limits<std::size_t>::max();

template <typename F>
bool throwsCatchable(F&& f) {
  try {
    std::forward<F>(f)();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

void testByteArithmetic() {
  CHUI_REQUIRE(mhdAlignedLaneBytes(1U) == 64U);
  CHUI_REQUIRE(mhdAlignedLaneBytes(7U) == 64U);
  CHUI_REQUIRE(mhdAlignedLaneBytes(8U) == 64U);   // exactly one alignment unit
  CHUI_REQUIRE(mhdAlignedLaneBytes(9U) == 128U);  // one past the boundary
  CHUI_REQUIRE(mhdAlignedLaneBytes(16U) == 128U);
  // Largest valid request: (2^63 - 64) bytes is 64-aligned and <= PTRDIFF_MAX.
  const std::size_t largest_valid_count = (k_max_object_size_bytes - 63U) / sizeof(double);
  CHUI_REQUIRE(mhdAlignedLaneBytes(largest_valid_count) % 64U == 0U);
  CHUI_REQUIRE(mhdAlignedLaneBytes(largest_valid_count) <= k_max_object_size_bytes);
  // Multiplication overflow.
  CHUI_REQUIRE(throwsCatchable([] { (void)mhdAlignedLaneBytes(k_size_max); }));
  CHUI_REQUIRE(throwsCatchable([] { (void)mhdAlignedLaneBytes(k_size_max / 4U); }));
  // Alignment-rounding overflow: the audit reproducer. count*8 does not wrap
  // (0xFFFF...F8) but +63 does; it previously returned 0.
  const std::size_t largest_multiplicative = k_size_max / sizeof(double);
  CHUI_REQUIRE(throwsCatchable([&] { (void)mhdAlignedLaneBytes(largest_multiplicative); }));
  // Maximum-object-size violation without any wrap.
  const std::size_t over_object_size = k_max_object_size_bytes / sizeof(double) + 1U;
  CHUI_REQUIRE(throwsCatchable([&] { (void)mhdAlignedLaneBytes(over_object_size); }));
  // Rounding pushes an in-range byte count over the object-size bound.
  CHUI_REQUIRE(throwsCatchable([&] { (void)mhdAlignedLaneBytes(k_max_object_size_bytes / sizeof(double)); }));
}

void testZeroAndSmall() {
  MhdDoubleArray empty(0U);
  CHUI_REQUIRE(empty.empty() && empty.size() == 0U && empty.ownedCapacityBytes() == 0U && empty.data() == nullptr);
  MhdDoubleArray small(5U, 2.5);
  CHUI_REQUIRE(small.size() == 5U && small.ownedCapacityBytes() == 64U);
  CHUI_REQUIRE(reinterpret_cast<std::uintptr_t>(small.data()) % 64U == 0U);
  for (std::size_t i = 0; i < small.size(); ++i) CHUI_REQUIRE(small[i] == 2.5);
}

void testImpossibleConstructionAndResize() {
  CHUI_REQUIRE(throwsCatchable([] { MhdDoubleArray a(k_size_max / sizeof(double)); }));
  CHUI_REQUIRE(throwsCatchable([] { MhdDoubleArray a(k_max_object_size_bytes / sizeof(double) + 1U); }));

  MhdDoubleArray a(12U, 3.0);
  a[11] = -7.0;
  const double* const data_before = a.data();
  const std::uint64_t capacity_before = a.ownedCapacityBytes();
  for (const std::size_t impossible :
       {k_size_max, k_size_max / sizeof(double), k_max_object_size_bytes / sizeof(double) + 1U}) {
    CHUI_REQUIRE(throwsCatchable([&] { a.resize(impossible, 1.0); }));
    // Strong guarantee: nothing was mutated.
    CHUI_REQUIRE(a.data() == data_before);
    CHUI_REQUIRE(a.size() == 12U);
    CHUI_REQUIRE(a.ownedCapacityBytes() == capacity_before);
    CHUI_REQUIRE(a[0] == 3.0 && a[11] == -7.0);
  }
  a.resize(13U, 4.0);  // still usable afterwards
  CHUI_REQUIRE(a.size() == 13U && a[12] == 4.0);
}

void testCapacityReuseCopyMove() {
  MhdDoubleArray a(16U, 1.0);  // 128 bytes
  const double* const storage = a.data();
  a.resize(9U, 2.0);           // fits in 128 bytes: storage retained, refilled
  CHUI_REQUIRE(a.data() == storage && a.size() == 9U && a.ownedCapacityBytes() == 128U);
  for (std::size_t i = 0; i < a.size(); ++i) CHUI_REQUIRE(a[i] == 2.0);
  a.resize(17U, 5.0);          // needs 192 bytes: fresh allocation
  CHUI_REQUIRE(a.size() == 17U && a.ownedCapacityBytes() == 192U && a[16] == 5.0);

  const MhdDoubleArray copy(a);
  CHUI_REQUIRE(copy.size() == a.size() && copy.data() != a.data() && copy[16] == 5.0);
  CHUI_REQUIRE(copy.ownedCapacityBytes() == 192U);
  MhdDoubleArray assigned;
  assigned = copy;
  CHUI_REQUIRE(assigned.size() == 17U && assigned[3] == 5.0);
  const double* const moved_storage = assigned.data();
  MhdDoubleArray moved(std::move(assigned));
  CHUI_REQUIRE(moved.data() == moved_storage && moved.size() == 17U);
  CHUI_REQUIRE(assigned.size() == 0U && assigned.ownedCapacityBytes() == 0U);  // NOLINT(bugprone-use-after-move)
  MhdDoubleArray move_assigned;
  move_assigned = std::move(moved);
  CHUI_REQUIRE(move_assigned.data() == moved_storage && move_assigned.ownedCapacityBytes() == 192U);
  move_assigned.resize(0U);
  CHUI_REQUIRE(move_assigned.empty() && move_assigned.ownedCapacityBytes() == 0U && move_assigned.data() == nullptr);
}

}  // namespace

int main() {
  testByteArithmetic();
  testZeroAndSmall();
  testImpossibleConstructionAndResize();
  testCapacityReuseCopyMove();
  return 0;
}
