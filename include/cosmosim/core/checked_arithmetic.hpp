#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace cosmosim::core {

[[nodiscard]] inline std::size_t checkedSizeAdd(
    std::size_t lhs,
    std::size_t rhs,
    std::string_view context) {
  if (rhs > std::numeric_limits<std::size_t>::max() - lhs) {
    throw std::overflow_error(std::string(context) + ": size addition overflows size_t");
  }
  return lhs + rhs;
}

[[nodiscard]] inline std::size_t checkedSizeMultiply(
    std::size_t lhs,
    std::size_t rhs,
    std::string_view context) {
  if (lhs != 0U && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw std::overflow_error(std::string(context) + ": size product overflows size_t");
  }
  return lhs * rhs;
}

[[nodiscard]] inline std::size_t checkedSizeProduct3(
    std::size_t a,
    std::size_t b,
    std::size_t c,
    std::string_view context) {
  return checkedSizeMultiply(checkedSizeMultiply(a, b, context), c, context);
}

[[nodiscard]] inline std::size_t checkedAlignUpSize(
    std::size_t value,
    std::size_t alignment,
    std::string_view context) {
  if (alignment == 0U || (alignment & (alignment - 1U)) != 0U) {
    throw std::invalid_argument(std::string(context) + ": alignment must be a nonzero power of two");
  }
  const std::size_t padded = checkedSizeAdd(value, alignment - 1U, context);
  return padded & ~(alignment - 1U);
}

// Largest byte count any single C++ object may occupy. Pointer differences
// within an object must be representable in std::ptrdiff_t, so allocation
// requests above PTRDIFF_MAX can never describe a valid object and are rejected
// before reaching an allocator (whose failure mode differs: conforming
// operator new throws, sanitizer allocators abort).
inline constexpr std::size_t k_max_object_size_bytes =
    static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

// Byte capacity of an aligned allocation of `count` elements of
// `element_size` bytes: checked count*size product, checked round-up to the
// power-of-two `alignment`, and the maximum-object-size bound. Never wraps to a
// small or zero value for a nonzero impossible request. Throws
// std::overflow_error (arithmetic wrap) or std::length_error (no valid object).
[[nodiscard]] inline std::size_t checkedAlignedObjectBytes(
    std::size_t count,
    std::size_t element_size,
    std::size_t alignment,
    std::string_view context) {
  const std::size_t raw = checkedSizeMultiply(count, element_size, context);
  const std::size_t bytes = alignment <= 1U ? raw : checkedAlignUpSize(raw, alignment, context);
  if (bytes > k_max_object_size_bytes) {
    throw std::length_error(std::string(context) + ": request exceeds the maximum object size");
  }
  return bytes;
}

template <typename TDestination, typename TSource>
[[nodiscard]] constexpr TDestination checkedIntegralNarrow(
    TSource value,
    std::string_view context) {
  static_assert(std::is_integral_v<TDestination> && std::is_integral_v<TSource>);
  if (!std::in_range<TDestination>(value)) {
    throw std::overflow_error(std::string(context) + ": integer value is outside destination range");
  }
  return static_cast<TDestination>(value);
}

}  // namespace cosmosim::core
