// Counts heap allocations made while armed. Replaces the global allocation
// functions, so include it from exactly one translation unit of a test binary.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>

namespace chui_test {
inline bool g_allocation_count_armed = false;
inline std::size_t g_allocation_count = 0U;

inline void armAllocationCounter() {
  g_allocation_count = 0U;
  g_allocation_count_armed = true;
}
inline std::size_t disarmAllocationCounter() {
  g_allocation_count_armed = false;
  return g_allocation_count;
}
inline void* countedAllocate(std::size_t size, std::size_t alignment) {
  if (g_allocation_count_armed) ++g_allocation_count;
  const std::size_t bytes = size == 0U ? 1U : size;
  void* p = alignment <= alignof(std::max_align_t)
      ? std::malloc(bytes)
      : std::aligned_alloc(alignment, (bytes + alignment - 1U) / alignment * alignment);
  if (p == nullptr) throw std::bad_alloc();
  return p;
}
}  // namespace chui_test

void* operator new(std::size_t size) { return chui_test::countedAllocate(size, alignof(std::max_align_t)); }
void* operator new[](std::size_t size) { return chui_test::countedAllocate(size, alignof(std::max_align_t)); }
void* operator new(std::size_t size, std::align_val_t a) {
  return chui_test::countedAllocate(size, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t size, std::align_val_t a) {
  return chui_test::countedAllocate(size, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
