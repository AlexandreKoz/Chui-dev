#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace cosmosim::core {

// Non-owning synchronous callback. The callable must outlive the exchange.
// Construction copies only a pointer and a thunk, including at collective entry.
class ByteFragmentConsumer {
 public:
  ByteFragmentConsumer() noexcept = default;

  template <class Callback>
  ByteFragmentConsumer(const Callback& callback) noexcept
      : m_callback(std::addressof(callback)),
        m_invoke([](const void* object, std::size_t source, std::size_t offset,
                    std::span<const std::uint8_t> fragment) {
          (*static_cast<const Callback*>(object))(source, offset, fragment);
        }) {}

  explicit operator bool() const noexcept { return m_invoke != nullptr; }

  void operator()(std::size_t source, std::size_t offset,
                  std::span<const std::uint8_t> fragment) const {
    m_invoke(m_callback, source, offset, fragment);
  }

 private:
  const void* m_callback = nullptr;
  void (*m_invoke)(const void*, std::size_t, std::size_t, std::span<const std::uint8_t>) = nullptr;
};

}  // namespace cosmosim::core
