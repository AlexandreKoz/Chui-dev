#pragma once

// Canonical writer for the normalized configuration text (the hashed,
// provenance-recorded dump). Floating-point values are emitted in the
// shortest round-trip form (std::to_chars, general format) so the dump is
// locale-independent and parses back to the identical double. Every
// serializer that contributes to the normalized text, including the
// CHUI-EXT-PHYS-REF-v1 helpers in config_extended_physics*.cpp, must write
// through this type: a plain std::ostream would format doubles with its
// default 6-significant-digit precision and silently change the config hash.

#include <charconv>
#include <iterator>
#include <sstream>
#include <string>
#include <system_error>

#include "cosmosim/core/config.hpp"

namespace cosmosim::core::internal {

[[nodiscard]] inline std::string roundTripDoubleToString(double value) {
  char buffer[64]{};
  const auto result = std::to_chars(std::begin(buffer), std::end(buffer), value, std::chars_format::general);
  if (result.ec != std::errc{}) {
    throw ConfigError("failed to serialize normalized floating-point value");
  }
  return std::string(buffer, result.ptr);
}

class NormalizedConfigStream {
 public:
  NormalizedConfigStream& operator<<(double value) {
    m_stream << roundTripDoubleToString(value);
    return *this;
  }

  template <typename T>
  NormalizedConfigStream& operator<<(const T& value) {
    m_stream << value;
    return *this;
  }

  [[nodiscard]] std::string str() const { return m_stream.str(); }

 private:
  std::ostringstream m_stream;
};

}  // namespace cosmosim::core::internal
