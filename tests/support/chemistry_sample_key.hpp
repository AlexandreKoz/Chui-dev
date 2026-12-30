#pragma once

// The chemistry evidence sample key computed independently of the production
// code: FNV-1a of "<id>:<step>", then the MurmurHash3 64-bit finalizer.
#include <cstdint>
#include <string_view>

namespace cosmosim::test_support {

inline std::uint64_t chemistrySampleKey(std::string_view text) {
  std::uint64_t key = 14695981039346656037ULL;
  for (const char c : text) key = (key ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
  key = (key ^ (key >> 33U)) * 0xff51afd7ed558ccdULL;
  key = (key ^ (key >> 33U)) * 0xc4ceb9fe1a85ec53ULL;
  return key ^ (key >> 33U);
}

}  // namespace cosmosim::test_support
