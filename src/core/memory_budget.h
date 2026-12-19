#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace slopfab::memory {

// Zero means the override was not supplied. An explicit zero would describe
// a machine without memory, so reject it along with malformed values.
inline size_t parse_limit(const char* name, const char* text) {
  if (!text)
    return 0;
  size_t mib = 0;
  const auto end = text + std::strlen(text);
  const auto result = std::from_chars(text, end, mib);
  if (result.ec != std::errc{} || result.ptr != end || !mib ||
      mib > (std::numeric_limits<size_t>::max() >> 20))
    throw std::invalid_argument(std::string(name) + " must be a positive integer in MiB");
  return mib << 20;
}

inline size_t vram_limit() {
  return parse_limit("SLOPFAB_DEBUG_VRAM_MIB", std::getenv("SLOPFAB_DEBUG_VRAM_MIB"));
}

inline size_t ram_limit() {
  return parse_limit("SLOPFAB_DEBUG_RAM_MIB", std::getenv("SLOPFAB_DEBUG_RAM_MIB"));
}

inline size_t remaining(size_t available, size_t used, size_t limit) {
  return limit ? std::min(available, used < limit ? limit - used : 0) : available;
}

} // namespace slopfab::memory
