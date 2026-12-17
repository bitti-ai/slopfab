#pragma once
#include <cstddef>

namespace slopfab {
// A retained view may outlive the SafeTensors header. Hint only the selected
// range and clamp it to that same mapping, just as SafeTensors does.
bool prefetch_mapped_range(const void* base, size_t size, const void* begin, size_t bytes);
} // namespace slopfab
