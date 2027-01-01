#pragma once

#include <cstddef>
#include <string>

namespace sj3d::leaptool {

// SHA-256 as 64 lower-case hexadecimal digits. Empty if Windows cannot compute it.
std::string sha256_hex(const void* data, size_t size);

}  // namespace sj3d::leaptool
