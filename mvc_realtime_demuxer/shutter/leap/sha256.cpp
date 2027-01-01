#include "leap/sha256.h"

#include <windows.h>
#include <bcrypt.h>

namespace sj3d::leaptool {

std::string sha256_hex(const void* data, size_t size) {
    unsigned char hash[32]{};
    unsigned char nothing = 0;
    PUCHAR from = size ? static_cast<PUCHAR>(const_cast<void*>(data)) : &nothing;
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, from, static_cast<ULONG>(size), hash, sizeof hash) != 0) return {};
    static const char kDigits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(64);
    for (const unsigned char byte : hash) {
        hex += kDigits[byte >> 4];
        hex += kDigits[byte & 0xF];
    }
    return hex;
}

}  // namespace sj3d::leaptool
