#include "leap/image.h"

#include <cstring>

namespace sj3d::leaptool {

bool sound(std::span<const uint8_t> image) {
    const auto word = [&](size_t at) { uint32_t w; memcpy(&w, &image[at], 4); return w; };
    if (image.size() < 16 || image.size() > 0x20000 || image.size() % 4 || image[1] != 'Y' || image[3] != 0xB0) return false;
    uint32_t sum = 0;
    for (size_t at = 4; at + 12 <= image.size();) {
        const uint32_t words = word(at);
        at += 8;
        if (!words) return word(at) == sum;
        if (words > (image.size() - at) / 4) return false;
        for (uint32_t i = 0; i < words; ++i, at += 4) sum += word(at);
    }
    return false;
}

}  // namespace sj3d::leaptool
