// The helper only accepts the reviewed leap_slot0-libre.img built into it by embed.cmake.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace sj3d::leaptool {

extern const unsigned char kImage[];
extern const size_t kImageSize;
// Of the file that was proven on a real Leap. The tool refuses to run when what it carries hashes to anything else.
inline constexpr char kImageSha256[] = "dd49f30aa34a68f1c3915fbd9148f62fd5d6581ba412984438561fd62e8c1cf8";

// An image the chip's loader would take: its signature, its sections within its size, its checksum.
bool sound(std::span<const uint8_t> image);

}  // namespace sj3d::leaptool
