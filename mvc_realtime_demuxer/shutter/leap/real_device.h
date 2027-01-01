#pragma once

#include <memory>

#include "leap/device.h"

namespace sj3d::leaptool {

// The Leap Motion plugged into this PC.
std::unique_ptr<Device> real_leap();

}  // namespace sj3d::leaptool
