// The course of a preparation, apart from the hardware.
//
// A stock Leap Motion is opened as a camera and its registers read twice and kept; with the player's agreement for
// this device and this image, the image is written to its free slot and the device asked to start from it; then the
// loader must appear and tell that it took its own mark off. Anything else is told, and a failure suspends the
// preparations of that device until the player asks again. So does a preparation that never ended: the suspension is
// put down before the first write and lifted once the loader has answered.
#pragma once

#include <string>

#include "leap/device.h"
#include "leap/store.h"

namespace sj3d::leaptool {

// Also the exit codes of SyPlayLeap.
enum class Result { Ready = 0, Failed = 1, Refused = 2, NoConsent = 3, Absent = 4, Unknown = 5 };

struct Options {
    bool accept = false;       // the player has just read the warning and agreed
    bool checks_only = false;  // everything but erasing, writing and switching
    std::string tool_version;
    std::string expected_id;  // bound to the device shown in the SyLC warning
};

// One of: absent, stock new, stock accepted, stock failed, stock unsupported, stock blocked, several, ready,
// emitting. Keeps nothing and writes nothing; a loader is "ready" whatever its mark, which `prepare` looks at.
std::string state(Device&, Store&, std::string* identity = nullptr);

// The last line said begins with "ready", "checks passed", "failed: ", "refused: ", "no consent", "absent" or
// "unknown: ".
Result prepare(Device&, Store&, const Options&, Log&);

// What the loader that answers tells: its mark, the registers it found at its start, its black box. False: none
// answers.
bool loader_report(Device&, std::string& out);

}  // namespace sj3d::leaptool
