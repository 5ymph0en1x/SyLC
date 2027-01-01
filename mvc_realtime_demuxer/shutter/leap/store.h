// What the PC keeps for each Leap Motion, in captures\leap\<id>\:
//   registers.bin   its 160 registers as the maker left them, kept once and never overwritten
//   sylc-accepted.txt  SyLC's agreement, separate from SyPlay3D, for this device and image
//   failed.txt      a preparation failed, or began and did not end: nothing starts by itself until the player asks
//                   again. It is there from before the first byte written to the device until the loader answers.
//   report.txt      the last report
#pragma once

#include <filesystem>
#include <string>

#include "leap/device.h"

namespace sj3d::leaptool {

class Store {
public:
    explicit Store(std::filesystem::path leap_folder);

    // The first 16 hexadecimal digits of the SHA-256 of its registers: a stock Leap gives no serial number.
    static std::string id(const Registers&);

    enum class Kept { New, Same, Differs, CannotWrite };
    Kept keep(const Registers&);

    // The agreement counts for the image this tool carries, and for no other.
    bool accepted(const std::string& id) const;
    // Keeps the agreement. False: it could not be written, nothing may follow. A suspension stays.
    bool accept(const std::string& id, const std::string& tool_version);

    bool failed(const std::string& id) const;
    // Suspends before the device is written to, on the disk itself: a power cut or a program ended midway leaves a
    // failure. False: it could not be written, nothing may follow.
    bool begin(const std::string& id);
    // Says why, in place of what `begin` wrote. False: it could not be written; what `begin` wrote still suspends.
    bool fail(const std::string& id, const std::string& why);
    // The loader answered as it should: lifts the suspension. False: it is still there.
    bool done(const std::string& id);

    // An empty id: the device could not be told from another, the report goes to the folder itself.
    void report(const std::string& id, const std::string& text);

private:
    std::filesystem::path of(const std::string& id, const wchar_t* file) const;
    std::filesystem::path folder_;
};

}  // namespace sj3d::leaptool
