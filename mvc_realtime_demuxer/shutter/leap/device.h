// A Leap Motion as the preparation sees it. The course of a preparation (prepare.h) only ever talks to this, so it
// can be tried against a Leap made of a script; the real one is in real_device.cpp.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sj3d::leaptool {

// The maker's registers from 0x60 up: its firmware's version, then the factory calibration, which no two devices share.
struct Registers {
    std::array<uint8_t, 160> bytes{};
    bool operator==(const Registers&) const = default;
};

// The maker's 1.7.0 running from the second slot: the only kind this was proven on.
inline bool supported(const Registers& r) { return r.bytes[0] == 0x08 && r.bytes[2] == 0x11 && r.bytes[3] == 0x00; }

// Null: `here` was read from the very Leap whose registers were `kept`, and it is of that kind. Otherwise, why not.
// The firmware alone would not do: every supported Leap has the same.
inline const char* not_the_one(const Registers& here, const Registers& kept) {
    if (!supported(here)) return "not the maker's 1.7.0 in the second slot";
    return here == kept ? nullptr : "the registers kept are not this Leap's";
}

// What the USB shows: nothing, the maker's firmware (f182:0003), our loader (f182:0b00), the emitter (f182:0b01),
// or more than one Leap Motion.
enum class Seen { Absent, Stock, Loader, Emitter, Several };

// What the loader tells of its own start (MarkState of the firmware's garde.h).
struct Mark {
    uint32_t version, slot_seen, did, polls, mark;
};

// The steps of one run, each with its time. The last line is the result: the launcher reads it.
class Log {
public:
    // `heard` gets each line as it is said.
    explicit Log(std::function<void(const std::string&)> heard = {}) : heard_(std::move(heard)) {}
    void say(double at, std::string line) {
        if (lines_.empty()) began_ = at;
        if (heard_) heard_(line);
        times_.push_back(at - began_);
        lines_.push_back(std::move(line));
    }
    const std::vector<std::string>& lines() const { return lines_; }
    // Every line after its time, in seconds since the first one.
    std::string text() const {
        std::string all;
        for (size_t i = 0; i < lines_.size(); ++i) {
            char at[24];
            std::snprintf(at, sizeof at, "%8.3f s  ", times_[i]);
            all += at + lines_[i] + "\n";
        }
        return all;
    }

private:
    std::function<void(const std::string&)> heard_;
    std::vector<std::string> lines_;
    std::vector<double> times_;
    double began_ = 0;
};

class Device {
public:
    virtual ~Device() = default;
    virtual Seen seen() = 0;                    // from the USB identifiers that are there
    virtual bool open_stock() = 0;              // as a camera; false: something else holds it
    virtual bool registers(Registers& out) = 0; // one reading
    virtual void close_stock() = 0;             // always before flash() and flip()
    // Each opens the camera itself, reads the registers again, wants them equal to `kept`, shakes hands, and acts
    // only if `for_good`; each closes behind it.
    virtual bool flash(std::span<const uint8_t> image, const Registers& kept, bool for_good, Log& log) = 0;
    virtual bool flip(const Registers& kept, bool for_good, Log& log) = 0;
    virtual bool mark(Mark& out) = 0;                                  // asked of the loader
    virtual bool found(std::array<uint32_t, 16>& out) = 0;             // the registers the loader found at its start
    virtual bool memory(uint32_t address, std::span<uint8_t> out) = 0; // read through the loader
    virtual double now() = 0;                                          // seconds
    virtual void wait(double seconds) = 0;
};

}  // namespace sj3d::leaptool
