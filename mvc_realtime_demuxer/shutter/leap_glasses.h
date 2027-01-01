// Carried over from an earlier project of the author (src/apps/leap_glasses.h), 2026-12-19, and changed for films: see
// docs/superpowers/specs/2026-12-19-sortie-lunettes-actives-design.md, 5.2.
// The glasses beaten by a Leap Motion instead of a projector (docs/SHUTTER.md).
//
// Our program in the Leap sends the code of Sony's 3D glasses with its infrared LEDs. It
// keeps the beat by itself; from here it is only told, a few times a second, when a beat
// begins on its own clock and how long one lasts. That beat is a whole number of the fast
// screen's refreshes: nothing slides any more.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "sequential.h"
#include "two_clocks.h"

namespace sj3d {

#pragma pack(push, 1)
// As the emitter's own (leap/firmware/emetteur.c).
struct LeapState {
    uint64_t now;                        // its clock, in ticks
    uint32_t ticks_per_s, sent, skipped, worst_late, on, sensor_errors, version, spare;
};
struct LeapBeat {
    uint64_t anchor, beat;               // ticks; ticks << 32
    uint32_t dark, leds;                 // ticks; bits 0 to 2, 0: no light
};
#pragma pack(pop)

// What is missing for the Leap to beat the glasses.
enum class LeapLack {
    None,
    Absent,         // none is plugged in
    MakersOwn,      // stock firmware, offer preparation in the Shutter glasses output
    NoProgram,      // the emitter's image is not where it was said to be, or is damaged
    Taken,          // another program holds it
    Preparing,      // the preparation tool still owns the loader
    Broken          // it refuses its program, or no longer answers
};

// What is asked of the Leap. Each question takes a fraction of a millisecond.
class LeapLink {
public:
    virtual ~LeapLink() = default;
    // Looks for the emitter, and starts it when the Leap waits for a program: what is
    // missing when it is not there. Seconds may pass; `stop` has it give up at once.
    virtual LeapLack find(const std::atomic<bool>& stop) = 0;
    virtual bool read(LeapState& state) = 0;
    virtual bool send(const LeapBeat& beat) = 0;
};
// `program`: the emitter's image, given to a Leap that waits for one.
std::unique_ptr<LeapLink> leap_over_usb(std::filesystem::path program);

// Keeps the Leap on the beat, one exchange at a time.
//
// What is known of its clock trembles by tens of microseconds, and the glasses let go at
// the first thing that looks wrong, where a projector's beat never moves. So the beat is
// placed once; after that it is only made a hair longer or shorter, drifts to where the
// screen wants it, and learns its true length on the way. It is placed again only when
// the screen itself has moved.
class LeapPilot {
public:
    explicit LeapPilot(LeapLink& link) : link_(link) {}
    // `glasses`: the beat wanted. `clock`: the time, in milliseconds. How long to wait
    // before the next step; negative when the Leap no longer answers.
    double step(const Beat& glasses, const std::function<double()>& clock);
    bool beating() const { return told_at_ > 0; }
    const LeapState& state() const { return state_; }
    const TwoClocks& clocks() const { return clocks_; }

private:
    LeapLink& link_;
    TwoClocks clocks_;
    LeapState state_{};
    double told_at_ = 0;
    double start_ = 0, beat_ = 0, steady_ = 0;   // as told, in ticks: where a beat begins, how
                                                 // long it lasts, and would without correction
    // The screen's beat, listened to for two seconds before anything is told: its first
    // wake-up may have come late, and its length is only as good as that.
    double first_ = -1e300, since_ = 0, from_ = 0;
    long long from_index_ = -1;
};

// The pilot on a thread of its own, through unplugging and plugging again.
class LeapGlasses {
public:
    struct Told {
        bool there = false, beating = false;
        LeapLack lack = LeapLack::None;      // not there: what is missing; None while it is looked for
        long long sent = 0, skipped = 0;     // orders, since the Leap was found
        double doubt_us = 0, spread_us = 0;  // how well its clock is known
    };
    LeapGlasses(std::unique_ptr<LeapLink> link, std::function<Beat()> glasses);
    ~LeapGlasses();                          // the lenses are left alone, the LEDs dark
    LeapGlasses(const LeapGlasses&) = delete;
    LeapGlasses& operator=(const LeapGlasses&) = delete;
    Told told() const;
    // The glasses are being beaten now. It outlives this object: whoever shows the picture
    // asks at every refresh.
    std::shared_ptr<const std::atomic<bool>> followed() const { return followed_; }

private:
    void run();
    std::unique_ptr<LeapLink> link_;
    std::function<Beat()> glasses_;
    mutable std::mutex m_;
    Told told_;
    std::shared_ptr<std::atomic<bool>> followed_ = std::make_shared<std::atomic<bool>>(false);
    std::atomic<bool> quit_ = false;
    std::thread thread_;
};

}  // namespace sj3d
