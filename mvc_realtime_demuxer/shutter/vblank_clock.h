// Carried over from an earlier project of the author (src/apps/vblank_clock.h), 2026-12-19, and changed for films: see
// docs/superpowers/specs/2026-12-19-sortie-lunettes-actives-design.md, 5.2.
// A screen's clock, heard one vertical blank at a time by a thread of its own.
//
// What DXGI reports of the refreshes (GetFrameStatistics) cannot be used for this:
// when Windows stops composing, the count of refreshes only moves now and then.
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "sequential.h"

namespace sj3d {

// The time every clock here is read against, in milliseconds.
double clock_ms();

class VBlankClock {
public:
    // `device`: the screen's name, as in Screen::device. `nominal_period_ms`: what
    // its mode says. The screen may be absent, go away and come back.
    VBlankClock(const wchar_t* device, double nominal_period_ms, double gain);
    // A clock that no screen gives: for tests, and for trying without the projector.
    static std::unique_ptr<VBlankClock> simulated(double period_ms);
    // A beat drawn from another clock, which must outlive it: for glasses that are beaten on
    // the screen itself.
    static std::unique_ptr<VBlankClock> divided(const VBlankClock& screen, const BeatOf& of);
    ~VBlankClock();
    VBlankClock(const VBlankClock&) = delete;
    VBlankClock& operator=(const VBlankClock&) = delete;

    Beat now() const;
    // Drawn from the screen's own refreshes: it cannot slide against them.
    bool follows_screen() const { return screen_ != nullptr; }
    // False while the screen cannot be found.
    bool listening() const { return listening_; }

private:
    VBlankClock() = default;
    void listen(std::wstring device);

    mutable std::mutex m_;
    Beat beat_;
    double simulated_ = 0, began_ = 0;
    const VBlankClock* screen_ = nullptr;   // divided: the clock it is drawn from
    BeatOf of_;
    std::atomic<bool> quit_ = false, listening_ = false;
    std::thread thread_;
};

}  // namespace sj3d
