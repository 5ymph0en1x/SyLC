// Carried over from an earlier project of the author (tests/test_leap_glasses.cpp), 2026-12-19, and completed.
#define NOMINMAX
// The glasses beaten by a Leap Motion: here, a Leap made of arithmetic. Its clock runs by
// itself, its answers take their time as over USB, and it keeps the beat with the very
// code the real one runs.
#include <atomic>
#include <cmath>
#include <random>
#include <vector>

#include "rythme.h"
#include "../leap_glasses.h"
#include "../vblank_clock.h"
#include "check.h"
#include "../sequential.h"

#include <windows.h>

using namespace sj3d;

namespace {

struct Order { double at; uint32_t which; };

class FakeLeap : public LeapLink {
public:
    explicit FakeLeap(unsigned seed, double ppm = -37) : dice_(seed), rate_(100800.0 * (1 + ppm * 1e-6)) {}
    double now = 5000;                       // the time of the test, moved by what takes time
    bool there = true;
    std::vector<Order> orders;
    int beats = 0;
    double longest_silence = 0;

    double time_of(uint64_t ticks) const { return (double(ticks) - kStart) / rate_; }
    uint64_t ticks() const { return uint64_t(kStart + now * rate_); }
    void pass(double ms) {
        now += ms;
        while (on_ && rhythm_due(&rhythm_) <= ticks()) {
            orders.push_back({time_of(rhythm_due(&rhythm_)), rhythm_.next});
            rhythm_step(&rhythm_);
        }
    }
    LeapLack find(const std::atomic<bool>&) override { return there ? LeapLack::None : LeapLack::Absent; }
    bool read(LeapState& s) override {
        if (!there) return false;
        const double trip = trip_ms(), before = trip * (0.3 + 0.4 * part_(dice_));
        pass(before);
        s = {};
        s.now = ticks();
        s.ticks_per_s = 100800000;
        s.sent = uint32_t(orders.size());
        s.version = 5;
        pass(trip - before);
        return true;
    }
    bool send(const LeapBeat& b) override {
        if (!there) return false;
        if (last_beat_ > 0) longest_silence = (std::max)(longest_silence, now - last_beat_);
        last_beat_ = now;
        pass(trip_ms());
        ++beats;
        on_ = b.leds != 0;
        if (on_) CHECK(rhythm_set(&rhythm_, b.anchor, b.beat, b.dark, ticks(), 1000));
        return true;
    }
    bool on() const { return on_; }

private:
    static constexpr double kStart = 7.7e11;
    double trip_ms() { return 0.12 + 0.25 * part_(dice_) * part_(dice_) + (part_(dice_) < 0.03 ? 2 * part_(dice_) : 0); }
    std::mt19937 dice_;
    std::uniform_real_distribution<double> part_{0, 1};
    double rate_, last_beat_ = 0;
    bool on_ = false;
    Rhythm rhythm_{};
};

Beat screen_at(double period, double start, double now) {
    Beat b;
    b.nominal = b.period = period;
    b.index = (long long)std::floor((now - start) / period);
    b.anchor = start + double(b.index) * period;
    b.first = start;
    b.on_time = b.anchor;
    b.known = true;
    return b;
}

constexpr double kOled = 1000.0 / 360.008;
const BeatOf kSix{6, 1};

}  // namespace

TEST(leap_beat_stays_on_the_same_refreshes) {
    const double start = 812.3;
    for (int i = 0; i < 4000; ++i) {
        const double now = start + i * 0.71;
        const Beat screen = screen_at(kOled, start, now), glasses = divided(screen, kSix);
        CHECK(glasses.known && glasses.fresh(now) == screen.fresh(now));
        CHECK(std::abs(glasses.period - 6 * kOled) < 1e-9);
        CHECK(glasses.anchor <= screen.anchor + 1e-9 && now - glasses.anchor < glasses.period + 1e-6);
        const double beats = (glasses.anchor - start) / glasses.period;
        CHECK(std::abs(beats - std::round(beats)) < 1e-6);
        CHECK(glasses.index == (long long)std::round(beats));
        CHECK(place_of(screen, glasses) < 1e-6 || kOled - place_of(screen, glasses) < 1e-6);
    }
}

// With the offset at zero, the light of each eye falls in the middle of its own opening.
TEST(leap_orders_open_each_lens_around_its_light) {
    const double start = 100;
    const Shutter s = [] { Shutter t; t.offset_ms = 0; return t; }();
    const Beat screen = screen_at(kOled, start, start + 1000), glasses = divided(screen, kSix);
    const double half = glasses.period / 2, shut_left = shut_left_at(glasses);
    // in order: shut left, open right, shut right, open left; a lens moves a little after
    const double right_opens = shut_left + kDark + kLensLag, right_shuts = shut_left + half + kLensLag;
    for (const double row : {0.0, 0.37, 1.0}) {
        double light = 0, centre = 0, lost = 0;
        for (int r = -2; r < 8; ++r) {
            const double shown = glasses.anchor + r * kOled;
            const Fall f = fall_at(screen, glasses, s, shown, row);
            if (f.eye != Eye::Right || f.beat != glasses.index) continue;
            const double share = light_at(f.from, s.lit);
            const double middle = shown + kOled * (1 - s.scan) + row * s.scan * kOled + kOled / 2;
            light += share;
            centre += share * middle;
            const double out = std::max(0.0, right_opens - (middle - kOled / 2)) + std::max(0.0, middle + kOled / 2 - right_shuts);
            lost += share * std::min(1.0, out / kOled);
        }
        CHECK(std::abs(light - s.lit) < 1e-6);
        CHECK(std::abs(centre / light - (right_opens + right_shuts) / 2) < 1e-6);
        CHECK(lost / light < 0.12);
    }
}

TEST(leap_keeps_the_glasses_on_the_screen) {
    for (const BeatOf of : {BeatOf{6, 1}, BeatOf{15, 2}, BeatOf{36, 5}}) for (unsigned seed = 1; seed <= 6; ++seed) {
        FakeLeap leap(seed, seed % 2 ? -60 : 45);
        LeapPilot pilot(leap);
        const double start = 4321.5;
        std::mt19937 dice(seed);
        std::exponential_distribution<double> late(12.0);       // the thread that hears the screen wakes a little late
        Beat heard;
        heard.nominal = 1000.0 / 360;
        double next = start;
        while (leap.now < 65000) {
            while (next <= leap.now) { heard.heard(next + std::min(1.5, late(dice))); next += kOled; }
            const double wait = pilot.step(divided(heard, of), [&] { return leap.now; });
            CHECK(wait >= 0);
            leap.pass(wait + 0.3);
        }
        CHECK(pilot.beating());
        double worst = 0;
        size_t told = 0;
        for (size_t i = 1; i < leap.orders.size(); ++i) {
            const Order& o = leap.orders[i];
            CHECK(o.which == (leap.orders[i - 1].which + 1) % 4);      // none lost, none twice
            if (o.at < 12000) continue;
            ++told;
            // where this order belongs, from the screen's true refreshes
            const double beat = of.each() * kOled, in = (o.which >= 2 ? beat / 2 : 0) + (o.which % 2 ? kDark : 0);
            const double off = (o.at - in + kDark / 2 + kLensLag - start) / beat;
            worst = std::max(worst, std::abs(off - std::round(off)) * beat);
        }
        CHECK(told > 9800);
        CHECK_MSG(worst < 0.2, "%d/%d: %g ms", of.refreshes, of.beats, worst);                                            // milliseconds; the dark alone lasts 1.05
        CHECK(leap.longest_silence < 1000);                            // it goes dark by itself after 5 s of it
    }
}

// The glasses drop everything at the first thing that looks wrong (seen: one order of the
// four left out, and the lenses go clear). A projector never moves its beat: nor may this.
TEST(leap_beat_never_jumps) {
    for (unsigned seed = 1; seed <= 6; ++seed) {
        FakeLeap leap(seed, seed % 2 ? -60 : 45);
        LeapPilot pilot(leap);
        std::mt19937 dice(seed + 100);
        std::exponential_distribution<double> late(12.0);
        Beat heard;
        heard.nominal = 1000.0 / 360;
        double next = 4321.5;
        while (leap.now < 65000) {
            while (next <= leap.now) { heard.heard(next + std::min(1.5, late(dice))); next += kOled; }
            leap.pass(pilot.step(divided(heard, kSix), [&] { return leap.now; }) + 0.3);
        }
        double worst = 0, from_one_to_the_next = 0, before = 0;
        CHECK(leap.orders.size() > 13500);
        for (size_t i = 4; i < leap.orders.size(); ++i) {
            // from an order to the same one, a beat later
            const double off = leap.orders[i].at - leap.orders[i - 4].at - 6 * kOled;
            worst = std::max(worst, std::abs(off));
            if (i > 4) from_one_to_the_next = std::max(from_one_to_the_next, std::abs(off - before));
            before = off;
        }
        CHECK_MSG(worst < 0.004, "seed %u: a beat %.1f us off", seed, worst * 1000);
        CHECK_MSG(from_one_to_the_next < 0.004, "seed %u: %.1f us", seed, from_one_to_the_next * 1000);
    }
}

// The screen gives another beat (asleep, another mode): then it is followed at once.
TEST(leap_follows_at_once_a_beat_that_moved) {
    FakeLeap leap(3);
    LeapPilot pilot(leap);
    const auto clock = [&] { return leap.now; };
    while (leap.now < 12000) leap.pass(pilot.step(divided(screen_at(kOled, 100, leap.now), kSix), clock) + 0.2);
    const double moved = 100 + 3.1 * kOled;
    while (leap.now < 13500) leap.pass(pilot.step(divided(screen_at(kOled, moved, leap.now), kSix), clock) + 0.2);
    const Order& o = leap.orders.back();
    const double beat = 6 * kOled, in = (o.which >= 2 ? beat / 2 : 0) + (o.which % 2 ? kDark : 0);
    CHECK(std::abs(std::remainder(o.at - in + kDark / 2 + kLensLag - moved, beat)) < 0.2);
}

// Two ways to lose the beat: the screen asleep, the Leap unplugged.
TEST(leap_is_not_told_a_beat_the_screen_no_longer_gives) {
    FakeLeap leap(9);
    LeapPilot pilot(leap);
    const auto clock = [&] { return leap.now; };
    while (leap.now < 9000) leap.pass(pilot.step(divided(screen_at(kOled, 100, leap.now), kSix), clock) + 0.2);
    const int before = leap.beats;
    CHECK(before > 5);
    const Beat stopped = divided(screen_at(kOled, 100, leap.now), kSix);
    leap.pass(400);
    while (leap.now < 12000) leap.pass(pilot.step(stopped, clock) + 0.2);
    CHECK(leap.beats == before);
    leap.there = false;
    CHECK(pilot.step(stopped, clock) < 0);
}

TEST(leap_unplugged_and_plugged_again_beats_again) {
    struct Shared : LeapLink {
        std::atomic<bool> there = false;
        std::atomic<int> beats = 0, dark = 0;
        LeapLack find(const std::atomic<bool>&) override { return there ? LeapLack::None : LeapLack::Taken; }
        bool read(LeapState& s) override { s = {}; s.now = uint64_t(clock_ms() * 100800); s.ticks_per_s = 100800000; return there; }
        bool send(const LeapBeat& b) override { if (!there) return false; ++(b.leds ? beats : dark); return true; }
    };
    auto link = std::make_unique<Shared>();
    Shared& leap = *link;
    const double start = clock_ms();
    const auto wait_for = [](auto&& done) { for (int i = 0; i < 400 && !done(); ++i) Sleep(10); return done(); };
    {
        LeapGlasses glasses(std::move(link), [=] { return divided(screen_at(kOled, start, clock_ms()), kSix); });
        CHECK(wait_for([&] { return glasses.told().lack == LeapLack::Taken; }));
        CHECK(!glasses.told().there);
        leap.there = true;
        CHECK(wait_for([&] { return glasses.told().beating; }));
        leap.there = false;
        CHECK(wait_for([&] { return !glasses.told().there && !glasses.told().beating; }));
        const int before = leap.beats;
        leap.there = true;
        CHECK(wait_for([&] { return leap.beats > before; }));
    }
    // gone with its link: that it was told to go dark is checked on one that outlives it
    struct Lasting : LeapLink {
        explicit Lasting(std::atomic<int>& d) : dark(d) {}
        std::atomic<int>& dark;
        LeapLack find(const std::atomic<bool>&) override { return LeapLack::None; }
        bool read(LeapState& s) override { s = {}; s.now = uint64_t(clock_ms() * 100800); s.ticks_per_s = 100800000; return true; }
        bool send(const LeapBeat& b) override { dark = b.leds ? 0 : 1; return true; }
    };
    std::atomic<int> dark = 0;
    {
        LeapGlasses glasses(std::make_unique<Lasting>(dark), [=] { return divided(screen_at(kOled, start, clock_ms()), kSix); });
        CHECK(wait_for([&] { return glasses.told().beating; }));
        CHECK(dark.load() == 0);
    }
    CHECK(dark.load() == 1);
}

TEST(leap_clock_is_drawn_from_the_screens_own) {
    auto screen = VBlankClock::simulated(kOled);
    auto glasses = VBlankClock::divided(*screen, kSix);
    for (int i = 0; i < 50; ++i) {
        const Beat g = glasses->now(), s = screen->now();
        CHECK(g.known && std::abs(g.period - 6 * kOled) < 1e-9);
        CHECK(std::abs(std::remainder(g.anchor - s.anchor, kOled)) < 1e-6);
        Sleep(1);
    }
    CHECK(glasses->now().fresh(clock_ms()));
}

// Closed while a Leap is being looked for or given its program: it does not make the
// interface wait.
TEST(leap_stops_at_once_while_it_is_looked_for) {
    struct Slow : LeapLink {
        LeapLack find(const std::atomic<bool>& stop) override {
            for (int i = 0; i < 1000 && !stop; ++i) Sleep(10);
            return LeapLack::Broken;
        }
        bool read(LeapState&) override { return false; }
        bool send(const LeapBeat&) override { return false; }
    };
    const double began = clock_ms();
    {
        LeapGlasses glasses(std::make_unique<Slow>(), [=] { return divided(screen_at(kOled, began, clock_ms()), kSix); });
        Sleep(60);
        CHECK(!glasses.told().there && glasses.told().lack == LeapLack::None);   // still looking
    }
    CHECK_MSG(clock_ms() - began < 400, "%g ms", clock_ms() - began);
}

TEST(leap_says_it_is_followed_to_whoever_outlives_it) {
    struct There : LeapLink {
        LeapLack find(const std::atomic<bool>&) override { return LeapLack::None; }
        bool read(LeapState& s) override { s = {}; s.now = uint64_t(clock_ms() * 100800); s.ticks_per_s = 100800000; return true; }
        bool send(const LeapBeat&) override { return true; }
    };
    const double start = clock_ms();
    std::shared_ptr<const std::atomic<bool>> followed;
    {
        LeapGlasses glasses(std::make_unique<There>(), [=] { return divided(screen_at(kOled, start, clock_ms()), kSix); });
        followed = glasses.followed();
        CHECK(!*followed);
        for (int i = 0; i < 400 && !*followed; ++i) Sleep(10);
        CHECK(*followed);
    }
    CHECK(!*followed);
}
