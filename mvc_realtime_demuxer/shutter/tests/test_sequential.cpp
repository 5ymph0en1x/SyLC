// Carried over from an earlier project of the author (tests/test_sequential.cpp), 2026-12-19, and completed.
#define NOMINMAX
// The sequential output: relief on a fast screen, through shutter glasses that
// another screen makes beat. Here, what it decides without a graphics card.
#include <array>
#include <cmath>
#include <map>
#include <random>
#include <vector>

#include "../vblank_clock.h"
#include "check.h"
#include "../sequential.h"

#include <windows.h>

using namespace sj3d;

namespace {
constexpr double kClock = 1000.0 / 60.0014;   // the projector, in milliseconds
constexpr double kOled = kClock / 6;          // a screen locked to it

// A thread that waits for each vertical blank of a screen: woken late, never early.
struct FakeListener {
    double period, start = 1000.0, now = 1000.0;
    double wake(double late) {
        const double next = std::floor((now - start) / period) + 1;
        return now = start + next * period + late;
    }
    long long blanks() const { return (long long)std::floor((now - start) / period); }
    // How far `at` is from a true blank, in milliseconds.
    double off(double at) const {
        const double turns = (at - start) / period;
        return (turns - std::round(turns)) * period;
    }
};

// A clock that is known exactly.
Beat exact(double period, double start, double now) {
    Beat b;
    b.nominal = b.period = period;
    b.index = (long long)std::floor((now - start) / period);
    b.anchor = start + double(b.index) * period;
    b.first = start;
    b.on_time = b.anchor;
    b.known = true;
    return b;
}

struct Counts {
    int eye[3] = {};
    bool left_then_right = true, right_then_left = true;
};

// What one band is given over `refreshes` of the screen, beat by beat.
std::map<long long, Counts> play(const Shutter& s, double band, double oled_start, int refreshes,
                                 double oled_period = kOled) {
    std::map<long long, Counts> beats;
    long long before = -1;
    for (int r = 0; r < refreshes; ++r) {
        const double shown = oled_start + r * oled_period, now = shown - 2.0;
        const BandTime t = band_at(exact(oled_period, oled_start, now), exact(kClock, 100.0, now), s,
                                   shown, band);
        CHECK_MSG(t.beat >= before, "beat %lld after %lld", t.beat, before);
        before = t.beat;
        Counts& c = beats[t.beat];
        if (t.eye == Eye::Left && c.eye[1]) c.left_then_right = false;
        if (t.eye == Eye::Right && c.eye[0]) c.right_then_left = false;
        ++c.eye[int(t.eye)];
    }
    // The first and the last are cut short.
    beats.erase(beats.begin());
    beats.erase(std::prev(beats.end()));
    return beats;
}
}  // namespace

TEST(sequential_beat_follows_a_late_and_noisy_clock) {
    FakeListener screen{1000.0 / 360.008};
    Beat beat;
    beat.nominal = 1000.0 / 360;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> late(0.0, 0.15);
    long long first = 0;
    bool begun = false;
    const auto listen = [&](double until) {
        for (int i = 0; screen.now < until; ++i) {
            double by = late(rng);
            if (i % 200 == 199) by += 4.0;             // held up
            if (i % 500 == 499) by += screen.period;   // one blank not heard at all
            beat.heard(screen.wake(by));
            if (!begun) first = screen.blanks();
            begun = true;
        }
        for (int i = 0; i < 20; ++i) beat.heard(screen.wake(late(rng)));
    };
    listen(screen.start + 3000);
    CHECK(beat.known);
    CHECK_MSG(std::abs(beat.period / screen.period - 1) < 5e-5, "%.8f for %.8f", beat.period,
              screen.period);
    CHECK_MSG(std::abs(screen.off(beat.anchor)) < 0.1, "%g ms", screen.off(beat.anchor));
    CHECK_MSG(beat.index == screen.blanks() - first, "%lld for %lld", beat.index,
              screen.blanks() - first);
    listen(screen.start + 60000);
    CHECK_MSG(std::abs(beat.period / screen.period - 1) < 2e-6, "%.8f for %.8f", beat.period,
              screen.period);
    CHECK(beat.index == screen.blanks() - first);
}

TEST(sequential_beat_starts_again_when_the_rhythm_is_lost) {
    FakeListener screen{1000.0 / 360.008};
    Beat beat;
    beat.nominal = 1000.0 / 360;
    while (screen.now < screen.start + 1000) beat.heard(screen.wake(0.05));
    const long long before = beat.index;
    // The same screen, half a period away: another mode, or a beat caught wrongly.
    screen.start += screen.period * 0.5;
    const double until = screen.now + 3000;
    while (screen.now < until) beat.heard(screen.wake(0.05));
    CHECK(beat.known);
    CHECK_MSG(std::abs(screen.off(beat.anchor)) < 0.1, "%g ms", screen.off(beat.anchor));
    CHECK_MSG(before > 300 && beat.index < 1080 && beat.index > 1000, "%lld", beat.index);
}

TEST(sequential_beat_is_stale_when_the_screen_falls_silent) {
    Beat beat;
    beat.nominal = kClock;
    CHECK(!beat.fresh(0));
    for (int i = 0; i < 10; ++i) beat.heard(100.0 + i * kClock);
    const double last = 100.0 + 9 * kClock;
    CHECK(beat.fresh(last + 1.0));
    CHECK(beat.fresh(last + 19 * kClock));
    CHECK(!beat.fresh(last + 21 * kClock));
}

TEST(sequential_band_gets_its_lit_refreshes_per_opening) {
    for (int phase = 0; phase < 12; ++phase)
        for (const double band : {0.05, 0.5, 0.95})
            for (const double lit : {2.0, 1.0, 0.0}) {
                Shutter s;
                s.lit = lit;
                const int want = lit == 0 ? 3 : int(lit);
                const auto beats = play(s, band, 500.0 + phase * 0.137, 3600);
                CHECK(beats.size() >= 597);
                for (const auto& [beat, c] : beats)
                    CHECK_MSG(c.eye[0] == want && c.eye[1] == want && c.eye[2] == 6 - 2 * want,
                              "beat %lld, lit %g, band %g, phase %d: %d left, %d right, %d dark",
                              beat, lit, band, phase, c.eye[0], c.eye[1], c.eye[2]);
            }
}

// Two refreshes lit out of three suit 360 Hz. At 240 an opening has only two, and both
// lit would leave the lenses no dark one to switch in.
TEST(sequential_opening_always_keeps_a_dark_refresh) {
    const struct { double hz, kept, want; } cases[] = {
        {360, 2, 2}, {359.33, 2, 2}, {240, 2, 1}, {300, 2, 1.5}, {480, 2, 2}, {480, 3, 3}, {240, 1, 1},
        {360, 3, 2}, {240, 0, 1},     // all of them lit, kept from before
        {120, 2, 1}, {60, 2, 1}};     // too slow for a dark one: the least there is
    for (const auto& c : cases) {
        Shutter s;
        s.lit = c.kept;
        const bool changed = leave_a_dark(s, 1000.0 / c.hz, 1000.0 / 60);
        CHECK_MSG(s.lit == c.want && changed == (c.want != c.kept), "%g Hz, %g lit: %g", c.hz, c.kept, s.lit);
    }
    // Glasses that open twice per picture have half the time.
    Shutter twice;
    twice.cycles = 2;
    CHECK(leave_a_dark(twice, 1000.0 / 360, 1000.0 / 60) && twice.lit == 1);
    Shutter none;
    CHECK(!leave_a_dark(none, 0, 1000.0 / 60) && none.lit == 2);
    // At 240 Hz, what each eye is then given, wherever the two clocks have slid to.
    for (int phase = 0; phase < 12; ++phase)
        for (const double band : {0.05, 0.5, 0.95}) {
            Shutter s;
            leave_a_dark(s, kClock / 4, kClock);
            for (const auto& [beat, c] : play(s, band, 500.0 + phase * 0.31, 2400, kClock / 4))
                CHECK_MSG(c.eye[0] == 1 && c.eye[1] == 1 && c.eye[2] == 2,
                          "beat %lld, band %g, phase %d: %d left, %d right, %d dark", beat, band, phase,
                          c.eye[0], c.eye[1], c.eye[2]);
        }
}

namespace {

// What the open lens lets through: 7.3 ms, with a slope of one millisecond each way.
double through_the_lens(double from_ms, double period) {
    double sum = 0;
    for (int i = 0; i < 24; ++i) {
        const double at = from_ms + ((i + 0.5) / 24 - 0.5) * period;
        sum += std::clamp(7.3 * 0.5 + 0.5 - std::abs(at), 0.0, 1.0) * period / 24;
    }
    return sum;
}

// The light an eye receives from a row during one beat, the glasses being `wrong`
// milliseconds away from where the offset puts them.
double light_of(const Shutter& s, double slot, double row, double wrong, Eye want, double period = kOled) {
    double sum = 0;
    const Beat oled = exact(period, 500.0, 600.0), clock = exact(kClock, 500.0, 600.0);
    for (int k = 0; k < int(std::lround(kClock / period)); ++k) {
        const Fall f = fall_at(oled, clock, s, clock.anchor + slot + k * period, row);
        if (f.eye == want) sum += light_at(f.from, s.lit) * through_the_lens(f.from * period + wrong, period);
    }
    return sum;
}

}  // namespace

// Seen by the player on 18 December 2026: a line across the screen that climbs it in
// some minutes, and flickers. It is where the rounding to whole refreshes changes side.
TEST(sequential_light_has_no_edge_wherever_the_clocks_slide) {
    Shutter s;
    for (const double wrong : {0.0, 0.5, -0.5}) {
        double edge = 0, jump = 0, least = 1e9, most = 0;
        std::array<double, 97> before{};
        for (int p = 0; p <= 400; ++p)
            for (int row = 0; row <= 96; ++row) {
                const double light = light_of(s, kOled * p / 400, row / 96.0, wrong, Eye::Left);
                static double above = 0;
                if (row) edge = std::max(edge, std::abs(light - above));
                if (p) jump = std::max(jump, std::abs(light - before[row]));
                above = before[row] = light;
                least = std::min(least, light), most = std::max(most, light);
            }
        CHECK_MSG(edge < 0.01 * most, "offset wrong by %g ms: an edge of %.1f %% on the screen", wrong, 100 * edge / most);
        CHECK_MSG(jump < 0.01 * most, "offset wrong by %g ms: a jump of %.1f %% as the clocks slide", wrong, 100 * jump / most);
        CHECK_MSG(least > 0.85 * most, "offset wrong by %g ms: from %.0f %% of the light on", wrong, 100 * least / most);
    }
}

// The clocks are heard with a tremble of some hundredths of a millisecond.
TEST(sequential_light_does_not_flicker_when_the_clocks_tremble) {
    std::mt19937 rng(3);
    std::normal_distribution<double> noise(0, 0.03);
    Shutter s;
    double most = 0;
    int seen = 0;
    for (int row = 0; row < 96; ++row) {
        double before = -1;
        for (int beat = 0; beat < 200; ++beat) {
            const double light = light_of(s, 2.0 + noise(rng), (row + 0.5) / 96, 0.5, Eye::Left);
            if (before >= 0 && std::abs(light - before) > 0.03 * before) ++seen;
            most = std::max(most, std::abs(light - before) / light * (before >= 0));
            before = light;
        }
    }
    CHECK_MSG(seen == 0, "%d flickers, up to %.0f %%", seen, 100 * most);
}

// As much light for every row at every slide, and always in the middle of the opening:
// that is the offset following the clocks by itself.
TEST(sequential_light_is_always_as_much_and_centred) {
    for (const double per_beat : {6.0, 4.0})
        for (int p = 0; p < 50; ++p)
            for (const double row : {0.0, 0.31, 0.5, 1.0}) {
                Shutter s;
                const double period = kClock / per_beat;
                leave_a_dark(s, period, kClock);
                double sum[2] = {}, centre[2] = {};
                const Beat oled = exact(period, 500.0, 600.0), clock = exact(kClock, 500.0, 600.0);
                for (int k = 0; k < int(per_beat); ++k) {
                    const Fall f = fall_at(oled, clock, s, clock.anchor + period * p / 50 + k * period, row);
                    const double light = light_at(f.from, s.lit);
                    sum[int(f.eye)] += light;
                    centre[int(f.eye)] += light * f.from;
                }
                for (int eye = 0; eye < 2; ++eye)
                    CHECK_MSG(std::abs(sum[eye] - s.lit) < 1e-6 && std::abs(centre[eye]) < 1e-6,
                              "%g a beat, slide %d, row %g, eye %d: %g refreshes, %g off", per_beat, p, row, eye,
                              sum[eye], centre[eye]);
            }
}

// What is drawn, strip by strip, is what was reckoned for each row.
TEST(sequential_strips_say_the_light_of_each_row) {
    constexpr int kBands = 96, kRows = 1440;
    Shutter s;
    for (int k = 0; k < 60; ++k) {
        const Beat oled = exact(kOled, 500.0, 600.0), clock = exact(kClock, 100.3, 600.0);
        const double shown = 600.0 + k * 0.37;
        Fall falls[kBands];
        int slot[kBands];
        Strip strips[kBands];
        for (int i = 0; i < kBands; ++i) {
            falls[i] = fall_at(oled, clock, s, shown, (i + 0.5) / kBands);
            slot[i] = int(falls[i].beat & 3);
        }
        const int made = strips_of(falls, slot, kBands, kRows, s.scan, strips);
        CHECK(made >= 1 && made <= 3 && strips[0].top == 0 && strips[made - 1].bottom == kRows);
        for (int n = 0; n < made; ++n) {
            if (n) CHECK(strips[n].top == strips[n - 1].bottom);
            for (int y = strips[n].top; y < strips[n].bottom; ++y) {
                const Fall f = fall_at(oled, clock, s, shown, (y + 0.5) / kRows);
                const double light = light_at(strips[n].first + (y + 0.5) * strips[n].per_row, s.lit);
                const double want = f.eye == strips[n].eye ? light_at(f.from, s.lit) : 0;
                CHECK_MSG(std::abs(light - want) < 0.004, "row %d: %g, not %g", y, light, want);
            }
        }
    }
}

TEST(sequential_band_swaps_eyes_and_counts_cycles) {
    Shutter s;
    s.swapped = false;
    for (const auto& [beat, c] : play(s, 0.5, 500.0, 600)) CHECK(c.left_then_right);
    s.swapped = true;
    for (const auto& [beat, c] : play(s, 0.5, 500.0, 600)) CHECK(c.right_then_left);
    const size_t once = play(s, 0.5, 500.0, 3600).size();
    s.cycles = 2;
    s.lit = 1;
    const auto twice = play(s, 0.5, 500.0, 3600);
    CHECK_MSG(twice.size() >= 2 * once && twice.size() <= 2 * once + 2, "%zu for %zu",
              twice.size(), once);
    for (const auto& [beat, c] : twice) CHECK(c.eye[0] == 1 && c.eye[1] == 1 && c.eye[2] == 1);
}

TEST(sequential_band_low_on_the_screen_is_later) {
    Shutter s;
    s.scan = 0.9;
    const Beat oled = exact(kOled, 500.0, 600.0), clock = exact(kClock, 100.0, 600.0);
    // The refresh time at which a band passes into the next beat.
    const auto passes = [&](double band) {
        const long long from = band_at(oled, clock, s, 600.0, band).beat;
        double shown = 600.0;
        while (band_at(oled, clock, s, shown, band).beat == from) shown += 0.001;
        return shown;
    };
    const double apart = passes(0.05) - passes(0.95);
    CHECK_MSG(std::abs(apart - 0.9 * 0.9 * kOled) < 0.01, "%g ms", apart);
}

TEST(sequential_next_refresh_is_never_the_one_about_to_pass) {
    const Beat oled = exact(kOled, 500.0, 700.0);
    for (double now = 700.0; now < 700.0 + 3 * kOled; now += 0.01) {
        const double shown = next_refresh(oled, now);
        CHECK_MSG(shown - now > 0.4 - 1e-9 && shown - now <= kOled + 0.4 + 1e-9, "%g ms ahead",
                  shown - now);
        const double turns = (shown - 500.0) / kOled;
        CHECK(std::abs(turns - std::round(turns)) < 1e-6);
    }
}

TEST(sequential_lock_starts_flat_and_needs_a_steady_second) {
    Lock lock;
    CHECK(!lock.relief());
    for (double now = 0; now < 990; now += 2.78) lock.observe(now, true, true, 0.02);
    CHECK(!lock.relief());
    for (double now = 990; now < 1100; now += 2.78) lock.observe(now, true, true, 0.02);
    CHECK(lock.relief());
}

TEST(sequential_lock_waits_for_a_measured_slide) {
    Lock lock;
    for (double now = 0; now < 3000; now += 2.78) lock.observe(now, true, false, 0.0);
    CHECK(!lock.relief());
}

TEST(sequential_lock_ignores_a_tenth_of_a_millisecond_per_second) {
    Lock lock;
    for (double now = 0; now < 5000; now += 2.78) lock.observe(now, true, true, 0.1);
    CHECK(lock.relief());
    // A burst that does not last.
    for (double now = 5000; now < 6500; now += 2.78) lock.observe(now, true, true, 1.2);
    CHECK(lock.relief());
    for (double now = 6500; now < 9000; now += 2.78) lock.observe(now, true, true, -0.1);
    CHECK(lock.relief());
}

TEST(sequential_lock_goes_flat_after_two_drifting_seconds) {
    Lock lock;
    for (double now = 0; now < 2000; now += 2.78) lock.observe(now, true, true, 0.0);
    CHECK(lock.relief());
    for (double now = 2000; now < 3900; now += 2.78) lock.observe(now, true, true, -1.9);
    CHECK(lock.relief());
    for (double now = 3900; now < 4100; now += 2.78) lock.observe(now, true, true, -1.9);
    CHECK(!lock.relief());
    // And comes back by itself.
    for (double now = 4100; now < 5200; now += 2.78) lock.observe(now, true, true, 0.0);
    CHECK(lock.relief());
}

TEST(sequential_lock_goes_flat_at_once_without_a_clock) {
    Lock lock;
    for (double now = 0; now < 2000; now += 2.78) lock.observe(now, true, true, 0.0);
    CHECK(lock.relief());
    lock.observe(2003, false, true, 0.0);
    CHECK(!lock.relief());
    lock.observe(2006, true, true, 0.0);
    CHECK(!lock.relief());
}

TEST(sequential_lock_is_flat_again_after_a_restart) {
    Lock lock;
    for (double now = 0; now < 2000; now += 2.78) lock.observe(now, true, true, 0.0);
    lock.restart();
    CHECK(!lock.relief());
    for (double now = 2000; now < 2900; now += 2.78) lock.observe(now, true, true, 0.0);
    CHECK(!lock.relief());
}

TEST(sequential_slide_reads_a_drift_and_none) {
    const auto read = [](double oled_period) {
        Slide slide;
        CHECK(!slide.ready());
        for (double now = 200.0; now < 3200.0; now += oled_period) {
            const Beat oled = exact(oled_period, 150.0, now), clock = exact(kClock, 100.0, now);
            slide.sample(now, place_of(oled, clock), oled.period);
            if (now < 1100.0) CHECK(!slide.ready());
        }
        CHECK(slide.ready());
        return slide.per_second();
    };
    const double loose = read(1000.0 / 359.33), locked = read(kOled);
    CHECK_MSG(std::abs(loose) > 1.7 && std::abs(loose) < 2.1, "%g ms/s", loose);
    CHECK_MSG(std::abs(locked) < 0.05, "%g ms/s", locked);
    Slide slide;
    slide.sample(0, 0.1, kOled);
    slide.sample(1500, 0.1, kOled);
    CHECK(slide.ready());
    slide.restart();
    CHECK(!slide.ready());
}

TEST(sequential_slide_is_not_fooled_by_anchors_that_tremble) {
    Slide slide;
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> tremble(-0.06, 0.06);
    for (double now = 0; now < 4000.0; now += kOled) {
        double place = 1.3 + tremble(rng);
        slide.sample(now, place, kOled);
    }
    CHECK_MSG(std::abs(slide.per_second()) < 0.1, "%g ms/s", slide.per_second());
}

TEST(sequential_beat_is_not_fooled_by_a_screen_that_answers_at_once) {
    Beat beat;
    beat.nominal = kClock;
    double now = 100.0;
    for (int i = 0; i < 60; ++i) beat.heard(now += kClock);
    CHECK(beat.fresh(now + 1.0));
    // A screen asleep, or gone behind a link that stays up: the wait for its blank
    // returns at once, again and again.
    const double asleep = now;
    bool stale_in_time = false;
    while (now < asleep + 2000.0) {
        beat.heard(now += 1.3);
        if (now > asleep + 400.0 && !beat.fresh(now)) stale_in_time = true;
        if (now > asleep + 400.0) CHECK_MSG(!beat.fresh(now), "fresh %g ms after the last true blank", now - asleep);
    }
    CHECK(stale_in_time);
    // The screen comes back.
    for (int i = 0; i < 120; ++i) beat.heard(now += kClock);
    CHECK(beat.fresh(now + 1.0));
}

TEST(sequential_picture_ahead_is_for_the_refresh_it_will_be_seen_at) {
    Beat oled;
    oled.nominal = oled.period = 2.0, oled.anchor = oled.first = 100.0, oled.known = true;
    const auto near_to = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    // One picture at a time: the next refresh, as before.
    CHECK(near_to(refresh_due(oled, 100.1, -1, true, 1), 102.0));
    // Three ahead: two others are already waiting for the refreshes in between.
    CHECK(near_to(refresh_due(oled, 100.1, -1, true, 3), 106.0));
    CHECK(near_to(refresh_due(oled, 102.1, 106.0, true, 3), 108.0));
    // The thread was held up past a refresh and finds two places free: the first
    // picture takes the place after the last one asked for, and so does the second.
    CHECK(near_to(refresh_due(oled, 106.2, 108.0, false, 3), 110.0));
    CHECK(near_to(refresh_due(oled, 106.3, 110.0, false, 3), 112.0));
    // Nothing waits any more: never a refresh that has gone by.
    CHECK(near_to(refresh_due(oled, 121.0, 110.0, false, 3), 122.0));
    // A picture stayed one refresh too long: the queue has slipped by one, and the
    // next picture is again for the refresh it will really be seen at.
    CHECK(near_to(refresh_due(oled, 106.1, 108.0, true, 3), 112.0));
}

TEST(sequential_way_to_the_screen_is_made_up_for) {
    Landing way;
    CHECK(!way.known() && way.correction() == 0);
    // Windows composes: every picture is seen two refreshes after the one meant.
    for (int i = 0; i < Landing::kSeen; ++i) way.observe(2);
    CHECK(way.known() && way.lag() == 2 && way.correction() == 0);
    // A card that is late now and then moves nothing.
    for (int i = 0; i < 400; ++i) way.observe(i % 4 ? 2 : 3);
    CHECK_MSG(way.lag() == 2, "%d after a few late pictures", way.lag());
    // Windows gives the window a plane of its own: the pictures come at once.
    for (int i = 0; i < 2 * Landing::kSeen; ++i) way.observe(0);
    CHECK_MSG(way.lag() == 0 && way.correction() == -2, "%d once straight", way.lag());
    // What cannot be is left out, and a new start knows nothing.
    for (int i = 0; i < 400; ++i) way.observe(i % 2 ? -3 : 40);
    CHECK(way.lag() == 0);
    way.restart();
    CHECK(!way.known());
}

TEST(sequential_way_to_the_screen_is_believed_from_more_than_half) {
    Landing way;
    for (int i = 0; i < Landing::kSeen; ++i) way.observe(i % 10 < 7 ? 0 : 1);
    CHECK_MSG(way.known() && way.lag() == 0 && way.correction() == -2, "lag %d", way.lag());
    // Half and half speaks for neither: what was believed stays.
    for (int i = 0; i < 4 * Landing::kSeen; ++i) way.observe(i % 2 ? 2 : 3);
    CHECK_MSG(way.lag() == 0, "lag %d", way.lag());
}

TEST(sequential_output_gives_up_the_straight_way_only_to_a_refresh_that_varies_under_it) {
    // Seen: the game had the screen in variable refresh before the output came in
    // front of it, and never again once the output was there.
    StraightWay way;
    CHECK(!way.give_up(true, 0));
    CHECK(!way.give_up(true, 300));
    for (int i = 0; i < 5; ++i) CHECK(!way.give_up(false, 2000));
    // One look is not enough, nor two with a steady one in between.
    CHECK(!way.give_up(true, 2000));
    CHECK(!way.give_up(false, 2000));
    CHECK(!way.give_up(true, 2000));
    // Hidden meanwhile: what was seen before does not count.
    CHECK(!way.give_up(true, 100));
    CHECK(!way.give_up(true, 2000));
    CHECK(way.give_up(true, 2000));
}

TEST(sequential_output_window_covers_its_screen_but_under_variable_refresh) {
    CHECK(rows_of_output(1440, false) == 1440);
    CHECK(rows_of_output(1440, true) == 1439);
    CHECK(rows_of_output(1, true) == 1);
}

TEST(sequential_beat_counts_the_times_it_lost_its_screen) {
    Beat beat;
    beat.nominal = kOled;
    double now = 100.0;
    for (int i = 0; i < 400; ++i) beat.heard(now += kOled);
    CHECK(beat.restarts == 0);
    // The screen is shown another way and its blanks move: the beat is caught again.
    for (int moves = 1; moves <= 2; ++moves) {
        now += 0.4 * kOled;
        for (int i = 0; i < 100; ++i) beat.heard(now += kOled);
        CHECK_MSG(beat.restarts == moves, "%lld after %d moves", beat.restarts, moves);
    }
}

TEST(sequential_beat_length_follows_the_cycles) {
    Shutter s;
    CHECK(std::abs(beat_ms(kClock, s) - kClock) < 1e-12);
    s.cycles = 2;
    CHECK(std::abs(beat_ms(kClock, s) - kClock / 2) < 1e-12);
}

TEST(sequential_simulated_clock_is_exact_and_fresh) {
    const auto clock = VBlankClock::simulated(kClock);
    CHECK(clock->listening());
    Sleep(60);
    const double now = clock_ms();
    const Beat beat = clock->now();
    CHECK(beat.known && beat.fresh(now));
    CHECK(beat.period == kClock);
    CHECK_MSG(beat.anchor <= now + 0.01 && now - beat.anchor < kClock + 0.5, "%g ms ago",
              now - beat.anchor);
    CHECK_MSG(beat.index >= 3 && beat.index <= 6, "%lld", beat.index);
    Sleep(40);
    const Beat later = clock->now();
    const double turns = (later.anchor - beat.anchor) / kClock;
    CHECK(std::abs(turns - std::round(turns)) < 1e-6);
    CHECK(later.index - beat.index == std::llround(turns));
}

TEST(sequential_picture_kept_too_long_is_counted_by_its_refreshes) {
    const double period = 1000.0 / 360;
    // On time, give or take: one refresh, no hitch.
    CHECK(refreshes_kept(period, period) == 1);
    CHECK(refreshes_kept(period * 1.49, period) == 1);
    CHECK(refreshes_kept(period * 0.2, period) == 1);
    // A hitch from one refresh and a half on, as it always was counted.
    CHECK(refreshes_kept(period * 1.51, period) == 2);
    CHECK(refreshes_kept(period * 2.4, period) == 2);
    CHECK(refreshes_kept(period * 2.6, period) == 3);
    CHECK(refreshes_kept(period * 9.0, period) == 9);
    // No beat known: nothing to count against.
    CHECK(refreshes_kept(5.0, 0.0) == 1);
}


namespace {
constexpr double kFast = 1000.0 / 360.006;
const BeatOf kBeats[] = {{6, 1}, {36, 5}, {15, 2}, {5, 1}};
}  // namespace

TEST(beat_of_fifteen_refreshes_for_two) {
    const BeatOf of{15, 2};
    CHECK(usable(of, 360.006) && !of.whole() && usable(BeatOf{6, 1}, 360) && usable(BeatOf{4, 1}, 240));
    CHECK(!usable(BeatOf{5, 1}, 360));      // 72: the player's glasses refuse it
    CHECK(usable(BeatOf{5, 1}, 240) && !usable(BeatOf{2, 1}, 120) && !usable(BeatOf{0, 1}, 360));
    long long before = -1;
    int halves[2] = {};
    for (long long blank = 0; blank < 3000; ++blank) {
        const double now = 700.0 + double(blank) * kFast + 0.01;
        const Beat screen = exact(kFast, 700.0, now), g = divided(screen, of);
        CHECK(std::abs(1000.0 / g.period - 48.0008) < 1e-3);
        CHECK(g.index == before || g.index == before + 1);
        CHECK(g.anchor <= screen.anchor + 1e-9 && screen.anchor - g.anchor < g.period - 1e-9);
        // Beats begin on a blank, then halfway between two, in turn.
        const double turns = (g.anchor - 700.0) / kFast;
        CHECK(std::abs(turns - double(g.index) * 7.5) < 1e-6);
        if (g.index != before) ++halves[std::abs(turns - std::round(turns)) > 0.25];
        before = g.index;
    }
    CHECK(halves[0] == 200 && halves[1] == 200);
}

// One calibration for every film: where the light falls against the lens that is open, in
// milliseconds, does not depend on how fast the glasses beat.
TEST(calibration_holds_at_every_beat) {
    double at[4][2] = {};
    for (int b = 0; b < 4; ++b) {
        const double period = b == 3 ? 1000.0 / 240.0 : kFast;
        const Beat screen = exact(period, 700.0, 1700.0), g = divided(screen, kBeats[b]);
        const Shutter s;
        const double half = g.period / 2;
        // The middle of each opening, from the orders given to the glasses.
        const double right = shut_left_at(g) + (kDark + half) / 2 + kLensLag, left = right + half;
        for (int eye = 0; eye < 2; ++eye) {
            double light = 0, centre = 0;
            const double middle_of_lens = eye == int(Eye::Right) ? right : left;
            for (int k = -12; k < 24; ++k) {
                const double shown = g.anchor + k * period * 0.25;      // any instant will do
                const Fall f = fall_at(screen, g, s, shown, 0.5);
                if (int(f.eye) != eye || f.beat != g.index) continue;
                const double seen = shown + period * (1.0 - s.scan) + 0.5 * s.scan * period + period * 0.5;
                light += 1, centre += (seen - middle_of_lens) - f.from * period;
            }
            CHECK(light > 0);
            at[b][eye] = centre / light;
            CHECK_MSG(std::abs(at[b][eye] + s.offset_ms) < 0.01, "beat %d, eye %d: %g ms", b, eye, at[b][eye]);
        }
    }
}

TEST(lit_is_two_for_a_beat_that_is_not_whole) {
    const struct { BeatOf of; double hz, kept, want; } cases[] = {
        {{15, 2}, 360, 2.75, 2}, {{15, 2}, 360, 2, 2}, {{36, 5}, 360, 2.5, 2}, {{6, 1}, 360, 2, 2},
        {{5, 1}, 240, 2, 1.5}, {{4, 1}, 240, 2, 1}};
    for (const auto& c : cases) {
        Shutter s;
        s.lit = c.kept;
        leave_a_dark(s, 1000.0 / c.hz, 1000.0 / c.hz * c.of.each());
        CHECK_MSG(s.lit == c.want, "%d/%d at %g Hz: %g", c.of.refreshes, c.of.beats, c.hz, s.lit);
    }
}

TEST(light_is_even_from_beat_to_beat) {
    for (const BeatOf& of : kBeats) {
        Shutter s;
        leave_a_dark(s, kFast, kFast * of.each());
        for (const double row : {0.0, 0.4, 1.0}) {
            std::map<long long, std::array<double, 2>> given;
            for (int k = 0; k < 1500; ++k) {
                const double shown = 900.0 + k * kFast, now = shown - 1.0;
                const Beat screen = exact(kFast, 700.0, now);
                const Fall f = fall_at(screen, divided(screen, of), s, shown, row);
                given[f.beat][int(f.eye)] += light_at(f.from, s.lit);
            }
            given.erase(given.begin()), given.erase(std::prev(given.end()));
            CHECK(given.size() > 190);
            for (const auto& [beat, eyes] : given)
                CHECK_MSG(std::abs(eyes[0] - s.lit) < 1e-9 && std::abs(eyes[1] - s.lit) < 1e-9,
                          "%d/%d, beat %lld: %g and %g", of.refreshes, of.beats, beat, eyes[0], eyes[1]);
        }
    }
}

// Openings are counted one after the other, an eye to each, and say the same beat.
TEST(openings_follow_each_other_eye_after_eye) {
    Beat screen;
    screen.nominal = screen.period = 1000.0 / 360.006;
    screen.known = true;
    const Shutter s;
    for (const BeatOf of : {BeatOf{6, 1}, BeatOf{15, 2}}) {
        long long before = -1;
        for (int i = 0; i < 4000; ++i) {
            screen.index = 90 + i;
            screen.anchor = double(screen.index) * screen.period;
            const Fall f = fall_at(screen, divided(screen, of), s, screen.anchor, 0.3);
            CHECK(f.opening >> 1 == f.beat && ((f.opening & 1) != 0) == ((f.eye == Eye::Right) != s.swapped));
            CHECK(before < 0 || f.opening == before || f.opening == before + 1);
            before = f.opening;
        }
    }
}
