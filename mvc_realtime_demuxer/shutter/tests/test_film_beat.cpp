// The cadence of a film on the glasses: each picture a constant number of beats, whatever
// the moment it arrives at.
#define NOMINMAX
#include <cmath>
#include <functional>
#include <map>
#include <random>
#include <vector>

#include "../film_beat.h"
#include "check.h"

using namespace sj3d;

namespace {

constexpr double kScreen = 1000.0 / 360.006;

Beat glasses_at(const BeatOf& of, double now, double start = 250.0) {
    Beat b;
    b.nominal = b.period = kScreen;
    b.index = (long long)std::floor((now - start) / kScreen);
    b.anchor = start + double(b.index) * kScreen;
    b.first = start;
    b.on_time = b.anchor;
    b.known = true;
    return divided(b, of);
}

struct Played {
    std::vector<long long> first;
    std::map<long long, int> lasted;       // beats a picture lasted: how many of them
    double furthest = 0;                   // between a picture and its sound, ms
    FilmBeat::Told told;
};

// Plays `pictures` of a film; `tremble`: how much the moment given for each is off by, in ms.
Played play(double picture_ms, double said_ms, const BeatOf& of, int pictures, double tremble, bool rounded,
            int settled = 100, bool by_opening = false) {
    std::mt19937 dice(11);
    std::uniform_real_distribution<double> off(-tremble, tremble);
    FilmBeat film(said_ms, by_opening);
    Played p;
    for (int i = 0; i < pictures; ++i) {
        const double exact = 60000.0 + i * picture_ms, pts = rounded ? std::round(exact) : exact;
        const double heard = exact - 52000.0, now = heard - 45.0;
        const Beat g = glasses_at(of, now);
        p.first.push_back(film.first_beat(pts, heard + off(dice), g));
        if (i < settled) continue;
        ++p.lasted[p.first[i] - p.first[i - 1]];
        const double seen = g.anchor + (p.first[i] * (by_opening ? 0.5 : 1.0) - double(g.index)) * g.period;
        p.furthest = std::max(p.furthest, std::abs(seen - heard));
    }
    p.told = film.told();
    return p;
}

constexpr double kFilm = 1001.0 / 24.0;    // 23.976 pictures a second
const BeatOf kForty8{15, 2}, kSixty{6, 1}, kFifty{36, 5};

}  // namespace

TEST(film_at_48_beats_gives_two_to_each_picture) {
    for (const bool rounded : {false, true})
        for (const double tremble : {0.0, 15.0}) {
            Played p = play(kFilm, kFilm, kForty8, 10100, tremble, rounded);
            // 48.0008 beats for 47.952 wanted: one too many every 492 pictures or so.
            CHECK_MSG(p.lasted.size() == 2 && p.lasted[2] > 9970 && p.lasted[3] >= 19 && p.lasted[3] <= 22,
                      "tremble %g, rounded %d: %d of one beat, %d of two, %d of three", tremble, int(rounded),
                      p.lasted[1], p.lasted[2], p.lasted[3]);
            CHECK_MSG(p.furthest < 20.0, "%g ms from the sound", p.furthest);
        }
}

TEST(film_at_60_beats_alternates_two_and_three) {
    for (const double tremble : {0.0, 15.0}) {
        Played p = play(kFilm, kFilm, kSixty, 10100, tremble, true);
        CHECK_MSG(p.lasted[1] == 0 && p.lasted[2] + p.lasted[3] >= 9990 && p.lasted[4] <= 10, "%d, %d, %d, %d",
                  p.lasted[1], p.lasted[2], p.lasted[3], p.lasted[4]);
        int twice = 0;
        for (size_t i = 102; i < p.first.size(); ++i)
            twice += p.first[i] - p.first[i - 1] == p.first[i - 1] - p.first[i - 2];
        CHECK_MSG(twice <= 2 * p.told.longer + 2 * p.told.shorter + 4, "%d times the same length twice, %lld corrections",
                  twice, p.told.longer + p.told.shorter);
        CHECK_MSG(p.furthest < 21.0, "%g ms from the sound", p.furthest);
    }
}

// Five openings of a lens to a picture of 24 at 60 beats. A sound at 23.976 asks for one more
// every eight seconds, 8.3 ms where 48 beats asked for 21.
TEST(film_at_60_beats_gives_five_openings_to_each_picture) {
    for (const bool rounded : {false, true})
        for (const double tremble : {0.0, 15.0}) {
            Played p = play(kFilm, kFilm, kSixty, 10100, tremble, rounded, 100, true);
            CHECK_MSG(p.lasted.size() == 2 && p.lasted[5] > 9940 && p.lasted[6] >= 48 && p.lasted[6] <= 53,
                      "tremble %g, rounded %d: %d of four, %d of five, %d of six", tremble, int(rounded), p.lasted[4], p.lasted[5], p.lasted[6]);
            CHECK_MSG(p.furthest < 10.0, "%g ms from the sound", p.furthest);
        }
}

// The sound at the screen's own pace: two hours without a single picture longer than another.
TEST(film_locked_to_the_screen_never_needs_a_correction) {
    for (const double tremble : {0.0, 15.0}) {
        Played p = play(15 * kScreen, kFilm, kSixty, 172900, tremble, false, 100, true);
        CHECK_MSG(p.lasted.size() == 1 && p.lasted[5] == 172800, "%d of four, %d of five, %d of six", p.lasted[4], p.lasted[5], p.lasted[6]);
        // Only while its place was still being found, from pictures that came early and late.
        CHECK_MSG(p.told.on_grid && p.told.longer + p.told.shorter <= (tremble > 0 ? 3 : 0), "%lld corrections", p.told.longer + p.told.shorter);
        Played slower = play(15 * kScreen, kFilm, kForty8, 20100, tremble, false);
        CHECK(slower.lasted.size() == 1 && slower.lasted[2] == 20000);
    }
}

TEST(film_says_how_far_its_sound_is) {
    for (const double off : {-3.0, 0.0, 2.5}) {
        FilmBeat film(15 * kScreen, true);
        for (int i = 0; i < 400; ++i) {
            // 1000 ms falls on no opening in particular: the first picture settles where its sound is.
            const double pts = i * 15 * kScreen, heard = 250.0 + 900 * kScreen + pts + (i < 5 ? 0.0 : off);
            film.first_beat(pts, heard, glasses_at(kSixty, heard - 45));
        }
        CHECK_MSG(std::abs(film.told().away_ms - off) < 0.1, "%g ms told for %g", film.told().away_ms, off);
    }
}

TEST(film_at_30_and_60_pictures_is_even) {
    Played thirty = play(1001.0 / 30, 1001.0 / 30, kSixty, 6100, 10, true);
    CHECK_MSG(thirty.lasted[2] > 5980 && thirty.lasted[1] == 0, "%d of two", thirty.lasted[2]);
    Played sixty = play(1001.0 / 60, 1001.0 / 60, kSixty, 6100, 6, true);
    CHECK_MSG(sixty.lasted[1] > 5980 && sixty.lasted.count(0) == 0, "%d of one", sixty.lasted[1]);
    Played fifty = play(20, 20, kFifty, 6100, 6, true);
    CHECK_MSG(fifty.lasted[1] > 5980, "%d of one", fifty.lasted[1]);
}

// 25 pictures a second do not fall on 60 beats: the nearest beat, and nothing pretended.
TEST(film_that_does_not_fall_on_the_beats_takes_the_nearest) {
    Played p = play(40, 40, kSixty, 4100, 0, false);
    CHECK_MSG(p.lasted[2] + p.lasted[3] == 4000, "%d and %d", p.lasted[2], p.lasted[3]);
    CHECK(p.furthest < 0.51 * 6 * kScreen);
    Played unknown = play(40, 0, kSixty, 4100, 0, false);
    CHECK(unknown.lasted[2] + unknown.lasted[3] == 4000);
}

TEST(film_keeps_its_grid_over_a_missing_picture) {
    FilmBeat film(kFilm);
    std::vector<long long> first;
    for (int i = 0; i < 400; ++i) {
        if (i == 200 || i == 300 || i == 301) continue;
        const double pts = i * kFilm, heard = 1000.0 + pts;
        first.push_back(film.first_beat(pts, heard, glasses_at(kForty8, heard - 45)));
    }
    std::map<long long, int> lasted;
    for (size_t i = 1; i < first.size(); ++i) ++lasted[first[i] - first[i - 1]];
    CHECK_MSG(lasted[4] == 1 && lasted[6] == 1 && lasted[2] >= 392 && lasted[1] == 0, "%d %d %d", lasted[2], lasted[4], lasted[6]);
}

TEST(film_starts_again_after_a_jump_a_pause_and_a_lost_screen) {
    FilmBeat film(kFilm);
    double now = 1000.0, pts = 90000.0;
    long long last = -1;
    double start = 250.0;
    const auto give = [&](int pictures, const char* what) {
        for (int i = 0; i < pictures; ++i, now += kFilm, pts += kFilm) {
            const Beat g = glasses_at(kForty8, now, start);
            const long long first = film.first_beat(pts, now + 45, g);
            const double seen = g.anchor + double(first - g.index) * g.period;
            CHECK_MSG(std::abs(seen - (now + 45)) < (i ? 22.0 : 45.0), "%s: seen %g ms from its sound", what, seen - (now + 45));
            CHECK_MSG(last < 0 || first > last, "%s: beat %lld after %lld", what, first, last);
            last = first;
        }
    };
    give(200, "at first");
    pts -= 60000, film.restart();
    give(200, "after a jump back");
    now += 5000;                      // a pause: the film has stood still
    give(200, "after a pause");
    pts += 300000;                    // a jump nobody told of
    give(200, "after a jump forward");
    start = now - 3, last = -1;       // the screen's beat was lost and is counted anew
    now += 50;
    give(200, "after a lost screen");
    CHECK(film.told().restarts >= 2);
}

// The player's pace is wrong by a hair, or the sound's clock wanders: corrected beat by
// beat, never back and forth.
TEST(film_does_not_hesitate_when_the_sound_wanders) {
    FilmBeat film(kFilm);
    std::map<long long, int> lasted;
    long long before = -1;
    for (int i = 0; i < 20000; ++i) {
        const double pts = i * kFilm, heard = 1000.0 + pts + 4.0 * std::sin(i / 60.0);
        const long long first = film.first_beat(pts, heard, glasses_at(kForty8, heard - 45));
        if (i > 100) ++lasted[first - before];
        before = first;
    }
    CHECK_MSG(lasted[1] == 0 && lasted[3] <= 43, "%d of one beat, %d of three", lasted[1], lasted[3]);
}
