// On which beat of the glasses each picture of a film begins.
//
// A film gives 23.976 pictures a second, the glasses beat 48 times: two beats each. But a
// picture reaches the output some milliseconds early or late, through a decoder and an
// interface that have other things to do; placed as it arrives, one would last a beat and
// the next three. So the pictures are laid on a grid, a constant number of beats apart (or
// 2 and 3 in turn, at 60 beats), and the grid moves by a whole beat only when the sound has
// plainly gone away from it: about every twenty seconds at 48 beats, for 23.976 is not 24.
//
// At 60 beats a picture of 24 a second lasts five openings of a lens, left or right, exactly:
// counted in openings it begins in the middle of a beat one time in two, and every picture
// lasts as long as the others. Each eye then sees two and three openings in turn, the other
// three and two: neither is behind the other on average.
//
// Arithmetic on times in milliseconds, on one thread.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "sequential.h"

namespace sj3d {

class FilmBeat {
public:
    static constexpr double kSettle = 2000.0;   // how slowly the sound's place is followed, ms
    static constexpr double kLost = 100.0;      // further than this, something was skipped or stopped
    // How far, in beats, a picture may be seen from the moment its sound is heard. After a
    // correction it sits a quarter of a beat on the other side: what trembles near the
    // limit cannot send it back.
    static constexpr double kAway = 0.75;
    // The same when pictures are counted in openings, and moved by one of them: a tenth of a
    // beat on the other side afterwards.
    static constexpr double kAwayByOpening = 0.4;

    struct Told {
        long long pictures = 0;
        long long longer = 0, shorter = 0;   // corrections: a picture kept a beat (or an opening) more, or less
        long long restarts = 0;
        bool on_grid = false;                // the pictures follow each other at the film's pace
        double away_ms = 0;                  // how long after its picture's place the sound is heard, smoothed
    };

    // `picture_ms`: how long a picture of the film lasts; 0 when it is not known or varies.
    // `by_opening`: what is told is openings of a lens, two to a beat, in place of beats.
    explicit FilmBeat(double picture_ms = 0, bool by_opening = false) : picture_(picture_ms), by_opening_(by_opening) {}

    // The beat (or the opening) the picture begins on. `pts`: its place in the film. `due`: when it should be
    // seen, on the clock the beats are told on.
    long long first_beat(double pts, double due, const Beat& glasses) {
        ++told_.pictures;
        if (glasses.first != clock_) {          // another count of beats
            clock_ = glasses.first;
            last_ = kNone;
            started_ = false;
        }
        const double shift = due - pts;
        const double step = pts - pts_;
        if (!started_ || !(step > 0) || std::abs(shift - shift_) > kLost) {
            if (started_) ++told_.restarts;
            started_ = true;
            on_grid_ = false;
            heard_ = 0;
            shift_ = shift;
        }
        ++heard_;
        shift_ += (shift - shift_) * (heard_ == 1 ? 1.0 : (std::max)(1.0 / heard_, 1.0 - std::exp(-step / kSettle)));
        pts_ = pts;

        const double want = double(glasses.index) + (pts + shift_ - glasses.anchor) / glasses.period;
        long long first = std::llround(by_opening_ ? want * 2 : want);
        told_.on_grid = false;
        const int halves = halves_of(glasses.period);
        if (halves) {
            const double pictures = on_grid_ ? step / picture_ : 0.0, whole = std::round(pictures);
            // A picture that does not fall where the film's pace puts it: start over from it.
            if (on_grid_ && (whole < 1 || std::abs(pictures - whole) > 0.25)) on_grid_ = false;
            // 2 and 3 beats in turn: a quarter early, a quarter late. By openings, always in place.
            const double middle = halves % 2 && !by_opening_ ? 0.25 : 0.0;
            if (!on_grid_) {
                at_ = halves % 2 || by_opening_ ? std::llround((want + middle) * 2) : 2 * std::llround(want);
                on_grid_ = true;
            } else {
                at_ += (long long)whole * halves;
                const int moved = by_opening_ ? 1 : 2;
                const double most = by_opening_ ? kAwayByOpening : kAway;
                double away = want - (double(at_) * 0.5 - middle);
                for (; away > most; away -= moved * 0.5, at_ += moved) ++told_.longer;
                for (; away < -most; away += moved * 0.5, at_ -= moved) ++told_.shorter;
            }
            told_.on_grid = true;
            told_.away_ms = (want - (double(at_) * 0.5 - middle)) * glasses.period;
            first = by_opening_ ? at_ : at_ >> 1;
        }
        // Each picture is seen, for a beat at least, and after the one before it.
        if (last_ != kNone && first <= last_) first = last_ + 1;
        return last_ = first;
    }

    // The film jumps: the next picture starts a new grid.
    void restart() { started_ = false; }
    const Told& told() const { return told_; }

private:
    static constexpr long long kNone = (std::numeric_limits<long long>::min)();

    // Beats per picture, in halves; 0: the film's pace does not fall on the beats.
    int halves_of(double beat) const {
        if (!(picture_ > 0) || !(beat > 0)) return 0;
        const double exact = 2.0 * picture_ / beat, near_to = std::round(exact);
        return near_to >= 2 && std::abs(exact / near_to - 1) < 0.02 ? int(near_to) : 0;
    }

    double picture_;
    bool by_opening_;
    double shift_ = 0, pts_ = 0, clock_ = std::numeric_limits<double>::quiet_NaN();
    long long heard_ = 0;
    long long at_ = 0;          // where the last picture begins, in half beats
    long long last_ = kNone;
    bool started_ = false, on_grid_ = false;
    Told told_;
};

}  // namespace sj3d
