// Carried over unchanged from an earlier project of the author (src/core/two_clocks.h), 2026-12-19.
// The Leap's clock told from the PC's. A question takes a few hundred microseconds to go and come back; the answer was
// read somewhere in between. The quickest of many questions leave little doubt, and a line through them tells both clocks'
// rates apart.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

namespace sj3d {

struct Exchange { double asked, answered; double ticks; };           // ms, ms, the Leap's ticks

class TwoClocks {
public:
    void heard(const Exchange& e) {
        all_.push_back(e);
        while (all_.back().asked - all_.front().asked > 20000) all_.pop_front();
        fit();
    }
    bool known() const { return known_; }
    double ticks_at(double ms) const { return ticks_ + (ms - ms_) * rate_; }
    double rate() const { return rate_; }                             // ticks in a millisecond
    double doubt_us() const { return doubt_ * 1000; }                 // half the quickest round trip: the answer is inside
    double spread_us() const { return spread_ * 1000; }               // how far the kept answers lie from the line

private:
    void fit() {
        if (all_.size() < 8) return;
        // the quickest of each slice of time, so that the line rests on both ends
        const double from = all_.front().asked, length = std::max(1.0, all_.back().asked - from);
        std::vector<const Exchange*> best(16, nullptr);
        for (const Exchange& e : all_) {
            const Exchange*& b = best[std::min(15, int((e.asked - from) / length * 16))];
            if (!b || e.answered - e.asked < b->answered - b->asked) b = &e;
        }
        double n = 0, mx = 0, my = 0, quickest = 1e9;
        const double x0 = all_.back().asked, y0 = all_.back().ticks;
        for (const Exchange* e : best) if (e) {
            n += 1; mx += (e->asked + e->answered) / 2 - x0; my += e->ticks - y0;
            quickest = std::min(quickest, e->answered - e->asked);
        }
        mx /= n; my /= n;
        double xx = 0, xy = 0;
        for (const Exchange* e : best) if (e) {
            const double x = (e->asked + e->answered) / 2 - x0 - mx;
            xx += x * x; xy += x * (e->ticks - y0 - my);
        }
        if (xx <= 0) return;
        rate_ = xy / xx; ms_ = x0 + mx; ticks_ = y0 + my;
        double worst = 0;
        for (const Exchange* e : best) if (e) worst = std::max(worst, std::fabs(ticks_at((e->asked + e->answered) / 2) - e->ticks) / rate_);
        spread_ = worst; doubt_ = quickest / 2; known_ = n >= 6 && length > 400;
    }
    std::deque<Exchange> all_;
    double ms_ = 0, ticks_ = 0, rate_ = 0, doubt_ = 0, spread_ = 0;
    bool known_ = false;
};

}  // namespace sj3d
