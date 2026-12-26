// The pairs of eyes that wait for their beat, between whoever draws them and the presenter.
//
// Whoever draws takes a free slot, draws both eyes in it, then gives it with the beat it
// begins on. A beat of the glasses takes, when its first band comes, the latest pair whose
// turn has come and that the card has finished; every band shows that pair for the whole
// beat: both eyes come from the same picture of the film, and so do the top and the bottom
// of the screen, which do not enter the beat at the same refresh.
//
// What is called a beat here is any count that only goes up: an output whose pictures change
// between the two eyes of a beat counts openings of a lens in its place (film_beat.h).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>

namespace sj3d {

class PairQueue {
public:
    static constexpr int kMostSlots = 10, kMostBands = 128;
    static constexpr long long kAtOnce = (std::numeric_limits<long long>::min)();
    static constexpr double kEarliest = 115.0;   // ms; shutter_policy.py never asks for more

    // How many places a film needs whose pictures last `picture_ms`: those that wait, a
    // decoder being up to 115 ms early (a film being converted), three that show while a beat replaces another, and
    // the one being drawn. The most when the film's pace is not known.
    static int places_for(double picture_ms) {
        if (!(picture_ms > 0)) return kMostSlots;
        return (std::min)(kMostSlots, int(std::ceil(kEarliest / picture_ms)) + 4);
    }

    explicit PairQueue(int slots = kMostSlots) : slots_((std::min)((std::max)(slots, 4), kMostSlots)) { std::fill(beat_, beat_ + kMostBands, kNoBeat), std::fill(shown_, shown_ + kMostBands, -1); }

    int slots() const { return slots_; }
    // A slot nobody shows nor will: it may be drawn in. -1: none.
    int take() {
        std::lock_guard<std::mutex> lock(m_);
        for (int i = 0; i < slots_; ++i)
            if (pairs_[i].state == State::Free && !on_screen(i)) {
                pairs_[i].state = State::Drawn;
                return i;
            }
        return -1;
    }
    // Taken for nothing.
    void give_back(int slot) {
        std::lock_guard<std::mutex> lock(m_);
        pairs_[slot].state = State::Free;
    }
    // `first`: the beat it begins on, kAtOnce for the next one to come. `fence`: what the
    // card will have reached once it has finished it. `dated`: false for a picture drawn
    // again, which is never late.
    void give(int slot, long long first, uint64_t fence, bool dated = true) {
        std::lock_guard<std::mutex> lock(m_);
        pairs_[slot] = {State::Given, first, fence, ++given_, dated};
    }
    // How far the card is.
    void settle(uint64_t done) {
        std::lock_guard<std::mutex> lock(m_);
        for (Pair& p : pairs_)
            if (p.state == State::Given && p.fence <= done) p.state = State::Ready;
    }
    // What waits belongs to a moment of the film that has been left. What is on the screen
    // stays there.
    void clear() {
        std::lock_guard<std::mutex> lock(m_);
        for (Pair& p : pairs_)
            if (p.state == State::Given || p.state == State::Ready) p.state = State::Free;
    }
    // The slot each band shows at this refresh, given the beat it falls in; -1: nothing yet.
    void assign(const long long* beat, int* slot, int bands) {
        std::lock_guard<std::mutex> lock(m_);
        bands_ = (std::min)(bands, int(kMostBands));
        for (int i = 0; i < bands_; ++i) {
            if (beat[i] != beat_[i]) {
                beat_[i] = beat[i];
                shown_[i] = pair_of(beat[i]);
            }
            slot[i] = shown_[i];
        }
    }
    // Without a beat to follow: the latest pair, whole.
    void latest(int* slot, int bands) {
        std::lock_guard<std::mutex> lock(m_);
        bands_ = (std::min)(bands, int(kMostBands));
        pick(kAnyBeat);
        for (int i = 0; i < bands_; ++i) beat_[i] = kNoBeat, slot[i] = shown_[i] = now_;
        taken_[0] = taken_[1] = Taken();
    }
    long long shown() const { return count(seen_); }
    // Pairs seen after their beat, and pairs never seen: a newer one was there.
    long long late() const { return count(late_); }
    long long skipped() const { return count(skipped_); }

private:
    static constexpr long long kNoBeat = (std::numeric_limits<long long>::min)(),
                               kAnyBeat = (std::numeric_limits<long long>::max)();
    enum class State { Free, Drawn, Given, Ready };
    struct Pair {
        State state = State::Free;
        long long first = 0;
        uint64_t fence = 0;
        long long number = 0;
        bool dated = true;
    };
    // The pair a beat began with. Two beats are on the screen at most.
    struct Taken {
        long long beat = kNoBeat;
        int slot = -1;
    };
    long long count(const long long& n) const {
        std::lock_guard<std::mutex> lock(m_);
        return n;
    }
    bool on_screen(int slot) const {
        if (slot == now_ || slot == taken_[0].slot || slot == taken_[1].slot) return true;
        return std::find(shown_, shown_ + bands_, slot) != shown_ + bands_;
    }
    int pair_of(long long beat) {
        for (const Taken& t : taken_)
            if (t.beat == beat) return t.slot;
        pick(beat);
        taken_[oldest_] = {beat, now_};
        oldest_ = 1 - oldest_;
        return now_;
    }
    // The latest pair whose turn has come; those before it will not be seen any more.
    void pick(long long beat) {
        int best = -1;
        for (int i = 0; i < slots_; ++i)
            if (pairs_[i].state == State::Ready && pairs_[i].first <= beat &&
                (best < 0 || pairs_[i].number > pairs_[best].number))
                best = i;
        if (best < 0) return;
        const Pair chosen = pairs_[best];
        for (int i = 0; i < slots_; ++i)
            if (pairs_[i].state == State::Ready && pairs_[i].number < chosen.number) {
                pairs_[i].state = State::Free;
                skipped_ += pairs_[i].first != chosen.first;   // the same: drawn again
            }
        pairs_[best].state = State::Free;   // once nobody shows it
        now_ = best;
        ++seen_;
        if (beat != kAnyBeat && chosen.dated && chosen.first != kAtOnce && chosen.first < beat) ++late_;
    }

    mutable std::mutex m_;
    const int slots_;
    Pair pairs_[kMostSlots];
    Taken taken_[2];
    int oldest_ = 0, now_ = -1, bands_ = 0;
    long long given_ = 0, seen_ = 0, late_ = 0, skipped_ = 0;
    int shown_[kMostBands];
    long long beat_[kMostBands];
};

}  // namespace sj3d
