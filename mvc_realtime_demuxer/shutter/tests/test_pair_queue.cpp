// Which pair of eyes each band of the screen shows.
#define NOMINMAX
#include <cmath>
#include <set>
#include <utility>
#include <vector>

#include "../pair_queue.h"
#include "check.h"

using namespace sj3d;

namespace {
struct Bands {
    PairQueue& queue;
    int slot[4] = {-2, -2, -2, -2};
    // The top of the screen enters a beat before the bottom.
    void show(long long top, long long bottom) {
        const long long beat[4] = {top, top, bottom, bottom};
        queue.assign(beat, slot, 4);
    }
    bool all(int s) const { return slot[0] == s && slot[1] == s && slot[2] == s && slot[3] == s; }
};
int given(PairQueue& q, long long first, uint64_t fence) {
    const int slot = q.take();
    CHECK(slot >= 0);
    if (slot >= 0) q.give(slot, first, fence);
    return slot;
}
}  // namespace

TEST(pairs_wait_for_their_beat_and_for_the_card) {
    PairQueue q;
    Bands b{q};
    b.show(1, 1);
    CHECK(b.all(-1));
    const int one = given(q, 2, 1), two = given(q, 4, 2);
    b.show(2, 2);
    CHECK(b.all(-1));                 // the card has not finished it
    q.settle(1);
    b.show(2, 2);
    CHECK(b.all(-1));                 // and a beat begun without it ends without it
    b.show(3, 2);
    CHECK(b.slot[0] == one && b.slot[3] == -1);
    b.show(3, 3);
    CHECK(b.all(one) && q.late() == 1);
    q.settle(2);
    b.show(4, 3);
    CHECK(b.slot[0] == two && b.slot[3] == one);
    b.show(4, 4);
    CHECK(b.all(two) && q.late() == 1 && q.shown() == 2);
    b.show(5, 5);
    CHECK(b.all(two));                // nothing new: it stays
}

TEST(pairs_both_eyes_and_both_ends_come_from_the_same_picture) {
    PairQueue q;
    Bands b{q};
    uint64_t fence = 0;
    for (int i = 0; i < 3; ++i) given(q, 10 + 2 * i, ++fence);
    q.settle(fence);
    b.show(10, 10);
    const int first = b.slot[0];
    // Given while the beat is on the screen: for the next one.
    given(q, 10, ++fence);
    q.settle(fence);
    b.show(11, 10);
    CHECK(b.slot[2] == first && b.slot[0] != first);
    b.show(11, 11);
    CHECK(b.slot[0] == b.slot[2]);
}

TEST(pairs_of_before_a_jump_never_come_back) {
    PairQueue q;
    Bands b{q};
    const int shown = given(q, 1, 1);
    q.settle(1);
    b.show(1, 1);
    CHECK(b.all(shown));
    given(q, 900, 2), given(q, 902, 3);   // waiting, far ahead
    q.settle(3);
    q.clear();
    b.show(2, 2);
    CHECK(b.all(shown));              // what is on the screen stays
    const int after = given(q, 3, 4);
    q.settle(4);
    b.show(3, 3);
    CHECK(b.all(after));
    b.show(905, 905);
    CHECK(b.all(after));
    // The same without being told: a newer pair closes the way to the older ones.
    const int old_one = given(q, 2000, 5), newer = given(q, 1000, 6);
    q.settle(6);
    b.show(1000, 1000);
    CHECK(b.all(newer));
    b.show(2100, 2100);
    CHECK(b.all(newer) && old_one != newer && q.skipped() == 1);
}

TEST(pairs_are_never_drawn_over_while_they_show) {
    PairQueue q;
    Bands b{q};
    uint64_t fence = 0;
    for (long long beat = 1; beat < 400; ++beat) {
        if (beat % 2) {
            const int slot = q.take();
            CHECK_MSG(slot >= 0, "no place at beat %lld", beat);
            for (const int s : b.slot) CHECK(s != slot);
            q.give(slot, beat + 3, ++fence);
            q.settle(fence);
        }
        b.show(beat, beat - 1);
        b.show(beat, beat);
    }
    CHECK(q.late() == 0 && q.skipped() == 0);
    // Full: nobody takes any more, and what was taken for nothing is free again.
    std::set<int> taken;
    for (int s = q.take(); s >= 0; s = q.take()) CHECK(taken.insert(s).second);
    CHECK(taken.size() >= 2 && q.take() == -1);
    q.give_back(*taken.begin());
    CHECK(q.take() == *taken.begin());
}

// A decoder hands its pictures over as much as 95 ms early: none may find the queue full,
// at 24 pictures a second as at 60.
TEST(pairs_all_find_a_place_whatever_the_films_pace) {
    for (const double picture : {1001.0 / 24, 40.0, 1001.0 / 30, 20.0, 1001.0 / 60}) {
        const double beat = picture > 41 ? 1000.0 / 48 : 1000.0 / 60;
        PairQueue q(PairQueue::places_for(picture));
        Bands b{q};
        uint64_t fence = 0;
        double given_at = 0;
        long long pictures = 0;
        for (long long now = 0; now < 4000; ++now) {
            while (given_at <= double(now) * beat) {
                const int slot = q.take();
                CHECK_MSG(slot >= 0, "%g ms a picture: no place for number %lld", picture, pictures);
                if (slot < 0) return;
                q.give(slot, (long long)std::ceil((given_at + (std::min)(PairQueue::kEarliest, 6 * picture)) / beat), ++fence);
                given_at += picture, ++pictures;
            }
            q.settle(fence);
            b.show(now, now - 1);
            b.show(now, now);
        }
        CHECK(q.late() == 0);
    }
    CHECK(PairQueue::places_for(1001.0 / 24) == 7 && PairQueue::places_for(0) == PairQueue::kMostSlots);
}

// The last picture drawn again (the controls fade away) while others still wait: it takes
// its own turn, and those before it are seen.
TEST(pairs_drawn_again_do_not_jump_the_queue) {
    PairQueue q;
    Bands b{q};
    const int one = given(q, 10, 1), two = given(q, 12, 2);
    given(q, 14, 3);
    const int again = q.take();
    q.give(again, 14, 4, false);
    q.settle(4);
    for (const auto& [beat, want] : {std::pair{10, one}, {11, one}, {12, two}, {13, two}, {14, again}, {15, again}}) {
        b.show(beat, beat - 1);
        b.show(beat, beat);
        CHECK_MSG(b.all(want), "beat %d", beat);
    }
    CHECK(q.skipped() == 0 && q.late() == 0 && q.shown() == 3);
    // Once its turn has passed, at once, and nobody calls it late.
    const int later = q.take();
    q.give(later, 14, 5, false);
    q.settle(5);
    b.show(40, 40);
    CHECK(b.all(later) && q.late() == 0);
}

TEST(pairs_show_the_latest_when_there_is_no_beat) {
    PairQueue q;
    int slot[4];
    q.latest(slot, 4);
    CHECK(slot[0] == -1 && slot[3] == -1);
    given(q, 700, 1);
    const int two = given(q, 702, 2);
    q.settle(2);
    q.latest(slot, 4);
    CHECK(slot[0] == two && slot[3] == two);
    Bands b{q};
    const int now = given(q, PairQueue::kAtOnce, 3);
    q.settle(3);
    b.show(5, 5);
    CHECK(b.all(now) && q.late() == 0);
}
