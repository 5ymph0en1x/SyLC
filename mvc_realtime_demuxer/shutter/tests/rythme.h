/* When the Sony glasses' orders are due. Pure arithmetic, shared by the Leap (emetteur.c) and the tests on the PC.
 *
 * A beat opens each eye once: close left, open right, close right, open left. Measured on the projector, 60 beats a
 * second: 1.05 ms of dark before each opening, 8.33 ms from one eye to the other. Time is counted in ticks of the
 * chip's timer (64 bits); the length of a beat carries 32 more bits, or an hour of beats would drift. */
#ifndef RYTHME_H
#define RYTHME_H
#include <stdint.h>

#define ORDERS 4
#define FLASHES 5
static const uint16_t kSilence[ORDERS] = { 140, 380, 300, 220 };   /* us: close left, open right, close right, open left */

typedef struct {
    uint64_t start;      /* ticks: the close-left of the current beat */
    uint32_t start_rest; /* and its fraction */
    uint32_t next;       /* 0..3: the order to send next */
    uint64_t beat;       /* ticks << 32 */
    uint32_t dark;       /* ticks between a close and the next open */
    uint64_t last;       /* when the last order was due: the next is never closer than half a dark after it */
} Rhythm;

static inline uint64_t rhythm_due(const Rhythm *r)
{
    const uint64_t half = r->next >= 2 ? r->beat >> 1 : 0;
    const uint64_t at = (uint64_t)r->start_rest + (uint32_t)half;
    return r->start + (half >> 32) + (at >> 32) + ((r->next & 1u) ? r->dark : 0u);
}

static inline void rhythm_step(Rhythm *r)
{
    r->last = rhythm_due(r);
    if (++r->next < ORDERS)
        return;
    r->next = 0;
    const uint64_t rest = (uint64_t)r->start_rest + (uint32_t)r->beat;
    r->start += (r->beat >> 32) + (rest >> 32);
    r->start_rest = (uint32_t)rest;
}

/* A new beat heard from the PC: `anchor` is the close-left of some beat, less than 20 seconds (2^31 ticks) away from
 * `now`; 0 and nothing changed otherwise. The orders go on from the first one still to come: none sent twice, and one
 * due less than `grace` ticks ago is still sent. */
static inline int rhythm_set(Rhythm *r, uint64_t anchor, uint64_t beat, uint32_t dark, uint64_t now, uint32_t grace)
{
    const int64_t away = (int64_t)(anchor - now);
    int64_t from_now;                            /* ticks << 32, from now back to the last close-left */
    if (away >= 0x7FFFFFFFll || away <= -0x7FFFFFFFll || !(beat >> 32))
        return 0;
    from_now = (int64_t)((uint64_t)away << 32) % (int64_t)beat;
    if (from_now > 0)
        from_now -= (int64_t)beat;
    r->start = now + (uint64_t)(from_now >> 32);
    r->start_rest = (uint32_t)from_now;
    r->beat = beat;
    r->dark = dark;
    r->next = 0;
    while (rhythm_due(r) <= r->last + dark / 2 || rhythm_due(r) + grace < now) {
        const uint64_t keep = r->last;
        rhythm_step(r);
        r->last = keep;
    }
    return 1;
}

/* Where the five flashes of an order begin, in microseconds from its start. */
static inline uint32_t flash_us(uint32_t order, uint32_t flash)
{
    return flash < 3 ? 40u * flash : 100u + kSilence[order] + 40u * (flash - 3);
}

#endif
