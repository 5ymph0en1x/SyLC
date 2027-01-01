/* The only write our code ever makes to the Leap's flash: one byte, which takes the mark off our own slot so that the
 * maker's firmware starts again at the next power-up. Included by garde.c and by the PC's trials, and by nothing else.
 *
 * A flash only clears bits. 0x41 gives 'A' whatever was there: 'C' (0x43), 0xFF (written but never switched to) or 0xFD
 * (what another guard left of 0xFF). No erasing, ever. */
#ifndef ECRIT_H
#define ECRIT_H
#include "bus.h"

#define MARK_VALUE      0x41u
#define GUARD_PATIENCE  1000u                      /* questions asked of a flash that does not end */

enum { GUARD_NOT_OURS = 0, GUARD_DONE = 1, GUARD_SLOW = 2 };

/* slot_seen: what the maker's boot code left at 0x4007F000, 1 when it started the slot at 0x010000. Anything else: we
 * were not started from there, and nothing is asked of the flash. polls: how many times it said "still busy". */
static inline uint32_t guard(uint32_t slot_seen, uint32_t mark_at, uint32_t *polls)
{
    uint32_t n;
    *polls = 0;
    if (slot_seen != 1u)
        return GUARD_NOT_OURS;
    bus_begin(0x06);                               /* writing allowed, for one command */
    bus_end();
    bus_begin(0x02);
    bus_give((uint8_t)(mark_at >> 16));
    bus_give((uint8_t)(mark_at >> 8));
    bus_give((uint8_t)mark_at);
    bus_give(MARK_VALUE);
    bus_end();                                     /* it writes as it is let go */
    for (n = 0; n < GUARD_PATIENCE; n++) {
        if (!flash_busy()) {
            *polls = n;
            return GUARD_DONE;
        }
    }
    *polls = n;
    return GUARD_SLOW;
}

#endif
