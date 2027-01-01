/* What the boot guard of our loader's image leaves for the loader, and what the loader tells the PC about it. */
#ifndef GARDE_H
#define GARDE_H
#include <stdint.h>

#define GUARD_SAYS   0x47415244u                   /* "DRAG" read as text: nothing else writes that */
typedef struct { uint32_t says, slot_seen, did, polls; } GuardSaid;
#define GUARD_SAID   ((volatile GuardSaid *)0x40007F00u)   /* above the image, where the guard's stack starts */

#define ASK_FOUND  0xB9u                           /* read: FOUND_WORDS words, the registers the loader found at its start */
#define FOUND_WORDS 16u
/* What a loader started by its guard saw, kept where the PC can read it later, even through another loader: this memory
 * outlives a restart by the watchdog, the maker's firmware and a new preparation (measured 2026-12-20). 32 words:
 * 0 BOX_SAYS, 1 how far it got, 2 seconds in its loop, 3 every USB event seen, 4 configured, 5 what the guard did,
 * 6 DEV_PWR_CS last seen, 7 free, 8..23 the registers found at its start, 24..31 the USB registers after usb_begin. */
#define BLACK_BOX  ((volatile uint32_t *)0x40067E00u)
#define BOX_SAYS   0x31584F42u
#define ASK_MARK     0xB8                          /* read, 20 bytes */
#define MARK_UNREAD  0x100u                        /* the flash did not answer */
#define NO_GUARD     0xFFFFFFFFu                   /* the loader was not entered through its guard */
typedef struct { uint32_t version, slot_seen, did, polls, mark; } MarkState;
#endif
