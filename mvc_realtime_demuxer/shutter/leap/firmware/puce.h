/* The chip (FX3) as our programs use it: clocks, pins, time, the watchdog, and a journal kept in memory. No Cypress code:
 * register names and bits come from fx3lafw's headers (tiers/fx3lafw, MIT-style licence), the rest is measured. */
#ifndef PUCE_H
#define PUCE_H
#include <stdint.h>
#include "tiers/fx3lafw/rdb/gctl.h"
#include "tiers/fx3lafw/rdb/gpio.h"
#include "tiers/fx3lafw/rdb/lpp.h"
#include "tiers/fx3lafw/rdb/vic.h"

#define REG(a) (*(volatile uint32_t *)(a))

#define TICKS_PER_S  100800000u                    /* 19.2 MHz x 21 / 4 */
#define TICKS(us)    ((us) * (TICKS_PER_S / 100000u) / 10u)

/* pins */
#define PIN(n)       REG(FX3_GPIO_SIMPLE + 4u * (n))
#define PIN_OUT      (FX3_GPIO_SIMPLE_ENABLE | FX3_GPIO_SIMPLE_DRIVE_HI_EN | FX3_GPIO_SIMPLE_DRIVE_LO_EN)
#define PIN_OPEN     (FX3_GPIO_SIMPLE_ENABLE | FX3_GPIO_SIMPLE_INPUT_EN | FX3_GPIO_SIMPLE_DRIVE_LO_EN)   /* pulls low or lets go */
#define PIN_HEARD    FX3_GPIO_SIMPLE_INPUT_EN
void chip_begin(void);                             /* clocks, time, pins' block */
void pin_take(uint32_t n, uint32_t set);           /* its level first, the pin handed to it after */

/* time: a 32-bit counter, and 64 bits made of it. Asked at least every 42 s. */
uint32_t ticks32(void);
uint64_t ticks64(void);
void wait_us(uint32_t us);

/* the watchdog: a program that no longer feeds it gives the Leap back to its maker */
void watchdog_arm(uint32_t ms);
void watchdog_feed(void);
void watchdog_off(void);

/* the journal: read by the PC once the loader is back */
#define JOURNAL      ((Journal *)0x40060000u)
#define JOURNAL_SAYS 0x4E4F5445u
#define LINES        400u
typedef struct {
    uint32_t says, step, fault, fault_at, count;
    uint32_t seen[43];
    struct { uint32_t at, what, a, b; } line[LINES];
} Journal;
void journal_begin(void);
void note(uint32_t what, uint32_t a, uint32_t b);

/* back to the loader, from the copy the PC left at LOADER_COPY before it started us. Returns if there is none. */
#define LOADER_COPY  0x40050000u
#define HOW_FAR      REG(0x4005FFF0u)               /* trials: the step to stop at, left by the PC */
#define SLOT_LEFT    REG(0x4005FFF4u)               /* trials: what to leave at 0x4007F000, as the maker's boot code would; 0: as it is */
void back_to_loader(void);
void go(uint32_t address) __attribute__((noreturn));
#endif
