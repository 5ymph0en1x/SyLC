#include "puce.h"

/* time: block 0 of the timers, no pin of the board uses it */
#define TIMER_STATUS  REG(FX3_PIN_STATUS)
#define TIMER_NOW     REG(FX3_PIN_TIMER)
#define TIMER_PERIOD  REG(FX3_PIN_PERIOD)
#define TIMER_SEEN    REG(FX3_PIN_THRESHOLD)
#define TIMER_ON      (FX3_PIN_STATUS_ENABLE | (1u << FX3_PIN_STATUS_TIMER_MODE_SHIFT))   /* the fast clock */
#define TIMER_LOOK    (2u << FX3_PIN_STATUS_MODE_SHIFT)

static uint32_t seen_low, seen_high;

static void loops(uint32_t n)                      /* before there is a clock: four cycles each or more */
{
    while (n--)
        __asm__ volatile("");
}

uint32_t ticks32(void)
{
    uint32_t n = 1000;                             /* never waits for ever: a dead clock shows in the journal */
    TIMER_STATUS = TIMER_ON | TIMER_LOOK;
    while ((TIMER_STATUS & FX3_PIN_STATUS_MODE_MASK) && --n)
        ;
    return TIMER_SEEN;
}

uint64_t ticks64(void)
{
    const uint32_t low = ticks32();
    if (low < seen_low)
        seen_high++;
    seen_low = low;
    return ((uint64_t)seen_high << 32) | low;
}

void wait_us(uint32_t us)
{
    const uint32_t from = ticks32();
    uint32_t n = 10u * us + 1000u;                 /* a look takes more than a tenth of a microsecond */
    while (ticks32() - from < TICKS(us) && --n)
        ;
}

void chip_begin(void)
{
    uint32_t n;
    REG(FX3_VIC_INT_CLEAR) = 0xFFFFFFFFu;          /* nobody interrupts us */

    /* 19.2 MHz x 21 = 403.2 MHz; the processor at half of it, the buses at a quarter */
    REG(FX3_GCTL_CPU_CLK_CFG) = (1u << FX3_GCTL_CPU_CLK_CFG_MMIO_DIV_SHIFT) | (1u << FX3_GCTL_CPU_CLK_CFG_DMA_DIV_SHIFT) |
                                (3u << FX3_GCTL_CPU_CLK_CFG_SRC_SHIFT) | (1u << FX3_GCTL_CPU_CLK_CFG_CPU_DIV_SHIFT);
    loops(2000);
    if ((REG(FX3_GCTL_PLL_CFG) & FX3_GCTL_PLL_CFG_FBDIV_MASK) != 21u) {
        REG(FX3_GCTL_PLL_CFG) = (REG(FX3_GCTL_PLL_CFG) & ~FX3_GCTL_PLL_CFG_FBDIV_MASK) | 21u;
        loops(2000);
        for (n = 0; n < 1000000u && !(REG(FX3_GCTL_PLL_CFG) & FX3_GCTL_PLL_CFG_PLL_LOCK); n++)
            ;
        loops(2000);
    }

    /* the pins' block, started afresh */
    REG(FX3_GCTL_GPIO_FAST_CLK) = FX3_GCTL_GPIO_FAST_CLK_CLK_EN | (3u << FX3_GCTL_GPIO_FAST_CLK_SRC_SHIFT) | (4u - 1u);
    loops(2000);
    REG(FX3_GCTL_GPIO_SLOW_CLK) = FX3_GCTL_GPIO_SLOW_CLK_CLK_EN | 63u;
    loops(2000);
    if (!(REG(FX3_LPP_POWER) & FX3_LPP_POWER_ACTIVE)) {      /* all the slow peripherals first: off, none of them wakes up */
        REG(FX3_LPP_POWER) = FX3_LPP_POWER_RESETN;
        for (n = 0; n < 100000u && !(REG(FX3_LPP_POWER) & FX3_LPP_POWER_ACTIVE); n++)
            ;
    }
    REG(FX3_GPIO_POWER) = 0;                       /* 10 us at least, says the manual */
    loops(20000);
    REG(FX3_GPIO_POWER) = FX3_GPIO_POWER_RESETN;
    for (n = 0; n < 100000u && !(REG(FX3_GPIO_POWER) & FX3_GPIO_POWER_ACTIVE); n++)
        ;
    REG(FX3_GCTL_GPIO_COMPLEX) = 0;
    REG(FX3_GCTL_GPIO_COMPLEX + 4) = 0;

    TIMER_STATUS = 0;
    TIMER_NOW = 0;
    TIMER_PERIOD = 0xFFFFFFFFu;
    TIMER_SEEN = 0;
    TIMER_STATUS = TIMER_ON;
    seen_low = seen_high = 0;
}

void pin_take(uint32_t n, uint32_t set)
{
    PIN(n) = set;
    REG(FX3_GCTL_GPIO_SIMPLE + (n >> 5 << 2)) |= 1u << (n & 31u);
}

/* --- the watchdog: 32768 a second, down; the chip is reset when the low BITS of the count are all zero ---------------- */

static uint32_t watchdog_count;

void watchdog_arm(uint32_t ms)                     /* 31 s at most: 20 bits */
{
    const uint32_t clock = REG(FX3_GCTL_WATCHDOG_CS) & 0xFFFF0000u;
    watchdog_count = ms * 32u + ms * 96u / 125u;   /* x 32.768 */
    REG(FX3_GCTL_WATCHDOG_CS) = clock | 3u << FX3_GCTL_WATCHDOG_CS_MODE1_SHIFT | 3u;
    REG(FX3_GCTL_WATCHDOG_TIMER0) = watchdog_count;
    wait_us(300);                                  /* seen on the other clock within 100 us */
    REG(FX3_GCTL_WATCHDOG_CS) = clock | 3u << FX3_GCTL_WATCHDOG_CS_MODE1_SHIFT | 20u << FX3_GCTL_WATCHDOG_CS_BITS0_SHIFT | 2u;
}

void watchdog_feed(void)
{
    static uint32_t odd;
    if (!watchdog_count)
        return;
    odd ^= 1u;                                     /* never twice the same value, says the manual */
    REG(FX3_GCTL_WATCHDOG_TIMER0) = watchdog_count - odd;
}

void watchdog_off(void)
{
    REG(FX3_GCTL_WATCHDOG_CS) = (REG(FX3_GCTL_WATCHDOG_CS) & 0xFFFF0000u) | 3u << FX3_GCTL_WATCHDOG_CS_MODE1_SHIFT | 3u;
    watchdog_count = 0;
}

/* --- the journal --------------------------------------------------------------------------------------------------- */

/* A program built with SANS_JOURNAL (the loader) keeps none and never writes there: a trial's journal, which the PC
 * reads once the loader is back, stays as the trial left it. */
#ifdef SANS_JOURNAL
void journal_begin(void) { }
void note(uint32_t what, uint32_t a, uint32_t b) { (void)what; (void)a; (void)b; }
void fell(uint32_t how, uint32_t where) { (void)how; (void)where; }   /* waits for the watchdog */
#else
void journal_begin(void)
{
    uint32_t i, *p = (uint32_t *)JOURNAL;
    for (i = 0; i < sizeof(Journal) / 4; i++)
        p[i] = 0;
    JOURNAL->says = JOURNAL_SAYS;
}

void note(uint32_t what, uint32_t a, uint32_t b)
{
    const uint32_t n = JOURNAL->count;
    JOURNAL->count = n + 1;
    if (n >= LINES)
        return;
    JOURNAL->line[n].at = ticks32();
    JOURNAL->line[n].what = what;
    JOURNAL->line[n].a = a;
    JOURNAL->line[n].b = b;
}

void fell(uint32_t how, uint32_t where)            /* from depart.S: an instruction or an address that does not exist */
{
    JOURNAL->fault = how;
    JOURNAL->fault_at = where;
    back_to_loader();
}
#endif

void back_to_loader(void)
{
    const uint32_t *p = (const uint32_t *)LOADER_COPY;
    if ((*p & 0xFFFFu) != 0x5943u)                 /* "CY": the header of every program this chip starts */
        return;
    for (p++; p[0];) {
        uint32_t words = p[0], *to = (uint32_t *)p[1];
        for (p += 2; words; words--)
            *to++ = *p++;
    }
    go(p[1]);
}
