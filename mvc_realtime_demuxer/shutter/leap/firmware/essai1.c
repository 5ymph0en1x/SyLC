/* First trial, in steps: the PC says at which one to stop, and each returns to the loader. No USB at all.
 * 1: we start.  2: clocks, pins' block, time.  3: the watchdog's counter.  4: never returns, for the watchdog to prove itself. */
#include "puce.h"

static void stop(uint32_t step)
{
    JOURNAL->step = step;
    if (HOW_FAR <= step) {
        back_to_loader();
        for (;;)
            ;
    }
}

int main(void)
{
    uint32_t i, from, before[8];
    static const uint32_t look[] = { FX3_GCTL_CONTROL, FX3_GCTL_WATCHDOG_CS, FX3_GCTL_WATCHDOG_TIMER0, FX3_GCTL_WATCHDOG_TIMER1,
        FX3_GCTL_IOMATRIX, FX3_GCTL_PLL_CFG, FX3_GCTL_CPU_CLK_CFG, FX3_GCTL_GPIO_FAST_CLK };
    for (i = 0; i < 8; i++)
        before[i] = REG(look[i]);
    journal_begin();
    for (i = 0; i < 8; i++)
        JOURNAL->seen[i] = before[i];
    JOURNAL->seen[18] = REG(FX3_LPP_POWER);
    JOURNAL->seen[19] = REG(FX3_GPIO_POWER);
    stop(1);

    chip_begin();
    for (i = 0; i < 8; i++)
        JOURNAL->seen[8 + i] = REG(look[i]);
    JOURNAL->seen[16] = REG(FX3_GPIO_POWER);
    JOURNAL->seen[17] = REG(FX3_PIN_STATUS);
    JOURNAL->seen[20] = REG(FX3_LPP_POWER);
    note(1, ticks32(), 0);
    note(1, ticks32(), 0);
    from = REG(FX3_GCTL_WATCHDOG_TIMER0);          /* two clocks, one against the other */
    wait_us(50000);
    note(2, from - REG(FX3_GCTL_WATCHDOG_TIMER0), REG(FX3_GCTL_WATCHDOG_TIMER0));
    stop(2);

    from = ticks32();
    watchdog_arm(5000);
    note(10, ticks32() - from, REG(FX3_GCTL_WATCHDOG_CS));
    for (i = 0; i < 6; i++) {
        from = ticks32();
        watchdog_feed();
        note(11, ticks32() - from, REG(FX3_GCTL_WATCHDOG_TIMER0));
        wait_us(200);
        note(12, REG(FX3_GCTL_WATCHDOG_TIMER0), 0);
        wait_us(20000);
        note(13, REG(FX3_GCTL_WATCHDOG_TIMER0), 0);
    }
    stop(3);
    JOURNAL->step = 4;
    for (;;)
        ;
}
