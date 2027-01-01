/* Fourth trial: the preparation image entered as the maker's boot code would enter it. The PC leaves the image at
 * LOADER_COPY; we put it in place, bring the chip to what the maker leaves (measured on a real device,
 * one block of lines here for each line there), and enter it. No USB. Nothing is written to the flash by this file.
 * HOW_FAR  1: entered as we are (after chip_begin).
 *          2: the maker's state, by our own writes.
 *          3: the same for the peripherals, then through the maker's own way out (0x4007B728), still in memory.
 *          4: as 2, and the main power and clock bits of GCTL_CONTROL taken off: what we believe a start from the flash
 *             finds, since only the maker's USB start sets them (0x4007AD8C) and it is not on that path.
 * SLOT_LEFT, when not 0: the byte left at 0x4007F000, where the maker says which slot it started. */
#include "puce.h"

#define SLOT_BYTE  (*(volatile uint8_t *)0x4007F000u)
#define I2C_POWER  REG(0xE00007F4u)
#define UART_POWER REG(0xE0000BF4u)
#define SPI_POWER  REG(0xE0000FF4u)
#define ON         0x80000000u                     /* the "out of reset" bit of a block, the "running" bit of a clock */

static void turns(uint32_t n)
{
    while (n--)
        __asm__ volatile("");
}

static uint32_t put_in_place(void)                 /* the image the PC left, each section where it says; returns the entry */
{
    const uint32_t *p = (const uint32_t *)LOADER_COPY;
    if ((*p & 0xFFFFu) != 0x5943u)
        return 0;
    for (p++; p[0];) {
        uint32_t words = p[0], *to = (uint32_t *)p[1];
        for (p += 2; words; words--)
            *to++ = *p++;
    }
    return p[1];
}

static void look(uint32_t at)                      /* what the registers say, for the PC to read in the journal */
{
    static const uint32_t which[] = { FX3_GCTL_GPIO_SIMPLE, FX3_GCTL_GPIO_SIMPLE + 4, FX3_GCTL_IOMATRIX, FX3_LPP_POWER, FX3_GPIO_POWER,
        0xE0000FF4u, FX3_GCTL_GPIO_FAST_CLK, FX3_GCTL_GPIO_SLOW_CLK, FX3_GCTL_SPI_CORE_CLK, FX3_GCTL_WATCHDOG_CS, FX3_GCTL_CONTROL,
        FX3_GCTL_PLL_CFG, FX3_GCTL_CPU_CLK_CFG, 0x40000000u };
    uint32_t i, control;
    for (i = 0; i < sizeof which / sizeof *which; i++)
        JOURNAL->seen[at + i] = REG(which[i]);
    __asm__ volatile("mrc p15, 0, %0, c1, c0, 0" : "=r"(control));
    JOURNAL->seen[at + i] = control;
    JOURNAL->seen[at + i + 1] = SLOT_BYTE;
}

static void as_the_maker_leaves(uint32_t entry)
{
    uint32_t n;
    /* processor: interrupts all taken off the controller */
    REG(FX3_VIC_INT_CLEAR) = 0xFFFFFFFFu;
    /* pins: its own overrides, pin 50 alone; 53 to 56 to the SPI block; its matrix, 0x400 (written at 0x4007B1DC), where
     * the first loader leaves 0x410 */
    REG(FX3_GCTL_GPIO_SIMPLE) = 0;
    REG(FX3_GCTL_GPIO_SIMPLE + 4) = 0x00040000u;
    turns(2000);
    REG(FX3_GCTL_IOMATRIX) = 0x400u;
    /* slow peripherals: SPI, I2C, UART, pins and their common block off, clocks stopped */
    SPI_POWER &= ~ON;
    I2C_POWER &= ~ON;
    UART_POWER &= ~ON;
    REG(FX3_GPIO_POWER) &= ~ON;
    REG(FX3_LPP_POWER) &= ~ON;
    for (n = 0; n < 100000u && (REG(FX3_LPP_POWER) & FX3_LPP_POWER_ACTIVE); n++)
        ;
    REG(FX3_GCTL_GPIO_SLOW_CLK) = 0;
    turns(2000);
    REG(FX3_GCTL_GPIO_FAST_CLK) = 0;
    REG(FX3_GCTL_I2C_CORE_CLK) &= ~ON;
    REG(FX3_GCTL_SPI_CORE_CLK) &= ~ON;
    REG(FX3_GCTL_UART_CORE_CLK) &= ~ON;
    /* watchdogs: both stopped */
    REG(FX3_GCTL_WATCHDOG_CS) |= 0x0303u;
    /* memory: the entry at 0x40000000, "boot complete" */
    REG(0x40000000u) = entry;
    REG(FX3_GCTL_CONTROL) |= FX3_GCTL_CONTROL_BOOT_COMPLETE;
    /* main clock: x 21 and CPU_CLK_CFG 0x1131 are already ours (chip_begin); caches, mode and stack: enter() */
}

/* System mode on the maker's own stack, interrupts not masked; then either caches invalidated and the instruction cache
 * off, as the maker does, or the maker's own way out, which does it itself. r0: the entry, as the maker gives it. */
static void __attribute__((noreturn, naked)) enter(uint32_t entry, uint32_t how)
{
    (void)entry; (void)how;
    __asm__(
        "	msr	cpsr_c, #0x1F\n"
        "	ldr	sp, =0x4007E730\n"
        "	cmp	r1, #3\n"
        "	moveq	r1, #0\n"
        "	ldreq	pc, =0x4007B728\n"
        "	mrc	p15, 0, r1, c1, c0, 0\n"
        "	bic	r1, r1, #0x1000\n"
        "	mcr	p15, 0, r1, c1, c0, 0\n"
        "	mov	r1, #0\n"
        "	mcr	p15, 0, r1, c7, c7, 0\n"
        "	bx	r0\n"
        "	.ltorg\n");
}

int main(void)
{
    const uint32_t how = HOW_FAR, slot = SLOT_LEFT;
    uint32_t entry;
    journal_begin();
    chip_begin();
    JOURNAL->step = 1;
    look(0);
    entry = put_in_place();
    if (!entry)
        for (;;)                                   /* nothing left for us: the watchdog of depart.S gives the Leap back */
            ;
    if (slot)
        SLOT_BYTE = (uint8_t)slot;
    JOURNAL->step = 2;
    if (how < 2)
        go(entry);
    if (how >= 4) {                                /* while the watchdog of depart.S still runs: should the chip stop here, it comes back */
        REG(FX3_GCTL_CONTROL) &= ~((how == 4 ? 1u << 27 : 0u) | FX3_GCTL_CONTROL_MAIN_POWER_EN | FX3_GCTL_CONTROL_MAIN_CLOCK_EN |
                                   FX3_GCTL_CONTROL_WAKEUP_CPU_INT);
        turns(200000);
        JOURNAL->seen[40] = REG(FX3_GCTL_CONTROL);
    }
    as_the_maker_leaves(entry);
    /* What the black box told of the true cold start (2026-12-20): CONTROL d8240101, WAKEUP_POLARITY 0x800, the USB
     * block's clock off. 5: all of it. 6: the analog switch alone. 7: all of it but the analog switch. */
    if (how >= 5) {
        if (how != 6) {
            REG(FX3_GCTL_WAKEUP_POLARITY) = FX3_GCTL_WAKEUP_POLARITY_POL_UIB_VBUS;
            REG(FX3_GCTL_UIB_CORE_CLK) = 0x0000000Au;
            REG(FX3_GCTL_CONTROL) |= FX3_GCTL_CONTROL_USB_POWER_EN;
        }
        if (how != 7)
            REG(FX3_GCTL_CONTROL) |= FX3_GCTL_CONTROL_ANALOG_SWITCH;
        JOURNAL->seen[41] = REG(FX3_GCTL_CONTROL);
    }
    look(16);
    JOURNAL->step = 3;
    enter(entry, how);
}
