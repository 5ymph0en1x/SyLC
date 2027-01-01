/* The critical zone: the very first instructions of our loader's image, started by the maker's boot code from the Leap's
 * flash. Before anything else it takes the mark off its own slot, so that the maker's firmware starts again at the next
 * power-up whatever happens after. Until that byte is written, a mistake here leaves a Leap that starts us for ever.
 *
 * So: nothing is taken for granted but what the maker's boot code leaves (measured on a real device);
 * no interrupt, no cache, no memory management, no main clock, no USB is touched; every wait is a count; nothing is
 * called outside this file; and the only write to the flash is ecrit.h's, one byte, at the one place `mark_at` says.
 * verifie.py checks what can be checked of this on the file that is written. */
#include "puce.h"                                  /* its names of registers and pins; none of its functions is linked here */
#include "garde.h"

#ifndef MARK_AT
#define MARK_AT 0x010000u                          /* the first byte of our slot. Trial builds give an unused byte instead. */
#endif
static const volatile uint32_t mark_at = MARK_AT;  /* kept as data: the instructions are the same whatever it says */

#define SLOT_SEEN  (*(volatile uint8_t *)0x4007F000u)   /* left by the maker's boot code: 1 when it started this slot */
#define CLOCK      53u
#define SELECT     54u
#define SEEN       55u
#define DATA       56u
#define OURS       (1u << (CLOCK - 32u) | 1u << (SELECT - 32u) | 1u << (SEEN - 32u) | 1u << (DATA - 32u))

static void turns(uint32_t n)                      /* a wait: two instructions a turn or more */
{
    while (n--)
        __asm__ volatile("");
}

static void wire_select(uint32_t on) { PIN(SELECT) = PIN_OUT | (on ? 0u : 1u); }   /* it listens while the wire is low */
static void wire_clock(uint32_t high) { PIN(CLOCK) = PIN_OUT | high; }
static void wire_data(uint32_t high) { PIN(DATA) = PIN_OUT | high; }
static uint32_t wire_seen(void) { return PIN(SEEN) >> 1 & 1u; }
static void wire_pause(void) { turns(64); }

#include "ecrit.h"

/* Thirty seconds to get to the loader, which then feeds it: the same writes as depart.S, proven from every state our
 * programs start in. The counter is 32768 a second; the chip is reset when its 20 low bits are all zero. */
static void watchdog(void)
{
    uint32_t cs;
    REG(FX3_GCTL_WATCHDOG_TIMER0) = 983040u;
    turns(0x20000u);                               /* seen on the slow clock */
    cs = REG(FX3_GCTL_WATCHDOG_CS);
    if (!(cs & 0x80000000u))
        cs = 0x82490000u;                          /* its clock: the crystal's, / 586, unless it was already chosen */
    REG(FX3_GCTL_WATCHDOG_CS) = (cs & 0xFFFF0000u) | 0x03A2u;   /* second counter off; 20 bits, reset */
}

/* The pins' block, which the maker's boot code leaves off: the writes of puce.c's chip_begin, in its order, without the
 * main clock and the processor's (left as they are) and without the timer. Then the flash's four wires, taken from the
 * maker's SPI block: not selected first. */
static void pins(void)
{
    uint32_t n;
    REG(FX3_GCTL_GPIO_FAST_CLK) = FX3_GCTL_GPIO_FAST_CLK_CLK_EN | (3u << FX3_GCTL_GPIO_FAST_CLK_SRC_SHIFT) | (4u - 1u);
    turns(2000);
    REG(FX3_GCTL_GPIO_SLOW_CLK) = FX3_GCTL_GPIO_SLOW_CLK_CLK_EN | 63u;
    turns(2000);
    if (!(REG(FX3_LPP_POWER) & FX3_LPP_POWER_ACTIVE)) {
        REG(FX3_LPP_POWER) = FX3_LPP_POWER_RESETN;
        for (n = 0; n < 100000u && !(REG(FX3_LPP_POWER) & FX3_LPP_POWER_ACTIVE); n++)
            ;
    }
    REG(FX3_GPIO_POWER) = 0;
    turns(20000);
    REG(FX3_GPIO_POWER) = FX3_GPIO_POWER_RESETN;
    for (n = 0; n < 100000u && !(REG(FX3_GPIO_POWER) & FX3_GPIO_POWER_ACTIVE); n++)
        ;
    REG(FX3_GCTL_GPIO_COMPLEX) = 0;
    REG(FX3_GCTL_GPIO_COMPLEX + 4) = 0;
    wire_select(0);
    wire_clock(0);
    wire_data(0);
    PIN(SEEN) = FX3_GPIO_SIMPLE_ENABLE | FX3_GPIO_SIMPLE_INPUT_EN;
    REG(FX3_GCTL_GPIO_SIMPLE + 4) |= OURS;
    turns(2000);
}

void garde(void)
{
    uint32_t slot, did, polls = 0;
    watchdog();
    slot = SLOT_SEEN;
    if (slot == 1u)
        pins();
#ifdef LIRE_SEULEMENT                              /* trial build: the same wires, asked only who the flash is */
    {
        uint8_t byte = 0;
        if (slot != 1u)
            pins();
        did = flash_id();
        flash_read(mark_at, &byte, 1);
        polls = byte;
        (void)guard;
    }
#else
    did = guard(slot, mark_at, &polls);            /* nothing is asked of the flash unless slot is 1 */
#endif
    GUARD_SAID->slot_seen = slot;
    GUARD_SAID->did = did;
    GUARD_SAID->polls = polls;
    GUARD_SAID->says = GUARD_SAYS;
}

/* The entry. Supervisor mode, both interrupts off; a stack of our own just under what the guard leaves for the loader,
 * above the image and below everything the loader will load. */
__asm__(
"	.section .garde.entry, \"ax\"\n"
"	.arm\n"
"	.globl _start\n"
"_start:\n"
"	msr	cpsr_c, #0xD3\n"
"	ldr	sp, =0x40007F00\n"
"	bl	garde\n"
"	b	passeur\n"
"	.ltorg\n"
"	.text\n");
