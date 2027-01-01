#include "memoire.h"
#include "puce.h"

/* The chip's own SPI pins, where the maker's boot code reads the flash from. */
#define CLOCK   53u
#define SELECT  54u
#define SEEN    55u
#define DATA    56u
#define PIN_IN  (FX3_GPIO_SIMPLE_ENABLE | FX3_GPIO_SIMPLE_INPUT_EN)

static void wire_select(uint32_t on) { PIN(SELECT) = PIN_OUT | (on ? 0u : 1u); }   /* it listens while the wire is low */
static void wire_clock(uint32_t high) { PIN(CLOCK) = PIN_OUT | (high ? 1u : 0u); }
static void wire_data(uint32_t high) { PIN(DATA) = PIN_OUT | (high ? 1u : 0u); }
static uint32_t wire_seen(void) { return PIN(SEEN) >> 1 & 1u; }
static void wire_pause(void) { wait_us(1); }

#include "bus.h"

void flash_begin(void)
{
    pin_take(SELECT, PIN_OUT | 1u);                /* not selected before anything else moves */
    pin_take(CLOCK, PIN_OUT);
    pin_take(DATA, PIN_OUT);
    pin_take(SEEN, PIN_IN);
    wait_us(100);
}

void flash_end(void)                               /* not selected, then the four pins back to whom the maker left them */
{
    wire_select(0);
    wire_clock(0);
    wire_data(0);
    wait_us(10);
    REG(FX3_GCTL_GPIO_SIMPLE + 4) &= ~(1u << (CLOCK - 32u) | 1u << (SELECT - 32u) | 1u << (SEEN - 32u) | 1u << (DATA - 32u));
}

uint32_t flash_identity(void) { return flash_id(); }

void flash_bytes(uint32_t address, uint8_t *out, uint32_t n) { flash_read(address, out, n); }
