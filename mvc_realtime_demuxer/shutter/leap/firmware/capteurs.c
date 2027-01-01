#include "capteurs.h"
#include "puce.h"

#define CLOCK 58u
#define DATA  59u
#define HALF  TICKS(2u)                            /* some 200 kHz; the sensors take 400 */

static void clock_is(uint32_t high)
{
    uint32_t from;
    PIN(CLOCK) = PIN_OPEN | high;
    if (high)                                      /* it really is high once everyone lets go of it */
        for (from = ticks32(); !(PIN(CLOCK) & FX3_GPIO_SIMPLE_IN_VALUE) && ticks32() - from < TICKS(200u);)
            ;
    for (from = ticks32(); ticks32() - from < HALF;)
        ;
}

static void data_is(uint32_t high)
{
    uint32_t from;
    PIN(DATA) = PIN_OPEN | high;
    for (from = ticks32(); ticks32() - from < HALF / 2;)
        ;
}

static uint32_t data_seen(void) { return PIN(DATA) >> 1 & 1u; }

static void start(void)
{
    data_is(1);
    clock_is(1);
    data_is(0);
    clock_is(0);
}

static void stop(void)
{
    data_is(0);
    clock_is(1);
    data_is(1);
}

static int give(uint8_t byte)                      /* 1 when it was taken */
{
    int i, taken;
    for (i = 7; i >= 0; i--) {
        data_is(byte >> i & 1u);
        clock_is(1);
        clock_is(0);
    }
    data_is(1);
    clock_is(1);
    taken = !data_seen();
    clock_is(0);
    return taken;
}

static uint8_t take(int more)
{
    uint8_t byte = 0;
    int i;
    data_is(1);
    for (i = 0; i < 8; i++) {
        clock_is(1);
        byte = (uint8_t)(byte << 1 | data_seen());
        clock_is(0);
    }
    data_is(more ? 0 : 1);
    clock_is(1);
    clock_is(0);
    data_is(1);
    return byte;
}

void sensors_begin(void)
{
    int i;
    pin_take(CLOCK, PIN_OPEN | 1u);
    pin_take(DATA, PIN_OPEN | 1u);
    for (i = 0; i < 9; i++) {                      /* a sensor left in the middle of a byte lets go of the wire */
        clock_is(0);
        clock_is(1);
    }
    stop();
}

int sensor_put(uint8_t address, uint8_t reg, uint16_t value)
{
    int ok;
    start();
    ok = give(address) && give(reg) && give((uint8_t)(value >> 8)) && give((uint8_t)value);
    stop();
    return ok;
}

int sensor_get(uint8_t address, uint8_t reg, uint8_t out[2])
{
    int ok;
    start();
    ok = give(address) && give(reg);
    if (ok) {
        start();
        ok = give(address | 1u);
    }
    if (ok) {
        out[0] = take(1);
        out[1] = take(0);
    }
    stop();
    return ok;
}

int sensor_there(uint8_t address, uint8_t *first)
{
    int ok;
    start();
    ok = give(address | 1u);
    if (ok)
        *first = take(0);
    stop();
    return ok;
}
