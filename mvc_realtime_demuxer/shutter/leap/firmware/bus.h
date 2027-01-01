/* The Leap's flash, read over its four wires driven one at a time. Pure: no register here, so that the PC tries the very
 * same lines against a model (../libre_essais.cpp). Mode 0, highest bit first.
 *
 * Whoever includes this gives, before the include:
 *   static void wire_select(uint32_t on);     the flash listens while on
 *   static void wire_clock(uint32_t high);
 *   static void wire_data(uint32_t high);     what we say
 *   static uint32_t wire_seen(void);          what it says, 0 or 1
 *   static void wire_pause(void);             long enough for the slowest of the two
 * Nothing here writes to the flash: the only write is in ecrit.h. */
#ifndef BUS_H
#define BUS_H
#include <stdint.h>

static inline void bus_give(uint8_t byte)
{
    int i;
    for (i = 7; i >= 0; i--) {
        wire_data(byte >> i & 1u);
        wire_pause();
        wire_clock(1);                             /* taken as the clock rises */
        wire_pause();
        wire_clock(0);
    }
}

static inline uint8_t bus_take(void)
{
    uint8_t byte = 0;
    int i;
    for (i = 0; i < 8; i++) {
        wire_pause();                              /* shown since the clock fell */
        wire_clock(1);
        byte = (uint8_t)(byte << 1 | (wire_seen() & 1u));
        wire_pause();
        wire_clock(0);
    }
    return byte;
}

static inline void bus_begin(uint8_t command)
{
    wire_clock(0);
    wire_pause();
    wire_select(1);
    wire_pause();
    bus_give(command);
}

static inline void bus_end(void)
{
    wire_pause();
    wire_select(0);
    wire_pause();
}

static inline uint32_t flash_id(void)              /* maker << 16 | kind << 8 | size */
{
    uint32_t id;
    bus_begin(0x9F);
    id = (uint32_t)bus_take() << 16;
    id |= (uint32_t)bus_take() << 8;
    id |= bus_take();
    bus_end();
    return id;
}

static inline void flash_read(uint32_t address, uint8_t *out, uint32_t n)
{
    bus_begin(0x03);
    bus_give((uint8_t)(address >> 16));
    bus_give((uint8_t)(address >> 8));
    bus_give((uint8_t)address);
    while (n--)
        *out++ = bus_take();
    bus_end();
}

static inline uint32_t flash_busy(void)            /* 1 while a write is still going on */
{
    uint32_t status;
    bus_begin(0x05);
    status = bus_take();
    bus_end();
    return status & 1u;
}

#endif
