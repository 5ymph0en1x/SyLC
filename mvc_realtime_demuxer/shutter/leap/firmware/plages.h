/* Where the loader lets the PC write, read and jump: as the first loader did. Never itself
 * (0x40068000 and up), never the maker's boot code (0x40078000 and up). Pure, tried on the PC. */
#ifndef PLAGES_H
#define PLAGES_H
#include <stdint.h>

static inline int loader_may(uint32_t address, uint32_t length)
{
    if (address & 3u)
        return 0;
    if (address >= 0x100u && address < 0x4000u)                /* the processor's own memory */
        return length <= 0x4000u - address;
    if (address >= 0x40003000u && address < 0x40068000u)
        return length <= 0x40068000u - address;
    return 0;
}

#endif
