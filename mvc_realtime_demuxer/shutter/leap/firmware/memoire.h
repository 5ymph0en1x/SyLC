/* The Leap's flash, read only, over its four wires held by hand (bus.h). Nothing here can write to it. */
#ifndef MEMOIRE_H
#define MEMOIRE_H
#include <stdint.h>

void flash_begin(void);                            /* takes pins 53 to 56 */
void flash_end(void);                              /* not selected, then the pins given back */
uint32_t flash_identity(void);                     /* maker << 16 | kind << 8 | size; 0 or 0xFFFFFF: nobody answers */
void flash_bytes(uint32_t address, uint8_t *out, uint32_t n);
#endif
