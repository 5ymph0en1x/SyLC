/* The two image sensors (MT9V024), spoken to on their two wires by hand: pins 58 and 59, pulled low or let go. */
#ifndef CAPTEURS_H
#define CAPTEURS_H
#include <stdint.h>
void sensors_begin(void);
/* address: 8 bits, the last one 0. 1 when every byte was acknowledged. */
int sensor_put(uint8_t address, uint8_t reg, uint16_t value);
int sensor_get(uint8_t address, uint8_t reg, uint8_t out[2]);
int sensor_there(uint8_t address, uint8_t *first);   /* does anything answer there? reads one byte */
#endif
