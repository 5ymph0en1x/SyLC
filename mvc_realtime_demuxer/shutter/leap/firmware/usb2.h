/* USB 2 as a device, control endpoint only, without any interrupt: the main loop asks. Both our programs' requests, and
 * the descriptors that make Windows bind its own WinUSB driver. Order of writes of fx3lafw's bsp/usb.c and bsp/dma.c
 * (MIT-style licence, tiers/fx3lafw); requests of our first base, derived from leap-fw's loader (MIT licence). */
#ifndef USB2_H
#define USB2_H
#include <stdint.h>

typedef struct { uint8_t type, request; uint16_t value, index, length; } Ask;

#define SCRATCH        ((uint8_t *)0x40077000u)   /* 4 KB outside every program */
#define SCRATCH_SIZE   4096u

/* given by the program */
extern const uint16_t kProduct;
extern const char kName[];
int memory_allowed(uint32_t address, uint32_t length, int reading);
int own_request(const Ask *ask, uint32_t value);  /* 1 when answered (acknowledged or data sent), 0: refused */
void meanwhile(void);                              /* called while a transfer is waited for */

void usb_begin(void);
void usb_poll(void);
void usb_end(void);                                /* off the bus, its block off as at power-on */
int usb_configured(void);
void acknowledge(void);
int answer(const void *data, uint32_t length, uint32_t asked);
int receive(void *data, uint32_t length);          /* acknowledges, then takes the data */
extern uint32_t jump_wanted;                       /* the PC loaded another program: where it starts, 0 = none */
#endif
