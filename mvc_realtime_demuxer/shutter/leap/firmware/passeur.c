/* The mover: after the guard, puts the loader where it lives (it is kept in this image as the image of a program, the
 * way the chip keeps them) and enters it. Nothing here touches the flash. */
#include <stdint.h>

extern const uint32_t charge[];                    /* charge.S: chargeur.img, as built */

void passeur(void) __attribute__((noreturn));
void passeur(void)
{
    const uint32_t *p = charge;
    uint32_t entry;
    if ((*p & 0xFFFFu) != 0x5943u)                 /* "CY". Not there: we wait for the guard's watchdog. */
        for (;;)
            ;
    for (p++; p[0];) {
        uint32_t words = p[0], *to = (uint32_t *)p[1];
        for (p += 2; words; words--)
            *to++ = *p++;
    }
    entry = p[1];
    __asm__ volatile(
        "1:	mrc	p15, 0, apsr_nzcv, c7, c14, 3\n"   /* what a data cache may hold goes to memory */
        "	bne	1b\n"
        "	mov	r1, #0\n"
        "	mcr	p15, 0, r1, c7, c10, 4\n"
        "	mcr	p15, 0, r1, c7, c5, 0\n"           /* no instruction of whoever lived there before */
        "	bx	%0\n" : : "r"(entry) : "r1", "cc", "memory");
    __builtin_unreachable();
}
