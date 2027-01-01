/* The loader, carried in the preparation image as it was built: chargeur.img, found through -I. */
	.section .charge, "a"
	.balign 4
	.globl charge
charge:
#ifdef SANS_CHARGE	/* the watchdog's trial: nothing to move, the mover waits for it */
	.word	0
#else
	.incbin "chargeur.img"
#endif
	.balign 4
