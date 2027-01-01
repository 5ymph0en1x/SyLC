/* The first instructions. Entered from the loader, or from anything: nothing is taken for granted but the memory itself.
 * One processor mode for good, no interrupt ever. Instruction cache only: the transfer engine and the program then
 * always see the same memory. */
	.syntax unified
	.arm
	.section .depart, "ax"
	.globl _start
/* The loader's black box (garde.h): how far these first instructions got, one word the PC can read later. */
	.macro	milestone n
#ifdef BOITE
	ldr	r0, =0x40067DF0
	ldr	r1, =0x30504544 + (\n << 24)   /* "DEP1" .. "DEP4" */
	str	r1, [r0]
#endif
	.endm

_start:
	msr	cpsr_c, #0xD3                   /* supervisor, both interrupts off */
	milestone 1

	/* Before anything else, eight seconds to prove ourselves: the watchdog counts 32768 a second, down, and resets the chip
	 * when its 20 low bits are all zero. The Leap is then its maker's again, without anybody pulling the cable. */
	ldr	r0, =0xE0050018
	ldr	r1, =262144
	str	r1, [r0]
	mov	r2, #0x20000
1:	subs	r2, r2, #1
	bne	1b
	ldr	r0, =0xE0050014
	ldr	r1, [r0]
	tst	r1, #0x80000000                 /* its clock: the crystal's, / 586, unless it was already chosen */
	ldreq	r1, =0x82490000
	mov	r1, r1, lsr #16
	mov	r1, r1, lsl #16
	orr	r1, r1, #0x0300                 /* the second counter off */
	orr	r1, r1, #0x00A2                 /* 20 bits, reset */
	str	r1, [r0]
	milestone 2

1:	mrc	p15, 0, apsr_nzcv, c7, c14, 3   /* what a data cache may still hold goes to memory */
	bne	1b
	mov	r0, #0
	mcr	p15, 0, r0, c7, c10, 4
	mrc	p15, 0, r1, c1, c0, 0
	bic	r1, r1, #0x0005                 /* no memory management, no data cache */
	bic	r1, r1, #0x3000                 /* vectors at 0, no instruction cache for a moment */
	mcr	p15, 0, r1, c1, c0, 0
	mcr	p15, 0, r0, c7, c7, 0
	mcr	p15, 0, r0, c8, c7, 0
	orr	r1, r1, #0x1000                 /* instruction cache */
	mcr	p15, 0, r1, c1, c0, 0
	ldr	r0, =0x10000011                 /* the processor's own memories: 8 KB of data at 0x10000000 */
	mcr	p15, 0, r0, c9, c1, 0
	ldr	r0, =0x00000015                 /* 16 KB at 0 */
	mcr	p15, 0, r0, c9, c1, 1
	ldr	sp, =0x10002000
	milestone 3

	adr	r0, vectors                     /* a fault is written down, then waits for the watchdog */
	mov	r1, #0
	mov	r2, #16
1:	ldr	r3, [r0], #4
	str	r3, [r1], #4
	subs	r2, r2, #1
	bne	1b

	ldr	r0, =_bss_start
	ldr	r1, =_bss_end
	mov	r2, #0
1:	cmp	r0, r1
	strlo	r2, [r0], #4
	blo	1b
	milestone 4
	bl	main
1:	b	1b

vectors:
	ldr	pc, [pc, #24]
	ldr	pc, [pc, #24]
	ldr	pc, [pc, #24]
	ldr	pc, [pc, #24]
	ldr	pc, [pc, #24]
	ldr	pc, [pc, #24]
	ldr	pc, [pc, #24]
	ldr	pc, [pc, #24]
	.word	_start, undefined, undefined, prefetch, data, undefined, undefined, undefined

undefined:
	mov	r0, #1
	b	fault
prefetch:
	mov	r0, #2
	b	fault
data:
	mov	r0, #3
fault:
	mov	r1, lr
	ldr	sp, =0x10000400
	bl	fell
1:	b	1b

/* Into another program: r0 its first instruction. */
	.globl go
go:
	mov	r4, r0
	mov	r0, #0
	mrc	p15, 0, r1, c1, c0, 0
	bic	r1, r1, #0x1000
	mcr	p15, 0, r1, c1, c0, 0
	mcr	p15, 0, r0, c7, c10, 4
	mcr	p15, 0, r0, c7, c7, 0
	bx	r4
	.ltorg
