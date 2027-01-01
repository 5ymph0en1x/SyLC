/* The image written to the Leap's free slot: one piece, where the maker has already loaded programs on this Leap and
 * below everything the loader loads. First the critical zone (garde.c), then the mover, then the loader it moves. */
ENTRY(_start)
MEMORY
{
	IMAGE : ORIGIN = 0x40003000, LENGTH = 0x4000
}
SECTIONS
{
	.image : {
		KEEP(*(.garde.entry))
		*garde.o(.text* .rodata*)
		. = ALIGN(4);
		_garde_end = .;
		*passeur.o(.text* .rodata*)
		. = ALIGN(4);
		KEEP(*(.charge))
        . = ALIGN(8);   /* an even number of words: verifie.py says why (a write cut short, walked by the maker) */
		. = ALIGN(4);
	} > IMAGE
	.other : { *(.text*) *(.rodata*) *(.data*) *(.bss*) *(COMMON) } > IMAGE
	ASSERT(SIZEOF(.other) == 0, "the image has nothing but the guard, the mover and the loader, and no data of its own")
	/DISCARD/ : { *(.ARM.extab*) *(.ARM.exidx*) *(.comment) }   /* .ARM.attributes stays: the listing verifie.py reads needs it */
}
