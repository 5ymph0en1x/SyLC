/* The loader: above everything it may load (plages.h), below the maker's boot code. */
ENTRY(_start)
MEMORY
{
	CODE : ORIGIN = 0x40068000, LENGTH = 0x7000
	DATA : ORIGIN = 0x4006F000, LENGTH = 0x1000
}
SECTIONS
{
	.text : { KEEP(*(.depart)) *(.text*) *(.rodata*) . = ALIGN(4); } > CODE
	.data : { *(.data*) . = ALIGN(4); } > DATA
	.bss (NOLOAD) : { _bss_start = .; *(.bss*) *(COMMON) . = ALIGN(4); _bss_end = .; } > DATA
	/DISCARD/ : { *(.ARM.extab*) *(.ARM.exidx*) *(.comment) *(.ARM.attributes) }
}
