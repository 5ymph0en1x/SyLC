/* A program in the memory the loader may fill, where the first emitter was. */
ENTRY(_start)
MEMORY
{
	CODE : ORIGIN = 0x40008000, LENGTH = 0x10000
	DATA : ORIGIN = 0x40018000, LENGTH = 0x4000
}
SECTIONS
{
	.text : { KEEP(*(.depart)) *(.text*) *(.rodata*) . = ALIGN(4); } > CODE
	.data : { *(.data*) . = ALIGN(4); } > DATA
	.bss (NOLOAD) : { _bss_start = .; *(.bss*) *(COMMON) . = ALIGN(4); _bss_end = .; } > DATA
	/DISCARD/ : { *(.ARM.extab*) *(.ARM.exidx*) *(.comment) *(.ARM.attributes) }
}
