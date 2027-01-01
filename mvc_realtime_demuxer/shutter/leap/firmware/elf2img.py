"""ELF -> image the Leap's USB chip boots (Cypress FX3). Does the work of the SDK's elf2img, without a host compiler.

  python -I elf2img.py program.elf program.img
"""
import struct
import sys


def convert(elf: bytes) -> bytes:
    if elf[:6] != b"\x7fELF\x01\x01":
        raise ValueError("not a 32-bit little-endian ELF")
    entry, phoff = struct.unpack_from("<II", elf, 24)
    phentsize, phnum = struct.unpack_from("<HH", elf, 42)
    out, total = bytearray(b"CY\x1c\xb0"), 0
    for i in range(phnum):
        kind, offset, virtual, _, filled, taken, _, _ = struct.unpack_from("<8I", elf, phoff + i * phentsize)
        if kind != 1 or not taken:
            continue
        data = elf[offset:offset + filled]
        data += bytes((taken + 3) // 4 * 4 - len(data))     # the zeroed memory too: the program counts on it
        if virtual < 0x100:             # the vectors: the chip's own ROM holds them during the boot
            data, virtual = data[0x100 - virtual:], 0x100
            if not data:
                continue
        for at in range(0, len(data), 0x10000):              # in slices of 64 KB, as the SDK's own tool cuts them
            part = data[at:at + 0x10000]
            out += struct.pack("<II", len(part) // 4, virtual + at) + part
        total += sum(struct.unpack(f"<{len(data) // 4}I", data))
    return bytes(out + struct.pack("<III", 0, entry, total & 0xFFFFFFFF))


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as source:
        image = convert(source.read())
    with open(sys.argv[2], "wb") as target:
        target.write(image)
    print(f"{sys.argv[2]}: {len(image)} bytes")
