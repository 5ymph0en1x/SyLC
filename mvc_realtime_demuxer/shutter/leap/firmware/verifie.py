"""Is this image fit to be written to the Leap's free slot? Everything that can be told without the Leap.

  python -I verifie.py IMAGE.img PROGRAM.elf PROGRAM.map [--flash BACKUP.bin [--erased-to 0x080000]]
                       [--mark 0x03FFFF | --reading | --no-loader] [--same-but-mark OTHER.img]

Exit 0 and one line when nothing is wrong; else the list, and exit 1. --mark, --reading and --no-loader are for trial
builds, which the line then calls TRIAL: never for the slot. What is checked:
  - the header, the size (a multiple of 8 under 16384), the checksum;
  - the image is the one made from the program given, byte for byte;
  - every section between 0x40003000 and 0x40008000, the entry at the very first instruction;
  - the maker's own loading replayed byte for byte (fabricant.md): nothing misread, nothing spoiled by its overrun;
  - the critical zone, from the entry to the end of the guard: under 200 instructions, no branch out of it but one, to the
    mover, nothing through a register;
  - the loader carried where the mover looks for it;
  - the guard called before the way out, and in it the one write: "write enable", "program", the byte 0x41;
  - the one word that says where the guard writes: the mark of our own slot (or the one asked for, for trial builds);
  - with --flash, this Leap's whole memory as memoire.py kept it: the write of the image cut after any page, replayed as
    the maker would start from it; it must refuse the slot each time and write nowhere odd;
  - no Cypress code in the map; the only write code (ecrit.h) included by garde.c alone.
"""
import hashlib
import os
import pathlib
import re
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
LOW, HIGH = 0x40003000, 0x40008000                  # where the maker has already loaded sections on this Leap, below our programs
STACK = 0x40007800                                  # the guard's stack and what it leaves are above
MAKER = (0x40078000, 0x40080000)
SLOT = 0x010000
CONDITIONS = "eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al"


def parse(image):
    """[(address, data, offset in the file)], entry, checksum kept, checksum counted."""
    at, sections, total = 4, [], 0
    while True:
        if at + 8 > len(image):
            raise ValueError("the image ends before its last section")
        words, address = struct.unpack_from("<II", image, at)
        at += 8
        if not words:
            if at + 4 > len(image):
                raise ValueError("the image ends before its checksum")
            return sections, address, struct.unpack_from("<I", image, at)[0], total & 0xFFFFFFFF
        if at + 4 * words > len(image):
            raise ValueError(f"the section at {address:#x} is longer than the image")
        sections.append((address, image[at:at + 4 * words], at))
        total += sum(struct.unpack_from(f"<{words}I", image, at))
        at += 4 * words


def maker_walks(read, base, memory=None, patience=1 << 18):
    """The maker's loading (0x4007848C) over a flash that `read(at, n)` gives. Returns the entry it would jump to (None:
    refused), what goes wrong, and where it wrote [(from, to, where in the flash)], overruns left out. `memory`, when
    given, takes every byte."""
    said, places, total, at = [], [], 0, base + 4
    if read(base, 4)[1:2] != b"Y":
        return None, ["the maker refuses it: byte 1 is not 'Y'"], places
    for _ in range(patience):
        words, to = struct.unpack("<II", read(at, 8))
        at += 8
        left = words << 2 & 0xFFFFFFFF
        if left >= 0x80000000:                      # negative for it: neither loaded nor the end
            continue
        if left == 0 or left > 0x100000:            # the end: the next word is the sum it expects
            if struct.unpack("<I", read(at, 4))[0] != total & 0xFFFFFFFF:
                return None, said + ["the maker refuses it: wrong checksum"], places
            return to, said, places
        places.append((to, to + left, at))
        while left > 0:
            useful = min(left, 256) - (at & 0xFF)   # up to the end of a page of the flash
            if useful <= 0 or useful % 4:
                return None, said + [f"the maker would misread the section at {to:#x}: a piece of {useful} bytes "
                                     f"(a section under 256 bytes, badly placed in the file)"], places
            piece = read(at, 256)                   # it always reads 256
            if memory is not None:
                for i, byte in enumerate(piece[:useful] if to + useful < 0x4000 else piece):   # low: through its own buffer, no overrun
                    memory[to + i] = byte
            total += sum(struct.unpack(f"<{useful // 4}I", piece[:useful]))   # it sums what it has just put in memory
            left, at, to = left - useful, at + useful, to + useful
    return None, said + ["the maker never finds the end of the sections"], places


def maker_loads(image, base=SLOT):
    """What the maker's boot code does with this image alone in the slot at `base`.
    Returns the memory it leaves ({address: byte}), the entry it would jump to (None: refused), and what goes wrong."""
    def flash(at, n):
        part = image[at - base:at - base + n]
        return part + b"\xff" * (n - len(part))

    memory = {}
    entry, said, places = maker_walks(flash, base, memory, 4096)
    if entry is not None:
        for address, end, at in places:
            meant = flash(at, end - address)
            if bytes(memory.get(address + i, 0x100) & 0xFF for i in range(end - address)) != meant:
                said.append(f"the maker's overrun (it reads 256 bytes at a time) spoils the section at {address:#x}")
    return memory, entry, said


USUAL = ((0x100, 0x4000), (LOW, 0x40068000))        # where the maker's own firmware and our image are loaded on this Leap


def cut_problems(image, flash, erased=0x080000):
    """The write of the image cut after any of its pages (the flash tool writes them in order, the first byte last), over
    this Leap's `flash` with the free slot erased up to `erased`. The maker then finds 0xFF where the image should go on,
    takes it for sections to skip, and walks on, 8 bytes at a time, as far as its own firmware. Whatever the cut, it must
    refuse the slot without having written anywhere but the usual places."""
    said, pages = [], -(-len(image) // 256)
    for written in range(1, pages):
        there = bytearray(flash)
        there[SLOT:erased] = b"\xff" * (erased - SLOT)
        there[SLOT + 1:SLOT + 256 * written] = image[1:256 * written]
        there += there[:512]                        # the addresses fold back

        def read(at, n, there=there):
            at %= len(flash)
            return bytes(there[at:at + n])

        entry, wrong, places = maker_walks(read, SLOT)
        odd = [f"{a:#x}" for a, b, _ in places if not any(low <= a and b <= high for low, high in USUAL)]
        if entry is not None:
            said.append(f"cut after {written} of {pages} pages: the maker would start it, at {entry:#x}")
        elif odd or wrong != ["the maker refuses it: wrong checksum"]:
            said.append(f"cut after {written} of {pages} pages: {'; '.join(wrong)}" + (f"; it would write at {', '.join(odd[:3])}" if odd else ""))
    return said


def instructions(listing, zone):
    """(address, mnemonic, operands) of what objdump -d shows inside the zone, data words left out."""
    found = []
    for line in listing.splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\s+[0-9a-f]{8}\s+(\S+)\s*(.*)$", line)
        if m and zone[0] <= int(m.group(1), 16) < zone[1] and not m.group(2).startswith("."):
            found.append((int(m.group(1), 16), m.group(2), m.group(3)))
    return found


def zone_problems(listing, zone, leave, reading=False):
    said, ways_out = [], 0
    inside = instructions(listing, zone)
    if not inside:
        return ["the critical zone is not in the listing"]
    # The one write, as the compiler lays ecrit.h: "write enable" (6), "program" (2), then the byte 0x41, each in r0.
    gives = [(i, rest.split("@")[0].replace(" ", "").replace("\t", "")) for i, (_, name, rest) in enumerate(inside) if name == "mov"]
    orders = [(i, {"r0,#6": 6, "r0,#2": 2}[what]) for i, what in gives if what in ("r0,#6", "r0,#2")]
    bytes_given = [i for i, what in gives if what == "r0,#65"]
    if reading:
        if orders:
            said.append("this trial must only read, yet its guard has the orders of a write")
    elif [order for _, order in orders] != [6, 2] or len(bytes_given) != 1 or not orders[1][0] < bytes_given[0]:
        said.append("the guard must write the mark once: \"write enable\", \"program\", then the byte 0x41, in that order; "
                    f"found orders {[order for _, order in orders]} and {len(bytes_given)} byte(s) 0x41")
    if len(inside) >= 200:
        said.append(f"the critical zone has {len(inside)} instructions: it must stay under 200")
    for address, name, rest in inside:
        first = rest.split(",")[0].strip()
        if re.fullmatch(f"b({CONDITIONS})?", name) or re.fullmatch(f"bl({CONDITIONS})?", name):
            target = int(rest.split()[0], 16)
            if zone[0] <= target < zone[1]:
                continue
            if target == leave and name == "b":
                ways_out += 1
            elif target == leave:
                ways_out += 2                       # a call or a conditional way out: not the one plain branch
            else:
                said.append(f"branch out of the critical zone at {address:#x}: {name} to {target:#x}")
        elif name.startswith(("bx", "blx")):
            if not (name.startswith("bx") and first == "lr"):
                said.append(f"branch through a register at {address:#x}: {name} {rest}")
        elif first == "pc" and name.startswith(("ldr", "mov", "add", "sub")):
            said.append(f"branch through pc at {address:#x}: {name} {rest}")
    if ways_out != 1:
        said.append(f"the critical zone must leave once, by one plain branch to {leave:#x}: {ways_out} found")
    else:
        at = next(i for i, (_, name, rest) in enumerate(inside) if name == "b" and int(rest.split()[0], 16) == leave)
        if at == 0 or inside[at - 1][1] != "bl":
            said.append("the way out must come right after the call of the guard: the mover would run without it")
    return said


def word_at(sections, address):
    for start, data, _ in sections:
        if start <= address and address + 4 <= start + len(data):
            return struct.unpack_from("<I", data, address - start)[0]
    return None


def problems(image, listing=None, zone=None, leave=None, mark_at=None, mark=SLOT, map_text="", includers=None, reading=False, charge_at=None):
    said = []
    if image[1:2] != b"Y" or image[3:4] != b"\xb0":
        said.append("header: byte 1 must be 'Y' and byte 3 0xB0")
    if len(image) % 4 or len(image) >= 16384:
        said.append(f"{len(image)} bytes: must be a multiple of 4 under 16384")
    elif len(image) % 8:
        said.append(f"{len(image)} bytes: the words of the sections must be an even number, for a cut write to be walked "
                    f"by the maker onto the headers of its own firmware, not between them")
    try:
        sections, entry, kept, counted = parse(image)
    except ValueError as wrong:
        return said + [str(wrong)]
    if kept != counted:
        said.append(f"checksum: {kept:#010x} kept, {counted:#010x} counted")
    for address, data, _ in sections:
        end = address + len(data)
        if address < MAKER[1] and end > MAKER[0]:
            said.append(f"section {address:#x}..{end:#x} touches the maker's boot code, {MAKER[0]:#x}..{MAKER[1]:#x}")
        elif not (LOW <= address and end <= HIGH):
            said.append(f"section {address:#x}..{end:#x} is outside {LOW:#x}..{HIGH:#x}")
    if not sections or entry != sections[0][0]:
        said.append(f"entry {entry:#x} is not the first instruction of the image")
    memory, _, maker = maker_loads(image)
    said += maker
    if memory and max(memory) >= STACK and all(LOW <= a for a, _, _ in sections):
        said.append(f"the maker's loading would write up to {max(memory):#x}, into the guard's stack ({STACK:#x} and above)")
    if mark_at is not None:
        word = word_at(sections, mark_at)
        if word != mark:
            said.append(f"mark: the word at {mark_at:#x} says {'nothing' if word is None else hex(word)}, not {mark:#x}")
    if charge_at is not None:
        word = word_at(sections, charge_at)
        if word is None or word >> 8 & 0xFF != ord("Y") or word >> 24 != 0xB0:
            said.append(f"no loader where the mover looks for it ({charge_at:#x}): it would wait there for the watchdog")
    for name in ("fx3-sdk", "cyfx3", "cyu3", "leap-fw"):
        if name in map_text.lower():
            said.append(f"the map names {name}: code that is not ours")
    if includers is not None and sorted(includers) != ["garde.c"]:
        said.append(f"ecrit.h, the only write code, is included by {sorted(includers)}: by garde.c alone, it must be")
    if listing is not None:
        said += zone_problems(listing, zone, leave, reading)
    return said


def same_but_mark(one, other, mark_at):
    """Two images that must differ by the word saying where the guard writes, and the checksum that follows from it."""
    try:
        sections = parse(one)[0]
        parse(other)
    except ValueError as wrong:
        return [str(wrong)]
    if len(one) != len(other):
        return [f"not the same length: {len(one)} and {len(other)}"]
    allowed = set(range(len(one) - 4, len(one)))
    for start, data, offset in sections:
        if start <= mark_at and mark_at + 4 <= start + len(data):
            allowed |= set(range(offset + mark_at - start, offset + mark_at - start + 4))
    apart = [i for i in range(len(one)) if one[i] != other[i] and i not in allowed]
    return [f"{len(apart)} bytes apart outside the mark's word and the checksum, the first at offset {apart[0]:#x}"] if apart else []


def main():
    arguments, mark, twin, flash, erased = sys.argv[1:], SLOT, None, None, 0x080000
    reading, bare = "--reading" in arguments, "--no-loader" in arguments
    for word in ("--reading", "--no-loader"):
        if word in arguments:
            arguments.remove(word)
    if "--flash" in arguments:
        at = arguments.index("--flash")
        flash = pathlib.Path(arguments[at + 1]).read_bytes()
        del arguments[at:at + 2]
    if "--erased-to" in arguments:
        at = arguments.index("--erased-to")
        erased = int(arguments[at + 1], 0)
        del arguments[at:at + 2]
    if "--mark" in arguments:
        at = arguments.index("--mark")
        mark = int(arguments[at + 1], 0)
        del arguments[at:at + 2]
    if "--same-but-mark" in arguments:
        at = arguments.index("--same-but-mark")
        twin = pathlib.Path(arguments[at + 1])
        del arguments[at:at + 2]
    if len(arguments) != 3:
        sys.exit(__doc__)
    image, elf, map_text = pathlib.Path(arguments[0]).read_bytes(), arguments[1], pathlib.Path(arguments[2]).read_text(errors="replace")
    tools = os.environ.get("ARM_GCC", "arm-none-eabi-")       # prefix of the compiler, as in compile.sh
    if "/" in tools or "\\" in tools:
        tools = str(pathlib.Path(tools).resolve())            # relative to where we are run
    listing = subprocess.run([tools + "objdump", "-d", elf], capture_output=True, text=True, check=True).stdout
    names = {}
    for line in subprocess.run([tools + "nm", elf], capture_output=True, text=True, check=True).stdout.splitlines():
        address, _, name = line.split()
        names[name] = int(address, 16)
    missing = [name for name in ("_start", "_garde_end", "passeur", "mark_at", "charge") if name not in names]
    if missing:
        sys.exit(f"the program has no {', '.join(missing)}")
    includers = sorted(f.name for f in HERE.iterdir() if f.suffix in (".c", ".h", ".S") and f.name != "ecrit.h"
                       and re.search(r'#\s*include\s+"ecrit\.h"', f.read_text(errors="replace")))
    zone = (names["_start"], names["_garde_end"])
    said = problems(image, listing, zone, names["passeur"], names["mark_at"], mark, map_text, includers, reading,
                    None if bare else names["charge"])
    sys.path.insert(0, str(HERE))        # elf2img.py is next to us
    import elf2img
    if elf2img.convert(pathlib.Path(elf).read_bytes()) != image:
        said.append(f"the image is not the one made from {elf}, whose listing was read")
    if flash is not None:
        said += cut_problems(image, flash, erased)
    if twin:
        said += same_but_mark(image, twin.read_bytes(), names["mark_at"])
    if said:
        print(f"{arguments[0]}: NOT fit to be written")
        for line in said:
            print("  -", line)
        sys.exit(1)
    trial = ("TRIAL, never for the slot: " + ("reads only" if reading else "carries no loader" if bare else f"writes at {mark:#x}")
             if reading or bare or mark != SLOT else "")
    print(f"{arguments[0]}: {trial or 'sound'}. {len(image)} bytes, critical zone of {len(instructions(listing, zone))} instructions "
          f"({zone[0]:#x}..{zone[1]:#x}), " + ("" if trial else f"writes 0x41 at {mark:#x} only, ")
          + (f"a cut write always refused by the maker if the slot is erased to {erased:#x}, " if flash is not None else "cut writes not replayed (no --flash), ")
          + f"sha256 {hashlib.sha256(image).hexdigest()}")


if __name__ == "__main__":
    main()
