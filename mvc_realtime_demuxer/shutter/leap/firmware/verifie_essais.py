"""Trials of verifie.py, on images made here. No Leap.   python -I verifie_essais.py"""
import os
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verifie
from verifie import cut_problems, maker_loads, problems, same_but_mark

failed = 0


def check(right, what):
    global failed
    print("PASS" if right else "FAIL", what)
    failed += not right


def image_of(sections, entry, checksum=None):
    out, total = bytearray(b"CY\x1c\xb0"), 0
    for address, data in sections:
        out += struct.pack("<II", len(data) // 4, address) + data
        total += sum(struct.unpack(f"<{len(data) // 4}I", data))
    return bytes(out + struct.pack("<III", 0, entry, (total if checksum is None else checksum) & 0xFFFFFFFF))


def pattern(n, seed=1):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


def listing_of(lines):
    return "".join(f"{address:8x}:\t{0xe1a00000:08x} \t{text}\n" for address, text in lines)


BASE = 0x40003000
MARK_AT = BASE + 0x200                              # where the trial images keep the word that says where the mark is
body = bytearray(pattern(1000))
body[0x200:0x204] = struct.pack("<I", 0x010000)
good = image_of([(BASE, bytes(body))], BASE)
ZONE = (BASE, BASE + 0x300)
LEAVE = BASE + 0x300
CALL = f"bl\t{BASE + 0x10:x} <guard>"
OUT = [(BASE, CALL), (BASE + 4, f"b\t{LEAVE:x} <passeur>")]                       # the entry: the guard, then the one way out
WRITE = [(BASE + 0x40, "mov\tr0, #6"), (BASE + 0x44, CALL), (BASE + 0x48, "mov\tr0, #2"), (BASE + 0x4C, CALL),
         (BASE + 0x50, "mov\tr0, #65\t@ 0x41"), (BASE + 0x54, CALL)]             # as the compiler lays the one write
plain = [(BASE + 8 + 4 * i, "mov\tr0, r0") for i in range(10)] + WRITE
fine = listing_of(OUT + plain + [(BASE + 0xA4, "bx\tlr"), (BASE + 0xB0, "bxcc\tlr"),
                                 (BASE + 0xB4, "popcc\t{r4, r5, r6, pc}"), (BASE + 0xB8, f"bne\t{BASE + 0x20:x} <guard+0x10>"),
                                 (BASE + 0xA8, ".word\t0x4007f000")])

check(problems(good) == [], "a sound image has no problem")
check(problems(good, listing=fine, zone=ZONE, leave=LEAVE, mark_at=MARK_AT, map_text="garde.o\npasseur.o\n", includers=["garde.c"]) == [],
      "nor with its listing, its map and who includes the writer")

check(any("0x40068000" in p for p in problems(image_of([(0x40068000, pattern(512))], 0x40068000))), "a section where the loader lives is refused")
check(any("0x40078000" in p for p in problems(image_of([(0x40077F00, pattern(512))], 0x40077F00))), "a section over the maker's boot code is refused")
check(any("checksum" in p for p in problems(image_of([(BASE, bytes(body))], BASE, checksum=5))), "a wrong checksum is refused")
check(any("16384" in p for p in problems(image_of([(BASE, pattern(20000))], BASE))), "an image of 16 KB or more is refused")
check(any("'Y'" in p for p in problems(b"CX" + good[2:])), "a header that is not ours is refused")
check(any("entry" in p for p in problems(image_of([(BASE, bytes(body))], BASE + 0x1000))), "an entry outside the image is refused")
check(any("entry" in p for p in problems(image_of([(BASE, bytes(body))], BASE + 8))), "an entry that is not the first instruction is refused")

wrong_mark = bytearray(body)
wrong_mark[0x200:0x204] = struct.pack("<I", 0x080000)
check(any("mark" in p for p in problems(image_of([(BASE, bytes(wrong_mark))], BASE), mark_at=MARK_AT)), "the maker's own mark as a target is refused")
check(problems(image_of([(BASE, bytes(wrong_mark))], BASE), mark_at=MARK_AT, mark=0x080000) == [], "unless it is the one asked for (trial builds)")

check(any("cyfx3" in p for p in problems(good, map_text="x\n c:/tiers/fx3-sdk/lib/cyfx3_boot.a(usb.o)\n")), "Cypress's library in the map is refused")
check(any("ecrit.h" in p for p in problems(good, includers=["garde.c", "chargeur.c"])), "the writer included anywhere but in the guard is refused")
check(any("ecrit.h" in p for p in problems(good, includers=[])), "and a guard that does not include it too")

away = listing_of(OUT + plain + [(BASE + 0xA0, "bl\t40068010 <usb_begin>")])
check(any("branch" in p and "0x40068010" in p for p in problems(good, listing=away, zone=ZONE, leave=LEAVE)), "a call out of the critical zone is refused")
none = listing_of(plain)
check(any("leave" in p for p in problems(good, listing=none, zone=ZONE, leave=LEAVE)), "a zone that never goes to the mover is refused")
twice = listing_of(OUT + plain + [(BASE + 0xAC, f"bne\t{LEAVE:x} <passeur>")])
check(any("leave" in p for p in problems(good, listing=twice, zone=ZONE, leave=LEAVE)), "two ways out are refused")
through = listing_of(OUT + plain + [(BASE + 0xA0, "bx\tr3")])
check(any("branch" in p for p in problems(good, listing=through, zone=ZONE, leave=LEAVE)), "a jump through a register is refused")
filler = [(BASE + 0x58 + 4 * (i % 160), "mov\tr1, r1") for i in range(181)]
long = listing_of(OUT + plain + filler + [(LEAVE + 4 * i, "mov\tr0, r0") for i in range(100)])
check(len(verifie.instructions(long, ZONE)) == 199 and problems(good, listing=long, zone=ZONE, leave=LEAVE) == [],
      "199 instructions pass, whatever follows the zone")
longer = listing_of(OUT + plain + filler + [(BASE + 0x2F8, ".word\t0x00000000"), (BASE + 0x2FC, "mov\tr1, r1")])
check(any("200" in p for p in problems(good, listing=longer, zone=ZONE, leave=LEAVE)), "200 instructions or more are refused, data words not counted")

# the review of 2026-12-20: what a bad image could pass with
silent = listing_of(OUT + [(BASE + 8 + 4 * i, "mov\tr0, r0") for i in range(10)])
check(any("write" in p for p in problems(good, listing=silent, zone=ZONE, leave=LEAVE)), "a guard that never writes the mark is refused")
check(problems(good, listing=silent, zone=ZONE, leave=LEAVE, reading=True) == [], "unless it is the trial that only reads")
check(any("write" in p for p in problems(good, listing=fine, zone=ZONE, leave=LEAVE, reading=True)), "and that one may not write")
other_byte = listing_of(OUT + [(a, t.replace("#65\t@ 0x41", "#67\t@ 0x43")) for a, t in plain])
check(any("write" in p for p in problems(good, listing=other_byte, zone=ZONE, leave=LEAVE)), "a guard that writes another byte than 0x41 is refused")
skipped = listing_of([(BASE, "mov\tr0, r0"), (BASE + 4, f"b\t{LEAVE:x} <passeur>")] + plain)
check(any("guard" in p for p in problems(good, listing=skipped, zone=ZONE, leave=LEAVE)), "a way out that does not follow the call of the guard is refused")
check(any("loader" in p for p in problems(good, charge_at=BASE + 0x100)), "an image that carries no loader where the mover looks is refused")
carried = bytearray(body)
carried[0x100:0x104] = b"CY\x1c\xb0"
check(problems(image_of([(BASE, bytes(carried))], BASE), charge_at=BASE + 0x100) == [], "one that carries it passes")
check(any("even" in p for p in problems(image_of([(BASE, pattern(1004))], BASE))), "an odd number of words is refused (a cut write would be walked badly)")

# a write cut after any page: the maker walks on through the erased slot into its own; it must refuse, and write nowhere odd
MAKERS = 0x080000
theirs = image_of([(0x40010000, struct.pack("<I", 0xE59F0070) + pattern(1020, 4))], 0x40010000)
flash = bytearray(b"\xff" * 0x100000)
flash[MAKERS:MAKERS + len(theirs)] = b"A" + theirs[1:]
check(cut_problems(good, bytes(flash)) == [], "a write cut after any page: refused by the maker, its own firmware loaded where it lives")
odd = image_of([(BASE, pattern(1004))], BASE)
check(any("0xe59f0070" in p for p in cut_problems(odd, bytes(flash))), "the same with an odd number of words: the maker would write at a wild address")
left = bytearray(flash)
left[0x010000 + 0x804:0x010000 + 0x80C] = struct.pack("<2I", 0x100, 0xE0001000)     # what an older image left, not erased
check(cut_problems(good, bytes(left)) == [] and any("0xe0001000" in p for p in cut_problems(good, bytes(left), erased=0x010800)),
      "what an older image left behind is walked too, when the erasing stops short of it")

# the maker's own way of loading (fabricant.md): 256 bytes at a time, always 256
memory, entry, said = maker_loads(good)
check(entry == BASE and not said and bytes(memory[BASE + i] for i in range(1000)) == bytes(body), "the maker's loading replayed: every byte at its place")
check(max(memory) < BASE + 1000 + 256, "and no more than 255 bytes written past the end")
short = image_of([(BASE, pattern(244)), (BASE + 0x400, pattern(4, 9))], BASE)       # 4 bytes kept at file offset 264: 4 - 8 < 0
check(any("maker" in p for p in problems(short)), "a short section the maker would misread is refused")
backwards = image_of([(BASE + 0x100, pattern(600, 3)), (BASE, pattern(0x100, 5))], BASE)   # the second overruns onto the first
check(any("maker" in p for p in problems(backwards)), "a section the maker's overrun would spoil is refused")

other = bytearray(body)
other[0x200:0x204] = struct.pack("<I", 0x03FFFF)
trial = image_of([(BASE, bytes(other))], BASE)
check(same_but_mark(good, trial, MARK_AT) == [], "the trial image: same but the mark's place and the checksum")
other[0x10] ^= 1
check(same_but_mark(good, image_of([(BASE, bytes(other))], BASE), MARK_AT) != [], "one more byte apart is seen")

# what really starts on this Leap must pass the replay: the image written to its free slot, and its maker's own firmware
BUILD = pathlib.Path(os.environ.get("LEAP_OUT", HERE / "build"))      # where compile.sh put its outputs
backup = pathlib.Path(os.environ["LEAP_FLASH_BACKUP"]) if os.environ.get("LEAP_FLASH_BACKUP") else None   # optional, a Leap's flash backup
ours = pathlib.Path(os.environ["LEAP_START_IMG"]) if os.environ.get("LEAP_START_IMG") else BUILD.parent / "fw" / "leap_slot0.img"   # optional: what the Leap starts today
if ours.exists():
    memory, entry, said = maker_loads(ours.read_bytes())
    check(entry is not None and not said, "the image this Leap starts today passes the replay")
else:
    print("SKIP no", ours)
if backup is not None and backup.exists():
    flash = backup.read_bytes()
    memory, entry, said = maker_loads(flash[0x080000:0x0F0000], base=0x080000)
    check(entry is not None and not said, "its maker's own firmware, from the backup, passes the replay")
    memory, entry, said = maker_loads(flash[0x010000:0x080000])
    check(entry is not None and not said, "and what is in its free slot")
    free = BUILD / "leap_slot0-libre.img"
    if free.exists():
        check(cut_problems(free.read_bytes(), flash) == [], "our image, cut after any page over this Leap's flash: always refused, nothing odd")
    if ours.exists():
        check(cut_problems(ours.read_bytes(), flash) != [], "(the image this Leap starts today does not have that)")
else:
    print("SKIP no LEAP_FLASH_BACKUP")

# the image must be the one made from the program whose listing is read
if (BUILD / "preparation.elf").exists():
    def said_of(image):
        return subprocess.run([sys.executable, "-I", str(HERE / "verifie.py"), str(image), str(BUILD / "preparation.elf"),
                               str(BUILD / "preparation.map")], capture_output=True, text=True)
    done = said_of(BUILD / "leap_slot0-libre.img")
    check(done.returncode == 0 and "sound" in done.stdout and "TRIAL" not in done.stdout, "the image built here is sound, and not called a trial")
    stale = bytearray((BUILD / "leap_slot0-libre.img").read_bytes())
    stale[0x1000] ^= 4                                # one bit of the loader it carries, the checksum put right
    stale[-4:] = struct.pack("<I", (struct.unpack("<I", stale[-4:])[0] + (4 if stale[0x1000] & 4 else -4)) & 0xFFFFFFFF)
    (BUILD / "stale.img").write_bytes(stale)
    done = said_of(BUILD / "stale.img")
    (BUILD / "stale.img").unlink()
    check(done.returncode == 1 and "not the one made from" in done.stdout, "an image that is not the one made from the program is refused")
else:
    print("SKIP no build/libre/preparation.elf")

print(failed, "failed")
sys.exit(failed)
