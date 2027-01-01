#!/bin/bash
# Builds our programs without any Cypress code. Run bash compile.sh chargeur preparation emetteur here.
# Nothing here talks to the Leap.
set -euo pipefail
# ARM_GCC          prefix of the compiler, e.g. /opt/arm-gnu-toolchain/bin/arm-none-eabi-   (default: arm-none-eabi- on the PATH)
# LEAP_FLASH_BACKUP  a Leap's flash backup, optional: the write of the preparation image is then replayed cut after any page
# LEAP_OUT         where the outputs go (default: build/ next to the sources)
START=$PWD
cd "$(dirname "$0")"
absolute() { local p=$1; case $p in /*|?:*) ;; *) p=$START/$p ;; esac; if command -v cygpath >/dev/null; then cygpath -m "$p"; else echo "$p"; fi; }
BIN=${ARM_GCC:-arm-none-eabi-}; if [[ $BIN == */* ]]; then BIN=$(absolute "$BIN"); fi; export ARM_GCC=$BIN   # verifie.py reads it too
OUT=$(absolute "${LEAP_OUT:-$PWD/build}")   # no spaces in this path, please
mkdir -p "$OUT"
FLAGS="-mcpu=arm926ej-s -marm -O2 -std=gnu11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -ffunction-sections -fdata-sections -fno-stack-protector -I."
declare -A PARTS=([essai1]="puce" [essai2]="puce usb2" [essai3]="puce usb2 memoire" [essai4]="puce" [emetteur]="puce usb2 capteurs" [chargeur]="puce usb2 memoire")
declare -A MORE=([chargeur]="-DSANS_JOURNAL -DBOITE ${LOADER_TRIAL:-}")   # the loader keeps no journal, but its black box
declare -A WHERE=([chargeur]="chargeur.ld")        # and lives above everything it loads
# The image for the Leap's free slot: guard, mover, and the loader built just before. Checked by verifie.py at once.
#   preparation          the one to write: leap_slot0-libre.img
#   preparation-essai    the same but the byte it writes, an unused one (TRIAL_MARK, 0x03FFFF unless told): essai-ecriture.img
#   preparation-lecture  the same wires, reading only: essai-lecture.img
#   preparation-chien    the real guard and mover, no loader: the mover waits for the guard's watchdog: essai-chien.img
# The trials are for the Leap's memory only (repetition.py), never for its slot: verifie.py says so of each.
preparation() {
  local what=$1 more="" trial="" image=$OUT/leap_slot0-libre.img kept=${LEAP_FLASH_BACKUP:+$(absolute "$LEAP_FLASH_BACKUP")} flash="" bare=""
  local flags="-mcpu=arm926ej-s -marm -Os -std=gnu11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -ffunction-sections -fdata-sections -fno-stack-protector -I."
  [[ -f $OUT/chargeur.img ]] || { echo "build chargeur first"; exit 1; }
  if [[ $what == preparation-essai ]]; then
    more="-DMARK_AT=${TRIAL_MARK:-0x03FFFF}u"; image=$OUT/essai-ecriture.img; trial="--mark ${TRIAL_MARK:-0x03FFFF} --same-but-mark $OUT/leap_slot0-libre.img"
  elif [[ $what == preparation-lecture ]]; then
    more="-DLIRE_SEULEMENT"; image=$OUT/essai-lecture.img; trial="--reading"
  elif [[ $what == preparation-chien ]]; then
    bare="-DSANS_CHARGE"; image=$OUT/essai-chien.img; trial="--no-loader"
  fi
  [[ -n $kept && -f $kept ]] && flash="--flash $kept"         # this Leap's memory, when kept: the write cut after any page, replayed
  ${BIN}gcc $flags $more -c garde.c -o $OUT/$what-garde.o
  ${BIN}gcc $flags -c passeur.c -o $OUT/$what-passeur.o
  ${BIN}gcc -mcpu=arm926ej-s -I$OUT $bare -c charge.S -o $OUT/$what-charge.o
  ${BIN}gcc $OUT/$what-garde.o $OUT/$what-passeur.o $OUT/$what-charge.o -mcpu=arm926ej-s -marm -nostartfiles -nostdlib -T preparation.ld -Wl,-Map,$OUT/$what.map -o $OUT/$what.elf
  python -I elf2img.py $OUT/$what.elf $image
  python -I verifie.py $image $OUT/$what.elf $OUT/$what.map $flash $trial
}
for what in "$@"; do
  if [[ $what == preparation* ]]; then preparation $what; continue; fi
  objects=$OUT/depart.o
  ${BIN}gcc -mcpu=arm926ej-s ${MORE[$what]:-} -c depart.S -o $OUT/depart.o
  for part in ${PARTS[$what]} $what; do
    ${BIN}gcc $FLAGS ${MORE[$what]:-} -c $part.c -o $OUT/$what-$part.o; objects+=" $OUT/$what-$part.o"
  done
  ${BIN}gcc $objects -lgcc -mcpu=arm926ej-s -marm -nostartfiles -nostdlib -T ${WHERE[$what]:-libre.ld} -Wl,--gc-sections -Wl,-Map,$OUT/$what.map -o $OUT/$what.elf -lgcc
  python -I elf2img.py $OUT/$what.elf $OUT/$what.img
  if grep -i "fx3-sdk\|cyfx3_boot\|cyu3" $OUT/$what.map; then echo "Cypress code in $what"; exit 1; fi
  ${BIN}size $OUT/$what.elf
done
