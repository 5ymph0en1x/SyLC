# Leap Motion firmware sources

Sources of the two programs SyPlay3D puts on a Leap Motion Controller: the preparation image `leap_slot0-libre.img`
(guard, mover and loader) and the shutter-glasses emitter.
They use no code from Cypress or from the Leap's maker. Register names come from
[fx3lafw](https://github.com/zeldin/fx3lafw) (MIT, `tiers/fx3lafw/LICENSE.md`); the rest was measured on a real device.

## Build

Needs the Arm GNU Toolchain (`arm-none-eabi-gcc`), bash and Python 3.

    ARM_GCC=/path/to/bin/arm-none-eabi- bash compile.sh chargeur preparation emetteur
    python -I verifie_essais.py

`ARM_GCC` is the compiler's prefix (default: `arm-none-eabi-` on the PATH). Outputs go to `build/` (or `LEAP_OUT`).
`LEAP_FLASH_BACKUP` (optional) is a backup of a Leap's flash; `compile.sh` then also replays the write cut after any page.

## What was checked

`leap_slot0-libre.img` (8 776 bytes, SHA-256 `dd49f30aa34a68f1c3915fbd9148f62fd5d6581ba412984438561fd62e8c1cf8`)
is reproduced byte for byte with Arm GNU Toolchain 14.2.Rel1 (`arm-none-eabi-gcc` 14.2.1 20241119).

The emitter shipped as `emitter.img` (12 944 bytes, SHA-256 `1e1c7224746fbb6b52ac81df7fcf4736b5b199d6333952dc2264c9ef0939c906`)
is reproduced byte for byte the same way.

`compile.sh` and `verifie.py` refuse an image whose guard does not pass the checks listed in `verifie.py`.
The original hardware experiments are omitted from SyLC. These build and verification scripts run offline.
