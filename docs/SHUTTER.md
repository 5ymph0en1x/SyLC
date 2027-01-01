# Shutter glasses on a fast screen

If you use HDMI frame packing on a projector, leave the Leap in its drawer.
This is the other way of watching a film with Sony infrared glasses. A fast
screen shows one eye at a time and the Leap tells the glasses which eye to open.

## The first evening

1. Use a display running at 240 Hz or more. Plug in just one 2013 Leap Motion
   Controller with firmware 1.7.0. Close the Leap tracking software. Aim the
   Leap at the glasses and keep other infrared emitters out of the way.
2. Open a film. Hold **Ctrl** as you open the list of 3D outputs and choose
   **Shutter glasses**. SyLC offers to prepare a compatible Leap if it needs it.
   You can also choose **Prepare Leap Motion…** in the picture format menu
   while this output is active.
3. Read the warning. **Cancel** leaves the Leap alone and the film plays flat.
   If you agree, tick the first box and press **Prepare**. Keep the computer
   on and the Leap plugged in until preparation finishes. SyLC pauses a playing
   film for this step and resumes it afterwards.
4. Wait for **Glasses in sync**. If the timing needs adjusting, use
   **Glasses calibration** in the picture format menu.

**Preparation permanently erases the spare firmware slot.** SyLC writes an
8,776-byte loader there. The active factory firmware stays in its own slot.
SyLC saves the factory registers on this PC. That backup cannot bring back
the old contents of the spare slot. A startup failure could leave the Leap
unable to boot and require physical repair with an SPI clip. This is an
experimental use tested on one controller, without the maker's endorsement.

## The next evening

The emitter lives in RAM. The loader clears its own startup mark. Once USB
power is lost the Leap normally starts up with its factory firmware again.
If the glasses already work, SyLC leaves the spare slot alone.

The second box, **Automatically prepare this Leap Motion when needed**, is
off by default. It authorizes another write when this particular Leap returns
to factory mode and you use **Shutter glasses** again. The choice takes effect
after a successful preparation. It applies to this loader version and this
Windows account. An agreement made in SyPlay3D alone cannot turn it on.
Choose **Turn off automatic Leap Motion preparation** in the picture format
menu to go back to being asked.

## If preparation stops

SyLC checks the device again before writing. A different controller, two
different readings of the factory registers, an unreadable backup or an
unsupported firmware stops the operation. SyLC and SyPlay3D share a lock,
the register backup and the record of an interrupted write. A failed or
interrupted preparation suspends automatic retries. Check the report before
asking again. Leave the Leap powered while the helper is running.

The records are under `%LOCALAPPDATA%\SyPlay3D\captures\leap\`, one folder
per device. Some earlier installations use `SyPlay 3D` with a space.
Keep `registers.bin` and the consent record private. The last report is
`report.txt`. A refusal before identification may leave no new report.
