/* Third trial: the Leap's flash and the maker's boot code, read for the PC. Nothing is written anywhere but in memory.
 * Lives as long as the PC talks to it; silent for HOW_FAR seconds, it goes back to the loader.
 *   0xBA, read: the flash's identity (4 bytes).
 *   0xBB, read: bytes of the flash; value: where, length: 4096 at most.
 *   0xA0, read: also the maker's boot code and what it left, 0x40078000 to 0x4007FFFF. */
#include "usb2.h"
#include "puce.h"
#include "memoire.h"

const uint16_t kProduct = 0x0B01;
const char kName[] = "Leap memory trial";
static uint64_t heard;

enum { ASK_IDENTITY = 0xBA, ASK_FLASH = 0xBB, FLASH_SIZE = 0x400000 };

void meanwhile(void) { }

int memory_allowed(uint32_t address, uint32_t length, int reading)
{
    if (address & 3u)
        return 0;
    if (reading && address >= 0x40078000u && address < 0x40080000u)
        return length <= 0x40080000u - address;
    if (address >= (reading ? 0x40060000u : 0x40068000u) && address < 0x40070000u)
        return length <= 0x40070000u - address;
    return 0;
}

int own_request(const Ask *ask, uint32_t value)
{
    uint32_t identity;
    heard = ticks64();
    if (!(ask->type & 0x80))
        return 0;
    if (ask->request == ASK_IDENTITY) {
        identity = flash_identity();
        return answer(&identity, sizeof identity, ask->length);
    }
    if (ask->request == ASK_FLASH) {
        if (!ask->length || ask->length > SCRATCH_SIZE || value >= FLASH_SIZE || ask->length > FLASH_SIZE - value)
            return 0;
        flash_bytes(value, SCRATCH, ask->length);
        return answer(SCRATCH, ask->length, ask->length);
    }
    return 0;
}

int main(void)
{
    const uint32_t patience = HOW_FAR;
    uint64_t fed = 0;
    journal_begin();
    chip_begin();
    JOURNAL->step = 1;
    watchdog_arm(10000);
    flash_begin();
    usb_begin();
    JOURNAL->step = 2;
    heard = ticks64();
    for (;;) {
        uint64_t now;
        usb_poll();
        now = ticks64();                           /* after listening: a request just heard is never in the future */
        if (now - fed > TICKS_PER_S) {
            watchdog_feed();
            fed = now;
        }
        if (jump_wanted) {
            flash_end();
            wait_us(10000);
            usb_end();
            go(jump_wanted);
        }
        if (now - heard > (uint64_t)patience * TICKS_PER_S) {
            JOURNAL->step = 3;
            flash_end();
            usb_end();
            back_to_loader();
        }
    }
}
