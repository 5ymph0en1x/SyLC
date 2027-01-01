/* Second trial: USB alone. Lives as long as the PC talks to it; silent for HOW_FAR seconds, it goes back to the loader. */
#include "usb2.h"
#include "puce.h"

const uint16_t kProduct = 0x0B01;
const char kName[] = "Leap USB trial";
static uint64_t heard;

void meanwhile(void) { }

int memory_allowed(uint32_t address, uint32_t length, int reading)
{
    const uint32_t low = reading ? 0x40060000u : 0x40068000u;
    return !(address & 3u) && address >= low && address < 0x40070000u && length <= 0x40070000u - address;
}

int own_request(const Ask *ask, uint32_t value)
{
    static uint32_t state[10];
    (void)value;
    heard = ticks64();
    if (ask->request != 0xB0 || !(ask->type & 0x80))
        return 0;
    state[0] = (uint32_t)heard;
    state[1] = (uint32_t)(heard >> 32);
    state[2] = TICKS_PER_S;
    state[8] = 7;
    return answer(state, sizeof state, ask->length);
}

int main(void)
{
    const uint32_t patience = HOW_FAR;
    uint64_t fed = 0;
    journal_begin();
    chip_begin();
    JOURNAL->step = 1;
    watchdog_arm(10000);
    usb_begin();
    JOURNAL->step = 2;
    for (;;) {
        const uint64_t now = ticks64();
        usb_poll();
        if (now - fed > TICKS_PER_S) {
            watchdog_feed();
            fed = now;
        }
        if (jump_wanted) {
            wait_us(10000);
            usb_end();
            go(jump_wanted);
        }
        if (now - heard > (uint64_t)patience * TICKS_PER_S) {
            JOURNAL->step = 3;
            JOURNAL->seen[0] = REG(0xE0031408u);
            JOURNAL->seen[1] = REG(0xE003151Cu);
            JOURNAL->seen[2] = REG(0xE0031400u);
            usb_end();
            back_to_loader();
        }
    }
}
