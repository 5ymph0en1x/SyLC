/* The loader, without any Cypress code. It enumerates as f182:0b00, takes another program in memory from the PC and
 * starts it, as the first loader did: same requests, same places. It never writes to the
 * flash and has no code that could: it only reads the mark its guard took off (garde.c), and says so.
 *   0xB8, read: MarkState (garde.h).
 *   0xB9, read: the registers found at its start, before it touched anything (what a cold start from the flash leaves). */
#include "usb2.h"
#include "puce.h"
#include "memoire.h"
#include "plages.h"
#include "garde.h"
#include "tiers/fx3lafw/rdb/uib.h"

const uint16_t kProduct = 0x0B00;
const char kName[] = "Leap loader";
static MarkState state = { 1, NO_GUARD, NO_GUARD, NO_GUARD, MARK_UNREAD };
static uint32_t found[FOUND_WORDS];
static const uint32_t looked_at[FOUND_WORDS] = { FX3_GCTL_CONTROL, FX3_GCTL_WAKEUP_EN, FX3_GCTL_WAKEUP_POLARITY, FX3_GCTL_WAKEUP_EVENT,
    FX3_GCTL_FREEZE, FX3_GCTL_WATCHDOG_CS, FX3_GCTL_IOMATRIX, FX3_GCTL_IOPOWER, FX3_GCTL_PLL_CFG, FX3_GCTL_CPU_CLK_CFG,
    FX3_GCTL_UIB_CORE_CLK, FX3_GCTL_GPIO_FAST_CLK, FX3_GCTL_GPIO_SLOW_CLK, FX3_LPP_POWER, FX3_GPIO_POWER, FX3_UIB_POWER };
static const uint32_t usb_looked_at[8] = { FX3_UIB_POWER, FX3_OTG_CTRL, FX3_DEV_PWR_CS, FX3_PHY_CONF, FX3_PHY_CLK_AND_TEST,
    FX3_GCTL_CONTROL, FX3_GCTL_UIB_CORE_CLK, FX3_DEV_CTRL_INTR };

void meanwhile(void) { }

int memory_allowed(uint32_t address, uint32_t length, int reading)
{
    (void)reading;
    return loader_may(address, length);
}

int own_request(const Ask *ask, uint32_t value)
{
    (void)value;
    if (!(ask->type & 0x80))
        return 0;
    if (ask->request == ASK_FOUND)
        return answer(found, sizeof found, ask->length);
    return ask->request == ASK_MARK && answer(&state, sizeof state, ask->length);
}

int main(void)
{
    uint64_t fed = 0, beat = 0;
    uint32_t who, i, spoken_to = 0, alone = 0;
    const int boxed = GUARD_SAID->says == GUARD_SAYS;      /* started by the guard: the black box is ours to fill */
    uint8_t mark;
    if (boxed) {
        for (i = 0; i < 32; i++)
            BLACK_BOX[i] = 0;
        BLACK_BOX[0] = BOX_SAYS;
        BLACK_BOX[1] = 1;
        BLACK_BOX[5] = GUARD_SAID->did;
    }
    for (i = 0; i < FOUND_WORDS; i++) {
        found[i] = REG(looked_at[i]);
        if (boxed)
            BLACK_BOX[8 + i] = found[i];
    }
    chip_begin();
    watchdog_arm(30000);                           /* hung, or never spoken to: 30 s, then the maker's firmware again */
    if (boxed)
        BLACK_BOX[1] = 2;
    if (GUARD_SAID->says == GUARD_SAYS) {
        state.slot_seen = GUARD_SAID->slot_seen;
        state.did = GUARD_SAID->did;
        state.polls = GUARD_SAID->polls;
        GUARD_SAID->says = 0;                      /* told once: entered again by its own door, it has no guard to tell of */
    }
    flash_begin();
    who = flash_identity();
    if (who != 0 && who != 0xFFFFFFu) {
        flash_bytes(0x010000u, &mark, 1);
        state.mark = mark;
    }
    flash_end();
    if (boxed)
        BLACK_BOX[1] = 3;
    usb_begin();
    if (boxed) {
        for (i = 0; i < 8; i++)
            BLACK_BOX[24 + i] = REG(usb_looked_at[i]);
        BLACK_BOX[1] = 4;
    }
#ifdef ESSAI_MUET                                  /* the trial of a loader the PC never sees */
    REG(FX3_DEV_PWR_CS) |= FX3_DEV_PWR_CS_DISCON;
#endif
    for (;;) {
        uint64_t now;
        if (boxed)
            BLACK_BOX[3] |= REG(FX3_DEV_CTRL_INTR);
        usb_poll();
        now = ticks64();
        if (now - beat > TICKS_PER_S) {
            beat = now;
            if (boxed) {
                BLACK_BOX[2]++;
                BLACK_BOX[4] = (uint32_t)usb_configured();
                BLACK_BOX[6] = REG(FX3_DEV_PWR_CS);
            }
            /* Twenty seconds and the PC has not reached us: of no use to anybody. The chip is restarted, the maker's
             * firmware comes back (our mark is off), and the black box stays for whoever asks. The watchdog would do
             * it at thirty; this does not depend on it. */
            if (!spoken_to && !usb_configured() && ++alone >= 20) {
                if (boxed)
                    BLACK_BOX[1] = 9;
                usb_end();
                REG(FX3_GCTL_CONTROL) &= ~FX3_GCTL_CONTROL_HARD_RESET_N;
                for (;;)
                    ;
            }
        }
        spoken_to |= (uint32_t)usb_configured();   /* a loader the PC never reaches is of no use: it lets the watchdog run */
        if (spoken_to && now - fed > TICKS_PER_S) {
            watchdog_feed();
            fed = now;
        }
        if (jump_wanted) {
            wait_us(10000);                        /* the PC sees the end of its request */
            usb_end();
            watchdog_off();                        /* as the first loader: the program started has its own */
            go(jump_wanted);
        }
    }
}
