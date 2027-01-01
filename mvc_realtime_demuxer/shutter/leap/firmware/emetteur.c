/* The Leap Motion as the glasses' emitter: its three infrared LEDs send the code of Sony's 3D glasses, on a beat the PC
 * sets. Runs from memory only (f182:0b01); unplugged, the Leap is itself again.
 *
 * The LEDs are behind an AND gate: a pin of this chip, and the image sensor's LED_OUT, high while it exposes. The sensor
 * has its LED_OUT inverted, then is put in snapshot mode, where it waits for a trigger that never comes: the gate stays
 * open, and the pin alone decides.
 *
 * Our first emitter, without any Cypress code this time: same requests, same answers. No interrupt: the
 * main loop asks the USB side, and the orders keep leaving while a transfer is waited for. */
#include "usb2.h"
#include "puce.h"
#include "capteurs.h"
#include "rythme.h"

const uint16_t kProduct = 0x0B01;
const char kName[] = "Leap glasses emitter";

enum { ASK_STATE = 0xB0, ASK_BEAT = 0xB1, ASK_SENSOR_WRITE = 0xB2, ASK_SENSOR_READ = 0xB3, ASK_LAMP = 0xB4, ASK_PADS = 0xB5, ASK_BUS = 0xB6, ASK_TRAIN = 0xB7 };

typedef struct {
    uint64_t now;                                  /* ticks, read as the request came in */
    uint32_t ticks_per_s, sent, skipped, worst_late, on, sensor_errors, version;
    uint32_t free_of_cypress;
} State;
typedef struct { uint64_t anchor, beat; uint32_t dark, leds; } Beat;   /* leds: bits 0 to 2, 0 = off; bits 8 to 11:
                                                                          orders left out, to try the glasses */
typedef struct { uint16_t width_us, gap_us, count, period_us; } Train;   /* trials: the same flashes over and over */

static State state;
static Beat wanted;
static volatile uint8_t wanted_fresh;
static Rhythm rhythm;
static uint32_t leds;
static volatile uint32_t lamp;                     /* trials: LEDs held on, lit only while a sensor exposes */
static volatile uint64_t lamp_since, news;
static uint32_t left_out;
static Train train;
static volatile uint64_t train_since;
static uint8_t open_gate = 3;                      /* bit 0, 1: that sensor's LED_OUT is inverted */

static void dark(void)
{
    PIN(20) = PIN_OUT;
    PIN(21) = PIN_OUT;
    PIN(25) = PIN_OUT;
}

static void send(uint32_t start, uint32_t order)   /* half a millisecond at most */
{
    const uint32_t a = PIN_OUT | (leds & 1u), b = PIN_OUT | (leds >> 1 & 1u), c = PIN_OUT | (leds >> 2 & 1u);
    uint32_t flash;
    for (flash = 0; flash < FLASHES; flash++) {
        const uint32_t on = start + TICKS(flash_us(order, flash)), off = on + TICKS(20u);
        while ((int32_t)(ticks32() - on) < 0)
            ;
        PIN(20) = a;
        PIN(21) = b;
        PIN(25) = c;
        while ((int32_t)(ticks32() - off) < 0)
            ;
        dark();
    }
}

static void beat_step(uint64_t now)                /* sends the order that is due, if one is */
{
    const uint64_t due = rhythm_due(&rhythm);
    uint64_t at;
    uint32_t late;
    if (due > now + TICKS(60u))
        return;
    at = ticks64();
    late = at > due ? (uint32_t)(at - due) : 0;
    if (late > state.worst_late)
        state.worst_late = late;
    if (late > TICKS(15u)) {
        state.skipped++;                           /* the glasses keep their beat without one order */
    } else {
        if (!(left_out >> rhythm.next & 1u))
            send(late ? (uint32_t)at : (uint32_t)due, rhythm.next);
        state.sent++;
    }
    rhythm_step(&rhythm);
}

void meanwhile(void)                               /* while the PC takes or gives its bytes */
{
    if (leds)
        beat_step(ticks64());
}

static void make_room(void)                        /* talking to a sensor takes 0.4 ms: not just before an order */
{
    while (leds && rhythm_due(&rhythm) < ticks64() + TICKS(700u))
        beat_step(ticks64());
}

/* which: 0 both (writes only), 1 the first sensor, 2 the second. Pin 17 moves the first one to another address. */
static int sensor_write(uint32_t which, uint8_t reg, uint16_t value)
{
    int done;
    if (which)
        PIN(17) = PIN_OUT | 1u;
    make_room();
    done = sensor_put(which == 1 ? 0x98 : 0x90, reg, value);
    PIN(17) = PIN_OUT;
    if (!done) {
        state.sensor_errors++;
        return 0;
    }
    if (reg == 0x1B) {
        const uint8_t whose = which == 0 ? 3 : (uint8_t)which;
        open_gate = (uint8_t)((open_gate & ~whose) | ((value & 2u) ? whose : 0));
    }
    return 1;
}

static int sensor_read(uint32_t which, uint8_t reg, uint8_t out[2])
{
    int done;
    if (which)
        PIN(17) = PIN_OUT | 1u;
    make_room();
    done = sensor_get(which == 1 ? 0x98 : 0x90, reg, out);
    PIN(17) = PIN_OUT;
    if (done)
        return 1;
    state.sensor_errors++;
    return 0;
}

int memory_allowed(uint32_t address, uint32_t length, int reading)   /* only where the loader goes back; the journal too, read */
{
    const uint32_t low = reading ? (uint32_t)JOURNAL : 0x40068000u;
    return !(address & 3u) && address >= low && address < 0x40070000u && length <= 0x40070000u - address;
}

int own_request(const Ask *ask, uint32_t value)
{
    const int reading = (ask->type & 0x80) != 0;
    const uint32_t length = ask->length;
    const uint64_t now = ticks64();
    uint8_t pair[2];

    switch (ask->request) {
    case ASK_STATE:
        if (!reading)
            return 0;
        state.now = now;
        answer(&state, sizeof state, length);
        return 1;
    case ASK_BEAT: {
        Beat heard;
        if (reading || length != sizeof heard)
            return 0;
        if (!receive(&heard, sizeof heard))
            return 1;
        /* 40 to 120 beats a second, a dark of at most a quarter of it: anything else would burn or blind */
        if (heard.leds && ((heard.beat >> 32) < TICKS_PER_S / 120u || (heard.beat >> 32) > TICKS_PER_S / 40u ||
                           heard.dark < TICKS(700u) || heard.dark > (uint32_t)(heard.beat >> 34)))
            heard.leds = 0;
        wanted = heard;
        wanted_fresh = 1;
        news = now;
        return 1;
    }
    case ASK_SENSOR_WRITE:                         /* trials; value: register, which sensor << 8, data << 16 */
        if (reading || length || (value >> 8 & 0xFFu) > 2)
            return 0;
        if ((value & 0xFFu) == 0x1B && (value >> 17 & 1u)) {
            lamp = 0;                              /* never a gate held open and LEDs held on together */
            if (!leds)
                dark();
        }
        if (!sensor_write(value >> 8 & 0xFFu, (uint8_t)value, (uint16_t)(value >> 16)))
            return 0;
        acknowledge();
        return 1;
    case ASK_SENSOR_READ:
        if (!reading || (value >> 8 & 0xFFu) > 2 || !sensor_read(value >> 8 & 0xFFu, (uint8_t)value, pair))
            return 0;
        answer(pair, 2, length);
        return 1;
    case ASK_PADS: {                               /* the real level of pins 17 to 25, whatever we asked of them */
        uint32_t pads[2] = { 0, 0 }, n;
        if (!reading)
            return 0;
        for (n = 17; n <= 25; n++) {
            const uint32_t set = PIN(n) & (PIN_OUT | 1u);
            PIN(n) = set | PIN_HEARD;
            wait_us(2);
            pads[0] |= (PIN(n) >> 1 & 1u) << n;
            pads[1] |= (set & 1u) << n;
            PIN(n) = set;
        }
        answer(pads, sizeof pads, length);
        return 1;
    }
    case ASK_BUS: {                                /* does anything answer at this address of the sensors' bus? */
        if (!reading || value > 0x7Fu)
            return 0;
        make_room();
        pair[0] = (uint8_t)sensor_there((uint8_t)(value << 1), pair + 1);
        answer(pair, 1, length);
        return 1;
    }
    case ASK_TRAIN: {                              /* never lit more than a quarter of the time, nor more than 10 s */
        Train asked_for;
        if (reading || length != sizeof asked_for || leds || !receive(&asked_for, sizeof asked_for))
            return 0;
        if (asked_for.count && (asked_for.period_us < 100 || asked_for.period_us > 20000 || asked_for.count > 20 ||
                                4u * asked_for.count * asked_for.width_us > asked_for.period_us ||
                                asked_for.count * (uint32_t)(asked_for.width_us + asked_for.gap_us) > asked_for.period_us))
            asked_for.count = 0;
        train = asked_for;
        train_since = now;
        return 1;
    }
    case ASK_LAMP:
        if (reading || length || value > 7 || leds || (value && open_gate))
            return 0;
        lamp = value;
        lamp_since = now;
        PIN(20) = PIN_OUT | (value & 1u);
        PIN(21) = PIN_OUT | (value >> 1 & 1u);
        PIN(25) = PIN_OUT | (value >> 2 & 1u);
        acknowledge();
        return 1;
    }
    return 0;
}

static void board_begin(void)
{
    static const uint8_t low[] = { 17, 18, 20, 21, 22, 25 }, high[] = { 19, 23, 24 };
    uint32_t i;

    for (i = 0; i < sizeof low; i++)
        pin_take(low[i], PIN_OUT);
    for (i = 0; i < sizeof high; i++)
        pin_take(high[i], PIN_OUT | 1u);
    sensors_begin();
    wait_us(3000);
    PIN(22) = PIN_OUT | 1u;                        /* sensors out of reset */
    wait_us(3000);
    /* The order matters: LED_OUT only takes its new polarity while pictures run. Inverted first, with the shortest
     * exposure, a few pictures later put to wait: the gate then stays open for good. */
    sensor_write(0, 0xAF, 0x0000);                 /* no automatic exposure */
    sensor_write(0, 0x0B, 0x0001);                 /* one row */
    sensor_write(0, 0x1B, 0x0002);                 /* LED_OUT inverted: high while it does not expose */
    wait_us(60000);
    wait_us(60000);                      /* seven pictures at 60 a second */
    sensor_write(0, 0x07, 0x0398);                 /* snapshot: waits for a trigger nobody gives */
    PIN(23) = PIN_OUT;                             /* status light green */
}

int main(void)
{
    uint64_t fed = 0;
    journal_begin();
    chip_begin();
    watchdog_arm(30000);
    board_begin();
    state.ticks_per_s = TICKS_PER_S;
    state.version = 8;
    state.free_of_cypress = 1;
    usb_begin();

    for (;;) {
        uint64_t now;
        usb_poll();
        now = ticks64();
        if (now - fed > TICKS_PER_S && (!leds || rhythm_due(&rhythm) > now + TICKS(200u))) {
            watchdog_feed();
            fed = now;
        }
        if (jump_wanted) {
            dark();
            wait_us(10000);                        /* the PC sees the end of its request */
            usb_end();
            go(jump_wanted);
        }
        if (wanted_fresh) {
            const Beat heard = wanted;
            wanted_fresh = 0;
            leds = heard.leds & 7u;
            left_out = heard.leds >> 8 & 15u;
            train.count = 0;
            if (leds && !rhythm_set(&rhythm, heard.anchor, heard.beat, heard.dark, now, TICKS(10u)))
                leds = 0;
            state.on = leds;
            lamp = 0;
            dark();
        }
        if (leds && (int64_t)(now - news) > 5ll * TICKS_PER_S) {   /* the PC has gone: so does the light. Signed: a
                                                                    request may have come in after `now` was read */
            leds = state.on = 0;
            dark();
        }
        if (lamp && (int64_t)(now - lamp_since) > 5ll * TICKS_PER_S) {
            lamp = 0;
            dark();
        }
        if (!leds && train.count) {
            uint32_t n, start;
            if ((int64_t)(now - train_since) > 10ll * TICKS_PER_S) {
                train.count = 0;
                continue;
            }
            start = ticks32() + TICKS(2u);
            for (n = 0; n < train.count; n++) {
                const uint32_t on = start + TICKS(n * (uint32_t)(train.width_us + train.gap_us)), off = on + TICKS((uint32_t)train.width_us);
                while ((int32_t)(ticks32() - on) < 0)
                    ;
                PIN(20) = PIN_OUT | 1u;
                PIN(21) = PIN_OUT | 1u;
                PIN(25) = PIN_OUT | 1u;
                while ((int32_t)(ticks32() - off) < 0)
                    ;
                dark();
            }
            while ((int32_t)(ticks32() - (start + TICKS((uint32_t)train.period_us) - TICKS(2u))) < 0)
                ;
            continue;
        }
        if (!leds)
            continue;
        beat_step(now);
    }
}
