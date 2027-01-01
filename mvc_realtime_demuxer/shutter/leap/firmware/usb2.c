#include "usb2.h"
#include "puce.h"
#include "tiers/fx3lafw/rdb/dma.h"
#include "tiers/fx3lafw/rdb/uib.h"

#define ASK_RAM        0xA0u                       /* write or read memory; without data: jump */
#define ASK_WINDOWS    0x4Du                       /* Windows asks here which driver we want */

#define TO_PC          0xE0038000u                 /* the two sockets of endpoint 0 */
#define FROM_PC        0xE0048000u
#define NOWHERE        0x3Fu                       /* the processor's side of a transfer */
#define PATIENCE_US    500000u

#define WATCHED        (FX3_DEV_CTRL_INTR_SUDAV | FX3_DEV_CTRL_INTR_URESET | FX3_DEV_CTRL_INTR_HSGRANT | \
                        FX3_DEV_CTRL_INTR_SUSP | FX3_DEV_CTRL_INTR_URESUME | FX3_DEV_CTRL_INTR_STATUS_STAGE)
#define ENDPOINT_ON    (FX3_DEV_EPI_CS_VALID | 64u)   /* control, 64 bytes a packet; the same bits both ways */

uint32_t jump_wanted;
static Ask ask;
static uint8_t configured, alternate;

static uint8_t device[18] = { 18, 1, 0x00, 0x02, 0, 0, 0, 64, 0x82, 0xF1, 0, 0, 0x00, 0x02, 1, 2, 0, 1 };
static const uint8_t qualifier[10] = { 10, 6, 0x00, 0x02, 0, 0, 0, 64, 1, 0 };
static const uint8_t configuration[18] = { 9, 2, 18, 0, 1, 1, 0, 0x80, 250, 9, 4, 0, 0, 0, 0xFF, 0, 0, 0 };
static const uint8_t language[4] = { 4, 3, 0x09, 0x04 };
static const uint8_t windows[18] = { 18, 3, 'M', 0, 'S', 0, 'F', 0, 'T', 0, '1', 0, '0', 0, '0', 0, ASK_WINDOWS, 0 };
static const uint8_t driver[40] = {
    40, 0, 0, 0, 0x00, 0x01, 4, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 'W', 'I', 'N', 'U', 'S', 'B', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
static const char property_name[] = "DeviceInterfaceGUID";
static const char property_guid[] = "{6E2B5F0C-3C1D-4B7A-9E55-5D2C1A7F3D60}";

int usb_configured(void) { return configured; }

/* --- transfers ------------------------------------------------------------------------------------------------------ */

static void stop_socket(uint32_t socket)
{
    const uint32_t from = ticks32();
    REG(socket + FX3_SCK_STATUS) &= ~(FX3_SCK_STATUS_GO_ENABLE | FX3_SCK_STATUS_WRAPUP);
    REG(socket + FX3_SCK_INTR) = 0xFFFFFFFFu;
    while ((REG(socket + FX3_SCK_STATUS) & FX3_SCK_STATUS_ENABLED) && ticks32() - from < TICKS(1000u))
        ;
}

/* One buffer through endpoint 0. 1 when the engine has done its part, 0: nobody came, or another request took its place. */
static int transfer(uint32_t socket, uint32_t buffer, uint32_t length)
{
    volatile uint32_t *const d = (volatile uint32_t *)0x40000010u;    /* the first descriptor the engine may use */
    const uint32_t ours = socket == TO_PC, who = (socket >> 16 & 0x3Fu) << 8 | (socket >> 7 & 0xFFu);
    const uint32_t usual = FX3_SCK_STATUS_SUSP_TRANS | FX3_SCK_STATUS_EN_CONS_EVENTS | FX3_SCK_STATUS_EN_PROD_EVENTS | FX3_SCK_STATUS_TRUNCATE;
    const uint32_t done = ours ? FX3_SCK_INTR_CONSUME_EVENT : FX3_SCK_INTR_PRODUCE_EVENT;
    uint32_t from, size = (length + 15u) & 0xFFF0u, seen;

    d[0] = buffer;
    d[1] = FX3_DSCR_SYNC_EN_PROD_INT | FX3_DSCR_SYNC_EN_PROD_EVENT | FX3_DSCR_SYNC_EN_CONS_INT | FX3_DSCR_SYNC_EN_CONS_EVENT |
           (ours ? NOWHERE << FX3_DSCR_SYNC_PROD_IP_SHIFT | who : who << 16 | NOWHERE << FX3_DSCR_SYNC_CONS_IP_SHIFT);
    d[2] = 0xFFFFFFFFu;                            /* nothing after it */
    d[3] = size | (ours ? length << FX3_DSCR_SIZE_BYTE_COUNT_SHIFT | FX3_DSCR_SIZE_BUFFER_OCCUPIED : 0u);

    from = ticks32();
    REG(socket + FX3_SCK_STATUS) = usual;
    while ((REG(socket + FX3_SCK_STATUS) & FX3_SCK_STATUS_ENABLED) && ticks32() - from < TICKS(1000u))
        ;
    REG(socket + FX3_SCK_STATUS) = usual | FX3_SCK_STATUS_UNIT;
    REG(socket + FX3_SCK_INTR) = 0xFFFFFFFFu;
    REG(socket + FX3_SCK_DSCR) = 1;
    REG(socket + FX3_SCK_SIZE) = 1;
    REG(socket + FX3_SCK_COUNT) = 0;
    REG(socket + FX3_SCK_STATUS) |= FX3_SCK_STATUS_GO_ENABLE;

    for (from = ticks32();;) {
        seen = REG(socket + FX3_SCK_INTR);
        if (seen & FX3_SCK_INTR_ERROR)
            break;
        if (seen & done)
            return 1;
        if (REG(FX3_DEV_CTRL_INTR) & (FX3_DEV_CTRL_INTR_SUDAV | FX3_DEV_CTRL_INTR_URESET))
            break;
        if (ticks32() - from > TICKS(PATIENCE_US))
            break;
        meanwhile();
    }
    note(90, seen, REG(socket + FX3_SCK_STATUS));
    stop_socket(socket);
    return 0;
}

void acknowledge(void)
{
    REG(FX3_DEV_CS) |= FX3_DEV_CS_SETUP_CLR_BUSY;
}

static void refuse(void)
{
    note(91, ask.type | ask.request << 8 | (uint32_t)ask.value << 16, ask.index | (uint32_t)ask.length << 16);
    REG(FX3_DEV_EPI_CS) = ENDPOINT_ON | FX3_DEV_EPI_CS_STALL;
    REG(FX3_DEV_EPO_CS) = ENDPOINT_ON | FX3_DEV_EPO_CS_STALL;
    wait_us(1);
    acknowledge();
}

static void copy(void *data, const void *of, uint32_t n)   /* without a data cache 4 KB take a while: the orders go first */
{
    uint8_t *to = data;
    const uint8_t *from = of;
    if (!(((uint32_t)to | (uint32_t)from) & 3u))
        for (; n >= 4; n -= 4, to += 4, from += 4) {
            *(uint32_t *)(void *)to = *(const uint32_t *)(const void *)from;
            if (!(n & 0x7Cu))
                meanwhile();
        }
    for (; n; n--) {
        *to++ = *from++;
        if (!(n & 0x1Fu))
            meanwhile();
    }
}

int answer(const void *data, uint32_t length, uint32_t asked)
{
    if (length > asked)
        length = asked;
    if (length > SCRATCH_SIZE)
        return 0;
    if (data != SCRATCH)
        copy(SCRATCH, data, length);
    acknowledge();
    if (length)
        transfer(TO_PC, (uint32_t)SCRATCH, length);
    return 1;
}

int receive(void *data, uint32_t length)
{
    if (!length || length > SCRATCH_SIZE)
        return 0;
    acknowledge();
    if (!transfer(FROM_PC, (uint32_t)SCRATCH, length))
        return 0;
    if (data != SCRATCH)
        copy(data, SCRATCH, length);
    return 1;
}

/* --- what every USB device answers ----------------------------------------------------------------------------------- */

static uint32_t wide(uint8_t *to, const char *from, uint32_t n)     /* n characters */
{
    uint32_t i;
    for (i = 0; i < n; i++) {
        to[2 * i] = (uint8_t)from[i];
        to[2 * i + 1] = 0;
    }
    return 2 * n;
}

static void put32(uint8_t *to, uint32_t v)
{
    to[0] = (uint8_t)v; to[1] = (uint8_t)(v >> 8); to[2] = (uint8_t)(v >> 16); to[3] = (uint8_t)(v >> 24);
}

static int send_text(const char *s)
{
    uint32_t n = 0;
    while (s[n] && n < 30)
        n++;
    SCRATCH[0] = (uint8_t)(2 + wide(SCRATCH + 2, s, n));
    SCRATCH[1] = 3;
    return answer(SCRATCH, SCRATCH[0], ask.length);
}

static int descriptor(void)
{
    const uint32_t which = ask.value & 0xFFu;
    switch (ask.value >> 8) {
    case 1: return answer(device, sizeof device, ask.length);
    case 2: return answer(configuration, sizeof configuration, ask.length);
    case 6: return answer(qualifier, sizeof qualifier, ask.length);
    case 3:
        if (which == 0) return answer(language, sizeof language, ask.length);
        if (which == 1) return send_text("SyPlay 3D");
        if (which == 2) return send_text(kName);
        if (which == 0xEE) return answer(windows, sizeof windows, ask.length);
    }
    return 0;
}

static int standard(void)
{
    static const uint8_t none[2] = { 0, 0 };
    const uint32_t whom = ask.type & 0x1Fu, zero = (ask.index & 0x0Fu) == 0;

    switch (ask.request) {
    case 0x00:                                     /* how are you */
        if ((whom == 2 && !zero) || (whom == 1 && !configured))
            return 0;
        return answer(none, 2, ask.length);
    case 0x01:                                     /* clear or set a feature: only endpoint 0's halt, which never lasts */
    case 0x03:
        if (whom != 2 || !zero || ask.value)
            return 0;
        acknowledge();
        return 1;
    case 0x05:                                     /* the address: the chip takes it by itself */
        acknowledge();
        return 1;
    case 0x06: return descriptor();
    case 0x08: return answer(&configured, 1, ask.length);
    case 0x09:
        if (ask.value > 1)
            return 0;
        configured = (uint8_t)ask.value;
        alternate = 0;
        acknowledge();
        return 1;
    case 0x0A: return configured && answer(&alternate, 1, ask.length);
    case 0x0B:
        if (!configured || ask.value)
            return 0;
        acknowledge();
        return 1;
    }
    return 0;
}

static int which_driver(void)
{
    uint8_t *p = SCRATCH;
    const uint32_t name = sizeof property_name, guid = sizeof property_guid, all = 10 + 14 + 2 * name + 2 * guid;

    if (ask.index == 4)
        return answer(driver, sizeof driver, ask.length);
    if (ask.index != 5)
        return 0;
    put32(p, all);
    p[4] = 0x00; p[5] = 0x01; p[6] = 5; p[7] = 0; p[8] = 1; p[9] = 0;
    put32(p + 10, 14 + 2 * name + 2 * guid);
    put32(p + 14, 1);
    p[18] = (uint8_t)(2 * name); p[19] = 0;
    wide(p + 20, property_name, name);
    put32(p + 20 + 2 * name, 2 * guid);
    wide(p + 24 + 2 * name, property_guid, guid);
    return answer(p, all, ask.length);
}

static int memory(uint32_t address)
{
    const int reading = (ask.type & 0x80) != 0;
    if (ask.length == 0) {
        if (reading || jump_wanted || !memory_allowed(address, 4, 0))
            return 0;
        acknowledge();
        jump_wanted = address;
        return 1;
    }
    if (ask.length > SCRATCH_SIZE || !memory_allowed(address, ask.length, reading))
        return 0;
    return reading ? answer((const void *)address, ask.length, ask.length) : receive((void *)address, ask.length);
}

static void asked(void)
{
    const uint32_t value = (uint32_t)ask.index << 16 | ask.value;
    int done = 0;
    if ((ask.type & 0x60) == 0x00)
        done = standard();
    else if ((ask.type & 0x60) == 0x40)
        done = ask.request == ASK_WINDOWS && (ask.type & 0x80) ? which_driver() : ask.request == ASK_RAM ? memory(value) : own_request(&ask, value);
    if (!done)
        refuse();
}

/* --- the bus ---------------------------------------------------------------------------------------------------------- */

static void endpoint_zero(void)
{
    uint32_t i;
    REG(FX3_DEV_EPI_CS) = ENDPOINT_ON;
    REG(FX3_DEV_EPO_CS) = ENDPOINT_ON;
    REG(FX3_EEPM_ENDPOINT) = 64u;
    REG(FX3_IEPM_ENDPOINT) = 64u;
    for (i = 1; i < 16; i++) {
        REG(FX3_DEV_EPI_CS + 4u * i) &= ~FX3_DEV_EPI_CS_VALID;
        REG(FX3_DEV_EPO_CS + 4u * i) &= ~FX3_DEV_EPO_CS_VALID;
    }
}

static void clock_from(uint32_t link, uint32_t buffers)      /* 2: the buses' clock, 0: the USB 2 side's own */
{
    REG(FX3_GCTL_UIB_CORE_CLK) &= ~FX3_GCTL_UIB_CORE_CLK_CLK_EN;
    wait_us(5);
    REG(FX3_GCTL_UIB_CORE_CLK) = link << FX3_GCTL_UIB_CORE_CLK_PCLK_SRC_SHIFT | buffers << FX3_GCTL_UIB_CORE_CLK_EPMCLK_SRC_SHIFT;
    REG(FX3_GCTL_UIB_CORE_CLK) |= FX3_GCTL_UIB_CORE_CLK_CLK_EN;
    wait_us(5);
}

/* GCTL_CONTROL as the maker's own USB start writes it whole (0x4007AD8C: 0xDE001011), its low flags left as found. */
#define CONTROL_FOR_USB 0xDE001000u

void usb_begin(void)
{
    uint32_t n;
    device[10] = (uint8_t)kProduct;
    device[11] = (uint8_t)(kProduct >> 8);
    configured = alternate = 0;
    jump_wanted = 0;

    clock_from(2, 2);
    /* What the maker's own USB start does before it powers the block (0x4007AD84..0x4007ADB8): the control register
     * written whole, nothing waking the chip. Started by a loader this changes nothing: it is what the register holds.
     * Started cold from the flash, the register holds 0xD8240101: the ANALOG_SWITCH bit is on, the port's two wires are
     * not the USB block's, and the PC never sees us (the first flash of 2026-12-20; repetition.py `switch` shows it
     * again in memory with a loader built -DSANS_MAIN_ON). */
#ifndef SANS_MAIN_ON                               /* the trial that shows what happens without it */
    REG(FX3_GCTL_CONTROL) = (REG(FX3_GCTL_CONTROL) & 0x1FFu) | CONTROL_FOR_USB;
    REG(FX3_GCTL_WAKEUP_EN) = 0;
    REG(FX3_GCTL_WAKEUP_POLARITY) = 0;
#endif
    REG(FX3_GCTL_CONTROL) &= ~FX3_GCTL_CONTROL_USB_POWER_EN;
    REG(FX3_UIB_POWER) = 0;
    wait_us(50);
    REG(FX3_UIB_POWER) = FX3_UIB_POWER_RESETN;
    wait_us(100);
    for (n = 0; n < 1000 && !(REG(FX3_UIB_POWER) & FX3_UIB_POWER_ACTIVE); n++)
        wait_us(10);
    note(60, n, REG(FX3_UIB_POWER));

    /* never on the USB 3 side: no termination there, its link kept off */
    REG(FX3_OTG_CTRL) = 0;
    REG(FX3_DEV_PWR_CS) = FX3_DEV_PWR_CS_DISCON | FX3_DEV_PWR_CS_NOSYNSOF;
    REG(FX3_LNK_PHY_CONF) = 1u;
    REG(FX3_LNK_LTSSM_STATE) = FX3_LNK_LTSSM_STATE_LTSSM_OVERRIDE_EN;
    REG(FX3_UIB_INTR_MASK) = 0;
    REG(FX3_LNK_INTR_MASK) = 0;
    REG(FX3_PROT_INTR_MASK) = 0;
    REG(FX3_DEV_CTRL_INTR_MASK) = WATCHED;         /* nobody is interrupted: only looked at */
    REG(FX3_DEV_EP_INTR_MASK) = 0;

    REG(FX3_GCTL_CONTROL) |= FX3_GCTL_CONTROL_USB_POWER_EN;
    wait_us(100);
    REG(FX3_DEV_CTRL_INTR) = 0xFFFFFFFFu;
    REG(FX3_DEV_EP_INTR) = 0xFFFFFFFFu;
    REG(FX3_OTG_INTR) = 0xFFFFFFFFu;
    REG(FX3_EHCI_PORTSC) = 1u << 22;
    REG(FX3_OTG_CTRL) |= FX3_OTG_CTRL_DEV_ENABLE;
    wait_us(100);
    REG(FX3_PHY_CONF) = FX3_PHY_CONF_PREEMDEPTH | FX3_PHY_CONF_ENPRE | 1u << FX3_PHY_CONF_FSRFTSEL_SHIFT | 1u << FX3_PHY_CONF_LSRFTSEL_SHIFT |
                        2u << FX3_PHY_CONF_HSTEDVSEL_SHIFT | 4u << FX3_PHY_CONF_FSTUNEVSEL_SHIFT | 2u << FX3_PHY_CONF_HSDEDVSEL_SHIFT |
                        4u << FX3_PHY_CONF_HSDRVSLOPE_SHIFT;
    REG(FX3_PHY_CLK_AND_TEST) = 1u << 31 | FX3_PHY_CLK_AND_TEST_SUSPEND_N | FX3_PHY_CLK_AND_TEST_VLOAD | FX3_PHY_CLK_AND_TEST_DATABUS16_8;
    wait_us(100);
    clock_from(2, 0);
    endpoint_zero();
    note(61, REG(FX3_OTG_CTRL), REG(FX3_DEV_PWR_CS));
    REG(FX3_DEV_PWR_CS) &= ~FX3_DEV_PWR_CS_DISCON;      /* here we are */
}

void usb_end(void)
{
    REG(FX3_DEV_PWR_CS) |= FX3_DEV_PWR_CS_DISCON;
    wait_us(1000);
    stop_socket(TO_PC);
    stop_socket(FROM_PC);
    clock_from(2, 2);
    REG(FX3_OTG_CTRL) = 0;
    REG(FX3_UIB_POWER) = 0;
    REG(FX3_GCTL_CONTROL) &= ~FX3_GCTL_CONTROL_USB_POWER_EN;
    configured = 0;
}

void usb_poll(void)
{
    const uint32_t what = REG(FX3_DEV_CTRL_INTR) & WATCHED;
    uint32_t low, high;
    if (!what)
        return;
    REG(FX3_DEV_CTRL_INTR) = what;
    if (what & ~(FX3_DEV_CTRL_INTR_SUDAV | FX3_DEV_CTRL_INTR_STATUS_STAGE))
        note(70, what, REG(FX3_DEV_PWR_CS));
    if (what & FX3_DEV_CTRL_INTR_URESET) {
        configured = alternate = 0;
        endpoint_zero();
    }
    if (!(what & FX3_DEV_CTRL_INTR_SUDAV))
        return;
    REG(FX3_DEV_EPI_CS) = ENDPOINT_ON;             /* a refusal ends with the next request */
    REG(FX3_DEV_EPO_CS) = ENDPOINT_ON;
    stop_socket(TO_PC);
    stop_socket(FROM_PC);
    REG(FX3_EEPM_ENDPOINT) |= FX3_EEPM_ENDPOINT_SOCKET_FLUSH;
    wait_us(10);
    REG(FX3_EEPM_ENDPOINT) &= ~FX3_EEPM_ENDPOINT_SOCKET_FLUSH;
    low = REG(FX3_DEV_SETUPDAT);
    high = REG(FX3_DEV_SETUPDAT + 4);
    ask.type = (uint8_t)low;
    ask.request = (uint8_t)(low >> 8);
    ask.value = (uint16_t)(low >> 16);
    ask.index = (uint16_t)high;
    ask.length = (uint16_t)(high >> 16);
    if (!configured)
        note(80, low, high);
    if (ask.type & 0x80)
        REG(FX3_DEV_EPI_XFER_CNT) = ask.length;
    else
        REG(FX3_DEV_EPO_XFER_CNT) = ask.length;
    asked();
}
