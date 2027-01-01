#include "leap/prepare.h"

#include <cstdarg>
#include <cstring>

#include "leap/image.h"

namespace sj3d::leaptool {

namespace {

constexpr double kPoll = 0.2;            // seconds between two looks at the USB
constexpr double kLoaderBy = 45;         // the loader is waited for this long after the switch
constexpr double kStockBy = 45 + 40;     // then the maker's firmware, until then
constexpr double kMarkPatience = 5;      // a loader that has just appeared does not answer at once
// When the maker's firmware came back tells what happened (measured: 21 to 23 s when the loader restarts the chip
// itself, 31 to 33 s when its watchdog does).
constexpr double kAtOnce = 12, kWatchdog = 27;
constexpr uint32_t kMarkOff = 0x41, kNoGuard = 0xFFFFFFFFu, kBoxSays = 0x31584F42u;
constexpr uint32_t kFirstSteps = 0x40067DF0u, kBlackBox = 0x40067E00u;

std::string text(const char* format, ...) {
    char line[256];
    va_list values;
    va_start(values, format);
    std::vsnprintf(line, sizeof line, format, values);
    va_end(values);
    return line;
}

const char* name_of(Seen seen) {
    switch (seen) {
        case Seen::Absent: return "no Leap Motion";
        case Seen::Stock: return "f182:0003, its maker's firmware";
        case Seen::Loader: return "f182:0b00, our loader";
        case Seen::Emitter: return "f182:0b01, the emitter";
        case Seen::Several: return "more than one Leap Motion";
    }
    return "?";
}

// The words of the private tool this was proven with.
std::string said(const Mark& m) {
    std::string line = m.mark > 0xFF ? "mark not read: the flash does not answer"
                       : m.mark > 32 && m.mark < 127 ? text("mark 0x%02x '%c'", m.mark, int(m.mark))
                                                     : text("mark 0x%02x", m.mark);
    return line + (m.did == kNoGuard ? ", no guard ran (the loader was entered by its own door)"
                                     : text(", guard %u after %u polls, started from slot %u", m.did, m.polls, m.slot_seen));
}

// The registers the loader finds at its start, in its own order, and what the Leap this was proven on gave when
// prepared by this tool, six times out of six.
struct Register {
    const char* name;
    bool known;
    uint32_t reference;
};
constexpr Register kFound[16] = {
    {"GCTL_CONTROL", true, 0xDE240101u},
    {"GCTL_WAKEUP_EN", true, 0x00000000u},
    {"GCTL_WAKEUP_POLARITY", true, 0x00000800u},
    {"GCTL_WAKEUP_EVENT", true, 0x00000000u},
    {"GCTL_FREEZE", true, 0x00000000u},
    {"GCTL_WATCHDOG_CS", true, 0x824903A2u},
    {"GCTL_IOMATRIX", true, 0x00000400u},
    {"GCTL_IOPOWER", true, 0x000035FDu},
    {"GCTL_PLL_CFG", true, 0x00080015u},
    {"GCTL_CPU_CLK_CFG", true, 0x00001131u},
    {"GCTL_UIB_CORE_CLK", true, 0x0000000Au},
    {"GCTL_GPIO_FAST_CLK", true, 0x80000063u},
    {"GCTL_GPIO_SLOW_CLK", true, 0x8000003Fu},
    {"LPP_POWER", true, 0x80000001u},
    {"GPIO_POWER", true, 0x80000001u},
    {"UIB_POWER", true, 0x00000000u}};
constexpr const char* kAfterUsb[8] = {"UIB_POWER", "OTG_CTRL", "DEV_PWR_CS", "PHY_CONF", "PHY_CLK_AND_TEST", "GCTL_CONTROL",
                                      "GCTL_UIB_CORE_CLK", "DEV_CTRL_INTR"};

const char* step_of(uint32_t step) {
    switch (step) {
        case 1: return "started";
        case 2: return "chip ready";
        case 3: return "flash read";
        case 4: return "USB started";
        case 9: return "USB started, never reached by the PC: restarted the chip itself";
    }
    return nullptr;
}

// A difference from the reference refuses nothing: it is only noted.
void tell_found(Device& device, std::string& out) {
    std::array<uint32_t, 16> found{};
    if (!device.found(found)) {
        out += "registers found at its start: not told\n";
        return;
    }
    out += "registers found at its start:\n";
    std::string unlike;
    int known = 0;
    for (size_t i = 0; i < found.size(); ++i) {
        out += text("  %-22s %08x", kFound[i].name, found[i]);
        if (kFound[i].known) {
            ++known;
            if (found[i] != kFound[i].reference) {
                out += text("   (reference %08x)", kFound[i].reference);
                unlike += (unlike.empty() ? "" : ", ") + std::string(kFound[i].name);
            }
        }
        out += "\n";
    }
    out += unlike.empty() ? text("as on the reference Leap (%d registers known)\n", known)
                          : "differ from the reference Leap: " + unlike + "\n";
}

void tell_black_box(Device& device, std::string& out) {
    uint8_t first[4]{};
    if (device.memory(kFirstSteps, first))
        out += !std::memcmp(first, "DEP", 3)
                   ? "first instructions of the loader: " + std::string(first, first + 4) + "\n"
                   : text("first instructions of the loader: no milestone (%02x%02x%02x%02x)\n", first[0], first[1], first[2], first[3]);
    uint8_t raw[128]{};
    uint32_t box[32]{};
    if (!device.memory(kBlackBox, raw)) {
        out += "black box: not read\n";
        return;
    }
    std::memcpy(box, raw, sizeof box);
    if (box[0] != kBoxSays) {
        out += text("no black box there (first word 0x%08x)\n", box[0]);
        return;
    }
    out += "black box: got as far as: " + (step_of(box[1]) ? std::string(step_of(box[1])) : text("%u", box[1])) +
           text("; %u s in its loop; configured by the PC: %u; the guard did 0x%x\n", box[2], box[4], box[5]);
    out += text("USB events seen 0x%08x, DEV_PWR_CS last 0x%08x\n", box[3], box[6]);
    out += "after its USB start:\n";
    for (size_t i = 0; i < 8; ++i) out += text("  %-22s %08x\n", kAfterUsb[i], box[24 + i]);
    out += "its 32 words:\n";
    for (size_t i = 0; i < 32; ++i) out += text(i % 8 == 0 ? "  %08x" : " %08x", box[i]) + (i % 8 == 7 ? "\n" : "");
}

// The loader is there: its mark, asked until it answers. An emitter in its place: an engine took the loader first.
enum class Told { Mark, Emitter, Silent };
Told ask_mark(Device& device, Mark& mark) {
    for (const double began = device.now(); device.now() - began < kMarkPatience; device.wait(kPoll)) {
        const Seen seen = device.seen();
        if (seen == Seen::Emitter) return Told::Emitter;
        if (seen == Seen::Loader && device.mark(mark)) return Told::Mark;
    }
    return Told::Silent;
}

}  // namespace

bool loader_report(Device& device, std::string& out) {
    Mark mark{};
    if (!device.mark(mark)) return false;
    out += said(mark) + "\n";
    tell_found(device, out);
    tell_black_box(device, out);
    return true;
}

std::string state(Device& device, Store& store, std::string* identity) {
    if (identity) identity->clear();
    switch (device.seen()) {
        case Seen::Absent: return "absent";
        case Seen::Several: return "several";
        case Seen::Loader: return "ready";
        case Seen::Emitter: return "emitting";
        case Seen::Stock: break;
    }
    if (!device.open_stock()) return "stock blocked";
    Registers registers;
    const bool read = device.registers(registers);
    device.close_stock();
    if (!read) return "stock blocked";
    if (!supported(registers)) return "stock unsupported";
    const std::string id = Store::id(registers);
    if (id.empty()) return "stock blocked";
    if (identity) *identity = id;
    if (store.failed(id)) return "stock failed";
    return store.accepted(id) ? "stock accepted" : "stock new";
}

Result prepare(Device& device, Store& store, const Options& options, Log& log) {
    std::string id;      // known once its registers are kept: from then on the run leaves a report
    std::string head;    // what the report says before the steps,
    std::string more;    // and after them
    const auto say = [&](std::string line) { log.say(device.now(), std::move(line)); };
    const auto end = [&](Result result, std::string line) {
        say(std::move(line));
        if (!id.empty()) store.report(id, head + log.text() + more);
        return result;
    };
    // A failed preparation: nothing starts again by itself for this device. It is suspended since `begin` already;
    // what is written here is why.
    const auto suspend = [&](const std::string& why) {
        if (!store.fail(id, why)) say("why it failed could not be kept on this PC");
    };
    const auto fail = [&](const std::string& why) {
        suspend(why);
        return end(Result::Failed, "failed: " + why);
    };
    const auto ready = [&](std::string line) {
        if (!store.done(id)) say("the suspension could not be lifted: it will have to be asked again next time");
        return end(Result::Ready, std::move(line));
    };

    const Seen first = device.seen();
    say(std::string("usb: ") + name_of(first));
    if (first == Seen::Absent) return end(Result::Absent, "absent");
    if (first == Seen::Several) return end(Result::Refused, "refused: plug in a single Leap Motion");
    if (first == Seen::Loader || first == Seen::Emitter) {
        // Already prepared. The device cannot be told from another without its registers: no file is kept.
        Mark mark{};
        switch (ask_mark(device, mark)) {
            case Told::Emitter: return end(Result::Ready, "ready: the emitter is running");
            case Told::Silent: return end(Result::Failed, "failed: the loader does not answer");
            case Told::Mark: break;
        }
        say(said(mark));
        if (mark.mark != kMarkOff)
            return end(Result::Failed, "failed: the mark is still there: unplug the Leap Motion, plug it back in and prepare it again");
        return end(Result::Ready, "ready");
    }

    if (!device.open_stock()) return end(Result::Refused, "refused: close the Leap Motion software, then try again");
    Registers kept, twice;
    const bool read = device.registers(kept) && device.registers(twice);
    device.close_stock();
    if (!read) return end(Result::Refused, "refused: its registers cannot be read");
    if (!(kept == twice)) return end(Result::Refused, "refused: two readings of its registers differ");
    say(text("slot in use 0x%02X, firmware %02X %02X", kept.bytes[0], kept.bytes[2], kept.bytes[3]));
    if (!supported(kept)) return end(Result::Refused, "refused: not the maker's 1.7.0 in the second slot");
    const auto actual = Store::id(kept);
    if (actual.empty() || (!options.expected_id.empty() && actual != options.expected_id))
        return end(Result::Refused, "refused: device changed");
    switch (store.keep(kept)) {
        case Store::Kept::CannotWrite: return end(Result::Refused, "refused: its registers cannot be kept on this PC");
        case Store::Kept::Differs: return end(Result::Refused, "refused: the registers kept on this PC under its name are not its own");
        case Store::Kept::New: say("its registers are kept on this PC, two identical readings"); break;
        case Store::Kept::Same: say("its registers are the ones kept on this PC"); break;
    }
    id = Store::id(kept);
    head = "SyPlayLeap " + options.tool_version + "\nimage " + kImageSha256 + "\ndevice " + id +
           text("\nslot in use 0x%02X, firmware %02X %02X\n\n", kept.bytes[0], kept.bytes[2], kept.bytes[3]);

    if (options.accept) {
        if (!store.accept(id, options.tool_version)) return end(Result::Refused, "refused: the agreement cannot be kept on this PC");
        say("agreement kept for this Leap Motion and this image");
    } else if (!store.accepted(id)) {
        return end(Result::NoConsent, "no consent");
    } else if (store.failed(id)) {
        return end(Result::NoConsent, "no consent: the last preparation failed, it has to be asked again");
    }

    const bool for_good = !options.checks_only;
    if (for_good && !store.begin(id))
        return end(Result::Refused, "refused: a failure could not be kept on this PC, nothing was written");
    if (!device.flash({kImage, kImageSize}, kept, for_good, log))
        return for_good ? fail("the write did not complete; the Leap Motion still runs its maker's firmware")
                        : end(Result::Failed, "failed: the checks before the write did not pass");
    if (!device.flip(kept, for_good, log))
        return for_good ? fail("the switch to the free slot was refused; the Leap Motion still runs its maker's firmware")
                        : end(Result::Failed, "failed: the checks before the switch did not pass");
    if (!for_good) return end(Result::Ready, "checks passed: nothing written");

    // The loader is waited for the whole of its time even once the maker's firmware is seen again: only when that
    // time is over does a Leap back on its maker's firmware count as a failure, and when it came back tells why.
    const double flipped = device.now();
    double back = -1;
    for (Seen before = Seen::Stock;; device.wait(kPoll)) {
        const double since = device.now() - flipped;
        const Seen seen = device.seen();
        if (seen != before) {
            say(text("usb, %.1f s after the switch: %s", since, name_of(seen)));
            if (seen == Seen::Stock) back = since;
            before = seen;
        }
        if (seen == Seen::Loader || seen == Seen::Emitter) break;
        if (seen == Seen::Stock && since >= kLoaderBy) {
            if (back < 0) return fail("the Leap Motion never restarted: the switch was not taken");
            const char* why = back < kAtOnce ? "the device restarted on its maker's firmware at once: our program was not started"
                              : back < kWatchdog ? "our loader started but the PC never reached it"
                                                 : "the guard ran, the loader did not get that far";
            return fail(text("this Leap Motion could not be prepared; it runs its maker's firmware again (back after %.1f s: %s)", back, why));
        }
        if (since >= kStockBy) {
            const std::string why = "nothing answers after 85 s: unplug the Leap Motion and plug it back in; "
                                    "if it no longer appears as a camera, see SHUTTER.md";
            suspend(why);
            return end(Result::Unknown, "unknown: " + why);
        }
    }

    Mark mark{};
    switch (ask_mark(device, mark)) {
        case Told::Emitter:
            more = "\nmark not checked: the emitter was started before the loader could be asked\n";
            return ready("ready: the emitter came first, mark not checked");
        case Told::Silent: return fail("the loader appeared but does not answer");
        case Told::Mark: break;
    }
    say(said(mark));
    if (mark.mark != kMarkOff) return fail("the mark is still there: unplug the Leap Motion, plug it back in and prepare it again");
    if (mark.did != 1 || mark.slot_seen != 1) return fail("the loader did not start the way that was proven (guard 1, slot 1)");
    more = "\n";
    tell_found(device, more);
    tell_black_box(device, more);
    return ready("ready");
}

}  // namespace sj3d::leaptool
