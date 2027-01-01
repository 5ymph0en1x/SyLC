// The tool that prepares a Leap Motion (src/leap), tried without any Leap: the image it carries, what it keeps for
// each device, and the whole course of a preparation against a Leap made of a script and a clock.
#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "leap/device.h"
#include "leap/image.h"
#include "leap/prepare.h"
#include "leap/sha256.h"
#include "leap/store.h"

using namespace sj3d::leaptool;

TEST(leaptool_embedded_image_is_the_proven_one) {
    CHECK(kImageSize == 8776);
    CHECK(sha256_hex(kImage, kImageSize) == kImageSha256);
    CHECK(sound({kImage, kImageSize}));
}

TEST(leaptool_sha256_is_the_standard_one) {
    CHECK(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

TEST(leaptool_a_damaged_image_is_not_sound) {
    const std::vector<uint8_t> whole(kImage, kImage + kImageSize);
    CHECK(sound(whole));
    std::vector<uint8_t> changed = whole;
    changed[changed.size() / 2] ^= 0x01;
    CHECK(!sound(changed));
    std::vector<uint8_t> cut = whole;
    cut.resize(cut.size() - 4);
    CHECK(!sound(cut));
    cut.resize(whole.size() / 2);
    CHECK(!sound(cut));
    CHECK(!sound({}));
    std::vector<uint8_t> not_ours = whole;
    not_ours[1] = 'Z';
    CHECK(!sound(not_ours));
}

// --- what is kept for each device ------------------------------------------------------------------------------------
namespace {
namespace fs = std::filesystem;

// A folder of its own for one test, gone with it.
struct Scratch {
    fs::path root;
    Scratch() {
        static int count = 0;
        root = fs::temp_directory_path() /
               (L"syplay-leaptool-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(++count));
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::create_directories(root);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    fs::path leap() const { return root / L"leap"; }
};

// The registers of some supported Leap: the maker's 1.7.0 in the second slot, the rest its own.
Registers registers_of(uint8_t seed) {
    Registers r;
    for (size_t i = 0; i < r.bytes.size(); ++i) r.bytes[i] = uint8_t(seed + i * 7);
    r.bytes[0] = 0x08;
    r.bytes[2] = 0x11;
    r.bytes[3] = 0x00;
    return r;
}

std::string read_all(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_all(const fs::path& file, const std::string& text) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << text;
}

std::string as_text(const Registers& r) { return {r.bytes.begin(), r.bytes.end()}; }

}  // namespace

TEST(leaptool_id_is_16_hex_of_the_registers) {
    const Registers a = registers_of(1), b = registers_of(2);
    const std::string id = Store::id(a);
    CHECK(id.size() == 16);
    CHECK(id.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(id == Store::id(a));
    CHECK(id != Store::id(b));
    CHECK(id == sha256_hex(a.bytes.data(), a.bytes.size()).substr(0, 16));
}

TEST(leaptool_registers_are_kept_once) {
    Scratch scratch;
    Store store(scratch.leap());
    const Registers a = registers_of(1), b = registers_of(2);
    const fs::path file = scratch.leap() / Store::id(a) / L"registers.bin";
    CHECK(!fs::exists(file));
    CHECK(store.keep(a) == Store::Kept::New);
    CHECK(read_all(file) == as_text(a));
    CHECK(store.keep(a) == Store::Kept::Same);
    CHECK(read_all(file) == as_text(a));
    // Each device has its own folder.
    CHECK(store.keep(b) == Store::Kept::New);
    CHECK(read_all(scratch.leap() / Store::id(b) / L"registers.bin") == as_text(b));
    // A file that says something else is never overwritten.
    write_all(file, as_text(b));
    CHECK(store.keep(a) == Store::Kept::Differs);
    CHECK(read_all(file) == as_text(b));
    write_all(file, as_text(a).substr(0, 100));
    CHECK(store.keep(a) == Store::Kept::Differs);
    CHECK(read_all(file).size() == 100);
}

TEST(leaptool_consent_is_for_one_image) {
    Scratch scratch;
    Store store(scratch.leap());
    const std::string id = Store::id(registers_of(1));
    CHECK(!store.accepted(id));
    CHECK(store.accept(id, "0.4.1"));
    CHECK(store.accepted(id));
    CHECK(!store.accepted(Store::id(registers_of(2))));
    const fs::path file = scratch.leap() / id / L"sylc-accepted.txt";
    const std::string text = read_all(file);
    CHECK(text.rfind("accepted 20", 0) == 0);
    CHECK(text.find("\ntool 0.4.1\n") != std::string::npos);
    CHECK(text.find(std::string("\nimage ") + kImageSha256 + "\n") != std::string::npos);
    CHECK(std::count(text.begin(), text.end(), '\n') == 3);
    // Given for another image, it does not count for this one.
    std::string other = text;
    const size_t at = other.find(kImageSha256);
    other[at] = other[at] == '0' ? '1' : '0';
    write_all(file, other);
    CHECK(!store.accepted(id));
    write_all(file, "accepted 2026-12-20T10:00:00Z\ntool 0.4.1\n");
    CHECK(!store.accepted(id));
    // A reader of another program may have left Windows line ends.
    write_all(file, std::string("accepted 2026-12-20T10:00:00Z\r\ntool 0.4.1\r\nimage ") + kImageSha256 + "\r\n");
    CHECK(store.accepted(id));
}

TEST(leaptool_a_failure_suspends_until_asked_again) {
    Scratch scratch;
    Store store(scratch.leap());
    const std::string id = Store::id(registers_of(1));
    CHECK(!store.failed(id));
    store.fail(id, "the write did not complete");
    CHECK(store.failed(id));
    CHECK(read_all(scratch.leap() / id / L"failed.txt").find("the write did not complete") != std::string::npos);
    CHECK(!store.failed(Store::id(registers_of(2))));
    // Agreeing again is not succeeding: only a preparation that ends well lifts it.
    CHECK(store.accept(id, "0.4.1"));
    CHECK(store.accepted(id) && store.failed(id));
    CHECK(store.done(id));
    CHECK(!store.failed(id) && store.accepted(id));
    CHECK(store.done(id));                               // nothing to lift: as good
}

TEST(leaptool_a_preparation_is_a_failure_until_it_ends_well) {
    Scratch scratch;
    Store store(scratch.leap());
    const std::string id = Store::id(registers_of(1));
    CHECK(store.accept(id, "0.4.1") && !store.failed(id));
    CHECK(store.begin(id));
    CHECK(store.failed(id));
    CHECK(read_all(scratch.leap() / id / L"failed.txt").find("did not end") != std::string::npos);
    CHECK(store.fail(id, "the write did not complete"));
    CHECK(read_all(scratch.leap() / id / L"failed.txt").find("the write did not complete") != std::string::npos);
    CHECK(store.done(id) && !store.failed(id));
}

TEST(leaptool_reports_go_with_the_device) {
    Scratch scratch;
    Store store(scratch.leap());
    const std::string id = Store::id(registers_of(1));
    store.report(id, "first\n");
    store.report(id, "second\n");
    CHECK(read_all(scratch.leap() / id / L"report.txt") == "second\n");
    store.report("", "no device known\n");
    CHECK(read_all(scratch.leap() / L"report.txt") == "no device known\n");
}

TEST(leaptool_unwritable_folder_is_told) {
    Scratch scratch;
    write_all(scratch.leap(), "a file where the folder should be");
    Store store(scratch.leap());
    const Registers a = registers_of(1);
    const std::string id = Store::id(a);
    CHECK(store.keep(a) == Store::Kept::CannotWrite);
    CHECK(!store.accept(id, "0.4.1"));
    CHECK(!store.accepted(id));
    CHECK(!store.begin(id));
    CHECK(!store.fail(id, "nowhere to say it"));
    store.report(id, "nowhere to say it");
    store.report("", "nowhere to say it");
    CHECK(!store.failed(id));
    CHECK(read_all(scratch.leap()) == "a file where the folder should be");
}

// --- the course of a preparation, against a Leap made of a script and a clock ---------------------------------------
namespace {

// What the USB shows is told by the clock: `before` until the switch is asked for good, then `after` (seconds since
// the switch; nothing there at first). Nothing here takes real time.
struct Killed {};                                        // power gone, program ended: nothing runs after it
class FakeLeap : public Device {
public:
    Seen before = Seen::Stock;
    std::vector<std::pair<double, Seen>> after;
    bool opens = true;
    std::vector<Registers> readings{registers_of(1)};   // one for each reading, the last one again after that
    bool flashes = true, flips = true;
    enum class Cut { Never, Write, Switch, Wait } cut = Cut::Never;   // the program ends there, without a word
    Mark the_mark{1, 1, 1, 0, 0x41};
    double mark_answers_from = 0;                        // seconds since the switch
    uint32_t control = 0xDE240101u;                      // the first register the loader found

    int opened = 0, read = 0, flashed = 0, flash_checked = 0, flipped = 0, flip_checked = 0;
    int breaches = 0;                                    // flash or flip asked while the camera was still held
    bool right_image = true, right_registers = true;
    double clock = 100, flipped_at = -1;

    Seen seen() override {
        if (flipped_at < 0) return before;
        Seen now_seen = Seen::Absent;
        for (const auto& [at, what] : after)
            if (clock - flipped_at >= at) now_seen = what;
        return now_seen;
    }
    bool open_stock() override {
        ++opened;
        held_ = opens && seen() == Seen::Stock;
        return held_;
    }
    bool registers(Registers& out) override {
        if (!held_) return false;
        out = readings[std::min(size_t(read), readings.size() - 1)];
        ++read;
        clock += 0.64;
        return true;
    }
    void close_stock() override { held_ = false; }
    bool flash(std::span<const uint8_t> image, const Registers& kept, bool for_good, Log& log) override {
        if (held_) ++breaches;
        ++(for_good ? flashed : flash_checked);
        right_image = right_image && image.size() == kImageSize && !std::memcmp(image.data(), kImage, kImageSize);
        right_registers = right_registers && kept == readings.back();
        clock += for_good ? 4.5 : 1.0;
        log.say(clock, "the fake Leap was asked to flash");
        if (cut == Cut::Write) throw Killed{};
        return flashes;
    }
    bool flip(const Registers& kept, bool for_good, Log& log) override {
        if (held_) ++breaches;
        ++(for_good ? flipped : flip_checked);
        right_registers = right_registers && kept == readings.back();
        clock += 1.0;
        log.say(clock, "the fake Leap was asked to flip");
        if (cut == Cut::Switch) throw Killed{};
        if (for_good && flips) flipped_at = clock;
        return flips;
    }
    bool mark(Mark& out) override {
        if (seen() != Seen::Loader || (flipped_at >= 0 && clock - flipped_at < mark_answers_from)) return false;
        out = the_mark;
        return true;
    }
    bool found(std::array<uint32_t, 16>& out) override {
        if (seen() != Seen::Loader) return false;
        // What the Leap this was proven on gave, six times out of six.
        out = {0xDE240101u, 0, 0x800u, 0, 0, 0x824903A2u, 0x400u, 0x35FDu, 0x00080015u, 0x1131u, 0xAu, 0x80000063u,
               0x8000003Fu, 0x80000001u, 0x80000001u, 0};
        out[0] = control;
        return true;
    }
    bool memory(uint32_t address, std::span<uint8_t> out) override {
        if (seen() != Seen::Loader) return false;
        if (address == 0x40067DF0u && out.size() == 4) {
            std::memcpy(out.data(), "DEP4", 4);
            return true;
        }
        if (address == 0x40067E00u && out.size() == 128) {
            uint32_t box[32]{};
            box[0] = 0x31584F42u;
            box[1] = 4;
            box[2] = 3;
            box[4] = 1;
            box[5] = 1;
            std::memcpy(out.data(), box, sizeof box);
            return true;
        }
        return false;
    }
    double now() override { return clock; }
    void wait(double seconds) override {
        if (cut == Cut::Wait) throw Killed{};
        clock += seconds;
    }

    int writes() const { return flashed + flipped; }
    int asked() const { return flashed + flipped + flash_checked + flip_checked; }

private:
    bool held_ = false;
};

struct Ran {
    Result result;
    std::string last;
    std::vector<std::string> lines;
};

Ran run(FakeLeap& leap, Store& store, bool accept = false, bool checks_only = false) {
    Log log;
    Options options;
    options.accept = accept;
    options.checks_only = checks_only;
    options.tool_version = "0.4.1";
    const Result result = prepare(leap, store, options, log);
    return {result, log.lines().empty() ? std::string() : log.lines().back(), log.lines()};
}

bool starts(const std::string& text, const char* with) { return text.rfind(with, 0) == 0; }
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }
bool nothing_kept(const Scratch& scratch) { return !fs::exists(scratch.leap()) || fs::is_empty(scratch.leap()); }

// One device, its folder, and a store on it.
struct Bench {
    Scratch scratch;
    Store store{scratch.leap()};
    Registers registers = registers_of(1);
    std::string id = Store::id(registers);
    fs::path kept(const wchar_t* file) const { return scratch.leap() / id / file; }
};

}  // namespace

TEST(leaptool_swap_after_warning_refuses_before_writing) {
    Bench b;
    FakeLeap leap;
    std::string id;
    CHECK(state(leap, b.store, &id) == "stock new");
    CHECK(id == b.id);
    Options options;
    options.accept = true;
    options.expected_id = Store::id(registers_of(2));
    Log log;
    CHECK(prepare(leap, b.store, options, log) == Result::Refused);
    CHECK(!b.store.accepted(id));
    CHECK(!fs::exists(b.kept(L"registers.bin")));
}

TEST(leaptool_state_names_every_case) {
    Bench b;
    FakeLeap leap;
    leap.before = Seen::Absent;
    CHECK(state(leap, b.store) == "absent");
    leap.before = Seen::Several;
    CHECK(state(leap, b.store) == "several");
    leap.before = Seen::Emitter;
    CHECK(state(leap, b.store) == "emitting");
    leap.before = Seen::Loader;
    CHECK(state(leap, b.store) == "ready");
    leap.the_mark.mark = 0x43;                           // `prepare` looks at the mark, `state` does not
    CHECK(state(leap, b.store) == "ready");
    CHECK(leap.opened == 0);

    leap.before = Seen::Stock;
    leap.opens = false;
    CHECK(state(leap, b.store) == "stock blocked");
    leap.opens = true;
    CHECK(state(leap, b.store) == "stock new");
    for (const auto& [at, value] : {std::pair<int, uint8_t>{0, uint8_t(0x09)}, {2, uint8_t(0x10)}, {3, uint8_t(0x01)}}) {
        Registers other = b.registers;
        other.bytes[size_t(at)] = value;
        leap.readings = {other};
        CHECK_MSG(state(leap, b.store) == "stock unsupported", "byte %d", at);
    }
    Registers second_byte = b.registers;                 // the byte between them is not looked at
    second_byte.bytes[1] = 0x55;
    leap.readings = {second_byte};
    CHECK(state(leap, b.store) == "stock new");
    leap.readings = {b.registers};
    // Asking keeps nothing and writes nothing.
    CHECK(nothing_kept(b.scratch));
    CHECK(leap.asked() == 0);

    CHECK(b.store.accept(b.id, "0.4.1"));
    CHECK(state(leap, b.store) == "stock accepted");
    b.store.fail(b.id, "tried");
    CHECK(state(leap, b.store) == "stock failed");
    leap.readings = {registers_of(2)};                   // another Leap on the same PC has agreed to nothing
    CHECK(state(leap, b.store) == "stock new");
    CHECK(!fs::exists(b.kept(L"registers.bin")) && !fs::exists(b.kept(L"report.txt")));
    CHECK(leap.asked() == 0);
}

TEST(leaptool_no_leap_is_absent) {
    Bench b;
    FakeLeap leap;
    leap.before = Seen::Absent;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Absent && int(ran.result) == 4);
    CHECK(ran.last == "absent");
    CHECK(leap.asked() == 0 && nothing_kept(b.scratch));
}

TEST(leaptool_ready_loader_is_left_alone) {
    Bench b;
    FakeLeap leap;
    leap.before = Seen::Loader;
    Ran ran = run(leap, b.store);
    CHECK(ran.result == Result::Ready && int(ran.result) == 0);
    CHECK(starts(ran.last, "ready"));
    leap.the_mark = {1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x41};   // entered by its own door: no guard to tell of
    ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Ready && starts(ran.last, "ready"));
    leap.before = Seen::Emitter;
    ran = run(leap, b.store);
    CHECK(ran.result == Result::Ready && starts(ran.last, "ready"));
    CHECK(leap.asked() == 0 && leap.opened == 0 && nothing_kept(b.scratch));
}

TEST(leaptool_loader_with_its_mark_is_told) {
    Bench b;
    FakeLeap leap;
    leap.before = Seen::Loader;
    leap.the_mark.mark = 0x43;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed && int(ran.result) == 1);
    CHECK(starts(ran.last, "failed: the mark is still there"));
    CHECK(leap.asked() == 0 && nothing_kept(b.scratch));
}

TEST(leaptool_no_consent_writes_nothing) {
    Bench b;
    FakeLeap leap;
    const Ran ran = run(leap, b.store);
    CHECK(ran.result == Result::NoConsent && int(ran.result) == 3);
    CHECK(starts(ran.last, "no consent"));
    CHECK(leap.asked() == 0);
    CHECK(read_all(b.kept(L"registers.bin")) == as_text(b.registers));
    CHECK(!b.store.accepted(b.id) && !b.store.failed(b.id));
    CHECK(leap.read == 2);
    CHECK(leap.seen() == Seen::Stock);
}

TEST(leaptool_accept_then_prepare) {
    Bench b;
    FakeLeap leap;
    leap.after = {{8, Seen::Loader}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Ready && int(ran.result) == 0);
    CHECK(starts(ran.last, "ready"));
    CHECK(leap.flashed == 1 && leap.flipped == 1 && leap.flash_checked == 0 && leap.flip_checked == 0);
    CHECK(leap.breaches == 0 && leap.right_image && leap.right_registers);
    CHECK(b.store.accepted(b.id) && !b.store.failed(b.id));
    CHECK(has(read_all(b.kept(L"sylc-accepted.txt")), "tool 0.4.1"));
    CHECK(read_all(b.kept(L"registers.bin")) == as_text(b.registers));
    const std::string report = read_all(b.kept(L"report.txt"));
    for (const char* name : {"GCTL_CONTROL", "GCTL_WAKEUP_EN", "GCTL_WAKEUP_POLARITY", "GCTL_WAKEUP_EVENT", "GCTL_FREEZE",
                             "GCTL_WATCHDOG_CS", "GCTL_IOMATRIX", "GCTL_IOPOWER", "GCTL_PLL_CFG", "GCTL_CPU_CLK_CFG",
                             "GCTL_UIB_CORE_CLK", "GCTL_GPIO_FAST_CLK", "GCTL_GPIO_SLOW_CLK", "LPP_POWER", "GPIO_POWER",
                             "UIB_POWER"})
        CHECK_MSG(has(report, name), "%s", name);
    CHECK(has(report, "de240101") && has(report, "00000800") && has(report, "0000000a") && has(report, "824903a2"));
    CHECK(has(report, "as on the reference Leap (16 registers known)"));
    CHECK(has(report, "SyPlayLeap 0.4.1"));
    CHECK(has(report, kImageSha256));
    CHECK(has(report, b.id.c_str()));
    CHECK(has(report, "mark 0x41 'A', guard 1 after 0 polls, started from slot 1"));
    CHECK(has(report, "DEP4") && has(report, "USB started"));
    CHECK(has(report, "the fake Leap was asked to flash") && has(report, "ready"));
    CHECK(leap.clock - leap.flipped_at < 12);

    // Unplugged and plugged in again: the agreement holds, nothing to ask.
    FakeLeap again;
    again.after = {{8, Seen::Loader}};
    const Ran alone = run(again, b.store);
    CHECK(alone.result == Result::Ready && again.flashed == 1 && again.flipped == 1);
}

TEST(leaptool_a_register_unlike_the_reference_is_only_noted) {
    Bench b;
    FakeLeap leap;
    leap.after = {{8, Seen::Loader}};
    leap.control = 0xDE001101u;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Ready);
    const std::string report = read_all(b.kept(L"report.txt"));
    CHECK(has(report, "de001101") && has(report, "reference de240101"));
    CHECK(has(report, "differ from the reference Leap: GCTL_CONTROL"));
    CHECK(!has(report, "as on the reference Leap"));
}

TEST(leaptool_unsupported_firmware_is_refused) {
    Bench b;
    FakeLeap leap;
    Registers other = b.registers;
    other.bytes[1] = 0x00;
    other.bytes[3] = 0x01;                               // 08 00 11 01: the maker's 1.7.1
    leap.readings = {other};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Refused && int(ran.result) == 2);
    CHECK(starts(ran.last, "refused: "));
    CHECK(leap.asked() == 0 && nothing_kept(b.scratch));
}

TEST(leaptool_stock_that_cannot_be_opened_is_blocked) {
    Bench b;
    FakeLeap leap;
    leap.opens = false;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Refused);
    CHECK(starts(ran.last, "refused: close the Leap Motion software"));
    CHECK(leap.asked() == 0 && nothing_kept(b.scratch));
}

TEST(leaptool_two_leaps_are_refused) {
    Bench b;
    FakeLeap leap;
    leap.before = Seen::Several;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Refused);
    CHECK(starts(ran.last, "refused: "));
    CHECK(leap.asked() == 0 && leap.opened == 0 && nothing_kept(b.scratch));
}

TEST(leaptool_no_backup_no_write) {
    {   // nowhere to keep them
        Scratch scratch;
        write_all(scratch.leap(), "a file where the folder should be");
        Store store(scratch.leap());
        FakeLeap leap;
        const Ran ran = run(leap, store, true);
        CHECK(ran.result == Result::Refused && starts(ran.last, "refused: "));
        CHECK(leap.asked() == 0);
    }
    {   // what was kept under this name says something else
        Bench b;
        fs::create_directories(b.scratch.leap() / b.id);
        write_all(b.kept(L"registers.bin"), as_text(registers_of(2)));
        FakeLeap leap;
        const Ran ran = run(leap, b.store, true);
        CHECK(ran.result == Result::Refused && starts(ran.last, "refused: "));
        CHECK(leap.asked() == 0);
        CHECK(read_all(b.kept(L"registers.bin")) == as_text(registers_of(2)));
        CHECK(!b.store.accepted(b.id));
    }
}

TEST(leaptool_two_readings_must_agree) {
    Bench b;
    FakeLeap leap;
    Registers second = b.registers;
    second.bytes[77] ^= 0x04;
    leap.readings = {b.registers, second};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Refused && starts(ran.last, "refused: "));
    CHECK(leap.asked() == 0 && nothing_kept(b.scratch));
}

TEST(leaptool_checks_only_never_writes) {
    Bench b;
    CHECK(b.store.accept(b.id, "0.4.1"));
    FakeLeap leap;
    const Ran ran = run(leap, b.store, false, true);
    CHECK(ran.result == Result::Ready && int(ran.result) == 0);
    CHECK(ran.last == "checks passed: nothing written");
    CHECK(leap.flash_checked == 1 && leap.flip_checked == 1 && leap.flashed == 0 && leap.flipped == 0);
    CHECK(leap.breaches == 0 && leap.right_image && leap.right_registers);
    CHECK(leap.seen() == Seen::Stock && !b.store.failed(b.id));

    // Checks that do not pass are told, and are no failed preparation.
    FakeLeap refusing;
    refusing.flashes = false;
    const Ran refused = run(refusing, b.store, false, true);
    CHECK(refused.result == Result::Failed && starts(refused.last, "failed: "));
    CHECK(refusing.writes() == 0 && refusing.flip_checked == 0 && !b.store.failed(b.id));

    // Without the agreement, not even the checks.
    Bench fresh;
    FakeLeap unasked;
    const Ran none = run(unasked, fresh.store, false, true);
    CHECK(none.result == Result::NoConsent && unasked.asked() == 0);
}

TEST(leaptool_a_write_that_stops_leaves_a_failure_and_can_be_asked_again) {
    Bench b;
    FakeLeap leap;
    leap.flashes = false;
    Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed && int(ran.result) == 1);
    CHECK(starts(ran.last, "failed: "));
    CHECK(leap.flashed == 1 && leap.flipped == 0 && leap.flip_checked == 0);
    CHECK(b.store.failed(b.id));
    CHECK(has(read_all(b.kept(L"report.txt")), ran.last.c_str()));
    CHECK(state(leap, b.store) == "stock failed");

    // Nothing starts again by itself...
    FakeLeap next;
    next.after = {{8, Seen::Loader}};
    ran = run(next, b.store);
    CHECK(ran.result == Result::NoConsent && starts(ran.last, "no consent"));
    CHECK(next.asked() == 0 && b.store.failed(b.id));
    // ...and the player asking again starts from nothing.
    ran = run(next, b.store, true);
    CHECK(ran.result == Result::Ready && starts(ran.last, "ready"));
    CHECK(next.flashed == 1 && next.flipped == 1);
    CHECK(!b.store.failed(b.id) && b.store.accepted(b.id));
}

TEST(leaptool_a_preparation_cut_short_is_not_started_again_alone) {
    for (const auto cut : {FakeLeap::Cut::Write, FakeLeap::Cut::Switch, FakeLeap::Cut::Wait}) {
        Bench b;
        FakeLeap leap;
        leap.cut = cut;
        bool killed = false;
        try { run(leap, b.store, true); } catch (const Killed&) { killed = true; }
        CHECK_MSG(killed && b.store.accepted(b.id) && b.store.failed(b.id), "cut %d", int(cut));

        // The Leap is plugged in again: the player is asked, nothing is written alone.
        FakeLeap next;
        next.after = {{8, Seen::Loader}};
        CHECK_MSG(state(next, b.store) == "stock failed", "cut %d: %s", int(cut), state(next, b.store).c_str());
        const Ran alone = run(next, b.store);
        CHECK_MSG(alone.result == Result::NoConsent && next.asked() == 0, "cut %d", int(cut));
        const Ran asked = run(next, b.store, true);
        CHECK_MSG(asked.result == Result::Ready && !b.store.failed(b.id), "cut %d", int(cut));

        // And one that had always gone well, cut short on a day it starts by itself.
        FakeLeap later;
        later.cut = cut;
        killed = false;
        try { run(later, b.store); } catch (const Killed&) { killed = true; }
        CHECK_MSG(killed && b.store.failed(b.id), "cut %d, alone", int(cut));
    }
}

TEST(leaptool_nothing_is_written_when_a_failure_could_not_be_kept) {
    Bench b;
    CHECK(b.store.accept(b.id, "0.4.1"));
    fs::create_directories(b.kept(L"failed.txt"));       // no file can be written under that name
    FakeLeap leap;
    leap.after = {{8, Seen::Loader}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Refused && int(ran.result) == 2);
    CHECK_MSG(starts(ran.last, "refused: "), "%s", ran.last.c_str());
    CHECK(leap.asked() == 0);
}

TEST(leaptool_checks_only_leaves_the_suspension_as_it_is) {
    Bench b;
    FakeLeap leap;
    CHECK(run(leap, b.store, true, true).result == Result::Ready && !b.store.failed(b.id));
    b.store.fail(b.id, "an earlier try");
    CHECK(run(leap, b.store, true, true).result == Result::Ready && b.store.failed(b.id));
    CHECK(leap.writes() == 0);
}

// The write and the switch both ask this of the device they have just opened.
TEST(leaptool_only_the_leap_whose_registers_were_kept_is_the_one) {
    const Registers kept = registers_of(1);
    CHECK(!not_the_one(kept, kept));
    const char* const why = not_the_one(registers_of(2), kept);     // another Leap, of the very same firmware
    CHECK(supported(registers_of(2)) && why && has(why, "not this Leap's"));
    for (size_t i = 0; i < kept.bytes.size(); ++i) {
        Registers here = kept;
        here.bytes[i] ^= 0x10;
        CHECK_MSG(not_the_one(here, kept), "register %d", int(0x60 + i));
    }
    Registers other = kept;
    other.bytes[3] = 0x01;
    CHECK(has(not_the_one(other, other), "1.7.0"));                 // nor one this was not proven on
}

TEST(leaptool_a_refused_switch_is_a_failure) {
    Bench b;
    FakeLeap leap;
    leap.flips = false;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed && starts(ran.last, "failed: "));
    CHECK(leap.flashed == 1 && leap.flipped == 1 && b.store.failed(b.id));
}

TEST(leaptool_failed_device_is_not_prepared_alone) {
    Bench b;
    CHECK(b.store.accept(b.id, "0.4.1"));
    b.store.fail(b.id, "an earlier try");
    FakeLeap leap;
    leap.after = {{8, Seen::Loader}};
    const Ran ran = run(leap, b.store);
    CHECK(ran.result == Result::NoConsent && starts(ran.last, "no consent"));
    CHECK(leap.asked() == 0 && b.store.failed(b.id));
}

TEST(leaptool_back_to_stock_at_once_says_not_started) {
    Bench b;
    FakeLeap leap;
    leap.after = {{0, Seen::Absent}, {3, Seen::Stock}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed && int(ran.result) == 1);
    CHECK(starts(ran.last, "failed: ") && has(ran.last, "was not started"));
    CHECK(b.store.failed(b.id));
    CHECK(has(read_all(b.kept(L"report.txt")), "was not started"));
    CHECK(state(leap, b.store) == "stock failed");
}

TEST(leaptool_back_to_stock_at_21_s_says_never_reached) {
    Bench b;
    FakeLeap leap;
    leap.after = {{0, Seen::Absent}, {21, Seen::Stock}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed);
    CHECK(starts(ran.last, "failed: ") && has(ran.last, "never reached"));
    CHECK(b.store.failed(b.id));
}

TEST(leaptool_back_to_stock_at_31_s_says_watchdog) {
    Bench b;
    FakeLeap leap;
    leap.after = {{0, Seen::Absent}, {31, Seen::Stock}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed);
    CHECK(starts(ran.last, "failed: ") && has(ran.last, "did not get that far"));
    CHECK(b.store.failed(b.id));
}

TEST(leaptool_a_leap_that_never_left_is_a_failure) {
    Bench b;
    FakeLeap leap;
    leap.after = {{0, Seen::Stock}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed);
    CHECK(starts(ran.last, "failed: ") && has(ran.last, "never restarted"));
    CHECK(b.store.failed(b.id));
}

TEST(leaptool_a_glimpse_of_stock_on_the_way_is_not_a_failure) {
    Bench b;
    FakeLeap leap;
    leap.after = {{0, Seen::Stock}, {0.5, Seen::Absent}, {2, Seen::Stock}, {4, Seen::Absent}, {9, Seen::Loader}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Ready && starts(ran.last, "ready"));
    CHECK(!b.store.failed(b.id));
}

TEST(leaptool_a_late_loader_still_counts) {
    Bench b;
    FakeLeap leap;
    leap.after = {{50, Seen::Loader}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Ready && !b.store.failed(b.id));
}

TEST(leaptool_nothing_after_85_s_is_unknown) {
    Bench b;
    FakeLeap leap;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Unknown && int(ran.result) == 5);
    CHECK(starts(ran.last, "unknown: ") && has(ran.last, "SHUTTER.md"));
    CHECK(b.store.failed(b.id));
    CHECK(leap.clock - leap.flipped_at >= 85 && leap.clock - leap.flipped_at < 90);
    CHECK(has(read_all(b.kept(L"report.txt")), "unknown: "));
}

TEST(leaptool_emitter_first_is_a_success) {
    Bench b;
    FakeLeap leap;
    leap.after = {{9, Seen::Emitter}};
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Ready && starts(ran.last, "ready"));
    CHECK(has(read_all(b.kept(L"report.txt")), "mark not checked"));
    CHECK(!b.store.failed(b.id));
}

TEST(leaptool_mark_not_off_is_a_failure) {
    Bench b;
    FakeLeap leap;
    leap.after = {{8, Seen::Loader}};
    leap.the_mark.mark = 0x43;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Failed && int(ran.result) == 1);
    CHECK(starts(ran.last, "failed: the mark is still there"));
    CHECK(b.store.failed(b.id));
    CHECK(has(read_all(b.kept(L"report.txt")), "mark 0x43 'C'"));

    // The mark off but not by the guard of the second slot: not what was proven.
    Bench other;
    FakeLeap odd;
    odd.after = {{8, Seen::Loader}};
    odd.the_mark = {1, 0, 1, 0, 0x41};
    const Ran strange = run(odd, other.store, true);
    CHECK(strange.result == Result::Failed && starts(strange.last, "failed: "));
    CHECK(other.store.failed(other.id));
}

TEST(leaptool_a_loader_slow_to_answer_is_waited_for) {
    Bench b;
    FakeLeap leap;
    leap.after = {{8, Seen::Loader}};
    leap.mark_answers_from = 9.5;
    const Ran ran = run(leap, b.store, true);
    CHECK(ran.result == Result::Ready && !b.store.failed(b.id));

    Bench other;
    FakeLeap mute;
    mute.after = {{8, Seen::Loader}};
    mute.mark_answers_from = 1e9;
    const Ran never = run(mute, other.store, true);
    CHECK(never.result == Result::Failed && starts(never.last, "failed: "));
    CHECK(other.store.failed(other.id));
}
