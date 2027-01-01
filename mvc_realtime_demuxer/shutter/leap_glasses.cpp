// Carried over from an earlier project of the author (src/apps/leap_glasses.cpp), 2026-12-19, and changed for films: see
// docs/superpowers/specs/2026-12-19-sortie-lunettes-actives-design.md, 5.2.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "leap_glasses.h"

#include <windows.h>

#include <cfgmgr32.h>
#include <winusb.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cwchar>
#include <fstream>
#include <iterator>
#include <vector>

#include "vblank_clock.h"

namespace sj3d {

static_assert(sizeof(LeapState) == 40 && sizeof(LeapBeat) == 24, "as the emitter lays them out");

// --- the beat ----------------------------------------------------------------------

double LeapPilot::step(const Beat& glasses, const std::function<double()>& clock) {
    const double began = clock();
    const bool wanted = glasses.fresh(began);
    const double shut_left = shut_left_at(glasses);
    if (!wanted) {
        told_at_ = 0;   // it goes dark by itself when it is told nothing
    } else if (beating()) {
        // A question that comes in while an order is due would make it late: they are
        // only asked in the long stretch between two pairs of orders.
        const double half = glasses.period * 0.5, quiet = kDark + 1.1, over = half - 2.5;
        double into = std::fmod(began - shut_left, half);
        if (into < 0) into += half;
        if (into < quiet) return quiet - into;
        if (into > over) return half - into + quiet;
    }
    const auto lost = [this] {
        told_at_ = 0;
        clocks_ = {};
        return -1.0;
    };
    const double asked = clock();
    if (!link_.read(state_)) return lost();
    clocks_.heard({asked, clock(), double(state_.now)});
    const double now = clock();
    if (wanted && glasses.first != first_) {   // heard for the first time, or caught again
        first_ = glasses.first;
        since_ = now;
        from_index_ = -1;
    }
    if (wanted && from_index_ < 0 && now - since_ >= 500) {
        from_ = glasses.anchor;
        from_index_ = glasses.index;
    }
    const bool measured = from_index_ >= 0 && glasses.anchor - from_ >= 1500;
    if (wanted && clocks_.known() && (beating() ? now - told_at_ > 250 : measured)) {
        const double length = measured ? (glasses.anchor - from_) / double(glasses.index - from_index_) : glasses.period;
        const double period = length * clocks_.rate(), place = clocks_.ticks_at(shut_left);
        // Where the beat after this one begins, as the Leap has it, and how far from it
        // the screen would have it.
        const double next = beating() ? start_ + (std::floor((clocks_.ticks_at(now) - start_) / beat_) + 1) * beat_ : 0;
        const double off = beating() ? std::remainder(place - next, period) : 0;
        if (beating() && std::abs(off) < 0.5 * clocks_.rate()) {
            const double hair = 0.0015 * clocks_.rate(), more = std::clamp(off / 120, -hair, hair);
            steady_ += 0.02 * more;       // what is always left to make up for was its length
            beat_ = steady_ + more;       // made up for in two seconds or so
            start_ = next;
        } else {
            start_ = place;
            beat_ = steady_ = period;
        }
        LeapBeat beat = {};
        beat.anchor = uint64_t(std::llround(start_));
        beat.beat = uint64_t(beat_ * 4294967296.0);
        beat.dark = uint32_t(std::lround(kDark * clocks_.rate()));
        beat.leds = 7;
        if (!link_.send(beat)) return lost();
        told_at_ = now;
    }
    return beating() ? 40 : 5;
}

// --- the thread --------------------------------------------------------------------

LeapGlasses::LeapGlasses(std::unique_ptr<LeapLink> link, std::function<Beat()> glasses)
    : link_(std::move(link)), glasses_(std::move(glasses)), thread_(&LeapGlasses::run, this) {}

LeapGlasses::~LeapGlasses() {
    quit_ = true;
    thread_.join();
}

LeapGlasses::Told LeapGlasses::told() const {
    std::lock_guard lock(m_);
    return told_;
}

void LeapGlasses::run() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    // Waits in short steps, so that leaving is never long.
    const auto pause = [this](double ms) {
        const double end = clock_ms() + ms;
        for (double left = ms; left > 0.2 && !quit_; left = end - clock_ms()) Sleep(DWORD(std::clamp(left, 1.0, 20.0)));
    };
    while (!quit_) {
        if (const LeapLack lack = link_->find(quit_); lack != LeapLack::None) {
            {
                std::lock_guard lock(m_);
                told_ = {};
                told_.lack = lack;
            }
            pause(500);
            continue;
        }
        LeapPilot pilot(*link_);
        bool first = true;
        uint32_t sent = 0, skipped = 0;
        for (double wait = 0; !quit_;) {
            wait = pilot.step(glasses_(), clock_ms);
            if (wait < 0) break;
            const LeapState& s = pilot.state();
            if (first && s.ticks_per_s) sent = s.sent, skipped = s.skipped, first = false;
            {
                std::lock_guard lock(m_);
                told_ = {true, pilot.beating(), LeapLack::None, (long long)(s.sent - sent), (long long)(s.skipped - skipped),
                         pilot.clocks().doubt_us(), pilot.clocks().spread_us()};
            }
            *followed_ = pilot.beating();
            pause(wait);
        }
        *followed_ = false;
        if (quit_) link_->send({});   // dark
        std::lock_guard lock(m_);
        told_ = {};
        told_.lack = LeapLack::Broken;
    }
}

// --- USB ---------------------------------------------------------------------------

namespace {

// Asked of Windows by our programs in the Leap (socle.c): it binds WinUSB by itself.
constexpr GUID kOurs = {0x6E2B5F0C, 0x3C1D, 0x4B7A, {0x9E, 0x55, 0x5D, 0x2C, 0x1A, 0x7F, 0x3D, 0x60}};
constexpr USHORT kMaker = 0xF182, kLoader = 0x0B00, kEmitter = 0x0B01;
constexpr UCHAR kOut = 0x40, kIn = 0xC0, kMemory = 0xA0, kState = 0xB0, kBeat = 0xB1;
// Earlier ones sent their orders with the LEDs dark.
constexpr uint32_t kFirstThatShines = 5;

class LeapOverUsb : public LeapLink {
public:
    explicit LeapOverUsb(std::filesystem::path program) : program_(std::move(program)) {}
    ~LeapOverUsb() override { close(); }

    LeapLack find(const std::atomic<bool>& stop) override {
        if (usb_) return LeapLack::None;
        LeapState s;
        if (open(kEmitter)) {
            if (read(s) && s.version >= kFirstThatShines) return LeapLack::None;
            close();
            return LeapLack::Broken;
        }
        // Both applications leave the loader to the tool until the start
        // mark and the guard have been checked. The mutex is shared with SyPlay3D.
        const HANDLE tool = OpenMutexW(SYNCHRONIZE, FALSE, L"Local\\SyPlay3D-LeapTool");
        const bool preparing = tool != nullptr || GetLastError() == ERROR_ACCESS_DENIED;
        if (tool) CloseHandle(tool);
        if (preparing && plugged_in(L"VID_F182&PID_0B00")) return LeapLack::Preparing;
        if (!preparing && open(kLoader)) {
            const LeapLack loaded = load(stop);
            close();
            if (loaded != LeapLack::None) return loaded;
            for (int i = 0; i < 60 && !stop; ++i, Sleep(50))
                if (open(kEmitter) && read(s)) return LeapLack::None;
            close();
            return LeapLack::Broken;
        }
        if (plugged_in(L"VID_F182&PID_0B01") || plugged_in(L"VID_F182&PID_0B00")) return LeapLack::Taken;
        return plugged_in(L"VID_F182&PID_0003") ? LeapLack::MakersOwn : LeapLack::Absent;
    }
    bool read(LeapState& state) override { return ask(kIn, kState, 0, &state, sizeof state); }
    bool send(const LeapBeat& beat) override {
        LeapBeat copy = beat;
        return ask(kOut, kBeat, 0, &copy, sizeof copy);
    }

private:
    void close() {
        if (usb_) WinUsb_Free(usb_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        usb_ = nullptr;
        file_ = INVALID_HANDLE_VALUE;
    }
    // Any failure closes: what comes back after unplugging is another device to Windows.
    bool ask(UCHAR type, UCHAR request, uint32_t value, void* data, USHORT length) {
        if (!usb_) return false;
        const WINUSB_SETUP_PACKET packet = {type, request, USHORT(value), USHORT(value >> 16), length};
        ULONG done = 0;
        if (WinUsb_ControlTransfer(usb_, packet, static_cast<PUCHAR>(data), length, &done, nullptr) && done == length) return true;
        close();
        return false;
    }
    bool open(USHORT product) {
        close();
        GUID ours = kOurs;
        ULONG size = 0;
        if (CM_Get_Device_Interface_List_SizeW(&size, &ours, nullptr, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS || size < 2) return false;
        std::vector<wchar_t> list(size);
        if (CM_Get_Device_Interface_ListW(&ours, nullptr, list.data(), size, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS) return false;
        for (const wchar_t* path = list.data(); *path; path += std::wcslen(path) + 1) {
            file_ = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                FILE_FLAG_OVERLAPPED, nullptr);
            USB_DEVICE_DESCRIPTOR d = {};
            ULONG got = 0, patience = 300;
            if (file_ != INVALID_HANDLE_VALUE && WinUsb_Initialize(file_, &usb_) &&
                WinUsb_GetDescriptor(usb_, USB_DEVICE_DESCRIPTOR_TYPE, 0, 0, reinterpret_cast<PUCHAR>(&d), sizeof d, &got) &&
                d.idVendor == kMaker && d.idProduct == product) {
                WinUsb_SetPipePolicy(usb_, 0, PIPE_TRANSFER_TIMEOUT, sizeof patience, &patience);
                return true;
            }
            close();
        }
        return false;
    }
    // Into its memory, each piece read back, then started. Nothing goes to its flash.
    LeapLack load(const std::atomic<bool>& stop) {
        std::ifstream in(program_, std::ios::binary);
        const std::vector<char> image{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        const auto word = [&](size_t at) {
            uint32_t w = 0;
            if (at + 4 <= image.size()) std::memcpy(&w, &image[at], 4);
            return w;
        };
        if (image.size() < 16 || image[1] != 'Y') return LeapLack::NoProgram;
        uint32_t sum = 0;
        for (size_t at = 4;;) {   // whole and sound before its first byte goes
            const uint32_t words = word(at);
            at += 8;
            if (at + 4 > image.size()) return LeapLack::NoProgram;
            if (!words) {
                if (word(at) != sum) return LeapLack::NoProgram;
                break;
            }
            if (words > (image.size() - at) / 4) return LeapLack::NoProgram;
            for (uint32_t i = 0; i < words; ++i, at += 4) sum += word(at);
        }
        for (size_t at = 4;;) {
            const uint32_t words = word(at), address = word(at + 4);
            at += 8;
            if (!words) return ask(kOut, kMemory, address, nullptr, 0) ? LeapLack::None : LeapLack::Broken;
            for (uint32_t done = 0; done < 4 * words;) {
                if (stop) return LeapLack::Broken;   // nothing was started: it still waits for a program
                char piece[2048], back[2048];
                const USHORT part = USHORT((std::min<uint32_t>)(sizeof piece, 4 * words - done));
                std::memcpy(piece, &image[at + done], part);
                if (!ask(kOut, kMemory, address + done, piece, part) || !ask(kIn, kMemory, address + done, back, part) ||
                    std::memcmp(piece, back, part))
                    return LeapLack::Broken;
                done += part;
            }
            at += 4ull * words;
        }
    }
    static bool plugged_in(const wchar_t* which) {
        constexpr ULONG kUsbHere = CM_GETIDLIST_FILTER_ENUMERATOR | CM_GETIDLIST_FILTER_PRESENT;
        ULONG size = 0;
        if (CM_Get_Device_ID_List_SizeW(&size, L"USB", kUsbHere) != CR_SUCCESS || size < 2) return false;
        std::vector<wchar_t> list(size);
        if (CM_Get_Device_ID_ListW(L"USB", list.data(), size, kUsbHere) != CR_SUCCESS) return false;
        for (const wchar_t* id = list.data(); *id; id += std::wcslen(id) + 1)
            if (std::wcsstr(id, which)) return true;
        return false;
    }

    std::filesystem::path program_;
    HANDLE file_ = INVALID_HANDLE_VALUE;
    WINUSB_INTERFACE_HANDLE usb_ = nullptr;
};

}  // namespace

std::unique_ptr<LeapLink> leap_over_usb(std::filesystem::path program) {
    return std::make_unique<LeapOverUsb>(std::move(program));
}

}  // namespace sj3d
