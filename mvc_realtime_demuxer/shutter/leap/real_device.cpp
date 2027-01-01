// The real Leap Motion.
//
// On its maker's firmware it is a plain camera: Windows' own driver opens it, a pair of camera settings is a window
// on its registers, and the maker's firmware writes its free slot itself (protocol read in leap-fw, MIT licence).
// Once our loader runs it answers through WinUSB, which Windows binds by itself.
//
// Everything that talks to the device was moved here as it was from the tools that prepared the first Leap, not
// written again: the same registers, the same values, in the same order. What changed is only where the image and
// the kept registers come from (memory, not files) and where the lines go (the log, not the console).
#include "leap/real_device.h"

#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <strmif.h>
#include <bcrypt.h>
#include <cfgmgr32.h>
#include <initguid.h>
#include <winusb.h>
#include <wrl/client.h>

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <string>
#include <vector>

#include "leap/image.h"

namespace sj3d::leaptool {

namespace {

using Microsoft::WRL::ComPtr;
using Say = std::function<void(std::string)>;

DEFINE_GUID(kOurs, 0x6E2B5F0C, 0x3C1D, 0x4B7A, 0x9E, 0x55, 0x5D, 0x2C, 0x1A, 0x7F, 0x3D, 0x60);
constexpr UCHAR kIn = 0xC0;

std::string line(const char* format, ...) {
    char text[256];
    va_list values;
    va_start(values, format);
    std::vsnprintf(text, sizeof text, format, values);
    va_end(values);
    return text;
}

// --- on its maker's firmware: a camera --------------------------------------------------------------------------------

bool ok(HRESULT hr, const char* what, const Say& say) {
    if (SUCCEEDED(hr)) return true;
    say(line("%s: 0x%08lX", what, static_cast<unsigned long>(hr)));
    return false;
}

// Null: no Leap Motion among the cameras, or something else holds it.
ComPtr<IMFMediaSource> open_leap() {
    ComPtr<IMFAttributes> wanted;
    MFCreateAttributes(&wanted, 1);
    wanted->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
    IMFActivate** all = nullptr;
    UINT32 count = 0;
    ComPtr<IMFMediaSource> found;
    if (FAILED(MFEnumDeviceSources(wanted.Get(), &all, &count))) return found;
    for (UINT32 i = 0; i < count; ++i) {
        wchar_t link[512]{};
        all[i]->GetString(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK, link, 512, nullptr);
        _wcslwr_s(link);
        if (!found && wcsstr(link, L"vid_f182")) all[i]->ActivateObject(IID_PPV_ARGS(&found));
        all[i]->Release();
    }
    CoTaskMemFree(all);
    return found;
}

// The register window of the manufacturer's own example: an index in sharpness, its value read from saturation.
bool read_registers(IMFMediaSource* source, uint8_t (&out)[0xA0]) {
    ComPtr<IAMVideoProcAmp> amp;
    if (FAILED(source->QueryInterface(IID_PPV_ARGS(&amp)))) return false;
    for (int i = 0; i < 0xA0; ++i) {
        long value = 0, flags = 0;
        if (FAILED(amp->Set(VideoProcAmp_Sharpness, 0x60 + i, VideoProcAmp_Flags_Manual))) return false;
        Sleep(4);
        if (FAILED(amp->Get(VideoProcAmp_Saturation, &value, &flags))) return false;
        out[i] = static_cast<uint8_t>(value);
    }
    return true;
}

bool write_register(IAMVideoProcAmp* amp, int index, uint8_t value) {
    // Only the handshake's own registers: a neighbour, 0x28, erases the firmware.
    if (!((index >= 0x10 && index <= 0x13) || (index >= 0x20 && index <= 0x27) || (index >= 0x2C && index <= 0x2F))) return false;
    if (FAILED(amp->Set(VideoProcAmp_Sharpness, index, VideoProcAmp_Flags_Manual))) return false;
    return SUCCEEDED(amp->Set(VideoProcAmp_Saturation, value, VideoProcAmp_Flags_Manual));
}

bool read_register(IAMVideoProcAmp* amp, int index, uint8_t& out) {
    long value = 0, flags = 0;
    if (FAILED(amp->Set(VideoProcAmp_Sharpness, index, VideoProcAmp_Flags_Manual))) return false;
    Sleep(4);
    if (FAILED(amp->Get(VideoProcAmp_Saturation, &value, &flags))) return false;
    out = static_cast<uint8_t>(value);
    return true;
}

// Firmware 1.7.0 gives no picture before this handshake; 1.7.1 does without. Order and values from leap-fw (MIT licence).
bool shake_hands(IMFMediaSource* source) {
    ComPtr<IAMVideoProcAmp> amp;
    if (FAILED(source->QueryInterface(IID_PPV_ARGS(&amp)))) return false;
    uint8_t message[20]{}, hash[20]{}, answer[12]{};
    for (int i = 0; i < 14; ++i) {
        if (!read_register(amp.Get(), i, message[i])) return false;
        if (!message[i]) break;
    }
    message[14] = 'p';
    message[15] = 's';
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    uint32_t challenge = static_cast<uint32_t>(now.QuadPart * 2654435761u) | 0x8000u;
    memcpy(message + 16, &challenge, 4);
    if (BCryptHash(BCRYPT_SHA1_ALG_HANDLE, nullptr, 0, message, sizeof(message), hash, sizeof(hash)) != 0) return false;
    uint32_t mixed;
    memcpy(&mixed, hash, 4);
    mixed ^= 0x08423430u;
    for (int i = 0; i < 4; ++i) if (!write_register(amp.Get(), 0x10 + i, message[16 + i])) return false;
    for (int i = 0; i < 4; ++i) if (!write_register(amp.Get(), 0x2C + i, uint8_t(mixed >> (8 * i)))) return false;
    for (int i = 0; i < 12; ++i) if (!read_register(amp.Get(), 0x14 + i, answer[i])) return false;
    for (int i = 0; i < 8; ++i) if (!write_register(amp.Get(), 0x20 + i, hash[12 + i])) return false;
    return memcmp(answer, hash, 12) == 0;
}

// --- the flash -------------------------------------------------------------------------------------------------------
// The maker's firmware writes its free slot itself (protocol read in leap-fw, MIT licence): four registers ask for the
// erasing, the image follows word by word as a camera setting, and the checksum is verified before the slot counts.
bool command(IAMVideoProcAmp* amp, uint32_t magic) {
    for (int i = 0; i < 4; ++i) {
        if (FAILED(amp->Set(VideoProcAmp_Sharpness, 0x28 + i, VideoProcAmp_Flags_Manual))) return false;
        if (FAILED(amp->Set(VideoProcAmp_Saturation, long(magic >> (8 * i) & 0xFF), VideoProcAmp_Flags_Manual))) return false;
    }
    return true;
}

// Before the write and before the switch alike, asked of the source that is then acted on: between the two, another
// Leap may have been plugged in.
bool this_is_the_one(IMFMediaSource* source, const Registers& kept, const Say& say) {
    uint8_t read[0xA0]{};
    if (!read_registers(source, read)) { say("its registers cannot be read: refused"); return false; }
    Registers here;
    std::memcpy(here.bytes.data(), read, sizeof read);
    say(line("slot in use 0x%02X, firmware %02X %02X", read[0], read[2], read[3]));
    if (const char* why = not_the_one(here, kept)) { say(std::string(why) + ": refused"); return false; }
    return true;
}

bool flash(std::span<const uint8_t> given, const Registers& kept, bool for_good, const Say& say) {
    std::vector<uint8_t> image(given.begin(), given.end());
    if (!sound(image)) { say("the image is not sound: refused"); return false; }
    image.resize((image.size() + 255) / 256 * 256, 0xFF);
    image[0] = 0xFF;                                                  // the maker's firmware marks the slot itself, last
    ComPtr<IMFMediaSource> source = open_leap();
    if (!source) { say("no Leap Motion found"); return false; }
    const auto closed = [&](bool result) { source->Shutdown(); return result; };
    ComPtr<IAMVideoProcAmp> amp;
    ComPtr<IAMCameraControl> cam;
    if (!ok(source->QueryInterface(IID_PPV_ARGS(&amp)), "settings", say) || !ok(source->QueryInterface(IID_PPV_ARGS(&cam)), "camera", say)) return closed(false);
    if (!this_is_the_one(source.Get(), kept, say)) return closed(false);
    if (!shake_hands(source.Get())) { say("handshake refused"); return closed(false); }
    say(line("image sound, %zu bytes for the free slot (0x010000)", image.size()));
    if (!for_good) { say("nothing written: checks only"); return closed(true); }
    if (!command(amp.Get(), 0xE2817DA6u)) { say("the erasing was refused"); return closed(false); }
    uint8_t ready = 0;
    const ULONGLONG start = GetTickCount64();
    while (GetTickCount64() - start < 20000 && !(read_register(amp.Get(), 0x28, ready) && ready == 0xFF)) Sleep(10);
    if (ready != 0xFF) { say("the erasing never ended; the maker's slot is untouched"); return closed(false); }
    say(line("free slot erased in %.1f s; writing", double(GetTickCount64() - start) / 1000));
    const ULONGLONG began = GetTickCount64();
    for (size_t at = 0; at < image.size(); at += 2) {
        const HRESULT hr = cam->Set(CameraControl_Focus, image[at] | image[at + 1] << 8, CameraControl_Flags_Manual);
        if (FAILED(hr) && at + 2 < image.size()) { say(line("stopped at %zu bytes: 0x%08lX; the maker's slot is untouched", at, (unsigned long)hr)); return closed(false); }
        if ((at + 2) % 16384 == 0 || at + 2 == image.size()) say(line("  %zu of %zu bytes, %.0f s", at + 2, image.size(), double(GetTickCount64() - began) / 1000));
    }
    Sleep(200);
    source->Shutdown();
    say("written");
    return true;
}

bool flip(const Registers& kept, bool for_good, const Say& say) {
    ComPtr<IMFMediaSource> source = open_leap();
    if (!source) { say("no Leap Motion found"); return false; }
    const auto closed = [&](bool result) { source->Shutdown(); return result; };
    ComPtr<IAMVideoProcAmp> amp;
    if (!ok(source->QueryInterface(IID_PPV_ARGS(&amp)), "settings", say) || !this_is_the_one(source.Get(), kept, say)) return closed(false);
    if (!shake_hands(source.Get())) { say("handshake refused"); return closed(false); }
    if (!for_good) { say("nothing done: checks only"); return closed(true); }
    amp->Set(VideoProcAmp_Sharpness, 0x30, VideoProcAmp_Flags_Manual);
    amp->Set(VideoProcAmp_Saturation, 2, VideoProcAmp_Flags_Manual);   // its flash bus, asleep since the start: woken first
    command(amp.Get(), 0x91F15151u);
    say("asked to start from the other slot");
    // As the tool this comes from, which left at once: the device is restarting, nothing more is asked of it, not
    // even to close.
    return true;
}

// --- once our loader runs: WinUSB ------------------------------------------------------------------------------------

class Leap {
public:
    ~Leap() { close(); }
    void close() {
        if (usb_) WinUsb_Free(usb_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        usb_ = nullptr; file_ = INVALID_HANDLE_VALUE;
    }
    // waits for it to appear: it comes back under another name each time a program starts
    bool open(uint16_t product, DWORD patience_ms) {
        const ULONGLONG end = GetTickCount64() + patience_ms;
        do {
            ULONG size = 0;
            if (CM_Get_Device_Interface_List_SizeW(&size, const_cast<GUID*>(&kOurs), nullptr, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) == CR_SUCCESS && size > 1) {
                std::vector<wchar_t> list(size);
                if (CM_Get_Device_Interface_ListW(const_cast<GUID*>(&kOurs), nullptr, list.data(), size, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) == CR_SUCCESS)
                    for (const wchar_t* path = list.data(); *path; path += wcslen(path) + 1)
                        if (take(path, product)) return true;
            }
            Sleep(50);
        } while (GetTickCount64() < end);
        return false;
    }
    bool ask(UCHAR type, UCHAR request, uint32_t value, void* data, USHORT length) {
        WINUSB_SETUP_PACKET p{ type, request, USHORT(value), USHORT(value >> 16), length };
        ULONG done = 0;
        return WinUsb_ControlTransfer(usb_, p, static_cast<PUCHAR>(data), length, &done, nullptr) && done == length;
    }

private:
    bool take(const wchar_t* path, uint16_t product) {
        close();
        file_ = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        if (file_ == INVALID_HANDLE_VALUE || !WinUsb_Initialize(file_, &usb_)) { close(); return false; }
        USB_DEVICE_DESCRIPTOR d{};
        ULONG got = 0;
        if (!WinUsb_GetDescriptor(usb_, USB_DEVICE_DESCRIPTOR_TYPE, 0, 0, reinterpret_cast<PUCHAR>(&d), sizeof(d), &got) || d.idVendor != 0xF182 || (product && d.idProduct != product)) {
            close();
            return false;
        }
        ULONG patience = 1000;
        WinUsb_SetPipePolicy(usb_, 0, PIPE_TRANSFER_TIMEOUT, sizeof(patience), &patience);
        return true;
    }
    HANDLE file_ = INVALID_HANDLE_VALUE;
    WINUSB_INTERFACE_HANDLE usb_ = nullptr;
};

// --- the Leap Motion of this PC --------------------------------------------------------------------------------------

class RealLeap : public Device {
public:
    RealLeap() {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        MFStartup(MF_VERSION);
        QueryPerformanceFrequency(&frequency_);
        QueryPerformanceCounter(&began_);
    }
    ~RealLeap() override { close_stock(); }

    // One identifier for each device of the maker; the interfaces of a composite one (&MI_) are not other devices.
    Seen seen() override {
        constexpr ULONG kUsbHere = CM_GETIDLIST_FILTER_ENUMERATOR | CM_GETIDLIST_FILTER_PRESENT;
        std::vector<wchar_t> list;
        for (int tries = 0;; ++tries) {                               // the list may grow between the two calls
            ULONG size = 0;
            if (CM_Get_Device_ID_List_SizeW(&size, L"USB", kUsbHere) != CR_SUCCESS || size < 2) return Seen::Absent;
            list.assign(size, L'\0');
            const CONFIGRET got = CM_Get_Device_ID_ListW(L"USB", list.data(), size, kUsbHere);
            if (got == CR_SUCCESS) break;
            if (got != CR_BUFFER_SMALL || tries == 3) return Seen::Absent;
        }
        int count = 0;
        Seen what = Seen::Absent;
        for (const wchar_t* id = list.data(); *id; id += std::wcslen(id) + 1) {
            std::wstring upper(id);
            for (wchar_t& c : upper) c = wchar_t(std::towupper(c));
            if (upper.find(L"VID_F182") == std::wstring::npos || upper.find(L"&MI_") != std::wstring::npos) continue;
            ++count;
            what = upper.find(L"PID_0B00") != std::wstring::npos   ? Seen::Loader
                   : upper.find(L"PID_0B01") != std::wstring::npos ? Seen::Emitter
                                                                   : Seen::Stock;
        }
        return count > 1 ? Seen::Several : what;
    }

    bool open_stock() override {
        close_stock();
        source_ = open_leap();
        return source_ != nullptr;
    }
    bool registers(Registers& out) override {
        uint8_t read[0xA0]{};
        if (!source_ || !read_registers(source_.Get(), read)) return false;
        std::memcpy(out.bytes.data(), read, sizeof read);
        return true;
    }
    void close_stock() override {
        if (source_) source_->Shutdown();
        source_.Reset();
    }

    bool flash(std::span<const uint8_t> image, const Registers& kept, bool for_good, Log& log) override {
        return leaptool::flash(image, kept, for_good, [&](std::string said) { log.say(now(), std::move(said)); });
    }
    bool flip(const Registers& kept, bool for_good, Log& log) override {
        return leaptool::flip(kept, for_good, [&](std::string said) { log.say(now(), std::move(said)); });
    }

    bool mark(Mark& out) override {
        uint32_t m[5]{};                           // MarkState of the firmware's garde.h
        if (!ask_loader(0xB8, 0, m, sizeof(m))) return false;
        out = Mark{m[0], m[1], m[2], m[3], m[4]};
        return true;
    }
    bool found(std::array<uint32_t, 16>& out) override { return ask_loader(0xB9, 0, out.data(), USHORT(sizeof(uint32_t) * out.size())); }
    bool memory(uint32_t address, std::span<uint8_t> out) override { return ask_loader(0xA0, address, out.data(), USHORT(out.size())); }

    double now() override {
        LARGE_INTEGER at;
        QueryPerformanceCounter(&at);
        return double(at.QuadPart - began_.QuadPart) / double(frequency_.QuadPart);
    }
    void wait(double seconds) override { Sleep(DWORD(seconds * 1000)); }

private:
    // Only ever reads from the loader. A failure closes: what comes back later is another device to Windows.
    bool ask_loader(UCHAR request, uint32_t value, void* data, USHORT length) {
        if (!joined_) joined_ = loader_.open(0x0B00, 1500);
        if (!joined_) return false;
        if (loader_.ask(kIn, request, value, data, length)) return true;
        loader_.close();
        joined_ = false;
        return false;
    }

    ComPtr<IMFMediaSource> source_;
    Leap loader_;
    bool joined_ = false;
    LARGE_INTEGER frequency_{}, began_{};
};

}  // namespace

std::unique_ptr<Device> real_leap() { return std::make_unique<RealLeap>(); }

}  // namespace sj3d::leaptool
