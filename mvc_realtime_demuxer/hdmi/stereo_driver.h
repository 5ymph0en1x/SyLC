#pragma once
#include <windows.h>
#include <windowsx.h>
#include <d3d9.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;
constexpr UINT width = 1920, height = 1080, step = 1125, packed = step + height;
constexpr auto color = DXGI_FORMAT_R8G8B8A8_UNORM;
constexpr auto bgra = DXGI_FORMAT_B8G8R8A8_UNORM;
inline void check(HRESULT hr, const char* stage) {
    if (hr != S_OK) {
        printf("ERROR stage=%s status=0x%08lX\n", stage, hr);
        throw std::runtime_error(stage);
    }
}
inline void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// Public ABI from NVIDIA/nvapi nvapi_interface.h, nvapi_lite_stereo.h and
// nvapi.h. Deliberately no global enable, profile or registry API.
struct Nvidia {
    HMODULE dll = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    using Query = void* (__cdecl*)(unsigned);
    Query query = dll ? reinterpret_cast<Query>(GetProcAddress(dll, "nvapi_QueryInterface")) : nullptr;
    template<class... T> auto get(unsigned id) {
        return reinterpret_cast<int(__cdecl*)(T...)>(query ? query(id) : nullptr);
    }
    void* handle = nullptr;
    bool enabled = false, activated = false;
    int status = -1;
    Nvidia() {
        auto init = get<>(0x0150e828);
        if (!init || (status = init()) != 0) { report("Initialize", status); return; }
        auto version = get<unsigned*,char*>(0x2926aaad);
        unsigned number = 0;
        char branch[64]{};
        if (version && !version(&number, branch))
            printf("NV driver=%u.%02u\n",number/100,number%100);
        auto test = get<unsigned char*>(0x348ff8e1);
        unsigned char value = 0;
        status = test ? test(&value) : -1;
        report("Stereo_IsEnabled", status);
        enabled = !status && value;
        printf("NV enabled=%d D3D9=%d D3D11=%d direct=%d eye=%d\n", enabled,
               query(0x1a131e09) != nullptr, query(0x1bc21b66) != nullptr,
               query(0x5e8f0bec) != nullptr, query(0x96eea9f8) != nullptr);
    }
    void report(const char* stage, int code) {
        auto msg = get<int, char*>(0x6c2d048c);
        char name[64]{};
        if (msg) msg(code, name);
        printf("NV %s=%d %s\n", stage, code, name);
    }
    template<class... T> void call(unsigned id, const char* stage, T... args) {
        auto fn = get<T...>(id);
        require(fn != nullptr, stage);
        int rc = fn(args...);
        if (rc) { report(stage, rc); throw std::runtime_error(stage); }
    }
    void direct() {
        require(enabled, "NVIDIA stereo unavailable or disabled");
        call(0x5e8f0bec, "Stereo_SetDriverMode", 2);
    }
    void capabilities(HMONITOR monitor) {
        struct Caps { unsigned version, flags, reserved[3]; };
        auto support = get<HMONITOR, Caps*>(0x296c434d);
        if (!support) return;
        Caps caps{(1u << 16) | sizeof(Caps)};
        int rc = support(monitor,&caps);
        if (rc) report("Stereo_GetStereoSupport",rc);
        else printf("NV exclusive=%u automatic=%u persistent=%u\n",
                    caps.flags&1, (caps.flags>>1)&1, (caps.flags>>2)&1);
    }
    void attach(IUnknown* device) {
        call(0xac7e37f4, "Stereo_CreateHandleFromIUnknown", device, &handle);
        require(handle != nullptr, "no stereo handle");
    }
    bool active() {
        unsigned char value = 0;
        call(0x1fb0bc30, "Stereo_IsActivated", handle, &value);
        return value != 0;
    }
    void activate() {
        if (!active()) call(0xf6a1ad68, "Stereo_Activate", handle);
        activated = true;
    }
    void eye(UINT index) {
        call(0x96eea9f8, "Stereo_SetActiveEye", handle, index ? 1 : 2);
    }
    void detach() {
        if (!handle) return;
        auto off = get<void*>(0x2d68de96);
        auto destroy = get<void*>(0x3a153134);
        if (activated && off) off(handle);
        if (destroy) destroy(handle);
        handle = nullptr;
    }
    ~Nvidia() {
        detach();
        auto unload = get<>(0xd22bdd7e);
        if (unload) unload();
        if (dll) FreeLibrary(dll);
    }
};

struct Display {
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<IDXGIOutput1> output;
    DXGI_OUTPUT_DESC desc{};
    UINT vendor = 0;
    DXGI_MODE_DESC1 stereo{}, mono{};
    UINT disabledCount = 0;
    static double hz(const DXGI_RATIONAL& f) {
        return f.Denominator ? double(f.Numerator) / f.Denominator : 0.;
    }
    static bool cinema(const DXGI_MODE_DESC1& m) {
        double f = hz(m.RefreshRate);
        return m.Width == width && m.Height == height &&
               (m.ScanlineOrdering == DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED ||
                m.ScanlineOrdering == DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE) &&
               (std::abs(f - 24.) < .005 || std::abs(f - 24000./1001.) < .005);
    }
    void modes(UINT flags, double fps, bool diagnostic) {
        UINT n = 0;
        if (FAILED(output->GetDisplayModeList1(color, flags, &n, nullptr)) || !n) return;
        std::vector<DXGI_MODE_DESC1> all(n);
        if (FAILED(output->GetDisplayModeList1(color, flags, &n, all.data()))) return;
        for (auto& m : all) {
            if (!cinema(m)) continue;
            if (diagnostic) { if (m.Stereo) ++disabledCount; continue; }
            auto& candidate = m.Stereo ? stereo : mono;
            if (!candidate.Width || std::abs(hz(m.RefreshRate)-fps) <
                                    std::abs(hz(candidate.RefreshRate)-fps)) candidate = m;
        }
    }
};

inline Display scan(IDXGIFactory2* factory, Nvidia& driver, const wchar_t* name, double fps) {
    printf("DXGI windowedStereo=%d\n", factory->IsWindowedStereoEnabled());
    ComPtr<IDXGIDisplayControl> control;
    if (SUCCEEDED(factory->QueryInterface(IID_PPV_ARGS(&control))))
        printf("DXGI stereoEnabled=%d\n",control->IsStereoEnabled());
    Display result;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (factory->EnumAdapters1(i, &a) != S_OK) break;
        DXGI_ADAPTER_DESC1 ad{};
        if (FAILED(a->GetDesc1(&ad))) continue;
        for (UINT j = 0;; ++j) {
            ComPtr<IDXGIOutput> out;
            if (a->EnumOutputs(j, &out) != S_OK) break;
            Display d;
            if (FAILED(out.As(&d.output)) || FAILED(out->GetDesc(&d.desc)) ||
                !d.desc.AttachedToDesktop) continue;
            d.adapter = a;
            d.vendor = ad.VendorId;
            d.modes(0, fps, false);
            d.modes(DXGI_ENUM_MODES_STEREO, fps, false);
            d.modes(DXGI_ENUM_MODES_STEREO | DXGI_ENUM_MODES_DISABLED_STEREO, fps, true);
            printf("DISPLAY %ls vendor=%04X 1080p mono=%.3f stereo=%.3f stereoIncludingDisabled=%u\n",
                   d.desc.DeviceName, d.vendor, Display::hz(d.mono.RefreshRate),
                   Display::hz(d.stereo.RefreshRate), d.disabledCount);
            if (d.vendor == 0x10de) driver.capabilities(d.desc.Monitor);
            if (name && !_wcsicmp(name, d.desc.DeviceName)) result = d;
        }
    }
    return result;
}
