// Carried over from an earlier project of the author (src/apps/vblank_clock.cpp), 2026-12-19, and changed for films: see
// docs/superpowers/specs/2026-12-19-sortie-lunettes-actives-design.md, 5.2.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "vblank_clock.h"

#include <windows.h>

#include <dxgi1_2.h>
#include <wrl/client.h>

#include <cmath>

using Microsoft::WRL::ComPtr;

namespace sj3d {

double clock_ms() {
    static const double per_ms = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return double(f.QuadPart) / 1000.0;
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return double(c.QuadPart) / per_ms;
}

namespace {

ComPtr<IDXGIOutput> output_of(const std::wstring& device) {
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return {};
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT a = 0; factory->EnumAdapters1(a, &adapter) == S_OK; ++a) {
        ComPtr<IDXGIOutput> output;
        for (UINT o = 0; adapter->EnumOutputs(o, &output) == S_OK; ++o) {
            DXGI_OUTPUT_DESC d;
            if (SUCCEEDED(output->GetDesc(&d)) && d.AttachedToDesktop && device == d.DeviceName)
                return output;
        }
    }
    return {};
}

}  // namespace

VBlankClock::VBlankClock(const wchar_t* device, double nominal_period_ms, double gain) {
    beat_.nominal = nominal_period_ms;
    beat_.gain = gain;
    thread_ = std::thread(&VBlankClock::listen, this, std::wstring(device));
}

std::unique_ptr<VBlankClock> VBlankClock::simulated(double period_ms) {
    std::unique_ptr<VBlankClock> clock(new VBlankClock);
    clock->simulated_ = period_ms;
    clock->began_ = clock_ms();
    clock->listening_ = true;
    return clock;
}

std::unique_ptr<VBlankClock> VBlankClock::divided(const VBlankClock& screen, const BeatOf& of) {
    std::unique_ptr<VBlankClock> clock(new VBlankClock);
    clock->screen_ = &screen;
    clock->of_ = of;
    clock->listening_ = true;
    return clock;
}

VBlankClock::~VBlankClock() {
    quit_ = true;
    if (thread_.joinable()) thread_.join();
}

Beat VBlankClock::now() const {
    if (screen_) return sj3d::divided(screen_->now(), of_);
    if (simulated_ > 0) {
        Beat b;
        b.nominal = b.period = simulated_;
        b.first = began_;
        b.index = (long long)std::floor((clock_ms() - began_) / simulated_);
        b.anchor = b.on_time = began_ + double(b.index) * simulated_;
        b.known = true;
        return b;
    }
    std::lock_guard lock(m_);
    return beat_;
}

void VBlankClock::listen(std::wstring device) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    ComPtr<IDXGIOutput> output;
    double before = 0;
    // Waits in short steps, so that leaving is never long.
    const auto pause = [&](int ms) {
        for (int waited = 0; waited < ms && !quit_; waited += 10) Sleep(10);
    };
    while (!quit_) {
        if (!output) {
            // The screen was unplugged, or the list of screens changed: what was
            // found before no longer answers.
            output = output_of(device);
            listening_ = output != nullptr;
            if (!output) {
                pause(250);
                continue;
            }
        }
        if (FAILED(output->WaitForVBlank())) {
            output.Reset();
            pause(50);
            continue;
        }
        const double at = clock_ms();
        // A screen asleep answers at once: do not spin on it.
        if (at - before < 0.2) Sleep(1);
        before = at;
        std::lock_guard lock(m_);
        beat_.heard(at);
    }
}

}  // namespace sj3d
