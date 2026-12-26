#include "sequential_output.h"

#include <timeapi.h>

#include <algorithm>
#include <cmath>

namespace sj3d {

namespace {
const float kBlack[4] = {0, 0, 0, 1};

double qpc_per_ms() {
    static const double per_ms = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return double(f.QuadPart) / 1000.0;
    }();
    return per_ms;
}
}  // namespace

SequentialOutput::SequentialOutput(ID3D11Device* engine, HWND window, int width, int height,
                                   std::shared_ptr<VBlankClock> oled, std::shared_ptr<VBlankClock> clock,
                                   const Shutter& shutter, double picture_ms, bool swap_eyes,
                                   std::function<bool()> followed, bool hdr, int ahead, bool by_opening)
    : width_(width), height_(height), ahead_(std::clamp(ahead, 1, kMostAhead)), by_opening_(by_opening), oled_(std::move(oled)), clock_(std::move(clock)),
      followed_(std::move(followed)), slots_(PairQueue::places_for(picture_ms)), film_(picture_ms, by_opening), swap_eyes_(swap_eyes), shutter_(clamped(shutter)) {
    if (width <= 0 || height <= 0 || !oled_ || !clock_) throw GpuError("sequential output: no screen or no clock");
    // On the renderer's card: shared textures only open on the card that made them.
    ComPtr<IDXGIDevice> theirs;
    ComPtr<IDXGIAdapter> adapter;
    check(engine->QueryInterface(IID_PPV_ARGS(&theirs)), "sequential output: renderer's device");
    check(theirs->GetAdapter(&adapter), "sequential output: renderer's card");
    check(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION,
                            &device_, nullptr, &ctx_),
          "sequential output: device");
    // Ahead of the film's drawing on the card: a refresh does not wait.
    ComPtr<IDXGIDevice1> ours;
    check(device_.As(&ours), "sequential output: device");
    for (int priority = 7; priority > 0; --priority)
        if (SUCCEEDED(ours->SetGPUThreadPriority(priority))) {
            priority_ = priority;
            break;
        }

    // A few pictures wait in line, each made for the refresh it will be seen at: the card may
    // then be late with one without the screen going without it.
    ComPtr<IDXGIFactory2> factory;
    check(adapter->GetParent(IID_PPV_ARGS(&factory)), "sequential output: factory");
    DXGI_SWAP_CHAIN_DESC1 d = {};
    d.Width = UINT(width);
    d.Height = UINT(height);
    d.Format = picture_format(hdr);
    d.SampleDesc.Count = 1;
    d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    d.BufferCount = UINT(ahead_ + 1);
    d.Scaling = DXGI_SCALING_NONE;
    d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    d.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    d.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    ComPtr<IDXGISwapChain1> made;
    check(factory->CreateSwapChainForHwnd(device_.Get(), window, &d, nullptr, nullptr, &made),
          "sequential output: swap chain");
    factory->MakeWindowAssociation(window, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);
    check(made.As(&chain_), "sequential output: swap chain");
    if (hdr) {
        ComPtr<IDXGISwapChain3> coloured;
        check(made.As(&coloured), "sequential output: HDR");
        constexpr DXGI_COLOR_SPACE_TYPE kLight = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;   // scRGB
        UINT support = 0;
        check(coloured->CheckColorSpaceSupport(kLight, &support), "sequential output: HDR");
        if (!(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT))
            throw GpuError("sequential output: the screen does not take HDR pictures");
        check(coloured->SetColorSpace1(kLight), "sequential output: HDR");
    }
    check(chain_->SetMaximumFrameLatency(UINT(ahead_)), "sequential output: frame latency");
    chain_.As(&media_);
    check(chain_->GetBuffer(0, IID_PPV_ARGS(&back_)), "sequential output: back buffer");
    check(device_->CreateRenderTargetView(back_.Get(), nullptr, &view_), "sequential output: view");
    D3D11_TEXTURE2D_DESC back = {};
    back_->GetDesc(&back);
    back_width_ = int(back.Width);
    back_height_ = int(back.Height);

    D3D11_TEXTURE2D_DESC t = {};
    t.Width = UINT(width);
    t.Height = UINT(height);
    t.MipLevels = t.ArraySize = 1;
    t.Format = d.Format;
    t.SampleDesc.Count = 1;
    t.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    t.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
    ComPtr<ID3D11DeviceContext> theirs_ctx;
    engine->GetImmediateContext(&theirs_ctx);
    for (int slot = 0; slot < slots_.slots(); ++slot)
        for (int side = 0; side < 2; ++side) {
            check(engine->CreateTexture2D(&t, nullptr, &written_[slot][side]), "sequential output: pair");
            check(engine->CreateRenderTargetView(written_[slot][side].Get(), nullptr, &target_[slot][side]),
                  "sequential output: pair");
            theirs_ctx->ClearRenderTargetView(target_[slot][side].Get(), kBlack);
            ComPtr<IDXGIResource> shared;
            HANDLE handle = nullptr;
            check(written_[slot][side].As(&shared), "sequential output: pair");
            check(shared->GetSharedHandle(&handle), "sequential output: pair");
            check(device_->OpenSharedResource(handle, IID_PPV_ARGS(&read_[slot][side])),
                  "sequential output: shared pair");
            check(device_->CreateShaderResourceView(read_[slot][side].Get(), nullptr, &read_view_[slot][side]),
                  "sequential output: shared pair");
        }
    theirs_ctx->Flush();
    light_ = std::make_unique<EyeLight>(device_.Get(), hdr);

    // The card tells the presenter by itself which pairs it has finished.
    ComPtr<ID3D11Device5> theirs5, ours5;
    HANDLE finished = nullptr;
    check(engine->QueryInterface(IID_PPV_ARGS(&theirs5)), "sequential output: renderer's fence");
    check(theirs_ctx.As(&theirs4_), "sequential output: renderer's fence");
    check(device_.As(&ours5), "sequential output: fence");
    check(theirs5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&finished_)),
          "sequential output: renderer's fence");
    check(finished_->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &finished),
          "sequential output: renderer's fence");
    const HRESULT opened = ours5->OpenSharedFence(finished, IID_PPV_ARGS(&finished_here_));
    CloseHandle(finished);
    check(opened, "sequential output: shared fence");
    check(ctx_.As(&ours4_), "sequential output: fence");
    check(ours5->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(&drawn_)), "sequential output: fence");

    ready_ = chain_->GetFrameLatencyWaitableObject();
    wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ready_ || !wake_) {
        for (const HANDLE h : {ready_, wake_})
            if (h) CloseHandle(h);
        throw GpuError("sequential output: no event");
    }
    timeBeginPeriod(1);
    thread_ = std::thread(&SequentialOutput::run, this);
}

SequentialOutput::~SequentialOutput() {
    quit_ = true;
    SetEvent(wake_);
    if (thread_.joinable()) thread_.join();
    timeEndPeriod(1);
    for (const HANDLE h : {ready_, wake_}) CloseHandle(h);
}

int SequentialOutput::open_pair(ID3D11RenderTargetView* eyes[2]) {
    if (failed_) return -1;
    const int slot = slots_.take();
    if (slot < 0) {
        ++refused_;
        return -1;
    }
    const int left = swap_eyes_ ? 1 : 0;
    eyes[0] = target_[slot][left].Get();
    eyes[1] = target_[slot][1 - left].Get();
    return slot;
}

void SequentialOutput::give_pair(ID3D11DeviceContext* ctx, int slot, bool dated, double pts, double due) {
    // The presenter reads on another device: a pair is only shown once the card has finished
    // it, and the card says so. Nobody waits here.
    const HRESULT signalled = theirs4_->Signal(finished_.Get(), ++given_);
    ctx->Flush();
    if (FAILED(signalled)) {     // the device is lost: the renderer finds out by itself
        slots_.give_back(slot);
        return;
    }
    const double now = clock_ms();
    const Beat glasses = clock_->now();
    const bool heard = glasses.known && glasses.period > 0;
    if (!heard || glasses.first != beats_of_) last_first_ = PairQueue::kAtOnce, beats_of_ = glasses.first;
    if (dated && heard) {
        // Never far ahead: a wrong time would hold the film still.
        last_first_ = film_.first_beat(pts, (std::min)(due, now + 250.0), glasses);
        longer_ = film_.told().longer;
        shorter_ = film_.told().shorter;
        on_grid_ = film_.told().on_grid;
        away_ms_ = film_.told().away_ms;
    }
    slots_.give(slot, last_first_, given_, dated);
    if (parked_.exchange(false)) SetEvent(wake_);
}

void SequentialOutput::forget_pairs() {
    slots_.clear();
    film_.restart();
    last_first_ = PairQueue::kAtOnce;
}

const char* way_to_the_screen(int mode) {
    switch (mode) {
        case DXGI_FRAME_PRESENTATION_MODE_COMPOSED: return "composed by Windows";
        case DXGI_FRAME_PRESENTATION_MODE_OVERLAY: return "straight, on a plane of its own";
        case DXGI_FRAME_PRESENTATION_MODE_NONE: return "not shown";
        case DXGI_FRAME_PRESENTATION_MODE_COMPOSITION_FAILURE: return "refused by the composition";
    }
    return "not told";
}

void SequentialOutput::suspend() {
    parked_ = true;
    slots_.clear();
    std::lock_guard<std::mutex> lock(m_);
    stats_.relief = false;
}

void SequentialOutput::set(const Shutter& shutter, bool swap_eyes) {
    swap_eyes_ = swap_eyes;
    std::lock_guard<std::mutex> lock(m_);
    shutter_ = clamped(shutter);
}

Shutter SequentialOutput::shutter() const {
    std::lock_guard<std::mutex> lock(m_);
    return shutter_;
}

SequentialStats SequentialOutput::stats() const {
    SequentialStats s;
    {
        std::lock_guard<std::mutex> lock(m_);
        s = stats_;
    }
    s.pairs = slots_.shown();
    s.late = slots_.late();
    s.skipped = slots_.skipped();
    s.refused = refused_;
    s.longer = longer_;
    s.shorter = shorter_;
    s.by_opening = by_opening_;
    s.on_grid = on_grid_;
    s.away_ms = away_ms_;
    return s;
}

std::string SequentialOutput::failure() const {
    std::lock_guard<std::mutex> lock(m_);
    return failure_;
}

// Nothing here waits for anything but the screen: no file, no journal, no lock held for more
// than a few instructions.
void SequentialOutput::run() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    // A beat drawn from the screen itself cannot slide against it: there is nothing to
    // measure, and the measure, made for beats of whole refreshes, would see a slide where
    // beats begin halfway between two.
    const bool one_clock = clock_->follows_screen();
    Slide slide;
    Lock lock;
    double began = clock_ms(), before = 0;
    long long pictures = 0, hitches = 0, stale = 0;
    double shown_ms = 0, asked_way = 0, last_due = -1;
    // The last pictures: those in line, and those Windows still has on the way.
    constexpr int kTold = 32;
    double due_of[kTold] = {};
    long long landed[4] = {};
    Landing way_taken;
    UINT seen_last = 0, number_of[kTold] = {};
    int way = -1;
    // What the last few turns were like, for the day a refresh is missed.
    constexpr int kTurns = 16;
    double slept[kTurns] = {};
    int behind[kTurns] = {};
    long long slips = 0;
    Slip slip[SequentialStats::kSlips];
    try {
        while (!quit_) {
            if (parked_) {
                WaitForSingleObject(wake_, 50);
                slide.restart();
                lock.restart();
                began = clock_ms();
                before = 0;
                last_due = -1;
                continue;
            }
            const bool waited = WaitForSingleObject(ready_, 0) != WAIT_OBJECT_0;
            if (waited) WaitForSingleObject(ready_, 100);
            slots_.settle(finished_here_->GetCompletedValue());
            const double now = clock_ms();
            slept[pictures % kTurns] = before > 0 ? now - before : 0;
            behind[pictures % kTurns] = int(pictures - (long long)drawn_->GetCompletedValue());
            // A window that is not shown does not hold the pictures back.
            if (before > 0 && now - before < 0.3) Sleep(1);
            const Beat oled = oled_->now(), clock = clock_->now();
            const Shutter s = shutter();
            const bool fresh = oled.fresh(now) && clock.fresh(now);
            if (!fresh) ++stale;
            if (before > 0) shown_ms += now - before;

            Fall falls[kBands];
            long long beats[kBands];
            int slot[kBands];
            if (fresh) {
                // A picture kept for two refreshes or more. What follows is right again: each
                // picture is placed by the clock, not by counting. The first two seconds are
                // spent settling.
                if (now - began > 2000 && before > 0 && refreshes_kept(now - before, oled.period) > 1) ++hitches;
                last_due = refresh_due(oled, now, last_due, waited, ahead_);
                const double shown = last_due + way_taken.correction() * oled.period;
                for (int i = 0; i < kBands; ++i) {
                    falls[i] = fall_at(oled, clock, s, shown, (i + 0.5) / kBands);
                    beats[i] = by_opening_ ? falls[i].opening : falls[i].beat;
                }
                if (!one_clock) slide.sample(now, place_of(oled, clock), oled.period);
                slots_.assign(beats, slot, kBands);
            } else {
                // No beat to follow: the newest pair, whole, at each picture.
                slide.restart();
                last_due = -1;
                slots_.latest(slot, kBands);
            }
            const bool steady = one_clock ? now - began > 1000.0 : slide.ready();
            lock.observe(now, fresh && (!followed_ || followed_()), steady, one_clock ? 0.0 : slide.per_second());
            const bool relief = lock.relief();

            ctx_->ClearRenderTargetView(view_.Get(), kBlack);
            if (relief) {
                Strip strips[kBands];
                const int made = strips_of(falls, slot, kBands, back_height_, s.scan, strips);
                light_->begin(ctx_.Get(), view_.Get());
                for (int i = 0; i < made; ++i)
                    if (strips[i].slot >= 0)
                        light_->draw(ctx_.Get(), read_view_[strips[i].slot][int(strips[i].eye)].Get(), back_width_,
                                     strips[i], s.lit);
            } else {
                // Flat: the left eye's picture for both, whatever the glasses are doing.
                const int left = swap_eyes_ ? 1 : 0;
                for (int i = 0; i < kBands;) {
                    int end = i + 1;
                    while (end < kBands && slot[end] == slot[i]) ++end;
                    const UINT top = UINT(back_height_ * i / kBands);
                    const D3D11_BOX box = {0, top, 0, UINT((std::min)(back_width_, width_)),
                                           UINT((std::min)(back_height_ * end / kBands, height_)), 1};
                    if (slot[i] >= 0 && box.bottom > box.top)
                        ctx_->CopySubresourceRegion(back_.Get(), 0, 0, top, 0, read_[slot[i]][left].Get(), 0, &box);
                    i = end;
                }
            }
            due_of[pictures % kTold] = fresh ? last_due : now + 1000;
            ours4_->Signal(drawn_.Get(), UINT64(pictures + 1));
            check(chain_->Present(1, 0), "sequential output: Present");
            before = now;
            ++pictures;
            UINT number = 0;
            chain_->GetLastPresentCount(&number);
            number_of[(pictures - 1) % kTold] = number;
            DXGI_FRAME_STATISTICS seen = {};
            if (fresh && SUCCEEDED(chain_->GetFrameStatistics(&seen)) && seen.SyncQPCTime.QuadPart &&
                seen.PresentCount != seen_last) {
                seen_last = seen.PresentCount;
                const double at = double(seen.SyncQPCTime.QuadPart) / qpc_per_ms() -
                                  double(seen.SyncRefreshCount - seen.PresentRefreshCount) * oled.period;
                for (int i = 0; i < kTold; ++i)
                    if (number_of[i] == seen.PresentCount && due_of[i] < now + 500) {
                        const double off = std::round((at - due_of[i]) / oled.period);
                        const double late = off - way_taken.lag();
                        // Flat, both eyes are given the same: there is no wrong moment.
                        if (relief) ++landed[late < 0 ? 0 : late < 1 ? 1 : late < 2 ? 2 : 3];
                        // Those behind it in the line are late with it: one slip.
                        if (relief && late > 0 && (!slips || now - slip[(slips - 1) % SequentialStats::kSlips].at > 60)) {
                            slip[slips++ % SequentialStats::kSlips] = {now, int(late), *std::max_element(slept, slept + kTurns), *std::max_element(behind, behind + kTurns)};
                        }
                        way_taken.observe(int(std::clamp(off, -1.0, 100.0)));
                    }
            }
            if (media_ && now - asked_way >= 500) {
                asked_way = now;
                DXGI_FRAME_STATISTICS_MEDIA told = {};
                way = SUCCEEDED(media_->GetFrameStatisticsMedia(&told)) ? int(told.CompositionMode) : -1;
            }

            std::lock_guard<std::mutex> guard(m_);
            stats_.relief = relief && !parked_;
            stats_.oled_hz = oled.known ? 1000.0 / oled.period : 0;
            stats_.clock_hz = clock.known ? 1000.0 / clock.period : 0;
            stats_.pictures = pictures;
            stats_.hitches = hitches;
            stats_.stale = stale;
            stats_.oled_restarts = oled.restarts;
            stats_.shown_ms = shown_ms;
            stats_.way = way;
            std::copy(landed, landed + 4, stats_.landed);
            stats_.lag = way_taken.known() ? way_taken.lag() : -1;
            if (slips != stats_.slips) std::copy(slip, slip + SequentialStats::kSlips, stats_.slip), stats_.slips = slips;
        }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> guard(m_);
        failure_ = e.what();
        stats_.relief = false;
        failed_ = true;
    }
}

}  // namespace sj3d
