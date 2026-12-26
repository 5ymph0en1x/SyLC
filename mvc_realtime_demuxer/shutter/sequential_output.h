// The sequential output: both eyes of a film shown in turn on a fast screen, for shutter
// glasses (sequential.h).
//
// A thread of its own presents at the screen's cadence, on a graphics device of its own: on
// the renderer's device its copies would queue behind the picture's drawing. The renderer
// draws each pair of eyes in textures the two devices share, and says when it should be
// seen; nobody waits for the card.
//
// Carried over from an earlier project of the author (src/apps/sequential_output.*), 2026-12-19, and changed
// for films: the pairs wait for their own beat (film_beat.h, pair_queue.h), and the beat is
// drawn from the screen itself.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "eye_light.h"
#include "film_beat.h"
#include "pair_queue.h"
#include "sequential.h"
#include "shutter_gpu.h"
#include "vblank_clock.h"

namespace sj3d {

// A refresh of the screen that did not show what was made for it, and what was going on.
struct Slip {
    double at = 0;             // clock_ms()
    int refreshes = 0;         // how late the picture was, before the line caught up
    double woke_ms = 0;        // the longest the presenter slept just before, when one refresh was due
    int card_behind = 0;       // the most pictures of ours the card had not finished
};

struct SequentialStats {
    bool relief = false;                 // false: the same picture in both eyes
    double oled_hz = 0, clock_hz = 0;    // 0 while a clock is not heard
    long long pictures = 0, hitches = 0; // of the screen; times the presenter woke up a refresh late or more (see `landed`)
    long long pairs = 0;                 // pairs of eyes seen
    long long late = 0, skipped = 0;     // pairs seen after their beat; pairs never seen
    long long refused = 0;               // pairs that found no place
    long long longer = 0, shorter = 0;   // pictures of the film kept a beat more, or less, to stay with the sound
    long long stale = 0;                 // pictures shown while a clock was not heard in time
    long long oled_restarts = 0;         // times the screen's own beat was lost and caught again
    double shown_ms = 0;                 // time spent presenting
    // Pictures by how many refreshes after the one they were made for they were seen:
    // before it, at it, one after, two or more.
    long long landed[4] = {};
    int lag = -1;                        // refreshes the way to the screen takes; -1: not measured
    int way = -1;                        // how the pictures reach the screen: DXGI_FRAME_PRESENTATION_MODE, -1: not told
    bool by_opening = false;             // the film is counted in openings of a lens, not in beats
    bool on_grid = false;                // its pictures follow each other at its pace
    double away_ms = 0;                  // how long after its picture's place the sound is heard
    static constexpr int kSlips = 16;
    long long slips = 0;                 // how many; the last ones are kept, slip n at n % kSlips
    Slip slip[kSlips];
};

// The way the pictures reach the screen, as Windows tells it, in words.
const char* way_to_the_screen(int mode);

class SequentialOutput {
public:
    static constexpr int kBands = 96;
    // Pictures that wait in line for their refresh. Long pieces of work keep the card for
    // several milliseconds, when a refresh lasts less than three: with a single picture,
    // one in two was late; with four, none.
    static constexpr int kAhead = 4, kMostAhead = 15;

    // `engine`: the device the eyes are drawn on. `width`, `height`: the screen's. `oled`:
    // the clock of the screen the window is on. `clock`: the glasses'. `picture_ms`: how
    // long a picture of the film lasts, 0 when not known. `swap_eyes`: each eye is given the
    // other's picture. `followed`: whether the glasses are being beaten; while they are not,
    // both eyes are given the same picture. Empty: they are. `by_opening`: the film's pictures
    // may change between the two eyes of a beat (film_beat.h). `hdr`: the renderer draws scRGB
    // light and the screen is given it (an HDR film on an HDR desktop); throws when the
    // screen will not have it.
    SequentialOutput(ID3D11Device* engine, HWND window, int width, int height, std::shared_ptr<VBlankClock> oled,
                     std::shared_ptr<VBlankClock> clock, const Shutter& shutter, double picture_ms, bool swap_eyes,
                     std::function<bool()> followed, bool hdr = false, int ahead = kAhead, bool by_opening = false);
    ~SequentialOutput();
    SequentialOutput(const SequentialOutput&) = delete;
    SequentialOutput& operator=(const SequentialOutput&) = delete;

    int width() const { return width_; }
    int height() const { return height_; }

    // On the renderer's thread: a place for a pair, whose two eyes (left, right) are then
    // drawn whole. -1: every place is taken, the pair is let go.
    int open_pair(ID3D11RenderTargetView* eyes[2]);
    // `pts`: its place in the film. `due`: when it should be seen, on clock_ms(); `dated`
    // false: the last picture drawn again (its controls have changed), at its own turn if
    // that is still to come, else at once.
    void give_pair(ID3D11DeviceContext* ctx, int slot, bool dated, double pts, double due);
    void give_back(int slot) { slots_.give_back(slot); }
    // The film jumps: what waits belongs to the moment that was left.
    void forget_pairs();

    // The window is being hidden: nothing is presented until a pair is given again, and the
    // output then starts flat again.
    void suspend();
    bool suspended() const { return parked_; }
    void set(const Shutter& shutter, bool swap_eyes);
    SequentialStats stats() const;
    // The presenter met an error and stopped. Never thrown from its thread.
    bool failed() const { return failed_; }
    std::string failure() const;
    // What Windows granted of the priority asked for on the graphics card.
    int gpu_priority() const { return priority_; }

private:
    void run();
    Shutter shutter() const;

    const int width_, height_, ahead_;
    const bool by_opening_;
    const std::shared_ptr<VBlankClock> oled_, clock_;
    const std::function<bool()> followed_;
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> ctx_;
    ComPtr<IDXGISwapChain2> chain_;
    ComPtr<IDXGISwapChainMedia> media_;  // null where Windows does not tell the way taken
    ComPtr<ID3D11Texture2D> back_;
    ComPtr<ID3D11RenderTargetView> view_;
    int back_width_ = 0, back_height_ = 0, priority_ = 0;
    HANDLE ready_ = nullptr, wake_ = nullptr;

    // Each pair: as the renderer draws it, and as the presenter reads it.
    ComPtr<ID3D11Texture2D> written_[PairQueue::kMostSlots][2], read_[PairQueue::kMostSlots][2];
    ComPtr<ID3D11RenderTargetView> target_[PairQueue::kMostSlots][2];
    ComPtr<ID3D11ShaderResourceView> read_view_[PairQueue::kMostSlots][2];
    std::unique_ptr<EyeLight> light_;
    // How far the card is with the renderer's pairs, counted from 1: the same fence, as each
    // device knows it.
    ComPtr<ID3D11Fence> finished_, finished_here_;
    ComPtr<ID3D11DeviceContext4> theirs4_;
    // And how far it is with the presenter's own.
    ComPtr<ID3D11Fence> drawn_;
    ComPtr<ID3D11DeviceContext4> ours4_;
    PairQueue slots_;
    // The renderer's thread only.
    UINT64 given_ = 0;
    FilmBeat film_;
    long long last_first_ = PairQueue::kAtOnce;   // the beat (or the opening) of the last dated pair
    double beats_of_ = 0;                         // the count of beats it belongs to

    std::atomic<long long> refused_ = 0, longer_ = 0, shorter_ = 0;
    std::atomic<bool> on_grid_ = false;
    std::atomic<double> away_ms_ = 0;
    std::atomic<bool> swap_eyes_, quit_ = false, failed_ = false, parked_ = false;
    mutable std::mutex m_;   // held for a few instructions only
    Shutter shutter_;
    SequentialStats stats_;
    std::string failure_;
    std::thread thread_;
};

}  // namespace sj3d
