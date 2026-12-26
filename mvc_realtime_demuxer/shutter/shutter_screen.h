// The film on a fast screen through shutter glasses, as the player's renderer sees it: one
// place to draw a pair of eyes in, the moment it should be seen, and how it goes. The
// clocks, the presenter's thread and the Leap Motion live behind it (sequential_output.h,
// leap_glasses.h).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ID3D11Device;
struct ID3D11DeviceContext;
struct ID3D11RenderTargetView;

namespace sylc {

struct ShutterPlan {
    uint64_t hwnd = 0;               // the window that covers the screen
    uint32_t width = 0, height = 0;  // the screen's, in pixels
    std::wstring device;             // \\.\DISPLAY1
    double screen_hz = 0;            // what its mode says
    int refreshes = 6, beats = 1;    // a beat of the glasses, in refreshes of the screen
    double picture_ms = 0;           // how long a picture of the film lasts; 0: not known
    double offset_ms = 3.3, lit = 2, scan = 0.5;
    bool swap_eyes = false;
    bool use_leap = true;            // false: nobody beats the glasses (tests)
    int ahead = 4;                   // pictures of the screen that wait in line
    bool hdr = false;                // the eyes are drawn in scRGB light, for an HDR desktop
    bool by_opening = false;         // a picture of the film may begin between the two eyes of a beat
    std::wstring leap_program;       // the emitter's image, given to a Leap that waits for one
};

// A refresh that did not show what was made for it.
struct ShutterSlip {
    double ago_ms = 0, woke_ms = 0;
    int refreshes = 0, card_behind = 0;
};

struct ShutterTold {
    bool relief = false, failed = false, row_short = false, hdr = false;
    double screen_hz = 0, beats_hz = 0, lit = 0;
    long long pictures = 0, hitches = 0, on_time = 0, off_time = 0;   // of the screen
    long long pairs = 0, late = 0, skipped = 0, refused = 0, longer = 0, shorter = 0;
    long long stale = 0, screen_restarts = 0;
    bool by_opening = false, on_grid = false;
    double away_ms = 0;
    long long slips = 0;                 // in all; those since the last time this was asked:
    std::vector<ShutterSlip> slipped;
    int lag = -1, gpu_priority = 0;
    bool variable_refresh = false;
    long long orders = 0, orders_skipped = 0;
    const char* leap = "off";        // off, starting, beating, absent, unprepared, no_program, busy, broken
    const char* way = "not told";
    std::string failure;
};

class ShutterScreen {
public:
    // Null when it cannot be shown: `err` says why.
    static std::unique_ptr<ShutterScreen> open(ID3D11Device* device, const ShutterPlan& plan, std::string& err);
    ~ShutterScreen();

    // -1: every place is taken, this pair is let go.
    int open_pair(ID3D11RenderTargetView* eyes[2]);
    // The pair is drawn. It is seen at the moment given last by due(); without one it is the
    // last picture drawn again, at its own turn or at once.
    void give_pair(ID3D11DeviceContext* ctx, int slot);
    void give_back(int slot);
    // For the next pair only: its place in the film, and in how long its sound is heard.
    void due(double pts_ms, double in_ms);
    void forget_pairs();
    void suspend();
    void set(double offset_ms, double lit, double scan, bool swap_eyes);
    bool failed(std::string& why) const;
    // Every two seconds or so: also looks whether the screen's refresh has begun to vary
    // under the output, for which the window must then be one row short.
    ShutterTold tell();

private:
    struct Held;
    explicit ShutterScreen(std::unique_ptr<Held> held);
    std::unique_ptr<Held> held_;
};

}  // namespace sylc
