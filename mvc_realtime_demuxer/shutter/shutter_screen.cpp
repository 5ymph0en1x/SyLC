#include "shutter_screen.h"

#include <algorithm>
#include <cmath>

#include "leap_glasses.h"
#include "sequential_output.h"
#include "variable_refresh.h"

namespace sylc {

using namespace sj3d;

struct ShutterScreen::Held {
    // In this order: what comes after leans on what comes before.
    std::shared_ptr<VBlankClock> screen, glasses;
    std::shared_ptr<std::atomic<bool>> asleep = std::make_shared<std::atomic<bool>>(false);
    std::unique_ptr<SequentialOutput> out;
    std::unique_ptr<LeapGlasses> leap;
    std::unique_ptr<VariableRefreshWatch> refresh;
    StraightWay straight;
    double screen_period = 0, beat_period = 0, shown_before = 0, lit = 0;
    bool row_short = false, dated = false, hdr = false;
    double pts = 0, due = -1;
    long long slips_told = 0;
};

ShutterScreen::ShutterScreen(std::unique_ptr<Held> held) : held_(std::move(held)) {}

// The Leap first, dark; then the presenter; then the clocks they both read.
ShutterScreen::~ShutterScreen() {
    if (held_) held_->leap.reset(), held_->out.reset();
}

std::unique_ptr<ShutterScreen> ShutterScreen::open(ID3D11Device* device, const ShutterPlan& plan, std::string& err) {
    const BeatOf of{plan.refreshes, plan.beats};
    if (!usable(of, plan.screen_hz)) {
        char text[120];
        std::snprintf(text, sizeof text, "shutter output: %d refreshes for %d beats at %.0f Hz is not a beat the glasses follow",
                      plan.refreshes, plan.beats, plan.screen_hz);
        err = text;
        return nullptr;
    }
    try {
        auto held = std::make_unique<Held>();
        held->screen_period = 1000.0 / plan.screen_hz;
        held->beat_period = held->screen_period * of.each();
        // The screen's beat is learned gently: it carries the Leap's, which must not tremble.
        held->screen = std::make_shared<VBlankClock>(plan.device.c_str(), held->screen_period, 0.02);
        held->glasses = VBlankClock::divided(*held->screen, of);
        Shutter s;
        s.offset_ms = plan.offset_ms, s.lit = plan.lit, s.scan = plan.scan;
        s = clamped(s);
        leave_a_dark(s, held->screen_period, held->beat_period);
        held->lit = s.lit;
        std::function<bool()> followed;
        if (plan.use_leap) {
            held->leap = std::make_unique<LeapGlasses>(
                leap_over_usb(plan.leap_program), [clock = held->glasses, asleep = held->asleep] {
                    Beat b = clock->now();
                    if (*asleep) b.on_time = -1e300;    // nobody looks: the LEDs go dark by themselves
                    return b;
                });
            followed = [beaten = held->leap->followed()] { return beaten->load(); };
        }
        held->out = std::make_unique<SequentialOutput>(
            device, reinterpret_cast<HWND>(static_cast<uintptr_t>(plan.hwnd)), int(plan.width), int(plan.height),
            held->screen, held->glasses, s, plan.picture_ms, plan.swap_eyes, std::move(followed),
            plan.hdr, plan.ahead, plan.by_opening);
        held->hdr = plan.hdr;
        held->refresh = std::make_unique<VariableRefreshWatch>(plan.device.c_str());
        return std::unique_ptr<ShutterScreen>(new ShutterScreen(std::move(held)));
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

int ShutterScreen::open_pair(ID3D11RenderTargetView* eyes[2]) { return held_->out->open_pair(eyes); }

void ShutterScreen::give_pair(ID3D11DeviceContext* ctx, int slot) {
    *held_->asleep = false;
    held_->out->give_pair(ctx, slot, held_->dated, held_->pts, held_->due);
    held_->dated = false;
}

void ShutterScreen::give_back(int slot) {
    held_->out->give_back(slot);
    held_->dated = false;
}

void ShutterScreen::due(double pts_ms, double in_ms) {
    held_->dated = std::isfinite(pts_ms) && std::isfinite(in_ms);
    held_->pts = pts_ms;
    held_->due = clock_ms() + in_ms;
}

void ShutterScreen::forget_pairs() { held_->out->forget_pairs(); }

void ShutterScreen::suspend() {
    *held_->asleep = true;
    held_->out->suspend();
}

void ShutterScreen::set(double offset_ms, double lit, double scan, bool swap_eyes) {
    Shutter s;
    s.offset_ms = offset_ms, s.lit = lit, s.scan = scan;
    s = clamped(s);
    leave_a_dark(s, held_->screen_period, held_->beat_period);
    held_->lit = s.lit;
    held_->out->set(s, swap_eyes);
}

bool ShutterScreen::failed(std::string& why) const {
    if (!held_->out->failed()) return false;
    why = held_->out->failure();
    return true;
}

ShutterTold ShutterScreen::tell() {
    const SequentialStats s = held_->out->stats();
    ShutterTold t;
    t.relief = s.relief;
    t.hdr = held_->hdr;
    t.failed = failed(t.failure);
    t.screen_hz = s.oled_hz, t.beats_hz = s.clock_hz, t.lit = held_->lit;
    t.pictures = s.pictures, t.hitches = s.hitches;
    t.on_time = s.landed[1], t.off_time = s.landed[0] + s.landed[2] + s.landed[3];
    t.pairs = s.pairs, t.late = s.late, t.skipped = s.skipped, t.refused = s.refused;
    t.longer = s.longer, t.shorter = s.shorter;
    t.stale = s.stale, t.screen_restarts = s.oled_restarts;
    t.by_opening = s.by_opening, t.on_grid = s.on_grid, t.away_ms = s.away_ms;
    t.slips = s.slips;
    const double now = clock_ms();
    for (long long n = (std::max)(held_->slips_told, s.slips - s.kSlips); n < s.slips; ++n) {
        const Slip& one = s.slip[n % s.kSlips];
        t.slipped.push_back({now - one.at, one.woke_ms, one.refreshes, one.card_behind});
    }
    held_->slips_told = s.slips;
    t.lag = s.lag, t.gpu_priority = held_->out->gpu_priority();
    t.way = way_to_the_screen(s.way);
    const VariableRefresh refresh = held_->refresh->look();
    t.variable_refresh = refresh.on();
    if (held_->straight.give_up(refresh.on(), s.shown_ms - held_->shown_before)) held_->row_short = true;
    held_->shown_before = s.shown_ms;
    t.row_short = held_->row_short;
    if (held_->leap) {
        const LeapGlasses::Told leap = held_->leap->told();
        t.orders = leap.sent, t.orders_skipped = leap.skipped;
        if (leap.beating) t.leap = "beating";
        else switch (leap.lack) {
            case LeapLack::None: t.leap = "starting"; break;
            case LeapLack::Absent: t.leap = "absent"; break;
            case LeapLack::MakersOwn: t.leap = "unprepared"; break;
            case LeapLack::Preparing: t.leap = "preparing"; break;
            case LeapLack::NoProgram: t.leap = "no_program"; break;
            case LeapLack::Taken: t.leap = "busy"; break;
            case LeapLack::Broken: t.leap = "broken"; break;
        }
    }
    return t;
}

}  // namespace sylc
