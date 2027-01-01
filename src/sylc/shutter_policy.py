# -*- coding: utf-8 -*-
"""Rules of the "Shutter glasses" output: relief on an ordinary, very fast screen.

The screen shows both eyes in turn and infrared shutter glasses (Sony's) open each lens
at the right moment, beaten by a Leap Motion Controller. The native module does the
timing (mvc_realtime_demuxer/shutter); this module decides, without Qt and without a
screen of its own: which screen, how fast the glasses beat for a film, where the settings
live, and what the viewer is told.

Design: docs/superpowers/specs/2026-12-19-sortie-lunettes-actives-design.md.
"""

import ctypes
import os
import sys
from collections import namedtuple
from ctypes import wintypes
from fractions import Fraction
from sylc.i18n import tr

MODE = 'shutter'                 # the internal key of this output
LABEL = tr("Shutter glasses")        # its name in the output menu
SWITCH = 'SYLC_SHUTTER'          # =0: the entry is not offered
HDR_SWITCH = 'SYLC_SHUTTER_HDR'  # =0: an HDR film is converted to SDR in this output
OPENINGS_SWITCH = 'SYLC_SHUTTER_OPENINGS'   # =0: a picture lasts whole beats, as at first
PACE_SWITCH = 'SYLC_SHUTTER_PACE'           # =0: the sound keeps its own pace
COMPARE_SWITCH = 'SYLC_SHUTTER_COMPARE'     # =1: key B goes from one beat to the other, blind

MIN_SCREEN_HZ = 240              # an opening of a lens must keep a dark refresh
# Beats per second the player's glasses were seen to follow (2026-12-19; 72 is refused,
# 50 was not tried).
DEFAULT_BEATS = (48, 60)
# How long before its sound a picture leaves the decoder. The MVC decoder stops steering
# under 25 ms of error: more is asked of it to get as much.
LEAD_MS = {'hevc': 45.0, 'mvc': 70.0}
# The same for a 2D film being converted: both eyes are worked out between its arrival and
# its beat, on a card that also runs the depth and the matte. Measured on 2026-12-19, UHD
# film, "Quality" depth, RTX 4090: with 45 ms, 2 to 5 % of the pictures were ready after
# their beat, in bursts, when the film's pace brings the beat nearest; with 95 ms, none.
# Nothing is later for it: the decoder only works further ahead of the sound.
CONVERTED_LEAD_MS = {'hevc': 95.0, 'mvc': 110.0}

# Refreshes lit per opening when a beat is six refreshes: three to an eye. As much light as
# two of seven and a half give at 48 beats, and less of it while the lenses still move.
LIT_AT_SIX = 1.6
# The sound follows the screen this far at most, and is brought back to its pictures over
# half a minute: nobody hears either.
MOST_PACE = 0.002
PACE_OVER_MS = 30000.0
MOST_PULL = 0.0004

OFFSET_STEP_MS = 0.1
OFFSET_LIMIT_MS = 20.0

Screen = namedtuple('Screen', 'device rect hz primary')


def enabled(environ=None):
    env = os.environ if environ is None else environ
    return env.get(SWITCH, '1') != '0'


def hdr_allowed(environ=None):
    env = os.environ if environ is None else environ
    return env.get(HDR_SWITCH, '1') != '0'


# ------------------------------------------------------------------ calibration
class Calibration(namedtuple('Calibration', 'offset_ms swap_eyes lit scan')):
    """Written with the right eye first: it then holds the way of the picture and the
    lenses' delay only, and is the same at every beat. The glasses' other sense is not a
    matter of time: it is `swap_eyes`."""
    __slots__ = ()

    @classmethod
    def default(cls):
        # Found by the player at 60 beats: -5.0 ms with the left eye first, which is +3.3.
        return cls(3.3, False, 2.0, 0.5)

    @classmethod
    def from_settings(cls, settings):
        first = cls.default()
        settings = settings if isinstance(settings, dict) else {}

        def number(key, low, high, otherwise):
            value = settings.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
                return otherwise
            return float(min(high, max(low, value)))

        swap = settings.get('shutter_swap_eyes', first.swap_eyes)
        return cls(number('shutter_offset_ms', -OFFSET_LIMIT_MS, OFFSET_LIMIT_MS, first.offset_ms),
                   swap if isinstance(swap, bool) else first.swap_eyes,
                   number('shutter_lit', 1.0, 3.0, first.lit),
                   number('shutter_scan', 0.0, 1.0, first.scan))

    def into_settings(self, settings):
        settings.update(shutter_offset_ms=round(self.offset_ms, 2), shutter_swap_eyes=self.swap_eyes,
                        shutter_lit=self.lit, shutter_scan=self.scan)

    def moved(self, steps):
        """`steps` tenths of a millisecond later."""
        offset = round(self.offset_ms + steps * OFFSET_STEP_MS, 2)
        return self._replace(offset_ms=min(OFFSET_LIMIT_MS, max(-OFFSET_LIMIT_MS, offset)))

    def swapped(self):
        return self._replace(swap_eyes=not self.swap_eyes)


def allowed_beats(settings):
    """Beats per second the glasses follow, from the settings; the known ones otherwise."""
    given = settings.get('shutter_beats') if isinstance(settings, dict) else None
    if not isinstance(given, (list, tuple)):
        return DEFAULT_BEATS
    kept = tuple(sorted({int(b) for b in given
                         if isinstance(b, (int, float)) and not isinstance(b, bool) and 45 <= b <= 65}))
    return kept or DEFAULT_BEATS


# ------------------------------------------------------------------ light
def light_given_back(beat, lit, sdr_white, peak_nits):
    """By how much an SDR film is brightened behind the glasses. A lens leaves `lit`
    refreshes of a beat's: that is given back, as far as the screen's own peak lets white
    go (cd/m2, as it declares it; 0: not known). `sdr_white`: the desktop's, 1 = 80 cd/m2.
    1.0: not at all. Seen by the author on his screen (2026-12-19): patches of 120 to
    1000 cd/m2 all look different through the lenses."""
    refreshes, beats = beat
    if not (refreshes > 0 and beats > 0 and lit > 0 and sdr_white > 0 and peak_nits > 0):
        return 1.0
    return max(1.0, min(refreshes / beats / lit, peak_nits / (80.0 * sdr_white)))


def brighter(settings):
    """The viewer's choice for SDR films in this output: yes until they say no."""
    given = settings.get('shutter_brighter', True) if isinstance(settings, dict) else True
    return given is not False


# ------------------------------------------------------------------ cadence
def picture_ms(fps):
    """How long a picture of the film lasts; 0.0 when its pace is not known."""
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return 0.0
    return 1000.0 / fps if 1.0 <= fps <= 240.0 else 0.0


def lead_ms(decoder, converted, length_ms):
    """How long before its sound a picture is asked of the decoder ('hevc' or 'mvc').
    `length_ms`: how long a picture of the film lasts, 0 when not known."""
    if not converted:
        return LEAD_MS[decoder]
    # No more pictures than the output has places for those that wait (pair_queue.h).
    return min(CONVERTED_LEAD_MS[decoder], 6.0 * length_ms if length_ms > 0 else 100.0)


def calm(settings):
    """The viewer's choice for films: glasses that beat faster, and flicker less, until they
    say no."""
    given = settings.get('shutter_calm', True) if isinstance(settings, dict) else True
    return given is not False


def by_openings(wanted=True, environ=None):
    env = os.environ if environ is None else environ
    return bool(wanted) and env.get(OPENINGS_SWITCH, '1') != '0'


def openings_of(fps, beats):
    """How many openings of a lens, left or right, a picture lasts: two to a beat. 0: not a
    whole number of them."""
    exact = 2.0 * picture_ms(fps) * beats / 1000.0
    whole = round(exact)
    return whole if whole >= 2 and abs(exact / whole - 1.0) < 0.005 else 0


def lit_for(beat, lit):
    """Refreshes lit per opening, at this beat."""
    refreshes, beats = beat
    return min(lit, LIT_AT_SIX) if lit > 0 and refreshes == 6 * beats else lit


def pace_for(fps, beat, screen_hz, away_ms=0.0):
    """The sound's pace for the film's pictures to last the same number of refreshes for
    ever: 1.001 for a film of 23.976 shown at 24. `away_ms`: how long after its picture's
    place the sound is heard; it is taken back slowly. None: this film and this screen do
    not go together."""
    refreshes, beats = beat
    if not (refreshes > 0 and beats > 0 and screen_hz and screen_hz > 0):
        return None
    openings = openings_of(fps, screen_hz * beats / refreshes)
    if not openings:
        return None
    shown = screen_hz / (openings * refreshes / (2.0 * beats))
    pace = shown * picture_ms(fps) / 1000.0
    if abs(pace - 1.0) > MOST_PACE:
        return None
    return pace + max(-MOST_PULL, min(MOST_PULL, float(away_ms) / PACE_OVER_MS))


def comparing(environ=None):
    env = os.environ if environ is None else environ
    return env.get(COMPARE_SWITCH, '0') == '1'


def pace_allowed(environ=None):
    env = os.environ if environ is None else environ
    return env.get(PACE_SWITCH, '1') != '0'


def beat_for(fps, screen_hz, allowed=DEFAULT_BEATS, openings=False):
    """(refreshes, beats) of the glasses' beat for a film of `fps` pictures a second.

    The beat whose length divides a picture exactly, the fastest of them: 48 for 24
    pictures a second, 60 for 30 and 60. Without one, 60 (or the nearest allowed): some
    pictures then last a beat more than others.

    `openings`: a picture may begin with either eye. 60 beats then do for 24 pictures a
    second too, five openings each: the glasses flicker far less than at 48, and neither eye
    is behind the other on average.
    """
    nominal = round(screen_hz / 60.0) * 60 if screen_hz else 0
    usable = [b for b in allowed if nominal and Fraction(nominal, b) >= 4]
    if not usable:
        return (6, 1)
    length = picture_ms(fps)
    exact = []
    if length:
        for beats in usable:
            lasts = openings_of(fps, beats)
            if lasts and (openings or lasts % 2 == 0):
                exact.append(beats)
    chosen = max(exact) if exact else min(usable, key=lambda b: abs(b - 60))
    ratio = Fraction(nominal, chosen)
    return (ratio.numerator, ratio.denominator)


# ------------------------------------------------------------------ the screen
def choose_screen(screens, window_device=None):
    """The fast screen the film goes on: the one the player is on when it will do, else
    the fastest. None: no screen is fast enough."""
    fast = [s for s in screens if s.hz >= MIN_SCREEN_HZ - 1]
    if not fast:
        return None
    for screen in fast:
        if screen.device == window_device:
            return screen
    return max(fast, key=lambda s: (s.hz, s.primary))


def screens():
    """Every screen of the desktop with what its mode says. Windows gives whole hertz,
    cut short (359 for 360): the nearest multiple of 60 within one is meant."""
    if sys.platform != 'win32':
        return []
    from sylc.display_mode import _DEVMODEW, _MONITORINFOEXW
    user32 = ctypes.WinDLL('user32')
    found = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                              ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def one(monitor, _dc, _rect, _data):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(info)
        mode = _DEVMODEW()
        mode.dmSize = ctypes.sizeof(mode)
        if (user32.GetMonitorInfoW(wintypes.HMONITOR(monitor), ctypes.byref(info))
                and user32.EnumDisplaySettingsW(info.szDevice, 0xFFFFFFFF, ctypes.byref(mode))):
            r = info.rcMonitor
            hz = int(mode.dmDisplayFrequency)
            near = round(hz / 60.0) * 60
            if near and abs(near - hz) <= 1:
                hz = near
            found.append(Screen(info.szDevice, (r.left, r.top, r.right - r.left, r.bottom - r.top),
                                hz, bool(info.dwFlags & 1)))
        return True

    user32.EnumDisplayMonitors(None, None, proc(one), 0)
    return found


def device_of(hwnd):
    """The screen a window is on, as Screen.device; None when it cannot be told."""
    try:
        from sylc.display_mode import Win32Display
        return Win32Display().device_for_window(int(hwnd))
    except Exception:
        return None


def window_rect(hwnd):
    """(x, y, width, height) of a window on the desktop, in pixels."""
    rect = wintypes.RECT()
    ctypes.windll.user32.GetWindowRect(ctypes.c_void_p(int(hwnd)), ctypes.byref(rect))
    return (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)


def available(environ=None, found=None):
    """Is the output to be offered at all?"""
    if not enabled(environ):
        return False
    try:
        return choose_screen(screens() if found is None else found) is not None
    except Exception:
        return False


Front = namedtuple('Front', 'hwnd device ours')


def foreground():
    """The window the viewer is using: its handle, its screen, and whether it belongs to
    this program. None when Windows does not say (between two windows)."""
    if sys.platform != 'win32':
        return None
    user32 = ctypes.WinDLL('user32')
    user32.GetForegroundWindow.restype = wintypes.HWND
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    return Front(int(hwnd), device_of(hwnd), pid.value == os.getpid())


# ------------------------------------------------------------------ the Leap Motion
def leap_program(settings):
    """Keep earlier personal installations. Otherwise use the verified libre emitter."""
    given = settings.get('shutter_leap_program') if isinstance(settings, dict) else None
    if isinstance(given, str) and given.strip():
        return given.strip()
    personal = os.path.join(os.path.expanduser('~'), '.sylc3d_leap_emitter.img')
    if os.path.isfile(personal):
        return personal
    from sylc.runtime_paths import locate_runtime_dir
    return os.path.join(locate_runtime_dir(), 'leap', 'emitter.img')


_LEAP_SAYS = {
    'absent': tr("No Leap Motion is plugged in — showing the picture flat"),
    'unprepared': tr("The Leap Motion needs preparing again (it was unplugged) — showing the picture flat"),
    'no_program': tr("The glasses program for the Leap Motion was not found — showing the picture flat"),
    'busy': tr("The Leap Motion is used by another program — showing the picture flat"),
    'broken': tr("The Leap Motion stopped answering — showing the picture flat"),
    'beating': tr("Glasses in sync"),
}

G_SYNC_SAYS = (tr("G-Sync is changing the screen's rate — for steady relief, set this player to "
               "fixed refresh in the NVIDIA Control Panel"))

NO_RESERVE_SAYS = (tr("A brighter picture needs Windows' HDR on, and a screen that goes above the "
                   "desktop's white"))

CALIBRATION_HELP = tr("Left / Right: adjust    X: swap eyes    Enter: keep    Esc: cancel")


def calibration_text(calibration):
    return tr("Glasses offset %+.1f ms%s") % (calibration.offset_ms,
                                          tr("  (eyes swapped)") if calibration.swap_eyes else "")


def leap_message(state):
    """What the viewer is told when the Leap Motion comes to `state`; None: nothing."""
    return _LEAP_SAYS.get(state)


# ------------------------------------------------------------------ how it goes
def on_time_share(now, before=None):
    """Share of the screen's pictures seen at the refresh they were made for, since
    `before`; None with too few of them to tell."""
    before = before or {}
    good = now.get('on_time', 0) - before.get('on_time', 0)
    bad = now.get('off_time', 0) - before.get('off_time', 0)
    return good / (good + bad) if good + bad >= 300 else None


def slip_line(slip):
    """A refresh of the screen that did not show what was made for it, in words."""
    ago_ms, refreshes, woke_ms, card_behind = slip
    return ("missed by %d refresh%s %.1f s ago: the presenter slept %.1f ms at most just before, "
            "the card was %d pictures behind at most" % (refreshes, '' if refreshes == 1 else 'es', ago_ms / 1000.0,
                                                         woke_ms, card_behind))


def journal_line(now, before=None):
    """`hitches` counts the times the presenter itself woke up a refresh late; the pictures in
    line take most of them, and only `off_time` says what the screen did."""
    before = before or {}

    def since(key):
        return now.get(key, 0) - before.get(key, 0)

    share = on_time_share(now, before)
    return ("%s%s, screen %.3f Hz, glasses %.3f Hz, %s on time, %d pictures at the wrong refresh (%d late wakes), %d pairs (%d late, %d skipped, "
            "%d refused), film +%d/-%d %s%s, way: %s, lag %d, Leap Motion %s (%d orders, %d skipped)%s" % (
                'relief' if now.get('relief') else 'flat', ' in HDR' if now.get('hdr') else '',
                now.get('screen_hz', 0.0), now.get('beats_hz', 0.0),
                'unknown' if share is None else '%.2f %%' % (100.0 * share), since('off_time'), since('hitches'), since('pairs'),
                since('late'), since('skipped'), since('refused'), since('longer'), since('shorter'),
                'openings' if now.get('by_opening') else 'beats',
                ', sound %+.1f ms from its picture' % now['away_ms'] if now.get('on_grid') else '',
                now.get('way', 'not told'), now.get('lag', -1), now.get('leap', 'off'), since('orders'),
                since('orders_skipped'), ', variable refresh ON' if now.get('variable_refresh') else ''))


__all__ = [
    'CALIBRATION_HELP', 'COMPARE_SWITCH', 'CONVERTED_LEAD_MS', 'Calibration', 'DEFAULT_BEATS', 'G_SYNC_SAYS', 'LABEL', 'HDR_SWITCH', 'LEAD_MS', 'LIT_AT_SIX', 'OPENINGS_SWITCH', 'PACE_SWITCH', 'MIN_SCREEN_HZ', 'MODE', 'OFFSET_LIMIT_MS',
    'OFFSET_STEP_MS', 'NO_RESERVE_SAYS', 'SWITCH', 'Screen', 'allowed_beats', 'available', 'beat_for', 'brighter', 'by_openings', 'calm', 'calibration_text', 'choose_screen', 'comparing',
    'Front', 'device_of', 'enabled', 'foreground', 'hdr_allowed', 'journal_line', 'lead_ms', 'leap_message', 'leap_program', 'light_given_back', 'lit_for', 'on_time_share', 'openings_of', 'pace_allowed', 'pace_for', 'picture_ms',
    'screens', 'slip_line', 'window_rect',
]
