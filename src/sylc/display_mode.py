# -*- coding: utf-8 -*-
"""Automatic frame-packing display mode.

HDMI frame packing is a display TIMING, not a window size: the projector only
enters 3D when the output it receives is 1920x2205 (two 1080p eyes and 45
blank lines) at 23.976 / 24 Hz. Until now the user had to leave that custom
resolution active on the desktop, where it is unusable for anything else.

This module lets the frame-packed output window borrow the mode for exactly as
long as it is fullscreen, and hand the desktop back afterwards:

* the 1920x2205 mode is looked for in the display's RAW mode list as well as
  the ordinary one: Windows hides from the ordinary list every mode the
  monitor's EDID does not name, and a custom resolution is exactly that
  (measured on a Sony projector: the hand-made 1920x2205 is raw-only);
* when the display has no such mode at the content's rate, SyLC borrows
  the timing through the GPU driver (see sylc.nvidia_display) only on a
  display whose EDID declares HDMI 3D, for which 1080p frame packing at
  23.976 / 24 Hz is a mandatory format. Any other display is left strictly
  alone, and so is a display that is already in the mode (the historical
  hand-managed workflow keeps working);
* an existing mode is switched with CDS_FULLSCREEN, Windows' temporary change:
  nothing is written to the registry, so the desktop's own mode stays the
  default one, restored here with the documented NULL / 0 call;
* for a missing timing, an NVIDIA trial lasts until release, with no Save.
  The worker waits for the owner to check the actual signal twice, then
  `on_mode_ready` tells the window to remeasure the relocated projector;
* once Windows accepts a temporary mode, the frame-packed window checks
  the target timing and asks the viewer to confirm a new signal. A timeout
  returns the desktop even if the Qt event loop is still busy.

`Win32Display` is the only part that talks to Windows. `FramePackDisplaySwitch`
holds the policy and takes any object with the same six methods, which is how
the tests drive it without touching a real screen.

The same module answers "which display is the 3D one?" (`Win32Display.displays`
and `choose_frame_pack_display`), so the player can send the frame-packed
output there by itself instead of asking the user to drag a window.
"""

import atexit
import ctypes
import logging
import sys
import threading
import time
from collections import namedtuple
from ctypes import wintypes

logger = logging.getLogger(__name__)

FRAME_PACK_SIZE = (1920, 2205)
# A Blu-ray 3D title is 23.976 fps; used when the content rate is unknown.
_DEFAULT_CONTENT_FPS = 24000.0 / 1001.0

DISP_CHANGE_SUCCESSFUL = 0

# width/height/refresh/bpp describe the mode; x/y locate the display on the
# desktop (meaningful for the CURRENT mode only); `handle` is the backend's own
# description of the mode, opaque to the policy.
DisplayMode = namedtuple(
    'DisplayMode', 'width height refresh bpp interlaced x y handle',
    defaults=(0, 0, None))


def nominal_refresh(hz):
    """Real rate behind the integer Windows reports.

    DEVMODE carries whole hertz, so the NTSC-family rates arrive truncated:
    23 is 23.976, 29 is 29.97, 59 is 59.94. 0 and 1 mean "the hardware's
    default" and tell us nothing.
    """
    hz = int(hz or 0)
    if hz <= 1:
        return None
    if (hz + 1) % 24 == 0 or (hz + 1) % 30 == 0:
        return (hz + 1) * 1000.0 / 1001.0
    return float(hz)


def pick_mode(modes, size=FRAME_PACK_SIZE, fps=None, bpp=None):
    """The mode of `size` whose refresh rate is closest to the content's.

    Interlaced timings are never frame packing. A colour depth equal to the
    desktop's is preferred, so the switch changes the timing and nothing else.
    Returns None when the display offers no such mode.
    """
    try:
        target = float(fps)
        if not 1.0 < target < 1000.0:
            raise ValueError
    except (TypeError, ValueError):
        target = _DEFAULT_CONTENT_FPS
    candidates = [m for m in modes
                  if (m.width, m.height) == tuple(size) and not m.interlaced]
    if bpp and any(m.bpp == bpp for m in candidates):
        candidates = [m for m in candidates if m.bpp == bpp]
    best, best_key = None, None
    for mode in candidates:
        rate = nominal_refresh(mode.refresh)
        # Unknown rate last; then the smallest distance to the content rate;
        # on a tie the higher rate (24.000 over 23.976 for 24.0 content never
        # ties, this only settles exotic lists deterministically).
        key = (rate is None,
               abs(rate - target) if rate is not None else 0.0,
               -(rate or 0.0))
        if best_key is None or key < best_key:
            best, best_key = mode, key
    return best


def frame_pack_rate(fps):
    """Refresh rate, in millihertz, frame packing should run at for `fps`.

    HDMI defines 1080p frame packing at the two film rates only. 23.976 is the
    Blu-ray 3D rate and the default; true 24.000 content, and anything faster
    (which no frame-packing rate can match anyway), gets 24.000.
    """
    try:
        value = float(fps)
    except (TypeError, ValueError):
        return 23976
    if not 1.0 < value < 1000.0:
        return 23976
    return 24000 if value >= 23.99 else 23976


def _runs_at(mode, millihz):
    rate = nominal_refresh(mode.refresh)
    return rate is not None and abs(rate - millihz / 1000.0) < 0.01


# ---------------------------------------------------------------------- EDID
def edid_declares_3d(edid):
    """True when the display's EDID carries the HDMI 3D_present flag.

    The flag lives in the HDMI vendor-specific data block of a CTA-861
    extension. A display that sets it must accept 1080p frame packing at
    23.976 / 24 Hz, which is what makes creating that mode for it safe.
    Anything malformed reads as "no".
    """
    try:
        edid = bytes(edid or b'')
        if len(edid) < 128:
            return False
        for block in range(1, 1 + edid[126]):
            ext = edid[128 * block:128 * (block + 1)]
            if len(ext) < 128 or ext[0] != 0x02:
                continue
            pos, end = 4, min(int(ext[2]), 127)
            while pos < end:
                tag, length = ext[pos] >> 5, ext[pos] & 0x1F
                body = ext[pos + 1:pos + 1 + length]
                pos += 1 + length
                if tag != 3 or length < 8 or body[0:3] != b'\x03\x0c\x00':
                    continue
                flags = body[7]
                index = 8
                if flags & 0x80:        # latency fields
                    index += 2
                if flags & 0x40:        # interlaced latency fields
                    index += 2
                if flags & 0x20 and index < length and body[index] & 0x80:
                    return True
        return False
    except Exception:
        return False


def edid_monitor_name(edid):
    """The display's own name (EDID descriptor 0xFC), or ''."""
    try:
        edid = bytes(edid or b'')
        for offset in (54, 72, 90, 108):
            desc = edid[offset:offset + 18]
            if len(desc) == 18 and desc[0:3] == b'\x00\x00\x00' and desc[3] == 0xFC:
                return desc[5:18].split(b'\n')[0].decode('ascii', 'replace').strip()
    except Exception:
        pass
    return ''


# One display of the desktop. x/y/width/height are its rectangle in physical
# pixels; `model` is the EDID product id Windows files it under ("SNY6303").
DisplayInfo = namedtuple(
    'DisplayInfo', 'device name model primary x y width height declares_3d')


def choose_frame_pack_display(displays, has_mode, avoid=None, preferred=None):
    """The display the frame-packed picture belongs on, or None.

    A display qualifies when its EDID declares HDMI 3D or when it already has
    a frame-packing mode (a hand-made custom resolution on a display that does
    not advertise 3D). `avoid` is the display the player's own window is on:
    covering the controls with the 3D picture is never automatic. `preferred`
    is the optional 'frame_packing_display' setting -- a device name, model id
    or display name -- and wins over the automatic choice.
    """
    displays = [d for d in displays if d.device != avoid]
    wanted = str(preferred or '').strip().lower()
    if wanted:
        for d in displays:
            if wanted in (d.device.lower(), d.model.lower(), d.name.lower()):
                return d
        for d in displays:
            if wanted in d.name.lower():
                return d
    best, best_key = None, None
    for d in displays:
        try:
            mode = bool(has_mode(d.device))
        except Exception:
            mode = False
        if not (d.declares_3d or mode):
            continue
        # Declared AND ready first; a secondary display before the primary one.
        key = (not (d.declares_3d and mode), not d.declares_3d, bool(d.primary))
        if best_key is None or key < best_key:
            best, best_key = d, key
    return best


# --------------------------------------------------------------------- Win32
_CCHDEVICENAME = 32
_ENUM_CURRENT_SETTINGS = 0xFFFFFFFF  # (DWORD)-1
_MONITOR_DEFAULTTONEAREST = 2
_EDS_RAWMODE = 0x00000002
_EDD_GET_DEVICE_INTERFACE_NAME = 0x00000001
_DISPLAY_DEVICE_ATTACHED_TO_DESKTOP = 0x00000001
_DISPLAY_DEVICE_PRIMARY_DEVICE = 0x00000004
_DISPLAY_DEVICE_ACTIVE = 0x00000001
_CDS_TEST = 0x00000002
_CDS_FULLSCREEN = 0x00000004
_DM_INTERLACED = 0x00000002
_DM_BITSPERPEL = 0x00040000
_DM_PELSWIDTH = 0x00080000
_DM_PELSHEIGHT = 0x00100000
_DM_DISPLAYFLAGS = 0x00200000
_DM_DISPLAYFREQUENCY = 0x00400000
# A display lists a few hundred modes at most; this only bounds a broken driver.
_MAX_MODES = 8192


class _POINTL(ctypes.Structure):
    _fields_ = [('x', wintypes.LONG), ('y', wintypes.LONG)]


class _DEVMODEW(ctypes.Structure):
    # Display variant of DEVMODEW (220 bytes): the printer/display unions are
    # spelled out with the display members.
    _fields_ = [
        ('dmDeviceName', wintypes.WCHAR * _CCHDEVICENAME),
        ('dmSpecVersion', wintypes.WORD),
        ('dmDriverVersion', wintypes.WORD),
        ('dmSize', wintypes.WORD),
        ('dmDriverExtra', wintypes.WORD),
        ('dmFields', wintypes.DWORD),
        ('dmPosition', _POINTL),
        ('dmDisplayOrientation', wintypes.DWORD),
        ('dmDisplayFixedOutput', wintypes.DWORD),
        ('dmColor', ctypes.c_short),
        ('dmDuplex', ctypes.c_short),
        ('dmYResolution', ctypes.c_short),
        ('dmTTOption', ctypes.c_short),
        ('dmCollate', ctypes.c_short),
        ('dmFormName', wintypes.WCHAR * 32),
        ('dmLogPixels', wintypes.WORD),
        ('dmBitsPerPel', wintypes.DWORD),
        ('dmPelsWidth', wintypes.DWORD),
        ('dmPelsHeight', wintypes.DWORD),
        ('dmDisplayFlags', wintypes.DWORD),
        ('dmDisplayFrequency', wintypes.DWORD),
        ('dmICMMethod', wintypes.DWORD),
        ('dmICMIntent', wintypes.DWORD),
        ('dmMediaType', wintypes.DWORD),
        ('dmDitherType', wintypes.DWORD),
        ('dmReserved1', wintypes.DWORD),
        ('dmReserved2', wintypes.DWORD),
        ('dmPanningWidth', wintypes.DWORD),
        ('dmPanningHeight', wintypes.DWORD),
    ]


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ('cbSize', wintypes.DWORD),
        ('rcMonitor', wintypes.RECT),
        ('rcWork', wintypes.RECT),
        ('dwFlags', wintypes.DWORD),
        ('szDevice', wintypes.WCHAR * _CCHDEVICENAME),
    ]


class _DISPLAY_DEVICEW(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD),
        ('DeviceName', wintypes.WCHAR * 32),
        ('DeviceString', wintypes.WCHAR * 128),
        ('StateFlags', wintypes.DWORD),
        ('DeviceID', wintypes.WCHAR * 128),
        ('DeviceKey', wintypes.WCHAR * 128),
    ]


class Win32Display:
    """The user32 calls behind a display-mode change, plus read-only display
    discovery (which displays exist, and what their EDID says)."""

    def __init__(self):
        # A private handle: its prototypes must not leak onto the shared
        # ctypes.windll.user32 the rest of the player calls untyped.
        user32 = ctypes.WinDLL('user32', use_last_error=True)
        self._monitor_from_window = user32.MonitorFromWindow
        self._monitor_from_window.argtypes = [wintypes.HWND, wintypes.DWORD]
        self._monitor_from_window.restype = wintypes.HANDLE
        self._get_monitor_info = user32.GetMonitorInfoW
        self._get_monitor_info.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_MONITORINFOEXW)]
        self._get_monitor_info.restype = wintypes.BOOL
        self._enum_settings = user32.EnumDisplaySettingsExW
        self._enum_settings.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(_DEVMODEW),
            wintypes.DWORD]
        self._enum_settings.restype = wintypes.BOOL
        self._change_settings = user32.ChangeDisplaySettingsExW
        self._change_settings.argtypes = [
            wintypes.LPCWSTR, ctypes.POINTER(_DEVMODEW), wintypes.HWND,
            wintypes.DWORD, wintypes.LPVOID]
        self._change_settings.restype = wintypes.LONG
        self._enum_devices = user32.EnumDisplayDevicesW
        self._enum_devices.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(_DISPLAY_DEVICEW),
            wintypes.DWORD]
        self._enum_devices.restype = wintypes.BOOL

    def device_for_window(self, hwnd):
        """Device name of the display the window is (mostly) on."""
        monitor = self._monitor_from_window(
            wintypes.HWND(int(hwnd)), _MONITOR_DEFAULTTONEAREST)
        if not monitor:
            return None
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not self._get_monitor_info(monitor, ctypes.byref(info)):
            return None
        return info.szDevice or None

    def _read(self, device, index, flags=0):
        devmode = _DEVMODEW()
        devmode.dmSize = ctypes.sizeof(_DEVMODEW)
        if not self._enum_settings(device, index, ctypes.byref(devmode), flags):
            return None
        return DisplayMode(
            int(devmode.dmPelsWidth), int(devmode.dmPelsHeight),
            int(devmode.dmDisplayFrequency), int(devmode.dmBitsPerPel),
            bool(devmode.dmDisplayFlags & _DM_INTERLACED),
            int(devmode.dmPosition.x), int(devmode.dmPosition.y), devmode)

    def current_mode(self, device):
        return self._read(device, _ENUM_CURRENT_SETTINGS)

    def modes(self, device):
        """Every mode the display can be put in, in its present orientation.

        The ordinary list first, then the modes only the RAW list has.
        Windows prunes the ordinary list down to what the monitor's EDID
        names, which drops custom resolutions -- the frame-packing mode among
        them. Nothing is applied on the strength of this list alone: the
        switch still asks the driver (CDS_TEST) about the one mode it picks.
        """
        found, seen = [], set()
        for flags in (0, _EDS_RAWMODE):
            for index in range(_MAX_MODES):
                mode = self._read(device, index, flags)
                if mode is None:
                    break
                key = mode[:5]
                if key not in seen:
                    seen.add(key)
                    found.append(mode)
        return found

    # ------------------------------------------------------------ discovery
    def _devices(self, parent=None, flags=0):
        for index in range(64):
            info = _DISPLAY_DEVICEW()
            info.cb = ctypes.sizeof(_DISPLAY_DEVICEW)
            if not self._enum_devices(parent, index, ctypes.byref(info), flags):
                return
            yield info

    def _monitor(self, device):
        """(model id, EDID bytes or None) of the monitor on `device`."""
        monitors = list(self._devices(device, _EDD_GET_DEVICE_INTERFACE_NAME))
        monitors.sort(key=lambda m: not m.StateFlags & _DISPLAY_DEVICE_ACTIVE)
        for monitor in monitors:
            # \\?\DISPLAY#<model>#<instance>#{interface guid}
            parts = monitor.DeviceID.split('#')
            if len(parts) < 3:
                continue
            edid = None
            try:
                import winreg
                key = (r'SYSTEM\CurrentControlSet\Enum\DISPLAY\%s\%s'
                       r'\Device Parameters' % (parts[1], parts[2]))
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                    edid = bytes(winreg.QueryValueEx(handle, 'EDID')[0])
            except Exception:
                edid = None
            return parts[1], edid
        return '', None

    def active_signals(self, device):
        from sylc.display_signal import active_signals
        return active_signals(device)

    def monitor_edid(self, device):
        return self._monitor(device)[1]

    def declares_3d(self, device):
        """Does the display on `device` advertise HDMI 3D in its EDID?"""
        return edid_declares_3d(self._monitor(device)[1])

    def displays(self):
        """Every display that is part of the desktop, as DisplayInfo."""
        found = []
        for adapter in self._devices():
            if not adapter.StateFlags & _DISPLAY_DEVICE_ATTACHED_TO_DESKTOP:
                continue
            device = adapter.DeviceName
            mode = self.current_mode(device)
            if mode is None:
                continue
            model, edid = self._monitor(device)
            found.append(DisplayInfo(
                device, edid_monitor_name(edid) or model or device, model,
                bool(adapter.StateFlags & _DISPLAY_DEVICE_PRIMARY_DEVICE),
                mode.x, mode.y, mode.width, mode.height,
                edid_declares_3d(edid)))
        return found

    def _request(self, mode):
        # The structure Windows itself filled in, as the documentation asks,
        # but naming ONLY the timing: the position, orientation and scaling
        # members of an enumerated mode are not this display's and must not be
        # applied to it.
        devmode = _DEVMODEW.from_buffer_copy(mode.handle)
        devmode.dmFields = (_DM_PELSWIDTH | _DM_PELSHEIGHT | _DM_BITSPERPEL
                            | _DM_DISPLAYFREQUENCY | _DM_DISPLAYFLAGS)
        return devmode

    def test(self, device, mode):
        """Ask the driver whether the mode would be accepted. Changes nothing."""
        return int(self._change_settings(
            device, ctypes.byref(self._request(mode)), None, _CDS_TEST, None))

    def apply_temporary(self, device, mode):
        """Switch for this session only: the registry keeps the desktop's mode."""
        return int(self._change_settings(
            device, ctypes.byref(self._request(mode)), None,
            _CDS_FULLSCREEN, None))

    def restore(self, device):
        """Back to the mode stored in the registry (the desktop's own)."""
        return int(self._change_settings(device, None, None, 0, None))


# -------------------------------------------------------------------- policy
# Displays this process has put in a borrowed mode: device -> backend. Plain
# dict operations only, so the last-resort paths below can read it without a
# lock while another thread is wedged.
_borrowed = {}
_atexit_armed = False
# Prevent repeated blinks on failure. A successful temporary loan must be
# available again the next time the user enters fullscreen.
_creation_tried = set()


def restore_borrowed_displays(timeout=None):
    """Hand every borrowed display back NOW. Lock-free and silent.

    For the paths that never reach a window's own release: interpreter exit
    (atexit) and the player's forced exit, which calls this with a `timeout`
    -- the restore then runs on a helper thread so that a display driver that
    does not answer cannot keep a process that must die alive.
    """
    def _restore():
        for device, backend in list(_borrowed.items()):
            _borrowed.pop(device, None)
            try:
                backend.restore(device)
            except Exception:
                pass

    if not _borrowed:
        return
    if timeout is None:
        _restore()
        return
    worker = threading.Thread(target=_restore, name="display-restore", daemon=True)
    worker.start()
    worker.join(timeout)


def _spawn_thread(job):
    threading.Thread(target=job, name="frame-pack-mode", daemon=True).start()


def _arm_exit_restore():
    global _atexit_armed
    if not _atexit_armed:
        _atexit_armed = True
        atexit.register(restore_borrowed_displays)


class FramePackDisplaySwitch:
    """Puts ONE display in frame-packing mode and gives it back.

    engage() and release() are idempotent, never raise, and return True only
    when they actually changed the display mode -- the caller's cue to measure
    the screen again. The switch only ever restores a mode it set itself.
    """

    def __init__(self, backend=None, size=FRAME_PACK_SIZE, creator=None,
                 spawn=None):
        self._backend = backend
        # How a mode creation is run (`spawn(job)`): a daemon thread, unless a
        # test wants to run the job itself.
        self._spawn = spawn or _spawn_thread
        self._creating = False
        # Called with no argument when a mode creation has ended, whatever its
        # outcome, FROM THE WORKER THREAD: the owner's cue to engage() again.
        self.on_mode_ready = None
        # `creator` makes a missing frame-packing mode: any object with
        # create(device, millihz) -> bool. Left to None it is the GPU driver's
        # own (sylc.nvidia_display), but ONLY next to the real Windows backend
        # and the real frame-packing size -- a switch built on a stand-in
        # backend, or for another size, never reaches a driver.
        self._creator = creator
        self._own_creator = (backend is None and creator is None
                             and tuple(size) == FRAME_PACK_SIZE)
        self._size = (int(size[0]), int(size[1]))
        self._device = None        # display currently borrowed, or None
        self._last_device = None   # last display touched, for display_rect()
        self._reported = set()     # devices whose "left alone" reason is logged
        # Optional UI, installed only on the frame-packed output. The timer
        # and restore are independent of Qt (a driver may stall presentation).
        self.trial = None
        self._lock = threading.Lock()
        self._timer = None
        self._expired = False
        self._restoring = False
        self._owner = None
        self._pending_timer = None
        self._retry_after_return = False
        self.last_change_ts = 0.0

    @property
    def engaged(self):
        return self._device is not None

    @property
    def creating(self):
        """Is the driver being asked for a missing mode right now?"""
        return self._creating

    @property
    def preparing_temporary(self):
        return self._owner is not None and not self.engaged

    def _display(self):
        if self._backend is None:
            if sys.platform != 'win32':
                return None
            self._backend = Win32Display()
        return self._backend

    def _note_once(self, device, reason):
        # One line per display and reason: this runs on every fullscreen entry.
        if (device, reason) not in self._reported:
            self._reported.add((device, reason))
            logger.info("[DISPLAY] %s: %s -- display mode left as it is",
                        device or 'display', reason)

    def engage(self, hwnd, fps=None):
        """Switch the display under `hwnd` to frame packing, if it offers it."""
        with self._lock:
            if self._device is not None:
                return False
            if self._restoring:
                self._retry_after_return = True
                return False
        try:
            return self._engage(hwnd, fps)
        except Exception:
            logger.exception("[DISPLAY] frame-packing mode switch failed")
            self.release()
            return False

    def prepare(self, device, fps=None):
        """Make sure `device` will have its frame-packing mode, ahead of time.

        True when the mode is being created (just started, or already under
        way): on_mode_ready will say when. False when there is nothing to
        wait for -- the mode exists, or this display cannot be given one.

        This is how the player creates the mode BEFORE it moves the 3D output
        onto the display: a window that presents on a display while the
        driver tries a timing on it is held for the whole trial (measured:
        nine seconds of frozen picture and a decoder backlog behind it).
        """
        with self._lock:
            if self._device is not None:
                return False
            if self._restoring:
                self._retry_after_return = True
                return True
        try:
            if self._creating:
                return True
            if self._owner is not None:
                return False
            display = self._display()
            if display is None or not device:
                return False
            current = display.current_mode(device)
            if current is None or (current.width, current.height) == self._size:
                return False
            mode = pick_mode(display.modes(device), self._size, fps, current.bpp)
            wanted = frame_pack_rate(fps)
            if mode is not None and _runs_at(mode, wanted):
                return False
            return self._begin_creation(display, device, wanted, current)
        except Exception:
            logger.exception("[DISPLAY] could not prepare the frame-packing mode")
            return False

    def _engage(self, hwnd, fps):
        display = self._display()
        if display is None or self._creating:
            return False
        # TryCustomDisplay can move the monitor. Follow the actual loan,
        # not the monitor that happens to be under the old window rectangle.
        with self._lock:
            owner = self._owner
            if owner is not None:
                if self._pending_timer is None:
                    return False
                self._pending_timer.cancel()
                self._pending_timer = None
                self._device = owner.device
                _creation_tried.discard((owner.device, owner.rate))
        if owner is not None:
            if owner.rate != frame_pack_rate(fps):
                self.release()
                return False
            if self.trial is not None:
                self._arm_trial(display, owner.device, owner.rate, owner.rate // 1000)
            return True
        device = display.device_for_window(hwnd)
        if not device:
            return False
        current = display.current_mode(device)
        if current is None:
            return False
        width, height = self._size
        if (current.width, current.height) == self._size:
            # Set up by hand, as before this feature existed: not ours to undo.
            self._note_once(device, "already in %dx%d" % self._size)
            return False
        mode = pick_mode(display.modes(device), self._size, fps, current.bpp)
        wanted = frame_pack_rate(fps)
        if mode is None or not _runs_at(mode, wanted):
            # No frame-packing mode, or only one at the other film rate. While
            # the driver is trying a timing on this display, stay out of its
            # way: on_mode_ready says when to come back.
            if self._creating or self._begin_creation(display, device, wanted,
                                                      current):
                return False
        if mode is None:
            self._note_once(device, "no %dx%d mode on this display" % self._size)
            return False
        verdict = display.test(device, mode)
        if verdict != DISP_CHANGE_SUCCESSFUL:
            self._note_once(device, "the driver refused %dx%d@%d (code %d)"
                            % (width, height, mode.refresh, verdict))
            return False
        if self.trial is not None:
            from sylc.display_signal import log_desktop
            log_desktop(display, device, 'before')
        # From here on the display may have changed even if a call reports
        # failure, so arm every restore path before asking for the change.
        self._device = self._last_device = device
        _borrowed[device] = display
        _arm_exit_restore()
        self.last_change_ts = time.monotonic()
        result = display.apply_temporary(device, mode)
        self.last_change_ts = time.monotonic()
        if result == DISP_CHANGE_SUCCESSFUL and self.trial is not None:
            self._arm_trial(display, device, wanted, mode.refresh)
        after = display.current_mode(device) if result == DISP_CHANGE_SUCCESSFUL else None
        if after is None or (after.width, after.height) != self._size:
            logger.warning("[DISPLAY] %s did not enter %dx%d@%d (code %s): "
                           "restoring the desktop mode",
                           device, width, height, mode.refresh, result)
            self.release()
            return False
        logger.info("[DISPLAY] %s: Windows desktop now %dx%d@%d (desktop was "
                    "%dx%d@%d)", device, width, height, after.refresh,
                    current.width, current.height, current.refresh)
        return True

    def _mode_creator(self):
        if self._creator is None and self._own_creator:
            self._own_creator = False
            try:
                from sylc.nvidia_display import NvidiaFramePacking
                self._creator = NvidiaFramePacking()
            except Exception:
                logger.exception("[DISPLAY] no frame-packing mode creator")
        return self._creator

    def _begin_creation(self, display, device, millihz, desktop):
        """Have the GPU driver add the frame-packing mode this display lacks.

        Once per display and rate on failure, and only for a display
        that declares HDMI 3D. Returns True when the request was
        started; it then runs on its own and ends with on_mode_ready().
        """
        if (device, millihz) in _creation_tried:
            return False
        declares = getattr(display, 'declares_3d', None)
        if declares is None or not declares(device):
            return False
        creator = self._mode_creator()
        if creator is None or device in _borrowed:
            return False
        temporary = getattr(creator, 'temporary', None)
        if temporary is not None:
            owner = temporary(device, millihz)
            if owner is None:
                return False
            return self._begin_temporary(display, owner)
        _creation_tried.add((device, millihz))
        self._creating = True
        self.last_change_ts = time.monotonic()
        self._last_device = device
        # The trial is a real mode change: every exit path must undo it.
        _borrowed[device] = display
        _arm_exit_restore()
        logger.info("[DISPLAY] %s declares HDMI 3D but has no %dx%d mode at "
                    "%.3f Hz: creating it (one-time, the display blinks)",
                    device, self._size[0], self._size[1], millihz / 1000.0)

        def job():
            try:
                self._create_mode(display, creator, device, millihz, desktop)
            finally:
                if self._device != device:
                    _borrowed.pop(device, None)
                self._creating = False
                self.last_change_ts = time.monotonic()
                self._notify_ready()

        try:
            self._spawn(job)
        except Exception:
            logger.exception("[DISPLAY] could not start the mode creation")
            _borrowed.pop(device, None)
            self._creating = False
            return False
        return True

    def _begin_temporary(self, display, owner):
        device, rate = owner.device, owner.rate
        logger.info("[DISPLAY] %s: requesting temporary NVIDIA %dx%d at %.3f Hz",
                    device, *self._size, rate / 1000)
        if self.trial is not None:
            from sylc.display_signal import log_desktop
            log_desktop(display, device, 'before')
        _arm_exit_restore()
        _creation_tried.add((device, rate))
        self._last_device = device
        self._owner = _borrowed[device] = owner
        self._creating = True
        self.last_change_ts = time.monotonic()

        def unclaimed():
            with self._lock:
                if self._owner is not owner or self._pending_timer is None:
                    return
                self._pending_timer = self._owner = None
                self._restoring = True
            self._return_owner(owner)

        def job():
            ready = False
            try:
                ready = owner.start()
            except Exception:
                logger.exception("[DISPLAY] temporary NVIDIA mode failed")
            with self._lock:
                if self._owner is owner and ready:
                    self._pending_timer = threading.Timer(10, unclaimed)
                    self._pending_timer.daemon = True
                    self._pending_timer.start()
                else:
                    self._owner = None
                    self._restoring = True
                    ready = False
                self._creating = False
                self.last_change_ts = time.monotonic()
            if not ready:
                self._return_owner(owner, notify=True)
            else:
                self._notify_ready()

        try:
            self._spawn(job)
        except Exception:
            self._owner = None
            self._creating = False
            _borrowed.pop(device, None)
            raise
        return True

    def _notify_ready(self):
        if self.on_mode_ready is not None:
            try:
                self.on_mode_ready()
            except Exception:
                logger.exception("[DISPLAY] mode-ready notification failed")

    def _return_owner(self, owner, notify=False):
        try:
            self._restore(owner.device, owner)
        finally:
            with self._lock:
                self._restoring = False
                retry, self._retry_after_return = self._retry_after_return, False
            if notify or retry:
                self._notify_ready()

    def _create_mode(self, display, creator, device, millihz, desktop):
        made = False
        try:
            made = bool(creator.create(device, millihz))
        except Exception:
            logger.exception("[DISPLAY] creating the frame-packing mode failed")
        # Trying a timing goes through a real mode change, and the driver's
        # own way back does not always land on the mode it left (measured:
        # 1080p24 came back as 1080p23.976). Put the desktop mode back.
        try:
            now = display.current_mode(device)
            if now is None or now[:3] != desktop[:3]:
                display.restore(device)
        except Exception:
            logger.exception("[DISPLAY] could not restore the desktop mode")
        if not made:
            logger.info("[DISPLAY] %s: the driver did not create the mode",
                        device)
        return made

    def _arm_trial(self, display, device, wanted, selected):
        token = object()
        seconds = self.trial.seconds
        self._deadline = time.monotonic() + seconds
        self._token = token
        self._timer = threading.Timer(seconds, self._expire, args=(token,))
        self._timer.daemon = True
        self._timer.start()
        self.trial.begin(token, self._deadline, display, device, wanted, selected)

    def confirm(self, token):
        """Only this trial, while it is still live. The display stays borrowed."""
        with self._lock:
            if (self._timer is None or token is not self._token
                    or time.monotonic() >= self._deadline):
                return False
            self._timer.cancel()
            self._timer = None
            return True

    def _expire(self, token):
        # Do not call Qt or hold a lock across the driver call. Leave the
        # device claimed until the UI processes the corresponding exit so
        # a queued resize/show cannot immediately re-engage frame packing.
        with self._lock:
            if self._timer is None or token is not self._token:
                return
            self._timer = None
            self._expired = self._restoring = True
            device = self._device
            owner, self._owner = self._owner, None
        logger.warning("[DISPLAY] %s: frame packing unconfirmed, timed restore", device)
        try:
            self._restore(device, owner)
        finally:
            with self._lock:
                self._restoring = False
                retry, self._retry_after_return = self._retry_after_return, False
            try:
                self.trial.timedOut.emit(token)
            except RuntimeError:  # output already destroyed
                pass
            if retry:
                self._notify_ready()

    def release(self):
        """Give the borrowed display its desktop mode back, exactly once."""
        with self._lock:
            device, self._device = self._device, None
            owner, self._owner = self._owner, None
            if owner is not None:
                if self._creating:
                    _creation_tried.discard((owner.device, owner.rate))
                    owner.cancel()
                    return False  # startup worker owns the final wait
                if self._pending_timer is not None:
                    self._pending_timer.cancel()
                    self._pending_timer = None
                self._restoring = True
            elif device is None:
                return False
            expired, self._expired = self._expired, False
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        try:
            if self.trial is not None:
                self.trial.dismiss()
        finally:
            # A failed timed restore leaves the loan outstanding. Retry on
            # the GUI thread once the driver has returned, never concurrently.
            if owner is not None:
                owner.cancel()
                try:
                    self._spawn(lambda: self._return_owner(owner))
                except Exception:
                    self._return_owner(owner)
            elif not expired or (not self._restoring and _borrowed.get(device) is self._backend):
                self._restore(device)
        return True

    def _restore(self, device, owner=None):
        # Leave a failed restore on the exit safety net.
        try:
            result = (owner or self._display()).restore(device)
            self.last_change_ts = time.monotonic()
            if result == DISP_CHANGE_SUCCESSFUL:
                _borrowed.pop(device, None)
                logger.info("[DISPLAY] %s: desktop mode restored", device)
                if self.trial is not None:
                    from sylc.display_signal import log_desktop
                    log_desktop(self._display(), device, 'restored')
            else:
                logger.warning("[DISPLAY] %s: restoring the desktop mode "
                               "returned code %s", device, result)
        except Exception:
            logger.exception("[DISPLAY] could not restore the desktop mode")

    def display_rect(self):
        """(x, y, w, h) of the last display touched, as it is NOW, or None."""
        if self._last_device is None:
            return None
        try:
            mode = self._display().current_mode(self._last_device)
        except Exception:
            return None
        if mode is None or mode.width <= 0 or mode.height <= 0:
            return None
        return (mode.x, mode.y, mode.width, mode.height)


__all__ = [
    'DISP_CHANGE_SUCCESSFUL', 'DisplayInfo', 'DisplayMode', 'FRAME_PACK_SIZE',
    'FramePackDisplaySwitch', 'Win32Display', 'choose_frame_pack_display',
    'edid_declares_3d', 'edid_monitor_name', 'frame_pack_rate',
    'nominal_refresh', 'pick_mode', 'restore_borrowed_displays',
]
