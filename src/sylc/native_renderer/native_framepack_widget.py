"""NativeFramepackWidget — the player's sole video display widget, backed by the
native C++ D3D11 renderer.

The player injects this for both the embedded 2D view and the detached framepack
window, so all video output is produced by the native renderer (no tobytes/QByteArray
upload copy, no Qt RHI overhead). It replaced the former Qt RHI widget
(FramepackingDisplayWidgetD3D11), now removed.

It implements the subset of the widget contract the player actually calls on the
display widget (verified by grep): set_frame_yuv_views, set_stereo_mode,
pause_rendering, resume_rendering, clear_textures, set_subtitle, clear_subtitle,
set_hud, clear_hud, plus the deprecated set_frame_fast (no-op) and
refresh_sdr_white_level.

Frame delivery runs on the GUI thread (the frameYUVReady QueuedConnection slot),
reusing the player's existing pacing + serialization. The decode-thread raw-pointer
push (Copy #1 elimination) is the subsequent step (S5b).
"""
import logging
import os
import threading
import time
import numpy as np
from PySide6.QtWidgets import QWidget
from PySide6.QtCore import Qt, Signal

from sylc import picture_format
from sylc.synth3d_delivery import LeadCache

logger = logging.getLogger("SyLC.NativeWidget")

# 'glasses' deliberately shares SBS's value: it IS the side-by-side arrangement.
# The distinct key exists so the window can choose a 3840x1080 geometry for it
# (see Framepacking3DWindow.apply_output_geometry), not so the shader differs.
_MODE = {'2d': 0, 'framepack': 1, 'sbs': 2, 'tab': 3, 'glasses': 2,
         # one eye over the whole surface, drawn twice (sylc.shutter_output)
         'shutter': 4}


# All native presentation surfaces see the same immutable decoded arrays on
# the GUI thread. Share the persistent NVOFA session and the most recent result
# so a simultaneous embedded preview + framepack window does not run optical
# flow twice for one media-PTS pair.
_LOOKAHEAD_FLOW_CACHE = {
    'session': None, 'grid': None, 'key': None, 'result': None,
}


def _safety_valve_local_requested():
    """The warp's safety valve: local (default) or the historical one
    (SYLC_SYNTH3D_SAFETY_VALVE=screen)."""
    return os.environ.get(
        "SYLC_SYNTH3D_SAFETY_VALVE", "local").strip().lower() != "screen"


def _contour_layers_requested():
    """The warp's contours at depth steps: two layers (default) or the
    single stretched picture (SYLC_SYNTH3D_CONTOUR_LAYERS=0)."""
    return os.environ.get("SYLC_SYNTH3D_CONTOUR_LAYERS", "1").strip() != "0"


def _array_pointer(array):
    try:
        return int(array.__array_interface__['data'][0])
    except Exception:
        return id(array)


def _lookahead_luma8(luma, width, height, plane_scale):
    """Compact uint8 luma accepted by NVOFA, preserving 8/10-bit levels."""
    import cv2
    src = np.asarray(luma)
    if src.dtype == np.uint8:
        compact = src
    elif src.dtype == np.uint16:
        compact = np.clip(
            src.astype(np.float32) * (float(plane_scale) * 255.0 / 65535.0)
            + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        raise TypeError("lookahead luma must be uint8 or uint16")
    if compact.shape != (height, width):
        compact = cv2.resize(
            compact, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(compact, dtype=np.uint8)


def _estimate_shared_lookahead_flow(current_y, future_y, width, height,
                                    current_pts, future_pts, plane_scale):
    """Return coarse current->future NVOFA flow and its measured hot cost."""
    key = (int(width), int(height), float(current_pts), float(future_pts),
           _array_pointer(current_y), _array_pointer(future_y))
    cached = _LOOKAHEAD_FLOW_CACHE
    if cached['key'] == key and cached['result'] is not None:
        return cached['result']
    import mvc_demuxer_cpp as native
    if not hasattr(native, 'NvofFlow'):
        raise RuntimeError("this native module has no NvofFlow backend")
    grid = (int(width), int(height))
    if cached['session'] is None or cached['grid'] != grid:
        cached['session'] = native.NvofFlow(width, height, 'medium', 4)
        cached['grid'] = grid
        cached['key'] = cached['result'] = None
    current8 = _lookahead_luma8(current_y, width, height, plane_scale)
    future8 = _lookahead_luma8(future_y, width, height, plane_scale)
    started = time.perf_counter()
    fx, fy, quality = cached['session'].estimate(current8, future8)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    result = (np.ascontiguousarray(fx, dtype=np.float32),
              np.ascontiguousarray(fy, dtype=np.float32),
              np.ascontiguousarray(quality, dtype=np.float32), elapsed_ms)
    cached['key'] = key
    cached['result'] = result
    return result


def _pct(sorted_vals, q):
    """p-quantile of an already-sorted list (nearest-rank). 0.0 on empty."""
    if not sorted_vals:
        return 0.0
    idx = int(q * (len(sorted_vals) - 1) + 0.5)
    if idx >= len(sorted_vals):
        idx = len(sorted_vals) - 1
    return sorted_vals[idx]


_DISPLAY_SAID = {}      # what the journal was last told of each display


def query_display_hdr(hwnd=None):
    """(Windows HDR on, SDR white level in scRGB units) of the monitor that
    holds `hwnd` -- the primary display when there is no window yet.

    HDR on = DISPLAYCONFIG advanced colour ENABLED for that monitor's target;
    the SDR white level is SDRWhiteLevel / 1000 (1000 = 80 cd/m2 = scRGB 1.0).
    A display path is DISPLAYCONFIG_PATH_INFO: sourceInfo (uint32 0..4: adapter
    LUID, source id, ...) then targetInfo (uint32 5..16: adapter LUID, target
    id, ...). Until 2026-12-09 the target was read from uint32 8..10 (mode
    index, output technology, rotation): Windows answered "invalid parameter"
    and every display was taken for SDR. (False, 1.0) when Windows does not
    answer."""
    import ctypes
    from ctypes import Structure, byref, c_int32, c_uint32, c_ulong, sizeof
    try:
        class HEADER(Structure):
            _fields_ = [("type", c_uint32), ("size", c_uint32), ("lo", c_uint32),
                        ("hi", c_int32), ("id", c_uint32)]

        class SOURCE_NAME(Structure):
            _fields_ = [("header", HEADER), ("name", ctypes.c_wchar * 32)]

        class ADVANCED_COLOR(Structure):
            _fields_ = [("header", HEADER), ("value", c_uint32), ("encoding", c_uint32),
                        ("bpc", c_uint32)]

        class WHITE_LEVEL(Structure):
            _fields_ = [("header", HEADER), ("level", c_uint32)]

        class PATH(Structure):
            _fields_ = [("data", c_uint32 * 18)]

        class MODE(Structure):
            _fields_ = [("data", c_uint32 * 16)]

        class RECT(Structure):
            _fields_ = [("l", c_int32), ("t", c_int32), ("r", c_int32), ("b", c_int32)]

        class MONITORINFOEX(Structure):
            _fields_ = [("cbSize", c_ulong), ("rcMonitor", RECT), ("rcWork", RECT),
                        ("dwFlags", c_ulong), ("szDevice", ctypes.c_wchar * 32)]

        user32 = ctypes.windll.user32
        user32.MonitorFromWindow.restype = ctypes.c_void_p
        user32.MonitorFromWindow.argtypes = [ctypes.c_void_p, c_uint32]
        user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        # MONITOR_DEFAULTTONEAREST for a window; the primary monitor without one
        monitor = user32.MonitorFromWindow(ctypes.c_void_p(int(hwnd or 0)), 2 if hwnd else 1)
        wanted = None
        if monitor:
            info = MONITORINFOEX()
            info.cbSize = sizeof(MONITORINFOEX)
            if user32.GetMonitorInfoW(ctypes.c_void_p(monitor), byref(info)):
                wanted = info.szDevice
        n_paths, n_modes = c_uint32(0), c_uint32(0)
        if (user32.GetDisplayConfigBufferSizes(2, byref(n_paths), byref(n_modes)) != 0
                or n_paths.value == 0):        # 2 = QDC_ONLY_ACTIVE_PATHS
            return False, 1.0
        paths, modes = (PATH * n_paths.value)(), (MODE * n_modes.value)()
        if user32.QueryDisplayConfig(2, byref(n_paths), paths, byref(n_modes), modes, None) != 0:
            return False, 1.0
        chosen = paths[0].data
        for i in range(n_paths.value):
            d = paths[i].data
            name = SOURCE_NAME()
            name.header.type, name.header.size = 1, sizeof(SOURCE_NAME)   # GET_SOURCE_NAME
            name.header.lo, name.header.hi, name.header.id = d[0], d[1], d[2]
            if user32.DisplayConfigGetDeviceInfo(byref(name)) == 0 and name.name == wanted:
                chosen = d
                break
        colour = ADVANCED_COLOR()
        colour.header.type, colour.header.size = 9, sizeof(ADVANCED_COLOR)  # GET_ADVANCED_COLOR_INFO
        colour.header.lo, colour.header.hi, colour.header.id = chosen[5], chosen[6], chosen[7]
        white = WHITE_LEVEL()
        white.header.type, white.header.size = 11, sizeof(WHITE_LEVEL)     # GET_SDR_WHITE_LEVEL
        white.header.lo, white.header.hi, white.header.id = chosen[5], chosen[6], chosen[7]
        enabled = (user32.DisplayConfigGetDeviceInfo(byref(colour)) == 0
                   and hdr_from_advanced_color(colour.value))
        level = (white.level / 1000.0
                 if user32.DisplayConfigGetDeviceInfo(byref(white)) == 0 and white.level else 1.0)
        if _DISPLAY_SAID.get(wanted) != (enabled, level):      # asked every two seconds by some
            _DISPLAY_SAID[wanted] = (enabled, level)
            logger.info(f"[NATIVE-WIDGET] display {wanted or '(first path)'}: HDR "
                        f"{'on' if enabled else 'off'}, SDR white x{level:.2f}")
        return enabled, level
    except Exception as e:
        logger.debug(f"[NATIVE-WIDGET] display HDR query failed: {e}")
        return False, 1.0


def hdr_from_advanced_color(value):
    """HDR from DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO's bit field: advanced
    colour enabled (bit 1) and NOT wide colour enforced (bit 2) -- an SDR
    display under Windows 11's automatic colour management has advanced colour
    on with wide colour enforced, and is not HDR."""
    return bool(value & 2) and not bool(value & 4)


def query_display_peak(hwnd=None):
    """Peak light (cd/m2) the monitor holding `hwnd` declares to DXGI
    (IDXGIOutput6::GetDesc1 MaxLuminance; the primary monitor without a
    window); 0.0 when unknown. The HDR output is compressed to it."""
    import ctypes
    from ctypes import POINTER, Structure, byref, c_float, c_long, c_uint32, c_void_p
    try:
        class GUID(Structure):
            _fields_ = [("d1", c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16),
                        ("d4", ctypes.c_ubyte * 8)]

        class DESC1(Structure):
            _fields_ = [("name", ctypes.c_wchar * 32), ("rect", c_long * 4), ("attached", ctypes.c_int),
                        ("rotation", c_uint32), ("monitor", c_void_p), ("bpc", c_uint32),
                        ("colorspace", c_uint32), ("primaries", c_float * 8), ("min_lum", c_float),
                        ("max_lum", c_float), ("max_full_frame", c_float)]

        def guid(text):
            import uuid
            u = uuid.UUID(text)
            g = GUID(u.fields[0], u.fields[1], u.fields[2])
            for i, b in enumerate(u.bytes[8:]):
                g.d4[i] = b
            return g

        def method(obj, index, *argtypes):
            vtbl = ctypes.cast(ctypes.cast(obj, POINTER(c_void_p))[0], POINTER(c_void_p))
            return ctypes.WINFUNCTYPE(c_long, c_void_p, *argtypes)(vtbl[index])

        def release(obj):
            if obj:
                ctypes.WINFUNCTYPE(c_uint32, c_void_p)(
                    ctypes.cast(ctypes.cast(obj, POINTER(c_void_p))[0], POINTER(c_void_p))[2])(obj)

        user32 = ctypes.windll.user32
        user32.MonitorFromWindow.restype = c_void_p
        user32.MonitorFromWindow.argtypes = [c_void_p, c_uint32]
        wanted = user32.MonitorFromWindow(c_void_p(int(hwnd or 0)), 2 if hwnd else 1)
        factory = c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(
                byref(guid('770aae78-f26f-4dba-a829-253c83d1b387')), byref(factory)) != 0:
            return 0.0
        iid6 = guid('068346e8-aaec-4b84-add7-137f513f77a1')
        found = 0.0
        try:
            a = 0
            while not found:
                adapter = c_void_p()
                if method(factory, 12, c_uint32, POINTER(c_void_p))(factory, a, byref(adapter)) != 0:
                    break                                   # EnumAdapters1: no more adapters
                try:
                    o = 0
                    while not found:
                        output = c_void_p()
                        if method(adapter, 7, c_uint32, POINTER(c_void_p))(adapter, o, byref(output)) != 0:
                            break                           # EnumOutputs: no more outputs
                        out6 = c_void_p()
                        try:
                            if method(output, 0, POINTER(GUID), POINTER(c_void_p))(
                                    output, byref(iid6), byref(out6)) == 0:
                                desc = DESC1()
                                if (method(out6, 27, POINTER(DESC1))(out6, byref(desc)) == 0
                                        and desc.monitor == wanted):
                                    found = float(desc.max_lum)
                        finally:
                            release(out6)
                            release(output)
                        o += 1
                finally:
                    release(adapter)
                a += 1
        finally:
            release(factory)
        return found
    except Exception as e:
        logger.debug(f"[NATIVE-WIDGET] display peak query failed: {e}")
        return 0.0


def query_sdr_white_level():
    """Windows SDR white level of the primary display as an scRGB multiplier
    (1.0 = 80 cd/m2)."""
    return query_display_hdr(None)[1]


def hdr_output(display_hdr, source_hdr, environ=None):
    """True when the HDR (scRGB FP16) swap chain is wanted: an HDR source on a
    display where Windows HDR is on. An SDR source keeps the SDR swap chain on
    every display -- Windows composes it as it always did. SYLC_NATIVE_HDR=1/0
    forces it on / off."""
    env = os.environ if environ is None else environ
    forced = env.get("SYLC_NATIVE_HDR")
    if forced is not None:
        return forced == "1"
    return bool(display_hdr and source_hdr)


def _retarget_transfer(transfer_sel, hdr):
    """A display transfer selector for the other swap chain: PQ 1 (HDR) / 2
    (SDR), HLG 3 / 4; anything else is not about the display."""
    if transfer_sel in (1, 2):
        return 1 if hdr else 2
    if transfer_sel in (3, 4):
        return 3 if hdr else 4
    return transfer_sel


class _PresentWorker:
    """Calls ``renderer.present()`` for one widget, on a thread of its own.

    The swap chain allows one frame in flight, so Present returns when the
    picture before it has reached the screen: up to a whole refresh. That wait
    orders the pictures, one per refresh, and must stay; it need not be spent
    by the interface thread, which has the main-window preview and the next
    frame to serve. This thread spends it instead.

    Nothing else changes hands. The renderer is still driven by one thread at
    a time and in the same order as before: the widget hands one present over
    (`submit`) and waits for it to be over (`settle`) before it touches the
    renderer again. A present that fails or raises is kept (`collect`) for the
    widget to deal with on its own thread.
    """

    def __init__(self, name="FramePresent"):
        self._cv = threading.Condition()
        self._name = name
        self._thread = None
        self._job = None          # (renderer, interval) the thread has not taken
        self._running = False     # the thread is inside present()
        self._outcome = None      # (renderer, exception or None) of a failed present
        self._stopping = False
        self.presented = 0
        self.failed = 0
        self.last_ms = 0.0

    def busy(self):
        with self._cv:
            return self._job is not None or self._running

    def submit(self, renderer, interval):
        """Hand one present over. False (nothing done) while one is in hand."""
        with self._cv:
            if self._job is not None or self._running:
                return False
            if self._stopping:
                # stop() gave up waiting for a thread still inside present().
                if self._thread is not None and self._thread.is_alive():
                    return False
                self._thread = None
                self._stopping = False
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop, name=self._name, daemon=True)
                self._thread.start()
            self._job = (renderer, int(interval))
            self._cv.notify_all()
            return True

    def settle(self, timeout):
        """Wait, `timeout` seconds at most, until no present is in hand."""
        with self._cv:
            if self._job is None and not self._running:
                return True
            deadline = time.perf_counter() + max(0.0, float(timeout))
            while self._job is not None or self._running:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    return False
                self._cv.wait(remaining)
            return True

    def withdraw(self):
        """Take back a present the thread has not started. True if there was one."""
        with self._cv:
            had = self._job is not None
            self._job = None
            if had:
                self._cv.notify_all()
            return had

    def collect(self):
        """The failed present since the last call, or None: (renderer, exception)."""
        with self._cv:
            outcome, self._outcome = self._outcome, None
            return outcome

    def stop(self, timeout=1.0):
        """End the thread. A later submit starts a new one."""
        with self._cv:
            thread = self._thread
            if thread is None:
                return
            self._stopping = True
            self._job = None
            self._cv.notify_all()
        thread.join(timeout)
        with self._cv:
            if not thread.is_alive():
                self._thread = None
                self._stopping = False

    def _present(self, renderer, interval):
        return renderer.present(interval)

    def _loop(self):
        while True:
            with self._cv:
                while self._job is None and not self._stopping:
                    self._cv.wait()
                if self._stopping:
                    return
                renderer, interval = self._job
                self._job = None
                self._running = True
            ok, error = False, None
            started = time.perf_counter()
            try:
                ok = self._present(renderer, interval)
            except Exception as exc:        # handed to the widget's thread
                error = exc
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._cv:
                self._running = False
                self.last_ms = elapsed_ms
                if error is None and ok:
                    self.presented += 1
                else:
                    self.failed += 1
                    self._outcome = (renderer, error)
                self._cv.notify_all()
            renderer = None


class NativeFramepackWidget(QWidget):
    # The output really drawn changed: True = HDR (scRGB) swap chain, False =
    # SDR. The 3D window's title follows it (2026-12-09).
    outputChanged = Signal(bool)

    def __init__(self, parent=None, sdr_white=None):
        super().__init__(parent)
        # Own native HWND for the D3D11 swapchain; don't let Qt paint over it.
        self.setAttribute(Qt.WA_NativeWindow, True)
        self.setAttribute(Qt.WA_PaintOnScreen, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

        self._r = None                 # NativeRenderer, or False if unavailable
        self._stereo_mode = 1          # framepack default
        self.current_stereo_mode = 1   # public attr the player syncs/reads
        # Dual-output policy: the detached framepack renderer owns vsync; the
        # simultaneous main-window preview uses interval 0 so its second
        # swapchain never stalls the GUI frame-delivery slot.
        self.present_vsync = True
        self._present_interval_supported = True
        self._present_interval_warned = False
        # The player can ask, frame by frame and beside present_vsync, for
        # this output's Present to run on a thread of its own (_PresentWorker;
        # the 3D output during the 2D->3D conversion). Off: nothing below is
        # ever created and Present is called here, as it always was.
        self.present_async = False
        self._present_worker = None
        # A renderer's first Present is always made here: whatever is wrong
        # with a new device or an older native module shows at once.
        self._present_sync_proven = False
        self._present_skips = 0
        self._present_skip_window = 0
        self._present_skip_window_at = 0.0
        # Calls for the renderer that came while its Present was in hand on
        # the present thread (look-ahead advisory, motion hints), in arrival
        # order: made as soon as that Present is over (_apply_deferred_calls).
        self._deferred_calls = []
        # Self-sufficient HDR: query the display's SDR white level when not given,
        # so we no longer depend on the Qt widget having done it.
        # The display: Windows HDR on or off, and its SDR white level (scRGB), for
        # the primary display until the window exists (_ensure reads its own).
        if sdr_white is not None:
            self._display_hdr, self._sdr_white = float(sdr_white) > 1.01, float(sdr_white)
        else:
            self._display_hdr, self._sdr_white = query_display_hdr(None)
        self._sdr_white_level = self._sdr_white   # alias: some call sites read _sdr_white_level
        # The swap chain: HDR for an HDR source on an HDR display only
        # (set_source_hdr), decided AT CONSTRUCTION so the player can read _hdr
        # BEFORE the first frame (HEVC transfer_sel selection).
        self._source_hdr = False
        self._hdr = hdr_output(self._display_hdr, self._source_hdr)
        self._gamma = 0.0
        self._rendering_paused = False
        self._sub = None               # (rgba_ndarray, (x,y,w,h) normalized, disparity) or None
        self._sub_dirty = False        # upload the RGBA to the GPU only when it changed
        self._sub_depth_override = None  # BD3D dynamic depth (OFMD); None = per-cue value
        # Playback HUD is a second, independent RGBA layer. It is authored once
        # in one-eye coordinates and duplicated by the native shader for every
        # packed stereo layout, while subtitles retain their own depth/texture.
        self._hud = None               # (rgba, rect, disparity, opacity) or None
        self._hud_preview = None       # (x, y, HdrPreview) in HUD pixels
        self._hud_dirty = False
        self._hud_state_dirty = False
        self._have_hud_api = True
        self._hud_api_warned = False
        self._last_eye_size = None      # decoded eye plane dimensions for hit-testing/aspect
        self.eye_view = None      # 'left'/'right' in Dual Projector windows
        self._uniforms_take_disparity = True   # probed once; False on an older renderer build
        self._fail_logged = False
        self._renderer_failures = 0
        self._next_renderer_retry = 0.0
        # 10-bit HEVC (uint16 planes) routing. plane_scale rescales a 10-bit value
        # stored low in an R16 texel back to [0,1]: 65535/1023 ~= 64.06 (yuv420p10le).
        # The player overwrites plane_scale per-source (Task 8).
        self.plane_scale = 65535.0 / 1023.0
        self._have_yuv16 = True                # False after an old .pyd rejects set_yuv_frame16
        self._yuv16_unsupported_logged = False
        # C2: display-aspect override forwarded to the renderer each frame. > 0 forces the
        # display aspect (half-SBS/half-TAB: the packed frame carries the ORIGINAL 2D dims,
        # so each squeezed eye must still display at that aspect); 0.0 = derive from the
        # uploaded eye dimensions. The player sets it per-source (Task C2).
        self.source_aspect = 0.0
        self._have_source_aspect = True        # False after an old .pyd rejects set_source_aspect
        self._source_aspect_unsupported_logged = False
        # Picture format (anamorphic lens): (horizontal, vertical) scale of the displayed
        # picture, see sylc.picture_format. (1.0, 1.0) = off: nothing is forwarded and the
        # renderer runs its unscaled path. A user setting, not a per-source one: it
        # survives clear_textures(). Change it through set_picture_scale().
        self.picture_scale = (1.0, 1.0)
        self._picture_scale_pushed = (1.0, 1.0)   # what the live renderer holds
        self._have_picture_scale = True        # False after an old .pyd rejects the call
        # HDR10/PQ selectors forwarded to the renderer each frame (next to plane_scale/
        # source_aspect). The player sets them per-source in _try_start_hevc; 0/0 = legacy
        # (byte-identical for MVC/H.264/8-bit). Reset to 0/0 in _stop_hevc_decoder.
        self.yuv_matrix_sel = 0
        self.transfer_sel = 0
        # The source's peak light for its conversion to SDR (the player sets it).
        self.tone_peak_nits = 1000.0
        self._have_tone_params = True
        # HDR output adapted to the display: its peak (read with the HDR state)
        # and the HDR brightness the viewer chose (the player sets it).
        self._display_peak = query_display_peak(None) if self._display_hdr else 0.0
        self._have_range_mode = True
        self._tone_peak_shown = None     # the peak the renderer has now (_tone_peak_now)
        self._tone_peak_at = 0.0
        from sylc.export_sdr import HDR_BRIGHTNESS_DEFAULT
        self.hdr_brightness = HDR_BRIGHTNESS_DEFAULT
        self._have_hdr_params = True
        self._have_color_params = True         # False after an old .pyd rejects set_color_params
        self._color_params_unsupported_logged = False
        # Exact media PTS of the frame currently being delivered. The player
        # writes it beside present_vsync immediately before this slot. It is
        # forwarded independently from GUI arrival/compute time.
        self.video_time_ms = -1.0
        self.synth3d_delivery = None
        self._lead_cache = LeadCache()
        self._have_video_time = True

        # 2D->3D AI synthesis (spec 2026-07-28): pushed to the renderer on change only.
        self.synth3d_enabled = False
        self.synth3d_strength = 1.5      # % of image width
        self.synth3d_convergence = 0.5
        self.synth3d_depth_view = False
        self.synth3d_diagnostics = False
        self.synth3d_model_path = ""
        self.synth3d_ort_dir = ""
        # Square inference grid the model was exported for, set by the host next
        # to synth3d_model_path (round 4 depth presets: 756 or 518). 0 = the host
        # named none, so the renderer's own default applies -- the binding
        # rejects a non-positive side.
        self.synth3d_side = 0
        # Optional fixed rectangular export selected after the shared worker has
        # observed stable encoded mattes. Zero keeps the square preset above.
        self.synth3d_grid_width = 0
        self.synth3d_grid_height = 0
        self.synth3d_crop_top = 0.0
        self.synth3d_crop_bottom = 0.0
        self.synth3d_auto_convergence = False
        self.synth3d_temporal_fill = False
        self.synth3d_volume = self.synth3d_window = False
        self._fast_layers = os.environ.get("SYLC_SYNTH3D_FAST_LAYERS", "1") != "0"
        # Stereo Lab is an additive final pass above the immutable v5.2.1c
        # planes. SYLC_STEREO_LAB=0 remains the exact raw-pair rollback.
        self.synth3d_stereo_lab = True
        # Calibrated physical disparity envelope. The player supplies the
        # percentages derived from its active display profile; direct widget
        # users remain opt-in so an embedded/legacy surface is unchanged.
        self.synth3d_comfort_enabled = False
        self.synth3d_comfort_soft_pct = 0.0
        self.synth3d_comfort_hard_pct = 0.0
        self._have_synth3d = True        # old-.pyd probe, same idiom as _have_yuv16
        self._synth3d_takes_side = True  # False after an old .pyd rejects side=
        self._synth3d_takes_rect = True  # False after a pre-aspect .pyd rejects ROI=
        self._synth3d_takes_auto_conv = True  # False after a pre-round-5 .pyd rejects it
        self._synth3d_takes_temporal_fill = True  # idem, round 5a
        self._synth3d_takes_stereo_lab = True
        self._synth3d_takes_comfort = True
        self._synth3d_takes_comfort_apply = True
        self._synth3d_pushed = None
        # Start-up (2D->3D reactivity, lot 4): the player asks for the
        # conversion's shaders to exist before the conversion is switched on
        # (request_synth3d_prewarm); done once per renderer instance.
        self.synth3d_prewarm = False
        self._synth3d_prewarm_done = False
        # Optional MatAnyone 2 alpha. The player shares one immutable result
        # across all presentation surfaces; each D3D11 renderer uploads it only
        # when the worker's sequence changes.
        self._synth3d_human_matte = None
        self._synth3d_human_matte_key = None
        self._synth3d_human_matte_uploaded = object()
        self._have_synth3d_human_matte = True
        # The matte's texture layout prepared ahead by the player (see
        # MatteFrame.packed); False once the native module refused it.
        self._have_packed_matte = True
        # A Dual Projector surface uses the renderer's one-eye/2D display
        # path. Synth3D still produces both trios, so the right-hand surface
        # must select which result is aliased into the three sampled slots.
        self._have_synth3d_output_eye = True
        self._synth3d_output_eye_pushed = None

        # One-frame future reveal experiment. Nothing in the established path
        # changes unless the explicit environment flag is present. The held
        # tuple owns ndarray references, so decoder-backed storage remains live
        # without a full-resolution CPU copy.
        self._lookahead_requested = os.environ.get(
            "SYLC_SYNTH3D_LOOKAHEAD") == "1"
        # Local safety valve of the warp (2026-12-06): an area the depth
        # engine marks unsafe keeps the depth of its surroundings instead of
        # being pulled to the screen plane. SYLC_SYNTH3D_SAFETY_VALVE=screen
        # restores the historical valve.
        self._safety_valve_local = _safety_valve_local_requested()
        # Two-layer contours of the warp (2026-12-06): at a real depth step,
        # a soft near layer over a far layer continued behind it instead of
        # one stretched picture. Preferred blind in motion on the projector;
        # SYLC_SYNTH3D_CONTOUR_LAYERS=0 restores the single-picture warp.
        self._contour_layers = _contour_layers_requested()
        self._safety_valve_sent_to = None
        self._lookahead_held = None
        self._lookahead_native_supported = True
        self._lookahead_native_armed = False
        self._lookahead_failure_logged = False
        self._lookahead_pairs = 0
        self._lookahead_resets = 0
        self._lookahead_flow_ms = []
        self._lookahead_upload_ms = []
        self._lookahead_report_at = time.monotonic()

        # Public attrs some call sites read on the Qt widget.
        self.has_video = False

        # --- [HEVC-METER] instrumentation (SYLC_HEVC_DIAG=1, silent otherwise) ---
        # Measures the GUI-thread cost of one frame: slot-to-slot cadence, the native
        # YUV upload call, and present() (vsync) — reported every ~5 s as p50/p99/max.
        self._diag = os.environ.get("SYLC_HEVC_DIAG") == "1"
        self._diag_slot = []       # slot-to-slot intervals (ms)
        self._diag_upload = []     # set_yuv_frame[16] duration (ms)
        self._diag_present = []    # present() duration (ms)
        self._diag_last_slot = None
        self._diag_win = None

    # --- Qt overrides ---------------------------------------------------------
    def paintEngine(self):
        return None  # rendering goes through D3D11, not Qt's paint system

    def _phys(self, w, h):
        """Logical (Qt) -> PHYSICAL pixels for the D3D11 backbuffer. The swapchain and
        the HWND client area live in physical pixels; on a HiDPI display Qt's sizes are
        logical, so passing them raw would make the backbuffer smaller than the client
        area (DXGI STRETCH upscales it -> blur). The C++ present() also self-heals to the
        true GetClientRect, so this keeps the two in agreement instead of fighting."""
        try:
            dpr = float(self.devicePixelRatioF())
        except Exception:
            dpr = 1.0
        return max(1, int(round(w * dpr))), max(1, int(round(h * dpr)))

    # A frame gives the picture before it this long to leave Present before
    # this output skips it (the frame path); everything else waits this long
    # at most before going on regardless (the renderer serialises its calls).
    _PRESENT_SETTLE_S = 0.020
    _PRESENT_DRAIN_S = 1.0
    # Calls kept while a Present is in hand. The look-ahead pump ticks ten
    # times a second and a Present lasts one refresh: a handful at most.
    _DEFERRED_CALLS_MAX = 32
    # "No present thread" is also what a widget is before __init__ has run
    # (hosts built without it drive single methods of this class).
    present_async = False
    synth3d_prewarm = False
    _synth3d_prewarm_done = False
    _present_worker = None
    _present_sync_proven = False
    _present_skips = 0
    _present_skip_window = 0
    _present_skip_window_at = 0.0
    _deferred_calls = ()

    def _settle_present(self, timeout=None):
        """Wait for the present handed to the present thread, if any.

        Every path that touches the renderer after a present was handed over
        starts here, so the renderer sees the same calls in the same order as
        when Present ran on this thread. Returns False when the present is
        still under way after `timeout` seconds. A present that failed is
        dealt with here, on this thread, exactly as a failed synchronous one.
        """
        worker = self._present_worker
        if worker is None:
            return True
        settled = worker.settle(
            self._PRESENT_SETTLE_S if timeout is None else timeout)
        outcome = worker.collect()
        if outcome is not None:
            renderer, error = outcome
            if renderer is self._r:
                self._invalidate_renderer("Present", error)
        if settled:
            self._apply_deferred_calls()
        return settled

    def settle_renderer(self):
        """For a caller about to use this widget's renderer directly.

        Returns once no Present is in hand on the present thread (always the
        case unless the player asked for present_async). The renderer may have
        been released meanwhile: read it again afterwards.
        """
        return self._settle_present(self._PRESENT_DRAIN_S)

    def _drain_present(self):
        """Before the renderer is released: nothing queued, nothing running."""
        worker = self._present_worker
        if worker is None:
            return
        worker.withdraw()
        worker.settle(self._PRESENT_DRAIN_S)
        worker.collect()

    def _defer_call(self, kind, payload):
        """Keep a renderer call that came while its Present was in hand.

        The renderer serialises its calls: made now, this one would wait
        inside the native module for the Present to return -- up to a whole
        refresh, on the interface thread and without letting any other Python
        thread run (measured: the decoder then delivers its frames late).
        Before Present had a thread of its own these calls could only arrive
        between two frames, after Present had returned; they still reach the
        renderer there, in the same order (_apply_deferred_calls).
        """
        pending = list(self._deferred_calls)
        if len(pending) >= self._DEFERRED_CALLS_MAX:
            del pending[0]
        pending.append((kind, payload, time.perf_counter()))
        self._deferred_calls = pending

    def _apply_deferred_calls(self):
        """Make, in arrival order, the calls kept while a Present was in hand."""
        pending = self._deferred_calls
        if not pending:
            return
        self._deferred_calls = []
        r = self._r
        if not r or r is False:
            return
        now = time.perf_counter()
        for kind, payload, kept_at in pending:
            if kind == 'advisory':
                self._send_lookahead_advisory(
                    r, *payload, waited_ms=(now - kept_at) * 1000.0)
            elif kind == 'motion':
                self._send_motion_hints(r, payload)

    def _submit_present(self, interval):
        """Hand this frame's Present to the present thread. False: not handed."""
        worker = self._present_worker
        if worker is None:
            worker = self._present_worker = _PresentWorker()
        return worker.submit(self._r, interval)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._settle_present(self._PRESENT_DRAIN_S)
        if self._r and self._r is not False:
            s = event.size()
            pw, ph = self._phys(s.width(), s.height())
            try:
                if not self._r.resize(pw, ph):
                    self._invalidate_renderer("resize")
            except Exception as exc:
                self._invalidate_renderer("resize exception", exc)

    # --- what another kind of output does its own way (sylc.shutter_output) ---
    def _open_chain(self, renderer, width, height):
        """Give the new renderer its window; False when it cannot have it."""
        return renderer.initialize(int(self.winId()), width, height, self._hdr)

    def _wants_hdr(self, display_hdr, source_hdr):
        """The HDR swap chain for this source on this display?"""
        return hdr_output(display_hdr, source_hdr)

    def _before_present(self):
        """A delivered picture is uploaded and about to be presented."""

    # --- native renderer lifecycle -------------------------------------------
    def _forget_renderer_caches(self):
        """A new renderer instance has received nothing yet: everything pushed on
        change only is pushed again on the next delivered frame."""
        if self._sub is not None:
            self._sub_dirty = True
        if self._hud is not None:
            self._hud_dirty = True
        self._hud_state_dirty = True
        # The rebuilt instance has never received the synth3d state -- force a
        # re-push on the next delivered frame instead of trusting the stale cache
        # from the old (now-discarded) renderer object. _have_synth3d (the old-.pyd
        # verdict) stays as-is: it describes this .pyd build, not this instance.
        self._synth3d_pushed = None
        self._synth3d_prewarm_done = False
        self._synth3d_human_matte_uploaded = object()
        self._synth3d_output_eye_pushed = None
        # Same for the picture format: a new instance starts unscaled.
        self._picture_scale_pushed = (1.0, 1.0)

    def _rebuild_if_chain_changed(self):
        """The source or the display wants the other swap chain (set_source_hdr,
        refresh_sdr_white_level): rebuild now, with a frame in hand -- never in
        between two films, where a window without a renderer shows white."""
        if self._r and getattr(self, '_r_hdr', self._hdr) != self._hdr:
            logger.info(f"[NATIVE-WIDGET] rebuilding the renderer for the "
                        f"{'HDR' if self._hdr else 'SDR'} swap chain")
            self.shutdown()

    def _uniform_white(self):
        """The SDR white the shader multiplies an SDR picture by: Windows' SDR
        white on the HDR (scRGB) chain, 1.0 on the SDR chain -- there the code
        values are shown as they are (×6 at 480 cd/m2 would clip to white)."""
        return float(self._sdr_white) if self._hdr else 1.0

    def _invalidate_renderer(self, operation, exception=None, renderer=None):
        """Release a failed D3D11 instance and retry later with backoff.

        DXGI device removal/reset, display hot-plug and suspend/resume all surface
        as false/exception from upload, resize or Present. Retaining that renderer
        leaves a permanently black/stale surface, so rebuild the whole device and
        swapchain on a subsequent frame.
        """
        self._drain_present()
        self._deferred_calls = []
        r = renderer if renderer is not None else self._r
        self._r = None
        self._present_sync_proven = False
        self.has_video = False
        self._lookahead_held = None
        self._lookahead_native_armed = False
        self._forget_renderer_caches()
        error = str(exception) if exception is not None else ""
        if not error and r and r is not False:
            try:
                error = str(r.last_error())
            except Exception:
                error = ""
        if r and r is not False:
            try:
                r.shutdown()
            except Exception:
                pass
        self._renderer_failures += 1
        delay = min(5.0, 0.25 * (2 ** min(self._renderer_failures - 1, 5)))
        self._next_renderer_retry = time.monotonic() + delay
        logger.warning(
            f"[NATIVE-WIDGET] {operation} failed"
            f"{': ' + error if error else ''}; rebuilding D3D11 in {delay:.2f}s"
        )
        return False

    def _ensure(self):
        if self._r is not None:
            return self._r is not False
        if time.monotonic() < self._next_renderer_retry:
            return False
        try:
            import mvc_demuxer_cpp as m
            if not getattr(m, "NATIVE_RENDERER_AVAILABLE", False) or not hasattr(m, "NativeRenderer"):
                logger.warning("[NATIVE-WIDGET] module built without NativeRenderer")
                self._r = False
                return False

            # The display the window is on now, then the swap chain for this
            # source; a selector the player chose for the other chain follows.
            self._display_hdr, self._sdr_white = query_display_hdr(int(self.winId()))
            self._sdr_white_level = self._sdr_white
            self._display_peak = query_display_peak(int(self.winId())) if self._display_hdr else 0.0
            self._set_output_hdr(self._wants_hdr(self._display_hdr, self._source_hdr))
            # always: a selector copied from another widget (an eye window seeded
            # from the preview) may have been chosen for the other chain
            self.transfer_sel = _retarget_transfer(int(self.transfer_sel), self._hdr)
            self._gamma = 2.4 if self._hdr else 0.0
            try:
                self._gamma = float(os.environ.get("SYLC_NATIVE_GAMMA", str(self._gamma)))
            except ValueError:
                pass

            r = m.NativeRenderer()
            sz = self.size()
            pw, ph = self._phys(sz.width(), sz.height())
            if not self._open_chain(r, pw, ph):
                return self._invalidate_renderer("initialize", renderer=r)
            logger.info(f"[NATIVE-WIDGET] {r.backend_info()} | hdr={self._hdr} gamma={self._gamma} sdr_white={self._sdr_white}")
            self._r = r
            self._r_hdr = self._hdr         # the chain this instance was built for
            self._present_sync_proven = False
            # A rebuilt D3D instance starts with transparent/default HUD state.
            # Re-push both the texture and its rect on the next frame.
            if self._hud is not None:
                self._hud_dirty = True
            self._hud_state_dirty = True
            self._renderer_failures = 0
            self._next_renderer_retry = 0.0
            self._fail_logged = False
            self._synth3d_prewarm_done = False
            if self.synth3d_prewarm:
                self._prewarm_synth3d()
            return True
        except Exception as e:
            return self._invalidate_renderer("initialize exception", e)

    def request_synth3d_prewarm(self):
        """Have the conversion's shaders exist before it is switched on.

        The display driver compiles a shader on a thread of its own from the
        moment the object exists, and holds the first draw that uses it until
        that is done (2.6 to 3.1 s measured on the first converted frame when
        one was created in that very frame).  Created here, as soon as the
        player knows the conversion can be asked for on this media, they are
        ready whenever it is -- however fast the depth engine comes up.

        Nothing observable changes: the renderer keeps what it prepared apart
        until set_synth3d(True) adopts it.  Costs about 9 ms, once per renderer.
        """
        self.synth3d_prewarm = True
        if (self._synth3d_prewarm_done or not self._r or self._r is False):
            return                    # _ensure() does it when the renderer exists
        # Never into a renderer whose Present is in hand: the frame path does
        # it then, at the point where it talks to the renderer anyway.
        if self._settle_present(0.0) and self._r and self._r is not False:
            self._prewarm_synth3d()

    def _prewarm_synth3d(self):
        self._synth3d_prewarm_done = True      # once per instance, whatever the outcome
        if not self._have_synth3d:
            return
        prewarm = getattr(self._r, 'synth3d_prewarm', None)
        if not callable(prewarm):
            return                    # native module from before lot 4
        try:
            started = time.perf_counter()
            ready = bool(prewarm())
            logger.debug("[NATIVE-WIDGET] 2D->3D shaders prepared ahead: %s (%.1f ms)",
                         "ready" if ready else "not available",
                         (time.perf_counter() - started) * 1000.0)
        except Exception as exc:
            logger.debug("[NATIVE-WIDGET] 2D->3D shader preparation skipped: %s", exc)

    def reset_synth3d_lookahead(self, reason="reset"):
        """Drop both the CPU-held frame and any native single-use evidence."""
        had_state = self._lookahead_held is not None or self._lookahead_native_armed
        self._lookahead_held = None
        self._lookahead_native_armed = False
        # Keep the expensive NVOFA session warm, but never let an identical
        # PTS/pointer tuple reuse flow across a seek or source-generation reset.
        _LOOKAHEAD_FLOW_CACHE['key'] = None
        _LOOKAHEAD_FLOW_CACHE['result'] = None
        if self._r and self._r is not False:
            self._settle_present(self._PRESENT_DRAIN_S)
        if self._r and self._r is not False:
            try:
                clear = getattr(self._r, 'synth3d_clear_lookahead', None)
                if clear is not None:
                    clear()
            except Exception:
                pass
        if had_state:
            self._lookahead_resets += 1
            logger.debug(f"[SYNTH3D-LOOKAHEAD] purged: {reason}")

    def _prepare_synth3d_lookahead(self, yl, ul, vl):
        """Select the held t for display and build t+1 evidence.

        Returns ``(skip, y, u, v, pts, matte, matte_key, upload)``. ``skip``
        is true only for the first frame after arming, when the current
        backbuffer is deliberately held for exactly one source interval.
        """
        pts = float(self.video_time_ms)
        matte = self._synth3d_human_matte
        matte_key = self._synth3d_human_matte_key
        passthrough = (False, yl, ul, vl, pts, matte, matte_key, None)
        # No future colour is consumed by the depth-only view.
        active = (not getattr(self, 'synth3d_depth_view', False) and
                  self._lookahead_requested and self.synth3d_enabled and
                  self._have_synth3d and self._lookahead_native_supported)
        if not active:
            if self._lookahead_held is not None or self._lookahead_native_armed:
                self.reset_synth3d_lookahead("feature inactive")
            return passthrough
        setter = getattr(self._r, 'synth3d_set_lookahead_frame', None)
        try:
            import mvc_demuxer_cpp as native
            nvof_available = hasattr(native, 'NvofFlow')
        except Exception:
            nvof_available = False
        if not callable(setter) or not nvof_available:
            self._lookahead_native_supported = False
            if not self._lookahead_failure_logged:
                logger.warning(
                    "[SYNTH3D-LOOKAHEAD] native upload/NVOFA unavailable; "
                    "instant rollback to the normal presentation path")
                self._lookahead_failure_logged = True
            self.reset_synth3d_lookahead("native capability unavailable")
            return passthrough
        if (not np.isfinite(pts) or pts < 0.0 or yl is None or ul is None or
                vl is None or getattr(yl, 'dtype', None) not in
                (np.dtype(np.uint8), np.dtype(np.uint16))):
            self.reset_synth3d_lookahead("untimed or invalid source frame")
            return passthrough

        plane_scale = float(self.plane_scale) if yl.dtype == np.uint16 else 1.0
        incoming = (yl, ul, vl, pts, matte, matte_key, plane_scale)
        held = self._lookahead_held
        if held is None:
            self._lookahead_held = incoming
            logger.info(
                "[SYNTH3D-LOOKAHEAD] armed: one-frame delay, persistent "
                "NVOFA grid4, hole-only GPU resolve")
            return (True, yl, ul, vl, pts, matte, matte_key, None)

        hyl, hul, hvl, held_pts, held_matte, held_key, held_scale = held
        gap_ms = pts - held_pts
        same_layout = (
            yl.dtype == hyl.dtype and ul.dtype == hul.dtype and vl.dtype == hvl.dtype and
            yl.shape == hyl.shape and ul.shape == hul.shape and vl.shape == hvl.shape and
            abs(plane_scale - held_scale) <= 1.0e-6)
        if not same_layout or not (0.0 < gap_ms <= 250.0):
            self.reset_synth3d_lookahead(
                "format/PTS discontinuity")
            return passthrough

        grid_w = int(self.synth3d_grid_width or self.synth3d_side or 756)
        grid_h = int(self.synth3d_grid_height or self.synth3d_side or grid_w)
        try:
            fx, fy, quality, flow_ms = _estimate_shared_lookahead_flow(
                hyl, yl, grid_w, grid_h, held_pts, pts, held_scale)
        except Exception as exc:
            self._lookahead_native_supported = False
            self.reset_synth3d_lookahead("NVOFA failure")
            if not self._lookahead_failure_logged:
                logger.warning(
                    f"[SYNTH3D-LOOKAHEAD] NVOFA failed ({exc}); "
                    "instant rollback to normal presentation")
                self._lookahead_failure_logged = True
            return passthrough

        self._lookahead_held = incoming
        self._lookahead_flow_ms.append(float(flow_ms))
        upload = (yl, ul, vl, fx, fy, quality, held_pts, pts, held_scale)
        return (False, hyl, hul, hvl, held_pts,
                held_matte, held_key, upload)

    def _note_present_skip(self):
        """One quiet line for the odd skipped frame (measured: 8 to 12 over
        the conversion's first fifteen seconds, none afterwards), a warning
        when one frame in ten is going that way."""
        self._present_skips += 1
        now = time.monotonic()
        if now - self._present_skip_window_at >= 10.0:
            self._present_skip_window_at = now
            self._present_skip_window = 0
        self._present_skip_window += 1
        recent = self._present_skip_window
        if recent == 1:
            logger.info(
                "[NATIVE-WIDGET] previous Present still under way: frame "
                "skipped on this output (%d since the start)",
                self._present_skips)
        elif recent % 24 == 0:
            logger.warning(
                "[NATIVE-WIDGET] previous Present still under way: %d frames "
                "skipped on this output within 10 s (%d since the start)",
                recent, self._present_skips)

    # --- contract: frame delivery --------------------------------------------
    def set_frame_yuv_views(self, y_l_or_tuple, u_l_or_right=None, v_l=None,
                            y_r=None, u_r=None, v_r=None):
        if self._rendering_paused:
            return False
        if not self._settle_present():
            # The picture before this one is still inside Present, well past
            # the refresh it was waiting for (a display mode change, a stalled
            # GPU). A blocking Present would have held this thread for as
            # long; this output skips the frame instead and the other outputs
            # get theirs.
            self._note_present_skip()
            return False
        if isinstance(y_l_or_tuple, tuple):
            yl, ul, vl = y_l_or_tuple
            if isinstance(u_l_or_right, tuple):
                yr, ur, vr = u_l_or_right
            else:
                yr = ur = vr = None
        else:
            yl, ul, vl = y_l_or_tuple, u_l_or_right, v_l
            yr, ur, vr = y_r, u_r, v_r

        try:
            if yl is not None and getattr(yl, 'ndim', 0) >= 2:
                self._last_eye_size = (int(yl.shape[1]), int(yl.shape[0]))
        except Exception:
            pass

        # A 2D presentation samples only t1..t3. Do not upload the unused right
        # eye to an embedded preview: this halves its CPU->GPU traffic when the
        # framepack window is being presented simultaneously. Same reasoning when
        # synth3d is active: the renderer synthesizes the right eye itself, so a
        # duplicated right-eye upload from the source would be wasted bandwidth.
        if self._stereo_mode == 0 or (self.synth3d_enabled and self._have_synth3d):
            yr = ur = vr = None

        self._rebuild_if_chain_changed()
        if not self._ensure():
            return False
        (lookahead_skip, yl, ul, vl, display_time_ms,
         display_matte, display_matte_key,
         lookahead_upload) = self._prepare_synth3d_lookahead(yl, ul, vl)
        if lookahead_skip:
            # The existing backbuffer remains visible while t waits for t+1.
            # Returning True tells the decoder/pacer that ownership of this
            # immutable frame was accepted; its ndarray references live in the
            # held tuple until the next call.
            return True
        if self._diag:
            _t_slot = time.perf_counter()
            if self._diag_last_slot is not None:
                self._diag_slot.append((_t_slot - self._diag_last_slot) * 1000.0)
            self._diag_last_slot = _t_slot
            if self._diag_win is None:
                self._diag_win = _t_slot
        try:
            rect = self._sub[1] if self._sub else (0.0, 0.0, 1.0, 1.0)
            disp = (self._sub_depth_override if self._sub_depth_override is not None
                    else (self._sub[2] if self._sub else 0.0))
            # A Dual Projector window renders ONE eye through the '2d' path,
            # where the shader forces eyeSign = 0 and therefore drops the
            # subtitle disparity entirely. Shifting the rect here restores the
            # authored depth without a shader change: each eye moves by half
            # the disparity, in opposite directions -- the same split the
            # framepack shader performs internally.
            if self.eye_view in ('left', 'right') and disp:
                half = 0.5 * float(disp)
                rect = (rect[0] + (half if self.eye_view == 'left' else -half),
                        rect[1], rect[2], rect[3])
            # Picture format: a cue authored in a part of the picture the scale has
            # pushed off the screen (the black bar of a scope disc) is slid back in.
            if self._sub and self.picture_scale != (1.0, 1.0):
                rect = picture_format.keep_rect_visible(
                    rect, self.picture_visible_window())
            if self._uniforms_take_disparity:
                try:
                    self._r.set_uniforms(self._stereo_mode, 1 if self._sub else 0,
                                         rect[0], rect[1], rect[2], rect[3],
                                         self._uniform_white(), self._gamma, disp)
                except TypeError:
                    # renderer built before the subtitle_disparity uniform
                    self._uniforms_take_disparity = False
            if not self._uniforms_take_disparity:
                self._r.set_uniforms(self._stereo_mode, 1 if self._sub else 0,
                                     rect[0], rect[1], rect[2], rect[3],
                                     self._uniform_white(), self._gamma)
            # C2: forward the display-aspect override each frame (next to the uniforms). An
            # old .pyd without set_source_aspect raises AttributeError/TypeError -> disable
            # it (logged once); geometry then derives the aspect from planes as before.
            if self._have_source_aspect:
                try:
                    self._r.set_source_aspect(float(self.source_aspect))
                except (AttributeError, TypeError):
                    self._have_source_aspect = False
                    if not self._source_aspect_unsupported_logged:
                        logger.warning("[NATIVE-WIDGET] set_source_aspect unavailable "
                                       "(old .pyd); deriving aspect from planes")
                        self._source_aspect_unsupported_logged = True
            # Picture format: forwarded on change only (no call at all while it is off).
            self._push_picture_scale()
            # HDR10/PQ: forward the two color selectors each frame (same old-.pyd probe
            # idiom). An old .pyd without set_color_params raises AttributeError/TypeError
            # -> disable it (logged once); rendering then stays on the legacy 0/0 path.
            self._push_tone_state(self._r)
            if self._have_color_params:
                try:
                    self._r.set_color_params(int(self.yuv_matrix_sel), int(self.transfer_sel))
                except (AttributeError, TypeError):
                    self._have_color_params = False
                    if not self._color_params_unsupported_logged:
                        logger.warning("[NATIVE-WIDGET] set_color_params unavailable "
                                       "(old .pyd); HDR/PQ color disabled (legacy render)")
                        self._color_params_unsupported_logged = True
            # 2D->3D AI synthesis: push the state to the renderer only when it changed
            # (the call locks the renderer mutex and (re)configures the warp pipeline;
            # a per-frame call would churn it needlessly). Same old-.pyd probe idiom as
            # set_source_aspect/set_color_params above.
            if self.synth3d_prewarm and not self._synth3d_prewarm_done:
                self._prewarm_synth3d()
            if (self._have_synth3d and
                    not callable(getattr(self._r, 'set_synth3d', None))):
                self._have_synth3d = False
                logger.warning("[NATIVE-WIDGET] set_synth3d unavailable "
                               "(old .pyd); 2D->3D synthesis disabled")
            if self._have_synth3d:
                relief = (bool(getattr(self, 'synth3d_volume', False)),
                          bool(getattr(self, 'synth3d_window', False)),
                          getattr(self, '_fast_layers', True))
                if (self.synth3d_enabled and
                        getattr(self, '_relief_sent', None) != (self._r, relief)):
                    setter = getattr(self._r, 'synth3d_set_relief', None)
                    if setter is not None:
                        setter(*relief)
                    self._relief_sent = self._r, relief
                state = (bool(self.synth3d_enabled), float(self.synth3d_strength),
                         float(self.synth3d_convergence), bool(self.synth3d_depth_view),
                         bool(self.synth3d_diagnostics),
                         str(self.synth3d_model_path), str(self.synth3d_ort_dir),
                         int(self.synth3d_side),
                         int(self.synth3d_grid_width),
                         int(self.synth3d_grid_height),
                         float(self.synth3d_crop_top),
                         float(self.synth3d_crop_bottom),
                         bool(self.synth3d_auto_convergence),
                         bool(self.synth3d_temporal_fill),
                         bool(self.synth3d_stereo_lab),
                         bool(self.synth3d_comfort_enabled),
                         float(self.synth3d_comfort_soft_pct),
                         float(self.synth3d_comfort_hard_pct))
                if state != self._synth3d_pushed:
                    kwargs = dict(model_path=state[5], ort_dir=state[6],
                                  diagnostics=state[4])
                    # Per-shot auto-convergence (round 5). A pre-round-5 .pyd
                    # has no such parameter: retry without it (manual
                    # convergence continues) -- same probe idiom as side=.
                    if self._synth3d_takes_auto_conv and state[12]:
                        kwargs['auto_convergence'] = True
                    # Temporal disocclusion plate (round 5a), same idiom.
                    if self._synth3d_takes_temporal_fill and state[13]:
                        kwargs['temporal_fill'] = True
                    # Lab is explicitly opt-in at the ABI boundary. An older
                    # module rejects the keyword once, then the compatibility
                    # probe retries without it on the following frame.
                    if self._synth3d_takes_stereo_lab and state[14]:
                        kwargs['stereo_lab'] = True
                    if self._synth3d_takes_comfort and state[15]:
                        kwargs.update(
                            comfort_enabled=True,
                            comfort_soft_pct=state[16],
                            comfort_hard_pct=state[17])
                        # The player IS the explicit apply request (ruling
                        # 2026-08-09): without comfort_apply the envelope is
                        # carried but bypassed and the raw v521c pair stays
                        # reference-comparable. A pre-ruling .pyd rejects the
                        # keyword and applies on comfort_enabled alone -- the
                        # probe below then drops it, preserving old behavior.
                        if self._synth3d_takes_comfort_apply:
                            kwargs['comfort_apply'] = True
                    # The grid is part of the shared depth service's key, so a
                    # preset switch must reach the renderer with it. A .pyd from
                    # before round 4 has no side= parameter: retry without it
                    # (the renderer then uses its own 756 default) instead of
                    # losing synthesis entirely -- same probe idiom as
                    # _uniforms_take_disparity.
                    if self._synth3d_takes_side and state[7] > 0:
                        kwargs['side'] = state[7]
                    if (self._synth3d_takes_rect
                            and state[8] > 0 and state[9] > 0):
                        kwargs.update(grid_width=state[8],
                                      grid_height=state[9],
                                      crop_top=state[10],
                                      crop_bottom=state[11])
                    self._send_safety_valve()
                    try:
                        ok = self._r.set_synth3d(*state[:4], **kwargs)
                    except (AttributeError, TypeError) as exc:
                        # Python and test doubles identify the rejected keyword;
                        # pybind11 may only report opaque incompatible arguments.
                        # Prefer the explicit name, otherwise peel parameters in
                        # reverse ABI chronology.
                        rejected = None
                        message = str(exc)
                        if isinstance(exc, TypeError) and 'unexpected keyword' in message:
                            for candidate in (
                                    'comfort_apply', 'comfort_enabled',
                                    'stereo_lab',
                                    'temporal_fill', 'auto_convergence',
                                    'grid_width', 'side'):
                                if candidate in message:
                                    rejected = candidate
                                    break
                        if rejected is None and isinstance(exc, TypeError):
                            for candidate in (
                                    'comfort_apply', 'comfort_enabled',
                                    'stereo_lab',
                                    'temporal_fill', 'auto_convergence',
                                    'grid_width', 'side'):
                                if candidate in kwargs:
                                    rejected = candidate
                                    break
                        if rejected == 'comfort_apply':
                            self._synth3d_takes_comfort_apply = False
                            logger.warning(
                                "[NATIVE-WIDGET] set_synth3d has no "
                                "comfort_apply= (pre-ruling .pyd); the comfort "
                                "envelope applies on comfort_enabled alone")
                        elif rejected == 'comfort_enabled':
                            self._synth3d_takes_comfort = False
                            logger.warning(
                                "[NATIVE-WIDGET] set_synth3d has no calibrated "
                                "comfort arguments (old .pyd); comfort envelope "
                                "disabled until the native module is rebuilt")
                        elif rejected == 'stereo_lab':
                            self._synth3d_takes_stereo_lab = False
                            logger.warning(
                                "[NATIVE-WIDGET] set_synth3d has no "
                                "stereo_lab= (old .pyd); native default kept")
                            # Lab is now on by default. Retry immediately without
                            # the new keyword so an older otherwise-compatible
                            # renderer still receives this frame's configuration.
                            kwargs.pop('stereo_lab', None)
                            try:
                                ok = self._r.set_synth3d(*state[:4], **kwargs)
                            except (AttributeError, TypeError):
                                pass  # next frame peels the next old-ABI keyword
                            else:
                                if ok:
                                    self._synth3d_pushed = state
                        elif rejected == 'temporal_fill':
                            # Only temporal_fill is unsupported: retry without
                            # it on the next frame (stretch fill continues).
                            self._synth3d_takes_temporal_fill = False
                            logger.warning(
                                "[NATIVE-WIDGET] set_synth3d has no "
                                "temporal_fill= (old .pyd); stretch "
                                "disocclusion fill only")
                        elif rejected == 'auto_convergence':
                            # Only auto_convergence is unsupported: leave
                            # _synth3d_pushed alone so the next frame retries
                            # without it (manual convergence still applies).
                            self._synth3d_takes_auto_conv = False
                            logger.warning(
                                "[NATIVE-WIDGET] set_synth3d has no "
                                "auto_convergence= (old .pyd); manual "
                                "convergence only")
                        elif rejected == 'grid_width':
                            # A renderer old enough not to understand rectangular
                            # grids cannot safely open the rectangular ONNX path.
                            # Do not cache the attempted state; the host will keep
                            # square operation on builds whose status has no crop.
                            self._synth3d_takes_rect = False
                            logger.warning("[NATIVE-WIDGET] set_synth3d has no "
                                           "rectangular-grid/ROI arguments "
                                           "(old .pyd); adaptive aspect disabled")
                        elif rejected == 'side':
                            # Only side= is unsupported: leave _synth3d_pushed
                            # alone so the next frame retries without it.
                            self._synth3d_takes_side = False
                            logger.warning("[NATIVE-WIDGET] set_synth3d has no "
                                           "side= (old .pyd); depth presets fall "
                                           "back to the renderer's default grid")
                        else:
                            self._have_synth3d = False
                            logger.warning("[NATIVE-WIDGET] set_synth3d unavailable "
                                           "(old .pyd); 2D->3D synthesis disabled")
                    else:
                        # A False return means the renderer refused the push (e.g. before
                        # initialize) -- do not cache it as pushed, so it retries next frame.
                        if ok:
                            self._synth3d_pushed = state
            if self._have_synth3d_output_eye:
                output_eye = 1 if self.eye_view == 'right' else 0
                if output_eye != self._synth3d_output_eye_pushed:
                    try:
                        self._r.set_synth3d_output_eye(output_eye)
                    except (AttributeError, TypeError):
                        self._have_synth3d_output_eye = False
                        logger.warning(
                            "[NATIVE-WIDGET] Synth3D output-eye selector unavailable "
                            "(old .pyd); right Dual Projector eye is unsafe")
                    else:
                        self._synth3d_output_eye_pushed = output_eye
            if lookahead_upload is not None:
                (future_y, future_u, future_v, flow_x, flow_y, flow_q,
                 current_pts, future_pts, future_scale) = lookahead_upload
                started = time.perf_counter()
                try:
                    armed = self._r.synth3d_set_lookahead_frame(
                        future_y, future_u, future_v,
                        flow_x, flow_y, flow_q,
                        float(current_pts), float(future_pts),
                        float(future_scale))
                except (AttributeError, TypeError) as exc:
                    self._lookahead_native_supported = False
                    armed = False
                    if not self._lookahead_failure_logged:
                        logger.warning(
                            f"[SYNTH3D-LOOKAHEAD] upload ABI unavailable ({exc}); "
                            "normal spatial fill retained")
                        self._lookahead_failure_logged = True
                self._lookahead_upload_ms.append(
                    (time.perf_counter() - started) * 1000.0)
                self._lookahead_native_armed = bool(armed)
                if armed:
                    self._lookahead_pairs += 1
                else:
                    try:
                        self._r.synth3d_clear_lookahead()
                    except Exception:
                        pass
                    error = ""
                    try:
                        error = str(self._r.last_error())
                    except Exception:
                        pass
                    logger.debug(
                        "[SYNTH3D-LOOKAHEAD] pair rejected before Present"
                        f"{': ' + error if error else ''}")
            # MatAnyone 2 refines ownership only; depth remains the source of
            # geometry. A stale/absent result explicitly disarms t4 so the
            # shader falls back to its normal robust warp without retaining a
            # contour from an earlier scene or seek.
            if self._have_synth3d_human_matte:
                matte_key = display_matte_key
                if matte_key != self._synth3d_human_matte_uploaded:
                    frame = display_matte
                    try:
                        setter = getattr(self._r, 'synth3d_set_human_matte', None)
                        if setter is None:
                            setter = self._r.synth3d_set_test_matte
                        if frame is None:
                            ok = setter(None)
                        else:
                            # Three regimes: full alpha-aware reconstruction
                            # only for a well-registered matte, conservative
                            # guard for an uncertain-but-useful projection, and
                            # None upstream below the rejection threshold.  A
                            # marginal tracker can therefore never perform the
                            # most visible contour rewrite.
                            #
                            # The promotion is decided by the transport, which
                            # owns both the evidence and the age policy, and
                            # arrives as a boolean.  Re-thresholding a score
                            # here would put half of one decision in a module
                            # that cannot see why the score has the value it
                            # has.  Default True: a service that predates the
                            # flag only ever delivered fresh network mattes.
                            mode = ('contour'
                                    if getattr(frame, 'allow_contour', True)
                                    else 'guard')
                            reliability = getattr(frame, 'reliability', None)
                            # The layout of this very alpha and reliability,
                            # when the player computed it off this thread:
                            # only the copy is left to do. Without it, or if
                            # the renderer will not take it, the alpha goes
                            # the way it always went.
                            packed = (getattr(frame, 'packed', None)
                                      if self._have_packed_matte else None)
                            sent = False
                            if packed is not None:
                                try:
                                    ok = self._r.synth3d_set_packed_matte(
                                        packed, mode)
                                    sent = True
                                except (AttributeError, TypeError):
                                    # A native module predating it.
                                    self._have_packed_matte = False
                                except RuntimeError:
                                    sent = False
                            if not sent:
                                try:
                                    ok = setter(frame.alpha, mode, reliability)
                                except TypeError:
                                    # Compatibility with a native module
                                    # predating the local-reliability channel.
                                    ok = setter(frame.alpha, mode)
                    except (AttributeError, TypeError):
                        self._have_synth3d_human_matte = False
                        logger.warning("[NATIVE-WIDGET] human-matte API unavailable "
                                       "(old .pyd); MatAnyone 2 guidance disabled")
                    else:
                        # The production binding returns bool. Pre-production
                        # builds exposed the same operation as a void method;
                        # ``None`` therefore also means the upload completed.
                        if ok is not False:
                            self._synth3d_human_matte_uploaded = matte_key
            # The subtitle texture persists on the GPU (slot t0) — upload only
            # when the image actually changed, not on every frame.
            if self._sub is not None and self._sub_dirty:
                if not self._r.set_subtitle_rgba(self._sub[0]):
                    return self._invalidate_renderer("subtitle upload")
                self._sub_dirty = False
            if not self._push_hud_to_renderer():
                return self._invalidate_renderer("HUD upload/state")
            if self._have_video_time:
                try:
                    self._r.set_video_time_ms(float(display_time_ms))
                except (AttributeError, TypeError):
                    # Compatibility with a pyd predating the timed frame path.
                    self._have_video_time = False
            # Route by plane dtype: uint16 (10-bit HEVC) -> R16 path with plane_scale;
            # uint8 -> the existing R8 path. Same TypeError/AttributeError-probe idiom
            # as _uniforms_take_disparity: an old .pyd without set_yuv_frame16 drops
            # 10-bit frames (logged once) instead of crashing; 8-bit is unaffected.
            is16 = (yl is not None and getattr(yl, 'dtype', None) == np.uint16)
            _t_up0 = time.perf_counter() if self._diag else 0.0
            delivery = getattr(self, 'synth3d_delivery', None)
            self.synth3d_delivery = None
            cache = getattr(self, '_lead_cache', None)
            mono = ((yr is None and ur is None and vr is None)
                    or (yr is yl and ur is ul and vr is vl))
            reused = (delivery and self.synth3d_enabled and self._have_video_time
                      and mono and cache and display_time_ms >= 0.0
                      and cache.reuse(self._r, (yl, ul, vl), display_time_ms,
                                      float(self.plane_scale) if is16 else 1.0))
            if reused:
                uploaded = True
            elif is16:
                if not self._have_yuv16:
                    return False
                try:
                    uploaded = self._r.set_yuv_frame16(
                        yl, ul, vl, yr, ur, vr, float(self.plane_scale))
                except (AttributeError, TypeError):
                    self._have_yuv16 = False
                    if not self._yuv16_unsupported_logged:
                        logger.warning("[NATIVE-WIDGET] set_yuv_frame16 unavailable "
                                       "(old .pyd); dropping 10-bit frames")
                        self._yuv16_unsupported_logged = True
                    return False
            else:
                uploaded = self._r.set_yuv_frame(yl, ul, vl, yr, ur, vr)
            if not uploaded:
                return self._invalidate_renderer(
                    "16-bit YUV upload" if is16 else "YUV upload")
            if (delivery and self.synth3d_enabled and self._have_video_time
                    and display_time_ms >= 0.0
                    and hasattr(self._r, 'synth3d_lead')):
                batch, lead = delivery
                if batch and display_time_ms == self.video_time_ms:
                    self._r.synth3d_batch(batch)
                if lead is not None:
                    if mono and cache:
                        cache.offer(self._r, *lead)
                    else:
                        self._r.synth3d_lead(*lead[0], lead[1])
            if self._diag:
                _t_up1 = time.perf_counter()
                self._diag_upload.append((_t_up1 - _t_up0) * 1000.0)
            self._before_present()
            interval = 1 if self.present_vsync else 0
            handed_over = bool(
                self.present_async and self._present_interval_supported
                and self._present_sync_proven
                and self._submit_present(interval))
            if handed_over:
                # Present now runs on the present thread; its outcome is
                # collected before this renderer is touched again
                # (_settle_present).
                presented = True
            elif self._present_interval_supported:
                try:
                    presented = self._r.present(interval)
                except TypeError:
                    # Compatibility with a pyd built before the optional
                    # sync_interval argument. Correctness is preserved, though
                    # the secondary preview remains blocking until rebuilt.
                    self._present_interval_supported = False
                    presented = self._r.present()
                    if not self._present_interval_warned:
                        logger.warning("[NATIVE-WIDGET] renderer lacks present(sync_interval); "
                                       "dual-output preview uses compatibility vsync")
                        self._present_interval_warned = True
            else:
                presented = self._r.present()
            if not presented:
                return self._invalidate_renderer("Present")
            if not handed_over:
                self._present_sync_proven = self._present_interval_supported
            self._lookahead_native_armed = False
            self.has_video = True
            if (self._lookahead_requested and
                    time.monotonic() - self._lookahead_report_at >= 5.0):
                flow_sorted = sorted(self._lookahead_flow_ms)
                upload_sorted = sorted(self._lookahead_upload_ms)
                logger.info(
                    f"[SYNTH3D-LOOKAHEAD] pairs={self._lookahead_pairs} "
                    f"resets={self._lookahead_resets} delay_ms="
                    f"{(lookahead_upload[7] - lookahead_upload[6]) if lookahead_upload else 0.0:.2f} "
                    f"nvofa_ms p50={_pct(flow_sorted, 0.5):.2f} "
                    f"p95={_pct(flow_sorted, 0.95):.2f} | gpu_upload_ms "
                    f"p50={_pct(upload_sorted, 0.5):.2f} "
                    f"p95={_pct(upload_sorted, 0.95):.2f}")
                self._lookahead_flow_ms.clear()
                self._lookahead_upload_ms.clear()
                self._lookahead_report_at = time.monotonic()
            if self._diag:
                self._diag_present.append((time.perf_counter() - _t_up1) * 1000.0)
                if self._diag_win is not None and (time.perf_counter() - self._diag_win) >= 5.0:
                    _ss, _su, _sp = (sorted(self._diag_slot), sorted(self._diag_upload),
                                     sorted(self._diag_present))
                    logger.info(
                        f"[HEVC-METER] widget slot ms p50={_pct(_ss, 0.5):.1f} "
                        f"p99={_pct(_ss, 0.99):.1f} max={(_ss[-1] if _ss else 0.0):.1f} | "
                        f"upload ms p50={_pct(_su, 0.5):.2f} p99={_pct(_su, 0.99):.2f} "
                        f"max={(_su[-1] if _su else 0.0):.2f} | present ms "
                        f"p50={_pct(_sp, 0.5):.2f} p99={_pct(_sp, 0.99):.2f} "
                        f"max={(_sp[-1] if _sp else 0.0):.2f} | n={len(_ss)}")
                    self._diag_slot, self._diag_upload, self._diag_present = [], [], []
                    self._diag_win = time.perf_counter()
            return True
        except Exception as e:
            return self._invalidate_renderer("frame delivery exception", e)

    # --- contract: control ----------------------------------------------------
    def set_lookahead_advisory(self, cut_in_ms, storm_in_ms, cut_pts_ms=None):
        """Two-filter look-ahead advisory → renderer → depth service.
        None means 'no upcoming event'. cut_pts_ms is the ABSOLUTE media PTS
        of the same reported cut (shot identity for the native cross-shot
        gate). False when the renderer or its synth3d session is not up
        (harmless: the pump retries next tick). While this output's Present
        is in hand on the present thread the advisory is kept and reaches the
        renderer as soon as that Present is over (True: accepted)."""
        r = self._r
        if r is None or not hasattr(r, 'synth3d_set_lookahead'):
            return False
        # (getattr: this method is also driven on minimal hosts that only
        # carry a renderer.)
        worker = getattr(self, '_present_worker', None)
        if worker is not None and worker.busy():
            self._defer_call('advisory', (cut_in_ms, storm_in_ms, cut_pts_ms))
            return True
        if getattr(self, '_deferred_calls', None):
            self._apply_deferred_calls()
        return NativeFramepackWidget._send_lookahead_advisory(
            r, cut_in_ms, storm_in_ms, cut_pts_ms)

    def _send_safety_valve(self):
        """Tell the renderer which safety valve and which contour rendering
        to use, once per renderer (the native side remembers both across
        set_synth3d)."""
        r = getattr(self, '_r', None)
        if r is None or getattr(self, '_safety_valve_sent_to', None) is r:
            return
        local = getattr(self, '_safety_valve_local', None)
        if local is None:
            local = _safety_valve_local_requested()
        setter = getattr(r, 'synth3d_set_safety_valve_local', None)
        if setter is not None:
            try:
                setter(bool(local))
            except Exception:
                logger.exception("[2D3D] safety valve selection failed")
        layers = getattr(self, '_contour_layers', None)
        if layers is None:
            layers = _contour_layers_requested()
        setter = getattr(r, 'synth3d_set_contour_layers', None)
        if setter is not None:
            try:
                setter(bool(layers))
            except Exception:
                logger.exception("[2D3D] contour layers selection failed")
        self._safety_valve_sent_to = r

    @staticmethod
    def _send_lookahead_advisory(r, cut_in_ms, storm_in_ms, cut_pts_ms=None,
                                 waited_ms=0.0):
        # None -> -1e9 (the C++ NONE sentinel). NEVER -1.0: small negative
        # delays are real hold-window data ("the cut landed a frame ago").
        # The ABSOLUTE pts is different: a media PTS is always >= 0, so -1.0
        # is its natural (and the binding's default) "none".
        _NONE = -1.0e9
        try:
            cut = _NONE if cut_in_ms is None else float(cut_in_ms)
            storm = _NONE if storm_in_ms is None else float(storm_in_ms)
            if waited_ms > 0.0:
                # The renderer dates an advisory when it receives it and ages
                # its delays from there. One that waited for a Present has
                # them brought forward by that wait, so that it reads exactly
                # as if it had been received when it was issued.
                if cut > 0.5 * _NONE:
                    cut -= waited_ms
                if storm > 0.5 * _NONE:
                    storm -= waited_ms
            pts = -1.0 if cut_pts_ms is None else float(cut_pts_ms)
            try:
                return bool(r.synth3d_set_lookahead(cut, storm, pts))
            except TypeError:
                # pyd d'avant la garde cross-shot : l'avis relatif doit
                # continuer de passer, jamais un False silencieux.
                return bool(r.synth3d_set_lookahead(cut, storm))
        except Exception:
            return False

    def set_motion_hints(self, hints):
        """Indices de mouvement du décodeur (04/08) -> service de profondeur.
        `hints` est le dict émis par motionHintsReady. False si le renderer ou
        sa session synth3d n'est pas montée (best-effort, jamais bloquant).
        While this output's Present is in hand on the present thread the hints
        are kept and reach the renderer, in order, before the next frame."""
        r = self._r
        if r is None or not hasattr(r, 'synth3d_set_motion_hints'):
            return False
        worker = getattr(self, '_present_worker', None)
        if worker is not None and worker.busy():
            self._defer_call('motion', hints)
            return True
        if getattr(self, '_deferred_calls', None):
            self._apply_deferred_calls()
        return NativeFramepackWidget._send_motion_hints(r, hints)

    @staticmethod
    def _send_motion_hints(r, hints):
        try:
            return bool(r.synth3d_set_motion_hints(
                float(hints['pts_ms']), float(hints['frame_ms']),
                int(hints['blocks_w']), int(hints['blocks_h']),
                int(hints['source_width']), int(hints['source_height']),
                hints['mv_xy'], hints.get('valid')))
        except Exception:
            return False

    def set_stereo_mode(self, mode_str):
        self._stereo_mode = _MODE.get(str(mode_str).lower(), 1)
        self.current_stereo_mode = self._stereo_mode

    def _push_hud_to_renderer(self):
        """Push changed HUD state/texture to the live renderer.

        The compatibility probe keeps a pre-HUD .pyd playable: video and
        subtitles continue normally, while the host can fall back to the Qt bar.
        """
        if not self._have_hud_api or not self._r or self._r is False:
            return True
        try:
            if self._hud_state_dirty:
                if self._hud is None:
                    self._r.set_hud_state(False)
                else:
                    _rgba, rect, disparity, opacity = self._hud
                    self._r.set_hud_state(True, rect[0], rect[1], rect[2], rect[3],
                                          disparity, opacity)
                self._hud_state_dirty = False
            if self._hud is not None and self._hud_dirty:
                preview = self._hud_preview
                upload = getattr(self._r, 'set_hud_with_preview', None)
                if (preview and upload and self.transfer_sel in (1, 2, 3, 4)
                        and self.yuv_matrix_sel == preview[2].matrix
                        and self.transfer_sel in (preview[2].transfer, preview[2].transfer + 1)):
                    x, y, frame = preview
                    ok = upload(self._hud[0], x, y, *frame.planes)
                else:
                    ok = self._r.set_hud_rgba(self._hud[0])
                if not ok:
                    return False
                self._hud_dirty = False
            return True
        except (AttributeError, TypeError):
            self._have_hud_api = False
            self._hud_state_dirty = False
            self._hud_dirty = False
            if not self._hud_api_warned:
                logger.warning("[NATIVE-WIDGET] stereo HUD API unavailable (old .pyd)")
                self._hud_api_warned = True
            return True
        except Exception as exc:
            logger.warning(f"[NATIVE-WIDGET] stereo HUD push failed: {exc}")
            return False

    def set_hud(self, rgba_array, x, y, w, h, disparity=0.003, opacity=1.0,
                preview=None):
        """Stage an HxWx4 HUD in normalized one-eye video coordinates."""
        try:
            rect = (float(x), float(y), float(w), float(h))
            # This texture is normally uploaded on the next video-frame slot,
            # after the caller's capture buffer may have been destroyed.  A
            # forced copy is therefore part of this API's ownership contract;
            # np.ascontiguousarray() is insufficient when the input is already
            # contiguous because it aliases the caller's memory.
            owned_rgba = np.array(rgba_array, dtype=np.uint8, order="C", copy=True)
            if owned_rgba.ndim != 3 or owned_rgba.shape[2] != 4:
                raise ValueError("HUD texture must have shape HxWx4")
            self._hud = (owned_rgba, rect,
                         float(disparity), max(0.0, min(1.0, float(opacity))))
            self._hud_preview = preview
            self._hud_dirty = True
            self._hud_state_dirty = True
        except Exception as exc:
            logger.warning(f"[NATIVE-WIDGET] set_hud failed: {exc}")
            self._hud = None
            self._hud_preview = None
            self._hud_state_dirty = True

    def clear_hud(self):
        if self._hud is None and not self._hud_state_dirty:
            return
        self._hud = None
        self._hud_preview = None
        self._hud_dirty = False
        self._hud_state_dirty = True

    def refresh_hud(self):
        """Upload/present a changed HUD while media is paused.

        Video playback already pushes it from set_frame_yuv_views; this path is
        used only when no new frame is expected, and presents with interval 0.
        """
        if not self._r or self._r is False or self._rendering_paused:
            return False
        self._settle_present(self._PRESENT_DRAIN_S)
        if not self._r or self._r is False:
            return False
        if not self._push_hud_to_renderer():
            return self._invalidate_renderer("HUD refresh")
        if not self.has_video:
            return True
        try:
            if not self._r.present(0):
                return self._invalidate_renderer("HUD refresh Present")
            return True
        except Exception as exc:
            return self._invalidate_renderer("HUD refresh exception", exc)

    # --- picture format (anamorphic lens) --------------------------------------
    def _push_picture_scale(self):
        """Hand the picture format to the live renderer when it changed.

        Never called with the format off on a fresh renderer, so an older .pyd
        without set_picture_scale is only ever probed when the user asks for a
        scale -- and then keeps playing unscaled (logged once).
        """
        scale = self.picture_scale
        if (scale == self._picture_scale_pushed or not self._have_picture_scale
                or not self._r or self._r is False):
            return
        try:
            self._r.set_picture_scale(float(scale[0]), float(scale[1]))
            self._picture_scale_pushed = scale
        except (AttributeError, TypeError):
            self._have_picture_scale = False
            logger.warning("[NATIVE-WIDGET] set_picture_scale unavailable (old .pyd); "
                           "picture format ignored")

    def set_picture_scale(self, horizontal, vertical):
        """Set the picture format and show it at once, also on a paused picture."""
        scale = picture_format.normalize((horizontal, vertical))
        if scale == self.picture_scale:
            return
        self.picture_scale = scale
        if not self._r or self._r is False or self._rendering_paused:
            return                      # forwarded with the next delivered frame
        self._settle_present(self._PRESENT_DRAIN_S)
        if not self._r or self._r is False:
            return
        self._push_picture_scale()
        if self.has_video:
            try:
                # Non-blocking: during playback the next frame's Present owns the timing.
                if not self._r.present(0):
                    self._invalidate_renderer("picture format Present")
            except Exception as exc:
                self._invalidate_renderer("picture format exception", exc)

    def _eye_display_aspect(self):
        """The aspect the renderer fits for one eye (same derivation as its own)."""
        aspect = 0.0
        try:
            aspect = float(self.source_aspect)
        except Exception:
            pass
        if aspect <= 0.0 and self._last_eye_size and self._last_eye_size[1]:
            aspect = self._last_eye_size[0] / self._last_eye_size[1]
        return aspect if aspect > 0.0 else 16.0 / 9.0

    def picture_visible_window(self):
        """(u0, v0, u1, v1): the part of one eye's picture that is on screen.

        The whole picture, (0, 0, 1, 1), unless a picture scale crops it.
        """
        if self.picture_scale == (1.0, 1.0):
            return (0.0, 0.0, 1.0, 1.0)
        hfill, vfill = picture_format.slot_fills(
            self._stereo_mode, max(1, self.width()), max(1, self.height()),
            self._eye_display_aspect(), self.picture_scale)
        return picture_format.visible_window(hfill, vfill)

    def stereo_hud_video_uv(self, x, y):
        """Map one Qt-local output point to normalized one-eye video UV.

        This mirrors native_renderer.cpp's aspect viewport and the HLSL's
        SBS/TAB/FramePack split, including the 45-pixel HDMI gap and per-eye
        letterbox. None means the point is in a black bar/gap.
        """
        ow, oh = float(max(1, self.width())), float(max(1, self.height()))
        px, py = float(x), float(y)
        if px < 0.0 or py < 0.0 or px >= ow or py >= oh:
            return None
        if self.picture_scale != (1.0, 1.0):
            # With a picture format the renderer places each eye in its slot itself;
            # sylc.picture_format mirrors that path (verified against rendered frames).
            hit = picture_format.eye_uv_at(
                self._stereo_mode, ow, oh, self._eye_display_aspect(),
                self.picture_scale, px, py)
            return None if hit is None else (hit[1], hit[2])

        eye_aspect = 0.0
        try:
            eye_aspect = float(self.source_aspect)
        except Exception:
            pass
        if eye_aspect <= 0.0 and self._last_eye_size and self._last_eye_size[1]:
            eye_aspect = self._last_eye_size[0] / self._last_eye_size[1]
        if eye_aspect <= 0.0:
            eye_aspect = 16.0 / 9.0

        target_aspect = 1920.0 / 2205.0 if self._stereo_mode == 1 else eye_aspect
        out_aspect = ow / oh
        vx = vy = 0.0
        vw, vh = ow, oh
        if out_aspect > target_aspect:
            vw = oh * target_aspect
            vx = (ow - vw) * 0.5
        else:
            vh = ow / target_aspect
            vy = (oh - vh) * 0.5
        if px < vx or px >= vx + vw or py < vy or py >= vy + vh:
            return None
        sx, sy = (px - vx) / vw, (py - vy) / vh

        if self._stereo_mode == 2:       # SBS
            return ((sx * 2.0) if sx < 0.5 else ((sx - 0.5) * 2.0), sy)
        if self._stereo_mode == 3:       # TAB
            return (sx, (sy * 2.0) if sy < 0.5 else ((sy - 0.5) * 2.0))
        if self._stereo_mode != 1:       # 2D / one-eye projector
            return (sx, sy)

        top = 1080.0 / 2205.0
        gap_end = 1125.0 / 2205.0
        if sy < top:
            slot_y = sy / top
        elif sy > gap_end:
            slot_y = (sy - gap_end) / top
        else:
            return None
        slot_aspect = 1920.0 / 1080.0
        if eye_aspect >= slot_aspect:
            hfill, vfill = 1.0, slot_aspect / eye_aspect
        else:
            hfill, vfill = eye_aspect / slot_aspect, 1.0
        hbar, vbar = (1.0 - hfill) * 0.5, (1.0 - vfill) * 0.5
        if sx < hbar or sx > 1.0 - hbar or slot_y < vbar or slot_y > 1.0 - vbar:
            return None
        return ((sx - hbar) / hfill, (slot_y - vbar) / vfill)

    def pause_rendering(self):
        self.reset_synth3d_lookahead("render pause")
        self._rendering_paused = True
        self._settle_present(self._PRESENT_DRAIN_S)
        if self._r and self._r is not False:
            try:
                self._r.pause()
            except Exception:
                pass

    def resume_rendering(self):
        self._rendering_paused = False
        self._settle_present(self._PRESENT_DRAIN_S)
        if self._r and self._r is not False:
            try:
                self._r.resume()
            except Exception:
                pass

    def set_synth3d_human_matte(self, frame):
        """Stage one shared MatAnyone result for upload on the next frame.

        ``frame`` is intentionally duck-typed (sequence, generation, alpha) so
        this display module does not import or own the worker service.
        """
        if frame is None:
            key = None
        else:
            # One network matte can be projected to several presentation
            # frames. Caching only by worker sequence froze its first projected
            # contour until the next inference -- hence fringes in motion that
            # disappeared as soon as playback was paused.
            key = (int(frame.generation), int(frame.sequence),
                   int(getattr(frame, 'transport_revision', 0)))
        if key == self._synth3d_human_matte_key:
            return
        self._synth3d_human_matte = frame
        self._synth3d_human_matte_key = key

    def clear_textures(self):
        self.has_video = False
        self.reset_synth3d_lookahead("clear textures")
        self.set_synth3d_human_matte(None)
        # C2: reset the display-aspect override so the next source derives aspect from
        # planes again until the player re-sets it.
        self.source_aspect = 0.0
        self._settle_present(self._PRESENT_DRAIN_S)
        if self._r and self._r is not False:
            try:
                self._r.clear_frame()
                if not self._r.present():
                    self._invalidate_renderer("clear Present")
            except Exception as exc:
                self._invalidate_renderer("clear exception", exc)

    def set_subtitle(self, rgba_array, x, y, w, h, video_width=1920, video_height=1080,
                     disparity=0.0):
        """disparity: stereoscopic overlay depth — horizontal disparity normalized
        to eye width; > 0 floats the subtitle in FRONT of the screen (each eye view
        is shifted by half, in opposite directions). 0.0 = screen depth."""
        try:
            vw = float(video_width) or 1920.0
            vh = float(video_height) or 1080.0
            nx, ny = x / vw, y / vh
            nw, nh = w / vw, h / vh
            self._sub = (np.ascontiguousarray(rgba_array, dtype=np.uint8),
                         (nx, ny, nw, nh), float(disparity))
            self._sub_dirty = True
        except Exception as e:
            logger.warning(f"[NATIVE-WIDGET] set_subtitle failed: {e}")
            self._sub = None

    def clear_subtitle(self):
        self._sub = None

    def set_subtitle_depth(self, disparity):
        """Dynamic depth override for the overlay (BD3D per-GOP offset metadata).

        Applies on top of whatever subtitle is displayed, without re-uploading
        the bitmap. Pass None to clear (per-cue authored disparity applies)."""
        self._sub_depth_override = None if disparity is None else float(disparity)

    # --- deprecated / no-ops the player may still call ------------------------
    def set_frame_fast(self, *args, **kwargs):
        pass  # legacy packed-array path; unused in the YUV pipeline

    def _range_mode(self):
        """0: video range decoded as the standard says; 1: the former decoding of
        SDR pictures (SYLC_LIMITED_RANGE=0)."""
        return 1 if os.environ.get('SYLC_LIMITED_RANGE', '1') == '0' else 0

    def set_hdr_brightness(self, level):
        """The HDR brightness, shown at once -- also on a paused picture, as
        set_picture_scale does (review 2026-12-09)."""
        if level == self.hdr_brightness:
            return
        self.hdr_brightness = level
        if not self._r or self._r is False or self._rendering_paused:
            return                      # forwarded with the next delivered frame
        self._settle_present(self._PRESENT_DRAIN_S)
        if not self._r or self._r is False:
            return
        try:
            self._r.set_hdr_params(*self._hdr_args())
            self._r.set_tone_params(*self._tone_args())
        except (AttributeError, TypeError):
            return                      # an older module: with the next frame
        if self.has_video:
            try:
                if not self._r.present(0):
                    self._invalidate_renderer("HDR brightness Present")
            except Exception as exc:
                self._invalidate_renderer("HDR brightness exception", exc)

    def _hdr_args(self):
        """(display peak for the HDR output, 0 = absolute light; brightness
        gain) for the renderer. SYLC_HDR_DISPLAY_ADAPT=0: absolute light."""
        from sylc.export_sdr import hdr_brightness_gain
        peak = 0.0 if os.environ.get('SYLC_HDR_DISPLAY_ADAPT', '1') == '0' else float(self._display_peak or 0.0)
        if peak <= 0.0:
            # no display peak to fit the picture into (unknown, or the switch):
            # the absolute light, as before -- a gain alone would only clip more
            return 0.0, 1.0
        return peak, hdr_brightness_gain(self.hdr_brightness, self._sdr_white)

    _TONE_PEAK_TAU_S = 0.12    # a late peak reaches ~95 % in 0.36 s

    def _tone_peak_now(self):
        """The film's peak handed to the renderer. Before the first picture it
        is the player's value at once; once pictures show, a new value (the
        peak refined off the GUI thread, a moment after the start) is reached
        smoothly instead of jumping the fitting (review 2026-12-09)."""
        import math
        target = float(self.tone_peak_nits or 1000.0)
        now = time.monotonic()
        if self._tone_peak_shown is None or not self.has_video:
            self._tone_peak_shown, self._tone_peak_at = target, now
            return target
        dt = max(now - self._tone_peak_at, 1.0 / 60.0)     # at least one frame's step
        self._tone_peak_at = now
        self._tone_peak_shown += (target - self._tone_peak_shown) * (
            1.0 - math.exp(-dt / self._TONE_PEAK_TAU_S))
        if abs(self._tone_peak_shown - target) < 1e-3 * target:
            self._tone_peak_shown = target
        return self._tone_peak_shown

    def _tone_args(self):
        """(the film's peak for the conversions -- NEGATIVE asks the former SDR
        curve, SYLC_SDR_CURVE=0, while the HDR output keeps the real peak;
        scRGB white of subtitles in the HDR outputs: the graphics white x the
        HDR brightness gain, through the film's own fitting to the display)
        for the renderer."""
        import numpy as np
        from sylc.export_sdr import CURVE_ENV, GRAPHICS_WHITE, HDR_REFERENCE_WHITE, eetf
        display_peak, gain = self._hdr_args()
        peak = self._tone_peak_now()
        white = GRAPHICS_WHITE * gain
        if display_peak > 0.0:
            white = float(eetf(np.array([HDR_REFERENCE_WHITE * gain]), peak * gain,
                               display_peak)[0]) / 80.0
        if os.environ.get(CURVE_ENV, '1') == '0':
            return -peak, white
        return peak, white

    def _push_tone_state(self, r):
        """Hand the renderer its tone, range and HDR parameters; each one
        switched off alone if this module lacks it (review 2026-12-09: one try
        block for the three turned the SDR curve off with a missing
        set_hdr_params)."""
        if self._have_tone_params:
            try:
                r.set_tone_params(*self._tone_args())
            except (AttributeError, TypeError):
                self._have_tone_params = False     # an older module: the former curve
        if self._have_range_mode:
            try:
                r.set_range_mode(self._range_mode())
            except (AttributeError, TypeError):
                self._have_range_mode = False
        if self._have_hdr_params:
            try:
                r.set_hdr_params(*self._hdr_args())
            except (AttributeError, TypeError):
                self._have_hdr_params = False      # an older module: absolute light

    def set_source_hdr(self, source_hdr):
        """The source played is HDR (PQ / HLG shown in HDR) or not. The swap
        chain follows (HDR source on an HDR display only); a renderer built for
        the other chain is rebuilt when the next frame comes
        (_rebuild_if_chain_changed). Call it before choosing the source's
        transfer selector from _hdr."""
        self._source_hdr = bool(source_hdr)
        hdr = self._wants_hdr(self._display_hdr, self._source_hdr)
        self.transfer_sel = _retarget_transfer(int(getattr(self, 'transfer_sel', 0)), hdr)
        if hdr != self._hdr:
            logger.info(f"[NATIVE-WIDGET] swap chain -> {'HDR' if hdr else 'SDR'} "
                        f"(display HDR {self._display_hdr}, source HDR {self._source_hdr})")
        self._set_output_hdr(hdr)

    def _set_output_hdr(self, hdr):
        """The swap chain this widget draws (HDR or SDR); says so when it changes."""
        hdr = bool(hdr)
        changed = hdr != bool(self._hdr)
        self._hdr = hdr
        if changed:
            self.outputChanged.emit(hdr)

    def refresh_sdr_white_level(self):
        """The window may be on another display now (fullscreen on a second
        screen): read its HDR state and SDR white again; the swap chain follows."""
        try:
            hwnd = int(self.winId())
        except Exception:
            return
        display, self._sdr_white = query_display_hdr(hwnd)
        self._sdr_white_level = self._sdr_white
        self._display_peak = query_display_peak(hwnd) if display else 0.0
        if display != self._display_hdr:
            self._display_hdr = display
            self.set_source_hdr(self._source_hdr)

    def shutdown(self):
        # Release the D3D11 renderer but stay RE-INITIALIZABLE. The framepack window is a
        # session singleton the player creates once and reuses (never recreated / never
        # nulled). Closing the detached window (X / Alt-F4 / app-exit closeEvent) fires
        # Framepacking3DWindow.closeEvent -> shutdown(); a later MultiView relaunch reuses
        # THIS same widget. Reset to None (the "not yet initialized" state) instead of the
        # sticky False "permanently unavailable" sentinel, so _ensure() lazily rebuilds the
        # renderer on the next delivered frame — and rebinds the swapchain to the CURRENT
        # winId, which Qt recreates when the window is closed and reshown. Leaving it False
        # made _ensure() early-return False forever -> every frame dropped -> a completely
        # WHITE native surface on replay. Idempotent: a 2nd shutdown finds _r None (or False)
        # and no-ops; on app exit the decoder is stopped before this runs, so no stray frame
        # re-triggers _ensure().
        self.reset_synth3d_lookahead("renderer shutdown")
        self._drain_present()
        self._deferred_calls = []
        if self._present_worker is not None:
            self._present_worker.stop()
        r = self._r
        self._r = None
        self._present_sync_proven = False
        self._renderer_failures = 0
        self._next_renderer_retry = 0.0
        # the instance rebuilt by _ensure() has received nothing yet (review
        # 2026-12-09: a picture format, a subtitle, the 2D->3D state were lost)
        self._forget_renderer_caches()
        if r and r is not False:
            try:
                r.shutdown()
            except Exception:
                pass
