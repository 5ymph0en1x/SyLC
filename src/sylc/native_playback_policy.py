# -*- coding: utf-8 -*-
"""Pure scheduling and presentation policies for native video playback."""

import logging
import multiprocessing
import os
import sys


logger = logging.getLogger(__name__)


_EDGE264_WORKER_SATURATION = 6


def _physical_core_count():
    """Physical cores, or None when the platform will not report them.

    ``multiprocessing.cpu_count()`` counts SMT siblings. Decoding does not
    scale with siblings the way it scales with cores, and on a power-limited
    APU the sibling count overstates the usable budget by 2x -- which is why
    the worker policy below budgets in physical cores.
    """
    if sys.platform != 'win32':
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.GetLogicalProcessorInformationEx.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetLogicalProcessorInformationEx.restype = wintypes.BOOL

        relation_processor_core = 0
        length = wintypes.DWORD(0)
        # First call fails with ERROR_INSUFFICIENT_BUFFER and reports the size.
        kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core, None, ctypes.byref(length))
        if not length.value:
            return None
        buffer = (ctypes.c_ubyte * length.value)()
        if not kernel32.GetLogicalProcessorInformationEx(
                relation_processor_core, buffer, ctypes.byref(length)):
            return None

        # A sequence of variable-length records; one record per physical core.
        # Only the Size field (second DWORD) is needed to walk it.
        cores = 0
        offset = 0
        while offset + 8 <= length.value:
            size = int.from_bytes(bytes(buffer[offset + 4:offset + 8]), 'little')
            if size <= 0:
                break
            cores += 1
            offset += size
        return cores or None
    except Exception as exc:
        logger.debug("[CPU] Physical core probe failed: %s", exc)
        return None

def _recommended_edge264_threads():
    """Choose the automatic edge264 worker count for this machine.

    Budgets in physical cores, reserving capacity for GUI, audio, presentation
    and -- when 2D->3D is on -- the depth engine. ``SYLC_EDGE264_THREADS``
    remains the authoritative expert override inside MVCDecoderThread; this is
    the automatic default only.

    The previous policy was a step ladder that returned 4 for every machine
    with more than 8 logical CPUs. On the table above that costs 6 % of
    throughput and 44 % of p99 versus the saturation point -- and p99 is the
    figure Z2A_VALIDATION.md calls decisive. The Ryzen Z2 A result is
    deliberately preserved: 4 physical cores still yield 3 workers.
    """
    logical = max(1, int(multiprocessing.cpu_count() or 1))
    physical = _physical_core_count()
    if physical is None or physical < 1:
        # No reliable topology: assume SMT rather than over-committing a
        # small CPU, and never exceed the old ladder's answer.
        physical = max(1, logical // 2) if logical > 4 else logical

    # One core for GUI+audio on small parts, two once there is room -- the
    # presenter and the depth engine both need to run while decode does.
    reserve = 1 if physical <= 4 else 2
    # Floor of two so a dual-core still overlaps demux with decode.
    budget = max(2, physical - reserve)
    workers = max(1, min(_EDGE264_WORKER_SATURATION, budget))

    logger.info(
        "[CPU] edge264 workers=%d (physical=%d logical=%d reserve=%d)",
        workers, physical, logical, reserve)
    return workers

def _edge264_startup_timeout_ms(video_info):
    """Bound the black-screen window while preserving slower optical MVC startup."""
    info = video_info if isinstance(video_info, dict) else {}
    return 25000 if info.get('is_3d') else 12000

# An optical drive shared between the decoder and mpv has been measured at 1.3 MB/s:
# 42 s to open a disc. Past this, the source is given up even if it is still opening.
_SOURCE_OPENING_LIMIT_S = 120.0

def _startup_wait_ms(now, armed_at, opened_at, timeout_ms):
    """How much longer to wait for the first decoded picture, 0 to give up.

    The deadline judges the decoder, so it runs from the moment the source is open:
    a disc still being read is slow, not undecodable. (2026-12-08: a disc that took
    39 s to open was dropped to 2D at the moment it became ready.)
    """
    if opened_at is None:
        return 5000 if now - armed_at < _SOURCE_OPENING_LIMIT_S else 0
    return max(0, int(round(timeout_ms - (now - opened_at) * 1000.0)))

def _select_stereo_presentation_targets(embedded, framepacking_window, active,
                                        eye_windows=None, shutter_window=None,
                                        preview_covered=False):
    """Return ``[(widget, vsync), ...]`` for one decoded stereo frame.

    With `eye_windows` set (Dual Projector), the two eye outputs REPLACE the
    framepack window: they are the same picture cut in two, so presenting both
    would upload every frame twice for nothing. The left eye is the timing
    authority; the right eye and the main-window preview follow with interval 0,
    because two vsync-blocking swapchains on two projectors can halve the
    decoder cadence -- the same hazard the framepack/preview pair already
    documents.

    `shutter_window` (shutter glasses on a fast screen) likewise replaces them: its
    surface waits for nothing, the glasses' beat is the timing authority. The
    main-window preview is left out while that output covers it (`preview_covered`).
    """
    selected = []
    seen = set()

    def _visible(widget):
        try:
            return widget is not None and widget.isVisible()
        except Exception:
            return False

    def _add(widget, vsync):
        if widget is None or id(widget) in seen:
            return
        seen.add(id(widget))
        selected.append((widget, bool(vsync)))

    if shutter_window is not None:
        _add(getattr(shutter_window, 'display_widget', None), False)
        if not preview_covered and _visible(embedded):
            _add(embedded, False)
        return selected

    eye_widgets = []
    for window in (eye_windows or ()):
        widget = getattr(window, 'display_widget', None)
        if _visible(window) and widget is not None:
            eye_widgets.append(widget)

    if eye_widgets:
        for index, widget in enumerate(eye_widgets):
            _add(widget, index == 0)
        if _visible(embedded):
            _add(embedded, False)
        return selected

    fp_widget = (getattr(framepacking_window, 'display_widget', None)
                 if framepacking_window is not None else None)
    fp_visible = _visible(framepacking_window) and fp_widget is not None

    # Present the timing authority first. The main-window copy follows with
    # interval 0, so the second swapchain cannot halve the decoder cadence.
    if fp_visible:
        _add(fp_widget, True)
    if _visible(embedded):
        _add(embedded, not fp_visible)

    # During construction/visibility transitions, keep the active renderer warm.
    if not selected:
        _add(active, True)
    return selected


def _framepack_present_vsync(use_vsync, conversion_active, environ=None):
    """Does the 3D output's Present wait for the display refresh (interval 1)?

    It does not: the output presents with interval 0, for a real 3D source as
    for the 2D->3D conversion.

    Measured on an RTX 4090 driving a frame-packed projector (1920x2205,
    refresh 23.976 Hz, a mode Windows lists as "23 Hz"): a vsync-locked Present
    on that output is granted exactly 23.00 frames per second -- one refresh
    repeats its picture every 1.024 s, the beat between 23.000 and 23.976 Hz --
    whatever the GPU load and wherever in the refresh cycle Present is called.

    First seen with the conversion at work (2026-12-04), where it never
    stops. With a real 3D source (2026-12-07) it starts at the first
    interruption of the presentation -- a seek, a pause, the 3D output
    opening, 150 ms of a busy interface thread -- restarts in step with each
    new one, and does not stop: a playback nobody touches shows 23.976 frames
    per second, and after one seek the output falls one frame behind every
    second, which the late-frame rule turns into three frames skipped every
    three seconds. Where Windows or the driver takes that 23 from was not
    established (it would take an elevated presentation trace); Windows itself
    holds the mode at 23976/1000 Hz.

    Interval 0 is not subject to it -- same playback, same instant: 15 repeated
    refreshes in 16 s with interval 1, none with interval 0, none after a new
    stall -- and loses nothing: the swap chain is a flip-model one with a
    maximum frame latency of 1, so Present still waits when a frame is queued
    and never discards one (none in the swap chain's own statistics), and a
    flip-model Present cannot tear. Each frame simply reaches the next refresh
    it is ready for.

    The frame stays the timing authority for everything else (see
    _select_stereo_presentation_targets); only the Present interval changes.
    Two exact rollbacks, one per case: SYLC_FRAMEPACK_PRESENT_VSYNC=1 puts the
    real 3D sources back on the vsync-locked Present, SYLC_SYNTH3D_PRESENT_VSYNC=1
    the conversion.
    """
    if not use_vsync:
        return False
    env = os.environ if environ is None else environ
    if conversion_active:
        return env.get('SYLC_SYNTH3D_PRESENT_VSYNC', '0') == '1'
    return env.get('SYLC_FRAMEPACK_PRESENT_VSYNC', '0') == '1'


def _framepack_present_async(conversion_active, renderer_shared=False,
                             environ=None):
    """Is the 3D output's Present handed to a thread of its own?

    Only while the 2D->3D conversion runs, like the interval above.

    Measured on the same frame-packed projector: the swap chain allows one
    frame in flight, so Present returns when the picture before it reaches the
    screen -- at the next refresh. How long that is depends only on where in
    the refresh cycle the frame arrives, which is fixed for a whole playback
    (the film and the display run at the same rate) and different at each
    start: 1 to 37 ms of the 41.7 ms frame period, spent by the interface
    thread inside Present. Near the top of that range the frame slot no longer
    fits in its period and frames are lost, with or without a matte.

    The wait itself is what keeps the pictures in order, one per refresh; it
    is kept, on a thread that has nothing else to do (the widget's
    _PresentWorker). What reaches the screen, and when, does not change.

    Not while another consumer drives the same renderer from the interface
    thread right after the frame (`renderer_shared`: a cast session encoding
    from the 3D output's textures): it would only wait for that Present there.

    SYLC_SYNTH3D_PRESENT_ASYNC=0 is the exact rollback.
    """
    if not conversion_active or renderer_shared:
        return False
    env = os.environ if environ is None else environ
    return env.get('SYLC_SYNTH3D_PRESENT_ASYNC', '1') != '0'


__all__ = [
    '_EDGE264_WORKER_SATURATION', '_physical_core_count',
    '_recommended_edge264_threads', '_edge264_startup_timeout_ms',
    '_startup_wait_ms',
    '_select_stereo_presentation_targets', '_framepack_present_vsync',
    '_framepack_present_async',
]
