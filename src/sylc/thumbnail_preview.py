"""A small scRGB video surface for the picture inside the Qt timeline tooltip."""
import logging
import os
import threading
import time

from PySide6.QtCore import Qt, QRectF, Signal, Slot
from PySide6.QtGui import QPainterPath, QRegion
from PySide6.QtWidgets import QWidget

from sylc.export_sdr import GRAPHICS_WHITE, PLANE_SCALE, hdr_brightness_gain

logger = logging.getLogger(__name__)


def preview_profile(owner, output, frame):
    """The tooltip can be on a different monitor from the projector."""
    from sylc.native_renderer.native_framepack_widget import (
        hdr_output, query_display_hdr, query_display_peak)
    if output is not None and output.screen() == owner.screen():
        if not hdr_output(output._display_hdr, True):
            return None
        display_peak, gain = output._hdr_args()
        return float(output.tone_peak_nits or frame.peak), display_peak, gain

    # No associated native output on this screen. Avoid querying Windows on
    # every mouse movement, and recheck after each hide or monitor change.
    screen = owner.screen()
    if owner._preview_screen != screen:
        hwnd = int(owner.winId())
        hdr, white = query_display_hdr(hwnd)
        peak = query_display_peak(hwnd) if hdr else 0.0
        owner._screen_light = hdr, white, peak
        owner._preview_screen = screen
    hdr, white, peak = owner._screen_light
    if not hdr_output(hdr, True):
        return None
    if not peak or os.environ.get('SYLC_HDR_DISPLAY_ADAPT') == '0':
        return frame.peak, 0.0, 1.0
    level = getattr(output, 'hdr_brightness', None)
    return frame.peak, peak, hdr_brightness_gain(level, white)


def _present(renderer, frame, profile):
    peak, display_peak, gain = profile
    renderer.set_uniforms(0, 0)
    renderer.set_color_params(frame.matrix, frame.transfer)
    renderer.set_tone_params(peak, GRAPHICS_WHITE)
    renderer.set_hdr_params(display_peak, gain)
    if not renderer.set_yuv_frame16(*frame.planes, None, None, None, PLANE_SCALE):
        raise RuntimeError(renderer.last_error())
    if not renderer.present(0):
        raise RuntimeError(renderer.last_error())


def _start_renderer(hwnd, size, initial, ready):
    """Warm the device and first draw off the GUI thread. No Qt window calls."""
    renderer = None
    try:
        import mvc_demuxer_cpp as native
        renderer = native.NativeRenderer()
        if not renderer.initialize(hwnd, *size, True) or not renderer.is_hdr():
            raise RuntimeError(renderer.last_error() or 'scRGB unavailable')
        _present(renderer, initial[0], initial[1])
        error = ''
    except Exception as exc:
        if renderer is not None:
            renderer.shutdown()
        renderer, error = None, str(exc)
    try:
        ready.emit(renderer, initial, error)
    except RuntimeError:
        # The player closed during device creation.
        if renderer is not None:
            renderer.shutdown()


class HdrThumbnailWindow(QWidget):
    """An owned, non-activating window above just the image, inside its border.

    The translucent Qt tooltip still owns the clock, outline and SDR fallback.
    This window owns a separate flip chain. It never takes the movie's device
    lock, modifies its overlays or presents on its clock.
    """
    _started = Signal(object, object, str)

    def __init__(self, owner):
        super().__init__(owner, Qt.Tool | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
                         | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        for flag in (Qt.WA_NativeWindow, Qt.WA_PaintOnScreen, Qt.WA_NoSystemBackground,
                     Qt.WA_OpaquePaintEvent, Qt.WA_ShowWithoutActivating,
                     Qt.WA_TransparentForMouseEvents):
            self.setAttribute(flag)
        self.setFixedSize(owner.THUMB_W - 2, owner.THUMB_H - 2)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 7, 7)
        self.setMask(QRegion(clip.toFillPolygon().toPolygon()))
        self._renderer = None
        self._last = None
        self._retry_at = 0.0
        self._starting = False
        self._started.connect(self._accept_renderer, Qt.QueuedConnection)

    def paintEngine(self):
        return None

    def release_renderer(self):
        self._last = None
        if self._renderer is not None:
            self._renderer.shutdown()
            self._renderer = None

    def hideEvent(self, event):
        self._last = None
        super().hideEvent(event)

    @Slot(object, object, str)
    def _accept_renderer(self, renderer, initial, error):
        # One device for the lifetime of the tooltip. Repeated device teardown
        # on a timer can be as expensive as the first draw during playback.
        self._starting = False
        if renderer is None:
            self._retry_at = time.monotonic() + 10.0
            logger.warning('[THUMB] using SDR conversion for this display (%s)', error)
            return
        self._renderer = renderer
        logger.info('[THUMB] %s', renderer.backend_info())
        owner = self.parentWidget()
        if owner is not None and owner.isVisible():
            # The user may already be hovering a different thumbnail or film.
            self._last = initial
            owner._sync_hdr()
            if not self.isVisible():
                self._last = None

    def display(self, pos, frame, profile):
        if time.monotonic() < self._retry_at:
            return
        self.move(pos)
        if self._starting:
            return
        try:
            dpr = self.devicePixelRatioF()
            desired = frame, profile, dpr
            if self._renderer is None:
                size = round(self.width() * dpr), round(self.height() * dpr)
                self._starting = True
                threading.Thread(target=_start_renderer, name='ThumbnailHDR', daemon=True,
                                 args=(int(self.winId()), size, desired, self._started)).start()
                return
            if desired != self._last:
                _present(self._renderer, frame, profile)
                self._last = desired
            if not self.isVisible():
                self.show()
                self.raise_()
        except Exception as exc:
            self._starting = False
            self.hide()
            self.release_renderer()
            self._retry_at = time.monotonic() + 10.0
            logger.warning('[THUMB] using SDR conversion for this display (%s)', exc)
