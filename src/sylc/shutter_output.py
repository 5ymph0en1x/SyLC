# -*- coding: utf-8 -*-
"""The surface and the window of the "Shutter glasses" output (rules: shutter_policy).

`ShutterWidget` is the player's ordinary display widget with another way to the screen:
the native renderer gives each picture's two eyes to a presenter of its own, which shows
them in turn 360 times a second. Uploads, subtitles, controls, colours and picture format
are the same code as everywhere else.

`ShutterOutputWindow` covers the fast screen for as long as it exists: the timing is worked
out row by row over the whole height of the screen, so there is no such thing as this
output in a window.
"""

import ctypes
import ctypes.wintypes
import logging

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import QLabel

from sylc import shutter_policy as policy
from sylc.framepacking_window_d3d11 import _BorderlessOutputWindow, apply_borderless_dwm
from sylc.i18n import tr
from sylc.native_renderer import native_framepack_widget as native_widget
from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

logger = logging.getLogger(__name__)


class ShutterWidget(NativeFramepackWidget):
    """One film on the fast screen, through shutter glasses."""

    def __init__(self, parent=None, sdr_white=None):
        # Before the base class, which already asks _wants_hdr through nothing but its own
        # functions: these are only read once a renderer is made.
        self._screen = None
        self._beat = (6, 1)
        self._fps = 0.0
        self._by_opening = False        # a picture of the film may begin with either eye
        self._picture_ms = 0.0
        self._calibration = policy.Calibration.default()
        self._leap_program = ""
        self._use_leap = True
        # In how many ms the sound of the picture being delivered is heard; None: show it
        # at once. Set by the player right before each delivery, used once.
        self.due_in_ms = None
        self._aside = False             # suspend(): nothing may be drawn, whoever asks
        self._paused_by_player = False
        self.broken = None              # why the output stopped; it does not start again alone
        self._hdr_refused = False       # the screen or the module would not have HDR pictures
        self._bright = False            # an SDR film given back the light the lenses take
        super().__init__(parent, sdr_white)
        self.set_stereo_mode(policy.MODE)

    # ------------------------------------------------------------ what it is for
    def configure(self, screen, fps, calibration, allowed, leap_program, use_leap=True, calm=True):
        """The screen it covers and the film it shows. A film that asks for another beat
        has the output rebuilt: the glasses then catch the new one in about two seconds.
        `calm`: glasses that beat as fast as the film allows, for less flicker."""
        openings = policy.by_openings(calm)
        beat = policy.beat_for(fps, screen.hz, allowed, openings)
        by_opening = openings and policy.openings_of(fps, screen.hz * beat[1] / beat[0]) % 2 == 1
        length = policy.picture_ms(fps)
        changed = (screen != self._screen or beat != self._beat or by_opening != self._by_opening or leap_program != self._leap_program
                   or abs(length - self._picture_ms) > 1e-6 or use_leap != self._use_leap)
        self.broken = None
        self._screen, self._beat, self._picture_ms = screen, beat, length
        self._fps, self._by_opening = fps, by_opening
        self._leap_program, self._use_leap = str(leap_program), bool(use_leap)
        self.apply_calibration(calibration)
        if changed and self._r:
            logger.info("[SHUTTER] another film or another screen: the output is opened again")
            self.shutdown()
        return changed

    @property
    def beat(self):
        return self._beat

    @property
    def by_opening(self):
        return self._by_opening

    def sound_pace(self, stats):
        """The pace the sound should have for no picture ever to last longer than the others;
        None when there is none (shutter_policy.pace_for)."""
        if not (stats.get('on_grid') and policy.pace_allowed()):
            return None
        return policy.pace_for(self._fps, self._beat, stats.get('screen_hz', 0.0), stats.get('away_ms', 0.0))

    @property
    def _lit(self):
        return policy.lit_for(self._beat, self._calibration.lit)

    # The base class asks this before every drawing it does by itself (controls refreshed
    # while paused, picture format, HDR brightness).
    @property
    def _rendering_paused(self):
        return self._aside or self._paused_by_player

    @_rendering_paused.setter
    def _rendering_paused(self, paused):
        self._paused_by_player = bool(paused)

    # Elsewhere a failed renderer is made again a moment later. Here that would hide from
    # the viewer, under a black screen, an output that keeps failing: it says why and stops.
    def _invalidate_renderer(self, operation, exception=None, renderer=None):
        failed = renderer if renderer is not None else self._r
        why = str(exception) if exception is not None else ""
        if not why and failed:
            try:
                why = str(failed.last_error())
            except Exception:
                pass
        super()._invalidate_renderer(operation, exception, renderer)
        self.broken = f"{operation}: {why}" if why else operation
        return False

    def _ensure(self):
        return False if self.broken else super()._ensure()

    def apply_calibration(self, calibration):
        self._calibration = calibration
        if self._r:
            self._r.set_shutter(calibration.offset_ms, self._lit, calibration.scan, calibration.swap_eyes)

    # ----------------------------------------------- another way to the screen
    def _open_chain(self, renderer, width, height):
        if self._screen is None or not hasattr(renderer, 'initialize_shutter'):
            logger.error("[SHUTTER] no screen, or a native module without this output")
            return False
        c = self._calibration
        plan = (int(self.winId()), int(self._screen.rect[2]), int(self._screen.rect[3]), self._screen.device,
                float(self._screen.hz), self._beat[0], self._beat[1], self._picture_ms,
                c.offset_ms, self._lit, c.scan, c.swap_eyes, self._leap_program, self._use_leap)
        more = {'by_opening': True} if self._by_opening else {}
        if self._hdr:
            try:
                if renderer.initialize_shutter(*plan, hdr=True, **more):
                    if not self._source_hdr:
                        logger.info("[SHUTTER] SDR film brightened x%.2f: white at %.0f cd/m2",
                                    self._gain(), 80.0 * self._uniform_white())
                    return True
                why = renderer.last_error()
            except TypeError:
                why = "a native module that knows SDR only"
            # The film is worth more than its HDR: the same output, with the film converted
            # as for an SDR screen.
            logger.warning("[SHUTTER] no HDR here (%s): the film is shown in SDR", why)
            self._hdr_refused = True
            self.set_source_hdr(self._source_hdr)
        return renderer.initialize_shutter(*plan, **more)

    def _wants_hdr(self, display_hdr, source_hdr):
        """An HDR film on an HDR desktop, like every output of the player; and an SDR film
        that is brightened, for which only the HDR chain goes above the desktop's white."""
        return bool((source_hdr or (self._bright and self._gain() > 1.1)) and not self._hdr_refused
                    and policy.hdr_allowed() and super()._wants_hdr(display_hdr, True))

    # ------------------------------------------------ the light the lenses take
    def _gain(self):
        return policy.light_given_back(self._beat, self._lit, self._sdr_white,
                                       self._display_peak if self._display_hdr else 0.0)

    @property
    def can_brighten(self):
        """Has this screen something to brighten an SDR film with?"""
        return bool(self._gain() > 1.1 and not self._hdr_refused and policy.hdr_allowed()
                    and super()._wants_hdr(self._display_hdr, True))

    def set_bright(self, bright):
        """True when the picture must be given again to show it."""
        before = self._hdr
        self._bright = bool(bright)
        self.set_source_hdr(self._source_hdr)
        return self._hdr != before

    def _uniform_white(self):
        """White of a picture in the SDR code. A film takes the desktop's white and the
        light given back; its tones keep their places under it."""
        white = super()._uniform_white()
        return white * self._gain() if self._hdr and not self._source_hdr else white

    # Decided by the chain and the film at each picture, not when the renderer is made: an
    # HDR film and a brightened SDR one follow each other in the same renderer. 2.2 is the
    # SDR code as screens show it.
    @property
    def _gamma(self):
        if not self._hdr:
            return 0.0
        return 2.4 if self._source_hdr else 2.2

    @_gamma.setter
    def _gamma(self, _value):
        pass

    def follow_display(self):
        """Windows' HDR may be switched, or its SDR white moved, under the output. True when
        the picture must be given again to be right: in another chain, or, in HDR, with
        another brightness."""
        if native_widget.query_display_hdr(int(self.winId())) == (self._display_hdr, self._sdr_white):
            return False
        before = self._hdr
        self._hdr_refused = False       # what was refused was refused as the screen was
        self.refresh_sdr_white_level()
        self.set_source_hdr(self._source_hdr)
        return bool(before or self._hdr)

    def _before_present(self):
        due, self.due_in_ms = self.due_in_ms, None
        if due is not None and self.video_time_ms is not None and self.video_time_ms >= 0.0:
            self._r.set_shutter_due(float(self.video_time_ms), float(due))

    # ------------------------------------------------------------------ control
    def forget_pairs(self):
        """A seek: what waits for its turn belongs to the moment that was left."""
        self.due_in_ms = None
        if self._r:
            self._r.shutter_forget()

    def suspend(self):
        """Nothing is shown and the glasses are let go, until show_again()."""
        self._aside = True
        if self._r:
            self._r.shutter_suspend()

    def show_again(self):
        """The last picture, once more: after suspend(), or with another calibration."""
        self._aside = False
        if self._r and self.has_video:
            return bool(self._r.present(0))
        return False

    def stats(self):
        """How it goes (native shutter_stats), {} before the first picture."""
        if self.broken:
            return {'failed': True, 'failure': self.broken}
        if not self._r:
            return {}
        try:
            return dict(self._r.shutter_stats())
        except Exception as exc:
            logger.debug("[SHUTTER] stats: %s", exc)
            return {}


class ShutterNotice(QLabel):
    """A few words over a screen, for some seconds. The player has no other place for them
    that shows on top of a picture covering the screen; both eyes see it, flat."""

    SECONDS = 6.0

    def __init__(self):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus
                         | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setStyleSheet("background-color: #14161c; color: #eef1f8; padding: 14px 26px;"
                           " font-family: 'Segoe UI'; font-size: 17px;")
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def tell(self, text, rect):
        """`rect`: (x, y, width, height) of the screen or window it is about, in pixels."""
        self.setText(text)
        self.adjustSize()
        self.show()
        try:
            own = ctypes.wintypes.RECT()
            hwnd = ctypes.c_void_p(int(self.winId()))
            ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(own))
            x, y, w, h = rect
            HWND_TOPMOST, SWP_NOSIZE, SWP_NOACTIVATE = -1, 0x0001, 0x0010
            ctypes.windll.user32.SetWindowPos(
                hwnd, ctypes.c_void_p(HWND_TOPMOST), int(x + (w - (own.right - own.left)) // 2),
                int(y + h * 0.08), 0, 0, SWP_NOSIZE | SWP_NOACTIVATE)
        except Exception as exc:
            logger.debug("[SHUTTER] notice: %s", exc)
        self._timer.start(int(self.SECONDS * 1000))


class ShutterOutputWindow(_BorderlessOutputWindow):
    """Covers the fast screen, above everything, for as long as it is shown."""

    leave_requested = Signal()      # F, Escape, or closed by Windows
    key_unused = Signal(object)     # any other key: the player's
    covered = Signal()              # another window of the same screen came in front
    uncovered = Signal()            # back in front

    def __init__(self, screen, parent=None, display_widget=None):
        super().__init__(parent)
        self.screen_in_use = screen
        self._row_short = False
        self.setWindowTitle(tr("SyLC — Shutter glasses"))
        self.setStyleSheet("background-color: black;")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.display_widget = display_widget if display_widget is not None else ShutterWidget(self)
        self.setCentralWidget(self.display_widget)

    def cover(self):
        """Over the whole screen, in physical pixels; one row short when the screen's
        refresh rate has begun to vary under it (Windows then composes the picture, and
        the screen keeps its own pace)."""
        x, y, w, h = (int(v) for v in self.screen_in_use.rect)
        try:
            hwnd = int(self.winId())
            HWND_TOPMOST, SWP_NOACTIVATE, SWP_FRAMECHANGED = -1, 0x0010, 0x0020
            ctypes.windll.user32.SetWindowPos(
                ctypes.c_void_p(hwnd), ctypes.c_void_p(HWND_TOPMOST), x, y, w, h - int(self._row_short),
                SWP_FRAMECHANGED | SWP_NOACTIVATE)
            apply_borderless_dwm(hwnd, True)
        except Exception as exc:
            logger.error("[SHUTTER] could not cover the screen: %s", exc)

    def set_row_short(self, short):
        if bool(short) != self._row_short:
            self._row_short = bool(short)
            logger.info("[SHUTTER] variable refresh rate under the output: the window is %s",
                        "one row short" if short else "whole again")
            self.cover()

    def open_on_screen(self):
        self.show()
        self.cover()
        self.raise_()
        self.activateWindow()

    # The base class's fullscreen toggle has no meaning here: this window is the screen.
    def toggle_fullscreen(self):
        self.leave_requested.emit()

    calibrating = False             # every key is then the calibration's

    def keyPressEvent(self, event):
        if self.calibrating:
            event.accept()
            self.key_unused.emit(event)
            return
        hook = type(self).key_hook
        if hook is not None and hook(event):
            event.accept()
        elif event.key() in (Qt.Key.Key_F, Qt.Key.Key_Escape):
            event.accept()
            self.leave_requested.emit()
        else:
            self.key_unused.emit(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange:
            (self.uncovered if self.isActiveWindow() else self.covered).emit()

    def closeEvent(self, event):
        if event.spontaneous():
            # Alt+F4: the viewer leaves the output, the player decides what follows.
            event.ignore()
            self.leave_requested.emit()
            return
        try:
            self.display_widget.shutdown()
        except Exception:
            logger.exception("[SHUTTER] the renderer did not close")
        super().closeEvent(event)


__all__ = ['ShutterNotice', 'ShutterOutputWindow', 'ShutterWidget']
