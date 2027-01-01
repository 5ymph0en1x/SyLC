"""Opt-in HDMI stereo. The player keeps its own D3D device and display mode."""
import logging
import os
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPointF, QPoint, QProcess, Qt, QTimer
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QMenu

from sylc.display_mode import Win32Display
from sylc.display_signal import log_desktop
from sylc.i18n import tr
from sylc.runtime_paths import locate_runtime_dir

log = logging.getLogger(__name__)


def picture_point(w, h, x, y):
    """Map a 1080p projector point back to the first slot of the preview."""
    scale = min(w / 1920, h / 2205)
    return QPointF((w - scale * 1920) / 2 + x * scale,
                   (h - scale * 2205) / 2 + y * scale)


def arguments(device, handle, backend, fps):
    if backend not in ('auto', 'nv9', 'nv11', 'dxgi') or not device or not handle:
        raise ValueError('invalid native stereo request')
    return ['--play', device, str(handle), backend,
            '24' if abs(float(fps or 0) - 24) < .01 else '23', str(os.getpid())]


class NativeHDMI(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.widget = window.display_widget
        self.process = self.renderer = None
        self.guard = QTimer(self, interval=200)
        self.guard.timeout.connect(self._guard)
        window.visibilityChanged.connect(self._visibility)
        QApplication.instance().aboutToQuit.connect(self.stop)

    @property
    def running(self):
        return self.process is not None

    def menu(self, pos):
        menu = QMenu(self.window)
        menu.addSection(tr('Native HDMI 3D (SDR, experimental)'))
        actions = {menu.addAction(label): value for value, label in (
            ('auto', tr('Automatic (Ctrl+Shift+F)')),
            ('nv9', tr('NVIDIA 3D Vision (Direct3D 9)')),
            ('nv11', tr('NVIDIA 3D Vision (Direct3D 11)')),
            ('dxgi', tr('Windows stereo (DXGI)')))}
        selected = menu.exec(pos)
        if selected in actions:
            self.start(actions[selected])
        menu.deleteLater()

    def _notify(self, text):
        log.info('[HDMI] %s', text)
        player = getattr(self.window._display_switch.trial, 'player', None)
        notify = getattr(player, 'show_3d_notification', None)
        if notify is not None:
            notify(text, success=False)
        self.window._show_output_in_title(getattr(self.widget, '_hdr', None))
        self.window.setWindowTitle(self.window.windowTitle() + ' — ' + text)

    def eligible(self):
        return (self.window.isVisible() and not self.window.isMinimized()
                and self.window._last_geometry_mode != 'glasses'
                and getattr(self.widget, 'current_stereo_mode', None) == 1
                and not getattr(self.widget, '_hdr', True))

    def start(self, backend='auto'):
        if self.running:
            return
        if not self.eligible() or self.window._display_switch.creating:
            self._notify(tr('Start a movie in the SDR Frame-Packed window first.'))
            return
        helper = Path(locate_runtime_dir()) / 'sylc_hdmi.exe'
        if not helper.is_file():
            self._notify(tr('Native HDMI module missing.'))
            return
        try:
            self.display = Win32Display()
            self.device = self.display.device_for_window(int(self.window.winId()))
            if not self.device:
                raise RuntimeError('no target display')
            # Never stack two mode owners. Keep the projector's name even if
            # leaving the previous mode moves the preview back to monitor 1.
            if self.window._is_fake_fullscreen:
                self.window.exit_fake_fullscreen()
            if (self.window._is_fake_fullscreen or self.window._display_switch.engaged
                    or not self.eligible() or not self.widget.settle_renderer()):
                raise RuntimeError('output not ready')
            renderer = self.widget._r
            handle = renderer.begin_hdmi() if renderer else 0
            if not handle:
                self._notify(tr('Start a movie in the SDR Frame-Packed window first.'))
                return
            self.renderer = renderer
            args = arguments(self.device, handle, backend, self.window._display_mode_fps())
            proc = QProcess(self)
            self.process = proc
            self.stopping = self.trial = self.mismatch = self.nvidia_refused = False
            proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            proc.readyReadStandardOutput.connect(self._read)
            proc.finished.connect(self._finished)
            proc.errorOccurred.connect(self._error)
            self.window._show_output_in_title(False)
            log.info('[HDMI] request %s on %s at %s Hz', backend, self.device, args[4])
            log_desktop(self.display, self.device, 'before-native')
            self.guard.start()
            self._launch(str(helper), args)
        except Exception:
            log.exception('[HDMI] startup failed')
            self._release()
            self._notify(tr('Native HDMI unavailable. See the player log.'))

    def _launch(self, helper, args):
        self.process.start(helper, args)

    def _read(self):
        proc = self.process
        while proc is not None and proc is self.process and proc.canReadLine():
            line = bytes(proc.readLine()).decode('utf-8', 'replace').strip()
            if line.startswith('INPUT '):
                if not self.stopping:
                    self._input(line)
                continue
            log.info('[HDMI] %s', line)
            if line == 'TRIAL':
                self.trial = True
                log_desktop(self.display, self.device, 'native-trial')
            elif 'NVAPI_STEREO_VERSION_MISMATCH' in line:
                self.mismatch = True
            elif line.startswith('STOP '):
                # We probe all adapters. An unrelated NVIDIA error must not
                # mask a lost screen, a DXGI refusal or a failed texture open.
                self.nvidia_refused = line == 'STOP NVIDIA stereo unavailable or disabled'
            elif line == 'SPACE' and not self.stopping:
                player = getattr(self.window._display_switch.trial, 'player', None)
                if player:
                    player.toggle_play()

    def _input(self, line):
        try:
            msg, x, y, down, delta = map(int, line.split()[1:])
        except ValueError:
            return
        w = self.widget
        pos = picture_point(w.width(), w.height(), x, y)
        screen = QPointF(w.mapToGlobal(pos.toPoint()))
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        buttons = left if down else none
        mods = Qt.KeyboardModifier.NoModifier
        if msg == 0x20A:
            event = QWheelEvent(pos, screen, QPoint(), QPoint(0, delta), buttons,
                                mods, Qt.ScrollPhase.NoScrollPhase, False)
        else:
            kind = {0x200: QEvent.Type.MouseMove, 0x201: QEvent.Type.MouseButtonPress,
                    0x202: QEvent.Type.MouseButtonRelease}.get(msg)
            if not kind:
                return
            event = QMouseEvent(kind, pos, screen, none if msg == 0x200 else left, buttons, mods)
        QApplication.sendEvent(w, event)

    def _guard(self):
        if (not self.eligible() or self.renderer is not getattr(self.widget, '_r', None)
                or self.window._is_fake_fullscreen):
            self.stop()

    def _visibility(self, visible):
        if not visible:
            self.stop()

    def stop(self):
        if self.running and not self.stopping:
            self.stopping = True
            self.process.write(b'q')
            QTimer.singleShot(4000, self.process, self.process.kill)

    def _release(self):
        self.guard.stop()
        proc, self.process = self.process, None
        if proc is not None:
            proc.deleteLater()
        renderer, self.renderer = self.renderer, None
        if renderer is not None:
            renderer.end_hdmi()

    def _error(self, error):
        if self.running and error == QProcess.ProcessError.FailedToStart:
            log.error('[HDMI] %s', self.process.errorString())
            self._finished(1)

    def _finished(self, code, status=None):
        if not self.running:
            return
        self._read()
        self._release()
        log.info('[HDMI] closed code=%s status=%s', code, status)
        log_desktop(self.display, self.device, 'after-native')
        if code and not self.stopping:
            if self.mismatch and self.nvidia_refused and not self.trial:
                self._notify(tr('NVIDIA stereo driver mismatch. See the player log.'))
            else:
                self._notify(tr('Native HDMI unavailable. See the player log.'))
