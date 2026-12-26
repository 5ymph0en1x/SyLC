"""First-use confirmation for an automatically borrowed frame-packed mode."""
import logging
import math
import time

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout)

from sylc.display_signal import inspect_signal
from sylc.i18n import tr

logger = logging.getLogger(__name__)


class FramePackTrial(QObject):
    """Keep the prompt on the projector, duplicated at zero disparity.

    The native renderer owns its HWND. Small owned tool windows work even
    before the first video frame and leave the D3D swapchain alone.
    """
    seconds = 25
    timedOut = Signal(object)

    def __init__(self, window, switch):
        super().__init__(window)
        self.window = window
        self.switch = switch
        self.settings = {}
        self.save = None
        self.token = None
        self.panels = []
        self.clock = QTimer(self)
        self.clock.setInterval(200)
        self.clock.timeout.connect(self._tick)
        self.timedOut.connect(self._timeout, Qt.ConnectionType.QueuedConnection)

    def begin(self, token, deadline, display, device, wanted, selected):
        self.token, self.deadline = token, deadline
        self.key = None
        # Allow Windows to publish the new target. Retry a transient read
        # once, and never let a delayed probe affect a later fullscreen.
        args = display, device, wanted, selected
        QTimer.singleShot(750, self, lambda: self._probe(token, args))

    def _confirmed(self):
        keys = self.settings.get('frame_packing_confirmed', [])
        return [k for k in keys if isinstance(k, str) and len(k) == 64] if isinstance(keys, list) else []

    def _probe(self, token, args, retry=True):
        if token is not self.token or time.monotonic() >= self.deadline:
            return
        verdict, key = inspect_signal(*args)
        if token is not self.token or time.monotonic() >= self.deadline:
            return
        if verdict != 'match' and retry:
            QTimer.singleShot(1250, self, lambda: self._probe(token, args, False))
            return
        self.key = key
        if key and key in self._confirmed():
            self._keep(token, remembered=True)
            return
        logger.info("[DISPLAY] Waiting for visible 3D confirmation (signal=%s)", verdict)
        for centre in (540, 1125 + 540):
            self._make_panel(centre, verdict, token)
        QApplication.instance().installEventFilter(self)
        self._tick()
        self.clock.start()

    def _make_panel(self, centre, verdict, token):
        panel = QFrame(self.window, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        panel.setAttribute(Qt.WA_ShowWithoutActivating)
        panel.setObjectName('confirm3d')
        panel.setStyleSheet("""
            QFrame#confirm3d { background: #232731; border: 1px solid #21bcea; }
            QLabel { color: white; font-size: 15px; background: transparent; }
            QPushButton { color: white; background: #3a4150; border-radius: 5px;
                          padding: 9px 15px; font-size: 14px; }
            QPushButton#keep { background: #006997; }
            QPushButton:hover { background: #106e91; }
        """)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 14, 18, 14)
        question = QLabel(tr("Can you see a stable 3D picture?"))
        question.setStyleSheet("font-weight: bold; font-size: 18px;")
        layout.addWidget(question)
        if verdict != 'match':
            warning = (tr("The reported signal differs from the 3D timing.")
                       if verdict == 'mismatch' else tr("Windows could not verify the 3D signal."))
            layout.addWidget(QLabel(warning))
        countdown = QLabel()
        layout.addWidget(countdown)
        buttons = QHBoxLayout()
        restore = QPushButton(tr("Restore desktop   Esc"))
        restore.clicked.connect(lambda: self._reject(token))
        keep = QPushButton(tr("Keep 3D   Enter"))
        keep.setObjectName('keep')
        keep.clicked.connect(lambda: self._keep(token))
        buttons.addWidget(restore)
        buttons.addWidget(keep)
        layout.addLayout(buttons)
        self.panels.append((centre, panel, countdown))

    def _tick(self):
        remaining = math.ceil(self.deadline - time.monotonic())
        if remaining <= 0:
            return  # the switch owns the actual timeout
        w = self.window
        for centre, panel, label in self.panels:
            label.setText(tr("Returning to the desktop in {remaining} s", remaining=remaining))
            panel.adjustSize()
            point = QPoint((w.width() - panel.width()) // 2,
                           round(w.height() * centre / 2205) - panel.height() // 2)
            panel.move(w.mapToGlobal(point))
            panel.setVisible(w.isVisible() and not w.isMinimized())

    def eventFilter(self, obj, event):
        if self.panels and event.type() in (QEvent.ShortcutOverride, QEvent.KeyPress):
            key = event.key()
            if (key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape)
                    and not event.modifiers() and self.window.isVisible()
                    and not self.window.isMinimized()
                    and QApplication.activeWindow() in (self.window, getattr(self, 'player', None))):
                event.accept()
                if event.type() == QEvent.KeyPress and not event.isAutoRepeat():
                    if key == Qt.Key_Escape:
                        self._reject(self.token)
                    else:
                        self._keep(self.token)
                return True
        return False

    def _keep(self, token, remembered=False):
        if token is not self.token or not self.switch.confirm(token):
            return
        key = self.key
        self.dismiss()
        logger.info("[DISPLAY] Frame packing kept (%s)",
                    'previously confirmed signal' if remembered else 'viewer confirmed')
        if key and not remembered:
            self.settings['frame_packing_confirmed'] = (self._confirmed() + [key])[-16:]
            if self.save:
                self.save()

    def _reject(self, token):
        if token is self.token:
            logger.info("[DISPLAY] Viewer requested desktop restore")
            self.window.exit_fake_fullscreen()

    def _timeout(self, token):
        if token is self.token:
            self.window.exit_fake_fullscreen()

    def dismiss(self):
        self.token = None
        self.clock.stop()
        QApplication.instance().removeEventFilter(self)
        for _, panel, _ in self.panels:
            panel.hide()
            panel.deleteLater()
        self.panels.clear()
