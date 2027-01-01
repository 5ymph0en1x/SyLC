"""Opt-in preparation of the Leap for the Ctrl-only shutter output."""
import hashlib
import logging
from pathlib import Path
import re
import subprocess
import tempfile

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QLabel,
                               QProgressBar, QStyleFactory, QVBoxLayout, QWidget)

from sylc.i18n import tr
from sylc.runtime_paths import locate_runtime_dir
from sylc.shutter_policy import leap_program

log = logging.getLogger(__name__)
AUTO = 'shutter_leap_auto'
LOADER = 'dd49f30aa34a68f1c3915fbd9148f62fd5d6581ba412984438561fd62e8c1cf8'
EMITTER = '1e1c7224746fbb6b52ac81df7fcf4736b5b199d6333952dc2264c9ef0939c906'
# Also keep the author's earlier libre RAM emitter working.
EARLIER = '068edfcd193d01f0a600496d6f60cf7f99eb7ff899fa2ce4efa118a7cc726504'
KEY = re.compile(r'[0-9a-f]{16}:' + LOADER)
STOCK = ('stock new', 'stock accepted', 'stock failed')


def decode_state(code, line):
    if code == 0:
        state, _, key = line.rpartition(' ')
        if state in STOCK and KEY.fullmatch(key):
            return state, key
        if line in ('ready', 'emitting', 'absent', 'several', 'stock blocked',
                    'stock unsupported', 'busy'):
            return line, ''
    return 'unknown', ''


def emitter_ok(path):
    try:
        p = Path(path)
        return p.stat().st_size in (12912, 12944) and hashlib.sha256(
            p.read_bytes()).hexdigest() in (EMITTER, EARLIER)
    except OSError:
        return False


def start_tool(args, output):
    # A regular file rather than a pipe: if the player exits, the writer
    # can still finish. Never terminate it or impose a parent-side timeout.
    helper = Path(locate_runtime_dir()).resolve() / 'sylc_leap.exe'
    return subprocess.Popen([str(helper), *args], cwd=helper.parent,
                            stdin=subprocess.DEVNULL, stdout=output,
                            stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)


class Consent(QDialog):
    def __init__(self, parent):
        super().__init__(parent, Qt.Dialog | Qt.WindowStaysOnTopHint)
        self.setWindowTitle(tr("Prepare Leap Motion…"))
        self.setWindowModality(Qt.ApplicationModal)
        self.setMinimumWidth(495)
        self.setStyleSheet("""
            QDialog {background:#20242c; color:#f3f5fa;}
            QLabel, QCheckBox {color:#eef2f8; font:10pt 'Segoe UI';}
            QLabel#heading {font:600 14pt 'Segoe UI';}
            QLabel#risk {color:#ffcb86; background:#393028; padding:10px;}
            QCheckBox::indicator:unchecked {border:1px solid #97a8b8; border-radius:3px; background:#151b23;}
            QCheckBox::indicator:unchecked:hover {border-color:#1ac1ef;}
            QPushButton {padding:7px 15px; border-radius:5px; background:#3a424e; color:white;}
            QPushButton#prepare:enabled {background:#007ba4;}
            QPushButton:enabled:hover {background:#006c96;}
            QPushButton:disabled {color:#98a0a9;}
            QProgressBar {background:#343e4a; border:none; height:5px;}
            QProgressBar::chunk {background:#1ac1ef;}
        """)
        box = QVBoxLayout(self)
        box.setContentsMargins(23, 21, 23, 19)
        box.setSpacing(12)

        def label(text, name=''):
            item = QLabel(text)
            item.setObjectName(name)
            item.setWordWrap(True)
            item.setMinimumWidth(458)
            box.addWidget(item)
            return item

        self.heading = label(tr("Prepare this Leap Motion for shutter glasses"), 'heading')
        self.details = label(tr(
            "Tested on one 2013 Leap Motion Controller with firmware 1.7.0. "
            "The manufacturer does not endorse this use. SyLC backs up the factory registers on this PC. "
            "A 9 KB loader permanently erases and replaces the contents of the spare slot. "
            "The active factory firmware stays intact. The infrared emitter runs in RAM."))
        self.risk = label(tr(
            "Do not unplug the Leap or shut down the PC during preparation. "
            "If the loader fails at startup, the device may stop booting and require physical repair with an SPI clip."), 'risk')
        self._heading_text, self._risk_text = self.heading.text(), self.risk.text()
        self.failed = label(tr("The previous preparation did not finish. Automatic preparation is suspended."))
        self.agree = QCheckBox(tr("I understand the risk and accept it for this device."))
        self.auto = QCheckBox(tr("Automatically prepare this Leap Motion when needed"))
        self.explain = label(tr(
            "After a loss of USB power the Leap starts on its factory firmware. "
            "This option repeats the write only for this device and loader when you use Shutter glasses."))
        box.insertWidget(box.indexOf(self.explain), self.agree)
        box.insertWidget(box.indexOf(self.explain), self.auto)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        box.addWidget(self.bar)
        self.bar.hide()
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.go = self.buttons.addButton(tr("Prepare"), QDialogButtonBox.AcceptRole)
        self.go.setObjectName('prepare')
        self.go.setEnabled(False)
        self.go.setAutoDefault(False)
        self.buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        self.agree.toggled.connect(self.go.setEnabled)
        self.buttons.rejected.connect(self.reject)
        box.addWidget(self.buttons)
        self.locked = False
        # Do not keep native Windows theme handles for this overlay across
        # USB re-enumeration. Scope the Qt-painted style to this dialog.
        self._style = QStyleFactory.create('Fusion')
        if self._style is not None:
            self._style.setParent(self)
            for widget in [self, *self.findChildren(QWidget)]:
                widget.setStyle(self._style)

    def reset(self, failed, automatic):
        self.locked = False
        self.agree.setChecked(False)
        self.auto.setChecked(False)
        self.go.setEnabled(False)
        self.buttons.button(QDialogButtonBox.Cancel).setFocus()
        self.heading.setText(self._heading_text)
        self.risk.setText(self._risk_text)
        for item in (self.agree, self.auto, self.buttons, self.explain, self.details):
            item.show()
        self.failed.setVisible(failed)
        self.bar.hide()
        if automatic:
            self.progress()

    def progress(self):
        center = self.geometry().center()
        self.locked = True
        self.heading.setText(tr("Preparing Leap Motion…"))
        self.risk.setText(tr("Keep the Leap connected and the PC on until preparation finishes."))
        for item in (self.agree, self.auto, self.buttons, self.explain, self.failed, self.details):
            item.hide()
        self.bar.show()
        self.adjustSize()
        self.move(center - self.rect().center())

    def reject(self):
        if not self.locked:
            super().reject()

    def closeEvent(self, event):
        if self.locked:
            event.ignore()
        else:
            super().closeEvent(event)


class LeapPreparation(QObject):
    def __init__(self, player):
        super().__init__(player)
        self.player = player
        self.timer = QTimer(self, interval=125)
        self.timer.timeout.connect(self.poll)
        self.return_timer = QTimer(self, singleShot=True, interval=0)
        self.return_timer.timeout.connect(self._return_to_film)
        self.process = self.dialog = self.session = self._consent = None
        self.writing = self.seen = self.resume = False
        self.finishing = False
        self.blocked = set()
        self.key = ''

    @property
    def settings(self):
        return self.player._app_settings

    def sync_actions(self):
        menu = self.player.controls_overlay
        menu.leap_disable_action.setVisible(bool(self.player.shutter_window and self.settings.get(AUTO)))
        menu.leap_prepare_action.setEnabled(self.process is None and self.dialog is None and not self.finishing)

    def disable(self):
        if self.settings.pop(AUTO, None) is not None:
            self.player._save_app_settings()
        self.sync_actions()

    def observe(self, state):
        if state in ('absent', 'beating') and not self.process and not self.dialog:
            self.seen = False
        if state == 'unprepared' and not self.seen:
            self.request(manual=False)

    def request(self, manual=True):
        if self.process or self.dialog or self.finishing or not self.player.shutter_window:
            return
        self.session = self.player.shutter_window
        self.media = getattr(self.player, '_media_session_id', None)
        self.seen = True
        self.manual = manual
        self._start(['state'])

    def current(self):
        return (self.session is not None and self.session is self.player.shutter_window
                and self.media == getattr(self.player, '_media_session_id', None)
                and not getattr(self.player, '_app_closing', False))

    def leave(self):
        self.session = None
        self.seen = self.resume = False
        if not self.writing and self.dialog:
            self.dialog.reject()

    def raise_progress(self):
        if self.dialog:
            self.dialog.raise_()
            self.dialog.activateWindow()

    def _start(self, args):
        try:
            self.output = tempfile.TemporaryFile()
            self.process = start_tool(args, self.output)
        except OSError:
            if getattr(self, 'output', None):
                self.output.close()
            self._finish(tr("Leap Motion preparation tool unavailable. Check the runtime folder."))
            return
        self.timer.start()
        self.sync_actions()

    def poll(self):
        if self.process is None:
            return
        code = self.process.poll()
        if code is None:
            return
        self.timer.stop()
        self.process = None
        with self.output as out:
            out.seek(0)
            lines = out.read().decode('utf-8', 'replace').strip().splitlines()
        last = lines[-1] if lines else ''
        if self.writing:
            ok = code == 0 and (last == 'ready' or last.startswith('ready: '))
            log.info('[SHUTTER] Leap preparation exit=%d, ready=%s', code, ok)
            if ok:
                self.blocked.discard(self.key)
                if self.remember and self.current():
                    self.settings[AUTO] = self.key
                    self.player._save_app_settings()
                self._finish(tr("Leap Motion prepared. Waiting for the glasses to sync."), True)
            else:
                self.blocked.add(self.key)
                if self.settings.get(AUTO) == self.key:
                    self.disable()
                self._finish(tr("Preparation failed or was refused. Check the Leap Motion report before trying again."))
            return
        if not self.current() or not self.player._shutter_in_sight():
            self.seen = False
            self.sync_actions()
            return
        state, self.key = decode_state(code, last)
        if state not in STOCK:
            messages = {
                'absent': tr("Connect a Leap Motion Controller first."),
                'several': tr("Connect just one Leap Motion Controller."),
                'stock blocked': tr("Close the Leap Motion software and try again."),
                'stock unsupported': tr("Only a 2013 Leap Motion Controller with firmware 1.7.0 is supported."),
                'busy': tr("Another program is preparing the Leap Motion."),
                'ready': tr("Leap Motion is already prepared."),
                'emitting': tr("The glasses emitter is already running."),
            }
            self._finish(messages.get(state, tr("Could not verify the Leap Motion.")),
                         state in ('ready', 'emitting'))
            return
        if not self._emitter_ok():
            self._finish(tr("Check the glasses emitter file before preparing the Leap Motion."))
            return
        automatic = (not self.manual and state == 'stock accepted' and
                     self.key not in self.blocked and self.settings.get(AUTO) == self.key)
        if state == 'stock failed' and self.settings.get(AUTO) == self.key:
            self.disable()
        self.resume = bool(self.player.is_playing)
        if self.resume:
            self.player.toggle_play()
        elif hasattr(self.player, '_mark_activity'):
            self.player._mark_activity()
        # A failed renderer may destroy the output before USB work finishes.
        # Keep the warning alive on the player, centered on the output screen.
        if self._consent is None:
            self._consent = Consent(self.player)
            self._consent.rejected.connect(self._cancel)
            self._consent.go.clicked.connect(self._accepted)
        self.dialog = self._consent
        self.dialog.reset(state == 'stock failed', automatic)
        self.dialog.adjustSize()
        self.dialog.move(self.session.frameGeometry().center() - self.dialog.rect().center())
        self.dialog.show()
        self.raise_progress()
        self.sync_actions()
        if automatic:
            self._prepare(False, True)

    def _emitter_ok(self):
        return emitter_ok(leap_program(self.settings))

    def _accepted(self):
        if self.dialog and self.dialog.agree.isChecked() and not self.writing:
            self._prepare(True, self.dialog.auto.isChecked())

    def _prepare(self, manual, remember):
        if not self.current() or not self.player._shutter_in_sight() or not self._emitter_ok():
            self._finish(tr("The setup changed. Check the Leap Motion and try again."))
            return
        if not manual and (self.settings.get(AUTO) != self.key or self.key in self.blocked):
            self._cancel()
            return
        if manual and not remember and self.settings.get(AUTO) == self.key:
            self.disable()
        self.remember = remember
        self.writing = True
        if not self.dialog.locked:
            self.dialog.progress()
        self._start(['prepare', self.key] + (['--accept'] if manual else []))

    def _cancel(self):
        if not self.writing:
            self._finish(tr("Preparation cancelled. Playing in 2D."))

    def _finish(self, message, success=False):
        self.writing = False
        self.result = (message, success)
        if self.dialog:
            self.finishing = True
            dialog, self.dialog = self.dialog, None
            dialog.locked = False
            dialog.hide()
            # One window for the player's lifetime. Deleting the modal QWidget
            # on resume crashed Qt6Gui in QWindowsThemeCache::clearThemeCache.
            # Finish the modal transition before touching the HUD or transport.
            # Keep the output and media checks until the queued callback runs.
            self.return_timer.start()
            return
        self._return_to_film()

    def _return_to_film(self):
        message, success = self.result
        self.finishing = False
        self.sync_actions()
        if self.current():
            if self.resume and self.player.shutter_window.isVisible():
                self.player.shutter_window.activateWindow()
            if self.resume and not self.player.is_playing:
                self.player.toggle_play()
            self.player._shutter_say(message, success=success)
        self.resume = False
