"""Drive the real Qt consent flow with a fake process. No USB operations."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QWidget

from sylc import leap_preparation as leap
from sylc.window_presentation_mixin import WindowPresentationMixin


KEY = 'a' * 16 + ':' + leap.LOADER
OTHER = 'b' * 16 + ':' + leap.LOADER
IMAGE = Path(__file__).resolve().parents[1] / 'mvc_realtime_demuxer/shutter/leap/emitter.img'


class Player(QWidget):
    def __init__(self):
        super().__init__()
        self._app_settings = {}
        self._media_session_id = 1
        self.shutter_window = QWidget(self)
        self.controls_overlay = SimpleNamespace(leap_prepare_action=QAction(self),
                                                leap_disable_action=QAction(self))
        self.is_playing = self.visible_output = True
        self.messages, self.saved, self.calls = [], [], []

    def _shutter_in_sight(self):
        return self.visible_output

    def toggle_play(self):
        self.is_playing = not self.is_playing

    def _shutter_say(self, message, success):
        self.messages.append((message, success))

    def _save_app_settings(self):
        self.saved.append(self._app_settings.copy())


@pytest.fixture
def setup(qt_app, monkeypatch):
    player = Player()
    controller = leap.LeapPreparation(player)
    monkeypatch.setattr(leap, 'leap_program', lambda settings: str(IMAGE))

    def start(args, out):
        player.calls.append(args)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(leap, 'start_tool', start)
    yield controller
    if controller.process:
        controller.timer.stop()
        controller.output.close()


def finish(c, line, code=0):
    c.output.write((line + '\n').encode())
    c.process.poll = lambda: code
    c.poll()
    QApplication.processEvents()


def stock(c, state='new', key=KEY):
    c.observe('unprepared')
    finish(c, 'stock ' + state + ' ' + key)


def test_opt_in_and_next_boot(setup):
    c, p = setup, setup.player
    stock(c)
    window = c.dialog
    assert not p.is_playing and not c.dialog.go.isEnabled() and not c.dialog.auto.isChecked()
    c.dialog.auto.click()
    c.dialog.go.click()
    assert p.calls == [['state']] and not p.saved
    c.dialog.agree.click()
    c.dialog.go.click()
    assert p.calls[-1] == ['prepare', KEY, '--accept']
    c.dialog.reject()
    assert not c.dialog.close()
    c.poll()
    assert c.writing and not p.saved and not p.is_playing
    finish(c, 'usb: stock\nready')
    assert p.is_playing and p.saved == [{leap.AUTO: KEY}]
    assert p.controls_overlay.leap_disable_action.isVisible()
    c.observe('unprepared')  # stale reading right after preparation
    assert len(p.calls) == 2
    c.observe('beating')
    stock(c, 'accepted')
    assert c.writing and c.dialog.locked and p.calls[-1] == ['prepare', KEY]
    finish(c, 'ready')
    assert p.is_playing and p.messages[-1][1]
    c.disable()
    assert p.saved[-1] == {} and not p.controls_overlay.leap_disable_action.isVisible()
    c.observe('absent')
    stock(c, 'accepted')
    assert c.dialog and not c.writing
    assert c.dialog is window and not c.dialog.go.isEnabled()
    assert not c.dialog.agree.isChecked() and not c.dialog.auto.isChecked()
    assert not c.dialog.details.isHidden() and c.dialog.bar.isHidden()
    assert 'SPI' in c.dialog.risk.text()


def test_manual_only_and_initial_pause(setup):
    c, p = setup, setup.player
    p.is_playing = False
    stock(c)
    c.dialog.agree.click()
    c.dialog.go.click()
    finish(c, 'ready')
    assert not p.is_playing and not p.saved
    c.observe('absent')
    stock(c, 'accepted')
    assert c.dialog and not c.writing


def test_cancel_is_final_until_replug_or_manual_request(setup):
    c = setup
    stock(c)
    c.dialog.auto.click()
    c.dialog.reject()
    QApplication.processEvents()
    c.observe('unprepared')
    assert c.player.calls == [['state']] and c.player.is_playing and not c.player.saved
    c.request()
    finish(c, 'stock accepted ' + KEY)
    assert not c.dialog.agree.isChecked()
    c.leave()
    assert not c.dialog and not c.writing


@pytest.mark.parametrize('state', ['stock blocked', 'stock unsupported', 'several', 'absent',
                                   'emitting', 'ready', 'busy', 'stock accepted', 'garbage',
                                   'stock new ' + KEY + 'a', 'stock accepted ' + KEY[:-2]])
def test_only_a_supported_device_can_be_prepared(setup, state):
    setup.settings[leap.AUTO] = KEY
    setup.observe('unprepared')
    finish(setup, state)
    assert setup.player.calls == [['state']] and not setup.dialog and not setup.writing
    assert setup.player.is_playing


@pytest.mark.parametrize('state,key', [('failed', KEY), ('new', KEY), ('accepted', OTHER)])
def test_bad_previous_run_missing_consent_or_different_device(setup, state, key):
    setup.settings[leap.AUTO] = KEY
    stock(setup, state, key)
    assert not setup.writing and setup.dialog and setup.player.calls == [['state']]
    if state == 'failed':
        assert leap.AUTO not in setup.settings and not setup.dialog.failed.isHidden()


@pytest.mark.parametrize('last,exitcode', [('failed', 1), ('ready', 1), ('unknown', 0)])
def test_no_automatic_retry_after_failure(setup, last, exitcode):
    c = setup
    c.settings[leap.AUTO] = KEY
    stock(c, 'accepted')
    finish(c, last, exitcode)
    assert not c.writing and c.player.is_playing and not c.player.messages[-1][1]
    assert leap.AUTO not in c.settings
    c.observe('absent')
    stock(c, 'accepted')
    assert not c.writing and c.dialog and len(c.player.calls) == 3


def test_no_stale_request_or_resume(setup):
    c = setup
    c.request()
    c.leave()
    finish(c, 'stock new ' + KEY)
    assert not c.dialog
    stock(c)
    c.player._media_session_id += 1
    c.dialog.agree.click()
    c.dialog.go.click()
    assert not c.writing and not c.dialog and not c.player.is_playing
    assert c.player.calls == [['state'], ['state']]


def test_closing_output_does_not_interrupt_the_writer_or_restart_the_film(setup):
    c = setup
    stock(c)
    c.dialog.auto.click()
    c.dialog.agree.click()
    c.dialog.go.click()
    c.leave()
    assert c.writing and c.dialog and c.timer.isActive()
    finish(c, 'ready')
    assert not c.dialog and not c.player.saved and not c.player.is_playing


def test_no_hidden_or_foreign_session(setup):
    c = setup
    c.request()
    c.player.visible_output = False
    finish(c, 'stock new ' + KEY)
    c.player.shutter_window = None
    c.request()
    assert not c.dialog and c.player.calls == [['state']]


def test_check_emitter_again_before_writing(setup, monkeypatch, tmp_path):
    stock(setup)
    invalid = tmp_path / 'emitter.img'
    invalid.write_bytes(bytes(12944))
    monkeypatch.setattr(leap, 'leap_program', lambda settings: str(invalid))
    setup.dialog.agree.click()
    setup.dialog.go.click()
    QApplication.processEvents()
    assert setup.player.is_playing and setup.player.calls == [['state']]
    setup.request()
    finish(setup, 'stock new ' + KEY)
    assert not setup.dialog


def test_missing_tool(setup, monkeypatch):
    def missing(*_):
        raise FileNotFoundError
    monkeypatch.setattr(leap, 'start_tool', missing)
    setup.request()
    assert not setup.writing and not setup.player.messages[-1][1] and setup.output.closed


def test_hud_stays_mapped_until_resume_and_session_is_checked_again(setup):
    c, p = setup, setup.player
    p._leap_setup = c
    stock(c)
    assert WindowPresentationMixin._controls_busy(p)
    c.dialog.agree.click()
    c.dialog.go.click()
    assert WindowPresentationMixin._controls_busy(p)
    c.output.write(b'ready\n')
    c.poll()
    assert c.writing
    c.process.poll = lambda: 0
    c.poll()
    assert not c.dialog and c.finishing and not p.is_playing
    assert WindowPresentationMixin._controls_busy(p)
    c.request()
    assert len(p.calls) == 2
    p._media_session_id += 1
    QApplication.processEvents()
    assert not p.is_playing and not c.finishing and not p.messages
