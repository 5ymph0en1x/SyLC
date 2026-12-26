# -*- coding: utf-8 -*-
"""Automatic frame-packing display mode: policy and window wiring.

Nothing here touches a real display. The policy runs against a scripted
backend; the window runs against a recorded stand-in for user32 / dwmapi.
"""
import ctypes
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from sylc import display_mode as dm  # noqa: E402
from sylc.display_mode import (  # noqa: E402
    DisplayMode, FramePackDisplaySwitch, nominal_refresh, pick_mode,
)

DEVICE = r'\\.\DISPLAY2'
DESKTOP = DisplayMode(3840, 2160, 60, 32, False, 2560, 0)
FP23 = DisplayMode(1920, 2205, 23, 32, False)
FP24 = DisplayMode(1920, 2205, 24, 32, False)


class FakeDisplay:
    """One display with a registry (desktop) mode and a list of modes."""

    def __init__(self, modes=(DESKTOP, FP23, FP24), current=DESKTOP,
                 test_result=0, apply_result=0, apply_takes_effect=True,
                 device=DEVICE):
        self.device = device
        self.registry = current
        self.current = current
        self.mode_list = list(modes)
        self.test_result = test_result
        self.apply_result = apply_result
        self.apply_takes_effect = apply_takes_effect
        self.calls = []

    def device_for_window(self, hwnd):
        self.calls.append(('device', hwnd))
        return self.device

    def current_mode(self, device):
        return self.current

    def modes(self, device):
        self.calls.append(('modes', device))
        return list(self.mode_list)

    def test(self, device, mode):
        self.calls.append(('test', device, mode.refresh))
        return self.test_result

    def apply_temporary(self, device, mode):
        self.calls.append(('apply', device, mode.width, mode.height, mode.refresh))
        if self.apply_result == 0 and self.apply_takes_effect:
            self.current = mode._replace(x=self.registry.x, y=self.registry.y)
        return self.apply_result

    def restore(self, device):
        self.calls.append(('restore', device))
        self.current = self.registry
        return 0

    def names(self):
        return [c[0] for c in self.calls]


@pytest.fixture(autouse=True)
def _isolated_exit_paths(monkeypatch):
    # The real module arms an interpreter-exit restore and keeps a process-wide
    # list of borrowed displays; keep both private to each test.
    monkeypatch.setattr(dm.atexit, 'register', lambda fn: fn)
    monkeypatch.setattr(dm, '_atexit_armed', False)
    monkeypatch.setattr(dm, '_borrowed', {})


# ------------------------------------------------------------- mode choice
def test_windows_truncated_rates_are_read_as_the_ntsc_rates():
    assert nominal_refresh(23) == pytest.approx(23.976, abs=1e-3)
    assert nominal_refresh(59) == pytest.approx(59.94, abs=1e-3)
    assert nominal_refresh(24) == 24.0
    assert nominal_refresh(50) == 50.0
    assert nominal_refresh(0) is None and nominal_refresh(1) is None


@pytest.mark.parametrize('fps, expected', [
    (23.976, 23), (24000 / 1001, 23), (24.0, 24), (25.0, 24), (59.94, 24),
    (None, 23), (0, 23), ('garbage', 23),
])
def test_refresh_follows_the_content_rate(fps, expected):
    assert pick_mode([DESKTOP, FP24, FP23], fps=fps).refresh == expected


def test_only_the_available_rate_is_used_whatever_the_content():
    assert pick_mode([DESKTOP, FP24], fps=23.976).refresh == 24
    assert pick_mode([DESKTOP, FP23], fps=24.0).refresh == 23


def test_no_frame_pack_mode_means_no_choice():
    assert pick_mode([DESKTOP, DisplayMode(1920, 1080, 24, 32, False)]) is None
    assert pick_mode([]) is None


def test_interlaced_and_foreign_depth_modes_are_not_chosen():
    interlaced = DisplayMode(1920, 2205, 23, 32, True)
    assert pick_mode([interlaced]) is None
    sixteen = DisplayMode(1920, 2205, 23, 16, False)
    assert pick_mode([sixteen, FP24], fps=23.976, bpp=32) is FP24
    # ...but a display that only has another depth still gets its mode.
    assert pick_mode([sixteen], fps=23.976, bpp=32) is sixteen


# ------------------------------------------------------------------ policy
def test_engage_tests_then_switches_and_release_restores():
    display = FakeDisplay()
    switch = FramePackDisplaySwitch(backend=display)

    assert switch.engage(0x1234, fps=23.976) is True
    assert switch.engaged
    assert display.calls == [
        ('device', 0x1234), ('modes', DEVICE), ('test', DEVICE, 23),
        ('apply', DEVICE, 1920, 2205, 23)]
    # The rectangle is read back from the display, at its desktop position.
    assert switch.display_rect() == (2560, 0, 1920, 2205)

    assert switch.release() is True
    assert not switch.engaged
    assert display.calls[-1] == ('restore', DEVICE)
    assert display.current == DESKTOP
    assert switch.display_rect() == (2560, 0, 3840, 2160)


def test_engage_and_release_are_idempotent():
    display = FakeDisplay()
    switch = FramePackDisplaySwitch(backend=display)
    assert switch.engage(1, 24.0) is True
    assert switch.engage(1, 24.0) is False
    assert display.names().count('apply') == 1
    assert switch.release() is True
    assert switch.release() is False
    assert display.names().count('restore') == 1


def test_a_display_without_the_mode_is_never_touched():
    display = FakeDisplay(modes=[DESKTOP])
    switch = FramePackDisplaySwitch(backend=display)
    assert switch.engage(1, 23.976) is False
    assert not switch.engaged
    assert switch.release() is False
    assert not {'test', 'apply', 'restore'} & set(display.names())
    assert switch.display_rect() is None


def test_a_display_already_in_frame_pack_mode_is_left_alone_and_not_restored():
    manual = FP23._replace(x=0, y=0)
    display = FakeDisplay(current=manual)
    switch = FramePackDisplaySwitch(backend=display)
    assert switch.engage(1, 23.976) is False
    assert switch.release() is False
    assert not {'modes', 'test', 'apply', 'restore'} & set(display.names())
    assert display.current == manual


def test_a_mode_the_driver_refuses_is_not_applied():
    display = FakeDisplay(test_result=-2)  # DISP_CHANGE_BADMODE
    switch = FramePackDisplaySwitch(backend=display)
    assert switch.engage(1, 23.976) is False
    assert 'apply' not in display.names()
    assert not switch.engaged


@pytest.mark.parametrize('kwargs', [
    {'apply_result': -1},            # DISP_CHANGE_FAILED
    {'apply_takes_effect': False},   # "success" but the mode did not change
])
def test_a_switch_that_does_not_take_is_undone(kwargs):
    display = FakeDisplay(**kwargs)
    switch = FramePackDisplaySwitch(backend=display)
    assert switch.engage(1, 23.976) is False
    assert not switch.engaged
    assert display.calls[-1] == ('restore', DEVICE)
    assert display.current == DESKTOP


def test_a_backend_that_raises_never_reaches_the_caller():
    class Broken(FakeDisplay):
        def modes(self, device):
            raise OSError("driver went away")

        def restore(self, device):
            raise OSError("driver went away")

    switch = FramePackDisplaySwitch(backend=Broken())
    assert switch.engage(1, 23.976) is False
    assert not switch.engaged
    # A failing restore is swallowed too, and the switch forgets the display.
    switch._device = switch._last_device = DEVICE
    assert switch.release() is True
    assert not switch.engaged


def test_window_without_a_display_is_a_no_op():
    display = FakeDisplay(device=None)
    switch = FramePackDisplaySwitch(backend=display)
    assert switch.engage(1, 23.976) is False
    assert display.names() == ['device']


def test_restore_at_interpreter_exit_is_armed_once(monkeypatch):
    armed = []
    monkeypatch.setattr(dm.atexit, 'register', armed.append)
    switch = FramePackDisplaySwitch(backend=FakeDisplay())
    switch.engage(1, 23.976)
    switch.release()
    switch.engage(1, 23.976)
    assert armed == [dm.restore_borrowed_displays]


def test_last_resort_restore_gives_back_what_is_borrowed_and_only_that():
    display = FakeDisplay()
    switch = FramePackDisplaySwitch(backend=display)
    dm.restore_borrowed_displays()            # nothing borrowed: no call at all
    assert display.calls == []

    switch.engage(1, 23.976)
    dm.restore_borrowed_displays()
    assert display.calls[-1] == ('restore', DEVICE)
    assert display.current == DESKTOP
    dm.restore_borrowed_displays()            # once only
    assert display.names().count('restore') == 1

    # A display released normally is no longer on the list.
    switch = FramePackDisplaySwitch(backend=display)
    switch.engage(1, 23.976)
    switch.release()
    dm.restore_borrowed_displays()
    assert display.names().count('restore') == 2


def test_last_resort_restore_cannot_hold_a_dying_process():
    import threading
    import time
    gate = threading.Event()

    class Stuck(FakeDisplay):
        def restore(self, device):
            gate.wait(5.0)
            return 0

    FramePackDisplaySwitch(backend=Stuck()).engage(1, 23.976)
    started = time.monotonic()
    dm.restore_borrowed_displays(timeout=0.2)
    assert time.monotonic() - started < 2.0
    gate.set()


def test_last_resort_restore_survives_a_failing_driver():
    class Broken(FakeDisplay):
        def restore(self, device):
            raise OSError("gone")

    FramePackDisplaySwitch(backend=Broken()).engage(1, 23.976)
    dm.restore_borrowed_displays()
    assert dm._borrowed == {}


def test_devmode_layout_matches_windows():
    assert ctypes.sizeof(dm._DEVMODEW) == 220
    assert dm._DEVMODEW.dmPelsWidth.offset == 172
    assert dm._DEVMODEW.dmDisplayFrequency.offset == 184
    assert dm._MONITORINFOEXW.szDevice.offset == 40


@pytest.mark.skipif(sys.platform != 'win32', reason="Win32 display API")
def test_real_backend_reads_this_machine_without_changing_it():
    display = dm.Win32Display()
    device = display.device_for_window(ctypes.windll.user32.GetDesktopWindow())
    assert device
    before = display.current_mode(device)
    assert before.width > 0 and before.height > 0
    modes = display.modes(device)
    assert any((m.width, m.height) == (before.width, before.height) for m in modes)
    assert display.current_mode(device)[:4] == before[:4]


# ---------------------------------------------------------- window wiring
class _FakeSwitch:
    def __init__(self, takes=True, rect=(100, 50, 1920, 2205),
                 desktop_rect=(100, 50, 3840, 2160)):
        self.takes = takes
        self.engaged = False
        self.rect = rect
        self.desktop_rect = desktop_rect
        self.log = []

    def engage(self, hwnd, fps=None):
        self.log.append(('engage', fps))
        if self.engaged or not self.takes:
            return False
        self.engaged = True
        return True

    def release(self):
        self.log.append(('release',))
        was, self.engaged = self.engaged, False
        return was

    def display_rect(self):
        return self.rect if self.engaged else self.desktop_rect

    def names(self):
        return [entry[0] for entry in self.log]


class _Fn:
    """A recorded Win32 entry point (accepts the argtypes/restype set-up)."""

    def __init__(self, sink, name, impl=None):
        self._sink, self._name, self._impl = sink, name, impl

    def __call__(self, *args):
        self._sink.append((self._name,) + args)
        return self._impl(*args) if self._impl else 1


class _FakeDll:
    def __init__(self, sink, impls=None):
        self._sink, self._impls = sink, impls or {}

    def __getattr__(self, name):
        fn = _Fn(self._sink, name, self._impls.get(name))
        setattr(self, name, fn)
        return fn


@pytest.fixture
def win32(monkeypatch):
    """Recorded user32/dwmapi; the monitor measures 2560x1440 at (0, 0)."""
    calls = []

    def get_monitor_info(_monitor, ref):
        ref._obj.rcMonitor.left, ref._obj.rcMonitor.top = 0, 0
        ref._obj.rcMonitor.right, ref._obj.rcMonitor.bottom = 2560, 1440
        return 1

    def get_window_rect(_hwnd, ref):
        ref._obj.left, ref._obj.top, ref._obj.right, ref._obj.bottom = 10, 20, 970, 1122
        return 1

    class _Windll:
        user32 = _FakeDll(calls, {'GetMonitorInfoW': get_monitor_info,
                                  'GetWindowRect': get_window_rect,
                                  'GetWindowLongW': lambda *_: 0x14CF0000})
        dwmapi = _FakeDll(calls)

    monkeypatch.setattr(ctypes, 'windll', _Windll)
    return calls


def _positions(calls):
    return [c[3:7] for c in calls if c[0] == 'SetWindowPos']


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _frame_pack_window(switch):
    from PySide6.QtWidgets import QWidget
    from sylc.framepacking_window_d3d11 import Framepacking3DWindow
    window = Framepacking3DWindow(display_widget=QWidget())
    window._display_switch = switch
    window.content_fps_provider = lambda: 23.976
    return window


def test_only_the_frame_packed_window_owns_a_display_switch():
    _app()
    from PySide6.QtWidgets import QWidget
    from sylc import framepacking_window_d3d11 as fw

    class _Eye(QWidget):
        def set_stereo_mode(self, mode):
            pass

    frame_pack = fw.Framepacking3DWindow(display_widget=QWidget())
    eye = fw.EyeOutputWindow('left', display_widget=_Eye())
    assert isinstance(frame_pack._display_switch, FramePackDisplaySwitch)
    assert frame_pack._display_mode_wanted() is True
    assert eye._display_switch is None
    assert eye._display_mode_wanted() is False
    # The fullscreen machinery stays in the shared base, for both windows.
    for name in ('enter_fake_fullscreen', 'exit_fake_fullscreen',
                 'toggle_fullscreen', '_sync_display_mode'):
        assert name not in vars(fw.Framepacking3DWindow)
        assert name not in vars(fw.EyeOutputWindow)
    frame_pack.close()
    eye.close()


def test_fullscreen_switches_first_and_fits_the_window_to_the_new_mode(win32):
    _app()
    switch = _FakeSwitch()
    window = _frame_pack_window(switch)
    window.show()

    window.enter_fake_fullscreen()
    assert switch.log == [('engage', 23.976)]
    names = [c[0] for c in win32]
    # Measured and positioned after the switch, on the display's new size.
    assert _positions(win32) == [(100, 50, 1920, 2205)]
    assert names.index('SetWindowPos') > names.index('GetMonitorInfoW')
    assert window._is_fake_fullscreen

    del win32[:]
    window.exit_fake_fullscreen()
    assert switch.names() == ['engage', 'release']
    # The saved windowed rectangle comes back once the desktop mode is back.
    assert _positions(win32) == [(10, 20, 960, 1102)]
    assert not window._is_fake_fullscreen
    window.close()


def test_without_the_mode_fullscreen_is_exactly_the_historical_one(win32):
    _app()
    switch = _FakeSwitch(takes=False)
    window = _frame_pack_window(switch)
    window.show()
    window.enter_fake_fullscreen()
    assert _positions(win32) == [(0, 0, 2560, 1440)]
    window.exit_fake_fullscreen()
    assert _positions(win32)[-1] == (10, 20, 960, 1102)
    window.close()


def test_opt_out_and_glasses_layout_never_ask_for_the_mode(win32):
    _app()
    switch = _FakeSwitch()
    window = _frame_pack_window(switch)
    window.show()

    window.auto_display_mode = False
    window.enter_fake_fullscreen()
    window.exit_fake_fullscreen()
    assert 'engage' not in switch.names()

    window.auto_display_mode = True
    window.apply_output_geometry('glasses')
    window.enter_fake_fullscreen()
    assert 'engage' not in switch.names()
    assert _positions(win32)[-1] == (0, 0, 2560, 1440)
    window.exit_fake_fullscreen()
    window.close()


def test_hiding_the_fullscreen_output_returns_the_desktop_and_showing_takes_it_back(win32):
    app = _app()
    switch = _FakeSwitch()
    window = _frame_pack_window(switch)
    window.show()
    window.enter_fake_fullscreen()

    window.hide()
    app.processEvents()
    assert switch.names() == ['engage', 'release']
    assert not switch.engaged

    del win32[:]
    window.show()
    app.processEvents()
    assert switch.names() == ['engage', 'release', 'engage']
    # Still fullscreen: re-fitted to the frame-packed display.
    assert _positions(win32) == [(100, 50, 1920, 2205)]
    window.exit_fake_fullscreen()
    window.close()


def test_a_hide_and_show_back_to_back_does_not_bounce_the_display(win32):
    app = _app()
    switch = _FakeSwitch()
    window = _frame_pack_window(switch)
    window.show()
    window.enter_fake_fullscreen()

    window.hide()   # the player's 3D re-arm: off ...
    window.show()   # ... and straight back on
    app.processEvents()
    assert switch.engaged
    assert 'release' not in switch.names()
    window.exit_fake_fullscreen()
    window.close()


def test_switching_layout_while_fullscreen_moves_the_display_with_it(win32):
    app = _app()
    switch = _FakeSwitch()
    window = _frame_pack_window(switch)
    window.show()
    window.enter_fake_fullscreen()

    del win32[:]
    window.apply_output_geometry('glasses')
    app.processEvents()
    assert not switch.engaged
    assert _positions(win32) == [(100, 50, 3840, 2160)]

    del win32[:]
    window.apply_output_geometry('mvc')
    app.processEvents()
    assert switch.engaged
    assert _positions(win32) == [(100, 50, 1920, 2205)]
    window.exit_fake_fullscreen()
    window.close()


def test_closing_the_window_always_gives_the_display_back(win32):
    app = _app()
    switch = _FakeSwitch()
    window = _frame_pack_window(switch)
    window.show()
    window.enter_fake_fullscreen()
    window.close()
    app.processEvents()
    assert not switch.engaged
    assert switch.names()[-1] == 'release'


def test_player_wires_the_setting_and_the_content_rate():
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import NativeDecoderMixin

    player = SimpleNamespace(_app_settings={}, current_video_fps=23.976)
    window = SimpleNamespace()
    NativeDecoderMixin._configure_framepack_display_mode(player, window)
    assert window.auto_display_mode is True
    assert window.content_fps_provider() == 23.976

    player._app_settings = {'auto_frame_packing': False}
    NativeDecoderMixin._configure_framepack_display_mode(player, window)
    assert window.auto_display_mode is False


@pytest.fixture
def trial_window(qt_app, win32):
    from PySide6.QtWidgets import QWidget
    from sylc.display_signal import Signal
    from sylc.framepacking_window_d3d11 import Framepacking3DWindow
    w = Framepacking3DWindow(display_widget=QWidget())
    d = FakeDisplay()
    d.signal = Signal(7, 5, (1920, 2205), (1920, 2205), (2750, 2250),
                      148350000, 23.976, 1, 23.976, 1)
    d.active_signals = lambda device: [d.signal]
    d.monitor_edid = lambda device: b'projector'
    w._display_switch._backend = d
    w._display_switch._own_creator = False
    w.show()
    yield w, d, w._display_switch.trial
    w.close()


def _show_trial(w, trial, display):
    w.enter_fake_fullscreen()
    token = trial.token
    assert token is not None
    trial._probe(token, (display, DEVICE, 23976, 23), retry=False)
    return token


def test_confirmation_is_remembered_only_for_the_same_signal(trial_window):
    from PySide6.QtWidgets import QPushButton
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import NativeDecoderMixin
    w, d, trial = trial_window
    saves = []
    player = SimpleNamespace(_app_settings={}, _save_app_settings=lambda: saves.append(1))
    NativeDecoderMixin._configure_framepack_display_mode(player, w)
    old = _show_trial(w, trial, d)
    assert [centre for centre, _, _ in trial.panels] == [540, 1665]
    assert all(p.isVisible() for _, p, _ in trial.panels)
    trial.panels[0][1].findChild(QPushButton, 'keep').click()
    assert not trial.panels and trial.token is None and saves == [1]
    assert player._app_settings['frame_packing_confirmed']
    trial.switch._expire(old)
    assert d.current.height == 2205
    w.exit_fake_fullscreen()
    _show_trial(w, trial, d)
    assert not trial.panels and trial.token is None and trial.switch.engaged
    w.exit_fake_fullscreen()
    d.monitor_edid = lambda device: b'another projector'
    new = _show_trial(w, trial, d)
    trial._timeout(old)
    trial.switch._expire(old)
    assert trial.token is new and trial.panels
    trial._reject(new)
    assert not trial.panels and d.current == DESKTOP and not w.is_fullscreen
    assert saves == [1]


@pytest.mark.parametrize('active', [(3840, 2160), (0, 0)])
def test_unverified_signal_can_be_kept_only_for_this_run(trial_window, active):
    w, d, trial = trial_window
    d.signal = d.signal._replace(active=active)
    token = _show_trial(w, trial, d)
    trial._keep(token)
    assert trial.switch.engaged and not trial.settings
    w.exit_fake_fullscreen()
    _show_trial(w, trial, d)
    assert trial.panels


def test_black_screen_restores_while_qt_is_not_pumping(trial_window, qt_app):
    w, d, trial = trial_window
    trial.seconds = 0.1
    w.enter_fake_fullscreen()
    worker = trial.switch._timer
    token = trial.token
    worker.join(2)
    assert not worker.is_alive() and d.current == DESKTOP
    assert not trial.switch.confirm(token)
    w._sync_display_mode()
    qt_app.processEvents()
    assert not w.is_fullscreen and not trial.switch.engaged and trial.token is None
    assert d.names().count('restore') == d.names().count('apply') == 1


def test_hidden_and_manual_outputs_never_have_a_live_trial(trial_window, qt_app):
    w, d, trial = trial_window
    token = _show_trial(w, trial, d)
    w.hide()
    qt_app.processEvents()
    assert trial.token is None and not trial.panels and d.current == DESKTOP
    trial.switch._expire(token)
    assert d.names().count('restore') == 1
    d.current = FP23
    w.show()
    qt_app.processEvents()
    assert trial.token is None and not trial.switch.engaged
    w.close()
    assert d.current == FP23


def test_driver_exception_after_mode_change_rolls_back():
    class Broken(FakeDisplay):
        def apply_temporary(self, device, mode):
            super().apply_temporary(device, mode)
            raise RuntimeError("driver unavailable")
    d = Broken()
    assert not FramePackDisplaySwitch(backend=d).engage(1)
    assert d.current == DESKTOP and not dm._borrowed


@pytest.mark.parametrize('keep', [True, False])
def test_projector_keyboard_confirmation(trial_window, qt_app, keep):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    w, d, trial = trial_window
    _show_trial(w, trial, d)
    w.activateWindow()
    qt_app.processEvents()
    QTest.keyClick(w, Qt.Key_Return if keep else Qt.Key_Escape)
    assert trial.token is None and not trial.panels
    assert trial.switch.engaged == w.is_fullscreen == keep
    assert bool(trial.settings) == keep


def test_gui_retries_a_failed_timeout_restore_once(trial_window, qt_app):
    w, d, trial = trial_window
    first = d.restore
    def fail_once(device):
        d.restore = first
        d.calls.append(('failed', device))
        return -1
    d.restore = fail_once
    token = _show_trial(w, trial, d)
    trial.switch._timer.cancel()
    trial.switch._expire(token)
    assert DEVICE in dm._borrowed and d.current.height == 2205
    qt_app.processEvents()
    assert d.names()[-2:] == ['failed', 'restore']
    assert not dm._borrowed and d.current == DESKTOP and not w.is_fullscreen
