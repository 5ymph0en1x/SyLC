# -*- coding: utf-8 -*-
"""The surface and the window of the "Shutter glasses" output, with a stand-in for the
native renderer: nothing is shown, no thread is started."""

import sys
from types import ModuleType

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent

from sylc import shutter_policy as policy
from sylc.native_renderer import native_framepack_widget as base

FAST = policy.Screen(r'\\.\DISPLAY1', (0, 0, 2560, 1440), 360, True)


class _Renderer:
    made = []

    def __init__(self):
        self.calls, self.alive = [], True
        _Renderer.made.append(self)

    def initialize_shutter(self, *args, hdr=False, by_opening=False):
        self.calls.append(('initialize_shutter', *args))
        self.hdr, self.by_opening = hdr, by_opening
        return True

    def backend_info(self):
        return 'stand-in'

    def last_error(self):
        return ''

    def shutter_stats(self):
        return {'leap': 'beating', 'on_time': 12}

    def shutdown(self):
        self.alive = False

    def __getattr__(self, name):
        if name.startswith('_') or name == 'set_synth3d':
            raise AttributeError(name)

        def call(*args):
            self.calls.append((name, *args))
            return True
        return call

    def last(self, name):
        return next((c[1:] for c in reversed(self.calls) if c[0] == name), None)


@pytest.fixture
def widget(monkeypatch, qt_app):
    native = ModuleType('mvc_demuxer_cpp')
    native.NATIVE_RENDERER_AVAILABLE, native.NativeRenderer = True, _Renderer
    monkeypatch.setitem(sys.modules, 'mvc_demuxer_cpp', native)
    monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (True, 3.5))     # Windows HDR on
    monkeypatch.setattr(base, 'query_display_peak', lambda hwnd=None: 1000.0)
    _Renderer.made.clear()
    from sylc.shutter_output import ShutterWidget
    w = ShutterWidget()
    w.configure(FAST, 24000 / 1001, policy.Calibration(3.5, True, 2.0, 0.5), (48, 60), r'D:\emitter.img', calm=False)
    yield w
    w.shutdown()


def _eye(level):
    return (np.full((90, 160), level, np.uint8), np.full((45, 80), 128, np.uint8),
            np.full((45, 80), 128, np.uint8))


def test_it_opens_the_shutter_output_for_the_film(widget):
    assert widget.set_frame_yuv_views(_eye(1), _eye(2))
    r, = _Renderer.made
    args = r.last('initialize_shutter')
    assert args[1:7] == (2560, 1440, FAST.device, 360.0, 15, 2)
    assert args[7] == pytest.approx(1001 / 24) and args[8:] == (3.5, 2.0, 0.5, True, r'D:\emitter.img', True)
    assert r.last('set_uniforms')[0] == 4
    assert len(r.last('set_yuv_frame')) == 6 and r.last('set_yuv_frame')[3] is not None    # both eyes


def _shown_as(widget, transfer):
    """(HDR output asked for, transfer selector, SDR white and gamma) of the next picture."""
    widget.transfer_sel = transfer
    widget.shutdown()
    assert widget.set_frame_yuv_views(_eye(1), _eye(2)), widget.broken
    r = _Renderer.made[-1]
    assert widget._hdr is r.hdr
    return r.hdr, r.last('set_color_params')[1], r.last('set_uniforms')[6:8]


def test_an_hdr_film_keeps_its_light_on_an_hdr_desktop(widget):
    widget.set_source_hdr(True)
    for transfer in (1, 3):                                     # PQ, HLG
        assert _shown_as(widget, transfer) == (True, transfer, (3.5, 2.4))
    assert _Renderer.made[-1].last('set_hdr_params') == (1000.0, 3.5)    # fitted to this screen


def test_an_sdr_film_is_shown_as_before_on_an_hdr_desktop(widget):
    assert _shown_as(widget, 0) == (False, 0, (1.0, 0.0))       # the film's code values, as they are


@pytest.mark.parametrize('why', ['switch', 'desktop', 'refused', 'older module'])
def test_without_hdr_an_hdr_film_is_converted_and_still_shown(widget, monkeypatch, why):
    if why == 'switch':
        monkeypatch.setenv('SYLC_SHUTTER_HDR', '0')
    elif why == 'desktop':
        monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (False, 1.0))
    elif why == 'refused':
        def refuse(self, *args, hdr=False):
            self.hdr = hdr
            return not hdr
        monkeypatch.setattr(_Renderer, 'initialize_shutter', refuse)
    else:
        def older(self, *args):
            self.hdr = False
            return True
        monkeypatch.setattr(_Renderer, 'initialize_shutter', older)
    widget.set_source_hdr(True)
    for hdr_sel, sdr_sel in ((1, 2), (3, 4)):
        assert _shown_as(widget, hdr_sel) == (False, sdr_sel, (1.0, 0.0))
    assert widget.broken is None
    if why in ('refused', 'older module'):
        # Asked once, not at every film.
        assert widget._wants_hdr(True, True) is False


def test_going_from_an_sdr_film_to_an_hdr_one_opens_the_output_again(widget):
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    widget.set_source_hdr(True)
    widget.transfer_sel = 1
    assert widget.set_frame_yuv_views(_eye(1), _eye(2))
    sdr, hdr = _Renderer.made
    assert not sdr.alive and not sdr.hdr and hdr.alive and hdr.hdr


def test_windows_hdr_switched_under_the_output_is_followed(widget, monkeypatch):
    widget.set_source_hdr(True)
    widget.transfer_sel = 1
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert widget.follow_display() is False                     # nothing has changed
    monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (False, 1.0))
    assert widget.follow_display() is True
    assert widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert [r.hdr for r in _Renderer.made] == [True, False] and not _Renderer.made[0].alive
    assert _Renderer.made[-1].last('set_color_params')[1] == 2


def test_another_white_of_the_desktop_is_followed_too(widget, monkeypatch):
    """The brightness of an HDR film goes by it: a paused picture must be drawn again."""
    widget.set_source_hdr(True)
    widget.transfer_sel = 1
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (True, 6.0))
    assert widget.follow_display() is True and widget.follow_display() is False
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    r, = _Renderer.made                                         # the same output
    assert r.last('set_hdr_params') == (1000.0, 6.0)
    widget.set_source_hdr(False)
    monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (True, 3.0))
    assert widget.follow_display() is False                     # nothing to an SDR film


def test_a_refusal_holds_until_the_screen_changes(widget, monkeypatch):
    monkeypatch.setattr(_Renderer, 'initialize_shutter', lambda self, *a, hdr=False: not hdr)
    widget.set_source_hdr(True)
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert widget._wants_hdr(True, True) is False and widget.follow_display() is False
    monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (False, 1.0))
    widget.follow_display()
    monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (True, 3.5))
    assert widget.follow_display() is True and widget._hdr is True


def test_an_sdr_film_stays_sdr_whatever_the_other_outputs_are_forced_to(widget, monkeypatch):
    monkeypatch.setenv('SYLC_NATIVE_HDR', '1')
    assert _shown_as(widget, 0) == (False, 0, (1.0, 0.0))


def test_the_moment_of_a_picture_is_for_that_picture_only(widget):
    widget.video_time_ms, widget.due_in_ms = 5000.0, 63.0
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    r, = _Renderer.made
    names = [c[0] for c in r.calls]
    assert r.last('set_shutter_due') == (5000.0, 63.0)
    assert names.index('set_shutter_due') < names.index('present') and widget.due_in_ms is None
    r.calls.clear()
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert r.last('set_shutter_due') is None and r.last('present') is not None


def test_another_cadence_opens_the_output_again(widget):
    c = policy.Calibration.default()
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    first, = _Renderer.made
    assert not widget.configure(FAST, 24000 / 1001, c, (48, 60), r'D:\emitter.img', calm=False) and first.alive
    assert first.last('set_shutter') == (3.3, 2.0, 0.5, False)
    assert widget.configure(FAST, 60000 / 1001, c, (48, 60), r'D:\emitter.img', calm=False) and not first.alive
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert _Renderer.made[-1].last('initialize_shutter')[5:7] == (6, 1)


def test_control_without_a_renderer_is_harmless(widget):
    widget.forget_pairs(), widget.suspend(), widget.apply_calibration(policy.Calibration.default())
    assert widget.stats() == {} and widget.show_again() is False
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    r, = _Renderer.made
    widget.forget_pairs(), widget.suspend()
    assert widget.show_again() and widget.stats()['leap'] == 'beating'
    assert [c[0] for c in r.calls][-3:] == ['shutter_forget', 'shutter_suspend', 'present']


def test_put_aside_nothing_wakes_it_but_the_player(widget):
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    r, = _Renderer.made
    widget.suspend()
    r.calls.clear()
    # What the rest of the player does by itself while a film is paused.
    widget.set_hud(np.zeros((4, 4, 4), np.uint8), 0, 0, 1, 1)
    widget.refresh_hud(), widget.set_picture_scale(0.9, 1.0), widget.set_frame_yuv_views(_eye(1), _eye(2))
    widget.resume_rendering()
    widget.refresh_hud()
    assert r.last('present') is None
    assert widget.show_again() and r.last('present') is not None
    widget.pause_rendering()
    assert widget.refresh_hud() is False
    widget.resume_rendering()
    assert widget.refresh_hud() is True


@pytest.mark.parametrize('when', ['opening', 'presenting'])
def test_a_failure_is_told_and_not_hidden_by_a_new_start(widget, monkeypatch, when):
    monkeypatch.setattr(_Renderer, 'last_error', lambda self: 'device removed')
    if when == 'opening':
        monkeypatch.setattr(_Renderer, 'initialize_shutter', lambda self, *a: False)
    else:
        widget.set_frame_yuv_views(_eye(1), _eye(2))
        monkeypatch.setattr(_Renderer, 'present', lambda self, i: False, raising=False)
    assert widget.set_frame_yuv_views(_eye(1), _eye(2)) is False
    assert widget.stats()['failed'] is True and 'device removed' in widget.stats()['failure']
    made = len(_Renderer.made)
    widget._next_renderer_retry = 0.0
    assert widget.set_frame_yuv_views(_eye(1), _eye(2)) is False and len(_Renderer.made) == made
    widget.configure(FAST, 24.0, policy.Calibration.default(), (48, 60), '')      # picked again
    assert widget.broken is None


def test_the_notice_takes_neither_the_keyboard_nor_the_mouse(qt_app):
    from sylc.shutter_output import ShutterNotice
    notice = ShutterNotice()
    flags = notice.windowFlags()
    for flag in (Qt.WindowType.WindowDoesNotAcceptFocus, Qt.WindowType.WindowTransparentForInput,
                 Qt.WindowType.WindowStaysOnTopHint):
        assert flags & flag
    assert notice.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)


def test_an_older_native_module_is_refused_cleanly(monkeypatch, widget):
    monkeypatch.delattr(_Renderer, 'initialize_shutter')
    monkeypatch.setattr(_Renderer, '__getattr__', lambda self, name: (_ for _ in ()).throw(AttributeError(name)))
    assert widget.set_frame_yuv_views(_eye(1), _eye(2)) is False


def test_clicks_fall_where_the_controls_are_drawn(widget):
    widget.resize(2560, 1440)
    widget._last_eye_size = (1920, 1080)
    u, v = widget.stereo_hud_video_uv(1280, 720)
    assert (u, v) == (pytest.approx(0.5, abs=0.001), pytest.approx(0.5, abs=0.001))


def test_the_windows_keys(widget, qt_app):
    from sylc.shutter_output import ShutterOutputWindow
    window = ShutterOutputWindow(FAST, display_widget=widget)
    left, others = [], []
    window.leave_requested.connect(lambda: left.append(1))
    window.key_unused.connect(lambda e: others.append(e.key()))

    def press(key):
        window.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))
    press(Qt.Key.Key_F), press(Qt.Key.Key_Escape), press(Qt.Key.Key_Space)
    assert len(left) == 2 and others == [Qt.Key.Key_Space]
    window.calibrating = True
    press(Qt.Key.Key_Escape), press(Qt.Key.Key_Left)
    assert len(left) == 2 and others[1:] == [Qt.Key.Key_Escape, Qt.Key.Key_Left]
    window.close()


# ------------------------------------------------------------------ an SDR film, brighter
def test_an_sdr_film_is_given_back_the_light_the_lenses_take(widget):
    """280 cd/m2 is the desktop's white; behind the lenses it takes the screen's 1000."""
    widget.set_bright(True)
    hdr, transfer, (white, gamma) = _shown_as(widget, 0)
    assert hdr and transfer == 0
    assert white == pytest.approx(12.5) and gamma == 2.2        # 12.5 x 80 = 1000 cd/m2


def test_the_choice_is_shown_at_the_next_picture_and_undone(widget):
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert widget.set_bright(True) is True and widget.set_bright(True) is False
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert widget.set_bright(False) is True
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert [r.hdr for r in _Renderer.made] == [False, True, False]
    assert _Renderer.made[-1].last('set_uniforms')[6:8] == (1.0, 0.0)


def test_an_hdr_film_is_not_touched_by_it(widget):
    widget.set_bright(True)
    widget.set_source_hdr(True)
    assert _shown_as(widget, 1) == (True, 1, (3.5, 2.4))
    assert widget.set_bright(False) is False                    # nothing to draw again


def test_from_an_hdr_film_to_an_sdr_one_the_same_output_changes_its_tone(widget):
    """Both are in the HDR chain: nothing is opened again, so nothing else would set it."""
    widget.set_bright(True)
    widget.set_source_hdr(True)
    widget.transfer_sel = 1
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    widget.set_source_hdr(False)
    widget.transfer_sel = 0
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    r, = _Renderer.made
    white, gamma = r.last('set_uniforms')[6:8]
    assert white == pytest.approx(12.5) and gamma == 2.2


@pytest.mark.parametrize('why', ['desktop', 'no room', 'switch', 'refused'])
def test_without_the_screens_reserve_an_sdr_film_is_shown_as_before(widget, monkeypatch, why):
    if why == 'desktop':
        monkeypatch.setattr(base, 'query_display_hdr', lambda hwnd=None: (False, 1.0))
    elif why == 'no room':
        monkeypatch.setattr(base, 'query_display_peak', lambda hwnd=None: 300.0)
    elif why == 'switch':
        monkeypatch.setenv('SYLC_SHUTTER_HDR', '0')
    else:
        def refuse(self, *args, hdr=False):
            self.hdr = hdr
            return not hdr
        monkeypatch.setattr(_Renderer, 'initialize_shutter', refuse)
    widget.set_bright(True)
    assert _shown_as(widget, 0) == (False, 0, (1.0, 0.0)) and widget.can_brighten is False


# ------------------------------------------------------------------ less flicker
def test_a_film_beats_sixty_times_with_five_openings_to_a_picture(widget):
    c = policy.Calibration(3.5, True, 2.0, 0.5)
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    first = _Renderer.made[-1]
    assert first.by_opening is False and not widget.by_opening
    assert widget.configure(FAST, 24000 / 1001, c, (48, 60), r'D:\emitter.img') and not first.alive     # asked for: built again
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    r = _Renderer.made[-1]
    assert r.last('initialize_shutter')[5:7] == (6, 1) and r.by_opening and widget.by_opening
    assert r.last('initialize_shutter')[9] == pytest.approx(1.6)          # as much light as at 48
    assert not widget.configure(FAST, 24000 / 1001, c, (48, 60), r'D:\emitter.img') and r.alive
    widget.apply_calibration(c.moved(1))
    assert r.last('set_shutter')[0:2] == (pytest.approx(3.6), pytest.approx(1.6))
    # 30 pictures a second fall on whole beats.
    widget.configure(FAST, 30.0, c, (48, 60), r'D:\emitter.img')
    widget.set_frame_yuv_views(_eye(1), _eye(2))
    assert _Renderer.made[-1].by_opening is False


def test_the_sound_is_only_led_by_pictures_that_follow_each_other(widget, monkeypatch):
    stats = {'on_grid': True, 'screen_hz': 360.007, 'away_ms': 0.0}
    assert widget.sound_pace(stats) == pytest.approx(1.00102, abs=2e-6)
    assert widget.sound_pace({**stats, 'on_grid': False}) is None and widget.sound_pace({}) is None
    monkeypatch.setenv(policy.PACE_SWITCH, '0')
    assert widget.sound_pace(stats) is None
