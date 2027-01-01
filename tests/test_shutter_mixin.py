# -*- coding: utf-8 -*-
"""The "Shutter glasses" output in the player, on hosts without a screen, a graphics card
or a Leap Motion: when it opens and closes, what each picture is told, when it steps
aside, the calibration of the glasses."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QKeyEvent

from sylc import shutter_mixin, shutter_policy as policy
from sylc.native_decoder_mixin import NativeDecoderMixin
from sylc.native_playback_policy import _select_stereo_presentation_targets
from sylc.player_memory_mixin import PlayerMemoryMixin
from sylc.shutter_mixin import ShutterMixin

FAST = policy.Screen(r'\\.\DISPLAY1', (0, 0, 2560, 1440), 360, True)
SLOW = policy.Screen(r'\\.\DISPLAY2', (2560, 0, 1920, 1080), 60, False)


def _planes(level=100):
    return (np.full((90, 160), level, np.uint8), np.full((45, 80), 128, np.uint8),
            np.full((45, 80), 128, np.uint8))


class _Widget:
    def __init__(self):
        self.calls, self.hud, self.due_in_ms = [], None, 'unset'
        self.transfer_sel, self.synth3d_enabled, self._last_eye_size = 2, False, (160, 90)
        self.video_time_ms, self.told, self.beat = -1.0, {}, (15, 2)
        self.broken, self.takes, self.switched = None, True, False
        self.bright, self.can_brighten = None, True
        self.calm, self.by_opening, self.pace = None, False, None

    def sound_pace(self, stats):
        return self.pace

    def set_bright(self, bright):
        changed, self.bright = self.bright != bright, bright
        return changed

    def follow_display(self):
        self.calls.append(('follow_display',))
        return self.switched

    def configure(self, screen, fps, calibration, allowed, leap_program, calm=True):
        self.calm = calm
        self.calls.append(('configure', screen, fps, calibration, allowed, leap_program))

    def apply_calibration(self, c):
        self.calls.append(('calibration', c))

    def set_frame_yuv_views(self, left, right):
        self.calls.append(('picture', int(left[0].flat[0]), int(right[0].flat[0]), self.transfer_sel,
                           self.due_in_ms, self.video_time_ms))
        return self.takes

    def set_hud(self, rgba, *rect):
        self.hud = (rgba, rect)

    def clear_hud(self):
        self.hud = None

    def isVisible(self):
        return True

    def stats(self):
        return {'failed': True, 'failure': self.broken} if self.broken else dict(self.told)

    def __getattr__(self, name):
        if name.startswith('_') or name in ('set_hud_state',):
            raise AttributeError(name)
        return lambda *a, **k: self.calls.append((name, *a))

    def names(self):
        return [c[0] for c in self.calls]


class _Window(QObject):
    leave_requested, key_unused = Signal(), Signal(object)
    covered, uncovered = Signal(), Signal()

    def __init__(self, screen):
        super().__init__()
        self.screen_in_use, self.display_widget = screen, _Widget()
        self.did, self.minimised, self.calibrating = [], False, False

    def winId(self):
        return 77

    def isVisible(self):
        return True

    def isMinimized(self):
        return self.minimised

    def showMinimized(self):
        self.minimised = True
        self.did.append('minimise')

    def showNormal(self):
        self.minimised = False

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return lambda *a, **k: self.did.append((name, *a) if a else name)


class _Thread:
    def __init__(self, heard=None):
        self.heard, self.leads = heard, []

    def set_output_lead(self, s):
        self.leads.append(s)

    def heard_in_ms(self, pts):
        return self.heard

    def set_display_widget(self, widget):
        self.shown_on = widget


class _Host(QObject, ShutterMixin):
    def __init__(self):
        super().__init__()
        self._app_settings, self.saved = {}, 0
        self.said, self.keys, self.outputs = [], [], []
        self.paces, self.can_bend = [], True
        self.is_playing, self.is_3d_enabled, self.current_stereo_mode = True, True, 'shutter'
        self._hevc_mode_active = False
        self.mvc_decoder_thread, self.hevc_thread = _Thread(60.0), None
        self.framepacking_window = None
        self.mvc_embedded_widget = _Widget()
        self.video_stack = SimpleNamespace(setCurrentWidget=lambda w: None)
        self.made, self.notices, self.synth = None, [], []

    def _hold_sound_pace(self, pace=None):
        self.paces.append(pace)
        return self.can_bend

    def winId(self):
        return 11

    def _make_shutter_notice(self):
        return SimpleNamespace(tell=lambda text, rect: self.notices.append((text, rect)))

    def toggle_synth3d(self, enabled, remember=True):
        self.synth.append((enabled, remember))
        self._synth3d_active = enabled

    def deliver(self, level=100, pts=5000.0):
        """What the player's frame routing does for this output."""
        pair = (_planes(level), _planes(level + 1), pts)
        self._shutter_last = pair
        if self._stage_shutter_picture(*pair):
            self._shutter_delivered(self.shutter_window.display_widget.set_frame_yuv_views(*pair[:2]))

    def open(self):
        assert self._enter_shutter()
        self.deliver()
        return self.shutter_window

    def _make_shutter_window(self, screen):
        self.made = _Window(screen)
        return self.made

    def _get_effective_video_fps(self):
        return 23.976

    def show_3d_notification(self, text, success=True, permanent=False):
        self.said.append((text, success))

    def configure_3d_output(self, enabled, mode):
        self.outputs.append((enabled, mode))

    def toggle_play(self):
        self.is_playing = not self.is_playing

    def keyPressEvent(self, event):
        self.keys.append(event.key())

    def _save_app_settings(self):
        self.saved += 1

    def _seed_eye_window_params(self, widget): pass
    def _refresh_subtitle_targets(self): pass
    def _update_3d_button_state(self): pass
    def activateWindow(self): pass


@pytest.fixture
def desktop(monkeypatch, qt_app):
    """What the policy sees of Windows: the screens, the player's, the window in front."""
    state = SimpleNamespace(screens=[SLOW, FAST], own=FAST.device, front=None)
    monkeypatch.setattr(policy, 'screens', lambda: state.screens)
    monkeypatch.setattr(policy, 'device_of', lambda hwnd: state.own)
    monkeypatch.setattr(policy, 'foreground', lambda: state.front)
    monkeypatch.setattr(policy, 'window_rect', lambda hwnd: (100, 50, 1000, 600))
    monkeypatch.delenv('SYLC_SHUTTER', raising=False)
    return state


@pytest.fixture
def host(desktop):
    h = _Host()
    yield h
    h._set_shutter_enabled(False)


def _key(key):
    return QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)


# ------------------------------------------------------------------ open and close
def test_it_opens_on_the_fast_screen_once(host):
    assert host._set_shutter_enabled(True) and host.made.screen_in_use == FAST
    # In place, but nothing covers the screen before there is a picture to show on it.
    assert 'cover' in host.made.did and 'open_on_screen' not in host.made.did
    assert not host._shutter_in_sight() and not host._shutter_covers
    host.deliver(), host.deliver()
    assert host.made.did.count('open_on_screen') == 1
    assert host._shutter_in_sight() and host._shutter_covers and not host._shutter_external()
    first = host.shutter_window
    assert host._set_shutter_enabled(True) and host.shutter_window is first
    call = host.made.display_widget.calls[0]
    assert call[0] == 'configure' and call[2] == 23.976 and call[4] == (48, 60)
    assert call[3] == policy.Calibration.default()


def test_it_is_external_when_the_player_is_elsewhere(host, desktop):
    desktop.own = SLOW.device
    assert host.open().screen_in_use == FAST
    assert host._shutter_external() and not host._shutter_covers


def test_opened_on_a_paused_film_it_shows_its_last_picture(host):
    host.is_playing, host._shutter_last = False, (_planes(70), _planes(90), 4000.0)
    assert host._enter_shutter() and host._shutter_in_sight()
    assert host.made.display_widget.calls[-1] == ('picture', 70, 90, 2, None, 4000.0)


def test_opened_on_a_paused_film_without_a_picture_it_waits_out_of_sight(host):
    host.is_playing = False
    assert host._enter_shutter() and not host._shutter_in_sight()


@pytest.mark.parametrize('why', ['slow', 'switch'])
def test_without_a_fast_screen_it_says_so(host, desktop, monkeypatch, why):
    if why == 'slow':
        desktop.screens = [SLOW]
    else:
        monkeypatch.setenv('SYLC_SHUTTER', '0')
    assert not host._enter_shutter()
    assert host.shutter_window is None and host.made is None
    assert host.is_3d_enabled is False and host.active_mvc_widget is host.mvc_embedded_widget
    assert '240 Hz' in host.said[-1][0] and host.said[-1][1] is False
    # Where it can be read: over the main window, the output being nowhere.
    assert '240 Hz' in host.notices[-1][0] and host.notices[-1][1] == (100, 50, 1000, 600)


def test_a_failure_while_opening_leaves_nothing_behind(host):
    def broken(widget):
        raise RuntimeError('no device')
    host._configure_shutter_film = broken
    assert not host._enter_shutter()
    assert host.shutter_window is None and 'close' in host.made.did
    assert host.is_3d_enabled is False and host.said[-1][1] is False


@pytest.mark.parametrize('shown', [False, True])
def test_an_output_that_fails_closes_and_says_so(host, shown, qt_app):
    host._enter_shutter()
    if shown:
        host.deliver()
    widget = host.shutter_window.display_widget
    widget.broken, widget.takes = 'Present: device removed', False
    host.deliver()
    qt_app.processEvents()
    assert host.shutter_window is None and host.is_3d_enabled is False
    assert 'playing in 2D' in host.notices[-1][0] and host.notices[-1][1] == (100, 50, 1000, 600)
    assert len(host.notices) == 1


def test_closing_gives_everything_back(host):
    window, thread = host.open(), host.mvc_decoder_thread
    host._shutter_film_over()
    assert host.shutter_window is None and 'close' in window.did
    assert thread.leads[-1] == 0.0 and not host._shutter_timer.isActive()
    assert host._shutter_last is None and not host._shutter_covers
    host._set_shutter_enabled(False)                # nothing more to close


def test_f_and_escape_leave_it_and_turn_3d_off(host):
    host.open()
    host.deliver(150, 6000.0)
    host.shutter_window.leave_requested.emit()
    assert host.shutter_window is None and host.is_3d_enabled is False
    assert host.outputs[-1] == (False, 'shutter') and host.synth == []
    # The main window was not fed meanwhile: it gets the picture that was on the screen.
    assert host.mvc_embedded_widget.calls[-1][:3] == ('picture', 150, 151)


def test_leaving_it_during_a_conversion_stops_the_conversion(host):
    host._synth3d_active = True
    host._push_synth3d_to_widgets = lambda: None
    host.open()
    host.shutter_window.leave_requested.emit()
    assert host.synth == [(False, False)]


def test_an_hevc_film_gets_its_remembered_output_back(host, desktop, qt_app):
    from PySide6.QtWidgets import QComboBox
    combo = QComboBox()
    combo.addItems(["MultiView", "Shutter glasses"])
    heard = []
    combo.currentTextChanged.connect(heard.append)
    host.controls_overlay = SimpleNamespace(stereo_mode_combo=combo)
    host.current_stereo_mode, host._file_memory = 'mvc', {'stereo_mode': 'shutter'}
    host._shutter_recall()
    assert host.current_stereo_mode == 'mvc'        # the other decoder restores it by itself
    host._hevc_mode_active = True
    desktop.screens = [SLOW]
    host._shutter_recall()
    assert host.current_stereo_mode == 'mvc'
    desktop.screens = [FAST]
    host._shutter_recall()
    assert host.current_stereo_mode == 'shutter' and combo.currentIndex() == 1 and heard == []


def test_other_keys_are_the_players(host):
    host._enter_shutter()
    host.shutter_window.key_unused.emit(_key(Qt.Key.Key_Space))
    assert host.keys == [Qt.Key.Key_Space]


# ------------------------------------------------------------------ each picture
@pytest.mark.parametrize(('heard', 'playing', 'pts', 'want'), [
    (63.0, True, 5000.0, 63.0),
    (None, True, 5000.0, 70.0),         # no sound to go by: the decoder's own pace
    (-5.0, True, 5000.0, -5.0),         # a little late: now, not 70 ms from now
    (-400.0, True, 5000.0, 70.0),       # still far from it: the start, after a seek
    (900.0, True, 5000.0, 70.0),
    (63.0, False, 5000.0, None),        # paused, picture by picture: at once
    (63.0, True, -1.0, None),
])
def test_each_picture_is_told_when_its_sound_is_heard(host, heard, playing, pts, want):
    host._enter_shutter()
    host.mvc_decoder_thread.heard, host.is_playing = heard, playing
    assert host._stage_shutter_picture(_planes(), _planes(), pts)
    assert host.shutter_window.display_widget.due_in_ms == want
    assert host.mvc_decoder_thread.leads == [0.070]


def test_the_hevc_decoder_is_asked_for_less(host):
    host._hevc_mode_active, host.hevc_thread = True, _Thread(None)
    host._enter_shutter()
    host._stage_shutter_picture(_planes(), _planes(), 5000.0)
    assert host.hevc_thread.leads == [0.045] and host.mvc_decoder_thread.leads == []
    assert host.shutter_window.display_widget.due_in_ms == 45.0


def test_a_seek_forgets_what_waits(host):
    host._shutter_notify_seek()                     # nothing open: nothing to do
    host._enter_shutter()
    host._shutter_notify_seek()
    assert 'forget_pairs' in host.shutter_window.display_widget.names()


def test_the_preview_is_not_fed_under_the_output():
    preview, window = _Widget(), SimpleNamespace(display_widget=_Widget())
    pick = _select_stereo_presentation_targets
    assert pick(preview, None, None, None, window, True) == [(window.display_widget, False)]
    assert pick(preview, None, None, None, window, False) == [(window.display_widget, False), (preview, False)]
    assert pick(preview, None, None) == [(preview, True)]


# ------------------------------------------------------------------ how it goes
def test_the_state_of_the_leap_motion_is_said_once_for_each_change(host):
    widget = host.open().display_widget
    for leap in ('starting', 'starting', 'beating', 'beating', 'unprepared', 'unprepared', 'starting', 'beating'):
        widget.told = {'leap': leap, 'row_short': False}
        host._shutter_tend()
    # All well from the start is no news; trouble is, and its end.
    assert len(host.notices) == 2 and 'preparing again' in host.notices[0][0]
    assert host.notices[1][0] == "Glasses in sync"
    assert host.notices[0][1] == FAST.rect          # over the picture


def test_preparation_follows_only_a_visible_output_outside_calibration(host):
    observed = []
    host._leap_setup = SimpleNamespace(observe=observed.append, writing=False, dialog=None,
                                       sync_actions=lambda: None, leave=lambda: observed.append('left'))
    assert host._enter_shutter()
    widget = host.shutter_window.display_widget
    widget.told = {'leap': 'unprepared'}
    host._shutter_tend()
    assert not observed
    host.deliver()
    host._shutter_calibrating = object()
    host._shutter_tend()
    assert not observed
    host._shutter_calibrating = None
    host._shutter_tend()
    assert observed == ['unprepared']
    widget.told = {'leap': 'beating'}
    host._shutter_tend()
    assert host.notices[-1][0] == 'Glasses in sync'
    host._close_shutter()
    assert observed == ['unprepared', 'beating', 'left']


def test_a_busy_card_is_said_once_after_ten_seconds(host):
    widget, good, bad = host.open().display_widget, 0, 0
    host.said.clear()
    for look in range(12):
        good, bad = good + 600, bad + 120
        widget.told = {'leap': 'beating', 'on_time': good, 'off_time': bad}
        host._shutter_tend()
        busy = [t for t, _ in host.said if 'too busy' in t]
        assert len(busy) == (1 if look >= 4 else 0)


def test_g_sync_is_named_rather_than_the_graphics_card(host):
    widget, good, bad = host.open().display_widget, 0, 0
    for _ in range(12):             # composed by Windows because of it, 95 % at best
        good, bad = good + 680, bad + 40
        widget.told = {'leap': 'beating', 'on_time': good, 'off_time': bad, 'row_short': True}
        host._shutter_tend()
    assert len(host.notices) == 1 and 'G-Sync' in host.notices[0][0] and 'fixed refresh' in host.notices[0][0]


def test_a_presenter_that_stops_gives_the_film_back_in_2d(host):
    host.open()
    host.shutter_window.display_widget.told = {'failed': True, 'failure': 'Present failed'}
    host._shutter_tend()
    assert host.shutter_window is None and host.is_3d_enabled is False
    assert 'playing in 2D' in host.said[-1][0]


def test_variable_refresh_makes_the_window_a_row_short(host):
    host.open()
    host.shutter_window.display_widget.told = {'leap': 'beating', 'row_short': True}
    host._shutter_tend()
    assert ('set_row_short', True) in host.shutter_window.did


@pytest.mark.parametrize('playing', [True, False])
def test_windows_hdr_switched_while_it_shows_is_followed(host, playing):
    """Paused, no other picture comes: the last one is given again, in the new chain."""
    widget = host.open().display_widget
    host.is_playing = playing
    widget.told, widget.switched = {'leap': 'beating'}, True
    given = widget.names().count('picture')
    host._shutter_tend()
    assert widget.names().count('picture') == given + (0 if playing else 1)
    host.start_glasses_calibration()
    asked = widget.names().count('follow_display')
    host._shutter_tend()
    assert widget.names().count('follow_display') == asked       # the card stays


@pytest.mark.parametrize('playing', [True, False])
def test_the_brighter_picture_is_chosen_kept_and_shown_at_once(host, playing):
    widget = host.open().display_widget
    assert widget.bright is True                                # the way it starts
    host.is_playing = playing
    given = widget.names().count('picture')
    host.set_glasses_bright(False)
    assert widget.bright is False and host._app_settings['shutter_brighter'] is False and host.saved == 1
    assert widget.names().count('picture') == given + (0 if playing else 1)
    host._set_shutter_enabled(False)
    assert host.open().display_widget.bright is False


def test_a_screen_without_reserve_says_why_the_picture_is_not_brighter(host):
    host.open().display_widget.can_brighten = False
    host.set_glasses_bright(False)
    assert not host.notices
    host.set_glasses_bright(True)
    assert len(host.notices) == 1 and 'HDR' in host.notices[0][0]


def test_windows_hdr_switched_while_aside_is_seen_on_the_way_back(host, desktop):
    window = host.open()
    desktop.front = policy.Front(500, FAST.device, False)
    host._shutter_step_aside()
    window.display_widget.calls.clear()
    window.uncovered.emit()
    names = window.display_widget.names()
    assert names.index('follow_display') < names.index('show_again') < names.index('picture')


# ------------------------------------------------------------------ out of the way
def test_shutter_focus_timers_follow_the_output_and_ignore_our_leap_dialog(host, desktop):
    from PySide6.QtTest import QTest
    window = host.open()
    timer = host._shutter_focus_timer
    host._leap_setup = SimpleNamespace(dialog=object(), finishing=False,
                                       sync_actions=lambda: None, leave=lambda: None)
    window.covered.emit()
    assert not timer.isActive()
    host._leap_setup.dialog = None
    host._leap_setup.finishing = True
    window.covered.emit()
    assert not timer.isActive()
    host._leap_setup.finishing = False
    desktop.front = policy.Front(500, FAST.device, False)
    window.covered.emit()
    window.covered.emit()
    assert timer.isActive()
    QTest.qWait(210)
    assert window.minimised and not timer.isActive()
    window.covered.emit()
    host._close_shutter()
    assert not timer.isActive() and not host._shutter_dialog_timer.isActive()
    host.open()
    assert host._shutter_focus_timer is timer


def test_another_window_of_the_same_screen_sends_it_aside_paused(host, desktop):
    window = host.open()
    desktop.front = policy.Front(500, FAST.device, False)
    host._shutter_step_aside()
    assert window.minimised and not host.is_playing
    assert 'suspend' in window.display_widget.names()
    # The main window is in use again: fed, with its own bar.
    assert not host._shutter_covers and not host._shutter_in_sight() and not host._shutter_external()
    assert host.mvc_embedded_widget.calls[-1][0] == 'picture'
    assert not host._stage_shutter_picture(_planes(), _planes(), 1.0)
    window.uncovered.emit()
    assert not window.minimised and 'cover' in window.did
    assert 'show_again' in window.display_widget.names() and not host.is_playing
    assert host._shutter_covers and host._stage_shutter_picture(_planes(), _planes(), 1.0)


def test_a_window_windows_did_not_tell_us_about_is_found(host, desktop):
    window = host.open()
    window.display_widget.told = {'leap': 'beating'}
    desktop.front = policy.Front(77, FAST.device, True)
    host._shutter_tend()
    assert not window.minimised
    desktop.front = policy.Front(500, FAST.device, False)
    host._shutter_tend()
    assert window.minimised and not host.is_playing


def test_windows_leaving_the_keyboard_to_the_main_window_is_not_a_choice(host, desktop):
    window = host.open()
    desktop.front = policy.Front(11, FAST.device, True)
    host._shutter_step_aside()
    assert not window.minimised and 'activateWindow' in window.did
    window.uncovered.emit()                         # it has been in front since
    host._shutter_step_aside()
    assert window.minimised


def test_a_window_of_another_screen_changes_nothing(host, desktop):
    host.open()
    for front in (policy.Front(500, SLOW.device, False), policy.Front(77, FAST.device, True), None):
        desktop.front = front
        host._shutter_step_aside()
        assert host.is_playing and not host.shutter_window.minimised


def test_it_comes_back_once_a_dialog_of_the_player_closes(host, desktop):
    window = host.open()
    window.uncovered.emit()
    desktop.front = policy.Front(900, FAST.device, True)        # "Open file"
    host._shutter_step_aside()
    assert window.minimised and host._shutter_for_dialog
    host._shutter_after_dialog()
    assert window.minimised                                     # still there
    desktop.front = policy.Front(11, FAST.device, True)         # closed: the main window
    host._shutter_after_dialog()
    assert not window.minimised and not host.is_playing
    # The main window itself, chosen by the viewer: it stays aside.
    host._shutter_step_aside()
    assert window.minimised and not host._shutter_for_dialog
    host._shutter_after_dialog()
    assert window.minimised


# ------------------------------------------------------------------ calibration
def test_calibration_pauses_shows_the_card_and_keeps(host):
    host.start_glasses_calibration()                # nothing open: nothing happens
    widget = host.open().display_widget
    widget.calls.clear()
    host.start_glasses_calibration()
    assert not host.is_playing and host.shutter_window.calibrating
    assert widget.calls[-1][:4] == ('picture', 235, 16, 0)      # white left, black right, no HDR conversion
    assert widget.hud is not None and widget.hud[0].shape[2] == 4 and widget.hud[0].max() > 200
    assert not host._stage_shutter_picture(_planes(), _planes(), 4041.0)    # the card stays
    for key in (Qt.Key.Key_Right, Qt.Key.Key_Right, Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_X):
        host.shutter_window.key_unused.emit(_key(key))
    tried = [c[1] for c in widget.calls if c[0] == 'calibration']
    assert [c.offset_ms for c in tried] == [3.4, 3.5, 3.4, 3.5, 3.5] and tried[-1].swap_eyes
    assert host.keys == [] and host.saved == 0
    host.shutter_window.key_unused.emit(_key(Qt.Key.Key_Return))
    assert host._app_settings['shutter_offset_ms'] == 3.5 and host._app_settings['shutter_swap_eyes'] is True
    assert host.saved == 1 and host.is_playing and not host.shutter_window.calibrating
    assert widget.transfer_sel == 2 and widget.hud is None


def test_calibration_cancelled_gives_the_old_one_and_the_film_back(host):
    widget = host.open().display_widget
    host.is_playing = False
    host._shutter_last = (_planes(70), _planes(90), 4000.0)
    host.start_glasses_calibration()
    host.shutter_window.key_unused.emit(_key(Qt.Key.Key_Right))
    host.shutter_window.key_unused.emit(_key(Qt.Key.Key_Escape))
    assert [c for c in widget.calls if c[0] == 'calibration'][-1][1] == policy.Calibration.default()
    assert widget.calls[-1] == ('picture', 70, 90, 2, None, 4000.0)
    assert host.saved == 0 and not host.is_playing and host.shutter_window is not None


def test_the_offset_stops_at_its_ends(host):
    host._app_settings['shutter_offset_ms'] = 19.95
    host.open()
    host.start_glasses_calibration()
    for _ in range(5):
        host.shutter_window.key_unused.emit(_key(Qt.Key.Key_Right))
    assert host._shutter_calibration.offset_ms == 20.0


# ------------------------------------------------------------------ around it
@pytest.mark.parametrize(('in_sight', 'covers', 'calibrating', 'targets', 'own_bar'), [
    (True, True, False, 1, False),      # the player's own screen: the controls are in the picture
    (True, False, False, 1, True),      # another screen: there, and the bar stays here
    (False, False, False, 0, True),     # before the first picture, or stepped aside
    (True, True, True, 0, True),        # the calibration card has the picture to itself
])
def test_where_the_controls_are(qt_app, in_sight, covers, calibrating, targets, own_bar):
    from PySide6.QtWidgets import QWidget
    from sylc.stereo_hud import StereoHudController

    class Surface(QWidget):
        _have_hud_api, width_ = True, 100

        def set_hud(self, *a, **k): pass
        def clear_hud(self): pass
        def refresh_hud(self): return True
        def isVisible(self): return True
        def window(self): return self

    class Player(QObject):
        has_media, is_3d_enabled, current_stereo_mode, is_playing = True, True, 'shutter', True
    player = Player()
    preview, output = Surface(), Surface()
    player.mvc_embedded_widget = preview
    player._display_widgets = lambda: [preview, output]
    player._shutter_in_sight = lambda: in_sight
    player._shutter_external = lambda: in_sight and not covers
    player._shutter_covers = covers
    player._shutter_calibrating = ('x',) if calibrating else None
    bar = QWidget()
    from PySide6.QtCore import Signal as S

    class Slider(QWidget):
        hud_thumbnail_changed = S()

        def cancel_preview(self): pass
    bar.time_slider = Slider(bar)
    hud = StereoHudController(player, bar)
    hud._timer.stop()
    hud.desired_visible = False
    hud.sync(force=True)
    assert len(hud._targets) == targets and (not targets or hud._targets == [output])
    assert bar.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen) is not own_bar
    preview.deleteLater(), output.deleteLater()


def test_a_remembered_output_needs_its_screen(desktop):
    memory = PlayerMemoryMixin()
    memory._file_memory = {'stereo_mode': 'shutter'}
    assert memory._choose_initial_stereo_mode('mvc') == 'shutter'
    desktop.screens = [SLOW]
    assert memory._choose_initial_stereo_mode('mvc') == 'mvc'


def test_a_player_without_it_is_not_disturbed():
    assert NativeDecoderMixin()._set_shutter_enabled(False) is False


def test_the_menu_offers_it_last_and_only_with_a_fast_screen(desktop, qt_app):
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    for screens, offered in (([SLOW, FAST], True), ([SLOW], False)):
        desktop.screens = screens
        overlay = PremiumControlsOverlay()
        items = [overlay.stereo_mode_combo.itemText(i) for i in range(overlay.stereo_mode_combo.count())]
        assert items[:5] == list(overlay.STEREO_COMBO_ITEMS)
        assert (items[5:] == ["Shutter glasses"]) is offered
        picked = []
        overlay.stereo_mode_changed.connect(picked.append)
        overlay._on_stereo_mode_changed("Shutter glasses")
        assert picked == ['shutter']
        assert not overlay.glasses_calibration_action.isVisible()
        assert not overlay.leap_prepare_action.isVisible()
        overlay.resize(1100, 94)
        overlay._apply_responsive_layout(1100)
        assert overlay.picture_format_button.isHidden()
        overlay.set_shutter_active(True)
        assert not overlay.picture_format_button.isHidden()
        assert overlay.leap_prepare_action.isVisible()
        requested = []
        overlay.leap_preparation_requested.connect(lambda: requested.append(True))
        overlay.leap_prepare_action.trigger()
        assert requested == [True]
        assert overlay.glasses_calibration_action.isVisible()
        action, asked = overlay.glasses_bright_action, []
        overlay.glasses_bright_requested.connect(asked.append)
        assert action.isVisible() and action.isChecked()
        action.trigger()
        assert asked == [False]
        overlay.set_shutter_active(True, bright=True)
        assert action.isChecked() and asked == [False]          # told, not asked
        action, asked = overlay.glasses_calm_action, []
        overlay.glasses_calm_requested.connect(asked.append)
        assert action.isVisible() and action.isChecked()
        action.trigger()
        assert asked == [False]
        overlay.set_shutter_active(False, calm=True)
        assert action.isChecked() and not action.isVisible() and asked == [False]


# ------------------------------------------------------------------ the decoders
def test_the_hevc_decoder_leads_without_touching_the_viewers_trim():
    from sylc.hevc_decode_thread import HevcDecodeThread
    thread = HevcDecodeThread()
    thread.configure(object(), 'sbs', False, False, av_sync_offset_s=0.1)
    thread.clock_offset_provider = lambda: 5000.0
    assert thread.heard_in_ms(5050.0) == pytest.approx(150.0)
    thread.set_output_lead(0.045)
    assert thread._output_lead_ms == 45.0 and thread.heard_in_ms(5050.0) == pytest.approx(150.0)
    assert thread.adjust_av_offset(0.05) == pytest.approx(0.15)      # what is saved: the trim alone
    thread.set_paused(True)
    assert thread.heard_in_ms(5050.0) is None
    thread.set_paused(False)
    thread.clock_offset_provider = lambda: None
    assert thread.heard_in_ms(5050.0) is None


def test_the_mvc_decoder_leads_without_touching_the_viewers_trim(monkeypatch):
    from sylc.mvc_decoder import MVCDecoderThread
    thread = MVCDecoderThread.__new__(MVCDecoderThread)
    thread._is_paused, thread._av_sync_offset_s, thread._output_lead_s = False, 0.1, 0.0
    monkeypatch.setattr(MVCDecoderThread, '_get_audio_clock', lambda self: 5.0)
    assert thread.heard_in_ms(5050.0) == pytest.approx(150.0)
    thread.set_output_lead(0.070)
    assert thread._output_lead_s == 0.070 and thread.heard_in_ms(5050.0) == pytest.approx(150.0)
    assert thread.adjust_av_offset(0.05) == pytest.approx(0.15)
    thread._is_paused = True
    assert thread.heard_in_ms(5050.0) is None
    thread._is_paused, thread._v12_audio_stale_freerun = False, True
    assert thread.heard_in_ms(5050.0) is None


assert shutter_mixin.ShutterMixin.shutter_window is None


def test_the_decoder_is_asked_earlier_only_while_the_film_is_converted(host):
    host.open()
    host.deliver()
    plain = host.mvc_decoder_thread.leads[-1]
    host._synth3d_active = True
    host.deliver()
    converted = host.mvc_decoder_thread.leads[-1]
    host._synth3d_active = False
    host.deliver()
    assert plain == pytest.approx(0.070) and converted == pytest.approx(0.110)
    assert host.mvc_decoder_thread.leads[-1] == plain


# ------------------------------------------------------------------ less flicker, and a sound that follows
@pytest.mark.parametrize('playing', [True, False])
def test_less_flicker_is_chosen_kept_and_asked_for_again(host, playing):
    widget = host.open().display_widget
    assert widget.calm is True                                  # the way it starts
    host.is_playing = playing
    given, asked = widget.names().count('picture'), widget.names().count('configure')
    host.set_glasses_calm(False)
    assert widget.calm is False and host._app_settings['shutter_calm'] is False and host.saved == 1
    assert widget.names().count('configure') == asked + 1
    assert widget.names().count('picture') == given + (0 if playing else 1)
    host._set_shutter_enabled(False)
    assert host.open().display_widget.calm is False


def test_the_sound_follows_the_screen_while_the_film_plays_and_is_let_go_after(host, caplog):
    widget = host.open().display_widget
    widget.told, widget.pace = {'on_time': 1}, 1.00102
    host.paces.clear()
    with caplog.at_level('INFO'):
        host._shutter_tend()
        host._shutter_tend()
        assert host.paces == [1.00102, 1.00102] and caplog.text.count('follows the screen, at 1.00102') == 1
        host.is_playing = False
        host._shutter_tend()
        assert len(host.paces) == 2                             # nothing plays: nothing to lead
        host.is_playing, widget.pace = True, None               # a film that does not go with the screen
        host._shutter_tend()
        assert host.paces[-1] == 1.0 and 'keeps its own pace' in caplog.text
    widget.pace = 1.00102
    host._shutter_tend()
    host._set_shutter_enabled(False)
    assert host.paces[-1] == 1.0


def test_a_sound_that_cannot_be_bent_is_not_said_to_follow(host, caplog):
    widget = host.open().display_widget
    widget.told, widget.pace, host.can_bend = {'on_time': 1}, 1.00102, False
    with caplog.at_level('INFO'):
        host._shutter_tend()
    assert 'follows the screen' not in caplog.text


def test_each_missed_refresh_has_its_line(host, caplog):
    widget = host.open().display_widget
    widget.told = {'on_time': 1, 'way': 'straight, on a plane of its own', 'slipped': [(900.0, 1, 5.5, 4), (100.0, 2, 2.8, 0)]}
    with caplog.at_level('INFO'):
        host._shutter_tend()
        assert caplog.text.count('[SHUTTER] missed by') == 2
        # Composed by Windows, it misses some every second, and why is known.
        widget.told = {**widget.told, 'way': 'composed by Windows'}
        host._shutter_tend()
    assert caplog.text.count('[SHUTTER] missed by') == 2


@pytest.mark.parametrize('lot', [0.1, 0.9])
def test_a_blind_comparison_names_the_views_and_nothing_else(host, monkeypatch, caplog, lot):
    import sylc.shutter_mixin as module
    monkeypatch.setattr(module.random, 'random', lambda: lot)
    widget = host.open().display_widget
    host._on_shutter_key(_key(Qt.Key.Key_B))
    assert len(host.keys) == 1 and not host.notices              # an ordinary key without the switch
    monkeypatch.setenv(policy.COMPARE_SWITCH, '1')
    seen = []
    for _ in range(4):
        host._on_shutter_key(_key(Qt.Key.Key_B))
        seen.append((host.notices[-1][0], widget.calm))
    fast = lot < 0.5
    assert seen == [('View A', fast), ('View B', not fast)] * 2
    assert 'shutter_calm' not in host._app_settings
    with caplog.at_level('INFO'):
        host._set_shutter_enabled(False)
    assert 'compared: view %s beat 60' % ('A' if fast else 'B') in caplog.text
    assert host.open().display_widget.calm is True              # the viewer's own choice again


# ------------------------------------------------------- hidden until Ctrl is held
CTRL, NONE = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier
SHUTTER_ROW = 5


@pytest.fixture
def outputs(desktop, qt_app):
    """The list of 3D outputs of a real bar, on a machine with a fast screen."""
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    desktop.screens = [FAST]
    bar = PremiumControlsOverlay()
    bar.resize(1400, 130)
    bar.show()
    bar.stereo_mode_combo.setEnabled(True)
    bar.picked = []
    bar.stereo_mode_changed.connect(bar.picked.append)
    yield bar
    bar.stereo_mode_combo.hidePopup()
    bar.deleteLater()


def _open(bar, modifiers=NONE):
    from PySide6.QtTest import QTest
    combo = bar.stereo_mode_combo
    combo.hidePopup()
    QTest.mouseClick(combo, Qt.MouseButton.LeftButton, modifiers)
    assert combo.view().isVisible()
    return [combo.itemText(i) for i in range(combo.count()) if not combo.view().isRowHidden(i)]


def test_the_list_does_not_show_the_glasses(outputs):
    assert _open(outputs) == list(outputs.STEREO_COMBO_ITEMS)


def test_ctrl_shows_them_and_a_click_chooses_them(outputs):
    from PySide6.QtTest import QTest
    assert _open(outputs, CTRL)[-1] == "Shutter glasses"
    view = outputs.stereo_mode_combo.view()
    row = view.visualRect(view.model().index(SHUTTER_ROW, 0))
    assert row.height() > 0
    QTest.qWait(350)                # Qt ignores a release too close to the opening
    QTest.mouseMove(view.viewport(), row.center())
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, NONE, row.center())
    assert outputs.picked == ['shutter']


def test_ctrl_is_needed_again_the_next_time(outputs):
    _open(outputs, CTRL)
    assert _open(outputs) == list(outputs.STEREO_COMBO_ITEMS)


def test_they_stay_in_the_list_while_they_are_the_output(outputs):
    outputs.stereo_mode_combo.setCurrentIndex(SHUTTER_ROW)      # chosen, or remembered for this film
    assert outputs.picked == ['shutter']
    assert _open(outputs)[-1] == "Shutter glasses"
    outputs.stereo_mode_combo.setCurrentIndex(0)
    assert _open(outputs) == list(outputs.STEREO_COMBO_ITEMS)


@pytest.mark.parametrize('after_ctrl', [False, True])
def test_neither_the_wheel_nor_the_keyboard_reaches_them(outputs, after_ctrl):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    from PySide6.QtTest import QTest
    combo = outputs.stereo_mode_combo
    if after_ctrl:
        _open(outputs, CTRL)
        combo.hidePopup()
    combo.setCurrentIndex(4)
    outputs.picked.clear()
    where = QPointF(combo.rect().center())
    QApplication.sendEvent(combo, QWheelEvent(
        where, QPointF(combo.mapToGlobal(where.toPoint())), QPoint(), QPoint(0, -120),
        Qt.MouseButton.NoButton, NONE, Qt.ScrollPhase.NoScrollPhase, False))
    for key in (Qt.Key.Key_Down, Qt.Key.Key_End, Qt.Key.Key_PageDown):
        QTest.keyClick(combo, key)
    assert combo.currentIndex() == 4 and outputs.picked == []


def test_the_list_drawn_in_the_3d_picture_hides_them_too(outputs):
    from PySide6.QtWidgets import QWidget
    from sylc.stereo_hud import StereoHudController
    player = QWidget()
    hud = StereoHudController(player, outputs)
    hud._timer.stop()
    def shown(*modifiers):
        hud._open_combo_popup(outputs.stereo_mode_combo, *modifiers)
        return [entry['label'] for entry in hud._popup['entries']]
    assert shown() == shown(NONE) == list(outputs.STEREO_COMBO_ITEMS)
    assert shown(CTRL)[-1] == "Shutter glasses"
    assert hud._popup['entries'][-1]['enabled'] and hud._popup['entries'][-1]['value'] == SHUTTER_ROW
    assert shown() == list(outputs.STEREO_COMBO_ITEMS)
    hud._close_popup()
    player.deleteLater()
