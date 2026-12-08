"""The 3D output does not wait for vsync: neither for the 2D->3D conversion
(lot 2, 2026-12-04) nor for a real 3D source (2026-12-07).

Measured on the frame-packed projector (see _framepack_present_vsync): once
presentation has been interrupted -- a seek, a pause, the 3D output opening, the
conversion at work -- a vsync-locked Present is granted 23.00 frames per second
on a 23.976 Hz display, and the picture skips three frames every three seconds.
The 3D output therefore presents with interval 0, whatever it shows. The Dual
Projector eyes and the main picture keep the Present interval they always had.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from sylc import native_playback_policy as policy
from sylc.native_decoder_mixin import NativeDecoderMixin

FRAME_MS = 1000.0 / 23.976
ROLLBACK = 'SYLC_SYNTH3D_PRESENT_VSYNC'
NATIVE_ROLLBACK = 'SYLC_FRAMEPACK_PRESENT_VSYNC'
THREAD_ROLLBACK = 'SYLC_SYNTH3D_PRESENT_ASYNC'


# --------------------------------------------------------------------------
# The rule itself
# --------------------------------------------------------------------------

def test_a_real_3d_source_presents_without_waiting_for_vsync():
    assert policy._framepack_present_vsync(True, False, environ={}) is False


def test_the_conversion_presents_without_waiting_for_vsync():
    assert policy._framepack_present_vsync(True, True, environ={}) is False


def test_a_target_that_never_waited_is_left_alone():
    for conversion in (False, True):
        for env in ({}, {ROLLBACK: '1'}, {NATIVE_ROLLBACK: '1'},
                    {ROLLBACK: '1', NATIVE_ROLLBACK: '1'}):
            assert policy._framepack_present_vsync(False, conversion, environ=env) is False


def test_the_rollback_switch_restores_the_vsync_locked_present():
    assert policy._framepack_present_vsync(True, True, environ={ROLLBACK: '1'}) is True


def test_a_real_3d_source_has_a_rollback_switch_of_its_own():
    assert policy._framepack_present_vsync(True, False, environ={NATIVE_ROLLBACK: '1'}) is True


def test_each_rollback_switch_concerns_its_own_case_only():
    # A real 3D source is not put back on vsync by the conversion's switch...
    assert policy._framepack_present_vsync(True, False, environ={ROLLBACK: '1'}) is False
    # ... nor the conversion by the real 3D sources' one.
    assert policy._framepack_present_vsync(True, True, environ={NATIVE_ROLLBACK: '1'}) is False
    both = {ROLLBACK: '1', NATIVE_ROLLBACK: '1'}
    assert policy._framepack_present_vsync(True, False, environ=both) is True
    assert policy._framepack_present_vsync(True, True, environ=both) is True


@pytest.mark.parametrize('value', ['0', '', 'true', 'yes', '2'])
def test_only_the_documented_value_rolls_back(value):
    assert policy._framepack_present_vsync(True, True, environ={ROLLBACK: value}) is False
    assert policy._framepack_present_vsync(True, False, environ={NATIVE_ROLLBACK: value}) is False


def test_the_process_environment_is_the_default(monkeypatch):
    monkeypatch.delenv(ROLLBACK, raising=False)
    assert policy._framepack_present_vsync(True, True) is False
    monkeypatch.setenv(ROLLBACK, '1')
    assert policy._framepack_present_vsync(True, True) is True
    monkeypatch.delenv(NATIVE_ROLLBACK, raising=False)
    assert policy._framepack_present_vsync(True, False) is False
    monkeypatch.setenv(NATIVE_ROLLBACK, '1')
    assert policy._framepack_present_vsync(True, False) is True


def test_the_frame_route_still_names_the_3d_output_as_timing_authority():
    # The late-frame skip and the cast gate key on this flag: the Present
    # interval is decided afterwards, per frame, and must not leak into it.
    widget = SimpleNamespace(isVisible=lambda: True)
    preview = SimpleNamespace(isVisible=lambda: True)
    window = SimpleNamespace(isVisible=lambda: True, display_widget=widget)
    assert policy._select_stereo_presentation_targets(preview, window, widget) == [
        (widget, True), (preview, False)]


# --------------------------------------------------------------------------
# The frame route
# --------------------------------------------------------------------------

class _Widget:
    def __init__(self):
        self.frames = []
        self.present_vsync = None
        self.present_async = None
        self.threaded = []

    def isVisible(self):
        return True

    def set_frame_yuv_views(self, first, second):
        self.frames.append((self.video_time_ms, self.present_vsync))
        self.threaded.append(self.present_async)
        return True


def _player(conversion, hevc=True):
    class _Player(NativeDecoderMixin):
        pass

    player = _Player.__new__(_Player)
    player.mvc_decoder_thread = SimpleNamespace(last_emitted_pts_ms=0.0)
    player.current_video_fps = 23.976
    player._hevc_mode_active = hevc
    player._native_signal_is_current = lambda: True
    player.video_3d_info = {}
    player.mvc_embedded_widget = _Widget()
    player.framepacking_window = SimpleNamespace(
        isVisible=lambda: True, display_widget=_Widget())
    player.active_mvc_widget = player.framepacking_window.display_widget
    player.eye_windows = None
    player._cast = None
    player._note_decoded_eye_plane = lambda planes: None
    player._record_display_frame_stats = lambda: None
    player._synth3d_active = conversion
    player.planes = (np.zeros((4, 4), np.uint8), np.zeros((2, 2), np.uint8),
                     np.zeros((2, 2), np.uint8))
    return player


def _play(player, frames):
    for frame in frames:
        player.mvc_decoder_thread.last_emitted_pts_ms = frame * FRAME_MS
        player._on_mvc_frame_yuv_timed_ready(player.planes, player.planes, frame * FRAME_MS)


def _intervals(widget):
    return [vsync for _, vsync in widget.frames]


@pytest.fixture(autouse=True)
def _no_rollback(monkeypatch):
    monkeypatch.delenv(ROLLBACK, raising=False)
    monkeypatch.delenv(NATIVE_ROLLBACK, raising=False)
    monkeypatch.delenv(THREAD_ROLLBACK, raising=False)


def test_real_3d_playback_presents_the_3d_output_with_interval_0():
    player = _player(conversion=False)
    _play(player, range(10, 16))
    output = player.framepacking_window.display_widget
    assert _intervals(output) == [False] * 6
    assert _intervals(player.mvc_embedded_widget) == [False] * 6
    # Nothing else about the route changes: every frame, 3D output first.
    assert [round(pts / FRAME_MS) for pts, _ in output.frames] == list(range(10, 16))


@pytest.mark.parametrize('hevc', [True, False])
def test_every_kind_of_real_3d_source_is_concerned(hevc):
    # Blu-ray 3D / MVC, MV-HEVC, side-by-side and top-and-bottom files all
    # reach the 3D output through the same slot.
    player = _player(conversion=False, hevc=hevc)
    _play(player, range(10, 14))
    assert _intervals(player.framepacking_window.display_widget) == [False] * 4


def test_the_native_rollback_switch_keeps_real_3d_on_vsync(monkeypatch):
    monkeypatch.setenv(NATIVE_ROLLBACK, '1')
    player = _player(conversion=False)
    _play(player, range(10, 14))
    assert _intervals(player.framepacking_window.display_widget) == [True] * 4
    assert _intervals(player.mvc_embedded_widget) == [False] * 4
    # ... and leaves the conversion where lot 2 put it.
    player._synth3d_active = True
    _play(player, range(14, 16))
    assert _intervals(player.framepacking_window.display_widget)[4:] == [False] * 2


def test_real_3d_playback_keeps_its_present_on_the_interface_thread():
    player = _player(conversion=False)
    _play(player, range(10, 14))
    assert player.framepacking_window.display_widget.threaded == [False] * 4


def test_with_the_conversion_the_3d_output_presents_with_interval_0():
    player = _player(conversion=True)
    _play(player, range(10, 16))
    output = player.framepacking_window.display_widget
    assert _intervals(output) == [False] * 6
    assert _intervals(player.mvc_embedded_widget) == [False] * 6
    # Nothing else about the route changes: every frame, 3D output first.
    assert [round(pts / FRAME_MS) for pts, _ in output.frames] == list(range(10, 16))


def test_the_interval_is_the_same_with_the_conversion_on_and_off():
    player = _player(conversion=False)
    output = player.framepacking_window.display_widget
    _play(player, [10, 11])
    player._synth3d_active = True
    _play(player, [12, 13])
    player._synth3d_active = False
    _play(player, [14, 15])
    assert _intervals(output) == [False] * 6


def test_the_rollback_switch_keeps_the_conversion_on_vsync(monkeypatch):
    monkeypatch.setenv(ROLLBACK, '1')
    player = _player(conversion=True)
    _play(player, range(10, 14))
    assert _intervals(player.framepacking_window.display_widget) == [True] * 4
    assert _intervals(player.mvc_embedded_widget) == [False] * 4


@pytest.mark.parametrize('conversion', [True, False])
def test_the_main_picture_alone_keeps_its_vsync(conversion):
    player = _player(conversion=conversion)
    player.framepacking_window = None
    player.active_mvc_widget = player.mvc_embedded_widget
    _play(player, range(10, 14))
    assert _intervals(player.mvc_embedded_widget) == [True] * 4


@pytest.mark.parametrize('conversion', [True, False])
def test_dual_projector_eyes_are_untouched(conversion):
    # Not measured on two projectors: the rule is deliberately limited to the
    # frame-packed output it was measured on.
    player = _player(conversion=conversion)
    left, right = _Widget(), _Widget()
    player.eye_windows = (
        SimpleNamespace(isVisible=lambda: True, display_widget=left),
        SimpleNamespace(isVisible=lambda: True, display_widget=right))
    _play(player, range(10, 14))
    assert _intervals(left) == [True] * 4
    assert _intervals(right) == [False] * 4
    assert _intervals(player.mvc_embedded_widget) == [False] * 4
    assert player.framepacking_window.display_widget.frames == []


@pytest.mark.parametrize('conversion', [True, False])
def test_the_late_frame_skip_still_guards_the_3d_output(conversion):
    # The skip belongs to sources whose decoder does not wait for this thread.
    player = _player(conversion=conversion, hevc=False)
    output = player.framepacking_window.display_widget
    preview = player.mvc_embedded_widget
    for frame, newest in [(10, 10), (11, 14), (12, 14), (13, 14), (14, 14), (15, 15)]:
        player.mvc_decoder_thread.last_emitted_pts_ms = newest * FRAME_MS
        player._on_mvc_frame_yuv_timed_ready(player.planes, player.planes, frame * FRAME_MS)
    assert [round(pts / FRAME_MS) for pts, _ in output.frames] == [10, 14, 15]
    assert _intervals(output) == [False] * 3
    assert [round(pts / FRAME_MS) for pts, _ in preview.frames] == [10, 11, 12, 13, 14, 15]


def test_the_interval_is_logged_once_and_not_again_when_the_conversion_toggles(caplog):
    player = _player(conversion=False)
    with caplog.at_level(logging.INFO, logger='sylc.native_decoder_mixin'):
        _play(player, [10, 11, 12])
        player._synth3d_active = True
        _play(player, [13, 14, 15])
        player._synth3d_active = False
        _play(player, [16, 17, 18])
    lines = [r.getMessage() for r in caplog.records if '3D output presents' in r.getMessage()]
    assert len(lines) == 1
    assert 'as soon as it is ready' in lines[0]


def test_each_change_of_interval_is_logged_once(caplog, monkeypatch):
    # With real 3D sources rolled back to vsync, the interval follows the
    # conversion again, and each change is said once.
    monkeypatch.setenv(NATIVE_ROLLBACK, '1')
    player = _player(conversion=False)
    with caplog.at_level(logging.INFO, logger='sylc.native_decoder_mixin'):
        _play(player, [10, 11, 12])
        player._synth3d_active = True
        _play(player, [13, 14, 15])
        player._synth3d_active = False
        _play(player, [16, 17, 18])
    lines = [r.getMessage() for r in caplog.records if '3D output presents' in r.getMessage()]
    assert len(lines) == 2
    assert 'as soon as it is ready' in lines[0]
    assert 'on the display refresh' in lines[1]


# --------------------------------------------------------------------------
# Lot 3: whose thread calls the 3D output's Present
# --------------------------------------------------------------------------
# While the conversion runs, the 3D output's Present -- which returns when the
# picture before it reaches the screen, up to a whole refresh later -- is made
# on a thread of the widget's own (tests/synth3d/test_present_thread.py covers
# the widget). The rule below only says when the player asks for it.

def test_the_present_gets_its_own_thread_only_with_the_conversion():
    assert policy._framepack_present_async(True, environ={}) is True
    assert policy._framepack_present_async(False, environ={}) is False


def test_the_thread_rollback_switch_keeps_present_on_the_interface_thread():
    assert policy._framepack_present_async(True, environ={THREAD_ROLLBACK: '0'}) is False


@pytest.mark.parametrize('value', ['1', '', 'false', 'no', 'off'])
def test_only_the_documented_value_rolls_the_thread_back(value):
    assert policy._framepack_present_async(True, environ={THREAD_ROLLBACK: value}) is True


def test_a_renderer_someone_else_drives_keeps_its_present_on_the_interface_thread():
    # A cast session encodes from the 3D output's textures right after the
    # frame, on the interface thread: it would only wait for that Present.
    assert policy._framepack_present_async(True, renderer_shared=True, environ={}) is False
    assert policy._framepack_present_async(True, True, {}) is False


def test_without_the_conversion_the_thread_switch_is_not_even_read():
    class _Untouchable(dict):
        def get(self, *args, **kwargs):
            raise AssertionError("the rollback switch only concerns the conversion")

    assert policy._framepack_present_async(False, environ=_Untouchable()) is False


def test_the_process_environment_is_the_default_for_the_thread_too(monkeypatch):
    assert policy._framepack_present_async(True) is True
    monkeypatch.setenv(THREAD_ROLLBACK, '0')
    assert policy._framepack_present_async(True) is False


def test_real_3d_playback_keeps_every_present_on_the_interface_thread():
    player = _player(conversion=False)
    _play(player, range(10, 16))
    assert player.framepacking_window.display_widget.threaded == [False] * 6
    assert player.mvc_embedded_widget.threaded == [False] * 6


def test_with_the_conversion_only_the_3d_output_hands_its_present_over():
    player = _player(conversion=True)
    _play(player, range(10, 16))
    assert player.framepacking_window.display_widget.threaded == [True] * 6
    assert player.mvc_embedded_widget.threaded == [False] * 6, \
        "the preview never waited for vsync: it has nothing to hand over"


def test_the_thread_follows_the_conversion_on_and_off():
    player = _player(conversion=False)
    output = player.framepacking_window.display_widget
    _play(player, [10, 11])
    player._synth3d_active = True
    _play(player, [12, 13])
    player._synth3d_active = False
    _play(player, [14, 15])
    assert output.threaded == [False, False, True, True, False, False]


def test_the_thread_rollback_switch_reaches_the_frame_route(monkeypatch):
    monkeypatch.setenv(THREAD_ROLLBACK, '0')
    player = _player(conversion=True)
    _play(player, range(10, 14))
    output = player.framepacking_window.display_widget
    assert output.threaded == [False] * 4
    assert _intervals(output) == [False] * 4, "the interval rule is a separate switch"


def test_the_two_rollback_switches_are_independent(monkeypatch):
    monkeypatch.setenv(ROLLBACK, '1')
    player = _player(conversion=True)
    _play(player, range(10, 14))
    output = player.framepacking_window.display_widget
    assert _intervals(output) == [True] * 4
    assert output.threaded == [True] * 4


def test_the_main_picture_alone_keeps_its_present_with_the_conversion():
    player = _player(conversion=True)
    player.framepacking_window = None
    player.active_mvc_widget = player.mvc_embedded_widget
    _play(player, range(10, 14))
    assert player.mvc_embedded_widget.threaded == [False] * 4


def test_dual_projector_eyes_keep_their_present_with_the_conversion():
    player = _player(conversion=True)
    left, right = _Widget(), _Widget()
    player.eye_windows = (
        SimpleNamespace(isVisible=lambda: True, display_widget=left),
        SimpleNamespace(isVisible=lambda: True, display_widget=right))
    _play(player, range(10, 14))
    assert left.threaded == [False] * 4
    assert right.threaded == [False] * 4
    assert player.mvc_embedded_widget.threaded == [False] * 4


def test_a_cast_session_on_the_3d_outputs_renderer_keeps_present_on_the_interface_thread():
    player = _player(conversion=True)
    output = player.framepacking_window.display_widget
    output._r = object()
    pushed = []
    player._cast = SimpleNamespace(
        _renderer=output._r, is_main10=False,
        push=lambda *args, **kwargs: pushed.append(kwargs))
    _play(player, [10, 11])
    assert output.threaded == [False, False]
    assert len(pushed) == 2
    # A cast session fed from another renderer does not concern the 3D output.
    player._cast._renderer = object()
    _play(player, [12, 13])
    assert output.threaded == [False, False, True, True]


def test_each_change_of_thread_is_logged_once(caplog):
    player = _player(conversion=False)
    with caplog.at_level(logging.INFO, logger='sylc.native_decoder_mixin'):
        _play(player, [10, 11, 12])
        player._synth3d_active = True
        _play(player, [13, 14, 15])
        player._synth3d_active = False
        _play(player, [16, 17, 18])
    lines = [r.getMessage() for r in caplog.records
             if "3D output's Present runs" in r.getMessage()]
    assert len(lines) == 2
    assert 'on a thread of its own' in lines[0]
    assert 'on the interface thread' in lines[1]
