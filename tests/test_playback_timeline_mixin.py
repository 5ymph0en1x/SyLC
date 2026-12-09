"""Behavioural tests for seek, timeline and pause orchestration."""

from types import SimpleNamespace

import pytest

from sylc.playback_timeline_mixin import PlaybackTimelineMixin


class _Slider:
    def __init__(self, value=0, snapped=None):
        self._value = value
        self._snapped = snapped

    def value(self):
        return self._value

    def snap_to_vignette(self, value):
        return value if self._snapped is None else self._snapped


class _Overlay:
    def __init__(self, slider=None):
        self.time_slider = slider or _Slider()
        self.times = []

    def set_time(self, value):
        self.times.append(value)


class _SeekQueue:
    def __init__(self):
        self.requests = []
        self.resume_after_seek = False

    def request_seek(self, target, *, is_mvc, resume_after):
        self.requests.append((target, is_mvc, resume_after))


class _Core:
    def __init__(self, paused=False):
        self.pause = paused
        self.commands = []

    def command_async(self, *args):
        self.commands.append(args)


class _Harness(PlaybackTimelineMixin):
    def __init__(self):
        self.player = _Core(False)
        self.controls_overlay = _Overlay()
        self.controls_hide_timer = SimpleNamespace(stop=lambda: None)
        self._seek_queue = _SeekQueue()
        self._is_scrubbing = False
        self._is_seeking = False
        self._was_playing_before_scrub = False
        self._was_playing_before_seek = False
        self.mvc_mode_active = False
        self._last_ui_time = 10.0
        self._subtitle_manager = None
        self._active_pgs_track_index = None
        self.has_media = True
        self.is_playing = True
        self.current_file_path = 'film.mkv'
        self._playback_ended = False
        self._is_loading_file = False
        self.pause_changes = []
        self.play_requests = []

    def _mark_activity(self):
        pass

    def _ensure_controls_timer_initialized(self):
        pass

    def _handle_pause_change(self, paused, from_observer=False):
        self.pause_changes.append((paused, from_observer))
        self.is_playing = not paused

    def play_file(self, path):
        self.play_requests.append(path)


@pytest.mark.parametrize('accepted', [True, False])
def test_native_entry_point_only_seeds_audio_when_mpv_accepts_it(accepted, caplog):
    p = _Harness()
    p._native_signal_is_current = lambda: True
    seeks, clock = [], []

    def seek(stamp):
        seeks.append(stamp)
        return accepted

    p._mpv_seek_time_pos = seek
    p.mvc_decoder_thread = SimpleNamespace(update_audio_clock=clock.append)
    with caplog.at_level('INFO'):
        p._on_mvc_seek_idr_found(688.226)
    assert seeks == p.controls_overlay.times == [688.226]
    assert clock == ([688.226] if accepted else [])
    assert ('accepted audio seek' in caplog.text) == accepted
    assert p.player.pause is False


def test_scrub_preserves_playing_state_and_queues_resuming_seek():
    player = _Harness()
    player.controls_overlay = _Overlay(_Slider(12_500, snapped=12.0))

    player._on_slider_pressed()
    assert player.player.pause is True
    assert player._was_playing_before_scrub is True

    player._on_slider_released()
    assert player._seek_queue.requests == [(12.0, False, True)]


def test_scrub_started_while_paused_stays_paused_after_seek_request():
    player = _Harness()
    player.player.pause = True
    player.controls_overlay = _Overlay(_Slider(3_000))

    player._on_slider_pressed()
    player._on_slider_released()

    assert player._was_playing_before_scrub is False
    assert player._seek_queue.requests == [(3.0, False, False)]


def test_seek_completion_restores_exact_previous_transport_state():
    player = _Harness()
    requested = []
    player._on_seek_queue_pause_request = requested.append

    player._was_playing_before_seek = True
    player._on_seek_completed_logic()
    player._was_playing_before_seek = False
    player._on_seek_completed_logic()

    assert requested == [False, True]
    assert player._is_seeking is False


def test_small_backward_clock_jitter_is_ignored_but_large_seek_is_allowed():
    player = _Harness()

    player._set_ui_time(9.7)
    assert player._last_ui_time == 10.0
    player._set_ui_time(8.5)
    assert player._last_ui_time == 8.5


def test_scrubbing_blocks_late_clock_updates_unless_forced():
    player = _Harness()
    player._is_scrubbing = True

    player._set_ui_time(20.0)
    assert player._last_ui_time == 10.0
    player._set_ui_time(20.0, force=True)
    assert player._last_ui_time == 20.0


def test_safe_mpv_commands_are_non_blocking_and_encode_pause_state():
    player = _Harness()

    assert player._safe_mpv_set_pause(True) is True
    assert player._safe_mpv_set_pause(False) is True
    assert player._safe_mpv_seek(12.5) is True
    assert player.player.commands == [
        ('set', 'pause', 'yes'),
        ('set', 'pause', 'no'),
        ('seek', '12.5', 'absolute'),
    ]


def test_toggle_play_uses_player_transport_state_not_mpv_pause_property():
    player = _Harness()
    player.player.pause = True  # MVC deliberately keeps mpv paused.
    player.is_playing = True

    player.toggle_play()

    assert player.player.commands == [('set', 'pause', 'yes')]
    assert player.pause_changes == [(True, False)]


def test_toggle_play_reloads_last_title_after_stop():
    player = _Harness()
    player.has_media = False

    player.toggle_play()

    assert player.play_requests == ['film.mkv']



# ---- export-range lot 5: the picture in pause ------------------------------
class _Thread:
    def __init__(self, shown_ms=None):
        self.calls = []
        self.last_emitted_pts_ms = shown_ms
        self.target_frame_time = 1.0 / 24

    def arm_pause_exact(self):
        self.calls.append(('arm',))

    def step_frame(self, d):
        self.calls.append(('step', d))

    def seek_to(self, ms):
        self.calls.append(('seek_to', ms))

    def seek(self, s):
        self.calls.append(('seek', s))


def _paused(path):
    h = _Harness()
    h.is_playing = False
    h._hevc_mode_active = path == 'hevc'
    h.mvc_mode_active = path == 'mvc'
    h.hevc_thread = _Thread(2083.0) if path == 'hevc' else None
    h.mvc_decoder_thread = _Thread(2083.0) if path == 'mvc' else None
    return h


def test_a_step_in_pause_goes_to_whatever_shows_the_picture():
    h = _paused('mpv')
    h.pause_step(+1)
    h.pause_step(-1)
    assert h.player.commands == [('frame-step',), ('frame-back-step',)]
    h = _paused('hevc')
    h.pause_step(-1)
    assert h.hevc_thread.calls == [('arm',), ('step', -1)]
    h = _paused('mvc')
    h.pause_step(+1)
    assert h.mvc_decoder_thread.calls == [('arm',), ('step', 1)]


def test_showing_a_picture_in_pause_on_each_path():
    h = _paused('mpv')
    h.pause_show(12.5)
    assert h.player.commands == [('seek', '12.5', 'absolute+exact')]
    h = _paused('hevc')
    h.pause_show(12.5)
    assert h.hevc_thread.calls == [('arm',), ('seek_to', 12500.0)]
    h = _paused('mvc')
    h.pause_show(12.5)
    # through the seek queue, staying paused (review C1), aimed 0.4 picture
    # early: the MVC pre-roll drops what is before its target with no tolerance
    assert h.mvc_decoder_thread.calls == [('arm',)]
    assert h._seek_queue.requests == [(pytest.approx(12.5 - 0.4 / 24), True, False)]


def test_nothing_is_stepped_while_playing():
    h = _paused('hevc')
    h.is_playing = True
    assert h.pause_step(+1) is False and h.hevc_thread.calls == []


def test_the_shown_picture_time_is_the_picture_own():
    assert _paused('hevc').shown_picture_time() == 2.083
    assert _paused('mvc').shown_picture_time() == 2.083


def test_resuming_after_a_step_seeks_to_the_picture_shown():
    h = _paused('mvc')
    h.pause_step(+1)
    assert h._pause_resync_on_resume() is True
    assert h._seek_queue.requests == [(2.083, True, True)]
    assert h._pause_resync_on_resume() is False          # once


def test_hevc_resumes_by_moving_only_the_sound():
    # the decoder is already on the picture shown, the next one queued; a
    # decoder seek would land up to 0.5 s later on a transport stream (review I2)
    h = _paused('hevc')
    moved = []
    h._mpv_seek_time_pos = moved.append
    h.pause_step(+1)
    assert h._pause_resync_on_resume() is True
    assert moved == [2.083] and h._seek_queue.requests == []


def test_mvc_step_back_goes_through_the_seek_queue():
    h = _paused('mvc')
    h.pause_step(-1)
    # (real player, 2026-12-08: aimed at shown - 1 picture, the previous
    # picture, stamped 0.3 ms earlier, was dropped by the pre-roll)
    assert h._seek_queue.requests == [(pytest.approx(2.083 - 1.4 / 24), True, False)]
    assert ('step', -1) not in h.mvc_decoder_thread.calls


def test_a_time_before_zero_is_no_picture_time():
    h = _paused('mvc')
    h.mvc_decoder_thread.last_emitted_pts_ms = -1.0      # the old pipeline's (review I3)
    assert h.shown_picture_time() is None
    h.pause_step(+1)
    assert h._pause_resync_on_resume() is False


def test_mpv_keeps_its_own_sound_in_step():
    h = _paused('mpv')
    h.pause_step(+1)
    assert h._pause_resync_on_resume() is False and h._seek_queue.requests == []


def test_the_time_shown_follows_a_step_back_in_pause():
    h = _paused('hevc')
    h._last_ui_time = 10.0
    h._set_ui_time(9.958)
    assert h.controls_overlay.times[-1] == 9.958


# ---- range bar hardening (2026-12-09)
def test_the_player_says_whether_a_picture_asked_for_in_pause_is_on_its_way():
    h = _paused('mvc')
    q, t = h._seek_queue, h.mvc_decoder_thread
    q.busy = True
    q.is_busy = lambda: q.busy
    t._seek_requested = t._seek_in_progress = t._first_frame_after_seek = False
    assert h.pause_show_busy() is True          # still in the seek queue
    q.busy = False
    t._seek_in_progress = True
    assert h.pause_show_busy() is True          # the decoder is seeking
    t._seek_in_progress = False
    t._first_frame_after_seek = True
    assert h.pause_show_busy() is True          # its landing is not shown yet
    t._first_frame_after_seek = False
    assert h.pause_show_busy() is False
    h = _paused('hevc')
    h.hevc_thread.pause_busy = lambda: True
    assert h.pause_show_busy() is True
    h.hevc_thread.pause_busy = lambda: False
    assert h.pause_show_busy() is False
    assert _paused('mpv').pause_show_busy() is None      # mpv cannot tell
