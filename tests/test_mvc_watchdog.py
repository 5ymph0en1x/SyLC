"""A missed GUI frame alone does not establish a decoder stall."""
import faulthandler
import os
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from sylc.native_decoder_mixin import NativeDecoderMixin


@pytest.fixture
def player(monkeypatch):
    dumps = []
    monkeypatch.setattr(faulthandler, 'dump_traceback', lambda: dumps.append('stacks'))
    thread = SimpleNamespace(isRunning=lambda: True, frame_count=13088,
                             dump_debug_state=lambda: dumps.append('decoder'),
                             presentation_queue=[], _sync_drops=147,
                             _sync_sample=(534.39, 830.5))
    return SimpleNamespace(
        mvc_mode_active=True, mvc_decoder_thread=thread, is_playing=True,
        _last_decoder_activity_ts=time.monotonic() - 9, dumps=dumps)


check = NativeDecoderMixin._check_decoder_stall


@pytest.mark.parametrize('stamp,reason', [
    ('_last_emit_ts', 'GUI delivery lag'),
    ('_last_sync_drop_ts', 'A/V catch-up'),
    ('_last_decoded_ts', 'presentation stalled'),
])
def test_live_decoder_reports_the_stage_without_dumping(player, stamp, reason, caplog):
    t = player.mvc_decoder_thread
    setattr(t, stamp, time.monotonic())
    check(player)
    check(player)
    assert caplog.text.count(reason) == 1 and not player.dumps
    assert 'video-audio=-296110ms' in caplog.text and 'sync_drops=147' in caplog.text
    # A previous warning must never postpone diagnosing a subsequent stall.
    setattr(t, stamp, time.monotonic() - 8)
    check(player)
    assert player.dumps == ['stacks', 'decoder']


def test_known_mode_transition_has_bounded_grace(player, caplog):
    switch = SimpleNamespace(last_change_ts=time.monotonic() - 8, creating=True)
    player.framepacking_window = SimpleNamespace(_display_switch=switch)
    check(player)
    assert 'display mode transition' in caplog.text and not player.dumps
    switch.last_change_ts -= 10
    check(player)
    assert player.dumps == ['stacks', 'decoder']


def test_no_progress_keeps_the_real_watchdog_even_if_stage_is_recent(player):
    player.mvc_decoder_thread._dbg_stage_ts = time.monotonic()
    check(player)
    check(player)
    assert player.dumps == ['stacks', 'decoder']
    player._last_watchdog_dump_ts -= 16
    check(player)
    assert player.dumps == ['stacks', 'decoder'] * 2


def test_stall_duration_starts_at_last_worker_progress(player, caplog, monkeypatch):
    monkeypatch.setattr(time, 'monotonic', lambda: 500.0)
    player._last_decoder_activity_ts = 269.0
    player.mvc_decoder_thread._last_sync_drop_ts = 492.0
    check(player)
    assert 'progress for 8.0s (no GUI frame for 231.0s)' in caplog.text


@pytest.mark.parametrize('flag', ['_stop_requested', '_is_paused', '_cleanup_in_progress'])
def test_pause_and_teardown_are_quiet(player, flag):
    setattr(player.mvc_decoder_thread, flag, True)
    check(player)
    assert not player.dumps


def test_startup_has_its_own_deadline(player):
    player._edge264_waiting_for_first_frame = True
    check(player)
    assert not player.dumps
