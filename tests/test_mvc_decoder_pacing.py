"""First tests for the MVC presenter: pacing decisions and the seek protocol.

mvc_decoder.py carries five years of measured fixes (V50 bulk-drop, V55 smooth
catch-up, V59 free-run, V61 settle gate, liquid pacing) and had zero tests.
These are characterization pins, not judgements: each assertion was first run
with a wrong expected value to prove it bites, then set to the behavior the
code actually exhibits today.  The seams are the real MVCDecoderThread object
(full __init__, native pipeline disabled) with _process_presentation_queue and
seek() driven directly -- no decode, no media, no Qt event loop, no presenter
thread.  _emit_single_frame is shadowed per-instance so an emit is a list
append instead of a Qt signal.
"""

import time

import pytest

mvc = pytest.importorskip("sylc.mvc_decoder")

from PySide6.QtWidgets import QApplication


@pytest.fixture
def thread():
    # A full QApplication, never QCoreApplication: this file can be the first
    # in the suite to create the process-wide Qt instance, and every widget
    # test after it does `QApplication.instance() or QApplication([])` -- a
    # QCoreApplication planted here would be found and reused, and building a
    # QWidget under a non-GUI application dies as an uncatchable fast-fail
    # (0xC0000409), not a Python error.
    QApplication.instance() or QApplication([])
    # The native ring/decoder are irrelevant to pacing and would allocate real
    # C++ objects in __init__; swap the module handle out for construction only.
    saved = mvc.mvc_demuxer_cpp
    mvc.mvc_demuxer_cpp = None
    try:
        t = mvc.MVCDecoderThread("unused.ssif", None)
    finally:
        mvc.mvc_demuxer_cpp = saved
    t.emitted = []
    t._emit_single_frame = t.emitted.append   # instance shadow, fake over mock
    return t


def _live_audio(thread, seconds):
    """A clock reading `seconds` pushed just now (extrapolation ~0)."""
    now = time.time()
    thread._external_audio_clock = seconds
    thread._external_audio_clock_value_ts = now
    thread._external_audio_clock_update_ts = now


def _due(thread):
    """Put the schedule 1.5 frame periods in the past: due, but not so late
    that the post-emit stall-resync (>1 period behind) snaps the phase."""
    thread._last_display_time = time.time() - 1.5 * thread.target_frame_time


def _steady_playback(thread):
    """Mid-play state: startup grace (30 frames) over, seek gates open."""
    thread._first_frame_after_seek = False
    thread._waiting_for_audio_edge = False
    thread._v12_frames_emitted = 30
    _due(thread)


# --- pacing: when to present, drop, ease, hold ---------------------------


def test_no_frame_is_presented_before_its_slot(thread):
    """A queued frame whose period has not elapsed is neither shown nor lost."""
    _steady_playback(thread)
    thread._last_display_time = time.time()      # just displayed one
    frame = {'timestamp': 10.0}
    thread.presentation_queue.append(frame)
    thread._process_presentation_queue()
    assert thread.emitted == []
    assert list(thread.presentation_queue) == [frame]


def test_steady_playback_advances_the_schedule_by_the_period(thread):
    """Velvet #9: the schedule advances BY the period, not TO now, so per-cycle
    overhead cannot accumulate into drift (which ended in bulk-drops)."""
    _steady_playback(thread)
    _live_audio(thread, 10.0)
    before = time.time() - 1.5 * thread.target_frame_time
    thread._last_display_time = before
    frame = {'timestamp': 10.0}                  # in sync with the clock
    thread.presentation_queue.append(frame)
    thread._process_presentation_queue()
    assert thread.emitted == [frame]
    assert thread._last_display_time == pytest.approx(
        before + thread.target_frame_time, abs=1e-9)


def test_a_late_backlog_is_dropped_in_one_pass_and_the_cycle_still_emits(thread):
    """V50 + V55: all consecutive >120ms-late frames go in one pop-loop, and the
    now-in-sync front frame is shown THIS cycle -- catch-up without an emit gap."""
    _steady_playback(thread)
    _live_audio(thread, 10.0)
    stale = [{'timestamp': ts} for ts in (9.5, 9.6, 9.7)]
    synced = {'timestamp': 10.0}
    thread.presentation_queue.extend(stale + [synced])
    thread._process_presentation_queue()
    assert thread.emitted == [synced]
    assert len(thread.presentation_queue) == 0
    assert thread._sync_drops == 3


def test_large_clock_discontinuity_identifies_the_jumping_clock(thread, caplog):
    """Reproduce the empty presentation queue from issue #3."""
    _steady_playback(thread)
    thread._feature_segments = [{}, {}]
    _live_audio(thread, 534.0)
    thread.presentation_queue.append({'timestamp': 534.0})
    thread._process_presentation_queue()
    _due(thread)
    _live_audio(thread, 830.5)
    thread.presentation_queue.extend({'timestamp': pts} for pts in (534.04, 534.08, 534.12))
    thread._process_presentation_queue()
    assert thread._sync_drops == 3 and not thread.presentation_queue
    assert thread._last_sync_drop_ts > 0 and len(thread.emitted) == 1
    assert 'video 534.000 -> 534.040s' in caplog.text
    assert 'mpv raw 830.500s' in caplog.text
    assert thread._sync_sample[0] - thread._sync_sample[1] < -296
    thread.seek(1200)
    assert thread._sync_sample is None


def test_an_early_frame_is_eased_not_frozen_when_liquid_pacing_is_on(thread):
    """Liquid pacing: +150..350ms ahead emits anyway and stretches the next
    interval, capped at 12ms; the stretch is one-shot (consumed, then zero)."""
    _steady_playback(thread)
    _live_audio(thread, 10.0)
    thread._liquid_pacing = True
    before = time.time() - 1.5 * thread.target_frame_time
    thread._last_display_time = before
    frame = {'timestamp': 10.25}                 # 250ms ahead of audio
    thread.presentation_queue.append(frame)
    thread._process_presentation_queue()
    assert thread.emitted == [frame]
    assert thread._last_display_time == pytest.approx(
        before + thread.target_frame_time + 0.012, abs=1e-4)
    assert thread._liquid_stretch == 0.0


def test_an_early_frame_is_held_at_the_front_when_liquid_pacing_is_off(thread):
    """Legacy hard hold (SYLC_LIQUID=0): the early frame goes back to the FRONT
    of the queue, nothing is emitted, and the hold timer is armed."""
    _steady_playback(thread)
    _live_audio(thread, 10.0)
    thread._liquid_pacing = False
    frame = {'timestamp': 10.25}
    thread.presentation_queue.append(frame)
    thread._process_presentation_queue()
    assert thread.emitted == []
    assert thread.presentation_queue[0] is frame
    assert thread._v12_hold_start is not None


def test_a_hold_that_times_out_enters_freerun_and_still_emits(thread):
    """V59: 0.6s of holding against a clock that never catches up means the
    clock is stale -- stop trusting it (free-run) and make forward progress."""
    _steady_playback(thread)
    _live_audio(thread, 10.0)
    thread._liquid_pacing = False
    thread._v12_hold_start = time.time() - 1.0   # held for 1s > 0.6s cap
    frame = {'timestamp': 10.25}
    thread.presentation_queue.append(frame)
    thread._process_presentation_queue()
    assert thread._v12_audio_stale_freerun is True
    assert thread.emitted == [frame]
    assert thread._v12_freerun_audio0 == 10.0    # baseline = RAW clock (V61)


def test_freerun_ignores_the_dead_clock_and_keeps_emitting(thread):
    """V59: in free-run an 'early' frame is emitted wall-paced; sync stays off
    until the RAW clock value actually moves (extrapolation must not fake it)."""
    _steady_playback(thread)
    _live_audio(thread, 10.0)
    thread._v12_audio_stale_freerun = True
    thread._v12_freerun_audio0 = 10.0            # raw value has not moved
    frame = {'timestamp': 10.25}                 # would hold if sync were live
    thread.presentation_queue.append(frame)
    thread._process_presentation_queue()
    assert thread.emitted == [frame]
    assert thread._v12_audio_stale_freerun is True


# --- seek: request, flush ordering, show-and-hold resume ------------------


def test_seek_arms_the_request_and_the_audio_gate_in_one_shot(thread):
    """V7b Fire-on-Sight: one seek() call arms the decode-side request AND the
    presenter-side show-and-hold gate, with a fresh gate timeout."""
    thread._first_frame_after_seek = False       # so the re-arm is observable
    thread.seek(42.0)
    assert thread._seek_requested is True
    assert thread._seek_target == 42.0
    assert thread._first_frame_after_seek is True
    assert thread._waiting_for_audio_edge is True
    assert thread._sync_pending is True
    assert time.time() - thread._audio_gate_timeout_start < 1.0


def test_a_seek_during_a_seek_only_replaces_the_pending_target(thread):
    """Rapid-fire seeks while one is in progress keep ONLY the latest target
    and do not re-arm the request or the audio gate mid-flush.  (The full
    re-arm happens when the pending target is ADOPTED at the end of the
    running seek -- pinned by the chained-seek test below.)"""
    thread._seek_in_progress = True
    thread.seek(77.0)
    thread.seek(88.0)
    assert thread._pending_seek_target == 88.0
    assert thread._seek_requested is False
    assert thread._waiting_for_audio_edge is False


def test_a_chained_seek_gets_a_fresh_gate_budget_and_first_frame(thread):
    """The pending-target pickup must re-arm EVERYTHING a fresh seek() arms.
    Before 2026-08-09 it re-set only request/target, so a coalesced seek
    inherited the FIRST seek's partially burned 5 s audio-gate budget
    (sustained scrubbing could force-release into catch-up) and, when the
    presenter had emitted during the stabilization sleep, resumed without
    the immediate first-frame feedback."""
    thread.seek(10.0)
    thread._seek_in_progress = True              # now being serviced
    thread.seek(20.0)                            # coalesces while in progress
    # Mid-seek reality: first frame already shown, budget nearly burned.
    thread._first_frame_after_seek = False
    thread._waiting_for_audio_edge = False
    thread._audio_gate_timeout_start = time.time() - 4.9
    thread._audio_gate_near_since = 123.0
    thread._sync_pending = False
    thread._valid_frames_received = 17
    assert thread._release_or_chain_seek(False) is True
    assert thread._seek_requested is True
    assert thread._seek_target == 20.0
    assert thread._pending_seek_target is None
    assert thread._first_frame_after_seek is True
    assert thread._waiting_for_audio_edge is True
    assert time.time() - thread._audio_gate_timeout_start < 1.0  # fresh budget
    assert thread._audio_gate_near_since is None
    assert thread._sync_pending is True
    assert thread._valid_frames_received == 0


def test_releasing_with_no_pending_seek_just_ends_seek_mode(thread):
    """The other half of the handoff: nothing queued means seek mode ends and
    the caller does NOT restart its decode iteration."""
    thread._seek_in_progress = True
    assert thread._release_or_chain_seek(False) is False
    assert thread._seek_in_progress is False


def test_the_presenter_freezes_the_instant_a_seek_is_requested(thread):
    """Flush ordering: from _seek_requested until _seek_in_progress clears, the
    presenter must not consume frames -- they belong to the flush, and emitting
    one would show pre-seek content after the jump."""
    _steady_playback(thread)
    _live_audio(thread, 10.0)
    frame = {'timestamp': 10.0}
    thread.presentation_queue.append(frame)

    thread._seek_requested = True                # GUI phase
    thread._process_presentation_queue()
    assert thread.emitted == []
    assert list(thread.presentation_queue) == [frame]

    thread._seek_requested = False               # decoder phase
    thread._seek_in_progress = True
    _due(thread)
    thread._process_presentation_queue()
    assert thread.emitted == []
    assert list(thread.presentation_queue) == [frame]


def test_resume_shows_exactly_one_frame_then_holds_for_audio(thread):
    """V7b Show & Hold: after the flush completes, the first due cycle emits one
    frame for instant visual feedback; the next cycles hold (audio silent)."""
    thread.seek(42.0)
    thread._seek_requested = False               # the decode thread took it...
    thread._seek_in_progress = False             # ...and finished the flush
    first = {'timestamp': 42.0}
    second = {'timestamp': 42.042}
    thread.presentation_queue.extend([first, second])

    _due(thread)
    thread._process_presentation_queue()
    assert thread.emitted == [first]
    assert thread._first_frame_after_seek is False

    _due(thread)                                 # force another due cycle
    thread._process_presentation_queue()
    assert thread.emitted == [first]             # still just the one
    assert thread._waiting_for_audio_edge is True
    assert list(thread.presentation_queue) == [second]


def test_audio_near_the_seek_base_does_not_release_the_gate_by_itself(thread):
    """V61 settle: mpv reports position BEFORE audio flows, so proximity to the
    IDR base only STARTS the 250ms settle timer -- it must not release yet."""
    thread.seek(42.0)
    thread._seek_requested = False
    thread._first_frame_after_seek = False       # first frame already shown
    thread.base_timestamp = 42.0                 # decoder landed on this IDR
    thread._external_audio_clock = 42.1          # near base, freshly reported
    frame = {'timestamp': 42.0}
    thread.presentation_queue.append(frame)

    _due(thread)
    thread._process_presentation_queue()
    assert thread.emitted == []
    assert thread._audio_gate_near_since is not None
    assert thread._waiting_for_audio_edge is True

    _due(thread)                                 # well inside the 250ms settle
    thread._process_presentation_queue()
    assert thread.emitted == []


def test_the_gate_timeout_force_releases_video_into_catchup(thread):
    """V38/V61: 5s with a stale clock (>5s from base) must not hold forever --
    the gate opens without audio and catch-up mode is flagged."""
    thread.seek(42.0)
    thread._seek_requested = False
    thread._first_frame_after_seek = False
    thread.base_timestamp = 42.0
    thread._external_audio_clock = 0.0           # dead audio, 42s from base
    thread._audio_gate_timeout_start = time.time() - 5.5
    frame = {'timestamp': 42.0}
    thread.presentation_queue.append(frame)

    _due(thread)
    thread._process_presentation_queue()
    assert thread.emitted == [frame]
    assert thread._waiting_for_audio_edge is False
    assert thread._catchup_mode is True
