# -*- coding: utf-8 -*-
"""Lot 5, task 2: the MVC presenter shows an exact picture in pause.

Same seam as tests/test_mvc_decoder_pacing.py: the real MVCDecoderThread
(native pipeline off), _process_presentation_queue driven directly, the
presentation queue filled by hand, an emit is a list append."""

import pytest

mvc = pytest.importorskip("sylc.mvc_decoder")

from PySide6.QtWidgets import QApplication

FT = 1.0 / 24


@pytest.fixture
def thread(monkeypatch):
    monkeypatch.delenv(mvc.PAUSE_EXACT_ENV, raising=False)
    QApplication.instance() or QApplication([])
    saved = mvc.mvc_demuxer_cpp
    mvc.mvc_demuxer_cpp = None
    try:
        t = mvc.MVCDecoderThread("unused.ssif", None)
    finally:
        mvc.mvc_demuxer_cpp = saved
    t.emitted = []
    t._emit_single_frame = lambda f: (t.emitted.append(f), setattr(t, 'last_emitted_pts_ms',
                                                                    f['timestamp'] * 1000.0))
    t.target_frame_time = FT
    t._use_native_pipeline = True     # the exact pause is the native pipeline's
    t.pause()
    t.arm_pause_exact()               # a pause gesture of the user
    return t


def _frames(first, last):
    return [{'timestamp': k * FT, 'n': k} for k in range(first, last + 1)]


def _queue(t, first, last):
    t.presentation_queue.clear()
    t.presentation_queue.extend(_frames(first, last))


def _shown(t):
    return [f['n'] for f in t.emitted]


def _seek_done(t, target_s, first, last):
    """seek() as the UI calls it, then the pipeline's side of it: the seek
    served, the queue refilled from the landing (here a key picture before)."""
    t.seek(target_s)
    t._seek_requested = t._seek_in_progress = False
    _queue(t, first, last)


def test_a_seek_in_pause_shows_the_picture_at_the_mark(thread):
    _seek_done(thread, 50 * FT, 48, 70)
    thread._process_presentation_queue()
    assert _shown(thread) == [50]
    thread._process_presentation_queue()
    assert _shown(thread) == [50]          # held: nothing else in pause


def test_stepping_forward_shows_the_next_picture(thread):
    _seek_done(thread, 50 * FT, 48, 70)
    thread._process_presentation_queue()
    thread.step_frame(+1)
    thread._process_presentation_queue()
    thread.step_frame(+1)
    thread._process_presentation_queue()
    assert _shown(thread) == [50, 51, 52]


def test_stepping_back_is_a_seek_of_the_player_not_of_the_presenter(thread):
    # a seek outside the seek queue resumed playback (review C1): the mixin
    # sends the step back through the queue; the presenter shows its landing
    _seek_done(thread, 50 * FT, 48, 70)
    thread._process_presentation_queue()
    thread.step_frame(-1)
    thread._process_presentation_queue()
    assert not thread._seek_requested
    _seek_done(thread, 49 * FT, 48, 70)         # the queue's seek, landed on 48
    thread._process_presentation_queue()
    assert _shown(thread) == [50, 49]




def test_forward_with_nothing_decoded_waits(thread):
    _seek_done(thread, 50 * FT, 48, 50)
    thread._process_presentation_queue()
    thread.step_frame(+1)
    thread._process_presentation_queue()        # queue empty: wait, show nothing false
    assert _shown(thread) == [50]
    thread.presentation_queue.extend(_frames(51, 51))
    thread._process_presentation_queue()
    assert _shown(thread) == [50, 51]


def test_the_switch_gives_back_the_old_pause(thread, monkeypatch):
    monkeypatch.setenv(mvc.PAUSE_EXACT_ENV, '0')
    _seek_done(thread, 50 * FT, 48, 70)
    thread._process_presentation_queue()
    thread.step_frame(+1)
    thread._process_presentation_queue()
    assert _shown(thread) == []


# ---- final review ----------------------------------------------------------
def test_a_pause_nobody_asked_for_keeps_the_old_presenter(thread):
    # every seek made while playing goes through a technical pause (review I5)
    thread._pause_armed = False
    _seek_done(thread, 50 * FT, 48, 70)
    thread._process_presentation_queue()
    assert _shown(thread) == []


def test_the_old_pipeline_keeps_the_old_pause(thread):
    thread._use_native_pipeline = False          # it never decodes in pause (review I3)
    _seek_done(thread, 50 * FT, 48, 70)
    thread._process_presentation_queue()
    assert _shown(thread) == []


def test_resuming_forgets_a_step_not_served(thread):
    _seek_done(thread, 50 * FT, 48, 50)
    thread._process_presentation_queue()
    thread.step_frame(+1)
    thread._process_presentation_queue()         # nothing decoded after 50 yet
    thread.resume()
    thread.pause()
    thread.presentation_queue.extend(_frames(51, 51))
    thread._process_presentation_queue()
    assert _shown(thread) == [50]                # (review M7)


def test_steps_in_a_burst_all_count(thread):
    _seek_done(thread, 50 * FT, 48, 70)
    thread._process_presentation_queue()
    for _ in range(3):
        thread.step_frame(+1)
    for _ in range(4):
        thread._process_presentation_queue()
    assert _shown(thread)[-1] == 53
