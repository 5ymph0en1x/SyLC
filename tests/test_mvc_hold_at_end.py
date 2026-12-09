# -*- coding: utf-8 -*-
"""The end of a disc in pause (range bar, 2026-12-09).

Moving the range bar's OUT to the end of a Blu-ray asked the native MVC
pipeline, in pause, for a picture the stream does not reach: the pre-roll met
the end of the stream first and the pipeline FINISHED playback ("MVC playback
finished", the player torn down to mpv). From then on no picture could come and
the bar's Export stayed grey. In pause, the end of the stream now keeps the last
picture and the decoder open; only playback reaching the end finishes it.

The real _run_native_pipeline on a model disc: a decoder that hands a picture
out `delay` access units after it was fed (a reorder delay), a ring, a demuxer
that lands on the key picture before the target. The loop runs on a Python
thread; the presenter is driven by hand; an emit is a list append."""

import threading
import time
from types import SimpleNamespace

import pytest

mvc = pytest.importorskip("sylc.mvc_decoder")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

FT = 1.0 / 24
_HOLD_ENV = getattr(mvc, 'HOLD_AT_END_ENV', 'SYLC_MVC_HOLD_AT_END')
N = 96          # pictures 0..95
KEY = 24


class _AU:
    nbytes = 1

    def __init__(self, n):
        self.n = n


class _Picture:
    def __init__(self, n):
        self.n = n


class _Decoder:
    def __init__(self, delay):
        self.delay, self.held, self.out, self.inited = delay, [], [], False

    def is_initialized(self):
        return self.inited

    def init(self, _threads):
        self.inited = True
        self.held.clear()
        self.out.clear()
        return True

    def close(self):
        self.inited = False

    def clear_abort(self):
        pass

    def decode_access_unit_pair(self, base, _dep):
        self.held.append(_Picture(base.n))
        while len(self.held) > self.delay:
            self.out.append(self.held.pop(0))
        return 0

    def get_frame(self):
        return (True, self.out.pop(0)) if self.out else (False, None)

    def bump_frames(self):
        self.out.extend(self.held)
        self.held.clear()

    def get_last_error(self):
        return ''


class _Ring:
    capacity = 48
    dropped = 0

    def __init__(self):
        self.items = []

    @property
    def size(self):
        return len(self.items)

    def clear(self):
        self.items.clear()

    def pop(self):
        if not self.items:
            return False, None, None, None, False, 0
        n = self.items.pop(0)
        return True, _AU(n), _AU(n), n * FT * 1000.0, n % KEY == 0, n


class _Demuxer:
    def __init__(self, count=N):
        self.count, self.pos, self.cue = count, 0, 0.0

    def get_video_info(self):
        return SimpleNamespace(hasMVC=True)

    def seek(self, ms):
        k = int(ms / 1000.0 / FT + 1e-6) // KEY * KEY
        self.pos = max(0, min(k, (self.count - 1) // KEY * KEY))
        self.cue = self.pos * FT * 1000.0
        return True

    def getLastCueTimestamp(self):
        return self.cue

    def read_next_into_ring(self, ring):
        if self.pos >= self.count:
            return False
        ring.items.append(self.pos)
        self.pos += 1
        return True

    def at_eof(self):
        return self.pos >= self.count


def _make(monkeypatch, delay=2, count=N):
    QApplication.instance() or QApplication([])
    saved = mvc.mvc_demuxer_cpp
    mvc.mvc_demuxer_cpp = None
    try:
        t = mvc.MVCDecoderThread("unused.ssif", None)
    finally:
        mvc.mvc_demuxer_cpp = saved
    t._native_decoder = _Decoder(delay)
    t._native_ring = _Ring()
    t.demuxer = _Demuxer(count)
    t._lookahead_scout = None
    t._ensure_presenter = lambda: None
    t._poll_subtitles = lambda: None
    t._deliver_pybind_frame = lambda f, _ts: t.presentation_queue.append(
        {'timestamp': f.n * FT, 'n': f.n})
    t.emitted = []
    t._emit_single_frame = lambda f: (t.emitted.append(f['n']),
                                      setattr(t, 'last_emitted_pts_ms', f['timestamp'] * 1000.0))
    t.target_frame_time = FT
    t._use_native_pipeline = True
    t.signals = []
    direct = Qt.ConnectionType.DirectConnection
    t.seekFinished.connect(lambda: t.signals.append('seekFinished'), direct)
    t.decodingFinished.connect(lambda: t.signals.append('decodingFinished'), direct)
    t.seekIDRFound.connect(lambda s: t.signals.append(('idr', round(s, 4))), direct)
    t.pause()
    t.arm_pause_exact()
    return t


@pytest.fixture
def make(monkeypatch):
    monkeypatch.delenv(mvc.PAUSE_EXACT_ENV, raising=False)
    monkeypatch.delenv(_HOLD_ENV, raising=False)
    made = []

    def build(**kw):
        t = _make(monkeypatch, **kw)
        th = threading.Thread(target=t._run_native_pipeline, daemon=True)
        made.append((t, th))
        return t, th
    yield build
    for t, th in made:
        t._stop_requested = True
        th.join(2.0)


def _wait(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def _present(t, until, timeout=3.0):
    """The presenter thread's work, by hand: serve until `until()`."""
    end = time.monotonic() + timeout
    while not until() and time.monotonic() < end:
        t._process_presentation_queue()
        time.sleep(0.002)


def test_a_seek_in_pause_past_the_last_picture_shows_it_and_playback_goes_on(make):
    t, th = make()
    t.seek((N + 1) * FT)                    # the bar's OUT at the end of a disc
    th.start()
    assert _wait(lambda: 'seekFinished' in t.signals)
    assert ('idr', round((N - 1) * FT, 4)) in t.signals      # the audio follows the landing
    _present(t, lambda: t.emitted)
    assert t.emitted == [N - 1]                              # the last picture
    time.sleep(0.2)
    assert 'decodingFinished' not in t.signals and th.is_alive()


def test_playing_on_from_the_end_finishes(make):
    t, th = make()
    t.seek((N + 1) * FT)
    th.start()
    assert _wait(lambda: 'seekFinished' in t.signals)
    _present(t, lambda: t.emitted)
    t.resume()
    th.join(5.0)
    assert 'decodingFinished' in t.signals and not th.is_alive()


def test_a_new_seek_from_the_end_shows_its_picture(make):
    t, th = make()
    t.seek((N + 1) * FT)
    th.start()
    assert _wait(lambda: 'seekFinished' in t.signals)
    _present(t, lambda: t.emitted)
    t.signals.clear()
    t.seek(50 * FT - 0.4 * FT)              # as pause_show aims it
    assert _wait(lambda: 'seekFinished' in t.signals)
    _present(t, lambda: len(t.emitted) > 1)
    assert t.emitted == [N - 1, 50]


def test_without_a_reorder_delay_the_landing_is_still_the_last_picture(make):
    # every picture came out during the pre-roll and was dropped: nothing is
    # left at the end of the stream -- the pipeline goes back for the last one
    t, th = make(delay=0)
    t.seek((N + 1) * FT)
    th.start()
    assert _wait(lambda: 'seekFinished' in t.signals)
    _present(t, lambda: t.emitted)
    assert t.emitted == [N - 1]
    time.sleep(0.2)
    assert 'decodingFinished' not in t.signals and th.is_alive()


def test_pausing_near_the_end_does_not_finish_playback(make):
    t, th = make(count=6)                   # fewer pictures than the queue holds
    th.start()
    time.sleep(1.0)                         # the old code finished after <= 0.5 s
    assert 'decodingFinished' not in t.signals and th.is_alive()


def test_the_switch_gives_back_the_old_end(make, monkeypatch):
    monkeypatch.setenv(_HOLD_ENV, '0')
    t, th = make()
    t.seek((N + 1) * FT)
    th.start()
    th.join(5.0)
    assert 'decodingFinished' in t.signals and 'seekFinished' not in t.signals


def test_without_a_seek_of_the_user_the_end_leaves_the_presenter_alone(make):
    # a pre-roll of the start (a resume position past the end), not a seek:
    # the presenter is not held off and may be serving -- the end must not
    # move its target under it (review, 2026-12-09)
    t, th = make()
    t.resume()                              # playing
    t.base_timestamp = (N + 1) * FT
    t._seek_target = 7.0                    # whatever the presenter holds
    th.start()
    th.join(5.0)
    assert t._seek_target == 7.0
    assert 'decodingFinished' in t.signals
