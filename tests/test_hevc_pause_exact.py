# -*- coding: utf-8 -*-
"""Lot 5, task 1: the native HEVC thread shows an exact picture in pause.

The real run loop, on a model source: pictures numbered by their Y value, a
key picture every 12, a seek that lands on the key picture before the target
(or, like a transport stream, some time after it)."""

import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt

from sylc import hevc_decode_thread as hd

FT = 1000.0 / 24          # ms per picture
N = 120
KEY = 12


class _Source:
    def __init__(self, land_late_ms=0.0):
        self.pos = 0
        self.failed = False
        self.land_late_ms = land_late_ms
        self.seeks = []

    def _picture(self, k):
        y = np.full((16, 16), k % 251, np.uint8)
        uv = np.full((8, 8), k // 251, np.uint8)
        return (y, uv, uv.copy()), k * FT

    def read_frame(self):
        if self.pos >= N:
            return None
        k, self.pos = self.pos, self.pos + 1
        return self._picture(k)

    def seek(self, ms):
        self.seeks.append(ms)
        want = max(0.0, ms + self.land_late_ms)
        k = int(want // FT + 1e-6)
        if self.land_late_ms:
            k = min(N - 1, -(-k // KEY) * KEY)          # next key picture
        else:
            k = (k // KEY) * KEY                         # key picture before
        self.pos = k
        return True

    def has_subtitle_data(self):
        return False


@pytest.mark.parametrize('mode', ['sbs', 'mvhevc'])
def test_pause_seek_and_step_use_movie_time_with_offset_container_pts(mode):
    class OffsetSource(_Source):
        timeline_origin_ms = 600_000

        def _picture(self, k):
            planes, pts = super()._picture(k)
            return planes, pts + self.timeline_origin_ms

        def read_view_pair(self):
            frame = self.read_frame()
            if frame is not None:
                planes, pts = frame
                return planes, planes, pts

    r = _Run(OffsetSource(), mode=mode)
    try:
        r.t.seek_to(50 * FT)
        assert r.wait(1) == (50, pytest.approx(50 * FT))
        assert r.t.last_emitted_pts_ms == pytest.approx(50 * FT)
        r.t.step_frame(-1)
        assert r.wait(2) == (49, pytest.approx(49 * FT))
    finally:
        r.stop()


@pytest.mark.parametrize('refused', [True, False])
def test_pause_landing_stops_on_seek_refusal_or_stop_during_decode(refused):
    from collections import deque
    src = _Source()
    t = hd.HevcDecodeThread()
    t.configure(src, mode=None, half=False, inverted=False, start_paused=True)
    if refused:
        src.seek = lambda ms: False

    def ingest(pair):
        t.request_stop()
        return pair

    assert t._pause_land(('at', 50 * FT), deque(), ingest) is None
    assert t.last_emitted_pts_ms is None
    assert src.pos == (0 if refused else 49)   # seek to key 48, read once


def test_subtitles_share_the_movie_clock_with_the_displayed_picture():
    src = _Source()
    src.timeline_origin_ms = 600_000
    blocks = [{'data': b'pgs', 'timestampMs': 601_250}]
    src.has_subtitle_data = lambda: bool(blocks)
    src.read_subtitle_block = lambda: (True, blocks.pop())
    t = hd.HevcDecodeThread()
    t.configure(src, mode=None, half=False, inverted=False)
    shown = []
    t.pgsDataReady.connect(lambda data, stamp: shown.append((data, stamp)))
    t._poll_subtitles()
    assert shown == [(b'pgs', 1.25)]


class _Run:
    def __init__(self, source, paused=True, armed=True, mode=None):
        self.t = hd.HevcDecodeThread()
        self.t.configure(source, mode=mode, half=False, inverted=False, start_paused=paused,
                         require_master_clock=False, bounded_delivery=False)
        self.t.set_paused(paused)
        if armed:
            self.t.arm_pause_exact()       # a pause gesture of the user (lot 5 review)
        self.shown, self.positions = [], []
        # the loop runs on a Python thread with no Qt event loop: direct calls
        direct = Qt.ConnectionType.DirectConnection
        self.t.frameYUVTimedReady.connect(
            lambda left, _r, pts: self.shown.append((int(left[0][0, 0]), float(pts))), direct)
        self.t.positionChanged.connect(lambda s: self.positions.append(s), direct)
        self.th = threading.Thread(target=self.t.run, daemon=True)
        self.th.start()

    def wait(self, count, timeout=3.0):
        end = time.monotonic() + timeout
        while len(self.shown) < count and time.monotonic() < end:
            time.sleep(0.005)
        return self.shown[-1] if self.shown else None

    def stop(self):
        self.t._stop = True
        self.th.join(2.0)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.delenv(hd.PAUSE_EXACT_ENV, raising=False)
    runs = []

    def make(paused=True, armed=True, **kw):
        r = _Run(_Source(**kw), paused=paused, armed=armed)
        runs.append(r)
        return r
    yield make
    for r in runs:
        r.stop()


def test_going_to_a_picture_in_pause_shows_that_picture(run):
    r = run()
    r.t.seek_to(50 * FT)
    assert r.wait(1) == (50, pytest.approx(50 * FT))
    assert r.positions[-1] == pytest.approx(50 * FT / 1000.0)


def test_a_seek_that_lands_late_still_shows_the_picture(run):
    r = run(land_late_ms=500.0)
    r.t.seek_to(50 * FT)
    assert r.wait(1)[0] == 50


def test_stepping_forward_and_back(run):
    r = run()
    r.t.seek_to(50 * FT)
    r.wait(1)
    r.t.step_frame(+1)
    assert r.wait(2)[0] == 51
    r.t.step_frame(+1)
    assert r.wait(3)[0] == 52
    r.t.step_frame(-1)
    assert r.wait(4)[0] == 51
    r.t.step_frame(-1)
    assert r.wait(5)[0] == 50
    r.t.step_frame(-1)
    assert r.wait(6)[0] == 49                 # across a key picture (48)


def test_a_hundred_steps_equal_a_jump_of_a_hundred(run):
    r = run()
    r.t.seek_to(5 * FT)
    r.wait(1)
    for k in range(100):
        r.t.step_frame(+1)
        r.wait(k + 2)
    assert r.shown[-1][0] == 105
    assert [s[0] for s in r.shown] == list(range(5, 106))


def test_back_from_the_first_picture_stays_on_it(run):
    r = run()
    r.t.seek_to(0.0)
    r.wait(1)
    r.t.step_frame(-1)
    time.sleep(0.2)
    assert [s[0] for s in r.shown] in ([0], [0, 0])


def test_forward_at_the_last_picture_shows_nothing_false(run):
    r = run()
    r.t.seek_to((N - 1) * FT)
    assert r.wait(1)[0] == N - 1
    r.t.step_frame(+1)
    time.sleep(0.2)
    assert [s[0] for s in r.shown] == [N - 1]


def test_a_burst_of_requests_ends_on_the_last(run):
    r = run()
    r.t.seek_to(30 * FT)
    r.t.seek_to(70 * FT)
    r.t.seek_to(90 * FT)
    end = time.monotonic() + 3
    while (not r.shown or r.shown[-1][0] != 90) and time.monotonic() < end:
        time.sleep(0.005)
    assert r.shown[-1] == (90, pytest.approx(90 * FT))
    assert all(abs(pts - k * FT) < 1e-6 for k, pts in r.shown)   # every one dated right


def test_the_switch_gives_back_the_old_pause(run, monkeypatch):
    monkeypatch.setenv(hd.PAUSE_EXACT_ENV, '0')
    r = run()
    r.t.seek_to(50 * FT)
    r.t.step_frame(+1)
    time.sleep(0.2)
    assert r.shown == []                       # nothing refreshed, as before


# ---- final review ----------------------------------------------------------
def test_a_seek_in_a_pause_nobody_asked_for_is_an_ordinary_seek(run):
    # the seek queue pauses the decoder around every seek made while playing:
    # that must stay the old code (review I5)
    r = run(armed=False)
    r.t.seek_to(50 * FT)
    time.sleep(0.2)
    assert r.shown == [] and r.t._src.seeks == [pytest.approx(50 * FT)]   # old code: moved, not shown


def test_the_first_step_after_pausing_playback_is_the_next_picture(run):
    r = run(paused=False, armed=False)
    r.wait(4)
    r.t.set_paused(True)
    time.sleep(0.15)
    last = r.shown[-1][0]
    r.t.arm_pause_exact()
    r.t.step_frame(+1)
    end = time.monotonic() + 2
    while r.shown[-1][0] == last and time.monotonic() < end:
        time.sleep(0.005)
    assert r.shown[-1][0] == last + 1          # not last + 2 (review I1)


def test_steps_in_a_burst_all_count(run):
    r = run()
    r.t.seek_to(20 * FT)
    r.wait(1)
    for _ in range(5):
        r.t.step_frame(+1)
    end = time.monotonic() + 2
    while r.shown[-1][0] != 25 and time.monotonic() < end:
        time.sleep(0.005)
    assert r.shown[-1][0] == 25
    for _ in range(3):
        r.t.step_frame(-1)
    end = time.monotonic() + 2
    while r.shown[-1][0] != 22 and time.monotonic() < end:
        time.sleep(0.005)
    assert r.shown[-1][0] == 22


# ---- range bar hardening (2026-12-09): the bar asks whether a picture is on its way
class _GatedSource(_Source):
    """A seek that waits for the test (a disc seeking backwards)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.gate = threading.Event()

    def seek(self, ms):
        self.seeks.append(ms)
        self.gate.wait(3.0)
        return super().seek(ms)


def _until(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.005)
    return cond()


def test_a_picture_asked_for_in_pause_is_on_its_way_until_shown(monkeypatch):
    monkeypatch.delenv(hd.PAUSE_EXACT_ENV, raising=False)
    src = _GatedSource()
    r = _Run(src)
    try:
        assert r.t.pause_busy() is False
        r.t.seek_to(50 * FT)
        assert r.t.pause_busy() is True             # asked, not taken yet
        assert _until(lambda: src.seeks)            # taken: the thread is seeking
        assert r.t.pause_busy() is True
        src.gate.set()
        assert r.wait(1)[0] == 50
        assert _until(lambda: r.t.pause_busy() is False)
    finally:
        src.gate.set()
        r.stop()


def test_past_the_last_picture_the_landing_is_the_last_and_the_thread_is_free(run):
    r = run()
    r.t.seek_to((N + 5) * FT)
    assert r.wait(1)[0] == N - 1
    assert _until(lambda: r.t.pause_busy() is False)
