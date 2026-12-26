# -*- coding: utf-8 -*-
"""A source that is slow to open never freezes the player.

On 2026-12-19 the player stopped answering for 36 s while a Blu-ray 3D was
being opened, and Windows closed it ("Application Hang"). The native demuxers
read the disc in open() and seek() while holding Python's global lock: the
thread reading was the decoder's, yet nothing else could run, the window
included. The logs kept show the same silence, 38 to 42 s, at six cold
openings of a disc before that day.

A slow disc is made here with an opportunistic lock: another process holds
the file, and Windows makes whoever opens it wait until that process lets go.
"""

import os
import subprocess
import sys
import threading
import time

import pytest

from tests.test_disc_demuxer_end_of_file import (
    BASE_PID, COUNT, DEP_PID, FIRST_PTS, TICKS, _base_unit, _dep_unit, _Muxer,
    _native_module, _read_all, _write_disc)


HOLDER = r'''
import ctypes, sys, time
from ctypes import wintypes
k = ctypes.WinDLL("kernel32", use_last_error=True)
class Overlapped(ctypes.Structure):
    _fields_ = [("a", ctypes.c_void_p), ("b", ctypes.c_void_p),
                ("c", wintypes.DWORD), ("d", wintypes.DWORD), ("event", wintypes.HANDLE)]
k.CreateFileW.restype = wintypes.HANDLE
k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
k.CreateEventW.restype = wintypes.HANDLE
k.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                              ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
k.CloseHandle.argtypes = [wintypes.HANDLE]
handle = k.CreateFileW(sys.argv[1], 0x80000000, 7, None, 3, 0x40000000, None)
wait = Overlapped(); wait.event = k.CreateEventW(None, True, False, None)
k.DeviceIoControl(handle, 0x00090008, None, 0, None, 0, None, ctypes.byref(wait))  # batch lock
print("held" if ctypes.get_last_error() == 997 else "refused", flush=True)
asked = k.WaitForSingleObject(wait.event, 20000) == 0       # somebody is opening the file
print("asked" if asked else "nobody", flush=True)
time.sleep(float(sys.argv[2]))
k.CloseHandle(handle)
'''


class _SlowFile:
    """The next opening of `path` takes `seconds`."""

    def __init__(self, path, seconds):
        self._process = subprocess.Popen(
            [sys.executable, "-c", HOLDER, str(path), str(seconds)],
            stdout=subprocess.PIPE, text=True)
        if self._process.stdout.readline().strip() != "held":
            self._process.wait(10)
            pytest.skip("this volume gives no opportunistic lock")

    def wait_until_asked(self):
        assert self._process.stdout.readline().strip() == "asked"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._process.kill()
        self._process.wait(10)
        self._process.stdout.close()


def _beside(work):
    """Runs `work` on a thread; returns (its result, how long it took, the
    longest time this thread could not run meanwhile)."""
    result, span = [], []

    def run():
        start = time.perf_counter()
        result.append(work())
        span.append(time.perf_counter() - start)

    thread = threading.Thread(target=run, daemon=True)
    last = time.perf_counter()
    longest = 0.0
    thread.start()
    while thread.is_alive():
        time.sleep(0.002)
        now = time.perf_counter()
        longest = max(longest, now - last)
        last = now
    return result[0], span[0], longest


@pytest.mark.parametrize("demuxer, name", [
    ("MVCSSIFDemuxer", "00001.ssif"),
    ("MVCM2TSDemuxer", "00001.m2ts"),
    ("MVCMatroskaDemuxer", "film.mkv"),
    ("MVCDemuxer", "film.mkv"),
])
def test_the_player_keeps_running_while_a_source_opens(tmp_path, demuxer, name):
    native = _native_module()
    path = tmp_path / name
    path.write_bytes(b"\x00" * (2 * 1024 * 1024))     # what is in it does not matter here
    source = getattr(native, demuxer)()
    with _SlowFile(path, 0.8):
        _, took, frozen = _beside(lambda: source.open(str(path)))
    assert took > 0.7                       # it did have to wait
    assert frozen < 0.35, f"nothing else ran for {frozen:.2f} s of {took:.2f} s"


def test_the_player_keeps_running_while_a_source_seeks(tmp_path):
    """A seek without an index probes the file: on a disc, seconds of reading."""
    native = _native_module()
    mux = _Muxer()
    mux.tables([(BASE_PID, 0x1B)])
    for index in range(4):
        pts = FIRST_PTS + TICKS * (index + 1)
        mux.pes(BASE_PID, pts, pts - TICKS, _base_unit(index, index == 0, 400))
    nothing = b"\x00\x00\x00\x00" + b"\x47\x1F\xFF\x10" + b"\xFF" * 184       # null packets
    path = tmp_path / "00001.m2ts"
    with open(path, "wb") as out:
        out.write(mux.out)
        for _ in range(160):
            out.write(nothing * 5461)                                        # 1 MB
    source = native.MVCM2TSDemuxer()
    assert source.open(str(path))
    source.set_external_duration_ms(3600 * 1000)
    _read_all(source, limit=1)                        # where the stream's clock starts
    _, took, frozen = _beside(lambda: source.seek(1800 * 1000))
    source.close()
    assert took > 0.1
    assert frozen < took / 3, f"nothing else ran for {frozen:.2f} s of {took:.2f} s"


def test_an_opening_can_be_given_up(tmp_path):
    """Stopping the player does not wait for the rest of a slow opening."""
    native = _native_module()
    ssif, _, _ = _write_disc(tmp_path, COUNT, False)
    source = native.MVCSSIFDemuxer()
    with _SlowFile(ssif, 0.5) as slow:
        opened = []
        thread = threading.Thread(target=lambda: opened.append(source.open(str(ssif))), daemon=True)
        thread.start()
        slow.wait_until_asked()
        source.request_abort()
        thread.join(10)
    assert opened == [False]
    assert source.open(str(ssif))                     # and it does not linger
    assert len(_read_all(source)) == COUNT
    source.close()


@pytest.mark.parametrize("two_files", [False, True], ids=["interleaved", "two-files"])
def test_subtitles_chosen_while_a_source_opens_are_kept(tmp_path, two_files):
    """The interface can now choose subtitles while the decoder's thread is
    still opening the disc: the choice must reach the demuxer whole."""
    native = _native_module()
    ssif, base, dep = _write_disc(tmp_path, COUNT, False)
    pid = 0x1200
    for path, views in ((ssif, 2), (base, 1)):
        mux = _Muxer()
        mux.tables([(BASE_PID, 0x1B), (pid, 0x90)] + ([(DEP_PID, 0x20)] if views == 2 else []))
        for index in range(COUNT):
            pts = FIRST_PTS + TICKS * (index + 1)
            if views == 2:
                mux.pes(DEP_PID, pts, pts - TICKS, _dep_unit(index, index == 0, 3000))
            mux.pes(BASE_PID, pts, pts - TICKS, _base_unit(index, index == 0, 28000))
            mux.pes(pid, pts, pts - TICKS, b"words%03d" % index)
        path.write_bytes(mux.out)
    source = native.MVCSSIFDemuxer()
    if two_files:
        slow_path, work = base, lambda: source.open_dual(str(base), str(dep))
    else:
        slow_path, work = ssif, lambda: source.open(str(ssif))
    with _SlowFile(slow_path, 0.5) as slow:
        opened = []
        thread = threading.Thread(target=lambda: opened.append(work()), daemon=True)
        thread.start()
        slow.wait_until_asked()
        source.set_subtitle_pid(pid)
        thread.join(10)
    assert opened == [True]
    _read_all(source)
    words = []
    while source.has_subtitle_data():
        words.append(bytes(source.read_subtitle_block()[1]["data"]))
    source.close()
    assert len(words) >= COUNT - 2
    assert words[0] == b"words000"


# ---- the decoder's thread and the player around it ----

class _Clip:
    """What SequenceDemuxer and the decoder's thread need of a demuxer."""

    def __init__(self, on_open=None, opens=True):
        self.on_open, self.opens, self.calls = on_open, opens, []

    def open(self, _path):
        if self.on_open:
            self.on_open(self)
        return self.opens and 'abort' not in self.calls

    def request_abort(self):
        self.calls.append('abort')

    def set_subtitle_pid(self, pid):
        self.calls.append(('pid', pid))

    def close(self):
        self.calls.append('close')


def _thread_on(monkeypatch, clip, segments=None):
    import sylc.mvc_decoder as decoder
    thread = decoder.MVCDecoderThread('film.ssif', None)
    monkeypatch.setattr(decoder, 'create_demuxer', lambda path: (clip, path))
    monkeypatch.setattr(decoder, '_apply_bd_seek_tables', lambda *_: None)
    return thread


def test_the_thread_says_when_its_source_is_open(monkeypatch):
    during = []
    clip = _Clip(on_open=lambda _: during.append(thread.source_opened_at))
    thread = _thread_on(monkeypatch, clip)
    assert thread.source_opened_at is None
    before = time.monotonic()
    assert thread._init_demuxer()
    assert during == [None]
    assert before <= thread.source_opened_at <= time.monotonic()


def test_stopping_during_the_opening_ends_the_thread_at_once(monkeypatch):
    """No second try 1.5 s later, no error shown: the film was closed."""
    def stop(clip):
        thread._cleanup_in_progress = True
        clip.request_abort()
    clip = _Clip(on_open=stop)
    thread = _thread_on(monkeypatch, clip)
    errors = []
    thread.error.connect(errors.append)
    start = time.perf_counter()
    assert not thread._init_demuxer()
    assert time.perf_counter() - start < 0.5
    assert not errors and clip.calls == ['abort', 'close'] and thread.demuxer is None


def test_subtitles_chosen_during_the_opening_are_set_once_it_is_open(monkeypatch):
    clip = _Clip(on_open=lambda _: thread.set_subtitle_track(0x1201))
    thread = _thread_on(monkeypatch, clip)
    assert thread._init_demuxer()
    assert clip.calls[-1] == ('pid', 0x1201)


def test_the_next_clip_of_a_feature_can_be_given_up_while_it_opens():
    from sylc.mvc_decoder import SequenceDemuxer
    first = _Clip()
    second = _Clip(on_open=lambda _: sequence.request_abort())
    queue = [first, second]
    sequence = SequenceDemuxer([{'path': '1.ssif', 'duration_s': 1}, {'path': '2.ssif', 'duration_s': 1}],
                               lambda: queue.pop(0))
    assert sequence._open_segment(0)
    assert not sequence._open_segment(1)
    assert second.calls == ['abort'] and 'abort' in first.calls
    queue.append(_Clip(on_open=lambda _: alone.request_abort()))
    alone = SequenceDemuxer([{'path': '1.ssif', 'duration_s': 1}], lambda: queue.pop(0))
    assert not alone._open_segment(0)                  # the very first clip too


@pytest.mark.parametrize('armed, opened, left', [
    (0.0, None, 5_000),        # 25 s gone and still opening: look again in a while
    (-100.0, None, 0),         # but not for ever
    (0.0, 20.0, 20_000),       # open for 5 s: the first picture keeps its 25 s
    (0.0, 0.0, 0),             # open for 25 s and nothing came
])
def test_the_first_picture_is_waited_for_once_the_source_is_open(armed, opened, left):
    from sylc.native_playback_policy import _startup_wait_ms
    assert _startup_wait_ms(25.0, armed, opened, 25_000) == left


@pytest.mark.parametrize('running, opened_ago, gives_up', [
    (True, None, False), (True, 3.0, False), (True, 30.0, True), (False, None, True)])
def test_a_disc_still_opening_is_not_handed_to_mpv_in_2d(running, opened_ago, gives_up):
    """2026-12-08: a disc that took 39 s to open was dropped to 2D at the very
    moment it was ready."""
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import NativeDecoderMixin
    now = time.monotonic()
    waits, fallen = [], []
    player = SimpleNamespace(
        _edge264_waiting_for_first_frame=True, mvc_mode_active=True,
        video_3d_info={'is_3d': True}, _edge264_startup_armed_at=now - 26,
        _edge264_startup_timer=SimpleNamespace(start=waits.append),
        mvc_decoder_thread=SimpleNamespace(
            isRunning=lambda: running,
            source_opened_at=None if opened_ago is None else now - opened_ago),
        _fallback_from_edge264=lambda reason='': fallen.append(reason))
    NativeDecoderMixin._on_edge264_startup_timeout(player)
    assert bool(fallen) == gives_up
    assert bool(waits) != gives_up
    assert player._edge264_waiting_for_first_frame != gives_up
