"""SequenceDemuxer: a multi-clip Blu-ray feature (2D H.264 or 3D MVC) read as
one stream, through both decoder pipelines.

The native pipeline reads through the C++ ring: the clip demuxer pushes straight
into it, so the wrapper must continue into the next clip itself and put every
popped entry on the feature's timeline. Before that existed, a five-clip BD3D
ended at its first junction (measured on a real disc: playback stopped at
14:24). The fakes below mimic the ring (a global push counter as 'seq',
measured on the real FrameRingBuffer) and a clip demuxer (clip clock in ms,
0 = the clip's first picture).
"""
from collections import deque

import pytest

from sylc.mvc_decoder import SequenceDemuxer


class FakeRing:
    def __init__(self, capacity=16):
        self.entries = deque()
        self.capacity = capacity
        self.dropped = 0
        self._seq = 0

    @property
    def size(self):
        return len(self.entries)

    def push(self, ts, keyframe):
        self.entries.append((True, b'base', b'dep', ts, keyframe, self._seq))
        self._seq += 1

    def pop(self):
        if not self.entries:
            return (False, None, None, 0, False, -1)
        return self.entries.popleft()

    def clear(self):
        self.entries.clear()


class FakeClip:
    """Clip demuxer: frames [(clip_ms, keyframe)], 25 fps by default."""
    made = []

    def __init__(self, frames):
        self.frames = list(frames)
        self.pos = 0
        self.seeks = []
        self.calls = []
        self.closed = False
        self.subs = deque()

    def open(self, path):
        self.path = path
        return True

    def at_eof(self):
        return self.pos >= len(self.frames)

    def read_next_into_ring(self, ring):
        if self.pos >= len(self.frames):
            return False
        ts, kf = self.frames[self.pos]
        self.pos += 1
        ring.push(ts, kf)
        return True

    def read_next_frame_pair(self):
        if self.pos >= len(self.frames):
            return False, None, None
        ts, kf = self.frames[self.pos]
        self.pos += 1
        return True, {'timestamp': ts, 'isKeyframe': kf}, {'timestamp': ts}

    def seek(self, ms):
        self.seeks.append(ms)
        keys = [i for i, (ts, kf) in enumerate(self.frames) if kf and ts <= ms]
        self.pos = keys[-1] if keys else 0
        return True

    def set_external_duration_ms(self, ms):
        self.calls.append(('duration', ms))

    def set_subtitle_pid(self, pid):
        self.calls.append(('pid', pid))

    def enable_stream_tap(self, capacity_bytes=1):
        self.calls.append(('tap', True))

    def disable_stream_tap(self):
        self.calls.append(('tap', False))

    def has_subtitle_data(self):
        return bool(self.subs)

    def read_subtitle_block(self):
        return (True, self.subs.popleft()) if self.subs else (False, None)

    def close(self):
        self.closed = True


def _frames(start_ms, count, gop=12, step=40):
    return [(start_ms + step * n, n % gop == 0) for n in range(count)]


def _sequence(segments, clips):
    made = []
    queue = list(clips)

    def make():
        clip = queue.pop(0)
        made.append(clip)
        return clip
    return SequenceDemuxer(segments, make), made


def _pipeline(dmx, ring, max_steps=10_000):
    """What _run_native_pipeline does with the ring: read ahead, pop, map."""
    out = []
    for _ in range(max_steps):
        ok = dmx.read_next_into_ring(ring)
        while ring.size:
            success, _b, _d, ts, kf, seq = ring.pop()
            out.append(dmx.map_ring_entry(seq, ts) + (kf,))
        if not ok and dmx.at_eof():
            return out
    raise AssertionError('pipeline did not finish')


def _seg(path, duration_s, **extra):
    seg = {'path': path, 'duration_s': duration_s}
    seg.update(extra)
    return seg


def test_the_native_ring_continues_into_every_clip_on_one_timeline():
    dmx, made = _sequence(
        [_seg('1.ssif', 0.4), _seg('2.ssif', 0.2), _seg('3.ssif', 0.12)],
        [FakeClip(_frames(0, 10)), FakeClip(_frames(0, 5)), FakeClip(_frames(0, 3))])
    assert dmx.open() is True
    out = _pipeline(dmx, FakeRing())
    stamps = [ts for ts, action, _j, _kf in out]
    assert stamps == [40.0 * n for n in range(18)]
    assert all(action == 'decode' for _ts, action, _j, _kf in out)
    junctions = [j for _ts, _a, j, _kf in out if j]
    assert [(j['segment'], j['global_start_ms'], j['reset']) for j in junctions] == [
        (1, 400.0, False), (2, 600.0, False)]
    assert dmx.junctions == 2
    assert [c.closed for c in made] == [True, True, False]


def test_the_feature_ends_only_with_its_last_clip():
    dmx, made = _sequence([_seg('1.ssif', 0.08), _seg('2.ssif', 0.08)],
                          [FakeClip(_frames(0, 2)), FakeClip(_frames(0, 2))])
    dmx.open()
    ring = FakeRing()
    assert dmx.read_next_into_ring(ring) and dmx.read_next_into_ring(ring)
    assert made[0].at_eof() and dmx.at_eof() is False
    assert dmx.read_next_into_ring(ring) is True          # into clip 2
    assert dmx.read_next_into_ring(ring) is True
    assert dmx.read_next_into_ring(ring) is False
    assert dmx.at_eof() is True


def test_a_bounded_no_pair_scan_is_not_a_junction():
    class Stalling(FakeClip):
        def read_next_into_ring(self, ring):
            return False                                    # not at EOF either
    dmx, made = _sequence([_seg('1.ssif', 1.0), _seg('2.ssif', 1.0)],
                          [Stalling(_frames(0, 25)), FakeClip(_frames(0, 25))])
    dmx.open()
    assert dmx.read_next_into_ring(FakeRing()) is False
    assert len(made) == 1 and dmx.at_eof() is False


def test_a_dropped_ring_entry_does_not_shift_the_attribution():
    dmx, _ = _sequence([_seg('1.ssif', 0.08), _seg('2.ssif', 0.08)],
                       [FakeClip(_frames(0, 2)), FakeClip(_frames(0, 2))])
    dmx.open()
    ring = FakeRing()
    for _ in range(4):
        dmx.read_next_into_ring(ring)
    entries = list(ring.entries)
    del entries[1]                                          # the ring lost one
    mapped = [dmx.map_ring_entry(e[5], e[3]) for e in entries]
    assert [m[0] for m in mapped] == [0.0, 80.0, 120.0]


def test_the_ctypes_pipeline_reads_on_the_same_timeline():
    dmx, _ = _sequence([_seg('1.m2ts', 0.08), _seg('2.m2ts', 0.08)],
                       [FakeClip(_frames(0, 2)), FakeClip(_frames(0, 2))])
    dmx.open()
    stamps = []
    while True:
        ok, base, dep = dmx.read_next_frame_pair()
        if not ok:
            break
        stamps.append((base['timestamp'], dep['timestamp']))
    assert stamps == [(0, 0), (40, 40), (80, 80), (120, 120)]


# --- PlayItems that play only part of their clip -------------------------------


def test_the_out_of_a_partial_playitem_skips_the_rest_of_its_clip():
    first = FakeClip(_frames(0, 50))                        # a 2 s file...
    dmx, made = _sequence(
        [_seg('1.ssif', 0.4, trim_head_s=0.0, trim_tail_s=1.6),   # ...of which 0.4 s
         _seg('2.ssif', 0.2)],
        [first, FakeClip(_frames(0, 5))])
    dmx.open()
    out = _pipeline(dmx, FakeRing(capacity=8))
    decoded = [(ts, j) for ts, action, j, _kf in out if action == 'decode']
    assert [ts for ts, _j in decoded] == [40.0 * n for n in range(15)]
    junction = [j for _ts, j in decoded if j][0]
    assert junction == {'segment': 1, 'global_start_ms': 400.0, 'reset': True}
    # The reader stopped reading clip 1 soon after its OUT, not at its end.
    assert first.pos < 50


def test_the_in_of_a_partial_playitem_is_entered_through_a_seek():
    # IDRs every 10 s, as measured on a BD3D; IN at 25 s into the clip.
    second = FakeClip(_frames(0, 1000, gop=250))
    dmx, made = _sequence(
        [_seg('1.ssif', 0.08), _seg('2.ssif', 0.4, trim_head_s=25.0)],
        [FakeClip(_frames(0, 2)), second])
    dmx.open()
    out = _pipeline(dmx, FakeRing(capacity=2000))
    # Entered a margin before IN, so that a picture decoding can start from
    # precedes it (here the fake clip lands on the IDR at 20 s of the clip).
    assert second.seeks == [25_000 - dmx.JUNCTION_PREROLL_MS]
    first_of_two = [o for o in out if o[2]][0]
    ts, action, junction, kf = first_of_two
    # 5 s before the PlayItem's start on the feature (80 ms): the pipeline
    # decodes from there and shows from 80 ms.
    assert kf is True and ts == pytest.approx(80.0 + 20_000.0 - 25_000.0)
    assert junction == {'segment': 1, 'global_start_ms': 80.0, 'reset': True}
    shown_from_in = [o[0] for o in out if o[0] >= 80.0]
    assert shown_from_in[:2] == [80.0, 120.0]


def test_the_junction_margin_follows_the_entry_point_switch(monkeypatch):
    dmx, _ = _sequence([_seg('1.ssif', 1.0)], [FakeClip(_frames(0, 2))])
    monkeypatch.delenv('SYLC_MVC_ENTRY_POINTS', raising=False)
    assert dmx.JUNCTION_PREROLL_MS == 1_500       # an entry point about every second
    monkeypatch.setenv('SYLC_MVC_ENTRY_POINTS', '0')
    assert dmx.JUNCTION_PREROLL_MS == 10_500      # IDRs only: ten seconds apart on a BD3D


def test_a_seek_maps_the_feature_time_into_a_partial_playitem():
    second = FakeClip(_frames(0, 200))
    dmx, made = _sequence(
        [_seg('1.ssif', 1.0), _seg('2.ssif', 4.0, trim_head_s=2.0, trim_tail_s=1.0)],
        [FakeClip(_frames(0, 25)), second])
    dmx.open()
    ring = FakeRing()
    dmx.read_next_into_ring(ring)
    ring.clear()                                            # what prepare_seek does
    assert dmx.seek(2500) is True                           # 1.5 s into PlayItem 2
    assert second.seeks[-1] == 3500                         # clip time: IN 2 s + 1.5 s
    dmx.read_next_into_ring(ring)
    ok, _b, _d, ts, kf, seq = ring.pop()
    mapped_ts, action, junction = dmx.map_ring_entry(seq, ts)
    assert action == 'decode' and junction is None
    assert mapped_ts == 1000.0 + ts - 2000.0


def test_whole_clip_segments_never_ask_for_a_decoder_restart():
    dmx, _ = _sequence(
        [_seg('1.ssif', 0.08, trim_head_s=0.0, trim_tail_s=0.0, in_s=11.651),
         _seg('2.ssif', 0.08, trim_head_s=0.0, trim_tail_s=0.0, in_s=11.651)],
        [FakeClip(_frames(0, 2)), FakeClip(_frames(0, 2))])
    dmx.open()
    junctions = [j for _ts, _a, j, _kf in _pipeline(dmx, FakeRing()) if j]
    assert junctions == [{'segment': 1, 'global_start_ms': 80.0, 'reset': False}]


# --- What the pipeline set on the first clip follows into the others ----------


def test_subtitle_and_tap_settings_are_replayed_on_each_clip():
    dmx, made = _sequence([_seg('1.ssif', 0.08), _seg('2.ssif', 0.08)],
                          [FakeClip(_frames(0, 2)), FakeClip(_frames(0, 2))])
    dmx.open()
    dmx.set_subtitle_pid(0x1200)
    dmx.enable_stream_tap(1024)
    dmx.disable_stream_tap()
    dmx.set_subtitle_pid(0x1201)
    _pipeline(dmx, FakeRing())
    assert [c for c in made[1].calls if c[0] != 'duration'] == [('tap', False), ('pid', 0x1201)]


def test_subtitle_blocks_come_back_on_the_feature_timeline():
    second = FakeClip(_frames(0, 2))
    second.subs.append({'timestampMs': 40.0, 'data': b'pg'})
    dmx, _ = _sequence([_seg('1.ssif', 0.08), _seg('2.ssif', 0.08)],
                       [FakeClip(_frames(0, 2)), second])
    dmx.open()
    ring = FakeRing()
    for _ in range(3):
        dmx.read_next_into_ring(ring)
    ok, block = dmx.read_subtitle_block()
    assert ok and block['timestampMs'] == 120.0


def test_the_native_pipeline_is_offered_the_ring_interface():
    dmx, _ = _sequence([_seg('1.ssif', 0.08), _seg('2.ssif', 0.08)],
                       [FakeClip(_frames(0, 2)), FakeClip(_frames(0, 2))])
    dmx.open()
    assert hasattr(dmx, 'read_next_into_ring') and hasattr(dmx, 'map_ring_entry')
    assert getattr(dmx, 'not_a_demuxer_method', None) is None
