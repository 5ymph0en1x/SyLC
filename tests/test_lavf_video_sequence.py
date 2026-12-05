"""Blu-ray 2D multi-segment native avcodec timeline tests."""

from types import SimpleNamespace

from sylc.lavf_hevc_source import LavfVideoSequenceSource


class _FakeSource:
    """A clip source. ``origin`` mimics LavfHevcSource.timeline_origin_ms (the
    container time of the clip's first picture, which seek(0) returns to);
    without it the source is one that cannot report it."""

    def __init__(self, frames, *, codec='vc1', origin=None):
        self.frames = list(frames)
        if origin is not None:
            self.timeline_origin_ms = float(origin)
        self.info = SimpleNamespace(
            codec_name=codec, width=1920, height=1080, bit_depth=8,
            multiview=False, stereo_hint=None, stereo_inverted=False,
            color_space='709', color_trc=None)
        self.failed = False
        self.opened = None
        self.seeks = []
        self.closed = 0

    def open(self, path, allow_hw=False):
        self.opened = (path, allow_hw)
        return self.info

    def read_frame(self):
        return self.frames.pop(0) if self.frames else None

    def seek(self, timestamp_ms):
        self.seeks.append(timestamp_ms)
        return True

    def hw_active(self):
        return False

    def get_subtitle_tracks(self):
        return []

    def set_subtitle_track(self, _track):
        pass

    def has_subtitle_data(self):
        return False

    def read_subtitle_block(self):
        return False, None

    def close(self):
        self.closed += 1


def _factory(*sources):
    queue = list(sources)
    return lambda: queue.pop(0)


def test_sequence_rebases_each_clip_onto_authored_global_timeline():
    first = _FakeSource([('frame-a', 90_000.0), ('frame-b', 90_040.0)])
    second = _FakeSource([('frame-c', 45_000.0), ('frame-d', 45_040.0)])
    sequence = LavfVideoSequenceSource(
        [
            {'path': '00001.m2ts', 'duration_s': 2.0},
            {'path': '00002.m2ts', 'duration_s': 3.0},
        ],
        accepted_codecs=('vc1',),
        source_factory=_factory(first, second),
    )

    info = sequence.open(allow_hw=True)

    assert info.codec_name == 'vc1'
    assert sequence.read_frame() == ('frame-a', 0.0)
    assert sequence.read_frame() == ('frame-b', 40.0)
    assert sequence.read_frame() == ('frame-c', 2_000.0)
    assert sequence.read_frame() == ('frame-d', 2_040.0)
    assert sequence.read_frame() is None
    assert sequence.failed is False
    assert first.closed == 1


def test_sequence_seek_selects_clip_and_rebases_first_landed_frame_to_target():
    # Fallback for a source that cannot report its origin (the tests below
    # give the fakes the origin a real LavfHevcSource reports).
    first = _FakeSource([])
    second = _FakeSource([('landed', 70_000.0)])
    sequence = LavfVideoSequenceSource(
        [
            {'path': '00001.m2ts', 'duration_s': 2.0},
            {'path': '00002.m2ts', 'duration_s': 3.0},
        ],
        accepted_codecs=('mpeg2video',),
        source_factory=_factory(first, second),
    )
    # Keep the format stable across authored clips, as a real playlist does.
    first.info.codec_name = second.info.codec_name = 'mpeg2video'
    assert sequence.open() is first.info

    assert sequence.seek(2_500.0) is True
    assert second.seeks == [500.0]
    assert sequence.read_frame() == ('landed', 2_500.0)


def test_single_bluray_clip_rebases_nonzero_transport_pts_and_seek_landing():
    # Same fallback: no origin reported.
    source = _FakeSource(
        [('first', 600_000.0), ('second', 600_040.0)], codec='h264')
    sequence = LavfVideoSequenceSource(
        [{'path': '00000.m2ts', 'duration_s': 5_014.0}],
        accepted_codecs=('h264',),
        source_factory=_factory(source),
    )

    assert sequence.open() is source.info
    assert sequence.read_frame() == ('first', 0.0)
    assert sequence.read_frame() == ('second', 40.0)

    source.frames.append(('landed', 900_000.0))
    assert sequence.seek(120_000.0) is True
    assert source.seeks == [120_000.0]
    assert sequence.read_frame() == ('landed', 120_000.0)


# --- A real LavfHevcSource reports its origin ---------------------------------


def test_a_seek_landing_keeps_its_true_position():
    """A transport-stream seek lands on the next keyframe, after the target
    (measured 140 to 540 ms on a real disc). Stamping that landing as the
    target showed every picture early against the sound; it must keep its
    own position so the decode thread holds it until the audio gets there."""
    source = _FakeSource([('first', 600_000.0)], codec='h264', origin=600_000.0)
    sequence = LavfVideoSequenceSource(
        [{'path': '00000.m2ts', 'duration_s': 5_014.0}],
        accepted_codecs=('h264',), source_factory=_factory(source))
    sequence.open()
    assert sequence.read_frame() == ('first', 0.0)

    source.frames.append(('landed', 720_338.0))     # target 120 000, landed +338 ms
    assert sequence.seek(120_000.0) is True
    assert source.seeks == [120_000.0]
    assert sequence.read_frame() == ('landed', 120_338.0)


def test_whole_clips_with_an_origin_play_as_before():
    first = _FakeSource([('a', 90_000.0), ('b', 90_040.0)], origin=90_000.0)
    second = _FakeSource([('c', 45_000.0), ('d', 45_040.0)], origin=45_000.0)
    sequence = LavfVideoSequenceSource(
        [{'path': '1.m2ts', 'duration_s': 2.0, 'trim_head_s': 0.0, 'trim_tail_s': 0.0,
          'in_s': 90.0, 'out_s': 92.0},
         {'path': '2.m2ts', 'duration_s': 3.0, 'trim_head_s': 0.0, 'trim_tail_s': 0.0,
          'in_s': 45.0, 'out_s': 48.0}],
        accepted_codecs=('vc1',), source_factory=_factory(first, second))
    sequence.open()
    assert [sequence.read_frame() for _ in range(5)] == [
        ('a', 0.0), ('b', 40.0), ('c', 2_000.0), ('d', 2_040.0), None]
    assert first.seeks == [] and second.seeks == []


def test_the_out_of_a_partial_playitem_ends_its_segment():
    """The reported reproduction: the playlist uses 80 ms of a longer file."""
    first = _FakeSource([('a0', 600_000.0), ('a1', 600_040.0),
                         ('a2', 600_080.0), ('a3', 600_120.0)], origin=600_000.0)
    second = _FakeSource([('b0', 900_000.0), ('b1', 900_040.0)], origin=900_000.0)
    sequence = LavfVideoSequenceSource(
        [{'path': 'A.m2ts', 'duration_s': 0.08, 'in_s': 600.0, 'out_s': 600.08,
          'trim_head_s': 0.0, 'trim_tail_s': 4.0},
         {'path': 'B.m2ts', 'duration_s': 0.08, 'in_s': 900.0, 'out_s': 900.08,
          'trim_head_s': 0.0, 'trim_tail_s': 0.0}],
        accepted_codecs=('h264',), source_factory=_factory(first, second))
    sequence.open()
    stamps = []
    while (frame := sequence.read_frame()) is not None:
        stamps.append(frame)
    assert stamps == [('a0', 0.0), ('a1', 40.0), ('b0', 80.0), ('b1', 120.0)]
    assert sequence.failed is False


def test_the_in_of_a_partial_playitem_starts_its_segment():
    """Entered a little before IN (the keyframe it needs), shown from IN."""
    frames = [(f'f{n}', 600_000.0 + 40.0 * n) for n in range(60)]
    source = _FakeSource(frames, origin=600_000.0)
    sequence = LavfVideoSequenceSource(
        [{'path': 'A.m2ts', 'duration_s': 1.0, 'in_s': 601.6, 'out_s': 602.6,
          'trim_head_s': 1.6, 'trim_tail_s': 0.0}],
        accepted_codecs=('h264',), source_factory=_factory(source))
    sequence.open()
    assert source.seeks == [1_600.0 - 1_100.0]       # IN, less one GOP
    assert sequence.read_frame() == ('f40', 0.0)       # 601.600 is the first shown
    assert sequence.read_frame() == ('f41', 40.0)


def test_a_junction_into_a_partial_playitem_seeks_before_its_in():
    first = _FakeSource([('a0', 90_000.0)], origin=90_000.0)
    second = _FakeSource([(f'b{n}', 45_000.0 + 40.0 * n) for n in range(100)],
                         origin=45_000.0)
    sequence = LavfVideoSequenceSource(
        [{'path': '1.m2ts', 'duration_s': 0.04},
         {'path': '2.m2ts', 'duration_s': 1.0, 'in_s': 47.0, 'out_s': 48.0,
          'trim_head_s': 2.0, 'trim_tail_s': 0.0}],
        accepted_codecs=('vc1',), source_factory=_factory(first, second))
    sequence.open()
    assert sequence.read_frame() == ('a0', 0.0)
    assert sequence.read_frame() == ('b50', 40.0)       # 47.000 s, at the global 0.04 s
    assert second.seeks == [2_000.0 - 1_100.0]


def test_a_seek_into_a_partial_playitem_goes_to_its_clip_position():
    first = _FakeSource([], origin=600_000.0)
    second = _FakeSource([('landed', 47_520.0)], origin=45_000.0)
    sequence = LavfVideoSequenceSource(
        [{'path': '1.m2ts', 'duration_s': 2.0},
         {'path': '2.m2ts', 'duration_s': 10.0, 'in_s': 47.0, 'out_s': 57.0,
          'trim_head_s': 2.0, 'trim_tail_s': 5.0}],
        accepted_codecs=('vc1',), source_factory=_factory(first, second))
    sequence.open()
    assert sequence.seek(2_500.0) is True               # 0.5 s into the second PlayItem
    assert second.seeks == [2_500.0]                    # 47.5 s on a clip starting at 45 s
    assert sequence.read_frame() == ('landed', 2_520.0)


def test_subtitles_follow_the_segment_anchor():
    class _WithSubs(_FakeSource):
        def has_subtitle_data(self):
            return True

        def read_subtitle_block(self):
            return True, {'timestampMs': 601_000.0, 'data': b'pg'}

    source = _WithSubs([], origin=600_000.0)
    sequence = LavfVideoSequenceSource(
        [{'path': '1.m2ts', 'duration_s': 10.0}],
        accepted_codecs=('vc1',), source_factory=_factory(source))
    sequence.open()
    ok, block = sequence.read_subtitle_block()
    assert ok and block['timestampMs'] == 1_000.0
