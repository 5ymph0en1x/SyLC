"""Preview extraction policy for native avcodec sources."""

from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from sylc import thumbnail_service as thumbs


def test_avcodec_thumbnail_candidates_admit_interlaced_bluray_h264():
    assert thumbs._avcodec_thumbnail_candidates('h264') == ('h264',)
    assert thumbs._avcodec_thumbnail_candidates('vc1') == ('vc1',)
    assert thumbs._avcodec_thumbnail_candidates(None) == ('hevc',)


def test_raw_bluray_thumbnail_pts_is_rebased_to_player_timeline():
    assert thumbs._normalized_avcodec_pts_ms(4_600_000, 600_000) == 4_000_000
    assert thumbs._normalized_avcodec_pts_ms(600_000, 600_000) == 0


def test_avcodec_preview_opens_h264_source_with_narrow_codec_admission():
    from sylc import lavf_hevc_source

    created = []

    class _Source:
        def __init__(self, accepted_codecs):
            created.append(tuple(accepted_codecs))

        def open(self, _path, allow_hw=False):
            assert allow_hw is False
            return SimpleNamespace(
                width=1920, height=1080, bit_depth=8,
                pix_fmt_name='yuv420p')

    service = thumbs.ThumbnailService()
    service._filepath = '00000.m2ts'
    service._codec_name = 'h264'
    with patch.object(lavf_hevc_source, 'LavfHevcSource', _Source):
        assert service._open_hevc() is True

    assert created == [('h264',)]


class _FakeAvcodecSource:
    def __init__(self):
        self._timeline_origin_ms = 600_000.0
        self.seeks = []

    def seek(self, timestamp_ms):
        self.seeks.append(timestamp_ms)
        return True

    def read_frame(self):
        y = np.full((4, 4), 64, np.uint8)
        u = np.full((2, 2), 128, np.uint8)
        v = np.full((2, 2), 128, np.uint8)
        return (y, u, v), 4_600_000.0


def test_distant_avcodec_preview_is_one_seek_one_frame_and_zero_based_snap():
    service = thumbs.ThumbnailService()
    source = _FakeAvcodecSource()
    service._hevc_source = source
    service._armed = True
    service._mode = 'avcodec'
    image = object()

    with patch.object(thumbs, 'planes_to_qimage_320', return_value=image):
        result = service._extract_avcodec(4_000.0)

    assert source.seeks == [4_000_000]
    assert result == (image, 4_000.010)
