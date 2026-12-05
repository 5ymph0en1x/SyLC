"""Zero-based seek contract for the generic native avcodec source."""

import ctypes
from types import SimpleNamespace
from unittest.mock import patch

from sylc import lavf_hevc_source as lavf


def test_seek_adds_nonzero_container_timeline_origin_before_avformat_call():
    calls = []
    flushes = []
    source = lavf.LavfHevcSource(accepted_codecs=('h264',))
    source._opened = True
    source._ctx = ctypes.c_void_p(123)
    source._dec = ctypes.c_void_p(456)
    source._timeline_origin_ms = 600_000.0

    avformat = SimpleNamespace(
        av_seek_frame=lambda ctx, stream, ts, flags: (
            calls.append((ctx.value, stream, ts, flags)) or 0))
    avcodec = SimpleNamespace(
        avcodec_flush_buffers=lambda dec: flushes.append(dec.value))

    with (
        patch.object(lavf._lavf, '_AVFORMAT', avformat),
        patch.object(lavf._lavf, '_AVCODEC', avcodec),
    ):
        assert source.seek(120_000.0) is True

    assert calls == [(123, -1, 720_000_000, lavf._AVSEEK_FLAG_BACKWARD)]
    assert flushes == [456]


def test_seek_keeps_zero_origin_files_on_their_existing_timeline():
    timestamps = []
    source = lavf.LavfHevcSource()
    source._opened = True
    source._timeline_origin_ms = 0.0

    avformat = SimpleNamespace(
        av_seek_frame=lambda _ctx, _stream, ts, _flags: (
            timestamps.append(ts) or 0))
    avcodec = SimpleNamespace(avcodec_flush_buffers=lambda _dec: None)

    with (
        patch.object(lavf._lavf, '_AVFORMAT', avformat),
        patch.object(lavf._lavf, '_AVCODEC', avcodec),
    ):
        assert source.seek(12_345.5) is True

    assert timestamps == [12_345_500]
