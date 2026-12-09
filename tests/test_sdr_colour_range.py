# -*- coding: utf-8 -*-
"""SDR pictures decoded as the standard says (2026-12-09, user: « Oui, corrige le
SDR »). The shader's legacy path applied the full-range coefficients to chroma
read as code/full - 0.5: no expansion from video range (about 12 % less
saturation: a pure BT.709 red came out 232, 7, 7) and a centre half a code off
(a grey came out 129, 128, 129). Now luma and chroma are expanded from video
range per bit depth, around the exact neutral code, for every source.
SYLC_LIMITED_RANGE=0 brings back the former decoding (set_range_mode(1))."""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _candidate in reversed((_ROOT / "build_py314" / "python" / "Release", _ROOT / "runtime")):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='native D3D11 renderer')


@pytest.fixture
def renderer():
    native = pytest.importorskip('mvc_demuxer_cpp')
    if not hasattr(native.NativeRenderer, 'set_range_mode'):
        pytest.fail('native module without set_range_mode')
    hwnd = ctypes.windll.user32.CreateWindowExW(0, 'STATIC', 'sdr-range-test', 0, 0, 0, 4, 4,
                                                None, None, None, None)
    r = native.NativeRenderer()
    assert r.initialize(int(hwnd), 16, 16, False), r.last_error()
    r.set_uniforms(0, 0)
    yield r
    r.shutdown()
    ctypes.windll.user32.DestroyWindow(hwnd)


def _show(r, matrix, y, cb, cr, ten=False):
    r.set_color_params(matrix, 0)
    if ten:
        r.set_yuv_frame16(np.full((16, 16), y, np.uint16), np.full((8, 8), cb, np.uint16),
                          np.full((8, 8), cr, np.uint16), None, None, None, 65535.0 / 1023.0)
    else:
        r.set_yuv_frame(np.full((16, 16), y, np.uint8), np.full((8, 8), cb, np.uint8),
                        np.full((8, 8), cr, np.uint8))
    return tuple(int(c) for c in r.render_readback_rgba()[8, 8, :3])


def _near(got, want, tol=2):
    return all(abs(g - w) <= tol for g, w in zip(got, want))


@pytest.mark.parametrize(('name', 'matrix', 'ycbcr', 'rgb'), [
    # BT.709 limited-range 8-bit codes of the primaries (rounded)
    ('red 709', 1, (63, 102, 240), (255, 0, 0)),
    ('green 709', 1, (173, 42, 26), (0, 255, 0)),
    ('blue 709', 1, (32, 240, 118), (0, 0, 255)),
    # BT.601 (the legacy selector 0, used for MVC / H.264 discs)
    ('red 601', 0, (81, 90, 240), (255, 0, 0)),
    ('blue 601', 0, (41, 240, 110), (0, 0, 255)),
])
def test_the_primaries_come_out_pure(renderer, name, matrix, ycbcr, rgb):
    got = _show(renderer, matrix, *ycbcr)
    assert _near(got, rgb), (name, got)


def test_a_grey_has_no_tint(renderer):
    got = _show(renderer, 1, 126, 128, 128)
    assert got[0] == got[1] == got[2] and abs(got[0] - round((126 - 16) * 255 / 219)) <= 1


def test_a_ten_bit_sdr_picture_too(renderer):
    got = _show(renderer, 1, 250, 409, 960, ten=True)        # BT.709 red, 10-bit codes
    assert _near(got, (255, 0, 0)), got


def test_the_switch_brings_back_the_former_decoding(renderer):
    renderer.set_range_mode(1)
    got = _show(renderer, 1, 63, 102, 240)
    assert _near(got, (232, 7, 7)), got                       # as it was measured before


def test_the_widget_follows_the_switch(qt_app, monkeypatch):
    from sylc.native_renderer import native_framepack_widget as nfw
    monkeypatch.setattr(nfw, 'query_display_hdr', lambda hwnd=None: (False, 1.0))
    w = nfw.NativeFramepackWidget()
    try:
        monkeypatch.delenv('SYLC_LIMITED_RANGE', raising=False)
        assert w._range_mode() == 0
        monkeypatch.setenv('SYLC_LIMITED_RANGE', '0')
        assert w._range_mode() == 1
    finally:
        w.deleteLater()


# ---- the matrix of an SDR picture on the edge264 / MVC path (BT.601 forced before) ----
class _W:
    def __init__(self):
        self.yuv_matrix_sel, self.transfer_sel, self.asked = 0, 0, []

    def set_source_hdr(self, hdr):
        self.asked.append(hdr)


@pytest.mark.parametrize(('width', 'tag', 'env', 'want'), [
    (1920, None, None, 1),            # an HD Blu-ray (MVC 3D, H.264): BT.709
    (1280, 'unknown', None, 1),
    (720, None, None, 0),             # SD: BT.601
    (720, 'bt709', None, 1),          # a tag is never overruled
    (1920, 'smpte170m', None, 0),
    (1920, None, '0', 0),             # SYLC_HD_MATRIX=0: the former selector
])
def test_the_edge264_path_reads_an_sdr_picture_with_its_matrix(width, tag, env, want):
    from sylc.native_decoder_mixin import apply_sdr_colour
    widgets = [_W(), _W()]
    apply_sdr_colour(widgets, width, tag, {} if env is None else {'SYLC_HD_MATRIX': env})
    assert [(w.yuv_matrix_sel, w.transfer_sel, w.asked) for w in widgets] == [(want, 0, [False])] * 2


def test_the_analysis_records_the_picture_colour_space():
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from sylc import video_3d_analyzer as analyzer
    probe = SimpleNamespace(stdout=json.dumps({
        'streams': [{'codec_type': 'video', 'codec_name': 'h264', 'width': 1920, 'height': 1080,
                     'avg_frame_rate': '24000/1001', 'color_space': 'bt709'}],
        'format': {'duration': '10.0'}}))
    with (patch.object(analyzer, '_resolve_external_tool', return_value='ffprobe'),
          patch.object(analyzer, '_check_ffmpeg_runtime', return_value=None),
          patch.object(analyzer, '_probe_mvc_extension', return_value=False),
          patch.object(analyzer.subprocess, 'run', return_value=probe)):
        result = analyzer.Video3DAnalyzer.analyze_file('film.mkv')
    assert result['video_space'] == 'bt709'
