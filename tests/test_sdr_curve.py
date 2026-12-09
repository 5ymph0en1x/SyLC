# -*- coding: utf-8 -*-
"""The conversion of an HDR picture to SDR (2026-12-09): ITU-R BT.2390 EETF
from the source's peak to a 100 cd/m2 SDR display, on the maximum of R, G, B
(hue and saturation kept), encoded as an SDR master is (BT.1886, 1/2.4).
The former curve (Reinhard per channel, l = nits / 250, 1/2.2) put a 100 cd/m2
white at 0.566 of full scale and came out darker and greyer than the studio's
SDR grade of the same film. SYLC_SDR_CURVE=0 brings it back."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _candidate in reversed((_ROOT / "build_py314" / "python" / "Release", _ROOT / "runtime")):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from sylc import export_sdr as xs  # noqa: E402

ENV = 'SYLC_SDR_CURVE'


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


# ---- the curve itself ----
def test_the_dark_and_middle_tones_keep_their_light():
    nits = np.array([0.0, 0.5, 2.0, 5.0, 10.0, 15.0])
    assert xs.sdr_tone(nits, 1000.0) == pytest.approx(nits, rel=1e-6, abs=1e-9)


def test_the_curve_is_monotonic_and_ends_at_sdr_white():
    nits = np.linspace(0.0, 4000.0, 4001)
    for peak in (600.0, 1000.0, 4000.0):
        out = xs.sdr_tone(nits, peak)
        assert np.all(np.diff(out) >= -1e-9)
        assert xs.sdr_tone(np.array([peak]), peak)[0] == pytest.approx(100.0, rel=1e-4)
        assert out.max() <= 100.0 + 1e-6


def test_a_white_of_100_nits_is_bright_not_dim():
    # the former curve gave 0.566 of full scale (code 140 in 8-bit limited)
    code = 16 + 219 * (xs.sdr_tone(np.array([100.0]), 1000.0)[0] / 100.0) ** (1 / 2.4)
    assert 190 <= code <= 215


def test_a_peak_at_or_under_100_nits_is_not_compressed():
    nits = np.array([1.0, 50.0, 100.0])
    assert xs.sdr_tone(nits, 100.0) == pytest.approx(nits, rel=1e-6)


def test_hue_and_saturation_are_kept():
    lin = np.array([[[600.0, 120.0, 30.0]]])          # a saturated orange, 709 linear, nits
    out = xs.sdr_tone_rgb(lin, 1000.0)
    assert out[0, 0] / out[0, 0, 0] == pytest.approx(lin[0, 0] / lin[0, 0, 0], rel=1e-6)
    assert out.max() <= 100.0 + 1e-6


# ---- the source's peak ----
@pytest.mark.parametrize(('mastering', 'max_cll', 'trc', 'want'), [
    (1000.0, 1000, 'smpte2084', 1000.0),
    (4000.0, 1500, 'smpte2084', 1500.0),       # the content never goes above its MaxCLL
    (None, None, 'smpte2084', 1000.0),         # nothing said: the common HDR10 master
    (1000.0, None, 'smpte2084', 1000.0),
    (None, 60, 'smpte2084', 100.0),            # never under the SDR display
    (4000.0, 2000, 'arib-std-b67', 1000.0),    # HLG: its 1000 cd/m2 reference display
])
def test_the_source_peak(mastering, max_cll, trc, want):
    assert xs.sdr_curve_peak(mastering, max_cll, trc) == pytest.approx(want)


def test_the_switch_brings_back_the_former_curve(monkeypatch):
    monkeypatch.setenv(ENV, '0')
    assert xs.sdr_curve_peak(1000.0, 1000, 'smpte2084') == 0.0
    y = np.full((4, 4), 600, np.uint16)
    c = np.full((2, 2), 512, np.uint16)
    lin = (xs.pq_nits(np.array([(600 - 64) / 876.0]))[0]) / 250.0
    want = round(255 * (lin / (1 + lin)) ** (1 / 2.2))
    got = xs.reference_rgb8(y, c, c, matrix_sel=2, transfer='pq', peak_nits=0.0)
    assert all(abs(int(got[1, 1, k]) - want) <= 1 for k in range(3))


# ---- the screen's function on the GPU is the mirror ----
W, H = 256, 128


def _picture():
    # chroma constant over 8x8 chroma blocks (16x16 pixels): the GPU interpolates
    # chroma, the mirror repeats it -- the comparison keeps the inside of each block
    rng = np.random.default_rng(11)
    y = (64 + (np.arange(W)[None, :] * 3 + np.arange(H)[:, None] * 5) % 876).astype(np.uint16)
    blocks = rng.integers(300, 724, size=(H // 16, W // 16, 2))
    u = np.repeat(np.repeat(blocks[..., 0], 8, 0), 8, 1).astype(np.uint16)
    v = np.repeat(np.repeat(blocks[..., 1], 8, 0), 8, 1).astype(np.uint16)
    return y, u, v


def _inside():
    m = np.zeros((H, W), bool)
    for by in range(0, H, 16):
        for bx in range(0, W, 16):
            m[by + 2:by + 14, bx + 2:bx + 14] = True
    return m


@pytest.mark.parametrize(('transfer', 'peak'), [('pq', 1000.0), ('pq', 4000.0), ('hlg', 1000.0),
                                               ('pq', 0.0)])
def test_the_gpu_curve_is_the_mirror(transfer, peak):
    native = pytest.importorskip('mvc_demuxer_cpp')
    if not hasattr(native.NativeRenderer, 'set_tone_params'):
        pytest.fail('native module without set_tone_params')
    y, u, v = _picture()
    conv = xs.SdrConverter(W, H, matrix_sel=2, peak_nits=peak)
    try:
        got = conv.render_rgb(y, u, v, transfer)[..., :3].astype(int)
    finally:
        conv.close()
    want = xs.reference_rgb8(y, u, v, matrix_sel=2, transfer=transfer, peak_nits=peak).astype(int)
    inside = _inside()
    diff, ref = np.abs(got - want)[inside], want[inside]
    assert (diff <= 1).mean() > 0.995, float((diff <= 1).mean())
    # the former curve's 1/2.2 is steep near black: single- against double-precision
    # light gives a few codes there (measured: 3 samples, 22 against 17)
    far = diff > 2
    assert not far.any() or (peak == 0.0 and (ref[far] < 32).all() and diff.max() <= 6),         (int(diff.max()), ref[far][:5])


# ---- who gives the peak ----
def test_the_export_takes_the_peak_from_the_source():
    from sylc import mvhevc_exporter as me
    m = {'src_transfer': 'smpte2084', 'mastering': {'max_luma': 40000000, 'min_luma': 50},
         'max_cll': 1500}
    assert me.sdr_peak_of(m) == pytest.approx(1500.0)
    assert me.sdr_peak_of({'src_transfer': 'smpte2084'}) == pytest.approx(1000.0)


def test_the_player_gives_each_widget_the_peak(monkeypatch):
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import apply_hevc_colour
    w = SimpleNamespace(_hdr=False, yuv_matrix_sel=0, transfer_sel=0, tone_peak_nits=None)
    apply_hevc_colour([w], SimpleNamespace(color_space='bt2020nc', color_trc='smpte2084'),
                      peak_nits=1500.0)
    assert w.tone_peak_nits == 1500.0 and w.transfer_sel == 2


def test_the_widget_hands_the_renderer_its_tone(qt_app, monkeypatch):
    from sylc.native_renderer import native_framepack_widget as nfw
    monkeypatch.setattr(nfw, 'query_display_hdr', lambda hwnd=None: (False, 1.0))
    w = nfw.NativeFramepackWidget()
    try:
        w.tone_peak_nits = 1500.0
        assert w._tone_args() == (1500.0, pytest.approx(203.0 / 80.0))
        monkeypatch.setenv(ENV, '0')
        # minor (review): the former SDR curve is asked by a NEGATIVE peak, so the
        # HDR output still knows the film's peak
        assert w._tone_args()[0] == -1500.0
    finally:
        w.deleteLater()


def test_the_analysis_reads_the_peak_of_the_film():
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from sylc import video_3d_analyzer as analyzer
    probe = SimpleNamespace(stdout=json.dumps({
        'streams': [{'codec_type': 'video', 'codec_name': 'hevc', 'width': 3840, 'height': 1600,
                     'avg_frame_rate': '24000/1001', 'color_transfer': 'smpte2084',
                     'side_data_list': [
                         {'side_data_type': 'Mastering display metadata',
                          'red_x': '34000/50000', 'red_y': '16000/50000',
                          'green_x': '13250/50000', 'green_y': '34500/50000',
                          'blue_x': '7500/50000', 'blue_y': '3000/50000',
                          'white_point_x': '15635/50000', 'white_point_y': '16450/50000',
                          'min_luminance': '50/10000', 'max_luminance': '40000000/10000'},
                         {'side_data_type': 'Content light level metadata',
                          'max_content': 1500, 'max_average': 400}]}],
        'format': {'duration': '10.0'}}))
    with (patch.object(analyzer, '_resolve_external_tool', return_value='ffprobe'),
          patch.object(analyzer, '_check_ffmpeg_runtime', return_value=None),
          patch.object(analyzer, '_probe_mvc_extension', return_value=False),
          patch.object(analyzer.subprocess, 'run', return_value=probe)):
        result = analyzer.Video3DAnalyzer.analyze_file('film.mkv')
    assert result['hdr_mastering_nits'] == pytest.approx(4000.0)
    assert result['hdr_max_cll'] == 1500


def test_playback_takes_the_same_peak_as_the_export(qt_app):
    # review: the analysis reads the stream's side data only, the export also the
    # first picture's (Matroska, transport streams): playback asks the export's facts
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import NativeDecoderMixin
    widgets = [SimpleNamespace(tone_peak_nits=1000.0), SimpleNamespace(tone_peak_nits=1000.0)]
    host = SimpleNamespace(_media_session_id=7, _display_widgets=lambda: widgets, loads=[])
    host._hevc_load_peak = lambda path, done: host.loads.append((path, done))
    NativeDecoderMixin._hevc_refine_peak(host, 'G:/film.mkv')
    (path, done), = host.loads
    assert path == 'G:/film.mkv'
    done(7, 4000.0)
    assert [w.tone_peak_nits for w in widgets] == [4000.0, 4000.0]
    done(6, 600.0)                                    # an answer for an older film
    assert [w.tone_peak_nits for w in widgets] == [4000.0, 4000.0]


def test_the_export_and_playback_peak_rule_is_one():
    from sylc import mvhevc_exporter as me
    m = {'src_transfer': 'smpte2084', 'mastering': {'max_luma': 40000000, 'min_luma': 50}}
    assert me.source_peak_of(m) == pytest.approx(4000.0)
    assert me.sdr_peak_of(m) == pytest.approx(4000.0)
