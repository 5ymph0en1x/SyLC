# -*- coding: utf-8 -*-
"""HDR adapted to the display (2026-12-09, user: « Oui, adapte-la »). The player
showed PQ in absolute light: on a 400 cd/m2 display next to a 480 cd/m2 desktop
the film looked very dark, and its highlights were clipped by the panel. Now:
the BT.2390 EETF from the film's peak (x the brightness gain) to the display's
peak, and an HDR brightness (as mastered / brighter / like the desktop)."""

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

from sylc import export_sdr as xs  # noqa: E402


# ---- the curve and the gain ----
def test_the_eetf_is_the_sdr_curve_with_another_target():
    nits = np.linspace(0, 1500, 301)
    assert xs.eetf(nits, 1000.0, 100.0) == pytest.approx(xs.sdr_tone(nits, 1000.0), rel=1e-9)


def test_a_display_brighter_than_the_film_changes_nothing():
    nits = np.array([0.0, 5.0, 100.0, 600.0])
    assert xs.eetf(nits, 600.0, 1000.0) == pytest.approx(nits, rel=1e-9)


def test_the_film_peak_lands_on_the_display_peak_and_the_low_tones_stay():
    out = xs.eetf(np.array([2.0, 20.0, 1000.0, 4000.0]), 1000.0, 400.0)
    assert out[:2] == pytest.approx([2.0, 20.0], rel=1e-9)
    assert out[2] == pytest.approx(400.0, rel=1e-4) and out[3] == pytest.approx(400.0, rel=1e-4)


@pytest.mark.parametrize(('level', 'white', 'gain'), [
    ('mastered', 6.0, 1.0),
    # 'desktop' scales the film the way Windows scales the desktop: scRGB 1.0 at the
    # SDR white (x6 at 480 cd/m2) -- the light of the screenshot preview, the user's
    # reference (2026-12-09); 203 -> SDR white (x2.36) was still twice too dark
    ('desktop', 6.0, 6.0),
    ('brighter', 6.0, 6.0 ** 0.5),
    ('desktop', 1.25, 1.25),                 # a 100 cd/m2 desktop
    ('desktop', 0.5, 1.0),                   # never under the mastering
    ('nonsense', 6.0, 6.0),                  # an unknown value: the default
])
def test_the_brightness_gain(level, white, gain):
    assert xs.hdr_brightness_gain(level, white) == pytest.approx(gain)


def test_the_hdr_picture_keeps_its_hue_when_compressed():
    lin = np.array([[[800.0, 300.0, 50.0]]])
    out = xs.hdr_display_rgb(lin, 1000.0, 400.0, 1.0)
    assert out[0, 0] / out[0, 0, 0] == pytest.approx(lin[0, 0] / lin[0, 0, 0], rel=1e-6)
    assert out.max() <= 400.0 / 80.0 + 1e-6                         # scRGB, at most the display


# ---- the GPU's HDR output is the mirror ----
PLANE_SCALE = 65535.0 / 1023.0


def _pq_code(nits):
    return int(round(64 + 876 * float(xs.pq_signal(nits))))


@pytest.mark.parametrize(('display_peak', 'gain'), [(400.0, 1.0), (400.0, 6.0),
                                                    (0.0, 1.0), (1000.0, 1.5)])
def test_the_gpu_hdr_output_is_the_mirror(display_peak, gain):
    native = pytest.importorskip('mvc_demuxer_cpp')
    if not hasattr(native.NativeRenderer, 'set_hdr_params'):
        pytest.fail('native module without set_hdr_params')
    hwnd = ctypes.windll.user32.CreateWindowExW(0, 'STATIC', 'hdr-adapt-test', 0, 0, 0, 4, 4,
                                                None, None, None, None)
    r = native.NativeRenderer()
    assert r.initialize(int(hwnd), 16, 16, False), r.last_error()
    try:
        r.set_color_params(2, 1)
        r.set_tone_params(1000.0, 2.5375)
        r.set_hdr_params(display_peak, gain)
        r.set_uniforms(0, 0, 0.0, 0.0, 1.0, 1.0, 6.0, 0.0)
        for nits in (1.0, 7.5, 50.0, 100.0, 203.0, 600.0, 1000.0):
            code = _pq_code(nits)
            c = np.full((8, 8), 512, np.uint16)
            r.set_yuv_frame16(np.full((16, 16), code, np.uint16), c, c.copy(), None, None, None,
                              PLANE_SCALE)
            got = float(r.render_readback_scrgb()[8, 8, 1])
            level = float(xs.pq_nits(np.array([(code - 64) / 876.0]))[0])
            lin = np.array([[[level, level, level]]])
            want = float(xs.hdr_display_rgb(lin, 1000.0, display_peak, gain)[0, 0, 1])
            assert got == pytest.approx(want, rel=0.01, abs=0.002), (nits, got, want)
    finally:
        r.shutdown()
        ctypes.windll.user32.DestroyWindow(hwnd)



def test_like_the_desktop_is_the_screenshot_preview_without_its_clipping():
    # The preview of Win+Shift+S shows the HDR output as SDR: v (scRGB, <= 1) at
    # v x the SDR white. 'desktop' gives the same light below the knee, and folds
    # what the preview clips into the display's peak.
    gain = xs.hdr_brightness_gain('desktop', 6.0)
    # below the knee (from ~20 cd/m2 of the film with gain 6 into a 400 cd/m2 panel)
    lin = np.array([[[2.0, 2.0, 2.0]], [[7.7, 7.7, 7.7]], [[15.0, 15.0, 15.0]]])
    ours = xs.hdr_display_rgb(lin, 1000.0, 400.0, gain) * 80.0
    preview = np.minimum(lin / 80.0, 1.0) * 6.0 * 80.0
    assert ours[..., 0] == pytest.approx(preview[..., 0], rel=0.01)
    bright = xs.hdr_display_rgb(np.array([[[600.0, 600.0, 600.0]]]), 1000.0, 400.0, gain) * 80.0
    assert 300.0 < bright[0, 0, 0] <= 400.0                          # fitted, not cut



# ---- the four minors of the adaptation review ----
def test_a_display_brighter_than_a_wrong_maxcll_shows_the_light_above_it():
    # minor 4: with the display at least as bright as the declared peak, light
    # above a too-low MaxCLL was clipped at it; the display's own peak bounds it now
    out = xs.eetf(np.array([500.0, 900.0, 1500.0]), 600.0, 1000.0)
    assert out == pytest.approx([500.0, 900.0, 1000.0], rel=1e-6)


def _hdr_readback(tone_peak, transfer, display_peak=400.0):
    native = pytest.importorskip('mvc_demuxer_cpp')
    hwnd = ctypes.windll.user32.CreateWindowExW(0, 'STATIC', 'hdr-minor-test', 0, 0, 0, 4, 4,
                                                None, None, None, None)
    r = native.NativeRenderer()
    assert r.initialize(int(hwnd), 16, 16, False), r.last_error()
    try:
        r.set_color_params(2, transfer)
        r.set_tone_params(tone_peak, 2.5375)
        r.set_hdr_params(display_peak, 1.0)
        r.set_uniforms(0, 0, 0.0, 0.0, 1.0, 1.0, 6.0, 0.0)
        code = _pq_code(2000.0)
        c = np.full((8, 8), 512, np.uint16)
        r.set_yuv_frame16(np.full((16, 16), code, np.uint16), c, c.copy(), None, None, None,
                          PLANE_SCALE)
        if transfer == 1:
            return float(r.render_readback_scrgb()[8, 8, 1])
        return int(r.render_readback_rgba()[8, 8, 1])
    finally:
        r.shutdown()
        ctypes.windll.user32.DestroyWindow(hwnd)


def test_the_former_sdr_curve_keeps_the_film_peak_for_the_hdr_output():
    # minor 2: a negative tone peak asks the former SDR curve; the HDR output
    # still fits from the film's real peak (4000), not from 1000
    assert _hdr_readback(-4000.0, 1) == pytest.approx(_hdr_readback(4000.0, 1), rel=1e-4)
    assert _hdr_readback(-4000.0, 1) != pytest.approx(_hdr_readback(0.0, 1), rel=1e-3)
    assert _hdr_readback(-4000.0, 2) == _hdr_readback(0.0, 2)       # SDR: the former curve
