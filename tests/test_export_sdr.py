# -*- coding: utf-8 -*-
"""HDR export lot 1, task 4: the SDR conversion of the screen, done off screen
for the export (same shader function, same 8-bit target), and the HLG branch
of that function.

The GPU tests drive the native renderer; the build output wins over runtime/
so a rebuild is tested before it is promoted (same prelude as test_cut_gate)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _candidate in reversed((_ROOT / "build_py314" / "python" / "Release", _ROOT / "runtime")):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
_DLL_HANDLES = [os.add_dll_directory(str(p)) for p in (_ROOT / "runtime", _ROOT / "ort_tensorrt")
                if p.is_dir()]

from sylc import export_sdr as xs  # noqa: E402

W, H = 256, 128


def _pq_code(nits):
    """10-bit limited-range code of a PQ level."""
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    y = (nits / 10000.0) ** m1
    ep = ((c1 + c2 * y) / (1 + c3 * y)) ** m2
    return int(round(64 + 876 * ep))


def test_pq_and_hlg_reference_levels():
    assert xs.pq_nits(np.array([(_pq_code(100) - 64) / 876.0]))[0] == pytest.approx(100, rel=0.01)
    # BT.2100: HLG 75 % is reference white, 203 cd/m2 on a 1000 cd/m2 display
    e = np.array([[0.75, 0.75, 0.75]])
    assert xs.hlg_nits(e)[0, 0] == pytest.approx(203.0, rel=0.01)


def _sdr_code(nits, peak=1000.0):
    # the curve since 2026-12-09: BT.2390 EETF to a 100 cd/m2 display, BT.1886 encode
    return round(255 * (float(xs.sdr_tone(np.array([nits]), peak)[0]) / 100.0) ** (1 / 2.4))


@pytest.mark.parametrize(('transfer', 'code', 'want'), [
    ('pq', None, _sdr_code(100.0)),
    ('hlg', 64 + round(876 * 0.75), _sdr_code(203.0)),        # HLG reference white
])
def test_a_grey_reaches_the_screen_value(transfer, code, want):
    code = _pq_code(100) if code is None else code
    y = np.full((4, 4), code, np.uint16)
    c = np.full((2, 2), 512, np.uint16)
    rgb = xs.reference_rgb8(y, c, c, matrix_sel=2, transfer=transfer)
    # the shader's BT.2020 -> 709 rows sum to 1 +- 1e-4: a grey may differ by one code per channel
    assert all(abs(int(rgb[1, 1, k]) - want) <= 1 for k in range(3))


def test_rgb_to_bt709_limited_i420():
    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[...] = 255
    y, u, v = xs.rgb8_to_i420_bt709(rgb)
    assert y.shape == (4, 4) and u.shape == v.shape == (2, 2)
    assert int(y[0, 0]) == 235 and int(u[0, 0]) == 128 and int(v[0, 0]) == 128
    rgb[...] = 0
    y, u, v = xs.rgb8_to_i420_bt709(rgb)
    assert int(y[0, 0]) == 16


@pytest.mark.parametrize(('trc', 'hdr_display', 'sel'), [
    ('smpte2084', True, 1), ('smpte2084', False, 2), ('arib-std-b67', True, 3),
    ('arib-std-b67', False, 4), ('bt709', True, 0), (None, False, 0),
])
def test_transfer_selector_follows_the_rule(trc, hdr_display, sel):
    assert xs.transfer_sel_for(trc, hdr_display, environ={}) == sel


def test_the_hlg_switch_keeps_the_old_render():
    assert xs.transfer_sel_for('arib-std-b67', True, environ={xs.HLG_ENV: '0'}) == 0
    assert xs.transfer_sel_for('arib-std-b67', False, environ={xs.HLG_ENV: '0'}) == 0


def _picture(transfer):
    rng = np.random.default_rng(7)
    y = (64 + (np.arange(W)[None, :] * 3 + np.arange(H)[:, None] * 5) % 876).astype(np.uint16)
    # chroma constant over 8x8 chroma blocks (16x16 pixels): the comparison skips block edges
    blocks = rng.integers(300, 724, size=(H // 16, W // 16, 2))
    u = np.repeat(np.repeat(blocks[..., 0], 8, 0), 8, 1).astype(np.uint16)
    v = np.repeat(np.repeat(blocks[..., 1], 8, 0), 8, 1).astype(np.uint16)
    return y, u, v


def _interior_mask():
    m = np.zeros((H, W), bool)
    for by in range(0, H, 16):
        for bx in range(0, W, 16):
            m[by + 2:by + 14, bx + 2:bx + 14] = True
    return m


@pytest.mark.parametrize('transfer', ['pq', 'hlg'])
def test_the_gpu_conversion_is_the_reference(transfer):
    native = pytest.importorskip('mvc_demuxer_cpp')
    if not hasattr(native.NativeRenderer, 'render_readback_rgba'):
        pytest.skip('native module built without render_readback_rgba')
    y, u, v = _picture(transfer)
    conv = xs.SdrConverter(W, H, matrix_sel=2)
    try:
        rgba = conv.render_rgb(y, u, v, transfer)
    finally:
        conv.close()
    want = xs.reference_rgb8(y, u, v, matrix_sel=2, transfer=transfer)
    m = _interior_mask()
    diff = np.abs(rgba[..., :3].astype(int) - want.astype(int))[m]
    assert diff.max() <= 1, f'max difference {diff.max()}'


def test_convert_gives_bt709_i420_planes():
    native = pytest.importorskip('mvc_demuxer_cpp')
    if not hasattr(native.NativeRenderer, 'render_readback_rgba'):
        pytest.skip('native module built without render_readback_rgba')
    y, u, v = _picture('pq')
    conv = xs.SdrConverter(W, H, matrix_sel=2)
    try:
        oy, ou, ov = conv.convert(y, u, v, 'pq')
    finally:
        conv.close()
    assert oy.dtype == np.uint8 and oy.shape == (H, W) and ou.shape == ov.shape == (H // 2, W // 2)
    want = xs.rgb8_to_i420_bt709(xs.reference_rgb8(y, u, v, matrix_sel=2, transfer='pq'))
    assert np.abs(oy.astype(int) - want[0].astype(int))[_interior_mask()].max() <= 1
