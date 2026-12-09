# -*- coding: utf-8 -*-
"""HDR on an HDR display (2026-12-09). The widget read the wrong fields of
Windows' display path (rc 87) and believed every display SDR, so HDR was
never shown. Now: Windows' advanced colour state of the monitor that holds
the window; the HDR swap chain for an HDR source only (an SDR source keeps
the SDR chain, byte for byte); overlays placed in the HDR output at their
proper light (subtitles 203 cd/m2, the playback HUD at Windows' SDR white)."""

import ctypes
import os
import sys
from ctypes import Structure, byref, c_int32, c_uint32, sizeof
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _candidate in reversed((_ROOT / "build_py314" / "python" / "Release", _ROOT / "runtime")):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from sylc.native_renderer import native_framepack_widget as nfw  # noqa: E402

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows display configuration')


# ---- what Windows says, read here on its own (targetInfo = uint32 5..7) ----
class _Hdr(Structure):
    _fields_ = [("type", c_uint32), ("size", c_uint32), ("lo", c_uint32), ("hi", c_int32), ("id", c_uint32)]


class _White(Structure):
    _fields_ = [("header", _Hdr), ("level", c_uint32)]


class _Adv(Structure):
    _fields_ = [("header", _Hdr), ("value", c_uint32), ("encoding", c_uint32), ("bpc", c_uint32)]


class _Path(Structure):
    _fields_ = [("data", c_uint32 * 18)]


class _Mode(Structure):
    _fields_ = [("data", c_uint32 * 16)]


def _windows_first_path():
    u = ctypes.windll.user32
    n_p, n_m = c_uint32(0), c_uint32(0)
    if u.GetDisplayConfigBufferSizes(2, byref(n_p), byref(n_m)) or not n_p.value:
        pytest.skip('no active display path')
    paths, modes = (_Path * n_p.value)(), (_Mode * n_m.value)()
    u.QueryDisplayConfig(2, byref(n_p), paths, byref(n_m), modes, None)
    d = paths[0].data
    a = _Adv()
    a.header.type, a.header.size, a.header.lo, a.header.hi, a.header.id = 9, sizeof(_Adv), d[5], d[6], d[7]
    w = _White()
    w.header.type, w.header.size, w.header.lo, w.header.hi, w.header.id = 11, sizeof(_White), d[5], d[6], d[7]
    if u.DisplayConfigGetDeviceInfo(byref(a)) or u.DisplayConfigGetDeviceInfo(byref(w)):
        pytest.skip('display does not answer advanced colour / white level')
    return bool(a.value & 2), w.level / 1000.0


def test_the_display_query_reads_what_windows_reports():
    enabled, white = _windows_first_path()
    got = nfw.query_display_hdr(None)          # no window: the primary display
    assert got == (enabled, pytest.approx(white))


def test_the_white_level_is_in_scrgb_units():
    enabled, white = _windows_first_path()
    assert nfw.query_sdr_white_level() == pytest.approx(white)


@pytest.mark.parametrize(('display', 'source', 'env', 'want'), [
    (True, True, None, True),
    (True, False, None, False),          # an SDR source keeps the SDR chain
    (False, True, None, False),
    (False, False, '1', True),           # forced
    (True, True, '0', False),            # forced off: the rollback
])
def test_the_hdr_output_needs_an_hdr_display_and_an_hdr_source(display, source, env, want):
    environ = {} if env is None else {'SYLC_NATIVE_HDR': env}
    assert nfw.hdr_output(display, source, environ) is want


@pytest.fixture
def widget(qt_app, monkeypatch):
    monkeypatch.delenv('SYLC_NATIVE_HDR', raising=False)
    monkeypatch.setattr(nfw, 'query_display_hdr', lambda hwnd=None: (True, 6.0))
    w = nfw.NativeFramepackWidget()
    yield w
    w._r = None
    w.deleteLater()


def test_an_hdr_source_on_an_hdr_display_asks_for_the_hdr_chain(widget):
    assert widget._hdr is False and widget._display_hdr is True
    assert widget._sdr_white == pytest.approx(6.0)
    widget.set_source_hdr(True)
    assert widget._hdr is True
    widget.set_source_hdr(False)
    assert widget._hdr is False


class _FakeRenderer:
    def __init__(self):
        self.shut = 0

    def shutdown(self):
        self.shut += 1


def test_the_renderer_is_rebuilt_when_the_next_frame_comes_on_the_other_chain(widget):
    # review: not at once -- a window left without a renderer between two films
    # showed white; the next frame rebuilds it, with every cached push forgotten
    fake = widget._r = _FakeRenderer()
    widget._r_hdr = False
    widget.set_source_hdr(False)
    widget._rebuild_if_chain_changed()
    assert fake.shut == 0 and widget._r is fake
    widget._picture_scale_pushed = (1.33, 1.0)
    widget._synth3d_pushed = ('state',)
    widget.set_source_hdr(True)
    assert widget._r is fake and fake.shut == 0          # nothing released yet
    widget._rebuild_if_chain_changed()
    assert fake.shut == 1 and widget._r is None
    assert widget._picture_scale_pushed == (1.0, 1.0) and widget._synth3d_pushed is None


def test_an_sdr_picture_is_never_scaled_by_the_sdr_white(widget):
    # review (critical): the SDR chain shows code values as they are; Windows'
    # SDR white (6.0 here) belongs to the HDR chain only
    assert widget._sdr_white == pytest.approx(6.0)
    assert widget._uniform_white() == 1.0
    widget.set_source_hdr(True)
    assert widget._uniform_white() == pytest.approx(6.0)


@pytest.mark.parametrize(('value', 'hdr'), [(0b011, True), (0b111, False), (0b001, False),
                                            (0b000, False), (0b1011, True)])
def test_auto_colour_management_on_an_sdr_display_is_not_hdr(value, hdr):
    # review: advanced colour is also on for an SDR display with wide colour
    # enforced (Windows 11 automatic colour management)
    assert nfw.hdr_from_advanced_color(value) is hdr


def test_an_eye_window_built_during_an_hdr_film_gets_its_chain_and_peak(qt_app, monkeypatch):
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import NativeDecoderMixin
    monkeypatch.delenv('SYLC_NATIVE_HDR', raising=False)
    monkeypatch.setattr(nfw, 'query_display_hdr', lambda hwnd=None: (False, 1.0))   # projector: SDR
    ref = SimpleNamespace(plane_scale=64.0, source_aspect=0.0, yuv_matrix_sel=2, transfer_sel=1,
                          _source_hdr=True, tone_peak_nits=1500.0)
    host = SimpleNamespace(mvc_embedded_widget=ref, _pg_depth_last=None)
    eye = nfw.NativeFramepackWidget()
    try:
        NativeDecoderMixin._seed_eye_window_params(host, eye)
        assert eye._source_hdr is True and eye._hdr is False
        assert eye.transfer_sel == 2 and eye.tone_peak_nits == 1500.0
    finally:
        eye.deleteLater()


def test_ensure_always_matches_the_selector_to_the_chain():
    assert nfw._retarget_transfer(1, False) == 2 and nfw._retarget_transfer(2, True) == 1
    assert nfw._retarget_transfer(4, True) == 3 and nfw._retarget_transfer(0, True) == 0


# ---- the HDR output, read back from the GPU ----
PLANE_SCALE = 65535.0 / 1023.0


def _renderer(scrgb=True):
    native = pytest.importorskip('mvc_demuxer_cpp')
    if scrgb and not hasattr(native.NativeRenderer, 'render_readback_scrgb'):
        pytest.fail('native module without render_readback_scrgb')
    hwnd = ctypes.windll.user32.CreateWindowExW(0, 'STATIC', 'hdr-display-test', 0, 0, 0, 4, 4,
                                                None, None, None, None)
    r = native.NativeRenderer()
    assert r.initialize(int(hwnd), 64, 64, False), r.last_error()
    return r, hwnd


def _pq_grey(nits):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    y = (nits / 10000.0) ** m1
    e = ((c1 + c2 * y) / (1 + c3 * y)) ** m2
    code = int(round(64 + 876 * e))
    return (np.full((64, 64), code, np.uint16), np.full((32, 32), 512, np.uint16),
            np.full((32, 32), 512, np.uint16))


def test_an_hdr_picture_with_its_overlays_in_the_hdr_output():
    r, hwnd = _renderer()
    try:
        r.set_color_params(2, 1)                              # PQ -> scRGB (HDR display)
        r.set_tone_params(1000.0, 203.0 / 80.0)
        r.set_yuv_frame16(*_pq_grey(100.0), None, None, None, PLANE_SCALE)
        r.set_uniforms(0, 0, 0.0, 0.0, 1.0, 1.0, 6.0, 0.0)
        px = r.render_readback_scrgb()
        assert px.shape == (64, 64, 4) and px.dtype == np.float32
        # 100 cd/m2, neutral: chroma 512 is the exact neutral since the limited-range
        # expansion of the HDR paths (the 10-bit code rounds the level to 99.9 cd/m2)
        assert px[32, 32, :3] == pytest.approx([1.25] * 3, rel=0.005)
        assert abs(float(px[32, 32, 0]) - float(px[32, 32, 1])) < 1e-3
        r.set_subtitle_rgba(np.full((64, 64, 4), 255, np.uint8))
        r.set_uniforms(0, 1, 0.0, 0.0, 1.0, 1.0, 6.0, 0.0)
        px = r.render_readback_scrgb()
        assert px[32, 32, :3] == pytest.approx([203.0 / 80.0] * 3, rel=0.02)  # graphics white
        r.set_uniforms(0, 0, 0.0, 0.0, 1.0, 1.0, 6.0, 0.0)
        hud = np.zeros((64, 64, 4), np.uint8)
        hud[..., :3], hud[..., 3] = 128, 255
        r.set_hud_rgba(hud)
        r.set_hud_state(True, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0)
        px = r.render_readback_scrgb()
        assert px[32, 32, :3] == pytest.approx([(128 / 255) ** 2.2 * 6.0] * 3, rel=0.03)  # SDR white
    finally:
        r.shutdown()
        ctypes.windll.user32.DestroyWindow(hwnd)


def test_the_sdr_output_of_a_picture_and_its_overlays_is_unchanged():
    r, hwnd = _renderer(scrgb=False)
    try:
        r.set_color_params(1, 0)                              # an SDR picture
        y = np.full((64, 64), 120, np.uint8)
        u = np.full((32, 32), 128, np.uint8)
        r.set_yuv_frame(y, u, u.copy())
        r.set_subtitle_rgba(np.full((64, 64, 4), 255, np.uint8))
        r.set_uniforms(0, 1, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0)  # subtitle on the left half
        px = r.render_readback_rgba()
        assert tuple(px[32, 10, :3]) == (255, 255, 255)
        want = round((120 - 16) * 255 / 219)
        assert abs(int(px[32, 50, 0]) - want) <= 1
    finally:
        r.shutdown()
        ctypes.windll.user32.DestroyWindow(hwnd)


class _Widget:
    def __init__(self, display_hdr):
        self._display_hdr, self._source_hdr, self._hdr = display_hdr, False, False
        self.yuv_matrix_sel = self.transfer_sel = 0
        self.asked = []

    def set_source_hdr(self, hdr):
        self.asked.append(hdr)
        self._source_hdr = hdr
        self._hdr = nfw.hdr_output(self._display_hdr, hdr, {})


@pytest.mark.parametrize(('trc', 'source_hdr', 'on_hdr', 'on_sdr'), [
    ('smpte2084', True, (2, 1), (2, 2)),
    ('arib-std-b67', True, (2, 3), (2, 4)),
    ('bt709', False, (2, 0), (2, 0)),
])
def test_the_player_gives_each_widget_its_chain_before_its_selectors(monkeypatch, trc, source_hdr,
                                                                     on_hdr, on_sdr):
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import apply_hevc_colour
    monkeypatch.delenv('SYLC_NATIVE_HDR', raising=False)
    monkeypatch.delenv('SYLC_HLG_RENDER', raising=False)
    hdr_screen, sdr_screen = _Widget(True), _Widget(False)
    apply_hevc_colour([hdr_screen, sdr_screen], SimpleNamespace(color_space='bt2020nc', color_trc=trc))
    assert hdr_screen.asked == [source_hdr] and sdr_screen.asked == [source_hdr]
    assert (hdr_screen.yuv_matrix_sel, hdr_screen.transfer_sel) == on_hdr
    assert (sdr_screen.yuv_matrix_sel, sdr_screen.transfer_sel) == on_sdr


def test_hlg_shown_the_old_way_keeps_the_sdr_chain(monkeypatch):
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import apply_hevc_colour
    monkeypatch.delenv('SYLC_NATIVE_HDR', raising=False)
    monkeypatch.setenv('SYLC_HLG_RENDER', '0')
    w = _Widget(True)
    apply_hevc_colour([w], SimpleNamespace(color_space='bt2020nc', color_trc='arib-std-b67'))
    assert w.asked == [False] and w.transfer_sel == 0


def test_an_hdr_colour_is_decoded_as_the_standard_says():
    # BT.2100 limited range: Y' = (Y - 64) / 876, Cb / Cr = (C - 512) / 896, BT.2020 NCL
    r, hwnd = _renderer()
    try:
        r.set_color_params(2, 1)
        codes = (500, 420, 690)                        # a saturated orange-red, PQ
        y = np.full((64, 64), codes[0], np.uint16)
        u = np.full((32, 32), codes[1], np.uint16)
        v = np.full((32, 32), codes[2], np.uint16)
        r.set_yuv_frame16(y, u, v, None, None, None, PLANE_SCALE)
        r.set_uniforms(0, 0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0)
        got = r.render_readback_scrgb()[32, 32, :3]
    finally:
        r.shutdown()
        ctypes.windll.user32.DestroyWindow(hwnd)
    yy, cb, cr = (codes[0] - 64) / 876, (codes[1] - 512) / 896, (codes[2] - 512) / 896
    rgb = np.array([yy + 1.4746 * cr, yy - 0.16455 * cb - 0.57135 * cr, yy + 1.8814 * cb])
    from sylc.export_sdr import pq_nits
    lin2020 = pq_nits(rgb)
    m = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
    want = m @ lin2020 / 80.0
    assert got == pytest.approx(want, rel=0.01, abs=0.002)
