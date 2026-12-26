# -*- coding: utf-8 -*-
"""The native half of the "Shutter glasses" output, on a window that is never shown and
without a Leap Motion. Nothing appears on the screen."""

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _candidate in reversed((_ROOT / "build_py314" / "python" / "Release", _ROOT / "runtime")):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
_DLL_HANDLES = [os.add_dll_directory(str(p)) for p in (_ROOT / "runtime", _ROOT / "ort_tensorrt")
                if p.is_dir()]

native = pytest.importorskip('mvc_demuxer_cpp')
if not hasattr(getattr(native, 'NativeRenderer', None), 'initialize_shutter'):
    pytest.skip('a native module without the shutter output', allow_module_level=True)

from sylc import shutter_policy as policy  # noqa: E402

W, H = 320, 180


@pytest.fixture
def hwnd():
    user32 = ctypes.windll.user32
    user32.CreateWindowExW.restype = ctypes.c_void_p
    user32.CreateWindowExW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    window = user32.CreateWindowExW(0, "STATIC", "shutter test", 0x80000000, 0, 0, 640, 360,
                                    None, None, None, None)
    assert window
    yield window
    user32.DestroyWindow(ctypes.c_void_p(window))


def _eye(seed):
    x, y = np.linspace(0, 1, W)[None, :], np.linspace(0, 1, H)[:, None]
    luma = (30 + 190 * (0.5 + 0.5 * np.sin(9 * x + 5 * seed) * np.cos(7 * y))).astype(np.uint8)
    u = (128 + 60 * np.sin(5 * x[:, ::2] + seed) * np.ones((H // 2, 1))).astype(np.uint8)
    v = (128 + 60 * np.cos(4 * y[::2] + seed) * np.ones((1, W // 2))).astype(np.uint8)
    return tuple(np.ascontiguousarray(p) for p in (luma, u, v))


def _renderer(hwnd):
    r = native.NativeRenderer()
    assert r.initialize(hwnd, 640, 360, False), r.last_error()
    r.set_color_params(1, 0)
    return r


def test_the_arithmetic_passes_its_own_tests():
    program = _ROOT / "build_py314" / "Release" / "shutter_tests.exe"
    if not program.is_file():
        pytest.skip('shutter_tests.exe is not built')
    done = subprocess.run([str(program)], capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stdout[-3000:]


@pytest.mark.parametrize('scale', [(1.0, 1.0), (0.9, 1.25)])
def test_each_eye_is_the_2d_picture_of_its_own_planes(hwnd, scale):
    left, right = _eye(1), _eye(2)
    r = _renderer(hwnd)
    try:
        r.set_picture_scale(*scale)
        flat = []
        for planes in (left, right):
            assert r.set_yuv_frame(*planes, *planes)
            r.set_uniforms(0, 0)
            flat.append(r.render_readback_rgba())
        assert r.set_yuv_frame(*left, *right)
        r.set_uniforms(4, 0)
        eyes = [r.render_readback_eye(i) for i in (0, 1)]
    finally:
        r.shutdown()
    assert np.array_equal(eyes[0], flat[0]) and np.array_equal(eyes[1], flat[1])
    assert not np.array_equal(eyes[0], eyes[1])


def test_subtitles_keep_their_depth(hwnd):
    planes = tuple(np.full(s, v, np.uint8) for s, v in (((H, W), 16), ((H // 2, W // 2), 128), ((H // 2, W // 2), 128)))
    cue = np.full((20, 40, 4), 255, np.uint8)
    r = _renderer(hwnd)

    def left_edge(picture):
        lit = picture[H // 2, :, 0] > 128
        return int(np.argmax(lit))
    try:
        assert r.set_yuv_frame(*planes, *planes) and r.set_subtitle_rgba(cue)
        r.set_uniforms(4, 1, 0.4, 0.4, 0.2, 0.2, 1.0, 0.0, 0.1)      # a tenth of the width, in front
        edges = [left_edge(r.render_readback_eye(i)) for i in (0, 1)]
        r.set_uniforms(4, 1, 0.4, 0.4, 0.2, 0.2, 1.0, 0.0, 0.0)
        level = [left_edge(r.render_readback_eye(i)) for i in (0, 1)]
    finally:
        r.shutdown()
    assert level[0] == level[1] == pytest.approx(0.4 * W, abs=1)
    # In front of the screen: the left eye sees it further right, the right eye further left.
    assert edges[0] == pytest.approx(0.45 * W, abs=1) and edges[1] == pytest.approx(0.35 * W, abs=1)


def test_an_hdr_eye_is_the_picture_of_the_other_outputs(hwnd):
    """The same drawing as everywhere else, light for light, above SDR's white too."""
    left = ((np.linspace(64, 800, W * H).reshape(H, W).astype(np.uint16) if i == 0 else
             np.full((H // 2, W // 2), 512, np.uint16)) for i in range(3))
    left = tuple(np.ascontiguousarray(p) for p in left)
    r = _renderer(hwnd)
    try:
        r.set_color_params(2, 1), r.set_tone_params(1000.0, 2.5), r.set_hdr_params(1000.0, 6.0)
        assert r.set_yuv_frame16(*left, *left, 65535.0 / 1023.0)
        pictures = []
        for mode in (0, 4):
            r.set_uniforms(mode, 0, 0, 0, 0, 0, 6.0, 2.4)
            pictures.append(np.array(r.render_readback_scrgb()))
    finally:
        r.shutdown()
    assert np.array_equal(*pictures) and np.nanmax(pictures[0].view(np.float16)
                                                   if pictures[0].dtype == np.uint16 else pictures[0]) > 6.0


# One lens's opening seen from its first row to its last: the light rises to the whole, stays,
# and falls. 64 rows over four refreshes, two of them lit.
ROWS, LIT = 64, 2.0
SHARES = np.clip(1.5 - np.abs(-2.0 + (np.arange(ROWS) + 0.5) * 4.0 / ROWS), 0.0, 1.0)


@pytest.mark.parametrize('light', [0.25, 1.0, 12.5, -0.4])
def test_in_hdr_each_row_has_its_share_of_the_light_itself(light):
    """scRGB counts light: 12.5 is 1000 cd/m2, and a colour outside BT.709 has a
    negative part, which takes its share like the others."""
    rows = np.array(native._shutter_light_test(True, light, LIT, -2.0, 4.0 / ROWS, ROWS))
    assert rows == pytest.approx(light * SHARES, rel=2e-3, abs=1e-4)
    assert rows[ROWS // 2] == pytest.approx(light, rel=1e-3) and rows[0] == 0.0


def test_in_sdr_the_share_of_light_is_written_in_the_screens_code():
    rows = np.array(native._shutter_light_test(False, 0.8, LIT, -2.0, 4.0 / ROWS, ROWS))
    assert rows == pytest.approx(0.8 * SHARES ** (1 / 2.2), abs=1.01 / 255)


def _screen():
    found = policy.choose_screen(policy.screens())
    if found is None:
        pytest.skip('no screen of 240 Hz or more')
    return found


def _open(hwnd, screen, refreshes, beats, **more):
    r = native.NativeRenderer()
    options = dict(picture_ms=1001 / 24, offset_ms=3.3, lit=2.0, scan=0.5, swap_eyes=False, use_leap=False)
    options.update(more)
    return r, r.initialize_shutter(hwnd, 640, 360, screen.device, float(screen.hz), refreshes, beats, **options)


def test_a_beat_the_glasses_refuse_is_refused_here(hwnd):
    screen = _screen()
    r, opened = _open(hwnd, screen, 5 if screen.hz == 360 else 3, 1)
    assert not opened and 'beat' in r.last_error()
    r.shutdown()


def test_it_opens_takes_pictures_and_closes_time_after_time(hwnd):
    screen = _screen()
    left, right = _eye(1), _eye(2)
    for turn in range(8):
        r, opened = _open(hwnd, screen, *policy.beat_for(23.976, screen.hz))
        assert opened, r.last_error()
        r.set_uniforms(4, 0)
        assert r.present(0)                         # nothing uploaded yet: black, no error
        for i in range(1 + turn % 3):
            assert r.set_yuv_frame(*left, *right)
            r.set_shutter_due(1000.0 + i * 41.7, 45.0)
            started = time.perf_counter()
            assert r.present(1)
            assert time.perf_counter() - started < 0.5
        told = r.shutter_stats()
        assert told['leap'] == 'off' and not told['failed'] and told['refused'] == 0
        r.shutter_forget()
        r.shutter_suspend()
        r.set_shutter(4.0, 2.75, 0.5, True)
        if screen.hz == 360:
            assert r.shutter_stats()['lit'] == 2.0  # 48 beats: never more than two lit
        r.shutdown()
        r.shutdown()


def test_the_same_window_goes_from_sdr_to_hdr_and_back(hwnd):
    """Film after film: the two kinds of picture need a chain each."""
    screen = _screen()
    left, right = _eye(1), _eye(2)
    for hdr in (False, True, False, True):
        r, opened = _open(hwnd, screen, *policy.beat_for(23.976, screen.hz), hdr=hdr)
        assert opened, r.last_error()
        assert r.is_hdr() is hdr and ('HDR' in r.backend_info()) is hdr
        r.set_uniforms(4, 0)
        for i in range(3):
            assert r.set_yuv_frame(*left, *right)
            r.set_shutter_due(1000.0 + i * 41.7, 45.0)
            assert r.present(1)
        time.sleep(0.05)
        told = r.shutter_stats()
        assert told['hdr'] is hdr and not told['failed'], told['failure']
        r.shutdown()


def test_after_a_refusal_the_same_renderer_opens_all_the_same(hwnd):
    """What the player does when a screen will not have HDR: SDR, in the same renderer."""
    screen = _screen()
    options = dict(picture_ms=1001 / 24, offset_ms=3.3, lit=2.0, scan=0.5, swap_eyes=False, use_leap=False)
    place = (hwnd, 640, 360, screen.device, float(screen.hz))
    left, right = _eye(1), _eye(2)
    r = native.NativeRenderer()
    try:
        assert not r.initialize_shutter(*place, 5 if screen.hz == 360 else 3, 1, hdr=True, **options)
        assert r.initialize_shutter(*place, *policy.beat_for(23.976, screen.hz), **options), r.last_error()
        r.set_uniforms(4, 0)
        assert r.set_yuv_frame(*left, *right) and r.present(1), r.last_error()
        assert not r.is_hdr() and not r.shutter_stats()['failed']
    finally:
        r.shutdown()


def test_the_ordinary_renderer_knows_nothing_of_it(hwnd):
    r = _renderer(hwnd)
    try:
        r.set_shutter_due(0.0, 10.0), r.shutter_forget(), r.shutter_suspend()
        assert r.shutter_stats()['leap'] == 'off' and r.present(0)
    finally:
        r.shutdown()


def test_a_brighter_sdr_film_reaches_the_screens_peak_and_keeps_its_tones(hwnd):
    """White at 12.5 (1000 cd/m2), a middle grey at its share of it, black at nothing."""
    codes = np.repeat(np.array([16, 126, 235], np.uint8), W // 3 + 1)[:W]
    luma = np.ascontiguousarray(np.tile(codes, (H, 1)))
    grey = np.full((H // 2, W // 2), 128, np.uint8)
    r = _renderer(hwnd)
    try:
        assert r.set_yuv_frame(luma, grey, grey, luma, grey, grey)
        r.set_uniforms(4, 0, 0, 0, 0, 0, 12.5, 2.2)
        seen = np.array(r.render_readback_scrgb())
    finally:
        r.shutdown()
    seen = seen.view(np.float16) if seen.dtype == np.uint16 else seen
    row = seen.reshape(H, W, 4)[H // 2, :, 0]
    share = (126 - 16) / 219
    assert row[[10, W // 2, W - 10]] == pytest.approx([0.0, 12.5 * share ** 2.2, 12.5], rel=0.01, abs=1e-3)
