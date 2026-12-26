# tests/synth3d/test_contour_layers.py
"""Two layers at depth steps, in the player's own warp (2026-12-06).

The viewer's remaining complaint after the safety-valve work was the contour
of subjects and buildings, on still shots too: one picture stretched by one
depth map leaves a sliver of the wrong colour along every depth step. The
offline prototype (tools_dev/prototype_contour_layers.py, v4) draws such a
contour as two layers -- a soft near layer over a far layer continued behind
it -- at real depth STEPS only; ramps, halos and slopes stay one layer.

`shaders/synth3d_layers.hlsl` is that method in the real-time warp. Judged
blind on the projector: preferred on sharp subjects on four stills, then in
motion in the real player (both layered launches out of four picked, on hair
and on a tall tower; level elsewhere).

Native default: off (the pinned warp tests describe the single-picture warp,
whose bytecode is unchanged); the player turns the layers on,
SYLC_SYNTH3D_CONTOUR_LAYERS=0 keeps the single picture (see
test_widget_synth3d.py).

The two layers share a soft edge (2026-12-06, second lot). A defocused or
hairy contour is a MIX of its two sides over several pixels. The first port
left that mix in the far layer where the cover was low, and the contour was
drawn a second time -- a thin line -- where the near layer had moved away.
Now the far layer is freed from the near colour as the near layer is freed
from the far one, the soft tail beyond the depth's step stays in the matte,
and the two layers always add back to the picture where they are not moved
apart. SYLC_SYNTH3D_LAYERS_BACKGROUND=0 keeps the first port's layers (read
once per process by the native module).

What is pinned here:
  * the native default and the status line;
  * a soft contour is not drawn twice, and a neutral picture stays neutral
    (and the first port, one switch away, still draws it twice);
  * where there is no depth step (flat scene, ramp) the layered warp shows
    the same picture as the historical one;
  * at a step, the subject keeps its width and sits where its disparity puts
    it, in both eyes, and the picture away from the contour is unchanged;
  * Stereo Lab does not run on the layered path;
  * the bytecode of the thirteen layered passes (build provenance).
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

if __name__ == "__main__":      # the rollback test's subprocess (see below)
    import conftest  # noqa: F401  -- the path bootstrap pytest does itself

try:
    import mvc_demuxer_cpp
    _HAVE = (getattr(mvc_demuxer_cpp, "NATIVE_RENDERER_AVAILABLE", False)
             and hasattr(mvc_demuxer_cpp.NativeRenderer,
                         "synth3d_set_contour_layers"))
except Exception:
    _HAVE = False
pytestmark = pytest.mark.skipif(
    os.name != "nt" or not _HAVE, reason="pyd without the contour layers")

_spec = importlib.util.spec_from_file_location(
    "_shader_reference", Path(__file__).with_name(
        "test_v521c_shader_reference.py"))
_reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reference)
_shader_resource_hashes = _reference._shader_resource_hashes

W, H = 640, 360
SIDE = 756
STRENGTH_PCT = 3.0
CONVERGENCE = 0.5
FAR, NEAR = 0.20, 0.80
# The near subject of the "step" scenes, in grid cells; in the picture it
# covers columns 212..427 and rows 71..288. Each layer is 0.3 x 3 % of the
# width from the screen plane, on opposite sides.
GRID_ROWS, GRID_COLS = slice(150, 606), slice(250, 506)
SUBJECT = (212, 427)
SUBJECT_ROWS = (71, 289)
HALF_DISPARITY_PX = 0.5 * 0.03 * 0.3 * W        # 2.88 px per eye
MID_ROWS = slice(110, 250)

# Build provenance of the layered passes (resource ids 138..150), attested
# 2026-12-12: resource 138 carries confidence-gated transport and volume,
# 149/150 the shared trajectory, temporal reveals, aperture and 4:2:0 edge cleanup.
# 143 now uses the horizontal parallax gradient to support weak shoulders.
# 139..142 and 144..148 retain the 2026-12-06 attestation. A mismatch means the layered
# bytecode changed: re-pin consciously, never silently.
_LAYERS_SHA256 = {
    138: "14530d838051483a4a40427f897e0e56f3d3bc2e4920e79b4d8203db39ca7302",  # PS_LAYERS_BASE
    139: "4cb219fab0289eb3fad8256bd9db23797bdeeea912364887b8702adbfa845b21",  # PS_LAYERS_GUIDE
    140: "e1618685e368a4d1ba11ae036e16bb19ac3e4874817c02d6321c65b2b9d0ec16",  # PS_LAYERS_ALIGN
    141: "11c4c465893638533fb6cfdc2cdb60c4968ef9a7fc6a4dc2b8acb8e70b8db0a8",  # PS_LAYERS_SPAN_H
    142: "75a520811b16498fca6cd1a6f34d04caa587514d4a347a4465d93b0d28375f9d",  # PS_LAYERS_SPAN_V
    143: "ce81fa95e23650b39bc9556d61b2b2aa03ec2a711e33cdb6f3502ba98532918a",  # PS_LAYERS_NEAR_H
    144: "df2b926924facd73d049a2143b26ef47ad9447e08cb8658a4ba0c3c29cf5b449",  # PS_LAYERS_NEAR_V
    145: "787fe5c1d2ca99b75db0e52013bd00f7b9befb24e29520045ab8ce94acbf107c",  # PS_LAYERS_EXT_H
    146: "cdece56c350ce24252cff403cec7cebd6d20ddec87dd3efbe95ab80ce88e961e",  # PS_LAYERS_EXT_V
    147: "7d902cd78b3872c1921c221685dec6f74a34e4841bab87d2d473a887ba5ea2ff",  # PS_LAYERS_REF_H
    # 148..150 re-pinned 2026-12-06 (second lot): the two layers share a soft
    # edge. Before: f3a8fc30... / 0d88483d... / db82c107... (first port).
    148: "8edef12aa001159ecd265c6c55d3789bafd45ceebc6428ed8054d7ab16b9b4fd",  # PS_LAYERS_REF_V
    149: "3d084ca8fa78b0876acc493dbab65a4d4728e52b86b447e710c76beba074f5d0",  # PS_LAYERS_LUMA
    150: "35664ac2ef62e749b5277f50ab42ddb914d8e5394725e673f475f124876b2633",  # PS_LAYERS_CHROMA
}


@pytest.fixture
def renderer(d3d_hwnd):
    r = mvc_demuxer_cpp.NativeRenderer()
    assert r.initialize(d3d_hwnd, W, H, False), r.last_error()
    yield r
    r.shutdown()


def _noise():
    """Blocky noise the eye pair can be matched on, constant chroma."""
    rng = np.random.default_rng(12)
    coarse = rng.integers(40, 216, size=(H // 4, W // 4), dtype=np.uint8)
    y = np.kron(coarse, np.ones((4, 4), np.uint8))
    u = v = np.full((H // 2, W // 2), 128, np.uint8)
    return y, u, v


def _two_tone():
    """A light subject on a darker, finely textured ground: the colours the
    layered warp tells its two layers apart with."""
    rng = np.random.default_rng(5)
    y = rng.integers(52, 76, size=(H, W), dtype=np.uint8)
    x0, x1 = SUBJECT[0], SUBJECT[1] + 1
    y0, y1 = SUBJECT_ROWS
    y[y0:y1, x0:x1] = rng.integers(168, 192, size=(y1 - y0, x1 - x0),
                                   dtype=np.uint8)
    u = v = np.full((H // 2, W // 2), 128, np.uint8)
    return y, u, v


def _geometry(kind):
    depth = np.full((SIDE, SIDE), int(FAR * 65535), np.uint16)
    if kind == "step":
        depth[GRID_ROWS, GRID_COLS] = int(NEAR * 65535)
    elif kind == "ramp":
        ramp = np.linspace(FAR, NEAR, SIDE, dtype=np.float64)
        depth[:, :] = (ramp * 65535).astype(np.uint16)[None, :]
    safety = np.full((SIDE, SIDE), 65535, np.uint16)
    ownership = np.zeros((SIDE, SIDE), np.uint16)
    return depth, safety, ownership


_SCENES = {
    "flat": ("flat", _noise),
    "ramp": ("ramp", _noise),
    "step": ("step", _two_tone),
    "step_noise": ("step", _noise),
}


def _render(renderer, layers, scene, stereo_lab=False):
    kind, picture = _SCENES[scene]
    y, u, v = picture()
    depth, safety, ownership = _geometry(kind)
    assert renderer.set_synth3d(True, STRENGTH_PCT, CONVERGENCE, False,
                                stereo_lab=stereo_lab), renderer.last_error()
    renderer.synth3d_set_contour_layers(layers)
    renderer.synth3d_set_test_geometry(depth, depth, safety, ownership)
    renderer.set_yuv_frame(y, u, v)
    assert renderer.present(0), renderer.last_error()
    left = np.asarray(renderer.synth3d_read_plane(0)).copy()
    right = np.asarray(renderer.synth3d_read_plane(3)).copy()
    return {"source": y, "left": left, "right": right}


def _edges(eye):
    """First and last light column of the subject over the mid rows."""
    light = eye[MID_ROWS].astype(np.int16) > 120
    first = light.argmax(axis=1)
    last = light.shape[1] - 1 - light[:, ::-1].argmax(axis=1)
    return float(first.mean()), float(last.mean()), light, first, last


def test_the_native_default_is_the_single_picture_warp(renderer):
    assert renderer.synth3d_contour_layers() is False
    assert renderer.set_synth3d(True, STRENGTH_PCT, CONVERGENCE, False)
    y, u, v = _noise()
    renderer.set_yuv_frame(y, u, v)
    assert renderer.present(0), renderer.last_error()
    assert " layers=off" in renderer.synth3d_status()


def test_the_status_line_names_the_contour_rendering_in_use(renderer):
    _render(renderer, True, "step")
    assert " layers=on" in renderer.synth3d_status()
    _render(renderer, False, "step")
    assert " layers=off" in renderer.synth3d_status()


def test_the_choice_survives_a_restart_of_the_conversion(renderer):
    renderer.synth3d_set_contour_layers(True)
    assert renderer.set_synth3d(True, STRENGTH_PCT, CONVERGENCE, False)
    assert renderer.synth3d_contour_layers() is True
    assert renderer.set_synth3d(False, STRENGTH_PCT, CONVERGENCE, False)
    assert renderer.set_synth3d(True, STRENGTH_PCT, CONVERGENCE, False)
    assert renderer.synth3d_contour_layers() is True


@pytest.mark.parametrize("scene", ["flat", "ramp"])
def test_no_depth_step_no_layers(renderer, scene):
    # One layer everywhere: the same picture as the historical warp, to the
    # rounding of two different samplings of the same depth.
    legacy = _render(renderer, False, scene)
    layered = _render(renderer, True, scene)
    for eye in ("left", "right"):
        diff = np.abs(legacy[eye].astype(np.int16) -
                      layered[eye].astype(np.int16))
        assert diff.max() <= 6
        assert diff.mean() < 0.25


def test_the_instrument_sees_the_subject_in_the_source(renderer):
    first, last, *_ = _edges(_render(renderer, False, "step")["source"])
    assert (first, last) == SUBJECT


@pytest.mark.parametrize("eye,sign", [("left", +1.0), ("right", -1.0)])
def test_at_a_step_the_subject_sits_at_its_disparity_and_keeps_its_width(
        renderer, eye, sign):
    picture = _render(renderer, True, "step")[eye]
    first, last, light, firsts, lasts = _edges(picture)
    assert first == pytest.approx(SUBJECT[0] + sign * HALF_DISPARITY_PX,
                                  abs=1.0)
    assert last == pytest.approx(SUBJECT[1] + sign * HALF_DISPARITY_PX,
                                 abs=1.0)
    # neither stretched nor eaten: the near layer is the subject itself
    assert last - first == pytest.approx(SUBJECT[1] - SUBJECT[0], abs=1.0)
    # one solid subject: no hole, no stray column
    for row in range(light.shape[0]):
        assert light[row, firsts[row]:lasts[row] + 1].all()
    # a clean contour: almost no pixel of a colour between the two layers
    mid = picture[MID_ROWS].astype(np.int16)
    assert ((mid > 95) & (mid < 150)).sum(axis=1).max() <= 3


@pytest.mark.parametrize("scene", ["step", "step_noise"])
def test_only_the_contour_differs_from_the_historical_warp(renderer, scene):
    # Further than the layers' zone from every edge of the subject, the two
    # warps show the same picture.
    legacy = _render(renderer, False, scene)
    layered = _render(renderer, True, scene)
    zone = 26
    keep = np.ones((H, W), bool)
    for x in SUBJECT:
        keep[:, max(0, x - zone):x + zone + 1] = False
    for y in (SUBJECT_ROWS[0], SUBJECT_ROWS[1] - 1):
        keep[max(0, y - zone):y + zone + 1, :] = False
    for eye in ("left", "right"):
        diff = np.abs(legacy[eye].astype(np.int16) -
                      layered[eye].astype(np.int16))
        assert diff[keep].max() <= 6
        # ...and they do differ at the contour: the layers are at work
        assert diff[~keep].max() > 20


# ---- a soft contour ---------------------------------------------------------
SOFT_SIGMA_PX = 1.5
# Thin-line pixels per eye on the soft scenes: about 70..120 with the shared
# soft edge, about 1100 with the first port's layers.
SOFT_LINES_MAX = 300
FIRST_PORT_LINES_MIN = 700


def _soft(subject, ground):
    """The subject of the step scenes with a defocused contour (a gaussian
    of SOFT_SIGMA_PX), a little grain, neutral chroma."""
    rng = np.random.default_rng(5)
    y = np.full((H, W), float(ground))
    y[SUBJECT_ROWS[0]:SUBJECT_ROWS[1], SUBJECT[0]:SUBJECT[1] + 1] = subject
    radius = int(3 * SOFT_SIGMA_PX + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) /
                            SOFT_SIGMA_PX) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        y = np.apply_along_axis(
            lambda line: np.convolve(np.pad(line, radius, mode="edge"),
                                     kernel, mode="valid"), axis, y)
    y = np.clip(np.rint(y) + rng.integers(-2, 3, size=(H, W)), 0, 255)
    u = v = np.full((H // 2, W // 2), 128, np.uint8)
    return y.astype(np.uint8), u, v


def _thin_lines(luma):
    """Pixels more than 5 codes darker (or lighter) than BOTH their
    neighbours 4 px to the left and to the right: a thin vertical line."""
    y = luma.astype(np.int16)
    left, right = np.roll(y, 4, axis=1), np.roll(y, -4, axis=1)
    lines = (y < np.minimum(left, right) - 5) | (y > np.maximum(left, right) + 5)
    lines[:, :4] = False
    lines[:, -4:] = False
    return lines


def _soft_contour(renderer, subject, ground):
    """Thin lines each eye has and the picture has not (within the warp's
    reach), and the largest departure of the chroma from neutral."""
    y, u, v = _soft(subject, ground)
    depth, safety, ownership = _geometry("step")
    assert renderer.set_synth3d(True, STRENGTH_PCT, CONVERGENCE, False,
                                stereo_lab=False), renderer.last_error()
    renderer.synth3d_set_contour_layers(True)
    renderer.synth3d_set_test_geometry(depth, depth, safety, ownership)
    renderer.set_yuv_frame(y, u, v)
    assert renderer.present(0), renderer.last_error()
    planes = [np.asarray(renderer.synth3d_read_plane(i)).astype(np.int16)
              for i in range(6)]
    own = _thin_lines(y)
    reach = 12
    near_own = np.zeros_like(own)
    for shift in range(-reach, reach + 1):
        near_own |= np.roll(own, shift, axis=1)
    lines = [int((_thin_lines(planes[i]) & ~near_own).sum()) for i in (0, 3)]
    chroma = max(int(np.abs(planes[i] - 128).max()) for i in (1, 2, 4, 5))
    return {"lines": lines, "chroma": chroma}


@pytest.mark.parametrize("subject, ground", [(200, 50), (50, 200)])
def test_a_soft_contour_is_not_drawn_twice(renderer, subject, ground):
    result = _soft_contour(renderer, subject, ground)
    assert max(result["lines"]) <= SOFT_LINES_MAX, result
    # Neither layer's colour comes from a texel that has none (black is
    # green in YUV): a neutral picture stays neutral.
    assert result["chroma"] <= 1, result


def test_the_first_port_layers_stay_one_switch_away():
    # The native module reads the switch once per process: a fresh process
    # renders the same scene with SYLC_SYNTH3D_LAYERS_BACKGROUND=0 and still
    # draws the contour twice. (This is also what makes the limit above mean
    # something.)
    env = dict(os.environ, SYLC_SYNTH3D_LAYERS_BACKGROUND="0")
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], env=env,
        cwd=str(Path(__file__).resolve().parent), capture_output=True,
        text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert min(result["lines"]) >= FIRST_PORT_LINES_MIN, result


def test_stereo_lab_does_not_run_on_the_layered_path(renderer):
    # Stereo Lab reads a provenance the layered passes do not produce.
    _render(renderer, False, "step", stereo_lab=True)
    status = renderer.synth3d_status()
    assert "render=v521c+lab " in status and " lab=active" in status
    _render(renderer, True, "step", stereo_lab=True)
    status = renderer.synth3d_status()
    assert "render=v521c " in status and " lab=off" in status


def test_layered_passes_match_the_attested_build():
    assert _shader_resource_hashes(
        mvc_demuxer_cpp.__file__, _LAYERS_SHA256) == _LAYERS_SHA256


if __name__ == "__main__":
    # One soft scene in this process, as the environment sets the layers up;
    # prints {"lines": [left, right], "chroma": n} on the last line.
    _hwnd = conftest._create_window(message_only=True)
    if not _hwnd or not conftest._swapchain_accepts(_hwnd):
        _hwnd = conftest._create_window(message_only=False)
    _renderer = mvc_demuxer_cpp.NativeRenderer()
    assert _renderer.initialize(int(_hwnd), W, H, False)
    try:
        print(json.dumps(_soft_contour(_renderer, 200, 50)))
    finally:
        _renderer.shutdown()
