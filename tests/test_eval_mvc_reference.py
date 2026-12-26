"""Pure parts of the native-stereo reference tool (plan 2026-12-06, step 0.2).

tools_dev/eval_mvc_reference.py scores the 2D->3D conversion of a 3D
Blu-ray's left view against the disc's real right view. Its numbers only
mean something if the comparison is scale-free (a film's depth budget and
convergence are its makers' choice), if the model of what the warp does with
a published map is the shader's, and if the map is laid over the right rows
of a letterboxed picture. These tests pin those three things; the decoder,
the renderer and the matcher are exercised by running the tool.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools_dev" / "eval_mvc_reference.py"

try:
    _path_before = list(sys.path)
    SPEC = importlib.util.spec_from_file_location(
        "eval_mvc_reference", MODULE_PATH)
    ref = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(ref)
    sys.path[:] = _path_before      # the tool's own bootstrap stays its own
    _HAVE = True
except Exception:                    # no native module / no OpenCV
    _HAVE = False
pytestmark = pytest.mark.skipif(not _HAVE, reason="tool not importable here")


def _field(shape=(60, 120), seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=shape).astype(np.float32)


def test_compare_is_blind_to_the_films_depth_budget_and_convergence():
    synth = _field()
    real = 2.5 * synth + 0.7          # deeper, converged elsewhere
    ok = np.ones(synth.shape, bool)
    scores = ref.compare(real, ok, synth, ok)
    assert scores["spearman"] == pytest.approx(1.0, abs=1e-4)
    assert scores["fit_gain"] == pytest.approx(2.5, abs=1e-3)
    assert scores["fit_offset_pct"] == pytest.approx(0.7, abs=1e-3)
    assert scores["fit_r2"] == pytest.approx(1.0, abs=1e-4)
    assert scores["residual_rms_pct"] == pytest.approx(0.0, abs=1e-3)


def test_compare_reports_an_inverted_ordering_as_negative():
    synth = _field(seed=1)
    ok = np.ones(synth.shape, bool)
    scores = ref.compare(-synth, ok, synth, ok)
    assert scores["spearman"] == pytest.approx(-1.0, abs=1e-4)
    assert scores["fit_gain"] < 0


def test_compare_refuses_a_frame_with_almost_no_common_valid_pixels():
    synth = _field(seed=2)
    ok = np.zeros(synth.shape, bool)
    ok[:2, :10] = True
    assert ref.compare(synth, ok, synth, ok) is None


def test_compare_only_uses_pixels_valid_in_both_maps():
    synth = _field(seed=3)
    real = synth.copy()
    real_ok = np.ones(synth.shape, bool)
    synth_ok = np.ones(synth.shape, bool)
    real[:, :60] = -real[:, :60]      # garbage where the real map is invalid
    real_ok[:, :60] = False
    scores = ref.compare(real, real_ok, synth, synth_ok)
    assert scores["spearman"] == pytest.approx(1.0, abs=1e-4)
    assert scores["valid_pct"] == pytest.approx(50.0, abs=0.1)


# --------------------------- the warp's use of a published map (shader)
CONV = 0.62


def _pred(nearness, safety):
    return float(ref.predicted_disparity(
        np.array([[nearness]], np.float32), np.array([[safety]], np.float32),
        CONV)[0, 0])


def test_predicted_disparity_is_zero_at_the_convergence_plane():
    assert _pred(CONV, 1.0) == pytest.approx(0.0, abs=1e-6)


def test_predicted_disparity_rises_with_nearness_on_both_sides():
    values = [_pred(n, 1.0) for n in np.linspace(0.0, 1.0, 41)]
    assert np.all(np.diff(values) > 0)
    assert values[0] < 0 < values[-1]


def test_predicted_disparity_matches_the_shaders_knees():
    # Identity below the knee (0.68 near, 0.76 far), compressed above it:
    # at z = 1 the curve keeps knee + (1-knee)/(1+1.6(1-knee)) of the span.
    near_span, far_span = 1.0 - CONV, CONV
    assert _pred(CONV + 0.5 * near_span, 1.0) == pytest.approx(
        0.5 * near_span, rel=1e-5)
    assert _pred(1.0, 1.0) == pytest.approx(
        (0.68 + 0.32 / (1.0 + 1.6 * 0.32)) * near_span, rel=1e-5)
    assert _pred(0.0, 1.0) == pytest.approx(
        -(0.76 + 0.24 / (1.0 + 1.6 * 0.24)) * far_span, rel=1e-5)


@pytest.mark.parametrize("nearness", [0.05, 0.9])
def test_an_unsafe_texel_keeps_eight_percent_toward_the_screen_plane(nearness):
    full = _pred(nearness, 1.0)
    assert _pred(nearness, 0.0) == pytest.approx(0.08 * full, rel=1e-5)
    assert _pred(nearness, 0.22) == pytest.approx(0.08 * full, rel=1e-5)
    assert _pred(nearness, 0.88) == pytest.approx(full, rel=1e-5)
    # A far object that turns unsafe moves TOWARD the viewer, a near one away.
    assert abs(_pred(nearness, 0.4)) < abs(full)


# ------------------------------------------- map laid over the picture
def test_grid_map_covers_the_whole_picture_without_a_crop():
    grid = np.linspace(0, 1, 6 * 8, dtype=np.float32).reshape(6, 8)
    out = ref._nearness_on_picture(grid, "state=running crop_ready=0",
                                   (54, 96), (1080, 1920))
    assert out.shape == (54, 96) and np.isfinite(out).all()


def test_grid_map_lands_on_the_active_rows_of_a_letterboxed_picture():
    grid = np.ones((6, 8), np.float32)
    status = "crop=140:140:1920:1080 crop_conf=0.90 crop_ready=1"
    out = ref._nearness_on_picture(grid, status, (54, 96), (1080, 1920))
    assert np.isnan(out[:7]).all() and np.isnan(out[47:]).all()
    assert np.isfinite(out[7:47]).all()


def test_grid_map_is_refused_when_the_crop_leaves_almost_nothing():
    grid = np.ones((6, 8), np.float32)
    status = "crop=500:500:1920:1080 crop_ready=1"
    assert ref._nearness_on_picture(grid, status, (54, 96),
                                    (1080, 1920)) is None


# ------------------------------------------------------ source selection
def test_a_matroska_file_is_read_directly():
    source = ref.StereoSource(Path("some_film.mkv"))
    assert (source.kind, source.path.name) == ("mkv", "some_film.mkv")
    assert source.base_is_right is False and source.dual_pair is None
    source.close()                    # nothing was mounted: a no-op


def test_a_bare_ssif_is_read_without_touching_any_disc_image():
    source = ref.StereoSource(Path("00001.ssif"))
    assert source.kind == "ssif" and source.duration_s == 0.0
    source.close()


def test_only_an_image_this_tool_mounted_is_dismounted(monkeypatch):
    from sylc import bluray_disc
    calls = []
    monkeypatch.setattr(bluray_disc, "dismount_iso", calls.append)
    source = ref.StereoSource(Path("some_film.mkv"))
    source._mounted_iso = None        # already mounted by the user: keep it
    source.close()
    assert calls == []
    source._mounted_iso = "film.iso"  # mounted for this run
    source.close()
    source.close()
    assert calls == ["film.iso"]


def test_tied_depth_values_do_not_correlate_by_raster_order():
    i = np.arange(10000).reshape(100, 100)
    mask = np.ones_like(i, bool)
    a, b = i % 2, i // 2 % 2
    assert ref.compare(a, mask, b, mask)["spearman"] == 0
    assert ref.compare(i, mask, np.zeros_like(i), mask)["spearman"] is None
    assert ref._spearman(i, i * 0, mask) is None
    assert ref._spearman(a, a, mask) == 1


def test_low_grid_weights_partial_boxes_and_clamps_borders():
    grid = np.zeros((17, 18), np.float32)
    grid[-1, 16:] = 1.
    np.testing.assert_allclose(ref._low_depth(grid),
                               [[1/16, 3/16], [3/16, 9/16]], atol=1/65535)
