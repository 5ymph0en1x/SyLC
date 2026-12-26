"""Reproducible checks for stereo face relief, without retaining video fixtures."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

m = pytest.importorskip("mvc_demuxer_cpp")
relief = getattr(m, "_synth3d_face_relief_test", None)
requires_relief = pytest.mark.skipif(relief is None, reason="pre-RC3 native extension")


def test_redistributed_face_weights():
    root = Path(__file__).resolve().parents[2] / "models" / "face"
    for filename, digest in (
        ("face_detection_short_range.onnx",
         "2f2689b040becf555706d2cb978d2f0e3296ea82413734fba9a856c66c5f2b17"),
        ("face_mesh_Nx3x192x192.onnx",
         "3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f"),
    ):
        assert sha256((root / filename).read_bytes()).hexdigest() == digest
    assert "Apache License" in (root / "LICENSE.txt").read_text()
    assert "Google" in (root / "NOTICE.txt").read_text()


@requires_relief
def test_projection_and_subject_plane():
    near, far = relief([-.16, .16], [0, 40], [True, True])
    assert .6 < near[0] < .8
    assert .4 < far[0] < .6
    assert near[1] == pytest.approx(.6)
    assert near[2] == pytest.approx(.25 + .65 * (.6 - .25))
    assert not near[3] and not far[3]


@requires_relief
def test_occlusion_and_uncertain_detection():
    hidden, = relief([-.16], [0], [False], occluder=.97)
    assert hidden[0] == pytest.approx(.97, abs=1/65535)
    weak, = relief([-.16], [0], [False], score=.25)
    assert weak[:3] == pytest.approx((.6, .6, .25))


@requires_relief
def test_expression_response_and_cut():
    a, b, c, d = relief([-.08, -.09, -.09, .11],
                         [0, 42, 84, 126], [False, False, True, False])
    assert a[0] < b[0] < c[0]  # noise damped and history cleared on cut
    assert d[0] < .6           # large expression change follows immediately
    assert [r[3] for r in (a, b, c, d)] == [False, True, False, True]


@requires_relief
def test_miss_keeps_no_old_mesh_or_one_frame_flash():
    rows = relief([-.12, np.nan, -.12, -.12, np.nan],
                  [0, 42, 84, 126, 168], [False]*4 + [True])
    assert rows[0][0] > .6
    assert rows[1][0] == pytest.approx(.6)
    assert 0 < rows[0][2] - rows[1][2] < .02
    assert rows[2][0] == pytest.approx(.6)
    assert rows[3][0] > .6
    assert rows[4][:3] == pytest.approx((.6, .6, .25))


@requires_relief
@pytest.mark.parametrize("time", [10, 52, 460])
def test_seek_or_repeat_resets_local_depth(time):
    a, b = relief([-.08, -.09], [52, time], [False, False])
    fresh, = relief([-.09], [time], [True])
    assert b == fresh


@requires_relief
def test_scale_outlier_is_not_a_source_cut():
    source = np.linspace(0, 1, 4096, dtype=np.float32)
    other = np.random.default_rng(42).permutation(source)
    st = m.DepthStabilizer(len(source))
    st.step(source)
    _, cut = st.step(other, continuing_source=True)
    assert not cut
    _, cut = st.step(other, continuing_source=True, scene_change=1.)
    assert cut


@requires_relief
def test_confirmed_inversion_still_resets():
    source = np.linspace(0, 1, 4096, dtype=np.float32)
    st = m.DepthStabilizer(len(source))
    original, _ = st.step(source)
    held, cut = st.step(1 - source, continuing_source=True)
    assert not cut
    assert np.corrcoef(held, original)[0, 1] > .99
    _, cut = st.step(1 - source, continuing_source=True)
    assert cut
