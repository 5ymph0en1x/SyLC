"""Calibrate the offscreen stereo check independently from any media or GPU."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def measure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools_dev"))
    from probe_synth3d_cuts import check_eyes, sample_eyes

    return lambda source, a, b: check_eyes(*sample_eyes(source, [a, b]))


class Views:
    def __init__(self, left, right, depth):
        self.planes = {0: left, 3: right, 8: depth}

    def synth3d_read_plane(self, slot):
        return self.planes[slot]


@pytest.mark.parametrize("swapped,offset", [(False, 0), (True, 0), (False, 1)])
def test_stereo_direction_and_common_offset(measure, swapped, offset):
    source = np.random.default_rng(33).integers(0, 1024, (512, 1024), dtype=np.uint16)
    depth = np.zeros(source.shape, np.uint32)
    depth[:256] = 65535

    def eye(shift):
        return np.concatenate([np.roll(source[:256], offset + shift, axis=1),
                               np.roll(source[256:], offset - shift, axis=1)])

    left, right = eye(6), eye(-6)
    reference = Views(left, right, depth)
    tested = Views(right, left, depth) if swapped else reference
    result = measure(source, tested, reference)
    assert result["luma_equal"] == (not swapped)
    assert result["center_px"] == pytest.approx(offset, abs=.01)
    assert result["depth_disparity_corr"] == pytest.approx(-1 if swapped else 1, abs=.01)


def test_periodic_texture_cannot_establish_eye_order(measure):
    tile = np.random.default_rng(12).integers(0, 1024, (512, 16), dtype=np.uint16)
    source = np.tile(tile, (1, 64))
    views = Views(source, source, np.zeros(source.shape, np.uint32))
    result = measure(source, views, views)
    assert result["matches"] == 0
    assert "depth_disparity_corr" not in result
