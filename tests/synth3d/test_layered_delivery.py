"""Offscreen D3D11 regression tests for timed, layered synthesis."""
import numpy as np
import pytest

m = pytest.importorskip("mvc_demuxer_cpp")
pytestmark = pytest.mark.skipif(
    not getattr(m, "NATIVE_RENDERER_AVAILABLE", False), reason="no D3D11")

W, H = 640, 360
Q = 756


def test_select_closest_causal_map_and_refuse_future():
    choose = m._synth3d_choose_pts
    assert choose([], 0) == -1
    assert choose([10, 30, 20], 25) == 2
    assert choose([10, 20, 30], 20) == 1
    assert choose([10, 20, 30], 19.9) == 0
    assert choose([40, 50], 35) == -1
    assert choose([-1], 35) == -1
    assert choose([10, 20], -1) == 1


def _scene(x, colour, wide=False):
    y = np.full((H, W), colour, np.uint8)
    y[120:240, x:x + 80] = 200
    uv = np.full((H // 2, W // 2), 128, np.uint8)
    depth = np.full((Q, Q), 10000, np.uint16)
    depth[252:504, x * Q // W:(x + 80) * Q // W] = 62000
    planes = y, uv, uv
    if wide:
        planes = tuple(p.astype(np.uint16) * 4 for p in planes)
    return planes, depth


def _renderer(hwnd):
    r = m.NativeRenderer()
    assert r.initialize(hwnd, W, H, False)
    r.synth3d_set_contour_layers(True)
    r.synth3d_set_safety_valve_local(True)
    return r


@pytest.fixture
def renderer(d3d_hwnd):
    r = _renderer(d3d_hwnd)
    yield r
    r.shutdown()


def _draw(r, scene, *, strength=3., batch=0, plate=False, future=None, convergence=.5):
    planes, depth = scene
    assert r.set_synth3d(True, strength, convergence, False, temporal_fill=plate)
    r.synth3d_set_test_depth(depth)
    r.set_video_time_ms(1000.)
    r.synth3d_batch(batch)
    if future is not None:
        z = np.zeros_like(depth, dtype=np.float32)
        assert r.synth3d_set_lookahead_frame(
            np.full_like(planes[0], future), *planes[1:], z, z,
            np.ones_like(z), 1000., 1041.708)
    if planes[0].dtype == np.uint16:
        assert r.set_yuv_frame16(*planes, None, None, None, 65535. / 1023.)
    else:
        assert r.set_yuv_frame(*planes)
    assert r.present(0), r.last_error()
    return tuple(r.synth3d_read_plane(i).copy() for i in range(6))


def _equal(a, b):
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("wide", [False, True])
def test_fast_path_is_exact_and_flat_is_source(renderer, wide):
    scene = _scene(280, 85, wide)
    y = scene[0][0]
    y[:] += np.random.default_rng(42).integers(0, 25, size=y.shape, dtype=y.dtype)
    renderer.synth3d_set_relief(False, False, False)
    slow = _draw(renderer, scene)
    renderer.synth3d_set_relief(False, False, True)
    _equal(slow, _draw(renderer, scene))
    renderer.synth3d_set_relief(True, True)
    _equal(scene[0] * 2, _draw(renderer, scene, strength=0.))
    assert "flat_copy=1" in renderer.synth3d_status()


def test_asymmetric_aperture_and_volume(renderer):
    scene = _scene(280, 85)
    y = scene[0][0]
    y[:] += np.random.default_rng(12).integers(0, 30, size=y.shape, dtype=np.uint8)
    scene[1][:] = (32000 + 1800 * np.sin(np.arange(Q) / 15.0)).astype(np.uint16)
    a = _draw(renderer, scene)
    renderer.synth3d_set_relief(False, True)
    b = _draw(renderer, scene)
    assert np.all(b[0][:, 0] == 16) and np.all(b[3][:, -1] == 16)
    np.testing.assert_array_equal(a[0][:, 15:], b[0][:, 15:])
    np.testing.assert_array_equal(a[3][:, :-15], b[3][:, :-15])
    renderer.synth3d_set_relief(True, False)
    c = _draw(renderer, scene)
    for k in (0, 3):
        assert np.any(c[k] != a[k])


def test_reveals_use_validated_background_only(renderer):
    current = _scene(280, 85)
    spatial = _draw(renderer, current)
    for _ in range(10):
        _draw(renderer, _scene(110, 90), plate=True)
    remembered = _draw(renderer, current, plate=True)
    future = _draw(renderer, current, future=90)
    for evidence in (remembered, future):
        for k, band in ((0, slice(278, 284)), (3, slice(356, 362))):
            assert np.any(evidence[k][140:220, band] != spatial[k][140:220, band])
            np.testing.assert_array_equal(evidence[k][:, 300:340], spatial[k][:, 300:340])
    _equal(spatial, _draw(renderer, current, future=160))
    for _ in range(10):
        _draw(renderer, _scene(110, 160), plate=True)
    _equal(spatial, _draw(renderer, current, plate=True))


def test_same_delivery_on_distinct_devices(d3d_hwnd_pair):
    a, b = map(_renderer, d3d_hwnd_pair)
    try:
        for i in range(4):
            scene = _scene(280, 70 + 5 * i, i >= 2)
            result = _draw(a, scene, batch=45 + i)
            other = _draw(b, scene, batch=45 + i)
            _equal(result, other)
            if "pair_gpu=fallback" in b.synth3d_status():
                pytest.skip("Device has no cross-device D3D11 fences")
            assert "pair_gpu=reuse" in b.synth3d_status()
        _draw(a, scene, batch=60)
        _draw(b, scene, strength=1., batch=60)
        assert "pair_gpu=reuse" not in b.synth3d_status()
    finally:
        b.shutdown()
        a.shutdown()


def test_remembered_texture_beats_the_spatial_fill(renderer):
    # A thin striped background becomes hidden. Set convergence exactly at
    # its nearness so the far eye's ground truth is the unshifted pattern.
    stripes = np.tile((60 + 120 * ((np.arange(W) // 8) % 2)).astype(np.uint8),
                      (H, 1))
    first = _scene(110, 80)
    second = _scene(280, 80)
    for (planes, depth), x in ((first, 110), (second, 280)):
        planes[0][:] = stripes
        planes[0][120:240, x:x + 80] = 200
        depth[depth < 30000] = 0
    spatial = _draw(renderer, second, convergence=0.)[0]
    for _ in range(10):
        _draw(renderer, first, plate=True, convergence=0.)
    recovered = _draw(renderer, second, plate=True, convergence=0.)[0]
    gap = np.s_[140:220, 280:284]

    def error(image):
        return np.mean(np.abs(image[gap].astype(np.int16) - stripes[gap]))
    assert error(recovered) < error(spatial)


@pytest.mark.parametrize('width,wide', [(1920, False), (3840, True)])
def test_sloping_soft_silhouette_has_one_edge_in_each_eye(renderer, width, wide):
    """A sloping, defocused edge moves through different depth-grid phases.

    The depth step trails the colour boundary by a fraction of a depth texel.
    A weak response on the shoulder used to hide a stronger step one texel
    away, leaving a broken second contour in the uncovered background.
    """
    height = width * 5 // 12
    yy, xx = np.ogrid[:height, :width]
    distance = xx - .55 * width + .25 * yy
    luma = np.rint(82. - 43. * np.tanh(distance / (width * .0014)))
    dtype, scale = (np.uint16, 256) if wide else (np.uint8, 1)
    y = (luma * scale).astype(dtype)
    uv = np.full((height // 2, width // 2), 128 * scale, dtype)
    row, col = np.ogrid[:322, :756]
    x = (col + .5) - .55 * 756 + .25 * (row + .5) * 315 / 322
    z = .38 + .29 * np.tanh((x - .85) / 1.45)
    depth = np.rint(z * 65535).astype(np.uint16)
    assert renderer.set_synth3d(True, 1.4, .11, False,
                                grid_width=756, grid_height=322)
    for flip in (False, True):
        plane = y[:, ::-1].copy() if flip else y
        near = depth[:, ::-1].copy() if flip else depth
        renderer.synth3d_set_test_geometry(
            near, near, np.full_like(near, 65535), np.zeros_like(near))
        if wide:
            assert renderer.set_yuv_frame16(plane, uv, uv, None, None, None, 1.)
        else:
            assert renderer.set_yuv_frame(plane, uv, uv)
        assert renderer.present(0), renderer.last_error()
        positions = []
        for slot in (0, 3):
            eye = renderer.synth3d_read_plane(slot)[60:-60, 120:-120]
            if flip:
                eye = eye[:, ::-1]
            # With one dark surface on a light background, a second dark
            # trace is a trough with brighter pixels on both sides.
            left = np.maximum.accumulate(eye, axis=1)
            right = np.maximum.accumulate(eye[:, ::-1], axis=1)[:, ::-1]
            assert (np.minimum(left, right) - eye).max() < 3 * scale
            edge = np.argmax(eye < 82 * scale, axis=1)
            assert np.abs(np.diff(edge)).max() <= 1
            positions.append(edge)
        # Flattening the pair would also remove the defect.
        sign = -1 if flip else 1
        assert np.median((positions[0] - positions[1]) * sign) > .005 * width

    if not wide:
        # A one-pixel difference in chroma coverage is enough to leave a
        # coloured arc along the former contour of a neutral background.
        cy, cx = np.ogrid[:height // 2, :width // 2]
        axis = 2 * cx + .5 - .55 * width + .25 * (2 * cy + .5)
        cb = np.rint(119. - 9. * np.tanh((axis + 1.) / 2.69)).astype(np.uint8)
        renderer.synth3d_set_test_geometry(
            depth, depth, np.full_like(depth, 65535), np.zeros_like(depth))
        assert renderer.set_yuv_frame(y, cb, uv)
        assert renderer.present(0), renderer.last_error()
        chroma = renderer.synth3d_read_plane(1)
        reveal = (np.abs(axis) < 1.) & (cy >= 30) & (cy < height // 2 - 30)
        assert np.percentile(np.abs(chroma[reveal].astype(int) - 128), 95) <= 2
        assert np.median(chroma[:, -160:-120]) == pytest.approx(110, abs=1)
