"""Feedback, immutable decoder handoff and 10-bit luma units."""
from types import SimpleNamespace

import numpy as np
import pytest

from sylc.synth3d_delivery import LeadCache, adjust_lead, select_delivery_status
from sylc.synth3d_coordination_mixin import Synth3DCoordinationMixin, _matte_demand


def test_feedback_rejects_repeated_samples_and_caps_the_lead(monkeypatch):
    monkeypatch.delenv('SYLC_SYNTH3D_ADAPT_LEAD', raising=False)
    ctl = SimpleNamespace(synth3d_lead_frames=3, target_frame_time=.04)

    def poll(t, gap, ahead):
        adjust_lead(ctl, f'state=running pts_gap_ms={gap} depth_pts_ms={t - gap} '
                         f'ready_pts_ms={t + ahead} lead_ms=120 infer_ms=20')

    for _ in range(10):
        poll(100, 40, -40)
    assert ctl.synth3d_lead_frames == 3
    for i in range(1, 10):
        poll(100 + i * 1000, 40, -40)
    assert ctl.synth3d_lead_frames == 5
    for i in range(10, 25):
        poll(100 + i * 1000, 0, 40)
    assert ctl.synth3d_lead_frames == 2
    monkeypatch.setenv('SYLC_SYNTH3D_ADAPT_LEAD', '0')
    for i in range(25, 30):
        poll(100 + i * 1000, 80, -80)
    assert ctl.synth3d_lead_frames == 2


@pytest.mark.parametrize("preview_first", [False, True])
def test_feedback_follows_input_owner_through_handoff(monkeypatch, preview_first):
    monkeypatch.delenv('SYLC_SYNTH3D_ADAPT_LEAD', raising=False)
    ctl = SimpleNamespace(synth3d_lead_frames=3, target_frame_time=1 / 23.976)
    shown = []
    preview = SimpleNamespace(_r=SimpleNamespace())
    output = SimpleNamespace(_r=SimpleNamespace())
    order = [preview, output] if preview_first else [output, preview]
    host = SimpleNamespace(_display_widgets=lambda: iter(order),
                           _synth3d_lookahead_thread=lambda: ctl,
                           _update_synth3d_status_label=shown.append,
                           _synth3d_poll_last_log=float('inf'))
    for i in range(4):
        base = (f'state=running pts_gap_ms=83 depth_pts_ms={i * 2000} '
                f'ready_pts_ms={i * 2000} infer_ms=66 ')
        owner, other = (output, preview) if i < 2 else (preview, output)
        active = base + 'lead_owner=1 lead_ms=125'
        owner._r.synth3d_status = lambda: active
        other._r.synth3d_status = lambda: base + ('lead_owner=0 lead_ms=0'
                                                  if i < 2 else 'lead_owner=0 lead_ms=166')
        Synth3DCoordinationMixin._synth3d_poll_status(host)
        assert shown[-1] == active
        assert ctl.synth3d_lead_frames == [3, 4, 4, 5][i]


def test_feedback_legacy_and_error_priority():
    old = 'state=running lead_ms=125'
    for sample in ['nan', 'inf', 'bad', '0', '-1']:
        assert select_delivery_status(['state=running lead_ms=' + sample, old]) == old
    error = 'state=error provider=renderer'
    assert select_delivery_status([old + ' lead_owner=1', error]) == error
    ctl = SimpleNamespace(synth3d_lead_frames=3, target_frame_time=.04)
    adjust_lead(ctl, old + ' lead_owner=0 depth_pts_ms=300 pts_gap_ms=40 '
                           'ready_pts_ms=300 infer_ms=60')
    assert not hasattr(ctl, '_lead_votes')


def test_token_requires_all_three_original_planes(monkeypatch):
    monkeypatch.delenv('SYLC_SYNTH3D_CACHE', raising=False)
    cache = LeadCache()
    tokens = []
    r = SimpleNamespace(synth3d_lead=lambda *args: tokens.append(args[-1]) or True,
                        synth3d_reuse=lambda key, scale: key == tokens[-1])
    p = tuple(np.zeros((8, 8), np.uint8) for _ in range(3))
    assert cache.offer(r, p, 125)
    assert not cache.reuse(r, (*p[:2], p[2].copy()), 125, 1.)
    assert cache.offer(r, p, 166)
    assert cache.reuse(r, p, 166, 1.)
    assert not cache.reuse(r, p, 166, 1.)
    assert tokens[0] != tokens[1]


@pytest.mark.parametrize('scale', [1, 64])
def test_hw_and_sw_10_bit_motion_have_identical_units(scale, monkeypatch):
    monkeypatch.setenv('SYLC_SYNTH3D_ADAPT_MATTE', '1')
    host = SimpleNamespace(_synth3d_strength=.8, _synth3d_convergence=.62)
    for i in range(10):
        y = np.full((72, 128), (250 + i * 4) * scale, np.uint16)
        rate = _matte_demand(host, y, i * 40.)
    assert rate == .5
    assert _matte_demand(host, y // 2, 400.) == 1.


def test_native_lookahead_accepts_non_interned_dtype(d3d_hwnd):
    native = pytest.importorskip('mvc_demuxer_cpp')
    r = native.NativeRenderer()
    try:
        assert r.initialize(d3d_hwnd, 640, 360, False)
        assert r.set_synth3d(True, 1.5, .5, False, side=518)
        y = np.zeros((360, 640), dtype=np.dtype('uint8', copy=True))
        uv = np.zeros((180, 320), np.uint8)
        f = np.zeros((518, 518), np.float32)
        assert y.dtype is not np.dtype('uint8')
        assert r.synth3d_set_lookahead_frame(y, uv, uv, f, f, f, 1000., 1042.)
        with pytest.raises((ValueError, RuntimeError, TypeError)):
            r.synth3d_set_lookahead_frame(y.astype('>u2'), uv, uv, f, f, f, 1000., 1042.)
    finally:
        r.shutdown()


def test_native_ring_matches_fresh_upload_on_promotions_and_seek(d3d_hwnd):
    from pathlib import Path
    native = pytest.importorskip('mvc_demuxer_cpp')
    root = Path(__file__).resolve().parents[2]
    model = root / 'models/da3_small_518x210.onnx'
    if not model.is_file():
        pytest.skip('optional local depth graph')
    r = native.NativeRenderer()
    rng = np.random.default_rng(42)
    try:
        assert r.initialize(d3d_hwnd, 640, 360, False)
        r.set_uniforms(0, 0)
        assert r.set_synth3d(True, 1.5, .5, False, str(model), str(root / 'runtime'),
                             grid_width=518, grid_height=210)
        for k, dtype in enumerate((np.uint8, np.uint16)):
            scale = 1. if k == 0 else 65535. / 1023.
            frames = [tuple(rng.integers(16, 236 << (2 * k), shape, dtype=dtype)
                            for shape in ((360, 640), (180, 320), (180, 320)))
                      for _ in range(6)]

            def upload(planes):
                return (r.set_yuv_frame16(*planes, None, None, None, scale)
                        if k else r.set_yuv_frame(*planes))

            r.set_video_time_ms(0.)
            assert upload(frames[0])
            for i in range(1, 6):
                assert r.synth3d_lead(*frames[i], i * 40., i)
            for i in range(1, 5):
                r.set_video_time_ms(i * 40.)
                assert not r.synth3d_reuse(i + 1, scale)
                assert r.synth3d_reuse(i, scale)
                assert not r.synth3d_reuse(i, scale)
                reused = r.render_readback_rgba()
                assert upload(frames[i])
                np.testing.assert_array_equal(reused, r.render_readback_rgba())
            r.synth3d_notify_seek()
            r.set_video_time_ms(200.)
            assert not r.synth3d_reuse(5, scale)
    finally:
        r.shutdown()


def test_switch_same_grid_models_after_rewind(d3d_hwnd):
    """Previous readbacks must not make all new PTS look like duplicates."""
    import time
    from pathlib import Path
    native = pytest.importorskip('mvc_demuxer_cpp')
    root = Path(__file__).resolve().parents[2]
    models = [root / f'models/da3_{name}_518x210.onnx' for name in ('small', 'base')]
    if not all(path.is_file() for path in models):
        pytest.skip('two local DA3 graphs on the same grid required')
    r = native.NativeRenderer()
    y = np.tile(np.arange(640, dtype=np.uint8), (360, 1))
    uv = np.full((180, 320), 128, np.uint8)
    try:
        assert r.initialize(d3d_hwnd, 640, 360, False)
        r.set_uniforms(2, 0)
        for model, start in zip(models, (120000., 1000.)):
            assert r.set_synth3d(True, 1.5, .5, False, str(model), str(root / 'runtime'),
                                 grid_width=518, grid_height=210)
            r.synth3d_notify_seek()
            deadline = time.monotonic() + 45
            pts = start
            while time.monotonic() < deadline:
                r.set_video_time_ms(pts)
                assert r.set_yuv_frame(y, uv, uv)
                assert r.synth3d_lead(y, uv, uv, pts + 120.)
                assert r.present(0)
                status = r.synth3d_status()
                fields = dict(v.split('=', 1) for v in status.split() if '=' in v)
                assert fields['state'] != 'error', status
                if fields['state'] == 'running':
                    if start <= float(fields['depth_pts_ms']) <= pts:
                        break
                    pts += 40.
                time.sleep(.04)
            else:
                pytest.fail(f'No eligible depth after model switch. {r.synth3d_status()}')
    finally:
        r.shutdown()
