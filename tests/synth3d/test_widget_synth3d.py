# tests/synth3d/test_widget_synth3d.py
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
import numpy as np
import pytest
from types import SimpleNamespace


class _FakeRenderer:
    def __init__(self, with_synth3d=True):
        self.synth_calls = []
        self.uploads = []
        self.video_times = []
        self.events = []
        if not with_synth3d:
            self.set_synth3d = None            # attribute exists but not callable
    def set_uniforms(self, *a, **k): pass
    def set_source_aspect(self, *a): pass
    def set_color_params(self, *a): pass
    def set_video_time_ms(self, pts_ms):
        self.video_times.append(pts_ms)
        self.events.append(("pts", pts_ms))
    def set_yuv_frame(self, *planes, **k):
        self.uploads.append(planes)
        self.events.append(("upload", planes))
        return True                    # matches the real bool-returning C++ binding
    def present(self, *a): return True  # matches the real bool-returning C++ binding
    def last_error(self): return ""
    def shutdown(self): pass


def _fake_with_synth():
    class R(_FakeRenderer):
        def set_synth3d(self, enabled, strength_pct=1.5, convergence=0.5,
                        depth_view=False, model_path="", ort_dir="",
                        diagnostics=False, comfort_enabled=False,
                        comfort_soft_pct=0.0, comfort_hard_pct=0.0,
                        comfort_apply=False):
            self.synth_calls.append((enabled, strength_pct, convergence,
                                     depth_view, diagnostics, model_path,
                                     comfort_enabled, comfort_soft_pct,
                                     comfort_hard_pct, comfort_apply))
            return True
    return R()


def _planes():
    y = np.zeros((72, 128), np.uint8)
    u = v = np.zeros((36, 64), np.uint8)
    return (y, u, v)


def test_synth_state_pushed_once_and_on_change(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _fake_with_synth()
    w.synth3d_enabled = True
    w.synth3d_model_path = "m.onnx"
    w.set_frame_yuv_views(_planes(), None)
    w.set_frame_yuv_views(_planes(), None)
    assert len(w._r.synth_calls) == 1, "unchanged state must not be re-pushed"
    w.synth3d_strength = 2.0
    w.set_frame_yuv_views(_planes(), None)
    assert len(w._r.synth_calls) == 2
    assert w._r.synth_calls[-1][1] == 2.0
    w.synth3d_diagnostics = True
    w.set_frame_yuv_views(_planes(), None)
    assert len(w._r.synth_calls) == 3
    assert w._r.synth_calls[-1][4] is True


def test_calibrated_comfort_envelope_reaches_native_renderer(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _fake_with_synth()
    w.synth3d_enabled = True
    w.synth3d_comfort_enabled = True
    w.synth3d_comfort_soft_pct = 1.6128
    w.synth3d_comfort_hard_pct = 2.688

    assert w.set_frame_yuv_views(_planes(), None)
    call = w._r.synth_calls[-1]
    assert call[6] is True
    assert call[7] == pytest.approx(1.6128)
    assert call[8] == pytest.approx(2.688)
    # Ruling 2026-08-09: the player is the explicit apply request; without it
    # the envelope is carried but bypassed (raw v521c pair untouched).
    assert call[9] is True


def test_right_planes_dropped_when_synth_active(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _fake_with_synth()
    w.synth3d_enabled = True
    w.set_stereo_mode('framepack')
    w.set_frame_yuv_views(_planes(), _planes())
    assert w._r.uploads[-1][3:] == () or all(
        p is None for p in w._r.uploads[-1][3:]), \
        "renderer synthesizes the right eye; duplicated upload is waste"


def test_media_pts_is_attached_before_its_pixels(app):
    """The exact video clock must reach the renderer before the matching
    upload; GUI arrival and inference time are not acceptable substitutes."""
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _fake_with_synth()
    w.video_time_ms = 12_345.5
    assert w.set_frame_yuv_views(_planes(), None)
    assert w._r.video_times == [12_345.5]
    assert [kind for kind, _value in w._r.events[:2]] == ["pts", "upload"]


def test_old_pyd_probe_disables_silently(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _FakeRenderer(with_synth3d=False)   # set_synth3d = None -> TypeError
    w.synth3d_enabled = True
    assert w.set_frame_yuv_views(_planes(), None)   # must not raise
    assert w._have_synth3d is False


def test_invalidate_renderer_repushes_state(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    old_renderer = _fake_with_synth()
    w._r = old_renderer
    w.synth3d_enabled = True
    w.synth3d_model_path = "m.onnx"
    w.set_frame_yuv_views(_planes(), None)
    assert len(old_renderer.synth_calls) == 1
    pushed_state = old_renderer.synth_calls[-1]

    w._invalidate_renderer("device removed (test)")

    new_renderer = _fake_with_synth()
    w._r = new_renderer
    w.set_frame_yuv_views(_planes(), None)   # Python-side state is unchanged
    assert len(new_renderer.synth_calls) == 1, \
        "rebuilt renderer instance must receive the synth3d state at least once"
    assert new_renderer.synth_calls[-1] == pushed_state


@pytest.mark.parametrize("legacy_void_return", [False, True])
def test_human_matte_upload_is_cached_by_worker_sequence(app, legacy_void_return):
    """A 5 fps matte must not become a 24/60 fps distance-map upload."""
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

    renderer = _fake_with_synth()
    renderer.matte_calls = []

    def set_human_matte(matte, mode="contour"):
        renderer.matte_calls.append((matte, mode))
        return None if legacy_void_return else True

    renderer.synth3d_set_human_matte = set_human_matte
    widget = NativeFramepackWidget()
    widget._r = renderer
    alpha = np.full((36, 64), 255, np.uint8)
    first = SimpleNamespace(generation=1, sequence=7, alpha=alpha)
    second = SimpleNamespace(generation=1, sequence=8, alpha=alpha)

    widget.set_synth3d_human_matte(first)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert len(renderer.matte_calls) == 1

    widget.set_synth3d_human_matte(second)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert len(renderer.matte_calls) == 2

    widget.set_synth3d_human_matte(None)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert len(renderer.matte_calls) == 3
    assert renderer.matte_calls[-1][0] is None


def test_transport_revisions_of_one_worker_matte_are_all_uploaded(app):
    """Regression: playback projections used to freeze until pause/output."""
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

    renderer = _fake_with_synth()
    renderer.matte_calls = []
    renderer.synth3d_set_human_matte = lambda matte, mode="contour": (
        renderer.matte_calls.append((matte.copy(), mode)) or True)
    widget = NativeFramepackWidget()
    widget._r = renderer
    alpha_a = np.zeros((36, 64), np.uint8)
    alpha_b = np.zeros_like(alpha_a)
    alpha_a[:, 12:28] = 255
    alpha_b[:, 15:31] = 255
    first = SimpleNamespace(generation=1, sequence=7, alpha=alpha_a,
                            transport_revision=1000000)
    second = SimpleNamespace(generation=1, sequence=7, alpha=alpha_b,
                             transport_revision=1041667)

    widget.set_synth3d_human_matte(first)
    assert widget.set_frame_yuv_views(_planes(), None)
    widget.set_synth3d_human_matte(second)
    assert widget.set_frame_yuv_views(_planes(), None)

    assert len(renderer.matte_calls) == 2
    assert not np.array_equal(renderer.matte_calls[0][0],
                              renderer.matte_calls[1][0])


def test_uncertain_transport_can_only_use_conservative_guard(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

    renderer = _fake_with_synth()
    renderer.matte_calls = []
    renderer.synth3d_set_human_matte = lambda matte, mode="contour": (
        renderer.matte_calls.append((matte, mode)) or True)
    widget = NativeFramepackWidget()
    widget._r = renderer
    frame = SimpleNamespace(
        generation=2, sequence=3, transport_revision=1041667,
        tracking_confidence=0.50,
        # Pin updated: the contour/guard promotion is now decided by the
        # TRANSPORT (which owns the evidence) and arrives as the boolean
        # allow_contour; the widget no longer re-thresholds the score.
        allow_contour=False,
        alpha=np.full((36, 64), 255, np.uint8))

    widget.set_synth3d_human_matte(frame)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert renderer.matte_calls[-1][1] == "guard"


def test_local_matte_reliability_reaches_a_new_native_api(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

    renderer = _fake_with_synth()
    renderer.matte_calls = []

    def set_human_matte(matte, mode="contour", reliability=None):
        renderer.matte_calls.append((matte, mode, reliability))
        return True

    renderer.synth3d_set_human_matte = set_human_matte
    widget = NativeFramepackWidget()
    widget._r = renderer
    reliability = np.full((36, 64), 173, np.uint8)
    frame = SimpleNamespace(
        generation=3, sequence=9, transport_revision=1083333,
        tracking_confidence=0.88,
        alpha=np.full((36, 64), 255, np.uint8),
        reliability=reliability)

    widget.set_synth3d_human_matte(frame)
    assert widget.set_frame_yuv_views(_planes(), None)
    uploaded = renderer.matte_calls[-1]
    assert uploaded[1] == "contour"
    assert uploaded[2] is reliability


# 2026-12-04: the matte's texture layout prepared ahead by the player.

def _matte_renderer(packed_api=True, packed_error=None):
    renderer = _fake_with_synth()
    renderer.alpha_calls = []
    renderer.packed_calls = []

    def set_human_matte(matte, mode="contour", reliability=None):
        renderer.alpha_calls.append((matte, mode, reliability))
        return True

    def set_packed_matte(packed, mode="contour"):
        renderer.packed_calls.append((packed, mode))
        if packed_error is not None:
            raise packed_error
        return True

    renderer.synth3d_set_human_matte = set_human_matte
    if packed_api:
        renderer.synth3d_set_packed_matte = set_packed_matte
    return renderer


def _matte_frame(sequence, packed=True, allow_contour=True):
    alpha = np.full((36, 64), 255, np.uint8)
    return SimpleNamespace(
        generation=3, sequence=sequence, transport_revision=0,
        allow_contour=allow_contour, alpha=alpha,
        reliability=np.full((36, 64), 173, np.uint8),
        packed=np.zeros((36, 64, 4), np.uint8) if packed else None)


def test_a_layout_prepared_ahead_is_uploaded_instead_of_the_alpha(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

    renderer = _matte_renderer()
    widget = NativeFramepackWidget()
    widget._r = renderer
    frame = _matte_frame(1)
    widget.set_synth3d_human_matte(frame)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert renderer.packed_calls == [(frame.packed, "contour")]
    assert renderer.packed_calls[0][0] is frame.packed
    assert renderer.alpha_calls == []
    # Cached by the same key as ever: not uploaded again for the same matte.
    assert widget.set_frame_yuv_views(_planes(), None)
    assert len(renderer.packed_calls) == 1

    guard = _matte_frame(2, allow_contour=False)
    widget.set_synth3d_human_matte(guard)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert renderer.packed_calls[-1][1] == "guard"

    # A matte without a layout goes the way it always went.
    plain = _matte_frame(3, packed=False)
    widget.set_synth3d_human_matte(plain)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert renderer.alpha_calls == [(plain.alpha, "contour", plain.reliability)]

    # Disarming is unchanged.
    widget.set_synth3d_human_matte(None)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert renderer.alpha_calls[-1][0] is None


def test_a_native_module_without_the_packed_upload_gets_the_alpha(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

    renderer = _matte_renderer(packed_api=False)
    widget = NativeFramepackWidget()
    widget._r = renderer
    first = _matte_frame(1)
    widget.set_synth3d_human_matte(first)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert renderer.alpha_calls == [(first.alpha, "contour", first.reliability)]
    assert widget._have_packed_matte is False
    assert widget._have_synth3d_human_matte is True, "matte guidance stays on"
    second = _matte_frame(2)
    widget.set_synth3d_human_matte(second)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert len(renderer.alpha_calls) == 2


def test_a_layout_the_renderer_refuses_falls_back_to_the_alpha(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget

    renderer = _matte_renderer(packed_error=RuntimeError("invalid for D3D11"))
    widget = NativeFramepackWidget()
    widget._r = renderer
    frame = _matte_frame(1)
    widget.set_synth3d_human_matte(frame)
    assert widget.set_frame_yuv_views(_planes(), None)
    assert len(renderer.packed_calls) == 1
    assert renderer.alpha_calls == [(frame.alpha, "contour", frame.reliability)]
    assert widget._have_packed_matte is True, "refused once, not for good"


def _layers_renderer():
    renderer = _fake_with_synth()
    renderer.layers_calls = []
    renderer.synth3d_set_contour_layers = renderer.layers_calls.append
    return renderer


def test_the_player_turns_the_contour_layers_on(app, monkeypatch):
    # 2026-12-06: two-layer contours preferred blind in motion on the
    # projector; the player asks the renderer for them, once per renderer.
    monkeypatch.delenv("SYLC_SYNTH3D_CONTOUR_LAYERS", raising=False)
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _layers_renderer()
    w.synth3d_enabled = True
    w.synth3d_model_path = "m.onnx"
    w.set_frame_yuv_views(_planes(), None)
    w.synth3d_strength = 2.0
    w.set_frame_yuv_views(_planes(), None)
    assert w._r.layers_calls == [True]


def test_the_single_picture_warp_stays_one_switch_away(app, monkeypatch):
    monkeypatch.setenv("SYLC_SYNTH3D_CONTOUR_LAYERS", "0")
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _layers_renderer()
    w.synth3d_enabled = True
    w.synth3d_model_path = "m.onnx"
    w.set_frame_yuv_views(_planes(), None)
    assert w._r.layers_calls == [False]


def test_a_native_module_without_contour_layers_is_left_alone(app, monkeypatch):
    monkeypatch.delenv("SYLC_SYNTH3D_CONTOUR_LAYERS", raising=False)
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _fake_with_synth()               # no synth3d_set_contour_layers
    w.synth3d_enabled = True
    w.synth3d_model_path = "m.onnx"
    w.set_frame_yuv_views(_planes(), None)
    assert len(w._r.synth_calls) == 1


def test_depth_lead_uses_the_uploaded_planes_and_is_consumed_once(app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    r = w._r = _fake_with_synth()
    r.synth3d_batch = lambda key: r.events.append(('batch', key))
    r.synth3d_lead = lambda y, u, v, pts: r.events.append(('lead', pts))
    r.synth3d_set_relief = lambda *values: r.events.append(('relief', values))
    w.synth3d_enabled = w.synth3d_volume = True
    w.video_time_ms = 1000.
    w.synth3d_delivery = 42, (_planes(), 1125.)
    assert w.set_frame_yuv_views(_planes(), None)
    assert w.set_frame_yuv_views(_planes(), None)
    assert [e[0] for e in r.events] == [
        'relief', 'pts', 'upload', 'batch', 'lead', 'pts', 'upload']
    assert r.events[0][1][:2] == (True, False)
    assert r.events[4][1] == 1125.
