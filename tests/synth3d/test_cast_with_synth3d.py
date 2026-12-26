"""cast_encode must produce packets from the SYNTHESIZED pair (skip w/o NVENC).
Uses the test-depth bypass: no model needed.

Also covers the real inference path end-to-end (no test-depth bypass): the
actual DA3 model output must be what drives the warp.
"""
import os

import numpy as np
import pytest

try:
    import mvc_demuxer_cpp
    _HAVE = getattr(mvc_demuxer_cpp, "NATIVE_RENDERER_AVAILABLE", False) and \
        hasattr(mvc_demuxer_cpp.NativeRenderer, "set_synth3d")
except Exception:
    _HAVE = False
pytestmark = pytest.mark.skipif(not _HAVE, reason="pyd without set_synth3d")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
ORT_DIR = os.path.join(ROOT, "runtime")
MODEL = os.path.join(ROOT, "models", "da3_base_756.onnx")
TEMPORAL_MODEL = os.environ.get(
    "SYLC_TEST_DA3_T3", os.path.join(ROOT, "models", "da3_base_756_t3.onnx"))


def test_cast_encodes_synthesized_pair(d3d_hwnd):
    """A/B discriminating version (controller resolution, 2026-07-28): a plain
    byte-sum floor is scene-dependent -- single-pass NVENC CBR legitimately
    collapses P-frames toward near-zero residual on an unchanging scene
    (measured 2396 bytes/8 frames on this exact scene, deterministic across
    reruns), which is correct encoder behaviour, not a pipeline defect. The
    assertion that actually carries this test's intent is that cast WORKS
    BECAUSE the synthesized pair exists: Phase A proves a mono-only upload
    (synth3d off, no right eye) cannot feed the cast pipeline at all; Phase B
    proves the synthesized pair feeds it on every single frame, with a real
    IDR. That is scene-independent and does not silently pass on a broken
    pipeline that happens to still emit some bytes.
    """
    r = mvc_demuxer_cpp.NativeRenderer()
    assert r.initialize(d3d_hwnd, 640, 360, False), r.last_error()
    try:
        if not r.cast_available():
            pytest.skip("NVENC unavailable")
        y = np.full((360, 640), 110, np.uint8); y[:, 320:] = 60
        u = v = np.full((180, 320), 128, np.uint8)

        # --- Phase A: negative control -- synth3d OFF, mono frame only (right
        # eye SRVs stay null). cast_encode must refuse: there is no synthesized
        # pair to cast. Empirically this returns an empty list and sets
        # last_error() rather than raising (native_renderer.cpp's null-SRV
        # check returns early with pkts still empty) -- a refusal-by-exception
        # is treated as an equally valid negative outcome, but the assertion
        # itself sits OUTSIDE the except so it cannot be swallowed by it
        # (AssertionError is a subclass of Exception).
        assert r.cast_start("cbr", 24, 8_000_000, False), r.last_error()
        r.set_yuv_frame(y, u, v)
        r.present(0)
        raised = False
        try:
            pkts0 = r.cast_encode(0, True)
        except Exception:
            raised, pkts0 = True, None   # a refusal-by-exception is also a valid negative
        assert raised or pkts0 == [], f"mono frame produced packets without synth3d: {pkts0!r}"
        r.cast_stop()   # cast_start() refuses a second start while still active

        # --- Phase B: synth3d ON -- the synthesized pair must drive every frame.
        assert r.set_synth3d(True, 2.0, 0.3, False)
        r.synth3d_set_test_depth(
            np.tile(np.linspace(0, 65535, 756, dtype=np.uint16), (756, 1)))
        assert r.cast_start("cbr", 24, 8_000_000, False)
        per_frame = []
        for i in range(8):
            # present() before cast_encode(): cast_encode reuses whatever warp
            # output is currently valid (outputs_valid(), frame-agnostic) rather
            # than re-running the warp itself, so the frame just presented must
            # be the one already sitting in the output SRVs when we encode it.
            r.set_yuv_frame(y, u, v)
            r.present(0)
            pkts_i = r.cast_encode(i * 42, i == 0)
            assert pkts_i, f"frame {i}: synth3d ON produced no packets ({r.last_error()})"
            per_frame.append(pkts_i)
        first_frame_bytes = sum(len(p) for p in per_frame[0])
        assert first_frame_bytes > 800, f"IDR too small: {first_frame_bytes}"
        total = sum(len(p) for pkts in per_frame for p in pkts)
        assert total > 1500, f"total too small: {total}"
    finally:
        r.cast_stop()
        r.shutdown()


@pytest.mark.parametrize(
    "model_path,expected_views",
    [(MODEL, 1), (TEMPORAL_MODEL, 3)],
    ids=["base-single", "base-temporal-t3"],
)
def test_real_model_drives_warp_end_to_end(
        d3d_hwnd, model_path, expected_views):
    """No test-depth bypass: actual DA3-Base inference feeds the warp."""
    if not os.path.exists(model_path):
        pytest.skip(f"DA3 model not deployed: {model_path}")
    import time
    r = mvc_demuxer_cpp.NativeRenderer()
    assert r.initialize(d3d_hwnd, 640, 360, False), r.last_error()
    try:
        assert r.set_synth3d(True, 2.0, 0.5, False,
                             model_path=model_path, ort_dir=ORT_DIR)
        # A smooth horizontal gradient gives DA3 a smooth depth field: disparity
        # is real but sub-pixel almost everywhere (measured mean |L-R| ~0.8, max
        # 2), which int(mean) truncates to 0 -- flaky, not "identical eyes". A
        # single bright square measured no better (~0.9-1.3, edge-length-limited:
        # disparity concentrates at depth discontinuities, and one square has
        # little edge). A checkerboard maximizes total edge length across the
        # frame, which measured a robust mean ~9.6 (max ~190) -- comfortably
        # clear of the int() boundary without weakening the assertion.
        bs = 40
        xx, yy = np.meshgrid(np.arange(640), np.arange(360))
        checker = (((xx // bs) + (yy // bs)) % 2).astype(np.uint8)
        y = np.where(checker == 0, 30, 220).astype(np.uint8)
        u = v = np.full((180, 320), 128, np.uint8)
        deadline = time.monotonic() + 30.0
        running = False
        while time.monotonic() < deadline:
            r.set_yuv_frame(y, u, v)
            r.present(0)
            st = r.synth3d_status()
            if "state=running" in st and "fps=0.0" not in st:
                running = True
                break
            time.sleep(0.05)
        assert running, f"model never reached running: {r.synth3d_status()}"
        assert f"views={expected_views}" in r.synth3d_status()
        print(f"\n{os.path.basename(model_path)}: {r.synth3d_status()}")
        for _ in range(5):
            r.set_yuv_frame(y, u, v)
            r.present(0)
        yl = r.synth3d_read_plane(0)
        yr = r.synth3d_read_plane(3)
        assert yl.shape == (360, 640) and yr.shape == (360, 640)
        assert int(np.abs(yl.astype(np.int16) - yr.astype(np.int16)).mean()) > 0, \
            "real depth produced identical eyes - warp not driven"
    finally:
        r.shutdown()
