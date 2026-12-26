"""Offscreen A/B for the actual shared worker, upload and presentation path.

One session, no display change. A translated textured source avoids codec
jitter. Reports media alignment separately from submission wall time.
"""
import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PERIOD = 1001. / 24.


def picture(path):
    if path:
        with np.load(path, allow_pickle=False) as data:
            return cv2.resize(data["source"], (1920, 800))
    rng = np.random.default_rng(42)
    rgb = cv2.resize(rng.integers(10, 230, (100, 240, 3), dtype=np.uint8),
                     (1920, 800))
    cv2.circle(rgb, (780, 400), 220, (205, 176, 120), -1)
    return rgb


def frames(path):
    yuv = cv2.cvtColor(picture(path), cv2.COLOR_RGB2YUV_I420).ravel()
    y, u, v = np.split(yuv, [1920 * 800, 1920 * 1000])
    src = y.reshape(800, 1920), u.reshape(400, 960), v.reshape(400, 960)
    return [tuple(np.roll(p, i * stride, 1) for p, stride in zip(src, (2, 1, 1)))
            for i in range(24)]


def fields(renderer):
    return dict(s.split("=", 1) for s in renderer.synth3d_status().split() if "=" in s)


def measure(r, seq, lead, count):
    gaps, times = [], []
    missing = 0
    start = time.perf_counter()
    for i in range(count + 12):
        pts = 1000. + i * PERIOD
        t0 = time.perf_counter()
        r.set_video_time_ms(pts)
        if not r.set_yuv_frame(*seq[i % len(seq)]):
            raise RuntimeError(r.last_error())
        if lead and not r.synth3d_lead(*seq[(i + lead) % len(seq)], pts + lead * PERIOD):
            raise RuntimeError("depth lead rejected")
        if not r.present(0):
            raise RuntimeError(r.last_error())
        cost = (time.perf_counter() - t0) * 1000
        st = fields(r)
        if float(st["depth_pts_ms"]) > pts + .001:
            raise RuntimeError(f"future map at {pts} ms")
        if i >= 12:
            times.append(cost)
            gap = float(st["pts_gap_ms"])
            if gap >= 0:
                gaps.append(gap)
            else:
                missing += 1
        due = start + (i + 1) * PERIOD / 1000.
        time.sleep(max(0., due - time.perf_counter()))
    if not gaps:
        raise RuntimeError(r.synth3d_status())
    return dict(lead_frames=lead, provider=st["provider"], missing=missing,
                gaps_ms=dict(Counter(gaps)), pts_gap_ms_p50_p95=np.percentile(
                    gaps, [50, 95]).round(3).tolist(),
                submission_ms_p50_p95=np.percentile(times, [50, 95]).round(3).tolist())


def measure_sharing(native, user, path):
    """Reuse stable inputs to isolate the renderer from decoding and inference."""
    with np.load(path, allow_pickle=False) as data:
        rgb = data["source"]
        depth, safe = [np.clip(np.rint(data[k] * 65535), 0, 65535).astype(np.uint16)
                       for k in ("nearness", "safety")]
    h, w = rgb.shape[:2]
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).ravel()
    y, u, v = np.split(raw, [h * w, 5 * h * w // 4])
    src = y.reshape(h, w), u.reshape(h // 2, w // 2), v.reshape(h // 2, w // 2)
    windows, renderers = [], []
    try:
        for i in range(3):
            hwnd = user.CreateWindowExW(0, "STATIC", "SyLC pair", 0x80000000, 0, 0, 640, 360,
                                        None, None, None, None)
            if not hwnd:
                raise ctypes.WinError()
            windows.append(hwnd)
            r = native.NativeRenderer()
            renderers.append(r)
            if not r.initialize(int(hwnd), 640, 360, False):
                raise RuntimeError(r.last_error())
            r.set_uniforms(2, 0)
            r.set_color_params(1, 0)
            r.synth3d_set_contour_layers(True)
            r.synth3d_set_safety_valve_local(True)
            if not r.set_synth3d(True, 1.4, .52, False,
                                 grid_width=depth.shape[1], grid_height=depth.shape[0]):
                raise RuntimeError(r.last_error())
            r.synth3d_set_test_geometry(depth, depth, safe, np.zeros_like(depth))
            if not r.set_yuv_frame(*src):
                raise RuntimeError(r.last_error())
        batch = 0
        for count in (3, 2):
            devices = renderers[:count]
            for share in (False, True, True, False):
                samples = []
                for i in range(130):
                    batch += 1
                    started = time.perf_counter()
                    for r in devices:
                        r.set_video_time_ms(batch * PERIOD)
                        r.synth3d_batch(batch if share else 0)
                        if not r.present(0):
                            raise RuntimeError(r.last_error())
                    # Drain only at the two boundaries. A blocking read every
                    # frame measures the cost of serialising GPU and host.
                    if i in (9, 129):
                        for r in devices:
                            r.synth3d_read_plane(1)
                    if i >= 10:
                        samples.append((time.perf_counter() - started) * 1000)
                for k in range(6):
                    a = devices[0].synth3d_read_plane(k)
                    for r in devices[1:]:
                        np.testing.assert_array_equal(a, r.synth3d_read_plane(k))
                print(json.dumps(dict(outputs=count, shared=share,
                                      modes=[fields(r)["pair_gpu"] for r in devices],
                                      mean_ms=round(float(np.mean(samples)), 3),
                                      p95_ms=round(float(np.percentile(samples, 95)), 3))))
    finally:
        for r in renderers:
            r.shutdown()
        for hwnd in windows:
            user.DestroyWindow(hwnd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, help="RGB uint8 array named source")
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--sharing", action="store_true",
                        help="Measure the renderer with recorded source/nearness/safety")
    parser.add_argument("--ort-dir", type=Path, default=ROOT / "ort_tensorrt")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    sys.path.insert(0, str(ROOT / "src"))
    from sylc.runtime_paths import configure_runtime_environment
    configure_runtime_environment()
    import mvc_demuxer_cpp as native

    user = ctypes.windll.user32
    user.CreateWindowExW.restype = wintypes.HWND
    user.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        wintypes.INT, wintypes.INT, wintypes.INT, wintypes.INT,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    user.DestroyWindow.argtypes = [wintypes.HWND]
    if args.sharing:
        if not args.npz:
            parser.error("--sharing requires --npz")
        return measure_sharing(native, user, args.npz)
    seq = frames(args.npz)
    hwnd = user.CreateWindowExW(0, "STATIC", "SyLC timing", 0x80000000, 0, 0, 1280, 720,
                                None, None, None, None)
    if not hwnd:
        raise ctypes.WinError()
    r = native.NativeRenderer()
    try:
        if not r.initialize(int(hwnd), 1280, 720, False):
            raise RuntimeError(r.last_error())
        r.set_uniforms(2, 0)
        r.set_color_params(1, 0)
        r.synth3d_set_contour_layers(True)
        r.synth3d_set_safety_valve_local(True)
        model = ROOT / "models" / "da3_base_756x322.onnx"
        if not r.set_synth3d(True, 1.4, .52, False, str(model),
                             str(args.ort_dir.resolve()), grid_width=756,
                             grid_height=322, temporal_fill=True):
            raise RuntimeError(r.last_error())
        limit = time.monotonic() + 60
        while fields(r)["state"] != "running":
            if fields(r)["state"] == "error" or time.monotonic() > limit:
                raise RuntimeError(r.synth3d_status())
            time.sleep(.1)
        # Revisit both conditions after warm-up, including a backwards seek.
        for i, lead in enumerate((0, 3, 0, 3)):
            if i:
                r.synth3d_notify_seek()
            print(json.dumps(measure(r, seq, lead, args.frames)), flush=True)
        r.set_synth3d(False)
    finally:
        r.shutdown()
        user.DestroyWindow(hwnd)


if __name__ == "__main__":
    main()
