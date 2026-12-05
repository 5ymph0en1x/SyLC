r"""Replay a real movie excerpt through the complete native 2D->3D path.

This is a diagnostic companion to profile_synth3d_e2e.py.  It decodes the
actual source with OpenCV, paces it at media cadence, and captures a normalized
ROI from the source and both synthesized luma planes on selected frames.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "build_py314" / "python" / "Release"))
_DLL_HANDLES = [
    os.add_dll_directory(str(path))
    for path in (ROOT / "runtime", ROOT / "ort_tensorrt")
    if path.exists()
]

import mvc_demuxer_cpp as native
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget
from sylc.synth3d_matting_service import (
    MatAnyone2Runtime,
    MatAnyone2Service,
    MatteAdvector,
)


def _parse_status(line: str) -> dict[str, str]:
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def _i420_planes(bgr: np.ndarray):
    height, width = bgr.shape[:2]
    packed = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = np.ascontiguousarray(packed[:height, :])
    u = np.ascontiguousarray(
        packed[height:height + height // 4, :].reshape(height // 2, width // 2))
    v = np.ascontiguousarray(
        packed[height + height // 4:, :].reshape(height // 2, width // 2))
    return y, u, v


def _open_at(path: Path, seconds: float):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
    return capture


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--warmup", type=float, default=6.0)
    parser.add_argument("--capture-every", type=int, default=3)
    parser.add_argument("--roi", nargs=4, type=float,
                        default=(0.60, 0.03, 1.0, 0.58),
                        metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--strength", type=float, default=1.4)
    parser.add_argument("--convergence", type=float, default=0.52)
    parser.add_argument("--depth-view", action="store_true")
    parser.add_argument("--no-temporal-fill", action="store_true")
    parser.add_argument("--no-stereo-lab", action="store_true")
    parser.add_argument("--geometry-capture", action="store_true")
    parser.add_argument(
        "--human-matte", action="store_true",
        help="run the production MatAnyone2 + current-frame contour-lock bridge")
    parser.add_argument("--test-depth-sequence", type=Path)
    parser.add_argument("--test-geometry-sequence", type=Path)
    parser.add_argument(
        "--test-matte-sequence", type=Path,
        help="aligned replay NPZ supplying matte alpha/reliability/mode; bypasses MatAnyone")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    test_depth_sequence = None
    test_geometry_sequence = None
    test_geometry_zeros = None
    test_matte_sequence = None
    test_matte_roi = None
    if args.test_depth_sequence and args.test_geometry_sequence:
        parser.error("choose test-depth-sequence or test-geometry-sequence")
    if args.test_depth_sequence:
        test_depth_sequence = np.load(args.test_depth_sequence)["depth"]
    if args.test_geometry_sequence:
        sequence_data = np.load(args.test_geometry_sequence)
        test_geometry_sequence = (
            sequence_data["depth"], sequence_data["safety"])
    if args.human_matte and args.test_matte_sequence:
        parser.error("choose --human-matte or --test-matte-sequence")
    if args.test_matte_sequence:
        matte_data = np.load(args.test_matte_sequence, allow_pickle=True)
        required = {"matte_alpha", "matte_reliability", "matte_mode"}
        missing = required.difference(matte_data.files)
        if missing:
            parser.error(f"test matte sequence is missing {sorted(missing)}")
        test_matte_sequence = (
            matte_data["matte_alpha"], matte_data["matte_reliability"],
            matte_data["matte_mode"])
        matte_meta_path = args.test_matte_sequence.with_suffix(".json")
        if matte_meta_path.exists():
            matte_meta = json.loads(matte_meta_path.read_text(encoding="utf-8"))
            test_matte_roi = matte_meta.get("roi")

    model = ROOT / "models" / "da3_base_756x322.onnx"
    ort_dir = ROOT / "ort_tensorrt"
    if not model.exists():
        parser.error(f"model is missing: {model}")

    capture = _open_at(args.video, args.start)
    ok, first_bgr = capture.read()
    if not ok:
        raise RuntimeError("cannot decode first frame")
    height, width = first_bgr.shape[:2]
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 24000.0 / 1001.0)
    period = 1.0 / fps
    capture.release()
    if test_matte_sequence is not None:
        alpha_sequence, reliability_sequence, mode_sequence = test_matte_sequence
        if (alpha_sequence.ndim != 3 or
                reliability_sequence.shape != alpha_sequence.shape or
                mode_sequence.shape != (alpha_sequence.shape[0],)):
            raise RuntimeError(
                "test matte alpha/reliability/mode sequence shapes disagree")
        if alpha_sequence.shape[1:] != (height, width):
            if not test_matte_roi or len(test_matte_roi) != 4:
                raise RuntimeError(
                    "cropped test matte sequence needs a sidecar JSON roi")
            mx0, my0, mx1, my1 = map(int, test_matte_roi)
            if not (0 <= mx0 < mx1 <= width and 0 <= my0 < my1 <= height):
                raise RuntimeError(f"invalid test matte roi {test_matte_roi}")

    app = QApplication.instance() or QApplication(sys.argv)
    window = QWidget()
    window.setWindowTitle("SyLC 2D->3D real-clip diagnostic")
    window.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
    window.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
    window.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen, True)
    window.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
    window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
    window.resize(640, max(160, round(640 * height / width)))
    window.move(20, 20)
    window.show()
    app.processEvents()

    renderer = native.NativeRenderer()
    if not renderer.initialize(int(window.winId()), window.width(), window.height()):
        raise RuntimeError(renderer.last_error())
    renderer.set_source_aspect(width / float(height))
    if not renderer.set_synth3d(
            True, args.strength, args.convergence, args.depth_view,
            str(model), str(ort_dir), False, 756, 756, 322,
            0.0, 0.0, False, not args.no_temporal_fill,
            not args.no_stereo_lab):
        raise RuntimeError(renderer.last_error())
    if test_depth_sequence is not None:
        grid_width, grid_height = renderer.synth3d_grid()
        expected = (grid_height, grid_width)
        if test_depth_sequence.ndim != 3 or tuple(test_depth_sequence.shape[1:]) != expected:
            raise RuntimeError(
                f"test depth sequence shape {test_depth_sequence.shape} != (*,{expected})")
        renderer.synth3d_set_test_depth(test_depth_sequence[0])
    if test_geometry_sequence is not None:
        depth_sequence, safety_sequence = test_geometry_sequence
        grid_width, grid_height = renderer.synth3d_grid()
        expected = (grid_height, grid_width)
        if (depth_sequence.ndim != 3 or safety_sequence.shape != depth_sequence.shape or
                tuple(depth_sequence.shape[1:]) != expected):
            raise RuntimeError(
                f"test geometry shapes {depth_sequence.shape}/{safety_sequence.shape} "
                f"!= (*,{expected})")
        test_geometry_zeros = np.zeros(expected, dtype=np.uint16)
        renderer.synth3d_set_test_geometry(
            depth_sequence[0], depth_sequence[0], safety_sequence[0],
            test_geometry_zeros)

    matte_service = None
    matte_advector = None
    final_matte_status = None
    if args.human_matte:
        runtime = MatAnyone2Runtime.discover(ROOT)
        if runtime is None:
            raise RuntimeError("complete offline MatAnyone2 runtime not found")
        fps_env = os.environ.get("SYLC_MATANYONE2_FPS")
        side_env = os.environ.get("SYLC_MATANYONE2_SHORT_SIDE")
        target_fps = float(fps_env) if fps_env else 12.0
        short_side = int(side_env) if side_env else 640
        matte_service = MatAnyone2Service(
            runtime, target_fps=target_fps, short_side=short_side,
            fps_pinned=fps_env is not None,
            short_side_pinned=side_env is not None)
        if not matte_service.start():
            raise RuntimeError(
                f"MatAnyone2 worker did not start: {matte_service.status()}")
        ready_deadline = time.monotonic() + 40.0
        while time.monotonic() < ready_deadline:
            matte_status = matte_service.status()
            if matte_status["state"] in ("ready", "running"):
                break
            if matte_status["state"] == "error":
                raise RuntimeError(str(matte_status["error"]))
            time.sleep(0.05)
        else:
            raise RuntimeError("MatAnyone2 worker startup timed out")
        matte_advector = MatteAdvector()

    uploaded_matte_key = object()

    def submit(bgr: np.ndarray, media_ms: float):
        nonlocal uploaded_matte_key
        y, u, v = _i420_planes(bgr)
        matte = None
        if matte_service is not None:
            matte_advector.note_frame(y, float(media_ms))
            matte_service.configure_media(
                fps=fps, short_side=min(int(y.shape[0]), int(y.shape[1])))
            matte_service.submit_yuv((y, u, v), float(media_ms))
            matte = matte_service.latest_for_pts(float(media_ms))
            if matte is not None:
                matte = matte_advector.advect(matte, float(media_ms))
            matte_key = None if matte is None else (
                int(matte.generation), int(matte.sequence),
                int(getattr(matte, "transport_revision", 0)))
            if matte_key != uploaded_matte_key:
                if matte is None:
                    renderer.synth3d_set_human_matte(None)
                else:
                    mode = "contour" if getattr(
                        matte, "allow_contour", True) else "guard"
                    renderer.synth3d_set_human_matte(
                        matte.alpha, mode, getattr(matte, "reliability", None))
                uploaded_matte_key = matte_key
        renderer.set_video_time_ms(media_ms)
        if not renderer.set_yuv_frame(y, u, v):
            raise RuntimeError(renderer.last_error())
        if not renderer.present(0):
            raise RuntimeError(renderer.last_error())
        app.processEvents()
        return y, matte

    source_roi = []
    left_roi = []
    right_roi = []
    provenance_left_roi = []
    provenance_right_roi = []
    geometry_maps = []
    surface_maps = []
    transport_maps = []
    matte_alpha_roi = []
    matte_reliability_roi = []
    matte_support_distance_roi = []
    matte_valid = []
    matte_modes = []
    matte_pts = []
    matte_confidence = []
    matte_transport = []
    times = []
    statuses = []
    final_status = ""
    try:
        # Warm both asynchronous services with the REAL preceding frames. The
        # historical harness repeated the first target frame while advancing
        # PTS, which was harmless for throughput profiling but invalid for a
        # recurrent matte or any proof about the exact shot at --start.
        warm_begin = max(0.0, args.start - max(0.0, args.warmup))
        warm_frames = max(0, round((args.start - warm_begin) * fps))
        warm_capture = _open_at(args.video, warm_begin)
        warm_start = time.perf_counter()
        for index in range(warm_frames):
            ok, warm_bgr = warm_capture.read()
            if not ok:
                break
            submit(warm_bgr, (warm_begin + index * period) * 1000.0)
            target = warm_start + (index + 1) * period
            delay = target - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)
        warm_capture.release()

        capture = _open_at(args.video, args.start)
        frame_count = max(1, round(args.seconds * fps))
        run_start = time.perf_counter()
        x0 = max(0, min(width - 1, round(args.roi[0] * width)))
        y0 = max(0, min(height - 1, round(args.roi[1] * height)))
        x1 = max(x0 + 1, min(width, round(args.roi[2] * width)))
        y1 = max(y0 + 1, min(height, round(args.roi[3] * height)))
        for index in range(frame_count):
            ok, bgr = capture.read()
            if not ok:
                break
            media_s = args.start + index * period
            if test_depth_sequence is not None:
                renderer.synth3d_set_test_depth(
                    test_depth_sequence[min(index, len(test_depth_sequence) - 1)])
            if test_geometry_sequence is not None:
                depth_sequence, safety_sequence = test_geometry_sequence
                sequence_index = min(index, len(depth_sequence) - 1)
                renderer.synth3d_set_test_geometry(
                    depth_sequence[sequence_index], depth_sequence[sequence_index],
                    safety_sequence[sequence_index], test_geometry_zeros)
            if test_matte_sequence is not None:
                alpha_sequence, reliability_sequence, mode_sequence = test_matte_sequence
                matte_index = min(index, len(alpha_sequence) - 1)
                mode_value = int(mode_sequence[matte_index])
                if mode_value <= 0:
                    renderer.synth3d_set_human_matte(None)
                else:
                    matte_alpha = alpha_sequence[matte_index]
                    matte_reliability = reliability_sequence[matte_index]
                    if matte_alpha.shape != (height, width):
                        mx0, my0, mx1, my1 = map(int, test_matte_roi)
                        full_alpha = np.zeros((height, width), np.uint8)
                        full_reliability = np.zeros((height, width), np.uint8)
                        roi_size = (mx1 - mx0, my1 - my0)
                        if matte_alpha.shape != (my1 - my0, mx1 - mx0):
                            matte_alpha = cv2.resize(
                                matte_alpha, roi_size, interpolation=cv2.INTER_LINEAR)
                            matte_reliability = cv2.resize(
                                matte_reliability, roi_size,
                                interpolation=cv2.INTER_LINEAR)
                        full_alpha[my0:my1, mx0:mx1] = matte_alpha
                        full_reliability[my0:my1, mx0:mx1] = matte_reliability
                        matte_alpha, matte_reliability = full_alpha, full_reliability
                    renderer.synth3d_set_human_matte(
                        matte_alpha, "contour" if mode_value >= 2 else "guard",
                        matte_reliability)
            y, matte = submit(bgr, media_s * 1000.0)
            if index % max(1, args.capture_every) == 0:
                source_roi.append(y[y0:y1, x0:x1].copy())
                if args.geometry_capture:
                    geometry_maps.append(np.asarray(
                        renderer.synth3d_read_plane(8)).copy())
                    surface_maps.append(np.asarray(
                        renderer.synth3d_read_plane(9)).copy())
                    transport_maps.append(np.asarray(
                        renderer.synth3d_read_plane(10)).copy())
                if not args.depth_view:
                    left = np.asarray(renderer.synth3d_read_plane(0)).copy()
                    right = np.asarray(renderer.synth3d_read_plane(3)).copy()
                    left_roi.append(left[y0:y1, x0:x1].copy())
                    right_roi.append(right[y0:y1, x0:x1].copy())
                    if not args.depth_view and not args.no_stereo_lab:
                        provenance_left = np.asarray(
                            renderer.synth3d_read_plane(6)).copy()
                        provenance_right = np.asarray(
                            renderer.synth3d_read_plane(7)).copy()
                        provenance_left_roi.append(
                            provenance_left[y0:y1, x0:x1].copy())
                        provenance_right_roi.append(
                            provenance_right[y0:y1, x0:x1].copy())
                if args.human_matte:
                    if matte is None:
                        alpha_full = np.zeros((height, width), np.uint8)
                        reliability_full = np.zeros((height, width), np.uint8)
                        distance_full = np.full(
                            (height, width), 255.0, np.float32)
                        mode = 0
                        matte_pts.append(float("nan"))
                        matte_confidence.append(0.0)
                        matte_transport.append("none")
                    else:
                        alpha_full = np.asarray(matte.alpha, dtype=np.uint8)
                        if alpha_full.shape != (height, width):
                            alpha_full = cv2.resize(
                                alpha_full, (width, height),
                                interpolation=cv2.INTER_LINEAR)
                        reliability = getattr(matte, "reliability", None)
                        if reliability is None:
                            reliability_full = np.full(
                                (height, width), 255, np.uint8)
                        else:
                            reliability_full = np.asarray(
                                reliability, dtype=np.uint8)
                            if reliability_full.shape != (height, width):
                                reliability_full = cv2.resize(
                                    reliability_full, (width, height),
                                    interpolation=cv2.INTER_LINEAR)
                        mode = 2 if getattr(matte, "allow_contour", True) else 1
                        packed_matte = np.asarray(
                            renderer.synth3d_read_plane(11), dtype=np.uint32)
                        matte_rgba = packed_matte.view(np.uint8).reshape(
                            packed_matte.shape[0], packed_matte.shape[1], 4)
                        distance_native = matte_rgba[..., 1].astype(np.float32)
                        distance_native *= width / float(packed_matte.shape[1])
                        distance_full = cv2.resize(
                            distance_native, (width, height),
                            interpolation=cv2.INTER_LINEAR)
                        matte_pts.append(float(matte.pts_ms))
                        matte_confidence.append(float(getattr(
                            matte, "tracking_confidence", 1.0)))
                        matte_transport.append(str(getattr(
                            matte, "transport_kind", "network")))
                    matte_alpha_roi.append(alpha_full[y0:y1, x0:x1].copy())
                    matte_reliability_roi.append(
                        reliability_full[y0:y1, x0:x1].copy())
                    matte_support_distance_roi.append(
                        distance_full[y0:y1, x0:x1].copy())
                    matte_valid.append(matte is not None)
                    matte_modes.append(mode)
                times.append(media_s)
                status = renderer.synth3d_status()
                statuses.append(status)
                fields = _parse_status(status)
                print(f"{media_s:8.3f}s stable={fields.get('stable', '?')} "
                      f"history={fields.get('history', '?')} "
                      f"motion={fields.get('motion', '?')} "
                      f"age={fields.get('age_ms', '?')}")
            target = run_start + (index + 1) * period
            delay = target - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)
        final_status = renderer.synth3d_status()
    finally:
        capture.release()
        if matte_service is not None:
            final_matte_status = matte_service.status()
            matte_service.stop(1.0)
        if (matte_advector is not None and
                matte_advector._flow_pool is not None):
            matte_advector._flow_pool.shutdown()
        renderer.set_synth3d(False)
        renderer.shutdown()
        window.close()
        app.processEvents()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        source=np.asarray(source_roi),
        left=np.asarray(left_roi),
        right=np.asarray(right_roi),
        times=np.asarray(times, dtype=np.float64),
        status=np.asarray(statuses),
    )
    if provenance_left_roi:
        payload["provenance_left"] = np.asarray(provenance_left_roi)
        payload["provenance_right"] = np.asarray(provenance_right_roi)
    if geometry_maps:
        payload["geometry"] = np.asarray(geometry_maps)
        payload["surface"] = np.asarray(surface_maps)
        payload["transport"] = np.asarray(transport_maps)
    if args.human_matte:
        payload["matte_alpha"] = np.asarray(matte_alpha_roi)
        payload["matte_reliability"] = np.asarray(matte_reliability_roi)
        payload["matte_support_distance"] = np.asarray(
            matte_support_distance_roi, dtype=np.float32)
        payload["matte_valid"] = np.asarray(matte_valid, dtype=np.bool_)
        payload["matte_mode"] = np.asarray(matte_modes, dtype=np.uint8)
        payload["matte_pts"] = np.asarray(matte_pts, dtype=np.float64)
        payload["matte_confidence"] = np.asarray(
            matte_confidence, dtype=np.float32)
        payload["matte_transport"] = np.asarray(matte_transport)
    np.savez_compressed(args.output, **payload)
    meta = {
        "video": str(args.video),
        "start": args.start,
        "seconds": args.seconds,
        "fps": fps,
        "source_size": [width, height],
        "roi": [x0, y0, x1, y1],
        "depth_view": args.depth_view,
        "human_matte": args.human_matte,
        "matte_status": final_matte_status,
        "test_depth_sequence": (str(args.test_depth_sequence)
                                if args.test_depth_sequence else None),
        "test_geometry_sequence": (str(args.test_geometry_sequence)
                                   if args.test_geometry_sequence else None),
        "test_matte_sequence": (str(args.test_matte_sequence)
                                if args.test_matte_sequence else None),
        "captures": len(times),
        "final_status": final_status,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
