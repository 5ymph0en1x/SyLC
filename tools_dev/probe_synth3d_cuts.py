"""Compare portable depth providers on a local HEVC cut list, in separate processes.

Run with a portable directory, media path, JSON list of [start_ms, count]
and a new output JSONL. No video or audio is saved. Clip zero prewarms
MatAnyone 2. Use the same frame ranges and start with fresh processes.
"""
import argparse
import ctypes
import os
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def sample_eyes(source, renderers):
    """Readback blocks the GPU. Run separately and analyse after the clip."""
    import numpy as np
    first, second = renderers
    left, right = (first.synth3d_read_plane(k) for k in (0, 3))
    equal = all(np.array_equal(eye, second.synth3d_read_plane(slot))
                for eye, slot in [(left, 0), (right, 3)])
    depth = first.synth3d_read_plane(8) & 65535
    h, w = source.shape
    if source.shape != left.shape or source.shape != right.shape:
        raise RuntimeError("Source and output luma dimensions differ")
    ys = np.arange(h // 12, h * 11 // 12, max(1, h // 16))
    rows = ys[:, None] + np.arange(-3, 4)
    return (source[rows], left[rows], right[rows],
            depth[ys * depth.shape[0] // h], equal)


def check_eyes(source, left, right, depth, equal):
    """Measure horizontal motion at distinctive matches, without saving pixels."""
    import cv2
    import numpy as np
    w = source.shape[-1]
    positions = []
    radius = max(32, round(.012 * w))
    min_contrast = 128 if source.max(initial=0) > 4095 else 2
    for y in range(len(source)):
        for x in range(radius + 16, w - radius - 16, max(1, w // 36)):
            span = slice(x-12-radius, x+13+radius)
            original = source[y, :, span].astype(np.float32)
            block = original[:, radius:-radius]
            if block.std() < min_contrast:
                continue
            shifts = []
            for eye in (left, right):
                search = eye[y, :, span].astype(np.float32)
                match = cv2.matchTemplate(search, block, cv2.TM_CCOEFF_NORMED)[0]
                k = int(np.argmax(match))
                if not 0 < k < len(match) - 1 or match[k] < .95:
                    break
                # A repeating texture can score 0.99 at several shifts.
                # Demand an isolated peak and a reciprocal match to source.
                if max(match[:max(k-4, 0)].max(initial=-1),
                       match[k+5:].max(initial=-1)) >= match[k] - .02:
                    break
                reverse = cv2.matchTemplate(original, search[:, k:k+25],
                                            cv2.TM_CCOEFF_NORMED)
                if abs(int(reverse.argmax()) - radius) > 1:
                    break
                lo, peak, hi = map(float, match[k-1:k+2])
                curvature = 2 * peak - lo - hi
                if curvature < .005:
                    break
                shifts.append(k - radius + .5 * (hi - lo) / curvature)
            if len(shifts) == 2:
                near = depth[y, x * depth.shape[1] // w]
                positions.append((shifts[0] - shifts[1], sum(shifts) / 2, near))
    result = dict(luma_equal=equal, matches=len(positions))
    if len(positions) >= 20:
        disp, center, near = np.asarray(positions, dtype=float).T
        # Reject isolated ambiguous matches (e.g. repeated window frames).
        good = np.abs(center) <= 2.
        result.update(center_px=round(float(np.median(center)), 3),
                      abs_center_p90=round(float(np.percentile(np.abs(center), 90)), 3))
        if good.sum() >= 20 and disp[good].std() > .2 and near[good].std() > 0:
            result["depth_disparity_corr"] = round(
                float(np.corrcoef(disp[good], near[good])[0, 1]), 4)
    return result


def upload_matte(renderer, matte):
    if matte is None:
        ok = renderer.synth3d_set_human_matte(None)
    else:
        mode = "contour" if matte.allow_contour else "guard"
        if matte.packed is not None:
            ok = renderer.synth3d_set_packed_matte(matte.packed, mode)
        else:
            ok = renderer.synth3d_set_human_matte(matte.alpha, mode, matte.reliability)
    if not ok:
        raise RuntimeError("Matte upload failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portable", type=Path)
    parser.add_argument("media", type=Path)
    parser.add_argument("ranges", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--provider", choices=["TensorRT", "DirectML"], required=True)
    parser.add_argument("--no-matte", action="store_true")
    parser.add_argument("--hdr-matte-aba", action="store_true",
                        help="Two HDR outputs. Supply warmup and one range to replay "
                             "with diagnostics off, on, then off again.")
    parser.add_argument("--check-eyes", action="store_true",
                        help="Read back both eyes at cuts. Exclude this run from timing.")
    parser.add_argument("--fps", type=float, default=24000 / 1001)
    args = parser.parse_args()
    hdr = args.hdr_matte_aba
    if hdr and (args.no_matte or args.check_eyes):
        parser.error("--hdr-matte-aba requires matte and excludes eye readback")
    root = args.portable.resolve()
    sys.path.insert(0, str(root))
    # Use the exact .pyd and inference engines of the portable. The host
    # interpreter supplies the Python coordination code from this checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    os.environ["SYLC_PROJECT_ROOT"] = str(root)
    os.environ["SYLC_RUNTIME_DIR"] = str(root / "runtime")
    dll = os.add_dll_directory(str(root))
    import mvc_demuxer_cpp as native
    if Path(native.__file__).resolve().parent != root:
        raise RuntimeError("Loaded a different native module")
    # Use the checkout's installed Python packages, not Nuitka's embedded ones.
    sys.path.remove(str(root))
    from probe_synth3d_films import window, fields, transfer_sel_for, LavfHevcSource
    from sylc.synth3d_coordination_mixin import Synth3DCoordinationMixin
    from sylc.synth3d_delivery import LeadCache, adjust_lead, select_delivery_status
    from sylc.lookahead_scout import LookAheadScout
    from sylc.synth3d_matting_service import MatAnyone2Runtime, MatAnyone2Service

    class Host(Synth3DCoordinationMixin):
        _synth3d_active = _hevc_mode_active = True
        _synth3d_auto_convergence = _synth3d_temporal_fill = True
        _synth3d_strength, _synth3d_convergence = 1.4, .52

        def _display_widgets(self):
            return []

    model = root / "models" / "da3_base_756x322.onnx"
    ort = root / "runtime"
    if args.provider == "TensorRT":
        ort = Path(Host()._synth3d_ort_dir(str(model))).resolve()
        if ort != root / "ort_tensorrt":
            raise RuntimeError(f"TensorRT is not verified for {model.name} in this portable")
    ranges = json.loads(args.ranges.read_text(encoding="utf-8-sig"))
    if hdr:
        if len(ranges) != 2 or ranges[1][1] < 50:
            parser.error("Supply a warmup and at least 50 measured frames")
        ranges = ranges[:1] + ranges[1:] * 3
    with ExitStack() as stack:
        stack.callback(dll.close)
        out = stack.enter_context(args.output.open("x", encoding="utf-8"))
        src = LavfHevcSource()
        stack.callback(src.close)
        info = src.open(str(args.media), allow_hw=True)
        if info.bit_depth != 10:
            raise RuntimeError("This run requires 10-bit HEVC")
        scale = 1. if src.hw_active() else 65535. / 1023.
        renderers = []
        sizes = ([(1, 960, 1102), (0, 1376, 860)] if hdr else
                 [(1, 1920, 2205), (0, 960, 540)])
        for mode, width, height in sizes:
            hwnd = window(width, height)
            stack.callback(ctypes.windll.user32.DestroyWindow, hwnd)
            r = native.NativeRenderer()
            stack.callback(r.shutdown)
            if not r.initialize(int(hwnd), width, height, hdr):
                raise RuntimeError(r.last_error())
            if hdr:
                if not r.is_hdr():
                    raise RuntimeError("HDR output unavailable")
                r.set_uniforms(mode, 0, sdr_white_level=3.5)
                r.set_tone_params(1000., 2.54)
                r.set_hdr_params(1000., 3.5)
                r.synth3d_set_relief(True, True, True)
            else:
                r.set_uniforms(mode, 0)
            r.set_source_aspect(info.width / info.height)
            r.set_color_params(2 if info.color_space == 'bt2020nc' else 1,
                               transfer_sel_for(info.color_trc, hdr))
            r.synth3d_set_contour_layers(True)
            r.synth3d_set_safety_valve_local(True)
            if not r.set_synth3d(True, 1.4, .52, False, str(model), str(ort),
                                 grid_width=756, grid_height=322,
                                 temporal_fill=True, auto_convergence=True):
                raise RuntimeError(r.last_error())
            renderers.append(r)
        deadline = time.monotonic() + 300
        for r in renderers:
            while (s := fields(r.synth3d_status()))["state"] != "running":
                if time.monotonic() > deadline or s["state"] == "error":
                    raise RuntimeError(r.synth3d_status())
                time.sleep(.05)
            if s["provider"] != args.provider:
                raise RuntimeError(s["provider"])
        service = None
        if not args.no_matte:
            runtime = MatAnyone2Runtime.discover(root)
            if not runtime or not runtime.python.is_relative_to(root):
                raise RuntimeError("No portable matte runtime")
            service = MatAnyone2Service(runtime, target_fps=12.)
            if not service.start():
                raise RuntimeError("Matte startup failed")
            stack.callback(service.stop, 3.)
            # Keep one-time Python / CUDA loading out of both timed trials.
            start_load = time.monotonic()
            while service.status()["state"] == "loading":
                if time.monotonic() - start_load > 180 or not service.running:
                    raise RuntimeError(f"Matte startup timeout: {service.status()}")
                time.sleep(.1)
            if service.status()["state"] != "ready":
                raise RuntimeError(str(service.status()))
            print("Matte loaded in", round(time.monotonic() - start_load, 2), "s", flush=True)
        batch = 0
        reference_pts = None
        for clip, (start, frames) in enumerate(ranges):
            if not src.seek(start):
                raise RuntimeError("Seek failed")
            for r in renderers:
                if hdr and not r.set_synth3d(
                        True, 1.4, .52, False, str(model), str(ort),
                        diagnostics=clip == 2, grid_width=756, grid_height=322,
                        temporal_fill=True, auto_convergence=True, stereo_lab=True,
                        comfort_enabled=True, comfort_apply=True,
                        comfort_soft_pct=1.6128, comfort_hard_pct=2.688):
                    raise RuntimeError(r.last_error())
                r.synth3d_notify_seek()
            scout = LookAheadScout(reorder_depth=0)
            ctl = SimpleNamespace(synth3d_lead_frames=3, target_frame_time=1 / args.fps,
                                  lookahead_scout=scout, set_lookahead_enabled=lambda x: None)
            host = Host()
            host.hevc_thread = ctl
            queue = deque()
            caches = [LeadCache() for _ in renderers]
            cuts = set()
            masks = 0
            trace = []

            def fill(count):
                while len(queue) < count:
                    item = src.read_frame()
                    if item is None:
                        raise RuntimeError("Early EOF")
                    decoded, stamp = item
                    if stamp < start:
                        continue
                    before = scout.cuts_published
                    scout.push(decoded[0], float(stamp))
                    if scout.cuts_published != before:
                        host._synth3d_prefeed_cut(ctl, scout.last_published_cut_pts_ms)
                    queue.append(item)

            with ExitStack() as segment:
                if service:
                    previous_outputs = service.status()["outputs"]
                    service.reset("seek")
                    host._synth3d_matte_service = service
                    stage = host._synth3d_start_matte_prep()
                    segment.callback(stage.stop)
                for i in range(frames):
                    fill(3)
                    planes, pts = queue.popleft()
                    if service and i == clip == 0:
                        # First CUDA kernels and the seed network initialise on
                        # first input, after the worker announces readiness.
                        service.submit_yuv(planes, pts)
                        deadline = time.monotonic() + 120
                        while not service.status()["outputs"]:
                            if (time.monotonic() > deadline or not service.running
                                    or service.status()["error"]):
                                raise RuntimeError(f"Matte warmup failed: {service.status()}")
                            time.sleep(.05)
                        service.reset("warmup complete")
                        print("Warmup", service.status(), flush=True)
                    # Match HevcDecodeThread. T+2 confirms a boundary at T+1.
                    # Prepare T+1 before decoding further or pacing T.
                    if service:
                        if not i:
                            host._synth3d_prefeed_matte(ctl, planes, pts)
                        host._synth3d_prefeed_matte(ctl, *queue[0])
                    prime = (service and os.environ.get("SYLC_MATANYONE2_AHEAD", "1") != "0"
                             and os.environ.get("SYLC_SYNTH3D_MATTE_PACING", "1") != "0")
                    lead = ctl.synth3d_lead_frames
                    if prime:
                        lead = host._synth3d_matte_depth_lead(ctl, lead)
                    fill(lead + 1)
                    if prime and len(queue) >= 4:
                        host._synth3d_observe_matte_ahead(ctl, *queue[2])
                    if i == 0:
                        first, base = pts, time.perf_counter()
                    due = base + (pts - first) / 1000
                    events = scout.next_events(pts)
                    cut = events.get("cut_pts_ms")
                    if cut is not None and cut >= 0:
                        cuts.add(cut)
                    time.sleep(max(0., due - time.perf_counter()))
                    matte = host._synth3d_human_matte_for_frame(planes, pts)
                    masks += int(matte is not None)
                    statuses = []
                    batch += 1
                    offers = 0
                    for cache, r in zip(caches, renderers):
                        r.synth3d_set_lookahead(*(float(events[k]) if events.get(k) is not None else default
                            for k, default in [("cut_in_ms", -1.e9), ("storm_in_ms", -1.e9),
                                               ("cut_pts_ms", -1.)]))
                        if service:
                            upload_matte(r, matte)
                        r.set_video_time_ms(pts)
                        if not cache.reuse(r, planes, pts, scale):
                            if not r.set_yuv_frame16(*planes, None, None, None, scale):
                                raise RuntimeError(r.last_error())
                        r.synth3d_batch(batch)
                        # As in the player, either output may take ownership
                        # after a slow start, a seek or a handover.
                        offers += int(cache.offer(r, *queue[lead - 1]))
                        if not r.present(0):
                            raise RuntimeError(r.last_error())
                        statuses.append(r.synth3d_status())
                    elapsed = (time.perf_counter() - due) * 1000
                    if (i + 1) % round(args.fps * 2) == 0:
                        adjust_lead(ctl, select_delivery_status(statuses))
                    a, b = map(fields, statuses)
                    active = fields(select_delivery_status(statuses))
                    for status in (a, b):
                        if status["state"] != "running" or status["provider"] != args.provider:
                            raise RuntimeError(str(status))
                        if float(status["depth_pts_ms"]) > pts + .001:
                            raise RuntimeError("Future depth")
                    keys = ["provider", "depth_pts_ms", "pts_gap_ms", "cut_gain", "flat_copy",
                            "lead_owner", "lead_ms", "face", "infer_ms", "fps", "ready_pts_ms"]
                    disagree = any(a[k] != b[k] for k in ("depth_pts_ms", "cut_gain", "flat_copy"))
                    eyes = None
                    if args.check_eyes and clip and any(
                            0 <= pts - t < 2.5 * 1000 / args.fps for t in cuts):
                        eyes = sample_eyes(planes[0], renderers)
                    metrics = {}
                    if hdr:
                        ms = service.status()
                        metrics = dict(
                            t=time.perf_counter() - base, diag=clip == 2,
                            out=ms["outputs"], rate=ms["fps"], target=ms["target_fps"],
                            prep=ms["prep_ms"], model=ms["model_ms"],
                            work=ms["inference_ms"], upload=ms["upload_ms"],
                            decode=ms["decode_ms"], render=a.get("render"),
                            fresh=(matte is not None and abs(matte.pts_ms - pts) < .5
                                   and matte.transport_revision == 0))
                    trace.append((dict(clip=clip, pts=pts, cut=cut, lead=lead, **metrics,
                        matte=matte is not None, disagree=disagree, late_ms=round(elapsed, 2),
                        offers=offers, reuse=b.get("pair_gpu"),
                        **{k: active[k] for k in keys}), eyes))
                for entry, eyes in trace:
                    if eyes is not None:
                        entry.update(check_eyes(*eyes))
                    out.write(json.dumps(entry) + "\n")
                out.flush()
                if hdr and clip:
                    stamps = [v["pts"] for v, _ in trace]
                    if reference_pts is not None and stamps != reference_pts:
                        raise RuntimeError("Different frame timestamps across replays")
                    reference_pts = stamps
                    lo, hi = trace[48][0], trace[-1][0]
                    rate = (hi["out"] - lo["out"]) / (hi["t"] - lo["t"])
                    fresh = sum(v["fresh"] for v, _ in trace)
                    print(f"Diagnostics={hi['diag']} masks/s={rate:.3f} "
                          f"same-frame={fresh}/{frames} available={masks}/{frames}")
                print(clip, first, pts, frames, sorted(cuts), a["provider"],
                      service.status()["outputs"] if service else "-", flush=True)
                if service:
                    print("Matte", service.status(), stage.status(), flush=True)
                if service and (not service.running or service.status()["error"]):
                    raise RuntimeError(service.status()["error"])
                if service and clip and service.status()["outputs"] <= previous_outputs:
                    raise RuntimeError("No new matte in a measured clip")
                if service and clip and not masks:
                    raise RuntimeError("No matte reached a presentation in this clip")


if __name__ == "__main__":
    main()
