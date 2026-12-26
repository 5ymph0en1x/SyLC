r"""Score the 2D->3D conversion against a native stereo master (plan 0.2).

A 3D Blu-ray carries the truth the conversion has to guess: its left view is
an ordinary 2D film, its right view is what a second camera really saw. This
tool decodes both views of an MVC excerpt, sends the LEFT view through the
complete native 2D->3D path (depth service, stabilizer, warp, Stereo Lab) at
media cadence, and compares the disparity of the synthesized pair with the
disparity of the real pair.

What is compared, and what is not:
  * The amount of depth in a 3D film is a choice of its makers, and so is
    the convergence. Absolute disparities are therefore NOT compared. The
    scores are (a) the rank agreement of the two disparity maps -- is what
    the film puts in front also in front in the conversion -- and (b) the
    residual after the best affine fit real = a * synth + b.
  * Both disparity maps come from the same matcher (semi-global block
    matching on luma), so the conversion is judged end to end on its output
    pair, not on its internal depth map.
  * Use natively shot or stereo-rendered titles. Many live-action 3D discs
    were converted in post-production: against those, this compares two
    conversions.
  * Not scored yet: the CONTENT of revealed areas. That needs the conversion
    replayed at the film's own disparity scale (second pass, later).

Sources: an MVC Matroska file, a Blu-ray 3D .ssif, a BDMV folder, or a disc
image (.iso: mounted for the run through the player's own helper, the main
3D feature found by its playlist, dismounted afterwards if it was not
already mounted).

Usage:
  .venv/Scripts/python.exe tools_dev/eval_mvc_reference.py <mvc.mkv|.iso> \
      --starts 60,300,600 --seconds 3 --json out.json [--sheet-dir dir]
"""
from __future__ import annotations

import argparse
import collections
import heapq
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

import mvc_demuxer_cpp as native  # noqa: E402

MATCH_WIDTH = 960            # both pairs are matched at this width
MIN_DISP, NUM_DISP = -48, 96  # +-5 % of the width, in MATCH_WIDTH pixels
REORDER_DEPTH = 6
SCOUT_LEAD = 4               # decoded frames the cut scout sees ahead
ADVISORY_NONE = -1.0e9       # the renderer's "no event" sentinel
DEFAULT_FPS = 24000.0 / 1001.0


# ------------------------------------------------------------ MVC decoding
class StereoSource:
    """Where the two views come from: an MVC Matroska file, a Blu-ray 3D
    SSIF (or its base/dependent M2TS pair), or a disc image, which is mounted
    for the run and dismounted afterwards if this tool mounted it."""

    def __init__(self, media: Path):
        self.media = Path(media)
        self.label = self.media.stem
        self.kind = "mkv"
        self.path = self.media
        self.dual_pair = None
        self.duration_s = 0.0
        self.base_is_right = False
        self._mounted_iso = None
        suffix = self.media.suffix.lower()
        if suffix == ".iso":
            self._resolve_disc(self._mount())
        elif suffix == ".ssif":
            self.kind = "ssif"
        elif suffix not in (".mkv", ".mk3d"):
            self._resolve_disc(str(self.media))

    def _mount(self):
        from sylc import bluray_disc
        iso = str(self.media)
        already = bluray_disc.get_iso_mount_drive(iso)
        drive = already or bluray_disc.mount_iso(iso)
        if not drive:
            raise RuntimeError(f"cannot mount {iso}")
        if not already:
            self._mounted_iso = iso
        self._fresh_mount = not already
        return drive

    def _resolve_disc(self, root):
        from sylc import bluray_disc
        from sylc.stereo_eye_order import RIGHT_FIRST
        feature, info = bluray_disc.find_feature_stable(
            root, fresh_mount=getattr(self, "_fresh_mount", False))
        if not feature or info.get("kind") != "ssif":
            self.close()
            raise RuntimeError(
                f"no 3D feature found on {self.media} ({info.get('kind')})")
        self.kind = "ssif"
        self.path = Path(feature)
        self.dual_pair = info.get("dual_file_pair")
        self.duration_s = float(info.get("duration_s") or 0.0)
        self.base_is_right = info.get("eye_order") == RIGHT_FIRST
        self.clips = len(info.get("feature_clips") or [])

    def open_demuxer(self):
        """(demuxer, Annex B headers or None)."""
        from sylc.mvc_decoder import convert_avcc_to_annexb
        if self.kind == "mkv":
            demuxer = native.MVCMatroskaDemuxer()
            opened = demuxer.open(str(self.path))
        else:
            demuxer = native.MVCSSIFDemuxer()
            opened = (demuxer.open_dual(*map(str, self.dual_pair))
                      if self.dual_pair else demuxer.open(str(self.path)))
            if opened and self.duration_s > 0:
                demuxer.set_external_duration_ms(int(self.duration_s * 1000))
        if not opened:
            raise RuntimeError(f"cannot open {self.path}")
        if not demuxer.get_video_info().hasMVC:
            demuxer.close()
            raise RuntimeError(f"{self.path} is not reported as MVC")
        private = bytes(demuxer.get_codec_private() or b"") if hasattr(
            demuxer, "get_codec_private") else b""
        if not private:
            return demuxer, None            # parameter sets are in the stream
        if private[:4] == b"\x00\x00\x00\x01" or private[:3] == b"\x00\x00\x01":
            return demuxer, private
        return demuxer, convert_avcc_to_annexb(private)

    def close(self):
        if self._mounted_iso:
            from sylc import bluray_disc
            bluray_disc.dismount_iso(self._mounted_iso)
            self._mounted_iso = None


def stereo_frames(source: "StereoSource", start_s: float, workers: int = 4):
    """Yield (left (y, u, v), right_y) in DISPLAY order from the keyframe at
    or after start_s. edge264 returns frames in decode order; they are
    re-sorted by picture order count inside each IDR period. On a disc whose
    playlist says the base view is the right eye, the views are swapped."""
    demuxer, headers = source.open_demuxer()
    if start_s > 0 and not demuxer.seek(int(start_s * 1000)):
        demuxer.close()
        raise RuntimeError(f"seek to {start_s} s failed")
    decoder = native.MVCDecoder()
    if not decoder.init(workers):
        raise RuntimeError(decoder.get_last_error())
    if headers and decoder.decode_annexb_stream(headers) != 0:
        raise RuntimeError(decoder.get_last_error())
    ring = native.FrameRingBuffer(capacity=32)
    heap, serial, epoch, last_poc, started = [], 0, 0, None, start_s <= 0

    def drain():
        nonlocal serial, epoch, last_poc
        while True:
            got, frame = decoder.get_frame()
            if not got:
                return
            if not frame.has_mvc or frame.dependent_view is None:
                continue
            poc = int(frame.picture_order_cnt)
            if last_poc is not None and poc == 0 and last_poc > 0:
                epoch += 1
            last_poc = poc
            base, dep = frame.base_view, frame.dependent_view
            if source.base_is_right:
                base, dep = dep, base
            left = tuple(np.array(getattr(base, name), copy=True)
                         for name in ("y_plane", "cb_plane", "cr_plane"))
            right_y = np.array(dep.y_plane, copy=True)
            heapq.heappush(heap, ((epoch, poc), serial, left, right_y))
            serial += 1

    try:
        while demuxer.read_next_into_ring(ring):
            ok, base, dependent, _ts, keyframe, _seq = ring.pop()
            if not ok:
                break
            if not started:
                if not keyframe:
                    continue
                started = True
            decoder.decode_access_unit_pair(bytes(base), bytes(dependent))
            drain()
            while len(heap) > REORDER_DEPTH:
                _, _, left, right_y = heapq.heappop(heap)
                yield left, right_y
        decoder.bump_frames()
        drain()
        while heap:
            _, _, left, right_y = heapq.heappop(heap)
            yield left, right_y
    finally:
        decoder.close()
        demuxer.close()


# -------------------------------------------------------------- disparity
def _matcher():
    block = 5
    return cv2.StereoSGBM_create(
        minDisparity=MIN_DISP, numDisparities=NUM_DISP, blockSize=block,
        P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def disparity(left_y: np.ndarray, right_y: np.ndarray):
    """(disparity in % of the picture width, valid mask), x_left - x_right:
    larger = nearer. Rows that are letterbox in the left view are invalid."""
    height = round(left_y.shape[0] * MATCH_WIDTH / left_y.shape[1])
    small = [cv2.resize(p, (MATCH_WIDTH, height), interpolation=cv2.INTER_AREA)
             for p in (left_y, right_y)]
    raw = _matcher().compute(small[0], small[1]).astype(np.float32) / 16.0
    valid = raw > (MIN_DISP - 0.5)
    valid &= (small[0].mean(axis=1) > 20.0)[:, None]
    # The matcher cannot see the columns it has no room to search.
    valid[:, :NUM_DISP // 2] = False
    valid[:, -NUM_DISP // 2:] = False
    return raw * (100.0 / MATCH_WIDTH), valid


def _ranks(values: np.ndarray) -> np.ndarray:
    # Average ranks for ties. Raster order has no depth significance.
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    mid = counts.cumsum() - (counts + 1.0) * 0.5
    return mid[inverse]


def _rho(a, b):
    if a.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return round(float(np.corrcoef(_ranks(a), _ranks(b))[0, 1]), 4)


def _spearman(a: np.ndarray, b: np.ndarray, mask: np.ndarray):
    mask = mask & np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 0.05 * mask.size:
        return None
    return _rho(a[mask], b[mask])


def predicted_disparity(nearness, safety, convergence):
    """What the warp does with the published map, up to the strength factor
    (synth3d.hlsl: comfortable_depth_offset and the safety budget of
    disp_for_nearness). Unsafe texels keep 8 % of their disparity: they are
    flattened toward the SCREEN PLANE, whatever depth surrounds them."""
    d = nearness - convergence
    span = np.where(d >= 0.0, max(0.08, 1.0 - convergence),
                    max(0.08, convergence))
    z = np.clip(np.abs(d) / span, 0.0, 1.0)
    knee = np.where(d >= 0.0, 0.68, 0.76)
    over = np.maximum(0.0, z - knee)
    soft = np.where(z <= knee, z, knee + over / (1.0 + 1.60 * over))
    t = np.clip((safety - 0.22) / (0.88 - 0.22), 0.0, 1.0)
    budget = 0.08 + 0.92 * (t * t * (3.0 - 2.0 * t))
    return np.sign(d) * soft * span * budget


def _low_depth(grid):
    """Match upload_depth_low: integer 16x16 boxes and a 3x3 binomial.

    The last block in either dimension can be smaller (756, 322, ...).
    """
    raw = np.rint(grid.astype(np.float64) * 65535).astype(np.int64)
    rows, cols = (np.arange(0, n, 16) for n in raw.shape)
    area = np.outer(np.diff(np.r_[rows, raw.shape[0]]),
                    np.diff(np.r_[cols, raw.shape[1]]))
    sums = np.add.reduceat(np.add.reduceat(raw, rows, axis=0), cols, axis=1)
    small = ((sums + area // 2) // area).astype(np.float32)
    k = np.array([1., 2., 1.], dtype=np.float32)
    blurred = cv2.sepFilter2D(small, -1, k, k, borderType=cv2.BORDER_REPLICATE)
    return np.floor((blurred + 8) / 16) / 65535.


def local_valve_disparity(nearness, safety, convergence, low=None):
    """Approximate the local valve on the matched picture's coordinates.

    Given only a picture, blur its active rows. The live comparison passes
    the low-resolution field derived on the original depth grid.
    """
    valid = np.isfinite(nearness)
    if not valid.any():
        return np.full_like(nearness, np.nan)
    filled = np.where(valid, nearness, float(np.nanmean(nearness)))
    blurred = low
    if blurred is None:
        blurred = cv2.resize(_low_depth(filled), nearness.shape[::-1],
                             interpolation=cv2.INTER_LINEAR)
    t = np.clip((safety - 0.22) / (0.88 - 0.22), 0.0, 1.0)
    budget = np.nan_to_num(0.08 + 0.92 * (t * t * (3.0 - 2.0 * t)), nan=1.0)
    effective = blurred + budget * (filled - blurred)
    out = predicted_disparity(effective, np.ones_like(effective), convergence)
    out[~valid] = np.nan
    return out


def _nearness_on_picture(nearness, status, match_shape, source_shape):
    """Resize the grid map onto the matcher's picture; NaN outside the
    active rows reported by the service (crop=top:bottom:w:h)."""
    import re
    height, width = match_shape
    top, bottom = 0, source_shape[0]
    m = re.search(r"\bcrop=(\d+):(\d+):(\d+):(\d+)", status or "")
    ready = re.search(r"\bcrop_ready=1\b", status or "")
    if m and ready and int(m.group(4)) > 0:
        scale = source_shape[0] / float(m.group(4))
        top = int(round(int(m.group(1)) * scale))
        bottom = source_shape[0] - int(round(int(m.group(2)) * scale))
    if bottom - top < source_shape[0] // 4:
        return None
    y0 = int(round(top * height / source_shape[0]))
    y1 = int(round(bottom * height / source_shape[0]))
    out = np.full((height, width), np.nan, dtype=np.float32)
    out[y0:y1] = cv2.resize(nearness, (width, max(1, y1 - y0)),
                            interpolation=cv2.INTER_LINEAR)
    return out


def compare(real: np.ndarray, real_ok: np.ndarray,
            synth: np.ndarray, synth_ok: np.ndarray):
    mask = real_ok & synth_ok & np.isfinite(real) & np.isfinite(synth)
    count = int(mask.sum())
    if count < 0.05 * mask.size:
        return None
    r = real[mask].astype(np.float64)
    s = synth[mask].astype(np.float64)
    budget_real = float(np.percentile(r, 98) - np.percentile(r, 2))
    budget_synth = float(np.percentile(s, 98) - np.percentile(s, 2))
    spearman = _rho(r, s)
    design = np.stack((s, np.ones_like(s)), axis=1)
    (gain, offset), *_ = np.linalg.lstsq(design, r, rcond=None)
    residual = r - (gain * s + offset)
    total = float(np.var(r))
    return {
        "valid_pct": round(100.0 * count / mask.size, 1),
        "spearman": spearman,
        "fit_gain": round(float(gain), 3),
        "fit_offset_pct": round(float(offset), 3),
        "fit_r2": round(1.0 - float(np.var(residual)) / total, 4)
        if total > 1e-9 else None,
        "residual_rms_pct": round(float(np.sqrt(np.mean(residual ** 2))), 4),
        "real_budget_pct": round(budget_real, 3),
        "synth_budget_pct": round(budget_synth, 3),
    }


# ------------------------------------------------------------ conversion
def raw_model_depth(left, model: Path, grid_w: int, grid_h: int):
    """Raw output of the depth graph for one frame (y, u, v planes, BT.709
    limited), prepared like an SDR source."""
    y, u, v = left
    height, width = y.shape
    i420 = np.concatenate((y.reshape(-1), u.reshape(-1), v.reshape(-1)))
    bgr = cv2.cvtColor(i420.reshape(height * 3 // 2, width),
                       cv2.COLOR_YUV2BGR_I420)
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (grid_w, grid_h),
                     interpolation=cv2.INTER_AREA)
    return np.asarray(native.depth_infer_test(
        str(model), str(ROOT / "ort_tensorrt"), np.ascontiguousarray(rgb),
        756, grid_w, grid_h), dtype=np.float32).reshape(grid_h, grid_w)


def _model_for(width: int, height: int, active_aspect: float) -> tuple:
    """(model path, grid w, grid h): the production choice for this shape."""
    models = ROOT / "models"
    if active_aspect >= 1.80:
        best = None
        for grid_h in (322, 350, 378, 406):
            path = models / f"da3_base_756x{grid_h}.onnx"
            if path.exists():
                err = abs(756.0 / grid_h - active_aspect)
                if best is None or err < best[0]:
                    best = (err, path, 756, grid_h)
        if best is not None:
            return best[1], best[2], best[3]
    return models / "da3_base_756.onnx", 756, 756


def _active_aspect(y: np.ndarray) -> float:
    rows = np.where(y.mean(axis=1) > 20.0)[0]
    if rows.size < y.shape[0] // 4:
        return y.shape[1] / float(y.shape[0])
    return y.shape[1] / float(rows[-1] - rows[0] + 1)


def run_excerpt(source: StereoSource, start_s: float, seconds: float, warmup_s: float,
                capture_every: int, strength: float, convergence: float,
                app, window, sheet_dir, model_every=0,
                use_scout=True, sheet_all=False,
                trace_frames=False, valve_local=True, layers=True,
                volume=False, window_mask=False):  # noqa: C901
    frames = stereo_frames(source, start_s)
    first_left, first_right = next(frames)
    height, width = first_left[0].shape
    aspect = _active_aspect(first_left[0])
    model, grid_w, grid_h = _model_for(width, height, aspect)
    renderer = native.NativeRenderer()
    if not renderer.initialize(int(window.winId()), window.width(),
                               window.height()):
        raise RuntimeError(renderer.last_error())
    captures = []
    try:
        renderer.set_source_aspect(width / float(height))
        if hasattr(renderer, "synth3d_set_safety_valve_local"):
            renderer.synth3d_set_safety_valve_local(valve_local)
        renderer.synth3d_set_contour_layers(layers)
        renderer.synth3d_set_relief(volume, window_mask)
        if not renderer.set_synth3d(
                True, strength, convergence, False, str(model),
                str(ROOT / "ort_tensorrt"), False, 756, grid_w, grid_h,
                0.0, 0.0, False, True, True):
            raise RuntimeError(renderer.last_error())
        # A cold TensorRT build can take several minutes. Use the same
        # number of real warm-up frames in each comparison.
        deadline = time.monotonic() + 900
        while True:
            status = renderer.synth3d_status()
            if "state=running" in status:
                break
            if "state=error" in status or time.monotonic() > deadline:
                raise RuntimeError(status)
            app.processEvents()
            time.sleep(.05)
        period = 1.0 / DEFAULT_FPS
        warm_frames = int(round(warmup_s / period))
        total = warm_frames + int(round(seconds / period))
        # The player's cut scout looks at decoded frames ahead of the one
        # on screen and tells the renderer where the shot boundaries are;
        # without it a cut is left to the depth service's own detectors.
        trace = [] if trace_frames else None
        trace_prev = None
        scout = None
        if use_scout:
            from sylc.lookahead_scout import LookAheadScout
            scout = LookAheadScout(reorder_depth=0)
        ahead = collections.deque([(first_left, first_right)])
        pushed = 0
        exhausted = False
        next_due = time.perf_counter()
        index = 0
        status = ""
        gaps, present_ms = [], []
        while index < total:
            while not exhausted and len(ahead) <= SCOUT_LEAD:
                try:
                    ahead.append(next(frames))
                except StopIteration:
                    exhausted = True
            if not ahead:
                break
            if scout is not None:
                while pushed < index + len(ahead):
                    scout.push(ahead[pushed - index][0][0],
                               pushed * period * 1000.0)
                    pushed += 1
            left, right_y = ahead.popleft()
            pts_ms = index * period * 1000.0
            if scout is not None:
                events = scout.next_events(pts_ms)
                cut_in = events.get("cut_in_ms")
                storm_in = events.get("storm_in_ms")
                cut_pts = events.get("cut_pts_ms")
                renderer.synth3d_set_lookahead(
                    ADVISORY_NONE if cut_in is None else float(cut_in),
                    ADVISORY_NONE if storm_in is None else float(storm_in),
                    -1.0 if cut_pts is None else float(cut_pts))
            if trace is not None:
                from sylc import lookahead_scout as _ls
                mini = _ls._subsample(left[0], _ls.CUT_SIDE).astype(
                    np.float32) / 255.0
                tv = (_ls._tv_distance(trace_prev, mini)
                      if trace_prev is not None else 0.0)
                trace_prev = mini
                st = renderer.synth3d_status()
                import re as _re2

                def _f(key, _st=st):
                    m = _re2.search(r"\b%s=([^ ]+)" % key, _st)
                    try:
                        return float(m.group(1)) if m else None
                    except ValueError:
                        return None
                trace.append([index, round(tv, 4), _f("depthres"),
                              _f("depthbase"), _f("conf"), _f("cuts"),
                              _f("cut_depth"), _f("cut_sign"),
                              _f("cut_bnd"), _f("cut_src")])
            renderer.set_video_time_ms(pts_ms)
            if not renderer.set_yuv_frame(*left):
                raise RuntimeError(renderer.last_error())
            if ahead and os.environ.get("SYLC_SYNTH3D_DEPTH_LEAD", "1") != "0":
                advance = min(3, len(ahead))
                renderer.synth3d_lead(*ahead[advance - 1][0],
                                      (index + advance) * period * 1000.0)
            start_present = time.perf_counter()
            if not renderer.present(0):
                raise RuntimeError(renderer.last_error())
            if index >= warm_frames:
                present_ms.append(1000 * (time.perf_counter() - start_present))
                import re
                match = re.search(r"\bpts_gap_ms=([-0-9.]+)", renderer.synth3d_status())
                if match and float(match.group(1)) >= 0.0:
                    gaps.append(float(match.group(1)))
            app.processEvents()
            if index >= warm_frames and (index - warm_frames) % capture_every == 0:
                packed = np.asarray(renderer.synth3d_read_plane(8))
                captures.append((
                    index, left, right_y,
                    np.asarray(renderer.synth3d_read_plane(0)).copy(),
                    np.asarray(renderer.synth3d_read_plane(3)).copy(),
                    (packed & 0xFFFF).astype(np.float32) / 65535.0,
                    (packed >> 16).astype(np.float32) / 65535.0,
                    renderer.synth3d_status(),
                    np.asarray(renderer.synth3d_read_plane(12))[..., :3].copy()
                    if sheet_dir is not None else None))
            index += 1
            next_due += period
            delay = next_due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_due = time.perf_counter()
        status = renderer.synth3d_status()
        cuts_seen = scout.cuts_published if scout is not None else None
    finally:
        frames.close()
        renderer.shutdown()

    def field(key):
        import re
        m = re.search(r"\b%s=([^ ]+)" % key, status)
        return m.group(1) if m else None

    rows = []
    for order, (index, left, right_y, synth_l, synth_r, nearness, safety,
                frame_status, model_input) in enumerate(captures):
        left_y = left[0]
        real, real_ok = disparity(left_y, right_y)
        synth, synth_ok = disparity(synth_l, synth_r)
        scores = compare(real, real_ok, synth, synth_ok)
        if scores is None:
            continue
        scores["frame"] = index
        raw_full = None
        # Engine state when this frame was presented (diagnosis of a map
        # that does not follow the picture).
        import re as _re
        for key in ("cuts", "cut_bnd", "cut_src", "cut_depth", "cut_sign",
                    "depthres", "depthbase", "conf", "age_ms", "fps",
                    "pts_gap_ms", "lead_ms", "depth_pts_ms", "flat_copy", "layers",
                    "alpha", "motion", "flow", "history", "stable"):
            found = _re.search(r"\b%s=([^ ]+)" % key, frame_status or "")
            if found:
                scores["st_" + key] = found.group(1)
        # The player's own depth map at that instant, laid over the picture
        # (the grid covers the active rows only). Disparity rises with
        # nearness, so ranks compare directly. Two uses: the ordering score
        # without the matcher's noise on a shallow synthesized pair, and a
        # check of the instrument itself (output pair vs the map it was
        # warped with).
        near_full = _nearness_on_picture(nearness, frame_status, real.shape,
                                         left_y.shape)
        safe_full = _nearness_on_picture(safety, frame_status, real.shape,
                                         left_y.shape)
        if near_full is not None:
            scores["spearman_geometry"] = _spearman(real, near_full, real_ok)
            # Instrument check: the matcher's reading of the output pair
            # against what the warp was asked to do with this very map.
            predicted = predicted_disparity(near_full, safe_full, convergence)
            low = _nearness_on_picture(_low_depth(nearness), frame_status,
                                       real.shape, left_y.shape)
            local = local_valve_disparity(near_full, safe_full, convergence, low)
            scores["matcher_check"] = _spearman(
                synth, local if valve_local else predicted, synth_ok)
            # Same ordering score if nothing were flattened, and the share
            # of the picture the safety valve holds near the screen plane.
            scores["spearman_predicted"] = _spearman(real, predicted, real_ok)
            scores["spearman_local_valve"] = _spearman(
                real, local,
                real_ok)
            scores["unsafe_pct"] = round(100.0 * float(np.nanmean(
                safe_full < 0.55)), 1)
        if model_every > 0 and order % model_every == 0:
            # The depth model alone on this very frame (one cold inference,
            # no history, no stabilizer): tells a model error from what the
            # player then does with the model's output.
            raw = raw_model_depth(left, model, grid_w, grid_h)
            raw_full = cv2.resize(raw, (real.shape[1], real.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
            scores["spearman_model"] = _spearman(real, raw_full, real_ok)
            if near_full is not None:
                # Does the published map still rank like the model's own
                # answer for this frame? Low = the temporal pipeline, not the
                # model, decided the ordering.
                scores["map_vs_model"] = _spearman(
                    near_full, raw_full, np.isfinite(near_full))
        else:
            raw_full = None
        rows.append(scores)
        if sheet_dir is not None and (
                sheet_all or len(rows) in (1, max(2, len(captures) // 2))):
            sheet_dir.mkdir(parents=True, exist_ok=True)

            def tint(d, ok):
                lo, hi = np.percentile(d[ok], [2, 98]) if ok.any() else (0, 1)
                g = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
                img = cv2.applyColorMap((g * 255).astype(np.uint8),
                                        cv2.COLORMAP_TURBO)
                img[~ok] = 0
                return img
            small = cv2.resize(left_y, (real.shape[1], real.shape[0]),
                               interpolation=cv2.INTER_AREA)
            panels = [cv2.cvtColor(small, cv2.COLOR_GRAY2BGR),
                      tint(real, real_ok), tint(synth, synth_ok)]
            if near_full is not None:
                panels.append(tint(near_full, np.isfinite(near_full)))
                gray = np.nan_to_num(safe_full, nan=0.0)
                panels.append(cv2.cvtColor(
                    (np.clip(gray, 0, 1) * 255).astype(np.uint8),
                    cv2.COLOR_GRAY2BGR))
            if raw_full is not None:
                panels.append(tint(raw_full, np.ones(raw_full.shape, bool)))
            if model_input is not None:
                # What the depth model was last given (its own grid): a map
                # that does not match the picture is explained here or not.
                seen = cv2.resize(
                    np.clip(model_input[..., ::-1] * 255.0, 0, 255).astype(
                        np.uint8), (real.shape[1], real.shape[0]),
                    interpolation=cv2.INTER_AREA)
                panels.append(seen)
            sheet = np.hstack(panels)
            cv2.imwrite(str(sheet_dir / (
                f"{source.label}_{int(start_s):05d}s_f{index:04d}.png")), sheet)
    return {
        "start_s": start_s, "frames_scored": len(rows),
        "pts_gap_count": len(gaps),
        "pts_gap_p50_p95_ms": np.percentile(gaps, [50, 95]).tolist() if gaps else None,
        "present_call_p95_p99_ms": np.percentile(
            present_ms, [95, 99]).tolist() if present_ms else None,
        "source": [width, height], "active_aspect": round(aspect, 3),
        "model": model.name, "depth_fps": field("fps"),
        "layers": field("layers"), "depth_state": field("state"), "prep": field("prep"),
        "scout_cuts": cuts_seen, "service_cuts": field("cuts"),
        "trace": trace,
        "rows": rows,
    }


def _median(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.median(values)), 4) if values else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--volume", action="store_true", help="Enhance surface depth")
    ap.add_argument("--window-mask", action="store_true", help="Floating stereo window")
    ap.add_argument("--single-picture", action="store_true",
                    help="Use the historical single-layer warp")
    ap.add_argument("media", type=Path)
    ap.add_argument("--starts", default="60",
                    help="comma-separated start times in seconds")
    ap.add_argument("--spread", type=int, default=0,
                    help="instead of --starts: this many excerpts spread "
                         "evenly over a disc feature (needs its duration)")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--warmup", type=float, default=5.0,
                    help="seconds played before the first capture")
    ap.add_argument("--capture-every", type=int, default=6)
    ap.add_argument("--strength", type=float, default=3.0,
                    help="measurement strength (%% width): ranks and the "
                         "affine fit are scale-free, and the matcher needs "
                         "disparities it can read (0.8 was too shallow)")
    ap.add_argument("--convergence", type=float, default=0.62)
    ap.add_argument("--min-real-budget", type=float, default=0.3,
                    help="frames whose real depth budget (%% width) is "
                         "below this are reported but not aggregated")
    ap.add_argument("--valve", choices=("local", "screen"), default="local",
                    help="the warp's safety valve: local (the player's "
                         "default) or the historical screen-plane one")
    ap.add_argument("--no-scout", action="store_true",
                    help="do not run the player's cut scout (diagnostic: "
                         "what a missed cut does)")
    ap.add_argument("--model-every", type=int, default=4,
                    help="score the raw depth model on every Nth captured "
                         "frame (0 = never; one cold inference each)")
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--sheet-dir", type=Path, default=None)
    ap.add_argument("--trace", action="store_true",
                    help="record for EVERY frame the scout's distance and "
                         "the engine's residual/baseline/confidence/cuts")
    ap.add_argument("--sheet-all", action="store_true",
                    help="write a contact sheet for every scored frame")
    args = ap.parse_args()

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication(sys.argv)
    window = QWidget()
    window.setWindowTitle("SyLC 2D->3D stereo reference")
    window.setWindowFlags(Qt.WindowType.Tool |
                          Qt.WindowType.FramelessWindowHint)
    window.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
    window.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen, True)
    window.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
    window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
    window.resize(480, 270)
    window.move(20, 20)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.show()
    app.processEvents()

    source = StereoSource(args.media)
    print(f"source: {source.path} ({source.kind}, duration "
          f"{source.duration_s:.0f} s, clips {getattr(source, 'clips', 1)}, "
          f"base view is {'right' if source.base_is_right else 'left'})",
          flush=True)
    if args.spread > 0:
        if source.duration_s <= 0:
            source.close()
            ap.error("--spread needs a disc feature with a known duration")
        starts = [source.duration_s * (0.08 + 0.84 * (k + 0.5) / args.spread)
                  for k in range(args.spread)]
    else:
        starts = [float(s) for s in args.starts.split(",") if s.strip()]
    excerpts = []
    for start in starts:
        try:
            excerpt = run_excerpt(
                source, start, args.seconds, args.warmup,
                args.capture_every, args.strength, args.convergence,
                app, window, args.sheet_dir, args.model_every,
                not args.no_scout, args.sheet_all, args.trace,
                args.valve == "local", not args.single_picture,
                args.volume, args.window_mask)
        except Exception as exc:  # one bad seek must not lose the others
            print(f"{start:8.1f}s  failed: {exc!r}", flush=True)
            continue
        deep = [r for r in excerpt["rows"]
                if r["real_budget_pct"] >= args.min_real_budget]
        excerpt["summary"] = {
            "frames_with_depth": len(deep),
            "spearman_median": _median(deep, "spearman"),
            "spearman_model_median": _median(deep, "spearman_model"),
            "map_vs_model_median": _median(deep, "map_vs_model"),
            "spearman_geometry_median": _median(deep, "spearman_geometry"),
            "matcher_check_median": _median(deep, "matcher_check"),
            "spearman_predicted_median": _median(deep, "spearman_predicted"),
            "spearman_local_valve_median": _median(deep, "spearman_local_valve"),
            "unsafe_pct_median": _median(deep, "unsafe_pct"),
            "fit_r2_median": _median(deep, "fit_r2"),
            "fit_gain_median": _median(deep, "fit_gain"),
            "residual_rms_pct_median": _median(deep, "residual_rms_pct"),
            "real_budget_pct_median": _median(deep, "real_budget_pct"),
            "synth_budget_pct_median": _median(deep, "synth_budget_pct"),
        }
        excerpts.append(excerpt)
        s = excerpt["summary"]
        print(f"{start:8.1f}s  frames={excerpt['frames_scored']:2d} "
              f"deep={s['frames_with_depth']:2d}  spearman={s['spearman_median']}  "
              f"cuts={excerpt['scout_cuts']}/{excerpt['service_cuts']}  "
              f"model={s['spearman_model_median']}  "
              f"geom={s['spearman_geometry_median']}  pred={s['spearman_predicted_median']}  "
              f"local={s['spearman_local_valve_median']}  "
              f"check={s['matcher_check_median']}  unsafe={s['unsafe_pct_median']}%  "
              f"r2={s['fit_r2_median']}  gain={s['fit_gain_median']}  "
              f"budget real/synth={s['real_budget_pct_median']}/"
              f"{s['synth_budget_pct_median']} %  depth_fps={excerpt['depth_fps']} "
              f"model={excerpt['model']}", flush=True)

    source.close()
    all_deep = [r for e in excerpts for r in e["rows"]
                if r["real_budget_pct"] >= args.min_real_budget]
    valid_rhos = [r["spearman"] for r in all_deep if r["spearman"] is not None]
    report = {
        "layers_requested": not args.single_picture,
        "volume": args.volume, "floating_window": args.window_mask,
        "media": str(args.media), "feature": str(source.path),
        "base_is_right": source.base_is_right, "strength": args.strength,
        "valve": args.valve,
        "convergence": args.convergence, "match_width": MATCH_WIDTH,
        "excerpts": excerpts,
        "summary": {
            "excerpts": len(excerpts), "frames_with_depth": len(all_deep),
            "spearman_median": _median(all_deep, "spearman"),
            "spearman_model_median": _median(all_deep, "spearman_model"),
            "spearman_geometry_median": _median(all_deep, "spearman_geometry"),
            "matcher_check_median": _median(all_deep, "matcher_check"),
            "spearman_predicted_median": _median(all_deep, "spearman_predicted"),
            "spearman_local_valve_median": _median(all_deep, "spearman_local_valve"),
            "unsafe_pct_median": _median(all_deep, "unsafe_pct"),
            "spearman_p10": round(float(np.percentile(
                valid_rhos, 10)), 4) if valid_rhos else None,
            "undefined_ranks": len(all_deep) - len(valid_rhos),
            "fit_r2_median": _median(all_deep, "fit_r2"),
            "fit_gain_median": _median(all_deep, "fit_gain"),
            "residual_rms_pct_median": _median(all_deep, "residual_rms_pct"),
        },
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
