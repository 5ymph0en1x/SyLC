"""Asynchronous MatAnyone 2 bridge for the native 2D -> 3D renderer.

The player stays on Python 3.14 while the PyTorch runtime lives in an isolated
interpreter of its own (installed on demand by ``matte_fetcher``; a developer's
``uv`` environment is still recognised).  Frames cross the process boundary through a tiny binary
stdio protocol with an optional shared YUV slot. Submission is latest-only:
decoder/presentation pacing is never allowed to wait for matting.
"""

from __future__ import annotations

import collections
import concurrent.futures
from dataclasses import dataclass, replace
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Optional

import cv2
import numpy as np

from sylc import matte_fetcher


log = logging.getLogger("SyLC.MatAnyone2")


def _sample_peak(plane: np.ndarray) -> int:
    """Return the stored peak for an 8/10-bit decoder plane.

    Software yuv420p10 frames carry their 10 useful bits in bits 0..9 while
    DXVA P010 carries the same code in bits 6..15.  Treating both uint16
    layouts as 0..1023 turns every hardware frame white and destroys both
    scene-cut and contour-lock evidence.
    """
    src = np.asarray(plane)
    if src.dtype == np.uint8:
        return 255
    if src.dtype != np.uint16:
        raise TypeError(f"unsupported YUV plane dtype: {src.dtype}")
    if not src.size:
        return 1023
    # A regular sample is enough to distinguish the layouts and avoids a full
    # UHD reduction in the presentation thread. Limited-range P010 black is
    # code 64 << 6 (=4096), so real P010 frames cross this threshold too.
    sy = max(1, src.shape[0] // 64)
    sx = max(1, src.shape[1] // 64)
    observed = int(np.max(src[::sy, ::sx]))
    return 65472 if observed > 4095 else 1023


def _is_private_plane(plane: np.ndarray) -> bool:
    """Is this C-contiguous memory that NumPy itself allocated?

    True for an array made by ``np.array(..., copy=True)`` and for views of
    one; False for anything wrapping foreign memory (a decoder's frame pool
    seen through ctypes, a bytes object), which may be recycled under us.
    """
    if not isinstance(plane, np.ndarray) or not plane.flags.c_contiguous:
        return False
    root = plane
    while isinstance(root.base, np.ndarray):
        root = root.base
    return root.base is None and bool(root.flags.owndata)


def _plane_to_u8(plane: np.ndarray, sample_peak: Optional[int] = None) -> np.ndarray:
    src = np.asarray(plane)
    if src.ndim != 2:
        raise ValueError("YUV planes must be two-dimensional")
    if src.dtype == np.uint8:
        return src
    if src.dtype == np.uint16:
        peak = int(sample_peak) if sample_peak is not None else _sample_peak(src)
        return np.clip((src.astype(np.float32) * (255.0 / float(peak))) + 0.5,
                       0, 255).astype(np.uint8)
    raise TypeError(f"unsupported YUV plane dtype: {src.dtype}")


@dataclass(frozen=True)
class MatAnyone2Runtime:
    python: Path
    worker: Path
    checkpoint: Path
    seed_checkpoint: Path
    model_root: Path

    @classmethod
    def discover(cls, source_root: str | os.PathLike[str]) -> Optional["MatAnyone2Runtime"]:
        """Find a complete offline runtime; never downloads during playback.

        Three sources, in this order: the ``SYLC_MATANYONE2_*`` overrides, the
        runtime the player installed on demand (``matte_fetcher``: a
        ``matanyone2`` directory beside the executable, in the source tree or
        in the per-user directory, complete only once its marker is written),
        then a developer's ``models_dev_nc`` environment.
        """
        source = Path(source_root).resolve()
        exe_root = Path(os.path.abspath(os.path.dirname(os.sys.argv[0])))
        module_root = Path(__file__).resolve().parent
        roots = []
        for root in (exe_root, source, module_root):
            if root not in roots:
                roots.append(root)

        worker_env = os.environ.get("SYLC_MATANYONE2_WORKER", "").strip()
        worker_candidates = ([Path(worker_env)] if worker_env else []) + [
            root / "synth3d_matanyone2_worker.py" for root in roots
        ]
        installed = [layout for layout in (
            matte_fetcher.installed_layout(directory)
            for directory in matte_fetcher.candidate_dirs(
                *roots, matte_fetcher.per_user_root()))
            if layout is not None]
        python_env = os.environ.get("SYLC_MATANYONE2_PYTHON", "").strip()
        python_candidates = ([Path(python_env)] if python_env else []) + [
            Path(layout.python) for layout in installed] + [
            root / "models_dev_nc" / "matanyone2_runtime" / ".venv" / "Scripts" / "python.exe"
            for root in roots
        ]
        model_env = os.environ.get("SYLC_MATANYONE2_MODELS", "").strip()
        model_roots = ([Path(model_env)] if model_env else []) + [
            Path(layout.model_root) for layout in installed] + [
            root / "models_dev_nc" / "matanyone2" for root in roots
        ]

        worker = next((p.resolve() for p in worker_candidates if p.is_file()), None)
        python = next((p.resolve() for p in python_candidates if p.is_file()), None)
        for model_root in model_roots:
            checkpoint = model_root / "matanyone2.pth"
            seed = model_root / "lraspp_mobilenet_v3_large-d234d4ea.pth"
            if python and worker and checkpoint.is_file() and seed.is_file():
                return cls(python, worker, checkpoint.resolve(), seed.resolve(),
                           model_root.resolve())
        return None


@dataclass(frozen=True)
class MatteFrame:
    sequence: int
    generation: int
    pts_ms: float
    alpha: np.ndarray
    inference_ms: float
    seeded: bool
    scene_cut: bool
    decode_ms: float = 0.0
    upload_ms: float = 0.0
    model_ms: float = 0.0
    readback_ms: float = 0.0
    # A network result has revision 0.  A contour-locked projection gets one
    # revision per displayed PTS so the widget really uploads the transported
    # alpha instead of keeping the first projection of the same network mask.
    transport_revision: int = 0
    tracking_confidence: float = 1.0
    # The transport's OWN verdict on whether this matte may drive the full
    # alpha reconstruction, rather than a scalar the renderer re-thresholds.
    # The renderer used to compare tracking_confidence against a copy of the
    # promotion threshold, which made one component span two modules: the
    # constant existed three times, the service had to tune its score so the
    # renderer's comparison landed on the intended side, and that tuning ran
    # into a float boundary that no amount of care in the renderer could fix.
    # A boolean has no boundary.  Default True: a fresh network observation is
    # fully trusted, which is what tracking_confidence=1.0 used to express.
    allow_contour: bool = True
    transport_kind: str = "network"
    # Per-pixel registration reliability in CURRENT-frame matte coordinates.
    # None denotes a fresh network observation and is therefore fully trusted.
    # Transported mattes retain the forward/backward and photometric evidence
    # that used to be collapsed into tracking_confidence alone.
    reliability: Optional[np.ndarray] = None
    # The renderer's texture layout for this alpha and reliability, (H, W, 4)
    # uint8, when the player computed it ahead of presentation (off the
    # interface thread, once for all renderers). None: each renderer derives
    # it itself at upload, as it always did. Never an input of the pipeline.
    packed: Optional[np.ndarray] = None

    def matches(self, pts_ms: float, max_pts_delta_ms: float) -> bool:
        if not math.isfinite(pts_ms) or not math.isfinite(self.pts_ms):
            return True
        # Never project a mask from the future onto an older frame after a seek.
        delta = pts_ms - self.pts_ms
        return -40.0 <= delta <= max_pts_delta_ms


class MatteAdvector:
    """Transport and lock the asynchronous alpha to the displayed frame.

    MatAnyone2 tourne à ~5 Hz sur un film à 24 : l'alpha a jusqu'à 5 frames
    de retard.  Codec MVs cannot solve that robustly: HEVC does not expose
    them in the current player, H.264 prediction blocks are not dense optical
    flow, and the signal used to arrive after presentation.  The primary path
    therefore estimates a bidirectional dense flow between the exact luma
    submitted with the matte and the luma being displayed.  The old codec-MV
    path remains only as a compatibility fallback.

    A forward/backward plus photometric score makes the feature fail closed:
    an old or untrackable matte is removed instead of protecting a contour at
    the wrong location.  This path is codec-independent and resets with the
    existing shot/seek epoch.
    """

    MAX_STEPS = 12
    MAX_FRAMES = 64
    # The network result is already several displayed frames old when it
    # reaches the player.  Keep enough history to compensate the measured
    # 300-420 ms worker latency, but never let a mask become long-lived scene
    # memory.  Older alpha is removed, even if optical flow still returns a
    # numerically plausible field.
    DEFAULT_MAX_TRANSPORT_MS = 520.0
    # Without current-frame evidence an asynchronous observation is safe only
    # within roughly one 24 fps frame. Older data is unknown, never background.
    FRESH_WITHOUT_TRANSPORT_MS = 45.0
    # Age that never costs confidence, and the decay applied beyond it.  The
    # floor is the historical constant: on a pipeline whose delivery latency is
    # already under it, the score is unchanged.  See _age_grace_ms.
    MIN_AGE_GRACE_MS = 120.0
    AGE_DECAY_MS = 420.0
    # The measured 4K path reaches 420 ms.  Half the 520 ms horizon left only
    # a 0.683 age ceiling there, effectively requiring perfect image evidence
    # to reach CONTOUR_MIN_CONFIDENCE below.  65% leaves useful evidence
    # margin at that latency.
    AGE_GRACE_HORIZON_RATIO = 0.65
    # The evidence at which this transport promotes a matte from the
    # conservative ownership guard to the full alpha reconstruction.  This is
    # the service's own policy and exists once: the renderer consumes the
    # resulting MatteFrame.allow_contour and holds no threshold of its own.
    # The proportional cap above scales with _max_transport_ms while
    # AGE_DECAY_MS does not, so a proportional cap alone let a tightened
    # horizon paradoxically loosen promotion (a 300 ms horizon put the age term
    # at 0.779 at expiry, above the threshold); the derived cap below fixes it.
    CONTOUR_MIN_CONFIDENCE = 0.68
    # Staleness at which the age term alone falls to CONTOUR_MIN_CONFIDENCE:
    # exp(-(H - g) / AGE_DECAY_MS) <= threshold  <=>  g <= H - this margin.
    AGE_GATE_MARGIN_MS = AGE_DECAY_MS * math.log(1.0 / CONTOUR_MIN_CONFIDENCE)
    # Delivery latency is measured, not assumed.  A short median rejects a
    # single late frame while still following a real cadence change within a
    # second of playback.
    ARRIVAL_SAMPLES = 8

    def __init__(self):
        self._steps = collections.deque(maxlen=self.MAX_STEPS)
        self._frames = collections.deque(maxlen=self.MAX_FRAMES)
        self._cache_key = None
        self._cache = None
        try:
            side = int(os.environ.get("SYLC_SYNTH3D_CONTOUR_LOCK_SIDE", "288"))
        except ValueError:
            side = 288
        self._track_side = max(128, min(512, side))
        try:
            threshold = float(os.environ.get(
                "SYLC_SYNTH3D_CONTOUR_LOCK_MIN_CONFIDENCE", "0.32"))
        except ValueError:
            threshold = 0.32
        self._min_confidence = max(0.05, min(0.95, threshold))
        try:
            max_age = float(os.environ.get(
                "SYLC_SYNTH3D_CONTOUR_LOCK_MAX_AGE_MS",
                str(self.DEFAULT_MAX_TRANSPORT_MS)))
        except ValueError:
            max_age = self.DEFAULT_MAX_TRANSPORT_MS
        self._max_transport_ms = max(80.0, min(700.0, max_age))
        self._dense_enabled = os.environ.get(
            "SYLC_SYNTH3D_CONTOUR_LOCK", "1") != "0"
        mode = os.environ.get(
            "SYLC_SYNTH3D_CONTOUR_LOCK_MODE", "parallel").strip().lower()
        self._lock_mode = (mode if mode in (
            "parallel", "bidirectional") else "parallel")
        self._dis = None
        self._dis_reverse = None
        self._flow_pool = (concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="MatteContourReverse")
            if self._lock_mode == "parallel" else None)
        self._last_lock_ms = 0.0
        self._last_confidence = 0.0
        self._last_local_reject_pct = 0.0
        self._last_sparse_pct = 0.0
        self._last_kind = "idle"
        self._last_age_ms = 0.0
        self._last_error = ""
        self._rejected = 0
        self._arrivals = collections.deque(maxlen=self.ARRIVAL_SAMPLES)
        self._arrival_identity = None
        self._last_grace_ms = self.MIN_AGE_GRACE_MS
        self._last_allow_contour = True
        self._last_terms = {}
        # Engagement census.  A single status sample says nothing about a
        # decision taken per displayed frame: six consecutive False readings
        # are unremarkable at a 40% pass rate, and "contour never engages" and
        # "contour engages intermittently" call for opposite work -- the
        # second is also what makes a fringe SHIMMER rather than sit still.
        self._contour_frames = 0
        self._guard_frames = 0
        # Rejection census by CAUSE.  81% of attempts are refused before the
        # mode is even chosen, so the mode split describes a sixth of the
        # story; the causes are what say whether the loss is the flow, the
        # matte, or the ring.
        self._reject_causes = {"empty_boundary": 0, "weak_evidence": 0,
                               "no_luma_pair": 0, "over_horizon": 0,
                               "no_mv_evidence": 0, "exception": 0}
        # An empty boundary has two opposite causes and the counter cannot
        # tell them apart: an alpha with nothing in it, or an alpha that
        # fills the frame so its silhouette is off-screen. dilate == erode in
        # both. The foreground fraction on those frames separates them.
        self._empty_fg_fraction = []
        # Empty-matte census against time since the model's last epoch reset.
        # A defect and correct behaviour produce the same 76% figure: if the
        # empties cluster in the first few hundred ms after a cut, the model is
        # returning zeros while it re-seeds and that is repairable; if they are
        # flat across the shot, there is simply no human on screen and nothing
        # to fix. The counter cannot be read without this split.
        self._epoch_generation = None
        self._epoch_started_ms = None
        self._epoch_bins = [100.0, 250.0, 500.0, 1000.0, 2500.0, 1e12]
        self._epoch_empty = [0] * len(self._epoch_bins)
        self._epoch_total = [0] * len(self._epoch_bins)
        self._epoch_since_ms = -1.0
        # One-frame chain hop.  Mesuré (2026-08-10, Oblivion 1080p, worker à
        # ~13 fps): les rejets weak_evidence sont des frames à fort mouvement
        # où le DIS échoue sur le gap long (âge médian 125 ms = 3 frames à la
        # cadence réelle), alors que le MÊME contrôle FB+photométrique passe
        # sur un pas d'une frame d'affichage dans 94% de ces cas (120/128).
        # La source de chaîne est la dernière matte transportée ACCEPTÉE ;
        # l'horizon dur reste indexé sur le pts RÉSEAU d'origine.
        self._chain = None
        self._chain_origin_ms = -1.0
        self._chained_frames = 0
        self._last_dense_cause = ""

    @staticmethod
    def _u8_luma(y_plane: np.ndarray, sample_peak: Optional[int] = None) -> np.ndarray:
        y = np.asarray(y_plane)
        if y.ndim != 2 or y.size == 0:
            raise ValueError("luma plane must be a non-empty 2-D array")
        return _plane_to_u8(y, sample_peak)

    def note_frame(self, y_plane: np.ndarray, pts_ms: float,
                   sample_peak: Optional[int] = None) -> None:
        """Remember the exact displayed luma on a small tracking grid.

        The resize/copy happens synchronously while the decoder-owned plane is
        valid.  At 1920x816 the default grid is 678x288; DIS then costs only a
        few milliseconds and both H.264 and H.265 use the identical path.
        """
        if not self._dense_enabled:
            return
        try:
            pts = float(pts_ms)
            if not math.isfinite(pts) or pts < 0.0:
                return
            y = np.asarray(y_plane)
            if (y.ndim != 2 or y.size == 0 or
                    y.dtype not in (np.uint8, np.uint16)):
                raise ValueError("unsupported luma plane")
            h, w = y.shape
            scale = min(1.0, self._track_side / float(min(h, w)))
            tw = max(16, int(round(w * scale / 2.0)) * 2)
            th = max(16, int(round(h * scale / 2.0)) * 2)
            small = cv2.resize(
                y, (tw, th), interpolation=(cv2.INTER_AREA
                                             if scale < 1.0
                                             else cv2.INTER_LINEAR))
            # P010 conversion happens after resize. Converting the 1920x816
            # source to float first cost several needless milliseconds on the
            # HEVC path; only the small tracking grid needs to become uint8.
            small = np.ascontiguousarray(self._u8_luma(small, sample_peak))
            if self._frames:
                previous_pts = self._frames[-1][0]
                if pts < previous_pts - 1.0 or pts > previous_pts + 1000.0:
                    self._frames.clear()
                    self._cache_key = None
                    self._cache = None
                elif abs(pts - previous_pts) <= 0.05:
                    self._frames[-1] = (pts, small)
                    return
            self._frames.append((pts, small))
        except Exception:
            # Guidance must never become a playback dependency.
            return

    def note_hints(self, hints) -> None:
        """Un pas de mouvement (dict motionHintsReady) : blocs quart-de-pel
        par frame d'affichage -> px source par frame."""
        try:
            bw = int(hints['blocks_w'])
            bh = int(hints['blocks_h'])
            mv = np.asarray(hints['mv_xy'], np.int16).reshape(bh, bw, 2)
            fx = mv[..., 0].astype(np.float32) / 4.0
            fy = mv[..., 1].astype(np.float32) / 4.0
            valid = hints.get('valid')
            if valid is not None:
                bad = np.asarray(valid, np.uint8).reshape(bh, bw) == 0
                fx[bad] = 0.0
                fy[bad] = 0.0
            self._steps.append((float(hints['pts_ms']), fx, fy,
                                int(hints['source_width']),
                                int(hints['source_height'])))
        except Exception:
            pass

    def reset(self) -> None:
        self._steps.clear()
        self._frames.clear()
        self._cache_key = None
        self._cache = None
        self._last_lock_ms = 0.0
        self._last_confidence = 0.0
        self._last_local_reject_pct = 0.0
        self._last_sparse_pct = 0.0
        self._last_kind = "reset"
        self._last_age_ms = 0.0
        self._last_error = ""
        # A new epoch re-measures its own latency; one delivered matte is
        # enough to leave the conservative default again.
        self._arrivals.clear()
        self._arrival_identity = None
        self._last_grace_ms = self.MIN_AGE_GRACE_MS
        self._last_allow_contour = True
        self._chain = None
        self._chain_origin_ms = -1.0

    def status(self) -> dict:
        return {
            "enabled": self._dense_enabled,
            "kind": self._last_kind,
            "confidence": self._last_confidence,
            "local_reject_pct": self._last_local_reject_pct,
            "sparse_pct": self._last_sparse_pct,
            "lock_ms": self._last_lock_ms,
            "age_ms": self._last_age_ms,
            "max_age_ms": self._max_transport_ms,
            "grace_ms": self._last_grace_ms,
            # The published decision, not a score the consumer re-thresholds.
            "allow_contour": self._last_allow_contour,
            "contour_frames": self._contour_frames,
            "guard_frames": self._guard_frames,
            "chained_frames": self._chained_frames,
            "reject_causes": dict(self._reject_causes),
            "epoch_empty": list(self._epoch_empty),
            "epoch_total": list(self._epoch_total),
            "empty_fg": (
                [round(float(np.percentile(self._empty_fg_fraction, q)), 4)
                 for q in (5, 50, 95)] if self._empty_fg_fraction else []),
            "terms": dict(self._last_terms),
            "error": self._last_error,
            "rejected": self._rejected,
            "track_side": self._track_side,
            "mode": self._lock_mode,
        }

    def _note_arrival(self, matte: MatteFrame, video_time_ms: float) -> None:
        """Sample this pipeline's own delivery latency, once per new matte."""
        identity = (matte.sequence, matte.generation)
        if identity == self._arrival_identity:
            return
        self._arrival_identity = identity
        # At first sight the age IS the latency: nothing displayed since this
        # mask was submitted could have produced a fresher one.  The first
        # matte in an epoch therefore indexes its own grace immediately
        # (subject to the floor and hard cap) and may pay no age penalty.  This
        # benefit of the doubt is intentional: generation invalidation and the
        # presentation-PTS floor have already rejected pre-cut/pre-seek masks,
        # while current-frame photometric/FB evidence still gates transport.
        age = float(video_time_ms) - float(matte.pts_ms)
        if 0.0 <= age <= self._max_transport_ms:
            self._arrivals.append(age)

    def _note_epoch_outcome(self, empty: bool) -> None:
        since = self._epoch_since_ms
        if since < 0.0:
            return
        for index, edge in enumerate(self._epoch_bins):
            if since < edge:
                self._epoch_total[index] += 1
                if empty:
                    self._epoch_empty[index] += 1
                return

    def _age_grace_ms(self) -> float:
        """Age that costs no confidence, indexed on the measured cadence.

        A fixed 120 ms grace made ``exp(-(age-120)/420)`` a hard ceiling on the
        score, so the 313-420 ms inference measured on the 4K/10-bit path could
        not reach CONTOUR_MIN_CONFIDENCE whatever the image evidence
        said — the full alpha reconstruction was closed by arithmetic on
        exactly the content that motivated it.  The unavoidable part of the age
        is the pipeline's own delivery latency, so only staleness ON TOP of
        that is charged.  Capping the grace at 65% of the hard horizon leaves
        useful image-evidence margin at the measured 420 ms upper latency: its
        age ceiling is 0.823, so an otherwise-good 0.85 evidence term can still
        cross the contour gate at full coverage.

        The second cap keeps the horizon, not the score, as the binding
        constraint at ANY configured horizon: AGE_GATE_MARGIN_MS is the
        staleness needed for the age term to fall to CONTOUR_MIN_CONFIDENCE, so
        a grace of H - that margin puts the term at the threshold on expiry,
        and anything smaller puts it below.  At the 520 ms default the
        proportional cap still binds (338 ms vs 358 ms) and behaviour is
        unchanged: the age term at expiry is 0.648.

        One documented limit: MIN_AGE_GRACE_MS is a floor, so the derived cap
        can only be honoured while H - AGE_GATE_MARGIN_MS >= MIN_AGE_GRACE_MS,
        i.e. above a ~282 ms horizon.  Below that the hard horizon is tighter
        than the decay itself and dominates the outcome regardless.  The
        promotion invariant does not rely on this cap arithmetically — see
        _contour_age_limit_ms, which enforces it by construction.
        """
        if not self._arrivals:
            return self.MIN_AGE_GRACE_MS
        latency = float(np.median(np.asarray(self._arrivals, dtype=np.float64)))
        return max(self.MIN_AGE_GRACE_MS,
                   min(latency,
                       self.AGE_GRACE_HORIZON_RATIO * self._max_transport_ms,
                       self._max_transport_ms - self.AGE_GATE_MARGIN_MS))

    def _contour_age_limit_ms(self, grace_ms: float) -> float:
        """Age from which promotion is refused, whatever the image evidence.

        The invariant is "a matte at the hard horizon never drives the full
        reconstruction".  Expressing it as ``exp(-(H - g) / DECAY) <= T`` and
        solving for g looked equivalent, but the exponential does not
        round-trip: with g = H - AGE_GATE_MARGIN_MS the term evaluates to
        0.6800000000000002 at 45 of the integer horizons where that cap binds,
        one ulp above the threshold, which admits the very case the cap exists
        to exclude.  Repairing that by nudging the margin buys well under an
        ulp and is empirically clean at best.

        Stating the invariant as an age comparison removes the question rather
        than shrinking it.  min() against the horizon is exact in binary
        floating point, and with a strict < the age_ms == horizon case is
        refused by construction, at every horizon, with no epsilon anywhere.
        """
        return min(grace_ms + self.AGE_GATE_MARGIN_MS, self._max_transport_ms)

    def _frame_near(self, pts_ms: float):
        if not self._frames:
            return None
        pts, luma = min(self._frames, key=lambda item: abs(item[0] - pts_ms))
        # 30 ms covers the 23.976/24 fps half-frame rounding while rejecting
        # an unrelated decode epoch or a frame absent from the ring.
        return (pts, luma) if abs(pts - pts_ms) <= 30.0 else None

    def _ensure_dis(self):
        if self._dis is None:
            self._dis = cv2.DISOpticalFlow_create(
                cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            self._dis.setUseSpatialPropagation(True)
        return self._dis

    def _ensure_reverse_dis(self):
        if self._dis_reverse is None:
            self._dis_reverse = cv2.DISOpticalFlow_create(
                cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            self._dis_reverse.setUseSpatialPropagation(True)
        return self._dis_reverse

    @staticmethod
    def _masked_percentile(values: np.ndarray, mask: np.ndarray, q: float,
                           fallback: float) -> float:
        """Robust deterministic statistic without partitioning a whole frame."""
        # Confidence is a gate, not a published image metric.  A regular sample
        # of at most ~4096 points is stable here and saves 5-7 ms at 678x288.
        sampled = values[::2, ::2][mask[::2, ::2]]
        if not sampled.size:
            return float(fallback)
        if sampled.size > 4096:
            sampled = sampled[::int(math.ceil(sampled.size / 4096.0))]
        # NumPy's generic percentile path performs dtype/axis/unique-index
        # bookkeeping that costs more than the sampled statistic itself here.
        # Reproduce its default linear percentile with one direct partition.
        position = (sampled.size - 1) * (float(q) * 0.01)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        partitioned = np.partition(sampled, (lower, upper))
        if lower == upper:
            return float(partitioned[lower])
        fraction = position - lower
        return float(partitioned[lower] +
                     (partitioned[upper] - partitioned[lower]) * fraction)

    @staticmethod
    def _advect_sparse_contour_alpha(
            source_alpha: np.ndarray, backward_flow: np.ndarray,
            contour_band: np.ndarray, local_confidence: np.ndarray):
        """Remap and validate only source-space contour support.

        The restored v5.2.1c warp consumes alpha but intentionally ignores the
        later experimental reliability channel.  Merely publishing a low B
        value therefore cannot remove a stale silhouette.  This function
        makes rejection effective while keeping its authority sparse: outside
        the old/current/swept contour support, network alpha is bit-exact and
        no full-matte inverse map is allocated.

        Within the band, uncertain foreground is feathered toward zero.  This
        withdraws the stale foreground-ownership claim; it does not replace
        depth or colour.  The historical depth/luma warp remains in charge at
        the conservatively eroded fringe.
        """
        alpha = np.asarray(source_alpha)
        backward = np.asarray(backward_flow, dtype=np.float32)
        band = np.asarray(contour_band)
        local = np.asarray(local_confidence, dtype=np.float32)
        if (alpha.ndim != 2 or alpha.dtype != np.uint8 or
                band.ndim != 2 or local.shape != band.shape or
                backward.shape != band.shape + (2,)):
            raise ValueError("invalid sparse contour guard inputs")

        h, w = alpha.shape
        th, tw = band.shape
        local = np.clip(local, 0.0, 1.0)
        safe_alpha = alpha.copy()
        reliability = np.full(alpha.shape, 255, dtype=np.uint8)

        # Work component-by-component in tracking space. Upsampling the band
        # and confidence over the complete 1528x640 matte still scanned a
        # million pixels to modify ~6%. A human silhouette normally produces
        # one or a few connected rings, so only their source-space rectangles
        # are resized and enumerated. Pathological noisy mattes fall back to
        # one full rectangle after 128 components to keep loop cost bounded.
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            band.astype(np.uint8), connectivity=8)
        if count <= 1:
            boxes = []
        elif count - 1 > 128:
            boxes = [(0, 0, tw, th)]
        else:
            boxes = [tuple(int(v) for v in stats[i, :4])
                     for i in range(1, count)]

        chunk_size = 30000
        for tx, ty, cw, ch in boxes:
            x0 = max(0, int(math.floor(tx * w / float(tw))))
            y0 = max(0, int(math.floor(ty * h / float(th))))
            x1 = min(w, int(math.ceil((tx + cw) * w / float(tw))))
            y1 = min(h, int(math.ceil((ty + ch) * h / float(th))))
            if x1 <= x0 or y1 <= y0:
                continue
            roi_size = (x1 - x0, y1 - y0)
            band_weight = cv2.resize(
                band[ty:ty + ch, tx:tx + cw].astype(np.float32),
                roi_size, interpolation=cv2.INTER_LINEAR)
            local_roi = cv2.resize(
                local[ty:ty + ch, tx:tx + cw], roi_size,
                interpolation=cv2.INTER_LINEAR)
            active = band_weight > 0.001
            ry, rx = np.nonzero(active)
            xx = rx + x0
            yy = ry + y0
            active_band = np.clip(band_weight[active], 0.0, 1.0)
            active_local = np.clip(local_roi[active], 0.0, 1.0)

            # Sample the inverse source-space field and alpha only at active
            # coordinates. OpenCV remap dimensions are signed-16-bit limited,
            # hence bounded 1xN chunks for long 4K silhouettes.
            for start in range(0, xx.size, chunk_size):
                stop = min(xx.size, start + chunk_size)
                xc = xx[start:stop]
                yc = yy[start:stop]
                bc = active_band[start:stop]
                lc = active_local[start:stop]
                track_x = ((xc.astype(np.float32) + 0.5) *
                           (tw / float(w)) - 0.5)
                track_y = ((yc.astype(np.float32) + 0.5) *
                           (th / float(h)) - 0.5)
                sampled_flow = cv2.remap(
                    backward, track_x[None, :], track_y[None, :],
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
                source_x = (xc.astype(np.float32) + sampled_flow[:, 0] *
                            (w / float(tw)))
                source_y = (yc.astype(np.float32) + sampled_flow[:, 1] *
                            (h / float(th)))
                transported = cv2.remap(
                    alpha, source_x[None, :], source_y[None, :],
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0)[0]

                # A broad smooth knee avoids turning confidence into a new
                # binary stereo edge. Strong evidence is exactly neutral.
                alpha_confidence = np.clip(
                    (lc - 0.34) / (0.70 - 0.34), 0.0, 1.0)
                alpha_confidence *= alpha_confidence * (
                    3.0 - 2.0 * alpha_confidence)
                alpha_gate = 1.0 - bc * (1.0 - alpha_confidence)
                safe_alpha[yc, xc] = np.clip(
                    transported.astype(np.float32) * alpha_gate + 0.5,
                    0.0, 255.0).astype(np.uint8)

                # Preserve the richer channel for enhanced/debug consumers.
                reliability[yc, xc] = np.clip(
                    (1.0 - bc * (1.0 - lc)) * 255.0 + 0.5,
                    0.0, 255.0).astype(np.uint8)
        sparse_pct = 100.0 * float(np.mean(band))
        reject_pct = (100.0 * float(np.mean(local[band] < 0.50))
                      if np.any(band) else 0.0)
        return (np.ascontiguousarray(safe_alpha),
                np.ascontiguousarray(reliability),
                reject_pct, sparse_pct)

    def _advect_with_luma(self, matte: MatteFrame, video_time_ms: float, *,
                          allow_promotion: bool = True):
        base_item = self._frame_near(float(matte.pts_ms))
        current_item = self._frame_near(float(video_time_ms))
        if base_item is None or current_item is None:
            self._reject_causes["no_luma_pair"] += 1
            self._last_dense_cause = "no_luma_pair"
            return False, matte
        base_pts, base = base_item
        current_pts, current = current_item
        if base.shape != current.shape:
            return False, matte
        age_ms = current_pts - base_pts
        if age_ms < -1.0 or age_ms > self._max_transport_ms:
            self._reject_causes["over_horizon"] += 1
            self._last_dense_cause = "over_horizon"
            return True, None
        if age_ms <= 1.0:
            self._last_dense_cause = ""
            return True, matte

        # The source pts belongs in the key: a chain hop retries the same
        # displayed pts from a DIFFERENT source matte position, and must not
        # be answered by the entry the failed long-range attempt just wrote.
        key = ("luma", matte.sequence, matte.generation,
               int(round(float(matte.pts_ms) * 1000.0)),
               int(round(current_pts * 1000.0)))
        if key == self._cache_key:
            return True, self._cache

        dis = self._ensure_dis()
        # Backward flow answers exactly the inverse-warp question required by
        # remap: for each current pixel, where was it in the matte frame?
        if self._lock_mode == "parallel":
            # The two fields are independent. Keep the current->base field on
            # the presentation thread and overlap the inverse field on one
            # persistent worker with its own DIS instance (OpenCV objects are
            # stateful). This preserves the historical flow arrays bit for bit.
            reverse_dis = self._ensure_reverse_dis()
            forward_future = self._flow_pool.submit(
                reverse_dis.calc, base, current, None)
            backward = dis.calc(current, base, None)
            forward = forward_future.result()
        else:
            backward = dis.calc(current, base, None)
        th, tw = current.shape
        # Broadcasting avoids allocating two full meshgrids on every frame.
        map_x = backward[..., 0] + np.arange(tw, dtype=np.float32)[None, :]
        map_y = backward[..., 1] + np.arange(th, dtype=np.float32)[:, None]
        inside = ((map_x >= 0.0) & (map_x <= tw - 1.0) &
                  (map_y >= 0.0) & (map_y <= th - 1.0))

        base_at_current = cv2.remap(
            base, map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        photo_error = cv2.absdiff(current, base_at_current).astype(
            np.float32) * (1.0 / 255.0)

        # Judge the registration primarily where it matters: in a narrow band
        # around the transported human silhouette.  A global term still catches
        # missed cuts and wholesale lighting/content changes.
        alpha_track = cv2.resize(matte.alpha, (tw, th),
                                 interpolation=cv2.INTER_LINEAR)
        warped_track = cv2.remap(
            alpha_track, map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        base_foreground = (alpha_track >= 48).astype(np.uint8)
        foreground = (warped_track >= 48).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        boundary = cv2.dilate(foreground, kernel) != cv2.erode(foreground, kernel)
        base_boundary = (cv2.dilate(base_foreground, kernel) !=
                         cv2.erode(base_foreground, kernel))
        valid_boundary = boundary & inside
        valid_global = inside
        photo_global = self._masked_percentile(
            photo_error, valid_global, 65.0, 1.0)
        photo_edge = self._masked_percentile(
            photo_error, valid_boundary, 75.0, photo_global)
        if self._lock_mode == "bidirectional":
            forward = dis.calc(base, current, None)
        forward_at_base = cv2.remap(
            forward, map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fb_error = np.hypot(
            backward[..., 0] + forward_at_base[..., 0],
            backward[..., 1] + forward_at_base[..., 1])
        fb_edge = self._masked_percentile(
            fb_error, valid_boundary, 75.0, 99.0)
        coverage = (float(np.mean(inside[boundary]))
                    if np.any(boundary) else 0.0)
        # Network latency makes a 300-420 ms source age normal on the measured
        # 4K path.  Decay from the measured delivery latency onward, then
        # enforce the hard horizon above: old masks need progressively stronger
        # image evidence, without being rejected — or silently demoted out of
        # the full reconstruction — merely because inference itself was
        # asynchronous on this content.
        grace_ms = self._age_grace_ms()
        self._last_grace_ms = grace_ms
        age_penalty = math.exp(
            -max(0.0, age_ms - grace_ms) / self.AGE_DECAY_MS)
        confidence = (coverage * age_penalty *
                      math.exp(-3.6 * photo_edge - 1.8 * photo_global -
                               0.42 * fb_edge))
        confidence = max(0.0, min(1.0, confidence))
        # Published decomposition.  The promotion threshold gates the PRODUCT,
        # so a score of 0.60 says nothing about which of four independent
        # factors spent the budget -- and the one that matters is the one worth
        # improving.  Lowering the threshold instead would be the p95 mistake
        # again: moving a bar because a number is inconvenient, without
        # knowing what the number measures.
        self._last_terms = {
            "coverage": coverage,
            "age": age_penalty,
            "photo_edge": photo_edge,
            "photo_global": photo_global,
            "fb_edge": fb_edge,
            "evidence": math.exp(-3.6 * photo_edge - 1.8 * photo_global -
                                 0.42 * fb_edge),
        }

        if confidence < self._min_confidence:
            if coverage <= 0.0:
                self._reject_causes["empty_boundary"] += 1
                self._last_dense_cause = "empty_boundary"
                self._note_epoch_outcome(True)
                if len(self._empty_fg_fraction) < 400:
                    self._empty_fg_fraction.append(float(foreground.mean()))
            else:
                self._reject_causes["weak_evidence"] += 1
                self._last_dense_cause = "weak_evidence"
                self._note_epoch_outcome(False)
            out = None
        else:
            # A scalar score can accept a globally sound registration while
            # hiding the precise failure that matters most for stereo: the
            # newly uncovered strip behind a moving silhouette has no optical-
            # flow correspondence. Preserve confidence locally in a narrow
            # contour band. Interior alpha remains trusted, while high FB or
            # photometric error makes a trailing ghost transparent to the GPU
            # ownership guards instead of protecting it as human geometry.
            local = inside.astype(np.float32)
            local *= np.exp(-0.72 * np.minimum(fb_error, 12.0))
            local *= np.exp(-5.2 * np.minimum(photo_error, 1.0))
            local = np.clip((local - 0.16) / 0.70, 0.0, 1.0)
            # The correction support is the union of the old contour, current
            # contour and their swept classification difference.  The XOR is
            # important: two thin rings alone would leave the middle of a
            # large leading/trailing strip unchanged.  A small dilation keeps
            # fractional hair/cloth alpha inside the sparse authority zone.
            motion = np.hypot(backward[..., 0], backward[..., 1])
            motion_edge = self._masked_percentile(
                motion, boundary, 90.0, 0.0)
            swept = base_foreground != foreground
            contour_seed = boundary | base_boundary | swept
            radius = 2 + min(3, int(math.ceil(motion_edge / 16.0)))
            band_kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
            contour_band = cv2.dilate(
                contour_seed.astype(np.uint8), band_kernel) != 0
            alpha, reliability, reject_pct, sparse_pct = (
                self._advect_sparse_contour_alpha(
                    matte.alpha, backward, contour_band, local))
            self._last_local_reject_pct = reject_pct
            self._last_sparse_pct = sparse_pct
            # The promotion decision is made HERE, where the evidence and the
            # age policy both live, and travels as a boolean.  Two independent
            # conditions rather than one product: the evidence must be strong,
            # AND the matte must not be expiring.  Folding the age into the
            # score alone made the second condition an arithmetic consequence
            # of the first, which is what put it on a float boundary.
            allow_contour = bool(
                allow_promotion and
                confidence >= self.CONTOUR_MIN_CONFIDENCE and
                age_ms < self._contour_age_limit_ms(grace_ms))
            self._last_allow_contour = allow_contour
            self._last_dense_cause = ""
            if allow_contour:
                self._contour_frames += 1
            else:
                self._guard_frames += 1
            self._note_epoch_outcome(False)
            out = replace(
                matte, alpha=alpha, pts_ms=float(current_pts),
                transport_revision=int(round(current_pts * 1000.0)),
                tracking_confidence=confidence,
                allow_contour=allow_contour,
                transport_kind="luma-contour-sparse",
                reliability=reliability)
        self._cache_key = key
        self._cache = out
        return True, out

    def _advect_chain(self, matte: MatteFrame,
                      video_time_ms: float) -> Optional[MatteFrame]:
        """Advance the last ACCEPTED transport by one displayed-frame hop.

        Only a long-gap REGISTRATION failure (weak_evidence) is rescued: an
        empty network matte says the subject left the frame and carrying an
        older silhouette over it would invent a human.  Every hop runs the
        full FB+photometric fail-closed check at a one-frame displacement --
        the regime where the same evidence passes on 94% of the frames the
        long gap loses (measured 2026-08-10, Oblivion 1080p, 13 fps worker).
        The hard horizon stays anchored on the ORIGIN network pts, and a
        chained matte is never promoted to the full alpha reconstruction.
        """
        source = self._chain
        if source is None or source.generation != matte.generation:
            return None
        # "" happens only on a poisoned-cache repaint of a weak_evidence
        # frame; every other dense rejection names its cause.
        if self._last_dense_cause not in ("weak_evidence", ""):
            return None
        origin_age = float(video_time_ms) - self._chain_origin_ms
        if not 0.0 <= origin_age <= self._max_transport_ms:
            self._chain = None
            return None
        handled, hop = self._advect_with_luma(
            source, video_time_ms, allow_promotion=False)
        if not handled or hop is None:
            return None
        if hop is not source:
            hop = replace(hop, transport_kind="luma-contour-chain")
            self._chain = hop
            self._chained_frames += 1
        return hop

    def advect(self, matte: Optional[MatteFrame],
               video_time_ms: float) -> Optional[MatteFrame]:
        """Return a matte registered to this PTS, or fail closed.

        A stale matte is not an approximation of the current background.  If
        neither luma flow nor codec hints can prove its registration, remove it
        from the renderer instead of leaking the old silhouette into T+N.
        """
        if matte is None:
            return None
        # Lightweight test/compatibility services may expose an opaque marker.
        # The production protocol always returns MatteFrame.
        if not isinstance(matte, MatteFrame):
            return matte
        try:
            self._last_age_ms = float(video_time_ms) - float(matte.pts_ms)
            if matte.generation != self._epoch_generation:
                self._epoch_generation = matte.generation
                self._epoch_started_ms = float(video_time_ms)
            self._epoch_since_ms = (
                float(video_time_ms) - self._epoch_started_ms
                if self._epoch_started_ms is not None else -1.0)
            self._note_arrival(matte, video_time_ms)
            self._last_error = ""
            if self._dense_enabled:
                started = time.perf_counter()
                handled, dense = self._advect_with_luma(matte, video_time_ms)
                if handled:
                    if dense is None:
                        dense = self._advect_chain(matte, video_time_ms)
                    else:
                        # Any direct lock (fresh or transported) re-anchors
                        # the chain at its own network observation.
                        self._chain = dense
                        self._chain_origin_ms = float(matte.pts_ms)
                    self._last_lock_ms = (
                        time.perf_counter() - started) * 1000.0
                    if dense is None:
                        self._last_kind = "rejected"
                        self._last_confidence = 0.0
                        self._last_local_reject_pct = 100.0
                        self._last_sparse_pct = 0.0
                        self._last_error = "unreliable contour registration"
                        self._last_allow_contour = False
                        self._rejected += 1
                    elif dense is matte:
                        self._last_kind = "fresh"
                        self._last_confidence = 1.0
                        self._last_local_reject_pct = 0.0
                        self._last_sparse_pct = 0.0
                        self._last_allow_contour = dense.allow_contour
                    else:
                        self._last_kind = dense.transport_kind
                        self._last_confidence = dense.tracking_confidence
                        self._last_allow_contour = dense.allow_contour
                    return dense
            p = float(video_time_ms)
            steps = [s for s in self._steps
                     if matte.pts_ms + 1.0 < s[0] <= p + 21.0]
            if not steps:
                if -40.0 <= self._last_age_ms <= self.FRESH_WITHOUT_TRANSPORT_MS:
                    self._last_kind = "fresh-untransported"
                    self._last_confidence = 1.0
                    self._last_local_reject_pct = 0.0
                    self._last_sparse_pct = 0.0
                    self._last_allow_contour = matte.allow_contour
                    return matte
                self._last_kind = "rejected"
                self._last_confidence = 0.0
                self._last_local_reject_pct = 100.0
                self._last_sparse_pct = 0.0
                self._last_error = "no current-frame transport evidence"
                self._reject_causes["no_mv_evidence"] += 1
                self._last_allow_contour = False
                self._rejected += 1
                return None
            key = (matte.sequence, matte.generation,
                   round(float(steps[-1][0]), 1))
            if key == self._cache_key and self._cache is not None:
                return self._cache
            h, w = matte.alpha.shape[:2]
            sw, sh = steps[-1][3], steps[-1][4]
            fx = steps[0][1].copy()
            fy = steps[0][2].copy()
            for s in steps[1:]:
                fx += s[1]
                fy += s[2]
            fx_m = cv2.resize(fx * (w / float(max(1, sw))), (w, h),
                              interpolation=cv2.INTER_LINEAR)
            fy_m = cv2.resize(fy * (h / float(max(1, sh))), (w, h),
                              interpolation=cv2.INTER_LINEAR)
            mag95 = float(np.percentile(np.hypot(fx_m, fy_m), 95))
            if mag95 < 0.7:
                out = matte          # statique : l'original est déjà juste
            else:
                xx, yy = np.meshgrid(np.arange(w, dtype=np.float32),
                                     np.arange(h, dtype=np.float32))
                adv = cv2.remap(matte.alpha, xx - fx_m, yy - fy_m,
                                interpolation=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
                projected_pts = float(steps[-1][0])
                out = replace(
                    matte, alpha=adv, pts_ms=projected_pts,
                    transport_revision=int(round(projected_pts * 1000.0)),
                    tracking_confidence=0.50,
                    # Codec MVs are not dense optical flow and carry no
                    # current-frame photometric proof: useful for ownership,
                    # never authoritative enough to rewrite a contour.
                    allow_contour=False,
                    transport_kind="codec-mv-fallback")
            self._cache_key = key
            self._cache = out
            self._last_kind = (getattr(out, 'transport_kind', 'static')
                               if out is not None else 'rejected')
            self._last_confidence = float(
                getattr(out, 'tracking_confidence', 0.0))
            self._last_allow_contour = bool(
                getattr(out, 'allow_contour', False))
            self._last_sparse_pct = 0.0
            return out
        except Exception as exc:
            self._last_kind = "rejected"
            self._last_confidence = 0.0
            self._last_local_reject_pct = 100.0
            self._last_sparse_pct = 0.0
            self._last_error = f"transport exception: {exc}"
            self._reject_causes["exception"] += 1
            self._last_allow_contour = False
            self._rejected += 1
            return None


def _to_u8_plane(plane: np.ndarray,
                 sample_peak: Optional[int] = None) -> np.ndarray:
    return _plane_to_u8(plane, sample_peak)


def yuv420_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray,
                  max_short_side: int = 720,
                  sample_peak: Optional[int] = None) -> np.ndarray:
    """Convert planar limited-range BT.709 YUV420 to a capped RGB frame."""
    peak = sample_peak if sample_peak is not None else _sample_peak(y)
    y8, u8, v8 = (_to_u8_plane(p, peak) for p in (y, u, v))
    height, width = y8.shape
    if height < 2 or width < 2:
        raise ValueError("invalid luma dimensions")

    out_w, out_h = _matte_dimensions(width, height, max_short_side)
    scale = min(out_w / float(width), out_h / float(height))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    yy = cv2.resize(y8, (out_w, out_h), interpolation=interp).astype(np.float32)
    uu = cv2.resize(u8, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    vv = cv2.resize(v8, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    c = np.maximum(0.0, yy - 16.0) * 1.164383
    d = uu - 128.0
    e = vv - 128.0
    rgb = np.empty((out_h, out_w, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(c + 1.792741 * e, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(c - 0.213249 * d - 0.532909 * e, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(c + 2.112402 * d, 0, 255).astype(np.uint8)
    return rgb


def _matte_dimensions(width: int, height: int,
                      max_short_side: int) -> tuple[int, int]:
    scale = min(1.0, float(max_short_side) / float(min(height, width)))
    out_w = max(16, int(round(width * scale / 2.0)) * 2)
    out_h = max(16, int(round(height * scale / 2.0)) * 2)
    return out_w, out_h


class _YuvSlot:
    """Single writer, single reader. Only the worker's reply permits reuse.

    Windows closes the mapping when both processes release their handles.
    Keep its lifetime local to one pump, even across asynchronous restarts.
    """

    def __init__(self):
        self.block = None

    def store(self, planes, size):
        from multiprocessing.shared_memory import SharedMemory
        if self.block is None or self.block.size < size:
            self.close()
            self.block = SharedMemory(create=True, size=size)
        offset = 0
        for plane in planes:
            end = offset + plane.nbytes
            self.block.buf[offset:end] = memoryview(plane).cast("B")
            offset = end
        return self.block.name

    def close(self):
        if self.block is not None:
            self.block.close()
            self.block.unlink()
            self.block = None


class MatAnyone2Service:
    """Latest-only asynchronous client for ``synth3d_matanyone2_worker.py``."""

    def __init__(self, runtime: MatAnyone2Runtime, *, target_fps: float = 5.0,
                 short_side: int = 640, max_pts_delta_ms: float = 650.0,
                 warmup: int = 3, fps_pinned: bool = False,
                 short_side_pinned: bool = False):
        self.runtime = runtime
        # Procédural (04/08) : la cadence suit le MÉDIA ; la définition le suit
        # jusqu'au plafond temporel mesuré (configure_media, appelé au pont par
        # frame). Un épinglage explicite par env reste intouchable.
        self.target_fps = max(1.0, min(60.0, float(target_fps)))
        self.short_side = max(256, min(2160, int(short_side)))
        self._fps_pinned = bool(fps_pinned)
        self._short_side_pinned = bool(short_side_pinned)
        # Matting needs accurate contours more than native raster resolution.
        # Reality gate (07/08): on RTX 4090 and real 1920x808 content, compiled
        # 512p preserves 99.32% binary IoU against 640p while reducing the
        # steady CUDA wall time. The native distance field and current-frame
        # contour lock restore full-resolution placement. Explicit
        # SHORT_SIDE/AUTO_CAP envs remain exact opt-outs.
        try:
            auto_cap = int(os.environ.get("SYLC_MATANYONE2_AUTO_CAP", "512"))
        except ValueError:
            auto_cap = 512
        self.auto_cap = max(256, min(2160, auto_cap))
        if not self._short_side_pinned:
            self.short_side = min(self.short_side, self.auto_cap)
        transport = os.environ.get(
            "SYLC_MATANYONE2_TRANSPORT", "yuv420")
        transport = transport.strip().lower()
        self.transport = transport if transport in (
            "yuv420-capped", "yuv420", "rgb8", "jpeg") \
            else "yuv420"
        self.max_pts_delta_ms = max(100.0, float(max_pts_delta_ms))
        self.warmup = max(0, min(10, int(warmup)))

        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._write_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._pump_thread: Optional[threading.Thread] = None
        self._pending = None
        self._controls = []
        self._worker_busy = False
        self._shared_yuv = False
        self._latest: Optional[MatteFrame] = None
        # The HEVC scout can offer T+3 while the contour bridge is still on
        # T+1. Retain completed observations only, never a queue of inputs.
        self._recent = collections.deque(maxlen=6)
        self._ahead_pts = -math.inf
        self._generation = 1
        self._sequence = 0
        self._last_submit_pts = -math.inf
        self._next_submit_pts = -math.inf
        self._last_sample_peak = 0
        self._stopping = False
        self._state = "off"
        self._error = ""
        self._submitted = 0
        self._dropped = 0
        self._outputs = 0
        self._started_at = 0.0
        self._output_times = collections.deque(maxlen=128)
        self._last_inference_ms = 0.0
        self._last_prep_ms = 0.0
        self._last_decode_ms = 0.0
        self._last_upload_ms = 0.0
        self._last_model_ms = 0.0
        self._last_readback_ms = 0.0
        self._last_input_shape = (0, 0)

    @property
    def running(self) -> bool:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return False
            # 09/08: poll() alone reported a wedged service as healthy. A
            # framing error (a C-level printf from CUDA/cuDNN landing on fd 1
            # is enough) kills both protocol threads while the worker process
            # lives on, and every control queued afterwards is read by
            # nobody. Dead threads must answer "not running" so the host
            # rebuilds the service instead of feeding the corpse.
            reader, pump = self._reader_thread, self._pump_thread
            return (reader is not None and pump is not None
                    and reader.is_alive() and pump.is_alive())

    def start(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            self._stopping = False
            self._state = "loading"
            self._error = ""
            # 09/08: start() can now follow an asynchronous stop() whose
            # teardown ladder is still in flight, or a wedged run that died
            # holding the gate. The transport state belongs to the previous
            # process; the generation bump makes the fresh worker adopt the
            # host's current generation (its own counter restarts at 1) and
            # invalidates any result still in flight from the old one.
            self._worker_busy = False
            self._shared_yuv = False
            self._controls = []
            self._output_times.clear()
            self._reset_locked("worker start")
        command = [
            str(self.runtime.python), "-u", str(self.runtime.worker),
            "--checkpoint", str(self.runtime.checkpoint),
            "--seed-checkpoint", str(self.runtime.seed_checkpoint),
            # Épinglé : le worker reçoit exactement la consigne. Procédural :
            # le plafond mesuré (512 par défaut, cf. AUTO_CAP ci-dessus)
            # s'applique à l'hôte ET au modèle. Une source plus petite reste
            # traitée à sa définition ; l'env SHORT_SIDE permet toujours le
            # plein format expérimental.
            "--short-side", str(self.short_side if self._short_side_pinned
                                else self.auto_cap),
            "--warmup", str(self.warmup),
        ]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["TORCH_HOME"] = str(self.runtime.model_root / "torch-cache")
        startupinfo = None
        creationflags = 0
        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, env=env,
                startupinfo=startupinfo, creationflags=creationflags)
        except Exception as exc:
            with self._lock:
                self._state, self._error = "error", str(exc)
            log.exception("[MATANYONE2] worker start failed")
            return False
        # 09/08: every thread is bound to ITS process by argument, never to
        # self._proc read at some later instant -- a restart while the old
        # teardown is still in flight must not let an old thread cross into
        # the new run (same discipline as the generation tags on results).
        pump = threading.Thread(target=self._pump, args=(proc,),
                                name="MatAnyone2-submit", daemon=True)
        reader = threading.Thread(target=self._read_stdout, args=(proc,),
                                  name="MatAnyone2-result", daemon=True)
        with self._lock:
            self._proc = proc
            self._started_at = time.monotonic()
            self._pump_thread = pump
            self._reader_thread = reader
        pump.start()
        reader.start()
        threading.Thread(target=self._read_stderr, args=(proc,),
                         name="MatAnyone2-log", daemon=True).start()
        threading.Thread(target=self._watch_process, args=(proc,),
                         name="MatAnyone2-watch", daemon=True).start()
        return True

    # submit_yuv(..., borrow=True) is understood (see there).
    accepts_borrowed_planes = True

    @property
    def supports_early_yuv(self):
        return self._shared_yuv and not self._fps_pinned and self.transport == "yuv420"

    def offer_ahead(self, planes, pts_ms: float, generation: int) -> bool:
        """Speculative HEVC submission. Never copy decoder buffers or wait here."""
        if not planes or len(planes) != 3 or not all(map(_is_private_plane, planes)):
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if (generation != self._generation or not self.supports_early_yuv
                    or self._last_submit_pts == -math.inf
                    or not math.isfinite(pts_ms) or pts_ms <= self._last_submit_pts):
                return False
            if not self.submit_yuv(planes, pts_ms, borrow=True):
                return False
            self._ahead_pts = pts_ms
            return True
        finally:
            self._lock.release()

    @property
    def generation(self):
        return self._generation

    def submit_yuv(self, planes, pts_ms: float,
                   sample_peak: Optional[int] = None, *,
                   borrow: bool = False) -> bool:
        """Offer a frame to the matting worker (latest-only, never blocks).

        The planes are copied: the caller's buffers may be recycled as soon as
        this returns. ``borrow=True`` is the caller's statement that they are
        NOT -- that these arrays are private to the frame and never written
        again (the HEVC source copies every plane out of the decoder). Planes
        that NumPy itself allocated are then kept by reference until the pump
        serialises them, which is the only time they are read. Measured
        2026-12-04 at UHD 10-bit: the copy was 18 MB and 6 to 9 ms for every
        displayed frame, on the thread that prepares the matte, and about four
        frames in five were replaced before the worker took them.
        """
        if not self.running or not planes or len(planes) != 3:
            return False
        pts = float(pts_ms)
        schedule_pts = pts if math.isfinite(pts) and pts >= 0 else time.monotonic() * 1000.0
        with self._wake:
            # The normal bridge still handles every frame and every cut. It
            # must not rewind the worker for an already offered observation.
            if (self._last_submit_pts == self._ahead_pts and
                    self._ahead_pts - 250.0 <= schedule_pts <= self._ahead_pts):
                return False
            if schedule_pts < self._last_submit_pts - 100.0:
                # Defensive local reset if a caller forgot the explicit seek hook.
                self._reset_locked("backward PTS")
            if not self._submission_due_locked(schedule_pts):
                return False
            try:
                source = tuple(np.asarray(p) for p in planes)
                if self.transport == "yuv420-capped":
                    y, u, v = source
                    out_w, out_h = _matte_dimensions(
                        y.shape[1], y.shape[0], self.short_side)
                    if (out_w, out_h) != (y.shape[1], y.shape[0]):
                        y = cv2.resize(y, (out_w, out_h),
                                       interpolation=cv2.INTER_AREA)
                        u = cv2.resize(u, (out_w // 2, out_h // 2),
                                       interpolation=cv2.INTER_AREA)
                        v = cv2.resize(v, (out_w // 2, out_h // 2),
                                       interpolation=cv2.INTER_AREA)
                        # cv2 owns the three new allocations after the decoder
                        # returns, so no redundant copy is required.
                        copied = tuple(np.ascontiguousarray(p)
                                       for p in (y, u, v))
                    elif borrow and all(_is_private_plane(p)
                                        for p in (y, u, v)):
                        copied = (y, u, v)
                    else:
                        copied = tuple(np.ascontiguousarray(p).copy()
                                       for p in (y, u, v))
                elif borrow and all(_is_private_plane(p) for p in source):
                    copied = source
                else:
                    copied = tuple(np.ascontiguousarray(p).copy()
                                   for p in source)
                peak = (int(sample_peak) if sample_peak is not None
                        else _sample_peak(copied[0]))
            except Exception as exc:
                self._error = f"plane copy: {exc}"
                return False
            if self._pending is not None:
                self._dropped += 1
            self._pending = (self._generation, pts, copied, peak)
            self._last_submit_pts = schedule_pts
            self._last_sample_peak = peak
            self._submitted += 1
            self._wake.notify()
        return True

    def _submission_due_locked(self, schedule_pts: float) -> bool:
        """Fractional media-PTS scheduler without integer-frame aliasing.

        Comparing every candidate only with the last accepted frame turns a
        requested 12 fps on 23.976 fps content into one frame out of three
        (~8 fps). A carried deadline alternates frame gaps and preserves the
        requested average without ever blocking playback.
        """
        interval = 1000.0 / self.target_fps
        if not math.isfinite(self._next_submit_pts):
            self._next_submit_pts = schedule_pts + interval
            return True
        # Millisecond timestamps for 24000/1001 alternate between 41 and
        # 42 ms. Two rounded timestamps can differ from their ideal spacing
        # by up to 1 ms. Use the same tolerance for acceptance and catch-up
        # so one slightly early frame cannot skip the next deadline.
        due = schedule_pts + 1.0
        if due < self._next_submit_pts:
            return False
        missed = max(0, int(math.floor(
            (due - self._next_submit_pts) / interval)))
        self._next_submit_pts += (missed + 1) * interval
        return True

    def latest_for_pts(self, pts_ms: float) -> Optional[MatteFrame]:
        with self._lock:
            if self._ahead_pts != -math.inf:
                # Never apply a future result, even when a frame is shorter
                # than the historical 40 ms timestamp tolerance.
                return next((frame for frame in reversed(self._recent)
                             if frame.generation == self._generation
                             and 0.0 <= pts_ms - frame.pts_ms <= self.max_pts_delta_ms), None)
            item = self._latest
            generation = self._generation
        if item is None or item.generation != generation:
            return None
        return item if item.matches(float(pts_ms), self.max_pts_delta_ms) else None

    def configure_media(self, fps=None, short_side=None) -> None:
        """Asservit la cadence et la définition plafonnée au média LU.
        Appelé au pont par frame (donc AVANT la première soumission) ; les
        valeurs épinglées par env sont intouchables ; un changement de
        géométrie après des soumissions reseede la mémoire temporelle du
        worker (reset de génération)."""
        with self._wake:
            if fps is not None and not self._fps_pinned:
                try:
                    f = max(1.0, min(60.0, float(fps)))
                    # This method is called once per frame, and re-anchoring
                    # costs the scheduler its phase: _submission_due_locked
                    # takes the "not finite" branch and admits the frame
                    # unconditionally, so a deadline reset on every call
                    # disables rate limiting entirely rather than merely
                    # perturbing it. The threshold must therefore sit above any
                    # jitter a caller can plausibly hand us -- a rate derived
                    # from integer-millisecond PTS deltas swings ~0.6 fps at
                    # 24 fps -- while still catching a genuine 24 -> 25 -> 30
                    # cadence change, which never moves by less than 1 fps.
                    if abs(f - self.target_fps) > 0.5:
                        log.info("[MATANYONE2] cadence asservie au média: "
                                 "%.2f fps", f)
                        self.target_fps = f
                        # Re-anchor the fractional deadline at the next frame;
                        # keeping an old-period phase would create a transient
                        # burst or hole after a media-rate discovery.
                        self._next_submit_pts = -math.inf
                except (TypeError, ValueError):
                    pass
            if short_side is not None and not self._short_side_pinned:
                try:
                    source_side = max(256, min(2160, int(short_side)))
                    s = min(source_side, self.auto_cap)
                    if s != self.short_side:
                        log.info("[MATANYONE2] definition asservie au media: "
                                 "short-side=%d", s)
                        self.short_side = s
                        if self._submitted > 0:
                            self._reset_locked("media geometry change")
                            self._wake.notify()
                except (TypeError, ValueError):
                    pass

    def reset(self, reason: str = "host reset") -> None:
        with self._wake:
            self._reset_locked(reason)
            self._wake.notify()

    def _reset_locked(self, reason: str) -> None:
        self._generation += 1
        self._latest = None
        self._recent.clear()
        self._ahead_pts = -math.inf
        self._pending = None
        self._last_submit_pts = -math.inf
        self._next_submit_pts = -math.inf
        self._last_sample_peak = 0
        generation = self._generation
        log.info("[MATANYONE2] reset generation=%d reason=%s", generation, reason)
        # Control writes are performed by the pump thread too. A CUDA worker
        # that is temporarily not reading stdin must never block the GUI/seek
        # thread on a full pipe.
        self._controls.append(
            {"kind": "reset", "generation": generation, "reason": reason})

    def stop(self, timeout: float = 0.0) -> None:
        with self._wake:
            self._stopping = True
            proc = self._proc
            # Detach immediately: `running` must answer False and a
            # subsequent start() must find a clean slot while the ladder
            # below is still escalating.
            self._proc = None
            self._pending = None
            self._latest = None
            self._recent.clear()
            self._state = "off"
            self._wake.notify_all()
        if proc is None:
            return
        # 09/08: this used to run the terminate/wait/kill ladder on the
        # caller's thread -- the GUI thread on every file load, 2D->3D off
        # and native-path loss. Tearing down a live CUDA process routinely
        # exceeds the 50 ms first wait on Windows, so the realistic cost was
        # the full ~0.55 s ladder, synchronously. The ladder now runs on a
        # daemon thread; `timeout` keeps its meaning as the patience granted
        # before escalation, with a floor high enough for the worker's clean
        # shutdown path to actually win now that nobody is waiting on it.
        threading.Thread(target=self._shutdown_process,
                         args=(proc, max(0.5, float(timeout))),
                         name="MatAnyone2-stop", daemon=True).start()

    def _shutdown_process(self, proc, grace: float) -> None:
        # 09/08: the worker has implemented {"kind": "shutdown"} (clean CUDA
        # context release) since its first version, but the old ladder went
        # straight to terminate(), leaving that path dead code. Send it
        # first -- unless the pump holds the write lock: a worker that
        # stopped reading stdin mid-payload leaves the pump blocked in
        # write() with the pipe full, and a second blocking write here would
        # wedge this ladder before it ever reached terminate().
        graceful = False
        if self._write_lock.acquire(blocking=False):
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b'{"kind":"shutdown"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
                    graceful = True
            except Exception:
                pass
            finally:
                self._write_lock.release()
        if graceful:
            try:
                proc.wait(timeout=grace)
                return
            except Exception:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=0.5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except Exception:
                pass

    def status(self) -> dict:
        with self._lock:
            latest_pts = (float(self._latest.pts_ms)
                          if self._latest is not None else -1.0)
            return {
                "state": self._state,
                "error": self._error,
                "submitted": self._submitted,
                "dropped": self._dropped,
                "outputs": self._outputs,
                "fps": self._output_rate(),
                "target_fps": self.target_fps,
                "inference_ms": self._last_inference_ms,
                "prep_ms": self._last_prep_ms,
                "decode_ms": self._last_decode_ms,
                "upload_ms": self._last_upload_ms,
                "model_ms": self._last_model_ms,
                "readback_ms": self._last_readback_ms,
                "input_width": self._last_input_shape[1],
                "input_height": self._last_input_shape[0],
                "short_side": self.short_side,
                "auto_cap": self.auto_cap,
                "transport": self.transport,
                "shared_yuv": self._shared_yuv,
                "sample_peak": self._last_sample_peak,
                "latest_pts_ms": latest_pts,
                "pending": self._pending is not None,
                "generation": self._generation,
            }

    def _output_rate(self):
        # Average actual arrivals, not their instantaneous reciprocals.
        # A short interval following a slow one must not inflate the rate.
        times = self._output_times
        if len(times) < 2:
            return 0.0
        return (len(times) - 1) / max(1e-3, times[-1] - times[0])

    def _pump(self, proc) -> None:
        slot = _YuvSlot()
        try:
            self._pump_frames(proc, slot)
        finally:
            slot.close()

    def _pump_frames(self, proc, slot) -> None:
        while True:
            with self._wake:
                while ((self._worker_busy or
                        (not self._controls and self._pending is None)) and
                       not self._stopping):
                    self._wake.wait(timeout=0.5)
                    if self._proc is not proc or proc.poll() is not None:
                        return
                if self._stopping or self._proc is not proc:
                    return
                if self._state not in ("ready", "running", "degraded"):
                    # In particular, do not queue a reset behind model loading:
                    # the worker's initial "ready" is not an acknowledgement
                    # for a control it has not read yet.
                    self._wake.wait(timeout=0.1)
                    continue
                if self._controls:
                    control = self._controls.pop(0)
                    generation = pts = planes = sample_peak = None
                else:
                    control = None
                    generation, pts, planes, sample_peak = self._pending
                    self._pending = None
                # One unacknowledged message at most.  Without this gate a
                # second encoded frame sits invisibly in the OS pipe while
                # CUDA works and is stale before inference even begins.
                self._worker_busy = True
            try:
                started = time.perf_counter()
                if control is not None:
                    self._send_header(control, proc=proc)
                    continue
                if self.transport in ("yuv420", "yuv420-capped"):
                    y, u, v = (np.ascontiguousarray(np.asarray(p))
                               for p in planes)
                    if (y.ndim != 2 or u.shape != (y.shape[0] // 2,
                                                   y.shape[1] // 2)
                            or v.shape != u.shape or u.dtype != y.dtype
                            or v.dtype != y.dtype
                            or y.dtype not in (np.uint8, np.uint16)):
                        raise ValueError("invalid planar YUV420 frame")
                    out_w, out_h = _matte_dimensions(
                        y.shape[1], y.shape[0], self.short_side)
                    encoding = "yuv420p16" if y.dtype == np.uint16 \
                        else "yuv420p8"
                    size = y.nbytes + u.nbytes + v.nbytes
                    frame_header = {
                        "kind": "frame", "generation": generation,
                        "pts_ms": pts, "width": out_w, "height": out_h,
                        "source_width": int(y.shape[1]),
                        "source_height": int(y.shape[0]),
                        "encoding": encoding, "size": size,
                        "sample_peak": int(sample_peak),
                    }
                    payload = None
                    if self._shared_yuv:
                        try:
                            frame_header["yuv_slot"] = slot.store((y, u, v), size)
                            payload = b""
                        except (ImportError, OSError, ValueError, MemoryError) as exc:
                            self._shared_yuv = False
                            log.warning("[MATANYONE2] using pipe for YUV: %s", exc)
                    if payload is None:
                        payload = b"".join(memoryview(p).cast("B") for p in (y, u, v))
                    input_shape = (out_h, out_w)
                else:
                    rgb = yuv420_to_rgb(
                        *planes, max_short_side=self.short_side,
                        sample_peak=sample_peak)
                    input_shape = tuple(rgb.shape[:2])
                    frame_header = {
                        "kind": "frame", "generation": generation,
                        "pts_ms": pts, "width": int(rgb.shape[1]),
                        "height": int(rgb.shape[0]),
                        "encoding": self.transport,
                    }
                if self.transport == "jpeg":
                    ok, encoded = cv2.imencode(
                        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        raise RuntimeError("JPEG encoder refused frame")
                    payload = encoded.tobytes()
                elif self.transport == "rgb8":
                    payload = rgb.tobytes(order="C")
                if "yuv_slot" not in frame_header:
                    frame_header["size"] = len(payload)
                self._send_header(frame_header, payload, proc=proc)
                with self._lock:
                    self._last_prep_ms = (time.perf_counter() - started) * 1000.0
                    self._last_input_shape = input_shape
            except Exception as exc:
                with self._wake:
                    if self._proc is not proc:
                        # A later run owns the shared state; a failed write
                        # to a process being torn down must not stomp it.
                        return
                    self._worker_busy = False
                    self._error = f"submit: {exc}"
                    self._wake.notify()
                log.warning("[MATANYONE2] frame submission failed: %s", exc)

    def _send_header(self, header: dict, payload: bytes = b"", *,
                     proc=None, tolerate_failure: bool = False) -> None:
        if proc is None:
            proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            if tolerate_failure:
                return
            raise BrokenPipeError("MatAnyone 2 worker is not running")
        data = (json.dumps(header, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                proc.stdin.write(data)
                if payload:
                    proc.stdin.write(payload)
                proc.stdin.flush()
        except (BrokenPipeError, OSError):
            if not tolerate_failure:
                raise

    @staticmethod
    def _read_exact(stream, size: int) -> bytearray:
        # readinto one buffer per matte: on the worker's unbuffered pipe
        # (bufsize=0) read(remaining) allocated what was left of the matte for
        # every 64 KiB chunk -- ~32 MB of garbage per 1080p matte.
        buf = bytearray(size)
        view = memoryview(buf)
        got = 0
        try:
            while got < size:
                k = stream.readinto(view[got:])
                if not k:
                    raise EOFError("worker closed in payload")
                got += k
        finally:
            view.release()
        return buf              # a fresh buffer per matte: the caller keeps it as it is

    def _read_stdout(self, proc) -> None:
        if proc is None or proc.stdout is None:
            return
        try:
            while not self._stopping and self._proc is proc:
                line = proc.stdout.readline()
                if not line:
                    return
                message = json.loads(line.decode("utf-8"))
                kind = message.get("kind")
                if kind == "status":
                    with self._wake:
                        if self._proc is not proc:
                            return
                        if "shared_yuv" in message:
                            self._shared_yuv = (os.name == "nt" and bool(message["shared_yuv"])
                                                and os.environ.get("SYLC_MATANYONE2_SHM", "1") != "0")
                        self._state = str(message.get("state", self._state))
                        self._error = str(message.get("error", ""))
                        if self._state in ("ready", "error"):
                            self._worker_busy = False
                        self._wake.notify()
                    continue
                if kind == "error":
                    with self._wake:
                        if self._proc is not proc:
                            return
                        if message.get("slot_failed"):
                            self._shared_yuv = False
                        self._worker_busy = False
                        self._state = "degraded"
                        self._error = str(message.get("error", "worker error"))
                        self._wake.notify()
                    log.warning("[MATANYONE2] %s", self._error)
                    continue
                if kind != "matte":
                    continue
                width, height = int(message["width"]), int(message["height"])
                size = int(message["size"])
                if width <= 0 or height <= 0 or size != width * height:
                    raise ValueError("invalid matte payload dimensions")
                payload = self._read_exact(proc.stdout, size)
                alpha = np.frombuffer(payload, dtype=np.uint8).reshape(height, width)
                generation = int(message["generation"])
                with self._wake:
                    if self._proc is not proc:
                        return
                    self._worker_busy = False
                    self._wake.notify()
                    if generation != self._generation:
                        continue
                    self._sequence += 1
                    self._last_inference_ms = float(message.get("inference_ms", 0.0))
                    self._last_decode_ms = float(message.get("decode_ms", 0.0))
                    self._last_upload_ms = float(message.get("upload_ms", 0.0))
                    self._last_model_ms = float(message.get("model_ms", 0.0))
                    self._last_readback_ms = float(message.get("readback_ms", 0.0))
                    self._latest = MatteFrame(
                        self._sequence, generation, float(message["pts_ms"]), alpha,
                        self._last_inference_ms, bool(message.get("seeded", False)),
                        bool(message.get("scene_cut", False)),
                        self._last_decode_ms, self._last_upload_ms,
                        self._last_model_ms, self._last_readback_ms)
                    self._recent.append(self._latest)
                    self._outputs += 1
                    now = time.monotonic()
                    times = self._output_times
                    times.append(now)
                    while len(times) > 2 and times[1] <= now - 2.0:
                        times.popleft()
                    self._state = "running"
                    self._error = ""
        except Exception as exc:
            if not self._stopping and self._proc is proc:
                with self._lock:
                    self._state, self._error = "error", f"protocol: {exc}"
                log.exception("[MATANYONE2] result protocol failed")
        finally:
            # 09/08: a framing error between a "matte" header and its payload
            # used to exit this thread with _worker_busy still True. The pump
            # then waited forever, reset() controls piled up unread, and only
            # an app restart recovered. Whatever ends this thread, the gate
            # it owns must not outlive it -- but only for OUR run: after an
            # asynchronous stop()/restart the state belongs to a newer
            # process.
            with self._wake:
                if self._proc is proc:
                    self._worker_busy = False
                    self._wake.notify_all()

    def _read_stderr(self, proc) -> None:
        if proc is None or proc.stderr is None:
            return
        while not self._stopping:
            line = proc.stderr.readline()
            if not line:
                return
            log.info("[worker] %s", line.decode("utf-8", "replace").rstrip())

    def _watch_process(self, proc) -> None:
        if proc is None:
            return
        code = proc.wait()
        if self._proc is not proc:
            # Detached by stop(); a later run may own the state by now.
            return
        if not self._stopping and code != 0:
            with self._lock:
                self._state = "error"
                if not self._error:
                    self._error = f"worker exited with code {code}"
            log.error("[MATANYONE2] worker exited with code %d", code)
