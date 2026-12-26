# -*- coding: utf-8 -*-
"""Thread de decode HEVC — separe du pipeline MVC (NAL-oriented). Boucle
read_frame -> split stereo -> frameYUVReady(left, right): MEME contrat de signal
que MVCDecoderThread, tout l'aval du player (framepack, sous-titres, V60) est
inchange. Pacing par pts sur horloge monotone re-ancrable (seek/pause), avec
correction douce optionnelle via clock_offset_provider (horloge audio mpv).

Mode 'mvhevc' (MV-HEVC 2 vues, spec §5) : boucle sur read_view_pair() au lieu
de read_frame()+split -- la source assigne deja les vues left/right par
view_id (aucun split geometrique a faire ici), le pacing PTS/EOF/seek/stop
en aval reste identique (factorise dans _read_next_pair)."""
import collections
import os
import threading
import time
import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


def _pct(sorted_vals, q):
    """p-quantile of an already-sorted list (nearest-rank). 0.0 on empty."""
    if not sorted_vals:
        return 0.0
    idx = int(q * (len(sorted_vals) - 1) + 0.5)
    if idx >= len(sorted_vals):
        idx = len(sorted_vals) - 1
    return sorted_vals[idx]


def split_packed_stereo(planes, mode):
    """Split zero-copy d'une frame packee (miroir de
    SyLC_3D_Player._split_packed_stereo, dtype-agnostique: uint8 ET uint16)."""
    y, u, v = planes
    if mode == 'sbs':
        wy, wc = y.shape[1] // 2, u.shape[1] // 2
        return ((y[:, :wy], u[:, :wc], v[:, :wc]),
                (y[:, wy:wy * 2], u[:, wc:wc * 2], v[:, wc:wc * 2]))
    hy, hc = y.shape[0] // 2, u.shape[0] // 2
    return ((y[:hy], u[:hc], v[:hc]),
            (y[hy:hy * 2], u[hc:hc * 2], v[hc:hc * 2]))


def _late_drop_threshold_ms(last_interval_s):
    """Lateness on the audio clock beyond which a frame is not presented."""
    frame_ms = max(1.0, last_interval_s * 1000.0)
    return max(45.0, min(100.0, frame_ms * 1.25))


PAUSE_EXACT_ENV = 'SYLC_PAUSE_EXACT'
_PAUSE_GUARDS_MS = (0.0, 1000.0, 3000.0, 10000.0, 15000.0)


def pause_exact_allowed(environ=None):
    """Exact pause (lot 5); SYLC_PAUSE_EXACT=0 gives back the old pause."""
    env = os.environ if environ is None else environ
    return str(env.get(PAUSE_EXACT_ENV, '1')).strip() != '0'


class HevcDecodeThread(QThread):
    frameYUVReady = Signal(object, object)
    # Exact per-frame PTS for content-temporal consumers. The legacy two-arg
    # signal remains available to callers that only need pixels.
    frameYUVTimedReady = Signal(object, object, object)  # (left, right, pts_ms)
    endOfStream = Signal()
    decodeFailed = Signal(str)
    # PGS streaming — MEME contrat de signaux que MVCDecoderThread, pour que le
    # player branche l'aval (SubtitleManager.on_pgs_data, combo pistes) a
    # l'identique. Les blocs sont collectes par la source au fil du demux (donc
    # legerement en avance sur l'horloge) — aucune extraction de fichier.
    pgsDataReady = Signal(bytes, float)          # (segments bruts, pts en s)
    subtitleTracksDetected = Signal(list)        # [{trackNumber, codecId, isPGS, ...}]
    # Position of the frame just emitted, in SECONDS, throttled to ~4 Hz.
    # This is the UI timeline's only live position source for files where the
    # mpv shell has nothing to play (no audio track): frameYUVReady carries no
    # pts, and mpv's time-pos stays dead for such media.
    positionChanged = Signal(float)
    # A hard-cut boundary is emitted BEFORE the matching frame is paced and
    # queued for presentation. The player's two queued slots therefore record
    # the shot identity in every renderer before T0 can be drawn.
    lookaheadCutReady = Signal(float)             # absolute media PTS, ms

    def __init__(self, parent=None):
        super().__init__(parent)
        self._src = None
        self._mode = None            # 'sbs' | 'tab' | None (2D -> L duplique)
        self._inverted = False
        self._stop = False
        self._paused = False
        self._seek_req = None        # ms | None
        self.clock_offset_provider = None   # callable -> ms de l'horloge maitre
        # The standalone thread keeps its historical free-running defaults.  The
        # player opts into the stricter audio-master contract in configure().
        self._require_master_clock = False
        self._bounded_delivery = False
        self._presentation_pending = False
        self._av_sync_offset_ms = 0.0
        # How much earlier than its sound a picture is emitted, for an output that places
        # it itself (shutter glasses). Apart from the viewer's trim: never saved.
        self._output_lead_ms = 0.0
        self._sync_drop_count = 0
        self._backpressure_drop_count = 0
        # --- pump census -------------------------------------------------
        # A freeze here is silent by construction: the look-ahead tap sits
        # BEFORE every drop, so the scout keeps reporting full cadence while
        # not one frame reaches a window.  These count each stage a decoded
        # frame can die at, and _pending_since dates the outstanding delivery
        # token -- the one-slot credit returned by presentation_consumed().
        # A token outstanding for seconds is not back-pressure, it is a lost
        # acknowledgement, and every later frame is dropped for good.
        self._pump_decoded = 0
        self._pump_cancelled = 0        # seek/stop/pause landed during pacing
        self._pump_emitted = 0
        self._pump_acked = 0
        self._pending_since = None      # perf_counter when the token was taken
        self._pending_max_s = 0.0
        self._token_expired = 0
        self._pump_log_at = 0.0
        self._pump_stuck_seen = False
        self._lookahead_scout = None
        self._lookahead_enabled = False
        # pts (ms) of the last frame handed to presentation, written on this
        # thread before the emit (same name and contract as MVCDecoderThread);
        # None after a seek. Read by the scout's publication-lead instrument.
        self.last_emitted_pts_ms = None
        # 2D->3D matte preparation (sylc.synth3d_matte_prep), installed by the
        # player. Both are called on THIS thread and never block:
        #   matte_cut_hook(cut_pts_ms)      a boundary, before its frame;
        #   matte_prefeed(left_planes, pts) a frame entering its pacing wait.
        # The matte of a frame is then computed while the frame waits for its
        # presentation time, instead of in the interface's frame slot.
        self.matte_cut_hook = None
        self.matte_prefeed = None
        self.matte_observe_ahead = None
        self.matte_depth_lead = None
        # Public media cadence contract consumed by asynchronous 2D->3D
        # auxiliaries. It is refined from consecutive decoded PTS in run().
        self.target_frame_time = 1.0 / 24.0

    def configure(self, source, mode, half, inverted, swap_eyes=False,
                  start_paused=False, require_master_clock=False,
                  bounded_delivery=False, av_sync_offset_s=0.0):
        # `half` n'affecte pas le split (les moities sont ce qu'elles sont);
        # l'upscale half-res = magnification du sampler du renderer.
        self._src, self._mode = source, mode
        # A standalone LavfHevcSource returns container timestamps. Sequence
        # readers already return movie time. All player consumers use movie time.
        self._source_origin_ms = float(getattr(source, 'timeline_origin_ms', 0.0) or 0.0)
        self._inverted = bool(inverted) ^ bool(swap_eyes)
        self._paused = bool(start_paused)
        self._require_master_clock = bool(require_master_clock)
        self._bounded_delivery = bool(bounded_delivery)
        self._presentation_pending = False
        self._av_sync_offset_ms = max(-1000.0, min(
            2000.0, float(av_sync_offset_s) * 1000.0))
        self._sync_drop_count = 0
        self._backpressure_drop_count = 0
        self._pump_decoded = 0
        self._pump_cancelled = 0
        self._pump_emitted = 0
        self._pump_acked = 0
        self._pending_since = None
        self._pending_max_s = 0.0
        self._token_expired = 0
        self._pump_stuck_seen = False

    def set_mode(self, mode):
        """Live stereo-mode switch from the UI combo ('sbs' | 'tab' | None). A plain
        attribute store is GIL-atomic and consumed by run() on the NEXT frame — the loop
        reads self._mode once per iteration, so no lock is needed and no decoder restart.

        'mvhevc' is excluded from live switching (spec §5): the two decoded views ARE
        the stereo pair (no geometric split to toggle), and the SBS/TAB combo in mvhevc
        source files instead re-targets the RENDERER's presentation, not this source-side
        mode. So: (a) while currently in mvhevc, any incoming request is a no-op (single
        log); (b) switching INTO mvhevc live is refused too -- it is only entered via
        configure() (fresh source re-open with view_ids set), never as a live toggle."""
        if mode == 'mvhevc' and self._mode != 'mvhevc':
            logger.info("[HEVC] set_mode refuse: mvhevc n'est activable que via configure()")
            return
        if self._mode == 'mvhevc':
            logger.info("[HEVC] set_mode ignore en mvhevc (la presentation se regle au renderer)")
            return
        self._mode = mode

    # ---- exact pause (export-range lot 5) ----------------------------------
    # In pause a seek shows exactly the picture asked for, and the picture can
    # be stepped forward / back. The requests are read ONLY in the pause branch
    # of run(): playback never executes this code. SYLC_PAUSE_EXACT=0 gives
    # back the old pause (a seek in pause repositions without a picture).
    _pause_show = None          # ('at', ms) | ('step', n): the pending request
    _pause_armed = False        # a pause gesture of the user (not a seek's own pause)
    _pause_serving = False      # a request taken by run(), not served yet
    _PAUSE_LOCK = threading.Lock()

    def arm_pause_exact(self):
        """The user is working in pause: seeks and steps show their picture.
        The seek queue pauses the decoder around every seek made while
        playing; without this those keep the old code (lot 5 review)."""
        self._pause_armed = True

    def seek_to(self, ms):
        if self._paused and self._pause_armed and pause_exact_allowed():
            with self._PAUSE_LOCK:
                self._pause_show = ('at', float(ms))
            return
        self._seek_req = float(ms)

    def step_frame(self, direction):
        """In pause: show the next (+n) or the previous (-n) picture; steps
        asked for before the last one was served add up."""
        if not pause_exact_allowed() or not direction:
            return
        self._pause_armed = True
        d = 1 if direction > 0 else -1
        with self._PAUSE_LOCK:
            cur = self._pause_show
            n = cur[1] + d if (cur is not None and cur[0] == 'step') else d
            self._pause_show = ('step', n)

    def _take_pause_request(self, serve=False):
        with self._PAUSE_LOCK:
            req, self._pause_show = self._pause_show, None
            if serve:
                self._pause_serving = req is not None
        return req

    def _pause_served(self):
        with self._PAUSE_LOCK:
            self._pause_serving = False

    def pause_busy(self):
        """Whether a picture asked for in pause is still on its way: asked and
        not taken, or taken and not shown (range bar, 2026-12-09)."""
        with self._PAUSE_LOCK:
            return self._pause_show is not None or self._pause_serving

    def set_paused(self, paused):
        if not paused:
            req = self._take_pause_request()
            if req is not None and req[0] == 'at':
                self._seek_req = req[1]         # asked for in pause, not served yet
            self._pause_armed = False
        self._paused = bool(paused)

    def set_master_clock_required(self, required):
        """Switch between audio-master and PTS/wall-clock pacing.

        This is used when mpv discovers that a nominally audio-backed session is
        actually video-only.  It is intentionally a single atomic attribute
        store: the decode loop samples it once per iteration.
        """
        self._require_master_clock = bool(required)

    def adjust_av_offset(self, delta_s):
        """Adjust the HEVC video trim (positive means delay video)."""
        self._av_sync_offset_ms = max(-1000.0, min(
            2000.0, self._av_sync_offset_ms + float(delta_s) * 1000.0))
        return self._av_sync_offset_ms / 1000.0

    def set_output_lead(self, seconds):
        """Emit every picture `seconds` before its sound is heard (0: with it)."""
        self._output_lead_ms = max(0.0, min(250.0, float(seconds) * 1000.0))

    def heard_in_ms(self, pts_ms):
        """In how many ms the sound of the picture at `pts_ms` is heard, the viewer's trim
        included; None while there is no sound to go by."""
        if self._paused:
            return None
        master_ms = self._master_clock_ms()
        if master_ms is None:
            return None
        return float(pts_ms) + self._av_sync_offset_ms - master_ms

    def _pause_frame_ms(self):
        return float(getattr(self, '_pause_frame_est_ms', 0.0) or 1000.0 / 24.0)

    def _pause_land(self, req, prefetched, ingest):
        """Serve one pause request: decode to the picture asked for and show
        it alone, with its own timestamp. Returns its pts, or None when nothing
        was shown (first picture and 'back', end of stream and 'next')."""
        kind, target = req
        shown = self.last_emitted_pts_ms
        frame = self._pause_frame_ms()
        tol = 0.4 * frame
        if kind == 'step' and target > 0:
            out = None
            for _ in range(int(target)):        # n pictures on, only the last shown
                if self._stop or not self._paused:
                    return None
                if prefetched:
                    nxt = prefetched.popleft()
                else:
                    nxt = self._read_next_pair()
                    if nxt is None:
                        break
                    nxt = ingest(nxt)
                if out is not None and nxt[2] > out[2]:
                    self._pause_frame_est_ms = nxt[2] - out[2]
                elif shown is not None and nxt[2] > shown:
                    self._pause_frame_est_ms = nxt[2] - shown
                out = nxt
            if out is None or self._stop or not self._paused:
                return None                     # end of the stream: nothing new
            self._emit_paused(out)
            return out[2]
        if kind == 'step':
            if shown is None or shown <= tol:
                return None                     # already on the first picture
            target = max(0.0, shown - (-int(target)) * frame)
        kind = 'at'
        limit = target + tol                    # at the picture asked for
        for guard in _PAUSE_GUARDS_MS:
            if self._stop or not self._paused:
                return None
            at = max(0.0, target - guard)
            if not self._src.seek(at):
                return None
            prefetched.clear()
            if self._stop or not self._paused:
                return None
            first = self._read_next_pair()
            if first is None:
                if at > 0.0 and guard != _PAUSE_GUARDS_MS[-1]:
                    continue                    # past the last picture: further back
                return None
            first = ingest(first)
            if first[2] > limit and at > 0.0 and guard != _PAUSE_GUARDS_MS[-1]:
                continue                        # landed after it: further back
            keep, cur, prev_pts = None, first, None
            while cur is not None:
                pending = self._pause_show
                if self._stop or not self._paused or (pending and pending[0] == 'at'):
                    return None
                if prev_pts is not None and cur[2] > prev_pts:
                    self._pause_frame_est_ms = cur[2] - prev_pts
                prev_pts = cur[2]
                if cur[2] <= limit:
                    keep = cur
                else:
                    prefetched.appendleft(cur)  # the next picture, for later
                    break
                nxt = self._read_next_pair()
                cur = ingest(nxt) if nxt is not None else None
            if self._stop or not self._paused:
                return None
            if keep is None:
                keep = prefetched.popleft() if prefetched else first
            self._emit_paused(keep)
            return keep[2]
        return None

    def _emit_paused(self, out):
        left, right, pts_ms = out
        if self._bounded_delivery:
            self._presentation_pending = True
            self._pending_since = time.perf_counter()
        self.last_emitted_pts_ms = float(pts_ms)
        self.frameYUVReady.emit(left, right)
        self.frameYUVTimedReady.emit(left, right, float(pts_ms))
        if pts_ms >= 0:
            self.positionChanged.emit(pts_ms / 1000.0)     # the picture's own time

    def presentation_consumed(self):
        """Acknowledge the sole queued GUI presentation.

        With bounded delivery enabled the decoder never queues a second UHD
        frame while the GUI still owns the first one.  It continues decoding on
        the media timeline and simply discards obsolete presentations.
        """
        held = self._pending_since
        if held is not None:
            self._pending_max_s = max(self._pending_max_s,
                                      time.perf_counter() - held)
        self._pending_since = None
        self._pump_acked += 1
        self._presentation_pending = False

    def set_lookahead_enabled(self, enabled):
        """Arm the cut/storm scout lazily, mirroring MVCDecoderThread.

        Lavf/avcodec returns decoded HEVC frames in presentation order, so this
        path needs no B-frame reorder delay. Keeping the same scout object lets
        the 100 ms GUI pump retain its advisory/diagnostic contract while the
        direct cut signal closes the first-post-cut-frame race.  `run()` keeps
        one decoded frame prefetched while this is enabled: the shape filter
        can therefore inspect T0+1 and emit the boundary dated at T0 before
        T0 itself enters the presentation path.  When the player has installed
        `matte_prefeed` (2D->3D matte prepared on its own thread) the lead is
        two decoded frames, so that T is handed to that stage a full frame
        period before its presentation. With depth lead, inference may start
        earlier. Contour registration stays on the same presentation schedule.
        """
        enabled = bool(enabled)
        if enabled and self._lookahead_scout is None:
            try:
                from sylc.lookahead_scout import LookAheadScout
                self._lookahead_scout = LookAheadScout(reorder_depth=0)
            except Exception:
                logger.exception("[HEVC-LOOKAHEAD] scout unavailable")
                enabled = False
        self._lookahead_enabled = enabled

    def lookahead_scout(self):
        return self._lookahead_scout if self._lookahead_enabled else None

    def _tap_lookahead(self, left, pts_ms):
        """Observe a decoded frame and publish a newly found cut before T0."""
        if not self._lookahead_enabled or pts_ms is None or pts_ms < 0.0:
            return
        scout = self._lookahead_scout
        if scout is None or not left:
            return
        try:
            before = scout.cuts_published
            scout.push(left[0], float(pts_ms))
            # The shape discriminator confirms a cut one frame AFTER it (spike,
            # then return-to-calm), so the publish fires during the push of
            # T0 + 1 while the event stays DATED at T0. Emit the scout-dated
            # pts, never this push's pts: the advisory pump reports the same
            # dated identity and the boundary consumer dedups within 0.5 ms —
            # one cut, one matte epoch change. Emit only the transition, not
            # every later hold-window observation.
            if scout.cuts_published != before:
                cut_pts_ms = float(scout.last_published_cut_pts_ms)
                note_lead = getattr(scout, 'note_publication_lead', None)
                if note_lead is not None:
                    note_lead(getattr(self, 'last_emitted_pts_ms', None))
                # Direct, before the queued signal: the matte of T0 is prepared
                # on its own thread within this same loop iteration, sooner
                # than the interface thread can deliver the boundary.
                cut_hook = getattr(self, 'matte_cut_hook', None)
                if cut_hook is not None:
                    try:
                        cut_hook(cut_pts_ms)
                    except Exception:
                        logger.exception("[HEVC-LOOKAHEAD] matte cut hook "
                                         "failed; disabled")
                        self.matte_cut_hook = None
                self.lookaheadCutReady.emit(cut_pts_ms)
        except Exception:
            logger.exception("[HEVC-LOOKAHEAD] scout push failed")
            self._lookahead_enabled = False

    def _prefeed_matte(self, left, pts_ms, last_interval_s=1.0 / 24.0):
        """Hand a frame about to be presented to the matte preparation stage.

        True when the stage was given the frame.
        """
        prefeed = getattr(self, 'matte_prefeed', None)
        if prefeed is None or pts_ms is None or pts_ms < 0.0 or not left:
            return False
        # Same staleness rule as the emission below: a frame decoded before a
        # seek, a stop or a pause is not going to be presented.
        if self._seek_req is not None or self._stop or self._paused:
            return False
        # Nor is a frame already late beyond the drop threshold: it can only be
        # later still when run() takes that decision, after the next decode.
        # (While the player catches up, this keeps the stage for the frames
        # that will be shown.)
        master_ms = self._master_clock_ms()
        if (master_ms is not None
                and float(pts_ms) + self._av_sync_offset_ms - self._output_lead_ms - master_ms
                < -_late_drop_threshold_ms(last_interval_s)):
            return False
        try:
            prefeed(left, float(pts_ms))
        except Exception:
            logger.exception("[HEVC] matte prefeed failed; disabled")
            self.matte_prefeed = None
            return False
        return True

    def sync_stats(self):
        held = self._pending_since
        return {
            'sync_drops': int(self._sync_drop_count),
            'backpressure_drops': int(self._backpressure_drop_count),
            'presentation_pending': bool(self._presentation_pending),
            'decoded': int(self._pump_decoded),
            'cancelled': int(self._pump_cancelled),
            'emitted': int(self._pump_emitted),
            'acked': int(self._pump_acked),
            # Age of the OUTSTANDING delivery token. Back-pressure holds it for
            # at most a frame; anything in seconds means the acknowledgement
            # never came back and every later frame is being dropped for good.
            'pending_ms': (0.0 if held is None
                           else (time.perf_counter() - held) * 1000.0),
            'pending_max_ms': self._pending_max_s * 1000.0,
            'token_expired': int(self._token_expired),
        }

    # Bounded delivery is a single credit with no way back when an
    # acknowledgement is lost.  Measured 2026-08-09 on No Time To Die: one
    # emission out of 361 never came back, and every one of the 576 frames
    # decoded over the following 26 s was dropped in back-pressure while decode,
    # audio and the look-ahead tap all ran at full cadence.
    #
    # The margin is thinner than the first measurement suggested, and that is
    # worth knowing before anyone lowers this. The freeze run peaked at 276 ms
    # of healthy hold; a later 4K Scope run on the same machine (3840x1608,
    # TensorRT, 1859 sent and 1859 acknowledged, zero expiries) peaked at
    # 557 ms. So 1.0 s sits 1.8x above the worst legitimate delay observed, not
    # the comfortable multiple 276 ms implied. Still unambiguous against 26 s,
    # and a spurious reclaim costs one extra frame in flight rather than
    # anything visible -- but a title that legitimately crosses 1 s will say so
    # through `expired=`, which is exactly why that counter is in the census.
    TOKEN_EXPIRY_S = 1.0
    # The census alarm now guards the guard: a token still held at twice the
    # expiry means the expiry never ran, which is the only remaining way for
    # the picture to stop with a silent log.
    STUCK_ALARM_S = 2.0 * TOKEN_EXPIRY_S

    def _expire_stale_token(self):
        """Reclaim a delivery token whose acknowledgement was lost.

        Returns True when a token was reclaimed, i.e. this frame may be sent.

        This is not a workaround dressed as a fix: the loss it recovers from is
        counted and logged every single time, so the underlying defect stays as
        visible as it was without it -- while the picture keeps moving.

        Known and accepted: a very late acknowledgement can arrive after an
        expiry and free the FRESHER token, putting at most one extra frame in
        flight.  That is the behaviour bounded delivery replaced, for one frame,
        against a permanent freeze.
        """
        held = self._pending_since
        if held is None or (time.perf_counter() - held) < self.TOKEN_EXPIRY_S:
            return False
        self._token_expired += 1
        logger.warning(
            "[PUMP] jeton de presentation expire apres %.1f s sans "
            "acquittement (%d fois) : livraison relancee. "
            "presentation_consumed() n'est pas revenu pour cette image.",
            time.perf_counter() - held, self._token_expired)
        self._presentation_pending = False
        self._pending_since = None
        return True

    def _pump_census(self):
        """One compact line naming where decoded frames are dying.

        Quiet in health (every 30 s), immediate once a delivery token has
        outlived its expiry -- which, since the expiry exists, means the expiry
        itself did not run.  That is the one state left where the picture stops
        and nothing in the log says so.
        """
        now = time.perf_counter()
        held = self._pending_since
        stuck_s = 0.0 if held is None else now - held
        stuck = stuck_s >= self.STUCK_ALARM_S
        if not stuck:
            self._pump_stuck_seen = False
        # The ONSET of a block is reported at once. Deferring it to the window
        # would hide it for up to five seconds whenever the previous line
        # happened to be printed while everything was still healthy -- which is
        # precisely the case every time a freeze begins.
        first = stuck and not self._pump_stuck_seen
        if not first and now - self._pump_log_at < (5.0 if stuck else 30.0):
            return
        self._pump_stuck_seen = stuck
        self._pump_log_at = now
        # Strictly key=value, like the [2D3D] line: freeze_triage.py reads both
        # and a freeze is only ever diagnosed by comparing them.
        logger.info(
            "[PUMP] decoded=%d emitted=%d acked=%d sync_drop=%d cancel=%d "
            "backpressure=%d token=%s held_ms=%.0f held_max_ms=%.0f "
            "expired=%d",
            self._pump_decoded, self._pump_emitted, self._pump_acked,
            self._sync_drop_count, self._pump_cancelled,
            self._backpressure_drop_count,
            "held" if self._presentation_pending else "free",
            stuck_s * 1000.0, self._pending_max_s * 1000.0,
            self._token_expired)
        if stuck:
            logger.warning(
                "[PUMP] jeton de presentation retenu %.1f s alors que "
                "l'expiration est fixee a %.1f s : elle n'a pas joue. "
                "Toutes les images decodees partent en backpressure.",
                stuck_s, self.TOKEN_EXPIRY_S)

    def _master_clock_ms(self):
        provider = self.clock_offset_provider
        if provider is None:
            return None
        try:
            value = provider()
            if value is None:
                return None
            value = float(value)
            if value < 0.0 or value != value:  # negative / NaN
                return None
            return value
        except Exception:
            return None

    def request_stop(self):
        self._stop = True

    def set_subtitle_track(self, track_number):
        """Route la selection de piste PGS vers la source (0/None desactive).
        Store d'attribut cote source, GIL-atomique — meme patron que set_mode."""
        src = self._src
        if src is not None and hasattr(src, 'set_subtitle_track'):
            src.set_subtitle_track(track_number)

    def _poll_subtitles(self):
        """Draine la file PGS de la source et emet pgsDataReady par bloc.
        Appele depuis la boucle de decode, apres chaque lecture (les blocs sont
        collectes au READ, contrat identique a mvc_decoder._poll_subtitles)."""
        src = self._src
        if src is None or not hasattr(src, 'has_subtitle_data'):
            return
        while src.has_subtitle_data():
            ok, block = src.read_subtitle_block()
            if not ok or block is None:
                break
            movie_ms = float(block['timestampMs']) - self._source_origin_ms
            self.pgsDataReady.emit(bytes(block['data']), movie_ms / 1000.0)

    def _read_next_pair(self):
        """Lit la prochaine paire (left, right, pts_ms) selon le mode courant, ou None
        en EOF propre / streak d'erreurs (self._src.failed discrimine les deux, inchange
        -- le tri est fait par l'appelant exactement comme avant). Point d'unification
        mvhevc/legacy pour que le pacing/emit dans run() reste single-path (requirement
        MV-3 #1): seule la LECTURE differe, tout l'aval (pacing pts, EOF/decodeFailed,
        seek staleness, stop) est identique quel que soit le mode.

        mode == 'mvhevc': read_view_pair() -- deja apparie par pts et assigne left/right
        par view_id COTE SOURCE (spec §4/§5); AUCUN split ici. self._inverted reste
        applicable en swap optionnel par-dessus (meme convention que le split empaquete).

        sinon (sbs/tab/2D): read_frame() + split_packed_stereo, comportement inchange."""
        if self._mode == 'mvhevc':
            out = self._src.read_view_pair()
            if out is None:
                return None
            left, right, pts_ms = out
            if self._inverted:
                left, right = right, left
        else:
            out = self._src.read_frame()
            if out is None:
                return None
            planes, pts_ms = out
            if self._mode in ('sbs', 'tab'):
                left, right = split_packed_stereo(planes, self._mode)
                if self._inverted:
                    left, right = right, left
            else:
                left = right = planes
        if pts_ms >= 0 and self._source_origin_ms:
            pts_ms = max(0.0, pts_ms - self._source_origin_ms)
        return left, right, pts_ms

    def run(self):
        # Pistes PGS connues des l'open de la source : publiees au demarrage du
        # thread (miroir de la detection MVC), le player remplit le combo.
        try:
            src = self._src
            if src is not None and hasattr(src, 'get_subtitle_tracks'):
                tracks = src.get_subtitle_tracks()
                if tracks:
                    self.subtitleTracksDetected.emit(tracks)
        except Exception as e:
            logger.warning(f"[HEVC] detection pistes sous-titres echouee: {e}")
        anchor_wall = None           # perf_counter a l'ancre
        anchor_pts = 0.0             # pts (ms) a l'ancre
        last_interval_s = 1.0 / 24.0     # repli quand une frame n'a pas de pts
        last_pts_ms = None
        nopts_count = 0
        last_pos_emit_ms = None      # throttle de positionChanged (~4 Hz)
        # --- [HEVC-METER] instrumentation (SYLC_HEVC_DIAG=1, silent otherwise) ---
        _diag = os.environ.get("SYLC_HEVC_DIAG") == "1"
        _m_emit = []             # emit-to-emit intervals (ms) over the 5 s window
        _m_last_emit = None
        _m_reanchor = 0          # re-anchor count in window (should be RARE)
        _m_late = 0              # frames pacing found already overdue (delay<0) in window
        _m_win = time.perf_counter()
        # master-clock (mpv audio time-pos) cadence probe
        _m_master_prev = None    # last DISTINCT master value seen (ms)
        _m_master_changes = 0    # how many times the cache actually changed in window
        _m_master_lo = None
        _m_master_hi = None
        # HEVC receive_frame is in presentation order, but the cut filter needs
        # one following frame to distinguish a hard cut from a flash.  Without
        # an explicit decoded lead, T0 was already emitted before the T0+1
        # confirmation arrived: live analysis then painted the previous shot's
        # Geometry over the first frame of the new shot.  Keep exactly one
        # ingested pair ahead whenever the scout is active.  This adds no media
        # delay -- decoding T0+1 happens while T0 is waiting for its authored
        # presentation time -- and preserves the flash discriminator.
        # With the 2D->3D matte prepared on its own thread (matte_prefeed, see
        # sylc.synth3d_matte_prep) the lead is TWO pairs: T+1 is then already
        # tapped when T's turn comes, so T is handed to the stage at once and
        # its matte is computed during the whole frame period T waits -- T+2
        # is decoded meanwhile. With one pair the stage only got what was left
        # of the period after decoding T+1; measured 2026-12-04 at UHD, that
        # was less than the bridge takes and the frame slot still waited for
        # the result two frames out of three.
        # Since 2026-12-04 (matte stutter) T+1 is handed in as well, as soon as
        # T+2 is tapped: nearly two frame periods ahead of its presentation.
        # Measured at UHD, the bridge of a frame whose matte is really applied
        # takes 39 ms on average and 51 ms at p95 -- a whole 41.7 ms period.
        # With one period of lead, any frame over it made the frame slot wait,
        # the decoder dropped the next frame, and that frame had already been
        # handed in: two bridges per frame shown, a lock at half cadence for
        # as long as the matte was applied. SYLC_SYNTH3D_MATTE_PACING=0
        # restores the one-period lead.
        matte_two_ahead = os.environ.get(
            'SYLC_SYNTH3D_MATTE_PACING', '1') != '0'
        # PTS of the newest frame the stage accepted: a frame is handed once.
        matte_handed_pts = None
        prefetched = collections.deque()
        source_exhausted = False
        source_failed = False

        def prefetch_one():
            nonlocal source_exhausted, source_failed
            ahead = self._read_next_pair()
            if ahead is None:
                source_exhausted = True
                source_failed = bool(getattr(self._src, 'failed', False))
            else:
                prefetched.append(ingest_decoded(ahead))

        def ingest_decoded(decoded):
            self._pump_decoded += 1
            # Once per decoded frame, whatever stage that frame later dies at.
            self._pump_census()
            self._tap_lookahead(decoded[0], decoded[2])
            try:
                self._poll_subtitles()
            except Exception as exc:
                logger.warning(f"[HEVC] poll sous-titres en echec: {exc}")
            return decoded

        while not self._stop:
            try:
                # M2: handle a pending seek INSIDE the try so a native seek that raises
                # lands in decodeFailed below (→ mpv fallback) instead of silently killing
                # the thread. Seeks are still processed before the pause gate, so a seek
                # requested while paused re-anchors immediately (semantics unchanged).
                if self._seek_req is not None:
                    target, self._seek_req = self._seek_req, None
                    if not self._src.seek(target):
                        logger.warning(f"[HEVC] seek({target}) refuse")
                    anchor_wall, anchor_pts = None, target
                    last_pts_ms = None
                    prefetched.clear()
                    matte_handed_pts = None
                    self.last_emitted_pts_ms = None
                    source_exhausted = False
                    source_failed = False
                    if self._lookahead_scout is not None:
                        self._lookahead_scout.reset()
                if self._paused:
                    # Re-anchor at resume: pacing is wall-anchored (due =
                    # anchor_wall + pts), so an untouched anchor turns the
                    # whole pause into a debt of past-due frames — on resume
                    # the video bursts at decode speed until it has caught up
                    # exactly the paused duration, landing that far ahead of
                    # the audio. Dropping the anchor makes the first resumed
                    # frame re-anchor at the current wall time instead.
                    anchor_wall = None
                    req = self._take_pause_request(serve=True) if self._pause_armed else None
                    try:
                        landed = (self._pause_land(req, prefetched, ingest_decoded)
                                  if req is not None and pause_exact_allowed() else None)
                    finally:
                        self._pause_served()
                    if landed is not None:
                        anchor_pts, last_pts_ms = landed, None
                        matte_handed_pts = None
                        source_exhausted = source_failed = False
                        if self._lookahead_scout is not None:
                            self._lookahead_scout.reset()
                    time.sleep(0.01)
                    continue
                # Audio-backed HEVC must not consume even one frame before mpv
                # has published a usable master clock.  This is the startup
                # barrier that prevents video from running ahead while TrueHD
                # initializes.  Video-only files leave this requirement off.
                if self._require_master_clock and self._master_clock_ms() is None:
                    anchor_wall = None
                    time.sleep(0.005)
                    continue
                if prefetched:
                    out = prefetched.popleft()
                elif source_exhausted:
                    if source_failed:
                        self.decodeFailed.emit("streak d'erreurs decode")
                    else:
                        self.endOfStream.emit()
                    return
                else:
                    out = self._read_next_pair()
                    if out is None:
                        if getattr(self._src, 'failed', False):
                            self.decodeFailed.emit("streak d'erreurs decode")
                        else:
                            self.endOfStream.emit()
                        return
                    out = ingest_decoded(out)
                left, right, pts_ms = out
                # Decode and tap T+1 before T is paced/emitted. Signal ordering
                # on this thread is then boundary(T) followed by frame(T), so
                # the PlayerWindow's two queued connections preserve the same
                # order on the GUI thread.  A confirmed flash produces no
                # boundary and therefore no false depth reset.
                matte_handed = False
                depth_lead = 0
                if self._lookahead_enabled:
                    if not prefetched and not source_exhausted:
                        prefetch_one()
                    if getattr(self, 'matte_prefeed', None) is not None:
                        # T+1 is tapped (or will never come): a cut AT this
                        # frame is known. Hand it in BEFORE decoding further --
                        # the bridge and the next decode then overlap. (It
                        # normally was handed in one frame ago, see below.)
                        if (matte_handed_pts is None or pts_ms is None
                                or pts_ms > matte_handed_pts):
                            if self._prefeed_matte(left, pts_ms, last_interval_s):
                                matte_handed_pts = pts_ms
                        matte_handed = True
                        if len(prefetched) < 2 and not source_exhausted:
                            prefetch_one()
                        if matte_two_ahead and prefetched and (
                                len(prefetched) >= 2 or source_exhausted):
                            # T+2 is tapped (or will never come): a cut AT T+1
                            # is known too. Its bridge starts now, while T is
                            # still waiting for its own presentation.
                            ahead_left, _ahead_right, ahead_pts = prefetched[0]
                            if (ahead_pts is not None and ahead_pts >= 0
                                    and (matte_handed_pts is None
                                         or ahead_pts > matte_handed_pts)):
                                if self._prefeed_matte(ahead_left, ahead_pts,
                                                       last_interval_s):
                                    matte_handed_pts = ahead_pts
                    depth_lead = getattr(self, 'synth3d_lead_frames', 0)
                    if (matte_two_ahead and self.matte_depth_lead is not None
                            and self.matte_prefeed is not None and self.matte_cut_hook is not None
                            and self.matte_observe_ahead is not None):
                        depth_lead = self.matte_depth_lead(depth_lead)
                    # The scout confirms T0 on T0+1. Decode that one extra
                    # picture so the dated cut reaches the renderer before
                    # it offers T0 for depth, even with a busy mailbox.
                    # Neither the inference lead nor the emitted PTS changes.
                    scout_horizon = depth_lead + 1 if depth_lead else 0
                    while len(prefetched) < scout_horizon and not source_exhausted:
                        prefetch_one()
                    # Only use frames already decoded for depth. T+4 confirms
                    # the shot at T+3. The ordinary T+1 contour job stays in
                    # presentation order, with no extra decode or pacing wait.
                    observe = getattr(self, 'matte_observe_ahead', None)
                    if (observe is not None and self.matte_cut_hook is not None
                            and self.matte_prefeed is not None and matte_two_ahead
                            and len(prefetched) >= 4
                            and not self._stop and not self._paused and self._seek_req is None):
                        future, _, stamp = prefetched[2]
                        if stamp is not None and stamp >= 0:
                            try:
                                observe(future, float(stamp))
                            except Exception:
                                logger.exception("[HEVC] early matte disabled")
                                self.matte_observe_ahead = None
                if pts_ms >= 0:
                    now = time.perf_counter()
                    if anchor_wall is None:
                        anchor_wall, anchor_pts = now, float(pts_ms)
                    if last_pts_ms is not None and pts_ms > last_pts_ms:
                        last_interval_s = min(0.5, (pts_ms - last_pts_ms) / 1000.0)
                        self.target_frame_time = last_interval_s
                    last_pts_ms = pts_ms
                    if _diag and self.clock_offset_provider is not None:
                        # master-clock cadence probe (diagnostic only)
                        try:
                            master = self.clock_offset_provider()
                            if master is not None:
                                if master != _m_master_prev:
                                    _m_master_changes += 1
                                    _m_master_prev = master
                                if _m_master_lo is None or master < _m_master_lo:
                                    _m_master_lo = master
                                if _m_master_hi is None or master > _m_master_hi:
                                    _m_master_hi = master
                        except Exception:
                            pass
                    # Prefer the reconstructed mpv AUDIO clock.  Unlike the old raw
                    # observer cache this clock is extrapolated at 1x between callbacks,
                    # so we never hard-snap backwards to a GIL-starved sample.  A frame
                    # ahead waits; a frame over one frame late is discarded until the
                    # video content catches up with audio.
                    master_ms = self._master_clock_ms()
                    if master_ms is not None:
                        anchor_wall = None
                        target_ms = (float(pts_ms) + self._av_sync_offset_ms
                                     - self._output_lead_ms)
                        error_ms = target_ms - master_ms
                        late_drop_ms = _late_drop_threshold_ms(last_interval_s)
                        if error_ms < -late_drop_ms:
                            self._sync_drop_count += 1
                            if _diag:
                                _m_late += 1
                            continue
                        delay = min(max(0.0, error_ms / 1000.0), 0.5)
                    else:
                        # Video-only / unavailable master: preserve the proven PTS
                        # wall-clock pacing used by the standalone HEVC tests.
                        if anchor_wall is None:
                            anchor_wall, anchor_pts = now, float(pts_ms)
                        due = anchor_wall + (float(pts_ms) - anchor_pts) / 1000.0
                        delay = min(due - now, 0.5)  # borne anti-blocage (pts aberrant)
                    if _diag and master_ms is None and (due - now) < 0.0:
                        # `due` exists only in wall-clock mode.  Audio-master
                        # lateness is counted at the drop decision above.
                        _m_late += 1
                else:
                    # Pas de pts: cadence de repli (dernier intervalle valide)
                    # au lieu d'une rafale non pacee.
                    nopts_count += 1
                    if nopts_count in (1, 100):
                        logger.warning(f"[HEVC] frame sans pts (#{nopts_count}): "
                                       f"cadence de repli {last_interval_s * 1000:.0f} ms")
                    delay = last_interval_s
                # Without a scout there is no decoded lead: the matte bridge
                # gets the wait this frame has left before its presentation.
                if not matte_handed:
                    self._prefeed_matte(left, pts_ms, last_interval_s)
                while (delay > 0 and not self._stop and self._seek_req is None
                       and not self._paused):
                    step = min(delay, 0.01)
                    time.sleep(step)
                    delay -= step
                # Recheck peremption AVANT emission, quel que soit le pts:
                # une frame decodee avant un seek ne part jamais.
                if self._seek_req is not None or self._stop or self._paused:
                    self._pump_cancelled += 1
                    if self._paused and self._seek_req is None and not self._stop:
                        # Paused before it was shown: it stays the next picture
                        # (a step forward must show it, not the one after).
                        prefetched.appendleft(out)
                    continue
                if _diag:
                    _te = time.perf_counter()
                    if _m_last_emit is not None:
                        _m_emit.append((_te - _m_last_emit) * 1000.0)
                    _m_last_emit = _te
                    if (_te - _m_win) >= 5.0:
                        _s = sorted(_m_emit)
                        _win_s = _te - _m_win
                        _madv = ((_m_master_hi - _m_master_lo)
                                 if (_m_master_lo is not None and _m_master_hi is not None) else 0.0)
                        _mrate = (_madv / _win_s) if _win_s > 0 else 0.0
                        logger.info(
                            f"[HEVC-METER] thread emit ms p50={_pct(_s, 0.5):.1f} "
                            f"p99={_pct(_s, 0.99):.1f} max={(_s[-1] if _s else 0.0):.1f} "
                            f"n={len(_s)} reanchors={_m_reanchor} late={_m_late} | "
                            f"master changes={_m_master_changes} adv={_madv:.0f}ms "
                            f"rate={_mrate:.0f}ms/s")
                        _m_emit = []
                        _m_reanchor = 0
                        _m_late = 0
                        _m_win = _te
                        _m_master_changes = 0
                        _m_master_lo = None
                        _m_master_hi = None
                blocked = self._bounded_delivery and self._presentation_pending
                if blocked and self._expire_stale_token():
                    blocked = False
                if blocked:
                    self._backpressure_drop_count += 1
                else:
                    if self._bounded_delivery:
                        self._presentation_pending = True
                        self._pending_since = time.perf_counter()
                    self._pump_emitted += 1
                    self.last_emitted_pts_ms = float(pts_ms)
                    self.synth3d_offer = None
                    if self._lookahead_enabled and depth_lead and prefetched:
                        future, _, ft = prefetched[min(depth_lead, len(prefetched)) - 1]
                        if ft is not None:
                            self.synth3d_offer = (left[0], float(pts_ms), future, float(ft))
                    self.frameYUVReady.emit(left, right)
                    self.frameYUVTimedReady.emit(left, right, float(pts_ms))
                # Timeline feed: throttled (250 ms of pts progress, or any
                # backward jump = seek) so the GUI never sees a per-frame storm.
                if pts_ms >= 0 and (last_pos_emit_ms is None
                                    or pts_ms - last_pos_emit_ms >= 250
                                    or pts_ms < last_pos_emit_ms):
                    last_pos_emit_ms = pts_ms
                    self.positionChanged.emit(pts_ms / 1000.0)
            except Exception as e:
                logger.error(f"[HEVC] exception inattendue du thread: {e}")
                self.decodeFailed.emit(f"exception thread: {e}")
                return
