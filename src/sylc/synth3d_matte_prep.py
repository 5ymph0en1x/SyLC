# -*- coding: utf-8 -*-
"""Human-matte preparation ahead of presentation, off the interface thread.

Measured 2026-12-04 on a UHD HEVC film sent frame-packed to a projector: the
per-frame matte bridge (tracking-grid resize, plane copies for the matting
worker, two dense optical flows) cost 19 ms mean / 29 ms p95 **on the Qt
thread**, in the same slot that then uploads the frame and blocks on vsync.
The slot totalled 39 ms mean / 54 ms p95 for a 41.7 ms budget, and the decoder
dropped 7-30 % of the frames it had decoded because the interface was still
busy with the previous one.

None of that work needs the interface. The decoder knows a frame some tens of
milliseconds before it is due, so the bridge runs here, on one dedicated
thread, while the frame waits for its presentation time; the frame slot then
only collects the result for the exact PTS it is presenting.

What this stage guarantees:

* **Same code, same order.** The bridge is the player's own function, called
  once per frame in presentation order by a single thread. Nothing in the
  matte pipeline (shot epochs, generation guards, the fail-closed contour
  lock) is reimplemented here.
* **Never slower than before.** A frame that was not handed in ahead of time
  is computed on demand and the caller waits for it -- the historical cost,
  no more. A frame whose result cannot be produced in order is presented
  without a matte for that one frame (fail closed) rather than with one
  registered to another frame.
* **Exclusive state changes.** Seek, shot-epoch and stop/start code runs inside
  :meth:`quiesced`: everything prepared so far is discarded and no bridge call
  overlaps the change.
* **A late matte never costs a frame** (callers that pass ``ahead_timeout``).
  Measured the same day on the same film: where the matte is really applied
  the bridge takes a whole frame period (39 ms mean, 51 ms p95 for 41.7 ms).
  The frame slot waited for it, the decoder -- which delivers one frame at a
  time -- dropped the next frame, and that frame had already been handed in
  here: two bridges per frame shown, the picture locked at half cadence until
  the matte went away. A frame handed in ahead is therefore awaited for a
  bounded time only; past it the frame is shown without matte guidance (as
  it already is whenever the matte cannot be registered) and the frames this
  stage has not started are skipped, so that the next result is on time.
* **No work on a frame that cannot be served** (same callers). Under a
  preparation made to last longer than a frame period for a whole passage,
  the rule above alone still started frames whose turn came before their
  bridge could finish: every result arrived late and the passage was shown
  almost without matte. The worker therefore knows when each frame is due --
  the frame slot tells it, by asking -- and does not start a frame handed in
  ahead that the last bridges show it cannot finish in time. It goes straight
  to the next one, which it can: one frame in two or three then carries the
  matte, none waits.
"""

import collections
import contextlib
import logging
import math
import threading
import time
import weakref

log = logging.getLogger(__name__)

# take() outcomes.
READY = "ready"              # the bridge ran for this frame: value is its matte
MISSED = "missed"            # no result for this frame: present it without a matte
FAILED = "failed"            # the bridge raised: value is the exception
UNAVAILABLE = "unavailable"  # the stage is not running: the caller computes


class _Job:
    __slots__ = ("epoch", "pts", "planes", "y_ref", "call", "done",
                 "cancelled", "result", "error", "ahead")

    def __init__(self, epoch, pts=None, planes=None, call=None, ahead=False):
        self.epoch = epoch
        self.pts = pts
        self.planes = planes
        self.call = call
        # Handed in by the decoder ahead of presentation (as opposed to asked
        # for by the frame slot itself, which then waits what the bridge costs).
        self.ahead = bool(ahead)
        self.y_ref = None
        if planes is not None:
            try:
                self.y_ref = weakref.ref(planes[0])
            except TypeError:
                self.y_ref = None
        self.done = False
        self.cancelled = False
        self.result = None
        self.error = None

    def is_for(self, planes):
        """Is this the job of exactly these pixels?  (A PTS alone is not an
        identity across a seek or a decoder restart.)"""
        if self.y_ref is None:
            return True
        try:
            return self.y_ref() is planes[0]
        except Exception:
            return False


class MattePrepStage:
    """Runs ``bridge(left_planes, pts_ms)`` ahead of presentation, in order."""

    # Frames waiting for the worker. One is the steady state; more means the
    # decoder is bursting (catching up) faster than the bridge can follow.
    MAX_QUEUED = 4
    # Results kept for frames not collected yet (dropped frames never are).
    MAX_KEPT = 8
    # Longest the frame slot waits for a result. The bridge takes ~20-30 ms at
    # UHD; this only bounds a stalled worker.
    TAKE_TIMEOUT_S = 0.25
    # Frames the decoder did not hand in although it is handing frames in:
    # leftovers of a seek, still queued for the interface. Beyond this many in
    # a row the decoder has simply stopped handing in, and the slot computes.
    MAX_ORPHANS = 3
    # The presentation clock is what the frame slot last asked for, and when.
    # Older than this it says nothing (pause, stall): no frame is judged on it.
    CLOCK_HORIZON_S = 0.25
    # Each frame not started lowers the cost it was judged on by this factor:
    # the estimate only learns from bridges that run, so without it one long
    # bridge (a cold start, a stall) would condemn every frame after it.
    COST_DECAY = 0.75

    def __init__(self, bridge, name="MattePrep"):
        self._bridge = bridge
        self._cv = threading.Condition(threading.Lock())
        # Held for the duration of one bridge call; see quiesced().
        self._run_lock = threading.RLock()
        self._queue = collections.deque()
        self._queued_frames = 0
        self._jobs = collections.OrderedDict()      # pts -> _Job, this epoch
        self._epoch = 0
        self._newest_pts = -math.inf
        self._handed = 0            # frames handed in since the last flush
        self._orphans = 0
        self._stopping = False
        # Census (read by status(); written under _cv).
        self._prefed = 0
        self._refused = 0
        self._direct = 0
        self._ready = 0
        self._waited = 0
        self._wait_ms = 0.0
        self._wait_max_ms = 0.0
        self._missed = 0
        self._timeouts = 0
        self._failed = 0
        self._flushes = 0
        self._gave_up = 0           # bounded waits that ran out
        self._skipped = 0           # frames skipped to catch up afterwards
        self._outpaced = 0          # frames not started: due before they could finish
        # Presentation clock, sampled by take(): frame `_shown_pts` (ms) was
        # being presented at `_shown_at` (perf_counter). Meaningful only while
        # the caller bounds its wait (`_paced`).
        self._shown_pts = None
        self._shown_at = 0.0
        self._paced = False
        self._ahead_budget = 0.0    # the wait the frame slot last allowed
        self._cost_s = 0.0          # what the last bridges took, smoothed
        self._work_n = 0
        self._work_ms = 0.0
        self._work_max_ms = 0.0
        self._thread = threading.Thread(target=self._run, name=name,
                                        daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ state
    @property
    def alive(self):
        return not self._stopping and self._thread.is_alive()

    def on_worker_thread(self):
        return threading.get_ident() == self._thread.ident

    def status(self):
        with self._cv:
            collected = self._ready + self._waited
            return {
                "prefed": self._prefed,
                "direct": self._direct,
                "refused": self._refused,
                "ready": self._ready,
                "waited": self._waited,
                "wait_ms": (self._wait_ms / self._waited
                            if self._waited else 0.0),
                "wait_max_ms": self._wait_max_ms,
                "ready_pct": (100.0 * self._ready / collected
                              if collected else 0.0),
                "missed": self._missed,
                "timeouts": self._timeouts,
                "failed": self._failed,
                "flushes": self._flushes,
                "gave_up": self._gave_up,
                "skipped": self._skipped,
                "outpaced": self._outpaced,
                "work_ms": (self._work_ms / self._work_n
                            if self._work_n else 0.0),
                "work_max_ms": self._work_max_ms,
                "queued": self._queued_frames,
            }

    # ------------------------------------------------------- producer (decoder)
    def submit(self, left_planes, pts_ms):
        """Hand in a frame that is about to be presented. Never blocks.

        Called by the decoder thread, in presentation order.
        """
        try:
            pts = float(pts_ms)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(pts) or pts < 0.0 or not left_planes:
            return False
        with self._cv:
            if self._stopping:
                return False
            if pts < self._newest_pts - 1.0:
                # The timeline went back: the decoder has taken a seek. Nothing
                # queued or kept for the old position can serve again.
                self._flush_locked()
            if pts in self._jobs:
                return False
            self._handed += 1
            if self._queued_frames >= self.MAX_QUEUED:
                # Refuse the newcomer, not a queued frame: those are closer to
                # their presentation. take() computes it on demand if it is
                # still the newest by then, and answers MISSED otherwise.
                self._refused += 1
                self._newest_pts = max(self._newest_pts, pts)
                return False
            self._enqueue_frame_locked(pts, left_planes, ahead=True)
            self._prefed += 1
        return True

    def post(self, call):
        """Run ``call()`` on the worker, in order with the frames."""
        with self._cv:
            if self._stopping or len(self._queue) > 256:
                return False
            self._queue.append(_Job(self._epoch, call=call))
            self._cv.notify_all()
        return True

    def _enqueue_frame_locked(self, pts, planes, ahead=False):
        job = _Job(self._epoch, pts=pts, planes=planes, ahead=ahead)
        self._jobs[pts] = job
        self._queue.append(job)
        self._queued_frames += 1
        self._newest_pts = max(self._newest_pts, pts)
        while len(self._jobs) > self.MAX_KEPT:
            oldest_pts, oldest = next(iter(self._jobs.items()))
            if not oldest.done:
                break
            del self._jobs[oldest_pts]
        self._cv.notify_all()
        return job

    # ----------------------------------------------------- consumer (interface)
    def take(self, left_planes, pts_ms, timeout=None, ahead_timeout=None):
        """Collect the matte of the frame being presented.

        Returns ``(status, value)``; see the module constants.

        ``ahead_timeout`` (seconds) bounds the wait for a frame the decoder
        handed in ahead of time. Its result should have been ready: when it is
        not, the worker is more than its lead behind, and waiting for it only
        makes the next frame late as well. The frame is then presented without
        a matte and the worker skips to the newest frame (see _catch_up_locked).
        A frame that was NOT handed in ahead keeps the long wait: its bridge
        only starts now, and the caller has always waited for that one.
        """
        started = time.perf_counter()
        try:
            pts = float(pts_ms)
        except (TypeError, ValueError):
            pts = math.nan
        timed = math.isfinite(pts) and pts >= 0.0
        deadline = started + (self.TAKE_TIMEOUT_S if timeout is None
                              else max(0.0, float(timeout)))
        with self._cv:
            if self._stopping or not self._thread.is_alive():
                return UNAVAILABLE, None
            if timed:
                self._shown_pts, self._shown_at = pts, started
                self._paced = ahead_timeout is not None
                if self._paced:
                    self._ahead_budget = max(0.0, float(ahead_timeout))
            job = self._jobs.get(pts) if timed else None
            if job is not None and not job.is_for(left_planes):
                job = None
            if job is None:
                if timed and self._newest_pts > pts + 1e-6:
                    # A later frame has already been handed in: running this
                    # one now would feed the pipeline out of order. This frame
                    # goes without a matte.
                    self._missed += 1
                    return MISSED, None
                if (timed and self._handed and pts > self._newest_pts + 1e-6
                        and self._orphans < self.MAX_ORPHANS):
                    # The decoder hands every frame in before emitting it, and
                    # it did not hand this one in since the last flush: the
                    # frame predates it (a seek back; this is the old position
                    # still queued for the interface). Bridging it would drag
                    # the pipeline back there.
                    self._orphans += 1
                    self._missed += 1
                    return MISSED, None
                if self._orphans >= self.MAX_ORPHANS:
                    self._handed = 0
                self._orphans = 0
                # Not handed in ahead of time (no decoder lead, a frame without
                # PTS, first frame after a flush): compute on demand. The
                # caller waits exactly what the bridge costs -- the historical
                # behaviour -- and the single-thread ownership holds.
                if timed:
                    job = self._enqueue_frame_locked(pts, left_planes)
                else:
                    job = _Job(self._epoch, pts=pts_ms, planes=left_planes)
                    self._queue.append(job)
                    self._queued_frames += 1
                    self._cv.notify_all()
                self._direct += 1
            else:
                self._orphans = 0
            waited = False
            bounded = False
            if ahead_timeout is not None and job.ahead:
                ahead_deadline = started + max(0.0, float(ahead_timeout))
                if ahead_deadline < deadline:
                    deadline, bounded = ahead_deadline, True
            while not job.done:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    self._timeouts += 1
                    self._missed += 1
                    if bounded:
                        self._gave_up += 1
                        self._catch_up_locked(pts)
                    return MISSED, None
                waited = True
                self._cv.wait(remaining)
            if timed:
                # Everything older belongs to frames that were never shown.
                for old_pts in [p for p, j in self._jobs.items()
                                if p <= pts and j.done]:
                    del self._jobs[old_pts]
            if job.cancelled:
                self._missed += 1
                return MISSED, None
            if waited:
                wait_ms = (time.perf_counter() - started) * 1000.0
                self._waited += 1
                self._wait_ms += wait_ms
                self._wait_max_ms = max(self._wait_max_ms, wait_ms)
            else:
                self._ready += 1
            if job.error is not None:
                self._failed += 1
                return FAILED, job.error
            return READY, job.result

    def _catch_up_locked(self, shown_pts):
        """The frame slot stopped waiting for `shown_pts`: get back on time.

        Whatever the worker has not started and is no newer than that frame is
        of no use to anyone. Of the newer frames only the newest is kept: the
        ones before it are due sooner than a bridge can run from here, and
        computing them would leave the worker exactly as late for the next.
        Their own take() answers MISSED at once. The bridge in flight is left
        to finish -- it cannot be interrupted, and its state stays coherent.

        Skipping a frame is what a dropped frame always was to the bridge: it
        saw presented frames only, before this stage existed.
        """
        frames = [job for job in self._queue if job.call is None]
        if not frames:
            return
        newest = frames[-1]
        keep = newest if (newest.pts is not None
                          and newest.pts > shown_pts + 1e-6) else None
        for job in frames:
            if job is keep:
                continue
            job.cancelled = True
            job.done = True
            job.planes = None
            self._queue.remove(job)
            self._queued_frames -= 1
            self._skipped += 1
        self._cv.notify_all()

    def _outpaced_locked(self, job):
        """Is this frame due before its bridge could finish?

        Only for a frame handed in ahead, while the frame slot bounds its wait,
        and against a presentation clock it sampled a moment ago. The cost is
        what the last bridges took: it changes by a factor of four between a
        frame without matte and one with, but slowly from one frame to the
        next. A wrong guess costs one frame its matte, or the slot one bounded
        wait -- never a frame. Every frame turned away lowers the estimate
        (COST_DECAY), so the next ones are tried again.
        """
        if not (self._paced and job.ahead) or self._shown_pts is None:
            return False
        if job.pts is None or self._cost_s <= 0.0:
            return False
        age = time.perf_counter() - self._shown_at
        if age > self.CLOCK_HORIZON_S:
            return False
        due_in = (job.pts - self._shown_pts) / 1000.0 - age
        # The slot waits a little for a frame prepared ahead; half of that is
        # counted on, the other half is kept for the error of the estimate.
        return due_in + 0.5 * self._ahead_budget < self._cost_s

    # ------------------------------------------------------------- exclusivity
    def flush(self):
        """Discard everything handed in or prepared so far."""
        with self._cv:
            self._flush_locked()

    def _flush_locked(self):
        self._epoch += 1
        for job in self._queue:
            job.cancelled = True
            job.done = True
            job.planes = None
        self._queue.clear()
        self._queued_frames = 0
        self._jobs.clear()
        self._newest_pts = -math.inf
        self._handed = 0
        self._orphans = 0
        self._shown_pts = None      # the timeline moved: no clock until asked
        self._flushes += 1
        self._cv.notify_all()

    @contextlib.contextmanager
    def quiesced(self):
        """Change the state the bridge reads, exclusively.

        On entry the bridge call in flight (if any) has finished and everything
        prepared before is discarded; no bridge call starts until exit. Frames
        handed in meanwhile are prepared afterwards, against the new state.
        Re-entrant; a no-op wrapper when the bridge itself is the caller.
        """
        if self.on_worker_thread():
            yield
            return
        self._run_lock.acquire()
        try:
            self.flush()
            yield
        finally:
            self._run_lock.release()

    def stop(self):
        """Stop the worker. Does not wait for it (it is a daemon thread)."""
        with self._cv:
            self._stopping = True
            self._flush_locked()

    # ------------------------------------------------------------------ worker
    def _run(self):
        while True:
            with self._cv:
                while not self._queue and not self._stopping:
                    self._cv.wait(0.5)
                if self._stopping:
                    return
                job = self._queue.popleft()
                is_frame = job.call is None
                if is_frame:
                    self._queued_frames -= 1
                    if self._outpaced_locked(job):
                        job.cancelled = True
                        job.done = True
                        job.planes = None
                        self._outpaced += 1
                        self._cost_s *= self.COST_DECAY
                        self._cv.notify_all()
                        continue
            started = time.perf_counter()
            ran = False
            with self._run_lock:
                with self._cv:
                    live = job.epoch == self._epoch and not self._stopping
                if live:
                    ran = True
                    try:
                        if job.call is not None:
                            job.call()
                        else:
                            job.result = self._bridge(job.planes, job.pts)
                    except Exception as exc:        # noqa: BLE001 - reported
                        job.error = exc
                        if job.call is not None:
                            log.exception("[MATTE-PREP] ordered call failed")
            job.planes = None
            job.call = None
            work_ms = (time.perf_counter() - started) * 1000.0
            with self._cv:
                if job.epoch != self._epoch:
                    job.cancelled = True
                job.done = True
                if ran and job.pts is not None:
                    self._work_n += 1
                    self._work_ms += work_ms
                    self._work_max_ms = max(self._work_max_ms, work_ms)
                if ran and is_frame:
                    cost = work_ms / 1000.0
                    self._cost_s = (cost if self._cost_s <= 0.0
                                    else 0.5 * self._cost_s + 0.5 * cost)
                self._cv.notify_all()
