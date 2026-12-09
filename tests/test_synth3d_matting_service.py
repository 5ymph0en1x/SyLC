import math
from pathlib import Path
import queue
import subprocess
import threading
import time

import cv2
import numpy as np

from sylc.synth3d_matting_service import (
    MatAnyone2Runtime,
    MatAnyone2Service,
    MatteAdvector,
    MatteFrame,
)

def _advector_with_horizon(horizon_ms, monkeypatch):
    monkeypatch.setenv(
        "SYLC_SYNTH3D_CONTOUR_LOCK_MAX_AGE_MS", repr(horizon_ms))
    return MatteAdvector()


def _runtime_stub():
    root = Path("unused")
    return MatAnyone2Runtime(root, root, root, root, root)


def test_matanyone_defaults_keep_full_yuv_and_cap_model_at_512(monkeypatch):
    monkeypatch.delenv("SYLC_MATANYONE2_AUTO_CAP", raising=False)
    monkeypatch.delenv("SYLC_MATANYONE2_TRANSPORT", raising=False)
    service = MatAnyone2Service(
        _runtime_stub(), target_fps=23.976, short_side=808)
    assert service.short_side == 512
    assert service.auto_cap == 512
    assert service.transport == "yuv420"


def test_direct_partition_percentile_matches_numpy():
    rng = np.random.default_rng(4207)
    values = rng.normal(size=(96, 160)).astype(np.float32)
    mask = rng.random(values.shape) > 0.37
    for q in (0.0, 50.0, 65.0, 75.0, 90.0, 100.0):
        sampled = values[::2, ::2][mask[::2, ::2]]
        if sampled.size > 4096:
            sampled = sampled[::int(np.ceil(sampled.size / 4096.0))]
        expected = float(np.percentile(sampled, q))
        actual = MatteAdvector._masked_percentile(values, mask, q, -1.0)
        assert actual == expected


def _advector_with_latency(latencies):
    """Feed first-sight ages so the advector measures a delivery latency."""
    advector = MatteAdvector()
    alpha = np.zeros((8, 8), dtype=np.uint8)
    for index, latency in enumerate(latencies):
        matte = MatteFrame(index + 1, 1, 1000.0, alpha, 0.0, False, False)
        advector._note_arrival(matte, 1000.0 + latency)
    return advector


def test_age_grace_defaults_to_the_historical_constant():
    # No delivered matte yet: fail closed on the pre-existing 120 ms grace.
    assert MatteAdvector()._age_grace_ms() == MatteAdvector.MIN_AGE_GRACE_MS


def test_fast_pipeline_keeps_the_historical_age_penalty():
    # 54-70 ms inference (the measured 1080p path) is already inside the
    # historical grace, so the score must be untouched by the indexing.
    advector = _advector_with_latency([54.0, 58.0, 70.8, 62.0])
    assert advector._age_grace_ms() == MatteAdvector.MIN_AGE_GRACE_MS


def test_age_grace_follows_measured_latency_and_is_capped():
    advector = _advector_with_latency([313.0, 350.0, 420.0, 380.0])
    grace = advector._age_grace_ms()
    # 65% of the hard horizon leaves evidence margin at 420 ms while the age
    # term still demotes a matte at the 520 ms expiry boundary.
    assert grace == (advector.AGE_GRACE_HORIZON_RATIO *
                     advector._max_transport_ms)
    assert 313.0 < grace < 350.0
    # A single late outlier must not move a median-based estimate.
    assert _advector_with_latency(
        [54.0, 58.0, 500.0, 62.0])._age_grace_ms() == (
            MatteAdvector.MIN_AGE_GRACE_MS)


def test_first_arrival_self_indexes_but_cannot_bypass_the_cap():
    normal = _advector_with_latency([313.0])
    assert normal._age_grace_ms() == 313.0
    assert math.exp(-max(
        0.0, 313.0 - normal._age_grace_ms()) / normal.AGE_DECAY_MS) == 1.0

    late = _advector_with_latency([420.0])
    assert late._age_grace_ms() == (
        late.AGE_GRACE_HORIZON_RATIO * late._max_transport_ms)
    assert late._age_grace_ms() < 420.0
    assert math.exp(-max(
        0.0, 420.0 - late._age_grace_ms()) / late.AGE_DECAY_MS) < 1.0


def test_contour_gate_stays_reachable_at_4k_latency():
    """The premium path must not be closed by arithmetic on 4K/10-bit.

    With a fixed 120 ms grace the age term alone capped the score at 0.632 for
    the measured 313 ms inference, so no amount of image evidence could reach
    the promotion threshold on exactly the content that motivated the
    transport.  The horizon, not the score, must be the binding constraint.
    """
    advector = _advector_with_latency([313.0, 350.0, 420.0, 380.0])
    grace = advector._age_grace_ms()
    threshold = MatteAdvector.CONTOUR_MIN_CONFIDENCE
    decay = MatteAdvector.AGE_DECAY_MS
    ceiling = lambda age: math.exp(-max(0.0, age - grace) / decay)

    assert ceiling(313.0) > threshold
    # Merely exceeding the threshold is not useful: retain enough headroom for
    # a plausible 15% photometric/FB evidence loss at the measured upper bound.
    assert ceiling(420.0) * 0.85 > threshold
    # And the decision itself, not just the ceiling, must be available there.
    assert 313.0 < advector._contour_age_limit_ms(grace)
    assert 420.0 < advector._contour_age_limit_ms(grace)
    # Still monotone, and still demoted rather than accepted at the horizon.
    horizon = advector._max_transport_ms
    assert ceiling(horizon) < threshold
    assert ceiling(horizon) > advector._min_confidence


def test_expiring_matte_is_never_promoted_at_any_horizon(monkeypatch):
    """Sweep the band, do not sample it.

    The float defect this replaced showed up at horizons 418..462 — 420 and
    462 among them, neither of which is a boundary of anything.  A handful of
    hand-picked singular points would have missed it entirely, so the only
    honest shape for this test is a sweep of the whole configurable range at a
    step finer than the effect.
    """
    step = 0.25
    horizon = 80.0
    checked = 0
    while horizon <= 700.0:
        advector = _advector_with_horizon(horizon, monkeypatch)
        assert advector._max_transport_ms == horizon
        for latency in (0.0, 120.0, 313.0, 420.0, 0.65 * horizon, horizon):
            if latency:
                advector._arrivals.clear()
                advector._arrivals.append(latency)
            grace = advector._age_grace_ms()
            limit = advector._contour_age_limit_ms(grace)
            # The invariant, stated exactly as the transport applies it.
            assert not (horizon < limit), (
                f"horizon={horizon!r} latency={latency!r} "
                f"grace={grace!r} limit={limit!r}")
            checked += 1
        horizon += step
    assert checked > 10_000


def test_promotion_limit_never_exceeds_the_horizon_under_random_config(
        monkeypatch):
    # Same invariant, off the grid: a step size can always be unlucky.
    rng = np.random.default_rng(20260807)
    for horizon in rng.uniform(80.0, 700.0, 20_000):
        advector = _advector_with_horizon(float(horizon), monkeypatch)
        advector._arrivals.append(float(rng.uniform(0.0, horizon)))
        grace = advector._age_grace_ms()
        assert advector._contour_age_limit_ms(grace) <= advector._max_transport_ms


def test_promotion_travels_as_a_decision_not_a_score():
    # The renderer holds no threshold: what it reads is the boolean.  A fresh
    # network observation stays promotable, a codec-MV projection never is.
    alpha = np.zeros((8, 8), dtype=np.uint8)
    fresh = MatteFrame(1, 1, 0.0, alpha, 0.0, False, False)
    assert fresh.allow_contour is True
    assert 'allow_contour' in MatteAdvector().status()


def test_parallel_contour_flow_is_identical_to_sequential(monkeypatch):
    rng = np.random.default_rng(1949)
    base = rng.integers(16, 236, size=(96, 160), dtype=np.uint8)
    current = np.empty_like(base)
    current[:, :3] = base[:, :1]
    current[:, 3:] = base[:, :-3]
    alpha = np.zeros((96, 160), dtype=np.uint8)
    cv2.ellipse(alpha, (80, 48), (24, 35), 0, 0, 360, 255, -1)
    matte = MatteFrame(1, 1, 1000.0, alpha, 0.0, False, False)

    outputs = {}
    statuses = {}
    advectors = []
    try:
        for mode in ("bidirectional", "parallel"):
            monkeypatch.setenv("SYLC_SYNTH3D_CONTOUR_LOCK_MODE", mode)
            advector = MatteAdvector()
            advectors.append(advector)
            advector.note_frame(base, 1000.0)
            advector.note_frame(current, 1041.7)
            outputs[mode] = advector.advect(matte, 1041.7)
            statuses[mode] = advector.status()

        assert (outputs["parallel"] is None) == (
            outputs["bidirectional"] is None)
        if outputs["parallel"] is not None:
            assert np.array_equal(
                outputs["parallel"].alpha, outputs["bidirectional"].alpha)
            assert np.array_equal(
                outputs["parallel"].reliability,
                outputs["bidirectional"].reliability)
        for field in ("kind", "confidence", "local_reject_pct", "sparse_pct"):
            assert statuses["parallel"][field] == statuses["bidirectional"][field]
    finally:
        for advector in advectors:
            if advector._flow_pool is not None:
                advector._flow_pool.shutdown()


class _BlockingStream:
    """stdout/stderr stand-in that blocks like a pipe with no data yet."""

    def __init__(self):
        self._chunks = queue.Queue()

    def feed(self, data):
        self._chunks.put(data)

    def readline(self):
        return self._chunks.get()

    def read(self, size):
        return self._chunks.get()


class _RecordingStdin:
    def __init__(self, proc):
        self._proc = proc
        self.closed = False

    def write(self, data):
        data = bytes(data)
        self._proc.events.append(("stdin", data))
        if self._proc.exits_on_shutdown and b'"shutdown"' in data:
            self._proc.exit_now(0)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _FakeWorkerProc:
    """MatAnyone2 worker process stand-in; never a real subprocess.

    Records the exact teardown ladder (stdin control, waits, terminate,
    kill) so the tests can pin the protocol order.  ``wait`` stalls for
    ``wait_delay`` like a live CUDA teardown, then honours a scripted exit
    or raises TimeoutExpired exactly like Popen.wait.
    """

    def __init__(self, wait_delay=0.0, exits_on_shutdown=False,
                 exits_on_terminate=False):
        self.events = []
        self.exits_on_shutdown = exits_on_shutdown
        self.exits_on_terminate = exits_on_terminate
        self.stdin = _RecordingStdin(self)
        self.stdout = _BlockingStream()
        self.stderr = _BlockingStream()
        self.finished = threading.Event()
        self._exited = threading.Event()
        self._wait_delay = float(wait_delay)
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.events.append(("wait", timeout))
        if self._wait_delay:
            time.sleep(self._wait_delay)
        if timeout is None:
            self._exited.wait()
            return self.returncode
        if self._exited.is_set():
            return self.returncode
        raise subprocess.TimeoutExpired("matanyone2-worker", timeout)

    def terminate(self):
        self.events.append(("terminate",))
        if self.exits_on_terminate:
            self.exit_now(1)

    def kill(self):
        self.events.append(("kill",))
        self.exit_now(137)

    def exit_now(self, code):
        self.returncode = code
        self._exited.set()
        self.stdout.feed(b"")
        self.stderr.feed(b"")
        self.finished.set()


def test_matte_framing_error_never_leaves_the_worker_gate_stuck():
    # The wedge: a "matte" header whose size does not match width*height (a
    # C-level printf on fd 1 is enough) used to abort the reader between
    # marking the worker busy and clearing it.  The pump then waited forever.
    service = MatAnyone2Service(_runtime_stub())
    proc = _FakeWorkerProc()
    proc.stdout.feed(b'{"kind":"matte","generation":1,"pts_ms":0,'
                     b'"width":8,"height":8,"size":3}\n')
    service._proc = proc
    service._worker_busy = True

    service._read_stdout(proc)

    assert service._worker_busy is False
    assert service._state == "error"


def test_running_is_false_when_protocol_threads_are_dead():
    service = MatAnyone2Service(_runtime_stub())
    service._proc = _FakeWorkerProc()  # poll() is None: process alive
    gate = threading.Event()
    alive_a = threading.Thread(target=gate.wait, daemon=True)
    alive_b = threading.Thread(target=gate.wait, daemon=True)
    dead = threading.Thread(target=lambda: None)
    alive_a.start()
    alive_b.start()
    dead.start()
    dead.join()
    try:
        service._reader_thread, service._pump_thread = alive_a, alive_b
        assert service.running is True
        # A dead reader (or pump) with the CUDA process still alive is the
        # wedged state: controls queued for it are read by nobody.
        service._reader_thread = dead
        assert service.running is False
        service._reader_thread, service._pump_thread = alive_a, dead
        assert service.running is False
    finally:
        gate.set()


def test_stop_returns_promptly_while_teardown_escalates_off_thread():
    service = MatAnyone2Service(_runtime_stub())
    proc = _FakeWorkerProc(wait_delay=0.2)  # every wait stalls like CUDA
    service._proc = proc

    started = time.perf_counter()
    service.stop(timeout=0.0)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.1
    assert service.running is False
    assert service._proc is None
    service.stop(timeout=0.0)  # idempotent: no process left to tear down
    assert proc.finished.wait(3.0)
    names = [event[0] for event in list(proc.events)]
    assert "terminate" in names and "kill" in names


def test_stop_sends_shutdown_control_before_terminate():
    service = MatAnyone2Service(_runtime_stub())
    proc = _FakeWorkerProc(wait_delay=0.05)
    service._proc = proc

    service.stop()

    assert proc.finished.wait(3.0)
    events = list(proc.events)
    sends = [event for event in events if event[0] == "stdin"]
    assert any(b'"shutdown"' in event[1] for event in sends), events
    shutdown_at = next(index for index, event in enumerate(events)
                       if event[0] == "stdin" and b'"shutdown"' in event[1])
    terminate_at = next(index for index, event in enumerate(events)
                        if event[0] == "terminate")
    assert shutdown_at < terminate_at


def test_worker_exiting_in_grace_is_never_terminated():
    service = MatAnyone2Service(_runtime_stub())
    proc = _FakeWorkerProc(exits_on_shutdown=True, exits_on_terminate=True)
    service._proc = proc

    service.stop()

    assert proc.finished.wait(3.0)
    names = [event[0] for event in list(proc.events)]
    assert "terminate" not in names and "kill" not in names


def test_start_after_stop_is_not_confused_by_teardown_in_flight(monkeypatch):
    import sylc.synth3d_matting_service as matting_module

    service = MatAnyone2Service(_runtime_stub())
    old = _FakeWorkerProc(wait_delay=0.2)
    service._proc = old
    new = _FakeWorkerProc(exits_on_shutdown=True, exits_on_terminate=True)
    monkeypatch.setattr(matting_module.subprocess, "Popen",
                        lambda *args, **kwargs: new)

    service.stop()
    assert not old.finished.is_set()  # old ladder still in flight

    assert service.start() is True
    assert service._proc is new
    assert service.running is True

    assert old.finished.wait(3.0)  # old ladder completes independently
    # The in-flight teardown must never touch the fresh process.
    assert [e[0] for e in list(new.events) if e[0] in ("terminate", "kill")] == []

    service.stop()
    assert new.finished.wait(3.0)


# ---------------------------------------------------------- borrowed planes
# 2026-12-04: the plane copy of submit_yuv was 18 MB and 6 to 9 ms per UHD
# frame on the matte preparation thread. A caller whose planes are private
# to the frame may lend them instead.

class _AlwaysRunning(MatAnyone2Service):
    running = True


def _private_planes(dtype=np.uint8, width=64, height=48):
    peak = 1023 if dtype == np.uint16 else 255
    rng = np.random.default_rng(11)
    return tuple(
        np.array(rng.integers(0, peak, shape, dtype=dtype), copy=True)
        for shape in ((height, width), (height // 2, width // 2),
                      (height // 2, width // 2)))


def test_only_memory_numpy_allocated_counts_as_private():
    from sylc.synth3d_matting_service import _is_private_plane

    own = np.array(np.arange(48, dtype=np.uint8).reshape(6, 8), copy=True)
    assert _is_private_plane(own)
    # The HEVC source's 16-bit luma: a uint16 view of the bytes it copied out.
    raw = np.array(np.zeros((6, 16), np.uint8), copy=True)
    assert _is_private_plane(raw.view(np.uint16).reshape(6, 8))
    # A row range of a private plane is contiguous and still private...
    assert _is_private_plane(own[2:4])
    # ... a strided one is not usable as is.
    assert not _is_private_plane(own[:, ::2])
    # Memory somebody else owns and may recycle.
    assert not _is_private_plane(np.frombuffer(bytes(48), np.uint8).reshape(6, 8))
    assert not _is_private_plane(
        np.frombuffer(bytearray(48), np.uint8).reshape(6, 8))
    import ctypes
    pool = (ctypes.c_uint8 * 48)()
    assert not _is_private_plane(np.ctypeslib.as_array(pool).reshape(6, 8))
    assert not _is_private_plane(np.frombuffer(pool, np.uint8).reshape(6, 8))
    assert not _is_private_plane([[1, 2], [3, 4]])


def test_submit_copies_unless_the_caller_lends_private_planes():
    service = _AlwaysRunning(_runtime_stub())
    assert service.accepts_borrowed_planes is True

    planes = _private_planes()
    assert service.submit_yuv(planes, 1000.0)
    _generation, pts, kept, peak = service._pending
    assert pts == 1000.0
    for mine, theirs in zip(planes, kept):
        assert theirs is not mine and not np.shares_memory(mine, theirs)
        assert np.array_equal(mine, theirs)

    assert service.submit_yuv(planes, 2000.0, borrow=True)
    _generation, pts, lent, lent_peak = service._pending
    assert pts == 2000.0
    for mine, theirs in zip(planes, lent):
        assert theirs is mine, "kept by reference: no second copy"
    assert lent_peak == peak
    # What the worker will receive is the same bytes either way.
    assert b"".join(p.tobytes() for p in lent) == \
        b"".join(p.tobytes() for p in kept)


def test_lending_ten_bit_planes_keeps_the_sample_peak():
    service = _AlwaysRunning(_runtime_stub())
    planes = _private_planes(np.uint16)
    assert service.submit_yuv(planes, 1000.0)
    copied_peak = service._pending[3]
    assert service.submit_yuv(planes, 2000.0, borrow=True)
    assert service._pending[2][0] is planes[0]
    assert service._pending[3] == copied_peak


def test_planes_in_foreign_memory_are_copied_even_when_lent():
    service = _AlwaysRunning(_runtime_stub())
    pool = bytearray(64 * 48)
    y = np.frombuffer(pool, np.uint8).reshape(48, 64)
    u, v = _private_planes()[1:]
    assert service.submit_yuv((y, u, v), 1000.0, borrow=True)
    kept = service._pending[2]
    assert not any(np.shares_memory(y, plane) for plane in kept)
    pool[:] = b"\xff" * len(pool)          # the decoder recycles its buffer
    assert int(kept[0].max()) == 0

    # A strided view is copied into contiguous memory, as before.
    wide = np.array(np.zeros((48, 128), np.uint8), copy=True)
    assert service.submit_yuv((wide[:, ::2], u, v), 2000.0, borrow=True)
    kept = service._pending[2]
    assert kept[0].flags.c_contiguous and not np.shares_memory(wide, kept[0])


def test_the_capped_transport_lends_only_when_it_does_not_resize():
    service = _AlwaysRunning(_runtime_stub())
    service.transport = "yuv420-capped"
    small = _private_planes(width=64, height=48)
    assert service.submit_yuv(small, 1000.0, borrow=True)
    assert service._pending[2][0] is small[0]

    service.short_side = 24
    assert service.submit_yuv(small, 2000.0, borrow=True)
    kept = service._pending[2]
    assert kept[0].shape[0] == 24 and not np.shares_memory(small[0], kept[0])


class _MattePipe:
    """The worker's stdout as the service opens it (bufsize=0): 64 KiB per
    read at most, and what every read() call made the reader allocate."""

    def __init__(self, data):
        self._data, self._pos, self.allocated = data, 0, []

    def read(self, n):
        self.allocated.append(n)               # FileIO.read(n) allocates n bytes
        chunk = self._data[self._pos:self._pos + min(n, 65536)]
        self._pos += len(chunk)
        return chunk

    def readinto(self, view):
        chunk = self._data[self._pos:self._pos + min(len(view), 65536)]
        view[:len(chunk)] = chunk
        self._pos += len(chunk)
        return len(chunk)


def test_a_matte_is_read_without_one_allocation_per_chunk():
    # a 1920x1080 matte crosses the pipe in ~32 pieces: allocating what was
    # left of it for each made ~32 MB of garbage per matte (0.8 GB/s at 24/s)
    size = 1920 * 1080
    data = bytes(range(256)) * (size // 256 + 1)
    pipe = _MattePipe(data[:size])
    assert MatAnyone2Service._read_exact(pipe, size) == data[:size]
    assert sum(pipe.allocated) <= size


def test_a_matte_cut_short_is_an_error():
    import pytest
    with pytest.raises(EOFError):
        MatAnyone2Service._read_exact(_MattePipe(b'x' * 1000), 2000)


def test_a_matte_is_copied_once():
    # review lot 3: the reader hands over its own fresh buffer, no second copy
    size = 64 * 48
    got = MatAnyone2Service._read_exact(_MattePipe(bytes(range(256)) * 12), size)
    assert isinstance(got, bytearray) and len(got) == size
