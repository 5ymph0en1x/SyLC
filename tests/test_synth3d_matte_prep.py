"""The human-matte bridge runs ahead of presentation, off the interface thread.

Measured 2026-12-04 (UHD HEVC, frame packing): the bridge cost the Qt thread
19 ms per frame inside a slot that also uploads and blocks on vsync, and the
decoder dropped 7-30 % of its frames behind it. The work now happens on a
dedicated thread while the frame waits for its presentation time.

What must hold, and is pinned here:

* the bridge is the SAME function, called once per frame, in presentation
  order, by one thread -- so the mattes are the ones the frame slot used to
  compute, bit for bit;
* a shot boundary still advances the matte epoch exactly at T0, although T0 is
  now prepared before the interface thread has even heard of the boundary;
* a seek, a re-arm or a stop never overlaps a bridge call;
* nothing is ever slower or less safe than before: no lead means the caller
  waits what the bridge costs, an impossible frame goes without matte.
"""

import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from sylc import synth3d_matte_prep as prep
from sylc.synth3d_coordination_mixin import Synth3DCoordinationMixin
from sylc.synth3d_matte_prep import MattePrepStage
from sylc.synth3d_matting_service import MatteAdvector, MatteFrame

FT = 1001.0 / 24.0


def _planes(tag=0):
    y = np.full((8, 8), tag % 251, np.uint8)
    uv = np.zeros((4, 4), np.uint8)
    return (y, uv, uv)


class _Recorder:
    """A bridge that records who called it, in which order."""

    def __init__(self, cost_s=0.0):
        self.calls = []
        self.threads = set()
        self.cost_s = cost_s
        self.gate = None

    def __call__(self, planes, pts):
        self.threads.add(threading.get_ident())
        if self.gate is not None:
            self.gate.wait(2.0)
        if self.cost_s:
            time.sleep(self.cost_s)
        self.calls.append(pts)
        return ("matte", pts)


@pytest.fixture
def stage_of():
    stages = []

    def make(bridge):
        stage = MattePrepStage(bridge)
        stages.append(stage)
        return stage

    yield make
    for stage in stages:
        stage.stop()


def _settle(stage, count, bridge, timeout=2.0):
    deadline = time.monotonic() + timeout
    while len(bridge.calls) < count and time.monotonic() < deadline:
        time.sleep(0.002)
    assert len(bridge.calls) >= count


# ----------------------------------------------------------------- the stage

def test_a_frame_handed_in_ahead_is_ready_when_the_slot_asks(stage_of):
    bridge = _Recorder()
    stage = stage_of(bridge)
    planes = _planes(1)
    assert stage.submit(planes, 1000.0) is True
    _settle(stage, 1, bridge)

    assert stage.take(planes, 1000.0) == (prep.READY, ("matte", 1000.0))
    assert bridge.calls == [1000.0], "computed once, not again on collection"
    assert threading.get_ident() not in bridge.threads
    status = stage.status()
    assert status["prefed"] == 1 and status["ready"] == 1
    assert status["waited"] == 0 and status["direct"] == 0


def test_without_lead_the_slot_waits_for_the_same_single_thread(stage_of):
    """No prefeed (a decoder without lead, the first frame): the historical
    cost, but still on the stage's thread -- the advector has ONE owner."""
    bridge = _Recorder(cost_s=0.01)
    stage = stage_of(bridge)
    assert stage.take(_planes(), 1000.0) == (prep.READY, ("matte", 1000.0))
    assert threading.get_ident() not in bridge.threads
    assert stage.status()["direct"] == 1


def test_a_slot_arriving_before_the_result_waits_for_it(stage_of):
    bridge = _Recorder(cost_s=0.03)
    stage = stage_of(bridge)
    planes = _planes()
    stage.submit(planes, 1000.0)
    assert stage.take(planes, 1000.0) == (prep.READY, ("matte", 1000.0))
    assert bridge.calls == [1000.0]
    status = stage.status()
    assert status["waited"] == 1 and status["wait_ms"] > 0.0


def test_frames_are_bridged_once_each_in_presentation_order(stage_of):
    bridge = _Recorder()
    bridge.gate = threading.Event()          # let the queue build up
    stage = stage_of(bridge)
    frames = [(_planes(i), 1000.0 + i * FT) for i in range(4)]
    for planes, pts in frames:
        assert stage.submit(planes, pts)
    bridge.gate.set()
    for planes, pts in frames:
        assert stage.take(planes, pts) == (prep.READY, ("matte", pts))
    assert bridge.calls == [pts for _planes_, pts in frames]


def test_frames_never_collected_are_forgotten(stage_of):
    """Back-pressure drops frames after they were prepared; their results must
    not pile up."""
    bridge = _Recorder()
    stage = stage_of(bridge)
    kept = [_planes(i) for i in range(40)]
    for i, planes in enumerate(kept):
        while not stage.submit(planes, 1000.0 + i * FT):
            time.sleep(0.001)
    _settle(stage, 40, bridge)
    assert len(stage._jobs) <= stage.MAX_KEPT
    last = 1000.0 + 39 * FT
    assert stage.take(kept[39], last) == (prep.READY, ("matte", last))
    assert len(stage._jobs) == 0


def test_a_frame_that_cannot_run_in_order_goes_without_matte(stage_of):
    """Its job is gone (flushed, refused) and a later frame was handed in:
    bridging it now would feed the pipeline a PTS going backwards."""
    bridge = _Recorder()
    stage = stage_of(bridge)
    later = _planes(2)
    stage.submit(later, 1000.0 + FT)
    _settle(stage, 1, bridge)

    assert stage.take(_planes(1), 1000.0) == (prep.MISSED, None)
    assert bridge.calls == [1000.0 + FT], "the older frame was never bridged"
    assert stage.status()["missed"] == 1
    assert stage.take(later, 1000.0 + FT)[0] == prep.READY


def test_a_burst_is_refused_at_the_door_not_reordered(stage_of):
    bridge = _Recorder()
    bridge.gate = threading.Event()
    stage = stage_of(bridge)
    frames = [(_planes(i), 1000.0 + i * FT)
              for i in range(stage.MAX_QUEUED + 3)]
    accepted = [stage.submit(planes, pts) for planes, pts in frames]
    # One job may already be with the worker: the queue holds MAX_QUEUED more.
    assert accepted.count(True) in (stage.MAX_QUEUED, stage.MAX_QUEUED + 1)
    assert accepted[-1] is False
    assert stage.status()["refused"] >= 2
    bridge.gate.set()
    # The newest refused frame is still the newest: computed on demand, last.
    planes, pts = frames[-1]
    assert stage.take(planes, pts) == (prep.READY, ("matte", pts))
    assert bridge.calls == sorted(bridge.calls)
    # A refused frame older than that one cannot run in order any more.
    refused_older = frames[accepted.index(False)]
    assert stage.take(*refused_older) == (prep.MISSED, None)


def test_a_timeline_going_back_discards_what_was_prepared(stage_of):
    """The decoder has taken a seek: nothing prepared for the old position may
    be served at the new one, even at an identical PTS."""
    bridge = _Recorder()
    stage = stage_of(bridge)
    old = _planes(1)
    stage.submit(old, 5000.0)
    _settle(stage, 1, bridge)

    new = _planes(2)
    assert stage.submit(new, 1000.0) is True
    assert stage.status()["flushes"] == 1
    assert stage.take(new, 1000.0) == (prep.READY, ("matte", 1000.0))
    # The pre-seek frame, still queued for the interface, gets no matte: the
    # decoder is handing frames in and this one is not among them.
    assert stage.take(old, 5000.0) == (prep.MISSED, None)
    assert bridge.calls == [5000.0, 1000.0]


def test_a_decoder_that_stops_handing_in_does_not_starve_the_slot(stage_of):
    """Frames not handed in are seek leftovers -- a few. If they keep coming,
    the decoder's hook is gone and the slot computes on demand again."""
    bridge = _Recorder()
    stage = stage_of(bridge)
    first = _planes(0)
    stage.submit(first, 1000.0)
    assert stage.take(first, 1000.0)[0] == prep.READY
    outcomes = [stage.take(_planes(i), 1000.0 + i * FT)[0]
                for i in range(1, stage.MAX_ORPHANS + 3)]
    assert outcomes == ([prep.MISSED] * stage.MAX_ORPHANS
                        + [prep.READY, prep.READY])


def test_the_same_pts_with_other_pixels_is_not_the_same_frame(stage_of):
    bridge = _Recorder()
    stage = stage_of(bridge)
    first = _planes(1)
    stage.submit(first, 1000.0)
    _settle(stage, 1, bridge)
    other = _planes(2)
    assert stage.take(other, 1000.0) == (prep.READY, ("matte", 1000.0))
    assert bridge.calls == [1000.0, 1000.0], "recomputed for the other pixels"


def test_a_frame_without_pts_is_bridged_on_demand(stage_of):
    bridge = _Recorder()
    stage = stage_of(bridge)
    assert stage.submit(_planes(), -1.0) is False
    assert stage.submit(_planes(), float("nan")) is False
    assert stage.take(_planes(), -1.0) == (prep.READY, ("matte", -1.0))
    assert bridge.calls == [-1.0]


def test_a_failing_bridge_is_reported_to_the_slot(stage_of):
    def bridge(planes, pts):
        raise RuntimeError("boom")

    stage = stage_of(bridge)
    status, value = stage.take(_planes(), 1000.0)
    assert status == prep.FAILED and isinstance(value, RuntimeError)
    # The worker survived it.
    assert stage.alive
    assert stage.take(_planes(), 1000.0 + FT)[0] == prep.FAILED


def test_a_stalled_bridge_costs_the_slot_a_bounded_wait(stage_of):
    bridge = _Recorder()
    bridge.gate = threading.Event()
    stage = stage_of(bridge)
    started = time.perf_counter()
    assert stage.take(_planes(), 1000.0, timeout=0.05) == (prep.MISSED, None)
    assert time.perf_counter() - started < 0.5
    assert stage.status()["timeouts"] == 1
    bridge.gate.set()


def test_a_stopped_stage_tells_the_slot_to_compute_itself(stage_of):
    bridge = _Recorder()
    stage = stage_of(bridge)
    stage.stop()
    assert stage.alive is False
    assert stage.submit(_planes(), 1000.0) is False
    assert stage.take(_planes(), 1000.0) == (prep.UNAVAILABLE, None)
    assert bridge.calls == []


def test_ordered_calls_run_between_the_frames_they_were_posted_between(stage_of):
    order = []
    gate = threading.Event()

    def bridge(planes, pts):
        gate.wait(2.0)
        order.append(("frame", pts))

    stage = stage_of(bridge)
    stage.submit(_planes(1), 1000.0)
    stage.post(lambda: order.append(("step", 1)))
    stage.submit(_planes(2), 1000.0 + FT)
    stage.post(lambda: order.append(("step", 2)))
    last = _planes(3)
    stage.submit(last, 1000.0 + 2 * FT)
    gate.set()
    assert stage.take(last, 1000.0 + 2 * FT)[0] == prep.READY
    assert order == [("frame", 1000.0), ("step", 1),
                     ("frame", 1000.0 + FT), ("step", 2),
                     ("frame", 1000.0 + 2 * FT)]


def test_quiesced_waits_for_the_bridge_in_flight_and_discards_the_rest(stage_of):
    bridge = _Recorder()
    bridge.gate = threading.Event()
    stage = stage_of(bridge)
    stage.submit(_planes(1), 1000.0)
    stage.submit(_planes(2), 1000.0 + FT)
    deadline = time.monotonic() + 2.0
    while not bridge.threads and time.monotonic() < deadline:
        time.sleep(0.002)                    # the first bridge call is in flight

    entered = threading.Event()
    inside = []

    def reset():
        with stage.quiesced():
            inside.append(list(bridge.calls))
            entered.set()
            time.sleep(0.05)
            inside.append(list(bridge.calls))

    resetter = threading.Thread(target=reset)
    resetter.start()
    assert not entered.wait(0.05), "the reset overlapped a bridge call"
    bridge.gate.set()
    resetter.join(2.0)
    # In flight finished first; the queued frame was discarded, and no bridge
    # call ran while the state was being changed.
    assert inside == [[1000.0], [1000.0]]
    # Both results are gone: the state they were computed against is.
    newer = _planes(3)
    assert stage.take(newer, 1000.0 + 2 * FT)[0] == prep.READY
    assert bridge.calls == [1000.0, 1000.0 + 2 * FT]


def test_quiesced_from_the_bridge_itself_neither_blocks_nor_flushes(stage_of):
    seen = []

    def bridge(planes, pts):
        with stage.quiesced():
            seen.append(pts)
        return pts

    stage = stage_of(bridge)
    a, b = _planes(1), _planes(2)
    stage.submit(a, 1000.0)
    stage.submit(b, 1000.0 + FT)
    assert stage.take(a, 1000.0) == (prep.READY, 1000.0)
    assert stage.take(b, 1000.0 + FT) == (prep.READY, 1000.0 + FT)
    assert stage.status()["flushes"] == 0


# ------------------------------------------------- the player's matte bridge

SRC_W, SRC_H = 192, 144
MATTE_W, MATTE_H = 96, 72


def _scene(index):
    """A textured background with a bright square moving 2 px per frame."""
    rng = np.random.default_rng(7)
    base = rng.integers(40, 90, (SRC_H, SRC_W), dtype=np.uint8)
    y = base.copy()
    x0 = 40 + 2 * index
    y[50:100, x0:x0 + 44] = 210
    uv = np.full((SRC_H // 2, SRC_W // 2), 128, np.uint8)
    alpha = np.zeros((MATTE_H, MATTE_W), np.uint8)
    alpha[25:50, x0 // 2:x0 // 2 + 22] = 255
    return (y, uv, uv), alpha


class _Service:
    """A deterministic stand-in for the matting worker: the matte of a frame
    becomes available `latency` submitted frames later."""

    running = True

    def __init__(self, latency=3, block=None):
        self.latency = latency
        self.block = block
        self.generation = 1
        self.sequence = 0
        self.log = []
        self._frames = []           # (pts, alpha) submitted in this generation
        self.stopped = False

    def reset(self, reason):
        self.log.append(("reset", reason))
        self.generation += 1
        self._frames = []

    def configure_media(self, fps=None, short_side=None):
        pass

    def submit_yuv(self, planes, pts):
        if self.block is not None:
            self.block.wait(2.0)
        self.log.append(("submit", pts))
        self._frames.append((pts, planes))
        return True

    def latest_for_pts(self, pts):
        if len(self._frames) <= self.latency:
            return None
        source_pts, planes = self._frames[-1 - self.latency]
        self.sequence = len(self._frames) - self.latency
        return MatteFrame(sequence=self.sequence, generation=self.generation,
                          pts_ms=source_pts, alpha=planes[3],
                          inference_ms=10.0, seeded=True, scene_cut=False)

    def stop(self, timeout=0.0):
        self.stopped = True

    def status(self):
        return {"state": "running"}


class _Surface:
    def __init__(self):
        self.mattes = []

    def set_synth3d_human_matte(self, frame):
        self.mattes.append(frame)


class _Player(Synth3DCoordinationMixin):
    def __init__(self, service):
        self._synth3d_active = True
        self._synth3d_matte_service = service
        self._synth3d_matte_advector = None
        self._synth3d_pending_cuts = []
        self._synth3d_matte_cut_seen_ms = -math.inf
        self._synth3d_matte_floor_pts_ms = -math.inf
        self._hevc_mode_active = True
        self.hevc_thread = SimpleNamespace(
            target_frame_time=FT / 1000.0, set_lookahead_enabled=lambda on: None,
            lookahead_scout=lambda: None)
        self.mvc_decoder_thread = None
        self.surfaces = [_Surface(), _Surface()]

    def _display_widgets(self):
        return self.surfaces


def _film(count=14):
    frames = []
    for index in range(count):
        planes, alpha = _scene(index)
        # The alpha rides with the planes so the fake service can "infer" it.
        frames.append(((planes[0], planes[1], planes[2], alpha),
                       1000.0 + index * FT))
    return frames


def _signature(matte):
    if matte is None:
        return None
    return (matte.generation, matte.sequence, round(matte.pts_ms, 3),
            matte.transport_revision, matte.transport_kind,
            matte.allow_contour, round(matte.tracking_confidence, 12),
            matte.alpha.tobytes(),
            None if matte.reliability is None else matte.reliability.tobytes())


def _play(player, frames, cut_at=None, prefeed=True):
    """Play `frames` the way the decoder and the frame slot do."""
    thread = player.hevc_thread
    out = []
    for index, (planes, pts) in enumerate(frames):
        if cut_at is not None and index == cut_at:
            if prefeed:
                player._synth3d_prefeed_cut(thread, pts)       # decoder thread
            else:
                player._synth3d_note_cut_boundary(pts)
        if prefeed:
            player._synth3d_prefeed_matte(thread, planes, pts)   # decoder thread
        out.append(player._synth3d_human_matte_for_frame(planes, pts))
    return out


@pytest.fixture
def player_of(monkeypatch):
    players = []

    def make(service, staged=True):
        monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PREP", "1" if staged else "0")
        player = _Player(service)
        player._synth3d_start_matte_prep()
        stage = getattr(player, "_synth3d_matte_stage", None)
        if stage is not None:
            # These tests play their frames as fast as the bridge allows, far
            # ahead of their timestamps: the presentation clock the stage
            # samples means nothing here, and must not decide which frames
            # are worth starting (see the deadline tests for that rule).
            stage.CLOCK_HORIZON_S = 0.0
        players.append(player)
        return player

    yield make
    for player in players:
        stage = getattr(player, "_synth3d_matte_stage", None)
        if stage is not None:
            stage.stop()


def test_the_rollback_switch_keeps_the_bridge_in_the_frame_slot(player_of):
    player = player_of(_Service(), staged=False)
    assert getattr(player, "_synth3d_matte_stage", None) is None
    planes, pts = _film(1)[0]
    player._synth3d_human_matte_for_frame(planes, pts)
    assert player._synth3d_matte_service.log == [("submit", pts)]


def test_the_stage_is_started_once(player_of):
    player = player_of(_Service())
    stage = player._synth3d_matte_stage
    assert stage is not None and stage.alive
    assert player._synth3d_start_matte_prep() is stage


@pytest.mark.parametrize("cut_at", [None, 7])
def test_prepared_mattes_are_the_frame_slot_mattes_bit_for_bit(player_of, cut_at):
    """The whole point: same calls, same order, same pixels -- a different
    thread, earlier."""
    frames = _film()
    reference = player_of(_Service(), staged=False)
    expected = _play(reference, frames, cut_at=cut_at, prefeed=False)

    staged = player_of(_Service())
    got = _play(staged, frames, cut_at=cut_at, prefeed=True)

    assert [m is not None for m in expected].count(True) >= 4, \
        "the scenario must actually transport mattes"
    assert any(m is not None and m.transport_revision for m in expected)
    assert [_signature(m) for m in got] == [_signature(m) for m in expected]
    assert staged._synth3d_matte_service.log == \
        reference._synth3d_matte_service.log
    assert staged._synth3d_matte_floor_pts_ms == \
        reference._synth3d_matte_floor_pts_ms
    status = staged._synth3d_matte_stage.status()
    assert status["prefed"] == len(frames) and status["direct"] == 0
    assert status["missed"] == 0 and status["failed"] == 0


def test_the_bridge_leaves_the_interface_thread(player_of):
    player = player_of(_Service())
    seen = set()
    real = MatteAdvector.note_frame

    class _Spy(MatteAdvector):
        def note_frame(self, *args, **kwargs):
            seen.add(threading.get_ident())
            return real(self, *args, **kwargs)

    player._synth3d_matte_advector = _Spy()
    _play(player, _film(4))
    assert seen and threading.get_ident() not in seen


def test_a_boundary_known_only_to_the_decoder_resets_the_epoch_at_t0(player_of):
    """HEVC confirms a cut one frame ahead and prepares T0 in the same loop
    iteration: the queued signal cannot reach the interface thread in time."""
    service = _Service()
    player = player_of(service)
    frames = _film(10)
    cut_pts = frames[6][1]
    mattes = _play(player, frames, cut_at=6)

    resets = [entry for entry in service.log if entry[0] == "reset"]
    assert resets == [("reset", f"shot boundary @{cut_pts:.3f} ms")]
    # T0 is submitted to the NEW generation: the reset precedes it.
    assert service.log.index(resets[0]) < service.log.index(("submit", cut_pts))
    assert service.log.index(resets[0]) > service.log.index(
        ("submit", frames[5][1]))
    assert mattes[5] is not None and mattes[6] is None
    assert player._synth3d_matte_floor_pts_ms == cut_pts
    # The queued signal then reports the same boundary: one epoch, not two.
    assert player._synth3d_note_cut_boundary(cut_pts) is False


def test_early_matte_observation_cannot_cross_pending_cut_or_recycled_thread(player_of):
    service = _Service()
    service.generation = 7
    calls = []
    service.offer_ahead = lambda planes, pts, gen: calls.append((pts, gen)) or True
    player = player_of(service)
    player._synth3d_temporal_fill = True
    thread = player.hevc_thread
    player._synth3d_prefeed_cut(thread, 1100.)
    observe = player._synth3d_observe_matte_ahead
    assert observe(thread, _planes(), 1050.)
    assert not observe(thread, _planes(), 1100.)
    assert not observe(thread, _planes(), 1200.)
    assert not observe(object(), _planes(), 1050.)
    assert calls == [(1050., 7)]


def test_surfaces_are_cleared_by_the_interface_thread_when_it_reaches_t0(player_of):
    service = _Service()
    player = player_of(service)
    frames = _film(8)
    thread = player.hevc_thread
    for planes, pts in frames[:6]:
        player._synth3d_prefeed_matte(thread, planes, pts)
        player._synth3d_human_matte_for_frame(planes, pts)
    for surface in player.surfaces:
        surface.mattes.clear()

    # T0 is prepared ahead: the epoch advances on the stage's thread ...
    planes, pts = frames[6]
    player._synth3d_prefeed_cut(thread, pts)
    player._synth3d_prefeed_matte(thread, planes, pts)
    deadline = time.monotonic() + 2.0
    while ("submit", pts) not in service.log and time.monotonic() < deadline:
        time.sleep(0.002)                     # the bridge is past the reset
    assert service.log[-2][0] == "reset"
    # ... which never touches a surface.
    assert all(surface.mattes == [] for surface in player.surfaces)

    assert player._synth3d_human_matte_for_frame(planes, pts) is None
    assert all(surface.mattes == [None] for surface in player.surfaces)
    # Once: the next frame does not clear again.
    planes, pts = frames[7]
    player._synth3d_human_matte_for_frame(planes, pts)
    assert all(surface.mattes == [None] for surface in player.surfaces)


def test_a_seek_never_overlaps_a_bridge_call(player_of):
    """Without exclusivity the bridge in flight could write the pre-seek shot
    floor back AFTER the seek cleared it, and every matte would be rejected
    until playback passed the old position again."""
    gate = threading.Event()
    service = _Service(block=gate)
    player = player_of(service)
    frames = _film(4)
    thread = player.hevc_thread
    cut_planes, cut_pts = frames[0]
    player._synth3d_prefeed_cut(thread, cut_pts)
    player._synth3d_prefeed_matte(thread, cut_planes, cut_pts)
    deadline = time.monotonic() + 2.0
    while not service.log and time.monotonic() < deadline:
        time.sleep(0.002)                     # the bridge is past the cut reset
    assert service.log == [("reset", f"shot boundary @{cut_pts:.3f} ms")]
    assert player._synth3d_matte_floor_pts_ms == cut_pts

    done = threading.Event()

    def seek():
        player._synth3d_notify_seek_widgets()
        done.set()

    seeker = threading.Thread(target=seek)
    seeker.start()
    assert not done.wait(0.05), "the seek reset ran inside a bridge call"
    gate.set()
    seeker.join(2.0)
    assert done.is_set()
    assert service.log[-1] == ("reset", "media seek")
    assert player._synth3d_pending_cuts == []
    assert player._synth3d_matte_floor_pts_ms == -math.inf
    assert player._synth3d_matte_cut_seen_ms == -math.inf
    # What was prepared before the seek is gone.
    assert player._synth3d_matte_stage.status()["queued"] == 0
    assert all(surface.mattes[-1] is None for surface in player.surfaces)


def test_frames_from_a_decoder_that_lost_the_session_are_ignored(player_of):
    service = _Service()
    player = player_of(service)
    planes, pts = _film(1)[0]
    stale = SimpleNamespace(set_lookahead_enabled=lambda on: None,
                            lookahead_scout=lambda: None)
    player._synth3d_prefeed_matte(stale, planes, pts)
    player._synth3d_prefeed_cut(stale, pts)
    assert player._synth3d_matte_stage.status()["prefed"] == 0
    assert player._synth3d_pending_cuts == []

    player._synth3d_active = False
    player._synth3d_prefeed_matte(player.hevc_thread, planes, pts)
    player._synth3d_prefeed_cut(player.hevc_thread, pts)
    assert player._synth3d_matte_stage.status()["prefed"] == 0
    assert player._synth3d_pending_cuts == []


def test_a_motion_step_reaches_the_advector_once_and_before_its_frame(player_of):
    service = _Service()
    player = player_of(service)
    player._native_signal_is_current = lambda: True
    order = []

    class _Spy(MatteAdvector):
        def note_hints(self, hints):
            order.append(("step", hints["pts_ms"]))

        def note_frame(self, y, pts, sample_peak=None):
            order.append(("frame", pts))

    player._synth3d_matte_advector = _Spy()
    planes, pts = _film(1)[0]
    hints = {"pts_ms": pts}
    player._synth3d_prefeed_matte(player.hevc_thread, planes, pts, hints)
    assert hints["matte_step_noted"] is True
    # The queued signal delivers the same dict to the interface afterwards.
    player._forward_motion_hints(hints)
    player._synth3d_human_matte_for_frame(planes, pts)
    assert order == [("step", pts), ("frame", pts)]

    # A decoder without the direct hook: the interface posts the step itself,
    # and the stage still applies it before the frame.
    order.clear()
    hookless = player_of(_Service())
    hookless._native_signal_is_current = lambda: True
    hookless._synth3d_matte_advector = _Spy()
    step = {"pts_ms": pts}
    hookless._forward_motion_hints(step)
    assert "matte_step_noted" not in step
    hookless._synth3d_human_matte_for_frame(planes, pts)
    assert order == [("step", pts), ("frame", pts)]


def test_a_bridge_failure_disables_matting_from_the_interface_thread(
        player_of, caplog):
    service = _Service()
    player = player_of(service)
    stage = player._synth3d_matte_stage

    def broken(planes, pts):
        raise RuntimeError("corrupt plane")

    service.submit_yuv = broken
    planes, pts = _film(1)[0]
    player._synth3d_prefeed_matte(player.hevc_thread, planes, pts)
    with caplog.at_level("ERROR"):
        assert player._synth3d_human_matte_for_frame(planes, pts) is None
    assert "frame bridge failed" in caplog.text
    assert service.stopped is True
    assert player._synth3d_matte_service is None
    assert player._synth3d_matte_stage is None and stage.alive is False


def test_stopping_matting_stops_the_stage_and_clears_the_surfaces(player_of):
    service = _Service()
    player = player_of(service)
    stage = player._synth3d_matte_stage
    frames = _film(6)
    _play(player, frames)
    player._synth3d_stop_human_matting()
    assert stage.alive is False and player._synth3d_matte_stage is None
    assert service.stopped is True
    assert all(surface.mattes[-1] is None for surface in player.surfaces)
    # The decoder keeps calling its hook for a moment: harmless.
    player._synth3d_prefeed_matte(player.hevc_thread, *frames[0])


def test_two_informers_on_two_threads_queue_a_boundary_once():
    host = SimpleNamespace(
        SYNTH3D_MAX_PENDING_CUTS=Synth3DCoordinationMixin.SYNTH3D_MAX_PENDING_CUTS)
    barrier = threading.Barrier(8)
    results = []

    def report():
        barrier.wait(2.0)
        for cut in (1000.0, 2000.0, 3000.0):
            results.append(
                Synth3DCoordinationMixin._synth3d_note_cut_boundary(host, cut))

    threads = [threading.Thread(target=report) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2.0)
    assert host._synth3d_pending_cuts == [1000.0, 2000.0, 3000.0]
    assert results.count(True) == 3


# ---------------------------------------------------------- decoder threads

def test_hevc_hands_the_boundary_to_the_stage_before_the_queued_signal():
    from sylc.hevc_decode_thread import HevcDecodeThread

    order = []
    scout = SimpleNamespace(cuts_published=0, last_published_cut_pts_ms=0.0)

    def push(luma, pts):
        if pts >= 2000.0:
            scout.cuts_published = 1
            scout.last_published_cut_pts_ms = 1958.3

    scout.push = push
    host = SimpleNamespace(
        _lookahead_enabled=True, _lookahead_scout=scout,
        matte_cut_hook=lambda pts: order.append(("hook", pts)),
        lookaheadCutReady=SimpleNamespace(
            emit=lambda pts: order.append(("signal", pts))))
    HevcDecodeThread._tap_lookahead(host, _planes(), 1958.3)
    HevcDecodeThread._tap_lookahead(host, _planes(), 2000.0)
    assert order == [("hook", 1958.3), ("signal", 1958.3)]


def test_a_failing_cut_hook_does_not_cost_the_boundary_signal():
    from sylc.hevc_decode_thread import HevcDecodeThread

    emitted = []
    scout = SimpleNamespace(cuts_published=0, last_published_cut_pts_ms=500.0)
    scout.push = lambda luma, pts: setattr(scout, "cuts_published", 1)

    def hook(pts):
        raise RuntimeError("stage gone")

    host = SimpleNamespace(
        _lookahead_enabled=True, _lookahead_scout=scout, matte_cut_hook=hook,
        lookaheadCutReady=SimpleNamespace(emit=emitted.append))
    HevcDecodeThread._tap_lookahead(host, _planes(), 541.7)
    assert emitted == [500.0]
    assert host.matte_cut_hook is None and host._lookahead_enabled is True


def test_hevc_does_not_hand_in_a_frame_it_is_not_going_to_present():
    from sylc.hevc_decode_thread import HevcDecodeThread

    handed = []
    thread = HevcDecodeThread()
    thread.matte_prefeed = lambda left, pts: handed.append(pts)
    planes = _planes()
    thread._prefeed_matte(planes, 1000.0)
    thread._prefeed_matte(planes, -1.0)             # no PTS: nothing to key on
    thread._seek_req = 5000.0
    thread._prefeed_matte(planes, 1041.7)           # decoded before the seek
    thread._seek_req = None
    thread._paused = True
    thread._prefeed_matte(planes, 1083.4)
    thread._paused = False
    thread._stop = True
    thread._prefeed_matte(planes, 1125.1)
    assert handed == [1000.0]


def test_hevc_does_not_hand_in_a_frame_already_too_late_to_be_shown():
    """While the player catches up, the stage is kept for the frames that will
    be presented: same threshold as the decoder's own late-drop decision."""
    from sylc.hevc_decode_thread import HevcDecodeThread

    handed = []
    thread = HevcDecodeThread()
    thread.matte_prefeed = lambda left, pts: handed.append(pts)
    thread.clock_offset_provider = lambda: 2000.0          # the audio clock
    planes = _planes()
    period = FT / 1000.0
    thread._prefeed_matte(planes, 2000.0 - 60.0, period)   # > 1.25 frame late
    thread._prefeed_matte(planes, 2000.0 - 40.0, period)   # late, still shown
    thread._prefeed_matte(planes, 2000.0 + 41.7, period)   # ahead: waits
    assert handed == [1960.0, 2041.7]
    # The viewer's A/V trim moves the frame's due time, hence the decision.
    thread._av_sync_offset_ms = 30.0
    thread._prefeed_matte(planes, 2000.0 - 60.0, period)
    assert handed[-1] == 1940.0


def test_a_failing_prefeed_never_reaches_the_decode_loop():
    from sylc.hevc_decode_thread import HevcDecodeThread

    thread = HevcDecodeThread()

    def prefeed(left, pts):
        raise RuntimeError("stage gone")

    thread.matte_prefeed = prefeed
    thread._prefeed_matte(_planes(), 1000.0)        # must not raise
    assert thread.matte_prefeed is None


class _Source:
    def __init__(self, frames):
        self._frames = iter(frames)
        self.failed = False

    def read_frame(self):
        return next(self._frames, None)

    def has_subtitle_data(self):
        return False


def test_hevc_run_hands_each_frame_in_after_its_successor_is_known():
    """T is handed to the stage once T+1 has been decoded and tapped -- so a
    cut AT T is already known -- and BEFORE T+2 is decoded: the bridge then
    has the whole frame period T waits, and overlaps the next decode."""
    from sylc.hevc_decode_thread import HevcDecodeThread

    rng = np.random.default_rng(3)
    uv = np.full((36, 64), 128, np.uint8)
    frames = [((rng.integers(0, 255, (72, 128), dtype=np.uint8), uv, uv),
               index * FT) for index in range(4)]
    order = []
    thread = HevcDecodeThread()
    thread.configure(_Source(frames), mode=None, half=False, inverted=False,
                     require_master_clock=False, bounded_delivery=False)
    thread.set_lookahead_enabled(True)
    real_tap = thread._tap_lookahead

    def tap(left, pts):
        order.append(("tap", round(float(pts), 1)))
        return real_tap(left, pts)

    thread._tap_lookahead = tap
    handed = {}

    def prefeed(left, pts):
        handed[round(pts, 1)] = left
        order.append(("prefeed", round(pts, 1)))

    thread.matte_prefeed = prefeed
    emitted = {}

    def on_frame(left, right, pts):
        emitted[round(float(pts), 1)] = left
        order.append(("frame", round(float(pts), 1)))

    thread.frameYUVTimedReady.connect(on_frame)
    thread.run()

    pts = [round(index * FT, 1) for index in range(4)]
    for index, value in enumerate(pts):
        assert order.index(("prefeed", value)) < order.index(("frame", value))
        if index + 1 < len(pts):
            assert order.index(("tap", pts[index + 1])) < \
                order.index(("prefeed", value))
        if index + 2 < len(pts):
            assert order.index(("prefeed", value)) < \
                order.index(("tap", pts[index + 2]))
            # ... and T+2 is decoded while T waits, not after it is shown.
            assert order.index(("tap", pts[index + 2])) < \
                order.index(("frame", value))
        # The very planes the frame slot will receive.
        assert handed[value] is emitted[value]
    assert [event for event in order if event[0] == "prefeed"] == \
        [("prefeed", value) for value in pts]


def test_h264_hands_the_step_then_the_frame_before_any_signal():
    from sylc.mvc_decoder import MVCDecoderThread

    order = []
    quiet = SimpleNamespace(emit=lambda *args: None)
    hints = {"blocks_w": 1}

    def prefeed(left, pts, step):
        order.append(("prefeed", pts, step is hints, step.get("pts_ms")))

    decoder = SimpleNamespace(
        _cleanup_in_progress=False, frame_count=1, presentation_queue=[],
        _display_widget=object(), frameReady=quiet, frameYUVReady=quiet,
        frameTimestampReady=quiet, matte_prefeed=prefeed,
        motionHintsReady=SimpleNamespace(
            emit=lambda step: order.append(("hints-signal",))),
        frameYUVTimedReady=SimpleNamespace(
            emit=lambda left, right, pts: order.append(("frame-signal", pts))))
    planes = _planes()
    MVCDecoderThread._emit_single_frame(
        decoder, {"left": planes, "right": planes, "timestamp": 12.5,
                  "motion_hints": hints})
    assert order == [("prefeed", 12500.0, True, 12500.0), ("hints-signal",),
                     ("frame-signal", 12500.0)]

    # A frame without PTS has nothing to be keyed on: not handed in.
    order.clear()
    MVCDecoderThread._emit_single_frame(
        decoder, {"left": planes, "right": planes})
    assert order == [("frame-signal", -1.0)]


def test_the_player_installs_the_hooks_on_a_decoder_thread():
    from sylc.native_decoder_mixin import NativeDecoderMixin

    calls = []
    player = SimpleNamespace(
        _synth3d_prefeed_matte=lambda thread, left, pts, hints=None:
            calls.append(("frame", thread, pts, hints)),
        _synth3d_prefeed_cut=lambda thread, pts:
            calls.append(("cut", thread, pts)))
    hevc = SimpleNamespace(matte_prefeed=None, matte_cut_hook=None)
    NativeDecoderMixin._install_matte_prefeed(player, hevc)
    hevc.matte_cut_hook(958.3)
    hevc.matte_prefeed("planes", 1000.0)
    assert calls == [("cut", hevc, 958.3), ("frame", hevc, 1000.0, None)]

    # H.264 learns its boundaries 12 frames early, through the interface.
    h264 = SimpleNamespace(matte_prefeed=None)
    NativeDecoderMixin._install_matte_prefeed(player, h264)
    h264.matte_prefeed("planes", 2000.0, {"step": 1})
    assert calls[-1] == ("frame", h264, 2000.0, {"step": 1})
    assert not hasattr(h264, "matte_cut_hook")

    # A host without 2D->3D coordination: nothing installed, nothing raised.
    bare = SimpleNamespace(matte_prefeed=None)
    NativeDecoderMixin._install_matte_prefeed(SimpleNamespace(), bare)
    assert bare.matte_prefeed is None


def test_the_rollback_switch_leaves_the_decoder_untouched(monkeypatch):
    from sylc.native_decoder_mixin import NativeDecoderMixin

    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PREP", "0")
    player = SimpleNamespace(
        _synth3d_prefeed_matte=lambda *args: None,
        _synth3d_prefeed_cut=lambda *args: None)
    hevc = SimpleNamespace(matte_prefeed=None, matte_cut_hook=None)
    NativeDecoderMixin._install_matte_prefeed(player, hevc)
    assert hevc.matte_prefeed is None and hevc.matte_cut_hook is None


def test_without_the_hook_hevc_keeps_its_one_frame_lead():
    """No matte preparation (rollback, or a host that never installs it): the
    decoder's look-ahead is exactly what it was."""
    from sylc.hevc_decode_thread import HevcDecodeThread

    rng = np.random.default_rng(3)
    uv = np.full((36, 64), 128, np.uint8)
    frames = [((rng.integers(0, 255, (72, 128), dtype=np.uint8), uv, uv),
               index * FT) for index in range(4)]
    order = []
    thread = HevcDecodeThread()
    thread.configure(_Source(frames), mode=None, half=False, inverted=False,
                     require_master_clock=False, bounded_delivery=False)
    thread.set_lookahead_enabled(True)
    real_tap = thread._tap_lookahead
    thread._tap_lookahead = lambda left, pts: (
        order.append(("tap", round(float(pts), 1))), real_tap(left, pts))[1]
    thread.frameYUVTimedReady.connect(
        lambda left, right, pts: order.append(("frame", round(float(pts), 1))))
    thread.run()
    pts = [round(index * FT, 1) for index in range(4)]
    assert order == [("tap", pts[0]), ("tap", pts[1]), ("frame", pts[0]),
                     ("tap", pts[2]), ("frame", pts[1]),
                     ("tap", pts[3]), ("frame", pts[2]), ("frame", pts[3])]


# ------------------------------------------------- a late matte costs no frame
# 2026-12-04, measured on the projector: where the matte is applied the bridge
# takes a whole frame period. The frame slot waited for it, the HEVC decoder
# dropped the next frame -- already handed in -- and the stage ran two bridges
# per frame shown: half cadence for as long as the matte was applied.

def _started(bridge, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not bridge.threads and time.monotonic() < deadline:
        time.sleep(0.002)
    assert bridge.threads, "the worker never took the frame"


def test_a_frame_handed_in_ahead_is_awaited_for_a_bounded_time(stage_of):
    bridge = _Recorder()
    bridge.gate = threading.Event()
    stage = stage_of(bridge)
    planes = _planes(1)
    stage.submit(planes, 1000.0)
    started = time.perf_counter()
    assert stage.take(planes, 1000.0, ahead_timeout=0.02) == (prep.MISSED, None)
    assert time.perf_counter() - started < 0.2, "far below the 250 ms wait"
    status = stage.status()
    assert status["gave_up"] == 1 and status["timeouts"] == 1
    assert status["missed"] == 1
    bridge.gate.set()


def test_a_result_that_is_ready_is_not_affected_by_the_bound(stage_of):
    bridge = _Recorder()
    stage = stage_of(bridge)
    planes = _planes(1)
    stage.submit(planes, 1000.0)
    _settle(stage, 1, bridge)
    assert stage.take(planes, 1000.0, ahead_timeout=0.0) == \
        (prep.READY, ("matte", 1000.0))
    assert stage.status()["gave_up"] == 0


def test_a_frame_asked_on_demand_keeps_the_long_wait(stage_of):
    """Its bridge only starts when the slot asks: there is nothing to be late
    against, and the slot has always waited for that one."""
    bridge = _Recorder(cost_s=0.06)
    stage = stage_of(bridge)
    assert stage.take(_planes(), 1000.0, ahead_timeout=0.005) == \
        (prep.READY, ("matte", 1000.0))
    status = stage.status()
    assert status["direct"] == 1 and status["gave_up"] == 0
    assert status["skipped"] == 0


def test_giving_up_skips_to_the_newest_frame(stage_of):
    bridge = _Recorder()
    bridge.gate = threading.Event()
    stage = stage_of(bridge)
    frames = [(_planes(i), 1000.0 + i * FT) for i in range(4)]
    stage.submit(*frames[0])
    _started(bridge)                         # frame 0 is in the bridge
    for planes, pts in frames[1:]:
        assert stage.submit(planes, pts)

    assert stage.take(*frames[0], ahead_timeout=0.01) == (prep.MISSED, None)
    status = stage.status()
    assert status["gave_up"] == 1 and status["skipped"] == 2
    assert status["queued"] == 1, "only the newest frame is still to run"

    bridge.gate.set()
    # The skipped frames answer at once, without a matte...
    started = time.perf_counter()
    assert stage.take(*frames[1]) == (prep.MISSED, None)
    assert stage.take(*frames[2]) == (prep.MISSED, None)
    assert time.perf_counter() - started < 0.1
    # ... and the newest one is on time again.
    assert stage.take(*frames[3]) == (prep.READY, ("matte", frames[3][1]))
    assert bridge.calls == [frames[0][1], frames[3][1]]
    assert stage.status()["gave_up"] == 1


def test_giving_up_on_a_frame_still_queued_drops_it_too(stage_of):
    """The frame the slot stopped waiting for had not even started: running
    it now would serve nobody."""
    bridge = _Recorder()
    bridge.gate = threading.Event()
    stage = stage_of(bridge)
    frames = [(_planes(i), 1000.0 + i * FT) for i in range(3)]
    stage.submit(*frames[0])
    _started(bridge)
    stage.submit(*frames[1])                 # frame 0 is never collected

    assert stage.take(*frames[1], ahead_timeout=0.01) == (prep.MISSED, None)
    assert stage.status()["skipped"] == 1 and stage.status()["queued"] == 0
    bridge.gate.set()
    stage.submit(*frames[2])
    assert stage.take(*frames[2]) == (prep.READY, ("matte", frames[2][1]))
    assert bridge.calls == [frames[0][1], frames[2][1]]


def test_ordered_calls_survive_a_catch_up_in_their_order(stage_of):
    order = []
    gate = threading.Event()
    entered = threading.Event()

    def bridge(planes, pts):
        entered.set()
        gate.wait(2.0)
        order.append(("frame", pts))
        return pts

    stage = stage_of(bridge)
    first, middle, last = _planes(1), _planes(2), _planes(3)
    stage.submit(first, 1000.0)
    assert entered.wait(2.0)
    stage.post(lambda: order.append(("step", 1)))
    stage.submit(middle, 1000.0 + FT)
    stage.post(lambda: order.append(("step", 2)))
    stage.submit(last, 1000.0 + 2 * FT)

    assert stage.take(first, 1000.0, ahead_timeout=0.01) == (prep.MISSED, None)
    gate.set()
    assert stage.take(last, 1000.0 + 2 * FT) == (prep.READY, 1000.0 + 2 * FT)
    assert order == [("frame", 1000.0), ("step", 1), ("step", 2),
                     ("frame", 1000.0 + 2 * FT)]


def test_the_wait_budget_is_a_share_of_the_frame_period_for_hevc_only(
        monkeypatch):
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PACING", raising=False)
    player = _Player(_Service())
    budget = player._synth3d_matte_wait_budget()
    assert budget == pytest.approx(0.30 * 1001.0 / 24000.0, rel=1e-3)

    player.hevc_thread.target_frame_time = 1.0 / 120.0
    assert player._synth3d_matte_wait_budget() == pytest.approx(0.004)
    player.hevc_thread.target_frame_time = None          # not known yet
    assert player._synth3d_matte_wait_budget() == pytest.approx(0.30 / 24.0)
    player.hevc_thread = None
    assert player._synth3d_matte_wait_budget() == pytest.approx(0.30 / 24.0)

    # The other decoders queue their frames: they keep the wait they had.
    player._hevc_mode_active = False
    assert player._synth3d_matte_wait_budget() is None
    player._hevc_mode_active = True
    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PACING", "0")
    assert player._synth3d_matte_wait_budget() is None


class _AskedStage:
    def __init__(self):
        self.asked = []

    def take(self, *args, **kwargs):
        self.asked.append((len(args), dict(kwargs)))
        return prep.MISSED, None


def test_the_frame_slot_states_its_budget_only_when_it_has_one(monkeypatch):
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PACING", raising=False)
    player = _Player(_Service())
    stage = player._synth3d_matte_stage = _AskedStage()
    planes, pts = _film(1)[0]

    assert player._synth3d_human_matte_for_frame(planes, pts) is None
    assert stage.asked[-1][0] == 2
    assert stage.asked[-1][1] == {
        "ahead_timeout": pytest.approx(0.30 * 1001.0 / 24000.0, rel=1e-3)}

    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PACING", "0")
    player._synth3d_human_matte_for_frame(planes, pts)
    assert stage.asked[-1] == (2, {}), "the call it always made"
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PACING")
    player._hevc_mode_active = False
    player._synth3d_human_matte_for_frame(planes, pts)
    assert stage.asked[-1] == (2, {})


def test_a_bridge_running_late_no_longer_holds_the_frame_slot(player_of,
                                                             monkeypatch):
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PACING", raising=False)
    block = threading.Event()
    service = _Service(block=block)
    player = player_of(service)
    planes, pts = _film(1)[0]
    player._synth3d_prefeed_matte(player.hevc_thread, planes, pts)
    try:
        started = time.perf_counter()
        assert player._synth3d_human_matte_for_frame(planes, pts) is None
        assert time.perf_counter() - started < 0.15
        assert player._synth3d_matte_stage.status()["gave_up"] == 1
        # Guidance is missing for one frame; matting itself is untouched.
        assert player._synth3d_matte_service is service
        assert service.stopped is False
    finally:
        block.set()


def test_the_rollback_switch_restores_the_long_wait(player_of, monkeypatch):
    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PACING", "0")
    block = threading.Event()
    player = player_of(_Service(block=block))
    planes, pts = _film(1)[0]
    player._synth3d_prefeed_matte(player.hevc_thread, planes, pts)
    try:
        started = time.perf_counter()
        assert player._synth3d_human_matte_for_frame(planes, pts) is None
        assert time.perf_counter() - started >= 0.2
        assert player._synth3d_matte_stage.status()["gave_up"] == 0
    finally:
        block.set()


class _LendingService(_Service):
    accepts_borrowed_planes = True

    def submit_yuv(self, planes, pts, sample_peak=None, *, borrow=False):
        self.log.append(("borrow", bool(borrow)))
        return _Service.submit_yuv(self, planes, pts)


def test_the_bridge_lends_hevc_planes_and_nothing_else(monkeypatch):
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PACING", raising=False)
    frames = _film(3)

    def lent(player):
        player._synth3d_matte_service.log.clear()
        planes, pts = frames.pop(0)
        Synth3DCoordinationMixin._synth3d_matte_bridge(player, planes, pts)
        return [entry[1] for entry in player._synth3d_matte_service.log
                if entry[0] == "borrow"]

    player = _Player(_LendingService())
    assert lent(player) == [True]
    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PACING", "0")
    assert lent(player) == [False]
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PACING")
    player._hevc_mode_active = False         # frames from a recycled pool
    assert lent(player) == [False]

    # A service that does not know the keyword is called as it always was.
    plain = _Player(_Service())
    planes, pts = _film(1)[0]
    Synth3DCoordinationMixin._synth3d_matte_bridge(plain, planes, pts)
    assert plain._synth3d_matte_service.log == [("submit", pts)]


def _hevc_order(count):
    from sylc.hevc_decode_thread import HevcDecodeThread

    rng = np.random.default_rng(3)
    uv = np.full((36, 64), 128, np.uint8)
    frames = [((rng.integers(0, 255, (72, 128), dtype=np.uint8), uv, uv),
               index * FT) for index in range(count)]
    order, handed, emitted = [], {}, {}
    thread = HevcDecodeThread()
    thread.configure(_Source(frames), mode=None, half=False, inverted=False,
                     require_master_clock=False, bounded_delivery=False)
    thread.set_lookahead_enabled(True)
    real_tap = thread._tap_lookahead

    def tap(left, pts):
        order.append(("tap", round(float(pts), 1)))
        return real_tap(left, pts)

    def prefeed(left, pts):
        handed[round(pts, 1)] = left
        order.append(("prefeed", round(pts, 1)))

    def on_frame(left, right, pts):
        emitted[round(float(pts), 1)] = left
        order.append(("frame", round(float(pts), 1)))

    thread._tap_lookahead = tap
    thread.matte_prefeed = prefeed
    thread.frameYUVTimedReady.connect(on_frame)
    thread.run()
    return order, handed, emitted, [round(i * FT, 1) for i in range(count)]


def test_hevc_hands_a_frame_in_two_periods_before_it_is_shown(monkeypatch):
    """T+1 goes to the stage while T is still waiting for its own
    presentation time -- as soon as T+2 has been decoded and tapped, so that
    a cut AT T+1 is known first. The bridge then has two frame periods."""
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PACING", raising=False)
    order, handed, emitted, pts = _hevc_order(6)

    for index, value in enumerate(pts):
        assert handed[value] is emitted[value], "the planes the slot receives"
        if index + 1 < len(pts):
            assert order.index(("tap", pts[index + 1])) < \
                order.index(("prefeed", value))
            assert order.index(("prefeed", pts[index + 1])) < \
                order.index(("frame", value)), "two periods of lead"
    # Each frame once, in presentation order: an older PTS handed again would
    # be taken for a seek by the stage.
    assert [event for event in order if event[0] == "prefeed"] == \
        [("prefeed", value) for value in pts]
    assert [event for event in order if event[0] == "frame"] == \
        [("frame", value) for value in pts]


def test_the_rollback_switch_restores_the_one_period_lead(monkeypatch):
    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PACING", "0")
    order, handed, emitted, pts = _hevc_order(6)
    for index, value in enumerate(pts):
        assert order.index(("prefeed", value)) < order.index(("frame", value))
        if index + 1 < len(pts):
            assert order.index(("frame", value)) < \
                order.index(("prefeed", pts[index + 1]))
    assert [event for event in order if event[0] == "prefeed"] == \
        [("prefeed", value) for value in pts]


def test_a_frame_the_stage_refused_is_offered_again_at_its_turn():
    """_prefeed_matte answers whether the stage took the frame (paused, a
    seek pending, already too late: it did not). Only a frame that was taken
    is remembered as handed in."""
    from sylc.hevc_decode_thread import HevcDecodeThread

    handed = []
    thread = HevcDecodeThread()
    thread.matte_prefeed = lambda left, pts: handed.append(pts)
    planes = _planes()
    assert thread._prefeed_matte(planes, 1000.0) is True
    thread._paused = True
    assert thread._prefeed_matte(planes, 1041.7) is False
    thread._paused = False
    assert thread._prefeed_matte(planes, 1041.7) is True
    assert thread._prefeed_matte(planes, -1.0) is False
    thread.matte_prefeed = None
    assert thread._prefeed_matte(planes, 1083.4) is False
    assert handed == [1000.0, 1041.7]


# ------------------------------------------- no work on a frame out of reach
# 2026-12-04, stress run on the projector (bridge lengthened by 30 ms when a
# matte comes out): the bounded wait alone kept the cadence better than
# before, but the worker kept starting frames whose turn came before their
# bridge could finish -- 63 results arrived late in 30 s, and the passage was
# shown almost without matte.

class _Costly:
    """A bridge whose cost is set per frame."""

    def __init__(self):
        self.cost_s = 0.0
        self.calls = []

    def __call__(self, planes, pts):
        if self.cost_s:
            time.sleep(self.cost_s)
        self.calls.append(pts)
        return ("matte", pts)


BUDGET = 0.0125                 # what the HEVC frame slot allows at 24 fps


def _hand_in(stage, planes, pts, timeout=2.0):
    """Hand a frame in and let the worker deal with it (run it or turn it
    away) before the slot asks: what the decoder's lead gives in playback."""
    assert stage.submit(planes, pts)
    job = stage._jobs[pts]
    deadline = time.monotonic() + timeout
    while not job.done and time.monotonic() < deadline:
        time.sleep(0.001)
    assert job.done


def _learn_cost(stage, bridge, cost_s, pts=1000.0):
    """One frame, bridged in `cost_s` and collected: the stage now knows what
    a bridge costs and which frame is on screen."""
    planes = _planes(9)
    bridge.cost_s = cost_s
    _hand_in(stage, planes, pts)
    assert stage.take(planes, pts, ahead_timeout=BUDGET)[0] == prep.READY


def test_a_frame_due_before_its_bridge_could_finish_is_not_started(stage_of):
    bridge = _Costly()
    stage = stage_of(bridge)
    _learn_cost(stage, bridge, 0.08)

    near = _planes(1)                       # due in one frame period: 41.7 ms
    started = time.perf_counter()
    _hand_in(stage, near, 1000.0 + FT)
    assert time.perf_counter() - started < 0.05, "turned away, not bridged"
    assert stage.take(near, 1000.0 + FT, ahead_timeout=BUDGET) == \
        (prep.MISSED, None)
    assert bridge.calls == [1000.0]
    status = stage.status()
    assert status["outpaced"] == 1 and status["gave_up"] == 0
    assert status["timeouts"] == 0, "the slot did not wait for it"

    far = _planes(2)                        # due in three more periods: 125 ms
    _hand_in(stage, far, 1000.0 + 4 * FT)
    assert stage.take(far, 1000.0 + 4 * FT, ahead_timeout=BUDGET) == \
        (prep.READY, ("matte", 1000.0 + 4 * FT))
    assert stage.status()["outpaced"] == 1


def test_a_frame_within_reach_is_started_as_always(stage_of):
    bridge = _Costly()
    stage = stage_of(bridge)
    _learn_cost(stage, bridge, 0.01)
    planes = _planes(1)
    _hand_in(stage, planes, 1000.0 + FT)
    assert stage.take(planes, 1000.0 + FT, ahead_timeout=BUDGET) == \
        (prep.READY, ("matte", 1000.0 + FT))
    assert stage.status()["outpaced"] == 0


def test_a_frame_already_awaited_is_started_if_the_wait_covers_it(stage_of):
    """The worker reaches a frame the slot is already asking for: worth
    starting only if it fits in what the slot is willing to wait."""
    bridge = _Costly()
    stage = stage_of(bridge)
    _learn_cost(stage, bridge, 0.002)
    gate = threading.Event()
    stage.post(gate.wait)                    # hold the worker
    quick = _planes(1)
    stage.submit(quick, 1000.0 + FT)
    threading.Timer(0.02, gate.set).start()
    assert stage.take(quick, 1000.0 + FT, ahead_timeout=0.2)[0] == prep.READY

    _learn_cost(stage, bridge, 0.3, pts=2000.0)
    gate = threading.Event()
    stage.post(gate.wait)
    slow = _planes(2)
    stage.submit(slow, 2000.0 + FT)
    threading.Timer(0.02, gate.set).start()
    started = time.perf_counter()
    assert stage.take(slow, 2000.0 + FT, ahead_timeout=0.2) == \
        (prep.MISSED, None)
    assert time.perf_counter() - started < 0.15, "not bridged, not awaited"
    assert bridge.calls[-1] == 2000.0


def test_one_long_bridge_does_not_condemn_the_frames_after_it(stage_of):
    """The cost is learnt from bridges that run. A frame turned away lowers
    it, or a single stall would switch the matte off for good."""
    bridge = _Costly()
    stage = stage_of(bridge)
    _learn_cost(stage, bridge, 0.12)        # a cold start
    bridge.cost_s = 0.0
    outcomes = []
    for index in range(1, 9):
        planes = _planes(index)
        pts = 1000.0 + index * FT           # always one period ahead
        _hand_in(stage, planes, pts)
        outcomes.append(stage.take(planes, pts, ahead_timeout=BUDGET)[0])
    assert outcomes[0] == prep.MISSED
    assert prep.READY in outcomes
    first = outcomes.index(prep.READY)
    assert first <= 5 and outcomes[first:] == [prep.READY] * (8 - first)


def test_without_a_bounded_wait_every_frame_is_started(stage_of):
    """A caller that waits for its mattes (the other decoders, the rollback
    switch) gets every one of them, however long they take."""
    bridge = _Costly()
    stage = stage_of(bridge)
    planes = _planes(9)
    bridge.cost_s = 0.08
    stage.submit(planes, 1000.0)
    assert stage.take(planes, 1000.0)[0] == prep.READY
    near = _planes(1)
    stage.submit(near, 1000.0 + FT)
    assert stage.take(near, 1000.0 + FT) == (prep.READY, ("matte", 1000.0 + FT))
    assert stage.status()["outpaced"] == 0


def test_a_stale_presentation_clock_judges_no_frame(stage_of):
    """After a pause the last frame asked for says nothing about when the
    next one is due."""
    bridge = _Costly()
    stage = stage_of(bridge)
    stage.CLOCK_HORIZON_S = 0.02
    _learn_cost(stage, bridge, 0.08)
    time.sleep(0.05)
    planes = _planes(1)
    _hand_in(stage, planes, 1000.0 + FT)
    assert stage.take(planes, 1000.0 + FT, ahead_timeout=0.5)[0] == prep.READY
    assert stage.status()["outpaced"] == 0


def test_a_seek_forgets_the_presentation_clock(stage_of):
    bridge = _Costly()
    stage = stage_of(bridge)
    _learn_cost(stage, bridge, 0.08)
    stage.flush()
    planes = _planes(1)
    _hand_in(stage, planes, 5000.0)         # first frame of the new position
    assert stage.take(planes, 5000.0, ahead_timeout=0.5)[0] == prep.READY
    assert stage.status()["outpaced"] == 0


def test_a_frame_the_slot_asks_for_itself_is_never_turned_away(stage_of):
    bridge = _Costly()
    stage = stage_of(bridge)
    _learn_cost(stage, bridge, 0.08)
    stage.flush()                            # nothing handed in since
    planes = _planes(1)
    assert stage.take(planes, 1000.0 + FT, ahead_timeout=0.005) == \
        (prep.READY, ("matte", 1000.0 + FT))
    assert stage.status()["outpaced"] == 0


# ------------------------------------------- the matte's layout, computed once
# 2026-12-04: with a matte in use, each renderer spent about 5 ms of the
# frame slot turning the alpha into its texture layout -- the same result
# twice, 10 to 11 ms on the interface thread. The bridge now does it once.

def _matte(sequence=3, revision=0, reliability=False, shape=(12, 20)):
    alpha = np.full(shape, 200, np.uint8)
    return MatteFrame(
        sequence=sequence, generation=2, pts_ms=1000.0, alpha=alpha,
        inference_ms=10.0, seeded=True, scene_cut=False,
        transport_revision=revision,
        reliability=np.full(shape, 90, np.uint8) if reliability else None)


@pytest.fixture
def packer(monkeypatch):
    """A stand-in for the native layout function, counting its calls."""
    calls = []

    def pack(alpha, reliability=None):
        calls.append((alpha, reliability))
        out = np.empty(alpha.shape + (4,), np.uint8)
        out[..., 0] = alpha
        out[..., 1:] = 7 if reliability is None else 9
        return out

    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PREPACK", raising=False)
    monkeypatch.setattr(Synth3DCoordinationMixin, "_synth3d_matte_packer",
                        staticmethod(lambda: pack))
    pack.calls = calls
    return pack


def test_the_bridge_hands_out_the_matte_with_its_layout(packer):
    host = SimpleNamespace()
    matte = _matte(reliability=True)
    out = Synth3DCoordinationMixin._synth3d_prepack_matte(host, matte)
    assert out is not matte and matte.packed is None, "the input is untouched"
    assert out.packed.shape == (12, 20, 4) and out.packed.dtype == np.uint8
    assert out.packed.flags.writeable is False
    assert packer.calls[0][0] is matte.alpha
    assert packer.calls[0][1] is matte.reliability
    # Everything else is the matte it was given.
    assert _signature(out) == _signature(matte)
    assert out.alpha is matte.alpha and out.reliability is matte.reliability

    plain = Synth3DCoordinationMixin._synth3d_prepack_matte(host, _matte(4))
    assert len(packer.calls[1]) == 2 and packer.calls[1][1] is None
    assert plain.packed is not None


def test_a_matte_serving_several_frames_is_laid_out_once(packer):
    host = SimpleNamespace()
    matte = _matte()
    first = Synth3DCoordinationMixin._synth3d_prepack_matte(host, matte)
    again = Synth3DCoordinationMixin._synth3d_prepack_matte(host, matte)
    assert len(packer.calls) == 1 and again.packed is first.packed
    # Already laid out: handed back as it is.
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(host, first) is first
    assert len(packer.calls) == 1

    # Another transport of the same network matte is another picture.
    moved = _matte(revision=1041)
    out = Synth3DCoordinationMixin._synth3d_prepack_matte(host, moved)
    assert len(packer.calls) == 2 and out.packed is not first.packed
    # Same key, other pixels (a restart of the numbering): never the old one.
    other = _matte(revision=1041)
    out = Synth3DCoordinationMixin._synth3d_prepack_matte(host, other)
    assert len(packer.calls) == 3


def test_without_a_layout_function_the_matte_is_left_as_it_is(monkeypatch):
    monkeypatch.delenv("SYLC_SYNTH3D_MATTE_PREPACK", raising=False)
    monkeypatch.setattr(Synth3DCoordinationMixin, "_synth3d_matte_packer",
                        staticmethod(lambda: None))
    matte = _matte()
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(
        SimpleNamespace(), matte) is matte
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(
        SimpleNamespace(), None) is None


def test_the_rollback_switch_leaves_the_layout_to_the_renderers(packer,
                                                               monkeypatch):
    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_PREPACK", "0")
    matte = _matte()
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(
        SimpleNamespace(), matte) is matte
    assert packer.calls == []


def test_a_matte_the_layout_cannot_take_is_left_as_it_is(packer, monkeypatch):
    host = SimpleNamespace()
    floats = MatteFrame(1, 2, 1000.0, np.zeros((4, 4), np.float32), 1.0,
                        True, False)
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(host, floats) is floats
    mismatched = MatteFrame(1, 2, 1000.0, np.zeros((4, 4), np.uint8), 1.0,
                            True, False,
                            reliability=np.zeros((4, 5), np.uint8))
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(
        host, mismatched) is mismatched
    duck = SimpleNamespace(generation=1, sequence=1, alpha=np.zeros((4, 4), np.uint8))
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(host, duck) is duck
    # Not a MatteFrame: laid out, but there is nowhere to put the result.
    assert len(packer.calls) == 1

    def broken(alpha, reliability=None):
        raise RuntimeError("no")

    monkeypatch.setattr(Synth3DCoordinationMixin, "_synth3d_matte_packer",
                        staticmethod(lambda: broken))
    matte = _matte(9)
    assert Synth3DCoordinationMixin._synth3d_prepack_matte(host, matte) is matte


def test_prepared_mattes_reach_the_frame_slot_with_their_layout(player_of,
                                                               packer):
    player = player_of(_Service(latency=1))
    mattes = [m for m in _play(player, _film(8)) if m is not None]
    assert mattes, "the fake service delivered nothing"
    assert all(m.packed is not None for m in mattes)
    assert all(m.packed.shape == m.alpha.shape + (4,) for m in mattes)
    # Laid out by the preparation thread, not by the frame slot.
    assert threading.get_ident() != player._synth3d_matte_stage._thread.ident


def test_the_native_layout_function_is_found_when_the_module_is_loaded():
    native = pytest.importorskip("mvc_demuxer_cpp")
    if not hasattr(native.NativeRenderer, "synth3d_pack_human_matte"):
        pytest.skip("pyd without the packed human-matte upload")
    pack = Synth3DCoordinationMixin._synth3d_matte_packer()
    assert pack is not None
    matte = _matte(reliability=True)
    out = Synth3DCoordinationMixin._synth3d_prepack_matte(
        SimpleNamespace(), matte)
    assert np.array_equal(out.packed, pack(matte.alpha, matte.reliability))
    assert np.array_equal(out.packed[..., 0], matte.alpha)
    assert np.array_equal(out.packed[..., 2], matte.reliability)


@pytest.mark.parametrize("with_matte", [False, True])
def test_depth_lead_does_not_change_hevc_display_order_or_hold_the_tail(with_matte):
    from sylc.hevc_decode_thread import HevcDecodeThread
    from sylc.native_decoder_mixin import _depth_lead_for_delivery

    uv = np.full((36, 64), 128, np.uint8)
    frames = [((np.full((72, 128), i, np.uint8), uv, uv), i * FT)
              for i in range(6)]
    t = HevcDecodeThread()
    t.configure(_Source(frames), mode=None, half=False, inverted=False,
                require_master_clock=False, bounded_delivery=False)
    t.synth3d_lead_frames = 3
    if with_matte:
        t.matte_prefeed = lambda *args: None
    t.set_lookahead_enabled(True)
    seen = []

    def frame(left, right, pts):
        ahead = _depth_lead_for_delivery(t, left, pts)
        seen.append((int(left[0][0, 0]), None if not ahead else int(ahead[0][0][0, 0])))

    t.frameYUVTimedReady.connect(frame)
    t.run()
    assert seen == [(0, 3), (1, 4), (2, 5), (3, 5), (4, 5), (5, None)]


def test_full_rate_hevc_matte_preserves_depth_headroom(monkeypatch):
    monkeypatch.delenv("SYLC_SYNTH3D_ADAPT_LEAD", raising=False)
    host = Synth3DCoordinationMixin()
    host._synth3d_active = host._hevc_mode_active = True
    host._synth3d_matte_stage = object()
    host._synth3d_auto_convergence = True
    service = host._synth3d_matte_service = SimpleNamespace(supports_early_yuv=True)
    thread = host.hevc_thread = SimpleNamespace(target_frame_time=FT / 1000)
    choose = host._synth3d_matte_depth_lead
    assert [choose(thread, k) for k in (0, 2, 3, 4, 5)] == [0, 4, 4, 4, 5]
    assert choose(SimpleNamespace(target_frame_time=FT / 1000), 3) == 3
    thread.target_frame_time = .080
    assert choose(thread, 3) == 3
    thread.target_frame_time = FT / 1000
    service.supports_early_yuv = False
    assert choose(thread, 3) == 3
    service.supports_early_yuv = True
    host._synth3d_auto_convergence = False
    assert choose(thread, 3) == 3
    host._synth3d_temporal_fill = True
    assert choose(thread, 3) == 4
    monkeypatch.setenv("SYLC_SYNTH3D_ADAPT_LEAD", "0")
    assert choose(thread, 3) == 3
    monkeypatch.delenv("SYLC_SYNTH3D_ADAPT_LEAD")
    host._synth3d_matte_stage = None
    assert choose(thread, 3) == 3


@pytest.mark.parametrize('lead', [2, 3, 4, 5])
def test_hevc_confirms_cut_before_first_depth_offer_for_new_shot(lead):
    from sylc.hevc_decode_thread import HevcDecodeThread

    uv = np.full((36, 64), 128, np.uint8)
    cut = lead + 2
    frames = [((np.full((72, 128), 28 if i < cut else 205, np.uint8), uv, uv), i * FT)
              for i in range(cut + 4)]
    t = HevcDecodeThread()
    t.configure(_Source(frames), mode=None, half=False, inverted=False,
                require_master_clock=False, bounded_delivery=False)
    t.synth3d_lead_frames = 3 if lead == 4 else lead
    if lead == 4:
        t.matte_depth_lead = lambda current: max(current, 4)
    t.set_lookahead_enabled(True)
    order = []
    t.matte_prefeed = lambda *args: None
    t.matte_cut_hook = lambda pts: order.append(('boundary', round(pts / FT)))
    t.matte_observe_ahead = lambda left, pts: order.append(('observe', round(pts / FT)))
    t.lookaheadCutReady.connect(lambda pts: order.append(('cut', round(pts / FT))))

    def offer(left, right, pts):
        if t.synth3d_offer is not None:
            order.append(('offer', round(t.synth3d_offer[-1] / FT)))

    t.frameYUVTimedReady.connect(offer)
    t.run()
    assert next(i for kind, i in order if kind == 'offer') == lead
    assert order.index(('cut', cut)) < order.index(('offer', cut))
    assert order.count(('cut', cut)) == 1
    if lead >= 3:
        assert order.index(('boundary', cut)) < order.index(('observe', cut))
    else:
        assert not any(k == 'observe' for k, _ in order)
