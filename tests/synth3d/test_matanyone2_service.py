import sys
import time
from pathlib import Path

import numpy as np

from sylc import matte_fetcher
from sylc.synth3d_matting_service import (
    MatAnyone2Runtime,
    MatAnyone2Service,
    MatteFrame,
    yuv420_to_rgb,
)


def _planes(width=96, height=64, dtype=np.uint8):
    peak = 1023 if dtype == np.uint16 else 255
    y = np.full((height, width), int(0.45 * peak), dtype=dtype)
    u = np.full((height // 2, width // 2), int(0.5 * peak), dtype=dtype)
    v = np.full((height // 2, width // 2), int(0.5 * peak), dtype=dtype)
    return y, u, v


def test_yuv420_bridge_caps_resolution_and_supports_10bit():
    rgb = yuv420_to_rgb(*_planes(1920, 1080, np.uint16), max_short_side=360)
    assert rgb.shape == (360, 640, 3)
    assert rgb.dtype == np.uint8
    assert rgb.flags.c_contiguous

    p010 = tuple(p << 6 for p in _planes(1920, 1080, np.uint16))
    rgb_p010 = yuv420_to_rgb(*p010, max_short_side=360)
    assert np.abs(rgb.astype(np.int16) - rgb_p010.astype(np.int16)).max() <= 1


def test_fractional_pts_scheduler_does_not_alias_12fps_to_8fps():
    runtime = MatAnyone2Runtime(*(Path("x") for _ in range(5)))
    service = MatAnyone2Service(runtime, target_fps=12.0)
    accepted = []
    for index in range(240):
        pts = index * (1000.0 / 23.976)
        if service._submission_due_locked(pts):
            accepted.append(pts)
    # Ten seconds at 12 fps, within the unavoidable endpoint/frame rounding.
    assert len(accepted) in (120, 121)


def test_integer_timestamps_offer_every_film_frame_even_after_seek():
    runtime = MatAnyone2Runtime(*(Path("x") for _ in range(5)))
    for rate in (24000, 30000, 60000):
        service = MatAnyone2Service(runtime, target_fps=round(rate / 1001, 3))
        for start in (0, 3, 101, 72100):
            service.reset("seek")
            for i in range(start, start + 720):
                pts = round(i * 1001000 / rate)
                assert service._submission_due_locked(pts), (rate, i, pts)
                assert not service._submission_due_locked(pts)


def test_shared_slot_keeps_exact_p010_codes_and_chroma_after_resize():
    from multiprocessing.shared_memory import SharedMemory
    from sylc.synth3d_matting_service import _YuvSlot

    slot = _YuvSlot()
    try:
        for w, h, dtype in [(96, 64, np.uint8), (192, 128, np.uint16),
                            (96, 64, np.uint16)]:
            y, u, v = _planes(w, h, dtype)
            if dtype == np.uint16:
                y *= 64
                u.fill(64)
                v.fill(65472)
            raw = y.tobytes() + u.tobytes() + v.tobytes()
            name = slot.store((y, u, v), len(raw))
            peer = SharedMemory(name=name)
            try:
                assert bytes(peer.buf[:len(raw)]) == raw
            finally:
                peer.close()
    finally:
        slot.close()


def test_ahead_observations_do_not_leak_future_or_previous_shot_masks(monkeypatch):
    runtime = MatAnyone2Runtime(*(Path("x") for _ in range(5)))
    service = MatAnyone2Service(runtime, target_fps=60)
    monkeypatch.setattr(MatAnyone2Service, "running", property(lambda self: True))
    planes = _planes()
    generation = service.generation
    service._shared_yuv = True
    # The ordered bridge starts each shot, even if the scout is already ahead.
    assert not service.offer_ahead(planes, 1050, generation)
    assert service.submit_yuv(planes, 1000, borrow=True)
    assert service.offer_ahead(planes, 1050, generation)
    assert not service.submit_yuv(planes, 1017, borrow=True)
    assert not service.submit_yuv(planes, 1050, borrow=True)
    assert service.status()["submitted"] == 2
    for i, pts in enumerate((1000, 1017, 1033, 1050)):
        service._latest = MatteFrame(i, generation, pts, planes[0], 10, False, False)
        service._recent.append(service._latest)
    assert service.latest_for_pts(999) is None
    assert service.latest_for_pts(1017).pts_ms == 1017
    assert service.latest_for_pts(1049).pts_ms == 1033
    assert service.latest_for_pts(1050).pts_ms == 1050
    service.reset("shot boundary")
    assert service.latest_for_pts(1050) is None
    assert service.submit_yuv(planes, 1067, borrow=True)
    assert not service.offer_ahead(planes, 1100, generation)
    service._fps_pinned = True
    assert not service.offer_ahead(planes, 1100, service.generation)


def test_arrival_rate_does_not_reward_uneven_delivery():
    service = MatAnyone2Service(MatAnyone2Runtime(*(Path("x") for _ in range(5))))
    service._output_times.extend([1.0, 1.005, 1.100, 1.105, 1.200])
    assert round(service.status()["fps"], 3) == 20.0


def test_default_matte_cap_prioritizes_real_refresh_rate(monkeypatch):
    monkeypatch.delenv("SYLC_MATANYONE2_AUTO_CAP", raising=False)
    runtime = MatAnyone2Runtime(*(Path("x") for _ in range(5)))
    service = MatAnyone2Service(runtime, short_side=720)
    # Pin updated to the current default: 512p preserves 99.32% binary IoU
    # against 640p at lower latency (see MatAnyone2Service.__init__), and the
    # current suite pins 512 in tests/test_synth3d_matting_service.py.
    assert service.auto_cap == 512
    assert service.short_side == 512


def test_matte_frame_rejects_future_and_stale_timeline_results():
    frame = MatteFrame(1, 2, 1000.0, np.zeros((4, 4), np.uint8), 12.0, False, False)
    assert frame.matches(1020.0, 300.0)
    assert not frame.matches(1400.0, 300.0)
    assert not frame.matches(900.0, 300.0)


def test_runtime_discovery_requires_all_offline_assets(tmp_path, monkeypatch):
    root = tmp_path
    worker = root / "synth3d_matanyone2_worker.py"
    runtime_python = root / "models_dev_nc/matanyone2_runtime/.venv/Scripts/python.exe"
    models = root / "models_dev_nc/matanyone2"
    runtime_python.parent.mkdir(parents=True)
    models.mkdir(parents=True)
    worker.write_text("# worker", encoding="utf-8")
    runtime_python.write_bytes(b"python")
    (models / "matanyone2.pth").write_bytes(b"model")
    monkeypatch.setattr(sys, "argv", [str(root / "player.exe")])
    # The per-user directory is searched too: keep this machine's out of it.
    monkeypatch.setattr(matte_fetcher, "per_user_root",
                        lambda: str(root / "per-user"))
    assert MatAnyone2Runtime.discover(root) is None
    (models / "lraspp_mobilenet_v3_large-d234d4ea.pth").write_bytes(b"seed")
    runtime = MatAnyone2Runtime.discover(root)
    assert runtime is not None
    assert runtime.checkpoint.name == "matanyone2.pth"


def _on_demand_install(directory, marker=True):
    """The layout matte_fetcher.install leaves behind, in miniature."""
    (directory / "python").mkdir(parents=True)
    (directory / "weights").mkdir()
    (directory / "python" / "python.exe").write_bytes(b"embedded python")
    (directory / "weights" / "matanyone2.pth").write_bytes(b"model")
    (directory / "weights"
     / "lraspp_mobilenet_v3_large-d234d4ea.pth").write_bytes(b"seed")
    if marker:
        (directory / matte_fetcher.MARKER_NAME).write_text("{}", "utf-8")


def _discovery_root(tmp_path, monkeypatch):
    root = tmp_path / "app"
    root.mkdir()
    (root / "synth3d_matanyone2_worker.py").write_text("# worker", "utf-8")
    monkeypatch.setattr(sys, "argv", [str(root / "player.exe")])
    monkeypatch.setattr(matte_fetcher, "per_user_root",
                        lambda: str(tmp_path / "per-user"))
    for name in ("SYLC_MATANYONE2_WORKER", "SYLC_MATANYONE2_PYTHON",
                 "SYLC_MATANYONE2_MODELS"):
        monkeypatch.delenv(name, raising=False)
    return root


def test_runtime_discovery_finds_the_on_demand_install(tmp_path, monkeypatch):
    """What the in-app installer assembles beside the executable is a complete
    runtime: its own interpreter, and the weights directory as model root."""
    root = _discovery_root(tmp_path, monkeypatch)
    assert MatAnyone2Runtime.discover(root) is None
    _on_demand_install(root / "matanyone2")
    runtime = MatAnyone2Runtime.discover(root)
    assert runtime is not None
    assert runtime.python == (root / "matanyone2/python/python.exe").resolve()
    assert runtime.checkpoint == (
        root / "matanyone2/weights/matanyone2.pth").resolve()
    assert runtime.model_root == (root / "matanyone2/weights").resolve()
    assert runtime.worker == (root / "synth3d_matanyone2_worker.py").resolve()


def test_an_install_without_its_marker_is_not_a_runtime(tmp_path, monkeypatch):
    """The marker is written last, after the assembled interpreter passed its
    check. A tree without it is an install in progress or one that failed, and
    starting a worker from it is how a half-copied PyTorch reaches playback."""
    root = _discovery_root(tmp_path, monkeypatch)
    _on_demand_install(root / "matanyone2", marker=False)
    assert MatAnyone2Runtime.discover(root) is None


def test_runtime_discovery_reaches_the_per_user_install(tmp_path, monkeypatch):
    """A player unzipped where it cannot write installs under the per-user
    directory, and has to find it there."""
    root = _discovery_root(tmp_path, monkeypatch)
    _on_demand_install(tmp_path / "per-user" / "matanyone2")
    runtime = MatAnyone2Runtime.discover(root)
    assert runtime is not None
    assert runtime.python == (
        tmp_path / "per-user/matanyone2/python/python.exe").resolve()


def test_the_on_demand_install_wins_over_a_developer_environment(tmp_path,
                                                                 monkeypatch):
    root = _discovery_root(tmp_path, monkeypatch)
    dev_python = root / "models_dev_nc/matanyone2_runtime/.venv/Scripts/python.exe"
    dev_models = root / "models_dev_nc/matanyone2"
    dev_python.parent.mkdir(parents=True)
    dev_models.mkdir(parents=True)
    dev_python.write_bytes(b"venv python")
    (dev_models / "matanyone2.pth").write_bytes(b"model")
    (dev_models / "lraspp_mobilenet_v3_large-d234d4ea.pth").write_bytes(b"seed")
    assert MatAnyone2Runtime.discover(root).python == dev_python.resolve()

    _on_demand_install(root / "matanyone2")
    runtime = MatAnyone2Runtime.discover(root)
    assert runtime.python == (root / "matanyone2/python/python.exe").resolve()
    assert runtime.model_root == (root / "matanyone2/weights").resolve()


def test_the_explicit_overrides_still_win_over_any_install(tmp_path,
                                                           monkeypatch):
    root = _discovery_root(tmp_path, monkeypatch)
    _on_demand_install(root / "matanyone2")
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    (chosen / "python.exe").write_bytes(b"chosen python")
    (chosen / "matanyone2.pth").write_bytes(b"model")
    (chosen / "lraspp_mobilenet_v3_large-d234d4ea.pth").write_bytes(b"seed")
    monkeypatch.setenv("SYLC_MATANYONE2_PYTHON", str(chosen / "python.exe"))
    monkeypatch.setenv("SYLC_MATANYONE2_MODELS", str(chosen))
    runtime = MatAnyone2Runtime.discover(root)
    assert runtime.python == (chosen / "python.exe").resolve()
    assert runtime.model_root == chosen.resolve()


def test_portable_build_ships_the_matte_installer_and_its_manifest():
    """The matte is fetched on demand, so the portable carries what fetches
    it -- and nothing of the matte itself."""
    root = Path(__file__).resolve().parents[2]
    build = (root / "scripts" / "build" / "build_exe_v530.bat").read_text(
        encoding="utf-8", errors="replace")
    assert "--include-module=sylc.matte_fetcher" in build
    assert ("--include-data-files=models/MATTE_MANIFEST.json="
            "models/MATTE_MANIFEST.json") in build
    shipped = [line for line in build.splitlines()
               if line.strip().startswith("--include-data")]
    assert not any("models_dev_nc" in line or "matanyone2.pth" in line
                   for line in shipped)


def test_portable_build_keeps_the_out_of_process_worker_external():
    root = Path(__file__).resolve().parents[2]
    build = (root / "scripts" / "build" / "build_exe_v530.bat").read_text(
        encoding="utf-8", errors="replace")
    assert ("--include-data-files=src/sylc/synth3d_matanyone2_worker.py="
            "synth3d_matanyone2_worker.py") in build


def test_async_protocol_is_latest_only_and_reset_safe(tmp_path):
    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        """
import json, sys
out = sys.stdout.buffer
def emit(m, payload=b''):
    out.write((json.dumps(m, separators=(',', ':')) + '\\n').encode())
    out.write(payload); out.flush()
emit({'kind':'status','state':'ready'})
generation = 1
while True:
    line = sys.stdin.buffer.readline()
    if not line: break
    msg = json.loads(line)
    if msg['kind'] == 'reset':
        generation = msg['generation']; emit({'kind':'status','state':'ready'}); continue
    if msg['kind'] != 'frame': continue
    payload = sys.stdin.buffer.read(msg['size'])
    if msg['generation'] != generation: continue
    w, h = msg['width'], msg['height']
    alpha = bytes([msg['generation'] & 255]) * (w*h)
    emit({'kind':'matte','generation':generation,'pts_ms':msg['pts_ms'],
          'width':w,'height':h,'size':len(alpha),'inference_ms':2.5,
          'seeded':True,'scene_cut':False}, alpha)
""", encoding="utf-8")
    checkpoint = tmp_path / "matanyone2.pth"
    seed = tmp_path / "seed.pth"
    checkpoint.write_bytes(b"x")
    seed.write_bytes(b"x")
    runtime = MatAnyone2Runtime(Path(sys.executable), fake_worker, checkpoint, seed, tmp_path)
    service = MatAnyone2Service(runtime, target_fps=15, short_side=256,
                                max_pts_delta_ms=300)
    try:
        assert service.start()
        assert service.submit_yuv(_planes(), 1000.0)
        deadline = time.monotonic() + 4.0
        result = None
        while result is None and time.monotonic() < deadline:
            result = service.latest_for_pts(1000.0)
            time.sleep(0.01)
        assert result is not None
        assert result.seeded
        assert result.alpha.shape == (64, 96)
        # 09/08 : start() aligne le worker sur la generation courante de
        # l'hote en la bumpant d'abord -- le premier matte sert generation 2.
        assert result.generation == 2
        assert np.all(result.alpha == 2)

        service.reset("test seek")
        assert service.latest_for_pts(1000.0) is None
        assert service.submit_yuv(_planes(), 2000.0)
        deadline = time.monotonic() + 4.0
        result = None
        while result is None and time.monotonic() < deadline:
            result = service.latest_for_pts(2000.0)
            time.sleep(0.01)
        assert result is not None
        assert result.generation == 3
        assert np.all(result.alpha == 3)
    finally:
        service.stop(timeout=0.5)


def test_async_protocol_does_not_hide_a_stale_frame_in_the_pipe(tmp_path):
    """While CUDA is busy, only the newest pending PTS may survive.

    A second frame used to block inside the OS pipe and escape the host's
    latest-only replacement.  The worker acknowledgement now bounds the
    complete protocol, not merely the Python pending slot.
    """
    fake_worker = tmp_path / "slow_worker.py"
    fake_worker.write_text(
        """
import json, sys, time
out = sys.stdout.buffer
def emit(m, payload=b''):
    out.write((json.dumps(m, separators=(',', ':')) + '\\n').encode())
    out.write(payload); out.flush()
emit({'kind':'status','state':'ready'})
generation = 1
while True:
    line = sys.stdin.buffer.readline()
    if not line: break
    msg = json.loads(line)
    if msg['kind'] == 'reset':
        generation = msg['generation']; emit({'kind':'status','state':'ready'}); continue
    if msg['kind'] != 'frame': continue
    sys.stdin.buffer.read(msg['size'])
    time.sleep(0.20)
    if msg['generation'] != generation: continue
    w, h = msg['width'], msg['height']
    value = int(round(msg['pts_ms'] / 100.0)) & 255
    alpha = bytes([value]) * (w*h)
    emit({'kind':'matte','generation':generation,'pts_ms':msg['pts_ms'],
          'width':w,'height':h,'size':len(alpha),'inference_ms':200.0,
          'seeded':False,'scene_cut':False}, alpha)
""", encoding="utf-8")
    checkpoint = tmp_path / "matanyone2.pth"
    seed = tmp_path / "seed.pth"
    checkpoint.write_bytes(b"x")
    seed.write_bytes(b"x")
    runtime = MatAnyone2Runtime(
        Path(sys.executable), fake_worker, checkpoint, seed, tmp_path)
    service = MatAnyone2Service(
        runtime, target_fps=60, short_side=256, max_pts_delta_ms=1000,
        warmup=0)
    try:
        assert service.start()
        deadline = time.monotonic() + 2.0
        while service.status()["state"] != "ready":
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert service.submit_yuv(_planes(), 1000.0)
        time.sleep(0.08)  # first payload consumed; fake CUDA is now busy
        assert service.submit_yuv(_planes(), 1100.0)
        assert service.submit_yuv(_planes(), 1200.0)

        deadline = time.monotonic() + 3.0
        latest = None
        while time.monotonic() < deadline:
            latest = service.latest_for_pts(1200.0)
            if latest is not None and latest.pts_ms == 1200.0:
                break
            time.sleep(0.01)
        assert latest is not None and latest.pts_ms == 1200.0
        assert np.all(latest.alpha == 12)
        time.sleep(0.28)  # no third, prequeued 1100-ms result may arrive
        status = service.status()
        assert status["outputs"] == 2, status
        assert status["dropped"] >= 1, status
    finally:
        service.stop(timeout=0.5)


def test_player_frame_bridge_is_guidance_only(monkeypatch):
    from SyLC_3D_Player import PlayerWindow

    # Le transport (MatteAdvector) traiterait le sentinel comme un MatteFrame;
    # il est hors sujet ici -- le test porte sur le pont guidance-only.
    monkeypatch.setenv("SYLC_SYNTH3D_MATTE_ADVECT", "0")
    marker = object()

    class _Service:
        running = True
        def __init__(self):
            self.submissions = []
        def submit_yuv(self, planes, pts):
            self.submissions.append((planes, pts))
            return True
        def latest_for_pts(self, pts):
            return marker

    class _Host:
        _synth3d_active = True
        _synth3d_matte_service = _Service()
        # Le pont avance l'epoque matte via la vraie methode (aucune coupe en
        # attente ici : no-op).
        _synth3d_apply_matte_cut_if_due = \
            PlayerWindow._synth3d_apply_matte_cut_if_due

    planes = _planes()
    host = _Host()
    result = PlayerWindow._synth3d_human_matte_for_frame(host, planes, 1234.5)
    assert result is marker
    assert host._synth3d_matte_service.submissions == [(planes, 1234.5)]
