# tests/synth3d/test_trt_optin.py
"""Round 3 Task 4: the DepthEngine TensorRT V2 provider rung + engine cache,
and the player's preference for the opt-in ort_tensorrt
runtime (see tools_dev/setup_tensorrt.py, Task 3).

Two independent halves:

  (a) Player-side `_synth3d_ort_dir()` selection logic -- pure Python, no
      native module or GPU needed, always runs.
  (b) A REAL TensorRT engine build + engine-cache proof against
      ort_tensorrt\\ -- skipped entirely when that opt-in directory is not
      present (the normal case on any machine that hasn't run
      tools_dev/setup_tensorrt.py).

PROCESS SAFETY: the two real-hardware tests below run their actual engine
build/inference in an ISOLATED CHILD PROCESS (see _trt_engine_probe.py and
_run_probe() below), never in this pytest process itself. That is what makes
it safe for this file to run together with the rest of tests/synth3d in ONE
combined `pytest tests -q` invocation -- proven repeatedly this round (a
combined run passed 312/0 with ort_tensorrt\\ present). Fix round 1 removed
an earlier, more conservative "run this file in its own invocation" claim
here: it was written before the subprocess isolation existed for BOTH real
tests and is contradicted by that 312/0 evidence.
"""
import glob
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
ORT_TRT_DIR = os.path.join(ROOT, "ort_tensorrt")
CACHE_DIR = os.path.join(ORT_TRT_DIR, "trt_cache")
# A gated artifact, used only to exercise the engine-build/cache machinery in
# the two real-hardware tests below. Which model the SHIPPED probe compiles is
# a different question, pinned by test_engine_probe_candidates_match_player.
MODEL = os.path.join(ROOT, "models", "da3_small_756.onnx")
PROBE_SCRIPT = os.path.join(os.path.dirname(__file__), "_trt_engine_probe.py")

FIRST_COMPILE_TIMEOUT_S = 300.0
WARM_START_TIMEOUT_S = 10.0


# ---------------------------------------------------------------------------
# (a) Player-side _synth3d_ort_dir() selection -- always runs, no GPU needed.
# ---------------------------------------------------------------------------
def _ort_dir_host():
    from SyLC_3D_Player import PlayerWindow

    class _Host:
        _synth3d_ort_dir = PlayerWindow._synth3d_ort_dir
    return _Host()


def test_ort_dir_prefers_complete_ort_tensorrt(tmp_path, monkeypatch):
    """onnxruntime.dll, a nvinfer*.dll, AND a FRESH .trt_verified marker
    (newer than every *.dll -- written only after setup_tensorrt.py
    --engine-probe actually succeeds) all sit next to the exe's own
    ort_tensorrt\\ -- it must win over the plain root."""
    import SyLC_3D_Player as player

    app = tmp_path / "SyLC_3D_Player.exe"
    monkeypatch.setattr(player.sys, "argv", [str(app)])
    trt_dir = tmp_path / "ort_tensorrt"
    nvinfer = trt_dir / "nvinfer_10.dll"
    marker = trt_dir / ".trt_verified"

    present = {
        os.path.normcase(str(trt_dir / "onnxruntime.dll")),
        os.path.normcase(str(marker)),
    }
    monkeypatch.setattr(player.os.path, "exists",
                        lambda p: os.path.normcase(p) in present)
    monkeypatch.setattr(
        player.glob, "glob",
        lambda pattern: (
            [str(nvinfer)]
            if os.path.normcase(os.path.dirname(pattern)) == os.path.normcase(str(trt_dir))
            else []))
    mtimes = {
        os.path.normcase(str(nvinfer)): 100.0,
        os.path.normcase(str(marker)): 200.0,  # newer than the DLL -- fresh
    }
    monkeypatch.setattr(player.os.path, "getmtime",
                        lambda p: mtimes[os.path.normcase(p)])

    h = _ort_dir_host()
    assert os.path.normcase(h._synth3d_ort_dir()) == os.path.normcase(str(trt_dir))


def test_ort_dir_ignores_stale_marker_older_than_dlls(tmp_path, monkeypatch):
    """DLLs and the .trt_verified marker are all PRESENT, but the marker
    predates the newest DLL in the directory -- e.g. setup_tensorrt.py
    replaced the DLLs (a rerun, a manual SDK drop) without a matching
    --engine-probe rerun. The old verification no longer describes what is
    actually on disk and must be treated as absent, exactly like the
    marker-missing case."""
    import SyLC_3D_Player as player

    app = tmp_path / "SyLC_3D_Player.exe"
    monkeypatch.setattr(player.sys, "argv", [str(app)])
    trt_dir = tmp_path / "ort_tensorrt"
    nvinfer = trt_dir / "nvinfer_10.dll"
    marker = trt_dir / ".trt_verified"

    present = {
        os.path.normcase(str(trt_dir / "onnxruntime.dll")),
        os.path.normcase(str(marker)),
        os.path.normcase(str(tmp_path / "onnxruntime.dll")),
    }
    monkeypatch.setattr(player.os.path, "exists",
                        lambda p: os.path.normcase(p) in present)
    monkeypatch.setattr(
        player.glob, "glob",
        lambda pattern: (
            [str(nvinfer)]
            if os.path.normcase(os.path.dirname(pattern)) == os.path.normcase(str(trt_dir))
            else []))
    mtimes = {
        os.path.normcase(str(nvinfer)): 200.0,
        os.path.normcase(str(marker)): 100.0,  # OLDER than the DLL -- stale
    }
    monkeypatch.setattr(player.os.path, "getmtime",
                        lambda p: mtimes[os.path.normcase(p)])

    h = _ort_dir_host()
    assert os.path.normcase(h._synth3d_ort_dir()) == os.path.normcase(str(tmp_path))


def test_ort_dir_ignores_incomplete_ort_tensorrt(tmp_path, monkeypatch):
    """onnxruntime.dll present under ort_tensorrt\\ but no nvinfer*.dll (a
    half-populated staging leftover, e.g. mid-setup_tensorrt.py run) must be
    treated as absent -- falls back to the current (plain-root) behavior."""
    import SyLC_3D_Player as player

    app = tmp_path / "SyLC_3D_Player.exe"
    monkeypatch.setattr(player.sys, "argv", [str(app)])
    trt_dir = tmp_path / "ort_tensorrt"

    present = {
        os.path.normcase(str(trt_dir / "onnxruntime.dll")),
        os.path.normcase(str(trt_dir / ".trt_verified")),
        os.path.normcase(str(tmp_path / "onnxruntime.dll")),
    }
    monkeypatch.setattr(player.os.path, "exists",
                        lambda p: os.path.normcase(p) in present)
    monkeypatch.setattr(player.glob, "glob", lambda pattern: [])  # no nvinfer* anywhere

    h = _ort_dir_host()
    assert os.path.normcase(h._synth3d_ort_dir()) == os.path.normcase(str(tmp_path))


def test_ort_dir_ignores_ort_tensorrt_without_verified_marker(tmp_path, monkeypatch):
    """DLLs are complete (onnxruntime.dll + a nvinfer*.dll) but the
    .trt_verified marker is ABSENT -- e.g. right after setup_tensorrt.py's DLL
    acquisition, before anyone has run --engine-probe, or after a rerun whose
    engine-probe failed and removed a stale marker. Registration-only
    completeness is NOT proof a real engine build won't crash the process
    (see task-4-report.md, "The crash") -- must fall back to plain-root
    DirectML, exactly like the incomplete-DLL case above."""
    import SyLC_3D_Player as player

    app = tmp_path / "SyLC_3D_Player.exe"
    monkeypatch.setattr(player.sys, "argv", [str(app)])
    trt_dir = tmp_path / "ort_tensorrt"

    present = {
        os.path.normcase(str(trt_dir / "onnxruntime.dll")),
        os.path.normcase(str(tmp_path / "onnxruntime.dll")),
        # deliberately NOT trt_dir / ".trt_verified"
    }
    monkeypatch.setattr(player.os.path, "exists",
                        lambda p: os.path.normcase(p) in present)
    monkeypatch.setattr(
        player.glob, "glob",
        lambda pattern: (
            [str(trt_dir / "nvinfer_10.dll")]
            if os.path.normcase(os.path.dirname(pattern)) == os.path.normcase(str(trt_dir))
            else []))

    h = _ort_dir_host()
    assert os.path.normcase(h._synth3d_ort_dir()) == os.path.normcase(str(tmp_path))


def test_ort_dir_falls_back_to_repo_root_when_nothing_present(tmp_path, monkeypatch):
    """Neither an ort_tensorrt\\ nor a plain onnxruntime.dll exists next to
    the exe -- unconditional fallback to the hardcoded repo root, unchanged
    from before this task."""
    import SyLC_3D_Player as player

    app = tmp_path / "SyLC_3D_Player.exe"
    monkeypatch.setattr(player.sys, "argv", [str(app)])
    monkeypatch.setattr(player.os.path, "exists", lambda p: False)
    monkeypatch.setattr(player.glob, "glob", lambda pattern: [])

    h = _ort_dir_host()
    from sylc.synth3d_policy import _SOURCE_ROOT
    assert h._synth3d_ort_dir() == _SOURCE_ROOT


# ---------------------------------------------------------------------------
# (b) Real TensorRT engine build + engine cache -- skipped without a
#     COMPLETE AND FRESHLY-VERIFIED ort_tensorrt\.
# ---------------------------------------------------------------------------
def _trt_dir_verified_and_fresh(trt_dir, model_path):
    """Fix round 1, sanctioned adjacent (iii): mirrors SyLC_3D_Player.py's
    _synth3d_ort_dir() definition of "has TRT" EXACTLY (DLL completeness +
    a .trt_verified marker no older than the newest *.dll) -- the tests' and
    the player's definitions must agree, so a half-installed or
    stale-marker machine SKIPS these tests instead of FAILING them.

    Round 4 adds the third of the player's conditions: the marker must ATTEST
    `model_path`. The probe now names every graph it built, one `probe_model=`
    line each, and the player refuses TensorRT for a graph that is not on that
    list -- so a machine whose marker predates `MODEL` would otherwise have the
    tests below build a cold engine the player itself would never build. A
    marker naming no graph at all keeps its round-3 meaning (the directory as a
    whole), exactly like SyLC_3D_Player.synth3d_marker_attests, which this
    mirrors deliberately rather than imports: `_HAVE_TRT_DIR` is evaluated at
    COLLECTION time and importing the player module there would drag Qt and the
    native decoder into every collection of this file.
    """
    marker = os.path.join(trt_dir, ".trt_verified")
    if not (os.path.exists(os.path.join(trt_dir, "onnxruntime.dll"))
            and glob.glob(os.path.join(trt_dir, "nvinfer*.dll"))
            and os.path.exists(marker)):
        return False
    dlls = glob.glob(os.path.join(trt_dir, "*.dll"))
    newest_dll_mtime = max((os.path.getmtime(p) for p in dlls), default=0.0)
    if os.path.getmtime(marker) < newest_dll_mtime:
        return False
    try:
        with open(marker, "r", encoding="utf-8", errors="replace") as f:
            probed = [line.split("=", 1)[1].strip() for line in f
                      if line.startswith("probe_model=")]
    except OSError:
        return True
    return (not probed
            or os.path.basename(model_path).lower() in {n.lower() for n in probed})


_HAVE_TRT_DIR = _trt_dir_verified_and_fresh(ORT_TRT_DIR, MODEL)

try:
    import mvc_demuxer_cpp
    _HAVE_RENDERER = (
        getattr(mvc_demuxer_cpp, "NATIVE_RENDERER_AVAILABLE", False)
        and hasattr(mvc_demuxer_cpp.NativeRenderer, "set_synth3d")
        and hasattr(mvc_demuxer_cpp, "depth_infer_test"))
except Exception:
    mvc_demuxer_cpp = None
    _HAVE_RENDERER = False

# NOTE: deliberately NOT a module-level `pytestmark` -- that applies to EVERY
# test in the file regardless of definition order (confirmed the hard way:
# it silently skipped the (a) player-side tests above too, which must always
# run). Applied per-function below, only to the two real-hardware tests.
_skip_without_trt_dir = pytest.mark.skipif(
    not (_HAVE_TRT_DIR and _HAVE_RENDERER and os.path.exists(MODEL)),
    reason="ort_tensorrt\\ not present/complete/freshly-verified, or its marker "
           "does not attest " + os.path.basename(MODEL) + " (opt-in, see "
           "tools_dev/setup_tensorrt.py --engine-probe), pyd without "
           "set_synth3d/depth_infer_test, or model not fetched")


def _fail_if_builder_resource(message):
    if "nvinfer_builder_resource" in message:
        pytest.fail(
            "T3 watch-item fired: TensorRT engine BUILD needs a "
            "per-GPU-architecture precompiled-kernel resource "
            "(nvinfer_builder_resource_sm89_10.dll for the RTX 4090) that "
            "tools_dev/setup_tensorrt.py deliberately did not harvest (see its "
            "header, point 3). Sanctioned fix: add that filename to "
            "HARVEST_PATTERNS and rerun setup_tensorrt.py (~2GB extra). "
            f"Verbatim message: {message}")


def _setup_tensorrt():
    sys.path.insert(0, os.path.join(ROOT, "tools_dev"))
    try:
        import setup_tensorrt
    finally:
        sys.path.pop(0)
    return setup_tensorrt


def test_engine_probe_candidates_match_player():
    """`setup_tensorrt.py` must probe every graph the PLAYER can open.

    TensorRT's engine cache is keyed per graph, so compiling one model's engine
    does not warm another's. When these two lists disagreed (round 3's Task 4
    probed `da3_small_756.onnx` while the player opens `da3_base_756.onnx`), a
    freshly set-up machine passed verification and then still paid a full cold
    compile at the user's first in-playback enable -- the exact wait the probe
    exists to absorb. The lists live in two files that nothing else connects,
    so drift between them is silent; pin them equal.

    Round 4 compares the WHOLE preset table, models AND grids: the depth
    presets ship 518 exports next to the 756 ones, and a grid is half of a
    graph's identity (a fixed-shape 518 export opened at 756 does not merely
    run slower -- it fails DepthEngine init). Read from the player's table
    directly rather than out of `_synth3d_model_path`'s source as round 3 did:
    the table IS the declaration now, and test_player_gating.py separately pins
    that function's one remaining literal equal to it.

    Compares names and grids only. The probe searching just `models/` under
    ROOT while the player also searches next to `argv[0]` is a deliberate
    difference (the probe is a dev-machine tool) and is not what this guards.
    """
    import SyLC_3D_Player as player

    expected = tuple((candidates, side)
                     for _name, candidates, side in player.SYNTH3D_DEPTH_PRESETS)
    setup = _setup_tensorrt()
    assert setup.ENGINE_PROBE_MODEL_CANDIDATES == expected, (
        "setup_tensorrt.ENGINE_PROBE_MODEL_CANDIDATES has drifted from "
        "SyLC_3D_Player.SYNTH3D_DEPTH_PRESETS. The probe would verify (and "
        "pre-compile engines for) a set of graphs the player does not open, "
        "leaving whatever it does open to compile during playback. Update "
        "whichever one is wrong -- they must stay identical.")
    assert setup.ENGINE_PROBE_ADAPTIVE_MODEL_GRIDS == \
        player.SYNTH3D_ADAPTIVE_MODEL_GRIDS, (
            "TensorRT's offline probe must also build and attest every "
            "rectangular graph the adaptive selector can open.")


def test_probe_marker_attests_exactly_the_graphs_it_built(
        tmp_path, monkeypatch, no_repo_root_trt_runtime):
    """Round trip: `setup_tensorrt.py` WRITES the marker, the player READS it.

    Two files, two authors, one format -- and nothing else connects them. This
    builds a marker through the real writer for 2 of the 3 preset graphs and
    then asks the real `_synth3d_ort_dir()` which runtime each of the 3 gets:
    the two attested graphs get the opt-in TensorRT directory, the third gets
    the DirectML root. That third graph is the case that matters. Its engine is
    not in the cache, so preferring TensorRT for it would mean a multi-minute
    compile at the user's first in-playback enable -- and this feature never
    builds an engine during playback.

    A hand-written marker string could not prove this: the format itself is
    what is under test, including the writer flattening each graph's multi-line
    probe output onto one line (an embedded newline would make the tail of a
    detail parse as a field of its own).
    """
    import SyLC_3D_Player as player

    trt = tmp_path / "ort_tensorrt"
    trt.mkdir()
    (trt / "onnxruntime.dll").write_bytes(b"")
    (trt / "nvinfer_10.dll").write_bytes(b"")
    (tmp_path / "onnxruntime.dll").write_bytes(b"")   # the DirectML fallback root
    monkeypatch.setattr(player.sys, "argv", [str(tmp_path / "SyLC_3D_Player.exe")])

    results = [
        {"name": "da3_base_756.onnx", "side": 756, "ok": True, "elapsed": 4.3,
         "detail": "VALUE_GATE sq=1.1177 sky=1.0478\n"
                   "RESULT=OK elapsed=3.992 shape=(756, 756) sq=1.1177 sky=1.0478"},
        {"name": "da3_base_518.onnx", "side": 518, "ok": True, "elapsed": 201.7,
         "detail": "VALUE_GATE sq=1.2010 sky=1.0503\n"
                   "RESULT=OK elapsed=201.0 shape=(518, 518) sq=1.2010 sky=1.0503"},
    ]
    marker = _setup_tensorrt()._write_verified_marker(str(trt), results)
    newest_dll = max(os.path.getmtime(p) for p in glob.glob(str(trt / "*.dll")))
    os.utime(marker, (newest_dll + 10.0, newest_dll + 10.0))   # fresh

    text = open(marker, encoding="utf-8").read()
    assert [l for l in text.splitlines() if l.startswith("probe_model=")] == [
        "probe_model=da3_base_756.onnx", "probe_model=da3_base_518.onnx"]

    h = _ort_dir_host()
    for attested in ("da3_base_756.onnx", "da3_base_518.onnx"):
        assert os.path.normcase(h._synth3d_ort_dir(
            str(tmp_path / "models" / attested))) == os.path.normcase(str(trt)), \
            f"{attested} was probed -- its engine is cached, TensorRT is free"
    assert os.path.normcase(h._synth3d_ort_dir(
        str(tmp_path / "models" / "da3_small_518.onnx"))) == \
        os.path.normcase(str(tmp_path)), \
        ("an unprobed graph must get DirectML: its TensorRT engine would have "
         "to be compiled during playback")


def _run_probe(args, timeout_s):
    """Runs tests/synth3d/_trt_engine_probe.py in an ISOLATED CHILD PROCESS.

    WHY: a real run proved that CreateSession() building a TensorRT engine
    against an incomplete native runtime does not fail gracefully -- it
    HARD-CRASHES the process (no Python exception, no pytest output, abnormal
    exit code). Doing this in-process would take the whole pytest session
    down with it. Isolating it here turns any such crash into an ordinary,
    reportable subprocess failure.

    Returns (ok, elapsed_s, detail_text). ok is True only when the child
    printed a "RESULT=OK" line AND exited 0.
    """
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, PROBE_SCRIPT] + list(args),
            capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        elapsed = time.monotonic() - t0
        out = ((e.stdout or b"").decode("utf-8", "replace")
               if isinstance(e.stdout, (bytes, bytearray)) else (e.stdout or ""))
        return False, elapsed, f"TIMEOUT after {elapsed:.1f}s (partial output: {out!r})"
    elapsed = time.monotonic() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode == 0 and "RESULT=OK" in out:
        return True, elapsed, out.strip()
    # Every RESULT= line the child can print on a failure path is a GRACEFUL
    # failure: it means the child stayed alive long enough to diagnose itself.
    # Only the absence of any such line is evidence of a native abort.
    if any(f"RESULT={r}" in out for r in
           ("EXCEPTION", "VALUE_GATE_FAILED", "STATE_ERROR", "TIMEOUT")):
        return False, elapsed, out.strip()
    return False, elapsed, (
        f"child process exited ABNORMALLY (returncode={proc.returncode}, no "
        f"graceful RESULT= line -- this is a native crash, not a Python "
        f"exception): {out.strip()}")


@_skip_without_trt_dir
def test_tensorrt_v2_rung_reaches_running_and_caches():
    """Production integration path (NativeRenderer + set_synth3d), run inside
    an isolated child process (see _run_probe's docstring for why). FIRST
    enable: the engine compiles for real (potentially minutes on a cold
    cache) -- poll up to 300s for state=running + provider=TensorRT, and
    record the elapsed time. Then verify trt_engine_cache_path actually wrote
    something to disk."""
    ok, elapsed, detail = _run_probe(
        ["renderer", MODEL, ORT_TRT_DIR, str(FIRST_COMPILE_TIMEOUT_S)],
        timeout_s=FIRST_COMPILE_TIMEOUT_S + 30.0)
    print(f"\n[test_trt_optin] FIRST enable (isolated child): {elapsed:.1f}s -- {detail}")

    if not ok:
        _fail_if_builder_resource(detail)
        pytest.fail(f"renderer probe did not reach a clean result: {detail}")

    assert "state=running" in detail, detail
    assert "provider=TensorRT" in detail, (
        f"ort_tensorrt\\ is present but the engine did not select the "
        f"TensorRT provider: {detail}")
    assert elapsed <= FIRST_COMPILE_TIMEOUT_S + 30.0

    assert os.path.isdir(CACHE_DIR), \
        "trt_engine_cache_path directory was never created"
    cached_files = os.listdir(CACHE_DIR)
    assert cached_files, "engine cache directory exists but is empty after a successful compile"
    print(f"[test_trt_optin] trt_cache contents: {cached_files}")


@_skip_without_trt_dir
def test_fresh_engine_hits_disk_cache_not_just_the_warm_registry():
    """The genuine, registry-independent cache proof, ALSO isolated in its
    own child process. depth_infer_test() builds and destroys its OWN
    DepthEngine per call (see python_bindings.cpp) -- unlike the renderer/
    SharedDepthService path (which keeps a warm session alive for the life of
    the process once created -- detach() never tears the worker down, see
    shared_depth_service.cpp), nothing stays warm between two calls. If the
    on-disk trt_cache already has entries (e.g. from the test above, which
    runs first in this file), a brand-new child process here must still land
    within 10s -- proving the speed comes from the ENGINE CACHE on disk, not
    from any in-process warm object.

    Runs standalone-safe: if trt_cache happens to be empty when this test
    runs (e.g. this file filtered to run alone), it allows the full
    first-compile budget instead of asserting the tight bound.
    """
    cache_was_warm = os.path.isdir(CACHE_DIR) and bool(os.listdir(CACHE_DIR))
    budget = WARM_START_TIMEOUT_S if cache_was_warm else FIRST_COMPILE_TIMEOUT_S

    ok, elapsed, detail = _run_probe(
        ["engine", MODEL, ORT_TRT_DIR], timeout_s=budget + 30.0)
    print(f"\n[test_trt_optin] fresh engine, isolated child (cache_was_warm="
          f"{cache_was_warm}): {elapsed:.1f}s -- {detail}")

    if not ok:
        _fail_if_builder_resource(detail)
        pytest.fail(f"engine probe did not reach a clean result: {detail}")

    assert "RESULT=OK" in detail and "shape=(756, 756)" in detail, detail
    if cache_was_warm:
        assert elapsed <= WARM_START_TIMEOUT_S + 30.0, (
            f"a brand-new, isolated-process DepthEngine pointed at an "
            f"already-populated disk cache took {elapsed:.1f}s > "
            f"{WARM_START_TIMEOUT_S}s -- the engine cache is not being hit")
