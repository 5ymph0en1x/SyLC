"""Stage 3: engines, the out-of-process probe, and the `.trt_verified` marker.

NOTHING here compiles a real TensorRT engine. A cold compile is ~200 s per
graph and the two depth packs contain 20, so every test that exercises the orchestration
injects a `runner` in place of `trt_engines.run_child` -- and the tests that DO
spawn a real child process spawn a three-line Python script instead of the
player, so the subprocess plumbing itself (timeouts, ticks, abnormal exits) is
covered by real processes without a GPU anywhere in sight.
"""
import hashlib
import io
import json
import os
import sys
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools_dev"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from sylc import trt_engines
from sylc import trt_fetcher


# --- fakes -------------------------------------------------------------------

class _Response(io.BytesIO):
    """A urlopen result: a context manager with headers."""

    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _entry(prefix, name, body, with_lfs=True):
    """A tree-API entry shaped like the real one (verified 2026-07-31)."""
    entry = {"type": "file", "path": prefix + name, "size": len(body),
             "oid": "0" * 40}
    if with_lfs:
        entry["lfs"] = {"oid": hashlib.sha256(body).hexdigest(),
                        "size": len(body), "pointerSize": 133}
    return entry


def _graph(tmp_path, name="da3_base_756.onnx", width=756, height=756):
    path = tmp_path / name
    path.write_bytes(b"onnx")
    return trt_engines.Graph(path=str(path), width=width, height=height)


def _runner(payload=None, returncode=0, output="", record=None):
    """A stand-in for `run_child` that never starts a process.

    It writes `payload` to the result path it finds in the command, which is
    what the REAL child does -- so `probe_graph`'s file reading, verdict logic
    and stdout fallback are all production code under test.
    """
    def run(command, timeout_s, tick=None):
        if record is not None:
            record.append(command)
        if payload is not None:
            result_path = command[command.index("--result") + 1]
            with open(result_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
        if tick is not None:
            tick(0.5)
        return returncode, output
    return run


# --- the graphs to build -----------------------------------------------------

def test_probe_graphs_finds_every_candidate_not_just_the_first(tmp_path):
    """A preset's SECOND candidate is a graph the player can resolve to.

    Delete `da3_base_756.onnx` from an installed copy and Quality resolves to
    `da3_small_756.onnx` without invalidating the marker, so a marker naming
    only first choices would silently drop that preset to DirectML.
    """
    for name in ("da3_base_756.onnx", "da3_small_756.onnx", "da3_small.onnx"):
        (tmp_path / name).write_bytes(b"onnx")
    names = [g.name for g in trt_engines.probe_graphs((str(tmp_path),))]
    assert names == ["da3_base_756.onnx", "da3_small_756.onnx",
                     "da3_small.onnx"]


def test_probe_graphs_deduplicates_one_graph_shared_by_two_presets(tmp_path):
    """`da3_small_518.onnx` is Balanced's fallback AND Performance's only model.

    It is ONE graph, so it is one engine and one probe -- listing it twice would
    pay for a second cold compile that TensorRT would answer from the cache
    anyway, and would write a duplicate `probe_model=` line.
    """
    (tmp_path / "da3_small_518.onnx").write_bytes(b"onnx")
    graphs = trt_engines.probe_graphs((str(tmp_path),))
    assert [g.name for g in graphs] == ["da3_small_518.onnx"]
    assert graphs[0].width == 518 and graphs[0].height == 518


def test_probe_graphs_carries_the_rectangular_grid_with_the_model(tmp_path):
    """The grid is half of a graph's identity: a fixed-shape export opened at
    the wrong geometry fails DepthEngine init outright."""
    (tmp_path / "da3_base_518x266.onnx").write_bytes(b"onnx")
    graph, = trt_engines.probe_graphs((str(tmp_path),))
    assert (graph.width, graph.height) == (518, 266)


def test_probe_graphs_prefers_the_first_directory_that_has_the_name(tmp_path):
    """Install-directory copies must win over a stale per-user one, which is
    the precedence `_synth3d_models_dirs()` documents."""
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    (second / "da3_base_756.onnx").write_bytes(b"stale")
    (first / "da3_base_756.onnx").write_bytes(b"fresh")
    graph, = trt_engines.probe_graphs((str(first), str(second)))
    assert graph.path == str(first / "da3_base_756.onnx")


def test_probe_graphs_is_empty_when_no_model_is_installed(tmp_path):
    assert trt_engines.probe_graphs((str(tmp_path),)) == ()


def test_the_graph_tables_mirror_the_player_and_the_offline_tool():
    """Three copies of one table, and nothing else connects them.

    `trt_engines` cannot import the player's (it is in the Qt-importing module
    and this one has to load in a probe child before any GUI exists) and cannot
    import `setup_tensorrt`'s (`tools_dev/` is not shipped). Drift is therefore
    silent, and it costs exactly what round 3's drift cost: a machine that
    passes verification and still pays a cold compile at the user's first
    in-playback enable.
    """
    import setup_tensorrt
    import SyLC_3D_Player as player

    expected = tuple((candidates, side)
                     for _name, candidates, side in player.SYNTH3D_DEPTH_PRESETS)
    assert trt_engines.DEPTH_PRESETS == expected
    assert trt_engines.ADAPTIVE_MODEL_GRIDS == player.SYNTH3D_ADAPTIVE_MODEL_GRIDS
    assert trt_engines.DEPTH_PRESETS == setup_tensorrt.ENGINE_PROBE_MODEL_CANDIDATES
    assert trt_engines.ADAPTIVE_MODEL_GRIDS == \
        setup_tensorrt.ENGINE_PROBE_ADAPTIVE_MODEL_GRIDS


def test_the_marker_format_matches_the_offline_tool():
    """One file, two writers. The player parses whichever wrote it."""
    import setup_tensorrt
    assert trt_engines.TRT_VERIFIED_MARKER == setup_tensorrt.TRT_VERIFIED_MARKER
    assert trt_engines.TRT_CACHE_DIRNAME == setup_tensorrt.TRT_CACHE_DIRNAME


# --- the frozen re-invocation ------------------------------------------------

def test_the_player_answers_the_probe_flag_before_any_qt_init():
    """The frozen exe IS the interpreter, so the child is the player itself.

    The literal is duplicated into SyLC_3D_Player's `__main__` so a normal
    launch does not import this module; that duplication is only safe while
    something pins it, which is this.
    """
    with open(os.path.join(ROOT, "SyLC_3D_Player.py"), encoding="utf-8") as f:
        source = f.read()
    hook = f"if '{trt_engines.PROBE_ARGV_FLAG}' in sys.argv:"
    assert hook in source
    # Before Qt: the guard has to precede the QApplication the normal launch
    # path builds, or the child would put a window on screen for every graph.
    assert source.index(hook) < source.index("QApplication(sys.argv)")


def test_probe_command_runs_this_module_from_a_source_checkout(tmp_path,
                                                               monkeypatch):
    monkeypatch.setattr(trt_engines, "is_frozen", lambda: False)
    command = trt_engines.probe_command(_graph(tmp_path), "C:\\ort", "r.json")
    assert command[0] == sys.executable
    assert os.path.basename(command[1]) == "trt_engines.py"
    assert command[2] == trt_engines.PROBE_ARGV_FLAG


def test_probe_command_re_invokes_the_executable_when_frozen(tmp_path,
                                                             monkeypatch):
    """No interpreter to spawn: `sys.executable` is the player's own exe."""
    monkeypatch.setattr(trt_engines, "is_frozen", lambda: True)
    command = trt_engines.probe_command(_graph(tmp_path), "C:\\ort", "r.json")
    assert command[:2] == [sys.executable, trt_engines.PROBE_ARGV_FLAG]
    assert "--model" in command and "--result" in command


def test_probe_command_carries_the_rectangular_geometry(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_engines, "is_frozen", lambda: False)
    graph = _graph(tmp_path, "da3_base_518x266.onnx", 518, 266)
    command = trt_engines.probe_command(graph, "C:\\ort", "r.json")
    assert command[command.index("--width") + 1] == "518"
    assert command[command.index("--height") + 1] == "266"


# --- the real child process --------------------------------------------------

def test_run_child_returns_the_return_code_and_the_output():
    rc, out = trt_engines.run_child(
        [sys.executable, "-c", "print('RESULT=OK elapsed=0.1')"], 30.0)
    assert rc == 0
    assert "RESULT=OK" in out


def test_run_child_reports_an_abnormal_exit_rather_than_raising():
    """A native abort arrives exactly like this: a return code and no verdict.

    Nothing about it may reach the caller as an exception -- the whole reason
    the build is out of process is that this must be a REPORTED failure.
    """
    rc, out = trt_engines.run_child(
        [sys.executable, "-c", "import os; os._exit(3)"], 30.0)
    assert rc == 3
    assert "RESULT=" not in out


def test_run_child_kills_a_child_that_blows_its_budget_and_says_so():
    ticks = []
    rc, out = trt_engines.run_child(
        [sys.executable, "-c", "import time; time.sleep(30)"], 1.5,
        tick=ticks.append)
    assert rc is None
    assert "TIMEOUT" in out
    assert ticks, "elapsed time must be reported while the child runs"


def test_run_child_survives_a_child_that_floods_the_pipe():
    """A real TensorRT build writes dozens of warnings. A child blocked on a
    full pipe would be indistinguishable from a hung build, so the output has
    to be drained across every tick, not only at the end."""
    rc, out = trt_engines.run_child(
        [sys.executable, "-c",
         "print('x' * 80 * 5000); print('RESULT=OK elapsed=0.1')"], 60.0)
    assert rc == 0
    assert "RESULT=OK" in out


def test_run_child_reports_a_command_that_cannot_start(tmp_path):
    rc, out = trt_engines.run_child([str(tmp_path / "nothing-here.exe")], 5.0)
    assert rc is None
    assert "could not start" in out


# --- one graph ---------------------------------------------------------------

def test_probe_graph_accepts_a_clean_build(tmp_path):
    payload = {"result": "OK", "provider": "TensorRT", "elapsed": 4.2, "ort_version": "1.28.0",
               "detail": "VALUE_GATE sq=1.1177 sky=1.0478 | RESULT=OK "
                         "elapsed=3.992 shape=(756, 756)"}
    result = trt_engines.probe_graph(
        _graph(tmp_path), str(tmp_path), runner=_runner(payload))
    assert result.ok
    assert result.ort_version == "1.28.0"
    assert "RESULT=OK" in result.detail


def test_probe_graph_rejects_a_build_that_failed_the_value_gate(tmp_path):
    """A clean BUILD is not proof of a numerically correct one: fp16 kernels on
    a fp32-trained artifact produce garbage without erroring."""
    payload = {"result": "VALUE_GATE_FAILED", "elapsed": 4.0,
               "detail": "VALUE_GATE sq=0.4 sky=0.9 | RESULT=VALUE_GATE_FAILED"}
    result = trt_engines.probe_graph(
        _graph(tmp_path), str(tmp_path), runner=_runner(payload, returncode=1))
    assert not result.ok
    assert "VALUE_GATE_FAILED" in result.detail


def test_probe_graph_reports_a_native_crash_as_a_failure_of_that_graph(tmp_path):
    """No result file AND no graceful RESULT= line, with a non-zero code: that
    is the signature of a hard native abort, and it must be a failed graph
    rather than an exception escaping into the dialog."""
    result = trt_engines.probe_graph(
        _graph(tmp_path), str(tmp_path),
        runner=_runner(None, returncode=3221225477, output="Invalid handle."))
    assert not result.ok
    assert "ABNORMALLY" in result.detail and "native crash" in result.detail
    assert "Invalid handle." in result.detail


def test_probe_graph_falls_back_to_the_childs_stdout(tmp_path):
    """The frozen player is a GUI-subsystem binary and the result FILE is the
    channel it is trusted on -- but a printed verdict still means the build and
    the value gate ran to a conclusion, so it is honoured rather than discarded.
    """
    result = trt_engines.probe_graph(
        _graph(tmp_path), str(tmp_path),
        runner=_runner(None, returncode=0,
                       output="VALUE_GATE sq=1.2 sky=1.0\n"
                              "RESULT=OK provider=TensorRT elapsed=3.9 shape=(756, 756)\n"))
    assert result.ok
    assert result.detail == ("VALUE_GATE sq=1.2 sky=1.0 | "
                             "RESULT=OK provider=TensorRT elapsed=3.9 shape=(756, 756)")


@pytest.mark.parametrize("provider", ["CPU", "DirectML", "", None])
def test_valid_depth_from_fallback_cannot_attest_tensorrt(tmp_path, provider):
    payload = {"result": "OK", "detail": "VALUE_GATE sq=1.2 sky=1.0 | RESULT=OK"}
    if provider is not None:
        payload["provider"] = provider
    verification = trt_engines.verify_runtime(
        str(tmp_path), [_graph(tmp_path)], runner=_runner(payload))
    assert not verification.ok
    assert "Expected TensorRT" in verification.failed[0].detail
    assert not (tmp_path / ".trt_verified").exists()


@pytest.mark.parametrize("line, ok", [
    ("VALUE_GATE sq=1.2 sky=1.0 | RESULT=OK provider=TensorRT elapsed=1", True),
    ("provider=TensorRT failed to load\nRESULT=OK provider=CPU", False),
    ("RESULT=OK provider=TensorRTUnavailable", False),
    ("RESULT=OK", False),
])
def test_printed_verdict_requires_provider_on_the_result(tmp_path, line, ok):
    result = trt_engines.probe_graph(
        _graph(tmp_path), str(tmp_path), runner=_runner(output=line))
    assert result.ok == ok


def test_probe_graph_reports_a_timeout(tmp_path):
    result = trt_engines.probe_graph(
        _graph(tmp_path), str(tmp_path),
        runner=lambda command, timeout_s, tick=None: (None, "TIMEOUT after 600s"))
    assert not result.ok
    assert "TIMEOUT" in result.detail


def test_probe_graph_never_leaves_its_result_directory_behind(tmp_path):
    import tempfile
    temp_root = tempfile.gettempdir()
    before = set(os.listdir(temp_root))
    trt_engines.probe_graph(_graph(tmp_path), str(tmp_path),
                            runner=_runner({"result": "OK", "provider": "TensorRT", "detail": "x"}))
    after = set(os.listdir(temp_root))
    assert not {n for n in after - before if n.startswith("sylc_trt_probe_")}


def test_probe_graph_flattens_a_multi_line_detail(tmp_path):
    """The marker is parsed LINE BY LINE, so an embedded newline would turn the
    tail of a detail into what looks like a top-level field."""
    result = trt_engines.probe_graph(
        _graph(tmp_path), str(tmp_path),
        runner=_runner({"result": "OK", "provider": "TensorRT", "detail": "one\ntwo\nthree"}))
    assert "\n" not in result.detail
    assert result.detail == "one | two | three"


# --- the whole verification --------------------------------------------------

def _three_graphs(tmp_path):
    for name in ("da3_base_756.onnx", "da3_base_518.onnx",
                 "da3_small_518.onnx"):
        (tmp_path / name).write_bytes(b"onnx")
    return trt_engines.probe_graphs((str(tmp_path),))


def test_verify_runtime_writes_a_marker_naming_every_graph_it_built(tmp_path):
    graphs = _three_graphs(tmp_path)
    verification = trt_engines.verify_runtime(
        str(tmp_path), graphs,
        runner=_runner({"result": "OK", "provider": "TensorRT", "detail": "RESULT=OK",
                        "ort_version": "1.28.0"}))
    assert verification.ok
    text = open(verification.marker_path, encoding="utf-8").read()
    assert [l for l in text.splitlines() if l.startswith("probe_model=")] == \
        [f"probe_model={g.name}" for g in graphs]
    assert "onnxruntime_version=1.28.0" in text
    assert f"tensorrt_wheel_pinned={trt_fetcher.TENSORRT_VERSION}" in text


def test_the_marker_this_writes_is_the_marker_the_player_reads(tmp_path):
    """Round trip through the player's own per-graph gate.

    Two files, two authors, one format, and nothing else connects them. An
    attested graph gets TensorRT; the unattested one gets DirectML, which is the
    case that matters -- its engine is not in the cache, so preferring TensorRT
    for it would mean a multi-minute compile during playback.
    """
    import SyLC_3D_Player as player

    graphs = _three_graphs(tmp_path)
    verification = trt_engines.verify_runtime(
        str(tmp_path), graphs[:2],
        runner=_runner({"result": "OK", "provider": "TensorRT", "detail": "RESULT=OK"}))
    marker = verification.marker_path
    for attested in graphs[:2]:
        assert player.synth3d_marker_attests(marker, attested.path)
    assert not player.synth3d_marker_attests(marker, graphs[2].path)


def test_one_failed_graph_writes_no_marker_at_all(tmp_path):
    """"This graph uses an op TensorRT cannot place" and "this assembly is
    broken" look identical from here, and the second ends in a hard native
    abort during playback. The conservative reading is the safe one."""
    graphs = _three_graphs(tmp_path)
    calls = {"n": 0}

    def runner(command, timeout_s, tick=None):
        calls["n"] += 1
        ok = calls["n"] != 2
        with open(command[command.index("--result") + 1], "w",
                  encoding="utf-8") as handle:
            json.dump({"provider": "TensorRT", "result": "OK" if ok else "EXCEPTION",
                       "detail": "RESULT=OK" if ok else "RESULT=EXCEPTION"},
                      handle)
        return 0 if ok else 1, ""

    verification = trt_engines.verify_runtime(str(tmp_path), graphs,
                                              runner=runner)
    assert not verification.ok
    assert verification.marker_path is None
    assert not (tmp_path / ".trt_verified").exists()
    # Every graph is still probed rather than short-circuited, so one run
    # reports every problem instead of revealing them one rerun at a time.
    assert calls["n"] == 3
    assert [r.name for r in verification.failed] == ["da3_base_518.onnx"]


def test_a_failed_run_removes_a_marker_it_has_just_contradicted(tmp_path):
    graphs = _three_graphs(tmp_path)
    (tmp_path / ".trt_verified").write_text("probe_model=da3_base_756.onnx\n",
                                            encoding="utf-8")
    verification = trt_engines.verify_runtime(
        str(tmp_path), graphs,
        runner=_runner({"result": "EXCEPTION", "detail": "boom"},
                       returncode=1))
    assert not verification.ok
    assert not (tmp_path / ".trt_verified").exists()


def test_an_empty_probe_writes_nothing_at_all(tmp_path):
    """A marker naming NO graph attests the whole DIRECTORY -- that is its
    documented meaning -- so an empty probe must not produce one."""
    with pytest.raises(trt_engines.TrtEngineError):
        trt_engines.verify_runtime(str(tmp_path), ())
    with pytest.raises(trt_engines.TrtEngineError):
        trt_engines.write_verified_marker(str(tmp_path), [])
    assert not (tmp_path / ".trt_verified").exists()


def test_cancel_takes_effect_between_graphs_and_keeps_what_was_built(tmp_path):
    graphs = _three_graphs(tmp_path)
    cancel = threading.Event()
    seen = []

    def runner(command, timeout_s, tick=None):
        seen.append(command[command.index("--model") + 1])
        cancel.set()          # fires DURING the first graph
        with open(command[command.index("--result") + 1], "w",
                  encoding="utf-8") as handle:
            json.dump({"result": "OK", "provider": "TensorRT", "detail": "RESULT=OK"}, handle)
        return 0, ""

    with pytest.raises(trt_engines.TrtEngineCancelled):
        trt_engines.verify_runtime(str(tmp_path), graphs, runner=runner,
                                   cancel=cancel)
    # The running build was allowed to finish -- TensorRT writes its cache
    # entry in place, so killing it mid-write would poison the cache -- and
    # nothing after it was started.
    assert len(seen) == 1
    assert not (tmp_path / ".trt_verified").exists()


def test_progress_names_the_graph_its_position_and_the_elapsed_time(tmp_path):
    """70 minutes with no feedback reads as a hang."""
    graphs = _three_graphs(tmp_path)
    reports = []
    trt_engines.verify_runtime(
        str(tmp_path), graphs,
        runner=_runner({"result": "OK", "provider": "TensorRT", "detail": "RESULT=OK"}),
        progress=lambda message, done, total: reports.append(
            (message, done, total)))
    building = [r for r in reports if r[0].startswith("Building")]
    assert any("da3_base_518.onnx" in m for m, _d, _t in building)
    assert any("graph 2 of 3" in m for m, _d, _t in building)
    assert any("in total" in m for m, _d, _t in building)
    assert reports[-1][1:] == (3, 3)


# --- the published engine cache ----------------------------------------------

def test_published_prefix_is_keyed_on_both_architecture_and_version():
    """A TensorRT engine is portable across NEITHER, so a version bump must
    stop matching rather than hand over engines nothing can deserialise."""
    assert trt_engines.published_prefix(89) == "trt/sm89-trt10.16.1.11/"
    assert trt_engines.published_prefix(86) is None
    assert trt_engines.published_prefix(89, version="10.99.0.0") is None


def test_the_engine_listing_follows_the_apis_pagination():
    """`setup_tensorrt._hf_list_entries` reads one page and stops.

    That is enough for this repository today and would silently truncate the
    day a second architecture is published -- and a truncated listing does not
    fail, it just leaves engines uncompiled, which reads as TensorRT being slow.
    """
    prefix = trt_engines.published_prefix(89)
    pages = [
        ([_entry(prefix, "a.engine", b"a")],
         {"Link": '<https://hf/page2>; rel="next"'}),
        ([_entry(prefix, "b.engine", b"b")],
         {"Link": '<https://hf/page3>; rel="next", <https://hf/p1>; rel="prev"'}),
        ([_entry(prefix, "c.engine", b"c")], {}),
    ]
    seen = []

    def opener(request):
        seen.append(request.full_url)
        body, headers = pages[len(seen) - 1]
        return _Response(json.dumps(body).encode("utf-8"), headers)

    files = trt_engines.list_published_engines(89, opener=opener)
    assert [f.name for f in files] == ["a.engine", "b.engine", "c.engine"]
    assert seen[1:] == ["https://hf/page2", "https://hf/page3"]


def test_the_engine_listing_keeps_the_published_readme_out_of_the_cache():
    """The published directory holds a README.md beside the 42 cache entries.

    `setup_tensorrt.fetch_engines` rejects only paths containing a "/", so it
    would copy that README into a directory the player owns and report 43 files
    fetched for 42 cache entries.
    """
    prefix = trt_engines.published_prefix(89)
    body = [_entry(prefix, "README.md", b"# engines", with_lfs=False),
            _entry(prefix, "one.engine", b"engine"),
            _entry(prefix, "one.profile", b"profile", with_lfs=False),
            _entry(prefix, "nested/two.engine", b"nested"),
            {"type": "directory", "path": prefix + "sub"}]
    files = trt_engines.list_published_engines(
        89, opener=lambda request: _Response(json.dumps(body).encode("utf-8")))
    assert [f.name for f in files] == ["one.engine", "one.profile"]
    # Only LFS-tracked entries carry a content hash; the 21-byte `.profile`
    # companions are git-tracked and gated on size alone.
    assert files[0].sha256 == hashlib.sha256(b"engine").hexdigest()
    assert files[1].sha256 is None


def test_list_published_engines_is_empty_for_an_unpublished_architecture():
    """No network call at all: there is nothing to ask about."""
    def opener(request):
        raise AssertionError("must not reach the network")
    assert trt_engines.list_published_engines(86, opener=opener) == ()


def _engine_file(name, body, with_lfs=True):
    return trt_engines.EngineFile(
        name=name, path=trt_engines.published_prefix(89) + name,
        size=len(body),
        sha256=hashlib.sha256(body).hexdigest() if with_lfs else None)


def test_fetch_engines_skips_what_is_already_there(tmp_path):
    """A cache entry is either the published engine or a locally built one for
    the same graph hash. Both are valid, and the probe judges either way."""
    (tmp_path / "one.engine").write_bytes(b"already here")
    written = trt_engines.fetch_engines(
        str(tmp_path),
        [_engine_file("one.engine", b"published"),
         _engine_file("two.engine", b"fresh")],
        opener=lambda request: _Response(b"fresh"))
    assert written == ("two.engine",)
    assert (tmp_path / "one.engine").read_bytes() == b"already here"
    assert not list(tmp_path.glob("*.part"))


def test_fetch_engines_rejects_a_truncated_download(tmp_path):
    """A transfer that closes early WITHOUT raising must not be promoted.

    This is the case that poisons the cache permanently: presence is the only
    "already have it" test, so a truncated engine published under its real name
    is skipped by every later run and burns a multi-minute probe.
    """
    with pytest.raises(trt_engines.TrtEngineError):
        trt_engines.fetch_engines(
            str(tmp_path), [_engine_file("e.engine", b"the full engine")],
            opener=lambda request: _Response(b"short"))
    assert not (tmp_path / "e.engine").exists()
    assert not list(tmp_path.glob("*.part"))


def test_fetch_engines_rejects_the_right_length_and_the_wrong_bytes(tmp_path):
    entry = trt_engines.EngineFile(
        name="e.engine", path=trt_engines.published_prefix(89) + "e.engine",
        size=12, sha256="0" * 64)
    with pytest.raises(trt_engines.TrtEngineError):
        trt_engines.fetch_engines(
            str(tmp_path), [entry],
            opener=lambda request: _Response(b"XXXXXXXXXXXX"))
    assert not (tmp_path / "e.engine").exists()
    assert not list(tmp_path.glob("*.part"))


def test_fetch_engines_accepts_a_non_lfs_entry_on_size_alone(tmp_path):
    written = trt_engines.fetch_engines(
        str(tmp_path), [_engine_file("p.profile", b"tiny", with_lfs=False)],
        opener=lambda request: _Response(b"tiny"))
    assert written == ("p.profile",)
    assert (tmp_path / "p.profile").read_bytes() == b"tiny"


def test_fetch_engines_leaves_no_part_file_when_cancelled(tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(trt_engines.TrtEngineCancelled):
        trt_engines.fetch_engines(
            str(tmp_path), [_engine_file("e.engine", b"body")], cancel=cancel,
            opener=lambda request: _Response(b"body"))
    assert not list(tmp_path.glob("*"))


def test_fetch_engines_refuses_rather_than_filling_the_volume(tmp_path,
                                                              monkeypatch):
    monkeypatch.setattr(trt_engines, "_free_bytes", lambda path: 10)
    with pytest.raises(trt_engines.TrtEngineError) as excinfo:
        trt_engines.fetch_engines(
            str(tmp_path), [_engine_file("e.engine", b"x" * 1000)],
            opener=lambda request: _Response(b"x" * 1000))
    assert "free" in str(excinfo.value)


def test_acquire_engines_puts_them_where_depth_engine_looks(tmp_path):
    """depth_engine.cpp appends exactly `trt_cache` to `ort_dir`. Anywhere else
    and the cache stays cold."""
    written = trt_engines.acquire_engines(
        str(tmp_path), 89, entries=[_engine_file("e.engine", b"body")],
        opener=lambda request: _Response(b"body"))
    assert written == ("e.engine",)
    assert (tmp_path / "trt_cache" / "e.engine").exists()


def test_downloaded_engines_never_write_the_marker(tmp_path):
    """The fast route is a shortcut through the probe, never a substitute for
    it: `.trt_verified` costs a real build plus the value gate, on this
    machine."""
    trt_engines.acquire_engines(
        str(tmp_path), 89, entries=[_engine_file("e.engine", b"body")],
        opener=lambda request: _Response(b"body"))
    assert not (tmp_path / ".trt_verified").exists()
    assert not (tmp_path / "trt_cache" / ".trt_verified").exists()


def test_acquire_engines_is_a_no_op_where_nothing_is_published(tmp_path):
    def opener(request):
        raise AssertionError("must not reach the network")
    assert trt_engines.acquire_engines(str(tmp_path), 86, opener=opener) == ()


# --- the child's own entry point ---------------------------------------------

def test_probe_main_writes_a_verdict_file_even_for_a_bad_invocation(tmp_path):
    """The parent reads "no verdict at all" as a native crash, so the child has
    to leave one behind for every failure it can still describe."""
    result_path = tmp_path / "result.json"
    code = trt_engines.probe_main([
        trt_engines.PROBE_ARGV_FLAG, "--model", "", "--ort-dir", "",
        "--result", str(result_path)])
    assert code == 1
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["result"] == "EXCEPTION"
    assert "--model" in payload["detail"]


def test_probe_main_refuses_a_degenerate_grid(tmp_path):
    result_path = tmp_path / "result.json"
    code = trt_engines.probe_main([
        "--model", "m.onnx", "--ort-dir", str(tmp_path), "--width", "0",
        "--result", str(result_path)])
    assert code == 1
    assert "grid must be positive" in \
        json.loads(result_path.read_text(encoding="utf-8"))["detail"]


def test_probe_main_never_lets_an_exception_escape(tmp_path, monkeypatch):
    """It is the child's LAST frame. An exception escaping here becomes an
    abnormal exit with no verdict, which the parent has to read as a native
    crash -- indistinguishable from the one failure mode that matters."""
    def boom(*args):
        raise MemoryError("no room for an engine")
    monkeypatch.setattr(trt_engines, "_probe_engine", boom)
    result_path = tmp_path / "result.json"
    code = trt_engines.probe_main([
        "--model", "m.onnx", "--ort-dir", str(tmp_path),
        "--result", str(result_path)])
    assert code == 1
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["result"] == "EXCEPTION"
    assert "MemoryError" in payload["detail"]


def test_the_value_gate_is_the_one_test_depth_engine_uses(monkeypatch):
    """A clean build under trt_fp16_enable=1 is not proof of correct output, so
    the probe asserts the same near-vs-far polarity `test_depth_engine.py` does
    -- against a scene built identically, which is what makes those slices
    apply."""
    numpy = pytest.importorskip("numpy")
    scene = trt_engines._rgb_scene()
    assert scene.shape == (480, 640, 3) and scene.dtype == numpy.uint8

    fake = types_module_with_depth(numpy, near=2.0, far=1.0)
    monkeypatch.setitem(sys.modules, "mvc_demuxer_cpp", fake)
    verdict = trt_engines._probe_engine("m", "o", 756, 756)
    assert verdict["result"] == "OK"
    assert verdict["provider"] == "TensorRT"
    assert "RESULT=OK provider=TensorRT" in verdict["detail"]

    fake = types_module_with_depth(numpy, near=1.0, far=2.0)   # inverted
    monkeypatch.setitem(sys.modules, "mvc_demuxer_cpp", fake)
    verdict = trt_engines._probe_engine("m", "o", 756, 756)
    assert verdict["result"] == "VALUE_GATE_FAILED"
    assert "numerically wrong" in verdict["detail"]


def types_module_with_depth(numpy, near, far):
    """A stand-in for the native module that returns a depth map with a known
    polarity -- bright square near, gradient sky far, or the reverse."""
    import types

    def depth_infer_test(model, ort_dir, rgb, side=756, grid_width=0,
                         grid_height=0, return_provider=False):
        width = grid_width or side
        height = grid_height or side
        out = numpy.full((height, width), far, numpy.float32)
        out[int(450 * height / 756.0):int(710 * height / 756.0),
            int(245 * width / 756.0):int(510 * width / 756.0)] = near
        return (out, "TensorRT") if return_provider else out

    module = types.ModuleType("mvc_demuxer_cpp")
    module.depth_infer_test = depth_infer_test
    return module


def test_flag_parsing_accepts_both_spellings():
    argv = ["--model=m.onnx", "--width", "518", "leftover"]
    assert trt_engines._flag(argv, "--model") == "m.onnx"
    assert trt_engines._flag(argv, "--width") == "518"
    assert trt_engines._flag(argv, "--missing", "fallback") == "fallback"
    assert argv == ["leftover"]


def test_duration_reads_as_a_wait_not_as_a_number():
    assert trt_engines._duration(9) == "9s"
    assert trt_engines._duration(200) == "3m 20s"
    assert trt_engines._duration(21 * 200) == "1h 10m"
