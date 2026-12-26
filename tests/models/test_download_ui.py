"""The dialog's state machine, with the network faked out."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from sylc import model_fetcher
from sylc import trt_engines
from sylc import trt_fetcher
from sylc import trt_runtime

pytest.importorskip("PySide6")
from sylc.model_download_dialog import (ModelDownloadDialog, _human,
                                   _install_summary)


def _manifest_file(tmp_path, revision="deadbeef"):
    body = b"Z" * 64
    import hashlib
    data = {
        "schema": 1, "repo": "R/r", "revision": revision,
        "packs": {"small": {"label": "Small", "bytes": 64, "files": [
            {"path": "onnx/small/z.onnx", "name": "z.onnx", "bytes": 64,
             "sha256": hashlib.sha256(body).hexdigest()}]}},
    }
    path = tmp_path / "MANIFEST.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path), body


def test_human_readable_sizes():
    """The two REAL pack sizes, in the binary units every SyLC document and
    Windows Explorer itself use. A decimal split would print 1.01 GB / 3.94 GB
    and make the dialog the only place quoting different numbers."""
    assert _human(1_006_501_134) == "960 MB"
    assert _human(3_938_318_270) == "3.67 GB"


def test_progress_signal_carries_pack_scale_counts_without_wrapping(app):
    """The Base pack is 3 938 318 270 bytes — past the 32-bit signed limit that a
    bare `Signal(int)` marshals to. The emit does not raise; it silently delivers
    a negative number, which is why nothing but an explicit round-trip assertion
    catches it."""
    from sylc.model_download_dialog import _Worker
    worker = _Worker(None, "base", "")
    got = []
    worker.progress.connect(lambda name, done, total: got.append((done, total)))
    worker.progress.emit("da3_base_756.onnx", 2_500_000_000, 3_938_318_270)
    assert got == [(2_500_000_000, 3_938_318_270)]


def test_worker_adapts_the_five_arg_callback_at_pack_scale(app, tmp_path,
                                                           monkeypatch):
    """Drives the real `_Worker.run()` body — the 5-arg to 3-arg progress adapter
    and both signals — with pack-scale numbers, synchronously and without a
    QThread so it cannot flake on timing."""
    from sylc.model_download_dialog import _Worker

    def fake_download_pack(manifest, pack_key, dest_dir, progress=None,
                           cancel=None):
        progress("da3_base_756.onnx", 1, 393_831_826,
                 3_000_000_000, 3_938_318_270)
        return ["da3_base_756.onnx"]

    monkeypatch.setattr(model_fetcher, "download_pack", fake_download_pack)
    seen, finished = [], []
    worker = _Worker(object(), "base", str(tmp_path))
    worker.progress.connect(lambda n, d, t: seen.append((n, d, t)))
    worker.done.connect(lambda ok, msg: finished.append((ok, msg)))
    worker.run()
    assert seen == [("da3_base_756.onnx", 3_000_000_000, 3_938_318_270)]
    assert finished and finished[0][0] is True


def test_dialog_reports_missing_then_installed(app, tmp_path):
    manifest_path, body = _manifest_file(tmp_path)
    models = tmp_path / "models"
    models.mkdir()

    dialog = ModelDownloadDialog(manifest_path, str(models))
    label, button = dialog._rows["small"]
    assert "0/1 files" in label.text()
    assert button.text() == "Download"

    (models / "z.onnx").write_bytes(body)
    dialog.refresh()
    assert "installed" in label.text()
    assert button.text() == "Re-download"
    dialog.deleteLater()


def test_unpublished_manifest_disables_download_instead_of_404ing(app,
                                                                  tmp_path):
    """Every URL built from the PENDING_UPLOAD placeholder 404s. Letting the
    click through spends it on "Download failed: HTTP Error 404: Not Found",
    which tells the user the project is broken rather than unfinished."""
    manifest_path, _body = _manifest_file(tmp_path, revision="PENDING_UPLOAD")
    models = tmp_path / "models"
    models.mkdir()

    dialog = ModelDownloadDialog(manifest_path, str(models))
    _label, button = dialog._rows["small"]
    assert not button.isEnabled()
    assert "not been published" in dialog._status.text()
    # refresh() runs after every state change and must not undo it.
    dialog.refresh()
    assert not button.isEnabled()
    # And the handler itself refuses, so no code path can start the thread.
    dialog._start("small")
    assert dialog._thread is None
    dialog.deleteLater()


def test_the_tensorrt_row_renders_the_runtime_status(app, tmp_path,
                                                     monkeypatch):
    """The third row reads its text from trt_runtime, with no GPU of its own to
    depend on -- the dialog is as testable without hardware as it is without a
    network."""
    from sylc import trt_runtime
    monkeypatch.setattr(
        trt_runtime, "detect_gpu",
        lambda: trt_runtime.GpuInfo("NVIDIA GeForce RTX 4090", 89))
    manifest_path, _body = _manifest_file(tmp_path)
    models = tmp_path / "models"
    models.mkdir()

    dialog = ModelDownloadDialog(manifest_path, str(models),
                                 ort_dir=str(tmp_path / "ort_tensorrt"))
    assert dialog._trt_label.text() == "TensorRT — not installed (RTX 4090, sm89)"
    assert dialog._trt_label.isEnabled()
    assert dialog._trt_label.toolTip() == "NVIDIA GeForce RTX 4090"
    dialog.deleteLater()


def test_the_tensorrt_row_greys_out_what_no_install_can_fix(app, tmp_path,
                                                            monkeypatch):
    """No NVIDIA GPU is not a state the user can leave, so the row states the
    reason and goes grey rather than implying an action exists."""
    from sylc import trt_runtime
    monkeypatch.setattr(trt_runtime, "detect_gpu", lambda: None)
    manifest_path, _body = _manifest_file(tmp_path)
    models = tmp_path / "models"
    models.mkdir()

    # Two positional arguments, as every existing caller passes: ort_dir
    # defaults to "no runtime directory known".
    dialog = ModelDownloadDialog(manifest_path, str(models))
    assert dialog._trt_label.text() == "TensorRT — no NVIDIA GPU detected"
    assert not dialog._trt_label.isEnabled()
    # And no button at all: an action the user cannot complete is worse than
    # none, which is the design's "greyed with the reason stated". isHidden(),
    # not isVisible(): the dialog itself is never shown in these tests, so
    # isVisible() is False for every widget and would assert nothing.
    assert dialog._trt_button.isHidden()
    dialog.deleteLater()


def test_a_published_manifest_still_enables_download(app, tmp_path):
    """The guard keys on the placeholder alone -- a real revision is untouched."""
    manifest_path, _body = _manifest_file(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    dialog = ModelDownloadDialog(manifest_path, str(models))
    _label, button = dialog._rows["small"]
    assert button.isEnabled()
    assert dialog._status.text() == ""
    dialog.deleteLater()


# --- the TensorRT row's action (stage 3) -------------------------------------

def _with_gpu(monkeypatch, sm=89):
    monkeypatch.setattr(
        trt_runtime, "detect_gpu",
        lambda: trt_runtime.GpuInfo("NVIDIA GeForce RTX 4090", sm))


def _runtime_dir(tmp_path, marker=False):
    """A real ort_tensorrt on disk, because the freshness rule is a statement
    about files and mocking os.path would only prove it was written down."""
    trt = tmp_path / "ort_tensorrt"
    trt.mkdir()
    (trt / "onnxruntime.dll").write_bytes(b"")
    (trt / "nvinfer_10.dll").write_bytes(b"")
    if marker:
        path = trt / ".trt_verified"
        path.write_text("probe_model=z.onnx\n", encoding="utf-8")
        newest = max(os.path.getmtime(str(p)) for p in trt.glob("*.dll"))
        os.utime(str(path), (newest + 10.0, newest + 10.0))
    return trt


def _dialog(tmp_path, monkeypatch, ort_dir, **kwargs):
    manifest_path, _body = _manifest_file(tmp_path)
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    return ModelDownloadDialog(manifest_path, str(models),
                               ort_dir=str(ort_dir), **kwargs)


@pytest.mark.parametrize("marker, exists, verb", [
    (False, False, "Install"),     # nothing on disk
    (False, True, "Verify"),       # stage 2's output: complete, unproven
    (True, True, "Re-verify"),     # working, but a new model pack needs a line
])
def test_the_button_offers_the_work_that_is_actually_left(app, tmp_path,
                                                          monkeypatch, marker,
                                                          exists, verb):
    """Three verbs for three different amounts of work.

    "Install" downloads ~1.3 GB and then verifies; "Verify" only builds engines
    against a runtime already on disk -- quoting the download for that would be
    a false statement about the work ahead.
    """
    _with_gpu(monkeypatch)
    ort = (_runtime_dir(tmp_path, marker=marker) if exists
           else tmp_path / "ort_tensorrt")
    dialog = _dialog(tmp_path, monkeypatch, ort)
    assert dialog._trt_button.text() == verb
    assert dialog._trt_button.isEnabled()
    dialog.deleteLater()


def test_depth_session_and_installed_engines_are_reported_separately(
        app, tmp_path, monkeypatch):
    _with_gpu(monkeypatch)
    ort = _runtime_dir(tmp_path, marker=True)
    (ort / ".trt_verified").write_text("probe_model=DA3_BASE_756.ONNX\n")
    models = tmp_path / "models"
    models.mkdir()
    for name in ("da3_base_756.onnx", "da3_small_518.onnx"):
        (models / name).touch()
    status = "state=running provider=DirectML grid=518x518 fps=21.2"
    dialog = _dialog(tmp_path, monkeypatch, ort, depth_status=lambda: status)
    assert "1/2 depth models verified" in dialog._trt_label.text()
    assert "DirectML · 518x518 · 21.2 depth maps/s" in dialog._depth_label.text()
    status = "state=running provider=TensorRT grid=756x322 fps=24.0"
    dialog._refresh_depth()
    assert "TensorRT · 756x322" in dialog._depth_label.text()
    status = "state=off"
    dialog._refresh_depth()
    assert dialog._depth_label.isHidden()
    dialog.deleteLater()


def test_the_button_refuses_while_a_video_is_loaded(app, tmp_path, monkeypatch):
    """An engine build saturates the GPU for minutes at a time and the dialog's
    modality does not stop a decode. "Playback never dies for 3D"."""
    _with_gpu(monkeypatch)
    dialog = _dialog(tmp_path, monkeypatch, tmp_path / "ort_tensorrt",
                     playback_active=True)
    assert not dialog._trt_button.isEnabled()
    assert "Close the current video" in dialog._trt_button.toolTip()
    # And the handler itself refuses, so no code path can start the thread.
    dialog._start_trt()
    assert dialog._thread is None
    dialog.deleteLater()


def test_a_partial_download_is_the_users_to_discard_not_cancels(app, tmp_path,
                                                                monkeypatch):
    """Stage 2 keeps the staging directory on cancel ON PURPOSE, so a rerun
    re-fetches only what is missing rather than restarting 1.3 GB. Throwing it
    away is therefore an explicit choice, not a side effect of cancelling."""
    _with_gpu(monkeypatch)
    ort = tmp_path / "ort_tensorrt"
    staging = tmp_path / (ort.name + trt_fetcher.STAGING_SUFFIX)
    staging.mkdir()
    (staging / "nvinfer_10.dll").write_bytes(b"partial")

    dialog = _dialog(tmp_path, monkeypatch, ort)
    assert not dialog._discard_button.isHidden()
    dialog._discard_staging()
    assert not staging.exists()
    assert dialog._discard_button.isHidden()
    dialog.deleteLater()


def test_the_summary_quotes_the_download_when_engines_are_published():
    summary = _install_summary(1_411_000_000, 1_978_000_000, 3_100_000_000, 42,
                               21)
    assert "1.31 GB over the network" in summary
    assert "42 prebuilt engine file(s)" in summary
    assert "2.89 GB" in summary


def test_the_summary_quotes_the_hour_when_nothing_is_published():
    """Quoting only the download would understate the wait by a factor of a
    hundred: this is the path every non-Ada user takes."""
    summary = _install_summary(0, 0, 0, 0, 21)
    assert "1h 10m" in summary
    assert "21 graph(s)" in summary
    assert "over the network" not in summary


def _trt_worker(monkeypatch, tmp_path, state, verification=None, graphs=("g",),
                published=(), record=None):
    """A `_TrtWorker` with every remote and native step replaced.

    The orchestration is the production code here; only the four things that
    cost gigabytes, minutes or a GPU are injected.
    """
    from sylc.model_download_dialog import _TrtWorker

    record = {} if record is None else record
    gpu = trt_runtime.GpuInfo("NVIDIA GeForce RTX 4090", 89)
    monkeypatch.setattr(trt_runtime, "runtime_status",
                        lambda ort_dir, model_path=None:
                            trt_runtime.Status(state, "message", gpu))

    class _Plan:
        size = 2_000_000_000
        download_size = 1_400_000_000

    def resolve_plan(sm, opener=None, cancel=None):
        record["resolved"] = True
        return _Plan()

    def acquire_runtime(target, sm, **kwargs):
        record["acquired"] = True
        return []

    monkeypatch.setattr(trt_fetcher, "resolve_plan", resolve_plan)
    monkeypatch.setattr(trt_fetcher, "acquire_runtime", acquire_runtime)
    monkeypatch.setattr(trt_fetcher, "discard_staging",
                        lambda target: record.setdefault("discarded", True))
    monkeypatch.setattr(
        trt_engines, "probe_graphs",
        lambda dirs: tuple(trt_engines.Graph(path=n, width=756, height=756)
                           for n in graphs))
    monkeypatch.setattr(trt_engines, "list_published_engines",
                        lambda sm, **kwargs: published)
    monkeypatch.setattr(trt_engines, "acquire_engines",
                        lambda *a, **k: record.setdefault("fetched", True))
    if verification is not None:
        monkeypatch.setattr(trt_engines, "verify_runtime",
                            lambda ort_dir, graphs, **kwargs: verification)
    worker = _TrtWorker(str(tmp_path / "ort_tensorrt"), (str(tmp_path),))
    return worker, record


def _run_worker(worker, accept=True):
    """Drives `run()` synchronously, so the test cannot flake on thread timing.

    The confirmation is answered UP FRONT: `_wait_for_answer` polls an event
    that is already set, exactly as it would after the GUI thread showed the
    message box.
    """
    seen, finished = [], []
    worker.confirm.connect(seen.append)
    worker.done.connect(lambda ok, message: finished.append((ok, message)))
    worker.answer(accept)
    worker.run()
    return seen, finished


def test_the_worker_acquires_then_gets_engines_then_verifies(app, tmp_path,
                                                             monkeypatch):
    verification = trt_engines.Verification(
        ok=True, results=(object(),), marker_path="marker", elapsed=12.0)
    worker, record = _trt_worker(
        monkeypatch, tmp_path, trt_runtime.NOT_INSTALLED,
        verification=verification,
        published=(trt_engines.EngineFile(name="one.engine", path="p",
                                          size=54_466_204, sha256=None),))
    seen, finished = _run_worker(worker)

    assert seen, "the user must be told the size before a gigabyte moves"
    assert record.get("resolved") and record.get("acquired")
    assert record.get("fetched")
    assert finished == [(True, "TensorRT verified for 1 graph(s) in 12s.")]


def test_the_worker_does_not_re_download_a_runtime_already_on_disk(app,
                                                                   tmp_path,
                                                                   monkeypatch):
    """Stage 2's output is COMPLETE and merely unproven. Asking the user to
    accept 1.3 GB to reach a directory that is already there would be a false
    statement about the work ahead."""
    verification = trt_engines.Verification(True, (object(),), "marker", 5.0)
    worker, record = _trt_worker(monkeypatch, tmp_path, trt_runtime.UNVERIFIED,
                                 verification=verification)
    _seen, finished = _run_worker(worker)
    assert "resolved" not in record and "acquired" not in record
    # And the leftover staging beside a complete install is cleaned up here,
    # which is the one moment the answer is unambiguous.
    assert record.get("discarded")
    assert finished[0][0] is True


def test_declining_the_confirmation_moves_nothing(app, tmp_path, monkeypatch):
    worker, record = _trt_worker(monkeypatch, tmp_path,
                                 trt_runtime.NOT_INSTALLED)
    _seen, finished = _run_worker(worker, accept=False)
    assert "acquired" not in record and "fetched" not in record
    assert finished == [(False, "Cancelled.")]


def test_the_worker_refuses_when_no_depth_model_is_installed(app, tmp_path,
                                                             monkeypatch):
    """There would be nothing to build an engine for, and a marker attesting no
    graph re-opens the whole directory."""
    worker, record = _trt_worker(monkeypatch, tmp_path, trt_runtime.UNVERIFIED,
                                 graphs=())
    seen, finished = _run_worker(worker)
    assert not seen, "nothing to confirm -- the work cannot be done at all"
    assert finished[0][0] is False
    assert "No depth model is installed" in finished[0][1]


def test_an_unreachable_engine_repository_falls_back_to_local_compilation(
        app, tmp_path, monkeypatch):
    """The published cache is an optimisation. Failing the install over it would
    deny TensorRT to a user whose only real cost is time."""
    verification = trt_engines.Verification(True, (object(),), "marker", 90.0)
    worker, record = _trt_worker(monkeypatch, tmp_path, trt_runtime.UNVERIFIED,
                                 verification=verification)

    def unreachable(sm, **kwargs):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr(trt_engines, "list_published_engines", unreachable)
    _seen, finished = _run_worker(worker)
    assert "fetched" not in record
    assert finished[0][0] is True


def test_a_failed_verification_names_the_graphs_and_says_directml_stays(
        app, tmp_path, monkeypatch):
    failed = trt_engines.ProbeResult(
        name="da3_base_518.onnx", width=518, height=518, ok=False,
        elapsed=3.0, detail="RESULT=EXCEPTION", ort_version="?")
    passed = trt_engines.ProbeResult(
        name="da3_base_756.onnx", width=756, height=756, ok=True,
        elapsed=4.0, detail="RESULT=OK", ort_version="1.28.0")
    verification = trt_engines.Verification(False, (passed, failed), None, 7.0)
    worker, _record = _trt_worker(monkeypatch, tmp_path, trt_runtime.UNVERIFIED,
                                  verification=verification)
    _seen, finished = _run_worker(worker)
    ok, message = finished[0]
    assert ok is False
    assert "da3_base_518.onnx" in message
    assert "DirectML" in message


def test_a_cancelled_verification_says_the_engines_were_kept(app, tmp_path,
                                                             monkeypatch):
    """Every engine that did build stays in the cache, so a rerun resumes
    cheaply rather than starting over."""
    def cancelled(ort_dir, graphs, **kwargs):
        raise trt_engines.TrtEngineCancelled("cancelled after 3 of 21 graph(s)")

    worker, _record = _trt_worker(monkeypatch, tmp_path, trt_runtime.UNVERIFIED)
    monkeypatch.setattr(trt_engines, "verify_runtime", cancelled)
    _seen, finished = _run_worker(worker)
    ok, message = finished[0]
    assert ok is False
    assert "3 of 21" in message and "kept" in message
