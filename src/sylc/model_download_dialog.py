# model_download_dialog.py
"""Qt front end for model_fetcher, trt_fetcher, trt_engines and matte_fetcher.

Separate from SyLC_3D_Player.py on purpose: that file is already ~10k lines, and
this dialog has one job. It knows nothing about the player -- it takes a
manifest path and the directories to work in, and reports what it did.
"""
import os
import threading

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox,
                               QProgressBar, QPushButton, QVBoxLayout)

from sylc import matte_fetcher
from sylc import model_fetcher
from sylc import trt_engines
from sylc import trt_fetcher
from sylc import trt_runtime
from sylc.i18n import tr, tr_later


def _human(n):
    # Binary units: this is what Windows Explorer shows for the same byte
    # counts, and what every SyLC document quotes. A decimal split would make
    # the dialog the lone outlier, disagreeing with the user's own file manager.
    return f"{n/2**30:.2f} GB" if n >= 2**30 else f"{n/2**20:.0f} MB"


def _install_summary(runtime_wire, runtime_disk, engine_bytes, engine_files,
                     graphs):
    """What the user is agreeing to, in bytes and in minutes.

    Built here rather than in the worker's message because it is the one place
    the two halves of the operation are visible at once: a runtime download that
    is measured in gigabytes, and a verification that is measured either in
    gigabytes (the published engines) or in HOURS (a local compile). Quoting
    only the first would understate the wait by a factor of a hundred.
    """
    lines = []
    if runtime_wire:
        lines.append(tr("Download the TensorRT runtime: {runtime_wire} over the network, {runtime_disk} on disk.", runtime_wire=_human(runtime_wire), runtime_disk=_human(runtime_disk)))
    if engine_files:
        lines.append(tr("Download {engine_files} prebuilt engine file(s) for this GPU: {engine_bytes}.", engine_files=engine_files, engine_bytes=_human(engine_bytes)))
        lines.append(tr("Then build and test all {graphs} graph(s) against them, which takes a few minutes.", graphs=graphs))
    else:
        estimate = trt_engines._duration(
            graphs * trt_engines.ESTIMATED_COMPILE_S_PER_GRAPH)
        lines.append(tr("Compile a TensorRT engine for each of {graphs} graph(s) on this machine. No prebuilt engines are published for this GPU and TensorRT version, so this takes roughly {estimate} and cannot be made faster.", graphs=graphs, estimate=estimate))
    lines.append("")
    lines.append(tr("Each engine is built in a separate process, so a TensorRT "
                 "fault is reported rather than taking the player down. You can "
                 "cancel between graphs; everything already built is kept."))
    return "\n".join(lines)


class _Worker(QObject):
    # qint64, NOT int. PySide6 marshals a bare `int` signal argument to a 32-bit
    # C int, and the Base pack is 3 938 318 270 bytes -- over that limit before a
    # single chunk is written. The emit does not raise: it SUCCEEDS and delivers
    # -356 649 026, so the progress bar computes a negative percentage and stays
    # frozen at 0% for the whole 3.67 GB while reporting "-0.36 GB", with no
    # error anywhere. Small (1 006 501 134) stays under 2^31, so the failure
    # lands only on the pack this feature exists to serve.
    progress = Signal(str, "qint64", "qint64")  # file name, pack done, pack total
    done = Signal(bool, str)                    # ok, message

    def __init__(self, manifest, pack_key, dest_dir):
        super().__init__()
        self._manifest = manifest
        self._pack_key = pack_key
        self._dest = dest_dir
        self.cancel = threading.Event()

    def run(self):
        try:
            fetched = model_fetcher.download_pack(
                self._manifest, self._pack_key, self._dest,
                progress=lambda name, fd, ft, pd, pt:
                    self.progress.emit(name, pd, pt),
                cancel=self.cancel)
        except model_fetcher.ModelFetchCancelled:
            self.done.emit(False, tr("Cancelled — resume any time, "
                                  "already-downloaded files are kept."))
        except model_fetcher.NotEnoughSpace as exc:
            self.done.emit(False, tr("Not enough disk space: {exc}", exc=exc))
        except Exception as exc:                       # network, disk, HTTP
            self.done.emit(False, tr("Download failed: {exc}", exc=exc))
        else:
            self.done.emit(True, tr("{fetched} file(s) installed.", fetched=len(fetched)))


class _TrtWorker(QObject):
    """Acquire the runtime, get engines, verify, write the marker -- or none.

    One worker for the whole chain because the three steps share one cancel and
    one progress path, and because stopping between them would leave the user
    holding exactly the state stage 2 called a dead end: a complete runtime the
    player still refuses, because nothing has proved an engine can be built
    against it.

    Nothing here writes `.trt_verified`. Only `trt_engines.verify_runtime` does,
    and only after every graph has really been built and has really produced
    numerically correct output on this GPU.
    """
    progress = Signal(str, "qint64", "qint64")   # message, done, total
    confirm = Signal(str)                        # summary; answered by answer()
    done = Signal(bool, str)

    def __init__(self, ort_dir, models_dirs):
        super().__init__()
        self._ort_dir = ort_dir
        self._models_dirs = tuple(models_dirs or ())
        self.cancel = threading.Event()
        self._answered = threading.Event()
        self._accepted = False

    def answer(self, accepted):
        """Called on the GUI thread once the confirmation has been shown."""
        self._accepted = bool(accepted)
        self._answered.set()

    def _report(self, message, done=0, total=1):
        self.progress.emit(message, int(done), int(total))

    def _wait_for_answer(self):
        # Polled rather than a bare wait() so a Cancel or a dialog close during
        # the confirmation is honoured instead of parking this thread forever.
        while not self._answered.wait(0.1):
            if self.cancel.is_set():
                return False
        return self._accepted and not self.cancel.is_set()

    def run(self):
        try:
            ok, message = self._run()
        except trt_fetcher.TrtFetchCancelled:
            self.done.emit(False, tr("Cancelled — rerun to resume; every file "
                                  "already downloaded is kept."))
        except trt_engines.TrtEngineCancelled as exc:
            self.done.emit(False, tr("Cancelled ({exc}) — rerun to resume; every engine already built is kept.", exc=exc))
        except trt_fetcher.NotEnoughSpace as exc:
            self.done.emit(False, tr("Not enough disk space: {exc}", exc=exc))
        except (trt_fetcher.TrtFetchError, trt_engines.TrtEngineError) as exc:
            self.done.emit(False, str(exc))
        except Exception as exc:                       # network, disk, HTTP
            self.done.emit(False, tr("TensorRT setup failed: {exc}", exc=exc))
        else:
            self.done.emit(ok, message)

    def _run(self):
        self._report(tr("Checking the current runtime…"))
        status = trt_runtime.runtime_status(self._ort_dir)
        if status.gpu is None or status.state == trt_runtime.UNSUPPORTED_SM:
            return False, status.message

        # Resolve only what is actually missing. An `unverified` runtime is
        # COMPLETE -- stage 2 assembled it and stopped, by design -- so asking
        # the user to accept a 1.3 GB download to reach a directory that is
        # already on disk would be a false statement about the work ahead.
        plan = None
        if status.state in (trt_runtime.NOT_INSTALLED, trt_runtime.INCOMPLETE):
            self._report(tr("Resolving the TensorRT runtime…"))
            plan = trt_fetcher.resolve_plan(status.gpu.sm, cancel=self.cancel)

        graphs = trt_engines.probe_graphs(self._models_dirs)
        if not graphs:
            return False, (tr("No depth model is installed, so there is nothing "
                           "to build an engine for. Download Small or Base "
                           "first."))

        # The fast route, and it is only ever a shortcut: a published set turns
        # ~70 minutes of compilation into a download plus a few minutes of
        # verification. Its absence is not an error -- it is the ordinary case
        # for every GPU but Ada today.
        self._report(tr("Looking for prebuilt engines…"))
        try:
            entries = trt_engines.list_published_engines(status.gpu.sm)
        except Exception:
            # Unreachable repository, changed API, anything: the local compile
            # route still works and is the whole reason it exists. Failing the
            # install here would deny TensorRT over an optional optimisation.
            entries = ()
        cache = trt_engines.cache_dir(self._ort_dir)
        missing = [e for e in entries
                   if not os.path.exists(os.path.join(cache, e.name))]

        self.confirm.emit(_install_summary(
            plan.download_size if plan else 0, plan.size if plan else 0,
            sum(e.size for e in missing), len(missing), len(graphs)))
        if not self._wait_for_answer():
            return False, tr("Cancelled.")

        if plan is not None:
            trt_fetcher.acquire_runtime(
                self._ort_dir, status.gpu.sm, plan=plan, cancel=self.cancel,
                progress=lambda name, have, size, done, total: self._report(
                    tr("Downloading the TensorRT runtime — {name}", name=name), done, total))
        elif trt_fetcher.discard_staging(self._ort_dir):
            # Nothing to acquire, and a staging directory from an abandoned or
            # superseded run is sitting beside a complete install. Stage 2
            # deliberately leaves that judgement to the caller -- "a call that
            # reports nothing to do should not also remove a gigabyte" -- and
            # this is the caller, at the one moment the answer is unambiguous.
            self._report(tr("Removed a leftover partial download."))

        if missing:
            trt_engines.acquire_engines(
                self._ort_dir, status.gpu.sm, entries=missing,
                progress=self._report, cancel=self.cancel)

        verification = trt_engines.verify_runtime(
            self._ort_dir, graphs, progress=self._report, cancel=self.cancel)
        if verification.ok:
            return True, (tr("TensorRT verified for {results} graph(s) in {elapsed}.", results=len(verification.results), elapsed=trt_engines._duration(verification.elapsed)))
        failed = ", ".join(r.name for r in verification.failed)
        return False, (tr("No marker was written: {failed} of {results} graph(s) failed to build ({names}). The player keeps using DirectML.", failed=len(verification.failed), results=len(verification.results), names=failed))


def _matte_summary(manifest, directory, gpu_name):
    """What the user is agreeing to before 3.1 GiB start moving: the sizes, the
    place, and the licence -- MatAnyone 2 is its authors' work under their
    terms, fetched from their servers, and accepting those terms is the user's
    act, not something the player may do on their behalf."""
    return "\n".join((
        tr("Install the human matte (MatAnyone 2)?"),
        "",
        tr("It follows the people on screen frame by frame, so the 2D→3D "
        "conversion keeps their outline clean against the background."),
        "",
        tr("•  Download: {size}, from python.org, pytorch.org, pypi.org and github.com — every file is checked against its published SHA-256.", size=_human(manifest.size)),
        tr("•  On disk: {installed_size}, in {directory}", installed_size=_human(manifest.installed_size), directory=directory),
        tr("•  Runs on: {gpu_name}", gpu_name=gpu_name),
        "",
        tr("MatAnyone 2 is distributed by its authors under the {licence_name}. Installing it means you accept that licence:", licence_name=manifest.licence_name),
        manifest.licence_url,
        "",
        tr("You can cancel at any time and resume later; what is already "
        "downloaded is kept.")))


def _matte_piece(name):
    """A file name the status line can show: "torch-2.10.0+cu128-cp314-…whl"
    reads as noise, "torch" is what is being unpacked."""
    if name.startswith("matanyone2-src--") or name.endswith(".pth"):
        return "MatAnyone 2"
    if name.startswith("python-"):
        return "Python"
    return name.split("-", 1)[0].replace("_", " ")


class _MatteWorker(QObject):
    """Confirm, download, assemble, check -- one worker, one cancel.

    The confirmation is asked from here, as for TensorRT, so the whole
    operation is one thing the dialog started and one thing it can cancel.
    Nothing here decides whether the runtime is usable: `matte_fetcher.install`
    writes the marker only after the assembled interpreter has imported the
    matte and reached the GPU.
    """
    progress = Signal(str, "qint64", "qint64")   # message, done, total
    confirm = Signal(str)                        # summary; answered by answer()
    done = Signal(bool, str)

    def __init__(self, manifest, target, gpu_name):
        super().__init__()
        self._manifest = manifest
        self._target = target
        self._gpu_name = gpu_name
        self.cancel = threading.Event()
        self._answered = threading.Event()
        self._accepted = False

    def answer(self, accepted):
        """Called on the GUI thread once the confirmation has been shown."""
        self._accepted = bool(accepted)
        self._answered.set()

    def _wait_for_answer(self):
        while not self._answered.wait(0.1):
            if self.cancel.is_set():
                return False
        return self._accepted and not self.cancel.is_set()

    def _on_progress(self, stage, name, done, total):
        if stage == matte_fetcher.DOWNLOAD:
            self.progress.emit(
                tr("Downloading the human matte — {done} of {total}", done=_human(done), total=_human(total)), int(done), int(total))
        elif stage == matte_fetcher.UNPACK:
            self.progress.emit(tr("Installing {piece}…", piece=_matte_piece(name)),
                               int(done), int(total))
        else:
            # total 0: the bar shows activity, there is nothing to count.
            self.progress.emit(tr("Checking the installed matte on the GPU — "
                               "the first start takes a minute…"), 0, 0)

    def run(self):
        try:
            self.confirm.emit(_matte_summary(
                self._manifest, self._target, self._gpu_name))
            if not self._wait_for_answer():
                self.done.emit(False, tr("Cancelled."))
                return
            matte_fetcher.install(self._manifest, self._target,
                                  progress=self._on_progress,
                                  cancel=self.cancel)
        except model_fetcher.ModelFetchCancelled:
            self.done.emit(False, tr("Cancelled — click Resume to continue; "
                                  "everything already downloaded is kept."))
        except model_fetcher.NotEnoughSpace as exc:
            self.done.emit(False, tr("Not enough disk space: {exc}", exc=exc))
        except model_fetcher.ModelFetchError as exc:
            self.done.emit(False, tr("The human matte was not installed: {exc}", exc=exc))
        except Exception as exc:                       # network, disk, HTTP
            self.done.emit(False, tr("The human matte was not installed: {exc}", exc=exc))
        else:
            self.done.emit(True, tr("Human matte installed — it is used from the "
                                 "next 2D→3D frame on."))


# The labels written in models/MANIFEST.json, for the catalog.
tr_later("Small — all three presets")
tr_later("Base — maximum quality")


class ModelDownloadDialog(QDialog):
    def __init__(self, manifest_path, models_dir, parent=None, ort_dir=None,
                 models_dirs=None, playback_active=False,
                 matte_manifest_path=None, matte_dirs=None,
                 matte_install_dir=None, matte_runtime_found=False,
                 start_matte_install=False, depth_status=None):
        super().__init__(parent)
        self.setWindowTitle(tr("2D→3D depth models"))
        self.setMinimumWidth(560)
        self._models_dir = models_dir
        # The candidate `ort_tensorrt` directory, resolved by the player and
        # handed over the same way models_dir is -- this dialog knows nothing
        # about the player. None means "no runtime directory known", which the
        # status row reports from GPU detection alone.
        self._ort_dir = ort_dir
        # Every directory the player searches for depth models, because the
        # engine probe must build every graph the player can OPEN, and the
        # player looks in three places (next to the exe, the source tree, the
        # per-user fallback) while downloads land in exactly one of them.
        self._models_dirs = tuple(models_dirs or (models_dir,))
        # An engine build saturates the GPU for minutes at a time. Modality
        # keeps the user out of the player's controls but does not stop a
        # decode, so the player says whether a file is loaded and the TensorRT
        # action refuses while one is -- "playback never dies for 3D".
        self._playback_active = bool(playback_active)
        self._manifest = model_fetcher.load_manifest(manifest_path)
        # The manifest pins a commit SHA. Until the model repository is actually
        # published the placeholder is still in there, and every URL built from
        # it resolves to nothing -- so a Download click would spend the user's
        # click on "Download failed: HTTP Error 404: Not Found", which reads as
        # a broken project rather than as an unfinished one. Say so up front and
        # keep the buttons off (refresh() honours this too).
        self._unpublished = self._manifest.revision == "PENDING_UPLOAD"
        self._thread = None
        self._worker = None
        # The human matte, the fourth thing this dialog provisions. Its
        # manifest travels with the player like the depth one; a build without
        # it simply has no row. The host says where an install is looked for,
        # where a new one goes, and whether the player already finds a runtime
        # it can run (a developer's own environment counts) -- this dialog
        # still knows nothing about the player.
        self._matte_manifest = None
        if matte_manifest_path:
            try:
                self._matte_manifest = matte_fetcher.load_manifest(
                    matte_manifest_path)
            except (OSError, ValueError, KeyError):
                self._matte_manifest = None
        self._matte_target = matte_install_dir
        self._matte_dirs = tuple(matte_dirs or (
            (matte_install_dir,) if matte_install_dir else ()))
        self._matte_runtime_found = bool(matte_runtime_found)
        self._matte_gpu = (trt_runtime.detect_gpu()
                           if self._matte_manifest is not None else None)
        self.matte_installed = False     # set when THIS dialog installed it

        self._layout = QVBoxLayout(self)
        self._layout.addWidget(QLabel(
            tr("The depth models are downloaded separately so the player itself "
            "stays small. Small alone makes all three presets work; Base is the "
            "quality upgrade.")))
        self._rows = {}
        for key, pack in self._manifest.packs.items():
            row = QHBoxLayout()
            label = QLabel()
            button = QPushButton(tr("Download"))
            button.clicked.connect(lambda _c=False, k=key: self._start(k))
            row.addWidget(label, 1)
            row.addWidget(button)
            self._layout.addLayout(row)
            self._rows[key] = (label, button)

        # A third row, below the packs, for the optional TensorRT runtime.
        trt_row = QHBoxLayout()
        self._trt_label = QLabel()
        self._trt_button = QPushButton(tr("Install"))
        self._trt_button.clicked.connect(self._start_trt)
        trt_row.addWidget(self._trt_label, 1)
        trt_row.addWidget(self._trt_button)
        self._layout.addLayout(trt_row)
        # The install state and the provider of a live ORT session can differ,
        # especially after an aspect switch or a new model pack.
        self._depth_status = depth_status
        self._depth_label = QLabel()
        self._depth_label.setWordWrap(True)
        self._layout.addWidget(self._depth_label)
        self._refresh_depth()
        if depth_status is not None:
            timer = QTimer(self)
            timer.timeout.connect(self._refresh_depth)
            self.finished.connect(lambda _result: timer.stop())
            timer.start(2000)

        # And a fourth for the human matte: same shape, same place to look.
        self._matte_label = self._matte_button = None
        if self._matte_manifest is not None and self._matte_target:
            matte_row = QHBoxLayout()
            self._matte_label = QLabel()
            self._matte_button = QPushButton(tr("Install"))
            self._matte_button.clicked.connect(self._start_matte)
            matte_row.addWidget(self._matte_label, 1)
            matte_row.addWidget(self._matte_button)
            self._layout.addLayout(matte_row)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setVisible(False)
        self._layout.addWidget(self._bar)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._layout.addWidget(self._status)

        self._cancel_button = QPushButton(tr("Cancel"))
        self._cancel_button.setVisible(False)
        self._cancel_button.clicked.connect(self._cancel)
        # Stage 2's staging directory survives a cancel on purpose, so a rerun
        # re-fetches only what is missing rather than restarting a 1.3 GB
        # transfer. Throwing it away is therefore the user's decision, not a
        # side effect of cancelling -- which is what this button is.
        self._discard_button = QPushButton(tr("Discard partial download"))
        self._discard_button.setVisible(False)
        self._discard_button.clicked.connect(self._discard_staging)
        self._close_button = QPushButton(tr("Close"))
        self._close_button.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self._discard_button)
        buttons.addWidget(self._cancel_button)
        buttons.addWidget(self._close_button)
        self._layout.addLayout(buttons)

        self.refresh()
        if self._unpublished:
            self._status.setText(
                tr("The model repository has not been published yet — this build "
                "cannot download them."))
        if start_matte_install and self._matte_can_install():
            # The menu's "Human matte" row was clicked with nothing installed:
            # the click already said what is wanted, so the dialog opens on the
            # confirmation instead of asking for a second click.
            QTimer.singleShot(0, self._start_matte)

    def refresh(self):
        # Two independent reasons a pack cannot be fetched right now. refresh()
        # runs after every state change, so it -- not __init__ -- is what has to
        # keep the buttons off for an unpublished manifest.
        blocked = self._thread is not None or self._unpublished
        for key, status in model_fetcher.pack_status(
                self._manifest, self._models_dir).items():
            label, button = self._rows[key]
            pack = self._manifest.packs[key]
            if status.complete:
                label.setText(tr("{label} — installed ({size})", label=tr(pack.label), size=_human(pack.size)))
                button.setText(tr("Re-download"))
            else:
                label.setText(
                    tr("{label} — {installed}/{total} files, {missing_bytes} to download", label=tr(pack.label), installed=status.installed, total=status.total, missing_bytes=_human(status.missing_bytes)))
                button.setText(tr("Download"))
            button.setEnabled(not blocked)
        self._refresh_trt()
        self._refresh_matte()

    def _refresh_depth(self):
        status = self._depth_status() if self._depth_status else None
        fields = dict(token.split("=", 1) for token in (status or "").split()
                      if "=" in token)
        active = fields.get("state") == "running" and fields.get("provider")
        self._depth_label.setVisible(bool(active))
        if active:
            parts = [tr("Depth in use · {provider}", provider=fields['provider'])]
            if fields.get("grid") not in (None, "-", "0x0"):
                parts.append(fields["grid"])
            if "fps" in fields:
                parts.append(tr("{fps} depth maps/s", fps=fields['fps']))
            self._depth_label.setText(" · ".join(parts))

    def _refresh_trt(self):
        """Re-reads the TensorRT runtime's state from disk.

        Deliberately in refresh() rather than only in __init__: an install
        writes INTO that directory and the row has to follow it without a second
        mechanism.
        """
        status = trt_runtime.runtime_status(self._ort_dir)
        label = tr("TensorRT — {message}", message=status.message)
        if status.state == trt_runtime.READY:
            graphs = trt_engines.probe_graphs(self._models_dirs)
            marker = os.path.join(self._ort_dir, trt_engines.TRT_VERIFIED_MARKER)
            verified = trt_runtime.verified_models(marker)
            count = sum(g.name.lower() in verified for g in graphs)
            if verified and count < len(graphs):
                label = (tr("TensorRT — {count}/{graphs} depth models verified. Re-verify to include new models.", count=count, graphs=len(graphs)))
        self._trt_label.setWordWrap(True)
        self._trt_label.setText(label)
        # Greyed only for the two verdicts the user can do nothing about. The
        # rest are states an install will move out of, so they stay live text.
        actionable = status.state not in (trt_runtime.NO_GPU,
                                          trt_runtime.UNSUPPORTED_SM)
        self._trt_label.setEnabled(actionable)
        # The full device name, which the row itself shortens to keep one line.
        self._trt_label.setToolTip(status.gpu.name if status.gpu else "")

        # Three verbs for three different amounts of work, because they are not
        # the same offer. "Install" downloads ~1.3 GB and then verifies;
        # "Verify" only builds engines against a runtime already on disk;
        # "Re-verify" re-attests a working install, which is what a newly
        # downloaded model pack needs, since the marker names graphs and a graph
        # it does not name gets DirectML.
        self._trt_button.setVisible(actionable)
        self._trt_button.setText(
            tr("Verify") if status.state == trt_runtime.UNVERIFIED else
            tr("Re-verify") if status.state == trt_runtime.READY else tr("Install"))
        self._trt_button.setEnabled(
            actionable and self._thread is None and not self._playback_active)
        self._trt_button.setToolTip(
            tr("Close the current video first — building TensorRT engines uses "
            "the GPU for minutes at a time.") if self._playback_active else "")

        staged = self._ort_dir and os.path.isdir(
            trt_fetcher.staging_dir(self._ort_dir))
        staged = staged or (self._matte_label is not None and os.path.isdir(
            matte_fetcher.staging_dir(self._matte_target)))
        self._discard_button.setVisible(bool(staged) and self._thread is None)

    def _matte_status(self):
        return matte_fetcher.status(self._matte_manifest, self._matte_dirs,
                                    self._matte_target)

    def _matte_gpu_ok(self):
        gpu = self._matte_gpu
        return (gpu is not None
                and gpu.sm >= self._matte_manifest.min_compute_capability)

    def _matte_can_install(self):
        return (self._matte_label is not None and self._thread is None
                and not self._matte_runtime_found and self._matte_gpu_ok()
                and not self._matte_status().installed)

    def _refresh_matte(self):
        """Re-reads the human matte's state from disk -- in refresh() for the
        same reason as the TensorRT row: an install changes it under us."""
        if self._matte_label is None:
            return
        label, button = self._matte_label, self._matte_button
        manifest = self._matte_manifest
        status = self._matte_status()
        gpu = self._matte_gpu
        actionable = True
        if status.installed:
            text, verb = tr("installed ({installed_size})", installed_size=_human(manifest.installed_size)), None
        elif self._matte_runtime_found:
            text, verb = tr("installed (developer runtime)"), None
        elif gpu is None:
            text, verb = tr("needs an NVIDIA graphics card"), None
            actionable = False
        elif not self._matte_gpu_ok():
            text, verb = (tr("{short_name} is older than its PyTorch build supports", short_name=gpu.short_name)), None
            actionable = False
        elif status.state == matte_fetcher.PARTIAL:
            text = (tr("install interrupted, {missing_bytes} left to download", missing_bytes=_human(status.missing_bytes)))
            verb = tr("Resume")
        else:
            text = tr("not installed, {size} to download", size=_human(manifest.size))
            verb = tr("Install")
        label.setText(tr("Human matte (MatAnyone 2) — {value}", value=text))
        # Greyed only for the verdicts the user can do nothing about here.
        label.setEnabled(actionable)
        label.setToolTip(
            tr("Keeps people cleanly separated from the background in 2D→3D conversion. Non-commercial licence: {licence_name}.", licence_name=manifest.licence_name))
        button.setVisible(verb is not None)
        if verb is not None:
            button.setText(verb)
        button.setEnabled(verb is not None and self._thread is None)

    def _start(self, pack_key):
        if self._thread is not None or self._unpublished:
            return
        self._begin(_Worker(self._manifest, pack_key, self._models_dir),
                    self._on_progress)

    def _start_trt(self):
        if self._thread is not None or self._playback_active:
            return
        worker = _TrtWorker(self._ort_dir, self._models_dirs)
        worker.confirm.connect(self._on_confirm)
        self._begin(worker, self._on_trt_progress)

    def _start_matte(self):
        if not self._matte_can_install():
            return
        gpu = self._matte_gpu
        worker = _MatteWorker(self._matte_manifest, self._matte_target,
                              gpu.name if gpu else "")
        worker.confirm.connect(self._on_matte_confirm)
        self._begin(worker, self._on_matte_progress)

    def _begin(self, worker, progress_slot):
        self._worker = worker
        self._thread = QThread(self)
        worker.moveToThread(self._thread)
        self._thread.started.connect(worker.run)
        worker.progress.connect(progress_slot)
        worker.done.connect(self._on_done)
        self._bar.setValue(0)
        self._bar.setVisible(True)
        self._cancel_button.setVisible(True)
        self._close_button.setEnabled(False)
        self.refresh()
        self._thread.start()

    def _on_confirm(self, summary):
        """Runs on the GUI thread; the worker is parked until it is answered."""
        worker = self._worker
        if worker is None:
            return
        answer = QMessageBox.question(
            self, tr("Set up TensorRT"), summary,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        worker.answer(answer == QMessageBox.StandardButton.Ok)

    def _on_matte_confirm(self, summary):
        worker = self._worker
        if worker is None:
            return
        answer = QMessageBox.question(
            self, tr("Install the human matte"), summary,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        worker.answer(answer == QMessageBox.StandardButton.Ok)

    def _on_matte_progress(self, message, done, total):
        # total 0 is the fetcher's "nothing to count" (the GPU check): the bar
        # then shows activity rather than a percentage it does not have.
        if total > 0:
            self._bar.setRange(0, 100)
            self._bar.setValue(int(done * 100 / total))
        else:
            self._bar.setRange(0, 0)
        self._status.setText(message)

    def _on_progress(self, name, done, total):
        # Pack-level only. Six files now transfer at once, so `name` changes
        # several times a second and a per-file label reads as a glitch rather
        # than as progress. The bar and the byte count are the honest signal;
        # the worker still sends the name (the signal shape is unchanged) and
        # nothing here needs it.
        self._bar.setValue(int(done * 100 / total) if total else 0)
        self._status.setText(tr("{done} of {total}", done=_human(done), total=_human(total)))

    def _on_trt_progress(self, message, done, total):
        # The message IS the report here, and it has to be: the three phases
        # count different things (bytes, then bytes again, then graphs), and a
        # bar alone cannot say which of 21 engine builds is running or how long
        # it has been running for.
        self._bar.setValue(int(done * 100 / total) if total else 0)
        self._status.setText(message)

    def _on_done(self, ok, message):
        if ok and isinstance(self._worker, _MatteWorker):
            self.matte_installed = True
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self._worker = None
        self._bar.setRange(0, 100)
        self._bar.setVisible(False)
        self._cancel_button.setVisible(False)
        self._close_button.setEnabled(True)
        self._status.setText(message)
        self.refresh()

    def _cancel(self):
        worker = self._worker
        if worker is not None:
            worker.cancel.set()
            # A worker parked on its confirmation would otherwise never see the
            # cancel: it is waiting on an answer, not on the event.
            if hasattr(worker, "answer"):
                worker.answer(False)
        self._status.setText(
            tr("Cancelling…") if isinstance(worker, (_Worker, _MatteWorker)) else
            tr("Cancelling — an engine build already running finishes first, so "
            "its work is not thrown away…"))

    def _discard_staging(self):
        if self._thread is not None:
            return
        discarded = bool(self._ort_dir) and trt_fetcher.discard_staging(
            self._ort_dir)
        if self._matte_label is not None and matte_fetcher.discard_staging(
                self._matte_target):
            discarded = True
        if discarded:
            self._status.setText(tr("Partial download discarded."))
        self.refresh()

    def reject(self):
        # Closing mid-download would leave the worker writing into a dialog that
        # no longer exists. Cancel and let _on_done close it.
        if self._thread is not None:
            self._cancel()
            return
        super().reject()
