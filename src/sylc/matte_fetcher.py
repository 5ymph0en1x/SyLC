# matte_fetcher.py
"""Installs the human matte (MatAnyone 2) on demand, beside the player.

STDLIB ONLY, and NO Qt import -- the same two rules as model_fetcher.py and
trt_fetcher.py, for the same two reasons: this module is compiled into the
frozen player, and the whole download/assemble path has to be testable without
a QApplication. The Qt layer is model_download_dialog.py.

WHAT IS INSTALLED, AND WHY IT IS NOT IN THE PLAYER

The matte runs in a PyTorch process of its own (synth3d_matting_service.py
talks to it over stdio). That process needs a Python interpreter, PyTorch with
its CUDA libraries, a handful of pure-Python packages, the MatAnyone 2 sources
and its checkpoints: 3.1 GiB to download, about 5 GiB on disk, and MatAnyone 2
is under the S-Lab License 1.0 -- non-commercial, so the player may not ship it.
Both facts point the same way as for the depth models: fetched on demand, from
the publishers' own servers, never redistributed.

NO INSTALLER RUNS ON THE USER'S MACHINE. There is no pip, no uv, no venv, no
build step and no dependency resolution here. `models/MATTE_MANIFEST.json`
(written by tools_dev/gen_matte_manifest.py) names every file with its size and
SHA-256: the python.org embeddable interpreter, the wheels, one source archive,
the MatAnyone 2 files at a pinned commit, the checkpoints. A wheel is a zip, so
installing it is extracting it. The result is the exact set of bytes the matte
was developed and measured against, on every machine, forever -- "newest at
install time" is how a feature that worked yesterday breaks with no change on
our side.

THE LAYOUT, under one directory (`matanyone2/` beside the executable, or under
%LOCALAPPDATA%\\SyLC when that is read-only):

    python/                     the interpreter, python.exe at its root
    python/Lib/site-packages/   every package, matanyone2 included
    weights/                    the two checkpoints
    weights/torch-cache/        the torch.hub backbones the worker's model
                                constructors ask for (TORCH_HOME points here,
                                so a start never reaches for the network)
    LICENSE-MATANYONE2.txt      the licence the user accepted
    .installed                  JSON marker, written LAST

Everything is assembled in `<directory>.partial` and renamed into place only
after the assembled interpreter has imported the matte's own modules and
reached the GPU. A directory without `.installed` is therefore never offered to
the player, and a cancelled or failed run leaves the downloads where a rerun
picks them up.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass

from sylc import model_fetcher
from sylc.model_fetcher import (ModelFetchCancelled, ModelFetchError,
                                NotEnoughSpace)

INSTALL_DIRNAME = "matanyone2"
MANIFEST_NAME = "MATTE_MANIFEST.json"
MARKER_NAME = ".installed"
LICENCE_NAME = "LICENSE-MATANYONE2.txt"
STAGING_SUFFIX = ".partial"
RETIRED_SUFFIX = ".old"
PER_USER_DIRNAME = "SyLC"

PYTHON_EXE = os.path.join("python", "python.exe")
CHECKPOINT = os.path.join("weights", "matanyone2.pth")
SEED_CHECKPOINT = os.path.join("weights",
                               "lraspp_mobilenet_v3_large-d234d4ea.pth")

_EMPTY_SHA256 = ("e3b0c44298fc1c149afbf4c8996fb924"
                 "27ae41e4649b934ca495991b7852b855")

# Inside the staging directory only; neither survives into the install.
_DOWNLOADS = "downloads"
_JOURNAL = ".progress.json"

# One file is 92% of the transfer, so the pool is not where the time goes here:
# it only keeps the sixty small files from queueing behind it. Four is enough
# for that and polite to four different hosts.
DEFAULT_WORKERS = 4

# Some hosts answer the default "Python-urllib/3.x" with a 403. A plain product
# token, with nothing about the machine or the user in it.
USER_AGENT = "SyLC-3D-Player"

# Progress stages. Strings, so the dialog and the tests compare literals.
DOWNLOAD = "download"
UNPACK = "unpack"
VERIFY = "verify"

# Install states (MatteStatus.state).
NOT_INSTALLED = "not_installed"
PARTIAL = "partial"
INSTALLED = "installed"

# The first import of PyTorch from a fresh tree byte-compiles several thousand
# modules. Measured at well under a minute on an SSD; a spinning disk and an
# antivirus scanning 5 GiB of new DLLs can multiply that.
VERIFY_TIMEOUT_S = 600

# Renaming a directory fails while any file under it is open, and on Windows a
# freshly written tree is exactly what an antivirus has open.
_RENAME_ATTEMPTS = 20
_RENAME_WAIT_S = 0.5

# What the assembled interpreter is asked to prove before the install is
# offered to the player: the same imports the worker makes, and one operation
# on the GPU -- `is_available()` alone says yes on a card this PyTorch build has
# no kernels for.
_VERIFY_SCRIPT = r"""
import json, sys
import cv2, numpy, torch, torchvision
from matanyone2.inference.inference_core import InferenceCore
from matanyone2.utils.get_default_model import get_matanyone2_model
out = {"torch": torch.__version__, "torchvision": torchvision.__version__,
       "cuda": bool(torch.cuda.is_available()), "device": "", "error": ""}
if out["cuda"]:
    try:
        out["device"] = torch.cuda.get_device_name(0)
        value = (torch.ones(8, device="cuda") * 2).sum().item()
        if value != 16.0:
            raise RuntimeError("wrong result from the GPU: %r" % (value,))
    except Exception as exc:
        out["cuda"] = False
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
sys.stdout.write("SYLC-MATTE-CHECK " + json.dumps(out) + "\n")
"""
_VERIFY_TAG = "SYLC-MATTE-CHECK "


class MatteInstallError(ModelFetchError):
    """The runtime could not be assembled or did not pass its own check.

    A ModelFetchError on purpose: the dialog reports the whole family the same
    way, and cancel / not-enough-space are model_fetcher's own classes, raised
    by its own download code.
    """


@dataclass(frozen=True)
class Artifact:
    kind: str       # "python" | "wheel" | "sdist" | "source" | "weight"
    name: str       # file name while downloading; unique in the manifest
    url: str
    size: int
    sha256: str
    dest: str       # relative to the install directory, "/"-separated
    members: str    # sdist only: the archive prefix that is copied to `dest`

    def as_model_file(self):
        return model_fetcher.ModelFile(path=self.url, name=self.name,
                                       size=self.size, sha256=self.sha256)


@dataclass(frozen=True)
class MatteManifest:
    label: str
    revision: str
    licence_name: str
    licence_url: str
    python_version: str
    min_compute_capability: int
    size: int               # bytes to download
    installed_size: int     # bytes on disk once assembled
    artifacts: tuple


@dataclass(frozen=True)
class MatteLayout:
    """A complete install, as the matting service needs it."""
    directory: str
    python: str
    checkpoint: str
    seed_checkpoint: str
    model_root: str


@dataclass(frozen=True)
class MatteStatus:
    state: str              # NOT_INSTALLED | PARTIAL | INSTALLED
    directory: str          # the install found, else where one would go
    missing_bytes: int      # still to download (0 when installed)

    @property
    def installed(self):
        return self.state == INSTALLED


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    artifacts = tuple(
        Artifact(kind=a["kind"], name=a["name"], url=a["url"],
                 size=int(a["bytes"]), sha256=a["sha256"].lower(),
                 dest=a.get("dest", ""), members=a.get("members", ""))
        for a in raw["artifacts"])
    return MatteManifest(
        label=raw["label"], revision=raw["revision"],
        licence_name=raw["licence"]["name"], licence_url=raw["licence"]["url"],
        python_version=raw["python"]["version"],
        min_compute_capability=int(raw["gpu"]["min_compute_capability"]),
        size=int(raw["bytes"]), installed_size=int(raw["installed_bytes"]),
        artifacts=artifacts)


# --- where it lives --------------------------------------------------------

def per_user_root():
    """The per-user fallback root -- the same one the depth models fall back to
    (synth3d_policy.sylc_user_data_dir; a test pins the two equal). Repeated
    here because that module imports Qt and this one must not."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, PER_USER_DIRNAME)


def candidate_dirs(*roots):
    """`<root>/matanyone2` for each root, in order, without repeats."""
    seen, ordered = set(), []
    for root in roots:
        if not root:
            continue
        directory = os.path.join(os.fspath(root), INSTALL_DIRNAME)
        key = os.path.normcase(os.path.abspath(directory))
        if key not in seen:
            seen.add(key)
            ordered.append(directory)
    return tuple(ordered)


def staging_dir(directory):
    return os.path.normpath(directory) + STAGING_SUFFIX


def install_dir(preferred_root, fallback_root=None):
    """Where an install goes: under `preferred_root` (beside the executable)
    when that is writable, otherwise under the per-user root.

    An install already begun decides first: its staging directory holds up to
    3.1 GiB of resumable downloads, and answering differently on the next run
    -- the folder was writable yesterday, a sync tool holds it today -- would
    start the transfer again somewhere else.
    """
    choices = candidate_dirs(preferred_root, fallback_root or per_user_root())
    for directory in choices:
        if os.path.isdir(staging_dir(directory)):
            return directory
    beside = choices[0]
    parent = os.path.dirname(beside)
    probe = os.path.join(parent, ".matte_write_probe")
    try:
        os.makedirs(parent, exist_ok=True)
        with open(probe, "wb"):
            pass
        os.remove(probe)
        return beside
    except OSError:
        return choices[-1]


def installed_layout(directory):
    """The install in `directory`, or None. Presence only, never a hash: this
    runs when the menu opens and when a conversion starts. `.installed` is
    written last, after the assembled runtime passed its own check, so its
    presence is what says the rest is whole."""
    directory = os.fspath(directory)
    python = os.path.join(directory, PYTHON_EXE)
    checkpoint = os.path.join(directory, CHECKPOINT)
    seed = os.path.join(directory, SEED_CHECKPOINT)
    for required in (os.path.join(directory, MARKER_NAME), python, checkpoint,
                     seed):
        if not os.path.isfile(required):
            return None
    return MatteLayout(directory=directory, python=python,
                       checkpoint=checkpoint, seed_checkpoint=seed,
                       model_root=os.path.dirname(checkpoint))


def find_installed(directories):
    for directory in directories:
        layout = installed_layout(directory)
        if layout is not None:
            return layout
    return None


def read_marker(directory):
    try:
        with open(os.path.join(directory, MARKER_NAME), "r",
                  encoding="utf-8") as handle:
            marker = json.load(handle)
    except (OSError, ValueError):
        return {}
    return marker if isinstance(marker, dict) else {}


def status(manifest, directories, target):
    """What is on disk. `directories` are searched for an install; `target` is
    where a new one would be assembled."""
    layout = find_installed(directories)
    if layout is not None:
        return MatteStatus(INSTALLED, layout.directory, 0)
    stage = staging_dir(target)
    if not os.path.isdir(stage):
        return MatteStatus(NOT_INSTALLED, target, manifest.size)
    journal = _read_journal(stage, manifest)
    downloads = os.path.join(stage, _DOWNLOADS)
    missing = sum(_bytes_to_fetch(downloads, a) for a in manifest.artifacts
                  if a.name not in journal)
    return MatteStatus(PARTIAL, target, missing)


def _unlink(path):
    try:
        os.remove(path)
    except OSError:
        pass


def discard_staging(target):
    """Removes an unfinished install. True when there was one."""
    stage = staging_dir(target)
    if not os.path.isdir(stage):
        return False
    shutil.rmtree(stage, ignore_errors=True)
    return not os.path.isdir(stage)


# --- the journal -----------------------------------------------------------

def _read_journal(stage, manifest):
    """{artifact name: bytes it occupies once unpacked} for what is already in
    place. A journal written for another manifest revision describes another
    set of files and counts for nothing."""
    try:
        with open(os.path.join(stage, _JOURNAL), "r",
                  encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("revision") != manifest.revision:
        return {}
    unpacked = raw.get("unpacked")
    if not isinstance(unpacked, dict):
        return {}
    return {str(name): int(size) for name, size in unpacked.items()}


def _write_journal(stage, manifest, unpacked):
    path = os.path.join(stage, _JOURNAL)
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump({"revision": manifest.revision, "unpacked": unpacked},
                  handle)
    os.replace(path + ".tmp", path)


def _bytes_to_fetch(downloads, artifact):
    model_file = artifact.as_model_file()
    if model_fetcher._installed(downloads, model_file):
        return 0
    return artifact.size - model_fetcher._resumable_bytes(downloads, model_file)


# --- unpacking -------------------------------------------------------------

def _safe_join(root, relative):
    """`root/relative`, refusing anything that would land outside `root`.

    Every archive here is pinned by SHA-256, so its content is the publisher's;
    this is the second lock, not the first.
    """
    relative = relative.replace("\\", "/")
    parts = [p for p in relative.split("/") if p not in ("", ".")]
    if (not parts or ".." in parts or ":" in relative
            or relative.startswith("/")):
        raise MatteInstallError(f"unsafe path in an archive: {relative!r}")
    return os.path.join(root, *parts)


def _copy_stream(source, dest, cancel, report):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    written = 0
    try:
        with open(dest, "wb") as out:
            while True:
                if cancel is not None and cancel.is_set():
                    raise ModelFetchCancelled(os.path.basename(dest))
                block = source.read(model_fetcher.CHUNK)
                if not block:
                    break
                out.write(block)
                written += len(block)
                if report is not None:
                    report(len(block))
    except OSError as exc:
        raise MatteInstallError(
            f"cannot write {os.path.basename(dest)}: {exc}") from exc
    return written


def _wheel_target(name, site_packages, prefix):
    """Where a wheel member goes, or None for the parts nothing here uses.

    A wheel's root IS site-packages. `<dist>.data/purelib|platlib` are
    site-packages too, `<dist>.data/data` is the interpreter's own directory;
    `scripts` (console launchers bound to an absolute interpreter path) and
    `headers` have no use in a runtime that only ever runs one worker.
    """
    head, _, rest = name.partition("/")
    if head.endswith(".data") and rest:
        scheme, _, inner = rest.partition("/")
        if not inner:
            return None
        if scheme in ("purelib", "platlib"):
            return _safe_join(site_packages, inner)
        if scheme == "data":
            return _safe_join(prefix, inner)
        return None
    return _safe_join(site_packages, name)


def _unpack_zip(archive_path, resolve, cancel, report):
    """Extracts every file of a zip to `resolve(member name)` (None = skip)."""
    total = 0
    with zipfile.ZipFile(archive_path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        size = sum(m.file_size for m in members) or 1
        done = 0

        def step(count):
            nonlocal done
            done += count
            if report is not None:
                report(done, size)

        for member in members:
            dest = resolve(member.filename)
            if dest is None:
                step(member.file_size)
                continue
            with archive.open(member) as source:
                total += _copy_stream(source, dest, cancel, step)
    return total


def _unpack_python(archive_path, artifact, stage, cancel, report):
    prefix = _safe_join(stage, artifact.dest)
    total = _unpack_zip(archive_path, lambda name: _safe_join(prefix, name),
                        cancel, report)
    # The embeddable distribution reads its module search path from this file
    # and from nothing else -- no registry, no PYTHON* variable, no user site,
    # not even the script's own directory. That isolation is the point: the
    # worker sees these packages and only these, whatever Python the user has
    # installed. site-packages is simply named in it.
    pth = [n for n in os.listdir(prefix) if n.lower().endswith("._pth")]
    if len(pth) != 1:
        raise MatteInstallError(
            f"{artifact.name}: expected one ._pth file, found {len(pth)}")
    stdlib = pth[0][:-len("._pth")] + ".zip"
    with open(os.path.join(prefix, pth[0]), "w", encoding="ascii",
              newline="\r\n") as handle:
        handle.write(f"{stdlib}\n.\nLib\\site-packages\n")
    return total


def _unpack_wheel(archive_path, stage, cancel, report):
    prefix = os.path.join(stage, "python")
    site_packages = os.path.join(prefix, "Lib", "site-packages")
    return _unpack_zip(
        archive_path,
        lambda name: _wheel_target(name, site_packages, prefix),
        cancel, report)


def _unpack_sdist(archive_path, artifact, stage, cancel, report):
    """Copies one package directory out of a source archive. Pure Python only:
    nothing is built, which is the condition for an sdist being here at all."""
    dest_root = _safe_join(stage, artifact.dest)
    prefix = artifact.members
    total = 0
    with tarfile.open(archive_path, "r:*") as archive:
        members = [m for m in archive.getmembers()
                   if m.isfile() and m.name.startswith(prefix)]
        if not members:
            raise MatteInstallError(
                f"{artifact.name}: nothing under {prefix!r}")
        size = sum(m.size for m in members) or 1
        done = 0

        def step(count):
            nonlocal done
            done += count
            if report is not None:
                report(done, size)

        for member in members:
            source = archive.extractfile(member)
            with source:
                total += _copy_stream(
                    source, _safe_join(dest_root, member.name[len(prefix):]),
                    cancel, step)
    return total


def _place_file(archive_path, artifact, stage, report):
    """A file used as it was downloaded: moved, not copied -- the checkpoint is
    141 MiB and the staging directory is on the same volume by construction."""
    dest = _safe_join(stage, artifact.dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    os.replace(archive_path, dest)
    if report is not None:
        report(artifact.size, artifact.size)
    return artifact.size


def _unpack(artifact, stage, cancel, report):
    archive_path = os.path.join(stage, _DOWNLOADS, artifact.name)
    try:
        if artifact.kind == "python":
            return _unpack_python(archive_path, artifact, stage, cancel, report)
        if artifact.kind == "wheel":
            return _unpack_wheel(archive_path, stage, cancel, report)
        if artifact.kind == "sdist":
            return _unpack_sdist(archive_path, artifact, stage, cancel, report)
        if artifact.kind in ("source", "weight"):
            return _place_file(archive_path, artifact, stage, report)
    except (zipfile.BadZipFile, tarfile.TarError) as exc:
        raise MatteInstallError(f"{artifact.name}: {exc}") from exc
    raise MatteInstallError(f"{artifact.name}: unknown kind {artifact.kind!r}")


# --- the assembled runtime's own check -------------------------------------

def verify_runtime(stage, cancel=None, timeout=VERIFY_TIMEOUT_S):
    """Runs the assembled interpreter on the worker's imports and one GPU
    operation. Returns the report it printed; raises MatteInstallError with the
    reason otherwise."""
    python = os.path.join(stage, PYTHON_EXE)
    try:
        process = subprocess.Popen(
            [python, "-c", _VERIFY_SCRIPT],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, cwd=stage,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        raise MatteInstallError(
            f"the installed interpreter does not start: {exc}") from exc
    # communicate() on a thread so Cancel is honoured while PyTorch imports.
    box = {}
    reader = threading.Thread(
        target=lambda: box.update(zip(("out", "err"), process.communicate())),
        daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    while reader.is_alive():
        reader.join(0.1)
        cancelled = cancel is not None and cancel.is_set()
        if cancelled or time.monotonic() > deadline:
            process.kill()
            reader.join(10)
            if cancelled:
                raise ModelFetchCancelled("verification")
            raise MatteInstallError(
                f"the installed runtime did not answer in {int(timeout)} s")
    out = (box.get("out") or b"").decode("utf-8", "replace")
    err = (box.get("err") or b"").decode("utf-8", "replace")
    report = None
    for line in out.splitlines():
        if line.startswith(_VERIFY_TAG):
            try:
                report = json.loads(line[len(_VERIFY_TAG):])
            except ValueError:
                report = None
    if process.returncode != 0 or not isinstance(report, dict):
        reason = next((ln.strip() for ln in reversed(err.splitlines())
                       if ln.strip()), f"exit code {process.returncode}")
        raise MatteInstallError(
            f"the installed runtime failed its check: {reason}")
    if not report.get("cuda"):
        detail = report.get("error") or "CUDA is not available"
        raise MatteInstallError(
            "PyTorch is installed but cannot use the GPU "
            f"({detail}). Update the NVIDIA driver and click Install again — "
            "nothing will be downloaded a second time.")
    return report


# --- install ---------------------------------------------------------------

def _opener(request, timeout=None):
    request.add_header("User-Agent", USER_AGENT)
    return urllib.request.urlopen(request, timeout=timeout)


def _rename(source, dest):
    for attempt in range(_RENAME_ATTEMPTS):
        try:
            os.replace(source, dest)
            return
        except OSError as exc:
            if attempt == _RENAME_ATTEMPTS - 1:
                raise MatteInstallError(
                    f"cannot move the install into place: {exc}") from exc
            time.sleep(_RENAME_WAIT_S)


def _download_all(manifest, pending, downloads, progress, cancel, opener,
                  workers):
    """Fetches `pending` into `downloads`. Same shape as
    model_fetcher.download_pack, whose per-file transfer (resume, size and
    SHA-256 gates, retries) is used as it is; only the URL differs per file."""
    model_files = {a.name: a.as_model_file() for a in pending}
    missing = [a for a in pending
               if not model_fetcher._installed(downloads, model_files[a.name])]
    # A package's empty `__init__.py` is a pinned file like any other, and
    # there is nothing to transfer: the per-file download was written for
    # files with a body, so an empty one is created here against the one
    # digest an empty file can have.
    for artifact in [a for a in missing if a.size == 0]:
        if artifact.sha256 != _EMPTY_SHA256:
            raise MatteInstallError(
                f"{artifact.name}: pinned as empty with the digest of a file "
                f"that is not")
        with open(os.path.join(downloads, artifact.name), "wb"):
            pass
    missing = [a for a in missing if a.size]
    if not missing:
        return
    resumable = {a.name: model_fetcher._resumable_bytes(
        downloads, model_files[a.name]) for a in missing}
    needed = sum(a.size - resumable[a.name] for a in missing)

    abort = threading.Event()
    stop = model_fetcher._AnyEvent(cancel, abort)
    contributed = {}
    lock = threading.Lock()

    def make_report(artifact):
        def report(have, absolute):
            with lock:
                contributed[artifact.name] = absolute
                progress(DOWNLOAD, artifact.name, sum(contributed.values()),
                         needed)
        return report

    def run(artifact):
        if stop.is_set():
            raise ModelFetchCancelled(artifact.name)
        model_fetcher._download_with_retries(
            artifact.url, os.path.join(downloads, artifact.name),
            model_files[artifact.name],
            make_report(artifact) if progress is not None else None,
            stop, opener, resumable[artifact.name])

    errors = []
    # Largest first: the one multi-gigabyte file starts at once instead of
    # after whichever small ones the pool happened to pick up.
    ordered = sorted(missing, key=lambda a: -a.size)
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(workers, len(ordered)))) as pool:
        futures = [pool.submit(run, a) for a in ordered]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except BaseException as exc:      # noqa: BLE001 - re-raised below
                errors.append(exc)
                abort.set()
    if errors:
        # As in download_pack: a cancellation CAUSED by a failure must not
        # mask the failure, and the user's own Cancel wins when it fired.
        if cancel is not None and cancel.is_set():
            raise next((e for e in errors
                        if isinstance(e, ModelFetchCancelled)), errors[0])
        raise next((e for e in errors
                    if not isinstance(e, ModelFetchCancelled)), errors[0])


def install(manifest, target, progress=None, cancel=None, opener=None,
            verify=None, workers=DEFAULT_WORKERS):
    """Assembles the matte runtime in `target`. Returns its MatteLayout.

    `progress(stage, name, done, total)`: bytes for DOWNLOAD and UNPACK,
    (0, 1) for VERIFY. Safe to call again after a cancel or a failure: files
    already downloaded and archives already unpacked are kept.

    `opener` and `verify` are injectable for the tests; the defaults are the
    network and the assembled interpreter.
    """
    opener = opener or _opener
    verify = verify or verify_runtime
    target = os.path.normpath(os.fspath(target))
    existing = installed_layout(target)
    if existing is not None:
        return existing

    stage = staging_dir(target)
    downloads = os.path.join(stage, _DOWNLOADS)
    journal = _read_journal(stage, manifest)
    if not journal and os.path.isdir(stage):
        # Nothing unpacked that this manifest recognises: whatever tree is in
        # there was assembled from another set of files. The downloads are
        # kept -- each is checked by name, size and SHA-256 before it is used.
        for entry in os.listdir(stage):
            if entry != _DOWNLOADS:
                path = os.path.join(stage, entry)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    _unlink(path)
    pending = [a for a in manifest.artifacts if a.name not in journal]

    to_fetch = sum(_bytes_to_fetch(downloads, a) for a in pending)
    to_unpack = max(0, manifest.installed_size - sum(journal.values()))
    try:
        os.makedirs(downloads, exist_ok=True)
    except OSError as exc:
        raise MatteInstallError(f"cannot write to {stage}: {exc}") from exc
    free = model_fetcher._free_bytes(stage)
    if free < to_fetch + to_unpack:
        raise NotEnoughSpace(
            f"{(to_fetch + to_unpack)/1e9:.1f} GB needed, "
            f"{free/1e9:.1f} GB free")

    _download_all(manifest, pending, downloads, progress, cancel, opener,
                  workers)

    # The interpreter first (the ._pth rewrite needs its directory), then the
    # largest archive: it and its own extraction are the peak of disk use, and
    # reaching that peak early fails early.
    order = {"python": 0}
    for artifact in sorted(pending,
                           key=lambda a: (order.get(a.kind, 1), -a.size)):
        if cancel is not None and cancel.is_set():
            raise ModelFetchCancelled(artifact.name)
        report = None
        if progress is not None:
            def report(done, total, _name=artifact.name):
                progress(UNPACK, _name, done, total)
        journal[artifact.name] = _unpack(artifact, stage, cancel, report)
        _write_journal(stage, manifest, journal)
        _unlink(os.path.join(downloads, artifact.name))

    if progress is not None:
        progress(VERIFY, "", 0, 1)
    report = verify(stage, cancel=cancel)

    shutil.rmtree(downloads, ignore_errors=True)
    _unlink(os.path.join(stage, _JOURNAL))
    marker = {"revision": manifest.revision, "label": manifest.label,
              "python": manifest.python_version,
              "torch": str((report or {}).get("torch", "")),
              "licence": manifest.licence_name}
    with open(os.path.join(stage, MARKER_NAME), "w", encoding="utf-8",
              newline="\n") as handle:
        json.dump(marker, handle, indent=1)
        handle.write("\n")

    # A directory already at `target` is not an install (installed_layout said
    # so above): an interrupted promotion, or one the user damaged. It is set
    # aside rather than merged into.
    retired = target + RETIRED_SUFFIX
    if os.path.lexists(target):
        shutil.rmtree(retired, ignore_errors=True)
        _rename(target, retired)
    _rename(stage, target)
    shutil.rmtree(retired, ignore_errors=True)
    layout = installed_layout(target)
    if layout is None:
        raise MatteInstallError("the install is incomplete after assembly")
    return layout



# The dialog is the intended caller. Running this module does the same install
# from a source checkout, with no player window:
#
#     .venv\Scripts\python.exe -m sylc.matte_fetcher [directory]
#
# `directory` defaults to `matanyone2` at the root of the checkout, which is
# one of the places MatAnyone2Runtime.discover looks.

def _main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    manifest_path = os.path.join(root, "models", MANIFEST_NAME)
    if "--manifest" in argv:
        index = argv.index("--manifest")
        manifest_path = argv[index + 1]
        argv = argv[:index] + argv[index + 2:]
    target = next((a for a in argv if not a.startswith("--")),
                  os.path.join(root, INSTALL_DIRNAME))
    manifest = load_manifest(manifest_path)
    print(f"[matte_fetcher] {manifest.label}, revision {manifest.revision}")
    print(f"[matte_fetcher] {manifest.size / 2 ** 30:.2f} GiB to download, "
          f"{manifest.installed_size / 2 ** 30:.2f} GiB on disk, into {target}")
    print(f"[matte_fetcher] licence: {manifest.licence_name}")
    print(f"[matte_fetcher]          {manifest.licence_url}")
    if "--plan-only" in argv:
        return 0

    state = {"line": ""}

    def progress(stage, name, done, total):
        line = (f"    {stage:<8} {done / 2 ** 20:8.1f}/"
                f"{total / 2 ** 20:8.1f} MiB  {name[:40]:<40}")
        if line != state["line"]:
            state["line"] = line
            print(line, end="\r", flush=True)

    try:
        layout = install(manifest, target, progress=progress)
    except ModelFetchCancelled:
        print("\n[matte_fetcher] cancelled; rerun to resume.")
        return 3
    except (ModelFetchError, OSError) as exc:
        print(f"\n[matte_fetcher] FAILED: {exc}")
        return 2
    print(f"\n[matte_fetcher] installed and checked: {layout.directory}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main(sys.argv[1:]))
