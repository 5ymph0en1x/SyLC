# tools_dev/make_github_release.py
"""Assembles a GitHub_v5xx publication tree from an explicit manifest.

A script rather than manual copying: GitHub_v503 shipped 7 edge264 .o object
files, six spare edge264 DLLs and a Gradle cache because it was assembled by
hand. This is re-runnable and reviewable.

    G:\\SyLC-main\\.venv\\Scripts\\python.exe tools_dev\\make_github_release.py
    ... --dest GitHub_v530 --dry-run
"""
import argparse
import ast
import fnmatch
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROOT_FILES = [
    # Stable launcher and project metadata. Application sources, runtime files,
    # assets and build scripts keep their repository-relative directories.
    "SyLC_3D_Player.py",
    "pyproject.toml", "requirements.txt", "requirements-dev.txt", "uv.lock", ".gitignore",
    # Documentation and legal notices. NOT RELEASE_NOTES.md nor
    # REFACTORING_PLAN.md: they are the maintainers' working notes, the
    # repository has never carried them, and listing them here made the tool
    # copy them into the publication tree from the source checkout and fail
    # when run from a published one. Only public notes under docs/releases/
    # belong to the distribution. They are listed in EXTRA_FILES.
    "README.md", "BUILD.md", "LICENSE", "NOTICE-THIRD-PARTY.md",
]

# Present in the source checkout, never published (see above).
INTERNAL_DOCS = ("RELEASE_NOTES.md", "REFACTORING_PLAN.md")

ROOT_FILES_OPTIONAL = set()

RUNTIME_FILES = [
    "runtime/mvc_demuxer_cpp.cp314-win_amd64.pyd",
    "runtime/sylc_hdmi.exe",
    "runtime/sylc_leap.exe", "runtime/leap/emitter.img",
    "runtime/edge264.dll", "runtime/libwinpthread-1.dll",
    "runtime/matroska.dll", "runtime/ebml.dll",
    "runtime/ffmpeg.exe", "runtime/ffprobe.exe", "runtime/FFmpeg-LICENSE.txt",
    "runtime/avdevice-62.dll", "runtime/avformat-62.dll",
    "runtime/avutil-60.dll", "runtime/swresample-6.dll",
    "runtime/swscale-9.dll", "runtime/onnxruntime.dll",
    "runtime/DirectML.dll",
]

# A source publication can fetch these at runtime. A local archival snapshot
# requested with --complete-runtime carries them beside the player so every
# currently active feature is reproducible without a later download.
COMPLETE_ROOT_FILES = [
    "runtime/mpv-2.dll", "runtime/avcodec-62.dll",
    "runtime/avfilter-11.dll",
]
COMPLETE_TREES = [
    # The human matte as the player installs it on demand (matte_fetcher):
    # relocatable, unlike the developer's uv environment under models_dev_nc,
    # which is bound to its base interpreter and to an editable checkout and
    # never ran from a copy. NTU S-Lab License 1.0: a local archive only.
    "matanyone2",
    "ort_tensorrt",
]
# Present only where the feature was installed; its absence from a snapshot is
# a fact about this machine, not an incomplete publication.
COMPLETE_TREES_OPTIONAL = {"matanyone2"}

# NOT docs/superpowers: 56 internal task briefs and design specs are development
# artifacts, not part of "only what is necessary". README.md links to
# docs/Z2A_VALIDATION.md, so that one file ships explicitly below.
TREES = [
    "src", "assets", "scripts", "quest_app_native", "tools",
    "mvc_realtime_demuxer", "edge264",
]

EXTRA_FILES = ["models/MANIFEST.json", "models/MATTE_MANIFEST.json",
               "models/face/face_detection_short_range.onnx",
               "models/face/face_mesh_Nx3x192x192.onnx",
               "models/face/LICENSE.txt",
               "models/face/NOTICE.txt",
               "tools_dev/gen_matte_manifest.py",
               "docs/Z2A_VALIDATION.md",
               "docs/PROJECT_LAYOUT.md",
               "docs/SHUTTER.md",
               "docs/SYNTH3D_DELIVERY.md",
               "docs/releases/v5.6.0.md",
               "docs/releases/v5.7.0.md",
               "docs/releases/v5.7.1.md",
               "docs/validation/Synth3D_cuts_5.6.0.csv",
               "docs/validation/SyLC_5.6.0_RTX4090.md",
               "docs/validation/SyLC_5.6.0_cuts.csv",
               "docs/validation/SyLC_5.6.0_depth.csv",
               "docs/validation/SyLC_5.6.0_eyes.csv",
               "docs/validation/SyLC_5.6.0_engines.csv",
               "tools_dev/probe_synth3d_delivery.py",
               "tools_dev/probe_synth3d_films.py",
               "tools_dev/probe_synth3d_cuts.py",
               "tools_dev/eval_mvc_reference.py",
               "tools_dev/shutter_probe.py",
               "tools_dev/make_github_release.py",
               "tools_dev/verify_portable_export.py",
               "tools_dev/analyze.py", "tools_dev/build_add_icon.py",
               # setup_tensorrt.py launches this helper in a separate process.
               "tests/synth3d/_trt_engine_probe.py",
               "tools_dev/setup_tensorrt.py", "tools_dev/da3_to_onnx.py",
               "tools_dev/fetch_da3_model.py", "tools_dev/gen_model_manifest.py",
               "tools_dev/hf_repo_docs/README.md",
               "tools_dev/hf_repo_docs/trt_README.md",
               "tools_dev/hf_repo_docs/UPLOAD.md"]

# Matched against the path relative to ROOT, with forward slashes.
EXCLUDE = [
    "assets/illu2.png",  # Retired artwork still present in older workspaces.
    "*/__pycache__/*", "*.pyc", "*.pyo",
    "*/.git/*", "*/.git", "*/.gradle/*",
    # Local to one developer's machine, and in one case secret: the APK signing
    # key and its passwords (app/build.gradle.kts: neither is distributed - the
    # key asserts update identity), the Android SDK path of this machine, and
    # the IDE's own state. quest_app_native is copied as a whole tree, so they
    # have to be named here.
    "*.keystore", "*.jks", "*.lineage", "*/keystore.properties",
    "*/local.properties", "*/.idea/*",
    # A note kept beside the signing files, and the Kotlin daemon's own state.
    # _holds_signing_secret() below refuses such a file whatever its name.
    "*/mdp.txt", "*/.kotlin/*",
    # Gradle build OUTPUT, not the cache: 656 MB across 3008 files, and one of
    # them (app/build/outputs/apk/debug/app-debug.apk, 104 MB) is over GitHub's
    # hard per-file limit, so leaving these in does not merely bloat the clone —
    # it makes the push fail. GitHub_v503 shipped neither.
    "quest_app_native/app/build/*", "quest_app_native/build/*",
    # The built release APK (73.9 MB). A binary artifact belongs in a GitHub
    # Release, not in a source tree; GitHub_v503 did not carry it either.
    "quest_app_native/sylc.apk",
    "edge264/*.o", "edge264/a.args.*",
    "edge264/edge264_dbg.dll", "edge264/edge264_logs.dll",
    "edge264/edge264_mtwait.dll", "edge264/edge264_new.dll",
    "edge264/edge264_candidate.dll", "edge264/edge264_prefix_backup_*.dll",
    "mvc_realtime_demuxer/build*/*",
    "mvc_realtime_demuxer/shutter/leap/firmware/build/*",
    "*.bak_*", "*.old_*", "*.oldlocked", "*.part",
    "*/CMakeFiles/*", "*.log",
]


def _excluded(relative):
    unix = relative.replace("\\", "/")
    return any(fnmatch.fnmatch(unix, pattern) for pattern in EXCLUDE)


_SIGNING_SECRETS = None


def _signing_secrets():
    """The passwords of quest_app_native/keystore.properties, when it exists."""
    global _SIGNING_SECRETS
    if _SIGNING_SECRETS is None:
        found = []
        path = os.path.join(ROOT, "quest_app_native", "keystore.properties")
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    key, sep, value = line.partition("=")
                    value = value.strip()
                    if (sep and "password" in key.lower()
                            and not key.lstrip().startswith("#") and len(value) >= 6):
                        found.append(value.encode("utf-8"))
        _SIGNING_SECRETS = found
    return _SIGNING_SECRETS


def _holds_signing_secret(src):
    """True when a file about to be published contains a signing password.

    The exclusion list names files; this looks at what they hold, so a note or
    a script that quotes a password is stopped even under a name nobody
    thought of. Only small files are read: a password does not hide in a DLL.
    """
    secrets = _signing_secrets()
    if not secrets or os.path.getsize(src) > 4 * 1024 * 1024:
        return False
    with open(src, "rb") as handle:
        data = handle.read()
    return any(secret in data for secret in secrets)


_LIBRE_LEAP = {
    "emitter.img": "1e1c7224746fbb6b52ac81df7fcf4736b5b199d6333952dc2264c9ef0939c906",
    "leap_slot0-libre.img": "dd49f30aa34a68f1c3915fbd9148f62fd5d6581ba412984438561fd62e8c1cf8",
}


def _is_leap_program(src):
    """Block USB images except the two reviewed, source-built SyPlay3D images."""
    name = os.path.basename(src).lower()
    if name in _LIBRE_LEAP:
        with open(src, "rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest() != _LIBRE_LEAP[name]
    if "leap_emitter" in name or name == "leap_slot0.img":
        return True
    with open(src, "rb") as handle:
        head = handle.read(4)
    return len(head) == 4 and head[:2] == b"CY" and head[3] == 0xB0


def check_folder(folder):
    """Look through a packaged folder; 1 when it holds what must not be given away."""
    found = []
    for dirpath, _dirs, filenames in os.walk(folder):
        for filename in filenames:
            src = os.path.join(dirpath, filename)
            if _is_leap_program(src) or _holds_signing_secret(src):
                found.append(os.path.relpath(src, folder))
    for name in found:
        print(f"MUST NOT BE GIVEN AWAY: {name}")
    return 1 if found else 0


def _copy(src, dst, dry):
    size = os.path.getsize(src)
    if dry:
        return size
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        source_stat = os.stat(src)
        dest_stat = os.stat(dst)
        if (source_stat.st_size == dest_stat.st_size and
                source_stat.st_mtime_ns == dest_stat.st_mtime_ns):
            return size
    shutil.copy2(src, dst)
    return size


def _unlisted_local_imports():
    """Report ``sylc.*`` imports that do not resolve inside ``src``."""
    source_root = os.path.join(ROOT, "src")
    listed = [os.path.join(ROOT, "SyLC_3D_Player.py")]
    for dirpath, _dirs, files in os.walk(os.path.join(source_root, "sylc")):
        listed.extend(os.path.join(dirpath, name)
                      for name in files if name.endswith(".py"))
    unlisted = {}
    for path in sorted(listed):
        name = os.path.relpath(path, ROOT)
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                tree = ast.parse(handle.read(), filename=name)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            modules = ([a.name for a in node.names]
                       if isinstance(node, ast.Import) else
                       [node.module] if isinstance(node, ast.ImportFrom)
                       and node.level == 0 and node.module else [])
            for imported in modules:
                if not imported.startswith("sylc."):
                    continue
                relative = imported.replace(".", os.sep)
                module_file = os.path.join(source_root, relative + ".py")
                package_file = os.path.join(source_root, relative, "__init__.py")
                if not os.path.isfile(module_file) and not os.path.isfile(package_file):
                    unlisted.setdefault(imported, set()).add(name)
    return unlisted


def _runtime_model_files():
    """The exact twenty ONNX graphs accepted by the player manifest."""
    manifest_path = os.path.join(ROOT, "models", "MANIFEST.json")
    with open(manifest_path, encoding="utf-8") as handle:
        raw = json.load(handle)
    names = []
    for pack in raw.get("packs", {}).values():
        for entry in pack.get("files", []):
            name = entry.get("name")
            if name and name not in names:
                names.append(name)
    return [os.path.join("models", name) for name in names]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default="GitHub_v530")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--complete-runtime", action="store_true",
        help=("include required >100 MB media DLLs, all manifest ONNX graphs, "
              "the installed human matte (matanyone2/) when there is one and "
              "the local TensorRT runtime"))
    parser.add_argument(
        "--check", metavar="FOLDER",
        help="only look through a packaged folder for what must not be given away")
    args = parser.parse_args()
    if args.check:
        return check_folder(args.check)

    dest_root = os.path.join(ROOT, args.dest)
    total, count, missing, secret = 0, 0, [], []

    selected_files = list(ROOT_FILES) + list(RUNTIME_FILES) + list(EXTRA_FILES)
    if args.complete_runtime:
        selected_files += COMPLETE_ROOT_FILES + _runtime_model_files()

    for name in selected_files:
        src = os.path.join(ROOT, name)
        if not os.path.exists(src):
            if name not in ROOT_FILES_OPTIONAL:
                missing.append(name)
            continue
        if _holds_signing_secret(src) or _is_leap_program(src):
            secret.append(name)
            continue
        total += _copy(src, os.path.join(dest_root, name), args.dry_run)
        count += 1

    selected_trees = list(TREES)
    if args.complete_runtime:
        selected_trees += COMPLETE_TREES
    for tree in selected_trees:
        base = os.path.join(ROOT, tree)
        if not os.path.isdir(base):
            if tree in COMPLETE_TREES_OPTIONAL:
                print(f"not installed here, left out: {tree}/")
            else:
                missing.append(tree + "/")
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if not _excluded(
                os.path.relpath(os.path.join(dirpath, d), ROOT) + "/x")]
            for filename in filenames:
                src = os.path.join(dirpath, filename)
                relative = os.path.relpath(src, ROOT)
                if _excluded(relative):
                    continue
                if _holds_signing_secret(src) or _is_leap_program(src):
                    secret.append(relative)
                    continue
                total += _copy(src, os.path.join(dest_root, relative),
                               args.dry_run)
                count += 1

    over = []
    if not args.dry_run and not args.complete_runtime:
        for dirpath, _dirs, filenames in os.walk(dest_root):
            for filename in filenames:
                full = os.path.join(dirpath, filename)
                if os.path.getsize(full) > 100 * 1024 * 1024:
                    over.append((os.path.relpath(full, dest_root),
                                 os.path.getsize(full)))

    print(f"{'would copy' if args.dry_run else 'copied'} {count} files, "
          f"{total/1e6:.0f} MB -> {dest_root}")
    if args.complete_runtime:
        print("complete runtime snapshot: GitHub's 100 MB publication limit "
              "is intentionally not applied")
    if missing:
        print("MISSING (not copied):")
        for name in missing:
            print(f"  {name}")
    if secret:
        print("HOLDS A SIGNING PASSWORD OR AN UNAPPROVED LEAP IMAGE -- NOT COPIED, "
              "and it must not be published under any name:")
        for name in secret:
            print(f"  {name}")
    if over:
        print("OVER GITHUB'S 100 MB LIMIT -- these will be REJECTED:")
        for name, size in over:
            print(f"  {name}  {size/1e6:.0f} MB")
    unlisted = _unlisted_local_imports()
    if unlisted:
        print("IMPORTED BY SHIPPED CODE BUT NOT IN ROOT_FILES -- the published "
              "tree would raise ImportError:")
        for name, importers in sorted(unlisted.items()):
            print(f"  {name}  <- imported by {', '.join(sorted(importers))}")
    return 1 if (missing or over or unlisted or secret) else 0


if __name__ == "__main__":
    sys.exit(main())
