"""Layout contract for packaged sources, assets and native runtime files."""

import os
import sys
from pathlib import Path

from sylc import runtime_paths


def test_source_checkout_resolves_project_runtime_and_assets():
    root = Path(runtime_paths.RUNTIME_DIR).resolve().parent

    assert Path(runtime_paths.__file__).resolve().parents[2] == root
    assert Path(runtime_paths.RUNTIME_DIR) == root / 'runtime'
    assert Path(runtime_paths.ASSETS_DIR) == root / 'assets'


def test_portable_inside_checkout_keeps_its_own_runtime(tmp_path, monkeypatch):
    # A standalone build uses <portable>/sylc/runtime_paths.py as __file__.
    # Its grandparent may contain an unrelated copy of src/sylc.
    portable = tmp_path / 'portable'
    (tmp_path / 'src' / 'sylc').mkdir(parents=True)
    for root in (tmp_path, portable):
        (root / 'runtime').mkdir(parents=True)
        (root / 'runtime' / 'edge264.dll').touch()
        (root / 'assets').mkdir()
        (root / 'assets' / 'icon.png').touch()
    for name in ('SYLC_PROJECT_ROOT', 'SYLC_RUNTIME_DIR', 'SYLC_ASSETS_DIR'):
        monkeypatch.delenv(name, raising=False)
    exe = str(portable / 'SyLC_3D_Player.exe')
    monkeypatch.setattr(sys, 'argv', [exe])
    monkeypatch.setattr(sys, 'executable', exe)
    monkeypatch.setattr(runtime_paths, '__file__', str(portable / 'sylc' / 'runtime_paths.py'))
    monkeypatch.chdir(tmp_path)

    assert Path(runtime_paths._application_roots()[0]) == portable
    assert Path(runtime_paths.locate_runtime_dir()) == portable / 'runtime'
    assert Path(runtime_paths.locate_assets_dir()) == portable / 'assets'


def test_required_runtime_markers_are_grouped_outside_repository_root():
    runtime = Path(runtime_paths.RUNTIME_DIR)
    required = {
        'mpv-2.dll', 'edge264.dll', 'ffmpeg.exe', 'ffprobe.exe', 'FFmpeg-LICENSE.txt',
        'mvc_demuxer_cpp.cp314-win_amd64.pyd',
    }

    assert all((runtime / name).is_file() for name in required)
    root = runtime.parent
    assert all(not (root / name).exists()
               for name in required)


def test_runtime_environment_configuration_is_idempotent():
    first = runtime_paths.configure_runtime_environment()
    second = runtime_paths.configure_runtime_environment()

    assert first == second == runtime_paths.RUNTIME_DIR
    assert runtime_paths.RUNTIME_DIR in sys.path
    assert os.environ['SYLC_RUNTIME_DIR'] == runtime_paths.RUNTIME_DIR


def test_export_prefers_packaged_tools_even_when_path_changes(monkeypatch, tmp_path):
    from sylc import mvhevc_exporter as me
    from sylc.archive_export_mixin import ArchiveExportMixin

    bundled = tmp_path / 'portable player' / 'runtime'
    bundled.mkdir(parents=True)
    monkeypatch.setattr(runtime_paths, 'RUNTIME_DIR', str(bundled))
    monkeypatch.setattr(me, 'X265', str(tmp_path / 'x265.exe'))
    monkeypatch.setattr(me, 'MP4BOX', str(tmp_path / 'mp4box.exe'))
    Path(me.X265).touch()
    Path(me.MP4BOX).touch()
    for name in ('ffmpeg.exe', 'ffprobe.exe'):
        (bundled / name).touch()
    monkeypatch.setattr(runtime_paths.shutil, 'which', lambda name: str(tmp_path / (name + '.exe')))
    assert me._ffmpeg_path() == str(bundled / 'ffmpeg.exe')
    assert me._ffprobe_path() == str(bundled / 'ffprobe.exe')
    monkeypatch.setattr(runtime_paths.shutil, 'which', lambda name: None)
    assert me.tools_available()
    assert ArchiveExportMixin._export_tools_missing(None) == []
    (bundled / 'ffmpeg.exe').unlink()
    assert not me.tools_available()
    assert ArchiveExportMixin._export_tools_missing(None) == ['ffmpeg.exe']


def test_source_checkout_can_still_use_external_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime_paths, 'RUNTIME_DIR', str(tmp_path))
    external = str(tmp_path / 'external' / 'ffmpeg.exe')
    monkeypatch.setattr(runtime_paths.shutil, 'which', lambda name: external)
    assert runtime_paths.ffmpeg_tool('ffmpeg') == external
