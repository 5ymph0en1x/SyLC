# -*- coding: utf-8 -*-
"""Private Leap images must stay local. Only the two reviewed libre images ship."""

import importlib.util
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[1] / 'tools_dev' / 'make_github_release.py'
FX3 = b'CY\x1c\xb0' + bytes(200)


@pytest.fixture
def tool():
    if not _SOURCE.is_file():
        pytest.skip('the release tool is not part of this tree')
    spec = importlib.util.spec_from_file_location('make_github_release', _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(('name', 'data', 'stopped'), [
    ('emitter.img', FX3, True),
    ('.sylc3d_leap_emitter.img', b'anything', True),
    ('assets/texture.bin', FX3, True),                  # whatever its name
    ('assets/icon.png', b'\x89PNG\r\n', False),
    ('CYAN.txt', b'CYAN', False),
    ('empty', b'', False),
])
def test_the_leap_motions_program_is_recognised(tool, tmp_path, name, data, stopped):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    assert tool._is_leap_program(str(path)) is stopped


def test_a_packaged_folder_that_holds_it_is_refused(tool, tmp_path, capsys):
    (tmp_path / 'tools').mkdir()
    (tmp_path / 'tools' / 'ok.txt').write_text('fine')
    assert tool.check_folder(str(tmp_path)) == 0
    (tmp_path / 'tools' / 'firmware.bin').write_bytes(FX3)
    assert tool.check_folder(str(tmp_path)) == 1
    assert 'firmware.bin' in capsys.readouterr().out


def test_the_trees_to_publish_do_not_hold_it(tool):
    import os
    for tree in ('src', 'mvc_realtime_demuxer', 'scripts', 'tools', 'assets'):
        for folder, dirs, files in os.walk(os.path.join(tool.ROOT, tree)):
            dirs[:] = [d for d in dirs if not d.startswith('build')]
            for name in files:
                assert not tool._is_leap_program(os.path.join(folder, name)), name


def test_portable_and_source_packages_include_the_shared_ffmpeg_tools(tool):
    root = Path(tool.ROOT)
    build = (root / 'scripts/build/build_exe_v530.bat').read_text(encoding='utf-8')
    for name in ('ffmpeg.exe', 'ffprobe.exe', 'FFmpeg-LICENSE.txt'):
        path = 'runtime/' + name
        assert path in tool.RUNTIME_FILES
        assert (root / path).is_file()
        assert f'--include-data-files={path}={path}' in build
    assert 'tools_dev/verify_portable_export.py' in tool.EXTRA_FILES
    assert 'verify_portable_export.py' in build
