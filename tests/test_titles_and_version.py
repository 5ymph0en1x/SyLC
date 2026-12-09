# -*- coding: utf-8 -*-
"""Window titles and the version (2026-12-09).

The 3D frame-packed window was titled "(D3D11 HDR)" whatever it showed -- an
SDR film converted to 3D included: its title now says the output really drawn.
The main window said "Premium Edition": it now says the version, which lives in
one place (sylc.version) that the packaging files must agree with."""

import os
import re
import tomllib
from pathlib import Path

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Signal  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

pytestmark = pytest.mark.usefixtures('qt_app')

ROOT = Path(__file__).resolve().parents[1]


# ---- the version ----------------------------------------------------------------
def test_the_version_is_5_5_2():
    from sylc.version import VERSION
    assert VERSION == '5.5.2'


def test_the_packaging_files_carry_the_same_version():
    from sylc.version import VERSION
    with open(ROOT / 'pyproject.toml', 'rb') as f:
        assert tomllib.load(f)['project']['version'] == VERSION
    lock = (ROOT / 'uv.lock').read_text(encoding='utf-8')
    m = re.search(r'name = "sylc-3d-player"\nversion = "([^"]+)"', lock)
    assert m and m.group(1) == VERSION
    bat = (ROOT / 'scripts' / 'build' / 'build_exe_v530.bat').read_text(encoding='utf-8')
    assert f'--file-version={VERSION}' in bat and f'--product-version={VERSION}' in bat
    assert f'SyLC 3D Player v{VERSION} -' in bat
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    assert f'badge/version-{VERSION}-' in readme


# ---- the main window --------------------------------------------------------------
def test_the_main_window_title_shows_the_version():
    from sylc.version import APP_TITLE, VERSION
    assert APP_TITLE == f'SyLC 3D Player {VERSION}'
    from sylc.media_loading_mixin import MediaLoadingMixin

    class _Window:
        _pending_media_display_title = ''

        def __init__(self):
            self.titles = []

        def setWindowTitle(self, text):
            self.titles.append(text)

        def _media_display_name(self, _path):
            return ''

    w = _Window()
    MediaLoadingMixin._set_media_window_title(w)        # no film
    assert w.titles == [APP_TITLE]


def test_premium_edition_is_gone_from_the_titles():
    files = [ROOT / 'SyLC_3D_Player.py', *sorted((ROOT / 'src' / 'sylc').glob('*.py'))]
    hits = [f.name for f in files if 'Premium Edition' in f.read_text(encoding='utf-8')]
    assert hits == []


# ---- the 3D window ----------------------------------------------------------------
class _Output(QWidget):
    outputChanged = Signal(bool)

    def __init__(self, hdr):
        super().__init__()
        self._hdr = hdr


def test_the_3d_window_title_says_sdr_for_an_sdr_output():
    from sylc.framepacking_window_d3d11 import Framepacking3DWindow
    win = Framepacking3DWindow(display_widget=_Output(False))
    assert win.windowTitle() == '3D Frame-Packed Output — SDR'


def test_the_3d_window_title_follows_the_output():
    from sylc.framepacking_window_d3d11 import Framepacking3DWindow
    out = _Output(True)
    win = Framepacking3DWindow(display_widget=out)
    assert win.windowTitle() == '3D Frame-Packed Output — HDR'
    out.outputChanged.emit(False)
    assert win.windowTitle() == '3D Frame-Packed Output — SDR'


def test_the_widget_says_when_its_output_changes():
    from sylc.native_renderer import native_framepack_widget as nfw
    w = nfw.NativeFramepackWidget(sdr_white=3.5)         # an HDR display
    seen = []
    w.outputChanged.connect(seen.append)
    w.set_source_hdr(True)
    w.set_source_hdr(True)
    w.set_source_hdr(False)                             # an SDR film
    assert seen == [True, False]


def test_on_an_sdr_display_an_hdr_film_is_an_sdr_output():
    from sylc.native_renderer import native_framepack_widget as nfw
    w = nfw.NativeFramepackWidget(sdr_white=1.0)         # an SDR display
    seen = []
    w.outputChanged.connect(seen.append)
    w.set_source_hdr(True)
    assert seen == [] and w._hdr is False
