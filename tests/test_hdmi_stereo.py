"""Use Qt and a real QProcess, never a real exclusive display."""
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget
from sylc import hdmi_stereo as hdmi
from sylc.framepacking_window_d3d11 import Framepacking3DWindow


@pytest.fixture
def output(qt_app, monkeypatch, tmp_path):
    preview = QWidget()
    preview.current_stereo_mode = 1
    preview._hdr = False
    preview.settle_renderer = lambda: True
    preview._r = Mock()
    preview._r.begin_hdmi.return_value = 55
    fp = Framepacking3DWindow(display_widget=preview)
    fp.show()
    (tmp_path / 'sylc_hdmi.exe').touch()
    monkeypatch.setattr(hdmi, 'locate_runtime_dir', lambda: tmp_path)
    driver = Mock()
    driver.device_for_window.return_value = 'projector'
    driver.active_signals.return_value = []
    monkeypatch.setattr(hdmi, 'Win32Display', lambda: driver)
    yield fp
    fp.close()


def test_native_shortcut_is_distinct_from_existing_f(output, monkeypatch):
    ordinary, native = Mock(), Mock()
    monkeypatch.setattr(output, 'toggle_fullscreen', ordinary)
    monkeypatch.setattr(output.native_hdmi, 'start', native)
    QTest.keyClick(output, Qt.Key.Key_F)
    QTest.keyClick(output, Qt.Key.Key_F, Qt.ControlModifier | Qt.ShiftModifier)
    ordinary.assert_called_once()
    native.assert_called_once()


@pytest.mark.parametrize('rate,requested', [(24000/1001, '23'), (24, '24'), (None, '23')])
def test_transport_does_not_request_a_custom_mode(rate, requested):
    args = hdmi.arguments('projector', 55, 'nv9', rate)
    assert args == ['--play', 'projector', '55', 'nv9', requested, str(os.getpid())]
    with pytest.raises(ValueError):
        hdmi.arguments('display', 55, 'bogus', rate)


@pytest.mark.parametrize('reason', ['hdr', 'glasses', 'side-by-side', 'creating', 'hidden', 'busy'])
def test_unsupported_output_never_opens_the_mirror(output, reason):
    w = output.display_widget
    if reason == 'hdr':
        w._hdr = True
    elif reason == 'glasses':
        output._last_geometry_mode = 'glasses'
    elif reason == 'side-by-side':
        w.current_stereo_mode = 2
    elif reason == 'creating':
        output._display_switch._creating = True
    elif reason == 'busy':
        w.settle_renderer = lambda: False
    else:
        output.hide()
    output.native_hdmi.start()
    w._r.begin_hdmi.assert_not_called()
    assert not output.native_hdmi.running


@pytest.mark.parametrize('reason', ['mismatch', 'lost', 'missing', 'changed', 'hide', 'escape'])
def test_child_cleanup_releases_the_original_renderer_once(output, monkeypatch, reason):
    native = output.native_hdmi
    original = output.display_widget._r
    def launch(helper, args):
        assert args[1:4] == ['projector', '55', 'auto']
        if reason == 'missing':
            native.process.start(helper + '.missing', [])
        elif reason in ('mismatch', 'lost'):
            why = 'NVIDIA stereo unavailable or disabled' if reason == 'mismatch' else 'display disappeared'
            native.process.start(sys.executable, ['-c', "print('NVAPI_STEREO_VERSION_MISMATCH'); "
                                                  f"print('STOP {why}'); exit(2)"])
        else:
            native.process.start(sys.executable, ['-c', "import sys; print('TRIAL',flush=True); sys.stdin.read(1)"])
    monkeypatch.setattr(native, '_launch', launch)
    native.start()
    if native.running:
        native.start()
        loop = QEventLoop()
        native.process.finished.connect(loop.quit)
        native.process.errorOccurred.connect(loop.quit)
        if reason == 'hide':
            output.hide()
        elif reason == 'changed':
            output.display_widget._r = Mock()
        elif reason == 'escape':
            QTest.keyClick(output, Qt.Key.Key_Escape)
        QTimer.singleShot(5000, loop, loop.quit)
        loop.exec()
    assert not native.running and not native.guard.isActive()
    original.begin_hdmi.assert_called_once()
    original.end_hdmi.assert_called_once()
    if reason == 'mismatch':
        assert 'driver mismatch' in output.windowTitle()
    if reason == 'lost':
        assert 'driver mismatch' not in output.windowTitle()
    if reason == 'changed':
        output.display_widget._r.end_hdmi.assert_not_called()


def test_pointer_maps_to_the_top_eye_even_with_pillarboxing():
    p = hdmi.picture_point(2400, 2205, 960, 540)
    assert (p.x(), p.y()) == (1200, 540)
    p = hdmi.picture_point(960, 1200, 0, 1080)
    assert (p.x(), p.y()) == (0, 588.75)
