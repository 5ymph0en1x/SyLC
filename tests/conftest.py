# -*- coding: utf-8 -*-
"""Suite-wide safety net: the tests never change a real display.

Automatic frame packing switches the mode of whatever display is plugged into
the machine, and can add a mode to its GPU driver. Every test of that code
drives it through stand-ins, but a window built by an unrelated test still
owns the real switch -- and on a developer's machine the real 3D projector may
be attached. With this fixture the real back ends stay readable and become
unable to act, whatever a test does.
"""

import os

import pytest

# The tests read the English texts, whatever Windows and the viewer speak. Set
# before any module of the player is imported: that is when it chooses.
os.environ['SYLC_LANGUAGE'] = 'en'


@pytest.fixture
def qt_app():
    """Release the widgets created by an offscreen test while Qt is still running."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    from shiboken6 import createdByPython, isValid

    app = QApplication.instance() or QApplication([])
    existing = set(app.topLevelWidgets())
    yield app

    # topLevelWidgets() also lists menus and tooltips owned by another widget.
    # Deleting each new Python-created root releases its children in Qt order.
    roots = [w for w in app.topLevelWidgets() if w not in existing
             and w.parent() is None and createdByPython(w)]
    for widget in roots:
        if isValid(widget):
            widget.deleteLater()
            # These tests never enter app.exec(). processEvents() alone leaves
            # DeferredDelete queued until the interpreter tears Qt down.
            app.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    assert not any(isValid(widget) for widget in roots), "Qt test window survived teardown"


@pytest.fixture(autouse=True)
def _no_leap_hardware(monkeypatch):
    try:
        from sylc import leap_preparation
    except ImportError:
        return
    monkeypatch.setattr(leap_preparation, 'start_tool',
                        lambda *args: pytest.fail('A test tried to start the real Leap helper'))


@pytest.fixture(autouse=True)
def _real_displays_are_read_only(monkeypatch):
    def no_native_fullscreen(*args):
        pytest.fail('A test tried to start an exclusive HDMI mode')

    try:
        from sylc.hdmi_stereo import NativeHDMI
    except ImportError:
        pass
    else:
        monkeypatch.setattr(NativeHDMI, '_launch', no_native_fullscreen)
    try:
        from sylc import display_mode, nvidia_display
    except Exception:
        return
    # DISP_CHANGE_FAILED: the switch sees a mode that did not take, and backs off.
    monkeypatch.setattr(display_mode.Win32Display, 'apply_temporary',
                        lambda self, device, mode: -1)
    monkeypatch.setattr(display_mode.Win32Display, 'restore',
                        lambda self, device: 0)

    real_load = nvidia_display.NvidiaFramePacking._load

    def _load(self):
        # Only a library handed in by a test is ever "loaded".
        return real_load(self) if self._library is not None else False

    monkeypatch.setattr(nvidia_display.NvidiaFramePacking, '_load', _load)
