# -*- coding: utf-8 -*-
"""Suite-wide safety net: the tests never change a real display.

Automatic frame packing switches the mode of whatever display is plugged into
the machine, and can add a mode to its GPU driver. Every test of that code
drives it through stand-ins, but a window built by an unrelated test still
owns the real switch -- and on a developer's machine the real 3D projector may
be attached. With this fixture the real back ends stay readable and become
unable to act, whatever a test does.
"""

import pytest


@pytest.fixture(autouse=True)
def _real_displays_are_read_only(monkeypatch):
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
