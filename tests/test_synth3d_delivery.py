"""Decoder ownership, adaptive human matte, and independent relief controls."""
from types import SimpleNamespace

import numpy as np
import pytest

from sylc.native_decoder_mixin import _depth_lead_for_delivery
from sylc.synth3d_coordination_mixin import (
    Synth3DCoordinationMixin, _matte_demand,
)


def test_lead_belongs_to_the_delivered_frame_even_when_pts_repeats():
    y = np.zeros((90, 160), np.uint8)
    a = (y, y[::2, ::2], y[::2, ::2])
    b = tuple(p.copy() for p in a)
    owner = SimpleNamespace(synth3d_offer=(y, 1000, b, 1125))
    assert _depth_lead_for_delivery(owner, a, 1000)[0] is b
    assert _depth_lead_for_delivery(owner, b, 1000) is None
    assert _depth_lead_for_delivery(owner, a, 999) is None
    assert _depth_lead_for_delivery(None, a, 1000) is None
    for invalid in (999, 1000, 1300, float('nan')):
        owner.synth3d_offer = (y, 1000, b, invalid)
        assert _depth_lead_for_delivery(owner, a, 1000) is None
    owner.synth3d_offer = (y, 1000, [a[0][1:], *a[1:]], 1125)
    assert _depth_lead_for_delivery(owner, a, 1000) is None


def test_adaptation_keeps_content_and_motion_guards(monkeypatch):
    for name in ('ADAPT_MATTE', 'CONTOUR_LAYERS', 'MATTE_GEOMETRY_DECOUPLED'):
        monkeypatch.setenv('SYLC_SYNTH3D_' + name, '1')
    y = np.zeros((90, 160), np.uint8)
    host = SimpleNamespace(_synth3d_strength=.8, _synth3d_convergence=.62)
    for i in range(8):
        assert _matte_demand(host, y, i * 40) == 1
    assert _matte_demand(host, y, 320) == .5
    assert _matte_demand(host, y + 32, 360) == 1
    host._synth3d_convergence = .5
    host._synth3d_strength = .5
    assert _matte_demand(host, y, 400) == 0
    assert _matte_demand(host, y, 400, True) == 1
    for name in ('auto_convergence', 'temporal_fill', 'depth_view', 'diagnostics'):
        setattr(host, '_synth3d_' + name, True)
        assert _matte_demand(host, y, 400) == 1
        setattr(host, '_synth3d_' + name, False)
    monkeypatch.setenv('SYLC_SYNTH3D_ADAPT_MATTE', '0')
    assert _matte_demand(host, y, 400) == 1


def test_relief_options_are_independent_and_persistent():
    actions = []
    host = SimpleNamespace(_app_settings={}, _save_app_settings=lambda: actions.append(1),
                           _push_synth3d_to_widgets=lambda: actions.append(2))
    set_option = Synth3DCoordinationMixin.set_synth3d_relief
    set_option(host, "volume", True)
    set_option(host, "window", False)
    assert host._app_settings == {"synth3d_volume": True, "synth3d_window": False}
    assert actions == [1, 2, 1, 2]
    with pytest.raises(ValueError):
        set_option(host, "other", True)
