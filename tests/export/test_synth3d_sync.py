"""The offline worker must acknowledge each encoder slot before readback."""
from types import SimpleNamespace

import numpy as np
import pytest

from sylc.mvhevc_exporter import Synth3DAdapter


def adapter(gap='0.000'):
    events = []
    a = Synth3DAdapter({'kind': 'synth3d', 'path': 'dummy'}, {})
    a._timed_export = True
    a._meta = {'fps_float': 25., 'width': 640, 'height': 360}
    a._renderer = SimpleNamespace(
        set_color_params=lambda *args: None,
        set_yuv_frame=lambda *args: True,
        present=lambda interval: events.append('present'),
        synth3d_wait=lambda pts, timeout: events.append(('ready', pts)) or True,
        set_video_time_ms=lambda pts: events.append(('pts', pts)),
        synth3d_status=lambda: 'state=running pts_gap_ms=' + gap)
    return a, events


def test_one_exact_ack_per_slot():
    a, events = adapter()
    for _ in range(2):
        assert a._synthesize(*([np.empty((8, 8), np.uint8)] * 3), 1.)
    assert events == [('ready', -1.), ('pts', 0.), 'present', ('ready', 0.), 'present',
                      ('pts', 40.), 'present', ('ready', 40.), 'present']


def test_late_depth_cannot_be_encoded():
    a, events = adapter('41.708')
    with pytest.raises(RuntimeError, match='Incorrect depth'):
        a._synthesize(None, None, None, 1.)
    assert a._export_index == 0


def test_timeout_and_cancel_never_consume_previous_map():
    a, events = adapter()
    a._renderer.synth3d_wait = lambda pts, ms: pts < 0
    with pytest.raises(RuntimeError, match='Depth unavailable'):
        a._synthesize(None, None, None, 0.)
    assert events.count('present') == 1
    a._cancel.set()
    assert not a._wait_for_depth(0., 1.)
