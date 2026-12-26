"""Use the Windows ABI with synthetic display paths only."""
import ctypes
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from sylc import display_signal as ds

DEVICE = r'\\.\DISPLAY2'
FP = ds.Signal(42, 5, (1920, 2205), (1920, 2205), (2750, 2250),
               148351648, 24000 / 1001, 1, 24000 / 1001, 1)


class API:
    attempts = 0
    missing = False

    def GetDisplayConfigBufferSizes(self, flags, n, m):
        assert flags == 2
        n._obj.value, m._obj.value = 2, 2
        return 0

    def QueryDisplayConfig(self, flags, n, paths, m, modes, topology):
        self.attempts += 1
        if self.attempts == 1:
            return 122
        p = paths[1]
        p.source, p.target, p.target_idx = 1, 42, 0xffffffff if self.missing else 1
        p.output, p.available, p.scaling, p.rate, p.divisor = 5, 1, 1, 24000, 1001
        modes[0].kind, modes[0].id = 1, 1
        modes[0].data.desktop[:] = FP.desktop
        modes[1].kind, modes[1].id = 2, 42
        v = modes[1].data.video
        v.active[:], v.total[:] = FP.active, FP.total
        v.rate, v.divisor, v.scan, v.pixel_hz = 24000, 1001, 1, FP.pixel_hz
        return 0

    def DisplayConfigGetDeviceInfo(self, ref):
        s = ref._obj
        s.name = DEVICE.lower() if s.id else r'\\.\DISPLAY1'
        return 0


def test_query_retries_and_picks_the_target_under_the_window():
    assert [ctypes.sizeof(t) for t in (ds._Path, ds._Mode, ds._Video)] == [72, 64, 48]
    if sys.platform == 'win32':
        assert ctypes.sizeof(ds._SourceName) == 84
    api = API()
    assert ds.active_signals(DEVICE, api) == [FP]
    assert api.attempts == 2
    assert not ds.active_signals(r'\\.\DISPLAY3', api)
    api.missing = True
    s, = ds.active_signals(DEVICE, api)
    assert s.desktop == FP.desktop and s.active == (0, 0) and s.hz == 0


@pytest.mark.parametrize('changes, status, field', [
    ({}, 'match', 'all'),
    ({'active': (3840, 2160)}, 'mismatch', 'active'),
    ({'total': (2200, 2250)}, 'mismatch', 'total'),
    ({'pixel_hz': 148500000}, 'mismatch', 'pixel_clock'),
    ({'hz': 24.0}, 'mismatch', 'refresh'),
    ({'scan': 2}, 'mismatch', 'scan'),
    ({'scan': 0}, 'unknown', 'scan'),
    ({'hz': 0}, 'unknown', 'refresh'),
    ({'pixel_hz': 0}, 'unknown', 'pixel_clock'),
])
def test_timing_verdict(changes, status, field):
    s = FP._replace(**changes)
    assert ds.compare_signal(s, ds.frame_packing_timing(23976)) == (status, field)


def test_signal_key_requires_unique_identified_matching_target(caplog):
    caplog.set_level('INFO')
    display = SimpleNamespace(active_signals=lambda device: [FP], monitor_edid=lambda device: b'private')
    def read():
        return ds.inspect_signal(display, DEVICE, 24000, 23)
    result, key = read()
    assert result == 'match' and key and key == read()[1]
    assert 'private' not in caplog.text and 'content=24.000Hz selected=@23' in caplog.text
    display.monitor_edid = lambda device: b'different'
    assert read()[1] != key
    display.monitor_edid = lambda device: None
    assert read() == ('match', None)
    display.active_signals = lambda device: [FP, FP._replace(target=3)]
    assert read() == ('unknown', None)
    display.active_signals = lambda device: [FP._replace(hz=24)]
    assert read() == ('mismatch', None)
    display.active_signals = lambda device: []
    assert read() == ('unknown', None)
    display.active_signals = lambda device: 1 / 0
    assert read() == ('unknown', None)
