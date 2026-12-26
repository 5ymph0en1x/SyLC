"""Read Windows' active display paths. No display settings are changed here.

The GDI source is the desktop. The target is the timing the driver says it
is sending. Neither can tell us if an HDMI receiver has locked to the signal.
"""
import ctypes as c
import hashlib
import logging
from typing import NamedTuple

from sylc.nvidia_display import frame_packing_timing

logger = logging.getLogger(__name__)
_U = c.c_uint32
_ACTIVE = 2  # QDC_ONLY_ACTIVE_PATHS, without virtual-mode packing


class _Path(c.Structure):
    # DISPLAYCONFIG_PATH_INFO, including both LUIDs (two DWORDs each).
    _fields_ = [('source_adapter', _U * 2), ('source', _U), ('source_idx', _U),
                ('source_flags', _U), ('target_adapter', _U * 2), ('target', _U),
                ('target_idx', _U), ('output', _U), ('rotation', _U),
                ('scaling', _U), ('rate', _U), ('divisor', _U), ('scan', _U),
                ('available', _U), ('target_flags', _U), ('flags', _U)]


class _Video(c.Structure):
    _fields_ = [('pixel_hz', c.c_uint64), ('horizontal', _U * 2),
                ('rate', _U), ('divisor', _U), ('active', _U * 2),
                ('total', _U * 2), ('standard', _U), ('scan', _U)]


class _Payload(c.Union):
    _fields_ = [('video', _Video), ('desktop', _U * 2)]


class _Mode(c.Structure):
    _fields_ = [('kind', _U), ('id', _U), ('adapter', _U * 2), ('data', _Payload)]


class _SourceName(c.Structure):
    _fields_ = [('kind', _U), ('size', _U), ('adapter', _U * 2), ('id', _U),
                ('name', c.c_wchar * 32)]


class Signal(NamedTuple):
    target: int
    output: int
    desktop: tuple
    active: tuple
    total: tuple
    pixel_hz: int
    hz: float
    scan: int
    path_hz: float
    scaling: int


def _read_paths(api):
    for _ in range(3):
        n, m = _U(), _U()
        rc = api.GetDisplayConfigBufferSizes(_ACTIVE, c.byref(n), c.byref(m))
        if rc:
            raise OSError(rc, 'GetDisplayConfigBufferSizes')
        if not n.value or not m.value:
            return (), ()
        paths, modes = (_Path * n.value)(), (_Mode * m.value)()
        rc = api.QueryDisplayConfig(_ACTIVE, c.byref(n), paths, c.byref(m), modes, None)
        if rc == 122:  # ERROR_INSUFFICIENT_BUFFER during a topology change
            continue
        if rc:
            raise OSError(rc, 'QueryDisplayConfig')
        return paths[:n.value], modes[:m.value]
    raise OSError(122, 'Display paths still changing')


def active_signals(device, api=None):
    """Return all targets of this GDI source, including clones. Never guess."""
    if api is None:
        api = c.WinDLL('user32')
    paths, modes = _read_paths(api)

    def mode(index, kind, adapter, number):
        if index < len(modes):
            entry = modes[index]
            if (entry.kind == kind and entry.id == number
                    and entry.adapter[:] == adapter[:]):
                return entry.data
        return None

    signals = []
    for p in paths:
        name = _SourceName(1, c.sizeof(_SourceName), p.source_adapter, p.source)
        if api.DisplayConfigGetDeviceInfo(c.byref(name)) or name.name.casefold() != device.casefold():
            continue
        src = mode(p.source_idx, 1, p.source_adapter, p.source)
        dst = mode(p.target_idx, 2, p.target_adapter, p.target)
        v = dst.video if dst and p.available else _Video()
        signals.append(Signal(
            p.target, p.output, tuple(src.desktop) if src else (0, 0),
            tuple(v.active), tuple(v.total), v.pixel_hz,
            v.rate / v.divisor if v.divisor else 0, v.scan,
            p.rate / p.divisor if p.divisor else 0, p.scaling))
    return signals


def compare_signal(signal, expected):
    """Allow clock quantisation while keeping 23.976 and 24.000 distinct."""
    size = expected['width'], expected['height']
    checks = [
        ('desktop', all(signal.desktop), signal.desktop == size),
        ('active', all(signal.active), signal.active == size),
        ('total', all(signal.total), signal.total == (expected['h_total'], expected['v_total'])),
        ('pixel_clock', signal.pixel_hz, abs(signal.pixel_hz - expected['pclk_10khz'] * 10000) <= 30000),
        ('refresh', signal.hz, abs(signal.hz - expected['millihz'] / 1000) <= 0.010),
        ('scan', signal.scan in (1, 2, 3), signal.scan == 1),
    ]
    bad = [name for name, known, ok in checks if known and not ok]
    missing = [name for name, known, _ in checks if not known]
    if bad:
        return 'mismatch', ','.join(bad)
    if missing:
        return 'unknown', ','.join(missing)
    return 'match', 'all'


def log_desktop(display, device, stage):
    try:
        for s in display.active_signals(device):
            logger.info("[DISPLAY-SIGNAL] %s %s target=%d desktop=%dx%d active=%dx%d "
                        "total=%dx%d pixel=%dHz vsync=%.6fHz", device, stage,
                        s.target, *s.desktop, *s.active, *s.total, s.pixel_hz, s.hz)
    except Exception as exc:
        logger.warning("[DISPLAY-SIGNAL] %s %s unavailable (%s)", device, stage, exc)


def inspect_signal(display, device, wanted, selected):
    """Log the requested and reported modes. Only a single, identified,
    matching path is eligible for remembering an explicit confirmation.
    """
    rate = {23: 23976, 24: 24000}.get(selected)
    expected = frame_packing_timing(rate or wanted)
    logger.info("[DISPLAY-SIGNAL] %s content=%.3fHz selected=@%d reference="
                "1920x2205p@%.3fHz total=%dx%d pixel=%dHz", device, wanted / 1000,
                selected, expected['millihz'] / 1000, expected['h_total'],
                expected['v_total'], expected['pclk_10khz'] * 10000)
    try:
        signals = display.active_signals(device)
        if not signals:
            logger.warning("[DISPLAY-SIGNAL] %s unknown (no matching active path)", device)
            return 'unknown', None
        results = []
        for s in signals:
            verdict, fields = compare_signal(s, expected)
            if rate is None and verdict == 'match':
                verdict, fields = 'unknown', 'selected_rate'
            results.append(verdict)
            logger.log(logging.INFO if verdict == 'match' else logging.WARNING,
                       "[DISPLAY-SIGNAL] %s target=%d output=%s desktop=%dx%d "
                       "active=%dx%d total=%dx%d pixel=%dHz vsync=%.6fHz "
                       "scan=%d path=%.6fHz scaling=%d result=%s fields=%s",
                       device, s.target, {5: 'HDMI', 10: 'DP'}.get(s.output, s.output),
                       *s.desktop, *s.active, *s.total, s.pixel_hz, s.hz, s.scan,
                       s.path_hz, s.scaling, verdict, fields)
        if 'mismatch' in results:
            return 'mismatch', None
        if len(signals) != 1 or results != ['match']:
            return 'unknown', None
        edid = display.monitor_edid(device)
        if not edid:
            return 'match', None
        # Keep identifiers local. Never put the EDID or serial in the log.
        key = hashlib.sha256(edid + repr((device, rate, signals[0])).encode()).hexdigest()
        return 'match', key
    except Exception as exc:
        logger.warning("[DISPLAY-SIGNAL] %s unknown (%s)", device, exc)
        return 'unknown', None
