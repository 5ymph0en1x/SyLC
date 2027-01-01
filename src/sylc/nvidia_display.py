# -*- coding: utf-8 -*-
"""HDMI frame-packing modes through the NVIDIA driver.

Automatic playback borrows a missing timing for the fullscreen session.
The explicit create() API below retains the original persistent workflow.

A display that accepts 3D does not list 1920x2205 among its ordinary modes,
and the driver component that used to produce it (3D Vision / 3DTV Play) is
gone since 2019. What is left is the driver's "custom resolution", which the
user had to enter by hand in the NVIDIA Control Panel. This module does that
entry for them, with the same public interface the control panel sits on
(NVAPI, `nvapi64.dll`, shipped with every driver):

    NvAPI_DISP_TryCustomDisplay          put the display in the timing
    NvAPI_DISP_SaveCustomDisplay         keep it as a custom resolution
    NvAPI_DISP_RevertCustomDisplayTrial  leave the trial

Once saved, the mode is an ordinary driver mode: `sylc.display_mode` borrows
it with the plain Windows call, and Windows itself takes it back if the
player dies. Nothing here runs unless the display declares HDMI 3D and lacks
the mode (that policy lives in `FramePackDisplaySwitch`).

Measured on an RTX 4090 and a Sony projector, driver of late 2026: no
administrator rights needed. Try takes about 2.5 s and Revert about 5 s
per temporary session on this system.

The timing is not invented: it is the CTA-861 1080p24 timing (VIC 32) with
the vertical active and total doubled plus the 45-line gap, as HDMI 1.4a
specifies for frame packing, and it is identical to the one the control
panel stores for a hand-made 1920x2205 entry.
"""

import ctypes
import logging
import os
import sys

logger = logging.getLogger(__name__)

_U8, _U16, _U32 = ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32

NVAPI_OK = 0
_NVAPI_END_ENUMERATION = -7

# nvapi_interface.h (github.com/NVIDIA/nvapi): the DLL exports one function,
# nvapi_QueryInterface, that maps these ids to entry points.
_IDS = {
    'Initialize': 0x0150E828,
    'Unload': 0xD22BDD7E,
    'GetDisplayIdByDisplayName': 0xAE457190,
    'EnumCustomDisplay': 0xA2072D59,
    'TryCustomDisplay': 0x1F7DB630,
    'SaveCustomDisplay': 0x49882876,
    'RevertCustomDisplayTrial': 0xCBBD40F0,
}

_NV_FORMAT_A8R8G8B8 = 21
_MAX_CUSTOM_DISPLAYS = 64


class _TimingExt(ctypes.Structure):          # NV_TIMINGEXT
    _fields_ = [('flag', _U32), ('rr', _U16), ('rrx1k', _U32), ('aspect', _U32),
                ('rep', _U16), ('status', _U32), ('name', _U8 * 40)]


class _Timing(ctypes.Structure):             # NV_TIMING
    _fields_ = [('HVisible', _U16), ('HBorder', _U16), ('HFrontPorch', _U16),
                ('HSyncWidth', _U16), ('HTotal', _U16), ('HSyncPol', _U8),
                ('VVisible', _U16), ('VBorder', _U16), ('VFrontPorch', _U16),
                ('VSyncWidth', _U16), ('VTotal', _U16), ('VSyncPol', _U8),
                ('interlaced', _U16), ('pclk', _U32), ('etc', _TimingExt)]


class _Viewport(ctypes.Structure):           # NV_VIEWPORTF
    _fields_ = [('x', ctypes.c_float), ('y', ctypes.c_float),
                ('w', ctypes.c_float), ('h', ctypes.c_float)]


class _CustomDisplay(ctypes.Structure):      # NV_CUSTOM_DISPLAY
    _fields_ = [('version', _U32), ('width', _U32), ('height', _U32),
                ('depth', _U32), ('colorFormat', ctypes.c_int),
                ('srcPartition', _Viewport), ('xRatio', ctypes.c_float),
                ('yRatio', ctypes.c_float), ('timing', _Timing),
                ('hwModeSetOnly', _U32, 1)]


def _versioned(struct_type, version=1):
    # MAKE_NVAPI_VERSION: the driver checks the structure size it is handed.
    return ctypes.sizeof(struct_type) | (version << 16)


# CTA-861 VIC 32 (1920x1080p24): 2750x1125 total, 74.25 MHz, both syncs positive.
_H = dict(visible=1920, front=638, sync=44, total=2750)
_V = dict(visible=1080, front=4, sync=5, total=1125)
_GAP = 45                                    # blank lines between the two eyes


def frame_packing_timing(millihz):
    """The frame-packing timing at `millihz` (23976 or 24000), as plain numbers.

    Vertical active = 1080 + 45 + 1080 and vertical total = 2 x 1125: the
    line rate and blanking are those of 1080p24, the pixel clock doubles.
    """
    millihz = int(millihz)
    if millihz not in (23976, 24000):
        raise ValueError("frame packing runs at 23.976 or 24 Hz, not %r" % millihz)
    v_total = 2 * _V['total']
    # NVAPI counts the pixel clock in units of 10 kHz.
    exact_hz = 24000.0 / 1001.0 if millihz == 23976 else 24.0
    pclk = int(round(_H['total'] * v_total * exact_hz / 10000.0))
    return {
        'width': _H['visible'], 'height': 2 * _V['visible'] + _GAP,
        'h_front': _H['front'], 'h_sync': _H['sync'], 'h_total': _H['total'],
        'v_front': _V['front'], 'v_sync': _V['sync'], 'v_total': v_total,
        'pclk_10khz': pclk,
        # The whole-hertz rate Windows lists the mode under: 23 or 24.
        'logical_hz': millihz // 1000,
        'millihz': millihz,
        'name': 'CUST:%dx%dx%.3fHz' % (_H['visible'], 2 * _V['visible'] + _GAP,
                                        millihz / 1000.0),
    }


def _custom_display(millihz):
    values = frame_packing_timing(millihz)
    custom = _CustomDisplay()
    custom.version = _versioned(_CustomDisplay)
    custom.width, custom.height, custom.depth = values['width'], values['height'], 32
    custom.colorFormat = _NV_FORMAT_A8R8G8B8
    custom.srcPartition.x = custom.srcPartition.y = 0.0
    custom.srcPartition.w = custom.srcPartition.h = 1.0
    custom.xRatio = custom.yRatio = 1.0
    timing = custom.timing
    timing.HVisible, timing.HBorder = values['width'], 0
    timing.HFrontPorch, timing.HSyncWidth = values['h_front'], values['h_sync']
    timing.HTotal, timing.HSyncPol = values['h_total'], 0
    timing.VVisible, timing.VBorder = values['height'], 0
    timing.VFrontPorch, timing.VSyncWidth = values['v_front'], values['v_sync']
    timing.VTotal, timing.VSyncPol = values['v_total'], 0
    timing.interlaced = 0
    timing.pclk = values['pclk_10khz']
    timing.etc.flag = 0
    timing.etc.rr = values['logical_hz']
    timing.etc.rrx1k = values['millihz']
    timing.etc.aspect = 0
    timing.etc.rep = 1                       # no pixel repetition
    timing.etc.status = 0
    for index, byte in enumerate(values['name'].encode('ascii')[:39]):
        timing.etc.name[index] = byte
    return custom


class NvidiaFramePacking:
    """Borrow a timing for playback or explicitly create a saved mode."""

    def __init__(self, library=None):
        self._library = library              # injected by the tests
        self._query = None

    def _load(self):
        if self._query is not None:
            return True
        if self._library is None:
            if sys.platform != 'win32':
                return False
            # The driver's own copy, by full path: never a nvapi64.dll that
            # happens to sit next to the player or in the current directory.
            path = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'),
                                'System32', 'nvapi64.dll')
            if not os.path.isfile(path):
                return False
            try:
                self._library = ctypes.CDLL(path)
            except OSError:
                return False
        query = self._library.nvapi_QueryInterface
        query.restype = ctypes.c_void_p
        query.argtypes = [_U32]
        self._query = query
        return True

    def _call(self, name, argtypes, *args):
        """Status of one NVAPI call; -1 when the driver lacks the function."""
        address = self._query(_IDS[name])
        if not address:
            return -1
        return int(ctypes.CFUNCTYPE(ctypes.c_int, *argtypes)(address)(*args))

    def available(self):
        try:
            return self._load()
        except Exception:
            return False

    def _has(self, display_id, millihz):
        for index in range(_MAX_CUSTOM_DISPLAYS):
            custom = _CustomDisplay()
            custom.version = _versioned(_CustomDisplay)
            status = self._call('EnumCustomDisplay',
                                (_U32, _U32, ctypes.POINTER(_CustomDisplay)),
                                display_id, index, ctypes.byref(custom))
            if status != NVAPI_OK:
                return False
            if ((custom.width, custom.height) == (1920, 2205)
                    and abs(int(custom.timing.etc.rrx1k) - millihz) <= 5):
                return True
        return False

    def temporary(self, device, millihz):
        """Return an unstarted owner. No driver mode is saved by playback."""
        if not self._load():
            return None
        from sylc.framepack_owner import DisplayOwner
        return DisplayOwner(device, millihz)

    def run_trial(self, device, millihz, while_active):
        """Keep Try and Revert in one initialized process for the whole loan."""
        custom = _custom_display(millihz)
        if not self._load() or self._call('Initialize', ()) != NVAPI_OK:
            return False
        try:
            ids = (_U32 * 1)()
            id_ptr = ctypes.POINTER(_U32)
            if (self._call('GetDisplayIdByDisplayName', (ctypes.c_char_p, id_ptr),
                           str(device).encode('ascii'), ids) != NVAPI_OK or not ids[0]
                    or not self._query(_IDS['RevertCustomDisplayTrial'])):
                return False
            rc = self._call('TryCustomDisplay', (id_ptr, _U32, ctypes.POINTER(_CustomDisplay)),
                            ids, 1, ctypes.byref(custom))
            if rc != NVAPI_OK:
                return False
            try:
                while_active()
            finally:
                status = self._call('RevertCustomDisplayTrial', (id_ptr, _U32), ids, 1)
            return status == NVAPI_OK
        finally:
            self._call('Unload', ())

    def create(self, device, millihz):
        """Try, save and leave the frame-packing timing on `device`.

        True when the driver holds the mode afterwards. The display is left
        in whatever mode the driver's revert chose; the caller puts the
        desktop mode back.
        """
        if not self._load():
            return False
        if self._call('Initialize', ()) != NVAPI_OK:
            return False
        tried = False
        ids = (_U32 * 1)()
        try:
            display_id = _U32(0)
            status = self._call(
                'GetDisplayIdByDisplayName',
                (ctypes.c_char_p, ctypes.POINTER(_U32)),
                str(device).encode('ascii', 'replace'), ctypes.byref(display_id))
            if status != NVAPI_OK:
                # Not driven by an NVIDIA GPU: nothing to do, nothing to report.
                logger.info("[DISPLAY] %s is not an NVIDIA output (status %d)",
                            device, status)
                return False
            ids[0] = display_id.value
            if self._has(display_id.value, millihz):
                return True
            custom = _custom_display(millihz)
            status = self._call(
                'TryCustomDisplay',
                (ctypes.POINTER(_U32), _U32, ctypes.POINTER(_CustomDisplay)),
                ids, 1, ctypes.byref(custom))
            if status != NVAPI_OK:
                logger.info("[DISPLAY] %s: the NVIDIA driver refused the "
                            "frame-packing timing (status %d)", device, status)
                return False
            tried = True
            # This output and this monitor only: the entry never follows the
            # cable to another display.
            status = self._call('SaveCustomDisplay',
                                (ctypes.POINTER(_U32), _U32, _U32, _U32),
                                ids, 1, 1, 1)
            if status != NVAPI_OK:
                logger.info("[DISPLAY] %s: the NVIDIA driver did not keep the "
                            "frame-packing mode (status %d)", device, status)
                return False
            logger.info("[DISPLAY] %s: frame-packing mode %s added to the "
                        "NVIDIA driver", device,
                        frame_packing_timing(millihz)['name'])
            return True
        finally:
            try:
                if tried:
                    self._call('RevertCustomDisplayTrial',
                               (ctypes.POINTER(_U32), _U32), ids, 1)
            finally:
                self._call('Unload', ())


__all__ = ['NvidiaFramePacking', 'frame_packing_timing']
