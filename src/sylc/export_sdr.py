# -*- coding: utf-8 -*-
"""SDR conversion of an HDR source for the export, done by the screen's own
shader function (HDR export, lot 1).

An HDR source exported in SDR must give exactly the picture an SDR screen
shows: the native renderer draws each view with YUVtoRGB of
yuv_framepack.frag.hlsl (transfer_sel 2 for PQ, 4 for HLG) into an 8-bit
target off screen -- the format of the SDR swap chain -- and the export reads
it back; R'G'B' then becomes BT.709 limited I420 for x265.

reference_rgb8() mirrors that shader function in numpy (tests; chroma taken
nearest, so it matches the GPU where the chroma is locally constant).
transfer_sel_for() is the playback rule: the picture follows the display."""

import ctypes
import os

import numpy as np

# Rollback: '0' shows an HLG source the old way (legacy render, as SDR).
HLG_ENV = 'SYLC_HLG_RENDER'
# Rollback: '0' turns the export's GPU conversion off (ffmpeg's chain where
# there is one; an MV-HEVC source then has no SDR choice).
GPU_ENV = 'SYLC_EXPORT_SDR_GPU'
# Rollback: '0' brings back the older guesses for an HDR source whose matrix
# or primaries are not tagged (matrix by picture width on screen, BT.709 at
# export) in place of the one assumption, BT.2020 (untagged_hdr_bt2020).
UNTAGGED_ENV = 'SYLC_HDR_UNTAGGED_BT2020'
# Rollback: '0' brings back the former PQ / HLG -> SDR curve (Reinhard per
# channel, l = nits / 250, 1/2.2) on screen and at export.
CURVE_ENV = 'SYLC_SDR_CURVE'
SDR_DISPLAY_NITS = 100.0                # the SDR reference display
GRAPHICS_WHITE = 203.0 / 80.0           # BT.2408 graphics white in scRGB (subtitles over HDR)
PLANE_SCALE = 65535.0 / 1023.0          # 10-bit sample stored low in R16_UNORM -> [0, 1]

_UNTAGGED = frozenset(('', 'unknown', 'unspecified', 'reserved', 'n/a'))


def matrix_sel_for(space):
    """Display shader matrix selector for a colour space / matrix name:
    BT.2020 2, BT.709 1, BT.601 and anything else 0. One rule, on screen
    (native_decoder_mixin.hevc_color_selectors) and at export (the SDR
    conversion and the 2D->3D depth prep)."""
    s = (space or '').strip().lower()
    return 2 if s in ('bt2020nc', 'bt2020c') else 1 if s in ('bt709', '709') else 0


def untagged(token):
    """True for a colour tag that says nothing ('unspecified', 'unknown', ...)."""
    return (token or '').strip().lower() in _UNTAGGED


def untagged_hdr_bt2020(trc, environ=None):
    """True when an untagged matrix / primaries of a source with this transfer
    are taken as BT.2020 (non-constant luminance): an HDR source, PQ or HLG.
    One assumption, on screen and at export alike -- the display shader
    already takes BT.2020 primaries for every PQ / HLG picture, and HDR10 /
    HLG are defined in BT.2020."""
    env = os.environ if environ is None else environ
    return ((trc or '').strip().lower() in ('smpte2084', 'arib-std-b67')
            and env.get(UNTAGGED_ENV, '1') != '0')

_BT2020_TO_709 = np.array([[1.6605, -0.5876, -0.0728],
                           [-0.1246, 1.1329, -0.0083],
                           [-0.0182, -0.1006, 1.1187]], np.float32)


def gpu_allowed(environ=None):
    env = os.environ if environ is None else environ
    return env.get(GPU_ENV, '1') != '0'


def transfer_sel_for(trc, hdr_display, environ=None):
    """Shader transfer selector for a source transfer on a display:
    PQ 1 (HDR) / 2 (SDR), HLG 3 / 4, anything else 0 (legacy)."""
    env = os.environ if environ is None else environ
    trc = (trc or '').strip().lower()
    if trc == 'smpte2084':
        return 1 if hdr_display else 2
    if trc in ('arib-std-b67', 'hlg') and env.get(HLG_ENV, '1') != '0':
        return 3 if hdr_display else 4
    return 0


def pq_nits(e):
    """ST 2084 EOTF: signal in [0, 1] -> cd/m2."""
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    p = np.power(np.maximum(e, 0.0), 1.0 / m2)
    return 10000.0 * np.power(np.maximum(p - c1, 0.0) / (c2 - c3 * p), 1.0 / m1)


def pq_signal(nits):
    """ST 2084 inverse EOTF: cd/m2 -> signal in [0, 1]."""
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    y = np.power(np.clip(np.asarray(nits, np.float64) / 10000.0, 0.0, 1.0), m1)
    return np.power((c1 + c2 * y) / (1.0 + c3 * y), m2)


def eetf(nits, src_peak, dst_peak):
    """ITU-R BT.2390 EETF: light in cd/m2 of a source whose peak is `src_peak`
    -> light on a display whose peak is `dst_peak`. Identity below the knee, a
    Hermite knee in the PQ domain above it, the source's peak at the display's;
    identity when the display is at least as bright as the source. The shader
    mirrors it (SDR conversion: dst 100; HDR display adaptation: the display's
    peak)."""
    # the source's peak is never taken under the display's: a too-low declared
    # peak (a wrong MaxCLL) then leaves the light above it to the display's own
    # peak instead of clipping it at the declared value
    src = float(pq_signal(max(float(src_peak), float(dst_peak), 1e-3)))
    dst = float(pq_signal(max(float(dst_peak), 1e-3)))
    e1 = np.minimum(pq_signal(np.maximum(nits, 0.0)) / src, 1.0)
    max_lum = dst / src
    ks = 1.5 * max_lum - 0.5
    if ks < 1.0:
        t = (e1 - ks) / (1.0 - ks)
        t2, t3 = t * t, t * t * t
        knee = ((2 * t3 - 3 * t2 + 1) * ks + (t3 - 2 * t2 + t) * (1.0 - ks)
                + (-2 * t3 + 3 * t2) * max_lum)
        e1 = np.where(e1 > ks, knee, e1)
    return pq_nits(e1 * src)


def sdr_tone(nits, peak):
    """eetf to the 100 cd/m2 SDR reference display (the source's peak never
    under it). The shader's SDR path (transfer_sel 2 / 4, tone_peak_nits > 0)
    mirrors it."""
    return eetf(nits, max(float(peak), SDR_DISPLAY_NITS), SDR_DISPLAY_NITS)


def eetf_rgb(lin, src_peak, dst_peak):
    """eetf on the maximum of R, G, B; the three channels scaled by the same
    ratio (hue and saturation kept). lin: (..., 3) cd/m2."""
    m = np.max(lin, axis=-1, keepdims=True)
    mapped = eetf(m, src_peak, dst_peak)
    ratio = np.where(m > 0.0, mapped / np.where(m > 0.0, m, 1.0), 0.0)
    return lin * ratio


HDR_REFERENCE_WHITE = 203.0             # BT.2408 HDR reference white, cd/m2
HDR_BRIGHTNESS_LEVELS = ('mastered', 'brighter', 'desktop')
HDR_BRIGHTNESS_DEFAULT = 'desktop'


def hdr_brightness_gain(level, sdr_white):
    """Gain on an HDR picture's light for the HDR brightness chosen.
    'desktop': the picture scaled the way Windows scales the desktop -- an SDR
    value v is shown at v x the SDR white (sdr_white, scRGB units: 1.0 = 80
    cd/m2), so the HDR output's scRGB is scaled by the same factor; it is the
    light the screenshot preview (Win+Shift+S) shows, minus its clipping, which
    the display fitting replaces. Never below 1. 'mastered': 1, the absolute
    light. 'brighter': halfway (geometric). An unknown level is the default.
    (The first version put the BT.2408 reference white, 203 cd/m2, at the SDR
    white: x2.36 at 480 cd/m2, still about twice too dark to the eye.)"""
    desktop = max(1.0, float(sdr_white or 1.0))
    level = level if level in HDR_BRIGHTNESS_LEVELS else HDR_BRIGHTNESS_DEFAULT
    return {'mastered': 1.0, 'brighter': desktop ** 0.5, 'desktop': desktop}[level]


def hdr_display_rgb(lin709, src_peak, display_peak, gain):
    """The HDR output (scRGB, 1.0 = 80 cd/m2) of BT.709 linear light in cd/m2:
    the brightness gain, then the EETF from the film's peak (x gain) to the
    display's peak (none when display_peak <= 0). The shader mirrors it."""
    lin = np.asarray(lin709, np.float64) * float(gain)
    if display_peak and display_peak > 0.0:
        lin = eetf_rgb(lin, float(src_peak) * float(gain), float(display_peak))
    return lin / 80.0


def sdr_tone_rgb(lin, peak):
    """sdr_tone on the maximum of R, G, B (hue and saturation kept)."""
    return eetf_rgb(lin, max(float(peak), SDR_DISPLAY_NITS), SDR_DISPLAY_NITS)


def source_peak_nits(mastering_nits, max_cll, trc):
    """The peak light the SDR conversion compresses from: the lower of the
    mastering display's peak and MaxCLL when the source gives them, else the
    common HDR10 master (1000 cd/m2); HLG: its 1000 cd/m2 reference display.
    Never under the SDR display, never over PQ's 10000."""
    if (trc or '').strip().lower() in ('arib-std-b67', 'hlg'):
        return 1000.0
    known = [float(v) for v in (mastering_nits, max_cll) if v and float(v) > 0.0]
    peak = min(known) if known else 1000.0
    return float(min(max(peak, SDR_DISPLAY_NITS), 10000.0))


def sdr_curve_peak(mastering_nits, max_cll, trc, environ=None):
    """source_peak_nits, or 0 (the former curve) when SYLC_SDR_CURVE=0."""
    env = os.environ if environ is None else environ
    if env.get(CURVE_ENV, '1') == '0':
        return 0.0
    return source_peak_nits(mastering_nits, max_cll, trc)


def hlg_nits(e):
    """BT.2100 HLG on a 1000 cd/m2 display: inverse OETF per channel, then the
    OOTF (system gamma 1.2) on the BT.2020 scene luminance. e: (..., 3)."""
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    e = np.maximum(e, 0.0)
    scene = np.where(e <= 0.5, e * e / 3.0, (np.exp((e - c) / a) + b) / 12.0)
    ys = scene @ np.array([0.2627, 0.6780, 0.0593])
    return 1000.0 * np.power(np.maximum(ys, 1e-6), 0.2)[..., None] * scene


def reference_rgb8(y, u, v, matrix_sel=2, transfer='pq', peak_nits=None, *,
                   linear_chroma=False):
    """numpy mirror of YUVtoRGB (10-bit limited planes, 4:2:0) for an SDR
    display: R'G'B' 8-bit as the swap chain receives it. peak_nits: the
    source's peak (None: sdr_curve_peak's default for that transfer; 0: the
    former curve). The tooltip requests the display sampler's bilinear chroma.
    Keep nearest sampling by default for the reference tests."""
    if peak_nits is None:
        peak_nits = sdr_curve_peak(None, None, 'arib-std-b67' if transfer == 'hlg' else 'smpte2084')
    # 10-bit limited range expanded as the standard says (the shader's PQ / HLG path)
    y = (y.astype(np.float32) - 64.0) / 876.0
    def chroma(plane):
        if linear_chroma:
            import cv2
            values = cv2.resize(plane.astype(np.float32), (y.shape[1], y.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
        else:
            full = np.repeat(np.repeat(plane, 2, 0), 2, 1)
            values = full[:y.shape[0], :y.shape[1]].astype(np.float32)
        return (values - 512.0) / 896.0

    u, v = chroma(u), chroma(v)
    if matrix_sel == 2:
        rgb = np.stack((y + 1.4746 * v, y - 0.16455 * u - 0.57135 * v, y + 1.8814 * u), -1)
    elif matrix_sel == 1:
        rgb = np.stack((y + 1.5748 * v, y - 0.18732 * u - 0.46812 * v, y + 1.8556 * u), -1)
    else:
        rgb = np.stack((y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u), -1)
    nits = hlg_nits(rgb) if transfer == 'hlg' else pq_nits(rgb)
    lin709 = np.maximum(nits @ _BT2020_TO_709.T, 0.0)
    if peak_nits and peak_nits > 0.0:
        rel = np.minimum(sdr_tone_rgb(lin709, peak_nits) / SDR_DISPLAY_NITS, 1.0)
        out = np.power(rel, 1.0 / 2.4)               # encoded as an SDR master (BT.1886)
    else:
        lin = lin709 / 250.0                          # the former curve
        out = np.power(lin / (1.0 + lin), 1.0 / 2.2)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def rgb8_to_i420_bt709(rgb):
    """8-bit R'G'B' -> BT.709 limited-range I420 (chroma: mean of each 2x2)."""
    f = rgb[..., :3].astype(np.float32) / 255.0
    yy = f @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    cb = (f[..., 2] - yy) / 1.8556
    cr = (f[..., 0] - yy) / 1.5748
    h, w = yy.shape

    def quarter(c):
        return c[:h - h % 2, :w - w % 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))

    y8 = np.clip(np.rint(16.0 + 219.0 * yy), 0, 255).astype(np.uint8)
    u8 = np.clip(np.rint(128.0 + 224.0 * quarter(cb)), 0, 255).astype(np.uint8)
    v8 = np.clip(np.rint(128.0 + 224.0 * quarter(cr)), 0, 255).astype(np.uint8)
    return y8, u8, v8


class SdrConverter:
    """An off-screen native renderer that converts 10-bit HDR views with the
    screen's SDR function. Owned by the export thread: create, use and close
    it there. matrix_sel: 2 = BT.2020nc, 1 = BT.709 (the source's matrix)."""

    def __init__(self, width, height, matrix_sel=2, peak_nits=None):
        import mvc_demuxer_cpp
        self._peak = peak_nits      # None: sdr_curve_peak's default for the transfer
        user32 = ctypes.windll.user32
        user32.CreateWindowExW.restype = ctypes.c_void_p
        self._hwnd = user32.CreateWindowExW(0, 'STATIC', 'sylc-sdr-export', 0, 0, 0, 4, 4,
                                            None, None, None, None)
        if not self._hwnd:
            raise RuntimeError('could not create the offscreen SDR conversion window')
        self._r = mvc_demuxer_cpp.NativeRenderer()
        if not self._r.initialize(int(self._hwnd), int(width), int(height), False):
            err = self._r.last_error()
            self.close()
            raise RuntimeError(f'offscreen renderer init failed: {err}')
        self._r.set_uniforms(0, 0)
        self._matrix = int(matrix_sel)

    def render_rgb(self, y, u, v, transfer):
        """RGBA8 (H, W, 4) of one 10-bit view, as an SDR screen shows it."""
        sel = transfer_sel_for('arib-std-b67' if transfer == 'hlg' else 'smpte2084', False,
                               environ={})
        self._r.set_color_params(self._matrix, sel)
        peak = self._peak
        if peak is None:
            peak = sdr_curve_peak(None, None, 'arib-std-b67' if transfer == 'hlg' else 'smpte2084')
        self._r.set_tone_params(float(peak), GRAPHICS_WHITE)
        if not self._r.set_yuv_frame16(y, u, v, None, None, None, PLANE_SCALE):
            raise RuntimeError(f'plane upload failed: {self._r.last_error()}')
        return self._r.render_readback_rgba()

    def convert(self, y, u, v, transfer):
        """BT.709 limited I420 8-bit planes of one 10-bit view."""
        return rgb8_to_i420_bt709(self.render_rgb(y, u, v, transfer))

    def close(self):
        r, self._r = getattr(self, '_r', None), None
        if r is not None:
            try:
                r.shutdown()
            except Exception:
                pass
        hwnd, self._hwnd = getattr(self, '_hwnd', None), None
        if hwnd:
            ctypes.windll.user32.DestroyWindow(ctypes.c_void_p(hwnd))
