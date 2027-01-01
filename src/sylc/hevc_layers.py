# -*- coding: utf-8 -*-
"""What a two-view (MV-HEVC) stream declares for its layers: the
profile_tier_level entries of its VPS and VPS extension (H.265 F.7.3.2.1).

Apple's HEVC Stereo Video Profile (June 2023) wants the base layer in Main or
Main 10 and the secondary eye layer in "Multiview Main or Multiview Main10
profile, corresponding to the same bit depth as the base layer". Multiview
Main is general_profile_idc 6 (H.265 G.11.1.1); its 10-bit form keeps the
idc and lifts the 8-bit constraint flag. stereo_profile_ok() checks exactly
that, on the VPS the file carries."""

import os
import subprocess
import sys

from sylc.runtime_paths import ffmpeg_tool

_NO_WINDOW = 0x08000000 if sys.platform == 'win32' else 0
MULTIVIEW_MAIN = 6
CONSTRAINT_FLAGS = ('max_12bit', 'max_10bit', 'max_8bit', 'max_422', 'max_420', 'max_mono',
                    'intra', 'one_picture_only', 'lower_bit_rate')


class _Bits:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def u(self, n):
        v = 0
        for _ in range(n):
            byte = self.data[self.pos >> 3]
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v

    def ue(self):
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError('bad Exp-Golomb code')
        return (1 << zeros) - 1 + self.u(zeros)

    def byte_align_ones(self):
        while self.pos & 7:
            self.u(1)


def _rbsp(nal):
    """NAL payload without its 2-byte header and emulation prevention bytes."""
    out, zeros = bytearray(), 0
    for b in nal[2:]:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def _ptl(r, profile_present, max_sub_layers_minus1):
    p = {'profile_present': bool(profile_present), 'bit': r.pos}
    if profile_present:
        p['profile_space'] = r.u(2)
        p['tier'] = r.u(1)
        p['profile_idc'] = r.u(5)
        p['compat'] = r.u(32)
        p['progressive'], p['interlaced'], p['non_packed'], p['frame_only'] = (
            r.u(1), r.u(1), r.u(1), r.u(1))
        # the 43 bits: constraint flags for the range-extension style profiles
        for name in CONSTRAINT_FLAGS:
            p[name] = r.u(1)
        r.u(43 - len(CONSTRAINT_FLAGS))
        r.u(1)                                   # inbld / reserved
    p['level_idc'] = r.u(8)
    sub_profile, sub_level = [], []
    for _ in range(max_sub_layers_minus1):
        sub_profile.append(r.u(1))
        sub_level.append(r.u(1))
    if max_sub_layers_minus1 > 0:
        for _ in range(max_sub_layers_minus1, 8):
            r.u(2)
    for i in range(max_sub_layers_minus1):
        if sub_profile[i]:
            r.u(88)
        if sub_level[i]:
            r.u(8)
    return p


def parse_vps(nal):
    """The VPS's profile_tier_level entries, in VPS order (index 0 = base
    VPS, 1 = start of the extension, then the extension's list)."""
    r = _Bits(_rbsp(nal))
    r.u(4)                                       # vps_video_parameter_set_id
    base_internal = r.u(1)
    r.u(1)                                       # base layer available
    max_layers_minus1 = r.u(6)
    max_sub_minus1 = r.u(3)
    r.u(1)
    r.u(16)
    ptls = [_ptl(r, 1, max_sub_minus1)]
    ordering = r.u(1)
    for _ in range(0 if ordering else max_sub_minus1, max_sub_minus1 + 1):
        r.ue(), r.ue(), r.ue()
    max_layer_id = r.u(6)
    num_layer_sets_minus1 = r.ue()
    for _ in range(num_layer_sets_minus1):
        for _ in range(max_layer_id + 1):
            r.u(1)
    if r.u(1):                                   # vps_timing_info_present_flag
        r.u(32), r.u(32)
        if r.u(1):
            r.ue()
        if r.ue():
            raise ValueError('VPS with HRD parameters: not read')
    result = {'max_layers_minus1': max_layers_minus1, 'base_internal': bool(base_internal),
              'ptls': ptls}
    if not r.u(1):                               # vps_extension_flag
        return result
    r.byte_align_ones()
    if max_layers_minus1 > 0 and base_internal:
        ptls.append(_ptl(r, 0, max_sub_minus1))
    splitting = r.u(1)
    mask = [r.u(1) for _ in range(16)]
    n_types = sum(mask)
    dim_len = [r.u(3) + 1 for _ in range(n_types - splitting)]
    nuh_present = r.u(1)
    dim_id = {}
    for i in range(1, max_layers_minus1 + 1):
        if nuh_present:
            r.u(6)
        if not splitting:
            dim_id[i] = [r.u(n) for n in dim_len]
    # view order index: the multiview scalability type is mask bit 1
    views = {0}
    if mask[1]:
        k = sum(mask[:1])
        views |= {dim_id[i][k] for i in dim_id if k < len(dim_id[i])}
    view_id_len = r.u(4)
    if view_id_len:
        for _ in range(len(views)):
            r.u(view_id_len)
    deps = {}
    for i in range(1, max_layers_minus1 + 1):
        deps[i] = [r.u(1) for _ in range(i)]
    independent = 1 + sum(1 for i in deps if not any(deps[i]))
    if independent > 1:
        r.ue()                                   # num_add_layer_sets
    if r.u(1):                                   # vps_sub_layers_max_minus1_present_flag
        for _ in range(max_layers_minus1 + 1):
            r.u(3)
    if r.u(1):                                   # max_tid_ref_present_flag
        for i in range(max_layers_minus1):
            for j in range(i + 1, max_layers_minus1 + 1):
                if deps[j][i]:
                    r.u(3)
    r.u(1)                                       # default_ref_layers_active_flag
    num_ptl_minus1 = r.ue()
    for _ in range(2 if base_internal else 1, num_ptl_minus1 + 1):
        ptls.append(_ptl(r, r.u(1), max_sub_minus1))
    result['views'] = len(views)
    return result


def _nals(data):
    i, n = 0, len(data)
    starts = []
    while True:
        j = data.find(b'\x00\x00\x01', i)
        if j < 0:
            break
        starts.append(j + 3)
        i = j + 3
    for k, s in enumerate(starts):
        e = (starts[k + 1] - 3) if k + 1 < len(starts) else n
        while e > s and data[e - 1] == 0:
            e -= 1
        yield data[s:e]


def _first_vps(path):
    if str(path).lower().endswith(('.hevc', '.h265', '.265', '.bit')):
        with open(path, 'rb') as f:
            data = f.read(4 << 20)
    else:
        ffmpeg = ffmpeg_tool('ffmpeg') or 'ffmpeg'
        data = subprocess.run(
            [ffmpeg, '-v', 'error', '-i', str(path), '-map', '0:v:0', '-c', 'copy',
             '-bsf:v', 'hevc_mp4toannexb', '-frames:v', '1', '-f', 'hevc', '-'],
            capture_output=True, timeout=60, creationflags=_NO_WINDOW).stdout
    for nal in _nals(data):
        if len(nal) > 2 and (nal[0] >> 1) & 0x3F == 32 and (nal[1] >> 3) == 0:
            return nal
    return None


def layer_profiles(path):
    """parse_vps() of the first base-layer VPS of a raw stream or a file."""
    nal = _first_vps(path)
    if nal is None:
        raise ValueError(f'no VPS in {os.path.basename(str(path))}')
    return parse_vps(nal)


def _ebsp(rbsp):
    """RBSP -> NAL payload: emulation prevention bytes put back."""
    out, zeros = bytearray(), 0
    for b in rbsp:
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def _set_bits(buf, pos, n, value):
    for k in range(n):
        bit = (value >> (n - 1 - k)) & 1
        byte, shift = (pos + k) >> 3, 7 - ((pos + k) & 7)
        buf[byte] = (buf[byte] & ~(1 << shift)) | (bit << shift)


# Apple's iPhone and Vision Pro write the second layer's profile like this at
# 8 bits; Multiview Main10 lifts the 8-bit constraint only.
_MULTIVIEW_FLAGS = {8: (1, 1, 1, 1, 1, 0, 0, 0, 0), 10: (1, 1, 0, 1, 1, 0, 0, 0, 0)}


def rewrite_vps(nal, bit_depth):
    """The same VPS with every Multiview Main entry of its extension
    declared the way Apple's profile reads it: compatibility flag 6 alone and
    the constraint flags of `bit_depth`. Other bits stay as they were."""
    vps = parse_vps(nal)
    rbsp = bytearray(_rbsp(nal))
    for p in vps['ptls'][1:]:
        if p.get('profile_present') and p['profile_idc'] == MULTIVIEW_MAIN:
            _set_bits(rbsp, p['bit'] + 8, 32, 1 << (31 - MULTIVIEW_MAIN))
            for k, flag in enumerate(_MULTIVIEW_FLAGS[bit_depth]):
                _set_bits(rbsp, p['bit'] + 44 + k, 1, flag)
    return bytes(nal[:2]) + _ebsp(bytes(rbsp))


class Cancelled(Exception):
    """fix_secondary_profile() stopped because `cancelled()` said so."""


def fix_secondary_profile(src, dst, bit_depth, chunk=16 << 20, cancelled=None):
    """Copy a raw HEVC stream, rewriting every base-layer VPS with
    rewrite_vps(); returns how many were rewritten. Streams the file;
    `cancelled()` is asked between chunks (raises Cancelled)."""
    cache, count = {}, 0
    with open(src, 'rb') as fi, open(dst, 'wb') as fo:
        buf, eof = b'', False
        while not eof:
            if cancelled is not None and cancelled():
                raise Cancelled()
            data = fi.read(chunk)
            eof = not data
            buf += data
            pos = 0
            while True:
                i = buf.find(b'\x00\x00\x01\x40\x01', pos)
                if i < 0:
                    keep = max(pos, len(buf) - 4)          # a start code may straddle the edge
                    break
                j = buf.find(b'\x00\x00\x01', i + 3)
                if j < 0 and not eof:
                    keep = i
                    break
                end = len(buf) if j < 0 else j
                while end > i + 5 and buf[end - 1] == 0:   # zero byte of a 4-byte start code
                    end -= 1
                nal = buf[i + 3:end]
                if nal not in cache:
                    cache[nal] = rewrite_vps(nal, bit_depth)
                fo.write(buf[pos:i + 3])
                fo.write(cache[nal])
                count += 1
                pos = end
            if eof:
                fo.write(buf[pos:])
                buf = b''
            else:
                fo.write(buf[pos:keep])
                buf = buf[keep:]
    return count


def _sei_messages(nal):
    r = _rbsp(nal)
    i = 0
    while i < len(r) and r[i] != 0x80:
        ptype = 0
        while r[i] == 0xFF:
            ptype += 255
            i += 1
        ptype += r[i]
        i += 1
        size = 0
        while r[i] == 0xFF:
            size += 255
            i += 1
        size += r[i]
        i += 1
        yield ptype, r[i:i + size]
        i += size


def reference_display_views(path):
    """(left_view_id, right_view_id) of the first 3D reference displays
    information SEI (payload 176) -- how Apple names the eyes (Annex A of
    its stereo profile) -- or None."""
    if str(path).lower().endswith(('.hevc', '.h265', '.265', '.bit')):
        with open(path, 'rb') as f:
            data = f.read(4 << 20)
    else:
        ffmpeg = ffmpeg_tool('ffmpeg') or 'ffmpeg'
        data = subprocess.run(
            [ffmpeg, '-v', 'error', '-i', str(path), '-map', '0:v:0', '-c', 'copy',
             '-bsf:v', 'hevc_mp4toannexb', '-frames:v', '1', '-f', 'hevc', '-'],
            capture_output=True, timeout=60, creationflags=_NO_WINDOW).stdout
    for nal in _nals(data):
        if len(nal) > 2 and (nal[0] >> 1) & 0x3F == 39:
            for ptype, payload in _sei_messages(nal):
                if ptype == 176:
                    r = _Bits(payload)
                    r.ue()                               # prec_ref_display_width
                    if r.u(1):
                        r.ue()                           # prec_ref_viewing_dist
                    r.ue()                               # num_ref_displays_minus1
                    return r.ue(), r.ue()
    return None


def stereo_profile_ok(vps, bit_depth):
    """(True, '') when the VPS declares a two-layer stream whose secondary
    layer has a Multiview Main profile at `bit_depth` (8 or 10), per Apple's
    HEVC Stereo Video Profile; else (False, the reason)."""
    if vps.get('max_layers_minus1', 0) < 1:
        return False, 'the stream declares a single layer'
    mv = [p for p in vps['ptls'][1:] if p.get('profile_present')
          and (p['profile_idc'] == MULTIVIEW_MAIN or (p['compat'] >> (31 - MULTIVIEW_MAIN)) & 1)]
    if not mv:
        idcs = [p.get('profile_idc') for p in vps['ptls'][1:] if p.get('profile_present')]
        return False, f'no Multiview Main profile for the second layer (profiles {idcs})'
    p = mv[0]
    if bit_depth == 8 and not p['max_8bit']:
        return False, 'the second layer is not declared 8-bit (Multiview Main)'
    if bit_depth == 10 and (p['max_8bit'] or not p['max_10bit']):
        return False, 'the second layer is not declared 10-bit (Multiview Main10)'
    return True, ''
