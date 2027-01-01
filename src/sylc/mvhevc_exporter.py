# -*- coding: utf-8 -*-
r"""MV-HEVC QuickTime export pipeline engine (Task EX-2, remux fast-path EX-2b).

One background, cancellable job (`MVHEVCExporter`, a QThread) turns any of SyLC's
four 3D source families into an Apple-spatial `.mov` (hvc1 + hvcC + lhvC + colr
nclx, 2 views), following the empirical verdicts of EX-1
(`.superpowers\sdd\briefs\ex-task-1-report.md`):

    [source adapter] -> raw 8-bit yuv420p PACKED frames (SBS canvas, or native TAB)
       -> x265.exe --multiview-config (STDIN pipe) -> out.hevc
       -> MP4Box mux (video + colr nclx + audio) -> out.mov

EX-2b amendment: when the source is ALREADY MV-HEVC (`kind == 'mvhevc'`), never
re-encode when a copy suffices. Three tiers (spec 2026-07-22 amendment §2):

    Tier 1: source container already hvc1+hvcC+lhvC-conformant (probed by a
            bounded box-tree walk, `probe_mv_hevc_container` -- header-only
            reads, NEVER touches mdat/moof payload) -> temp-copy the file
            verbatim + an audio-compat pass (table below) if the source audio
            needs it -> DONE, no x265, no MP4Box.
    Tier 2: not Tier-1-conformant -> extract the video ES with
            `-bsf:v hevc_mp4toannexb` (layer NALs travel with a stream copy) ->
            verify dependent-view NAL survival (`_count_layer_nals`, must be
            roughly half the VCL NALs) -> MP4Box mux (hvcC+lhvC, same command
            as the reencode path) + audio.
    Tier 3: any Tier-1/2 failure (mux error, layer-NAL check, or the existing
            `_validate` ffprobe+dogfood gate) -> log
            "[EXPORT] remux impossible (<reason>) -> reencodage" and fall
            through to the UNCHANGED reencode path (MVHEVCAdapter -> x265).

    EX-2b finding (refines EX-1 §3): EX-1 found ffmpeg CANNOT WRITE lhvC when
    building an hvc1 sample entry FROM A BARE ELEMENTARY STREAM. That is a
    different code path from a `-c:v copy` REMUX of a container that ALREADY
    carries a conformant hvc1+hvcC+lhvC sample entry -- empirically verified
    (see ex-task-2b-report.md) to copy hvcC/lhvC byte-for-byte AND leave the
    VCL NAL bytes bit-exact. Tier 1's audio-compat pass therefore uses a plain
    ffmpeg `-c:v copy` remux (re-verified against the box probe afterward,
    belt-and-braces), NOT Tier-2's extract+MP4Box mechanics.

Four adapters, one uniform packed-frame stream to x265 (§2 of the design spec):
  * PackedAdapter  (F-SBS / F-TAB, HEVC or H.264): decoded OUT-OF-PROCESS by the
    installed ffmpeg CLI to rawvideo on a pipe. F-SBS -> x265 format=1 (side-by-
    side); F-TAB -> x265 format=2 (top-bottom, fed NATIVELY, no re-pack — EX-1
    verdict 2c2). 10-bit sources are dithered to 8-bit by ffmpeg (`-pix_fmt
    yuv420p`).
  * MVHEVCAdapter  (MV-HEVC): OUR `LavfHevcSource.read_view_pair` (SW, allow_hw=
    False) -> hstack(L,R) -> SBS feed (format=1). 10-bit views ordered-dithered
    to 8-bit here.
  * MVCAdapter     (MVC MKV / SSIF / dual-file): a DEDICATED demuxer
    (`mvc_demuxer_cpp`) + a PRIVATE synchronous edge264 session (never the live
    player's). Base + dependent AUs are fed to one edge264 session; each decoded
    Edge264Frame carries BOTH views (base in `samples[]`, dependent in
    `samples_mvc[]`). Views are RE-PAIRED by PictureOrderCnt (edge264 can glue
    base[X] with dep[X-1] on B-frame GOPs — [[mvc-view-pairing-saccade]]) before
    hstack -> SBS feed (format=1). Nothing else on earth decodes MVC; this is the
    crown jewel.

The `--input-res` passed to x265 is the PER-VIEW resolution, NOT the packed
canvas (EX-1's single most important gotcha): x265 doubles it internally
(width for format=1, height for format=2).

Audio (§2 step 4): remuxed from the ORIGINAL source by ffmpeg. AAC/AC3-family
(QuickTime-safe) are stream-copied; TrueHD/DTS/other are transcoded to AAC 384k.
The audio elementary is then muxed by MP4Box alongside the video so the single
muxer that writes `lhvC` (MP4Box — ffmpeg cannot, EX-1 §3) stays the sole muxer
and the layered stream is never re-wrapped by a tool that would drop the
dependent-view parameter sets.

Lifecycle: a per-job temp workdir under %TEMP% holds every intermediate; a
try/finally purges it on ANY exit. `cancel()` terminates the child processes
(x265/ffmpeg/mp4box) without zombies, purges, and emits failed('annule'). The
job NEVER touches the live player's decode instances (dedicated instances only).

The `vexu` box injection lives in `vexu_injector.py` (Task EX-3) and runs as
the shared tail of EVERY tier — it is what makes the output Apple *spatial*
video rather than merely stereo HEVC.

## Hardening invariants

Five rules the pipeline now enforces rather than hopes for. Each exists
because its absence produced a wrong file (or destroyed a good one) while
reporting success; `tests\export\test_hardening.py` pins all of them.

  1. **The destination is never at risk.** The finished movie is staged
     beside the target and swapped in with `os.replace` (see `_finalize`).
     A failure at any point — full disk, locked file, a validation refusal —
     leaves whatever was already at `out_path` untouched. Nothing is ever
     deleted in the hope that a later step will succeed.

  2. **A short export is a failed export.** ffmpeg's stderr and return code
     are read (`PackedAdapter.frames` -> `adapter.error`), and the encoded
     frame count is checked against the source's (`_check_completeness`,
     gross shortfall = refuse, small = warn). A decoder that dies mid-file
     can no longer come back as a complete-looking movie.

  3. **Geometry is checked before a frame is decoded.** Odd per-view
     dimensions have no 4:2:0 chroma size, and a packed canvas that
     disagrees with the source frame desynchronises every fixed-size raw
     read after the first. Both are refused by name (`_finalise_meta`,
     `PackedAdapter.metadata`), not rounded away.

  4. **Never emit 8-bit PQ/HLG.** The bundled x265 is an 8-bit-only build.
     An HDR source is tone-mapped to bt709 SDR where the frames pass
     through ffmpeg, and refused with the reason where they do not (see
     the "HDR policy" section). The remux fast-path is exempt: it copies,
     so an HDR MV-HEVC source stays bit-exact — the correct handling.

  5. **What we claim, we verify on the final bytes.** `_validate` re-reads
     the output and asserts hvc1 + hvcC + lhvC + a parseable vexu, then
     ffprobe's two views, then a dogfood decode with our own reader — no
     stage is trusted on its own say-so.

Audio remains best-effort (a soundtrack we cannot convert must not cost a
whole re-encode), but no longer silently: `audio_status` reaches the
completion payload and the UI warns when a file came back video-only.

Windows-only; ctypes + PySide6.
"""
import collections
import errno
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from PySide6.QtCore import QThread, Signal

from sylc.export_range import (SEEK_GUARDS_S, ExportRange, RangeGate, TimedFrameReader,
                               TimeOrigin, cfr_slots, probe_audio_start,
                               ffmpeg_passthrough_args, probe_time_origin,
                               seek_allowed, seek_enabled, tolerance_s,
                               TimeJump, missing_slots, seek_start_allowed)
from sylc.i18n import tr
from sylc.runtime_paths import ffmpeg_tool
from sylc.stereo_eye_order import UNKNOWN, effective_view_swap, normalise_eye_order

logger = logging.getLogger(__name__)

def _resolve_tool_root():
    """Directory that should contain ``tools/x265`` + ``tools/gpac``.

    Handles three deployments with one probe:
      - source run        -> the module directory (__file__)
      - Nuitka standalone -> the .dist directory (exe / __file__ both live there)
      - Nuitka --onefile  -> the LAUNCHER exe directory, NOT the temporary payload
        extraction dir that __file__ resolves to. In onefile mode ``sys.argv[0]``
        is the original launcher exe (Nuitka only exports NUITKA_ONEFILE_PARENT,
        a PID, so argv[0] is the reliable path); ``tools\\`` is shipped SIDE-BY-SIDE
        with that exe, so the payload/temp dir will NOT contain it.
    Each candidate is accepted only if it actually holds x265.exe, so ordering is
    safe; falls back to the module dir (keeps a sane path for the missing-tool
    tooltip)."""
    cands = []
    for _c in (os.environ.get('NUITKA_ONEFILE_BINARY'),   # future-proof (unset on 4.1.2)
               sys.argv[0] if sys.argv else None,          # onefile launcher / standalone exe / source script
               sys.executable,                             # exe dir (belt-and-braces)
               __file__):                                  # source + standalone dist dir
        if not _c:
            continue
        try:
            _d = os.path.dirname(os.path.abspath(_c))
        except Exception:
            continue
        if _d and _d not in cands:
            cands.append(_d)
    for _d in cands:
        if os.path.isfile(os.path.join(_d, 'tools', 'x265', 'x265.exe')):
            return _d
    return os.path.dirname(os.path.abspath(__file__))


_ROOT = _resolve_tool_root()
X265 = os.path.join(_ROOT, 'tools', 'x265', 'x265.exe')
MP4BOX = os.path.join(_ROOT, 'tools', 'gpac', 'mp4box.exe')

# CREATE_NO_WINDOW so spawned console tools never flash a window when the GUI runs.
_NO_WINDOW = 0x08000000 if sys.platform == 'win32' else 0

REORDER_DEPTH = 4          # matches MVCDecoderThread — buffers the base/dep POC drift


# ---------------------------------------------------------------------------
# tool discovery
# ---------------------------------------------------------------------------
def _ffmpeg_path():
    return ffmpeg_tool('ffmpeg') or 'ffmpeg'


def _ffprobe_path():
    return ffmpeg_tool('ffprobe') or 'ffprobe'


def missing_tools():
    """Use the same tool discovery in the menu and the export worker."""
    missing = []
    if not os.path.isfile(X265):
        missing.append('x265.exe')
    if not os.path.isfile(MP4BOX):
        missing.append('mp4box.exe')
    for name in ('ffmpeg', 'ffprobe'):
        if not ffmpeg_tool(name):
            missing.append(name + '.exe')
    return missing


def tools_available():
    """True iff every external tool the pipeline needs is present."""
    return not missing_tools()


# ---------------------------------------------------------------------------
# ffprobe metadata + colour mapping
# ---------------------------------------------------------------------------
# ffprobe colour token -> x265 token. Most names are shared verbatim; the map is
# just the guard/normaliser. Unknown/unspecified fall back to bt709 (8-bit SDR).
_X265_PRIM = {'bt709', 'bt470m', 'bt470bg', 'smpte170m', 'smpte240m', 'film',
              'bt2020', 'smpte428', 'smpte431', 'smpte432'}
_X265_TRC = {'bt709', 'bt470m', 'bt470bg', 'smpte170m', 'smpte240m', 'linear',
             'log100', 'log316', 'iec61966-2-4', 'bt1361e', 'iec61966-2-1',
             'bt2020-10', 'bt2020-12', 'smpte2084', 'smpte428', 'arib-std-b67'}
_X265_MATRIX = {'gbr', 'bt709', 'fcc', 'bt470bg', 'smpte170m', 'smpte240m',
                'ycgco', 'bt2020nc', 'bt2020c', 'smpte2085',
                'chroma-derived-nc', 'chroma-derived-c', 'ictcp'}
# LavfHevcSource heuristic names ('709'/'601') and a few aliases -> x265 tokens.
_ALIAS = {'709': 'bt709', '601': 'smpte170m', 'bt601': 'smpte170m',
          'bt2020': 'bt2020', 'bt2020nc': 'bt2020nc', 'unknown': None,
          'unspecified': None, 'reserved': None, 'n/a': None, '': None, None: None}


_SPACE_PRIMARIES = {'bt2020nc': 'bt2020', 'bt2020c': 'bt2020', 'bt709': 'bt709', '709': 'bt709'}


def _map_prim(v):
    v = _ALIAS.get(v, v)
    return v if v in _X265_PRIM else 'bt709'


def _map_trc(v):
    v = _ALIAS.get(v, v)
    return v if v in _X265_TRC else 'bt709'


def _map_matrix(v):
    v = _ALIAS.get(v, v)
    return v if v in _X265_MATRIX else 'bt709'


def _stream_rate(stream):
    """Pictures per second of an ffprobe video stream, 0.0 when it has none."""
    for key in ('avg_frame_rate', 'r_frame_rate'):
        try:
            n, d = str(stream.get(key) or '').split('/')
            n, d = float(n), float(d)
        except (TypeError, ValueError):
            continue
        if n > 0.0 and d > 0.0:
            return n / d
    return 0.0


def _pick_video_stream(streams):
    """Rank, among the video streams ffprobe lists, of the one that is the
    film: the first that is not an attached picture, has a size and a rate a
    film can have. Falls back to the first, which is what was always read.

    The first video stream is not always the film. In a 3D Blu-ray .ssif it
    can be the MVC dependent view, which ffprobe cannot describe (0x0,
    r_frame_rate 90000/1): x265 was then run at 90000 pictures per second and
    the export failed its validation after the whole encode."""
    for rank, st in enumerate(streams or ()):
        if int((st.get('disposition') or {}).get('attached_pic') or 0) == 1:
            continue
        if int(st.get('width') or 0) <= 0 or int(st.get('height') or 0) <= 0:
            continue
        if 1.0 <= _stream_rate(st) <= 1000.0:
            return rank
    return 0


def probe_metadata(path):
    """ffprobe the film's video stream (see _pick_video_stream) + the first
    audio stream. Returns a dict with the packed-
    canvas geometry-agnostic facts (per-view derivation is the adapter's job):
    width/height (as stored), pix_fmt, fps_str/fps_float, colour tokens (x265),
    the RAW source transfer/primaries (HDR policy needs the untranslated
    tokens, since _map_trc() flattens everything unknown to bt709), range_full,
    nb_frames, duration_s, audio_codec (or None).

    Raises RuntimeError when ffprobe itself fails or reports no video stream.
    Silently returning zeroed geometry (the old behaviour) turned an
    unreadable/permission-denied source into a confusing downstream failure
    ('adapter frame size 0 != 0') instead of naming the real cause."""
    exe = _ffprobe_path()
    v = subprocess.run(
        [exe, '-v', 'error', '-select_streams', 'v', '-show_entries',
         'stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,'
         'color_primaries,color_transfer,color_space,color_range,nb_frames,duration:'
         'stream_disposition=attached_pic:'
         'stream_tags=DURATION,DURATION-eng,NUMBER_OF_FRAMES,NUMBER_OF_FRAMES-eng:'
         'stream_side_data:'
         'format=duration,format_name',
         '-of', 'json', path], capture_output=True, text=True,
         creationflags=_NO_WINDOW)
    if v.returncode != 0:
        raise RuntimeError(f'ffprobe failed on {os.path.basename(path)} '
                           f'(rc={v.returncode}): {(v.stderr or "").strip()[-300:]}')
    try:
        video_probe = json.loads(v.stdout or '{}')
    except ValueError as e:
        raise RuntimeError(f'ffprobe returned unparsable JSON for '
                           f'{os.path.basename(path)}: {e}') from None
    streams = video_probe.get('streams') or []
    if not streams:
        raise RuntimeError(f'no video stream found in {os.path.basename(path)}')
    video_stream = _pick_video_stream(streams)
    if video_stream:
        logger.info('[EXPORT] probe: video stream %d of %s is the film '
                    '(the first has no usable size or rate)',
                    video_stream, os.path.basename(path))
    st = streams[video_stream]
    fmt = video_probe.get('format') or {}
    tags = st.get('tags') or {}
    a = subprocess.run(
        [exe, '-v', 'error', '-select_streams', 'a:0', '-show_entries',
         'stream=codec_name,channels,channel_layout', '-of', 'json', path],
        capture_output=True, text=True, creationflags=_NO_WINDOW)
    ast = (json.loads(a.stdout or '{}').get('streams') or [{}])
    audio_codec = ast[0].get('codec_name') if ast else None
    try:
        audio_channels = int(ast[0].get('channels') or 0) if ast else 0
    except (TypeError, ValueError):
        audio_channels = 0
    audio_layout = (ast[0].get('channel_layout') or '').strip().lower() if ast else ''

    def _rate(s):
        try:
            n, d = s.split('/')
            n, d = float(n), float(d)
            return (s, n / d) if d else (None, 0.0)
        except Exception:
            return (None, 0.0)

    fps_str, fps_float = _rate(st.get('r_frame_rate') or '')
    if not fps_float:
        fps_str, fps_float = _rate(st.get('avg_frame_rate') or '')
    if not fps_float:
        fps_str, fps_float = '24/1', 24.0
    def _duration(value):
        if value in (None, '', 'N/A'):
            return 0.0
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            pass
        # Matroska statistics tags use HH:MM:SS.nnnnnnnnn.
        try:
            parts = str(value).strip().split(':')
            if len(parts) == 3:
                h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
                return max(0.0, h * 3600.0 + m * 60.0 + s)
        except (TypeError, ValueError):
            pass
        return 0.0

    def _positive_int(*values):
        for value in values:
            if value in (None, '', 'N/A'):
                continue
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed
        return 0

    # Matroska frequently omits AVStream.duration/nb_frames while exposing the
    # exact values in Format.duration and mkvmerge statistics tags.  Considering
    # every bounded header-level source avoids an expensive full-file
    # ``-count_frames`` scan and gives the progress dialog an ETA immediately.
    dur = next((d for d in (
        _duration(st.get('duration')),
        _duration(fmt.get('duration')),
        _duration(tags.get('DURATION')),
        _duration(tags.get('DURATION-eng')),
    ) if d > 0.0), 0.0)
    nbf = _positive_int(
        st.get('nb_frames'),
        tags.get('NUMBER_OF_FRAMES'),
        tags.get('NUMBER_OF_FRAMES-eng'))
    hdr = _hdr_side_data(st.get('side_data_list'))
    src_transfer = (st.get('color_transfer') or '').strip().lower()
    if src_transfer in _HDR_TRANSFERS and (hdr['mastering'] is None or hdr['max_cll'] is None):
        # Matroska and raw streams carry them in the first picture's SEI.
        first = _first_picture_side_data(exe, path, video_stream)
        for key in ('mastering', 'max_cll', 'max_fall'):
            if hdr[key] is None:
                hdr[key] = first[key]
    # An HDR source whose matrix / primaries are not tagged is BT.2020, as the
    # screen takes it (one assumption: sylc.export_sdr.untagged_hdr_bt2020).
    from sylc.export_sdr import untagged, untagged_hdr_bt2020
    assume = untagged_hdr_bt2020(src_transfer)
    colorprim = ('bt2020' if assume and untagged(st.get('color_primaries'))
                 else _map_prim(st.get('color_primaries')))
    colormatrix = ('bt2020nc' if assume and untagged(st.get('color_space'))
                   else _map_matrix(st.get('color_space')))
    assumed = assume and (untagged(st.get('color_primaries')) or untagged(st.get('color_space')))
    return {
        # rank of the stream read, among the video streams (ffmpeg's v:N)
        'video_stream': video_stream,
        'width': int(st.get('width') or 0),
        'height': int(st.get('height') or 0),
        # display rotation in degrees (width / height above are as stored;
        # ffmpeg turns the pictures it decodes: see _BaseAdapter._shown_geometry)
        'rotation': _rotation(st.get('side_data_list')),
        'pix_fmt': st.get('pix_fmt') or '',
        'fps_str': fps_str or '24/1',
        'fps_float': fps_float or 24.0,
        'colorprim': colorprim,
        'transfer': _map_trc(st.get('color_transfer')),
        'colormatrix': colormatrix,
        # matrix / primaries taken as BT.2020 because the HDR source did not tag them
        'colour_assumed': assumed,
        # untranslated, for the HDR verdict (see _hdr_transfer)
        'src_transfer': src_transfer,
        'src_primaries': (st.get('color_primaries') or '').strip().lower(),
        'src_space': (st.get('color_space') or '').strip().lower(),
        'codec_name': (st.get('codec_name') or '').strip().lower(),
        'range_full': (st.get('color_range') == 'pc'),
        'nb_frames': nbf,
        'duration_s': dur,
        'audio_codec': audio_codec,
        'audio_channels': audio_channels,
        'audio_layout': audio_layout,
        # what libavformat opened the file as ('mov,mp4,m4a,3gp,3g2,mj2',
        # 'matroska,webm', ...): the container, whatever the file is called
        'format_name': (fmt.get('format_name') or '').strip().lower(),
        # HDR facts (HDR export, lot 1): Dolby Vision configuration record,
        # mastering display (x265 units: chromaticities in 0.00002, light in
        # 0.0001 cd/m2) and content light levels; None when the source has none
        **hdr,
    }


def _ratio_units(value, scale):
    """ffprobe rational ('34000/50000') -> integer in units of 1/scale."""
    try:
        num, _, den = str(value).partition('/')
        v = float(num) / float(den or 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return int(round(v * scale)) if math.isfinite(v) else None


def _rotation(side_data):
    """Degrees of the display rotation an ffprobe side_data_list carries
    (a portrait phone video: 90 or -90), 0 when none."""
    for sd in side_data or ():
        if 'rotation' in sd:
            try:
                return int(round(float(sd['rotation'])))
            except (TypeError, ValueError):
                return 0
    return 0


def _hdr_side_data(side_data):
    """Dolby Vision, mastering display and light levels from an ffprobe
    side_data_list (a stream's, or a picture's)."""
    out = {'dv_profile': None, 'dv_bl_compat': None, 'mastering': None,
           'max_cll': None, 'max_fall': None}
    for sd in side_data or ():
        kind = (sd.get('side_data_type') or '').lower()
        if kind == 'dovi configuration record':
            try:
                out['dv_profile'] = int(sd.get('dv_profile'))
                out['dv_bl_compat'] = int(sd.get('dv_bl_signal_compatibility_id') or 0)
            except (TypeError, ValueError):
                pass
        elif kind == 'mastering display metadata':
            pts = {}
            for name, key in (('r', 'red'), ('g', 'green'), ('b', 'blue'), ('wp', 'white_point')):
                x, y = (_ratio_units(sd.get(f'{key}_x'), 50000),
                        _ratio_units(sd.get(f'{key}_y'), 50000))
                if x is None or y is None:
                    break
                pts[name] = (x, y)
            hi = _ratio_units(sd.get('max_luminance'), 10000)
            lo = _ratio_units(sd.get('min_luminance'), 10000)
            if len(pts) == 4 and hi:
                out['mastering'] = dict(pts, max_luma=hi, min_luma=lo or 0)
        elif kind == 'content light level metadata':
            try:
                out['max_cll'] = int(sd.get('max_content'))
                out['max_fall'] = int(sd.get('max_average'))
            except (TypeError, ValueError):
                pass
    return out


def _first_picture_side_data(exe, path, video_stream):
    try:
        r = subprocess.run(
            [exe, '-v', 'error', '-select_streams', f'v:{int(video_stream)}',
             '-read_intervals', '%+#1', '-show_entries', 'frame_side_data',
             '-of', 'json', path], capture_output=True, text=True, timeout=60,
            creationflags=_NO_WINDOW)
        frames = json.loads(r.stdout or '{}').get('frames') or [{}]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        frames = [{}]
    return _hdr_side_data(frames[0].get('side_data_list'))


def hdr_kind(meta):
    """'pq', 'hlg' or None, from the raw source transfer."""
    return {'smpte2084': 'pq', 'arib-std-b67': 'hlg'}.get(
        (meta.get('src_transfer') or '').strip().lower())


def dv_without_base(meta):
    """A Dolby Vision source with no base layer a player can show (profile 5,
    or a compatibility id of 0): nothing of it can be re-encoded."""
    profile = meta.get('dv_profile')
    if profile is None:
        return False
    return profile == 5 or not meta.get('dv_bl_compat')


# ISO/IEC 23091-2 (CICP) codes for MP4Box's colr box: it refuses ffmpeg's
# names ('bt2020nc' -> "Unknown CICP color matrix type").
_CICP_PRIM = {'bt709': 1, 'bt470m': 4, 'bt470bg': 5, 'smpte170m': 6, 'smpte240m': 7,
              'film': 8, 'bt2020': 9, 'smpte428': 10, 'smpte431': 11, 'smpte432': 12}
_CICP_TRC = {'bt709': 1, 'bt470m': 4, 'bt470bg': 5, 'smpte170m': 6, 'smpte240m': 7,
             'linear': 8, 'log100': 9, 'log316': 10, 'iec61966-2-4': 11, 'bt1361e': 12,
             'iec61966-2-1': 13, 'bt2020-10': 14, 'bt2020-12': 15, 'smpte2084': 16,
             'smpte428': 17, 'arib-std-b67': 18}
_CICP_MATRIX = {'gbr': 0, 'bt709': 1, 'fcc': 4, 'bt470bg': 5, 'smpte170m': 6,
                'smpte240m': 7, 'ycgco': 8, 'bt2020nc': 9, 'bt2020c': 10, 'smpte2085': 11,
                'chroma-derived-nc': 12, 'chroma-derived-c': 13, 'ictcp': 14}


def _colr_spec(meta):
    """MP4Box import option for the nclx colour box, in CICP codes."""
    return 'colr=nclx,%d,%d,%d,%s' % (
        _CICP_PRIM.get(meta.get('colorprim'), 1), _CICP_TRC.get(meta.get('transfer'), 1),
        _CICP_MATRIX.get(meta.get('colormatrix'), 1), 'on' if meta.get('range_full') else 'off')


# ---------------------------------------------------------------------------
# HDR policy (hardening pass)
# ---------------------------------------------------------------------------
# The bundled x265 is an 8-bit-ONLY build ("build info [...] 8bit"), so every
# re-encode lands in 8 bits no matter what the source was. Copying a PQ/HLG
# transfer characteristic onto an 8-bit stream produces a file that is wrong
# twice over: severe banding (PQ's code space assumes >=10 bits), and an Apple
# player that dutifully treats it as HDR and grades it as such. Neither is
# recoverable by the viewer.
#
# Policy: convert. Tone-map PQ/HLG down to bt709 SDR with ffmpeg before x265
# sees the frames, and signal bt709 honestly. Where the frames do not travel
# through ffmpeg (our own MV-HEVC/MVC decoders hand us raw planes), refuse with
# the reason spelled out rather than emit the broken file.
#
# The remux fast-path is untouched by all of this: it never decodes, so an HDR
# MV-HEVC source is copied bit-exact as always -- which is the correct
# handling and better than any conversion.
_HDR_TRANSFERS = {'smpte2084', 'arib-std-b67'}

# Canonical ffmpeg HDR->SDR chain: linearise, tone-map in float, land in
# bt709 limited-range 8-bit. Needs zscale (libzimg) + tonemap, which a
# minimal ffmpeg build may lack -- hence _ffmpeg_has_filters() below.
_TONEMAP_FILTER = (
    'zscale=transfer=linear:npl=100,'
    'format=gbrpf32le,'
    'zscale=primaries=bt709,'
    'tonemap=tonemap=hable:desat=0,'
    'zscale=transfer=bt709:matrix=bt709:range=limited,'
    'format=yuv420p'
)
_TONEMAP_FILTERS_REQUIRED = ('zscale', 'tonemap')
def _tonemap_filter(m):
    """_TONEMAP_FILTER for this source: when the export assumed the matrix /
    primaries of an HDR source that did not tag them (BT.2020, see
    sylc.export_sdr.untagged_hdr_bt2020), the pictures are tagged with them
    first -- zscale has no path from 'unknown' and refused such a file (its
    matrixin / primariesin options do not reach the later stages). Read
    before _sdr_colour_tokens() rewrites them."""
    if not m.get('colour_assumed'):
        return _TONEMAP_FILTER
    return ('setparams=color_primaries=%s:colorspace=%s,' % (m['colorprim'], m['colormatrix'])
            + _TONEMAP_FILTER)


_ffmpeg_filters_cache = {}


def _ffmpeg_has_filters(names):
    """True iff the selected FFmpeg exposes every filter in `names`. Cached:
    `ffmpeg -filters` costs ~100ms and the answer cannot change mid-session."""
    key = tuple(names)
    cached = _ffmpeg_filters_cache.get(key)
    if cached is not None:
        return cached
    try:
        out = subprocess.run([_ffmpeg_path(), '-hide_banner', '-filters'],
                             capture_output=True, text=True, timeout=20,
                             creationflags=_NO_WINDOW)
        have = out.stdout or ''
        # A filter line is "  T.. name  in->out  description"; matching the
        # name as a whitespace-delimited token avoids 'tonemap' matching
        # 'tonemap_opencl' (a hardware filter we cannot use here).
        tokens = {line.split()[1] for line in have.splitlines()
                  if len(line.split()) >= 2}
        ok = all(n in tokens for n in names)
    except Exception as e:
        logger.warning('[EXPORT] could not enumerate ffmpeg filters (%s) — '
                       'assuming the tone-mapping filters are unavailable', e)
        ok = False
    _ffmpeg_filters_cache[key] = ok
    return ok


_UNSET = object()          # "argument not given" where None is a real value


def _hdr_transfer(meta):
    """The source's HDR transfer token ('smpte2084'/'arib-std-b67'), or None
    for SDR. Reads the RAW ffprobe token, never the x265-mapped one (which
    collapses anything unrecognised to bt709 and would hide the problem)."""
    trc = (meta.get('src_transfer') or '').strip().lower()
    return trc if trc in _HDR_TRANSFERS else None


def _sdr_colour_tokens(meta):
    """Rewrite a meta dict's colour signalling to plain bt709 SDR — used once
    the frames have actually BEEN tone-mapped, so what we signal matches what
    we encoded."""
    meta['colorprim'] = 'bt709'
    meta['transfer'] = 'bt709'
    meta['colormatrix'] = 'bt709'
    meta['range_full'] = False
    return meta


# ---------------------------------------------------------------------------
# EX-2b: bounded ISO-BMFF box-tree probe (Tier-1 conformance verdict)
# ---------------------------------------------------------------------------
# Header-only box walk: NEVER reads a box's payload except the (small, KB-range)
# moov subtree we actually need to inspect. mdat/moof (which can be GB-sized on
# a real movie) are skipped by seeking straight to their end offset -- this is
# what makes the probe "bounded" regardless of source file size.
_VSE_SKIP = 78            # VisualSampleEntry: fixed fields after the 8B box header
_STSD_SKIP = 8             # stsd FullBox: version/flags(4) + entry_count(4)


def _iter_boxes(f, start, end):
    """Yield (fourcc, offset, size, header_len, box_end) for each top-level box
    in [start, end), reading only 8 (or 16, for a 64-bit size) header bytes per
    box -- payload is never read here."""
    off = start
    while off + 8 <= end:
        f.seek(off)
        hdr = f.read(8)
        if len(hdr) < 8:
            break
        size = struct.unpack('>I', hdr[:4])[0]
        typ = hdr[4:8].decode('latin1', 'replace')
        header = 8
        if size == 1:
            sz64 = f.read(8)
            if len(sz64) < 8:
                break
            size = struct.unpack('>Q', sz64)[0]
            header = 16
        elif size == 0:
            size = end - off
        box_end = off + size
        if size < header or box_end > end:
            break
        yield typ, off, size, header, box_end
        off = box_end


def _descend_boxes(f, start, end, path, chain=None):
    """Descend through a fixed path of fourccs (honouring the stsd/sample-entry
    header quirks), returning the (start, end) byte range of the LAST matched
    box's children, or None if any hop in `path` isn't found. When `chain` is
    a list, every matched box's (fourcc, offset, size, header_len, box_end)
    5-tuple is appended to it in descent order -- reused (not reimplemented)
    by vexu_injector.py (EX-3) to get the exact ancestor offsets it needs to
    patch/splice, on top of this same walker (DRY)."""
    cur_start, cur_end = start, end
    for want in path:
        found = None
        for typ, off, size, header, box_end in _iter_boxes(f, cur_start, cur_end):
            if typ == want:
                found = (typ, off, size, header, box_end)
                break
        if found is None:
            return None
        if chain is not None:
            chain.append(found)
        typ, off, size, header, box_end = found
        if want == 'stsd':
            cur_start = off + header + _STSD_SKIP
        elif want in ('hvc1', 'hev1'):
            cur_start = off + header + _VSE_SKIP
        else:
            cur_start = off + header
        cur_end = box_end
    return cur_start, cur_end


def probe_mv_hevc_container(path, *, strict_io=False):
    """Bounded box-tree probe: does `path`'s video sample entry already carry
    hvc1 + hvcC + lhvC (Tier-1 conformant, per EX-1's reference dump of
    docs\\hevc_4k24P_main_multiview_1.mp4: hvc1 -> hvcC + lhvC + vexu)?

    Returns {'conformant': bool, 'sample_entry': 'hvc1'|'hev1'|None,
             'has_hvcC': bool, 'has_lhvC': bool, 'has_vexu': bool,
             'moov_found': bool}. Never raises for a well-formed file; a
    missing/unreadable moov just yields conformant=False. With strict_io,
    filesystem errors propagate so the exporter can report them."""
    result = {'conformant': False, 'sample_entry': None, 'has_hvcC': False,
              'has_lhvC': False, 'has_vexu': False, 'moov_found': False}
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            fsize = f.tell()
            moov = None
            for typ, off, size, header, box_end in _iter_boxes(f, 0, fsize):
                if typ == 'moov':
                    moov = (off, size, header, box_end)
                    break
            if moov is None:
                return result
            _off, _size, header, box_end = moov
            result['moov_found'] = True
            moov_start, moov_end = _off + header, box_end
            for typ, off, size, header, box_end in _iter_boxes(f, moov_start, moov_end):
                if typ != 'trak':
                    continue
                stsd_region = _descend_boxes(f, off + header, box_end,
                                              ['mdia', 'minf', 'stbl', 'stsd'])
                if stsd_region is None:
                    continue
                s_start, s_end = stsd_region
                entry = None
                for etyp, eoff, esize, ehdr, eend in _iter_boxes(f, s_start, s_end):
                    if etyp in ('hvc1', 'hev1'):
                        entry = (etyp, eoff, esize, ehdr, eend)
                        break
                if entry is None:
                    continue
                etyp, eoff, esize, ehdr, eend = entry
                result['sample_entry'] = etyp
                child_start = eoff + ehdr + _VSE_SKIP
                for ctyp, coff, csize, chdr, cend in _iter_boxes(f, child_start, eend):
                    if ctyp == 'hvcC':
                        result['has_hvcC'] = True
                    elif ctyp == 'lhvC':
                        result['has_lhvC'] = True
                    elif ctyp == 'vexu':
                        result['has_vexu'] = True
                break     # first video sample entry found is enough
    except OSError:
        if strict_io:
            raise
        return result
    result['conformant'] = (result['sample_entry'] == 'hvc1'
                             and result['has_hvcC'] and result['has_lhvC'])
    return result


# ---------------------------------------------------------------------------
# EX-2b: Annex-B NAL scanning (layer-NAL survival check for Tier 2)
# ---------------------------------------------------------------------------
def _iter_annexb_nals(data):
    """Yield (nal_type, layer_id, nal_bytes) for every NAL unit in an Annex-B
    byte string. Uses 3-byte start-code scanning: a 4-byte start code
    `00 00 00 01` always contains the 3-byte pattern `00 00 01` as its suffix,
    so searching for the 3-byte pattern alone finds every NAL boundary (2- and
    4-byte-prefixed alike) with a single `bytes.find` loop.
    `nal_bytes` is the 2-byte NAL header + RBSP (start code stripped).
    HEVC NAL header (7.3.1.2): byte0 = forbidden(1)+type(6)+layer_id_hi(1);
    byte1 = layer_id_lo(5)+temporal_id_plus1(3) ->
    layer_id = ((byte0 & 0x01) << 5) | (byte1 >> 3)."""
    starts = []
    j = 0
    while True:
        j = data.find(b'\x00\x00\x01', j)
        if j < 0:
            break
        starts.append(j)
        j += 3
    n = len(starts)
    for i, s in enumerate(starts):
        nal_start = s + 3
        nal_end = starts[i + 1] if i + 1 < n else len(data)
        if nal_end - nal_start < 2:
            continue
        chunk = data[nal_start:nal_end]
        b0, b1 = chunk[0], chunk[1]
        nal_type = (b0 >> 1) & 0x3F
        layer_id = ((b0 & 0x01) << 5) | (b1 >> 3)
        yield nal_type, layer_id, chunk


def _count_layer_nals(hevc_path, max_bytes=256 * 1024 * 1024):
    """Parse an Annex-B HEVC ES and count VCL NALs (nal_unit_type <= 31) whose
    nuh_layer_id > 0 (dependent-view slices). Bounded to `max_bytes` (default
    256 MiB -- easily thousands of frames, plenty for a statistical survival
    verdict without loading a multi-GB ES fully into memory). Returns
    (vcl_total, vcl_layer_gt0)."""
    with open(hevc_path, 'rb') as f:
        data = f.read(max_bytes)
    vcl_total = vcl_layer1 = 0
    for nal_type, layer_id, _chunk in _iter_annexb_nals(data):
        if nal_type <= 31:
            vcl_total += 1
            if layer_id > 0:
                vcl_layer1 += 1
    return vcl_total, vcl_layer1


# ---------------------------------------------------------------------------
# 10-bit -> 8-bit ordered dither (MVHEVCAdapter; ffmpeg does its own for packed)
# ---------------------------------------------------------------------------
_BAYER2 = np.array([[0, 2], [3, 1]], dtype=np.uint16)


def _down10to8(p):
    """yuv420p10le plane (uint16, 0..1023) -> 8-bit with a light 2x2 ordered
    dither (spec §3: '>>2 + dither ordonne leger'). Any shape."""
    if p.dtype == np.uint8:
        return np.ascontiguousarray(p)
    h, w = p.shape
    dith = np.tile(_BAYER2, ((h + 1) // 2, (w + 1) // 2))[:h, :w]
    return np.clip((p.astype(np.uint16) + dith) >> 2, 0, 255).astype(np.uint8)


def _as_u8(p):
    return p if p.dtype == np.uint8 else _down10to8(p)


def _pack_i420(yl, ul, vl, yr, ur, vr, swap=False):
    """hstack a left+right I420 view pair into one packed-SBS 8-bit frame's bytes
    (Y row-plane || then U || then V, all left|right hstacked)."""
    for name, a, b in (('Y', yl, yr), ('U', ul, ur), ('V', vl, vr)):
        if a.shape != b.shape:
            # np.hstack would still succeed on mismatched WIDTHS and silently
            # emit a frame of the wrong size; name the real problem instead.
            raise ValueError(f'left/right {name} plane shape mismatch: '
                             f'{a.shape} vs {b.shape} (decoder view pair is inconsistent)')
    if swap:
        yl, ul, vl, yr, ur, vr = yr, ur, vr, yl, ul, vl
    Y = np.hstack([_as_u8(yl), _as_u8(yr)])
    U = np.hstack([_as_u8(ul), _as_u8(ur)])
    V = np.hstack([_as_u8(vl), _as_u8(vr)])
    return Y.tobytes() + U.tobytes() + V.tobytes()


def _as_u10(p):
    return p.astype('<u2') if p.dtype != np.uint8 else p.astype('<u2') << 2


def _pack_i420_10(yl, ul, vl, yr, ur, vr, swap=False):
    """Same canvas as _pack_i420, in 10 bits (yuv420p10le: little-endian,
    values 0..1023): what the NVENC two-view tool reads (HDR export)."""
    for name, a, b in (('Y', yl, yr), ('U', ul, ur), ('V', vl, vr)):
        if a.shape != b.shape:
            raise ValueError(f'left/right {name} plane shape mismatch: '
                             f'{a.shape} vs {b.shape} (decoder view pair is inconsistent)')
    if swap:
        yl, ul, vl, yr, ur, vr = yr, ur, vr, yl, ul, vl
    return b''.join(np.hstack([_as_u10(a), _as_u10(b)]).tobytes()
                    for a, b in ((yl, yr), (ul, ur), (vl, vr)))


def _split_packed(data, width, height, packing, depth=10):
    """One packed I420 picture (`depth` bits, little-endian above 8) -> the
    planes of its two views (yl, ul, vl, yr, ur, vr): the first view is the
    left half (SBS) or the top half (TAB). Views into `data`, nothing copied.
    HDR export lot 2: a packed HDR source is split, then laid side by side
    in 10 bits (NVENC) or converted view by view (SDR)."""
    dt = np.dtype('<u2') if depth > 8 else np.dtype(np.uint8)
    expected = width * height * 3 // 2 * dt.itemsize
    if len(data) != expected:
        raise ValueError(f'packed frame size {len(data)} != {expected}')
    if packing not in ('sbs', 'tab'):
        raise ValueError(f'unsupported packed layout: {packing!r}')
    a = np.frombuffer(data, dtype=dt)
    y_size, c_w, c_h = width * height, width // 2, height // 2
    planes = (a[:y_size].reshape(height, width),
              a[y_size:y_size + c_w * c_h].reshape(c_h, c_w),
              a[y_size + c_w * c_h:].reshape(c_h, c_w))
    if packing == 'sbs':
        first = [p[:, :p.shape[1] // 2] for p in planes]
        second = [p[:, p.shape[1] // 2:] for p in planes]
    else:
        first = [p[:p.shape[0] // 2] for p in planes]
        second = [p[p.shape[0] // 2:] for p in planes]
    return (*first, *second)


def _swap_packed_i420(data, canvas_w, canvas_h, packing):
    """Swap the two eye regions of one packed 8-bit I420 frame.

    This is deliberately performed before x265 instead of relying on container
    metadata: MV-HEVC layer/view 0 must receive the actual left eye.
    """
    expected = canvas_w * canvas_h * 3 // 2
    if len(data) != expected:
        raise ValueError(f'packed I420 frame size {len(data)} != {expected}')
    if canvas_w % 2 or canvas_h % 2:
        raise ValueError(f'I420 canvas must be even-sized, got {canvas_w}x{canvas_h}')
    if packing not in ('sbs', 'tab'):
        raise ValueError(f'unsupported packed layout for eye swap: {packing!r}')
    # The eye boundary must fall on a CHROMA sample boundary, not just a luma
    # one. In 4:2:0 the chroma plane is half-size on the packed axis, so an
    # even canvas is not enough: with e.g. canvas_w=2*per_w and per_w odd, the
    # chroma plane is per_w wide (odd) and `//2` truncates -- the swap would
    # shear the colour planes by one sample against the luma. Requiring the
    # packed axis to be a multiple of 4 makes the per-view chroma width/height
    # an exact integer.
    axis, size = (('width', canvas_w) if packing == 'sbs' else ('height', canvas_h))
    if size % 4:
        raise ValueError(
            f'packed {packing.upper()} {axis} {size} is not a multiple of 4: the eye '
            f'boundary would not land on a 4:2:0 chroma sample boundary, so the two '
            f'views cannot be swapped losslessly (per-view {axis} must be even)')

    src = np.frombuffer(data, dtype=np.uint8)
    y_size = canvas_w * canvas_h
    c_w, c_h = canvas_w // 2, canvas_h // 2
    c_size = c_w * c_h
    planes = (
        src[:y_size].reshape(canvas_h, canvas_w),
        src[y_size:y_size + c_size].reshape(c_h, c_w),
        src[y_size + c_size:y_size + 2 * c_size].reshape(c_h, c_w),
    )
    out = []
    for plane in planes:
        if packing == 'sbs':
            split = plane.shape[1] // 2
            swapped = np.hstack((plane[:, split:], plane[:, :split]))
        else:
            split = plane.shape[0] // 2
            swapped = np.vstack((plane[split:, :], plane[:split, :]))
        out.append(np.ascontiguousarray(swapped).tobytes())
    return b''.join(out)


# ===========================================================================
# Source adapters — each yields packed 8-bit yuv420p frames + metadata.
# Contract: metadata() (cheap, ffprobe) -> open() (acquire decode resources) ->
# frames() (generator of `frame_bytes`-sized bytes) -> close() (release).
# ===========================================================================
class _BaseAdapter:
    # True only for adapters whose frames travel through the ffmpeg CLI, where
    # an HDR->SDR tone-map filter can be inserted (see _apply_hdr_policy).
    supports_tonemap = False
    # True only for adapters that can produce a RANGE of the film (see
    # sylc.export_range). The exporter refuses a range to the others rather
    # than let them export the whole film in its place.
    supports_range = False

    def __init__(self, desc, opts):
        self.desc = desc
        self.opts = opts
        # The range asked for, or None for the whole film. With None nothing
        # below differs from what it was before ranges existed.
        self.range = ExportRange.from_opts(opts)
        # A disc played through a playlist (lot 4): its segments, read one
        # after the other on the global timeline. None for any single file.
        from sylc.export_playlist import segments_of
        self._segments = (segments_of(desc) if (desc or {}).get('kind') in ('synth3d', 'mvc')
                          else None)
        # Timeline seconds of the first / last picture produced inside the
        # range; filled by frames() on a range.
        self.range_first_pts_s = None
        self.range_last_pts_s = None
        # Where the decode of a range started, for the adapters that decode by
        # themselves: (timeline seconds, kind of start point). Read by
        # tools_dev/export_range_check.py, which proves each kind apart.
        self.range_start_point = None
        # Set by an adapter when its decode ended ABNORMALLY. frames() is a
        # generator, so it cannot raise a meaningful error at the point of
        # failure without fighting GeneratorExit during a cancel/slice teardown;
        # the exporter reads this after the encode loop instead. Without it a
        # decoder that died mid-file just looked like a short source, and the
        # export "succeeded" with a truncated movie.
        self.error = None
        self.path = desc['path']
        self.eye_order = normalise_eye_order(desc.get('eye_order'))
        self._swap_views = effective_view_swap(
            self.eye_order, desc.get('swap_eyes'), opts.get('swap_eyes'))
        if self.eye_order == UNKNOWN:
            logger.warning(
                '[EXPORT] source eye order is unknown; legacy API fallback assumes '
                'the first/base view is left (UI exports require an explicit choice)')
        self._cancel = threading.Event()
        self._procs = []            # child Popen handles for cancel()
        self._meta = None

    def _probe_metadata(self):
        """Probe media facts and apply trusted caller hints only as fallbacks."""
        m = probe_metadata(self.path)
        if not m.get('duration_s'):
            try:
                hint = float(self.desc.get('duration_s') or 0.0)
            except (TypeError, ValueError):
                hint = 0.0
            if hint > 0.0:
                m['duration_s'] = hint
                m['duration_source'] = 'source descriptor'
        if getattr(self, '_segments', None):
            from sylc.export_playlist import total_s
            self._check_playlist_clips(m)
            m['duration_s'] = total_s(self._segments)
            m['duration_source'] = 'playlist'
            m['nb_frames'] = None            # the first clip's count says nothing
        if not m.get('nb_frames'):
            try:
                hint_frames = int(self.desc.get('total_frames') or 0)
            except (TypeError, ValueError):
                hint_frames = 0
            if hint_frames > 0:
                m['nb_frames'] = hint_frames
                m['frame_count_source'] = 'source descriptor'
        if self.range is not None:
            # A range is two picture timestamps counted from the first picture
            # of the video stream; ffmpeg counts `-ss` from the container's
            # start. Both origins are needed, and only then.
            origin = probe_time_origin(self.path, _ffprobe_path(), _NO_WINDOW,
                                       video_stream=int(m.get('video_stream') or 0))
            m['format_start_s'] = origin.format_start_s
            m['video_start_s'] = origin.video_start_s
        return m

    def _shown_geometry(self, m):
        """The 2D->3D adapter reads pictures at the size ffmpeg hands them
        over: it turns a picture that carries a rotation of 90 or 270 degrees (a portrait phone video, stored 1920x1080, shown
        1080x1920). Read at the stored size, every picture was cut with the
        wrong geometry -- same byte count, no error, a scrambled export."""
        if int(m.get('rotation') or 0) % 180:
            m['width'], m['height'] = m['height'], m['width']
            logger.info('[EXPORT] source rotated %d degrees: pictures read at %dx%d',
                        m['rotation'], m['width'], m['height'])
        return m

    # ---- a range of the source, for the adapters fed by the ffmpeg CLI ----
    def _check_playlist_clips(self, m):
        """One picture size and one frame rate for the whole playlist, said
        before a single picture is encoded (final review, lot 4)."""
        streams = {self.path: m.get('video_stream', 0)}
        m['playlist_video_streams'] = streams
        for i, s in enumerate(self._segments):
            path = s.get('path')
            if not path or path in streams:
                continue
            pm = probe_metadata(path)
            streams[path] = pm.get('video_stream', 0)
            name = os.path.basename(path)
            if (pm.get('width'), pm.get('height')) != (m.get('width'), m.get('height')):
                raise RuntimeError(
                    f'segment {i + 1} ({name}) is {pm.get("width")}x{pm.get("height")}, '
                    f'the first clip {m.get("width")}x{m.get("height")}: a playlist export '
                    f'keeps one picture size')
            if abs(float(pm.get('fps_float') or 0) - float(m.get('fps_float') or 0)) > 1e-3:
                raise RuntimeError(
                    f'segment {i + 1} ({name}) runs at {pm.get("fps_float")} pictures/s, the '
                    f'first clip at {m.get("fps_float")}: a playlist export keeps one frame rate')

    def _range_reader(self, frame_bytes, preroll_s=0.0, pix_fmt='yuv420p', autorotate=True):
        m = self.metadata()
        return TimedFrameReader(
            pix_fmt=pix_fmt, autorotate=autorotate,
            ffmpeg=_ffmpeg_path(), path=self.path, frame_bytes=frame_bytes,
            video_stream=m.get('video_stream', 0),
            origin=TimeOrigin(m['format_start_s'], m['video_start_s']),
            frame_s=1.0 / float(m['fps_float']), rng=self.range,
            preroll_s=preroll_s,
            vf_prefix=(m.get('tonemap_filter') or _TONEMAP_FILTER) if m.get('tonemap') else '',
            seek=seek_enabled(),
            passthrough_args=ffmpeg_passthrough_args(_ffmpeg_path()),
            creationflags=_NO_WINDOW, cancel=self._cancel,
            on_proc=self._procs.append)

    def _range_done(self, reader):
        """Carry a finished range read's verdict over to the adapter."""
        self.range_first_pts_s = reader.first_pts_s
        self.range_last_pts_s = reader.last_pts_s
        if reader.error and not self._cancel.is_set():
            self.error = reader.error
        logger.info('[EXPORT] range read: first=%s last=%s attempts=%s error=%s',
                    reader.first_pts_s, reader.last_pts_s, reader.attempts,
                    reader.error)

    def _gate_done(self, gate, attempts):
        """Same, for the adapters that decode by themselves and ask a
        RangeGate what to do with each picture."""
        self.range_first_pts_s = gate.first_pts_s
        self.range_last_pts_s = gate.last_pts_s
        if gate.error and not self.error and not self._cancel.is_set():
            self.error = gate.error
        logger.info('[EXPORT] range read: first=%s last=%s attempts=%s error=%s',
                    gate.first_pts_s, gate.last_pts_s, attempts, self.error)

    def _no_seek_reason(self, source_kind, container):
        """Why this range will be read without seeking, or None when it may seek."""
        if not seek_enabled():
            return 'seek disabled'
        if not seek_allowed(source_kind, container):
            return f"container '{container}' has no seek proof"
        return None

    # subclasses fill self._meta with the packed-canvas facts
    def metadata(self):
        raise NotImplementedError

    def open(self):
        pass

    def frames(self):
        raise NotImplementedError

    def close(self):
        for p in list(self._procs):
            _kill(p)
        self._procs.clear()
        sdr, self._sdr = getattr(self, '_sdr', None), None
        if sdr is not None:
            sdr.close()

    # ---- the picture of an HDR source (HDR export, lots 1 and 2) ----
    hdr_pictures = False        # True: HDR or SDR on request (MV-HEVC lot 1, packed lot 2)
    _pack_mode = None           # None: 8-bit as always; 'hdr10': 10-bit canvas; 'sdr_gpu'
    _sdr = None                 # SdrConverter, created on the export thread when first used

    def _pack(self, yl, ul, vl, yr, ur, vr):
        """One view pair -> the canvas the encoder reads, per the picture chosen."""
        if self._pack_mode == 'hdr10':
            return _pack_i420_10(yl, ul, vl, yr, ur, vr, swap=self._swap_views)
        if self._pack_mode == 'sdr_gpu':
            m = self._meta
            if self._sdr is None:
                from sylc.export_sdr import SdrConverter
                self._sdr = SdrConverter(m['per_view_w'], m['per_view_h'],
                                         matrix_sel=m.get('sdr_matrix_sel', 2),
                                         peak_nits=m.get('sdr_peak_nits'))
            kind = m.get('src_hdr_kind') or 'pq'
            left = self._sdr.convert(_as_u10(yl), _as_u10(ul), _as_u10(vl), kind)
            right = self._sdr.convert(_as_u10(yr), _as_u10(ur), _as_u10(vr), kind)
            return _pack_i420(*left, *right, swap=self._swap_views)
        return _pack_i420(yl, ul, vl, yr, ur, vr, swap=self._swap_views)

    def cancel(self):
        self._cancel.set()
        for p in list(self._procs):
            _kill(p)

    # ---- HDR verdict (see the "HDR policy" section) ----
    def _apply_hdr_policy(self, m):
        """Decide what to do about an HDR (PQ/HLG) source and record it in `m`.

        Returns True when the caller must tone-map the frames; raises with the
        reason when this adapter cannot. Never returns silently for an HDR
        source: the one outcome ruled out is emitting 8-bit PQ/HLG."""
        hdr = _hdr_transfer(m)
        m['hdr_transfer'] = hdr
        m['tonemap'] = False
        m['hdr_encode'] = m['sdr_convert'] = None
        self._pack_mode = None
        if not hdr:
            return False
        label = 'PQ (HDR10)' if hdr == 'smpte2084' else 'HLG'
        if dv_without_base(m):
            raise RuntimeError(tr(
                'This Dolby Vision source has no HDR10 or HLG base layer to re-encode: '
                'it can be exported by direct copy only.'))
        picture = self.opts.get('picture')
        if self.hdr_pictures:
            # HDR through NVENC, SDR through the screen's conversion; when
            # nothing was asked, the adapter's default (_default_picture).
            return self._picture_choice(m, picture or self._default_picture(label), label)
        if picture == 'hdr' and self.supports_tonemap:
            raise RuntimeError(tr(
                '{label} HDR source: keeping HDR when re-encoding this kind of source '
                'is not available yet. Choose SDR.', label=label))
        if not self.supports_tonemap and self.range is not None:
            # The text below would lie here: a range is a third way in.
            raise RuntimeError(tr(
                '{label} HDR source: a range of it cannot be re-encoded. This '
                'source is decoded by our own decoder, which has no tone-mapping '
                'stage, and the bundled x265 is an 8-bit build. Export the range '
                'by direct copy (its bounds on cut points of the file), or the '
                'whole film (copied untouched).', label=label))
        if not self.supports_tonemap:
            raise RuntimeError(
                f'{label} HDR source cannot be re-encoded: the bundled x265 is an '
                f'8-bit build, and this source is decoded by our own decoder, which '
                f'has no tone-mapping stage. Exporting it would produce an 8-bit file '
                f'still flagged as HDR (severe banding, wrong grading on Apple '
                f'devices). A native MV-HEVC HDR source is copied untouched by the '
                f'no-re-encode path — only a forced re-encode or an eye-order swap '
                f'reaches here.')
        return self._tonemap_to_sdr(m, label, hdr)

    def _tonemap_to_sdr(self, m, label, hdr):
        """The ffmpeg chain (Hable): 2D->3D's SDR, and a packed source's
        SDR when the screen's conversion is turned off (SYLC_EXPORT_SDR_GPU=0)."""
        if not _ffmpeg_has_filters(_TONEMAP_FILTERS_REQUIRED):
            raise RuntimeError(
                f'{label} HDR source needs tone-mapping to SDR (the bundled x265 is '
                f'an 8-bit build), but this ffmpeg build lacks the required filters '
                f'({", ".join(_TONEMAP_FILTERS_REQUIRED)}; zscale needs libzimg). '
                f'Install a full ffmpeg build, or export this title from an SDR source.')
        m['tonemap_filter'] = _tonemap_filter(m)
        logger.warning('[EXPORT] %s HDR source -> tone-mapping to bt709 SDR before x265 '
                       '(8-bit encoder); output is signalled bt709, not %s', label, hdr)
        _sdr_colour_tokens(m)
        m['tonemap'] = True
        return True

    _HDR_ELSE = tr('Choose SDR, or Direct copy.')     # what else keeps the film (refusals)

    def _default_picture(self, label):
        """The picture of an HDR source when none was asked: HDR (an MV-HEVC
        film is copied as it is)."""
        return 'hdr'

    def _picture_choice(self, m, picture, label):
        m['src_hdr_kind'] = hdr_kind(m)
        # the source's matrix as the display shader names it (before an SDR
        # export rewrites the tokens): the 2D->3D depth prep reads it (lot 3)
        from sylc.export_sdr import matrix_sel_for
        m['src_matrix_sel'] = matrix_sel_for(m.get('colormatrix'))
        if picture == 'sdr':
            from sylc.export_sdr import GPU_ENV, gpu_allowed
            if not gpu_allowed():
                if self.supports_tonemap:
                    logger.info('[EXPORT] %s=0: SDR by the ffmpeg chain', GPU_ENV)
                    return self._tonemap_to_sdr(m, label, m['hdr_transfer'])
                raise RuntimeError(tr('{label} HDR source: the conversion to SDR is turned '
                                      'off ({setting}=0)', label=label, setting=GPU_ENV))
            m['sdr_matrix_sel'] = m['src_matrix_sel']
            m['sdr_peak_nits'] = sdr_peak_of(m)
            logger.info('[EXPORT] %s HDR source -> SDR by the screen conversion, then x265', label)
            _sdr_colour_tokens(m)
            m['sdr_convert'] = 'gpu'
            self._pack_mode = 'sdr_gpu'
            return False
        from sylc import nvenc_mvhevc as nv
        if not nv.allowed():
            raise RuntimeError(tr('{label} HDR source: re-encoding in HDR is turned off '
                                  '({setting}=0).', label=label, setting=nv.ENV)
                               + ' ' + self._HDR_ELSE)
        ok, why = nv.available()
        if not ok:
            raise RuntimeError(tr(
                '{label} HDR source: keeping HDR when re-encoding needs an NVIDIA GPU that '
                'encodes two-view HEVC in 10 bits ({why}).', label=label, why=why)
                + ' ' + self._HDR_ELSE)
        logger.info('[EXPORT] %s HDR source -> HDR by NVENC (10 bits, two views)', label)
        m['hdr_encode'] = 'nvenc'
        self._pack_mode = 'hdr10'
        return False

    # ---- shared per-view/canvas geometry from base ffprobe facts ----
    def _finalise_meta(self, m, per_view_w, per_view_h, fmt):
        canvas_w = per_view_w * (2 if fmt == 1 else 1)
        canvas_h = per_view_h * (2 if fmt == 2 else 1)
        # Geometry gate. x265 encodes each VIEW at per_view_w x per_view_h in
        # 4:2:0, so an odd per-view dimension has no valid chroma plane; and
        # on the packed path an odd canvas would make our fixed-size raw frame
        # reads drift against what ffmpeg actually emits, quietly shredding the
        # whole export. Both are caught here, before a single frame is decoded.
        if per_view_w <= 0 or per_view_h <= 0:
            raise RuntimeError(
                f'unusable source geometry: per-view size {per_view_w}x{per_view_h} '
                f'(source reported {m.get("width")}x{m.get("height")})')
        if per_view_w % 2 or per_view_h % 2:
            raise RuntimeError(
                f'per-view size {per_view_w}x{per_view_h} has an odd dimension: 4:2:0 '
                f'chroma has no integer size for it, so neither x265 nor the eye-swap '
                f'can represent this frame exactly (source '
                f'{m.get("width")}x{m.get("height")}, packing format={fmt})')
        m.update({
            'per_view_w': per_view_w, 'per_view_h': per_view_h,
            'canvas_w': canvas_w, 'canvas_h': canvas_h,
            'frame_bytes': canvas_w * canvas_h * 3 // 2,
            'format': fmt,
            'source_eye_order': self.eye_order,
            'views_swapped': self._swap_views,
        })
        return m


def source_peak_of(m):
    """The peak light the SDR conversion of this source compresses from
    (sylc.export_sdr.source_peak_nits: mastering peak / MaxCLL / 1000), read
    from probe_metadata's facts (mastering in x265 units, the first picture's
    SEI when the stream says nothing). Playback asks the same (review
    2026-12-09: screen and export compress from one peak)."""
    from sylc.export_sdr import source_peak_nits
    mastering = (m.get('mastering') or {}).get('max_luma')
    return source_peak_nits(mastering / 10000.0 if mastering else None, m.get('max_cll'),
                            m.get('src_transfer'))


def sdr_peak_of(m):
    """source_peak_of, or 0 (the former curve) under SYLC_SDR_CURVE=0."""
    from sylc.export_sdr import CURVE_ENV
    return 0.0 if os.environ.get(CURVE_ENV, '1') == '0' else source_peak_of(m)


def _default_reencoded_picture(label):
    """No picture asked for an HDR source with no copy (side by side /
    top-bottom, 2D->3D) -- the menu did not know the source was HDR, or an
    API caller: as the range bar opens, HDR when this machine re-encodes it in
    HDR, else SDR, said in the log, never silently."""
    from sylc import nvenc_mvhevc as nv
    if nv.allowed():
        ok, why = nv.available()
        if ok:
            return 'hdr'
    else:
        why = f're-encoding in HDR is turned off ({nv.ENV}=0)'
    logger.warning('[EXPORT] %s HDR source, no picture asked: SDR (%s)', label, why)
    return 'sdr'


class PackedAdapter(_BaseAdapter):
    """F-SBS / F-TAB (HEVC or H.264). ffmpeg CLI decodes to rawvideo on a pipe —
    out-of-process, fast, and packed sources need no pairing logic. F-TAB is fed
    to x265 as native top-bottom (format=2, no re-pack).

    An HDR source (HDR export, lot 2) is decoded in 10 bits, split into its
    two views and laid side by side, whatever its packing: in 10 bits for the
    NVENC tool (HDR), or converted view by view by the screen's function for
    x265 (SDR). The ffmpeg tone-mapping chain stays for SYLC_EXPORT_SDR_GPU=0."""

    supports_tonemap = True
    supports_range = True
    hdr_pictures = True
    _HDR_ELSE = tr('Choose SDR.')

    def _default_picture(self, label):
        return _default_reencoded_picture(label)

    def metadata(self):
        if self._meta:
            return self._meta
        # A rotated packed file is read as stored, as the player shows it and
        # detects its packing (turned, each half would hold half of both eyes):
        # ffmpeg is told not to turn it (_noautorotate).
        m = self._probe_metadata()
        packing = self.desc.get('packing')
        if packing not in ('sbs', 'tab'):
            # auto-detect from the packed aspect / filename (hevc_stereo_detect)
            packing = _detect_packing(self.path, m)
        self._packing = packing
        if packing == 'tab':
            per_w, per_h, fmt = m['width'], m['height'] // 2, 2
        else:
            per_w, per_h, fmt = m['width'] // 2, m['height'], 1
        self._apply_hdr_policy(m)
        # An HDR source kept in HDR or converted by the screen's function is
        # split into views and handed over side by side (format 1).
        views = self._pack_mode is not None
        m = self._finalise_meta(m, per_w, per_h, 1 if views else fmt)
        # The frame we derived is what we will read from the pipe in
        # FIXED-SIZE blocks; ffmpeg emits the source's real geometry. If a
        # rounding-down (odd source dimension) made them disagree, every read
        # after the first would be offset by the difference and the export
        # would be shredded pixel soup that still muxes and still plays. The
        # per-view parity gate in _finalise_meta already rejects that, so this
        # is the belt to its braces — and it names the actual mismatch.
        src_w = per_w * (1 if packing == 'tab' else 2)
        src_h = per_h * (2 if packing == 'tab' else 1)
        if (src_w, src_h) != (m['width'], m['height']):
            raise RuntimeError(
                f'packed canvas {src_w}x{src_h} does not match the '
                f'source frame {m["width"]}x{m["height"]} for {packing.upper()} '
                f'packing — raw frame reads would desynchronise')
        if views:
            m['src_pix_fmt'] = 'yuv420p10le'
            m['src_frame_bytes'] = src_w * src_h * 3       # I420, two bytes a sample
        else:
            m['src_pix_fmt'] = 'yuv420p'
            m['src_frame_bytes'] = m['frame_bytes']
        self._meta = m
        return self._meta

    def _packed_frame(self, data, m):
        """One decoded picture -> the canvas the encoder reads."""
        if self._pack_mode is not None:
            return self._pack(*_split_packed(data, m['width'], m['height'], self._packing))
        if self._swap_views:
            data = _swap_packed_i420(data, m['canvas_w'], m['canvas_h'], self._packing)
        return data

    def _range_frames(self):
        """The pictures of self.range, each known by its timestamp, laid on
        the constant-rate grid the encoder is fed."""
        m = self.metadata()
        reader = self._range_reader(m['src_frame_bytes'], pix_fmt=m['src_pix_fmt'],
                                    autorotate=not m.get('rotation'))
        timed = reader.frames()
        try:
            for data in cfr_slots(timed, 1.0 / float(m['fps_float'])):
                yield self._packed_frame(data, m)
        finally:
            timed.close()
            self._range_done(reader)

    def frames(self):
        if self.range is not None:
            yield from self._range_frames()
            return
        m = self.metadata()
        fb = m['src_frame_bytes']
        max_frames = self.opts.get('max_frames')
        cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin',
               *(('-noautorotate',) if m.get('rotation') else ()), '-i', self.path,
               '-map', f"0:v:{m.get('video_stream', 0)}"]
        if max_frames:
            cmd += ['-frames:v', str(int(max_frames))]  # OUTPUT option — must follow -i
        if m.get('tonemap'):
            cmd += ['-vf', m.get('tonemap_filter') or _TONEMAP_FILTER]
        cmd += ['-f', 'rawvideo', '-pix_fmt', m['src_pix_fmt'], '-']
        logger.info('[EXPORT] packed decode: %s', ' '.join(cmd))
        # stderr is CAPTURED, not discarded: it used to go to DEVNULL and the
        # return code was never checked, so an ffmpeg that died 30% into a
        # damaged/unreadable source just looked like a short file — the export
        # then "succeeded", silently truncated. Drained on a thread so a full
        # stderr pipe can never deadlock the decode.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, bufsize=0,
                                creationflags=_NO_WINDOW)
        self._procs.append(proc)
        err_tail = collections.deque(maxlen=32)
        drain = threading.Thread(target=_drain_stream, args=(proc.stderr, err_tail),
                                 daemon=True)
        drain.start()
        reached_eof = False
        torn_bytes = 0
        try:
            while not self._cancel.is_set():
                data = _read_exact(proc.stdout, fb)
                if len(data) < fb:
                    reached_eof = True
                    torn_bytes = len(data)
                    break
                yield self._packed_frame(data, m)
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            if reached_eof and not self._cancel.is_set():
                # The pipe ended on its own: ffmpeg's verdict is now meaningful.
                rc = _wait_quiet(proc, 20)
                drain.join(timeout=2)
                tail = b''.join(err_tail).decode('utf-8', 'replace').strip()[-400:]
                if rc not in (0, None):
                    self.error = (f'ffmpeg decode of the source failed (rc={rc})'
                                  + (f': {tail}' if tail else ''))
                elif torn_bytes:
                    self.error = (f'source decode ended mid-frame ({torn_bytes} of '
                                  f'{fb} bytes) — the stream is truncated or corrupt'
                                  + (f': {tail}' if tail else ''))
                elif tail:
                    logger.warning('[EXPORT] ffmpeg decode reported: %s', tail)
            _kill(proc)


def mvhevc_container(path, format_name=None):
    """Name of the container of an MV-HEVC file, as sylc.export_range.SEEK_PROVEN
    lists them: one name per demuxer. `format_name` is what the probe says
    libavformat opened it as; the file's extension only stands in for it
    where there was no probe (a file can be named anything)."""
    names = [n for n in str(format_name or '').lower().split(',') if n]
    if names:
        if 'mov' in names or 'mp4' in names:
            return 'isobmff'
        if 'matroska' in names:
            return 'matroska'
        return names[0]
    ext = os.path.splitext(str(path))[1].lower().lstrip('.')
    if ext in ('mov', 'mp4', 'm4v'):
        return 'isobmff'
    if ext in ('mkv', 'mk3d'):
        return 'matroska'
    return ext or 'unknown'


class MVHEVCAdapter(_BaseAdapter):
    """Native MV-HEVC: OUR LavfHevcSource.read_view_pair (SW) -> hstack(L,R)."""

    supports_range = True
    hdr_pictures = True

    def __init__(self, desc, opts):
        super().__init__(desc, opts)
        self._src = None

    def metadata(self):
        if self._meta:
            return self._meta
        m = self._probe_metadata()
        # MV-HEVC stores each view natively: ffprobe dims ARE the per-view dims.
        self._apply_hdr_policy(m)
        self._meta = self._finalise_meta(m, m['width'], m['height'], 1)
        return self._meta

    def _open_source(self):
        """A fresh reader on the file, at its first picture."""
        from sylc.lavf_hevc_source import LavfHevcSource
        if self._src is not None:
            try:
                self._src.close()
            except Exception:
                pass
        self._src = LavfHevcSource()
        mi = self._src.open(self.path, allow_hw=False)
        if mi is None or not mi.multiview:
            raise RuntimeError(f'LavfHevcSource open/multiview failed: {mi}')
        return mi

    def open(self):
        mi = self._open_source()
        # Prefer the decoder's own colour verdict when ffprobe said 'unknown'.
        m = self.metadata()
        if mi.color_space:
            cand = _map_matrix(mi.color_space)
            if cand != 'bt709' or m['colormatrix'] == 'bt709':
                m['colormatrix'] = cand
                # the decoder names a colour SPACE ('bt2020nc'); its primaries
                # are 'bt2020' (the x265 table has no 'bt2020nc' primaries and
                # turned it into bt709)
                m['colorprim'] = _SPACE_PRIMARIES.get(str(mi.color_space).lower(),
                                                      _map_prim(mi.color_space))
        if mi.color_trc:
            # The decoder outranks ffprobe on transfer, so the HDR verdict has
            # to be re-taken here: ffprobe reporting 'unknown' on an HLG source
            # would otherwise have let metadata()'s check pass, and this line
            # would then have quietly restored the PQ/HLG signalling onto an
            # 8-bit encode.
            m['src_transfer'] = str(mi.color_trc).strip().lower()
            m['transfer'] = _map_trc(mi.color_trc)
            self._apply_hdr_policy(m)
        # Geometry from the DECODER, not ffprobe: the raw planes we are about
        # to hstack are sized by the decoder, and a disagreement (container
        # crop metadata vs. coded size) would surface as an unexplained
        # 'adapter frame size != expected' abort at the first frame.
        dw = int(getattr(mi, 'width', 0) or 0)
        dh = int(getattr(mi, 'height', 0) or 0)
        if dw > 0 and dh > 0 and (dw, dh) != (m['per_view_w'], m['per_view_h']):
            logger.warning('[EXPORT] MV-HEVC per-view geometry: ffprobe said %dx%d, '
                           'decoder says %dx%d — trusting the decoder',
                           m['per_view_w'], m['per_view_h'], dw, dh)
            m['width'], m['height'] = dw, dh
            self._finalise_meta(m, dw, dh, 1)

    def _range_frames(self):
        """The pictures of the range. Our reader seeks to the key picture at
        or before the entry and decodes silently up to it; where it landed is
        checked on the first pair it gives, before anything is handed out: a
        late landing is tried again further back, then the file is read from
        its first picture by a fresh reader, with no seek at all."""
        m = self.metadata()
        rng = self.range
        frame_s = 1.0 / float(m['fps_float'])
        tol = tolerance_s(frame_s)
        zero_s = float(m.get('video_start_s') or 0.0)
        gate = RangeGate(rng, frame_s)
        attempts = []

        def time_of(pair):
            pts_ms = pair[2]
            if pts_ms is None or pts_ms < 0:
                return None
            return pts_ms / 1000.0 - zero_s

        first = None                # the pair read to judge a landing
        try:
            if rng.start_s is not None:
                reason = self._no_seek_reason(
                    'mvhevc', mvhevc_container(self.path, m.get('format_name')))
                landed = False
                if reason is None:
                    for guard in (0.0,) + tuple(SEEK_GUARDS_S):
                        if self._cancel.is_set():
                            return
                        origin_ms = float(self._src.timeline_origin_ms or 0.0)
                        target_ms = max(0.0, (rng.start_s + zero_s - guard) * 1000.0 - origin_ms)
                        pair = self._src.read_view_pair() if self._src.seek(target_ms) else None
                        t = None if pair is None else time_of(pair)
                        if pair is not None and t is None:
                            self.error = 'MV-HEVC decoder reported no timestamp for a picture'
                            return
                        if pair is not None and t <= rng.start_s + tol:
                            attempts.append('seek -%.1f s: landed at %.3f s' % (guard, t))
                            first, landed = pair, True
                            self.range_start_point = (t, 'key')
                            break
                        attempts.append('seek -%.1f s: %s' % (
                            guard, 'no picture' if pair is None else 'landed late at %.3f s' % t))
                    if not landed:
                        reason = 'landed late %d times' % len(attempts)
                if not landed:
                    logger.info('[EXPORT] range: MV-HEVC read from the first picture, '
                                'without seeking (%s)', reason)
                    attempts.append('linear')
                    self.range_start_point = (0.0, 'first')
                    if len(attempts) > 1:
                        self._open_source()         # a reader that never sought
            shown = None                # (time, pair) of the picture before
            while not self._cancel.is_set():
                pair, first = (first, None) if first is not None else (self._src.read_view_pair(), None)
                if pair is None:
                    if getattr(self._src, 'failed', False):
                        self.error = 'MV-HEVC decode failed inside the range'
                    else:
                        gate.source_ended()
                    return
                t = time_of(pair)
                if t is None:
                    self.error = 'MV-HEVC decoder reported no timestamp for a picture'
                    return
                if shown is not None and not gate.before(t):
                    # A time the reader gave no pair for (see missing_slots):
                    # the slot holds the picture on screen then.
                    try:
                        holes = missing_slots(shown[0], t, frame_s)
                    except TimeJump as e:
                        self.error = f'MV-HEVC range: {e}'
                        return
                    for hole in holes:
                        verdict = gate.admit(hole)
                        if verdict == 'skip':
                            continue
                        if verdict == 'fail':
                            return
                        logger.warning('[EXPORT] MV-HEVC range: the source has no picture at '
                                       '%.3f s -> the previous one is held', hole)
                        (yl, ul, vl), (yr, ur, vr), _pts = shown[1]
                        yield self._pack(yl, ul, vl, yr, ur, vr)
                        if verdict == 'last':
                            return
                shown = (t, pair)
                verdict = gate.admit(t)
                if verdict == 'skip':
                    continue
                if verdict == 'fail':
                    return
                (yl, ul, vl), (yr, ur, vr), _pts = pair
                yield self._pack(yl, ul, vl, yr, ur, vr)
                if verdict == 'last':
                    return
        finally:
            self._gate_done(gate, attempts)

    def frames(self):
        if self.range is not None:
            yield from self._range_frames()
            return
        max_frames = self.opts.get('max_frames')
        n = 0
        while not self._cancel.is_set():
            o = self._src.read_view_pair()
            if o is None:
                break
            (yl, ul, vl), (yr, ur, vr), _pts = o
            yield self._pack(yl, ul, vl, yr, ur, vr)
            n += 1
            if max_frames and n >= max_frames:
                break

    def close(self):
        super().close()
        if self._src is not None:
            try:
                self._src.close()
            except Exception:
                pass
            self._src = None


_STANDARD_RATES = ((24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1),
                   (48000, 1001), (48, 1), (50, 1), (60000, 1001), (60, 1))


def _snap_rate(fps):
    """(fps_str, fps_float) for a rate known only as a decimal number: the
    standard rate within 0.5 % of it, or the number itself in thousandths."""
    fps = float(fps)
    n, d = min(_STANDARD_RATES, key=lambda r: abs(r[0] / r[1] - fps))
    if abs(n / d - fps) <= 0.005 * fps:
        return '%d/%d' % (n, d), n / d
    return '%d/1000' % int(round(fps * 1000.0)), fps


def _after(skip, frames):
    """`frames` without its first `skip` ones; returns what it returns."""
    try:
        while True:
            try:
                frame = next(frames)
            except StopIteration as stop:
                return stop.value
            if skip > 0:
                skip -= 1
                continue
            yield frame
    finally:
        frames.close()


class _ViewsOutOfStep(Exception):
    """The demuxer gave a base view and a dependent view of different times."""


class MVCAdapter(_BaseAdapter):
    """MVC (MKV / SSIF / dual-file). A DEDICATED demuxer + a PRIVATE synchronous
    edge264 session (never the live player's). One Edge264Frame carries base
    (`samples[]`) + dependent (`samples_mvc[]`); views are re-paired by
    PictureOrderCnt (edge264 glues base[X] with dep[X-1] on B-frame GOPs) via a
    small sliding POC window before hstack. Output order = ascending base POC
    (display order)."""

    supports_range = True

    def __init__(self, desc, opts):
        super().__init__(desc, opts)
        self._dmx = None
        self._container = None      # name of the seek mechanism (container_kind)
        self._session_fed = False   # the decoding session has taken an access unit
        self._dec = None            # ctypes.c_void_p edge264 session (ours)
        self._edge = None
        self._lock = None
        self._Frame = None
        self._find_nals = None
        self._keep = []             # NAL buffers kept alive across a drain
        # A disc played through a playlist (lot 4): read by the player's own
        # sequence reader on the global timeline. A file pair never carries one.
        from sylc.export_playlist import segments_of
        dual = desc.get('mvc_container') == 'dual' or bool(desc.get('dep_path'))
        self._segments = None if dual else segments_of(desc)

    def metadata(self):
        if self._meta:
            return self._meta
        # ffprobe reads the BASE H.264 view (full frame = per-view dims), fps,
        # colour, audio — it just can't DECODE the MVC dependent view.
        m = self._probe_metadata()
        if not m['width'] or not m['height']:
            m['width'], m['height'] = 1920, 1080     # BD3D default
        self._apply_hdr_policy(m)
        self._meta = self._finalise_meta(m, m['width'], m['height'], 1)
        return self._meta

    def open(self):
        import ctypes  # noqa
        from sylc.mvc_decoder import (edge264, Edge264Frame, find_nal_units,
                                  convert_avcc_to_annexb, edge264_session_lock)
        self._ctypes = ctypes
        self._edge = edge264
        self._Frame = Edge264Frame
        self._find_nals = find_nal_units
        self._convert = convert_avcc_to_annexb
        self._lock = edge264_session_lock
        if edge264 is None:
            raise RuntimeError('edge264.dll not loaded — MVC decode unavailable')
        self._dmx, self._container = self._open_demuxer()
        self._new_session()
        self._reconcile_rate()

    _EXIT_LOOKAHEAD = 8     # access units read past a segment's OUT (B pictures' references)

    def _entry_segment(self, entry_ms, origin_ms=0):
        """The playlist segment a range entry falls in (0 for a single file)."""
        exits = self._segment_exits_ms()
        if not exits or entry_ms is None:
            return 0
        t = entry_ms - origin_ms
        return next((i for i, e in enumerate(exits) if t < e), len(exits) - 1)

    def _segment_exits_ms(self):
        """The global time of each segment's OUT, in ms (empty: no playlist)."""
        if not self._segments:
            return []
        from sylc.export_playlist import offsets
        return [1000.0 * (o + float(s['duration_s']))
                for o, s in zip(offsets(self._segments), self._segments)]

    def _clip_head_sets(self, segment):
        """The parameter sets of a playlist clip's first access unit (both
        views, Annex B): what a decoder entering the clip inside it needs."""
        from sylc import export_range_mvc as mx
        cache = self.__dict__.setdefault('_head_sets', {})
        if segment in cache:
            return cache[segment]
        dmx = self._playlist_maker()()
        out = b''
        try:
            if dmx.open(self._segments[segment]['path']):
                ok, base, dep = dmx.read_next_frame_pair()
                for d in ((base, dep) if ok else ()):
                    if d is None or d.get('data') is None:
                        continue
                    buf = bytes(d['data'])
                    for typ, begin, end in mx.nal_spans(buf):
                        if typ in mx._PARAMETER_SETS:
                            out += b'\x00\x00\x00\x01' + buf[begin:end]
        finally:
            try:
                dmx.close()
            except Exception:
                pass
        cache[segment] = out
        return out

    def _playlist_maker(self):
        """The clip demuxer the player's sequence reader is given
        (MVCDecoderThread._init_demuxer): SSIF or base-view M2TS."""
        import mvc_demuxer_cpp
        first = str(self._segments[0].get('path') or '').lower()
        return (mvc_demuxer_cpp.MVCSSIFDemuxer if first.endswith('.ssif')
                else mvc_demuxer_cpp.MVCM2TSDemuxer)

    def _open_demuxer(self):
        """A fresh demuxer on the source, at its first access unit, and the
        name of its seek mechanism."""
        from sylc.mvc_decoder import create_demuxer, _apply_bd_seek_tables
        from sylc.export_range_mvc import container_kind
        import mvc_demuxer_cpp
        kind = self.desc.get('mvc_container')
        dep = self.desc.get('dep_path')
        dual = bool(kind == 'dual' or (dep and os.path.isfile(dep)))
        if self._segments and not dual:
            from sylc.mvc_decoder import SequenceDemuxer
            # The reader cuts a segment at its OUT in decoding order, which can
            # cost a picture shown just before it (its reference follows the
            # OUT); the exporter makes the exits itself (_range_pairs).
            untrimmed = [dict(s, trim_tail_s=0.0) for s in self._segments]
            dmx = SequenceDemuxer(untrimmed, self._playlist_maker())
            if not dmx.open():
                raise RuntimeError(f'playlist open failed: {self._segments[0].get("path")}')
            return dmx, 'playlist'
        if dual:
            dmx = mvc_demuxer_cpp.MVCSSIFDemuxer()
            if not dmx.open_dual(self.path, dep):
                raise RuntimeError('MVCSSIFDemuxer.open_dual failed')
            eff = self.path
        else:
            dmx, eff = create_demuxer(self.path)
            if not hasattr(dmx, 'read_next_frame_pair') or not dmx.open(eff):
                raise RuntimeError(f'demuxer open failed: {eff}')
        tables = None
        try:
            tables = _apply_bd_seek_tables(dmx, eff)
        except Exception:
            pass
        return dmx, container_kind(dmx, dual, tables)

    def _free_session(self):
        if self._dec is not None and self._edge is not None:
            try:
                with self._lock:
                    self._edge.edge264_free(self._ctypes.byref(self._dec))
            except (OSError, RuntimeError):
                pass
        self._dec = None

    def _new_session(self):
        """A decoding session that has seen nothing but the stream headers."""
        ctypes = self._ctypes
        dmx = self._dmx
        self._free_session()
        self._keep = []
        with self._lock:
            ptr = self._edge.edge264_alloc(0, None, None, 0, None, None, None)  # n_threads=0
        if not ptr:
            raise RuntimeError('edge264_alloc failed')
        self._dec = ctypes.c_void_p(ptr)
        self._session_fed = False
        # headers ONCE (MKV carries them only in codec-private; SSIF repeats them
        # in-stream too — feeding once is the universal safe path).
        cp = b''
        try:
            cp = bytes(dmx.get_codec_private() or b'')
        except Exception:
            cp = b''
        if cp[:4] == b'\x00\x00\x00\x01' or cp[:3] == b'\x00\x00\x01':
            hdr = cp
        else:
            hdr = self._convert(cp)
        if hdr:
            self._feed_au(hdr)

    def _reconcile_rate(self):
        """Take the demuxer's picture rate when the probe's is not one a film
        can have. ffprobe can describe no stream at all in some containers
        (see _pick_video_stream); x265 was then run at 90000 pictures a second."""
        m = self.metadata()
        try:
            fps = float((self._dmx.get_video_info() or {}).get('fps') or 0.0)
        except Exception:
            fps = 0.0
        probe = float(m.get('fps_float') or 0.0)
        if fps <= 0.0 or abs(probe - fps) <= 0.01 * fps:
            return
        if 5.0 <= probe <= 300.0:
            logger.warning('[EXPORT] MVC picture rate: ffprobe says %.3f, the demuxer '
                           '%.3f; keeping ffprobe', probe, fps)
            return
        m['fps_str'], m['fps_float'] = _snap_rate(fps)
        logger.warning('[EXPORT] MVC picture rate: ffprobe says %.3f, which no film has; '
                       'using the demuxer rate %s', probe, m['fps_str'])

    def _feed_nal(self, nal):
        """Feed one start-code-prefixed NAL: strip start code, 2x0xFF head pad +
        64-byte tail pad, blocking decode (n_threads=0). Mirrors
        ThumbnailService._feed exactly, INCLUDING the edge264_session_lock around
        the decode call: alloc/free in another session (e.g. a live-playback
        seek re-alloc under the same lock) racing an unlocked decode wedges the
        DLL — see mvc_decoder.py:496-501."""
        ctypes = self._ctypes
        off = 4 if nal[:4] == b'\x00\x00\x00\x01' else 3
        content = nal[off:]
        n = len(content)
        if n == 0:
            return
        ntype = content[0] & 0x1F
        if ntype == 24:            # STAP-A aggregator — skip (matches _process_au_data)
            return
        buf = ctypes.create_string_buffer(2 + n + 64)
        buf[0] = b'\xFF'
        buf[1] = b'\xFF'
        ctypes.memmove(ctypes.addressof(buf) + 2, bytes(content), n)
        start = ctypes.cast(ctypes.addressof(buf) + 2, ctypes.POINTER(ctypes.c_uint8))
        end = ctypes.cast(ctypes.addressof(buf) + 2 + n, ctypes.POINTER(ctypes.c_uint8))
        self._keep.append(buf)     # keep alive until this AU is drained
        try:
            with self._lock:
                self._edge.edge264_decode_NAL(self._dec, start, end, 0, None, None, None)
        except (OSError, RuntimeError):
            pass

    def _feed_au(self, au_bytes):
        for nal in self._find_nals(au_bytes):
            self._feed_nal(nal)

    def _copy_plane(self, ptr, w, h, stride):
        arr = np.ctypeslib.as_array(ptr, shape=(h, stride))
        return np.array(arr[:, :w], copy=True)

    def _drain(self, base_planes, dep_planes):
        """bump once, then borrow-drain every ready frame; pool base by POC and
        dep by POC_mvc; return frame after copying."""
        ctypes = self._ctypes
        frame = self._Frame()
        with self._lock:
            self._edge.edge264_bump_frames(self._dec)
            while True:
                ret = self._edge.edge264_get_frame(self._dec, ctypes.byref(frame), 1)  # borrow
                if ret != 0 or not frame.samples[0]:
                    break
                w, h = frame.width_Y, frame.height_Y
                cw, ch = frame.width_C, frame.height_C
                if cw <= 0 or ch <= 0:
                    cw, ch = w // 2, h // 2
                sy, sc = frame.stride_Y, frame.stride_C
                base = (self._copy_plane(frame.samples[0], w, h, sy),
                        self._copy_plane(frame.samples[1], cw, ch, sc),
                        self._copy_plane(frame.samples[2], cw, ch, sc))
                base_planes.append((frame.PictureOrderCnt, base))
                if frame.samples_mvc[0]:
                    dep = (self._copy_plane(frame.samples_mvc[0], w, h, sy),
                           self._copy_plane(frame.samples_mvc[1], cw, ch, sc),
                           self._copy_plane(frame.samples_mvc[2], cw, ch, sc))
                    dep_planes[frame.PictureOrderCnt_mvc] = dep
                if frame.return_arg:
                    try:
                        self._edge.edge264_return_frame(self._dec, frame.return_arg)
                    except (OSError, RuntimeError):
                        pass

    # ---- a range of the source (see sylc.export_range_mvc) ----
    def _start_of(self, base, dep, is_keyframe, with_seek):
        """What kind of start point this access unit is, or None. After a
        seek: whatever the player itself starts from (a flagged key picture,
        an IDR, a Blu-ray entry point unless SYLC_MVC_ENTRY_POINTS=0). Read
        without seeking: a true IDR only, exact by the codec's own definition
        and in need of no proof."""
        from sylc import mvc_decoder as md
        if with_seek:
            start = md._native_start_decision(base, dep, is_keyframe,
                                              entry_points=md._entry_points_enabled())
            if start is None or seek_start_allowed('mvc', self._container, start):
                return start
            # A kind of start the proofs never entered in this container: only
            # what the codec itself vouches for is left.
        return 'idr' if md._annexb_has_idr(base) else None

    def _range_pairs(self, head, mode, tol_ms, origin_ms, entry_ms):
        """The access units from the demuxer, as export_range_mvc.Pair.
        `head`: (base, dep) dicts already read; `mode`: 'seek' | 'sequential'
        | 'reference'.

        Parameter sets (see sylc.export_range_mvc): read from the first
        access unit, a start point carries the sets in force before it, for
        the session that will start there; after a seek nothing is known of
        what came before, and a start point is one only if it carries what
        its own slices use."""
        from sylc import export_range_mvc as mx
        from sylc.export_range_mvc import Pair
        history = mx.ParameterSets() if mode == 'sequential' else None

        exits = self._segment_exits_ms()

        def reads():
            yield from head
            past = 0                # access units read past the current exit
            while True:
                ok, base, dep = self._dmx.read_next_frame_pair()
                if not ok:
                    return
                if self._segments and isinstance(base, dict):
                    seg = int(getattr(self._dmx, '_idx', 0))
                    base['_segment'] = seg
                    ts = base.get('timestamp')
                    if ts is not None and ts >= exits[seg] - 2:
                        # Past the segment's OUT in decoding order: a picture
                        # shown before it may still need this access unit as
                        # its reference. Read a few more, then go on to the
                        # next clip; what is shown after the OUT is dropped.
                        past += 1
                        if past > self._EXIT_LOOKAHEAD:
                            past = 0
                            if not self._dmx._advance():
                                return
                            continue
                    else:
                        past = 0 if ts is None or ts < exits[seg] - 2 else past
                yield base, dep

        index, warned, past_entry = 0, False, False
        seg_seen = None
        entry_seg = self._entry_segment(entry_ms, origin_ms)
        last_log = time.monotonic()
        for base, dep in reads():
            if self._cancel.is_set():
                return
            if not base or 'data' not in base:
                continue
            data = bytes(base['data'])
            ts = int(base.get('timestamp') or 0)
            dep_data = bytes(dep['data']) if dep and 'data' in dep else b''
            dep_ts = dep.get('timestamp') if dep_data else None
            start = None
            seg = int(base.get('_segment', 0)) if self._segments else 0
            if self._segments and seg != seg_seen:
                # The first access unit of a playlist clip: where the reader
                # landed for it (decoding can start there, with the clip's
                # parameter sets) -- 'first' only for a clip read from its
                # own beginning, whose leading pictures need nothing before.
                seg_seen = seg
                trimmed = float(self._segments[seg].get('trim_head_s') or 0.0) > 0.0
                start = 'junction' if (seg or trimmed) else 'first'
            elif index == 0 and mode != 'seek':
                start = 'first'
            elif mode != 'reference' and not past_entry:
                start = self._start_of(data, dep_data or None,
                                       bool(base.get('isKeyframe')), mode == 'seek')
            index += 1
            headers = b''
            if mode == 'seek':
                if start and not mx.self_sufficient(data, dep_data):
                    start = None
            elif history is not None and not past_entry:
                if start and not self._segments:
                    # (a playlist clip gets its own head's sets, _range_run)
                    headers = history.replay()
                history.note(data)
                if dep_data:
                    history.note(dep_data)
            if entry_ms is not None and (seg, ts) > (entry_seg, entry_ms + tol_ms):
                # No start point at or before the entry can follow a picture
                # shown after it: stop looking for one.
                past_entry = True
            elif entry_ms is not None and time.monotonic() - last_log > 10.0:
                last_log = time.monotonic()
                logger.info('[EXPORT] MVC range: reaching the start, at %.1f s of %.1f s',
                            (ts - origin_ms) / 1000.0, (entry_ms - origin_ms) / 1000.0)
            if dep_ts is not None and abs(int(dep_ts) - ts) > tol_ms:
                if mode == 'seek':
                    raise _ViewsOutOfStep(f'base at {ts} ms, dependent at {int(dep_ts)} ms')
                if not warned:
                    warned = True
                    logger.warning('[EXPORT] MVC range: the two views carry different times '
                                   '(base %d ms, dependent %d ms), as in the whole export',
                                   ts, int(dep_ts))
            yield Pair(ts, data, dep_data, start, None if dep_ts is None else int(dep_ts),
                       headers, int(base.get('_segment', 0)) if isinstance(base, dict) else 0)

    def _range_run(self, pairs, entry_ms, tol_ms, origin_ms, gate, seeking):
        """Decode `pairs` and hand out the pictures the gate takes. Returns
        'done', 'failed', 'cancelled', 'retry' when a seek landed where the
        range cannot be served and nothing was handed out yet, or 'resume'
        when, after a seek, the stream needs what only a reading from its
        first access unit has (a slice uses parameter sets sent before the
        start point, or the two views stop arriving in step): the pictures
        handed out so far (self._range_delivered of them) are right, the rest
        takes that reading; self._range_resume_reason says which.

        A picture time the stream never gives (an access unit its demuxer
        lost) is not a shorter range: its slot holds the picture on screen
        then, with a warning (sylc.export_range.missing_slots)."""
        from sylc import export_range_mvc as mx
        clock = mx.PictureClock()
        audit = mx.ParameterAudit() if seeking else None
        self._range_delivered = 0
        self._range_resume_reason = None
        frame_s = 1.0 / float(self.metadata()['fps_float'])
        pending, dep_pool = [], {}  # as in frames(): bases by POC, dependents by POC
        st = {'received': 0, 'last_poc': None, 'delivered': 0, 'no_dep': 0, 'shown': None}
        self.range_start_point = None

        def collect():
            new = []
            self._drain(new, dep_pool)
            st['received'] += len(new)
            pending.extend(new)
            return len(new)

        def pack(left, right):
            return _pack_i420(left[0], left[1], left[2],
                              right[0], right[1], right[2], swap=self._swap_views)

        def leave(poc, left):
            """The next picture in display order: its verdict and its frame,
            after one (verdict, frame) per slot the stream skipped before it."""
            if st['last_poc'] is not None and poc <= st['last_poc']:
                raise mx.MvcRangeError(
                    f"display order violated: picture order count {poc} after {st['last_poc']}")
            st['last_poc'] = poc
            if self._segments:
                seg_of, t_ms = clock.out_with_segment()
                t = (t_ms - origin_ms) / 1000.0
            else:
                seg_of, t = None, (clock.out() - origin_ms) / 1000.0
            right = dep_pool.pop(poc, None)
            if seg_of is not None and t * 1000.0 >= self._segment_exits_ms()[seg_of] - tol_ms:
                return              # shown after its segment's OUT: decoded as a reference only
            for k in [k for k in dep_pool if k < poc - 8]:
                dep_pool.pop(k, None)
            if self._segments and st['shown'] is not None and t <= st['shown'][0] + tol_ms / 1000.0:
                # A playlist segment entered inside its clip: the sequence
                # reader hands out the pictures from the key picture before
                # its IN; they are shown before it, on time already exported.
                return
            if st['shown'] is not None and not gate.before(t):
                try:
                    holes = missing_slots(st['shown'][0], t, frame_s)
                except TimeJump as e:
                    raise mx.MvcRangeError(str(e))
                for hole in holes:
                    verdict = gate.admit(hole)
                    if verdict == 'skip':
                        continue
                    if verdict == 'fail':
                        yield verdict, None
                        return
                    logger.warning('[EXPORT] MVC range: the source has no picture at %.3f s '
                                   '-> the previous one is held', hole)
                    yield verdict, pack(*st['shown'][1])
                    if verdict == 'last':
                        return
            st['shown'] = (t, (left, left if right is None else right))
            verdict = gate.admit(t)
            if verdict in ('skip', 'fail'):
                yield verdict, None
                return
            if right is None:
                st['no_dep'] += 1
                right = left        # as the whole export does
            yield verdict, pack(left, right)

        def hand_out(poc, left):
            """Run leave(); returns (frames to yield, 'failed' | 'last' | None)."""
            frames = []
            for verdict, frame in leave(poc, left):
                if verdict == 'fail':
                    return frames, 'failed'
                if frame is not None:
                    frames.append(frame)
                if verdict == 'last':
                    return frames, 'last'
            return frames, None

        def flush():
            """Every picture the decoder still holds, handed out in display
            order; returns 'failed' | 'last' | 'cancelled' | None."""
            rounds = quiet = 0
            while rounds < 64 and quiet < REORDER_DEPTH + 2:
                quiet = 0 if collect() else quiet + 1
                rounds += 1
            pending.sort(key=lambda x: x[0])
            while pending:
                if self._cancel.is_set():
                    return 'cancelled'
                poc, left = pending.pop(0)
                frames, end = hand_out(poc, left)
                for frame in frames:
                    st['delivered'] += 1
                    yield frame
                if end in ('failed', 'last'):
                    return end
            return None

        # A playlist (lot 4): the segment being decoded, and the time of the
        # first access unit read after a junction (the next clip's entry).
        seg_now, seg_entry_ms = None, None
        done = False
        try:
            for what, pair in mx.feed_plan(pairs, entry_ms, tol_ms,
                                           entry_segment=self._entry_segment(entry_ms, origin_ms)):
                if self._cancel.is_set():
                    return 'cancelled'
                if what != 'reset' and self._segments:
                    if seg_now is not None and pair.segment != seg_now:
                        # A junction: the previous clip's pictures all leave,
                        # then a fresh decoding session takes the next clip
                        # from its entry point (the sequence reader landed on
                        # one before the IN), as at the start of a range.
                        end = yield from flush()
                        if end in ('failed', 'cancelled'):
                            return end
                        if end == 'last':
                            done = True
                            break
                        # Same decoding session, as the player keeps it; the
                        # next clip's parameter sets first (its landing need
                        # not carry them, the dependent view's in particular).
                        dep_pool.clear()
                        st['last_poc'] = None
                        seg_entry_ms = pair.ts_ms
                        logger.info('[EXPORT] MVC playlist: segment %d from %.3f s',
                                    pair.segment + 1, (pair.ts_ms - origin_ms) / 1000.0)
                        self._feed_au(self._clip_head_sets(pair.segment))
                    elif seg_entry_ms is not None and pair.ts_ms < seg_entry_ms:
                        # Shown before the entry point it follows: it needs the
                        # pictures before the landing, which were never read.
                        continue
                    seg_now = pair.segment
                if what == 'reset':
                    if self._session_fed:
                        self._new_session()
                    clock.reset()
                    pending.clear()
                    dep_pool.clear()
                    st['received'], st['last_poc'], st['shown'] = 0, None, None
                    if audit is not None:
                        audit.reset()
                    continue
                self._keep.clear()  # previous AU consumed (synchronous decode)
                if clock.fed_count == 0:
                    if self._segments:
                        self._feed_au(self._clip_head_sets(pair.segment))
                    self.range_start_point = ((pair.ts_ms - origin_ms) / 1000.0, pair.start)
                    logger.info('[EXPORT] MVC range: decoding from %.3f s (start point: %s)',
                                *self.range_start_point)
                    if pair.headers:
                        self._feed_au(pair.headers)
                if audit is not None:
                    audit.feed(pair.base)
                    if pair.dep:
                        audit.feed(pair.dep)
                clock.fed(pair.ts_ms, pair.segment)
                self._session_fed = True
                self._feed_au(pair.base + pair.dep)
                collect()
                if len(pending) > REORDER_DEPTH:
                    pending.sort(key=lambda x: x[0])
                    while len(pending) > REORDER_DEPTH and not done:
                        poc, left = pending.pop(0)
                        frames, end = hand_out(poc, left)
                        for frame in frames:
                            st['delivered'] += 1
                            yield frame
                        if end == 'failed':
                            return 'failed'
                        done = end == 'last'
                if done:
                    break
            if self._cancel.is_set():
                return 'cancelled'
            # The decoder still holds pictures of the access units it was given:
            # take them all, the last ones of the range may be among them, and
            # the count below needs every one.
            rounds = quiet = 0
            while rounds < 64 and quiet < REORDER_DEPTH + 2:
                quiet = 0 if collect() else quiet + 1
                rounds += 1
            if not done:
                pending.sort(key=lambda x: x[0])
                while pending and not done:
                    if self._cancel.is_set():
                        return 'cancelled'
                    poc, left = pending.pop(0)
                    frames, end = hand_out(poc, left)
                    for frame in frames:
                        st['delivered'] += 1
                        yield frame
                    if end == 'failed':
                        return 'failed'
                    done = end == 'last'
                if not done:
                    gate.source_ended()
            if st['received'] != clock.fed_count:
                # One access unit, one picture: without that a picture took
                # the time of another and every later one is off.
                self.error = (f"MVC decoder returned {st['received']} pictures for "
                              f'{clock.fed_count} access units: picture times cannot '
                              f'be trusted on this stream')
                return 'failed'
            return 'done'
        except mx.StaleParameters as e:
            self._range_delivered = st['delivered']
            self._range_resume_reason = ('a picture uses parameter sets sent before the '
                                         'start point')
            logger.info('[EXPORT] MVC range: %s is used but was not sent since the start '
                        'point', e)
            return 'resume'
        except (mx.LateLanding, _ViewsOutOfStep) as e:
            if seeking and st['delivered'] == 0:
                return 'retry'
            if seeking and isinstance(e, _ViewsOutOfStep):
                # After a seek the two views are paired by their times; read
                # from the first access unit they are paired by their order,
                # which nothing can put out of step.
                self._range_delivered = st['delivered']
                self._range_resume_reason = f'the two views stopped arriving in step ({e})'
                logger.info('[EXPORT] MVC range: views out of step after a seek (%s)', e)
                return 'resume'
            self.error = ('MVC range: no start point at or before the range start'
                          if isinstance(e, mx.LateLanding)
                          else f'MVC range: views out of step ({e})')
            return 'failed'
        except mx.MvcRangeError as e:
            self.error = f'MVC range: {e}'
            return 'failed'
        finally:
            if st['no_dep']:
                logger.warning('[EXPORT] MVC range: %d picture(s) had no dependent view '
                               '(left eye duplicated, as the whole export does)', st['no_dep'])

    def _range_frames(self):
        """The pictures of the range, three readings from the fastest to the
        surest: with a demuxer seek (containers proven only), without seek
        but decoding from the last IDR before the entry, and -- on
        SYLC_EXPORT_RANGE_MVC_SKIP=0 -- decoding everything from the first
        access unit."""
        from sylc import export_range_mvc as mx
        m = self.metadata()
        rng = self.range
        frame_s = 1.0 / float(m['fps_float'])
        tol_ms = 1000.0 * tolerance_s(frame_s)
        gate = RangeGate(rng, frame_s)
        attempts = []
        skip = 0                    # pictures a reading with a seek handed out
        try:
            ok, base, dep = self._dmx.read_next_frame_pair()
            if not ok or not base or 'data' not in base:
                self.error = 'MVC demuxer returned no access unit'
                return
            # Zero of the timeline: the first access unit of a demuxer that
            # has just been opened -- for a playlist, the global timeline's
            # own zero (the first segment's IN; what comes before is pre-roll).
            origin_ms = 0 if self._segments else int(base.get('timestamp') or 0)
            entry_ms = (None if rng.start_s is None
                        else origin_ms + int(round(rng.start_s * 1000.0)))
            head = [(base, dep)]    # None once the demuxer has sought
            if not mx.skip_enabled():
                mode, reason = 'reference', f'{mx.SKIP_ENV}=0, every access unit is decoded'
            elif entry_ms is None:
                mode, reason = 'sequential', None
            else:
                reason = self._no_seek_reason('mvc', self._container)
                mode = 'sequential' if reason else 'seek'
            if mode == 'seek':
                for guard in SEEK_GUARDS_S:
                    if self._cancel.is_set():
                        return
                    head = None
                    target_ms = max(0, int(entry_ms - origin_ms - guard * 1000.0))
                    gate = RangeGate(rng, frame_s)
                    try:
                        sought = self._dmx.seek(target_ms) is not False
                    except Exception as e:
                        logger.warning('[EXPORT] MVC range: demuxer seek failed: %s', e)
                        sought = False
                    outcome = 'seek refused'
                    if sought:
                        outcome = yield from self._range_run(
                            self._range_pairs((), 'seek', tol_ms, origin_ms, entry_ms),
                            entry_ms, tol_ms, origin_ms, gate, True)
                    attempts.append('seek -%.0f s: %s' % (guard, outcome))
                    if outcome in ('done', 'failed', 'cancelled'):
                        return
                    if outcome == 'resume':
                        # No other landing changes what the stream sent before
                        # the start point: only a reading from its first
                        # access unit knows.
                        skip = self._range_delivered
                        reason = ('%s; the %d picture(s) already handed out are not '
                                  'read again' % (self._range_resume_reason, skip))
                        break
                else:
                    reason = 'no usable landing in %d seeks' % len(SEEK_GUARDS_S)
                mode = 'sequential'
            if reason:
                logger.info('[EXPORT] range: MVC read without seeking (%s)', reason)
            if head is None:
                # A demuxer that never sought, at its first access unit.
                try:
                    self._dmx.close()
                except Exception:
                    pass
                self._dmx, self._container = self._open_demuxer()
                head = ()
            gate = RangeGate(rng, frame_s)
            outcome = yield from _after(skip, self._range_run(
                self._range_pairs(head, mode, tol_ms, origin_ms, entry_ms),
                None if mode == 'reference' else entry_ms, tol_ms, origin_ms, gate, False))
            attempts.append(f'{mode}: {outcome}')
        finally:
            self._gate_done(gate, attempts)

    def frames(self):
        if self.range is None and self._segments:
            # A whole playlist is the range of its whole timeline: the reading
            # that knows each picture's time, so the pre-roll before an IN
            # stays out.
            self.range = ExportRange(0.0, None)
        if self.range is not None:
            yield from self._range_frames()
            return
        max_frames = self.opts.get('max_frames')
        pending = []                # [(poc_base, (yl,ul,vl))] sorted lazily
        dep_pool = {}               # poc_mvc -> (yr,ur,vr)
        emitted = 0

        def _emit(poc, left):
            yl, ul, vl = left
            right = dep_pool.pop(poc, None)
            if right is None:
                right = left        # 2D / missing dep -> duplicate left (matches player)
            # prune stale deps that can no longer pair (older than what we emit)
            for k in [k for k in dep_pool if k < poc - 8]:
                dep_pool.pop(k, None)
            return _pack_i420(
                yl, ul, vl, right[0], right[1], right[2],
                swap=self._swap_views)

        while not self._cancel.is_set():
            ok, base, dep = self._dmx.read_next_frame_pair()
            if not ok:
                break
            self._keep.clear()      # previous AU consumed (synchronous decode)
            au = bytearray()
            if base and 'data' in base:
                au += bytes(base['data'])
            if dep and 'data' in dep:
                au += bytes(dep['data'])
            if au:
                self._feed_au(bytes(au))
            new_bases = []
            self._drain(new_bases, dep_pool)
            pending.extend(new_bases)
            if len(pending) > REORDER_DEPTH:
                pending.sort(key=lambda x: x[0])
                while len(pending) > REORDER_DEPTH:
                    poc, left = pending.pop(0)
                    yield _emit(poc, left)
                    emitted += 1
                    if max_frames and emitted >= max_frames:
                        return
        # flush the DPB tail, then emit everything still pending in display order
        if not self._cancel.is_set():
            new_bases = []
            for _ in range(REORDER_DEPTH + 2):
                self._drain(new_bases, dep_pool)
            pending.extend(new_bases)
            pending.sort(key=lambda x: x[0])
            for poc, left in pending:
                if self._cancel.is_set():
                    break
                yield _emit(poc, left)
                emitted += 1
                if max_frames and emitted >= max_frames:
                    return

    def close(self):
        super().close()
        self._free_session()
        if self._dmx is not None:
            try:
                self._dmx.close()
            except Exception:
                pass
            self._dmx = None
        self._keep = []


def _detect_packing(path, meta):
    """Fallback packing detection for a PackedAdapter with no explicit 'packing'."""
    try:
        from sylc import hevc_stereo_detect
        mode, _half, _inv = hevc_stereo_detect.detect(path, None)
        if mode in ('sbs', 'tab'):
            return mode
    except Exception:
        pass
    # geometry heuristic: very wide -> sbs, very tall -> tab
    w, h = meta['width'], meta['height']
    return 'tab' if (h and w / h < 1.4) else 'sbs'


class Synth3DAdapter(_BaseAdapter):
    """2D->3D AI synthesis (spec round-5c, author directive 2026-08-03):
    the OFFLINE deployment of the realtime synth3d pipeline, reachable ONLY
    through the export menu while the viewer has the AI active on a 2D file.

    ffmpeg decodes the 2D source to i420 on a pipe; a detached offscreen
    NativeRenderer (hidden Win32 window, same harness family as the synth3d
    GPU golden tests) runs the EXACT production warp with the viewer's live
    tuning (strength/convergence/auto-conv/temporal fill, carried in the
    descriptor). A private worker publishes one causal map per output PTS.
    Only the export thread may wait for it. No look-ahead frame is needed
    to flush the last map of a range."""

    supports_tonemap = True
    supports_range = True

    _WARMUP_S = 180.0     # includes a cold TensorRT engine build
    _INFER_WAIT_S = 10.0  # deadline, never a fixed per-frame sleep
    # A range does not start cold: the pictures of this long BEFORE the entry
    # go through the conversion and are thrown away, so the depth at the first
    # exported picture carries the history it would have had in the film.
    # PROVISIONAL value, not measured yet (tools_dev/export_range_check.py
    # preroll). SYLC_EXPORT_RANGE_PREROLL_S overrides it; 0 switches it off.
    _RANGE_PREROLL_S = 3.0
    _RANGE_PREROLL_ENV = 'SYLC_EXPORT_RANGE_PREROLL_S'

    # HDR export lot 3: an HDR film is synthesized and read back in 10 bits
    # (HDR by NVENC, or SDR by the screen's conversion of each eye); the ffmpeg
    # chain stays for SYLC_EXPORT_SDR_GPU=0
    hdr_pictures = True
    _HDR_ELSE = tr('Choose SDR.')

    def _default_picture(self, label):
        return _default_reencoded_picture(label)

    def __init__(self, desc, opts):
        super().__init__(desc, opts)
        self._renderer = None
        self._hwnd = None
        self._ten_bits = False      # the renderer is fed 10-bit planes (an HDR film)
        self._export_index = 0
        self._timed_export = False
        self._colour_set = False    # the source's colour selectors were given to it

    def metadata(self):
        if self._meta:
            return self._meta
        m = self._shown_geometry(self._probe_metadata())
        per_w, per_h = m['width'], m['height']
        self._apply_hdr_policy(m)
        m = self._finalise_meta(m, per_w, per_h, 1)   # FSBS canvas, L then R
        self._ten_bits = self._pack_mode is not None
        m['src_pix_fmt'] = 'yuv420p10le' if self._ten_bits else 'yuv420p'
        m['src_frame_bytes'] = per_w * per_h * 3 // 2 * (2 if self._ten_bits else 1)
        self._meta = m
        return self._meta

    _DEPTH_ENV = 'SYLC_EXPORT_DEPTH_AS_SCREEN'

    def _apply_colour_selectors(self):
        """The renderer is told the colour selectors the screen gives the same
        film, so the depth model sees the picture the screen shows:
        - an HDR film (10 bits, lot 3): its matrix and transfer (PQ: canonical
          prep; HLG: untouched);
        - an SDR film: what the display paths give it (matrix by its tag, or
          by size: HD BT.709, SD BT.601; transfer 0) -- HEVC, and since the SDR
          colour fix the edge264 / MVC path too (SYLC_HD_MATRIX=0: a non-HEVC
          film gets nothing, as that path kept the legacy 0/0);
        - the ffmpeg-chain rollback: nothing.
        SYLC_EXPORT_DEPTH_AS_SCREEN=0: an SDR film gets nothing, as before."""
        m = self._meta
        if not m:
            return
        from sylc.export_sdr import matrix_sel_for, transfer_sel_for
        if self._pack_mode is not None:
            matrix_sel = int(m.get('src_matrix_sel', 2))
            transfer_sel = transfer_sel_for(m.get('src_transfer'), False)
        elif (m.get('tonemap') or os.environ.get(self._DEPTH_ENV, '1') == '0'
              or (m.get('codec_name') != 'hevc' and os.environ.get('SYLC_HD_MATRIX', '1') == '0')):
            return
        else:
            from sylc.lavf_hevc_source import resolve_color_names
            coded_w = m['height'] if int(m.get('rotation') or 0) % 180 else m['width']
            space, _trc = resolve_color_names(m.get('src_space') or None,
                                              m.get('src_transfer') or None, coded_w)
            matrix_sel, transfer_sel = matrix_sel_for(space), 0
        self._renderer.set_color_params(matrix_sel, transfer_sel)
        logger.info('[EXPORT] synth3d: colour selectors matrix=%d transfer=%d (as on screen)',
                    matrix_sel, transfer_sel)

    def open(self):
        s3d = self.desc.get('synth3d') or {}
        if not s3d.get('model_path'):
            raise RuntimeError(tr(
                '2D->3D depth model not installed — enable the AI once in the '
                'player (which downloads it) before exporting.'))
        import ctypes
        import mvc_demuxer_cpp
        m = self.metadata()
        user32 = ctypes.windll.user32
        self._hwnd = user32.CreateWindowExW(
            0, 'STATIC', 'sylc-synth3d-export', 0, 0, 0, 4, 4,
            None, None, None, None)
        if not self._hwnd:
            raise RuntimeError('could not create the offscreen export window')
        r = mvc_demuxer_cpp.NativeRenderer()
        if not r.initialize(int(self._hwnd), int(m['width']), int(m['height']),
                            False):
            raise RuntimeError(f'offscreen renderer init failed: {r.last_error()}')
        kwargs = dict(
            strength_pct=float(s3d.get('strength_pct', 1.5)),
            convergence=float(s3d.get('convergence', 0.5)),
            depth_view=False,
            model_path=s3d.get('model_path', ''),
            ort_dir=s3d.get('ort_dir', ''),
            auto_convergence=bool(s3d.get('auto_convergence', False)),
            temporal_fill=bool(s3d.get('temporal_fill', False)),
        )
        if int(s3d.get('side') or 0) > 0:
            kwargs['side'] = int(s3d['side'])
        if hasattr(r, 'synth3d_set_contour_layers'):
            r.synth3d_set_contour_layers(
                os.environ.get('SYLC_SYNTH3D_CONTOUR_LAYERS', '1').strip() != '0')
        if hasattr(r, 'synth3d_set_safety_valve_local'):
            r.synth3d_set_safety_valve_local(
                os.environ.get('SYLC_SYNTH3D_SAFETY_VALVE', 'local').strip().lower() != 'screen')
        if hasattr(r, 'synth3d_set_relief'):
            r.synth3d_set_relief(bool(s3d.get('volume')), bool(s3d.get('window')),
                                 os.environ.get('SYLC_SYNTH3D_FAST_LAYERS', '1') != '0')
        for key in ('grid_width', 'grid_height', 'crop_top', 'crop_bottom'):
            if key in s3d:
                kwargs[key] = s3d[key]
        if not hasattr(r, 'synth3d_export_mode') or not r.synth3d_export_mode():
            r.shutdown()
            raise RuntimeError('This export requires the native module with PTS synchronization.')
        if not r.set_synth3d(True, **kwargs):
            r.shutdown()
            raise RuntimeError('set_synth3d refused (model/runtime unavailable?)')
        self._renderer = r
        self._timed_export = True
        self._export_index = 0
        self._colour_set = False

    def _wait_for_depth(self, pts_ms, timeout_s):
        deadline = time.monotonic() + timeout_s
        r = self._renderer
        while not self._cancel.is_set():
            if r.synth3d_wait(pts_ms, 100):
                return True
            status = r.synth3d_status()
            if "state=error" in status or time.monotonic() >= deadline:
                raise RuntimeError(f'Depth unavailable at {pts_ms:.3f} ms ({status})')
        return False

    def _synthesize(self, y, u, v, wait_s):
        r = self._renderer
        # The encoder consumes CFR slots, including holds on VFR input.
        # Count discarded pre-roll too, so both clocks advance together.
        timed = self._timed_export
        if not self._colour_set:
            if timed and not self._wait_for_depth(-1., self._WARMUP_S):
                return False
            self._apply_colour_selectors()
            self._colour_set = True
        if timed:
            pts_ms = self._export_index * 1000.0 / float(self._meta['fps_float'])
            r.set_video_time_ms(pts_ms)
        if self._ten_bits:
            from sylc.export_sdr import PLANE_SCALE
            uploaded = r.set_yuv_frame16(y, u, v, None, None, None, PLANE_SCALE)
        else:
            uploaded = r.set_yuv_frame(y, u, v)
        if uploaded is False or r.present(0) is False:
            raise RuntimeError('Depth preparation failed')
        if timed and not self._wait_for_depth(pts_ms, wait_s):
            return False
        if r.present(0) is False:
            raise RuntimeError('Stereo synthesis failed')
        if timed:
            fields = dict(x.split('=', 1) for x in r.synth3d_status().split() if '=' in x)
            gap = float(fields.get('pts_gap_ms', '-1'))
            if fields.get('state') != 'running' or not 0 <= gap <= 0.001:
                raise RuntimeError(f'Incorrect depth at export PTS {pts_ms:.3f} ms')
        self._export_index += 1
        return True

    def _range_preroll_s(self):
        raw = os.environ.get(self._RANGE_PREROLL_ENV)
        if raw is not None:
            try:
                value = float(raw)
            except ValueError:
                value = -1.0
            if value >= 0.0:        # also rejects NaN
                return value
        return self._RANGE_PREROLL_S

    def _range_frames(self):
        """The pictures of self.range, converted. The pre-roll pictures the
        reader hands out first are converted too and not read back."""
        import numpy as np
        m = self.metadata()
        w, h = m['width'], m['height']
        y_sz, c_sz = w * h, (w // 2) * (h // 2)
        if self._segments:
            reader = timed = None
            source = self._playlist_timed(m['src_frame_bytes'], preroll_s=self._range_preroll_s())
        else:
            reader = self._range_reader(m['src_frame_bytes'],
                                        preroll_s=self._range_preroll_s(),
                                        pix_fmt=m['src_pix_fmt'])
            timed = reader.frames()
            source = ((t, data, reader.in_range(t)) for t, data in timed)
        state = {'preroll': 0}
        sample = '<u2' if self._ten_bits else np.uint8

        def convert(data):
            buf = np.frombuffer(data, sample)
            y = buf[:y_sz].reshape(h, w)
            u = buf[y_sz:y_sz + c_sz].reshape(h // 2, w // 2)
            v = buf[y_sz + c_sz:].reshape(h // 2, w // 2)
            return self._synthesize(y, u, v, self._INFER_WAIT_S)

        def inside():
            for t, data, wanted in source:
                if self._cancel.is_set():
                    return
                if wanted:
                    yield t, data
                else:
                    convert(data)
                    state['preroll'] += 1

        try:
            for data in cfr_slots(inside(), 1.0 / float(m['fps_float'])):
                if self._cancel.is_set():
                    break
                if not convert(data):
                    break
                yield self._read_back()
        finally:
            source.close()
            if timed is not None:
                timed.close()
            logger.info('[EXPORT] synth3d range: %d pre-roll picture(s) converted '
                        'and not exported', state['preroll'])
            if reader is not None:
                self._range_done(reader)

    def _playlist_timed(self, frame_bytes, preroll_s=0.0):
        """(global time, picture, inside the range) of the playlist's
        windows, clip after clip, each read by the exact reader of lot 1 (the
        HDR -> SDR filter kept). Sets error / range_first_pts_s / last."""
        from sylc import export_playlist as xp
        m = self.metadata()
        frame_s = 1.0 / float(m['fps_float'])
        origins = {}

        def origin(path):
            if path not in origins:
                origins[path] = probe_time_origin(path, _ffprobe_path(), _NO_WINDOW,
                                                  video_stream=m['playlist_video_streams'][path])
            return origins[path]

        rng = self.range or ExportRange(0.0, None)
        try:
            windows = xp.windows(self._segments, lambda p: origin(p).video_start_s,
                                 rng.start_s, rng.end_s, frame_s)
        except xp.PlaylistError as e:
            self.error = str(e)
            return
        first = last = None
        tol = tolerance_s(frame_s)
        for k, w in enumerate(windows):
            # A window that reaches its segment's natural end is read to the
            # clip's end: a clip a picture shorter than its playlist entry
            # then leaves a hole the CFR slots hold, instead of failing.
            seg = self._segments[w.index]
            open_end = w.to_segment_end and not float(seg.get('trim_tail_s') or 0.0)
            reader = TimedFrameReader(
                ffmpeg=_ffmpeg_path(), path=w.path, frame_bytes=frame_bytes,
                video_stream=m['playlist_video_streams'][w.path],
                origin=origin(w.path), frame_s=frame_s,
                rng=ExportRange(w.local_start_s, None if open_end else w.local_end_s),
                preroll_s=preroll_s if k == 0 else 0.0,
                vf_prefix=(m.get('tonemap_filter') or _TONEMAP_FILTER) if m.get('tonemap') else '',
                seek=seek_enabled(),
                passthrough_args=ffmpeg_passthrough_args(_ffmpeg_path()),
                creationflags=_NO_WINDOW, cancel=self._cancel,
                on_proc=self._procs.append, pix_fmt=m['src_pix_fmt'])
            timed = reader.frames()
            try:
                for t, data in timed:
                    if self._cancel.is_set():
                        return
                    if open_end and t > w.local_end_s + tol:
                        break                   # past the segment's OUT
                    yield w.global_start_s + (t - w.local_start_s), data, reader.in_range(t)
            finally:
                timed.close()
            if reader.error:
                if not self._cancel.is_set():
                    self.error = f'segment {w.index + 1} ({os.path.basename(w.path)}): {reader.error}'
                return
            if first is None and reader.first_pts_s is not None:
                first = w.global_start_s + reader.first_pts_s - w.local_start_s
            if reader.last_pts_s is not None:
                last = w.global_start_s + reader.last_pts_s - w.local_start_s
            logger.info('[EXPORT] playlist segment %d (%s): %.3f .. %.3f s of the clip',
                        w.index + 1, os.path.basename(w.path), w.local_start_s, w.local_end_s)
        self.range_first_pts_s, self.range_last_pts_s = first, last

    def frames(self):
        if self.range is None and self._segments:
            self.range = ExportRange(0.0, None)     # a whole playlist: every window
        if self.range is not None:
            yield from self._range_frames()
            return
        import numpy as np
        m = self.metadata()
        w, h = m['width'], m['height']
        y_sz, c_sz = w * h, (w // 2) * (h // 2)
        fb_in = m['src_frame_bytes']
        sample = '<u2' if self._ten_bits else np.uint8
        max_frames = self.opts.get('max_frames')
        cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-i', self.path,
               '-map', f"0:v:{m.get('video_stream', 0)}"]
        if max_frames:
            cmd += ['-frames:v', str(int(max_frames))]
        if m.get('tonemap'):
            cmd += ['-vf', m.get('tonemap_filter') or _TONEMAP_FILTER]
        cmd += ['-f', 'rawvideo', '-pix_fmt', m['src_pix_fmt'], '-']
        logger.info('[EXPORT] synth3d decode: %s', ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, bufsize=0,
                                creationflags=_NO_WINDOW)
        self._procs.append(proc)
        err_tail = collections.deque(maxlen=32)
        drain = threading.Thread(target=_drain_stream, args=(proc.stderr, err_tail),
                                 daemon=True)
        drain.start()
        reached_eof = False
        torn_bytes = 0
        try:
            while not self._cancel.is_set():
                data = _read_exact(proc.stdout, fb_in)
                if len(data) < fb_in:
                    reached_eof = True
                    torn_bytes = len(data)
                    break
                buf = np.frombuffer(data, sample)
                y = buf[:y_sz].reshape(h, w)
                u = buf[y_sz:y_sz + c_sz].reshape(h // 2, w // 2)
                v = buf[y_sz + c_sz:].reshape(h // 2, w // 2)
                if not self._synthesize(y, u, v, self._INFER_WAIT_S):
                    break
                yield self._read_back()
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            if reached_eof and not self._cancel.is_set():
                rc = _wait_quiet(proc, 20)
                drain.join(timeout=2)
                tail = b''.join(err_tail).decode('utf-8', 'replace').strip()[-400:]
                if rc not in (0, None):
                    self.error = (f'ffmpeg decode of the source failed (rc={rc})'
                                  + (f': {tail}' if tail else ''))
                elif torn_bytes:
                    self.error = (f'source decode ended mid-frame ({torn_bytes} of '
                                  f'{fb_in} bytes) — truncated or corrupt'
                                  + (f': {tail}' if tail else ''))
            _kill(proc)

    def _read_back(self):
        """The six warped planes of the picture just synthesized -> the
        canvas the encoder reads (8-bit as before, or lot 1's picture modes)."""
        r = self._renderer
        return self._pack(*(r.synth3d_read_plane(k) for k in range(6)))

    def close(self):
        super().close()
        if self._renderer is not None:
            try:
                self._renderer.shutdown()
            except Exception:
                pass
            self._renderer = None
        if self._hwnd:
            try:
                import ctypes
                ctypes.windll.user32.DestroyWindow(self._hwnd)
            except Exception:
                pass
            self._hwnd = None


def build_adapter(desc, opts):
    kind = desc.get('kind')
    if kind == 'packed':
        return PackedAdapter(desc, opts)
    if kind == 'mvhevc':
        return MVHEVCAdapter(desc, opts)
    if kind == 'mvc':
        return MVCAdapter(desc, opts)
    if kind == 'synth3d':
        return Synth3DAdapter(desc, opts)
    raise ValueError(f'unknown source kind: {kind!r}')


# ---------------------------------------------------------------------------
# subprocess helpers
# ---------------------------------------------------------------------------
def _read_exact(pipe, n):
    """n bytes from the pipe, fewer only at its end. readinto one buffer per
    picture: pipe.read(k) allocates k bytes for every chunk the pipe hands
    over (64 KiB on Windows), however small -- ~190 allocations of what was
    left of a 10-bit 4K picture made a whole-film export ~7x slower."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = pipe.readinto(view[got:])
        if not k:
            break
        got += k
    view.release()
    return bytes(buf) if got == n else bytes(buf[:got])


def _drain_stream(stream, sink, chunk=1024):
    """Read `stream` to EOF into `sink` (a bounded deque). Runs on a daemon
    thread: an undrained stderr pipe fills its OS buffer and blocks the child
    forever, and we only ever want the tail of it anyway."""
    try:
        while True:
            data = stream.read(chunk)
            if not data:
                break
            sink.append(data)
    except Exception:
        pass


def _wait_quiet(proc, timeout_s):
    """proc.wait() bounded by `timeout_s`; returns the return code, or None if
    the process was still running when the deadline expired."""
    try:
        return proc.wait(timeout=timeout_s)
    except Exception:
        return None


def _kill(proc):
    """Terminate a child process without leaving a zombie."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
    except Exception:
        pass


# Audio codecs stream-copied into the .mov; everything else -> AAC transcode.
# Deliberately NOT ac3/eac3: QuickTime/MP4Box accept them in the container,
# but visionOS playback of AC-3 in .mov is unreliable -- a Vision Pro export
# that LOOKS complete can come back mute. AAC/ALAC are Apple-native and copy
# losslessly; Dolby tracks are forced through the AAC transcode instead.
_AUDIO_COPY = {'aac', 'alac'}
_AUDIO_ELEMENTARY = {'aac': ('adts', 'aac'), 'alac': ('ipod', 'm4a')}


# ===========================================================================
# The export job
# ===========================================================================
class MVHEVCExporter(QThread):
    """Background, cancellable MV-HEVC export job.

    Signals:
      progress(dict):       {step, mode, [frames_done, total_frames, fps, eta_s]}
                             — the reencode path's dicts carry frames/fps; the
                             EX-2b remux path's dicts are step-based only
                             (step in {probe, copy, audio, extracting, muxing,
                             validating, done} — no frames/fps, since x265
                             never runs on that path).
      exportFinished(str):  the output .mov path
      failed(str):          a short reason ('annule' on cancel)

    Attributes (readable after completion):
      mode: 'remux-tier1' | 'remux-tier2' | 'reencode' — which path was
            actually taken (EX-2b §2: Tier 1 container-copy, Tier 2
            extract+MP4Box, or Tier 3 = the unchanged reencode pipeline,
            reached directly for packed/mvc sources or as the remux
            fallback).
      layer_nal_counts: (vcl_total, vcl_layer_gt0) from Tier 2's dependent-
            view NAL-survival check, or None (Tier 1 / reencode don't count).

    NB: named `exportFinished` (not `finished`) — QThread already defines a
    `finished` signal (emitted when run() returns); shadowing it with a
    same-named custom Signal is a landmine for any future connect() (EX-4 and
    beyond) that means "the QThread itself finished" vs "the export finished".
    """
    progress = Signal(object)
    exportFinished = Signal(str)
    failed = Signal(str)

    def __init__(self, source_desc, out_path, opts=None, parent=None):
        super().__init__(parent)
        self.source_desc = dict(source_desc)
        self.out_path = out_path
        self.opts = dict(opts or {})
        # The range of the film to export (sylc.export_range), None for the
        # whole film. A range that makes no sense is refused here, before any
        # thread or tool is started (ValueError).
        self.range = ExportRange.from_opts(self.opts)
        # Timeline seconds of the first / last picture of an exported range.
        self.range_first_pts_s = None
        self.range_last_pts_s = None
        self._cancelled = threading.Event()
        self._workdir = None
        self._adapter = None
        self._procs = []            # x265 / mp4box handles for cancel()
        self._proc_lock = threading.Lock()
        # EX-2b: reported outcome ('remux-tier1'|'remux-tier2'|'reencode') and,
        # for Tier 2, the layer-NAL survival counts (vcl_total, vcl_layer_gt0).
        self.mode = None
        self.layer_nal_counts = None
        # Why a requested direct copy of a range was given up for a re-encode
        # (None while the copy was not given up).
        self.copy_fallback_reason = None
        # HDR export: 'hdr' / 'sdr' for an HDR source once decided, None for SDR
        self.picture = None
        self._src_hdr = None
        self._src_meta = None
        self._remux_failure = None      # why the whole-film copy could not be made
        # Readable after completion. audio_status is 'copy'/'transcode->aac'/
        # 'none'/'failed' — 'failed' used to be a log line only, so a movie
        # could come back silent with the export still reported as a success.
        self.audio_status = None
        self.audio_error = None
        self.frames_done = 0
        self.frames_expected = 0
        self._frames_done = 0
        self._total = 0
        self._x265_log = collections.deque(maxlen=64)
        self._x265_fps = 0.0

    # ---- public API ----
    def cancel(self):
        self._cancelled.set()
        if self._adapter is not None:
            try:
                self._adapter.cancel()
            except Exception:
                pass
        with self._proc_lock:
            for p in list(self._procs):
                _kill(p)

    # ---- preset resolution ----
    def _preset_crf(self):
        preset = self.opts.get('preset')
        crf = self.opts.get('crf')
        if preset and crf is not None:
            return str(preset), str(crf)
        q = self.opts.get('quality', 'quality')
        if q == 'fast':
            return 'medium', '23'
        return 'slow', '20'          # default = quality (EX-1 slow/crf20)

    def _register(self, proc):
        with self._proc_lock:
            self._procs.append(proc)
        return proc

    # ---- QThread entry ----
    def run(self):
        try:
            self._run_pipeline()
        except _Cancelled:
            self._purge()
            self.failed.emit('annule')
        except Exception as e:
            logger.exception('[EXPORT] pipeline failed')
            self._purge()
            self.failed.emit(str(e))

    def _ck(self):
        if self._cancelled.is_set():
            raise _Cancelled()

    # ---- free-space preflight -------------------------------------------
    # Running out of disk used to surface as whatever cryptic thing the stage
    # in flight happened to raise, potentially an hour into an encode. Where
    # the requirement is actually KNOWN (the remux tiers stage a verbatim copy
    # of the source) we check it exactly; for a re-encode, whose output size
    # is genuinely unpredictable, we only assert a floor — enough to catch a
    # full volume up front without inventing a bitrate model.
    _REENCODE_FLOOR = 512 * 1024 * 1024

    @staticmethod
    def _require_free(path, need_bytes, label):
        try:
            free = shutil.disk_usage(path).free
        except OSError:
            return          # unknown -> never block an export on a guess
        if free < need_bytes:
            raise RuntimeError(tr(
                'not enough free space in the {label} ({path}): '
                '{free:.2f} GiB available, ~{needed:.2f} GiB needed',
                label=label, path=path, free=free / (1 << 30), needed=need_bytes / (1 << 30)))

    def _source_bytes(self):
        total = 0
        for key in ('path', 'dep_path'):
            p = self.source_desc.get(key)
            try:
                if p and os.path.isfile(p):
                    total += os.path.getsize(p)
            except OSError:
                pass
        return total

    def _preflight_space(self):
        src_size = self._source_bytes()
        remux = (self.source_desc.get('kind') == 'mvhevc'
                 and not self.opts.get('force_reencode')
                 and self.range is None        # a range is always re-encoded
                 # an HDR film asked in SDR is converted, never copied
                 and not (self.opts.get('picture') == 'sdr' and self._source_hdr()))
        if remux:
            # Tier 1 stages a full copy in the workdir, plus a second full-size
            # file when the audio has to be transcoded; the destination then
            # receives one more copy.
            need_work, need_dest = int(src_size * 2.05), int(src_size * 1.05)
        else:
            need_work = need_dest = self._REENCODE_FLOOR
        self._require_free(self._workdir, need_work, tr('temporary working folder'))
        dest_dir = os.path.dirname(os.path.abspath(self.out_path)) or '.'
        os.makedirs(dest_dir, exist_ok=True)
        self._require_free(dest_dir, need_dest, tr('destination folder'))

    def _run_pipeline(self):
        if not tools_available():
            raise RuntimeError(tr('required tool missing (x265/mp4box/ffmpeg/ffprobe)'))
        self._workdir = tempfile.mkdtemp(prefix='sylc_mvhevc_')
        try:
            self._preflight_space()
            # A bitstream/container copy preserves the source eye mapping byte for
            # byte.  If the caller explicitly requests right-first/manual swapping,
            # only the decoded re-encode path can normalize view 0 to the left eye.
            eye_swap_requested = effective_view_swap(
                self.source_desc.get('eye_order'),
                self.source_desc.get('swap_eyes'),
                self.opts.get('swap_eyes'))
            # An HDR source asked in SDR is converted: no copy path keeps it.
            to_sdr = (self.opts.get('picture') == 'sdr'
                      and self.source_desc.get('kind') == 'mvhevc' and self._source_hdr())
            if self.source_desc.get('kind') == 'mvhevc' and self._source_hdr():
                self.picture = 'sdr' if to_sdr else 'hdr'
            if to_sdr:
                logger.info('[EXPORT] HDR source asked in SDR -> converted and re-encoded '
                            '(a copy would keep it HDR)')
            if self.range is not None:
                # A range is cut on exact pictures; the container copy paths
                # cut on whole GOPs, so a range never takes them. The direct
                # copy of a range (`range_copy`, lot 3) copies the samples
                # between two cut points of the file; when it cannot, the
                # same range is re-encoded (never an HDR source).
                if self.opts.get('range_copy') and not to_sdr:
                    self._ck()
                    if self._attempt_range_copy(eye_swap_requested):
                        return
                logger.info('[EXPORT] range requested -> reencode (%s .. %s s)',
                            self.range.start_s, self.range.end_s)
            elif (self.source_desc.get('kind') == 'mvhevc'
                    and not self.opts.get('force_reencode')
                    and not eye_swap_requested and not to_sdr):
                self._ck()
                if self._attempt_remux():
                    return
                if self._remux_failure:
                    # said, never silent: the menu promised a copy
                    self._copy_fallback(self._remux_failure, scope='film')
            elif self.source_desc.get('kind') == 'mvhevc' and eye_swap_requested:
                logger.info(
                    '[EXPORT] MV-HEVC eye swap requested -> reencode required '
                    '(remux would preserve the original mapping)')
            self._run_reencode()
        finally:
            if self._adapter is not None:
                try:
                    self._adapter.close()
                except Exception:
                    pass
                self._adapter = None
            self._purge()

    # ---- EX-2b remux fast-path: Tier 1 (container copy) / Tier 2 (ES extract
    # + MP4Box) — never re-encode when a copy suffices. Returns True iff a
    # remux tier completed successfully (exportFinished already emitted);
    # False means "fall through to the unchanged reencode path" (Tier 3), with
    # the reason logged per spec §2: "[EXPORT] remux impossible (<reason>) ->
    # reencodage". A cancellation is NOT swallowed here — it propagates so
    # run() reports failed('annule') instead of silently reencoding. ----
    def _attempt_remux(self):
        path = self.source_desc['path']
        try:
            probe = probe_mv_hevc_container(path)
        except Exception as e:
            logger.warning('[EXPORT] remux impossible (box-probe failed: %s) -> reencodage', e)
            self._remux_failure = f'box probe failed: {e}'
            return False
        self._ck()
        mode = 'remux-tier1' if probe['conformant'] else 'remux-tier2'
        self.mode = mode
        logger.info('[EXPORT] mv-hevc source probe: %s -> attempting %s', probe, mode)
        try:
            if probe['conformant']:
                tmp_mov = self._remux_tier1(probe)
            else:
                tmp_mov = self._remux_tier2(probe)
            self._finalize(tmp_mov, mode)
            return True
        except _Cancelled:
            raise
        except Exception as e:
            logger.warning('[EXPORT] remux impossible (%s) -> reencodage', e)
            self._remux_failure = str(e) or type(e).__name__
            self.mode = None
            self.layer_nal_counts = None
            return False

    # ---- lot 3: direct copy of a range (export_range_copy) ----------------
    # Returns True when the copy finished (exportFinished emitted); False when
    # the range is to be re-encoded instead, the reason in
    # copy_fallback_reason, the log and a 'fallback' progress message. A
    # cancellation propagates; so does a lack of room (a re-encode would need
    # it too); an HDR source is never re-encoded: its failure is announced.
    def _attempt_range_copy(self, eye_swap_requested):
        from sylc import export_range_copy as xc
        src = self.source_desc['path']
        if self.source_desc.get('kind') != 'mvhevc':
            return self._copy_fallback('direct copy of a range applies to MV-HEVC sources only')
        if not xc.copy_allowed():
            return self._copy_fallback(f'direct copy is turned off ({xc.COPY_ENV}=0)')
        hdr = None
        cut = os.path.join(self._workdir, 'range_cut.mov')
        try:
            meta = probe_metadata(src)
            hdr = _hdr_transfer(meta)
            origin = probe_time_origin(src, _ffprobe_path(), _NO_WINDOW,
                                       video_stream=int(meta.get('video_stream') or 0))
            meta['format_start_s'] = origin.format_start_s
            meta['video_start_s'] = origin.video_start_s
            if eye_swap_requested:
                raise xc.CopyUnavailable('swapping the eyes needs the pictures re-encoded')
            track, points = xc.track_and_points(src, check_cancel=self._ck)
            plan = xc.plan_copy(track, points, self.range)
            mode = 'range-copy' if track.conformant else 'range-copy-tier2'
        except _Cancelled:
            raise
        except Exception as e:
            return self._copy_failed(e, hdr)
        # Room, refused before a byte is copied. B: the pictures, A: the
        # sound (decoded to AAC 384 kb/s, or ALAC up to ~1.2 MB/s). Peak in
        # the working folder: the cut and the assembled file during the mux
        # (2B + A), then the assembled file and the vexu rewrite once the
        # cut is gone (2B + 2A); the elementary-stream chain holds the cut,
        # the stream and its mux at once (3B + A). One more copy of the
        # file at the destination (a move across volumes copies it).
        B = plan.bytes
        codec = meta.get('audio_codec')
        A = 0 if not codec else int(plan.span_s * (1_200_000 if codec == 'alac' else 53_000))
        peak = 2 * B + 2 * A if mode == 'range-copy' else 3 * B + 2 * A
        self._require_free(self._workdir, int(peak * 1.05), tr('temporary working folder'))
        dest_dir = os.path.dirname(os.path.abspath(self.out_path)) or '.'
        os.makedirs(dest_dir, exist_ok=True)
        self._require_free(dest_dir, int((B + A) * 1.05), tr('destination folder'))
        logger.info('[EXPORT] range copy (%s): %d pictures, %.6f .. %.6f s, %d bytes',
                    mode, plan.pictures, plan.first_s, plan.last_s, plan.bytes)
        self.mode = mode
        try:
            hashes = self._write_range_cut(xc, track, plan, cut, mode)
            self._ck()
            audio = self._extract_audio(meta, mode=mode, entry_s=plan.first_s,
                                        span_s=plan.span_s)
            self._ck()
            if track.conformant:
                out = self._mux_range_copy(cut, audio, mode, track.movie_timescale)
                if out != cut:
                    os.remove(cut)
                    if plan.trimmed_tail:
                        xc.restore_cut_duration(out, plan.span_s)
                self._ck()
                xc.restore_sample_entry(out, track.entry)
                if xc.verify_allowed():
                    self._emit_step('validating', mode)
                    xc.verify_copy(out, plan, hashes, self._cancelled.is_set)
            else:
                out = self._remux_tier2(None, src=cut, mode=mode, audio=audio)
                if plan.trimmed_tail:
                    xc.restore_cut_duration(out, plan.span_s)
                for done_with in (cut, os.path.join(self._workdir, 'tier2_video.hevc')):
                    if os.path.exists(done_with):
                        os.remove(done_with)
            self._ck()
            self.range_first_pts_s, self.range_last_pts_s = plan.first_s, plan.last_s
            self._finalize(out, mode, done_extra={'pictures': plan.pictures})
            return True
        except xc.Cancelled:
            raise _Cancelled() from None
        except _Cancelled:
            raise
        except Exception as e:
            return self._copy_failed(e, hdr)

    def _source_hdr(self):
        """The source's HDR transfer ('smpte2084' / 'arib-std-b67') or None,
        read once; None when it cannot be read (the adapter will say why)."""
        if self._src_hdr is None:
            try:
                self._src_meta = probe_metadata(self.source_desc['path'])
                self._src_hdr = _hdr_transfer(self._src_meta) or ''
            except Exception:
                self._src_meta, self._src_hdr = None, ''
        return self._src_hdr or None

    def _hdr_reencode_refusal(self):
        """Why an HDR source cannot be re-encoded in HDR here, or None."""
        from sylc import nvenc_mvhevc as nv
        if self._src_meta and dv_without_base(self._src_meta):
            return tr('this Dolby Vision source has no HDR10 or HLG base layer')
        if not nv.allowed():
            return tr('re-encoding in HDR is turned off ({setting}=0)', setting=nv.ENV)
        ok, why = nv.available()
        return None if ok else tr('keeping HDR when re-encoding needs an NVIDIA GPU that '
                                  'encodes two-view HEVC in 10 bits ({why})', why=why)

    def _copy_fallback(self, reason, scope='range'):
        self.copy_fallback_reason = reason
        logger.warning('[EXPORT] %s copy impossible (%s) -> reencode', scope, reason)
        self.progress.emit({'step': 'fallback', 'mode': 'reencode', 'reason': reason,
                            'scope': scope})
        return False

    def _copy_failed(self, error, hdr):
        reason = str(error) or type(error).__name__
        if _storage_failure(error):
            raise error
        if hdr:
            self._source_hdr()
            refusal = self._hdr_reencode_refusal()
            if refusal:
                raise RuntimeError(tr('direct copy of the range failed ({reason}) and this '
                                      'HDR source cannot be re-encoded in HDR here: {refusal}',
                                      reason=reason, refusal=refusal)) from error
        # Anything else -- a refused cut, a check of the copied file (ours or
        # our decoder's), a tool that failed -- gives the range to the re-encode.
        self.mode = None
        self.layer_nal_counts = None
        self.audio_status = None
        self.audio_error = None
        self.range_first_pts_s = self.range_last_pts_s = None
        for name in os.listdir(self._workdir):          # leave the room to the re-encode
            try:
                os.remove(os.path.join(self._workdir, name))
            except OSError:
                pass
        return self._copy_fallback(reason)

    def _write_range_cut(self, xc, track, plan, cut, mode):
        last = [0.0]

        def progress(done, total):
            now = time.monotonic()
            if done >= total or now - last[0] >= 0.25:
                last[0] = now
                self.progress.emit({'step': 'copy', 'mode': mode,
                                    'bytes_done': done, 'bytes_total': total})
        try:
            return xc.write_cut(track, plan, cut, self._cancelled.is_set, progress)
        except xc.Cancelled:
            raise _Cancelled() from None

    def _mux_range_copy(self, cut, audio, mode, movie_timescale):
        """Mux the cut video with its audio, retaining the edit's time base."""
        if not audio:
            return cut
        self._emit_step('muxing', mode)
        out = os.path.join(self._workdir, 'range_copy.mov')
        cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-y', '-i', cut, '-i', audio,
               '-map', '0:v:0', '-map', '1:a:0', '-c', 'copy', '-tag:v', 'hvc1',
               '-use_editlist', '1', '-movie_timescale', str(movie_timescale), '-f', 'mov', out]
        logger.info('[EXPORT] range copy mux: %s', ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                creationflags=_NO_WINDOW)
        self._register(proc)
        _, err = proc.communicate()
        if self._cancelled.is_set():
            raise _Cancelled()
        if proc.returncode != 0 or not (os.path.isfile(out) and os.path.getsize(out) > 0):
            raise RuntimeError(f'range copy mux failed (rc={proc.returncode}): '
                               f'{(err or b"").decode("utf-8", "replace")[-400:]}')
        return out

    def _emit_step(self, step, mode):
        self.progress.emit({'step': step, 'mode': mode})

    def _copy_cancelable(self, src, dst):
        """Chunked, cancellation-aware file copy (Tier 1's "temp-then-atomic-
        move" copy stage): a single blocking shutil.copy2() can't be
        interrupted by cancel() on a multi-GB source, so this checks
        self._cancelled between chunks instead. `_copy_chunk_bytes`/
        `_copy_delay_s` are test-only knobs (default 8 MiB / no delay —
        negligible overhead vs. shutil.copy2 in production)."""
        chunk_bytes = int(self.opts.get('_copy_chunk_bytes') or (8 * 1024 * 1024))
        delay_s = float(self.opts.get('_copy_delay_s') or 0.0)
        with open(src, 'rb') as fin, open(dst, 'wb') as fout:
            while True:
                if self._cancelled.is_set():
                    raise _Cancelled()
                buf = fin.read(chunk_bytes)
                if not buf:
                    break
                fout.write(buf)
                if delay_s:
                    time.sleep(delay_s)
        try:
            shutil.copystat(src, dst)
        except Exception:
            pass

    # ---- Tier 1: source container already hvc1+hvcC+lhvC-conformant ----
    def _remux_tier1(self, probe):
        src = self.source_desc['path']
        self._emit_step('copy', 'remux-tier1')
        ext = os.path.splitext(src)[1] or '.mp4'
        tmp_copy = os.path.join(self._workdir, 'tier1_copy' + ext)
        self._copy_cancelable(src, tmp_copy)
        self._ck()

        meta = probe_metadata(src)
        codec = meta.get('audio_codec')
        if not codec or codec in _AUDIO_COPY:
            # No audio, or already QuickTime-safe: the verbatim copy IS the
            # Tier-1 output — untouched bytes, hvcC/lhvC guaranteed intact.
            self.audio_status = 'none' if not codec else 'copy'
            return tmp_copy

        # Audio needs transcoding (TrueHD/DTS/...). A `-c:v copy` ffmpeg remux
        # of an ALREADY-conformant hvc1+hvcC+lhvC container preserves hvcC/
        # lhvC byte-for-byte (EX-2b finding — see module docstring); this is
        # NOT the EX-1 "ffmpeg can't write lhvC" case (that was building hvc1
        # from a bare ES). Re-probed below regardless, belt-and-braces.
        self._emit_step('audio', 'remux-tier1')
        out_mov = os.path.join(self._workdir, 'tier1_remux.mov')
        cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-y', '-i', tmp_copy,
               '-map', '0:v:0', '-map', '0:a:0', '-c:v', 'copy',
               '-c:a', 'aac', '-b:a', '384k', '-f', 'mp4', '-tag:v', 'hvc1', out_mov]
        logger.info('[EXPORT] tier1 audio remux: %s', ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                creationflags=_NO_WINDOW)
        self._register(proc)
        _, err = proc.communicate()
        if self._cancelled.is_set():
            raise _Cancelled()
        if proc.returncode != 0 or not (os.path.isfile(out_mov) and os.path.getsize(out_mov) > 0):
            raise RuntimeError(f'tier-1 audio remux failed (rc={proc.returncode}): '
                               f'{(err or b"").decode("utf-8", "replace")[-400:]}')
        p2 = probe_mv_hevc_container(out_mov)
        if not (p2['has_hvcC'] and p2['has_lhvC']):
            raise RuntimeError('tier-1 audio remux dropped hvcC/lhvC')
        self.audio_status = 'transcode->aac'
        return out_mov

    # ---- Tier 2: extract the video ES (layer NALs intact) -> MP4Box mux ----
    def _remux_tier2(self, probe, src=None, mode='remux-tier2', audio=_UNSET):
        """`src`: the file whose video is extracted (default: the source);
        `audio` given: the sound already prepared, none extracted here."""
        meta = probe_metadata(self.source_desc['path'])
        src = src or self.source_desc['path']

        self._emit_step('extracting', mode)
        hevc_path = os.path.join(self._workdir, 'tier2_video.hevc')
        cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-y', '-i', src,
               '-map', '0:v:0', '-c:v', 'copy', '-bsf:v', 'hevc_mp4toannexb',
               '-f', 'hevc', hevc_path]
        logger.info('[EXPORT] tier2 ES extraction: %s', ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                creationflags=_NO_WINDOW)
        self._register(proc)
        _, err = proc.communicate()
        if self._cancelled.is_set():
            raise _Cancelled()
        if proc.returncode != 0 or not (os.path.isfile(hevc_path) and os.path.getsize(hevc_path) > 0):
            raise RuntimeError(f'tier-2 ES extraction failed (rc={proc.returncode}): '
                               f'{(err or b"").decode("utf-8", "replace")[-400:]}')

        vcl_total, vcl_layer1 = _count_layer_nals(hevc_path)
        self.layer_nal_counts = (vcl_total, vcl_layer1)
        if vcl_total <= 0:
            raise _IncompatibleVideo('tier-2 extraction produced no VCL NALs')
        ratio = vcl_layer1 / vcl_total
        if ratio < 0.35:      # expect ~0.5 (base+dependent view); generous floor
            raise _IncompatibleVideo(f'tier-2 layer-NAL survival check failed: '
                                     f'{vcl_layer1}/{vcl_total} ({ratio:.2f}) — dependent view lost')

        if audio is _UNSET:
            audio = self._extract_audio(meta, mode=mode)
        self._ck()

        self._emit_step('muxing', mode)
        tmp_mov = os.path.join(self._workdir, 'tier2_mux.mov')
        vspec = '%s:fps=%s:%s' % (hevc_path.replace('\\', '/'), meta['fps_str'],
                                  _colr_spec(meta))
        cmd = [MP4BOX, '-add', vspec]
        if audio:
            cmd += ['-add', audio.replace('\\', '/')]
        cmd += ['-new', tmp_mov]
        logger.info('[EXPORT] tier2 mp4box: %s', ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=_NO_WINDOW)
        self._register(proc)
        out, _ = proc.communicate()
        if self._cancelled.is_set():
            raise _Cancelled()
        log = (out or b'').decode('utf-8', 'replace')
        if proc.returncode != 0 or not (os.path.isfile(tmp_mov) and os.path.getsize(tmp_mov) > 0):
            raise RuntimeError(f'tier-2 MP4Box mux failed (rc={proc.returncode})\n{log[-800:]}')
        return tmp_mov

    # ---- shared tail: inject vexu -> validate -> atomic move -> emit ----
    def _finalize(self, tmp_mov, mode, done_extra=None):
        # Task EX-3: lazy import breaks the circular reference (vexu_injector
        # imports box-walker helpers FROM this module) -- by the time
        # _finalize() actually runs, mvhevc_exporter is already fully loaded.
        # Runs for EVERY tier (reencode, remux-tier1, remux-tier2): this is
        # the single shared tail all three funnel through. Idempotent if the
        # source already carried vexu (Tier 1 copying an already-conformant
        # file with a vexu box, e.g. the reference sample -- no-op).
        from sylc.vexu_injector import inject_vexu
        inject_vexu(tmp_mov, **self._vexu_kwargs())
        self._validate(tmp_mov, mode)
        self._ck()
        self.mode = mode
        dst_dir = os.path.dirname(os.path.abspath(self.out_path)) or '.'
        os.makedirs(dst_dir, exist_ok=True)
        # Publish atomically. The old sequence was remove(out_path) then
        # move(tmp) — which destroys the user's existing file FIRST and leaves
        # them with nothing at all if the move then fails (full disk, the file
        # open in a player, a network target going away). Staging beside the
        # destination and swapping with os.replace() means the previous file
        # survives every failure, and no reader can ever observe a half-written
        # .mov at the final path.
        try:
            self._ck()
            os.replace(tmp_mov, self.out_path)
        except OSError as e:
            if e.errno != errno.EXDEV and getattr(e, 'winerror', None) != 17:
                raise
            fd, staged = tempfile.mkstemp(suffix='.sylc-part', dir=dst_dir)
            os.close(fd)
            try:
                self._copy_cancelable(tmp_mov, staged)
                self._ck()
                os.replace(staged, self.out_path)
            finally:
                try:
                    os.remove(staged)
                except FileNotFoundError:
                    pass
        logger.info('[EXPORT] mode=%s audio=%s output=%s', mode, self.audio_status,
                    self.out_path)
        payload = {'step': 'done', 'mode': mode, 'audio_status': self.audio_status}
        if done_extra:
            payload.update(done_extra)
        self.progress.emit(payload)
        self.exportFinished.emit(self.out_path)

    def _vexu_kwargs(self):
        """vexu parameters for this job. Defaults write the spatial profile;
        `vexu_minimal` restores the reference-exact 78-byte box, and the two
        geometry values are overridable because they are conventions (no
        Blu-ray/packed source carries a real rig baseline or lens FOV)."""
        from sylc import vexu_injector as vx
        if self.opts.get('vexu_minimal'):
            return {'baseline_um': None, 'hfov_mdeg': None, 'projection': None}
        return {
            'baseline_um': self.opts.get('baseline_um', vx.DEFAULT_BASELINE_UM),
            'hfov_mdeg': self.opts.get('hfov_mdeg', vx.DEFAULT_HFOV_MDEG),
            'projection': vx.PROJECTION_RECTANGULAR,
        }

    # ---- Tier 3 / default: the UNCHANGED reencode pipeline (adapter -> x265
    # -> audio -> MP4Box), reached directly for packed/mvc sources, or as the
    # fallback when the remux attempt above failed or its validation did ----
    def _run_reencode(self):
        self.mode = 'reencode'
        self._adapter = build_adapter(self.source_desc, self.opts)
        if self.range is not None and not self._adapter.supports_range:
            # Refused before any probe or decode: an adapter that ignores the
            # range would export the whole film under the range's name.
            raise RuntimeError(
                'range export is not available for this kind of source yet '
                f"(kind={self.source_desc.get('kind')})")
        meta = self._adapter.metadata()
        if meta.get('hdr_transfer'):
            # what the adapter made of an HDR source, for the validation
            # (10 bits and the transfer kept, or 8-bit SDR) and the caller
            self._src_hdr = meta['hdr_transfer']
            self.picture = 'hdr' if meta.get('hdr_encode') == 'nvenc' else 'sdr'
        self._ck()
        self._adapter.open()
        self._ck()

        hevc = os.path.join(self._workdir, 'video.hevc')
        self._encode(meta, hevc)
        self._ck()

        audio = self._extract_audio(meta)
        self._ck()

        tmp_mov = os.path.join(self._workdir, 'out.mov')
        self._mux(meta, hevc, audio, tmp_mov)
        self._ck()

        self._finalize(tmp_mov, 'reencode',
                       {'frames_done': self._frames_done, 'total_frames': self._total,
                        'fps': 0.0, 'eta_s': 0})

    # ---- stage 2: x265 multiview encode over a STDIN pipe ----
    def _encode(self, meta, out_hevc):
        preset, crf = self._preset_crf()
        cfg = os.path.join(self._workdir, 'mv.cfg')
        with open(cfg, 'w') as f:
            f.write('--num-views 2\n--format %d\n--input "-"\n' % meta['format'])
        # GOP discipline for Vision Pro scrubbing: x265's defaults are a 250-
        # frame keyint (>10s at 24fps) with open GOPs -- every seek then costs
        # up to 10s of decode from the previous IDR, and open-GOP leading
        # pictures reference across the cut. A 2-second closed-GOP cap
        # (keyint + no-open-gop) is what the reference spatial workflows use;
        # the bitrate cost at these CRFs is marginal.
        #
        # --min-keyint MUST be 1, never pinned to keyint: any scene cut the
        # lookahead marks but is not allowed to promote to a keyframe trips
        # an x265 --num-views bug where layer 1 (the right eye) encodes
        # against a broken reference from the suppressed cut until the next
        # IDR (heavy view-1-only macroblocking; view 0 stays clean). Even
        # the default auto min-keyint suppresses a cut landing right after
        # a forced IDR and reproduces it. With min-keyint 1 every detected
        # cut becomes a both-layer-aligned IDR_N_LP and the encode is
        # artifact-free (A/B-proven per burst on real scene-cut content).
        fpsf = float(meta.get('fps_float') or 24.0)
        keyint = max(24, int(round(2.0 * fpsf)))
        nvenc = meta.get('hdr_encode') == 'nvenc'
        if nvenc:
            return self._encode_frames(meta, out_hevc, keyint, nvenc=True)
        cmd = [X265, '--multiview-config', cfg, '--num-views', '2',
               '--input-res', f"{meta['per_view_w']}x{meta['per_view_h']}",
               '--fps', meta['fps_str'], '--input-csp', 'i420', '--input-depth', '8',
               '--profile', 'main',
               '--keyint', str(keyint), '--min-keyint', '1',
               '--no-open-gop',
               '--colorprim', meta['colorprim'], '--transfer', meta['transfer'],
               '--colormatrix', meta['colormatrix'],
               '--range', 'full' if meta['range_full'] else 'limited',
               '--preset', preset, '--crf', crf, '--output', out_hevc]
        return self._encode_frames(meta, out_hevc, keyint, cmd=cmd)

    def _encode_frames(self, meta, out_hevc, keyint, cmd=None, nvenc=False):
        """Feed the adapter's canvases to the encoder: x265 (8 bits, `cmd`),
        or the NVENC two-view tool (10 bits, HDR export) whose stream then
        gets its second layer declared as Apple's profile reads it."""
        encoder = 'x265'
        nvenc_raw = None
        if nvenc:
            from sylc import hevc_layers
            from sylc import nvenc_mvhevc as nv
            encoder = 'NVENC'
            nvenc_raw = out_hevc + '.nvenc'
            cmd = nv.command(
                meta['per_view_w'], meta['per_view_h'], meta['fps_str'], nvenc_raw,
                preset='fast' if self.opts.get('quality') == 'fast' else 'quality',
                transfer=meta.get('src_hdr_kind') or 'pq',
                primaries=_CICP_PRIM.get(meta.get('colorprim'), 9),
                matrix=_CICP_MATRIX.get(meta.get('colormatrix'), 9),
                full_range=bool(meta.get('range_full')), mastering=meta.get('mastering'),
                max_cll=meta.get('max_cll'), max_fall=meta.get('max_fall'), keyint=keyint)
        logger.info('[EXPORT] %s: %s', encoder, ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, bufsize=0, creationflags=_NO_WINDOW)
        self._register(proc)

        # total frames (best-effort, for ETA); capped by max_frames
        max_frames = self.opts.get('max_frames')
        total = meta.get('nb_frames') or 0
        if not total and meta.get('duration_s') and meta.get('fps_float'):
            total = int(round(meta['duration_s'] * meta['fps_float']))
        if self.range is not None:
            # The range, not the film: a closed range has an exact picture
            # count, an open end runs to the last picture of the source.
            total = self.range.expected_frames(
                float(meta.get('fps_float') or 24.0), meta.get('duration_s'))
        if max_frames:
            total = min(total, max_frames) if total else max_frames
        self._total = total or 0
        logger.info(
            '[EXPORT] progress estimate: total_frames=%d nb_frames=%s '
            'duration=%.3fs fps=%.6f max_frames=%s',
            self._total, meta.get('nb_frames') or 0,
            float(meta.get('duration_s') or 0.0),
            float(meta.get('fps_float') or 0.0), max_frames)

        # drain x265 stderr on a side thread (avoids pipe-buffer deadlock +
        # captures log). BOUNDED: x265 emits a progress line per update, which
        # over a feature-length encode is tens of MB we would otherwise hold in
        # memory for the sake of the last 800 characters.
        self._x265_log = collections.deque(maxlen=64)
        self._x265_fps = 0.0
        rd = threading.Thread(target=self._read_x265_stderr, args=(proc,), daemon=True)
        rd.start()

        self._frames_done = 0
        self.progress.emit({
            'step': 'encoding', 'mode': self.mode, 'encoder': encoder,
            'frames_done': 0, 'total_frames': self._total,
            'fps': 0.0, 'eta_s': -1,
        })
        fb = meta['frame_bytes'] * (2 if nvenc else 1)       # 10-bit samples: two bytes
        t0 = time.monotonic()
        last_emit = 0.0
        broken = False
        try:
            for frame in self._adapter.frames():
                if self._cancelled.is_set():
                    break
                if len(frame) != fb:
                    raise RuntimeError(f'adapter frame size {len(frame)} != {fb}')
                try:
                    proc.stdin.write(frame)
                except (BrokenPipeError, OSError):
                    broken = True
                    break
                self._frames_done += 1
                now = time.monotonic()
                if now - last_emit >= 0.2:
                    last_emit = now
                    el = now - t0
                    fps = self._x265_fps or (self._frames_done / el if el > 0 else 0.0)
                    eta = ((self._total - self._frames_done) / fps
                           if fps > 0 and self._total else -1)
                    self.progress.emit({'step': 'encoding', 'mode': self.mode, 'encoder': encoder,
                                        'frames_done': self._frames_done,
                                        'total_frames': self._total, 'fps': round(fps, 2),
                                        'eta_s': int(eta) if eta >= 0 else -1})
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
        rc = self._wait_bounded(proc)
        rd.join(timeout=2)
        if self._cancelled.is_set():
            raise _Cancelled()
        log = ''.join(self._x265_log)
        written = nvenc_raw or out_hevc
        if broken or rc != 0 or not (os.path.isfile(written) and os.path.getsize(written) > 0):
            raise RuntimeError(f'{encoder} failed (rc={rc}, frames={self._frames_done})\n{log[-800:]}')
        if nvenc:
            try:
                n = hevc_layers.fix_secondary_profile(nvenc_raw, out_hevc, 10,
                                                      cancelled=self._cancelled.is_set)
            except hevc_layers.Cancelled:
                raise _Cancelled() from None
            os.remove(nvenc_raw)
            logger.info('[EXPORT] NVENC stream: second layer declared Multiview Main10 '
                        '(%d parameter set(s))', n)
        # The encoder is happy — but the SOURCE side may have died quietly.
        # Checked BEFORE the frame-count check: when the decoder failed outright
        # its own message ("ffmpeg decode of the source failed (rc=...)") tells
        # the user what went wrong, where "adapter produced no frames" only
        # tells them something did.
        adapter_error = getattr(self._adapter, 'error', None)
        if adapter_error:
            raise RuntimeError(f'source decode failed after {self._frames_done} '
                               f'frame(s): {adapter_error}')
        if self._frames_done <= 0:
            if self.range is not None:
                raise RuntimeError('range export produced no picture in the range')
            raise RuntimeError('adapter produced no frames')
        self._check_completeness(max_frames)
        self.range_first_pts_s = getattr(self._adapter, 'range_first_pts_s', None)
        self.range_last_pts_s = getattr(self._adapter, 'range_last_pts_s', None)
        self.frames_done = self._frames_done
        self.frames_expected = self._total
        self.progress.emit({'step': 'encoded', 'mode': self.mode, 'encoder': encoder, 'frames_done': self._frames_done,
                            'total_frames': self._total, 'fps': round(self._x265_fps, 2),
                            'eta_s': 0})

    def _check_completeness(self, max_frames):
        """Refuse an export that is silently far shorter than its source.

        The precise detector for a dead decoder is the adapter's own error
        (ffmpeg return code); this is the net under it, covering the adapters
        that decode in-process (MV-HEVC, MVC) and have no return code to read.

        Deliberately two-tier, because the reference itself is only as good as
        the container's metadata: a GROSS shortfall (<90%) is a hard failure —
        no legitimate source loses a tenth of its frames — while anything above
        that is only logged, so a slightly-wrong nb_frames or a DPB tail of a
        few frames can never block a good export."""
        if max_frames:
            return                       # deliberate slice (preview / tests)
        if self.range is not None and self.range.end_s is not None:
            # The 90 % rule measures against an estimate of the film's length.
            # A closed range needs no estimate: the reader itself fails the
            # export when the start or the end picture never arrives, and a
            # dead decoder shows as its return code (both raised before this).
            if self._frames_done != self._total:
                logger.warning('[EXPORT] range: %d pictures written for %d computed '
                               '(source timestamps are not on a constant grid)',
                               self._frames_done, self._total)
            return
        # An open-ended range ("from here to the end") has no exit picture to
        # wait for: it keeps the whole export's check, against what is left of
        # the film after its entry (self._total).
        expected, done = self._total, self._frames_done
        if expected <= 0 or done >= expected:
            return
        ratio = done / expected
        if ratio < 0.90:
            raise RuntimeError(
                f'source decode stopped early: {done} of ~{expected} frames '
                f'({ratio * 100:.1f}%). The export would be truncated, so it has '
                f'been refused rather than written out as if it were complete.')
        logger.warning('[EXPORT] encoded %d frames for an estimated %d (%.1f%%) — '
                       'within tolerance for container metadata, continuing',
                       done, expected, ratio * 100)

    def _wait_bounded(self, proc, poll_s=0.5, max_wait_s=3600):
        """Cancel-aware bounded replacement for a raw `proc.wait()`: polls with
        a short timeout so cancel() (which already terminates registered procs)
        is noticed promptly instead of blocking forever, and a generous overall
        deadline force-kills a wedged/hung process rather than hanging the
        export thread indefinitely. Returns the process' returncode (or -1 if
        it had to be force-killed after the deadline)."""
        deadline = time.monotonic() + max_wait_s
        while True:
            try:
                return proc.wait(timeout=poll_s)
            except subprocess.TimeoutExpired:
                if self._cancelled.is_set():
                    _kill(proc)
                    try:
                        return proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        return -1
                if time.monotonic() >= deadline:
                    logger.error('[EXPORT] child process %s did not exit within %ss — '
                                 'force-killing', getattr(proc, 'pid', '?'), max_wait_s)
                    _kill(proc)
                    return -1

    def _read_x265_stderr(self, proc):
        import re
        rx_fps = re.compile(rb'([0-9]+(?:\.[0-9]+)?)\s*fps')
        buf = b''
        try:
            while True:
                chunk = proc.stderr.read(256)
                if not chunk:
                    break
                buf += chunk
                self._x265_log.append(chunk.decode('utf-8', 'replace'))
                tail = buf[-400:]
                mm = rx_fps.findall(tail)
                if mm:
                    try:
                        self._x265_fps = float(mm[-1])
                    except ValueError:
                        pass
                buf = buf[-400:]
        except Exception:
            pass

    # ---- stage 4: audio extraction/transcode from the ORIGINAL source ----
    # How long before the entry picture the sound of a range starts decoding.
    _RANGE_SOUND_GUARD_S = 1.0

    # ffmpeg's own default layout for a number of channels (what it guesses
    # for a stream that names none).
    _DEFAULT_LAYOUTS = {1: 'mono', 2: 'stereo', 3: '2.1', 4: '4.0', 5: '5.0',
                        6: '5.1', 7: '6.1', 8: '7.1'}

    @classmethod
    def _layout_filter(cls, meta):
        """The filter that names the channel layout of a sound that has none,
        or None. A decoder can hand its samples out as "6 channels" with no
        layout (seen: AAC 5.1 described by its own channel table); the AAC
        encoder refuses that. The channels keep their order (measured: each
        one comes back in its own place) and take the layout ffmpeg itself
        assumes for that count -- the one a player hears."""
        layout = (meta.get('audio_layout') or '').strip().lower()
        if layout and layout != 'unknown' and not layout.endswith('channels'):
            return None
        name = cls._DEFAULT_LAYOUTS.get(int(meta.get('audio_channels') or 0))
        return 'channelmap=channel_layout=%s' % name if name else None

    def _extract_audio(self, meta, mode=None, entry_s=None, span_s=None):
        codec = meta.get('audio_codec')
        if not codec:
            self.audio_status = 'none'
            return None            # source has no audio (e.g. the MV-HEVC sample)
        if mode:
            # remux mode: step-based progress only (no frames/fps — self._frames_done
            # / self._total are never set on this path, since x265 never ran).
            self._emit_step('audio', mode)
        else:
            self.progress.emit({'step': 'audio', 'frames_done': self._frames_done,
                                'total_frames': self._total, 'fps': 0.0, 'eta_s': -1})
        max_frames = self.opts.get('max_frames')
        dur = None
        if max_frames and meta.get('fps_float'):
            dur = max_frames / meta['fps_float']
        src_path = self.source_desc['path']
        cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-y']
        rng = self.range
        if self._playlist_segments():
            return self._playlist_audio(meta, codec)
        if rng is not None:
            # First the short way, with a seek; when ffmpeg cannot decode the
            # sound from there (a stream that describes its channels in its
            # first packets only: every seek-and-decode fails), the sure way,
            # decoded from the first sample and cut at the same place.
            window = {'entry_s': entry_s, 'span_s': span_s}
            out = self._range_audio(meta, codec, src_path, seek=True, last=False, **window)
            if out is None and self._range_audio_sought:
                logger.info('[EXPORT] range sound: not decodable after a seek -> decoded '
                            'from its first sample')
                out = self._range_audio(meta, codec, src_path, seek=False, last=True, **window)
            return out
        if dur:
            cmd += ['-t', f'{dur:.6f}']
        cmd += ['-i', src_path, '-map', '0:a:0', '-vn']
        if codec in _AUDIO_COPY and codec in _AUDIO_ELEMENTARY:
            fmt, ext = _AUDIO_ELEMENTARY[codec]
            out = os.path.join(self._workdir, f'audio.{ext}')
            cmd += ['-c:a', 'copy', '-f', fmt, out]
            action = 'copy'
        else:
            named = self._layout_filter(meta)
            if named:
                cmd += ['-af', named]
            out = os.path.join(self._workdir, 'audio.aac')
            cmd += ['-c:a', 'aac', '-b:a', '384k', '-f', 'adts', out]
            action = 'transcode->aac'
        return self._run_audio(cmd, codec, action, out)

    def _playlist_segments(self):
        """The playlist this export reads (lot 4), or None."""
        from sylc.export_playlist import segments_of
        d = self.source_desc
        if (d.get('kind') not in ('mvc', 'synth3d') or d.get('mvc_container') == 'dual'
                or d.get('dep_path')):
            return None
        return segments_of(d)

    _PLAYLIST_RATE = 48000

    def _playlist_audio(self, meta, codec):
        """The sound of the playlist's windows (or of the range's), each cut
        on its pictures to the sample, end to end, one AAC encode. A Blu-ray
        sound is never copied: the junctions are made on decoded samples."""
        from sylc import export_playlist as xp
        segs = self._playlist_segments()
        frame_s = 1.0 / float(meta.get('fps_float') or 24.0)
        origins = {}

        def origin(path):
            if path not in origins:
                streams = meta.get('playlist_video_streams', {})
                rank = streams.get(path)
                if rank is None:
                    clip = meta if path == self.source_desc['path'] else probe_metadata(path)
                    rank = clip.get('video_stream', 0)
                origins[path] = probe_time_origin(path, _ffprobe_path(), _NO_WINDOW,
                                                  video_stream=rank)
            return origins[path]

        rng = self.range or ExportRange(None, None)
        windows = xp.windows(segs, lambda p: origin(p).video_start_s,
                             rng.start_s, rng.end_s, frame_s)
        rate = self._PLAYLIST_RATE
        channels = int(meta.get('audio_channels') or 2)
        out = os.path.join(self._workdir, 'audio.aac')
        enc_cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-y', '-f', 'f32le', '-ar', str(rate),
                   '-ac', str(channels), '-i', '-']
        named = self._layout_filter(meta)
        if named:
            enc_cmd += ['-af', named]
        enc_cmd += ['-c:a', 'aac', '-b:a', '384k', '-f', 'adts', out]
        logger.info('[EXPORT] playlist sound encoder: %s', ' '.join(enc_cmd))
        enc_err = tempfile.TemporaryFile()
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=enc_err, creationflags=_NO_WINDOW)
        self._register(enc)

        def give_up(why):
            self.audio_error = why
            self.audio_status = 'failed'
            logger.warning('[EXPORT] playlist sound failed -> video only: %s', why)
            _kill(enc)
            return None

        try:
            for w in windows:
                self._ck()
                o = origin(w.path)
                n = int(round((w.local_end_s - w.local_start_s + frame_s) * rate))
                entry_rel = o.video_start_s + w.local_start_s - o.format_start_s
                seek_in = max(0.0, entry_rel - self._RANGE_SOUND_GUARD_S)
                cut = entry_rel - seek_in
                start = probe_audio_start(w.path, _ffprobe_path(), _NO_WINDOW)
                silence = ((start - o.format_start_s - seek_in) - cut
                           if start is not None else 0.0)
                chain = ([f'adelay=delays={silence * 1000.0:.3f}:all=1'] if silence > 0.0005
                         else [f'atrim=start={cut:.6f}'] if cut > 0.0 else [])
                chain += ['asetpts=PTS-STARTPTS', f'aresample={rate}', 'apad',
                          f'atrim=end_sample={n}']
                cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-y']
                if seek_in > 0.0:
                    cmd += ['-ss', f'{seek_in:.6f}']
                cmd += ['-i', w.path, '-map', '0:a:0', '-vn', '-af', ','.join(chain),
                        '-ac', str(channels), '-ar', str(rate), '-f', 'f32le', '-']
                logger.info('[EXPORT] playlist sound, segment %d: %s', w.index + 1, ' '.join(cmd))
                err_file = tempfile.TemporaryFile()
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err_file,
                                        creationflags=_NO_WINDOW)
                self._register(proc)
                got, want = 0, n * channels * 4
                try:
                    while True:            # 1 MiB at a time: never a whole window in memory
                        chunk = proc.stdout.read(1 << 20)
                        if not chunk:
                            break
                        got += len(chunk)
                        enc.stdin.write(chunk)
                except OSError as e:
                    _kill(proc)
                    return give_up(f'segment {w.index + 1}: the encoder stopped ({e})')
                proc.wait()
                if self._cancelled.is_set():
                    _kill(enc)
                    raise _Cancelled()
                if proc.returncode != 0 or got != want:
                    err_file.seek(0)
                    why = err_file.read().decode('utf-8', 'replace').strip()[-300:]
                    return give_up(why or f'segment {w.index + 1}: {got} bytes of sound, '
                                          f'{want} wanted')
            enc.stdin.close()
            enc.wait()
        except _Cancelled:
            raise
        except BaseException:
            _kill(enc)
            raise
        if self._cancelled.is_set():
            raise _Cancelled()
        if enc.returncode != 0 or not (os.path.isfile(out) and os.path.getsize(out) > 0):
            enc_err.seek(0)
            return give_up(enc_err.read().decode('utf-8', 'replace').strip()[-300:]
                           or 'the sound encoder failed')
        self.audio_status = 'transcode->aac'
        return out

    def _range_audio(self, meta, codec, src_path, seek, last, entry_s=None, span_s=None):
        """The sound of the range, decoded after a seek (`seek`) or from the
        first sample of the file. Sets self._range_audio_sought: whether a
        seek was really made (a range from the first picture has none). With
        `last` false a failure is not the final word and is not reported.
        `entry_s` / `span_s` replace the range's own entry and length (a
        direct copy starts on its cut point and lasts as its pictures do)."""
        cmd = [_ffmpeg_path(), '-v', 'error', '-nostdin', '-y']
        rng = self.range
        # The sound of a range is cut on the picture's own timestamps.
        # `-ss` before `-i` counts from the container's start; when the
        # sound is DECODED ffmpeg trims it to the sample (measured: the
        # cut is within 2 ms). A stream COPY cannot be used here: it is
        # cut on the video keyframe, 100 ms to 2 s early (measured). So a
        # range always decodes: ALAC back to ALAC (lossless), everything
        # else to AAC.
        #
        # The cut follows the PICTURE: the sound starts at the timestamp
        # of the entry picture, an open start being the first picture of
        # the film. Where the sound stream itself starts later than that
        # picture, the missing stretch is silence -- without it the sound
        # would play early by as much.
        #
        # The seek aims a guard BEFORE the entry and the cut itself is
        # made on the decoded samples (atrim). A seek straight to the
        # entry loses the whole first block of the file when the entry
        # falls inside it (measured on MKV/AC-3, whose sound starts 5 ms
        # before the picture: every "from the first picture" range came
        # out 26 ms early), and a guard also absorbs a late landing.
        frame_s = 1.0 / float(meta['fps_float'])
        fmt_start = float(meta['format_start_s'])
        entry = float(meta['video_start_s']) + (
            entry_s if entry_s is not None else (rng.start_s or 0.0))
        entry_rel = entry - fmt_start          # counted from the container's start
        seek_in = max(0.0, entry_rel - self._RANGE_SOUND_GUARD_S) if seek else 0.0
        self._range_audio_sought = seek_in > 0.0
        if seek_in > 0.0:
            cmd += ['-ss', f'{seek_in:.6f}']
        cmd += ['-i', src_path, '-map', '0:a:0', '-vn']
        # From here the clock is the decoder's: 0 is the seek point (or
        # the container's start).
        cut = entry_rel - seek_in
        sound_start = probe_audio_start(src_path, _ffprobe_path(), _NO_WINDOW)
        silence = ((sound_start - fmt_start - seek_in) - cut
                   if sound_start is not None else 0.0)
        chain = []
        if silence > 0.0005:
            chain.append(f'adelay=delays={silence * 1000.0:.3f}:all=1')
            logger.info('[EXPORT] range sound: the sound stream starts %.3f s after '
                        'the entry picture -> silence added', silence)
        elif cut > 0.0:
            chain.append(f'atrim=start={cut:.6f}')
        if chain:
            chain.append('asetpts=PTS-STARTPTS')
        named = self._layout_filter(meta)
        if named:
            chain.append(named)
        if chain:
            cmd += ['-af', ','.join(chain)]
        span = span_s if span_s is not None else rng.span_s(frame_s)
        if span is not None:
            cmd += ['-t', f'{span:.6f}']
        if codec == 'alac':
            out = os.path.join(self._workdir, 'audio.m4a')
            cmd += ['-c:a', 'alac', '-f', 'ipod', out]
            action = 'transcode->alac'
        else:
            out = os.path.join(self._workdir, 'audio.aac')
            cmd += ['-c:a', 'aac', '-b:a', '384k', '-f', 'adts', out]
            action = 'transcode->aac'
        return self._run_audio(cmd, codec, action, out,
                               final=last or not self._range_audio_sought)

    def _run_audio(self, cmd, codec, action, out, final=True):
        logger.info('[EXPORT] audio %s (%s): %s', action, codec, ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                creationflags=_NO_WINDOW)
        self._register(proc)
        _, err = proc.communicate()
        if self._cancelled.is_set():
            raise _Cancelled()
        if proc.returncode != 0 or not (os.path.isfile(out) and os.path.getsize(out) > 0):
            # Audio stays best-effort — a soundtrack we cannot convert must not
            # cost the user a whole re-encode — but it is no longer SILENT:
            # audio_status is surfaced in the completion payload, so a movie
            # never comes back mute while the export claims total success.
            diagnostic = (err or b'').decode('utf-8', 'replace').strip()
            self.audio_error = diagnostic[-300:]
            if self.range is not None and (
                    proc.returncode in (-errno.ENOSPC, (-errno.ENOSPC) % 256, (-errno.ENOSPC) % 2**32)
                    or 'no space left on device' in diagnostic.lower()):
                raise OSError(errno.ENOSPC, self.audio_error or 'no space left on device', out)
            if not final:
                return None             # the caller has another way to try
            self.audio_status = 'failed'
            logger.warning('[EXPORT] audio extraction failed (%s) — muxing video-only: %s',
                           codec, self.audio_error)
            return None
        self.audio_status = action
        return out

    # ---- stage 3: MP4Box mux (video + colr nclx + optional audio) ----
    def _mux(self, meta, hevc, audio, out_mov):
        self.progress.emit({'step': 'muxing', 'mode': self.mode, 'frames_done': self._frames_done,
                            'total_frames': self._total, 'fps': 0.0, 'eta_s': -1})
        vspec = '%s:fps=%s:%s' % (hevc.replace('\\', '/'), meta['fps_str'], _colr_spec(meta))
        cmd = [MP4BOX, '-add', vspec]
        if audio:
            cmd += ['-add', audio.replace('\\', '/')]
        cmd += ['-new', out_mov]
        logger.info('[EXPORT] mp4box: %s', ' '.join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=_NO_WINDOW)
        self._register(proc)
        out, _ = proc.communicate()
        if self._cancelled.is_set():
            raise _Cancelled()
        log = (out or b'').decode('utf-8', 'replace')
        if proc.returncode != 0 or not (os.path.isfile(out_mov) and os.path.getsize(out_mov) > 0):
            raise RuntimeError(f'MP4Box mux failed (rc={proc.returncode})\n{log[-800:]}')

    # ---- post-export validation (spec §6): ffprobe view_ids_available + a
    # dogfood re-read with OUR OWN reader (LavfHevcSource), the same one a real
    # playback session would use to open the exported file ----
    def _validate(self, mov, mode=None):
        if self.opts.get('validate') is False:
            return
        # Structural gate first: free (header-only box walk, no subprocess) and
        # it names precisely what is missing. ffprobe's view_ids check below can
        # pass on a file whose Apple-spatial signalling never made it in --
        # MP4Box writing lhvC and inject_vexu writing vexu are the two steps
        # that make this an Apple spatial file rather than "some HEVC", so both
        # are asserted on the FINAL bytes, not assumed from their own return.
        probe = probe_mv_hevc_container(mov, strict_io=True)
        if probe['sample_entry'] != 'hvc1':
            raise _IncompatibleVideo(f"post-export validation: video sample entry is "
                                     f"{probe['sample_entry']!r}, expected 'hvc1'")
        if not probe['has_hvcC'] or not probe['has_lhvC']:
            raise _IncompatibleVideo(
                f"post-export validation: missing "
                f"{'hvcC' if not probe['has_hvcC'] else 'lhvC'} box — the second view's "
                f"parameter sets are not described, so this is not a valid MV-HEVC file")
        if not probe['has_vexu']:
            raise _IncompatibleVideo('post-export validation: no vexu box — the file would '
                                     'not be recognised as Apple spatial video')
        try:
            from sylc.vexu_injector import read_vexu
            vexu = read_vexu(mov)
        except Exception as e:
            raise RuntimeError(f'post-export validation: vexu box present but '
                               f'unreadable: {e}') from None
        if not (vexu.get('stri', 0) & 0x03) == 0x03:
            raise _IncompatibleVideo(f'post-export validation: vexu stri=0x{vexu.get("stri", 0):02x} '
                                     f'does not declare both eye views present')
        # hfov: hard requirement on the paths where WE wrote the spatial
        # signalling (reencode / tier-2 mux + injection). Tier-1 keeps an
        # authored file's own metadata untouched, so absence there is the
        # source's statement, not our bug -- logged, never fatal.
        want_hfov = self._vexu_kwargs().get('hfov_mdeg')
        if want_hfov is not None:
            got_hfov = vexu.get('hfov_mdeg')
            if mode in ('reencode', 'remux-tier2', 'range-copy-tier2') and got_hfov != want_hfov:
                raise _IncompatibleVideo(
                    f'post-export validation: hfov box missing or wrong '
                    f'(got {got_hfov}, wanted {want_hfov}) — the Vision Pro '
                    f'would fall back to a default field of view')
            if got_hfov is None:
                logger.info('[EXPORT] validation: authored file kept without '
                            'hfov (tier-1 pass-through)')
        logger.info('[EXPORT] validation: sample_entry=hvc1 hvcC+lhvC+vexu ok, vexu=%s', vexu)
        j = subprocess.run(
            [_ffprobe_path(), '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=view_ids_available,pix_fmt,color_transfer', '-of', 'json', mov],
            capture_output=True, text=True, creationflags=_NO_WINDOW)
        if j.returncode:
            raise RuntimeError(f'post-export ffprobe failed (rc={j.returncode}): {j.stderr[-400:]}')
        st = (json.loads(j.stdout or '{}').get('streams') or [{}])[0]
        if st.get('view_ids_available') != '0,1':
            raise _IncompatibleVideo(f"post-export validation: view_ids_available="
                                     f"{st.get('view_ids_available')!r} (expected '0,1')")
        if mode == 'reencode':
            # what the second layer declares: Apple's HEVC Stereo Video Profile
            from sylc import hevc_layers
            ten = self.picture == 'hdr'
            ok, why = hevc_layers.stereo_profile_ok(hevc_layers.layer_profiles(mov), 10 if ten else 8)
            if not ok:
                raise _IncompatibleVideo(f'post-export validation: {why}')
            if ten:
                want = self._src_hdr
                if st.get('pix_fmt') != 'yuv420p10le' or (want and st.get('color_transfer') != want):
                    raise _IncompatibleVideo(
                        f"post-export validation: an HDR export came out as "
                        f"{st.get('pix_fmt')} / {st.get('color_transfer')} (expected "
                        f"yuv420p10le / {want})")
        self._validate_dogfood(mov)

    def _validate_dogfood(self, mov, max_pairs=60):
        """Re-open the freshly-muxed .mov with LavfHevcSource (allow_hw=False,
        exactly as MVHEVCAdapter does) and read up to `max_pairs` view pairs (or
        until EOF for shorter exports). Requires >=1 pair and no exception —
        this is our own decoder proving the file it just wrote is actually
        readable, not just well-formed to ffprobe."""
        try:
            from sylc.lavf_hevc_source import LavfHevcSource
        except Exception as e:
            raise RuntimeError(f'post-export dogfood: LavfHevcSource unavailable: {e}')
        s = LavfHevcSource()
        try:
            try:
                mi = s.open(mov, allow_hw=False)
            except Exception as e:
                raise RuntimeError(f'post-export dogfood: open() raised: {e}')
            if mi is None or not mi.multiview:
                raise RuntimeError(f'post-export dogfood: open/multiview failed: {mi}')
            n = 0
            for _ in range(max_pairs):
                try:
                    o = s.read_view_pair()
                except Exception as e:
                    raise RuntimeError(f'post-export dogfood: read_view_pair() raised '
                                       f'after {n} pair(s): {e}')
                if o is None:
                    break
                n += 1
            if n < 1:
                raise RuntimeError('post-export dogfood: read 0 view pairs')
        finally:
            try:
                s.close()
            except Exception:
                pass

    def _purge(self):
        wd = self._workdir
        if wd and os.path.isdir(wd):
            shutil.rmtree(wd, ignore_errors=True)
        self._workdir = None


class _IncompatibleVideo(RuntimeError):
    """The candidate file's video did not pass a structural or stereo check."""


# How the tools say the disk is full (ffmpeg, MP4Box, Windows' own wording).
_DISK_FULL = ('no space left on device', 'not enough space on the disk', 'disk full')


def _storage_failure(error):
    """True when a failure of the direct copy is the storage's: an OS error
    (room, drive, rights) or a tool reporting a full disk. A re-encode of the
    range would hit the same wall, so the export stops there instead."""
    if isinstance(error, OSError):
        return True
    text = str(error).lower()
    return any(marker in text for marker in _DISK_FULL)


class _Cancelled(Exception):
    pass
