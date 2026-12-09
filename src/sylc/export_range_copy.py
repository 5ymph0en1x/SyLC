# -*- coding: utf-8 -*-
"""Direct copy of a range of an MV-HEVC file (export-range lot 3).

No picture is re-encoded: the samples of the range are copied byte for byte,
both views, between two cut points read from the file.

  start  a key picture that decodes cleanly in every layer (IRAP NAL types
         16..23 in each layer the stream carries); the pictures decoded after
         it but shown before it (leading pictures of an open key picture) are
         left out of the copy.
  end    a sample after which the pictures kept so far are a complete run in
         display order: nothing of the range is missing.

Times are seconds of the range contract (since the first picture shown).
The engine never moves a bound: a closed bound that is not a cut point (to
the 0.4-picture tolerance) raises NotACutPoint; `snap_range` is for callers.

Rollbacks: SYLC_EXPORT_RANGE_COPY=0 turns the copy off (the range is then
re-encoded); SYLC_EXPORT_COPY_VERIFY=0 skips the per-sample md5 check.
"""

import bisect
import hashlib
import math
import os
import statistics
import struct
from dataclasses import dataclass, field

from sylc.export_range import tolerance_s
from sylc.isobmff_samples import Unreadable, nal_heads, read_video_track

COPY_ENV = 'SYLC_EXPORT_RANGE_COPY'
VERIFY_ENV = 'SYLC_EXPORT_COPY_VERIFY'


def copy_allowed(environ=None):
    env = os.environ if environ is None else environ
    return str(env.get(COPY_ENV, '1')).strip() != '0'


def verify_allowed(environ=None):
    env = os.environ if environ is None else environ
    return str(env.get(VERIFY_ENV, '1')).strip() != '0'


class CopyUnavailable(ValueError):
    """The range cannot be copied; the text says why."""


class NotACutPoint(CopyUnavailable):
    """A closed bound of the range is not a cut point of the file."""


class Cancelled(Exception):
    """The copy was cancelled by the caller."""


@dataclass
class CutPoints:
    starts: tuple
    ends: tuple
    frame_s: float
    start_index: dict = field(default_factory=dict)    # start time -> decoding index
    end_index: dict = field(default_factory=dict)      # end time -> decoding index


@dataclass
class CopyPlan:
    keep: list
    first_s: float
    last_s: float
    span_s: float
    pictures: int
    bytes: int
    timescale: int = 1
    trimmed_tail: bool = False


def _irap_layers(heads):
    """Layers whose VCL NAL units in this access unit are all IRAP, and all
    the layers that carry VCL NAL units."""
    seen, bad = set(), set()
    for typ, layer in heads:
        if typ > 31:
            continue
        seen.add(layer)
        if not 16 <= typ <= 23:
            bad.add(layer)
    return seen - bad, seen


def cut_points(track, heads, check_cancel=lambda: None):
    """Starts and ends of `track`. `heads(sample)` gives its NAL heads."""
    samples, ts = track.samples, track.timescale
    end_tick = math.ceil(track.shown_until) if track.shown_until is not None else None
    check_cancel()
    by_cts = sorted(range(len(samples)), key=lambda i: samples[i].cts)
    rank = [0] * len(samples)
    for r, i in enumerate(by_cts):
        if r % 1024 == 0:
            check_cancel()
        rank[i] = r
    layers = None
    starts, start_index = [], {}
    for s in samples:
        if s.index % 1024 == 0:
            check_cancel()
        if not s.key or s.cts < track.shown_from or (end_tick is not None and s.cts >= end_tick):
            continue
        clean, seen = _irap_layers(heads(s))
        if layers is None:
            first_seen = _irap_layers(heads(samples[0]))[1]
            layers = first_seen or seen
        if layers and clean == seen and seen >= layers:
            t = (s.cts - track.shown_from) / ts
            starts.append(t)
            start_index[t] = s.index
    ends, end_index, high = [], {}, -1
    for e, s in enumerate(samples):
        if e % 1024 == 0:
            check_cancel()
        high = max(high, rank[e])
        if high == e:
            last = samples[by_cts[e]]
            if last.cts >= track.shown_from and (end_tick is None or last.cts < end_tick):
                t = (last.cts - track.shown_from) / ts
                ends.append(t)
                end_index[t] = e
    durations = [s.duration for s in samples if s.duration > 0]
    frame_s = (statistics.median(durations) / ts) if durations else 0.0
    return CutPoints(tuple(starts), tuple(ends), frame_s, start_index, end_index)


def _match(points, t, tol, what):
    i = bisect.bisect_left(points, t - tol)
    if i < len(points) and abs(points[i] - t) <= tol:
        return points[i]
    before = points[i - 1] if i > 0 else None
    after = points[i] if i < len(points) else None
    fmt = lambda x: 'none' if x is None else f'{x:.6f} s'
    raise NotACutPoint(f'the range {what} {t:.6f} s is not a cut point of the file '
                       f'(nearest: {fmt(before)} and {fmt(after)})')


def plan_copy(track, points, rng):
    """The samples to copy for `rng` (an ExportRange), in decoding order."""
    if not points.starts or not points.ends:
        raise CopyUnavailable('the file has no cut point')
    tol = tolerance_s(points.frame_s)
    first = points.starts[0] if rng.start_s is None else _match(points.starts, rng.start_s, tol, 'start')
    last = points.ends[-1] if rng.end_s is None else _match(points.ends, rng.end_s, tol, 'end')
    s, e = points.start_index[first], points.end_index[last]
    if rng.start_s is None and track.samples[s].cts != track.shown_from:
        raise CopyUnavailable('the first visible picture is not a copy cut point')
    if last < first or e < s:
        raise CopyUnavailable(f'the range ends ({last:.6f} s) before it starts ({first:.6f} s)')
    samples = track.samples
    start_cts = samples[s].cts
    keep = [x for x in samples[s:e + 1] if x.index == s or x.cts >= start_cts]
    shown = sorted(x.cts for x in keep)
    all_cts = sorted(x.cts for x in samples)
    j = bisect.bisect_right(all_cts, shown[-1])
    if (rng.end_s is None and j < len(all_cts) and track.shown_until is not None
            and all_cts[j] < track.shown_until):
        raise CopyUnavailable('the last visible picture of the edit is not a copy cut point')
    if j < len(all_cts):
        tail = all_cts[j] - shown[-1]
    else:
        tail = max(keep, key=lambda x: x.cts).duration
    end = shown[-1] + tail
    trimmed_tail = track.shown_until is not None and end > track.shown_until
    if trimmed_tail:
        end = track.shown_until
    span = float(end - shown[0]) / track.timescale
    return CopyPlan(keep=keep, first_s=first, last_s=last, span_s=span,
                    pictures=len(keep), bytes=sum(x.size for x in keep),
                    timescale=track.timescale, trimmed_tail=trimmed_tail)


def snap_range(points, start_s, end_s):
    """The start moved back to a start, the end forward to an end (None stays)."""
    tol = tolerance_s(points.frame_s)
    start = end = None
    if start_s is not None:
        i = bisect.bisect_right(points.starts, start_s + tol)
        start = points.starts[max(i - 1, 0)]
    if end_s is not None:
        i = bisect.bisect_left(points.ends, end_s - tol)
        end = points.ends[min(i, len(points.ends) - 1)]
    return start, end


def _read_track(path, check_cancel):
    if not copy_allowed():
        raise CopyUnavailable(f'direct copy is turned off ({COPY_ENV}=0)')
    try:
        return read_video_track(path, check_cancel)
    except Unreadable as e:
        raise CopyUnavailable(str(e)) from e


def track_and_points(path, check_cancel=lambda: None):
    """(VideoTrack, CutPoints) of `path`. Raises CopyUnavailable."""
    track = _read_track(path, check_cancel)
    with open(path, 'rb') as f:
        def heads(sample):
            check_cancel()
            return nal_heads(f, sample, track.nal_length_size, check_cancel)
        points = cut_points(track, heads, check_cancel)
    return track, points


def copy_cut_points(path, check_cancel=lambda: None):
    """Cut points of `path`, for a caller that snaps a range (lot 6)."""
    return track_and_points(path, check_cancel)[1]


# ------------------------------------------------------------------ writing
BLOCK_BYTES = 8 * 1024 * 1024


def _box(typ, payload):
    if 8 + len(payload) > 0xFFFFFFFF:
        return struct.pack('>I', 1) + typ.encode('latin1') + struct.pack('>Q', 16 + len(payload)) + payload
    return struct.pack('>I', 8 + len(payload)) + typ.encode('latin1') + payload


def _full(typ, version, flags, payload):
    return _box(typ, struct.pack('>I', (version << 24) | flags) + payload)


def _duration_offset(kind, version):
    """Offset of the duration from the start of a full-box payload."""
    return (20 if kind == 'tkhd' else 16) + (8 if version == 1 else 0)


def _set_duration(raw, kind, value):
    """`raw` (a whole mvhd / tkhd / mdhd box, 8-byte header) with its duration set."""
    buf = bytearray(raw)
    v1 = buf[8] == 1
    at = 8 + _duration_offset(kind, v1)
    if v1:
        struct.pack_into('>Q', buf, at, value)
    elif value > 0xFFFFFFFF:
        raise CopyUnavailable(f'the {kind} duration does not fit a version 0 header')
    else:
        struct.pack_into('>I', buf, at, value)
    return bytes(buf)


def restore_cut_duration(path, span_s):
    """Keep the authored end of a last frame shortened by a movie edit.

    The muxer can round the edit to the end of the last video packet. Only
    presentation durations change here. Samples and their decode times stay
    intact. Our cut is the first track, followed by any added audio.
    """
    from sylc.mvhevc_exporter import _descend_boxes, _iter_boxes

    with open(path, 'r+b') as f:
        def payload(start, end, names):
            box = _descend_boxes(f, start, end, names)
            if box is None:
                raise CopyUnavailable(f'the assembled cut has no {names[-1]} box')
            return box[0]

        def duration_field(start, kind):
            f.seek(start)
            version = f.read(1)[0]
            return start + _duration_offset(kind, version), '>Q' if version == 1 else '>I'

        def write_duration(at, fmt, ticks):
            if ticks >= 1 << (8 * struct.calcsize(fmt)):
                raise CopyUnavailable('the edit duration does not fit the output header')
            f.seek(at)
            f.write(struct.pack(fmt, ticks))

        moov = _descend_boxes(f, 0, os.fstat(f.fileno()).st_size, ['moov'])
        if not moov:
            raise CopyUnavailable('the assembled cut has no moov box')
        mv_at, mv_fmt = duration_field(payload(*moov, ['mvhd']), 'mvhd')
        f.seek(mv_at - 4)
        movie_scale = struct.unpack('>I', f.read(4))[0]
        video_ticks = round(span_s * movie_scale)
        tracks = [(off + header, end) for typ, off, _, header, end in _iter_boxes(f, *moov)
                  if typ == 'trak']
        if not tracks:
            raise CopyUnavailable('the assembled cut has no video track')
        video = tracks[0]
        edit = payload(*video, ['edts', 'elst'])
        f.seek(edit)
        version_flags, entries = struct.unpack('>II', f.read(8))
        if entries != 1:
            raise CopyUnavailable('the assembled video no longer has a single edit')
        write_duration(edit + 8, '>Q' if version_flags >> 24 == 1 else '>I', video_ticks)
        tk_at, tk_fmt = duration_field(payload(*video, ['tkhd']), 'tkhd')
        write_duration(tk_at, tk_fmt, video_ticks)
        movie_ticks = video_ticks
        for track in tracks[1:]:
            at, fmt = duration_field(payload(*track, ['tkhd']), 'tkhd')
            f.seek(at)
            movie_ticks = max(movie_ticks, struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0])
        write_duration(mv_at, mv_fmt, movie_ticks)


def _moov(track, plan, mdat_payload_off):
    keep, b = plan.keep, track.boxes
    base = keep[0].dts
    n = len(keep)
    # Negative composition offsets (QuickTime) can put the key picture before
    # its decoding time; one constant added to every offset keeps the display
    # times relative to each other and the edit's media time >= 0.
    shift = max(0, base - keep[0].cts)
    deltas = [keep[i + 1].dts - keep[i].dts for i in range(n - 1)] + [keep[-1].duration]
    stts = _full('stts', 0, 0, struct.pack('>I', n)
                 + b''.join(struct.pack('>II', 1, d) for d in deltas))
    ctts = _full('ctts', 1, 0, struct.pack('>I', n)
                 + b''.join(struct.pack('>Ii', 1, s.cts - s.dts + shift) for s in keep))
    keys = [i + 1 for i, s in enumerate(keep) if i == 0 or s.key]
    stss = _full('stss', 0, 0, struct.pack('>I', len(keys))
                 + b''.join(struct.pack('>I', k) for k in keys))
    stsc = _full('stsc', 0, 0, struct.pack('>IIII', 1, 1, n, 1))
    stsz = _full('stsz', 0, 0, struct.pack('>II', 0, n)
                 + b''.join(struct.pack('>I', s.size) for s in keep))
    co64 = _full('co64', 0, 0, struct.pack('>IQ', 1, mdat_payload_off))
    stbl = _box('stbl', b['stsd'] + stts + ctts + stss + stsc + stsz + co64)
    vmhd = b.get('vmhd') or _full('vmhd', 0, 1, bytes(8))
    dinf = b.get('dinf') or _box('dinf', _full('dref', 0, 0, struct.pack('>I', 1)
                                               + _full('url ', 0, 1, b'')))
    minf = _box('minf', vmhd + dinf + stbl)
    media_total = keep[-1].dts - base + keep[-1].duration
    mdia = _box('mdia', _set_duration(b['mdhd'], 'mdhd', media_total) + b['hdlr'] + minf)
    movie = round(plan.span_s * track.movie_timescale)
    media_time = keep[0].cts - base + shift
    if media_time > 0x7FFFFFFF or movie > 0xFFFFFFFF:
        elst = _full('elst', 1, 0, struct.pack('>IQqhh', 1, movie, media_time, 1, 0))
    else:
        elst = _full('elst', 0, 0, struct.pack('>IIihh', 1, movie, media_time, 1, 0))
    trak = _box('trak', _set_duration(b['tkhd'], 'tkhd', movie) + _box('edts', elst) + mdia)
    return _box('moov', _set_duration(b['mvhd'], 'mvhd', movie) + trak)


def write_cut(track, plan, out_path, cancelled=lambda: False, progress=None):
    """Write the samples of `plan` into a video-only file, the source's sample
    description copied as it is. Returns the md5 of each sample, in order.
    Raises Cancelled (the partial file is left to the caller)."""
    ftyp = track.boxes.get('ftyp') or _box('ftyp', b'qt  ' + bytes(4) + b'qt  ')
    moov = _moov(track, plan, 0)
    payload_off = len(ftyp) + len(moov) + 16
    moov = _moov(track, plan, payload_off)
    total = plan.bytes
    hashes, done = [], 0
    with open(track.path, 'rb') as src, open(out_path, 'wb') as out:
        out.write(ftyp)
        out.write(moov)
        out.write(struct.pack('>I', 1) + b'mdat' + struct.pack('>Q', 16 + total))
        i, keep = 0, plan.keep
        while i < len(keep):
            if cancelled():
                raise Cancelled()
            j, size = i, 0
            while j < len(keep) and (j == i or (keep[j].offset == keep[j - 1].offset + keep[j - 1].size
                                                 and size + keep[j].size <= BLOCK_BYTES)):
                size += keep[j].size
                j += 1
            src.seek(keep[i].offset)
            data = src.read(size)
            if len(data) != size:
                raise CopyUnavailable(f'the source ended inside sample {keep[i].index}')
            p = 0
            for s in keep[i:j]:
                hashes.append(hashlib.md5(data[p:p + s.size]).hexdigest())
                p += s.size
            out.write(data)
            done += size
            if progress:
                progress(done, total)
            i = j
    return hashes


def restore_sample_entry(mov_path, entry):
    """Put `entry` (a whole video sample entry box) back in place of the first
    video sample entry of `mov_path`. False if it was already identical."""
    from sylc.vexu_injector import _locate_hvc1_chain, _patch_box_size, _rebase_chunk_offsets
    import tempfile
    size = os.path.getsize(mov_path)
    with open(mov_path, 'rb') as f:
        chain = _locate_hvc1_chain(f, size)
        if chain is None:
            raise CopyUnavailable('the copied file has no HEVC sample entry')
        moov, current = chain[0], chain[-1]
        _t, moov_off, moov_size, _h, moov_end = moov
        _t, e_off, e_size, _h, e_end = current
        f.seek(moov_off)
        buf = bytearray(f.read(moov_size))
    rel = e_off - moov_off
    if bytes(buf[rel:rel + e_size]) == entry:
        return False
    delta = len(entry) - e_size
    _rebase_chunk_offsets(buf, moov_end, delta)
    for (typ, off, bsize, header, _end) in chain[:-1]:
        _patch_box_size(buf, off - moov_off, bsize, header, delta)
    buf[rel:rel + e_size] = entry
    if moov_end == size:
        # The moov is the last box (ffmpeg's layout without faststart): no
        # sample moves, so only the moov is rewritten -- never the range.
        with open(mov_path, 'r+b') as f:
            f.seek(moov_off)
            f.write(bytes(buf))
            f.truncate()
        return True
    fd, tmp = tempfile.mkstemp(prefix='.entry_tmp_', suffix='.mov',
                               dir=os.path.dirname(os.path.abspath(mov_path)) or '.')
    try:
        with os.fdopen(fd, 'wb') as out, open(mov_path, 'rb') as src:
            left = moov_off
            while left > 0:
                block = src.read(min(left, BLOCK_BYTES))
                if not block:
                    break
                out.write(block)
                left -= len(block)
            out.write(bytes(buf))
            src.seek(moov_end)
            while True:
                block = src.read(BLOCK_BYTES)
                if not block:
                    break
                out.write(block)
        os.replace(tmp, mov_path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return True


def verify_copy(out_path, plan, hashes, cancelled=None):
    """Check that `out_path` holds exactly the samples of `plan`, shown from
    the first one, for the span of the plan. Raises CopyUnavailable, or
    Cancelled when `cancelled()` turns true."""
    def check_cancel():
        if cancelled is not None and cancelled():
            raise Cancelled()

    try:
        t = read_video_track(out_path, check_cancel=check_cancel)
    except Unreadable as e:
        raise CopyUnavailable(f'the copied file cannot be read back: {e}') from e
    got = t.samples
    if len(got) != len(plan.keep):
        raise CopyUnavailable(f'the copy holds {len(got)} samples, the range {len(plan.keep)}')
    with open(out_path, 'rb') as f:
        for k, (s, want) in enumerate(zip(got, plan.keep)):
            check_cancel()
            if s.size != want.size:
                raise CopyUnavailable(f'sample {k} is {s.size} bytes in the copy, '
                                      f'{want.size} in the source')
            f.seek(s.offset)
            if hashlib.md5(f.read(s.size)).hexdigest() != hashes[k]:
                raise CopyUnavailable(f'sample {k} of the copy differs from the source')
    first = got[0]
    if not first.key:
        raise CopyUnavailable('the first sample of the copy is not a key picture')
    if min(s.cts for s in got) != first.cts or t.shown_from != first.cts:
        raise CopyUnavailable('the copy is not shown from its first sample')
    # first to last picture shown: the copy's times against the source's
    got_cts = sorted(s.cts - first.cts for s in got)
    want_cts = sorted(s.cts - plan.keep[0].cts for s in plan.keep)
    if plan.trimmed_tail:
        if t.shown_until is None or t.shown_until <= first.cts + got_cts[-1]:
            raise CopyUnavailable('the mux did not preserve the final visible picture of the edit')
        if abs(t.seconds(t.shown_until) - plan.span_s) > 1 / t.movie_timescale + 1e-9:
            raise CopyUnavailable('the mux changed the visible duration of the last picture')
    tick = 1.0 / t.timescale + 1.0 / plan.timescale + 1e-9
    for k, (a, b) in enumerate(zip(got_cts, want_cts)):
        if abs(a / t.timescale - b / plan.timescale) > tick:
            raise CopyUnavailable(f'picture {k} of the copy is shown at {a / t.timescale:.6f} s, '
                                  f'in the source at {b / plan.timescale:.6f} s')
