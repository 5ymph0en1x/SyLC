# -*- coding: utf-8 -*-
"""The video samples of an ISO BMFF (MP4 / QuickTime) file, read from its
tables alone.

Only `moov` is read: where each sample lies, its size, its decoding and
composition times, whether the tables call it a key picture. The pictures
themselves are never read here, except the few header bytes of each NAL unit
when `nal_heads` is asked for them. Pure Python, no Qt.

Files this reader does not take raise `Unreadable` with the reason:
fragmented files, several sample descriptions, an edit list other than one
segment at normal speed (an empty edit before it is allowed), no video track,
and tables that do not agree with each other or with the file.
"""

import io
import os
import struct
from collections import namedtuple
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain, repeat
from math import ceil


class Unreadable(ValueError):
    """The file's video track cannot be read for a copy; the text says why."""


Sample = namedtuple('Sample', 'index offset size dts cts duration key')

_VSE_SKIP = 78           # VisualSampleEntry fixed fields after the box header
# The in-process copy index keeps Python objects for every picture. Limit its
# allocations even if multiple corrupt tables happen to agree on their counts.
_MAX_INDEX_SAMPLES = 2_000_000
_MAX_METADATA_BYTES = 256 * 1024 * 1024
_CONTAINERS = {'moov', 'trak', 'mdia', 'minf', 'stbl', 'edts', 'dinf'}


@dataclass
class VideoTrack:
    path: str
    timescale: int
    movie_timescale: int
    samples: list
    shown_from: int
    entry: bytes
    entry_type: str
    conformant: bool
    nal_length_size: int
    boxes: dict = field(default_factory=dict)
    shown_until: Fraction | None = None  # exclusive end in media ticks

    def seconds(self, t):
        """Track time `t` as seconds of the contract (since the first picture shown)."""
        return (t - self.shown_from) / self.timescale


def _boxes(buf, start, end):
    """(type, offset, size, header) of each box in buf[start:end]."""
    off = start
    while off + 8 <= end:
        size, typ = struct.unpack_from('>I4s', buf, off)
        header = 8
        if size == 1:
            if off + 16 > end:
                break
            size = struct.unpack_from('>Q', buf, off + 8)[0]
            header = 16
        elif size == 0:
            size = end - off
        if size < header or off + size > end:
            raise Unreadable(f'box {typ!r} at {off} runs past its parent: the tables do not agree')
        yield typ.decode('latin1'), off, size, header
        off += size


def _child(buf, start, end, want):
    for typ, off, size, header in _boxes(buf, start, end):
        if typ == want:
            return off, size, header
    return None


def _top_boxes(f, file_size, check_cancel):
    """Top-level (type, offset, size, header), reading headers only."""
    off = 0
    while off + 8 <= file_size:
        check_cancel()
        f.seek(off)
        hdr = f.read(16)
        if len(hdr) < 8:
            break
        size, typ = struct.unpack_from('>I4s', hdr, 0)
        header = 8
        if size == 1:
            if len(hdr) < 16:
                break
            size, header = struct.unpack_from('>Q', hdr, 8)[0], 16
        elif size == 0:
            size = file_size - off
        if size < header or size > file_size - off:
            raise Unreadable('top-level box outside the file: the tables do not agree')
        yield typ.decode('latin1'), off, size, header
        off += size


def _full(buf, off, header):
    """(version, payload offset) of a full box."""
    return buf[off + header], off + header + 4


def _timescale(buf, off, header):
    version, p = _full(buf, off, header)
    return struct.unpack_from('>I', buf, p + (16 if version == 1 else 8))[0]


def _runs(buf, off, header, fmt, max_records=None):
    """Entries of a table box whose payload is a count then fixed records."""
    _v, p = _full(buf, off, header)
    count = struct.unpack_from('>I', buf, p)[0]
    rec = struct.calcsize(fmt)
    if p + 4 + count * rec > off + _box_size(buf, off):
        raise Unreadable('a sample table is shorter than its count: the tables do not agree')
    if max_records is not None and count > max_records:
        raise Unreadable('sample and chunk counts do not agree')
    return struct.iter_unpack(fmt, memoryview(buf)[p + 4:p + 4 + count * rec])


def _box_size(buf, off):
    size = struct.unpack_from('>I', buf, off)[0]
    return struct.unpack_from('>Q', buf, off + 8)[0] if size == 1 else size


def _raw(buf, found):
    off, size, _h = found
    return bytes(buf[off:off + size])


def _sample_times(buf, table, fmt, n):
    off, _, header = table
    if sum(count for count, _ in _runs(buf, off, header, fmt)) != n:
        raise Unreadable('sample sizes and timing counts do not agree')
    return chain.from_iterable(repeat(value, count) for count, value in _runs(buf, off, header, fmt))


def _key_groups(buf, stbl_start, stbl_end, n):
    """Samples a `rap ` or `sync` sample group marks (index in decoding order)."""
    marked = set()
    for typ, off, size, header in _boxes(buf, stbl_start, stbl_end):
        if typ != 'sbgp':
            continue
        version, p = _full(buf, off, header)
        gtype = bytes(buf[p:p + 4])
        if gtype not in (b'rap ', b'sync'):
            continue
        p += 8 if version == 1 else 4
        count = struct.unpack_from('>I', buf, p)[0]
        if p + 4 + 8 * count > off + size:
            raise Unreadable('sample group records and box size do not agree')
        i = 0
        for k in range(count):
            run, index = struct.unpack_from('>II', buf, p + 4 + 8 * k)
            if 0 < index <= 0x10000:
                marked.update(range(i, min(i + run, n)))
            i += run
    return marked


def _video_trak(buf, moov_start, moov_end):
    for typ, off, size, header in _boxes(buf, moov_start, moov_end):
        if typ != 'trak':
            continue
        mdia = _child(buf, off + header, off + size, 'mdia')
        if mdia is None:
            continue
        hdlr = _child(buf, mdia[0] + mdia[2], mdia[0] + mdia[1], 'hdlr')
        if hdlr and bytes(buf[hdlr[0] + hdlr[2] + 8:hdlr[0] + hdlr[2] + 12]) == b'vide':
            return off, size, header, mdia
    return None


def _edit_bounds(buf, trak, movie_ts, ts):
    off, size, header = trak[:3]
    edts = _child(buf, off + header, off + size, 'edts')
    elst = edts and _child(buf, edts[0] + edts[2], edts[0] + edts[1], 'elst')
    if not elst:
        return None, None
    version, p = _full(buf, elst[0], elst[2])
    count = struct.unpack_from('>I', buf, p)[0]
    fmt = '>Qqhh' if version == 1 else '>Iihh'
    rec = struct.calcsize(fmt)
    if p + 4 + count * rec > elst[0] + elst[1]:
        raise Unreadable('edit count and box size do not agree')
    if not count:
        raise Unreadable('the edit list is not one segment at normal speed')
    entries = _runs(buf, elst[0], elst[2], fmt)
    for _ in range(count - 1):
        if next(entries)[1] != -1:
            raise Unreadable('the edit list is not one segment at normal speed')
    duration, media_time, rate, fraction = next(entries)
    if media_time == -1 or (rate, fraction) != (1, 0):
        raise Unreadable('the edit list is not one segment at normal speed')
    return media_time, media_time + Fraction(duration * ts, movie_ts)


def _read(f, path, file_size, check_cancel):
    check_cancel()
    headers = {}
    for typ, off, size, header in _top_boxes(f, file_size, check_cancel):
        if typ == 'moof':
            raise Unreadable('the file is fragmented (moof boxes)')
        if typ in ('ftyp', 'moov'):
            if size > _MAX_METADATA_BYTES:
                raise Unreadable(f'{typ} exceeds the memory budget for direct copy')
            headers.setdefault(typ, (off, size, header))
    if 'moov' not in headers:
        raise Unreadable('the file has no moov box')
    moov_off, moov_size, moov_header = headers['moov']
    f.seek(moov_off)
    buf = f.read(moov_size)
    if len(buf) < moov_size:
        raise Unreadable('the moov box runs past the end of the file: the tables do not agree')
    if _child(buf, moov_header, moov_size, 'mvex'):
        raise Unreadable('the file is fragmented (mvex box)')
    mvhd = _child(buf, moov_header, moov_size, 'mvhd')
    trak = _video_trak(buf, moov_header, moov_size)
    if mvhd is None or trak is None:
        raise Unreadable('no video track in the file')
    toff, tsize, theader, mdia = trak
    mdhd = _child(buf, mdia[0] + mdia[2], mdia[0] + mdia[1], 'mdhd')
    minf = _child(buf, mdia[0] + mdia[2], mdia[0] + mdia[1], 'minf')
    stbl = minf and _child(buf, minf[0] + minf[2], minf[0] + minf[1], 'stbl')
    if not (mdhd and stbl):
        raise Unreadable('the video track has no sample table')
    s0, s1 = stbl[0] + stbl[2], stbl[0] + stbl[1]
    tables = {typ: (off, size, header) for typ, off, size, header in _boxes(buf, s0, s1)}
    for need in ('stsd', 'stts', 'stsc', 'stsz'):
        if need not in tables:
            raise Unreadable(f'the video track has no {need} table')
    co = tables.get('co64') or tables.get('stco')
    if co is None:
        raise Unreadable('the video track has no chunk offsets')

    # sample description: exactly one
    soff, ssize, sheader = tables['stsd']
    _v, p = _full(buf, soff, sheader)
    if struct.unpack_from('>I', buf, p)[0] != 1:
        raise Unreadable('the video track has several sample descriptions')
    entries = _boxes(buf, p + 4, soff + ssize)
    sample_entry = next(entries, None)
    if not sample_entry or next(entries, None) is not None:
        raise Unreadable('the video track has several sample descriptions')
    etype, eoff, esize, eheader = sample_entry
    entry = bytes(buf[eoff:eoff + esize])
    children = {typ: (off, size, header)
                for typ, off, size, header in _boxes(buf, eoff + eheader + _VSE_SKIP, eoff + esize)}
    length_size = 4
    if 'hvcC' in children:
        hoff, _hs, hh = children['hvcC']
        length_size = (buf[hoff + hh + 21] & 0x03) + 1
    conformant = etype == 'hvc1' and 'hvcC' in children and 'lhvC' in children

    # sizes
    _v, p = _full(buf, *tables['stsz'][::2])
    const, n = struct.unpack_from('>II', buf, p)
    sizes_start = p + 8
    record_bytes = 0 if const else 4 * n
    if sizes_start + record_bytes > tables['stsz'][0] + tables['stsz'][1] or const * n > file_size:
        raise Unreadable('sample size count, box and file sizes do not agree')
    if n > _MAX_INDEX_SAMPLES:
        raise Unreadable(f'{n} samples exceed the direct-copy index limit of {_MAX_INDEX_SAMPLES}')
    deltas = _sample_times(buf, tables['stts'], '>II', n)
    # QuickTime writers also use signed offsets in version 0.
    offsets = _sample_times(buf, tables['ctts'], '>Ii', n) if 'ctts' in tables else repeat(0, n)

    # chunks
    cotyp = 'co64' if 'co64' in tables else 'stco'
    chunk_offsets = [c[0] for c in _runs(buf, co[0], co[2], '>Q' if cotyp == 'co64' else '>I', n)]
    stsc = list(_runs(buf, tables['stsc'][0], tables['stsc'][2], '>III', len(chunk_offsets)))
    if any(desc != 1 for _f, _c, desc in stsc):
        raise Unreadable('the video track has several sample descriptions')
    firsts = [first for first, _p, _d in stsc]
    if not firsts or firsts[0] != 1 or any(b <= a for a, b in zip(firsts, firsts[1:])) \
            or firsts[-1] > len(chunk_offsets):
        raise Unreadable('the chunk map does not start at chunk 1 and climb: '
                         'the tables do not agree')
    addressed = sum(((stsc[k + 1][0] if k + 1 < len(stsc) else len(chunk_offsets) + 1) - first) * per
                    for k, (first, per, _d) in enumerate(stsc))
    if addressed != n:
        raise Unreadable(f'{n} sample sizes but the chunk map addresses {addressed} samples: '
                         'the tables do not agree')

    def chunks():
        i = 0
        for k, (first, per, _desc) in enumerate(stsc):
            last = stsc[k + 1][0] - 1 if k + 1 < len(stsc) else len(chunk_offsets)
            for chunk in range(first, last + 1):
                yield chunk_offsets[chunk - 1], i, per
                i += per

    def sample_sizes(i, per):
        begin = sizes_start + 4 * i
        return struct.iter_unpack('>I', memoryview(buf)[begin:begin + 4 * per])

    for pos, i, per in chunks():
        check_cancel()
        length = const * per if const else sum(size for size, in sample_sizes(i, per))
        if pos + length > file_size:
            raise Unreadable('sample chunk lies past the end of the file: the tables do not agree')

    if 'stss' in tables:
        keys = {k - 1 for (k,) in _runs(buf, tables['stss'][0], tables['stss'][2], '>I', n)}
    else:
        keys = set()
    keys |= _key_groups(buf, s0, s1, n)

    samples, dts = [], 0
    all_keys = 'stss' not in tables
    for pos, first, per in chunks():
        sizes = repeat(const, per) if const else (size for size, in sample_sizes(first, per))
        for i, size in enumerate(sizes, first):
            if i % 1024 == 0:
                check_cancel()
            delta = next(deltas)
            samples.append(Sample(i, pos, size, dts, dts + next(offsets), delta, all_keys or i in keys))
            dts += delta
            pos += size
    if not samples:
        raise Unreadable('the video track has no samples')

    ts = _timescale(buf, mdhd[0], mdhd[2])
    movie_ts = _timescale(buf, mvhd[0], mvhd[2])
    if not ts or not movie_ts:
        raise Unreadable('zero media or movie timescale')
    start, end = _edit_bounds(buf, (toff, tsize, theader), movie_ts, ts)
    end_tick = ceil(end) if end is not None else None
    shown_from = min((s.cts for s in samples if (start is None or s.cts >= start)
                      and (end_tick is None or s.cts < end_tick)), default=None)
    if shown_from is None:
        raise Unreadable('the edit list shows no picture of the track')

    keep = {}
    if 'ftyp' in headers:
        off, size, _ = headers['ftyp']
        f.seek(off)
        keep['ftyp'] = f.read(size)
    keep['mvhd'] = _raw(buf, mvhd)
    keep['tkhd'] = _raw(buf, _child(buf, toff + theader, toff + tsize, 'tkhd'))
    keep['mdhd'] = _raw(buf, mdhd)
    keep['hdlr'] = _raw(buf, _child(buf, mdia[0] + mdia[2], mdia[0] + mdia[1], 'hdlr'))
    for name in ('vmhd', 'dinf'):
        found = _child(buf, minf[0] + minf[2], minf[0] + minf[1], name)
        if found:
            keep[name] = _raw(buf, found)
    keep['stsd'] = _raw(buf, tables['stsd'])
    return VideoTrack(path=path, timescale=ts, movie_timescale=movie_ts, samples=samples,
                      shown_from=shown_from, entry=entry, entry_type=etype,
                      conformant=conformant, nal_length_size=length_size, boxes=keep,
                      shown_until=end)


def read_video_track(path, check_cancel=lambda: None):
    """The video track of `path`, from its tables. Raises Unreadable."""
    file_size = os.path.getsize(path)
    with open(path, 'rb') as f:
        try:
            return _read(f, str(path), file_size, check_cancel)
        except (struct.error, IndexError) as e:
            raise Unreadable(f'the tables are cut short ({e}): the tables do not agree') from e


def parse_file_bytes(data, path, file_size):
    """Same as read_video_track on bytes already in memory, with the file size
    given (a test can then pretend a file is larger than the bytes it holds)."""
    try:
        return _read(io.BytesIO(data), path, file_size, lambda: None)
    except (struct.error, IndexError) as e:
        raise Unreadable(f'the tables are cut short ({e}): the tables do not agree') from e


def nal_heads(f, sample, length_size, check_cancel=lambda: None):
    """(nal_unit_type, nuh_layer_id) of each NAL unit of `sample`, reading only
    the length and the two header bytes of each."""
    out, pos, end = [], sample.offset, sample.offset + sample.size
    while pos + length_size + 2 <= end:
        check_cancel()
        f.seek(pos)
        head = f.read(length_size + 2)
        if len(head) < length_size + 2:
            break
        length = int.from_bytes(head[:length_size], 'big')
        b0, b1 = head[length_size], head[length_size + 1]
        out.append(((b0 >> 1) & 0x3F, ((b0 & 0x01) << 5) | (b1 >> 3)))
        pos += length_size + length
    return out
