# -*- coding: utf-8 -*-
"""A range of an MVC source: which access units reach the decoder, and which
time each picture that leaves it carries.

Pure logic, no Qt, no ctypes, no numpy: the MVC adapter of the exporter
(sylc.mvhevc_exporter.MVCAdapter) reads the access units and drives the
decoder; this module only decides.

Two questions, two answers.

*Where does decoding start?*  At the last START POINT at or before the entry
of the range: nothing before it is decoded, and it is found without knowing
the stream in advance (feed_plan). A start point is an IDR, or -- where the
caller trusts them -- a Blu-ray entry point; of the latter, the pictures that
follow it in the stream but are shown before it (the leading pictures of an
open GOP) lean on pictures that were never decoded, so they are not decoded
either.

*What time is this picture?*  The decoder hands pictures out in display
order and knows nothing of timestamps. The timestamps of the access units
given to it wait in a heap, and each picture that leaves takes the smallest
(PictureClock): exact as long as one access unit makes one picture, which the
adapter checks by counting, and as long as pictures leave in display order,
which the clock checks itself.

A third one came from a real file. *Does the decoder hold the parameter sets
the stream had at that point?*  An encoder may change its picture parameter
sets from one GOP to the next and send them with some start points only: a
decoder started on an IDR that carries none decodes it with whatever sets it
was given first, and the pictures are wrong until the sets come again. A
start point is clean for the pictures, not for the parameter sets. So a
reading that saw the stream from its first access unit replays the sets in
force at the start point (ParameterSets); a reading that sought, and saw
nothing of what came before, takes a start point only if it carries what its
own slices use, and checks every later slice the same way (ParameterAudit).
"""

import heapq
import os
from typing import NamedTuple, Optional

# Rollback: '0' decodes every access unit from the first one of the stream,
# whatever the range (the reference reading, as slow as the film is long).
SKIP_ENV = 'SYLC_EXPORT_RANGE_MVC_SKIP'

# How much of the stream may wait, undecoded, between a start point and the
# confirmation that it is the last one before the entry. Past it decoding
# starts anyway; a later start point still at or before the entry then
# restarts it. Only streams whose start points are minutes apart get there.
BUFFER_CAP_BYTES = 256 * 1024 * 1024


def skip_enabled(environ=None):
    env = os.environ if environ is None else environ
    return env.get(SKIP_ENV, '1') != '0'


class MvcRangeError(RuntimeError):
    """The range cannot be served exactly from this stream."""


class LateLanding(Exception):
    """The access units read hold no start point at or before the entry: the
    demuxer was positioned too far (or the stream has none before it)."""

    def __init__(self, first_start_ms=None):
        super().__init__(first_start_ms)
        self.first_start_ms = first_start_ms


class StaleParameters(Exception):
    """A slice uses a parameter set that was not sent since decoding started:
    what the decoder holds under that number cannot be vouched for."""


class Pair(NamedTuple):
    """One access unit: the base view and its dependent view."""
    ts_ms: int
    base: bytes
    dep: bytes
    # 'idr' | 'entry' | 'flagged' (the demuxer's keyframe flag) | 'first' (the
    # first access unit of a stream read from its beginning) | None
    start: Optional[str]
    dep_ts_ms: Optional[int] = None
    # On a start point of a stream read from its beginning: the parameter
    # sets in force just before it (Annex B), for a decoder that starts here.
    headers: bytes = b''
    # The playlist segment it was read from (lot 4); 0 for a single file.
    segment: int = 0


def container_kind(demuxer, dual, tables):
    """One name per SEEK MECHANISM, as sylc.export_range.SEEK_PROVEN lists
    them: proving one proves nothing about another. `tables` is what
    sylc.mvc_decoder._apply_bd_seek_tables set on the demuxer."""
    name = type(demuxer).__name__
    if name == 'MVCSSIFDemuxer':
        if dual:
            return 'dual-epmap' if tables else 'dual-plain'
        if tables == 'ssif-exact':
            return 'ssif-exact'
        return 'ssif-epmap' if tables else 'ssif-plain'
    return {'MVCM2TSDemuxer': 'm2ts',
            'MVCMatroskaDemuxer': 'matroska',
            'LavfH264Demuxer': 'lavf'}.get(name, name.lower())


# ---- parameter sets ----
_SPS, _PPS, _SPS_EXT, _SUBSET_SPS = 7, 8, 13, 15
_PARAMETER_SETS = (_SPS, _PPS, _SPS_EXT, _SUBSET_SPS)
_SLICES = (1, 5)                # of the base view
_SLICE_EXT = 20                 # of the dependent view (3 more header bytes)
_UNREAD_SLICES = (2, 3, 4, 19)  # data partitioning, auxiliary pictures


def nal_spans(buf):
    """(type, begin, end) of every NAL unit of an Annex-B buffer; buf[begin]
    is the NAL header byte."""
    n = len(buf)
    pos = buf.find(b'\x00\x00\x01')
    while pos >= 0:
        begin = pos + 3
        if begin >= n:
            return
        pos = buf.find(b'\x00\x00\x01', begin)
        end = n if pos < 0 else pos
        while end > begin and buf[end - 1] == 0:    # of the next start code
            end -= 1
        if end > begin:
            yield buf[begin] & 0x1F, begin, end


class ParameterSets:
    """The parameter sets a stream has sent so far, read from its first
    access unit. Each distinct one is kept once, in the order it LAST came:
    given to a decoder in that order, the last one it gets for a number is
    the last one the stream sent for it -- the sets in force -- without
    reading a single number."""

    def __init__(self):
        self._sets = {}             # NAL unit -> None, by last occurrence

    def note(self, annexb):
        buf = annexb if isinstance(annexb, bytes) else bytes(annexb)
        for kind, begin, end in nal_spans(buf):
            if kind in _PARAMETER_SETS:
                nal = buf[begin:end]
                self._sets.pop(nal, None)
                self._sets[nal] = None

    def replay(self):
        return b''.join(b'\x00\x00\x00\x01' + nal for nal in self._sets)


def _header_numbers(nal, skip, count):
    """The first `count` Exp-Golomb numbers after `skip` bytes of a NAL unit,
    emulation prevention removed. ValueError when they are not all there."""
    rbsp, zeros = bytearray(), 0
    for b in nal[skip:skip + 40]:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        rbsp.append(b)
        zeros = zeros + 1 if b == 0 else 0
    bits = ''.join(f'{b:08b}' for b in rbsp)
    out, index = [], 0
    for _ in range(count):
        one = bits.find('1', index)
        leading = one - index
        if one < 0 or leading > 31 or one + leading >= len(bits):
            raise ValueError('truncated header')
        out.append((1 << leading) - 1 + (int(bits[one + 1:one + 1 + leading], 2) if leading else 0))
        index = one + 1 + leading
    return out


class ParameterAudit:
    """Vouches that every slice given to a decoder uses parameter sets that
    were given to it too, in the access units themselves, since it started:
    the picture parameter set of the slice, and the sequence parameter set
    (the subset one for the dependent view) that one names. What a decoder
    was handed otherwise -- the header of the container -- does not count:
    the stream may have replaced it since."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._sps, self._subset, self._pps = set(), set(), {}
        self.slices = 0

    def feed(self, annexb):
        """Raises StaleParameters on the first slice that cannot be vouched for."""
        buf = annexb if isinstance(annexb, bytes) else bytes(annexb)
        for kind, begin, end in nal_spans(buf):
            try:
                if kind in (_SPS, _SUBSET_SPS):
                    # profile, constraints, level: three bytes, then the number
                    (self._sps if kind == _SPS else self._subset).add(
                        _header_numbers(buf[begin:begin + 48], 4, 1)[0])
                elif kind == _PPS:
                    pps_id, sps_id = _header_numbers(buf[begin:begin + 48], 1, 2)
                    self._pps[pps_id] = sps_id
                elif kind in _SLICES or kind == _SLICE_EXT:
                    skip = 4 if kind == _SLICE_EXT else 1
                    # first_mb_in_slice, slice_type, pic_parameter_set_id
                    pps_id = _header_numbers(buf[begin:begin + 48], skip, 3)[2]
                    sps_id = self._pps.get(pps_id)
                    if sps_id is None:
                        raise StaleParameters(f'picture parameter set {pps_id}')
                    if sps_id not in (self._subset if kind == _SLICE_EXT else self._sps):
                        raise StaleParameters(f'sequence parameter set {sps_id}')
                    self.slices += 1
                elif kind in _UNREAD_SLICES:
                    raise StaleParameters(f'a slice of a kind not read here (NAL {kind})')
            except ValueError:
                raise StaleParameters(f'a header that cannot be read (NAL {kind})') from None


def self_sufficient(*buffers):
    """True when these buffers -- one access unit -- hold at least one slice
    and carry every parameter set their slices use: a decoder that knows
    nothing can start on it."""
    audit = ParameterAudit()
    try:
        for buf in buffers:
            if buf:
                audit.feed(buf)
    except StaleParameters:
        return False
    return audit.slices > 0


def _size(pair):
    return len(pair.base or b'') + len(pair.dep or b'')


def feed_plan(pairs, entry_ms, tol_ms, cap_bytes=None, entry_segment=0):
    """Turn the access units read from the demuxer into orders for the decoder.

    Yields ('reset', None) -- a fresh decoding session is wanted before the
    next access unit -- and ('feed', pair). Raises LateLanding when the
    access units hold no start point at or before the entry.

    `entry_ms` is the time of the first picture wanted, on the clock of
    `Pair.ts_ms`; None feeds everything from the first access unit.
    On a playlist (lot 4) times are compared as (segment, time): the next
    clip's pre-roll comes after the previous clip whatever its times, and
    `entry_segment` is the segment the entry is in. A single file is all
    segment 0: nothing changes for it.
    """
    cap = BUFFER_CAP_BYTES if cap_bytes is None else cap_bytes
    if entry_ms is None:
        yield 'reset', None
        for pair in pairs:
            yield 'feed', pair
        return
    limit = (int(entry_segment), entry_ms + tol_ms)
    start_ts = None             # time of the start point decoding (re)starts from
    start_kind = None
    start_seg = 0
    buffer, held = [], 0        # access units since it, not given to the decoder yet
    engaged = False             # True once they were given: the rest follows
    for pair in pairs:
        key = (pair.segment, pair.ts_ms)
        if pair.start and key <= limit:
            # A (newer) start point at or before the entry: start over from
            # it. Whatever was decoded since the previous one was for nothing.
            start_ts, start_kind, start_seg = pair.ts_ms, pair.start, pair.segment
            buffer, held, engaged = [pair], _size(pair), False
            continue
        if start_ts is None:
            if pair.start or key > limit:
                # Past the entry and no start point yet: none can follow (a
                # start point is decoded before every picture shown after
                # it). Said now, not at the end of the film.
                raise LateLanding(pair.ts_ms if pair.start else None)
            continue                                # before any start point
        if pair.segment == start_seg and pair.ts_ms < start_ts and start_kind != 'first':
            continue                                # leading picture of an open GOP
        if engaged:
            yield 'feed', pair
            continue
        buffer.append(pair)
        held += _size(pair)
        if key > limit or pair.start or held > cap:
            engaged = True
            yield 'reset', None
            for waiting in buffer:
                yield 'feed', waiting
            buffer, held = [], 0
    if start_ts is None:
        raise LateLanding(None)
    if buffer:
        yield 'reset', None
        for waiting in buffer:
            yield 'feed', waiting


class PictureClock:
    """The time of each picture that leaves the decoder."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._waiting = []
        self._last = None
        self.fed_count = 0

    def fed(self, ts_ms, segment=0):
        """An access unit with this timestamp was given to the decoder. On a
        playlist the pictures of a segment all leave before those of the next
        one, whatever their times (the next one's pre-roll is on time the
        previous one already covered)."""
        heapq.heappush(self._waiting, (int(segment), int(ts_ms)))
        self.fed_count += 1

    def out_with_segment(self):
        """Same as out(), with the playlist segment of the picture."""
        if self._waiting:
            segment = self._waiting[0][0]
            return segment, self.out()
        return 0, self.out()

    def out(self):
        """The next picture in display order left the decoder: its time."""
        if not self._waiting:
            raise MvcRangeError('a picture left the decoder with no access unit waiting')
        key = heapq.heappop(self._waiting)
        ts = key[1]
        if self._last is not None and key <= self._last:
            raise MvcRangeError(
                f'display order violated: picture time {ts} ms after {self._last[1]} ms')
        self._last = key
        return ts
