# -*- coding: utf-8 -*-
"""A disc played through a playlist, cut for an export (export-range lot 4).

The player plays such a disc as one timeline: segment after segment, each a
clip entered at its PlayItem IN and left before its OUT (bluray_disc.py).
Global time 0 is the first segment's IN, as for the player's sequence readers
and mpv's EDL. A range of that timeline becomes one window per clip it
touches, in the clip's own contract time (seconds since the clip's first
picture), the end INCLUDED (its last picture).

Rollback: SYLC_EXPORT_PLAYLIST=0 -> the segments are ignored (the export then
reads the first clip only, as before lot 4).
"""

import os
from dataclasses import dataclass

PLAYLIST_ENV = 'SYLC_EXPORT_PLAYLIST'


def playlist_allowed(environ=None):
    env = os.environ if environ is None else environ
    return str(env.get(PLAYLIST_ENV, '1')).strip() != '0'


class PlaylistError(ValueError):
    """The playlist cannot be exported as asked; the text says why."""


@dataclass
class Window:
    index: int              # segment
    path: str               # its clip
    local_start_s: float    # first picture, clip contract time
    local_end_s: float      # last picture (INCLUDED), clip contract time
    global_start_s: float   # the first picture on the global timeline
    to_segment_end: bool = False    # the window ends where its segment ends


def segments_of(desc, environ=None):
    """The playlist of a source description, or None (no playlist, or off)."""
    segs = (desc or {}).get('segments')
    if not segs or not playlist_allowed(environ):
        return None
    return list(segs)


def _duration(seg, i):
    d = float(seg.get('duration_s') or 0.0)
    if d <= 0.0:
        raise PlaylistError(f'segment {i + 1} ({seg.get("path")}) has no duration: '
                            'its entry and exit are unknown')
    return d


def offsets(segments):
    out, acc = [], 0.0
    for i, s in enumerate(segments):
        out.append(acc)
        acc += _duration(s, i)
    return out


def total_s(segments):
    return sum(_duration(s, i) for i, s in enumerate(segments))


def windows(segments, clip_origin_s, start_s, end_s, frame_s):
    """The windows of [start_s, end_s] (global, end included; None = open).
    `clip_origin_s(path)`: absolute time of the clip's first picture, on the
    clock the disc's in_s / out_s use."""
    tol = 0.4 * float(frame_s)
    offs = offsets(segments)
    total = total_s(segments)
    a = 0.0 if start_s is None else float(start_s)
    b = total - frame_s if end_s is None else float(end_s)
    if a > total - frame_s + tol:
        raise PlaylistError(f'the range starts at {a:.6f} s, past the playlist '
                            f'({total:.6f} s)')
    out = []
    for i, s in enumerate(segments):
        o, d = offs[i], _duration(s, i)
        ws, we = max(a, o), min(b, o + d - frame_s)
        if we < ws - tol:
            continue
        # The entry the player's own readers use: trim_head_s (0 when the IN
        # is within the disc's 50 ms of the clip's first picture), so that
        # picture and sound enter the clip where the player does.
        if 'trim_head_s' in s:
            local_in = float(s.get('trim_head_s') or 0.0)
        elif s.get('in_s') is not None:
            local_in = float(s['in_s']) - float(clip_origin_s(s['path']))
        else:
            local_in = 0.0
        out.append(Window(i, s['path'], ws - o + local_in, we - o + local_in, ws,
                          abs(we - (o + d - frame_s)) <= tol))
    if not out:
        raise PlaylistError(f'the range {a:.6f} .. {b:.6f} s holds no picture of the playlist')
    return out
