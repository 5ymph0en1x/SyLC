# -*- coding: utf-8 -*-
"""The IN / OUT marks of the range bar (export-range lot 6), without Qt.

A mark holds the timestamp of the picture the player shows, never a free time:
the bar sets it from shown_picture_time(). The rules (design 5.1):

- opening: IN is the picture shown, OUT is the end of the film (None);
- the marks never cross: IN set after OUT sends OUT to the end of the film,
  OUT set before IN sends IN to the start; a range lasts at least a second
  (Direct copy: at least one interval between cut points);
- arrows move the last mark touched by a picture, Shift by a second; in
  Direct copy they go from cut point to cut point, and the marks snap: IN back
  to a start, OUT forward to an end. Going to Direct copy moves the marks out
  to the cut points around them; going back moves nothing.
"""

import bisect
import os
from sylc.i18n import tr

MODES = {'copy': tr('Direct copy'), 'quality': tr('Quality'), 'fast': tr('Fast')}
MIN_SPAN_S = 1.0


class RangeMarks:
    def __init__(self, duration_s, frame_s, mode='quality', points=None):
        self.duration_s = float(duration_s)
        self.frame_s = float(frame_s)
        self.mode = mode
        self.points = points            # export_range_copy.CutPoints in Direct copy
        self.start_s = 0.0
        self.end_s = None               # None: the end of the film
        self.last = 'in'

    # ---- reading
    @property
    def span_s(self):
        return (self.duration_s if self.end_s is None else self.end_s) - self.start_s

    @property
    def out_s(self):
        """OUT as a time (the end of the film when it is open)."""
        return self.duration_s if self.end_s is None else self.end_s

    def _copy(self):
        return self.mode == 'copy' and self.points is not None and self.points.starts

    def _min_span(self):
        return 0.0 if self._copy() else MIN_SPAN_S

    def min_span(self):
        """The shortest range: a second (Direct copy: one interval)."""
        return self._min_span()

    # ---- snapping (Direct copy)
    def _snap_in(self, t):
        starts = self.points.starts
        i = bisect.bisect_right(starts, t + 0.4 * self.frame_s)
        return starts[max(i - 1, 0)]

    def _snap_out(self, t):
        ends = self.points.ends
        i = bisect.bisect_left(ends, t - 0.4 * self.frame_s)
        return ends[i] if i < len(ends) else None

    # ---- setting
    def open_at(self, t):
        self.end_s = None
        self.set_in(t)

    def set_in(self, t):
        t = min(max(0.0, float(t)), max(0.0, self.duration_s - self.frame_s))
        if self._copy():
            t = self._snap_in(t)
        self.start_s = t
        if self.end_s is not None and t > self.end_s - self._min_span():
            self.end_s = None           # crossed: OUT goes to the end of the film
        self.last = 'in'

    def set_out(self, t):
        t = min(max(0.0, float(t)), self.duration_s)
        if self._copy():
            t = self._snap_out(t)
        self.end_s = t
        if t is not None and t < self.start_s + self._min_span():
            self.start_s = self.points.starts[0] if self._copy() else 0.0
        self.last = 'out'

    def nudge(self, direction, second=False):
        """Move the last mark touched: a picture (or a cut point), Shift a second."""
        d = 1 if direction > 0 else -1
        cur = self.start_s if self.last == 'in' else self.out_s
        if self._copy():
            pts = self.points.starts if self.last == 'in' else self.points.ends
            want = cur + d * (MIN_SPAN_S if second else 0.0)
            if d > 0:
                i = bisect.bisect_right(pts, max(want, cur) + 0.4 * self.frame_s)
                t = pts[i] if i < len(pts) else pts[-1]
            else:
                i = bisect.bisect_left(pts, min(want, cur) - 0.4 * self.frame_s)
                t = pts[max(i - 1, 0)]
        else:
            t = cur + d * (MIN_SPAN_S if second else self.frame_s)
        (self.set_in if self.last == 'in' else self.set_out)(t)

    def set_mode(self, mode, points=None):
        """Direct copy moves the marks out to the cut points around them;
        Quality / Fast move nothing."""
        self.mode = mode
        if points is not None:
            self.points = points
        if self._copy():
            self.start_s = self._snap_in(self.start_s)
            if self.end_s is not None:
                self.end_s = self._snap_out(self.end_s)

    def export_opts(self, mode=None):
        mode = mode or self.mode
        opts = {'quality': 'fast' if mode == 'fast' else 'quality',
                'range_start_s': self.start_s}
        if self.end_s is not None:
            opts['range_end_s'] = self.end_s
        if mode == 'copy':
            opts['range_copy'] = True
        return opts


# ---- texts
def hms(t):
    s = int(round(max(0.0, float(t))))
    return f'{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}'


def duration_text(span_s):
    s = int(round(max(0.0, float(span_s))))
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    if h:
        return tr('{h} h {m:02d} min {s:02d} s', h=h, m=m, s=sec)
    if m:
        return tr('{m} min {s} s', m=m, s=sec)
    return tr('{s} s', s=sec)


def range_suffix(start_s, end_s):
    def part(t):
        s = int(round(max(0.0, float(t))))
        return f'{s // 3600:02d}h{s % 3600 // 60:02d}m{s % 60:02d}s'
    return f'_MVHEVC_{part(start_s)}-{part(end_s)}'


def out_name(source_path, start_s, end_s):
    """The file proposed for a range: never the name of a whole export."""
    base, _ext = os.path.splitext(source_path)
    return base + range_suffix(start_s, end_s) + '.mov'


def progress_label(mode, start_s, end_s):
    return (f'{MODES.get(mode, mode)} · {duration_text(end_s - start_s)} '
            f'({hms(start_s)} → {hms(end_s)})')
