# -*- coding: utf-8 -*-
"""Exporting a range of a film instead of the whole of it.

No Qt and no import of the exporter here: this module holds the range itself
and the reader that hands out raw pictures together with their timestamps.

The range is two PICTURE timestamps, in seconds on the timeline, where 0 is
the timestamp of the first picture of the video stream:

  start_s   the first picture wanted         (None: from the first picture)
  end_s     the last picture wanted, INCLUDED (None: to the end)

A picture belongs to a bound when its timestamp is within `tolerance_s` of it.
"""

import collections
import json
import logging
import math
import os
import re
import subprocess
import threading
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Rollback: '0' reads the source linearly from its first picture and throws
# away what comes before the range, instead of seeking near it.
SEEK_ENV = 'SYLC_EXPORT_RANGE_SEEK'
# How long before the entry a seek aims, one attempt after the other; when
# every attempt lands after the entry the source is read linearly.
SEEK_GUARDS_S = (3.0, 15.0)
# How long a raw picture waits for the timestamp ffmpeg reports for it.
PTS_WAIT_S = 10.0


def seek_enabled(environ=None):
    env = os.environ if environ is None else environ
    return env.get(SEEK_ENV, '1') != '0'


def tolerance_s(frame_s):
    """How far a picture's timestamp may be from a bound and still be it."""
    return 0.4 * float(frame_s)


def _bound(value, name):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} is not a number: {value!r}') from None
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f'{name} must be a finite time >= 0, got {value!r}')
    return v


@dataclass(frozen=True)
class ExportRange:
    start_s: Optional[float]
    end_s: Optional[float]

    @classmethod
    def from_opts(cls, opts):
        """The range asked for in an exporter `opts` dict, or None when the
        whole film is wanted. Raises ValueError on a range that makes no sense."""
        start = _bound((opts or {}).get('range_start_s'), 'range_start_s')
        end = _bound((opts or {}).get('range_end_s'), 'range_end_s')
        if start is None and end is None:
            return None
        if start is not None and end is not None and end < start:
            raise ValueError(f'range ends ({end}) before it starts ({start})')
        return cls(start, end)

    def span_s(self, frame_s):
        """Duration of the range, its last picture included; None when the
        range runs to the end of the film."""
        if self.end_s is None:
            return None
        return self.end_s - (self.start_s or 0.0) + float(frame_s)

    def expected_frames(self, fps, duration_s):
        """How many pictures the range should hold. An estimate for progress
        and ETA only: what decides that a range is complete is the timestamp
        of its first and last picture, never this count."""
        start = self.start_s or 0.0
        if self.end_s is not None:
            return max(1, int(round((self.end_s - start) * float(fps))) + 1)
        if not duration_s or float(duration_s) <= 0.0:
            return 0                    # open end, length of the film unknown
        return max(1, int(round((float(duration_s) - start) * float(fps))))


class RangeGate:
    """The range rules, fed with one picture time after the other.

    The same rules for every kind of source: whoever decodes the pictures (the
    ffmpeg CLI, our HEVC reader, the MVC decoder) asks the gate what to do
    with each one, in display order, by its time on the timeline.

    admit(t) answers:
      'skip'    -- before the range (and before its pre-roll): drop it;
      'preroll' -- before the range but wanted by the caller to warm a
                   temporal state: hand it out, it is not part of the range;
      'take'    -- inside the range;
      'last'    -- the last picture of the range: hand it out and stop;
      'fail'    -- the range cannot be served exactly; `error` says why.
    """

    def __init__(self, rng, frame_s, preroll_s=0.0):
        self._rng = rng
        self._tol = tolerance_s(frame_s)
        self._preroll = max(0.0, float(preroll_s or 0.0))
        self.started = rng.start_s is None
        self.finished = False
        self.error = None
        self.first_pts_s = None
        self.last_pts_s = None

    def admit(self, t):
        rng, tol = self._rng, self._tol
        if rng.start_s is not None and t < rng.start_s - self._preroll - tol:
            return 'skip'
        if not self.started and t >= rng.start_s - tol:
            if t > rng.start_s + tol:
                self.error = (f'no picture at the range start {rng.start_s:.6f} s '
                              f'(the next one is at {t:.6f} s)')
                return 'fail'
            self.started = True
        if rng.end_s is not None and t > rng.end_s + tol:
            self.error = (f'no picture at the range end {rng.end_s:.6f} s '
                          f'(the next one is at {t:.6f} s)')
            return 'fail'
        if not self.started:
            return 'preroll'
        if self.first_pts_s is None:
            self.first_pts_s = t
        self.last_pts_s = t
        if rng.end_s is not None and t >= rng.end_s - tol:
            self.finished = True
            return 'last'
        return 'take'

    def before(self, t):
        """True when a picture at `t` is before the range and its pre-roll:
        admit() would skip it."""
        rng = self._rng
        return rng.start_s is not None and t < rng.start_s - self._preroll - self._tol

    def source_ended(self):
        """The source has no more pictures: say so if the range wanted more."""
        rng = self._rng
        if self.finished or self.error:
            return
        if not self.started:
            self.error = (f'no picture at the range start {rng.start_s:.6f} s '
                          f'(the source ended before it)')
        elif rng.end_s is not None:
            self.error = (f'source ended before the range end {rng.end_s:.6f} s'
                          + (f' (last picture at {self.last_pts_s:.6f} s)'
                             if self.last_pts_s is not None else ''))


# Seeking is earned (design, 5.3): a kind of source may seek only inside the
# containers where the seek was PROVEN to give the same pictures as a read
# without seek, on real files, by tools_dev/export_range_check.py; the results
# are written in docs/superpowers/proofs/. Every other container reads without
# seeking: slower start, exact result. A test refuses a name here that has no
# written proof.
SEEK_PROVEN = {
    'mvhevc': frozenset({'isobmff'}),
    'mvc': frozenset({'ssif-exact', 'ssif-epmap', 'ssif-plain', 'dual-epmap', 'dual-plain',
                      'matroska'}),
}


# Of which kind the start point of a seek may be, container by container: the
# kinds the rows of the proofs entered, no other ('flagged' is the demuxer's
# key flag, 'entry' a Blu-ray entry point, 'key' an MV-HEVC key picture). An
# IDR is not in the table and needs no row: nothing refers across it by the
# codec's own definition, and every reading without seek starts on one.
_DISC = frozenset({'flagged', 'entry'})
SEEK_STARTS = {
    'mvhevc': {'isobmff': frozenset({'key'})},
    'mvc': {'ssif-exact': _DISC, 'ssif-epmap': _DISC, 'ssif-plain': _DISC,
            'dual-epmap': _DISC, 'dual-plain': _DISC,
            'matroska': frozenset({'flagged'})},
}


def seek_allowed(source_kind, container, environ=None):
    """True when this kind of source may seek inside this container."""
    return seek_enabled(environ) and container in SEEK_PROVEN.get(source_kind, ())


def seek_start_allowed(source_kind, container, start):
    """True when a seek inside this container may start decoding on a start
    point of this kind."""
    return start == 'idr' or start in SEEK_STARTS.get(source_kind, {}).get(container, ())


# A source that skips one picture time (an access unit its demuxer lost, a
# view without its pair) must not shorten the range nor slide every later
# picture against the sound: the slot holds the picture on screen then, as
# cfr_slots does for the sources ffmpeg decodes. Past this much the times do
# not skip, they jump (a splice, a clock that restarts): nothing to hold.
HOLE_LIMIT_S = 1.0


class TimeJump(ValueError):
    """Two consecutive pictures are further apart than a hole can be."""


def missing_slots(prev_s, t_s, frame_s, limit_s=HOLE_LIMIT_S):
    """Times of the grid slots the source has no picture for, between two
    consecutive pictures of a constant-rate source ([] for neighbours)."""
    gap = float(t_s) - float(prev_s)
    count = int(round(gap / float(frame_s))) - 1
    if count < 1:
        return []
    if gap > limit_s:
        raise TimeJump(f'picture times jump from {prev_s:.3f} s to {t_s:.3f} s')
    return [prev_s + k * frame_s for k in range(1, count + 1)]


def cfr_slots(timed_frames, frame_s):
    """Lay timestamped pictures on a constant-rate grid anchored on the first.

    The encoder is fed a constant rate. Slot k stands for the time
    first + k * frame_s and holds the picture that is on screen then: the
    latest one whose timestamp is not after it (within the tolerance). A
    constant-rate source fills one slot per picture, untouched. Where a
    variable-rate source leaves a gap the picture on screen is held, and of
    two pictures falling in one slot the later one is kept, so the range keeps
    its real duration and the sound stays in step. The first and the last
    picture are always handed out.

    `timed_frames` yields (timestamp seconds, picture); pictures come out."""
    tol = tolerance_s(frame_s)
    first_t = None
    held = None
    pending = False
    k = 0
    for t, data in timed_frames:
        if first_t is None:
            first_t, held, k = t, data, 1
            yield data
            continue
        while first_t + k * frame_s + tol < t:
            yield held
            pending = False
            k += 1
        held, pending = data, True
    if pending:
        yield held


# ---------------------------------------------------------------------------
# Where the source's clocks start
# ---------------------------------------------------------------------------
# format_start_s: the container's start time. ffmpeg's `-ss` before `-i`
#                 counts from it.
# video_start_s:  the timestamp of the first picture of the video stream.
#                 Timeline zero.
TimeOrigin = collections.namedtuple('TimeOrigin', 'format_start_s video_start_s')


def _seconds(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def probe_time_origin(path, ffprobe='ffprobe', creationflags=0, video_stream=0):
    r = subprocess.run(
        [ffprobe, '-v', 'error', '-select_streams', 'v:%d' % int(video_stream),
         '-show_entries',
         'format=start_time:stream=start_time', '-of', 'json', path],
        capture_output=True, text=True, creationflags=creationflags)
    if r.returncode != 0:
        raise RuntimeError(f'ffprobe failed on {os.path.basename(path)} '
                           f'(rc={r.returncode}): {(r.stderr or "").strip()[-300:]}')
    try:
        data = json.loads(r.stdout or '{}')
    except ValueError as e:
        raise RuntimeError(f'ffprobe returned unparsable JSON for '
                           f'{os.path.basename(path)}: {e}') from None
    streams = data.get('streams') or []
    if not streams:
        raise RuntimeError(f'no video stream found in {os.path.basename(path)}')
    return TimeOrigin(_seconds((data.get('format') or {}).get('start_time')),
                      _seconds(streams[0].get('start_time')))


def probe_audio_start(path, ffprobe='ffprobe', creationflags=0):
    """Timestamp of the first sample of the first sound stream, on the same
    clock as TimeOrigin; None when it cannot be read."""
    try:
        r = subprocess.run(
            [ffprobe, '-v', 'error', '-select_streams', 'a:0', '-show_entries',
             'stream=start_time', '-of', 'json', path],
            capture_output=True, text=True, creationflags=creationflags)
        streams = json.loads(r.stdout or '{}').get('streams') or []
        value = float(streams[0].get('start_time'))
    except (OSError, ValueError, TypeError, IndexError):
        return None
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------------------
# Raw pictures with their timestamps
# ---------------------------------------------------------------------------
_passthrough_cache = {}


def ffmpeg_passthrough_args(ffmpeg='ffmpeg', help_text=None):
    """The option that stops ffmpeg from duplicating or dropping pictures to
    fit a constant rate. `-fps_mode` replaced `-vsync` in ffmpeg 5.1; later
    builds no longer accept the old spelling. Without it a seek that lands
    after its target comes out padded with copies of its first picture
    (measured: 140 pictures written for 96 decoded)."""
    if help_text is None:
        help_text = _passthrough_cache.get(ffmpeg)
        if help_text is None:
            try:
                help_text = subprocess.run(
                    [ffmpeg, '-hide_banner', '-h', 'full'], capture_output=True,
                    text=True, timeout=30,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout or ''
            except Exception:
                help_text = ''
            _passthrough_cache[ffmpeg] = help_text
    if '-fps_mode' in help_text or not help_text:
        return ('-fps_mode', 'passthrough')
    return ('-vsync', 'passthrough')


_SHOWINFO_TIME_BASE = re.compile(rb'Parsed_showinfo.*?config in time_base:\s*(\d+)/(\d+)')
# Not anchored on the "[Parsed_showinfo" head of the line: a decoder thread
# can write its own message over it (seen: "[h264 @ ..] Late SEIn:   1 pts:").
_SHOWINFO_PICTURE = re.compile(rb'n:\s*(\d+)\s+pts:\s*(\S+)\s+pts_time:\s*(\S+)')

# A timestamp line cut by another thread's message is lost: the read is done
# again, that many times at most, before the range is given up.
LOG_RETRIES = 2

# Pictures up to this long before the first one wanted still cross the pipe,
# so the reader sees where the decode landed; everything earlier is dropped
# inside ffmpeg.
SELECT_MARGIN_S = 0.5


class ShowinfoClock:
    """The timestamp of each picture, read from ffmpeg's showinfo log lines.

    The time is the picture's integer `pts` multiplied by the time base
    showinfo prints once at start-up, not the `pts_time` text: ffmpeg before
    version 7 prints that text with six significant digits, which is 10 ms
    steps past 1,000 s and 0.1 s past 10,000 s -- two neighbouring pictures
    then read the same. The text is used only when no time base was seen."""

    def __init__(self):
        self.time_base = None            # (numerator, denominator)

    def stamp(self, line):
        """None when `line` is not a picture line; else the picture's time in
        seconds, NaN when the line carries no usable timestamp (the picture
        must still be counted, or every later one is paired with the wrong
        time)."""
        got = self.picture(line)
        return None if got is None else got[1]

    def picture(self, line):
        """None when `line` is not a picture line; else (n, time): the rank
        showinfo gives the picture, from 0, and its time as stamp() has it.
        The rank is what pairs a time with a picture: ffmpeg's threads share
        the log, and a line cut by another one's message is simply missing."""
        m = _SHOWINFO_PICTURE.search(line)
        if not m:
            if self.time_base is None:
                tb = _SHOWINFO_TIME_BASE.search(line)
                if tb and int(tb.group(2)) > 0 and int(tb.group(1)) > 0:
                    self.time_base = (int(tb.group(1)), int(tb.group(2)))
            return None
        n = int(m.group(1))
        try:
            if self.time_base is not None:
                return n, int(m.group(2)) * self.time_base[0] / self.time_base[1]
            value = float(m.group(3))
        except ValueError:
            return n, float('nan')
        return n, (value if math.isfinite(value) else float('nan'))


def _kill(proc):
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


class TimedFrameReader:
    """ffmpeg decodes `path` to raw yuv420p (or `pix_fmt`) pictures on a pipe and `frames()`
    hands them out as (timeline seconds, bytes), limited to `rng`.

    Every picture is paired with the timestamp ffmpeg's showinfo filter logs
    for it, so the reader KNOWS which picture it holds instead of trusting a
    seek. It starts ffmpeg a guard before the range and checks where the
    decode landed: a landing after the first picture wanted (a transport
    stream lands on the NEXT keyframe, up to a whole GOP late) is thrown away
    and tried again from further back, and at last from the first picture of
    the file, which cannot be late. Nothing is handed out before a landing is
    accepted.

    `preroll_s` asks for the pictures of that long before the range as well;
    `in_range()` tells them apart.

    `cancel` is looked at between pictures; it does not interrupt a read that
    is waiting on ffmpeg. The owner must also kill the process it received
    through `on_proc` (the adapters do).

    After `frames()` is exhausted: `error` (None when the range came out
    whole), `first_pts_s` / `last_pts_s` (first and last picture handed out
    inside the range), `attempts` (guards tried; None is the linear read),
    `pictures_read` (pictures that crossed the pipe, all attempts),
    `log_retries` (reads done again because ffmpeg's log lost a timestamp
    line) and `commands`.
    """

    def __init__(self, *, ffmpeg, path, frame_bytes, origin, frame_s, rng,
                 preroll_s=0.0, vf_prefix='', seek=True, guards=SEEK_GUARDS_S,
                 passthrough_args=('-fps_mode', 'passthrough'), creationflags=0,
                 cancel=None, on_proc=None, video_stream=0, pix_fmt='yuv420p',
                 autorotate=True):
        self._ffmpeg = ffmpeg
        self._pix_fmt = pix_fmt         # 'yuv420p10le' for an HDR source kept in 10 bits
        self._autorotate = autorotate   # False: a rotated packed file is read as stored
        self._path = path
        self._video_stream = int(video_stream)
        self._fb = int(frame_bytes)
        self._origin = origin
        self._rng = rng
        self._frame_s = float(frame_s)
        self._tol = tolerance_s(frame_s)
        self._preroll = max(0.0, float(preroll_s or 0.0))
        self._vf_prefix = vf_prefix or ''
        self._seek = bool(seek)
        self._guards = tuple(guards or ())
        self._passthrough = tuple(passthrough_args)
        self._flags = creationflags
        self._cancel = cancel if cancel is not None else threading.Event()
        self._on_proc = on_proc
        self.error = None
        self.first_pts_s = None
        self.last_pts_s = None
        self.attempts = []
        self.commands = []
        self.pictures_read = 0
        self.log_retries = 0
        self._handed = 0            # pictures handed out, all reads together
        self._lost = None           # what to say when a timestamp line stays lost

    @property
    def vf(self):
        """The filter chain: pictures well before the range are dropped first
        (inside ffmpeg, before any tone-mapping -- carried to Python one by
        one, a read from the start of a film takes an hour to reach its
        second half), then the caller's filters, then the timestamps."""
        chain = []
        if self._rng.start_s is not None:
            first_kept = self._rng.start_s - self._preroll - SELECT_MARGIN_S
            if first_kept > 0.0:
                chain.append("select='gte(t,%.6f)'" % (self._origin.video_start_s + first_kept))
        if self._vf_prefix:
            chain.append(self._vf_prefix)
        chain.append('showinfo=checksum=0')
        return ','.join(chain)

    def in_range(self, timeline_s):
        """False for a pre-roll picture."""
        return self._rng.start_s is None or timeline_s >= self._rng.start_s - self._tol

    def _first_wanted_s(self):
        return max(self._rng.start_s - self._preroll, 0.0)

    def _seek_arg(self, guard):
        """Value of `-ss` for this guard, or None when the attempt starts at
        the first picture of the file."""
        if guard is None or not self._seek or self._rng.start_s is None:
            return None
        ss = (self._origin.video_start_s + self._rng.start_s - self._preroll
              - guard - self._origin.format_start_s)
        return ss if ss > 0.0 else None

    def _command(self, ss):
        cmd = [self._ffmpeg, '-hide_banner', '-nostats', '-loglevel', 'info', '-nostdin']
        if ss is not None:
            cmd += ['-ss', f'{ss:.6f}']
        if not self._autorotate:
            cmd.append('-noautorotate')
        cmd += ['-copyts', '-i', self._path, '-map', f'0:v:{self._video_stream}', *self._passthrough,
                '-vf', self.vf, '-f', 'rawvideo', '-pix_fmt', self._pix_fmt, '-']
        return cmd

    def frames(self):
        tries = [g for g in self._guards if self._seek_arg(g) is not None]
        tries.append(None)
        for guard in tries:
            if self._cancel.is_set():
                return
            self.attempts.append(guard)
            if guard is None and self._rng.start_s:
                logger.info('[EXPORT] range read: from the first picture of the file%s',
                            '' if self._seek else f' ({SEEK_ENV}=0)')
            for again in range(LOG_RETRIES + 1):
                if again:
                    self.log_retries += 1
                    logger.warning("[EXPORT] range read: ffmpeg's log lost the timestamp of "
                                   'a picture -> reading again (%d picture(s) already handed '
                                   'out are not sent twice)', self._handed)
                late = yield from self._attempt(guard, self._handed)
                if late != 'lost' or self._cancel.is_set():
                    break
            if late == 'lost':
                self.error = self._lost
                return
            if not late:
                return
            logger.info('[EXPORT] range read: the seek %.1f s before the range landed '
                        'after its first picture -> trying further back', guard)

    def _read_frame(self, pipe):
        # readinto a buffer made once per picture: pipe.read(n) allocates n
        # bytes for every chunk the pipe hands over, however small.
        buf = bytearray(self._fb)
        view = memoryview(buf)
        got = 0
        while got < self._fb:
            k = pipe.readinto(view[got:])
            if not k:
                break
            got += k
        view.release()
        return bytes(buf) if got == self._fb else bytes(buf[:got])

    def _attempt(self, guard, skip=0):
        """One ffmpeg run. Returns True when it landed too late to be used
        (nothing was handed out), False when it is the reader's answer, and
        'lost' when ffmpeg's log did not give the timestamp of a picture: the
        same run done again hands out the rest, `skip` being the pictures of
        the range already handed out."""
        rng, tol = self._rng, self._tol
        ss = self._seek_arg(guard)
        cmd = self._command(ss)
        self.commands.append(cmd)
        # bufsize=0: a buffered stderr read waits for a full block, and at the
        # end of the stream the last timestamp line would never arrive while
        # ffmpeg itself waits for us to read the picture it goes with.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                bufsize=0, creationflags=self._flags)
        if self._on_proc is not None:
            self._on_proc(proc)
        stamps = {}                 # showinfo's rank of the picture -> its time
        top = [-1]                  # highest rank seen
        tail = collections.deque(maxlen=32)
        cv = threading.Condition()
        ended = [False]

        clock = ShowinfoClock()

        def read_log():
            pending = b''
            try:
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    *lines, pending = (pending + chunk).replace(b'\r', b'\n').split(b'\n')
                    for line in lines:
                        value = clock.picture(line)
                        if value is not None:
                            with cv:
                                stamps.setdefault(value[0], value[1])
                                top[0] = max(top[0], value[0])
                                cv.notify_all()
                        elif line.strip() and b'Parsed_showinfo' not in line:
                            tail.append(line)
            except Exception:
                pass
            with cv:
                ended[0] = True
                cv.notify_all()

        log_thread = threading.Thread(target=read_log, daemon=True)
        log_thread.start()

        def log_tail():
            return b' | '.join(list(tail)[-4:]).decode('utf-8', 'replace').strip()[-400:]

        n = 0                       # pictures read from the pipe in this attempt
        taken = 0                   # pictures of the range met in this attempt
        gate = RangeGate(rng, self._frame_s, self._preroll)
        finished = False
        torn = 0
        eof = False
        try:
            while not self._cancel.is_set():
                data = self._read_frame(proc.stdout)
                if len(data) < self._fb:
                    eof, torn = True, len(data)
                    break
                deadline = PTS_WAIT_S
                with cv:
                    # The line of picture n, or the proof that it will not
                    # come: a later picture's line is there already.
                    while (n not in stamps and top[0] <= n and not ended[0]
                           and deadline > 0):
                        if self._cancel.is_set():
                            break
                        cv.wait(0.1)
                        deadline -= 0.1
                    if n not in stamps and ended[0]:
                        cv.wait(0.2)        # the log thread's last lines
                    stamp = stamps.get(n)
                if self._cancel.is_set():
                    break
                if stamp is None:
                    # Never the time of a neighbour: the read is done again.
                    self._lost = (f'ffmpeg reported no timestamp for frame {n} '
                                  f'(its log line was lost, {LOG_RETRIES + 1} reads)')
                    return 'lost'
                if stamp != stamp:                             # NaN
                    self.error = f'ffmpeg reported no timestamp for frame {n}'
                    return False
                t = stamp - self._origin.video_start_s
                n += 1
                self.pictures_read += 1
                if n == 1 and ss is not None and t > self._first_wanted_s() + tol:
                    return True                                   # landed late
                verdict = gate.admit(t)
                if verdict == 'skip':
                    continue
                if verdict == 'fail':
                    self.error = gate.error
                    return False
                self.first_pts_s, self.last_pts_s = gate.first_pts_s, gate.last_pts_s
                taken += 1
                if taken > skip:
                    self._handed += 1
                    yield t, data
                if verdict == 'last':
                    finished = True
                    break
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            rc = None
            if eof and not self._cancel.is_set():
                try:
                    rc = proc.wait(timeout=20)
                except Exception:
                    rc = None
                log_thread.join(timeout=2)
            _kill(proc)
        if finished or self._cancel.is_set():
            return False
        # The pipe ended on its own before the range did.
        if ss is not None and n == 0:
            return True                     # the seek went past the last keyframe
        if torn:
            self.error = (f'source decode ended mid-frame ({torn} of {self._fb} bytes): '
                          f'the stream is truncated or corrupt'
                          + (f': {log_tail()}' if log_tail() else ''))
        elif rc not in (0, None):
            self.error = (f'ffmpeg decode of the source failed (rc={rc})'
                          + (f': {log_tail()}' if log_tail() else ''))
        else:
            gate.source_ended()
            self.error = gate.error
        return False
