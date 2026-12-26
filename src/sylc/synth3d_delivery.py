"""Bound the inference lead and promote an already uploaded mono frame."""
import itertools
import math
import os
import weakref
from collections import deque


_tokens = itertools.count(1)


class LeadCache:
    """The renderer owns the textures. Never keep a decoded frame alive.

    Each token is one-shot. Check the actual three decoder objects as well as
    PTS, so a seek, a new decode, and allocator address reuse all miss safely.
    """
    def __init__(self):
        self.entries = deque(maxlen=5)
        self.enabled = os.environ.get('SYLC_SYNTH3D_CACHE', '1') != '0'

    def offer(self, renderer, planes, pts):
        if not self.enabled or not hasattr(renderer, 'synth3d_reuse'):
            return renderer.synth3d_lead(*planes, pts)
        token = next(_tokens)
        if not renderer.synth3d_lead(*planes, pts, token):
            return False
        self.entries.append((pts, token, tuple(weakref.ref(p) for p in planes)))
        return True

    def reuse(self, renderer, planes, pts, scale):
        while self.entries and self.entries[0][0] <= pts:
            stamp, token, refs = self.entries.popleft()
            if stamp == pts and all(ref() is p for ref, p in zip(refs, planes)):
                return renderer.synth3d_reuse(token, scale)
        return False


def select_delivery_status(statuses):
    """Report any device failure first, then the active capture renderer.

    Display order differs from frame delivery order. Older native modules
    expose the lead only on the renderer feeding the shared depth service.
    """
    def priority(status):
        fields = dict(x.split('=', 1) for x in status.split() if '=' in x)
        if fields.get('state') == 'error':
            return 5
        if fields.get('state') != 'running':
            return 0
        owner = fields.get('lead_owner')
        try:
            lead = float(fields.get('lead_ms', 0))
        except ValueError:
            lead = 0.
        active = math.isfinite(lead) and lead > 0
        if owner == '1':
            return 4 if active else 3
        return 2 if owner is None and active else 1

    return max(statuses, key=priority)


def adjust_lead(decoder, status):
    """Update once per status poll. No new waits or requests on the GUI thread."""
    current = getattr(decoder, 'synth3d_lead_frames', 0)
    if not current or os.environ.get('SYLC_SYNTH3D_ADAPT_LEAD', '1') == '0':
        return
    fields = dict(x.split('=', 1) for x in status.split() if '=' in x)
    try:
        if fields['state'] != 'running' or fields.get('lead_owner') == '0':
            return
        gap = float(fields['pts_gap_ms'])
        pts = float(fields['depth_pts_ms']) + gap
        ready = float(fields['ready_pts_ms'])
        lead_ms = float(fields['lead_ms'])
        infer = float(fields['infer_ms'])
        period = float(getattr(decoder, 'target_frame_time', 0.)) * 1000.
    except (KeyError, ValueError, TypeError):
        return
    if not all(map(math.isfinite, (gap, pts, ready, lead_ms, infer, period))):
        return
    if gap < 0 or ready < 0 or lead_ms <= 0 or pts < 0:
        return
    if not 8 <= period <= 125:
        period = lead_ms / current
    if not 8 <= period <= 125:
        return
    last = getattr(decoder, '_lead_poll_pts', None)
    if last == pts:
        return
    decoder._lead_poll_pts = pts
    # A growing deficit is throughput-limited. Bound speculation by both
    # media time and the six-map history. Never change the audio clock.
    ceiling = min(5, max(2, int(249. / period)))
    late = gap > period * .5 or infer > period * .88
    early = ready - pts >= period * .85 and gap < .01 and infer < period * .8
    direction = 1 if late else -1 if early else 0
    votes = getattr(decoder, '_lead_votes', 0)
    if (last is not None and pts < last) or votes * direction <= 0:
        votes = 0
    votes += direction
    if votes >= 2 or votes <= -3 or current > ceiling:
        decoder.synth3d_lead_frames = max(2, min(ceiling, current + direction))
        votes = 0
    decoder._lead_votes = votes
