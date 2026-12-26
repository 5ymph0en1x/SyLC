# -*- coding: utf-8 -*-
"""Picture format for anamorphic-lens / constant-image-height theatres.

Two independent numbers, a horizontal and a vertical scale of the displayed
picture, are all the renderer knows. (1.0, 1.0) is OFF: every code path then
runs exactly as it did before this feature existed.

What they are for (a scope film on a 16:9 panel behind a 1.33x lens):

* the VERTICAL scale stretches the picture until its baked-in black bars fall
  off the panel -- 2.40 / 1.78 = 1.35 for a 2.40:1 film;
* the lens then widens everything by its own factor, so the HORIZONTAL scale
  only has to make up the difference: vertical / lens. With no stretch at all
  (a 16:9 film watched through a lens that stays in place) it is 1 / lens.

Both are kept independent because lenses range from 1.25x to 1.5x and films
from 1.85:1 to 2.55:1: `scale_for(format, lens)` is the geometry-preserving
pair for any combination, and nothing stops the viewer from trimming either
value by hand.

HOW the scale is applied is the same everywhere, and mirrored statement for
statement from native_renderer.cpp / yuv_framepack.frag.hlsl: each eye is
scaled about the centre of ITS OWN slot -- the window, its half for SBS/TAB,
the 1080-line slot of a frame-packed eye -- and clipped to that slot. Both
eyes therefore always show the same part of the picture.
"""

import math
from sylc.i18n import tr

NEUTRAL = (1.0, 1.0)
MIN_SCALE = 0.50
MAX_SCALE = 2.00
# The frame the film is delivered in (Blu-ray, and every 16:9 master).
CONTAINER_ASPECT = 16.0 / 9.0

# (label, aspect) of the picture inside the 16:9 frame. The first entry is
# "no bars to remove".
FORMATS = (
    ("16:9", CONTAINER_ASPECT),
    ("1.85:1", 1.85),
    ("2.00:1", 2.00),
    ("2.20:1", 2.20),
    ("2.35:1", 2.35),
    ("2.40:1", 2.40),
    ("2.55:1", 2.55),
)
# (label, horizontal expansion of the lens). A "1.33x" lens is 4/3: it turns
# a 16:9 panel into 2.37:1.
LENSES = (
    (tr("None"), 1.0),
    ("1.25x", 1.25),
    ("1.33x", 4.0 / 3.0),
    ("1.50x", 1.5),
)

# Stereo layouts, as the renderer numbers them.
MODE_2D, MODE_FRAMEPACK, MODE_SBS, MODE_TAB = 0, 1, 2, 3
# Shutter glasses: one eye over the whole surface, at a time. Laid out like 2D.
MODE_SHUTTER = 4

_FP_SLOT_ASPECT = 1920.0 / 1080.0
_FP_CANVAS_ASPECT = 1920.0 / 2205.0
_FP_TOP = 1080.0 / 2205.0
_FP_GAP_END = 1125.0 / 2205.0


# ------------------------------------------------------------------ values
def clean_scale(value):
    """One scale factor: finite, inside [MIN_SCALE, MAX_SCALE], 1.0 when unusable."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 0.0:
        return 1.0
    value = min(MAX_SCALE, max(MIN_SCALE, value))
    # A slider resting a hair off centre must still mean "off".
    if abs(value - 1.0) < 0.0005:
        return 1.0
    return round(value, 4)


def normalize(scale):
    """(horizontal, vertical) from anything; NEUTRAL when it cannot be read."""
    try:
        horizontal, vertical = scale
    except (TypeError, ValueError):
        return NEUTRAL
    return (clean_scale(horizontal), clean_scale(vertical))


def is_neutral(scale):
    return normalize(scale) == NEUTRAL


def clean_lens(value):
    """Lens expansion factor: 1.0 (none) .. 2.0."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value < 1.0:
        return 1.0
    return round(min(2.0, value), 4)


def vertical_for_format(aspect):
    """Vertical stretch that removes the bars of an `aspect` film from 16:9."""
    try:
        aspect = float(aspect)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(aspect) or aspect <= CONTAINER_ASPECT:
        return 1.0
    return clean_scale(aspect / CONTAINER_ASPECT)


def scale_for(format_aspect, lens=1.0):
    """The geometry-preserving (horizontal, vertical) for a film format seen
    through a lens: a circle stays a circle on the screen."""
    vertical = vertical_for_format(format_aspect)
    return (clean_scale(vertical / clean_lens(lens)), vertical)


def describe(scale, lens=1.0):
    """Which FORMATS entry the pair corresponds to under `lens`: its index, or
    None for a hand-set pair."""
    scale = normalize(scale)
    for index, (_label, aspect) in enumerate(FORMATS):
        wanted = scale_for(aspect, lens)
        if (abs(wanted[0] - scale[0]) < 0.004
                and abs(wanted[1] - scale[1]) < 0.004):
            return index
    return None


# ---------------------------------------------------------------- geometry
def _fit(inner_aspect, outer_aspect):
    """Fraction (h, v) of a slot an aspect-fitted picture covers."""
    if inner_aspect <= 0.0 or outer_aspect <= 0.0:
        return 1.0, 1.0
    if outer_aspect > inner_aspect:
        return inner_aspect / outer_aspect, 1.0
    return 1.0, outer_aspect / inner_aspect


def slot_fills(mode, out_w, out_h, source_aspect, scale):
    """(hfill, vfill): the share of one eye's slot its picture covers.

    Above 1 the picture overflows the slot and is cropped symmetrically;
    below 1 it leaves black bars. `source_aspect` is the aspect the renderer
    fits (the widget's source_aspect, or the decoded eye's own).
    """
    horizontal, vertical = normalize(scale)
    if mode == MODE_FRAMEPACK:
        if source_aspect >= _FP_SLOT_ASPECT:
            hfill, vfill = 1.0, _FP_SLOT_ASPECT / source_aspect
        else:
            hfill, vfill = source_aspect / _FP_SLOT_ASPECT, 1.0
    else:
        hfill, vfill = _fit(source_aspect, float(out_w) / float(max(1, out_h)))
    return hfill * horizontal, vfill * vertical


def visible_window(hfill, vfill):
    """(u0, v0, u1, v1): the part of the eye picture that is on screen."""
    def span(fill):
        if fill <= 1.0:
            return 0.0, 1.0
        margin = (fill - 1.0) / (2.0 * fill)
        return margin, 1.0 - margin
    u0, u1 = span(hfill)
    v0, v1 = span(vfill)
    return (u0, v0, u1, v1)


def slot_to_eye(slot_x, slot_y, hfill, vfill):
    """Slot coordinates (0..1) -> eye picture coordinates, or None in a bar."""
    hbar, vbar = (1.0 - hfill) * 0.5, (1.0 - vfill) * 0.5
    if (slot_x < hbar or slot_x > 1.0 - hbar
            or slot_y < vbar or slot_y > 1.0 - vbar):
        return None
    return ((slot_x - hbar) / hfill, (slot_y - vbar) / vfill)


def eye_uv_at(mode, out_w, out_h, source_aspect, scale, px, py):
    """Output pixel -> (eye, u, v) under a picture scale; None in black.

    eye is 0 (left / mono) or 1 (right). Only meaningful when the scale is
    not neutral for the main-window layouts: unscaled, the renderer shapes
    those with its viewport and the caller keeps using its historical mapping.
    """
    out_w, out_h = float(max(1, out_w)), float(max(1, out_h))
    if px < 0.0 or py < 0.0 or px >= out_w or py >= out_h:
        return None
    hfill, vfill = slot_fills(mode, out_w, out_h, source_aspect, scale)
    if mode == MODE_FRAMEPACK:
        # The physical 1920x2205 canvas keeps its aspect-fitted viewport.
        cw, ch = _fit(_FP_CANVAS_ASPECT, out_w / out_h)
        vw, vh = out_w * cw, out_h * ch
        vx, vy = (out_w - vw) * 0.5, (out_h - vh) * 0.5
        if px < vx or px >= vx + vw or py < vy or py >= vy + vh:
            return None
        sx, sy = (px - vx) / vw, (py - vy) / vh
        if sy < _FP_TOP:
            eye, slot_y = 0, sy / _FP_TOP
        elif sy > _FP_GAP_END:
            eye, slot_y = 1, (sy - _FP_GAP_END) / _FP_TOP
        else:
            return None
        slot_x = sx
    else:
        sx, sy = px / out_w, py / out_h
        eye, slot_x, slot_y = 0, sx, sy
        if mode == MODE_SBS:
            eye = 0 if sx < 0.5 else 1
            slot_x = sx * 2.0 if sx < 0.5 else (sx - 0.5) * 2.0
        elif mode == MODE_TAB:
            eye = 0 if sy < 0.5 else 1
            slot_y = sy * 2.0 if sy < 0.5 else (sy - 0.5) * 2.0
    uv = slot_to_eye(slot_x, slot_y, hfill, vfill)
    if uv is None:
        return None
    return (eye, uv[0], uv[1])


# ------------------------------------------------------------------ overlays
def keep_rect_visible(rect, window):
    """Slide an overlay rectangle (x, y, w, h in eye coordinates) back inside
    the visible window. Used for subtitles: a cue authored in the black bar of
    a scope disc would otherwise be stretched off the screen with the bar.
    Size is untouched -- the cue is part of the picture and scales with it."""
    x, y, w, h = rect
    u0, v0, u1, v1 = window

    def slide(pos, size, lo, hi):
        if size >= hi - lo:
            return lo + ((hi - lo) - size) * 0.5      # larger than the window: centre
        if pos < lo:
            return lo
        if pos + size > hi:
            return hi - size
        return pos

    return (slide(x, w, u0, u1), slide(y, h, v0, v1), w, h)


def map_rect_into(rect, window):
    """Lay an overlay rectangle designed for the whole picture out inside the
    visible window instead. Used for the in-picture playback HUD, which must
    keep its place on the SCREEN whatever part of the picture is shown."""
    x, y, w, h = rect
    u0, v0, u1, v1 = window
    du, dv = u1 - u0, v1 - v0
    return (u0 + x * du, v0 + y * dv, w * du, h * dv)


__all__ = [
    'CONTAINER_ASPECT', 'FORMATS', 'LENSES', 'MAX_SCALE', 'MIN_SCALE',
    'MODE_2D', 'MODE_FRAMEPACK', 'MODE_SBS', 'MODE_SHUTTER', 'MODE_TAB', 'NEUTRAL',
    'clean_lens', 'clean_scale', 'describe', 'eye_uv_at', 'is_neutral',
    'keep_rect_visible', 'map_rect_into', 'normalize', 'scale_for',
    'slot_fills', 'slot_to_eye', 'vertical_for_format', 'visible_window',
]
