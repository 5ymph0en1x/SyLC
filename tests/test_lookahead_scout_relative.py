"""The scout must see the hard cuts of a dark film (2026-12-06).

The scout published a cut only when the histogram distance of two decoded
frames reached 0.42. Measured: on Prometheus at 30:00 the film holds 16
isolated peaks in a minute (ambient 0.021) and three reach 0.42; on Avatar 3D
at 97:50 four hard cuts read 0.15-0.38. Every cut the scout misses is left to
the depth engine, which stabilizes the new shot on the old one's history.

Surveyed with pictures (tools_dev/scout_cut_survey.py, five passages, about
sixty candidates): every isolated peak at 8 times the ambient distance or
more was a real cut; the false ones (video-screen flicker inside one shot,
motion) sat between 4 and 7 times -- the same boundary the 2026-08 sweep
found (weakest real cut 9.4x, false cuts at 5.6x). The relative arm: an
isolated peak >= max(0.15, 8 x the median distance of the 48 frames before
it), confirmed by the calm frame after it, like the absolute arm.

Frames here are two flat levels in controlled proportion, so the histogram
distance between two frames is exactly the change of that proportion.
"""
import numpy as np
import pytest

from sylc import lookahead_scout as ls
from sylc.lookahead_scout import LookAheadScout

pytestmark = pytest.mark.skipif(
    not hasattr(ls, "CUT_REL_RATIO"), reason="scout without the relative arm")

FRAME_MS = 1000.0 / 23.976
SIDE = 128


def _frame(bright_fraction):
    """SIDE x SIDE picture whose top `bright_fraction` of rows is bright."""
    rows = int(round(bright_fraction * SIDE))
    img = np.full((SIDE, SIDE), 40, np.uint8)
    img[:rows] = 200
    return img


def _play(fractions, **kwargs):
    scout = LookAheadScout(reorder_depth=0, **kwargs)
    for index, fraction in enumerate(fractions):
        scout.push(_frame(fraction), index * FRAME_MS)
    return scout


def _ambient(count, base=0.30, wobble=1.0 / 64.0):
    """A living shot: the proportion wobbles by one row pair every frame,
    a distance of about 0.016 (the measured ambient is 0.01-0.05)."""
    return [base + (wobble if k % 2 else 0.0) for k in range(count)]


def test_the_test_frames_measure_what_they_claim():
    a = ls._subsample(_frame(0.30), ls.CUT_SIDE).astype(np.float32) / 255.0
    b = ls._subsample(_frame(0.55), ls.CUT_SIDE).astype(np.float32) / 255.0
    assert ls._tv_distance(a, b) == pytest.approx(0.25, abs=0.02)


def test_a_low_contrast_cut_is_published_dated_at_the_new_shot():
    # distance 0.25: far below 0.42, about 16 times the ambient 0.016
    shot_a = _ambient(60)
    shot_b = _ambient(12, base=0.55)
    scout = _play(shot_a + shot_b)
    assert list(scout._cut_events) == [pytest.approx(60 * FRAME_MS)]
    assert scout.cuts_published == 1
    assert scout.last_published_cut_pts_ms == pytest.approx(60 * FRAME_MS)


def test_the_switch_restores_the_absolute_bar_alone():
    shot_a = _ambient(60)
    shot_b = _ambient(12, base=0.55)
    scout = _play(shot_a + shot_b, cut_relative=False)
    assert list(scout._cut_events) == []


def test_a_flicker_inside_one_shot_is_not_a_cut():
    # distance 0.09 = under 6 times the ambient: the surveyed false zone
    seq = _ambient(60) + _ambient(12, base=0.39)
    assert list(_play(seq)._cut_events) == []


def test_a_peak_under_the_floor_is_not_a_cut_however_quiet_the_shot():
    still = [0.30] * 60                       # ambient exactly zero
    seq = still + [0.42] * 12                 # distance 0.12 < floor 0.15
    assert list(_play(seq)._cut_events) == []


def test_a_flash_is_rejected_by_its_shape():
    seq = _ambient(60) + [0.55] + _ambient(12)   # out and straight back
    assert list(_play(seq)._cut_events) == []


def test_a_ramp_of_motion_is_not_a_cut():
    # several large steps in a row: motion, not one isolated step
    seq = _ambient(60) + [0.36, 0.46, 0.56, 0.66] + _ambient(12, base=0.66)
    assert list(_play(seq)._cut_events) == []


def test_a_high_contrast_cut_is_published_once_not_twice():
    seq = _ambient(60) + _ambient(12, base=0.85)   # distance 0.55 > 0.42
    scout = _play(seq)
    assert list(scout._cut_events) == [pytest.approx(60 * FRAME_MS)]
    assert scout.cuts_published == 1


def test_no_relative_cut_before_the_ambient_is_known():
    # A cut in the very first frames has no ambient to be relative to: only
    # the absolute bar may publish there.
    seq = _ambient(4) + _ambient(12, base=0.55)
    assert list(_play(seq)._cut_events) == []


def test_two_low_contrast_cuts_are_both_published():
    seq = (_ambient(60) + _ambient(40, base=0.55) + _ambient(12, base=0.30))
    scout = _play(seq)
    assert list(scout._cut_events) == [pytest.approx(60 * FRAME_MS),
                                       pytest.approx(100 * FRAME_MS)]
