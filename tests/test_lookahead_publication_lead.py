"""How far ahead of its picture is a cut published? (plan 2026-12-06, 0.4)

The scout's docstring promised ~12 frames of notice; that holds for MVC,
whose presentation queue runs far ahead. HEVC keeps one or two decoded frames
ahead, so the notice there is about one frame, and nothing measured it while
playing. These tests pin the instrument: classification against the last
frame the decoder handed to presentation, the unknown cases, and the HEVC
decoder's wiring (it reports the frame it really handed).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from sylc.lookahead_scout import LookAheadScout
from sylc.hevc_decode_thread import HevcDecodeThread


FRAME_MS = 1000.0 / 23.976


def _frame(level, size=128, seed=0):
    rng = np.random.default_rng(seed)
    base = np.full((size, size), level, dtype=np.int16)
    base += rng.integers(-4, 5, size=(size, size))
    return np.clip(base, 0, 255).astype(np.uint8)


def _scout_with_cut_at(index_of_cut=6, frames=10):
    """Steady shot, one hard cut, steady again. Returns (scout, T0 pts, the
    push index at which the cut was published)."""
    scout = LookAheadScout(reorder_depth=0)
    published_at = None
    for index in range(frames):
        level = 40 if index < index_of_cut else 200
        before = scout.cuts_published
        scout.push(_frame(level, seed=index), index * FRAME_MS)
        if scout.cuts_published != before and published_at is None:
            published_at = index
    return scout, index_of_cut * FRAME_MS, published_at


def test_cut_is_published_on_the_frame_after_it():
    scout, t0, published_at = _scout_with_cut_at()
    assert scout.last_published_cut_pts_ms == pytest.approx(t0)
    assert published_at == 7


@pytest.mark.parametrize("handed_offset, bucket", [
    (-1, "just"),      # T0-1 handed: T0 is the next frame, just in time
    (0, "late"),       # T0 itself already handed: boundary after its picture
    (1, "late"),
    (-2, "ahead"),
    (-5, "ahead"),
])
def test_lead_is_classified_against_the_last_handed_frame(
        handed_offset, bucket):
    scout, t0, _ = _scout_with_cut_at()
    frames = scout.note_publication_lead(t0 + handed_offset * FRAME_MS)
    assert frames == pytest.approx(-handed_offset)
    summary = scout.lead_summary()
    counts = {k: summary[k] for k in ("late", "just", "ahead", "unknown")}
    expected = {"late": 0, "just": 0, "ahead": 0, "unknown": 0}
    expected[bucket] = 1
    assert counts == expected


@pytest.mark.parametrize("handed", [
    None,                 # nothing handed yet (start, right after a seek)
    -1.0,                 # MVCDecoderThread's class default
    99_000_000.0,         # a pts from the other side of a seek
])
def test_unknown_when_no_comparable_frame_was_handed(handed):
    scout, _, _ = _scout_with_cut_at()
    assert scout.note_publication_lead(handed) is None
    summary = scout.lead_summary()
    assert summary["unknown"] == 1
    assert summary["late"] == summary["just"] == summary["ahead"] == 0
    assert summary["min_frames"] is None and summary["median_frames"] is None


def test_summary_reports_min_and_median_of_recent_leads():
    scout, t0, _ = _scout_with_cut_at()
    for offset in (-1, -1, -3, 0, -2):
        scout.note_publication_lead(t0 + offset * FRAME_MS)
    summary = scout.lead_summary()
    assert summary["min_frames"] == pytest.approx(0.0)
    assert summary["median_frames"] == pytest.approx(1.0)
    assert (summary["late"], summary["just"], summary["ahead"]) == (1, 2, 2)


def _fake_hevc_thread(last_emitted):
    emitted = []
    thread = SimpleNamespace(
        _lookahead_enabled=True,
        _lookahead_scout=LookAheadScout(reorder_depth=0),
        last_emitted_pts_ms=last_emitted,
        matte_cut_hook=None,
        lookaheadCutReady=SimpleNamespace(emit=emitted.append),
    )
    return thread, emitted


@pytest.mark.parametrize("handed_index, bucket", [(5, "just"), (6, "late")])
def test_hevc_tap_reports_the_frame_it_really_handed(handed_index, bucket):
    thread, emitted = _fake_hevc_thread(handed_index * FRAME_MS)
    for index in range(10):
        level = 40 if index < 6 else 200
        HevcDecodeThread._tap_lookahead(
            thread, [_frame(level, seed=index)], index * FRAME_MS)
    assert emitted == [pytest.approx(6 * FRAME_MS)]
    summary = thread._lookahead_scout.lead_summary()
    assert summary[bucket] == 1
    assert summary["unknown"] == 0


def test_hevc_tap_without_a_handed_frame_counts_unknown():
    thread, emitted = _fake_hevc_thread(None)
    for index in range(10):
        level = 40 if index < 6 else 200
        HevcDecodeThread._tap_lookahead(
            thread, [_frame(level, seed=index)], index * FRAME_MS)
    assert len(emitted) == 1
    assert thread._lookahead_scout.lead_summary()["unknown"] == 1
