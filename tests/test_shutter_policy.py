# -*- coding: utf-8 -*-
"""The rules of the "Shutter glasses" output: screen, cadence, settings, words."""

import json

import pytest

from sylc import shutter_policy as policy

FAST = policy.Screen(r'\\.\DISPLAY1', (0, 0, 2560, 1440), 360, True)
QUICK = policy.Screen(r'\\.\DISPLAY3', (2560, 0, 1920, 1080), 240, False)
SLOW = policy.Screen(r'\\.\DISPLAY2', (-1920, 0, 1920, 1080), 60, False)


@pytest.mark.parametrize(('fps', 'hz', 'allowed', 'want'), [
    (24000 / 1001, 360, (48, 60), (15, 2)),      # 48 beats: two to a picture
    (24.0, 360, (48, 60), (15, 2)),
    (24000 / 1001, 360, (60,), (6, 1)),          # 48 withdrawn: 2 and 3 in turn
    (25.0, 360, (48, 60), (6, 1)),
    (25.0, 360, (48, 50, 60), (36, 5)),
    (50.0, 360, (48, 50, 60), (36, 5)),
    (30000 / 1001, 360, (48, 60), (6, 1)),
    (60000 / 1001, 360, (48, 60), (6, 1)),
    (24000 / 1001, 240, (48, 60), (5, 1)),
    (60.0, 240, (48, 60), (4, 1)),
    (None, 360, (48, 60), (6, 1)),
    (0, 360, (48, 60), (6, 1)),
    ('abc', 360, (48, 60), (6, 1)),
])
def test_the_beat_follows_the_film(fps, hz, allowed, want):
    assert policy.beat_for(fps, hz, allowed) == want


def test_every_beat_offered_is_one_the_glasses_follow():
    for fps in (23.976, 24, 25, 29.97, 30, 50, 59.94, 60, None):
        for hz in (240, 300, 360, 480):
            refreshes, beats = policy.beat_for(fps, hz, policy.DEFAULT_BEATS)
            assert 45 <= hz * beats / refreshes <= 65 and refreshes / beats >= 4


def test_the_screen_is_the_players_own_when_it_is_fast_enough():
    assert policy.choose_screen([SLOW, FAST, QUICK], QUICK.device) == QUICK
    assert policy.choose_screen([SLOW, FAST, QUICK], SLOW.device) == FAST
    assert policy.choose_screen([SLOW, QUICK], None) == QUICK
    assert policy.choose_screen([SLOW], SLOW.device) is None
    assert policy.choose_screen([]) is None


def test_offered_only_with_a_fast_screen_and_the_switch_on():
    assert policy.available({}, [SLOW, FAST])
    assert not policy.available({}, [SLOW])
    assert not policy.available({'SYLC_SHUTTER': '0'}, [FAST])


def test_the_screens_of_this_machine_can_be_read():
    found = policy.screens()
    if not found:
        pytest.skip('no screen')
    assert sum(s.primary for s in found) == 1
    for screen in found:
        assert screen.device.startswith('\\\\.\\') and screen.rect[2] > 0 and screen.hz > 0


def test_settings_round_trip():
    settings = {'synth3d_preset': 'custom'}
    kept = policy.Calibration(-1.25, True, 1.5, 0.4)
    kept.into_settings(settings)
    again = policy.Calibration.from_settings(json.loads(json.dumps(settings)))
    assert again == kept and settings['synth3d_preset'] == 'custom'


@pytest.mark.parametrize('settings', [
    None, {}, [], {'shutter_offset_ms': 'late', 'shutter_lit': None, 'shutter_scan': True,
                   'shutter_swap_eyes': 'yes'}, {'shutter_offset_ms': float('nan')}])
def test_damaged_settings_fall_back(settings):
    assert policy.Calibration.from_settings(settings) == policy.Calibration(3.3, False, 2.0, 0.5)


def test_settings_are_kept_within_reason():
    wild = policy.Calibration.from_settings(
        {'shutter_offset_ms': 900, 'shutter_lit': 12, 'shutter_scan': -4})
    assert wild == policy.Calibration(20.0, False, 3.0, 0.0)


def test_the_offset_moves_by_tenths_and_stops_at_its_ends():
    c = policy.Calibration.default()
    assert c.moved(1).offset_ms == 3.4 and c.moved(-33).offset_ms == 0.0
    for _ in range(400):
        c = c.moved(1)
    assert c.offset_ms == 20.0
    assert c.swapped().swap_eyes and c.swapped().offset_ms == 20.0


@pytest.mark.parametrize(('given', 'want'), [
    (None, (48, 60)), ([60], (60,)), ([60, 48, 50], (48, 50, 60)), ([72], (48, 60)), ('60', (48, 60)),
    ([True, 'x', 60.0], (60,))])
def test_the_beats_the_glasses_follow_come_from_the_settings(given, want):
    assert policy.allowed_beats({} if given is None else {'shutter_beats': given}) == want


def test_where_the_emitter_is_looked_for(monkeypatch, tmp_path):
    personal = tmp_path / '.sylc3d_leap_emitter.img'
    monkeypatch.setattr(policy.os.path, 'expanduser', lambda _: str(tmp_path))
    assert policy.leap_program({}).endswith(policy.os.path.join('leap', 'emitter.img'))
    personal.touch()
    assert policy.leap_program({'shutter_leap_program': r'D:\leap\emitter.img'}) == r'D:\leap\emitter.img'
    assert policy.leap_program({}).endswith('.sylc3d_leap_emitter.img')
    assert policy.leap_program({'shutter_leap_program': '  '}).endswith('.sylc3d_leap_emitter.img')


def test_what_the_viewer_is_told():
    for state in ('absent', 'unprepared', 'no_program', 'busy', 'broken'):
        assert policy.leap_message(state).endswith('showing the picture flat')
    assert 'preparing again' in policy.leap_message('unprepared')
    assert policy.leap_message('starting') is None and policy.leap_message('off') is None


def test_share_on_time_is_counted_since_the_last_look():
    assert policy.on_time_share({'on_time': 100, 'off_time': 0}) is None
    assert policy.on_time_share({'on_time': 900, 'off_time': 100}) == 0.9
    assert policy.on_time_share({'on_time': 1900, 'off_time': 100}, {'on_time': 900, 'off_time': 100}) == 1.0


def test_the_journal_line_can_always_be_written():
    assert 'flat' in policy.journal_line({})
    line = policy.journal_line({'relief': True, 'screen_hz': 360.006, 'beats_hz': 48.0008, 'on_time': 5000,
                                'off_time': 50, 'leap': 'beating', 'longer': 3}, {'longer': 1})
    assert '99.01 % on time' in line and 'film +2/-0 beats' in line and 'Leap Motion beating' in line


def test_the_journal_tells_the_pictures_seen_at_the_wrong_refresh_not_the_presenters_late_wakes():
    """Measured on 2026-12-20: 12 late wakes in 25 s, and all 9000 pictures at their refresh: the line had taken them."""
    line = policy.journal_line({'on_time': 9000, 'off_time': 4, 'hitches': 12}, {'off_time': 1})
    assert '3 pictures at the wrong refresh (12 late wakes)' in line and 'hitches' not in line


# ------------------------------------------------------------------ light
@pytest.mark.parametrize('beat, lit, white, peak, gain', [
    ((15, 2), 2.0, 3.5, 1000.0, 1000 / 280),    # the lenses leave 2 refreshes of 7.5: the peak comes first
    ((15, 2), 2.0, 2.5, 1000.0, 3.75),          # room enough: all of it, and no more
    ((6, 1), 2.0, 2.5, 1000.0, 3.0),            # 60 beats: 2 of 6
    ((15, 2), 2.0, 6.0, 400.0, 1.0),            # the desktop is already above what the screen declares
    ((15, 2), 2.0, 3.5, 0.0, 1.0),              # a screen that declares nothing
    ((15, 2), 2.0, 0.0, 1000.0, 1.0),
])
def test_the_light_the_lenses_take_is_given_back_up_to_the_screens_peak(beat, lit, white, peak, gain):
    assert policy.light_given_back(beat, lit, white, peak) == pytest.approx(gain)


def test_the_brighter_picture_is_on_until_the_viewer_says_no():
    assert policy.brighter({}) and policy.brighter(None) and policy.brighter({'shutter_brighter': 'x'})
    assert not policy.brighter({'shutter_brighter': False})


# ------------------------------------------------------------------ how early a picture comes
def test_a_converted_film_is_asked_for_earlier():
    """Measured on 2026-12-19: 45 ms leave 2 to 5 % of the converted pictures late, 95 none."""
    length = 1001 / 24
    assert policy.lead_ms('hevc', False, length) == 45.0 and policy.lead_ms('mvc', False, length) == 70.0
    assert policy.lead_ms('hevc', True, length) >= 95.0
    # The MVC decoder may be 25 ms off its mark: it must be as early at its worst.
    assert policy.lead_ms('mvc', True, length) >= policy.lead_ms('hevc', True, length) + 15.0


@pytest.mark.parametrize('fps', [23.976, 25.0, 29.97, 50.0, 59.94, 120.0])
@pytest.mark.parametrize('kind', ['hevc', 'mvc'])
def test_the_pictures_that_wait_find_their_places(kind, fps):
    """Four of the ten places are for what is drawn and shown (pair_queue.h, places_for)."""
    length = policy.picture_ms(fps)
    assert policy.lead_ms(kind, True, length) <= 6 * length + 1e-6
    assert policy.lead_ms(kind, True, 0.0) <= 115.0             # a pace that is not known


# ------------------------------------------------------------------ less flicker, nothing that trembles
@pytest.mark.parametrize(('fps', 'allowed', 'beat', 'openings'), [
    (24000 / 1001, (48, 60), (6, 1), 5), (24.0, (48, 60), (6, 1), 5), (24.0, (48,), (15, 2), 4),
    (30000 / 1001, (48, 60), (6, 1), 4), (60.0, (48, 60), (6, 1), 2), (25.0, (48, 50, 60), (36, 5), 4)])
def test_the_fastest_beat_that_gives_every_picture_as_many_openings(fps, allowed, beat, openings):
    assert policy.beat_for(fps, 360, allowed, openings=True) == beat
    assert policy.openings_of(fps, 360 * beat[1] / beat[0]) == openings


def test_whole_beats_only_when_openings_are_not_wanted():
    assert policy.beat_for(24000 / 1001, 360, (48, 60)) == (15, 2)
    assert policy.beat_for(24000 / 1001, 360, (60,)) == (6, 1)
    assert policy.openings_of(25.0, 60) == 0 and policy.openings_of(None, 60) == 0


def test_less_flicker_until_the_viewer_or_the_switch_says_no():
    assert policy.calm({}) and policy.calm(None) and not policy.calm({'shutter_calm': False})
    assert policy.by_openings(True, {}) and not policy.by_openings(False, {})
    assert not policy.by_openings(True, {'SYLC_SHUTTER_OPENINGS': '0'})


def test_as_much_light_at_sixty_beats_as_at_forty_eight():
    lit = policy.lit_for((6, 1), 2.0)
    assert lit / 6 == pytest.approx(policy.lit_for((15, 2), 2.0) / 7.5)
    assert policy.lit_for((6, 1), 1.2) == 1.2 and policy.lit_for((4, 1), 1.0) == 1.0      # less, if it was set so


@pytest.mark.parametrize(('fps', 'beat', 'hz', 'pace'), [
    (24000 / 1001, (6, 1), 360.0, 1.001), (24000 / 1001, (15, 2), 360.0, 1.001), (24.0, (6, 1), 360.0072, 1.00002),
    (30000 / 1001, (6, 1), 360.0, 1.001), (25.0, (6, 1), 360.0, None), (24.0, (6, 1), 0.0, None), (None, (6, 1), 360.0, None),
    (24.0, (6, 1), 359.0, None)])
def test_the_pace_that_keeps_every_picture_as_long_as_the_others(fps, beat, hz, pace):
    found = policy.pace_for(fps, beat, hz)
    assert found is None if pace is None else found == pytest.approx(pace, abs=1e-6)


def test_the_sound_is_brought_back_to_its_pictures_slowly():
    still = policy.pace_for(24.0, (6, 1), 360.0)
    assert policy.pace_for(24.0, (6, 1), 360.0, 3.0) == pytest.approx(still + 0.0001)      # late: a little faster
    assert policy.pace_for(24.0, (6, 1), 360.0, -900.0) == pytest.approx(still - policy.MOST_PULL)
    # Followed every two seconds, it comes back and stays, whatever the sound's clock adds to it.
    away, worst = 6.0, 0.0
    for look in range(300):
        pace = policy.pace_for(24.0, (6, 1), 360.0, away + (0.8 if look % 2 else -0.8))
        away -= (pace - 1.0) * 2000.0 - 0.004          # a sound card 2 millionths off
        worst = max(worst, abs(away)) if look > 120 else 0.0
    assert worst < 0.3


def test_the_journal_says_what_was_counted_and_where_the_sound_is():
    line = policy.journal_line({'by_opening': True, 'on_grid': True, 'away_ms': -0.42, 'longer': 2})
    assert 'film +2/-0 openings, sound -0.4 ms from its picture' in line
    assert 'beats, way' in policy.journal_line({})
    assert policy.slip_line((1200.0, 1, 6.25, 3)) == (
        "missed by 1 refresh 1.2 s ago: the presenter slept 6.2 ms at most just before, the card was 3 pictures behind at most")
