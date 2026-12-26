# -*- coding: utf-8 -*-
"""The sound's pace once a native decoder shows the pictures.

mpv bends the sound to the screen for its own video, and keeps that correction for the rest of the film when its
video is switched off (measured on 2026-12-20: 1.00225 in a session, a film of 23.976 played at 24.029)."""
import types

import pytest

from sylc import sound_pace


class Player(dict):
    """mpv as python-mpv shows it: options by name, live values as attributes."""

    def __init__(self, correction=1.0, spdif=False, **options):
        super().__init__({'video-sync': 'display-resample', 'speed': 1.0, 'audio-pitch-correction': True, **options})
        self.audio_speed_correction = correction
        self.audio_params = {'format': 'spdif-dtshd' if spdif else 'floatp'}

    def __setitem__(self, name, value):
        super().__setitem__('vid' if name == 'video' else name, value)     # one option, two names

    def heard(self):
        return float(self['speed']) * self.audio_speed_correction


def test_nothing_is_bent_for_a_video_that_is_about_to_go():
    p = Player()
    sound_pace.leave_the_screen(p)
    assert p['video-sync'] == 'audio'


@pytest.mark.parametrize('frozen', [1.0, 1.00225, 0.9997459649, 1.0009972])
@pytest.mark.parametrize('pace', [1.0, 1.00102])
def test_a_frozen_correction_is_made_up_for(frozen, pace):
    p = Player(correction=frozen)
    assert sound_pace.hold(p, pace)
    assert p.heard() == pytest.approx(pace, abs=1e-7)
    # Resampled, never stretched: the filter that keeps the pitch is for real changes of speed.
    assert p['audio-pitch-correction'] is False or p['speed'] == 1.0


def test_an_ordinary_film_is_left_alone():
    p = Player()
    assert sound_pace.hold(p, 1.0)
    assert p['speed'] == 1.0 and p['audio-pitch-correction'] is True


def test_a_bitstream_for_an_amplifier_cannot_be_bent():
    p = Player(correction=1.0, spdif=True)
    assert not sound_pace.hold(p, 1.00102)
    assert p['speed'] == 1.0


@pytest.mark.parametrize('pace', [0.9, 1.2, float('nan'), float('inf'), None])
def test_no_pace_anyone_would_hear(pace):
    p = Player()
    assert not sound_pace.hold(p, pace)
    assert p['speed'] == 1.0


@pytest.mark.parametrize('correction', [None, float('nan'), 0.0, 3.0, 'x'])
def test_a_correction_that_makes_no_sense_is_not_believed(correction):
    p = Player()
    p.audio_speed_correction = correction
    assert sound_pace.hold(p, 1.0) and p['speed'] == 1.0


def test_mpv_gets_its_ways_back_with_its_video():
    p = Player(correction=1.00225)
    sound_pace.leave_the_screen(p)
    sound_pace.hold(p, 1.00102)
    sound_pace.give_back(p)
    assert p['video-sync'] == 'display-resample' and p['speed'] == 1.0 and p['audio-pitch-correction'] is True


def test_a_player_that_is_gone_is_no_trouble():
    class Gone:
        def __getattr__(self, name):
            raise RuntimeError('core shut down')

        def __getitem__(self, name):
            raise RuntimeError('core shut down')

        __setitem__ = None
    for player in (None, Gone()):
        sound_pace.leave_the_screen(player)
        assert not sound_pace.hold(player, 1.0)
        sound_pace.give_back(player)


def test_the_switch(monkeypatch):
    monkeypatch.setenv(sound_pace.SWITCH, '0')
    p = Player(correction=1.00225)
    sound_pace.leave_the_screen(p)
    assert p['video-sync'] == 'display-resample' and not sound_pace.hold(p, 1.0) and p['speed'] == 1.0


# ------------------------------------------------------------------ in the player
def native():
    from sylc.native_decoder_mixin import NativeDecoderMixin
    host = types.SimpleNamespace(player=Player(correction=1.00225, vid='auto', vo='gpu-next'), _media_session_id=1, shots=[])
    host._media_single_shot = lambda ms, call, session: host.shots.append((ms, call))
    for name in ('_disable_mpv_video_output', '_restore_mpv_video_output', '_hold_sound_pace'):
        setattr(host, name, types.MethodType(getattr(NativeDecoderMixin, name), host))
    return host


def test_the_hand_over_to_a_native_decoder_puts_the_sound_right():
    host = native()
    assert host._disable_mpv_video_output()
    assert host.player['video-sync'] == 'audio'
    assert host.player.heard() == pytest.approx(1.0, abs=1e-7)
    # Looked at once more when mpv has settled.
    host.player.audio_speed_correction = 0.99975
    for _ms, call in host.shots:
        call()
    assert host.shots and host.player.heard() == pytest.approx(1.0, abs=1e-7)
    host._restore_mpv_video_output()
    assert host.player['video-sync'] == 'display-resample' and host.player['speed'] == 1.0


def test_a_late_look_does_not_touch_a_player_that_shows_its_own_video():
    host = native()
    host._disable_mpv_video_output()
    host._restore_mpv_video_output()
    host.player.audio_speed_correction = 1.001
    for _ms, call in host.shots:
        call()
    assert host.player['speed'] == 1.0


@pytest.mark.parametrize('native_pictures, sync', [(True, 'audio'), (False, 'display-resample')])
@pytest.mark.parametrize('way', ['_apply_fullscreen_video_settings', '_apply_windowed_video_settings'])
def test_full_screen_does_not_bend_the_sound_again(monkeypatch, native_pictures, sync, way):
    from sylc import window_presentation_mixin as module
    monkeypatch.setattr(module, 'QTimer', types.SimpleNamespace(singleShot=lambda *a: None))
    host = types.SimpleNamespace(player=Player(**{'video-sync': 'x', 'vid': False if native_pictures else 'auto'}),
                                 _refresh_windows_hdr_brightness=None, _force_hdr_refresh=None)
    getattr(module.WindowPresentationMixin, way)(host)
    assert host.player['video-sync'] == sync


# ------------------------------------------------------------------ the clock the pictures go by
@pytest.mark.parametrize('pace', [1.00142, 1.0, 0.9996])
@pytest.mark.parametrize('late', [0.0, 0.18])
def test_the_players_clock_knows_the_pace_of_the_sound(monkeypatch, pace, late):
    """Pictures are placed on this clock, and the sound is led by where they are: a clock that took the sound for
    1x would hide from the output what it does to it, and let them part for ever."""
    from sylc import native_decoder_mixin, playback_timeline_mixin as timeline
    now = [5000.0]
    monkeypatch.setattr(timeline.time, 'monotonic', lambda: now[0])
    host = types.SimpleNamespace(player=Player(vid=False), _mpv_pause_cache=False, _is_seeking=False)
    for owner, names in ((native_decoder_mixin.NativeDecoderMixin, ('_hold_sound_pace', '_mpv_time_pos_ms')),
                         (timeline.PlaybackTimelineMixin, ('_cache_mpv_time_pos', '_prime_mpv_time_pos'))):
        for name in names:
            setattr(host, name, types.MethodType(getattr(owner, name), host))
    host._prime_mpv_time_pos(100.0)
    assert host._hold_sound_pace(pace)
    for look in range(1, 3601):                         # an hour; every other callback late by `late`
        now[0] = 5000.0 + look
        heard = 100.0 + look * pace
        host._cache_mpv_time_pos(heard - (late if look % 2 else 0.0))
    now[0] += 0.5
    assert host._mpv_time_pos_ms() == pytest.approx((heard + 0.5 * pace) * 1000.0, abs=1.0)


def test_the_clock_goes_back_to_one_with_the_sound():
    host = native()
    host._disable_mpv_video_output()
    host._hold_sound_pace(1.001)
    assert host._sound_pace_now == 1.001
    host._restore_mpv_video_output()
    assert host._sound_pace_now == 1.0
    host = native()
    host.player.audio_params, host.player.audio_speed_correction = {'format': 'spdif-dtshd'}, 1.0
    host._disable_mpv_video_output()
    assert host._hold_sound_pace(1.001) is False and host._sound_pace_now == 1.0     # it was not bent
