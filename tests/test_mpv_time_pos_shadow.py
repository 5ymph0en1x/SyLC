"""A refused mpv time-pos write must not leave a stale position behind.

python-mpv's MPV.__setattr__ stores a value as a plain Python attribute when
mpv refuses the property write (``except AttributeError:
super().__setattr__(name, value)``). That attribute then answers every later
``player.time_pos`` read. On a Blu-ray the start-of-playback write is refused
(the disc is still opening), so the whole session read 0.0: the 3D presenter
fed its audio clock with it, held every seek for its 5 s timeout and released
the picture 2 to 5 s off the sound (measured on three discs).
"""
import os

import pytest

from sylc.playback_timeline_mixin import PlaybackTimelineMixin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeMPV:
    """The two python-mpv behaviours that matter here, reproduced exactly."""

    def __init__(self, available=True):
        object.__setattr__(self, '_available', available)
        object.__setattr__(self, '_pos', 0.0)
        object.__setattr__(self, 'writes', [])

    def _set_property(self, name, value):
        if not self._available:
            raise AttributeError(f'property {name} unavailable')
        self.writes.append((name, value))
        object.__setattr__(self, '_pos', float(value))

    def __getattr__(self, name):                 # mpv.MPV.__getattr__
        if name == 'time_pos':
            return self._pos
        raise AttributeError(name)

    def __setattr__(self, name, value):          # mpv.MPV.__setattr__, verbatim logic
        try:
            if name != 'handle' and not name.startswith('_'):
                self._set_property(name.replace('_', '-'), value)
            else:
                super().__setattr__(name, value)
        except AttributeError:
            super().__setattr__(name, value)


class Host(PlaybackTimelineMixin):
    def __init__(self, player):
        self.player = player


def test_the_library_behaviour_is_what_the_fake_reproduces():
    """If python-mpv ever stops shadowing, this test says the guard may go."""
    import importlib.util
    spec = importlib.util.find_spec('mpv')
    if spec is None or not spec.origin:
        pytest.skip('python-mpv not installed')
    source = open(spec.origin, encoding='utf-8').read()
    start = source.index('class MPV(object):')
    body = source[start:source.index('def __dir__', start)]
    assert 'except AttributeError:' in body and 'super().__setattr__(name, value)' in body


def test_a_plain_write_through_the_library_leaves_a_stale_position():
    player = FakeMPV(available=False)
    player.time_pos = 0.0                                   # refused: disc still opening
    player._available = True
    object.__setattr__(player, '_pos', 300.0)               # mpv plays on
    assert player.time_pos == 0.0                           # the stale copy answers


def test_the_guarded_write_never_leaves_one():
    player = FakeMPV(available=False)
    host = Host(player)
    assert host._mpv_seek_time_pos(0.0) is False
    assert 'time_pos' not in player.__dict__
    player._available = True
    object.__setattr__(player, '_pos', 300.0)
    assert player.time_pos == 300.0                         # mpv's own position


def test_the_guarded_write_seeks_like_the_plain_one():
    player = FakeMPV(available=True)
    host = Host(player)
    assert host._mpv_seek_time_pos(842.5) is True
    assert player.writes == [('time-pos', 842.5)]
    assert player.time_pos == 842.5


def test_the_guarded_write_also_clears_an_older_stale_copy():
    player = FakeMPV(available=False)
    player.time_pos = 0.0                                   # left by someone else
    player._available = True
    host = Host(player)
    assert host._mpv_seek_time_pos(12.0) is True
    assert player.time_pos == 12.0


def test_no_direct_time_pos_write_is_left_in_the_player():
    for folder, _dirs, files in os.walk(os.path.join(ROOT, 'src', 'sylc')):
        for name in files:
            if not name.endswith('.py'):
                continue
            text = open(os.path.join(folder, name), encoding='utf-8').read()
            lines = [line.strip() for line in text.splitlines()
                     if 'player.time_pos =' in line and not line.strip().startswith(('#', '"', "'"))
                     and 'exactly as' not in line]
            if name == 'playback_timeline_mixin.py':
                lines = [line for line in lines if line != 'player.time_pos = value']
            assert lines == [], (name, lines)
