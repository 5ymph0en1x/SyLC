# -*- coding: utf-8 -*-
"""The pace mpv plays the sound at, once a native decoder shows the pictures.

For a video of its own, mpv bends the sound to the screen (`video-sync=display-resample`):
by 0.1 % for a film of 23.976 on a screen of 24, 60 or 360 Hz, and up to 0.125 % more
while picture and sound draw together. When its video is switched off, the last correction
stays until the end of the film. Measured on 2026-12-20: 0.99975 or 1.00000 by the moment
it is cut, and 1.00225 in one of the author's sessions, where a film of 23.976 was shown at
24.029 and lost a moment every seventeen seconds. Setting `speed` to 1 changes nothing:
the correction is multiplied with it.

So mpv is asked not to bend anything for a video that is about to go, and whatever is left
is made up for with `speed`. The same lever gives the sound a pace of our own: the one of
the screen the film is shown on (shutter_mixin).

No Qt, no mpv import: `player` is python-mpv's, options by name, live values as attributes.
"""

import logging
import math
import os

logger = logging.getLogger(__name__)

SWITCH = 'SYLC_SOUND_PACE'       # =0: mpv is left as it is
MOST = 0.005                     # further from 1, somebody would hear it


def enabled(environ=None):
    env = os.environ if environ is None else environ
    return env.get(SWITCH, '1') != '0'


def _sane(value):
    """A pace that can be believed, else None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and abs(value - 1.0) <= MOST else None


def is_bitstream(player):
    """Is the sound sent as it is to an amplifier? Nothing can be bent then."""
    try:
        return str((player.audio_params or {}).get('format', '')).startswith('spdif')
    except Exception:
        return False


def sound_only(player):
    """Does mpv play the sound only, another decoder showing the pictures?"""
    try:
        return player['vid'] in (False, 'no')
    except Exception:
        return False


def leave_the_screen(player):
    """Before a native decoder takes the pictures over: mpv no longer follows the screen."""
    if player is None or not enabled():
        return
    try:
        player['video-sync'] = 'audio'
    except Exception as exc:
        logger.debug("[SOUND-PACE] video-sync: %s", exc)


def _set(player, name, value):
    """Queued when mpv can: the interface does not wait for it."""
    queue = getattr(player, 'command_async', None)
    if callable(queue):
        queue('set', name, ('yes' if value else 'no') if isinstance(value, bool) else '%.9f' % value)
    else:
        player[name] = value


def hold(player, pace=1.0):
    """The sound heard at `pace`, whatever correction mpv has kept. False: it cannot be."""
    if player is None or not enabled():
        return False
    pace = _sane(pace)
    if pace is None:
        return False
    try:
        kept = _sane(player.audio_speed_correction) or 1.0
        speed = pace / kept
        if abs(speed - 1.0) < 1e-7:
            speed = 1.0
        if abs(speed - float(player['speed'])) < 5e-8:
            return True
        if is_bitstream(player):
            return False
        if speed != 1.0:
            _set(player, 'audio-pitch-correction', False)    # resampled: no filter that cuts and joins
        _set(player, 'speed', speed)
        return True
    except Exception as exc:
        logger.debug("[SOUND-PACE] %s", exc)
        return False


def give_back(player):
    """mpv shows the pictures again."""
    if player is None or not enabled():
        return
    try:
        player['speed'] = 1.0
        player['audio-pitch-correction'] = True
        player['video-sync'] = 'display-resample'
    except Exception as exc:
        logger.debug("[SOUND-PACE] %s", exc)


__all__ = ['MOST', 'SWITCH', 'enabled', 'give_back', 'hold', 'is_bitstream', 'leave_the_screen', 'sound_only']
