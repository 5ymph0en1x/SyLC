"""The end of a film read by the Python decode loop (MP4, MOV, AVI...).

Measured 2026-12-26 in the real player: at the end of the stream the decode
thread emptied the presentation queue itself, one picture every 5 ms, beside the
presenter doing its job. The last 66 pictures -- 2.7 s at 24 per second -- went by
in half a second and the film stopped at 27.9 s of 30.
"""

import threading
import time
from collections import deque
from types import SimpleNamespace

from sylc.mvc_decoder import MVCDecoderThread


def _thread(pictures, **state):
    fake = SimpleNamespace(
        presentation_queue=deque(range(pictures)), _presenter_active=True,
        _stop_requested=False, _cleanup_in_progress=False, _seek_requested=False,
        _seek_in_progress=False, _is_paused=False, target_frame_time=0.01)
    vars(fake).update(state)
    fake.present = lambda down_to=0: MVCDecoderThread._let_the_presenter_finish(fake, down_to)
    return fake


def _presenter(fake, period=0.01):
    shown = []

    def run():
        while fake.presentation_queue:
            shown.append((fake.presentation_queue.popleft(), time.monotonic()))
            time.sleep(period)
    threading.Thread(target=run, daemon=True).start()
    return shown


def test_the_last_pictures_are_left_to_the_presenter():
    fake = _thread(30)
    shown = _presenter(fake)
    assert fake.present() is True
    assert [p for p, _t in shown] == list(range(30))         # all of them, in order
    assert shown[-1][1] - shown[0][1] > 0.25                 # at their own pace


def test_room_is_made_before_the_decoder_hands_over_its_own():
    fake = _thread(30)
    _presenter(fake)
    assert fake.present(20) is True
    assert 15 <= len(fake.presentation_queue) <= 20


def test_a_seek_during_the_last_seconds_is_answered():
    fake = _thread(500)
    threading.Timer(0.05, lambda: setattr(fake, '_seek_requested', True)).start()
    start = time.monotonic()
    assert fake.present() is False
    assert time.monotonic() - start < 1.0


def test_a_pause_during_the_last_seconds_keeps_them():
    fake = _thread(5, _is_paused=True)
    threading.Timer(1.4, lambda: (setattr(fake, '_is_paused', False), _presenter(fake))).start()
    start = time.monotonic()
    assert fake.present() is True
    assert time.monotonic() - start > 1.3 and not fake.presentation_queue


def test_a_presenter_that_no_longer_shows_anything_does_not_hold_the_end():
    start = time.monotonic()
    assert _thread(5).present() is True
    assert 0.5 < time.monotonic() - start < 2.0
