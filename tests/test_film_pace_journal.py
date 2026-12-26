# -*- coding: utf-8 -*-
"""The film's pace is asked for at every picture by the glasses output: it is written down once, not 24 times a second
(10,000 lines in a session of the author's, 2026-12-20)."""
import types

import pytest

from sylc.native_decoder_mixin import NativeDecoderMixin


def host(fps):
    h = types.SimpleNamespace(current_video_fps=fps, video_3d_info=None)
    h._get_effective_video_fps = types.MethodType(NativeDecoderMixin._get_effective_video_fps, h)
    return h


@pytest.mark.parametrize(('fps', 'used', 'said'), [(24000 / 1001, 23.976, 'Using target FPS: 23.976'), (7.5, 23.976, 'too low')])
def test_the_pace_is_told_once_and_again_when_it_changes(caplog, fps, used, said):
    h = host(fps)
    with caplog.at_level('INFO'):
        for _ in range(500):
            assert h._get_effective_video_fps() == pytest.approx(used, abs=1e-3)
        assert caplog.text.count(said) == 1
        h.current_video_fps = 50.0
        for _ in range(500):
            assert h._get_effective_video_fps() == 50.0
        assert caplog.text.count('Using target FPS: 50.000') == 1
        h.current_video_fps = fps                      # another film, at the first one's pace
        h._get_effective_video_fps()
        assert caplog.text.count(said) == 2
