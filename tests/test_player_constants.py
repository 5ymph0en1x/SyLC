"""The window the player opens with."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from sylc.player_constants import (  # noqa: E402
    COMPACT_WINDOW_SIZE, DEFAULT_WINDOW_SIZE, default_window_size)

# The controls bar is the window less a 10 px margin on each side
# (window_presentation_mixin._update_overlays_geometry).
BAR_MARGINS = 20


def test_the_default_window_shows_every_button_of_the_controls_bar():
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    bar = DEFAULT_WINDOW_SIZE[0] - BAR_MARGINS
    assert bar >= PremiumControlsOverlay.PICTURE_BUTTON_LAYOUT_WIDTH


def test_the_default_window_is_16_by_10():
    width, height = DEFAULT_WINDOW_SIZE
    assert width * 10 == height * 16


@pytest.mark.parametrize('available', [1376, 1920, 2560, 3840, None, 'unknown'])
def test_a_screen_with_the_room_gets_the_full_window(available):
    assert default_window_size(available) == DEFAULT_WINDOW_SIZE


@pytest.mark.parametrize('available', [1280, 1366, 1375])
def test_a_narrow_screen_keeps_the_window_it_always_had(available):
    assert default_window_size(available) == COMPACT_WINDOW_SIZE == (1280, 850)


def test_the_player_opens_with_that_size():
    path = os.path.join(os.path.dirname(__file__), '..', 'SyLC_3D_Player.py')
    source = open(path, encoding='utf-8').read()
    assert 'self.resize(*default_window_size(_avail))' in source
    assert 'self.resize(1280, 850)' not in source
