"""Small cross-module constants for the SyLC player shell."""

# Output keys emitted by the stereo presentation selector. ``auto`` denotes
# the absence of an explicit pick and is therefore intentionally excluded.
PRESENTATION_KEYS = ('mvc', 'sbs', 'tab', 'dual', 'glasses', 'shutter')

# The window the player opens with. The controls bar is the window less 20 px
# and lays out its last button (picture format) from 1336 px on: 1376 shows
# every button with room to spare, and 1376 x 860 is 16:10.
DEFAULT_WINDOW_SIZE = (1376, 860)
# The size it had up to 5.3, kept for a screen too narrow for the one above.
COMPACT_WINDOW_SIZE = (1280, 850)


def default_window_size(available_width):
    """Size of the player's window on a screen `available_width` wide."""
    try:
        if available_width is not None and int(available_width) < DEFAULT_WINDOW_SIZE[0]:
            return COMPACT_WINDOW_SIZE
    except (TypeError, ValueError):
        pass
    return DEFAULT_WINDOW_SIZE


__all__ = ['PRESENTATION_KEYS', 'DEFAULT_WINDOW_SIZE', 'COMPACT_WINDOW_SIZE',
           'default_window_size']
