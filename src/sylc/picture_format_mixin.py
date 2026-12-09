# -*- coding: utf-8 -*-
"""Picture format (anamorphic lens / constant-height screens) for PlayerWindow.

What the viewer sets, and where it is kept:

* the LENS is a property of the room -> one application setting
  (`picture_lens`), shared by every title;
* the FILM FORMAT is a property of the title -> the per-file playback memory
  (`picture_format`), next to the title's other remembered choices.

The title's entry is kept lens-independent: (width, vertical) as the picture
lands on the SCREEN, after the lens. The renderer needs (width / lens,
vertical). Changing the lens therefore never invalidates a remembered title,
and a title remembered with one lens is right with another.

With no lens and a 16:9 film both are 1.0: nothing is pushed to mpv, the
renderer keeps its historical path, and nothing is written to disk.
"""

import logging
import math

from sylc import picture_format as pf

logger = logging.getLogger(__name__)

_MEMORY_KEY = 'picture_format'
_LENS_KEY = 'picture_lens'
_HDR_BRIGHTNESS_KEY = 'hdr_brightness'


def _fmt(value):
    return '%.4f' % float(value)


def _clean_shape(shape):
    """(width, vertical) on the screen. Not a renderer scale: behind a lens
    the width legitimately exceeds the renderer's own limits, so only the
    pair's readability is checked here."""
    try:
        width, vertical = shape
        width, vertical = float(width), float(vertical)
    except (TypeError, ValueError):
        return pf.NEUTRAL
    if (not math.isfinite(width) or not math.isfinite(vertical)
            or width <= 0.0 or vertical <= 0.0):
        return pf.NEUTRAL
    return (width, vertical)


class PictureFormatMixin:
    def _init_picture_format(self):
        """Load the lens. Called once from PlayerWindow.__init__, after the
        application settings are read and the controls exist."""
        settings = getattr(self, '_app_settings', None) or {}
        self._picture_lens = pf.clean_lens(settings.get(_LENS_KEY, 1.0))
        self._picture_shape = pf.NEUTRAL
        self._picture_scale = self._picture_scale_for(self._picture_shape)
        self._picture_mpv_pushed = pf.NEUTRAL
        self._sync_picture_format_ui()

    # ------------------------------------------------------------- the model
    def _picture_scale_for(self, shape):
        """Screen shape (width, vertical) -> what the renderer must draw."""
        width, vertical = _clean_shape(shape)
        return pf.normalize((width / self._picture_lens, vertical))

    def _picture_shape_for(self, scale):
        """Renderer scale -> lens-independent screen shape."""
        horizontal, vertical = pf.normalize(scale)
        return (round(horizontal * self._picture_lens, 4), vertical)

    def _picture_format_index(self):
        """Index in picture_format.FORMATS of the current picture, or None
        when it was trimmed by hand."""
        return pf.describe(self._picture_scale, self._picture_lens)

    # ------------------------------------------------------------ per title
    def _picture_format_for_new_file(self):
        """A title starts as it was last watched, else as a plain 16:9 film
        behind the room's lens. Called right after the per-file recall."""
        remembered = (getattr(self, '_file_memory', None) or {}).get(_MEMORY_KEY)
        self._set_picture_shape(_clean_shape(remembered), remember=False)

    def _remember_picture_shape(self):
        remember = getattr(self, '_remember_for_file', None)
        if remember is None:
            return
        shape = self._picture_shape
        # The plain 16:9 picture is the absence of a choice: forget the field
        # rather than store two ones for every title ever opened.
        value = None if shape == pf.NEUTRAL else [shape[0], shape[1]]
        remember(**{_MEMORY_KEY: value})

    # -------------------------------------------------------------- actions
    def set_picture_format(self, aspect):
        """Menu: the film is `aspect`:1 inside its 16:9 frame."""
        vertical = pf.vertical_for_format(aspect)
        self._set_picture_shape((vertical, vertical), remember=True)

    def set_picture_lens(self, lens):
        """Menu: the lens in front of the projector (1.0 = none)."""
        lens = pf.clean_lens(lens)
        if lens == self._picture_lens:
            return
        self._picture_lens = lens
        settings = getattr(self, '_app_settings', None)
        if isinstance(settings, dict):
            if lens == 1.0:
                settings.pop(_LENS_KEY, None)
            else:
                settings[_LENS_KEY] = lens
            save = getattr(self, '_save_app_settings', None)
            if save is not None:
                try:
                    save()
                except Exception:
                    logger.exception("[PICTURE] could not save the lens setting")
        logger.info("[PICTURE] lens %s", 'removed' if lens == 1.0 else '%.3fx' % lens)
        # The title's place on the screen does not change; what the renderer
        # must draw to get it there does.
        self._set_picture_shape(self._picture_shape, remember=False)

    def preview_picture_scale(self, horizontal, vertical):
        """Slider being dragged: show it, write nothing."""
        self._picture_shape = self._picture_shape_for((horizontal, vertical))
        self._apply_picture_scale(pf.normalize((horizontal, vertical)))
        self._sync_picture_format_ui(sliders=False)

    def set_picture_scale(self, horizontal, vertical):
        """Slider released: this is the title's picture from now on."""
        self._set_picture_shape(
            self._picture_shape_for((horizontal, vertical)), remember=True)

    # ------------------------------------------------------------ mechanics
    def _set_picture_shape(self, shape, remember):
        scale = self._picture_scale_for(shape)
        # Through the renderer's limits and back: the stored shape is always
        # one the renderer can actually draw with the current lens. A shape
        # that survives the trip is kept as asked, so that rounding the scale
        # never turns "plain 16:9" into a remembered near-miss.
        wanted = _clean_shape(shape)
        drawn = self._picture_shape_for(scale)
        if (abs(drawn[0] - wanted[0]) < 0.001
                and abs(drawn[1] - wanted[1]) < 0.001):
            drawn = (round(wanted[0], 4), round(wanted[1], 4))
        self._picture_shape = drawn
        changed = scale != getattr(self, '_picture_scale', None)
        self._apply_picture_scale(scale)
        if remember:
            self._remember_picture_shape()
        if changed:
            logger.info("[PICTURE] horizontal %.1f%%, vertical %.1f%% (lens %.3fx)",
                        scale[0] * 100.0, scale[1] * 100.0, self._picture_lens)
        self._sync_picture_format_ui()

    def _apply_picture_scale(self, scale):
        """Push the scale to everything that draws the picture."""
        scale = pf.normalize(scale)
        self._picture_scale = scale
        try:
            widgets = list(self._display_widgets())
        except Exception:
            widgets = []
        for widget in widgets:
            setter = getattr(widget, 'set_picture_scale', None)
            if setter is None:
                continue
            try:
                setter(scale[0], scale[1])
            except Exception:
                logger.exception("[PICTURE] a display refused the picture scale")
        self._push_picture_scale_to_mpv(getattr(self, 'player', None), scale)

    def _push_picture_scale_to_mpv(self, core, scale):
        """mpv draws the picture itself for ordinary 2D files. Queued, like
        every other mpv command sent from the GUI thread."""
        if core is None or scale == self._picture_mpv_pushed:
            return
        try:
            core.command_async('set', 'video-scale-x', _fmt(scale[0]))
            core.command_async('set', 'video-scale-y', _fmt(scale[1]))
            self._picture_mpv_pushed = scale
        except Exception:
            logger.exception("[PICTURE] could not send the picture scale to mpv")

    def _picture_format_mpv_config(self):
        """Extra MPV(...) arguments for a new core; empty for a plain picture."""
        scale = getattr(self, '_picture_scale', pf.NEUTRAL)
        # A new core starts from mpv's defaults, whatever the last one had.
        self._picture_mpv_pushed = scale
        if pf.is_neutral(scale):
            return {}
        return {'video-scale-x': _fmt(scale[0]), 'video-scale-y': _fmt(scale[1])}

    # ------------------------------------------------------- HDR brightness
    # How bright an HDR film is shown on an HDR display (2026-12-09): a
    # property of the room and the screen -> one application setting.
    def _init_hdr_brightness(self):
        from sylc.export_sdr import HDR_BRIGHTNESS_DEFAULT, HDR_BRIGHTNESS_LEVELS
        settings = getattr(self, '_app_settings', None) or {}
        level = settings.get(_HDR_BRIGHTNESS_KEY, HDR_BRIGHTNESS_DEFAULT)
        self._hdr_brightness = level if level in HDR_BRIGHTNESS_LEVELS else HDR_BRIGHTNESS_DEFAULT
        self._apply_hdr_brightness()

    def set_hdr_brightness(self, level):
        """Menu: As mastered / Brighter / Like the desktop."""
        from sylc.export_sdr import HDR_BRIGHTNESS_DEFAULT, HDR_BRIGHTNESS_LEVELS
        if level not in HDR_BRIGHTNESS_LEVELS:
            return
        self._hdr_brightness = level
        settings = getattr(self, '_app_settings', None)
        if isinstance(settings, dict):
            if level == HDR_BRIGHTNESS_DEFAULT:
                settings.pop(_HDR_BRIGHTNESS_KEY, None)
            else:
                settings[_HDR_BRIGHTNESS_KEY] = level
            save = getattr(self, '_save_app_settings', None)
            if save is not None:
                try:
                    save()
                except Exception:
                    logger.exception("[PICTURE] could not save the HDR brightness")
        logger.info("[PICTURE] HDR brightness: %s", level)
        self._apply_hdr_brightness()

    def _apply_hdr_brightness(self):
        """Every display widget takes the choice (eye windows built later
        inherit it from the preview); the menu shows it."""
        from sylc.export_sdr import HDR_BRIGHTNESS_DEFAULT
        level = getattr(self, '_hdr_brightness', HDR_BRIGHTNESS_DEFAULT)
        widgets = getattr(self, '_display_widgets', None)
        for w in (widgets() if callable(widgets) else ()):
            try:
                setter = getattr(w, 'set_hdr_brightness', None)
                if setter is not None:
                    setter(level)           # shown at once, also in pause
                else:
                    w.hdr_brightness = level
            except Exception:
                logger.exception("[PICTURE] HDR brightness not applied to a display widget")
        setter = getattr(getattr(self, 'controls_overlay', None), 'set_hdr_brightness_state', None)
        if setter is not None:
            try:
                setter(level)
            except Exception:
                logger.exception("[PICTURE] could not refresh the HDR brightness menu")

    def _sync_picture_format_ui(self, sliders=True):
        overlay = getattr(self, 'controls_overlay', None)
        setter = getattr(overlay, 'set_picture_format_state', None)
        if setter is None:
            return
        try:
            setter(self._picture_scale, self._picture_lens,
                   self._picture_format_index(), sliders=sliders)
        except Exception:
            logger.exception("[PICTURE] could not refresh the picture format menu")


__all__ = ['PictureFormatMixin']
