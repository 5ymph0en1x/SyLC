# -*- coding: utf-8 -*-
"""HDR adapted to the display, task 2: the display's peak read from DXGI, the
HDR brightness setting (Picture format menu, application setting), the widget
handing both to the renderer."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from sylc import export_sdr as xs  # noqa: E402
from sylc.native_renderer import native_framepack_widget as nfw  # noqa: E402

pytestmark = pytest.mark.usefixtures('qt_app')


def test_the_display_peak_is_read_for_the_primary_display():
    if os.name != 'nt':
        pytest.skip('DXGI')
    peak = nfw.query_display_peak(None)
    assert isinstance(peak, float) and peak >= 0.0
    if nfw.query_display_hdr(None)[0]:
        assert peak > 0.0                     # an HDR display says its peak (400 here)


@pytest.fixture
def widget(monkeypatch):
    monkeypatch.delenv('SYLC_HDR_DISPLAY_ADAPT', raising=False)
    monkeypatch.setattr(nfw, 'query_display_hdr', lambda hwnd=None: (True, 6.0))
    monkeypatch.setattr(nfw, 'query_display_peak', lambda hwnd=None: 400.0)
    w = nfw.NativeFramepackWidget()
    yield w
    w.deleteLater()


def test_the_widget_hands_the_display_peak_and_the_gain(widget):
    assert widget.hdr_brightness == 'desktop'
    assert widget._hdr_args() == (400.0, pytest.approx(6.0))     # the desktop's own scale
    widget.hdr_brightness = 'mastered'
    assert widget._hdr_args() == (400.0, 1.0)


def test_subtitles_follow_the_gain_within_the_display(widget):
    # minor (review): subtitles go through the film's own fitting -- they sit at the
    # film's reference white as the panel shows it, not at the panel's peak
    widget.hdr_brightness = 'mastered'
    assert widget._tone_args()[1] == pytest.approx(203.0 / 80.0)
    widget.hdr_brightness = 'desktop'
    gain = xs.hdr_brightness_gain('desktop', 6.0)
    want = float(xs.eetf(np.array([203.0 * gain]), 1000.0 * gain, 400.0)[0]) / 80.0
    assert widget._tone_args()[1] == pytest.approx(want)
    assert want < 400.0 / 80.0


def test_the_switch_shows_absolute_light(widget, monkeypatch):
    monkeypatch.setenv('SYLC_HDR_DISPLAY_ADAPT', '0')
    assert widget._hdr_args()[0] == 0.0


def test_the_overlay_offers_the_three_levels():
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    ov = PremiumControlsOverlay()
    labels = [a.text() for a in ov.hdr_brightness_actions]
    assert labels == ['As mastered', 'Brighter', 'Like the desktop']
    got = []
    ov.hdr_brightness_selected.connect(got.append)
    ov.hdr_brightness_actions[0].trigger()
    assert got == ['mastered']
    ov.set_hdr_brightness_state('brighter')
    assert [a.isChecked() for a in ov.hdr_brightness_actions] == [False, True, False]


class _Host:
    from sylc.picture_format_mixin import PictureFormatMixin as _M
    set_hdr_brightness = _M.set_hdr_brightness
    _init_hdr_brightness = _M._init_hdr_brightness
    _apply_hdr_brightness = _M._apply_hdr_brightness

    def __init__(self, settings):
        self._app_settings = settings
        self.saved = 0
        self.widgets = [SimpleNamespace(hdr_brightness='desktop'), SimpleNamespace(hdr_brightness='desktop')]
        self.controls_overlay = SimpleNamespace(state=[], set_hdr_brightness_state=lambda v: self.controls_overlay.state.append(v))

    def _save_app_settings(self):
        self.saved += 1

    def _display_widgets(self):
        return self.widgets


def test_the_player_keeps_and_applies_the_choice():
    host = _Host({'hdr_brightness': 'brighter'})
    host._init_hdr_brightness()
    assert [w.hdr_brightness for w in host.widgets] == ['brighter'] * 2
    assert host.controls_overlay.state[-1] == 'brighter'
    host.set_hdr_brightness('mastered')
    assert host._app_settings['hdr_brightness'] == 'mastered' and host.saved == 1
    assert [w.hdr_brightness for w in host.widgets] == ['mastered'] * 2
    host.set_hdr_brightness('desktop')                        # the default is not written
    assert 'hdr_brightness' not in host._app_settings


def test_an_eye_window_inherits_the_choice():
    from sylc.native_decoder_mixin import _EYE_INHERITED_RENDER_PARAMS
    assert 'hdr_brightness' in _EYE_INHERITED_RENDER_PARAMS


# ---- review of the adaptation ----
def test_a_widget_born_after_the_choice_starts_with_it(monkeypatch):
    # review (critical): the display widgets are made at the first playback,
    # after the setting was loaded -- a restart lost the saved level
    from sylc.native_decoder_mixin import NativeDecoderMixin
    monkeypatch.setattr(nfw, 'query_display_hdr', lambda hwnd=None: (True, 6.0))
    monkeypatch.setattr(nfw, 'query_display_peak', lambda hwnd=None: 400.0)
    host = SimpleNamespace(_picture_scale=None, _hdr_brightness='mastered')
    w = NativeDecoderMixin._make_display_widget(host)
    try:
        assert w.hdr_brightness == 'mastered'
    finally:
        w.deleteLater()


def test_without_a_known_display_peak_the_light_stays_absolute(widget, monkeypatch):
    # review: a gain with no fitting clipped more than before (169 cd/m2 against 400)
    widget._display_peak = 0.0
    assert widget._hdr_args() == (0.0, 1.0)
    assert widget._tone_args()[1] == pytest.approx(203.0 / 80.0)
    widget._display_peak = 400.0
    monkeypatch.setenv('SYLC_HDR_DISPLAY_ADAPT', '0')
    assert widget._hdr_args() == (0.0, 1.0)                    # the rollback: absolute light


class _Renderer:
    def __init__(self):
        self.calls = []

    def set_hdr_params(self, peak, gain):
        self.calls.append(('hdr', peak, round(gain, 4)))

    def set_tone_params(self, peak, white):
        self.calls.append(('tone', peak, round(white, 4)))

    def present(self, interval):
        self.calls.append(('present', interval))
        return True


def test_a_new_level_shows_at_once_on_a_paused_picture(widget, monkeypatch):
    # review: the level reached the renderer with the next frame only
    fake = widget._r = _Renderer()
    widget.has_video = True
    monkeypatch.setattr(widget, '_settle_present', lambda timeout: None)
    widget.set_hdr_brightness('mastered')
    assert widget.hdr_brightness == 'mastered'
    assert ('hdr', 400.0, 1.0) in fake.calls and fake.calls[-1] == ('present', 0)
    fake.calls.clear()
    widget.set_hdr_brightness('mastered')                     # no change: nothing redrawn
    assert fake.calls == []
    widget._r = None


def test_the_player_redraws_every_widget_with_the_new_level():
    host = _Host({})
    seen = []
    for w in host.widgets:
        w.set_hdr_brightness = lambda level, w=w: (seen.append(level), setattr(w, 'hdr_brightness', level))
    host._init_hdr_brightness()
    host.set_hdr_brightness('brighter')
    assert seen[-2:] == ['brighter', 'brighter']



class _Partial:
    """A renderer of a module that has the tone parameters but not the HDR ones."""

    def __init__(self):
        self.calls = []

    def set_tone_params(self, peak, white):
        self.calls.append('tone')

    def set_range_mode(self, mode):
        self.calls.append('range')


def test_an_older_module_keeps_the_sdr_curve(widget):
    # minor 1: one try block for all three made a missing set_hdr_params switch
    # the tone parameters off too
    fake = _Partial()
    widget._push_tone_state(fake)
    widget._push_tone_state(fake)
    assert fake.calls == ['tone', 'range', 'tone', 'range']
    assert widget._have_tone_params and not widget._have_hdr_params


def test_a_late_peak_moves_smoothly_once_the_picture_shows(widget, monkeypatch):
    # minor 4: the peak refined off the GUI thread used to jump the fitting
    clock = [100.0]
    monkeypatch.setattr(nfw.time, 'monotonic', lambda: clock[0])
    widget.has_video = False
    widget.tone_peak_nits = 4000.0
    assert widget._tone_peak_now() == 4000.0                       # no picture yet: at once
    widget.has_video = True
    widget.tone_peak_nits = 1000.0
    first = widget._tone_peak_now()
    assert 1000.0 < first < 4000.0
    clock[0] += 0.1
    second = widget._tone_peak_now()
    assert 1000.0 < second < first
    clock[0] += 2.0
    assert widget._tone_peak_now() == pytest.approx(1000.0, rel=1e-3)
