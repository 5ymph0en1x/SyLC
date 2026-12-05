"""Picture format for anamorphic lenses: geometry, display widget, player
logic and the controls-bar menu.

The geometry in sylc.picture_format mirrors the native renderer; that mirror
was checked against frames actually rendered by the renderer (every stereo
layout, several window shapes and sources). Here the renderer is a recording
double, so the suite needs neither a GPU nor media.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from sylc import picture_format as pf
from sylc.picture_format_mixin import PictureFormatMixin

LENS_133 = 4.0 / 3.0


# ------------------------------------------------------------------ values

def test_neutral_is_the_absence_of_any_scale():
    assert pf.NEUTRAL == (1.0, 1.0)
    assert pf.is_neutral((1.0, 1.0))
    assert pf.is_neutral((1.0004, 0.9997))          # a slider resting off centre
    assert not pf.is_neutral((1.0, 1.35))


@pytest.mark.parametrize('junk', [None, 'x', float('nan'), float('inf'), 0, -2, [], {}])
def test_unreadable_scales_mean_off(junk):
    assert pf.clean_scale(junk) == 1.0
    assert pf.normalize(junk) == pf.NEUTRAL
    assert pf.normalize((junk, junk)) == pf.NEUTRAL


def test_scales_are_kept_inside_the_supported_range():
    assert pf.clean_scale(0.1) == pf.MIN_SCALE
    assert pf.clean_scale(9.0) == pf.MAX_SCALE


def test_lens_is_never_below_one():
    assert pf.clean_lens(0.7) == 1.0
    assert pf.clean_lens('x') == 1.0
    assert pf.clean_lens(1.25) == 1.25
    assert pf.clean_lens(7.0) == 2.0


def test_vertical_stretch_removes_exactly_the_bars_of_the_format():
    assert pf.vertical_for_format(2.40) == pytest.approx(2.40 / (16 / 9), abs=1e-4)
    assert pf.vertical_for_format(16 / 9) == 1.0
    assert pf.vertical_for_format(1.33) == 1.0      # narrower than the frame: no bars to remove


def test_scope_film_behind_a_133_lens_needs_almost_no_horizontal_scale():
    horizontal, vertical = pf.scale_for(2.40, LENS_133)
    assert vertical == pytest.approx(1.35, abs=1e-4)
    assert horizontal == pytest.approx(1.0125, abs=1e-4)
    # What reaches the screen has the film's own shape again.
    assert horizontal * LENS_133 == pytest.approx(vertical, abs=1e-3)


def test_16_9_film_behind_a_lens_left_in_place_is_squeezed_by_the_lens_factor():
    for _label, lens in pf.LENSES:
        assert pf.scale_for(16 / 9, lens) == (pf.clean_scale(1.0 / lens), 1.0)


def test_every_format_and_lens_pair_is_recognised_and_a_trim_is_not():
    for _lens_label, lens in pf.LENSES:
        for index, (_label, aspect) in enumerate(pf.FORMATS):
            assert pf.describe(pf.scale_for(aspect, lens), lens) == index
    assert pf.describe((0.91, 1.17), 1.0) is None
    assert pf.describe((1.0, 1.0), 1.0) == 0


# ---------------------------------------------------------------- geometry

def test_a_picture_that_overflows_its_slot_is_cropped_symmetrically():
    u0, v0, u1, v1 = pf.visible_window(1.0, 1.35)
    assert (u0, u1) == (0.0, 1.0)
    assert v0 == pytest.approx(0.35 / 2.7)
    assert v1 == pytest.approx(1.0 - 0.35 / 2.7)
    assert pf.visible_window(0.75, 1.0) == (0.0, 0.0, 1.0, 1.0)


def test_slot_fills_combine_the_aspect_fit_and_the_scale():
    # 16:9 picture in a 16:9 window: the scale is the fill.
    assert pf.slot_fills(pf.MODE_2D, 1920, 1080, 16 / 9, (0.75, 1.35)) == \
        pytest.approx((0.75, 1.35))
    # Half-width SBS slot: a 16:9 eye fills the height of nothing, the width of all.
    hfill, vfill = pf.slot_fills(pf.MODE_SBS, 1920, 1080, 16 / 9, (1.0, 1.0))
    assert (hfill, vfill) == pytest.approx((1.0, 1.0))
    # Frame packing: every eye owns a 1920x1080 slot whatever the window is.
    assert pf.slot_fills(pf.MODE_FRAMEPACK, 300, 900, 2.40, (1.0, 1.0)) == \
        pytest.approx((1.0, (16 / 9) / 2.40))


def test_output_pixels_map_to_the_right_eye_and_stay_black_in_the_bars():
    # 2D, horizontal squeeze 0.75: 12.5 % black on each side.
    assert pf.eye_uv_at(pf.MODE_2D, 1600, 900, 16 / 9, (0.75, 1.0), 100, 450) is None
    eye, u, v = pf.eye_uv_at(pf.MODE_2D, 1600, 900, 16 / 9, (0.75, 1.0), 800, 450)
    assert (eye, u, v) == (0, pytest.approx(0.5), pytest.approx(0.5))
    # Vertical stretch 1.35: the top of the screen shows the picture 13 % down.
    eye, u, v = pf.eye_uv_at(pf.MODE_2D, 1600, 900, 16 / 9, (1.0, 1.35), 800, 0)
    assert v == pytest.approx(0.35 / 2.7, abs=1e-6)

    # SBS: each half is its own slot, scaled about its own centre.
    left = pf.eye_uv_at(pf.MODE_SBS, 1600, 900, 16 / 9, (1.0, 1.2), 400, 450)
    right = pf.eye_uv_at(pf.MODE_SBS, 1600, 900, 16 / 9, (1.0, 1.2), 1200, 450)
    assert left[0] == 0 and right[0] == 1
    assert left[1:] == pytest.approx(right[1:])
    assert left[1:] == pytest.approx((0.5, 0.5))

    # Top-and-bottom likewise.
    top = pf.eye_uv_at(pf.MODE_TAB, 1600, 900, 16 / 9, (0.8, 1.0), 800, 225)
    bottom = pf.eye_uv_at(pf.MODE_TAB, 1600, 900, 16 / 9, (0.8, 1.0), 800, 675)
    assert top[0] == 0 and bottom[0] == 1
    assert top[1:] == pytest.approx(bottom[1:])


def test_frame_packing_keeps_its_gap_and_scales_each_eye_inside_its_own_slot():
    w, h = 1920, 2205
    args = (pf.MODE_FRAMEPACK, w, h, 16 / 9, (1.0, 1.35))
    assert pf.eye_uv_at(*args, 960, 1100) is None            # the 45-line gap
    left = pf.eye_uv_at(*args, 960, 540)
    right = pf.eye_uv_at(*args, 960, 1125 + 540)
    assert left[0] == 0 and right[0] == 1
    assert left[1:] == pytest.approx((0.5, 0.5))
    assert right[1:] == pytest.approx((0.5, 0.5), abs=1e-3)
    # The stretched left eye never spills into the gap or the right eye.
    last_left = pf.eye_uv_at(*args, 960, 1079)
    assert last_left[0] == 0 and last_left[2] < 1.0 - 0.35 / 2.7 + 1e-3


# ---------------------------------------------------------------- overlays

def test_a_subtitle_stretched_off_the_screen_is_slid_back_in_untouched_otherwise():
    window = pf.visible_window(1.0, 1.35)                    # v from 0.13 to 0.87
    inside = (0.3, 0.5, 0.4, 0.1)
    assert pf.keep_rect_visible(inside, window) == inside
    low = pf.keep_rect_visible((0.3, 0.92, 0.4, 0.06), window)
    assert low[1] + low[3] == pytest.approx(window[3])
    assert low[0] == 0.3 and low[2:] == (0.4, 0.06)          # size is never changed
    high = pf.keep_rect_visible((0.3, 0.0, 0.4, 0.06), window)
    assert high[1] == pytest.approx(window[1])
    tall = pf.keep_rect_visible((0.0, 0.0, 1.0, 1.0), window)
    assert tall[1] + tall[3] / 2 == pytest.approx(0.5)       # too tall: centred


def test_the_hud_is_laid_out_inside_what_is_actually_on_screen():
    window = (0.0, 0.125, 1.0, 0.875)
    assert pf.map_rect_into((0.0, 0.0, 1.0, 1.0), window) == pytest.approx(window[:2] + (1.0, 0.75))
    x, y, w, h = pf.map_rect_into((0.1, 0.9, 0.8, 0.1), window)
    assert y + h == pytest.approx(0.875)
    assert pf.map_rect_into((0.1, 0.2, 0.3, 0.4), (0.0, 0.0, 1.0, 1.0)) == \
        pytest.approx((0.1, 0.2, 0.3, 0.4))


# ----------------------------------------------------------- display widget

class _Renderer:
    """Recording double of the native renderer (current .pyd)."""

    def __init__(self):
        self.scales = []
        self.uniforms = []
        self.presents = []

    def set_uniforms(self, *args, **kwargs):
        self.uniforms.append(args)

    def set_source_aspect(self, *args):
        pass

    def set_color_params(self, *args):
        pass

    def set_video_time_ms(self, *args):
        pass

    def set_picture_scale(self, horizontal, vertical):
        self.scales.append((horizontal, vertical))

    def set_yuv_frame(self, *planes, **kwargs):
        return True

    def set_subtitle_rgba(self, *args, **kwargs):
        return True

    def clear_subtitle(self, *args, **kwargs):
        return True

    def present(self, *args):
        self.presents.append(args)
        return True

    def last_error(self):
        return ""

    def shutdown(self):
        pass


class _OldRenderer(_Renderer):
    """A .pyd built before the picture format existed."""
    set_picture_scale = None


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def widget(qt_app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _Renderer()
    yield w
    w._r = None
    w.deleteLater()


def _planes():
    y = np.zeros((72, 128), np.uint8)
    u = v = np.zeros((36, 64), np.uint8)
    return (y, u, v)


def test_a_plain_picture_never_touches_the_renderer(widget):
    for _ in range(3):
        widget.set_frame_yuv_views(_planes(), _planes())
    assert widget._r.scales == []
    assert widget.picture_visible_window() == (0.0, 0.0, 1.0, 1.0)


def test_the_scale_reaches_the_renderer_once_and_again_only_when_it_changes(widget):
    widget.set_frame_yuv_views(_planes(), _planes())
    widget.set_picture_scale(1.0125, 1.35)
    assert widget._r.scales == [(1.0125, 1.35)]
    for _ in range(3):
        widget.set_frame_yuv_views(_planes(), _planes())
    assert widget._r.scales == [(1.0125, 1.35)]
    widget.set_picture_scale(1.0, 1.0)
    assert widget._r.scales[-1] == (1.0, 1.0)                # switching it off is a change


def test_a_paused_picture_is_redrawn_at_once(widget):
    widget.set_frame_yuv_views(_planes(), _planes())
    assert widget.has_video
    before = len(widget._r.presents)
    widget.set_picture_scale(0.75, 1.0)
    assert len(widget._r.presents) == before + 1
    assert widget._r.presents[-1] == (0,)                    # never blocks on vsync
    widget.set_picture_scale(0.75, 1.0)                      # same value: nothing to do
    assert len(widget._r.presents) == before + 1


def test_a_scale_set_before_any_renderer_exists_follows_the_first_frame(qt_app):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w.set_picture_scale(0.75, 1.0)                           # no renderer yet
    assert w.picture_scale == (0.75, 1.0)
    w._r = _Renderer()
    w.set_frame_yuv_views(_planes(), _planes())
    assert w._r.scales == [(0.75, 1.0)]
    w._r = None
    w.deleteLater()


def test_a_rebuilt_renderer_is_given_the_scale_again(widget):
    widget.set_picture_scale(0.75, 1.0)
    widget.set_frame_yuv_views(_planes(), _planes())
    widget._invalidate_renderer("test")
    fresh = _Renderer()
    widget._r = fresh
    widget.set_frame_yuv_views(_planes(), _planes())
    assert fresh.scales == [(0.75, 1.0)]


def test_an_older_native_module_keeps_playing_unscaled(qt_app, caplog):
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    w = NativeFramepackWidget()
    w._r = _OldRenderer()
    w.set_frame_yuv_views(_planes(), _planes())              # off: never probed
    assert w._have_picture_scale
    w.set_picture_scale(0.75, 1.0)
    for _ in range(3):
        w.set_frame_yuv_views(_planes(), _planes())
    assert not w._have_picture_scale
    assert len(w._r.presents) >= 4                           # frames kept flowing
    assert sum('set_picture_scale unavailable' in r.getMessage()
               for r in caplog.records) == 1
    w._r = None
    w.deleteLater()


def test_hud_hit_testing_follows_the_scaled_picture(widget):
    widget.resize(1600, 900)
    widget.set_stereo_mode('sbs')
    widget.source_aspect = 16 / 9
    widget.set_picture_scale(1.0, 1.2)
    expected = pf.eye_uv_at(pf.MODE_SBS, 1600, 900, 16 / 9, (1.0, 1.2), 400, 300)
    assert widget.stereo_hud_video_uv(400, 300) == pytest.approx(expected[1:])
    assert widget.picture_visible_window() == pytest.approx(
        pf.visible_window(*pf.slot_fills(pf.MODE_SBS, 1600, 900, 16 / 9, (1.0, 1.2))))


def test_a_subtitle_in_the_cropped_bar_is_brought_back_on_screen(widget):
    widget.resize(1600, 900)
    widget.set_stereo_mode('2d')
    widget.source_aspect = 16 / 9
    rgba = np.zeros((40, 400, 4), np.uint8)
    widget.set_subtitle(rgba, 576, 1004, 768, 54)             # pixels of a 1920x1080 frame
    widget.set_frame_yuv_views(_planes(), _planes())
    plain = widget._r.uniforms[-1]
    assert plain[3] == pytest.approx(0.93, abs=0.02)         # untouched without a scale

    widget.set_picture_scale(1.0, 1.35)
    widget.set_frame_yuv_views(_planes(), _planes())
    moved = widget._r.uniforms[-1]
    bottom = pf.visible_window(1.0, 1.35)[3]
    assert moved[3] + moved[5] == pytest.approx(bottom, abs=1e-6)
    assert moved[2] == plain[2] and moved[4:6] == plain[4:6]  # only slid, never resized


def test_the_playback_hud_keeps_its_place_on_the_screen_when_the_picture_is_cropped():
    from types import SimpleNamespace
    from sylc.stereo_hud import StereoHudController
    controller = SimpleNamespace(_source_video_aspect=lambda target: 16 / 9,
                                 _eye_aspect=lambda target: 16 / 9)
    target = SimpleNamespace(_last_eye_size=(1920, 1080),
                             width=lambda: 1920, height=lambda: 1080)
    plain = StereoHudController._hud_rect(controller, target, 1900, 120)

    target.picture_visible_window = lambda: (0.0, 0.0, 1.0, 1.0)
    assert StereoHudController._hud_rect(controller, target, 1900, 120) == plain

    window = pf.visible_window(1.0, 1.35)
    target.picture_visible_window = lambda: window
    cropped = StereoHudController._hud_rect(controller, target, 1900, 120)
    assert cropped == pytest.approx(pf.map_rect_into(plain, window))
    assert window[1] <= cropped[1] and cropped[1] + cropped[3] <= window[3]


def test_eye_windows_inherit_the_scale():
    from sylc.native_decoder_mixin import _EYE_INHERITED_RENDER_PARAMS
    assert 'picture_scale' in _EYE_INHERITED_RENDER_PARAMS


# ------------------------------------------------------------- player logic

class _Widget:
    def __init__(self):
        self.calls = []

    def set_picture_scale(self, horizontal, vertical):
        self.calls.append((horizontal, vertical))


class _Core:
    def __init__(self):
        self.commands = []

    def command_async(self, *command, **kwargs):
        self.commands.append(command)


class _Overlay:
    def __init__(self):
        self.states = []

    def set_picture_format_state(self, scale, lens, format_index, sliders=True):
        self.states.append((scale, lens, format_index, sliders))


class _Host(PictureFormatMixin):
    def __init__(self, settings=None, memory=None):
        self._app_settings = dict(settings or {})
        self._file_memory = dict(memory or {})
        self.saved = 0
        self.remembered = []
        self.widgets = [_Widget(), _Widget()]
        self.player = _Core()
        self.controls_overlay = _Overlay()
        self._init_picture_format()

    def _display_widgets(self):
        return iter(self.widgets)

    def _save_app_settings(self):
        self.saved += 1

    def _remember_for_file(self, **fields):
        self.remembered.append(fields)
        for name, value in fields.items():
            if value is None:
                self._file_memory.pop(name, None)
            else:
                self._file_memory[name] = value


def _sets(core):
    return [(c[1], float(c[2])) for c in core.commands if c[0] == 'set']


def test_without_lens_or_memory_nothing_is_sent_anywhere():
    host = _Host()
    host._picture_format_for_new_file()
    assert host._picture_scale == pf.NEUTRAL
    assert host.player.commands == []
    assert host.saved == 0 and host.remembered == []
    assert host._picture_format_mpv_config() == {}
    assert all(set(w.calls) <= {pf.NEUTRAL} for w in host.widgets)
    assert host.controls_overlay.states[-1][:3] == (pf.NEUTRAL, 1.0, 0)


def test_choosing_a_film_format_reshapes_every_display_and_is_remembered():
    host = _Host(settings={'picture_lens': LENS_133})
    host.set_picture_format(2.40)
    assert host._picture_scale == pytest.approx((1.0125, 1.35), abs=1e-3)
    for w in host.widgets:
        assert w.calls[-1] == host._picture_scale
    assert _sets(host.player)[-2:] == [
        ('video-scale-x', pytest.approx(1.0125, abs=1e-3)),
        ('video-scale-y', pytest.approx(1.35, abs=1e-3))]
    # Stored as it lands on the screen, independent of the lens.
    assert host.remembered[-1]['picture_format'] == pytest.approx([1.35, 1.35], abs=1e-3)
    assert host.controls_overlay.states[-1][2] == 5          # FORMATS index of 2.40:1
    assert host.saved == 0                                   # the lens setting was not touched


def test_back_to_16_9_forgets_the_title_instead_of_storing_ones():
    host = _Host()
    host.set_picture_format(2.40)
    host.set_picture_format(16 / 9)
    assert host.remembered[-1] == {'picture_format': None}
    assert host._picture_scale == pf.NEUTRAL
    assert _sets(host.player)[-2:] == [('video-scale-x', 1.0), ('video-scale-y', 1.0)]


@pytest.mark.parametrize('lens', [value for _label, value in pf.LENSES])
def test_what_is_remembered_does_not_depend_on_the_lens_in_place(lens):
    host = _Host(settings={'picture_lens': lens})
    host.set_picture_format(2.40)
    assert host.remembered[-1] == {'picture_format': [1.35, 1.35]}
    host.set_picture_format(16 / 9)
    assert host.remembered[-1] == {'picture_format': None}
    assert host._picture_shape == pf.NEUTRAL


def test_the_lens_is_a_room_setting_and_leaves_the_title_alone():
    host = _Host()
    host.set_picture_format(2.40)
    stored = list(host.remembered)
    host.set_picture_lens(LENS_133)
    assert host._app_settings['picture_lens'] == pytest.approx(LENS_133, abs=1e-4)
    assert host.saved == 1
    assert host.remembered == stored                         # per-title memory untouched
    assert host._picture_scale == pytest.approx((1.0125, 1.35), abs=1e-3)
    assert host.controls_overlay.states[-1][2] == 5          # still "2.40:1"

    host.set_picture_lens(LENS_133)                          # same lens: no rewrite
    assert host.saved == 1
    host.set_picture_lens(1.0)
    assert 'picture_lens' not in host._app_settings
    assert host._picture_scale == pytest.approx((1.35, 1.35), abs=1e-3)


def test_a_new_title_recalls_its_own_format_or_starts_plain_behind_the_lens():
    host = _Host(settings={'picture_lens': 1.25},
                 memory={'picture_format': [1.35, 1.35]})
    host._picture_format_for_new_file()
    assert host._picture_scale == pytest.approx((1.08, 1.35), abs=1e-3)
    assert host.remembered == []                             # recalling is not choosing

    host._file_memory = {}
    host._picture_format_for_new_file()
    assert host._picture_scale == (0.8, 1.0)


@pytest.mark.parametrize('junk', ['wide', [1.0], [1, 2, 3], [0, 1], ['a', 'b'],
                                  [float('nan'), 1.0], {'x': 1}])
def test_a_damaged_memory_entry_means_a_plain_picture(junk):
    host = _Host(memory={'picture_format': junk})
    host._picture_format_for_new_file()
    assert host._picture_scale == pf.NEUTRAL


def test_dragging_a_slider_shows_without_writing_and_releasing_writes_once():
    host = _Host(settings={'picture_lens': 1.25})
    host.preview_picture_scale(0.9, 1.1)
    host.preview_picture_scale(0.92, 1.1)
    assert host.remembered == []
    assert host.widgets[0].calls[-1] == (0.92, 1.1)
    assert host.controls_overlay.states[-1][3] is False      # the handle is not pulled back
    host.set_picture_scale(0.92, 1.1)
    assert host.remembered == [{'picture_format': pytest.approx([1.15, 1.1])}]
    assert host.controls_overlay.states[-1][2] is None       # a hand-set pair
    assert host.controls_overlay.states[-1][3] is True


def test_a_remembered_shape_out_of_reach_is_brought_to_what_can_be_drawn():
    host = _Host(settings={'picture_lens': 1.5}, memory={'picture_format': [9.0, 0.1]})
    host._picture_format_for_new_file()
    assert host._picture_scale == (pf.MAX_SCALE, pf.MIN_SCALE)
    assert host._picture_shape == (pf.MAX_SCALE * 1.5, pf.MIN_SCALE)


def test_mpv_is_only_told_about_changes():
    host = _Host()
    host.set_picture_format(2.40)
    count = len(host.player.commands)
    host.set_picture_format(2.40)
    assert len(host.player.commands) == count


def test_a_new_mpv_core_starts_with_the_current_picture():
    host = _Host(settings={'picture_lens': 1.25})
    assert host._picture_format_mpv_config() == {
        'video-scale-x': '0.8000', 'video-scale-y': '1.0000'}
    # The options above already carry it: the first push to that core is skipped.
    host.player = _Core()
    host._apply_picture_scale(host._picture_scale)
    assert host.player.commands == []


def test_playing_with_no_mpv_core_or_a_refusing_display_never_raises():
    host = _Host()
    host.player = None

    class Broken:
        def set_picture_scale(self, *_):
            raise RuntimeError("device lost")

    host.widgets.append(Broken())
    host.set_picture_format(2.40)
    assert host.widgets[0].calls[-1] == host._picture_scale


def test_the_player_window_is_wired_to_the_feature():
    import ast
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, 'SyLC_3D_Player.py'), encoding='utf-8') as handle:
        source = handle.read()
    tree = ast.parse(source)
    window = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.ClassDef) and node.name == 'PlayerWindow')
    assert 'PictureFormatMixin' in {base.id for base in window.bases
                                    if isinstance(base, ast.Name)}
    assert 'self._init_picture_format()' in source
    for signal, slot in (('picture_format_selected', 'set_picture_format'),
                         ('picture_lens_selected', 'set_picture_lens'),
                         ('picture_scale_preview', 'preview_picture_scale'),
                         ('picture_scale_changed', 'set_picture_scale')):
        assert 'controls_overlay.%s.connect(self.%s)' % (signal, slot) in source
    src = os.path.join(root, 'src', 'sylc')
    with open(os.path.join(src, 'media_loading_mixin.py'), encoding='utf-8') as handle:
        assert "'_picture_format_for_new_file'" in handle.read()
    with open(os.path.join(src, 'media_session_mixin.py'), encoding='utf-8') as handle:
        assert "'_picture_format_mpv_config'" in handle.read()


# ---------------------------------------------------------------- controls

@pytest.fixture
def overlay(qt_app):
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    widget = PremiumControlsOverlay()
    yield widget
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def _record(overlay):
    events = []
    overlay.picture_format_selected.connect(lambda v: events.append(('format', v)))
    overlay.picture_lens_selected.connect(lambda v: events.append(('lens', v)))
    overlay.picture_scale_preview.connect(lambda h, v: events.append(('preview', h, v)))
    overlay.picture_scale_changed.connect(lambda h, v: events.append(('changed', h, v)))
    return events


def test_the_menu_offers_the_formats_and_lenses_of_the_model(overlay):
    assert [a.text() for a in overlay.picture_format_actions] == \
        [label for label, _ in pf.FORMATS]
    assert [a.text() for a in overlay.picture_lens_actions] == \
        [label for label, _ in pf.LENSES]
    assert overlay.picture_format_button.menu() is overlay.picture_format_menu
    assert overlay.picture_format_menu.width() == overlay._PICTURE_MENU_WIDTH


def test_picking_a_format_or_a_lens_tells_the_host_the_number(overlay):
    events = _record(overlay)
    overlay.picture_format_actions[5].trigger()
    overlay.picture_lens_actions[2].trigger()
    assert events == [('format', pytest.approx(2.40)), ('lens', pytest.approx(LENS_133))]


def test_the_menu_shows_the_hosts_state_without_echoing_it_back(overlay):
    events = _record(overlay)
    overlay.set_picture_format_state((1.0125, 1.35), LENS_133, 5)
    assert events == []                                      # showing is not choosing
    assert overlay.picture_format_submenu.title() == "Film format — 2.40:1"
    assert overlay.picture_lens_submenu.title() == "Lens — 1.33x"
    assert [a.isChecked() for a in overlay.picture_format_actions].index(True) == 5
    assert overlay.picture_vertical_slider.value() == 1350
    assert overlay.picture_vertical_value.text() == "135.0 %"
    assert overlay.picture_format_button._active_look

    overlay.set_picture_format_state((0.9, 1.1), 1.0, None)  # trimmed by hand
    assert overlay.picture_format_submenu.title() == "Film format — Custom"
    assert not any(a.isChecked() for a in overlay.picture_format_actions)
    assert overlay.picture_lens_submenu.title() == "Lens — None"

    overlay.set_picture_format_state((1.0, 1.0), 1.0, 0)
    assert not overlay.picture_format_button._active_look
    assert overlay.picture_format_actions[0].isChecked()


def test_a_slider_step_without_a_drag_is_a_final_value(overlay):
    events = _record(overlay)
    overlay.picture_vertical_slider.setValue(1200)           # arrow key, wheel, groove click
    assert events == [('changed', 1.0, 1.2)]
    assert overlay.picture_vertical_value.text() == "120.0 %"


def test_a_drag_previews_and_only_the_release_is_final(overlay):
    events = _record(overlay)
    slider = overlay.picture_horizontal_slider
    slider.setSliderDown(True)
    slider.setValue(760)
    slider.setValue(750)
    assert events == [('preview', 0.76, 1.0), ('preview', 0.75, 1.0)]
    overlay.set_picture_format_state((0.75, 1.0), 1.0, None, sliders=False)
    assert slider.value() == 750                             # left alone during the drag
    slider.setSliderDown(False)                              # emits sliderReleased
    assert events[-1] == ('changed', 0.75, 1.0)


def test_the_button_takes_no_room_on_a_bar_that_has_none_to_spare(overlay, qt_app):
    """The bar is full at its historical width: an unused picture format must
    leave it exactly as it was."""
    button, meter = overlay.picture_format_button, overlay.vu_meter
    overlay.setMinimumWidth(0)
    overlay.resize(1260, 130)                                # the default window's bar
    overlay.show()
    qt_app.processEvents()
    assert button.isHidden()
    assert meter.minimumWidth() == meter.MIN_W

    overlay.resize(overlay.PICTURE_BUTTON_LAYOUT_WIDTH, 130)
    qt_app.processEvents()
    assert not button.isHidden()
    assert meter.minimumWidth() == meter.MIN_W

    overlay.resize(1260, 130)
    qt_app.processEvents()
    assert button.isHidden()


def test_once_in_use_the_button_stays_and_the_meter_lends_it_the_room(overlay, qt_app):
    button, meter = overlay.picture_format_button, overlay.vu_meter
    overlay.setMinimumWidth(0)
    overlay.resize(1260, 130)
    overlay.show()
    qt_app.processEvents()
    overlay.set_picture_format_state((0.75, 1.0), LENS_133, 0)
    qt_app.processEvents()
    assert not button.isHidden()
    # Exactly the 48 px the bar is short of, taken from its one flexible part.
    assert meter.minimumWidth() == meter.MIN_W - (overlay.PICTURE_BUTTON_LAYOUT_WIDTH - 1260)

    overlay.set_picture_format_state((1.0, 1.0), 1.0, 0)     # feature no longer used
    qt_app.processEvents()
    assert button.isHidden()
    assert meter.minimumWidth() == meter.MIN_W


def test_the_bar_stays_up_while_the_picture_menu_is_open():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, 'src', 'sylc', 'window_presentation_mixin.py')
    with open(path, encoding='utf-8') as handle:
        source = handle.read()
    for name in ('picture_format_menu', 'picture_format_submenu', 'picture_lens_submenu'):
        assert "'%s'" % name in source


# ------------------------------------------------------------ native module

def test_the_native_renderer_accepts_a_picture_scale():
    """Runs against whichever native module the suite loads; skipped on one
    built before the picture format."""
    native = pytest.importorskip("mvc_demuxer_cpp")
    if not hasattr(native.NativeRenderer, 'set_picture_scale'):
        pytest.skip("native module predates set_picture_scale")
    renderer = native.NativeRenderer()
    renderer.set_picture_scale(1.0125, 1.35)                 # before initialize: stored, no crash
    renderer.set_picture_scale(float('nan'), -3.0)           # nonsense is clamped, not obeyed
    renderer.set_picture_scale(1.0, 1.0)
