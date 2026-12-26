"""Subtitle files that are not inside the film: opened, dropped, found beside it.

mpv owns them (it reads every format and text encoding) and gives each a track
number of its own. In the player's menu they carry the NEGATIVE of that number:
the native decoders number the film's own tracks from 1, and the two lists must
never be mistaken for each other.
"""

import os

import pytest

from sylc.external_subtitles import (
    ExternalSubtitleMixin, is_subtitle_file, split_dropped,
)
from sylc.media_session_mixin import MediaSessionMixin
from sylc.subtitle_track_mixin import SubtitleTrackMixin


# --------------------------------------------------------------- stand-ins

class _Signal:
    def __init__(self):
        self.sent = []

    def emit(self, payload):
        self.sent.append(payload)


class _Core:
    """mpv as the mixin sees it: a track list, options, queued commands."""

    def __init__(self, tracks=()):
        self.track_list = [{'type': 'video', 'id': 1}, *tracks]
        self.options = {}
        self.sid = 'no'
        self.queued = []
        self.observed, self.unobserved = [], 0

    def __setitem__(self, name, value):
        self.options[name] = value

    def command_async(self, *args, callback=None):
        self.queued.append((args, callback))

    def observe_property(self, name, _handler):
        self.observed.append((name, self.options.get('sid')))

    def unobserve_property(self, _name, _handler):
        self.unobserved += 1

    def finish(self, error=None, codec='subrip'):
        """mpv answers the oldest queued sub-add."""
        args, callback = self.queued.pop(0)
        if error is None:
            sids = [t['id'] for t in self.track_list if t['type'] == 'sub']
            self.track_list.append(_external(max(sids, default=0) + 1, args[1], codec))
        callback(error, None)


def _external(sid, path, codec='subrip', lang=None):
    return {'type': 'sub', 'id': sid, 'external': True, 'codec': codec,
            'title': os.path.basename(path), 'external-filename': path, 'lang': lang}


def _embedded(sid, lang='eng'):
    return {'type': 'sub', 'id': sid, 'codec': 'subrip', 'lang': lang}


class _Overlay:
    def __init__(self):
        self.subtitle_track_combo = self
        self.embedded, self.external, self.current = [], [], 0

    def update_subtitle_tracks(self, tracks):
        self.embedded, self.external, self.current = [t[0] for t in tracks], [], 0

    def update_subtitle_tracks_streaming(self, tracks):
        self.embedded, self.external, self.current = list(range(1, len(tracks) + 1)), [], 0

    def set_external_subtitles(self, rows):
        self.external = list(rows)

    def select_subtitle(self, track_id):
        self.current = track_id


class _Renderer:
    def __init__(self):
        self.disparity = None

    def set_disparity(self, value):
        self.disparity = value

    def clear(self):
        pass


class _Thread:
    def __init__(self):
        self.subtitle_tracks, self.sequences = [], []
        self.pgDepthChanged = self
        self.connected = 0

    def set_subtitle_track(self, number):
        self.subtitle_tracks.append(number)

    def set_pg_offset_sequence(self, seq):
        self.sequences.append(seq)

    def connect(self, _slot):
        self.connected += 1


class _Manager:
    is_loaded = True
    subtitle_count = 3

    def __init__(self):
        self.enabled, self.installed = None, None

    def set_enabled(self, value):
        self.enabled = value

    def set_video_dimensions(self, *_size):
        pass

    def install_parser(self, parser, _source):
        self.installed = parser
        return True


class _Widget:
    def __init__(self):
        self.depth = 'untouched'

    def set_subtitle(self, *_args):
        pass

    def clear_subtitle(self):
        pass

    def set_subtitle_depth(self, value):
        self.depth = value


class _Player(ExternalSubtitleMixin, SubtitleTrackMixin):
    _remove_mpv_subtext_observer = MediaSessionMixin._remove_mpv_subtext_observer

    def __init__(self, tracks=(), native=False, memory=None):
        self.player = _Core(tracks)
        self.controls_overlay = _Overlay()
        self.has_media = True
        self.current_file_path = r'D:\films\film.mkv'
        self._media_session_id = 7
        self.mvc_mode_active = native
        self.mvc_decoder_thread = _Thread() if native else None
        self.hevc_thread, self._hevc_mode_active = None, False
        self._streaming_subtitle_tracks, self._pgs_subtitle_tracks = [], []
        self._subtitle_manager, self._subtitle_extractor = _Manager(), None
        self._active_streaming_track = self._active_pgs_track_index = None
        self._cached_pgs_track_index = None
        self._text_subtitle_renderer = _Renderer()
        self._text_sub_active, self._text_sub_connected_widgets = False, []
        self._mpv_subtext_observer, self._mpv_subtext_observer_registered = None, False
        self._active_text_sub_depth_key, self._sub_depth_cache = None, {}
        self._bd3d_pg_offset_map, self._pg_depth_connected = {}, False
        self.video_3d_info = {}
        self.active_mvc_widget = _Widget()
        self._file_memory = dict(memory or {})
        self.remembered, self.said, self.timers, self.workers, self.played = [], [], [], [], []
        self.problems = []
        for name in ('external_subtitle_added', 'pgs_parse_complete', 'pgs_notification',
                     'text_sub_depth_ready'):
            setattr(self, name, _Signal())

    def _session_is_current(self, session_id, **_kwargs):
        return session_id == self._media_session_id

    def _native_signal_is_current(self):
        return True

    def _display_widgets(self):
        return [self.active_mvc_widget]

    def _remember_for_file(self, **fields):
        self.remembered.append(fields)

    def show_3d_notification(self, message, success=False, **_kwargs):
        self.said.append((message, success))

    def _show_subtitle_problem(self, message):
        self.problems.append(message)

    def _media_single_shot(self, _delay, callback, _session=None):
        self.timers.append(callback)

    def _start_media_worker(self, target, session_id=None, name=''):
        self.workers.append((name, target))

    def play_file(self, path):
        self.played.append(path)
        self._media_session_id += 1

    def settle(self, error=None, codec='subrip'):
        """mpv answers, then the queued signal reaches the window."""
        self.player.finish(error, codec)
        for payload in self.external_subtitle_added.sent:
            self._on_external_subtitle_added(payload)
        self.external_subtitle_added.sent.clear()

    @property
    def sid(self):
        return self.player.options.get('sid', self.player.sid)


# ------------------------------------------------------------ which files

@pytest.mark.parametrize('name', ['a.srt', 'A.ASS', 'b.ssa', 'c.vtt', 'd.smi', 'e.sup',
                                  'f.sub', 'g.idx'])
def test_subtitle_files_are_recognised(name):
    assert is_subtitle_file(name)


@pytest.mark.parametrize('name', ['film.mkv', 'disc.iso', 'J:\\', 'srt', 'notes.txt', ''])
def test_films_and_the_rest_are_not_subtitles(name):
    assert not is_subtitle_file(name)


def test_a_drop_is_sorted_into_the_film_and_its_subtitles():
    assert split_dropped(['a.srt', 'film.mkv', 'b.ass']) == ('film.mkv', ['a.srt', 'b.ass'])
    assert split_dropped(['a.srt']) == (None, ['a.srt'])
    assert split_dropped(['film.mkv']) == ('film.mkv', [])


# ----------------------------------------------------------------- the menu

def test_a_file_found_beside_the_film_is_listed_apart_from_its_own_tracks():
    window = _Player([_embedded(1), _external(2, r'D:\films\film.srt')])

    window._fetch_subtitle_tracks(7)

    assert window.controls_overlay.embedded == [1]
    assert [row[0] for row in window.controls_overlay.external] == [-2]
    assert 'film.srt' in window.controls_overlay.external[0][1]
    assert window.controls_overlay.current == 0


def test_the_menu_of_a_native_decoder_keeps_the_file_found_beside_the_film():
    window = _Player([_embedded(1), _external(2, r'D:\films\film.srt')], native=True)

    window._on_subtitle_tracks_detected([{'trackNumber': 3, 'isPGS': True}])

    assert window.controls_overlay.embedded == [1]
    assert [row[0] for row in window.controls_overlay.external] == [-2]


def test_mpv_answering_after_the_native_decoder_still_adds_its_files():
    window = _Player([], native=True)
    window._on_subtitle_tracks_detected([{'trackNumber': 3, 'isPGS': True}])
    window.player.track_list.append(_external(2, r'D:\films\film.srt'))

    window._fetch_subtitle_tracks(7)

    assert window.controls_overlay.embedded == [1]          # not rebuilt from mpv
    assert [row[0] for row in window.controls_overlay.external] == [-2]


def test_a_native_list_arriving_late_leaves_the_chosen_file_on():
    window = _Player([_external(1, r'D:\films\film.srt')], native=True)
    window._fetch_subtitle_tracks(7)
    window.change_subtitle_track(-1)

    window._on_subtitle_tracks_detected([{'trackNumber': 3, 'isPGS': True}])

    assert window.sid == 1 and window._text_sub_active
    assert window.controls_overlay.current == -1


# ------------------------------------------------------------ choosing one

def test_choosing_a_file_while_mpv_shows_the_film_is_mpvs_business():
    window = _Player([_external(2, r'D:\films\film.srt')])

    window.change_subtitle_track(-2)

    assert window.player.sid == 2 and not window._text_sub_active


def test_choosing_a_file_with_a_native_decoder_draws_it_on_the_3d_outputs():
    window = _Player([_embedded(1), _external(2, r'D:\films\film.srt')], native=True)
    window._active_streaming_track = 3

    window.change_subtitle_track(-2)

    assert window.sid == 2 and window._text_sub_active
    assert window.mvc_decoder_thread.subtitle_tracks[-1] == 0   # the film's own track is off
    assert window._active_streaming_track is None
    assert window._subtitle_manager.enabled is False


def test_the_choice_is_remembered_with_the_path_of_the_file():
    window = _Player([_external(2, r'D:\films\film.srt')])

    window.change_subtitle_track(-2)

    assert window.remembered == [{'subtitle_track': -2, 'subtitle_track_kind': 'external',
                                  'subtitle_file': r'D:\films\film.srt'}]


def test_a_text_file_keeps_the_depth_written_in_it():
    path = r'D:\films\film.3d.ass'
    window = _Player([_external(1, path, codec='ass')], native=True)
    window._sub_depth_cache[(path, 0)] = 0.02

    window.change_subtitle_track(-1)

    assert window._text_subtitle_renderer.disparity == 0.02


def test_a_blu_ray_subtitle_file_is_read_by_the_players_own_parser():
    path = r'D:\films\film.sup'
    window = _Player([_external(1, path, codec='hdmv_pgs_subtitle')], native=True)
    window._cached_pgs_track_index = 4      # an extracted track of the film was loaded

    window.change_subtitle_track(-1)

    assert [name for name, _ in window.workers] == ['pgs-track-parser']
    window._on_pgs_parsed({'session': 7, 'parser': 'cues', 'sup_path': path, 'external': 1})
    assert window._subtitle_manager.installed == 'cues'
    assert window._subtitle_manager.enabled is True
    # The manager no longer holds the film's track: it must be extracted again.
    assert window._cached_pgs_track_index is None


def test_a_parsed_file_the_viewer_left_meanwhile_is_not_shown():
    path = r'D:\films\film.sup'
    window = _Player([_external(1, path, codec='hdmv_pgs_subtitle')], native=True)
    window.change_subtitle_track(-1)
    window.change_subtitle_track(0)

    window._on_pgs_parsed({'session': 7, 'parser': 'cues', 'sup_path': path, 'external': 1})

    assert window._subtitle_manager.installed is None


def test_an_extracted_track_of_the_film_does_not_replace_the_chosen_file():
    window = _Player([_external(1, r'D:\films\film.srt')], native=True)
    window.change_subtitle_track(-1)

    window._on_pgs_parsed({'session': 7, 'parser': 'cues', 'track_index': 4})

    assert window._subtitle_manager.installed is None


def test_dvd_pictures_are_refused_in_words_where_nothing_can_draw_them():
    window = _Player([_external(1, r'D:\films\film.idx', codec='dvd_subtitle')], native=True)

    window.change_subtitle_track(-1)

    assert 'DVD' in window.problems[-1]
    assert window.controls_overlay.current == 0
    assert not window._text_sub_active and window.remembered == []


def test_dvd_pictures_are_fine_where_mpv_shows_the_film():
    window = _Player([_external(1, r'D:\films\film.idx', codec='dvd_subtitle')])

    window.change_subtitle_track(-1)

    assert window.player.sid == 1


# ------------------------------------------------------ depth on 3D discs

def test_on_a_3d_blu_ray_the_file_floats_where_the_discs_subtitles_do():
    window = _Player([_external(1, r'D:\films\film.srt')], native=True)
    window._bd3d_pg_offset_map = {0x1200: 0, 0x1201: 5}

    window.change_subtitle_track(-1)

    assert window.mvc_decoder_thread.sequences == [0]       # 0 is a sequence, not "none"
    assert window.mvc_decoder_thread.connected == 1


def test_a_file_with_its_own_depth_is_not_moved_by_the_disc():
    path = r'D:\films\film.3d.ass'
    window = _Player([_external(1, path, codec='ass')], native=True)
    window._bd3d_pg_offset_map = {0x1200: 0}
    window.change_subtitle_track(-1)

    window._on_text_sub_depth({'session': 7, 'file_path': path, 'sub_index': 0,
                               'disparity': 0.02, 'pairs': 9})
    window._on_pg_depth_changed(0.05)

    assert window._text_subtitle_renderer.disparity == 0.02
    assert window.active_mvc_widget.depth is None


def test_the_discs_depth_is_back_with_the_discs_own_subtitles():
    path = r'D:\films\film.3d.ass'
    window = _Player([_external(1, path, codec='ass')], native=True)
    window._bd3d_pg_offset_map = {0x1200: 0}
    window._sub_depth_cache[(path, 0)] = 0.02
    window.change_subtitle_track(-1)
    window.change_subtitle_track(0)

    window._on_pg_depth_changed(0.05)

    assert window.active_mvc_widget.depth == 0.05


# ---------------------------------------------------------- opening a file

def test_opening_a_file_loads_it_off_the_gui_thread_then_shows_it():
    window = _Player([_embedded(1)])
    window._fetch_subtitle_tracks(7)

    window.add_external_subtitle(r'E:\subs\other.srt')
    args, _callback = window.player.queued[0]
    assert args == ('sub-add', r'E:\subs\other.srt', 'auto')
    window.settle()

    assert [row[0] for row in window.controls_overlay.external] == [-2]
    assert window.controls_overlay.current == -2
    assert window.player.sid == 2


def test_a_file_already_listed_is_only_selected():
    window = _Player([_external(1, 'D:/films\\film.srt')])

    window.add_external_subtitle(r'd:\films\FILM.srt')

    assert window.player.queued == [] and window.player.sid == 1


def test_an_unreadable_file_is_said_and_changes_nothing():
    window = _Player([_embedded(1)])
    window._fetch_subtitle_tracks(7)
    window.player.sid = 1

    window.add_external_subtitle(r'E:\subs\broken.srt')
    window.settle(error=RuntimeError('mpv -12'))

    assert len(window.problems) == 1 and 'broken.srt' in window.problems[0]
    assert window.player.sid == 1


def test_a_remembered_file_that_became_unreadable_does_not_interrupt_the_film(tmp_path):
    path = tmp_path / 'broken.srt'
    path.write_text('x')
    window = _Player([_embedded(1)], memory={'subtitle_file': str(path),
                                             'subtitle_track_kind': 'external'})
    window._bring_back_external_subtitles()
    window.settle(error=RuntimeError('mpv -12'))

    assert window.problems == []


def test_a_problem_is_a_window_the_viewer_sees_and_the_film_goes_on(qt_app):
    from PySide6.QtWidgets import QMessageBox, QWidget

    class Window(ExternalSubtitleMixin, QWidget):
        pass

    window = Window()
    window.show()
    window._show_subtitle_problem('Could not read “broken.srt”')      # returns at once

    box = window.findChild(QMessageBox)
    assert box.isVisible() and 'broken.srt' in box.text()
    box.close()


def test_a_file_for_the_previous_film_is_forgotten():
    window = _Player([_embedded(1)])
    window.add_external_subtitle(r'E:\subs\other.srt')
    window._media_session_id += 1

    window.settle()

    assert window.controls_overlay.external == [] and window.player.sid == 'no'


def test_without_a_film_the_viewer_is_told_what_to_do():
    window = _Player()
    window.has_media = False

    window.add_external_subtitle(r'E:\subs\other.srt')

    assert window.player.queued == [] and 'film' in window.problems[0]


def test_a_film_mpv_is_still_opening_is_waited_for():
    window = _Player()
    window.player.track_list = []           # a slow disc: nothing known yet

    window.add_external_subtitle(r'E:\subs\other.srt')
    assert window.player.queued == [] and len(window.timers) == 1
    window.player.track_list = [{'type': 'audio', 'id': 1}]
    window.timers.pop()()

    assert window.player.queued[0][0][0] == 'sub-add'


# --------------------------------------------------------- from one play to the next

def test_the_remembered_file_comes_back_with_the_film(tmp_path):
    path = str(tmp_path / 'other.srt')
    open(path, 'w').close()
    window = _Player([_embedded(1)], memory={
        'subtitle_track': -9, 'subtitle_track_kind': 'external', 'subtitle_file': path})

    window._fetch_subtitle_tracks(7)
    window.settle()

    assert window.controls_overlay.current == -2 and window.player.sid == 2


def test_a_remembered_file_that_is_gone_is_silent(tmp_path):
    window = _Player([_embedded(1)], memory={
        'subtitle_track': -9, 'subtitle_track_kind': 'external',
        'subtitle_file': str(tmp_path / 'gone.srt')})

    window._fetch_subtitle_tracks(7)

    assert window.player.queued == [] and window.said == []


def test_a_remembered_file_is_offered_without_being_forced(tmp_path):
    path = str(tmp_path / 'other.srt')
    open(path, 'w').close()
    window = _Player([_embedded(1)], memory={
        'subtitle_track': 0, 'subtitle_track_kind': 'mpv', 'subtitle_file': path})

    window._fetch_subtitle_tracks(7)
    window.settle()

    assert [row[0] for row in window.controls_overlay.external] == [-2]
    assert window.controls_overlay.current == 0 and window.sid == 'no'


# --------------------------------------------------------------- dropping

def test_dropping_a_subtitle_on_the_film_adds_it():
    window = _Player([_embedded(1)])

    window.open_dropped([r'E:\subs\other.srt'])

    assert window.played == [] and window.player.queued[0][0][1] == r'E:\subs\other.srt'


def test_dropping_a_film_plays_it():
    window = _Player()

    window.open_dropped([r'E:\new.mkv', r'E:\other.mkv'])

    assert window.played == [r'E:\new.mkv']


def test_a_film_dropped_with_its_subtitles_opens_with_them():
    window = _Player()

    window.open_dropped([r'E:\new.chs.srt', r'E:\new.mkv'])
    assert window.played == [r'E:\new.mkv'] and window.player.queued == []
    window._fetch_subtitle_tracks(8)
    window.settle()

    assert window.controls_overlay.current == -1


def test_a_refused_film_does_not_leave_its_subtitles_to_the_current_one():
    window = _Player()
    window.play_file = window.played.append         # refused: the session does not change

    window.open_dropped([r'E:\new.srt', r'E:\new.mkv'])
    window._fetch_subtitle_tracks(7)

    assert window.player.queued == []


# --------------------------------------------------------- the real menu

@pytest.fixture
def bar(qt_app):
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    overlay = PremiumControlsOverlay()
    overlay.picked, overlay.asked = [], []
    overlay.subtitle_track_changed.connect(overlay.picked.append)
    overlay.external_subtitle_requested.connect(lambda: overlay.asked.append(True))
    return overlay


def _rows(bar):
    combo = bar.subtitle_track_combo
    return [combo.itemData(i) for i in range(combo.count())]


def _click(bar, row):
    combo = bar.subtitle_track_combo
    combo.view().pressed.emit(combo.model().index(row, combo.modelColumn()))
    combo.setCurrentIndex(row)


@pytest.mark.parametrize('fill', ['update_subtitle_tracks', 'update_subtitle_tracks_streaming'])
def test_every_subtitle_menu_ends_with_the_way_to_open_a_file(bar, fill):
    getattr(bar, fill)([])

    assert _rows(bar)[0] == 0 and _rows(bar)[-1] == bar.SUBTITLE_OPEN_ITEM


def test_files_are_listed_between_the_films_tracks_and_the_open_row(bar):
    bar.update_subtitle_tracks([(1, 'English', '')])
    bar.set_external_subtitles([(-2, 'film.srt')])
    bar.set_external_subtitles([(-2, 'film.srt'), (-3, 'other.srt')])       # replaced, not added

    assert [r for r in _rows(bar) if r is not None] == [0, 1, -2, -3, bar.SUBTITLE_OPEN_ITEM]


def test_listing_files_keeps_the_current_choice(bar):
    bar.update_subtitle_tracks([(1, 'English', '')])
    bar.set_external_subtitles([(-2, 'film.srt')])
    bar.select_subtitle(-2)

    bar.set_external_subtitles([(-2, 'film.srt'), (-3, 'other.srt')])

    assert bar.subtitle_track_combo.currentData() == -2 and bar.picked == []


def test_clicking_the_open_row_asks_for_a_file_and_keeps_the_track(bar):
    bar.update_subtitle_tracks([(1, 'English', '')])
    bar.select_subtitle(1)

    _click(bar, len(_rows(bar)) - 1)

    assert bar.asked == [True] and bar.picked == []
    assert bar.subtitle_track_combo.currentData() == 1


def test_the_wheel_over_the_open_row_opens_nothing(bar):
    bar.update_subtitle_tracks([(1, 'English', '')])
    bar.select_subtitle(1)

    bar.subtitle_track_combo.setCurrentIndex(len(_rows(bar)) - 1)

    assert bar.asked == [] and bar.subtitle_track_combo.currentData() == 1


def test_picking_a_file_in_the_menu_reaches_the_player(bar):
    bar.update_subtitle_tracks([(1, 'English', '')])
    bar.set_external_subtitles([(-2, 'film.srt')])

    _click(bar, _rows(bar).index(-2))

    assert bar.picked == [-2]


def test_the_open_row_also_works_from_the_bar_shown_in_relief(bar):
    from sylc.stereo_hud import StereoHudController
    bar.update_subtitle_tracks([(1, 'English', '')])
    bar.select_subtitle(1)
    hud = StereoHudController.__new__(StereoHudController)
    hud._popup_stack, hud._pressed_widget, hud.interacting = [], None, False
    hud._last_capture = 0.0
    hud._open_combo_popup(bar.subtitle_track_combo)
    entry = hud._popup["entries"][-1]

    hud._activate_popup_entry(entry)

    assert bar.asked == [True] and bar.subtitle_track_combo.currentData() == 1


# ------------------------------------------------------------ the window

class _Drop:
    def __init__(self, *paths):
        from PySide6.QtCore import QUrl
        self.urls_ = [QUrl.fromLocalFile(p) for p in paths]
        self.accepted = False

    def mimeData(self):
        return self

    def urls(self):
        return self.urls_

    def acceptProposedAction(self):
        self.accepted = True


def test_the_window_hands_everything_dropped_over():
    from sylc.window_presentation_mixin import WindowPresentationMixin
    window, event = type('W', (WindowPresentationMixin,), {})(), _Drop('C:/a.mkv', 'C:/a.srt')
    window.got = []
    window.open_dropped = window.got.append

    window.dropEvent(event)

    assert event.accepted and window.got == [['C:/a.mkv', 'C:/a.srt']]


def test_the_player_window_is_wired_for_subtitle_files():
    """The mixin needs its signal declared on the window and both ends connected."""
    source = open(os.path.join(os.path.dirname(__file__), '..', 'SyLC_3D_Player.py'),
                  encoding='utf-8').read()
    assert 'ExternalSubtitleMixin' in source.split('class PlayerWindow')[1].split('QMainWindow')[0]
    assert 'external_subtitle_added = Signal(object)' in source
    assert 'external_subtitle_added.connect(self._on_external_subtitle_added)' in source
    assert 'external_subtitle_requested.connect(self.open_subtitle_dialog)' in source


@pytest.mark.parametrize('code, name', [
    ('chs', 'Chinese (Simplified)'), ('zh-CN', 'Chinese (Simplified)'),
    ('zh-Hans', 'Chinese (Simplified)'), ('cht', 'Chinese (Traditional)'),
    ('zh-TW', 'Chinese (Traditional)')])
def test_the_language_in_the_file_name_is_said_in_words(code, name):
    from sylc.track_metadata import _friendly_track_label
    label = _friendly_track_label(_external(1, 'film.x.srt', lang=code), 'sub')
    assert label.startswith(name)


# ------------------------------------------------- found in the real player

def test_the_name_of_a_3d_layout_is_not_a_language():
    # mpv reads "sbs" in "film.sbs.srt" as a language code.
    player = _Player([_external(1, r'D:\films\film.sbs.srt', lang='sbs')])
    player._list_external_subtitles()
    assert player.controls_overlay.external == [(-1, 'SRT · “film.sbs.srt”')]


def test_a_line_already_on_screen_shows_with_the_newly_chosen_track():
    """mpv reports a CHANGE of text only: when the two tracks say the same thing
    at this moment nothing came, and the renderer had just been cleared."""
    player = _Player()
    player._activate_text_overlay(1)
    player._activate_text_overlay(2)
    # A new observer is always told the current value; and only one is left.
    assert player.player.observed == [('sub-text', 1), ('sub-text', 2)]
    assert player.player.unobserved == 1


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _drawn(qapp, text):
    from sylc.text_subtitle_renderer import TextSubtitleRenderer
    renderer, got = TextSubtitleRenderer(), []
    renderer.subtitle_changed.connect(lambda *args: got.append(args))
    renderer.set_text(text)
    return got[-1]


@pytest.mark.parametrize('text', [
    'This is one of those long lines that a subtitle file found online leaves on a single row',
    '这是一个很长的字幕行没有空格也没有标点符号所以播放器必须自己决定在哪里换行否则两边的文字都会被切掉看不见',
])
def test_a_line_too_long_for_the_picture_goes_on_two_rows(qapp, text):
    one_row = _drawn(qapp, 'short')[4]
    image, x, _y, width, height = _drawn(qapp, text)[:5]
    assert height > 1.5 * one_row and x > 0
    # Nothing touches the sides: the first and last columns are only padding.
    assert not image[:, :4, 3].any() and not image[:, -4:, 3].any()


def test_a_line_that_fits_is_not_touched(qapp):
    assert _drawn(qapp, 'two words')[4] == _drawn(qapp, 'short')[4]


@pytest.mark.parametrize('text, chinese', [
    ('这个字幕必须清楚', True), ('hello', True), ('これは字幕です', False)])
def test_chinese_is_drawn_with_one_chinese_font(qapp, text, chinese):
    # Left to itself Windows drew the characters Japanese shares with Chinese in
    # one font and the simplified ones in another, visibly thinner.
    from sylc.text_subtitle_renderer import TextSubtitleRenderer
    families = TextSubtitleRenderer()._font_for(text).families()
    assert families[0] == 'Segoe UI'
    assert ('Microsoft YaHei UI' == families[1]) is chinese
