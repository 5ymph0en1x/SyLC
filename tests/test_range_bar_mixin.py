# -*- coding: utf-8 -*-
"""Lot 6, task 4: the range bar's behaviour in the player (harness, no media)."""

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QVBoxLayout, QWidget  # noqa: E402

from sylc.export_range_copy import CutPoints  # noqa: E402
from sylc.range_bar_mixin import RangeBarMixin  # noqa: E402

pytestmark = pytest.mark.usefixtures('qt_app')

F = 1001 / 24000


class _Slider:
    def __init__(self):
        self.marks = None

    def maximum(self):
        return 600_000

    def set_range_marks(self, a, b):
        self.marks = (a, b)

    def clear_range_marks(self):
        self.marks = None


class _Key:
    def __init__(self, key, shift=False):
        self._k, self._shift = key, shift

    def key(self):
        return self._k

    def modifiers(self):
        return Qt.KeyboardModifier.ShiftModifier if self._shift else Qt.KeyboardModifier.NoModifier


class _Player(RangeBarMixin):
    def __init__(self, kind='packed', hdr=False, swap=False):
        self.overlay_widget = QWidget()
        QVBoxLayout(self.overlay_widget)
        self.controls_overlay = SimpleNamespace(time_slider=_Slider(), layout=self.overlay_widget.layout)
        self.video_3d_info = {'duration': 600.0, 'fps': 24000 / 1001}
        self.is_playing = True
        self.shown = 72.5
        self.calls = []
        self.desc = {'path': 'G:/f.mov', 'kind': kind, 'eye_order': 'left_first'}
        self.hdr, self.swap = hdr, swap
        self._export_job = None
        self.nvenc = (True, 'MVHEVC10 OK')          # None: the GPU check has not answered
        self.nvenc_checks = []

    # what the player gives the bar
    def _current_export_source_desc(self):
        return dict(self.desc)

    def shown_picture_time(self):
        return self.shown

    def toggle_play(self):
        self.is_playing = not self.is_playing
        self.calls.append(('toggle',))

    def pause_show(self, t):
        self.calls.append(('show', round(t, 4)))
        self.shown = t
        return True

    def start_mvhevc_export(self, quality='quality', range_spec=None):
        self.calls.append(('export', quality, range_spec))
        return True

    def _range_source_is_hdr(self, desc):
        return self.hdr

    def _range_eye_swap(self, desc):
        return self.swap

    def _range_load_points(self, path, done):
        done(CutPoints(starts=(0.0, 70.0, 80.0), ends=(75.0, 79.0, 90.0, 600.0), frame_s=F))

    def _range_load_nvenc(self, done):
        self.nvenc_checks.append(done)
        if self.nvenc is not None:
            done(self.nvenc)


def test_opening_puts_in_on_the_picture_shown_and_out_at_the_end():
    p = _Player()
    assert p.open_range_bar()
    assert (p._range.start_s, p._range.end_s) == (72.5, None)
    assert p.controls_overlay.time_slider.marks == (72.5, None)
    assert p._range_row.in_pill.text() == '00:01:12.500' and p._range_row.out_pill.text() == '00:10:00.000'
    assert p._range_row.mode() == 'quality'
    assert p._range_row.mode_buttons['copy'].isHidden()


def test_keys_set_and_move_the_marks_on_the_picture_shown():
    p = _Player()
    p.open_range_bar()
    p.shown = 100.0
    assert p.range_bar_key(_Key(Qt.Key.Key_O))
    assert p._range.end_s == 100.0
    assert p.range_bar_key(_Key(Qt.Key.Key_Right))      # OUT touched last, playing: pause first
    assert ('toggle',) in p.calls and p.calls[-1] == ('show', round(100.0 + F, 4))
    p.range_bar_key(_Key(Qt.Key.Key_Left, shift=True))
    assert p._range.end_s == pytest.approx(99.0 + F)


def test_a_dragged_handle_moves_the_film_and_takes_the_picture_shown():
    p = _Player()
    p.open_range_bar()
    p._range_handle_moved('in', 30.0)
    assert p.calls[-1] == ('show', 30.0) and not p.is_playing
    p._range_handle_released('in', 30.0)
    p.shown = 30.02                                      # the picture the player then shows
    p._range_align_now('in')
    assert p._range.start_s == 30.02


def test_clicking_a_pill_shows_its_picture_and_moves_nothing():
    p = _Player()
    p.open_range_bar()
    p._range_row.in_pill.click()
    assert p.calls[-1] == ('show', 72.5) and p._range.start_s == 72.5


def test_enter_exports_the_range_and_closes_the_bar():
    p = _Player()
    p.open_range_bar()
    p.shown = 100.0
    p.range_bar_key(_Key(Qt.Key.Key_O))
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    kind, quality, spec = p.calls[-1]
    assert kind == 'export' and quality == 'quality'
    assert spec['opts'] == {'quality': 'quality', 'range_start_s': 72.5, 'range_end_s': 100.0}
    assert (spec['mode'], spec['start'], spec['end']) == ('quality', 72.5, 100.0)
    assert p._range is None and p.controls_overlay.time_slider.marks is None


def test_escape_closes_the_bar_and_then_does_nothing_more():
    p = _Player()
    p.open_range_bar()
    assert p.range_bar_key(_Key(Qt.Key.Key_Escape)) is True
    assert p._range is None
    assert p.range_bar_key(_Key(Qt.Key.Key_Escape)) is False     # fullscreen's turn
    assert p.range_bar_key(_Key(Qt.Key.Key_I)) is False          # keys only while open


def test_an_mvhevc_source_opens_on_direct_copy_snapped():
    p = _Player(kind='mvhevc')
    p.open_range_bar()
    assert p._range_row.mode() == 'copy'
    assert p._range.start_s == 70.0                             # back to the start before 72.5


def test_an_hdr_source_offers_hdr_and_sdr_and_opens_on_direct_copy_in_hdr():
    p = _Player(kind='mvhevc', hdr=True)
    p.open_range_bar()
    assert p._range_row.picture() == 'hdr' and p._range_row.mode() == 'copy'
    assert all(b.isEnabled() for b in p._range_row.mode_buttons.values())
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    _kind, _q, spec = p.calls[-1]
    assert spec['opts']['picture'] == 'hdr' and spec['opts']['range_copy'] is True


def test_sdr_greys_direct_copy_and_moves_to_quality():
    p = _Player(kind='mvhevc', hdr=True)
    p.open_range_bar()
    p._range_row.picture_buttons['sdr'].click()
    copy = p._range_row.mode_buttons['copy']
    assert not copy.isEnabled() and copy.toolTip() == 'A copy keeps the picture as it is (HDR)'
    assert p._range_row.mode() == 'quality' and p._range.mode == 'quality'
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    _kind, quality, spec = p.calls[-1]
    assert quality == 'quality' and spec['opts']['picture'] == 'sdr'
    assert 'range_copy' not in spec['opts']


def test_without_nvenc_hdr_re_encoding_is_greyed_with_its_reason():
    p = _Player(kind='mvhevc', hdr=True)
    p.nvenc = (False, 'no NVIDIA adapter')
    p.open_range_bar()
    for mode in ('quality', 'fast'):
        b = p._range_row.mode_buttons[mode]
        assert not b.isEnabled() and 'NVIDIA GPU' in b.toolTip()
    assert p._range_row.mode_buttons['copy'].isEnabled()
    p._range_row.picture_buttons['sdr'].click()
    assert p._range_row.mode_buttons['quality'].isEnabled()


def test_hdr_re_encoding_waits_for_the_gpu_check():
    p = _Player(kind='mvhevc', hdr=True)
    p.nvenc = None
    p.open_range_bar()
    assert 'Checking whether this GPU' in p._range_row.mode_buttons['quality'].toolTip()
    p.nvenc_checks[-1]((True, 'MVHEVC10 OK'))
    assert p._range_row.mode_buttons['quality'].isEnabled()
    p.close_range_bar()
    p.open_range_bar()
    assert len(p.nvenc_checks) == 1                       # asked once


def test_an_sdr_source_shows_no_picture_pair():
    p = _Player(kind='mvhevc')
    p.open_range_bar()
    assert p._range_row.picture() is None
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    assert 'picture' not in p.calls[-1][2]['opts']
    assert not p.nvenc_checks


def test_the_gpu_check_runs_off_the_gui_thread(monkeypatch, qt_app):
    import threading
    import time
    from sylc import nvenc_mvhevc as nv
    on_gui = []

    def probe(timeout_s=20.0):
        on_gui.append(threading.current_thread() is threading.main_thread())
        return (False, 'none here')
    monkeypatch.setattr(nv, 'available', probe)
    p = _Player(kind='mvhevc')
    got = []
    RangeBarMixin._range_load_nvenc(p, got.append)
    deadline = time.monotonic() + 5.0
    while not got and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)
    assert got == [(False, 'none here')] and on_gui == [False]


def test_an_eye_swap_greys_direct_copy():
    p = _Player(kind='mvhevc', swap=True)
    p.open_range_bar()
    assert not p._range_row.mode_buttons['copy'].isEnabled()
    assert p._range_row.mode() == 'quality'


def test_no_bar_while_an_export_runs():
    p = _Player()
    p._export_job = SimpleNamespace(isRunning=lambda: True)
    assert p.open_range_bar() is False and p._range is None


# ---- final review ----------------------------------------------------------
class _SlowPlayer(_Player):
    """The picture asked for arrives later, as on the real native paths."""
    busy = None                 # pause_show_busy(): None, as mpv (cannot tell)

    def pause_show(self, t):
        self.calls.append(('show', round(t, 4)))
        self.asked = t
        return True

    def pause_show_busy(self):
        return self.busy

    def show_3d_notification(self, text, success=True):
        self.calls.append(('note', text))

    def arrive(self, t=None):
        self.shown = self.asked if t is None else t


def test_the_mark_waits_for_the_picture_asked_for():
    p = _SlowPlayer()
    p.open_range_bar()
    p.is_playing = False
    p.shown = 100.0
    p.range_bar_key(_Key(Qt.Key.Key_O))
    p.range_bar_key(_Key(Qt.Key.Key_Right))
    for _ in range(5):
        p._range_poll()                         # still the old picture on screen
    assert p._range.end_s == pytest.approx(100.0 + F)      # not pulled back (review C1)
    p.arrive(100.0 + F + 0.0003)                # the picture, its own stamp
    p._range_poll()
    p._range_poll()                             # stable: taken
    assert p._range.end_s == pytest.approx(100.0 + F + 0.0003)
    assert p._range_row.export_button.isEnabled()


def test_keys_typed_in_the_control_bar_reach_the_range_bar():
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtCore import QEvent
    p = _Player()
    p.open_range_bar()
    p._range_key_filter.eventFilter(p.overlay_widget, QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert p._range is None                      # (review I2)
    assert all(b.focusPolicy() == Qt.FocusPolicy.NoFocus
               for b in [*p._range_row.mode_buttons.values(), p._range_row.in_pill,
                         p._range_row.out_pill, p._range_row.export_button])


class _LoadingPlayer(_Player):
    def _range_load_points(self, path, done):
        self.pending_load = (path, done)


def test_direct_copy_cannot_export_before_its_cut_points_are_read():
    p = _LoadingPlayer(kind='mvhevc')
    p.open_range_bar()
    assert not p._range_row.export_button.isEnabled()       # (review I3)
    assert 'cut points' in p._range_row.export_button.toolTip()
    path, done = p.pending_load
    done(CutPoints(starts=(0.0, 70.0), ends=(75.0, 600.0), frame_s=F))
    assert p._range_row.export_button.isEnabled() and p._range.start_s == 70.0


def test_a_load_for_another_film_is_ignored():
    p = _LoadingPlayer(kind='mvhevc')
    p.open_range_bar()
    _path, done = p.pending_load
    p.close_range_bar()
    p.desc['path'] = 'G:/other.mov'
    p.open_range_bar()
    done(CutPoints(starts=(0.0, 5.0), ends=(6.0,), frame_s=F))  # the first film's points
    assert p._range_points is None and not p._range_row.export_button.isEnabled()


def test_an_open_out_shows_the_last_picture_not_the_end_of_the_file():
    p = _Player()
    p.open_range_bar()
    p._range_row.out_pill.click()
    assert p.calls[-1] == ('show', round(600.0 - F, 4))       # (review I4)


def test_the_bar_stays_open_when_the_export_does_not_start():
    p = _Player()
    p.start_mvhevc_export = lambda quality='quality', range_spec=None: False   # cancelled
    p.open_range_bar()
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    assert p._range is not None                               # (review I5)


def test_no_mode_offered_greys_export_with_the_reason():
    p = _Player(kind='mvhevc', hdr=True, swap=True)
    p.nvenc = (False, 'no NVIDIA adapter')       # HDR kept: no re-encode, and no copy (swap)
    p.open_range_bar()
    assert not p._range_row.export_button.isEnabled()
    assert p._range_row.export_button.toolTip()


@pytest.mark.parametrize(('native', 'cached', 'hdr'), [
    ('smpte2084', None, True), (None, 'arib-std-b67', True), ('bt709', None, False),
])
def test_open_uses_the_loaded_hdr_metadata(monkeypatch, native, cached, hdr):
    from sylc import mvhevc_exporter as me
    p = _Player(kind='mvhevc')
    p.hevc_media_info = SimpleNamespace(color_trc=native)
    p.video_3d_info['hevc_transfer'] = cached
    p._range_source_is_hdr = RangeBarMixin._range_source_is_hdr.__get__(p)
    monkeypatch.setattr(me, 'probe_metadata', lambda *_: pytest.fail('probe on GUI thread'))
    assert p.open_range_bar()
    assert p._range_row.picture() == ('hdr' if hdr else None)     # HDR export lot 1


class _HdrUnknownPlayer(_Player):
    """No HDR verdict in the loaded metadata: the bar asks off the GUI thread."""

    def __init__(self, **kw):
        super().__init__(kind='mvhevc', **kw)
        self.hdr_checks = []
        self._range_source_is_hdr = RangeBarMixin._range_source_is_hdr.__get__(self)

    def _range_load_hdr(self, path, done):
        self.hdr_checks.append((path, done))


def test_an_unknown_hdr_status_greys_quality_until_checked(monkeypatch):
    from sylc import mvhevc_exporter as me
    monkeypatch.setattr(me, 'probe_metadata', lambda *_: pytest.fail('probe on GUI thread'))
    p = _HdrUnknownPlayer(swap=True)            # Direct copy greyed too: nothing to export yet
    assert p.open_range_bar()
    for mode in ('quality', 'fast'):
        assert not p._range_row.mode_buttons[mode].isEnabled()
        assert 'HDR' in p._range_row.mode_buttons[mode].toolTip()
    assert not p._range_row.export_button.isEnabled()
    (path, done), = p.hdr_checks
    assert path == 'G:/f.mov'
    done(False)
    assert p._range_row.mode_buttons['quality'].isEnabled()
    assert p._range_row.mode_buttons['fast'].isEnabled()
    assert p._range_row.export_button.isEnabled()


def test_a_checked_hdr_source_gets_the_picture_pair_and_the_answer_is_kept():
    p = _HdrUnknownPlayer()
    p.nvenc = (False, 'no NVIDIA adapter')
    p.open_range_bar()
    assert p._range_row.mode() == 'copy' and p._range_row.picture() is None
    p.hdr_checks[0][1](True)
    assert p._range_row.picture() == 'hdr'
    assert not p._range_row.mode_buttons['quality'].isEnabled()
    assert 'NVIDIA GPU' in p._range_row.mode_buttons['fast'].toolTip()
    assert p._range_row.export_button.isEnabled()          # Direct copy stays available
    p.close_range_bar()
    p.open_range_bar()
    assert len(p.hdr_checks) == 1                            # asked once per file
    assert p._range_row.picture() == 'hdr'


def test_an_unreadable_hdr_status_says_so_and_is_asked_again_next_time():
    p = _HdrUnknownPlayer()
    p.open_range_bar()
    p.hdr_checks[0][1](None)
    assert not p._range_row.mode_buttons['quality'].isEnabled()
    assert 'Could not tell' in p._range_row.mode_buttons['quality'].toolTip()
    p.close_range_bar()
    p.open_range_bar()
    assert len(p.hdr_checks) == 2


def test_an_hdr_answer_for_a_closed_bar_changes_nothing():
    p = _HdrUnknownPlayer()
    p.open_range_bar()
    _path, first = p.hdr_checks[0]
    p.close_range_bar()
    p.open_range_bar()
    first(False)                                             # the first bar's answer, late
    assert not p._range_row.mode_buttons['quality'].isEnabled()
    p.hdr_checks[1][1](False)
    assert p._range_row.mode_buttons['quality'].isEnabled()


def test_the_hdr_check_reads_the_file_off_the_gui_thread(monkeypatch, qt_app):
    import threading
    import time
    from sylc import mvhevc_exporter as me
    on_gui = []

    def probe(path):
        on_gui.append(threading.current_thread() is threading.main_thread())
        return {'src_transfer': 'smpte2084'}

    monkeypatch.setattr(me, 'probe_metadata', probe)
    p = _Player(kind='mvhevc')
    p._range_hdr_cancel = threading.Event()
    got = []
    RangeBarMixin._range_load_hdr(p, 'G:/f.mov', got.append)
    deadline = time.monotonic() + 5.0
    while not got and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)
    assert got == [True] and on_gui == [False]


def test_pending_index_is_shared_and_close_invalidates_its_result():
    p = _LoadingPlayer(kind='mvhevc')
    loads = []
    p._range_load_points = lambda path, done: loads.append((p._range_index_cancel, done))
    p.open_range_bar()
    for _ in range(3):
        p._range_row.mode_buttons['quality'].click()
        p._range_row.mode_buttons['copy'].click()
    assert len(loads) == 1
    old_cancel, old_done = loads[0]
    p.close_range_bar()
    assert old_cancel.is_set()
    p.open_range_bar()  # same path, different session
    pts = CutPoints((0.0,), (100.0,), F)
    old_done(pts)
    assert not p._range_row.export_button.isEnabled()
    loads[1][1](pts)
    assert p._range_row.export_button.isEnabled()


def test_timeout_restores_both_confirmed_marks_after_drag_crosses_out():
    from sylc.range_bar_mixin import _POLL_LIMIT
    p = _SlowPlayer()
    p.open_range_bar()
    p.shown = 90.0
    p._range_set_here('out')
    p._range_handle_moved('in', 96.25)
    p._range_handle_released('in', 100.0)
    assert p._range.end_s is None
    for _ in range(_POLL_LIMIT):
        p._range_poll()
    assert p._range_row.export_button.isEnabled()
    p._range_export()
    assert p.calls[-1][2]['opts'] == {'quality': 'quality', 'range_start_s': 72.5,
                                      'range_end_s': 90.0}


# ---- HDR export lot 2: a side-by-side / top-bottom HDR source ----
def test_a_packed_hdr_source_opens_on_quality_in_hdr():
    p = _Player(kind='packed', hdr=True)
    p.open_range_bar()
    assert p._range_row.picture() == 'hdr' and p._range_row.mode() == 'quality'
    assert p._range_row.mode_buttons['copy'].isHidden()
    assert p._range_row.picture_buttons['hdr'].isEnabled()
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    _kind, quality, spec = p.calls[-1]
    assert quality == 'quality' and spec['opts']['picture'] == 'hdr'


def test_a_packed_hdr_source_without_nvenc_opens_in_sdr_with_hdr_greyed():
    p = _Player(kind='packed', hdr=True)
    p.nvenc = (False, 'no NVIDIA adapter')
    p.open_range_bar()
    hdr = p._range_row.picture_buttons['hdr']
    assert p._range_row.picture() == 'sdr'
    assert not hdr.isEnabled() and 'NVIDIA GPU' in hdr.toolTip()
    assert p._range_row.mode_buttons['quality'].isEnabled()
    assert p._range_row.mode_buttons['fast'].isEnabled()
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    assert p.calls[-1][2]['opts']['picture'] == 'sdr'


def test_a_packed_hdr_source_waits_for_the_gpu_check_then_falls_to_sdr():
    p = _Player(kind='packed', hdr=True)
    p.nvenc = None
    p.open_range_bar()
    assert p._range_row.picture() == 'hdr'
    assert 'Checking whether this GPU' in p._range_row.mode_buttons['quality'].toolTip()
    assert not p._range_row.export_button.isEnabled()
    p.nvenc_checks[-1]((False, 'no NVIDIA adapter'))
    assert p._range_row.picture() == 'sdr'
    assert not p._range_row.picture_buttons['hdr'].isEnabled()
    assert p._range_row.mode_buttons['quality'].isEnabled()
    assert p._range_row.export_button.isEnabled()


def test_a_packed_source_keeps_sdr_when_the_gpu_conversion_is_off(monkeypatch):
    monkeypatch.setenv('SYLC_EXPORT_SDR_GPU', '0')
    p = _Player(kind='packed', hdr=True)
    p.open_range_bar()
    assert p._range_row.picture() == 'hdr'                        # the pair is shown
    p._range_row.picture_buttons['sdr'].click()
    assert p._range_row.picture() == 'sdr'
    assert p._range_row.mode_buttons['quality'].isEnabled()      # the ffmpeg chain stays
    assert p._range_row.mode_buttons['fast'].isEnabled()


def test_a_2d_to_3d_hdr_source_gets_the_pair_since_lot_3():
    p = _Player(kind='synth3d', hdr=True)
    p.open_range_bar()
    assert p._range_row.picture() == 'hdr' and p._range_row.mode() == 'quality'
    assert p.nvenc_checks
    q = _Player(kind='synth3d', hdr=True)
    q.nvenc = (False, 'no NVIDIA adapter')
    q.open_range_bar()
    assert q._range_row.picture() == 'sdr'
    assert not q._range_row.picture_buttons['hdr'].isEnabled()
    assert q._range_row.mode_buttons['quality'].isEnabled()


@pytest.mark.parametrize(('info', 'native', 'hdr'), [
    ({'hevc_transfer': None, 'video_transfer': 'smpte2084'}, None, True),     # H.264 PQ (review lot 2)
    ({'hevc_transfer': None, 'video_transfer': None}, None, False),           # untagged: SDR, as exported
    ({'hevc_transfer': None}, None, None),                                    # older analysis: ask
    ({'hevc_transfer': 'bt709', 'video_transfer': 'bt709'}, None, False),
    ({}, 'bt709', False),
])
def test_the_hdr_status_of_any_codec_is_read_from_the_analysis(info, native, hdr):
    p = _Player(kind='packed')
    p.video_3d_info.update(info)
    p.hevc_media_info = SimpleNamespace(color_trc=native)
    assert RangeBarMixin._range_source_is_hdr(p, {'path': 'G:/f.mkv'}) is hdr


def test_the_hdr_switch_is_named_as_the_reason(monkeypatch):
    monkeypatch.setenv('SYLC_EXPORT_HDR', '0')
    p = _Player(kind='packed', hdr=True)
    p.nvenc = (False, 're-encoding in HDR is turned off (SYLC_EXPORT_HDR=0)')
    p.open_range_bar()
    tip = p._range_row.picture_buttons['hdr'].toolTip()
    assert 'SYLC_EXPORT_HDR=0' in tip and 'NVIDIA GPU' not in tip
    q = _Player(kind='mvhevc', hdr=True)
    q.nvenc = (False, 're-encoding in HDR is turned off (SYLC_EXPORT_HDR=0)')
    q.open_range_bar()
    assert 'SYLC_EXPORT_HDR=0' in q._range_row.mode_buttons['quality'].toolTip()


# ---- hardening (2026-12-09): Export never greys while a mark waits for its picture
def _exports(p):
    return [c for c in p.calls if c[0] == 'export']


def _notes(p):
    return [c[1] for c in p.calls if c[0] == 'note']


def _out_moved(busy=None):
    p = _SlowPlayer()
    p.busy = busy
    p.open_range_bar()
    p.is_playing = False
    p.shown = 100.0
    p.range_bar_key(_Key(Qt.Key.Key_O))
    p.range_bar_key(_Key(Qt.Key.Key_Right))     # OUT one picture on: on its way
    return p


def test_export_stays_available_while_a_mark_waits_for_its_picture():
    p = _out_moved()
    assert p._range_pending is not None
    assert p._range_row.export_button.isEnabled()


def test_export_asked_during_the_wait_starts_once_the_picture_is_there():
    p = _out_moved()
    assert p.range_bar_key(_Key(Qt.Key.Key_Return))
    assert not _exports(p)                      # not on a picture nobody saw
    assert 'as soon as' in p._range_row.export_button.toolTip()
    p.arrive(100.0 + F + 0.0003)
    p._range_poll()
    p._range_poll()
    (export,) = _exports(p)
    assert export[2]['opts']['range_end_s'] == pytest.approx(100.0 + F + 0.0003)
    assert p._range is None                     # the export started, the bar closed


def test_a_gesture_after_export_was_asked_cancels_it():
    p = _out_moved()
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    p.range_bar_key(_Key(Qt.Key.Key_Right))     # still editing
    p.arrive()
    p._range_poll()
    p._range_poll()
    assert not _exports(p) and p._range is not None
    assert p._range_row.export_button.isEnabled()
    assert p._range_row.export_button.toolTip() == ''


def test_a_failed_wait_drops_the_export_asked_for_and_says_so():
    from sylc.range_bar_mixin import _POLL_LIMIT
    p = _out_moved()
    p.range_bar_key(_Key(Qt.Key.Key_Return))
    for _ in range(_POLL_LIMIT):
        p._range_poll()                         # the picture never comes
    assert not _exports(p)
    assert p._range.end_s == pytest.approx(100.0)          # marks restored
    assert any('nothing was exported' in n for n in _notes(p))
    assert p._range_row.export_button.isEnabled()


def test_the_mark_takes_the_picture_the_player_landed_on():
    # the end of a disc: the stream stops a few pictures before the duration
    # announced; the player lands on its last picture and says it is done
    p = _SlowPlayer()
    p.busy = True
    p.open_range_bar()
    p.is_playing = False
    p._range_handle_moved('out', 600.0)
    assert p.calls[-1] == ('show', round(600.0 - F, 4))
    p.arrive(600.0 - 3 * F)
    p._range_poll()
    p._range_poll()
    assert p._range_pending is not None         # still on its way: not taken
    p.busy = False
    p._range_poll()
    p._range_poll()
    assert p._range_pending is None
    assert p._range.end_s == pytest.approx(600.0 - 3 * F)  # the picture shown


def test_landing_on_the_picture_already_shown_is_a_landing_too():
    p = _SlowPlayer()
    p.busy = True
    p.open_range_bar()
    p.is_playing = False
    p.shown = 600.0 - 3 * F                     # the last picture is on screen
    p._range_handle_moved('out', 600.0)
    p._range_poll()
    p.busy = False                              # done: nothing else to show
    p._range_poll()
    p._range_poll()
    assert p._range.end_s == pytest.approx(600.0 - 3 * F)


def test_with_no_picture_at_all_the_wait_gives_up_quickly():
    from sylc.range_bar_mixin import _GIVE_UP_POLLS, _POLL_LIMIT
    assert _GIVE_UP_POLLS * 60 <= 1500
    p = _out_moved(busy=False)
    p.shown = None                              # nothing on screen any more
    for _ in range(_GIVE_UP_POLLS):
        p._range_poll()
    assert p._range_pending is None and _GIVE_UP_POLLS < _POLL_LIMIT
    assert p._range.end_s == pytest.approx(100.0)
    assert _notes(p)


def test_moving_the_other_mark_keeps_the_move_of_the_first():
    p = _SlowPlayer()
    p.open_range_bar()
    p.is_playing = False
    p.shown = 100.0
    p._range_set_here('out')                    # OUT 100, taken at once
    p._range_handle_moved('in', 50.0)           # IN: its picture is on its way
    p._range_handle_moved('out', 200.0)         # OUT before IN's picture came
    assert p._range.start_s == pytest.approx(50.0)          # not thrown back
    assert p._range.end_s == pytest.approx(200.0)
    assert p.calls[-1] == ('show', 50.0)        # OUT waits for IN's picture
    p.arrive(50.0 + 0.0002)
    p._range_poll()
    p._range_poll()
    assert p._range.start_s == pytest.approx(50.0002)
    assert p.calls[-1] == ('show', 200.0)       # then OUT's picture is asked
    p.arrive(200.0 - 0.0002)
    p._range_poll()
    p._range_poll()
    assert p._range.end_s == pytest.approx(199.9998)
    assert p._range_pending is None


def test_a_failed_second_mark_keeps_the_first_mark_s_picture():
    from sylc.range_bar_mixin import _POLL_LIMIT
    p = _SlowPlayer()
    p.open_range_bar()
    p.is_playing = False
    p.shown = 100.0
    p._range_set_here('out')
    p._range_handle_moved('in', 50.0)
    p._range_handle_moved('out', 200.0)
    p.arrive(50.0)
    p._range_poll()
    p._range_poll()                             # IN taken, OUT asked
    for _ in range(_POLL_LIMIT):
        p._range_poll()                         # OUT's picture never comes
    assert p._range.start_s == pytest.approx(50.0)          # kept
    assert p._range.end_s == pytest.approx(100.0)           # OUT restored


def test_a_key_on_the_other_mark_keeps_the_picture_on_its_way():
    p = _SlowPlayer()
    p.open_range_bar()
    p.is_playing = False
    p.shown = 100.0
    p._range_handle_moved('in', 50.0)           # on its way
    p.range_bar_key(_Key(Qt.Key.Key_O))         # OUT on the picture on screen
    assert p._range.start_s == pytest.approx(50.0)
    assert p._range.end_s == pytest.approx(100.0)
    p.arrive(50.0001)
    p._range_poll()
    p._range_poll()
    assert p._range.start_s == pytest.approx(50.0001)
    assert p._range.end_s == pytest.approx(100.0)


def test_a_mode_change_keeps_the_picture_on_its_way():
    p = _SlowPlayer()
    p.open_range_bar()
    p.is_playing = False
    p._range_handle_moved('in', 50.0)
    p._range_row.mode_buttons['fast'].click()
    assert p._range.start_s == pytest.approx(50.0)
    assert p._range_pending is not None
    p.arrive(50.0001)
    p._range_poll()
    p._range_poll()
    assert p._range.start_s == pytest.approx(50.0001)


def test_without_the_exact_pause_the_mark_keeps_the_time_asked():
    p = _SlowPlayer()
    p.pause_show = lambda t: (p.calls.append(('show', round(t, 4))), False)[1]
    p.open_range_bar()
    p.is_playing = False
    p._range_handle_moved('in', 50.0)
    assert p._range_pending is None and p._range.start_s == pytest.approx(50.0)


def test_a_pill_clicked_during_a_wait_shows_its_picture_after_it():
    p = _SlowPlayer()
    p.open_range_bar()
    p.is_playing = False
    p.shown = 100.0
    p._range_set_here('out')
    p._range_handle_moved('in', 50.0)           # on its way
    p._range_row.out_pill.click()               # used to throw IN back
    assert p._range.start_s == pytest.approx(50.0) and p._range_pending is not None
    assert p.calls[-1] == ('show', 50.0)
    p.arrive(50.0)
    p._range_poll()
    p._range_poll()
    assert p._range.start_s == pytest.approx(50.0)
    assert p.calls[-1] == ('show', 100.0)       # then OUT's picture
