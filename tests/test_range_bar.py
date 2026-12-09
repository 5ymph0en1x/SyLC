# -*- coding: utf-8 -*-
"""Lot 6, task 2: the range row of the control bar (offscreen Qt)."""

import os

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from sylc.range_bar import RangeRow  # noqa: E402

pytestmark = pytest.mark.usefixtures('qt_app')


@pytest.fixture
def row():
    r = RangeRow()
    got = []
    for name in ('in_clicked', 'out_clicked', 'export_clicked', 'close_clicked'):
        getattr(r, name).connect(lambda n=name: got.append(n))
    r.mode_changed.connect(lambda m: got.append(('mode', m)))
    r.picture_changed.connect(lambda p: got.append(('picture', p)))
    r.got = got
    return r


def test_the_marks_show_their_role_and_milliseconds(row):
    row.set_marks(4324.042, 4530.083)
    assert row.in_pill.text() == '01:12:04.042' and row.out_pill.text() == '01:15:30.083'
    assert row.in_pill.accessibleName() == 'IN 01:12:04.042'
    assert row.out_pill.toolTip() == 'Go to OUT · 01:15:30.083'
    assert row.span_label.text() == '3 min 26 s'
    row.set_marks(59.9998, 3600)
    assert row.in_pill.text() == '00:01:00.000'


def test_the_picture_pair_shows_only_when_offered(row):
    assert row.picture_buttons['hdr'].isHidden() and row.picture_buttons['sdr'].isHidden()
    assert row.picture() is None
    row.set_pictures(True, 'hdr', {'sdr': 'why not'})
    assert not row.picture_buttons['hdr'].isHidden() and row.picture() == 'hdr'
    assert not row.picture_buttons['sdr'].isEnabled()
    assert row.picture_buttons['sdr'].toolTip() == 'why not'
    row.set_pictures(True, 'hdr', {})
    row.picture_buttons['sdr'].click()
    assert row.got[-1] == ('picture', 'sdr') and row.picture() == 'sdr'
    row.set_pictures(False, 'hdr', {})
    assert row.picture_buttons['hdr'].isHidden() and row.picture() is None


def test_the_progress_window_names_the_encoder_and_the_copy_it_gave_up():
    from sylc.mvhevc_export_dialog import MVHEVCExportDialog
    d = MVHEVCExportDialog(None, 'C:/Exports/o.mov')
    d.on_progress({'step': 'encoding', 'mode': 'reencode', 'encoder': 'NVENC',
                   'frames_done': 1, 'total_frames': 10, 'fps': 5.0, 'eta_s': 2})
    assert d.status.text() == 'Encoding with NVENC…'
    assert d.subtitle.text() == 'Re-encoding with NVENC…'
    d.on_progress({'step': 'fallback', 'mode': 'reencode', 'scope': 'film', 'reason': 'x'})
    assert d.status.text() == 'The copy could not be made: re-encoding the film…'
    d.on_progress({'step': 'fallback', 'mode': 'reencode', 'reason': 'x'})
    assert 're-encoding the same range' in d.status.text()


def test_the_export_menu_offers_hdr_or_sdr_for_an_hdr_source_only():
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    ov = PremiumControlsOverlay()
    assert ov.export_picture() is None and not ov.export_hdr_action.isVisible()
    ov.set_export_pictures(True)
    assert ov.export_hdr_action.isVisible() and ov.export_sdr_action.isVisible()
    assert ov.export_picture() == 'hdr'
    ov.export_sdr_action.setChecked(True)
    assert ov.export_picture() == 'sdr' and not ov.export_hdr_action.isChecked()
    ov.set_export_pictures(False)
    assert ov.export_picture() is None


def test_the_duration_caption_is_in_sentence_case(row):
    from PySide6.QtWidgets import QLabel
    texts = [label.text() for label in row.findChildren(QLabel)]
    assert 'Duration' in texts and 'DURATION' not in texts


def test_caption_clicks_target_the_button_in_the_stereo_hud(row):
    from PySide6.QtWidgets import QLabel
    row.show()
    for button in (row.in_pill, row.out_pill):
        caption = button.findChild(QLabel)
        point = caption.mapTo(row, caption.rect().center())
        assert row.childAt(point) is button


def test_range_actions_wrap_and_unwrap_at_the_available_width(row):
    from PySide6.QtWidgets import QBoxLayout
    row.set_modes(['copy', 'quality', 'fast'], 'copy')
    row.set_marks(0, 9701)
    wide = row.sizeHint()
    row.fit_width(wide.width() - 1)
    assert row.layout().direction() == QBoxLayout.Direction.TopToBottom
    assert row.sizeHint().height() > wide.height()
    row.fit_width(wide.width())
    assert row.layout().direction() == QBoxLayout.Direction.LeftToRight


def test_clicking_a_pill_or_a_button_says_so(row):
    row.in_pill.click()
    row.out_pill.click()
    row.export_button.click()
    row.close_button.click()
    assert row.got == ['in_clicked', 'out_clicked', 'export_clicked', 'close_clicked']


def test_the_modes_of_an_mvhevc_source_start_on_direct_copy(row):
    row.set_modes(['copy', 'quality', 'fast'], current='copy')
    assert [b.text() for b in row.mode_buttons.values() if b.isVisible() or True] == \
        ['Direct copy', 'Quality', 'Fast']
    assert row.mode() == 'copy'
    row.mode_buttons['fast'].click()
    assert row.mode() == 'fast' and ('mode', 'fast') in row.got


def test_other_sources_offer_quality_and_fast_only(row):
    row.set_modes(['quality', 'fast'], current='quality')
    assert row.mode_buttons['copy'].isHidden()
    assert row.mode() == 'quality'


def test_a_mode_not_offered_is_greyed_with_the_reason(row):
    row.set_modes(['copy', 'quality', 'fast'], current='copy',
                  disabled={'quality': 'An HDR source would come back in 8-bit SDR',
                            'fast': 'An HDR source would come back in 8-bit SDR'})
    assert not row.mode_buttons['quality'].isEnabled()
    assert row.mode_buttons['quality'].toolTip() == 'An HDR source would come back in 8-bit SDR'
    assert row.mode_buttons['copy'].isEnabled()


# ---- task 3: the handles on the timeline ------------------------------------
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402

from sylc.premium_controls_overlay import PremiumTimelineSlider  # noqa: E402


def _mouse(kind, x, y):
    t = {'press': QMouseEvent.Type.MouseButtonPress, 'move': QMouseEvent.Type.MouseMove,
         'release': QMouseEvent.Type.MouseButtonRelease}[kind]
    return QMouseEvent(t, QPointF(x, y), QPointF(x, y), Qt.MouseButton.LeftButton,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)


@pytest.fixture
def slider():
    s = PremiumTimelineSlider(Qt.Orientation.Horizontal)
    s.resize(1032, 30)                    # usable 1000 px for 100 s: 10 px a second
    s.setMaximum(100_000)
    s.got = []
    s.range_handle_moved.connect(lambda w, t: s.got.append(('move', w, round(t, 1))))
    s.range_handle_released.connect(lambda w, t: s.got.append(('release', w, round(t, 1))))
    s.sliderPressed.connect(lambda: s.got.append('seek'))
    return s


def test_a_handle_is_grabbed_above_the_track_and_dragged(slider):
    slider.set_range_marks(20.0, 60.0)
    slider.mousePressEvent(_mouse('press', 16 + 200, 4))        # over the IN handle, above the track
    slider.mouseMoveEvent(_mouse('move', 16 + 250, 4))
    slider.mouseReleaseEvent(_mouse('release', 16 + 250, 4))
    assert slider.got == [('move', 'in', 20.0), ('move', 'in', 25.0), ('release', 'in', 25.0)]
    assert not slider.isSliderDown()


def test_a_click_on_the_track_still_moves_the_playback(slider):
    slider.set_range_marks(20.0, 60.0)
    slider.mousePressEvent(_mouse('press', 16 + 200, 15))       # on the track itself
    assert slider.got == ['seek']


def test_both_handles_of_a_subpixel_range_can_be_dragged_without_jumping(slider):
    slider.setMaximum(10_000_000)  # 10 s per pixel
    slider.set_range_marks(1000, 1001)
    for which, side, stamp in [('in', -1, 1000), ('out', 1, 1001)]:
        x = slider._s_to_x(stamp) + side * 8
        slider.mousePressEvent(_mouse('press', x, 4))
        slider.mouseMoveEvent(_mouse('move', x + 5, 4))
        slider.mouseReleaseEvent(_mouse('release', x + 5, 4))
        assert slider.got[-3:] == [('move', which, stamp), ('move', which, stamp + 50),
                                   ('release', which, stamp + 50)]


def test_without_marks_nothing_changes(slider):
    slider.mousePressEvent(_mouse('press', 16 + 200, 4))
    assert slider.got == ['seek']


def test_the_marks_are_drawn(slider):
    slider.set_range_marks(20.0, None)                            # OUT at the end of the film
    slider.grab()                                                  # paint without error
    slider.clear_range_marks()
    assert slider.range_marks() is None


# ---- task 5: the wiring on the real pieces -----------------------------------
def test_the_menu_has_export_a_range_under_fast():
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    o = PremiumControlsOverlay()
    names = [a.text() for a in o.export_mvhevc_menu.actions()]
    assert names.index('Export a range…') == names.index('Fast (medium, CRF 23)') + 1
    got = []
    o.export_range_requested.connect(lambda: got.append(1))
    o.export_range_action.trigger()
    assert got == [1]


def test_the_progress_window_says_what_and_how_for_a_range(tmp_path):
    from sylc.mvhevc_export_dialog import MVHEVCExportDialog
    d = MVHEVCExportDialog(None, str(tmp_path / 'a_MVHEVC_00h01m00s-00h02m00s.mov'))
    d.set_range_label('Direct copy · 1 min 0 s (00:01:00 → 00:02:00)')
    d.on_progress({'step': 'copy', 'mode': 'range-copy'})
    assert d.subtitle.text() == 'Direct copy · 1 min 0 s (00:01:00 → 00:02:00)'
    d.on_progress({'step': 'fallback', 'mode': 'reencode', 'reason': 'x'})
    assert d.subtitle.text().startswith('Direct copy')
    assert 're-encoding the same range' in d.status.text()


@pytest.mark.parametrize('outcome', ['success', 'video_only', 'error', 'cancelled'])
def test_close_button_fits_when_the_export_result_wraps(qt_app, outcome):
    from PySide6.QtWidgets import QLabel, QStyle, QStyleOptionButton
    from sylc.mvhevc_export_dialog import MVHEVCExportDialog

    path = 'C:/Exports/Restored stereoscopic films/An evening at the cinema MVHEVC 00h09m34s-00h10m58s.mov'
    dialog = MVHEVCExportDialog(None, path)
    selected_range = 'Fast · 1 min 24 s (00:09:34 → 00:10:58)'
    dialog.set_range_label(selected_range)
    dialog.show()
    qt_app.processEvents()
    width = dialog.width()
    if outcome == 'error':
        dialog.set_failed('The encoder failed while creating the destination file.\n' * 3)
    elif outcome == 'cancelled':
        dialog.set_failed('annule')
    else:
        dialog.on_progress({'step': 'done', 'audio_status': 'failed' if outcome == 'video_only' else 'copy'})
        dialog.set_finished(path)
    qt_app.processEvents()

    visible_text = [label.text() for label in dialog.findChildren(QLabel) if label.isVisible()]
    assert selected_range in visible_text
    assert sum(text.count(path) for text in visible_text) == 1
    if outcome == 'video_only':
        assert any('video-only' in text for text in visible_text)
    elif outcome == 'error':
        assert any('The encoder failed' in text for text in visible_text)
    elif outcome == 'cancelled':
        assert 'Temporary files removed.' in visible_text

    button = dialog.close_btn
    option = QStyleOptionButton()
    button.initStyleOption(option)
    content = button.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, button)
    assert dialog.width() == width
    assert dialog.rect().contains(button.geometry()) and button.isVisible()
    assert content.height() >= button.fontMetrics().height()
    assert content.width() >= button.fontMetrics().horizontalAdvance(button.text())
    button.click()
    assert dialog.result() == dialog.DialogCode.Accepted and not dialog.isVisible()


def test_whole_export_shows_only_the_reported_output_path(qt_app):
    from PySide6.QtWidgets import QLabel
    from sylc.mvhevc_export_dialog import MVHEVCExportDialog

    dialog = MVHEVCExportDialog(None, 'C:/Exports/requested.mov')
    dialog.show()
    dialog.set_finished('C:/Exports/final.mov')
    qt_app.processEvents()
    visible = [label.text() for label in dialog.findChildren(QLabel) if label.isVisible()]
    assert sum(text.count('C:/Exports/final.mov') for text in visible) == 1
    assert all('requested.mov' not in text for text in visible)
    assert not dialog.subtitle.isVisible()


def test_the_3d_output_window_gives_its_keys_to_the_range_bar():
    from sylc.framepacking_window_d3d11 import _BorderlessOutputWindow
    seen = []

    class _Window:                       # stands for an output window (same class attribute)
        key_hook = staticmethod(lambda e: seen.append('hook') or True)

    class _E:
        def accept(self):
            seen.append('accepted')
    _BorderlessOutputWindow.keyPressEvent(_Window(), _E())
    assert seen == ['hook', 'accepted']
    assert _BorderlessOutputWindow.key_hook is None      # nothing set until a player installs it


def test_keep_hdr_greys_with_its_reason_and_comes_back():
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    ov = PremiumControlsOverlay()
    ov.set_export_pictures(True, 'Keeping HDR when re-encoding needs an NVIDIA GPU')
    assert not ov.export_hdr_action.isEnabled()
    assert ov.export_hdr_action.toolTip().startswith('Keeping HDR when re-encoding needs')
    assert ov.export_picture() == 'sdr'
    ov.set_export_pictures(True)
    assert ov.export_hdr_action.isEnabled() and ov.export_picture() == 'hdr'
    ov.export_sdr_action.setChecked(True)                    # the user's own choice stays
    ov.set_export_pictures(True)
    assert ov.export_picture() == 'sdr'


def test_quality_and_fast_wait_while_hdr_waits_for_the_gpu():
    # review lot 2: the menu keeps HDR chosen and waits, as the range bar does
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    ov = PremiumControlsOverlay()
    ov.set_export_pictures(True, None, 'Checking whether this GPU can re-encode in HDR…')
    assert ov.export_picture() == 'hdr' and ov.export_hdr_action.isEnabled()
    for action in (ov.export_quality_action, ov.export_fast_action):
        assert not action.isEnabled() and action.toolTip().startswith('Checking whether')
    ov.export_sdr_action.trigger()
    assert ov.export_quality_action.isEnabled() and ov.export_fast_action.isEnabled()
    ov.export_hdr_action.trigger()
    assert not ov.export_quality_action.isEnabled()
    ov.set_export_pictures(True)
    assert ov.export_quality_action.isEnabled() and ov.export_picture() == 'hdr'
    assert not ov.export_quality_action.toolTip().startswith('Checking')
