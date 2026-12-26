"""Public hover behaviour of the shared timeline and the per-eye HUD."""
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from sylc.premium_controls_overlay import PremiumTimelineSlider
from sylc.stereo_hud import StereoHudController


def move(widget, x=266, y=15):
    p = QPointF(x, y)
    event = QMouseEvent(QEvent.Type.MouseMove, p, p, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    QApplication.sendEvent(widget, event)


def image():
    img = QImage(320, 180, QImage.Format_RGB888)
    img.fill(Qt.white)
    return img


@pytest.fixture
def timeline(qt_app):
    # A Qt.Tool owned by the main window, also used to paint the output texture.
    host = QWidget()
    overlay = QWidget(host, Qt.Tool)
    output = QWidget()
    for w in (host, overlay, output):
        w.setAttribute(Qt.WA_DontShowOnScreen)
        w.resize(1100, 500)
    overlay.resize(1080, 120)
    slider = overlay.time_slider = PremiumTimelineSlider(parent=overlay)
    slider.setGeometry(20, 12, 1032, 30)
    slider.set_video_file('movie', 100)
    slider._preview_widget.setAttribute(Qt.WA_DontShowOnScreen)
    requests = []
    slider.set_thumbnail_provider(SimpleNamespace(request=requests.append))
    host.current_stereo_mode = 'mvc'
    host.has_media = host.is_3d_enabled = True
    host.framepacking_window = output
    host._display_widgets = lambda: [output]
    output.clear_hud = lambda: None
    output.set_hud = lambda rgba, *args, **kw: captures.append((rgba.shape, kw['preview']))
    captures = []
    for w in (host, overlay, output):
        w.show()
    qt_app.processEvents()
    hud = StereoHudController(host, overlay)
    hud._timer.stop()
    # Keep all test windows off the physical desktop. The normal remap
    # schedules a native hide/show after a change of display layout.
    hud._remap_native_overlay = lambda: None
    hud.set_desired_visible(True)
    qt_app.processEvents()

    def uv(x, y):
        if x < 0:
            return None
        rx, ry, rw, rh = hud._target_rects[id(output)]
        cw, ch = hud._canvas_size
        return rx + (x+20) / cw * rw, ry + (y+12+hud._bar_offset) / ch * rh
    output.stereo_hud_video_uv = uv
    try:
        yield host, slider, output, hud, requests, captures
    finally:
        hud.shutdown()
        del output.stereo_hud_video_uv
        output.close()
        host.close()


def test_framepack_hover_never_opens_a_third_window(timeline):
    host, slider, output, hud, requests, captures = timeline
    frame = image()
    frame.hdr_preview = object()
    slider._on_service_thumbnail(25, 24.7, frame)
    host.showMinimized()
    assert host.isMinimized()
    move(output)
    assert slider._preview_timer.isActive()
    hud._capture_and_push()
    assert captures[-1][1] is None and captures[-1][0][0] == 120
    QTest.qWait(slider.PREVIEW_DELAY_MS + 40)
    hud._capture_and_push()
    assert captures[-1][1][2] is frame.hdr_preview
    assert not slider._preview_widget.isVisible()
    assert slider._preview_widget._hdr_window is None
    assert slider.snap_to_vignette(25) == 24.7
    assert not requests
    # Moving a single pixel clears the preview, even at the same cache key.
    move(output, 267)
    hud._capture_and_push()
    assert captures[-1][1] is None
    assert slider._preview_timer.isActive()
    QApplication.sendEvent(output, QEvent(QEvent.Type.Leave))
    assert not slider._preview_timer.isActive()
    assert slider._hover_pos == -1


def test_native_hover_and_hud_are_exclusive_even_when_restored(timeline):
    host, slider, output, hud, requests, captures = timeline
    tip = slider._preview_widget
    slider._on_service_thumbnail(25, 24.7, image())
    move(slider)
    QTest.qWait(slider.PREVIEW_DELAY_MS + 40)
    hud._capture_and_push()
    assert tip.isVisible() and captures[-1][1] is None
    host.showMinimized()
    assert not tip.isVisible()
    host.showNormal()
    move(slider)
    host.showMinimized()
    assert not slider._preview_timer.isActive()
    host.showNormal()
    move(output)
    QTest.qWait(slider.PREVIEW_DELAY_MS + 40)
    hud._capture_and_push()
    assert captures[-1][0][0] > 120 and not tip.isVisible()
    move(slider)
    QApplication.sendEvent(output, QEvent(QEvent.Type.Leave))
    assert slider._preview_timer.isActive()
    assert slider.hud_thumbnail is None
    QTest.qWait(slider.PREVIEW_DELAY_MS + 40)
    assert tip.isVisible() and not requests


def test_only_a_stationary_pointer_requests_a_thumbnail(timeline):
    host, slider, output, hud, requests, captures = timeline
    assert slider._preview_timer.interval() == 100
    assert slider._preview_timer.timerType() == Qt.PreciseTimer
    for x in range(30, 240):
        move(slider, x)
    QTest.qWait(50)
    move(slider, 239, 16)
    QTest.qWait(60)
    assert not requests and not slider._preview_widget.isVisible()
    # A repeated position must not postpone the request.
    timer_id = slider._preview_timer.timerId()
    move(slider, 239, 16)
    assert slider._preview_timer.timerId() == timer_id
    QTest.qWait(80)
    assert requests == pytest.approx([22.3])
    assert not slider._preview_widget.isVisible()
    move(slider, 240)
    slider._on_service_thumbnail(22.3, 21.7, image())
    assert not slider._preview_widget.isVisible()
    QTest.qWait(slider.PREVIEW_DELAY_MS + 40)
    assert slider._preview_widget.isVisible()
    assert len(requests) == 1
    move(slider, 300)
    assert not slider._preview_widget.isVisible()
    QApplication.sendEvent(slider, QEvent(QEvent.Type.Leave))
    slider._on_service_thumbnail(28.4, 27, image())
    assert not slider._preview_widget.isVisible() and not slider._preview_timer.isActive()


@pytest.mark.parametrize('stop', ['off_bar', 'outside', 'hide', 'switch', 'disable', 'busy', 'no_thumbs'])
def test_pending_hud_hover_is_cancelled(timeline, stop):
    host, slider, output, hud, requests, captures = timeline
    move(output)
    assert slider._preview_timer.isActive()
    if stop == 'off_bar':
        move(output, 250, 300)
    elif stop == 'outside':
        move(output, -1, 25)
    elif stop == 'hide':
        hud.set_desired_visible(False)
    elif stop == 'switch':
        slider.set_video_file('next', 200)
    elif stop == 'disable':
        slider.setEnabled(False)
    elif stop == 'busy':
        slider.set_busy(True)
    else:
        slider.set_thumbnails_allowed(False)
    assert not slider._preview_timer.isActive()
    assert not slider.hud_thumbnail and not slider._preview_widget.isVisible()
    assert not requests


def test_legacy_extractor_waits_for_the_same_timer(timeline, monkeypatch):
    host, slider, output, hud, requests, captures = timeline
    slider.set_thumbnail_provider(None)
    monkeypatch.setattr(slider, '_do_extraction', lambda: requests.append(slider._hover_time))
    move(slider)
    QTest.qWait(50)
    assert not requests
    QTest.qWait(90)
    assert requests == [25]
