"""Timeline previews use the film transfer on a private display and in both eyes."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt

from sylc import export_sdr as color
from sylc.thumbnail_service import ThumbnailService, planes_to_qimage_320


def raster(code, width=320, height=180, dtype=np.uint16):
    y = np.full((height, width), code, dtype)
    uv = np.full((height // 2, width // 2), 512 if dtype == np.uint16 else 128, dtype)
    return y, uv, uv.copy()


def info(trc='smpte2084', matrix='bt2020nc'):
    return SimpleNamespace(color_trc=trc, color_space=matrix)


def rgb(image):
    return np.frombuffer(image.constBits(), np.uint8).reshape(180, 320, 3)


@pytest.mark.parametrize('trc,sel', [('smpte2084', 1), ('arib-std-b67', 3)])
def test_hdr_survives_and_qt_gets_the_sdr_curve(trc, sel):
    planes = raster(509)
    planes[1].fill(460)
    image = planes_to_qimage_320(*planes, info=info(trc, None), peak_nits=1600)
    preview = image.hdr_preview
    assert (preview.matrix, preview.transfer) == (2, sel)
    assert preview.peak == (1600 if sel == 1 else 1000)
    expected = color.reference_rgb8(*planes, transfer='pq' if sel == 1 else 'hlg',
                                    peak_nits=preview.peak)
    np.testing.assert_array_equal(rgb(image), expected)
    planes[0].fill(0)
    assert preview.planes[0][0, 0] == 509
    assert all(not p.flags.writeable and p.flags.c_contiguous for p in preview.planes)


@pytest.mark.parametrize('layout', ['sbs', 'tab'])
def test_half_packed_preview_only_uses_the_first_eye(layout):
    y, u, v = raster(501, 640, 360)
    if layout == 'sbs':
        y[:, 320:] = 870
    else:
        y[180:] = 870
    image = planes_to_qimage_320(y, u, v, layout, True, info=info())
    assert image.hdr_preview.planes[0].shape == (180, 320)
    assert np.all(image.hdr_preview.planes[0] == 501)


def test_8_bit_hdr_and_scope_bars_are_legal_ten_bit_codes():
    image = planes_to_qimage_320(*raster(110, 640, 256, np.uint8), info=info())
    y, u, v = image.hdr_preview.planes
    assert (y[0, 80], y[90, 80], y[-1, 80]) == (64, 440, 64)
    assert np.all(u == 512) and np.all(v == 512)
    assert not rgb(image)[0].any()


def test_sdr_and_hlg_override_do_not_start_an_hdr_surface(monkeypatch):
    monkeypatch.setenv('SYLC_HLG_RENDER', '0')
    legacy = planes_to_qimage_320(*raster(120, dtype=np.uint8))
    for trc in ['bt709', None, 'arib-std-b67']:
        image = planes_to_qimage_320(*raster(483), info=info(trc))
        assert image == legacy and not hasattr(image, 'hdr_preview')


def test_worker_retains_hdr_across_qt_signal_cache_and_snap(qt_app):
    from sylc.premium_controls_overlay import PremiumTimelineSlider
    service = ThumbnailService()
    slider = PremiumTimelineSlider()
    slider.set_thumbnail_provider(service)
    slider.set_video_file('example', 100)
    slider._hover_pos, slider._hover_time = 42, 25
    slider._preview_target = 'hud'  # settled hover
    service.configure('example', 100, 'avcodec', color_trc='smpte2084')
    service.set_hdr_peak(1400)
    service._hevc_source = SimpleNamespace(
        info=info(None, None), seek=lambda ms: True, close=lambda: None,
        read_frame=lambda: (raster(509), 24700))
    service.thumbnailReady.connect(slider._on_service_thumbnail, Qt.QueuedConnection)
    service.start()
    try:
        service.arm()
        slider._preview_after_dwell()
        deadline = time.monotonic() + 3
        while 25 not in slider._preview_cache and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(.005)
        pixmap, exact, target = slider._preview_cache[25]
        assert exact and target == pytest.approx(24.71)
        assert slider._displayed_exact == (25, target)
        assert slider._nearest_cached(26).hdr_preview.peak == 1400
        assert pixmap.hdr_preview.planes[0][0, 0] == 509
        slider.set_video_file('next', 10)
        assert not slider._preview_cache and slider._preview_widget._pixmap is None
    finally:
        service.shutdown()
        slider.deleteLater()


def test_switch_during_extraction_discards_old_film(qt_app):
    service = ThumbnailService()
    started, resume = threading.Event(), threading.Event()
    received = []

    def extract(t):
        if t == 5:
            started.set()
            resume.wait(3)
        return planes_to_qimage_320(*raster(502), info=info()), t

    service._extract = extract
    service.thumbnailReady.connect(lambda t, *_: received.append(t), Qt.DirectConnection)
    service.configure('old', 100, 'avcodec')
    service.start()
    try:
        service.arm()
        service.request(5)
        assert started.wait(3)
        service.configure('new', 100, 'avcodec')
        service.arm()
        service.request(10)
        resume.set()
        deadline = time.monotonic() + 3
        while not received and time.monotonic() < deadline:
            time.sleep(.005)
        assert received == [10]
    finally:
        resume.set()
        service.shutdown()


@pytest.mark.parametrize('trc', ['smpte2084', 'arib-std-b67'])
def test_hdr_hud_uses_video_light_and_restores_controls(trc):
    import ctypes
    from ctypes import wintypes
    native = pytest.importorskip('mvc_demuxer_cpp')
    # Qt's offscreen platform returns synthetic IDs. DXGI needs a real HWND.
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    renderer = native.NativeRenderer()
    hwnd = user32.CreateWindowExW(0, 'STATIC', 'thumbnail-hdr-test', 0, 0, 0, 640, 360,
                                  None, None, None, None)
    assert hwnd, ctypes.get_last_error()
    try:
        assert renderer.initialize(hwnd, 640, 360, False), renderer.last_error()
        frame = planes_to_qimage_320(*raster(721), info=info(trc)).hdr_preview
        renderer.set_color_params(2, frame.transfer)
        renderer.set_tone_params(1000, color.GRAPHICS_WHITE)
        renderer.set_hdr_params(800, 2.5)
        renderer.set_uniforms(0, 0, sdr_white_level=3.5)
        # Film in P010, preview in yuv420p10le. Their storage scales differ.
        movie = tuple(p << 6 for p in raster(721, 640, 360))
        assert renderer.set_yuv_frame16(*movie, None, None, None, 65535 / (1023 * 64))
        reference = renderer.render_readback_scrgb()[180, 320, :3]
        assert np.min(reference) > 3.5
        hud = np.full((360, 640, 4), 255, np.uint8)
        renderer.set_hud_state(True, 0, 0, 1, 1, 0, 1)
        assert renderer.set_hud_with_preview(hud, 160, 90, *frame.planes)
        renderer.set_uniforms(0, 0, sdr_white_level=3.5)
        pixels = renderer.render_readback_scrgb()
        np.testing.assert_allclose(pixels[180, 320, :3], reference, atol=.01)
        np.testing.assert_allclose(pixels[89, 320, :3], 3.5, atol=.01)
        assert renderer.set_hud_rgba(hud)
        np.testing.assert_allclose(renderer.render_readback_scrgb()[180, 320, :3], 3.5, atol=.01)
        with pytest.raises(ValueError):
            renderer.set_hud_with_preview(hud, 0, 0, frame.planes[0], *frame.planes[:2])
    finally:
        renderer.shutdown()
        user32.DestroyWindow(hwnd)


def test_native_preview_tracks_the_tooltip_and_yields_to_sdr(qt_app, monkeypatch):
    from sylc.premium_controls_overlay import PremiumTimelineSlider
    from sylc.thumbnail_preview import HdrThumbnailWindow
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QPixmap
    slider = PremiumTimelineSlider()
    tip = slider._preview_widget
    tip.setAttribute(Qt.WA_DontShowOnScreen)
    window = tip._hdr_window = HdrThumbnailWindow(tip)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    display = SimpleNamespace(screen=tip.screen, _display_hdr=True, tone_peak_nits=1400,
                              _hdr_args=lambda: (900, 3.5))
    tip.video_output = lambda: display
    calls = []
    monkeypatch.delenv('SYLC_NATIVE_HDR', raising=False)
    monkeypatch.setattr(window, 'display', lambda *args: calls.append(args))
    try:
        image = planes_to_qimage_320(*raster(501), info=info())
        slider._on_service_thumbnail(12, 11.2, image)
        tip.set_thumbnail(slider._nearest_cached(12))
        tip.show_at(450, 420)
        assert calls[-1] == (tip.mapToGlobal(QPoint(3, 3)), image.hdr_preview, (1400, 900, 3.5))
        display._display_hdr = False
        window.show()
        tip.show_at(455, 420)
        assert len(calls) == 1 and not window.isVisible()
        display._display_hdr = True
        tip.set_thumbnail(QPixmap(320, 180))
        tip.show_at(458, 420)
        assert len(calls) == 1
    finally:
        tip.hide()
        slider.deleteLater()


def test_old_generation_is_rejected_after_a_queued_delivery(qt_app):
    from sylc.premium_controls_overlay import PremiumTimelineSlider
    service = ThumbnailService()
    slider = PremiumTimelineSlider()
    slider.set_thumbnail_provider(service)
    service.configure('old', 100, 'avcodec')
    image = planes_to_qimage_320(*raster(509), info=info())
    image.thumb_generation = service.generation
    service.configure('next', 100, 'avcodec')
    slider._on_service_thumbnail(2, 1, image)
    assert not slider._preview_cache
    slider.deleteLater()


@pytest.mark.parametrize('leave', [False, True])
def test_slow_hdr_start_follows_current_hover_or_stays_hidden(qt_app, monkeypatch, leave):
    from sylc import thumbnail_preview
    from sylc.premium_controls_overlay import PremiumTimelineSlider
    slider = PremiumTimelineSlider()
    tip = slider._preview_widget
    tip.setAttribute(Qt.WA_DontShowOnScreen)
    window = tip._hdr_window = thumbnail_preview.HdrThumbnailWindow(tip)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow_start(hwnd, size, initial, ready):
        started.set()
        release.wait(3)
        ready.emit(SimpleNamespace(backend_info=lambda: 'mock', shutdown=lambda: None),
                   initial, '')

    monkeypatch.setattr(thumbnail_preview, '_start_renderer', slow_start)
    monkeypatch.setattr(thumbnail_preview, 'preview_profile', lambda *_: (1000, 1000, 1))
    monkeypatch.setattr(thumbnail_preview, '_present', lambda r, frame, light: calls.append(frame))
    try:
        for i in [1, 2]:
            slider._on_service_thumbnail(i, i, planes_to_qimage_320(*raster(501+i), info=info()))
        tip.set_thumbnail(slider._nearest_cached(1))
        tip.show_at(500, 400)
        assert started.wait(1) and window._starting and not window.isVisible()
        tip.set_thumbnail(slider._nearest_cached(2))
        if leave:
            tip.hide()
        release.set()
        end = time.monotonic() + 3
        while window._starting and time.monotonic() < end:
            qt_app.processEvents()
            time.sleep(.001)
        assert not window._starting and window.isVisible() != leave
        assert calls == ([] if leave else [slider._nearest_cached(2).hdr_preview])
    finally:
        release.set()
        tip.hide()
        window.release_renderer()
        slider.deleteLater()
