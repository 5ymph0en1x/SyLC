"""Regression tests for native and FramePack AI menu interactions."""
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QObject, QPointF, QPoint, QTimer, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QWidget

from sylc import synth3d_coordination_mixin as coordination
from sylc.premium_controls_overlay import PremiumControlsOverlay
from sylc.stereo_hud import StereoHudController


class MenuTrace(QObject):
    """Count real windows separately from the HUD's aboutToShow preparation."""

    def __init__(self, button):
        super().__init__(button)
        self.button = button
        self.events = []
        self.openings = 0
        button.installEventFilter(self)
        button.menu().installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj is self.button:
            if event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick,
                                QEvent.MouseButtonRelease):
                self.events.append(event.type())
        elif event.type() == QEvent.Show:
            self.openings += 1
            QTimer.singleShot(0, obj.hide)  # never block if a native popup regresses
        return False


@pytest.fixture
def panel(qt_app, monkeypatch):
    host, output = QWidget(), QWidget()
    overlay = PremiumControlsOverlay(host)
    overlay.resize(1350, 136)
    for widget in (host, overlay, output, overlay.synth3d_menu):
        widget.setAttribute(Qt.WA_DontShowOnScreen)
    host.current_stereo_mode = 'mvc'
    host.has_media = host.is_3d_enabled = True
    host.framepacking_window = output
    host._display_widgets = lambda: [output]
    output.set_hud = lambda *a, **kw: None
    output.clear_hud = lambda: None
    output._last_eye_size = (1920, 1080)
    for widget in (host, overlay, output):
        widget.show()
    qt_app.processEvents()
    hud = StereoHudController(host, overlay)
    hud._timer.stop()
    hud._remap_native_overlay = lambda: None
    hud.set_desired_visible(True)
    # Use texture coordinates. Exercise actual input routing and child hit tests.
    hud._texture_point = lambda widget, pos: pos
    trace = MenuTrace(overlay.synth3d_button)

    player = coordination.Synth3DCoordinationMixin()
    player.controls_overlay = overlay
    player._app_settings = {}
    player._synth3d_active = True
    player._synth3d_auto_convergence = True
    player._synth3d_diagnostics = False
    player._synth3d_supported = player._synth3d_eligible = lambda: True
    player._synth3d_depth_preset = lambda: 'Quality'
    player._synth3d_installed_packs = lambda: ()
    player._synth3d_matte_menu_state = lambda: ('none', 'missing')
    player._display_widgets = lambda: []
    player._push_synth3d_to_widgets = lambda: None
    player.show_3d_notification = lambda *args, **kw: None
    monkeypatch.setattr(coordination, 'synth3d_depth_preset_available', lambda _: False)
    saved = []
    player._save_app_settings = lambda: saved.append(dict(player._app_settings))
    overlay.synth3d_menu.aboutToShow.connect(player._update_synth3d_menu_state)
    overlay.synth3d_preset_selected.connect(player.apply_synth3d_preset)
    overlay.synth3d_strength_preview.connect(lambda v: player.set_synth3d_strength(v, persist=False))
    overlay.synth3d_strength_changed.connect(player.set_synth3d_strength)
    overlay.synth3d_convergence_preview.connect(
        lambda v: player.set_synth3d_convergence(v, persist=False))
    overlay.synth3d_convergence_changed.connect(player.set_synth3d_convergence)
    player.apply_synth3d_preset('cinema')
    saved.clear()
    try:
        yield SimpleNamespace(overlay=overlay, host=host, output=output, hud=hud,
                              trace=trace, player=player, saved=saved)
    finally:
        hud.shutdown()
        output.close()
        host.close()


def click(panel, pos=None, press=QEvent.MouseButtonPress):
    if pos is None:
        button = panel.overlay.synth3d_button
        pt = button.mapTo(panel.overlay, button.rect().center())
        pos = QPointF(pt.x(), pt.y() + panel.hud._bar_offset)
    for kind, buttons in [(press, Qt.LeftButton), (QEvent.MouseButtonRelease, Qt.NoButton)]:
        event = QMouseEvent(kind, pos, pos, Qt.LeftButton, buttons, Qt.NoModifier)
        QApplication.sendEvent(panel.output, event)
        assert event.isAccepted()


def row(panel, key):
    hud = panel.hud
    pop = hud._popup
    index = next(i for i, entry in enumerate(pop['entries']) if entry['value'] is key)
    pop['scroll'] = max(0, index - hud.MAX_POPUP_ROWS + 1)
    hud._capture_and_push()
    rect = pop['rect']
    return QPointF(rect.right()-40, rect.top()+4+(index-pop['scroll']+.5)*hud.POPUP_ROW_H)


@pytest.mark.parametrize('second', [QEvent.MouseButtonPress, QEvent.MouseButtonDblClick])
@pytest.mark.parametrize('minimized', [True, False])
@pytest.mark.parametrize('repaint', [True, False])
def test_repeated_ai_click_closes_only_the_stereo_menu(panel, second, minimized, repaint):
    if minimized:
        panel.host.showMinimized()
    click(panel)
    assert panel.hud._popup['owner'] is panel.overlay.synth3d_button
    if repaint:
        panel.hud._capture_and_push()
    click(panel, press=second)
    assert panel.hud._popup is None and not panel.hud.busy
    assert panel.hud._pressed_widget is None
    assert not panel.trace.events and not panel.trace.openings
    click(panel, press=QEvent.MouseButtonDblClick)
    assert panel.hud._popup is not None and not panel.trace.events
    click(panel, row(panel, panel.overlay.synth3d_preset_menu.menuAction()))
    assert panel.hud._popup_stack
    panel.hud._capture_and_push()
    click(panel, press=second)
    assert not panel.hud.busy and not panel.hud._popup_stack
    assert not panel.trace.openings and not panel.trace.events


@pytest.mark.parametrize('preset', ['comfort', 'cinema'])
@pytest.mark.parametrize('setting', ['strength', 'convergence'])
def test_manual_edit_clears_geometry_immediately_and_persists_on_release(panel, preset, setting):
    overlay = panel.overlay
    actions = overlay.synth3d_preset_actions
    actions[preset].trigger()
    group = overlay.synth3d_preset_group
    assert group.checkedAction() is actions[preset]
    panel.saved.clear()
    slider = getattr(overlay, f'synth3d_{setting}_slider')
    slider.setValue(slider.value()+1)
    assert panel.player._synth3d_preset == 'custom'
    assert not panel.saved and group.checkedAction() is None
    assert all(not a.isChecked() for a in actions.values())
    assert overlay.synth3d_preset_menu.title() == 'Stereo geometry — Custom'
    assert overlay.synth3d_depth_preset_menu.title() == 'Depth preset — Quality'
    assert overlay.synth3d_auto_convergence_action.isChecked()
    slider.sliderReleased.emit()
    assert len(panel.saved) == 1 and panel.saved[0]['synth3d_preset'] == 'custom'
    overlay.synth3d_menu.aboutToShow.emit()
    assert group.checkedAction() is None
    actions[preset].trigger()
    assert group.checkedAction() is actions[preset]
    assert panel.player._synth3d_preset == preset


@pytest.mark.parametrize('wheel', [True, False])
def test_framepack_geometry_title_and_ticks_follow_live_edits(panel, wheel):
    overlay = panel.overlay
    click(panel)
    menu = panel.hud._popup
    action = overlay.synth3d_preset_menu.menuAction()
    geometry = next(e for e in menu['entries'] if e['value'] is action)
    assert geometry['label'] == 'Stereo geometry — Cinema'
    slider = overlay.synth3d_convergence_slider if wheel else overlay.synth3d_strength_slider
    pt = row(panel, slider)
    if wheel:
        event = QWheelEvent(pt, pt, QPoint(), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                            Qt.ScrollUpdate, False)
        QApplication.sendEvent(panel.output, event)
    else:
        click(panel, pt)
    panel.hud._capture_and_push()
    assert panel.hud._popup is menu and geometry['label'] == 'Stereo geometry — Custom'
    assert len(panel.saved) == 1 and panel.saved[0]['synth3d_preset'] == 'custom'
    click(panel, row(panel, action))
    choices = panel.hud._popup['entries']
    assert not any(e['checked'] for e in choices)
    # The main window can also change the setting while this submenu is open.
    overlay.synth3d_preset_actions['comfort'].trigger()
    panel.hud._capture_and_push()
    assert [e['label'] for e in choices if e['checked']] == ['Comfort']
    slider.setValue(slider.value()+1)
    panel.hud._capture_and_push()
    assert not any(e['checked'] for e in choices)
    assert not panel.trace.events and not panel.trace.openings
