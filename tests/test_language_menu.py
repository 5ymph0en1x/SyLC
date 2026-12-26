"""The viewer's choice of a language: menu, setting, Qt's own buttons."""

import os
import subprocess
import sys

import pytest

from sylc import i18n
from sylc.player_memory_mixin import PlayerMemoryMixin
from sylc.premium_controls_overlay import PremiumControlsOverlay

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def overlay(qt_app):
    return PremiumControlsOverlay()


def test_the_row_can_be_found_by_someone_who_reads_neither_english_nor_the_menu(overlay):
    assert overlay.language_menu.title() == 'Language / 语言'
    assert [a.text() for a in overlay.language_actions][1:] == ['English', '简体中文']


def test_a_click_asks_for_the_language_and_the_menu_shows_the_choice(overlay):
    asked = []
    overlay.language_selected.connect(asked.append)
    overlay.set_language_state('auto')

    overlay.language_actions[2].trigger()
    assert asked == ['zh_CN']

    overlay.set_language_state('en')                    # the host's word: nothing is asked
    assert asked == ['zh_CN']
    assert [a.isChecked() for a in overlay.language_actions] == [False, True, False]


class _Host(PlayerMemoryMixin):
    def __init__(self, settings):
        self._app_settings, self.saved, self.shown, self.told = settings, 0, [], []
        self.controls_overlay = self

    def set_language_state(self, value):
        self.shown.append(value)

    def _save_app_settings(self):
        self.saved += 1

    def _tell_language_applies_later(self):
        self.told.append(True)


def test_the_choice_is_kept_and_the_viewer_is_told_when_it_applies():
    host = _Host({})
    host._init_interface_language()
    assert host.shown == ['auto']

    host.set_interface_language('zh_CN')
    assert host._app_settings == {'language': 'zh_CN'} and host.saved == 1
    assert host.shown[-1] == 'zh_CN' and host.told == [True]


def test_nothing_is_announced_when_the_language_stays_the_same():
    host = _Host({})
    host.set_interface_language(i18n.LANGUAGE)
    assert host.told == [] and host._app_settings['language'] == i18n.LANGUAGE


def test_following_windows_again_removes_the_choice():
    host = _Host({'language': 'zh_CN'})
    host._init_interface_language()
    assert host.shown == ['zh_CN']

    host.set_interface_language('auto')
    assert 'language' not in host._app_settings and host.saved == 1


def test_an_unknown_language_changes_nothing():
    host = _Host({'language': 'zh_CN'})
    host.set_interface_language('klingon')
    assert host._app_settings == {'language': 'zh_CN'} and host.saved == 0


def test_the_choice_waits_for_the_next_start_in_a_window_the_viewer_sees(qt_app):
    from PySide6.QtWidgets import QMessageBox, QWidget

    class Window(PlayerMemoryMixin, QWidget):
        pass

    window = Window()
    window.show()
    window._tell_language_applies_later()
    box = window.findChild(QMessageBox)
    assert box.isVisible() and box.text()
    box.close()


SCRIPT = """
import sys
sys.path.insert(0, 'src')
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtGui import QFont
from sylc import i18n
app = QApplication([])
i18n.prepare(app)
box = QMessageBox(QMessageBox.Icon.Question, 't', 'x',
                  QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
sys.stdout.reconfigure(encoding='utf-8')
print(i18n.LANGUAGE, i18n.tr('Open file'), *[b.text() for b in box.buttons()],
      QFont.substitutes('Segoe UI'), sep='|')
"""


def _run(language):
    env = {**os.environ, 'SYLC_LANGUAGE': language, 'QT_QPA_PLATFORM': 'offscreen'}
    out = subprocess.run([sys.executable, '-c', SCRIPT], cwd=ROOT, env=env, timeout=60,
                         capture_output=True, encoding='utf-8', check=True).stdout
    return out.strip().splitlines()[-1]


def test_a_chinese_start_translates_the_player_and_qts_own_buttons():
    line = _run('zh_CN')
    assert line.startswith('zh_CN|打开文件|') and '取消' in line and '是' in line
    assert 'yahei' in line.lower()


def test_an_english_start_changes_nothing():
    line = _run('en')
    assert line.startswith('en|Open file|') and 'Cancel' in line and 'yahei' not in line.lower()
