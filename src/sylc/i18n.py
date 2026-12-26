"""The language of the interface.

    setToolTip(tr("Open file"))
    show_3d_notification(tr("Resumed at {pos}", pos=stamp))

The English text is the key of the catalog (sylc.locales): a text with no
translation is shown in English, and English itself needs no catalog.

The language is chosen once, when the player starts: labels live in class
attributes and in widgets built at start-up, so a new choice (picture menu,
"Language") shows at the next start. Order: SYLC_LANGUAGE, the viewer's choice,
then the language of Windows.

A module-level table keeps its English texts under tr_later(), which only marks
them for the catalog, when the program also USES them (to compare, to store);
the place that shows one then calls tr() on it.
"""

import json
import logging
import os

logger = logging.getLogger(__name__)

SETTING = 'language'
# (value kept in the settings, name shown). A language is named in itself.
LANGUAGES = (('en', 'English'), ('zh_CN', '简体中文'))
_LANG_CHINESE = 0x04            # primary language of a Windows LANGID


def read_setting(path=None):
    """The viewer's choice, read before the player exists. None: no choice."""
    path = path or os.path.join(os.path.expanduser('~'), '.sylc3d_player.json')
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f).get(SETTING)
    except (OSError, ValueError, AttributeError):
        return None


def windows_language():
    """The LANGID of the Windows interface (0 when unknown)."""
    try:
        import ctypes
        return int(ctypes.windll.kernel32.GetUserDefaultUILanguage())
    except Exception:
        return 0


def choose(environ, setting, langid):
    known = [key for key, _name in LANGUAGES]
    for wanted in (environ.get('SYLC_LANGUAGE'), setting):
        if wanted in known:
            return wanted
    return 'zh_CN' if (langid & 0x3FF) == _LANG_CHINESE else 'en'


def _load(language):
    if language == 'zh_CN':
        from sylc.locales.zh_cn import CATALOG
        return CATALOG
    return {}


LANGUAGE = choose(os.environ, read_setting(), windows_language())
_catalog = _load(LANGUAGE)


def tr(text, /, **values):
    """The text to show for this English one, with its {values} filled in."""
    shown = _catalog.get(text, text)
    return shown.format(**values) if values else shown


def tr_later(text):
    """Marks a text that is translated where it is shown; returns it unchanged."""
    return text


def prepare(app):
    """Once, right after QApplication: fonts, and Qt's own buttons (Yes, Cancel)."""
    from PySide6.QtCore import QLibraryInfo, QTranslator
    from PySide6.QtGui import QFont
    if LANGUAGE == 'en':
        return
    # Left to itself Windows takes a Japanese font for the characters Japanese
    # shares with Chinese, and another, thinner one for the simplified ones.
    for family in ('Segoe UI', 'Segoe UI Semibold', 'Segoe UI Variable', 'Consolas'):
        QFont.insertSubstitution(family, 'Microsoft YaHei UI')
    from sylc import locales
    translator = QTranslator(app)
    # Qt's folder from source; beside our own texts in the compiled player.
    for folder in (QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath),
                   os.path.dirname(locales.__file__)):
        if translator.load('qtbase_' + LANGUAGE, folder):
            app.installTranslator(translator)
            return
    logger.warning("[LANGUAGE] Qt's own texts stay in English: qtbase_%s not found", LANGUAGE)
