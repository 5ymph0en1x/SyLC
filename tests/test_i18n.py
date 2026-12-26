"""The interface in the viewer's language.

`tr("English text")` gives the text to show. The English text is the key: with no
translation it is shown as it is, so English needs no catalog and can never break.
"""

import ast
import glob
import json
import os
import re
import string

import pytest

from sylc import i18n
from sylc.locales import zh_cn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def chinese(monkeypatch):
    monkeypatch.setattr(i18n, '_catalog', zh_cn.CATALOG)


# ----------------------------------------------------------- the function

def test_english_is_shown_as_it_is_written():
    assert i18n.tr('Open file') == 'Open file'
    assert i18n.tr('Resumed at {pos}', pos='12:04') == 'Resumed at 12:04'


def test_chinese_is_shown_when_chosen(chinese):
    assert i18n.tr('Open file') == '打开文件'
    assert '12:04' in i18n.tr('Resumed at {pos}', pos='12:04') != 'Resumed at 12:04'


def test_a_text_without_translation_stays_in_english(chinese):
    assert i18n.tr('Never translated {n}', n=3) == 'Never translated 3'


def test_braces_in_a_value_or_a_plain_text_do_no_harm(chinese):
    assert i18n.tr('Archive error: {e}', e='{0} {x}').endswith('{0} {x}')
    assert i18n.tr('a {brace} without values') == 'a {brace} without values'


# ------------------------------------------------------------- the choice

@pytest.mark.parametrize('environ, setting, windows, expected', [
    ({}, None, 0x0804, 'zh_CN'), ({}, None, 0x0404, 'zh_CN'),        # China, Taiwan
    ({}, None, 0x040C, 'en'), ({}, 'auto', 0x0804, 'zh_CN'),
    ({}, 'en', 0x0804, 'en'), ({}, 'zh_CN', 0x0409, 'zh_CN'),
    ({}, 'klingon', 0x0409, 'en'), ({}, 12, 0x0409, 'en'),
    ({'SYLC_LANGUAGE': 'en'}, 'zh_CN', 0x0804, 'en'),
])
def test_the_language_is_the_viewers_choice_then_windows(environ, setting, windows, expected):
    assert i18n.choose(environ, setting, windows) == expected


def test_the_setting_is_read_from_the_players_own_file(tmp_path):
    path = tmp_path / 'settings.json'
    assert i18n.read_setting(str(path)) is None                 # first launch
    path.write_text('{ broken', encoding='utf-8')
    assert i18n.read_setting(str(path)) is None
    path.write_text(json.dumps({'language': 'zh_CN'}), encoding='utf-8')
    assert i18n.read_setting(str(path)) == 'zh_CN'


# ------------------------------------------------------------ the catalog

def _sources():
    paths = glob.glob(os.path.join(ROOT, 'src', 'sylc', '**', '*.py'), recursive=True)
    for path in paths + [os.path.join(ROOT, 'SyLC_3D_Player.py')]:
        name = os.path.relpath(path, ROOT).replace('\\', '/')
        if 'smoke_test' not in name and '/locales/' not in name and not name.endswith('i18n.py'):
            with open(path, encoding='utf-8') as f:
                yield name, ast.parse(f.read())


def _name_of(call):
    return getattr(call.func, 'attr', None) or getattr(call.func, 'id', '')


def _keys():
    """Every text given to tr() / tr_later(), with where it is."""
    for name, tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _name_of(node) in ('tr', 'tr_later') and node.args:
                yield node.args[0], f'{name}:{node.lineno}'


def test_every_text_given_to_tr_is_written_there_or_named_by_tr_later():
    """tr(variable) is fine when the variable holds a text passed to tr_later();
    an f-string would never be found in the catalog."""
    assert [where for text, where in _keys() if isinstance(text, ast.JoinedStr)] == []


def test_every_text_has_a_chinese_translation_and_no_other():
    used = {t.value for t, _where in _keys() if isinstance(t, ast.Constant)}
    missing = sorted(used - set(zh_cn.CATALOG) - set(zh_cn.SAME))
    assert missing == []
    assert sorted((set(zh_cn.CATALOG) | set(zh_cn.SAME)) - used) == []


def _holes(text):
    return (sorted(f'{name}:{spec}' for _t, name, spec, _c in string.Formatter().parse(text)
                   if name is not None),
            re.findall(r'%[-+.\d]*[sdfr%]', text), text.count('\n') and True,
            sorted(re.findall(r'\*\.[a-z0-9*]+|</?[a-z]+', text)))


def test_a_translation_keeps_the_values_the_line_breaks_and_the_tags():
    wrong = []
    for english, chinese_text in zh_cn.CATALOG.items():
        try:
            same = _holes(english) == _holes(chinese_text)
        except ValueError:
            same = '{' in english
        if not same or not chinese_text.strip():
            wrong.append(english)
    assert wrong == []


def test_the_catalog_is_in_chinese():
    plain = [e for e, c in zh_cn.CATALOG.items() if not re.search('[\u4e00-\u9fff]', c)]
    assert plain == []


# ---------------------------------------- nothing shown escapes the catalog

SHOWS = {'setText', 'setToolTip', 'addItem', 'addAction', 'setWindowTitle', 'setPlaceholderText',
         'show_3d_notification', 'setStatusTip', 'setTitle', 'QLabel', 'QPushButton', 'QCheckBox',
         'QAction', 'QMenu', 'addRow', 'information', 'warning', 'critical', 'question',
         'getOpenFileName', 'getSaveFileName', 'getExistingDirectory', 'insertItem',
         'setItemText', 'setSuffix', 'setAccessibleName', '_shutter_say', 'set_status',
         'setButtonText', '_add_export_menu_header', '_add_export_menu_section',
         '_add_menu_slider', '_add_picture_slider', 'set_synth3d_status', 'drawText'}
# Names, units and marks that are the same in every language, and what is not
# for the viewer (the developer's metrics panel, test windows).
NOT_WORDS = re.compile(r'^(?:[^A-Za-z]*|AI|3D|IN|OUT|SDR|HDR|HDR10|\.iso|left|Esc|'
                       r'SyLC[^a-z]*(?:3D Player)?|USB-C|Wi-Fi|sylc\w+)$')
DEVELOPERS = {'src/sylc/monitoring_overlay.py', 'src/sylc/native_renderer/native_tap.py'}


def _shown(node):
    """The literals a call would show: not the ones it computes with."""
    if isinstance(node, (ast.Constant, ast.JoinedStr)):
        yield node
    elif isinstance(node, ast.IfExp):
        yield from _shown(node.body)
        yield from _shown(node.orelse)
    elif isinstance(node, ast.BoolOp):
        for value in node.values:
            yield from _shown(value)
    elif isinstance(node, ast.BinOp):
        yield from _shown(node.left)
        yield from _shown(node.right)
    elif isinstance(node, (ast.List, ast.Tuple)):
        for value in node.elts:
            yield from _shown(value)


def _words(node):
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else ''
    return ''.join(v.value for v in node.values if isinstance(v, ast.Constant))


def test_no_text_is_shown_without_tr():
    escaped = []
    for name, tree in _sources():
        if name in DEVELOPERS:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _name_of(node) in SHOWS):
                continue
            if getattr(getattr(node.func, 'value', None), 'id', '') in ('logger', 'logging', 'log'):
                continue
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                for text in _shown(arg):
                    if not NOT_WORDS.match(_words(text).strip()):
                        escaped.append(f'{name}:{text.lineno}: {_words(text)[:60]}')
    assert escaped == []


# ---- the compiled player ----------------------------------------------------------
@pytest.mark.parametrize('option', [
    '--include-module=sylc.external_subtitles',
    '--include-module=sylc.i18n',
    '--include-module=sylc.locales.zh_cn',
    # Qt's own buttons: PySide6's folder is not copied whole.
    r'--include-data-files=.venv\Lib\site-packages\PySide6\translations\qtbase_zh_CN.qm'
    '=sylc/locales/qtbase_zh_CN.qm',
])
def test_the_compiled_player_carries_the_language(option):
    with open(os.path.join(ROOT, 'scripts', 'build', 'build_exe_v530.bat'), encoding='utf-8') as f:
        assert f'  {option} ^\n' in f.read()
