# -*- coding: utf-8 -*-
"""Controls for the IN and OUT marks, shared by the desktop and stereo HUD."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QBoxLayout, QButtonGroup, QFrame, QHBoxLayout,
                               QLabel, QPushButton, QVBoxLayout, QWidget)

from sylc.export_range_marks import MODES, duration_text
from sylc.i18n import tr

IN_COLOR = '#68dcea'
OUT_COLOR = '#ffc185'
_CAPTION = "background: transparent; border: none; padding: 0; font: 700 8pt 'Segoe UI';"
_SEGMENT = ("QPushButton { background: transparent; color: #b7c1cc; border: none;"
            " border-radius: 4px; padding: 4px 8px; font: 9pt 'Segoe UI'; }"
            "QPushButton:hover { background: #303944; color: #f0f5fa; }"
            "QPushButton:checked { background: #3c4c5a; color: #ffffff; }"
            "QPushButton:disabled { background: transparent; color: #737e8b; }")
_ACTION = ("QPushButton { background: #59cfdf; color: #10232a; border: none;"
           " border-radius: 6px; padding: 5px 14px; font: 600 10pt 'Segoe UI'; }"
           "QPushButton:hover { background: #88e4ee; }"
           "QPushButton:pressed { background: #39afc1; }"
           "QPushButton:disabled { background: #36414b; color: #a0a9b2; }")
_CLOSE = ("QPushButton { background: transparent; color: rgb(190,200,210); border: none;"
          " font: 16px 'Segoe UI'; padding: 0 6px; }"
          "QPushButton:hover { color: rgb(255,255,255); }")


class _MarkButton(QPushButton):
    def __init__(self, mark, accent):
        super().__init__()
        self.mark = mark
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            "QPushButton { background: #18212b; color: #eef4fa; border: 1px solid #3c4855;"
            f" border-left: 2px solid {accent};"
            " border-radius: 6px; padding: 17px 9px 4px; text-align: left; font: 11pt 'Consolas'; }"
            f"QPushButton:hover {{ border-color: {accent}; background: #222f3a; }}"
            "QPushButton:pressed { background: #111922; }")
        # A click on the caption must reach the button through stereo_hud.childAt().
        caption = QLabel(mark, self)
        caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        caption.setStyleSheet(f"color: {accent}; {_CAPTION}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 2, 0, 0)
        layout.addWidget(caption, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.set_time(0.0)

    def set_time(self, seconds):
        total_ms = round(max(0.0, seconds) * 1000)
        hours, remainder = divmod(total_ms, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        whole_seconds, millis = divmod(remainder, 1000)
        stamp = f'{hours:02}:{minutes:02}:{whole_seconds:02}.{millis:03}'
        self.setText(stamp)
        self.setAccessibleName(f'{self.mark} {stamp}')
        self.setToolTip(tr("Go to {mark} · {stamp}", mark=self.mark, stamp=stamp))


class RangeRow(QWidget):
    in_clicked = Signal()
    out_clicked = Signal()
    export_clicked = Signal()
    close_clicked = Signal()
    mode_changed = Signal(str)
    picture_changed = Signal(str)       # 'hdr' | 'sdr' (an HDR source only)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self._marks = QHBoxLayout()
        self._actions = QHBoxLayout()
        self._marks.setSpacing(6)
        self._actions.setSpacing(6)
        lay.addLayout(self._marks, 1)
        lay.addLayout(self._actions)
        self.in_pill = _MarkButton('IN', IN_COLOR)
        self.out_pill = _MarkButton('OUT', OUT_COLOR)
        self._marks.addWidget(self.in_pill)
        self._marks.addWidget(self.out_pill)
        self._marks.addSpacing(4)
        duration = QVBoxLayout()
        duration.setSpacing(0)
        caption = QLabel(tr('Duration'))
        caption.setStyleSheet(f"color: #a5b1bd; {_CAPTION}")
        self.span_label = QLabel('')
        self.span_label.setStyleSheet("background: transparent; color: #dce5ed; font: 9pt 'Segoe UI';")
        # Keep the actions in place as a dragged range crosses a minute or an hour.
        self.span_label.ensurePolished()
        self.span_label.setMinimumWidth(self.span_label.fontMetrics().horizontalAdvance(
            duration_text(99 * 3600 + 3599)))
        duration.addWidget(caption)
        duration.addWidget(self.span_label)
        self._marks.addLayout(duration)
        self._marks.setAlignment(duration, Qt.AlignmentFlag.AlignVCenter)
        self._marks.addStretch(1)

        modes = QFrame()
        modes.setObjectName('rangeModes')
        modes.setStyleSheet("QFrame#rangeModes { background: #171d25; border: 1px solid #3a434f; border-radius: 6px; }")
        segments = QHBoxLayout(modes)
        segments.setContentsMargins(3, 3, 3, 3)
        segments.setSpacing(1)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.mode_buttons = {}
        for key in ('copy', 'quality', 'fast'):
            b = QPushButton(MODES[key])
            b.setCheckable(True)
            b.setStyleSheet(_SEGMENT)
            self._group.addButton(b)
            b.clicked.connect(lambda _=False, k=key: self.mode_changed.emit(k))
            self.mode_buttons[key] = b
            segments.addWidget(b)
        self._actions.addWidget(modes, 0, Qt.AlignmentFlag.AlignVCenter)

        # HDR or SDR, for an HDR source only (HDR export, lot 1)
        self._pictures = QFrame()
        self._pictures.setObjectName('rangePictures')
        self._pictures.setStyleSheet(
            "QFrame#rangePictures { background: #171d25; border: 1px solid #3a434f; border-radius: 6px; }")
        pics = QHBoxLayout(self._pictures)
        pics.setContentsMargins(3, 3, 3, 3)
        pics.setSpacing(1)
        self._picture_group = QButtonGroup(self)
        self._picture_group.setExclusive(True)
        self.picture_buttons = {}
        for key, text, tip in (('hdr', 'HDR', tr('Keep the HDR picture of the source')),
                               ('sdr', 'SDR', tr('Convert to SDR, as an SDR screen shows it'))):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet(_SEGMENT)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setProperty('plain_tip', tip)
            self._picture_group.addButton(b)
            b.clicked.connect(lambda _=False, k=key: self.picture_changed.emit(k))
            self.picture_buttons[key] = b
            pics.addWidget(b)
            b.hide()
        self._pictures.hide()
        self._actions.addWidget(self._pictures, 0, Qt.AlignmentFlag.AlignVCenter)
        self._actions.addStretch(1)
        self.export_button = QPushButton(tr('Export'))
        self.export_button.setStyleSheet(_ACTION)
        self.close_button = QPushButton('✕')
        self.close_button.setStyleSheet(_CLOSE)
        self.close_button.setToolTip(tr('Close the range bar'))
        self.close_button.setAccessibleName(tr('Close the range bar'))
        self._actions.addWidget(self.export_button)
        self._actions.addWidget(self.close_button)
        for b in (self.in_pill, self.out_pill, self.export_button, self.close_button,
                  *self.mode_buttons.values()):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.in_pill.clicked.connect(self.in_clicked)
        self.out_pill.clicked.connect(self.out_clicked)
        self.export_button.clicked.connect(self.export_clicked)
        self.close_button.clicked.connect(self.close_clicked)

    def fit_width(self, width):
        layout = self.layout()
        required = self._marks.sizeHint().width() + layout.spacing() + self._actions.sizeHint().width()
        direction = (QBoxLayout.Direction.TopToBottom if width < required
                     else QBoxLayout.Direction.LeftToRight)
        if layout.direction() != direction:
            layout.setDirection(direction)
            self.updateGeometry()

    def resizeEvent(self, event):
        self.fit_width(event.size().width())
        super().resizeEvent(event)

    def set_marks(self, start_s, out_s):
        self.in_pill.set_time(start_s)
        self.out_pill.set_time(out_s)
        self.span_label.setText(duration_text(out_s - start_s))

    def set_modes(self, offered, current, disabled=None):
        """`offered`: the modes this source has; `disabled`: mode -> why."""
        disabled = disabled or {}
        for key, b in self.mode_buttons.items():
            b.setHidden(key not in offered)
            b.setEnabled(key not in disabled)
            b.setToolTip(disabled.get(key, ''))
            b.setChecked(key == current)

    def mode(self):
        for key, b in self.mode_buttons.items():
            if b.isChecked():
                return key
        return None

    def set_pictures(self, offered, current, disabled=None):
        """The HDR | SDR pair: shown only when `offered` (an HDR source)."""
        disabled = disabled or {}
        self._pictures.setVisible(bool(offered))
        for key, b in self.picture_buttons.items():
            b.setHidden(not offered)
            b.setEnabled(key not in disabled)
            b.setToolTip(disabled.get(key) or b.property('plain_tip'))
            b.setChecked(key == current)

    def picture(self):
        if self._pictures.isHidden():
            return None
        for key, b in self.picture_buttons.items():
            if b.isChecked():
                return key
        return None
