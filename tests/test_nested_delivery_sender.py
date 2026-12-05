# -*- coding: utf-8 -*-
"""A decoder frame delivered by a nested event loop is still presented and acknowledged.

2D->3D reactivity, lot 4.  With the stereo HUD up, hide_controls() pumps the
event loop from inside the nav bar's QTimer slot.  A frame the decoder queued
at that moment is served in there, and for the slots of the player window
(they live in mixins) PySide's sender() then names that QTimer.  The window
used to refuse the frame as "not from the current decoder" and, having no
decoder to hand the delivery token back to, left the decoder withholding every
frame until the token expired: a one-second hold of the picture each time the
bar hid itself.

These tests run the real slots on a real Qt event loop.
"""

import pytest
from PySide6.QtCore import QEventLoop, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QMainWindow

from sylc.media_session_mixin import MediaSessionMixin
from sylc.native_decoder_mixin import NativeDecoderMixin


class _Decoder(QObject):
    frameYUVTimedReady = Signal(object, object, object)

    def __init__(self, session_id):
        super().__init__()
        self._sylc_session_id = session_id
        self.acknowledged = 0

    def presentation_consumed(self):
        self.acknowledged += 1


class _NavMixin:
    """The pumping slot, undecorated and in a mixin like the player's own."""

    def _nav_poll_tick(self):
        self.ticks += 1
        if self.ticks != 2:
            return
        self.senders_seen.append(('tick', type(self.sender()).__name__))
        # The decoder queues a frame while the bar is hiding ...
        self.hevc_thread.frameYUVTimedReady.emit('L', 'R', 1234.0)
        # ... and hide_controls() pumps the event loop.
        QApplication.processEvents()
        self.delivered_in_nested_loop = list(self.forwarded)
        self.done.quit()


class _Window(_NavMixin, NativeDecoderMixin, MediaSessionMixin, QMainWindow):
    def __init__(self, decoder):
        QMainWindow.__init__(self)
        self._media_session_id = 7
        self.mvc_decoder_thread = None
        self.hevc_thread = decoder
        self.forwarded = []
        self.senders_seen = []
        self.delivered_in_nested_loop = None
        self.ticks = 0
        self.done = QEventLoop()
        self._nav_poll = QTimer(self)
        self._nav_poll.setInterval(5)
        self._nav_poll.timeout.connect(self._nav_poll_tick)
        decoder.frameYUVTimedReady.connect(
            self._on_hevc_frame_yuv_timed_ready, Qt.QueuedConnection)

    # The shared presentation slot itself is out of scope: record the frame.
    def _on_mvc_frame_yuv_timed_ready(self, left, right, pts):
        self.forwarded.append((left, right, pts))


def _run(window):
    QTimer.singleShot(3000, window.done.quit)      # never hang the suite
    window._nav_poll.start()
    window.done.exec()
    window._nav_poll.stop()


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_frame_served_by_a_nested_event_loop_is_presented_and_acknowledged(app):
    decoder = _Decoder(session_id=7)
    window = _Window(decoder)
    try:
        _run(window)
        assert window.delivered_in_nested_loop == [('L', 'R', 1234.0)]
        assert decoder.acknowledged == 1
    finally:
        window.deleteLater()


def test_frame_of_an_older_session_is_refused_but_acknowledged(app):
    """A refusal never costs the decoder its token, whoever sender() names."""
    decoder = _Decoder(session_id=7)
    window = _Window(decoder)
    window._native_signal_is_current = lambda: False
    try:
        _run(window)
        assert window.forwarded == []
        assert decoder.acknowledged == 1
    finally:
        window.deleteLater()
