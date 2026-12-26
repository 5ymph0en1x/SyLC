# -*- coding: utf-8 -*-
"""Subtitle files that are not inside the film.

Three ways in: the last row of the subtitle menu, a file dropped on the window
(alone, or together with its film), and a file named like the film beside it,
which mpv finds by itself. mpv owns them all: it reads the formats and guesses
the text encoding (UTF-8, UTF-16, GB18030, Big5...). The player only chooses
who draws: mpv when it shows the film, the player's own overlay when a native
decoder does -- so the subtitles reach every 3D output.

In the menu such a file carries the NEGATIVE of its mpv track number. The
film's own tracks count from 1 there, in an order that is not always mpv's.
"""

import logging
import os

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QFileDialog, QMessageBox

from sylc.i18n import tr
from sylc.track_metadata import _TRACK_LANG_NAMES, _friendly_track_label

logger = logging.getLogger(__name__)

SUBTITLE_EXTENSIONS = ('.srt', '.ass', '.ssa', '.vtt', '.smi', '.sup', '.sub', '.idx')

# mpv's codec names for pictures. The player parses the Blu-ray ones itself; the
# others can only be drawn by mpv, that is when mpv shows the film.
_BLURAY_PICTURES = ('hdmv_pgs_subtitle',)
_OTHER_PICTURES = ('dvd_subtitle', 'dvb_subtitle', 'xsub')

# A disc can take minutes to open (see _edge264_startup_timeout_ms): mpv takes no
# subtitle file before it has a film.
_WAIT_MS = 1000
_WAIT_ATTEMPTS = 120


def is_subtitle_file(path):
    return os.path.splitext(str(path))[1].lower() in SUBTITLE_EXTENSIONS


def split_dropped(paths):
    """(the film or None, [its subtitle files]) out of what was dropped."""
    subtitles = [p for p in paths if is_subtitle_file(p)]
    films = [p for p in paths if not is_subtitle_file(p)]
    return (films[0] if films else None), subtitles


def _same_file(a, b):
    def key(path):
        return os.path.normcase(os.path.normpath(str(path or '')))
    return key(a) == key(b)


class ExternalSubtitleMixin:
    """Host: PlayerWindow. Declares there: external_subtitle_added = Signal(object)."""

    # ------------------------------------------------------------- ways in

    def open_subtitle_dialog(self):
        """The last row of the subtitle menu."""
        if not self._film_for_subtitles():
            return
        source = getattr(self, '_media_request_path', None) or self.current_file_path or ''
        patterns = ' '.join(f'*{ext}' for ext in SUBTITLE_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open a subtitle file"), os.path.dirname(source),
            tr("Subtitles ({patterns});;All files (*.*)", patterns=patterns))
        if path:
            self.add_external_subtitle(path)

    def open_dropped(self, paths):
        """Files or folders dropped on the window: a film, subtitles, or both."""
        film, subtitles = split_dropped(paths)
        if film is None:
            for index, path in enumerate(subtitles):
                self.add_external_subtitle(path, select=index == 0)
            return
        before = self._media_session_id
        self.play_file(film)            # a file, a folder, a drive root, a BDMV
        # Refused (another film is loading, a disc is being copied): the
        # subtitles belong to the refused film, not to the one on screen.
        if subtitles and self._media_session_id != before:
            self._dropped_subtitles = (self._media_session_id, subtitles)

    def add_external_subtitle(self, path, select=True, asked=True):
        """Load one subtitle file for the film on screen. `asked`: by the viewer,
        now -- a failure is then shown instead of only logged."""
        if not self._film_for_subtitles():
            return
        path = os.path.normpath(str(path))
        sid = self._external_sid_of(path)
        if sid is not None:
            if select:
                self._choose_external(sid)
            return
        self._send_external_subtitle(path, select, self._media_session_id, 0, asked)

    def _film_for_subtitles(self):
        if self.has_media and self.player:
            return True
        self._show_subtitle_problem(tr("Open a film first, then its subtitles."))
        return False

    def _show_subtitle_problem(self, message):
        """Not exec(): the film goes on behind the message."""
        box = QMessageBox(QMessageBox.Icon.Warning, tr("Subtitles"), message,
                          QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    # ---------------------------------------------------------- mpv's side

    def _external_subtitle_tracks(self):
        """mpv's subtitle tracks that come from a file of their own."""
        try:
            return [t for t in (self.player.track_list or [])
                    if t.get('type') == 'sub' and t.get('external')]
        except Exception:
            logger.debug("[EXT-SUBS] mpv track list unavailable", exc_info=True)
            return []

    def _external_sid_of(self, path):
        return next((t.get('id') for t in self._external_subtitle_tracks()
                     if _same_file(t.get('external-filename'), path)), None)

    def _send_external_subtitle(self, path, select, session_id, attempt, asked=True):
        core = self.player
        try:
            ready = bool(core.track_list)
        except Exception:
            ready = False
        if not ready:
            if attempt < _WAIT_ATTEMPTS:
                self._media_single_shot(
                    _WAIT_MS, lambda: self._send_external_subtitle(
                        path, select, session_id, attempt + 1, asked), session_id)
            else:
                logger.warning("[EXT-SUBS] mpv never opened the film; %s not loaded", path)
            return

        def answered(error, _result):
            # mpv's event thread: only the signal may cross.
            self.external_subtitle_added.emit({
                'session': session_id, 'path': path, 'select': select, 'asked': asked,
                'error': None if error is None else str(error)})

        try:
            # Queued: a file on a slow drive must not hold the window.
            core.command_async('sub-add', path, 'auto', callback=answered)
        except Exception as e:
            self._on_external_subtitle_added({
                'session': session_id, 'path': path, 'select': select, 'asked': asked,
                'error': str(e)})

    @Slot(object)
    def _on_external_subtitle_added(self, payload):
        if not self._session_is_current(payload.get('session')):
            return
        path, name = payload['path'], os.path.basename(payload['path'])
        sid = None if payload.get('error') else self._external_sid_of(path)
        if sid is None:
            logger.warning("[EXT-SUBS] %s refused: %s", path, payload.get('error'))
            if payload.get('asked', True):
                self._show_subtitle_problem(
                    tr("Could not read the subtitle file “{name}”.", name=name))
            return
        logger.info("[EXT-SUBS] loaded as mpv track %s: %s", sid, path)
        self._list_external_subtitles()
        if payload.get('select'):
            self._choose_external(sid)

    # ---------------------------------------------------------- the menu

    def _list_external_subtitles(self):
        rows = []
        for track in self._external_subtitle_tracks():
            # mpv takes the end of the name for a language: "film.sbs.srt" too.
            if str(track.get('lang') or '').lower() not in _TRACK_LANG_NAMES:
                track = {**track, 'lang': ''}
            rows.append((-track['id'], _friendly_track_label(track, 'sub')))
        self.controls_overlay.set_external_subtitles(rows)

    def _sync_external_subtitles(self):
        """To call each time the subtitle menu has been filled anew: puts the
        files back in it. True when one of them is what the viewer watches (or
        has just been given back), so the caller must leave the outputs alone."""
        self._list_external_subtitles()
        active = self._active_external_sid()
        if active is not None:
            self.controls_overlay.select_subtitle(-active)
            return True
        return False

    def _bring_back_external_subtitles(self):
        """Once per film: the files dropped with it, else the remembered one."""
        session_id = self._media_session_id
        if getattr(self, '_external_brought_back', None) == session_id:
            return False
        self._external_brought_back = session_id

        dropped_for, dropped = getattr(self, '_dropped_subtitles', None) or (None, [])
        self._dropped_subtitles = None
        if dropped_for == session_id and dropped:
            for index, path in enumerate(dropped):
                self.add_external_subtitle(path, select=index == 0)
            return self._active_external_sid() is not None

        memory = getattr(self, '_file_memory', None) or {}
        path = memory.get('subtitle_file')
        if not path:
            return False
        if self._external_sid_of(path) is None and not os.path.isfile(path):
            logger.info("[EXT-SUBS] the remembered file is gone: %s", path)
            return False
        self.add_external_subtitle(
            path, select=memory.get('subtitle_track_kind') == 'external', asked=False)
        return self._active_external_sid() is not None

    # ------------------------------------------------------- the choice

    def _active_external_sid(self):
        session_id, sid = getattr(self, '_active_external_sub', None) or (None, None)
        return sid if session_id == self._media_session_id else None

    def _choose_external(self, sid):
        self.controls_overlay.select_subtitle(-sid)
        self.change_subtitle_track(-sid)

    def _select_external_subtitle(self, sid):
        """The viewer's choice of a file. `sid` is mpv's track number."""
        track = next((t for t in self._external_subtitle_tracks() if t.get('id') == sid), None)
        if track is None:
            logger.warning("[EXT-SUBS] track %s is no longer there", sid)
            return
        path = track.get('external-filename') or ''
        codec = str(track.get('codec') or '').lower()
        native = bool(self.mvc_mode_active or getattr(self, '_hevc_mode_active', False))

        self._disable_all_subtitle_outputs()
        if native and codec in _OTHER_PICTURES:
            self.controls_overlay.select_subtitle(0)
            self._show_subtitle_problem(
                tr("DVD picture subtitles cannot be shown with this film: "
                   "use an SRT, ASS or SUP file."))
            return

        self._active_external_sub = (self._media_session_id, sid)
        self._remember_for_file(subtitle_track=-sid, subtitle_track_kind='external',
                                subtitle_file=path)
        if not native:
            self.player.sid = sid                   # mpv shows the film and draws them
        elif codec in _BLURAY_PICTURES:
            self._follow_disc_subtitle_depth()
            # The manager will hold this file, no longer a track of the film.
            self._cached_pgs_track_index = None
            self._finish_pgs_load({'session': self._media_session_id,
                                   'file_path': self.current_file_path,
                                   'sup_path': path, 'external': sid})
        else:
            self._follow_disc_subtitle_depth()
            self._activate_text_overlay(sid)
            self._measure_text_depth(path, 0)
        self.show_3d_notification(tr("Subtitles: {basename}", basename=os.path.basename(path)), success=True)

    def _follow_disc_subtitle_depth(self):
        """A 3D Blu-ray says, picture group by picture group, how far in front of
        the screen its subtitles must float to stay clear of the scene. A file
        from elsewhere has no such thing: give it the disc's."""
        offsets = getattr(self, '_bd3d_pg_offset_map', None) or {}
        thread = getattr(self, 'mvc_decoder_thread', None)
        if not offsets or not hasattr(thread, 'set_pg_offset_sequence'):
            return
        thread.set_pg_offset_sequence(next(iter(offsets.values())))
        if not getattr(self, '_pg_depth_connected', False) and hasattr(thread, 'pgDepthChanged'):
            thread.pgDepthChanged.connect(self._on_pg_depth_changed)
            self._pg_depth_connected = True

    def _external_depth_measured(self, disparity):
        """The active file has a depth of its own (one copy per eye): it wins."""
        if self._active_external_sid() is None or not disparity:
            return
        self._external_depth_is_own = True
        for widget in (getattr(self, 'active_mvc_widget', None), *self._display_widgets()):
            if widget is not None and hasattr(widget, 'set_subtitle_depth'):
                widget.set_subtitle_depth(None)


__all__ = ['ExternalSubtitleMixin', 'is_subtitle_file', 'split_dropped', 'SUBTITLE_EXTENSIONS']
