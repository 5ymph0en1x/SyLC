# -*- coding: utf-8 -*-
"""The range bar in the player (export-range lot 6).

"Export a range…" opens a row above the timeline (sylc.range_bar.RangeRow)
and two handles on it. A mark holds the timestamp of the picture the player
shows (shown_picture_time), never a free time: moving a mark moves the film
(in pause: lot 5's exact picture), then the mark takes the picture shown.
Keys while the bar is open: I / O set a mark on the picture shown, arrows move
the last mark touched by a picture (Shift: a second; Direct copy: a cut
point), Enter exports, Esc closes. The bar closes on export, on a new film, on
stop and on close; it keeps the control bar shown while open.

While a mark's picture is on its way (a disc seeks for seconds) Export stays
available: clicked then, it starts once the picture is there; a gesture made
meanwhile cancels it. One picture is on its way at a time: a gesture on the
other mark is served after it, and keeps the first mark's move. On the native
paths the player says when it is done (pause_show_busy): the mark takes the
picture it landed on, even when that is not the time asked (the end of a disc
whose stream stops before the duration it announces)."""

import logging
import threading

from PySide6.QtCore import QEvent, QObject, Qt, QTimer

from sylc.export_range_marks import RangeMarks, progress_label
from sylc.i18n import tr

logger = logging.getLogger(__name__)

_WHY_HDR_CHECK = tr('Checking whether this source is HDR…')
_WHY_HDR_UNREAD = tr('Could not tell whether this source is HDR')
# HDR export (lot 1): an HDR source is exported in HDR or in SDR
_WHY_COPY_HDR = tr('A copy keeps the picture as it is (HDR)')
_WHY_NVENC = tr('Keeping HDR when re-encoding needs an NVIDIA GPU that encodes two-view HEVC in 10 bits')
_WHY_NVENC_CHECK = tr('Checking whether this GPU can re-encode in HDR…')
_WHY_SDR_OFF = tr('The conversion to SDR is turned off (SYLC_EXPORT_SDR_GPU=0)')
_WHY_HDR_OFF = tr('Re-encoding in HDR is turned off (SYLC_EXPORT_HDR=0)')
_WHY_SWAP = tr('The eye order must be swapped: only a re-encode can do that')
_WHY_POINTS = tr('The cut points of this file cannot be read')
_WHY_LOADING = tr('Reading the cut points of this file…')
_WHY_ARMED = tr('Export starts as soon as the picture of the mark is shown')
_POLL_MS = 60
_POLL_LIMIT = 200           # 12 s: a backward seek on a disc can take seconds
_GIVE_UP_POLLS = 17         # ~1 s: the player is done and shows no picture at all



def nvenc_why(answer):
    """Why HDR cannot be re-encoded here, or None: the switch first (an
    NVIDIA machine with SYLC_EXPORT_HDR=0 is not told it lacks a GPU), then
    the probe's answer -- None while it has not come (_WHY_NVENC_CHECK)."""
    from sylc import nvenc_mvhevc as nv
    if not nv.allowed():
        return _WHY_HDR_OFF
    if answer is None:
        return _WHY_NVENC_CHECK
    return None if answer[0] else _WHY_NVENC

class _RangeKeys(QObject):
    """Keys typed while the control bar window has the keyboard (it is a
    top-level window of its own): the range bar's go to the range bar."""

    def __init__(self, host):
        super().__init__()
        self._host = host

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress and self._host.range_bar_key(event):
            event.accept()
            return True
        return False


class RangeBarMixin:
    _range = None               # RangeMarks while the bar is open
    _range_row = None           # the RangeRow of the control bar
    _range_points = None        # CutPoints of an MV-HEVC source (Direct copy)
    _range_points_path = None
    _range_index_cancel = None
    _range_hdr_cancel = None
    _range_hdr_known = None     # path -> True / False, once ffprobe has said
    _range_pictures = False     # the HDR | SDR pair is offered (an HDR source)
    _range_nvenc = None         # (ok, why) of the NVENC two-view 10-bit check, once answered
    _range_nvenc_pending = False
    _range_confirmed = None
    _range_pending = None       # a mark waiting for its picture: [which, target, before, seen, polls]
    _range_queued = None        # the other mark's picture, asked once that one is there: (which, target)
    _range_goto_queued = None   # a pill clicked meanwhile: its picture is shown after the wait
    _range_export_armed = False # Export clicked during a wait: starts once the picture is there
    _range_timer = None
    _range_key_filter = None

    # ---- installation (once, after the control bar exists) ----------------
    def _install_range_bar(self):
        overlay = self.controls_overlay
        overlay.export_range_requested.connect(self.open_range_bar)
        slider = overlay.time_slider
        slider.range_handle_moved.connect(self._range_handle_moved)
        slider.range_handle_released.connect(self._range_handle_released)
        try:
            from sylc.framepacking_window_d3d11 import _BorderlessOutputWindow
            _BorderlessOutputWindow.key_hook = self.range_bar_key   # 3D output windows
        except Exception:
            pass

    def _ensure_range_row(self):
        if self._range_row is None:
            from sylc.range_bar import RangeRow
            row = RangeRow()
            self.controls_overlay.layout().insertWidget(0, row)
            row.hide()
            row.in_clicked.connect(lambda: self._range_goto('in'))
            row.out_clicked.connect(lambda: self._range_goto('out'))
            row.mode_changed.connect(self._range_mode_changed)
            row.picture_changed.connect(self._range_picture_changed)
            row.export_clicked.connect(self._range_export)
            row.close_clicked.connect(self.close_range_bar)
            self._range_row = row
            self._range_key_filter = _RangeKeys(self)
            row.window().installEventFilter(self._range_key_filter)
        return self._range_row

    # ---- source facts (overridable) ----------------------------------------
    def _range_source_is_hdr(self, desc):
        """True / False when what is already loaded tells; None when it does
        not (then the bar asks ffprobe off the GUI thread, _range_check_hdr).
        A transfer read by our decoder, or the analysis's ffprobe answer for
        the picture stream of any codec -- even an empty one, which the
        exporter reads as SDR too -- tells. An analysis that only looked at
        HEVC streams (`hevc_transfer` alone, None) does not tell for an H.264
        file: then the bar asks (HDR export lot 2, review)."""
        from sylc.mvhevc_exporter import _hdr_transfer
        info = getattr(self, 'video_3d_info', None) or {}
        native = getattr(getattr(self, 'hevc_media_info', None), 'color_trc', None)
        if any(_hdr_transfer({'src_transfer': token})
               for token in (native, info.get('video_transfer'), info.get('hevc_transfer'))):
            return True
        known = (self._range_hdr_known or {}).get(desc.get('path'))
        if known is not None:
            return known
        if native or 'video_transfer' in info or info.get('hevc_transfer'):
            return False
        return None

    def _range_eye_swap(self, desc):
        from sylc.stereo_eye_order import effective_view_swap
        try:
            return bool(effective_view_swap(desc.get('eye_order'), desc.get('swap_eyes'), None))
        except Exception:
            return False

    def _range_load_points(self, path, done):
        """Cut points read off the GUI thread; done(points or None) on it."""
        cancel = self._range_index_cancel
        owner = self.controls_overlay_owner()

        def work():
            try:
                from sylc.export_range_copy import Cancelled, copy_cut_points

                def check_cancel():
                    if cancel.is_set():
                        raise Cancelled()

                pts = copy_cut_points(path, check_cancel=check_cancel)
            except Exception as e:
                if cancel.is_set():
                    return
                logger.info('[RANGE] cut points of %s not readable: %s', path, e)
                pts = None
            if not cancel.is_set():
                try:
                    QTimer.singleShot(0, owner, lambda: done(pts))
                except RuntimeError:
                    pass  # The Qt owner was destroyed during shutdown.

        threading.Thread(target=work, name='range-cut-points', daemon=True).start()

    def _range_load_hdr(self, path, done):
        """Whether the source is HDR, read off the GUI thread (ffprobe waits
        as long as a drive that stopped answering); done(True / False, or
        None when it cannot be read) on it."""
        cancel = self._range_hdr_cancel
        owner = self.controls_overlay_owner()

        def work():
            try:
                from sylc.mvhevc_exporter import _hdr_transfer, probe_metadata
                hdr = _hdr_transfer(probe_metadata(path)) is not None
            except Exception as e:
                logger.info('[RANGE] HDR status of %s not readable: %s', path, e)
                hdr = None
            if not cancel.is_set():
                try:
                    QTimer.singleShot(0, owner, lambda: done(hdr))
                except RuntimeError:
                    pass  # The Qt owner was destroyed during shutdown.

        threading.Thread(target=work, name='range-hdr-check', daemon=True).start()

    def _range_check_hdr(self, path):
        cancel = self._range_hdr_cancel = threading.Event()

        def checked(hdr):
            if self._range_hdr_cancel is not cancel or self._range is None:
                return                          # a closed bar's answer
            self._range_hdr_cancel = None
            if hdr is not None:
                if self._range_hdr_known is None:
                    self._range_hdr_known = {}
                self._range_hdr_known[path] = hdr
            for mode in ('quality', 'fast'):
                if self._range_disabled.get(mode) == _WHY_HDR_CHECK:
                    if hdr is None:
                        self._range_disabled[mode] = _WHY_HDR_UNREAD
                    else:
                        del self._range_disabled[mode]
            if hdr:
                self._range_pictures = True
                self._range_row.set_pictures(True, 'hdr', {})
                self._range_check_nvenc()
            self._range_apply()

        self._range_load_hdr(path, checked)

    def _range_load_nvenc(self, done):
        """Whether NVENC can re-encode two views in 10 bits here, asked off
        the GUI thread (the tool's probe opens a GPU session); done((ok, why))."""
        owner = self.controls_overlay_owner()

        def work():
            from sylc import nvenc_mvhevc as nv
            if nv.allowed():
                res = nv.available()
            else:
                res = (False, tr('re-encoding in HDR is turned off ({setting}=0)', setting=nv.ENV))
            try:
                QTimer.singleShot(0, owner, lambda: done(res))
            except RuntimeError:
                pass  # The Qt owner was destroyed during shutdown.

        threading.Thread(target=work, name='range-nvenc-check', daemon=True).start()

    def _range_check_nvenc(self):
        if self._range_nvenc is not None or self._range_nvenc_pending:
            return
        self._range_nvenc_pending = True

        def answered(res):
            self._range_nvenc_pending = False
            self._range_nvenc = tuple(res)
            self._range_apply()

        self._range_load_nvenc(answered)

    # ---- HDR or SDR (HDR export, lots 1 and 2) -----------------------------------
    def _range_picture_disabled(self):
        """picture -> why. A source with no copy (side by side / top-bottom,
        lot 2) keeps HDR only by re-encoding it: HDR is greyed when NVENC
        cannot, and SDR is chosen in its place."""
        if 'copy' in (self._range_offered or ()):
            return {}
        why = nvenc_why(self._range_nvenc)
        return {'hdr': why} if why and why != _WHY_NVENC_CHECK else {}

    def _range_effective_disabled(self):
        """mode -> why, from the source (eye swap, cut points, HDR status) and
        from the picture chosen for an HDR source."""
        d = dict(self._range_disabled or {})
        if not self._range_pictures or self._range_row is None:
            return d
        if self._range_row.picture() == 'sdr':
            from sylc.export_sdr import gpu_allowed
            d.setdefault('copy', _WHY_COPY_HDR)
            # MV-HEVC has no other way to SDR; a packed source falls back on
            # the ffmpeg chain (SYLC_EXPORT_SDR_GPU=0, lot 2)
            if not gpu_allowed() and (self._range_desc or {}).get('kind') == 'mvhevc':
                d.setdefault('quality', _WHY_SDR_OFF)
                d.setdefault('fast', _WHY_SDR_OFF)
        else:
            why = nvenc_why(self._range_nvenc)
            if why:
                d.setdefault('quality', why)
                d.setdefault('fast', why)
        return d

    def _range_apply(self):
        """Show the modes as the source and the picture allow; a mode that
        became unavailable gives its place to the first one still offered."""
        if self._range is None or self._range_row is None:
            return
        if self._range_pictures:
            greyed = self._range_picture_disabled()
            picture = self._range_row.picture() or 'hdr'
            if picture in greyed:
                picture = next((p for p in ('hdr', 'sdr') if p not in greyed), picture)
            self._range_row.set_pictures(True, picture, greyed)
        eff = self._range_effective_disabled()
        mode = self._range_row.mode() or self._range.mode
        if mode in eff:
            alt = next((m for m in ('quality', 'fast', 'copy')
                        if m in self._range_offered and m not in eff), None)
            if alt is not None and alt != mode:
                self._range_row.set_modes(self._range_offered, alt, eff)
                self._range_mode_changed(alt)
                return
        self._range_row.set_modes(self._range_offered, mode, eff)
        self._range_update_export()

    def _range_picture_changed(self, picture):
        if self._range is not None:
            self._range_apply()

    def controls_overlay_owner(self):
        return self if hasattr(self, 'metaObject') else self.overlay_widget

    # ---- open / close -------------------------------------------------------
    def range_bar_open(self):
        return self._range is not None

    def open_range_bar(self):
        job = getattr(self, '_export_job', None)
        if job is not None and job.isRunning():
            return False
        desc = self._current_export_source_desc()
        if not desc:
            return False
        if self._range is not None:
            if self._range_desc == desc:
                return True
            self.close_range_bar()
        info = getattr(self, 'video_3d_info', None) or {}
        duration = float(info.get('duration') or 0.0) or self.controls_overlay.time_slider.maximum() / 1000.0
        fps = float(info.get('fps') or 0.0) or 24000 / 1001
        mvhevc = desc.get('kind') == 'mvhevc'
        offered = ['copy', 'quality', 'fast'] if mvhevc else ['quality', 'fast']
        disabled = {}
        if mvhevc and self._range_eye_swap(desc):
            disabled['copy'] = _WHY_SWAP
        # HDR or SDR: MV-HEVC (lot 1), side by side / top-bottom (lot 2),
        # 2D->3D (lot 3)
        pictured = desc.get('kind') in ('mvhevc', 'packed', 'synth3d')
        hdr = self._range_source_is_hdr(desc) if pictured else False
        if hdr is None:
            disabled['quality'] = disabled['fast'] = _WHY_HDR_CHECK
        self._range_pictures = bool(hdr)     # HDR or SDR, HDR first
        mode = 'copy' if mvhevc and 'copy' not in disabled else 'quality'
        if mode in disabled:            # nothing offered at all
            mode = next((m for m in offered if m not in disabled), mode)
        self._range_desc, self._range_offered, self._range_disabled = desc, offered, disabled
        self._range_pending = self._range_queued = self._range_goto_queued = None
        self._range_export_armed = False
        self._range = RangeMarks(duration, 1.0 / fps, 'quality')
        t = self.shown_picture_time()
        self._range.open_at(t if t is not None else 0.0)
        row = self._ensure_range_row()
        row.set_pictures(self._range_pictures, 'hdr', {})
        row.set_modes(offered, mode, self._range_effective_disabled())
        row.show()
        self._range_mode_changed(mode)
        self._range_refresh()
        self._range_geometry()
        self._range_update_export()
        if hdr is None:
            self._range_check_hdr(desc['path'])
        if self._range_pictures:
            self._range_check_nvenc()
        self._range_apply()
        return True

    def close_range_bar(self):
        if self._range is None:
            return
        if self._range_index_cancel is not None:
            self._range_index_cancel.set()
            self._range_index_cancel = None
        if self._range_hdr_cancel is not None:
            self._range_hdr_cancel.set()
            self._range_hdr_cancel = None
        self._range_points = self._range_points_path = None
        self._range_confirmed = None
        self._range_pictures = False
        self._range = None
        self._range_pending = self._range_queued = self._range_goto_queued = None
        self._range_export_armed = False
        if self._range_timer is not None:
            self._range_timer.stop()
        if self._range_row is not None:
            self._range_row.hide()
        self.controls_overlay.time_slider.clear_range_marks()
        self._range_geometry()

    def _range_geometry(self):
        update = getattr(self, '_update_overlays_geometry', None)
        if update is not None:
            try:
                update()
            except Exception:
                pass
        show = getattr(self, 'show_controls', None)
        if show is not None and self._range is not None:
            try:
                show()
            except Exception:
                pass

    def _range_refresh(self):
        m = self._range
        if m is None:
            return
        self._range_row.set_marks(m.start_s, m.out_s)
        self.controls_overlay.time_slider.set_range_marks(m.start_s, m.end_s)

    # ---- the film follows the marks ----------------------------------------
    def _range_pause(self):
        if getattr(self, 'is_playing', False):
            self.toggle_play()

    def _range_last_picture(self):
        return max(0.0, self._range.duration_s - self._range.frame_s) if self._range else 0.0

    def _range_show(self, t):
        """Show the picture at t (never past the last one: a seek to the end
        of the file would end playback). False when the player shows no exact
        picture in pause (SYLC_PAUSE_EXACT=0): nothing will arrive."""
        self._range_pause()
        return self.pause_show(min(float(t), self._range_last_picture())) is not False

    def _range_show_busy(self):
        """True / False when the player can tell whether the picture asked
        for is still on its way (the native paths), else None."""
        ask = getattr(self, 'pause_show_busy', None)
        if ask is None:
            return None
        try:
            return ask()
        except Exception:
            return None

    def _range_mark_value(self, which):
        return self._range.start_s if which == 'in' else self._range.out_s

    def _range_restore(self):
        """Back to the marks confirmed before the gestures in hand (a picture
        that never came); what was on its way or asked next is dropped."""
        c = self._range_confirmed
        if c is not None:
            m = self._range
            m.start_s, m.end_s, m.last = c
            if m.end_s is not None and m.start_s > m.end_s - m.min_span():
                m.end_s = None          # as set_in: crossed, OUT to the end of the film
        self._range_pending = self._range_confirmed = None
        self._range_queued = self._range_goto_queued = None
        if self._range_timer is not None:
            self._range_timer.stop()

    def _range_reconfirm(self):
        """The marks that hold their picture are the ones to come back to if
        a picture still on its way never comes: only the waiting marks go back."""
        c = self._range_confirmed
        if c is None:
            return
        waiting = {x[0] for x in (self._range_pending, self._range_queued) if x is not None}
        m = self._range
        self._range_confirmed = (c[0] if 'in' in waiting else m.start_s,
                                 c[1] if 'out' in waiting else m.end_s, m.last)

    def _range_disarm(self):
        if self._range_export_armed:
            self._range_export_armed = False
            self._range_update_export()

    def _range_begin_move(self, which):
        """A gesture on a mark: the marks before it are kept to come back to;
        an Export asked during a wait is cancelled (the user is editing). A
        mark whose picture is on its way keeps it (no going back any more)."""
        self._range_disarm()
        if self._range_confirmed is None:
            m = self._range
            self._range_confirmed = (m.start_s, m.end_s, m.last)

    def _range_take(self, which, t):
        (self._range.set_in if which == 'in' else self._range.set_out)(t)
        self._range_refresh()

    def _range_request(self, which, target):
        """Show the mark's picture; the mark takes the picture once it has
        really arrived (not the picture still on screen before it)."""
        target = min(float(target), self._range_last_picture())
        p = self._range_pending
        if p is not None and p[0] != which:
            # the other mark's picture is on its way: this one is asked after
            self._range_queued = (which, target)
            self._range_update_export()
            return
        before = self.shown_picture_time()
        if not self._range_show(target):
            # nothing will be shown: the mark keeps the time asked
            self._range_pending = None
            self._range_settled()
            return
        if before is not None and abs(before - target) <= 0.4 * self._range.frame_s:
            self._range_pending = None
            self._range_take(which, before)
            self._range_settled()
            return
        self._range_pending = [which, target, before, None, 0]
        if self._range_timer is None:
            self._range_timer = QTimer(self.controls_overlay_owner())
            self._range_timer.setInterval(_POLL_MS)
            self._range_timer.timeout.connect(self._range_poll)
        self._range_timer.start()
        self._range_update_export()

    def _range_settled(self):
        """A wait ended (or none was needed): the picture queued for the other
        mark is asked; with nothing left on its way, a pill clicked meanwhile
        shows its picture and an Export asked meanwhile starts."""
        self._range_reconfirm()
        if self._range_pending is None and self._range_queued is not None:
            which, target = self._range_queued
            self._range_queued = None
            self._range_request(which, target)
            return                      # (re-entered once that one is served)
        if self._range_pending is not None:
            self._range_update_export()
            return
        if self._range_timer is not None:
            self._range_timer.stop()
        self._range_confirmed = None
        goto, self._range_goto_queued = self._range_goto_queued, None
        if goto is not None:
            self._range_show(self._range_mark_value(goto))
        if self._range_export_armed:
            self._range_export_armed = False
            self._range_update_export()
            self._range_export()
            return
        self._range_update_export()

    def _range_fail(self, target):
        logger.info('[RANGE] picture at %.3f s did not arrive; restoring marks', target)
        armed, self._range_export_armed = self._range_export_armed, False
        self._range_restore()
        self._range_refresh()
        self._range_update_export()
        notify = getattr(self, 'show_3d_notification', None)
        if notify:
            notify(tr('Could not show the requested picture. Previous marks restored; '
                      'nothing was exported.') if armed else
                   tr('Could not show the requested picture. Previous marks restored.'),
                   success=False)

    def _range_poll(self):
        p = self._range_pending
        if p is None or self._range is None:
            if self._range_timer is not None:
                self._range_timer.stop()
            return
        which, target, before, seen, polls = p
        p[4] = polls + 1
        t = self.shown_picture_time()
        frame = self._range.frame_s
        busy = self._range_show_busy()
        # the picture asked for (not the one on screen before it) ...
        near = t is not None and t != before and abs(t - target) <= 0.6 * frame
        # ... or the player is done and shows where it landed
        settled = busy is False and t is not None
        if (near or settled) and seen == t:
            self._range_pending = None
            if abs(min(self._range_mark_value(which), self._range_last_picture())
                   - target) <= 0.6 * frame:
                if not near:
                    logger.info('[RANGE] picture asked at %.3f s landed at %.3f s; '
                                'the mark takes it', target, t)
                self._range_take(which, t)
            # (else a rule of the other mark moved this one meanwhile: the
            # picture is no longer its own)
            self._range_settled()
        elif (busy is False and t is None and p[4] >= _GIVE_UP_POLLS) or p[4] >= _POLL_LIMIT:
            self._range_fail(target)
        else:
            p[3] = t if (near or settled) else None

    def _range_export_block(self):
        """Why Export cannot run now, or None. A mark's picture on its way is
        no reason: Export then starts once it is there (_range_export)."""
        if self._range is None or self._range_row is None:
            return 'closed'
        mode = self._range_row.mode()
        disabled = self._range_effective_disabled()
        if mode in disabled:
            return disabled[mode]
        if mode == 'copy' and self._range_points is None:
            return _WHY_LOADING
        return None

    def _range_update_export(self):
        if self._range_row is None:
            return
        why = self._range_export_block()
        self._range_row.export_button.setEnabled(why is None)
        self._range_row.export_button.setToolTip(
            why or (_WHY_ARMED if self._range_export_armed else ''))

    def _range_align_now(self, which):
        """The mark takes the picture really shown."""
        if self._range is None:
            return
        t = self.shown_picture_time()
        if t is None:
            return
        (self._range.set_in if which == 'in' else self._range.set_out)(t)
        self._range_refresh()


    # ---- gestures -------------------------------------------------------------
    def _range_set_here(self, which):
        t = self.shown_picture_time()
        if t is None or self._range is None:
            return
        p = self._range_pending
        if p is not None and p[0] == which:
            self._range_pending = None      # the key wins: the picture on screen
        if self._range_queued is not None and self._range_queued[0] == which:
            self._range_queued = None
        self._range_begin_move(which)
        self._range_take(which, t)
        if self._range.mode == 'copy' and abs(self._range_mark_value(which) - t) > 1e-6:
            self._range_request(which, self._range_mark_value(which))   # snapped
        else:
            self._range_settled()

    def _range_nudge(self, direction, second=False):
        if self._range is None:
            return
        self._range_begin_move(self._range.last)
        self._range.nudge(direction, second=second)
        which = self._range.last
        self._range_refresh()
        self._range_request(which, self._range_mark_value(which))

    def _range_handle_moved(self, which, t):
        if self._range is None:
            return
        self._range_begin_move(which)
        (self._range.set_in if which == 'in' else self._range.set_out)(t)
        self._range_refresh()
        self._range_request(which, self._range_mark_value(which))

    def _range_handle_released(self, which, t):
        self._range_handle_moved(which, t)

    def _range_goto(self, which):
        if self._range is None:
            return
        p = self._range_pending
        if p is not None or self._range_queued is not None:
            # a mark's picture is on its way: that mark takes it first, then
            # this pill's picture is shown (nothing is thrown back)
            if not (p is not None and p[0] == which and self._range_queued is None):
                self._range_goto_queued = which
            return
        self._range_show(self._range_mark_value(which))

    def _range_resnap(self, mode, points=None):
        """A mode applied to the marks as they are: a mark whose picture is on
        its way keeps its move; one the snapping moved asks its new picture."""
        m = self._range
        m.set_mode(mode, points)
        self._range_refresh()
        last = self._range_last_picture()
        q = self._range_queued
        if q is not None:
            self._range_queued = (q[0], min(self._range_mark_value(q[0]), last))
        p = self._range_pending
        if p is not None:
            new = min(self._range_mark_value(p[0]), last)
            if abs(new - p[1]) > 0.4 * m.frame_s:
                self._range_request(p[0], new)
        self._range_update_export()

    def _range_mode_changed(self, mode):
        if self._range is None:
            return
        self._range_disarm()
        if mode != 'copy':
            self._range_resnap(mode)
            return
        if self._range_points is not None and self._range_points_path == self._range_desc['path']:
            self._range_resnap('copy', self._range_points)
            return
        self._range.mode = 'copy'
        path = self._range_desc['path']
        self._range_update_export()
        if self._range_index_cancel is not None:
            return
        cancel = self._range_index_cancel = threading.Event()

        def loaded(points):
            if self._range_index_cancel is not cancel:
                return
            self._range_index_cancel = None
            if points is None or not points.starts or not points.ends:
                self._range_disabled['copy'] = _WHY_POINTS
                self._range_apply()                 # leaves Direct copy for what is offered
            else:
                self._range_points, self._range_points_path = points, path
                if self._range_row.mode() == 'copy':
                    self._range_resnap('copy', points)
            self._range_refresh()
            self._range_update_export()
        self._range_load_points(path, loaded)

    def _range_export(self):
        m = self._range
        if m is None or self._range_export_block() is not None:
            return
        if self._range_pending is not None or self._range_queued is not None:
            # a mark's picture is on its way: export once it is there
            if not self._range_export_armed:
                self._range_export_armed = True
                self._range_update_export()
                notify = getattr(self, 'show_3d_notification', None)
                if notify:
                    notify(_WHY_ARMED + '.')
            return
        mode = self._range_row.mode() or m.mode
        opts = m.export_opts(mode)
        picture = self._range_row.picture()
        if picture:
            opts['picture'] = picture
        spec = {'opts': opts, 'mode': mode, 'start': m.start_s, 'end': m.out_s,
                'picture': picture, 'label': progress_label(mode, m.start_s, m.out_s)}
        # The bar closes when the export starts -- not when one of its
        # questions (eye order, folder, overwrite) is cancelled.
        if self.start_mvhevc_export(opts['quality'], range_spec=spec):
            self.close_range_bar()

    # ---- keys -------------------------------------------------------------------
    def range_bar_key(self, event):
        """True when the key was the range bar's (only while it is open)."""
        if self._range is None:
            return False
        key = event.key()
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if key == Qt.Key.Key_I:
            self._range_set_here('in')
        elif key == Qt.Key.Key_O:
            self._range_set_here('out')
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self._range_nudge(1 if key == Qt.Key.Key_Right else -1, second=shift)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._range_export()
        elif key == Qt.Key.Key_Escape:
            self.close_range_bar()
        else:
            return False
        return True
