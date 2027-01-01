# -*- coding: utf-8 -*-
"""The "Shutter glasses" output in the player: when it opens, what it is given, when it
steps aside, and the calibration of the glasses.

Like Dual Projector, the output is made when the viewer picks it and closed when they leave
it: without it there is no thread, no graphics device and no USB access. It covers the fast
screen whole; when that is also the player's own screen, the controls live in the picture
(stereo_hud) and the main window's preview is not fed.

It only covers the screen once it has a picture to show there, and it never stays over it
without one: a failure closes it and gives the film back to the main window.
"""

import logging
import random
import time

import numpy as np

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter

from sylc import shutter_policy as policy
from sylc.i18n import tr

logger = logging.getLogger("SyLC3DPlayer")


class ShutterMixin:
    shutter_window = None
    _shutter_shown = False          # it has taken its first picture, and covers the screen
    _shutter_covers = False         # ... which is the player's own
    _shutter_had_front = False      # it has been the window in use
    _shutter_away = False           # minimised: another window of its screen is in use
    _shutter_for_dialog = False     # ... one of the player's own, back when it closes
    _shutter_calibrating = None     # (calibration before, was playing, transfer selector)
    _shutter_calibration = None     # the one being tried
    _shutter_last = None            # the film's last picture, to show it again
    _shutter_timer = None
    _shutter_notice = None
    _shutter_sound_held = False     # the sound follows the screen
    _shutter_views = None           # a blind comparison: which view beats fast, and the one shown

    TEND_MS = 2000
    JOURNAL_S = 15.0

    # ------------------------------------------------------------ open and close
    def _shutter_in_sight(self):
        return self.shutter_window is not None and self._shutter_shown and not self._shutter_away

    def _shutter_say(self, text, success=True):
        """Told where the viewer is looking."""
        self.show_3d_notification(text, success=success)
        logger.log(logging.INFO if success else logging.WARNING, "[SHUTTER] said: %s", text)
        try:
            if self._shutter_notice is None:
                self._shutter_notice = self._make_shutter_notice()
            if self._shutter_in_sight():
                rect = self.shutter_window.screen_in_use.rect
            else:
                rect = policy.window_rect(int(self.winId()))
            self._shutter_notice.tell(text, rect)
        except Exception:
            logger.exception("[SHUTTER] the notice could not be shown")

    def _make_shutter_notice(self):
        from sylc.shutter_output import ShutterNotice
        return ShutterNotice()

    def _make_shutter_window(self, screen):
        from sylc.shutter_output import ShutterOutputWindow
        return ShutterOutputWindow(screen)

    def _set_shutter_enabled(self, enable):
        """Open or close the output; True when it is there afterwards. Idempotent."""
        if not enable:
            self._close_shutter()
            return False
        if self.shutter_window is not None:
            self._configure_shutter_film(self.shutter_window.display_widget)
            return True
        return self._open_shutter()

    def _open_shutter(self):
        own = policy.device_of(int(self.winId()))
        screen = policy.choose_screen(policy.screens(), own) if policy.enabled() else None
        if screen is None:
            self._shutter_say(tr("Shutter glasses need a screen of %d Hz or more") % policy.MIN_SCREEN_HZ,
                              success=False)
            return False
        window = None
        try:
            window = self._make_shutter_window(screen)
            widget = window.display_widget
            self._seed_eye_window_params(widget)
            scale = getattr(self, '_picture_scale', None)
            if scale:
                widget.picture_scale = tuple(scale)
            self.shutter_window = window
            self._configure_shutter_film(widget)
            window.leave_requested.connect(self._leave_shutter)
            window.key_unused.connect(self._on_shutter_key)
            window.covered.connect(self._on_shutter_covered)
            window.uncovered.connect(self._on_shutter_uncovered)
            window.cover()              # in place, and not shown yet
        except Exception:
            logger.exception("[SHUTTER] the output could not be made")
            self.shutter_window = None
            if window is not None:
                try:
                    window.close()
                except Exception:
                    pass
            self._shutter_say(tr("Shutter glasses could not be opened"), success=False)
            return False
        self._shutter_shown = self._shutter_covers = self._shutter_had_front = False
        self._shutter_away = self._shutter_for_dialog = False
        self._shutter_told, self._shutter_told_at = {}, time.monotonic()
        self._shutter_leap, self._shutter_poor, self._shutter_poor_said = None, 0, False
        self._shutter_leap_lacked = False
        self._shutter_sound_held = False
        self._shutter_seen = {}
        self._refresh_subtitle_targets()
        if getattr(self, '_synth3d_active', False):
            self._push_synth3d_to_widgets()
        self._sync_shutter_hud()
        if self._shutter_timer is None:
            self._shutter_timer = QTimer(self)
            self._shutter_timer.timeout.connect(self._shutter_tend)
        if not hasattr(self, '_shutter_focus_timer'):
            # Keep each receiver alive with the player. A temporary bound
            # method passed to singleShot(ms, context, callback) became
            # invalid after the first native dialog in the frozen player.
            self._shutter_focus_timer = QTimer(self, singleShot=True, interval=150)
            self._shutter_focus_timer.timeout.connect(self._shutter_step_aside)
            self._shutter_dialog_timer = QTimer(self, singleShot=True, interval=300)
            self._shutter_dialog_timer.timeout.connect(self._shutter_after_dialog)
            self._shutter_failure_timer = QTimer(self, singleShot=True, interval=0)
            self._shutter_failure_timer.timeout.connect(self._shutter_failed)
        self._shutter_timer.start(self.TEND_MS)
        logger.info("[SHUTTER] output made for %s, %d Hz, %d refreshes for %d beats%s", screen.device, screen.hz,
                    *widget.beat, ", five openings to a picture" if widget.by_opening else "")
        if not getattr(self, 'is_playing', False):
            self._shutter_redeliver()       # paused: no other picture will come
        return True

    def _shutter_redeliver(self):
        """The film's last picture, given to the output again."""
        window = self.shutter_window
        if window is None or self._shutter_last is None:
            return
        left, right, pts = self._shutter_last
        widget = window.display_widget
        widget.due_in_ms = None
        widget.video_time_ms = float(pts) if pts is not None else -1.0
        self._shutter_delivered(widget.set_frame_yuv_views(left, right))

    def _shutter_delivered(self, taken):
        """Right after each delivery. The first picture taken is what covers the screen."""
        window = self.shutter_window
        if window is None:
            return
        if taken is False:
            if getattr(window.display_widget, 'broken', None):
                self._shutter_failure_timer.start()
            return
        if not self._shutter_shown:
            self._shutter_shown = True
            self._shutter_covers = window.screen_in_use.device == policy.device_of(int(self.winId()))
            window.open_on_screen()
            self._sync_shutter_hud()
            logger.info("[SHUTTER] first picture: %s is covered%s", window.screen_in_use.device,
                        ", the player's own screen" if self._shutter_covers else "")

    def _shutter_failed(self):
        window = self.shutter_window
        if window is None:
            return
        logger.error("[SHUTTER] the output stopped: %s", window.display_widget.stats().get('failure'))
        self._leave_shutter()
        self._shutter_say(tr("Shutter glasses stopped — playing in 2D"), success=False)

    def _shutter_picture_to_preview(self):
        """The main window was not fed under the output: what it shows is from before."""
        embedded = getattr(self, 'mvc_embedded_widget', None)
        if embedded is None or self._shutter_last is None:
            return
        left, right, pts = self._shutter_last
        embedded.present_vsync = False
        embedded.video_time_ms = float(pts) if pts is not None else -1.0
        embedded.set_frame_yuv_views(left, right)

    def _configure_shutter_film(self, widget):
        settings = getattr(self, '_app_settings', None) or {}
        widget.set_bright(policy.brighter(settings))
        widget.configure(self.shutter_window.screen_in_use, self._get_effective_video_fps(),
                         policy.Calibration.from_settings(settings), policy.allowed_beats(settings),
                         policy.leap_program(settings),
                         calm=self._shutter_views[self._shutter_views['shown']] if self._shutter_views
                         else policy.calm(settings))

    def _close_shutter(self):
        setup = getattr(self, '_leap_setup', None)
        if setup is not None:
            setup.leave()
        window, self.shutter_window = self.shutter_window, None
        if window is None:
            return
        if self._shutter_timer is not None:
            self._shutter_timer.stop()
        if hasattr(self, '_shutter_focus_timer'):
            self._shutter_focus_timer.stop()
            self._shutter_dialog_timer.stop()
            self._shutter_failure_timer.stop()
        self._shutter_calibrating = None
        self._shutter_shown = False
        self._shutter_covers = self._shutter_away = self._shutter_for_dialog = False
        self._hold_sound_pace(1.0)
        if self._shutter_views is not None:
            logger.info("[SHUTTER] compared: view %s beat 60 times a second, the other 48",
                        'A' if self._shutter_views['A'] else 'B')
            self._shutter_views = None
        for thread in (getattr(self, 'mvc_decoder_thread', None), getattr(self, 'hevc_thread', None)):
            if hasattr(thread, 'set_output_lead'):
                thread.set_output_lead(0.0)
        try:
            stats = window.display_widget.stats()
            if stats:
                logger.info("[SHUTTER] whole session: %s", policy.journal_line(stats))
            window.close()
        except Exception:
            logger.exception("[SHUTTER] closing the output failed")
        window.deleteLater()
        self._refresh_subtitle_targets()
        self._sync_shutter_hud()
        logger.info("[SHUTTER] output closed")

    def _sync_shutter_hud(self):
        overlay = getattr(self, 'controls_overlay', None)
        if hasattr(overlay, 'set_shutter_active'):
            overlay.set_shutter_active(self.shutter_window is not None,
                                       bright=policy.brighter(getattr(self, '_app_settings', None)),
                                       calm=policy.calm(getattr(self, '_app_settings', None)))
        setup = getattr(self, '_leap_setup', None)
        if setup is not None:
            setup.sync_actions()
        hud = getattr(self, 'stereo_hud', None)
        if hud is not None:
            hud.sync(force=True)

    def _leave_shutter(self):
        """F or Escape: 3D goes off, the film goes on in the main window."""
        if self._shutter_calibrating is not None:
            self._end_glasses_calibration(keep=False)
        self.is_3d_enabled = False
        if getattr(self, '_synth3d_active', False):
            # As when the frame-packed window is closed: the main window would show the
            # warped eye. Not a choice about this title.
            self.toggle_synth3d(False, remember=False)
        self.configure_3d_output(False, self.current_stereo_mode)
        self._set_shutter_enabled(False)
        self._shutter_picture_to_preview()
        self._update_3d_button_state()
        self.activateWindow()

    def _enter_shutter(self):
        """The presentation "Shutter glasses" of a film the native decoder plays. False
        when the output is not there: 3D is then off and the film in the main window."""
        framepack = getattr(self, 'framepacking_window', None)
        embedded = getattr(self, 'mvc_embedded_widget', None)
        if framepack is not None and framepack.isVisible():
            framepack.hide()
        if embedded is not None:
            embedded.set_stereo_mode('2d')
            self.video_stack.setCurrentWidget(embedded)
        target = embedded
        opened = self._set_shutter_enabled(True)
        if opened:
            target = self.shutter_window.display_widget
        self.is_3d_enabled = opened
        self.active_mvc_widget = target
        thread = getattr(self, 'mvc_decoder_thread', None)
        if thread is not None and not getattr(self, '_hevc_mode_active', False):
            thread.set_display_widget(target)
        self._refresh_subtitle_targets()
        self._update_3d_button_state()
        if opened:
            self.show_3d_notification(tr("3D Mode: Shutter glasses"), success=True)
        return opened

    def _shutter_film_over(self):
        """Another film, stop, or the end: the output closes and nothing is kept."""
        self._set_shutter_enabled(False)
        self._shutter_last = None

    def _shutter_recall(self):
        """An HEVC film starts on its detected layout, whatever was remembered for it: the
        viewer's choice of this output is put back once it is loaded."""
        remembered = (getattr(self, '_file_memory', None) or {}).get('stereo_mode')
        if (remembered != policy.MODE or self.current_stereo_mode == policy.MODE
                or not getattr(self, '_hevc_mode_active', False) or not policy.available()):
            return
        combo = self.controls_overlay.stereo_mode_combo
        index = combo.findText(policy.LABEL)
        if index < 0:
            return
        self.current_stereo_mode = policy.MODE
        combo.blockSignals(True)
        combo.setCurrentIndex(index)
        combo.blockSignals(False)

    # -------------------------------------------------------------- each picture
    def _shutter_external(self):
        """On a screen the player itself is not on: its own bar stays in the main window."""
        return self._shutter_in_sight() and not self._shutter_covers

    def _shutter_lead(self):
        """The decoder at work and how early it is asked to be."""
        hevc = bool(getattr(self, '_hevc_mode_active', False))
        return (getattr(self, 'hevc_thread' if hevc else 'mvc_decoder_thread', None),
                policy.lead_ms('hevc' if hevc else 'mvc', bool(getattr(self, '_synth3d_active', False)),
                               policy.picture_ms(self._get_effective_video_fps())))

    def _stage_shutter_picture(self, left_planes, right_planes, video_time_ms):
        """Right before a picture is delivered to the output: when its sound is heard.
        False: the output does not take it (calibration card, put away)."""
        if self._shutter_calibrating is not None or self._shutter_away:
            return False
        thread, lead_ms = self._shutter_lead()
        # A decoder may have been started again since: told at every picture, at no cost.
        if hasattr(thread, 'set_output_lead'):
            thread.set_output_lead(lead_ms / 1000.0)
        due = None
        if getattr(self, 'is_playing', False) and video_time_ms is not None and video_time_ms >= 0.0:
            heard = thread.heard_in_ms(video_time_ms) if hasattr(thread, 'heard_in_ms') else None
            # A little late is told as it is. Without a sound to go by, or while it is still
            # far (the start, after a seek): the picture's own arrival, which the decoder paces.
            due = heard if heard is not None and abs(heard) <= 200.0 else lead_ms
        self.shutter_window.display_widget.due_in_ms = due
        return True

    def _shutter_notify_seek(self):
        if self.shutter_window is not None:
            self.shutter_window.display_widget.forget_pairs()

    # -------------------------------------------------------------- how it goes
    def _shutter_tend(self):
        window = self.shutter_window
        if window is None:
            return
        now = window.display_widget.stats()
        if now.get('failed'):
            self._shutter_failed()
            return
        if self._shutter_in_sight():
            self._shutter_step_aside()      # a window Windows did not tell us about
        if not self._shutter_in_sight() or not now:
            return
        covers = window.screen_in_use.device == policy.device_of(int(self.winId()))
        if covers != self._shutter_covers:
            self._shutter_covers = covers       # the player was moved to the other screen
            self._sync_shutter_hud()
        # Not under the calibration card, which would be lost: right after it.
        if self._shutter_calibrating is None and window.display_widget.follow_display():
            logger.info("[SHUTTER] Windows' HDR or its brightness has changed: the output follows")
            if not getattr(self, 'is_playing', False):
                self._shutter_redeliver()       # paused: no other picture will come
        window.set_row_short(now.get('row_short'))
        if now.get('row_short') and not self._shutter_poor_said:
            # Measured on the author's screen: 95 % of the pictures on time with it, 99.97 %
            # without. The card has nothing to do with it.
            self._shutter_poor_said = True
            self._shutter_say(policy.G_SYNC_SAYS, success=False)
        leap = now.get('leap')
        setup = getattr(self, '_leap_setup', None)
        if setup is not None and self._shutter_calibrating is None:
            setup.observe(leap)
        if leap != self._shutter_leap:
            self._shutter_leap = leap
            logger.info("[SHUTTER] Leap Motion: %s", leap)
            message = policy.leap_message(leap)
            if setup is not None and (setup.writing or leap == 'unprepared'):
                message = None
                self._shutter_leap_lacked = True
            # That all is well is only news after trouble.
            if message and (leap != 'beating' or self._shutter_leap_lacked):
                self._shutter_say(message, success=leap == 'beating')
            if message:
                self._shutter_leap_lacked = leap != 'beating'
        self._shutter_lead_the_sound(now)
        straight = str(now.get('way', '')).startswith('straight')     # composed, it misses some all the time
        for slip in (now.get('slipped') or ()) if straight else ():
            logger.info("[SHUTTER] %s", policy.slip_line(slip))
        share = policy.on_time_share(now, self._shutter_seen)
        self._shutter_seen = now
        # Five looks in a row: ten seconds.
        self._shutter_poor = self._shutter_poor + 1 if share is not None and share < 0.98 else 0
        if self._shutter_poor >= 5 and not self._shutter_poor_said:
            self._shutter_poor_said = True
            logger.warning("[SHUTTER] only %.1f %% of the pictures are on time", 100.0 * share)
            self._shutter_say(tr("The graphics card is too busy for steady relief"), success=False)
        if time.monotonic() - self._shutter_told_at >= self.JOURNAL_S:
            logger.info("[SHUTTER] %s", policy.journal_line(now, self._shutter_told))
            self._shutter_told, self._shutter_told_at = now, time.monotonic()

    def _shutter_lead_the_sound(self, now):
        """The screen gives the film its pace and the sound follows it, a thousandth faster for
        a film of 23.976: each picture then lasts exactly as long as the others, for ever."""
        if not getattr(self, 'is_playing', False):
            return
        pace = self.shutter_window.display_widget.sound_pace(now)
        held = bool(self._hold_sound_pace(1.0 if pace is None else pace)) and pace is not None
        if held != self._shutter_sound_held:
            self._shutter_sound_held = held
            logger.info("[SHUTTER] the sound %s", "follows the screen, at %.5f" % pace if held else "keeps its own pace")

    # ------------------------------------------------- in front, or out of the way
    def _on_shutter_covered(self):
        # Windows names the new front window a moment after this one has lost it.
        setup = getattr(self, '_leap_setup', None)
        if setup is not None and (setup.dialog is not None or getattr(setup, 'finishing', False)):
            return
        if self.shutter_window is not None and hasattr(self, '_shutter_focus_timer'):
            self._shutter_focus_timer.start()

    def _shutter_step_aside(self):
        setup = getattr(self, '_leap_setup', None)
        if setup is not None and (setup.dialog is not None or getattr(setup, 'finishing', False)):
            return  # the player's own modal warning is above this output
        window = self.shutter_window
        if not self._shutter_in_sight():
            return
        front = policy.foreground()
        if front is None:
            return
        if front.hwnd == int(window.winId()):
            self._shutter_had_front = True
            return
        if not self._shutter_had_front and front.hwnd == int(self.winId()):
            window.activateWindow()     # Windows left the keyboard to the main window
            return
        if front.device != window.screen_in_use.device:
            return                      # another screen: the film goes on, like any fullscreen
        if self._shutter_calibrating is not None:
            self._end_glasses_calibration(keep=False, resume=False)
        self._shutter_away = True
        self._shutter_covers = False        # the main window is in sight, and fed, again
        self._shutter_for_dialog = bool(front.ours and front.hwnd != int(self.winId()))
        if getattr(self, 'is_playing', False):
            self.toggle_play()
        window.display_widget.suspend()
        window.showMinimized()
        self._shutter_picture_to_preview()
        self._sync_shutter_hud()
        logger.info("[SHUTTER] %s is in front: the output steps aside, paused",
                    "a dialog of the player" if self._shutter_for_dialog else "another window")
        if self._shutter_for_dialog:
            self._shutter_dialog_timer.start()

    def _shutter_after_dialog(self):
        window = self.shutter_window
        if window is None or not self._shutter_away or not self._shutter_for_dialog:
            return
        front = policy.foreground()
        if front is not None and front.hwnd == int(self.winId()):
            self._shutter_come_back()
            window.activateWindow()
        elif front is None or front.ours:
            self._shutter_dialog_timer.start()
        else:
            self._shutter_for_dialog = False    # gone elsewhere: back when asked for

    def _on_shutter_uncovered(self):
        self._shutter_had_front = True
        if self._shutter_away and self.shutter_window is not None:
            self._shutter_come_back()

    def _shutter_come_back(self):
        window = self.shutter_window
        self._shutter_away = self._shutter_for_dialog = False
        self._shutter_covers = window.screen_in_use.device == policy.device_of(int(self.winId()))
        if window.isMinimized():
            window.showNormal()
        window.cover()
        window.display_widget.follow_display()      # Windows' HDR may have been switched meanwhile
        window.display_widget.show_again()
        if not getattr(self, 'is_playing', False):
            self._shutter_redeliver()       # the film may have moved in the main window
        self._sync_shutter_hud()
        logger.info("[SHUTTER] the output is back")

    def _on_shutter_key(self, event):
        if self._shutter_calibrating is not None:
            self._on_calibration_key(event)
        elif policy.comparing() and event.key() == Qt.Key.Key_B:
            self._shutter_next_view()
        else:
            self.keyPressEvent(event)

    def _shutter_next_view(self):
        """Trials (SYLC_SHUTTER_COMPARE=1): 48 and 60 beats under two names drawn by lot. The
        viewer is told the name only, the journal the rest once the output is closed."""
        if self._shutter_views is None:
            fast = random.random() < 0.5
            self._shutter_views = {'A': fast, 'B': not fast, 'shown': 'B'}
        self._shutter_views['shown'] = 'B' if self._shutter_views['shown'] == 'A' else 'A'
        self._configure_shutter_film(self.shutter_window.display_widget)
        if not getattr(self, 'is_playing', False):
            self._shutter_redeliver()
        self._shutter_say(tr("View %s") % self._shutter_views['shown'])

    # --------------------------------------------------------------------- light
    def set_glasses_bright(self, bright):
        """Menu: an SDR film given back the light the lenses take, or not."""
        self._app_settings['shutter_brighter'] = bool(bright)
        self._save_app_settings()
        logger.info("[SHUTTER] brighter picture: %s", 'on' if bright else 'off')
        window = self.shutter_window
        if window is None:
            return
        widget = window.display_widget
        changed = widget.set_bright(bright)
        if bright and not widget.can_brighten:
            self._shutter_say(policy.NO_RESERVE_SAYS, success=False)
        if (changed and self._shutter_in_sight() and self._shutter_calibrating is None
                and not getattr(self, 'is_playing', False)):
            self._shutter_redeliver()           # paused: no other picture will come

    def set_glasses_calm(self, calm):
        """Menu: glasses that beat as fast as the film allows, for less flicker, or not."""
        self._app_settings['shutter_calm'] = bool(calm)
        self._save_app_settings()
        logger.info("[SHUTTER] less flicker: %s", 'on' if calm else 'off')
        window = self.shutter_window
        if window is None:
            return
        self._configure_shutter_film(window.display_widget)
        if (self._shutter_in_sight() and self._shutter_calibrating is None
                and not getattr(self, 'is_playing', False)):
            self._shutter_redeliver()           # paused: no other picture will come

    # --------------------------------------------------------------- calibration
    def start_glasses_calibration(self):
        """White for the left eye, black for the right. With one eye shut, the offset is
        right when each eye sees its own field only, without grey or flicker."""
        if not self._shutter_in_sight() or self._shutter_calibrating is not None:
            return
        widget = self.shutter_window.display_widget
        if getattr(widget, 'synth3d_enabled', False):
            self._shutter_say(tr("Calibrate the glasses with a real 3D film"), success=False)
            return
        playing = bool(getattr(self, 'is_playing', False))
        before = policy.Calibration.from_settings(getattr(self, '_app_settings', None))
        self._shutter_calibrating = (before, playing, widget.transfer_sel)
        self._shutter_calibration = before
        self.shutter_window.calibrating = True
        if playing:
            self.toggle_play()
        self._sync_shutter_hud()
        self._draw_calibration_card()
        logger.info("[SHUTTER] calibration begins at %+.1f ms, eyes %s", before.offset_ms,
                    'swapped' if before.swap_eyes else 'straight')

    def _draw_calibration_card(self):
        widget = self.shutter_window.display_widget
        width, height = getattr(widget, '_last_eye_size', None) or (1920, 1080)
        width, height = max(2, width - width % 2), max(2, height - height % 2)
        grey = np.full((height // 2, width // 2), 128, np.uint8)
        white, black = (np.full((height, width), level, np.uint8) for level in (235, 16))
        widget.transfer_sel = 0             # the card is not the film: no HDR conversion
        text = self._calibration_label(policy.calibration_text(self._shutter_calibration))
        tall = 0.10
        wide = min(0.9, tall * text.shape[1] / text.shape[0] * height / width)
        widget.set_hud(text, (1.0 - wide) / 2, 0.82, wide, tall, 0.0)
        widget.due_in_ms = None
        widget.set_frame_yuv_views((white, grey, grey), (black, grey, grey))

    @staticmethod
    def _calibration_label(title):
        image = QImage(1100, 130, QImage.Format.Format_RGBA8888)
        image.fill(QColor(16, 18, 24, 235))
        painter = QPainter(image)
        try:
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            painter.setPen(QColor(240, 242, 248))
            for text, size, top, tall in ((title, 40, 12, 56), (policy.CALIBRATION_HELP, 25, 74, 42)):
                font = QFont("Segoe UI")
                font.setPixelSize(size)
                painter.setFont(font)
                painter.drawText(QRectF(0, top, image.width(), tall), Qt.AlignmentFlag.AlignCenter, text)
        finally:
            painter.end()
        rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
        return rows[:, :image.width() * 4].reshape(image.height(), image.width(), 4).copy()

    def _on_calibration_key(self, event):
        key = event.key()
        c = self._shutter_calibration
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            c = c.moved(1 if key == Qt.Key.Key_Right else -1)
        elif key == Qt.Key.Key_X:
            c = c.swapped()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._end_glasses_calibration(keep=True)
            return
        elif key in (Qt.Key.Key_Escape, Qt.Key.Key_F):
            self._end_glasses_calibration(keep=False)
            return
        else:
            return
        self._shutter_calibration = c
        self.shutter_window.display_widget.apply_calibration(c)
        self._draw_calibration_card()

    def _end_glasses_calibration(self, keep, resume=True):
        if self._shutter_calibrating is None or self.shutter_window is None:
            return
        before, playing, transfer = self._shutter_calibrating
        self._shutter_calibrating = None
        self.shutter_window.calibrating = False
        widget = self.shutter_window.display_widget
        c = self._shutter_calibration if keep else before
        widget.apply_calibration(c)
        if keep:
            c.into_settings(self._app_settings)
            self._save_app_settings()
        logger.info("[SHUTTER] calibration %s: %+.1f ms, eyes %s", 'kept' if keep else 'cancelled', c.offset_ms,
                    'swapped' if c.swap_eyes else 'straight')
        widget.transfer_sel = transfer
        widget.clear_hud()
        self._shutter_redeliver()
        self._sync_shutter_hud()
        if playing and resume and not getattr(self, 'is_playing', False):
            self.toggle_play()


__all__ = ['ShutterMixin']
