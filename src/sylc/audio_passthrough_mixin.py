# -*- coding: utf-8 -*-
"""Optional audio bitstream passthrough for PlayerWindow's persistent mpv core.

OFF (the default) is byte-for-byte the historical behaviour: no extra mpv
option, no extra observer, no log handler, the VU filter attached once.

ON hands AC-3 / E-AC-3 / DTS(-HD) / TrueHD (incl. Atmos, DTS:X) to the output
untouched, and SyLC keeps the things mpv does not: a refused format is played
as PCM without freezing the picture, the VU meter is re-armed whenever a PCM
output returns, and the volume slider shows that the receiver owns the level. The measured
mpv behaviour behind each of those is documented in sylc.audio_passthrough.
"""

import logging
import time

from sylc.audio_passthrough import (
    ao_option, format_of, is_bitstream_format, is_refusal_message,
    spdif_option, token_for_format,
)

logger = logging.getLogger(__name__)

# Two error lines can describe one refusal; act once.
_REFUSAL_DEBOUNCE_S = 0.5
# Re-selecting the audio track on an audio-only core makes mpv report
# eof-reached=True for an instant (no track selected). That report must not
# stop playback; a genuine EOF is reported again by the native decoder.
_RESELECT_EOF_GUARD_S = 1.0
# Lets the 'aid' observer deliver its initial value after a first attach.
_RESELECT_DELAY_MS = 150


class AudioPassthroughMixin:
    def _init_audio_passthrough(self):
        """Load the persisted preference. Called once from PlayerWindow.__init__."""
        settings = getattr(self, '_app_settings', None) or {}
        self._audio_passthrough = bool(settings.get('audio_passthrough', False))
        # --audio-spdif tokens this session's output turned down.
        self._passthrough_refused = set()
        self._passthrough_bitstream_live = False
        self._passthrough_last_refusal = 0.0
        self._passthrough_eof_guard_until = 0.0
        self._passthrough_aid = None
        self._sync_passthrough_ui()

    # ------------------------------------------------------------- mpv setup
    def _passthrough_mpv_config(self):
        """Extra MPV(...) arguments for a new core; empty while the option is off."""
        if not getattr(self, '_audio_passthrough', False):
            return {}
        config = {
            'audio-spdif': spdif_option(True, self._passthrough_refused),
            # Error level only: a handful of lines per session, never the
            # per-frame traffic. This is how a refused bitstream is noticed.
            'log_handler': self._on_mpv_log_for_passthrough,
            'loglevel': 'error',
        }
        # Never let a refused bitstream reach mpv's fallback audio drivers.
        driver = ao_option(True)
        if driver:
            config['ao'] = driver
        return config

    def _passthrough_attach_if_enabled(self, core):
        """Called once per new core, next to the persistent VU observer."""
        if getattr(self, '_audio_passthrough', False):
            self._passthrough_attach(core)

    def _passthrough_attach(self, core):
        """Observe what the core actually outputs. Idempotent per core."""
        if core is None or getattr(core, '_sylc_passthrough_attached', False):
            return
        core._sylc_passthrough_attached = True
        try:
            core.observe_property(
                'audio-out-params',
                lambda _n, value, c=core: self._emit_mpv_audio(c, 'out', value))
            core.observe_property(
                'aid',
                lambda _n, value, c=core: self._emit_mpv_audio(c, 'aid', value))
            # A core created while the option was off has no log handler yet.
            if getattr(core, '_log_handler', None) is None:
                core._log_handler = self._on_mpv_log_for_passthrough
                core.set_loglevel('error')
        except Exception:
            logger.exception("[AUDIO] could not attach passthrough observers")

    def _passthrough_send(self, core, *command):
        """Queue an mpv command so that it runs on mpv's OWN thread.

        Never core.command() for anything that can close or open the audio
        output. A synchronous command executes on the calling thread -- here
        the GUI thread -- and mpv's WASAPI driver calls CoUninitialize() on
        whichever thread closes the output. Measured in the running player:
        two such closes (a track re-selection, a driver-list change) took the
        GUI thread from its main STA to an implicit MTA, i.e. destroyed Qt's
        COM apartment, and the process then died with an access violation in
        Qt's teardown at exit. Queued commands keep their order and leave
        every output open/close on mpv's thread, where it is balanced.
        """
        try:
            core.command_async(*command, callback=self._passthrough_command_done)
        except Exception:
            logger.exception("[AUDIO] could not queue mpv command %r", command)

    @staticmethod
    def _passthrough_command_done(error, _result):
        """mpv EVENT thread: only a failed command is worth a line."""
        if error:
            logger.warning("[AUDIO] mpv rejected a passthrough command: %s", error)

    def _emit_mpv_audio(self, core, kind, value):
        """mpv EVENT thread -> Qt main thread. Plain emit, no mpv call."""
        try:
            self.mpv_audio_event.emit((core, kind, value))
        except Exception:
            pass  # window going away

    def _on_mpv_log_for_passthrough(self, level, prefix, text):
        """mpv EVENT thread: only recognises the "output refused it" lines."""
        if is_refusal_message(level, prefix, text):
            certain = 'Passthrough format unsupported' in (text or '')
            self._emit_mpv_audio(None, 'refused', certain)

    # ---------------------------------------------------------- GUI thread
    def _dispatch_mpv_audio(self, payload):
        core, kind, value = payload
        live = getattr(self, 'player', None)
        if getattr(self, '_app_closing', False) or live is None:
            return
        if core is not None and core is not live:
            return
        if kind == 'aid':
            self._passthrough_aid = (
                value if isinstance(value, int) and not isinstance(value, bool)
                else None)
        elif kind == 'out':
            self._on_audio_output_changed(live, format_of(value))
        elif kind == 'refused':
            self._handle_passthrough_refusal(live, certain=bool(value))

    def _on_audio_output_changed(self, core, fmt):
        bitstream = is_bitstream_format(fmt)
        if bitstream != self._passthrough_bitstream_live:
            self._passthrough_bitstream_live = bitstream
            self._sync_passthrough_ui()
            if bitstream:
                logger.info("[AUDIO] bitstream passthrough active (%s)", fmt)
        if bitstream:
            # The lavfi VU filter cannot process a bitstream: mpv has just
            # disabled it (it stays in the chain, inert, harmless to seeks).
            core._sylc_vu_stale = True
        elif fmt is not None and getattr(core, '_sylc_vu_stale', False):
            # A PCM output is up again: re-arm the meter's filter.
            core._sylc_vu_stale = False
            try:
                core.command('af', 'remove', '@vu')
            except Exception:
                pass
            ensure = getattr(self, '_ensure_vu_af', None)
            if ensure is not None:
                ensure()

    def _handle_passthrough_refusal(self, core, certain=False):
        """The output turned the bitstream down: restart audio as PCM.

        mpv has already fallen back to its PCM decoder but is waiting for a
        playback restart it never issues (see sylc.audio_passthrough). A
        zero-length seek provides it; the refused codec is dropped for the
        rest of the session so the next title does not stall again.
        """
        if not self._audio_passthrough:
            return
        now = time.monotonic()
        if now - self._passthrough_last_refusal < _REFUSAL_DEBOUNCE_S:
            return
        try:
            # One read at a controlled point: mpv is parked, waiting for us.
            fmt = format_of(core._get_property('audio-params'))
        except Exception:
            fmt = None
        if not is_bitstream_format(fmt) and not certain:
            return  # an unrelated audio-device error
        self._passthrough_last_refusal = now
        token = token_for_format(fmt)
        if token:
            self._passthrough_refused.add(token)
        # The bitstream attempt already disabled the VU filter; re-arm it when
        # the PCM output comes up.
        core._sylc_vu_stale = True
        self._passthrough_send(core, 'set', 'audio-spdif',
                               spdif_option(True, self._passthrough_refused))
        self._passthrough_send(core, 'seek', '0', 'relative+exact')
        logger.warning("[AUDIO] the output refused the %s bitstream: playing it "
                       "as PCM for this session", token or fmt or 'audio')

    # ------------------------------------------------------------ user action
    def set_audio_passthrough(self, enabled):
        """Toggle from the UI: persist, then apply to the playing track."""
        enabled = bool(enabled)
        if enabled == getattr(self, '_audio_passthrough', False):
            self._sync_passthrough_ui()
            return
        self._audio_passthrough = enabled
        # Switching it on again is a fresh attempt (e.g. the receiver is now on).
        self._passthrough_refused.clear()
        try:
            self._app_settings['audio_passthrough'] = enabled
            self._save_app_settings()
        except Exception:
            logger.exception("[AUDIO] could not persist the passthrough preference")
        self._sync_passthrough_ui()
        core = getattr(self, 'player', None)
        if core is None:
            return
        if enabled:
            self._passthrough_attach(core)
        # Driver list first: it is read when the output is (re)opened by the
        # track re-selection below. Off restores mpv's own order.
        self._passthrough_send(core, 'set', 'ao', ao_option(enabled))
        self._passthrough_send(core, 'set', 'audio-spdif',
                               spdif_option(enabled, self._passthrough_refused))
        logger.info("[AUDIO] bitstream passthrough %s", "enabled" if enabled else "disabled")
        if getattr(self, 'has_media', False):
            # mpv applies audio-spdif on the next decoder selection only.
            self._media_single_shot(
                _RESELECT_DELAY_MS, lambda c=core: self._passthrough_reselect_track(c))

    def _passthrough_reselect_track(self, core):
        """Re-select the current audio track so mpv re-chooses its decoder."""
        if core is not getattr(self, 'player', None):
            return
        aid = self._passthrough_aid
        if not isinstance(aid, int) or isinstance(aid, bool) or aid <= 0:
            return  # unknown track: the preference applies from the next title
        self._passthrough_eof_guard_until = time.monotonic() + _RESELECT_EOF_GUARD_S
        self._passthrough_send(core, 'set', 'aid', 'no')
        self._passthrough_send(core, 'set', 'aid', str(aid))

    def _sync_passthrough_ui(self):
        overlay = getattr(self, 'controls_overlay', None)
        if overlay is None:
            return
        try:
            overlay.set_audio_passthrough_state(
                getattr(self, '_audio_passthrough', False),
                getattr(self, '_passthrough_bitstream_live', False))
        except Exception:
            logger.exception("[AUDIO] could not refresh the passthrough controls")


__all__ = ['AudioPassthroughMixin']
