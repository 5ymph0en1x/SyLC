"""Audio bitstream passthrough: policy, player mixin, EOF guard and UI row.

The mpv behaviour these tests encode was measured against the bundled
mpv-2.dll (see the module docstring of sylc.audio_passthrough); here the core
is a recording double, so the suite needs neither a sound card nor media.
"""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from sylc import audio_passthrough as policy
from sylc.audio_passthrough_mixin import AudioPassthroughMixin
from sylc.media_session_mixin import MediaSessionMixin


# ----------------------------------------------------------------- policy

def test_option_is_empty_when_disabled():
    assert policy.spdif_option(False) == ''
    assert policy.spdif_option(False, {'ac3'}) == ''


def test_option_offers_every_codec_when_enabled():
    assert policy.spdif_option(True) == 'ac3,eac3,dts-hd,truehd'


def test_refused_codecs_are_dropped_and_dts_degrades_one_rung_at_a_time():
    assert policy.spdif_option(True, {'truehd'}) == 'ac3,eac3,dts-hd'
    # DTS-HD refused (S/PDIF, ARC): offer the DTS core instead of giving up.
    assert policy.spdif_option(True, {'dts-hd'}) == 'ac3,eac3,dts,truehd'
    assert policy.spdif_option(True, {'dts-hd', 'dts'}) == 'ac3,eac3,truehd'
    assert policy.spdif_option(True, {'ac3', 'eac3', 'dts-hd', 'dts', 'truehd'}) == ''


def test_driver_list_is_mpvs_own_when_disabled_and_wasapi_alone_when_enabled(monkeypatch):
    # Off must stay the historical behaviour: no driver restriction at all.
    assert policy.ao_option(False) == ''
    # On: a refused bitstream must never reach mpv's fallback drivers (measured:
    # probing them with it deadlocks the core about one start in four).
    monkeypatch.setattr(policy.sys, 'platform', 'win32')
    assert policy.ao_option(True) == 'wasapi'
    monkeypatch.setattr(policy.sys, 'platform', 'linux')
    assert policy.ao_option(True) == ''


@pytest.mark.parametrize('fmt, token', [
    ('spdif-ac3', 'ac3'), ('spdif-eac3', 'eac3'), ('spdif-dts', 'dts'),
    ('spdif-dtshd', 'dts-hd'), ('spdif-truehd', 'truehd'),
])
def test_bitstream_formats_map_to_their_option_token(fmt, token):
    assert policy.is_bitstream_format(fmt)
    assert policy.token_for_format(fmt) == token


@pytest.mark.parametrize('fmt', ['float', 'floatp', 's16', 's32', None, 5, ''])
def test_pcm_and_junk_are_not_bitstream(fmt):
    assert not policy.is_bitstream_format(fmt)
    assert policy.token_for_format(fmt) is None


def test_format_of_reads_only_a_string_format_from_a_node():
    assert policy.format_of({'format': 'spdif-ac3', 'channel-count': 2}) == 'spdif-ac3'
    assert policy.format_of({'format': 3}) is None
    assert policy.format_of(None) is None
    assert policy.format_of('spdif-ac3') is None


def test_refusal_is_recognised_from_the_lines_mpv_really_prints():
    # Default device refusing (measured): cplayer error.
    assert policy.is_refusal_message('error', 'cplayer', 'Passthrough format unsupported.')
    # Forced device refusing (measured): ao error, no cplayer line.
    assert policy.is_refusal_message(
        'error', 'ao', "Failed to initialize audio driver 'wasapi'")
    # Not refusals.
    assert not policy.is_refusal_message('v', 'cplayer', 'Falling back to PCM output.')
    assert not policy.is_refusal_message('warn', 'ad', 'Failed to parse codec profile.')
    assert not policy.is_refusal_message(
        'error', 'ffmpeg', 'mpv_src_in0: Sample format was not set or was invalid')
    assert not policy.is_refusal_message('error', 'af', 'Disabling filter vu because it has failed.')
    assert not policy.is_refusal_message('error', None, None)


# ------------------------------------------------------------------ mixin

class _Signal:
    def __init__(self):
        self.payloads = []

    def emit(self, payload):
        self.payloads.append(payload)


class _Core:
    """Recording stand-in for a python-mpv core."""

    def __init__(self, audio_params=None, with_log_handler=False):
        self.commands = []      # everything sent, in order
        self.sync = []          # ... of which executed on the CALLING thread
        self.callbacks = []
        self.observed = {}
        self.audio_params = audio_params
        self.loglevel = None
        self._log_handler = (lambda *a: None) if with_log_handler else None

    def command(self, *args):
        self.sync.append(args)
        self.commands.append(args)

    def command_async(self, *args, callback=None):
        self.callbacks.append(callback)
        self.commands.append(args)

    def observe_property(self, name, handler):
        self.observed[name] = handler

    def set_loglevel(self, level):
        self.loglevel = level

    def _get_property(self, name):
        assert name == 'audio-params'
        if isinstance(self.audio_params, Exception):
            raise self.audio_params
        return self.audio_params


class _Slider:
    def __init__(self):
        self.bitstream = None

    def set_bitstream_active(self, active):
        self.bitstream = active


class _Overlay:
    def __init__(self):
        self.states = []

    def set_audio_passthrough_state(self, enabled, live=False):
        self.states.append((enabled, live))


class _Window(AudioPassthroughMixin):
    def __init__(self, enabled=False, core=None):
        self._app_settings = {'audio_passthrough': True} if enabled else {}
        self._app_closing = False
        self.controls_overlay = _Overlay()
        self.mpv_audio_event = _Signal()
        self.player = core
        self.has_media = True
        self.saves = 0
        self.vu_ensured = 0
        self.timers = []
        self._init_audio_passthrough()

    def _save_app_settings(self):
        self.saves += 1

    def _ensure_vu_af(self):
        self.vu_ensured += 1

    def _media_single_shot(self, delay_ms, callback, session_id=None):
        self.timers.append((delay_ms, callback))

    def run_timers(self):
        timers, self.timers = self.timers, []
        for _delay, callback in timers:
            callback()

    def deliver(self):
        """Run the queued event-thread emissions on the 'GUI thread'."""
        payloads, self.mpv_audio_event.payloads = self.mpv_audio_event.payloads, []
        for payload in payloads:
            self._dispatch_mpv_audio(payload)


def test_disabled_by_default_and_then_touches_nothing():
    core = _Core()
    window = _Window(core=core)

    assert window._audio_passthrough is False
    assert window._passthrough_mpv_config() == {}
    window._passthrough_attach_if_enabled(core)

    assert core.observed == {} and core.commands == [] and core.loglevel is None
    assert core._log_handler is None
    assert window.controls_overlay.states[-1] == (False, False)


def test_enabled_preference_configures_a_new_core():
    window = _Window(enabled=True)

    config = window._passthrough_mpv_config()

    assert config['audio-spdif'] == 'ac3,eac3,dts-hd,truehd'
    assert config['loglevel'] == 'error'
    assert config['log_handler'] == window._on_mpv_log_for_passthrough
    # The core is born with WASAPI as its only audio driver.
    assert config['ao'] == policy.ao_option(True) == 'wasapi'


def test_new_core_configuration_omits_codecs_refused_earlier_in_the_session():
    window = _Window(enabled=True)
    window._passthrough_refused.add('truehd')

    assert window._passthrough_mpv_config()['audio-spdif'] == 'ac3,eac3,dts-hd'


def test_attach_is_idempotent_and_adds_a_log_handler_only_when_missing():
    window = _Window(enabled=True)
    bare, configured = _Core(), _Core(with_log_handler=True)
    original = configured._log_handler

    window._passthrough_attach_if_enabled(bare)
    window._passthrough_attach_if_enabled(bare)
    window._passthrough_attach_if_enabled(configured)

    assert set(bare.observed) == {'audio-out-params', 'aid'}
    assert bare._log_handler == window._on_mpv_log_for_passthrough
    assert bare.loglevel == 'error'
    assert configured._log_handler is original and configured.loglevel is None


def test_bitstream_output_dims_the_volume_and_pcm_output_restores_it():
    core = _Core()
    window = _Window(enabled=True, core=core)
    window._passthrough_attach(core)

    core.observed['audio-out-params']('audio-out-params', {'format': 'spdif-truehd'})
    window.deliver()
    assert window._passthrough_bitstream_live is True
    assert window.controls_overlay.states[-1] == (True, True)
    assert window.vu_ensured == 0

    core.observed['audio-out-params']('audio-out-params', {'format': 'float'})
    window.deliver()
    assert window._passthrough_bitstream_live is False
    assert window.controls_overlay.states[-1] == (True, False)
    # mpv disabled the lavfi VU filter during the bitstream: it is re-armed.
    assert ('af', 'remove', '@vu') in core.commands
    assert window.vu_ensured == 1


def test_pcm_to_pcm_never_touches_the_vu_filter():
    core = _Core()
    window = _Window(enabled=True, core=core)
    window._passthrough_attach(core)

    for fmt in ('float', 's16', None, 'float'):
        core.observed['audio-out-params']('audio-out-params',
                                          {'format': fmt} if fmt else None)
    window.deliver()

    assert core.commands == [] and window.vu_ensured == 0


def test_events_from_a_replaced_core_are_ignored():
    old, new = _Core(), _Core()
    window = _Window(enabled=True, core=old)
    window._passthrough_attach(old)
    window.player = new

    old.observed['audio-out-params']('audio-out-params', {'format': 'spdif-ac3'})
    window.deliver()

    assert window._passthrough_bitstream_live is False


def test_refused_bitstream_restarts_audio_as_pcm_and_drops_the_codec():
    core = _Core(audio_params={'format': 'spdif-truehd'})
    window = _Window(enabled=True, core=core)

    window._on_mpv_log_for_passthrough('error', 'cplayer', 'Passthrough format unsupported.')
    window.deliver()

    assert window._passthrough_refused == {'truehd'}
    assert core.commands == [
        ('set', 'audio-spdif', 'ac3,eac3,dts-hd'),
        ('seek', '0', 'relative+exact'),      # the restart mpv never issues itself
    ]
    assert core._sylc_vu_stale is True


def test_refused_dts_hd_offers_the_dts_core_next():
    core = _Core(audio_params={'format': 'spdif-dtshd'})
    window = _Window(enabled=True, core=core)

    window._handle_passthrough_refusal(core, certain=True)

    assert core.commands[0] == ('set', 'audio-spdif', 'ac3,eac3,dts,truehd')


def test_two_log_lines_for_one_refusal_act_once():
    core = _Core(audio_params={'format': 'spdif-ac3'})
    window = _Window(enabled=True, core=core)

    window._on_mpv_log_for_passthrough('error', 'ao', "Failed to initialize audio driver 'wasapi'")
    window._on_mpv_log_for_passthrough('error', 'cplayer', 'Passthrough format unsupported.')
    window.deliver()

    assert [c for c in core.commands if c[0] == 'seek'] == [('seek', '0', 'relative+exact')]


def test_unrelated_audio_device_error_is_left_alone():
    core = _Core(audio_params={'format': 'floatp'})      # PCM decoder: not ours
    window = _Window(enabled=True, core=core)

    window._on_mpv_log_for_passthrough('error', 'ao', "Failed to initialize audio driver 'wasapi'")
    window.deliver()

    assert core.commands == [] and window._passthrough_refused == set()


def test_certain_refusal_still_restarts_when_the_format_cannot_be_read():
    core = _Core(audio_params=RuntimeError('property unavailable'))
    window = _Window(enabled=True, core=core)

    window._handle_passthrough_refusal(core, certain=True)

    # The picture must not stay frozen even if the codec cannot be identified.
    assert ('seek', '0', 'relative+exact') in core.commands
    assert window._passthrough_refused == set()


def test_no_command_that_can_close_the_audio_output_runs_on_the_gui_thread():
    """Measured in the running player: mpv's WASAPI driver calls
    CoUninitialize() on whichever thread closes the output, and a synchronous
    command executes on the caller's thread. Two such closes on the GUI
    thread destroyed Qt's COM apartment (main STA -> implicit MTA) and the
    process died in Qt's teardown at exit. Every command of the toggle, of
    the track re-selection and of the refusal recovery must therefore be
    QUEUED (it then runs on mpv's own thread)."""
    core = _Core(audio_params={'format': 'spdif-ac3'})
    window = _Window(core=core)

    window.set_audio_passthrough(True)                 # ao + audio-spdif
    core.observed['aid']('aid', 1)
    window.deliver()
    window.run_timers()                                # aid no -> aid 1
    window._handle_passthrough_refusal(core, certain=True)   # audio-spdif + seek
    window.set_audio_passthrough(False)
    window.run_timers()

    assert {c[:2] for c in core.commands} >= {
        ('set', 'ao'), ('set', 'audio-spdif'), ('set', 'aid'), ('seek', '0')}
    assert core.sync == []


def test_vu_re_arm_is_the_only_synchronous_command_and_it_is_a_filter_edit():
    # Filter edits were measured harmless (8 cycles: apartment intact); they
    # stay synchronous so the remove is done before _ensure_vu_af() looks.
    core = _Core()
    window = _Window(enabled=True, core=core)
    window._passthrough_attach(core)

    core.observed['audio-out-params']('audio-out-params', {'format': 'spdif-ac3'})
    core.observed['audio-out-params']('audio-out-params', {'format': 'float'})
    window.deliver()

    assert core.sync == [('af', 'remove', '@vu')]


def test_a_rejected_queued_command_is_logged_and_never_raises(caplog):
    core = _Core()
    window = _Window(enabled=True, core=core)

    window._passthrough_send(core, 'set', 'ao', 'wasapi')
    done = core.callbacks[-1]
    with caplog.at_level('WARNING'):
        assert done(None, None) is None                 # success: silent
        assert not caplog.records
        done(RuntimeError('mpv error -4'), None)        # failure: one line
    assert 'rejected a passthrough command' in caplog.text


def test_queueing_survives_a_core_that_is_going_away():
    class _Dying(_Core):
        def command_async(self, *args, callback=None):
            raise RuntimeError('core is shut down')

    window = _Window(enabled=True, core=_Dying())

    window._passthrough_send(window.player, 'set', 'aid', 'no')   # must not raise


def test_refusal_is_ignored_once_the_option_is_off():
    core = _Core(audio_params={'format': 'spdif-ac3'})
    window = _Window(enabled=False, core=core)

    window._handle_passthrough_refusal(core, certain=True)

    assert core.commands == []


def test_enabling_while_playing_persists_applies_and_reselects_the_track():
    core = _Core()
    window = _Window(core=core)

    window.set_audio_passthrough(True)

    assert window._app_settings['audio_passthrough'] is True and window.saves == 1
    # Driver list pinned BEFORE the bitstream is requested.
    assert core.commands == [
        ('set', 'ao', 'wasapi'),
        ('set', 'audio-spdif', 'ac3,eac3,dts-hd,truehd'),
    ]
    assert set(core.observed) == {'audio-out-params', 'aid'}
    assert window.controls_overlay.states[-1] == (True, False)

    # The 'aid' observer reports the playing track, then the deferred step runs.
    core.observed['aid']('aid', 2)
    window.deliver()
    core.commands.clear()
    window.run_timers()

    assert core.commands == [('set', 'aid', 'no'), ('set', 'aid', '2')]
    assert window._passthrough_eof_guard_until > time.monotonic()


def test_disabling_clears_the_option_and_reselects_the_track():
    core = _Core()
    window = _Window(enabled=True, core=core)
    window._passthrough_attach(core)
    core.observed['aid']('aid', 1)
    window.deliver()
    window._passthrough_refused.add('truehd')

    window.set_audio_passthrough(False)
    window.run_timers()

    assert window._app_settings['audio_passthrough'] is False
    # mpv's own driver order is restored together with PCM decoding.
    assert core.commands == [
        ('set', 'ao', ''),
        ('set', 'audio-spdif', ''),
        ('set', 'aid', 'no'), ('set', 'aid', '1'),
    ]
    # Switching on again later is a fresh attempt.
    assert window._passthrough_refused == set()


@pytest.mark.parametrize('aid', [None, False, 'auto', 0])
def test_reselect_is_skipped_when_the_playing_track_is_unknown(aid):
    core = _Core()
    window = _Window(enabled=True, core=core)
    window._passthrough_aid = aid

    window._passthrough_reselect_track(core)

    assert core.commands == [] and window._passthrough_eof_guard_until == 0.0


def test_reselect_is_skipped_for_a_core_that_was_replaced_meanwhile():
    old, new = _Core(), _Core()
    window = _Window(enabled=True, core=new)
    window._passthrough_aid = 1

    window._passthrough_reselect_track(old)

    assert old.commands == [] and new.commands == []


def test_toggle_without_a_core_only_persists():
    window = _Window(core=None)

    window.set_audio_passthrough(True)

    assert window._app_settings['audio_passthrough'] is True
    assert window.timers == []


def test_setting_the_same_state_is_a_no_op():
    core = _Core()
    window = _Window(core=core)

    window.set_audio_passthrough(False)

    assert core.commands == [] and window.saves == 0


def test_no_reselect_when_nothing_is_loaded():
    core = _Core()
    window = _Window(core=core)
    window.has_media = False

    window.set_audio_passthrough(True)

    assert window.timers == []
    assert ('set', 'audio-spdif', 'ac3,eac3,dts-hd,truehd') in core.commands


# -------------------------------------------------------------- EOF guard

class _Session(MediaSessionMixin):
    def __init__(self):
        self._app_closing = False
        self._media_session_id = 7
        self.player = object()
        self._mpv_transition_in_progress = False
        self._playback_ended = False
        self.stop_calls = 0

    def stop_playback(self):
        self.stop_calls += 1


def test_eof_stops_playback_exactly_as_before_when_passthrough_was_never_toggled():
    session = _Session()

    session._dispatch_mpv_eof((7, session.player, True))

    assert session.stop_calls == 1


def test_eof_reported_during_a_track_reselect_does_not_stop_playback():
    session = _Session()
    session._passthrough_eof_guard_until = time.monotonic() + 1.0

    session._dispatch_mpv_eof((7, session.player, True))
    assert session.stop_calls == 0

    # Once the guard has lapsed, a genuine EOF stops playback again.
    session._passthrough_eof_guard_until = time.monotonic() - 0.01
    session._dispatch_mpv_eof((7, session.player, True))
    assert session.stop_calls == 1


def test_mpv_config_hook_is_optional_for_hosts_without_the_passthrough_mixin():
    # MediaSessionMixin is unit-tested on its own elsewhere; it must not
    # require the passthrough mixin to exist.
    assert not hasattr(_Session(), '_passthrough_mpv_config')


# --------------------------------------------------------------------- UI

@pytest.fixture(scope='module')
def overlay():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from sylc.premium_controls_overlay import PremiumControlsOverlay
    widget = PremiumControlsOverlay()
    yield widget
    widget.stop_all_animations()
    widget.deleteLater()


def _rows(combo):
    return [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]


def _press(overlay, row):
    combo = overlay.audio_track_combo
    overlay._on_audio_view_pressed(combo.model().index(row, 0))


def test_audio_list_ends_with_the_passthrough_row_before_any_media(overlay):
    combo = overlay.audio_track_combo

    assert combo.itemText(0) == 'Audio' and combo.currentIndex() == 0
    assert _rows(combo)[-1] == ('Passthrough: Off', overlay.AUDIO_PASSTHROUGH_ITEM)


def test_track_list_keeps_its_rows_and_gains_the_passthrough_row(overlay):
    combo = overlay.audio_track_combo
    emitted = []
    overlay.audio_track_changed.connect(emitted.append)
    try:
        overlay.update_audio_tracks([(1, 'English TrueHD 7.1', ''), (2, 'French AC3 5.1', '')])

        rows = _rows(combo)
        assert rows[:3] == [('Select...', None), ('English TrueHD 7.1', 1), ('French AC3 5.1', 2)]
        assert rows[-1] == ('Passthrough: Off', overlay.AUDIO_PASSTHROUGH_ITEM)
        assert combo.currentIndex() == 1 and combo.isEnabled()
        assert combo.findData(2) == 2          # remembered-track lookup unchanged
        assert emitted == []                   # populating never selects a track

        combo.setCurrentIndex(2)
        assert emitted == [2]
    finally:
        overlay.audio_track_changed.disconnect(emitted.append)


def test_clicking_the_passthrough_row_toggles_and_keeps_the_track(overlay):
    combo = overlay.audio_track_combo
    toggles, tracks = [], []
    overlay.audio_passthrough_toggled.connect(toggles.append)
    overlay.audio_track_changed.connect(tracks.append)
    try:
        overlay.update_audio_tracks([(1, 'English', ''), (2, 'French', '')])
        combo.blockSignals(True)
        combo.setCurrentIndex(2)               # as _apply_remembered_track does
        combo.blockSignals(False)
        action_row = combo.findData(overlay.AUDIO_PASSTHROUGH_ITEM)

        _press(overlay, action_row)            # mouse press in the open list...
        combo.setCurrentIndex(action_row)      # ...then Qt selects the row

        assert toggles == [True]
        assert combo.currentIndex() == 2       # the playing track is still shown
        assert tracks == []                    # and was not re-selected

        overlay.set_audio_passthrough_state(True, bitstream_live=True)
        assert combo.itemText(action_row) == 'Passthrough: On'
        assert overlay.volume_slider._bitstream is True

        _press(overlay, action_row)
        combo.setCurrentIndex(action_row)
        assert toggles == [True, False]
    finally:
        overlay.set_audio_passthrough_state(False, bitstream_live=False)
        overlay.audio_passthrough_toggled.disconnect(toggles.append)
        overlay.audio_track_changed.disconnect(tracks.append)


def test_wheel_or_arrow_keys_pass_over_the_row_without_toggling(overlay):
    combo = overlay.audio_track_combo
    toggles = []
    overlay.audio_passthrough_toggled.connect(toggles.append)
    try:
        overlay.update_audio_tracks([(1, 'English', ''), (2, 'French', '')])
        combo.setCurrentIndex(2)
        action_row = combo.findData(overlay.AUDIO_PASSTHROUGH_ITEM)

        combo.setCurrentIndex(action_row)      # no preceding click in the list

        assert toggles == []
        assert combo.currentIndex() == 2       # back on the last real track
    finally:
        overlay.audio_passthrough_toggled.disconnect(toggles.append)


def test_a_stale_click_does_not_arm_a_later_wheel_step(overlay):
    combo = overlay.audio_track_combo
    toggles = []
    overlay.audio_passthrough_toggled.connect(toggles.append)
    try:
        overlay.update_audio_tracks([(1, 'English', '')])
        action_row = combo.findData(overlay.AUDIO_PASSTHROUGH_ITEM)
        _press(overlay, action_row)
        _press(overlay, 1)                     # the user picked a track instead

        combo.setCurrentIndex(action_row)

        assert toggles == []
    finally:
        overlay.audio_passthrough_toggled.disconnect(toggles.append)


def test_no_tracks_state_is_unchanged(overlay):
    combo = overlay.audio_track_combo

    overlay.update_audio_tracks([])

    assert _rows(combo) == [('No tracks', None)]
    assert not combo.isEnabled()


def test_volume_slider_is_inert_while_a_bitstream_leaves():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from sylc.premium_controls_overlay import PremiumVolumeSlider
    slider = PremiumVolumeSlider()
    emitted = []
    slider.volume_changed.connect(emitted.append)

    slider._update_volume_from_pos(60)
    assert emitted and slider._volume == emitted[-1]
    level = slider._volume

    slider.set_bitstream_active(True)
    slider._update_volume_from_pos(100)
    assert slider._volume == level and len(emitted) == 1
    assert slider.toolTip()

    slider.set_bitstream_active(False)
    slider._update_volume_from_pos(100)
    assert len(emitted) == 2 and not slider.toolTip()
    slider.deleteLater()
