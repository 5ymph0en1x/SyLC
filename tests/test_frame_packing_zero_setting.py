# -*- coding: utf-8 -*-
"""Zero-setting frame packing: finding the 3D display, finding or creating its
1920x2205 mode, and sending the 3D output there.

Nothing here touches a real display or a real driver: the policy runs against
scripted back ends, the NVIDIA binding against a scripted nvapi64, the window
against a recorded user32.
"""
import ctypes
import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from sylc import display_mode as dm  # noqa: E402
from sylc import nvidia_display as nv  # noqa: E402
from sylc.display_mode import (  # noqa: E402
    DisplayInfo, DisplayMode, FramePackDisplaySwitch, choose_frame_pack_display,
    edid_declares_3d, edid_monitor_name, frame_pack_rate,
)

DEVICE = r'\\.\DISPLAY2'
DESKTOP = DisplayMode(1920, 1080, 24, 32, False, 2560, 0)
FP23 = DisplayMode(1920, 2205, 23, 32, False)
FP24 = DisplayMode(1920, 2205, 24, 32, False)


@pytest.fixture(autouse=True)
def _isolated_module_state(monkeypatch):
    monkeypatch.setattr(dm.atexit, 'register', lambda fn: fn)
    monkeypatch.setattr(dm, '_atexit_armed', False)
    monkeypatch.setattr(dm, '_borrowed', {})
    monkeypatch.setattr(dm, '_creation_tried', set())


# ------------------------------------------------------------------- rates
@pytest.mark.parametrize('fps, expected', [
    (23.976, 23976), (24000 / 1001, 23976), (24.0, 24000), (None, 23976),
    ('junk', 23976), (0, 23976), (25.0, 24000), (59.94, 24000),
])
def test_frame_packing_runs_at_one_of_the_two_film_rates(fps, expected):
    assert frame_pack_rate(fps) == expected


# -------------------------------------------------------------------- EDID
def _edid(hdmi=True, three_d=True, name=b'SONY PJ', latency=False, video=True):
    base = bytearray(128)
    base[0:8] = b'\x00\xff\xff\xff\xff\xff\xff\x00'
    base[54:72] = b'\x00\x00\x00\xfc\x00' + (name + b'\n').ljust(13, b' ')
    base[126] = 1
    ext = bytearray(128)
    ext[0], ext[1] = 0x02, 0x03
    blocks = bytearray()
    blocks += bytes([0x40 | 2, 0x10, 0x20])                  # a video block
    if hdmi:
        body = bytearray(b'\x03\x0c\x00\x21\x00\x80\x1e')    # OUI, address, caps
        flags = (0x80 if latency else 0) | (0x20 if video else 0)
        body.append(flags)
        if latency:
            body += b'\x10\x10'
        if video:
            body.append(0x80 if three_d else 0x00)           # 3D_present
            body.append(0x00)
        blocks += bytes([0x60 | len(body)]) + body
    ext[4:4 + len(blocks)] = blocks
    ext[2] = 4 + len(blocks)
    return bytes(base) + bytes(ext)


def test_hdmi_3d_flag_is_read_from_the_vendor_block():
    assert edid_declares_3d(_edid()) is True
    assert edid_declares_3d(_edid(latency=True)) is True      # flag two bytes on
    assert edid_declares_3d(_edid(three_d=False)) is False
    assert edid_declares_3d(_edid(video=False)) is False
    assert edid_declares_3d(_edid(hdmi=False)) is False


@pytest.mark.parametrize('junk', [None, b'', b'\x00' * 64, b'\xff' * 256,
                                  'text'])
def test_a_malformed_edid_reads_as_no_3d(junk):
    assert edid_declares_3d(junk) is False
    assert edid_monitor_name(junk) == ''


def test_a_truncated_extension_block_reads_as_no_3d():
    assert edid_declares_3d(_edid()[:200]) is False


def test_display_name_comes_from_the_edid():
    assert edid_monitor_name(_edid(name=b'SONY PJ')) == 'SONY PJ'


# ------------------------------------------------------- choosing a display
def _info(device, name, declares, primary=False, model='MDL0001', x=0):
    return DisplayInfo(device, name, model, primary, x, 0, 1920, 1080, declares)


MONITOR = _info(r'\\.\DISPLAY1', 'Desk', False, primary=True)
PROJECTOR = _info(DEVICE, 'SONY PJ', True, model='SNY6303', x=2560)


def test_the_display_that_declares_3d_is_chosen():
    chosen = choose_frame_pack_display([MONITOR, PROJECTOR], lambda d: False,
                                       avoid=MONITOR.device)
    assert chosen is PROJECTOR


def test_the_player_own_display_is_never_chosen():
    def ready(device):
        return device == PROJECTOR.device

    assert choose_frame_pack_display([MONITOR, PROJECTOR], ready,
                                     avoid=PROJECTOR.device) is None
    # A single 3D screen: nothing automatic, F works as it always did.
    assert choose_frame_pack_display([PROJECTOR], ready,
                                     avoid=PROJECTOR.device) is None


def test_no_3d_display_means_no_choice():
    other = _info(r'\\.\DISPLAY3', 'Second desk', False)
    assert choose_frame_pack_display([MONITOR, other], lambda d: False,
                                     avoid=MONITOR.device) is None


def test_a_hand_made_mode_qualifies_a_display_that_does_not_declare_3d():
    old_tv = _info(r'\\.\DISPLAY3', 'Old TV', False)
    chosen = choose_frame_pack_display(
        [MONITOR, old_tv], lambda d: d == old_tv.device, avoid=MONITOR.device)
    assert chosen is old_tv


def test_declared_and_ready_wins_over_declared_only():
    ready = _info(r'\\.\DISPLAY3', 'Ready', True)
    chosen = choose_frame_pack_display(
        [MONITOR, PROJECTOR, ready], lambda d: d == ready.device,
        avoid=MONITOR.device)
    assert chosen is ready


def test_the_setting_names_the_display_when_several_qualify():
    second = _info(r'\\.\DISPLAY3', 'Epson Cinema', True, model='SEC1234')
    displays = [MONITOR, PROJECTOR, second]
    for wanted in ('SEC1234', 'epson cinema', 'epson', r'\\.\DISPLAY3'):
        assert choose_frame_pack_display(
            displays, lambda d: False, avoid=MONITOR.device,
            preferred=wanted) is second
    # A name that matches nothing falls back to the automatic choice.
    assert choose_frame_pack_display(
        displays, lambda d: False, avoid=MONITOR.device,
        preferred='gone') is PROJECTOR


def test_a_failing_mode_probe_does_not_break_the_choice():
    def boom(device):
        raise OSError("driver")
    assert choose_frame_pack_display([MONITOR, PROJECTOR], boom,
                                     avoid=MONITOR.device) is PROJECTOR


# ----------------------------------------------------------- raw mode list
def test_modes_only_the_raw_list_has_are_found():
    display = dm.Win32Display.__new__(dm.Win32Display)
    ordinary = [DESKTOP, DisplayMode(1280, 720, 60, 32, False)]
    raw = ordinary + [FP24]
    asked = []

    def read(device, index, flags=0):
        asked.append(flags)
        listing = raw if flags else ordinary
        return listing[index] if index < len(listing) else None

    display._read = read
    found = display.modes(DEVICE)
    assert found == ordinary + [FP24]          # ordinary first, no duplicate
    assert dm._EDS_RAWMODE in asked


@pytest.mark.skipif(sys.platform != 'win32', reason="Win32 display API")
def test_real_backend_lists_this_machine_displays_without_changing_them():
    display = dm.Win32Display()
    displays = display.displays()
    assert displays and sum(d.primary for d in displays) == 1
    for d in displays:
        assert d.width > 0 and d.height > 0 and d.name
        assert display.declares_3d(d.device) == d.declares_3d


# ------------------------------------------------- creating a missing mode
class Display3D:
    """A display back end that can also say whether its EDID declares 3D."""

    def __init__(self, modes=(DESKTOP,), declares=True):
        self.registry = self.current = DESKTOP
        self.mode_list = list(modes)
        self.declares = declares
        self.calls = []

    def device_for_window(self, hwnd):
        return DEVICE

    def current_mode(self, device):
        return self.current

    def modes(self, device):
        return list(self.mode_list)

    def declares_3d(self, device):
        self.calls.append('declares_3d')
        return self.declares

    def test(self, device, mode):
        return 0

    def apply_temporary(self, device, mode):
        self.calls.append(('apply', mode.refresh))
        self.current = mode._replace(x=DESKTOP.x, y=DESKTOP.y)
        return 0

    def restore(self, device):
        self.calls.append('restore')
        self.current = self.registry
        return 0


class Creator:
    """Adds the asked-for mode the way the driver does: through a mode change
    that does not come back exactly where it started."""

    def __init__(self, display, works=True, raises=False):
        self.display, self.works, self.raises = display, works, raises
        self.asked = []

    def create(self, device, millihz):
        self.asked.append((device, millihz))
        if self.raises:
            raise OSError("driver")
        if not self.works:
            return False
        self.display.mode_list.append(FP23 if millihz == 23976 else FP24)
        self.display.current = DESKTOP._replace(refresh=23)
        return True


def _inline(job):
    job()


class Loan:
    def __init__(self, display, device, rate, accept):
        self.display, self.device, self.rate = display, device, rate
        self.accept = accept
        self.closed = False
        self.returns = 0

    def start(self):
        if self.closed or not self.accept:
            return False
        self.display.current = FP23._replace(x=3100, y=75)
        return True

    def cancel(self):
        self.closed = True

    def restore(self, device):
        assert device == self.device
        self.cancel()
        self.returns += 1
        self.display.current = DESKTOP
        return 0


class Lender(Creator):
    def temporary(self, device, rate):
        loan = Loan(self.display, device, rate, self.works)
        self.asked.append(loan)
        return loan

    def create(self, *args):
        pytest.fail('automatic playback must never persist an NVIDIA mode')


def test_temporary_mode_follows_relocated_display_and_can_be_borrowed_again():
    display = Display3D((DESKTOP, FP24))
    lender = Lender(display)
    switch = _switch(display, lender)
    for session in (1, 2):
        assert switch.prepare(DEVICE, 23.976)
        assert not switch.prepare(DEVICE, 23.976)
        assert switch.preparing_temporary and len(lender.asked) == session
        assert switch.engage(1, 23.976)
        assert switch.display_rect() == (3100, 75, 1920, 2205)
        assert not switch.engage(1, 23.976)
        assert switch.release() and not switch.release()
        assert lender.asked[-1].returns == 1
        assert display.current == DESKTOP and not dm._borrowed
    assert switch.engage(1, 24)
    assert len(lender.asked) == 2 and ('apply', 24) in display.calls
    assert switch.release()


def test_temporary_rejection_can_still_use_registered_24():
    display = Display3D((DESKTOP, FP24))
    lender = Lender(display, works=False)
    switch = _switch(display, lender)
    assert not switch.engage(1, 23.976)
    assert switch.engage(1, 23.976)
    assert len(lender.asked) == 1 and ('apply', 24) in display.calls
    assert switch.release()


def test_cancellation_before_temporary_mode_is_ready():
    queue = []
    display = Display3D()
    lender = Lender(display)
    switch = _switch(display, lender, queue.append)
    assert switch.prepare(DEVICE, 23.976)
    switch.release()
    assert lender.asked[0].closed
    queue.pop()()
    assert not switch.engaged and not switch.creating and not dm._borrowed
    assert lender.asked[0].returns == 1 and display.current == DESKTOP


def test_reentering_fullscreen_waits_for_the_previous_loan_to_finish():
    queue, ready = [], []
    display = Display3D()
    lender = Lender(display)
    switch = _switch(display, lender, queue.append)
    switch.on_mode_ready = lambda: ready.append(display.current)
    assert switch.prepare(DEVICE, 23.976)
    queue.pop()()
    assert switch.engage(1, 23.976)
    assert switch.release()
    assert switch.prepare(DEVICE, 23.976)
    assert not switch.engage(1, 23.976)
    assert len(queue) == 1 and len(lender.asked) == 1
    queue.pop()()
    assert len(ready) == 2 and ready[-1] == DESKTOP
    assert switch.prepare(DEVICE, 23.976)
    queue.pop()()
    assert switch.release()
    queue.pop()()
    assert not dm._borrowed


def test_exit_on_unclaimed_loan_and_expiry_of_the_next_trial():
    display = Display3D()
    lender = Lender(display)
    switch = _switch(display, lender)
    assert switch.prepare(DEVICE, 23.976)
    pending = switch._pending_timer
    pending.cancel()
    pending.function()
    assert not switch.preparing_temporary and not dm._borrowed
    assert lender.asked[0].returns == 1
    dm._creation_tried.clear()
    tokens = []
    switch.trial = SimpleNamespace(seconds=25, begin=lambda *args: tokens.append(args[0]),
                                   timedOut=SimpleNamespace(emit=tokens.append), dismiss=lambda: None)
    assert switch.prepare(DEVICE, 23.976)
    assert switch.engage(1, 23.976)
    switch._timer.cancel()
    switch._expire(tokens[0])
    assert tokens[0] is tokens[1]
    assert switch.release() and not dm._borrowed
    assert lender.asked[-1].returns == 1 and display.current == DESKTOP


@pytest.mark.parametrize("fail", [False, True])
def test_nvapi_holds_trial_without_saving_even_if_owner_disconnects(fail):
    lib = FakeNvapi()
    def callback():
        assert lib.log[-1] == 'TryCustomDisplay'
        if fail:
            raise BrokenPipeError()
    driver = nv.NvidiaFramePacking(lib)
    if fail:
        with pytest.raises(BrokenPipeError):
            driver.run_trial(DEVICE, 23976, callback)
    else:
        assert driver.run_trial(DEVICE, 23976, callback)
    assert lib.log == ['Initialize', 'GetDisplayIdByDisplayName', 'TryCustomDisplay',
                       'RevertCustomDisplayTrial', 'Unload']
    assert lib.tried[2].timing.pclk == 14835


@pytest.mark.skipif(sys.platform != 'win32', reason='Win32 pipe protocol')
def test_standalone_owner_reverts_on_pipe_eof_without_a_real_monitor(monkeypatch, tmp_path):
    """Run both ends of the actual pipe with a synthetic display and driver."""
    from pathlib import Path
    import subprocess
    from sylc import framepack_owner

    marker = tmp_path / 'reverted'
    helper = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from sylc import display_mode, framepack_owner
from sylc.display_signal import Signal
class Fake:
    active = False
    def declares_3d(self, device):
        return device.endswith('9999')
    def current_mode(self, device):
        return (1920, 2205 if self.active else 1080, 32, None)
    def active_signals(self, device):
        size = self.current_mode(device)[:2]
        return [Signal(123, 5, size, size, (2750, 2250), 148350000, 23.976, 1, 23.976, 1)]
    def run_trial(self, device, rate, callback):
        assert rate == 23976
        self.active = True
        try:
            callback()
        finally:
            self.active = False
            Path(sys.argv[2]).write_text('returned')
        return True
fake = Fake()
display_mode.Win32Display = framepack_owner.NvidiaFramePacking = lambda: fake
raise SystemExit(framepack_owner.main())
"""
    launch = subprocess.Popen
    def fake_child(command, **kwargs):
        assert command[-1] == '--sylc-framepack-owner'
        return launch([sys.executable, '-I', '-B', '-c', helper,
                       str(Path(dm.__file__).resolve().parents[1]), str(marker)], **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', fake_child)
    monkeypatch.setattr(dm, 'Win32Display', lambda: SimpleNamespace(active_signals=lambda device: []))
    owner = framepack_owner.DisplayOwner(r'\\.\DISPLAY9999', 23976)
    try:
        assert owner.start()
        assert not marker.exists()
        owner._process.stdin.close()  # as on loss of player, no explicit stop command
        assert owner._process.wait(timeout=5) == 0
        assert marker.read_text() == 'returned'
    finally:
        owner.restore(owner.device)


@pytest.mark.parametrize('target, height, restored', [(12, 2205, True), (13, 2205, False),
                                                      (12, 1080, False)])
def test_dead_owner_fallback_only_changes_its_own_timing(monkeypatch, target, height, restored):
    from sylc.display_signal import Signal
    from sylc.framepack_owner import DisplayOwner
    original = Signal(12, 5, (1920, 1080), (1920, 1080), (2640, 1125),
                      148500000, 50., 1, 50., 1)
    active = Signal(target, 5, (1920, 2205), (1920, height), (2750, 2250),
                    148350000, 23.976, 1, 23.976, 1)
    display = Display3D()
    display.active_signals = lambda device: [original if display.calls else active]
    monkeypatch.setattr(dm, 'Win32Display', lambda: display)
    owner = DisplayOwner(DEVICE, 23976)
    owner._original = original
    owner._process = SimpleNamespace(wait=lambda timeout: 2, stdin=SimpleNamespace(closed=True),
                                     stdout=SimpleNamespace(close=lambda: None))
    assert owner.restore(DEVICE) == (0 if restored else 2)
    assert display.calls == (['restore'] if restored else [])


@pytest.mark.parametrize('bad', [None, 'scaled', 'target', 'rate', 'clone'])
def test_owner_only_releases_window_after_matching_signal_twice(monkeypatch, bad):
    from sylc import framepack_owner
    from sylc.display_signal import Signal
    monkeypatch.setattr(framepack_owner.time, 'sleep', lambda seconds: None)
    before = Signal(12, 5, (1920, 1080), (1920, 1080), (2750, 1125),
                    74250000, 24., 1, 24., 1)
    active = Signal(12, 5, (1920, 2205), (1920, 2205), (2750, 2250),
                    148350000, 23.976, 1, 23.976, 1)
    if bad == 'scaled':
        active = active._replace(active=before.active)
    if bad == 'target':
        active = active._replace(target=13)
    if bad == 'rate':
        active = active._replace(hz=24.)
    display = Display3D()
    events = []
    def read(device):
        if display.current == DESKTOP:
            return [before]
        events.append('read')
        return [active, active] if bad == 'clone' else [active]
    def run(device, rate, callback):
        display.current = FP23
        callback()
        display.current = DESKTOP
        return True
    display.active_signals = read
    assert framepack_owner.serve(display, SimpleNamespace(run_trial=run), DEVICE, 23976,
                                 lambda: events.append('ready'), lambda: events.append('wait')) == 0
    assert events == (['read'] * 10 if bad else ['read', 'read', 'ready', 'wait'])


def _switch(display, creator, spawn=_inline):
    return FramePackDisplaySwitch(backend=display, creator=creator, spawn=spawn)


def test_a_3d_display_without_the_mode_gets_it_created_then_used():
    display = Display3D()
    creator = Creator(display)
    switch = _switch(display, creator)
    ready = []
    switch.on_mode_ready = lambda: ready.append(switch.creating)
    # "Not yet": the creation runs on its own, the owner is told when it ends.
    assert switch.engage(1, 23.976) is False
    assert creator.asked == [(DEVICE, 23976)]
    assert ready == [False]                       # told once it is over
    # The driver's trial left 1080p23: the desktop mode was put back.
    assert display.calls[-1] == 'restore' and display.current == DESKTOP
    assert switch.engage(1, 23.976) is True
    assert ('apply', 23) in display.calls
    assert switch.release() is True
    assert display.current == DESKTOP


def test_a_mode_at_the_other_film_rate_gets_its_sibling_created():
    display = Display3D(modes=(DESKTOP, FP24))
    creator = Creator(display)
    switch = _switch(display, creator)
    assert switch.engage(1, 23.976) is False
    assert creator.asked == [(DEVICE, 23976)]
    assert switch.engage(1, 23.976) is True
    assert ('apply', 23) in display.calls and ('apply', 24) not in display.calls


def test_a_mode_at_the_content_rate_is_used_as_it_is():
    display = Display3D(modes=(DESKTOP, FP23, FP24))
    creator = Creator(display)
    switch = _switch(display, creator)
    assert switch.engage(1, 23.976) is True
    assert creator.asked == []
    assert 'declares_3d' not in display.calls


def test_a_display_that_does_not_declare_3d_is_never_given_a_mode():
    display = Display3D(declares=False)
    creator = Creator(display)
    switch = _switch(display, creator)
    assert switch.engage(1, 23.976) is False
    assert creator.asked == []
    assert not switch.creating
    assert not any(isinstance(c, tuple) for c in display.calls)


def test_the_display_is_left_to_the_driver_while_the_mode_is_being_created():
    display = Display3D(modes=(DESKTOP, FP24))
    creator = Creator(display)
    jobs = []
    switch = _switch(display, creator, spawn=jobs.append)
    ready = []
    switch.on_mode_ready = lambda: ready.append(True)

    assert switch.engage(1, 23.976) is False
    assert switch.creating and len(jobs) == 1
    # A trial is a real mode change: the exit paths know about this display.
    assert DEVICE in dm._borrowed
    # Asked again meanwhile (hide/show, F key): still "not yet", and the mode
    # at the other rate is NOT borrowed under the driver's feet.
    assert switch.engage(1, 23.976) is False
    assert len(jobs) == 1 and creator.asked == []
    assert not any(isinstance(c, tuple) for c in display.calls)
    assert switch.release() is False

    jobs[0]()
    assert not switch.creating and ready == [True]
    assert DEVICE not in dm._borrowed
    assert switch.engage(1, 23.976) is True
    assert ('apply', 23) in display.calls


def test_the_mode_can_be_prepared_before_any_window_is_on_the_display():
    display = Display3D(modes=(DESKTOP, FP24))
    creator = Creator(display)
    jobs = []
    switch = _switch(display, creator, spawn=jobs.append)
    ready = []
    switch.on_mode_ready = lambda: ready.append(True)

    assert switch.prepare(DEVICE, 23.976) is True       # started
    assert switch.prepare(DEVICE, 23.976) is True       # still under way
    assert len(jobs) == 1
    jobs[0]()
    assert ready == [True] and creator.asked == [(DEVICE, 23976)]
    assert switch.prepare(DEVICE, 23.976) is False      # nothing left to wait for
    assert switch.engage(1, 23.976) is True
    assert ('apply', 23) in display.calls


@pytest.mark.parametrize('display, fps', [
    (Display3D(modes=(DESKTOP, FP23, FP24)), 23.976),   # the mode is there
    (Display3D(modes=(DESKTOP, FP24)), 24.0),           # ... at the film's rate
    (Display3D(declares=False), 23.976),                # not a 3D display
])
def test_nothing_is_prepared_when_there_is_nothing_to_create(display, fps):
    creator = Creator(display)
    switch = _switch(display, creator)
    assert switch.prepare(DEVICE, fps) is False
    assert creator.asked == [] and not switch.creating


def test_a_failed_preparation_is_not_waited_for_twice():
    display = Display3D()
    switch = _switch(display, Creator(display, works=False))
    assert switch.prepare(DEVICE, 23.976) is True       # ran (inline) and failed
    assert switch.prepare(DEVICE, 23.976) is False
    assert switch.prepare(None, 23.976) is False


def test_a_display_set_up_by_hand_or_borrowed_is_not_prepared():
    display = Display3D(modes=(DESKTOP, FP23))
    switch = _switch(display, Creator(display))
    assert switch.engage(1, 23.976) is True
    assert switch.prepare(DEVICE, 24.0) is False        # borrowed right now
    switch.release()
    display.current = FP23                              # left in the mode by hand
    assert switch.prepare(DEVICE, 24.0) is False


@pytest.mark.parametrize('kwargs', [{'works': False}, {'raises': True}])
def test_a_failed_creation_falls_back_and_is_not_retried(kwargs):
    display = Display3D(modes=(DESKTOP, FP24))
    creator = Creator(display, **kwargs)
    switch = _switch(display, creator)
    ready = []
    switch.on_mode_ready = lambda: ready.append(True)
    assert switch.engage(1, 23.976) is False
    assert ready == [True]                    # the owner is told all the same
    # The mode at the other rate is still better than no 3D at all.
    assert switch.engage(1, 23.976) is True
    assert ('apply', 24) in display.calls
    switch.release()
    assert switch.engage(1, 23.976) is True
    assert len(creator.asked) == 1            # the display blinked once only

    # Another window on the same display in the same run does not retry either.
    switch.release()
    other = _switch(display, creator)
    assert other.engage(1, 23.976) is True
    assert len(creator.asked) == 1


def test_a_failed_creation_with_no_mode_at_all_leaves_the_display_alone():
    display = Display3D()
    switch = _switch(display, Creator(display, works=False))
    assert switch.engage(1, 23.976) is False
    assert switch.engage(1, 23.976) is False
    assert not switch.engaged
    assert not any(isinstance(c, tuple) for c in display.calls)


def test_a_creation_that_cannot_start_changes_nothing():
    display = Display3D(modes=(DESKTOP, FP24))

    def no_thread(job):
        raise RuntimeError("can't start new thread")

    switch = _switch(display, Creator(display), spawn=no_thread)
    # Straight to the mode the display does have.
    assert switch.engage(1, 23.976) is True
    assert ('apply', 24) in display.calls
    assert not switch.creating


def test_a_failing_ready_notification_does_not_leave_the_switch_stuck():
    display = Display3D()
    switch = _switch(display, Creator(display))

    def boom():
        raise RuntimeError("window is gone")

    switch.on_mode_ready = boom
    assert switch.engage(1, 23.976) is False
    assert not switch.creating
    assert switch.engage(1, 23.976) is True


def test_the_creation_runs_off_the_calling_thread_by_default():
    import threading
    display = Display3D()
    seen = {}
    done = threading.Event()

    class _Creator:
        def create(self, device, millihz):
            seen['thread'] = threading.current_thread()
            display.mode_list.append(FP23)
            return True

    switch = FramePackDisplaySwitch(backend=display, creator=_Creator())
    switch.on_mode_ready = done.set
    assert switch.engage(1, 23.976) is False
    assert done.wait(5)
    assert seen['thread'] is not threading.current_thread()
    assert seen['thread'].daemon
    assert switch.engage(1, 23.976) is True


def test_a_stand_in_backend_never_reaches_a_real_driver():
    display = Display3D()
    switch = FramePackDisplaySwitch(backend=display)
    assert switch._mode_creator() is None
    assert switch.engage(1, 23.976) is False
    assert not switch.creating
    # Nor does a switch built for any size but the frame-packing one.
    assert FramePackDisplaySwitch(size=(1920, 1080))._mode_creator() is None


def test_the_real_switch_gets_the_driver_creator():
    switch = FramePackDisplaySwitch()
    assert isinstance(switch._mode_creator(), nv.NvidiaFramePacking)


# ----------------------------------------------------------- NVIDIA binding
def test_the_timing_is_cta_1080p24_with_the_vertical_doubled():
    t = nv.frame_packing_timing(24000)
    assert (t['width'], t['height']) == (1920, 2205)
    assert (t['h_front'], t['h_sync'], t['h_total']) == (638, 44, 2750)
    assert (t['v_front'], t['v_sync'], t['v_total']) == (4, 5, 2250)
    assert t['pclk_10khz'] == 14850                       # 148.5 MHz
    assert (t['logical_hz'], t['millihz']) == (24, 24000)
    slow = nv.frame_packing_timing(23976)
    assert slow['pclk_10khz'] == 14835                    # 148.35 MHz
    assert (slow['logical_hz'], slow['millihz']) == (23, 23976)
    # What the display actually receives is within a hair of the film rate.
    hz = slow['pclk_10khz'] * 10000 / (slow['h_total'] * slow['v_total'])
    assert abs(hz - 24000 / 1001) < 0.001
    with pytest.raises(ValueError):
        nv.frame_packing_timing(60000)


def test_structure_layout_matches_the_driver():
    # MAKE_NVAPI_VERSION embeds the size: a wrong layout is refused outright.
    assert ctypes.sizeof(nv._TimingExt) == 64
    assert ctypes.sizeof(nv._Timing) == 96
    assert ctypes.sizeof(nv._CustomDisplay) == 144
    assert nv._versioned(nv._CustomDisplay) == 0x10090


class FakeNvapi:
    """nvapi64.dll: one export mapping interface ids to entry points."""

    def __init__(self, existing=(), statuses=None):
        self.log = []
        self.tried = None
        self.existing = list(existing)          # millihertz of saved entries
        self.statuses = statuses or {}
        u32 = ctypes.c_uint32
        custom = ctypes.POINTER(nv._CustomDisplay)
        ids = ctypes.POINTER(u32)

        def status(name):
            self.log.append(name)
            return self.statuses.get(name, 0)

        def get_id(name, out):
            out[0] = 0x80061083
            return status('GetDisplayIdByDisplayName')

        def enum(display_id, index, out):
            if index >= len(self.existing):
                return -7
            out[0].width, out[0].height = 1920, 2205
            out[0].timing.etc.rrx1k = self.existing[index]
            return 0

        def try_(id_list, count, cd):
            self.tried = (id_list[0], count, nv._CustomDisplay.from_buffer_copy(cd[0]))
            return status('TryCustomDisplay')

        def save(id_list, count, this_output, this_monitor):
            self.saved = (id_list[0], count, this_output, this_monitor)
            return status('SaveCustomDisplay')

        make = lambda fn, *args: ctypes.CFUNCTYPE(ctypes.c_int, *args)(fn)  # noqa: E731
        self._callbacks = {
            'Initialize': make(lambda: status('Initialize')),
            'Unload': make(lambda: status('Unload')),
            'GetDisplayIdByDisplayName': make(get_id, ctypes.c_char_p, ids),
            'EnumCustomDisplay': make(enum, u32, u32, custom),
            'TryCustomDisplay': make(try_, ids, u32, custom),
            'SaveCustomDisplay': make(save, ids, u32, u32, u32),
            'RevertCustomDisplayTrial': make(
                lambda id_list, count: status('RevertCustomDisplayTrial'), ids, u32),
        }
        table = {nv._IDS[name]: ctypes.cast(cb, ctypes.c_void_p).value
                 for name, cb in self._callbacks.items()}

        class _Query:
            restype = argtypes = None

            def __call__(self, ident):
                return table.get(int(ident))

        self.nvapi_QueryInterface = _Query()


def test_creation_tries_saves_and_reverts_in_that_order():
    library = FakeNvapi()
    assert nv.NvidiaFramePacking(library).create(DEVICE, 23976) is True
    assert library.log == ['Initialize', 'GetDisplayIdByDisplayName',
                           'TryCustomDisplay', 'SaveCustomDisplay',
                           'RevertCustomDisplayTrial', 'Unload']
    display_id, count, custom = library.tried
    assert (display_id, count) == (0x80061083, 1)
    assert (custom.width, custom.height, custom.depth) == (1920, 2205, 32)
    assert custom.version == 0x10090
    timing = custom.timing
    assert (timing.HVisible, timing.HTotal, timing.HSyncPol) == (1920, 2750, 0)
    assert (timing.VVisible, timing.VTotal, timing.VSyncPol) == (2205, 2250, 0)
    assert (timing.pclk, timing.etc.rr, timing.etc.rrx1k) == (14835, 23, 23976)
    assert (custom.srcPartition.w, custom.srcPartition.h) == (1.0, 1.0)
    # Kept for this output and this monitor only.
    assert library.saved == (0x80061083, 1, 1, 1)


def test_an_entry_the_driver_already_holds_is_not_tried_again():
    library = FakeNvapi(existing=[24000, 23976])
    assert nv.NvidiaFramePacking(library).create(DEVICE, 23976) is True
    assert 'TryCustomDisplay' not in library.log
    assert library.log[-1] == 'Unload'


def test_a_refused_timing_is_neither_saved_nor_reverted():
    library = FakeNvapi(statuses={'TryCustomDisplay': -104})
    assert nv.NvidiaFramePacking(library).create(DEVICE, 23976) is False
    assert 'SaveCustomDisplay' not in library.log
    assert 'RevertCustomDisplayTrial' not in library.log
    assert library.log[-1] == 'Unload'


def test_a_trial_the_driver_will_not_keep_is_still_reverted():
    library = FakeNvapi(statuses={'SaveCustomDisplay': -137})
    assert nv.NvidiaFramePacking(library).create(DEVICE, 23976) is False
    assert library.log[-2:] == ['RevertCustomDisplayTrial', 'Unload']


def test_a_display_on_another_gpu_is_left_alone():
    library = FakeNvapi(statuses={'GetDisplayIdByDisplayName': -187})
    assert nv.NvidiaFramePacking(library).create(DEVICE, 23976) is False
    assert 'TryCustomDisplay' not in library.log


def test_a_driver_that_does_not_start_is_left_alone():
    library = FakeNvapi(statuses={'Initialize': -1})
    assert nv.NvidiaFramePacking(library).create(DEVICE, 23976) is False
    assert library.log == ['Initialize']


def test_without_the_driver_library_nothing_is_created():
    # The suite-wide fixture makes "no library handed in" mean "no driver".
    creator = nv.NvidiaFramePacking()
    assert creator.available() is False
    assert creator.create(DEVICE, 23976) is False


# ----------------------------------------------------------- window wiring
class _Fn:
    def __init__(self, sink, name, impl=None):
        self._sink, self._name, self._impl = sink, name, impl

    def __call__(self, *args):
        self._sink.append((self._name,) + args)
        return self._impl(*args) if self._impl else 1


class _FakeDll:
    def __init__(self, sink, impls=None):
        self._sink, self._impls = sink, impls or {}

    def __getattr__(self, name):
        fn = _Fn(self._sink, name, self._impls.get(name))
        setattr(self, name, fn)
        return fn


@pytest.fixture
def win32(monkeypatch):
    """Recorded user32/dwmapi; the window sits at (10, 20) 960x1102 and the
    monitor it is measured on is the projector, 1920x1080 at (2560, 0)."""
    calls = []

    def get_monitor_info(_monitor, ref):
        ref._obj.rcMonitor.left, ref._obj.rcMonitor.top = 2560, 0
        ref._obj.rcMonitor.right, ref._obj.rcMonitor.bottom = 4480, 1080
        return 1

    def get_window_rect(_hwnd, ref):
        ref._obj.left, ref._obj.top, ref._obj.right, ref._obj.bottom = 10, 20, 970, 1122
        return 1

    class _Windll:
        user32 = _FakeDll(calls, {'GetMonitorInfoW': get_monitor_info,
                                  'GetWindowRect': get_window_rect,
                                  'GetWindowLongW': lambda *_: 0x14CF0000})
        dwmapi = _FakeDll(calls)

    monkeypatch.setattr(ctypes, 'windll', _Windll)
    return calls


class _Switch:
    def __init__(self, takes=True):
        self.takes, self.engaged, self.log = takes, False, []

    def engage(self, hwnd, fps=None):
        self.log.append('engage')
        if self.engaged or not self.takes:
            return False
        self.engaged = True
        return True

    def release(self):
        self.log.append('release')
        was, self.engaged = self.engaged, False
        return was

    def display_rect(self):
        return (2560, 0, 1920, 2205) if self.engaged else (2560, 0, 1920, 1080)


def _positions(calls):
    return [c[3:7] for c in calls if c[0] == 'SetWindowPos']


def _window(switch):
    from PySide6.QtWidgets import QApplication, QWidget
    from sylc.framepacking_window_d3d11 import Framepacking3DWindow
    QApplication.instance() or QApplication([])
    window = Framepacking3DWindow(display_widget=QWidget())
    window._display_switch = switch
    return window


def test_the_output_goes_fullscreen_on_the_3d_display_and_comes_home(win32):
    switch = _Switch()
    window = _window(switch)
    window.show()
    assert window.on_3d_display is False

    assert window.fullscreen_on_display((2560, 0, 1920, 1080)) is True
    # First wholly inside the projector, then fitted to its frame-packing mode.
    assert _positions(win32) == [(3040, 270, 960, 540), (2560, 0, 1920, 2205)]
    assert switch.log == ['engage']
    assert window.on_3d_display is True

    del win32[:]
    window.exit_fake_fullscreen()
    # Back where it was before the move, next to the player.
    assert _positions(win32) == [(10, 20, 960, 1102)]
    assert switch.log == ['engage', 'release']
    assert window.on_3d_display is False
    window.close()


def test_hiding_keeps_the_placement_and_a_manual_fullscreen_is_not_one(win32):
    from PySide6.QtWidgets import QApplication
    switch = _Switch()
    window = _window(switch)
    window.show()
    window.fullscreen_on_display((2560, 0, 1920, 1080))
    window.hide()
    QApplication.instance().processEvents()
    assert window._sent_to_3d_display is True       # comes back on the projector
    window.show()
    QApplication.instance().processEvents()
    assert window.on_3d_display is True

    window.exit_fake_fullscreen()
    window.enter_fake_fullscreen()                  # the user's own F key
    assert window._is_fake_fullscreen
    assert window.on_3d_display is False
    window.close()


def test_a_mode_created_meanwhile_is_taken_as_soon_as_it_is_ready(win32):
    from PySide6.QtWidgets import QApplication
    from sylc.framepacking_window_d3d11 import Framepacking3DWindow
    from PySide6.QtWidgets import QWidget
    QApplication.instance() or QApplication([])
    window = Framepacking3DWindow(display_widget=QWidget())
    # The window listens to the switch it was built with.
    assert window._display_switch.on_mode_ready is not None
    switch = _Switch(takes=False)                   # the mode is being created
    window._display_switch = switch
    window.show()
    window.fullscreen_on_display((2560, 0, 1920, 1080))
    assert _positions(win32)[-1] == (2560, 0, 1920, 1080)   # desktop mode for now

    switch.takes = True                             # ... and now it exists
    del win32[:]
    window.displayModeReady.emit()
    QApplication.instance().processEvents()
    assert switch.engaged
    assert _positions(win32) == [(2560, 0, 1920, 2205)]
    window.close()


def test_an_output_already_fullscreen_is_not_moved(win32):
    window = _window(_Switch())
    window.show()
    window.enter_fake_fullscreen()
    del win32[:]
    assert window.fullscreen_on_display((2560, 0, 1920, 1080)) is False
    assert _positions(win32) == []
    assert window.on_3d_display is False
    window.close()


def test_the_3d_display_placement_is_not_a_fullscreen_override():
    # The shared fullscreen machinery stays in the base class.
    from sylc import framepacking_window_d3d11 as fw
    for name in ('enter_fake_fullscreen', 'exit_fake_fullscreen', 'toggle_fullscreen'):
        assert name not in vars(fw.Framepacking3DWindow)


# ----------------------------------------------------------- player wiring
class _Output:
    def __init__(self, wanted=True, visible=True, fullscreen=False, takes=True,
                 creating=False):
        self._wanted, self._visible, self._takes = wanted, visible, takes
        self._is_fake_fullscreen = fullscreen
        self.sent = []
        self.prepared = []
        output = self

        class _Switch:
            def prepare(self, device, fps=None):
                output.prepared.append((device, fps))
                return creating

        self._display_switch = _Switch()

    def _display_mode_fps(self):
        return 23.976

    def _display_mode_wanted(self):
        return self._wanted

    def isVisible(self):
        return self._visible

    def fullscreen_on_display(self, rect):
        self.sent.append(tuple(rect))
        return self._takes


def _player(settings=None):
    notes = []
    player = SimpleNamespace(
        _app_settings=settings or {}, winId=lambda: 77,
        show_3d_notification=lambda text, success=True: notes.append(text))
    player.notes = notes
    return player


@pytest.fixture
def desk_and_projector(monkeypatch):
    """The player's window is on the desk monitor; a 3D projector is attached."""
    class _Display:
        main_device = MONITOR.device

        def displays(self):
            return [MONITOR, PROJECTOR]

        def modes(self, device):
            return [DESKTOP, FP24] if device == PROJECTOR.device else [DESKTOP]

        def device_for_window(self, hwnd):
            assert hwnd == 77
            return self.main_device

    monkeypatch.setattr(dm, 'Win32Display', _Display)
    monkeypatch.setattr(os, 'name', 'nt')
    return _Display


def _send(player, output):
    from sylc.native_decoder_mixin import NativeDecoderMixin
    NativeDecoderMixin._send_framepacking_output_to_3d_display(player, output)


def test_the_player_sends_the_3d_output_to_the_projector(desk_and_projector):
    player, output = _player(), _Output()
    _send(player, output)
    assert output.sent == [(2560, 0, 1920, 1080)]
    assert player.notes == ["3D on SONY PJ"]


@pytest.mark.parametrize('output', [
    _Output(wanted=False),          # opt-out, or the Glasses layout
    _Output(fullscreen=True),       # already fullscreen somewhere
    _Output(visible=False),         # hidden again before the move was due
])
def test_the_player_leaves_these_outputs_where_they_are(desk_and_projector, output):
    player = _player()
    _send(player, output)
    assert output.sent == [] and player.notes == []


def test_a_player_on_the_projector_itself_keeps_the_classic_behaviour(desk_and_projector):
    desk_and_projector.main_device = PROJECTOR.device
    player, output = _player(), _Output()
    _send(player, output)
    assert output.sent == []


def test_the_output_waits_off_the_display_while_its_mode_is_created(desk_and_projector):
    from sylc.native_decoder_mixin import NativeDecoderMixin
    player, output = _player(), _Output(creating=True)
    _send(player, output)
    # Asked for the film's rate on the projector; not moved there yet.
    assert output.prepared == [(PROJECTOR.device, 23.976)]
    assert output.sent == []
    assert player.notes == ["Setting up SONY PJ for 3D"]

    # The mode is ready: the move that was waiting happens, once.
    player._send_framepacking_output_to_3d_display = lambda fp: _send(player, fp)
    output._display_switch.prepare = lambda device, fps=None: False
    NativeDecoderMixin._on_framepack_display_mode_ready(player, output)
    assert output.sent == [(2560, 0, 1920, 1080)]
    assert player.notes[-1] == "3D on SONY PJ"
    NativeDecoderMixin._on_framepack_display_mode_ready(player, output)
    assert len(output.sent) == 1


def test_a_ready_mode_nobody_waits_for_moves_nothing(desk_and_projector):
    from sylc.native_decoder_mixin import NativeDecoderMixin
    player, output = _player(), _Output()
    NativeDecoderMixin._on_framepack_display_mode_ready(player, output)
    assert output.sent == []


def test_the_player_listens_for_the_mode_being_ready():
    from sylc.native_decoder_mixin import NativeDecoderMixin
    connected = []
    window = SimpleNamespace(displayModeReady=SimpleNamespace(connect=connected.append))
    player = SimpleNamespace(_app_settings={}, current_video_fps=23.976)
    NativeDecoderMixin._configure_framepack_display_mode(player, window)
    assert len(connected) == 1


def test_a_move_that_does_not_take_is_not_announced(desk_and_projector):
    player, output = _player(), _Output(takes=False)
    _send(player, output)
    assert output.sent and player.notes == []


def test_a_failing_display_query_never_reaches_the_player(monkeypatch):
    class _Broken:
        def __init__(self):
            raise OSError("no display API")
    monkeypatch.setattr(dm, 'Win32Display', _Broken)
    monkeypatch.setattr(os, 'name', 'nt')
    output = _Output()
    _send(_player(), output)
    assert output.sent == []


def test_the_move_is_queued_only_when_the_output_appears(monkeypatch):
    from sylc import native_decoder_mixin as ndm

    queued = []
    monkeypatch.setattr(ndm, 'QTimer', SimpleNamespace(
        singleShot=lambda delay, context, fn: queued.append((delay, context))))

    class _Fp:
        def __init__(self, visible):
            self.visible = visible

        def isVisible(self):
            return self.visible

        def setAttribute(self, *args):
            pass

        def showNormal(self):
            self.visible = True

        def raise_(self):
            pass

    hidden, shown = _Fp(False), _Fp(True)
    for fp in (hidden, shown):
        player = SimpleNamespace(framepacking_window=fp, eye_windows=None)
        ndm.NativeDecoderMixin._show_framepacking_output(player)
    assert queued == [(0, hidden)]

    # Dual Projector owns the detached output: nothing is shown, nothing queued.
    del queued[:]
    fp = _Fp(False)
    ndm.NativeDecoderMixin._show_framepacking_output(
        SimpleNamespace(framepacking_window=fp, eye_windows=(object(), object())))
    assert queued == [] and fp.visible is False


def test_main_window_f_key_leaves_an_output_sent_to_the_3d_display():
    path = os.path.join(os.path.dirname(__file__), '..', 'src', 'sylc',
                        'window_presentation_mixin.py')
    source = open(path, encoding='utf-8').read()
    # Both directions of the main window's fullscreen sync are gated.
    assert source.count("'on_3d_display', False) is not True") == 2


# ------------------------------------- the film waits for a first-time setup
def _playing_player(playing=True):
    player = _player()
    player.is_playing = playing
    player.toggles = []

    def toggle_play():
        player.is_playing = not player.is_playing
        player.toggles.append(player.is_playing)

    player.toggle_play = toggle_play
    return player


def _mode_ready(player, output):
    from sylc.native_decoder_mixin import NativeDecoderMixin
    player._send_framepacking_output_to_3d_display = lambda fp: _send(player, fp)
    output._display_switch.prepare = lambda device, fps=None: False
    NativeDecoderMixin._on_framepack_display_mode_ready(player, output)


def test_the_film_is_paused_while_the_display_is_set_up_then_goes_on(desk_and_projector):
    player, output = _playing_player(), _Output(creating=True)
    _send(player, output)
    assert player.toggles == [False]            # paused for the setup
    assert output.sent == []

    _mode_ready(player, output)
    assert output.sent == [(2560, 0, 1920, 1080)]
    assert player.toggles == [False, True]      # ... and playing again, in 3D

    _mode_ready(player, output)                 # a second signal changes nothing
    assert player.toggles == [False, True]


def test_a_film_that_was_paused_anyway_stays_paused_after_the_setup(desk_and_projector):
    player, output = _playing_player(playing=False), _Output(creating=True)
    _send(player, output)
    _mode_ready(player, output)
    assert player.toggles == [] and player.is_playing is False
    assert output.sent == [(2560, 0, 1920, 1080)]


def test_a_film_the_user_resumed_during_the_setup_is_not_paused_again(desk_and_projector):
    player, output = _playing_player(), _Output(creating=True)
    _send(player, output)
    player.toggle_play()                        # the user pressed play meanwhile
    _mode_ready(player, output)
    assert player.toggles == [False, True] and player.is_playing is True


def test_a_display_that_needs_no_setup_never_pauses_the_film(desk_and_projector):
    player, output = _playing_player(), _Output()
    _send(player, output)
    assert player.toggles == [] and output.sent == [(2560, 0, 1920, 1080)]


# ------------------------------- the 3D output never stays behind the decoder
FRAME_MS = 1001.0 / 24.0


def _late_player(newest_ms=0.0, fps=23.976, hevc=False):
    from sylc.native_decoder_mixin import NativeDecoderMixin

    class _Player(NativeDecoderMixin):
        pass

    player = _Player.__new__(_Player)
    player.mvc_decoder_thread = SimpleNamespace(last_emitted_pts_ms=newest_ms)
    player.current_video_fps = fps
    player._hevc_mode_active = hevc
    return player


def _late(player, frame, newest, now=0.0):
    """Is frame number `frame` skipped when the decoder is at frame `newest`?"""
    player.mvc_decoder_thread.last_emitted_pts_ms = newest * FRAME_MS
    return player._framepack_frame_is_late(frame * FRAME_MS, now)


@pytest.mark.parametrize('behind', [0, 1, 2])
def test_a_frame_shown_on_time_is_never_skipped(behind):
    player = _late_player()
    assert _late(player, 100, 100 + behind) is False
    assert getattr(player, '_framepack_late', None) is None


def test_frames_queued_behind_a_stall_are_skipped_up_to_the_newest():
    player = _late_player()
    # A mode change held the interface 58 frames long; the decoder went on.
    shown = [n for n in range(100, 159) if not _late(player, n, 158, now=0.001 * n)]
    assert shown == [158]
    # Back to normal: the next frames are shown one by one.
    assert _late(player, 159, 159) is False
    assert _late(player, 160, 161) is False
    assert player._framepack_late is None


def test_a_backlog_of_three_frames_is_worked_off_down_to_none():
    player = _late_player()
    assert _late(player, 10, 13) is True
    assert _late(player, 11, 13) is True
    assert _late(player, 12, 13) is True
    assert _late(player, 13, 13) is False       # the newest: shown
    assert _late(player, 14, 15) is False       # one behind is normal again


def test_the_decoder_keeps_delivering_while_the_output_catches_up():
    player = _late_player()
    assert _late(player, 10, 20) is True
    assert _late(player, 15, 21) is True        # still behind a moving target
    assert _late(player, 21, 21) is False


def test_a_catch_up_never_leaves_the_picture_unchanged_for_long():
    player = _late_player()
    hold = player._FRAMEPACK_LATE_MAX_HOLD_S
    assert _late(player, 10, 500, now=10.0) is True
    assert _late(player, 11, 500, now=10.0 + hold - 0.01) is True
    assert _late(player, 12, 500, now=10.0 + hold) is False     # shown anyway
    assert _late(player, 13, 500, now=10.0 + hold + 0.01) is True
    assert player._framepack_late is not None


@pytest.mark.parametrize('player, pts', [
    (_late_player(hevc=True), 0.0),             # that decoder waits for the output
    (_late_player(), -1.0),                     # a frame without a time
    (_late_player(), None),
])
def test_sources_without_a_usable_clock_are_never_skipped(player, pts):
    player.mvc_decoder_thread.last_emitted_pts_ms = 60_000.0
    assert player._framepack_frame_is_late(pts, 0.0) is False


def test_no_decoder_or_no_emission_yet_skips_nothing():
    player = _late_player()
    player.mvc_decoder_thread.last_emitted_pts_ms = -1.0
    assert player._framepack_frame_is_late(5000.0, 0.0) is False
    player.mvc_decoder_thread = None
    assert player._framepack_frame_is_late(5000.0, 0.0) is False


def test_a_seek_backwards_is_not_mistaken_for_a_backlog():
    player = _late_player()
    assert _late(player, 5000, 100) is False


def test_the_frame_period_follows_the_film():
    player = _late_player(fps=60.0)
    player.mvc_decoder_thread.last_emitted_pts_ms = 1000.0 + 3 * 1000.0 / 60.0
    assert player._framepack_frame_is_late(1000.0, 0.0) is True     # 50 ms at 60 fps
    player = _late_player(fps=None)                                 # unknown: 24
    player.mvc_decoder_thread.last_emitted_pts_ms = 1050.0
    assert player._framepack_frame_is_late(1000.0, 0.0) is False


def test_the_decoder_publishes_the_time_of_the_frame_it_emits():
    import numpy as np
    from sylc.mvc_decoder import MVCDecoderThread
    assert MVCDecoderThread.last_emitted_pts_ms == -1.0

    seen = []
    quiet = SimpleNamespace(emit=lambda *args: None)
    decoder = SimpleNamespace(
        _cleanup_in_progress=False, frame_count=1, presentation_queue=[],
        _display_widget=object(), frameReady=quiet, frameYUVReady=quiet,
        motionHintsReady=quiet, frameTimestampReady=quiet)
    # The slot may run as soon as the signal is emitted: the time is set first.
    decoder.frameYUVTimedReady = SimpleNamespace(
        emit=lambda left, right, pts: seen.append((pts, decoder.last_emitted_pts_ms)))
    planes = (np.zeros((4, 4), np.uint8), np.zeros((2, 2), np.uint8),
              np.zeros((2, 2), np.uint8))
    MVCDecoderThread._emit_single_frame(
        decoder, {'left': planes, 'right': planes, 'timestamp': 12.5})
    assert seen == [(12500.0, 12500.0)]


class _Widget:
    def __init__(self):
        self.frames = []
        self.present_vsync = None

    def isVisible(self):
        return True

    def set_frame_yuv_views(self, first, second):
        self.frames.append((self.video_time_ms, self.present_vsync))
        return True


def _routing_player():
    import numpy as np
    player = _late_player()
    player._native_signal_is_current = lambda: True
    player.video_3d_info = {}
    player.mvc_embedded_widget = _Widget()
    player.framepacking_window = SimpleNamespace(
        isVisible=lambda: True, display_widget=_Widget())
    player.active_mvc_widget = player.framepacking_window.display_widget
    player.eye_windows = None
    player._cast = None
    player._note_decoded_eye_plane = lambda planes: None
    player._record_display_frame_stats = lambda: None
    player.planes = (np.zeros((4, 4), np.uint8), np.zeros((2, 2), np.uint8),
                     np.zeros((2, 2), np.uint8))
    return player


def test_a_late_frame_skips_the_3d_output_but_not_the_preview():
    player = _routing_player()
    output = player.framepacking_window.display_widget
    preview = player.mvc_embedded_widget
    for frame, newest in [(10, 10), (11, 14), (12, 14), (13, 14), (14, 14), (15, 15)]:
        player.mvc_decoder_thread.last_emitted_pts_ms = newest * FRAME_MS
        player._on_mvc_frame_yuv_timed_ready(player.planes, player.planes, frame * FRAME_MS)

    shown = [round(pts / FRAME_MS) for pts, _ in output.frames]
    assert shown == [10, 14, 15]
    # The 3D output stays the timing authority (it is the one the late rule
    # watches) but no longer waits for vsync: see _framepack_present_vsync.
    assert all(vsync is False for _, vsync in output.frames)
    assert [round(pts / FRAME_MS) for pts, _ in preview.frames] == [10, 11, 12, 13, 14, 15]
    assert all(vsync is False for _, vsync in preview.frames)


def test_without_a_3d_output_the_main_picture_takes_every_frame():
    player = _routing_player()
    player.framepacking_window = None
    player.active_mvc_widget = player.mvc_embedded_widget
    for frame in (10, 11, 12):
        player.mvc_decoder_thread.last_emitted_pts_ms = 500 * FRAME_MS
        player._on_mvc_frame_yuv_timed_ready(player.planes, player.planes, frame * FRAME_MS)
    assert [round(pts / FRAME_MS) for pts, _ in player.mvc_embedded_widget.frames] == [10, 11, 12]
    assert all(vsync is True for _, vsync in player.mvc_embedded_widget.frames)
