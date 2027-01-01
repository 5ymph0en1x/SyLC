"""Keep a temporary NVIDIA display trial alive while the player owns its pipe.

Closing the pipe, including on player termination, returns through NVAPI's
RevertCustomDisplayTrial. The child never needs a window or player settings.
"""
import ctypes
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from sylc.display_signal import compare_signal
from sylc.nvidia_display import frame_packing_timing, NvidiaFramePacking

logger = logging.getLogger(__name__)


def matches(display, device, rate, target=None):
    signals = display.active_signals(device)
    return (len(signals) == 1 and signals[0].output == 5 and
            (target is None or signals[0].target == target) and
            compare_signal(signals[0], frame_packing_timing(rate))[0] == 'match')


class DisplayOwner:
    """The player side. The GUI can request a release even during Try."""
    def __init__(self, device, rate):
        self.device = device
        self.rate = rate
        self._lock = threading.Lock()
        self._closed = False
        self._process = None
        self._original = None

    def start(self):
        from sylc.display_mode import Win32Display
        # Keep an independent readback for the case where the owner itself
        # exits abnormally. No waiting on a driver while holding the pipe lock.
        original = Win32Display().active_signals(self.device)
        if len(original) == 1 and original[0].output == 5:
            self._original = original[0]
        command = [sys.executable]
        if not (getattr(sys, 'frozen', False) or '__compiled__' in globals()):
            command.extend(['-I', '-B', str(Path(__file__).resolve().parents[2] / 'SyLC_3D_Player.py')])
        command.append('--sylc-framepack-owner')
        with self._lock:
            if self._closed:
                return False
            p = self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            p.stdin.write(f'{self.device} {self.rate}\n'.encode('ascii'))
            p.stdin.flush()
        # Closing stdin alone cannot interrupt a driver call blocking stdout.
        # Bound the wait in the worker, even when the owner cannot exit yet.
        answered = threading.Event()
        status = b''

        def receive():
            nonlocal status
            try:
                status = p.stdout.readline(80).strip()
            except (OSError, ValueError):
                pass  # concurrent process shutdown
            finally:
                answered.set()

        threading.Thread(target=receive, name='display-answer', daemon=True).start()
        if not answered.wait(15):
            self.cancel()
            logger.warning("[DISPLAY] %s: temporary NVIDIA timing timed out", self.device)
            return False
        logger.info("[DISPLAY] %s: temporary NVIDIA %s", self.device,
                    status.decode('ascii', 'replace') or 'unavailable')
        return status == b'READY' and not self._closed and p.poll() is None

    def cancel(self):
        with self._lock:
            self._closed = True
            if self._process is not None and not self._process.stdin.closed:
                try:
                    self._process.stdin.close()
                except BrokenPipeError:
                    pass  # the child has already returned

    def restore(self, device):
        if device != self.device:
            return -1
        self.cancel()
        p = self._process
        if p is None:
            return 0
        # Never kill the owner in the middle of reverting the mode.
        rc = p.wait(timeout=20)
        p.stdout.close()
        if rc and self._original is not None:
            from sylc.display_mode import Win32Display
            display = Win32Display()
            # Only a dead owner, the original target and our precise timing
            # qualify for the Windows fallback. Never reset a different mode.
            if matches(display, device, self.rate, self._original.target):
                logger.warning("[DISPLAY] %s: owner exited %d, restoring desktop", device, rc)
                display.restore(device)
            if display.active_signals(device) == [self._original]:
                return 0
        return rc


def serve(display, driver, device, rate, ready, wait):
    """Return a successful exit code only if the original desktop is back."""
    before = display.current_mode(device)
    if (not before or before[:2] == (1920, 2205) or not display.declares_3d(device)):
        return 0
    original = display.active_signals(device)
    if len(original) != 1 or original[0].output != 5:
        return 0
    attempted = False

    def active():
        nonlocal attempted
        attempted = True
        consecutive = 0
        for _ in range(10):
            good = matches(display, device, rate, original[0].target)
            consecutive = consecutive + 1 if good else 0
            if consecutive == 2:
                ready()
                wait()
                return
            time.sleep(.12)

    def restored():
        now = display.current_mode(device)
        return bool(now and now[:-1] == before[:-1] and display.active_signals(device) == original)

    try:
        driver.run_trial(device, rate, active)
    finally:
        if attempted and not restored():
            # Only touch the original target if it still identifies this output.
            paths = display.active_signals(device)
            if len(paths) == 1 and paths[0].target == original[0].target:
                display.restore(device)
    return 0 if not attempted or restored() else 2


def main():
    if sys.platform != 'win32':
        return 2
    from sylc.display_mode import Win32Display
    import msvcrt
    # GUI builds can have no Python sys.stdin. Require real inherited pipes.
    k = ctypes.windll.kernel32
    k.GetStdHandle.restype = ctypes.c_void_p
    incoming, outgoing = (k.GetStdHandle(i) for i in (-10, -11))
    if not all(h and k.GetFileType(ctypes.c_void_p(h)) == 3 for h in (incoming, outgoing)):
        return 2

    def stream(handle, flags, mode):
        duplicate = ctypes.c_void_p()
        process = ctypes.c_void_p(-1)
        if not k.DuplicateHandle(process, ctypes.c_void_p(handle), process, ctypes.byref(duplicate),
                                 0, False, 2):
            raise OSError("pipe duplication failed")
        return os.fdopen(msvcrt.open_osfhandle(duplicate.value, os.O_BINARY | flags), mode, buffering=0)

    with stream(incoming, os.O_RDONLY, 'rb') as src, stream(outgoing, os.O_WRONLY, 'wb') as dst:
        match = re.fullmatch(rb'(\\\\\.\\DISPLAY[0-9]+) (23976|24000)\n', src.readline(64))
        if not match:
            return 2
        c_user = ctypes.windll.user32
        if hasattr(c_user, 'SetProcessDpiAwarenessContext'):
            c_user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return serve(Win32Display(), NvidiaFramePacking(), match[1].decode('ascii'), int(match[2]),
                     lambda: dst.write(b'READY\n'), lambda: src.read(1))
