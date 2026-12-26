# -*- coding: utf-8 -*-
"""Plays a made-up film through the "Shutter glasses" output and tells how it went.

    .venv\\Scripts\\python.exe tools_dev\\shutter_probe.py [--seconds 60] [--fps 23.976]
                                                        [--jitter 10] [--leap] [--runtime]
                                                        [--hdr | --light]

COVERS THE FAST SCREEN for that long (Escape leaves). Without --leap the Leap Motion is
left alone and the glasses stay off: both eyes are shown in turn all the same, and the
picture flickers to the naked eye. It is a dim grey one, moving slowly.

What to look for: "on time" at 98 % or more; "longer" about one for every twenty seconds
of a 24-picture film at 48 beats; "shorter" at 0; "late", "skipped" and "refused" at 0
once started; the way to the screen.

--jitter: each picture is delivered up to that many ms early or late, as a decoder and a
busy interface do. --runtime: the module the player loads, rather than the last build.

--hdr: the same film in HDR10 (PQ, 10 bits), shown in HDR when Windows' HDR is on.
--light: no film, patches of 120 to 1000 cd/m2 written on them, as the screen gives them
without glasses. With --leap, through the glasses: from which patch on do they look the
same? Space changes between small patches and wide bands, where a screen gives less.
"""

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402


def moving_pictures():
    """Eight pairs of dim pictures, the second eye's a little shifted: some relief."""
    width, height = 1920, 1080
    x, y = np.arange(width)[None, :], np.arange(height)[:, None]
    grey = np.full((height // 2, width // 2), 128, np.uint8)
    pairs = []
    for step in range(8):
        eyes = []
        for shift in (0, 12):
            wave = np.sin((x + shift + step * 30) / 38.0) * np.cos(y / 60.0)
            eyes.append((np.ascontiguousarray((62 + 22 * wave).astype(np.uint8)), grey, grey))
        pairs.append(tuple(eyes))
    return pairs


def pq10(nits):
    """Luma code (10 bits, video range) of a grey of so many cd/m2 in HDR10."""
    y = (np.asarray(nits, np.float64) / 10000.0) ** 0.1593017578125
    signal = ((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y)) ** 78.84375
    return np.round(64 + 876 * signal).astype(np.uint16)


def in_hdr10(pairs):
    """The same moving pictures as light: 1 to 8 cd/m2 before the player's brightness."""
    grey = np.full(pairs[0][0][1].shape, 512, np.uint16)
    code = pq10(np.linspace(0.0, 12.0, 256))
    return [tuple((code[eye[0]], grey, grey) for eye in pair) for pair in pairs]


LEVELS = (120, 240, 480, 650, 800, 1000)


def light_cards():
    """Two cards: small patches on black, and wide bands, the same light in both eyes."""
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QFont, QImage, QPainter
    width, height = 1920, 1080
    grey = np.full((height // 2, width // 2), 512, np.uint16)
    cards = []
    for wide in (False, True):
        nits = np.zeros((height, width))
        text = QImage(width, height, QImage.Format.Format_Grayscale8)
        text.fill(0)
        painter = QPainter(text)
        font = QFont("Segoe UI")
        font.setPixelSize(30)
        painter.setFont(font)
        painter.setPen(Qt.GlobalColor.white)
        step = width // len(LEVELS)
        for i, level in enumerate(LEVELS):
            left, across = (i * step, step) if wide else (i * step + step // 4, step // 2)
            top, down = (0, height) if wide else (height // 2 - step // 4, step // 2)
            nits[top:top + down, left:left + across] = level
            painter.drawText(QRect(i * step, height * 3 // 4, step, 50), Qt.AlignmentFlag.AlignCenter, str(level))
        painter.end()
        rows = np.frombuffer(text.constBits(), np.uint8).reshape(height, text.bytesPerLine())[:, :width]
        nits = np.where(rows > 127, 20.0 if not wide else 0.0, nits)
        cards.append((pq10(nits), grey, grey))
    return cards


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds', type=float, default=60.0)
    parser.add_argument('--fps', type=float, default=24000 / 1001)
    parser.add_argument('--jitter', type=float, default=10.0)
    parser.add_argument('--leap', action='store_true')
    parser.add_argument('--runtime', action='store_true')
    parser.add_argument('--hdr', action='store_true')
    parser.add_argument('--light', action='store_true')
    args = parser.parse_args()

    first = ROOT / "runtime" if args.runtime else ROOT / "build_py314" / "python" / "Release"
    sys.path[:0] = [str(first), str(ROOT / "runtime")]
    if args.light:
        os.environ['SYLC_HDR_DISPLAY_ADAPT'] = '0'      # the light as it is written
    keep = [os.add_dll_directory(str(p)) for p in (first, ROOT / "runtime")]
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication
    import mvc_demuxer_cpp
    from sylc import shutter_policy as policy
    from sylc.shutter_output import ShutterOutputWindow

    app = QApplication([])
    screen = policy.choose_screen(policy.screens())
    if screen is None:
        print("no screen of 240 Hz or more")
        return 2
    window = ShutterOutputWindow(screen)
    widget = window.display_widget
    if args.light:
        cards = light_cards()
        pairs = [(cards[0], cards[0])]

        def another_card(event):
            if event.key() == Qt.Key.Key_Space:
                cards.reverse()
                pairs[0] = (cards[0], cards[0])
        window.key_unused.connect(another_card)
    else:
        pairs = in_hdr10(moving_pictures()) if args.hdr else moving_pictures()
    if args.hdr or args.light:
        widget.yuv_matrix_sel, widget.tone_peak_nits = 2, 1000.0
        widget.set_source_hdr(True)
        widget.transfer_sel = 1 if widget._hdr else 2
        print("shown in HDR" if widget._hdr else "Windows' HDR is off: converted to SDR")
    settings = {}
    if args.leap:
        import json
        try:
            settings = json.loads((Path.home() / '.sylc3d_player.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            settings = {}
    widget.configure(screen, args.fps, policy.Calibration.from_settings(settings), policy.allowed_beats(settings),
                     policy.leap_program(settings), use_leap=args.leap)
    window.leave_requested.connect(app.quit)
    window.open_on_screen()
    print(f"{mvc_demuxer_cpp.__file__}\n{screen.device}, {screen.hz} Hz, beat {widget.beat}")

    length = 1.0 / args.fps
    lead = 0.045
    dice = random.Random(5)
    began = time.perf_counter() + 0.3
    state = {'n': 0, 'slowest': 0.0}
    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setSingleShot(True)

    def deliver():
        n = state['n']
        heard = began + n * length + lead
        left, right = pairs[n % len(pairs)]
        widget.video_time_ms = 1000.0 * n * length
        widget.due_in_ms = (heard - time.perf_counter()) * 1000.0
        started = time.perf_counter()
        if not widget.set_frame_yuv_views(left, right):
            print("the output refused a picture")
            app.quit()
            return
        state['slowest'] = max(state['slowest'], time.perf_counter() - started) if n > 5 else 0.0
        state['n'] = n + 1
        at = began + state['n'] * length + dice.uniform(-args.jitter, args.jitter) / 1000.0
        timer.start(max(0, int((at - time.perf_counter()) * 1000)))

    timer.timeout.connect(deliver)
    timer.start(300)

    looks = []

    def look():
        now = widget.stats()
        if now:
            looks.append(now)
            print(policy.journal_line(now, looks[-2] if len(looks) > 1 else None))
            window.set_row_short(now['row_short'])
            if now['failed']:
                print("FAILED:", now['failure'])
                app.quit()

    looking = QTimer()
    looking.timeout.connect(look)
    looking.start(2000)
    QTimer.singleShot(int(args.seconds * 1000), app.quit)
    app.exec()
    timer.stop(), looking.stop()
    final = looks[-1] if looks else {}
    settled = next((s for s in looks if s['relief']), {})
    window.close()
    if not final:
        print("nothing was shown")
        return 1
    print("\nwhole run, relief on:", policy.journal_line(final, settled))
    print(f"{state['n']} pictures delivered, slowest delivery {1000 * state['slowest']:.1f} ms, "
          f"lit {final['lit']}, card priority {final['gpu_priority']}, "
          f"screen's beat lost {final['screen_restarts']} times, {final['stale']} pictures without a clock")
    share = policy.on_time_share(final, settled)
    good = share is not None and share >= 0.98 and final['shorter'] == 0
    print("GOOD" if good else "NOT GOOD ENOUGH")
    del keep
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
