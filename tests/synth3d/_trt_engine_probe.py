# tests/synth3d/_trt_engine_probe.py
"""Subprocess-isolated helper for test_trt_optin.py.

Leading underscore: pytest's default discovery (test_*.py / *_test.py) never
collects this as a test module.

A real run against a local ort_tensorrt installation showed that an
incomplete native TensorRT/cuDNN assembly does not fail gracefully with a
Python exception -- it HARD-CRASHES the process (observed: "Invalid handle.
Cannot load symbol cudnnCreate", process exits abnormally, no Python
traceback, no pytest output at all). Running that call in-process would take
the whole pytest session down with it. This script isolates ONE such call
(either mode) in its OWN process: the caller in test_trt_optin.py runs this
via subprocess.run() and inspects the return code / captured output, so a
native crash here becomes an ordinary, reportable test FAILURE, never a dead
pytest host.

Modes:
  engine   -- one mvc_demuxer_cpp.depth_infer_test() call (fresh DepthEngine,
              no NativeRenderer/SharedDepthService involved).
  renderer -- one NativeRenderer + set_synth3d() + poll-to-running-or-error
              (the production integration path), using the same hidden-HWND
              recipe as tests/synth3d/conftest.py / bench_depth_models.py.

Usage:  _trt_engine_probe.py <mode> <model> <ort_dir> [<timeout_s>]
        [--side N] [--width W --height H]

`--side` (round 4) is the square inference grid the graph was exported for.
Paired `--width`/`--height` override it for fixed rectangular exports. The depth
presets ship 518 exports next to the 756 ones, and TensorRT's engine cache is
keyed PER GRAPH, so setup_tensorrt.py has to be able to point this script at
each of them in turn. It defaults to 756, which keeps every round-3 invocation
(positional only) byte-identical in behaviour.

Prints exactly one line starting with "RESULT=" on a clean run (OK or a
graceful ORT/Python-level error); a missing/garbled RESULT line combined with
a non-zero or abnormal return code means the process itself died.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
# mvc_demuxer_cpp now lives in runtime\ (promoted) or the build output; the
# repo root only hosts the entry point. Same order rule as
# tests/test_cut_gate.py: the build output wins over runtime\.
for _candidate in (os.path.join(ROOT, "build_py314", "python", "Release"),
                   os.path.join(ROOT, "runtime"),
                   ROOT):
    if os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)
_DLL_HANDLES = [
    os.add_dll_directory(path)
    for path in (os.path.join(ROOT, "runtime"),
                 os.path.join(ROOT, "ort_tensorrt"))
    if os.path.isdir(path)
]


def _rgb_scene():
    import numpy as np
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = np.linspace(40, 120, 480, dtype=np.uint8)[:, None, None]
    img[280:460, 200:440] = (200, 180, 160)
    return img


def _run_engine(model, ort_dir, width, height):
    import mvc_demuxer_cpp
    t0 = time.monotonic()
    try:
        kwargs = {"side": width}
        if height != width:
            kwargs.update(grid_width=width, grid_height=height)
        d, provider = mvc_demuxer_cpp.depth_infer_test(
            model, ort_dir, _rgb_scene(), return_provider=True, **kwargs)
    except Exception as e:
        print(f"RESULT=EXCEPTION elapsed={time.monotonic() - t0:.3f} message={e}")
        return 1
    elapsed = time.monotonic() - t0
    if provider != "TensorRT":
        print(f"RESULT=PROVIDER_FAILED provider={provider} elapsed={elapsed:.3f}")
        return 1

    # VALUE GATE (fix round 1, F1): a clean engine BUILD is not proof of a
    # numerically correct one -- trt_fp16_enable=1 could run a fp32-trained
    # artifact on fp16 kernels and silently produce garbage. _rgb_scene()
    # above is construction-identical to test_depth_engine.py's _scene()
    # (same zeros/linspace/square layout), so that test's own polarity slices
    # apply verbatim: a near (bright square) region must score higher than a
    # far (gradient sky) region, or this is NOT a passing result regardless
    # of the engine having built without error.
    #
    # These slices were derived in 756x756 output space. Scale each axis
    # independently so a rectangular graph probes the same source regions.
    sx, sy = width / 756.0, height / 756.0
    sq = float(d[int(450 * sy):int(710 * sy),
                 int(245 * sx):int(510 * sx)].mean())
    sky = float(d[int(70 * sy):int(300 * sy),
                  int(130 * sx):int(625 * sx)].mean())
    print(f"VALUE_GATE sq={sq:.4f} sky={sky:.4f}")
    if not (sq > sky):
        print(f"RESULT=VALUE_GATE_FAILED elapsed={elapsed:.3f} sq={sq:.4f} sky={sky:.4f} "
              f"(polarity inverted/degenerate -- the engine built cleanly but produced "
              f"numerically wrong output)")
        return 1

    print(f"RESULT=OK provider={provider} elapsed={elapsed:.3f} shape={d.shape} sq={sq:.4f} sky={sky:.4f}")
    return 0


def _make_hwnd():
    # Verbatim recipe from tests/synth3d/conftest.py / bench_depth_models.py:
    # message-only STATIC window tried first, hidden top-level fallback if
    # DXGI rejects it.
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    hwnd_message = wintypes.HWND(-3)

    def create(message_only):
        parent = hwnd_message if message_only else None
        style = 0 if message_only else 0x00000000
        return user32.CreateWindowExW(0, "STATIC", "sylc_trt_probe", style,
                                      0, 0, 16, 16, parent, None, None, None)

    import mvc_demuxer_cpp

    def accepts(hwnd):
        r = mvc_demuxer_cpp.NativeRenderer()
        ok = r.initialize(int(hwnd), 64, 64, False)
        r.shutdown()
        return bool(ok)

    hwnd = create(message_only=True)
    if not hwnd or not accepts(hwnd):
        if hwnd:
            user32.DestroyWindow(hwnd)
        hwnd = create(message_only=False)
    return hwnd, user32


def _run_renderer(model, ort_dir, timeout_s, width, height):
    import numpy as np
    import mvc_demuxer_cpp

    W, H = 640, 360
    hwnd, user32 = _make_hwnd()
    if not hwnd:
        print("RESULT=EXCEPTION elapsed=0.000 message=could not create a D3D test window")
        return 1

    r = mvc_demuxer_cpp.NativeRenderer()
    t0 = time.monotonic()
    try:
        if not r.initialize(int(hwnd), W, H, False):
            print(f"RESULT=EXCEPTION elapsed={time.monotonic() - t0:.3f} "
                  f"message=initialize failed: {r.last_error()}")
            return 1
        kwargs = {"side": width}
        if height != width:
            kwargs.update(grid_width=width, grid_height=height)
        if not r.set_synth3d(True, 2.0, 0.5, False, model_path=model,
                             ort_dir=ort_dir, **kwargs):
            print(f"RESULT=EXCEPTION elapsed={time.monotonic() - t0:.3f} "
                  f"message=set_synth3d failed: {r.last_error()}")
            return 1

        y = np.full((H, W), 128, np.uint8)
        u = np.full((H // 2, W // 2), 128, np.uint8)
        v = np.full((H // 2, W // 2), 128, np.uint8)
        deadline = time.monotonic() + timeout_s
        last_poll = 0.0
        status = r.synth3d_status()
        while time.monotonic() < deadline:
            r.set_yuv_frame(y, u, v)
            r.present(0)
            now = time.monotonic()
            if now - last_poll >= 0.5:
                last_poll = now
                status = r.synth3d_status()
                if "state=running" in status or "state=error" in status:
                    break
            time.sleep(0.02)
        elapsed = time.monotonic() - t0
        # Sanctioned adjacent fix (reviewer minor i): the loop above can also
        # exit via plain TIMEOUT (deadline reached, status never reached
        # state=running/state=error) or via state=error -- neither of those
        # is "OK". Report each honestly instead of always claiming success.
        if "state=running" in status:
            print(f"RESULT=OK elapsed={elapsed:.3f} status={status}")
            return 0
        if "state=error" in status:
            print(f"RESULT=STATE_ERROR elapsed={elapsed:.3f} status={status}")
            return 1
        print(f"RESULT=TIMEOUT elapsed={elapsed:.3f} status={status}")
        return 1
    finally:
        try:
            r.set_synth3d(False)
        except Exception:
            pass
        r.shutdown()
        user32.DestroyWindow(hwnd)


def _flag(argv, name, default=None):
    """Pops `--name VALUE` / `--name=VALUE` out of `argv` (in place).

    Hand-rolled rather than argparse so the POSITIONAL round-3 form
    (`<mode> <model> <ort_dir> [<timeout_s>]`) keeps working untouched: flags
    are removed first, whatever is left is read positionally exactly as before.
    """
    for i, arg in enumerate(argv):
        if arg == name:
            if i + 1 >= len(argv):
                return default
            value = argv[i + 1]
            del argv[i:i + 2]
            return value
        if arg.startswith(name + "="):
            value = arg.split("=", 1)[1]
            del argv[i]
            return value
    return default


def main():
    argv = list(sys.argv[1:])
    side = int(_flag(argv, "--side", "756"))
    width = int(_flag(argv, "--width", str(side)))
    height = int(_flag(argv, "--height", str(width)))
    if (width <= 0 or height <= 0):
        print("RESULT=EXCEPTION elapsed=0.000 message=grid must be positive")
        return 2
    model_flag = _flag(argv, "--model")
    if not argv:
        print("RESULT=EXCEPTION elapsed=0.000 message=no mode given")
        return 2
    mode, rest = argv[0], argv[1:]
    model = model_flag if model_flag is not None else (rest.pop(0) if rest else "")
    ort_dir = rest.pop(0) if rest else ""
    if mode == "engine":
        return _run_engine(model, ort_dir, width, height)
    if mode == "renderer":
        timeout_s = float(rest.pop(0)) if rest else 300.0
        return _run_renderer(model, ort_dir, timeout_s, width, height)
    print(f"RESULT=EXCEPTION elapsed=0.000 message=unknown mode {mode!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
