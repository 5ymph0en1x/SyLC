# Shared fixtures for the synth3d (2D->3D) renderer tests.
#
# d3d_hwnd: a real-but-hidden Win32 HWND for NativeRenderer.initialize()'s swapchain.
# Adapted verbatim from tests/cast/conftest.py — the synth3d passes render into their
# own offscreen warp textures and the display draw goes to the backbuffer, so the
# window is never shown; it only has to be an HWND the DXGI flip-model swapchain
# accepts. A message-only window is tried first (cleanest: no taskbar entry, no
# paint) with a hidden top-level window (WS_OVERLAPPED, never shown) as the fallback
# if DXGI rejects it. The choice is validated by actually initializing a throwaway
# renderer — we never weaken the renderer's init contract.
import ctypes
import os
import sys
from pathlib import Path

import pytest

# Path bootstrap for this recovered pre-refactor corpus. Pre-refactor, the
# repo root held both the flat modules and the promoted pyd; today the entry
# point (SyLC_3D_Player.py) lives at the root and mvc_demuxer_cpp in runtime/.
# Same order rule as tests/test_cut_gate.py: the build output wins over
# runtime/ so a rebuild is tested before it is promoted, and the DLL directory
# must be registered explicitly (PATH is ignored for extension modules).
_ROOT = Path(__file__).resolve().parents[2]
for _candidate in reversed((_ROOT / "build_py314" / "python" / "Release",
                            _ROOT / "runtime",
                            _ROOT)):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
_BOOT_DLL_HANDLES = [
    os.add_dll_directory(str(path))
    for path in (_ROOT / "runtime", _ROOT / "ort_tensorrt")
    if path.is_dir()
]

try:
    from ctypes import wintypes
    _user32 = ctypes.windll.user32
except (AttributeError, ImportError, OSError):
    _user32 = None

if _user32 is not None:
    _user32.CreateWindowExW.restype = wintypes.HWND
    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,    # dwExStyle
        wintypes.LPCWSTR,  # lpClassName
        wintypes.LPCWSTR,  # lpWindowName
        wintypes.DWORD,    # dwStyle
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # x, y, w, h
        wintypes.HWND,     # hWndParent   (HWND_MESSAGE for a message-only window)
        wintypes.HMENU,    # hMenu
        wintypes.HINSTANCE,  # hInstance
        wintypes.LPVOID,   # lpParam
    ]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.DestroyWindow.argtypes = [wintypes.HWND]

    _HWND_MESSAGE = wintypes.HWND(-3)
    _WS_OVERLAPPED = 0x00000000


def _create_window(message_only):
    """Create a 16x16 window using the predefined 'STATIC' system class. Message-only
    windows parent to HWND_MESSAGE; the top-level fallback is never ShowWindow()n."""
    parent = _HWND_MESSAGE if message_only else None
    style = 0 if message_only else _WS_OVERLAPPED
    return _user32.CreateWindowExW(0, "STATIC", "sylc_synth3d_test", style,
                                   0, 0, 16, 16, parent, None, None, None)


def _swapchain_accepts(hwnd):
    """True if NativeRenderer.initialize() can build its swapchain on this HWND. When
    the native renderer is unavailable, returns True (the test module skips anyway)."""
    try:
        import mvc_demuxer_cpp
    except Exception:
        return True
    if not getattr(mvc_demuxer_cpp, "NATIVE_RENDERER_AVAILABLE", False):
        return True
    r = mvc_demuxer_cpp.NativeRenderer()
    ok = r.initialize(int(hwnd), 64, 64, False)
    r.shutdown()
    return bool(ok)


@pytest.fixture(scope="session")
def app():
    """Process-wide QApplication (pre-refactor this came from a root conftest
    that was not part of the recovered corpus). Never torn down: Qt forbids a
    second QApplication in one process."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def d3d_hwnd():
    """Yield a hidden HWND valid for the D3D11 swapchain; destroy it on teardown."""
    if _user32 is None:
        pytest.skip("Win32 user32 unavailable (non-Windows host)")
    hwnd = _create_window(message_only=True)
    if not hwnd or not _swapchain_accepts(hwnd):
        # DXGI rejected the message-only HWND -> hidden top-level fallback (never shown).
        if hwnd:
            _user32.DestroyWindow(hwnd)
        hwnd = _create_window(message_only=False)
        if not hwnd:
            pytest.skip("could not create a D3D test window")
    try:
        yield int(hwnd)
    finally:
        _user32.DestroyWindow(hwnd)


@pytest.fixture
def no_repo_root_trt_runtime(monkeypatch):
    """Hide THIS machine's real source-root `ort_tensorrt`.

    `_synth3d_ort_dir()` looks for an opt-in TensorRT runtime next to the
    executable and THEN under the hardcoded repo root. A test that builds a
    fake runtime under `tmp_path` and expects the DirectML fallback therefore
    only gets it while the real repo-root runtime happens not to attest the
    graph in question -- and round 4's probe attests every depth-preset graph
    on this machine, so that accident stopped holding. Blinding the second root
    (only the second: `tmp_path`'s own files stay real, marker included, since
    the per-graph gate has to actually READ it) makes those tests state what
    they mean regardless of what is installed on the machine running them.
    """
    real_exists = os.path.exists
    from sylc.runtime_paths import RUNTIME_DIR
    from sylc.synth3d_policy import _SOURCE_ROOT
    repo_trt = os.path.normcase(
        os.path.join(_SOURCE_ROOT, "ort_tensorrt"))
    # Post-refactor, `_synth3d_ort_dir()` gained a runtime\ rung between the
    # exe dir and the source root (the promoted DirectML home of a source
    # checkout). It must be blinded for the same reason the source-root
    # ort_tensorrt is: on this machine it really exists and would win before
    # the fallback these tests assert.
    runtime_ort = os.path.normcase(os.path.join(RUNTIME_DIR, "onnxruntime.dll"))

    def _exists(p):
        q = os.path.normcase(str(p))
        if q.startswith(repo_trt) or q == runtime_ort:
            return False
        return real_exists(p)

    monkeypatch.setattr(os.path, "exists", _exists)


@pytest.fixture
def d3d_hwnd_pair():
    """Two distinct hidden HWNDs for multi-surface renderer invariants."""
    if _user32 is None:
        pytest.skip("Win32 user32 unavailable (non-Windows host)")
    windows = []
    try:
        for _ in range(2):
            hwnd = _create_window(message_only=True)
            if not hwnd or not _swapchain_accepts(hwnd):
                if hwnd:
                    _user32.DestroyWindow(hwnd)
                hwnd = _create_window(message_only=False)
            if not hwnd:
                pytest.skip("could not create two D3D test windows")
            windows.append(hwnd)
        yield tuple(int(hwnd) for hwnd in windows)
    finally:
        for hwnd in windows:
            _user32.DestroyWindow(hwnd)
