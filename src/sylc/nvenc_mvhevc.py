# -*- coding: utf-8 -*-
"""Launcher of tools/nvenc/sylc_nvenc_mvhevc.exe: the two-view (MV-HEVC)
Main 10 encoder on NVIDIA NVENC that keeps an HDR source HDR (HDR export,
lot 1). Same contract as the x265 the export drives: the side-by-side canvas,
here in 10 bits (yuv420p10le), on stdin; a raw two-view HEVC stream out.

x265 cannot do this: it refuses two views at any depth but 8 bits. Machines
without the capability keep HDR through the direct copy only."""

import logging
import os
import subprocess
import sys
import threading

logger = logging.getLogger(__name__)

# Rollback: '0' re-encodes no HDR source in HDR (the 8 December behaviour).
ENV = 'SYLC_EXPORT_HDR'


def _tool_path():
    """Next to the other tools (the frozen build's folder), else in the
    source tree this module lives in (tests run from there)."""
    from sylc.mvhevc_exporter import _ROOT
    rel = os.path.join('tools', 'nvenc', 'sylc_nvenc_mvhevc.exe')
    tree = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    for root in (_ROOT, tree):
        if os.path.isfile(os.path.join(root, rel)):
            return os.path.join(root, rel)
    return os.path.join(_ROOT, rel)


TOOL = _tool_path()
_NO_WINDOW = 0x08000000 if sys.platform == 'win32' else 0
TRANSFER_CODES = {'pq': 16, 'hlg': 18}
_probed = None
_lock = threading.Lock()


def allowed(environ=None):
    env = os.environ if environ is None else environ
    return env.get(ENV, '1') != '0'


def known():
    """The probe's answer if it already ran in this process, else None --
    never probes (safe on the GUI thread)."""
    return _probed


def available(timeout_s=20.0):
    """(True, 'MVHEVC10 OK') when a Main 10 two-view session really
    initialises on this machine, else (False, the reason). Runs the tool's
    probe once per process -- never call it on the GUI thread."""
    global _probed
    with _lock:
        if _probed is not None:
            return _probed
        if not os.path.isfile(TOOL):
            _probed = (False, f'{TOOL} is missing')
            return _probed
        try:
            r = subprocess.run([TOOL, '--probe'], capture_output=True, text=True,
                               timeout=timeout_s, creationflags=_NO_WINDOW)
            out = (r.stdout or '').strip()
            if r.returncode == 0 and out == 'MVHEVC10 OK':
                _probed = (True, out)
            else:
                why = out[3:] if out.startswith('NO ') else (r.stderr or out).strip()
                _probed = (False, why or f'probe exit code {r.returncode}')
        except (OSError, subprocess.TimeoutExpired) as e:
            _probed = (False, f'probe failed: {e}')
        logger.info('[EXPORT] NVENC two-view 10-bit: %s', _probed)
        return _probed


def command(width, height, fps_str, out_path, *, preset='quality', transfer='pq',
            primaries=9, matrix=9, full_range=False, mastering=None, max_cll=None,
            max_fall=None, keyint=48, cq=None):
    """The tool's command line for one encode (the canvas goes to stdin)."""
    cmd = [TOOL, '--width', str(int(width)), '--height', str(int(height)),
           '--fps', str(fps_str), '--preset', 'fast' if preset == 'fast' else 'quality',
           '--keyint', str(int(keyint)), '--primaries', str(int(primaries)),
           '--transfer', str(TRANSFER_CODES[transfer]), '--matrix', str(int(matrix)),
           '--range', 'full' if full_range else 'limited']
    if cq is not None:
        cmd += ['--cq', str(int(cq))]
    if mastering:
        m = mastering
        cmd += ['--master-display',
                'G(%d,%d)B(%d,%d)R(%d,%d)WP(%d,%d)L(%d,%d)' % (
                    *m['g'], *m['b'], *m['r'], *m['wp'], m['max_luma'], m['min_luma'])]
    if max_cll is not None:
        cmd += ['--max-cll', f'{int(max_cll)},{int(max_fall or 0)}']
    return cmd + ['--output', str(out_path)]
