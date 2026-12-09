# -*- coding: utf-8 -*-
"""HDR export lot 1, task 5: an HLG source is shown in HDR on an HDR display
and converted to SDR elsewhere, like PQ already is (the picture follows the
display). SYLC_HLG_RENDER=0 keeps the old legacy render."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _candidate in reversed((_ROOT / "build_py314" / "python" / "Release", _ROOT / "runtime")):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
_DLL_HANDLES = [os.add_dll_directory(str(p)) for p in (_ROOT / "runtime", _ROOT / "ort_tensorrt")
                if p.is_dir()]

from sylc.native_decoder_mixin import hevc_color_selectors  # noqa: E402


def test_hlg_display_selectors_do_not_reach_the_2d3d_depth_prep():
    # review I1: the depth prep reads 3 as "canonical PQ"; an HLG picture must
    # reach it untouched (0), as it did before HLG had display selectors
    native = pytest.importorskip('mvc_demuxer_cpp')
    prep = native.NativeRenderer.synth3d_prep_transfer
    for sel in (3, 4):
        for canonical in (0, 1):
            assert prep(sel, canonical) == 0
    assert prep(1, 1) == 3 and prep(2, 0) == 2 and prep(0, 1) == 0


@pytest.mark.parametrize(('cs', 'trc', 'hdr', 'want'), [
    ('bt2020nc', 'arib-std-b67', True, (2, 3)),
    ('bt2020nc', 'arib-std-b67', False, (2, 4)),
    ('bt2020nc', 'smpte2084', True, (2, 1)),
    ('bt2020nc', 'smpte2084', False, (2, 2)),
    ('bt709', 'bt709', True, (1, 0)),
    ('709', None, False, (1, 0)),
    (None, None, False, (0, 0)),
])
def test_the_picture_follows_the_display(cs, trc, hdr, want):
    mi = SimpleNamespace(color_space=cs, color_trc=trc)
    assert hevc_color_selectors(mi, hdr, environ={}) == want


def test_the_switch_keeps_hlg_on_the_legacy_render():
    mi = SimpleNamespace(color_space='bt2020nc', color_trc='arib-std-b67')
    assert hevc_color_selectors(mi, True, environ={'SYLC_HLG_RENDER': '0'}) == (2, 0)
