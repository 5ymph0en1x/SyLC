# -*- coding: utf-8 -*-
"""One assumption for an HDR source (PQ / HLG) whose matrix or primaries are
not tagged: BT.2020, on screen and at export alike (the display shader
already takes BT.2020 primaries for every PQ / HLG picture).
SYLC_HDR_UNTAGGED_BT2020=0 brings back the older guesses (matrix by picture
width on screen, BT.709 at export)."""

import shutil
import subprocess

import pytest

from sylc import export_sdr as xs
from sylc import lavf_hevc_source as lhs
from sylc import mvhevc_exporter as me

ENV = 'SYLC_HDR_UNTAGGED_BT2020'


@pytest.mark.parametrize(('cs', 'trc', 'width', 'want'), [
    ('unspecified', 'smpte2084', 3840, ('bt2020nc', 'smpte2084')),
    (None, 'arib-std-b67', 1920, ('bt2020nc', 'arib-std-b67')),
    ('reserved', 'smpte2084', 720, ('bt2020nc', 'smpte2084')),
    ('unknown', None, 1920, ('709', None)),                  # SDR: as before
    ('unspecified', 'unspecified', 720, ('601', None)),
    ('bt709', 'smpte2084', 3840, ('bt709', 'smpte2084')),    # a tag is never overruled
])
def test_the_decoder_takes_an_untagged_hdr_picture_as_bt2020(monkeypatch, cs, trc, width, want):
    monkeypatch.delenv(ENV, raising=False)
    assert lhs.resolve_color_names(cs, trc, width) == want


def test_the_switch_brings_back_the_width_guess_on_screen(monkeypatch):
    monkeypatch.setenv(ENV, '0')
    assert lhs.resolve_color_names('unspecified', 'smpte2084', 3840) == ('709', 'smpte2084')


def test_the_assumption_is_one_rule(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert xs.untagged_hdr_bt2020('smpte2084') and xs.untagged_hdr_bt2020('ARIB-STD-B67')
    assert not xs.untagged_hdr_bt2020('bt709') and not xs.untagged_hdr_bt2020(None)
    assert not xs.untagged_hdr_bt2020('smpte2084', {ENV: '0'})
    assert all(xs.untagged(t) for t in (None, '', 'unknown', 'Unspecified', 'reserved', 'n/a'))
    assert not xs.untagged('bt2020nc')


def _clip(tmp_path, transfer, name):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        pytest.skip('ffmpeg not on PATH')
    out = tmp_path / name
    params = 'log-level=error' + (f':transfer={transfer}' if transfer else '')
    r = subprocess.run([ffmpeg, '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'testsrc2=size=640x240:rate=24:duration=1', '-c:v', 'libx265',
                        '-pix_fmt', 'yuv420p10le', '-x265-params', params, str(out)],
                       capture_output=True)
    if r.returncode:
        pytest.skip('this ffmpeg cannot make a 10-bit HEVC clip')
    return str(out)


def test_the_export_takes_an_untagged_hdr_file_as_bt2020(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    m = me.probe_metadata(_clip(tmp_path, 'smpte2084', 'pq.mkv'))
    assert m['src_transfer'] == 'smpte2084'
    assert (m['colorprim'], m['colormatrix']) == ('bt2020', 'bt2020nc')
    monkeypatch.setenv(ENV, '0')
    m = me.probe_metadata(str(tmp_path / 'pq.mkv'))
    assert (m['colorprim'], m['colormatrix']) == ('bt709', 'bt709')


def test_an_untagged_sdr_file_is_not_touched(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    m = me.probe_metadata(_clip(tmp_path, None, 'sdr.mkv'))
    assert (m['colorprim'], m['colormatrix'], m['transfer']) == ('bt709', 'bt709', 'bt709')


def test_an_untagged_hdr_file_is_converted_to_sdr_with_the_bt2020_matrix(tmp_path, monkeypatch):
    from sylc.stereo_eye_order import LEFT_FIRST
    monkeypatch.delenv(ENV, raising=False)
    a = me.PackedAdapter({'path': _clip(tmp_path, 'smpte2084', 'sbs.mkv'), 'kind': 'packed',
                          'packing': 'sbs', 'eye_order': LEFT_FIRST}, {'picture': 'sdr'})
    assert a.metadata()['sdr_matrix_sel'] == 2


def test_the_ffmpeg_chain_converts_an_untagged_hdr_file(tmp_path, monkeypatch):
    # zscale refused it ("no path between colorspaces"): 2D->3D of such a film
    # and the SDR rollback of a packed one both died on it
    from sylc.stereo_eye_order import LEFT_FIRST
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv('SYLC_EXPORT_SDR_GPU', '0')
    a = me.PackedAdapter({'path': _clip(tmp_path, 'smpte2084', 'sbs.mkv'), 'kind': 'packed',
                          'packing': 'sbs', 'eye_order': LEFT_FIRST},
                         {'picture': 'sdr', 'max_frames': 3})
    assert a.metadata()['tonemap']
    try:
        frames = list(a.frames())
    finally:
        a.close()
    assert a.error is None and len(frames) == 3
    assert a.metadata()['tonemap_filter'].startswith(
        'setparams=color_primaries=bt2020:colorspace=bt2020nc,zscale')


@pytest.mark.parametrize('space', ['bt2020nc', 'bt2020c', 'bt709', '709', 'smpte170m', 'bt470bg', '601', ''])
def test_the_screen_and_the_export_read_a_matrix_tag_alike(space):
    # review lot 3: one rule for the matrix, on screen and at export
    from types import SimpleNamespace
    from sylc.native_decoder_mixin import hevc_color_selectors
    screen = hevc_color_selectors(SimpleNamespace(color_space=space, color_trc='smpte2084'), False)[0]
    assert screen == xs.matrix_sel_for(space)
    assert xs.matrix_sel_for(me._map_matrix(space) or '') == screen or space in ('', )


def test_an_hdr_file_tagged_bt601_is_converted_with_the_bt601_matrix(tmp_path, monkeypatch):
    from sylc.stereo_eye_order import LEFT_FIRST
    ffmpeg = shutil.which('ffmpeg')
    out = tmp_path / 'pq601.mkv'
    r = subprocess.run([ffmpeg, '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'testsrc2=size=640x240:rate=24:duration=1', '-c:v', 'libx265', '-pix_fmt',
                        'yuv420p10le', '-x265-params',
                        'log-level=error:transfer=smpte2084:colorprim=bt2020:colormatrix=smpte170m',
                        str(out)], capture_output=True)
    if r.returncode:
        pytest.skip('this ffmpeg cannot make a 10-bit HEVC clip')
    a = me.PackedAdapter({'path': str(out), 'kind': 'packed', 'packing': 'sbs',
                          'eye_order': LEFT_FIRST}, {'picture': 'sdr'})
    m = a.metadata()
    assert m['sdr_matrix_sel'] == 0 and m['src_matrix_sel'] == 0     # as the screen reads it
