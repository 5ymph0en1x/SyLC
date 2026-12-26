"""H.264 films with both eyes in one picture, as people really have them: no 3D
tag in the file, the layout only written in its name, any container.

Measured 2026-12-26 in the real player: every such file was shown as 2D with its
3D controls locked, so that no 3D output (Dual Projector included) could be used.
"""

import json
from types import SimpleNamespace

import pytest

from sylc import video_3d_analyzer as analyzer
from sylc.hevc_stereo_detect import packing_from_name


@pytest.mark.parametrize('name, size, layout', [
    ('Film.2010.3D.Half-SBS.1080p.x264.mkv', (1920, 1080), 'sbs'),
    ('Film.3D.HSBS.mp4', (1920, 1080), 'sbs'),
    ('Film.H-SBS.mkv', (1920, 1080), 'sbs'),
    ('film_fsbs.mkv', (3840, 1080), 'sbs'),
    ('Film full sbs.mp4', (3840, 804), 'sbs'),
    ('Film 3D SBS.mp4', (1920, 1080), 'sbs'),
    ('Film.3DSBS.mp4', (1920, 1080), 'sbs'),
    ('Film.3D.HOU.mkv', (1920, 1080), 'tab'),
    ('Film.3D.Half-OU.mkv', (1920, 1080), 'tab'),
    ('Film.3D.H-OU.mkv', (1920, 1080), 'tab'),
    ('Film.HTAB.mkv', (1920, 1080), 'tab'),
    ('Film.3D.TAB.mkv', (1920, 1080), 'tab'),
    ('Film.sbs.mkv', (3840, 1080), 'sbs'),          # the picture says so too
    ('Film.3D.mkv', (3840, 1080), 'sbs'),
])
def test_the_layout_is_read_in_the_name(name, size, layout):
    assert packing_from_name(name, *size) == layout


@pytest.mark.parametrize('name, size', [
    ('Vivre ou laisser mourir.mkv', (1920, 1080)),              # "ou": French for "or"
    ('Hou.Hsiao-Hsien.The.Assassin.mkv', (1920, 1080)),
    ('SBS.Inkigayo.E1000.1080i.ts', (1920, 1080)),              # a Korean channel
    ('Tabou.mkv', (1920, 1080)),
    ('Step.Up.3D.2010.mkv', (1920, 1080)),                      # 3D in the title only
    ('Racing.gameplay.mkv', (3840, 1080)),                      # a very wide screen
    ('Film.mkv', (1920, 804)),
])
def test_an_ordinary_film_stays_an_ordinary_film(name, size):
    assert packing_from_name(name, *size) is None


def _analyze(monkeypatch, name, **stream):
    monkeypatch.setattr(analyzer, '_resolve_external_tool', lambda _name: 'ffprobe')
    monkeypatch.setattr(analyzer, '_check_ffmpeg_runtime', lambda _path: None)
    monkeypatch.setattr(analyzer, '_probe_mvc_extension', lambda _path: False)
    found = {'codec_type': 'video', 'codec_name': 'h264', 'width': 1920, 'height': 1080, **stream}
    monkeypatch.setattr(analyzer.subprocess, 'run', lambda *_a, **_k: SimpleNamespace(
        stdout=json.dumps({'streams': [found], 'format': {}})))
    return analyzer.Video3DAnalyzer.analyze_file(name)


@pytest.mark.parametrize('ext', ['mp4', 'mov', 'avi', 'mkv', 'm2ts'])
def test_an_untagged_side_by_side_film_is_3d_in_any_container(monkeypatch, ext):
    info = _analyze(monkeypatch, f'Film.3D.HSBS.{ext}')
    assert (info['is_3d'], info['stereo_mode'], info['has_mvc_track']) == (True, 'sbs', False)


def test_what_the_file_says_wins_over_its_name(monkeypatch):
    info = _analyze(monkeypatch, 'Film.3D.HSBS.mkv', tags={'stereo_mode': 'top_bottom'})
    assert info['stereo_mode'] == 'tab'


def test_the_default_mono_tag_does_not_hide_what_the_name_says(monkeypatch):
    # "mono" is Matroska's default value: a program wrote it, a person the name.
    info = _analyze(monkeypatch, 'Film.3D.HSBS.mkv', tags={'stereo_mode': 'mono'})
    assert info['stereo_mode'] == 'sbs'


def test_hevc_keeps_its_own_detection(monkeypatch):
    # _try_start_hevc splits HEVC itself; marking it here would change its route.
    assert _analyze(monkeypatch, 'Film.3D.HSBS.mkv', codec_name='hevc')['is_3d'] is False


# ------------------------------------------------------- H.264 inside AVI

START = b'\x00\x00\x00\x01'


def _reader(extradata):
    from sylc.lavf_h264_demuxer import LavfH264Demuxer
    reader = LavfH264Demuxer()
    reader._note_extradata(extradata)
    return reader


def test_packets_that_already_carry_start_codes_are_left_as_they_are():
    reader = _reader(START + b'\x67\x4d\x40\x28')                   # AVI, raw .h264, .ts
    packet = START + b'\x67\x4d' + b'\x00\x00\x01\x65\x88\x84'
    assert reader._to_annexb(packet) == packet


def test_length_prefixed_packets_are_still_converted():
    reader = _reader(bytes([1, 0x64, 0, 0x28, 0xff]))               # avcC: MP4, MOV
    assert reader._to_annexb(b'\x00\x00\x00\x02\x65\x88') == START + b'\x65\x88'


def test_a_length_that_looks_like_a_start_code_is_a_length_in_mp4():
    reader = _reader(bytes([1, 0x64, 0, 0x28, 0xff]))
    assert reader._to_annexb(b'\x00\x00\x00\x01\x09') == START + b'\x09'


def test_without_extradata_the_packet_itself_tells():
    assert _reader(b'')._to_annexb(START + b'\x65\x88') == START + b'\x65\x88'


# ------------------------------------------- the shape of a half-width film
#
# A Half-SBS picture is as large as the ordinary film: each eye was squeezed to
# fit, and must be shown at the shape of the WHOLE picture. Measured in the real
# player: each projector received a 960x1080 picture between two black bands.

import numpy as np

from SyLC_3D_Player import PlayerWindow


def _planes(w, h):
    return (np.zeros((h, w), np.uint8), np.zeros((h // 2, w // 2), np.uint8),
            np.zeros((h // 2, w // 2), np.uint8))


class _Window:
    """The real aspect methods, over three plain widgets."""
    _note_packed_picture = PlayerWindow._note_packed_picture
    _hevc_source_aspect_baseline = PlayerWindow._hevc_source_aspect_baseline
    _glasses_eye_aspect = PlayerWindow._glasses_eye_aspect
    _apply_framepack_source_aspect = PlayerWindow._apply_framepack_source_aspect

    def __init__(self, mode='dual'):
        self.current_stereo_mode = mode
        self.widgets = [SimpleNamespace(source_aspect=0.0) for _ in range(3)]
        self.framepacking_window = SimpleNamespace(display_widget=self.widgets[1])

    def _display_widgets(self):
        return list(self.widgets)

    def _glasses_target_aspect(self, _fp):
        return 2.0 * self._glasses_eye_aspect()


@pytest.mark.parametrize('mode, size, aspect', [
    ('sbs', (1920, 1080), 1920 / 1080), ('tab', (1920, 1080), 1920 / 1080),
    ('sbs', (1920, 804), 1920 / 804),
    ('sbs', (3840, 1080), 0.0), ('tab', (1920, 2160), 0.0), ('sbs', (3840, 804), 0.0),
])
def test_each_eye_gets_the_shape_of_the_film(mode, size, aspect):
    window = _Window()
    window._note_packed_picture(_planes(*size), mode)
    assert [w.source_aspect for w in window.widgets] == pytest.approx([aspect] * 3)
    assert window._hevc_source_aspect_baseline() == pytest.approx(aspect)


def test_the_glasses_window_keeps_the_shape_of_the_pair():
    window = _Window(mode='glasses')
    window._note_packed_picture(_planes(1920, 1080), 'sbs')
    assert window.widgets[1].source_aspect == pytest.approx(2 * 1920 / 1080)
    assert window.widgets[0].source_aspect == pytest.approx(1920 / 1080)


def test_the_shape_is_pushed_once_not_at_every_frame():
    window = _Window()
    window._note_packed_picture(_planes(1920, 1080), 'sbs')
    window.widgets[0].source_aspect = 9.0
    window._note_packed_picture(_planes(1920, 1080), 'sbs')
    assert window.widgets[0].source_aspect == 9.0


def test_the_next_film_does_not_inherit_the_shape():
    from sylc.native_decoder_mixin import NativeDecoderMixin
    import inspect
    window = _Window()
    window._note_packed_picture(_planes(1920, 1080), 'sbs')
    window._forget_packed_picture = NativeDecoderMixin._forget_packed_picture.__get__(window)
    window._forget_packed_picture()
    assert window._hevc_source_aspect_baseline() == 0.0
    assert '_forget_packed_picture()' in inspect.getsource(NativeDecoderMixin._stop_hevc_decoder)
