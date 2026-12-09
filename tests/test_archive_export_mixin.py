"""Behavioural tests for archive/export/ISO coordination extraction."""

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from sylc.archive_export_mixin import ArchiveExportMixin
from sylc.stereo_eye_order import LEFT_FIRST, RIGHT_FIRST, UNKNOWN


class _Action:
    def __init__(self, checked=False):
        self._checked = checked

    def isChecked(self):
        return self._checked


class _Harness(ArchiveExportMixin):
    def __init__(self):
        self._active_iso_mount = None
        self._pending_iso_mount = None
        self._deferred_iso_dismounts = []
        self._export_job = None
        self.video_3d_info = {}
        self.controls_overlay = SimpleNamespace(
            export_eye_left_action=_Action(),
            export_eye_right_action=_Action(),
        )


class _Job:
    def __init__(self, running=True, wait_result=True, source_desc=None):
        self.running = running
        self.wait_result = wait_result
        self.source_desc = source_desc or {}
        self.cancelled = False
        self.waited = []
        self.deleted = False

    def isRunning(self):
        return self.running

    def cancel(self):
        self.cancelled = True

    def wait(self, timeout_ms):
        self.waited.append(timeout_ms)
        return self.wait_result

    def deleteLater(self):
        self.deleted = True


def test_mounted_iso_letters_are_normalised_and_deduplicated():
    player = _Harness()
    player._active_iso_mount = ('one.iso', 'q:\\')
    player._pending_iso_mount = ('two.iso', 'Q:')

    assert player._mounted_iso_letters() == {'Q'}


def test_export_eye_order_user_override_wins_and_keeps_duration():
    player = _Harness()
    player.controls_overlay.export_eye_right_action = _Action(True)
    player.video_3d_info = {'duration': '123.5'}

    desc = player._export_desc_with_eye_order(
        {'path': 'feature.mkv'}, LEFT_FIRST, 'container metadata')

    assert desc['eye_order'] == RIGHT_FIRST
    assert desc['eye_order_source'] == 'user override'
    assert desc['duration_s'] == 123.5


def test_export_eye_order_preserves_unknown_as_not_signalled():
    player = _Harness()

    desc = player._export_desc_with_eye_order({}, UNKNOWN, 'ignored')

    assert desc == {
        'eye_order': UNKNOWN,
        'eye_order_source': 'not signalled',
    }


def test_half_packed_detection_uses_layout_dimensions():
    player = _Harness()
    player.video_3d_info = {'stereo_mode': 'sbs', 'width': 1920, 'height': 1080}
    assert player._is_half_packed_source() is True

    player.video_3d_info['width'] = 3840
    assert player._is_half_packed_source() is False

    player.video_3d_info = {'stereo_mode': 'tab', 'width': 1920, 'height': 1080}
    assert player._is_half_packed_source() is True


def test_export_output_defaults_next_to_writable_source():
    player = _Harness()
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / 'My Feature.mkv'

        result = player._resolve_export_out_path(str(source))

        assert result == os.path.join(directory, 'My Feature_MVHEVC.mov')


def test_running_export_reports_all_source_drive_letters():
    player = _Harness()
    player._export_job = _Job(source_desc={
        'path': r'R:\\BDMV\\STREAM\\00000.m2ts',
        'dep_path': r'S:\\BDMV\\STREAM\\00001.m2ts',
    })

    assert player._export_job_source_drives() == {'R', 'S'}


def test_iso_dismount_is_deferred_while_export_reads_drive():
    player = _Harness()
    player._export_job = _Job(source_desc={
        'path': r'R:\\BDMV\\STREAM\\00000.m2ts',
    })
    mount = (r'I:\\images\\movie.iso', 'R:')

    assert player._dismount_iso_or_defer(mount) is False
    assert player._deferred_iso_dismounts == [mount]

    # Repeating the request must not duplicate the deferred operation.
    assert player._dismount_iso_or_defer(mount) is False
    assert player._deferred_iso_dismounts == [mount]


def test_stop_export_cancels_and_joins_before_dropping_reference():
    player = _Harness()
    job = _Job(running=True, wait_result=True)
    player._export_job = job

    assert player._stop_export_job(timeout_ms=2500) is True
    assert job.cancelled is True
    assert job.waited == [2500]
    assert job.deleted is True
    assert player._export_job is None


def test_stop_export_keeps_running_job_owned_after_timeout():
    player = _Harness()
    job = _Job(running=True, wait_result=False)
    player._export_job = job

    assert player._stop_export_job(timeout_ms=10) is False
    assert player._export_job is job
    assert job.deleted is False


if __name__ == '__main__':
    import unittest

    unittest.main()


# ---- HDR export lot 1: HDR or SDR, said in the name and in the window ----
def test_an_sdr_export_of_an_hdr_source_says_so_in_its_name():
    player = _Harness()
    assert player._export_picture_name(r'C:\x\F_MVHEVC.mov', 'sdr') == r'C:\x\F_MVHEVC_SDR.mov'
    assert player._export_picture_name(r'C:\x\F_MVHEVC.mov', 'hdr') == r'C:\x\F_MVHEVC.mov'
    assert player._export_picture_name(r'C:\x\F_MVHEVC.mov', None) == r'C:\x\F_MVHEVC.mov'


def test_the_progress_window_names_the_picture():
    player = _Harness()
    player.hevc_media_info = SimpleNamespace(color_trc='arib-std-b67')
    assert player._export_picture_label({'kind': 'mvhevc'}, 'hdr') == 'HDR (HLG)'
    player.hevc_media_info = None
    player.video_3d_info = {'hevc_transfer': 'smpte2084'}
    assert player._export_picture_label({'kind': 'mvhevc'}, 'hdr') == 'HDR (PQ)'
    assert player._export_picture_label({'kind': 'mvhevc'}, 'sdr') == 'SDR (converted from HDR)'
    assert player._export_picture_label({'kind': 'mvhevc'}, None) is None


def test_a_whole_export_takes_the_menu_choice():
    player = _Harness()
    player.controls_overlay.export_picture = lambda: 'sdr'
    assert player._whole_export_picture() == 'sdr'
    player.controls_overlay = SimpleNamespace()
    assert player._whole_export_picture() is None


# ---- export-range lot 4: the player hands its playlist to the export ----
_SEGS = [{'path': 'a.ssif', 'duration_s': 10.0, 'in_s': 600.0, 'out_s': 610.0},
         {'path': 'b.ssif', 'duration_s': 5.0, 'in_s': 600.0, 'out_s': 605.0}]


class _DiscHarness(_Harness):
    def __init__(self, three_d=True):
        super().__init__()
        self._three_d = three_d
        self.current_file_path = 'a.ssif'
        self._pending_feature_segments = list(_SEGS)
        self.video_3d_info = {'stereo_mode': 'mvc', 'duration': 15.0}

    def _content_is_3d(self):
        return self._three_d

    def _synth3d_model_path(self):
        return 'model.onnx', 0

    def _synth3d_ort_dir(self, model):
        return 'ort'


def test_a_3d_disc_played_by_playlist_hands_its_segments():
    desc = _DiscHarness()._current_export_source_desc()
    assert desc['kind'] == 'mvc' and desc['segments'] == _SEGS


def test_a_2d_disc_converted_hands_its_segments():
    player = _DiscHarness(three_d=False)
    player._synth3d_active = True
    desc = player._current_export_source_desc()
    assert desc['kind'] == 'synth3d' and desc['segments'] == _SEGS


def test_a_file_pair_hands_no_segments(tmp_path):
    player = _DiscHarness()
    base, dep = tmp_path / 'b.m2ts', tmp_path / 'd.m2ts'
    base.write_bytes(b'x')
    dep.write_bytes(b'x')
    player._bd_dual_active, player._bd_dual_file_pair = True, (str(base), str(dep))
    assert 'segments' not in player._current_export_source_desc()


def test_a_single_file_hands_no_segments():
    player = _DiscHarness()
    player._pending_feature_segments = None
    assert 'segments' not in player._current_export_source_desc()


# ---- HDR export lot 2: the menu pair for a side-by-side / top-bottom source ----
class _MenuHarness(_Harness):
    def __init__(self, kind, hdr=True):
        super().__init__()
        self.kind, self.hdr = kind, hdr
        self.nvenc_loads = []
        self.hdr_loads = []
        self.refreshed = 0

    def _range_source_is_hdr(self, desc):
        known = (getattr(self, '_range_hdr_known', None) or {}).get(desc.get('path'))
        return known if known is not None else self.hdr

    def _range_load_nvenc(self, done):
        self.nvenc_loads.append(done)

    def _export_load_hdr(self, path, done):
        self.hdr_loads.append((path, done))

    def _update_export_menu_state(self):
        self.refreshed += 1


def test_the_menu_pair_of_an_mvhevc_hdr_source_keeps_hdr_offered(monkeypatch):
    from sylc import nvenc_mvhevc as nv
    monkeypatch.setattr(nv, '_probed', (False, 'no NVIDIA adapter'))
    player = _MenuHarness('mvhevc')
    assert player._export_pictures_state({'kind': 'mvhevc'}) == (True, None, None)   # copied as it is


def test_the_menu_pair_of_a_packed_hdr_source_follows_nvenc(monkeypatch):
    from sylc import nvenc_mvhevc as nv
    monkeypatch.delenv(nv.ENV, raising=False)
    player = _MenuHarness('packed')
    monkeypatch.setattr(nv, '_probed', (True, 'MVHEVC10 OK'))
    assert player._export_pictures_state({'kind': 'packed'}) == (True, None, None)
    monkeypatch.setattr(nv, '_probed', (False, 'no NVIDIA adapter'))
    offered, why, wait = player._export_pictures_state({'kind': 'packed'})
    assert offered and 'NVIDIA GPU' in why and wait is None
    monkeypatch.setenv(nv.ENV, '0')
    monkeypatch.setattr(nv, '_probed', None)
    offered, why, wait = player._export_pictures_state({'kind': 'packed'})
    assert offered and 'SYLC_EXPORT_HDR=0' in why and not player.nvenc_loads


def test_while_the_gpu_answers_hdr_waits_in_the_menu(monkeypatch):
    # review lot 2: HDR stays the choice and waits with its reason (spec 7.4)
    from sylc import nvenc_mvhevc as nv
    monkeypatch.delenv(nv.ENV, raising=False)
    monkeypatch.setattr(nv, '_probed', None)
    player = _MenuHarness('packed')
    offered, why, wait = player._export_pictures_state({'kind': 'packed'})
    assert offered and why is None and 'Checking whether this GPU' in wait
    player._export_pictures_state({'kind': 'packed'})
    assert len(player.nvenc_loads) == 1                       # asked once
    player.nvenc_loads[0]((True, 'MVHEVC10 OK'))
    assert player.refreshed == 1


def test_an_unknown_hdr_status_is_asked_off_the_menu(monkeypatch):
    # review lot 2: a source the analysis could not tell (H.264, older analysis)
    player = _MenuHarness('packed', hdr=None)
    desc = {'kind': 'packed', 'path': 'G:/sbs.mkv'}
    assert player._export_pictures_state(desc) == (False, None, None)
    player._export_pictures_state(desc)
    (path, done), = player.hdr_loads                          # asked once
    assert path == 'G:/sbs.mkv'
    done(True)
    assert player.refreshed == 1 and player._range_hdr_known['G:/sbs.mkv'] is True
    monkeypatch.setattr('sylc.nvenc_mvhevc._probed', (True, 'MVHEVC10 OK'))
    assert player._export_pictures_state(desc) == (True, None, None)


def test_no_menu_pair_for_sdr_2d_to_3d_or_no_source():
    assert _MenuHarness('packed', hdr=False)._export_pictures_state({'kind': 'packed'}) == (False, None, None)
    assert _MenuHarness('mvc')._export_pictures_state({'kind': 'mvc'}) == (False, None, None)
    assert _MenuHarness('packed')._export_pictures_state(None) == (False, None, None)


def test_the_menu_asks_the_hdr_status_off_the_gui_thread(monkeypatch, qt_app):
    import threading
    import time
    from PySide6.QtWidgets import QWidget
    from sylc import mvhevc_exporter as me
    on_gui = []

    def probe(path):
        on_gui.append(threading.current_thread() is threading.main_thread())
        return {'src_transfer': 'arib-std-b67'}
    monkeypatch.setattr(me, 'probe_metadata', probe)
    player = _Harness()
    owner = QWidget()
    player.controls_overlay_owner = lambda: owner
    got = []
    ArchiveExportMixin._export_load_hdr(player, 'G:/sbs.mkv', got.append)
    deadline = time.monotonic() + 5.0
    while not got and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)
    assert got == [True] and on_gui == [False]


# ---- HDR export lot 3: a 2D HDR film converted to 3D ----
def test_the_menu_pair_of_a_2d_to_3d_hdr_film_follows_nvenc(monkeypatch):
    from sylc import nvenc_mvhevc as nv
    monkeypatch.delenv(nv.ENV, raising=False)
    player = _MenuHarness('synth3d')
    monkeypatch.setattr(nv, '_probed', (True, 'MVHEVC10 OK'))
    assert player._export_pictures_state({'kind': 'synth3d'}) == (True, None, None)
    monkeypatch.setattr(nv, '_probed', (False, 'no NVIDIA adapter'))
    offered, why, _wait = player._export_pictures_state({'kind': 'synth3d'})
    assert offered and 'NVIDIA GPU' in why


def test_the_progress_window_names_hlg_from_any_codec():
    player = _Harness()
    player.hevc_media_info = None
    player.video_3d_info = {'hevc_transfer': None, 'video_transfer': 'arib-std-b67'}
    assert player._export_picture_label({'kind': 'synth3d'}, 'hdr') == 'HDR (HLG)'
