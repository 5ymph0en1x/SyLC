import ctypes
import tempfile
import unittest
from ctypes import wintypes
from pathlib import Path
from unittest.mock import patch

from sylc.player_memory_mixin import PlayerMemoryMixin


class _MemoryStore:
    def __init__(self):
        self.calls = []

    def remember(self, path, **fields):
        self.calls.append((path, fields))


class _Combo:
    def __init__(self, values):
        self.values = values
        self.index = -1
        self.blocked = []

    def findData(self, value):
        return self.values.index(value) if value in self.values else -1

    def blockSignals(self, blocked):
        self.blocked.append(blocked)

    def setCurrentIndex(self, index):
        self.index = index


class _PlayerMemoryHarness(PlayerMemoryMixin):
    def __init__(self):
        self.current_file_path = r'D:\BDMV\STREAM\00001.ssif'
        self._active_iso_mount = (r'I:\Images\film.iso', 'D:\\')
        self._pending_iso_mount = None
        self._playback_memory = _MemoryStore()
        self._file_memory = {}
        self._file_memory_applied = set()


def test_mounted_iso_path_is_the_stable_memory_identity():
    player = _PlayerMemoryHarness()
    assert player._memory_key_path() == r'I:\Images\film.iso'


def test_disc_memory_follows_the_medium_and_is_pinned_until_next_load():
    from sylc import disc_archiver as da
    from sylc.playback_memory import PlaybackMemory

    p = _PlayerMemoryHarness()
    p._active_iso_mount = None
    volume = 123

    def volume_info(root, name, length, serial, *args):
        ctypes.cast(serial, ctypes.POINTER(wintypes.DWORD))[0] = volume
        return 1

    with (
        tempfile.TemporaryDirectory() as root,
        patch.object(da._k32, 'GetDriveTypeW', return_value=da.DRIVE_CDROM),
        patch.object(da._k32, 'GetVolumeInformationW', volume_info),
        patch.object(da.os.path, 'getsize', return_value=48324009984),
    ):
        p._playback_memory = PlaybackMemory(Path(root) / 'titles.json')
        p._playback_memory.remember(p.current_file_path, resume_pos=1000)
        p._recall_for_file()
        assert p._file_memory == {}  # legacy record has no disc identity
        volume = 456
        p._remember_for_file(resume_pos=688.226)
        p._recall_for_file()
        assert p._file_memory == {}
        p._remember_for_file(resume_pos=42)
        volume = 123
        p.current_file_path = r'E:\BDMV\STREAM\00001.ssif'
        p._recall_for_file()
        assert p._file_memory['resume_pos'] == 688.226


def test_zero_serial_uses_clip_content_and_unreadable_volume_skips_memory():
    from sylc import disc_archiver as da

    with (
        tempfile.TemporaryDirectory() as root,
        patch.object(da._k32, 'GetDriveTypeW', return_value=da.DRIVE_CDROM),
        patch.object(da._k32, 'GetVolumeInformationW', return_value=1) as info,
    ):
        path = Path(root) / '00001.ssif'
        path.write_bytes(b'film A')
        first = da.optical_playback_key(str(path))
        assert first.startswith('optical:')
        path.write_bytes(b'film B')
        assert da.optical_playback_key(str(path)) != first
        info.return_value = 0
        assert da.optical_playback_key(str(path)) is None


def test_valid_remembered_presentation_wins_over_detection():
    player = _PlayerMemoryHarness()
    player._file_memory = {'stereo_mode': 'dual'}
    assert player._choose_initial_stereo_mode('mvc') == 'dual'


def test_unidentified_disc_keeps_current_choices_only_for_this_session():
    player = _PlayerMemoryHarness()
    player._file_memory_key = None
    player._remember_for_file(subtitle_track_kind='mpv', subtitle_track=9)
    assert player._file_memory == {'subtitle_track_kind': 'mpv', 'subtitle_track': 9}
    assert player._playback_memory.calls == []


def test_invalid_remembered_presentation_cannot_escape_the_known_set():
    player = _PlayerMemoryHarness()
    player._file_memory = {'stereo_mode': 'sideways-on-a-tuesday'}
    assert player._choose_initial_stereo_mode('mvc') == 'mvc'


def test_track_restore_is_idempotent_and_blocks_combo_signals():
    player = _PlayerMemoryHarness()
    player._file_memory = {'audio_track': 4}
    combo = _Combo([1, 4, 8])

    assert player._apply_remembered_track(combo, 'audio_track') == 4
    assert combo.index == 1
    assert combo.blocked == [True, False]
    assert player._apply_remembered_track(combo, 'audio_track') is None


if __name__ == '__main__':
    tests = [
        value for name, value in sorted(globals().items())
        if name.startswith('test_') and callable(value)
    ]
    suite = unittest.TestSuite(unittest.FunctionTestCase(test) for test in tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
