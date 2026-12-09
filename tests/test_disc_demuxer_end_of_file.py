# -*- coding: utf-8 -*-
"""The native demuxers of Blu-ray streams deliver the LAST access unit of a file.

A transport stream marks the START of a PES packet only: the demuxers took a
packet as finished when the next one of the same stream began, so the packet
in progress when the file ended never left them. On real discs that was the
last access unit (decoding order) of every 3D clip, and the last two of every
2D clip. The streams below are built here: transport packets, PAT/PMT and PES
headers are real, the "pictures" are marked filler (nothing is decoded).

That last access unit ends, in each view, with an end-of-sequence unit, as on
the discs. It is handed out without it: see
test_the_last_access_unit_comes_without_its_end_of_sequence.
"""

import importlib
import os
from pathlib import Path
import sys

import pytest


BASE_PID, DEP_PID, PMT_PID = 0x1011, 0x1012, 0x0100
FIRST_PTS = 600 * 90000          # Blu-ray clocks do not start at zero
TICKS = 3600                     # 40 ms a picture: whole milliseconds


def _native_module():
    if os.name != "nt" or sys.version_info[:2] != (3, 14):
        pytest.skip("The bundled native demuxer targets CPython 3.14 on Windows")
    runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
    if str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))
    if hasattr(os, "add_dll_directory"):
        globals()["_DLL_DIRECTORY_HANDLE"] = os.add_dll_directory(str(runtime_dir))
    try:
        return importlib.import_module("mvc_demuxer_cpp")
    except ImportError as exc:
        pytest.skip(f"Native demuxer unavailable: {exc}")


# ---- a transport stream, built by hand ----

def _crc32_mpeg(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) if crc & 0x80000000 else (crc << 1)
            crc &= 0xFFFFFFFF
    return crc


class _Muxer:
    """192-byte Blu-ray transport packets, one continuity counter per PID."""

    def __init__(self):
        self.out = bytearray()
        self._counters = {}

    def _packet(self, pid, chunk, start):
        counter = self._counters.get(pid, 0)
        self._counters[pid] = (counter + 1) & 0x0F
        head = bytes([0x47, (0x40 if start else 0) | (pid >> 8), pid & 0xFF])
        if len(chunk) == 184:
            body = bytes([0x10 | counter]) + chunk
        else:                                   # stuffing in an adaptation field
            fill = 183 - len(chunk)
            field = bytes([fill]) + (b"\x00" + b"\xFF" * (fill - 1) if fill else b"")
            body = bytes([0x30 | counter]) + field + chunk
        packet = head + body
        assert len(packet) == 188
        self.out += b"\x00\x00\x00\x00" + packet     # the 4-byte arrival time

    def section(self, pid, table_id, table_id_extension, body):
        inner = (bytes([table_id_extension >> 8, table_id_extension & 0xFF,
                        0xC1, 0x00, 0x00]) + body)
        length = len(inner) + 4
        section = bytes([table_id, 0xB0 | (length >> 8), length & 0xFF]) + inner
        section += _crc32_mpeg(section).to_bytes(4, "big")
        payload = b"\x00" + section                 # pointer field
        self._packet(pid, payload + b"\xFF" * (184 - len(payload)), True)

    def tables(self, streams):
        self.section(0, 0x00, 1, bytes([0x00, 0x01, 0xE0 | (PMT_PID >> 8), PMT_PID & 0xFF]))
        body = bytes([0xE0 | (BASE_PID >> 8), BASE_PID & 0xFF, 0xF0, 0x00])
        for pid, stream_type in streams:
            body += bytes([stream_type, 0xE0 | (pid >> 8), pid & 0xFF, 0xF0, 0x00])
        self.section(PMT_PID, 0x02, 1, body)

    def pes(self, pid, pts, dts, elementary):
        def stamp(prefix, value):
            return bytes([(prefix << 4) | ((value >> 29) & 0x0E) | 1,
                          (value >> 22) & 0xFF, ((value >> 14) & 0xFE) | 1,
                          (value >> 7) & 0xFF, ((value << 1) & 0xFE) | 1])
        header = (b"\x00\x00\x01\xE0\x00\x00" + bytes([0x80, 0xC0, 10])
                  + stamp(3, pts) + stamp(1, dts))
        data = header + elementary
        for at in range(0, len(data), 184):
            self._packet(pid, data[at:at + 184], at == 0)


def _filler(seed, size):
    """Bytes that never form a start code (no zero)."""
    return bytes(((seed * 31 + i * 7) % 251) + 1 for i in range(size))


def _mark(view, index):
    return b"<%s%04d>" % (view, index)


END_OF_SEQUENCE = b"\x00\x00\x00\x01\x0A"
END_OF_STREAM = b"\x00\x00\x00\x01\x0B"


def _nal_types(annexb):
    types, at = [], annexb.find(b"\x00\x00\x01")
    while 0 <= at < len(annexb) - 3:
        types.append(annexb[at + 3] & 0x1F)
        at = annexb.find(b"\x00\x00\x01", at + 3)
    return types


def _base_unit(index, key, size):
    unit = b"\x00\x00\x00\x01\x09\x10"                          # access unit delimiter
    if key:
        unit += b"\x00\x00\x00\x01\x67\x64\x40\x29" + _filler(1, 20)   # SPS
        unit += b"\x00\x00\x00\x01\x68\xEE\x3C\x80"                     # PPS
    unit += b"\x00\x00\x00\x01" + (b"\x65" if key else b"\x41")         # slice
    return unit + _mark(b"B", index) + _filler(index, size)


def _dep_unit(index, key, size):
    unit = b"\x00\x00\x00\x01\x18\x10"                          # view delimiter
    if key:
        unit += b"\x00\x00\x00\x01\x6F\x80\x40\x29" + _filler(2, 20)   # subset SPS
    return unit + b"\x00\x00\x00\x01\x74" + _mark(b"D", index) + _filler(index + 500, size)


def _clock(count, reordered):
    """(pts, dts) in ticks of each access unit, in decoding order. Reordered:
    I P B B P B B ... as on a disc with B pictures, where the last access unit
    of the file is not the last picture shown."""
    shown = list(range(count))
    if reordered:
        shown = [0]
        for anchor in range(3, count, 3):
            shown += [anchor, anchor - 2, anchor - 1]
        shown += [n for n in reversed(range(count)) if n not in shown]
    # the decoding clock runs one picture ahead of the first one shown
    return [(FIRST_PTS + TICKS * (n + 1), FIRST_PTS + TICKS * k) for k, n in enumerate(shown)]


def _expected_ms(count, reordered):
    return [(pts - _clock(count, reordered)[0][0]) // 90 for pts, _ in _clock(count, reordered)]


def _closing(index, count, closing):
    """What ends the stream of a view after its last access unit."""
    return closing if index == count - 1 else b""


def _write_2d(path, count, size=400, closing=END_OF_SEQUENCE):
    mux = _Muxer()
    mux.tables([(BASE_PID, 0x1B)])
    for index, (pts, dts) in enumerate(_clock(count, False)):
        mux.pes(BASE_PID, pts, dts,
                _base_unit(index, index == 0, size) + _closing(index, count, closing))
    path.write_bytes(mux.out)


BASE_SIZE, DEP_SIZE = 28000, 3000


def _write_disc(root, count, reordered, group=8, base_size=BASE_SIZE, dep_size=DEP_SIZE,
                closing=END_OF_SEQUENCE):
    """A minimal disc tree: the interleaved file (dependent extent first, as
    on a disc) and the two streams it is made of."""
    stream = root / "BDMV" / "STREAM"
    (stream / "SSIF").mkdir(parents=True)
    clock = _clock(count, reordered)
    both, base, dep = _Muxer(), _Muxer(), _Muxer()
    both.tables([(BASE_PID, 0x1B), (DEP_PID, 0x20)])
    base.tables([(BASE_PID, 0x1B)])
    dep.tables([(DEP_PID, 0x20)])
    for first in range(0, count, group):
        units = range(first, min(first + group, count))
        for index in units:
            unit = _dep_unit(index, index == 0, dep_size) + _closing(index, count, closing)
            for mux in (both, dep):
                mux.pes(DEP_PID, *clock[index], unit)
        for index in units:
            unit = _base_unit(index, index == 0, base_size) + _closing(index, count, closing)
            for mux in (both, base):
                mux.pes(BASE_PID, *clock[index], unit)
    ssif = stream / "SSIF" / "00001.ssif"
    ssif.write_bytes(both.out)
    (stream / "00001.m2ts").write_bytes(base.out)
    (stream / "00002.m2ts").write_bytes(dep.out)
    assert ssif.stat().st_size > 1024 * 1024       # below that it is not read as a disc file
    return ssif, stream / "00001.m2ts", stream / "00002.m2ts"


def _read_all(demuxer, limit=1000):
    """[(timestamp ms, base bytes, dependent bytes)] until the demuxer has no more."""
    units = []
    failures = 0
    while len(units) < limit:
        ok, base, dep = demuxer.read_next_frame_pair()
        if not ok:
            at_eof = getattr(demuxer, "at_eof", None)
            failures += 1
            if at_eof is None or at_eof() or failures > 20:
                break
            continue
        units.append((int(base["timestamp"]), bytes(base["data"]), bytes(dep["data"])))
    return units


def _assert_every_unit(units, count, reordered, views):
    assert [ts for ts, _, _ in units] == _expected_ms(count, reordered)
    for index, (_, base, dep) in enumerate(units):
        assert _mark(b"B", index) in base
        if views == 2:
            assert _mark(b"D", index) in dep
    # and nothing of a neighbour: one access unit each
    assert all(base.count(b"<B") == 1 for _, base, _ in units)


COUNT = 48


@pytest.mark.parametrize("reordered", [False, True], ids=["no-b-pictures", "b-pictures"])
def test_the_interleaved_file_gives_its_last_access_unit(tmp_path, reordered):
    native = _native_module()
    ssif, _, _ = _write_disc(tmp_path, COUNT, reordered)
    demuxer = native.MVCSSIFDemuxer()
    assert demuxer.open(str(ssif))
    try:
        units = _read_all(demuxer)
        _assert_every_unit(units, COUNT, reordered, views=2)
        assert demuxer.at_eof()
        assert demuxer.read_next_frame_pair()[0] is False      # and it stays ended
    finally:
        demuxer.close()


@pytest.mark.parametrize("reordered", [False, True], ids=["no-b-pictures", "b-pictures"])
def test_the_two_stream_files_give_their_last_access_unit(tmp_path, reordered):
    native = _native_module()
    _, base, dep = _write_disc(tmp_path, COUNT, reordered)
    demuxer = native.MVCSSIFDemuxer()
    assert demuxer.open_dual(str(base), str(dep))
    try:
        units = _read_all(demuxer)
        _assert_every_unit(units, COUNT, reordered, views=2)
        assert demuxer.at_eof()
    finally:
        demuxer.close()


def test_a_2d_stream_gives_its_last_access_units(tmp_path):
    native = _native_module()
    path = tmp_path / "00001.m2ts"
    _write_2d(path, 12)
    demuxer = native.MVCM2TSDemuxer()
    assert demuxer.open(str(path))
    try:
        units = _read_all(demuxer)
        _assert_every_unit(units, 12, False, views=1)
        assert demuxer.read_next_frame_pair()[0] is False
    finally:
        demuxer.close()


@pytest.mark.parametrize("closing", [END_OF_SEQUENCE, END_OF_SEQUENCE + END_OF_STREAM, b""],
                         ids=["end-of-sequence", "end-of-sequence-and-stream", "nothing"])
@pytest.mark.parametrize("way", ["interleaved", "two-files"])
def test_the_last_access_unit_comes_without_its_end_of_sequence(tmp_path, way, closing):
    """Each view of a disc stream ends with an end-of-sequence unit. The player
    gives a decoder the base view of an access unit, then its dependent view:
    that unit would reach the decoder between the two eyes of the last picture
    and empty it (measured on real clips: the picture does not come out). The
    last access unit is handed out whole, without the units that close the
    stream; every other byte of every access unit is the one of the file."""
    native = _native_module()
    ssif, base, dep = _write_disc(tmp_path, COUNT, False, closing=closing)
    demuxer = native.MVCSSIFDemuxer()
    if way == "interleaved":
        assert demuxer.open(str(ssif))
    else:
        assert demuxer.open_dual(str(base), str(dep))
    try:
        units = _read_all(demuxer)
    finally:
        demuxer.close()
    assert len(units) == COUNT
    for index, (_, base_bytes, dep_bytes) in enumerate(units):
        assert base_bytes == _base_unit(index, index == 0, BASE_SIZE)
        assert dep_bytes == _dep_unit(index, index == 0, DEP_SIZE)


def test_the_last_access_unit_of_a_2d_stream_comes_without_its_end_of_sequence(tmp_path):
    native = _native_module()
    path = tmp_path / "00001.m2ts"
    _write_2d(path, 12, closing=END_OF_SEQUENCE + END_OF_STREAM)
    demuxer = native.MVCM2TSDemuxer()
    assert demuxer.open(str(path))
    try:
        units = _read_all(demuxer)
    finally:
        demuxer.close()
    assert len(units) == 12
    for index, (_, base_bytes, _dep) in enumerate(units):
        assert _mark(b"B", index) in base_bytes
        assert not {10, 11} & set(_nal_types(base_bytes))
    assert units[-1][1].endswith(_filler(11, 400)[-16:])     # nothing else was cut


def test_reading_the_end_twice_gives_the_same_access_units(tmp_path):
    """The end of the file leaves nothing behind: after a seek back, the same
    access units come out again, the last one included and only once."""
    native = _native_module()
    ssif, _, _ = _write_disc(tmp_path, COUNT, False)
    demuxer = native.MVCSSIFDemuxer()
    assert demuxer.open(str(ssif))
    try:
        first = _read_all(demuxer)
        assert demuxer.seek(0)
        assert not demuxer.at_eof()
        second = _read_all(demuxer)
        assert first == second
        assert len(second) == COUNT
    finally:
        demuxer.close()


def test_a_file_cut_inside_a_packet_does_not_give_its_unfinished_access_unit(tmp_path):
    """Only a file that ends on a whole packet ends its last PES packet. A copy
    cut short stops like before: the access unit it was cut in is not handed
    to a decoder as if it were whole."""
    native = _native_module()
    ssif, _, _ = _write_disc(tmp_path, COUNT, False)
    whole = ssif.read_bytes()
    ssif.write_bytes(whole[:-100])
    demuxer = native.MVCSSIFDemuxer()
    assert demuxer.open(str(ssif))
    try:
        units = _read_all(demuxer)
        assert [ts for ts, _, _ in units] == _expected_ms(COUNT, False)[:-1]
    finally:
        demuxer.close()
