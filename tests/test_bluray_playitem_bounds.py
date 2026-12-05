"""A Blu-ray PlayItem may play only part of its clip.

The playlist gives every PlayItem an IN and an OUT on its clip's 45 kHz clock;
the clip's own presentation window is in its CLPI. These tests build both files
byte for byte and check what the disc loader hands the players: absolute
bounds, how much of the clip is left out, and the mpv EDL that plays the audio.
"""
import struct

from sylc import bluray_disc


def _clpi(windows):
    """A CLPI whose SequenceInfo holds one ATC sequence with these STC windows
    [(start_45k, end_45k), ...]."""
    seq = bytearray()
    seq += b"\x00"                     # reserved
    seq += bytes([1])                  # number_of_ATC_sequences
    seq += struct.pack(">I", 0)        # SPN_ATC_start
    seq += bytes([len(windows)])       # number_of_STC_sequences
    seq += b"\x00"                     # offset_STC_id
    for start, end in windows:
        seq += struct.pack(">HIII", 0x1001, 0, start, end)
    body = struct.pack(">I", len(seq)) + bytes(seq)
    header = b"HDMV0200" + struct.pack(">IIIII", 40, 0, 0, 0, 0)
    header += b"\x00" * (40 - len(header))
    return header + body


def _mpls(items):
    """An MPLS with these PlayItems [(clip, in_45k, out_45k, stc_id), ...]."""
    play = bytearray()
    for clip, tin, tout, stc in items:
        body = clip.encode("ascii") + b"M2TS" + b"\x00\x01" + bytes([stc])
        body += struct.pack(">II", tin, tout) + b"\x00" * 16
        play += struct.pack(">H", len(body)) + body
    playlist = struct.pack(">IHHH", 6 + len(play), 0, len(items), 0) + bytes(play)
    header = b"MPLS0200" + struct.pack(">III", 64, 0, 0)
    header += b"\x00" * (64 - len(header))
    return header + playlist


def _disc(tmp_path, clips, playlists):
    bdmv = tmp_path / "BDMV"
    for sub in ("PLAYLIST", "CLIPINF", "STREAM"):
        (bdmv / sub).mkdir(parents=True)
    for name, windows in clips.items():
        (bdmv / "CLIPINF" / f"{name}.clpi").write_bytes(_clpi(windows))
        (bdmv / "STREAM" / f"{name}.m2ts").write_bytes(b"\x47" * 192)
    for name, items in playlists.items():
        (bdmv / "PLAYLIST" / name).write_bytes(_mpls(items))
    return tmp_path


S = 45000  # ticks per second


def test_the_clip_window_is_read_from_its_clpi(tmp_path):
    path = tmp_path / "00001.clpi"
    path.write_bytes(_clpi([(600 * S, 7200 * S), (8000 * S, 9000 * S)]))
    assert bluray_disc._clip_presentation_window(str(path), 0) == (600 * S, 7200 * S)
    assert bluray_disc._clip_presentation_window(str(path), 1) == (8000 * S, 9000 * S)
    assert bluray_disc._clip_presentation_window(str(path), 2) is None


def test_an_unreadable_or_truncated_clpi_gives_no_window(tmp_path):
    missing = tmp_path / "none.clpi"
    assert bluray_disc._clip_presentation_window(str(missing)) is None
    good = _clpi([(600 * S, 7200 * S)])
    for cut in (4, 12, 30, len(good) - 3):
        path = tmp_path / f"cut{cut}.clpi"
        path.write_bytes(good[:cut])
        assert bluray_disc._clip_presentation_window(str(path)) is None
    other = tmp_path / "other.clpi"
    other.write_bytes(b"MPLS" + good[4:])
    assert bluray_disc._clip_presentation_window(str(other)) is None


def test_whole_clip_playitems_are_not_trimmed(tmp_path):
    """Every feature measured on real discs plays whole clips: nothing changes."""
    disc = _disc(tmp_path,
                 {"00001": [(600 * S, 1200 * S)], "00002": [(600 * S, 900 * S)]},
                 {"00800.mpls": [("00001", 600 * S, 1200 * S, 0),
                                 ("00002", 600 * S, 900 * S, 0)]})
    _, info = bluray_disc.find_feature(str(disc))
    segs = info["segments"]
    assert [s["clip"] for s in segs] == ["00001", "00002"]
    assert [s["duration_s"] for s in segs] == [600.0, 300.0]
    for s in segs:
        assert s["trim_head_s"] == 0.0 and s["trim_tail_s"] == 0.0
        assert not bluray_disc.segment_is_trimmed(s)
    assert segs[0]["in_s"] == 600.0 and segs[0]["out_s"] == 1200.0


def test_partial_playitems_carry_their_bounds(tmp_path):
    """The friend's case: a playlist that plays an extract of a clip."""
    disc = _disc(tmp_path,
                 {"00001": [(600 * S, 1200 * S)], "00002": [(600 * S, 900 * S)]},
                 {"00800.mpls": [("00001", 630 * S, 1100 * S, 0),
                                 ("00002", 600 * S, 900 * S, 0)]})
    _, info = bluray_disc.find_feature(str(disc))
    first, second = info["segments"]
    assert first["in_s"] == 630.0 and first["out_s"] == 1100.0
    assert first["trim_head_s"] == 30.0 and first["trim_tail_s"] == 100.0
    assert first["clip_start_s"] == 600.0 and first["clip_end_s"] == 1200.0
    assert first["duration_s"] == 470.0
    assert bluray_disc.segment_is_trimmed(first)
    assert not bluray_disc.segment_is_trimmed(second)


def test_authoring_rounding_at_the_clip_edges_is_not_a_cut(tmp_path):
    disc = _disc(tmp_path,
                 {"00001": [(600 * S, 1200 * S)], "00002": [(600 * S, 900 * S)]},
                 {"00800.mpls": [("00001", 600 * S + 900, 1200 * S - 900, 0),
                                 ("00002", 600 * S, 900 * S, 0)]})
    _, info = bluray_disc.find_feature(str(disc))
    assert not bluray_disc.segment_is_trimmed(info["segments"][0])  # 20 ms each side


def test_the_playitem_stc_sequence_selects_the_clip_window(tmp_path):
    disc = _disc(tmp_path,
                 {"00001": [(100 * S, 200 * S), (600 * S, 1200 * S)],
                  "00002": [(600 * S, 900 * S)]},
                 {"00800.mpls": [("00001", 600 * S, 1200 * S, 1),
                                 ("00002", 600 * S, 900 * S, 0)]})
    _, info = bluray_disc.find_feature(str(disc))
    assert not bluray_disc.segment_is_trimmed(info["segments"][0])


def test_a_missing_clpi_keeps_the_whole_clip_behaviour(tmp_path):
    disc = _disc(tmp_path,
                 {"00001": [(600 * S, 1200 * S)], "00002": [(600 * S, 900 * S)]},
                 {"00800.mpls": [("00001", 630 * S, 1100 * S, 0),
                                 ("00002", 600 * S, 900 * S, 0)]})
    (disc / "BDMV" / "CLIPINF" / "00001.clpi").unlink()
    _, info = bluray_disc.find_feature(str(disc))
    first = info["segments"][0]
    assert first["in_s"] == 630.0
    assert not bluray_disc.segment_is_trimmed(first)


def _edl_segment(path, **extra):
    seg = {"m2ts": path, "duration_s": 10.0, "trim_head_s": 0.0, "trim_tail_s": 0.0}
    seg.update(extra)
    return seg


def test_the_edl_of_whole_clips_is_unchanged():
    edl = bluray_disc.build_feature_edl([
        _edl_segment("D:/BDMV/STREAM/00001.m2ts", in_s=600.0),
        _edl_segment("D:/BDMV/STREAM/00002.m2ts", in_s=11.651)])
    assert edl == ("edl://%25%D:/BDMV/STREAM/00001.m2ts,length=10.000;"
                   "%25%D:/BDMV/STREAM/00002.m2ts,length=10.000")


def test_the_edl_starts_a_partial_playitem_at_its_in():
    """mpv reads an EDL start on the clip's stream clock (measured), like IN."""
    edl = bluray_disc.build_feature_edl([
        _edl_segment("D:/BDMV/STREAM/00001.m2ts", in_s=630.0, trim_head_s=30.0,
                     duration_s=470.0),
        _edl_segment("D:/BDMV/STREAM/00002.m2ts", in_s=600.0, trim_tail_s=5.0)])
    assert edl == ("edl://%25%D:/BDMV/STREAM/00001.m2ts,start=630.000000,length=470.000;"
                   "%25%D:/BDMV/STREAM/00002.m2ts,length=10.000")


def test_one_partial_playitem_alone_still_gets_an_edl():
    one_whole = [_edl_segment("D:/BDMV/STREAM/00001.m2ts", in_s=600.0)]
    assert bluray_disc.build_feature_edl(one_whole) == ""
    one_part = [_edl_segment("D:/BDMV/STREAM/00001.m2ts", in_s=600.0,
                             trim_tail_s=60.0)]
    assert bluray_disc.build_feature_edl(one_part) == (
        "edl://%25%D:/BDMV/STREAM/00001.m2ts,length=10.000")
