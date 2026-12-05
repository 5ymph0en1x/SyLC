"""Where the native MVC pipeline may start decoding after a seek.

It used to wait for an IDR. On a BD3D whose IDRs are ten seconds apart
(*Dawn of the Planet of the Apes*: 602.9 s, 612.9 s) a seek then landed up to
ten seconds late, and the sound was re-anchored there. Blu-ray entry points, I
pictures that carry their parameter sets, come about once a second; decoding
from one gives pictures identical, both eyes and every plane, to decoding from
the IDR before it, once the open GOP's leading pictures are not fed (measured
on three discs, see _is_bd_entry_point). Starting anywhere else is not safe:
from a P picture the first pictures are wrong, and from an I picture without
its SPS (*Avatar*, 2009) edge264 rejected 203 access units in a row.
"""
import inspect

from sylc import mvc_decoder as md


def _nal(nal_type, payload=b'\x80'):
    return b'\x00\x00\x00\x01' + bytes([0x60 | nal_type]) + payload


# Slice headers: first_mb_in_slice = 0 (bit '1'), then slice_type as ue(v).
I_SLICE = b'\x88\x84'     # '1' '0001000' -> ue = 7 -> I (7 % 5 == 2)
B_SLICE = b'\xa0\x84'     # '1' '010'     -> ue = 1 -> B
AUD, SPS, PPS, SEI, SUBSET_SPS = 9, 7, 8, 6, 15


def _au(*nals):
    return b''.join(nals)


def _escape(rbsp):
    """Insert emulation prevention bytes the way an encoder must."""
    out, zeros = bytearray(), 0
    for b in rbsp:
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def test_the_slice_type_is_read_from_the_first_slice_header():
    assert md._annexb_first_slice_type(_au(_nal(AUD), _nal(1, I_SLICE))) == 2
    assert md._annexb_first_slice_type(_au(_nal(AUD), _nal(1, B_SLICE))) == 1
    assert md._annexb_first_slice_type(_au(_nal(1, b'\xc0'))) == 0     # '1' '1' -> P
    assert md._annexb_first_slice_type(_au(_nal(SPS), _nal(PPS))) is None


def test_emulation_prevention_bytes_do_not_shift_the_header():
    # first_mb_in_slice with 23 leading zero bits puts 00 00 01 in the header,
    # which an encoder must write 00 00 03 01; slice_type 7 (I) follows.
    bits = '0' * 23 + '1' + '0' * 23 + '0001000' + '1'
    bits += '0' * (-len(bits) % 8)
    rbsp = bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
    escaped = _escape(rbsp)
    assert escaped != rbsp and bytes([0, 0, 3]) in escaped
    assert md._annexb_first_slice_type(_au(_nal(1, escaped))) == 2


def test_an_i_picture_with_its_parameter_sets_is_an_entry_point():
    base = _au(_nal(AUD), _nal(SPS), _nal(PPS), _nal(SEI), _nal(1, I_SLICE))
    dep = _au(_nal(SUBSET_SPS), _nal(20, I_SLICE))
    assert md._is_bd_entry_point(base, dep)
    assert md._is_bd_entry_point(base, b'')                    # 2D: no dependent view
    assert md._native_start_decision(base, dep, False) == 'entry'


def test_pictures_decoding_cannot_start_from_are_refused():
    i_without_sps = _au(_nal(AUD), _nal(PPS), _nal(1, I_SLICE))
    b_with_sps = _au(_nal(SPS), _nal(PPS), _nal(1, B_SLICE))
    i_base = _au(_nal(SPS), _nal(PPS), _nal(1, I_SLICE))
    dep_without_subset_sps = _au(_nal(20, I_SLICE))
    assert not md._is_bd_entry_point(i_without_sps)               # the Avatar 2009 case
    assert not md._is_bd_entry_point(b_with_sps)
    assert not md._is_bd_entry_point(i_base, dep_without_subset_sps)
    for base in (i_without_sps, b_with_sps):
        assert md._native_start_decision(base, b'', False) is None


def test_idrs_and_flagged_keyframes_still_come_first():
    idr = _au(_nal(SPS), _nal(PPS), _nal(5, I_SLICE))
    assert md._native_start_decision(idr, b'', False) == 'idr'
    assert md._native_start_decision(b'', b'', True) == 'flagged'


def test_the_switch_restores_idr_only_starts(monkeypatch):
    base = _au(_nal(SPS), _nal(PPS), _nal(1, I_SLICE))
    monkeypatch.setenv('SYLC_MVC_ENTRY_POINTS', '0')
    assert md._entry_points_enabled() is False
    assert md._native_start_decision(base, b'', False,
                                     md._entry_points_enabled()) is None
    monkeypatch.delenv('SYLC_MVC_ENTRY_POINTS')
    assert md._entry_points_enabled() is True


def test_garbage_is_never_an_entry_point():
    for junk in (b'', bytes([0, 0, 1]), bytes([0, 0, 1, 0x67]), b'\xff' * 64,
                 _au(_nal(SPS), _nal(1, b''))):
        assert md._is_bd_entry_point(junk) is False


def test_the_native_pipeline_hides_the_leading_pictures_of_an_entry_point():
    """The rule lives in _run_native_pipeline; pin that it is there."""
    source = inspect.getsource(md.MVCDecoderThread._run_native_pipeline)
    assert '_native_start_decision(' in source
    assert 'float(ts_ms) < leading_before_ms' in source
