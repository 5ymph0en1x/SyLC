"""Build-provenance attestation of the embedded synth3d shader bytecode.

This file originally attested a byte-exact restored v5.2.1c GPU stereo
reference.  Ruling 2026-08-09: part of that bytecode has since drifted
DELIBERATELY (Stereo Lab in the render path, calibrated comfort projection in
the warp, matte and look-ahead inputs — see BUILD.md), and drifted resources
are pinned here as *build provenance* under their own name — never re-labelled
as v5.2.1c.  Functional chroma validation is owned by the lab-chroma baseline
protocol (tools_dev/lab_chroma_matrix.py against its committed baseline —
tests/test_lab_chroma_matrix.py), and the raw-pair geometry contract is pinned
behaviorally by the v521c reference tests in test_synth3d_renderer.py.

A hash mismatch here means the embedded bytecode changed: either an unintended
toolchain/source drift (investigate), or a conscious shader change — in which
case re-pin AND extend the drift table below; never silently."""

import ctypes
import hashlib
import os
from ctypes import wintypes

import pytest

import mvc_demuxer_cpp


pytestmark = pytest.mark.skipif(
    os.name != "nt", reason="the native renderer and PE resources are Windows-only")


# Still byte-identical to the v5.2.1c reference build — a real invariant kept
# under its true name.
_V521C_EXACT_SHA256 = {
    120: "db7be82a66c235a35c665721a9fb19a70cfae02b7959b51544a379417e3e38ce",  # VS_FULL
}

# Known, documented drift from v5.2.1c (ruling 2026-08-09) — resource id:
# (v5.2.1c reference sha256, current attested build sha256).
#   122 PS_WARP_LUMA         comfort projection + matte/look-ahead inputs;
#                            2026-08-10 thin-occluder analytic background
#                            preimage in the disocclusion fill (rivalry work,
#                            prior attested 1513f58e9a41...);
#                            2026-08-10 boundary-anchored disocclusion donor —
#                            wide-occluder fill anchored at the bisected
#                            reveal boundary, reconstruction taps reweighted
#                            0.80/0.14/0.06 and scaled by donor stretch
#                            (prior attested 0b73179ae6eb...);
#                            2026-08-10 face-close-up matte/geometry separation
#                            after proof on piece: coverage no longer scales
#                            disparity at all; RGBA matte fields independently
#                            carry raw alpha, support distance, reliability and
#                            effective alpha. Guard/contour modes share one
#                            geometry; the rejected screen-plane crush survives
#                            only behind an explicit process A/B rollback
#                            (prior local-rear attested 2445125d3251...);
#                            2026-08-10 CINEMA human close-up coherence:
#                            boundary samples may rise only toward a signed
#                            interior carrier, with an exact COMFORT/no-matte/
#                            non-boundary no-op and a separate process rollback
#                            (prior independent attested 14a34006b21e...);
#                            2026-08-10 official-release hardening: exact
#                            zero-disparity cut no-op, conditioned alpha unmix,
#                            background-agreement gate, hard contour budget and
#                            direction-only plate validation (prior close-up
#                            coherence attested 251c573c0861...);
#                            2026-08-10 spatial-donor photometric validation:
#                            a depth/luma-misregistered face boundary cannot
#                            donate skin into a wide disocclusion; both the
#                            analytic and boundary-mirror donor families are
#                            checked deeper on the selected rear side (prior
#                            official-release attested b266631a8bb8...);
#                            2026-08-10 plate straddle guard (Oblivion 30:00
#                            motion fringe): validated_plate_trust rejects a
#                            remembered colour whose donor bracket ramps
#                            monotonically across two layers while the donor
#                            itself disagrees with it — under depth-edge
#                            temporal lag the reveal band sits inside visible
#                            foreground and remembered sky was repainted over
#                            hair; alternating texture keeps its direction
#                            reversal and stays accepted.  temporal_fill
#                            cbuffer mode 2, rollback
#                            SYLC_SYNTH3D_PLATE_STRADDLE_GUARD=0 (prior
#                            spatial-donor validation attested 07af4dcf7b7f...)
#   123 PS_WARP_CHROMA       same rework as 122 (prior independent attested
#                            1b7f2e814344..., prior close-up coherence attested
#                            28e51472ac17..., prior spatial-donor validation
#                            attested 12af60f76be4...)
#   124 PS_DEPTH_VIEW_LUMA   follows the warp constant-buffer layout
#                            2026-12-06 local safety valve (122, 123 and the
#                            Lab sidecar 131): disp_for_nearness can give an
#                            unsafe texel the low-pass depth of its
#                            neighbourhood (GeometryLow, t11; constant c7.x)
#                            instead of 8 % of its own disparity. With c7.x = 0
#                            -- the native default and what every pinned warp
#                            test runs -- the arithmetic is the historical one
#                            (prior attested 122 ee185c098e16..., 123
#                            b3f1732d11a1..., 131 82698f1b9d47...).
#   125 PS_DEPTH_VIEW_CHROMA follows the warp constant-buffer layout
#   121 PS_DEPTH_PREP        2026-12-06 (plan, chantier 1.1): a PQ source is
#                            prepared for the depth model the same way on any
#                            display (selector 3: BT.2408 reference-white
#                            reading); SDR sources and the legacy PQ selectors
#                            1/2 (rollback SYLC_SYNTH3D_PREP_CANONICAL=0) run
#                            the unchanged code. Measured on Oblivion UHD vs its
#                            SDR master, tools_dev/compare_depth_prep.py.
#   126 PS_PLATE_ACCUM       official-release human acquisition veto: trusted
#                            matte support plus a two-pixel fringe can never
#                            enter background memory (previously exact v5.2.1c
#                            9c47b42e9a03...)
_V521C_DRIFT = {
    121: ("3befdca6a7264e1aa9e1ed0e45c9b806d8f0fe41f175d0f81ed14264a18ccae0",
          "a371951825a5b83440ac5f29210a6bd4380ee81f9252387d21d2846aca7b80a1"),
    122: ("240f4ec66ee2f9d53b355b3ed406d4b3d09ac488f38a4d55a3c2256734914ce7",
          "47b33a7c8e717e7738c5859686d1c489fd2742d67eae70f7b1e1566c4a479417"),
    123: ("aa84f59f338ea2cc1a765cd712b9e6411deb2d568c95e9ba52253c13121fe649",
          "05877c0f09550629323a68dad150e2d04f28a256b721ac502531ab3c659e22d5"),
    124: ("aa015a2998c0654d6894f3ba9a9b759138e4dbdbe927f6ef0f2bdbf04e504524",
          "515a337b2f16cdce9639c9b9d170ecb6e523d84fad9ae819219c3ca7f41eb970"),
    125: ("59796c237f62d48905b766c6389f3baeb1a39e3e715eac26c960a4a048bf9a5d",
          "711b88b8c4ab34df83a1897f3dfe1c82cd0f0e52f0785b2530ba8b05176c875c"),
    126: ("9c47b42e9a03560cbf2dc720810fb4452e83885c442716a422edb78182cc6bff",
          "b83215cb5ea6ce2a9f0aa160ee12729e00ce0b975289dc281abc7ae301d110f4"),
}
_ATTESTED_BUILD_SHA256 = {rid: cur for rid, (_, cur) in _V521C_DRIFT.items()}

# 131 PS_PROVENANCE (Lab sidecar): v5.2.1c reference was
# 8b8440f2855b1eb4f8a1019a1c955d6c5b8927fabae06b794dd5dabdda328e7d; drifted
# with the Stereo Lab rework (af768c343365...), then 2026-08-10 with the
# thin-occluder analytic background preimage (e48b1d777d4b...), then
# 2026-08-10 with the boundary-anchored disocclusion donor (9aaf4a75d134...),
# then 2026-08-10 with the local-rear face contour anchor (3db1845cea30...),
# then with matte/geometry separation plus independent effective-alpha
# reliability (79b2d48c996f...), the CINEMA close-up coherence limiter, and
# finally the 1080p face spatial-donor photometric validation (it compiles the
# same disp_for_nearness/warp_info; prior official-release cfb026bafe6f...).
_LAB_SIDECAR_SHA256 = {
    131: "45553c53a3041d3745814eee9357320902eb912bee61a4f0860fa6d12269efca",
}


def _shader_resource_hashes(module_path, expected):
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LoadLibraryExW.argtypes = (
        wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD)
    kernel32.LoadLibraryExW.restype = wintypes.HMODULE
    kernel32.FindResourceW.argtypes = (
        wintypes.HMODULE, wintypes.LPCWSTR, wintypes.LPCWSTR)
    kernel32.FindResourceW.restype = wintypes.HRSRC
    kernel32.SizeofResource.argtypes = (wintypes.HMODULE, wintypes.HRSRC)
    kernel32.SizeofResource.restype = wintypes.DWORD
    kernel32.LoadResource.argtypes = (wintypes.HMODULE, wintypes.HRSRC)
    kernel32.LoadResource.restype = wintypes.HGLOBAL
    kernel32.LockResource.argtypes = (wintypes.HGLOBAL,)
    kernel32.LockResource.restype = wintypes.LPVOID
    kernel32.FreeLibrary.argtypes = (wintypes.HMODULE,)
    kernel32.FreeLibrary.restype = wintypes.BOOL

    module = kernel32.LoadLibraryExW(str(module_path), None, 2)
    if not module:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        hashes = {}
        for resource_id in expected:
            name = ctypes.cast(ctypes.c_void_p(resource_id), wintypes.LPCWSTR)
            kind = ctypes.cast(ctypes.c_void_p(10), wintypes.LPCWSTR)  # RCDATA
            resource = kernel32.FindResourceW(module, name, kind)
            assert resource, f"missing shader resource {resource_id}"
            size = kernel32.SizeofResource(module, resource)
            data = kernel32.LockResource(
                kernel32.LoadResource(module, resource))
            hashes[resource_id] = hashlib.sha256(
                ctypes.string_at(data, size)).hexdigest()
        return hashes
    finally:
        kernel32.FreeLibrary(module)


def test_v521c_invariant_shaders_remain_byte_identical():
    """VS_FULL still matches v5.2.1c byte for byte (PS_DEPTH_PREP drifted
    deliberately on 2026-12-06, see _V521C_DRIFT)."""
    assert _shader_resource_hashes(
        mvc_demuxer_cpp.__file__, _V521C_EXACT_SHA256) == \
        _V521C_EXACT_SHA256


def test_reworked_shaders_match_the_attested_build():
    """Build provenance for the deliberately reworked warp/depth-view bytecode
    (drift from v5.2.1c documented in _V521C_DRIFT — ruling 2026-08-09).
    Functional correctness is NOT this test's claim: chroma behavior is gated
    by the lab-chroma baseline, geometry by the v521c reference tests."""
    assert _shader_resource_hashes(
        mvc_demuxer_cpp.__file__, _ATTESTED_BUILD_SHA256) == \
        _ATTESTED_BUILD_SHA256


def test_embedded_lab_provenance_matches_the_attested_build():
    assert _shader_resource_hashes(
        mvc_demuxer_cpp.__file__, _LAB_SIDECAR_SHA256) == _LAB_SIDECAR_SHA256


def test_raw_v521c_pair_remains_an_explicit_native_mode(d3d_hwnd):
    if not getattr(mvc_demuxer_cpp, "NATIVE_RENDERER_AVAILABLE", False):
        pytest.skip("native D3D renderer unavailable")
    renderer = mvc_demuxer_cpp.NativeRenderer()
    assert renderer.initialize(d3d_hwnd, 640, 360, False), renderer.last_error()
    try:
        assert renderer.set_synth3d(
            True, 1.5, 0.5, False, stereo_lab=False,
            comfort_enabled=True, comfort_soft_pct=1.6128,
            comfort_hard_pct=2.688)
        status = renderer.synth3d_status()
        assert "render=v521c" in status
        assert "lab=off" in status
        assert "comfort=off" in status
        assert "matte_geom=independent" in status
        assert "face_coherence=on" in status
    finally:
        renderer.shutdown()
