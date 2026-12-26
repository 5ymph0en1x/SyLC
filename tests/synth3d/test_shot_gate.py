# tests/synth3d/test_shot_gate.py
"""Garde d'état cross-shot (04/08) : « la carte publiée appartient-elle à un
autre plan que l'image affichée ? »

Le manque structurel derrière les contours qui survivent aux coupes : la
carte de profondeur publiée est en retard de 1-2 images (readback GPU +
recouvrement pipeline) et n'emporte AUCUNE identité de plan. Toute la
protection était temporelle — avis scout décanté, rétention 120 ms, rampe
300 ms, snap worker — quatre échéances en course dont une seule en retard
ouvre la fenêtre. La garde remplace la course par un test d'état exact :
la carte voyage désormais avec le PTS de son observation source, le scout
publie le PTS ABSOLU de la coupe, et process() aplatit (budget 0 + plaque
coupée) tant qu'une coupe c vérifie map_pts < c <= presented_pts.

SYLC_SYNTH3D_SHOT_GATE=0 désactive cette garde pour les essais.
"""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import mvc_demuxer_cpp as m

FT = 1000.0 / 24.0

needs_gate = pytest.mark.skipif(
    not hasattr(m, '_synth3d_shot_gate_test'),
    reason='pyd without shot-gate binding')
needs_cut_reset = pytest.mark.skipif(
    not hasattr(m, '_synth3d_cut_reset_budget_test'),
    reason='pyd without exact-T0 cut-reset binding')


# ---------------------------------------------------------------- pure math
@needs_cut_reset
def test_exact_t0_always_zeroes_live_analysis_budget():
    # Ce verrou est volontairement plus strict que cross_shot(): même si la
    # carte annonce map_pts == cut_pts, T0 n'a jamais le droit de montrer une
    # géométrie colorée héritée ou insuffisamment établie.
    assert m._synth3d_cut_reset_budget_test(0.035, True) == 0.0
    assert m._synth3d_cut_reset_budget_test(0.0, True) == 0.0


@needs_cut_reset
def test_non_boundary_frame_preserves_requested_budget():
    assert m._synth3d_cut_reset_budget_test(0.035, False) == pytest.approx(0.035)


@needs_gate
def test_map_before_cut_frame_after_gates():
    # LE cas du bug : frame T1 du nouveau plan (p = c), carte encore du plan
    # mourant (m = c - 2 frames) -> warper serait trans-plan, la garde ferme.
    c = 10 * FT
    assert m._synth3d_shot_gate_test(c - 2 * FT, c, c) is True
    assert m._synth3d_shot_gate_test(c - FT, c + FT, c) is True


@needs_gate
def test_map_from_new_shot_releases():
    # Première carte du nouveau plan arrivée (m >= c) : la garde s'ouvre par
    # ÉTAT, pas par échéance — c'est le remplacement des 4 minuteries.
    c = 10 * FT
    assert m._synth3d_shot_gate_test(c, c, c) is False
    assert m._synth3d_shot_gate_test(c + FT, c + 2 * FT, c) is False


@needs_gate
def test_both_sides_of_cut_no_gate():
    # Carte et frame du même plan (toutes deux avant, ou toutes deux après).
    c = 10 * FT
    assert m._synth3d_shot_gate_test(c - 2 * FT, c - FT, c) is False
    assert m._synth3d_shot_gate_test(c + FT, c + 3 * FT, c) is False


@needs_gate
def test_pts_jitter_tolerance():
    # Les trois horloges (scout, capture, présentation) sont le même temps
    # média mais arrondies différemment : +-4 ms de bruit ne doit pas faire
    # rater T1 (p = c - 0.5 ms est bien la frame de coupe) ni prendre la
    # carte de T1 pour du vieux plan (m = c - 0.5 ms appartient au nouveau).
    c = 10 * FT
    assert m._synth3d_shot_gate_test(c - 2 * FT, c - 0.5, c) is True
    assert m._synth3d_shot_gate_test(c - 0.5, c + FT, c) is False


@needs_gate
def test_invalid_clocks_never_gate():
    # Sans PTS fiable (chemin compat, pause avant 1re frame), la garde
    # s'abstient : les protections temporelles existantes restent seules.
    c = 10 * FT
    assert m._synth3d_shot_gate_test(-1.0, c, c) is False
    assert m._synth3d_shot_gate_test(c - FT, -1.0, c) is False
    assert m._synth3d_shot_gate_test(c - FT, c, -1.0) is False


# ------------------------------------------------------------------- scout
def _texture(seed=3):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:540, 0:960].astype(np.float32)
    base = (0.5 + 0.22 * np.sin(xx * 0.031) * np.cos(yy * 0.023)
            + 0.16 * np.sin((xx + 2 * yy) * 0.011)
            + 0.05 * r.standard_normal((540, 960)).astype(np.float32))
    return np.clip(base, 0.0, 1.0)


def test_scout_publishes_absolute_cut_pts():
    from sylc.lookahead_scout import LookAheadScout
    base = _texture(3)
    other = np.clip(0.12 + 0.3 * _texture(11), 0, 1)
    scout = LookAheadScout()
    for i, f in enumerate([base] * 10 + [other] * 6):
        scout.push(f, i * FT)
    scout.flush()
    adv = scout.next_events(2 * FT)
    # Le délai relatif reste (consommateurs historiques) ; le PTS absolu de
    # la MÊME coupe s'y ajoute — c'est lui qui donne l'identité de plan.
    assert adv['cut_in_ms'] is not None
    assert adv['cut_pts_ms'] == pytest.approx(10 * FT, abs=FT / 2)
    assert adv['cut_pts_ms'] == pytest.approx(2 * FT + adv['cut_in_ms'])


def test_scout_no_cut_no_pts():
    from sylc.lookahead_scout import LookAheadScout
    scout = LookAheadScout()
    for i in range(14):
        scout.push(_texture(3), i * FT)
    scout.flush()
    adv = scout.next_events(0.0)
    assert adv['cut_pts_ms'] is None


def test_scout_pts_survives_the_hold_window():
    # Pendant le MAINTIEN (délai négatif), le PTS absolu reste publié : la
    # garde native a besoin de la borne c même après T1.
    from sylc.lookahead_scout import LookAheadScout
    base = _texture(3)
    other = np.clip(0.12 + 0.3 * _texture(11), 0, 1)
    scout = LookAheadScout()
    for i, f in enumerate([base] * 6 + [other] * 6):
        scout.push(f, i * FT)
    scout.flush()
    adv = scout.next_events(6 * FT + 30.0)
    assert adv['cut_in_ms'] is not None and adv['cut_in_ms'] < 0
    assert adv['cut_pts_ms'] == pytest.approx(6 * FT, abs=FT / 2)


# ----------------------------------------------------------- widget + pump
def test_widget_forwards_absolute_pts():
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    calls = []
    fake_r = types.SimpleNamespace(
        synth3d_set_lookahead=lambda c, s, p: calls.append((c, s, p)) or True)
    host = types.SimpleNamespace(_r=fake_r)
    assert NativeFramepackWidget.set_lookahead_advisory(
        host, 50.0, None, 1234.5) is True
    assert calls == [(50.0, -1.0e9, 1234.5)]
    # None -> -1.0 (PTS absolu : jamais la sentinelle des délais, un PTS est
    # toujours >= 0 donc -1.0 est libre).
    calls.clear()
    assert NativeFramepackWidget.set_lookahead_advisory(
        host, None, None, None) is True
    assert calls == [(-1.0e9, -1.0e9, -1.0)]


def test_widget_degrades_to_two_args_on_old_pyd():
    # Un pyd d'avant la garde n'accepte que 2 arguments : l'avis relatif doit
    # continuer de passer (TypeError -> repli), jamais False silencieux.
    from sylc.native_renderer.native_framepack_widget import NativeFramepackWidget
    calls = []

    def old_binding(c, s):
        calls.append((c, s))
        return True

    host = types.SimpleNamespace(
        _r=types.SimpleNamespace(synth3d_set_lookahead=old_binding))
    assert NativeFramepackWidget.set_lookahead_advisory(
        host, 50.0, 80.0, 1234.5) is True
    assert calls == [(50.0, 80.0)]


def test_pump_forwards_absolute_pts_and_degrades():
    import SyLC_3D_Player as P
    fwd3, fwd2, armed = [], [], []
    scout = types.SimpleNamespace(
        next_events=lambda pts: {'cut_in_ms': 120.0, 'storm_in_ms': None,
                                 'cut_pts_ms': 10120.0})
    th = types.SimpleNamespace(
        set_lookahead_enabled=lambda e: armed.append(e),
        lookahead_scout=lambda: scout)
    widget3 = types.SimpleNamespace(
        set_lookahead_advisory=lambda c, s, p: fwd3.append((c, s, p)))
    widget2 = types.SimpleNamespace(
        set_lookahead_advisory=lambda c, s: fwd2.append((c, s)))
    host = types.SimpleNamespace(
        mvc_decoder_thread=th, _synth3d_active=True,
        _current_precise_time=10.0,
        # Post-corpus le pump enregistre la frontiere via
        # _synth3d_note_cut_boundary avant de pousser l'advisory.
        _synth3d_note_cut_boundary=lambda pts: False,
        _display_widgets=lambda: [widget3, widget2])
    P.PlayerWindow._pump_lookahead_advisory(host)
    assert fwd3 == [(120.0, None, 10120.0)]
    assert fwd2 == [(120.0, None)]   # vieux widget : repli 2 arguments


@needs_cut_reset
@pytest.mark.parametrize("map_ms,snap_ms,expected", [
    (1000., 1000., .035), (998., 998., .035), (1004., 1000., .035),
    (958., 958., 0.), (1000., 958., 0.), (1042., 1042., 0.),
    (1000., 1042., 0.), (1000., -1., 0.), (float('nan'), 1000., 0.),
    (1000., float('inf'), 0.),
])
def test_cut_keeps_disparity_only_for_current_clean_map(map_ms, snap_ms, expected):
    value = m._synth3d_cut_reset_budget_test(.035, True, map_ms, snap_ms, 1000., 1000.)
    assert value == pytest.approx(expected)


def test_late_cut_recovery_is_shared_and_presentation_clocked():
    # A clean T0 keeps all disparity. A late cut stays mono until a
    # same-shot map arrives. Neither another surface nor a paused redraw
    # changes the gain. Even a skipped frame cannot cause a full jump.
    gains = m._synth3d_cut_recovery_test([
        (900., 900., True, False),
        (1000., 1000., False, True),
        (1042., 1000., True, True),
        (1042., 1000., True, False),
        (1084., 1000., True, False),
        (1084., 1000., True, False),
        (1167., 1000., True, False),
        (1208., 1000., True, False),
        (1251., 1000., True, False),
    ])
    assert gains == pytest.approx([1., 0., 0., 0., 1/3, 1/3, 2/3, 1., 1.])


def test_late_cut_recovery_resets_on_next_shot_and_scales_at_60hz():
    gains = m._synth3d_cut_recovery_test([
        (0., 0., False, False),
        (16., 0., True, False),
        (32., 0., True, False),
        (48., 48., True, False),
        (64., 64., False, True),
        (80., 80., False, True),
        (96., 80., True, False),
    ])
    assert gains == pytest.approx([0., .128, .256, 1., 0., 0., .128])
