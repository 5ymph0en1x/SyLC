# lookahead_scout.py
"""Look-ahead à deux filtres pour synth3d (spec 2026-08-03, oracle-validé).

Le futur décodé existe déjà (presentation_queue ~12 frames) ; ce scout le
REGARDE en miniature et publie des événements datés que le stabilisateur de
profondeur consommera comme préavis. Deux filtres, chacun à SA résolution :

  - CUTS à 64 px : distance TV d'histogrammes, armement à 0,28 confirmé par
    la FORME (pic isolé puis frame calme). Le rappel 1,0 annoncé par
    oracle_results_pyramid.json pour le seuil nu à 0,42 ne tenait pas sur les
    coupes peu contrastées : mesuré sur l'encodage x264, 7 coupes franches
    sur 16 étaient manquées, dont celle à 96,97 s (TV 0,296 pour un seuil à
    0,42, alors qu'elle vaut 9,6x l'ambiant). Voir CUT_TV ;
  - TEMPÊTES de mouvement à 192 px : flot moyen normalisé en pixels de grille
    518, seuil absolu — 192 px est LA BARRIÈRE mesurée (rappel 0,88 pour 14 %
    du coût ; en dessous le signal s'effondre : 0,51 à 96 px). L'oracle a
    prouvé qu'aucune rampe n'annonce les tempêtes, même à pleine résolution :
    le préavis vient exclusivement de l'observation directe des frames
    futures, jamais d'une prédiction.

Zéro dépendance au pipeline : on lui pousse des lumas (n'importe quelle
taille, ordre décodage toléré via un petit tampon de réordonnancement pts) et
on l'interroge avec le pts PRÉSENTÉ. Conçu pour ~1,2 ms/frame (subsample
nearest + un flot 192 sur le pool C++ existant).
"""
import bisect
import threading

import numpy as np

try:
    import mvc_demuxer_cpp as _m
    _HAVE_FLOW = hasattr(_m, '_synth3d_estimate_flow_test')
except Exception:      # pragma: no cover - flow binding absent => cuts only
    _m = None
    _HAVE_FLOW = False

# La grille de production dans laquelle tous les flots sont normalisés.
GRID_REF = 518
CUT_SIDE = 64
STORM_SIDE = 192       # la barrière : ne JAMAIS descendre en dessous
# Seuil d'ARMEMENT du filtre cut. Historiquement 0,42, valeur choisie quand
# la publication se faisait sur franchissement nu : il fallait un seuil assez
# haut pour qu'aucun flash ne l'atteigne, et les coupes peu contrastées
# passaient à travers. _analyze exige désormais un pic ISOLÉ suivi d'une frame
# calme, ce qui rejette le flash par sa FORME et non par son amplitude, donc
# la barre peut descendre là où le signal vit réellement.
# Balayage sur l'encodage x264 (scout_probe, 2 x 2500 frames, ambiant ~0,031) :
#   0,42 -> 9 et 19 coupes,  la plus faible admise a 13,7x et 16,1x l'ambiant
#   0,28 -> 16 et 22 coupes, la plus faible admise a 9,6x et 9,4x
#   0,18 -> 16 et 28 coupes, la plus faible tombe a 5,6x : le mouvement entre
# La bande 0,26-0,30 gagne 44 % de rappel sans jamais descendre sous 9x
# l'ambiant, quand le mouvement et le grain vivent à 1-2x.
# Back to 0.42 on 2026-08-08 after a live A/B: at 0.28 the judder on slow
# passages got worse.  The sweep that justified 0.28 measured the ratio to
# ambient -- a proxy for "is this a cut" -- and the proxy was not enough on
# its own.  0.28 remains the value that recovers low-contrast cuts (the 96.97 s
# transition reads 0.296) and should be revisited once the boundary
# OVER-RECORDING is fixed: the pipeline registers 47 boundaries/min where this
# scout publishes 8.6, so every extra publication is currently multiplied.
CUT_TV = 0.42
# Kill-switch, house idiom: SYLC_SYNTH3D_CUT_TV=0.42 restores the pre-2026-08-08
# bar exactly, so "is the new sensitivity causing this?" is a restart rather
# than a code edit. A false cut hard-resets the depth temporal state and reads
# as geometry judder, which is the symptom this must be answerable against.
try:
    import os as _os
    CUT_TV = max(0.05, min(0.95, float(_os.environ.get(
        "SYLC_SYNTH3D_CUT_TV", CUT_TV))))
except ValueError:
    pass
STORM_THR_PX = 4.5     # px grille 518 (P85 Oblivion : 4.452)
CALM_FRAMES = 3        # une tempête « éclate » après >= 3 frames calmes
CALM_FACTOR = 0.6
HIST_BINS = 64
REORDER_DEPTH = 5      # profondeur de réordonnancement B-frames tolérée
# Fenêtre de MAINTIEN post-événement (ms) : un événement reste rapporté
# (délai NÉGATIF) pendant ~3 frames après son pts. Raison d'être (auteur
# 03/08, « les reliquats qui débordent sur l'image d'APRÈS la coupe ») :
# le snap du worker peut enregistrer une frame après T1 — sans maintien, la
# purge à T1 relâchait la disparité pleine pendant cette frame-là, warpée
# avec une carte potentiellement trans-plan = franges rouge/cyan. Le
# maintien garde l'aplatissement (et le plancher de mouvement des tempêtes)
# jusqu'à ce que le relais post-snap soit certain.
EVENT_HOLD_MS = 120.0
# Lead instrument: recent samples kept for min/median; a pts step longer than
# LEAD_MAX_STEP_MS is a gap, not a frame period; a cut further than
# LEAD_SANE_MS from the handed frame compares across a seek: unknown.
LEAD_WINDOW = 256
LEAD_MAX_STEP_MS = 200.0
LEAD_SANE_MS = 10000.0
# Relative arm of the cut filter (2026-12-06). The absolute bar CUT_TV is
# blind on dark films: Prometheus at 30:00 holds 16 isolated peaks in a
# minute (ambient 0.021) of which three reach 0.42; Avatar at 97:50 has four
# hard cuts at 0.15-0.38. Surveyed with pictures on five passages
# (tools_dev/scout_cut_survey.py, about sixty candidates): every isolated
# peak at 8x the ambient distance or more was a real cut, the false ones
# (video-screen flicker inside one shot, motion) sat at 4-7x -- the boundary
# the 2026-08 sweep already found (weakest real cut 9.4x, false at 5.6x).
# A peak below CUT_TV is therefore also a cut when it is isolated and reaches
# max(CUT_REL_FLOOR, CUT_REL_RATIO x the median distance of the
# CUT_REL_WINDOW frames before it). The 2026-08-08 return from 0.28 to 0.42
# was decided while every publication was recorded several times downstream
# (47 boundaries/min for 8.6 published); measured 2026-12-06: 9 published,
# 10 recorded. SYLC_SYNTH3D_CUT_RELATIVE=0 restores the absolute bar alone.
CUT_REL_RATIO = 8.0
CUT_REL_FLOOR = 0.15
CUT_REL_WINDOW = 48
CUT_REL_MIN_HISTORY = 8
try:
    import os as _os_rel
    CUT_RELATIVE = _os_rel.environ.get("SYLC_SYNTH3D_CUT_RELATIVE", "1") != "0"
except Exception:      # pragma: no cover
    CUT_RELATIVE = True


def _subsample(luma, side):
    """Miniature side x side par plus-proche-voisin (indices précalculables,
    ~0.1 ms). L'oracle a validé les seuils sur du bilinéaire ffmpeg ; le
    nearest est plus bruité mais les DEUX filtres opèrent loin de leurs
    marges (cuts : TV 1.0/1.0 ; tempêtes : événements >= 4.5 px)."""
    h, w = luma.shape
    ys = (np.arange(side) * (h / side)).astype(np.intp)
    xs = (np.arange(side) * (w / side)).astype(np.intp)
    return luma[np.ix_(ys, xs)]


def _tv_distance(a, b):
    ha, _ = np.histogram(a, bins=HIST_BINS, range=(0.0, 1.0))
    hb, _ = np.histogram(b, bins=HIST_BINS, range=(0.0, 1.0))
    return 0.5 * float(np.abs(ha / max(1, ha.sum())
                              - hb / max(1, hb.sum())).sum())


class LookAheadScout:
    """Consomme les frames décodées, publie cut/tempête datés pts."""

    def __init__(self, storm_thr_px=STORM_THR_PX, cut_tv=CUT_TV,
                 flow_threads=4, reorder_depth=REORDER_DEPTH,
                 cut_relative=None):
        self.storm_thr_px = float(storm_thr_px)
        self.cut_tv = float(cut_tv)
        self.cut_relative = (CUT_RELATIVE if cut_relative is None
                             else bool(cut_relative))
        self._tv_history = []       # distances of the last CUT_REL_WINDOW frames
        self._prev_tv = 0.0
        self._rel_pending = None    # (pts, distance) awaiting its calm frame
        self.cuts_relative = 0      # cuts published by the relative arm
        self.flow_threads = int(flow_threads)
        # edge264 exposes decode-order frames, hence the five-frame reorder
        # guard. FFmpeg's receive_frame path already returns HEVC frames in
        # presentation order; its thread explicitly opts into zero and keeps
        # one decoded pair prefetched, so the T0+1 shape confirmation is
        # emitted before decoded T0 enters presentation.
        self.reorder_depth = max(0, int(reorder_depth))
        self._pending = []          # frames poussées, triées pts, pas analysées
        # Confirmation « pic puis calme » du filtre cut (voir _analyze).
        self._cut_armed = False
        self._cut_previous_exceeded = False
        self._cut_pending_pts = None
        self._prev = None           # dernière frame ANALYSÉE (pts, mini64, mini192)
        self._calm_run = CALM_FRAMES  # frames calmes consécutives (démarre calme)
        # Les événements sont ÉCRITS par le fil décodeur (push/_analyze) et
        # LUS/purgés par le fil GUI (next_events) : verrou obligatoire.
        self._events_lock = threading.Lock()
        self._cut_events = []       # pts ms croissants
        self._storm_events = []
        self.frames_analyzed = 0
        self.last_motion_px = 0.0
        # Coverage diagnostics (04/08) : detected / actually surfaced to a
        # consumer / purged unseen. published - reported - skipped == what is
        # still queued ahead of the playhead.
        self.cuts_published = 0
        self.cuts_reported = 0
        self.cuts_skipped = 0
        self._last_reported_cut = None
        # PTS daté (ms) de la DERNIÈRE coupe publiée. La confirmation par la
        # forme arrive une frame APRÈS la coupe : les taps décodeurs qui
        # détectent une publication via cuts_published doivent émettre CE pts,
        # jamais celui du push courant (T0 + 1 frame).
        self.last_published_cut_pts_ms = None
        # Lead at publication (plan 2026-12-06, instrument 0.4). How far ahead
        # of the picture a cut is published, in frames, against the last frame
        # the owning decoder handed to presentation: 1 = just in time (T0 is
        # the next frame handed), <= 0 = late (T0 already handed: its boundary
        # reaches the consumer after its picture). The docstring's "~12 frames"
        # holds for MVC; HEVC keeps one or two decoded frames ahead, so the
        # distribution, not a mean, is what answers "is the notice alive".
        self.lead_late = 0
        self.lead_just = 0
        self.lead_ahead = 0
        self.lead_unknown = 0
        self._lead_frames = []      # last LEAD_WINDOW samples, frames
        self._frame_ms = None       # last positive pts step seen by _analyze

    # ------------------------------------------------------------------ push
    def push(self, luma, pts_ms):
        """Une frame DÉCODÉE (luma 2D uint8/float, n'importe quelle taille).
        L'ordre décodage est toléré : l'analyse ne consomme que lorsque
        REORDER_DEPTH frames plus récentes sont arrivées (ordre pts sûr)."""
        if luma is None or getattr(luma, 'ndim', 0) != 2:
            return
        a = np.asarray(luma)
        # Subsample BEFORE converting to float: a 4K Main10 frame is ~16 MiB,
        # while the two scout miniatures together are under 40k samples. This
        # keeps the HEVC tap genuinely cheap and also normalizes both FFmpeg
        # 10-bit layouts (yuv420p10le low-aligned, P010 high-aligned).
        mini64 = _subsample(a, CUT_SIDE)
        mini192 = _subsample(a, STORM_SIDE) if _HAVE_FLOW else None
        if a.dtype == np.uint8:
            scale = 255.0
        elif a.dtype == np.uint16:
            peak = max(float(mini64.max(initial=0)),
                       float(mini192.max(initial=0)) if mini192 is not None else 0.0)
            scale = 65535.0 if peak > 4095.0 else 1023.0
        elif np.issubdtype(a.dtype, np.integer):
            scale = float(np.iinfo(a.dtype).max)
        else:
            scale = 1.0

        def normalized(mini):
            if mini is None:
                return None
            out = mini.astype(np.float32, copy=False)
            if scale != 1.0:
                out = out / scale
            return np.clip(out, 0.0, 1.0)

        entry = (float(pts_ms), normalized(mini64), normalized(mini192))
        bisect.insort(self._pending, entry, key=lambda e: e[0])
        while len(self._pending) > self.reorder_depth:
            self._analyze(self._pending.pop(0))

    def flush(self):
        """Fin de flux / seek : analyse ce qui reste puis oublie tout."""
        while self._pending:
            self._analyze(self._pending.pop(0))

    def reset(self):
        self._pending.clear()
        self._prev = None
        self._calm_run = CALM_FRAMES
        self._tv_history = []
        self._prev_tv = 0.0
        self._rel_pending = None
        with self._events_lock:
            self._cut_events.clear()
            self._storm_events.clear()

    # ------------------------------------------------------------- analysis
    def _analyze(self, entry):
        pts, mini64, mini192 = entry
        prev = self._prev
        self._prev = entry
        self.frames_analyzed += 1
        if prev is None or pts <= prev[0]:
            return
        step = pts - prev[0]
        if step < LEAD_MAX_STEP_MS:
            self._frame_ms = step
        # Filtre 1 : cut (64 px, histogrammes)
        tv = _tv_distance(prev[1], mini64)
        is_cut = tv >= self.cut_tv
        # Publication différée d'UNE frame : une coupe est un pic suivi de
        # CALME, un flash est un pic suivi d'un pic EN SENS INVERSE. Le seuil
        # nu ne distingue pas les deux et devait donc rester assez haut pour
        # qu'aucun flash ne l'atteigne — au prix des coupes peu contrastées.
        # Mesuré sur l'encodage x264 : la coupe à 96,97 s vaut TV 0,296 pour
        # un seuil à 0,42, soit 9,6x l'ambiant (0,031) et 70:1 contre la frame
        # suivante — une coupe franche indiscutable, invisible au seuil nu. À
        # 0,42, 7 coupes sur 16 étaient manquées sur cette fenêtre.
        # Le report ne coûte rien ici : ce filtre regarde le futur décodé
        # (~12 frames de tampon), il lui en reste onze d'avance.
        calm = tv < 0.5 * self.cut_tv
        if self._cut_armed and calm and self._cut_pending_pts is not None:
            with self._events_lock:
                self._cut_events.append(self._cut_pending_pts)
                self.cuts_published += 1
            self.last_published_cut_pts_ms = self._cut_pending_pts
            self._cut_pending_pts = None
        # Seul un dépassement ISOLÉ arme : le second dépassement d'un flash
        # (le retour) ne doit pas pouvoir se faire confirmer par le calme qui
        # le suit. Un plan de deux frames est refusé par la même règle — un
        # reset tardif coûte moins cher qu'un faux, cf. la passe du 06/08 sur
        # le pompage de profondeur.
        self._cut_armed = is_cut and not self._cut_previous_exceeded
        if is_cut:
            self._cut_pending_pts = pts
        self._cut_previous_exceeded = is_cut
        # Relative arm (see CUT_REL_RATIO): same shape rule, one frame late,
        # for the peaks the absolute bar cannot see. It never handles a peak
        # at or above CUT_TV, so everything above is unchanged.
        if self.cut_relative:
            pending = self._rel_pending
            self._rel_pending = None
            if pending is not None and tv < 0.5 * pending[1]:
                with self._events_lock:
                    self._cut_events.append(pending[0])
                    self.cuts_published += 1
                self.cuts_relative += 1
                self.last_published_cut_pts_ms = pending[0]
            history = self._tv_history
            if not is_cut and len(history) >= CUT_REL_MIN_HISTORY:
                ordered = sorted(history)
                ambient = ordered[len(ordered) // 2]
                if (tv >= max(CUT_REL_FLOOR, CUT_REL_RATIO * ambient)
                        and self._prev_tv < 0.5 * tv):
                    self._rel_pending = (pts, tv)
            history.append(tv)
            if len(history) > CUT_REL_WINDOW:
                del history[0]
        self._prev_tv = tv
        # Filtre 2 : tempête (192 px, flot moyen normalisé)
        if _HAVE_FLOW and mini192 is not None and prev[2] is not None:
            fx, fy, q = _m._synth3d_estimate_flow_test(
                prev[2].ravel(), mini192.ravel(),
                STORM_SIDE, STORM_SIDE, self.flow_threads)
            mask = q > 0.08
            if mask.sum() < STORM_SIDE * STORM_SIDE // 200:
                mask = np.ones_like(q, dtype=bool)
            motion = float(np.hypot(fx, fy)[mask].mean()) * (GRID_REF / STORM_SIDE)
            self.last_motion_px = motion
            # Un cut produit un flot géant SANS être une tempête : il ne doit
            # ni déclencher l'événement ni casser le compteur de calme.
            if is_cut:
                return
            if motion >= self.storm_thr_px:
                if self._calm_run >= CALM_FRAMES:
                    with self._events_lock:
                        self._storm_events.append(pts)   # ONSET (éclatement)
                self._calm_run = 0
            elif motion < CALM_FACTOR * self.storm_thr_px:
                self._calm_run += 1

    # ------------------------------------------------------------ lead (0.4)
    def note_publication_lead(self, handed_pts_ms):
        """Classify the cut just published against the last frame handed to
        presentation by the decoder that owns this scout (same thread as the
        push, so no race). None, or a pts from before a seek, is unknown."""
        cut = self.last_published_cut_pts_ms
        frame_ms = self._frame_ms
        if (cut is None or handed_pts_ms is None or not frame_ms
                or float(handed_pts_ms) < 0.0
                or abs(float(cut) - float(handed_pts_ms)) > LEAD_SANE_MS):
            self.lead_unknown += 1
            return None
        frames = (float(cut) - float(handed_pts_ms)) / frame_ms
        whole = round(frames)
        if whole <= 0:
            self.lead_late += 1
        elif whole == 1:
            self.lead_just += 1
        else:
            self.lead_ahead += 1
        self._lead_frames.append(frames)
        if len(self._lead_frames) > LEAD_WINDOW:
            del self._lead_frames[0]
        return frames

    def lead_summary(self):
        """Counters plus min / median of the recent leads, in frames."""
        recent = sorted(self._lead_frames)
        return {
            'late': self.lead_late, 'just': self.lead_just,
            'ahead': self.lead_ahead, 'unknown': self.lead_unknown,
            'min_frames': recent[0] if recent else None,
            'median_frames': recent[len(recent) // 2] if recent else None,
        }

    # ------------------------------------------------------------- advisory
    def next_events(self, presented_pts_ms):
        """{'cut_in_ms': x|None, 'storm_in_ms': y|None, 'cut_pts_ms': c|None}
        — délai vers le prochain événement, NÉGATIF jusqu'à EVENT_HOLD_MS
        après son pts (le consommateur maintient son effet à travers la
        frontière), puis purgé. cut_pts_ms (04/08) est le PTS média ABSOLU de
        la même coupe : c'est lui qui donne à la garde native l'identité de
        plan (« la carte publiée est-elle d'avant la coupe alors que l'image
        affichée est d'après ? »), un test d'ÉTAT que le délai relatif — gelé
        entre deux ticks de pompe — ne peut pas exprimer.
        Thread-safe vis-à-vis des pushes du fil décodeur."""
        out = {}
        p = float(presented_pts_ms)
        with self._events_lock:
            for name, events in (('cut_in_ms', self._cut_events),
                                 ('storm_in_ms', self._storm_events)):
                i = bisect.bisect_right(events, p - EVENT_HOLD_MS)
                if i:
                    # Diagnostic (04/08) : un événement peut être purgé sans
                    # avoir JAMAIS été rendu — deux coupes à moins de
                    # EVENT_HOLD_MS l'une de l'autre partagent la même purge,
                    # et la seconde disparaît sans avoir été rapportée. C'est
                    # la seule façon pour une coupe franche détectée de ne
                    # produire aucun préavis chez le consommateur.
                    if name == 'cut_in_ms':
                        for stale in events[:i]:
                            if stale != self._last_reported_cut:
                                self.cuts_skipped += 1
                    del events[:i]
                out[name] = (events[0] - p) if events else None
                if name == 'cut_in_ms':
                    out['cut_pts_ms'] = events[0] if events else None
                    if events and events[0] != self._last_reported_cut:
                        self._last_reported_cut = events[0]
                        self.cuts_reported += 1
        return out
