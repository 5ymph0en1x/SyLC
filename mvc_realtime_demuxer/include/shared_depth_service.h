// SharedDepthService — one ONNX depth session for every Synth3D renderer.
//
// A SyLC presentation can own up to four D3D11 renderers (embedded preview,
// frame-pack output, two projector eyes). Their GPU resources necessarily stay
// device-local, but depth inference must not be duplicated: all surfaces show
// the same source frame and therefore need the same temporally-stabilized map.
//
// This process-wide service owns the ORT session, temporal state and latest
// immutable q16 map. Renderers attach by model/runtime/grid key. One renderer
// holds a short renewable "input leader" lease and performs the width()*height()
// readback;
// every renderer consumes the same published map on its own D3D device. If the
// leader stops presenting, another surface takes over after a bounded lease
// timeout.
//
// The registry keeps at most one unattached service warm. Older idle services
// and failed services are retired by a dedicated reaper thread, so interactive
// disable remains non-blocking even while ORT is building/destroying a session
// without letting preset/aspect switches retain every model for process life.
#pragma once

#include <array>
#include <deque>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>   // _dupenv_s/free: SYLC_LOOKAHEAD_DECAY probe (header-inline)
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "depth_engine.h"   // kDefaultDepthSide (the grid this service defaults to)

// CPU optical flow used by the service worker (defined in the .cpp).
// Exposed here so the python test binding can drive the exact production
// code path: the parallel implementation is required to be BIT-EXACT vs
// max_threads=1 (independent rows/nodes/candidates; the global-search min
// is reduced chunk-in-order so the sequential winner always wins).
namespace synth3d_flow {
struct DenseFlow {
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> quality;
};
// Round 7 « flot biface » : fusion par pixel du transport CAUSAL
// (forward = prev->cur) et du candidat FUTUR négué (future = next->cur, donc
// -future estime prev->cur sous mouvement localement linéaire), départagés
// par résidu photométrique contre la VRAIE cible du transport (prev). Oracle
// 2026-08-03 (Oblivion) : -43 % de résidu en statique, -90 % en mouvement
// rapide/post-cut. La fiabilité est le max de l'accord symétrique des deux
// directions et de l'auto-confiance résiduelle du candidat retenu — la
// seconde évite de jeter l'historique de la DERNIÈRE frame d'un plan (le
// futur y appartient au plan suivant et désaccorde toujours).
// Sorties par pixel : flot fusionné, fiabilité, masque de mouvement (résidu
// aligné + pénalité d'incertitude, même forme que l'ancien passage FB).
// Bit-exact à tout nombre de threads (écritures par pixel, sommes réduites
// par chunk en ordre).
// Phase 1 « dopage naturel » (04/08) : `codec_hint` est un TROISIÈME
// candidat optionnel — le champ de mouvement du décodeur, rasterisé sur la
// grille. Oracle (oracle_mv_candidate.py, Oblivion x264) : min(causal,
// futur, MV) gagne 20-26 % de résidu sur la biface dans tous les régimes,
// et en motion/fast/looming les MV seuls battent le flot CPU ×2. Le même
// arbitre par résidu photométrique qui départage causal/futur rejette les
// vecteurs faux (intra = qualité 0, plat, sur-échelonné) ; à égalité la
// priorité reste causal > futur > MV (déterminisme). nullptr/vide = la
// biface historique, bit-exacte.
void fuse_bidirectional(const std::vector<float>& prev_luma,
                        const std::vector<float>& cur_luma,
                        const DenseFlow& forward,
                        const DenseFlow& future,
                        int width, int height,
                        float video_time_scale,
                        std::vector<float>& out_x,
                        std::vector<float>& out_y,
                        std::vector<float>& out_reliability,
                        std::vector<float>& out_motion,
                        double& motion_sum, float& mean_flow,
                        int max_threads,
                        const DenseFlow* codec_hint = nullptr);

// Rasterise un champ de vecteurs de blocs DÉCODEUR vers la grille
// d'inférence. `mv_xy` = paires int16 QUART-de-pel (convention H.264) par
// frame d'affichage, dst -> flot production (cur(p) ~ prev(p - flot)) ;
// `valid` (peut être null = tout valide) : 0 = bloc intra/absent ->
// qualité 0, le candidat n'existe pas. `time_scale` = source_dt de
// l'observation / durée d'une frame d'affichage (le worker peut sauter des
// frames). Échelonnage anisotrope source -> grille. Pur, testable
// (_synth3d_rasterize_hints_test).
void rasterize_motion_hints(const int16_t* mv_xy, const uint8_t* valid,
                            int blocks_w, int blocks_h,
                            int source_width, int source_height,
                            int grid_width, int grid_height,
                            float time_scale,
                            std::vector<float>& out_x,
                            std::vector<float>& out_y,
                            std::vector<float>& out_quality);

// Phase 2 (04/08) — divergence moyenne du champ (texels/texel) : positif =
// expansion (marche face caméra, dolly avant, zoom in). Détecte le looming
// DANS les vecteurs, sans dépendre d'un avis externe. Différences
// centrées, sous-échantillonné d'un facteur 2, déterministe.
double mean_divergence(const std::vector<float>& flow_x,
                       const std::vector<float>& flow_y,
                       int width, int height);

// Phase 2 (04/08) — expansion du mouvement aux silhouettes, extraite du
// worker (bit-exacte à l'historique quand directional=false : max 3×3 sur
// la bande de garde). directional=true ajoute la portée ANTI-TRAÎNÉE : les
// fantômes se forment en AMONT du contour qui bouge (le flot y est faible,
// l'EMA garde la vieille arête) ; un texel hérite donc du mouvement d'une
// sonde à 2-3 texels seulement si le flot DE LA SONDE avance de lui vers
// elle (projeté >= 0.75 texel) — « le contenu a bougé de moi vers elle,
// je suis sa traînée ». Cliché en scratch, écriture par texel propre :
// bit-exact à tout nombre de threads.
void expand_boundary_motion(std::vector<float>& motion,
                            const std::vector<float>& boundary,
                            const std::vector<float>& flow_x,
                            const std::vector<float>& flow_y,
                            int width, int height,
                            std::vector<float>& scratch,
                            int max_threads,
                            bool directional);

DenseFlow estimate_flow(const std::vector<float>& source_full,
                        const std::vector<float>& destination_full,
                        int full_width, int full_height,
                        int max_threads = 1);
}  // namespace synth3d_flow

namespace synth3d_aspect {
struct HorizontalBars {
    int top = 0;
    int bottom = 0;
    bool valid = false;
};
HorizontalBars detect_horizontal_letterbox(
    const std::vector<float>& luma, int width, int height);
}  // namespace synth3d_aspect

// Spatial refinement used between raw DA3 inference and temporal fusion.
// The production worker and Python regression binding share this exact path.
namespace synth3d_surface {
void compute_boundary(const std::vector<float>& depth,
                      const std::vector<float>& luma,
                      int width, int height,
                      std::vector<float>& boundary,
                      std::vector<float>& scratch,
                      int max_threads = 1,
                      std::vector<float>* fine_structure = nullptr);
void refine_observation(std::vector<float>& depth,
                        const std::vector<float>& luma,
                        const std::vector<float>& confidence,
                        const std::vector<float>& boundary,
                        int width, int height,
                        std::vector<float>& scratch,
                        int max_threads = 1);
// Contour re-anchoring (04/08): the depth discontinuity belongs to the
// dominant IMAGE edge. DA3 dilates silhouettes by 1-3 grid texels, so a
// band of BACKGROUND texels carries the foreground's depth, travels with
// it in the warp, and the disocclusion refills right behind — the fringe
// crawling along a backlit back/head. The whole downstream stack is
// near-biased by design (filament protection), so those texels had no way
// back. For each texel inside a real depth separation: locate the unique
// strong luma edge nearby, take median depth/luma representatives sampled
// BEYOND the contaminated band on each side (local color votes would be
// poisoned by the band's own near-depth/far-color coherence), and snap the
// texel to its own image side's representative — only when its current
// depth clearly belongs to the other side AND its luma votes for its own
// side. Symmetric: also recovers an arm eaten by the background. Runs on
// the published q16 after stabilization; the image edge is temporally
// stable, so this also damps contour breathing. X then Y pass, bit-exact
// at any thread count.
void realign_contours(std::vector<uint16_t>& depth_q16,
                      const std::vector<float>& luma,
                      int width, int height,
                      std::vector<uint16_t>& scratch,
                      int max_threads = 1);
// Build the packed RGBA16 ownership analysis used by the worker:
//   R = stabilized depth, G = conservative foreground-owned depth,
//   B = stereo safety, A = ownership repair strength.
// The RGB guide is the worker's ImageNet-normalized CHW model input. Repairs
// only ever propagate a supported NEAR layer into an ambiguous image contour;
// the safety channel remains available to flatten anything still unresolved.
// The worker then precomposes this analysis into the renderer's RG16 map.
void build_geometry_map(const std::vector<uint16_t>& depth_q16,
                        const std::vector<float>& rgb_chw,
                        const std::vector<float>& luma,
                        const std::vector<float>& confidence,
                        const std::vector<float>& boundary,
                        int width, int height,
                        std::vector<uint16_t>& geometry_rgba16,
                        std::vector<float>& scratch,
                        int max_threads = 1,
                        double* local_ms = nullptr,
                        double* propagation_ms = nullptr);
}  // namespace synth3d_surface

class SharedDepthService {
public:
    static constexpr int kDefaultSide = kDefaultDepthSide;
    // Six uint16 values per inference-grid pixel. Channels 0-1 are the
    // historical pair precomposed from the four CPU ownership channels
    // (effective depth, effective stereo safety) and feed the RG16 geometry
    // texture. Channels 2-5 are the round-5a transport block for the GPU
    // background plate: flow x/y in grid pixels quantized as (v/128)+0.5,
    // flow reliability, and one reserved slot — a skipped-flow (static)
    // cycle publishes the identity transport at full reliability.
    using GeometryMap = std::vector<uint16_t>;
    static constexpr size_t kGeometryChannels = 6;

    // Immutable worker publication. The CPU path fills `geometry` with the
    // historical six-channel final map. The GPU ownership path instead fills
    // two RGBA16 input planes plus RGBA16 transport; the renderer completes
    // ownership/safety directly into its device-local RG16 warp texture.
    struct GeometryFrame {
        float convergence = 0.5f;
        double snap_video_ms = -1.0;
        int face_model = 0;
        float face_ms = 0, face_score = 0, face_z = 0;
        bool face_tracked = false;
        bool gpu_ownership = false;
        // Renderer-local temporal filters must never carry state across a
        // cut/seek. source_dt_ms makes their release rate invariant to source
        // cadence while reproducing the validated 23.976-fps response.
        bool temporal_reset = false;
        float source_dt_ms = 1000.0f * 1001.0f / 24000.0f;
        // Contour age (plan 2026-12-06, instrument 0.4): mean optical-flow
        // speed at the depth edges of this map, grid px per media ms;
        // -1 = unknown (no flow, or too few edges).
        float edge_speed_grid_px_per_ms = -1.0f;
        GeometryMap geometry;
        GeometryMap surface_rgba16; // depth, luma, confidence, boundary
        GeometryMap rgb_rgba16;     // linear RGB, reserved alpha
        GeometryMap transport_rgba16;
    };

    // Both dimensions are part of the cache key. `height <= 0` preserves the
    // historical square call and resolves to width x width.
    // Acquisition and client attachment are one registry transaction. Keeping
    // them atomic prevents an idle trim from evicting a service in the narrow
    // gap between returning it and attach().
    static std::shared_ptr<SharedDepthService> acquire_attached(
        const std::wstring& model_path, const std::wstring& ort_dir,
        int width, int height, uint64_t client_id, bool offline = false);
    bool wait_for_pts(double pts, uint64_t generation, int timeout_ms);
    double latest_pts() const {
        std::lock_guard<std::mutex> lock(output_mtx_);
        return output_video_ms_;
    }

    // Detach and hand the renderer's owning reference to the registry reaper.
    // The caller's shared_ptr is empty on return; the last ORT/thread teardown
    // can therefore never run on the renderer/presentation thread.
    static void detach_and_release(
        std::shared_ptr<SharedDepthService>& service, uint64_t client_id);

    ~SharedDepthService();
    SharedDepthService(const SharedDepthService&) = delete;
    SharedDepthService& operator=(const SharedDepthService&) = delete;

    void attach(uint64_t client_id);
    void detach(uint64_t client_id);

    // Renderer-side leader protocol. wants_input() is cheap and must be called
    // before drawing/copying the width()*height() prep target. submit() swaps the CHW
    // buffer, exact media PTS and capture fallback into the service. Keeping
    // both clocks beside the pixels is essential: PTS drives content-temporal
    // behavior; worker/capture wall time is only compute observability/fallback.
    bool wants_input(uint64_t client_id, double video_time_ms = -1.0);
    // Diagnostic: a granted tap that ended without a submit. `ring_empty` tells
    // the two causes apart (nothing pending vs a copy still in flight).
    void note_drain_miss(bool ring_empty);
    // Diagnostic: called once per client render pass, so the SERVICE times the
    // interval instead of trusting each client to compute it. inwait_ms says the
    // worker waited; only this says whether it waited because the renderer was
    // slow to come back or because the tap path lost time between passes.
    // LEADER ONLY, by client_id: every attached surface calls process(), so
    // timing all of them measured the interval between passes across surfaces
    // (2 clients at 42 ms read as 21 ms) instead of the period of the one
    // surface that actually feeds the worker.
    void note_pass(uint64_t client_id);
    // Diagnostic (round 8): distinguish the user's request, resource arming,
    // and the FINAL shader decision after every cut/map-state gate. `cut_in`
    // is the decayed advisory in ms (positive = cut ahead).
    void note_plate_state(bool requested, bool armed, bool live, double cut_in);
    // Source VIDEO-PTS interval of the frames the worker consumes (41.7 ms at
    // 24 fps). The renderer needs it to express cut anticipation in FRAMES
    // rather than in a hardcoded millisecond constant that would be wrong at
    // 25 or 60 fps.
    float source_dt_ms() const {
        return source_dt_ms_.load(std::memory_order_acquire);
    }
    bool submit(uint64_t client_id, std::vector<float>& chw,
                std::vector<float>& full_frame_luma,
                double video_time_ms,
                std::chrono::steady_clock::time_point capture_time,
                int source_width = 0, int source_height = 0, uint64_t input_epoch = 0,
                float content_aspect = 0);
    // PS_DepthPrep selector of the input submit() just accepted (plan
    // 2026-12-06, instrument 0.4): only the leader's preparation reaches the
    // model, so the status reports it, whichever surface is polled.
    // Contour age at presentation, in SOURCE pixels: edge speed of the map
    // a surface warps with times that map's age in media time (plan
    // 2026-12-06, instrument 0.4). Every rendering surface reports, so two
    // surfaces double the counts without changing the distribution.
    static constexpr int kEdgeLagBins = 8;   // <0.5,1,2,4,8,16,32,>=32 px
    void note_edge_lag(float source_px) {
        static constexpr float kEdges[kEdgeLagBins - 1] =
            {0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f};
        int bin = 0;
        while (bin < kEdgeLagBins - 1 && source_px >= kEdges[bin]) ++bin;
        edge_lag_bins_[bin].fetch_add(1, std::memory_order_relaxed);
    }
    void note_prep_transfer(int prep_transfer) {
        prep_transfer_.store(prep_transfer, std::memory_order_relaxed);
    }
    // Compatibility path for non-renderer callers: no PTS, capture "now".
    bool submit(uint64_t client_id, std::vector<float>& chw) {
        std::vector<float> no_full_frame_luma;
        return submit(
            client_id, chw, no_full_frame_luma, -1.0,
            std::chrono::steady_clock::now(), 0, 0);
    }

    // The inference grid this service was created with. side() remains as a
    // compatibility alias for the horizontal/long-edge dimension.
    int side() const { return width_; }
    int width() const { return width_; }
    int height() const { return height_; }

    // Select the most recent causal publication at the requested PTS.
    // A null return with a nonzero sequence keeps the uploaded texture.
    // Sequence zero invalidates it. Untimed callers take the latest map.
    std::shared_ptr<const GeometryFrame> snapshot(
        uint64_t after_sequence, uint64_t& sequence,
        double& source_video_ms, double target_ms = -1.0,
        uint64_t batch = 0) const;
    uint64_t epoch() const { return timeline_epoch_.load(); }
    bool input_leader(uint64_t client_id) const;
    bool owns_input(uint64_t client_id) const;
    bool is_cut_frame(double pts) const;
    // select the nearest observation at or before the presented PTS
    static int choose_pts(const double* pts, int n, double target);
    std::shared_ptr<const GeometryFrame> snapshot(
        uint64_t after_sequence, uint64_t& sequence) const {
        double ignored_video_ms = -1.0;
        return snapshot(after_sequence, sequence, ignored_video_ms);
    }

    // `cause` is diagnostic only: 0 = a real seek, 1 = a geometry/format
    // change (Synth3D::ensure_warp treats it "exactly like a seek"), 2 =
    // first client attach. Same effect for all three; the split exists
    // because they are indistinguishable on screen and have different fixes.
    enum ResetCause { kResetSeek = 0, kResetGeometry = 1, kResetAttach = 2 };
    void notify_seek(int cause = kResetSeek);
    bool running() const;
    bool failed() const;
    int client_count() const;
    uint64_t instance_id() const { return instance_id_; }
    std::string status() const;
    // Renderer capability handshake. The worker publishes compute inputs only
    // after the attached D3D11 path has created every required shader/view.
    // False keeps the historical CPU map and is a safe driver fallback.
    void set_gpu_ownership_enabled(bool enabled) {
        gpu_ownership_enabled_.store(enabled, std::memory_order_release);
    }

    // Graph hand-over (2D->3D reactivity, lot 4).  Changing graph used to mean
    // detaching every renderer from the running service and attaching them to
    // one that did not exist yet: the picture was 2D for as long as the new
    // engine took to load (2.6 to 2.8 s measured).  A caller can now have the
    // registry create that service ahead and keep it -- "held": never trimmed
    // -- and switch the renderers only when it reports kWarmRunning.
    //
    // At most one service is held at a time (a new hold replaces the previous
    // one), a hold ends by itself as soon as a renderer attaches, and a held
    // service takes the place of the warm idle one: the registry's bound stays
    // the active services plus one.
    // `width`/`height` are normalised exactly as in acquire_attached().
    enum WarmState : int {
        kWarmAbsent = 0,    // no such service
        kWarmLoading = 1,   // created, engine not ready yet
        kWarmRunning = 2,   // ready: an attach gets depth maps at once
        kWarmFailed = 3,    // the engine failed to load
    };
    static int hold_warm(const std::wstring& model_path,
                         const std::wstring& ort_dir, int width, int height);
    static void release_warm(const std::wstring& model_path,
                             const std::wstring& ort_dir, int width, int height);
    static int warm_state(const std::wstring& model_path,
                          const std::wstring& ort_dir, int width, int height);
    // The grid a renderer asks for from (side, grid_width, grid_height): the
    // same resolution as Synth3D::start(), which stays the reference.
    static void resolve_grid(int side, int grid_width, int grid_height,
                             int& width, int& height);

    // Narrow diagnostics used by native regression tests and support logs.
    static void debug_registry_stats(
        size_t& services, size_t& active, size_t& idle);

    // steady_clock ms timestamp of the last effective geometry snap (a
    // confirmed scene cut OR a consumed seek/reset), or -1 if none has
    // happened yet. Read by Synth3D::process() to drive the post-cut/seek
    // ease-out ramp (Task 5); never blocks, safe to call from any thread.
    int64_t last_snap_steady_ms() const;
    // Media PTS of the source observation that caused the last effective snap,
    // or -1 when the timed frame path is unavailable.
    double last_snap_video_ms() const;
    // Per-shot zero-parallax suggestion from the stabilizer (normalized
    // nearness, already smoothed in video time and snapped on cuts). Read by
    // Synth3D::process() when auto-convergence is enabled; never blocks.
    float suggested_convergence() const {
        return suggested_convergence_.load(std::memory_order_acquire);
    }

    // Look-ahead advisory (two-filter scout, spec 2026-08-03): delays in ms
    // from the PRESENTED position to the next cut / motion-storm onset seen
    // in the DECODED future, or <0 for none. Refreshed by the player each UI
    // tick; the worker only honours values fresher than ~500ms so a stalled
    // pump can never pin an imminence. SYLC_LOOKAHEAD=0 disables intake.
    // `cut_pts_ms` (04/08) is the ABSOLUTE media PTS of the same reported
    // cut, or a negative value for none (a PTS is always >= 0, so -1.0 is
    // safe here, unlike the relative delays). It feeds the cross-shot cut
    // boundary list below — state, not another deadline.
    void set_lookahead_advisory(double cut_in_ms, double storm_in_ms,
                                double cut_pts_ms = -1.0);

    // ---- Cross-shot gate (04/08) -------------------------------------
    // The structural gap behind "old-shot contours survive every hard cut":
    // the published map lags the presented image by 1-2 frames and carried
    // no shot identity, so all protection was temporal — four deadlines
    // (decayed advisory, 120 ms hold, 300 ms ramp, worker snap) racing each
    // other, any single late one re-opening the disparity budget while the
    // map still described the DYING shot. These primitives replace the race
    // with the exact state test: does a known cut boundary c separate the
    // map's source observation from the presented frame?
    //
    // note_cut_pts records a cut boundary on the media clock: the scout's
    // absolute pts (ahead of presentation) and the worker's own snap pts
    // (authoritative, later) both land here; duplicates within half a frame
    // merge. notify_seek() purges the list (pre-seek timeline).
    // from_scout separates the two independent observers so a merge
    // storm can be attributed: the scout (decoded-future, forwarded by
    // the player) or the worker's own post-hoc snap.
    void note_cut_pts(double pts_ms, bool from_scout = false);

    // Codec motion hints (phase 1, 04/08): the decoder's per-frame block
    // motion field, keyed by media pts. Quarter-pel per DISPLAY frame,
    // production flow convention. Kept in a small ring; the worker fetches
    // the entry matching its observation's pts (±21 ms) at prep and
    // rasterizes it as fuse_bidirectional's third candidate. Stale entries
    // simply never match. SYLC_SYNTH3D_MV_HINTS=0 disables intake.
    void note_motion_hints(double pts_ms, double frame_ms,
                           int blocks_w, int blocks_h,
                           int source_width, int source_height,
                           std::vector<int16_t>&& mv_xy,
                           std::vector<uint8_t>&& valid);
    // True while a recorded cut c satisfies map < c <= presented (with the
    // jitter tolerance of cross_shot_gate). The consumer must then present
    // FLAT (zero disparity budget, no plate): warping the new shot with the
    // old shot's geometry is what painted the old silhouettes as
    // disocclusion masks. Releases by STATE — the first map whose source
    // observation is at/after the cut — never by timer. Also prunes
    // boundaries more than ~4 s behind `presented_video_ms` (every surface
    // shows the same source frame, so any surface's clock may prune).
    bool cross_shot(double map_video_ms, double presented_video_ms) const;
    // Latest recorded boundary already reached by this presented frame, or
    // -1.0. Unlike cross_shot(), this deliberately ignores map identity: GPU
    // temporal memories must change shot exactly at T0, even if the worker's
    // new-shot map/snap has not arrived yet. Each renderer tracks the returned
    // PTS independently, so multiple surfaces can purge their local plates.
    double latest_presented_cut(double presented_video_ms) const;
    // Pure decision for ONE boundary, exposed to the python test binding
    // (_synth3d_shot_gate_test) so the exact production math is pinned.
    // The three inputs live on the same media clock but reach it through
    // different roundings (scout push pts, capture pts, present pts):
    // kPtsJitterMs absorbs that without ever spanning a real frame
    // (frame spacing >= ~16 ms at 60 fps). Invalid (<0) clocks never gate:
    // the temporal protections remain the only cover on untimed paths.
    static constexpr double kPtsJitterMs = 4.0;
    // A PTS match alone is insufficient if inference ran before a late
    // scout event. Require the selected map's own reset, never a worker
    // clock that may already describe a future shot.
    static bool clean_cut_map(double map_ms, double snap_ms, double cut_ms,
                              double presented_ms) {
        return cut_ms >= 0.0 && map_ms >= 0.0 && snap_ms >= 0.0 &&
               std::isfinite(cut_ms) && std::isfinite(map_ms) &&
               std::isfinite(snap_ms) && std::isfinite(presented_ms) &&
               snap_ms >= cut_ms - kPtsJitterMs &&
               snap_ms <= map_ms + kPtsJitterMs &&
               std::abs(map_ms - presented_ms) <= kPtsJitterMs;
    }
    // A cut with its own clean geometry costs no stereo. Only a genuinely
    // flat presentation arms recovery. Advance on media time, at most one
    // third per distinct picture even after a stall or skipped PTS.
    struct CutRecovery {
        double cut = -1., last = -1.;
        float gain = 1.f;

        float update(double pts, double boundary, bool clean, bool blocked) {
            if (!(boundary >= 0.) || !std::isfinite(boundary) ||
                !(pts >= 0.) || !std::isfinite(pts)) return 1.f;
            if (cut < 0. || boundary > cut + kPtsJitterMs) {
                cut = boundary;
                last = pts;
                gain = clean && !blocked ? 1.f : 0.f;
            } else if (pts > last + kPtsJitterMs) {
                const double step = (pts - last) / 125.;
                last = pts;
                if (blocked) gain = 0.f;
                else if (gain < 1.f) {
                    gain += static_cast<float>(step < 1./3. ? step : 1./3.);
                    // Integer millisecond PTS round 23.976 fps intervals
                    // to either 41 or 42 ms. Absorb the final rounding error.
                    if (gain >= .99f) gain = 1.f;
                }
            }
            return blocked ? 0.f : gain;
        }
    };
    float cut_gain(uint64_t generation, double pts, double boundary,
                   bool clean, bool blocked);

    static float cut_reset_disparity_budget(float requested_max_disp,
                                            bool cut_crossed,
                                            bool clean_map = false) {
        return cut_crossed && !clean_map ? 0.0f : requested_max_disp;
    }
    static bool cross_shot_gate(double map_video_ms,
                                double presented_video_ms,
                                double cut_pts_ms) {
        if (map_video_ms < 0.0 || presented_video_ms < 0.0 ||
            cut_pts_ms < 0.0) {
            return false;
        }
        return map_video_ms < cut_pts_ms - kPtsJitterMs &&
               presented_video_ms >= cut_pts_ms - kPtsJitterMs;
    }
    // Pure (04/08 round 2): the scene-cut signal handed to
    // DepthStabilizer::step() for a worker observation that CROSSED a
    // recorded cut boundary (same math as the gate: cross_shot_gate(prev
    // observation pts, this observation pts, c)). A boundary is
    // AUTHORITATIVE knowledge — the scout already confirmed the cut in the
    // decoded future — yet step()'s own OR only fires on the depth residual
    // or the histogram distance, and a shot/reverse-shot cut between similar
    // compositions (two faces under the same light) blinds BOTH: no snap,
    // and the EMA blends the old face's contours into the new shot for its
    // half-life ("the effect imprinted into the following shot"). Raising
    // the signal to the stabilizer's scene-cut threshold guarantees the
    // snap; a higher measured distance passes through untouched so the
    // scene= diagnostic stays honest.
    static float boundary_scene_signal(float histogram_distance,
                                       float scene_cut_threshold) {
        return histogram_distance >= scene_cut_threshold
                   ? histogram_distance : scene_cut_threshold;
    }

    // Freshness-checked delay to the next OBSERVED cut (<0 = none/stale).
    // The absolute scout boundary still primes the new shot in advance.
    // The advisory delay is for monitoring and the optional legacy A/B ramp.
    // "No event" sentinel. MUST be far outside the hold window: small
    // negative delays are REAL data ("the cut landed ~1 frame ago, hold the
    // flat"), so -1.0 would collide with them and flatten depth forever.
    static constexpr double kLookaheadNone = -1.0e9;

    // Dead-reckoning of the pump-quantized advisory (2026-08-03: the
    // one-frame wavy tear at every cut). The player refreshes the advisory
    // from a 10 Hz QTimer (SyLC_3D_Player.py _playback_timer setInterval(100))
    // while process() presents at the source cadence (41.7 ms at 24 fps), so
    // the stored delay is FROZEN for up to ~100 ms = 2.4 presented frames.
    // At the cut frame T1 the frozen value still reads +0..100 ms ("cut
    // ahead"): the ease-down computes t2 = stale/300 and re-opens up to 55%
    // of the disparity budget, warping the NEW shot's first frame with the
    // OLD shot's map — and cb.temporal_fill (old-shot plate) only cuts at
    // <= 0, so the plate keeps filling the holes with old-shot pixels.
    // Subtracting the advisory's steady-clock age reconstructs the true
    // delay to within pump/position jitter (video time advances at wall
    // rate during playback; while paused the pump keeps re-stamping every
    // 100 ms, bounding the decay error to one pump period). The sentinel
    // never decays. Pure and static so the test binding pins the exact
    // production math (_synth3d_advisory_decay_test).
    static double advisory_decay(double value, int64_t age_ms) {
        if (value <= 0.5 * kLookaheadNone) return kLookaheadNone;
        return value - static_cast<double>(age_ms);
    }

    double lookahead_cut_in_ms() const {
        const int64_t set = lookahead_set_ms_.load(std::memory_order_acquire);
        if (set < 0) return kLookaheadNone;
        const int64_t now =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        const int64_t age = now - set;
        if (age > 500) return kLookaheadNone;
        const double raw = lookahead_cut_ms_.load(std::memory_order_acquire);
        const double corrected = advisory_decay(raw, age);
        // la_seen: the advisory's raw delay flipped positive -> negative, i.e.
        // one cut travelled through the pump. exchange() claims the transition
        // ONCE process-wide, so the count is invariant to the number of
        // reading surfaces AND to pump/present phase (>= one negative store is
        // guaranteed before the scout's 120 ms purge at 10 Hz; the sentinel is
        // excluded so a seek purge does not fake a cut). THIS is the counter
        // two runs may be compared on (~= cuts the scout reported).
        const double prev = la_prev_raw_.exchange(
            raw, std::memory_order_relaxed);
        if (prev > 0.0 && raw <= 0.0 && raw > 0.5 * kLookaheadNone)
            la_seen_.fetch_add(1, std::memory_order_relaxed);
        // la_stale: reads inside [cut landed .. next pump tick] while the RAW
        // value still said "cut ahead" -- the presents the FROZEN advisory
        // rendered with stale positive disparity. The per-read predicate uses
        // only raw and age (pump-written), so the flag cannot change it; but
        // the per-cut count is a small integer (0-3) cut from a lattice
        // (41.7 ms frame grid x 100 ms pump x per-run position/present clock
        // bias): simulated per-run means span 0.47..2.04 per cut with a
        // geometric floor ~0.5. It is therefore NOT comparable across runs --
        // normalize on la_seen, and treat a value below ~0.5/cut as a
        // measurement artifact (counter reset mid-window: service instance
        // changed; or missed reads), not as a flag effect.
        if (raw > 0.0 && corrected <= 0.0)
            la_stale_.fetch_add(1, std::memory_order_relaxed);
        static const bool decay_on = []() {
            char* env = nullptr;   // house idiom (MSVC-safe, cf. SYLC_FLOW_THREADS)
            size_t len = 0;
            bool on = true;
            if (_dupenv_s(&env, &len, "SYLC_LOOKAHEAD_DECAY") == 0 && env) {
                on = env[0] != '0';   // SYLC_LOOKAHEAD_DECAY=0 = frozen advisory
                free(env);
            }
            return on;
        }();
        return decay_on ? corrected : raw;
    }

private:
    enum class State : int { Init = 0, Running = 1, Error = 2, Stopping = 3 };

    SharedDepthService(std::wstring model_path, std::wstring ort_dir,
                       int width, int height);
    void start_worker();
    void worker_main();
    void set_error(const std::string& message);

    std::wstring model_path_;
    std::wstring ort_dir_;
    const int width_;
    const int height_;
    const uint64_t instance_id_;

    std::thread worker_;
    std::atomic<bool> stop_{false};
    std::atomic<State> state_{State::Init};
    std::atomic<int> clients_{0};
    std::atomic<bool> reset_stabilizer_{true};

    mutable std::mutex input_mtx_;
    std::condition_variable input_cv_;
    std::vector<float> input_mailbox_;
    std::vector<float> input_full_frame_luma_;
    std::chrono::steady_clock::time_point input_capture_time_{};
    double input_video_time_ms_ = -1.0;
    int input_source_width_ = 0;
    int input_source_height_ = 0;
    float input_content_aspect_ = 0;
    bool input_fresh_ = false;
    uint64_t leader_id_ = 0;
    std::chrono::steady_clock::time_point leader_seen_{};

    bool offline_ = false;
    std::condition_variable published_cv_;
    mutable std::mutex output_mtx_;
    struct Publication {
        uint64_t seq = 0;
        double pts = -1.0;
        std::shared_ptr<const GeometryFrame> frame;
    };
    std::atomic<uint64_t> timeline_epoch_{1};
    std::deque<Publication> history_;
    // Short-lived immutable selection across the outputs of a delivery,
    // including the case where no usable geometry exists yet.
    struct Selection { uint64_t batch; double pts; Publication map; };
    mutable std::deque<Selection> selections_;
    uint64_t output_sequence_ = 0;
    std::chrono::steady_clock::time_point output_time_{};
    // Media PTS of the source observation the published map was computed
    // from — the map's shot identity (04/08). -1 = untimed path.
    double output_video_ms_ = -1.0;

    // Cross-shot cut boundaries on the media clock (04/08): scout advisory
    // intake + worker snaps, purged on seek, pruned by media distance in
    // cross_shot(). Small and bounded (kMaxCutBoundaries).
    static constexpr size_t kMaxCutBoundaries = 16;
    mutable std::mutex cut_pts_mtx_;
    CutRecovery recovery_;  // one timeline for the preview and both eyes
    // mutable: cross_shot() prunes long-passed boundaries in place (cache
    // maintenance, observably const).
    mutable std::vector<double> cut_pts_;
    // Parallel to cut_pts_: has this boundary ever been crossed?  Only an
    // UNCONSUMED boundary that expires is a lost cut, so the flag is what
    // separates "dropped" from "correctly retired".
    mutable std::vector<char> cut_consumed_;
    // Sort cut_pts_ keeping cut_consumed_ aligned.  Called under cut_pts_mtx_.
    void sort_cut_boundaries() const;
    // Presents flattened by the cross-shot gate (diagnostic `gate=` in
    // status). Counted per SURFACE present, so like la_stale it scales with
    // the number of reading surfaces — normalize before comparing runs.
    mutable std::atomic<uint64_t> gate_frames_{0};

    // Codec motion hints ring (see note_motion_hints). Entries are looked
    // up by pts at worker prep; the ring bounds memory and staleness. Multiple
    // renderer clients forward the same decoder packet, so note_motion_hints
    // replaces an existing equal-PTS entry and these remain six SOURCE-frame
    // slots rather than six renderer submissions.
    struct MotionHints {
        double pts_ms = -1.0;
        double frame_ms = 41.7;
        int blocks_w = 0;
        int blocks_h = 0;
        int source_width = 0;
        int source_height = 0;
        std::vector<int16_t> mv_xy;
        std::vector<uint8_t> valid;
    };
    static constexpr size_t kHintRing = 6;
    mutable std::mutex hints_mtx_;
    std::array<MotionHints, kHintRing> hints_;
    size_t hint_write_ = 0;
    bool fetch_motion_hints(double pts_ms, MotionHints& out) const;

    mutable std::mutex meta_mtx_;
    std::string provider_ = "none";
    std::string error_;
    std::atomic<float> fps_{0.0f};
    std::atomic<float> motion_{0.0f};
    // Per-cycle worker stage costs, averaged over the same 2s window as fps_.
    std::atomic<float> flow_ms_{0.0f};   // flow estimation + reprojection + prep
    std::atomic<float> infer_ms_{0.0f};  // engine.infer()
    // Historical aggregate kept for dashboards. It covers temporal state
    // evolution plus contour/ownership construction and final packing.
    std::atomic<float> stab_ms_{0.0f};
    // Fine-grained work diagnostics. These are observational only: no
    // behaviour or scheduling decision may depend on them.
    std::atomic<float> obs_ms_{0.0f};     // confidence + boundary + refine
    std::atomic<float> guard_ms_{0.0f};   // boundary-motion conditioning
    std::atomic<float> reproj_ms_{0.0f};  // stabilizer.reproject()
    std::atomic<float> step_ms_{0.0f};    // temporal controls + step/retry
    std::atomic<float> realign_ms_{0.0f}; // realign_contours()
    std::atomic<float> owner_ms_{0.0f};   // build_geometry_map()
    std::atomic<float> owner_local_ms_{0.0f}; // edge/local ownership analysis
    std::atomic<float> owner_prop_ms_{0.0f};  // six-hop geodesic propagation
    std::atomic<float> pack_ms_{0.0f};    // RG16 + transport publication pack
    std::atomic<bool> gpu_owner_{false};  // worker publishes DirectCompute inputs
    std::atomic<bool> gpu_ownership_enabled_{false};
    std::atomic<float> source_dt_ms_{120.0f}; // source VIDEO-PTS interval
    std::atomic<float> update_dt_ms_{120.0f}; // COMPUTE map-update interval
    // --- wait instrumentation (diagnostic only; no behaviour depends on it) --
    // flow_ms/infer_ms/stab_ms time WORK. A worker cycle can also be spent
    // BLOCKED, and that time was invisible: measured stages summed to ~31 ms
    // inside a measured 51 ms cycle on the edge264 path. These four name the
    // gap. Averaged over the same 2 s window as the stage timers.
    std::atomic<float> inwait_ms_{0.0f};   // blocked waiting for a submission
    std::atomic<float> reswait_ms_{0.0f};  // blocked in InferPipe::wait_result
    std::atomic<float> joinwait_ms_{0.0f}; // blocked joining flow/future tasks
    std::atomic<float> cycle_ms_{0.0f};    // whole iteration, loop top to top
    // The four above close the cycle to the millisecond (work + inwait ==
    // cycle), which is precisely why they cannot say WHY inwait grows. These
    // two name the segment they leave dark, on the client side of the mailbox:
    //   pass_ms_   -- wall-clock period of the render pass that feeds us. If it
    //                 tracks cycle_ms, the renderer sets the cadence and the
    //                 worker is merely following it.
    //   taplat_ms_ -- capture-to-submit latency of one tap: how long a GPU
    //                 readback takes to reach the mailbox, in wall time. One
    //                 render pass is by design; more means copies are landing
    //                 late and each miss costs a whole source interval.
    // Accumulated from client threads, snapshotted by the worker's 2 s window.
    // Sums are integer MICROSECONDS, not doubles: std::atomic<double> has no
    // fetch_add before C++20 and this target is C++17. Microsecond resolution
    // is three orders finer than anything reported here.
    std::atomic<float> pass_ms_{0.0f};
    std::atomic<float> taplat_ms_{0.0f};
    std::atomic<int64_t> last_pass_ns_{0};
    std::atomic<uint64_t> pass_count_{0};
    std::atomic<uint64_t> pass_us_sum_{0};
    std::atomic<uint64_t> taplat_count_{0};
    std::atomic<uint64_t> taplat_us_sum_{0};
    // Tap accounting, SERVICE-side so it survives leader election: only one of
    // the N client surfaces ever feeds, and it is not necessarily the one whose
    // status the player polls. grants-submits == presented frames that were
    // granted a tap but produced no submission (the readback had not landed).
    std::atomic<uint64_t> grants_{0};
    std::atomic<uint64_t> submits_{0};
    // A content PTS may be presented repeatedly while paused. Such presents
    // may redraw but must never advance depth-temporal state.
    std::atomic<double> last_submitted_video_ms_{-1.0};
    std::atomic<uint64_t> duplicate_pts_{0};
    // Why a granted tap produced nothing: the ring held no pending copy at all
    // (empty) versus it held one the GPU had not finished (stalled). The two
    // point at completely different fixes, so they are counted apart.
    std::atomic<uint64_t> drain_empty_{0};
    std::atomic<uint64_t> drain_stalled_{0};
    // Stabilizer resets, split by CAUSE. A reset makes the worker discard the
    // in-flight map instead of publishing it, so a reset arriving every frame
    // is indistinguishable from a freeze on screen while the worker, the pipe
    // and the audio all stay perfectly healthy. Only a per-cause count can say
    // whether a still image means "blocked" or "resetting"; `map_reset_` counts
    // the resets the worker actually consumed, so a storm is visible in normal
    // operation and not only in a post-mortem.
    // Every wants_input() call, and the subset refused because the worker has
    // not yet taken the previous map. See the comment at that refusal.
    std::atomic<uint64_t> taps_{0};
    std::atomic<uint64_t> input_busy_{0};
    std::atomic<uint64_t> reset_seek_{0};
    std::atomic<uint64_t> reset_geom_{0};
    std::atomic<uint64_t> reset_attach_{0};
    std::atomic<uint64_t> map_reset_{0};
    std::atomic<uint64_t> map_dropped_{0};
    // Plate-vs-cut accounting. plate_post_ counts presents where the plate was
    // LIVE while the advisory still remembered a cut within the last 500 ms —
    // i.e. after the -150 ms hold released it. plate_cut_in_ is the advisory
    // offset of the most recent such present: the exact distance from the cut
    // at which remembered background is allowed back on screen.
    std::atomic<uint64_t> plate_held_{0};
    std::atomic<uint64_t> plate_post_{0};
    std::atomic<float> plate_cut_in_{0.0f};
    std::atomic<bool> plate_requested_{false};
    std::atomic<bool> plate_armed_{false};
    std::atomic<bool> plate_live_{false};
    std::atomic<float> effective_alpha_{0.0f};
    std::atomic<float> scene_change_{0.0f};
    std::atomic<float> confidence_{1.0f};
    std::atomic<float> flow_{0.0f};
    std::atomic<float> stability_{0.0f};
    std::atomic<float> history_support_{1.0f};
    std::atomic<float> suggested_convergence_{0.5f};
    std::atomic<int> temporal_views_{1};
    // Stable encoded-letterbox observation, expressed in SOURCE pixels.
    // Zero/confidence 0 means no trustworthy horizontal matte was found.
    std::atomic<int> crop_top_{0};
    std::atomic<int> crop_bottom_{0};
    std::atomic<int> crop_source_width_{0};
    std::atomic<int> crop_source_height_{0};
    std::atomic<float> crop_confidence_{0.0f};
    // True after eight agreeing observations of either a matte or no matte.
    // Unlike crop_confidence, this can certify a transition back to 16:9.
    std::atomic<bool> crop_ready_{false};
    std::atomic<uint64_t> cuts_{0};
    std::atomic<uint64_t> cut_boundary_{0};
    std::atomic<uint64_t> cut_source_{0};
    std::atomic<uint64_t> cut_depth_{0};
    // Depth-cut storm suppressions (2026-08-10, cut_sup=floor:conf:rate in
    // the [2D3D] line): snapshots of the stabilizer's cumulative counters --
    // floor = adaptive-gate baseline floor, conf = low-confidence refusal,
    // rate = refractory refusal. See cut_storm_hardening in
    // depth_stabilizer.h; SYLC_SYNTH3D_DEPTHCUT_STORM=0 rolls back.
    std::atomic<uint64_t> cut_suppressed_floor_{0};
    std::atomic<uint64_t> cut_suppressed_conf_{0};
    std::atomic<uint64_t> cut_suppressed_rate_{0};
    // Cuts raised by the stabilizer's sign guard (2026-12-06).
    std::atomic<uint64_t> cut_sign_{0};
    // Life of a scout boundary, which is the PRIMARY cut path: the scout
    // analyses decoded-future frames at 64px and publishes the boundary
    // before presentation.  Until these existed, a boundary that was recorded
    // and then expired unconsumed was indistinguishable from one that was
    // never published -- and `cut_bnd` counts only the consumed ones, so the
    // loss was invisible.  bnd_rec = accepted as a new boundary, bnd_mrg =
    // merged into an existing one within the 21 ms window (scout and worker
    // reporting the same cut), bnd_exp = pruned at the 4 s media horizon
    // WITHOUT ever having been crossed, i.e. a cut seen and then dropped.
    mutable std::atomic<uint64_t> cut_recorded_{0};
    mutable std::atomic<uint64_t> cut_merged_{0};
    mutable std::atomic<uint64_t> cut_expired_{0};
    // Peak source-histogram distance since the last status read.  `scene=` is
    // an instantaneous sample taken every ~10 s, so it lands on a cut frame
    // essentially never and cannot answer whether the fallback leg's signal
    // ever reaches scene_cut_threshold on this content.
    mutable std::atomic<uint32_t> scene_peak_bits_{0};
    // Media pts of the last observation the worker consumed, so the scout's
    // thread can tell whether the boundary it is recording is already behind
    // the playhead.  bnd_late counts exactly those.
    std::atomic<double> consumed_video_ms_{-1.0};
    mutable std::atomic<uint64_t> cut_late_{0};
    // A boundary that lands AT or just behind the last consumed observation
    // can never satisfy cross_shot_gate's strict containment: `previous <
    // boundary` fails for every interval afterwards.  It is not a rare race
    // -- the scout dates a cut at the NEW shot's first frame, which is
    // exactly the frame the worker just consumed, so the common case is a
    // dead boundary.  Measured lateness: 0 to 42 ms, i.e. zero to one frame
    // at 23.976, never seconds.  Carrying it to the NEXT observation turns a
    // missed reset into a one-frame-late reset.  The grace is bounded so a
    // genuinely old boundary can never snap in the middle of the next shot.
    static constexpr double kLateBoundaryGraceMs = 120.0;
    std::atomic<bool> boundary_pending_{false};
    mutable std::atomic<uint64_t> cut_carried_{0};
    // Merge storm attribution.  bnd_twin is the decisive one: a boundary
    // recorded as NEW while another already sits within kTwinWindowMs means
    // the two observers dated the SAME cut more than the 21 ms merge window
    // apart, so one cut becomes two boundaries -- and the renderer, which
    // de-dupes on plate_cut_seen_ms_ + jitter, invalidates its plate a second
    // time in the middle of the following shot.
    static constexpr double kTwinWindowMs = 200.0;
    mutable std::atomic<uint64_t> cut_twin_{0};
    // Written by the inference thread itself, read by status() from another
    // thread.  It cannot live on the InferPipe: that object is a local of
    // worker_main, and a frozen worker copies nothing -- which is precisely
    // the state we need to report from.
    std::atomic<int> ipipe_phase_{0};
    std::atomic<int64_t> ipipe_since_ms_{0};
    // Worker-side twin of the pipe heartbeat.  ipipe=job_wait proved the
    // inference thread is healthy and merely starved, so the block is
    // upstream in worker_main -- which holds its own unbounded waits: the
    // input drain and two std::future::get() on pool flow tasks.  Same
    // contract: written before entering a wait, so a frozen worker reports
    // where.
    std::atomic<int> wphase_{0};
    std::atomic<int64_t> wphase_since_ms_{0};

    void mark_worker_phase(int phase) {
        wphase_.store(phase, std::memory_order_relaxed);
        wphase_since_ms_.store(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count(),
            std::memory_order_relaxed);
    }
    int64_t wphase_age_ms() const {
        const int64_t since = wphase_since_ms_.load(std::memory_order_relaxed);
        if (since <= 0) return 0;
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count() - since;
    }
    // Every region of worker_main is named and the marker is NEVER cleared back
    // to "run": a phase therefore reads as the last region ENTERED, and its age
    // as the time spent there. The previous scheme restored 0 after each wait,
    // so a freeze anywhere else reported "run" -- true but useless, and it cost
    // a whole reproduction round to learn that.
    static const char* wphase_name(int phase) {
        switch (phase) {
            case 1: return "input";
            case 2: return "prep";
            case 3: return "submit";
            case 4: return "result";
            case 5: return "flow_get";
            case 6: return "future_get";
            case 7: return "finish";
            case 8: return "publish";
            case 9: return "recycle";
            case 10: return "drain_join";
            case 11: return "drain_res";
            case 12: return "retry_sub";
            case 13: return "retry_res";
            default: return "run";
        }
    }

    // How long the inference thread has been in its current phase.  A frozen
    // pipe shows this climbing while every other timing in the line stays at
    // its last live value -- that contrast is the whole point.
    int64_t ipipe_age_ms() const {
        const int64_t since =
            ipipe_since_ms_.load(std::memory_order_relaxed);
        if (since <= 0) return 0;
        const int64_t now =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        return now - since;
    }
    // Histogram of "distance to the nearest boundary already held" at the
    // moment a NEW one is recorded.  Buckets: <21 (impossible, merged), <42,
    // <84, <200, <500, <2000, beyond.  Single-owner thread under cut_pts_mtx_.
    mutable uint64_t cut_gap_bins_[7] = {0, 0, 0, 0, 0, 0, 0};
    mutable std::atomic<uint64_t> cut_scout_{0};
    // NEW boundaries split by origin. cut_scout_ counts every call including
    // merges, which cannot attribute the over-recording: the pipeline holds
    // 47 boundaries/min where the scout publishes 8.6 and the worker's own
    // depth cuts run at 24.7. Only a split on the RECORDING path says whether
    // a depth cut -- which has already cleared the history when it fired --
    // is also leaving a boundary behind to clear it a second time.
    mutable std::atomic<uint64_t> cut_rec_scout_{0};
    mutable std::atomic<uint64_t> cut_rec_worker_{0};
    mutable std::atomic<uint32_t> merge_peak_bits_{0};

    std::string cut_gap_histogram() const {
        std::lock_guard<std::mutex> lk(cut_pts_mtx_);
        std::string out;
        for (size_t i = 0; i < 7; ++i) {
            if (i) out += ',';
            out += std::to_string(cut_gap_bins_[i]);
        }
        return out;
    }

    float merge_peak() const {
        const uint32_t bits =
            merge_peak_bits_.exchange(0u, std::memory_order_relaxed);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    // Worst lateness in media ms since the last status read.  A catch-up rule
    // is only safe if a late boundary is late by a frame or two; one that is
    // seconds behind would snap in the MIDDLE of the following shot, which is
    // worse than the miss it repairs.  The bound has to come from this number.
    mutable std::atomic<uint32_t> late_peak_bits_{0};

    float late_peak() const {
        const uint32_t bits =
            late_peak_bits_.exchange(0u, std::memory_order_relaxed);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    // Read-and-arm: returns the peak since the previous call and restarts the
    // window, so each status line describes its own interval instead of one
    // ever-growing maximum that stops being informative after the first cut.
    float scene_peak() const {
        const uint32_t bits =
            scene_peak_bits_.exchange(0u, std::memory_order_relaxed);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    std::atomic<float> depth_residual_{0.0f};
    // Ambient residual baseline the adaptive depth-cut gate compares against
    // (depthbase= in the [2D3D] line): tune cut_baseline_gain with evidence.
    std::atomic<float> depth_baseline_{0.0f};
    std::atomic<int64_t> last_snap_ms_{-1};
    std::atomic<double> last_snap_video_ms_{-1.0};
    // Look-ahead advisory intake (see set_lookahead_advisory).
    std::atomic<double> lookahead_cut_ms_{kLookaheadNone};
    std::atomic<double> lookahead_storm_ms_{kLookaheadNone};
    std::atomic<int64_t> lookahead_set_ms_{-1};
    // Advisory reads that were stale-positive across a landed cut (see
    // lookahead_cut_in_ms; phase-sensitive, never compare across runs).
    // mutable: counted from the const accessor on the present path.
    mutable std::atomic<uint64_t> la_stale_{0};
    std::atomic<int> prep_transfer_{-1};   // -1 = nothing accepted yet
    std::atomic<uint64_t> edge_lag_bins_[kEdgeLagBins] = {};
    std::atomic<bool> tone_lock_{false};   // SYLC_SYNTH3D_TONE_LOCK=1 (diagnostic)
    // Advisory raw-delay sign transitions = cuts that travelled through the
    // pump. Phase- and surface-count-invariant (claimed once via exchange);
    // the honest cross-run witness/denominator for la_stale.
    mutable std::atomic<double> la_prev_raw_{kLookaheadNone};
    mutable std::atomic<uint64_t> la_seen_{0};
};
