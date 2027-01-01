// Native D3D11 renderer for SyLC 3D Player (Tokyo #3).
//
// STAGE S1: owns a Win32 HWND-bound, flip-model, FP16 scRGB(HDR) swapchain and
// presents (clears to black) on demand. No decode, no shader, no upload yet —
// this stage only proves the HDR swapchain comes up and presents, and that
// fullscreen toggling preserves the HDR flip-model path.
//
// THREADING CONTRACT (see native_renderer/NATIVE_RENDERER_DESIGN.md §0/§5):
// there is intentionally NO internal present loop. Every method must be called
// from the single owning thread (later: the decode/present thread). Presentation
// is "on arrival", driven by the decoder's existing audio-locked pacing — never
// by a renderer-side clock — to avoid double-pacing the velvet liquid scheduler.
//
// The whole header is gated on SYLC_NATIVE_RENDERER so the module builds
// unchanged when the renderer is disabled (e.g. non-Windows or option OFF).
#pragma once
#ifdef SYLC_NATIVE_RENDERER

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "depth_engine.h"   // kDefaultDepthSide (default synth3d inference grid)

namespace sylc {

struct ShutterPlan;   // shutter/shutter_screen.h
struct ShutterTold;

class NativeRenderer {
public:
    NativeRenderer();
    ~NativeRenderer();

    NativeRenderer(const NativeRenderer&) = delete;
    NativeRenderer& operator=(const NativeRenderer&) = delete;

    // Create the D3D11 device + flip-model FP16 scRGB swapchain on an existing
    // Win32 window. `hwnd` is the HWND passed from Python as an integer (e.g.
    // int(widget.winId())). `width`/`height` are the initial backbuffer size in
    // physical pixels. Returns false on failure (see last_error()).
    // hdr selects the swapchain FORMAT (which determines how DWM interprets the
    // values — format matters, not just SetColorSpace1):
    //   hdr=false (SDR display): R8G8B8A8_UNORM + default G22/sRGB. DWM treats the
    //     values as gamma-encoded, so the shader's gamma-domain output displays
    //     correctly with NO EOTF (set output_gamma=0). This matches the Qt path on
    //     an SDR display.
    //   hdr=true (HDR display): R16G16B16A16_FLOAT + scRGB G10 (linear). DWM treats
    //     the values as LINEAR, so the shader output must be linearized first
    //     (output_gamma ~2.4) and scaled by the SDR white level.
    bool initialize(uint64_t hwnd, uint32_t width, uint32_t height, bool hdr = false);

    // --- Shutter glasses on a fast screen (2026-12-19) ------------------------
    // In place of initialize(): the window belongs to a presenter with a thread and a
    // device of its own, which shows both eyes in turn at the screen's cadence
    // (shutter/sequential_output.h). present() then draws the two eyes (stereo_mode 4)
    // into the presenter's queue: it waits for nothing, whatever interval is asked for.
    // Everything else (uploads, overlays, colour, picture scale, synth3d) is unchanged.
    bool initialize_shutter(const ShutterPlan& plan);
    // Optional SDR FramePack mirror, consumed by the isolated HDMI process.
    uint64_t begin_hdmi();
    void end_hdmi();
    // For the next present() only: the picture's place in the film, and in how many
    // milliseconds its sound is heard. Without it the pair is shown at once.
    void set_shutter_due(double pts_ms, double in_ms);
    void set_shutter(double offset_ms, double lit, double scan, bool swap_eyes);
    // A seek: the pairs that wait belong to the moment that was left.
    void shutter_forget();
    // The window is being hidden: nothing is presented and the glasses are let go, until
    // the next present().
    void shutter_suspend();
    ShutterTold shutter_told();
    bool is_shutter() const;
    // Tests: the picture stereo_mode 4 draws for one eye (0 left, 1 right).
    bool render_readback_eye(int eye, std::vector<uint8_t>& out, uint32_t& w, uint32_t& h,
                             std::string& err);

    // Flip-model requires ResizeBuffers on window resize (a viewport change is
    // not enough). Releases the RTV, resizes, recreates the RTV. No-op for a
    // degenerate (minimized) size.
    bool resize(uint32_t width, uint32_t height);

    // --- S2: frame upload + shaded draw -------------------------------------
    // Set the shader uniforms (cbuffer b0). stereo_mode: 0=2D,1=framepack,2=SBS,
    // 3=TAB. subtitle_rect is normalized (x,y,w,h). sdr_white = SDRWhiteNits/80.
    // subtitle_disparity: stereoscopic subtitle depth — horizontal disparity
    // normalized to EYE width; > 0 = crossed (overlay floats in FRONT of the
    // screen), 0 = screen depth. Each eye view is shifted by half, in opposite
    // directions. Ignored in 2D mode.
    void set_uniforms(int stereo_mode, int subtitle_enabled,
                      float rect_x, float rect_y, float rect_w, float rect_h,
                      float sdr_white_level, float output_gamma = 0.0f,
                      float subtitle_disparity = 0.0f);

    // Independent stereoscopic UI/HUD layer. Its normalized rectangle is in
    // one-eye video coordinates, exactly like subtitles, so SBS/TAB/FramePack
    // receive one complete copy per eye. opacity is clamped to [0,1].
    void set_hud_state(bool enabled,
                       float rect_x, float rect_y, float rect_w, float rect_h,
                       float disparity = 0.0f, float opacity = 1.0f);

    // Upload one R8 plane. plane_index: 0=Y_L,1=U_L,2=V_L,3=Y_R,4=U_R,5=V_R.
    // The texture is (re)created to (width,height) on first use / size change, so
    // no padding is needed (texture matches source exactly). src_stride is the
    // source row stride in bytes; the copy honors the GPU's mapped RowPitch.
    bool upload_plane(int plane_index, const uint8_t* data,
                      uint32_t width, uint32_t height, uint32_t src_stride);

    // Upload one 16-bit plane into an R16_UNORM texture (10-bit HEVC: yuv420p10le
    // stores the value in the LOW bits). Same plane_index mapping as upload_plane;
    // the texture is (re)created when the FORMAT or dimensions change. src_stride is
    // the source row stride in BYTES (tight = width*2). Pair with set_plane_scale()
    // so the shader rescales the sample back to [0,1] before YUV->RGB.
    bool upload_plane16(int plane_index, const uint16_t* data,
                        uint32_t width, uint32_t height, uint32_t src_stride);

    // Media presentation timestamp of the planes uploaded for the next
    // present, in milliseconds. Negative/non-finite means unavailable and
    // activates the renderer-side steady-clock fallback. This value travels
    // with the exact readback pixels; it is never reconstructed from inference
    // or GUI cadence.
    void set_video_time_ms(double video_time_ms);
    void synth3d_set_relief(bool volume, bool window, bool fast);
    void synth3d_batch(uint64_t batch);
    bool synth3d_lead(const uint8_t* const planes[3], const uint32_t strides[3],
                      uint32_t w, uint32_t h, uint32_t cw, uint32_t ch,
                      bool wide, double future_ms, uint64_t token = 0);
    bool synth3d_reuse(uint64_t token, float scale);
    bool synth3d_export_mode();
    bool synth3d_wait(double pts, int timeout_ms);

    // Select which synthesized trio a one-eye stereo_mode=0 surface exposes.
    // 0=left (default), 1=right (Dual Projector's right-hand window).
    void set_synth3d_output_eye(int eye);

    // Per-sample scale multiplied into every Y/U/V texel BEFORE the YUV->RGB math
    // (stored in the cbuffer). 1.0 = 8-bit R8 (identity); 65535/1023 ~= 64.06 maps a
    // 10-bit value stored low in an R16_UNORM texel back to [0,1]. Takes effect on
    // the next present. 8-bit uploads must set this to 1.0.
    void set_plane_scale(float scale);

    // HDR10/PQ color selectors (HEVC). Stored in the cbuffer (c3.y/c3.z). Both 0 (DEFAULT)
    // is the legacy path — BYTE-IDENTICAL for MVC/H.264 and every existing source.
    //   yuv_matrix_sel: 0 = BT.601 limited (legacy), 1 = BT.709 limited, 2 = BT.2020nc limited.
    //   transfer_sel:   0 = legacy gamma/sdr_white, 1 = PQ -> scRGB absolute (HDR display),
    //                   2 = PQ -> tone-mapped SDR (SDR display fallback).
    // Mirrors set_plane_scale: mutates only these two cbuffer fields and re-uploads, so a
    // per-frame color-param change takes effect without re-specifying every other uniform.
    // Takes effect on the next present; serialized by the same mutex as the sibling setters.
    void set_color_params(int yuv_matrix_sel, int transfer_sel);

    // Tone parameters (2026-12-09). peak_nits: the source's peak light, for the
    // conversion of a PQ / HLG picture to SDR (transfer_sel 2 / 4): > 0 selects the
    // BT.2390 EETF from that peak to a 100 cd/m2 SDR display, encoded as an SDR master
    // (BT.1886); <= 0 keeps the former curve (Reinhard per channel, SYLC_SDR_CURVE=0).
    // overlay_white: scRGB light of white subtitles in the HDR outputs (1 / 3).
    // Same contract as set_color_params: two cbuffer fields, re-uploaded.
    void set_tone_params(float peak_nits, float overlay_white);

    // Video range decoding (2026-12-09): 0 = luma and chroma expanded from video
    // range as the standard says, around the exact neutral code, for every source;
    // 1 = the former decoding of SDR pictures (chroma not expanded, centred half a
    // code off: -12 % saturation), SYLC_LIMITED_RANGE=0. PQ / HLG always standard.
    void set_range_mode(int mode);

    // HDR output adapted to the display (2026-12-09): display_peak_nits > 0 compresses
    // the picture (BT.2390 EETF on max(R,G,B)) from the source's peak (tone_peak_nits,
    // 1000 when 0) x gain to the display's peak; gain scales the picture's light first
    // (HDR brightness; <= 0 = 1). Only the HDR outputs (transfer_sel 1 / 3).
    void set_hdr_params(float display_peak_nits, float gain);

    // C2: display-aspect override for the packed-frame formats. > 0 forces the display
    // aspect (width/height) used by the letterbox/pillarbox geometry instead of deriving
    // it from the uploaded eye dimensions. Needed for half-SBS/half-TAB, where each eye is
    // squeezed (e.g. 960x1080) yet must display at the ORIGINAL 2D aspect (the packed
    // frame's own W/H). 0.0f = derive from planes (default; full formats, MVC, 2D).
    // 2D, SBS and TAB main-window canvases all preserve this source aspect; only the
    // physical FramePack canvas remains fixed at 1920/2205. Takes effect on the next
    // present; serialized by the same mutex as the sibling setters.
    void set_source_aspect(float aspect);

    // Picture format (anamorphic lens / constant image height): independent horizontal
    // and vertical scale of the displayed picture. Each eye is scaled about the centre
    // of ITS OWN slot (the window, its half for SBS/TAB, the 1080-line slot of a frame-
    // packed eye) and clipped to that slot, so both eyes always show the same part of
    // the picture. 1/1 (the default) is the unscaled path, byte-identical to a build
    // without this call. Takes effect immediately, including while paused.
    void set_picture_scale(float scale_x, float scale_y);

    // --- synth3d (2D->3D): AI depth + DIBR warp ------------------------------
    // Turns the uploaded 2D source into a synthesized stereo pair, in place: the six
    // plane SRVs the display draw (and cast_encode) consume are substituted with six
    // warp outputs produced on the GPU from a monocular depth map. The depth itself is
    // inferred by a process-wide worker (ONNX Runtime) that NEVER touches D3D or a
    // renderer mutex. Surfaces using the same model share that worker and its latest
    // immutable depth map, so a slow or failed model only lowers the depth refresh
    // rate — decode and present never wait for it (spec Sec.7).
    //
    // set_synth3d(true, ...): create the GPU pipeline and attach to the shared service.
    //   The ORT session is built on its worker (it takes seconds), so this returns
    //   immediately. strength_pct = max disparity as a % of image width; convergence =
    //   the normalized nearness placed at zero parallax (0..1); depth_view replaces the
    //   warp with a false-color visualization of the depth map; diagnostics overlays
    //   depth and the continuous disocclusion mask on the live stereo result.
    //   model_path/ort_dir may be empty when a debug test depth drives the warp.
    //   side preserves the square API. Positive grid_width/grid_height override
    //   it for a fixed rectangular model and are part of the shared-service key.
    //   crop_top/crop_bottom are normalized source-image mattes removed before
    //   inference; the warp maps the rectangular depth back into that same ROI.
    // set_synth3d(false): detach and return to untouched source planes on the next
    //   present. At most one idle service stays warm; cleanup is never joined under
    //   a renderer mutex.
    // synth3d_status(): one parseable line beginning with
    //   "state=... provider=... side=... fps=... source_ms=... update_ms=... "
    //   "age_ms=... clients=... cuts=... motion=... alpha=... scene=... "
    //   "crop=top:bottom:sourceW:sourceH crop_conf=... crop_ready=... "
    //   "grid=WxH instance=... err=...".
    //   source_ms is media-PTS spacing; update_ms is compute/map cadence.
    //   state reports a renderer-local GPU error before the shared engine's state;
    //   a debug test depth drives the warp independently of it. side is 0 when
    //   nothing is attached (the running line also carries views= before side=).
    bool set_synth3d(bool enabled, float strength_pct = 1.5f, float convergence = 0.5f,
                     bool depth_view = false,
                      const std::wstring& model_path = std::wstring(),
                      const std::wstring& ort_dir = std::wstring(),
                      bool diagnostics = false,
                      int side = kDefaultDepthSide,
                      int grid_width = 0, int grid_height = 0,
                      float crop_top = 0.0f, float crop_bottom = 0.0f,
                      bool auto_convergence = false,
                      bool temporal_fill = false,
                      bool stereo_lab = true,
                      bool comfort_enabled = false,
                      float comfort_soft_pct = 0.0f,
                      float comfort_hard_pct = 0.0f,
                      bool comfort_apply = false);
    std::string synth3d_status() const;
    // Start-up (lot 4): build the conversion's shader objects now, on this
    // renderer's device, so the driver has compiled them when the conversion is
    // switched on.  Changes nothing observable: the pipeline stays apart until
    // set_synth3d(true) adopts it, every other synth3d_* call behaves as if it
    // did not exist.  False before initialize() or when creation failed.
    bool synth3d_prewarm();
    // Debug/tests. set_test_depth(nullptr, 0) returns to the engine; otherwise q16
    // points at a synth3d_grid_width()*synth3d_grid_height() map that bypasses inference
    // entirely, and `count` is how many uint16 elements that buffer actually holds.
    // Returns false (arming nothing) when count does not match the live grid --
    // the grid follows the depth preset, so a caller CAN hold a map of the wrong
    // size, and neither over-reading it nor cropping it is acceptable. True when
    // no pipeline exists yet: that stays the historic silent no-op, and nothing
    // is read. read_plane stages one warp output back to the CPU (slot 0..5 =
    // Y_L,U_L,V_L,Y_R,U_R,V_R; diagnostic 6/7 = packed provenance L/R,
    // 8 = Geometry RG16, 9 = raw surface RGBA16, 10 = transport RGBA16);
    // it MAPs blocking, never on the playback path.
    bool synth3d_set_test_depth(const uint16_t* q16_or_null, size_t count);
    bool synth3d_set_test_geometry(const uint16_t* depth,
                                   const uint16_t* owned,
                                   const uint16_t* safety,
                                   const uint16_t* ownership,
                                   size_t count);
    // Prototype: attach an externally generated R8 human alpha matte to the
    // current frame. It may be lower resolution than the source but must keep
    // its aspect ratio. mode 1 is a conservative safety/ownership guard;
    // mode 2 also enables transition-band alpha reconstruction. nullptr
    // disables the prototype with no change to depth or renderer state.
    bool synth3d_set_test_matte(const uint8_t* alpha_or_null,
                                uint32_t width, uint32_t height,
                                size_t count, int mode,
                                const uint8_t* reliability_or_null = nullptr,
                                size_t reliability_count = 0);
    // The same matte, already in the renderer's texture layout: computed once
    // by synth3d_pack_human_matte (any thread, no renderer needed) and handed
    // to every renderer, which then only copies it. `out_rgba` receives
    // 4 * width * height bytes; `count` is width * height.
    static void synth3d_pack_human_matte(const uint8_t* alpha, uint32_t width,
                                         uint32_t height,
                                         const uint8_t* reliability_or_null,
                                         uint8_t* out_rgba);
    // Depth-model input preparation selected for a renderer whose transfer
    // selector is `display_transfer_sel` (plan 2026-12-06, chantier 1.1).
    // canonical < 0 follows the process switch SYLC_SYNTH3D_PREP_CANONICAL.
    static int synth3d_prep_transfer(int display_transfer_sel,
                                     int canonical = -1);
    // Local safety valve of the 2D->3D warp (2026-12-06): unsafe texels
    // take the depth of their neighbourhood instead of being flattened
    // toward the screen plane. Remembered across set_synth3d; off until
    // the host asks for it.
    void synth3d_set_safety_valve_local(bool on);
    bool synth3d_safety_valve_local() const { return synth3d_valve_local_; }
    // Two-layer contours of the 2D->3D warp (2026-12-06): at a real depth
    // step, a soft near layer over a far layer continued behind it instead
    // of one stretched picture. Remembered across set_synth3d; off until
    // the host asks for it.
    void synth3d_set_contour_layers(bool on);
    bool synth3d_contour_layers() const { return synth3d_contour_layers_; }
    bool synth3d_set_packed_matte(const uint8_t* rgba, uint32_t width,
                                  uint32_t height, size_t count, int mode);
    // Arm the future-frame evidence consumed by the next synth3d present.
    // `bytes_per_sample` is 1 (R8) or 2 (R16); flow is current->future in
    // inference-grid pixels.  Passing a null luma through
    // synth3d_clear_lookahead() is the explicit rollback/reset path.
    bool synth3d_set_lookahead_frame(
        const void* y, uint32_t y_w, uint32_t y_h, uint32_t y_stride,
        const void* u, uint32_t u_w, uint32_t u_h, uint32_t u_stride,
        const void* v, uint32_t v_w, uint32_t v_h, uint32_t v_stride,
        int bytes_per_sample, float plane_scale,
        const float* flow_x, const float* flow_y,
        const float* flow_reliability,
        uint32_t flow_w, uint32_t flow_h, size_t flow_count,
        double current_pts_ms, double future_pts_ms);
    void synth3d_clear_lookahead();
    // The live inference grid every depth-side resource is sized for (and the
    // element count per side that set_test_depth demands); 0 before any synth3d
    // pipeline has been created.
    int synth3d_side() const;
    int synth3d_grid_width() const;
    int synth3d_grid_height() const;
    bool synth3d_read_plane(int slot, std::vector<uint8_t>& out, uint32_t& w,
                            uint32_t& h, uint32_t& bpp, std::string& err);
    // Debug/tests (round 5a): the temporal background plate, grid-sized
    // RGBA16_UNORM (Y,U,V,confidence). Fails until temporal_fill has run.
    // Look-ahead advisory (two-filter scout): presented-relative delays in ms
    // to the next observed cut / motion-storm onset (<0 = none). False when
    // synth3d is not running. Lock-free beyond the renderer mutex.
    bool synth3d_set_lookahead(double cut_in_ms, double storm_in_ms,
                               double cut_pts_ms = -1.0);
    // Codec motion hints for one decoded frame (phase 1, 04/08): forwarded
    // to the depth service as fuse_bidirectional's third candidate. False
    // when synth3d is not running.
    bool synth3d_set_motion_hints(double pts_ms, double frame_ms,
                                  int blocks_w, int blocks_h,
                                  int source_width, int source_height,
                                  std::vector<int16_t>&& mv_xy,
                                  std::vector<uint8_t>&& valid);
    bool synth3d_read_plate(std::vector<uint8_t>& out, uint32_t& w,
                            uint32_t& h, std::string& err);
    // Seek: re-prime the temporal depth filter on the next inference rather than let it
    // blend the EMA across the discontinuity (the same mechanism as its scene-cut snap).
    // Cheap, and a no-op when no synth3d pipeline exists.
    void synth3d_notify_seek();
    // Debug: opt into a post-cut/seek ease-out ramp (ms, default 0).
    // A positive duration overrides late-cut recovery. No-op when no
    // synth3d pipeline exists yet.
    void synth3d_set_ramp_ms(float ramp_ms);

    // Upload the RGBA8 subtitle overlay (texture slot t0). Straight alpha.
    bool upload_subtitle(const uint8_t* data,
                         uint32_t width, uint32_t height, uint32_t src_stride);

    // Straight-alpha RGBA8 playback HUD (texture slot t7), independent from
    // t0 so subtitles and controls can be shown at different stereo depths.
    // The optional thumbnail contains tightly packed 10-bit 4:2:0 planes.
    // Its rectangle is in HUD pixels, before stereo placement or scaling.
    struct HudPreview {
        const uint16_t* planes[3];
        uint32_t x, y, width, height;
    };
    bool upload_hud(const uint8_t* data,
                    uint32_t width, uint32_t height, uint32_t src_stride,
                    const HudPreview* preview = nullptr);

    // Forget the current frame (present() falls back to clearing black).
    void clear_frame();

    // S3: seek/pause gate. While paused, present() holds the last presented frame
    // (does no GPU work) so a seek can refeed/realloc without racing the present
    // path. All public runtime methods are serialized by an internal mutex, so the
    // presenter thread (present/upload) and the GUI thread (resize/pause) are safe
    // to call concurrently.
    void pause();
    void resume();
    bool is_paused() const { return paused_; }

    // Clear the current back buffer to opaque black and Present. Interval 1 is
    // the timing-authority default; interval 0 is used only for a simultaneous
    // secondary preview so a second swapchain cannot block frame delivery.
    // If a frame has been uploaded and the pipeline is ready, draws the shaded,
    // aspect-correct quad before presenting; otherwise presents black (S1).
    bool present(uint32_t sync_interval = 1);

    // HDR export (SDR choice): draw the uploaded mono picture with the display
    // pipeline -- same shaders, sampler, cbuffer (set_color_params), no synth3d --
    // into an off-screen R8G8B8A8_UNORM target the size of the picture (the format
    // of the SDR swap chain), and read it back. Presents nothing. out: w*h*4 bytes.
    bool render_readback_rgba(std::vector<uint8_t>& out, uint32_t& w, uint32_t& h,
                              std::string& err);
    // The same draw into an R16G16B16A16_FLOAT target (the HDR swap chain's format,
    // scRGB): out holds w*h*4 half floats. Tests of the HDR output.
    bool render_readback_scrgb(std::vector<uint16_t>& out, uint32_t& w, uint32_t& h,
                               std::string& err);

    // Where the most recent present() spent its time, in milliseconds. Always
    // recorded: the cost is five clock reads per frame. gpu_ms stays -1 unless
    // the probe below is on. The DXGI counters -- the swap chain's own account
    // of which refresh a present reached -- are read only while
    // set_present_frame_stats(true) is in force, and are meaningful only when
    // stats_valid is true.
    struct PresentTiming {
        uint64_t serial = 0;          // presents that reached IDXGISwapChain::Present
        uint32_t interval = 0;        // sync interval of that present
        double lock_ms = 0.0;         // waiting for the renderer mutex
        double synth_ms = 0.0;        // 2D->3D passes, CPU side (command submission)
        double draw_ms = 0.0;         // display quad, CPU side
        double gpu_ms = -1.0;         // probe only: until the GPU finished this frame
        double present_ms = 0.0;      // inside IDXGISwapChain::Present
        bool     stats_valid = false;
        uint32_t present_count = 0;          // DXGI_FRAME_STATISTICS.PresentCount
        uint32_t present_refresh_count = 0;  // refresh at which that present showed
        uint32_t sync_refresh_count = 0;     // refresh of the last vblank sampled
        int64_t  sync_qpc = 0;               // QueryPerformanceCounter at that vblank
        uint32_t last_present_count = 0;     // GetLastPresentCount()
    };
    PresentTiming present_timing() const;
    // Diagnostic only, off by default: make present() wait until the GPU has
    // finished the frame before handing it to DXGI, and report that wait as
    // gpu_ms. It changes timing, so it must never be left on in normal playback.
    void set_present_gpu_probe(bool enabled);
    // Diagnostic only, off by default: read DXGI's frame statistics after each
    // present (see PresentTiming). It does not change timing.
    void set_present_frame_stats(bool enabled);

    // True if the scRGB HDR color space was accepted by the swapchain/output.
    bool is_hdr() const { return hdr_enabled_; }

    // Human-readable backend description and last error, for smoke tests.
    std::string backend_info() const { return backend_info_; }
    std::string last_error() const { return last_error_; }

    // Release all D3D resources. Idempotent.
    void shutdown();

    // --- SyLC Cast (PC sender): NV12-SBS pack + NVENC HEVC encode -----------
    // A cast pipeline (Task-2 SbsNv12Packer + Task-1 NvencEncoder) bound to THIS
    // renderer's D3D11 device. It consumes the SAME six YUV plane SRVs uploaded by
    // set_yuv_frame (srv[1..6] = L Y/U/V, R Y/U/V) — never RGB — packs them into an
    // NV12 3840x1080 side-by-side texture, and encodes that to HEVC. The cast path
    // never calls present(); it only needs the device/context/srv. The three stateful
    // methods (cast_start / cast_encode / cast_stop) are serialized by the same internal
    // mutex as the render/upload path; cast_available() is a lock-free NVENC probe that
    // takes no lock and touches no shared state.
    //
    // cast_available(): true if NVENC (nvEncodeAPI64.dll) is present. Safe on a host
    //   with no NVIDIA GPU (returns false; no device needed).
    // cast_start(mode,fps,bitrate): build the packer + encoder on impl_->device.
    //   mode = "lossless" (LosslessWired, bit-exact) or anything else (CbrLowLatency).
    //   bitrate_bps applies to CBR only (<=0 keeps the encoder default). false on error.
    // cast_encode(pts_ms,force_idr): pack the last-uploaded planes and encode ONE
    //   frame; returns the HEVC Annex-B packets (empty on error, see last_error()).
    // cast_reconfigure(mode,bitrate): hot-change the RUNNING encoder to a new bitrate/mode
    //   mid-stream without tearing down the packer/texture. A same-mode bitrate change goes
    //   through NvEncReconfigureEncoder (seamless, no session teardown); a mode switch the
    //   driver won't reconfigure cleanly falls back to an encoder-only reopen (the packer
    //   and its NV12 texture stay; only the NVENC session cycles + re-registers). Either
    //   way the next encoded frame is an IDR. false on error (see last_error()).
    // cast_stop(): flush + tear down the pipeline. Idempotent.
    bool cast_available() const;
    bool cast_start(const std::string& mode, int fps, int64_t bitrate_bps,
                    bool main10 = false);
    std::vector<std::vector<uint8_t>> cast_encode(int64_t pts_ms, bool force_idr);
    bool cast_reconfigure(const std::string& mode, int64_t bitrate_bps);
    void cast_stop();

private:
    // Plane texture pixel format. Kept free of DXGI/Windows types so this public
    // header needs no d3d headers; mapped to DXGI_FORMAT in the .cpp.
    //   R8    = 8-bit luma/chroma plane (R8_UNORM)
    //   R16   = 16-bit (10-bit HEVC) luma/chroma plane (R16_UNORM)
    //   RGBA8 = straight-alpha subtitle overlay (R8G8B8A8_UNORM)
    enum class TexFormat { R8, R16, RGBA8 };

    bool create_device();
    // present(), in its parts: the 2D->3D passes, and the picture drawn into one target.
    bool run_synth_locked();
    void publish_hdmi_locked(bool synth_ok);
    void draw_picture_locked(void* rtv, uint32_t ow, uint32_t oh, bool synth_ok);
    bool present_shutter();
    bool create_rtv_for_backbuffer();
    void release_backbuffer_views();
    // ResizeBuffers + RTV recreate assuming the impl_->mtx is ALREADY held (used by
    // both the public resize() and the present()-time self-heal so a locked present
    // never re-locks the non-recursive mutex -> deadlock).
    bool resize_backbuffer_locked(uint32_t width, uint32_t height);
    // Slot geometry (fp_hfill/fp_vfill + slot_fit) for the current mode, source aspect,
    // output size and picture scale. Caller holds impl_->mtx. Returns true if `cb` changed.
    bool apply_slot_geometry_locked(void* frame_cb) const;
    bool picture_scaled() const { return pic_scale_x_ != 1.0f || pic_scale_y_ != 1.0f; }
    bool create_pipeline();                    // shaders, input layout, sampler, cbuffer, vbuffer
    bool ensure_texture(int slot, uint32_t w, uint32_t h, TexFormat fmt);

    struct Impl;            // holds the ComPtr<> members (kept out of this header)
    Impl* impl_ = nullptr;

    bool        hdr_enabled_   = false;
    bool        pipeline_ready_ = false;
    bool        has_frame_     = false;        // a left-Y plane has been uploaded
    bool        paused_        = false;        // seek/pause gate (guarded by impl_->mtx)
    uint64_t    hwnd_   = 0;                   // owning HWND (for present()-time client-size self-heal)
    uint32_t    width_  = 0;                   // backbuffer size (physical px)
    uint32_t    height_ = 0;
    uint32_t    src_w_  = 0;                   // decoded left-Y size (for 2D aspect)
    uint32_t    src_h_  = 0;
    int         stereo_mode_ = 0;
    int         synth3d_output_eye_ = 0;
    float       plane_scale_ = 1.0f;           // cbuffer plane_scale (guarded by impl_->mtx)
    double      video_time_ms_ = -1.0;          // current source-frame PTS (mtx-guarded)
    int         yuv_matrix_sel_ = 0;           // cbuffer yuv_matrix_sel (mtx-guarded), 0=legacy BT.601
    int         transfer_sel_   = 0;           // cbuffer transfer_sel (mtx-guarded), 0=legacy
    float       tone_peak_nits_ = 0.0f;        // cbuffer tone_peak_nits (mtx-guarded), 0=former curve
    float       overlay_white_  = 203.0f / 80.0f;  // cbuffer overlay_white: BT.2408 graphics white
    int         range_mode_     = 0;           // cbuffer range_mode (mtx-guarded), 0 = standard
    float       display_peak_nits_ = 0.0f;     // cbuffer display_peak_nits, 0 = absolute light
    float       hdr_gain_       = 1.0f;        // cbuffer hdr_gain
    float       aspect_ = 0.0f;                 // C2 display-aspect override, 0=derive (mtx-guarded)
    float       pic_scale_x_ = 1.0f;            // picture format: horizontal scale (mtx-guarded)
    float       pic_scale_y_ = 1.0f;            // picture format: vertical scale (mtx-guarded)
    std::string backend_info_;
    std::string last_error_;
    bool synth3d_valve_local_ = false;   // local safety valve (see the setter)
    bool synth3d_contour_layers_ = false;  // two-layer contours (see the setter)
};

} // namespace sylc

#endif // SYLC_NATIVE_RENDERER
