// Synth3D — device-local GPU passes backed by the process-wide depth service.
// See include/synth3d.h for the pipeline and the threading contract.
//
// The hand-authored shaders/synth3d.hlsl is compiled once per entry point by FXC
// during the CMake build and embedded as RCDATA in the PYD.
//
// Gated on SYLC_NATIVE_RENDERER like native_renderer.cpp: it is only added to the
// build inside the Windows-only BUILD_NATIVE_RENDERER block.
#ifdef SYLC_NATIVE_RENDERER

#include "shader_resource_ids.h"
#include "shader_resources.h"
#include "synth3d.h"
#include "synth3d_pair.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>   // _dupenv_s / free for the SYLC_SYNTH3D_FLUSH probe
#include <cstring>

using Microsoft::WRL::ComPtr;

namespace {

// cbuffer b0 (SynthCB in the HLSL) — 112 bytes (7 x 16). Layout must match the
// cbuffer declaration in shaders/synth3d.hlsl.
struct SynthCB {
    float max_disp;        // c0.x  disparity budget, fraction of image WIDTH
    float convergence;     // c0.y  nearness at zero parallax
    float plane_scale;     // c0.z  same semantics as the display shader
    float inv_w;           // c0.w  1 / LUMA plane width (both passes)
    int   yuv_matrix_sel;  // c1.x
    int   transfer_sel;    // c1.y
    int   diagnostics;     // c1.z
    float edge_strength;   // c1.w: luma guidance sensitivity
    float depth_texel[2];  // c2.xy: 1 / inference width,height
    float matte_texel[2];  // c2.zw: 1 / optional alpha-matte width,height
    float crop_top;        // c3.x
    float crop_bottom;     // c3.y
    float inv_h;           // c3.z: 1 / LUMA plane height
    int   matte_mode;      // c3.w: 0=off, 1=guard, 2=alpha-aware contour
    int   temporal_fill;   // c4.x: round 5a background plate on/off
    float plate_ceiling;   // c4.y: nearness ceiling for plate refresh
    float far_snap_on;     // c4.z: v4 sub-texel background reclaim (1=on)
    float guided_snap_on;  // c4.w: primary full-resolution layer snap (A/B)
    float comfort_soft_disp; // c5.x: untouched knee, fraction of image width
    float comfort_hard_disp; // c5.y: asymptotic envelope, image-width fraction
    int   comfort_enabled;   // c5.z
    float robust_grid_on;    // c5.w: max-of-medians nearness repair (A/B)
    int   lookahead_fill;    // c6.x: one-frame future evidence armed
    float lookahead_min_conf;// c6.y: confidence knee
    float lookahead_strength;// c6.z: maximum future-evidence blend
    float matte_geometry_policy; // c6.w: 2 = independent geometry + human
                                 // close-up coherence; 1 = independent only;
                                 // 0 = historical screen-plane crush (A/B)
    float safety_valve_local;    // c7.x: 1 = local safety valve
    float c7_reserved[3];
};
static_assert(sizeof(SynthCB) == 128, "SynthCB must be 128 bytes");

// ImageNet normalization — the SAME constants DepthEngine's input contract expects
// and that python_bindings.cpp's depth_infer_test applies (Task 2).
constexpr float kMean[3]   = {0.485f, 0.456f, 0.406f};
constexpr float kInvStd[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};

std::atomic<uint64_t> gSynthClientId{0};

// 2026-08-10 proof on piece, second ruling: coverage cannot scale disparity.
// Production keeps matte ownership/reconstruction but derives geometry solely
// from depth+safety. The new variable is authoritative; the former
// SYLC_SYNTH3D_MATTE_BG_ANCHOR name remains a compatibility alias so archived
// A/B commands still reproduce the rejected screen-plane budget crush.
bool matte_geometry_decoupled_requested() {
    static const bool requested = []() {
        char* env = nullptr;
        size_t len = 0;
        bool on = true;
        if (_dupenv_s(&env, &len,
                      "SYLC_SYNTH3D_MATTE_GEOMETRY_DECOUPLED") == 0 && env) {
            on = env[0] != '0';
            free(env);
            return on;
        }
        if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_MATTE_BG_ANCHOR") == 0 && env) {
            on = env[0] != '0';
            free(env);
        }
        return on;
    }();
    return requested;
}

// Process-isolated rollback for the human close-up coherence limiter.  It is
// deliberately separate from matte/geometry decoupling: disabling this
// limiter must not resurrect the rejected screen-plane disparity crush.
// Default production policy is ON; set
// SYLC_SYNTH3D_HUMAN_CLOSEUP_COHERENCE=0 before loading the PYD for a strict
// byte-for-byte input A/B against independent geometry without the limiter.
bool human_closeup_coherence_requested() {
    static const bool requested = []() {
        char* env = nullptr;
        size_t len = 0;
        bool on = true;
        if (_dupenv_s(&env, &len,
                      "SYLC_SYNTH3D_HUMAN_CLOSEUP_COHERENCE") == 0 && env) {
            on = env[0] != '0';
            free(env);
        }
        return on;
    }();
    return requested;
}

// 2026-08-10 — motion fringe (Oblivion 1080p 30:00): use-time straddle guard
// in validated_plate_trust().  Under depth-edge temporal lag the reveal band
// sits inside visible foreground and the remembered plate colour validates
// against a bracket that straddles two layers; the guard rejects that
// signature and falls back to the current-frame stretch donor.  Default ON;
// set SYLC_SYNTH3D_PLATE_STRADDLE_GUARD=0 before loading the PYD for the
// legacy range-only validation (temporal_fill cbuffer mode 1 instead of 2).
bool plate_straddle_guard_requested() {
    static const bool requested = []() {
        char* env = nullptr;
        size_t len = 0;
        bool on = true;
        if (_dupenv_s(&env, &len,
                      "SYLC_SYNTH3D_PLATE_STRADDLE_GUARD") == 0 && env) {
            on = env[0] != '0';
            free(env);
        }
        return on;
    }();
    return requested;
}

// Strict diagnostic A/B for the second half of the face-close-up defect.
// Default: G is distance to HUMAN SUPPORT. Setting
// SYLC_SYNTH3D_MATTE_LEGACY_DISTANCE=1 restores the historical field in which
// every fractional alpha texel seeded distance zero. This switch is not a
// production policy; it exists so a real-clip provenance capture can reproduce
// the old broad hair-contour crush without carrying a second binary.
bool matte_legacy_distance_requested() {
    static const bool requested = []() {
        char* env = nullptr;
        size_t len = 0;
        bool on = false;
        if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_MATTE_LEGACY_DISTANCE") == 0 && env) {
            on = env[0] == '1';
            free(env);
        }
        return on;
    }();
    return requested;
}

bool gpu_ownership_requested() {
    static const bool requested = []() {
        char* env = nullptr;
        size_t len = 0;
        bool on = true;
        if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_GPU_OWNERSHIP") == 0 && env) {
            on = env[0] != '0';
            free(env);
        }
        return on;
    }();
    return requested;
}

// Plan 2026-12-06, chantier 1.1: the depth model's input no longer follows
// the display. Default ON; set SYLC_SYNTH3D_PREP_CANONICAL=0 before loading
// the PYD to restore the display-dependent PQ preparation exactly.
bool prep_canonical_requested() {
    static const bool requested = []() {
        char* env = nullptr;
        size_t len = 0;
        bool on = true;
        if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_PREP_CANONICAL") == 0 && env) {
            on = env[0] != '0';
            free(env);
        }
        return on;
    }();
    return requested;
}

// Plan 2026-12-06, contour layers: chosen by the host through
// set_contour_layers() (the player turns them on; SYLC_SYNTH3D_CONTOUR_LAYERS=0
// there keeps the single-picture warp). Off at this level.

// The two layers of a step share a soft edge's mix (default): the far layer
// is freed from the near colour, the soft tail beyond the step stays in the
// matte. SYLC_SYNTH3D_LAYERS_BACKGROUND=0 keeps the first port's layers.
bool layers_background_requested() {
    static const bool requested = []() {
        char* env = nullptr;
        size_t len = 0;
        bool on = true;
        if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_LAYERS_BACKGROUND") == 0 &&
            env) {
            on = env[0] != '0';
            free(env);
        }
        return on;
    }();
    return requested;
}

// Mirrors cbuffer LayersCB in synth3d_layers.hlsl.
struct LayersCB {
    float   low_size[2];
    float   low_texel[2];
    int32_t guide_r, step_r1, step_r3, zone_r;
    int32_t ref_r;
    float   zone_radius, min_height, min_sharp;
    float   guide_eps;
    float   far_free;
    float   transport_steps, volume_gain;
    float   floating_window, fast_layers, pad[2];
};
static_assert(sizeof(LayersCB) == 80, "LayersCB layout");

enum LayerShader {
    kLayBase, kLayGuide, kLayAlign, kLaySpanH, kLaySpanV, kLayNearH,
    kLayNearV, kLayExtH, kLayExtV, kLayRefH, kLayRefV, kLayLuma, kLayChroma
};
enum LayerTexture {
    kLtBase, kLtGuide, kLtAlign, kLtSpanH, kLtSpanV, kLtNearH, kLtStep,
    kLtExtH, kLtExt, kLtRefHNear, kLtRefHFar, kLtRefNear, kLtRefFar
};

void set_viewport(ID3D11DeviceContext* ctx, uint32_t w, uint32_t h) {
    D3D11_VIEWPORT vp = {};
    vp.Width    = static_cast<float>(w);
    vp.Height   = static_cast<float>(h);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    ctx->RSSetViewports(1, &vp);
}

}  // namespace

Synth3D::Synth3D()
    : client_id_(gSynthClientId.fetch_add(1, std::memory_order_relaxed) + 1) {}

int Synth3D::prep_transfer_for(int display_transfer_sel, bool canonical) {
    // The renderer's selector says what the SOURCE is only through the display
    // it targets: 1 = PQ to an HDR display, 2 = PQ to an SDR display. Both are
    // the same PQ picture. 3 / 4 = HLG to an HDR / SDR display (HDR export
    // lot 1): the prep has no HLG path and reads 3 as canonical PQ, so an HLG
    // picture reaches it untouched (0), as before HLG had display selectors.
    if (display_transfer_sel == 1 || display_transfer_sel == 2)
        return canonical ? kPrepTransferPqCanonical : display_transfer_sel;
    if (display_transfer_sel == 3 || display_transfer_sel == 4)
        return 0;
    return display_transfer_sel;
}

bool Synth3D::prep_canonical_enabled() { return prep_canonical_requested(); }

Synth3D::~Synth3D() { stop(); }

// ---------------------------------------------------------------------------
// Resource creation (renderer thread, under NativeRenderer::Impl::mtx)
// ---------------------------------------------------------------------------
bool Synth3D::ensure_pipeline(std::string& err) {
    if (vs_) return true;
    if (!device_) { err = "synth3d: no device"; return false; }

    auto make_ps = [&](int resource_id, const char* entry,
                       ComPtr<ID3D11PixelShader>& out) -> bool {
        sylc::ShaderBytecode bytecode;
        if (!sylc::load_shader_bytecode(resource_id, bytecode, err)) return false;
        if (FAILED(device_->CreatePixelShader(bytecode.data, bytecode.size,
                                              nullptr, &out))) {
            err = std::string("CreatePixelShader(") + entry + ") failed";
            return false;
        }
        return true;
    };
    auto make_cs = [&](int resource_id, const char* entry,
                       ComPtr<ID3D11ComputeShader>& out) -> bool {
        sylc::ShaderBytecode bytecode;
        if (!sylc::load_shader_bytecode(resource_id, bytecode, err)) return false;
        if (FAILED(device_->CreateComputeShader(bytecode.data, bytecode.size,
                                                nullptr, &out))) {
            err = std::string("CreateComputeShader(") + entry + ") failed";
            return false;
        }
        return true;
    };

    sylc::ShaderBytecode vsBytecode;
    if (!sylc::load_shader_bytecode(
            IDR_SYLC_SYNTH3D_VS_FULL, vsBytecode, err)) return false;
    if (FAILED(device_->CreateVertexShader(vsBytecode.data, vsBytecode.size,
                                           nullptr, &vs_))) {
        err = "CreateVertexShader(VS_Full) failed"; return false;
    }
    if (!make_ps(IDR_SYLC_SYNTH3D_PS_DEPTH_PREP,
                 "PS_DepthPrep", psPrep_)) { vs_.Reset(); return false; }
    if (!make_ps(IDR_SYLC_SYNTH3D_PS_WARP_LUMA,
                 "PS_WarpLuma", psWarpLuma_)) { vs_.Reset(); return false; }
    if (!make_ps(IDR_SYLC_SYNTH3D_PS_WARP_CHROMA,
                 "PS_WarpChroma", psWarpChroma_)) { vs_.Reset(); return false; }
    if (!make_ps(IDR_SYLC_SYNTH3D_PS_DEPTH_VIEW_LUMA,
                 "PS_DepthViewLuma", psViewLuma_)) { vs_.Reset(); return false; }
    if (!make_ps(IDR_SYLC_SYNTH3D_PS_DEPTH_VIEW_CHROMA,
                 "PS_DepthViewChroma", psViewChroma_)) { vs_.Reset(); return false; }
    if (!make_ps(IDR_SYLC_SYNTH3D_PS_PLATE_ACCUM,
                  "PS_PlateAccum", psPlateAccum_)) { vs_.Reset(); return false; }
    if (gpu_ownership_requested()) {
        const bool compute_ok =
            make_cs(IDR_SYLC_SYNTH3D_CS_OWNER_UNCERTAINTY,
                    "CS_OwnerUncertainty", csOwnerUncertainty_) &&
            make_cs(IDR_SYLC_SYNTH3D_CS_OWNER_DILATE,
                    "CS_OwnerDilate", csOwnerDilate_) &&
            make_cs(IDR_SYLC_SYNTH3D_CS_OWNER_LOCAL,
                    "CS_OwnerLocal", csOwnerLocal_) &&
            make_cs(IDR_SYLC_SYNTH3D_CS_OWNER_PROPAGATE,
                    "CS_OwnerPropagate", csOwnerPropagate_) &&
            make_cs(IDR_SYLC_SYNTH3D_CS_OWNER_COMPOSE,
                    "CS_OwnerCompose", csOwnerCompose_) &&
            make_cs(IDR_SYLC_SYNTH3D_CS_OWNER_SAFETY_TEMPORAL,
                    "CS_OwnerSafetyTemporal", csOwnerSafetyTemporal_);
        if (!compute_ok) {
            // Optional optimization: keep the renderer alive and let the
            // service publish its historical CPU-composed map.
            csOwnerCompose_.Reset(); csOwnerPropagate_.Reset();
            csOwnerLocal_.Reset(); csOwnerDilate_.Reset();
            csOwnerUncertainty_.Reset();
            csOwnerSafetyTemporal_.Reset();
            err.clear();
        }
    }

    // LINEAR + CLAMP: the prep pass downscales to the inference grid and the warp resamples at
    // fractional offsets, so bilinear is wanted in both (unlike the lossless packer).
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter   = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MinLOD   = 0.0f;
    sd.MaxLOD   = D3D11_FLOAT32_MAX;
    if (FAILED(device_->CreateSamplerState(&sd, &sampler_))) {
        err = "synth3d: CreateSamplerState failed"; vs_.Reset(); return false;
    }

    D3D11_RASTERIZER_DESC rs = {};
    rs.FillMode        = D3D11_FILL_SOLID;
    rs.CullMode        = D3D11_CULL_NONE;   // fullscreen triangle, any winding
    rs.DepthClipEnable = TRUE;
    if (FAILED(device_->CreateRasterizerState(&rs, &raster_))) {
        err = "synth3d: CreateRasterizerState failed"; vs_.Reset(); return false;
    }

    D3D11_BUFFER_DESC cbd = {};
    cbd.ByteWidth = sizeof(SynthCB);
    cbd.Usage     = D3D11_USAGE_DEFAULT;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (FAILED(device_->CreateBuffer(&cbd, nullptr, &cb_))) {
        err = "synth3d: CreateBuffer(SynthCB) failed"; vs_.Reset(); return false;
    }
    if (csOwnerCompose_) {
        D3D11_BUFFER_DESC owner_cbd = {};
        owner_cbd.ByteWidth = 16;
        owner_cbd.Usage = D3D11_USAGE_DEFAULT;
        owner_cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(device_->CreateBuffer(&owner_cbd, nullptr, &ownerCb_))) {
            // Same optional fallback as shader creation.
            csOwnerCompose_.Reset(); csOwnerPropagate_.Reset();
            csOwnerLocal_.Reset(); csOwnerDilate_.Reset();
            csOwnerUncertainty_.Reset();
            csOwnerSafetyTemporal_.Reset();
            err.clear();
        }
    }
    prewarm_optional_shaders();
    return true;
}

// Start-up (2D->3D reactivity, lot 4).  PS_WarpProvenance and the Stereo Lab's
// four shaders used to be created on the first frame that had a depth map and
// drawn in that same frame.  The driver compiles a shader on its own thread
// from the moment the object exists and holds the first draw that uses it until
// it is done: measured on the 3D output and on the preview alike, that first
// frame took 2.6 to 3.1 s (2.96 to 3.12 s of it in the provenance draw), with
// the picture frozen on both, about five seconds after the conversion was
// switched on.  The shaders created here with the others had those five
// seconds -- the depth engine was loading -- and cost nothing at first use.
// Best effort: both are still created, and their failure handled, where they
// always were.
void Synth3D::prewarm_optional_shaders() {
    std::string ignored;
    if (!ensure_provenance_shader(ignored)) psProvenance_.Reset();
    if (!stereo_lab_) stereo_lab_ = std::make_unique<StereoLab>();
    stereo_lab_->prepare_pipeline(device_.Get());
}

bool Synth3D::prewarm(ID3D11Device* dev, std::string& err) {
    err.clear();
    if (!dev) { err = "synth3d prewarm: null device"; return false; }
    if (device_ && device_.Get() != dev) {
        // start() owns a live session's move to another device.
        if (params_.enabled) return true;
        release_gpu();
    }
    device_ = dev;
    return ensure_pipeline(err);
}

bool Synth3D::ensure_provenance_shader(std::string& err) {
    if (psProvenance_) return true;
    if (!device_) {
        err = "synth3d: no device for provenance sidecar";
        return false;
    }
    sylc::ShaderBytecode bytecode;
    if (!sylc::load_shader_bytecode(
            IDR_SYLC_SYNTH3D_PS_PROVENANCE, bytecode, err)) {
        return false;
    }
    if (FAILED(device_->CreatePixelShader(
            bytecode.data, bytecode.size, nullptr, &psProvenance_))) {
        err = "CreatePixelShader(PS_WarpProvenance) failed";
        return false;
    }
    return true;
}

bool Synth3D::ensure_prep(std::string& err) {
    if (prepTex_) return true;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width            = static_cast<UINT>(grid_width_);
    td.Height           = static_cast<UINT>(grid_height_);
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = DXGI_FORMAT_R32G32B32A32_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_DEFAULT;
    td.BindFlags        = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, &prepTex_))) {
        err = "synth3d: CreateTexture2D(prep) failed"; return false;
    }
    if (FAILED(device_->CreateRenderTargetView(prepTex_.Get(), nullptr, &prepRtv_))) {
        err = "synth3d: CreateRenderTargetView(prep) failed"; prepTex_.Reset(); return false;
    }

    // Staging ring: the prep target is CopyResource'd here, then mapped with
    // DO_NOT_WAIT one frame (or more) later, so the presenter thread never waits
    // on the GPU. kRing slots bound how stale a drained frame can be.
    D3D11_TEXTURE2D_DESC sd = td;
    sd.Usage          = D3D11_USAGE_STAGING;
    sd.BindFlags      = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    for (int i = 0; i < kRing; ++i) {
        if (FAILED(device_->CreateTexture2D(&sd, nullptr, &stag_[i]))) {
            err = "synth3d: CreateTexture2D(staging) failed";
            for (int k = 0; k < kRing; ++k) stag_[k].Reset();
            prepRtv_.Reset(); prepTex_.Reset();
            return false;
        }
        stag_seq_[i] = 0;
        stag_capture_time_[i] = {};
        stag_video_time_ms_[i] = -1.0;
    }
    stag_write_ = 0;
    seq_ctr_    = 0;
    return true;
}

bool Synth3D::ensure_depth(std::string& err) {
    if (depthTex_) return true;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width            = static_cast<UINT>(grid_width_);
    td.Height           = static_cast<UINT>(grid_height_);
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = DXGI_FORMAT_R16G16_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_DEFAULT;
    const bool compute_available =
        csOwnerCompose_ && csOwnerSafetyTemporal_ && ownerCb_;
    td.BindFlags        = D3D11_BIND_SHADER_RESOURCE |
                          (compute_available ? D3D11_BIND_UNORDERED_ACCESS : 0);
    if (FAILED(device_->CreateTexture2D(&td, nullptr, &depthTex_))) {
        err = "synth3d: CreateTexture2D(depth) failed"; return false;
    }
    if (FAILED(device_->CreateShaderResourceView(depthTex_.Get(), nullptr, &depthSrv_))) {
        err = "synth3d: CreateShaderResourceView(depth) failed";
        release_depth_stage(); return false;
    }
    if (compute_available) {
        if (FAILED(device_->CreateUnorderedAccessView(
                depthTex_.Get(), nullptr, &depthUav_))) {
            err = "synth3d: CreateUnorderedAccessView(depth) failed";
            release_depth_stage(); return false;
        }

    // Dynamic input planes are filled from the immutable worker publication.
    // Intermediate grids stay device-local and ping-pong through SRV/UAV views.
    D3D11_TEXTURE2D_DESC input_desc = td;
    input_desc.Format = DXGI_FORMAT_R16G16B16A16_UNORM;
    input_desc.Usage = D3D11_USAGE_DYNAMIC;
    input_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    input_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    auto make_input = [&](CP<ID3D11Texture2D>& tex,
                          CP<ID3D11ShaderResourceView>& srv,
                          const char* name) -> bool {
        if (FAILED(device_->CreateTexture2D(&input_desc, nullptr, &tex)) ||
            FAILED(device_->CreateShaderResourceView(tex.Get(), nullptr, &srv))) {
            err = std::string("synth3d: ownership input creation failed: ") + name;
            return false;
        }
        return true;
    };
    if (!make_input(ownerSurfaceTex_, ownerSurfaceSrv_, "surface") ||
        !make_input(ownerRgbTex_, ownerRgbSrv_, "rgb")) {
        release_depth_stage(); return false;
    }

    auto make_intermediate = [&](DXGI_FORMAT format,
                                 CP<ID3D11Texture2D>& tex,
                                 CP<ID3D11ShaderResourceView>& srv,
                                 CP<ID3D11UnorderedAccessView>& uav,
                                 const char* name) -> bool {
        D3D11_TEXTURE2D_DESC d = td;
        d.Format = format;
        if (FAILED(device_->CreateTexture2D(&d, nullptr, &tex)) ||
            FAILED(device_->CreateShaderResourceView(tex.Get(), nullptr, &srv)) ||
            FAILED(device_->CreateUnorderedAccessView(tex.Get(), nullptr, &uav))) {
            err = std::string("synth3d: ownership intermediate creation failed: ") + name;
            return false;
        }
        return true;
    };
    for (int i = 0; i < 2; ++i) {
        if (!make_intermediate(DXGI_FORMAT_R16_FLOAT,
                               ownerUncertaintyTex_[i], ownerUncertaintySrv_[i],
                               ownerUncertaintyUav_[i], "uncertainty") ||
            !make_intermediate(DXGI_FORMAT_R16G16B16A16_UNORM,
                               ownerStateTex_[i], ownerStateSrv_[i],
                               ownerStateUav_[i], "state")) {
            release_depth_stage(); return false;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!make_intermediate(DXGI_FORMAT_R32_FLOAT,
                               safetyHistoryTex_[i], safetyHistorySrv_[i],
                               safetyHistoryUav_[i], "safety history")) {
            release_depth_stage(); return false;
        }
    }
    safety_history_read_ = 0;
    safety_history_valid_ = false;
    }

    // Round 5a: transport (flow x/y + reliability from the published map) and
    // the two ping-pong plate targets. Same grid, filterable UNORM. Their
    // creation is unconditional (cheap) so a mid-session temporal_fill toggle
    // needs no resource churn; the passes themselves are gated on the flag.
    D3D11_TEXTURE2D_DESC tt = td;
    tt.Format = DXGI_FORMAT_R16G16B16A16_UNORM;
    tt.Usage = D3D11_USAGE_DYNAMIC;
    tt.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    tt.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateTexture2D(&tt, nullptr, &transportTex_))) {
        err = "synth3d: CreateTexture2D(transport) failed";
        release_depth_stage(); return false;
    }
    if (FAILED(device_->CreateShaderResourceView(
            transportTex_.Get(), nullptr, &transportSrv_))) {
        err = "synth3d: CreateShaderResourceView(transport) failed";
        release_depth_stage(); return false;
    }
    D3D11_TEXTURE2D_DESC pd = td;
    pd.Format         = DXGI_FORMAT_R16G16B16A16_UNORM;
    pd.Usage          = D3D11_USAGE_DEFAULT;
    pd.BindFlags      = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    pd.CPUAccessFlags = 0;
    for (int i = 0; i < 2; ++i) {
        if (FAILED(device_->CreateTexture2D(&pd, nullptr, &plateTex_[i])) ||
            FAILED(device_->CreateRenderTargetView(
                plateTex_[i].Get(), nullptr, &plateRtv_[i])) ||
            FAILED(device_->CreateShaderResourceView(
                plateTex_[i].Get(), nullptr, &plateSrv_[i]))) {
            err = "synth3d: plate texture creation failed";
            release_depth_stage(); return false;
        }
    }
    plate_read_ = 0;
    plate_valid_ = false;

    depth_valid_ = false;   // nothing uploaded yet: process() stays a 2D passthrough
    return true;
}

bool Synth3D::ensure_matte(std::string& err) {
    if (!matte_armed_) return true;
    if (matteTex_ && matte_texture_width_ == matte_width_ &&
        matte_texture_height_ == matte_height_) {
        return true;
    }

    matteSrv_.Reset();
    matteTex_.Reset();
    matte_texture_width_ = matte_texture_height_ = 0;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width            = matte_width_;
    td.Height           = matte_height_;
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_DYNAMIC;
    td.BindFlags        = D3D11_BIND_SHADER_RESOURCE;
    td.CPUAccessFlags   = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, &matteTex_))) {
        err = "synth3d: CreateTexture2D(human matte) failed";
        return false;
    }
    if (FAILED(device_->CreateShaderResourceView(
            matteTex_.Get(), nullptr, &matteSrv_))) {
        err = "synth3d: CreateShaderResourceView(human matte) failed";
        matteTex_.Reset();
        return false;
    }
    matte_texture_width_ = matte_width_;
    matte_texture_height_ = matte_height_;
    matte_dirty_ = true;
    return true;
}

bool Synth3D::ensure_layers(uint32_t low_w, uint32_t low_h, std::string& err) {
    if (!psLayers_[0]) {
        static const int ids[kLayerShaders] = {
            IDR_SYLC_LAYERS_PS_BASE, IDR_SYLC_LAYERS_PS_GUIDE,
            IDR_SYLC_LAYERS_PS_ALIGN, IDR_SYLC_LAYERS_PS_SPAN_H,
            IDR_SYLC_LAYERS_PS_SPAN_V, IDR_SYLC_LAYERS_PS_NEAR_H,
            IDR_SYLC_LAYERS_PS_NEAR_V, IDR_SYLC_LAYERS_PS_EXT_H,
            IDR_SYLC_LAYERS_PS_EXT_V, IDR_SYLC_LAYERS_PS_REF_H,
            IDR_SYLC_LAYERS_PS_REF_V, IDR_SYLC_LAYERS_PS_LUMA,
            IDR_SYLC_LAYERS_PS_CHROMA
        };
        ComPtr<ID3D11PixelShader> made[kLayerShaders];
        for (int i = 0; i < kLayerShaders; ++i) {
            sylc::ShaderBytecode bytecode;
            if (!sylc::load_shader_bytecode(ids[i], bytecode, err)) return false;
            if (FAILED(device_->CreatePixelShader(
                    bytecode.data, bytecode.size, nullptr, &made[i]))) {
                err = "synth3d: contour-layers shader creation failed";
                return false;
            }
        }
        for (int i = 0; i < kLayerShaders; ++i) psLayers_[i] = made[i];
    }
    if (!layersCb_) {
        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = sizeof(LayersCB);
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(device_->CreateBuffer(&bd, nullptr, &layersCb_))) {
            err = "synth3d: contour-layers constant buffer creation failed";
            return false;
        }
    }
    if (layTex_[0] && lay_w_ == low_w && lay_h_ == low_h) return true;
    for (int i = 0; i < kLayerTextures; ++i) {
        laySrv_[i].Reset(); layRtv_[i].Reset(); layTex_[i].Reset();
    }
    lay_w_ = lay_h_ = 0;
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = low_w;
    td.Height = low_h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    for (int i = 0; i < kLayerTextures; ++i) {
        if (FAILED(device_->CreateTexture2D(&td, nullptr, &layTex_[i])) ||
            FAILED(device_->CreateRenderTargetView(
                layTex_[i].Get(), nullptr, &layRtv_[i])) ||
            FAILED(device_->CreateShaderResourceView(
                layTex_[i].Get(), nullptr, &laySrv_[i]))) {
            for (int k = 0; k < kLayerTextures; ++k) {
                laySrv_[k].Reset(); layRtv_[k].Reset(); layTex_[k].Reset();
            }
            err = "synth3d: contour-layers texture creation failed";
            return false;
        }
    }
    lay_w_ = low_w;
    lay_h_ = low_h;
    return true;
}

// The low-resolution analysis of the contour-layers path. On success the
// five textures the final passes read are bound at t12..t16 and LayersCB at
// b1; the caller draws the two final passes and unbinds t12..t16.
bool Synth3D::run_layers(ID3D11DeviceContext* ctx, float max_disp,
                         uint32_t y_w, uint32_t y_h, std::string& err) {
    if (layers_failed_ || !depthSrv_ || grid_width_ <= 0) return false;
    const uint32_t k = (std::max)(1u, (y_w + 480u) / 960u);
    const uint32_t low_w = (std::max)(16u, (y_w + k - 1u) / k);
    const uint32_t low_h = (std::max)(8u, (y_h + k - 1u) / k);
    if (!ensure_layers(low_w, low_h, err)) {
        layers_failed_ = true;      // never retried: the legacy warp serves
        return false;
    }
    // The prototype's scales, in low-resolution texels: two depth-grid
    // texels for the alignment and the small step window, three times that
    // for the triple window, one eye's reach plus the transition for a
    // step's zone.
    const float grid_low = 2.0f * static_cast<float>(low_w) /
                           static_cast<float>(grid_width_);
    const float reach_px = std::ceil(
        0.5f * std::fabs(max_disp) * static_cast<float>(y_w));
    LayersCB lc = {};
    lc.low_size[0] = static_cast<float>(low_w);
    lc.low_size[1] = static_cast<float>(low_h);
    lc.low_texel[0] = 1.0f / lc.low_size[0];
    lc.low_texel[1] = 1.0f / lc.low_size[1];
    lc.guide_r = (std::max)(1, (std::min)(
        4, static_cast<int>(std::lround(grid_low - 0.5f))));
    lc.step_r1 = lc.guide_r;
    lc.step_r3 = (std::max)(lc.step_r1 + 1, (std::min)(
        12, static_cast<int>(std::lround(3.0f * grid_low - 0.5f))));
    lc.zone_radius = (std::min)(
        16.0f, (reach_px + 8.0f) / static_cast<float>(k));
    lc.zone_r = static_cast<int>(std::ceil(lc.zone_radius));
    lc.ref_r = (std::max)(3, (std::min)(12, static_cast<int>(std::ceil(
        (reach_px + 4.0f) / static_cast<float>(k))) + 1));
    lc.min_height = 0.06f;
    lc.min_sharp = 0.60f;
    lc.guide_eps = 4.0e-4f;
    lc.far_free = layers_background_requested() ? 1.0f : 0.0f;
    lc.transport_steps = transport_steps_;
    lc.volume_gain = volume_ && safety_valve_local_ && depthLowSrv_ ? 0.18f : 0.0f;
    lc.floating_window = floating_window_ ? 1.0f : 0.0f;
    lc.fast_layers = fast_layers_ ? 1.0f : 0.0f;
    ctx->UpdateSubresource(layersCb_.Get(), 0, nullptr, &lc, 0, 0);
    ID3D11Buffer* lcb = layersCb_.Get();
    ctx->PSSetConstantBuffers(1, 1, &lcb);

    ID3D11ShaderResourceView* const none[5] = {};
    auto pass = [&](int shader, int in0, int in1, int in2, int out0, int out1) {
        ctx->PSSetShaderResources(12, 5, none);
        ID3D11RenderTargetView* rtvs[2] = {
            layRtv_[out0].Get(), out1 >= 0 ? layRtv_[out1].Get() : nullptr
        };
        ctx->OMSetRenderTargets(out1 >= 0 ? 2 : 1, rtvs, nullptr);
        ID3D11ShaderResourceView* in[3] = {
            in0 >= 0 ? laySrv_[in0].Get() : nullptr,
            in1 >= 0 ? laySrv_[in1].Get() : nullptr,
            in2 >= 0 ? laySrv_[in2].Get() : nullptr
        };
        ctx->PSSetShaderResources(12, 3, in);
        set_viewport(ctx, low_w, low_h);
        ctx->PSSetShader(psLayers_[shader].Get(), nullptr, 0);
        ctx->Draw(3, 0);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
    };
    pass(kLayBase, -1, -1, -1, kLtBase, -1);
    pass(kLayGuide, kLtBase, -1, -1, kLtGuide, -1);
    pass(kLayAlign, kLtGuide, kLtBase, -1, kLtAlign, -1);
    pass(kLaySpanH, kLtAlign, -1, -1, kLtSpanH, -1);
    pass(kLaySpanV, kLtSpanH, kLtAlign, -1, kLtSpanV, -1);
    pass(kLayNearH, kLtSpanV, -1, -1, kLtNearH, -1);
    pass(kLayNearV, kLtNearH, kLtSpanV, -1, kLtStep, -1);
    pass(kLayExtH, kLtSpanV, kLtStep, -1, kLtExtH, -1);
    pass(kLayExtV, kLtExtH, kLtSpanV, -1, kLtExt, -1);
    pass(kLayRefH, kLtBase, kLtSpanV, kLtStep, kLtRefHNear, kLtRefHFar);
    pass(kLayRefV, kLtRefHNear, kLtRefHFar, -1, kLtRefNear, kLtRefFar);
    ID3D11ShaderResourceView* final_in[5] = {
        laySrv_[kLtAlign].Get(), laySrv_[kLtStep].Get(),
        laySrv_[kLtExt].Get(), laySrv_[kLtRefNear].Get(),
        laySrv_[kLtRefFar].Get()
    };
    ctx->PSSetShaderResources(12, 5, final_in);
    return true;
}

bool Synth3D::ensure_warp(uint32_t y_w, uint32_t y_h, uint32_t c_w, uint32_t c_h,
                          DXGI_FORMAT fmt, std::string& err) {
    if (warpTex_[0] && provenanceTex_[0] &&
        y_w_ == y_w && y_h_ == y_h && c_w_ == c_w && c_h_ == c_h &&
        plane_fmt_ == fmt) {
        return true;
    }
    lab_resources_prepared_ = false;   // sized like the warp outputs
    for (int i = 0; i < kNumOut; ++i) {
        warpSrv_[i].Reset(); warpRtv_[i].Reset(); warpTex_[i].Reset();
        out_srv_[i] = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        provenanceSrv_[i].Reset();
        provenanceRtv_[i].Reset();
        provenanceTex_[i].Reset();
    }
    outputs_valid_ = false;
    readTex_.Reset(); read_w_ = read_h_ = 0; read_fmt_ = DXGI_FORMAT_UNKNOWN;

    // Slots 0/3 are the luma planes (full size), 1/2/4/5 the chroma planes.
    for (int i = 0; i < kNumOut; ++i) {
        const bool isLuma = (i == 0 || i == 3);
        D3D11_TEXTURE2D_DESC td = {};
        td.Width            = isLuma ? y_w : c_w;
        td.Height           = isLuma ? y_h : c_h;
        td.MipLevels        = 1;
        td.ArraySize        = 1;
        td.Format           = fmt;
        td.SampleDesc.Count = 1;
        td.Usage            = D3D11_USAGE_DEFAULT;   // the plane textures are DYNAMIC and
        td.BindFlags        = D3D11_BIND_RENDER_TARGET |   // therefore NOT RTV-capable;
                              D3D11_BIND_SHADER_RESOURCE;  // these are dedicated outputs.
        if (FAILED(device_->CreateTexture2D(&td, nullptr, &warpTex_[i])) ||
            FAILED(device_->CreateRenderTargetView(warpTex_[i].Get(), nullptr, &warpRtv_[i])) ||
            FAILED(device_->CreateShaderResourceView(warpTex_[i].Get(), nullptr, &warpSrv_[i]))) {
            err = "synth3d: warp output texture/view creation failed";
            for (int k = 0; k < kNumOut; ++k) {
                warpSrv_[k].Reset(); warpRtv_[k].Reset(); warpTex_[k].Reset();
                out_srv_[k] = nullptr;
            }
            return false;
        }
        out_srv_[i] = warpSrv_[i].Get();
    }

    // The full-resolution luma pass is the sole visibility solver.  Persist
    // its compact decision in two integer maps so 4:2:0 chroma cannot choose
    // a different layer merely because it runs on a half-resolution lattice.
    D3D11_TEXTURE2D_DESC provenance_desc = {};
    provenance_desc.Width = y_w;
    provenance_desc.Height = y_h;
    provenance_desc.MipLevels = 1;
    provenance_desc.ArraySize = 1;
    provenance_desc.Format = DXGI_FORMAT_R32_UINT;
    provenance_desc.SampleDesc.Count = 1;
    provenance_desc.Usage = D3D11_USAGE_DEFAULT;
    provenance_desc.BindFlags = D3D11_BIND_RENDER_TARGET |
                                D3D11_BIND_SHADER_RESOURCE;
    for (int i = 0; i < 2; ++i) {
        if (FAILED(device_->CreateTexture2D(
                &provenance_desc, nullptr, &provenanceTex_[i])) ||
            FAILED(device_->CreateRenderTargetView(
                provenanceTex_[i].Get(), nullptr, &provenanceRtv_[i])) ||
            FAILED(device_->CreateShaderResourceView(
                provenanceTex_[i].Get(), nullptr, &provenanceSrv_[i]))) {
            err = "synth3d: provenance texture/view creation failed";
            for (int k = 0; k < kNumOut; ++k) {
                warpSrv_[k].Reset(); warpRtv_[k].Reset(); warpTex_[k].Reset();
                out_srv_[k] = nullptr;
            }
            for (int k = 0; k < 2; ++k) {
                provenanceSrv_[k].Reset();
                provenanceRtv_[k].Reset();
                provenanceTex_[k].Reset();
            }
            return false;
        }
    }
    const bool changed_geometry = y_w_ && (y_w_ != y_w || y_h_ != y_h ||
        c_w_ != c_w || c_h_ != c_h || plane_fmt_ != fmt);
    y_w_ = y_w; y_h_ = y_h; c_w_ = c_w; c_h_ = c_h; plane_fmt_ = fmt;
    // A geometry/format change means a new source: re-prime the shared temporal
    // filter on the next inference, exactly like a seek. Tagged apart from a
    // real seek: the service is SHARED, so one window re-creating its warp
    // targets resets the map for both, which on screen looks exactly like a
    // freeze rather than like a re-prime.
    if (depth_service_ && changed_geometry)
        depth_service_->notify_seek(SharedDepthService::kResetGeometry);
    return true;
}

void Synth3D::release_depth_stage() {
    // Exactly what ensure_depth() allocates, in one place. Its failure paths
    // must unwind through here: the "already built" fast path tests depthTex_
    // alone, so a partial build left behind by one transient creation failure
    // (VRAM pressure, device hiccup during a preset switch) would answer
    // "built" forever and turn that hiccup into a permanent 2D fallback --
    // upload_depth()/run_gpu_ownership() failing every frame on the missing
    // piece with no path that ever recreates it.
    depthUav_.Reset(); depthSrv_.Reset(); depthTex_.Reset();
    depthLowSrv_.Reset(); depthLowTex_.Reset();
    depth_low_w_ = depth_low_h_ = 0;
    ownerSurfaceSrv_.Reset(); ownerSurfaceTex_.Reset();
    ownerRgbSrv_.Reset(); ownerRgbTex_.Reset();
    for (int i = 0; i < 2; ++i) {
        ownerUncertaintyUav_[i].Reset();
        ownerUncertaintySrv_[i].Reset();
        ownerUncertaintyTex_[i].Reset();
        ownerStateUav_[i].Reset();
        ownerStateSrv_[i].Reset();
        ownerStateTex_[i].Reset();
        safetyHistoryUav_[i].Reset();
        safetyHistorySrv_[i].Reset();
        safetyHistoryTex_[i].Reset();
    }
    safety_history_read_ = 0;
    safety_history_valid_ = false;
    transportSrv_.Reset(); transportTex_.Reset();
    for (int i = 0; i < 2; ++i) {
        plateSrv_[i].Reset();
        plateRtv_[i].Reset();
        plateTex_[i].Reset();
    }
    plateReadTex_.Reset();
    plate_read_ = 0;
    plate_valid_ = false;
    plate_cut_seen_ms_ = -1.0;
    depth_valid_ = false;
}

void Synth3D::release_depth_grid() {
    // Everything sized from the inference grid. Dropped when the attached service changes
    // grid so ensure_prep/ensure_depth rebuild at the new resolution instead
    // of returning the previous preset's textures on their "already exists"
    // fast path. The warp outputs follow the SOURCE geometry, not the grid,
    // and are deliberately left alone.
    for (int i = 0; i < kRing; ++i) {
        stag_[i].Reset();
        stag_seq_[i] = 0;
        stag_capture_time_[i] = {};
        stag_video_time_ms_[i] = -1.0;
    }
    release_depth_stage();
    prepRtv_.Reset(); prepTex_.Reset();
    stag_write_  = 0;
    seq_ctr_     = 0;
    depth_dirty_ = test_armed_;
}

void Synth3D::release_gpu() {
    lab_outputs_valid_ = false;
    shared_lab_status_.clear();
    lab_resources_prepared_ = false;
    if (stereo_lab_) stereo_lab_->release();
    for (int i = 0; i < kNumOut; ++i) {
        warpSrv_[i].Reset(); warpRtv_[i].Reset(); warpTex_[i].Reset();
        out_srv_[i] = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        provenanceSrv_[i].Reset();
        provenanceRtv_[i].Reset();
        provenanceTex_[i].Reset();
    }
    release_depth_grid();
    matteSrv_.Reset(); matteTex_.Reset();
    matte_texture_width_ = matte_texture_height_ = 0;
    matte_dirty_ = matte_armed_;
    for (int i = 0; i < 3; ++i) {
        lookaheadSrv_[i].Reset();
        lookaheadTex_[i].Reset();
        lookaheadWidth_[i] = lookaheadHeight_[i] = 0;
    }
    lookaheadFlowSrv_.Reset(); lookaheadFlowTex_.Reset();
    lookaheadFlowWidth_ = lookaheadFlowHeight_ = 0;
    lookaheadFlowScratch_.clear();
    lookaheadPlaneFmt_ = DXGI_FORMAT_UNKNOWN;
    clear_lookahead();
    readTex_.Reset(); read_w_ = read_h_ = 0; read_fmt_ = DXGI_FORMAT_UNKNOWN;
    ownerCb_.Reset(); cb_.Reset(); raster_.Reset(); sampler_.Reset();
    csOwnerSafetyTemporal_.Reset();
    csOwnerCompose_.Reset(); csOwnerPropagate_.Reset(); csOwnerLocal_.Reset();
    csOwnerDilate_.Reset(); csOwnerUncertainty_.Reset();
    for (int i = 0; i < kLayerTextures; ++i) {
        laySrv_[i].Reset(); layRtv_[i].Reset(); layTex_[i].Reset();
    }
    for (int i = 0; i < kLayerShaders; ++i) psLayers_[i].Reset();
    layersCb_.Reset();
    lay_w_ = lay_h_ = 0;
    layers_active_ = false;
    layers_failed_ = false;
    psProvenance_.Reset();
    psViewChroma_.Reset(); psViewLuma_.Reset();
    psWarpChroma_.Reset(); psWarpLuma_.Reset(); psPrep_.Reset();
    vs_.Reset();
    y_w_ = y_h_ = c_w_ = c_h_ = 0;
    plane_fmt_ = DXGI_FORMAT_UNKNOWN;
    outputs_valid_ = false;
}

// ---------------------------------------------------------------------------
// Readback ring (never blocks the presenter thread)
// ---------------------------------------------------------------------------
void Synth3D::push_readback(
        ID3D11DeviceContext* ctx, double video_time_ms) {
    const int w = stag_write_;
    if (!stag_[w]) return;
    // Overwriting a slot that was never drained simply DROPS that older request —
    // which is what bounds staleness to kRing frames.
    // Timestamp the exact source observation represented by this GPU copy.
    // The worker may not dequeue it until a previous inference has finished;
    // retaining this instant is what separates video time from compute time.
    stag_capture_time_[w] = std::chrono::steady_clock::now();
    stag_video_time_ms_[w] =
        std::isfinite(video_time_ms) && video_time_ms >= 0.0
            ? video_time_ms : -1.0;
    stag_prep_transfer_[w] = prep_transfer_;
    stag_aspect_[w] = prep_aspect_;
    ctx->CopyResource(stag_[w].Get(), prepTex_.Get());
    stag_seq_[w] = ++seq_ctr_;
    stag_write_  = (w + 1) % kRing;

    // Submit the copy NOW. Without this the driver batches it, and a frame
    // carrying little GPU work never accumulates enough to flush on its own:
    // the copy was still unmappable a WHOLE frame later, drain_readback found
    // nothing, no submission happened at all, and the worker lost 41.7 ms.
    // Measured 1080p H.264 (edge264, light frames) vs the same film in 4K HEVC
    // (avcodec, heavy frames -- which flushed implicitly and never missed):
    //   without: 436/1991 granted taps stalled (22%), cycle 50 ms, 19.5 fps
    //   with:      1/1897 (priming only),          cycle 41.7 ms, 24.0 fps
    // The cost is the lost batching: present p50 +0.2 ms against a 41.7 ms
    // budget. 4K is unaffected (it was already source-capped).
    // SYLC_SYNTH3D_FLUSH=0 restores the batched behaviour.
    static const bool force_flush = []() {
        char* env = nullptr;   // house idiom (MSVC-safe, cf. SYLC_FLOW_THREADS)
        size_t len = 0;
        bool on = true;
        if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_FLUSH") == 0 && env) {
            on = env[0] != '0';   // SYLC_SYNTH3D_FLUSH=0 = rollback
            free(env);
        }
        return on;
    }();
    if (force_flush) ctx->Flush();
}

void Synth3D::drain_readback(ID3D11DeviceContext* ctx) {
    if (!depth_service_) return;

    // Prefer the newest ready observation to bound ordinary motion lag.
    // The first picture of the newest announced shot takes priority below.
    int order[kRing];
    int n = 0;
    for (int i = 0; i < kRing; ++i)
        if (stag_seq_[i] != 0) order[n++] = i;
    if (n == 0) { depth_service_->note_drain_miss(true); return; }
    for (int i = 1; i < n; ++i) {                 // insertion sort by seq DESC (n <= 3)
        const int k = order[i];
        int j = i - 1;
        while (j >= 0 && stag_seq_[order[j]] < stag_seq_[k]) { order[j + 1] = order[j]; --j; }
        order[j + 1] = k;
    }

    if (!params_.offline && n > 1) {
        const double cut = depth_service_->latest_presented_cut(
            stag_video_time_ms_[order[0]]);
        if (cut >= 0.) {
            for (int i = 0; i < n; ++i) {
                const double pts = stag_video_time_ms_[order[i]];
                if (pts >= 0. && std::abs(pts - cut) <= SharedDepthService::kPtsJitterMs) {
                    // T0 and T0+1 can both become mappable in one pass.
                    // Try T0 first without waiting, keep newer slots queued.
                    std::rotate(order, order + i, order + i + 1);
                    break;
                }
            }
        }
    }

    D3D11_MAPPED_SUBRESOURCE m = {};
    int best = -1;
    for (int i = 0; i < n; ++i) {
        const HRESULT hr = ctx->Map(stag_[order[i]].Get(), 0, D3D11_MAP_READ,
                                    params_.offline ? 0u : D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
        if (SUCCEEDED(hr)) { best = order[i]; break; }
        if (hr != DXGI_ERROR_WAS_STILL_DRAWING) {
            stag_seq_[order[i]] = 0;  // broken: drop
            stag_capture_time_[order[i]] = {};
            stag_video_time_ms_[order[i]] = -1.0;
        }
    }
    if (best < 0) {
        // Nothing has landed yet; retry next frame. NEVER blocks -- but this
        // frame produced NO submission, so the worker keeps waiting.
        depth_service_->note_drain_miss(false);
        return;
    }

    // RGBA32F -> CHW float32, ImageNet-normalized. Written into a renderer-owned
    // scratch buffer so the mailbox mutex is held only for an O(1) vector swap.
    const size_t plane = static_cast<size_t>(grid_width_) * grid_height_;
    if (in_scratch_.size() != 3 * plane) in_scratch_.assign(3 * plane, 0.0f);
    if (aspect_luma_scratch_.size() != plane)
        aspect_luma_scratch_.assign(plane, 0.0f);
    float* dst = in_scratch_.data();
    float* aspect_dst = aspect_luma_scratch_.data();
    const auto* base = static_cast<const uint8_t*>(m.pData);
    for (int row = 0; row < grid_height_; ++row) {
        const float* s = reinterpret_cast<const float*>(base + static_cast<size_t>(row) * m.RowPitch);
        float* d = dst + static_cast<size_t>(row) * grid_width_;
        for (int x = 0; x < grid_width_; ++x) {
            d[x]               = (s[x * 4 + 0] - kMean[0]) * kInvStd[0];
            d[plane + x]       = (s[x * 4 + 1] - kMean[1]) * kInvStd[1];
            d[2 * plane + x]   = (s[x * 4 + 2] - kMean[2]) * kInvStd[2];
            aspect_dst[static_cast<size_t>(row) * grid_width_ + x] =
                s[x * 4 + 3];
        }
    }
    ctx->Unmap(stag_[best].Get(), 0);
    // Retire this slot AND every older one: they can only be staler than what we took.
    const uint64_t used = stag_seq_[best];
    const auto capture_time = stag_capture_time_[best];
    const double video_time_ms = stag_video_time_ms_[best];
    const int prep_transfer = stag_prep_transfer_[best];
    for (int i = 0; i < kRing; ++i) {
        if (stag_seq_[i] <= used) {
            stag_seq_[i] = 0;
            stag_capture_time_[i] = {};
            stag_video_time_ms_[i] = -1.0;
        }
    }

    // submit() swaps the vector and its source timestamp into the single shared
    // mailbox. If leadership moved while this GPU copy was in flight, the stale
    // result is discarded. The service reports the preparation of what it
    // accepted: only the leader's input reaches the model (plan 2026-12-06).
    if (depth_service_->submit(
            client_id_, in_scratch_, aspect_luma_scratch_,
            video_time_ms, capture_time,
            static_cast<int>(y_w_), static_cast<int>(y_h_), input_epoch_, stag_aspect_[best]))
        depth_service_->note_prep_transfer(prep_transfer);
}

bool Synth3D::run_gpu_ownership(
        ID3D11DeviceContext* ctx,
        const SharedDepthService::GeometryFrame& frame,
        std::string& err) {
    const size_t n = static_cast<size_t>(grid_width_) * grid_height_;
    if (frame.surface_rgba16.size() != 4 * n ||
        frame.rgb_rgba16.size() != 4 * n || !ownerSurfaceTex_ ||
        !ownerRgbTex_ || !depthUav_ || !ownerCb_ || !transportSrv_ ||
        !csOwnerSafetyTemporal_ || !safetyHistoryUav_[0] ||
        !safetyHistoryUav_[1]) {
        err = "synth3d: incomplete GPU ownership publication/resources";
        return false;
    }
    auto upload_rgba16 = [&](ID3D11Texture2D* texture,
                             const std::vector<uint16_t>& values,
                             const char* name) -> bool {
        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (FAILED(ctx->Map(texture, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            err = std::string("synth3d: Map(") + name + ") failed";
            return false;
        }
        auto* dst = static_cast<uint8_t*>(mapped.pData);
        const size_t row_bytes = 8 * static_cast<size_t>(grid_width_);
        for (int row = 0; row < grid_height_; ++row) {
            std::memcpy(dst + static_cast<size_t>(row) * mapped.RowPitch,
                        values.data() + 4 * static_cast<size_t>(row) * grid_width_,
                        row_bytes);
        }
        ctx->Unmap(texture, 0);
        return true;
    };
    if (!upload_rgba16(ownerSurfaceTex_.Get(), frame.surface_rgba16, "owner surface") ||
        !upload_rgba16(ownerRgbTex_.Get(), frame.rgb_rgba16, "owner rgb")) {
        return false;
    }

    struct OwnerConstants {
        uint32_t width;
        uint32_t height;
        float safety_rise;
        uint32_t safety_reset;
    };
    constexpr float kSafetyReferenceDtMs = 1000.0f * 1001.0f / 24000.0f;
    float source_dt_ms = frame.source_dt_ms;
    if (!(source_dt_ms > 0.0f) || !std::isfinite(source_dt_ms))
        source_dt_ms = kSafetyReferenceDtMs;
    const float safety_scale = (std::max)(
        0.10f, (std::min)(12.0f, source_dt_ms / kSafetyReferenceDtMs));
    const OwnerConstants owner_cb = {
        static_cast<uint32_t>(grid_width_),
        static_cast<uint32_t>(grid_height_),
        0.012f * safety_scale,
        (frame.temporal_reset || !safety_history_valid_) ? 1u : 0u};
    ctx->UpdateSubresource(ownerCb_.Get(), 0, nullptr, &owner_cb, 0, 0);
    ID3D11Buffer* owner_cb_ptr = ownerCb_.Get();
    ctx->CSSetConstantBuffers(0, 1, &owner_cb_ptr);
    const UINT groups_x = (static_cast<UINT>(grid_width_) + 15u) / 16u;
    const UINT groups_y = (static_cast<UINT>(grid_height_) + 15u) / 16u;

    auto dispatch = [&](ID3D11ComputeShader* shader,
                        ID3D11ShaderResourceView* const srvs[4],
                        ID3D11UnorderedAccessView* const uavs[3]) {
        ctx->CSSetShader(shader, nullptr, 0);
        ctx->CSSetShaderResources(0, 4, srvs);
        ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
        ctx->Dispatch(groups_x, groups_y, 1);
        ID3D11ShaderResourceView* no_srvs[4] = {};
        ID3D11UnorderedAccessView* no_uavs[3] = {};
        ctx->CSSetShaderResources(0, 4, no_srvs);
        ctx->CSSetUnorderedAccessViews(0, 3, no_uavs, nullptr);
    };

    ID3D11ShaderResourceView* srvs[4] = {};
    ID3D11UnorderedAccessView* uavs[3] = {};
    srvs[0] = ownerSurfaceSrv_.Get();
    uavs[0] = ownerUncertaintyUav_[0].Get();
    dispatch(csOwnerUncertainty_.Get(), srvs, uavs);

    std::fill(std::begin(srvs), std::end(srvs), nullptr);
    std::fill(std::begin(uavs), std::end(uavs), nullptr);
    srvs[2] = ownerUncertaintySrv_[0].Get();
    uavs[0] = ownerUncertaintyUav_[1].Get();
    dispatch(csOwnerDilate_.Get(), srvs, uavs);

    std::fill(std::begin(srvs), std::end(srvs), nullptr);
    std::fill(std::begin(uavs), std::end(uavs), nullptr);
    srvs[0] = ownerSurfaceSrv_.Get();
    srvs[1] = ownerRgbSrv_.Get();
    srvs[2] = ownerUncertaintySrv_[1].Get();
    uavs[1] = ownerStateUav_[0].Get();
    dispatch(csOwnerLocal_.Get(), srvs, uavs);

    int read_state = 0;
    for (int hop = 0; hop < 6; ++hop) {
        const int write_state = 1 - read_state;
        std::fill(std::begin(srvs), std::end(srvs), nullptr);
        std::fill(std::begin(uavs), std::end(uavs), nullptr);
        srvs[0] = ownerSurfaceSrv_.Get();
        srvs[1] = ownerRgbSrv_.Get();
        srvs[3] = ownerStateSrv_[read_state].Get();
        uavs[1] = ownerStateUav_[write_state].Get();
        dispatch(csOwnerPropagate_.Get(), srvs, uavs);
        read_state = write_state;
    }

    // OwnerRgb/OwnerScalar are rebound to transport/previous history. This
    // pass also performs the former compose operation, avoiding a typed UAV
    // read from the R16G16_UNORM geometry texture.
    const int safety_write = 1 - safety_history_read_;
    std::fill(std::begin(srvs), std::end(srvs), nullptr);
    std::fill(std::begin(uavs), std::end(uavs), nullptr);
    srvs[0] = ownerSurfaceSrv_.Get();
    srvs[1] = transportSrv_.Get();
    srvs[2] = safetyHistorySrv_[safety_history_read_].Get();
    srvs[3] = ownerStateSrv_[read_state].Get();
    uavs[0] = safetyHistoryUav_[safety_write].Get();
    uavs[2] = depthUav_.Get();
    dispatch(csOwnerSafetyTemporal_.Get(), srvs, uavs);
    safety_history_read_ = safety_write;
    safety_history_valid_ = true;
    ctx->CSSetShader(nullptr, nullptr, 0);
    ID3D11Buffer* no_cb = nullptr;
    ctx->CSSetConstantBuffers(0, 1, &no_cb);
    gpu_ownership_active_ = true;
    return true;
}

bool Synth3D::ensure_lookahead_plane(int slot, uint32_t width,
                                     uint32_t height, DXGI_FORMAT fmt,
                                     std::string& err) {
    if (slot < 0 || slot >= 3 || !width || !height ||
        (fmt != DXGI_FORMAT_R8_UNORM && fmt != DXGI_FORMAT_R16_UNORM)) {
        err = "synth3d lookahead: invalid future plane";
        return false;
    }
    if (lookaheadTex_[slot] && lookaheadSrv_[slot] &&
        lookaheadWidth_[slot] == width && lookaheadHeight_[slot] == height &&
        lookaheadPlaneFmt_ == fmt) {
        return true;
    }
    lookaheadSrv_[slot].Reset();
    lookaheadTex_[slot].Reset();
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = width;
    td.Height = height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DYNAMIC;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, &lookaheadTex_[slot])) ||
        FAILED(device_->CreateShaderResourceView(
            lookaheadTex_[slot].Get(), nullptr, &lookaheadSrv_[slot]))) {
        lookaheadSrv_[slot].Reset();
        lookaheadTex_[slot].Reset();
        err = "synth3d lookahead: future plane allocation failed";
        return false;
    }
    lookaheadWidth_[slot] = width;
    lookaheadHeight_[slot] = height;
    return true;
}

bool Synth3D::ensure_lookahead_flow(uint32_t width, uint32_t height,
                                    std::string& err) {
    if (!width || !height) {
        err = "synth3d lookahead: empty flow grid";
        return false;
    }
    if (lookaheadFlowTex_ && lookaheadFlowSrv_ &&
        lookaheadFlowWidth_ == width && lookaheadFlowHeight_ == height) {
        return true;
    }
    lookaheadFlowSrv_.Reset();
    lookaheadFlowTex_.Reset();
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = width;
    td.Height = height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DYNAMIC;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, &lookaheadFlowTex_)) ||
        FAILED(device_->CreateShaderResourceView(
            lookaheadFlowTex_.Get(), nullptr, &lookaheadFlowSrv_))) {
        lookaheadFlowSrv_.Reset();
        lookaheadFlowTex_.Reset();
        err = "synth3d lookahead: flow texture allocation failed";
        return false;
    }
    lookaheadFlowWidth_ = width;
    lookaheadFlowHeight_ = height;
    return true;
}

bool Synth3D::set_lookahead_frame(
        ID3D11DeviceContext* ctx,
        const void* y, uint32_t y_w, uint32_t y_h, uint32_t y_stride,
        const void* u, uint32_t u_w, uint32_t u_h, uint32_t u_stride,
        const void* v, uint32_t v_w, uint32_t v_h, uint32_t v_stride,
        DXGI_FORMAT plane_fmt, float plane_scale,
        const float* flow_x, const float* flow_y,
        const float* flow_reliability,
        uint32_t flow_w, uint32_t flow_h, size_t flow_count,
        double current_pts_ms, double future_pts_ms, std::string& err) {
    clear_lookahead();
    err.clear();
    const uint32_t bytes = plane_fmt == DXGI_FORMAT_R16_UNORM ? 2u : 1u;
    const bool valid_fmt = plane_fmt == DXGI_FORMAT_R8_UNORM ||
                           plane_fmt == DXGI_FORMAT_R16_UNORM;
    const double gap_ms = future_pts_ms - current_pts_ms;
    if (!ctx || !device_ || !y || !u || !v || !flow_x || !flow_y ||
        !flow_reliability || !valid_fmt || !y_w || !y_h || !u_w || !u_h ||
        !v_w || !v_h || u_w != v_w || u_h != v_h ||
        y_stride < y_w * bytes || u_stride < u_w * bytes ||
        v_stride < v_w * bytes || !flow_w || !flow_h ||
        flow_count != static_cast<size_t>(flow_w) * flow_h ||
        !std::isfinite(current_pts_ms) || !std::isfinite(future_pts_ms) ||
        gap_ms <= 0.0 || gap_ms > 250.0 ||
        !std::isfinite(plane_scale) || plane_scale <= 0.0f) {
        err = "synth3d lookahead: invalid frame/flow contract";
        return false;
    }
    // Rebuilding one plane for a format switch must rebuild all three: the
    // single lookaheadPlaneFmt_ describes the trio.
    if (lookaheadPlaneFmt_ != DXGI_FORMAT_UNKNOWN &&
        lookaheadPlaneFmt_ != plane_fmt) {
        for (int i = 0; i < 3; ++i) {
            lookaheadSrv_[i].Reset(); lookaheadTex_[i].Reset();
            lookaheadWidth_[i] = lookaheadHeight_[i] = 0;
        }
    }
    lookaheadPlaneFmt_ = plane_fmt;
    if (!ensure_lookahead_plane(0, y_w, y_h, plane_fmt, err) ||
        !ensure_lookahead_plane(1, u_w, u_h, plane_fmt, err) ||
        !ensure_lookahead_plane(2, v_w, v_h, plane_fmt, err) ||
        !ensure_lookahead_flow(flow_w, flow_h, err)) {
        return false;
    }
    const void* planes[3] = {y, u, v};
    const uint32_t widths[3] = {y_w, u_w, v_w};
    const uint32_t heights[3] = {y_h, u_h, v_h};
    const uint32_t strides[3] = {y_stride, u_stride, v_stride};
    for (int i = 0; i < 3; ++i) {
        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (FAILED(ctx->Map(lookaheadTex_[i].Get(), 0,
                            D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            err = "synth3d lookahead: future plane Map failed";
            return false;
        }
        const auto* src = static_cast<const uint8_t*>(planes[i]);
        auto* dst = static_cast<uint8_t*>(mapped.pData);
        const size_t row_bytes = static_cast<size_t>(widths[i]) * bytes;
        for (uint32_t row = 0; row < heights[i]; ++row)
            std::memcpy(dst + static_cast<size_t>(row) * mapped.RowPitch,
                        src + static_cast<size_t>(row) * strides[i], row_bytes);
        ctx->Unmap(lookaheadTex_[i].Get(), 0);
    }
    lookaheadFlowScratch_.resize(flow_count * 4u);
    for (size_t i = 0; i < flow_count; ++i) {
        const float fx = std::isfinite(flow_x[i]) ? flow_x[i] : 0.0f;
        const float fy = std::isfinite(flow_y[i]) ? flow_y[i] : 0.0f;
        const float q = std::isfinite(flow_reliability[i])
            ? (std::max)(0.0f, (std::min)(1.0f, flow_reliability[i])) : 0.0f;
        lookaheadFlowScratch_[4u * i + 0u] = fx;
        lookaheadFlowScratch_[4u * i + 1u] = fy;
        lookaheadFlowScratch_[4u * i + 2u] = q;
        lookaheadFlowScratch_[4u * i + 3u] = 0.0f;
    }
    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (FAILED(ctx->Map(lookaheadFlowTex_.Get(), 0,
                        D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        err = "synth3d lookahead: flow Map failed";
        return false;
    }
    const size_t flow_row_bytes = static_cast<size_t>(flow_w) * 4u * sizeof(float);
    auto* dst = static_cast<uint8_t*>(mapped.pData);
    const auto* src = reinterpret_cast<const uint8_t*>(lookaheadFlowScratch_.data());
    for (uint32_t row = 0; row < flow_h; ++row)
        std::memcpy(dst + static_cast<size_t>(row) * mapped.RowPitch,
                    src + static_cast<size_t>(row) * flow_row_bytes,
                    flow_row_bytes);
    ctx->Unmap(lookaheadFlowTex_.Get(), 0);
    lookaheadPlaneScale_ = plane_scale;
    lookaheadCurrentPtsMs_ = current_pts_ms;
    lookaheadFuturePtsMs_ = future_pts_ms;
    lookaheadValid_ = true;
    return true;
}

void Synth3D::clear_lookahead() {
    lookaheadValid_ = false;
    lookaheadCurrentPtsMs_ = -1.0;
    lookaheadFuturePtsMs_ = -1.0;
}

bool Synth3D::upload_depth(ID3D11DeviceContext* ctx, std::string& err) {
    const uint16_t* geometry = nullptr;
    const std::vector<uint16_t>* gpu_transport = nullptr;
    bool pending_gpu_ownership = false;
    // Declared at function scope: geometry aliases this map's storage, so the
    // reference must outlive the Map+memcpy loop below. Scoping it to the
    // else-block dropped the last renderer-side reference before the copy;
    // the worker publishing the next map then freed the buffer mid-copy
    // (use-after-free on the GUI thread, ~5x likelier under TensorRT's
    // higher publication rate).
    std::shared_ptr<const SharedDepthService::GeometryFrame> snapshot;
    if (test_armed_) {
        // The debug bypass wins over the engine: re-upload only when it changed.
        if (!depth_dirty_) return true;
        if (test_geometry_.size() !=
            SharedDepthService::kGeometryChannels *
            static_cast<size_t>(grid_width_) * grid_height_) {
            err = "synth3d: test geometry size no longer matches the live grid";
            return false;
        }
        geometry = test_geometry_.data();
        gpu_ownership_active_ = false;
        safety_history_valid_ = false;
    } else {
        if (!depth_service_) return true;
        uint64_t sequence = depth_sequence_;
        double source_video_ms = -1.0;
        snapshot = depth_service_->snapshot(
            depth_sequence_, sequence, source_video_ms, presented_ms_, batch_);
        if (!sequence) {
            depth_valid_ = false;
            depth_sequence_ = 0;
            depth_video_ms_ = -1.0;
            return true;
        }
        if (!snapshot) return true;                // keep the local GPU texture
        // Shot identity of the map this surface is about to warp with:
        // adopted together with the pixels (cross-shot gate, 04/08).
        if (depth_sequence_ + 1 != sequence || snapshot->temporal_reset) {
            safety_history_valid_ = false;
            plate_valid_ = false;
        }
        map_convergence_ = snapshot->convergence;
        face_model_ = snapshot->face_model;
        face_score_ = snapshot->face_score;
        face_z_ = snapshot->face_z;
        face_ms_ = snapshot->face_ms;
        face_tracked_ = snapshot->face_tracked;
        map_snap_ms_ = snapshot->snap_video_ms;
        map_period_ms_ = snapshot->source_dt_ms;
        depth_video_ms_ = source_video_ms;
        depth_edge_speed_ = snapshot->edge_speed_grid_px_per_ms;
        const size_t n = static_cast<size_t>(grid_width_) * grid_height_;
        if (snapshot->gpu_ownership) {
            if (snapshot->transport_rgba16.size() != 4 * n) {
                err = "synth3d: GPU ownership transport size mismatch";
                return false;
            }
            gpu_transport = &snapshot->transport_rgba16;
            geometry = nullptr;
            pending_gpu_ownership = true;
        } else {
            if (snapshot->geometry.size() !=
                SharedDepthService::kGeometryChannels * n) {
                err = "synth3d: shared geometry map size does not match the live grid";
                return false;
            }
            geometry = snapshot->geometry.data();
            gpu_ownership_active_ = false;
            safety_history_valid_ = false;
        }
        depth_sequence_ = sequence;
    }

    // Six interleaved channels per texel: 0-1 feed the RG16 geometry texture,
    // 2-5 the RGBA16 transport texture (round 5a). Strided copies replace the
    // historical row memcpy, whose layout only matched the 2-channel era.
    constexpr size_t kCh = SharedDepthService::kGeometryChannels;
    if (geometry) {
        // Member scratch, not a local: this runs on the presenter thread once
        // per published map, and a fresh grid-sized vector here was ~2 MB of
        // allocate/free churn per cycle (same reasoning as in_scratch_).
        depth_upload_scratch_.resize(
            2 * static_cast<size_t>(grid_width_) * grid_height_);
        for (int row = 0; row < grid_height_; ++row) {
            const uint16_t* src_row = geometry +
                kCh * static_cast<size_t>(row) * grid_width_;
            uint16_t* dst = depth_upload_scratch_.data() +
                2 * static_cast<size_t>(row) * grid_width_;
            for (int x = 0; x < grid_width_; ++x) {
                dst[2 * x + 0] = src_row[kCh * x + 0];
                dst[2 * x + 1] = src_row[kCh * x + 1];
            }
        }
        ctx->UpdateSubresource(depthTex_.Get(), 0, nullptr,
                               depth_upload_scratch_.data(),
                               4 * static_cast<UINT>(grid_width_), 0);
    }
    if (transportTex_ && (pending_gpu_ownership || params_.temporal_fill || contour_layers_)) {
        D3D11_MAPPED_SUBRESOURCE mt = {};
        if (FAILED(ctx->Map(transportTex_.Get(), 0,
                            D3D11_MAP_WRITE_DISCARD, 0, &mt))) {
            err = "synth3d: Map(transport texture) failed";
            return false;
        }
        auto* tout = static_cast<uint8_t*>(mt.pData);
        for (int row = 0; row < grid_height_; ++row) {
            auto* dst = reinterpret_cast<uint16_t*>(
                tout + static_cast<size_t>(row) * mt.RowPitch);
            if (gpu_transport) {
                std::memcpy(dst,
                    gpu_transport->data() +
                        4 * static_cast<size_t>(row) * grid_width_,
                    8 * static_cast<size_t>(grid_width_));
            } else {
                const uint16_t* src_row = geometry +
                    kCh * static_cast<size_t>(row) * grid_width_;
                for (int x = 0; x < grid_width_; ++x) {
                    dst[4 * x + 0] = src_row[kCh * x + 2];
                    dst[4 * x + 1] = src_row[kCh * x + 3];
                    dst[4 * x + 2] = src_row[kCh * x + 4];
                    dst[4 * x + 3] = src_row[kCh * x + 5];
                }
            }
        }
        ctx->Unmap(transportTex_.Get(), 0);
    }
    // The temporal safety shader consumes the transport belonging to this
    // exact ownership map, so it must run only after the dynamic transport
    // texture has been updated (the historical order exposed the prior map).
    if (pending_gpu_ownership &&
        !run_gpu_ownership(ctx, *snapshot, err)) {
        return false;
    }
    // Neighbourhood depth for the local safety valve: from the same map,
    // CPU side (the published depth of the CPU path, the stabilized
    // surface depth of the GPU-ownership path -- their low-pass agree).
    if (geometry) {
        if (!upload_depth_low(ctx, geometry, kCh, err)) return false;
    } else if (snapshot && snapshot->surface_rgba16.size() ==
               4 * static_cast<size_t>(grid_width_) * grid_height_) {
        if (!upload_depth_low(ctx, snapshot->surface_rgba16.data(), 4, err))
            return false;
    }
    depth_valid_ = true;
    depth_dirty_ = false;
    map_refreshed_ = true;   // a NEW map landed: the plate may accumulate once
    return true;
}

bool Synth3D::upload_depth_low(ID3D11DeviceContext* ctx,
                               const uint16_t* data, size_t channels,
                               std::string& err) {
    const int div = kDepthLowDivisor;
    const int lw = (std::max)(1, (grid_width_ + div - 1) / div);
    const int lh = (std::max)(1, (grid_height_ + div - 1) / div);
    if (!depthLowTex_ || depth_low_w_ != lw || depth_low_h_ != lh) {
        depthLowSrv_.Reset(); depthLowTex_.Reset();
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = static_cast<UINT>(lw);
        td.Height = static_cast<UINT>(lh);
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(device_->CreateTexture2D(&td, nullptr, &depthLowTex_)) ||
            FAILED(device_->CreateShaderResourceView(
                depthLowTex_.Get(), nullptr, &depthLowSrv_))) {
            depthLowSrv_.Reset(); depthLowTex_.Reset();
            err = "synth3d: low-pass depth texture creation failed";
            return false;
        }
        depth_low_w_ = lw; depth_low_h_ = lh;
    }
    const size_t ln = static_cast<size_t>(lw) * lh;
    depth_low_scratch_.resize(ln);
    depth_low_blur_.resize(ln);
    for (int ly = 0; ly < lh; ++ly) {
        const int y0 = ly * div, y1 = (std::min)(grid_height_, y0 + div);
        for (int lx = 0; lx < lw; ++lx) {
            const int x0 = lx * div, x1 = (std::min)(grid_width_, x0 + div);
            uint64_t sum = 0;
            for (int y = y0; y < y1; ++y) {
                const uint16_t* row = data + channels *
                    (static_cast<size_t>(y) * grid_width_ + x0);
                for (int x = x0; x < x1; ++x, row += channels) sum += row[0];
            }
            const uint64_t count =
                static_cast<uint64_t>(y1 - y0) * (x1 - x0);
            depth_low_scratch_[static_cast<size_t>(ly) * lw + lx] =
                static_cast<uint16_t>((sum + count / 2) / count);
        }
    }
    // 3x3 binomial, edges clamped.
    for (int ly = 0; ly < lh; ++ly) {
        const int ya = (std::max)(0, ly - 1), yb = (std::min)(lh - 1, ly + 1);
        for (int lx = 0; lx < lw; ++lx) {
            const int xa = (std::max)(0, lx - 1), xb = (std::min)(lw - 1, lx + 1);
            auto at = [&](int x, int y) -> uint32_t {
                return depth_low_scratch_[static_cast<size_t>(y) * lw + x];
            };
            const uint32_t v =
                at(xa, ya) + 2 * at(lx, ya) + at(xb, ya) +
                2 * at(xa, ly) + 4 * at(lx, ly) + 2 * at(xb, ly) +
                at(xa, yb) + 2 * at(lx, yb) + at(xb, yb);
            depth_low_blur_[static_cast<size_t>(ly) * lw + lx] =
                static_cast<uint16_t>((v + 8) / 16);
        }
    }
    ctx->UpdateSubresource(depthLowTex_.Get(), 0, nullptr,
                           depth_low_blur_.data(),
                           2 * static_cast<UINT>(lw), 0);
    return true;
}

bool Synth3D::upload_matte(ID3D11DeviceContext* ctx, std::string& err) {
    if (!matte_armed_ || !matte_dirty_) return true;
    const size_t expected = 4 * static_cast<size_t>(matte_width_) * matte_height_;
    if (!matteTex_ || test_matte_.size() != expected) {
        err = "synth3d: human matte storage does not match its texture";
        return false;
    }

    D3D11_MAPPED_SUBRESOURCE m = {};
    if (FAILED(ctx->Map(matteTex_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        err = "synth3d: Map(human matte texture) failed";
        return false;
    }
    auto* out = static_cast<uint8_t*>(m.pData);
    for (uint32_t row = 0; row < matte_height_; ++row) {
        std::memcpy(out + static_cast<size_t>(row) * m.RowPitch,
                    test_matte_.data() + 4 * static_cast<size_t>(row) * matte_width_,
                    4 * matte_width_);
    }
    ctx->Unmap(matteTex_.Get(), 0);
    matte_dirty_ = false;
    return true;
}

void Synth3D::set_local_error(const std::string& err) {
    local_error_ = err.empty() ? "synth3d: unknown renderer failure" : err;
    for (char& c : local_error_)
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
}

// ---------------------------------------------------------------------------
// Per-frame GPU work
// ---------------------------------------------------------------------------
bool Synth3D::process(ID3D11DeviceContext* ctx,
                      ID3D11ShaderResourceView* const src[3],
                      uint32_t y_w, uint32_t y_h, uint32_t c_w, uint32_t c_h,
                      DXGI_FORMAT plane_fmt, float plane_scale,
                      int matrix_sel, int transfer_sel,
                      double video_time_ms,
                      ID3D11ShaderResourceView* const lead[3],
                      double lead_ms, uint64_t batch) {
    cut_gain_ = 1.f;
    flat_copy_ = false;
    layers_active_ = false;
    pair_mode_ = "local";
    shared_lab_status_.clear();
    presented_ms_ = video_time_ms;
    batch_ = batch;
    capture_ms_ = lead ? lead_ms : video_time_ms;
    outputs_valid_ = false;
    lab_outputs_valid_ = false;
    map_refreshed_ = false;
    if (!ctx || !src || !src[0] || !src[1] || !src[2]) return false;
    if (!y_w || !y_h || !c_w || !c_h) return false;

    // Timed here, before any early return below can skip it: the question this
    // answers is how often the renderer comes back at all, not how often it
    // completes a warp.
    if (!test_armed_ && depth_service_) depth_service_->note_pass(client_id_);

    std::string err;
    if (!ensure_pipeline(err) || !ensure_prep(err) || !ensure_depth(err) ||
        !ensure_matte(err) ||
        !ensure_warp(y_w, y_h, c_w, c_h, plane_fmt, err)) {
        if (depth_service_) depth_service_->set_gpu_ownership_enabled(false);
        set_local_error(err);
        return false;
    }
    if (depth_service_) {
        depth_service_->set_gpu_ownership_enabled(
            csOwnerCompose_ && ownerCb_ && depthUav_ && ownerSurfaceTex_ &&
            ownerRgbTex_ && ownerStateUav_[0] && ownerStateUav_[1]);
    }

    // Start-up (lot 4): the Lab's textures exist before the first depth map
    // instead of being allocated in the frame that shows it (65 ms measured).
    if ((!contour_layers_ || layers_failed_ || params_.diagnostics) &&
        !lab_resources_prepared_ && stereo_lab_ && params_.stereo_lab &&
        !params_.depth_view) {
        lab_resources_prepared_ = true;
        stereo_lab_->prepare_resources(device_.Get(), y_w, y_h, c_w, c_h,
                                       plane_fmt);
    }

    // The final Stereo Lab pass uses through t11. Any of its corrected outputs
    // may also have been bound by the previous present()/cast. Clear the whole
    // shared range before raw warp or Lab textures return to the OM stage.
    ID3D11ShaderResourceView* const kNoSrv[12] = {};
    ctx->PSSetShaderResources(0, 12, kNoSrv);

    if (!test_armed_ && depth_service_) {
        const auto epoch = depth_service_->epoch();
        if (epoch != input_epoch_) {
            input_epoch_ = epoch;
            for (auto& seq : stag_seq_) seq = 0;
            depth_valid_ = safety_history_valid_ = plate_valid_ = false;
            depth_sequence_ = 0;
            map_snap_ms_ = depth_video_ms_ = -1.0;
            plate_cut_seen_ms_ = -1.0;
        }
    }
    // Sample one immutable publication, including its convergence and cut
    // clock, before building this frame's constants. Never use a future map.
    if (!upload_depth(ctx, err) || !upload_matte(ctx, err)) {
        set_local_error(err);
        return false;
    }

    SynthCB cb = {};
    cb.max_disp       = params_.strength_pct * 0.01f;   // % of width -> fraction
    cb.convergence    = params_.convergence;
    // Per-shot auto-convergence: the service's smoothed stabilizer suggestion
    // replaces the manual plane. The test-depth bypass keeps the manual value
    // (golden/warp tests assert on exact geometry), and so does the window
    // before the first map (suggestion primes at 0.5 = the manual default).
    if (params_.auto_convergence && !test_armed_ && depth_service_) {
        const float suggested = map_convergence_;
        if (suggested >= 0.0f && suggested <= 1.0f)
            cb.convergence = suggested;
    }
    cb.plane_scale    = (plane_scale > 0.0f) ? plane_scale : 1.0f;
    cb.inv_w          = 1.0f / static_cast<float>(y_w);
    cb.yuv_matrix_sel = matrix_sel;
    // c1.y feeds PS_DepthPrep only: the prep selector, not the display's.
    cb.transfer_sel   = prep_transfer_for(transfer_sel,
                                          prep_canonical_requested());
    prep_transfer_ = cb.transfer_sel;
    cb.diagnostics    = params_.diagnostics ? 1 : 0;
    cb.safety_valve_local =
        (safety_valve_local_ && depthLowSrv_) ? 1.0f : 0.0f;
    cb.edge_strength  = 28.0f;
    cb.depth_texel[0] = 1.0f / static_cast<float>(grid_width_);
    cb.depth_texel[1] = 1.0f / static_cast<float>(grid_height_);
    cb.matte_texel[0] = matte_armed_ ?
        1.0f / static_cast<float>(matte_width_) : 1.0f;
    cb.matte_texel[1] = matte_armed_ ?
        1.0f / static_cast<float>(matte_height_) : 1.0f;
    cb.crop_top = (std::max)(0.0f, (std::min)(0.45f, params_.crop_top));
    cb.crop_bottom = (std::max)(0.0f, (std::min)(0.45f, params_.crop_bottom));
    cb.inv_h = 1.0f / static_cast<float>(y_h);
    cb.matte_mode = matte_armed_ ? matte_mode_ : 0;
    const bool needs_reveal = !params_.depth_view &&
        (!contour_layers_ || params_.diagnostics || layers_failed_ || layers_background_requested());
    const bool plate_on = needs_reveal && params_.temporal_fill &&
                          plateTex_[0] && plateTex_[1] && psPlateAccum_;
    // Mode 2 arms the use-time straddle guard in validated_plate_trust()
    // (2026-08-10, Oblivion 30:00 motion fringe); mode 1 is the legacy
    // range-only validation, byte-exact old behaviour.
    cb.temporal_fill = plate_on ? (plate_straddle_guard_requested() ? 2 : 1)
                                : 0;
    cb.plate_ceiling = 0.45f;
    // The three spatial ownership repairs are part of the validated path.
    cb.far_snap_on = 1.0f;
    cb.guided_snap_on = 1.0f;
    // Diagnostic only (contour specks, 2026-12-06): SYLC_SYNTH3D_DIAG_WARP
    // is a bit mask that switches one spatial repair off at a time --
    // 1 = far snap, 2 = guided snap, 4 = robust grid. Unset: no effect.
    static const int diag_warp = []() {
        char* env = nullptr;
        size_t len = 0;
        int mask = 0;
        if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_DIAG_WARP") == 0 && env) {
            mask = std::atoi(env);
            free(env);
        }
        return mask;
    }();
    if (diag_warp & 1) cb.far_snap_on = 0.0f;
    if (diag_warp & 2) cb.guided_snap_on = 0.0f;
    cb.comfort_soft_disp = params_.comfort_soft_pct * 0.01f;
    cb.comfort_hard_disp = params_.comfort_hard_pct * 0.01f;
    // Ruling 2026-08-09: the shader's project_comfort_disparity() fires only
    // on the explicit apply request. A carried-but-not-applied envelope keeps
    // the raw v5.2.1c pair byte-comparable to the reference build.
    cb.comfort_enabled = (params_.comfort_apply &&
                          params_.comfort_enabled &&
                          cb.comfort_soft_disp >= 0.0f &&
                          cb.comfort_hard_disp > cb.comfort_soft_disp) ? 1 : 0;
    cb.robust_grid_on = (diag_warp & 4) ? 0.0f : 1.0f;
    // A future upload is single-use and PTS-addressed.  Merely having four
    // textures allocated is never enough: the held frame must be the exact
    // frame being presented, the source geometry/format must match, and no
    // decoder-reported cut may lie between t and t+1.
    const bool lookahead_armed = lookaheadValid_;
    bool lookahead_on = needs_reveal && lookahead_armed && lookaheadFlowSrv_ &&
        lookaheadSrv_[0] && lookaheadSrv_[1] && lookaheadSrv_[2] &&
        lookaheadWidth_[0] == y_w && lookaheadHeight_[0] == y_h &&
        lookaheadWidth_[1] == c_w && lookaheadHeight_[1] == c_h &&
        lookaheadWidth_[2] == c_w && lookaheadHeight_[2] == c_h &&
        lookaheadPlaneFmt_ == plane_fmt &&
        std::isfinite(video_time_ms) && video_time_ms >= 0.0 &&
        std::abs(lookaheadCurrentPtsMs_ - video_time_ms) <= 3.0 &&
        lookaheadFuturePtsMs_ > lookaheadCurrentPtsMs_ &&
        lookaheadFuturePtsMs_ - lookaheadCurrentPtsMs_ <= 250.0 &&
        std::abs(lookaheadPlaneScale_ - cb.plane_scale) <=
            1.0e-3f * (std::max)(1.0f, cb.plane_scale);
    if (lookahead_on && depth_service_) {
        const double boundary = depth_service_->latest_presented_cut(
            lookaheadFuturePtsMs_);
        if (boundary > lookaheadCurrentPtsMs_ +
                           SharedDepthService::kPtsJitterMs &&
            boundary <= lookaheadFuturePtsMs_ +
                           SharedDepthService::kPtsJitterMs) {
            lookahead_on = false;
        }
    }
    cb.lookahead_fill = lookahead_on ? 1 : 0;
    cb.lookahead_min_conf = 0.24f;
    cb.lookahead_strength = 1.0f;
    cb.matte_geometry_policy =
        !matte_geometry_decoupled_requested()
            ? 0.0f
            : (human_closeup_coherence_requested() ? 2.0f : 1.0f);
    if (lookahead_on) ++lookaheadFrames_;
    else if (lookahead_armed) ++lookaheadRejects_;
    // Consume now, including on the no-depth early return below.  Reusing t+1
    // for a later t would be a temporal identity bug, not a graceful fallback.
    lookaheadValid_ = false;
    if (cb.crop_top + cb.crop_bottom > 0.55f) {
        cb.crop_top = 0.0f;
        cb.crop_bottom = 0.0f;
    }

    // A scout warning invalidates no current geometry. Only an observed
    // boundary can separate the two PTS. Keep the old envelope for A/B.
    static const bool legacy_cut = [] {
        char* value = nullptr;
        size_t len = 0;
        _dupenv_s(&value, &len, "SYLC_SYNTH3D_LEGACY_CUT");
        const bool on = value && value[0] == '1';
        std::free(value);
        return on;
    }();
    const float ramp_ms = legacy_cut && ramp_ms_ <= 0.f ? 300.f : ramp_ms_;
    const double cut_in_diag = !test_armed_ && depth_service_
        ? depth_service_->lookahead_cut_in_ms() : SharedDepthService::kLookaheadNone;
    if (!test_armed_ && depth_service_ && ramp_ms > 0.f) {
        const double snap_video = map_snap_ms_;
        const bool have_video_clock =
            std::isfinite(video_time_ms) && video_time_ms >= 0.0 &&
            std::isfinite(snap_video) && snap_video >= 0.0;
        const int64_t snap_steady = depth_service_->last_snap_steady_ms();
        if (have_video_clock || snap_steady >= 0) {
            double elapsed_ms = 0.0;
            if (have_video_clock) {
                elapsed_ms = video_time_ms - snap_video;
            } else {
                const int64_t now_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                elapsed_ms = static_cast<double>(now_ms - snap_steady);
            }
            float t = static_cast<float>(elapsed_ms / ramp_ms);
            t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);   // windows.h min/max macros: no std::
            const float scale = t * (2.0f - t);   // ease-out
            cb.max_disp *= scale;
        }
        if (cut_in_diag > -150.0 && cut_in_diag < ramp_ms) {
            const float t = static_cast<float>((std::max)(0.0, cut_in_diag) / ramp_ms);
            cb.max_disp *= t * (2.0f - t);
            if (cut_in_diag <= 0.0) cb.temporal_fill = 0;
        }
    }
    ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &cb, 0, 0);

    // Shared state for every pass: fullscreen triangle from SV_VertexID (no vertex
    // buffer / input layout). present() re-sets every one of these before its own
    // draw, so nothing here needs saving/restoring except the OM stage (below).
    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs_.Get(), nullptr, 0);
    ctx->RSSetState(raster_.Get());
    ID3D11SamplerState* smp = sampler_.Get();
    ctx->PSSetSamplers(0, 1, &smp);
    ID3D11Buffer* cbuf = cb_.Get();
    ctx->PSSetConstantBuffers(0, 1, &cbuf);
    ctx->PSSetShaderResources(0, 3, src);

    // (1) depth prep + non-blocking readback. Skipped whenever the worker cannot use
    // the result — a test depth is armed (inference bypassed) or the engine is not
    // running (still loading, or failed) — so a dead engine costs zero GPU/PCIe.
    if (!test_armed_ && depth_service_ &&
        depth_service_->wants_input(client_id_, capture_ms_)) {
        if (lead) ctx->PSSetShaderResources(0, 3, lead);
        ID3D11RenderTargetView* rtv = prepRtv_.Get();
        ctx->OMSetRenderTargets(1, &rtv, nullptr);
        set_viewport(
            ctx, static_cast<uint32_t>(grid_width_),
            static_cast<uint32_t>(grid_height_));
        ctx->PSSetShader(psPrep_.Get(), nullptr, 0);
        ctx->Draw(3, 0);                 // the draw covers the whole RT -> no clear
        prep_aspect_ = float(y_w)/(float(y_h)*(1.f-cb.crop_top-cb.crop_bottom));
        push_readback(ctx, capture_ms_);
        if (lead) ctx->PSSetShaderResources(0, 3, src);
    }
    // Retire any copies that were already in flight when a repeated pause PTS
    // closed the capture gate. submit() performs the authoritative duplicate
    // check, so none can advance the worker; draining prevents them resurfacing
    // as stale observations when playback resumes.
    if (!test_armed_ && depth_service_) {
        bool staging_pending = false;
        for (int i = 0; i < kRing; ++i)
            staging_pending = staging_pending || stag_seq_[i] != 0;
        if (staging_pending) drain_readback(ctx);
    }

    // Resource setup/upload succeeded. A previous transient renderer error may
    // now be retried explicitly (or after a driver recovery) without leaving a
    // stale red UI state behind.
    local_error_.clear();

    // The first export pass only prepares the inference input. Do not
    // advance the temporal plate with the preceding frame's depth.
    if (!depth_valid_ || (params_.offline &&
            std::abs(depth_video_ms_ - video_time_ms) > 0.001)) {
        // No depth yet (engine still loading, no test depth): leave the caller on the
        // untouched source SRVs. Playback continues in 2D — it never waits for depth.
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        return false;
    }

    // A temporal plate is device-local memory and therefore needs its OWN
    // shot identity. Waiting for the depth worker's snap is too late: with the
    // readback/inference pipeline, T0 of the new shot can be presented one or
    // two frames before that snap. Consume the absolute decoder/scout boundary
    // on the presentation clock and invalidate both ping-pong targets exactly
    // at T0, independently on every renderer surface.
    double reached_cut_pts = -1.0;
    bool plate_cut_crossed = false;
    bool unverified_cut = false;
    if (depth_service_ && std::isfinite(video_time_ms) && video_time_ms >= 0.0) {
        reached_cut_pts = depth_service_->latest_presented_cut(video_time_ms);
        if (reached_cut_pts >= 0.0 &&
            (plate_cut_seen_ms_ < 0.0 ||
             reached_cut_pts > plate_cut_seen_ms_ +
                                   SharedDepthService::kPtsJitterMs)) {
            plate_cut_seen_ms_ = reached_cut_pts;
            plate_valid_ = false;
            plate_cut_crossed = true;
            unverified_cut = !test_armed_ && !SharedDepthService::clean_cut_map(
                depth_video_ms_, map_snap_ms_, reached_cut_pts, video_time_ms);
            const bool clean = !legacy_cut && !params_.diagnostics &&
                               !test_armed_ && !unverified_cut;
            cb.max_disp = SharedDepthService::cut_reset_disparity_budget(
                cb.max_disp, true, clean);
            // Likewise, do not sample a temporal plate on the boundary frame.
            // It may be rebuilt from T0 below, but becomes visible only on a
            // later same-shot frame.
            cb.temporal_fill = 0;
            if (stereo_lab_) stereo_lab_->reset_epoch();
        }
    }

    // Cross-shot gate (04/08) — the STATE test that replaces the deadline
    // race. With the readback + pipeline lag, the map uploaded above can
    // still belong to the shot BEFORE a cut that the presented frame is
    // already past; warping the new shot with the old shot's geometry paints
    // the old silhouettes as disocclusion masks (the red/cyan contours that
    // survive every hard cut). While a recorded boundary c satisfies
    // depth_video_ms_ < c <= video_time_ms, present FLAT: zero disparity
    // budget (nothing is warped, diagnostics paint neutral) and no plate.
    // The gate releases when the first map observed at/after the cut lands —
    // by state, never by timer. Evaluated HERE because only upload_depth
    // just decided which map this frame actually warps with; the cb was
    // already uploaded for the prep pass, so a triggered gate re-uploads it
    // (80 bytes). This gate applies even when the debug ramp is disabled.
    bool shot_gate = false;
    if (!test_armed_ && depth_service_ &&
        std::isfinite(video_time_ms) && video_time_ms >= 0.0) {
        static const bool gate_enabled = []() {
            char* env = nullptr;   // house idiom (MSVC-safe, cf. SYLC_FLOW_THREADS)
            size_t len = 0;
            bool on = true;
            if (_dupenv_s(&env, &len, "SYLC_SYNTH3D_SHOT_GATE") == 0 && env) {
                on = env[0] != '0';   // SYLC_SYNTH3D_SHOT_GATE=0 = rollback
                free(env);
            }
            return on;
        }();
        if (gate_enabled) {
            shot_gate = depth_service_->cross_shot(
                depth_video_ms_, video_time_ms);
            if (shot_gate) {
                cb.max_disp = 0.0f;
                cb.temporal_fill = 0;
            }
        }
    }
    // Contour age (plan 2026-12-06, instrument 0.4): how far the depth edges
    // this frame warps with have moved since the observation their map
    // came from -- that map's edge speed times its age in MEDIA time, in
    // source pixels. A flat (gated) frame warps nothing and is not counted.
    if (!test_armed_ && depth_service_ && !shot_gate &&
        depth_edge_speed_ >= 0.0f && depth_video_ms_ >= 0.0 &&
        std::isfinite(video_time_ms) && video_time_ms >= depth_video_ms_ &&
        video_time_ms - depth_video_ms_ <= 2000.0 && grid_width_ > 0) {
        depth_service_->note_edge_lag(static_cast<float>(
            static_cast<double>(depth_edge_speed_) *
            (video_time_ms - depth_video_ms_) *
            static_cast<double>(y_w) / static_cast<double>(grid_width_)));
    }
    // Plate-specific state gate. This remains active even when the disparity
    // shot gate is rolled back through its environment flag: no temporal RGB
    // may be accumulated or sampled until the uploaded map is from the new
    // shot. Test geometry is explicitly current-by-construction.
    const bool plate_map_gate =
        plate_on && !test_armed_ && reached_cut_pts >= 0.0 &&
        (unverified_cut || !(depth_video_ms_ >= 0.0) ||
         depth_video_ms_ < reached_cut_pts - SharedDepthService::kPtsJitterMs);
    if (plate_map_gate)
        cb.temporal_fill = 0;
    if (!plate_on || plate_map_gate || shot_gate) plate_valid_ = false;
    if (!test_armed_ && !params_.offline && !params_.diagnostics &&
        !params_.depth_view && ramp_ms <= 0.f && reached_cut_pts >= 0.) {
        // The first renderer dates the transition for the entire timeline.
        // A second output or a redraw of the same PTS cannot advance it.
        cut_gain_ = depth_service_->cut_gain(input_epoch_, video_time_ms,
            reached_cut_pts, !unverified_cut, shot_gate);
        cb.max_disp *= cut_gain_;
    }
    if (plate_cut_crossed || shot_gate || plate_map_gate || cut_gain_ < 1.f)
        ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &cb, 0, 0);
    // Instrument only the FINAL decision, after the PTS identity and map-state
    // gates. Otherwise a cut-driven purge could be falsely reported as a live
    // old-shot plate merely because the relative advisory was still positive.
    if (depth_service_)
        depth_service_->note_plate_state(
            params_.temporal_fill, plate_on, cb.temporal_fill != 0,
            cut_in_diag);

    // (2b) round 5a — temporal background plate. The accum pass runs once per
    // NEW map (the transport is map-to-map displacement; per-frame reruns
    // would re-apply it), except under a test depth whose transport is the
    // identity and whose tests drive accumulation by present() calls.
    if (plate_on && !shot_gate && !plate_map_gate) {
        // The worker may already be in the next shot. Purge on the selected
        // map's snap, never on a future publication's wall clock.
        const int64_t snap = map_snap_ms_ >= 0.0 ? int64_t(map_snap_ms_ * 1000.0) :
            (depth_service_ && video_time_ms < 0.0 ? depth_service_->last_snap_steady_ms() : -1);
        if (snap != plate_snap_seen_) {
            plate_snap_seen_ = snap;
            plate_valid_ = false;   // cut/seek: never fill from another shot
        }
        if (!plate_valid_) {
            const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ctx->ClearRenderTargetView(plateRtv_[0].Get(), zero);
            ctx->ClearRenderTargetView(plateRtv_[1].Get(), zero);
            plate_valid_ = true;
            plate_history_ = 14695981039346656037ull;
        }
        // Never accumulate THROUGH the cross-shot gate: the fresh map is by
        // definition pre-cut geometry while the frame pixels are post-cut —
        // the mix is old-shot transport over new-shot content. The plate is
        // already purged by the cut-PTS identity above; skipping also keeps it
        // clean until a map from the new shot is available.
        if ((map_refreshed_ && !shot_gate && !plate_map_gate) || test_armed_) {
            const int write = 1 - plate_read_;
            ID3D11ShaderResourceView* plate_in[4] = {
                depthSrv_.Get(), matte_armed_ ? matteSrv_.Get() : nullptr,
                plateSrv_[plate_read_].Get(), transportSrv_.Get()
            };
            ctx->PSSetShaderResources(3, 4, plate_in);
            ID3D11RenderTargetView* rtv = plateRtv_[write].Get();
            ctx->OMSetRenderTargets(1, &rtv, nullptr);
            set_viewport(
                ctx, static_cast<uint32_t>(grid_width_),
                static_cast<uint32_t>(grid_height_));
            ctx->PSSetShader(psPlateAccum_.Get(), nullptr, 0);
            ctx->Draw(3, 0);
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            // The freshly written plate becomes the read side for the warp
            // below AND for the next accumulation. Unbind t5 first: it will
            // be rebound as this pass's RT on the next new map.
            ID3D11ShaderResourceView* none[2] = {nullptr, nullptr};
            ctx->PSSetShaderResources(5, 2, none);
            plate_read_ = write;
            // A missed presentation can make two diagnostic plates differ
            // even at the same current PTS. Match the entire ordered history
            // since the last clear. Unbatched inputs have no shared identity.
            if (batch && plate_history_) {
                auto mix = [this](uint64_t v) {
                    plate_history_ = (plate_history_ ^ v) * 1099511628211ull;
                };
                mix(batch);
                mix(depth_sequence_);
                mix(cb.matte_mode);
            } else {
                plate_history_ = 0;
            }
        }
    }

    // At a flat cut the layer decomposition itself can change colours.
    // Preserve the source byte-for-byte, also for readback, cast and archive.
    if (cb.max_disp == 0.0f && !params_.diagnostics && !params_.depth_view) {
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        for (int i = 0; i < 3; ++i) {
            CP<ID3D11Resource> plane;
            src[i]->GetResource(&plane);
            for (int k : {i, i + 3}) {
                ctx->CopyResource(warpTex_[k].Get(), plane.Get());
                out_srv_[k] = warpSrv_[k].Get();
            }
        }
        layers_active_ = false;
        flat_copy_ = outputs_valid_ = true;
        return true;
    }

    // (3) These image-forming passes remain byte-identical to the v5.2.1c raw
    // reference whenever lookahead_fill==0 (the default/rollback).  When one
    // exact-PTS future frame is armed, only their pre-existing disocclusion
    // branch may replace the background fallback; their six textures remain
    // the immutable input to the additive Stereo Lab below.
    ID3D11ShaderResourceView* geometry_matte_plate[3] = {
        depthSrv_.Get(), matte_armed_ ? matteSrv_.Get() : nullptr,
        plate_on ? plateSrv_[plate_read_].Get() : nullptr
    };
    ctx->PSSetShaderResources(3, 3, geometry_matte_plate);
    ID3D11ShaderResourceView* lookahead_inputs[4] = {
        lookahead_on ? lookaheadSrv_[0].Get() : nullptr,
        lookahead_on ? lookaheadSrv_[1].Get() : nullptr,
        lookahead_on ? lookaheadSrv_[2].Get() : nullptr,
        lookahead_on ? lookaheadFlowSrv_.Get() : nullptr
    };
    ctx->PSSetShaderResources(7, 4, lookahead_inputs);
    ID3D11ShaderResourceView* depth_low = depthLowSrv_.Get();
    ctx->PSSetShaderResources(11, 1, &depth_low);
    // Contour layers (opt-in): the two final passes below then composite a
    // soft near layer over a continued far layer at depth steps. The depth
    // view and the diagnostic overlay keep the legacy warp. With a human
    // matte armed the layered passes do not read its alpha (their own
    // colour matte places the contour); only the close-up coherence of
    // disp_for_nearness still consults it.
    // Predict at most a single flow step. Do not extrapolate a jump,
    // a synthetic map, a distant past observation or a shot boundary.
    static const bool predict = [] {
        char* value = nullptr;
        size_t length = 0;
        _dupenv_s(&value, &length, "SYLC_SYNTH3D_PREDICT");
        const bool on = !value || value[0] != '0';
        free(value);
        return on;
    }();
    transport_steps_ = 0.0f;
    const double gap = video_time_ms - depth_video_ms_;
    if (predict && !test_armed_ && !shot_gate && !plate_cut_crossed &&
        depth_video_ms_ >= 0.0 && gap > SharedDepthService::kPtsJitterMs &&
        gap <= 150.0 && map_period_ms_ > 0.0f && depth_edge_speed_ >= 0.0f)
        transport_steps_ = (std::min)(1.0f, float(gap) / map_period_ms_);
    ID3D11ShaderResourceView* motion = transportSrv_.Get();
    ctx->PSSetShaderResources(6, 1, &motion);
    // Each consumer keeps its own history warm so a lost output or
    // incompatible device can take over without a temporal discontinuity.
    // Serialize CPU submission only. Copies between devices are GPU-ordered.
    SynthPair::Key request{batch, depth_sequence_, input_epoch_,
        depth_service_.get(), video_time_ms, y_w, y_h, c_w, c_h, plane_fmt,
        transport_steps_, volume_, floating_window_, fast_layers_, test_armed_};
    static_assert(sizeof(request.constants) == sizeof(cb));
    std::memcpy(request.constants, &cb, sizeof(cb));
    std::unique_lock<std::mutex> pair_lock;
    const bool share_lab = params_.diagnostics && params_.stereo_lab &&
        !test_armed_ && !params_.offline &&
        (!cb.temporal_fill || (plate_valid_ && plate_history_));
    if (share_lab && cb.temporal_fill) request.plate_history = plate_history_;
    if (batch && contour_layers_ && !params_.depth_view && (!params_.diagnostics || share_lab) &&
        !lookahead_on && video_time_ms >= 0.0 && !layers_failed_) {
        if (!pair_) pair_ = SynthPair::acquire();
        pair_lock = std::unique_lock<std::mutex>(pair_->mutex);
        if (pair_->key.compatible(request)) {
            if (pair_->transfer(device_.Get(), ctx, warpTex_, request, false)) {
                for (int i = 0; i < kNumOut; ++i) out_srv_[i] = warpSrv_[i].Get();
                pair_mode_ = "reuse";
                ++shared_reads_;
                if (share_lab) shared_lab_status_ = pair_->lab_status;
                layers_active_ = !share_lab;
                outputs_valid_ = true;
                return true;
            }
            pair_mode_ = "fallback";
        }
    }
    bool layers_now = false;
    if (contour_layers_ && !params_.depth_view &&
        !params_.diagnostics) {
        std::string layers_err;
        layers_now = run_layers(ctx, cb.max_disp, y_w, y_h, layers_err);
    }
    layers_active_ = layers_now;
    if (params_.depth_view) {
        ID3D11RenderTargetView* rtvs[2] = {
            warpRtv_[0].Get(), warpRtv_[3].Get()
        };
        ctx->OMSetRenderTargets(2, rtvs, nullptr);
        set_viewport(ctx, y_w, y_h);
        ctx->PSSetShader(psViewLuma_.Get(), nullptr, 0);
        ctx->Draw(3, 0);
    } else {
        ID3D11RenderTargetView* rtvs[2] = {
            warpRtv_[0].Get(), warpRtv_[3].Get()
        };
        ctx->OMSetRenderTargets(2, rtvs, nullptr);
        set_viewport(ctx, y_w, y_h);
        ctx->PSSetShader(layers_now ? psLayers_[kLayLuma].Get()
                                    : psWarpLuma_.Get(), nullptr, 0);
        ctx->Draw(3, 0);
    }
    {
        ID3D11RenderTargetView* rtvs[4] = { warpRtv_[1].Get(), warpRtv_[2].Get(),
                                            warpRtv_[4].Get(), warpRtv_[5].Get() };
        ctx->OMSetRenderTargets(4, rtvs, nullptr);
        set_viewport(ctx, c_w, c_h);
        if (params_.depth_view) {
            ctx->PSSetShader(psViewChroma_.Get(), nullptr, 0);
        } else {
            ctx->PSSetShader(layers_now ? psLayers_[kLayChroma].Get() : psWarpChroma_.Get(), nullptr, 0);
        }
        ctx->Draw(3, 0);
    }

    if (layers_now) {
        ID3D11ShaderResourceView* const none[5] = {};
        ctx->PSSetShaderResources(12, 5, none);
    }
    // Release the OM stage so the optional final Lab can consume the raw warp.
    ctx->OMSetRenderTargets(0, nullptr, nullptr);

    if (pair_lock.owns_lock() && !share_lab) {
        if (layers_now && !pair_->key.compatible(request))
            pair_mode_ = pair_->transfer(device_.Get(), ctx, warpTex_, request, true)
                ? "publish" : "fallback";
        pair_lock.unlock();
    }
    // Stereo Lab is deliberately downstream and additive: the six warp
    // textures above remain immutable golden/raw outputs. A Lab allocation or
    // shader failure falls back to them for this and every later frame instead
    // of taking synthesis or playback down.
    for (int i = 0; i < kNumOut; ++i)
        out_srv_[i] = warpSrv_[i].Get();
    lab_outputs_valid_ = false;
    // Stereo Lab repairs the legacy warp from its provenance; the layered
    // render has neither that provenance nor those defects.
    if (!params_.depth_view && params_.stereo_lab && !layers_now) {
        if (!stereo_lab_) stereo_lab_ = std::make_unique<StereoLab>();
        ID3D11ShaderResourceView* raw[kNumOut] = {
            warpSrv_[0].Get(), warpSrv_[1].Get(), warpSrv_[2].Get(),
            warpSrv_[3].Get(), warpSrv_[4].Get(), warpSrv_[5].Get()
        };
        std::string lab_err;
        const bool provenance_ready = ensure_provenance_shader(lab_err);
        if (provenance_ready) {
            // Metadata-only sidecar: it re-evaluates the c inverse warp but
            // writes no colour plane. Thus the raw outputs above stay
            // byte-exact while the Lab receives current-frame ownership.
            ID3D11RenderTargetView* provenance_rtvs[2] = {
                provenanceRtv_[0].Get(), provenanceRtv_[1].Get()
            };
            ctx->OMSetRenderTargets(2, provenance_rtvs, nullptr);
            set_viewport(ctx, y_w, y_h);
            ctx->PSSetShader(psProvenance_.Get(), nullptr, 0);
            ctx->Draw(3, 0);
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
        }
        ID3D11ShaderResourceView* provenance[2] = {
            provenance_ready ? provenanceSrv_[0].Get() : nullptr,
            provenance_ready ? provenanceSrv_[1].Get() : nullptr
        };
        lab_outputs_valid_ = stereo_lab_->process(
            device_.Get(), ctx, vs_.Get(), sampler_.Get(), raw, src,
            provenance, y_w, y_h, c_w, c_h, plane_fmt,
            cb.plane_scale, cb.max_disp, cb.comfort_enabled != 0,
            cb.comfort_soft_disp, cb.comfort_hard_disp, true, lab_err);
        if (lab_outputs_valid_) {
            ID3D11ShaderResourceView* const* corrected =
                stereo_lab_->output_srvs();
            for (int i = 0; i < kNumOut; ++i) out_srv_[i] = corrected[i];
            // Share only the six finished planes. Provenance, plate updates
            // and all diagnostic colours remain in the producer's result.
            if (pair_lock.owns_lock() && share_lab && !pair_->key.compatible(request)) {
                CP<ID3D11Texture2D> final_planes[kNumOut];
                for (int i = 0; i < kNumOut; ++i)
                    final_planes[i] = stereo_lab_->output_texture(i);
                if (pair_->transfer(device_.Get(), ctx, final_planes, request, true)) {
                    pair_->lab_status = stereo_lab_->status_suffix();
                    pair_mode_ = "publish";
                } else {
                    pair_mode_ = "fallback";
                }
            }
        }
    }
    outputs_valid_ = true;
    return true;
}

ID3D11ShaderResourceView* const* Synth3D::output_srvs() const { return out_srv_; }
bool Synth3D::outputs_valid() const { return outputs_valid_; }

bool Synth3D::set_test_depth(const uint16_t* q16_or_null, size_t count) {
    return set_test_geometry(
        q16_or_null, nullptr, nullptr, nullptr, count);
}

bool Synth3D::set_test_geometry(const uint16_t* depth,
                                const uint16_t* owned,
                                const uint16_t* safety,
                                const uint16_t* ownership,
                                size_t count) {
    if (!depth) { test_armed_ = false; return true; }
    const size_t n = static_cast<size_t>(grid_width_) * grid_height_;
    // A map that is not exactly this grid is refused rather than read to n
    // elements (over-read on a smaller buffer) or cropped to n (a silently
    // wrong warp on a larger one). The grid moves with the depth preset, so
    // this mismatch is reachable from a plain caller, not just from a bug.
    if (count != n) return false;
    test_geometry_.resize(SharedDepthService::kGeometryChannels * n);
    for (size_t i = 0; i < n; ++i) {
        const size_t out = SharedDepthService::kGeometryChannels * i;
        const float raw_depth = depth[i] / 65535.0f;
        const float owned_depth = owned ? owned[i] / 65535.0f : raw_depth;
        const float safe = safety ? safety[i] / 65535.0f : 1.0f;
        const float repair = ownership ? ownership[i] / 65535.0f : 0.0f;
        const float effective_depth = raw_depth +
            repair * (owned_depth - raw_depth);
        const float effective_safety = (std::min)(
            1.0f, safe + 0.72f * repair);
        test_geometry_[out + 0] = static_cast<uint16_t>(
            effective_depth * 65535.0f + 0.5f);
        test_geometry_[out + 1] = static_cast<uint16_t>(
            effective_safety * 65535.0f + 0.5f);
        // Identity transport at full reliability: the test bench is a static
        // camera by construction, so the plate transports in place.
        test_geometry_[out + 2] = 32768;
        test_geometry_[out + 3] = 32768;
        test_geometry_[out + 4] = 65535;
        test_geometry_[out + 5] = 0;
    }
    test_armed_  = true;
    depth_dirty_ = true;
    return true;
}

// The renderer's matte texture layout, computed from a human alpha matte and
// its optional local reliability. A function of its own since 2026-12-04: the
// player computes it once per matte, off the interface thread, and hands the
// result to every renderer (set_packed_matte); set_test_matte calls it too, so
// both paths upload the same bytes. `out_rgba` receives 4 * width * height
// bytes, every one of them written.
void Synth3D::pack_human_matte(const uint8_t* alpha, uint32_t width,
                               uint32_t height,
                               const uint8_t* reliability_or_null,
                               uint8_t* out_rgba) {
    // R keeps network alpha. G is a genuinely independent horizontal distance
    // to the boundary of HUMAN SUPPORT (effective alpha > 4), not to every
    // fractional-alpha texel. The old definition seeded all 5..250 values and
    // therefore reported distance=0 throughout broad translucent hair regions
    // inside a close-up, turning them into blanket disparity contours.
    // B keeps CURRENT-frame local registration reliability. It is deliberately
    // independent of the scalar tracker score: a globally good transport can
    // still have no correspondence in the newly uncovered strip behind a
    // moving actor. A is effective coverage (alpha * reliability), computed
    // from the same integer samples used to seed G. The shader can therefore
    // consume raw coverage, distance, reliability and trusted ownership as
    // four independent fields without reconstructing subtly different masks.
    std::vector<uint16_t> distance(width, 255);
    std::vector<uint8_t> effective_alpha(width, 0);
    const bool legacy_distance = matte_legacy_distance_requested();
    if (!legacy_distance) {
        // The current definition, written for speed (2026-12-04). The player
        // now runs this once per matte on its preparation thread, where every
        // millisecond is taken from the time left before the frame is due.
        // Texel for texel the result of the general loop below, which stays
        // as the reference and as the only path of the legacy definition:
        //  - a seed is a texel whose support (effective alpha > 4) differs
        //    from a horizontal neighbour's: `step[x]` compares x with x - 1,
        //    and x is a seed when step[x] or step[x + 1] is set;
        //  - min(255, x - last seed) is a counter that restarts at a seed,
        //    read through a ceiling of 255, in each direction (the counter
        //    itself is left to run: the ceiling stays out of its chain);
        //  - a row without any seed has distance 255 everywhere.
        // The four channels of a texel are stored at once, lowest byte first
        // (every Windows target of this renderer is little-endian).
        if (width == 0 || height == 0) return;
        std::vector<uint8_t> step_store(static_cast<size_t>(width) + 1, 0);
        std::vector<uint8_t> seed_store(width, 0);
        std::vector<uint8_t> left_store(width, 255);
        uint8_t* const eff = effective_alpha.data();
        uint8_t* const step = step_store.data();
        uint8_t* const seed = seed_store.data();
        uint8_t* const left_reach = left_store.data();
        for (uint32_t row = 0; row < height; ++row) {
            const size_t row_offset = static_cast<size_t>(row) * width;
            const uint8_t* const src = alpha + row_offset;
            const uint8_t* const rel = reliability_or_null
                ? reliability_or_null + row_offset : nullptr;
            if (rel) {
                for (uint32_t x = 0; x < width; ++x) {
                    eff[x] = static_cast<uint8_t>(
                        (static_cast<uint32_t>(src[x]) * rel[x] + 127u) / 255u);
                }
            } else {
                for (uint32_t x = 0; x < width; ++x) {
                    eff[x] = static_cast<uint8_t>(
                        (static_cast<uint32_t>(src[x]) * 255u + 127u) / 255u);
                }
            }
            step[0] = 0;
            step[width] = 0;
            for (uint32_t x = 1; x < width; ++x) {
                step[x] = static_cast<uint8_t>(
                    (eff[x] > 4 ? 1 : 0) ^ (eff[x - 1] > 4 ? 1 : 0));
            }
            uint32_t any = 0;
            for (uint32_t x = 0; x < width; ++x) {
                const uint8_t either = static_cast<uint8_t>(
                    step[x] | step[x + 1]);
                seed[x] = either;
                any |= either;
            }
            uint8_t* __restrict const out = out_rgba + 4 * row_offset;
            if (!any) {
                for (uint32_t x = 0; x < width; ++x) {
                    const uint32_t texel = static_cast<uint32_t>(src[x])
                        | (255u << 8)
                        | (static_cast<uint32_t>(rel ? rel[x] : 255u) << 16)
                        | (static_cast<uint32_t>(eff[x]) << 24);
                    std::memcpy(out + 4 * static_cast<size_t>(x), &texel, 4);
                }
                continue;
            }
            uint32_t run = 255;
            for (uint32_t x = 0; x < width; ++x) {
                // seed[x] - 1 is all ones off a seed and zero on one.
                run = (run + 1u) & (static_cast<uint32_t>(seed[x]) - 1u);
                left_reach[x] = static_cast<uint8_t>(run < 255u ? run : 255u);
            }
            run = 255;
            for (uint32_t rx = width; rx-- > 0;) {
                run = (run + 1u) & (static_cast<uint32_t>(seed[rx]) - 1u);
                const uint32_t right = run < 255u ? run : 255u;
                const uint32_t left = left_reach[rx];
                const uint32_t texel = static_cast<uint32_t>(src[rx])
                    | ((left < right ? left : right) << 8)
                    | (static_cast<uint32_t>(rel ? rel[rx] : 255u) << 16)
                    | (static_cast<uint32_t>(eff[rx]) << 24);
                std::memcpy(out + 4 * static_cast<size_t>(rx), &texel, 4);
            }
        }
        return;
    }
    for (uint32_t row = 0; row < height; ++row) {
        const uint8_t* src = alpha + static_cast<size_t>(row) * width;
        const size_t row_offset = static_cast<size_t>(row) * width;
        for (uint32_t x = 0; x < width; ++x) {
            const uint8_t reliability = reliability_or_null
                ? reliability_or_null[row_offset + x] : 255u;
            effective_alpha[x] = static_cast<uint8_t>(
                (static_cast<uint32_t>(src[x]) * reliability + 127u) / 255u);
        }
        int last = -65536;
        for (uint32_t x = 0; x < width; ++x) {
            const int a = effective_alpha[x];
            const bool support = a > 4;
            const bool fractional = a > 4 && a < 251;
            const bool left_step = x > 0 && (legacy_distance
                ? std::abs(a - static_cast<int>(effective_alpha[x - 1])) > 10
                : support != (effective_alpha[x - 1] > 4));
            const bool right_step = x + 1 < width && (legacy_distance
                ? std::abs(a - static_cast<int>(effective_alpha[x + 1])) > 10
                : support != (effective_alpha[x + 1] > 4));
            if ((legacy_distance && fractional) || left_step || right_step)
                last = static_cast<int>(x);
            distance[x] = static_cast<uint16_t>((std::min)(
                255, static_cast<int>(x) - last));
        }
        int next = 65536;
        for (uint32_t rx = width; rx-- > 0;) {
            const int a = effective_alpha[rx];
            const bool support = a > 4;
            const bool fractional = a > 4 && a < 251;
            const bool left_step = rx > 0 && (legacy_distance
                ? std::abs(a - static_cast<int>(effective_alpha[rx - 1])) > 10
                : support != (effective_alpha[rx - 1] > 4));
            const bool right_step = rx + 1 < width && (legacy_distance
                ? std::abs(a - static_cast<int>(effective_alpha[rx + 1])) > 10
                : support != (effective_alpha[rx + 1] > 4));
            if ((legacy_distance && fractional) || left_step || right_step)
                next = static_cast<int>(rx);
            distance[rx] = static_cast<uint16_t>((std::min)(
                static_cast<int>(distance[rx]),
                (std::min)(255, next - static_cast<int>(rx))));
        }
        for (uint32_t x = 0; x < width; ++x) {
            const size_t source_index = static_cast<size_t>(row) * width + x;
            const size_t out = 4 * source_index;
            out_rgba[out] = src[x];
            out_rgba[out + 1] = static_cast<uint8_t>(distance[x]);
            out_rgba[out + 2] = reliability_or_null
                ? reliability_or_null[source_index] : 255u;
            out_rgba[out + 3] = effective_alpha[x];
        }
    }
}

bool Synth3D::set_test_matte(const uint8_t* alpha_or_null,
                             uint32_t width, uint32_t height,
                             size_t count, int mode,
                             const uint8_t* reliability_or_null,
                             size_t reliability_count) {
    if (!alpha_or_null) {
        test_matte_.clear();
        matte_width_ = matte_height_ = 0;
        matte_mode_ = 0;
        matte_armed_ = false;
        matte_dirty_ = false;
        return true;
    }
    if (mode < 1 || mode > 2 || width == 0 || height == 0 ||
        width > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
        height > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) {
        return false;
    }
    const size_t expected = static_cast<size_t>(width) * height;
    if (count != expected) return false;
    if (reliability_or_null && reliability_count != expected) return false;

    test_matte_.assign(4 * expected, 0);
    pack_human_matte(alpha_or_null, width, height, reliability_or_null,
                     test_matte_.data());
    matte_width_ = width;
    matte_height_ = height;
    matte_mode_ = mode;
    matte_armed_ = true;
    matte_dirty_ = true;
    return true;
}

// A matte already in the texture layout (pack_human_matte), as computed by
// the player off the interface thread. Same validation and same state as
// set_test_matte; only the copy is left to do here.
bool Synth3D::set_packed_matte(const uint8_t* rgba, uint32_t width,
                               uint32_t height, size_t count, int mode) {
    if (!rgba || mode < 1 || mode > 2 || width == 0 || height == 0 ||
        width > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
        height > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) {
        return false;
    }
    const size_t expected = static_cast<size_t>(width) * height;
    if (count != expected) return false;
    test_matte_.assign(rgba, rgba + 4 * expected);
    matte_width_ = width;
    matte_height_ = height;
    matte_mode_ = mode;
    matte_armed_ = true;
    matte_dirty_ = true;
    return true;
}

bool Synth3D::read_plate(ID3D11DeviceContext* ctx, std::vector<uint8_t>& out,
                         uint32_t& w, uint32_t& h, std::string& err) {
    out.clear(); w = 0; h = 0;
    if (!ctx || !device_) { err = "read_plate: synth3d not started"; return false; }
    if (!plateTex_[plate_read_] || !plate_valid_) {
        err = "read_plate: no plate accumulated (temporal_fill off?)";
        return false;
    }
    const uint32_t pw = static_cast<uint32_t>(grid_width_);
    const uint32_t ph = static_cast<uint32_t>(grid_height_);
    if (!plateReadTex_) {
        D3D11_TEXTURE2D_DESC td = {};
        td.Width            = pw;
        td.Height           = ph;
        td.MipLevels        = 1;
        td.ArraySize        = 1;
        td.Format           = DXGI_FORMAT_R16G16B16A16_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage            = D3D11_USAGE_STAGING;
        td.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;
        if (FAILED(device_->CreateTexture2D(&td, nullptr, &plateReadTex_))) {
            err = "read_plate: CreateTexture2D(staging) failed"; return false;
        }
    }
    ctx->CopyResource(plateReadTex_.Get(), plateTex_[plate_read_].Get());
    D3D11_MAPPED_SUBRESOURCE m = {};
    // DEBUG PATH ONLY: blocking map, same contract as read_plane.
    if (FAILED(ctx->Map(plateReadTex_.Get(), 0, D3D11_MAP_READ, 0, &m))) {
        err = "read_plate: Map failed"; return false;
    }
    out.resize(static_cast<size_t>(pw) * ph * 8u);
    const auto* base = static_cast<const uint8_t*>(m.pData);
    for (uint32_t r = 0; r < ph; ++r)
        std::memcpy(out.data() + static_cast<size_t>(r) * pw * 8u,
                    base + static_cast<size_t>(r) * m.RowPitch, pw * 8u);
    ctx->Unmap(plateReadTex_.Get(), 0);
    w = pw; h = ph;
    return true;
}

bool Synth3D::read_plane(ID3D11DeviceContext* ctx, int slot, std::vector<uint8_t>& out,
                         uint32_t& w, uint32_t& h, uint32_t& bpp, std::string& err) {
    out.clear(); w = 0; h = 0; bpp = 0;
    if (!ctx || !device_) { err = "read_plane: synth3d not started"; return false; }
    const bool is_provenance = slot == 6 || slot == 7;
    const bool is_geometry = slot == 8;
    const bool is_surface = slot == 9;
    const bool is_transport = slot == 10;
    const bool is_matte = slot == 11;
    const bool is_prep = slot == 12;   // depth-model input, plan 2026-12-06
    ID3D11Texture2D* diagnostic_texture = nullptr;
    DXGI_FORMAT read_format = plane_fmt_;
    uint32_t pb = (plane_fmt_ == DXGI_FORMAT_R16_UNORM) ? 2u : 1u;
    if (is_provenance) {
        diagnostic_texture = provenanceTex_[slot - 6].Get();
        read_format = DXGI_FORMAT_R32_UINT;
        pb = 4u;
    } else if (is_geometry) {
        diagnostic_texture = depthTex_.Get();
        read_format = DXGI_FORMAT_R16G16_UNORM;
        pb = 4u;
    } else if (is_surface) {
        diagnostic_texture = ownerSurfaceTex_.Get();
        read_format = DXGI_FORMAT_R16G16B16A16_UNORM;
        pb = 8u;
    } else if (is_transport) {
        diagnostic_texture = transportTex_.Get();
        read_format = DXGI_FORMAT_R16G16B16A16_UNORM;
        pb = 8u;
    } else if (is_matte) {
        diagnostic_texture = matteTex_.Get();
        read_format = DXGI_FORMAT_R8G8B8A8_UNORM;
        pb = 4u;
    } else if (is_prep) {
        diagnostic_texture = prepTex_.Get();
        read_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        pb = 16u;
    }
    if (slot < 0 || slot > 12 ||
        (slot >= 6 ? !diagnostic_texture : !warpTex_[slot])) {
        err = "read_plane: bad/unavailable slot"; return false;
    }
    const bool is_grid = is_geometry || is_surface || is_transport || is_prep;
    const bool isLuma = is_provenance || slot == 0 || slot == 3;
    const uint32_t pw = is_matte ? matte_width_ :
        (is_grid ? static_cast<uint32_t>(grid_width_)
                 : (isLuma ? y_w_ : c_w_));
    const uint32_t ph = is_matte ? matte_height_ :
        (is_grid ? static_cast<uint32_t>(grid_height_)
                 : (isLuma ? y_h_ : c_h_));
    if (!pw || !ph) { err = "read_plane: no output produced yet"; return false; }

    if (!readTex_ || read_w_ != pw || read_h_ != ph || read_fmt_ != read_format) {
        readTex_.Reset();
        D3D11_TEXTURE2D_DESC td = {};
        td.Width            = pw;
        td.Height           = ph;
        td.MipLevels        = 1;
        td.ArraySize        = 1;
        td.Format           = read_format;
        td.SampleDesc.Count = 1;
        td.Usage            = D3D11_USAGE_STAGING;
        td.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;
        if (FAILED(device_->CreateTexture2D(&td, nullptr, &readTex_))) {
            err = "read_plane: CreateTexture2D(staging) failed"; return false;
        }
        read_w_ = pw; read_h_ = ph; read_fmt_ = read_format;
    }

    ID3D11Texture2D* final_texture = slot >= 6
        ? diagnostic_texture
        : (lab_outputs_valid_ && stereo_lab_
               ? stereo_lab_->output_texture(slot) : warpTex_[slot].Get());
    if (!final_texture) { err = "read_plane: final output unavailable"; return false; }
    ctx->CopyResource(readTex_.Get(), final_texture);
    D3D11_MAPPED_SUBRESOURCE m = {};
    // DEBUG PATH ONLY (tests / probes): a BLOCKING map is acceptable here because this
    // is never called from the playback path — unlike drain_readback's DO_NOT_WAIT.
    if (FAILED(ctx->Map(readTex_.Get(), 0, D3D11_MAP_READ, 0, &m))) {
        err = "read_plane: Map failed"; return false;
    }
    out.resize(static_cast<size_t>(pw) * ph * pb);
    const auto* base = static_cast<const uint8_t*>(m.pData);
    for (uint32_t r = 0; r < ph; ++r)
        std::memcpy(out.data() + static_cast<size_t>(r) * pw * pb,
                    base + static_cast<size_t>(r) * m.RowPitch,
                    static_cast<size_t>(pw) * pb);
    ctx->Unmap(readTex_.Get(), 0);
    w = pw; h = ph; bpp = pb;
    return true;
}

// ---------------------------------------------------------------------------
// Lifecycle + status
// ---------------------------------------------------------------------------
void Synth3D::set_params(const Synth3DParams& p) {
    // Live warp parameters only. A model/runtime change is handled by start()
    // because it selects a different shared service key.
    params_.enabled     = p.enabled;
    params_.strength_pct = p.strength_pct;
    params_.convergence = p.convergence;
    params_.auto_convergence = p.auto_convergence;
    params_.temporal_fill = p.temporal_fill;
    params_.stereo_lab = p.stereo_lab;
    params_.comfort_enabled = p.comfort_enabled;
    params_.comfort_soft_pct = p.comfort_soft_pct;
    params_.comfort_hard_pct = p.comfort_hard_pct;
    params_.comfort_apply = p.comfort_apply;
    params_.depth_view  = p.depth_view;
    params_.diagnostics = p.diagnostics;
    params_.crop_top     = p.crop_top;
    params_.crop_bottom  = p.crop_bottom;
}

bool Synth3D::start(ID3D11Device* dev, const Synth3DParams& p, std::string& err) {
    err.clear();
    local_error_.clear();
    if (!dev) { err = "synth3d start: null device"; return false; }
    if (device_ && device_.Get() != dev) {
        // The renderer was re-initialized on a new device: detach this surface
        // and drop only its device-local resources. The shared model stays warm.
        request_stop();
        release_gpu();
    }
    device_ = dev;

    // The grid is part of the source identity. Explicit rectangular dimensions
    // win; side preserves every square-era caller unchanged.
    const int requested_width =
        (p.grid_width > 0 && p.grid_height > 0)
            ? p.grid_width
            : (p.side > 0 ? p.side : SharedDepthService::kDefaultSide);
    const int requested_height =
        (p.grid_width > 0 && p.grid_height > 0)
            ? p.grid_height
            : requested_width;
    const bool same_source =
        p.offline == params_.offline && p.model_path == params_.model_path && p.ort_dir == params_.ort_dir &&
        requested_width == grid_width_ && requested_height == grid_height_;
    const bool source_is_live =
        (service_attached_ && depth_service_) ||
        (p.model_path.empty() && !depth_service_);
    if (params_.enabled && same_source && source_is_live) {
        set_params(p);
        return true;
    }

    request_stop();
    params_ = p;

    if (!p.model_path.empty()) {
        depth_service_ = SharedDepthService::acquire_attached(
            p.model_path, p.ort_dir, requested_width, requested_height,
            client_id_, p.offline);
        service_attached_ = true;
    }
    // An attached service is the authority on the grid (acquire() normalizes
    // it); without one the requested value stands so the test bypass and the
    // status line still describe a definite resolution.
    const int new_width =
        depth_service_ ? depth_service_->width() : requested_width;
    const int new_height =
        depth_service_ ? depth_service_->height() : requested_height;
    if (new_width != grid_width_ || new_height != grid_height_) {
        grid_width_ = new_width;
        grid_height_ = new_height;
        release_depth_grid();
        test_armed_ = false;   // the armed map belongs to the previous grid
    }
    params_.side = grid_width_;
    params_.grid_width = grid_width_;
    params_.grid_height = grid_height_;
    const size_t n = static_cast<size_t>(grid_width_) * grid_height_;
    in_scratch_.assign(3 * n, 0.0f);
    aspect_luma_scratch_.assign(n, 0.0f);
    depth_sequence_ = 0;
    depth_video_ms_ = -1.0;
    depth_edge_speed_ = -1.0f;
    depth_valid_ = false;
    safety_history_valid_ = false;
    depth_dirty_ = test_armed_;
    // An empty path is valid for renderer tests: synth3d_set_test_depth()
    // supplies the map and no ORT service is needed.
    return true;
}

void Synth3D::request_stop() {
    pair_.reset();
    if (depth_service_ && service_attached_)
        SharedDepthService::detach_and_release(depth_service_, client_id_);
    service_attached_ = false;
    // Epochs are local to a service. A replacement model on the same grid
    // can have the same epoch and reuse the staging textures. Force the
    // first render to discard pending copies from the previous timeline.
    input_epoch_ = 0;
    // acquire_attached() and service_attached_ are assigned together, so the
    // branch above always moves a non-null service to the reaper.
    outputs_valid_ = false;
    depth_valid_ = false;
    depth_sequence_ = 0;
    depth_video_ms_ = -1.0;
    depth_edge_speed_ = -1.0f;
    plate_valid_ = false;
    safety_history_valid_ = false;
    plate_snap_seen_ = -1;
    plate_cut_seen_ms_ = -1.0;
    lab_outputs_valid_ = false;
    shared_lab_status_.clear();
    clear_lookahead();
    if (stereo_lab_) stereo_lab_->reset_epoch();
    params_.enabled = false;
    local_error_.clear();
}

void Synth3D::join_worker() {
    // Kept for the NativeRenderer lifecycle contract. SharedDepthService owns
    // the worker and its registry reaper owns teardown, so a renderer has
    // nothing to join.
}

void Synth3D::stop() {
    request_stop();
}

void Synth3D::notify_seek() {
    // The service snap arrives only when its worker consumes the first
    // post-seek observation. Purge renderer-local temporal RGB immediately;
    // a seek is a shot discontinuity even before that asynchronous roundtrip.
    plate_valid_ = false;
    safety_history_valid_ = false;
    plate_cut_seen_ms_ = -1.0;
    lab_outputs_valid_ = false;
    shared_lab_status_.clear();
    clear_lookahead();
    if (stereo_lab_) stereo_lab_->reset_epoch();
    if (depth_service_) depth_service_->notify_seek();
}

void Synth3D::set_lookahead_advisory(double cut_in_ms, double storm_in_ms,
                                     double cut_pts_ms) {
    if (depth_service_)
        depth_service_->set_lookahead_advisory(
            cut_in_ms, storm_in_ms, cut_pts_ms);
}

void Synth3D::set_motion_hints(double pts_ms, double frame_ms,
                               int blocks_w, int blocks_h,
                               int source_width, int source_height,
                               std::vector<int16_t>&& mv_xy,
                               std::vector<uint8_t>&& valid) {
    if (depth_service_)
        depth_service_->note_motion_hints(
            pts_ms, frame_ms, blocks_w, blocks_h,
            source_width, source_height,
            std::move(mv_xy), std::move(valid));
}

void Synth3D::set_ramp_ms(float ramp_ms) {
    ramp_ms_ = ramp_ms;
}

std::string Synth3D::status() const {
    const std::string lab_suffix =
        !shared_lab_status_.empty() ? shared_lab_status_ :
        params_.stereo_lab && stereo_lab_ && !layers_active_
            ? stereo_lab_->status_suffix()
            : " lab=off lab_mean=0.000 lab_p95=0.000 "
              "lab_asym=0.000 lab_px=0.0 lab_edge_px=0.0 "
              "lab_edge_p95=0.000 comfort_hit_pct=0.0 "
              "comfort_loss_mean_px=0.00 comfort_loss_p95_px=0.00 "
              "pair=off pair_grid=0x0";
    char comfort_buf[160] = {};
    // comfort=calibrated means the envelope is actually projecting disparity;
    // a carried-but-bypassed envelope reports comfort=off (ruling 2026-08-09).
    const bool comfort_valid = params_.comfort_apply &&
        params_.comfort_enabled &&
        params_.comfort_soft_pct >= 0.0f &&
        params_.comfort_hard_pct > params_.comfort_soft_pct;
    std::snprintf(
        comfort_buf, sizeof(comfort_buf),
        " comfort=%s comfort_soft_pct=%.4f comfort_hard_pct=%.4f",
        comfort_valid ? "calibrated" : "off",
        comfort_valid ? params_.comfort_soft_pct : 0.0f,
        comfort_valid ? params_.comfort_hard_pct : 0.0f);
    const std::string render_mode =
        (lab_outputs_valid_ || !shared_lab_status_.empty()) && params_.stereo_lab
            ? "v521c+lab" : "v521c";
    char lookahead_buf[128] = {};
    std::snprintf(
        lookahead_buf, sizeof(lookahead_buf),
        " lookahead=%s la_frames=%llu la_rejects=%llu",
        lookaheadFrames_ > 0 ? "live" : "off",
        static_cast<unsigned long long>(lookaheadFrames_),
        static_cast<unsigned long long>(lookaheadRejects_));
    char timing[512] = {};
    const double gap = !test_armed_ && depth_valid_ && presented_ms_ >= 0.0 &&
        depth_video_ms_ >= 0.0 ? presented_ms_ - depth_video_ms_ : -1.0;
    std::snprintf(timing, sizeof(timing),
        " depth_pts_ms=%.3f pts_gap_ms=%.3f lead_ms=%.3f depth_seq=%llu flat_copy=%d ready_pts_ms=%.3f"
        " lead_owner=%d cut_gain=%.4f snap_pts=%.3f conv=%.4f face_model=%d face=%d face_ms=%.3f face_score=%.4f face_z=%.4f face_lock=%d",
        depth_video_ms_, gap, capture_ms_ - presented_ms_,
        static_cast<unsigned long long>(depth_sequence_), flat_copy_ ? 1 : 0,
        depth_service_ ? depth_service_->latest_pts() : -1.0,
        depth_service_ && depth_service_->owns_input(client_id_) ? 1 : 0,
        cut_gain_, map_snap_ms_, params_.auto_convergence ? map_convergence_ : params_.convergence,
        face_model_, depth_valid_ && face_score_ > 0 ? 1 : 0, face_ms_,
        face_score_, face_z_, face_tracked_ ? 1 : 0);
    const std::string final_suffix =
        std::string(timing) + " pair_gpu=" + pair_mode_ +
        " pair_reused=" + std::to_string(shared_reads_) +
        " render=" + render_mode +
        " layers=" + std::string(layers_active_ ? "on" : "off") +
        " valve=" + std::string(
            (safety_valve_local_ && depthLowSrv_) ? "local" : "screen") +
        (matte_geometry_decoupled_requested()
             ? " matte_geom=independent" : " matte_geom=legacy-crush") +
        (matte_geometry_decoupled_requested() &&
                 human_closeup_coherence_requested()
             ? " face_coherence=on" : " face_coherence=off") +
        lab_suffix + comfort_buf + lookahead_buf;
    if (!local_error_.empty()) {
        char buf[640] = {};
        std::snprintf(
            buf, sizeof(buf),
            "state=error provider=renderer side=%d fps=0.0 "
            "flow_ms=0.0 infer_ms=0.0 stab_ms=0.0 obs_ms=0.0 guard_ms=0.0 "
            "reproj_ms=0.0 step_ms=0.0 realign_ms=0.0 owner_ms=0.0 "
            "owner_local_ms=0.0 owner_prop_ms=0.0 pack_ms=0.0 owner_gpu=0 "
            "source_ms=120.0 "
            "update_ms=120.0 age_ms=-1 clients=%d cuts=0 motion=0.000 "
            "alpha=0.000 stable=0.000 history=1.00 scene=0.000 "
            "crop=0:0:0:0 crop_conf=0.00 crop_ready=0 grid=%dx%d "
            "instance=%llu err=%s",
            grid_width_, depth_service_ ? depth_service_->client_count() : 0,
            grid_width_, grid_height_,
            static_cast<unsigned long long>(
                depth_service_ ? depth_service_->instance_id() : 0),
            local_error_.c_str());
        return std::string(buf) + final_suffix;
    }
    // Tap accounting lives in the SHARED service, not here: leader election
    // means only one of the N surfaces ever feeds it, and it is not the one the
    // player polls -- per-client counters read 0 on the surface being read.
    if (depth_service_) return depth_service_->status() + final_suffix;
    if (test_armed_) {
        // The bypass has no service, but it does drive a real grid: report the
        // one its map and textures are sized for. Every other field is the
        // "no worker" constant set, as in the off line below.
        char buf[512] = {};
        std::snprintf(
            buf, sizeof(buf),
            "state=running provider=test side=%d fps=0.0 "
            "flow_ms=0.0 infer_ms=0.0 "
            "stab_ms=0.0 obs_ms=0.0 guard_ms=0.0 reproj_ms=0.0 step_ms=0.0 "
            "realign_ms=0.0 owner_ms=0.0 owner_local_ms=0.0 "
            "owner_prop_ms=0.0 pack_ms=0.0 owner_gpu=0 source_ms=120.0 "
            "update_ms=120.0 age_ms=0 clients=1 "
            "cuts=0 motion=0.000 alpha=1.000 stable=0.000 history=1.00 "
            "scene=0.000 crop=0:0:0:0 crop_conf=0.00 crop_ready=0 "
            "grid=%dx%d instance=0 err=-",
            grid_width_, grid_width_, grid_height_);
        return std::string(buf) + final_suffix;
    }
    // Byte-identical to NativeRenderer::synth3d_status()'s kOff -- nothing is
    // attached, so there is no grid to report and side= reads 0. Any field
    // added to one of these two lines MUST be added to the other.
    return std::string(
           "state=off provider=none side=0 fps=0.0 flow_ms=0.0 infer_ms=0.0 "
           "stab_ms=0.0 obs_ms=0.0 guard_ms=0.0 reproj_ms=0.0 step_ms=0.0 "
           "realign_ms=0.0 owner_ms=0.0 owner_local_ms=0.0 "
           "owner_prop_ms=0.0 pack_ms=0.0 owner_gpu=0 source_ms=120.0 "
           "update_ms=120.0 age_ms=-1 clients=0 "
           "cuts=0 motion=0.000 alpha=0.000 stable=0.000 history=1.00 "
           "scene=0.000 crop=0:0:0:0 crop_conf=0.00 crop_ready=0 "
           "grid=0x0 instance=0 err=-") + final_suffix;
}

#endif // SYLC_NATIVE_RENDERER
