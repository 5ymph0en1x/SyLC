// sylc_nvenc_mvhevc — two-view (MV-HEVC) Main 10 encoder for SyLC's export,
// on NVIDIA NVENC. Same contract as the x265 the export already drives:
//
//   stdin : side-by-side canvas, 2W x H, I420 10-bit little-endian, values
//           0..1023 in the low bits (ffmpeg's yuv420p10le); left view | right view
//   out   : raw HEVC elementary stream, base layer = left (view 0),
//           layer 1 = right (view 1), closed GOP, IDR every --keyint pictures
//
//   sylc_nvenc_mvhevc --probe
//       exit 0 and "MVHEVC10 OK" when a Main 10 two-view session really
//       initialises on this machine; exit 2 and the reason otherwise.
//   sylc_nvenc_mvhevc --width W --height H --fps N/D --output out.hevc
//       [--preset quality|fast] [--cq Q] [--keyint K]
//       [--primaries P --transfer T --matrix M] (CICP codes) [--range limited|full]
//       [--master-display "G(x,y)B(x,y)R(x,y)WP(x,y)L(max,min)"] [--max-cll C,F]
//
// Exit codes: 0 ok, 1 usage, 2 NVENC unavailable, 3 truncated input,
// 4 NVENC error, 5 output error. NVENC is loaded from the driver
// (nvEncodeAPI64.dll); only the MIT nv-codec-headers are compiled in.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <fcntl.h>
#include <io.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "nvEncodeAPI.h"

namespace {

typedef NVENCSTATUS (NVENCAPI *PFN_Create)(NV_ENCODE_API_FUNCTION_LIST*);

NV_ENCODE_API_FUNCTION_LIST fl;
void* enc = nullptr;
HMODULE dll = nullptr;
ID3D11Device* dev = nullptr;
ID3D11DeviceContext* ctx = nullptr;

struct Options {
    bool probe = false;
    uint32_t width = 0, height = 0, fps_num = 24000, fps_den = 1001;
    std::string output, preset = "quality";
    int cq = -1, keyint = 48;
    int primaries = 9, transfer = 16, matrix = 9;
    bool full_range = false;
    bool have_md = false;
    MASTERING_DISPLAY_INFO md{};
    bool have_cll = false;
    CONTENT_LIGHT_LEVEL cll{};
};

int nv_fail(const char* where, NVENCSTATUS s, int code = 4) {
    const char* d = (enc && fl.nvEncGetLastErrorString) ? fl.nvEncGetLastErrorString(enc) : "";
    fprintf(stderr, "NVENC error in %s: status %d (%s)\n", where, (int)s, d ? d : "");
    return code;
}

bool parse_master_display(const char* s, MASTERING_DISPLAY_INFO& md) {
    unsigned gx, gy, bx, by, rx, ry, wx, wy, lmax, lmin;
    if (sscanf(s, "G(%u,%u)B(%u,%u)R(%u,%u)WP(%u,%u)L(%u,%u)",
               &gx, &gy, &bx, &by, &rx, &ry, &wx, &wy, &lmax, &lmin) != 10)
        return false;
    md.g = {(uint16_t)gx, (uint16_t)gy};
    md.b = {(uint16_t)bx, (uint16_t)by};
    md.r = {(uint16_t)rx, (uint16_t)ry};
    md.whitePoint = {(uint16_t)wx, (uint16_t)wy};
    md.maxLuma = lmax;
    md.minLuma = lmin;
    return true;
}

int parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value after %s\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "--probe") o.probe = true;
        else if (a == "--width") o.width = (uint32_t)atoi(next());
        else if (a == "--height") o.height = (uint32_t)atoi(next());
        else if (a == "--fps") {
            const char* v = next();
            if (sscanf(v, "%u/%u", &o.fps_num, &o.fps_den) != 2) { o.fps_num = (uint32_t)atoi(v); o.fps_den = 1; }
        }
        else if (a == "--output") o.output = next();
        else if (a == "--preset") o.preset = next();
        else if (a == "--cq") o.cq = atoi(next());
        else if (a == "--keyint") o.keyint = atoi(next());
        else if (a == "--primaries") o.primaries = atoi(next());
        else if (a == "--transfer") o.transfer = atoi(next());
        else if (a == "--matrix") o.matrix = atoi(next());
        else if (a == "--range") o.full_range = std::string(next()) == "full";
        else if (a == "--master-display") {
            if (!parse_master_display(next(), o.md)) { fprintf(stderr, "bad --master-display\n"); return 1; }
            o.have_md = true;
        }
        else if (a == "--max-cll") {
            unsigned c = 0, f = 0;
            if (sscanf(next(), "%u,%u", &c, &f) != 2) { fprintf(stderr, "bad --max-cll\n"); return 1; }
            o.cll = {(uint16_t)c, (uint16_t)f};
            o.have_cll = true;
        }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (o.probe) { o.width = 1920; o.height = 1080; return 0; }
    if (!o.width || !o.height || (o.width & 1) || (o.height & 1) || o.output.empty()
        || !o.fps_num || !o.fps_den || o.keyint < 1) {
        fprintf(stderr, "usage: --width W --height H (even) --fps N/D --output out.hevc\n");
        return 1;
    }
    return 0;
}

// The NVIDIA adapter, not whatever adapter is the default one.
IDXGIAdapter1* nvidia_adapter() {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&factory))) return nullptr;
    IDXGIAdapter1* found = nullptr;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        if (d.VendorId == 0x10DE && !found) { found = a; continue; }
        a->Release();
    }
    factory->Release();
    return found;
}

int open_session(std::string& why) {
    dll = LoadLibraryW(L"nvEncodeAPI64.dll");
    if (!dll) { why = "nvEncodeAPI64.dll not found (no NVIDIA driver)"; return 2; }
    auto create = reinterpret_cast<PFN_Create>(GetProcAddress(dll, "NvEncodeAPICreateInstance"));
    if (!create) { why = "NvEncodeAPICreateInstance missing"; return 2; }
    fl = NV_ENCODE_API_FUNCTION_LIST{};
    fl.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    if (create(&fl) != NV_ENC_SUCCESS) { why = "driver too old for NVENC API 13.1"; return 2; }
    IDXGIAdapter1* adapter = nvidia_adapter();
    if (!adapter) { why = "no NVIDIA adapter"; return 2; }
    HRESULT hr = D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0,
                                   D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    adapter->Release();
    if (FAILED(hr)) { why = "D3D11CreateDevice failed on the NVIDIA adapter"; return 2; }
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp{};
    sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sp.deviceType = NV_ENC_DEVICE_TYPE_DIRECTX;
    sp.device = dev;
    sp.apiVersion = NVENCAPI_VERSION;
    NVENCSTATUS s = fl.nvEncOpenEncodeSessionEx(&sp, &enc);
    if (s != NV_ENC_SUCCESS) {
        enc = nullptr;
        why = "nvEncOpenEncodeSessionEx failed (status " + std::to_string((int)s) + ")";
        return 2;
    }
    return 0;
}

int cap(NV_ENC_CAPS c) {
    NV_ENC_CAPS_PARAM p{};
    p.version = NV_ENC_CAPS_PARAM_VER;
    p.capsToQuery = c;
    int v = 0;
    return fl.nvEncGetEncodeCaps(enc, NV_ENC_CODEC_HEVC_GUID, &p, &v) == NV_ENC_SUCCESS ? v : 0;
}

NV_ENC_CONFIG cfg;

int initialize(const Options& o) {
    const bool fast = o.preset == "fast";
    const GUID preset = fast ? NV_ENC_PRESET_P4_GUID : NV_ENC_PRESET_P7_GUID;
    NV_ENC_PRESET_CONFIG pc{};
    pc.version = NV_ENC_PRESET_CONFIG_VER;
    pc.presetCfg.version = NV_ENC_CONFIG_VER;
    NVENCSTATUS s = fl.nvEncGetEncodePresetConfigEx(enc, NV_ENC_CODEC_HEVC_GUID, preset,
                                                    NV_ENC_TUNING_INFO_HIGH_QUALITY, &pc);
    if (s != NV_ENC_SUCCESS) return nv_fail("nvEncGetEncodePresetConfigEx", s);
    cfg = pc.presetCfg;
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.profileGUID = NV_ENC_HEVC_PROFILE_MAIN10_GUID;
    cfg.frameIntervalP = 1;                       // no B-pictures: one output per submit
    cfg.gopLength = (uint32_t)o.keyint;
    cfg.rcParams.enableLookahead = 0;             // MV-HEVC refuses lookahead
    cfg.rcParams.multiPass = NV_ENC_MULTI_PASS_DISABLED;
    cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
    cfg.rcParams.averageBitRate = 0;              // constant-quality VBR
    cfg.rcParams.maxBitRate = 0;
    cfg.rcParams.targetQuality = (uint8_t)(o.cq >= 0 ? o.cq : (fast ? 26 : 22));
    auto& hc = cfg.encodeCodecConfig.hevcConfig;
    hc.idrPeriod = (uint32_t)o.keyint;
    hc.repeatSPSPPS = 1;
    hc.inputBitDepth = NV_ENC_BIT_DEPTH_10;
    hc.outputBitDepth = NV_ENC_BIT_DEPTH_10;
    hc.enableMVHEVC = 1;
    hc.numViews = 2;
    hc.outputHevc3DReferenceDisplayInfo = 1;      // names the eyes (Apple stereo profile, Annex A)
    hc.outputMaxCll = o.have_cll ? 1 : 0;
    hc.outputMasteringDisplay = o.have_md ? 1 : 0;
    hc.tfLevel = NV_ENC_TEMPORAL_FILTER_LEVEL_0;
    auto& vui = hc.hevcVUIParameters;
    vui.videoSignalTypePresentFlag = 1;
    vui.videoFullRangeFlag = o.full_range ? 1 : 0;
    vui.colourDescriptionPresentFlag = 1;
    vui.colourPrimaries = (NV_ENC_VUI_COLOR_PRIMARIES)o.primaries;
    vui.transferCharacteristics = (NV_ENC_VUI_TRANSFER_CHARACTERISTIC)o.transfer;
    vui.colourMatrix = (NV_ENC_VUI_MATRIX_COEFFS)o.matrix;

    NV_ENC_INITIALIZE_PARAMS ip{};
    ip.version = NV_ENC_INITIALIZE_PARAMS_VER;
    ip.encodeGUID = NV_ENC_CODEC_HEVC_GUID;
    ip.presetGUID = preset;
    ip.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    ip.encodeWidth = ip.darWidth = o.width;
    ip.encodeHeight = ip.darHeight = o.height;
    ip.frameRateNum = o.fps_num;
    ip.frameRateDen = o.fps_den;
    ip.enablePTD = 1;
    ip.encodeConfig = &cfg;
    s = fl.nvEncInitializeEncoder(enc, &ip);
    if (s != NV_ENC_SUCCESS) return nv_fail("nvEncInitializeEncoder (Main 10, two views)", s, 2);
    return 0;
}

void close_all() {
    if (enc) { fl.nvEncDestroyEncoder(enc); enc = nullptr; }
    if (ctx) { ctx->Release(); ctx = nullptr; }
    if (dev) { dev->Release(); dev = nullptr; }
    if (dll) { FreeLibrary(dll); dll = nullptr; }
}

bool read_full(uint8_t* p, size_t n, size_t& got) {
    got = 0;
    while (got < n) {
        size_t r = fread(p + got, 1, n - got, stdin);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

// One view of the canvas -> the locked P010 buffer (values to the high bits).
void to_p010(const uint16_t* canvas, uint32_t W, uint32_t H, int view,
             uint8_t* dst, uint32_t pitch) {
    const uint32_t CW = 2 * W;
    for (uint32_t y = 0; y < H; ++y) {
        const uint16_t* s = canvas + (size_t)y * CW + (size_t)view * W;
        uint16_t* d = reinterpret_cast<uint16_t*>(dst + (size_t)y * pitch);
        for (uint32_t x = 0; x < W; ++x) d[x] = (uint16_t)(s[x] << 6);
    }
    const uint16_t* U = canvas + (size_t)CW * H;
    const uint16_t* V = U + (size_t)(CW / 2) * (H / 2);
    uint8_t* uv = dst + (size_t)pitch * H;
    for (uint32_t y = 0; y < H / 2; ++y) {
        const uint16_t* su = U + (size_t)y * (CW / 2) + (size_t)view * (W / 2);
        const uint16_t* sv = V + (size_t)y * (CW / 2) + (size_t)view * (W / 2);
        uint16_t* d = reinterpret_cast<uint16_t*>(uv + (size_t)y * pitch);
        for (uint32_t x = 0; x < W / 2; ++x) {
            d[2 * x] = (uint16_t)(su[x] << 6);
            d[2 * x + 1] = (uint16_t)(sv[x] << 6);
        }
    }
}

int encode(const Options& o) {
    const uint32_t W = o.width, H = o.height;
    FILE* out = fopen(o.output.c_str(), "wb");
    if (!out) { fprintf(stderr, "cannot write %s\n", o.output.c_str()); return 5; }

    NV_ENC_INPUT_PTR in[2];
    for (int v = 0; v < 2; ++v) {
        NV_ENC_CREATE_INPUT_BUFFER cb{};
        cb.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
        cb.width = W;
        cb.height = H;
        cb.bufferFmt = NV_ENC_BUFFER_FORMAT_YUV420_10BIT;
        NVENCSTATUS s = fl.nvEncCreateInputBuffer(enc, &cb);
        if (s != NV_ENC_SUCCESS) return nv_fail("nvEncCreateInputBuffer", s);
        in[v] = cb.inputBuffer;
    }
    const int NB = 8;
    NV_ENC_OUTPUT_PTR bs[NB];
    for (int i = 0; i < NB; ++i) {
        NV_ENC_CREATE_BITSTREAM_BUFFER cb{};
        cb.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        NVENCSTATUS s = fl.nvEncCreateBitstreamBuffer(enc, &cb);
        if (s != NV_ENC_SUCCESS) return nv_fail("nvEncCreateBitstreamBuffer", s);
        bs[i] = cb.bitstreamBuffer;
    }

    // 3D reference displays information: left eye = view 0 (the base layer),
    // right eye = view 1, as the iPhone writes it (with its own view ids).
    HEVC_3D_REFERENCE_DISPLAY_INFO eyes{};
    eyes.precRefDisplayWidth = 31;
    eyes.numRefDisplaysMinus1 = 0;
    eyes.leftViewId[0] = 0;
    eyes.rightViewId[0] = 1;

    const size_t canvas_samples = (size_t)2 * W * H * 3 / 2;
    std::vector<uint16_t> canvas(canvas_samples);
    std::vector<NV_ENC_OUTPUT_PTR> pending;
    int rc = 0;
    auto drain = [&]() -> int {
        for (NV_ENC_OUTPUT_PTR b : pending) {
            NV_ENC_LOCK_BITSTREAM lb{};
            lb.version = NV_ENC_LOCK_BITSTREAM_VER;
            lb.outputBitstream = b;
            NVENCSTATUS s = fl.nvEncLockBitstream(enc, &lb);
            if (s != NV_ENC_SUCCESS) return nv_fail("nvEncLockBitstream", s);
            size_t w = fwrite(lb.bitstreamBufferPtr, 1, lb.bitstreamSizeInBytes, out);
            fl.nvEncUnlockBitstream(enc, b);
            if (w != lb.bitstreamSizeInBytes) { fprintf(stderr, "write failed (disk full?)\n"); return 5; }
        }
        pending.clear();
        return 0;
    };

    int slot = 0;
    uint32_t n = 0;
    for (;; ++n) {
        size_t got = 0;
        if (!read_full(reinterpret_cast<uint8_t*>(canvas.data()), canvas_samples * 2, got)) {
            if (got != 0) {
                fprintf(stderr, "truncated input: %zu of %zu bytes of picture %u\n",
                        got, canvas_samples * 2, n);
                rc = 3;
            }
            break;
        }
        for (int v = 0; v < 2 && rc == 0; ++v) {
            NV_ENC_LOCK_INPUT_BUFFER li{};
            li.version = NV_ENC_LOCK_INPUT_BUFFER_VER;
            li.inputBuffer = in[v];
            NVENCSTATUS s = fl.nvEncLockInputBuffer(enc, &li);
            if (s != NV_ENC_SUCCESS) { rc = nv_fail("nvEncLockInputBuffer", s); break; }
            to_p010(canvas.data(), W, H, v, static_cast<uint8_t*>(li.bufferDataPtr), li.pitch);
            fl.nvEncUnlockInputBuffer(enc, in[v]);

            NV_ENC_PIC_PARAMS pp{};
            pp.version = NV_ENC_PIC_PARAMS_VER;
            pp.inputWidth = W;
            pp.inputHeight = H;
            pp.inputPitch = W;
            pp.inputBuffer = in[v];
            pp.outputBitstream = bs[slot];
            pp.bufferFmt = NV_ENC_BUFFER_FORMAT_YUV420_10BIT;
            pp.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
            pp.inputTimeStamp = n;
            pp.frameIdx = n;
            pp.codecPicParams.hevcPicParams.viewId = (uint32_t)v;
            if (v == 0 && n % (uint32_t)o.keyint == 0) {
                pp.codecPicParams.hevcPicParams.p3DReferenceDisplayInfo = &eyes;
                if (o.have_cll) pp.codecPicParams.hevcPicParams.pMaxCll = const_cast<CONTENT_LIGHT_LEVEL*>(&o.cll);
                if (o.have_md) pp.codecPicParams.hevcPicParams.pMasteringDisplay = const_cast<MASTERING_DISPLAY_INFO*>(&o.md);
            }
            s = fl.nvEncEncodePicture(enc, &pp);
            pending.push_back(bs[slot]);
            slot = (slot + 1) % NB;
            if (s == NV_ENC_SUCCESS) {
                rc = drain();
            } else if (s == NV_ENC_ERR_NEED_MORE_INPUT) {
                if ((int)pending.size() >= NB) { fprintf(stderr, "too many pending outputs\n"); rc = 4; }
            } else {
                char where[64];
                snprintf(where, sizeof where, "nvEncEncodePicture (picture %u, view %d)", n, v);
                rc = nv_fail(where, s);
            }
        }
        if (rc) break;
    }
    if (rc == 0) {
        NV_ENC_PIC_PARAMS eos{};
        eos.version = NV_ENC_PIC_PARAMS_VER;
        eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
        NVENCSTATUS s = fl.nvEncEncodePicture(enc, &eos);
        if (s == NV_ENC_SUCCESS) rc = drain();
        else if (!pending.empty()) rc = nv_fail("end of stream", s);
    }
    for (auto b : bs) fl.nvEncDestroyBitstreamBuffer(enc, b);
    for (auto i : in) fl.nvEncDestroyInputBuffer(enc, i);
    if (fclose(out) != 0 && rc == 0) rc = 5;
    if (rc == 0) fprintf(stderr, "encoded %u access units\n", n);
    return rc;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (int r = parse(argc, argv, o)) return r;
    _setmode(_fileno(stdin), _O_BINARY);
    std::string why;
    if (int r = open_session(why)) {
        fprintf(stderr, "NVENC unavailable: %s\n", why.c_str());
        if (o.probe) printf("NO %s\n", why.c_str());
        close_all();
        return r;
    }
    if (!cap(NV_ENC_CAPS_SUPPORT_MVHEVC_ENCODE) || !cap(NV_ENC_CAPS_SUPPORT_10BIT_ENCODE)) {
        why = "this GPU or driver cannot encode two-view HEVC in 10 bits";
        fprintf(stderr, "NVENC unavailable: %s\n", why.c_str());
        if (o.probe) printf("NO %s\n", why.c_str());
        close_all();
        return 2;
    }
    int r = initialize(o);
    if (r == 0 && o.probe) printf("MVHEVC10 OK\n");
    else if (r == 0) r = encode(o);
    else if (o.probe) printf("NO the Main 10 two-view session did not initialise\n");
    close_all();
    return r;
}
