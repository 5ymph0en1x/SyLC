#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "face_relief.h"
#include "depth_engine.h"
#include "onnxruntime_c_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace {
#include "face_topology.inc"
using Clock = std::chrono::steady_clock;
using Point = FaceRelief::Point;
float elapsed(Clock::time_point t) {
    return std::chrono::duration<float, std::milli>(Clock::now() - t).count();
}
float smooth(float lo, float hi, float v) {
    const float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}
bool ok(const OrtApi* api, OrtStatus* s) {
    if (!s) return true;
    api->ReleaseStatus(s);
    return false;
}
bool flag(const char* key, char value) {
    char* env = nullptr;
    size_t len = 0;
    _dupenv_s(&env, &len, key);
    const bool set = env && env[0] == value;
    std::free(env);
    return set;
}

// A portable build may have both DA3 and ORT in per-user caches. Locate
// the bundled files relative to this module, independently of the cwd.
std::filesystem::path module_folder() {
    HMODULE module = nullptr;
    constexpr DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (!GetModuleHandleExW(flags,reinterpret_cast<LPCWSTR>(&module_folder),&module))
        return {};
    std::wstring name(32768, L'\0');
    DWORD len = GetModuleFileNameW(module,name.data(),DWORD(name.size()));
    if (len == 0 || len >= name.size()) return {};
    name.resize(len);
    return std::filesystem::path(name).parent_path();
}

// Coordinates in a square-pixel virtual image whose width equals grid width.
// Only the sampling step and output landmarks use actual (possibly square)
// depth-grid pixels. This also handles wide films encoded with letterboxing.
struct Crop {
    float x, y, side, cs = 1, sn = 0;
    Point project(float u, float v, float yscale) const {
        return {x + side * (cs*u - sn*v), (y + side * (sn*u + cs*v))*yscale, 0};
    }
    void sample(const float* chw, int w, int h, float yscale,
                int out, bool signed_range, std::vector<float>& pixels) const {
        const int n = out * out;
        pixels.assign(3*n, signed_range ? -1.f : 0.f);
        constexpr float mean[] = {.485f,.456f,.406f};
        constexpr float sigma[] = {.229f,.224f,.225f};
        for (int j = 0; j < out; ++j) for (int i = 0; i < out; ++i) {
            const Point p = project((i+.5f)/out-.5f, (j+.5f)/out-.5f, yscale);
            if (!(p.x >= 0 && p.x < w && p.y >= 0 && p.y < h)) continue;
            const float u = std::max(p.x-.5f, 0.f), v = std::max(p.y-.5f, 0.f);
            const int ix = int(u), iy = int(v), dx = ix+1 < w, dy = iy+1 < h ? w : 0;
            const float fx = u-ix, fy = v-iy;
            for (int k = 0; k < 3; ++k) {
                const float* t = chw + (k*h+iy)*w + ix;
                const float a = t[0] + fx*(t[dx]-t[0]);
                const float b = t[dy] + fx*(t[dy+dx]-t[dy]);
                const float rgb = std::clamp(mean[k]+sigma[k]*(a+fy*(b-a)),0.f,1.f);
                pixels[k*n+j*out+i] = signed_range ? 2*rgb-1 : rgb;
            }
        }
    }
};

struct Box { float x, y, side, dx, dy, score; };
float overlap(const Box& a, const Box& b) {
    float half = .5f*(a.side+b.side);
    float m = std::min(a.side,b.side);
    float area = std::clamp(half-std::abs(a.x-b.x),0.f,m) *
                 std::clamp(half-std::abs(a.y-b.y),0.f,m);
    return area / (a.side*a.side + b.side*b.side - area);
}

// BlazeFace short-range: two anchors per stride-8 cell, six at stride 16.
// Fuse detections of the same subject before extracting an eye-aligned crop.
Box principal(const float* reg, const float* logits) {
    std::vector<Box> candidates;
    for (int i = 0; i < 896; ++i) {
        if (!(logits[i] >= -.4f)) continue;
        const int stride = i < 512 ? 8 : 16;
        const int cell = i < 512 ? i/2 : (i-512)/6;
        const int cells = 128/stride;
        const float* d = reg + i*16;
        const float side = std::max(d[2],d[3]);
        if (!(side >= 8 && side < 155)) continue;
        const float x = stride*((cell%cells)+.5f)+d[0];
        const float y = stride*((cell/cells)+.5f)+d[1];
        const float dx = d[6]-d[4], dy = d[7]-d[5];
        if (!(x > 0 && y > 0 && x < 128 && y < 128 &&
              std::abs(dx) < side && std::abs(dy) < side)) continue;
        candidates.push_back({x,y,side,dx,dy,1.f/(1.f+std::exp(-logits[i]))});
    }
    Box best{};
    float rank = 0;
    for (const auto& a : candidates) {
        const float value = a.score * a.side *
            (1.f - .005f*std::hypot(a.x-64.f,a.y-64.f));
        if (value > rank && a.score > .48f) { rank = value; best = a; }
    }
    if (!rank) return {};
    Box out{};
    float total = 0;
    for (const auto& a : candidates) {
        if (overlap(best,a) < .3f) continue;
        total += a.score;
        out.x += a.x*a.score;
        out.y += a.y*a.score;
        out.side += a.side*a.score;
        out.dx += a.dx*a.score;
        out.dy += a.dy*a.score;
        out.score = std::max(out.score,a.score);
    }
    out.x /= total; out.y /= total; out.side /= total;
    out.dx /= total; out.dy /= total;
    return out;
}
} // namespace

FaceRelief::~FaceRelief() {
    if (mesh_) api_->ReleaseSession(mesh_);
    if (detector_) api_->ReleaseSession(detector_);
}

void FaceRelief::open(DepthEngine& engine, const std::wstring& model,
                      const std::wstring& ort) {
    if (flag("SYLC_SYNTH3D_FACE",'0')) return;
    namespace fs = std::filesystem;
    const bool detailed = flag("SYLC_SYNTH3D_FACE_478",'1');
    const auto mesh = detailed ? L"face_landmarker_Nx3x256x256.onnx" :
                                 L"face_mesh_Nx3x192x192.onnx";
    const auto detector = L"face_detection_short_range.onnx";
    const auto rt = fs::path(ort);
    const auto mod = module_folder();
    fs::path dir;
    for (const auto& candidate : {mod/L"models"/L"face", mod.parent_path()/L"models"/L"face",
             fs::path(model).parent_path()/L"face",
             rt/L"models"/L"face", rt.parent_path()/L"models"/L"face"}) {
        std::error_code ec;
        if (candidate.is_absolute() && fs::is_regular_file(candidate/mesh,ec)
            && fs::is_regular_file(candidate/detector,ec)) {
            dir = candidate;
            break;
        }
    }
    if (dir.empty()) return;
    api_ = engine.ort_api();
    memory_ = engine.ort_memory();
    OrtSessionOptions* so = nullptr;
    if (!ok(api_,api_->CreateSessionOptions(&so))) return;
    // CPU only. No competing GPU queue or separate TensorRT engine cache.
    const bool loaded =
        ok(api_,api_->SetIntraOpNumThreads(so,1)) &&
        ok(api_,api_->SetSessionExecutionMode(so,ORT_SEQUENTIAL)) &&
        ok(api_,api_->SetSessionGraphOptimizationLevel(so,ORT_ENABLE_ALL)) &&
        ok(api_,api_->CreateSession(engine.ort_env(),(dir/detector).c_str(),so,&detector_)) &&
        ok(api_,api_->CreateSession(engine.ort_env(),(dir/mesh).c_str(),so,&mesh_));
    api_->ReleaseSessionOptions(so);
    if (loaded) count_ = detailed ? 478 : 468;
}

bool FaceRelief::run(OrtSession* session, std::vector<float>& pixels, int side,
                     float* first, size_t nfirst, float* second, size_t nsecond) const {
    // Pre-allocated exact output shapes make a mismatched model fail closed.
    const int64_t in_shape[] = {1,3,side,side};
    const bool detect = session == detector_;
    const int64_t a_shape[] = {1, detect ? 896 : count_, detect ? 16 : 3};
    const int64_t b_shape[] = {1, detect ? 896 : 1, 1};
    const char* input_name = "input";
    const char* names[] = {detect ? "regressors" : "landmarks", detect ? "scores" : "score"};
    OrtValue* in = nullptr;
    OrtValue* out[2]{};
    auto wrap = [&](float* p, size_t n, const int64_t* shape, size_t rank, OrtValue** value) {
        return ok(api_, api_->CreateTensorWithDataAsOrtValue(memory_,p,n*sizeof(float),
            shape,rank,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,value));
    };
    bool success = wrap(pixels.data(),pixels.size(),in_shape,4,&in) &&
        wrap(first,nfirst,a_shape,3,&out[0]) &&
        wrap(second,nsecond,b_shape,detect ? 3 : 2,&out[1]) &&
        ok(api_,api_->Run(session,nullptr,&input_name,&in,1,names,2,out));
    if (in) api_->ReleaseValue(in);
    for (auto v : out) if (v) api_->ReleaseValue(v);
    return success;
}

FaceRelief::Hint FaceRelief::hint(double pts) const {
    return last_size_ > 0 && last_pts_ >= 0 && pts > last_pts_ && pts-last_pts_ <= 125.
        ? hint_ : Hint{};
}

FaceRelief::Observation FaceRelief::observe(const float* chw, int w, int h, float aspect,
                                             Hint hint) const {
    const auto start = Clock::now();
    Observation face;
    auto infer = [&]() {
        const float height = w / aspect;
        const float yscale = h/height;
        const Crop full{w*.5f,height*.5f,std::max(float(w),height)};
        std::vector<float> pixels, reg(896*16), logits(896);
        full.sample(chw,w,h,yscale,128,true,pixels);
        if (!run(detector_,pixels,128,reg.data(),reg.size(),logits.data(),logits.size())) return;
        const Box box = principal(reg.data(),logits.data());
        const float span = std::hypot(box.dx,box.dy);
        bool retry = span < 1.f || span < .12f*box.side;
        if (retry && hint.side <= 0) return;
        const Point c = full.project(box.x/128-.5f,box.y/128-.5f,1);
        float size = retry ? hint.side/1.5f : box.side*full.side/128;
        if (size < 36 || size < .14f*height) return;
        Crop roi = retry ? Crop{hint.x,hint.y,hint.side,hint.cs,hint.sn} :
                                 Crop{c.x,c.y,1.5f*size,box.dx/span,box.dy/span};
        const int side = count_ == 468 ? 192 : 256;
        roi.sample(chw,w,h,yscale,side,false,pixels);
        float coords[478*3]{}, logit = 0;
        if (!run(mesh_,pixels,side,coords,3*count_,&logit,1)) return;
        if (logit < 1.5f && !retry && hint.side > 0) {
            retry = true;
            roi = {hint.x,hint.y,hint.side,hint.cs,hint.sn};
            size = roi.side/1.5f;
            roi.sample(chw,w,h,yscale,side,false,pixels);
            if (!run(mesh_,pixels,side,coords,3*count_,&logit,1)) return;
        }
        if (!(logit >= (retry ? 4.f : 1.5f))) return;
        for (int i = 0; i < kPoints; ++i) {
            const float* raw = coords+3*i;
            if (!(std::abs(raw[0]) < 2*side && std::abs(raw[1]) < 2*side &&
                  std::abs(raw[2]) < side)) return;
            Point& p = face.points[i];
            p = roi.project(raw[0]/side-.5f,raw[1]/side-.5f,yscale);
            p.z = raw[2]*1.5f/side;
        }
        face.cx = roi.x;
        face.cy = roi.y*yscale;
        if (!retry) face.roi = {roi.x,roi.y,roi.side,roi.cs,roi.sn};
        face.size = size;
        face.score = std::min(retry ? .70f : box.score,1.f/(1.f+std::exp(-logit)));
    };
    infer();
    face.ms = elapsed(start);
    return face;
}

FaceRelief::Result FaceRelief::apply(const Observation& face,
        std::vector<uint16_t>& depth, int w, int h, double pts,
        bool reset, float convergence) {
    const auto start = Clock::now();
    Result result{convergence};
    result.ms = face.ms;
    const double gap = pts-last_pts_;
    const bool continuous = !reset && last_pts_ >= 0 && gap > 0 && gap <= 150;
    const float dt = continuous ? float(gap) : 0.f;
    last_pts_ = pts;
    if (!continuous) { last_size_ = 0; focus_ = 0; }
    auto missing = [&]() {
        last_size_ = 0;
        // Never paint a stale mesh. Ease only the global screen plane.
        const float limit = dt*.00045f;
        focus_ -= std::clamp(focus_*(1.f-std::exp(-dt/280.f)),-limit,limit);
        if (std::abs(focus_) < .0005f) focus_ = 0;
        result.convergence = std::clamp(convergence+focus_,0.f,1.f);
        return result;
    };
    if (face.size <= 0 || depth.size() != size_t(w)*h) return missing();
    const auto& points = face.points;
    // Robustly locate the eye/cheek plane, ignoring samples on the background.
    constexpr int sample_ids[] = {33,133,362,263,168,6,117,346,50,280,101,330,205,425,61,291};
    float samples[16]{}, z0 = 0;
    int count = 0;
    for (int id : sample_ids) {
        const auto& p = points[id];
        const int x = int(p.x), y = int(p.y);
        if (x < 1 || y < 1 || x >= w-1 || y >= h-1) continue;
        int sum = 0;
        for (int v = -1; v <= 1; ++v) for (int u = -1; u <= 1; ++u)
            sum += depth[(y+v)*w+x+u];
        samples[count++] = sum/(9.f*65535.f);
        z0 += p.z;
    }
    if (count < 12) return missing();
    z0 /= count;
    std::sort(samples,samples+count);
    const float base = .5f*(samples[count/2-1] + samples[count/2]);
    const float spread = samples[count-3]-samples[2];
    const float quality = smooth(.46f,.68f,face.score) *
        (1.f-smooth(.25f,.46f,spread)) * smooth(.055f,.14f,face.size/w);
    if (quality < .02f) return missing();
    const float motion = std::hypot(face.cx-last_x_,face.cy-last_y_)/face.size;
    const bool tracked = last_size_ > 0 && motion < .40f &&
        face.size > last_size_*.69f && face.size < last_size_*1.45f &&
        std::abs(base-anchor_) < .23f;
    // Keep XY and all occlusion decisions at the current exposure. Filter
    // normalised Z per landmark, faster for changes of pose and expression.
    if (face.roi.side == 0 && !tracked) return missing();
    const float fast = std::max(smooth(.02f,.16f,motion),
                                smooth(.015f,.10f,std::abs(base-anchor_)));
    const float alpha = tracked ? 1.f-std::exp(-dt/(155.f-125.f*fast)) : 1.f;
    anchor_ = tracked ? anchor_ + alpha*(base-anchor_) : base;
    weight_ = tracked ? weight_ + (1.f-std::exp(-dt/115.f))*(quality-weight_) : quality;
    if (!tracked && continuous) weight_ = 0; // confirm mid-shot arrivals
    const float strength = .50f + .32f*smooth(.10f,.31f,face.size/w);
    for (int i = 0; i < kPoints; ++i) {
        const float dz = z0-points[i].z;
        const float a = tracked ? std::max(alpha,
            smooth(.018f,.075f,std::abs(dz-relative_[i]))) : 1.f;
        relative_[i] += a*(dz-relative_[i]);
    }
    hint_ = face.roi;
    last_x_ = face.cx; last_y_ = face.cy; last_size_ = face.size;
    // Do not drag a large close-up all the way to the screen. Limit the
    // adjustment and its velocity, independently of manual convergence.
    const float target = weight_ * std::clamp(.65f*(anchor_-convergence),-.20f,.30f);
    if (continuous) {
        const float limit = dt*.00045f;
        focus_ += std::clamp((target-focus_)*(1.f-std::exp(-dt/200.f)),-limit,limit);
    } else focus_ = target;
    result.convergence = std::clamp(convergence+focus_,0.f,1.f);
    result.score = weight_ > 0 ? face.score : 0;
    result.anchor = anchor_;
    result.tracked = tracked;

    // Rasterise the actual visible surface, retaining the nearest triangle
    // on self-overlap. Use canonical edge feather plus a depth disagreement
    // gate so a microphone, hand or background cannot inherit full relief.
    zbuffer_.assign(size_t(w)*h,-1.f);
    int left = w, right = 0, top = h, bottom = 0;
    for (const auto& tri : triangles) {
        const int i = tri[0], j = tri[1], k = tri[2];
        const Point &a = points[i], &b = points[j], &c = points[k];
        const float bx = b.x-a.x, by = b.y-a.y, cx = c.x-a.x, cy = c.y-a.y;
        const float det = bx*cy-by*cx;
        if (std::abs(det) < .001f) continue;
        const int x0 = std::max(0,int(std::min({a.x,b.x,c.x})));
        const int y0 = std::max(0,int(std::min({a.y,b.y,c.y})));
        const int x1 = std::min(w-1,int(std::max({a.x,b.x,c.x})));
        const int y1 = std::min(h-1,int(std::max({a.y,b.y,c.y})));
        left = std::min(left,x0); right = std::max(right,x1);
        top = std::min(top,y0); bottom = std::max(bottom,y1);
        for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
            const float dx = x+.5f-a.x, dy = y+.5f-a.y;
            const float u = (dx*cy-dy*cx)/det, v = (dy*bx-dx*by)/det;
            const float t = 1-u-v;
            if (std::min({u,v,t}) < -.0001f) continue;
            const float dz = t*relative_[i]+u*relative_[j]+v*relative_[k];
            const float fade = (t*feather[i]+u*feather[j]+v*feather[k])/255.f;
            const int pos = y*w+x;
            const float original = depth[pos]/65535.f;
            const float surface = anchor_+std::clamp(strength*dz,-.16f,.18f);
            const float support = 1.f-smooth(.15f,.30f,std::abs(original-anchor_));
            const float delta = std::clamp(surface-original,-.20f,.23f);
            const float corrected = original + .98f*weight_*fade*support*delta;
            zbuffer_[pos] = std::max(zbuffer_[pos],corrected);
        }
    }
    for (int y = top; y <= bottom; ++y) for (int x = left; x <= right; ++x) {
        const int i = y*w+x;
        if (zbuffer_[i] >= 0)
            depth[i] = uint16_t(std::min(1.f,zbuffer_[i])*65535.f+.5f);
    }
    result.ms += elapsed(start);
    return result;
}
