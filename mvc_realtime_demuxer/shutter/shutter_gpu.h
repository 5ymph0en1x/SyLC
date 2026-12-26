// What the sequential output needs from Direct3D. From an earlier project of the author (src/core/gpu.h), 2026-12-19, cut down.
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace sj3d {

using Microsoft::WRL::ComPtr;

struct GpuError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// What the eyes and the pictures of the screen are made of: scRGB (light, 1 = 80 cd/m2) for
// an HDR film on an HDR desktop, the ordinary 8-bit code otherwise.
inline DXGI_FORMAT picture_format(bool hdr) {
    return hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
}

// Throws GpuError carrying `what` and the HRESULT.
inline void check(HRESULT hr, const char* what) {
    if (SUCCEEDED(hr)) return;
    char text[256];
    std::snprintf(text, sizeof text, "%s failed (0x%08lX)", what, static_cast<unsigned long>(hr));
    throw GpuError(text);
}

}  // namespace sj3d
