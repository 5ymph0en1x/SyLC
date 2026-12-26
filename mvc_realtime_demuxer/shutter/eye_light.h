// Draws strips of an eye's picture, pixel for pixel, each row with its share of light.
// Carried over from an earlier project of the author (src/apps/eye_light.h), 2026-12-19.
#pragma once

#include <vector>

#include "sequential.h"
#include "shutter_gpu.h"

namespace sj3d {

class EyeLight {
public:
    // `counts_light`: the pictures and the target are scRGB (HDR), where a number is a
    // quantity of light; otherwise they are in the SDR code.
    EyeLight(ID3D11Device* device, bool counts_light);
    // Before the strips of one refresh.
    void begin(ID3D11DeviceContext* ctx, ID3D11RenderTargetView* target);
    // `picture` is as wide and as high as the target, or cut.
    void draw(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* picture, int width, const Strip& strip,
              double lit);

private:
    const float power_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
    ComPtr<ID3D11Buffer> cb_;
};

// For the tests: an even eye of `value`, one strip of `rows` rows of it, read back row by row
// from a target of the kind the output uses.
std::vector<float> rows_of_light(bool hdr, float value, const Strip& strip, double lit, int rows);

}  // namespace sj3d
