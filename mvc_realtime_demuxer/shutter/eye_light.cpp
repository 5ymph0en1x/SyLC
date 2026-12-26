// Carried over from an earlier project of the author (src/apps/eye_light.cpp), 2026-12-19; the shader comes compiled in the module.
#include "eye_light.h"

#include <DirectXPackedVector.h>

#include "../include/shader_resource_ids.h"
#include "../include/shader_resources.h"

namespace sj3d {

namespace {
struct StripCB {   // mirrors shaders/sequential.hlsl
    float first, per_row, reach, power;
};

sylc::ShaderBytecode compiled(int id) {
    sylc::ShaderBytecode code;
    std::string err;
    if (!sylc::load_shader_bytecode(id, code, err)) throw GpuError(err);
    return code;
}
}  // namespace

EyeLight::EyeLight(ID3D11Device* device, bool counts_light) : power_(counts_light ? 1.0f : float(1.0 / 2.2)) {
    const sylc::ShaderBytecode vs = compiled(IDR_SYLC_SEQUENTIAL_VS), ps = compiled(IDR_SYLC_SEQUENTIAL_PS);
    check(device->CreateVertexShader(vs.data, vs.size, nullptr, &vs_), "eye light: vertex shader");
    check(device->CreatePixelShader(ps.data, ps.size, nullptr, &ps_), "eye light: pixel shader");
    D3D11_BUFFER_DESC d = {};
    d.ByteWidth = sizeof(StripCB);
    d.Usage = D3D11_USAGE_DYNAMIC;
    d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    check(device->CreateBuffer(&d, nullptr, &cb_), "eye light: constants");
}

void EyeLight::begin(ID3D11DeviceContext* ctx, ID3D11RenderTargetView* target) {
    ctx->OMSetRenderTargets(1, &target, nullptr);
    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs_.Get(), nullptr, 0);
    ctx->PSSetShader(ps_.Get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, cb_.GetAddressOf());
}

void EyeLight::draw(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* picture, int width, const Strip& strip,
                    double lit) {
    D3D11_MAPPED_SUBRESOURCE map = {};
    if (FAILED(ctx->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) return;
    *static_cast<StripCB*>(map.pData) = {float(strip.first), float(strip.per_row), float(reach_of(lit)), power_};
    ctx->Unmap(cb_.Get(), 0);
    const D3D11_VIEWPORT rows = {0, float(strip.top), float(width), float(strip.bottom - strip.top), 0, 1};
    ctx->RSSetViewports(1, &rows);
    ctx->PSSetShaderResources(0, 1, &picture);
    ctx->Draw(3, 0);
}

std::vector<float> rows_of_light(bool hdr, float value, const Strip& strip, double lit, int rows) {
    if (rows < 1 || rows > 4096) throw GpuError("rows_of_light: how many rows?");
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    check(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device,
                            nullptr, &ctx),
          "rows_of_light: device");
    D3D11_TEXTURE2D_DESC t = {};
    t.Width = 4, t.Height = UINT(rows), t.MipLevels = t.ArraySize = 1, t.SampleDesc.Count = 1;
    t.Format = picture_format(hdr);
    t.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> eye, seen, read;
    ComPtr<ID3D11RenderTargetView> eye_target, target;
    ComPtr<ID3D11ShaderResourceView> view;
    check(device->CreateTexture2D(&t, nullptr, &eye), "rows_of_light: eye");
    check(device->CreateTexture2D(&t, nullptr, &seen), "rows_of_light: target");
    check(device->CreateRenderTargetView(eye.Get(), nullptr, &eye_target), "rows_of_light: eye");
    check(device->CreateRenderTargetView(seen.Get(), nullptr, &target), "rows_of_light: target");
    check(device->CreateShaderResourceView(eye.Get(), nullptr, &view), "rows_of_light: eye");
    t.Usage = D3D11_USAGE_STAGING, t.BindFlags = 0, t.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    check(device->CreateTexture2D(&t, nullptr, &read), "rows_of_light: copy");
    const float even[4] = {value, value, value, 1}, black[4] = {0, 0, 0, 1};
    ctx->ClearRenderTargetView(eye_target.Get(), even);
    ctx->ClearRenderTargetView(target.Get(), black);
    EyeLight light(device.Get(), hdr);
    light.begin(ctx.Get(), target.Get());
    light.draw(ctx.Get(), view.Get(), 4, strip, lit);
    ctx->CopyResource(read.Get(), seen.Get());
    D3D11_MAPPED_SUBRESOURCE map = {};
    check(ctx->Map(read.Get(), 0, D3D11_MAP_READ, 0, &map), "rows_of_light: copy");
    std::vector<float> out;
    for (int y = 0; y < rows; ++y) {
        const auto* row = static_cast<const unsigned char*>(map.pData) + size_t(y) * map.RowPitch;
        out.push_back(hdr ? DirectX::PackedVector::XMConvertHalfToFloat(
                                reinterpret_cast<const DirectX::PackedVector::HALF*>(row)[0])
                          : float(row[0]) / 255.0f);
    }
    ctx->Unmap(read.Get(), 0);
    return out;
}

}  // namespace sj3d
