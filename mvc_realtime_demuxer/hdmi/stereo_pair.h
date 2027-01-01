#pragma once
#include "stereo_driver.h"

// One key for both views. The producer owns key 0. No CPU readback during playback.
struct Pair {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11Texture2D> source, local;
    ComPtr<IDXGIKeyedMutex> key;
    ComPtr<ID3D11ShaderResourceView> image, notice;
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    ComPtr<ID3D11Buffer> params;
    ComPtr<ID3D11Query> fence;
    explicit Pair(IDXGIAdapter1* adapter) {
        check(D3D11CreateDevice(adapter, adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
              nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0, D3D11_SDK_VERSION,
              &dev, nullptr, &ctx), "D3D11CreateDevice");
    }
    static D3D11_TEXTURE2D_DESC desc(UINT w, UINT h, DXGI_FORMAT fmt, UINT bind) {
        D3D11_TEXTURE2D_DESC d{};
        d.Width = w; d.Height = h; d.Format = fmt; d.BindFlags = bind;
        d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
        return d;
    }
    void open(HANDLE handle) {
        check(dev->OpenSharedResource(handle, IID_PPV_ARGS(&source)), "OpenSharedResource (same GPU required)");
        check(source.As(&key), "keyed mutex");
        D3D11_TEXTURE2D_DESC d{};
        source->GetDesc(&d);
        require(d.Width == width && d.Height == packed && d.Format == bgra &&
                d.ArraySize == 1 && d.MipLevels == 1 && d.SampleDesc.Count == 1, "invalid FramePack texture");
        d.MiscFlags = 0;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        check(dev->CreateTexture2D(&d, nullptr, &local), "local texture");
        check(dev->CreateShaderResourceView(local.Get(), nullptr, &image), "pair view");
        D3D11_QUERY_DESC q{D3D11_QUERY_EVENT};
        check(dev->CreateQuery(&q, &fence), "GPU event");
        shaders();
        banner();
    }
    bool take(DWORD timeout = 0) {
        HRESULT hr = key->AcquireSync(1, timeout);
        if (hr == WAIT_TIMEOUT) return false;
        check(hr, "acquire pair");
        ctx->CopyResource(local.Get(), source.Get());
        ctx->Flush();
        check(key->ReleaseSync(0), "release pair");
        return true;
    }
    void shaders() {
        static constexpr char shader[] = R"(
            Texture2D<float4> frame : register(t0);
            Texture2D<float4> banner : register(t1);
            cbuffer Settings { int srcY; int dstY; int trial; int pad; };
            float4 vert(uint id : SV_VertexID) : SV_Position {
                return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1);
            }
            float4 pixel(float4 p : SV_Position) : SV_Target {
                int2 xy = int2(p.xy) - int2(0, dstY);
                int2 b = xy - int2(580, 820);
                if (trial && all(b >= 0) && all(b < int2(760,96)))
                    return float4(banner.Load(int3(b,0)).rgb, 1);
                return frame.Load(int3(xy + int2(0, srcY),0));
            })";
        auto compile = [](const char* entry, const char* type) {
            ComPtr<ID3DBlob> code, err;
            HRESULT hr = D3DCompile(shader, sizeof(shader)-1, nullptr, nullptr, nullptr,
                                    entry, type, 0, 0, &code, &err);
            if (FAILED(hr) && err) printf("%s\n", static_cast<char*>(err->GetBufferPointer()));
            check(hr, entry);
            return code;
        };
        auto v = compile("vert","vs_4_0"), p = compile("pixel","ps_4_0");
        check(dev->CreateVertexShader(v->GetBufferPointer(), v->GetBufferSize(), nullptr, &vs), "vertex shader");
        check(dev->CreatePixelShader(p->GetBufferPointer(), p->GetBufferSize(), nullptr, &ps), "pixel shader");
        D3D11_BUFFER_DESC b{16, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER};
        check(dev->CreateBuffer(&b, nullptr, &params), "pair parameters");
    }
    void banner() {
        BITMAPINFO info{};
        info.bmiHeader = {sizeof(BITMAPINFOHEADER), 760, -96, 1, 32, BI_RGB};
        void* data = nullptr;
        HDC dc = CreateCompatibleDC(nullptr);
        require(dc != nullptr, "banner DC");
        HBITMAP bmp = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &data, nullptr, 0);
        if (!bmp) { DeleteDC(dc); throw std::runtime_error("banner DIB"); }
        HGDIOBJ old = SelectObject(dc, bmp);
        RECT r{0,0,760,96};
        SetDCBrushColor(dc, RGB(18,30,46));
        FillRect(dc, &r, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
        SetTextColor(dc, RGB(225,243,255));
        SetBkMode(dc, TRANSPARENT);
        HFONT font = CreateFontW(-27,0,0,0,FW_MEDIUM,FALSE,FALSE,FALSE,DEFAULT_CHARSET,0,0,
                                 ANTIALIASED_QUALITY,0,L"Segoe UI");
        HGDIOBJ prev = SelectObject(dc,font);
        DrawTextW(dc, L"3D OK?    Enter = keep    Esc = restore    (25 s)", -1, &r,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        GdiFlush();
        D3D11_SUBRESOURCE_DATA init{data,760*4};
        ComPtr<ID3D11Texture2D> text;
        auto d = desc(760,96,bgra,D3D11_BIND_SHADER_RESOURCE);
        auto hr = dev->CreateTexture2D(&d, &init, &text);
        SelectObject(dc,prev); SelectObject(dc,old);
        DeleteObject(font); DeleteObject(bmp); DeleteDC(dc);
        check(hr, "banner texture");
        check(dev->CreateShaderResourceView(text.Get(), nullptr, &notice), "banner view");
    }
    void draw(ID3D11RenderTargetView* target, UINT eye, bool trial, UINT y = 0) {
        UINT settings[4]{eye*step, y, UINT(trial), 0};
        ctx->UpdateSubresource(params.Get(), 0, nullptr, settings, 0, 0);
        D3D11_VIEWPORT viewport{0,float(y),float(width),float(height),0,1};
        ctx->RSSetViewports(1,&viewport);
        ctx->OMSetRenderTargets(1,&target,nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs.Get(),nullptr,0);
        ctx->PSSetShader(ps.Get(),nullptr,0);
        ctx->PSSetConstantBuffers(0,1,params.GetAddressOf());
        ID3D11ShaderResourceView* views[]{image.Get(),notice.Get()};
        ctx->PSSetShaderResources(0,2,views);
        ctx->Draw(3,0);
        views[0] = views[1] = nullptr;
        ctx->PSSetShaderResources(0,2,views);
        ctx->OMSetRenderTargets(0,nullptr,nullptr);
    }
    void wait_for_gpu() {
        ctx->End(fence.Get());
        ctx->Flush();
        ULONGLONG start = GetTickCount64();
        HRESULT hr;
        while ((hr = ctx->GetData(fence.Get(),nullptr,0,0)) == S_FALSE) {
            require(GetTickCount64()-start < 1500,"D3D11 GPU timeout");
            Sleep(1);
        }
        check(hr,"D3D11 event");
    }
};

inline ComPtr<ID3D11RenderTargetView> view(Pair& pair, ID3D11Texture2D* tex, int slice = -1) {
    D3D11_RENDER_TARGET_VIEW_DESC d{};
    d.Format = color;
    d.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
    d.Texture2DArray.FirstArraySlice = static_cast<UINT>(slice);
    d.Texture2DArray.ArraySize = 1;
    ComPtr<ID3D11RenderTargetView> result;
    check(pair.dev->CreateRenderTargetView(tex, slice < 0 ? nullptr : &d, &result), "eye view");
    return result;
}
