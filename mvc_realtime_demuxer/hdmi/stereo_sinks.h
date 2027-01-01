#pragma once
#include "stereo_pair.h"

struct Stereo11 {
    Pair& pair;
    Nvidia* nv;
    ComPtr<IDXGISwapChain> chain;
    ComPtr<ID3D11RenderTargetView> eyes[2];
    Stereo11(Pair& p, Nvidia* n) : pair(p), nv(n) {}
    ~Stereo11() {
        if (nv) nv->detach();
        if (chain) chain->SetFullscreenState(FALSE, nullptr);
    }
    void start(IDXGIFactory2* factory, Display& display, HWND hwnd) {
        const auto& m = nv ? display.mono : display.stereo;
        require(m.Width && (nv || m.Stereo), "no enabled 1080p24 mode");
        DXGI_MODE_DESC mode{width, height, m.RefreshRate, color, m.ScanlineOrdering, m.Scaling};
        constexpr UINT flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
        printf("MODE %s %u/%u\n", nv ? "NV-D3D11" : "DXGI", m.RefreshRate.Numerator, m.RefreshRate.Denominator);
        if (nv) {
            nv->attach(pair.dev.Get());
            DXGI_SWAP_CHAIN_DESC d{};
            d.BufferDesc = mode;
            d.SampleDesc.Count = d.BufferCount = 1;
            d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            d.OutputWindow = hwnd;
            d.Windowed = TRUE;
            d.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
            d.Flags = flags;
            nv->call(0x1bc21b66, "D3D1x_CreateSwapChain", nv->handle, &d, chain.GetAddressOf(), 1);
            require(chain.Get() != nullptr, "no NVIDIA swap chain");
        } else {
            DXGI_SWAP_CHAIN_DESC1 d{};
            d.Width = width; d.Height = height; d.Format = color;
            d.SampleDesc.Count = 1; d.BufferCount = 2;
            d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            d.Stereo = TRUE;
            d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
            d.Flags = flags;
            DXGI_SWAP_CHAIN_FULLSCREEN_DESC fs{m.RefreshRate, m.ScanlineOrdering, m.Scaling, TRUE};
            ComPtr<IDXGISwapChain1> swap;
            check(factory->CreateSwapChainForHwnd(pair.dev.Get(),hwnd,&d,&fs,nullptr,&swap), "DXGI stereo chain");
            check(swap.As(&chain), "swap chain");
        }
        check(factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER), "window association");
        check(chain->SetFullscreenState(TRUE,display.output.Get()), "exclusive fullscreen");
        check(chain->ResizeTarget(&mode), "1080p24 timing");
        check(chain->ResizeBuffers(0,width,height,DXGI_FORMAT_UNKNOWN,flags), "fullscreen buffers");
        BOOL full = FALSE;
        ComPtr<IDXGIOutput> out;
        check(chain->GetFullscreenState(&full,&out), "fullscreen state");
        DXGI_OUTPUT_DESC od{};
        require(full && out && SUCCEEDED(out->GetDesc(&od)) && od.Monitor == display.desc.Monitor,
                "unexpected fullscreen output");
        if (nv) nv->activate();
        ComPtr<ID3D11Texture2D> back;
        check(chain->GetBuffer(0,IID_PPV_ARGS(&back)), "backbuffer");
        D3D11_TEXTURE2D_DESC desc{};
        back->GetDesc(&desc);
        require(desc.Width == width && desc.Height == height &&
                desc.ArraySize == (nv ? 1u : 2u), "unexpected eye layout");
        for (int i=0; i<2; ++i) eyes[i] = view(pair,back.Get(),nv ? -1 : i);
    }
    void present(bool trial) {
        for (UINT i=0; i<2; ++i) {
            if (nv) nv->eye(i);
            pair.draw(eyes[i].Get(),i,trial);
        }
        check(chain->Present(1,0), "Present stereo");
    }
};

// The D3D9Ex primary chain is the exclusive chain. A single shared texture
// carries the two views. Fence BOTH directions before crossing API boundaries.
struct Stereo9 {
    Pair& pair;
    Nvidia* nv;
    ComPtr<IDirect3D9Ex> api;
    ComPtr<IDirect3DDevice9Ex> dev;
    ComPtr<IDirect3DTexture9> texture;
    ComPtr<IDirect3DQuery9> done;
    ComPtr<ID3D11RenderTargetView> bridge;
    Stereo9(Pair& p, Nvidia* n) : pair(p), nv(n) {}
    ~Stereo9() { if (nv) nv->detach(); }
    static D3DDISPLAYMODEEX timing(IDirect3D9Ex* api, UINT a, double fps) {
        D3DDISPLAYMODEEX mode{};
        D3DDISPLAYMODEFILTER filter{sizeof(filter),D3DFMT_X8R8G8B8,D3DSCANLINEORDERING_PROGRESSIVE};
        UINT count = api->GetAdapterModeCountEx(a,&filter);
        for (UINT j=0; j<count; ++j) {
            D3DDISPLAYMODEEX m{sizeof(m)};
            if (FAILED(api->EnumAdapterModesEx(a,&filter,j,&m)) || m.Width != width ||
                m.Height != height || (m.RefreshRate != 23 && m.RefreshRate != 24)) continue;
            if (!mode.Width || m.RefreshRate == (fps < 23.99 ? 23u : 24u)) mode = m;
        }
        return mode;
    }
    void start(HWND hwnd, HMONITOR monitor, double fps, bool test) {
        check(Direct3DCreate9Ex(D3D_SDK_VERSION,&api), "Direct3DCreate9Ex");
        UINT a = 0;
        while (a < api->GetAdapterCount() && api->GetAdapterMonitor(a) != monitor) ++a;
        require(a < api->GetAdapterCount(), "D3D9 monitor mismatch");
        auto mode = timing(api.Get(),a,fps);
        if (!test) printf("MODE NV-D3D9 1080p cinemaHz=%u\n",mode.RefreshRate);
        require(test || mode.Width, "no D3D9 progressive 1080p23/24 mode");
        D3DPRESENT_PARAMETERS pp{};
        pp.hDeviceWindow = hwnd;
        pp.BackBufferWidth = width; pp.BackBufferHeight = height;
        pp.BackBufferFormat = D3DFMT_X8R8G8B8;
        pp.BackBufferCount = 1;
        pp.SwapEffect = D3DSWAPEFFECT_DISCARD;
        pp.Windowed = test;
        pp.FullScreen_RefreshRateInHz = test ? 0 : mode.RefreshRate;
        pp.PresentationInterval = D3DPRESENT_INTERVAL_ONE;
        check(api->CreateDeviceEx(a,D3DDEVTYPE_HAL,hwnd,D3DCREATE_HARDWARE_VERTEXPROCESSING |
              D3DCREATE_FPU_PRESERVE,&pp,test ? nullptr : &mode,&dev), "D3D9Ex device");
        if (nv) { nv->attach(dev.Get()); nv->activate(); }
        HANDLE shared = nullptr;
        check(dev->CreateTexture(width,height*2,1,D3DUSAGE_RENDERTARGET,D3DFMT_A8R8G8B8,
              D3DPOOL_DEFAULT,&texture,&shared), "D3D9 shared texture");
        ComPtr<ID3D11Texture2D> joined;
        check(pair.dev->OpenSharedResource(shared,IID_PPV_ARGS(&joined)), "D3D9 bridge");
        bridge = view(pair,joined.Get());
        check(dev->CreateQuery(D3DQUERYTYPE_EVENT,&done), "D3D9 event");
        check(dev->SetRenderState(D3DRS_CULLMODE,D3DCULL_NONE), "D3D9 cull");
        check(dev->SetRenderState(D3DRS_LIGHTING,FALSE), "D3D9 lighting");
        check(dev->SetFVF(D3DFVF_XYZRHW | D3DFVF_TEX1), "D3D9 vertex format");
        check(dev->SetTextureStageState(0,D3DTSS_COLOROP,D3DTOP_SELECTARG1), "D3D9 color");
        check(dev->SetTextureStageState(0,D3DTSS_COLORARG1,D3DTA_TEXTURE), "D3D9 texture color");
    }
    void transfer(bool trial) {
        for (UINT i=0; i<2; ++i) pair.draw(bridge.Get(),i,trial,height*i);
        pair.wait_for_gpu();
    }
    void draw(UINT i) {
        struct Vertex { float x,y,z,w,u,v; };
        float v = float(i)*.5f, x = width-.5f, y = height-.5f;
        Vertex quad[]{{-.5f,-.5f,0,1,0,v},{x,-.5f,0,1,1,v},
                      {-.5f,y,0,1,0,v+.5f},{x,y,0,1,1,v+.5f}};
        if (nv) nv->eye(i);
        check(dev->BeginScene(), "D3D9 begin");
        check(dev->SetTexture(0,texture.Get()), "D3D9 texture");
        check(dev->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP,2,quad,sizeof(Vertex)), "D3D9 eye");
        check(dev->SetTexture(0,nullptr), "D3D9 unbind");
        check(dev->EndScene(), "D3D9 end");
    }
    void present(bool trial) {
        transfer(trial);
        draw(0); draw(1);
        check(done->Issue(D3DISSUE_END), "D3D9 fence");
        check(dev->PresentEx(nullptr,nullptr,nullptr,nullptr,0), "D3D9 PresentEx");
        ULONGLONG start = GetTickCount64();
        HRESULT hr;
        while ((hr = done->GetData(nullptr,0,D3DGETDATA_FLUSH)) == S_FALSE) {
            require(GetTickCount64()-start < 1500,"D3D9 GPU timeout");
            Sleep(1);
        }
        check(hr,"D3D9 event");
    }
};
