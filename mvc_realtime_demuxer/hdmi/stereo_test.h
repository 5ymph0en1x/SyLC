#pragma once
#include "stereo_sinks.h"

// Runs entirely windowed, with no Present or change to the desktop.
inline void test_pair(Pair& pair, HWND hidden, HMONITOR monitor, bool pattern) {
    auto d = Pair::desc(width,height,color,D3D11_BIND_RENDER_TARGET);
    d.ArraySize = 2;
    ComPtr<ID3D11Texture2D> array, read;
    check(pair.dev->CreateTexture2D(&d,nullptr,&array), "array test");
    for (int i=0;i<2;++i) pair.draw(view(pair,array.Get(),i).Get(),i,false);
    d.Usage = D3D11_USAGE_STAGING; d.BindFlags = 0; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    check(pair.dev->CreateTexture2D(&d,nullptr,&read), "staging test");
    pair.ctx->CopyResource(read.Get(),array.Get());
    constexpr UINT left = 0x001020ee, right = 0x00ee7010; // BGRA
    auto verify = [&](const void* p, UINT pitch, UINT i, bool rgba) {
        UINT expected = i ? right : left, bad = 0;
        unsigned long long sum = 0;
        for (UINT y=0;y<height;++y) {
            const auto* row = reinterpret_cast<const UINT*>(static_cast<const BYTE*>(p)+y*pitch);
            for (UINT x=0;x<width;++x) {
                UINT c = row[x] & 0xffffff;
                if (rgba) c = (c>>16) | (c&0xff00) | ((c&255)<<16);
                sum += c;
                if (pattern && c != expected) ++bad;
            }
        }
        printf("TEST %s eye=%u sum=%llu bad=%u\n",rgba ? "D3D11" : "D3D9Ex",i,sum,bad);
        require(!bad,"eye content or guard band mismatch");
    };
    for (UINT i=0;i<2;++i) {
        D3D11_MAPPED_SUBRESOURCE map{};
        check(pair.ctx->Map(read.Get(),i,D3D11_MAP_READ,0,&map), "map eye");
        verify(map.pData,map.RowPitch,i,true);
        pair.ctx->Unmap(read.Get(),i);
    }
    Stereo9 old(pair,nullptr);
    old.start(hidden,monitor,23.976,true);
    old.transfer(false);
    ComPtr<IDirect3DSurface9> back, cpu;
    check(old.dev->GetBackBuffer(0,0,D3DBACKBUFFER_TYPE_MONO,&back), "D3D9 test buffer");
    check(old.dev->CreateOffscreenPlainSurface(width,height,D3DFMT_X8R8G8B8,
          D3DPOOL_SYSTEMMEM,&cpu,nullptr), "D3D9 test staging");
    for (UINT i=0;i<2;++i) {
        old.draw(i);
        check(old.dev->GetRenderTargetData(back.Get(),cpu.Get()), "D3D9 read");
        D3DLOCKED_RECT map{};
        check(cpu->LockRect(&map,nullptr,D3DLOCK_READONLY), "D3D9 map");
        verify(map.pBits,map.Pitch,i,false);
        cpu->UnlockRect();
    }
}

inline void synthetic(Pair& pair, HWND hidden, HMONITOR monitor, IDXGIAdapter1* adapter) {
    Pair producer(adapter);
    auto d = Pair::desc(width,packed,bgra,D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE);
    d.MiscFlags = D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX;
    ComPtr<ID3D11Texture2D> test;
    check(producer.dev->CreateTexture2D(&d,nullptr,&test), "pattern");
    ComPtr<IDXGIResource> resource;
    ComPtr<IDXGIKeyedMutex> key;
    HANDLE h{};
    check(test.As(&resource),"pattern resource");
    check(test.As(&key),"pattern key");
    check(resource->GetSharedHandle(&h),"pattern handle");
    pair.open(h);
    require(!pair.take(),"consumer read without key");
    check(key->AcquireSync(0,0),"pattern lock");
    std::vector<UINT> pixels(width*packed,0xffff00ff);
    std::fill_n(pixels.begin(),width*height,0xff1020ee);
    std::fill_n(pixels.begin()+width*step,width*height,0xffee7010);
    producer.ctx->UpdateSubresource(test.Get(),0,nullptr,pixels.data(),width*4,0);
    producer.ctx->Flush();
    check(key->ReleaseSync(1),"pattern unlock");
    require(pair.take(1000),"pattern read");
    check(key->AcquireSync(0,1000),"producer resume");
    key->ReleaseSync(0);
    test_pair(pair,hidden,monitor,true);
}
