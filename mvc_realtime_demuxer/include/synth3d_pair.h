// A delivery may reach several D3D11 devices (preview, FP, both projectors).
// Share the six final planes, never the swapchains or the colour transforms.
// Each device signals its own timeline. Readers can copy concurrently
// after the producer. Only the next write waits on outstanding readers.
#pragma once
#include <d3d11_4.h>
#include <wrl/client.h>
#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <cstdint>
#include <cstring>

class SynthPair {
    template<class T> using Ptr = Microsoft::WRL::ComPtr<T>;
    using Planes = std::array<Ptr<ID3D11Texture2D>, 6>;
    struct Peer {
        Ptr<ID3D11Device> device;
        Ptr<ID3D11Fence> fence;
        Ptr<ID3D11Fence> remote[4];
        HANDLE handle = nullptr;
        uint64_t serial = 0;
        bool reader = false;
        Planes plane;
    };
    Peer peers_[4]{};
    Peer* producer_ = nullptr;
    bool broken_ = false;
    void reset() {
        for (auto& p : peers_) {
            if (p.handle) CloseHandle(p.handle);
            p = Peer{};
        }
        producer_ = nullptr;
    }
    HANDLE textures_[6]{}; // DXGI legacy handles, owned by the textures

    Peer* open(ID3D11Device* device, const Ptr<ID3D11Texture2D>* local) {
        Ptr<ID3D11Device5> d;
        if (FAILED(device->QueryInterface(IID_PPV_ARGS(&d)))) return nullptr;
        Peer* peer = nullptr;
        for (auto& p : peers_) {
            if (p.device.Get() == device) return &p;
            if (!p.device && !peer) peer = &p;
        }
        if (!peer) return nullptr;
        const bool owner = !peers_[0].device;
        if (FAILED(d->CreateFence(0, D3D11_FENCE_FLAG_SHARED,
                                  IID_PPV_ARGS(&peer->fence))) ||
            FAILED(peer->fence->CreateSharedHandle(nullptr, GENERIC_ALL,
                                                   nullptr, &peer->handle))) return nullptr;
        for (int i = 0; i < 6; ++i) {
            if (owner) {
                D3D11_TEXTURE2D_DESC desc{};
                local[i]->GetDesc(&desc);
                desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
                Ptr<IDXGIResource> dxgi;
                if (FAILED(d->CreateTexture2D(&desc, nullptr, &peer->plane[i])) ||
                    FAILED(peer->plane[i].As(&dxgi)) ||
                    FAILED(dxgi->GetSharedHandle(&textures_[i]))) return nullptr;
            } else if (FAILED(d->OpenSharedResource(textures_[i],
                                      IID_PPV_ARGS(&peer->plane[i])))) return nullptr;
        }
        peer->device = device;
        return peer;
    }

public:
    // The host allocates a unique batch for each push of one source and
    // matte to multiple outputs. A PTS alone could recur after a seek.
    struct Key {
        uint64_t batch, sequence, epoch;
        const void* service;
        double pts;
        unsigned w, h, cw, ch;
        DXGI_FORMAT format;
        float prediction;
        bool volume, window, fast, test;
        unsigned char constants[128];
        uint64_t plate_history = 0;
        bool compatible(const Key& o) const {
            return batch == o.batch && sequence == o.sequence && epoch == o.epoch &&
                plate_history == o.plate_history &&
                service == o.service && pts == o.pts && w == o.w && h == o.h &&
                cw == o.cw && ch == o.ch && format == o.format &&
                prediction == o.prediction && volume == o.volume && window == o.window &&
                fast == o.fast && test == o.test &&
                std::memcmp(constants, o.constants, sizeof(constants)) == 0;
        }
    };
    Key key{};
    std::string lab_status;  // associated with the published diagnostic pair
    std::mutex mutex;
    ~SynthPair() { reset(); }

    static std::shared_ptr<SynthPair> acquire() {
        static std::mutex registry;
        static std::weak_ptr<SynthPair> active;
        std::lock_guard<std::mutex> lk(registry);
        auto p = active.lock();
        if (!p) active = p = std::make_shared<SynthPair>();
        return p;
    }

    bool transfer(ID3D11Device* device, ID3D11DeviceContext* ctx,
                  const Ptr<ID3D11Texture2D>* local, const Key& next, bool write) {
        if (broken_) return false;
        if (write && key.batch && (key.w != next.w || key.h != next.h ||
                key.cw != next.cw || key.ch != next.ch || key.format != next.format)) {
            // Submitted commands retain their own resource references.
            reset();
            key = {};
        }
        Peer* peer = open(device, local);
        Ptr<ID3D11DeviceContext4> c;
        if (!peer || FAILED(ctx->QueryInterface(IID_PPV_ARGS(&c)))) {
            broken_ = true;
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            auto& prev = peers_[i];
            // Commands on this device are already in order. Never wait
            // on a sibling read. A producer can change between batches.
            if (&prev == peer || (&prev != producer_ && !(write && prev.reader))) continue;
            auto& remote = peer->remote[i];
            if (!remote) {
                Ptr<ID3D11Device5> d;
                if (FAILED(device->QueryInterface(IID_PPV_ARGS(&d))) ||
                    FAILED(d->OpenSharedFence(prev.handle, IID_PPV_ARGS(&remote)))) {
                    broken_ = true;
                    return false;
                }
            }
            if (FAILED(c->Wait(remote.Get(), prev.serial))) {
                broken_ = true;
                return false;
            }
        }
        for (int i = 0; i < 6; ++i) {
            auto* shared = peer->plane[i].Get();
            auto* own = local[i].Get();
            c->CopyResource(write ? shared : own, write ? own : shared);
        }
        if (FAILED(c->Signal(peer->fence.Get(), ++peer->serial))) {
            broken_ = true;
            return false;
        }
        c->Flush();
        if (write) {
            for (auto& p : peers_) p.reader = false;
            producer_ = peer;
            key = next;
        } else {
            peer->reader = true;
        }
        return true;
    }
};
