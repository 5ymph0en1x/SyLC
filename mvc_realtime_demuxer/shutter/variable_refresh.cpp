// From an earlier project of the author (src/apps/nvidia_mode.cpp), 2026-12-19: the reading only, nothing that writes.
#include "variable_refresh.h"

#include <windows.h>

namespace sj3d {
namespace {

// github.com/NVIDIA/nvapi (MIT): the library has one export, which turns these
// numbers into functions.
constexpr uint32_t kInitialize = 0x0150E828, kUnload = 0xD22BDD7E, kDisplayIdByName = 0xAE457190,
                   kVariableRefresh = 0xDF8FDA57;

// NV_GET_VRR_INFO_V1.
struct VrrInfo {
    uint32_t version;
    uint32_t flags;   // bit 0 enabled, 1 possible, 2 requested, 3 indicator, 4 display in the mode
    uint32_t reserved[4];
};
static_assert(sizeof(VrrInfo) == 24, "as NVAPI lays it out");

class Driver {
public:
    Driver() {
        // The driver's own copy, by its full path.
        wchar_t path[MAX_PATH];
        const UINT n = GetSystemDirectoryW(path, MAX_PATH);
        if (!n || n > MAX_PATH - 16) return;
        wcscat_s(path, L"\\nvapi64.dll");
        library_ = LoadLibraryW(path);
        if (library_)
            query_ = reinterpret_cast<void* (*)(uint32_t)>(
                reinterpret_cast<void*>(GetProcAddress(library_, "nvapi_QueryInterface")));
        ready_ = call<int (*)()>(kInitialize) == 0;
    }
    ~Driver() {
        if (ready_) call<int (*)()>(kUnload);
        if (library_) FreeLibrary(library_);
    }
    bool ready() const { return ready_; }

    template <class F, class... A>
    int call(uint32_t id, A... args) const {
        auto* f = query_ ? reinterpret_cast<F>(query_(id)) : nullptr;
        return f ? f(args...) : -1;
    }

private:
    HMODULE library_ = nullptr;
    void* (*query_)(uint32_t) = nullptr;
    bool ready_ = false;
};

}  // namespace

struct VariableRefreshWatch::Held {
    Driver driver;
    uint32_t id = 0;
    bool found = false;
};

VariableRefreshWatch::VariableRefreshWatch(const wchar_t* device) : held_(new Held) {
    if (!held_->driver.ready()) return;
    char name[32] = "";
    WideCharToMultiByte(CP_ACP, 0, device, -1, name, sizeof name, nullptr, nullptr);
    held_->found = held_->driver.call<int (*)(const char*, uint32_t*)>(
                       kDisplayIdByName, static_cast<const char*>(name), &held_->id) == 0;
}

VariableRefreshWatch::~VariableRefreshWatch() { delete held_; }

VariableRefresh VariableRefreshWatch::look() const {
    VariableRefresh v;
    if (!held_->found) return v;
    VrrInfo info = {};
    info.version = uint32_t(sizeof info) | (1u << 16);
    if (held_->driver.call<int (*)(uint32_t, VrrInfo*)>(kVariableRefresh, held_->id, &info)) return v;
    v.known = true;
    v.enabled = info.flags & 1;
    v.possible = info.flags & 2;
    v.requested = info.flags & 4;
    v.in_mode = info.flags & 16;
    return v;
}

}  // namespace sj3d
