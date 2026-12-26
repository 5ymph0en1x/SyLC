// Variable refresh (G-Sync), as the NVIDIA driver tells it for one screen. While a screen is in it, it is
// refreshed when the program in front presents and no longer at its own rate: nothing can then be placed
// refresh by refresh. From an earlier project of the author (src/apps/nvidia_mode.*), 2026-12-19: the reading only.
#pragma once

#include <cstdint>

namespace sj3d {

struct VariableRefresh {
    bool known = false, enabled = false, possible = false, requested = false, in_mode = false;
    // The screen is being refreshed at a program's pace now.
    bool on() const { return known && enabled; }
};

class VariableRefreshWatch {
public:
    explicit VariableRefreshWatch(const wchar_t* device);
    ~VariableRefreshWatch();
    VariableRefreshWatch(const VariableRefreshWatch&) = delete;
    VariableRefreshWatch& operator=(const VariableRefreshWatch&) = delete;
    VariableRefresh look() const;   // a fraction of a millisecond; nothing known without an NVIDIA driver

private:
    struct Held;
    Held* held_;
};

}  // namespace sj3d
