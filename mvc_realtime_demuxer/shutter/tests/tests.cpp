// Runs every TEST of this folder: no graphics card, no window, no Leap.
#include <cstring>
#include <exception>

#include "check.h"

int main(int argc, char** argv) {
    const char* only = argc > 1 ? argv[1] : nullptr;
    int ran = 0, failed = 0;
    for (const auto& c : sj3d::test::cases()) {
        if (only && !std::strstr(c.name, only)) continue;
        ++ran;
        const int before = sj3d::test::failures();
        try {
            c.run();
        } catch (const std::exception& e) {
            ++sj3d::test::failures();
            std::printf("    exception: %s\n", e.what());
        }
        const bool ok = sj3d::test::failures() == before;
        failed += ok ? 0 : 1;
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", c.name);
        std::fflush(stdout);
    }
    std::printf("%d tests, %d failed\n", ran, failed);
    return failed || ran == 0 ? 1 : 0;
}
