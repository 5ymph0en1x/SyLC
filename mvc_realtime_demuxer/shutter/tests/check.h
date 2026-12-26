// Carried over unchanged from an earlier project of the author (tests/check.h), 2026-12-19.
// The smallest test harness that does the job: TEST registers, CHECK counts.
#pragma once

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace sj3d::test {

struct Case {
    const char* name;
    std::function<void()> run;
};
inline std::vector<Case>& cases() {
    static std::vector<Case> all;
    return all;
}
inline int& failures() {
    static int count = 0;
    return count;
}
struct Register {
    Register(const char* name, std::function<void()> run) {
        cases().push_back({name, std::move(run)});
    }
};

}  // namespace sj3d::test

#define TEST(id)                                                        \
    static void id();                                                   \
    static const ::sj3d::test::Register id##_registered(#id, id);       \
    static void id()

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            ++::sj3d::test::failures();                                 \
            std::printf("    %s:%d: CHECK(%s)\n", __FILE__, __LINE__,   \
                        #cond);                                         \
        }                                                               \
    } while (0)

// `fmt` describes the values at hand when the check fails.
#define CHECK_MSG(cond, ...)                                            \
    do {                                                                \
        if (!(cond)) {                                                  \
            ++::sj3d::test::failures();                                 \
            std::printf("    %s:%d: CHECK(%s): ", __FILE__, __LINE__,   \
                        #cond);                                         \
            std::printf(__VA_ARGS__);                                   \
            std::printf("\n");                                          \
        }                                                               \
    } while (0)
