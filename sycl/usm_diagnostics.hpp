#pragma once

#ifdef QUANTOM_SYCL_USM_DIAGNOSTICS
#include <chrono>
#include <cstdio>

namespace sycl_loits {
class UsmTimer {
    using Clock = std::chrono::steady_clock;
    const char* region;
    Clock::time_point previous = Clock::now();
    const char* names[12];
    double times[12];
    int count = 0;

public:
    explicit UsmTimer(const char* name) : region(name) {}

    void mark(const char* name) {
        const auto now = Clock::now();
        names[count] = name;
        times[count++] = std::chrono::duration<double, std::milli>(now - previous).count();
        previous = now;
    }

    ~UsmTimer() {
        std::fprintf(stderr, "QUANTOM_USM,%s", region);
        for (int i = 0; i < count; ++i)
            std::fprintf(stderr, ",%s,%.9f", names[i], times[i]);
        std::fputc('\n', stderr);
    }
};
}

#define QUANTOM_USM_TIMER(name) ::sycl_loits::UsmTimer usm_timer(name)
#define QUANTOM_USM_MARK(name) usm_timer.mark(name)
#else
#define QUANTOM_USM_TIMER(name) ((void)0)
#define QUANTOM_USM_MARK(name) ((void)0)
#endif
