#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>

int main() {
    auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devices.size() != 1 || !devices[0].has(sycl::aspect::fp64)) {
        std::cerr << "Expose exactly one FP64-capable GPU tile\n";
        return 1;
    }
    sycl::queue q(devices[0]);
    std::cerr << q.get_device().get_info<sycl::info::device::name>() << '\n';

    constexpr size_t n = size_t{1} << 26;
    constexpr int loops = 8192;
    auto src = sycl::malloc_device<double>(n, q);
    auto dst = sycl::malloc_device<double>(n, q);
    if (!src || !dst) return 1;
    q.fill(src, 1.0, n).wait_and_throw();

    auto best = [&](auto launch, double work) {
        launch().wait_and_throw();
        auto t = std::numeric_limits<double>::max();
        for (int r = 0; r < 5; ++r) {
            auto start = std::chrono::steady_clock::now();
            launch().wait_and_throw();
            t = std::min(t, std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count());
        }
        return work / t / 1e9;
    };

    auto max_block = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    double bw = 0, peak = 0;
    for (size_t block : {256, 512, 1024}) {
        if (block > max_block) continue;
        bw = std::max(bw, best([&] {
            return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(n), sycl::range<1>(block)), [=](sycl::nd_item<1> item) {
                auto i = item.get_global_linear_id();
                dst[i] = src[i];
            });
        }, 16.0 * n));
    }

    for (size_t groups : {1024, 2048, 4096}) {
        for (size_t block : {128, 256}) {
            if (block > max_block) continue;
            peak = std::max(peak, best([&] {
                return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * block), sycl::range<1>(block)),
                    [=](sycl::nd_item<1> item) {
                        auto i = item.get_global_linear_id();
                        double a = src[i], b = a + 1.0, c = a + 2.0, d = a + 3.0;
                        for (int k = 0; k < loops; ++k) {
                            a = sycl::fma(a, 0.9999, 0.001);
                            b = sycl::fma(b, 0.9999, 0.001);
                            c = sycl::fma(c, 0.9999, 0.001);
                            d = sycl::fma(d, 0.9999, 0.001);
                        }
                        dst[i] = a + b + c + d;
                    });
            }, double(groups) * block * loops * 8));
        }
    }

    sycl::free(src, q);
    sycl::free(dst, q);
    if (bw <= 0 || peak <= 0) return 1;
    std::cout << "bandwidth_gb_s," << bw << '\n'
              << "compute_gflops," << peak << '\n';
}
