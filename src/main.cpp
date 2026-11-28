/* ======================================================================== */
/*  TaCuda | GPU-accelerated technical analysis | https://tacuda.com        */
/*  Copyright (c) 2024-2026 Paul Deecalov <paul@deecalov.com>               */
/*  SPDX-License-Identifier: Apache-2.0                                     */
/* ======================================================================== */
// example_app: minimal smoke example built on the PUBLIC C API only.
// (Indicator classes like tacuda::SMA are internal — since the DLL exports
// just the C ABI + Context, linking against them from an executable is not
// supported.)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <tacuda.h>
#include <tacuda_device.h>

namespace {
void check(ctStatus_t st, const char* what) {
    if (st != CT_STATUS_SUCCESS) {
        std::cerr << what << " failed: " << ct_status_string(st) << " ("
                  << ct_get_last_error() << ")\n";
        std::exit(1);
    }
}

// Outputs keep the length and alignment of the input (the TA-Lib Python
// convention): bars inside the warm-up period are NaN. The first five
// elements of these indicators are therefore all NaN, so print where the
// computed values start, a few values from there, and the last one.
void print_values(const char* name, const std::vector<float>& v) {
    const size_t first = static_cast<size_t>(
        std::find_if(v.begin(), v.end(), [](float x) { return !std::isnan(x); }) - v.begin());
    if (first == v.size()) {
        std::cout << name << ": no computed values (input shorter than the warm-up)\n";
        return;
    }
    const size_t end = std::min(v.size(), first + 5);
    std::cout << name << ": first computed value at index " << first << ": ";
    for (size_t i = first; i < end; ++i) std::cout << v[i] << (i + 1 < end ? ", " : "");
    std::cout << " ... last [" << v.size() - 1 << "]: " << v.back() << "\n";
}
}  // namespace

int main() {
    std::cout << "tacuda " << ct_version() << "\n";

    const int N = 1024;
    std::vector<float> in(N);
    for (int i = 0; i < N; ++i)
        in[static_cast<size_t>(i)] = std::sin(0.01f * i) + 0.5f * std::cos(0.03f * i);

    std::vector<float> out(N, 0.0f);
    std::cout << N << " input bars; indices before the first computed value are NaN (warm-up)\n";

    // Host API: one call per indicator.
    check(ct_sma(in.data(), out.data(), N, 14), "ct_sma");
    print_values("SMA(14)", out);

    check(ct_momentum(in.data(), out.data(), N, 10), "ct_momentum");
    print_values("Momentum(10)", out);

    check(ct_macd_line(in.data(), out.data(), N, 12, 26), "ct_macd_line");
    print_values("MACD line(12,26)", out);

    // Device API: zero-copy pipeline on GPU buffers.
    float* dIn = ct_device_alloc(N);
    float* dOut = ct_device_alloc(N);
    if (!dIn || !dOut) {
        std::cerr << "ct_device_alloc failed\n";
        return 1;
    }
    check(ct_device_upload(dIn, in.data(), N, nullptr), "ct_device_upload");
    check(ct_rsi_d(dIn, dOut, N, 14, nullptr), "ct_rsi_d");
    check(ct_device_download(out.data(), dOut, N, nullptr), "ct_device_download");
    check(ct_device_sync(nullptr), "ct_device_sync");
    print_values("RSI(14), device API", out);

    ct_device_free(dIn);
    ct_device_free(dOut);
    ct_device_buffer_pool_cleanup();
    return 0;
}
