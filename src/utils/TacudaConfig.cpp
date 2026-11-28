/* ======================================================================== */
/*  TaCuda | GPU-accelerated technical analysis | https://tacuda.com        */
/*  Copyright (c) 2024-2026 Paul Deecalov <paul@deecalov.com>               */
/*  SPDX-License-Identifier: Apache-2.0                                     */
/* ======================================================================== */
#include <utils/TacudaConfig.h>
#include <cstdlib>
#include <algorithm>

namespace tacuda {

Config& Config::instance() {
    static Config cfg = []() {
        Config c;
        c.loadFromEnvironment();
        return c;
    }();
    return cfg;
}

void Config::loadFromEnvironment() {
    // Helper lambda
    auto getInt = [](const char* name, int defaultVal) -> int {
        if (const char* s = std::getenv(name)) return std::max(0, std::atoi(s));
        return defaultVal;
    };
    auto getBool = [](const char* name, bool defaultVal) -> bool {
        if (const char* s = std::getenv(name)) return s[0] != '0';
        return defaultVal;
    };

    // Batch layout of one concatenated input
    batch.count     = std::max(1, getInt("TACUDA_BATCH_COUNT", batch.count));
    batch.seriesLen = getInt("TACUDA_SERIES_LEN", batch.seriesLen);
    batch.timeMajor = getBool("TACUDA_TIME_MAJOR", batch.timeMajor);

    // SMA
    sma.blockSize             = getInt("TACUDA_SMA_BLOCK_SIZE", sma.blockSize);
    sma.smallWindowThreshold  = getInt("TACUDA_SMA_SMALL_T", sma.smallWindowThreshold);
    sma.warpWindowThreshold   = getInt("TACUDA_SMA_WARP_T", sma.warpWindowThreshold);
    sma.gridStrideFactor      = getInt("TACUDA_SMA_GRID_FACTOR", sma.gridStrideFactor);
    sma.maxSharedBytes        = getInt("TACUDA_SMA_MAX_SHARED", sma.maxSharedBytes);
    sma.preferPrefixForLarge  = getBool("TACUDA_SMA_PREFER_PREFIX", sma.preferPrefixForLarge);
    sma.enableWarp            = getBool("TACUDA_SMA_ENABLE_WARP", sma.enableWarp);
    sma.prefixPreferThreshold = getInt("TACUDA_SMA_PREFIX_T", sma.prefixPreferThreshold);

    // WMA
    wma.blockSize             = getInt("TACUDA_WMA_BLOCK_SIZE", wma.blockSize);
    wma.smallWindowThreshold  = getInt("TACUDA_WMA_SMALL_T", wma.smallWindowThreshold);
    wma.warpWindowThreshold   = getInt("TACUDA_WMA_WARP_T", wma.warpWindowThreshold);
    wma.maxSharedBytes        = getInt("TACUDA_WMA_MAX_SHARED", wma.maxSharedBytes);
    wma.preferPrefixForLarge  = getBool("TACUDA_WMA_PREFER_PREFIX", wma.preferPrefixForLarge);
    wma.enableWarp            = getBool("TACUDA_WMA_ENABLE_WARP", wma.enableWarp);
    wma.prefixPreferThreshold = getInt("TACUDA_WMA_PREFIX_T", wma.prefixPreferThreshold);
    wma.enableVector          = getBool("TACUDA_WMA_ENABLE_VEC", wma.enableVector);

    // EMA
    ema.blockSize = getInt("TACUDA_EMA_BLOCK_SIZE", ema.blockSize);
}

} // namespace tacuda
