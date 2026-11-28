/* ======================================================================== */
/*  TaCuda | GPU-accelerated technical analysis | https://tacuda.com        */
/*  Copyright (c) 2024-2026 Paul Deecalov <paul@deecalov.com>               */
/*  SPDX-License-Identifier: Apache-2.0                                     */
/* ======================================================================== */
#ifndef TACUDA_CONFIG_H
#define TACUDA_CONFIG_H

/**
 * @file TacudaConfig.h
 * @brief Unified configuration for the TaCuda library.
 *
 * Replaces dozens of per-indicator environment variables with a single
 * configuration structure. Still supports backward-compatible loading
 * from environment variables via loadFromEnvironment().
 *
 * Usage:
 *   // Programmatic:
 *   auto& cfg = tacuda::Config::instance();
 *   cfg.batch.count = 4;
 *   cfg.batch.seriesLen = 1024;
 *
 *   // Or load from environment (called once at first access):
 *   // TACUDA_BATCH_COUNT=4 TACUDA_SERIES_LEN=1024 ./myapp
 *
 * Every field is read by an indicator. A setting that no kernel reads is
 * removed, not kept as a placeholder: a variable that is parsed and then
 * ignored looks like a working knob.
 */

namespace tacuda {

struct Config {
    // ========================================================================
    // Batch processing (shared by RSI, ATR, NATR, BBANDS, MAMA)
    // ========================================================================
    struct Batch {
        int count = 1;
        int seriesLen = 0;      // RSI/BBANDS infer size/count; ATR/NATR/MAMA need an explicit row length
        bool timeMajor = false; // RSI and BBANDS only
    } batch;

    // ========================================================================
    // SMA-specific (advanced tuning)
    // ========================================================================
    struct SMA {
        int blockSize = 256;
        int smallWindowThreshold = 32;
        int warpWindowThreshold = 96;
        int gridStrideFactor = 4;
        int maxSharedBytes = 0;
        bool preferPrefixForLarge = true;
        bool enableWarp = true;
        int prefixPreferThreshold = 96;
    } sma;

    // ========================================================================
    // WMA-specific (advanced tuning)
    // ========================================================================
    struct WMA {
        int blockSize = 256;
        int smallWindowThreshold = 32;
        int warpWindowThreshold = 96;
        int maxSharedBytes = 0;
        bool preferPrefixForLarge = true;
        bool enableWarp = true;
        int prefixPreferThreshold = 96;
        bool enableVector = false;
    } wma;

    // ========================================================================
    // EMA-specific
    // ========================================================================
    struct EMA {
        int blockSize = 256;
    } ema;

    // ========================================================================
    // Singleton access
    // ========================================================================
    static Config& instance();

    // ========================================================================
    // Load from environment (backward compatible)
    // ========================================================================
    void loadFromEnvironment();
};

} // namespace tacuda

#endif // TACUDA_CONFIG_H
