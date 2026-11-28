# ============================================================================
#  TaCuda | GPU-accelerated technical analysis | https://tacuda.com
#  Copyright (c) 2024-2026 Paul Deecalov <paul@deecalov.com>
#  SPDX-License-Identifier: Apache-2.0
# ============================================================================
"""Compare TaCuda's stochastic oscillators with TA-Lib 0.8.3.

The classic entry points (stochastic, stochf, stochrsi) compute in float32.
Their `_ma` variants run the pinned TA-Lib formulas with double intermediates.
Both are compared here with SMA smoothing. TA-Lib receives the same float32
prices widened to double, so the differences come from the arithmetic. One
extra check gives TA-Lib the unrounded prices to show the effect of float32
inputs alone.

Prices follow benchmarks/generate_strategy_portfolio.py: 192 symbols x 8192
bars, including its 7-decimal CSV rounding, generated in memory.

    python benchmarks/stochastic_precision.py [--timing]

Needs a CUDA GPU, the tacuda package, NumPy and the TA-Lib 0.8.3 Python wrapper.
"""

import argparse
import time

import numpy as np
import talib
import tacuda

SYMBOLS, BARS = 192, 8192
LEVELS = (20.0, 50.0, 80.0)


def portfolio_prices(symbol):
    index = np.arange(BARS)
    rng = np.random.Generator(np.random.PCG64(142857 + symbol))
    initial = 120000 + symbol * 124
    trend = np.where(((index + symbol * 37) // 211) % 2 == 0, 18, -18)
    close = initial + (rng.integers(-260, 261, BARS) + trend).cumsum()
    opens = np.r_[initial, close[:-1]] + rng.integers(-45, 46, BARS)
    highs = np.maximum(opens, close) + rng.integers(1, 145, BARS)
    lows = np.minimum(opens, close) - rng.integers(1, 145, BARS)
    as_csv = lambda values: np.array([float(f"{v / 1024:.7f}") for v in values])
    return as_csv(highs), as_csv(lows), as_csv(close)


def float_ulps(a, b):
    def ordered(x):
        bits = x.view(np.int32).astype(np.int64)
        return np.where(bits < 0, -(bits & 0x7FFFFFFF), bits)
    return np.abs(ordered(a) - ordered(b))


def report(title, reference, candidates):
    valid = ~np.isnan(reference)
    print(f"{title}: {int(valid.sum())} values")
    for name, values in candidates:
        same_nans = np.array_equal(np.isnan(values), np.isnan(reference))
        got, ref = values[valid], reference[valid]
        diff = np.abs(got.astype(np.float64) - ref)
        crossings = {lv: int(((got < lv) != (ref < lv)).sum()) for lv in LEVELS}
        # Near zero an ulp is tiny, so rolling-sum residuals look huge in ulps.
        away_from_zero = np.abs(ref) >= 1.0
        max_ulp = int(float_ulps(got[away_from_zero], ref[away_from_zero]).max())
        print(f"  {name:23s} NaN mask equal={same_nans} bit-exact={np.mean(diff == 0) * 100:6.2f}% "
              f"max abs={diff.max():.3g} max ulp at |value|>=1: {max_ulp:<3d} "
              f"strict-level crossings={crossings}")


def per_row(rows, fn):
    return np.stack([fn(r) for r in range(rows)]).astype(np.float32)


def median_ms(fn, warmups=2, repeats=7):
    for _ in range(warmups):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return sorted(times)[repeats // 2] * 1e3


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timing", action="store_true", help="also time the host batch calls")
    args = parser.parse_args()

    h64 = np.empty((SYMBOLS, BARS)); l64 = np.empty_like(h64); c64 = np.empty_like(h64)
    for s in range(SYMBOLS):
        h64[s], l64[s], c64[s] = portfolio_prices(s)
    h, l, c = (a.astype(np.float32) for a in (h64, l64, c64))
    H, L, C = (a.astype(np.float64) for a in (h, l, c))
    print(f"tacuda {tacuda.version()}, TA-Lib {talib.__version__}, {SYMBOLS} x {BARS}")

    for k, d in ((5, 3), (12, 3), (14, 3)):
        reference = per_row(SYMBOLS, lambda s: talib.STOCH(H[s], L[s], C[s], k, d, 0, d, 0)[1])
        report(f"STOCH({k},{d}) slow %D", reference, (
            ("stochastic", per_row(SYMBOLS, lambda s: tacuda.stochastic(h[s], l[s], c[s], k, d)[1])),
            ("stochastic_batch", tacuda.stochastic_batch(h, l, c, k, d)[1]),
            ("stochastic_ma SMA", per_row(SYMBOLS, lambda s: tacuda.stochastic_ma(h[s], l[s], c[s], k, d, 0, d, 0)[1])),
        ))

    reference = per_row(SYMBOLS, lambda s: talib.STOCHF(H[s], L[s], C[s], 5, 3, 0)[1])
    report("STOCHF(5,3) fast %D", reference, (
        ("stochf", per_row(SYMBOLS, lambda s: tacuda.stochf(h[s], l[s], c[s], 5, 3)[1])),
        ("stochf_ma SMA", per_row(SYMBOLS, lambda s: tacuda.stochf_ma(h[s], l[s], c[s], 5, 3, 0)[1])),
    ))

    short = c[:, :8000].reshape(-1, 1000).copy()
    for label, rows in (("8192-bar rows", c), ("1000-bar rows", short)):
        reference = per_row(len(rows), lambda r: talib.STOCHRSI(rows[r].astype(np.float64), 14, 5, 3, 0)[1])
        report(f"STOCHRSI(14,5,3) fast %D, {len(rows)} {label}", reference, (
            ("stochrsi", per_row(len(rows), lambda r: tacuda.stochrsi(rows[r], 14, 5, 3)[1])),
            ("stochrsi_batch", tacuda.stochrsi_batch(rows, 14, 5, 3)[1]),
            ("stochrsi_ma SMA", per_row(len(rows), lambda r: tacuda.stochrsi_ma(rows[r], 14, 5, 3, 0)[1])),
        ))

    # TA-Lib on the unrounded prices: float32 inputs alone move the result.
    reference = per_row(SYMBOLS, lambda s: talib.STOCH(h64[s], l64[s], c64[s], 12, 3, 0, 3, 0)[1])
    classic = tacuda.stochastic_batch(h, l, c, 12, 3)[1]
    reference_backed = tacuda.stochastic_ma_batch(h, l, c, 12, 3, 0, 3, 0)[1]
    report("STOCH(12,3) slow %D against TA-Lib on unrounded prices", reference, (
        ("stochastic_batch", classic), ("stochastic_ma_batch SMA", reference_backed)))
    print(f"S181, bar 6851: TA-Lib {reference[181, 6851]:.8f}, stochastic_batch "
          f"{classic[181, 6851]:.8f}, stochastic_ma_batch {reference_backed[181, 6851]:.8f}")

    # The classic STOCHF batch accepts dMaType but smooths with SMA.
    sma = tacuda.stochf_batch(h, l, c, 5, 3, 0)[1]
    ema_requested = tacuda.stochf_batch(h, l, c, 5, 3, 1)[1]
    print("stochf_batch with dMaType=EMA equals dMaType=SMA bit for bit:",
          np.array_equal(sma.view(np.int32), ema_requested.view(np.int32)))

    if args.timing:
        shapes = {"192 x 8192": (h, l, c),
                  "4000 x 234": tuple(np.ascontiguousarray(np.tile(a[:, :234], (21, 1))[:4000]) for a in (h, l, c))}
        print("host batch, median ms of 7 after 2 warm-ups, including upload and download")
        for label, (hh, ll, cc) in shapes.items():
            calls = {
                "stochastic_batch": lambda: tacuda.stochastic_batch(hh, ll, cc, 12, 3),
                "stochastic_ma_batch": lambda: tacuda.stochastic_ma_batch(hh, ll, cc, 12, 3, 0, 3, 0),
                "stochf_batch": lambda: tacuda.stochf_batch(hh, ll, cc, 5, 3, 0),
                "stochf_ma_batch": lambda: tacuda.stochf_ma_batch(hh, ll, cc, 5, 3, 0),
                "stochrsi_batch": lambda: tacuda.stochrsi_batch(cc, 14, 5, 3),
                "stochrsi_ma_batch": lambda: tacuda.stochrsi_ma_batch(cc, 14, 5, 3, 0),
            }
            print(f"  {label}: " + ", ".join(f"{n} {median_ms(fn):.2f}" for n, fn in calls.items()))


if __name__ == "__main__":
    main()
