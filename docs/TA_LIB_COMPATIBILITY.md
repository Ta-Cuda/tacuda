# TA-Lib 0.8.3 compatibility in TaCuda 0.9.4

TaCuda 0.9.4 targets **237 functions from TA-Lib 0.8.3**. The native and
Python oracle versions are pinned in `tests/requirements-reference.txt` and
`tests/reference/talib-0.8.3.json`, against upstream commit
[`62021c1d14ef5499505af5547384cab509adf3fc`](https://github.com/TA-Lib/ta-lib/tree/62021c1d14ef5499505af5547384cab509adf3fc).
An older oracle fails the version gate; it cannot silently shrink coverage.
This includes the 201 functions in 0.8.1 and its 36 further additions in 0.8.3.
Unreleased functions on upstream `main` are outside this target.

## APIs and types

New indicators have host, device, host-batch and device-batch entry points.
The complete C surface has **1129 exports**, including 52 streaming exports.
All 811 preceding public symbols and their signatures are retained.
Use the native library and bindings from the same release.

Inputs and real outputs use float32. New integer outputs use signed int32:
FRACTAL flags, SUPERTREND direction, SQZMOM levels, and ZIGZAG direction/pivot
index. Python returns `np.int32`, Node returns `Int32Array`, and C# uses
`int[]`/`int[][]`. Historical float candle/index APIs keep their original
types. HA and ICHIMOKU each have four separate output arrays.

```python
import numpy as np
import tacuda

rma = tacuda.rma(close, 14)
hma = tacuda.hma(close, 14)
zlema = tacuda.zlema(close, 14)
line, direction = tacuda.supertrend_batch(high_rows, low_rows, close_rows, 10, 3.0)
assert line.dtype == np.float32 and direction.dtype == np.int32
```

`MAType` values 0-8 retain SMA through T3; the extension is:

| Value | Type | Meaning |
| ---: | --- | --- |
| 9 | HMA | Hull moving average |
| 10 | DISABLED | Identity, no smoothing |
| 11 | DEFAULT | Enclosing function's default; ordinary MACD uses EMA |
| 12 | ZLEMA | Zero-lag EMA |
| 13 | RMA | Wilder smoothing |
| 14 | VIDYA | Variable-index dynamic average |
| 15 | ALMA | Arnaud Legoux moving average |

MA/MAVP/MACDEXT and selectable-MA composites support these modes.
`pvo_ma`, `bbands_ma`, `stochastic_ma`, `stochf_ma` and `stochrsi_ma` add
selectable smoothing; APO/PPO retain their existing `_ma` names. Standalone
ALMA/VIDYA options are not encoded in MAType; fixed upstream defaults apply
there. Scalar arguments are explicit in the generated TaCuda APIs.

Names with different historical definitions remain separate:

| TA-Lib definition | Compatible TaCuda API | Existing API preserved |
| --- | --- | --- |
| ASI with limit-move scaling | `asi_wilder(..., limitMove)` | Club `asi` |
| Sample-adjusted Fisher kurtosis | `kurtosis_unbiased(..., period)` | Population `kurtosis` |
| Selectable-MA volume oscillator | `pvo_ma(..., fastPeriod, slowPeriod, maType)` | EMA `pvo` |

## Float32 stochastic oscillators

The original STOCH, STOCHF and STOCHRSI entry points compute in float32:

| Indicator | Entry points |
| --- | --- |
| STOCH | `ct_stochastic`, `ct_stochastic_d`, `ct_stochastic_batch`, `ct_stochastic_batch_d` |
| STOCHF | `ct_stochf`, `ct_stochastic_fast_d`, `ct_stochf_batch`, `ct_stochf_batch_d` |
| STOCHRSI | `ct_stochrsi`, `ct_stochrsi_d`, `ct_stochrsi_batch`, `ct_stochrsi_batch_d` |

Window extremes, %K and the moving averages of %K and %D are float32. The
fused STOCH batch kernel keeps the single-series arithmetic and summation
order, so both return the same bits. STOCHRSI takes RSI from the double
Wilder state on rows longer than 1024 bars; on shorter rows its RSI recurrence
is float32 too. Moving these paths to double would change every output that
existing callers get, so they stay float32. The `_ma` variants are the
double-precision path.

TA-Lib computes in double. A value that TA-Lib places exactly on a level can
come out one float32 step to either side, and a strict comparison such as
`%D < 50` then flips. In the 192-symbol portfolio benchmark,
TA-Lib returned slow %D 50.00000000 on bar 6851 of symbol S181 and
`ct_stochastic_batch_d` returned 49.99999619; the strategy made one extra trade.

For agreement with TA-Lib, call the `_ma` variants with MAType 0 (SMA):
`stochastic_ma(high, low, close, k, d, 0, d, 0)` is TA-Lib
`STOCH(k, d, SMA, d, SMA)`, `stochf_ma(high, low, close, k, d, 0)` is
`STOCHF(k, d, SMA)`, and `stochrsi_ma(close, period, k, d, 0)` is
`STOCHRSI(period, k, d, SMA)`. All host, device and batch forms
(`ct_stochastic_ma*`, `ct_stochf_ma*`, `ct_stochrsi_ma*`) run the pinned
TA-Lib 0.8.3 formulas with double intermediates and round only the outputs.

%D against TA-Lib 0.8.3 given the same float32 prices widened to double, on
the 192 × 8192 benchmark portfolio, TaCuda 0.9.3 on an RTX 3090 Ti:

| Indicator | Original: bit-exact | Original: largest difference | `_ma` SMA: bit-exact | `_ma` SMA: largest difference |
| --- | ---: | --- | ---: | --- |
| STOCH (5,3), (12,3), (14,3) | 58.8–58.9% | 3 ulp; one crossing of 50 at (12,3) | 100% | none |
| STOCHF (5,3) | 62.7% | 3 ulp | 100% | none |
| STOCHRSI (14,5,3), 8192-bar rows | 26.8% | 6.9e-4 | 93.4% | 6.9e-13, next to zero |
| STOCHRSI (14,5,3), 1000-bar rows | 19.8% | 6.0e-4; one crossing of 80 | 94.4% | 3.6e-13, next to zero |

The remaining STOCHRSI `_ma` differences are rolling-sum residuals at values
below 1e-12, where TA-Lib's own SMA leaves residuals as well. Every value at or
above 1 matched.

Every path takes float32 prices. When TA-Lib receives the original double
prices, the rounding of the inputs alone changes results: on the same
portfolio, STOCH(12,3) differed by up to 34 ulp and crossed 50 seven times on
the original path and six times on `_ma`, out of 1,569,984 values. Matching a
double TA-Lib at thresholds therefore also needs prices that are exact in
float32.

The `_ma` forms cost more on long rows except for STOCHRSI. Host batches,
median milliseconds including upload and download:

| Call | 192 × 8192 | 4000 × 234 |
| --- | ---: | ---: |
| `stochastic_batch` / `stochastic_ma_batch` | 5.3 / 23.2 | 3.1 / 3.8 |
| `stochf_batch` / `stochf_ma_batch` | 5.3 / 19.9 | 3.1 / 3.6 |
| `stochrsi_batch` / `stochrsi_ma_batch` | 238.6 / 22.5 | 2.3 / 2.8 |

`ct_stochastic_fast_d`, `ct_stochf_batch` and `ct_stochf_batch_d` accept
`dMaType` but always smooth %D with SMA. Use `stochf_ma` for other types.

Reproduce with `python benchmarks/stochastic_precision.py --timing`. It builds
the portfolio prices in memory with the same formula as
`benchmarks/generate_strategy_portfolio.py`.

## Numerical changes in 0.9.3

GPU RSI maintains double-precision Wilder state and writes the requested output type. This preserves equal RSI values on the flat-price pivot regression fixture.

## Numerical changes in 0.9.2

All six Hilbert functions share build-generated phase weights across the host
and device. On flat input, a tiny change in the weights can move DC phase by
many degrees and flip HT_TRENDMODE. The regression compares host outputs bit
for bit across libm FMA modes and checks GPU agreement per indicator.
SUM and STDDEV recover after a NaN exits the rolling window. STDDEV uses
centered moments to preserve small variations around a large offset.

## Numerical migration from 0.9.0

Flat RSI and IMI now return neutral **50**. WILLR preserves NaNs and clips
to [-100, 0]. Equal extrema select the newest index. NATR uses an exact-zero
close guard, including very small prices. NVI/PVI align leading NaNs while
retaining deterministic double product scans. The release also corrects
STOCH's minimum sufficient length, PVO warmup, CORREL's long-offset accuracy,
and BBANDS/BETA/Hilbert reproducibility and precision.

New reference-backed formulas align leading NaNs like the NumPy oracle;
middle NaNs follow each formula's own propagation/recovery rules. Real warmup
is NaN; new integer warmup is zero. ZIGZAG tracks causal state and its pivot
indices refer to the original row. FRACTAL emits confirmation flags, not
pivot prices. Display shifts do not physically shift output buffers.

These corrections also apply with `TACUDA_BATCH_FUSED=0`. Pin 0.9.0 to
reproduce its historical outputs. Tolerance-based oracle acceptance does not
claim bitwise identity for every function or parameter combination.

## GPU execution and limits

The new backend compiles licensed upstream batch formulas as CUDA device
functions, with double intermediates and independent per-row state. One
kernel processes rows using private caller-stream scratch. It ignores
`maxConcurrency` and is independent of the legacy fused dispatcher switch.
Existing optimized ordinary MACD and NVI/PVI paths remain available.
MAVP and MACDEXT now use the reference backend for exact seeding and NaN
semantics, including their older MA types. Compared with 0.9.0 this can
increase scratch requirements and substantially reduce long-history
throughput; use ordinary MACD for its existing optimized EMA path.

Scratch reserves 64 doubles per bar plus 512 doubles per active worker.
Workers share a 256 MiB budget; one longer row can exceed it (about 488 MiB
for a million bars). This is a correctness baseline. Long sequential rows,
large selection windows and unusual recursive MA combinations may be slow.
Historical speedups apply to their measured workloads, not to every new
indicator. Graphs using scratch include memory nodes and require memory-pool
support; unsupported devices receive `CT_STATUS_UNSUPPORTED` during capture.
Eager execution remains available. Allocation-free legacy fused graphs keep
their one-node contract. See [batch API](BATCH_API.md).

Full function coverage does not extend the public incremental API beyond its
existing ten families. Automatic stabilization and display-shift query APIs
are separate compatibility surfaces. Ordinary unstable periods are zero.
The curated upstream source and generated formulas retain their BSD notices;
packaged notices are in `THIRD_PARTY_NOTICES.txt`.

## Validation

The expanded corpus checks 237 names with 241 parameter specs over eight
datasets: **1928/1928 cells passed**, with no exclusions and all candle
patterns activated. New/changed API checks passed **1544/1544** at both 512
and 32 bars. Integer outputs are compared exactly; new real values use
`rtol=atol=2e-5`, including NaN/Inf behavior. Legacy specs retain their
per-formula tolerances and exact candle signal comparisons.

Typed host/device/batch, row permutation/count, buffer guards and graph replay
passed for 85 families. Compute Sanitizer memcheck/initcheck reported zero
errors for the 80 reference-backed families on Linux/RTX 3090 Ti/CUDA 12.8.
This sanitizer statement does not cover every legacy CUB path.
The existing streaming corpus passed 839/839 cells.

Run the pinned oracle, `benchmarks/differential_corpus.py`,
`tests/python/talib08_corpus.py`, `tests/python/talib08_batch_contract.py` and
CTest to reproduce. Release-specific platform and package receipts are
recorded in [operations](OPERATIONS.md).
