# ============================================================================
#  TaCuda | GPU-accelerated technical analysis | https://tacuda.com
#  Copyright (c) 2024-2026 Paul Deecalov <paul@deecalov.com>
#  SPDX-License-Identifier: Apache-2.0
# ============================================================================
"""Compare native single-series host/device call latency across matched builds."""

import argparse
import csv
import ctypes as ct
import itertools
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/python"))
from batch_graph_capture_sweep import Cuda, find_cudart


def cases():
    # C ABI suffix, input columns, output planes, scalar parameters, storage dtype.
    for name in ("sma_ex", "ema_ex"):
        for storage, compute in ((0, 1), (1, 1), (1, 2), (2, 1), (2, 2)):
            yield name, ("close",), 1, (20, storage, compute), ("f2", "f4", "f8")[storage]
    for name, cols, outputs, params in (
        ("sma", ("close",), 1, (128,)),
        ("wma", ("close",), 1, (20,)),
        ("macd", ("close",), 3, (12, 26, 9, 1)),
        ("macd_line", ("close",), 1, (12, 26)),
        ("macdext", ("close",), 3, (12, 0, 26, 2, 9, 1)),
        ("mavp", ("close", "periods"), 1, (2, 30, 1)),
        ("plus_dm", ("high", "low"), 1, (14,)),
        ("minus_dm", ("high", "low"), 1, (14,)),
        ("kama", ("close",), 1, (14, 2, 30)),
        ("t3", ("close",), 1, (5, 0.7)),
        ("mama", ("close",), 2, (0.5, 0.05)),
        ("bbands", ("close",), 3, (20, 2.0, 2.0)),
        ("stochastic", ("high", "low", "close"), 2, (14, 3)),
        ("rsi", ("close",), 1, (14,)),
        ("atr", ("high", "low", "close"), 1, (14, 0.0)),
        ("natr", ("high", "low", "close"), 1, (14,)),
    ):
        yield name, cols, outputs, params, "f4"


def measure(cuda, libraries, stream, data, spec, mode, orders, reps, writer):
    name, columns, planes, params, dtype = spec
    inputs = [data[key].astype(dtype) for key in columns]
    outputs = [np.empty_like(inputs[0]) for _ in range(planes)]
    size = len(inputs[0])
    resident = mode == "device"
    symbol = "ct_" + name + ("_d" if resident else "")

    with ExitStack() as buffers:
        addresses = []
        for index, array in enumerate(inputs + outputs):
            if resident:
                ptr = ct.c_void_p()
                cuda.check(cuda.cudaMalloc(ct.byref(ptr), array.nbytes), "allocate")
                buffers.callback(cuda.cudaFree, ptr)
                if index < len(inputs):
                    cuda.check(cuda.cudaMemcpy(ptr, array.ctypes.data, array.nbytes, 1), "upload")
                addresses.append(ptr)
            else:
                addresses.append(array.ctypes.data)
        if resident:
            cuda.check(cuda.cudaStreamSynchronize(None), "finish uploads")

        args = [*addresses, size, *params, stream if resident else None]
        argtypes = ([ct.c_void_p] * len(addresses) + [ct.c_int] +
                    [ct.c_float if isinstance(p, float) else ct.c_int for p in params] + [ct.c_void_p])
        functions = {}
        for key, lib in libraries.items():
            fn = getattr(lib, symbol)
            fn.argtypes, fn.restype = argtypes, ct.c_int
            functions[key] = fn

        def call(key):
            status = functions[key](*args)
            if status:
                raise RuntimeError(f"{key} {symbol}{params} returned {status}")
            if resident:
                cuda.check(cuda.cudaStreamSynchronize(stream), "finish device call")

        reference = None
        for index, key in enumerate(libraries):
            for ptr, out in zip(addresses[len(inputs):], outputs):
                out.fill(73 + index)
                if resident:
                    cuda.check(cuda.cudaMemcpy(ptr, out.ctypes.data, out.nbytes, 1), "initialize output")
            if resident:
                cuda.check(cuda.cudaStreamSynchronize(None), "finish initialization")
            call(key)
            if resident:
                for ptr, out in zip(addresses[len(inputs):], outputs):
                    cuda.check(cuda.cudaMemcpy(out.ctypes.data, ptr, out.nbytes, 2), "download")
            if any(not np.isfinite(out).any() for out in outputs):
                raise ValueError(f"{key} {symbol}{params} produced no finite values")
            result = [out.tobytes() for out in outputs]
            if reference is not None and reference != result:
                raise ValueError(f"{key} {symbol}{params} differs from reference at {size} bars")
            reference = result
            for _ in range(3):
                call(key)

        for block, order in enumerate(orders, 1):
            for position, key in enumerate(order, 1):
                times = []
                for _ in range(reps):
                    start = time.perf_counter_ns()
                    call(key)
                    times.append((time.perf_counter_ns() - start) / 1e6)
                writer.writerow([symbol, ",".join(map(str, params)), size, mode,
                                 block, position, key, statistics.median(times)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    parser.add_argument("--bars", nargs="+", type=int, default=[4096, 65536])
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--only", nargs="+", help="indicator names without ct_ or _d")
    parser.add_argument("--cudart-dir")
    parser.add_argument("--csv", type=Path, required=True)
    opts = parser.parse_args()
    if len(opts.lib) not in (2, 3) or len(dict(opts.lib)) != len(opts.lib):
        parser.error("specify two or three uniquely labelled builds")
    if min(opts.bars) < 128 or opts.reps < 1:
        parser.error("use at least 128 bars and one timed call")
    specs = list(cases())
    if opts.only:
        unknown = set(opts.only) - {case[0] for case in specs}
        if unknown:
            parser.error(f"unknown indicators: {sorted(unknown)}")
        specs = [case for case in specs if case[0] in opts.only]
    libraries = {key: ct.CDLL(str(Path(path).resolve())) for key, path in opts.lib}
    orders = list(itertools.permutations(libraries))
    cuda = Cuda(find_cudart(opts.cudart_dir))
    stream = ct.c_void_p()
    cuda.check(cuda.cudaStreamCreateWithFlags(ct.byref(stream), 1), "create stream")
    try:
        with opts.csv.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["symbol", "parameters", "bars", "mode", "block", "position", "build", "median_ms"])
            for size in opts.bars:
                rng = np.random.default_rng(141)
                close = 100 + rng.normal(0, 0.1, size).cumsum()
                spread = rng.uniform(0.1, 2, size)
                data = dict(close=close, high=close + spread, low=close - spread,
                            periods=2 + np.arange(size) % 29)
                for spec in specs:
                    for mode in ("host", "device"):
                        measure(cuda, libraries, stream, data, spec, mode, orders, opts.reps, writer)
    finally:
        cuda.check(cuda.cudaStreamDestroy(stream), "destroy stream")


if __name__ == "__main__":
    main()
