# ============================================================================
#  TaCuda | GPU-accelerated technical analysis | https://tacuda.com
#  Copyright (c) 2024-2026 Paul Deecalov <paul@deecalov.com>
#  SPDX-License-Identifier: Apache-2.0
# ============================================================================
"""Generate the two deterministic OHLCV portfolios used in the November 2026 benchmark."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def write_portfolio(destination: Path, symbols: int, bars: int) -> None:
    folder = destination / f"data-{symbols}x{bars}"
    folder.mkdir(parents=True, exist_ok=True)
    index = np.arange(bars)
    weekdays = np.busday_offset(np.datetime64("2019-01-01"), index)
    timestamps = weekdays.astype("datetime64[s]").astype("i8")
    manifest = hashlib.sha256()

    for symbol in range(symbols):
        rng = np.random.Generator(np.random.PCG64(142857 + symbol))
        initial = 120000 + symbol * 124
        trend = np.where(((index + symbol * 37) // 211) % 2 == 0, 18, -18)
        close = initial + (rng.integers(-260, 261, bars) + trend).cumsum()
        opens = np.r_[initial, close[:-1]] + rng.integers(-45, 46, bars)
        highs = np.maximum(opens, close) + rng.integers(1, 145, bars)
        lows = np.minimum(opens, close) - rng.integers(1, 145, bars)
        volumes = rng.integers(100, 3500, bars)

        path = folder / f"S{symbol:03}.csv"
        with path.open("w", encoding="ascii", newline="\n") as output:
            output.write("timestamp,open,high,low,close,volume\n")
            for ts, o, h, l, c, vol in zip(timestamps, opens, highs, lows, close, volumes):
                output.write(f"{ts},{o/1024:.7f},{h/1024:.7f},{l/1024:.7f},{c/1024:.7f},{vol}\n")
        manifest.update(path.name.encode("ascii") + b"\0" + hashlib.sha256(path.read_bytes()).digest())

    digest = manifest.hexdigest()
    (folder / "hash.txt").write_text(digest, encoding="ascii")
    print(folder.name, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="directory for the two portfolios")
    args = parser.parse_args()
    for shape in ((96, 4096), (192, 8192)):
        write_portfolio(args.destination, *shape)
