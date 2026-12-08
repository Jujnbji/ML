"""
Step 2a: hourly feature table from intraday candles (input of the volatility transformer).

For every coin and UTC hour (12 five-minute returns r_1 .. r_12):
    rv     = sum r_i^2 (scaled up to 12 returns if a few are missing)   realized variance of the hour
    ret    = sum r_i                                                  return of the hour
    range  = log(max high / min low)                                  high-low range
    qvol   = traded volume in USDT
    taker  = share of the volume bought by takers (aggressive buyers), 0.5 = balanced
    n      = number of existing 5-min returns
Hours with fewer than MIN_RETURNS returns are NaN (the model sees them as "missing").
The index is a complete hourly grid, so hour k of a coin is row k.

Saves <this folder>/data_hourly/<SYMBOL>_hourly.parquet.   Run:  python build_hourly.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "tokenizer.py").exists())

# ============================== SETTINGS ==============================
SOURCE      = "5m"           # "5m": data5min/raw/*_5m.parquet; "1m": data/raw/*_1m.parquet
SAMPLE_MIN  = 5              # minutes between returns
MIN_RETURNS = 9              # of 12 per hour, otherwise the hour is NaN
OUT         = HERE / "data_hourly"
# ======================================================================


def hourly_table(df, step):
    df = df.sort_index()
    close_time = df.index + pd.Timedelta(minutes=step)
    on_grid = np.asarray(close_time.minute % SAMPLE_MIN == 0)
    t = close_time[on_grid]
    lp = np.log(df["close"].to_numpy(float)[on_grid])
    r = np.diff(lp)
    r[np.diff(t.values) != np.timedelta64(SAMPLE_MIN, "m")] = np.nan    # no returns across gaps
    hour = t[:-1].floor("h")                                            # interval start decides the hour

    per_hour = 60 // SAMPLE_MIN
    g = pd.DataFrame({"r": r, "r2": r ** 2, "hour": hour})
    g = g[np.isfinite(g["r"])]
    agg = g.groupby("hour").agg(n=("r", "size"), rv=("r2", "sum"), ret=("r", "sum"))
    agg["rv"] *= per_hour / agg["n"]

    qv = df["quote_volume"] if "quote_volume" in df else df["volume"] * df["close"]
    tb = df["taker_buy_quote_volume"] if "taker_buy_quote_volume" in df else qv * 0.5
    c = pd.DataFrame({"high": df["high"].to_numpy(float), "low": df["low"].to_numpy(float),
                      "qvol": qv.to_numpy(float), "tb": tb.to_numpy(float), "hour": df.index.floor("h")})
    c = c.groupby("hour").agg(high=("high", "max"), low=("low", "min"), qvol=("qvol", "sum"), tb=("tb", "sum"))
    agg = agg.join(c)
    agg["range"] = np.log(agg["high"] / agg["low"])
    agg["taker"] = (agg["tb"] / agg["qvol"]).where(agg["qvol"] > 0, 0.5)

    full = pd.date_range(agg.index.min(), agg.index.max(), freq="h", tz="UTC")
    agg = agg.reindex(full)
    bad = ~(agg["n"] >= MIN_RETURNS)
    agg.loc[bad, ["rv", "ret", "range", "taker"]] = np.nan
    agg.index.name = "hour"
    return agg[["rv", "ret", "range", "qvol", "taker", "n"]]


def main():
    folder, step = (ROOT / "data5min" / "raw", 5) if SOURCE == "5m" else (ROOT / "data" / "raw", 1)
    files = sorted(folder.glob(f"*_{SOURCE}.parquet"))
    if not files:
        raise SystemExit(f"No *_{SOURCE}.parquet files in {folder}")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'coin':10s} {'first hour':>17s} {'hours':>8s} {'missing':>8s} {'hourly vol %':>13s}")
    for f in files:
        sym = f.name.rsplit("_", 1)[0]
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index, utc=True)
        h = hourly_table(df, step)
        h.to_parquet(OUT / f"{sym}_hourly.parquet")
        print(f"{sym:10s} {h.index[0]:%Y-%m-%d %H:%M} {len(h):8d} {int(h['rv'].isna().sum()):8d} "
              f"{100 * np.sqrt(h['rv'].median()):13.3f}")
    print(f"\nSaved {len(files)} hourly tables to {OUT}")


if __name__ == "__main__":
    main()