"""
Step 1a: turn intraday candles into one row per coin and UTC day.

For every day D we use the 288 five-minute log returns r_1 .. r_288 (from 00:00 to 24:00 UTC):

    rv      = sum r_i^2                  realized variance  (how much the price moved that day)
    rv_pos  = sum r_i^2 over r_i > 0     upside semivariance
    rv_neg  = sum r_i^2 over r_i < 0     downside semivariance   (rv = rv_pos + rv_neg)
    ret     = sum r_i                    daily log return
    range   = log(max high / min low)    high-low range of the day
    qvol    = traded volume in USDT
    coverage = share of the 288 returns that exist (exchange outages)

Days with coverage < MIN_COVERAGE are set to NaN; slightly incomplete days are scaled up
to a full day (rv * 288 / n).

Saves <this folder>/data_daily/<SYMBOL>_daily.parquet.
Run:  python build_daily.py   (place anywhere inside the ML project)
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "tokenizer.py").exists())

# ============================== SETTINGS ==============================
SOURCE       = "5m"          # "5m": data5min/raw/*_5m.parquet (20 coins, since 2021); "1m": data/raw/*_1m.parquet
SAMPLE_MIN   = 5             # minutes between the returns used for realized variance
MIN_COVERAGE = 0.9           # days with fewer existing returns become NaN
OUT          = HERE / "data_daily"
# ======================================================================


def daily_table(df, step):
    """df: candles with UTC open-time index; step: candle length in minutes."""
    df = df.sort_index()
    close_time = df.index + pd.Timedelta(minutes=step)               # when the close price is observed
    on_grid = np.asarray(close_time.minute % SAMPLE_MIN == 0)
    t = close_time[on_grid]
    lp = np.log(df["close"].to_numpy(float)[on_grid])

    # return over [t_{k-1}, t_k], valid only if the two prices are exactly SAMPLE_MIN apart
    r = np.diff(lp)
    r[np.diff(t.values) != np.timedelta64(SAMPLE_MIN, "m")] = np.nan
    start = t[:-1]                                                    # interval start decides the day
    day = start.floor("D")

    per_day = 1440 // SAMPLE_MIN
    g = pd.DataFrame({"r": r, "r2": r ** 2, "day": day})
    g["r2_pos"] = np.where(g["r"] > 0, g["r2"], 0.0)
    g["r2_neg"] = np.where(g["r"] < 0, g["r2"], 0.0)
    g = g[np.isfinite(g["r"])]
    agg = g.groupby("day").agg(n=("r", "size"), rv=("r2", "sum"), rv_pos=("r2_pos", "sum"),
                               rv_neg=("r2_neg", "sum"), ret=("r", "sum"))
    agg["coverage"] = agg["n"] / per_day
    scale = per_day / agg["n"]
    for col in ("rv", "rv_pos", "rv_neg"):
        agg[col] *= scale                                             # fill in a few missing returns

    # range and volume from all candles of the day
    candle_day = df.index.floor("D")
    qv = df["quote_volume"] if "quote_volume" in df else df["volume"] * df["close"]
    extra = pd.DataFrame({"high": df["high"].to_numpy(float), "low": df["low"].to_numpy(float),
                          "qvol": qv.to_numpy(float), "day": candle_day})
    extra = extra.groupby("day").agg(high=("high", "max"), low=("low", "min"), qvol=("qvol", "sum"))
    agg = agg.join(extra)
    agg["range"] = np.log(agg["high"] / agg["low"])

    full = pd.date_range(agg.index.min(), agg.index.max(), freq="D", tz="UTC")
    agg = agg.reindex(full)                                           # missing days appear as NaN rows
    bad = ~(agg["coverage"] >= MIN_COVERAGE)
    agg.loc[bad, ["rv", "rv_pos", "rv_neg", "ret", "range"]] = np.nan
    agg.index.name = "day"
    return agg[["rv", "rv_pos", "rv_neg", "ret", "range", "qvol", "coverage"]]


def main():
    folder, step = (ROOT / "data5min" / "raw", 5) if SOURCE == "5m" else (ROOT / "data" / "raw", 1)
    files = sorted(folder.glob(f"*_{SOURCE}.parquet"))
    if not files:
        raise SystemExit(f"No *_{SOURCE}.parquet files in {folder}")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'coin':10s} {'first day':>11s} {'last day':>11s} {'days':>6s} {'NaN':>5s} "
          f"{'daily vol %':>12s}")
    for f in files:
        sym = f.name.rsplit("_", 1)[0]
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index, utc=True)
        d = daily_table(df, step)
        d.to_parquet(OUT / f"{sym}_daily.parquet")
        vol = 100 * np.sqrt(d["rv"].median())
        print(f"{sym:10s} {d.index[0]:%Y-%m-%d} {d.index[-1]:%Y-%m-%d} {len(d):6d} "
              f"{int(d['rv'].isna().sum()):5d} {vol:12.2f}")
    print(f"\nSaved {len(files)} daily tables to {OUT}")


if __name__ == "__main__":
    main()