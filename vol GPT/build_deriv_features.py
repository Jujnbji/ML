"""
Step 3b: hourly and daily features from the derivatives data (+ spot data for the basis).

Every value is placed at the END of the hour/day in which it is known (no look-ahead):
    basis        futures price vs spot price, bp            (eager leveraged buyers -> positive)
    perp_share   log(futures volume / spot volume)          (how much trading is leveraged)
    perp_taker   futures taker-buy share - 0.5              (aggressive buying vs selling)
    funding      latest funding rate, bp per 8 h            (cost of holding leveraged longs)
    log_oi       log open interest in USD; d_log_oi = change (leverage building up / unwinding)
    ls_ratio     accounts long / accounts short             (crowd positioning)
    log_iv       log of the implied DAILY variance from DVOL: (DVOL/100)^2 / 365
                 BTC and ETH use their own DVOL, all other coins use BTC's (market-wide fear)
Daily features (one row per coin and day t, known at the end of day t):
    fund_d, fund_7   mean funding of day t / of the last 7 days
    d_oi_1, d_oi_7   change of log open interest over 1 / 7 days
    basis_d, perp_share_d, taker_d, ls_d    day means
    log_iv           at the end of day t
A source that is missing for a coin or a period simply gives NaN there.

Needs download_derivatives.py, build_hourly.py and the 5-min spot data.
Saves <this folder>/data_deriv_hourly/ and data_deriv_daily/.  Run: python build_deriv_features.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "tokenizer.py").exists())

# ============================== SETTINGS ==============================
DERIV   = ROOT / "data_deriv"
SPOT5   = ROOT / "data5min" / "raw"
HOURLY  = HERE / "data_hourly"
OUT_H   = HERE / "data_deriv_hourly"
OUT_D   = HERE / "data_deriv_daily"
MAX_AGE = {"funding": 12, "metrics": 2, "dvol": 3}     # hours a value may be carried forward
# ======================================================================

ONE_H = pd.Timedelta(hours=1)


def read(source, name):
    f = DERIV / source / f"{name}.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()


def asof(series, times, max_age_h):
    """Last value with timestamp <= each time (NaN if older than max_age_h hours)."""
    s = series.dropna()
    out = np.full(len(times), np.nan)
    if s.empty:
        return out
    si = s.index.values.astype("datetime64[ns]")                      # same unit on both sides
    ti = times.values.astype("datetime64[ns]")
    i = np.searchsorted(si, ti, side="right") - 1
    ok = i >= 0
    age = (ti[ok] - si[i[ok]]) / np.timedelta64(1, "h")
    vals = s.to_numpy(float)[i[ok]]
    vals[age > max_age_h] = np.nan
    out[ok] = vals
    return out


def col(df, *keys):
    """First column whose name contains all keys (metrics files have long names)."""
    if df is None:
        return None
    for c in df.columns:
        if all(k in c for k in keys):
            return df[c]
    return None


def hourly_features(sym, iv_btc):
    hb = pd.read_parquet(HOURLY / f"{sym}_hourly.parquet")
    hb.index = pd.to_datetime(hb.index, utc=True)
    grid = hb.index
    end = grid + ONE_H                                              # each row describes hour [h, h + 1)
    f = pd.DataFrame(index=grid)

    spot = pd.read_parquet(SPOT5 / f"{sym}_5m.parquet")
    spot.index = pd.to_datetime(spot.index, utc=True)
    spot_close = spot["close"].resample("1h").last().reindex(grid)
    p = read("perp", sym)
    if p is not None:
        p = p.reindex(grid)
        f["basis"] = (1e4 * (p["close"] / spot_close - 1)).clip(-500, 500)
        f["perp_share"] = np.log((p["quote_volume"] + 1) / (hb["qvol"] + 1))
        f["perp_taker"] = p["taker_buy_quote_volume"] / p["quote_volume"].where(p["quote_volume"] > 0) - 0.5
    fu = read("funding", sym)
    if fu is not None:
        f["funding"] = 1e4 * asof(fu["funding_rate"], end, MAX_AGE["funding"])
    m = read("metrics", sym)
    oi, ls = col(m, "open_interest_value"), col(m, "count_long_short")
    if oi is not None:
        f["log_oi"] = np.log(asof(oi.where(oi > 0), end, MAX_AGE["metrics"]))
        f["d_log_oi"] = f["log_oi"].diff()
    if ls is not None:
        f["ls_ratio"] = asof(ls, end, MAX_AGE["metrics"])
    own = read("dvol", sym.replace("USDT", ""))
    iv = own if own is not None else iv_btc
    if iv is not None:
        # DVOL candle starting at h closes at h + 1: it belongs to hour h
        f["log_iv"] = np.log((iv["close"].reindex(grid) / 100) ** 2 / 365)
    return f, hb, p, fu


def daily_features(f, hb, p, fu):
    day = f.index.floor("D")
    g = f.groupby(day)
    d = pd.DataFrame(index=g.size().index)
    if fu is not None:
        fd = (1e4 * fu["funding_rate"]).groupby(fu.index.floor("D")).mean()   # payments within day t
        d["fund_d"] = fd.reindex(d.index)
        d["fund_7"] = d["fund_d"].rolling(7, min_periods=5).mean()
    if "log_oi" in f:
        d["log_oi"] = g["log_oi"].last()
        d["d_oi_1"] = d["log_oi"].diff()
        d["d_oi_7"] = d["log_oi"] - d["log_oi"].shift(7)
    if "basis" in f:
        d["basis_d"] = g["basis"].mean()
        pq = p["quote_volume"].groupby(day).sum(min_count=12)
        sq = hb["qvol"].groupby(day).sum(min_count=12)
        d["perp_share_d"] = np.log((pq + 1) / (sq + 1))
        d["taker_d"] = g["perp_taker"].mean()
    if "ls_ratio" in f:
        d["ls_d"] = g["ls_ratio"].mean()
    if "log_iv" in f:
        d["log_iv"] = g["log_iv"].last()
    d.index.name = "day"
    return d


def main():
    OUT_H.mkdir(exist_ok=True)
    OUT_D.mkdir(exist_ok=True)
    iv_btc = read("dvol", "BTC")
    coins = sorted(f.name.rsplit("_", 1)[0] for f in HOURLY.glob("*_hourly.parquet"))
    rows = []
    for sym in coins:
        f, hb, p, fu = hourly_features(sym, iv_btc)
        d = daily_features(f, hb, p, fu)
        f.to_parquet(OUT_H / f"{sym}.parquet")
        d.to_parquet(OUT_D / f"{sym}.parquet")
        first = {c: (f"{d[c].first_valid_index():%Y-%m}" if d[c].notna().any() else "-") for c in d.columns}
        rows.append({"coin": sym, **first})
        print(f"  {sym} done")
    print("\nFirst month with data, per daily feature:")
    print(pd.DataFrame(rows).fillna("-").to_string(index=False))


if __name__ == "__main__":
    main()