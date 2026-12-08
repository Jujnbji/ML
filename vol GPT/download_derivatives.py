"""
Step 3a: download derivatives data for the volatility models (public, no API key).

    perp      Binance USD-M perpetual futures, 1-hour candles (archive data.binance.vision)
              -> futures price (basis vs spot), futures volume, futures taker-buy volume
    funding   Binance funding rates, every 8 hours (REST API; archive as fallback)
              -> what leveraged longs pay shorts: crowded leverage
    metrics   Binance futures metrics, 5-minute (archive, daily files)
              -> open interest (size of all open positions), long/short ratios, taker ratio
    dvol      Deribit DVOL implied-volatility index, hourly, BTC and ETH (public API)
              -> the options market's forecast of the next 30 days' volatility

The script first searches the archive for the first available month/day (binary search),
so it does not request years of missing files. At the end it prints a coverage table:
which source exists for which coin from when to when. Missing files are skipped.

Saves <ML>/data_deriv/<source>/<SYMBOL>.parquet.  Run:  python download_derivatives.py
Requirements: requests, pandas, pyarrow (all already used by your other downloaders).
"""

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "tokenizer.py").exists())

# ============================== SETTINGS ==============================
SYMBOLS  = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT"]
SOURCES  = ["perp", "funding", "metrics", "dvol"]     # remove what you do not need
START    = "2019-09-01"                             # USD-M perpetuals start in Sept 2019
END      = "2026-10-31"                             # last day to download
DVOL_CURRENCIES = ["BTC", "ETH"]
OUT      = ROOT / "data_deriv"
WORKERS  = 16
# ======================================================================

ARCHIVE = "https://data.binance.vision/data/futures/um"
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
              "n_trades", "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"]
session = requests.Session()


# ---------------- helpers ----------------
def to_utc(ms):
    """Binance timestamps in ms (some newer files in us): detect by size."""
    ms = pd.Series(ms).astype("int64")
    ms = ms.where(ms < 10 ** 14, ms // 1000)
    return pd.to_datetime(ms, unit="ms", utc=True)


def get(url, params=None, tries=3):
    for k in range(tries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if k == tries - 1:
                print(f"    failed: {url} ({e})")
                return None
            time.sleep(2 * (k + 1))


def exists(url):
    try:
        return session.head(url, timeout=30).status_code == 200
    except requests.RequestException:
        return False


def read_zip_csv(content, columns=None):
    with zipfile.ZipFile(io.BytesIO(content)) as zf, zf.open(zf.namelist()[0]) as f:
        df = pd.read_csv(f, header=None)
    if not str(df.iloc[0, 0]).lstrip("-").replace(".", "").isdigit():     # file has a header row
        header, df = df.iloc[0].astype(str).tolist(), df.iloc[1:]
        df.columns = columns if columns and len(columns) == len(header) else header
    elif columns:
        df.columns = columns[:df.shape[1]]
    return df.reset_index(drop=True)


def first_available(periods, url_of):
    """Binary search for the first period whose file exists (files exist from some point on)."""
    lo, hi = 0, len(periods) - 1
    if not exists(url_of(periods[hi])):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if exists(url_of(periods[mid])):
            hi = mid
        else:
            lo = mid + 1
    return lo


def fetch_all(periods, url_of, parse):
    with ThreadPoolExecutor(WORKERS) as pool:
        resps = list(pool.map(lambda p: get(url_of(p)), periods))
    frames = [parse(r.content) for r in resps if r is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------- sources ----------------
def perp(sym):
    months = [str(m) for m in pd.period_range(START, END, freq="M")]
    url = lambda m: f"{ARCHIVE}/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip"
    i = first_available(months, url)
    if i is None:
        return pd.DataFrame()
    df = fetch_all(months[i:], url, lambda c: read_zip_csv(c, KLINE_COLS))
    df["open_time"] = to_utc(df["open_time"])
    df = df.drop(columns=["close_time", "ignore"]).set_index("open_time").astype(float)
    return df[~df.index.duplicated()].sort_index()


def funding(sym):
    start = int(pd.Timestamp(START, tz="UTC").timestamp() * 1000)
    end = int((pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)
    rows = []
    while start < end:
        r = get(FUNDING_URL, {"symbol": sym, "startTime": start, "endTime": end, "limit": 1000})
        if r is None:
            break
        batch = r.json()
        if not isinstance(batch, list) or not batch:
            break
        rows += batch
        start = int(batch[-1]["fundingTime"]) + 1
        time.sleep(0.3)                                                     # stay far below rate limits
    if rows:
        df = pd.DataFrame(rows)
        df.index = to_utc(df["fundingTime"])
        return df[["fundingRate"]].astype(float).rename(columns={"fundingRate": "funding_rate"})
    # fallback: monthly archive files (if the API is not reachable from your network)
    print("    funding API gave nothing, trying the archive")
    months = [str(m) for m in pd.period_range(START, END, freq="M")]
    url = lambda m: f"{ARCHIVE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip"
    i = first_available(months, url)
    if i is None:
        return pd.DataFrame()
    df = fetch_all(months[i:], url, read_zip_csv)
    tcol = next(c for c in df.columns if "time" in c)
    rcol = next(c for c in df.columns if "rate" in c)
    df.index = to_utc(df[tcol])
    return df[[rcol]].astype(float).rename(columns={rcol: "funding_rate"})


def metrics(sym):
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(START, END, freq="D")]
    url = lambda d: f"{ARCHIVE}/daily/metrics/{sym}/{sym}-metrics-{d}.zip"
    i = first_available(days, url)
    if i is None:
        return pd.DataFrame()
    df = fetch_all(days[i:], url, read_zip_csv)
    tcol = "create_time" if "create_time" in df else df.columns[0]
    df.index = pd.to_datetime(df[tcol], utc=True)
    df = df.drop(columns=[c for c in (tcol, "symbol") if c in df]).apply(pd.to_numeric, errors="coerce")
    return df[~df.index.duplicated()].sort_index()


def dvol(cur):
    start = int(pd.Timestamp(START, tz="UTC").timestamp() * 1000)
    end = int((pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)
    rows = []
    while True:
        r = get(DVOL_URL, {"currency": cur, "start_timestamp": start, "end_timestamp": end, "resolution": "3600"})
        if r is None:
            break
        res = r.json().get("result", {})
        rows += res.get("data", [])
        cont = res.get("continuation")
        if not cont or not res.get("data") or cont >= end:
            break
        end = int(cont)                                                     # pages go backwards in time
        time.sleep(0.2)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"])
    df.index = to_utc(df["ts"])
    df = df.drop(columns="ts").astype(float)
    return df[~df.index.duplicated()].sort_index()


# ---------------- main ----------------
def main():
    jobs = [(s, sym, fn) for s, fn in (("perp", perp), ("funding", funding), ("metrics", metrics))
            if s in SOURCES for sym in SYMBOLS]
    if "dvol" in SOURCES:
        jobs += [("dvol", cur, dvol) for cur in DVOL_CURRENCIES]
    coverage = []
    for source, name, fn in jobs:
        print(f"{source:8s} {name} ...", flush=True)
        t0 = time.time()
        df = fn(name)
        (OUT / source).mkdir(parents=True, exist_ok=True)
        if df.empty:
            print("    nothing found")
            coverage.append({"source": source, "symbol": name, "first": "-", "last": "-", "rows": 0})
            continue
        df.to_parquet(OUT / source / f"{name}.parquet")
        coverage.append({"source": source, "symbol": name, "first": f"{df.index[0]:%Y-%m-%d}",
                         "last": f"{df.index[-1]:%Y-%m-%d}", "rows": len(df), "columns": ", ".join(df.columns[:6])})
        print(f"    {len(df):,} rows, {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d} ({time.time() - t0:.0f} s)")
    table = pd.DataFrame(coverage)
    print("\nCoverage:")
    print(table.to_string(index=False))
    table.to_csv(OUT / "coverage.csv", index=False)


if __name__ == "__main__":
    main()