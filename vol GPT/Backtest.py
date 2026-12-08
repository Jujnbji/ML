"""
Step 4: are better volatility forecasts worth money?  Backtest of long positions.

How we trade (per coin, then an equal-weight portfolio of all coins):
    At the end of a rebalancing day t (00:00 UTC) we read the out-of-sample forecast made at that
    moment, set the weight w for the coming period and trade from the old weight to the new one.
        daily  : forecast of tomorrow's variance (forecasts_h1), new weight every day
        weekly : forecast of the mean variance of the next 7 days (forecasts_h7), new weight every
                 REBALANCE_WEEKDAY, held for the whole week
    Strategies:
        buy & hold      w = 1
        vol target      w = min(sigma_ref / sigma_hat, W_MAX)          sigma_hat = sqrt(forecast)
        exit rule       w = 1 if sigma_hat <= EXIT_K * sigma_ref else 0
    sigma_ref = the coin's normal daily volatility: median before OOS_START ("pre-oos", fixed)
                or median of the past REF_DAYS days ("rolling", adapts to the market).
    Daily return of a coin position:  w * r_coin - COST * |change of w| - BORROW * max(w - 1, 0) / 365
    (cash earns 0; weights are kept constant within the period; the equal-weight mix of coins is
     rebalanced daily without cost.)
    Every setup in SETUPS is run: rebalancing frequency x maximum weight (W_MAX > 1 = leverage).

Forecast models: perfect foresight ("oracle", the upper limit), yesterday, EWMA r^2, HAR-X,
HAR-X +leverage, the transformer - from the newest results/walkforward_*, plus_*, voltf_* folders.
Reported: annual return, volatility, Sharpe, max drawdown, average weight, turnover, and the Sharpe
difference to buy & hold with a 95 % block-bootstrap interval.

Run:  python backtest.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import walk_forward as wf

# ============================== SETTINGS ==============================
SOURCES = {                                  # results folder prefix -> forecast columns to use
    "walkforward": ["yesterday", "EWMA r2 (0.94)", "HAR-X"],
    "plus": ["HAR-X +leverage"],
    "voltf": ["VolTransformer"],
}
SETUPS = [("daily", 1.0), ("daily", 2.0), ("weekly", 1.0), ("weekly", 2.0)]   # (rebalancing, W_MAX)
REBALANCE_WEEKDAY = 6                        # weekly: decide at the end of Sunday (0 = Monday)
SIGMA_REF   = "pre-oos"                      # "pre-oos" (fixed) or "rolling" (median of past REF_DAYS)
REF_DAYS    = 365
OOS_START   = "2023-01-01"
COST_BP     = 10                             # cost per unit of weight traded
BORROW_RATE = 0.10                           # yearly cost of borrowed money for weights above 1
EXIT_K      = 1.5                            # exit rule: out when forecast vol > EXIT_K x normal vol
BLOCK, N_BOOT, SEED = 20, 2000, 0
# ======================================================================

rng = np.random.default_rng(SEED)
RESULTS = HERE / "results"


def load_forecasts(h):
    merged, used = None, []
    for prefix, models in SOURCES.items():
        folders = sorted(RESULTS.glob(f"{prefix}_*"))
        files = [f / f"forecasts_h{h}.csv" for f in folders if (f / f"forecasts_h{h}.csv").exists()]
        if not files:
            print(f"  h={h}: no {prefix}_* results - skipping {models}")
            continue
        df = pd.read_csv(files[-1], parse_dates=["day"])
        cols = [f"F {m}" for m in models if f"F {m}" in df]
        keep = df[["day", "coin", "target", *cols]] if merged is None else df[["day", "coin", *cols]]
        merged = keep if merged is None else merged.merge(keep, on=["day", "coin"], how="inner")
        used += [c[2:] for c in cols]
        print(f"  h={h}: {files[-1].parent.name}: {', '.join(c[2:] for c in cols)}")
    merged["F oracle"] = merged["target"]                           # perfect foresight
    merged["day"] = pd.to_datetime(merged["day"], utc=True)
    return merged.dropna(), ["oracle", *used]


def panel(fc, daily):
    """Days x coins arrays: next-day return, reference volatility, and a pivot helper."""
    start = pd.Timestamp(OOS_START, tz="UTC")
    parts = []
    for c, g in fc.groupby("coin"):
        d = daily[c]
        vol = np.sqrt(d["rv"])
        if SIGMA_REF == "rolling":
            ref = vol.rolling(REF_DAYS, min_periods=REF_DAYS // 2).median().reindex(g["day"]).to_numpy()
        else:
            ref = np.full(len(g), vol.loc[:start - pd.Timedelta(days=1)].median())
        nxt = d["ret"].shift(-1).reindex(g["day"]).to_numpy()          # log return of day t+1
        parts.append(g.assign(r_next=np.expm1(nxt), sig_ref=ref))
    fc = pd.concat(parts).dropna(subset=["r_next", "sig_ref"])
    coins, days = sorted(fc["coin"].unique()), np.sort(fc["day"].unique())
    piv = lambda col: fc.pivot(index="day", columns="coin", values=col).reindex(days)[coins].to_numpy()
    return days, coins, piv("r_next"), piv("sig_ref"), piv


def stats(r, w):
    wealth = np.cumprod(1 + r)
    return {"return p.a.": wealth[-1] ** (365 / len(r)) - 1,
            "vol p.a.": r.std() * np.sqrt(365),
            "Sharpe": r.mean() / r.std() * np.sqrt(365),
            "max drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min(),
            "avg weight": np.nanmean(w),
            "turnover p.a.": np.nansum(np.abs(np.diff(w, axis=0)), axis=0).mean() * 365 / len(w)}


def sharpe_diff_ci(r, r_ref):
    n = len(r)
    nb = int(np.ceil(n / BLOCK))
    sh = lambda x: x.mean() / x.std() * np.sqrt(365)
    d = []
    for _ in range(N_BOOT):
        idx = (rng.integers(0, n - BLOCK + 1, nb)[:, None] + np.arange(BLOCK)).ravel()[:n]
        d.append(sh(r[idx]) - sh(r_ref[idx]))
    return np.percentile(d, [2.5, 97.5])


def run_setup(fc, models, daily, freq, w_max):
    days, coins, R, ref, piv = panel(fc, daily)
    if freq == "weekly":
        decide = pd.DatetimeIndex(days).day_of_week == REBALANCE_WEEKDAY
        first = np.flatnonzero(decide)[0]
        days, R, ref, decide = days[first:], R[first:], ref[first:], decide[first:]
        piv_ = lambda col: piv(col)[first:]
    else:
        decide = np.ones(len(days), bool)
        piv_ = piv

    def hold(w):
        """Keep the weight chosen on a decision day until the next one."""
        w = pd.DataFrame(np.where(decide[:, None], w, np.nan)).ffill().to_numpy()
        return w

    W = {"buy & hold": np.ones_like(R)}
    for m in models:
        s_hat = np.sqrt(piv_(f"F {m}"))
        W[f"vol target | {m}"] = hold(np.minimum(ref / s_hat, w_max))
        W[f"exit rule | {m}"] = hold((s_hat <= EXIT_K * ref).astype(float))

    cost, borrow = COST_BP / 1e4, BORROW_RATE / 365
    rows, port = [], {}
    for name, w in W.items():
        w = np.where(np.isfinite(R), np.nan_to_num(w, nan=1.0), np.nan)
        w0 = np.nan_to_num(w)
        trade = np.abs(np.diff(w0, axis=0, prepend=w0[:1]))
        r = w * R - cost * trade - borrow * np.maximum(w - 1, 0)
        port[name] = np.nanmean(r, axis=1)
        rows.append({"strategy": name, **stats(port[name], w)})
    table = pd.DataFrame(rows)
    ref_r = port["buy & hold"]
    table["Sharpe vs B&H"] = ["reference" if n == "buy & hold" else
                              "{:+.2f} [{:+.2f}, {:+.2f}]".format(table.loc[i, "Sharpe"] - table.loc[0, "Sharpe"],
                                                                *sharpe_diff_ci(port[n], ref_r))
                              for i, n in enumerate(table["strategy"])]
    if w_max > 1:                                   # the exit rule (0 or 1) is the same with and without leverage
        table = table[~table["strategy"].str.startswith("exit rule")].reset_index(drop=True)
    return table, port, days


def main():
    daily = wf.load()
    print("Forecasts used:")
    fcs = {}
    for freq, _ in SETUPS:
        h = 1 if freq == "daily" else 7
        if h not in fcs:
            fcs[h] = load_forecasts(h)
    out = RESULTS / f"backtest_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    fmt = {"return p.a.": "{:+.1%}".format, "vol p.a.": "{:.1%}".format, "Sharpe": "{:.2f}".format,
           "max drawdown": "{:.1%}".format, "avg weight": "{:.2f}".format, "turnover p.a.": "{:.1f}".format}
    show = ["buy & hold", "vol target | oracle", "vol target | HAR-X", "vol target | HAR-X +leverage",
            "vol target | VolTransformer"]
    fig, ax = plt.subplots(2, 2, figsize=(16, 10), squeeze=False)
    for k, (freq, w_max) in enumerate(SETUPS):
        fc, models = fcs[1 if freq == "daily" else 7]
        table, port, days = run_setup(fc, models, daily, freq, w_max)
        print(f"\n=== {freq} rebalancing, max weight {w_max:g}, sigma_ref {SIGMA_REF}, cost {COST_BP} bp, "
              f"borrowing {BORROW_RATE:.0%} p.a. | {pd.Timestamp(days[0]):%Y-%m-%d} .. "
              f"{pd.Timestamp(days[-1]):%Y-%m-%d} ===")
        print(table.to_string(index=False, formatters=fmt))
        table.to_csv(out / f"portfolio_{freq}_wmax{w_max:g}.csv", index=False)
        a = ax.flat[k]
        x = pd.to_datetime(days)
        for n in [s for s in show if s in port]:
            a.plot(x, np.cumprod(1 + port[n]), label=n, color="k" if n == "buy & hold" else None,
                   lw=2 if n == "buy & hold" else 1.2)
        a.set(yscale="log", title=f"{freq} rebalancing, max weight {w_max:g}", ylabel="wealth (start = 1)")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "wealth.png", dpi=150)
    print(f"\nSaved one table per setup and wealth.png to {out}")


if __name__ == "__main__":
    main()