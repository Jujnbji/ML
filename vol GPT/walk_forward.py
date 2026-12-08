"""
Step 1c: walk-forward evaluation of the volatility baselines.

Expanding window: for every block of REFIT_MONTHS months between OOS_START and OOS_END
    1. fit every model on ALL days whose target window ended before the block starts
    2. forecast every day of the block
Stitched together, all forecasts are out of sample (about 3.7 years instead of 2 months).
The test period (from OOS_END on) is never used.

Target at the end of day t: average daily realized variance over the next H days.
Models: yesterday, EWMA r^2 (RiskMetrics 0.94), EWMA RV (lambda re-tuned each block),
        HAR-log, HAR-X (HAR-log + up/down semivariance + negative return + weekday).

Reported per model (all on exactly the same rows):
    QLIKE                main loss, lower = better
    vs REFERENCE (%)     QLIKE difference to the benchmark, 95 % block-bootstrap interval
    typical vol error    median of |forecast vol / realized vol - 1|  ("usually off by x %")
    bias                 + = forecasts too high on average, - = too low  (from mean of realized/forecast)
    blocks better        in how many of the refit blocks the model beat the benchmark
and QLIKE vs the benchmark per year (does the advantage hold in every regime?).

Needs build_daily.py to have run. Run:  python walk_forward.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DAILY = HERE / "data_daily"

# ============================== SETTINGS ==============================
COINS        = None                  # None = all files in data_daily
OOS_START    = "2023-01-01"          # first out-of-sample day (a month start)
OOS_END      = "2026-08-31"          # = start of the test period. "2026-11-01" only once, at the very end!
REFIT_MONTHS = 3                     # refit every quarter
HORIZONS     = [1, 7]                # days ahead
WEEK, MONTH  = 7, 30                 # HAR windows (days)
POOLED       = False                 # False: one regression per coin; True: one for all coins
MIN_TRAIN    = 365                   # a coin needs this many training days to be forecast
LAMBDA_GRID  = np.round(np.arange(0.30, 0.991, 0.01), 2)
LONG_WINDOWS = [90, 365]             # extra long-memory averages added to HAR-X one by one ([] = none)
CALIBRATE    = True                  # also "HAR-X cal": HAR-X times a scale factor fitted on training rows
REFERENCE    = "HAR-X"               # the benchmark the transformer will have to beat
PLOT_COIN    = "BTCUSDT"
BLOCK, N_BOOT, SEED = 10, 2000, 0
# ======================================================================

rng = np.random.default_rng(SEED)
FLOOR = 1e-12
EWMA_RV = "EWMA RV (tuned)"


# ---------------- data and features ----------------
def load():
    data = {}
    for f in sorted(DAILY.glob("*_daily.parquet")):
        sym = f.name.rsplit("_", 1)[0]
        if COINS is None or sym in COINS:
            data[sym] = pd.read_parquet(f)
    if not data:
        raise SystemExit(f"No daily tables in {DAILY}. Run build_daily.py first.")
    return data


def ewma(x, lam):
    """s_t = lam * s_{t-1} + (1 - lam) * x_t (includes day t). NaN days are skipped."""
    out, s = np.full(len(x), np.nan), np.nan
    for i, v in enumerate(x):
        if np.isfinite(v):
            s = v if not np.isfinite(s) else lam * s + (1 - lam) * v
        out[i] = s
    return out


def features(d, h):
    rv = d["rv"]
    f = pd.DataFrame(index=d.index)
    f["rv_d"] = rv
    f["rv_w"] = rv.rolling(WEEK, min_periods=WEEK - 2).mean()
    f["rv_m"] = rv.rolling(MONTH, min_periods=int(0.8 * MONTH)).mean()
    for L in LONG_WINDOWS:                                                   # long-memory averages
        f[f"rv_{L}"] = rv.rolling(L, min_periods=int(0.8 * L)).mean()
    f["rvp_d"], f["rvn_d"] = d["rv_pos"], d["rv_neg"]
    f["neg_ret"] = np.minimum(d["ret"], 0.0)
    f["target"] = pd.concat([rv.shift(-k) for k in range(1, h + 1)], axis=1).mean(axis=1, skipna=False)
    f["weekday"] = (d.index + pd.Timedelta(days=1)).day_of_week             # weekday of tomorrow
    f["t"] = d.index.values.astype("datetime64[D]").astype(np.int64)         # day number
    return f


def design(F, model, long=()):
    lg = lambda c: np.log(np.maximum(F[c].to_numpy(float), FLOOR))
    if model == "HAR-log":
        cols = {"log rv_d": lg("rv_d"), "log rv_w": lg("rv_w"), "log rv_m": lg("rv_m")}
    else:
        cols = {"log rv+_d": lg("rvp_d"), "log rv-_d": lg("rvn_d"), "log rv_w": lg("rv_w"),
                "log rv_m": lg("rv_m"), "neg ret": F["neg_ret"].to_numpy(float)}
        for k, name in enumerate(["Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], start=1):
            cols[name] = (F["weekday"].to_numpy() == k).astype(float)
        for L in long:
            cols[f"log rv_{L}d"] = lg(f"rv_{L}")
    names = ["const", *cols]
    X = np.column_stack([np.ones(len(F)), *cols.values()])
    return X, names


# ---------------- walk-forward ----------------
def day(s):
    return int(np.datetime64(s, "D").astype(np.int64))


def walk_forward(F, ew_r2, ew_rv, h):
    y = F["target"].to_numpy(float)
    ylog = np.log(np.maximum(y, FLOOR))
    t = F["t"].to_numpy()
    starts = pd.date_range(OOS_START, OOS_END, freq=f"{REFIT_MONTHS}MS", inclusive="left")
    starts = np.array([day(s.date()) for s in starts])
    end = day(OOS_END)
    block = np.searchsorted(starts, t + 1, side="right") - 1                 # block of the first target day
    block[(t + 1 < starts[0]) | (t + h >= end)] = -1                         # target must end before OOS_END

    # HAR variants: name -> (base model, long-memory windows)
    specs = {"HAR-log": ("HAR-log", ()), "HAR-X": ("HAR-X", ())}
    for i in range(len(LONG_WINDOWS)):
        long = tuple(LONG_WINDOWS[:i + 1])
        specs["HAR-X " + " ".join(f"+{L}d" for L in long)] = ("HAR-X", long)
    X = {m: design(F, base, long) for m, (base, long) in specs.items()}
    preds = {"yesterday": F["rv_d"].to_numpy(float), "EWMA r2 (0.94)": ew_r2,
             EWMA_RV: np.full(len(F), np.nan)}
    preds.update({m: np.full(len(F), np.nan) for m in specs})
    if CALIBRATE:
        preds["HAR-X cal"] = np.full(len(F), np.nan)
    groups = F["coin"].to_numpy() if not POOLED else np.full(len(F), "all")
    lams, coefs, cal = [], [], []
    for k, a in enumerate(starts):
        now = block == k
        train = (t + h < a) & np.isfinite(y)                                 # target fully known before a

        # EWMA on RV: pick lambda on the training rows only
        score = {lam: qlike(y[train & np.isfinite(e)], e[train & np.isfinite(e)]).mean()
                 for lam, e in ew_rv.items()}
        lam = min(score, key=score.get)
        preds[EWMA_RV][now] = ew_rv[lam][now]
        lams.append(float(lam))

        # HAR regressions on log RV
        for m, (Xm, names) in X.items():
            for g in np.unique(groups[now]):
                ok = train & (groups == g) & np.isfinite(Xm).all(1)
                if ok.sum() < MIN_TRAIN:
                    continue
                beta, *_ = np.linalg.lstsq(Xm[ok], ylog[ok], rcond=None)
                s2 = np.var(ylog[ok] - Xm[ok] @ beta)
                sel = now & (groups == g)
                preds[m][sel] = np.exp(Xm[sel] @ beta + s2 / 2)              # mean, not median
                if m.startswith("HAR-X"):
                    coefs.append({"model": m, "block start": str(np.datetime64(int(a), "D")), "group": g,
                                  **dict(zip(names, beta))})
                if m == "HAR-X" and CALIBRATE:
                    # QLIKE-optimal scale: c = mean(realized / forecast) on the training rows
                    c = np.mean(y[ok] / np.exp(Xm[ok] @ beta + s2 / 2))
                    preds["HAR-X cal"][sel] = c * preds[m][sel]
                    cal.append(c)
    return preds, block, starts, lams, pd.DataFrame(coefs), cal


# ---------------- scoring ----------------
def qlike(y, F):
    x = y / F
    return x - np.log(x) - 1


def block_boot(L, days):
    """Bootstrap column means of L, resampling blocks of BLOCK consecutive days (all coins together)."""
    ud, inv = np.unique(days, return_inverse=True)
    D = len(ud)
    S = np.zeros((D, L.shape[1]))
    np.add.at(S, inv, L)
    N = np.bincount(inv, minlength=D)
    nb = int(np.ceil(D / BLOCK))
    W = np.stack([np.bincount((rng.integers(0, D - BLOCK + 1, nb)[:, None] + np.arange(BLOCK)).ravel()[:D],
                              minlength=D) for _ in range(N_BOOT)])
    return (W @ S) / (W @ N)[:, None]


def score(F, preds, block, h):
    names = list(preds)
    P = np.column_stack([preds[m] for m in names])
    y = F["target"].to_numpy(float)
    ev = (block >= 0) & np.isfinite(y) & (y > 0) & np.isfinite(P).all(1) & (P > 0).all(1)
    y, P, b = y[ev], P[ev], block[ev]
    t = F["t"].to_numpy()[ev]
    L = qlike(y[:, None], P)
    ref = names.index(REFERENCE)
    boots = block_boot(L, t)
    q_ref = L[:, ref].mean()
    per_block = pd.DataFrame(L).groupby(b).mean()

    rows = []
    for j, m in enumerate(names):
        rel = 100 * (boots[:, j] / boots[:, ref] - 1)
        lo, hi = np.percentile(rel, [2.5, 97.5])
        rows.append({
            "model": m,
            "QLIKE": round(float(L[:, j].mean()), 4),
            f"vs {REFERENCE}": "reference" if j == ref else
                               f"{100 * (L[:, j].mean() / q_ref - 1):+.1f}% [{lo:+.1f}, {hi:+.1f}]",
            "typical vol error": f"{100 * np.median(np.abs(np.sqrt(P[:, j] / y) - 1)):.0f}%",
            "bias": f"{100 * (1 / np.mean(y / P[:, j]) - 1):+.0f}%",
            "blocks better": "-" if j == ref else
                             f"{int((per_block[j] < per_block[ref]).sum())}/{len(per_block)}",
        })
    year = pd.to_datetime(t + 1, unit="D").year
    by_year = pd.DataFrame(L, columns=names).groupby(year).mean()
    by_year = 100 * (by_year.div(by_year[REFERENCE], axis=0) - 1)
    by_year.index.name = "year"

    # daily sum over coins of the QLIKE difference to the reference -> cumulative curve
    diff = pd.DataFrame(L - L[:, [ref]], columns=names).groupby(t).sum()
    diff.index = pd.to_datetime(diff.index, unit="D")
    out = pd.DataFrame({"day": pd.to_datetime(t, unit="D"), "coin": F["coin"].to_numpy()[ev],
                        "block": b, "target": y, **{f"F {m}": P[:, j] for j, m in enumerate(names)}})
    info = {"rows": int(ev.sum()), "days": len(np.unique(t)), "coins": len(np.unique(out["coin"]))}
    return pd.DataFrame(rows), by_year.drop(columns=REFERENCE), diff.drop(columns=REFERENCE), out, info


# ---------------- main ----------------
def main():
    data = load()
    out_dir = HERE / "results" / f"walkforward_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True)
    if pd.Timestamp(OOS_END) > pd.Timestamp("2026-08-31"):
        print("WARNING: the evaluation reaches into the test period. Do this once, at the very end.")

    # EWMA series do not depend on the horizon: compute once
    ew_r2 = {c: ewma((d["ret"] ** 2).to_numpy(float), 0.94) for c, d in data.items()}
    ew_rv = {c: {lam: ewma(d["rv"].to_numpy(float), lam) for lam in LAMBDA_GRID} for c, d in data.items()}

    results = {}
    for h in HORIZONS:
        F = pd.concat([features(d, h).assign(coin=c) for c, d in data.items()])
        r2 = np.concatenate([ew_r2[c] for c in data])
        rv = {lam: np.concatenate([ew_rv[c][lam] for c in data]) for lam in LAMBDA_GRID}
        preds, block, starts, lams, coefs, cal = walk_forward(F, r2, rv, h)
        table, by_year, diff, fc, info = score(F, preds, block, h)
        results[h] = (diff, fc, starts)

        print(f"\n=== Horizon {h} day(s): {OOS_START} .. {OOS_END}, refit every {REFIT_MONTHS} months "
              f"({len(starts)} blocks), {info['coins']} coins, {info['days']} days, {info['rows']} forecasts ===")
        print(table.to_string(index=False))
        print(f"\nQLIKE vs {REFERENCE} by year (%, negative = better than {REFERENCE}):")
        print(by_year.round(1).to_string())
        print(f"\nEWMA lambda chosen per block: {lams}")
        if cal:
            print(f"HAR-X calibration factor (realized / forecast on training data): "
                  f"mean {np.mean(cal):.3f}, range {min(cal):.3f} .. {max(cal):.3f}")
        if LONG_WINDOWS:
            big = coefs[coefs["model"] == coefs["model"].iloc[-1]]
            keep = ["log rv_d", "log rv+_d", "log rv-_d", "log rv_w", "log rv_m",
                    *[f"log rv_{L}d" for L in LONG_WINDOWS]]
            keep = [c for c in keep if c in big]
            print(f"Coefficients of '{big['model'].iloc[0]}' (mean over blocks and coins; "
                  f"first and last block):")
            first, last = big["block start"].min(), big["block start"].max()
            print(pd.DataFrame({"mean": big[keep].mean(),
                                first: big[big["block start"] == first][keep].mean(),
                                last: big[big["block start"] == last][keep].mean()}).round(3).to_string())

        table.to_csv(out_dir / f"summary_h{h}.csv", index=False)
        by_year.to_csv(out_dir / f"by_year_h{h}.csv")
        fc.to_csv(out_dir / f"forecasts_h{h}.csv", index=False)
        coefs.to_csv(out_dir / f"harx_coefficients_h{h}.csv", index=False)

    # ---------- figure 1: cumulative QLIKE difference ----------
    fig, ax = plt.subplots(1, len(HORIZONS), figsize=(8 * len(HORIZONS), 5), squeeze=False)
    for a, h in zip(ax[0], HORIZONS):
        diff, _, starts = results[h]
        for m in diff.columns:
            a.plot(diff.index, diff[m].cumsum(), label=m)
        for s in starts:
            a.axvline(np.datetime64(int(s), "D"), color="gray", lw=0.5, alpha=0.4)
        a.axhline(0, color="k", lw=0.8)
        a.set(title=f"Horizon {h} day(s): cumulative QLIKE minus {REFERENCE}",
              ylabel=f"rising = worse than {REFERENCE}", xlabel="day")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Steady slope = consistent difference; a few jumps = a few days decide it. "
                 "Grey lines: refits")
    fig.tight_layout()
    fig.savefig(out_dir / "1_cumulative_qlike.png", dpi=150)

    # ---------- figure 1b: only the HAR variants (zoomed) ----------
    fig, ax = plt.subplots(1, len(HORIZONS), figsize=(8 * len(HORIZONS), 5), squeeze=False)
    for a, h in zip(ax[0], HORIZONS):
        diff, _, starts = results[h]
        for m in [c for c in diff.columns if c.startswith("HAR")]:
            a.plot(diff.index, diff[m].cumsum(), label=m)
        a.axhline(0, color="k", lw=0.8)
        a.set(title=f"Horizon {h} day(s): HAR variants, cumulative QLIKE minus {REFERENCE}",
              ylabel=f"falling = better than {REFERENCE}", xlabel="day")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "1b_cumulative_har_variants.png", dpi=150)

    # ---------- figure 2: forecasts vs realized for one coin ----------
    _, fc, _ = results[HORIZONS[0]]
    s = fc[fc["coin"] == (PLOT_COIN if PLOT_COIN in data else next(iter(data)))]
    fig, ax = plt.subplots(figsize=(15, 5))
    x = s["day"] + pd.Timedelta(days=1)
    ax.plot(x, 100 * np.sqrt(s["target"]), color="gray", lw=0.6, label="realized")
    for m, c in ((REFERENCE, "C3"), ("EWMA r2 (0.94)", "C1")):
        ax.plot(x, 100 * np.sqrt(s[f"F {m}"]), color=c, lw=1, label=f"forecast {m}")
    ax.set(title=f"{s['coin'].iloc[0]}: tomorrow's volatility, out-of-sample forecasts",
           ylabel="daily vol (%)", yscale="log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "2_forecasts.png", dpi=150)
    print(f"\nSaved summaries, yearly tables, forecasts, HAR-X coefficients and 3 figures to {out_dir}")


if __name__ == "__main__":
    main()