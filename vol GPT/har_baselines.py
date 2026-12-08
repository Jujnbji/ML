"""
Step 1b: the baselines a volatility transformer has to beat.

Target: average daily realized variance over the next H days,
    y_t = (rv_{t+1} + ... + rv_{t+H}) / H          (H = 1: tomorrow, H = 7: next week)

Forecasts made at the end of day t, using only days <= t:
    yesterday        y_hat = rv_t                                   (random walk)
    EWMA r^2         RiskMetrics on squared DAILY returns, lambda = 0.94 (the classic)
    EWMA RV          same recursion on realized variance, lambda tuned on the training period
    HAR              rv_{t+1} = b0 + bd rv_t + bw rv_week + bm rv_month          (Corsi 2009)
    HAR-log          the same in logs (log rv is close to normal, so OLS works much better)
    HAR-X            HAR-log + up/down semivariance + negative return + weekday

Fit on the training period (OLS), scored on PERIOD with QLIKE (main loss) and log-MSE.
95 % intervals for "better/worse than HAR": block bootstrap over days (blocks of BLOCK days,
all coins of a day together), because errors of neighbouring days and coins are correlated.
Every model is scored on exactly the same rows.

Needs build_daily.py to have run. Run:  python har_baselines.py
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
COINS      = None                    # None = all files in data_daily, or e.g. ["BTCUSDT", "ETHUSDT"]
PERIODS = {"train": ("2017-08-01", "2026-06-30"), "val": ("2026-06-30", "2026-08-31"),
              "test": ("2026-08-31", "2026-11-01")}
PERIOD     = "val"                   # scored period ("test" only once, at the very end!)
HORIZONS   = [1, 7]                  # days ahead
WEEK, MONTH = 7, 30                  # HAR windows in days (crypto trades 7 days a week)
POOLED     = False                   # False: one regression per coin; True: one for all coins
LAMBDA_GRID = np.round(np.arange(0.70, 0.991, 0.01), 2)
REFERENCE = "HAR-log"
PLOT_COIN  = "BTCUSDT"
BLOCK, N_BOOT, SEED = 10, 2000, 0
# ======================================================================

rng = np.random.default_rng(SEED)
FLOOR = 1e-12
if PERIOD == "test":
    print("WARNING: scoring the test period. Do this once, at the very end.")


# ---------------- data ----------------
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
    """s_t = lam * s_{t-1} + (1 - lam) * x_t, uses x up to and including t. NaN days are skipped."""
    out, s = np.full(len(x), np.nan), np.nan
    for i, v in enumerate(x):
        if np.isfinite(v):
            s = v if not np.isfinite(s) else lam * s + (1 - lam) * v
        out[i] = s
    return out


def features(d, h):
    """One row per day t: everything known at the end of day t, plus the target."""
    rv = d["rv"]
    f = pd.DataFrame(index=d.index)
    f["rv_d"] = rv
    f["rv_w"] = rv.rolling(WEEK, min_periods=WEEK - 2).mean()
    f["rv_m"] = rv.rolling(MONTH, min_periods=int(0.8 * MONTH)).mean()
    f["rvp_d"], f["rvn_d"] = d["rv_pos"], d["rv_neg"]
    f["lev"] = np.minimum(d["ret"], 0.0)                                  # today's loss, 0 if up
    f["r2"] = d["ret"] ** 2
    f["target"] = pd.concat([rv.shift(-k) for k in range(1, h + 1)], axis=1).mean(axis=1, skipna=False)
    f["t1"] = d.index + pd.Timedelta(days=1)                              # first forecast day
    f["th"] = d.index + pd.Timedelta(days=h)                              # last forecast day
    f["weekday"] = (d.index + pd.Timedelta(days=1)).day_of_week          # weekday of tomorrow
    return f


def period_of(f):
    lab = np.full(len(f), "", dtype=object)
    for name, (a, b) in PERIODS.items():
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        lab[((f["t1"] >= a) & (f["th"] < b)).to_numpy()] = name        # whole target inside the period
    return lab


# ---------------- regressions ----------------
def design(f, model):
    lg = lambda c: np.log(np.maximum(f[c].to_numpy(float), FLOOR))
    if model == "HAR":
        cols = {"rv_d": f["rv_d"], "rv_w": f["rv_w"], "rv_m": f["rv_m"]}
    elif model == "HAR-log":
        cols = {"log rv_d": lg("rv_d"), "log rv_w": lg("rv_w"), "log rv_m": lg("rv_m")}
    else:                                                                 # HAR-X
        cols = {"log rv+_d": lg("rvp_d"), "log rv-_d": lg("rvn_d"), "log rv_w": lg("rv_w"),
                "log rv_m": lg("rv_m"), "neg ret": f["lev"]}
        for k, name in enumerate(["Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], start=1):
            cols[name] = (f["weekday"] == k).astype(float)
    X = pd.DataFrame({"const": 1.0, **{k: np.asarray(v, float) for k, v in cols.items()}}, index=f.index)
    y = f["target"].to_numpy(float)
    return X, (y if model == "HAR" else np.log(np.maximum(y, FLOOR)))


def fit_predict(F, model):
    """OLS on training rows (per coin or pooled); returns forecasts in variance units + coefficients."""
    X, y = design(F, model)
    groups = F["coin"] if not POOLED else pd.Series("all", index=F.index)
    pred, coefs = np.full(len(F), np.nan), {}
    for g in groups.unique():
        in_g = (groups == g).to_numpy()
        Xa = X.to_numpy()
        ok = in_g & (F["period"] == "train").to_numpy() & np.isfinite(Xa).all(1) & np.isfinite(y)
        beta, *_ = np.linalg.lstsq(Xa[ok], y[ok], rcond=None)
        fit = Xa[in_g] @ beta
        if model == "HAR":
            pred[in_g] = np.maximum(fit, y[ok].min())                    # a variance can't be negative
        else:
            s2 = np.var(y[ok] - Xa[ok] @ beta)
            pred[in_g] = np.exp(fit + s2 / 2)                            # E[rv] = exp(mean + var/2)
        coefs[g] = dict(zip(X.columns, beta), n_train=int(ok.sum()))
    return pred, pd.DataFrame(coefs).T


# ---------------- losses + bootstrap ----------------
def qlike(y, F):
    x = y / F
    return x - np.log(x) - 1                                             # 0 for a perfect forecast


def block_boot(L, days):
    """Bootstrap the column means of L (rows x models), resampling blocks of consecutive days."""
    ud, inv = np.unique(days, return_inverse=True)
    D = len(ud)
    S = np.zeros((D, L.shape[1]))
    np.add.at(S, inv, L)
    N = np.bincount(inv, minlength=D)
    nb, blk = int(np.ceil(D / BLOCK)), min(BLOCK, D)
    W = np.stack([np.bincount((rng.integers(0, D - blk + 1, nb)[:, None] + np.arange(blk)).ravel()[:D],
                              minlength=D) for _ in range(N_BOOT)])
    return (W @ S) / (W @ N)[:, None]


# ---------------- main ----------------
def run_horizon(data, h):
    F = pd.concat([features(d, h).assign(coin=c) for c, d in data.items()])
    F["period"] = period_of(F)
    models = {"yesterday": F["rv_d"].to_numpy(float)}
    models["EWMA r2 (0.94)"] = np.concatenate([ewma(features(d, h)["r2"].to_numpy(), 0.94)
                                               for d in data.values()])

    # EWMA on realized variance, lambda chosen on the training period
    tr = (F["period"] == "train").to_numpy() & np.isfinite(F["target"].to_numpy(float))
    y = F["target"].to_numpy(float)
    best = None
    for lam in LAMBDA_GRID:
        e = np.concatenate([ewma(d["rv"].to_numpy(float), lam) for d in data.values()])
        ok = tr & np.isfinite(e)
        score = qlike(y[ok], e[ok]).mean()
        if best is None or score < best[0]:
            best = (score, lam, e)
    models[f"EWMA RV ({best[1]:.2f})"] = best[2]

    coefs = {}
    for m in ("HAR", "HAR-log", "HAR-X"):
        models[m], coefs[m] = fit_predict(F, m)

    names = list(models)
    P = np.column_stack([models[m] for m in names])
    common = np.isfinite(y) & np.isfinite(P).all(1) & (P > 0).all(1)
    rows = []
    sel = {p: common & (F["period"] == p).to_numpy() for p in ("train", PERIOD)}
    L = {p: qlike(y[s, None], P[s]) for p, s in sel.items()}
    boots = block_boot(L[PERIOD], F.index[sel[PERIOD]].values)
    ref = names.index(next(n for n in names if n.startswith(REFERENCE)))
    for j, m in enumerate(names):
        rel = 100 * (boots[:, j] / boots[:, ref] - 1)
        q = L[PERIOD][:, j].mean()
        lmse = np.mean((np.log(y[sel[PERIOD]]) - np.log(P[sel[PERIOD], j])) ** 2)
        rows.append({"model": m, "train QLIKE": L["train"][:, j].mean(), f"{PERIOD} QLIKE": q,
                     f"vs {REFERENCE} (%)": 100 * (q / L[PERIOD][:, ref].mean() - 1),
                     "CI low": np.percentile(rel, 2.5), "CI high": np.percentile(rel, 97.5),
                     f"{PERIOD} log-MSE": lmse})
    table = pd.DataFrame(rows)
    F[[f"F {m}" for m in names]] = P
    info = {"rows": int(sel[PERIOD].sum()), "days": len(np.unique(F.index[sel[PERIOD]].values)),
            "train rows": int(sel["train"].sum())}
    return table, coefs, F, info


def main():
    data = load()
    out = HERE / "results" / f"har_{PERIOD}_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    plot_coin = PLOT_COIN if PLOT_COIN in data else next(iter(data))
    results = {}
    for h in HORIZONS:
        table, coefs, F, info = run_horizon(data, h)
        results[h] = (table, F)
        print(f"\n=== Horizon {h} day(s) | {len(data)} coins | fitted on {info['train rows']} train rows, "
              f"scored on {info['rows']} rows = {info['days']} days of {PERIOD} ===")
        pct = lambda v: f"{v:+.1f}"
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}",
                              formatters={c: pct for c in (f"vs {REFERENCE} (%)", "CI low", "CI high")}))
        hl = coefs["HAR-log"]
        print(f"\nHAR-log coefficients (h = {h}):")
        print(hl.round(3).to_string() if len(hl) <= 25 else hl.describe().round(3).to_string())
        if h == 1:
            print("\nHAR-X coefficients (mean over groups):")
            print(coefs["HAR-X"].drop(columns="n_train").mean().round(3).to_string())
        table.to_csv(out / f"scores_h{h}.csv", index=False)
        pd.concat(coefs, names=["model", "group"]).to_csv(out / f"coefficients_h{h}.csv")
        keep = ["coin", "period", "target"] + [c for c in F.columns if c.startswith("F ")]
        F[keep].rename_axis("day").to_csv(out / f"forecasts_h{h}.csv")

    # ---------- figure 1: why HAR works ----------
    d = data[plot_coin]
    tr = d.loc[:pd.Timestamp(PERIODS["train"][1], tz="UTC")]
    lags = np.arange(1, 101)
    acf = lambda s: [s.autocorr(k) for k in lags]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    ax[0].plot(lags, acf(np.log(tr["rv"])), label="log realized variance")
    ax[0].plot(lags, acf(tr["ret"]), label="daily return")
    ax[0].plot(lags, acf(tr["ret"].abs()), label="|daily return|", alpha=0.7)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set(title=f"{plot_coin}: autocorrelation (training period)", xlabel="lag (days)",
              ylabel="correlation with the value k days earlier")
    ax[0].legend()
    vol = 100 * np.sqrt(d["rv"])
    ax[1].plot(vol.index, vol, lw=0.6, color="gray", label="daily vol")
    ax[1].plot(vol.index, 100 * np.sqrt(d["rv"].rolling(MONTH, min_periods=20).mean()), color="C0",
               label=f"{MONTH}-day average")
    for p, c in (("val", "C1"), ("test", "C3")):
        ax[1].axvspan(pd.Timestamp(PERIODS[p][0], tz="UTC"), pd.Timestamp(PERIODS[p][1], tz="UTC"),
                      color=c, alpha=0.15, label=p)
    ax[1].set(title=f"{plot_coin}: realized daily volatility", ylabel="% per day", yscale="log")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "1_why_har_works.png", dpi=150)

    # ---------- figure 2: forecasts vs reality in PERIOD ----------
    table, F = results[HORIZONS[0]]
    s = F[(F["coin"] == plot_coin) & (F["period"] == PERIOD)]
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(s["t1"], 100 * np.sqrt(s["target"]), "o-", color="k", ms=3, lw=0.8, label="realized")
    for c in [c for c in s.columns if c.startswith("F ")]:
        ax.plot(s["t1"], 100 * np.sqrt(s[c]), lw=1.2, label=c[2:])
    ax.set(title=f"{plot_coin}: forecast of tomorrow's volatility vs realized ({PERIOD})",
           ylabel="daily vol (%)")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "2_forecasts.png", dpi=150)

    # ---------- figure 3: scores relative to HAR ----------
    fig, ax = plt.subplots(1, len(HORIZONS), figsize=(7 * len(HORIZONS), 4.5), squeeze=False)
    for a, h in zip(ax[0], HORIZONS):
        t = results[h][0]
        y = np.arange(len(t))
        v = t[f"vs {REFERENCE} (%)"].to_numpy()
        a.errorbar(v, y, xerr=[v - t["CI low"], t["CI high"] - v], fmt="o", capsize=3)
        a.axvline(0, color="k", lw=0.8)
        a.set_yticks(y, t["model"])
        a.invert_yaxis()
        a.set(title=f"Horizon {h} day(s): QLIKE vs {REFERENCE} ({PERIOD})",
              xlabel="% difference in QLIKE (negative = better than HAR)")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "3_scores.png", dpi=150)
    print(f"\nSaved scores, coefficients, forecasts and 3 figures to {out}")


if __name__ == "__main__":
    main()