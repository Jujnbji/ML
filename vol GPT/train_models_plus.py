"""
Step 3c: does derivatives information improve volatility forecasts - and does it need a nonlinear model?

Walk-forward exactly like walk_forward.py (expanding window, refit every REFIT_MONTHS, QLIKE,
same summary table), all models scored on the SAME rows (those where the new features exist):

    HAR-X                benchmark, fitted on its full history
    HAR-X (same rows)    HAR-X fitted only on rows where the new features exist -> effect of shorter history
    HAR-X +IV            + log implied daily variance (Deribit DVOL)                    -> value of options info
    HAR-X +leverage      + funding (day, 7 days), change of open interest (1, 7 days),
                           basis, futures volume share                                   -> value of futures info
    HAR-X +all           both                                                            -> linear use of everything
    Trees +all           gradient-boosted trees, pooled over coins, same information:
                         nonlinear effects and interactions (e.g. high leverage AND a sharp move)
                                                                                         -> value of nonlinearity
Trees: target log(RV_future / RV_month), early stopping on the last INNER_VAL_DAYS of the training
data, back-transformed with exp(prediction + s^2/2) like HAR.

Needs build_daily.py, build_deriv_features.py and walk_forward.py in this folder.
Run:  python train_models_plus.py        (pip install scikit-learn)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import walk_forward as wf

# ============================== SETTINGS ==============================
OOS_START, OOS_END = "2023-01-01", "2026-08-31"   # OOS_END = start of the test period
REFIT_MONTHS   = 3
HORIZONS       = [1, 7]
IV_FEATURES    = ["log_iv"]
LEV_FEATURES   = ["fund_d", "fund_7", "d_oi_1", "d_oi_7", "basis_d", "perp_share_d"]
MIN_TRAIN      = 300                  # rows a coin needs in a regression
INNER_VAL_DAYS = 90                   # trees: early stopping on the end of the training data
TREE = dict(learning_rate=0.03, max_iter=1000, max_leaf_nodes=15, min_samples_leaf=200,
            l2_regularization=1.0)
SEED           = 0
# ======================================================================

DERIV_DAILY = HERE / "data_deriv_daily"
ALL_FEATURES = IV_FEATURES + LEV_FEATURES
FLOOR = 1e-12


def load(h):
    frames = []
    for c, d in wf.load().items():
        F = wf.features(d, h)
        f = DERIV_DAILY / f"{c}.parquet"
        if f.exists():
            dd = pd.read_parquet(f)
            dd.index = pd.to_datetime(dd.index, utc=True)
            F = F.join(dd.reindex(F.index)[[x for x in ALL_FEATURES if x in dd]])
        for x in ALL_FEATURES:
            if x not in F:
                F[x] = np.nan
        frames.append(F.assign(coin=c))
    return pd.concat(frames)


def ols(X, ylog, train, now, groups):
    """Per-coin OLS on log RV, mean-corrected forecast for the rows `now`."""
    pred, coefs = np.full(len(ylog), np.nan), []
    for g in np.unique(groups[now]):
        ok = train & (groups == g) & np.isfinite(X).all(1) & np.isfinite(ylog)
        if ok.sum() < MIN_TRAIN:
            continue
        beta, *_ = np.linalg.lstsq(X[ok], ylog[ok], rcond=None)
        s2 = np.var(ylog[ok] - X[ok] @ beta)
        sel = now & (groups == g)
        pred[sel] = np.exp(X[sel] @ beta + s2 / 2)
        coefs.append(beta)
    return pred, coefs


def tree_matrix(F):
    """Pooled, scale-free inputs: everything relative to the coin's monthly level."""
    lg = lambda c: np.log(np.maximum(F[c].to_numpy(float), FLOOR))
    m = lg("rv_m")
    cols = {"rv_d/m": lg("rv_d") - m, "rv+/m": lg("rvp_d") - m, "rv-/m": lg("rvn_d") - m,
            "rv_w/m": lg("rv_w") - m, "log rv_m": m,
            "neg ret": F["neg_ret"].to_numpy(float) / np.sqrt(np.exp(m)),
            "weekday": F["weekday"].to_numpy(float), "coin": F["coin_id"].to_numpy(float),
            "iv/m": F["log_iv"].to_numpy(float) - m,
            **{x: F[x].to_numpy(float) for x in LEV_FEATURES}}
    return np.column_stack(list(cols.values())), list(cols), m


def walk(F, h):
    y = F["target"].to_numpy(float)
    ylog = np.log(np.maximum(y, FLOOR))
    t = F["t"].to_numpy()
    groups = F["coin"].to_numpy()
    starts = np.array([wf.day(s.date()) for s in
                       pd.date_range(OOS_START, OOS_END, freq=f"{REFIT_MONTHS}MS", inclusive="left")])
    end = wf.day(OOS_END)
    block = np.searchsorted(starts, t + 1, side="right") - 1
    block[(t + 1 < starts[0]) | (t + h >= end)] = -1
    have = np.isfinite(F[ALL_FEATURES].to_numpy(float)).all(1)          # rows with all new features

    Xh, names = wf.design(F, "HAR-X")
    extra = lambda cols: np.column_stack([Xh, F[cols].to_numpy(float)])
    designs = {"HAR-X": (Xh, False), "HAR-X (same rows)": (Xh, True),
               "HAR-X +IV": (extra(IV_FEATURES), True), "HAR-X +leverage": (extra(LEV_FEATURES), True),
               "HAR-X +all": (extra(ALL_FEATURES), True)}
    preds = {m: np.full(len(F), np.nan) for m in [*designs, "Trees +all"]}
    Xt, tnames, logm = tree_matrix(F)
    yrel = ylog - logm
    cat = [tnames.index("weekday"), tnames.index("coin")]
    coef_rows, tree_info = [], []
    for k, a in enumerate(starts):
        now = block == k
        train = (t + h < a) & np.isfinite(y)
        for m, (X, same) in designs.items():
            p, coefs = ols(X, ylog, train & (have if same else True), now, groups)
            preds[m][now] = p[now]
            if m == "HAR-X +all":
                coef_rows += [dict(zip(names + ALL_FEATURES, b)) for b in coefs]

        # trees: pooled, same rows as HAR-X+, early stopping on the last INNER_VAL_DAYS
        base = train & have & np.isfinite(Xt[:, :6]).all(1)
        fit = base & (t + h < a - INNER_VAL_DAYS)
        val = base & (t >= a - INNER_VAL_DAYS)
        pred_rows = now & have
        if fit.sum() < MIN_TRAIN or val.sum() == 0 or pred_rows.sum() == 0:
            continue
        model = HistGradientBoostingRegressor(**TREE, categorical_features=cat, early_stopping=False,
                                              random_state=SEED)
        model.fit(Xt[fit], yrel[fit])
        best = (np.inf, 0, 0.0)
        for i, pv in enumerate(model.staged_predict(Xt[val])):
            s2 = np.var(yrel[val] - pv)
            q = wf.qlike(y[val], np.exp(pv + logm[val] + s2 / 2)).mean()
            if q < best[0]:
                best = (q, i, s2)
        for i, pn in enumerate(model.staged_predict(Xt[pred_rows])):
            if i == best[1]:
                preds["Trees +all"][pred_rows] = np.exp(pn + logm[pred_rows] + best[2] / 2)
                break
        tree_info.append(best[1] + 1)
    return preds, block, starts, pd.DataFrame(coef_rows), tree_info


def main():
    out = HERE / "results" / f"plus_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    diffs = {}
    for h in HORIZONS:
        F = load(h)
        F["coin_id"] = pd.factorize(F["coin"])[0]
        have = np.isfinite(F[ALL_FEATURES].to_numpy(float)).all(1)
        first = F.index[have].min() if have.any() else None
        print(f"\nRows with all new features: {have.sum()} (from {first:%Y-%m-%d})" if first is not None
              else "\nNo rows with all new features - check build_deriv_features.py output.")
        preds, block, starts, coefs, trees = walk(F, h)
        table, by_year, diff, fc, info = wf.score(F, preds, block, h)
        diffs[h] = (diff, starts)
        print(f"\n=== Horizon {h} day(s): {OOS_START} .. {OOS_END}, refit every {REFIT_MONTHS} months, "
              f"{info['coins']} coins, {info['days']} days, {info['rows']} forecasts (same rows for all) ===")
        print(table.to_string(index=False))
        print(f"\nQLIKE vs HAR-X by year (%):")
        print(by_year.round(1).to_string())
        if len(coefs):
            print(f"\nHAR-X +all: coefficients of the new features (mean over blocks and coins, "
                  f"share of fits with the same sign):")
            c = coefs[ALL_FEATURES]
            print(pd.DataFrame({"mean": c.mean(), "same sign": (np.sign(c) == np.sign(c.mean())).mean()})
                  .round(4).to_string())
        print(f"Trees: boosting rounds chosen per block: {trees}")
        table.to_csv(out / f"summary_h{h}.csv", index=False)
        by_year.to_csv(out / f"by_year_h{h}.csv")
        fc.to_csv(out / f"forecasts_h{h}.csv", index=False)
        coefs.to_csv(out / f"coefficients_all_h{h}.csv", index=False)

    fig, ax = plt.subplots(1, len(HORIZONS), figsize=(8 * len(HORIZONS), 5), squeeze=False)
    for a_, h in zip(ax[0], HORIZONS):
        diff, starts = diffs[h]
        for m in diff.columns:
            a_.plot(diff.index, diff[m].cumsum(), label=m)
        a_.axhline(0, color="k", lw=0.8)
        a_.set(title=f"Horizon {h} day(s): cumulative QLIKE minus HAR-X",
               ylabel="falling = better than HAR-X", xlabel="day")
        a_.grid(alpha=0.3)
        a_.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "1_cumulative_qlike.png", dpi=150)
    print(f"\nSaved summaries, yearly tables, forecasts, coefficients and the figure to {out}")


if __name__ == "__main__":
    main()