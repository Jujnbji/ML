"""
Step 2b: train the volatility transformer walk-forward and compare it with HAR-X.

For every block of REFIT_MONTHS months between OOS_START and OOS_END:
    1. HAR-X is fitted by OLS on all rows whose 7-day target ended before the block (per coin).
       Its log forecast is the baseline.
    2. A fresh transformer learns a CORRECTION to that baseline, trained with QLIKE on the same rows.
       The last INNER_VAL_DAYS of the training rows are held out for early stopping.
       If the best model is not better than HAR-X on that inner validation, the block falls
       back to HAR-X (FALLBACK) - decided with training data only.
    3. It forecasts the block (tomorrow and the next 7 days) out of sample.
Scoring: the same table as walk_forward.py (QLIKE vs HAR-X, interval, typical error, bias,
blocks better, by year), on exactly the same rows. HAR-X here uses the same refit schedule.

Needs build_daily.py and build_hourly.py, and walk_forward.py + vol_model.py in this folder.
Run:  python train_vol_transformer.py      (first with QUICK_TEST = True)
"""

import copy
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import walk_forward as wf                      # same features, HAR-X design and scoring
from vol_model import VolTransformer

# ============================== SETTINGS ==============================
QUICK_TEST     = False                 # True: 2 blocks, 300 steps -> only checks that everything runs
WINDOW         = 336                   # hours of input (14 days)
OOS_START, OOS_END = "2023-01-01", "2026-08-31"   # OOS_END = start of the test period
REFIT_MONTHS   = 6
INNER_VAL_DAYS = 90                    # end of the training data used for early stopping
POSITIONS      = "alibi"               # "alibi" or "learned"
EMBED, N_HEADS, N_LAYERS, DROPOUT = 64, 4, 4, 0.1
BATCH, LR, WEIGHT_DECAY, WARMUP = 128, 3e-4, 0.05, 200
MAX_STEPS, EVAL_EVERY, PATIENCE = 5000, 100, 10
FALLBACK       = True                  # use HAR-X in a block if the model did not beat it on inner val
CLIP           = 8.0                   # inputs are clipped to +- CLIP
SEED           = 0
# ======================================================================

HOURLY = HERE / "data_hourly"
HORIZONS = (1, 7)
FLOOR = 1e-12
if QUICK_TEST:
    MAX_STEPS, EVAL_EVERY, PATIENCE = 300, 50, 3


# ---------------- data ----------------
def assemble():
    """One row per coin and day t (forecast made at 00:00 UTC of day t+1) + one big hourly array."""
    daily = wf.load()
    coins = [c for c in daily if (HOURLY / f"{c}_hourly.parquet").exists()]
    if not coins:
        raise SystemExit(f"No hourly tables in {HOURLY}. Run build_hourly.py first.")
    lg = lambda s: np.log(np.maximum(np.asarray(s, float), FLOOR))
    hours, hod, wday, rows, off = [], [], [], [], 0
    for ci, c in enumerate(coins):
        d = daily[c]
        hb = pd.read_parquet(HOURLY / f"{c}_hourly.parquet")
        hb.index = pd.to_datetime(hb.index, utc=True)
        miss = ~np.isfinite(hb["rv"].to_numpy(float))
        raw = np.column_stack([lg(hb["rv"]), hb["ret"].to_numpy(float), lg(np.maximum(hb["range"], 1e-8)),
                               np.log1p(hb["qvol"].to_numpy(float)), hb["taker"].to_numpy(float)])
        raw[miss] = np.nan
        hours.append(np.column_stack([raw, miss.astype(float)]))
        hod.append(hb.index.hour.to_numpy())
        wday.append(hb.index.day_of_week.to_numpy())

        f1, f7 = wf.features(d, 1), wf.features(d, 7)
        X, xnames = wf.design(f1, "HAR-X")
        rv_m = f1["rv_m"].to_numpy(float)
        q_m = d["qvol"].rolling(30, min_periods=24).mean().to_numpy(float)
        end = np.asarray(((d.index + pd.Timedelta(days=1)) - hb.index[0]) // pd.Timedelta(hours=1), np.int64)
        ok = (end >= WINDOW) & (end <= len(hb))                    # full window inside the hourly table
        rows.append({
            "coin": np.full(len(d), ci), "t": f1["t"].to_numpy(), "end": np.where(ok, end + off, -1),
            "y1": f1["target"].to_numpy(float), "y7": f7["target"].to_numpy(float), "X": X,
            "tomorrow": f1["weekday"].to_numpy(),
            "ref_rv": lg(rv_m / 24),                               # monthly level per hour (log)
            "ref_q": np.log1p(q_m / 24),                           # monthly volume per hour (log)
            "ctx": np.column_stack([lg(f1["rv_d"]) - lg(rv_m), lg(f1["rv_w"]) - lg(rv_m), lg(rv_m),
                                    f1["neg_ret"].to_numpy(float) / np.sqrt(rv_m)]),
        })
        off += len(hb)
    R = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return coins, R, np.concatenate(hours).astype(np.float32), np.concatenate(hod), np.concatenate(wday)


def fit_har(R, train, ylog):
    """HAR-X per coin, OLS on the training rows -> mean-corrected log forecast for every row."""
    out = np.full(len(ylog), np.nan)
    X = R["X"]
    for ci in np.unique(R["coin"]):
        g = R["coin"] == ci
        ok = train & g & np.isfinite(X).all(1) & np.isfinite(ylog)
        if ok.sum() < wf.MIN_TRAIN:
            continue
        beta, *_ = np.linalg.lstsq(X[ok], ylog[ok], rcond=None)
        s2 = np.var(ylog[ok] - X[ok] @ beta)
        out[g] = X[g] @ beta + s2 / 2
    return out


# ---------------- main ----------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    coins, R, H, hod, wday = assemble()
    t = R["t"]
    y = {1: R["y1"], 7: R["y7"]}
    ylog = {h: np.log(np.maximum(y[h], FLOOR)) for h in HORIZONS}
    starts = np.array([wf.day(s.date()) for s in
                       pd.date_range(OOS_START, OOS_END, freq=f"{REFIT_MONTHS}MS", inclusive="left")])
    end_day = wf.day(OOS_END)
    block = np.searchsorted(starts, t + 1, side="right") - 1
    block[(t + 1 < starts[0]) | (t + 1 >= end_day)] = -1
    usable = (R["end"] >= 0) & np.isfinite(R["X"]).all(1) & np.isfinite(R["ref_rv"]) & np.isfinite(R["ref_q"])

    ctx = R["ctx"]
    pre = usable & (t < starts[0])                                  # standardize with pre-OOS rows only
    ctx = np.nan_to_num((ctx - np.nanmean(ctx[pre], 0)) / np.nanstd(ctx[pre], 0))

    T_ = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=device)
    H_t, hod_t, wday_t = T_(H), T_(hod, torch.long), T_(wday, torch.long)
    end_t, coin_t, tom_t = T_(R["end"], torch.long), T_(R["coin"], torch.long), T_(R["tomorrow"], torch.long)
    ref_rv_t, ref_q_t, ctx_t = T_(R["ref_rv"]), T_(R["ref_q"]), T_(ctx)
    y_t = T_(np.column_stack([np.nan_to_num(y[1], nan=1.0), np.nan_to_num(y[7], nan=1.0)]))
    offsets = torch.arange(WINDOW, device=device)

    def inputs(idx):
        """Model inputs for rows idx: the window of each row, scaled to the coin's monthly level."""
        pos = end_t[idx, None] - WINDOW + offsets                   # (B, WINDOW) hour indices
        lrv, ret, lrange, lq, taker, miss = H_t[pos].unbind(-1)
        rr = ref_rv_t[idx, None]
        x = torch.stack([lrv - rr,                                  # log RV vs normal hour
                         ret * torch.exp(-rr / 2),                  # return in normal-hour sigmas
                         lrange - rr / 2,                           # log range vs normal sigma
                         lq - ref_q_t[idx, None],                   # log volume vs normal hour
                         taker - 0.5, miss], dim=-1)
        x = torch.nan_to_num(x, 0.0).clamp(-CLIP, CLIP)
        return x, hod_t[pos], wday_t[pos], ctx_t[idx], coin_t[idx], tom_t[idx]

    def qlike(yv, logF):                                            # QLIKE written with log F
        return yv * torch.exp(-logF) + logF - torch.log(yv) - 1

    @torch.no_grad()
    def predict(model, rows):
        model.eval()
        out = []
        for i in range(0, len(rows), 512):
            out.append(model(*inputs(T_(rows[i:i + 512], torch.long))).float().cpu().numpy())
        model.train()
        return np.concatenate(out) if out else np.zeros((0, 2))

    def val_loss(model, rows, base_t):
        corr = predict(model, rows) if model is not None else np.zeros((len(rows), 2))
        logF = base_t[T_(rows, torch.long)] + T_(corr)
        return qlike(y_t[T_(rows, torch.long)], logF).mean().item()

    out_dir = HERE / "results" / f"voltf_{POSITIONS}_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    (out_dir / "models").mkdir(parents=True)
    pred = {h: np.full(len(t), np.nan) for h in HORIZONS}
    base = {h: np.full(len(t), np.nan) for h in HORIZONS}
    log, last_model, last_rows = [], None, None
    n_blocks = 2 if QUICK_TEST else len(starts)
    print(f"device {device} | {len(coins)} coins | {len(t)} days in total | positions {POSITIONS} | "
          f"{n_blocks} blocks of {REFIT_MONTHS} months")

    for k in range(n_blocks):
        a = starts[k]
        t0 = time.time()
        torch.manual_seed(SEED + k)
        train = usable & (t + 7 < a) & np.isfinite(y[1]) & np.isfinite(y[7])
        logb = {h: fit_har(R, train, ylog[h]) for h in HORIZONS}
        has_base = np.isfinite(logb[1]) & np.isfinite(logb[7])
        base_t = T_(np.nan_to_num(np.column_stack([logb[1], logb[7]])))
        fit_rows = np.flatnonzero(train & has_base & (t + 7 < a - INNER_VAL_DAYS))
        val_rows = np.flatnonzero(train & has_base & (t >= a - INNER_VAL_DAYS))
        blk_rows = np.flatnonzero((block == k) & usable & has_base)
        fit_t = T_(fit_rows, torch.long)

        model = VolTransformer(H.shape[1], ctx.shape[1], len(coins), WINDOW, EMBED, N_HEADS, N_LAYERS,
                               DROPOUT, POSITIONS).to(device)
        if k == 0:
            print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        v_har = val_loss(None, val_rows, base_t)
        best, best_state, best_step, bad = math.inf, None, 0, 0
        for step in range(1, MAX_STEPS + 1):
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, step / WARMUP)
            idx = fit_t[torch.randint(len(fit_t), (BATCH,), device=device)]
            loss = qlike(y_t[idx], base_t[idx] + model(*inputs(idx))).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % EVAL_EVERY == 0:
                v = val_loss(model, val_rows, base_t)
                if v < best - 1e-5:
                    best, best_state, best_step, bad = v, copy.deepcopy(model.state_dict()), step, 0
                else:
                    bad += 1
                if bad >= PATIENCE:
                    break
        model.load_state_dict(best_state)
        use_model = not (FALLBACK and best >= v_har)
        corr = predict(model, blk_rows) if use_model else np.zeros((len(blk_rows), 2))
        for j, h in enumerate(HORIZONS):
            base[h][blk_rows] = np.exp(logb[h][blk_rows])
            pred[h][blk_rows] = np.exp(logb[h][blk_rows] + corr[:, j])
        torch.save(model.state_dict(), out_dir / "models" / f"block_{k}.pt")
        start_s = str(np.datetime64(int(a), "D"))
        log.append({"block": k, "start": start_s, "fit rows": len(fit_rows), "val rows": len(val_rows),
                    "best step": best_step, "inner val QLIKE HAR-X": round(v_har, 4),
                    "inner val QLIKE model": round(best, 4), "used": "model" if use_model else "HAR-X",
                    "mean |correction|": round(float(np.abs(corr).mean()), 3) if len(corr) else np.nan,
                    "seconds": round(time.time() - t0)})
        print(f"block {k} ({start_s}): fit {len(fit_rows)}, inner val {len(val_rows)}, best step {best_step}, "
              f"inner val QLIKE HAR-X {v_har:.4f} -> model {best:.4f}, using {log[-1]['used']}, "
              f"{log[-1]['seconds']} s")
        last_model, last_rows = model, blk_rows

    # ---------------- scoring (same table as walk_forward.py) ----------------
    pd.DataFrame(log).to_csv(out_dir / "training_log.csv", index=False)
    names = np.array(coins)[R["coin"]]
    diffs = {}
    for h in HORIZONS:
        blk = np.where(t + h < end_day, block, -1)
        Fh = pd.DataFrame({"target": y[h], "t": t, "coin": names})
        table, by_year, diff, fc, info = wf.score(Fh, {"HAR-X": base[h], "VolTransformer": pred[h]}, blk, h)
        diffs[h] = diff
        print(f"\n=== Horizon {h} day(s): {info['coins']} coins, {info['days']} days, {info['rows']} forecasts ===")
        print(table.to_string(index=False))
        print(f"\nQLIKE vs HAR-X by year (%):")
        print(by_year.round(1).to_string())
        table.to_csv(out_dir / f"summary_h{h}.csv", index=False)
        by_year.to_csv(out_dir / f"by_year_h{h}.csv")
        fc.to_csv(out_dir / f"forecasts_h{h}.csv", index=False)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    for a_, h in zip(ax, HORIZONS):
        d = diffs[h]["VolTransformer"].cumsum()
        a_.plot(d.index, d, color="C0")
        a_.axhline(0, color="k", lw=0.8)
        for s in starts[:n_blocks]:
            a_.axvline(pd.Timestamp(np.datetime64(int(s), "D")), color="gray", lw=0.5, alpha=0.5)
        a_.set(title=f"Horizon {h} day(s): cumulative QLIKE, transformer minus HAR-X",
               ylabel="falling = transformer better", xlabel="day")
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "1_cumulative_qlike.png", dpi=150)

    # attention of the summary token over the window (last layer, last block's model)
    attn = last_model.blocks[-1].attn
    attn.store = True
    rows = last_rows[:2000]
    acc = []
    with torch.no_grad():
        last_model.eval()
        for i in range(0, len(rows), 256):
            last_model(*inputs(T_(rows[i:i + 256], torch.long)))
            acc.append(attn.last_attn.mean(0).cpu().numpy())        # (heads, WINDOW + 1)
    attn.store = False
    A = np.mean(acc, 0)[:, :WINDOW]                                  # drop [S] itself
    hours_before = WINDOW - np.arange(WINDOW)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, w in enumerate(A):
        ax.plot(hours_before, w, lw=1, label=f"head {i}")
    ax.plot(hours_before, A.mean(0), color="k", lw=2, label="mean")
    ax.set(xscale="log", yscale="log", xlabel="hours before the forecast", ylabel="attention weight",
           title="Where the summary token looks (last layer, last block). Steep fall = recent hours matter most")
    for x_, lab in ((24, "1 day"), (168, "1 week")):
        ax.axvline(x_, color="gray", ls="--", lw=0.8)
        ax.text(x_, ax.get_ylim()[1], lab, ha="center", va="bottom", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "2_attention_profile.png", dpi=150)
    print(f"\nSaved tables, forecasts, training log, models and 2 figures to {out_dir}")


if __name__ == "__main__":
    main()