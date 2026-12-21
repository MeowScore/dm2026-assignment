"""Task 3: 10-minute CO2 forecasting from the previous two hours.

Protocol
--------
* Nine missing-value sentinels (-9999) are restored to NaN.  One exact duplicate
  timestamp is removed.  Predictors are linearly interpolated in time order;
  the 34 missing CO2 targets remain masked out of training and are never used
  as scored targets.  Their interpolated values are used only as lag inputs.
* Windows have 12 x 21 inputs (the previous two hours, all indicators).
* Chronological 70/10/20 split; scaler statistics come from the first 70% only.
* The model forecasts the residual delta = CO2_t - CO2_{t-1}; persistence is
  the zero-residual baseline.  Tree/neural forecasts add the predicted delta
  back to the last observed CO2.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.optimize
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/DM_2026_Dataset/weather.csv"
OUT = ROOT / "results"
ART = ROOT / "artifacts"
SEED = 42
WINDOW = 12
torch.set_num_threads(8)
torch.set_float32_matmul_precision("high")
warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", message=".*ill-conditioned matrix.*")


def regression_metrics(y_true, y_pred):
    err = y_pred - y_true
    p90 = float(np.quantile(np.abs(err), 0.90))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": float(100 * np.mean(np.abs(err / y_true))),
        "bias": float(np.mean(err)),
        "median_ae": float(np.median(np.abs(err))),
        "p90_ae": p90,
        "max_ae": float(np.max(np.abs(err))),
    }


def prepare_weather():
    raw = pd.read_csv(RAW)
    n_raw = len(raw)
    dup_mask = raw.duplicated(keep="first")
    duplicate_rows = raw.index[dup_mask].tolist()
    df = raw.drop_duplicates(keep="first").reset_index(drop=True)
    cols = list(df.columns[1:])  # 21 numerical indicators
    numeric_raw = df[cols].copy()
    missing_sentinel = numeric_raw.eq(-9999)
    missing_counts = {c: int(missing_sentinel[c].sum()) for c in cols if missing_sentinel[c].any()}
    # Restore sentinel to NaN, then interpolate on the chronological row index.
    df[cols] = numeric_raw.replace(-9999, np.nan).interpolate(method="linear", limit_direction="both")
    co2_missing = missing_sentinel["CO2 (ppm)"].to_numpy()
    N = len(df)
    train_end = int(N * 0.70)
    val_end = int(N * 0.80)
    idx = np.arange(WINDOW, N)  # target row index for each window
    Xraw = df[cols].to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(Xraw[:train_end])
    Xs = scaler.transform(Xraw).astype(np.float32)
    Xw = np.stack([Xs[t - WINDOW : t] for t in idx]).astype(np.float32)
    y = df["CO2 (ppm)"].to_numpy(dtype=np.float32)
    target_valid = ~co2_missing[idx]
    tr = (idx < train_end) & target_valid
    va = (idx >= train_end) & (idx < val_end) & target_valid
    te = (idx >= val_end) & target_valid
    last = y[idx - 1]
    meta = {
        "raw_rows": n_raw,
        "rows_after_deduplication": N,
        "duplicate_row_original_zero_based": duplicate_rows,
        "n_features": len(cols),
        "feature_names": cols,
        "missing_sentinel_counts_by_column": missing_counts,
        "missing_target_original_row_range_after_dedup": [
            int(np.where(co2_missing)[0][0]), int(np.where(co2_missing)[0][-1])
        ],
        "split_boundaries_row_indices": {"train_start": WINDOW, "train_end_exclusive": train_end, "val_end_exclusive": val_end, "series_end_exclusive": N},
        "split_dates": {
            "train": [str(df.date.iloc[WINDOW]), str(df.date.iloc[train_end - 1])],
            "val": [str(df.date.iloc[train_end]), str(df.date.iloc[val_end - 1])],
            "test": [str(df.date.iloc[val_end]), str(df.date.iloc[N - 1])],
        },
        "window_count": int(len(idx)),
        "train_valid_windows": int(tr.sum()),
        "val_valid_windows": int(va.sum()),
        "test_valid_windows": int(te.sum()),
        "train_target_missing_excluded": int(((idx < train_end) & ~target_valid).sum()),
        "standardizer_train_means": scaler.mean_.tolist(),
        "standardizer_train_scales": scaler.scale_.tolist(),
        "train_co2_raw_mean": float(y[:train_end].mean()),
        "train_co2_raw_std": float(y[:train_end].std()),
        "train_delta_mean": float((y[idx[tr]] - last[tr]).mean()),
        "train_delta_std": float((y[idx[tr]] - last[tr]).std()),
        "timestamp_anomalies": [],
    }
    # Describe rather than silently altering timestamps.
    t = pd.to_datetime(df.date)
    delta = t.diff()
    for i in np.where(delta.notna() & (delta != pd.Timedelta(minutes=10)))[0]:
        meta["timestamp_anomalies"].append(
            {"row": int(i), "previous": str(df.date.iloc[i - 1]), "current": str(df.date.iloc[i]), "delta_minutes": float(delta.iloc[i].total_seconds() / 60)}
        )
    return df, cols, Xw, y, idx, last, tr, va, te, scaler, meta, co2_missing


def build_features(Xw: np.ndarray, mode="all"):
    n = len(Xw)
    flat = Xw.reshape(n, -1)
    if mode == "levels":
        return flat
    diff = (Xw[:, 1:, :] - Xw[:, :-1, :]).reshape(n, -1)
    stats = np.concatenate(
        [Xw[:, -1, :], Xw[:, 0, :], Xw.mean(1), Xw.std(1), Xw.min(1), Xw.max(1), Xw[:, -1, :] - Xw[:, 0, :]],
        axis=1,
    )
    if mode == "flatdiff":
        return np.c_[flat, diff]
    return np.c_[flat, diff, stats]


LGBM_MAIN = dict(
    n_estimators=4000,
    num_leaves=95,
    learning_rate=0.015,
    min_child_samples=5,
    subsample=0.85,
    subsample_freq=0,
    colsample_bytree=0.4,
    reg_lambda=5.0,
    reg_alpha=1.0,
    min_split_gain=0.001,
    n_jobs=16,
    random_state=SEED,
    verbosity=-1,
)
LGBM_STABLE = dict(
    n_estimators=4000,
    num_leaves=31,
    learning_rate=0.015,
    min_child_samples=40,
    subsample=1.0,
    subsample_freq=1,
    colsample_bytree=0.4,
    reg_lambda=1.0,
    reg_alpha=0.0,
    min_split_gain=0.0,
    n_jobs=16,
    random_state=SEED,
    verbosity=-1,
)


def fit_lgbm(F, y, idx, last, tr, va, target_mode="delta", params=None, label="LGBM"):
    params = dict(params or LGBM_MAIN)
    target = (y[idx] - last) if target_mode == "delta" else y[idx]
    ytr, yva = target[tr], target[va]
    t0 = time.perf_counter()
    model = lgb.LGBMRegressor(**params).fit(
        F[tr], ytr, eval_set=[(F[va], yva)], callbacks=[lgb.early_stopping(120, verbose=False)]
    )
    pred_val = model.predict(F[va]) + (last[va] if target_mode == "delta" else 0)
    print(f"  {label}: best_iter={model.best_iteration_}, val RMSE={np.sqrt(mean_squared_error(y[idx[va]], pred_val)):.4f}, {time.perf_counter()-t0:.1f}s", flush=True)
    return model, pred_val


class CNN(nn.Module):
    def __init__(self, n_features=21):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, 64, 3, padding=1), nn.GELU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.GELU(), nn.Dropout(0.1),
            nn.Conv1d(64, 96, 3, padding=1), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 1))

    def forward(self, x):
        z = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([z[:, :, -1], z.mean(2)], dim=1)).squeeze(-1)


class GRU(nn.Module):
    def __init__(self, n_features=21):
        super().__init__()
        self.gru = nn.GRU(n_features, 64, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        z, _ = self.gru(x)
        return self.head(torch.cat([z[:, -1], z.mean(1)], dim=1)).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, n_features=21):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(12 * n_features, 256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_neural(kind, seed, train_tensors, val_tensors, test_tensors, delta_std, max_epochs=250, patience=30):
    Xtr, last_tr, ytr = train_tensors
    Xva, last_va, yva = val_tensors
    Xte, last_te = test_tensors
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = {"cnn": CNN, "gru": GRU, "mlp": MLP}[kind]().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    best_rmse, best_state, best_epoch, wait = float("inf"), None, 0, 0
    t0 = time.perf_counter()
    n = len(Xtr)
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device="cuda")
        for s in range(0, n, 256):
            ids = perm[s : s + 256]
            pred_delta = model(Xtr[ids])
            loss = nn.functional.mse_loss(pred_delta, (ytr[ids] - last_tr[ids]) / delta_std)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            pred_val = model(Xva) * delta_std + last_va
            rmse = float(torch.sqrt(torch.mean((pred_val - yva) ** 2)))
        if rmse < best_rmse:
            best_rmse = float(rmse)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        pred_val = (model(Xva) * delta_std + last_va).cpu().numpy()
        pred_test = (model(Xte) * delta_std + last_te).cpu().numpy()
    elapsed = time.perf_counter() - t0
    print(f"  {kind.upper()} seed={seed}: epoch={best_epoch}, val RMSE={best_rmse:.4f}, {elapsed:.1f}s", flush=True)
    return pred_val, pred_test, {"seed": seed, "best_epoch": best_epoch, "best_val_rmse": best_rmse, "train_seconds": elapsed, "state_dict": best_state}


def main():
    OUT.mkdir(exist_ok=True)
    ART.mkdir(exist_ok=True)
    df, cols, Xw, y, idx, last, tr, va, te, scaler, meta, co2_missing = prepare_weather()
    print({k: meta[k] for k in ["raw_rows", "rows_after_deduplication", "missing_sentinel_counts_by_column", "window_count", "train_valid_windows", "val_valid_windows", "test_valid_windows", "split_dates"]}, flush=True)
    yv_true, yt_true = y[idx[va]], y[idx[te]]
    predictions_val, predictions_test = {}, {}
    predictions_val["Persistence"] = last[va]
    predictions_test["Persistence"] = last[te]
    results = {"data": meta, "protocol": {"window": WINDOW, "stride": 1, "target": "CO2 (ppm) at t", "split": "chronological 70/10/20", "scaler": "StandardScaler fitted on first 70% rows only"}}

    # ---------- Ridge ----------
    print("Ridge regression...", flush=True)
    F_levels = build_features(Xw, "levels")
    alpha_rows = []
    best_alpha, best_val = None, float("inf")
    delta = y[idx] - last
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        m = Ridge(alpha=alpha).fit(F_levels[tr], delta[tr])
        pv = m.predict(F_levels[va]) + last[va]
        rmse = float(np.sqrt(mean_squared_error(yv_true, pv)))
        alpha_rows.append({"alpha": alpha, "val_rmse": rmse})
        if rmse < best_val:
            best_val, best_alpha, best_ridge = rmse, alpha, m
    predictions_val["Ridge"] = best_ridge.predict(F_levels[va]) + last[va]
    predictions_test["Ridge"] = best_ridge.predict(F_levels[te]) + last[te]
    print(f"  best alpha={best_alpha}, val RMSE={best_val:.4f}", flush=True)
    results["ridge"] = {"alphas": alpha_rows, "selected_alpha": best_alpha, "coefficient_l2_norm": float(np.linalg.norm(best_ridge.coef_))}
    joblib.dump({"scaler": scaler, "ridge": best_ridge, "alpha": best_alpha}, ART / "task3_preprocessing_and_ridge.joblib")

    # ---------- LightGBM: main + prespecified ablations ----------
    print("LightGBM models...", flush=True)
    F_all = build_features(Xw, "all")
    F_diff = build_features(Xw, "flatdiff")
    lgb_rows = {}
    model_main, pv = fit_lgbm(F_all, y, idx, last, tr, va, "delta", LGBM_MAIN, "LGBM-delta main (levels+diffs+stats)")
    lgb_rows["lgbm_delta_all"] = {"params": model_main.get_params(), "best_iteration": int(model_main.best_iteration_), "features": int(F_all.shape[1])}
    # Prediction with the already early-stopped model; no test information enters fit.
    ptest = model_main.predict(F_all[te]) + last[te]
    predictions_val["LGBM"], predictions_test["LGBM"] = pv, ptest
    model_main.booster_.save_model(str(ART / "task3_lgbm_main.txt"))
    # Ablation 1: direct level forecasting with identical features/hyperparameters.
    _, pv_direct = fit_lgbm(F_all, y, idx, last, tr, va, "raw", LGBM_MAIN, "LGBM direct target (ablation)")
    # Refit to get test predictions from same protocol.
    m_direct = lgb.LGBMRegressor(**LGBM_MAIN).fit(F_all[tr], y[idx[tr]], eval_set=[(F_all[va], y[idx[va]])], callbacks=[lgb.early_stopping(120, verbose=False)])
    test_direct = m_direct.predict(F_all[te])
    predictions_val["LGBM-direct"], predictions_test["LGBM-direct"] = pv_direct, test_direct
    lgb_rows["lgbm_direct_all"] = {"best_iteration": int(m_direct.best_iteration_), "features": int(F_all.shape[1])}
    # Ablation 2: residual target with levels only.
    m_levels, pv_levels = fit_lgbm(F_levels, y, idx, last, tr, va, "delta", LGBM_STABLE, "LGBM-delta levels only (ablation)")
    predictions_val["LGBM-levels"], predictions_test["LGBM-levels"] = pv_levels, m_levels.predict(F_levels[te]) + last[te]
    lgb_rows["lgbm_delta_levels"] = {"params": LGBM_STABLE, "best_iteration": int(m_levels.best_iteration_), "features": int(F_levels.shape[1])}
    # Ablation 3: no window summaries.
    m_diff, pv_diff = fit_lgbm(F_diff, y, idx, last, tr, va, "delta", LGBM_STABLE, "LGBM-delta levels+diffs (ablation)")
    predictions_val["LGBM-flatdiff"], predictions_test["LGBM-flatdiff"] = pv_diff, m_diff.predict(F_diff[te]) + last[te]
    lgb_rows["lgbm_delta_flatdiff"] = {"params": LGBM_STABLE, "best_iteration": int(m_diff.best_iteration_), "features": int(F_diff.shape[1])}
    results["lightgbm"] = lgb_rows
    # Persist feature importance for the main model.
    feature_names = [f"level_t{t}_f{j}" for t in range(WINDOW) for j in range(len(cols))]
    feature_names += [f"diff_t{t}_f{j}" for t in range(1, WINDOW) for j in range(len(cols))]
    feature_names += [f"stats_{s}_f{j}" for s in ["last", "first", "mean", "std", "min", "max", "trend"] for j in range(len(cols))]
    imp = model_main.booster_.feature_importance(importance_type="gain")
    pd.DataFrame({"feature": feature_names, "gain": imp}).sort_values("gain", ascending=False).to_csv(OUT / "task3_feature_importance.csv", index=False)
    # Also save the hand-engineered feature contribution: aggregate gain by variable.
    var_gain = {}
    for name, g in zip(feature_names, imp):
        # Feature names end in _f<index>.
        j = int(name.rsplit("_f", 1)[1])
        var_gain[cols[j]] = var_gain.get(cols[j], 0.0) + float(g)
    results["feature_gain_by_variable"] = dict(sorted(var_gain.items(), key=lambda kv: -kv[1]))

    # ---------- Neural sequence models ----------
    print("Neural sequence models...", flush=True)
    device = torch.device("cuda")
    Xtr = torch.tensor(Xw[tr], device=device)
    Xva = torch.tensor(Xw[va], device=device)
    Xte = torch.tensor(Xw[te], device=device)
    last_tr = torch.tensor(last[tr], device=device)
    last_va = torch.tensor(last[va], device=device)
    last_te = torch.tensor(last[te], device=device)
    ytr = torch.tensor(y[idx[tr]], device=device)
    yva = torch.tensor(yv_true, device=device)
    delta_std = results["data"]["train_delta_std"]
    neural_runs = {"cnn": [], "gru": [], "mlp": []}
    seed_val = {"cnn": [], "gru": [], "mlp": []}
    seed_test = {"cnn": [], "gru": [], "mlp": []}
    for kind in ["cnn", "gru", "mlp"]:
        for seed in [0, 1, 2]:
            pv_n, pt_n, info = train_neural(kind, seed, (Xtr, last_tr, ytr), (Xva, last_va, yva), (Xte, last_te), delta_std)
            state = info.pop("state_dict")
            torch.save(state, ART / f"task3_{kind}_seed{seed}.pt")
            neural_runs[kind].append(info)
            seed_val[kind].append(pv_n)
            seed_test[kind].append(pt_n)
        predictions_val[kind.upper()] = np.mean(seed_val[kind], axis=0)
        predictions_test[kind.upper()] = np.mean(seed_test[kind], axis=0)
        print(f"  {kind.upper()} 3-seed ensemble val RMSE={np.sqrt(mean_squared_error(yv_true, predictions_val[kind.upper()])):.4f}", flush=True)
    results["neural"] = {"delta_standardizer": delta_std, "runs": neural_runs, "aggregation": "arithmetic mean of three seeds for delta predictions"}

    # ---------- Validation-selected convex blend ----------
    blend_names = ["LGBM", "CNN", "GRU", "MLP", "Ridge"]
    P_val = np.column_stack([predictions_val[k] for k in blend_names])
    P_test = np.column_stack([predictions_test[k] for k in blend_names])
    def obj(w):
        return float(np.mean((P_val @ w - yv_true) ** 2))
    opt = scipy.optimize.minimize(obj, np.ones(len(blend_names)) / len(blend_names), method="SLSQP", bounds=[(0, 1)] * len(blend_names), constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1})
    weights = opt.x / opt.x.sum()
    predictions_val["Blend"] = P_val @ weights
    predictions_test["Blend"] = P_test @ weights
    results["blend"] = {"members": blend_names, "weights": dict(zip(blend_names, weights)), "validation_selected": True}
    print("Blend weights:", dict(zip(blend_names, np.round(weights, 4))), flush=True)

    # ---------- Evaluation ----------
    results["metrics_val"] = {}
    results["metrics_test"] = {}
    for name in predictions_val:
        results["metrics_val"][name] = regression_metrics(yv_true, predictions_val[name])
        results["metrics_test"][name] = regression_metrics(yt_true, predictions_test[name])
    print("\nVALIDATION")
    for k, v in sorted(results["metrics_val"].items(), key=lambda kv: kv[1]["rmse"]):
        print(f"  {k:16s} RMSE={v['rmse']:.4f} MAE={v['mae']:.4f} R2={v['r2']:.5f}")
    print("TEST")
    for k, v in sorted(results["metrics_test"].items(), key=lambda kv: kv[1]["rmse"]):
        print(f"  {k:16s} RMSE={v['rmse']:.4f} MAE={v['mae']:.4f} R2={v['r2']:.5f} MAPE={v['mape_pct']:.4f}%")
    # Save per-target predictions on both validation and test sets.
    def save_preds(mask, path, preds):
        d = {"date": df["date"].iloc[idx[mask]].to_numpy(), "true_co2": y[idx[mask]]}
        for name, p in preds.items():
            d[name] = p
        pd.DataFrame(d).to_csv(path, index=False, encoding="utf-8-sig")
    save_preds(va, OUT / "task3_validation_predictions.csv", predictions_val)
    save_preds(te, OUT / "task3_test_predictions.csv", predictions_test)
    # Error diagnostics for the final selected approach (Blend if it improves validation RMSE).
    best_single_val = min((k for k in predictions_val if k != "Blend"), key=lambda k: results["metrics_val"][k]["rmse"])
    # Parsimony rule fixed before viewing test results: adopt the blend only if
    # it lowers validation RMSE by at least 0.5% relative to the best single model.
    blend_gain = 1 - results["metrics_val"]["Blend"]["rmse"] / results["metrics_val"][best_single_val]["rmse"]
    final_name = "Blend" if blend_gain >= 0.005 else best_single_val
    results["blend_relative_validation_gain"] = float(blend_gain)
    results["selected_model"] = final_name
    yhat = predictions_test[final_name]
    err = yhat - yt_true
    order = np.argsort(-np.abs(err))[:10]
    results["test_worst_errors"] = [
        {"date": str(df.date.iloc[idx[te][i]]), "true": float(yt_true[i]), "pred": float(yhat[i]), "error": float(err[i])} for i in order
    ]
    results["test_error_quantiles_abs"] = {str(q): float(np.quantile(np.abs(err), q)) for q in [0.5, 0.75, 0.9, 0.95, 0.99, 1.0]}
    # Error by calendar hour (analysis only; timestamps are not model features).
    hours = pd.to_datetime(df.date.iloc[idx[te]]).dt.hour.to_numpy()
    results["test_by_hour"] = {
        str(h): {"n": int((hours == h).sum()), "rmse": float(np.sqrt(np.mean(err[hours == h] ** 2))), "mae": float(np.mean(np.abs(err[hours == h])))}
        for h in range(24)
    }
    results["test_delta_distribution"] = {"true_delta_std": float(np.std(yt_true - last[te])), "pred_delta_std": float(np.std(yhat - last[te]))}
    # Robustness: exclude the short clock gap's affected targets from test metrics.
    gap_orig = df.index[pd.to_datetime(df.date).diff() > pd.Timedelta(minutes=10)].tolist()
    gap_targets = idx[te]
    affected = np.zeros(len(gap_targets), dtype=bool)
    for g in gap_orig:
        affected |= (gap_targets >= g) & (gap_targets <= g + WINDOW)
    results["test_clock_gap_robustness"] = {"affected_windows": int(affected.sum()), "rmse_excluding": float(np.sqrt(np.mean(err[~affected] ** 2))), "mae_excluding": float(np.mean(np.abs(err[~affected])))}
    (OUT / "task3_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("selected:", final_name, "gap-affected windows:", int(affected.sum()), "RMSE excluding:", results["test_clock_gap_robustness"]["rmse_excluding"], flush=True)


if __name__ == "__main__":
    main()
