"""Extension 1: a modality-agnostic conformal wrapper for anomaly detection.

The same three-step interface is applied to dense image evidence and tabular
evidence: (i) learn a normal reference, (ii) output a scalar nonconformity
score, (iii) turn it into a distribution-free conformal p-value using normal
calibration data.  No labels are used for fitting or calibration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
ALPHAS = [0.005, 0.01, 0.02, 0.05, 0.10]


def conformal_pvalues(cal_scores, query_scores):
    ref = np.sort(np.asarray(cal_scores, dtype=np.float64))
    q = np.asarray(query_scores, dtype=np.float64)
    n = len(ref)
    c_ge = n - np.searchsorted(ref, q, side="left")
    return (c_ge + 1.0) / (n + 1.0)


def report(y, p, alpha):
    pred = p <= alpha
    return {
        "alpha": alpha,
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "tpr_recall": float((pred[y == 1]).mean()),
        "fpr": float((pred[y == 0]).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def tail_evidence(reference, query):
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    q = np.asarray(query, dtype=np.float64)
    n = len(ref)
    n_ge = n - np.searchsorted(ref, q, side="left")
    return -np.log(np.clip((n_ge + 0.5) / (n + 1.0), 1e-12, 1.0))


def fit_tabular_evidence(A_ref, queries: dict[str, np.ndarray]):
    """Fit the three diverse task-4 detectors using reference normals only."""
    iso = IsolationForest(n_estimators=1000, max_features=0.3, random_state=42, n_jobs=-1).fit(A_ref)
    gmm = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-3, random_state=42, n_init=5).fit(A_ref)
    med = np.median(A_ref, axis=0)
    mad = 1.4826 * np.median(np.abs(A_ref - med), axis=0) + 1e-12
    def raw(x):
        return {
            "IsolationForest": -iso.score_samples(x),
            "GMM2": -gmm.score_samples(x),
            "RobustZ2": (((x - med) / mad) ** 2).sum(1),
        }
    ref_raw = raw(A_ref)
    per_q = {name: raw(x) for name, x in queries.items()}
    out = {}
    for name in ["IsolationForest", "GMM2", "RobustZ2"]:
        out[name] = {key: tail_evidence(ref_raw[name], rawq[name]) for key, rawq in per_q.items()}
    return {key: np.mean([out[m][key] for m in out], axis=0) for key in per_q}


def main():
    results = {"alphas": ALPHAS, "tasks": {}}
    # ---------------- Image modality: reuse Task-2 PatchCore evidence ----------------
    for cls in ["hazelnut", "zipper"]:
        calib = pd.read_csv(OUT / f"task2_validation_normal_{cls}_320.csv")["oof_max"].to_numpy()
        test = pd.read_csv(OUT / f"task2_scores_{cls}_320.csv")
        y = test["label"].to_numpy(int)
        s = test["score"].to_numpy(float)
        p = conformal_pvalues(calib, s)
        row = {"modality": "RGB image", "n_cal": len(calib), "n_test": len(y), "n_test_anomaly": int(y.sum()), "auroc": float(roc_auc_score(y, s)), "aupr": float(average_precision_score(y, s)), "operating_points": [report(y, p, a) for a in ALPHAS], "p_values": p.tolist()}
        results["tasks"][f"image_{cls}"] = row
        print("image", cls, "AUROC", row["auroc"], [(a, round(report(y,p,a)["tpr_recall"],3), round(report(y,p,a)["fpr"],3)) for a in ALPHAS])
    # ---------------- Tabular modality: held-out normal calibration ----------------
    train = pd.read_csv(ROOT / "data/extracted/thyroid/train-set.csv")
    test = pd.read_csv(ROOT / "data/extracted/thyroid/test-set.csv")
    Xtr = train.to_numpy(float)
    Xte = test.iloc[:, :6].to_numpy(float)
    y = test["label"].to_numpy(int)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(Xtr))
    n_cal = 552  # 30% of the 1,839 normal records; held out from all fitting.
    idx_cal, idx_ref = perm[:n_cal], perm[n_cal:]
    scaler = StandardScaler().fit(Xtr[idx_ref])
    Aref = scaler.transform(Xtr[idx_ref])
    Acal = scaler.transform(Xtr[idx_cal])
    Ate = scaler.transform(Xte)
    fused = fit_tabular_evidence(Aref, {"cal": Acal, "test": Ate})
    cal, s = fused["cal"], fused["test"]
    p = conformal_pvalues(cal, s)
    row = {"modality": "6-D tabular", "n_ref": len(idx_ref), "n_cal": len(cal), "n_test": len(y), "n_test_anomaly": int(y.sum()), "auroc": float(roc_auc_score(y, s)), "aupr": float(average_precision_score(y, s)), "operating_points": [report(y, p, a) for a in ALPHAS], "p_values": p.tolist()}
    results["tasks"]["tabular_thyroid"] = row
    # Individual component diagnostics for this split.
    def raw_scores(Areference, Aqueries):
        iso = IsolationForest(n_estimators=1000, max_features=0.3, random_state=42, n_jobs=-1).fit(Areference)
        gmm = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-3, random_state=42, n_init=5).fit(Areference)
        med = np.median(Areference, axis=0)
        mad = 1.4826 * np.median(np.abs(Areference - med), axis=0) + 1e-12
        return {"IsolationForest": -iso.score_samples(Aqueries), "GMM2": -gmm.score_samples(Aqueries), "RobustZ2": (((Aqueries - med) / mad) ** 2).sum(1)}
    raw_test = raw_scores(Aref, Ate)
    results["tabular_split_component_auroc"] = {k: float(roc_auc_score(y, v)) for k, v in raw_test.items()}
    results["tabular_split"] = {"seed": 42, "n_ref": int(len(idx_ref)), "n_cal": int(n_cal), "calibration_indices_saved": False}
    print("tabular thyroid", "AUROC", row["auroc"], [(a, round(report(y,p,a)["tpr_recall"],3), round(report(y,p,a)["fpr"],3)) for a in ALPHAS])
    # Same-level score fusion remark: for paired data, combine calibrated p-values.
    # No image and thyroid records correspond to the same entity, so no fake pair experiment.
    results["paired_fusion_note"] = "The two benchmark datasets are independent; no paired-sample fusion is claimed. For paired observations, Fisher or Cauchy p-value combination provides a principled extension."
    pd.DataFrame({"label": y, "conformal_p_tabular": p, "evidence_score": s}).to_csv(OUT / "extension_tabular_conformal.csv", index=False)
    (OUT / "extension_cross_modal_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
