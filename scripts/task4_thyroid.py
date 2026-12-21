"""Task 4: unsupervised disease detection on the six-feature thyroid data.

Only the 1,839 normal training records are used to fit models, estimate tail
distributions and set the operating threshold.  Test labels are loaded solely
for post-hoc evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/extracted/thyroid"
OUT = ROOT / "results"
SEED = 42
FEATURES = [f"feature_{i}" for i in range(1, 7)]


def binary_metrics(y, score, threshold):
    pred = (score > threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision),
        "recall_sensitivity": float(recall),
        "f1": float(f1),
        "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def tail_neglogp(reference_scores, query_scores):
    """Empirical upper-tail evidence: high score => large anomaly evidence."""
    ref = np.sort(np.asarray(reference_scores, dtype=np.float64))
    q = np.asarray(query_scores, dtype=np.float64)
    n = len(ref)
    n_ge = n - np.searchsorted(ref, q, side="left")  # include ties
    p = (n_ge + 0.5) / (n + 1.0)
    return -np.log(np.clip(p, 1e-12, 1.0))


def main():
    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "train-set.csv")
    test = pd.read_csv(DATA / "test-set.csv")
    Xtr = train[FEATURES].to_numpy(dtype=np.float64)
    Xte = test[FEATURES].to_numpy(dtype=np.float64)
    y = test["label"].to_numpy(dtype=int)
    assert np.isfinite(Xtr).all() and np.isfinite(Xte).all() and set(np.unique(y)) == {0, 1}
    scaler = StandardScaler().fit(Xtr)
    A, B = scaler.transform(Xtr), scaler.transform(Xte)
    results = {
        "dataset": {
            "train": list(train.shape), "test": list(test.shape), "features": FEATURES,
            "train_labels": "all normal (unlabelled training set)",
            "test_normal": int((y == 0).sum()), "test_disease": int((y == 1).sum()),
            "missing_values": int(train.isna().sum().sum() + test.isna().sum().sum()),
            "train_feature_mean": dict(zip(FEATURES, scaler.mean_.tolist())),
            "train_feature_std": dict(zip(FEATURES, scaler.scale_.tolist())),
            "train_feature_median": dict(zip(FEATURES, np.median(Xtr, axis=0).tolist())),
            "train_feature_q01": dict(zip(FEATURES, np.quantile(Xtr, 0.01, axis=0).tolist())),
            "train_feature_q99": dict(zip(FEATURES, np.quantile(Xtr, 0.99, axis=0).tolist())),
            "test_feature_mean_normal": dict(zip(FEATURES, Xte[y == 0].mean(axis=0).tolist())),
            "test_feature_mean_disease": dict(zip(FEATURES, Xte[y == 1].mean(axis=0).tolist())),
        }
    }
    raw_scores = {}
    train_scores = {}
    # 1. Mahalanobis distance with Ledoit-Wolf shrinkage.
    md = LedoitWolf().fit(A)
    train_scores["Mahalanobis"], raw_scores["Mahalanobis"] = md.mahalanobis(A), md.mahalanobis(B)
    # 2. Mean distance to k=50 nearest normal training records (self excluded).
    nn = NearestNeighbors(n_neighbors=51).fit(A)
    dtr, _ = nn.kneighbors(A)
    dte, _ = nn.kneighbors(B)
    # For training rows column 0 is the point itself, so drop it.  A test point
    # is not in the training set; its first 50 neighbours are columns 0..49
    # (we queried 51 only so that both cases can be handled consistently).
    train_scores["kNN50"], raw_scores["kNN50"] = dtr[:, 1:].mean(axis=1), dte[:, :50].mean(axis=1)
    # 3. Isolation Forest: subspace sampling emphasizes different feature subsets.
    iso = IsolationForest(n_estimators=1000, max_features=0.3, random_state=SEED, n_jobs=-1).fit(A)
    train_scores["IsolationForest"], raw_scores["IsolationForest"] = -iso.score_samples(A), -iso.score_samples(B)
    # 4. Two-component full-covariance Gaussian mixture negative log-likelihood.
    gmm = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-3, random_state=SEED, n_init=5).fit(A)
    train_scores["GMM2"], raw_scores["GMM2"] = -gmm.score_samples(A), -gmm.score_samples(B)
    # 5. Robust marginal z-square: sensitive to extreme values in original units.
    med = np.median(A, axis=0)
    mad = 1.4826 * np.median(np.abs(A - med), axis=0) + 1e-12
    train_scores["RobustZ2"], raw_scores["RobustZ2"] = (((A - med) / mad) ** 2).sum(1), (((B - med) / mad) ** 2).sum(1)
    # 6. Rank-evidence ensemble: average of three complementary, already fitted detectors.
    members = ["IsolationForest", "GMM2", "RobustZ2"]
    evidence_train = np.column_stack([tail_neglogp(train_scores[m], train_scores[m]) for m in members])
    evidence_test = np.column_stack([tail_neglogp(train_scores[m], raw_scores[m]) for m in members])
    train_scores["Ensemble"], raw_scores["Ensemble"] = evidence_train.mean(1), evidence_test.mean(1)
    results["ensemble"] = {"members": members, "fusion": "mean of empirical negative-log upper-tail probabilities; equal weights"}
    results["method_metrics"] = {}
    for name in ["Mahalanobis", "kNN50", "IsolationForest", "GMM2", "RobustZ2", "Ensemble"]:
        score = raw_scores[name]
        ref = train_scores[name]
        q99 = float(np.quantile(ref, 0.99, method="linear"))
        # For single scores, raw values are used. For ensemble, ranks were computed
        # before quantile; threshold is in rank-evidence units.
        row = {
            "rocauc": float(roc_auc_score(y, score)),
            "average_precision": float(average_precision_score(y, score)),
            "threshold_train_normal_q99": q99,
            "metrics_at_train_q99": binary_metrics(y, score, q99),
            "threshold_scan": {},
        }
        for q in [0.95, 0.975, 0.99, 0.995, 0.9975, 0.999]:
            row["threshold_scan"][str(q)] = binary_metrics(y, score, float(np.quantile(ref, q)))
        results["method_metrics"][name] = row
        print(f"{name:16s} AUROC={row['rocauc']:.4f} AP={row['average_precision']:.4f} @q99: F1={row['metrics_at_train_q99']['f1']:.4f} P={row['metrics_at_train_q99']['precision']:.4f} R={row['metrics_at_train_q99']['recall_sensitivity']:.4f} Acc={row['metrics_at_train_q99']['accuracy']:.4f} FP={row['metrics_at_train_q99']['fp']} FN={row['metrics_at_train_q99']['fn']}")
    # Save test scores with raw cluster assignment (no labels used to compute).
    outdf = pd.DataFrame({"sample_index": np.arange(len(y)), "label": y})
    for name in raw_scores:
        outdf[f"score_{name}"] = raw_scores[name]
        outdf[f"pred_{name}_q99"] = (raw_scores[name] > np.quantile(train_scores[name], 0.99)).astype(int)
    outdf.to_csv(OUT / "task4_test_scores.csv", index=False)
    # Save train-normal reference score distributions for figure/extension.
    pd.DataFrame({f"{k}_train_score": v for k, v in train_scores.items()}).to_csv(OUT / "task4_train_scores.csv", index=False)
    results["selected_model"] = "Ensemble"
    results["decision_rule"] = "outlier if fused_train_normal_99th_percentile_exceeded"
    results["test_metric_selected"] = results["method_metrics"]["Ensemble"]["metrics_at_train_q99"]
    # Feature-wise robust location and scale for report/extension.
    results["robust_center_standardized"] = med.tolist()
    results["robust_scale_standardized"] = mad.tolist()
    (OUT / "task4_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT / "task4_metrics.json")


if __name__ == "__main__":
    main()
