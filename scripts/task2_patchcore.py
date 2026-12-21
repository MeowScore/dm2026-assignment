"""Task 2: normal-reference PatchCore for image anomaly detection.

Only normal training images are stored in the patch memory bank.  The 50
labelled anomalous training images and a held-out subset of the normal
training images are used exclusively to validate the detector and choose its
operating threshold.  Test images are scored once with the frozen model.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/extracted/Image_Anomaly_Detection"
OUT = ROOT / "results"
CACHE = ROOT / ".cache"
SEED = 42
CLASSES = ["hazelnut", "zipper"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ImagePaths(Dataset):
    def __init__(self, paths, tfm):
        self.paths = list(paths)
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tfm(im.convert("RGB"))


class PatchBackbone(nn.Module):
    """Wide-ResNet50-2 truncated after layer3 with locally pooled patches."""

    def __init__(self):
        super().__init__()
        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        )
        self.layer3 = backbone.layer3
        self.out_channels = 512 + 1024

    def forward(self, x):
        f2 = self.stem(x)
        f3 = self.layer3(f2)
        # Locally aware descriptors: neighbourhood averaging before fusion.
        f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1, count_include_pad=True)
        f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1, count_include_pad=True)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


@torch.inference_mode()
def extract_projected_patches(paths, size, dim, device, batch_size=12, tag="train"):
    """Extract average-pooled patch tokens and apply a fixed random projection.

    Returns (N, H, W, dim) float32 CPU arrays.  No gradients or test statistics
    are used.  The projection matrix is generated from a fixed CPU seed.
    """
    tfm = T.Compose(
        [
            T.Resize(int(round(size / 0.875)), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    loader = DataLoader(ImagePaths(paths, tfm), batch_size=batch_size, shuffle=False, num_workers=0)
    model = PatchBackbone().to(device).eval()
    gen = torch.Generator(device="cpu").manual_seed(SEED + dim)
    proj_cpu = torch.randn(model.out_channels, dim, generator=gen, dtype=torch.float32) / math.sqrt(dim)
    proj = proj_cpu.to(device)
    result = []
    start = time.perf_counter()
    for i, x in enumerate(loader):
        f = model(x.to(device, non_blocking=True))
        b, c, h, w = f.shape
        flat = f.flatten(2).transpose(1, 2)  # B, HW, C
        z = flat @ proj  # B, HW, dim
        result.append(z.reshape(b, h, w, dim).float().cpu().numpy())
        if i % 5 == 0 or (i + 1) == len(loader):
            print(f"    {tag}: {min((i+1)*batch_size, len(paths))}/{len(paths)} images, {time.perf_counter()-start:.1f}s", flush=True)
    del model, proj
    torch.cuda.empty_cache()
    return np.concatenate(result, axis=0)


def image_scores_from_dist(dists: np.ndarray, n_patches: int) -> dict[str, np.ndarray]:
    """Aggregate per-patch nearest-neighbour distances into image scores.
    dists: (N, P) Euclidean distances.  We retain max and top-1% average.
    """
    dists = np.asarray(dists).reshape(-1, n_patches)
    k = max(1, int(round(0.01 * n_patches)))
    topk = np.partition(dists, n_patches - k, axis=1)[:, -k:].mean(axis=1)
    return {"max": dists.max(axis=1), "top1pct": topk, "mean": dists.mean(axis=1)}


class PatchIndex:
    def __init__(self, bank: np.ndarray, dim: int):
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.ascontiguousarray(bank.astype(np.float32)))
        self.bank = bank
        self.n_patches = bank.shape[0]

    def query(self, patches: np.ndarray, batch=1024):
        """Return Euclidean nearest-neighbour distance for each patch row."""
        n = patches.shape[0]
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, batch):
            q = np.ascontiguousarray(patches[s : s + batch].astype(np.float32))
            d2, _ = self.index.search(q, 1)
            out[s : s + batch] = np.sqrt(np.maximum(d2[:, 0], 0.0))
        return out


def eval_unsupervised(y, score):
    return {
        "auroc": float(roc_auc_score(y, score)),
        "aupr": float(average_precision_score(y, score)),
    }


def metrics_at(y, score, threshold):
    pred = (score > threshold).astype(np.int64)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "balanced_accuracy": float(0.5 * (r + tn / (tn + fp))) if (tn + fp) else float(r),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def choose_threshold(y_val, score_val):
    """Select threshold maximizing F1 on validation (normal calibration + train-bad)."""
    fpr, tpr, thr = roc_curve(y_val, score_val)
    # roc_curve thresholds; skip inf sentinel.
    finite = np.isfinite(thr)
    thr, fpr, tpr = thr[finite], fpr[finite], tpr[finite]
    eps = np.finfo(float).eps
    j = tpr - fpr
    # Prefer high threshold on ties.
    best = float(thr[np.argmax(j)])
    # Refine F1 across midpoints and observed scores.
    candidates = np.unique(np.r_[score_val, best])
    candidates = np.r_[candidates, (candidates[:-1] + candidates[1:]) / 2]
    best_f1, best_thr = -1.0, best
    for t in candidates:
        f = f1_score(y_val, (score_val > t).astype(int), zero_division=0)
        if f > best_f1 or (math.isclose(f, best_f1, abs_tol=1e-12) and t > best_thr):
            best_f1, best_thr = float(f), float(t)
    return float(best_thr), best_f1


def run_category(cls: str, size=224, dim=256, device="cuda"):
    print(f"\n===== {cls}: size={size}, projection={dim} =====", flush=True)
    paths_good = sorted((DATA / cls / "train/good").glob("*.png"))
    paths_bad = sorted((DATA / cls / "train/bad").glob("*.png"))
    paths_test = sorted((DATA / cls / "test").glob("*.png"))
    labels_json = json.loads((DATA / "image_anomaly_labels.json").read_text(encoding="utf-8"))
    test_labels = [1 if labels_json[f"{cls}/test/{p.name}"]["label"] == "bad" else 0 for p in paths_test]
    print(f"  normal train={len(paths_good)}, anomalous train={len(paths_bad)}, test={len(paths_test)} ({sum(test_labels)} bad)", flush=True)

    cache_path = CACHE / f"task2_patch_features_{cls}_{size}_{dim}.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        good_feats, bad_feats, test_feats = z["good"], z["bad"], z["test"]
        print("  loaded cached frozen-backbone features", flush=True)
    else:
        all_paths = paths_good + paths_bad + paths_test
        all_feats = extract_projected_patches(all_paths, size, dim, torch.device(device), tag=cls)
        ng, nb = len(paths_good), len(paths_bad)
        good_feats = all_feats[:ng]
        bad_feats = all_feats[ng : ng + nb]
        test_feats = all_feats[ng + nb :]
        CACHE.mkdir(exist_ok=True)
        np.savez(cache_path, good=good_feats, bad=bad_feats, test=test_feats)
    n, h, w, d = good_feats.shape
    P = h * w
    print(f"  patch grid={h}x{w}={P}, projected dimension={d}", flush=True)

    # Fixed random split of normal training images: 160 form the final normal
    # reference bank, while fivefold out-of-fold scores estimate the score
    # distribution of an unseen normal image relative to a same-sized bank.
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(paths_good))
    n_bank = 160
    bank_ids = np.sort(perm[:n_bank])
    calib_ids = np.sort(perm[n_bank:])
    bank = good_feats[bank_ids].reshape(-1, d)
    index = PatchIndex(bank, d)
    print(f"  memory bank: {len(bank):,} patch descriptors from {len(bank_ids)} normal images", flush=True)
    t0 = time.perf_counter()
    good_flat = good_feats.reshape(len(good_feats), P, d)
    bad_flat = bad_feats.reshape(len(bad_feats), P, d)
    test_flat = test_feats.reshape(len(test_feats), P, d)
    bad_dist = index.query(bad_flat.reshape(-1, d)).reshape(len(bad_flat), P)
    bad_scores = image_scores_from_dist(bad_dist, P)
    test_dist = index.query(test_flat.reshape(-1, d)).reshape(len(test_flat), P)
    test_scores = image_scores_from_dist(test_dist, P)
    print(f"  scoring train-bad and test took {time.perf_counter()-t0:.1f}s", flush=True)

    # Out-of-fold calibration of normal scores.  This gives 200 normal scores,
    # all produced by a 160-image bank that excludes the scored image.
    oof_scores = {agg: np.empty(n, dtype=np.float32) for agg in ["max", "top1pct", "mean"]}
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    t_oof = time.perf_counter()
    for fold, (fit_ids, held_ids) in enumerate(kf.split(np.arange(n)), start=1):
        fold_index = PatchIndex(good_feats[fit_ids].reshape(-1, d), d)
        fold_dist = fold_index.query(good_flat[held_ids].reshape(-1, d)).reshape(len(held_ids), P)
        fold_scores = image_scores_from_dist(fold_dist, P)
        for agg in oof_scores:
            oof_scores[agg][held_ids] = fold_scores[agg]
        del fold_index, fold_dist
        print(f"    OOF fold {fold}/5 done ({time.perf_counter()-t_oof:.1f}s)", flush=True)
    pd.DataFrame({
        "image": [paths_good[i].name for i in range(n)],
        **{f"oof_{k}": v for k, v in oof_scores.items()},
    }).to_csv(OUT / f"task2_validation_normal_{cls}_{size}.csv", index=False)
    pd.DataFrame({
        "image": [p.name for p in paths_bad], "label": 1,
        **{f"train_bad_{k}": v for k, v in bad_scores.items()},
    }).to_csv(OUT / f"task2_validation_bad_{cls}_{size}.csv", index=False)
    y_val = np.r_[np.zeros(n), np.ones(len(bad_flat))].astype(int)
    y_test = np.array(test_labels)
    res = {"class": cls, "size": size, "projection_dim": dim, "grid": [int(h), int(w)], "n_bank_images": int(n_bank), "n_bank_patches": int(len(bank)), "n_calib_oof": int(n), "aggregators": {}, "test_labels": y_test.tolist()}
    for agg in ["max", "top1pct", "mean"]:
        val_score = np.r_[oof_scores[agg], bad_scores[agg]]
        thr, val_f1 = choose_threshold(y_val, val_score)
        q95, q99 = np.quantile(oof_scores[agg], [0.95, 0.99])
        # Finite-sample split-conformal thresholds: ceil((n+1)(1-alpha))/n quantile.
        alpha05 = math.ceil((n + 1) * 0.95) / n
        alpha01 = math.ceil((n + 1) * 0.99) / n
        conf95 = float(np.quantile(oof_scores[agg], alpha05, method="higher"))
        conf99 = float(np.quantile(oof_scores[agg], alpha01, method="higher"))
        res["aggregators"][agg] = {
            "val_auroc": float(roc_auc_score(y_val, val_score)),
            "val_aupr": float(average_precision_score(y_val, val_score)),
            "val_best_f1": val_f1,
            "val_best_threshold": thr,
            "val_metrics_at_best": metrics_at(y_val, val_score, thr),
            "val_metrics_at_calib_q95": metrics_at(y_val, val_score, float(q95)),
            "val_metrics_at_calib_q99": metrics_at(y_val, val_score, float(q99)),
            "val_metrics_at_conformal_95": metrics_at(y_val, val_score, conf95),
            "val_metrics_at_conformal_99": metrics_at(y_val, val_score, conf99),
            "test_auroc": float(roc_auc_score(y_test, test_scores[agg])),
            "test_aupr": float(average_precision_score(y_test, test_scores[agg])),
            "test_metrics_at_val_best": metrics_at(y_test, test_scores[agg], thr),
            "test_metrics_at_calib_q95": metrics_at(y_test, test_scores[agg], float(q95)),
            "test_metrics_at_calib_q99": metrics_at(y_test, test_scores[agg], float(q99)),
            "test_metrics_at_conformal_95": metrics_at(y_test, test_scores[agg], conf95),
            "test_metrics_at_conformal_99": metrics_at(y_test, test_scores[agg], conf99),
            "conformal_95_quantile": conf95,
            "conformal_99_quantile": conf99,
            "calib_normal_mean": float(oof_scores[agg].mean()),
            "calib_normal_std": float(oof_scores[agg].std()),
            "test_score_min": float(test_scores[agg].min()),
            "test_score_max": float(test_scores[agg].max()),
        }
        print(f"  [{agg}] VAL AUROC={res['aggregators'][agg]['val_auroc']:.4f} bestF1={val_f1:.4f}; TEST AUROC={res['aggregators'][agg]['test_auroc']:.4f} AUPR={res['aggregators'][agg]['test_aupr']:.4f} F1@val={res['aggregators'][agg]['test_metrics_at_val_best']['f1']:.4f} P={res['aggregators'][agg]['test_metrics_at_val_best']['precision']:.4f} R={res['aggregators'][agg]['test_metrics_at_val_best']['recall']:.4f} Acc={res['aggregators'][agg]['test_metrics_at_val_best']['accuracy']:.4f}", flush=True)
    # Save per-image scores for the primary max aggregator and score maps for later figures.
    df = pd.DataFrame({"path": [p.name for p in paths_test], "label": y_test, "score": test_scores["max"], "score_top1pct": test_scores["top1pct"]})
    df.to_csv(OUT / f"task2_scores_{cls}_{size}.csv", index=False, encoding="utf-8-sig")
    # Recover spatial maps for all test images (small: 102 x H x W).
    maps = test_dist.reshape(len(test_flat), h, w)
    np.savez_compressed(CACHE / f"task2_maps_{cls}_{size}.npz", maps=maps.astype(np.float32), labels=y_test, scores=test_scores["max"])
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--classes", nargs="+", default=CLASSES)
    args = parser.parse_args()
    set_seed()
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for cls in args.classes:
        results[cls] = run_category(cls, args.size, args.dim, device=device)
    outfile = OUT / f"task2_patchcore_{args.size}.json"
    outfile.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", outfile)


if __name__ == "__main__":
    main()
