"""Generate every figure used in the report from saved data/results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "mathtext.fontset": "dejavusans",
    }
)

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
GREY = "#666666"


def save(fig, name):
    for ext in ["png"]:
        path = FIG / f"{name}.{ext}"
        fig.savefig(path)
    plt.close(fig)
    print("saved", name)


# -------------------------------------------------------------------------
# Task 1 figures
# -------------------------------------------------------------------------
def task1_figures():
    data = ROOT / "data/extracted/Cluster"
    labels = json.loads((data / "cluster_labels.json").read_text(encoding="utf-8"))
    classes = ["bottle", "cable", "leather", "pill", "tile", "transistor"]
    rng = np.random.default_rng(7)
    chosen = {}
    for c in classes:
        names = sorted(n for n, lab in labels.items() if lab == c)
        chosen[c] = rng.choice(names)
    fig, axes = plt.subplots(2, 6, figsize=(7.15, 2.68))
    for j, c in enumerate(classes):
        # Top row: one representative; bottom row: a different one, to show intra-class variation.
        avail = sorted(n for n, lab in labels.items() if lab == c)
        picks = [chosen[c], avail[(avail.index(chosen[c]) + 37) % len(avail)]]
        for i in range(2):
            ax = axes[i, j]
            with Image.open(data / "dataset" / picks[i]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(c, pad=3, fontsize=8)
    fig.subplots_adjust(wspace=0.04, hspace=0.05, left=0.01, right=0.99, top=0.91, bottom=0.01)
    save(fig, "fig_task1_examples")

    zd = np.load(RES / "task1_visual_data.npz", allow_pickle=True)
    X, yt = zd["dino_l2"], zd["y_true"].astype(int)
    emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(X)
    class_names = np.array(classes)
    colors = [BLUE, ORANGE, GREEN, GOLD, SKY, PURPLE]
    fig, ax = plt.subplots(figsize=(3.42, 2.85))
    for k, (c, col) in enumerate(zip(classes, colors)):
        sel = yt == k
        ax.scatter(emb[sel, 0], emb[sel, 1], s=15, color=col, alpha=0.86, edgecolors="white", linewidths=0.25, label=c)
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=3, frameon=False, handletextpad=0.2, columnspacing=0.8)
    save(fig, "fig_task1_tsne")

    m = json.loads((RES / "task1_metrics.json").read_text(encoding="utf-8"))
    diag = pd.DataFrame(m["k_diagnostics"])
    fig, ax1 = plt.subplots(figsize=(3.42, 2.45))
    ax1.plot(diag.k, diag.silhouette, "-o", color=GREEN, ms=4, lw=1.4, label="Silhouette")
    ax1.set_xlabel("Number of clusters $k$")
    ax1.set_ylabel("Silhouette coefficient", color=GREEN)
    ax1.tick_params(axis="y", colors=GREEN)
    ax1.set_xticks(diag.k)
    ax1.axvline(6, color=GREY, ls=":", lw=1)
    ax1.annotate("$k=6$: 0.725", xy=(6, diag.loc[diag.k == 6, "silhouette"].iloc[0]), xytext=(6.55, 0.58),
                 arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8), fontsize=7, color="#333333")
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(diag.k, diag.inertia, "--s", color=ORANGE, ms=3.5, lw=1.2, label="Inertia")
    ax2.set_ylabel("Within-cluster SSE", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE)
    lines = ax1.get_lines()[:1] + ax2.get_lines()[:1]
    ax1.legend(lines, ["Silhouette", "Inertia"], loc="upper right", frameon=False, bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_task1_k_selection")


# -------------------------------------------------------------------------
# Task 2 figures
# -------------------------------------------------------------------------
def center_crop_320(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        side = int(round(320 / 0.875))
        im = im.resize((side, side), Image.Resampling.BICUBIC)
        off = (side - 320) // 2
        return np.asarray(im.crop((off, off, off + 320, off + 320)))


def task2_figures():
    data = ROOT / "data/extracted/Image_Anomaly_Detection"
    fig, axes = plt.subplots(2, 4, figsize=(7.15, 3.9))
    for row, cls in enumerate(["hazelnut", "zipper"]):
        z = np.load(ROOT / ".cache" / f"task2_maps_{cls}_320.npz")
        maps, labels, scores = z["maps"], z["labels"].astype(int), z["scores"]
        scores_df = pd.read_csv(RES / f"task2_scores_{cls}_320.csv")
        # Hardest normal image (highest normal score) and highest-scoring anomaly.
        i_norm = int(np.where(labels == 0)[0][np.argmax(scores[labels == 0])])
        i_anom = int(np.where(labels == 1)[0][np.argmax(scores[labels == 1])])
        for col_offset, idx, kind in [(0, i_norm, "normal"), (2, i_anom, "anomalous")]:
            name = scores_df.iloc[idx]["path"]
            rgb = center_crop_320(data / cls / "test" / name)
            ax_img, ax_map = axes[row, col_offset], axes[row, col_offset + 1]
            ax_img.imshow(rgb)
            ax_img.set_xticks([]); ax_img.set_yticks([])
            for sp in ax_img.spines.values():
                sp.set_visible(False)
            ax_img.set_title(f"{kind.title()} {name}\nscore = {scores[idx]:.2f}", fontsize=7.4, pad=3)
            ax_map.imshow(rgb)
            hm = maps[idx].astype(float)
            hm = (hm - hm.min()) / max(hm.max() - hm.min(), 1e-9)
            cmap = plt.get_cmap("inferno")
            rgba = cmap(hm)
            rgba[..., 3] = 0.70 * hm**0.70
            ax_map.imshow(rgba, interpolation="bilinear")
            ax_map.set_xticks([]); ax_map.set_yticks([])
            for sp in ax_map.spines.values():
                sp.set_visible(False)
            ax_map.set_title("Patch distance map\n(lighter = more abnormal)", fontsize=7.4, pad=3)
        # row labels on the far left
        axes[row, 0].set_ylabel(cls, fontsize=9, fontweight="bold", labelpad=2)
    fig.subplots_adjust(wspace=0.06, hspace=0.32, left=0.055, right=0.995, top=0.87, bottom=0.02)
    save(fig, "fig_task2_evidence_maps")

    # ROC / precision-recall curves from the saved per-image scores.
    from sklearn.metrics import roc_curve, precision_recall_curve
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35))
    for cls, col in [("hazelnut", BLUE), ("zipper", ORANGE)]:
        d = pd.read_csv(RES / f"task2_scores_{cls}_320.csv")
        y, s = d.label.to_numpy(int), d.score.to_numpy(float)
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        axes[0].plot(fpr, tpr, color=col, lw=1.5, label=f"{cls} (AUROC = 1.000)")
        axes[1].plot(rec, prec, color=col, lw=1.5, label=f"{cls} (AUPR = 1.000)")
    axes[0].plot([0, 1], [0, 1], ls=":", color=GREY, lw=0.9)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axes[0].set_title("(a) Image-level ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axes[1].set_title("(b) Image-level precision-recall")
    for a in axes:
        a.legend(loc="lower right" if a is axes[0] else "lower left", frameon=False, fontsize=6.6)
    fig.subplots_adjust(wspace=0.34)
    save(fig, "fig_task2_curves")


# -------------------------------------------------------------------------
# Task 3 figures
# -------------------------------------------------------------------------
def task3_figures():
    df = pd.read_csv(RES / "task3_test_predictions.csv")
    df["date"] = pd.to_datetime(df["date"])
    m = json.loads((RES / "task3_metrics.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(7.15, 4.55), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02], hspace=0.08, wspace=0.23)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(df.date, df.true_co2, color="#222222", lw=0.72, label="Measured CO$_2$")
    ax.plot(df.date, df.LGBM, color=SKY, lw=0.72, alpha=0.94, label="LGBM residual forecast")
    ax.set_ylabel("CO$_2$ (ppm)")
    ax.set_title("(a) Chronological test period (5,240 ten-minute targets)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(loc="upper left", ncol=2, frameon=False)
    # Zoom window: two days containing large excursions.
    a, b = pd.Timestamp("2020-06-17 18:00"), pd.Timestamp("2020-06-19 12:00")
    z = df[(df.date >= a) & (df.date <= b)].copy()
    ax.text(pd.Timestamp("2020-06-17 18:00"), 518, "zoom →", fontsize=7, color=GREY)
    ax.axvspan(a, b, color=GOLD, alpha=0.12, lw=0)
    ax.grid(axis="y", alpha=0.18, lw=0.5)

    az = fig.add_subplot(gs[1, 0])
    az.plot(z.date, z.true_co2, "-o", color="#222222", lw=1.0, ms=2.0, label="Measured")
    az.plot(z.date, z.Persistence, ":", color=GREY, lw=1.0, label="Persistence")
    az.plot(z.date, z.LGBM, "--", color=ORANGE, lw=1.25, label="LGBM")
    az.set_ylabel("CO$_2$ (ppm)")
    az.set_title("(b) Two-day zoom: sharp short-lived excursions")
    az.xaxis.set_major_locator(mdates.HourLocator(interval=8))
    az.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    az.set_ylim(397, 550)
    az.legend(loc="upper left", ncol=3, frameon=False, fontsize=6.4, handlelength=2.4, columnspacing=0.8)
    az.tick_params(axis="x", labelsize=6.6)
    az.grid(axis="y", alpha=0.18, lw=0.5)

    ar = fig.add_subplot(gs[1, 1])
    err = (df.LGBM - df.true_co2).to_numpy()
    clipped = err[np.abs(err) <= 20]
    ar.hist(clipped, bins=np.linspace(-20, 20, 65), color=SKY, edgecolor="white", linewidth=0.25)
    ar.axvline(0, color="#222222", lw=0.7)
    metrics = m["metrics_test"]["LGBM"]
    ar.text(0.03, 0.96, f"RMSE = {metrics['rmse']:.3f} ppm\nMAE = {metrics['mae']:.3f} ppm\n$R^2$ = {metrics['r2']:.4f}",
            transform=ar.transAxes, va="top", fontsize=7.3)
    ar.text(0.98, 0.96, "6 points beyond ±20 ppm\n(max |e| = 37.39 ppm)", transform=ar.transAxes,
            ha="right", va="top", fontsize=6.5, color=GREY)
    ar.set_xlabel("Forecast error, $\\hat y_t-y_t$ (ppm)")
    ar.set_ylabel("Number of targets")
    ar.set_title("(c) Test error distribution (clipped view)")
    ar.grid(axis="y", alpha=0.15, lw=0.5)
    save(fig, "fig_task3_forecast")

    imp = m["feature_gain_by_variable"]
    top = list(imp.items())[:12][::-1]
    total = sum(imp.values())
    fig, ax = plt.subplots(figsize=(3.42, 2.75))
    names = [k for k, v in top]
    vals = np.array([v / total * 100 for k, v in top])
    cols = [ORANGE if n == "CO2 (ppm)" else BLUE for n in names]
    ax.barh(np.arange(len(names)), vals, color=cols, height=0.72)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=6.7)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("LGBM feature importance (top 12 variables)")
    ax.grid(axis="x", alpha=0.15, lw=0.5)
    for i, v in enumerate(vals):
        ax.text(v + 0.35, i, f"{v:.1f}", va="center", fontsize=6.2, color="#333333")
    ax.set_xlim(0, max(vals) * 1.18)
    save(fig, "fig_task3_importance")


# -------------------------------------------------------------------------
# Task 4 figures
# -------------------------------------------------------------------------
def task4_figures():
    tr = pd.read_csv(ROOT / "data/extracted/thyroid/train-set.csv")
    te = pd.read_csv(ROOT / "data/extracted/thyroid/test-set.csv")
    train_s = pd.read_csv(RES / "task4_train_scores.csv")
    test_s = pd.read_csv(RES / "task4_test_scores.csv")
    m = json.loads((RES / "task4_metrics.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.58), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})
    ax = axes[0]
    ax.scatter(tr.feature_2, tr.feature_4, s=5, color="#BDBDBD", alpha=0.48, lw=0, label="Train normal", rasterized=True)
    n = te.label == 0
    ax.scatter(te.loc[n, "feature_2"], te.loc[n, "feature_4"], s=11, facecolors="none", edgecolors=BLUE, linewidths=0.55, alpha=0.8, label="Test normal")
    a = te.label == 1
    ax.scatter(te.loc[a, "feature_2"], te.loc[a, "feature_4"], s=15, color=ORANGE, marker="x", linewidths=0.8, label="Test disease", zorder=5)
    ax.set_xscale("symlog", linthresh=0.2, linscale=0.7)
    ax.set_xticks([-0.2, 0, 0.2, 1, 5, 10, 20])
    ax.set_xticklabels(["-0.2", "0", "0.2", "1", "5", "10", "20"])
    ax.set_xlabel("feature_2 (symlog scale)")
    ax.set_ylabel("feature_4")
    ax.set_title("(a) Normal vs disease geometry")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.0, handletextpad=0.2, borderpad=0.15, labelspacing=0.25)
    ax.grid(alpha=0.12, lw=0.4)

    ax = axes[1]
    vals = [np.log1p(train_s["Ensemble_train_score"].to_numpy()), np.log1p(test_s.loc[n, "score_Ensemble"].to_numpy()), np.log1p(test_s.loc[a, "score_Ensemble"].to_numpy())]
    bp = ax.boxplot(vals, orientation="vertical", patch_artist=True, widths=0.52, showfliers=False, medianprops=dict(color="#222222", lw=1.0), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for patch, col in zip(bp["boxes"], ["#BDBDBD", SKY, ORANGE]):
        patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor("#333333"); patch.set_linewidth(0.6)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Train\nnormal", "Test\nnormal", "Test\ndisease"])
    ax.set_ylabel("log(1 + ensemble evidence)")
    ax.set_title("(b) Fused score distributions")
    ax.grid(axis="y", alpha=0.12, lw=0.4)

    ax = axes[2]
    em = m["method_metrics"]["Ensemble"]
    qs = [0.95, 0.975, 0.99, 0.995, 0.9975, 0.999]
    f1 = [em["threshold_scan"][str(q)]["f1"] for q in qs]
    rec = [em["threshold_scan"][str(q)]["recall_sensitivity"] for q in qs]
    prec = [em["threshold_scan"][str(q)]["precision"] for q in qs]
    xs = np.arange(len(qs))
    ax.plot(xs, rec, "-o", color=GREEN, ms=3.2, lw=1.25, label="Recall")
    ax.plot(xs, f1, "-s", color=BLUE, ms=3.2, lw=1.25, label="F1")
    ax.plot(xs, prec, "-^", color=ORANGE, ms=3.2, lw=1.25, label="Precision")
    ax.axvline(2, color=GREY, ls=":", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(["95", "97.5", "99", "99.5", "99.75", "99.9"], fontsize=6.4)
    ax.set_xlabel("Training-normal percentile (threshold)")
    ax.set_ylim(0.30, 1.04)
    ax.set_title("(c) Threshold trade-off")
    ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=5.9, handlelength=1.5, columnspacing=0.6, borderpad=0.1)
    ax.grid(axis="y", alpha=0.12, lw=0.4)
    fig.subplots_adjust(wspace=0.42, left=0.065, right=0.988, top=0.88, bottom=0.22)
    save(fig, "fig_task4_analysis")


# -------------------------------------------------------------------------
# Extension framework diagram
# -------------------------------------------------------------------------
def rounded_box(ax, x, y, w, h, text, face, edge, fs=6.4, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", linewidth=0.9,
                       edgecolor=edge, facecolor=face, transform=ax.transAxes)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", transform=ax.transAxes, color="#111111", linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, color="#444444"):
    a = FancyArrowPatch((x1, y1), (x2, y2), transform=ax.transAxes, arrowstyle="-|>", mutation_scale=10,
                        linewidth=1.0, color=color, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def extension_figure():
    fig, ax = plt.subplots(figsize=(7.15, 2.86))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # branch boxes
    rounded_box(ax, 0.012, 0.68, 0.17, 0.21, "RGB image\n$x\\in\\mathbb{R}^{H\\times W\\times3}$", "#E8F1F8", BLUE)
    rounded_box(ax, 0.012, 0.25, 0.17, 0.21, "Table record\n$x\\in\\mathbb{R}^{6}$", "#E7F5EF", GREEN)
    rounded_box(ax, 0.205, 0.68, 0.19, 0.21, "$E_{\\mathrm{img}}$: local patches\n(pretrained, frozen)", "#E8F1F8", BLUE)
    rounded_box(ax, 0.205, 0.25, 0.19, 0.21, "$E_{\\mathrm{tab}}$: standardised\nfeature vector", "#E7F5EF", GREEN)
    rounded_box(ax, 0.42, 0.68, 0.19, 0.21, "$M_{\\mathrm{img}}$: normal patches\nnearest-neighbour gap", "#E8F1F8", BLUE)
    rounded_box(ax, 0.42, 0.25, 0.19, 0.21, "$M_{\\mathrm{tab}}$: normal reference\nIF + GMM + robust $z^2$", "#E7F5EF", GREEN)
    rounded_box(ax, 0.635, 0.19, 0.175, 0.67, "Shared interface\n$s_m(x)\\in\\mathbb{R}$\n\nimage: $\\max_k d_k$\ntable: fused score\n\nlarger means\nmore anomalous", "#FFF4D6", "#B37B00", fs=6.5)
    rounded_box(ax, 0.835, 0.19, 0.155, 0.67, "Conformal layer\nheld-out normals\n\n$p_m(x)=$\n$\\frac{1+\\#\\{s_j\\geq s(x)\\}}{n_{\\mathrm{cal}}+1}$\n\nflag if $p_m(x)\\leq\\alpha$", "#FCEDE4", ORANGE, fs=6.6)
    for y in [0.785, 0.355]:
        arrow(ax, 0.184, y, 0.203, y)
        arrow(ax, 0.397, y, 0.418, y)
        arrow(ax, 0.612, y, 0.633, 0.525)
    arrow(ax, 0.812, 0.525, 0.833, 0.525)
    ax.text(0.012, 0.965, "Modality-specific evidence extraction", fontsize=8, fontweight="bold", color="#333333", transform=ax.transAxes)
    ax.text(0.635, 0.965, "Modality-agnostic calibration & decision", fontsize=8, fontweight="bold", color="#333333", transform=ax.transAxes)
    save(fig, "fig_extension_framework")


if __name__ == "__main__":
    task1_figures()
    task2_figures()
    task3_figures()
    task4_figures()
    extension_figure()
