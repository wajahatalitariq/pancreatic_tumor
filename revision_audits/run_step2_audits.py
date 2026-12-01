# -*- coding: utf-8 -*-
"""
Step 2 Audits:
1. Source-group provenance, image metadata, FOV/intensity statistics, and representative visual grid (Q1)
2. Perceptual hash (dHash & DCT pHash), MD5, SSIM, and Swin-Raw cosine near-duplicate leakage audit
   across train/test boundaries in Regimes A, B, and C + deduplicated sensitivity evaluation (Q2)
3. Exact Harris keypoint, Delaunay triangle, and edge counts per slice across classes and sources
"""
import hashlib
import json
import os
import re
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import Delaunay
from skimage.metrics import structural_similarity as ssim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "CLEAN_DATASET"
CACHE_V2 = DATA_DIR / "cached_features_v2"
OUT_DIR = DATA_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "manifest.csv")
df["label_val"] = (df["label"] == "pancreatic_tumor").astype(int)
paths = [DATA_DIR / f for f in df["file"]]
y_all = df["label_val"].values
sg_all = df["source_group"].values

# Exact Regime A, B, C splits matching run_evaluation_pipeline.py
def get_contiguous_split(indices, labels, frac=0.75):
    tr, te = [], []
    for c in [0, 1]:
        c_idx = indices[labels[indices] == c]
        cut = int(len(c_idx) * frac)
        tr.append(c_idx[:cut])
        te.append(c_idx[cut:])
    return np.concatenate(tr), np.concatenate(te)

all_idx = np.arange(len(df))
tr_A, te_A = get_contiguous_split(all_idx, y_all, 0.75)
sg1_idx = np.where(sg_all == 1)[0]
tr_B, te_B = get_contiguous_split(sg1_idx, y_all, 0.75)
tr_C = sg1_idx
te_C = np.where(sg_all != 1)[0]

print(f"Regime A: {len(tr_A)}/{len(te_A)} | Regime B: {len(tr_B)}/{len(te_B)} | Regime C: {len(tr_C)}/{len(te_C)}")

# ------------------------------------------------------------------
# 1. Source Group Provenance, Metadata, Hashes, Keypoints
# ------------------------------------------------------------------
clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def compute_dhash(gray, hash_size=8):
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()

def compute_phash(gray, hash_size=8, highfreq_factor=4):
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:hash_size, :hash_size]
    med = np.median(dct_low[1:, 1:])
    return (dct_low > med).flatten()

md5s = []
dhashes = np.zeros((len(df), 64), dtype=np.uint8)
phashes = np.zeros((len(df), 64), dtype=np.uint8)
grays128 = np.zeros((len(df), 128, 128), dtype=np.uint8)

widths, heights, channels = [], [], []
mean_int, std_int, black_frac, border_mean = [], [], [], []
kp_counts, tri_counts, edge_counts = [], [], []
orig_patterns = []

for i, p in enumerate(paths):
    raw_bytes = p.read_bytes()
    md5s.append(hashlib.md5(raw_bytes).hexdigest())

    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    widths.append(w); heights.append(h); channels.append(ch)

    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_int.append(float(gray.mean()))
    std_int.append(float(gray.std()))
    black_frac.append(float((gray <= 5).mean()))
    # 10-px outer border intensity
    bmask = np.zeros_like(gray, dtype=bool)
    bmask[:10, :] = True; bmask[-10:, :] = True; bmask[:, :10] = True; bmask[:, -10:] = True
    border_mean.append(float(gray[bmask].mean()))

    dhashes[i] = compute_dhash(gray)
    phashes[i] = compute_phash(gray)
    grays128[i] = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)

    # Exact Stage 1 Harris + Delaunay
    raw256 = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(raw256, (5, 5), sigmaX=0)
    eq = clahe_obj.apply(blur)
    resp = cv2.dilate(cv2.cornerHarris(np.float32(eq), 2, 3, 0.04), None)
    r_max = float(resp.max())
    ys, xs = np.where(resp > 0.02 * r_max) if r_max > 0 else (np.array([]), np.array([]))
    kept = []
    if len(xs) > 0:
        order = np.argsort(-resp[ys, xs])
        for x, y in zip(xs[order], ys[order]):
            if all((x - kx) ** 2 + (y - ky) ** 2 >= 20 ** 2 for kx, ky in kept):
                kept.append((int(x), int(y)))
                if len(kept) >= 150:
                    break
    n_kp = len(kept)
    kp_counts.append(n_kp)
    if n_kp >= 3:
        tri = Delaunay(np.array(kept, dtype=np.int32))
        tri_counts.append(len(tri.simplices))
        edges = set()
        for s in tri.simplices:
            for a, b in [(0, 1), (1, 2), (0, 2)]:
                u, v = int(s[a]), int(s[b])
                edges.add((min(u, v), max(u, v)))
        edge_counts.append(len(edges))
    else:
        tri_counts.append(0)
        edge_counts.append(0)

    # Original filename pattern
    of = str(df.loc[i, "original_file"])
    orig_patterns.append(os.path.basename(of))

df["md5"] = md5s
df["width"] = widths; df["height"] = heights; df["channels"] = channels
df["mean_int"] = mean_int; df["std_int"] = std_int
df["black_frac"] = black_frac; df["border_mean"] = border_mean
df["kp_count"] = kp_counts; df["tri_count"] = tri_counts; df["edge_count"] = edge_counts
df["orig_basename"] = orig_patterns

# Source group provenance table
source_summary = {}
for sg in sorted(df["source_group"].unique()):
    sub = df[df["source_group"] == sg]
    dims = sub.apply(lambda r: f"{r['width']}x{r['height']}({r['channels']}ch)", axis=1).value_counts().head(5).to_dict()
    examples = sub["orig_basename"].head(3).tolist()
    source_summary[int(sg)] = {
        "n_total": int(len(sub)),
        "n_normal": int((sub["label_val"] == 0).sum()),
        "n_tumor": int((sub["label_val"] == 1).sum()),
        "odd_size_or_rgb_count": int(sub["odd_size_or_rgb"].sum()),
        "top_dimensions": dims,
        "mean_intensity": round(float(sub["mean_int"].mean()), 2),
        "std_intensity": round(float(sub["mean_int"].std()), 2),
        "black_bg_frac_mean": round(float(sub["black_frac"].mean()), 4),
        "border_10px_mean": round(float(sub["border_mean"].mean()), 2),
        "kp_mean": round(float(sub["kp_count"].mean()), 2),
        "kp_std": round(float(sub["kp_count"].std()), 2),
        "kp_median": float(sub["kp_count"].median()),
        "kp_iqr": [float(sub["kp_count"].quantile(0.25)), float(sub["kp_count"].quantile(0.75))],
        "sample_orig_names": examples,
    }

# Overall & class-wise keypoint stats
def stat_block(arr):
    arr = np.asarray(arr, dtype=float)
    return {
        "mean": round(float(arr.mean()), 2),
        "sd": round(float(arr.std(ddof=1)), 2),
        "median": round(float(np.median(arr)), 1),
        "q25": round(float(np.percentile(arr, 25)), 1),
        "q75": round(float(np.percentile(arr, 75)), 1),
        "min": int(arr.min()),
        "max": int(arr.max()),
    }

kp_norm = df[df["label_val"] == 0]["kp_count"].values
kp_tum = df[df["label_val"] == 1]["kp_count"].values
u_stat, u_p = stats.mannwhitneyu(kp_norm, kp_tum, alternative="two-sided")

keypoint_stats = {
    "overall_kp": stat_block(df["kp_count"]),
    "normal_kp": stat_block(kp_norm),
    "tumor_kp": stat_block(kp_tum),
    "mannwhitney_U": float(u_stat),
    "mannwhitney_p": float(u_p),
    "overall_triangles": stat_block(df["tri_count"]),
    "overall_edges": stat_block(df["edge_count"]),
    "at_cap_150_count": int((df["kp_count"] >= 150).sum()),
}

# ------------------------------------------------------------------
# 2. Near-Duplicate Audit across Train/Test Boundaries
# ------------------------------------------------------------------
swin_raw = np.load(CACHE_V2 / "swin_raw.npy")
swin_norm = swin_raw / (np.linalg.norm(swin_raw, axis=1, keepdims=True) + 1e-12)

exact_md5_dups = int(df["md5"].duplicated().sum())

def audit_boundary(name, tr_idx, te_idx):
    # Hamming distances: (n_te, n_tr)
    d_te, d_tr = dhashes[te_idx], dhashes[tr_idx]
    p_te, p_tr = phashes[te_idx], phashes[tr_idx]
    d_ham = (d_te[:, None, :] != d_tr[None, :, :]).sum(axis=2)
    p_ham = (p_te[:, None, :] != p_tr[None, :, :]).sum(axis=2)
    min_d = d_ham.min(axis=1)
    min_p = p_ham.min(axis=1)
    best_p_tr = tr_idx[p_ham.argmin(axis=1)]

    # Cosine similarity in Swin-Raw
    cos_mat = swin_norm[te_idx] @ swin_norm[tr_idx].T
    max_cos = cos_mat.max(axis=1)
    best_cos_tr = tr_idx[cos_mat.argmax(axis=1)]

    # Exact MD5 cross-boundary overlap
    md5_tr_set = set(df.loc[tr_idx, "md5"])
    md5_cross = sum(1 for m in df.loc[te_idx, "md5"] if m in md5_tr_set)

    # SSIM against top-3 candidates (union of closest pHash, dHash, and cosine neighbors for speed & exactness)
    max_ssims = np.zeros(len(te_idx), dtype=float)
    same_label_at_best_ssim = np.zeros(len(te_idx), dtype=bool)
    for k, ti in enumerate(te_idx):
        cand_idx = set()
        for idx_c in np.argsort(p_ham[k])[:3]:
            cand_idx.add(tr_idx[idx_c])
        for idx_c in np.argsort(d_ham[k])[:3]:
            cand_idx.add(tr_idx[idx_c])
        for idx_c in np.argsort(-cos_mat[k])[:3]:
            cand_idx.add(tr_idx[idx_c])
        best_s = -1.0
        best_j = -1
        img_a = grays128[ti]
        for cj in cand_idx:
            s_val = ssim(img_a, grays128[cj], data_range=255)
            if s_val > best_s:
                best_s = s_val
                best_j = cj
        max_ssims[k] = best_s
        same_label_at_best_ssim[k] = (y_all[ti] == y_all[best_j])

    # Deduplicated sensitivity check (Linear/Logistic on Swin-Raw as clean baseline)
    sc = StandardScaler().fit(swin_raw[tr_idx])
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf.fit(sc.transform(swin_raw[tr_idx]), y_all[tr_idx])
    probs_all = clf.predict_proba(sc.transform(swin_raw[te_idx]))[:, 1]
    preds_all = (probs_all >= 0.5).astype(int)

    # Strict deduplication mask: exclude test slices with pHash<=8 OR dHash<=8 OR SSIM>=0.85
    keep_strict = (min_p > 8) & (min_d > 8) & (max_ssims < 0.85)
    keep_mod = (min_p > 6) & (min_d > 6) & (max_ssims < 0.90)

    def eval_sub(mask):
        n_k = int(mask.sum())
        if n_k == 0 or len(np.unique(y_all[te_idx][mask])) < 2:
            return {"n_kept": n_k, "acc": None, "bal_acc": None, "auc": None}
        yt = y_all[te_idx][mask]
        yp = preds_all[mask]
        ypr = probs_all[mask]
        return {
            "n_kept": n_k,
            "n_removed": int((~mask).sum()),
            "acc": round(float(accuracy_score(yt, yp)) * 100, 2),
            "bal_acc": round(float(balanced_accuracy_score(yt, yp)) * 100, 2),
            "auc": round(float(roc_auc_score(yt, ypr)), 4),
            "mcc": round(float(matthews_corrcoef(yt, yp)), 4),
        }

    return {
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "exact_md5_cross_boundary": int(md5_cross),
        "dhash_le4": int((min_d <= 4).sum()),
        "dhash_le6": int((min_d <= 6).sum()),
        "dhash_le8": int((min_d <= 8).sum()),
        "dhash_min_median": float(np.median(min_d)),
        "phash_le4": int((min_p <= 4).sum()),
        "phash_le6": int((min_p <= 6).sum()),
        "phash_le8": int((min_p <= 8).sum()),
        "phash_min_median": float(np.median(min_p)),
        "ssim_ge_095": int((max_ssims >= 0.95).sum()),
        "ssim_ge_090": int((max_ssims >= 0.90).sum()),
        "ssim_ge_085": int((max_ssims >= 0.85).sum()),
        "ssim_max_mean": round(float(max_ssims.mean()), 4),
        "ssim_max_median": round(float(np.median(max_ssims)), 4),
        "ssim_max_95pct": round(float(np.percentile(max_ssims, 95)), 4),
        "cos_ge_098": int((max_cos >= 0.98).sum()),
        "cos_ge_095": int((max_cos >= 0.95).sum()),
        "cos_max_mean": round(float(max_cos.mean()), 4),
        "cos_max_median": round(float(np.median(max_cos)), 4),
        "full_test_swin_raw_logreg": eval_sub(np.ones(len(te_idx), dtype=bool)),
        "dedup_moderate_p6_d6_s090": eval_sub(keep_mod),
        "dedup_strict_p8_d8_s085": eval_sub(keep_strict),
    }

dup_audit = {
    "dataset_exact_md5_duplicates": exact_md5_dups,
    "Regime_A": audit_boundary("Regime_A", tr_A, te_A),
    "Regime_B": audit_boundary("Regime_B", tr_B, te_B),
    "Regime_C": audit_boundary("Regime_C", tr_C, te_C),
}

# ------------------------------------------------------------------
# 3. Representative Source Group Visual Grid (300 DPI)
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8), dpi=300)
plt.rcParams["font.family"] = "sans-serif"

panels = [
    (0, 0, "Source 0 — Normal (n=200)\n0 Tumor slices"),
    (1, 0, "Source 1 — Normal (n=220)\nMixed cohort"),
    (1, 1, "Source 1 — Tumor (n=243)\nMixed cohort"),
    (2, 1, "Source 2 — Tumor (n=121)\n0 Normal slices"),
    (3, 0, "Source 3 — Normal (n=200)\nNear-pure Normal"),
    (3, 1, "Source 3 — Tumor (n=8)\nRare Tumor in G3"),
]

# Top row: 4 sources (Normal/Tumor primary), Bottom row: Intensity histogram + second examples
# Cleaner 2x4 layout: Row 0 = 1st representative slice per (Source, Class), Row 1 = 2nd slice or Intensity Profile
specs = [
    (0, 0, 10, "(a) Source 0: Normal\n(N=200, T=0)"),
    (1, 0, 20, "(b) Source 1: Normal\n(N=220, T=243)"),
    (1, 1, 20, "(c) Source 1: Tumor\n(N=220, T=243)"),
    (2, 1, 15, "(d) Source 2: Tumor\n(N=0, T=121)"),
    (3, 0, 15, "(e) Source 3: Normal\n(N=200, T=8)"),
    (3, 1, 2,  "(f) Source 3: Tumor\n(N=200, T=8)"),
]

for col, (sg, lbl, offset, title) in enumerate(specs[:4]):
    sub = df[(df["source_group"] == sg) & (df["label_val"] == lbl)]
    row = sub.iloc[min(offset, len(sub) - 1)]
    im = cv2.imread(str(DATA_DIR / row["file"]), cv2.IMREAD_GRAYSCALE)
    axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=255)
    axes[0, col].set_title(title, fontsize=10, fontweight="bold", pad=6)
    axes[0, col].set_xlabel(f"{row['width']}×{row['height']} | μ={row['mean_int']:.1f} | BG={row['black_frac']*100:.0f}%", fontsize=8.5)
    axes[0, col].set_xticks([]); axes[0, col].set_yticks([])

for col, (sg, lbl, offset, title) in enumerate(specs[4:]):
    sub = df[(df["source_group"] == sg) & (df["label_val"] == lbl)]
    row = sub.iloc[min(offset, len(sub) - 1)]
    im = cv2.imread(str(DATA_DIR / row["file"]), cv2.IMREAD_GRAYSCALE)
    axes[1, col].imshow(im, cmap="gray", vmin=0, vmax=255)
    axes[1, col].set_title(title, fontsize=10, fontweight="bold", pad=6)
    axes[1, col].set_xlabel(f"{row['width']}×{row['height']} | μ={row['mean_int']:.1f} | BG={row['black_frac']*100:.0f}%", fontsize=8.5)
    axes[1, col].set_xticks([]); axes[1, col].set_yticks([])

# Panel (g): Mean intensity distributions by Source Group
colors_sg = {0: "#1f77b4", 1: "#2ca02c", 2: "#d62728", 3: "#9467bd"}
ax_g = axes[1, 2]
for sg in [0, 1, 2, 3]:
    vals = df[df["source_group"] == sg]["mean_int"].values
    ax_g.hist(vals, bins=18, alpha=0.55, label=f"Source {sg}", color=colors_sg[sg], edgecolor="black", linewidth=0.4)
ax_g.set_title("(g) Slice Mean Intensity by Source", fontsize=10, fontweight="bold", pad=6)
ax_g.set_xlabel("Mean Grayscale Intensity (0–255)", fontsize=8.5)
ax_g.set_ylabel("Slice Count", fontsize=8.5)
ax_g.legend(fontsize=8, frameon=True)
ax_g.grid(alpha=0.25, linestyle="--")

# Panel (h): Harris keypoint distribution by Source Group
ax_h = axes[1, 3]
kp_data = [df[df["source_group"] == sg]["kp_count"].values for sg in [0, 1, 2, 3]]
bp = ax_h.boxplot(kp_data, tick_labels=["Src 0", "Src 1", "Src 2", "Src 3"], patch_artist=True)
for patch, sg in zip(bp["boxes"], [0, 1, 2, 3]):
    patch.set_facecolor(colors_sg[sg])
    patch.set_alpha(0.65)
ax_h.set_title("(h) Harris Keypoints per Slice", fontsize=10, fontweight="bold", pad=6)
ax_h.set_ylabel("Detected Keypoints (d_nms=20 px)", fontsize=8.5)
ax_h.grid(alpha=0.25, linestyle="--", axis="y")

plt.tight_layout(pad=1.2)
fig_path = OUT_DIR / "fig_source_provenance_grid.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()

out = {
    "source_provenance": source_summary,
    "keypoint_stats": keypoint_stats,
    "near_duplicate_audit": dup_audit,
    "figure_path": str(fig_path),
}
json_path = OUT_DIR / "step2_audit_results.json"
json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\n=== STEP 2 SUMMARY ===")
print(json.dumps(out, indent=2))
