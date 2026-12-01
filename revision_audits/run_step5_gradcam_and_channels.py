# -*- coding: utf-8 -*-
"""
Step 5: Spatial Interpretability (Swin-V2 Grad-CAM Saliency) & Selected Channel Audit (Reviewer Q8)
1. Computes exact Swin-V2 Stage-4 Gradient-weighted spatial activation maps (Grad-CAM) for
   Raw CT vs. Harris+Delaunay across Normal, Tumor, Source-3 burned-in text, and OOD misclassified slices.
2. Quantifies the fraction of top Grad-CAM saliency mass falling on the outer FOV/border vs. central
   abdominal/pancreatic region (objective spatial confounder metric!).
3. Answers Reviewer Q8 quantitatively:
   - Distribution of HHO (5 seeds) vs. L1-Logistic vs. Mutual-Info selected channels across 768 dims
   - Exact Jaccard overlaps (HHO-vs-L1, HHO-vs-MI, L1-vs-MI)
   - Uniformity test (KS test) across embedding indices
   - Correlation (Spearman |rho|) of selected vs. unselected channels with non-anatomical confounders:
     (i) slice mean intensity, (ii) black background fraction, (iii) outer 10-px border intensity,
     and (iv) vertical intensity asymmetry (top-half minus bottom-half = spine/couch orientation proxy!)
"""
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "CLEAN_DATASET"
CACHE_V2 = DATA_DIR / "cached_features_v2"
OUT_DIR = DATA_DIR / "outputs"

df = pd.read_csv(DATA_DIR / "manifest.csv")
y_all = (df["label"] == "pancreatic_tumor").astype(int).values
sg_all = df["source_group"].values
paths = [str(DATA_DIR / f) for f in df["file"]]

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

swin_raw = np.load(CACHE_V2 / "swin_raw.npy")
swin_harris = np.load(CACHE_V2 / "swin_harris_mesh.npy")
harris_rgb256 = np.load(CACHE_V2 / "harris_mesh_rgb256.npy")

# ------------------------------------------------------------------
# 1. Compute Slice-Level Non-Anatomical Confounder Proxies (N=992)
# ------------------------------------------------------------------
mean_int = np.zeros(len(paths))
bg_frac = np.zeros(len(paths))
border_int = np.zeros(len(paths))
vert_asym = np.zeros(len(paths))  # top-half mean minus bottom-half mean (orientation/spine proxy!)
raw_rgb256 = np.zeros((len(paths), 256, 256, 3), dtype=np.uint8)

for i, p in enumerate(paths):
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    g256 = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
    raw_rgb256[i] = cv2.cvtColor(g256, cv2.COLOR_GRAY2RGB)
    gf = g256.astype(np.float32)
    mean_int[i] = gf.mean()
    bg_frac[i] = (gf <= 5).mean()
    bmask = np.zeros((256, 256), dtype=bool)
    bmask[:12, :] = True; bmask[-12:, :] = True; bmask[:, :12] = True; bmask[:, -12:] = True
    border_int[i] = gf[bmask].mean()
    # Spine/couch orientation proxy: top 40% minus bottom 40%
    vert_asym[i] = gf[:102, :].mean() - gf[154:, :].mean()

confounders = {
    "mean_intensity": mean_int,
    "bg_black_fraction": bg_frac,
    "outer_border_intensity": border_int,
    "vertical_orientation_asym": vert_asym,
}

# ------------------------------------------------------------------
# 2. Channel Distribution & Confounder Correlation Audit (HHO vs L1 vs MI)
# ------------------------------------------------------------------
def run_hho_mask(X_train, y_train, seed=42):
    rng = np.random.default_rng(seed)
    sc = StandardScaler().fit(X_train)
    Xs = sc.transform(X_train)
    n_feat = Xs.shape[1]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    splits = list(skf.split(Xs, y_train))

    def eval_mask(pos_vec):
        mask = (1.0 / (1.0 + np.exp(-np.clip(pos_vec, -10, 10)))) > 0.5
        n_sel = int(mask.sum())
        if n_sel < 10:
            return 1.0
        accs = []
        for ti, vi in splits:
            clf = LogisticRegression(C=1.0, max_iter=100, solver="liblinear", random_state=seed)
            clf.fit(Xs[ti][:, mask], y_train[ti])
            accs.append(clf.score(Xs[vi][:, mask], y_train[vi]))
        return 0.99 * (1.0 - float(np.mean(accs))) + 0.01 * (n_sel / n_feat)

    pos = rng.uniform(-0.5, 0.8, size=(20, n_feat))
    fits = np.array([eval_mask(p) for p in pos])
    best_idx = int(np.argmin(fits))
    rabbit = pos[best_idx].copy()
    rabbit_fit = float(fits[best_idx])
    for t in range(25):
        E1 = 2.0 * (1.0 - t / 25)
        for i in range(20):
            E = E1 * (2.0 * rng.random() - 1.0)
            if abs(E) >= 1.0:
                if rng.random() >= 0.5:
                    rh = pos[rng.integers(0, 20)]
                    pos[i] = rh - rng.random() * np.abs(rh - 2.0 * rng.random() * pos[i])
                else:
                    pos[i] = (rabbit - pos.mean(axis=0)) - rng.random() * (rng.random() * 2.0 - 1.0)
            else:
                r = rng.random()
                J = 2.0 * (1.0 - rng.random())
                if r >= 0.5 and abs(E) >= 0.5:
                    pos[i] = (rabbit - pos[i]) - E * np.abs(J * rabbit - pos[i])
                elif r >= 0.5 and abs(E) < 0.5:
                    pos[i] = rabbit - E * np.abs(rabbit - pos[i])
                else:
                    pos[i] = rabbit - E * np.abs(J * rabbit - pos.mean(axis=0))
            fv = eval_mask(pos[i])
            if fv < rabbit_fit:
                rabbit_fit = fv
                rabbit = pos[i].copy()
    return (1.0 / (1.0 + np.exp(-np.clip(rabbit, -10, 10)))) > 0.5

print("[1/3] Running channel distribution & confounder-correlation audit (Q8)...")
sc_A = StandardScaler().fit(swin_harris[tr_A])
Xh_tr_A = sc_A.transform(swin_harris[tr_A])

# 5-seed HHO masks on Regime A
hho_masks_A = [run_hho_mask(swin_harris[tr_A], y_all[tr_A], seed=s) for s in [42, 43, 44, 45, 46]]
hho_seed42_idx = set(np.where(hho_masks_A[0])[0].tolist())
k_sel = len(hho_seed42_idx)

# L1-Logistic top-k_sel channels (strictly on Regime A train)
l1_clf = LogisticRegression(penalty="l1", C=0.5, solver="liblinear", max_iter=1000, random_state=42)
l1_clf.fit(Xh_tr_A, y_all[tr_A])
l1_abs = np.abs(l1_clf.coef_[0])
l1_nonzero = set(np.where(l1_abs > 1e-6)[0].tolist())
l1_topk_idx = set(np.argsort(-l1_abs)[:k_sel].tolist())

# Mutual Information top-k_sel channels (strictly on Regime A train)
mi_scores = mutual_info_classif(Xh_tr_A, y_all[tr_A], random_state=42)
mi_topk_idx = set(np.argsort(-mi_scores)[:k_sel].tolist())

def jaccard(a, b):
    return round(len(a & b) / max(len(a | b), 1), 4)

hho_union = set().union(*[set(np.where(m)[0].tolist()) for m in hho_masks_A])
hho_inter = set.intersection(*[set(np.where(m)[0].tolist()) for m in hho_masks_A])
hho_pair_j = [jaccard(set(np.where(hho_masks_A[i])[0]), set(np.where(hho_masks_A[j])[0]))
              for i in range(5) for j in range(i + 1, 5)]

# KS uniformity test of channel indices across [0, 767]
ks_hho = stats.kstest(np.array(sorted(hho_seed42_idx)) / 767.0, "uniform")
ks_l1 = stats.kstest(np.array(sorted(l1_topk_idx)) / 767.0, "uniform")

# Compute Spearman |rho| of EVERY 768 Swin-V2 channel with each confounder proxy + diagnosis label
chan_corrs = {cname: np.zeros(768) for cname in confounders}
chan_corrs["diagnosis_label"] = np.zeros(768)
for j in range(768):
    col = swin_harris[:, j]
    for cname, cvec in confounders.items():
        chan_corrs[cname][j] = abs(stats.spearmanr(col, cvec).statistic)
    chan_corrs["diagnosis_label"][j] = abs(stats.spearmanr(col, y_all).statistic)

def summarize_channel_set(idx_set):
    idxs = sorted(idx_set)
    out_d = {"n_channels": len(idxs)}
    for cname, arr in chan_corrs.items():
        out_d[f"mean_abs_rho_{cname}"] = round(float(arr[idxs].mean()), 4)
        out_d[f"max_abs_rho_{cname}"] = round(float(arr[idxs].max()), 4)
    # Fraction of selected channels whose strongest correlation is a NON-anatomical confounder > diagnosis
    max_conf = np.maximum.reduce([chan_corrs[c][idxs] for c in confounders])
    out_d["frac_confounder_gt_diag"] = round(float((max_conf > chan_corrs["diagnosis_label"][idxs]).mean()), 4)
    return out_d

channel_audit = {
    "hho_seed42_k": k_sel,
    "hho_5seed_counts": [int(m.sum()) for m in hho_masks_A],
    "hho_5seed_mean_jaccard": round(float(np.mean(hho_pair_j)), 4),
    "hho_5seed_union_size": len(hho_union),
    "hho_5seed_intersection_size": len(hho_inter),
    "l1_nonzero_count": len(l1_nonzero),
    "jaccard_hho42_vs_l1_topk": jaccard(hho_seed42_idx, l1_topk_idx),
    "jaccard_hho42_vs_mi_topk": jaccard(hho_seed42_idx, mi_topk_idx),
    "jaccard_l1_topk_vs_mi_topk": jaccard(l1_topk_idx, mi_topk_idx),
    "ks_uniform_hho42": {"stat": round(float(ks_hho.statistic), 4), "p": round(float(ks_hho.pvalue), 4)},
    "ks_uniform_l1_topk": {"stat": round(float(ks_l1.statistic), 4), "p": round(float(ks_l1.pvalue), 4)},
    "confounder_correlation_all_768": summarize_channel_set(set(range(768))),
    "confounder_correlation_hho42": summarize_channel_set(hho_seed42_idx),
    "confounder_correlation_l1_topk": summarize_channel_set(l1_topk_idx),
    "confounder_correlation_mi_topk": summarize_channel_set(mi_topk_idx),
}

# ------------------------------------------------------------------
# 3. Swin-V2 Spatial Grad-CAM Saliency Audit (Raw CT vs Harris+Delaunay)
# ------------------------------------------------------------------
print("[2/3] Computing Swin-V2 Stage-4 Grad-CAM spatial saliency maps on GPU...")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

# Fit linear decision heads on Source 1 (Regime C train) for both Raw CT and Harris+Delaunay
def make_linear_head_weights(X_tr, y_tr):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc.transform(X_tr), y_tr)
    # Equivalent weight on unscaled embedding x: w_eff = coef / scale, b_eff = intercept - sum(coef * mean / scale)
    w_eff = (clf.coef_[0] / sc.scale_).astype(np.float32)
    b_eff = float(clf.intercept_[0] - np.sum(clf.coef_[0] * sc.mean_ / sc.scale_))
    return torch.from_numpy(w_eff).to(DEVICE), torch.tensor(b_eff, dtype=torch.float32, device=DEVICE)

w_raw, b_raw = make_linear_head_weights(swin_raw[tr_C], y_all[tr_C])
w_hd, b_hd = make_linear_head_weights(swin_harris[tr_C], y_all[tr_C])

swin = timm.create_model("swinv2_tiny_window8_256", pretrained=True, num_classes=0).to(DEVICE)
swin.eval()

def compute_swin_gradcam(img_rgb256, w_vec, b_val):
    """Grad-CAM over Swin-V2 final spatial token map (8x8x768) -> upsampled 256x256 heatmap."""
    t = torch.from_numpy(img_rgb256).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
    t = (t - IMAGENET_MEAN) / IMAGENET_STD
    t.requires_grad_(True)

    # Forward features before global pooling: swin.forward_features(t) returns (1, 8, 8, 768) or (1, 768, 8, 8)
    feat_map = swin.forward_features(t)
    feat_map.retain_grad()
    # Global average pool matching timm head
    if feat_map.ndim == 4 and feat_map.shape[-1] == 768:
        pooled = feat_map.mean(dim=(1, 2))  # (1, 768)
        nhwc = True
    elif feat_map.ndim == 4 and feat_map.shape[1] == 768:
        pooled = feat_map.mean(dim=(2, 3))
        nhwc = False
    else:
        pooled = feat_map.mean(dim=1)
        nhwc = None

    logit = (pooled[0] * w_vec).sum() + b_val
    prob = float(torch.sigmoid(logit).item())
    swin.zero_grad()
    logit.backward()

    grads = feat_map.grad.detach()
    acts = feat_map.detach()
    if nhwc:
        weights = grads.mean(dim=(1, 2), keepdim=True)  # (1,1,1,768)
        cam = (weights * acts).sum(dim=-1)[0]  # (8,8)
    elif nhwc is False:
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1)[0]
    else:
        side = int(np.sqrt(acts.shape[1]))
        weights = grads.mean(dim=1, keepdim=True)
        cam = (weights * acts).sum(dim=-1)[0].view(side, side)

    cam = F.relu(cam).cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_up = cv2.resize(cam, (256, 256), interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0.0, 1.0)
    return cam_up, prob

# Quantify peripheral/border saliency ratio across a balanced sample of 120 slices (30 per source_group)
central_mask = np.zeros((256, 256), dtype=bool)
central_mask[64:192, 64:192] = True  # Central 50%x50% abdominal core (25% area)
periph_mask = ~central_mask         # Outer 75% area (spine/couch/FOV edges/lungs)

sample_idxs = []
for sg in [0, 1, 2, 3]:
    idxs = np.where(sg_all == sg)[0]
    step = max(len(idxs) // 30, 1)
    sample_idxs.extend(idxs[::step][:30].tolist())

raw_periph_share, hd_periph_share = [], []
for idx in sample_idxs:
    c_raw, _ = compute_swin_gradcam(raw_rgb256[idx], w_raw, b_raw)
    c_hd, _ = compute_swin_gradcam(harris_rgb256[idx], w_hd, b_hd)
    raw_periph_share.append(float(c_raw[periph_mask].sum() / (c_raw.sum() + 1e-8)))
    hd_periph_share.append(float(c_hd[periph_mask].sum() / (c_hd.sum() + 1e-8)))

# Select 4 informative representative slices for the 2x4 Grad-CAM figure:
# (1) Source 1 Normal (spine at top, thoracic), (2) Source 1 Tumor (spine at bottom),
# (3) Source 0 OOD Normal (bright FOV border — where Harris+Delaunay fails!),
# (4) Source 3 OOD Tumor (burned-in "Tumor" text annotation!)
idx_s1_n = int(np.where((sg_all == 1) & (y_all == 0))[0][20])
idx_s1_t = int(np.where((sg_all == 1) & (y_all == 1))[0][20])
idx_s0_n = int(np.where((sg_all == 0) & (y_all == 0))[0][15])
idx_s3_t = int(np.where((sg_all == 3) & (y_all == 1))[0][2])

vis_cases = [
    (idx_s1_n, "Source 1: Normal\n(In-Dist, Spine Top)"),
    (idx_s1_t, "Source 1: Tumor\n(In-Dist, Spine Bottom)"),
    (idx_s0_n, "Source 0: OOD Normal\n(Bright Circular FOV)"),
    (idx_s3_t, "Source 3: OOD Tumor\n(Burned-in 'Tumor' Text)"),
]

print("[3/3] Rendering fig_gradcam_and_channel_audit.png (300 DPI)...")
fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.1], hspace=0.35, wspace=0.18)

for col, (idx, label_txt) in enumerate(vis_cases):
    cam_r, pr_r = compute_swin_gradcam(raw_rgb256[idx], w_raw, b_raw)
    cam_h, pr_h = compute_swin_gradcam(harris_rgb256[idx], w_hd, b_hd)

    ax1 = fig.add_subplot(gs[0, col])
    ax1.imshow(raw_rgb256[idx])
    ax1.imshow(cam_r, cmap="jet", alpha=0.42, vmin=0, vmax=1)
    ax1.set_title(f"{label_txt}\nRaw CT | p(T)={pr_r:.3f}", fontsize=9.2, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[1, col])
    ax2.imshow(harris_rgb256[idx])
    ax2.imshow(cam_h, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax2.set_title(f"Harris+Delaunay | p(T)={pr_h:.3f}", fontsize=9.2, fontweight="bold")
    ax2.axis("off")

# Row 2 Left (cols 0-1): Selected Channel Distribution across 768 Swin-V2 Dimensions (8 bins of 96)
ax3 = fig.add_subplot(gs[2, 0:2])
bins_ch = np.linspace(0, 768, 9)
centers = (bins_ch[:-1] + bins_ch[1:]) / 2
hho_hist, _ = np.histogram(sorted(hho_seed42_idx), bins=bins_ch)
l1_hist, _ = np.histogram(sorted(l1_topk_idx), bins=bins_ch)
mi_hist, _ = np.histogram(sorted(mi_topk_idx), bins=bins_ch)
w = 24
ax3.bar(centers - w, hho_hist, width=w, label=f"HHO (k={k_sel}, KS p={ks_hho.pvalue:.2f})", color="#d62728", alpha=0.85)
ax3.bar(centers, l1_hist, width=w, label=f"L1-LogReg (k={k_sel}, KS p={ks_l1.pvalue:.2f})", color="#1f77b4", alpha=0.85)
ax3.bar(centers + w, mi_hist, width=w, label=f"Mutual Info (k={k_sel})", color="#2ca02c", alpha=0.85)
ax3.set_title("(i) Distribution of Selected Channels Across 768-D Swin-V2 Embedding", fontsize=10, fontweight="bold")
ax3.set_xlabel("Swin-V2 Embedding Channel Index (0–767)", fontsize=9)
ax3.set_ylabel("Selected Channel Count", fontsize=9)
ax3.legend(fontsize=8, frameon=True)
ax3.grid(alpha=0.25, ls="--", axis="y")

# Row 2 Right (cols 2-3): Confounder Correlation of Selected Channels (Mean Spearman |rho|)
ax4 = fig.add_subplot(gs[2, 2:4])
metrics_keys = ["mean_intensity", "bg_black_fraction", "outer_border_intensity", "vertical_orientation_asym", "diagnosis_label"]
m_labels = ["Mean\nIntensity", "Black BG\nFrac.", "Outer\nBorder", "Vertical\nOrient.", "Diagnosis\nLabel"]
x4 = np.arange(len(metrics_keys))
w4 = 0.25
v_all = [channel_audit["confounder_correlation_all_768"][f"mean_abs_rho_{k}"] for k in metrics_keys]
v_hho = [channel_audit["confounder_correlation_hho42"][f"mean_abs_rho_{k}"] for k in metrics_keys]
v_l1 = [channel_audit["confounder_correlation_l1_topk"][f"mean_abs_rho_{k}"] for k in metrics_keys]
ax4.bar(x4 - w4, v_all, w4, label="All 768 Channels", color="#7f7f7f", alpha=0.8)
ax4.bar(x4, v_hho, w4, label=f"HHO Selected (k={k_sel})", color="#d62728", alpha=0.85)
ax4.bar(x4 + w4, v_l1, w4, label=f"L1 Selected (k={k_sel})", color="#1f77b4", alpha=0.85)
ax4.set_xticks(x4); ax4.set_xticklabels(m_labels, fontsize=8.5)
ax4.set_ylim(0, 0.85)
ax4.set_title("(j) Channel Correlation with Non-Anatomical Confounders vs. Diagnosis", fontsize=10, fontweight="bold")
ax4.set_ylabel("Mean Spearman |ρ|", fontsize=9)
ax4.legend(fontsize=8, frameon=True)
ax4.grid(alpha=0.25, ls="--", axis="y")

fig_path = OUT_DIR / "fig_gradcam_and_channel_audit.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()

gradcam_summary = {
    "n_audited_slices": len(sample_idxs),
    "raw_ct_peripheral_saliency_mean": round(float(np.mean(raw_periph_share)), 4),
    "raw_ct_peripheral_saliency_sd": round(float(np.std(raw_periph_share, ddof=1)), 4),
    "harris_delaunay_peripheral_saliency_mean": round(float(np.mean(hd_periph_share)), 4),
    "harris_delaunay_peripheral_saliency_sd": round(float(np.std(hd_periph_share, ddof=1)), 4),
    "wilcoxon_periph_p": float(stats.wilcoxon(raw_periph_share, hd_periph_share).pvalue),
}

out = {
    "channel_audit_Q8": channel_audit,
    "gradcam_spatial_audit": gradcam_summary,
    "figure_path": str(fig_path),
}
json_path = OUT_DIR / "step5_interpretability_results.json"
json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\n=== STEP 5 SUMMARY ===")
print(json.dumps(out, indent=2))
