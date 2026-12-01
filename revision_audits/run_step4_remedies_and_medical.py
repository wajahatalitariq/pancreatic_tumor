# -*- coding: utf-8 -*-
"""
Step 4: Prescriptive Robustness Remedies, Medical-Domain Pretraining, Intensity Controls,
        Unsupervised CORAL Alignment, GIN Appearance Augmentation, and Orientation-Shortcut Audit
Answers:
- Overall Assessment (a): Principled robustness remedies (GIN-style DG, CORAL UDA, Z-score/Windowing)
- Overall Assessment (b) & Q7: Medical-domain pretraining (RadImageNet ResNet-50, Microsoft RAD-DINO)
- Q5: Intensity standardization vs. global PNG & CLAHE
- Forensic Shortcut Proof: Vertical-flip stress test & orientation-invariant training
"""
import json
import os
import random
import time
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
import torch.optim as optim
import torchvision.models as tv_models
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy import linalg
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

SEED = 42
def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[STEP 4] Device: {DEVICE}")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "CLEAN_DATASET"
CACHE_V2 = DATA_DIR / "cached_features_v2"
CACHE_S4 = DATA_DIR / "cached_features_step4"
OUT_DIR = DATA_DIR / "outputs"
CACHE_S4.mkdir(parents=True, exist_ok=True)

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

# Load precomputed images & cached Swin/ResNet50 features
harris_rgb256 = np.load(CACHE_V2 / "harris_mesh_rgb256.npy")  # (992, 256, 256, 3) uint8
swin_raw = np.load(CACHE_V2 / "swin_raw.npy")
swin_clahe = np.load(CACHE_V2 / "swin_clahe.npy")
swin_dim = np.load(CACHE_V2 / "swin_clahe_dim.npy")
swin_harris = np.load(CACHE_V2 / "swin_harris_mesh.npy")
res50_harris_in = np.load(CACHE_V2 / "res50_harris_mesh.npy")

# Build raw 256x256 RGB array + intensity-standardized variants
print("[1/6] Preparing raw, Z-score, P5-P95 soft-tissue, and flipped image arrays...")
raw_rgb256 = np.zeros((len(paths), 256, 256, 3), dtype=np.uint8)
zscore_rgb256 = np.zeros((len(paths), 256, 256, 3), dtype=np.uint8)
pwin_rgb256 = np.zeros((len(paths), 256, 256, 3), dtype=np.uint8)
vflip_rgb256 = np.zeros((len(paths), 256, 256, 3), dtype=np.uint8)
hflip_rgb256 = np.zeros((len(paths), 256, 256, 3), dtype=np.uint8)

for i, p in enumerate(paths):
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    g256 = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
    raw_rgb256[i] = cv2.cvtColor(g256, cv2.COLOR_GRAY2RGB)
    vflip_rgb256[i] = cv2.cvtColor(cv2.flip(g256, 0), cv2.COLOR_GRAY2RGB)
    hflip_rgb256[i] = cv2.cvtColor(cv2.flip(g256, 1), cv2.COLOR_GRAY2RGB)

    # Per-slice foreground Z-score standardization (zero-mean, unit-var on fg > 5, clipped [-3,3])
    gf = g256.astype(np.float32)
    fg = gf > 5.0
    if fg.sum() > 50:
        mu, sd = gf[fg].mean(), gf[fg].std() + 1e-6
    else:
        mu, sd = gf.mean(), gf.std() + 1e-6
    zn = np.clip((gf - mu) / sd, -3.0, 3.0)
    zn_u8 = np.clip((zn + 3.0) / 6.0 * 255.0, 0, 255).astype(np.uint8)
    zn_u8[~fg] = 0
    zscore_rgb256[i] = cv2.cvtColor(zn_u8, cv2.COLOR_GRAY2RGB)

    # Percentile [P5, P95] foreground soft-tissue windowing approximation
    if fg.sum() > 50:
        p5, p95 = np.percentile(gf[fg], [5, 95])
    else:
        p5, p95 = np.percentile(gf, [5, 95])
    pw = np.clip((gf - p5) / max(p95 - p5, 1.0), 0.0, 1.0)
    pw_u8 = (pw * 255.0).astype(np.uint8)
    pw_u8[~fg] = 0
    pwin_rgb256[i] = cv2.cvtColor(pw_u8, cv2.COLOR_GRAY2RGB)

# ------------------------------------------------------------------
# Helper: GIN-style Global Intensity Non-linear Augmentation (Ouyang et al. IEEE TMI 2022)
# ------------------------------------------------------------------
def apply_gin_batch(imgs_rgb256, seed_offset=0):
    """Applies random 2-layer 1x1 conv + LeakyReLU nonlinear intensity transform + blend per slice."""
    set_seed(SEED + seed_offset)
    out = np.zeros_like(imgs_rgb256)
    with torch.no_grad():
        for i in range(len(imgs_rgb256)):
            x = torch.from_numpy(imgs_rgb256[i, :, :, 0].astype(np.float32) / 255.0)[None, None, :, :].to(DEVICE)
            # Random 2-layer 1x1 conv network (GIN block)
            c1 = nn.Conv2d(1, 2, kernel_size=1, bias=True).to(DEVICE)
            c2 = nn.Conv2d(2, 1, kernel_size=1, bias=True).to(DEVICE)
            nn.init.normal_(c1.weight, 0.0, 1.0); nn.init.normal_(c1.bias, 0.0, 0.5)
            nn.init.normal_(c2.weight, 0.0, 1.0); nn.init.normal_(c2.bias, 0.0, 0.5)
            h = torch.nn.functional.leaky_relu(c1(x), 0.2)
            y = c2(h)
            # Energy-preserving Frobenius normalization + random alpha blend with original
            y_min, y_max = y.min(), y.max()
            y_norm = (y - y_min) / (y_max - y_min + 1e-6)
            alpha = float(np.random.uniform(0.35, 0.85))
            blended = alpha * y_norm + (1.0 - alpha) * x
            # Random gamma jitter
            gamma = float(np.random.uniform(0.7, 1.4))
            blended = torch.clamp(blended, 0.0, 1.0) ** gamma
            arr = (blended[0, 0].cpu().numpy() * 255.0).astype(np.uint8)
            out[i] = np.stack([arr, arr, arr], axis=-1)
    return out

# ------------------------------------------------------------------
# 2. Feature Extractors: Swin-V2, ImageNet ResNet-50 (Raw), RadImageNet ResNet-50, RAD-DINO
# ------------------------------------------------------------------
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def extract_timm_features(model, imgs_rgb, batch_size=64, resize_to=None, norm="imagenet"):
    model.eval()
    feats = []
    with torch.no_grad():
        for s in range(0, len(imgs_rgb), batch_size):
            batch = imgs_rgb[s:s + batch_size]
            if resize_to is not None and batch.shape[1] != resize_to:
                batch = np.stack([cv2.resize(im, (resize_to, resize_to), interpolation=cv2.INTER_AREA) for im in batch])
            t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(DEVICE) / 255.0
            if norm == "imagenet":
                t = (t - IMAGENET_MEAN) / IMAGENET_STD
            elif norm == "radimagenet_bgr":
                # RadImageNet PyTorch (Keras-converted) expects BGR or RGB [-1,1] or ImageNet; standard Lab-Rasool ResNet50.pt uses ImageNet or /255; we normalize standard ImageNet
                t = (t - IMAGENET_MEAN) / IMAGENET_STD
            f = model(t)
            if f.ndim > 2:
                f = f.flatten(1)
            feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)

print("[2/6] Extracting Swin-V2-Tiny features for Z-score, P5-P95, VFlip, HFlip, and 4x GIN views...")
swin_model = timm.create_model("swinv2_tiny_window8_256", pretrained=True, num_classes=0).to(DEVICE)
swin_zscore = extract_timm_features(swin_model, zscore_rgb256)
swin_pwin = extract_timm_features(swin_model, pwin_rgb256)
swin_vflip = extract_timm_features(swin_model, vflip_rgb256)
swin_hflip = extract_timm_features(swin_model, hflip_rgb256)

# 4x GIN-augmented views of Raw CT (for training-only DG!)
gin_views_raw = []
for v in range(4):
    gin_imgs = apply_gin_batch(raw_rgb256, seed_offset=100 + v * 17)
    gin_views_raw.append(extract_timm_features(swin_model, gin_imgs))
gin_views_raw = np.stack(gin_views_raw, axis=0)  # (4, 992, 768)

# Also 4x GIN-augmented views of Harris+Delaunay? Apply GIN to grayscale BEFORE Harris/on RGB?
# Actually apply GIN to Raw CT as prescriptive replacement, AND test GIN-style intensity jitter on Harris+Delaunay
gin_views_harris = []
for v in range(4):
    # Apply random affine brightness/contrast jitter on Harris+Delaunay RGB
    set_seed(SEED + 200 + v * 17)
    aug = np.zeros_like(harris_rgb256)
    for i in range(len(harris_rgb256)):
        alpha = np.random.uniform(0.65, 1.45)
        beta = np.random.uniform(-35, 35)
        aug[i] = np.clip(harris_rgb256[i].astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    gin_views_harris.append(extract_timm_features(swin_model, aug))
gin_views_harris = np.stack(gin_views_harris, axis=0)

del swin_model
torch.cuda.empty_cache()

# ImageNet ResNet-50 on Raw CT (for direct comparison with RadImageNet ResNet-50 on Raw CT!)
print("[3/6] Extracting ImageNet ResNet-50 & RadImageNet ResNet-50 features...")
res50_in = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
res50_in.fc = nn.Identity()
res50_in = res50_in.to(DEVICE)
res50_raw_in = extract_timm_features(res50_in, raw_rgb256, resize_to=224)
del res50_in
torch.cuda.empty_cache()

# Download & load RadImageNet ResNet-50 (Lab-Rasool/RadImageNet)
rad_ckpt_path = hf_hub_download(repo_id="Lab-Rasool/RadImageNet", filename="ResNet50.pt")
sd_raw = torch.load(rad_ckpt_path, map_location="cpu", weights_only=False)
if isinstance(sd_raw, dict) and "state_dict" in sd_raw:
    sd_raw = sd_raw["state_dict"]

res50_rad = tv_models.resnet50(weights=None)
res50_rad.fc = nn.Identity()

# Map Lab-Rasool RadImageNet keys cleanly to torchvision resnet50
model_keys = list(res50_rad.state_dict().keys())
ckpt_keys = list(sd_raw.keys())
print(f"  RadImageNet ckpt keys sample: {ckpt_keys[:5]} (total {len(ckpt_keys)})")
new_sd = {}
matched = 0
# Lab-Rasool RadImageNet ResNet50.pt uses Sequential naming: backbone.0..7 matching conv1, bn1, layer1..4
# Check direct match first, else sequential order match by exact tensor shape!
direct_hits = sum(1 for k in ckpt_keys if k.replace("module.", "").replace("backbone.", "") in res50_rad.state_dict())
if direct_hits > 100:
    for k, v in sd_raw.items():
        nk = k.replace("module.", "").replace("backbone.", "")
        if nk in res50_rad.state_dict() and res50_rad.state_dict()[nk].shape == v.shape:
            new_sd[nk] = v
            matched += 1
else:
    # Filter out num_batches_tracked if absent in ckpt
    m_items = [(k, v) for k, v in res50_rad.state_dict().items() if "num_batches_tracked" not in k]
    c_items = [(k, v) for k, v in sd_raw.items() if "num_batches_tracked" not in k and "fc" not in k and "classifier" not in k]
    if len(m_items) == len(c_items) and all(mv.shape == cv.shape for (_, mv), (_, cv) in zip(m_items, c_items)):
        for (mk, _), (_, cv) in zip(m_items, c_items):
            new_sd[mk] = cv
            matched += 1
    else:
        raise RuntimeError(f"RadImageNet key mismatch: model={len(m_items)} vs ckpt={len(c_items)}")

missing, unexpected = res50_rad.load_state_dict(new_sd, strict=False)
print(f"  RadImageNet ResNet-50 loaded: matched={matched}, missing_non_tracked={[k for k in missing if 'num_batches_tracked' not in k]}")
res50_rad = res50_rad.to(DEVICE)
rad_raw = extract_timm_features(res50_rad, raw_rgb256, resize_to=224, norm="radimagenet_bgr")
rad_zscore = extract_timm_features(res50_rad, zscore_rgb256, resize_to=224, norm="radimagenet_bgr")
rad_harris = extract_timm_features(res50_rad, harris_rgb256, resize_to=224, norm="radimagenet_bgr")
del res50_rad
torch.cuda.empty_cache()

# Download & extract Microsoft RAD-DINO (microsoft/rad-dino) radiology foundation model!
print("[4/6] Extracting Microsoft RAD-DINO (ViT-B/14 Radiology Foundation Model) features...")
rad_dino_proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
rad_dino_model = AutoModel.from_pretrained("microsoft/rad-dino").to(DEVICE)
rad_dino_model.eval()

def extract_hf_vision(model, proc, imgs_rgb, batch_size=32):
    feats = []
    with torch.no_grad():
        for s in range(0, len(imgs_rgb), batch_size):
            pil_list = [Image.fromarray(im) for im in imgs_rgb[s:s + batch_size]]
            inputs = proc(images=pil_list, return_tensors="pt").to(DEVICE)
            out = model(**inputs)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                f = out.pooler_output
            else:
                f = out.last_hidden_state[:, 0]
            feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)

raddino_raw = extract_hf_vision(rad_dino_model, rad_dino_proc, raw_rgb256)
raddino_zscore = extract_hf_vision(rad_dino_model, rad_dino_proc, zscore_rgb256)
raddino_harris = extract_hf_vision(rad_dino_model, rad_dino_proc, harris_rgb256)
del rad_dino_model
torch.cuda.empty_cache()

# Save all newly extracted embeddings for full reproducibility
np.save(CACHE_S4 / "swin_zscore.npy", swin_zscore)
np.save(CACHE_S4 / "swin_pwin.npy", swin_pwin)
np.save(CACHE_S4 / "swin_vflip.npy", swin_vflip)
np.save(CACHE_S4 / "swin_hflip.npy", swin_hflip)
np.save(CACHE_S4 / "swin_gin_views_raw.npy", gin_views_raw)
np.save(CACHE_S4 / "res50_raw_imagenet.npy", res50_raw_in)
np.save(CACHE_S4 / "radimagenet_res50_raw.npy", rad_raw)
np.save(CACHE_S4 / "radimagenet_res50_zscore.npy", rad_zscore)
np.save(CACHE_S4 / "radimagenet_res50_harris.npy", rad_harris)
np.save(CACHE_S4 / "raddino_raw.npy", raddino_raw)
np.save(CACHE_S4 / "raddino_zscore.npy", raddino_zscore)
np.save(CACHE_S4 / "raddino_harris.npy", raddino_harris)

# ------------------------------------------------------------------
# 5. Evaluation Helpers (MLP, LogReg, CORAL UDA, ECE/Brier)
# ------------------------------------------------------------------
class MLPHead(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def compute_ece(y_true, y_prob, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)

def eval_probs(y_true, y_prob):
    yp = (y_prob >= 0.5).astype(int)
    return {
        "acc": round(float(accuracy_score(y_true, yp)) * 100, 2),
        "bal_acc": round(float(balanced_accuracy_score(y_true, yp)) * 100, 2),
        "sens": round(float(recall_score(y_true, yp, pos_label=1)) * 100, 2),
        "spec": round(float(recall_score(y_true, yp, pos_label=0)) * 100, 2),
        "auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "ap": round(float(average_precision_score(y_true, y_prob)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, yp)), 4),
        "ece": round(compute_ece(y_true, y_prob, 15), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }

def fit_eval_mlp(X_tr, y_tr, X_te, y_te, seed=42, epochs=120):
    set_seed(seed)
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr).astype(np.float32)
    X_te_s = sc.transform(X_te).astype(np.float32)
    model = MLPHead(X_tr_s.shape[1]).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], dtype=torch.float32, device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.float32)))
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            if len(xb) < 2:
                continue
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        probs = expit(model(torch.from_numpy(X_te_s).to(DEVICE)).cpu().numpy())
    return eval_probs(y_te, probs)

def fit_eval_logreg(X_tr, y_tr, X_te, y_te, C=1.0):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
    clf.fit(sc.transform(X_tr), y_tr)
    probs = clf.predict_proba(sc.transform(X_te))[:, 1]
    return eval_probs(y_te, probs)

def coral_align_unsupervised(X_src, X_tgt, reg=1.0):
    """
    Unsupervised Correlation Alignment (CORAL, Sun et al. AAAI 2016):
    Uses ONLY unlabeled target feature statistics (zero target labels!).
    Aligns source mean & covariance to target distribution, or equivalently
    aligns target to source distribution for classifier transfer.
    """
    mu_s = X_src.mean(axis=0, keepdims=True)
    mu_t = X_tgt.mean(axis=0, keepdims=True)
    Xs_c = X_src - mu_s
    Xt_c = X_tgt - mu_t
    d = X_src.shape[1]
    cov_s = np.cov(Xs_c, rowvar=False) + reg * np.eye(d)
    cov_t = np.cov(Xt_c, rowvar=False) + reg * np.eye(d)
    # Transform unlabeled target into source covariance geometry: Xt_aligned = Xt_c @ C_t^{-1/2} @ C_s^{1/2} + mu_s
    inv_sqrt_t = linalg.fractional_matrix_power(cov_t, -0.5).real
    sqrt_s = linalg.fractional_matrix_power(cov_s, 0.5).real
    Xt_aligned = (Xt_c @ inv_sqrt_t @ sqrt_s) + mu_s
    return X_src, Xt_aligned.astype(np.float32)

print("[5/6] Running all Step 4 evaluations across Regimes A, B, and C...")

# A. Medical Pretraining vs ImageNet Comparison across Regimes A, B, C
backbone_suite = {
    "ImageNet Swin-V2 (Raw CT)": swin_raw,
    "ImageNet Swin-V2 (Harris+Del)": swin_harris,
    "ImageNet ResNet-50 (Raw CT)": res50_raw_in,
    "ImageNet ResNet-50 (Harris+Del)": res50_harris_in,
    "RadImageNet ResNet-50 (Raw CT)": rad_raw,
    "RadImageNet ResNet-50 (Z-Score)": rad_zscore,
    "RadImageNet ResNet-50 (Harris+Del)": rad_harris,
    "RAD-DINO ViT-B/14 (Raw CT)": raddino_raw,
    "RAD-DINO ViT-B/14 (Z-Score)": raddino_zscore,
    "RAD-DINO ViT-B/14 (Harris+Del)": raddino_harris,
}

medical_results = {}
for name, X in backbone_suite.items():
    medical_results[name] = {}
    for rname, tr_i, te_i in [("Regime_A", tr_A, te_A), ("Regime_B", tr_B, te_B), ("Regime_C", tr_C, te_C)]:
        medical_results[name][rname + "_MLP"] = fit_eval_mlp(X[tr_i], y_all[tr_i], X[te_i], y_all[te_i])
        medical_results[name][rname + "_LogReg"] = fit_eval_logreg(X[tr_i], y_all[tr_i], X[te_i], y_all[te_i])

# B. Intensity Standardization Controls (Q5) on Swin-V2 across Regimes A, B, C
intensity_suite = {
    "Raw PNG CT (Global)": swin_raw,
    "Per-Slice Foreground Z-Score": swin_zscore,
    "Percentile [P5,P95] Soft-Tissue": swin_pwin,
    "CLAHE Only": swin_clahe,
    "0.4x Dimmed CLAHE": swin_dim,
    "Harris+Delaunay Overlay": swin_harris,
}
intensity_results = {}
for name, X in intensity_suite.items():
    intensity_results[name] = {
        "Regime_A_MLP": fit_eval_mlp(X[tr_A], y_all[tr_A], X[te_A], y_all[te_A]),
        "Regime_B_MLP": fit_eval_mlp(X[tr_B], y_all[tr_B], X[te_B], y_all[te_B]),
        "Regime_C_MLP": fit_eval_mlp(X[tr_C], y_all[tr_C], X[te_C], y_all[te_C]),
        "Regime_C_LogReg": fit_eval_logreg(X[tr_C], y_all[tr_C], X[te_C], y_all[te_C]),
    }

# C. Prescriptive DG (GIN-style Appearance Intervention) & Unsupervised CORAL UDA on Regime C
remedy_results = {}

# GIN-style DG on Raw CT (train = original + 4 GIN views of Source 1, test = clean Regime C)
X_tr_gin_raw = np.concatenate([swin_raw[tr_C]] + [gin_views_raw[v, tr_C] for v in range(4)], axis=0)
y_tr_gin = np.tile(y_all[tr_C], 5)
remedy_results["GIN-DG + Swin-V2 (Raw CT) + MLP"] = fit_eval_mlp(X_tr_gin_raw, y_tr_gin, swin_raw[te_C], y_all[te_C])
remedy_results["GIN-DG + Swin-V2 (Raw CT) + LogReg"] = fit_eval_logreg(X_tr_gin_raw, y_tr_gin, swin_raw[te_C], y_all[te_C])

# Intensity-Jitter DG on Harris+Delaunay
X_tr_gin_h = np.concatenate([swin_harris[tr_C]] + [gin_views_harris[v, tr_C] for v in range(4)], axis=0)
remedy_results["Contrast-DG + Swin-V2 (Harris+Del) + MLP"] = fit_eval_mlp(X_tr_gin_h, y_tr_gin, swin_harris[te_C], y_all[te_C])
remedy_results["Contrast-DG + Swin-V2 (Harris+Del) + LogReg"] = fit_eval_logreg(X_tr_gin_h, y_tr_gin, swin_harris[te_C], y_all[te_C])

# Unsupervised CORAL UDA (zero target labels!) on Harris+Delaunay, 0.4x CLAHE, Raw CT, and RAD-DINO
for cname, Xmat in [
    ("CORAL UDA + Swin-V2 (Harris+Del)", swin_harris),
    ("CORAL UDA + Swin-V2 (0.4x CLAHE)", swin_dim),
    ("CORAL UDA + Swin-V2 (Raw CT)", swin_raw),
    ("CORAL UDA + RAD-DINO (Harris+Del)", raddino_harris),
    ("CORAL UDA + RadImageNet (Harris+Del)", rad_harris),
]:
    Xs_al, Xt_al = coral_align_unsupervised(Xmat[tr_C], Xmat[te_C], reg=1.0)
    remedy_results[cname + " + MLP"] = fit_eval_mlp(Xs_al, y_all[tr_C], Xt_al, y_all[te_C])
    remedy_results[cname + " + LogReg"] = fit_eval_logreg(Xs_al, y_all[tr_C], Xt_al, y_all[te_C])

# D. Forensic Orientation-Shortcut Stress Test (180-deg V-Flip) & Flip-Invariant Training
orientation_results = {}
for rname, tr_i, te_i in [("Regime_B", tr_B, te_B), ("Regime_C", tr_C, te_C)]:
    # Standard training (no flip aug) evaluated on standard test vs V-flipped test
    res_std_on_std = fit_eval_mlp(swin_raw[tr_i], y_all[tr_i], swin_raw[te_i], y_all[te_i])
    res_std_on_vflip = fit_eval_mlp(swin_raw[tr_i], y_all[tr_i], swin_vflip[te_i], y_all[te_i])

    # Flip-invariant training (orig + V-flip + H-flip on train) evaluated on standard test vs V-flipped test
    X_tr_aug = np.concatenate([swin_raw[tr_i], swin_vflip[tr_i], swin_hflip[tr_i]], axis=0)
    y_tr_aug = np.tile(y_all[tr_i], 3)
    res_inv_on_std = fit_eval_mlp(X_tr_aug, y_tr_aug, swin_raw[te_i], y_all[te_i])
    res_inv_on_vflip = fit_eval_mlp(X_tr_aug, y_tr_aug, swin_vflip[te_i], y_all[te_i])

    # Also test RAD-DINO orientation sensitivity? Quick LogReg check on Swin-V2 too
    orientation_results[rname] = {
        "StdTrain_on_StdTest": res_std_on_std,
        "StdTrain_on_VFlipTest": res_std_on_vflip,
        "FlipInvTrain_on_StdTest": res_inv_on_std,
        "FlipInvTrain_on_VFlipTest": res_inv_on_vflip,
    }

# ------------------------------------------------------------------
# 6. Publication 3-Panel Figure (300 DPI): Medical Backbones, Remedies, & Orientation Audit
# ------------------------------------------------------------------
print("[6/6] Rendering fig_robustness_remedies.png (300 DPI)...")
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
plt.rcParams["font.family"] = "sans-serif"

# Panel (a): Medical vs ImageNet Backbones on Regime C OOD (Raw CT vs Harris+Del, MLP)
ax = axes[0]
bb_labels = ["ImageNet\nSwin-V2", "ImageNet\nResNet-50", "RadImageNet\nResNet-50", "RAD-DINO\nViT-B/14"]
raw_accs = [
    medical_results["ImageNet Swin-V2 (Raw CT)"]["Regime_C_MLP"]["bal_acc"],
    medical_results["ImageNet ResNet-50 (Raw CT)"]["Regime_C_MLP"]["bal_acc"],
    medical_results["RadImageNet ResNet-50 (Raw CT)"]["Regime_C_MLP"]["bal_acc"],
    medical_results["RAD-DINO ViT-B/14 (Raw CT)"]["Regime_C_MLP"]["bal_acc"],
]
hd_accs = [
    medical_results["ImageNet Swin-V2 (Harris+Del)"]["Regime_C_MLP"]["bal_acc"],
    medical_results["ImageNet ResNet-50 (Harris+Del)"]["Regime_C_MLP"]["bal_acc"],
    medical_results["RadImageNet ResNet-50 (Harris+Del)"]["Regime_C_MLP"]["bal_acc"],
    medical_results["RAD-DINO ViT-B/14 (Harris+Del)"]["Regime_C_MLP"]["bal_acc"],
]
x = np.arange(len(bb_labels))
w = 0.35
b1 = ax.bar(x - w/2, raw_accs, w, label="Raw CT", color="#1f77b4", edgecolor="black", lw=0.6)
b2 = ax.bar(x + w/2, hd_accs, w, label="Harris+Delaunay", color="#d62728", edgecolor="black", lw=0.6)
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(bb_labels, fontsize=8.5)
ax.set_ylim(0, 112); ax.set_ylabel("OOD Balanced Accuracy (%)", fontsize=9.5)
ax.set_title("(a) Medical vs. ImageNet Backbones (Regime C)", fontsize=10, fontweight="bold")
ax.legend(fontsize=8.5, loc="lower right", frameon=True)
ax.grid(alpha=0.25, ls="--", axis="y")

# Panel (b): Prescriptive Remedies on Regime C OOD (Accuracy, Bal Acc, and 100*(1-ECE))
ax = axes[1]
rem_items = [
    ("Harris+Del\n(Unadapted)", intensity_results["Harris+Delaunay Overlay"]["Regime_C_MLP"]),
    ("Harris+Del\n+ CORAL UDA", remedy_results["CORAL UDA + Swin-V2 (Harris+Del) + MLP"]),
    ("Raw CT\n(Z-Score)", intensity_results["Per-Slice Foreground Z-Score"]["Regime_C_MLP"]),
    ("Raw CT\n+ GIN DG", remedy_results["GIN-DG + Swin-V2 (Raw CT) + MLP"]),
    ("Raw CT\n+ CORAL", remedy_results["CORAL UDA + Swin-V2 (Raw CT) + MLP"]),
]
r_labels = [k for k, _ in rem_items]
r_acc = [v["acc"] for _, v in rem_items]
r_bal = [v["bal_acc"] for _, v in rem_items]
r_ece = [v["ece"] * 100.0 for _, v in rem_items]
x2 = np.arange(len(r_labels))
w2 = 0.26
p1 = ax.bar(x2 - w2, r_acc, w2, label="Accuracy (%)", color="#2b5c8f", edgecolor="black", lw=0.5)
p2 = ax.bar(x2, r_bal, w2, label="Bal. Acc (%)", color="#2ca02c", edgecolor="black", lw=0.5)
p3 = ax.bar(x2 + w2, r_ece, w2, label="ECE × 100 (↓ better)", color="#ff7f0e", edgecolor="black", lw=0.5)
for bar in list(p1) + list(p2) + list(p3):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
ax.set_xticks(x2); ax.set_xticklabels(r_labels, fontsize=8)
ax.set_ylim(0, 114); ax.set_ylabel("Score (%) / ECE × 100", fontsize=9.5)
ax.set_title("(b) Prescriptive OOD Robustness Remedies (Regime C)", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.8, loc="upper right", frameon=True)
ax.grid(alpha=0.25, ls="--", axis="y")

# Panel (c): Forensic Orientation-Shortcut Audit (180-deg Vertical Flip Test)
ax = axes[2]
ori_labels = ["Regime B\nStd Train", "Regime B\nFlip-Inv Train", "Regime C\nStd Train", "Regime C\nFlip-Inv Train"]
std_t = [
    orientation_results["Regime_B"]["StdTrain_on_StdTest"]["bal_acc"],
    orientation_results["Regime_B"]["FlipInvTrain_on_StdTest"]["bal_acc"],
    orientation_results["Regime_C"]["StdTrain_on_StdTest"]["bal_acc"],
    orientation_results["Regime_C"]["FlipInvTrain_on_StdTest"]["bal_acc"],
]
vfl_t = [
    orientation_results["Regime_B"]["StdTrain_on_VFlipTest"]["bal_acc"],
    orientation_results["Regime_B"]["FlipInvTrain_on_VFlipTest"]["bal_acc"],
    orientation_results["Regime_C"]["StdTrain_on_VFlipTest"]["bal_acc"],
    orientation_results["Regime_C"]["FlipInvTrain_on_VFlipTest"]["bal_acc"],
]
x3 = np.arange(len(ori_labels))
w3 = 0.35
q1 = ax.bar(x3 - w3/2, std_t, w3, label="Original Test Orientation", color="#1f77b4", edgecolor="black", lw=0.6)
q2 = ax.bar(x3 + w3/2, vfl_t, w3, label="180° V-Flipped Test", color="#9467bd", edgecolor="black", lw=0.6)
for bar in list(q1) + list(q2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.axhline(50.0, color="red", ls="--", lw=1.0, alpha=0.7, label="Chance (50%)")
ax.set_xticks(x3); ax.set_xticklabels(ori_labels, fontsize=8.3)
ax.set_ylim(0, 114); ax.set_ylabel("Balanced Accuracy (%)", fontsize=9.5)
ax.set_title("(c) Orientation-Shortcut Audit (Spine/Couch Flip)", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.8, loc="lower left", frameon=True)
ax.grid(alpha=0.25, ls="--", axis="y")

plt.tight_layout(pad=1.2)
fig_path = OUT_DIR / "fig_robustness_remedies.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()

out = {
    "medical_vs_imagenet_backbones": medical_results,
    "intensity_standardization_controls": intensity_results,
    "prescriptive_remedies_regime_C": remedy_results,
    "orientation_shortcut_audit": orientation_results,
    "figure_path": str(fig_path),
}
json_path = OUT_DIR / "step4_remedies_medical_results.json"
json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

print("\n=== STEP 4 SUMMARY: MEDICAL vs IMAGENET (REGIME C MLP / LogReg) ===")
for k, v in medical_results.items():
    m = v["Regime_C_MLP"]
    l = v["Regime_C_LogReg"]
    print(f"{k:36s} | MLP: Acc={m['acc']:5.1f} Bal={m['bal_acc']:5.1f} AUC={m['auc']:.3f} ECE={m['ece']:.3f} | LR: Acc={l['acc']:5.1f} Bal={l['bal_acc']:5.1f} AUC={l['auc']:.3f}")

print("\n=== STEP 4 SUMMARY: INTENSITY CONTROLS (REGIME C MLP) ===")
for k, v in intensity_results.items():
    m = v["Regime_C_MLP"]
    print(f"{k:34s} | Acc={m['acc']:5.1f} Bal={m['bal_acc']:5.1f} AUC={m['auc']:.3f} ECE={m['ece']:.3f} BS={m['brier']:.3f}")

print("\n=== STEP 4 SUMMARY: PRESCRIPTIVE REMEDIES (REGIME C) ===")
for k, v in remedy_results.items():
    print(f"{k:44s} | Acc={v['acc']:5.1f} Bal={v['bal_acc']:5.1f} AUC={v['auc']:.3f} ECE={v['ece']:.3f} BS={v['brier']:.3f}")

print("\n=== STEP 4 SUMMARY: ORIENTATION SHORTCUT AUDIT ===")
for r, d in orientation_results.items():
    print(r, {k: (v["acc"], v["bal_acc"], v["auc"]) for k, v in d.items()})
