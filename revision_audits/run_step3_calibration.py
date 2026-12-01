# -*- coding: utf-8 -*-
"""
Step 3: Rigorous Calibration & OOD Threshold-Sweep Analysis (Reviewer Q4 & Weaknesses)
- Computes ECE (15-bin), Brier score, mean predicted probabilities, and positive rates
  across Regime A, Regime B, and Regime C for all Stage-1 arms and classifiers.
- Evaluates leak-free post-hoc calibration fitted strictly on an internal 15% validation
  split of Source 1 (Temperature Scaling & Platt Scaling) — zero OOD test leakage.
- Performs diagnostic OOD threshold-sweep analysis (explicitly labeled as oracle upper
  bound) to decouple ranking quality (ROC-AUC) from threshold/probability-shift collapse.
- Generates 300 DPI publication figure: fig_ood_calibration_threshold.png
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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

# Load exact cached features from run_evaluation_pipeline.py
feats = {
    "Raw CT (768-D)": np.load(CACHE_V2 / "swin_raw.npy"),
    "CLAHE Only (768-D)": np.load(CACHE_V2 / "swin_clahe.npy"),
    "0.4x CLAHE (768-D)": np.load(CACHE_V2 / "swin_clahe_dim.npy"),
    "Random Mesh (768-D)": np.load(CACHE_V2 / "swin_rand_mesh.npy"),
    "Harris+Delaunay (768-D)": np.load(CACHE_V2 / "swin_harris_mesh.npy"),
}

# Exact MLP architecture from manuscript Table 2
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

def train_mlp_logits(X_tr, y_tr, X_eval, seed=42, epochs=120, batch_size=32, lr=1e-3, wd=1e-4):
    set_seed(seed)
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr).astype(np.float32)
    X_ev_s = sc.transform(X_eval).astype(np.float32)

    model = MLPHead(X_tr_s.shape[1]).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], dtype=torch.float32, device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.float32)))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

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
        logits = model(torch.from_numpy(X_ev_s).to(DEVICE)).cpu().numpy()
    return logits

def run_binary_hho_mask(X_train, y_train, num_agents=20, max_iter=25, alpha=0.99, beta=0.01, seed=42):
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
            return 1.0, 0.0, n_sel
        accs = []
        for ti, vi in splits:
            clf = LogisticRegression(C=1.0, max_iter=100, solver="liblinear", random_state=seed)
            clf.fit(Xs[ti][:, mask], y_train[ti])
            accs.append(clf.score(Xs[vi][:, mask], y_train[vi]))
        mean_acc = float(np.mean(accs))
        return alpha * (1.0 - mean_acc) + beta * (n_sel / n_feat), mean_acc, n_sel

    pos = rng.uniform(-0.5, 0.8, size=(num_agents, n_feat))
    fits = np.array([eval_mask(p)[0] for p in pos])
    best_idx = int(np.argmin(fits))
    rabbit = pos[best_idx].copy()
    rabbit_fit = float(fits[best_idx])

    for t in range(max_iter):
        E1 = 2.0 * (1.0 - t / max_iter)
        for i in range(num_agents):
            E0 = 2.0 * rng.random() - 1.0
            E = E1 * E0
            if abs(E) >= 1.0:
                q = rng.random()
                if q >= 0.5:
                    rand_h = pos[rng.integers(0, num_agents)]
                    pos[i] = rand_h - rng.random() * np.abs(rand_h - 2.0 * rng.random() * pos[i])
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
            fv, _, _ = eval_mask(pos[i])
            if fv < rabbit_fit:
                rabbit_fit = fv
                rabbit = pos[i].copy()

    mask = (1.0 / (1.0 + np.exp(-np.clip(rabbit, -10, 10)))) > 0.5
    return mask

def compute_ece(y_true, y_prob, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            m = (y_prob >= lo) & (y_prob <= hi)
        else:
            m = (y_prob >= lo) & (y_prob < hi)
        if m.sum() > 0:
            acc_b = y_true[m].mean()
            conf_b = y_prob[m].mean()
            ece += (m.sum() / n) * abs(acc_b - conf_b)
    return float(ece)

def metrics_at_threshold(y_true, y_prob, tau=0.5):
    yp = (y_prob >= tau).astype(int)
    return {
        "tau": round(float(tau), 4),
        "acc": round(float(accuracy_score(y_true, yp)) * 100, 2),
        "bal_acc": round(float(balanced_accuracy_score(y_true, yp)) * 100, 2),
        "sens": round(float(recall_score(y_true, yp, pos_label=1)) * 100, 2),
        "spec": round(float(recall_score(y_true, yp, pos_label=0)) * 100, 2),
        "mcc": round(float(matthews_corrcoef(y_true, yp)), 4),
        "auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "ap": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece_15": round(compute_ece(y_true, y_prob, 15), 4),
        "mean_p_norm": round(float(y_prob[y_true == 0].mean()), 4),
        "mean_p_tum": round(float(y_prob[y_true == 1].mean()), 4),
        "pos_pred_rate": round(float(yp.mean()) * 100, 2),
    }

def fit_temperature_scaling(val_logits, val_y):
    def nll(log_t):
        T = np.exp(log_t[0])
        p = np.clip(expit(val_logits / T), 1e-7, 1.0 - 1e-7)
        return -np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p))
    res = minimize(nll, x0=[0.0], method="BFGS")
    return float(np.exp(res.x[0]))

def fit_platt_scaling(val_logits, val_y):
    clf = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000)
    clf.fit(val_logits.reshape(-1, 1), val_y)
    return clf

def optimal_youden_threshold(y_true, y_prob):
    fpr, tpr, thrs = roc_curve(y_true, y_prob)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(np.clip(thrs[idx], 1e-6, 1.0 - 1e-6))

# Run Regime C calibration & threshold sweep (plus Regime A & B ECE/Brier baseline)
# Internal 85%/15% contiguous split of Source 1 for leak-free post-hoc calibration
sub_tr_C, sub_val_C = get_contiguous_split(tr_C, y_all, 0.85)
print(f"Regime C internal calibration split: sub_tr={len(sub_tr_C)}, sub_val={len(sub_val_C)}, OOD test={len(te_C)}")

# Compute HHO mask on Source 1 sub_tr_C (leak-free) and full tr_C
mask_hho_C_full = run_binary_hho_mask(feats["Harris+Delaunay (768-D)"][tr_C], y_all[tr_C], seed=42)
mask_hho_C_sub = run_binary_hho_mask(feats["Harris+Delaunay (768-D)"][sub_tr_C], y_all[sub_tr_C], seed=42)
print(f"HHO selected features (Regime C full/sub): {int(mask_hho_C_full.sum())} / {int(mask_hho_C_sub.sum())}")

models_C = [
    ("Raw CT (768-D) + MLP", feats["Raw CT (768-D)"], None, "mlp"),
    ("Raw CT (768-D) + LogReg", feats["Raw CT (768-D)"], None, "logreg"),
    ("CLAHE Only (768-D) + MLP", feats["CLAHE Only (768-D)"], None, "mlp"),
    ("0.4x CLAHE (768-D) + MLP", feats["0.4x CLAHE (768-D)"], None, "mlp"),
    ("Random Mesh (768-D) + MLP", feats["Random Mesh (768-D)"], None, "mlp"),
    ("Harris+Delaunay (768-D) + MLP", feats["Harris+Delaunay (768-D)"], None, "mlp"),
    ("Harris+HHO (Pruned) + MLP", feats["Harris+Delaunay (768-D)"], (mask_hho_C_full, mask_hho_C_sub), "mlp"),
    ("Harris+Delaunay (768-D) + LogReg", feats["Harris+Delaunay (768-D)"], None, "logreg"),
]

results_C = {}
stored_probs_C = {}

for name, X_all, mask_pair, kind in models_C:
    if mask_pair is not None:
        m_full, m_sub = mask_pair
        X_tr_full, X_te_full = X_all[tr_C][:, m_full], X_all[te_C][:, m_full]
        X_tr_sub, X_val_sub, X_te_sub = X_all[sub_tr_C][:, m_sub], X_all[sub_val_C][:, m_sub], X_all[te_C][:, m_sub]
    else:
        X_tr_full, X_te_full = X_all[tr_C], X_all[te_C]
        X_tr_sub, X_val_sub, X_te_sub = X_all[sub_tr_C], X_all[sub_val_C], X_all[te_C]

    if kind == "mlp":
        logits_ood_full = train_mlp_logits(X_tr_full, y_all[tr_C], X_te_full, seed=42)
        logits_val_sub = train_mlp_logits(X_tr_sub, y_all[sub_tr_C], X_val_sub, seed=42)
        logits_ood_sub = train_mlp_logits(X_tr_sub, y_all[sub_tr_C], X_te_sub, seed=42)
    else:
        sc1 = StandardScaler().fit(X_tr_full)
        clf1 = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc1.transform(X_tr_full), y_all[tr_C])
        logits_ood_full = clf1.decision_function(sc1.transform(X_te_full))

        sc2 = StandardScaler().fit(X_tr_sub)
        clf2 = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc2.transform(X_tr_sub), y_all[sub_tr_C])
        logits_val_sub = clf2.decision_function(sc2.transform(X_val_sub))
        logits_ood_sub = clf2.decision_function(sc2.transform(X_te_sub))

    probs_ood = expit(logits_ood_full)
    probs_val = expit(logits_val_sub)

    # 1. Default uncalibrated tau=0.50
    res_raw = metrics_at_threshold(y_all[te_C], probs_ood, 0.50)

    # 2. Leak-free Temperature Scaling fitted strictly on Source-1 internal val
    T_opt = fit_temperature_scaling(logits_val_sub, y_all[sub_val_C])
    probs_temp = expit(logits_ood_sub / T_opt)
    res_temp = metrics_at_threshold(y_all[te_C], probs_temp, 0.50)
    res_temp["T_opt"] = round(T_opt, 4)

    # 3. Leak-free Platt Scaling fitted strictly on Source-1 internal val
    platt = fit_platt_scaling(logits_val_sub, y_all[sub_val_C])
    probs_platt = platt.predict_proba(logits_ood_sub.reshape(-1, 1))[:, 1]
    res_platt = metrics_at_threshold(y_all[te_C], probs_platt, 0.50)

    # 4. Source-1 internal validation Youden threshold (leak-free)
    tau_src1 = optimal_youden_threshold(y_all[sub_val_C], probs_val)
    res_src1_tau = metrics_at_threshold(y_all[te_C], expit(logits_ood_sub), tau_src1)

    # 5. Diagnostic OOD Oracle Threshold (upper bound — explicitly marked oracle)
    tau_oracle = optimal_youden_threshold(y_all[te_C], probs_ood)
    res_oracle = metrics_at_threshold(y_all[te_C], probs_ood, tau_oracle)

    results_C[name] = {
        "uncalibrated_050": res_raw,
        "temp_scaled_src1_val": res_temp,
        "platt_scaled_src1_val": res_platt,
        "src1_val_threshold": res_src1_tau,
        "ood_oracle_youden_upper_bound": res_oracle,
    }
    stored_probs_C[name] = probs_ood

# Also compute Regime A and Regime B ECE & Brier for Raw CT and Harris+Delaunay/HHO
results_AB = {}
for reg_name, tr_i, te_i in [("Regime_A", tr_A, te_A), ("Regime_B", tr_B, te_B)]:
    results_AB[reg_name] = {}
    for arm in ["Raw CT (768-D)", "Harris+Delaunay (768-D)"]:
        lg = train_mlp_logits(feats[arm][tr_i], y_all[tr_i], feats[arm][te_i], seed=42)
        results_AB[reg_name][arm + " + MLP"] = metrics_at_threshold(y_all[te_i], expit(lg), 0.50)
    m_hho = run_binary_hho_mask(feats["Harris+Delaunay (768-D)"][tr_i], y_all[tr_i], seed=42)
    lg_h = train_mlp_logits(feats["Harris+Delaunay (768-D)"][tr_i][:, m_hho], y_all[tr_i], feats["Harris+Delaunay (768-D)"][te_i][:, m_hho], seed=42)
    results_AB[reg_name]["Harris+HHO (Pruned) + MLP"] = metrics_at_threshold(y_all[te_i], expit(lg_h), 0.50)

# ------------------------------------------------------------------
# 3-Panel Publication Figure (300 DPI): Calibration & Threshold Sweep
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)
plt.rcParams["font.family"] = "sans-serif"

plot_models = [
    ("Raw CT (768-D) + MLP", "#1f77b4", "-"),
    ("CLAHE Only (768-D) + MLP", "#2ca02c", "--"),
    ("Harris+Delaunay (768-D) + MLP", "#d62728", "-."),
    ("Harris+HHO (Pruned) + MLP", "#9467bd", ":"),
]

# Panel (a): Reliability Diagram (10 bins) on Regime C OOD
ax = axes[0]
ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
bins = np.linspace(0, 1, 11)
for mname, col, ls in plot_models:
    p = stored_probs_C[mname]
    ece_v = results_C[mname]["uncalibrated_050"]["ece_15"]
    brier_v = results_C[mname]["uncalibrated_050"]["brier"]
    xs, ys = [], []
    for b in range(10):
        lo, hi = bins[b], bins[b + 1]
        m = (p >= lo) & (p <= hi if b == 9 else p < hi)
        if m.sum() >= 3:
            xs.append(p[m].mean())
            ys.append(y_all[te_C][m].mean())
    short = mname.replace(" (768-D) + MLP", "").replace(" (Pruned) + MLP", "")
    ax.plot(xs, ys, marker="o", ms=4.5, lw=1.8, color=col, ls=ls, label=f"{short} (ECE={ece_v:.2f}, BS={brier_v:.2f})")
ax.set_title("(a) OOD Reliability Diagram (Regime C)", fontsize=10.5, fontweight="bold")
ax.set_xlabel("Mean Predicted Probability", fontsize=9.5)
ax.set_ylabel("Empirical Tumor Fraction", fontsize=9.5)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=7.8, loc="upper left", frameon=True)
ax.grid(alpha=0.25, ls="--")

# Panel (b): OOD Predicted Probability Separation for Harris+Delaunay vs Raw CT
ax = axes[1]
p_hd = stored_probs_C["Harris+Delaunay (768-D) + MLP"]
p_raw = stored_probs_C["Raw CT (768-D) + MLP"]
y_ood = y_all[te_C]
data_box = [
    p_raw[y_ood == 0], p_raw[y_ood == 1],
    p_hd[y_ood == 0], p_hd[y_ood == 1],
]
bp = ax.boxplot(
    data_box,
    tick_labels=["Raw\nNormal", "Raw\nTumor", "Harris+Del\nNormal", "Harris+Del\nTumor"],
    patch_artist=True,
    widths=0.55,
)
bcols = ["#6baed6", "#08519c", "#fc9272", "#a50f15"]
for patch, c in zip(bp["boxes"], bcols):
    patch.set_facecolor(c); patch.set_alpha(0.75)
ax.axhline(0.50, color="black", ls="--", lw=1.2, label="Default τ = 0.50")
tau_or_hd = results_C["Harris+Delaunay (768-D) + MLP"]["ood_oracle_youden_upper_bound"]["tau"]
ax.axhline(tau_or_hd, color="#d62728", ls=":", lw=1.4, label=f"Harris Oracle τ* = {tau_or_hd:.3f}")
ax.set_title("(b) OOD Probability Shift vs. Threshold", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Predicted Tumor Probability", fontsize=9.5)
ax.set_ylim(-0.04, 1.04)
ax.legend(fontsize=8.0, loc="lower left", frameon=True)
ax.grid(alpha=0.25, ls="--", axis="y")

# Panel (c): OOD Threshold Sweep (Balanced Accuracy vs Threshold tau)
ax = axes[2]
taus = np.concatenate([np.linspace(0.01, 0.90, 60), np.linspace(0.90, 0.999, 60)])
for mname, col, ls in plot_models:
    p = stored_probs_C[mname]
    bals = [balanced_accuracy_score(y_ood, (p >= t).astype(int)) * 100.0 for t in taus]
    short = mname.replace(" (768-D) + MLP", "").replace(" (Pruned) + MLP", "")
    ax.plot(taus, bals, lw=1.8, color=col, ls=ls, label=short)
ax.axvline(0.50, color="black", ls="--", lw=1.1, label="Default τ = 0.50")
ax.set_title("(c) OOD Threshold Sweep (Balanced Acc)", fontsize=10.5, fontweight="bold")
ax.set_xlabel("Decision Threshold τ", fontsize=9.5)
ax.set_ylabel("OOD Balanced Accuracy (%)", fontsize=9.5)
ax.set_xlim(0.0, 1.0); ax.set_ylim(45, 103)
ax.legend(fontsize=8.0, loc="lower left", frameon=True)
ax.grid(alpha=0.25, ls="--")

plt.tight_layout(pad=1.3)
fig_path = OUT_DIR / "fig_ood_calibration_threshold.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()

out = {
    "Regime_AB_calibration": results_AB,
    "Regime_C_calibration_and_threshold": results_C,
    "figure_path": str(fig_path),
}
json_path = OUT_DIR / "step3_calibration_results.json"
json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

print("\n=== STEP 3 CALIBRATION SUMMARY (REGIME C OOD) ===")
for k, v in results_C.items():
    u = v["uncalibrated_050"]
    ts = v["temp_scaled_src1_val"]
    pl = v["platt_scaled_src1_val"]
    orc = v["ood_oracle_youden_upper_bound"]
    print(f"{k:33s} | Raw0.5: Acc={u['acc']:5.1f} Bal={u['bal_acc']:5.1f} AUC={u['auc']:.3f} ECE={u['ece_15']:.3f} BS={u['brier']:.3f} | Temp(T={ts['T_opt']:.2f}): Acc={ts['acc']:5.1f} ECE={ts['ece_15']:.3f} | Platt: Acc={pl['acc']:5.1f} ECE={pl['ece_15']:.3f} | Oracle(t={orc['tau']:.3f}): Acc={orc['acc']:5.1f} Bal={orc['bal_acc']:5.1f}")
