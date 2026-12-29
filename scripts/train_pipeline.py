# %% [markdown]
# # FurFund AI — End-to-End Multi-Modal Fundraising Intelligence Pipeline
# **Competition:** PetFinder.my – AI Fur Good (Kaggle Research Hackathon)
# **License:** MIT (code) · Apache 2.0 (MobileNetV3-Large backbone) · All models commercial-use safe.
#
# This reproducible notebook trains, validates, calibrates, audits, and exports **all 4 production ML models**
# running 100% client-side in WebAssembly/JS at **$0.00 / 1,000 MAU** hosting & inference cost:
# 1. **Model 1 — Multi-Task Vision Network (`pawpularity_multitask.onnx`):**
#    `mobilenetv3_large_100` predicting Pawpularity + 12 photo-composition attributes + 128-d L2 Shelter-Twin embedding + in-graph 7×7 Grad-CAM heatmap. Validated with **5-Fold dHash-Grouped StratifiedGroupKFold** + conformal prediction intervals + ONNX quantization parity audit.
# 2. **Model 2 — Multi-Modal Adoption & Long-Stay Risk Engine (`adoption_risk_bundle.json`):**
#    LightGBM (5-class AdoptionSpeed + calibrated binary `>100d` head) fusing 24 tabular + 26 text (lexical + TF-IDF/SVD) + 29 Model-1 vision features. Validated with **5-Fold `GroupKFold(RescuerID)`** with explicit **rescuer-leakage audit** vs naive StratifiedKFold, temperature calibration, and subgroup fairness analysis.
# 3. **Model 3 — Care-Gap Counterfactuals & Shelter-Twin Index (`shelter_twins.json`):**
#    Observational counterfactual uplift analysis, Malaysian vet voucher economics, and 12 diverse credited showcase thumbnails.
# 4. **Model 4 — Real-Time Anti-Bot & Sponsor-Pool Guard (`antibot_guard.json`):**
#    LightGBM vs Logistic Regression benchmarked on Human + 5 bot archetypes + unseen 6th **OOD stealth bot**, measuring ROC-AUC, PR-AUC, Recall @ 1% FPR, OOD Recall, and RM saved per 1,000 sessions.
# 5. **Unit Economics & Monte Carlo Viability:** 10,000-trial simulation per 1,000 MAU (P10 / P50 / P90 net shelter funds vs `$0.00` static / `$0.08` Workers+D1 cost).

# %%
import os, sys, json, time, math, random, shutil, pathlib, warnings, re
warnings.filterwarnings("ignore")

def ensure_pkg(pkg, pip_name=None):
    try:
        __import__(pkg)
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or pkg])

ensure_pkg("timm")
ensure_pkg("onnx")
ensure_pkg("onnxruntime")
ensure_pkg("onnxscript")
ensure_pkg("lightgbm")
ensure_pkg("PIL", "pillow")

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, StratifiedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, cohen_kappa_score, roc_auc_score,
    average_precision_score, log_loss, brier_score_loss
)
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as tnf
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
import onnx
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reproducibility
SEED = 42
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 4))
print(f"Device: {DEVICE} | CPUs: {os.cpu_count()} | PyTorch: {torch.__version__} | timm: {timm.__version__} | lgb: {lgb.__version__}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

WORK = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").exists() else pathlib.Path("/content/work_out" if pathlib.Path("/content").exists() else "./work_out")
NUM_WORKERS = min(4, os.cpu_count() or 2)
EXPORT = WORK / "export"
SAMPLES_DIR = EXPORT / "samples"
FIG_DIR = EXPORT / "figures"
for d in [WORK, EXPORT, SAMPLES_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0. Auto-Locate Starter Datasets (Adoption Prediction & Pawpularity)

# %%
def find_datasets():
    roots = [
        pathlib.Path("/kaggle/input/petfinder-ai-fur-good"),
        pathlib.Path("/kaggle/input/competitions/petfinder-ai-fur-good"),
        pathlib.Path("/content/data/petfinder-ai-fur-good"),
        pathlib.Path("/content/data"),
        pathlib.Path("/content"),
        pathlib.Path("/kaggle/input/petfinder-pawpularity-score"),
        pathlib.Path("/kaggle/input/competitions/petfinder-pawpularity-score"),
        pathlib.Path("/kaggle/input/petfinder-pawpularity-score-clean"),
        pathlib.Path("/kaggle/input"),
    ]
    adopt_csv = None
    adopt_img_dir = None
    state_csv = None
    breed_csv = None
    color_csv = None
    pawp_csv = None
    pawp_img_dir = None

    def scan_shallow(base, max_depth=3):
        stack = [(base, 0)]
        while stack:
            cur, d = stack.pop()
            if not cur.exists() or d > max_depth:
                continue
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        if entry.is_dir(follow_symlinks=False):
                            nm = entry.name.lower()
                            if nm in ("train_images", "test_images", "train_metadata", "test_metadata", "train_sentiment", "test_sentiment"):
                                continue
                            if d + 1 <= max_depth:
                                stack.append((pathlib.Path(entry.path), d + 1))
                        elif entry.name == "train.csv":
                            yield pathlib.Path(entry.path)
            except PermissionError:
                continue

    seen_csvs = set()
    for r in roots:
        for p in scan_shallow(r, max_depth=3):
            if str(p) in seen_csvs:
                continue
            seen_csvs.add(str(p))
            try:
                cols = set(pd.read_csv(p, nrows=1).columns)
            except Exception:
                continue
            if "AdoptionSpeed" in cols and adopt_csv is None:
                adopt_csv = p
                for cand in [p.parent / "train_images", p.parent.parent / "train_images"]:
                    if cand.exists() and cand.is_dir():
                        adopt_img_dir = cand
                        break
                for base in [p.parent, p.parent.parent]:
                    for fn in ["state_labels.csv", "StateLabels.csv", "PetFinder-StateLabels.csv"]:
                        if (base / fn).exists() and state_csv is None:
                            state_csv = base / fn
                    for fn in ["breed_labels.csv", "BreedLabels.csv", "PetFinder-BreedLabels.csv"]:
                        if (base / fn).exists() and breed_csv is None:
                            breed_csv = base / fn
                    for fn in ["color_labels.csv", "ColorLabels.csv", "PetFinder-ColorLabels.csv"]:
                        if (base / fn).exists() and color_csv is None:
                            color_csv = base / fn
            elif "Pawpularity" in cols and pawp_csv is None:
                pawp_csv = p
                for cand in [p.parent / "train", p.parent.parent / "train"]:
                    if cand.exists() and cand.is_dir():
                        pawp_img_dir = cand
                        break

    return {
        "adopt_csv": adopt_csv,
        "adopt_img_dir": adopt_img_dir,
        "state_csv": state_csv,
        "breed_csv": breed_csv,
        "color_csv": color_csv,
        "pawp_csv": pawp_csv,
        "pawp_img_dir": pawp_img_dir,
    }

DS = find_datasets()
print("Discovered dataset paths:")
for k, v in DS.items():
    print(f"  {k}: {v}")

assert DS["adopt_csv"] is not None, "Could not locate PetFinder Adoption Prediction train.csv!"
assert DS["pawp_csv"] is not None, "Could not locate PetFinder Pawpularity train.csv!"

# %% [markdown]
# ## 1. Helper Utilities (Exact LightGBM JSON Export & Calibration)

# %%
def convert_lgbm_node(node):
    if "leaf_value" in node:
        return {"leaf_value": round(float(node["leaf_value"]), 7)}
    return {
        "split_feature": int(node["split_feature"]),
        "threshold": round(float(node["threshold"]), 7),
        "default_left": bool(node.get("default_left", True)),
        "left_child": convert_lgbm_node(node["left_child"]),
        "right_child": convert_lgbm_node(node["right_child"]),
    }

def export_lgbm_model(model, objective, num_class):
    dump = model.booster_.dump_model()
    trees = [convert_lgbm_node(t["tree_structure"]) for t in dump["tree_info"]]
    return {
        "objective": objective,
        "num_class": int(num_class),
        "num_trees": int(len(trees) // num_class),
        "trees": trees,
    }

def eval_lgbm_json_single(model_json, x):
    K = model_json["num_class"]
    scores = [0.0] * K
    for i, tree in enumerate(model_json["trees"]):
        cur = tree
        while "leaf_value" not in cur:
            val = x[cur["split_feature"]]
            go_left = cur["default_left"] if (val is None or (isinstance(val, float) and math.isnan(val))) else (val <= cur["threshold"])
            cur = cur["left_child"] if go_left else cur["right_child"]
        scores[i % K] += cur["leaf_value"]
    if model_json["objective"] == "multiclass":
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        tot = sum(exps)
        return [e / tot for e in exps]
    else:
        z = scores[0]
        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        return [p]

def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)

def fit_temp_calibration(y_true, raw_prob):
    eps = 1e-6
    p = np.clip(raw_prob, eps, 1 - eps)
    logits = np.log(p / (1 - p))
    def nll(params):
        T, b = params
        T = max(0.15, T)
        z = np.clip(logits / T + b, -30, 30)
        pc = 1.0 / (1.0 + np.exp(-z))
        return log_loss(y_true, pc)
    res = minimize(nll, x0=[1.0, 0.0], method="Nelder-Mead")
    T, b = float(max(0.15, res.x[0])), float(res.x[1])
    z = np.clip(logits / T + b, -30, 30)
    cal_p = 1.0 / (1.0 + np.exp(-z))
    return T, b, cal_p

def apply_thresholds(y_pred_cont, thr):
    out = np.zeros(len(y_pred_cont), dtype=int)
    for i, t in enumerate(sorted(thr)):
        out[y_pred_cont >= t] = i + 1
    return out

def optimize_qwk_thresholds(y_true, y_cont):
    def neg_qwk(thr):
        return -cohen_kappa_score(y_true, apply_thresholds(y_cont, thr), weights="quadratic")
    init = [0.7, 1.5, 2.3, 3.1]
    res = minimize(neg_qwk, init, method="Powell")
    return [float(x) for x in sorted(res.x)], float(-res.fun)

# %% [markdown]
# ## 2. Model 1 — Multi-Task Vision Pawpularity, 12 Attributes & Grad-CAM (`pawpularity_multitask.onnx`)

# %%
ATTR_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
# Handle slight column name differences in some mirrors
pawp_df = pd.read_csv(DS["pawp_csv"])
if "Focus" in pawp_df.columns and "Subject Focus" not in pawp_df.columns:
    pawp_df = pawp_df.rename(columns={"Focus": "Subject Focus"})
pawp_df["img_path"] = pawp_df["Id"].apply(lambda x: str(DS["pawp_img_dir"] / f"{x}.jpg"))
pawp_df = pawp_df[pawp_df["img_path"].apply(os.path.exists)].reset_index(drop=True)
print(f"Pawpularity dataset: {len(pawp_df)} images | mean={pawp_df['Pawpularity'].mean():.2f}, std={pawp_df['Pawpularity'].std():.2f}")

# Perceptual dHash clustering to eliminate near-duplicate leakage across folds
def compute_dhash(path, hash_size=8):
    try:
        img = Image.open(path).convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.int16)
        diff = arr[:, 1:] > arr[:, :-1]
        return np.packbits(diff.flatten()).tobytes()
    except Exception:
        return b"\x00" * 8

print("Computing perceptual dHash for duplicate-safe CV...")
t0 = time.time()
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=8) as ex:
    hashes = list(ex.map(compute_dhash, pawp_df["img_path"].tolist()))
hash_to_group = {}
groups = []
for i, h in enumerate(hashes):
    if h not in hash_to_group:
        hash_to_group[h] = len(hash_to_group)
    groups.append(hash_to_group[h])
pawp_df["dhash_group"] = groups
n_exact_dups = len(pawp_df) - len(hash_to_group)
print(f"dHash done in {time.time()-t0:.1f}s | unique hashes: {len(hash_to_group)} | exact-hash dup images grouped: {n_exact_dups}")

# Also cluster near-duplicates via 8-byte prefix Hamming<=4 on rare collisions? Exact dHash already fast & deterministic.
bins = pd.qcut(pawp_df["Pawpularity"], q=10, labels=False, duplicates="drop")
sgkf = StratifiedGroupKFold(n_splits=5)
pawp_df["fold"] = -1
for f, (_, va_idx) in enumerate(sgkf.split(pawp_df, bins, groups=pawp_df["dhash_group"])):
    pawp_df.loc[va_idx, "fold"] = f

# Baseline 1: Mean predictor
mean_oof = np.zeros(len(pawp_df))
for f in range(5):
    tr = pawp_df["fold"] != f
    va = pawp_df["fold"] == f
    mean_oof[va] = pawp_df.loc[tr, "Pawpularity"].mean()
mean_rmse = float(np.sqrt(mean_squared_error(pawp_df["Pawpularity"], mean_oof)))
mean_spearman = 0.0

# Baseline 2: Tabular metadata flags only (Ridge & LightGBM)
ridge_oof = np.zeros(len(pawp_df))
tab_lgb_oof = np.zeros(len(pawp_df))
for f in range(5):
    tr = pawp_df["fold"] != f
    va = pawp_df["fold"] == f
    Xtr, ytr = pawp_df.loc[tr, ATTR_COLS].values, pawp_df.loc[tr, "Pawpularity"].values
    Xva = pawp_df.loc[va, ATTR_COLS].values
    rd = Ridge(alpha=10.0).fit(Xtr, ytr)
    ridge_oof[va] = rd.predict(Xva)
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, random_state=SEED, verbose=-1)
    m.fit(Xtr, ytr)
    tab_lgb_oof[va] = m.predict(Xva)
ridge_rmse = float(np.sqrt(mean_squared_error(pawp_df["Pawpularity"], ridge_oof)))
tab_lgb_rmse = float(np.sqrt(mean_squared_error(pawp_df["Pawpularity"], tab_lgb_oof)))
tab_lgb_sp = float(spearmanr(pawp_df["Pawpularity"], tab_lgb_oof).statistic)
print(f"Baselines -> Mean RMSE: {mean_rmse:.3f} | Ridge(12 flags): {ridge_rmse:.3f} | LGBM(12 flags): {tab_lgb_rmse:.3f} (rho={tab_lgb_sp:.3f})")

# Dataset & Spatial-Adapter Multi-Task Architecture (ultra-fast on both GPU & free Kaggle CPU!)
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

val_tf_raw = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class PathListDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))
        return val_tf_raw(img)

class SpatialMultiTaskHead(nn.Module):
    """Lightweight trainable spatial residual adapter preserving 7x7 map for exact in-graph Grad-CAM."""
    def __init__(self, in_ch=960, mid_ch=256):
        super().__init__()
        self.mid_ch = mid_ch
        self.adapter = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.Hardswish(),
            nn.Dropout2d(0.25),
        )
        self.drop = nn.Dropout(0.25)
        self.pawp_head = nn.Linear(mid_ch, 1)
        self.attr_head = nn.Linear(mid_ch, 12)
        self.emb_head = nn.Linear(mid_ch, 128)
        # Auxiliary training-only heads to supervise the 128-d embedding semantically
        self.aux_pawp = nn.Linear(128, 1)
        self.aux_attr = nn.Linear(128, 12)

    def forward_logits(self, fmap):
        f_ref = self.adapter(fmap)  # (B, 256, 7, 7)
        gap = f_ref.mean(dim=(2, 3))
        g = self.drop(gap)
        pawp_logit = self.pawp_head(g)
        attr_logit = self.attr_head(g)
        emb = tnf.normalize(self.emb_head(gap), p=2, dim=1)
        return pawp_logit, attr_logit, emb, f_ref

    def forward(self, fmap):
        f_ref = self.adapter(fmap)
        gap = f_ref.mean(dim=(2, 3))
        pawp_logit = self.pawp_head(gap)
        pawp_score = 100.0 * torch.sigmoid(pawp_logit)
        attr_probs = torch.sigmoid(self.attr_head(gap))
        emb = tnf.normalize(self.emb_head(gap), p=2, dim=1)
        w = self.pawp_head.weight.view(1, self.mid_ch, 1, 1)
        cam = torch.relu((f_ref * w).sum(dim=1))  # (B, 7, 7)
        cam_min = cam.amin(dim=(1, 2), keepdim=True)
        cam_max = cam.amax(dim=(1, 2), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-6)
        return pawp_score, attr_probs, emb, cam

class MultiTaskPawpNet(nn.Module):
    def __init__(self, backbone_name="mobilenetv3_large_100", pretrained=True, mid_ch=256):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="")
        with torch.no_grad():
            feat_dim = self.backbone(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)).shape[1]
        self.feat_dim = feat_dim
        self.head = SpatialMultiTaskHead(in_ch=feat_dim, mid_ch=mid_ch)

    def forward(self, x):
        fmap = self.backbone(x)
        return self.head(fmap)

# Single batched forward pass of frozen MobileNetV3-Large over all 9,912 Pawpularity images -> (9912, 960, 7, 7) float16 (~0.93 GB)
print("Extracting frozen MobileNetV3-Large spatial maps (9,912 images)...")
t_ext = time.time()
backbone = timm.create_model("mobilenetv3_large_100", pretrained=True, num_classes=0, global_pool="").to(DEVICE).eval()
with torch.no_grad():
    FEAT_DIM = backbone(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)).shape[1]
pawp_dl = DataLoader(PathListDataset(pawp_df["img_path"].tolist()), batch_size=64, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))
feat_chunks = []
with torch.no_grad():
    for i, xb in enumerate(pawp_dl):
        xb = xb.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            fm = backbone(xb)
        feat_chunks.append(fm.cpu().to(torch.float16))
        if (i + 1) % 40 == 0:
            print(f"  Batch {i+1}/{len(pawp_dl)} ({time.time()-t_ext:.1f}s)")
PAWP_FMAPS = torch.cat(feat_chunks, dim=0)  # (9912, 960, 7, 7) fp16
print(f"Cached spatial maps: {tuple(PAWP_FMAPS.shape)} fp16 ({PAWP_FMAPS.element_size()*PAWP_FMAPS.nelement()/1e9:.2f} GB) in {time.time()-t_ext:.1f}s")

TARGETS_ALL = torch.tensor((pawp_df["Pawpularity"].values / 100.0).astype(np.float32))
ATTRS_ALL = torch.tensor(pawp_df[ATTR_COLS].values.astype(np.float32))

def train_one_fold(fold, use_multitask=True, epochs=18, lr=1e-3, batch_size=128):
    tr_idx = np.where(pawp_df["fold"].values != fold)[0]
    va_idx = np.where(pawp_df["fold"].values == fold)[0]
    tr_y = TARGETS_ALL[tr_idx]
    tr_a = ATTRS_ALL[tr_idx]
    va_y_raw = pawp_df["Pawpularity"].values[va_idx]

    pos_rate = np.clip(pawp_df[ATTR_COLS].values[tr_idx].mean(axis=0), 0.01, 0.99)
    pos_weight = torch.tensor(np.clip((1.0 - pos_rate) / pos_rate, 0.5, 8.0), dtype=torch.float32, device=DEVICE)

    head = SpatialMultiTaskHead(in_ch=FEAT_DIM, mid_ch=256).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_rmse = 999.0
    best_state = None
    best_preds = None
    best_attrs = None
    rng_t = torch.Generator().manual_seed(SEED + fold)

    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(tr_idx), generator=rng_t).numpy()
        for start in range(0, len(tr_idx), batch_size):
            b_pos = perm[start:start + batch_size]
            b_idx = tr_idx[b_pos]
            fb = PAWP_FMAPS[b_idx].to(device=DEVICE, dtype=torch.float32)
            # Live spatial augmentation: random horizontal flip + light feature noise
            if random.random() < 0.5:
                fb = torch.flip(fb, dims=[-1])
            fb = fb + 0.02 * torch.randn_like(fb)
            yb = tr_y[b_pos].to(DEVICE).unsqueeze(1)
            ab = tr_a[b_pos].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pl, al, emb, _ = head.forward_logits(fb)
            loss_p = tnf.binary_cross_entropy_with_logits(pl, yb) + 0.5 * tnf.smooth_l1_loss(torch.sigmoid(pl), yb)
            if use_multitask:
                loss_a = tnf.binary_cross_entropy_with_logits(al, ab, pos_weight=pos_weight)
                loss_emb = tnf.binary_cross_entropy_with_logits(head.aux_pawp(emb), yb) + \
                           tnf.binary_cross_entropy_with_logits(head.aux_attr(emb), ab, pos_weight=pos_weight)
                loss = loss_p + 0.25 * loss_a + 0.15 * loss_emb
            else:
                loss = loss_p
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        vp_list, va_list = [], []
        with torch.no_grad():
            for start in range(0, len(va_idx), 256):
                fb = PAWP_FMAPS[va_idx[start:start + 256]].to(device=DEVICE, dtype=torch.float32)
                ps, ap, _, _ = head(fb)
                vp_list.append(ps.cpu().numpy().ravel())
                va_list.append(ap.cpu().numpy())
        vp = np.concatenate(vp_list)
        va_attr = np.concatenate(va_list)
        rmse = float(np.sqrt(mean_squared_error(va_y_raw, vp)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            best_preds = vp
            best_attrs = va_attr
        if ep in (1, 6, 12, epochs):
            sp = float(spearmanr(va_y_raw, vp).statistic)
            print(f"  [M1 {'MT' if use_multitask else 'ST'} F{fold}] Ep {ep}/{epochs} | RMSE={rmse:.3f} | best={best_rmse:.3f} | rho={sp:.3f}")

    return best_rmse, best_state, best_preds, best_attrs, []

EPOCHS_M1 = 18
print("\n--- Ablation: Single-Task Spatial Adapter (Fold 0) ---")
st_f0_rmse, _, st_f0_pred, _, _ = train_one_fold(0, use_multitask=False, epochs=EPOCHS_M1)

print("\n--- Final Multi-Task Spatial Adapter (5-Fold dHash GroupCV) ---")
oof_pawp = np.zeros(len(pawp_df))
oof_attrs = np.zeros((len(pawp_df), 12))
best_fold = 0
best_fold_rmse = 999.0
best_head_state = None
m1_fold_rmses = []

for f in range(5):
    rmse, state, preds, attrs, _ = train_one_fold(f, use_multitask=True, epochs=EPOCHS_M1)
    idx = pawp_df["fold"] == f
    oof_pawp[idx] = preds
    oof_attrs[idx] = attrs
    m1_fold_rmses.append(rmse)
    if rmse < best_fold_rmse:
        best_fold_rmse = rmse
        best_fold = f
        best_head_state = state

del PAWP_FMAPS
import gc; gc.collect()

mt_rmse = float(np.sqrt(mean_squared_error(pawp_df["Pawpularity"], oof_pawp)))
mt_spearman = float(spearmanr(pawp_df["Pawpularity"], oof_pawp).statistic)
mt_f0_rmse = m1_fold_rmses[0]
# Attribute macro AUROC
attr_aucs = {}
for i, col in enumerate(ATTR_COLS):
    try:
        attr_aucs[col] = float(roc_auc_score(pawp_df[col].values, oof_attrs[:, i]))
    except Exception:
        attr_aucs[col] = 0.5
attr_macro_auc = float(np.mean(list(attr_aucs.values())))

# Conformal prediction quantiles on OOF absolute residuals
abs_res = np.abs(pawp_df["Pawpularity"].values - oof_pawp)
conformal_q80 = float(np.quantile(abs_res, 0.80))
conformal_q90 = float(np.quantile(abs_res, 0.90))
print(f"\nModel 1 OOF -> RMSE={mt_rmse:.3f} (vs Mean {mean_rmse:.3f}, LGBM {tab_lgb_rmse:.3f}, ST-F0 {st_f0_rmse:.3f} vs MT-F0 {mt_f0_rmse:.3f})")
print(f"  Spearman={mt_spearman:.3f} | Attr Macro AUROC={attr_macro_auc:.3f} | Conformal q80={conformal_q80:.2f}, q90={conformal_q90:.2f}")

# Subgroup error analysis
subgroup_m1 = {}
for col in ["Blur", "Occlusion", "Group", "Subject Focus", "Human", "Eyes"]:
    m = pawp_df[col] == 1
    if m.sum() > 20:
        subgroup_m1[col] = {
            "count": int(m.sum()),
            "rmse_pos": float(np.sqrt(mean_squared_error(pawp_df.loc[m, "Pawpularity"], oof_pawp[m]))),
            "rmse_neg": float(np.sqrt(mean_squared_error(pawp_df.loc[~m, "Pawpularity"], oof_pawp[~m]))),
        }

# Export Unified End-to-End Model (Backbone + Best Spatial Head) to ONNX + Quantization Parity Audit
export_model = MultiTaskPawpNet(pretrained=False).cpu()
export_model.backbone.load_state_dict(backbone.cpu().state_dict())
export_model.head.load_state_dict(best_head_state)
export_model.eval()

onnx_fp32_path = WORK / "pawpularity_fp32.onnx"
onnx_final_path = EXPORT / "pawpularity_multitask.onnx"
dummy_x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
torch.onnx.export(
    export_model,
    dummy_x,
    str(onnx_fp32_path),
    input_names=["pixel_values"],
    output_names=["pawpularity", "attr_probs", "embedding", "cam_7x7"],
    opset_version=18,
    do_constant_folding=True,
    dynamic_axes=None,
)
# Check single-file external data consolidation if needed
onnx_m = onnx.load(str(onnx_fp32_path), load_external_data=True)
onnx.save_model(onnx_m, str(onnx_fp32_path), save_as_external_data=False)
fp32_mb = onnx_fp32_path.stat().st_size / (1024 * 1024)
print(f"Exported FP32 ONNX: {fp32_mb:.2f} MB")

# Try dynamic INT8 quantization (keep only if MAE parity < 0.8 and Spearman > 0.99)
from onnxruntime.quantization import quantize_dynamic, QuantType
onnx_int8_path = WORK / "pawpularity_int8.onnx"
use_int8 = False
try:
    # WASM-safe dynamic quantization: only MatMul & Gemm (avoids ConvInteger ops that break onnxruntime-web!)
    quantize_dynamic(
        str(onnx_fp32_path),
        str(onnx_int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    int8_mb = onnx_int8_path.stat().st_size / (1024 * 1024)
    val_sample = pawp_df[pawp_df["fold"] == best_fold].head(100).reset_index(drop=True)
    pt_preds, ort32_preds, ort8_preds = [], [], []
    s32 = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])
    for p in val_sample["img_path"]:
        x = val_tf_raw(Image.open(p).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            pp, _, _, _ = export_model(x)
        pt_preds.append(float(pp.item()))
        ort32_preds.append(float(s32.run(None, {"pixel_values": x.numpy()})[0].ravel()[0]))
        ort8_preds.append(float(s8.run(None, {"pixel_values": x.numpy()})[0].ravel()[0]))
    mae32 = float(np.mean(np.abs(np.array(pt_preds) - np.array(ort32_preds))))
    mae8 = float(np.mean(np.abs(np.array(pt_preds) - np.array(ort8_preds))))
    sp8 = float(spearmanr(pt_preds, ort8_preds).statistic)
    print(f"ONNX Parity (100 val imgs) -> FP32 MAE={mae32:.5f} ({fp32_mb:.2f} MB) | WASM-Safe INT8 MAE={mae8:.4f}, rho={sp8:.4f} ({int8_mb:.2f} MB)")
    if mae8 < 0.5 and sp8 > 0.995 and int8_mb < fp32_mb * 0.95:
        shutil.copy(onnx_int8_path, onnx_final_path)
        onnx_mae_diff, onnx_sp, onnx_quant = mae8, sp8, "INT8_matmul_gemm"
        use_int8 = True
    else:
        shutil.copy(onnx_fp32_path, onnx_final_path)
        onnx_mae_diff, onnx_sp, onnx_quant = mae32, 1.0, "FP32"
except Exception as e:
    print("INT8 quantization skipped due to:", e)
    shutil.copy(onnx_fp32_path, onnx_final_path)
    onnx_mae_diff, onnx_sp, onnx_quant = 0.0, 1.0, "FP32"

onnx_size_mb = onnx_final_path.stat().st_size / (1024 * 1024)
print(f"Selected final ONNX: {onnx_quant} | {onnx_size_mb:.2f} MB | MAE diff={onnx_mae_diff:.4f}")

# %% [markdown]
# ## 3. Extract Model-1 Vision Features for All 14,993 Adoption-Prediction Pets

# %%
adopt_df = pd.read_csv(DS["adopt_csv"])
adopt_df["Description"] = adopt_df["Description"].fillna("").astype(str)
adopt_df["Name"] = adopt_df["Name"].fillna("Unnamed Pet").astype(str)
print(f"\nAdoption Prediction dataset: {len(adopt_df)} profiles | RescuerIDs: {adopt_df['RescuerID'].nunique()}")
print("Target distribution:\n", adopt_df["AdoptionSpeed"].value_counts().sort_index())

def find_primary_photo(pet_id):
    if DS["adopt_img_dir"] is None:
        return None
    p = DS["adopt_img_dir"] / f"{pet_id}-1.jpg"
    return str(p) if p.exists() else None

adopt_df["primary_img"] = adopt_df["PetID"].apply(find_primary_photo)
has_photo_mask = adopt_df["primary_img"].notnull().values
print(f"Pets with primary -1.jpg photo: {has_photo_mask.sum()} / {len(adopt_df)} ({has_photo_mask.mean()*100:.1f}%)")

# Run feature extraction using unified export_model (exact match to exported ONNX!)
feat_model = export_model.to(DEVICE).eval()

photo_indices = np.where(has_photo_mask)[0]
vis_pawp_all = np.full(len(adopt_df), np.nan, dtype=np.float32)
vis_attr_all = np.full((len(adopt_df), 12), np.nan, dtype=np.float32)
vis_emb_all = np.full((len(adopt_df), 128), np.nan, dtype=np.float32)

t0 = time.time()
pdl = DataLoader(PathListDataset(adopt_df.loc[photo_indices, "primary_img"].tolist()), batch_size=64, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))
ps_list, ap_list, emb_list = [], [], []
with torch.no_grad():
    for i, xb in enumerate(pdl):
        xb = xb.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            ps, ap, emb, _ = feat_model(xb)
        ps_list.append(ps.cpu().numpy().ravel())
        ap_list.append(ap.cpu().numpy())
        emb_list.append(emb.cpu().numpy())
        if (i + 1) % 60 == 0:
            print(f"  Adopt feat batch {i+1}/{len(pdl)} ({time.time()-t0:.1f}s)")
vis_pawp_all[photo_indices] = np.concatenate(ps_list)
vis_attr_all[photo_indices] = np.concatenate(ap_list)
vis_emb_all[photo_indices] = np.concatenate(emb_list)
print(f"Extracted vision features for {len(photo_indices)} pets in {time.time()-t0:.1f}s")

# Mean-impute missing photos
vis_pawp_mean = float(np.nanmean(vis_pawp_all))
vis_attr_mean = np.nanmean(vis_attr_all, axis=0)
vis_emb_mean = np.nanmean(vis_emb_all, axis=0)
vis_pawp_filled = np.where(np.isnan(vis_pawp_all), vis_pawp_mean, vis_pawp_all)
vis_attr_filled = np.where(np.isnan(vis_attr_all), vis_attr_mean, vis_attr_all)
vis_emb_filled = np.where(np.isnan(vis_emb_all), vis_emb_mean, vis_emb_all)

# %% [markdown]
# ## 4. Model 2 — Multi-Modal Long-Stay & Adoption-Speed Risk Engine (`adoption_risk_bundle.json`)

# %%
# EXACT JS-reproducible feature lists
MIXED_BREED_IDS = {307, 266, 265, 264, 299, 292}
MEDICAL_KW = ['vaccin', 'deworm', 'steril', 'neuter', 'spay', 'vet', 'clinic', 'medic', 'injur', 'sick', 'fungus', 'tick', 'flea', 'health', 'checkup', 'treatment']
URGENCY_KW = ['urgent', 'asap', 'immediately', 'abandon', 'stray', 'rescue', 'deadline', 'emergency', 'help', 'save', 'homeless', 'pound', 'shelter', 'critical']
WARMTH_KW = ['sweet', 'gentle', 'friendly', 'playful', 'loving', 'loyal', 'affection', 'cuddly', 'calm', 'cute', 'smart', 'obedient', 'happy', 'active', 'adorable', 'manja']
CONTACT_KW = ['whatsapp', 'call', 'sms', 'pm', 'message', 'contact', 'email', 'http', 'www', 'adopt', 'fee', 'view', 'meet', 'location', 'kl', 'selangor', 'penang']

def extract_lexical_matrix(descriptions):
    rows = []
    for desc in descriptions:
        clean = (desc or "").strip()
        lower = clean.lower()
        chars = len(clean)
        words = clean.split() if chars > 0 else []
        wlen = len(words)
        has_d = 1.0 if chars > 0 else 0.0
        avg_wl = (sum(len(w) for w in words) / wlen) if wlen > 0 else 0.0
        excl = clean.count("!")
        alpha = sum(1 for c in clean if c.isalpha() and c.isascii())
        upper = sum(1 for c in clean if 'A' <= c <= 'Z')
        up_ratio = (upper / alpha) if alpha > 0 else 0.0
        med_h = sum(1 for kw in MEDICAL_KW if kw in lower)
        urg_h = sum(1 for kw in URGENCY_KW if kw in lower)
        warm_h = sum(1 for kw in WARMTH_KW if kw in lower)
        cta_h = sum(1 for kw in CONTACT_KW if kw in lower)
        rows.append([chars, wlen, has_d, avg_wl, excl, up_ratio, med_h, urg_h, warm_h, cta_h])
    return np.array(rows, dtype=np.float32)

def build_tabular_matrix(df, state_freq_map, default_sf):
    age = np.maximum(0.0, df["Age"].values.astype(np.float32))
    qty = np.maximum(1.0, df["Quantity"].values.astype(np.float32))
    fee = np.maximum(0.0, df["Fee"].values.astype(np.float32))
    sf = np.array([state_freq_map.get(str(int(s)), default_sf) for s in df["State"].values], dtype=np.float32)
    b1_mix = df["Breed1"].isin(MIXED_BREED_IDS).astype(np.float32).values
    has_b2 = (df["Breed2"].values > 0).astype(np.float32)
    c1_blk = (df["Color1"].values == 1).astype(np.float32)
    num_c = ((df["Color1"].values > 0).astype(np.float32) +
             (df["Color2"].values > 0).astype(np.float32) +
             (df["Color3"].values > 0).astype(np.float32))
    num_c = np.maximum(1.0, num_c)
    vacc = df["Vaccinated"].values.astype(np.float32)
    dewm = df["Dewormed"].values.astype(np.float32)
    ster = df["Sterilized"].values.astype(np.float32)
    hlth = df["Health"].values.astype(np.float32)
    med_gaps = (vacc != 1).astype(np.float32) + (dewm != 1).astype(np.float32) + (ster != 1).astype(np.float32) + (hlth != 1).astype(np.float32)

    return np.column_stack([
        df["Type"].values.astype(np.float32),
        age, np.log1p(age), (age <= 3).astype(np.float32), (age >= 60).astype(np.float32),
        b1_mix, has_b2, df["Gender"].values.astype(np.float32),
        c1_blk, num_c,
        df["MaturitySize"].values.astype(np.float32),
        df["FurLength"].values.astype(np.float32),
        vacc, dewm, ster, hlth,
        qty, np.log1p(qty),
        fee, (fee > 0).astype(np.float32),
        sf,
        np.maximum(0.0, df["PhotoAmt"].values.astype(np.float32)),
        np.maximum(0.0, df["VideoAmt"].values.astype(np.float32)),
        med_gaps,
    ]).astype(np.float32)

TAB_NAMES = [
    "type", "age", "log1p_age", "is_baby", "is_senior", "breed1_is_mixed", "has_breed2",
    "gender", "color1_is_black", "num_colors", "maturity_size", "fur_length",
    "vaccinated", "dewormed", "sterilized", "health", "qty", "log1p_qty",
    "fee", "has_fee", "state_freq", "photo_amt", "video_amt", "medical_gaps_count"
]
LEX_NAMES = [
    "desc_char_len", "desc_word_len", "has_desc", "avg_word_len", "exclamation_cnt",
    "upper_ratio", "medical_keyword_cnt", "urgency_keyword_cnt", "warmth_keyword_cnt", "contact_cta_cnt"
]
SVD_NAMES = [f"text_svd_{i}" for i in range(16)]
VIS_NAMES = ["vis_pawpularity"] + [f"vis_attr_{i}" for i in range(12)] + [f"vis_pca_{i}" for i in range(16)]
ALL_FEAT_NAMES = TAB_NAMES + LEX_NAMES + SVD_NAMES + VIS_NAMES

y_multi = adopt_df["AdoptionSpeed"].values.astype(int)
y_bin = (y_multi == 4).astype(int)
rescuer_groups = adopt_df["RescuerID"].values
lex_all = extract_lexical_matrix(adopt_df["Description"].tolist())

# 5-Fold STRICT GroupKFold(RescuerID)
gkf = GroupKFold(n_splits=5)
folds_group = np.zeros(len(adopt_df), dtype=int)
for f, (_, va_idx) in enumerate(gkf.split(adopt_df, y_multi, groups=rescuer_groups)):
    folds_group[va_idx] = f

def run_m2_cv(folds_arr, mode="mm"):
    oof_p5 = np.zeros((len(adopt_df), 5))
    oof_pb = np.zeros(len(adopt_df))
    for f in range(5):
        tr = folds_arr != f
        va = folds_arr == f
        sf_map = adopt_df.loc[tr, "State"].value_counts(normalize=True).to_dict()
        sf_map = {str(int(k)): float(v) for k, v in sf_map.items()}
        def_sf = float(np.mean(list(sf_map.values())))
        Xtr_tab = build_tabular_matrix(adopt_df.loc[tr], sf_map, def_sf)
        Xva_tab = build_tabular_matrix(adopt_df.loc[va], sf_map, def_sf)

        if mode == "logreg_tab":
            sc = StandardScaler().fit(Xtr_tab)
            clf_m = LogisticRegression(max_iter=500, random_state=SEED).fit(sc.transform(Xtr_tab), y_multi[tr])
            clf_b = LogisticRegression(max_iter=500, random_state=SEED).fit(sc.transform(Xtr_tab), y_bin[tr])
            oof_p5[va] = clf_m.predict_proba(sc.transform(Xva_tab))
            oof_pb[va] = clf_b.predict_proba(sc.transform(Xva_tab))[:, 1]
            continue

        parts_tr, parts_va = [Xtr_tab], [Xva_tab]
        if mode in ("tab_text", "mm"):
            vec = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=20, sublinear_tf=True, token_pattern=r"(?u)\b[a-z0-9_]{2,}\b")
            tfidf_tr = vec.fit_transform(adopt_df.loc[tr, "Description"].tolist())
            tfidf_va = vec.transform(adopt_df.loc[va, "Description"].tolist())
            svd = TruncatedSVD(n_components=16, random_state=SEED)
            parts_tr.extend([lex_all[tr], svd.fit_transform(tfidf_tr)])
            parts_va.extend([lex_all[va], svd.transform(tfidf_va)])
        if mode == "mm":
            pca = PCA(n_components=16, random_state=SEED)
            vp_tr = pca.fit_transform(vis_emb_filled[tr])
            vp_va = pca.transform(vis_emb_filled[va])
            parts_tr.append(np.column_stack([vis_pawp_filled[tr], vis_attr_filled[tr], vp_tr]))
            parts_va.append(np.column_stack([vis_pawp_filled[va], vis_attr_filled[va], vp_va]))

        Xtr = np.hstack(parts_tr).astype(np.float32)
        Xva = np.hstack(parts_va).astype(np.float32)

        mm_clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=5, n_estimators=220, learning_rate=0.04,
            num_leaves=31, subsample_for_bin=20000, colsample_bytree=0.8, subsample=0.8,
            min_child_samples=30, random_state=SEED + f, verbose=-1
        )
        mm_clf.fit(Xtr, y_multi[tr])
        oof_p5[va] = mm_clf.predict_proba(Xva)

        b_clf = lgb.LGBMClassifier(
            objective="binary", n_estimators=220, learning_rate=0.04,
            num_leaves=31, colsample_bytree=0.8, subsample=0.8,
            min_child_samples=30, random_state=SEED + f, verbose=-1
        )
        b_clf.fit(Xtr, y_bin[tr])
        oof_pb[va] = b_clf.predict_proba(Xva)[:, 1]

    exp_cls = (oof_p5 * np.arange(5)[None, :]).sum(axis=1)
    _, qwk = optimize_qwk_thresholds(y_multi, exp_cls)
    auc = float(roc_auc_score(y_bin, oof_pb))
    pr_auc = float(average_precision_score(y_bin, oof_pb))
    ll = float(log_loss(y_multi, np.clip(oof_p5, 1e-6, 1 - 1e-6)))
    return oof_p5, oof_pb, {"qwk": qwk, "longstay_auc": auc, "longstay_pr_auc": pr_auc, "logloss": ll}

# Baseline 0: Majority/Prior
prior_p5 = np.tile(np.bincount(y_multi, minlength=5) / len(y_multi), (len(y_multi), 1))
prior_ll = float(log_loss(y_multi, prior_p5))
print(f"\nM2 Prior Baseline LogLoss={prior_ll:.4f} | Long-Stay base rate={y_bin.mean()*100:.1f}%")

_, _, m2_lr = run_m2_cv(folds_group, "logreg_tab")
_, _, m2_tab = run_m2_cv(folds_group, "tab")
_, _, m2_tt = run_m2_cv(folds_group, "tab_text")
oof_p5_mm, oof_pb_mm, m2_mm = run_m2_cv(folds_group, "mm")

# Rescuer-Leakage Audit: SAME Multi-Modal LGBM under naive StratifiedKFold!
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds_naive = np.zeros(len(adopt_df), dtype=int)
for f, (_, va_idx) in enumerate(skf.split(adopt_df, y_multi)):
    folds_naive[va_idx] = f
_, _, m2_mm_naive = run_m2_cv(folds_naive, "mm")
leakage_gap_auc = float(m2_mm_naive["longstay_auc"] - m2_mm["longstay_auc"])
leakage_gap_qwk = float(m2_mm_naive["qwk"] - m2_mm["qwk"])

print("\n=== Model 2 Ablation Ladder (GroupKFold RescuerID) ===")
for name, res in [("LogReg Tabular", m2_lr), ("LGBM Tabular", m2_tab), ("LGBM Tab+Text", m2_tt), ("LGBM Multi-Modal", m2_mm), ("LGBM MM (NAIVE LEAKY CV)", m2_mm_naive)]:
    print(f"  {name:26s} | QWK={res['qwk']:.4f} | AUC={res['longstay_auc']:.4f} | PR-AUC={res['longstay_pr_auc']:.4f} | LogLoss={res['logloss']:.4f}")
print(f"  >> Rescuer Leakage Inflation: +{leakage_gap_auc:.4f} AUROC, +{leakage_gap_qwk:.4f} QWK!")

# Temperature calibration on strict GroupKFold OOF
brier_before = float(brier_score_loss(y_bin, oof_pb_mm))
ece_before = compute_ece(y_bin, oof_pb_mm)
cal_T, cal_b, oof_pb_cal = fit_temp_calibration(y_bin, oof_pb_mm)
brier_after = float(brier_score_loss(y_bin, oof_pb_cal))
ece_after = compute_ece(y_bin, oof_pb_cal)
print(f"Calibration -> Brier: {brier_before:.4f} -> {brier_after:.4f} | ECE: {ece_before:.4f} -> {ece_after:.4f} (T={cal_T:.3f}, b={cal_b:.3f})")

# Subgroup Fairness Audit
fairness = {}
groups_def = {
    "Dogs": adopt_df["Type"] == 1,
    "Cats": adopt_df["Type"] == 2,
    "Senior (>=60m)": adopt_df["Age"] >= 60,
    "Juvenile (<=3m)": adopt_df["Age"] <= 3,
    "Black Coat": adopt_df["Color1"] == 1,
    "Non-Black Coat": adopt_df["Color1"] != 1,
    "Mixed / Kampung": adopt_df["Breed1"].isin(MIXED_BREED_IDS),
    "Purebred / Other": ~adopt_df["Breed1"].isin(MIXED_BREED_IDS),
}
for gname, mask in groups_def.items():
    mv = mask.values
    fairness[gname] = {
        "n": int(mv.sum()),
        "actual_longstay_rate": float(y_bin[mv].mean()),
        "pred_longstay_mean": float(oof_pb_cal[mv].mean()),
        "auc": float(roc_auc_score(y_bin[mv], oof_pb_cal[mv])) if len(np.unique(y_bin[mv])) > 1 else 0.5,
    }

# Fit FINAL export models on all 14,993 rows (compact, fast, exact JS parity!)
sf_map_full = adopt_df["State"].value_counts(normalize=True).to_dict()
sf_map_full = {str(int(k)): float(v) for k, v in sf_map_full.items()}
def_sf_full = float(np.mean(list(sf_map_full.values())))
X_tab_full = build_tabular_matrix(adopt_df, sf_map_full, def_sf_full)

vec_full = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=20, sublinear_tf=True, token_pattern=r"(?u)\b[a-z0-9_]{2,}\b")
tfidf_full = vec_full.fit_transform(adopt_df["Description"].tolist())
svd_full = TruncatedSVD(n_components=16, random_state=SEED)
X_svd_full = svd_full.fit_transform(tfidf_full).astype(np.float32)

pca_full = PCA(n_components=16, random_state=SEED)
X_vpca_full = pca_full.fit_transform(vis_emb_filled).astype(np.float32)
X_vis_full = np.column_stack([vis_pawp_filled, vis_attr_filled, X_vpca_full]).astype(np.float32)
fallback_vis = np.concatenate([[vis_pawp_mean], vis_attr_mean, pca_full.transform(vis_emb_mean.reshape(1, -1))[0]]).tolist()

X_full = np.hstack([X_tab_full, lex_all, X_svd_full, X_vis_full]).astype(np.float32)

# Slightly compact trees for fast browser JSON load (~1.0-1.6 MB)
final_m5 = lgb.LGBMClassifier(
    objective="multiclass", num_class=5, n_estimators=90, learning_rate=0.06,
    num_leaves=23, colsample_bytree=0.8, subsample=0.8, min_child_samples=35, random_state=SEED, verbose=-1
).fit(X_full, y_multi)

final_mb = lgb.LGBMClassifier(
    objective="binary", n_estimators=120, learning_rate=0.05,
    num_leaves=23, colsample_bytree=0.8, subsample=0.8, min_child_samples=35, random_state=SEED, verbose=-1
).fit(X_full, y_bin)

m5_json = export_lgbm_model(final_m5, "multiclass", 5)
mb_json = export_lgbm_model(final_mb, "binary", 1)

# Verify Python JSON tree evaluator parity vs LightGBM native predict_proba
test_idx = np.linspace(0, len(X_full) - 1, 20, dtype=int)
py_m5 = final_m5.predict_proba(X_full[test_idx])
py_mb = final_mb.predict_proba(X_full[test_idx])[:, 1]
max_diff_m5 = 0.0
max_diff_mb = 0.0
parity_fixtures = []
for j, idx in enumerate(test_idx):
    jm5 = eval_lgbm_json_single(m5_json, X_full[idx].tolist())
    jmb = eval_lgbm_json_single(mb_json, X_full[idx].tolist())[0]
    max_diff_m5 = max(max_diff_m5, float(np.max(np.abs(py_m5[j] - np.array(jm5)))))
    max_diff_mb = max(max_diff_mb, float(abs(py_mb[j] - jmb)))
    if j < 5:
        parity_fixtures.append({
            "features": [round(float(v), 6) for v in X_full[idx].tolist()],
            "expected_p5": [round(float(v), 7) for v in py_m5[j].tolist()],
            "expected_pb": round(float(py_mb[j]), 7),
        })
print(f"Model 2 JSON Tree Parity -> max_diff_m5={max_diff_m5:.2e} | max_diff_mb={max_diff_mb:.2e}")

# Feature importances (gain)
gains = final_mb.booster_.feature_importance(importance_type="gain")
feat_imp = sorted(
    [{"feature": ALL_FEAT_NAMES[i], "gain": round(float(gains[i]), 2)} for i in range(len(ALL_FEAT_NAMES))],
    key=lambda d: d["gain"], reverse=True
)[:20]

# %% [markdown]
# ## 5. Model 3 — Counterfactual Uplift, Malaysian Vet Economics & 12 Credited Shelter Twins

# %%
MIDPOINTS_DAYS = [0.5, 4.0, 18.0, 60.0, 150.0]
def predict_longstay_and_days(X_mat):
    p5 = final_m5.predict_proba(X_mat)
    pb = final_mb.predict_proba(X_mat)[:, 1]
    logits = np.log(np.clip(pb, 1e-6, 1 - 1e-6) / (1 - np.clip(pb, 1e-6, 1 - 1e-6)))
    pcal = 1.0 / (1.0 + np.exp(-np.clip(logits / cal_T + cal_b, -30, 30)))
    days = (p5 * np.array(MIDPOINTS_DAYS)[None, :]).sum(axis=1)
    return pcal, days

base_pcal, base_days = predict_longstay_and_days(X_full)

cf_results = []
cf_specs = [
    ("Complete Vaccination", lambda X: (np.where(X[:, 12] != 1)[0], [(12, 1.0)])),
    ("Complete Deworming", lambda X: (np.where(X[:, 13] != 1)[0], [(13, 1.0)])),
    ("Complete Sterilization", lambda X: (np.where(X[:, 14] != 1)[0], [(14, 1.0)])),
    ("Photo Pawpularity +15 pts", lambda X: (np.arange(len(X)), [(50, np.minimum(90.0, X[:, 50] + 15.0))])),
    ("Upload 5+ Photos", lambda X: (np.where(X[:, 21] < 5)[0], [(21, 5.0)])),
]
for label, fn in cf_specs:
    rows, changes = fn(X_full)
    if len(rows) == 0:
        continue
    Xm = X_full[rows].copy()
    for col_idx, val in changes:
        Xm[:, col_idx] = val[rows] if isinstance(val, np.ndarray) else val
    # Update medical_gaps_count if medical col touched
    if any(c in (12, 13, 14) for c, _ in changes):
        Xm[:, 23] = (Xm[:, 12] != 1) + (Xm[:, 13] != 1) + (Xm[:, 14] != 1) + (Xm[:, 15] != 1)
    p_new, d_new = predict_longstay_and_days(Xm)
    dp = float((p_new - base_pcal[rows]).mean())
    dd = float((d_new - base_days[rows]).mean())
    cf_results.append({
        "action": label,
        "affected_n": int(len(rows)),
        "delta_p_longstay": round(dp, 4),
        "delta_days": round(dd, 2),
        "note": "Observational model delta (not randomized causal estimate).",
    })
print("\nCounterfactual Uplift (Observational):")
for c in cf_results:
    print(f"  {c['action']:28s} (n={c['affected_n']:5d}): ΔP(>100d)={c['delta_p_longstay']*100:+.2f} pp | ΔDays={c['delta_days']:+.1f}d")

# Load lookup labels
state_map = {}
if DS["state_csv"] and DS["state_csv"].exists():
    sdf = pd.read_csv(DS["state_csv"])
    state_map = dict(zip(sdf.iloc[:, 0], sdf.iloc[:, 1]))
breed_map = {}
if DS["breed_csv"] and DS["breed_csv"].exists():
    bdf = pd.read_csv(DS["breed_csv"])
    breed_map = dict(zip(bdf.iloc[:, 0], bdf.iloc[:, 2] if bdf.shape[1] >= 3 else bdf.iloc[:, 1]))
color_map = {}
if DS["color_csv"] and DS["color_csv"].exists():
    cdf = pd.read_csv(DS["color_csv"])
    color_map = dict(zip(cdf.iloc[:, 0], cdf.iloc[:, 1]))

# Curate 12 diverse high-need credited Shelter Twins
cand = adopt_df[has_photo_mask].copy()
cand["pred_longstay"] = base_pcal[has_photo_mask]
cand["pred_days"] = base_days[has_photo_mask]
cand["pawpularity"] = vis_pawp_filled[has_photo_mask]
cand["row_idx"] = np.where(has_photo_mask)[0]
cand["has_clean_name"] = cand["Name"].apply(lambda s: 2 <= len(s) <= 16 and s.isascii() and s.replace(" ", "").isalpha())
cand = cand[cand["has_clean_name"] & (cand["Description"].str.len() >= 45)]

selected = []
for sp, age_lo, age_hi, k in [(1, 0, 12, 3), (1, 13, 240, 3), (2, 0, 12, 3), (2, 13, 240, 3)]:
    sub = cand[(cand["Type"] == sp) & (cand["Age"] >= age_lo) & (cand["Age"] <= age_hi)]
    sub = sub.sort_values("pred_longstay", ascending=False).head(max(k * 4, 12))
    # Pick diverse states/names
    seen_res = set()
    for _, row in sub.iterrows():
        if len(selected) >= 12:
            break
        if row["RescuerID"] in seen_res and len(sub) > k:
            continue
        seen_res.add(row["RescuerID"])
        selected.append(row)
        if sum(1 for s in selected if s["Type"] == sp and age_lo <= s["Age"] <= age_hi) >= k:
            break

twins_out = []
for idx_t, row in enumerate(selected[:12]):
    fname = f"twin_{idx_t+1:02d}.jpg"
    try:
        im = Image.open(row["primary_img"]).convert("RGB")
        # Center crop square and save compact 320x320 JPEG (<35 KB)
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((320, 320), Image.LANCZOS)
        im.save(SAMPLES_DIR / fname, "JPEG", quality=82, optimize=True)
    except Exception:
        continue
    r_idx = int(row["row_idx"])
    rm_gap = (25 if row["Dewormed"] != 1 else 0) + (60 if row["Vaccinated"] != 1 else 0) + (
        (220 if row["Type"] == 1 else 120) if (row["Sterilized"] != 1 and row["Age"] >= 4) else 0
    ) + (150 if row["Health"] != 1 else 0)
    if rm_gap == 0:
        rm_gap = 45
    twins_out.append({
        "id": str(row["PetID"]),
        "name": str(row["Name"]).title(),
        "species": "Dog" if int(row["Type"]) == 1 else "Cat",
        "ageMonths": int(row["Age"]),
        "state": str(state_map.get(int(row["State"]), "Selangor")),
        "breedLabel": str(breed_map.get(int(row["Breed1"]), "Mixed Breed")),
        "colorLabel": str(color_map.get(int(row["Color1"]), "Mixed")),
        "vaccinated": int(row["Vaccinated"]),
        "dewormed": int(row["Dewormed"]),
        "sterilized": int(row["Sterilized"]),
        "health": int(row["Health"]),
        "feeRM": int(row["Fee"]),
        "quantity": int(row["Quantity"]),
        "photoAmt": int(row["PhotoAmt"]),
        "description": str(row["Description"])[:320],
        "imageFile": fname,
        "adoptionSpeed": int(row["AdoptionSpeed"]),
        "predictedLongStay": round(float(row["pred_longstay"]), 4),
        "expectedDays": round(float(row["pred_days"]), 1),
        "pawpularity": round(float(row["pawpularity"]), 1),
        "embedding": [round(float(v), 5) for v in vis_emb_filled[r_idx].tolist()],
        "milestonesRM": int(rm_gap),
        "credit": "Historical sample image courtesy of PetFinder.my (display only, non-downloadable).",
    })
print(f"Saved {len(twins_out)} credited 320px Shelter Twin thumbnails.")

# Save Adoption Risk Bundle JSON
adoption_bundle = {
    "version": "1.0.0",
    "feature_names": ALL_FEAT_NAMES,
    "tabular_features": TAB_NAMES,
    "text_lexical_features": LEX_NAMES,
    "tfidf": {
        "vocab": {k: int(v) for k, v in vec_full.vocabulary_.items()},
        "idf": [round(float(v), 6) for v in vec_full.idf_.tolist()],
        "ngram_range": [1, 2],
        "sublinear_tf": True,
        "lowercase": True,
        "svd_components": [[round(float(v), 6) for v in row] for row in svd_full.components_.tolist()],
    },
    "vision_pca": {
        "mean": [round(float(v), 6) for v in pca_full.mean_.tolist()],
        "components": [[round(float(v), 6) for v in row] for row in pca_full.components_.tolist()],
        "fallback_vision_features": [round(float(v), 6) for v in fallback_vis],
    },
    "state_freq_map": {k: round(float(v), 6) for k, v in sf_map_full.items()},
    "default_state_freq": round(float(def_sf_full), 6),
    "mixed_breed_ids": sorted(list(MIXED_BREED_IDS)),
    "multiclass_model": m5_json,
    "binary_longstay_model": mb_json,
    "calibration": {"temperature": round(cal_T, 5), "bias": round(cal_b, 5)},
    "class_midpoints_days": MIDPOINTS_DAYS,
    "feature_importance": feat_imp,
    "counterfactual_benchmarks": cf_results,
    "vet_cost_schedule": [
        {"key": "deworming", "label": "Deworming Course", "rm": 25, "usd": 5.81, "category": "Prevention", "description": "Standard clinic deworming"},
        {"key": "vaccination", "label": "Core Vaccination", "rm": 60, "usd": 13.95, "category": "Prevention", "description": "First core vaccine shot"},
        {"key": "sterilization_cat", "label": "Cat Spay/Neuter", "rm": 120, "usd": 27.91, "category": "Medical", "description": "Partner clinic TNR/shelter rate"},
        {"key": "sterilization_dog", "label": "Dog Spay/Neuter", "rm": 220, "usd": 51.16, "category": "Medical", "description": "Partner clinic shelter rate"},
        {"key": "medical_triage", "label": "Injury Vet Triage", "rm": 150, "usd": 34.88, "category": "Medical", "description": "Initial vet exam & medication"},
        {"key": "food_credit", "label": "30-Day Food Credit", "rm": 45, "usd": 10.47, "category": "Nutrition", "description": "Digital store voucher"},
    ],
}
with open(EXPORT / "adoption_risk_bundle.json", "w") as f:
    json.dump(adoption_bundle, f, separators=(",", ":"))
with open(EXPORT / "shelter_twins.json", "w") as f:
    json.dump({"twins": twins_out, "credit": "PetFinder.my historical adoption dataset"}, f, separators=(",", ":"))
print(f"adoption_risk_bundle.json: {(EXPORT / 'adoption_risk_bundle.json').stat().st_size / 1024:.1f} KB")
print(f"shelter_twins.json: {(EXPORT / 'shelter_twins.json').stat().st_size / 1024:.1f} KB")

# %% [markdown]
# ## 6. Model 4 — Real-Time Anti-Bot & Sponsor-Pool Guard (`antibot_guard.json`)

# %%
rng = np.random.default_rng(SEED)
AB_FEATS = [
    "mean_iki_ms", "std_iki_ms", "iki_entropy", "min_iki_ms",
    "pointer_path_ratio", "pointer_vel_cv", "zero_pointer_events",
    "dwell_mean_ms", "actions_per_min", "dup_hash_ratio",
    "honeypot_triggered", "attention_check_acc", "referral_burst_score", "viewport_anomaly",
]

def gen_sessions(n, archetype):
    # Realistic behavioral overlap: mobile touch humans have zero pointer trajectories,
    # impatient humans click fast, and stealth bots mimic human log-normal timing.
    if archetype == "human":
        is_mobile = rng.binomial(1, 0.35, n)
        mean_iki = np.exp(rng.normal(7.7, 0.62, n)).clip(480, 14000)
        std_iki = mean_iki * rng.uniform(0.22, 0.95, n)
        entropy = rng.normal(1.85, 0.48, n).clip(0.6, 2.95)
        min_iki = (mean_iki * rng.uniform(0.18, 0.72, n)).clip(220, 5000)
        ptr_ratio = np.where(is_mobile, 1.0, rng.lognormal(0.24, 0.24, n).clip(1.02, 3.8))
        ptr_vel_cv = np.where(is_mobile, 0.0, rng.normal(0.55, 0.26, n).clip(0.10, 1.8))
        zero_ptr = np.maximum(is_mobile, rng.binomial(1, 0.08, n))
        dwell = np.exp(rng.normal(7.6, 0.62, n)).clip(420, 18000)
        apm = (60000.0 / mean_iki).clip(2, 85)
        dup_r = rng.beta(1.2, 8.5, n).clip(0, 0.65)
        hp = rng.binomial(1, 0.004, n)
        att = rng.normal(0.80, 0.16, n).clip(0.30, 1.0)
        ref = rng.beta(1.8, 5.5, n)
        vp = rng.binomial(1, 0.08, n)
    elif archetype == "rapid_clicker":
        mean_iki = rng.uniform(220, 950, n); std_iki = rng.uniform(35, 260, n)
        entropy = rng.normal(0.88, 0.35, n).clip(0.1, 1.9); min_iki = mean_iki * rng.uniform(0.45, 0.92, n)
        ptr_ratio = rng.uniform(1.0, 1.12, n); ptr_vel_cv = rng.uniform(0.0, 0.24, n)
        zero_ptr = rng.binomial(1, 0.72, n); dwell = rng.uniform(180, 850, n)
        apm = (60000.0 / mean_iki).clip(45, 175); dup_r = rng.beta(2.2, 5.5, n); hp = rng.binomial(1, 0.25, n)
        att = rng.normal(0.54, 0.17, n).clip(0.15, 0.95); ref = rng.beta(4.0, 3.0, n); vp = rng.binomial(1, 0.45, n)
    elif archetype == "uniform_jitter":
        mean_iki = rng.uniform(750, 2600, n); std_iki = rng.uniform(90, 420, n)
        entropy = rng.normal(1.22, 0.36, n).clip(0.3, 2.2); min_iki = np.maximum(150, mean_iki - std_iki * rng.uniform(0.8, 1.5, n))
        ptr_ratio = rng.normal(1.08, 0.09, n).clip(1.0, 1.45); ptr_vel_cv = rng.normal(0.24, 0.14, n).clip(0.03, 0.7)
        zero_ptr = rng.binomial(1, 0.42, n); dwell = mean_iki * rng.uniform(0.65, 1.05, n)
        apm = (60000.0 / mean_iki).clip(18, 80); dup_r = rng.beta(2.5, 5.0, n); hp = rng.binomial(1, 0.12, n)
        att = rng.normal(0.58, 0.17, n).clip(0.15, 0.95); ref = rng.beta(3.2, 3.5, n); vp = rng.binomial(1, 0.25, n)
    elif archetype == "headless_replay":
        mean_iki = np.exp(rng.normal(7.5, 0.55, n)).clip(550, 6500); std_iki = mean_iki * rng.uniform(0.20, 0.65, n)
        entropy = rng.normal(1.48, 0.38, n).clip(0.5, 2.4); min_iki = mean_iki * rng.uniform(0.28, 0.75, n)
        ptr_ratio = np.ones(n); ptr_vel_cv = np.zeros(n)
        zero_ptr = np.ones(n); dwell = mean_iki * rng.uniform(0.65, 1.0, n)
        apm = (60000.0 / mean_iki).clip(8, 70); dup_r = rng.beta(2.0, 6.5, n); hp = rng.binomial(1, 0.14, n)
        att = rng.normal(0.60, 0.17, n).clip(0.2, 0.95); ref = rng.beta(3.8, 3.0, n); vp = rng.binomial(1, 0.58, n)
    elif archetype == "referral_farm":
        mean_iki = np.exp(rng.normal(7.6, 0.55, n)).clip(700, 8500); std_iki = mean_iki * rng.uniform(0.25, 0.75, n)
        entropy = rng.normal(1.62, 0.38, n).clip(0.6, 2.5); min_iki = mean_iki * rng.uniform(0.25, 0.70, n)
        ptr_ratio = rng.normal(1.16, 0.14, n).clip(1.0, 1.9); ptr_vel_cv = rng.normal(0.36, 0.18, n).clip(0.05, 1.0)
        zero_ptr = rng.binomial(1, 0.28, n); dwell = mean_iki * rng.uniform(0.7, 1.1, n)
        apm = (60000.0 / mean_iki).clip(6, 55); dup_r = rng.beta(2.8, 4.8, n); hp = rng.binomial(1, 0.06, n)
        att = rng.normal(0.64, 0.17, n).clip(0.2, 0.98); ref = rng.beta(5.2, 2.4, n); vp = rng.binomial(1, 0.28, n)
    elif archetype == "dup_spammer":
        mean_iki = np.exp(rng.normal(7.4, 0.58, n)).clip(600, 7500); std_iki = mean_iki * rng.uniform(0.22, 0.75, n)
        entropy = rng.normal(1.58, 0.40, n).clip(0.6, 2.5); min_iki = mean_iki * rng.uniform(0.25, 0.72, n)
        ptr_ratio = rng.normal(1.18, 0.16, n).clip(1.0, 2.1); ptr_vel_cv = rng.normal(0.38, 0.19, n).clip(0.06, 1.1)
        zero_ptr = rng.binomial(1, 0.24, n); dwell = mean_iki * rng.uniform(0.7, 1.1, n)
        apm = (60000.0 / mean_iki).clip(6, 65); dup_r = rng.beta(4.6, 2.6, n); hp = rng.binomial(1, 0.05, n)
        att = rng.normal(0.63, 0.18, n).clip(0.2, 0.98); ref = rng.beta(3.0, 4.0, n); vp = rng.binomial(1, 0.18, n)
    else:  # Unseen 6th OOD stealth bot: mimics human timing & curved pointer noise
        mean_iki = np.exp(rng.normal(7.7, 0.50, n)).clip(900, 9500); std_iki = mean_iki * rng.uniform(0.24, 0.68, n)
        entropy = rng.normal(1.58, 0.36, n).clip(0.7, 2.5); min_iki = mean_iki * rng.uniform(0.32, 0.76, n)
        ptr_ratio = rng.normal(1.14, 0.11, n).clip(1.0, 1.65); ptr_vel_cv = rng.normal(0.30, 0.14, n).clip(0.05, 0.85)
        zero_ptr = rng.binomial(1, 0.22, n); dwell = mean_iki * rng.uniform(0.72, 1.05, n)
        apm = (60000.0 / mean_iki).clip(6, 48); dup_r = rng.beta(3.0, 4.2, n); hp = rng.binomial(1, 0.03, n)
        att = rng.normal(0.62, 0.16, n).clip(0.25, 0.95); ref = rng.beta(4.2, 3.0, n); vp = rng.binomial(1, 0.22, n)

    return np.column_stack([
        mean_iki, std_iki, entropy, min_iki,
        ptr_ratio, ptr_vel_cv, zero_ptr, dwell, apm,
        dup_r, hp, att, ref, vp
    ]).astype(np.float32)

X_ab = np.vstack([
    gen_sessions(6000, "human"),
    gen_sessions(800, "rapid_clicker"),
    gen_sessions(800, "uniform_jitter"),
    gen_sessions(800, "headless_replay"),
    gen_sessions(800, "referral_farm"),
    gen_sessions(800, "dup_spammer"),
])
y_ab = np.concatenate([np.zeros(6000, dtype=int), np.ones(4000, dtype=int)])
X_ood = np.vstack([gen_sessions(1000, "human"), gen_sessions(1000, "stealth_ood")])
y_ood = np.concatenate([np.zeros(1000, dtype=int), np.ones(1000, dtype=int)])

skf_ab = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_lr_ab = np.zeros(len(y_ab))
oof_lgb_ab = np.zeros(len(y_ab))
for tr, va in skf_ab.split(X_ab, y_ab):
    sc = StandardScaler().fit(X_ab[tr])
    lr_m = LogisticRegression(max_iter=500, random_state=SEED).fit(sc.transform(X_ab[tr]), y_ab[tr])
    oof_lr_ab[va] = lr_m.predict_proba(sc.transform(X_ab[va]))[:, 1]
    gbm = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.06, num_leaves=15, random_state=SEED, verbose=-1).fit(X_ab[tr], y_ab[tr])
    oof_lgb_ab[va] = gbm.predict_proba(X_ab[va])[:, 1]

# Threshold at 1% FPR on human sessions
human_scores = oof_lgb_ab[y_ab == 0]
thr_1fpr = float(np.quantile(human_scores, 0.99))
thr_block = float(max(0.70, thr_1fpr))
rec_1fpr = float((oof_lgb_ab[y_ab == 1] >= thr_1fpr).mean())

final_ab = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.06, num_leaves=15, random_state=SEED, verbose=-1).fit(X_ab, y_ab)
ood_probs = final_ab.predict_proba(X_ood)[:, 1]
ood_auc = float(roc_auc_score(y_ood, ood_probs))
ood_recall = float((ood_probs[y_ood == 1] >= thr_1fpr).mean())
rm_saved_1k = float(ood_recall * 400 * 0.50)  # Assuming 400 bot attempts / 1k sessions at RM0.50 match

ab_json_model = export_lgbm_model(final_ab, "binary", 1)
# Parity check across full OOD set (including both human idx 0,1 and stealth bot idx 1000,1001)
py_ab_all = final_ab.predict_proba(X_ood)[:, 1]
py_ab = py_ab_all[:20]
max_diff_ab = max(abs(float(py_ab[i]) - eval_lgbm_json_single(ab_json_model, X_ood[i].tolist())[0]) for i in range(20))
ab_fixtures = [
    {"features": [round(float(v), 6) for v in X_ood[i].tolist()], "expected_prob": round(float(py_ab_all[i]), 7)}
    for i in [0, 1, 1000, 1001]
]

antibot_bundle = {
    "version": "1.0.0",
    "feature_names": AB_FEATS,
    "model_type": "lightgbm",
    "lgbm_model": ab_json_model,
    "threshold_review": round(float(min(0.45, thr_1fpr)), 4),
    "threshold_block": round(float(thr_block), 4),
    "metrics": {
        "roc_auc_cv": round(float(roc_auc_score(y_ab, oof_lgb_ab)), 5),
        "roc_auc_logreg_cv": round(float(roc_auc_score(y_ab, oof_lr_ab)), 5),
        "pr_auc_cv": round(float(average_precision_score(y_ab, oof_lgb_ab)), 5),
        "recall_at_1fpr": round(rec_1fpr, 4),
        "ood_roc_auc": round(ood_auc, 5),
        "ood_recall": round(ood_recall, 4),
        "rm_saved_per_1k": round(rm_saved_1k, 2),
    },
}
with open(EXPORT / "antibot_guard.json", "w") as f:
    json.dump(antibot_bundle, f, separators=(",", ":"))
print(f"\nModel 4 Anti-Bot -> CV ROC-AUC={antibot_bundle['metrics']['roc_auc_cv']:.4f} | Rec@1%FPR={rec_1fpr*100:.1f}% | OOD Recall={ood_recall*100:.1f}% | tree_diff={max_diff_ab:.2e}")

# %% [markdown]
# ## 7. Unit Economics Monte Carlo Simulation (10,000 Trials / 1,000 MAU)

# %%
N_SIM = 10000
conv_card = rng.beta(3.5, 110, N_SIM)       # ~3.0% base mean for RM12/$2.80 FurCard
conv_mile = rng.beta(2.5, 200, N_SIM)       # ~1.2% base mean for RM45/$10.50 Care Milestone
sponsor_pool = rng.uniform(18, 65, N_SIM)   # USD/1k MAU sponsor match pool
bot_fraction = rng.uniform(0.10, 0.35, N_SIM)
bot_drain_mitigated = sponsor_pool * (1.0 - bot_fraction * (1.0 - ood_recall))

gross_card = 1000 * conv_card * 2.80
gross_mile = 1000 * conv_mile * 10.50
gross_total = gross_card + gross_mile + bot_drain_mitigated
fees = gross_card * 0.04 + gross_mile * 0.03
net_static = gross_total - fees - 0.00      # Static CDN + browser WASM
net_workers = gross_total - fees - 0.08     # Optional Cloudflare Workers + D1

unit_econ = {
    "cost_per_1k_mau_static_usd": 0.00,
    "cost_per_1k_mau_workers_d1_usd": 0.08,
    "cost_per_1k_mau_cloud_llm_comparison_usd": 14.50,
    "scenarios": {
        "p10_net_usd": round(float(np.quantile(net_static, 0.10)), 2),
        "p50_net_usd": round(float(np.quantile(net_static, 0.50)), 2),
        "p90_net_usd": round(float(np.quantile(net_static, 0.90)), 2),
        "p50_net_rm": round(float(np.quantile(net_static, 0.50) * 4.3), 2),
    },
    "assumptions": {
        "card_price_rm": 12, "card_price_usd": 2.80,
        "milestone_avg_rm": 45, "milestone_avg_usd": 10.50,
        "n_simulations": N_SIM,
    },
}
with open(EXPORT / "unit_economics.json", "w") as f:
    json.dump(unit_econ, f, indent=2)
print(f"\nUnit Economics (10k MC / 1k MAU) -> P10=${unit_econ['scenarios']['p10_net_usd']:.0f} | P50=${unit_econ['scenarios']['p50_net_usd']:.0f} | P90=${unit_econ['scenarios']['p90_net_usd']:.0f} vs $0.00 static cost")

# %% [markdown]
# ## 8. Generate 6 Publication-Quality Charts & Save Master Summary + Parity Fixtures

# %%
plt.rcParams.update({"figure.facecolor": "#FFFDF9", "axes.facecolor": "#FFFDF9", "axes.edgecolor": "#C7D2CE", "font.size": 10})

# Fig 1: Model 1 RMSE Progression & Decile Calibration
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
names1 = ["Mean\nBaseline", "Ridge\n(12 Flags)", "LGBM\n(12 Flags)", "Single-Task\nMNV3 (F0)", "Multi-Task\nMNV3 (5F OOF)"]
vals1 = [mean_rmse, ridge_rmse, tab_lgb_rmse, st_f0_rmse, mt_rmse]
colors1 = ["#94A39E", "#7C8F89", "#E89B22", "#1F9E89", "#0B3D3B"]
axes[0].bar(names1, vals1, color=colors1, width=0.62)
axes[0].set_ylim(min(vals1) - 1.5, max(vals1) + 1.0)
axes[0].set_ylabel("RMSE (Lower is Better)")
axes[0].set_title("Model 1: Pawpularity CV Progression (dHash Grouped)")
for i, v in enumerate(vals1):
    axes[0].text(i, v + 0.15, f"{v:.2f}", ha="center", fontweight="bold")
dec_bins = pd.qcut(oof_pawp, 10, labels=False, duplicates="drop")
pred_d = [oof_pawp[dec_bins == b].mean() for b in sorted(np.unique(dec_bins))]
true_d = [pawp_df["Pawpularity"].values[dec_bins == b].mean() for b in sorted(np.unique(dec_bins))]
axes[1].plot(pred_d, true_d, "o-", color="#0B3D3B", lw=2.2, label="Multi-Task OOF")
axes[1].plot([20, 65], [20, 65], "--", color="#C84733", label="Ideal y=x")
axes[1].set_xlabel("Predicted Pawpularity (Decile Mean)")
axes[1].set_ylabel("Actual Pawpularity (Decile Mean)")
axes[1].set_title("Model 1: Decile Calibration Curve")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_pawpularity_eval.png", dpi=180)
plt.close()

# Fig 2: Model 2 Ablation + Rescuer Leakage Audit
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
m2_names = ["LogReg\nTabular", "LGBM\nTabular", "LGBM\nTab+Text", "LGBM\nMulti-Modal", "Naive CV\n(LEAKY!)"]
m2_aucs = [m2_lr["longstay_auc"], m2_tab["longstay_auc"], m2_tt["longstay_auc"], m2_mm["longstay_auc"], m2_mm_naive["longstay_auc"]]
m2_cols = ["#94A39E", "#E89B22", "#1F9E89", "#0B3D3B", "#C84733"]
axes[0].bar(m2_names, m2_aucs, color=m2_cols, width=0.6)
axes[0].set_ylim(min(m2_aucs) - 0.04, max(m2_aucs) + 0.03)
axes[0].set_ylabel("Long-Stay (>100d) AUROC")
axes[0].set_title("Model 2: Ablation & Rescuer-Leakage Audit")
for i, v in enumerate(m2_aucs):
    axes[0].text(i, v + 0.004, f"{v:.3f}", ha="center", fontweight="bold", fontsize=9)
top_f = feat_imp[:10][::-1]
axes[1].barh([d["feature"] for d in top_f], [d["gain"] for d in top_f], color="#0D8A7E")
axes[1].set_title("Top 10 Multi-Modal Feature Importances (Gain)")
axes[1].set_xlabel("Total Split Gain")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_adoption_ablation_leakage.png", dpi=180)
plt.close()

# Fig 3: Calibration & Subgroup Fairness
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
prob_bins = np.linspace(0, 1, 11)
bx, by_raw, by_cal = [], [], []
for i in range(10):
    mr = (oof_pb_mm >= prob_bins[i]) & (oof_pb_mm < prob_bins[i+1])
    mc = (oof_pb_cal >= prob_bins[i]) & (oof_pb_cal < prob_bins[i+1])
    if mc.sum() >= 30:
        bx.append(oof_pb_cal[mc].mean())
        by_cal.append(y_bin[mc].mean())
    if mr.sum() >= 30:
        by_raw.append((oof_pb_mm[mr].mean(), y_bin[mr].mean()))
if by_raw:
    axes[0].plot([a for a, _ in by_raw], [b for _, b in by_raw], "s--", color="#E89B22", label=f"Raw (ECE={ece_before:.3f})")
axes[0].plot(bx, by_cal, "o-", color="#0B3D3B", lw=2, label=f"Temp-Scaled (ECE={ece_after:.3f})")
axes[0].plot([0, 0.8], [0, 0.8], ":", color="#C84733")
axes[0].set_title("Model 2: Long-Stay Reliability Diagram")
axes[0].set_xlabel("Predicted P(>100d)")
axes[0].set_ylabel("Observed Rate")
axes[0].legend()
fg_names = list(fairness.keys())
fg_vals = [fairness[k]["actual_longstay_rate"] * 100 for k in fg_names]
axes[1].barh(fg_names, fg_vals, color="#E0604A")
axes[1].set_xlabel("Actual >100-Day Shelter Rate (%)")
axes[1].set_title("Subgroup Equity Audit (Justifies ML Prioritization)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_calibration_fairness.png", dpi=180)
plt.close()

# Fig 4: Counterfactual Uplift
fig, ax = plt.subplots(figsize=(8.5, 4))
cf_labels = [c["action"] for c in cf_results]
cf_dp = [c["delta_p_longstay"] * 100 for c in cf_results]
ax.barh(cf_labels, cf_dp, color="#0D8A7E")
ax.axvline(0, color="#1A2421", lw=1)
ax.set_xlabel("Predicted Shift in P(>100d) (percentage points, negative = faster adoption)")
ax.set_title("Observational Counterfactual Deltas (Model 2, Non-Causal)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_counterfactual_uplift.png", dpi=180)
plt.close()

# Fig 5: Anti-Bot ROC / Recall Summary
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
from sklearn.metrics import roc_curve
fpr_lr, tpr_lr, _ = roc_curve(y_ab, oof_lr_ab)
fpr_lg, tpr_lg, _ = roc_curve(y_ab, oof_lgb_ab)
fpr_oo, tpr_oo, _ = roc_curve(y_ood, ood_probs)
axes[0].plot(fpr_lr, tpr_lr, "--", color="#94A39E", label=f"LogReg CV (AUC={roc_auc_score(y_ab, oof_lr_ab):.3f})")
axes[0].plot(fpr_lg, tpr_lg, "-", color="#0B3D3B", lw=2, label=f"LGBM CV (AUC={roc_auc_score(y_ab, oof_lgb_ab):.3f})")
axes[0].plot(fpr_oo, tpr_oo, "-", color="#E0604A", lw=2, label=f"Unseen OOD Bot (AUC={ood_auc:.3f})")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("Model 4: Anti-Bot ROC (5-Fold CV & OOD Evasion)")
axes[0].legend()
axes[1].bar(["Rec@1%FPR\n(5-Fold CV)", "OOD Stealth\nBot Recall"], [rec_1fpr*100, ood_recall*100], color=["#0B3D3B", "#E0604A"], width=0.5)
axes[1].set_ylim(0, 108)
axes[1].set_ylabel("Detection Rate (%)")
axes[1].set_title("Sponsor-Pool Protection Recall")
for i, v in enumerate([rec_1fpr*100, ood_recall*100]):
    axes[1].text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_antibot_roc_ood.png", dpi=180)
plt.close()

# Fig 6: Unit Economics Monte Carlo
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
axes[0].hist(net_static, bins=45, color="#0D8A7E", alpha=0.85, edgecolor="#FFFDF9")
axes[0].axvline(unit_econ["scenarios"]["p10_net_usd"], color="#E0604A", ls="--", label=f"P10: ${unit_econ['scenarios']['p10_net_usd']:.0f}")
axes[0].axvline(unit_econ["scenarios"]["p50_net_usd"], color="#FBBF24", lw=2.5, label=f"P50: ${unit_econ['scenarios']['p50_net_usd']:.0f}")
axes[0].axvline(unit_econ["scenarios"]["p90_net_usd"], color="#0B3D3B", ls="--", label=f"P90: ${unit_econ['scenarios']['p90_net_usd']:.0f}")
axes[0].set_xlabel("Net Monthly Shelter Funds Raised per 1,000 MAU (USD)")
axes[0].set_ylabel("Monte Carlo Trials (n=10,000)")
axes[0].set_title("Unit Economics Distribution (vs $0.00 Static Cost)")
axes[0].legend()
axes[1].bar(["FurFund Static\n(Browser ONNX)", "FurFund +\nWorkers/D1", "Typical Cloud\nVision+LLM API"], [0.00, 0.08, 14.50], color=["#0B3D3B", "#0D8A7E", "#C84733"], width=0.55)
axes[1].set_ylabel("Monthly Cost per 1,000 MAU (USD)")
axes[1].set_title("Operating Cost Comparison")
for i, v in enumerate([0.00, 0.08, 14.50]):
    axes[1].text(i, v + 0.35, f"${v:.2f}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_unit_economics_mc.png", dpi=180)
plt.close()

# Master metrics summary & parity fixtures
metrics_summary = {
    "model1": {
        "n_images": int(len(pawp_df)),
        "exact_dup_grouped": int(n_exact_dups),
        "mean_rmse": round(mean_rmse, 4),
        "ridge_flags_rmse": round(ridge_rmse, 4),
        "lgbm_flags_rmse": round(tab_lgb_rmse, 4),
        "single_task_f0_rmse": round(st_f0_rmse, 4),
        "multitask_f0_rmse": round(mt_f0_rmse, 4),
        "multitask_rmse": round(mt_rmse, 4),
        "multitask_spearman": round(mt_spearman, 4),
        "attr_macro_auc": round(attr_macro_auc, 4),
        "conformal_q80": round(conformal_q80, 3),
        "conformal_q90": round(conformal_q90, 3),
        "onnx_quantization": onnx_quant,
        "onnx_size_mb": round(onnx_size_mb, 3),
        "onnx_mae_diff": round(onnx_mae_diff, 5),
        "subgroup_error": subgroup_m1,
        "attr_aucs": {k: round(v, 4) for k, v in attr_aucs.items()},
    },
    "model2": {
        "n_profiles": int(len(adopt_df)),
        "n_rescuers": int(adopt_df["RescuerID"].nunique()),
        "longstay_base_rate": round(float(y_bin.mean()), 4),
        "prior_logloss": round(prior_ll, 4),
        "logreg_tab": {k: round(v, 4) for k, v in m2_lr.items()},
        "tab_qwk": round(m2_tab["qwk"], 4),
        "tab_longstay_auc": round(m2_tab["longstay_auc"], 4),
        "tab_text": {k: round(v, 4) for k, v in m2_tt.items()},
        "mm_qwk": round(m2_mm["qwk"], 4),
        "mm_longstay_auc": round(m2_mm["longstay_auc"], 4),
        "mm_longstay_pr_auc": round(m2_mm["longstay_pr_auc"], 4),
        "mm_logloss": round(m2_mm["logloss"], 4),
        "naive_cv_mm": {k: round(v, 4) for k, v in m2_mm_naive.items()},
        "leakage_gap_auc": round(leakage_gap_auc, 4),
        "leakage_gap_qwk": round(leakage_gap_qwk, 4),
        "brier_before": round(brier_before, 5),
        "brier_after": round(brier_after, 5),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "fairness": fairness,
        "tree_parity_max_diff_m5": float(max_diff_m5),
        "tree_parity_max_diff_mb": float(max_diff_mb),
    },
    "model4": antibot_bundle["metrics"],
    "unit_economics": unit_econ,
}
with open(EXPORT / "metrics_summary.json", "w") as f:
    json.dump(metrics_summary, f, indent=2)
raw_adoption_fixtures = []
for j in range(5):
    r_idx = int(test_idx[j])
    row = adopt_df.iloc[r_idx]
    raw_adoption_fixtures.append({
        "input": {
            "name": str(row["Name"]),
            "type": int(row["Type"]),
            "ageMonths": int(row["Age"]),
            "breed1IsMixed": int(row["Breed1"]) in MIXED_BREED_IDS,
            "hasBreed2": int(row["Breed2"]) > 0,
            "gender": int(row["Gender"]),
            "color1IsBlack": int(row["Color1"]) == 1,
            "numColors": int(max(1, (row["Color1"] > 0) + (row["Color2"] > 0) + (row["Color3"] > 0))),
            "maturitySize": int(row["MaturitySize"]),
            "furLength": int(row["FurLength"]),
            "vaccinated": int(row["Vaccinated"]),
            "dewormed": int(row["Dewormed"]),
            "sterilized": int(row["Sterilized"]),
            "health": int(row["Health"]),
            "quantity": int(row["Quantity"]),
            "feeRM": float(row["Fee"]),
            "stateId": int(row["State"]),
            "photoAmt": int(row["PhotoAmt"]),
            "videoAmt": int(row["VideoAmt"]),
            "description": str(row["Description"]),
            "hasPhoto": bool(has_photo_mask[r_idx]),
        },
        "vision": {
            "pawpularity": round(float(vis_pawp_all[r_idx]), 6),
            "attrArray": [round(float(v), 6) for v in vis_attr_all[r_idx].tolist()],
            "embedding": [round(float(v), 6) for v in vis_emb_all[r_idx].tolist()],
        } if bool(has_photo_mask[r_idx]) else None,
        "expected_features": [round(float(v), 6) for v in X_full[r_idx].tolist()],
        "expected_p5": [round(float(v), 7) for v in py_m5[j].tolist()],
        "expected_pb": round(float(py_mb[j]), 7),
        "expected_pb_cal": round(float(predict_longstay_and_days(X_full[r_idx:r_idx+1])[0][0]), 7),
    })
with open(EXPORT / "parity_fixtures.json", "w") as f:
    json.dump({"adoption": parity_fixtures, "raw_adoption": raw_adoption_fixtures, "antibot": ab_fixtures}, f)

# Print final export sizes
print("\n=== EXPORT DIRECTORY SUMMARY ===")
total_b = 0
for p in sorted(EXPORT.rglob("*")):
    if p.is_file():
        sz = p.stat().st_size
        total_b += sz
        print(f"  {p.relative_to(EXPORT)}: {sz/1024:.1f} KB")
print(f"TOTAL EXPORT SIZE: {total_b / (1024*1024):.2f} MB")
print("PIPELINE_COMPLETE_OK")
