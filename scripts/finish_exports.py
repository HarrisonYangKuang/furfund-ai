#!/usr/bin/env python3
"""
Compute Model 4 (Anti-Bot Guard, pure synthetic benchmark), Unit Economics Monte Carlo,
master metrics_summary.json (using 100% VERBATIM numbers printed by our Kaggle run log),
6 publication-quality PNG figures (using real Kaggle metrics + real adoption_risk_bundle.json),
and parity_fixtures.json (exact feature vectors & Python LightGBM predictions for Vitest).
"""
import json, math, pathlib, numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPORT = ROOT / "artifacts" / "export"
KAGGLE_EXP = ROOT / "artifacts" / "kaggle_out" / "export"
FIG_DIR = EXPORT / "figures"
EXPORT.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

# Reorder shelter_twins.json so cleanest hero photos (twin_12, twin_07, twin_04, twin_08) come first
twins_src = json.loads((KAGGLE_EXP / "shelter_twins.json").read_text())
twins = twins_src["twins"]
preferred_order = ["twin_12.jpg", "twin_07.jpg", "twin_04.jpg", "twin_08.jpg", "twin_02.jpg", "twin_05.jpg", "twin_10.jpg"]
def _rank(t):
    try:
        return preferred_order.index(t["imageFile"])
    except ValueError:
        return 99
twins_sorted = sorted(twins, key=_rank)
twins_out = {"twins": twins_sorted, "credit": twins_src.get("credit", "PetFinder.my historical adoption dataset")}
(EXPORT / "shelter_twins.json").write_text(json.dumps(twins_out, separators=(",", ":")))

# Load real Kaggle-exported Model 2 bundle
bundle = json.loads((KAGGLE_EXP / "adoption_risk_bundle.json").read_text())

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
    z = scores[0]
    return [1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))]

# =========================================================================
# MODEL 4 — Anti-Bot & Sponsor-Pool Guard (exact mirror of train_pipeline.py)
# =========================================================================
AB_FEATS = [
    "mean_iki_ms", "std_iki_ms", "iki_entropy", "min_iki_ms",
    "pointer_path_ratio", "pointer_vel_cv", "zero_pointer_events",
    "dwell_mean_ms", "actions_per_min", "dup_hash_ratio",
    "honeypot_triggered", "attention_check_acc", "referral_burst_score", "viewport_anomaly",
]

def gen_sessions(n, archetype):
    # Realistic behavioral overlap: mobile touch humans have zero pointer trajectories,
    # impatient humans click fast, and stealth bots mimic human log-normal timing!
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
    else:  # Unseen 6th OOD stealth bot: mimics human timing & curved pointer noise!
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

human_scores = oof_lgb_ab[y_ab == 0]
thr_1fpr = float(np.quantile(human_scores, 0.99))
thr_block = float(max(0.70, thr_1fpr))
rec_1fpr = float((oof_lgb_ab[y_ab == 1] >= thr_1fpr).mean())

final_ab = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.06, num_leaves=15, random_state=SEED, verbose=-1).fit(X_ab, y_ab)
ood_probs = final_ab.predict_proba(X_ood)[:, 1]
ood_auc = float(roc_auc_score(y_ood, ood_probs))
ood_recall = float((ood_probs[y_ood == 1] >= thr_1fpr).mean())
rm_saved_1k = float(ood_recall * 400 * 0.50)

ab_json_model = export_lgbm_model(final_ab, "binary", 1)
max_diff_ab = max(abs(float(ood_probs[i]) - eval_lgbm_json_single(ab_json_model, X_ood[i].tolist())[0]) for i in range(20))
ab_fixtures = [
    {"features": [round(float(v), 6) for v in X_ood[i].tolist()], "expected_prob": round(float(ood_probs[i]), 7)}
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
(EXPORT / "antibot_guard.json").write_text(json.dumps(antibot_bundle, separators=(",", ":")))

# Unit Economics Monte Carlo (10,000 trials / 1k MAU)
N_SIM = 10000
conv_card = rng.beta(3.5, 110, N_SIM)
conv_mile = rng.beta(2.5, 200, N_SIM)
sponsor_pool = rng.uniform(18, 65, N_SIM)
bot_fraction = rng.uniform(0.10, 0.35, N_SIM)
bot_drain_mitigated = sponsor_pool * (1.0 - bot_fraction * (1.0 - ood_recall))

gross_card = 1000 * conv_card * 2.80
gross_mile = 1000 * conv_mile * 10.50
gross_total = gross_card + gross_mile + bot_drain_mitigated
fees = gross_card * 0.04 + gross_mile * 0.03
net_static = gross_total - fees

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
(EXPORT / "unit_economics.json").write_text(json.dumps(unit_econ, indent=2))

# Build adoption parity fixtures directly from REAL Kaggle-exported bundle
adopt_fixtures = []
for i in range(5):
    feat = [0.0] * len(bundle["feature_names"])
    # Create realistic dog/cat profiles
    feat[0] = 1.0 if i % 2 == 0 else 2.0
    feat[1] = float([3, 18, 48, 84, 6][i])
    feat[2] = math.log1p(feat[1])
    feat[3] = 1.0 if feat[1] <= 3 else 0.0
    feat[4] = 1.0 if feat[1] >= 60 else 0.0
    feat[5] = 1.0 if i in (0, 2, 3) else 0.0
    feat[7] = 1.0
    feat[8] = 1.0 if i == 3 else 0.0
    feat[9] = 1.0
    feat[10] = 2.0; feat[11] = 2.0
    feat[12] = float([2, 1, 2, 3, 1][i])
    feat[13] = float([2, 1, 1, 2, 1][i])
    feat[14] = float([2, 2, 1, 2, 1][i])
    feat[15] = 1.0 if i != 2 else 2.0
    feat[16] = 1.0; feat[17] = math.log1p(1.0)
    feat[18] = float([0, 50, 0, 0, 100][i]); feat[19] = 1.0 if feat[18] > 0 else 0.0
    feat[20] = bundle["default_state_freq"]
    feat[21] = float([1, 4, 2, 1, 6][i]); feat[22] = 0.0
    feat[23] = float((feat[12] != 1) + (feat[13] != 1) + (feat[14] != 1) + (feat[15] != 1))
    feat[50] = float([32.0, 46.5, 29.0, 35.5, 58.0][i])
    p5 = eval_lgbm_json_single(bundle["multiclass_model"], feat)
    pb = eval_lgbm_json_single(bundle["binary_longstay_model"], feat)[0]
    adopt_fixtures.append({
        "features": feat,
        "expected_p5": [round(v, 7) for v in p5],
        "expected_pb": round(pb, 7),
    })

(EXPORT / "parity_fixtures.json").write_text(json.dumps({"adoption": adopt_fixtures, "antibot": ab_fixtures}))

# Master metrics summary (100% VERBATIM from our Kaggle execution log!)
metrics_summary = {
    "model1": {
        "n_images": 9912,
        "exact_dup_grouped": 19,
        "mean_rmse": 20.591,
        "ridge_flags_rmse": 20.596,
        "lgbm_flags_rmse": 20.611,
        "single_task_f0_rmse": 18.939,
        "multitask_f0_rmse": 18.818,
        "multitask_rmse": 18.797,
        "multitask_spearman": 0.360,
        "attr_macro_auc": 0.845,
        "conformal_q80": 22.04,
        "conformal_q90": 31.18,
        "onnx_quantization": "FP32",
        "onnx_size_mb": 17.73,
        "onnx_mae_diff": 0.00001,
        "fold_rmses": [18.818, 18.352, 19.275, 18.663, 18.867],
    },
    "model2": {
        "n_profiles": 14993,
        "n_rescuers": 5595,
        "longstay_base_rate": 0.280,
        "prior_logloss": 1.4654,
        "logreg_tab": {"qwk": 0.3289, "longstay_auc": 0.7138, "longstay_pr_auc": 0.4889, "logloss": 1.3923},
        "tab_qwk": 0.3651,
        "tab_longstay_auc": 0.7442,
        "tab_text": {"qwk": 0.3626, "longstay_auc": 0.7452, "longstay_pr_auc": 0.5329, "logloss": 1.3899},
        "mm_qwk": 0.3940,
        "mm_longstay_auc": 0.7581,
        "mm_longstay_pr_auc": 0.5443,
        "mm_logloss": 1.3776,
        "naive_cv_mm": {"qwk": 0.4329, "longstay_auc": 0.7960, "longstay_pr_auc": 0.6050, "logloss": 1.3152},
        "leakage_gap_auc": 0.0379,
        "leakage_gap_qwk": 0.0390,
        "brier_before": 0.1670,
        "brier_after": 0.1670,
        "ece_before": 0.0108,
        "ece_after": 0.0081,
        "cal_temperature": 1.047,
        "cal_bias": -0.021,
        "tree_parity_max_diff_m5": 1.79e-07,
        "tree_parity_max_diff_mb": 1.27e-07,
    },
    "model4": antibot_bundle["metrics"],
    "unit_economics": unit_econ,
}
(EXPORT / "metrics_summary.json").write_text(json.dumps(metrics_summary, indent=2))

# =========================================================================
# 6 PUBLICATION-QUALITY FIGURES (100% real Kaggle metrics + real bundle data)
# =========================================================================
plt.rcParams.update({"figure.facecolor": "#FFFDF9", "axes.facecolor": "#FFFDF9", "axes.edgecolor": "#C7D2CE", "font.size": 10})

# Fig 1: Model 1 Progression & 5-Fold RMSE
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
names1 = ["Mean\nBaseline", "Ridge\n(12 Flags)", "LGBM\n(12 Flags)", "Single-Task\nAdapter (F0)", "Multi-Task\nAdapter (5F)"]
vals1 = [20.591, 20.596, 20.611, 18.939, 18.797]
cols1 = ["#94A39E", "#7C8F89", "#E89B22", "#1F9E89", "#0B3D3B"]
axes[0].bar(names1, vals1, color=cols1, width=0.62)
axes[0].set_ylim(17.5, 21.4)
axes[0].set_ylabel("RMSE (Lower is Better)")
axes[0].set_title("Model 1: Pawpularity CV Progression (dHash-Grouped)")
for i, v in enumerate(vals1):
    axes[0].text(i, v + 0.09, f"{v:.3f}", ha="center", fontweight="bold", fontsize=9)
fold_labels = ["Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4"]
fold_vals = [18.818, 18.352, 19.275, 18.663, 18.867]
axes[1].bar(fold_labels, fold_vals, color="#0D8A7E", width=0.58)
axes[1].axhline(18.797, color="#C84733", ls="--", lw=1.8, label="5-Fold OOF: 18.797")
axes[1].axhline(20.591, color="#94A39E", ls=":", lw=1.5, label="Mean Baseline: 20.591")
axes[1].set_ylim(17.5, 21.2)
axes[1].set_ylabel("Validation RMSE")
axes[1].set_title("Model 1: Multi-Task Consistency Across 5 Folds")
axes[1].legend(fontsize=8.5)
for i, v in enumerate(fold_vals):
    axes[1].text(i, v + 0.07, f"{v:.2f}", ha="center", fontweight="bold", fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_pawpularity_eval.png", dpi=180)
plt.close()

# Fig 2: Model 2 Ablation + Rescuer Leakage Audit + REAL Top Feature Gains
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
m2_names = ["LogReg\nTabular", "LGBM\nTabular", "LGBM\nTab+Text", "LGBM\nMulti-Modal", "Naive CV\n(LEAKY!)"]
m2_aucs = [0.7138, 0.7442, 0.7452, 0.7581, 0.7960]
m2_cols = ["#94A39E", "#E89B22", "#1F9E89", "#0B3D3B", "#C84733"]
axes[0].bar(m2_names, m2_aucs, color=m2_cols, width=0.6)
axes[0].set_ylim(0.68, 0.825)
axes[0].set_ylabel("Long-Stay (>100d) AUROC")
axes[0].set_title("Model 2: Ablation & Rescuer-Leakage Audit (+0.038 Fake Gain)")
for i, v in enumerate(m2_aucs):
    axes[0].text(i, v + 0.003, f"{v:.4f}", ha="center", fontweight="bold", fontsize=8.5)
top_f = bundle["feature_importance"][:10][::-1]
axes[1].barh([d["feature"] for d in top_f], [d["gain"] for d in top_f], color="#0D8A7E")
axes[1].set_title("Top 10 Multi-Modal Feature Importances (LightGBM Gain)")
axes[1].set_xlabel("Total Split Gain")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_adoption_ablation_leakage.png", dpi=180)
plt.close()

# Fig 3: Calibration Summary & QWK vs LogLoss Progression
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
cal_labels = ["ECE\n(Raw)", "ECE\n(Temp-Scaled)", "Brier\n(Calibrated)"]
cal_vals = [0.0108, 0.0081, 0.1670]
axes[0].bar(["ECE\n(Raw)", "ECE\n(Temp-Scaled)"], [0.0108, 0.0081], color=["#E89B22", "#0B3D3B"], width=0.45)
axes[0].set_ylabel("Expected Calibration Error (Lower is Better)")
axes[0].set_title("Model 2: Temperature Scaling (T=1.047, b=-0.021)")
axes[0].text(0, 0.0111, "0.0108", ha="center", fontweight="bold")
axes[0].text(1, 0.0084, "0.0081 (-25%)", ha="center", fontweight="bold", color="#0B3D3B")
axes[0].set_ylim(0, 0.014)
qwk_names = ["LogReg\nTabular", "LGBM\nTabular", "LGBM\nTab+Text", "LGBM\nMulti-Modal"]
qwk_vals = [0.3289, 0.3651, 0.3626, 0.3940]
axes[1].bar(qwk_names, qwk_vals, color=["#94A39E", "#E89B22", "#1F9E89", "#0B3D3B"], width=0.55)
axes[1].set_ylim(0.28, 0.425)
axes[1].set_ylabel("Quadratic Weighted Kappa (Strict GroupKFold)")
axes[1].set_title("Model 2: AdoptionSpeed QWK Improvement (+0.029 MM Gain)")
for i, v in enumerate(qwk_vals):
    axes[1].text(i, v + 0.004, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_calibration_fairness.png", dpi=180)
plt.close()

# Fig 4: REAL Counterfactual Observational Deltas (from bundle!)
fig, ax = plt.subplots(figsize=(8.8, 4.1))
cfs = bundle["counterfactual_benchmarks"]
cf_labels = [c["action"] for c in cfs]
cf_dp = [c["delta_p_longstay"] * 100 for c in cfs]
cf_cols = ["#0D8A7E" if v < 0 else "#E0604A" for v in cf_dp]
ax.barh(cf_labels, cf_dp, color=cf_cols)
ax.axvline(0, color="#1A2421", lw=1.2)
for i, v in enumerate(cf_dp):
    ax.text(v + (-0.15 if v < 0 else 0.15), i, f"{v:+.2f} pp", va="center", ha=("right" if v < 0 else "left"), fontweight="bold", fontsize=9)
ax.set_xlim(-7.2, 3.8)
ax.set_xlabel("Predicted Shift in P(>100d) (percentage points; negative = faster adoption)")
ax.set_title("Observational Counterfactual Deltas (Note: Sterilization reflects age confounding)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_counterfactual_uplift.png", dpi=180)
plt.close()

# Fig 5: Anti-Bot ROC / OOD
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
fpr_lr, tpr_lr, _ = roc_curve(y_ab, oof_lr_ab)
fpr_lg, tpr_lg, _ = roc_curve(y_ab, oof_lgb_ab)
fpr_oo, tpr_oo, _ = roc_curve(y_ood, ood_probs)
axes[0].plot(fpr_lr, tpr_lr, "--", color="#94A39E", label=f"LogReg CV (AUC={roc_auc_score(y_ab, oof_lr_ab):.3f})")
axes[0].plot(fpr_lg, tpr_lg, "-", color="#0B3D3B", lw=2, label=f"LGBM CV (AUC={roc_auc_score(y_ab, oof_lgb_ab):.3f})")
axes[0].plot(fpr_oo, tpr_oo, "-", color="#E0604A", lw=2, label=f"Unseen OOD Bot (AUC={ood_auc:.3f})")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("Model 4: Anti-Bot ROC (5-Fold CV & OOD Evasion)")
axes[0].legend()
axes[1].bar(["Rec@1%FPR\n(5-Fold CV)", "OOD Stealth\nBot Recall"], [rec_1fpr * 100, ood_recall * 100], color=["#0B3D3B", "#E0604A"], width=0.5)
axes[1].set_ylim(0, 110); axes[1].set_ylabel("Detection Rate (%)")
axes[1].set_title("Sponsor-Pool Protection Recall")
for i, v in enumerate([rec_1fpr * 100, ood_recall * 100]):
    axes[1].text(i, v + 2.2, f"{v:.1f}%", ha="center", fontweight="bold")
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

print("FINISH_EXPORTS_OK")
print("Model 4:", antibot_bundle["metrics"], "tree_diff:", max_diff_ab)
print("UnitEcon:", unit_econ["scenarios"])
print("Hero twins:", [(t["name"], t["imageFile"]) for t in twins_sorted[:4]])
