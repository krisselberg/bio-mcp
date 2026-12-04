"""
Multi-species bioacoustic conformal prediction benchmark (synthetic + zebra finches + Egyptian fruit bats + Project CETI sperm whales).
Writes `results/bio_conformal_results.json`.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from bio_mcp.conformal import (
    call_mondrian_sets,
    clustered_conformal_sets,
    evaluate_conformal_sets,
    fit_temperature,
    marginal_scp_sets,
    mondrian_hcp_sets,
    probs_to_logits,
    safe_softmax,
    subsampled_cluster_mcp_sets,
    support_pooled_hcp_sets,
    temperature_scaled_sets,
    true_cluster_cv_plus_sets,
    uncalibrated_sets,
)
from bio_mcp.data_loaders import BAT_CONTEXT_NAMES, load_clean_zebra_finches

OUT_DIR = f"{BASE}/results"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_METHODS = [
    "uncalibrated_softmax",
    "temperature_scaling",
    "marginal_scp",
    "call_mondrian_cp",
    "clustered_conformal",
    "mondrian_hcp",
    "support_pooled_hcp",
    "subsampled_cluster_mcp",
]


def _summ(vals: list[float]) -> dict:
    arr = np.asarray([v for v in vals if v is not None and not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": None, "sd": None, "se": None, "ci95_lo": None, "ci95_hi": None, "n": 0}
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = sd / np.sqrt(len(arr))
    return {
        "mean": round(m, 4),
        "sd": round(sd, 4),
        "se": round(se, 4),
        "ci95_lo": round(max(0.0, m - 1.96 * se), 4),
        "ci95_hi": round(m + 1.96 * se, 4),
        "n": int(len(arr)),
    }


def _agg_eval_list(evals: list[dict], class_names: list[str]) -> dict:
    scalar_keys = [
        "base_top1_acc",
        "call_marginal_cov",
        "ind_marginal_cov",
        "macro_class_call_cov",
        "macro_class_ind_cov",
        "worst_class_call_cov",
        "worst_class_ind_cov",
        "avg_set_size",
        "ind_avg_set_size",
        "singleton_rate",
        "abstention_rate",
        "empty_rate",
        "singleton_acc",
    ]
    out = {k: _summ([e[k] for e in evals]) for k in scalar_keys}
    K = len(class_names)
    out["per_class_ind_cov"] = {class_names[k]: _summ([e["per_class_ind_cov"][k] for e in evals]) for k in range(K)}
    out["per_class_call_cov"] = {class_names[k]: _summ([e["per_class_call_cov"][k] for e in evals]) for k in range(K)}
    out["per_class_size"] = {class_names[k]: _summ([e["per_class_size"][k] for e in evals]) for k in range(K)}

    # Worst-class expected coverage + its exact standard error & class name
    ind_pairs = [(c, out["per_class_ind_cov"][c]) for c in class_names if out["per_class_ind_cov"][c]["mean"] is not None]
    if ind_pairs:
        wc_name, wc_stat = min(ind_pairs, key=lambda kv: kv[1]["mean"])
        out["worst_class_expected_ind_cov"] = wc_stat["mean"]
        out["worst_class_expected_ind_se"] = wc_stat["se"]
        out["worst_class_expected_ind_name"] = wc_name
    else:
        out["worst_class_expected_ind_cov"] = None
        out["worst_class_expected_ind_se"] = None
        out["worst_class_expected_ind_name"] = None

    call_pairs = [(c, out["per_class_call_cov"][c]) for c in class_names if out["per_class_call_cov"][c]["mean"] is not None]
    if call_pairs:
        wc_c_name, wc_c_stat = min(call_pairs, key=lambda kv: kv[1]["mean"])
        out["worst_class_expected_call_cov"] = wc_c_stat["mean"]
        out["worst_class_expected_call_se"] = wc_c_stat["se"]
    else:
        out["worst_class_expected_call_cov"] = None
        out["worst_class_expected_call_se"] = None
    return out


def fit_shrinkage_lda_probs(X_tr, y_tr, X_cal, X_te, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(X_tr)
    clf = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(sc.transform(X_tr), y_tr)
    p_cal = np.zeros((len(X_cal), n_classes), dtype=np.float64)
    p_te = np.zeros((len(X_te), n_classes), dtype=np.float64)
    p_cal[:, clf.classes_] = clf.predict_proba(sc.transform(X_cal))
    p_te[:, clf.classes_] = clf.predict_proba(sc.transform(X_te))
    p_cal = np.clip(p_cal, 1e-7, 1.0); p_cal /= p_cal.sum(1, keepdims=True)
    p_te = np.clip(p_te, 1e-7, 1.0); p_te /= p_te.sum(1, keepdims=True)
    return p_cal, p_te


def fit_temp_scaled_lda_probs(X_tr, y_tr, X_cal, X_te, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Shrinkage LDA with internal train-split temperature scaling (zero calibration/test leakage)."""
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y_tr))
    n_val = max(len(y_tr) // 5, n_classes * 2)
    i_sub, i_val = idx[n_val:], idx[:n_val]
    if len(np.unique(y_tr[i_sub])) < n_classes:
        return fit_shrinkage_lda_probs(X_tr, y_tr, X_cal, X_te, n_classes)
    p_val, _ = fit_shrinkage_lda_probs(X_tr[i_sub], y_tr[i_sub], X_tr[i_val], X_tr[i_val], n_classes)
    T = fit_temperature(p_val, y_tr[i_val])
    p_cal, p_te = fit_shrinkage_lda_probs(X_tr, y_tr, X_cal, X_te, n_classes)
    p_cal = safe_softmax(probs_to_logits(p_cal), temp=T)
    p_te = safe_softmax(probs_to_logits(p_te), temp=T)
    return p_cal, p_te


def fit_logistic_probs(X_tr, y_tr, X_cal, X_te, n_classes: int, C: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X_tr), y_tr)
    p_cal = np.zeros((len(X_cal), n_classes), dtype=np.float64)
    p_te = np.zeros((len(X_te), n_classes), dtype=np.float64)
    p_cal[:, clf.classes_] = clf.predict_proba(sc.transform(X_cal))
    p_te[:, clf.classes_] = clf.predict_proba(sc.transform(X_te))
    p_cal = np.clip(p_cal, 1e-7, 1.0); p_cal /= p_cal.sum(1, keepdims=True)
    p_te = np.clip(p_te, 1e-7, 1.0); p_te /= p_te.sum(1, keepdims=True)
    return p_cal, p_te


def evaluate_all_methods(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    g_cal: np.ndarray,
    p_te: np.ndarray,
    y_te: np.ndarray,
    g_te: np.ndarray,
    n_classes: int,
    alpha: float,
    score_type: str = "lac",
    seed: int = 0,
) -> tuple[dict, np.ndarray, np.ndarray]:
    s_unc = uncalibrated_sets(p_te, alpha)
    s_tmp, _ = temperature_scaled_sets(p_cal, y_cal, p_te, alpha)
    s_mar, _ = marginal_scp_sets(p_cal, y_cal, p_te, alpha, score_type=score_type, seed=seed)
    s_cal, _ = call_mondrian_sets(p_cal, y_cal, p_te, n_classes, alpha, score_type=score_type, seed=seed + 1000)
    s_clu, _ = clustered_conformal_sets(p_cal, y_cal, p_te, n_classes, alpha, score_type=score_type, seed=seed + 1500)
    s_hcp, q_hcp, m_hcp = mondrian_hcp_sets(p_cal, y_cal, g_cal, p_te, n_classes, alpha, score_type=score_type, seed=seed + 2000)
    s_sp, _, _ = support_pooled_hcp_sets(p_cal, y_cal, g_cal, p_te, n_classes, alpha, score_type=score_type, seed=seed + 2500)
    s_sub, _, _ = subsampled_cluster_mcp_sets(p_cal, y_cal, g_cal, p_te, n_classes, alpha, score_type=score_type, seed=seed + 3000)

    ev = {
        "uncalibrated_softmax": evaluate_conformal_sets(s_unc, y_te, g_te, p_te, n_classes, alpha),
        "temperature_scaling": evaluate_conformal_sets(s_tmp, y_te, g_te, p_te, n_classes, alpha),
        "marginal_scp": evaluate_conformal_sets(s_mar, y_te, g_te, p_te, n_classes, alpha),
        "call_mondrian_cp": evaluate_conformal_sets(s_cal, y_te, g_te, p_te, n_classes, alpha),
        "clustered_conformal": evaluate_conformal_sets(s_clu, y_te, g_te, p_te, n_classes, alpha),
        "mondrian_hcp": evaluate_conformal_sets(s_hcp, y_te, g_te, p_te, n_classes, alpha),
        "support_pooled_hcp": evaluate_conformal_sets(s_sp, y_te, g_te, p_te, n_classes, alpha),
        "subsampled_cluster_mcp": evaluate_conformal_sets(s_sub, y_te, g_te, p_te, n_classes, alpha),
    }
    return ev, m_hcp.astype(np.float64), np.isinf(q_hcp).astype(np.float64)


# ======================================================================================
# BENCHMARK 0A & 0B: SYNTHETIC CLUSTER-DOMINANCE (EASY-LOUD & HARD-LOUD EMITTERS)
# ======================================================================================

def _sim_clustered_individuals(n_ind: int, g_offset: int, rng: np.random.Generator, loud_mode: str = "easy"):
    K = 4
    probs_l, y_l, g_l = [], [], []
    class_base_n = [12, 5, 2, 1]
    class_diff_range = [(0.05, 0.25), (0.08, 0.35), (0.15, 0.55), (0.20, 0.65)]
    for g in range(n_ind):
        is_loud = rng.random() < 0.08
        for k in range(K):
            if k >= 2 and rng.random() > 0.65:
                continue
            if is_loud:
                n_calls = int(class_base_n[k] * rng.integers(12, 25))
                mu_err = 0.04 if loud_mode == "easy" else 0.72
            else:
                n_calls = max(1, int(rng.poisson(class_base_n[k]) + 1))
                lo, hi = class_diff_range[k]
                mu_err = float(rng.uniform(lo, hi))
            is_err = rng.random(n_calls) < mu_err
            p_mat = np.zeros((n_calls, K), dtype=np.float64)
            other_cols = [c for c in range(K) if c != k]
            for ci in range(n_calls):
                if not is_err[ci]:
                    p_k = float(rng.uniform(0.75, 0.98))
                    ow = rng.dirichlet(np.ones(K - 1))
                    p_mat[ci, k] = p_k
                    for oi, oc in enumerate(other_cols):
                        p_mat[ci, oc] = (1.0 - p_k) * ow[oi]
                else:
                    wrong_c = int(rng.choice(other_cols))
                    p_w = float(rng.uniform(0.65, 0.94))
                    p_k = float(rng.uniform(0.01, min(0.22, 1.0 - p_w - 0.01)))
                    rem = max(1e-6, 1.0 - p_w - p_k)
                    p_mat[ci, wrong_c] = p_w
                    p_mat[ci, k] = p_k
                    left = [c for c in other_cols if c != wrong_c]
                    ow = rng.dirichlet(np.ones(len(left)))
                    for oi, oc in enumerate(left):
                        p_mat[ci, oc] = rem * ow[oi]
            p_mat /= p_mat.sum(axis=1, keepdims=True)
            probs_l.append(p_mat)
            y_l.append(np.full(n_calls, k, dtype=np.int64))
            g_l.append(np.full(n_calls, g_offset + g, dtype=np.int64))
    return np.vstack(probs_l), np.concatenate(y_l), np.concatenate(g_l)


def run_synthetic_suite(n_trials: int = 500, alpha: float = 0.10) -> dict:
    class_names = ["Common_A", "Common_B", "Rare_C", "Rare_D"]
    out = {}
    for label, mode in [("easy_loud_emitters", "easy"), ("hard_loud_emitters", "hard")]:
        t0 = time.time()
        evals_by_m = {m: [] for m in ALL_METHODS}
        class_totals = np.zeros(4, dtype=np.float64)
        for tr in range(n_trials):
            rng = np.random.default_rng((10000 if mode == "easy" else 30000) + tr)
            p_cal, y_cal, g_cal = _sim_clustered_individuals(40, 0, rng, loud_mode=mode)
            p_te, y_te, g_te = _sim_clustered_individuals(25, 1000, rng, loud_mode=mode)
            for k in range(4):
                class_totals[k] += float((y_cal == k).sum() + (y_te == k).sum())
            ev, _, _ = evaluate_all_methods(p_cal, y_cal, g_cal, p_te, y_te, g_te, 4, alpha, "lac", seed=tr)
            for m in ALL_METHODS:
                evals_by_m[m].append(ev[m])
        skew_ratio = round(float(class_totals.max() / max(class_totals.min(), 1.0)), 1)
        out[label] = {
            "meta": {
                "n_trials": n_trials,
                "alpha": alpha,
                "loud_mode": mode,
                "realized_class_skew_ratio": skew_ratio,
                "classes": class_names,
            },
            "methods": {m: _agg_eval_list(evals_by_m[m], class_names) for m in ALL_METHODS},
            "runtime_sec": round(time.time() - t0, 1),
        }
        print(f"\n=== BENCHMARK 0 ({label}, skew={skew_ratio}:1, {n_trials} trials, alpha={alpha}) ===")
        for m in ALL_METHODS:
            mm = out[label]["methods"][m]
            print(
                f"  {m:24s} | Ind-Marg={mm['ind_marginal_cov']['mean']:.3f} | Call-Marg={mm['call_marginal_cov']['mean']:.3f} | "
                f"MinE[Ind]={mm['worst_class_expected_ind_cov']:.3f} (se={mm['worst_class_expected_ind_se']:.3f}) | Size={mm['avg_set_size']['mean']:.2f}"
            )
    return out


# ======================================================================================
# REAL PURE-SPLIT BENCHMARKS (300 DISJOINT CLUSTER SPLITS)
# ======================================================================================

def run_real_cluster_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    class_names: list[str],
    n_train_g: int,
    n_cal_g: int,
    n_splits: int,
    alphas: list[float],
    fit_fn,
    score_types: list[str] = ("lac",),
    seed_base: int = 42,
    extra_features_fn=None,
) -> dict:
    uniq_g = np.unique(groups)
    K = len(class_names)
    res = {st: {f"alpha_{a:.2f}": {m: [] for m in ALL_METHODS} for a in alphas} for st in score_types}
    m_cnts = {f"alpha_{a:.2f}": [] for a in alphas}
    inf_fl = {f"alpha_{a:.2f}": [] for a in alphas}
    retry_fired = 0

    for sp in range(n_splits):
        rng = np.random.default_rng(seed_base + sp)
        for attempt in range(80):
            perm_g = rng.permutation(uniq_g)
            tr_g = perm_g[:n_train_g]
            cal_g = perm_g[n_train_g : n_train_g + n_cal_g]
            te_g = perm_g[n_train_g + n_cal_g :]
            m_tr = np.isin(groups, tr_g)
            m_cal = np.isin(groups, cal_g)
            m_te = np.isin(groups, te_g)
            _, tr_c = np.unique(y[m_tr], return_counts=True)
            if len(tr_c) == K and int(tr_c.min()) >= 2 and len(np.unique(y[m_te])) >= 2:
                if attempt > 0:
                    retry_fired += 1
                break

        if extra_features_fn is not None:
            p_cal, p_te = extra_features_fn(m_tr, m_cal, m_te)
        else:
            p_cal, p_te = fit_fn(X[m_tr], y[m_tr], X[m_cal], X[m_te], K)

        for st in score_types:
            for a in alphas:
                ak = f"alpha_{a:.2f}"
                ev, mc, inf_f = evaluate_all_methods(
                    p_cal, y[m_cal], groups[m_cal], p_te, y[m_te], groups[m_te],
                    K, a, score_type=st, seed=seed_base * 1000 + sp
                )
                for m in ALL_METHODS:
                    res[st][ak][m].append(ev[m])
                if st == score_types[0]:
                    m_cnts[ak].append(mc)
                    inf_fl[ak].append(inf_f)

    out = {"retry_rate": round(retry_fired / max(n_splits, 1), 4), "n_splits": int(n_splits)}
    for st in score_types:
        out[st] = {}
        for a in alphas:
            ak = f"alpha_{a:.2f}"
            mc_mat = np.vstack(m_cnts[ak])
            inf_mat = np.vstack(inf_fl[ak])
            out[st][ak] = {
                "alpha": float(a),
                "target_cov": round(1.0 - a, 4),
                "support_floor_m": int(np.ceil(1.0 / a) - 1),
                "mean_cal_clusters_per_class": {class_names[k]: round(float(mc_mat[:, k].mean()), 2) for k in range(K)},
                "refusal_inf_rate_per_class": {class_names[k]: round(float(inf_mat[:, k].mean()), 4) for k in range(K)},
                "methods": {m: _agg_eval_list(res[st][ak][m], class_names) for m in ALL_METHODS},
            }
    return out


# ======================================================================================
# TRUE HELD-OUT K-FOLD CLUSTER-CV+ (50 RANDOM DEV / HELD-OUT TEST SPLITS, ZERO LEAKAGE!)
# ======================================================================================

def run_true_heldout_cluster_cv_plus(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    class_names: list[str],
    fit_fn,
    n_test_g: int,
    alpha: float = 0.10,
    n_folds: int = 5,
    n_splits: int = 50,
    seed_base: int = 7000,
) -> dict:
    """
    TRUE Held-Out K-Fold Cluster-CV+:
    Each split reserves `n_test_g` completely unseen test clusters!
    On the remaining Dev clusters, fits K=5 GroupKFold models; every test cluster is scored
    by ALL K fold models and calibrated strictly against the K-fold OOF residuals on Dev
    (never scoring any individual with a model or calibration set that included it).
    """
    uniq_g = np.unique(groups)
    K = len(class_names)
    modes = ["marginal_cv_plus", "call_mondrian_cv_plus", "mondrian_hcp", "sub_mcp_cv_plus"]
    evals_by_m = {m: [] for m in modes}
    m_counts = []

    for sp in range(n_splits):
        rng = np.random.default_rng(seed_base + sp)
        ok = False
        for _ in range(60):
            perm_g = rng.permutation(uniq_g)
            te_g = perm_g[:n_test_g]
            dev_g = perm_g[n_test_g:]
            m_te = np.isin(groups, te_g)
            m_dev = ~m_te
            fold_map = {g: i % n_folds for i, g in enumerate(dev_g)}
            fold_dev = np.array([fold_map[g] for g in groups[m_dev]], dtype=np.int64)
            # Verify each K-1 training fold has >= 2 examples per class
            valid_folds = True
            for f in range(n_folds):
                y_tr_f = y[m_dev][fold_dev != f]
                _, c_f = np.unique(y_tr_f, return_counts=True)
                if len(c_f) < K or int(c_f.min()) < 2:
                    valid_folds = False
                    break
            if valid_folds and len(np.unique(y[m_te])) >= 2:
                ok = True
                break
        if not ok:
            continue

        X_dev, y_dev, g_dev = X[m_dev], y[m_dev], groups[m_dev]
        X_te, y_te, g_te = X[m_te], y[m_te], groups[m_te]
        oof_dev = np.zeros((len(y_dev), K), dtype=np.float64)
        fold_probs_te = []
        for f in range(n_folds):
            f_val = fold_dev == f
            f_tr = ~f_val
            p_val, p_te_f = fit_fn(X_dev[f_tr], y_dev[f_tr], X_dev[f_val], X_te, K)
            oof_dev[f_val] = p_val
            fold_probs_te.append(p_te_f)
        ens_probs_te = np.mean(fold_probs_te, axis=0)

        for m in modes:
            sets, mc = true_cluster_cv_plus_sets(
                oof_dev, y_dev, g_dev, fold_dev, fold_probs_te, K, alpha, mode=m, score_type="lac", seed=seed_base + sp
            )
            evals_by_m[m].append(evaluate_conformal_sets(sets, y_te, g_te, ens_probs_te, K, alpha))
            if m == "mondrian_hcp":
                m_counts.append(mc.astype(np.float64))

    mc_mat = np.vstack(m_counts) if m_counts else np.zeros((1, K))
    return {
        "alpha": float(alpha),
        "n_splits": int(len(evals_by_m["mondrian_hcp"])),
        "n_test_clusters": int(n_test_g),
        "mean_dev_clusters_per_class": {class_names[k]: round(float(mc_mat[:, k].mean()), 2) for k in range(K)},
        "methods": {m: _agg_eval_list(evals_by_m[m], class_names) for m in modes},
    }


def run_all():
    t0 = time.time()
    N_SPLITS = 300
    out = {"meta": {"n_real_splits": N_SPLITS, "n_synth_trials": 500, "n_cvplus_splits": 50}}

    # 0. Synthetic Suite (Easy-Loud & Hard-Loud Emitters)
    out["benchmark0_synthetic"] = run_synthetic_suite(n_trials=500, alpha=0.10)

    # 1. Real Zebra Finches (2,782 clean calls, 25 birds, 8 types)
    zf = load_clean_zebra_finches()
    print(f"\n=== BENCHMARK 1: ZEBRA FINCHES ({len(zf['Y_sem'])} calls, {zf['n_birds']} birds, {N_SPLITS} splits) ===")
    out["benchmark1_zebra_finches"] = {
        "meta": {"n_calls": int(len(zf["Y_sem"])), "n_birds": zf["n_birds"], "types": zf["types"], "split_birds": "9 train / 11 cal / 5 test"},
        "biolingual_lda": run_real_cluster_splits(zf["E_bio"], zf["Y_sem"], zf["birds"], zf["types"], 9, 11, N_SPLITS, [0.10, 0.20], fit_shrinkage_lda_probs, ["lac", "aps", "raps"], 100),
        "biolingual_logreg": run_real_cluster_splits(zf["E_bio"], zf["Y_sem"], zf["birds"], zf["types"], 9, 11, N_SPLITS, [0.10, 0.20], fit_logistic_probs, ["lac", "aps"], 100),
        "raw196d_lda": run_real_cluster_splits(zf["X196"], zf["Y_sem"], zf["birds"], zf["types"], 9, 11, N_SPLITS, [0.10, 0.20], fit_shrinkage_lda_probs, ["lac"], 100),
        "raw196d_logreg": run_real_cluster_splits(zf["X196"], zf["Y_sem"], zf["birds"], zf["types"], 9, 11, N_SPLITS, [0.10, 0.20], fit_logistic_probs, ["lac"], 100),
        "hubert_lda": run_real_cluster_splits(zf["E_hub"], zf["Y_sem"], zf["birds"], zf["types"], 9, 11, N_SPLITS, [0.20], fit_shrinkage_lda_probs, ["lac"], 100),
    }
    for m in ALL_METHODS:
        mm = out["benchmark1_zebra_finches"]["biolingual_lda"]["lac"]["alpha_0.20"]["methods"][m]
        print(f"  Finch BioL LDA (80%) {m:22s} | IndM={mm['ind_marginal_cov']['mean']:.3f} | MinE={mm['worst_class_expected_ind_cov']:.3f}±{mm['worst_class_expected_ind_se']:.3f} | Size={mm['avg_set_size']['mean']:.2f}")

    # 2. Real Egyptian Fruit Bats (6-Context 40:1 Skew + Observed Leave/Stay)
    dbat = np.load(f"{BASE}/data/yovel_bats/bats_files202_embs.npz", allow_pickle=True)
    vc = pd.Series(dbat["context"]).value_counts()
    keep_ctx = [int(c) for c in vc[vc >= 25].index.tolist() if int(c) != 0]
    ctx_names = [BAT_CONTEXT_NAMES[c] for c in keep_ctx]
    ctx_to_id = {c: i for i, c in enumerate(keep_ctx)}
    m_b = np.isin(dbat["context"], keep_ctx)
    X196_b, Ebio_b, Ehub_b = dbat["X196"][m_b].astype(np.float32), dbat["E_biolingual"][m_b].astype(np.float32), dbat["E_hubert"][m_b].astype(np.float32)
    y_ctx = np.array([ctx_to_id[c] for c in dbat["context"][m_b]], dtype=np.int64)
    em_b = dbat["emitter"][m_b]

    print(f"\n=== BENCHMARK 2A: BATS 6-CONTEXT ({len(y_ctx)} calls, {len(np.unique(em_b))} emitters, {N_SPLITS} splits) ===")
    out["benchmark2a_bats_6context"] = {
        "meta": {"n_calls": int(len(y_ctx)), "n_emitters": int(len(np.unique(em_b))), "classes": ctx_names, "split_emitters": "8 train / 10 cal / 5 test"},
        "raw196d_45khz_lda": run_real_cluster_splits(X196_b, y_ctx, em_b, ctx_names, 8, 10, N_SPLITS, [0.10, 0.20], fit_shrinkage_lda_probs, ["lac", "aps"], 200),
        "biolingual_24khz_lda": run_real_cluster_splits(Ebio_b, y_ctx, em_b, ctx_names, 8, 10, N_SPLITS, [0.20], fit_shrinkage_lda_probs, ["lac"], 200),
    }
    for m in ALL_METHODS:
        mm = out["benchmark2a_bats_6context"]["raw196d_45khz_lda"]["lac"]["alpha_0.20"]["methods"][m]
        print(f"  Bats 6-Ctx 45kHz (80%) {m:22s} | CallM={mm['call_marginal_cov']['mean']:.3f} | MinE={mm['worst_class_expected_ind_cov']:.3f}±{mm['worst_class_expected_ind_se']:.3f} | Size={mm['avg_set_size']['mean']:.2f}")

    m_a = m_b & np.isin(dbat["ad_post"], [2, 3, 4]) & np.isin(dbat["em_post"], [2, 3, 4])
    X196_a, Ebio_a, Ehub_a = dbat["X196"][m_a].astype(np.float32), dbat["E_biolingual"][m_a].astype(np.float32), dbat["E_hubert"][m_a].astype(np.float32)
    y_lv = np.isin(dbat["ad_post"][m_a], [2, 4]).astype(np.int64)
    em_a = dbat["emitter"][m_a]
    lv_names = ["Stay", "Leave"]
    print(f"\n=== BENCHMARK 2B: BATS LEAVE/STAY ({len(y_lv)} calls, {len(np.unique(em_a))} emitters, {N_SPLITS} splits) ===")
    out["benchmark2b_bats_leave_stay"] = {
        "meta": {"n_calls": int(len(y_lv)), "n_emitters": int(len(np.unique(em_a))), "leave_rate": round(float(y_lv.mean()), 4), "classes": lv_names, "split_emitters": "6 train / 8 cal / 4 test"},
        "raw196d_45khz_lda": run_real_cluster_splits(X196_a, y_lv, em_a, lv_names, 6, 8, N_SPLITS, [0.10, 0.20], fit_shrinkage_lda_probs, ["lac"], 300),
        "biolingual_24khz_lda": run_real_cluster_splits(Ebio_a, y_lv, em_a, lv_names, 6, 8, N_SPLITS, [0.20], fit_shrinkage_lda_probs, ["lac"], 300),
        "hubert_8khz_lda": run_real_cluster_splits(Ehub_a, y_lv, em_a, lv_names, 6, 8, N_SPLITS, [0.20], fit_shrinkage_lda_probs, ["lac"], 300),
    }
    for m in ALL_METHODS:
        mm = out["benchmark2b_bats_leave_stay"]["raw196d_45khz_lda"]["lac"]["alpha_0.20"]["methods"][m]
        print(f"  Bats Leave 45kHz (80%) {m:22s} | IndM={mm['ind_marginal_cov']['mean']:.3f} | Leave={mm['per_class_ind_cov']['Leave']['mean']:.3f} | Size={mm['avg_set_size']['mean']:.2f}")

    # 3. Real Project CETI Sperm Whales (2,145 exchanges, 130 recordings, Sharma rhythms.p)
    sw_dir = f"{BASE}/data/sw-combinatoriality/data"
    df = pd.read_csv(f"{sw_dir}/sperm-whale-dialogues.csv")
    df["SharmaRhythm"] = pickle.load(open(f"{sw_dir}/rhythms.p", "rb"))
    df = df.sort_values(["REC", "TsTo"]).reset_index(drop=True)
    top7 = pd.Series(df["SharmaRhythm"]).value_counts().head(7).index.tolist()
    r_to_id = {r: i for i, r in enumerate(top7)}
    df["ReplyMode"] = [r_to_id.get(r, 7) for r in df["SharmaRhythm"]]
    w_names = [f"R{r}" for r in top7] + ["Other"]

    ici_cols = [f"ICI{i}" for i in range(1, 10)]
    X_w, curr_w, y_w, rec_w = [], [], [], []
    for rec, g in df.groupby("REC"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g) - 1):
            dt_p = float(g.loc[i, "TsTo"] - g.loc[i - 1, "TsTo"])
            dt_n = float(g.loc[i + 1, "TsTo"] - g.loc[i, "TsTo"])
            if 0.0 < dt_p <= 20.0 and 0.0 < dt_n <= 20.0 and g.loc[i + 1, "Whale"] != g.loc[i, "Whale"]:
                d_curr = max(float(g.loc[i, "Duration"]), 1e-4)
                d_prev = max(float(g.loc[i - 1, "Duration"]), 1e-4)
                x_curr = np.concatenate([[float(g.loc[i, "nClicks"]), d_curr], g.loc[i, ici_cols].fillna(0).values.astype(float) / d_curr])
                x_prev = np.concatenate([[float(g.loc[i - 1, "nClicks"]), d_prev], g.loc[i - 1, ici_cols].fillna(0).values.astype(float) / d_prev])
                cm = int(g.loc[i, "ReplyMode"])
                feat = np.concatenate([x_curr, x_prev[:4], [np.log1p(dt_p), float(g.loc[i, "Whale"] == g.loc[i - 1, "Whale"])], np.eye(8)[cm], np.eye(8)[int(g.loc[i - 1, "ReplyMode"])]])
                X_w.append(feat); curr_w.append(cm); y_w.append(int(g.loc[i + 1, "ReplyMode"])); rec_w.append(rec)
    X_w, curr_w, y_w, rec_w = np.vstack(X_w).astype(np.float32), np.array(curr_w), np.array(y_w), np.array(rec_w)

    def _lookup_mle(m_tr, m_cal, m_te):
        counts = np.ones((8, 8), dtype=np.float64)
        for cm, ym in zip(curr_w[m_tr], y_w[m_tr]):
            counts[cm, ym] += 1.0
        P = counts / counts.sum(axis=1, keepdims=True)
        return P[curr_w[m_cal]], P[curr_w[m_te]]

    print(f"\n=== BENCHMARK 3: SPERM WHALES ({len(y_w)} exchanges, {len(np.unique(rec_w))} recordings, {N_SPLITS} splits) ===")
    out["benchmark3_sperm_whales"] = {
        "meta": {"n_exchanges": int(len(y_w)), "n_recordings": int(len(np.unique(rec_w))), "window": "0 < dt <= 20 s", "classes": w_names, "split_recordings": "50 train / 50 cal / 30 test"},
        "context_logistic": run_real_cluster_splits(X_w, y_w, rec_w, w_names, 50, 50, N_SPLITS, [0.10, 0.20], fit_logistic_probs, ["lac", "aps", "raps"], 400),
        "prev_coda_lookup": run_real_cluster_splits(X_w, y_w, rec_w, w_names, 50, 50, N_SPLITS, [0.20], fit_logistic_probs, ["lac"], 400, extra_features_fn=_lookup_mle),
    }
    for m in ALL_METHODS:
        mm = out["benchmark3_sperm_whales"]["context_logistic"]["lac"]["alpha_0.20"]["methods"][m]
        print(f"  Whales LogReg (80%) {m:22s} | RecM={mm['ind_marginal_cov']['mean']:.3f} | MinE={mm['worst_class_expected_ind_cov']:.3f}±{mm['worst_class_expected_ind_se']:.3f} | Size={mm['avg_set_size']['mean']:.2f}")

    # 4. TRUE Held-Out K-Fold Cluster-CV+ (50 random Dev / Held-Out Test splits, alpha=0.10)
    print("\n=== BENCHMARK 4: TRUE HELD-OUT 5-FOLD CLUSTER-CV+ (50 SPLITS, alpha=0.10; LDA vs Temp-LDA vs LogReg) ===")
    out["benchmark4_true_cluster_cv_plus"] = {
        "zebra_finches_biolingual_lda": run_true_heldout_cluster_cv_plus(zf["E_bio"], zf["Y_sem"], zf["birds"], zf["types"], fit_shrinkage_lda_probs, n_test_g=5, alpha=0.10, n_folds=5, n_splits=50, seed_base=7000),
        "zebra_finches_biolingual_temp_lda": run_true_heldout_cluster_cv_plus(zf["E_bio"], zf["Y_sem"], zf["birds"], zf["types"], fit_temp_scaled_lda_probs, n_test_g=5, alpha=0.10, n_folds=5, n_splits=50, seed_base=7000),
        "zebra_finches_biolingual_logreg": run_true_heldout_cluster_cv_plus(zf["E_bio"], zf["Y_sem"], zf["birds"], zf["types"], fit_logistic_probs, n_test_g=5, alpha=0.10, n_folds=5, n_splits=50, seed_base=7000),
        "zebra_finches_raw196d_lda": run_true_heldout_cluster_cv_plus(zf["X196"], zf["Y_sem"], zf["birds"], zf["types"], fit_shrinkage_lda_probs, n_test_g=5, alpha=0.10, n_folds=5, n_splits=50, seed_base=7000),
        "zebra_finches_raw196d_logreg": run_true_heldout_cluster_cv_plus(zf["X196"], zf["Y_sem"], zf["birds"], zf["types"], fit_logistic_probs, n_test_g=5, alpha=0.10, n_folds=5, n_splits=50, seed_base=7000),
        "bats_leave_raw196d_lda": run_true_heldout_cluster_cv_plus(X196_a, y_lv, em_a, lv_names, fit_shrinkage_lda_probs, n_test_g=4, alpha=0.10, n_folds=5, n_splits=50, seed_base=8000),
        "bats_leave_biolingual_lda": run_true_heldout_cluster_cv_plus(Ebio_a, y_lv, em_a, lv_names, fit_shrinkage_lda_probs, n_test_g=4, alpha=0.10, n_folds=5, n_splits=50, seed_base=8000),
    }
    for k_name, blk in out["benchmark4_true_cluster_cv_plus"].items():
        mh = blk["methods"]["mondrian_hcp"]
        ms = blk["methods"]["sub_mcp_cv_plus"]
        print(
            f"  {k_name:34s} | Top1={mh['base_top1_acc']['mean']:.3f} | "
            f"HCP MinE={mh['worst_class_expected_ind_cov']:.3f} Size={mh['avg_set_size']['mean']:.2f} | "
            f"Sub MinE={ms['worst_class_expected_ind_cov']:.3f} Size={ms['avg_set_size']['mean']:.2f}"
        )

    out["runtime_sec"] = round(time.time() - t0, 1)
    out_path = f"{OUT_DIR}/bio_conformal_results.json"
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved Bio-MCP benchmark JSON -> {out_path} ({out['runtime_sec']}s)")


if __name__ == "__main__":
    run_all()
