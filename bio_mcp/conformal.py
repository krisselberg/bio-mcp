"""
bio_conformal: Cluster-Exchangeable Mondrian Conformal Prediction for Bioacoustics.

Methods implemented:
  1. Uncalibrated Softmax Thresholding (`uncalibrated_sets`)
  2. Temperature Scaling (`fit_temperature`, `temperature_scaled_sets`, Guo et al. 2017)
  3. Standard Marginal Split Conformal (`marginal_scp_sets`, Vovk et al. 2005)
  4. Call-Level Mondrian Conformal (`call_mondrian_sets`, Vovk et al. 2005)
  5. Clustered Conformal Prediction (`clustered_conformal_sets`, Ding et al. 2023)
  6. Mondrian Hierarchical Conformal Prediction / Cluster-Weighted Mondrian CP
     (`mondrian_hcp_sets`, alias `cluster_weighted_mcp_sets`; class-conditional application
     of HCP, Lee, Barber & Willett 2023, arXiv:2306.06342)
  7. Support-Pooled Mondrian-HCP (`support_pooled_hcp_sets`, alias `support_pooled_cw_mcp_sets`)
  8. Exact Subsampled-Cluster Mondrian CP (`subsampled_cluster_mcp_sets`; class-conditional
     subsampling-once, Dunn, Wasserman & Ramdas 2023)

Nonconformity scores:
  - LAC:  s(x, y) = 1 - p(y | x)
  - APS:  randomized cumulative probability score (Romano, Sesia & Candes 2020)
  - RAPS: regularized APS (Angelopoulos et al. 2021)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans


def safe_softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-4)
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=1, keepdims=True)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return np.log(p)


def fit_temperature(probs_cal: np.ndarray, y_cal: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing calibration NLL (Guo et al. 2017)."""
    logits = probs_to_logits(probs_cal)
    y = np.asarray(y_cal, dtype=np.int64)

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = safe_softmax(logits, temp=t)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded")
    return float(np.exp(res.x))


def lac_scores_matrix(probs: np.ndarray) -> np.ndarray:
    """LAC nonconformity matrix S[i, k] = 1 - p(y=k | x_i)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return 1.0 - p


def aps_scores_matrix(probs: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
    """Randomized APS nonconformity matrix (Romano, Sesia & Candes 2020)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n, K = p.shape
    if u is None:
        u = np.full(n, 0.5, dtype=np.float64)
    S = np.zeros((n, K), dtype=np.float64)
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cumsum_p = np.cumsum(sorted_p, axis=1)
    scores_sorted = cumsum_p - (1.0 - u[:, None]) * sorted_p
    np.put_along_axis(S, order, scores_sorted, axis=1)
    return np.clip(S, 0.0, 1.0)


def raps_scores_matrix(
    probs: np.ndarray,
    u: np.ndarray | None = None,
    lam: float = 0.05,
    k_reg: int = 1,
) -> np.ndarray:
    """
    Regularized APS (RAPS) nonconformity matrix (Angelopoulos et al. 2021):
    Adds penalty lam * max(rank - k_reg, 0) to APS score to discourage oversized tails.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n, K = p.shape
    if u is None:
        u = np.full(n, 0.5, dtype=np.float64)
    S = np.zeros((n, K), dtype=np.float64)
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cumsum_p = np.cumsum(sorted_p, axis=1)
    ranks = np.arange(1, K + 1, dtype=np.float64)[None, :]
    reg_pen = lam * np.maximum(ranks - float(k_reg), 0.0)
    scores_sorted = cumsum_p - (1.0 - u[:, None]) * sorted_p + reg_pen
    np.put_along_axis(S, order, scores_sorted, axis=1)
    return np.maximum(S, 0.0)


def compute_score_matrix(probs: np.ndarray, score_type: str = "lac", rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    if score_type == "aps":
        return aps_scores_matrix(probs, rng.random(len(probs)))
    if score_type == "raps":
        return raps_scores_matrix(probs, rng.random(len(probs)), lam=0.05, k_reg=1)
    return lac_scores_matrix(probs)


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Standard unweighted conformal quantile at level ceil((1-alpha)*(n+1))/n."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return float("inf")
    k = int(np.ceil((1.0 - alpha) * (n + 1)))
    if k > n:
        return float("inf")
    if k <= 0:
        return float("-inf")
    return float(np.sort(s)[k - 1])


def weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, alpha: float, inf_weight: float = 1.0) -> float:
    """
    Weighted conformal quantile with point mass `inf_weight` at +infinity
    (Lee, Barber & Willett 2023 HCP / Tibshirani et al. 2019).
    Returns smallest s with sum_{s_i <= s} w_i >= (1 - alpha) * (sum_i w_i + inf_weight),
    or +inf if target exceeds sum_i w_i (finite-sample cluster-support floor).
    """
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(s) == 0 or np.sum(w) <= 0:
        return float("inf")
    total_mass = float(np.sum(w)) + float(inf_weight)
    target = (1.0 - alpha) * total_mass
    if target > float(np.sum(w)) + 1e-12:
        return float("inf")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted = w[order]
    cum_w = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cum_w, target - 1e-12, side="left"))
    if idx >= len(s_sorted):
        return float("inf")
    return float(s_sorted[idx])


def uncalibrated_sets(probs_te: np.ndarray, alpha: float) -> np.ndarray:
    p = np.asarray(probs_te, dtype=np.float64)
    n, K = p.shape
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cumsum_p = np.cumsum(sorted_p, axis=1)
    prev_cum = np.hstack([np.zeros((n, 1)), cumsum_p[:, :-1]])
    inc_sorted = prev_cum < (1.0 - alpha)
    inc_sorted[:, 0] = True
    sets = np.zeros((n, K), dtype=bool)
    np.put_along_axis(sets, order, inc_sorted, axis=1)
    return sets


def temperature_scaled_sets(probs_cal: np.ndarray, y_cal: np.ndarray, probs_te: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    T = fit_temperature(probs_cal, y_cal)
    p_te_cal = safe_softmax(probs_to_logits(probs_te), temp=T)
    return uncalibrated_sets(p_te_cal, alpha), T


def marginal_scp_sets(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_te: np.ndarray,
    alpha: float,
    score_type: str = "lac",
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    S_cal = compute_score_matrix(probs_cal, score_type, rng)
    S_te = compute_score_matrix(probs_te, score_type, rng)
    s_true = S_cal[np.arange(len(y_cal)), y_cal]
    q_hat = finite_sample_quantile(s_true, alpha)
    return (S_te <= q_hat + 1e-12), q_hat


def call_mondrian_sets(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_te: np.ndarray,
    n_classes: int,
    alpha: float,
    score_type: str = "lac",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    S_cal = compute_score_matrix(probs_cal, score_type, rng)
    S_te = compute_score_matrix(probs_te, score_type, rng)
    q_hats = np.full(n_classes, np.inf, dtype=np.float64)
    for k in range(n_classes):
        idx = np.where(y_cal == k)[0]
        q_hats[k] = finite_sample_quantile(S_cal[idx, k], alpha)
    return (S_te <= q_hats[None, :] + 1e-12), q_hats


def clustered_conformal_sets(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_te: np.ndarray,
    n_classes: int,
    alpha: float,
    score_type: str = "lac",
    n_class_clusters: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Clustered Conformal Prediction (Ding et al. 2023, NeurIPS):
    Splits calibration data internally (50/50) into clustering split and quantile split;
    embeds each class by its empirical score quantiles [0.5, 0.7, 0.8, 0.9], clusters classes
    via KMeans into M class-clusters, and computes one unweighted call-level conformal
    quantile per class-cluster on the second half.
    """
    rng = np.random.default_rng(seed)
    S_cal = compute_score_matrix(probs_cal, score_type, rng)
    S_te = compute_score_matrix(probs_te, score_type, rng)
    if n_classes <= 2:
        return call_mondrian_sets(probs_cal, y_cal, probs_te, n_classes, alpha, score_type, seed)

    M = n_class_clusters if n_class_clusters is not None else max(2, min(3, n_classes // 2))
    n = len(y_cal)
    perm = rng.permutation(n)
    c1, c2 = perm[: n // 2], perm[n // 2 :]

    # Quantile embeddings on c1
    qs = [0.5, 0.7, 0.8, 0.9]
    s_all_c1 = S_cal[c1, y_cal[c1]]
    global_emb = np.quantile(s_all_c1, qs) if len(s_all_c1) > 0 else np.array(qs)
    embs = np.zeros((n_classes, len(qs)), dtype=np.float64)
    for k in range(n_classes):
        idx = c1[y_cal[c1] == k]
        embs[k] = np.quantile(S_cal[idx, k], qs) if len(idx) >= 3 else global_emb

    km = KMeans(n_clusters=M, n_init=5, random_state=int(rng.integers(0, 100000))).fit(embs)
    labels = km.labels_

    q_hats = np.full(n_classes, np.inf, dtype=np.float64)
    for cl in range(M):
        cls_in = np.where(labels == cl)[0]
        idx2 = c2[np.isin(y_cal[c2], cls_in)]
        q_cl = finite_sample_quantile(S_cal[idx2, y_cal[idx2]], alpha)
        for k in cls_in:
            q_hats[k] = q_cl
    return (S_te <= q_hats[None, :] + 1e-12), q_hats


def mondrian_hcp_sets(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray,
    probs_te: np.ndarray,
    n_classes: int,
    alpha: float,
    score_type: str = "lac",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mondrian Hierarchical Conformal Prediction (Mondrian-HCP / CW-MCP):
    Class-conditional application of HCP (Lee, Barber & Willett 2023, arXiv:2306.06342).
    For each class y, each calibration cluster g emitting class y receives total weight 1.0
    (each call i in cluster g with y_i = y gets weight 1 / n_{g,y}), plus point mass 1.0 at +inf.
    Guarantees finite-sample per-unseen-individual class-conditional coverage >= 1 - alpha
    under hierarchical cluster exchangeability (Lee, Barber & Willett 2023, Theorem 1 applied
    within each class stratum). Automatically returns +inf when m_y < ceil(1/alpha) - 1.
    """
    rng = np.random.default_rng(seed)
    S_cal = compute_score_matrix(probs_cal, score_type, rng)
    S_te = compute_score_matrix(probs_te, score_type, rng)
    q_hats = np.full(n_classes, np.inf, dtype=np.float64)
    m_clusters = np.zeros(n_classes, dtype=np.int64)
    for k in range(n_classes):
        idx = np.where(y_cal == k)[0]
        if len(idx) == 0:
            continue
        g_sub = groups_cal[idx]
        uniq_g, inv_g, counts_g = np.unique(g_sub, return_inverse=True, return_counts=True)
        m_clusters[k] = len(uniq_g)
        weights = 1.0 / counts_g[inv_g].astype(np.float64)
        q_hats[k] = weighted_conformal_quantile(S_cal[idx, k], weights, alpha, inf_weight=1.0)
    return (S_te <= q_hats[None, :] + 1e-12), q_hats, m_clusters


# Backward-compatible alias
cluster_weighted_mcp_sets = mondrian_hcp_sets


def support_pooled_hcp_sets(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray,
    probs_te: np.ndarray,
    n_classes: int,
    alpha: float,
    score_type: str = "lac",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Support-Pooled Mondrian-HCP (SP-HCP):
    Classes with m_y >= ceil(1/alpha) - 1 get exact per-class Mondrian-HCP quantiles;
    sub-floor rare classes are pooled into one cluster-weighted rare super-stratum
    (guaranteeing >= 1 - alpha coverage over the pooled rare super-stratum, NOT individually
    per sub-floor class).
    """
    rng = np.random.default_rng(seed)
    S_cal = compute_score_matrix(probs_cal, score_type, rng)
    S_te = compute_score_matrix(probs_te, score_type, rng)
    floor_m = int(np.ceil(1.0 / alpha) - 1)
    q_hats = np.full(n_classes, np.inf, dtype=np.float64)
    m_clusters = np.zeros(n_classes, dtype=np.int64)
    subfloor_classes = []

    for k in range(n_classes):
        idx = np.where(y_cal == k)[0]
        if len(idx) == 0:
            subfloor_classes.append(k)
            continue
        g_sub = groups_cal[idx]
        uniq_g, inv_g, counts_g = np.unique(g_sub, return_inverse=True, return_counts=True)
        m_clusters[k] = len(uniq_g)
        if len(uniq_g) >= floor_m:
            weights = 1.0 / counts_g[inv_g].astype(np.float64)
            q_hats[k] = weighted_conformal_quantile(S_cal[idx, k], weights, alpha, inf_weight=1.0)
        else:
            subfloor_classes.append(k)

    if len(subfloor_classes) > 0:
        rare_idx = np.where(np.isin(y_cal, subfloor_classes))[0]
        if len(rare_idx) > 0:
            g_rare = groups_cal[rare_idx]
            uniq_g, inv_g, counts_g = np.unique(g_rare, return_inverse=True, return_counts=True)
            weights_rare = 1.0 / counts_g[inv_g].astype(np.float64)
            s_rare = S_cal[rare_idx, y_cal[rare_idx]]
            q_rare = weighted_conformal_quantile(s_rare, weights_rare, alpha, inf_weight=1.0)
            for k in subfloor_classes:
                q_hats[k] = q_rare

    return (S_te <= q_hats[None, :] + 1e-12), q_hats, m_clusters


support_pooled_cw_mcp_sets = support_pooled_hcp_sets


def subsampled_cluster_mcp_sets(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray,
    probs_te: np.ndarray,
    n_classes: int,
    alpha: float,
    score_type: str = "lac",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Class-Conditional Subsampling-Once Mondrian CP (Sub-MCP; Dunn, Wasserman & Ramdas 2023
    applied per class): draws 1 uniformly random call per calibration cluster g emitting class y.
    """
    rng = np.random.default_rng(seed)
    S_cal = compute_score_matrix(probs_cal, score_type, rng)
    S_te = compute_score_matrix(probs_te, score_type, rng)
    q_hats = np.full(n_classes, np.inf, dtype=np.float64)
    m_clusters = np.zeros(n_classes, dtype=np.int64)
    for k in range(n_classes):
        idx = np.where(y_cal == k)[0]
        if len(idx) == 0:
            continue
        g_sub = groups_cal[idx]
        uniq_g = np.unique(g_sub)
        m_clusters[k] = len(uniq_g)
        drawn_scores = np.empty(len(uniq_g), dtype=np.float64)
        for gi, g in enumerate(uniq_g):
            g_idx = idx[g_sub == g]
            drawn_scores[gi] = S_cal[int(rng.choice(g_idx)), k]
        q_hats[k] = finite_sample_quantile(drawn_scores, alpha)
    return (S_te <= q_hats[None, :] + 1e-12), q_hats, m_clusters


def true_cluster_cv_plus_sets(
    oof_probs_dev: np.ndarray,
    y_dev: np.ndarray,
    g_dev: np.ndarray,
    fold_of_dev: np.ndarray,
    fold_probs_te: list[np.ndarray],
    n_classes: int,
    alpha: float,
    mode: str = "mondrian_hcp",
    score_type: str = "lac",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    TRUE Held-Out K-Fold Cluster-CV+ (Barber et al. 2021 adapted to unseen test clusters):
    Every test individual in `fold_probs_te` is STRICTLY disjoint from all K training folds!
    For each calibration point i in fold f = fold_of_dev[i] with score R_i = s_{-f}(x_i, y_i),
    a new test point x_new is compared against R_i using that SAME fold's model:
        s_{-f}(x_new, y) <= R_i.
    Under weighted/unweighted aggregation across calibration points of class y, y is included
    if the total weight of calibration points with R_i < s_{-fold(i)}(x_new, y) is strictly less
    than (1 - alpha) * (total_cal_weight + inf_weight) — equivalently, at least alpha fraction
    (including +inf test point) of calibration scores exceed or equal the test score!
    Note: No finite-sample theorem is claimed for the cluster-weighted Mondrian CV+ heuristic;
    it is evaluated strictly as an empirical small-G extension on unseen held-out clusters.
    """
    rng = np.random.default_rng(seed)
    n_te = len(fold_probs_te[0])
    S_dev = compute_score_matrix(oof_probs_dev, score_type, rng)
    S_te_by_fold = [compute_score_matrix(p_f, score_type, rng) for p_f in fold_probs_te]
    R_dev = S_dev[np.arange(len(y_dev)), y_dev]

    sets = np.zeros((n_te, n_classes), dtype=bool)
    m_clusters = np.zeros(n_classes, dtype=np.int64)

    if mode == "marginal_cv_plus":
        n_cal = len(y_dev)
        # Count how many calibration points have R_i < s_{-fold(i)}(x_new, k)
        for k in range(n_classes):
            strict_less = np.zeros(n_te, dtype=np.float64)
            for f, S_te_f in enumerate(S_te_by_fold):
                idx_f = np.where(fold_of_dev == f)[0]
                if len(idx_f) == 0:
                    continue
                # Vectorized comparison via searchsorted
                r_sorted = np.sort(R_dev[idx_f])
                strict_less += np.searchsorted(r_sorted, S_te_f[:, k] - 1e-12, side="left")
            sets[:, k] = strict_less < np.ceil((1.0 - alpha) * (n_cal + 1))
        return sets, m_clusters

    for k in range(n_classes):
        idx_k = np.where(y_dev == k)[0]
        if len(idx_k) == 0:
            sets[:, k] = True
            continue
        g_k = g_dev[idx_k]
        uniq_g, inv_g, counts_g = np.unique(g_k, return_inverse=True, return_counts=True)
        m_clusters[k] = len(uniq_g)

        if mode == "call_mondrian_cv_plus":
            weights_k = np.ones(len(idx_k), dtype=np.float64)
            tot_w = float(len(idx_k)) + 1.0
        elif mode == "sub_mcp_cv_plus":
            # Draw 1 call per cluster
            picks = np.array([int(rng.choice(idx_k[g_k == g])) for g in uniq_g], dtype=np.int64)
            idx_k = picks
            weights_k = np.ones(len(idx_k), dtype=np.float64)
            tot_w = float(len(idx_k)) + 1.0
        else:  # mondrian_hcp
            weights_k = 1.0 / counts_g[inv_g].astype(np.float64)
            tot_w = float(len(uniq_g)) + 1.0

        target = (1.0 - alpha) * tot_w
        if target > (tot_w - 1.0) + 1e-12:
            sets[:, k] = True  # Cluster-support floor!
            continue

        strict_less_w = np.zeros(n_te, dtype=np.float64)
        for f, S_te_f in enumerate(S_te_by_fold):
            sel = fold_of_dev[idx_k] == f
            if not np.any(sel):
                continue
            r_f = R_dev[idx_k[sel]]
            w_f = weights_k[sel]
            order = np.argsort(r_f, kind="mergesort")
            r_s = r_f[order]
            cw = np.cumsum(w_f[order])
            pos = np.searchsorted(r_s, S_te_f[:, k] - 1e-12, side="left")
            w_add = np.where(pos > 0, cw[np.clip(pos - 1, 0, len(cw) - 1)], 0.0)
            strict_less_w += w_add
        sets[:, k] = strict_less_w < target - 1e-12

    return sets, m_clusters


def evaluate_conformal_sets(
    sets: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray,
    probs_te: np.ndarray,
    n_classes: int,
    alpha: float,
) -> dict:
    n = len(y_true)
    covered = sets[np.arange(n), y_true].astype(np.float64)
    set_sizes = sets.sum(axis=1).astype(np.float64)
    top1_preds = np.argmax(probs_te, axis=1)
    base_acc = float(np.mean(top1_preds == y_true))

    uniq_g = np.unique(groups)
    ind_covs = [float(np.mean(covered[groups == g])) for g in uniq_g]
    ind_sizes = [float(np.mean(set_sizes[groups == g])) for g in uniq_g]

    per_class_call_cov = np.full(n_classes, np.nan, dtype=np.float64)
    per_class_ind_cov = np.full(n_classes, np.nan, dtype=np.float64)
    per_class_size = np.full(n_classes, np.nan, dtype=np.float64)
    for k in range(n_classes):
        mk = y_true == k
        if not np.any(mk):
            continue
        per_class_call_cov[k] = float(np.mean(covered[mk]))
        per_class_size[k] = float(np.mean(set_sizes[mk]))
        gk = np.unique(groups[mk])
        per_class_ind_cov[k] = float(np.mean([np.mean(covered[mk & (groups == g)]) for g in gk]))

    valid_c = ~np.isnan(per_class_call_cov)
    macro_call_cov = float(np.nanmean(per_class_call_cov))
    macro_ind_cov = float(np.nanmean(per_class_ind_cov))
    worst_call_cov = float(np.nanmin(per_class_call_cov)) if np.any(valid_c) else np.nan
    worst_ind_cov = float(np.nanmin(per_class_ind_cov)) if np.any(valid_c) else np.nan

    is_singleton = set_sizes == 1
    singleton_rate = float(np.mean(is_singleton))
    if np.any(is_singleton):
        singleton_pred = np.argmax(sets[is_singleton], axis=1)
        singleton_acc = float(np.mean(singleton_pred == y_true[is_singleton]))
    else:
        singleton_acc = np.nan

    return {
        "base_top1_acc": base_acc,
        "call_marginal_cov": float(np.mean(covered)),
        "ind_marginal_cov": float(np.mean(ind_covs)),
        "macro_class_call_cov": macro_call_cov,
        "macro_class_ind_cov": macro_ind_cov,
        "worst_class_call_cov": worst_call_cov,
        "worst_class_ind_cov": worst_ind_cov,
        "avg_set_size": float(np.mean(set_sizes)),
        "ind_avg_set_size": float(np.mean(ind_sizes)),
        "singleton_rate": singleton_rate,
        "abstention_rate": float(1.0 - singleton_rate),
        "empty_rate": float(np.mean(set_sizes == 0)),
        "singleton_acc": singleton_acc,
        "per_class_call_cov": per_class_call_cov.tolist(),
        "per_class_ind_cov": per_class_ind_cov.tolist(),
        "per_class_size": per_class_size.tolist(),
    }
