"""
Unit tests for `bio_conformal` verifying:
  1. Finite-sample cluster-support floor (m_y < ceil(1/alpha) - 1 -> q_hat = +inf).
  2. Support-pooled HCP recovers finite quantiles when pooled rare clusters reach floor.
  3. Exact weighted quantile reduction to unweighted conformal quantile.
  4. Mondrian-HCP (Lee, Barber & Willett) & Sub-MCP pass synthetic cluster-dominance test
     while Call-MCP fails.
  5. APS, RAPS, Temperature Scaling, Clustered Conformal (Ding et al. 2023), and
     True Held-Out K-Fold Cluster-CV+ (zero test-cluster leakage).
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

from bio_mcp.conformal import (
    aps_scores_matrix,
    call_mondrian_sets,
    clustered_conformal_sets,
    evaluate_conformal_sets,
    finite_sample_quantile,
    fit_temperature,
    mondrian_hcp_sets,
    raps_scores_matrix,
    subsampled_cluster_mcp_sets,
    support_pooled_hcp_sets,
    temperature_scaled_sets,
    true_cluster_cv_plus_sets,
    weighted_conformal_quantile,
)


class TestBioConformal(unittest.TestCase):
    def test_finite_sample_support_floor(self):
        probs_cal = np.array([[0.8, 0.2]] * 40)
        y_cal = np.array([0] * 20 + [1] * 20)
        g_cal = np.array(list(range(10)) * 2 + list(range(5)) * 4)
        probs_te = np.array([[0.9, 0.1], [0.1, 0.9]])

        sets_hcp, q_hcp, m_hcp = mondrian_hcp_sets(probs_cal, y_cal, g_cal, probs_te, n_classes=2, alpha=0.10)
        sets_sub, q_sub, m_sub = subsampled_cluster_mcp_sets(probs_cal, y_cal, g_cal, probs_te, n_classes=2, alpha=0.10)

        self.assertEqual(int(m_hcp[0]), 10)
        self.assertEqual(int(m_hcp[1]), 5)
        self.assertTrue(np.isfinite(q_hcp[0]) and np.isinf(q_hcp[1]))
        self.assertTrue(np.isfinite(q_sub[0]) and np.isinf(q_sub[1]))
        self.assertTrue(np.all(sets_hcp[:, 1]) and np.all(sets_sub[:, 1]))

    def test_support_pooled_recovers_finite_quantile(self):
        probs_cal = np.tile(np.array([[0.7, 0.2, 0.1]]), (60, 1))
        y_cal = np.array([0] * 30 + [1] * 15 + [2] * 15)
        g_cal = np.array(list(range(10)) * 3 + list(range(5)) * 3 + list(range(5, 10)) * 3)
        probs_te = np.array([[0.95, 0.03, 0.02], [0.02, 0.95, 0.03]])
        _, q_hcp, _ = mondrian_hcp_sets(probs_cal, y_cal, g_cal, probs_te, 3, alpha=0.10)
        _, q_sp, _ = support_pooled_hcp_sets(probs_cal, y_cal, g_cal, probs_te, 3, alpha=0.10)
        self.assertTrue(np.isinf(q_hcp[1]) and np.isinf(q_hcp[2]))
        self.assertTrue(np.isfinite(q_sp[1]) and np.isfinite(q_sp[2]))

    def test_weighted_quantile_reduces_to_unweighted(self):
        scores = np.linspace(0.05, 0.95, 19)
        q_unw = finite_sample_quantile(scores, alpha=0.10)
        q_w = weighted_conformal_quantile(scores, np.ones_like(scores), alpha=0.10, inf_weight=1.0)
        self.assertAlmostEqual(q_unw, q_w, places=10)

    def test_cluster_dominance_coverage(self):
        alpha = 0.10
        cov_call, cov_hcp, cov_sub = [], [], []
        for tr in range(120):
            rng = np.random.default_rng(1000 + tr)
            probs_cal, y_cal, g_cal = [], [], []
            for g in range(20):
                if g == 0:
                    n_c = 200
                    s = rng.beta(1.0, 19.0, size=n_c)
                else:
                    n_c = 2
                    mu = rng.uniform(0.10, 0.55)
                    s = np.clip(mu + rng.normal(0.0, 0.03, size=n_c), 0.01, 0.99)
                probs_cal.append(np.column_stack([1.0 - s, s]))
                y_cal.append(np.zeros(n_c, dtype=int))
                g_cal.append(np.full(n_c, g, dtype=int))
            probs_cal, y_cal, g_cal = np.vstack(probs_cal), np.concatenate(y_cal), np.concatenate(g_cal)

            probs_te, y_te, g_te = [], [], []
            for g in range(20):
                mu = 0.05 if rng.random() < 0.05 else rng.uniform(0.10, 0.55)
                s = np.clip(mu + rng.normal(0.0, 0.03, size=3), 0.01, 0.99)
                probs_te.append(np.column_stack([1.0 - s, s]))
                y_te.append(np.zeros(3, dtype=int))
                g_te.append(np.full(3, 100 + g, dtype=int))
            probs_te, y_te, g_te = np.vstack(probs_te), np.concatenate(y_te), np.concatenate(g_te)

            s_call, _ = call_mondrian_sets(probs_cal, y_cal, probs_te, 2, alpha)
            s_hcp, _, _ = mondrian_hcp_sets(probs_cal, y_cal, g_cal, probs_te, 2, alpha)
            s_sub, _, _ = subsampled_cluster_mcp_sets(probs_cal, y_cal, g_cal, probs_te, 2, alpha, seed=tr)

            cov_call.append(evaluate_conformal_sets(s_call, y_te, g_te, probs_te, 2, alpha)["ind_marginal_cov"])
            cov_hcp.append(evaluate_conformal_sets(s_hcp, y_te, g_te, probs_te, 2, alpha)["ind_marginal_cov"])
            cov_sub.append(evaluate_conformal_sets(s_sub, y_te, g_te, probs_te, 2, alpha)["ind_marginal_cov"])

        self.assertLess(np.mean(cov_call), 0.70)
        self.assertGreaterEqual(np.mean(cov_hcp), 0.885)
        self.assertGreaterEqual(np.mean(cov_sub), 0.885)

    def test_aps_raps_clustered_and_true_cv_plus(self):
        rng = np.random.default_rng(7)
        logits = rng.normal(0.0, 2.0, size=(200, 4))
        p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        y = np.argmax(logits + rng.normal(0.0, 1.5, size=(200, 4)), axis=1)
        g = np.repeat(np.arange(20), 10)
        fold_of = g % 5

        T = fit_temperature(p, y)
        self.assertGreater(T, 0.0)
        u = rng.random(200)
        S_aps = aps_scores_matrix(p, u)
        S_raps = raps_scores_matrix(p, u, lam=0.05, k_reg=1)
        self.assertTrue(np.all(S_raps >= S_aps - 1e-12))
        sets_cl, _ = clustered_conformal_sets(p[:160], y[:160], p[160:], 4, alpha=0.10, seed=1)
        self.assertEqual(sets_cl.shape, (40, 4))
        sets_cv, m_c = true_cluster_cv_plus_sets(
            p[:160], y[:160], g[:160], fold_of[:160], [p[160:]] * 5, 4, alpha=0.20, mode="mondrian_hcp", seed=2
        )
        self.assertEqual(sets_cv.shape, (40, 4))
        self.assertTrue(np.all(m_c > 0))


if __name__ == "__main__":
    unittest.main()
