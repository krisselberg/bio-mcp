"""
Generate publication figures (Figures 1-4) directly from `results/bio_conformal_results.json`.
"""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = f"{BASE}/paper"
os.makedirs(BUNDLE, exist_ok=True)

D = json.load(open(f"{BASE}/results/bio_conformal_results.json"))

M_SPECS = [
    ("uncalibrated_softmax", "Uncalib.", "#95a5a6"),
    ("temperature_scaling", "TempScale", "#8e44ad"),
    ("marginal_scp", "Marg. SCP", "#c0392b"),
    ("call_mondrian_cp", "Call MCP", "#e67e22"),
    ("clustered_conformal", "Clust. CP (Ding)", "#f1c40f"),
    ("mondrian_hcp", "Mondrian-HCP", "#27ae60"),
    ("subsampled_cluster_mcp", "Sub-MCP", "#145a32"),
]


def _save(fig, name: str):
    fig.savefig(f"{BUNDLE}/{name}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name} (100% from 300-split JSON)")


def plot_fig1():
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.38]}, dpi=300)

    # Panel A: Easy-Loud vs Hard-Loud Synthetic (500 trials, alpha=0.10)
    b_easy = D["benchmark0_synthetic"]["easy_loud_emitters"]["methods"]
    b_hard = D["benchmark0_synthetic"]["hard_loud_emitters"]["methods"]
    skew = D["benchmark0_synthetic"]["easy_loud_emitters"]["meta"]["realized_class_skew_ratio"]
    cats = [
        ("Easy-Loud:\nWorst Ind.", b_easy, "worst_class_expected_ind_cov"),
        ("Hard-Loud:\nWorst Ind.", b_hard, "worst_class_expected_ind_cov"),
        ("Hard-Loud:\nCall Marg.", b_hard, "call_marginal_cov"),
    ]
    x = np.arange(len(cats))
    w = 0.115
    for i, (mk, lbl, col) in enumerate(M_SPECS):
        vals = []
        for _, src, key in cats:
            v = src[mk][key]
            vals.append((v["mean"] if isinstance(v, dict) else v) * 100.0)
        pos = x + (i - 3.0) * w
        bars = axes[0].bar(pos, vals, width=w * 0.88, color=col, label=lbl, alpha=0.92)
        if mk in ("marginal_scp", "mondrian_hcp", "subsampled_cluster_mcp"):
            for b, v in zip(bars, vals):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    axes[0].axhline(90.0, color="#2c3e50", ls="--", lw=1.3, label="Target 90%")
    axes[0].set_xticks(x); axes[0].set_xticklabels([c[0] for c in cats], fontsize=8.3)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Coverage (%)", fontsize=9.0)
    axes[0].set_title(f"A. Synthetic Cluster Dominance ({skew}:1 Skew, 500 Trials)", fontsize=9.5, fontweight="bold")
    axes[0].legend(fontsize=6.2, loc="lower left", ncol=2, frameon=True)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="y", ls=":", alpha=0.35)

    # Panel B: Real Multi-Species Worst-Class Coverage (300 splits!) with +/- 1.96 SE error bars
    tasks = [
        ("Finches\n(8 cls, 80%)", D["benchmark1_zebra_finches"]["biolingual_lda"]["lac"]["alpha_0.20"]["methods"], 80.0),
        ("Bats 6-Ctx\n(40:1, 80%)", D["benchmark2a_bats_6context"]["raw196d_45khz_lda"]["lac"]["alpha_0.20"]["methods"], 80.0),
        ("Bats Leave\n(21%, 80%)", D["benchmark2b_bats_leave_stay"]["raw196d_45khz_lda"]["lac"]["alpha_0.20"]["methods"], 80.0),
        ("Whales\n(8 rhy, 80%)", D["benchmark3_sperm_whales"]["context_logistic"]["lac"]["alpha_0.20"]["methods"], 80.0),
        ("Whales\n(8 rhy, 90%)", D["benchmark3_sperm_whales"]["context_logistic"]["lac"]["alpha_0.10"]["methods"], 90.0),
    ]
    xt = np.arange(len(tasks))
    for i, (mk, lbl, col) in enumerate(M_SPECS):
        vals = [t[1][mk]["worst_class_expected_ind_cov"] * 100.0 for t in tasks]
        errs = [(t[1][mk]["worst_class_expected_ind_se"] or 0.0) * 196.0 for t in tasks]
        pos = xt + (i - 3.0) * w
        axes[1].bar(pos, vals, width=w * 0.88, color=col, label=lbl, alpha=0.92)
        axes[1].errorbar(pos, vals, yerr=errs, fmt="none", ecolor="black", elinewidth=0.65, capsize=1.5)
    for ti, (_, _, targ) in enumerate(tasks):
        axes[1].plot([ti - 0.44, ti + 0.44], [targ, targ], color="#2c3e50", ls="--", lw=1.4, label="Target (1-alpha)" if ti == 0 else None)
    axes[1].set_xticks(xt); axes[1].set_xticklabels([t[0] for t in tasks], fontsize=8.2)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Worst-Class Expected Coverage min_y E[Cov(y)] (%)", fontsize=8.8)
    axes[1].set_title("B. Real Multi-Species Worst-Class Coverage (300 Cluster Splits)", fontsize=9.5, fontweight="bold")
    axes[1].legend(fontsize=6.2, loc="upper left", ncol=4, frameon=True)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="y", ls=":", alpha=0.35)

    plt.tight_layout()
    _save(fig, "fig1_cluster_dominance_and_summary.png")


def plot_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=300)
    rows = [
        ("uncalibrated_softmax", "Uncalib."),
        ("temperature_scaling", "TempScale"),
        ("marginal_scp", "Marg. SCP"),
        ("clustered_conformal", "Clust. CP"),
        ("call_mondrian_cp", "Call MCP"),
        ("mondrian_hcp", "Mondrian-HCP"),
        ("subsampled_cluster_mcp", "Sub-MCP"),
    ]
    panels = [
        ("A. Zebra Finches (BioLingual, 80%, 300 Splits)", D["benchmark1_zebra_finches"]["biolingual_lda"]["lac"]["alpha_0.20"]["methods"], D["benchmark1_zebra_finches"]["meta"]["types"]),
        ("B. Egyptian Fruit Bats (45 kHz, 80%, 300 Splits)", D["benchmark2a_bats_6context"]["raw196d_45khz_lda"]["lac"]["alpha_0.20"]["methods"], D["benchmark2a_bats_6context"]["meta"]["classes"]),
        ("C. Sperm Whales (130 Recs, 80%, 300 Splits)", D["benchmark3_sperm_whales"]["context_logistic"]["lac"]["alpha_0.20"]["methods"], D["benchmark3_sperm_whales"]["meta"]["classes"]),
    ]
    for ax, (title, meths, classes) in zip(axes, panels):
        mat = np.zeros((len(rows), len(classes)))
        for ri, (mk, _) in enumerate(rows):
            for ci, c in enumerate(classes):
                mat[ri, ci] = meths[mk]["per_class_ind_cov"][c]["mean"] * 100.0
        im = ax.imshow(mat, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
        for ri in range(len(rows)):
            for ci in range(len(classes)):
                v = mat[ri, ci]
                txt_col = "white" if (v < 35 or v > 88) else "black"
                ax.text(ci, ri, f"{v:.0f}", ha="center", va="center", fontsize=7.2, fontweight="bold", color=txt_col)
        ax.set_xticks(np.arange(len(classes)))
        ax.set_xticklabels(classes, fontsize=7.5, rotation=28, ha="right")
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels([r[1] for r in rows], fontsize=8.0)
        ax.set_title(title, fontsize=9.0, fontweight="bold")
    plt.subplots_adjust(wspace=0.30, right=0.90)
    cax = fig.add_axes([0.915, 0.16, 0.016, 0.68])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Unseen-Cluster Coverage (%)", fontsize=8.8)
    _save(fig, "fig2_per_class_heatmaps.png")


def plot_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4), dpi=300)

    # Panel A: Finch LAC vs APS vs RAPS (BioLingual LDA, 300 splits, alpha=0.20)
    m_show = [("marginal_scp", "Marg.\nSCP"), ("call_mondrian_cp", "Call\nMCP"), ("mondrian_hcp", "Mondrian-\nHCP"), ("subsampled_cluster_mcp", "Sub-\nMCP")]
    x = np.arange(len(m_show))
    w = 0.25
    lac = D["benchmark1_zebra_finches"]["biolingual_lda"]["lac"]["alpha_0.20"]["methods"]
    aps = D["benchmark1_zebra_finches"]["biolingual_lda"]["aps"]["alpha_0.20"]["methods"]
    raps = D["benchmark1_zebra_finches"]["biolingual_lda"]["raps"]["alpha_0.20"]["methods"]
    for idx, (src, lbl, col) in enumerate([(lac, "LAC", "#2980b9"), (aps, "APS", "#16a085"), (raps, "RAPS", "#27ae60")]):
        sz = [src[k]["avg_set_size"]["mean"] for k, _ in m_show]
        pos = x + (idx - 1) * w
        bars = axes[0].bar(pos, sz, width=w * 0.9, color=col, label=lbl, alpha=0.92)
        for b, v in zip(bars, sz):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels([l for _, l in m_show], fontsize=8.0)
    axes[0].set_ylim(0, 4.2)
    axes[0].set_ylabel("Avg. Prediction Set Size (300 Splits)", fontsize=8.6)
    axes[0].set_title("A. Finches: LAC vs. APS vs. RAPS Set Size", fontsize=9.3, fontweight="bold")
    axes[0].legend(fontsize=7.3, loc="upper left", frameon=True)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    # Panel B: Bats Leave/Stay Feature Comparison (45 kHz vs 24 kHz vs 8 kHz, 300 splits, alpha=0.20)
    encs = [
        ("raw196d_45khz_lda", "Raw 196D\n(45 kHz)", "#27ae60"),
        ("biolingual_24khz_lda", "BioLingual\n(24 kHz)", "#2980b9"),
        ("hubert_8khz_lda", "HuBERT\n(8 kHz)", "#8e44ad"),
    ]
    xb = np.arange(len(encs))
    hcp_sz = [D["benchmark2b_bats_leave_stay"][k]["lac"]["alpha_0.20"]["methods"]["mondrian_hcp"]["avg_set_size"]["mean"] for k, _, _ in encs]
    sub_sz = [D["benchmark2b_bats_leave_stay"][k]["lac"]["alpha_0.20"]["methods"]["subsampled_cluster_mcp"]["avg_set_size"]["mean"] for k, _, _ in encs]
    b3 = axes[1].bar(xb - 0.18, hcp_sz, width=0.34, color=[c for _, _, c in encs], alpha=0.92, label="Mondrian-HCP")
    b4 = axes[1].bar(xb + 0.18, sub_sz, width=0.34, color=[c for _, _, c in encs], alpha=0.50, hatch="//", edgecolor="black", linewidth=0.5, label="Sub-MCP")
    for b in list(b3) + list(b4):
        v = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    axes[1].set_xticks(xb); axes[1].set_xticklabels([l for _, l, _ in encs], fontsize=8.3)
    axes[1].set_ylim(1.40, 2.02)
    axes[1].set_ylabel("Avg. Prediction Set Size (Max = 2.00)", fontsize=8.6)
    axes[1].set_title("B. Bats Leave/Stay: Feature Set Size Comparison", fontsize=9.3, fontweight="bold")
    axes[1].legend(fontsize=7.3, loc="lower right", frameon=True)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

    # Panel C: Sperm Whales Context Logistic vs Previous-Coda Lookup MLE (300 splits, alpha=0.20)
    wh_m = [("marginal_scp", "Marg.\nSCP"), ("call_mondrian_cp", "Call\nMCP"), ("mondrian_hcp", "Mondrian-\nHCP"), ("subsampled_cluster_mcp", "Sub-\nMCP")]
    xw = np.arange(len(wh_m))
    ctx = D["benchmark3_sperm_whales"]["context_logistic"]["lac"]["alpha_0.20"]["methods"]
    lkp = D["benchmark3_sperm_whales"]["prev_coda_lookup"]["lac"]["alpha_0.20"]["methods"]
    sc = [ctx[k]["avg_set_size"]["mean"] for k, _ in wh_m]
    sl = [lkp[k]["avg_set_size"]["mean"] for k, _ in wh_m]
    b5 = axes[2].bar(xw - 0.18, sl, width=0.34, color="#95a5a6", label="Prev-Coda Lookup MLE")
    b6 = axes[2].bar(xw + 0.18, sc, width=0.34, color="#145a32", label="Context Logistic (11D+Ctx)")
    for b in list(b5) + list(b6):
        v = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[2].set_xticks(xw); axes[2].set_xticklabels([l for _, l in wh_m], fontsize=8.0)
    axes[2].set_ylim(0, 8.6)
    axes[2].set_ylabel("Avg. Prediction Set Size (Max = 8.00)", fontsize=8.6)
    axes[2].set_title("C. Whales: Dialogue Context Shrinks Sets", fontsize=9.3, fontweight="bold")
    axes[2].legend(fontsize=7.3, loc="upper left", frameon=True)
    axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "fig3_efficiency_bandwidth_and_aps.png")


def plot_fig4():
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.5), dpi=300)

    # Panel A: Cluster-Support Floor (Pure Split vs True Held-Out 5-Fold Cluster-CV+ Dev clusters)
    zf_types = D["benchmark1_zebra_finches"]["meta"]["types"]
    m_split = [D["benchmark1_zebra_finches"]["biolingual_lda"]["lac"]["alpha_0.10"]["mean_cal_clusters_per_class"][c] for c in zf_types]
    m_cvp = [D["benchmark4_true_cluster_cv_plus"]["zebra_finches_biolingual_lda"]["mean_dev_clusters_per_class"][c] for c in zf_types]
    x = np.arange(len(zf_types))
    w = 0.36
    axes[0].bar(x - w / 2, m_split, width=w, color="#c0392b", alpha=0.85, label="Pure Split (11 cal birds; 5/8 < 9)")
    axes[0].bar(x + w / 2, m_cvp, width=w, color="#27ae60", alpha=0.90, label="Held-Out 5-Fold CV+ (20 dev birds; 8/8 >= 9)")
    axes[0].axhline(9.0, color="#2c3e50", ls="--", lw=1.4, label="90% Floor (m_y >= 9)")
    axes[0].axhline(4.0, color="#7f8c8d", ls=":", lw=1.2, label="80% Floor (m_y >= 4)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(zf_types, fontsize=8.3)
    axes[0].set_ylim(0, 24.0)
    axes[0].set_ylabel("Mean Calibration Birds per Class (m_y)", fontsize=9.0)
    axes[0].set_title("A. Finite-Sample Cluster-Support Floor (Zebra Finches)", fontsize=9.5, fontweight="bold")
    axes[0].legend(fontsize=7.0, loc="upper right", frameon=True)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    # Panel B: LDA Tail Artifact vs Logistic Regression under True Held-Out 5-Fold Cluster-CV+ (90%)
    cv = D["benchmark4_true_cluster_cv_plus"]
    models = [
        ("zebra_finches_biolingual_lda", "BioL 512D\nLDA", "#2980b9"),
        ("zebra_finches_biolingual_temp_lda", "BioL 512D\nTemp-LDA", "#5dade2"),
        ("zebra_finches_biolingual_logreg", "BioL 512D\nLogReg", "#27ae60"),
        ("zebra_finches_raw196d_lda", "Raw 196D\nLDA", "#d35400"),
        ("zebra_finches_raw196d_logreg", "Raw 196D\nLogReg", "#e67e22"),
    ]
    xm = np.arange(len(models))
    sz_hcp = [cv[k]["methods"]["mondrian_hcp"]["avg_set_size"]["mean"] for k, _, _ in models]
    sz_sub = [cv[k]["methods"]["sub_mcp_cv_plus"]["avg_set_size"]["mean"] for k, _, _ in models]
    b1 = axes[1].bar(xm - 0.18, sz_hcp, width=0.34, color=[c for _, _, c in models], alpha=0.92, label="Mondrian-HCP CV+")
    b2 = axes[1].bar(xm + 0.18, sz_sub, width=0.34, color=[c for _, _, c in models], alpha=0.50, hatch="//", edgecolor="black", linewidth=0.5, label="Sub-MCP CV+")
    for b in list(b1) + list(b2):
        v = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[1].set_xticks(xm); axes[1].set_xticklabels([l for _, l, _ in models], fontsize=8.0)
    axes[1].set_ylim(0, 5.4)
    axes[1].set_ylabel("Avg. Set Size on Held-Out Unseen Birds (90% Target)", fontsize=8.6)
    axes[1].set_title("B. True Held-Out CV+ (90%): LDA Tail Artifact Resolved by LogReg", fontsize=9.5, fontweight="bold")
    axes[1].legend(fontsize=7.3, loc="upper right", frameon=True)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "fig4_cluster_support_floor_and_cvplus.png")


if __name__ == "__main__":
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
