"""Deterministic retrospective enrichment statistics for docking validation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def _validate_inputs(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate binary labels (0/1) and finite prediction scores oriented so higher = more active."""
    y = np.asarray(labels, dtype=int)
    s_raw = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s_raw.ndim != 1 or y.shape[0] != s_raw.shape[0]:
        raise ValueError("labels and scores must be 1D arrays of equal length.")
    if y.shape[0] < 2:
        raise ValueError("At least 2 samples are required.")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("labels must be strictly binary (0 or 1).")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive (1) and negative (0) samples are required.")
    if not np.all(np.isfinite(s_raw)):
        raise ValueError("All prediction scores must be finite.")
    s = -s_raw if lower_is_better else s_raw.copy()
    return y, s


def compute_roc_auc(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
) -> float:
    """Compute exact tie-aware ROC-AUC using average-rank Wilcoxon-Mann-Whitney formulation."""
    y, s = _validate_inputs(labels, scores, lower_is_better=lower_is_better)
    ranks = stats.rankdata(s, method="average")
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    auc = (float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_roc_curve_points(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
) -> dict[str, list[float]]:
    """Compute exact ROC curve (FPR, TPR, thresholds) handling ties cleanly."""
    y, s = _validate_inputs(labels, scores, lower_is_better=lower_is_better)
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    s_ord = s[order]

    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    distinct_idx = np.where(np.diff(s_ord))[0]
    thresh_idxs = np.r_[distinct_idx, y_ord.size - 1]
    tps = np.cumsum(y_ord)[thresh_idxs]
    fps = (1 + thresh_idxs) - tps

    fpr = np.r_[0.0, fps / n_neg].tolist()
    tpr = np.r_[0.0, tps / n_pos].tolist()
    return {"fpr": fpr, "tpr": tpr}


def compute_pr_auc(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
) -> float:
    """Compute exact Average Precision (step-wise PR-AUC) respecting ties."""
    y, s = _validate_inputs(labels, scores, lower_is_better=lower_is_better)
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    s_ord = s[order]

    n_pos = float(np.sum(y == 1))
    distinct_idx = np.where(np.diff(s_ord))[0]
    group_ends = np.r_[distinct_idx, y_ord.size - 1]

    tps = np.cumsum(y_ord)[group_ends]
    counts = group_ends + 1
    precisions = tps / counts
    recalls = tps / n_pos

    prev_recalls = np.r_[0.0, recalls[:-1]]
    ap = float(np.sum((recalls - prev_recalls) * precisions))
    return float(np.clip(ap, 0.0, 1.0))


def compute_bedroc(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    alpha: float = 20.0,
    lower_is_better: bool = True,
) -> float:
    """Compute Truchon & Bayly (2007) BEDROC(alpha) with exact tie-averaged ranks."""
    if alpha <= 0.0:
        raise ValueError("alpha must be positive.")
    y, s = _validate_inputs(labels, scores, lower_is_better=lower_is_better)
    n_total = len(y)
    n_pos = int(np.sum(y == 1))
    ra = n_pos / float(n_total)

    # Descending order rank: 0-indexed position r_i in [0, N-1] using average rank on ties
    desc_ranks = stats.rankdata(-s, method="average") - 1.0
    pos_ranks = desc_ranks[y == 1]

    ri = float(np.sum(np.exp(-alpha * (pos_ranks + 1.0) / float(n_total))))
    # Fallback / exact discrete Truchon-Bayly denominator (RDKit CalcBEDROC convention)
    # Using s_a = sum_{i=1..n_total} (pos weight * exp(-alpha * r_i / N)) with RIE formulation:
    denom_sum = (1.0 - math.exp(-alpha)) / (math.exp(alpha / float(n_total)) - 1.0)
    rie = (ri / float(n_pos)) / ((1.0 / float(n_total)) * denom_sum)

    # Minimum and maximum attainable RIE for (n_pos, n_total, alpha)
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha))) if ra < 1.0 else 1.0
    exp_ra = math.exp(-alpha * ra)
    exp_all = math.exp(-alpha)
    rie_max = (1.0 - exp_ra) / (ra * (1.0 - exp_all))

    denom = rie_max - rie_min
    if abs(denom) < 1e-12:
        return 0.0
    bedroc = (rie - rie_min) / denom
    return float(np.clip(bedroc, 0.0, 1.0))


def compute_enrichment_factor(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    fraction: float,
    lower_is_better: bool = True,
) -> float:
    """Compute Enrichment Factor EF_x at top fraction x (e.g., 0.01, 0.05, 0.10), tie-unbiased."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must be in (0, 1].")
    y, s = _validate_inputs(labels, scores, lower_is_better=lower_is_better)
    n_total = len(y)
    n_pos = int(np.sum(y == 1))
    k = max(1, int(math.ceil(n_total * fraction)))

    # Group by descending score so exact boundary ties contribute expected hit fraction
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]

    hits = 0.0
    seen = 0
    i = 0
    while i < n_total and seen < k:
        j = i + 1
        while j < n_total and s_ord[j] == s_ord[i]:
            j += 1
        group_size = j - i
        group_pos = float(np.sum(y_ord[i:j]))
        take = min(group_size, k - seen)
        hits += group_pos * (take / float(group_size))
        seen += take
        i = j

    baseline = n_pos / float(n_total)
    return float((hits / float(k)) / baseline)


def evaluate_enrichment_suite(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
    n_bootstrap: int = 1000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, BEDROC(20), EF(1%/5%/10%/20%), Mann-Whitney U, and stratified 95% CIs."""
    y, s = _validate_inputs(labels, scores, lower_is_better=lower_is_better)
    n_total = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    roc_auc = compute_roc_auc(labels, scores, lower_is_better=lower_is_better)
    pr_auc = compute_pr_auc(labels, scores, lower_is_better=lower_is_better)
    bedroc_20 = compute_bedroc(labels, scores, alpha=20.0, lower_is_better=lower_is_better)
    ef1 = compute_enrichment_factor(labels, scores, fraction=0.01, lower_is_better=lower_is_better)
    ef5 = compute_enrichment_factor(labels, scores, fraction=0.05, lower_is_better=lower_is_better)
    ef10 = compute_enrichment_factor(labels, scores, fraction=0.10, lower_is_better=lower_is_better)
    ef20 = compute_enrichment_factor(labels, scores, fraction=0.20, lower_is_better=lower_is_better)
    mw = stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="greater")

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)

    boot_roc: list[float] = []
    boot_pr: list[float] = []
    boot_bed: list[float] = []
    y_boot = np.r_[np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)]
    raw_arr = np.asarray(scores, dtype=float)
    for _ in range(int(n_bootstrap)):
        pi = rng.choice(pos_idx, size=n_pos, replace=True)
        ni = rng.choice(neg_idx, size=n_neg, replace=True)
        sb = raw_arr[np.r_[pi, ni]]
        boot_roc.append(compute_roc_auc(y_boot, sb, lower_is_better=lower_is_better))
        boot_pr.append(compute_pr_auc(y_boot, sb, lower_is_better=lower_is_better))
        boot_bed.append(compute_bedroc(y_boot, sb, alpha=20.0, lower_is_better=lower_is_better))

    def _ci(vals: list[float]) -> list[float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    raw_pos = raw_arr[y == 1]
    raw_neg = raw_arr[y == 0]
    return {
        "n_total": n_total,
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "positive_base_rate": round(n_pos / float(n_total), 4),
        "positive_score_median": round(float(np.median(raw_pos)), 4),
        "negative_score_median": round(float(np.median(raw_neg)), 4),
        "median_score_separation": round(float(np.median(raw_pos) - np.median(raw_neg)), 4),
        "roc_auc": round(roc_auc, 4),
        "roc_auc_95ci": _ci(boot_roc),
        "pr_auc": round(pr_auc, 4),
        "pr_auc_95ci": _ci(boot_pr),
        "bedroc_alpha20": round(bedroc_20, 4),
        "bedroc_alpha20_95ci": _ci(boot_bed),
        "ef_1pct": round(ef1, 4),
        "ef_5pct": round(ef5, 4),
        "ef_10pct": round(ef10, 4),
        "ef_20pct": round(ef20, 4),
        "mannwhitney_u_stat": float(mw.statistic),
        "mannwhitney_one_sided_pvalue": float(mw.pvalue),
        "roc_curve": compute_roc_curve_points(labels, scores, lower_is_better=lower_is_better),
    }
