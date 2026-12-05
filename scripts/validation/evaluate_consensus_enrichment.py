"""Evaluate single-engine and multi-engine rank/z-score consensus enrichment on 193 human CysLT1R (Q9Y271) benchmark ligands."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.enrichment import evaluate_enrichment_suite

VINA_CSV = ROOT / "records" / "validation" / "enrichment_q9y271_vina.csv"
AD4_CSV = ROOT / "records" / "validation" / "enrichment_q9y271_ad4.csv"
RXDOCK_CSV = ROOT / "records" / "validation" / "enrichment_q9y271_rxdock.csv"
OUT_JSON = ROOT / "records" / "validation" / "enrichment_q9y271_consensus.json"


def _load_by_sid(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {r["state_id"]: r for r in csv.DictReader(handle)}


def _rank_lower_is_better(vals: list[float]) -> np.ndarray:
    """Return 1-based average ranks where 1 = most favorable (most negative) score."""
    return stats.rankdata(np.asarray(vals, dtype=float), method="average")


def _zscore_lower_is_better(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    std = float(np.std(arr, ddof=0))
    if std <= 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _eval_consensus_panel(
    panel_sids: list[str],
    labels: list[int],
    engine_scores: dict[str, list[float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, vals in engine_scores.items():
        out[f"single_{name}"] = evaluate_enrichment_suite(labels, vals, lower_is_better=True)

    combos = [
        ("vina_plus_ad4", ("vina", "ad4")),
        ("vina_plus_rxdock_total", ("vina", "rxdock_total")),
        ("vina_plus_rxdock_inter", ("vina", "rxdock_inter")),
        ("ad4_plus_rxdock_total", ("ad4", "rxdock_total")),
        ("ad4_plus_rxdock_inter", ("ad4", "rxdock_inter")),
        ("all3_vina_ad4_rxdock_total", ("vina", "ad4", "rxdock_total")),
        ("all3_vina_ad4_rxdock_inter", ("vina", "ad4", "rxdock_inter")),
    ]
    for cname, keys in combos:
        if not all(k in engine_scores for k in keys):
            continue
        ranks = [_rank_lower_is_better(engine_scores[k]) for k in keys]
        zscores = [_zscore_lower_is_better(engine_scores[k]) for k in keys]
        mean_rank = np.mean(ranks, axis=0).tolist()
        recip_rank = np.mean([1.0 / (r + 10.0) for r in ranks], axis=0).tolist()  # RRF k=10
        mean_z = np.mean(zscores, axis=0).tolist()
        out[f"consensus_{cname}_mean_rank"] = evaluate_enrichment_suite(labels, mean_rank, lower_is_better=True)
        out[f"consensus_{cname}_rrf_k10"] = evaluate_enrichment_suite(labels, recip_rank, lower_is_better=False)
        out[f"consensus_{cname}_mean_zscore"] = evaluate_enrichment_suite(labels, mean_z, lower_is_better=True)
    return out


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.overwrite and OUT_JSON.exists():
        raise FileExistsError(f"Refusing to overwrite existing consensus enrichment record: {OUT_JSON}")

    vina = _load_by_sid(VINA_CSV)
    ad4 = _load_by_sid(AD4_CSV)
    rxdock = _load_by_sid(RXDOCK_CSV)
    common_sids = sorted(set(vina) & set(ad4) & set(rxdock))
    if len(common_sids) != 193:
        raise ValueError(f"Expected 193 common Q9Y271 benchmark ligands across all 3 engines, got {len(common_sids)}")

    def _subset_scores(roles: set[str]) -> tuple[list[str], list[int], dict[str, list[float]]]:
        sids = [s for s in common_sids if vina[s]["role"] in roles]
        labels = [int(vina[s]["label"]) for s in sids]
        scores = {
            "vina": [float(vina[s]["vina_score_kcal_mol"]) for s in sids],
            "ad4": [float(ad4[s]["primary_score"]) for s in sids],
            "rxdock_total": [float(rxdock[s]["primary_score"]) for s in sids],
            "rxdock_inter": [float(rxdock[s]["secondary_score"]) for s in sids],
        }
        return sids, labels, scores

    s_dec, y_dec, sc_dec = _subset_scores({"active_diverse", "matched_decoy"})
    s_ina, y_ina, sc_ina = _subset_scores({"active_diverse", "confirmed_inactive"})

    # Inter-engine score correlations across all 193 ligands
    all_v = [float(vina[s]["vina_score_kcal_mol"]) for s in common_sids]
    all_a = [float(ad4[s]["primary_score"]) for s in common_sids]
    all_rt = [float(rxdock[s]["primary_score"]) for s in common_sids]
    all_ri = [float(rxdock[s]["secondary_score"]) for s in common_sids]

    def _corr(x: list[float], y: list[float]) -> dict[str, float]:
        rho, p_rho = stats.spearmanr(x, y)
        tau, p_tau = stats.kendalltau(x, y)
        return {
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(f"{p_rho:.3e}"),
            "kendall_tau": round(float(tau), 4),
            "kendall_p": float(f"{p_tau:.3e}"),
        }

    result = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "enrichment_q9y271_consensus",
        "n_common_ligands": len(common_sids),
        "inter_engine_correlations_all_193": {
            "vina_vs_ad4": _corr(all_v, all_a),
            "vina_vs_rxdock_total": _corr(all_v, all_rt),
            "vina_vs_rxdock_inter": _corr(all_v, all_ri),
            "ad4_vs_rxdock_total": _corr(all_a, all_rt),
            "ad4_vs_rxdock_inter": _corr(all_a, all_ri),
        },
        "panel_actives_vs_matched_decoys": _eval_consensus_panel(s_dec, y_dec, sc_dec),
        "panel_actives_vs_human_inactives": _eval_consensus_panel(s_ina, y_ina, sc_ina),
    }

    mode = "w" if args.overwrite else "x"
    with OUT_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    print("=== Q9Y271 MULTI-ENGINE CONSENSUS ENRICHMENT SUMMARY ===", flush=True)
    for panel_name, key in [
        ("Matched -1 Decoys (22 vs 110)", "panel_actives_vs_matched_decoys"),
        ("Confirmed Human Inactives (22 vs 24)", "panel_actives_vs_human_inactives"),
    ]:
        print(f"\n[{panel_name}]", flush=True)
        for mname, metrics in result[key].items():
            if mname.startswith("single_") or mname.endswith("_mean_rank") or mname.endswith("_mean_zscore"):
                print(
                    f"  {mname:<40s} ROC-AUC={metrics['roc_auc']:.4f} "
                    f"CI={metrics['roc_auc_95ci']} BEDROC20={metrics['bedroc_alpha20']:.4f} EF5={metrics['ef_5pct']:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
