"""Build Stage 2 full-87 orthogonal consensus (Vina + AD4 + RxDock), multi-seed pose RMSD, exact-pose PoseBusters QC, and M01c referenced provenance."""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from rdkit import Chem
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.validation import compute_receptor_frame_rmsd

VINA_DRY_CSV = ROOT / "records" / "screening" / "screening_87_vina_dry.csv"
PRIO_V2_CSV = ROOT / "records" / "archive" / "candidate_prioritization_v2.csv"
REF_PROV_CSV = ROOT / "records" / "curation" / "plant_occurrence_audit.csv"
AD4_CSV = ROOT / "records" / "screening" / "screening_87_ad4_dry.csv"
AD4_JSON = ROOT / "records" / "screening" / "screening_87_ad4_dry.json"
RXDOCK_CSV = ROOT / "records" / "screening" / "screening_87_rxdock_dry.csv"
RXDOCK_JSON = ROOT / "records" / "screening" / "screening_87_rxdock_dry.json"
CONS_ENCH_JSON = ROOT / "records" / "validation" / "enrichment_q9y271_consensus.json"

VINA_DOCK_DIR = ROOT / "outputs" / "docking" / "screening-87-dry-001"
AD4_DOCK_DIR = ROOT / "outputs" / "docking" / "screening-87-ad4-001"
RXDOCK_DOCK_DIR = ROOT / "outputs" / "docking" / "screening-87-rxdock-001"
RECEPTOR_PDB = ROOT / "inputs" / "prepared" / "6rz4" / "refined-protonated-dry-qc.pdb"
EVAL_PYTHON = ROOT / "tools" / "eval-venv" / "bin" / "python"
PB_RUNNER = ROOT / "scripts" / "run_posebusters_batch.py"

OUT_CSV = ROOT / "records" / "archive" / "orthogonal_consensus_87.csv"
OUT_JSON = ROOT / "records" / "archive" / "orthogonal_consensus_87.json"

MATCHED_SEEDS = (101, 202, 303)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_top1_mol(sdf_path: Path) -> Chem.Mol:
    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True) if m is not None]
    if not mols:
        raise ValueError(f"No valid pose loaded from {sdf_path}")
    return mols[0]


def _load_vina_matched_3seed(state_id: str) -> tuple[float, int, Path]:
    """Compute Vina median top-1 score and representative pose strictly over matched seeds (101, 202, 303)."""
    seed_scores: list[tuple[int, float]] = []
    for seed in MATCHED_SEEDS:
        meta_path = VINA_DOCK_DIR / state_id / f"seed-{seed}" / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing Vina metadata for matched seed {seed}: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        seed_scores.append((seed, float(meta["scores"][0]["affinity_kcal_mol"])))
    med_score = float(statistics.median([sc for _, sc in seed_scores]))
    best_seed, _ = min(seed_scores, key=lambda pair: (abs(pair[1] - med_score), pair[0]))
    return med_score, best_seed, VINA_DOCK_DIR / state_id / f"seed-{best_seed}" / "poses.sdf"


def _min_cross_seed_rmsd(mols_a: list[Chem.Mol], mols_b: list[Chem.Mol]) -> float:
    """Minimum symmetry-corrected fixed-receptor-frame heavy-atom RMSD across all 3x3 seed pose pairs."""
    best = float("inf")
    for ma in mols_a:
        for mb in mols_b:
            r = float(compute_receptor_frame_rmsd(ma, mb, allow_protonation_mismatch=False)["rmsd_heavy_symmetry_angstrom"])
            if r < best:
                best = r
    return round(best, 4)


def _corr(x: list[float], y: list[float]) -> dict[str, float]:
    rho, p_rho = stats.spearmanr(x, y)
    tau, p_tau = stats.kendalltau(x, y)
    r_p, p_p = stats.pearsonr(x, y)
    return {
        "n": len(x),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{p_rho:.3e}"),
        "kendall_tau": round(float(tau), 4),
        "kendall_p": float(f"{p_tau:.3e}"),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(f"{p_p:.3e}"),
    }


def _pose_uncertainty_label(min_rmsd: float, max_rmsd: float) -> str:
    if max_rmsd <= 2.0:
        return "all_3_methods_within_2A"
    if min_rmsd <= 2.0:
        return "two_methods_within_2A"
    if min_rmsd <= 3.5:
        return "moderate_pose_spread_2_to_3_5A"
    return "high_pose_uncertainty_gt_3_5A"


def main() -> None:
    if OUT_CSV.exists() or OUT_JSON.exists():
        raise FileExistsError(f"Refusing to overwrite existing orthogonal consensus outputs: {OUT_CSV} / {OUT_JSON}")

    with VINA_DRY_CSV.open("r", encoding="utf-8", newline="") as handle:
        vina_by_code = {
            r["parent_code"]: r for r in csv.DictReader(handle) if r["in_refined_ph7_4_branch"] == "True"
        }
    with PRIO_V2_CSV.open("r", encoding="utf-8", newline="") as handle:
        prio_by_code = {r["code"]: r for r in csv.DictReader(handle)}
    with REF_PROV_CSV.open("r", encoding="utf-8", newline="") as handle:
        ref_prov_by_code = {r["code"]: r for r in csv.DictReader(handle)}
    with AD4_CSV.open("r", encoding="utf-8", newline="") as handle:
        ad4_by_code = {r["code"]: r for r in csv.DictReader(handle)}
    with RXDOCK_CSV.open("r", encoding="utf-8", newline="") as handle:
        rxdock_by_code = {r["code"]: r for r in csv.DictReader(handle)}

    ad4_meta = json.loads(AD4_JSON.read_text(encoding="utf-8"))
    rxdock_meta = json.loads(RXDOCK_JSON.read_text(encoding="utf-8"))
    cons_ench = json.loads(CONS_ENCH_JSON.read_text(encoding="utf-8"))

    codes = sorted(
        set(vina_by_code) & set(ad4_by_code) & set(rxdock_by_code) & set(prio_by_code) & set(ref_prov_by_code)
    )
    if len(codes) != 87:
        raise ValueError(f"Expected 87 common refined pH 7.4 compounds across all tables, got {len(codes)}")

    # 1. Compute matched 3-seed (101, 202, 303) medians across all 3 scoring approaches
    vina_3seed_info: dict[str, tuple[float, int, Path]] = {
        c: _load_vina_matched_3seed(vina_by_code[c]["state_id"]) for c in codes
    }
    v_scores = np.array([vina_3seed_info[c][0] for c in codes], dtype=float)
    v_scores_5seed_ref = np.array([float(vina_by_code[c]["median_top1_score_kcal_mol"]) for c in codes], dtype=float)
    a_scores = np.array([float(ad4_by_code[c]["median_primary_score"]) for c in codes], dtype=float)
    r_inter_scores = np.array([float(rxdock_by_code[c]["median_primary_score"]) for c in codes], dtype=float)
    r_total_scores = np.array([float(rxdock_by_code[c]["median_secondary_score"]) for c in codes], dtype=float)

    v_ranks = stats.rankdata(v_scores, method="average")
    a_ranks = stats.rankdata(a_scores, method="average")
    r_inter_ranks = stats.rankdata(r_inter_scores, method="average")
    r_total_ranks = stats.rankdata(r_total_scores, method="average")

    v_z = (v_scores - np.mean(v_scores)) / np.std(v_scores, ddof=0)
    a_z = (a_scores - np.mean(a_scores)) / np.std(a_scores, ddof=0)
    r_inter_z = (r_inter_scores - np.mean(r_inter_scores)) / np.std(r_inter_scores, ddof=0)
    r_total_z = (r_total_scores - np.mean(r_total_scores)) / np.std(r_total_scores, ddof=0)

    # Primary consensus: averaged rank of Vina + AD4 + RxDock SCORE.INTER (tie-broken by mean z-score)
    mean_rank_3 = (v_ranks + a_ranks + r_inter_ranks) / 3.0
    rank_sum_3 = v_ranks + a_ranks + r_inter_ranks
    rrf_k10_3 = (1.0 / (v_ranks + 10.0) + 1.0 / (a_ranks + 10.0) + 1.0 / (r_inter_ranks + 10.0)) / 3.0
    mean_z_3 = (v_z + a_z + r_inter_z) / 3.0
    mean_rank_ad4_rx = (a_ranks + r_inter_ranks) / 2.0
    mean_rank_3_rxtotal = (v_ranks + a_ranks + r_total_ranks) / 3.0

    consensus_order_rank = stats.rankdata(mean_rank_3, method="min").astype(int)
    consensus_order_z = stats.rankdata(mean_z_3, method="min").astype(int)
    consensus_order_rrf = stats.rankdata(-rrf_k10_3, method="min").astype(int)
    consensus_order_ad4_rx = stats.rankdata(mean_rank_ad4_rx, method="min").astype(int)

    # 2. Run PoseBusters 0.6.5 directly on ALL 261 exact representative poses (87 Vina + 87 AD4 + 87 RxDock)
    pb_manifest: list[dict[str, Any]] = []
    vina_rep_map: dict[str, tuple[int, Path]] = {}
    for c in codes:
        _, v_seed, v_sdf = vina_3seed_info[c]
        vina_rep_map[c] = (v_seed, v_sdf)
        pb_manifest.append({"key": f"vina__{c}", "sdf": str(v_sdf), "pose_index": 0})
        pb_manifest.append({"key": f"ad4__{c}", "sdf": str(ROOT / ad4_by_code[c]["representative_pose_sdf"]), "pose_index": 0})
        pb_manifest.append({"key": f"rxdock__{c}", "sdf": str(ROOT / rxdock_by_code[c]["representative_pose_sdf"]), "pose_index": 0})

    print(
        f"[Stage 2 Consensus] Running PoseBusters 0.6.5 on all {len(pb_manifest)} exact representative poses "
        f"(87 Vina + 87 AD4 + 87 RxDock)...",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        man_path = Path(tmp) / "pb_manifest.json"
        out_path = Path(tmp) / "pb_out.json"
        man_path.write_text(json.dumps(pb_manifest, indent=2), encoding="utf-8")
        proc = subprocess.run(
            [str(EVAL_PYTHON), str(PB_RUNNER), "--manifest", str(man_path), "--receptor", str(RECEPTOR_PDB), "--output", str(out_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"PoseBusters batch failed:\n{proc.stdout}\n{proc.stderr}")
        pb_data = json.loads(out_path.read_text(encoding="utf-8"))

    # 3. Compute BOTH representative-pose RMSD and all-pair (3x3 seeds) minimum inter-method RMSD across all 87 compounds
    print(
        "[Stage 2 Consensus] Computing fixed-receptor-frame representative and all-pair (3x3 seed) inter-method pose RMSDs...",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(codes):
        vr = vina_by_code[c]
        ar = ad4_by_code[c]
        rr = rxdock_by_code[c]
        pr = prio_by_code[c]
        rp = ref_prov_by_code[c]
        sid = vr["state_id"]

        v_seed, v_sdf = vina_rep_map[c]
        a_sdf = ROOT / ar["representative_pose_sdf"]
        r_sdf = ROOT / rr["representative_pose_sdf"]

        m_v = _load_top1_mol(v_sdf)
        m_a = _load_top1_mol(a_sdf)
        m_r = _load_top1_mol(r_sdf)

        rmsd_va = round(float(compute_receptor_frame_rmsd(m_v, m_a, allow_protonation_mismatch=False)["rmsd_heavy_symmetry_angstrom"]), 4)
        rmsd_vr = round(float(compute_receptor_frame_rmsd(m_v, m_r, allow_protonation_mismatch=False)["rmsd_heavy_symmetry_angstrom"]), 4)
        rmsd_ar = round(float(compute_receptor_frame_rmsd(m_a, m_r, allow_protonation_mismatch=False)["rmsd_heavy_symmetry_angstrom"]), 4)

        pair_vals = [rmsd_va, rmsd_vr, rmsd_ar]
        min_pair = min(pair_vals)
        med_pair = round(float(statistics.median(pair_vals)), 4)
        max_pair = max(pair_vals)

        # All-pair (3x3 seed) pose RMSD across matched seeds [101, 202, 303]
        v_all_mols = [_load_top1_mol(VINA_DOCK_DIR / sid / f"seed-{s}" / "poses.sdf") for s in MATCHED_SEEDS]
        a_all_mols = [_load_top1_mol(AD4_DOCK_DIR / sid / f"seed-{s}" / "poses.sdf") for s in MATCHED_SEEDS]
        r_all_mols = [_load_top1_mol(RXDOCK_DOCK_DIR / sid / f"seed-{s}" / "poses.sdf") for s in MATCHED_SEEDS]

        allseed_va = _min_cross_seed_rmsd(v_all_mols, a_all_mols)
        allseed_vr = _min_cross_seed_rmsd(v_all_mols, r_all_mols)
        allseed_ar = _min_cross_seed_rmsd(a_all_mols, r_all_mols)
        allseed_min = min(allseed_va, allseed_vr, allseed_ar)
        allseed_max = max(allseed_va, allseed_vr, allseed_ar)

        pb_v = pb_data["results"][f"vina__{c}"]
        pb_a = pb_data["results"][f"ad4__{c}"]
        pb_r = pb_data["results"][f"rxdock__{c}"]
        pb_v_pass = bool(pb_v["pb_all_dock_checks_pass"])
        pb_a_pass = bool(pb_a["pb_all_dock_checks_pass"])
        pb_r_pass = bool(pb_r["pb_all_dock_checks_pass"])
        pb_all3_pass = pb_v_pass and pb_a_pass and pb_r_pass

        rows.append(
            {
                "consensus_rank_mean_rank": int(consensus_order_rank[idx]),
                "consensus_rank_zscore": int(consensus_order_z[idx]),
                "consensus_rank_rrf_k10": int(consensus_order_rrf[idx]),
                "consensus_rank_ad4_rxdock": int(consensus_order_ad4_rx[idx]),
                "code": c,
                "state_id": sid,
                "source_name": pr["source_name"],
                "pubchem_cid": vr["pubchem_cid"],
                "formal_charge": int(vr["formal_charge"]),
                "heavy_atoms": int(vr["heavy_atoms"]),
                "rotatable_bonds": int(vr["rotatable_bonds"]),
                "documented_in_plants_np_db": rp["documented_in_plants_np_db"],
                "referenced_provenance_tier": rp["referenced_provenance_tier"],
                "ms_confidence_level": rp["ms_confidence_level"],
                "literature_source_paper": pr["literature_source_paper"],
                "ertl_np_likeness_score": float(rp["ertl_np_likeness_score"]),
                "npclassifier_pathway": rp["npclassifier_pathway"],
                "np_databases_matched": rp["np_databases_matched"],
                "antidesma_species_count": int(rp["antidesma_species_count"]),
                "phyllanthaceae_species_count": int(rp["phyllanthaceae_species_count"]),
                "plant_species_count": int(rp["plant_species_count"]),
                "animal_species_count": int(rp["animal_species_count"]),
                "legacy_keyword_flag_deprecated": pr["legacy_keyword_flag"],
                "vina_median_kcal_mol": round(float(v_scores[idx]), 4),
                "vina_5seed_ref_kcal_mol": round(float(v_scores_5seed_ref[idx]), 4),
                "vina_rank": round(float(v_ranks[idx]), 1),
                "vina_zscore": round(float(v_z[idx]), 4),
                "ad4_median_kcal_mol": round(float(a_scores[idx]), 4),
                "ad4_rank": round(float(a_ranks[idx]), 1),
                "ad4_zscore": round(float(a_z[idx]), 4),
                "rxdock_inter_median": round(float(r_inter_scores[idx]), 4),
                "rxdock_inter_rank": round(float(r_inter_ranks[idx]), 1),
                "rxdock_inter_zscore": round(float(r_inter_z[idx]), 4),
                "rxdock_total_median": round(float(r_total_scores[idx]), 4),
                "rxdock_total_rank": round(float(r_total_ranks[idx]), 1),
                "consensus_mean_rank_3": round(float(mean_rank_3[idx]), 3),
                "consensus_rank_sum_3": round(float(rank_sum_3[idx]), 1),
                "consensus_rrf_k10_3": round(float(rrf_k10_3[idx]), 5),
                "consensus_mean_zscore_3": round(float(mean_z_3[idx]), 4),
                "consensus_mean_rank_3_rxtotal": round(float(mean_rank_3_rxtotal[idx]), 3),
                "rank_gain_vs_vina": 0.0,
                "rmsd_vina_vs_ad4_angstrom": rmsd_va,
                "rmsd_vina_vs_rxdock_angstrom": rmsd_vr,
                "rmsd_ad4_vs_rxdock_angstrom": rmsd_ar,
                "min_inter_engine_rmsd_angstrom": min_pair,
                "median_inter_engine_rmsd_angstrom": med_pair,
                "max_inter_engine_rmsd_angstrom": max_pair,
                "inter_engine_pose_uncertainty_tier": _pose_uncertainty_label(min_pair, max_pair),
                "allseed_min_rmsd_va_angstrom": allseed_va,
                "allseed_min_rmsd_vr_angstrom": allseed_vr,
                "allseed_min_rmsd_ar_angstrom": allseed_ar,
                "allseed_min_any_pair_rmsd_angstrom": allseed_min,
                "allseed_pose_uncertainty_tier": _pose_uncertainty_label(allseed_min, allseed_max),
                "vina_knt_tanimoto": float(pr["consensus_tanimoto_all_vs_knt"]),
                "ad4_knt_tanimoto": float(ar["median_tanimoto_all_vs_knt"]),
                "rxdock_knt_tanimoto": float(rr["median_tanimoto_all_vs_knt"]),
                "vina_posebusters_pass": pb_v_pass,
                "vina_posebusters_failed": ";".join(pb_v["failed_checks"]),
                "ad4_posebusters_pass": pb_a_pass,
                "ad4_posebusters_failed": ";".join(pb_a["failed_checks"]),
                "rxdock_posebusters_pass": pb_r_pass,
                "rxdock_posebusters_failed": ";".join(pb_r["failed_checks"]),
                "posebusters_all3_engines_pass": pb_all3_pass,
                "posebusters_engines_passed_count": int(pb_v_pass) + int(pb_a_pass) + int(pb_r_pass),
                "qed": float(pr["qed"]),
                "sa_score": float(pr["sa_score"]),
                "medchem_clean_no_pains_brenk": pr["medchem_clean_no_pains_brenk"] == "True",
                "admet_herg": float(pr["admet_herg"]),
                "admet_dili": float(pr["admet_dili"]),
                "historical_thesis_ad4_kcal_mol": vr["historical_thesis_ad4_kcal_mol"],
                "historical_thesis_vina_kcal_mol": vr["historical_thesis_vina_kcal_mol"],
                "vina_rep_seed": v_seed,
                "ad4_rep_seed": int(ar["representative_seed"]),
                "rxdock_rep_seed": int(rr["representative_seed"]),
            }
        )

    rows.sort(key=lambda r: (r["consensus_mean_rank_3"], r["consensus_mean_zscore_3"], r["code"]))
    for seq_rank, row in enumerate(rows, start=1):
        row["consensus_rank_final"] = seq_rank
        row["rank_gain_vs_vina"] = round(row["vina_rank"] - seq_rank, 1)

    fieldnames = ["consensus_rank_final"] + [k for k in rows[0].keys() if k != "consensus_rank_final"]
    with OUT_CSV.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    hist_ad4_pairs = [
        (float(r["ad4_median_kcal_mol"]), float(r["historical_thesis_ad4_kcal_mol"]))
        for r in rows
        if r["historical_thesis_ad4_kcal_mol"] not in ("", None)
    ]
    hist_vina_pairs = [
        (float(r["vina_median_kcal_mol"]), float(r["historical_thesis_vina_kcal_mol"]))
        for r in rows
        if r["historical_thesis_vina_kcal_mol"] not in ("", None)
    ]

    rep_tier_counts: dict[str, int] = {}
    allseed_tier_counts: dict[str, int] = {}
    plant_binary_counts: dict[str, int] = {}
    for r in rows:
        t1 = r["inter_engine_pose_uncertainty_tier"]
        t2 = r["allseed_pose_uncertainty_tier"]
        tb = r["documented_in_plants_np_db"]
        rep_tier_counts[t1] = rep_tier_counts.get(t1, 0) + 1
        allseed_tier_counts[t2] = allseed_tier_counts.get(t2, 0) + 1
        plant_binary_counts[tb] = plant_binary_counts.get(tb, 0) + 1

    climbers = [
        {
            "code": r["code"],
            "source_name": r["source_name"],
            "vina_rank": r["vina_rank"],
            "ad4_rank": r["ad4_rank"],
            "rxdock_inter_rank": r["rxdock_inter_rank"],
            "consensus_rank_final": r["consensus_rank_final"],
            "rank_gain_vs_vina": r["rank_gain_vs_vina"],
            "min_inter_engine_rmsd_angstrom": r["min_inter_engine_rmsd_angstrom"],
            "allseed_min_any_pair_rmsd_angstrom": r["allseed_min_any_pair_rmsd_angstrom"],
            "posebusters_all3_engines_pass": r["posebusters_all3_engines_pass"],
            "documented_in_plants_np_db": r["documented_in_plants_np_db"],
            "ertl_np_likeness_score": r["ertl_np_likeness_score"],
        }
        for r in rows
        if r["consensus_rank_final"] <= 25 and r["rank_gain_vs_vina"] >= 5.0
    ]
    climbers.sort(key=lambda x: -x["rank_gain_vs_vina"])

    fallers = [
        {
            "code": r["code"],
            "source_name": r["source_name"],
            "vina_rank": r["vina_rank"],
            "ad4_rank": r["ad4_rank"],
            "rxdock_inter_rank": r["rxdock_inter_rank"],
            "consensus_rank_final": r["consensus_rank_final"],
            "rank_gain_vs_vina": r["rank_gain_vs_vina"],
            "min_inter_engine_rmsd_angstrom": r["min_inter_engine_rmsd_angstrom"],
            "allseed_min_any_pair_rmsd_angstrom": r["allseed_min_any_pair_rmsd_angstrom"],
            "posebusters_all3_engines_pass": r["posebusters_all3_engines_pass"],
            "vina_posebusters_pass": r["vina_posebusters_pass"],
            "ad4_posebusters_pass": r["ad4_posebusters_pass"],
            "rxdock_posebusters_pass": r["rxdock_posebusters_pass"],
            "documented_in_plants_np_db": r["documented_in_plants_np_db"],
            "ertl_np_likeness_score": r["ertl_np_likeness_score"],
        }
        for r in rows
        if r["vina_rank"] <= 15 and r["rank_gain_vs_vina"] <= -4.0
    ]
    fallers.sort(key=lambda x: x["rank_gain_vs_vina"])

    ebc_row = next(r for r in rows if r["code"] == "EBC")
    pra_row = next(r for r in rows if r["code"] == "PRA")

    # Exact benchmark metrics matching the exact primary consensus formula used here
    dec_exact = cons_ench["panel_actives_vs_matched_decoys"]["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]
    ina_exact = cons_ench["panel_actives_vs_human_inactives"]["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]

    summary = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "milestone": "Stage2_Orthogonal_Consensus_Full87",
        "n_compounds": len(rows),
        "matched_replicate_seeds": list(MATCHED_SEEDS),
        "consensus_architecture": (
            "Three scoring approaches across two independent docking engines: AutoDock Vina 1.2.7 search engine "
            "evaluating both Vina and AutoDock4.2 (AutoGrid4) scoring functions, plus RxDock 2013.1.1 GA/MC/Simplex engine."
        ),
        "engine_search_settings": {
            "vina": "AutoDock Vina 1.2.7 (scoring=vina, exhaustiveness=32, seeds=[101, 202, 303] matched subset of M05)",
            "ad4": "AutoDock Vina 1.2.7 (scoring=ad4 + AutoGrid4 maps, exhaustiveness=8, seeds=[101, 202, 303])",
            "rxdock": "RxDock 2013.1.1 (dock.prm, n_runs=35, bound pose ranked by total SCORE, screened by SCORE.INTER, seeds=[101, 202, 303])",
        },
        "consensus_method": (
            "Equal-weight averaged rank of Vina + AD4 + RxDock SCORE.INTER over the exact same 3 replicate seeds [101, 202, 303] "
            "(tie-broken by mean within-method z-score). Raw scores are never averaged across incompatible units."
        ),
        "retrospective_m04b_v2_benchmark_exact_formula": {
            "formula_key": "consensus_all3_vina_ad4_rxdock_inter_mean_rank",
            "calibration_note": (
                "Retrospective calibration on M04b v2 (193 ligands); multiple consensus formulas were evaluated on the same "
                "benchmark before selecting averaged ranks of Vina + AD4 + RxDock SCORE.INTER."
            ),
            "matched_decoys_roc_auc": dec_exact["roc_auc"],
            "matched_decoys_roc_auc_95ci": dec_exact["roc_auc_95ci"],
            "matched_decoys_bedroc_alpha20": dec_exact["bedroc_alpha20"],
            "matched_decoys_ef_5pct": dec_exact["ef_5pct"],
            "human_inactives_roc_auc": ina_exact["roc_auc"],
            "human_inactives_roc_auc_95ci": ina_exact["roc_auc_95ci"],
            "human_inactives_bedroc_alpha20": ina_exact["bedroc_alpha20"],
        },
        "positive_control_calibration_production_settings": {
            "pra_ad4_crystal_rmsds_by_seed_angstrom": ad4_meta["pra_crystal_rmsds_by_seed_angstrom"],
            "pra_ad4_median_crystal_rmsd_angstrom": ad4_meta["pra_median_crystal_rmsd_angstrom"],
            "pra_rxdock_crystal_rmsds_by_seed_angstrom": rxdock_meta["pra_crystal_rmsds_by_seed_angstrom"],
            "pra_rxdock_median_crystal_rmsd_angstrom": rxdock_meta["pra_median_crystal_rmsd_angstrom"],
            "pra_representative_inter_method_rmsds_angstrom": {
                "vina_vs_ad4": pra_row["rmsd_vina_vs_ad4_angstrom"],
                "vina_vs_rxdock": pra_row["rmsd_vina_vs_rxdock_angstrom"],
                "ad4_vs_rxdock": pra_row["rmsd_ad4_vs_rxdock_angstrom"],
            },
            "pra_allseed_3x3_min_inter_method_rmsds_angstrom": {
                "vina_vs_ad4": pra_row["allseed_min_rmsd_va_angstrom"],
                "vina_vs_rxdock": pra_row["allseed_min_rmsd_vr_angstrom"],
                "ad4_vs_rxdock": pra_row["allseed_min_rmsd_ar_angstrom"],
            },
            "interpretation": (
                "Under production screening settings, even positive-control pranlukast shows representative-pose disagreement "
                "(Vina vs AD4 4.55 A because AD4 seed-101 had the median score despite being flipped, while AD4 seeds 202/303 "
                "recovered the crystal pose at 1.78/1.72 A) and RxDock median crystal RMSD of 2.10 A (1/3 seeds <= 2.0 A). "
                "Cross-method pose disagreement is therefore treated as an indicator of pose uncertainty rather than a hard exclusion test."
            ),
        },
        "vina_3seed_vs_5seed_parity_check": _corr(v_scores.tolist(), v_scores_5seed_ref.tolist()),
        "posebusters_version": pb_data["posebusters_version"],
        "posebusters_evaluation_note": (
            "Evaluated directly on the exact median-score representative pose of each compound for ALL THREE methods "
            "(261 poses: 87 Vina + 87 AD4 + 87 RxDock; resolving the earlier Vina seed-101 reuse mismatch on 54/87 compounds)."
        ),
        "posebusters_summary_full87": {
            "vina_pass_count": sum(1 for r in rows if r["vina_posebusters_pass"]),
            "ad4_pass_count": sum(1 for r in rows if r["ad4_posebusters_pass"]),
            "rxdock_pass_count": sum(1 for r in rows if r["rxdock_posebusters_pass"]),
            "all_3_engines_pass_count": sum(1 for r in rows if r["posebusters_all3_engines_pass"]),
        },
        "documented_in_plants_counts": plant_binary_counts,
        "provenance_classification_note": (
            "Simple binary tag strictly from LOTUS, COCONUT, KNApSAcK, and NPASS + NCBI Taxonomy (Viridiplantae): "
            "Yes (53), No (33), Reference (1: PRA). All 86 library entries are ranked together without exclusion."
        ),
        "inter_engine_pose_agreement_full87": {
            "representative_pose_tier_counts": rep_tier_counts,
            "allseed_3x3_min_tier_counts": allseed_tier_counts,
            "median_rmsd_vina_vs_ad4_angstrom": round(float(statistics.median([r["rmsd_vina_vs_ad4_angstrom"] for r in rows])), 4),
            "median_rmsd_vina_vs_rxdock_angstrom": round(float(statistics.median([r["rmsd_vina_vs_rxdock_angstrom"] for r in rows])), 4),
            "median_rmsd_ad4_vs_rxdock_angstrom": round(float(statistics.median([r["rmsd_ad4_vs_rxdock_angstrom"] for r in rows])), 4),
            "median_allseed_min_va_angstrom": round(float(statistics.median([r["allseed_min_rmsd_va_angstrom"] for r in rows])), 4),
            "median_allseed_min_vr_angstrom": round(float(statistics.median([r["allseed_min_rmsd_vr_angstrom"] for r in rows])), 4),
            "median_allseed_min_ar_angstrom": round(float(statistics.median([r["allseed_min_rmsd_ar_angstrom"] for r in rows])), 4),
        },
        "inter_engine_correlations_full87": {
            "vina_vs_ad4": _corr(v_scores.tolist(), a_scores.tolist()),
            "vina_vs_rxdock_inter": _corr(v_scores.tolist(), r_inter_scores.tolist()),
            "vina_vs_rxdock_total": _corr(v_scores.tolist(), r_total_scores.tolist()),
            "ad4_vs_rxdock_inter": _corr(a_scores.tolist(), r_inter_scores.tolist()),
            "ad4_vs_rxdock_total": _corr(a_scores.tolist(), r_total_scores.tolist()),
            "new_ad4_vs_historical_2022_thesis_ad4": _corr([p[0] for p in hist_ad4_pairs], [p[1] for p in hist_ad4_pairs]),
            "new_vina_vs_historical_2022_thesis_vina": _corr([p[0] for p in hist_vina_pairs], [p[1] for p in hist_vina_pairs]),
        },
        "pra_reference_summary": pra_row,
        "ebc_focal_summary": ebc_row,
        "top_15_consensus": rows[:15],
        "notable_climbers_underestimated_by_vina": climbers,
        "notable_fallers_overestimated_by_vina": fallers,
        "defensible_central_conclusion": (
            "The reassessment did not identify a sufficiently supported candidate for confident advancement. "
            "EBC's initial prioritization was not robust across scoring approaches, and its botanical identity and "
            "biological activity remain unconfirmed."
        ),
        "outputs": {
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": sha256_file(OUT_CSV),
        },
    }

    with OUT_JSON.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print("\n=== STAGE 2 FULL-87 ORTHOGONAL CONSENSUS TOP 15 (UPDATED EXACT POSEBUSTERS + 3x3 RMSD + M01c) ===", flush=True)
    for r in rows[:15]:
        print(
            f"  #{r['consensus_rank_final']:2d} {r['code']:<4s} (q={r['formal_charge']:+d}, NP={r['ertl_np_likeness_score']:+.2f}) "
            f"V#{r['vina_rank']:4.1f} A#{r['ad4_rank']:4.1f} R#{r['rxdock_inter_rank']:4.1f} | "
            f"repMin={r['min_inter_engine_rmsd_angstrom']:4.2f}A all3x3Min={r['allseed_min_any_pair_rmsd_angstrom']:4.2f}A "
            f"PB={r['posebusters_engines_passed_count']}/3 | {r['referenced_provenance_tier']}",
            flush=True,
        )
    print(
        f"\n  PRA calibration: rep VA/VR/AR={pra_row['rmsd_vina_vs_ad4_angstrom']:.2f}/{pra_row['rmsd_vina_vs_rxdock_angstrom']:.2f}/{pra_row['rmsd_ad4_vs_rxdock_angstrom']:.2f} A "
        f"| all-3x3-seed min VA/VR/AR={pra_row['allseed_min_rmsd_va_angstrom']:.2f}/{pra_row['allseed_min_rmsd_vr_angstrom']:.2f}/{pra_row['allseed_min_rmsd_ar_angstrom']:.2f} A",
        flush=True,
    )
    print(
        f"  EBC summary: consensus #{ebc_row['consensus_rank_final']} (V#{ebc_row['vina_rank']}, A#{ebc_row['ad4_rank']}, R#{ebc_row['rxdock_inter_rank']}), "
        f"rep min={ebc_row['min_inter_engine_rmsd_angstrom']:.2f} A, all-3x3-seed min={ebc_row['allseed_min_any_pair_rmsd_angstrom']:.2f} A, "
        f"PB={ebc_row['posebusters_engines_passed_count']}/3, NP={ebc_row['ertl_np_likeness_score']:+.2f}, tier={ebc_row['referenced_provenance_tier']}",
        flush=True,
    )
    print(
        f"  Exact-representative PoseBusters full-87 pass: Vina={summary['posebusters_summary_full87']['vina_pass_count']}/87, "
        f"AD4={summary['posebusters_summary_full87']['ad4_pass_count']}/87, "
        f"RxDock={summary['posebusters_summary_full87']['rxdock_pass_count']}/87, "
        f"All-3={summary['posebusters_summary_full87']['all_3_engines_pass_count']}/87",
        flush=True,
    )


if __name__ == "__main__":
    main()
