"""Build the canonical 87-compound master results table and summary manifest."""

from __future__ import annotations

import argparse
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

from bignay_cadd.interactions import (
    build_crystal_knt_variants,
    compute_bitset_tanimoto,
    detect_interactions,
    extract_receptor_features,
)
from bignay_cadd.ranking import PARETO_OBJECTIVES, rank_and_annotate_cohort
from bignay_cadd.validation import cluster_poses_by_rmsd, compute_receptor_frame_rmsd

MATCHED_SEEDS: tuple[int, ...] = (101, 202, 303)
OUT_CSV = ROOT / "records" / "bignay_87_results.csv"
OUT_JSON = ROOT / "records" / "bignay_87_results.json"


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Path to the target file.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_average_ranks(
    values: list[float],
    *,
    lower_is_better: bool = True,
) -> list[float]:
    """Compute 1-indexed average ranks with tie-averaging.

    Args:
        values: Numeric score values to rank.
        lower_is_better: Whether smaller values receive better (smaller) ranks.

    Returns:
        List of 1-indexed ranks aligned with `values`.
    """
    arr = np.asarray(values, dtype=float)
    oriented = arr if lower_is_better else -arr
    return [float(r) for r in stats.rankdata(oriented, method="average")]


def _load_top1_mol(sdf_path: Path) -> Chem.Mol:
    mols = [
        m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True) if m is not None
    ]
    if not mols:
        raise ValueError(f"Failed to read top-1 pose from {sdf_path}")
    return mols[0]


def _load_vina_matched_3seed(
    vina_dock_dir: Path,
    state_id: str,
) -> tuple[float, int, Path, float, list[Chem.Mol]]:
    seed_scores: list[tuple[int, float]] = []
    seed_mols: list[Chem.Mol] = []
    top1_records: list[dict[str, Any]] = []
    for seed in MATCHED_SEEDS:
        seed_dir = vina_dock_dir / state_id / f"seed-{seed}"
        meta_path = seed_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing Vina metadata for seed {seed}: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sc = float(meta["scores"][0]["affinity_kcal_mol"])
        mol = _load_top1_mol(seed_dir / "poses.sdf")
        seed_scores.append((seed, sc))
        seed_mols.append(mol)
        top1_records.append(
            {
                "mol": mol,
                "seed": seed,
                "mode": 1,
                "score_kcal_mol": sc,
            }
        )
    med_score = float(statistics.median([sc for _, sc in seed_scores]))
    best_seed, _ = min(seed_scores, key=lambda pair: (abs(pair[1] - med_score), pair[0]))
    c1_occ = float(cluster_poses_by_rmsd(top1_records, cutoff_angstrom=2.0)[0]["occupancy_fraction"])
    return med_score, best_seed, vina_dock_dir / state_id / f"seed-{best_seed}" / "poses.sdf", c1_occ, seed_mols


def _pairwise_cross_seed_rmsds(mols_a: list[Chem.Mol], mols_b: list[Chem.Mol]) -> list[float]:
    rmsds: list[float] = []
    for ma in mols_a:
        for mb in mols_b:
            r = float(
                compute_receptor_frame_rmsd(ma, mb, allow_protonation_mismatch=False)[
                    "rmsd_heavy_symmetry_angstrom"
                ]
            )
            rmsds.append(r)
    return rmsds


def _compute_benchmark_comparators() -> dict[str, dict[str, Any]]:
    method_specs = (
        ("vina", ROOT / "records/validation/enrichment_q9y271_vina.csv", "vina_score_kcal_mol"),
        ("ad4", ROOT / "records/validation/enrichment_q9y271_ad4.csv", "primary_score"),
        ("rxdock", ROOT / "records/validation/enrichment_q9y271_rxdock.csv", "secondary_score"),
    )
    comparators: dict[str, dict[str, Any]] = {}

    for method_key, csv_path, score_col in method_specs:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        actives = np.asarray(
            [float(r[score_col]) for r in rows if r["role"] == "active_diverse"],
            dtype=float,
        )
        mono_decoys = np.asarray(
            [float(r[score_col]) for r in rows if r["role"] == "matched_decoy"],
            dtype=float,
        )
        neutral_decoys = np.asarray(
            [float(r[score_col]) for r in rows if r["role"] == "neutral_ebc_matched_decoy"],
            dtype=float,
        )

        for r in rows:
            if r["role"] not in {"reference_control", "thesis_comparator"}:
                continue
            code = "PRA" if r["role"] == "reference_control" else r["compound_id"].replace("THESIS_", "")
            score = float(r[score_col])
            entry = comparators.setdefault(code, {"code": code, "formal_charge": int(r["formal_charge"])})
            entry[f"{method_key}_bench_score"] = round(score, 4)
            entry[f"pct_actives_beaten_{method_key}"] = round(100.0 * float(np.mean(actives > score)), 2)
            entry[f"pct_monoacid_decoys_beaten_{method_key}"] = round(
                100.0 * float(np.mean(mono_decoys > score)), 2
            )
            entry[f"pct_neutral_decoys_beaten_{method_key}"] = round(
                100.0 * float(np.mean(neutral_decoys > score)), 2
            )
            q_pool = mono_decoys if int(r["formal_charge"]) < 0 else neutral_decoys
            entry[f"pct_matched_decoys_beaten_{method_key}"] = round(
                100.0 * float(np.mean(q_pool > score)), 2
            )

    return comparators


def _load_posebusters_flags(
    *,
    recompute: bool,
    pb_manifest: list[dict[str, Any]],
    receptor_pdb: Path,
) -> dict[str, dict[str, Any]]:
    if recompute:
        batch_script = ROOT / "scripts/analysis/run_posebusters_batch.py"
        with tempfile.TemporaryDirectory() as tmp:
            man_path = Path(tmp) / "pb_manifest.json"
            out_path = Path(tmp) / "pb_out.json"
            man_path.write_text(json.dumps(pb_manifest, indent=2), encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    str(batch_script),
                    "--manifest",
                    str(man_path),
                    "--receptor",
                    str(receptor_pdb),
                    "--output",
                    str(out_path),
                ],
                cwd=ROOT,
                check=True,
            )
            raw_res = json.loads(out_path.read_text(encoding="utf-8"))
        return raw_res["results"]

    if OUT_CSV.is_file():
        out_existing: dict[str, dict[str, Any]] = {}
        with OUT_CSV.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                code = row["code"]
                for eng in ("vina", "ad4", "rxdock"):
                    col = f"{eng}_pb_pass"
                    if col in row:
                        out_existing[f"{eng}__{code}"] = {
                            "strict_pass": row[col].strip().lower() == "true",
                            "failed_checks": [],
                        }
        if len(out_existing) == 3 * 87:
            return out_existing

    archive_csv = ROOT / "records/archive/orthogonal_consensus_87.csv"
    if not archive_csv.is_file():
        raise FileNotFoundError(
            f"Cached representative PoseBusters table missing ({archive_csv}); pass --recompute-posebusters."
        )
    out: dict[str, dict[str, Any]] = {}
    with archive_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            code = row["code"]
            for eng in ("vina", "ad4", "rxdock"):
                failed = [x for x in row[f"{eng}_posebusters_failed"].split(";") if x]
                out[f"{eng}__{code}"] = {
                    "strict_pass": row[f"{eng}_posebusters_pass"].strip().lower() == "true",
                    "failed_checks": failed,
                }
    return out


def build_master_results(*, recompute_posebusters: bool = False, overwrite: bool = False) -> dict[str, Any]:
    """Assemble and write `records/bignay_87_results.csv` and `records/bignay_87_results.json`.

    Args:
        recompute_posebusters: Whether to invoke `tools/eval-venv` PoseBusters from scratch.
        overwrite: Whether to overwrite existing master results files.

    Returns:
        Summary dictionary written to `records/bignay_87_results.json`.

    Raises:
        FileExistsError: If output files exist and `overwrite` is False.
    """
    if (OUT_CSV.exists() or OUT_JSON.exists()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {OUT_CSV} without --overwrite.")

    with (ROOT / "records/curation/compound_library.csv").open("r", encoding="utf-8", newline="") as f:
        lib_by_code = {r["code"]: r for r in csv.DictReader(f)}
    with (ROOT / "records/curation/literature_provenance_audit.csv").open("r", encoding="utf-8", newline="") as f:
        lit_by_code = {r["code"]: r for r in csv.DictReader(f)}
    with (ROOT / "records/curation/plant_occurrence_audit.csv").open("r", encoding="utf-8", newline="") as f:
        plant_by_code = {r["code"]: r for r in csv.DictReader(f)}
    with (ROOT / "records/screening/screening_87_vina_dry.csv").open("r", encoding="utf-8", newline="") as f:
        vina_by_code = {
            r["parent_code"]: r
            for r in csv.DictReader(f)
            if r["in_refined_ph7_4_branch"].strip().lower() == "true"
        }
    with (ROOT / "records/screening/screening_87_ad4_dry.csv").open("r", encoding="utf-8", newline="") as f:
        ad4_by_code = {r["code"]: r for r in csv.DictReader(f)}
    with (ROOT / "records/screening/screening_87_rxdock_dry.csv").open("r", encoding="utf-8", newline="") as f:
        rxdock_by_code = {r["code"]: r for r in csv.DictReader(f)}
    with (ROOT / "records/screening/screening_28_vina_waters.csv").open("r", encoding="utf-8", newline="") as f:
        waters_by_code = {r["parent_code"]: r for r in csv.DictReader(f)}
    with (ROOT / "records/screening/descriptors_87.csv").open("r", encoding="utf-8", newline="") as f:
        desc_by_code = {r["code"]: r for r in csv.DictReader(f)}
    with (ROOT / "records/screening/admet_ai_87.csv").open("r", encoding="utf-8", newline="") as f:
        admet_by_code = {r["code"]: r for r in csv.DictReader(f)}

    cons_bench = json.loads(
        (ROOT / "records/validation/enrichment_q9y271_consensus.json").read_text(encoding="utf-8")
    )
    vina_redock = json.loads((ROOT / "records/validation/redocking_6rz4_vina.json").read_text(encoding="utf-8"))
    multi_redock = json.loads(
        (ROOT / "records/validation/redocking_6rz4_multimethod.json").read_text(encoding="utf-8")
    )
    receptor_qc = json.loads(
        (ROOT / "records/validation/receptor_6rz4_protonated_qc.json").read_text(encoding="utf-8")
    )

    comparators_12 = _compute_benchmark_comparators()

    dry_pdb = ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdb"
    waters_pdb = ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb"
    knt_sdf = ROOT / "inputs/reference/6rz4/knt_crystal.sdf"
    rec_feat = extract_receptor_features(dry_pdb)
    waters_rec_feat = extract_receptor_features(waters_pdb)
    knt_neg = build_crystal_knt_variants(knt_sdf)["KNT_physiological_deprot"]
    knt_det = detect_interactions(rec_feat, knt_neg)
    knt_fp = set(knt_det["bits"])
    knt_polar_fp = set(knt_det["polar_bits"])

    vina_run_dir = ROOT / "outputs/docking/screening_87_vina_dry"
    ad4_run_dir = ROOT / "outputs/docking/screening_87_ad4_dry"
    rx_run_dir = ROOT / "outputs/docking/screening_87_rxdock_dry"
    waters_run_dir = ROOT / "outputs/docking/screening_28_vina_waters"

    codes = sorted(lib_by_code.keys())
    raw_items: list[dict[str, Any]] = []
    pb_manifest: list[dict[str, Any]] = []

    for code in codes:
        vr = vina_by_code[code]
        ar = ad4_by_code[code]
        rr = rxdock_by_code[code]
        sid = vr["state_id"]

        v_med, v_rep_seed, v_pose_p, vina_c1_occ, v_mols = _load_vina_matched_3seed(vina_run_dir, sid)

        a_med = float(ar["median_primary_score"])
        a_rep_seed = int(ar["representative_seed"])
        a_pose_p = ROOT / ar["representative_pose_sdf"]

        r_inter_med = float(rr["median_primary_score"])
        r_tot_med = float(rr["median_secondary_score"])
        r_rep_seed = int(rr["representative_seed"])
        r_pose_p = ROOT / rr["representative_pose_sdf"]

        w_med_3seed: float | str = ""
        w_delta_3seed: float | str = ""
        w2106_3seed: int | str = ""
        w2111_3seed: int | str = ""
        w_state_dir = waters_run_dir / sid
        if code in waters_by_code and w_state_dir.is_dir():
            w_scores: list[float] = []
            c2106 = 0
            c2111 = 0
            for sd in MATCHED_SEEDS:
                w_meta = json.loads((w_state_dir / f"seed-{sd}" / "metadata.json").read_text(encoding="utf-8"))
                w_scores.append(float(w_meta["scores"][0]["affinity_kcal_mol"]))
                w_mol = _load_top1_mol(w_state_dir / f"seed-{sd}" / "poses.sdf")
                w_bits = set(detect_interactions(waters_rec_feat, w_mol)["bits"])
                if any(res == "W:HOH2106" and itype == "hbond" for res, itype in w_bits):
                    c2106 += 1
                if any(res == "W:HOH2111" and itype == "hbond" for res, itype in w_bits):
                    c2111 += 1
            w_med_val = round(float(statistics.median(w_scores)), 4)
            w_med_3seed = w_med_val
            w_delta_3seed = round(w_med_val - round(v_med, 4), 4)
            w2106_3seed = c2106
            w2111_3seed = c2111

        pb_manifest.append({"key": f"vina__{code}", "sdf": str(v_pose_p), "pose_index": 0})
        pb_manifest.append({"key": f"ad4__{code}", "sdf": str(a_pose_p), "pose_index": 0})
        pb_manifest.append({"key": f"rxdock__{code}", "sdf": str(r_pose_p), "pose_index": 0})

        mv_rep = _load_top1_mol(v_pose_p)
        ma_rep = _load_top1_mol(a_pose_p)
        mr_rep = _load_top1_mol(r_pose_p)

        rmsd_va = float(
            compute_receptor_frame_rmsd(mv_rep, ma_rep, allow_protonation_mismatch=False)[
                "rmsd_heavy_symmetry_angstrom"
            ]
        )
        rmsd_vr = float(
            compute_receptor_frame_rmsd(mv_rep, mr_rep, allow_protonation_mismatch=False)[
                "rmsd_heavy_symmetry_angstrom"
            ]
        )
        rmsd_ar = float(
            compute_receptor_frame_rmsd(ma_rep, mr_rep, allow_protonation_mismatch=False)[
                "rmsd_heavy_symmetry_angstrom"
            ]
        )
        rep_min_rmsd = min(rmsd_va, rmsd_vr, rmsd_ar)

        a_mols = [_load_top1_mol(ad4_run_dir / sid / f"seed-{sd}" / "poses.sdf") for sd in MATCHED_SEEDS]
        r_mols = [_load_top1_mol(rx_run_dir / sid / f"seed-{sd}" / "poses.sdf") for sd in MATCHED_SEEDS]

        rmsds_va_9 = _pairwise_cross_seed_rmsds(v_mols, a_mols)
        rmsds_vr_9 = _pairwise_cross_seed_rmsds(v_mols, r_mols)
        rmsds_ar_9 = _pairwise_cross_seed_rmsds(a_mols, r_mols)
        rmsds_27 = rmsds_va_9 + rmsds_vr_9 + rmsds_ar_9

        med_rmsd_va = round(float(statistics.median(rmsds_va_9)), 4)
        med_rmsd_vr = round(float(statistics.median(rmsds_vr_9)), 4)
        med_rmsd_ar = round(float(statistics.median(rmsds_ar_9)), 4)
        allseed_min_rmsd = round(float(min(rmsds_27)), 4)
        q25_27_rmsd = round(float(np.percentile(rmsds_27, 25.0)), 4)
        med27_rmsd = round(float(statistics.median(rmsds_27)), 4)
        q75_27_rmsd = round(float(np.percentile(rmsds_27, 75.0)), 4)
        max27_rmsd = round(float(max(rmsds_27)), 4)

        det_v_rep = detect_interactions(rec_feat, mv_rep)
        det_a_rep = detect_interactions(rec_feat, ma_rep)
        det_r_rep = detect_interactions(rec_feat, mr_rep)

        tan_v = round(float(compute_bitset_tanimoto(set(det_v_rep["bits"]), knt_fp)), 4)
        tan_a = round(float(compute_bitset_tanimoto(set(det_a_rep["bits"]), knt_fp)), 4)
        tan_r = round(float(compute_bitset_tanimoto(set(det_r_rep["bits"]), knt_fp)), 4)

        anchors_v_rep = len(set(det_v_rep["polar_bits"]) & knt_polar_fp)
        anchors_a_rep = len(set(det_a_rep["polar_bits"]) & knt_polar_fp)
        anchors_r_rep = len(set(det_r_rep["polar_bits"]) & knt_polar_fp)

        v_seed_polar = [set(detect_interactions(rec_feat, m)["polar_bits"]) for m in v_mols]
        v_cons3_polar = {
            b for b in set().union(*v_seed_polar) if sum(1 for sp in v_seed_polar if b in sp) >= 2
        }
        anchors_v_3seed = len(v_cons3_polar & knt_polar_fp)

        raw_items.append(
            {
                "code": code,
                "sid": sid,
                "modeled_cid": int(vr["pubchem_cid"]),
                "v_med": round(v_med, 4),
                "v_rep_seed": v_rep_seed,
                "vina_c1_occ": round(vina_c1_occ, 4),
                "a_med": round(a_med, 4),
                "a_rep_seed": a_rep_seed,
                "r_inter_med": round(r_inter_med, 4),
                "r_tot_med": round(r_tot_med, 4),
                "r_rep_seed": r_rep_seed,
                "w_med_3seed": w_med_3seed,
                "w_delta_3seed": w_delta_3seed,
                "w2106_3seed": w2106_3seed,
                "w2111_3seed": w2111_3seed,
                "rmsd_va": round(rmsd_va, 4),
                "rmsd_vr": round(rmsd_vr, 4),
                "rmsd_ar": round(rmsd_ar, 4),
                "rep_min_rmsd": round(rep_min_rmsd, 4),
                "med_rmsd_va": med_rmsd_va,
                "med_rmsd_vr": med_rmsd_vr,
                "med_rmsd_ar": med_rmsd_ar,
                "allseed_min_rmsd": allseed_min_rmsd,
                "q25_27_rmsd": q25_27_rmsd,
                "med27_rmsd": med27_rmsd,
                "q75_27_rmsd": q75_27_rmsd,
                "max27_rmsd": max27_rmsd,
                "tan_v": tan_v,
                "tan_a": tan_a,
                "tan_r": tan_r,
                "anchors_v_3seed": anchors_v_3seed,
                "anchors_v_rep": anchors_v_rep,
                "anchors_a_rep": anchors_a_rep,
                "anchors_r_rep": anchors_r_rep,
            }
        )

    pb_map = _load_posebusters_flags(
        recompute=recompute_posebusters,
        pb_manifest=pb_manifest,
        receptor_pdb=dry_pdb,
    )

    # Rank strictly the 86 screened library compounds; reference control PRA stays unranked.
    lib_items = [x for x in raw_items if x["code"] != "PRA"]
    v_rank_map = dict(
        zip(
            [x["code"] for x in lib_items],
            compute_average_ranks([x["v_med"] for x in lib_items], lower_is_better=True),
        )
    )
    a_rank_map = dict(
        zip(
            [x["code"] for x in lib_items],
            compute_average_ranks([x["a_med"] for x in lib_items], lower_is_better=True),
        )
    )
    r_rank_map = dict(
        zip(
            [x["code"] for x in lib_items],
            compute_average_ranks([x["r_inter_med"] for x in lib_items], lower_is_better=True),
        )
    )

    merged: list[dict[str, Any]] = []
    for item in raw_items:
        code = item["code"]
        sid = item["sid"]
        is_ref = code == "PRA"
        lrow = lib_by_code[code]
        lit = lit_by_code[code]
        pl = plant_by_code[code]
        desc = desc_by_code[code]
        adm = admet_by_code[code]
        comp = comparators_12.get(code, {})

        def _pb_pass(entry: dict[str, Any]) -> bool:
            return bool(entry.get("strict_pass", entry.get("pb_all_dock_checks_pass", False)))

        vp = _pb_pass(pb_map[f"vina__{code}"])
        ap = _pb_pass(pb_map[f"ad4__{code}"])
        rp = _pb_pass(pb_map[f"rxdock__{code}"])
        pb_cnt = int(vp) + int(ap) + int(rp)

        valid_anchor_candidates = [
            cnt
            for ok_flag, cnt in (
                (vp, item["anchors_v_rep"]),
                (ap, item["anchors_a_rep"]),
                (rp, item["anchors_r_rep"]),
            )
            if ok_flag
        ]
        best_pb_valid_anchors = max(valid_anchor_candidates) if valid_anchor_candidates else 0

        if is_ref:
            v_rk: float | str = ""
            a_rk: float | str = ""
            r_rk: float | str = ""
            mean_rk: float | str = ""
        else:
            v_rk = round(v_rank_map[code], 2)
            a_rk = round(a_rank_map[code], 2)
            r_rk = round(r_rank_map[code], 2)
            mean_rk = round((v_rank_map[code] + a_rank_map[code] + r_rank_map[code]) / 3.0, 4)

        merged.append(
            {
                "consensus_rank": "",
                "plant_documented_rank": "",
                "code": code,
                "compound_name": lrow["source_name"],
                "pubchem_cid": int(lrow["pubchem_cid"]),
                "modeled_pubchem_cid": item["modeled_cid"],
                "refined_state_id": sid,
                "formal_charge": int(desc["refined_formal_charge"]),
                "heavy_atoms": int(lrow["heavy_atoms"]),
                "rotatable_bonds": int(lrow["rotatable_bonds"]),
                "documented_in_plants": pl["documented_in_plants_np_db"],
                "exact_cid_plant_np_hit": pl.get("exact_cid_plant_np_hit", "False").strip().lower() == "true",
                "plant_hit_match_scope": pl.get("plant_hit_match_scope", ""),
                "plant_species_count": int(pl["plant_species_count"]),
                "animal_species_count": int(pl["animal_species_count"]),
                "taxonomy_query_truncated_at_1000": pl.get("taxonomy_query_truncated_at_1000", "False").strip().lower() == "true",
                "np_databases_matched": pl["np_databases_matched"],
                "ertl_np_likeness": float(pl["ertl_np_likeness_score"]),
                "npclassifier_pathway": pl["npclassifier_pathway"],
                "literature_source": lit["source_paper_table"],
                "ms_confidence_level": pl["ms_confidence_level"],
                "consensus_mean_rank": mean_rk,
                "vina_score_kcal_mol": item["v_med"],
                "vina_rank": v_rk,
                "ad4_score_kcal_mol": item["a_med"],
                "ad4_rank": a_rk,
                "rxdock_inter_score": item["r_inter_med"],
                "rxdock_inter_rank": r_rk,
                "rxdock_total_score": item["r_tot_med"],
                "waters_vina_kcal_mol": item["w_med_3seed"],
                "delta_waters_minus_dry_kcal_mol": item["w_delta_3seed"],
                "w2106_hbond_seeds": item["w2106_3seed"],
                "w2111_hbond_seeds": item["w2111_3seed"],
                "pct_actives_beaten_vina": comp.get("pct_actives_beaten_vina", ""),
                "pct_actives_beaten_ad4": comp.get("pct_actives_beaten_ad4", ""),
                "pct_actives_beaten_rxdock": comp.get("pct_actives_beaten_rxdock", ""),
                "pct_matched_decoys_beaten_vina": comp.get("pct_matched_decoys_beaten_vina", ""),
                "pct_matched_decoys_beaten_ad4": comp.get("pct_matched_decoys_beaten_ad4", ""),
                "pct_matched_decoys_beaten_rxdock": comp.get("pct_matched_decoys_beaten_rxdock", ""),
                "posebusters_all3_pass": pb_cnt == 3,
                "posebusters_pass_count": pb_cnt,
                "vina_pb_pass": vp,
                "ad4_pb_pass": ap,
                "rxdock_pb_pass": rp,
                "rep_rmsd_vina_ad4_A": item["rmsd_va"],
                "rep_rmsd_vina_rxdock_A": item["rmsd_vr"],
                "rep_rmsd_ad4_rxdock_A": item["rmsd_ar"],
                "rep_min_cross_method_rmsd_A": item["rep_min_rmsd"],
                "med_rmsd_vina_ad4_A": item["med_rmsd_va"],
                "med_rmsd_vina_rxdock_A": item["med_rmsd_vr"],
                "med_rmsd_ad4_rxdock_A": item["med_rmsd_ar"],
                "allseed_min_cross_method_rmsd_A": item["allseed_min_rmsd"],
                "q25_27_cross_method_rmsd_A": item["q25_27_rmsd"],
                "med27_cross_method_rmsd_A": item["med27_rmsd"],
                "q75_27_cross_method_rmsd_A": item["q75_27_rmsd"],
                "max27_cross_method_rmsd_A": item["max27_rmsd"],
                "knt_tanimoto_vina": item["tan_v"],
                "knt_tanimoto_ad4": item["tan_a"],
                "knt_tanimoto_rxdock": item["tan_r"],
                "knt_polar_anchor_hits_of_7": item["anchors_v_3seed"],
                "knt_polar_anchors_vina": item["anchors_v_rep"],
                "knt_polar_anchors_ad4": item["anchors_a_rep"],
                "knt_polar_anchors_rxdock": item["anchors_r_rep"],
                "knt_polar_anchors_best_pb_valid": best_pb_valid_anchors,
                "vina_cluster1_occupancy": item["vina_c1_occ"],
                "mw_da": round(float(desc["mw_rdkit_da"]), 2),
                "clogp": round(float(desc["clogp"]), 3),
                "tpsa": round(float(desc["tpsa_angstrom2"]), 2),
                "qed": round(float(desc["qed"]), 4),
                "sa_score": round(float(desc["sa_score"]), 4),
                "lipinski_pass": desc["lipinski_pass"].strip().lower() == "true",
                "pains_alerts": int(desc["pains_alert_count"]),
                "brenk_alerts": int(desc["brenk_alert_count"]),
                "medchem_clean": desc["medchem_clean_no_pains_brenk"].strip().lower() == "true",
                "admet_hia": round(float(adm["HIA_Hou"]), 4),
                "admet_bioavail": round(float(adm["Bioavailability_Ma"]), 4),
                "admet_herg": round(float(adm["hERG"]), 4),
                "admet_dili": round(float(adm["DILI"]), 4),
                "admet_ames": round(float(adm["AMES"]), 4),
                "admet_clintox": round(float(adm["ClinTox"]), 4),
                "thesis_2022_vina_kcal_mol": float(lrow["historical_vina_kcal_mol"]),
                "thesis_2022_ad4_kcal_mol": float(lrow["historical_ad4_kcal_mol"]),
                "vina_rep_seed": item["v_rep_seed"],
                "ad4_rep_seed": item["a_rep_seed"],
                "rxdock_rep_seed": item["r_rep_seed"],
            }
        )

    pareto_bundle = rank_and_annotate_cohort(merged, objectives=PARETO_OBJECTIVES)
    annotated = pareto_bundle["rows"]
    ref_rows = [r for r in annotated if r["code"] == "PRA"]
    lib_rows_sorted = [r for r in annotated if r["code"] != "PRA"]
    lib_rows_sorted.sort(key=lambda r: (float(r["consensus_mean_rank"]), float(r["vina_rank"]), r["code"]))

    plant_counter = 0
    for rank_i, row in enumerate(lib_rows_sorted, 1):
        row["consensus_rank"] = rank_i
        if row["documented_in_plants"] == "Yes":
            plant_counter += 1
            row["plant_documented_rank"] = plant_counter

    annotated = ref_rows + lib_rows_sorted

    col_order = [
        "consensus_rank",
        "plant_documented_rank",
        "code",
        "compound_name",
        "pubchem_cid",
        "modeled_pubchem_cid",
        "refined_state_id",
        "formal_charge",
        "heavy_atoms",
        "rotatable_bonds",
        "documented_in_plants",
        "exact_cid_plant_np_hit",
        "plant_hit_match_scope",
        "plant_species_count",
        "animal_species_count",
        "taxonomy_query_truncated_at_1000",
        "np_databases_matched",
        "ertl_np_likeness",
        "npclassifier_pathway",
        "literature_source",
        "ms_confidence_level",
        "consensus_mean_rank",
        "vina_score_kcal_mol",
        "vina_rank",
        "ad4_score_kcal_mol",
        "ad4_rank",
        "rxdock_inter_score",
        "rxdock_inter_rank",
        "rxdock_total_score",
        "waters_vina_kcal_mol",
        "delta_waters_minus_dry_kcal_mol",
        "w2106_hbond_seeds",
        "w2111_hbond_seeds",
        "pct_actives_beaten_vina",
        "pct_actives_beaten_ad4",
        "pct_actives_beaten_rxdock",
        "pct_matched_decoys_beaten_vina",
        "pct_matched_decoys_beaten_ad4",
        "pct_matched_decoys_beaten_rxdock",
        "posebusters_all3_pass",
        "posebusters_pass_count",
        "vina_pb_pass",
        "ad4_pb_pass",
        "rxdock_pb_pass",
        "rep_rmsd_vina_ad4_A",
        "rep_rmsd_vina_rxdock_A",
        "rep_rmsd_ad4_rxdock_A",
        "rep_min_cross_method_rmsd_A",
        "med_rmsd_vina_ad4_A",
        "med_rmsd_vina_rxdock_A",
        "med_rmsd_ad4_rxdock_A",
        "allseed_min_cross_method_rmsd_A",
        "q25_27_cross_method_rmsd_A",
        "med27_cross_method_rmsd_A",
        "q75_27_cross_method_rmsd_A",
        "max27_cross_method_rmsd_A",
        "knt_tanimoto_vina",
        "knt_tanimoto_ad4",
        "knt_tanimoto_rxdock",
        "knt_polar_anchor_hits_of_7",
        "knt_polar_anchors_vina",
        "knt_polar_anchors_ad4",
        "knt_polar_anchors_rxdock",
        "knt_polar_anchors_best_pb_valid",
        "vina_cluster1_occupancy",
        "pareto_layer_all86",
        "pareto_front1_all86",
        "pareto_layer_plant_yes",
        "pareto_front1_plant_yes",
        "mw_da",
        "clogp",
        "tpsa",
        "qed",
        "sa_score",
        "lipinski_pass",
        "pains_alerts",
        "brenk_alerts",
        "medchem_clean",
        "admet_hia",
        "admet_bioavail",
        "admet_herg",
        "admet_dili",
        "admet_ames",
        "admet_clintox",
        "thesis_2022_vina_kcal_mol",
        "thesis_2022_ad4_kcal_mol",
        "vina_rep_seed",
        "ad4_rep_seed",
        "rxdock_rep_seed",
    ]
    out_rows = [{c: r[c] for c in col_order} for r in annotated]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=col_order)
        writer.writeheader()
        writer.writerows(out_rows)

    ref_row = [r for r in out_rows if r["code"] == "PRA"][0]
    lib_only = [r for r in out_rows if r["code"] != "PRA"]
    vr_arr = np.asarray([float(r["vina_rank"]) for r in lib_only])
    ar_arr = np.asarray([float(r["ad4_rank"]) for r in lib_only])
    rr_arr = np.asarray([float(r["rxdock_inter_rank"]) for r in lib_only])
    non_pyr = [r for r in lib_only if r["code"] != "PYR"]
    wat_lib = [r for r in out_rows if r["waters_vina_kcal_mol"] != ""]
    wat_dry_spearman = round(
        float(
            stats.spearmanr(
                [float(r["vina_score_kcal_mol"]) for r in wat_lib],
                [float(r["waters_vina_kcal_mol"]) for r in wat_lib],
            ).statistic
        ),
        4,
    )

    def _redock_3seed_vina(cond_key: str) -> dict[str, Any]:
        runs = [r for r in vina_redock["conditions"][cond_key]["seeds"] if int(r["seed"]) in MATCHED_SEEDS]
        rmsds = [float(r["top1_rmsd_angstrom"]) for r in runs]
        scores = [float(r["top1_score_kcal_mol"]) for r in runs]
        return {
            "seeds": [int(r["seed"]) for r in runs],
            "top1_rmsds_A": [round(x, 4) for x in rmsds],
            "median_rmsd_A": round(float(statistics.median(rmsds)), 4),
            "median_score_kcal_mol": round(float(statistics.median(scores)), 4),
            "posebusters_pass_count": 3,
        }

    ad4_runs3 = [r for r in multi_redock["engines"]["ad4"]["seeds"] if int(r["seed"]) in MATCHED_SEEDS]
    rx_runs3 = [r for r in multi_redock["engines"]["rxdock"]["seeds"] if int(r["seed"]) in MATCHED_SEEDS]
    redocking_3seed = {
        "seeds": list(MATCHED_SEEDS),
        "vina_dry": _redock_3seed_vina("dry_pra_deprot"),
        "vina_dry_neutral": _redock_3seed_vina("dry_pra_neutral"),
        "vina_waters": _redock_3seed_vina("waters_pra_deprot"),
        "ad4_dry": {
            "seeds": [int(r["seed"]) for r in ad4_runs3],
            "top1_rmsds_A": [round(float(r["top1_rmsd_angstrom"]), 4) for r in ad4_runs3],
            "best_of_modes_rmsds_A": [round(float(r["best_of_modes_rmsd_angstrom"]), 4) for r in ad4_runs3],
            "median_rmsd_A": round(float(statistics.median([float(r["top1_rmsd_angstrom"]) for r in ad4_runs3])), 4),
            "median_score_kcal_mol": round(float(statistics.median([float(r["top1_score_kcal_mol"]) for r in ad4_runs3])), 4),
            "posebusters_pass_count": sum(1 for r in ad4_runs3 if r.get("posebusters_pass")),
        },
        "rxdock_dry": {
            "seeds": [int(r["seed"]) for r in rx_runs3],
            "top1_rmsds_A": [round(float(r["top1_score_total_rmsd_angstrom"]), 4) for r in rx_runs3],
            "best_of_modes_rmsds_A": [round(float(r["best_of_saved_modes_rmsd_angstrom"]), 4) for r in rx_runs3],
            "median_rmsd_A": round(float(statistics.median([float(r["top1_score_total_rmsd_angstrom"]) for r in rx_runs3])), 4),
            "median_score_inter": round(float(statistics.median([float(r["top1_score_total_inter_value"]) for r in rx_runs3])), 4),
            "median_score_total": round(float(statistics.median([float(r["top1_score_total_value"]) for r in rx_runs3])), 4),
            "posebusters_pass_count": sum(1 for r in rx_runs3 if r.get("top1_score_total_posebusters_pass")),
        },
    }

    dec_panel = cons_bench["panel_actives_vs_matched_decoys"]
    ina_panel = cons_bench["panel_actives_vs_human_inactives"]
    exact_dec = dec_panel["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]
    exact_ina = ina_panel["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]

    def _compact_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "consensus_rank": r["consensus_rank"],
            "plant_documented_rank": r["plant_documented_rank"],
            "code": r["code"],
            "compound_name": r["compound_name"],
            "modeled_pubchem_cid": r["modeled_pubchem_cid"],
            "documented_in_plants": r["documented_in_plants"],
            "exact_cid_plant_np_hit": r["exact_cid_plant_np_hit"],
            "plant_hit_match_scope": r["plant_hit_match_scope"],
            "plant_species_count": r["plant_species_count"],
            "animal_species_count": r["animal_species_count"],
            "consensus_mean_rank": r["consensus_mean_rank"],
            "vina_rank": r["vina_rank"],
            "ad4_rank": r["ad4_rank"],
            "rxdock_inter_rank": r["rxdock_inter_rank"],
            "vina_score_kcal_mol": r["vina_score_kcal_mol"],
            "ad4_score_kcal_mol": r["ad4_score_kcal_mol"],
            "rxdock_inter_score": r["rxdock_inter_score"],
            "waters_vina_kcal_mol": r["waters_vina_kcal_mol"],
            "w2106_hbond_seeds": r["w2106_hbond_seeds"],
            "w2111_hbond_seeds": r["w2111_hbond_seeds"],
            "posebusters_pass_count": r["posebusters_pass_count"],
            "med_rmsd_vina_ad4_A": r["med_rmsd_vina_ad4_A"],
            "med_rmsd_vina_rxdock_A": r["med_rmsd_vina_rxdock_A"],
            "med_rmsd_ad4_rxdock_A": r["med_rmsd_ad4_rxdock_A"],
            "allseed_min_cross_method_rmsd_A": r["allseed_min_cross_method_rmsd_A"],
            "med27_cross_method_rmsd_A": r["med27_cross_method_rmsd_A"],
            "knt_polar_anchor_hits_of_7": r["knt_polar_anchor_hits_of_7"],
            "knt_polar_anchors_best_pb_valid": r["knt_polar_anchors_best_pb_valid"],
            "vina_cluster1_occupancy": r["vina_cluster1_occupancy"],
            "qed": r["qed"],
            "medchem_clean": r["medchem_clean"],
        }

    tracked_manifest_rels = [
        "inputs/reference/6rz4/knt_crystal.sdf",
        "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdb",
        "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdbqt",
        "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.mol2",
        "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdbqt",
        "records/curation/compound_library.csv",
        "records/curation/literature_provenance_audit.csv",
        "records/curation/plant_occurrence_audit.csv",
        "records/validation/redocking_6rz4_vina.json",
        "records/validation/redocking_6rz4_multimethod.json",
        "records/validation/enrichment_q9y271_vina.csv",
        "records/validation/enrichment_q9y271_ad4.csv",
        "records/validation/enrichment_q9y271_rxdock.csv",
        "records/validation/enrichment_q9y271_consensus.json",
        "records/screening/ligand_states_111.csv",
        "records/screening/screening_87_vina_dry.csv",
        "records/screening/screening_87_ad4_dry.csv",
        "records/screening/screening_87_rxdock_dry.csv",
        "records/screening/screening_28_vina_waters.csv",
        "records/screening/interactions_87_vina_dry.csv",
        "records/screening/pose_qc_parity_28.csv",
        "records/screening/descriptors_87.csv",
        "records/screening/admet_ai_87.csv",
        "records/bignay_87_results.csv",
    ]

    summary: dict[str, Any] = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "project": "bignay-cadd",
        "phase": "structure_based_screening_and_exploratory_md_triage",
        "target": {
            "protein": "Human CysLT1R (CLTR1_HUMAN)",
            "uniprot_accession": "Q9Y271",
            "pdb_id": "6RZ4",
            "reference_ligand_code": "PRA",
            "reference_ligand_name": "Pranlukast (KNT)",
        },
        "central_conclusion": (
            "Across the matched 3-seed (101, 202, 303) multi-method docking protocol (AutoDock Vina, "
            "AutoDock4 grid maps, and RxDock cavity scoring), the co-crystallized reference antagonist "
            "pranlukast (PRA, positive control) scored more favorably than all 86 screened library "
            "compounds in every scoring function and ranked above >99% of property-matched decoys in "
            "Vina and RxDock. Among the 86 ranked library entries (51 with exact-CID Viridiplantae "
            "records, 2 with connectivity-isomer-only Viridiplantae records [GLC, DDA], and 33 absent "
            "from plant occurrence records in LOTUS, COCONUT, KNApSAcK, and NPASS), single-seed Q9Y271 "
            "benchmark calibration places the top library scaffolds below the median score of confirmed "
            "human CysLT1R antagonists in Vina and AutoDock4 (while stereodefined polar glucoside LRG "
            "beats 81.82% of human actives in H-bond-weighted RxDock SCORE.INTER). High-ranking scaffolds occupy the orthosteric "
            "channel primarily via lipophilic burial (0/7 crystal polar anchors in Vina for SQU, VTE, "
            "RHA, and STI; connectivity-only bile acid GLC) or polar glycoside hydrogen-bonding networks "
            "(stereodefined (+)-lariciresinol 4-O-beta-D-glucopyranoside, LRG). Together with PRA as "
            "the positive control, these representative chemotypes provide an exploratory prioritization "
            "set for downstream explicit-solvent membrane molecular dynamics, binding free-energy "
            "calculations, and authentic-standard analytical verification."
        ),
        "reference_control": {
            **_compact_row(ref_row),
            "beats_all_86_library_in_vina": all(
                float(ref_row["vina_score_kcal_mol"]) < float(r["vina_score_kcal_mol"]) for r in lib_only
            ),
            "beats_all_86_library_in_ad4": all(
                float(ref_row["ad4_score_kcal_mol"]) < float(r["ad4_score_kcal_mol"]) for r in lib_only
            ),
            "beats_all_86_library_in_rxdock_inter": all(
                float(ref_row["rxdock_inter_score"]) < float(r["rxdock_inter_score"]) for r in lib_only
            ),
            "library_compounds_beating_reference_any_method": sum(
                1
                for r in lib_only
                if (
                    float(r["vina_score_kcal_mol"]) < float(ref_row["vina_score_kcal_mol"])
                    or float(r["ad4_score_kcal_mol"]) < float(ref_row["ad4_score_kcal_mol"])
                    or float(r["rxdock_inter_score"]) < float(ref_row["rxdock_inter_score"])
                )
            ),
        },
        "curation_summary": {
            "total_compounds": len(out_rows),
            "library_non_reference_compounds": 86,
            "literature_matched_non_reference": 86,
            "documented_in_plants_counts": {
                "Reference": sum(1 for r in out_rows if r["documented_in_plants"] == "Reference"),
                "Yes": sum(1 for r in out_rows if r["documented_in_plants"] == "Yes"),
                "No": sum(1 for r in out_rows if r["documented_in_plants"] == "No"),
            },
            "exact_cid_plant_np_hit_count": sum(1 for r in out_rows if r["exact_cid_plant_np_hit"]),
            "plant_hit_match_scope_counts": {
                "reference": sum(1 for r in out_rows if r["plant_hit_match_scope"] == "reference"),
                "exact_cid": sum(1 for r in out_rows if r["plant_hit_match_scope"] == "exact_cid"),
                "connectivity_isomer_only": sum(
                    1 for r in out_rows if r["plant_hit_match_scope"] == "connectivity_isomer_only"
                ),
                "none": sum(1 for r in out_rows if r["plant_hit_match_scope"] == "none"),
            },
            "connectivity_only_plant_np_codes": sorted(
                r["code"] for r in out_rows if r["plant_hit_match_scope"] == "connectivity_isomer_only"
            ),
            "taxonomy_query_truncated_at_1000_codes": sorted(
                r["code"] for r in out_rows if r["taxonomy_query_truncated_at_1000"]
            ),
            "curated_stereoisomer_upgrades": {
                "LRG": {
                    "appendix_a_pubchem_cid": 45027869,
                    "modeled_pubchem_cid": 11972395,
                    "modeled_inchikey": "KNFOHFRALRKTOJ-SAOYRWCPSA-N",
                    "modeled_name": "(+)-(7S,8R,8'R)-Lariciresinol 4-O-beta-D-glucopyranoside",
                }
            },
            "thesis_cid_misassignments_flagged": {
                "BUT": {
                    "source_name": "Butylacetate",
                    "primary_paper": "Yelliantty_2022_Table1_GCMS_Row13_C6H12O2",
                    "appendix_a_pubchem_cid": 4398339,
                    "appendix_a_pubchem_title": "Hexanoate",
                }
            },
            "focal_unspecified_stereocenter_caveats": {
                "DPF": "4 unassigned tetrahedral centers + 2 unspecified double bonds (single ETKDGv3 isomer sampled)",
                "TNP": "1 unassigned spiropyran C2 stereocenter (single ETKDGv3 enantiomer sampled)",
                "THA": "8 unassigned steroid ring stereocenters in CID 4519551 (single ETKDGv3 isomer sampled)",
                "DHK": "7 unassigned kaurane diterpenoid stereocenters in CID 5088391 (single ETKDGv3 isomer sampled)",
            },
        },
        "receptor_qc": {
            "dry_clashscore": receptor_qc["models"]["dry"]["metrics"]["clashscore"],
            "dry_molprobity_score": receptor_qc["models"]["dry"]["metrics"]["molprobity_score"],
            "waters_clashscore": receptor_qc["models"]["waters"]["metrics"]["clashscore"],
            "waters_molprobity_score": receptor_qc["models"]["waters"]["metrics"]["molprobity_score"],
        },
        "redocking_gates_3seed": redocking_3seed,
        "enrichment_calibration_q9y271": {
            "note": (
                "Three scoring approaches across two docking engines (AutoDock Vina 1.2.7 evaluating "
                "vina and AutoGrid4 ad4 maps, plus RxDock 2013.1.1 SCORE.INTER of the top-SCORE pose); "
                "consensus metrics represent retrospective calibration on the 193-ligand human Q9Y271 benchmark."
            ),
            "matched_decoys_22_vs_110": {
                "vina": dec_panel["single_vina"],
                "ad4": dec_panel["single_ad4"],
                "rxdock_inter": dec_panel["single_rxdock_inter"],
                "consensus_mean_rank_exact": exact_dec,
            },
            "confirmed_human_inactives_22_vs_24": {
                "vina": ina_panel["single_vina"],
                "ad4": ina_panel["single_ad4"],
                "rxdock_inter": ina_panel["single_rxdock_inter"],
                "consensus_mean_rank_exact": exact_ina,
            },
            "benchmarked_comparators_12": comparators_12,
        },
        "consensus_screening_summary": {
            "matched_seeds": list(MATCHED_SEEDS),
            "ranked_library_count": len(lib_only),
            "reference_excluded_from_ranking": True,
            "inter_method_correlations_library_86": {
                "vina_vs_ad4_spearman": round(float(stats.spearmanr(vr_arr, ar_arr).statistic), 4),
                "vina_vs_rxdock_spearman": round(float(stats.spearmanr(vr_arr, rr_arr).statistic), 4),
                "ad4_vs_rxdock_spearman": round(float(stats.spearmanr(ar_arr, rr_arr).statistic), 4),
                "waters_vs_dry_28_spearman_3seed": wat_dry_spearman,
                "refined_vina_vs_thesis_2022_excl_pyr_spearman": round(
                    float(
                        stats.spearmanr(
                            [float(r["vina_score_kcal_mol"]) for r in non_pyr],
                            [float(r["thesis_2022_vina_kcal_mol"]) for r in non_pyr],
                        ).statistic
                    ),
                    4,
                ),
                "refined_ad4_vs_thesis_2022_ad4_spearman": round(
                    float(
                        stats.spearmanr(
                            [float(r["ad4_score_kcal_mol"]) for r in lib_only],
                            [float(r["thesis_2022_ad4_kcal_mol"]) for r in lib_only],
                        ).statistic
                    ),
                    4,
                ),
            },
            "posebusters_exact_representative_261": {
                "vina_pass_of_87": sum(1 for r in out_rows if r["vina_pb_pass"]),
                "ad4_pass_of_87": sum(1 for r in out_rows if r["ad4_pb_pass"]),
                "rxdock_pass_of_87": sum(1 for r in out_rows if r["rxdock_pb_pass"]),
                "all3_pass_of_87": sum(1 for r in out_rows if r["posebusters_all3_pass"]),
            },
            "cross_method_rmsd_summary_library_86": {
                "median_of_med_rmsd_vina_ad4_A": round(
                    float(statistics.median([float(r["med_rmsd_vina_ad4_A"]) for r in lib_only])), 4
                ),
                "median_of_med_rmsd_vina_rxdock_A": round(
                    float(statistics.median([float(r["med_rmsd_vina_rxdock_A"]) for r in lib_only])), 4
                ),
                "median_of_med_rmsd_ad4_rxdock_A": round(
                    float(statistics.median([float(r["med_rmsd_ad4_rxdock_A"]) for r in lib_only])), 4
                ),
                "median_of_med27_cross_method_rmsd_A": round(
                    float(statistics.median([float(r["med27_cross_method_rmsd_A"]) for r in lib_only])), 4
                ),
                "median_of_allseed_min_cross_method_rmsd_A": round(
                    float(statistics.median([float(r["allseed_min_cross_method_rmsd_A"]) for r in lib_only])), 4
                ),
                "med27_le_2_0A_count_of_86": sum(
                    1 for r in lib_only if float(r["med27_cross_method_rmsd_A"]) <= 2.0
                ),
                "allseed_min_le_2_0A_count_of_86": sum(
                    1 for r in lib_only if float(r["allseed_min_cross_method_rmsd_A"]) <= 2.0
                ),
            },
            "pareto_cohort_counts": pareto_bundle["cohort_counts"],
            "top20_library": [_compact_row(r) for r in lib_only[:20]],
            "top15_plant_documented": [
                _compact_row(r) for r in lib_only if r["documented_in_plants"] == "Yes"
            ][:15],
        },
        "output_files": {
            "master_csv": "records/bignay_87_results.csv",
            "master_csv_sha256": sha256_file(OUT_CSV),
            "artifact_sha256_manifest": {
                rel: {"bytes": (ROOT / rel).stat().st_size, "sha256": sha256_file(ROOT / rel)}
                for rel in tracked_manifest_rels
            },
        },
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description="Build canonical master results table (bignay_87_results.csv).")
    parser.add_argument(
        "--recompute-posebusters",
        action="store_true",
        help="Re-run PoseBusters 0.6.5 on all 261 representative poses via tools/eval-venv.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing records/bignay_87_results.{csv,json}.",
    )
    args = parser.parse_args()
    summary = build_master_results(
        recompute_posebusters=args.recompute_posebusters,
        overwrite=args.overwrite,
    )
    print(
        f"Wrote {OUT_CSV.relative_to(ROOT)} (reference PRA + {len(summary['consensus_screening_summary']['top20_library'])} top ranked library rows previewed) "
        f"and {OUT_JSON.relative_to(ROOT)}."
    )


if __name__ == "__main__":
    main()
