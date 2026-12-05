"""Run hydrated-pocket sensitivity screening (receptor_6rz4_waters.pdbqt) on the 28-state cohort."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from rdkit import Chem
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.compounds import _compute_average_ranks
from bignay_cadd.docking import DockingConfig, run_vina_job, sha256_file
from bignay_cadd.interactions import (
    INTERACTION_METHOD_METADATA,
    audit_pose_chemistry_and_internal_geometry,
    build_crystal_knt_variants,
    compute_bitset_tanimoto,
    detect_interactions,
    extract_receptor_features,
)
from bignay_cadd.validation import (
    cluster_poses_by_rmsd,
    compute_receptor_frame_rmsd,
    load_pdbqt_heavy_coords,
    verify_reference_inside_box,
)


HISTORICAL_CENTER = (40.092, 28.287, 57.099)
HISTORICAL_SIZE = (30.0, 30.0, 30.0)
DEFAULT_SEEDS = (101, 202, 303, 404, 505)

# Exact deduplicated union: PRA + Top-15 refined + all Front-1 (all86 & phyto67) + Table 4 states
HYDRATED_COHORT_CODES: tuple[str, ...] = (
    "PRA", "GLC", "VTE", "STI", "SQU", "RHA", "TNP", "EPI", "EBC", "DPR",
    "MLA", "LRG", "ADB", "TET", "DBA", "UBS", "HNE", "PHL", "OCT", "LIN",
    "FAR", "THA", "CIA", "DHK", "ESA", "TBP", "CCA", "MSA",
)


def _is_valid_completed_job(
    job_dir: Path,
    cfg: DockingConfig,
    *,
    receptor_sha: str,
    ligand_sha: str,
) -> bool:
    meta_path = job_dir / "metadata.json"
    pdbqt_path = job_dir / "poses.pdbqt"
    sdf_path = job_dir / "poses.sdf"
    cfg_path = job_dir / "config.txt"
    if not (meta_path.is_file() and pdbqt_path.is_file() and sdf_path.is_file() and cfg_path.is_file()):
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("status") != "completed":
        return False
    in_sha = meta.get("inputs_sha256", {})
    if in_sha.get("receptor") != receptor_sha or in_sha.get("ligand") != ligand_sha:
        return False
    actual_cfg = meta.get("config", {})
    expected_cfg = {
        "center_x": HISTORICAL_CENTER[0],
        "center_y": HISTORICAL_CENTER[1],
        "center_z": HISTORICAL_CENTER[2],
        "size_x": HISTORICAL_SIZE[0],
        "size_y": HISTORICAL_SIZE[1],
        "size_z": HISTORICAL_SIZE[2],
        "seed": cfg.seed,
        "exhaustiveness": cfg.exhaustiveness,
        "num_modes": cfg.num_modes,
        "energy_range": cfg.energy_range,
        "scoring": cfg.scoring,
    }
    return all(actual_cfg.get(k) == v for k, v in expected_cfg.items())


def _run_or_load_job(job: dict[str, Any], *, resume: bool, overwrite: bool = False) -> dict[str, Any]:
    job_dir: Path = job["job_dir"]
    cfg: DockingConfig = job["cfg"]
    if resume and job_dir.exists():
        if _is_valid_completed_job(
            job_dir,
            cfg,
            receptor_sha=job["receptor_sha"],
            ligand_sha=job["ligand_sha"],
        ):
            meta = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
            pose_mols = [m for m in Chem.SDMolSupplier(str(job_dir / "poses.sdf"), removeHs=False) if m is not None]
            if len(pose_mols) != len(meta["scores"]):
                raise ValueError(f"Pose count mismatch reloading {job_dir / 'poses.sdf'}")
            return {"metadata": meta, "pose_mols": pose_mols, "scores": meta["scores"], "resumed": True}
        if overwrite:
            shutil.rmtree(job_dir)
        else:
            raise RuntimeError(f"Incomplete or mismatched job directory under --resume: {job_dir}")

    res = run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=job["job_name"])
    return {**res, "resumed": False}


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vina", type=Path, default=ROOT / "tools" / "vina" / "1.2.7" / "vina")
    parser.add_argument("--receptor", type=Path, default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_waters.pdbqt")
    parser.add_argument("--receptor-pdb", type=Path, default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_waters.pdb")
    parser.add_argument("--states-csv", type=Path, default=ROOT / "records" / "screening" / "ligand_states_111.csv")
    parser.add_argument("--dry-summary-csv", type=Path, default=ROOT / "records" / "screening" / "screening_87_vina_dry.csv")
    parser.add_argument("--dry-inter-csv", type=Path, default=ROOT / "records" / "screening" / "interactions_87_vina_dry.csv")
    parser.add_argument("--dry-dir", type=Path, default=ROOT / "outputs" / "docking" / "screening_87_vina_dry")
    parser.add_argument("--reference-sdf", type=Path, default=ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "docking" / "screening_28_vina_waters")
    parser.add_argument("--summary-csv", type=Path, default=ROOT / "records" / "screening" / "screening_28_vina_waters.csv")
    parser.add_argument("--summary-json", type=Path, default=ROOT / "records" / "screening" / "screening_28_vina_waters.json")
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--num-modes", type=int, default=20)
    parser.add_argument("--energy-range", type=float, default=3.0)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.overwrite and (args.summary_csv.exists() or args.summary_json.exists()):
        raise FileExistsError("Hydrated summary CSV or JSON already exists; refusing overwrite.")
    if not args.resume and not args.overwrite and args.output_dir.exists():
        raise FileExistsError(f"Output directory exists (pass --resume or fresh path): {args.output_dir}")

    with args.states_csv.open("r", encoding="utf-8", newline="") as handle:
        refined_states_by_code = {
            r["parent_code"]: r
            for r in csv.DictReader(handle)
            if r["in_refined_ph7_4_branch"] == "True"
        }
    with args.dry_summary_csv.open("r", encoding="utf-8", newline="") as handle:
        dry_sum_by_state = {r["state_id"]: r for r in csv.DictReader(handle)}
    with args.dry_inter_csv.open("r", encoding="utf-8", newline="") as handle:
        dry_inter_by_state = {r["state_id"]: r for r in csv.DictReader(handle)}

    cohort_states = [refined_states_by_code[c] for c in HYDRATED_COHORT_CODES]
    box_check = verify_reference_inside_box(args.reference_sdf, HISTORICAL_CENTER, HISTORICAL_SIZE)
    if not box_check["all_reference_heavy_atoms_inside"]:
        raise AssertionError("Crystal KNT is outside docking box!")

    rec_sha = sha256_file(args.receptor)
    seeds = [int(s) for s in args.seeds]

    jobs: list[dict[str, Any]] = []
    for st in cohort_states:
        sid = st["state_id"]
        lig_path = ROOT / st["pdbqt"]
        lig_sha = sha256_file(lig_path)
        for seed in seeds:
            job_dir = args.output_dir / sid / f"seed-{seed}"
            cfg = DockingConfig(
                executable=args.vina,
                receptor=args.receptor,
                ligand=lig_path,
                out=job_dir / "poses.pdbqt",
                center_x=HISTORICAL_CENTER[0],
                center_y=HISTORICAL_CENTER[1],
                center_z=HISTORICAL_CENTER[2],
                size_x=HISTORICAL_SIZE[0],
                size_y=HISTORICAL_SIZE[1],
                size_z=HISTORICAL_SIZE[2],
                seed=seed,
                exhaustiveness=args.exhaustiveness,
                num_modes=args.num_modes,
                energy_range=args.energy_range,
                cpu=args.cpu,
                scoring="vina",
            )
            jobs.append(
                {
                    "state_id": sid,
                    "parent_code": st["parent_code"],
                    "rotatable_bonds": int(st["rotatable_bonds"]),
                    "heavy_atoms": int(st["heavy_atoms"]),
                    "seed": seed,
                    "job_name": f"{sid}_waters_seed_{seed}",
                    "job_dir": job_dir,
                    "cfg": cfg,
                    "receptor_sha": rec_sha,
                    "ligand_sha": lig_sha,
                }
            )

    jobs.sort(key=lambda j: (-j["rotatable_bonds"], -j["heavy_atoms"], j["state_id"], j["seed"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_wall = time.monotonic()

    print(
        f"[Hydrated Vina] Launching {len(jobs)} hydrated Vina jobs ({len(cohort_states)} states x {len(seeds)} seeds) "
        f"with workers={args.workers}, cpu={args.cpu}",
        flush=True,
    )

    results_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fut_to_job = {
            pool.submit(_run_or_load_job, j, resume=args.resume, overwrite=args.overwrite): j
            for j in jobs
        }
        done_count = 0
        for fut in as_completed(fut_to_job):
            j = fut_to_job[fut]
            res = fut.result()
            results_by_key[(j["state_id"], j["seed"])] = res
            done_count += 1
            if done_count % 20 == 0 or done_count == len(jobs):
                elapsed_min = (time.monotonic() - started_wall) / 60.0
                print(
                    f"[Hydrated Vina] Completed {done_count}/{len(jobs)} jobs ({elapsed_min:.1f} min) "
                    f"last={j['state_id']} seed={j['seed']} top1={res['scores'][0]['affinity_kcal_mol']}",
                    flush=True,
                )

    # Analyze hydrated vs dry structures & interactions
    rec_waters_feats = extract_receptor_features(args.receptor_pdb)
    rec_pdbqt_heavy = load_pdbqt_heavy_coords(args.receptor)
    knt_variants = build_crystal_knt_variants(args.reference_sdf)
    knt_phys_res = detect_interactions(rec_waters_feats, knt_variants["KNT_physiological_deprot"])
    knt_bits = knt_phys_res["bits"]
    knt_polar_bits = knt_phys_res["polar_bits"]
    knt_ref_mol = Chem.SDMolSupplier(str(args.reference_sdf), removeHs=True)[0]

    rows: list[dict[str, Any]] = []
    detail_states: dict[str, Any] = {}

    for st in cohort_states:
        sid = st["state_id"]
        code = st["parent_code"]
        dry_s = dry_sum_by_state[sid]
        dry_i = dry_inter_by_state[sid]
        ref_start_mol = Chem.MolFromMolFile(str(ROOT / st["sdf"]), removeHs=False, sanitize=True)

        seed_scores: list[float] = []
        seed_elapsed: list[float] = []
        seed_qc_pass = 0
        seed_shift_rmsds: list[float] = []
        pra_crystal_rmsds: list[float] = []
        bit_counts: dict[tuple[str, str], int] = {}
        w2106_seeds = 0
        w2111_seeds = 0
        either_water_seeds = 0
        top1_cluster_records: list[dict[str, Any]] = []

        for seed in seeds:
            res = results_by_key[(sid, seed)]
            top1_pose = res["pose_mols"][0]
            top1_score = float(res["scores"][0]["affinity_kcal_mol"])
            seed_scores.append(top1_score)
            seed_elapsed.append(float(res["metadata"].get("elapsed_seconds", 0.0)))

            qc = audit_pose_chemistry_and_internal_geometry(
                top1_pose,
                ref_start_mol,
                rec_pdbqt_heavy,
                HISTORICAL_CENTER,
                HISTORICAL_SIZE,
            )
            if qc["pose_qc_pass"]:
                seed_qc_pass += 1

            ires = detect_interactions(rec_waters_feats, top1_pose)
            for b in ires["bits"]:
                bit_counts[b] = bit_counts.get(b, 0) + 1
            hit_2106 = ("W:HOH2106", "hbond") in ires["bits"]
            hit_2111 = ("W:HOH2111", "hbond") in ires["bits"]
            if hit_2106:
                w2106_seeds += 1
            if hit_2111:
                w2111_seeds += 1
            if hit_2106 or hit_2111:
                either_water_seeds += 1

            # Compare water top1 pose vs dry top1 pose in fixed receptor frame
            dry_pose_sdf = args.dry_dir / sid / f"seed-{seed}" / "poses.sdf"
            dry_top1 = [m for m in Chem.SDMolSupplier(str(dry_pose_sdf), removeHs=False) if m is not None][0]
            shift = compute_receptor_frame_rmsd(top1_pose, dry_top1, allow_protonation_mismatch=True)
            seed_shift_rmsds.append(float(shift["rmsd_heavy_symmetry_angstrom"]))

            if sid == "PRA_deprot":
                c_rmsd = compute_receptor_frame_rmsd(top1_pose, knt_ref_mol, allow_protonation_mismatch=True)
                pra_crystal_rmsds.append(float(c_rmsd["rmsd_heavy_symmetry_angstrom"]))

            top1_cluster_records.append(
                {
                    "mol": top1_pose,
                    "seed": seed,
                    "mode": 1,
                    "score_kcal_mol": top1_score,
                }
            )

        clusters = cluster_poses_by_rmsd(top1_cluster_records, cutoff_angstrom=2.0)
        majority_threshold = len(seeds) // 2 + 1
        consensus_bits = {b for b, cnt in bit_counts.items() if cnt >= majority_threshold}
        polar_set = set(INTERACTION_METHOD_METADATA["polar_aromatic_types"])
        consensus_polar = {b for b in consensus_bits if b[1] in polar_set}

        w_med = round(float(np.median(seed_scores)), 4)
        dry_med = float(dry_s["median_top1_score_kcal_mol"])
        knt_ov = len(consensus_polar & knt_polar_bits)

        row_dict = {
            "state_id": sid,
            "parent_code": code,
            "parent_name": dry_s["parent_name"],
            "documented_in_plants": dry_s.get("documented_in_plants", ""),
            "formal_charge": int(dry_s["formal_charge"]),
            "dry_cohort_rank": "",
            "waters_cohort_rank": "",
            "dry_all87_rank": float(dry_s["refined_branch_rank"]),
            "dry_median_top1_kcal_mol": dry_med,
            "waters_median_top1_kcal_mol": w_med,
            "delta_waters_minus_dry_kcal_mol": round(w_med - dry_med, 4),
            "waters_best_top1_kcal_mol": round(min(seed_scores), 4),
            "waters_worst_top1_kcal_mol": round(max(seed_scores), 4),
            "dry_top1_cluster1_occupancy": float(dry_s["top1_cluster1_occupancy"]),
            "waters_top1_cluster1_occupancy": clusters[0]["occupancy_fraction"],
            "median_pose_shift_dry_vs_waters_rmsd_angstrom": round(float(np.median(seed_shift_rmsds)), 4),
            "max_pose_shift_dry_vs_waters_rmsd_angstrom": round(float(max(seed_shift_rmsds)), 4),
            "waters_pose_qc_pass_seeds": seed_qc_pass,
            "w2106_hbond_seeds": w2106_seeds,
            "w2111_hbond_seeds": w2111_seeds,
            "either_water_hbond_seeds": either_water_seeds,
            "dry_consensus_tanimoto_vs_knt": float(dry_i["consensus_tanimoto_all_vs_knt"]),
            "waters_consensus_tanimoto_vs_knt_waters": round(compute_bitset_tanimoto(consensus_bits, knt_bits), 4),
            "waters_consensus_tanimoto_polar_vs_knt_waters": round(compute_bitset_tanimoto(consensus_polar, knt_polar_bits), 4),
            "waters_knt_polar_anchor_overlap_count": knt_ov,
            "mean_elapsed_seconds": round(float(np.mean(seed_elapsed)), 3),
        }
        rows.append(row_dict)
        detail_states[sid] = {
            "seed_scores_kcal_mol": seed_scores,
            "seed_pose_shifts_vs_dry_rmsd_angstrom": seed_shift_rmsds,
            "pra_crystal_rmsds_angstrom": pra_crystal_rmsds if sid == "PRA_deprot" else None,
            "consensus_bits": sorted(f"{b[0]}|{b[1]}" for b in consensus_bits),
            "water_hbond_counts": {"W:HOH2106": w2106_seeds, "W:HOH2111": w2111_seeds},
        }

    dry_ranks = _compute_average_ranks([r["dry_median_top1_kcal_mol"] for r in rows])
    wat_ranks = _compute_average_ranks([r["waters_median_top1_kcal_mol"] for r in rows])
    for r, dr, wr in zip(rows, dry_ranks, wat_ranks):
        r["dry_cohort_rank"] = dr
        r["waters_cohort_rank"] = wr

    rows.sort(key=lambda r: (r["waters_cohort_rank"], r["parent_code"]))

    if detail_states["PRA_deprot"]["pra_crystal_rmsds_angstrom"]:
        pra_med_rmsd = float(np.median(detail_states["PRA_deprot"]["pra_crystal_rmsds_angstrom"]))
        if pra_med_rmsd > 2.0:
            raise AssertionError(f"PRA_deprot hydrated crystal RMSD failed <= 2.0 A: {pra_med_rmsd}")

    # Rank concordance dry vs waters
    d_scores = [r["dry_median_top1_kcal_mol"] for r in rows]
    w_scores = [r["waters_median_top1_kcal_mol"] for r in rows]
    d_non_pra = [r["dry_median_top1_kcal_mol"] for r in rows if r["parent_code"] != "PRA"]
    w_non_pra = [r["waters_median_top1_kcal_mol"] for r in rows if r["parent_code"] != "PRA"]

    sp_all = stats.spearmanr(d_scores, w_scores)
    kt_all = stats.kendalltau(d_scores, w_scores)
    sp_non = stats.spearmanr(d_non_pra, w_non_pra)
    kt_non = stats.kendalltau(d_non_pra, w_non_pra)

    mode = "w" if args.overwrite else "x"
    with args.summary_csv.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    wall_min = round((time.monotonic() - started_wall) / 60.0, 2)
    payload = {
        "generated_at_utc": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "screening_28_vina_waters",
        "status": f"completed_{len(jobs)}_hydrated_jobs_zero_failures",
        "inputs": {
            "receptor_pdbqt": str(args.receptor.relative_to(ROOT)),
            "receptor_pdbqt_sha256": rec_sha,
            "receptor_pdb": str(args.receptor_pdb.relative_to(ROOT)),
            "receptor_pdb_sha256": sha256_file(args.receptor_pdb),
            "crystal_knt_sdf_sha256": sha256_file(args.reference_sdf),
            "cohort_codes": list(HYDRATED_COHORT_CODES),
        },
        "docking_settings": {
            "scoring": "vina",
            "center_angstrom": list(HISTORICAL_CENTER),
            "size_angstrom": list(HISTORICAL_SIZE),
            "exhaustiveness": args.exhaustiveness,
            "num_modes": args.num_modes,
            "energy_range_kcal_mol": args.energy_range,
            "seeds": seeds,
            "workers": args.workers,
            "cpu_per_job": args.cpu,
        },
        "execution_summary": {
            "total_states": len(rows),
            "total_jobs": len(jobs),
            "wall_clock_minutes": wall_min,
            "all_140_top1_pose_qc_pass": all(r["waters_pose_qc_pass_seeds"] == len(seeds) for r in rows),
            "pra_deprot_waters_median_score_kcal_mol": next(r for r in rows if r["parent_code"] == "PRA")["waters_median_top1_kcal_mol"],
            "pra_deprot_waters_crystal_median_rmsd_angstrom": round(float(np.median(detail_states["PRA_deprot"]["pra_crystal_rmsds_angstrom"])), 4),
            "compounds_beating_pra_deprot_hydrated": sum(1 for r in rows if r["parent_code"] != "PRA" and r["waters_median_top1_kcal_mol"] < next(x for x in rows if x["parent_code"] == "PRA")["waters_median_top1_kcal_mol"]),
            "states_with_w2106_or_w2111_consensus_hbond": [
                r["state_id"] for r in rows if r["w2106_hbond_seeds"] >= (len(seeds) // 2 + 1) or r["w2111_hbond_seeds"] >= (len(seeds) // 2 + 1)
            ],
        },
        "knt_crystal_waters_contacts": {
            "polar_aromatic_bits": sorted(f"{b[0]}|{b[1]}" for b in knt_polar_bits),
            "water_events": [e for e in knt_phys_res["events"] if e["residue"].startswith("W:")],
        },
        "correlations": {
            "dry_vs_waters_all28": {
                "n": len(rows),
                "spearman_rho": round(float(sp_all.statistic), 4),
                "kendall_tau": round(float(kt_all.statistic), 4),
            },
            "dry_vs_waters_excl_pra27": {
                "n": len(d_non_pra),
                "spearman_rho": round(float(sp_non.statistic), 4),
                "kendall_tau": round(float(kt_non.statistic), 4),
            },
        },
        "cohort_table": rows,
        "states": detail_states,
        "output_files": {
            "csv": str(args.summary_csv.relative_to(ROOT)),
            "csv_sha256": sha256_file(args.summary_csv),
        },
    }
    with args.summary_json.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(
        f"[Hydrated Vina] Complete in {wall_min} min | PRA_deprot waters={payload['execution_summary']['pra_deprot_waters_median_score_kcal_mol']} "
        f"(RMSD={payload['execution_summary']['pra_deprot_waters_crystal_median_rmsd_angstrom']} A) | "
        f"Spearman rho (N=28)={payload['correlations']['dry_vs_waters_all28']['spearman_rho']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
