"""Run multi-seed Vina 1.2.7 virtual screening across all 111 library states and aggregate branch comparisons."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
from rdkit import Chem
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.compounds import _compute_average_ranks
from bignay_cadd.docking import DockingConfig, render_vina_config, run_vina_job, sha256_file
from bignay_cadd.validation import (
    audit_pose_geometry_and_clashes,
    cluster_poses_by_rmsd,
    compute_receptor_frame_rmsd,
    load_pdbqt_heavy_coords,
    verify_reference_inside_box,
)

HISTORICAL_CENTER = (40.092, 28.287, 57.099)
HISTORICAL_SIZE = (30.0, 30.0, 30.0)
DEFAULT_SEEDS = (101, 202, 303, 404, 505)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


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
    actual_cfg = meta.get("config", {})
    for k, v in expected_cfg.items():
        if actual_cfg.get(k) != v:
            return False
    return True


def _run_or_load_job(job: dict, *, resume: bool, overwrite: bool = False) -> dict:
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
            raise RuntimeError(f"Existing incomplete or mismatched job directory under --resume: {job_dir}")

    res = run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=job["job_name"])
    return {**res, "resumed": False}


def _rank_subset(rows: list[dict], score_key: str) -> dict[str, dict]:
    ranks = _compute_average_ranks([float(r[score_key]) for r in rows])
    return {
        row["parent_code"]: {
            "rank": rank,
            "state_id": row["state_id"],
            "score_kcal_mol": float(row[score_key]),
        }
        for row, rank in zip(rows, ranks)
    }


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vina", type=Path, default=ROOT / "tools" / "vina" / "1.2.7" / "vina")
    parser.add_argument(
        "--receptor",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt",
    )
    parser.add_argument("--states-csv", type=Path, default=ROOT / "records" / "screening" / "ligand_states_111.csv")
    parser.add_argument("--library-csv", type=Path, default=ROOT / "records" / "curation" / "compound_library.csv")
    parser.add_argument("--appendix-b-csv", type=Path, default=ROOT / "records" / "curation" / "thesis_appendix_b_historical.csv")
    parser.add_argument(
        "--reference-sdf",
        type=Path,
        default=ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "docking" / "screening_87_vina_dry",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=ROOT / "records" / "screening" / "screening_87_vina_dry.csv",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=ROOT / "records" / "screening" / "screening_87_vina_dry.json",
    )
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
        raise FileExistsError("Screening summary CSV or JSON already exists; refusing overwrite.")
    if not args.resume and not args.overwrite and args.output_dir.exists():
        raise FileExistsError(f"Output directory exists (pass --resume or pick fresh dir): {args.output_dir}")

    with args.states_csv.open("r", encoding="utf-8", newline="") as handle:
        states = list(csv.DictReader(handle))
    with args.library_csv.open("r", encoding="utf-8", newline="") as handle:
        library_by_code = {r["code"]: r for r in csv.DictReader(handle)}
    with args.appendix_b_csv.open("r", encoding="utf-8", newline="") as handle:
        app_b_by_code = {r["appendix_a_code"]: r for r in csv.DictReader(handle)}

    knt_ref = Chem.SDMolSupplier(str(args.reference_sdf), removeHs=True)[0]
    if knt_ref is None:
        raise ValueError(f"Failed to read crystal reference: {args.reference_sdf}")
    box_check = verify_reference_inside_box(args.reference_sdf, HISTORICAL_CENTER, HISTORICAL_SIZE)
    if not box_check["all_reference_heavy_atoms_inside"]:
        raise AssertionError("Crystal KNT is outside configured box!")

    rec_sha = sha256_file(args.receptor)
    rec_coords = load_pdbqt_heavy_coords(args.receptor)
    seeds = [int(s) for s in args.seeds]

    # Build job list ordered by descending rotatable_bonds, then heavy_atoms (LPT scheduling)
    jobs: list[dict] = []
    for st in states:
        lig_path = ROOT / st["pdbqt"]
        lig_sha = sha256_file(lig_path)
        for seed in seeds:
            job_dir = args.output_dir / st["state_id"] / f"seed-{seed}"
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
                    "state_id": st["state_id"],
                    "parent_code": st["parent_code"],
                    "rotatable_bonds": int(st["rotatable_bonds"]),
                    "heavy_atoms": int(st["heavy_atoms"]),
                    "seed": seed,
                    "job_name": f"{st['state_id']}_seed_{seed}",
                    "job_dir": job_dir,
                    "cfg": cfg,
                    "receptor_sha": rec_sha,
                    "ligand_sha": lig_sha,
                }
            )

    jobs.sort(key=lambda j: (-j["rotatable_bonds"], -j["heavy_atoms"], j["state_id"], j["seed"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started_wall = time.monotonic()
    results_by_key: dict[tuple[str, int], dict] = {}
    failures: list[dict] = []
    completed_count = 0
    total_jobs = len(jobs)

    print(
        f"Launching {total_jobs} Vina jobs ({len(states)} states x {len(seeds)} seeds) "
        f"with workers={args.workers}, cpu={args.cpu}, exhaustiveness={args.exhaustiveness}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(_run_or_load_job, job, resume=args.resume, overwrite=args.overwrite): job
            for job in jobs
        }
        for future in as_completed(future_map):
            job = future_map[future]
            completed_count += 1
            try:
                res = future.result()
                results_by_key[(job["state_id"], job["seed"])] = res
            except Exception as exc:  # noqa: BLE001
                failures.append({"state_id": job["state_id"], "seed": job["seed"], "error": str(exc)})
            if completed_count % 15 == 0 or completed_count == total_jobs:
                elapsed_min = round((time.monotonic() - started_wall) / 60.0, 2)
                print(
                    f"[{completed_count}/{total_jobs}] elapsed={elapsed_min} min failures={len(failures)}",
                    flush=True,
                )

    if failures:
        raise RuntimeError(f"Screening encountered {len(failures)} failed jobs: {failures[:5]}")

    # Aggregate per-state metrics
    summary_rows: list[dict] = []
    for st in states:
        sid = st["state_id"]
        code = st["parent_code"]
        top1_scores: list[float] = []
        top1_pose_records: list[dict] = []
        min_rec_dists: list[float] = []
        severe_rec_clashes = 0
        internal_clashes = 0
        all_inside_box = True
        elapsed_list: list[float] = []
        crystal_top1_rmsds: list[float] = []
        crystal_best20_rmsds: list[float] = []

        for seed in seeds:
            res = results_by_key[(sid, seed)]
            elapsed_list.append(float(res["metadata"]["elapsed_seconds"]))
            scores = res["scores"]
            pose_mols = res["pose_mols"]
            top1_score = float(scores[0]["affinity_kcal_mol"])
            top1_scores.append(top1_score)
            top1_mol = pose_mols[0]

            geom = audit_pose_geometry_and_clashes(top1_mol, rec_coords, HISTORICAL_CENTER, HISTORICAL_SIZE)
            min_rec_dists.append(float(geom["min_receptor_heavy_distance_angstrom"]))
            severe_rec_clashes += int(geom["severe_receptor_heavy_contacts_lt_2_0A"])
            internal_clashes += int(geom["internal_heavy_clashes_lt_1_8A"])
            if not geom["inside_box"]:
                all_inside_box = False

            knt_rmsd = None
            if code == "PRA":
                pose_rmsds = [
                    compute_receptor_frame_rmsd(pm, knt_ref, allow_protonation_mismatch=True)[
                        "rmsd_heavy_symmetry_angstrom"
                    ]
                    for pm in pose_mols
                ]
                knt_rmsd = pose_rmsds[0]
                crystal_top1_rmsds.append(pose_rmsds[0])
                crystal_best20_rmsds.append(min(pose_rmsds))

            top1_pose_records.append(
                {
                    "mol": top1_mol,
                    "seed": seed,
                    "mode": 1,
                    "score_kcal_mol": top1_score,
                    "rmsd_to_crystal_angstrom": knt_rmsd,
                }
            )

        clusters = cluster_poses_by_rmsd(top1_pose_records, cutoff_angstrom=2.0)
        c1 = clusters[0]
        arr = np.asarray(top1_scores, dtype=float)
        q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        lib_row = library_by_code[code]
        b_row = app_b_by_code[code]

        summary_rows.append(
            {
                "state_id": sid,
                "parent_code": code,
                "appendix_b_code": st["appendix_b_code"],
                "parent_name": st["parent_name"],
                "pubchem_cid": int(st["pubchem_cid"]),
                "in_historical_branch": st["in_historical_branch"].strip().lower() == "true",
                "in_refined_ph7_4_branch": st["in_refined_ph7_4_branch"].strip().lower() == "true",
                "formal_charge": int(st["formal_charge"]),
                "heavy_atoms": int(st["heavy_atoms"]),
                "rotatable_bonds": int(st["rotatable_bonds"]),
                "documented_in_plants": st.get("documented_in_plants", ""),
                "cid_name_match_flag": st["cid_name_match_flag"],
                "unassigned_tetrahedral_centers": int(st["unassigned_tetrahedral_centers"]),
                "unassigned_double_bonds": int(st["unassigned_double_bonds"]),
                "successful_seeds": len(seeds),
                "mean_elapsed_seconds": round(float(np.mean(elapsed_list)), 3),
                "median_top1_score_kcal_mol": round(float(q50), 4),
                "iqr_top1_score_kcal_mol": round(float(q75 - q25), 4),
                "mean_top1_score_kcal_mol": round(float(arr.mean()), 4),
                "sd_top1_score_kcal_mol": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                "best_top1_score_kcal_mol": round(float(arr.min()), 4),
                "worst_top1_score_kcal_mol": round(float(arr.max()), 4),
                "top1_cluster1_occupancy": c1["occupancy_fraction"],
                "top1_cluster1_distinct_seeds": c1["distinct_seed_count"],
                "top1_distinct_clusters_2_0A": len(clusters),
                "top1_all_inside_box": all_inside_box,
                "min_receptor_heavy_distance_angstrom": round(min(min_rec_dists), 4),
                "total_severe_receptor_clashes_lt_2_0A": severe_rec_clashes,
                "total_internal_heavy_clashes_lt_1_8A": internal_clashes,
                "crystal_knt_median_top1_rmsd_angstrom": (
                    round(float(np.median(crystal_top1_rmsds)), 4) if crystal_top1_rmsds else ""
                ),
                "crystal_knt_top1_success_le_2_0A": (
                    sum(1 for r in crystal_top1_rmsds if r <= 2.0) if crystal_top1_rmsds else ""
                ),
                "crystal_knt_best20_success_le_2_0A": (
                    sum(1 for r in crystal_best20_rmsds if r <= 2.0) if crystal_best20_rmsds else ""
                ),
                "historical_thesis_ad4_kcal_mol": float(b_row["historical_ad4_kcal_mol"]),
                "historical_thesis_vina_kcal_mol": float(b_row["historical_vina_kcal_mol"]),
                "historical_thesis_vina_rank": float(b_row["historical_vina_rank_thesis"]),
                "historical_thesis_rank_sum": float(b_row["historical_rank_sum_thesis"]),
                "historical_thesis_rmsd_angstrom": float(b_row["historical_reported_rmsd_angstrom"]),
                "formula": lib_row["formula"],
            }
        )

    hist_rows = [r for r in summary_rows if r["in_historical_branch"]]
    ref_rows = [r for r in summary_rows if r["in_refined_ph7_4_branch"]]
    plant_ref_rows = [
        r
        for r in ref_rows
        if r.get("documented_in_plants") in {"Reference", "Yes"}
    ]
    if len(hist_rows) != 87 or len(ref_rows) != 87:
        raise AssertionError(f"Expected 87 parents in each branch; got hist={len(hist_rows)}, ref={len(ref_rows)}")

    hist_ranks = _rank_subset(hist_rows, "median_top1_score_kcal_mol")
    ref_ranks = _rank_subset(ref_rows, "median_top1_score_kcal_mol")
    phyto_ranks = _rank_subset(plant_ref_rows, "median_top1_score_kcal_mol")

    pra_hist_score = hist_ranks["PRA"]["score_kcal_mol"]
    pra_ref_score = ref_ranks["PRA"]["score_kcal_mol"]

    # Attach branch ranks & deltas to every CSV row cleanly
    for row in summary_rows:
        code = row["parent_code"]
        row["historical_branch_rank"] = hist_ranks[code]["rank"] if row["in_historical_branch"] else ""
        row["delta_vs_pra_neutral_kcal_mol"] = (
            round(row["median_top1_score_kcal_mol"] - pra_hist_score, 4) if row["in_historical_branch"] else ""
        )
        row["refined_branch_rank"] = ref_ranks[code]["rank"] if row["in_refined_ph7_4_branch"] else ""
        row["delta_vs_pra_deprot_kcal_mol"] = (
            round(row["median_top1_score_kcal_mol"] - pra_ref_score, 4) if row["in_refined_ph7_4_branch"] else ""
        )
        row["refined_plant_documented_rank"] = (
            phyto_ranks[code]["rank"] if (row["in_refined_ph7_4_branch"] and code in phyto_ranks) else ""
        )

    # Verify PRA positive control inside full screening run
    pra_ref_row = next(r for r in ref_rows if r["parent_code"] == "PRA")
    if float(pra_ref_row["crystal_knt_median_top1_rmsd_angstrom"]) > 2.0:
        raise AssertionError(f"PRA_deprot positive control failed RMSD <= 2.0 A: {pra_ref_row}")

    # Correlations (all 87, plus 86 excluding thesis PYR +6.2 entry)
    codes_all = sorted(hist_ranks)
    codes_no_pyr = [c for c in codes_all if c != "PYR"]

    def _corr_pair(xs: list[float], ys: list[float]) -> dict[str, float]:
        sp = stats.spearmanr(xs, ys)
        kt = stats.kendalltau(xs, ys)
        return {
            "n": len(xs),
            "spearman_rho": round(float(sp.statistic), 4),
            "spearman_pvalue": float(sp.pvalue),
            "kendall_tau": round(float(kt.statistic), 4),
            "kendall_pvalue": float(kt.pvalue),
        }

    thesis_vina_all = [float(app_b_by_code[c]["historical_vina_kcal_mol"]) for c in codes_all]
    our_hist_all = [hist_ranks[c]["score_kcal_mol"] for c in codes_all]
    our_ref_all = [ref_ranks[c]["score_kcal_mol"] for c in codes_all]
    thesis_rsum_all = [float(app_b_by_code[c]["historical_rank_sum_thesis"]) for c in codes_all]

    thesis_vina_no_pyr = [float(app_b_by_code[c]["historical_vina_kcal_mol"]) for c in codes_no_pyr]
    our_hist_no_pyr = [hist_ranks[c]["score_kcal_mol"] for c in codes_no_pyr]

    correlations = {
        "historical_neutral_vs_thesis_vina_all87": _corr_pair(our_hist_all, thesis_vina_all),
        "historical_neutral_vs_thesis_vina_excl_pyr86": _corr_pair(our_hist_no_pyr, thesis_vina_no_pyr),
        "refined_ph7_4_vs_historical_neutral_all87": _corr_pair(our_ref_all, our_hist_all),
        "refined_ph7_4_vs_thesis_vina_all87": _corr_pair(our_ref_all, thesis_vina_all),
        "refined_ph7_4_vs_thesis_rank_sum_all87": _corr_pair(our_ref_all, thesis_rsum_all),
    }

    # Table 4 comparison + Top-15 ranked lists
    table4_codes = ["PRA", "GLC", "STI", "SQU", "VTE", "TNP", "DBA", "RHA", "UBS", "LIN", "EPI", "DPR", "THA"]
    ref_by_code = {r["parent_code"]: r for r in ref_rows}
    hist_by_code = {r["parent_code"]: r for r in hist_rows}
    table4_comparison = []
    for c in table4_codes:
        rr = ref_by_code[c]
        hr = hist_by_code[c]
        table4_comparison.append(
            {
                "code": c,
                "name": rr["parent_name"],
                "documented_in_plants": rr.get("documented_in_plants", ""),
                "thesis_ad4": rr["historical_thesis_ad4_kcal_mol"],
                "thesis_vina": rr["historical_thesis_vina_kcal_mol"],
                "thesis_rank_sum": rr["historical_thesis_rank_sum"],
                "historical_neutral_vina_median": hr["median_top1_score_kcal_mol"],
                "historical_neutral_rank": hr["historical_branch_rank"],
                "refined_ph7_4_state": rr["state_id"],
                "refined_ph7_4_charge": rr["formal_charge"],
                "refined_ph7_4_vina_median": rr["median_top1_score_kcal_mol"],
                "refined_ph7_4_rank": rr["refined_branch_rank"],
                "refined_plant_documented_rank": rr["refined_plant_documented_rank"],
                "delta_vs_pra_deprot_kcal_mol": rr["delta_vs_pra_deprot_kcal_mol"],
                "cluster1_occupancy": rr["top1_cluster1_occupancy"],
            }
        )

    top15_refined_all = sorted(ref_rows, key=lambda r: (r["refined_branch_rank"], r["parent_code"]))[:15]
    top15_refined_plant_yes = sorted(plant_ref_rows, key=lambda r: (r["refined_plant_documented_rank"], r["parent_code"]))[:15]
    top15_historical = sorted(hist_rows, key=lambda r: (r["historical_branch_rank"], r["parent_code"]))[:15]

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    sorted_csv = sorted(summary_rows, key=lambda r: (str(r["refined_branch_rank"] or 999), r["state_id"]))
    mode = "w" if args.overwrite else "x"
    with args.summary_csv.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sorted_csv[0].keys()))
        writer.writeheader()
        writer.writerows(sorted_csv)

    total_wall_min = round((time.monotonic() - started_wall) / 60.0, 2)
    payload = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": "completed_all_555_jobs_zero_failures",
        "receptor": _rel(args.receptor),
        "receptor_sha256": rec_sha,
        "states_csv": _rel(args.states_csv),
        "states_csv_sha256": sha256_file(args.states_csv),
        "reference_crystal_sdf": _rel(args.reference_sdf),
        "reference_crystal_sha256": sha256_file(args.reference_sdf),
        "output_dir": _rel(args.output_dir),
        "summary_csv": _rel(args.summary_csv),
        "summary_csv_sha256": sha256_file(args.summary_csv),
        "docking_settings": {
            "scoring": "vina",
            "center_angstrom": list(HISTORICAL_CENTER),
            "size_angstrom": list(HISTORICAL_SIZE),
            "exhaustiveness": args.exhaustiveness,
            "num_modes": args.num_modes,
            "energy_range_kcal_mol": args.energy_range,
            "cpu_per_job": args.cpu,
            "workers": args.workers,
            "seeds": seeds,
        },
        "execution_summary": {
            "total_states": len(states),
            "total_jobs": total_jobs,
            "completed_jobs": total_jobs - len(failures),
            "failed_jobs": len(failures),
            "wall_clock_minutes": total_wall_min,
            "pra_deprot_crystal_median_top1_rmsd_angstrom": pra_ref_row["crystal_knt_median_top1_rmsd_angstrom"],
            "pra_deprot_crystal_top1_success_le_2_0A": pra_ref_row["crystal_knt_top1_success_le_2_0A"],
            "states_with_any_severe_receptor_clash": sum(
                1 for r in summary_rows if r["total_severe_receptor_clashes_lt_2_0A"] > 0
            ),
            "states_with_any_internal_clash": sum(
                1 for r in summary_rows if r["total_internal_heavy_clashes_lt_1_8A"] > 0
            ),
            "refined_compounds_beating_pra_deprot": [
                {
                    "code": r["parent_code"],
                    "state_id": r["state_id"],
                    "score": r["median_top1_score_kcal_mol"],
                    "documented_in_plants": r.get("documented_in_plants", ""),
                }
                for r in ref_rows
                if r["median_top1_score_kcal_mol"] < pra_ref_score
            ],
            "historical_compounds_beating_pra_neutral": [
                {
                    "code": r["parent_code"],
                    "state_id": r["state_id"],
                    "score": r["median_top1_score_kcal_mol"],
                    "documented_in_plants": r.get("documented_in_plants", ""),
                }
                for r in hist_rows
                if r["median_top1_score_kcal_mol"] < pra_hist_score
            ],
        },
        "correlations": correlations,
        "table4_reassessment_comparison": table4_comparison,
        "top15_refined_all87": [
            {
                "rank": r["refined_branch_rank"],
                "code": r["parent_code"],
                "state_id": r["state_id"],
                "name": r["parent_name"],
                "score": r["median_top1_score_kcal_mol"],
                "delta_vs_pra": r["delta_vs_pra_deprot_kcal_mol"],
                "documented_in_plants": r.get("documented_in_plants", ""),
            }
            for r in top15_refined_all
        ],
        "top15_refined_plant_yeschemical_only": [
            {
                "plant_rank": r["refined_plant_documented_rank"],
                "all_rank": r["refined_branch_rank"],
                "code": r["parent_code"],
                "state_id": r["state_id"],
                "name": r["parent_name"],
                "score": r["median_top1_score_kcal_mol"],
                "delta_vs_pra": r["delta_vs_pra_deprot_kcal_mol"],
                "cid_name_match_flag": r["cid_name_match_flag"],
            }
            for r in top15_refined_plant_yes
        ],
        "top15_historical_neutral": [
            {
                "rank": r["historical_branch_rank"],
                "code": r["parent_code"],
                "state_id": r["state_id"],
                "name": r["parent_name"],
                "score": r["median_top1_score_kcal_mol"],
                "delta_vs_pra": r["delta_vs_pra_neutral_kcal_mol"],
                "documented_in_plants": r.get("documented_in_plants", ""),
            }
            for r in top15_historical
        ],
    }
    with args.summary_json.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print("\n=== SCREENING COMPLETE ===")
    print(json.dumps(payload["execution_summary"], indent=2))
    print("Correlations:", json.dumps(payload["correlations"], indent=2))


if __name__ == "__main__":
    main()
