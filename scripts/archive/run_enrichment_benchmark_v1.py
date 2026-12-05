"""Run M04b retrospective CysLT1R (PubChem Q9Y271 / 6RZ4) active/inactive/decoy docking benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.docking import DockingConfig, run_vina_job, sha256_file
from bignay_cadd.enrichment import evaluate_enrichment_suite
from bignay_cadd.interactions import (
    audit_pose_chemistry_and_internal_geometry,
    build_crystal_knt_variants,
    compute_bitset_tanimoto,
    detect_interactions,
    extract_receptor_features,
)
from bignay_cadd.validation import (
    compute_receptor_frame_rmsd,
    load_pdbqt_heavy_coords,
)


HISTORICAL_CENTER = (40.092, 28.287, 57.099)
HISTORICAL_SIZE = (30.0, 30.0, 30.0)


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


def _run_or_load_job(job: dict[str, Any], *, resume: bool) -> dict[str, Any]:
    job_dir: Path = job["job_dir"]
    cfg: DockingConfig = job["cfg"]
    if resume and job_dir.exists():
        if not _is_valid_completed_job(
            job_dir,
            cfg,
            receptor_sha=job["receptor_sha"],
            ligand_sha=job["ligand_sha"],
        ):
            raise RuntimeError(f"Incomplete or mismatched job directory under --resume: {job_dir}")
        meta = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
        pose_mols = [m for m in Chem.SDMolSupplier(str(job_dir / "poses.sdf"), removeHs=False) if m is not None]
        return {"metadata": meta, "pose_mols": pose_mols, "scores": meta["scores"]}
    return run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=job["state_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vina", type=Path, default=ROOT / "tools" / "vina" / "1.2.7" / "vina")
    parser.add_argument("--receptor", type=Path, default=ROOT / "inputs" / "prepared" / "6rz4" / "refined-protonated-dry.pdbqt")
    parser.add_argument("--receptor-pdb", type=Path, default=ROOT / "inputs" / "prepared" / "6rz4" / "refined-protonated-dry-qc.pdb")
    parser.add_argument("--lib-csv", type=Path, default=ROOT / "records" / "enrichment_benchmark_library.csv")
    parser.add_argument("--states-csv", type=Path, default=ROOT / "records" / "screening" / "ligand_states_111.csv")
    parser.add_argument("--reference-sdf", type=Path, default=ROOT / "inputs" / "reference" / "6rz4" / "KNT-crystal.sdf")
    parser.add_argument("--prio-csv", type=Path, default=ROOT / "records" / "archive" / "candidate_prioritization_v1.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "docking" / "enrichment-6rz4-001")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "records" / "enrichment-6rz4-benchmark.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "records" / "enrichment-6rz4-benchmark.json")
    parser.add_argument("--exhaustiveness", type=int, default=16)
    parser.add_argument("--num-modes", type=int, default=10)
    parser.add_argument("--energy-range", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.out_csv.exists() or args.out_json.exists():
        raise FileExistsError("Enrichment benchmark outputs already exist; refusing overwrite.")
    if not args.resume and args.output_dir.exists():
        raise FileExistsError(f"Output directory exists (pass --resume or fresh path): {args.output_dir}")

    with args.lib_csv.open("r", encoding="utf-8", newline="") as handle:
        bench_rows = list(csv.DictReader(handle))
    with args.states_csv.open("r", encoding="utf-8", newline="") as handle:
        pra_state = next(r for r in csv.DictReader(handle) if r["state_id"] == "PRA_deprot")
    with args.prio_csv.open("r", encoding="utf-8", newline="") as handle:
        prio_by_code = {r["code"]: r for r in csv.DictReader(handle)}

    rec_sha = sha256_file(args.receptor)

    # Add PRA_deprot benchmark control under identical docking settings
    all_entries = [
        {
            "state_id": "reference_control__PRA_deprot",
            "compound_id": "CID_4887",
            "pref_name": "PRANLUKAST (crystal control)",
            "role": "reference_control",
            "label": "1",
            "pic50_value": "9.097",
            "formal_charge": pra_state["formal_charge"],
            "mw": prio_by_code["PRA"]["mw_rdkit_da"],
            "clogp": prio_by_code["PRA"]["clogp"],
            "hbd": prio_by_code["PRA"]["hbd"],
            "hba": prio_by_code["PRA"]["hba"],
            "rot_bonds": prio_by_code["PRA"]["rotatable_bonds"],
            "heavy_atoms": pra_state["heavy_atoms"],
            "max_morgan_to_actives": "1.0",
            "matched_active_id": "",
            "sdf": pra_state["sdf"],
            "pdbqt": pra_state["pdbqt"],
        }
    ] + bench_rows

    jobs: list[dict[str, Any]] = []
    for row in all_entries:
        sid = row["state_id"]
        lig_path = ROOT / row["pdbqt"]
        lig_sha = sha256_file(lig_path)
        job_dir = args.output_dir / sid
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
            seed=args.seed,
            exhaustiveness=args.exhaustiveness,
            num_modes=args.num_modes,
            energy_range=args.energy_range,
            cpu=args.cpu,
            scoring="vina",
        )
        jobs.append(
            {
                "row": row,
                "state_id": sid,
                "rot_bonds": int(row["rot_bonds"]),
                "heavy_atoms": int(row["heavy_atoms"]),
                "job_dir": job_dir,
                "cfg": cfg,
                "receptor_sha": rec_sha,
                "ligand_sha": lig_sha,
            }
        )

    jobs.sort(key=lambda j: (-j["rot_bonds"], -j["heavy_atoms"], j["state_id"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    print(
        f"[M04b] Launching {len(jobs)} Vina jobs (exhaustiveness={args.exhaustiveness}, seed={args.seed}, "
        f"workers={args.workers}, cpu={args.cpu})",
        flush=True,
    )

    res_by_sid: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_or_load_job, j, resume=args.resume): j for j in jobs}
        done_n = 0
        for fut in as_completed(futs):
            j = futs[fut]
            res = fut.result()
            res_by_sid[j["state_id"]] = res
            done_n += 1
            if done_n % 25 == 0 or done_n == len(jobs):
                print(
                    f"[M04b] Completed {done_n}/{len(jobs)} ({(time.monotonic() - started)/60.0:.1f} min)",
                    flush=True,
                )

    rec_feats = extract_receptor_features(args.receptor_pdb)
    rec_heavy = load_pdbqt_heavy_coords(args.receptor)
    knt_vars = build_crystal_knt_variants(args.reference_sdf)
    knt_phys_res = detect_interactions(rec_feats, knt_vars["KNT_physiological_deprot"])
    knt_bits = knt_phys_res["bits"]
    knt_polar_bits = knt_phys_res["polar_bits"]
    knt_ref = Chem.SDMolSupplier(str(args.reference_sdf), removeHs=True)[0]

    scored_rows: list[dict[str, Any]] = []
    pra_control_rmsd: float | None = None

    for row in all_entries:
        sid = row["state_id"]
        res = res_by_sid[sid]
        top1_mol = res["pose_mols"][0]
        top1_score = float(res["scores"][0]["affinity_kcal_mol"])
        start_mol = Chem.MolFromMolFile(str(ROOT / row["sdf"]), removeHs=False, sanitize=True)

        qc = audit_pose_chemistry_and_internal_geometry(
            top1_mol,
            start_mol,
            rec_heavy,
            HISTORICAL_CENTER,
            HISTORICAL_SIZE,
        )
        ires = detect_interactions(rec_feats, top1_mol)
        tan_all = round(compute_bitset_tanimoto(ires["bits"], knt_bits), 4)
        tan_polar = round(compute_bitset_tanimoto(ires["polar_bits"], knt_polar_bits), 4)
        anchor_ov = len(ires["polar_bits"] & knt_polar_bits)

        if row["role"] == "reference_control":
            rmsd_info = compute_receptor_frame_rmsd(top1_mol, knt_ref, allow_protonation_mismatch=True)
            pra_control_rmsd = float(rmsd_info["rmsd_heavy_symmetry_angstrom"])

        scored_rows.append(
            {
                "state_id": sid,
                "compound_id": row["compound_id"],
                "pref_name": row["pref_name"],
                "role": row["role"],
                "label": int(row["label"]),
                "pic50_value": row["pic50_value"],
                "formal_charge": int(row["formal_charge"]),
                "mw": float(row["mw"]),
                "clogp": float(row["clogp"]),
                "hbd": int(row["hbd"]),
                "hba": int(row["hba"]),
                "rot_bonds": int(row["rot_bonds"]),
                "heavy_atoms": int(row["heavy_atoms"]),
                "max_morgan_to_actives": float(row["max_morgan_to_actives"]),
                "matched_active_id": row.get("matched_active_id", ""),
                "vina_score_kcal_mol": top1_score,
                "tanimoto_all_vs_knt": tan_all,
                "tanimoto_polar_vs_knt": tan_polar,
                "knt_polar_anchor_overlap_count": anchor_ov,
                "pose_qc_pass": qc["pose_qc_pass"],
                "elapsed_seconds": round(float(res["metadata"].get("elapsed_seconds", 0.0)), 3),
            }
        )

    if pra_control_rmsd is None or pra_control_rmsd > 2.0:
        raise AssertionError(f"PRA_deprot crystal RMSD failed <= 2.0 A under benchmark settings: {pra_control_rmsd}")

    actives = [r for r in scored_rows if r["role"] == "active_diverse"]
    decoys = [r for r in scored_rows if r["role"] == "matched_decoy"]
    inactives = [r for r in scored_rows if r["role"] == "confirmed_inactive"]
    pra_ctrl = next(r for r in scored_rows if r["role"] == "reference_control")

    # Panel A: Scaffold-diverse actives vs matched PubChem decoys
    panel_a_rows = actives + decoys
    y_a = [r["label"] for r in panel_a_rows]
    s_a_vina = [r["vina_score_kcal_mol"] for r in panel_a_rows]
    s_a_tan = [r["tanimoto_all_vs_knt"] for r in panel_a_rows]

    # Panel B: Scaffold-diverse actives vs confirmed experimental inactives
    panel_b_rows = actives + inactives
    y_b = [r["label"] for r in panel_b_rows]
    s_b_vina = [r["vina_score_kcal_mol"] for r in panel_b_rows]
    s_b_tan = [r["tanimoto_all_vs_knt"] for r in panel_b_rows]

    metrics = {
        "actives_vs_matched_decoys_vina": evaluate_enrichment_suite(y_a, s_a_vina, lower_is_better=True),
        "actives_vs_matched_decoys_knt_tanimoto": evaluate_enrichment_suite(y_a, s_a_tan, lower_is_better=False),
        "actives_vs_confirmed_inactives_vina": evaluate_enrichment_suite(y_b, s_b_vina, lower_is_better=True),
        "actives_vs_confirmed_inactives_knt_tanimoto": evaluate_enrichment_suite(y_b, s_b_tan, lower_is_better=False),
    }

    ebc_vina = float(prio_by_code["EBC"]["median_top1_score_kcal_mol"])
    pra_screen_vina = float(prio_by_code["PRA"]["median_top1_score_kcal_mol"])
    act_scores = np.array([r["vina_score_kcal_mol"] for r in actives])
    dec_scores = np.array([r["vina_score_kcal_mol"] for r in decoys])

    scored_rows.sort(key=lambda r: (r["vina_score_kcal_mol"], r["state_id"]))
    with args.out_csv.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scored_rows)

    wall_min = round((time.monotonic() - started) / 60.0, 2)
    payload = {
        "generated_at_utc": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "milestone": "M04b",
        "status": "completed_enrichment_benchmark",
        "target_accession": "Q9Y271",
        "receptor_uniprot_match": "CLTR1_HUMAN (PDB: 6RZ4)",
        "docking_settings": {
            "receptor_pdbqt": str(args.receptor.relative_to(ROOT)),
            "receptor_pdbqt_sha256": rec_sha,
            "exhaustiveness": args.exhaustiveness,
            "num_modes": args.num_modes,
            "energy_range_kcal_mol": args.energy_range,
            "seed": args.seed,
            "center_angstrom": list(HISTORICAL_CENTER),
            "size_angstrom": list(HISTORICAL_SIZE),
            "wall_clock_minutes": wall_min,
        },
        "pra_crystal_control": {
            "state_id": pra_ctrl["state_id"],
            "vina_score_kcal_mol": pra_ctrl["vina_score_kcal_mol"],
            "crystal_knt_rmsd_angstrom": round(pra_control_rmsd, 4),
            "tanimoto_all_vs_knt": pra_ctrl["tanimoto_all_vs_knt"],
        },
        "cohort_summary": {
            "active_diverse_count": len(actives),
            "matched_decoy_count": len(decoys),
            "confirmed_inactive_count": len(inactives),
            "all_top1_pose_qc_pass_count": sum(1 for r in scored_rows if r["pose_qc_pass"]),
            "total_ligands_docked": len(scored_rows),
        },
        "enrichment_metrics": metrics,
        "screening_context": {
            "ebc_neutral_dry_vina_kcal_mol": ebc_vina,
            "ebc_percentile_vs_q9y271_actives": round(float(np.mean(act_scores >= ebc_vina) * 100.0), 1),
            "ebc_percentile_vs_matched_decoys": round(float(np.mean(dec_scores >= ebc_vina) * 100.0), 1),
            "pra_deprot_dry_vina_kcal_mol": pra_screen_vina,
            "pra_percentile_vs_matched_decoys": round(float(np.mean(dec_scores >= pra_screen_vina) * 100.0), 1),
        },
        "output_files": {
            "csv": str(args.out_csv.relative_to(ROOT)),
            "csv_sha256": sha256_file(args.out_csv),
        },
    }
    with args.out_json.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(
        f"[M04b] Complete in {wall_min} min | Decoys ROC-AUC={metrics['actives_vs_matched_decoys_vina']['roc_auc']} "
        f"(BEDROC20={metrics['actives_vs_matched_decoys_vina']['bedroc_alpha20']}) | "
        f"Inactives ROC-AUC={metrics['actives_vs_confirmed_inactives_vina']['roc_auc']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
