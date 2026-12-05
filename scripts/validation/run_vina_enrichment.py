"""Run strictly human CysLT1R (Q9Y271 / 6RZ4) enrichment benchmark with matched-protocol library controls and 2D null baselines."""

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
FOCAL_THESIS_CODES = ("EBC", "GLC", "VTE", "STI", "SQU", "RHA", "TNP", "EPI", "DPR", "LRG", "DBA")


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


def _run_or_reuse_job(job: dict[str, Any], *, v1_dir: Path, resume: bool, overwrite: bool = False) -> dict[str, Any]:
    job_dir: Path = job["job_dir"]
    cfg: DockingConfig = job["cfg"]

    if resume and job_dir.exists():
        if _is_valid_completed_job(job_dir, cfg, receptor_sha=job["receptor_sha"], ligand_sha=job["ligand_sha"]):
            meta = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
            pose_mols = [m for m in Chem.SDMolSupplier(str(job_dir / "poses.sdf"), removeHs=False) if m is not None]
            return {"metadata": meta, "pose_mols": pose_mols, "scores": meta["scores"], "reused_v1": False}
        if overwrite:
            shutil.rmtree(job_dir)
        else:
            raise RuntimeError(f"Incomplete/mismatched job directory under --resume: {job_dir}")

    # Safe bit-identical reuse from archived v1 if receptor SHA, ligand SHA, and all 11 docking parameters match exactly
    v1_job_dir = v1_dir / job["state_id"]
    if v1_job_dir.is_dir() and _is_valid_completed_job(
        v1_job_dir,
        cfg,
        receptor_sha=job["receptor_sha"],
        ligand_sha=job["ligand_sha"],
    ):
        shutil.copytree(v1_job_dir, job_dir)
        meta = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
        pose_mols = [m for m in Chem.SDMolSupplier(str(job_dir / "poses.sdf"), removeHs=False) if m is not None]
        return {"metadata": meta, "pose_mols": pose_mols, "scores": meta["scores"], "reused_v1": True}

    res = run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=job["state_id"])
    return {**res, "reused_v1": False}


def _evaluate_panel(rows: list[dict[str, Any]]) -> dict[str, Any]:
    y = [r["label"] for r in rows]
    return {
        "vina_score": evaluate_enrichment_suite(y, [r["vina_score_kcal_mol"] for r in rows], lower_is_better=True),
        "knt_tanimoto": evaluate_enrichment_suite(y, [r["tanimoto_all_vs_knt"] for r in rows], lower_is_better=False),
        "vina_ligand_efficiency": evaluate_enrichment_suite(y, [r["ligand_efficiency_kcal_mol_per_ha"] for r in rows], lower_is_better=False),
        "null_baseline_mw": evaluate_enrichment_suite(y, [r["mw"] for r in rows], lower_is_better=False),
        "null_baseline_heavy_atoms": evaluate_enrichment_suite(y, [r["heavy_atoms"] for r in rows], lower_is_better=False),
        "null_baseline_clogp": evaluate_enrichment_suite(y, [r["clogp"] for r in rows], lower_is_better=False),
        "null_baseline_rot_bonds": evaluate_enrichment_suite(y, [r["rot_bonds"] for r in rows], lower_is_better=False),
    }


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vina", type=Path, default=ROOT / "tools" / "vina" / "1.2.7" / "vina")
    parser.add_argument("--receptor", type=Path, default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt")
    parser.add_argument("--receptor-pdb", type=Path, default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb")
    parser.add_argument("--lib-csv", type=Path, default=ROOT / "records" / "validation" / "enrichment_q9y271_library.csv")
    parser.add_argument("--states-csv", type=Path, default=ROOT / "records" / "screening" / "ligand_states_111.csv")
    parser.add_argument("--reference-sdf", type=Path, default=ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf")
    parser.add_argument("--prio-csv", type=Path, default=ROOT / "records" / "screening" / "descriptors_87.csv")
    parser.add_argument("--v1-dir", type=Path, default=ROOT / "outputs" / "archive" / "docking" / "enrichment_6rz4_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "docking" / "enrichment_q9y271_vina")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "records" / "validation" / "enrichment_q9y271_vina.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "records" / "validation" / "enrichment_q9y271_vina.json")
    parser.add_argument("--exhaustiveness", type=int, default=16)
    parser.add_argument("--num-modes", type=int, default=10)
    parser.add_argument("--energy-range", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.overwrite and (args.out_csv.exists() or args.out_json.exists()):
        raise FileExistsError("Q9Y271 Vina enrichment outputs already exist; refusing overwrite.")
    if not args.resume and not args.overwrite and args.output_dir.exists():
        raise FileExistsError(f"Output directory exists (pass --resume or fresh path): {args.output_dir}")

    with args.lib_csv.open("r", encoding="utf-8", newline="") as handle:
        bench_rows = list(csv.DictReader(handle))
    with args.states_csv.open("r", encoding="utf-8", newline="") as handle:
        refined_states = {
            r["parent_code"]: r
            for r in csv.DictReader(handle)
            if r["in_refined_ph7_4_branch"] == "True"
        }
    with args.prio_csv.open("r", encoding="utf-8", newline="") as handle:
        prio_by_code = {r["code"]: r for r in csv.DictReader(handle)}

    rec_sha = sha256_file(args.receptor)

    # 1. PRA crystal control under exact benchmark protocol
    pra_st = refined_states["PRA"]
    control_entries: list[dict[str, Any]] = [
        {
            "state_id": "reference_control__PRA_deprot",
            "compound_id": "CID_4887",
            "pref_name": "PRANLUKAST (crystal control)",
            "role": "reference_control",
            "label": "1",
            "pic50_value": "9.097",
            "qualifying_aid": "497575",
            "qualifying_activity_name": "IC50",
            "qualifying_assay_name": "Antagonist activity at CysLT1 receptor in human dU937 cells",
            "formal_charge": pra_st["formal_charge"],
            "mw": prio_by_code["PRA"]["mw_rdkit_da"],
            "clogp": prio_by_code["PRA"]["clogp"],
            "hbd": prio_by_code["PRA"]["hbd"],
            "hba": prio_by_code["PRA"]["hba"],
            "rot_bonds": prio_by_code["PRA"]["rotatable_bonds"],
            "heavy_atoms": pra_st["heavy_atoms"],
            "max_morgan_to_actives": "1.0",
            "matched_active_id": "",
            "sdf": pra_st["sdf"],
            "pdbqt": pra_st["pdbqt"],
        }
    ]

    # 2. Matched-protocol thesis comparators (EBC + focal candidates docked under exact exhaustiveness=16, seed=101)
    for code in FOCAL_THESIS_CODES:
        st = refined_states[code]
        pr = prio_by_code[code]
        control_entries.append(
            {
                "state_id": f"thesis_comparator__{st['state_id']}",
                "compound_id": f"THESIS_{code}",
                "pref_name": f"{code} ({pr['source_name']})",
                "role": "thesis_comparator",
                "label": "-1",
                "pic50_value": "",
                "qualifying_aid": "",
                "qualifying_activity_name": "",
                "qualifying_assay_name": "Matched-protocol library comparator",
                "formal_charge": st["formal_charge"],
                "mw": pr["mw_rdkit_da"],
                "clogp": pr["clogp"],
                "hbd": pr["hbd"],
                "hba": pr["hba"],
                "rot_bonds": pr["rotatable_bonds"],
                "heavy_atoms": st["heavy_atoms"],
                "max_morgan_to_actives": pr["morgan_tanimoto_to_pra"],
                "matched_active_id": "",
                "sdf": st["sdf"],
                "pdbqt": st["pdbqt"],
            }
        )

    all_entries = control_entries + bench_rows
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
        f"[Q9Y271 Vina] Launching {len(jobs)} jobs (exhaustiveness={args.exhaustiveness}, seed={args.seed}, "
        f"workers={args.workers}, cpu={args.cpu})",
        flush=True,
    )

    res_by_sid: dict[str, dict[str, Any]] = {}
    reused_count = 0
    fresh_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_run_or_reuse_job, j, v1_dir=args.v1_dir, resume=args.resume, overwrite=args.overwrite): j
            for j in jobs
        }
        done_n = 0
        for fut in as_completed(futs):
            j = futs[fut]
            res = fut.result()
            res_by_sid[j["state_id"]] = res
            if res["reused_v1"]:
                reused_count += 1
            else:
                fresh_count += 1
            done_n += 1
            if done_n % 25 == 0 or done_n == len(jobs):
                print(
                    f"[Q9Y271 Vina] Completed {done_n}/{len(jobs)} (reused={reused_count}, fresh={fresh_count}, "
                    f"{(time.monotonic() - started)/60.0:.1f} min)",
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
        ha = int(row["heavy_atoms"])
        le = round(-top1_score / float(ha), 4)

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
                "qualifying_aid": row.get("qualifying_aid", ""),
                "qualifying_activity_name": row.get("qualifying_activity_name", ""),
                "qualifying_assay_name": row.get("qualifying_assay_name", ""),
                "formal_charge": int(row["formal_charge"]),
                "mw": float(row["mw"]),
                "clogp": float(row["clogp"]),
                "hbd": int(row["hbd"]),
                "hba": int(row["hba"]),
                "rot_bonds": int(row["rot_bonds"]),
                "heavy_atoms": ha,
                "max_morgan_to_actives": float(row["max_morgan_to_actives"]),
                "matched_active_id": row.get("matched_active_id", ""),
                "vina_score_kcal_mol": top1_score,
                "ligand_efficiency_kcal_mol_per_ha": le,
                "tanimoto_all_vs_knt": tan_all,
                "tanimoto_polar_vs_knt": tan_polar,
                "knt_polar_anchor_overlap_count": anchor_ov,
                "pose_qc_pass": qc["pose_qc_pass"],
                "reused_verified_from_v1": res["reused_v1"],
                "elapsed_seconds": round(float(res["metadata"].get("elapsed_seconds", 0.0)), 3),
            }
        )

    if pra_control_rmsd is None or pra_control_rmsd > 2.0:
        raise AssertionError(f"PRA_deprot crystal RMSD failed <= 2.0 A under benchmark v2 settings: {pra_control_rmsd}")

    actives = [r for r in scored_rows if r["role"] == "active_diverse"]
    decoys = [r for r in scored_rows if r["role"] == "matched_decoy"]
    inactives = [r for r in scored_rows if r["role"] == "confirmed_inactive"]
    neutral_decoys = [r for r in scored_rows if r["role"] == "neutral_ebc_matched_decoy"]
    thesis_comps = [r for r in scored_rows if r["role"] in ("reference_control", "thesis_comparator")]
    pra_ctrl = next(r for r in scored_rows if r["role"] == "reference_control")

    panel_decoys = _evaluate_panel(actives + decoys)
    panel_inactives = _evaluate_panel(actives + inactives)

    act_scores = np.array([r["vina_score_kcal_mol"] for r in actives])
    act_les = np.array([r["ligand_efficiency_kcal_mol_per_ha"] for r in actives])
    dec_scores = np.array([r["vina_score_kcal_mol"] for r in decoys])
    ina_scores = np.array([r["vina_score_kcal_mol"] for r in inactives])
    neut_scores = np.array([r["vina_score_kcal_mol"] for r in neutral_decoys])
    neut_les = np.array([r["ligand_efficiency_kcal_mol_per_ha"] for r in neutral_decoys])

    matched_comp_summary: dict[str, Any] = {}
    for tc in thesis_comps:
        code = "PRA" if tc["role"] == "reference_control" else tc["compound_id"].replace("THESIS_", "")
        sc = float(tc["vina_score_kcal_mol"])
        le = float(tc["ligand_efficiency_kcal_mol_per_ha"])
        matched_comp_summary[code] = {
            "state_id": tc["state_id"],
            "formal_charge": tc["formal_charge"],
            "heavy_atoms": tc["heavy_atoms"],
            "matched_vina_score_kcal_mol": sc,
            "matched_le_kcal_mol_per_ha": le,
            "tanimoto_all_vs_knt": tc["tanimoto_all_vs_knt"],
            "knt_polar_anchor_overlap_count": tc["knt_polar_anchor_overlap_count"],
            "pose_qc_pass": tc["pose_qc_pass"],
            "pct_beating_human_actives_vina": round(float(np.mean(act_scores >= sc) * 100.0), 1),
            "pct_beating_human_actives_le": round(float(np.mean(act_les <= le) * 100.0), 1),
            "pct_beating_matched_monoacid_decoys_vina": round(float(np.mean(dec_scores >= sc) * 100.0), 1),
            "pct_beating_confirmed_human_inactives_vina": round(float(np.mean(ina_scores >= sc) * 100.0), 1),
            "pct_beating_neutral_ebc_decoys_vina": round(float(np.mean(neut_scores >= sc) * 100.0), 1),
            "pct_beating_neutral_ebc_decoys_le": round(float(np.mean(neut_les <= le) * 100.0), 1),
        }

    scored_rows.sort(key=lambda r: (r["vina_score_kcal_mol"], r["state_id"]))
    mode = "w" if args.overwrite else "x"
    with args.out_csv.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scored_rows)

    wall_min = round((time.monotonic() - started) / 60.0, 2)
    payload = {
        "generated_at_utc": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "enrichment_q9y271_vina",
        "status": "completed_strict_human_cyslt1r_enrichment_benchmark_v2",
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
            "reused_verified_from_v1_count": reused_count,
            "freshly_docked_count": fresh_count,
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
            "neutral_ebc_matched_decoy_count": len(neutral_decoys),
            "thesis_comparator_count": len(FOCAL_THESIS_CODES),
            "all_top1_pose_qc_pass_count": sum(1 for r in scored_rows if r["pose_qc_pass"]),
            "total_ligands_docked": len(scored_rows),
            "neutral_ebc_decoys_median_vina_kcal_mol": round(float(np.median(neut_scores)), 4),
            "neutral_ebc_decoys_median_le": round(float(np.median(neut_les)), 4),
        },
        "enrichment_metrics": {
            "actives_vs_matched_decoys": panel_decoys,
            "actives_vs_confirmed_inactives": panel_inactives,
        },
        "matched_protocol_thesis_comparators": matched_comp_summary,
        "output_files": {
            "csv": str(args.out_csv.relative_to(ROOT)),
            "csv_sha256": sha256_file(args.out_csv),
        },
    }
    with args.out_json.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(
        f"[Q9Y271 Vina] Complete in {wall_min} min (reused={reused_count}, fresh={fresh_count}) | "
        f"Decoys Vina AUC={panel_decoys['vina_score']['roc_auc']} (MW null={panel_decoys['null_baseline_mw']['roc_auc']}, "
        f"BEDROC20={panel_decoys['vina_score']['bedroc_alpha20']}) | "
        f"Inactives Vina AUC={panel_inactives['vina_score']['roc_auc']} (MW null={panel_inactives['null_baseline_mw']['roc_auc']}) | "
        f"EBC matched={matched_comp_summary['EBC']['matched_vina_score_kcal_mol']} "
        f"(vs actives={matched_comp_summary['EBC']['pct_beating_human_actives_vina']}%, "
        f"vs neutral decoys={matched_comp_summary['EBC']['pct_beating_neutral_ebc_decoys_vina']}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
