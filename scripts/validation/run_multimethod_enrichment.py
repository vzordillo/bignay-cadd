"""Run strictly human CysLT1R (Q9Y271 / 6RZ4) enrichment benchmark for RxDock or AutoDock4."""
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
from bignay_cadd.rxdock import RxDockConfig, run_rxdock_job
from bignay_cadd.validation import compute_receptor_frame_rmsd, load_pdbqt_heavy_coords


HISTORICAL_CENTER = (40.092, 28.287, 57.099)
HISTORICAL_SIZE = (30.0, 30.0, 30.0)
FOCAL_THESIS_CODES = ("EBC", "GLC", "VTE", "STI", "SQU", "RHA", "TNP", "EPI", "DPR", "LRG", "DBA")


def _build_manifest(lib_csv: Path, states_csv: Path, prio_csv: Path) -> list[dict[str, Any]]:
    with lib_csv.open("r", encoding="utf-8", newline="") as handle:
        bench_rows = list(csv.DictReader(handle))
    with states_csv.open("r", encoding="utf-8", newline="") as handle:
        refined_states = {
            r["parent_code"]: r
            for r in csv.DictReader(handle)
            if r["in_refined_ph7_4_branch"] == "True"
        }
    with prio_csv.open("r", encoding="utf-8", newline="") as handle:
        prio_by_code = {r["code"]: r for r in csv.DictReader(handle)}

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
    return control_entries + bench_rows


def _run_or_resume_ad4(job: dict[str, Any], *, resume: bool, overwrite: bool = False) -> dict[str, Any]:
    job_dir: Path = job["job_dir"]
    cfg: DockingConfig = job["cfg"]
    if resume and job_dir.exists():
        meta_path = job_dir / "metadata.json"
        sdf_path = job_dir / "poses.sdf"
        if meta_path.is_file() and sdf_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("status") == "completed"
                and meta.get("inputs_sha256", {}).get("ligand") == job["ligand_sha"]
                and meta.get("inputs_sha256", {}).get("maps_fld") == job["maps_fld_sha"]
                and meta.get("config", {}).get("scoring") == "ad4"
                and meta.get("config", {}).get("exhaustiveness") == cfg.exhaustiveness
                and meta.get("config", {}).get("seed") == cfg.seed
            ):
                pose_mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
                return {"metadata": meta, "pose_mols": pose_mols, "scores": meta["scores"], "resumed": True}
        if overwrite:
            shutil.rmtree(job_dir)
        else:
            raise RuntimeError(f"Incomplete or mismatched AD4 job directory under --resume: {job_dir}")
    res = run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=job["state_id"])
    return {**res, "resumed": False}


def _run_or_resume_rxdock(job: dict[str, Any], *, resume: bool, overwrite: bool = False) -> dict[str, Any]:
    job_dir: Path = job["job_dir"]
    cfg: RxDockConfig = job["cfg"]
    if resume and job_dir.exists():
        meta_path = job_dir / "metadata.json"
        sdf_path = job_dir / "poses.sdf"
        if meta_path.is_file() and sdf_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("status") == "completed"
                and meta.get("inputs_sha256", {}).get("ligand_sdf") == job["ligand_sha"]
                and meta.get("inputs_sha256", {}).get("cavity_as") == job["cavity_as_sha"]
                and meta.get("config", {}).get("n_runs") == cfg.n_runs
                and meta.get("config", {}).get("seed") == cfg.seed
                and meta.get("config", {}).get("rank_by") == cfg.rank_by
            ):
                pose_mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
                return {"metadata": meta, "pose_mols": pose_mols, "scores": meta["scores"], "resumed": True}
        if overwrite:
            shutil.rmtree(job_dir)
        else:
            raise RuntimeError(f"Incomplete or mismatched RxDock job directory under --resume: {job_dir}")
    res = run_rxdock_job(cfg, job_dir, repo_root=ROOT, job_name=job["state_id"], keep_top_n_poses=10)
    return {**res, "resumed": False}


def _evaluate_panel(rows: list[dict[str, Any]], engine: str) -> dict[str, Any]:
    y = [r["label"] for r in rows]
    out: dict[str, Any] = {
        "primary_score": evaluate_enrichment_suite(y, [r["primary_score"] for r in rows], lower_is_better=True),
        "primary_ligand_efficiency": evaluate_enrichment_suite(
            y, [r["ligand_efficiency"] for r in rows], lower_is_better=False
        ),
        "knt_tanimoto": evaluate_enrichment_suite(y, [r["tanimoto_all_vs_knt"] for r in rows], lower_is_better=False),
        "null_baseline_mw": evaluate_enrichment_suite(y, [r["mw"] for r in rows], lower_is_better=False),
        "null_baseline_heavy_atoms": evaluate_enrichment_suite(y, [r["heavy_atoms"] for r in rows], lower_is_better=False),
        "null_baseline_clogp": evaluate_enrichment_suite(y, [r["clogp"] for r in rows], lower_is_better=False),
        "null_baseline_rot_bonds": evaluate_enrichment_suite(y, [r["rot_bonds"] for r in rows], lower_is_better=False),
    }
    if engine == "rxdock":
        out["rxdock_score_inter_of_top_score"] = evaluate_enrichment_suite(
            y, [r["secondary_score"] for r in rows], lower_is_better=True
        )
        out["rxdock_score_inter_le"] = evaluate_enrichment_suite(
            y, [round(-r["secondary_score"] / float(r["heavy_atoms"]), 4) for r in rows], lower_is_better=False
        )
    return out


def _percentile_better(score: float, reference_scores: list[float]) -> float:
    if not reference_scores:
        return float("nan")
    return round(100.0 * sum(1 for v in reference_scores if score < v) / len(reference_scores), 2)


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("ad4", "rxdock"), required=True)
    parser.add_argument("--exhaustiveness", type=int, default=8, help="AD4 Vina exhaustiveness (default 8)")
    parser.add_argument("--num-modes", type=int, default=10, help="AD4 num_modes (default 10)")
    parser.add_argument("--cpu", type=int, default=2, help="AD4 cpu per worker (default 2)")
    parser.add_argument("--n-runs", type=int, default=35, help="RxDock runs per ligand (default 35)")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    engine = args.engine
    workers = args.workers if args.workers is not None else 2

    vina_bin = ROOT / "tools" / "vina" / "1.2.7" / "vina"
    rbdock_bin = ROOT / "tools" / "rxdock-env" / "bin" / "rbdock"
    rec_pdbqt = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt"
    rec_pdb = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
    ad4_maps = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "ad4_maps_dry" / "receptor_6rz4_dry"
    rxdock_prm = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "rxdock_cavity_dry.prm"
    ref_sdf = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"

    lib_csv = ROOT / "records" / "validation" / "enrichment_q9y271_library.csv"
    states_csv = ROOT / "records" / "screening" / "ligand_states_111.csv"
    prio_csv = ROOT / "records" / "screening" / "descriptors_87.csv"

    output_dir = ROOT / "outputs" / "docking" / f"enrichment_q9y271_{engine}"
    out_csv = ROOT / "records" / "validation" / f"enrichment_q9y271_{engine}.csv"
    out_json = ROOT / "records" / "validation" / f"enrichment_q9y271_{engine}.json"

    if not args.overwrite and (out_csv.exists() or out_json.exists()):
        raise FileExistsError(f"Refusing to overwrite existing Q9Y271 enrichment outputs: {out_csv} / {out_json}")
    if not args.resume and not args.overwrite and output_dir.exists():
        raise FileExistsError(f"Output directory exists (pass --resume or fresh path): {output_dir}")

    all_entries = _build_manifest(lib_csv, states_csv, prio_csv)
    jobs: list[dict[str, Any]] = []
    if engine == "ad4":
        maps_fld_sha = sha256_file(ad4_maps.parent / f"{ad4_maps.name}.maps.fld")
        for row in all_entries:
            sid = row["state_id"]
            lig_path = ROOT / row["pdbqt"]
            job_dir = output_dir / sid
            cfg = DockingConfig(
                executable=vina_bin,
                receptor=rec_pdbqt,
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
                energy_range=3.0,
                cpu=args.cpu,
                scoring="ad4",
                maps=ad4_maps,
            )
            jobs.append(
                {
                    "row": row,
                    "state_id": sid,
                    "rot_bonds": int(row["rot_bonds"]),
                    "heavy_atoms": int(row["heavy_atoms"]),
                    "job_dir": job_dir,
                    "cfg": cfg,
                    "ligand_sha": sha256_file(lig_path),
                    "maps_fld_sha": maps_fld_sha,
                }
            )
    else:
        cavity_as_sha = sha256_file(rxdock_prm.with_suffix(".as"))
        for row in all_entries:
            sid = row["state_id"]
            lig_path = ROOT / row["sdf"]
            job_dir = output_dir / sid
            cfg = RxDockConfig(
                executable=rbdock_bin,
                receptor_prm=rxdock_prm,
                ligand_sdf=lig_path,
                protocol="dock.prm",
                n_runs=args.n_runs,
                seed=args.seed,
                rank_by="SCORE",
            )
            jobs.append(
                {
                    "row": row,
                    "state_id": sid,
                    "rot_bonds": int(row["rot_bonds"]),
                    "heavy_atoms": int(row["heavy_atoms"]),
                    "job_dir": job_dir,
                    "cfg": cfg,
                    "ligand_sha": sha256_file(lig_path),
                    "cavity_as_sha": cavity_as_sha,
                }
            )

    # Longest-job-first scheduling avoids tail stragglers
    jobs.sort(key=lambda j: (-j["rot_bonds"], -j["heavy_atoms"], j["state_id"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    proto_desc = (
        f"AD4 (exhaustiveness={args.exhaustiveness}, num_modes={args.num_modes}, cpu={args.cpu}, seed={args.seed})"
        if engine == "ad4"
        else f"RxDock (dock.prm, n_runs={args.n_runs}, rank_by=SCORE, seed={args.seed})"
    )
    print(f"[Q9Y271 enrichment | {engine.upper()}] Launching {len(jobs)} jobs: {proto_desc}, workers={workers}", flush=True)

    runner = _run_or_resume_ad4 if engine == "ad4" else _run_or_resume_rxdock
    res_by_sid: dict[str, dict[str, Any]] = {}
    resumed_n = 0
    fresh_n = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(runner, j, resume=args.resume, overwrite=args.overwrite): j for j in jobs}
        done_n = 0
        for fut in as_completed(futs):
            j = futs[fut]
            res = fut.result()
            res_by_sid[j["state_id"]] = res
            if res["resumed"]:
                resumed_n += 1
            else:
                fresh_n += 1
            done_n += 1
            if done_n % 20 == 0 or done_n == len(jobs):
                elapsed_min = (time.monotonic() - started) / 60.0
                print(
                    f"[Q9Y271 enrichment | {engine.upper()}] Completed {done_n}/{len(jobs)} "
                    f"(fresh={fresh_n}, resumed={resumed_n}, {elapsed_min:.1f} min)",
                    flush=True,
                )

    rec_feats = extract_receptor_features(rec_pdb)
    rec_heavy = load_pdbqt_heavy_coords(rec_pdbqt)
    knt_vars = build_crystal_knt_variants(ref_sdf)
    knt_phys_res = detect_interactions(rec_feats, knt_vars["KNT_physiological_deprot"])
    knt_bits = knt_phys_res["bits"]
    knt_polar_bits = knt_phys_res["polar_bits"]
    knt_ref = Chem.SDMolSupplier(str(ref_sdf), removeHs=True)[0]

    scored_rows: list[dict[str, Any]] = []
    pra_control_rmsd: float | None = None
    for row in all_entries:
        sid = row["state_id"]
        res = res_by_sid[sid]
        top1_mol = res["pose_mols"][0]
        if engine == "ad4":
            primary_score = float(res["scores"][0]["affinity_kcal_mol"])
            secondary_score = primary_score
        else:
            primary_score = float(res["scores"][0]["score_total"])
            secondary_score = float(res["scores"][0]["score_inter"])

        start_mol = Chem.MolFromMolFile(str(ROOT / row["sdf"]), removeHs=False, sanitize=True)
        qc = audit_pose_chemistry_and_internal_geometry(
            top1_mol, start_mol, rec_heavy, HISTORICAL_CENTER, HISTORICAL_SIZE
        )
        ires = detect_interactions(rec_feats, top1_mol)
        tan_all = round(compute_bitset_tanimoto(ires["bits"], knt_bits), 4)
        tan_polar = round(compute_bitset_tanimoto(ires["polar_bits"], knt_polar_bits), 4)
        anchor_ov = len(ires["polar_bits"] & knt_polar_bits)
        ha = int(row["heavy_atoms"])
        le = round(-primary_score / float(ha), 4)

        if row["role"] == "reference_control":
            pra_control_rmsd = round(
                float(compute_receptor_frame_rmsd(top1_mol, knt_ref, allow_protonation_mismatch=True)["rmsd_heavy_symmetry_angstrom"]),
                4,
            )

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
                "matched_active_id": row["matched_active_id"],
                "primary_score": round(primary_score, 4),
                "secondary_score": round(secondary_score, 4),
                "ligand_efficiency": le,
                "tanimoto_all_vs_knt": tan_all,
                "tanimoto_polar_vs_knt": tan_polar,
                "anchor_overlap_vs_knt": anchor_ov,
                "pose_qc_pass": bool(qc["pose_qc_pass"]),
                "elapsed_seconds": float(res["metadata"]["elapsed_seconds"]),
            }
        )

    # Write CSV
    fieldnames = list(scored_rows[0].keys())
    mode = "w" if args.overwrite else "x"
    with out_csv.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored_rows)

    actives = [r for r in scored_rows if r["role"] == "active_diverse"]
    decoys = [r for r in scored_rows if r["role"] == "matched_decoy"]
    inactives = [r for r in scored_rows if r["role"] == "confirmed_inactive"]
    ebc_neutral_decoys = [r for r in scored_rows if r["role"] == "neutral_ebc_matched_decoy"]
    comparators = [r for r in scored_rows if r["role"] in {"reference_control", "thesis_comparator"}]

    panel_decoys = _evaluate_panel(actives + decoys, engine)
    panel_inactives = _evaluate_panel(actives + inactives, engine)

    active_scores = [r["primary_score"] for r in actives]
    decoy_scores = [r["primary_score"] for r in decoys]
    inactive_scores = [r["primary_score"] for r in inactives]
    ebc_decoy_scores = [r["primary_score"] for r in ebc_neutral_decoys]

    comp_summary: list[dict[str, Any]] = []
    for c in comparators:
        entry = {
            "state_id": c["state_id"],
            "compound_id": c["compound_id"],
            "pref_name": c["pref_name"],
            "formal_charge": c["formal_charge"],
            "primary_score": c["primary_score"],
            "secondary_score": c["secondary_score"],
            "ligand_efficiency": c["ligand_efficiency"],
            "tanimoto_all_vs_knt": c["tanimoto_all_vs_knt"],
            "pose_qc_pass": c["pose_qc_pass"],
            "beats_pct_strict_human_actives": _percentile_better(c["primary_score"], active_scores),
            "beats_pct_matched_anionic_decoys": _percentile_better(c["primary_score"], decoy_scores),
            "beats_pct_confirmed_human_inactives": _percentile_better(c["primary_score"], inactive_scores),
            "beats_pct_neutral_ebc_matched_decoys": _percentile_better(c["primary_score"], ebc_decoy_scores),
        }
        if engine == "rxdock":
            entry["secondary_beats_pct_actives"] = _percentile_better(
                c["secondary_score"], [r["secondary_score"] for r in actives]
            )
            entry["secondary_beats_pct_matched_anionic_decoys"] = _percentile_better(
                c["secondary_score"], [r["secondary_score"] for r in decoys]
            )
            entry["secondary_beats_pct_neutral_ebc_decoys"] = _percentile_better(
                c["secondary_score"], [r["secondary_score"] for r in ebc_neutral_decoys]
            )
        comp_summary.append(entry)

    # Gate decision: must beat 0.50 AND beat MW & cLogP 2D null baselines on Matched -1 Decoys
    best_decoy_auc = panel_decoys["primary_score"]["roc_auc"]
    best_score_key = "primary_score"
    if engine == "rxdock":
        inter_auc = panel_decoys["rxdock_score_inter_of_top_score"]["roc_auc"]
        if inter_auc > best_decoy_auc:
            best_decoy_auc = inter_auc
            best_score_key = "rxdock_score_inter_of_top_score"
    mw_null_auc = panel_decoys["null_baseline_mw"]["roc_auc"]
    clogp_null_auc = panel_decoys["null_baseline_clogp"]["roc_auc"]
    enrichment_gate_passed = bool(
        best_decoy_auc > 0.60 and best_decoy_auc > mw_null_auc and best_decoy_auc > clogp_null_auc
    )

    summary = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": f"enrichment_q9y271_{engine}",
        "engine": engine,
        "protocol": proto_desc,
        "target_uniprot": "Q9Y271",
        "target_name": "Human Cysteinyl leukotriene receptor 1 (CysLT1R, PDB 6RZ4)",
        "total_wall_minutes": round((time.monotonic() - started) / 60.0, 2),
        "n_total_ligands": len(scored_rows),
        "n_basic_qc_pass": sum(1 for r in scored_rows if r["pose_qc_pass"]),
        "pra_crystal_control_rmsd_angstrom": pra_control_rmsd,
        "cohort_counts": {
            "strict_human_actives": len(actives),
            "matched_anionic_decoys": len(decoys),
            "confirmed_human_inactives": len(inactives),
            "neutral_ebc_matched_decoys": len(ebc_neutral_decoys),
            "reference_and_thesis_comparators": len(comparators),
        },
        "cohort_score_medians": {
            "strict_human_actives_primary": round(float(np.median(active_scores)), 4),
            "matched_anionic_decoys_primary": round(float(np.median(decoy_scores)), 4),
            "confirmed_human_inactives_primary": round(float(np.median(inactive_scores)), 4),
            "neutral_ebc_matched_decoys_primary": round(float(np.median(ebc_decoy_scores)), 4),
            **(
                {
                    "strict_human_actives_score_inter": round(float(np.median([r["secondary_score"] for r in actives])), 4),
                    "matched_anionic_decoys_score_inter": round(float(np.median([r["secondary_score"] for r in decoys])), 4),
                    "confirmed_human_inactives_score_inter": round(float(np.median([r["secondary_score"] for r in inactives])), 4),
                    "neutral_ebc_matched_decoys_score_inter": round(float(np.median([r["secondary_score"] for r in ebc_neutral_decoys])), 4),
                }
                if engine == "rxdock"
                else {}
            ),
        },
        "panel_actives_vs_matched_decoys": panel_decoys,
        "panel_actives_vs_human_inactives": panel_inactives,
        "matched_protocol_comparators": comp_summary,
        "enrichment_gate": {
            "best_decoy_panel_metric": best_score_key,
            "best_decoy_panel_roc_auc": round(float(best_decoy_auc), 4),
            "null_mw_roc_auc": round(float(mw_null_auc), 4),
            "null_clogp_roc_auc": round(float(clogp_null_auc), 4),
            "gate_passed": enrichment_gate_passed,
        },
        "outputs": {
            "csv": str(out_csv.relative_to(ROOT)),
            "csv_sha256": sha256_file(out_csv),
            "docking_dir": str(output_dir.relative_to(ROOT)),
        },
    }
    with out_json.open(mode, encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(f"\n=== Q9Y271 ENRICHMENT BENCHMARK ({engine.upper()}) ===", flush=True)
    print(f"  PRA control RMSD   : {pra_control_rmsd} A | basic QC: {summary['n_basic_qc_pass']}/{len(scored_rows)}", flush=True)
    print(
        f"  Matched Decoys     : primary ROC-AUC={panel_decoys['primary_score']['roc_auc']:.4f} "
        f"(CI {panel_decoys['primary_score']['roc_auc_95ci']}), BEDROC20={panel_decoys['primary_score']['bedroc_alpha20']:.4f}",
        flush=True,
    )
    if engine == "rxdock":
        print(
            f"  Matched Decoys INT : SCORE.INTER ROC-AUC={panel_decoys['rxdock_score_inter_of_top_score']['roc_auc']:.4f} "
            f"(CI {panel_decoys['rxdock_score_inter_of_top_score']['roc_auc_95ci']}), "
            f"BEDROC20={panel_decoys['rxdock_score_inter_of_top_score']['bedroc_alpha20']:.4f}",
            flush=True,
        )
    print(
        f"  Human Inactives    : primary ROC-AUC={panel_inactives['primary_score']['roc_auc']:.4f} "
        f"(CI {panel_inactives['primary_score']['roc_auc_95ci']}), BEDROC20={panel_inactives['primary_score']['bedroc_alpha20']:.4f}",
        flush=True,
    )
    print(
        f"  Gate Decision      : PASS={enrichment_gate_passed} (best={best_score_key} AUC={best_decoy_auc:.4f} "
        f"vs MW={mw_null_auc:.4f}, cLogP={clogp_null_auc:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
