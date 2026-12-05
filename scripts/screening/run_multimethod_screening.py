"""Run full-87 refined pH 7.4 orthogonal virtual screening on RxDock or AutoDock4 (multi-seed)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import statistics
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
DEFAULT_SEEDS = (101, 202, 303)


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
            raise RuntimeError(f"Incomplete or mismatched AD4 job under --resume: {job_dir}")
    res = run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=f"{job['state_id']}_ad4_seed_{cfg.seed}")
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
            raise RuntimeError(f"Incomplete or mismatched RxDock job under --resume: {job_dir}")
    res = run_rxdock_job(
        cfg,
        job_dir,
        repo_root=ROOT,
        job_name=f"{job['state_id']}_rxdock_seed_{cfg.seed}",
        keep_top_n_poses=10,
    )
    return {**res, "resumed": False}


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("ad4", "rxdock"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num-modes", type=int, default=10)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--n-runs", type=int, default=35)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    engine = args.engine
    seeds = tuple(args.seeds)
    workers = args.workers if args.workers is not None else 2

    vina_bin = ROOT / "tools" / "vina" / "1.2.7" / "vina"
    rbdock_bin = ROOT / "tools" / "rxdock-env" / "bin" / "rbdock"
    rec_pdbqt = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt"
    rec_pdb = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
    ad4_maps = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "ad4_maps_dry" / "receptor_6rz4_dry"
    rxdock_prm = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "rxdock_cavity_dry.prm"
    ref_sdf = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
    states_csv = ROOT / "records" / "screening" / "ligand_states_111.csv"

    output_dir = ROOT / "outputs" / "docking" / f"screening_87_{engine}_dry"
    out_csv = ROOT / "records" / "screening" / f"screening_87_{engine}_dry.csv"
    out_json = ROOT / "records" / "screening" / f"screening_87_{engine}_dry.json"

    if not args.overwrite and (out_csv.exists() or out_json.exists()):
        raise FileExistsError(f"Refusing to overwrite existing full-87 {engine} records: {out_csv} / {out_json}")
    if not args.resume and not args.overwrite and output_dir.exists():
        raise FileExistsError(f"Output directory exists (pass --resume or fresh path): {output_dir}")

    with states_csv.open("r", encoding="utf-8", newline="") as handle:
        states = [r for r in csv.DictReader(handle) if r["in_refined_ph7_4_branch"] == "True"]
    if len(states) != 87:
        raise ValueError(f"Expected 87 refined pH 7.4 states, got {len(states)}")

    jobs: list[dict[str, Any]] = []
    if engine == "ad4":
        maps_fld_sha = sha256_file(ad4_maps.parent / f"{ad4_maps.name}.maps.fld")
        for st in states:
            sid = st["state_id"]
            lig_path = ROOT / st["pdbqt"]
            lig_sha = sha256_file(lig_path)
            for seed in seeds:
                job_dir = output_dir / sid / f"seed-{seed}"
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
                    seed=seed,
                    exhaustiveness=args.exhaustiveness,
                    num_modes=args.num_modes,
                    energy_range=3.0,
                    cpu=args.cpu,
                    scoring="ad4",
                    maps=ad4_maps,
                )
                jobs.append(
                    {
                        "state": st,
                        "state_id": sid,
                        "seed": seed,
                        "rot_bonds": int(st["rotatable_bonds"]),
                        "heavy_atoms": int(st["heavy_atoms"]),
                        "job_dir": job_dir,
                        "cfg": cfg,
                        "ligand_sha": lig_sha,
                        "maps_fld_sha": maps_fld_sha,
                    }
                )
    else:
        cavity_as_sha = sha256_file(rxdock_prm.with_suffix(".as"))
        for st in states:
            sid = st["state_id"]
            lig_path = ROOT / st["sdf"]
            lig_sha = sha256_file(lig_path)
            for seed in seeds:
                job_dir = output_dir / sid / f"seed-{seed}"
                cfg = RxDockConfig(
                    executable=rbdock_bin,
                    receptor_prm=rxdock_prm,
                    ligand_sdf=lig_path,
                    protocol="dock.prm",
                    n_runs=args.n_runs,
                    seed=seed,
                    rank_by="SCORE",
                )
                jobs.append(
                    {
                        "state": st,
                        "state_id": sid,
                        "seed": seed,
                        "rot_bonds": int(st["rotatable_bonds"]),
                        "heavy_atoms": int(st["heavy_atoms"]),
                        "job_dir": job_dir,
                        "cfg": cfg,
                        "ligand_sha": lig_sha,
                        "cavity_as_sha": cavity_as_sha,
                    }
                )

    jobs.sort(key=lambda j: (-j["rot_bonds"], -j["heavy_atoms"], j["state_id"], j["seed"]))
    for st in states:
        (output_dir / st["state_id"]).mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    proto_desc = (
        f"AD4 (exhaustiveness={args.exhaustiveness}, num_modes={args.num_modes}, cpu={args.cpu}, seeds={list(seeds)})"
        if engine == "ad4"
        else f"RxDock (dock.prm, n_runs={args.n_runs}, rank_by=SCORE, seeds={list(seeds)})"
    )
    print(f"[Full-87 screening | {engine.upper()}] Launching {len(jobs)} jobs: {proto_desc}, workers={workers}", flush=True)

    runner = _run_or_resume_ad4 if engine == "ad4" else _run_or_resume_rxdock
    res_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    resumed_n = 0
    fresh_n = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(runner, j, resume=args.resume, overwrite=args.overwrite): j for j in jobs}
        done_n = 0
        for fut in as_completed(futs):
            j = futs[fut]
            res = fut.result()
            res_by_key[(j["state_id"], j["seed"])] = res
            if res["resumed"]:
                resumed_n += 1
            else:
                fresh_n += 1
            done_n += 1
            if done_n % 25 == 0 or done_n == len(jobs):
                print(
                    f"[Full-87 screening | {engine.upper()}] Completed {done_n}/{len(jobs)} "
                    f"(fresh={fresh_n}, resumed={resumed_n}, {(time.monotonic() - started)/60.0:.1f} min)",
                    flush=True,
                )

    rec_feats = extract_receptor_features(rec_pdb)
    rec_heavy = load_pdbqt_heavy_coords(rec_pdbqt)
    knt_vars = build_crystal_knt_variants(ref_sdf)
    knt_phys_res = detect_interactions(rec_feats, knt_vars["KNT_physiological_deprot"])
    knt_bits = knt_phys_res["bits"]
    knt_polar_bits = knt_phys_res["polar_bits"]
    knt_ref = Chem.SDMolSupplier(str(ref_sdf), removeHs=True)[0]

    rows: list[dict[str, Any]] = []
    pra_seed_rmsds: dict[int, float] = {}

    for st in states:
        sid = st["state_id"]
        code = st["parent_code"]
        ha = int(st["heavy_atoms"])
        start_mol = Chem.MolFromMolFile(str(ROOT / st["sdf"]), removeHs=False, sanitize=True)

        seed_primaries: list[float] = []
        seed_secondaries: list[float] = []
        seed_mols: list[Chem.Mol] = []
        seed_tans_all: list[float] = []
        seed_tans_polar: list[float] = []
        seed_anchors: list[int] = []
        seed_qc_passes: list[bool] = []

        for seed in seeds:
            res = res_by_key[(sid, seed)]
            mol = res["pose_mols"][0]
            seed_mols.append(mol)
            if engine == "ad4":
                p_sc = float(res["scores"][0]["affinity_kcal_mol"])
                s_sc = p_sc
            else:
                # Primary screening score for RxDock: SCORE.INTER of the top-SCORE bound pose
                # (validated on Q9Y271 benchmark: ROC-AUC 0.8459 vs 0.8103 total SCORE; also record total SCORE!)
                p_sc = float(res["scores"][0]["score_inter"])
                s_sc = float(res["scores"][0]["score_total"])
            seed_primaries.append(p_sc)
            seed_secondaries.append(s_sc)

            qc = audit_pose_chemistry_and_internal_geometry(mol, start_mol, rec_heavy, HISTORICAL_CENTER, HISTORICAL_SIZE)
            seed_qc_passes.append(bool(qc["pose_qc_pass"]))
            ires = detect_interactions(rec_feats, mol)
            seed_tans_all.append(compute_bitset_tanimoto(ires["bits"], knt_bits))
            seed_tans_polar.append(compute_bitset_tanimoto(ires["polar_bits"], knt_polar_bits))
            seed_anchors.append(len(ires["polar_bits"] & knt_polar_bits))

            if code == "PRA":
                r_knt = compute_receptor_frame_rmsd(mol, knt_ref, allow_protonation_mismatch=True)["rmsd_heavy_symmetry_angstrom"]
                pra_seed_rmsds[seed] = round(float(r_knt), 4)

        # Pick representative seed closest to median primary score (tie-break by earlier seed)
        med_p = float(statistics.median(seed_primaries))
        rep_idx = min(range(len(seeds)), key=lambda i: (abs(seed_primaries[i] - med_p), i))
        rep_seed = seeds[rep_idx]

        # Cross-seed pairwise heavy-atom pose RMSD
        pair_rmsds: list[float] = []
        for i in range(len(seed_mols)):
            for j in range(i + 1, len(seed_mols)):
                r_ij = compute_receptor_frame_rmsd(seed_mols[i], seed_mols[j], allow_protonation_mismatch=False)["rmsd_heavy_symmetry_angstrom"]
                pair_rmsds.append(float(r_ij))

        med_s = float(statistics.median(seed_secondaries))
        q75, q25 = np.percentile(seed_primaries, [75, 25])
        rows.append(
            {
                "code": code,
                "state_id": sid,
                "parent_name": st["parent_name"],
                "pubchem_cid": st["pubchem_cid"],
                "formal_charge": int(st["formal_charge"]),
                "heavy_atoms": ha,
                "rotatable_bonds": int(st["rotatable_bonds"]),
                "median_primary_score": round(med_p, 4),
                "iqr_primary_score": round(float(q75 - q25), 4),
                "min_primary_score": round(min(seed_primaries), 4),
                "max_primary_score": round(max(seed_primaries), 4),
                "median_secondary_score": round(med_s, 4),
                "median_ligand_efficiency": round(-med_p / float(ha), 4),
                "representative_seed": rep_seed,
                "representative_pose_sdf": str((output_dir / sid / f"seed-{rep_seed}" / "poses.sdf").relative_to(ROOT)),
                "median_cross_seed_rmsd_angstrom": round(float(statistics.median(pair_rmsds)), 4) if pair_rmsds else 0.0,
                "max_cross_seed_rmsd_angstrom": round(max(pair_rmsds), 4) if pair_rmsds else 0.0,
                "median_tanimoto_all_vs_knt": round(float(statistics.median(seed_tans_all)), 4),
                "median_tanimoto_polar_vs_knt": round(float(statistics.median(seed_tans_polar)), 4),
                "median_anchor_overlap_vs_knt": round(float(statistics.median(seed_anchors)), 2),
                "basic_qc_pass_seeds": sum(1 for x in seed_qc_passes if x),
                "total_seeds": len(seeds),
            }
        )

    rows.sort(key=lambda r: (r["median_primary_score"], r["median_secondary_score"], r["code"]))
    for rank, row in enumerate(rows, start=1):
        row["engine_rank"] = rank

    fieldnames = ["engine_rank"] + [k for k in rows[0].keys() if k != "engine_rank"]
    mode = "w" if args.overwrite else "x"
    with out_csv.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": f"screening_87_{engine}_dry",
        "engine": engine,
        "protocol": proto_desc,
        "primary_score_definition": (
            "AutoDock4.2 binding free energy (kcal/mol, median across seeds)"
            if engine == "ad4"
            else "RxDock SCORE.INTER of top-SCORE bound pose (median across seeds; validated Q9Y271 ROC-AUC=0.8459)"
        ),
        "secondary_score_definition": (
            "Same as primary_score (AD4 kcal/mol)"
            if engine == "ad4"
            else "RxDock total SCORE (SCORE.INTER + SCORE.INTRA + SCORE.SYSTEM + SCORE.RESTR, median across seeds)"
        ),
        "n_states": len(rows),
        "seeds": list(seeds),
        "total_jobs": len(jobs),
        "total_wall_minutes": round((time.monotonic() - started) / 60.0, 2),
        "basic_qc_all_seeds_pass_states": sum(1 for r in rows if r["basic_qc_pass_seeds"] == len(seeds)),
        "basic_qc_total_poses_pass": sum(r["basic_qc_pass_seeds"] for r in rows),
        "pra_crystal_rmsds_by_seed_angstrom": pra_seed_rmsds,
        "pra_median_crystal_rmsd_angstrom": round(float(statistics.median(pra_seed_rmsds.values())), 4) if pra_seed_rmsds else None,
        "top_15_compounds": [
            {
                "rank": r["engine_rank"],
                "code": r["code"],
                "state_id": r["state_id"],
                "formal_charge": r["formal_charge"],
                "median_primary_score": r["median_primary_score"],
                "median_secondary_score": r["median_secondary_score"],
                "median_cross_seed_rmsd_angstrom": r["median_cross_seed_rmsd_angstrom"],
                "median_tanimoto_all_vs_knt": r["median_tanimoto_all_vs_knt"],
                "basic_qc_pass_seeds": r["basic_qc_pass_seeds"],
            }
            for r in rows[:15]
        ],
        "outputs": {
            "csv": str(out_csv.relative_to(ROOT)),
            "csv_sha256": sha256_file(out_csv),
            "docking_dir": str(output_dir.relative_to(ROOT)),
        },
    }
    with out_json.open(mode, encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(f"\n=== FULL-87 SCREENING ({engine.upper()}) TOP 15 ===", flush=True)
    for r in rows[:15]:
        print(
            f"  #{r['engine_rank']:2d} {r['code']:<4s} ({r['state_id']:<14s}, q={r['formal_charge']:+d}) "
            f"primary={r['median_primary_score']:8.3f} sec={r['median_secondary_score']:8.3f} "
            f"seedRMSD={r['median_cross_seed_rmsd_angstrom']:5.2f}A KNTtan={r['median_tanimoto_all_vs_knt']:.3f} "
            f"QC={r['basic_qc_pass_seeds']}/{len(seeds)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
