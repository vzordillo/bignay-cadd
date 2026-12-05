"""Run crystal redocking validation on PRA_deprot for AutoDock4 and RxDock."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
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

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.docking import DockingConfig, run_vina_job
from bignay_cadd.interactions import (
    audit_pose_chemistry_and_internal_geometry,
    build_crystal_knt_variants,
    compute_bitset_tanimoto,
    detect_interactions,
    extract_receptor_features,
)
from bignay_cadd.rxdock import RxDockConfig, run_rxdock_job
from bignay_cadd.validation import compute_receptor_frame_rmsd

SEEDS = (101, 202, 303, 404, 505)
BOX_CENTER = (40.092, 28.287, 57.099)
BOX_SIZE = (30.0, 30.0, 30.0)

VINA_BIN = ROOT / "tools" / "vina" / "1.2.7" / "vina"
RBDOCK_BIN = ROOT / "tools" / "rxdock-env" / "bin" / "rbdock"
EVAL_PYTHON = ROOT / "tools" / "eval-venv" / "bin" / "python"
PB_RUNNER = ROOT / "scripts" / "analysis" / "run_posebusters_batch.py"

RECEPTOR_PDB = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
RECEPTOR_PDBQT = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt"
AD4_MAPS_PREFIX = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "ad4_maps_dry" / "receptor_6rz4_dry"
RXDOCK_PRM = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "rxdock_cavity_dry.prm"

PRA_PDBQT = ROOT / "inputs" / "prepared" / "ligands" / "library_87" / "PRA_deprot.pdbqt"
PRA_SDF = ROOT / "inputs" / "prepared" / "ligands" / "library_87" / "PRA_deprot.sdf"
KNT_SDF = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
EXPECTED_KNT_SHA256 = "73ce4a507d9bfa1251bae653c46a317aa3bb1fdcc2692f0bcdcb7a90bcf694cc"

AD4_OUT_DIR = ROOT / "outputs" / "docking" / "redocking_6rz4_ad4" / "PRA_deprot"
RXDOCK_OUT_DIR = ROOT / "outputs" / "docking" / "redocking_6rz4_rxdock" / "PRA_deprot"
OUT_RECORD = ROOT / "records" / "validation" / "redocking_6rz4_multimethod.json"


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.

    Returns:
        Computed result.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_ad4_seed(seed: int) -> tuple[int, dict[str, Any]]:
    job_dir = AD4_OUT_DIR / f"seed-{seed}"
    cfg = DockingConfig(
        executable=VINA_BIN,
        receptor=RECEPTOR_PDBQT,
        ligand=PRA_PDBQT,
        out=job_dir / "poses.pdbqt",
        center_x=BOX_CENTER[0],
        center_y=BOX_CENTER[1],
        center_z=BOX_CENTER[2],
        size_x=BOX_SIZE[0],
        size_y=BOX_SIZE[1],
        size_z=BOX_SIZE[2],
        seed=seed,
        exhaustiveness=32,
        num_modes=20,
        energy_range=3.0,
        cpu=2,
        scoring="ad4",
        maps=AD4_MAPS_PREFIX,
    )
    res = run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=f"PRA_deprot_ad4_seed_{seed}")
    return seed, res


def _run_rxdock_seed(seed: int) -> tuple[int, dict[str, Any]]:
    job_dir = RXDOCK_OUT_DIR / f"seed-{seed}"
    cfg = RxDockConfig(
        executable=RBDOCK_BIN,
        receptor_prm=RXDOCK_PRM,
        ligand_sdf=PRA_SDF,
        protocol="dock.prm",
        n_runs=50,
        seed=seed,
        rank_by="SCORE.INTER",
    )
    res = run_rxdock_job(cfg, job_dir, repo_root=ROOT, job_name=f"PRA_deprot_rxdock_seed_{seed}", keep_top_n_poses=20)
    return seed, res


def main() -> None:
    """Execute the command-line workflow entry point."""
    if OUT_RECORD.exists():
        raise FileExistsError(f"Refusing to overwrite existing redocking gate record: {OUT_RECORD}")

    knt_sha = sha256_file(KNT_SDF)
    if knt_sha != EXPECTED_KNT_SHA256:
        raise AssertionError(f"knt_crystal.sdf SHA-256 mismatch: {knt_sha}")

    knt_ref = Chem.SDMolSupplier(str(KNT_SDF), removeHs=True)[0]
    pra_template = Chem.SDMolSupplier(str(PRA_SDF), removeHs=False)[0]
    rec_features = extract_receptor_features(RECEPTOR_PDB)
    knt_variants = build_crystal_knt_variants(KNT_SDF)
    knt_phys_inter = detect_interactions(rec_features, knt_variants["KNT_physiological_deprot"])
    knt_phys_bits = set(knt_phys_inter["bits"])

    # 1. Run AD4 5-seed redocking (workers=2, cpu=2 -> 4 threads)
    print("[Redocking] Running AutoDock4 (vina --scoring ad4 --maps) 5-seed redocking on PRA_deprot...", flush=True)
    AD4_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ad4_results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_ad4_seed, s) for s in SEEDS]
        for fut in as_completed(futs):
            seed, res = fut.result()
            ad4_results[seed] = res
            print(
                f"  [AD4 seed-{seed}] top1={res['scores'][0]['affinity_kcal_mol']:.3f} kcal/mol "
                f"({res['metadata']['elapsed_seconds']}s)",
                flush=True,
            )

    # 2. Run RxDock 5-seed redocking (workers=2, n_runs=50 per seed)
    print("[Redocking] Running RxDock (dock.prm, n=50) 5-seed redocking on PRA_deprot...", flush=True)
    RXDOCK_OUT_DIR.mkdir(parents=True, exist_ok=True)
    rxdock_results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_rxdock_seed, s) for s in SEEDS]
        for fut in as_completed(futs):
            seed, res = fut.result()
            rxdock_results[seed] = res
            print(
                f"  [RxDock seed-{seed}] top1 SCORE.INTER={res['scores'][0]['score_inter']:.3f}, "
                f"SCORE={res['scores'][0]['score_total']:.3f} ({res['metadata']['elapsed_seconds']}s)",
                flush=True,
            )

    # 3. Run PoseBusters 0.6.5 on all 10 top-1 poses (5 AD4 + 5 RxDock) + best-SCORE-total RxDock poses
    pb_manifest: list[dict[str, Any]] = []
    for seed in SEEDS:
        pb_manifest.append({"key": f"ad4_seed_{seed}", "sdf": str(AD4_OUT_DIR / f"seed-{seed}" / "poses.sdf"), "pose_index": 0})
        pb_manifest.append({"key": f"rxdock_inter_seed_{seed}", "sdf": str(RXDOCK_OUT_DIR / f"seed-{seed}" / "poses.sdf"), "pose_index": 0})
        # Also locate index of best SCORE (total) in RxDock poses.sdf
        rx_scores = rxdock_results[seed]["scores"]
        best_total_idx = min(range(len(rx_scores)), key=lambda i: rx_scores[i]["score_total"])
        pb_manifest.append({"key": f"rxdock_total_seed_{seed}", "sdf": str(RXDOCK_OUT_DIR / f"seed-{seed}" / "poses.sdf"), "pose_index": best_total_idx})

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

    # 4. Evaluate crystal RMSD, basic QC, KNT(-1) Tanimoto, and PoseBusters per seed
    def _eval_pose(pose_mol: Chem.Mol) -> dict[str, Any]:
        rmsd_info = compute_receptor_frame_rmsd(pose_mol, knt_ref, allow_protonation_mismatch=True)
        qc_info = audit_pose_chemistry_and_internal_geometry(
            pose_mol, pra_template, rec_features["heavy_coords"], BOX_CENTER, BOX_SIZE
        )
        inter_info = detect_interactions(rec_features, pose_mol)
        tan = compute_bitset_tanimoto(set(inter_info["bits"]), knt_phys_bits)
        hit_res = set(inter_info["residues"])
        return {
            "rmsd_heavy_symmetry_angstrom": round(float(rmsd_info["rmsd_heavy_symmetry_angstrom"]), 4),
            "basic_qc_pass": bool(qc_info["pose_qc_pass"]),
            "knt_phys_tanimoto": round(float(tan), 4),
            "key_anchor_residues": sorted(
                r
                for r in ("A:ARG79", "B:ARG253", "A:TYR104", "A:TYR108", "B:TYR249", "B:HIS256", "B:GLN274")
                if r in hit_res
            ),
        }

    ad4_seed_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        mols = ad4_results[seed]["pose_mols"]
        scores = ad4_results[seed]["scores"]
        top1_eval = _eval_pose(mols[0])
        all_rmsds = [
            round(float(compute_receptor_frame_rmsd(m, knt_ref, allow_protonation_mismatch=True)["rmsd_heavy_symmetry_angstrom"]), 4)
            for m in mols
        ]
        best_mode_idx = min(range(len(all_rmsds)), key=lambda i: all_rmsds[i])
        pb_rec = pb_data["results"][f"ad4_seed_{seed}"]
        ad4_seed_rows.append(
            {
                "seed": seed,
                "top1_score_kcal_mol": scores[0]["affinity_kcal_mol"],
                "top1_rmsd_angstrom": top1_eval["rmsd_heavy_symmetry_angstrom"],
                "best_of_modes_rmsd_angstrom": all_rmsds[best_mode_idx],
                "best_of_modes_rank": best_mode_idx + 1,
                "basic_qc_pass": top1_eval["basic_qc_pass"],
                "knt_phys_tanimoto": top1_eval["knt_phys_tanimoto"],
                "key_anchor_residues": top1_eval["key_anchor_residues"],
                "posebusters_pass": pb_rec["pb_all_dock_checks_pass"],
                "posebusters_failed_checks": pb_rec["failed_checks"],
                "posebusters_energy_ratio": pb_rec["pb_energy_ratio"],
                "elapsed_seconds": ad4_results[seed]["metadata"]["elapsed_seconds"],
            }
        )

    rxdock_seed_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        mols = rxdock_results[seed]["pose_mols"]
        scores = rxdock_results[seed]["scores"]
        top1_inter_eval = _eval_pose(mols[0])
        best_total_idx = min(range(len(scores)), key=lambda i: scores[i]["score_total"])
        top1_total_eval = _eval_pose(mols[best_total_idx])
        all_rmsds = [
            round(float(compute_receptor_frame_rmsd(m, knt_ref, allow_protonation_mismatch=True)["rmsd_heavy_symmetry_angstrom"]), 4)
            for m in mols
        ]
        best_mode_idx = min(range(len(all_rmsds)), key=lambda i: all_rmsds[i])
        pb_inter = pb_data["results"][f"rxdock_inter_seed_{seed}"]
        pb_total = pb_data["results"][f"rxdock_total_seed_{seed}"]
        rxdock_seed_rows.append(
            {
                "seed": seed,
                "top1_score_inter": scores[0]["score_inter"],
                "top1_score_inter_total_score": scores[0]["score_total"],
                "top1_score_inter_rmsd_angstrom": top1_inter_eval["rmsd_heavy_symmetry_angstrom"],
                "top1_score_inter_basic_qc_pass": top1_inter_eval["basic_qc_pass"],
                "top1_score_inter_knt_phys_tanimoto": top1_inter_eval["knt_phys_tanimoto"],
                "top1_score_inter_key_anchors": top1_inter_eval["key_anchor_residues"],
                "top1_score_inter_posebusters_pass": pb_inter["pb_all_dock_checks_pass"],
                "top1_score_inter_posebusters_failed": pb_inter["failed_checks"],
                "top1_score_total_value": scores[best_total_idx]["score_total"],
                "top1_score_total_inter_value": scores[best_total_idx]["score_inter"],
                "top1_score_total_rmsd_angstrom": top1_total_eval["rmsd_heavy_symmetry_angstrom"],
                "top1_score_total_knt_phys_tanimoto": top1_total_eval["knt_phys_tanimoto"],
                "top1_score_total_posebusters_pass": pb_total["pb_all_dock_checks_pass"],
                "top1_score_total_posebusters_failed": pb_total["failed_checks"],
                "best_of_saved_modes_rmsd_angstrom": all_rmsds[best_mode_idx],
                "best_of_saved_modes_rank": best_mode_idx + 1,
                "elapsed_seconds": rxdock_results[seed]["metadata"]["elapsed_seconds"],
                "rxdock_warnings": rxdock_results[seed]["metadata"]["rxdock_warnings"],
            }
        )

    ad4_rmsds = [r["top1_rmsd_angstrom"] for r in ad4_seed_rows]
    ad4_pb_pass = sum(1 for r in ad4_seed_rows if r["posebusters_pass"])
    ad4_median_rmsd = round(statistics.median(ad4_rmsds), 4)

    rx_inter_rmsds = [r["top1_score_inter_rmsd_angstrom"] for r in rxdock_seed_rows]
    rx_total_rmsds = [r["top1_score_total_rmsd_angstrom"] for r in rxdock_seed_rows]
    rx_inter_pb_pass = sum(1 for r in rxdock_seed_rows if r["top1_score_inter_posebusters_pass"])
    rx_total_pb_pass = sum(1 for r in rxdock_seed_rows if r["top1_score_total_posebusters_pass"])
    rx_inter_median_rmsd = round(statistics.median(rx_inter_rmsds), 4)
    rx_total_median_rmsd = round(statistics.median(rx_total_rmsds), 4)

    record = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "redocking_6rz4_multimethod",
        "reference_crystal_sdf": str(KNT_SDF.relative_to(ROOT)),
        "reference_crystal_sha256": knt_sha,
        "posebusters_version": pb_data["posebusters_version"],
        "acceptance_criteria": {
            "median_top1_crystal_rmsd_angstrom_max": 2.0,
            "all_seeds_basic_qc_pass": True,
            "posebusters_pass_required_min_seeds": 4,
        },
        "vina_baseline_reference": {
            "median_top1_rmsd_angstrom": 0.7285,
            "median_top1_score_kcal_mol": -12.012,
            "posebusters_pass_count": 5,
            "source_record": "records/validation/redocking_6rz4_vina.json",
        },
        "engines": {
            "ad4": {
                "protocol": "vina 1.2.7 --scoring ad4 --maps (exhaustiveness=32, num_modes=20, 5 seeds)",
                "median_top1_score_kcal_mol": round(statistics.median([r["top1_score_kcal_mol"] for r in ad4_seed_rows]), 4),
                "median_top1_rmsd_angstrom": ad4_median_rmsd,
                "min_top1_rmsd_angstrom": min(ad4_rmsds),
                "max_top1_rmsd_angstrom": max(ad4_rmsds),
                "median_knt_phys_tanimoto": round(statistics.median([r["knt_phys_tanimoto"] for r in ad4_seed_rows]), 4),
                "basic_qc_pass_count": sum(1 for r in ad4_seed_rows if r["basic_qc_pass"]),
                "posebusters_pass_count": ad4_pb_pass,
                "gate_passed": ad4_median_rmsd <= 2.0 and ad4_pb_pass >= 4,
                "seeds": ad4_seed_rows,
            },
            "rxdock": {
                "protocol": "rbdock 2013.1.1 (dock.prm, n_runs=50, legacy-V2000 charge encoding, 5 seeds)",
                "score_inter_ranking": {
                    "median_top1_score_inter": round(statistics.median([r["top1_score_inter"] for r in rxdock_seed_rows]), 4),
                    "median_top1_rmsd_angstrom": rx_inter_median_rmsd,
                    "min_top1_rmsd_angstrom": min(rx_inter_rmsds),
                    "max_top1_rmsd_angstrom": max(rx_inter_rmsds),
                    "median_knt_phys_tanimoto": round(statistics.median([r["top1_score_inter_knt_phys_tanimoto"] for r in rxdock_seed_rows]), 4),
                    "posebusters_pass_count": rx_inter_pb_pass,
                    "gate_passed": rx_inter_median_rmsd <= 2.0 and rx_inter_pb_pass >= 4,
                },
                "score_total_ranking": {
                    "median_top1_score_total": round(statistics.median([r["top1_score_total_value"] for r in rxdock_seed_rows]), 4),
                    "median_top1_rmsd_angstrom": rx_total_median_rmsd,
                    "min_top1_rmsd_angstrom": min(rx_total_rmsds),
                    "max_top1_rmsd_angstrom": max(rx_total_rmsds),
                    "median_knt_phys_tanimoto": round(statistics.median([r["top1_score_total_knt_phys_tanimoto"] for r in rxdock_seed_rows]), 4),
                    "posebusters_pass_count": rx_total_pb_pass,
                    "gate_passed": rx_total_median_rmsd <= 2.0 and rx_total_pb_pass >= 4,
                },
                "seeds": rxdock_seed_rows,
            },
        },
    }

    with OUT_RECORD.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")

    print("\n=== CRYSTAL REDOCKING VALIDATION SUMMARY ===", flush=True)
    print(
        f"  AD4     : median RMSD={ad4_median_rmsd:.4f} A (range {min(ad4_rmsds):.3f}-{max(ad4_rmsds):.3f}), "
        f"PoseBusters={ad4_pb_pass}/5, KNT tan={record['engines']['ad4']['median_knt_phys_tanimoto']:.3f}, "
        f"PASS={record['engines']['ad4']['gate_passed']}",
        flush=True,
    )
    print(
        f"  RxDock (SCORE.INTER): median RMSD={rx_inter_median_rmsd:.4f} A (range {min(rx_inter_rmsds):.3f}-{max(rx_inter_rmsds):.3f}), "
        f"PoseBusters={rx_inter_pb_pass}/5, KNT tan={record['engines']['rxdock']['score_inter_ranking']['median_knt_phys_tanimoto']:.3f}, "
        f"PASS={record['engines']['rxdock']['score_inter_ranking']['gate_passed']}",
        flush=True,
    )
    print(
        f"  RxDock (SCORE total): median RMSD={rx_total_median_rmsd:.4f} A (range {min(rx_total_rmsds):.3f}-{max(rx_total_rmsds):.3f}), "
        f"PoseBusters={rx_total_pb_pass}/5, KNT tan={record['engines']['rxdock']['score_total_ranking']['median_knt_phys_tanimoto']:.3f}, "
        f"PASS={record['engines']['rxdock']['score_total_ranking']['gate_passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
