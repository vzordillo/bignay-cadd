"""Run traceable multi-seed Vina 1.2.7 pranlukast redocking and symmetry-corrected RMSD validation."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.docking import DockingConfig, run_vina_job, sha256_file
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


def _summary_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "median": round(float(q50), 4),
        "iqr": round(float(q75 - q25), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
    }


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vina", type=Path, default=ROOT / "tools" / "vina" / "1.2.7" / "vina")
    parser.add_argument(
        "--dry-receptor",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt",
    )
    parser.add_argument(
        "--waters-receptor",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_waters.pdbqt",
    )
    parser.add_argument(
        "--pra-deprot",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "ligands" / "pilot_5" / "PRA_deprot.pdbqt",
    )
    parser.add_argument(
        "--pra-neutral",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "ligands" / "pilot_5" / "PRA_neutral.pdbqt",
    )
    parser.add_argument(
        "--reference-sdf",
        type=Path,
        default=ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "docking" / "redocking_6rz4_vina",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=ROOT / "records" / "validation" / "redocking_6rz4_vina.json",
    )
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--num-modes", type=int, default=20)
    parser.add_argument("--energy-range", type=float, default=3.0)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--smoke", action="store_true", help="Run only dry_pra_deprot seed 101 as a smoke test.")
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists; refusing overwrite: {args.output_dir}")
    if args.record.exists():
        raise FileExistsError(f"Validation record already exists; refusing overwrite: {args.record}")

    knt_ref = Chem.SDMolSupplier(str(args.reference_sdf), removeHs=True)[0]
    if knt_ref is None:
        raise ValueError(f"Failed to read reference ligand: {args.reference_sdf}")
    box_check = verify_reference_inside_box(args.reference_sdf, HISTORICAL_CENTER, HISTORICAL_SIZE)
    if not box_check["all_reference_heavy_atoms_inside"]:
        raise AssertionError("Reference KNT crystal ligand does not fit inside configured docking box!")

    conditions = [
        {
            "condition_id": "dry_pra_deprot",
            "label": "Dry primary receptor + Pranlukast tetrazolate (-1, pH 7.4)",
            "receptor": args.dry_receptor,
            "ligand": args.pra_deprot,
            "formal_charge": -1,
            "role": "primary_refined",
        },
        {
            "condition_id": "dry_pra_neutral",
            "label": "Dry primary receptor + Pranlukast neutral 1H-tetrazole (0)",
            "receptor": args.dry_receptor,
            "ligand": args.pra_neutral,
            "formal_charge": 0,
            "role": "protonation_sensitivity_historical_neutral",
        },
        {
            "condition_id": "waters_pra_deprot",
            "label": "Bridging-water receptor (+W:2106, W:2111) + Pranlukast tetrazolate (-1)",
            "receptor": args.waters_receptor,
            "ligand": args.pra_deprot,
            "formal_charge": -1,
            "role": "hydration_sensitivity",
        },
    ]

    if args.smoke:
        conditions = [conditions[0]]
        seeds = [int(args.seeds[0])]
    else:
        seeds = [int(s) for s in args.seeds]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    rec_coords_cache: dict[Path, np.ndarray] = {}
    condition_reports: dict[str, dict] = {}

    for cond in conditions:
        cid = cond["condition_id"]
        rec_path: Path = cond["receptor"]
        lig_path: Path = cond["ligand"]
        if rec_path not in rec_coords_cache:
            rec_coords_cache[rec_path] = load_pdbqt_heavy_coords(rec_path)
        rec_coords = rec_coords_cache[rec_path]

        per_seed_summaries: list[dict] = []
        top1_pose_records: list[dict] = []
        all_pose_records: list[dict] = []

        for seed in seeds:
            job_name = f"{cid}_seed_{seed}"
            job_dir = args.output_dir / cid / f"seed-{seed}"
            cfg = DockingConfig(
                executable=args.vina,
                receptor=rec_path,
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
            print(f"[RUN] {job_name} ...", flush=True)
            result = run_vina_job(cfg, job_dir, repo_root=ROOT, job_name=job_name)

            mode_rows: list[dict] = []
            for pose_mol, score_row in zip(result["pose_mols"], result["scores"]):
                rmsd_info = compute_receptor_frame_rmsd(
                    pose_mol, knt_ref, allow_protonation_mismatch=True
                )
                geom_info = audit_pose_geometry_and_clashes(
                    pose_mol,
                    rec_coords,
                    HISTORICAL_CENTER,
                    HISTORICAL_SIZE,
                )
                row = {
                    "mode": score_row["mode"],
                    "affinity_kcal_mol": score_row["affinity_kcal_mol"],
                    "rmsd_lb_vs_best_pose_angstrom": score_row["rmsd_lb_vs_best_pose_angstrom"],
                    "rmsd_ub_vs_best_pose_angstrom": score_row["rmsd_ub_vs_best_pose_angstrom"],
                    "rmsd_vs_knt_crystal_angstrom": rmsd_info["rmsd_heavy_symmetry_angstrom"],
                    "rmsd_strict_graph_angstrom": rmsd_info["rmsd_strict_graph_angstrom"],
                    "rmsd_mapping_mode": rmsd_info["mapping_mode"],
                    "topology_match_count": rmsd_info["topology_match_count"],
                    **geom_info,
                }
                mode_rows.append(row)
                all_pose_records.append(
                    {
                        "mol": pose_mol,
                        "seed": seed,
                        "mode": score_row["mode"],
                        "score_kcal_mol": score_row["affinity_kcal_mol"],
                        "rmsd_to_crystal_angstrom": rmsd_info["rmsd_heavy_symmetry_angstrom"],
                    }
                )
                if score_row["mode"] == 1:
                    top1_pose_records.append(all_pose_records[-1])

            top1 = mode_rows[0]
            best_rmsd_mode = min(
                mode_rows,
                key=lambda r: (r["rmsd_vs_knt_crystal_angstrom"], r["mode"]),
            )
            seed_summary = {
                "seed": seed,
                "elapsed_seconds": result["metadata"]["elapsed_seconds"],
                "pose_count": len(mode_rows),
                "top1_score_kcal_mol": top1["affinity_kcal_mol"],
                "top1_rmsd_angstrom": top1["rmsd_vs_knt_crystal_angstrom"],
                "top1_success_le_2_0A": top1["rmsd_vs_knt_crystal_angstrom"] <= 2.0,
                "top1_geometry_valid": bool(
                    top1["inside_box"]
                    and top1["severe_receptor_heavy_contacts_lt_2_0A"] == 0
                    and top1["internal_heavy_clashes_lt_1_8A"] == 0
                ),
                "best_of_n_rmsd_angstrom": best_rmsd_mode["rmsd_vs_knt_crystal_angstrom"],
                "best_of_n_mode": best_rmsd_mode["mode"],
                "best_of_n_score_kcal_mol": best_rmsd_mode["affinity_kcal_mol"],
                "sampling_success_le_2_0A": best_rmsd_mode["rmsd_vs_knt_crystal_angstrom"] <= 2.0,
                "modes": mode_rows,
            }
            per_seed_summaries.append(seed_summary)
            print(
                f"      elapsed={seed_summary['elapsed_seconds']}s poses={len(mode_rows)} "
                f"top1_score={top1['affinity_kcal_mol']:.3f} top1_RMSD={top1['rmsd_vs_knt_crystal_angstrom']:.3f} A "
                f"best_RMSD={best_rmsd_mode['rmsd_vs_knt_crystal_angstrom']:.3f} A (mode {best_rmsd_mode['mode']})",
                flush=True,
            )

        top1_scores = [r["top1_score_kcal_mol"] for r in per_seed_summaries]
        top1_rmsds = [r["top1_rmsd_angstrom"] for r in per_seed_summaries]
        best_rmsds = [r["best_of_n_rmsd_angstrom"] for r in per_seed_summaries]
        top1_clusters = cluster_poses_by_rmsd(top1_pose_records, cutoff_angstrom=2.0)
        all_clusters = cluster_poses_by_rmsd(all_pose_records, cutoff_angstrom=2.0)

        # Remove internal _rep_mol already stripped by cluster_poses_by_rmsd
        condition_reports[cid] = {
            "label": cond["label"],
            "role": cond["role"],
            "receptor_pdbqt": _rel(rec_path),
            "receptor_sha256": sha256_file(rec_path),
            "ligand_pdbqt": _rel(lig_path),
            "ligand_sha256": sha256_file(lig_path),
            "formal_charge": cond["formal_charge"],
            "seed_count": len(per_seed_summaries),
            "top1_success_count_le_2_0A": sum(1 for r in per_seed_summaries if r["top1_success_le_2_0A"]),
            "top1_success_fraction": round(
                sum(1 for r in per_seed_summaries if r["top1_success_le_2_0A"]) / len(per_seed_summaries), 4
            ),
            "best_of_n_success_count_le_2_0A": sum(1 for r in per_seed_summaries if r["sampling_success_le_2_0A"]),
            "best_of_n_success_fraction": round(
                sum(1 for r in per_seed_summaries if r["sampling_success_le_2_0A"]) / len(per_seed_summaries), 4
            ),
            "top1_score_kcal_mol_stats": _summary_stats(top1_scores),
            "top1_rmsd_angstrom_stats": _summary_stats(top1_rmsds),
            "best_of_n_rmsd_angstrom_stats": _summary_stats(best_rmsds),
            "top1_clusters_2_0A": [
                {k: v for k, v in c.items() if k != "members"} for c in top1_clusters
            ],
            "all_poses_top5_clusters_2_0A": [
                {k: v for k, v in c.items() if k != "members"} for c in all_clusters[:5]
            ],
            "seeds": per_seed_summaries,
        }

    payload = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "run_type": "smoke" if args.smoke else "multi_seed_redocking_validation",
        "output_dir": _rel(args.output_dir),
        "vina_executable": _rel(args.vina),
        "vina_executable_sha256": sha256_file(args.vina),
        "reference_crystal_sdf": _rel(args.reference_sdf),
        "reference_crystal_sha256": sha256_file(args.reference_sdf),
        "historical_box_verification": box_check,
        "docking_settings": {
            "scoring": "vina",
            "center_angstrom": list(HISTORICAL_CENTER),
            "size_angstrom": list(HISTORICAL_SIZE),
            "exhaustiveness": args.exhaustiveness,
            "num_modes": args.num_modes,
            "energy_range_kcal_mol": args.energy_range,
            "cpu_per_job": args.cpu,
            "seeds": seeds,
        },
        "historical_thesis_reference": {
            "pra_vina_kcal_mol": -11.4,
            "pra_reported_inter_engine_rmsd_angstrom": 1.193,
            "caveat": "Thesis Table 4 reports -11.4 kcal/mol for neutral Maestro/ADT/Avogadro PRA and 1.193 A AD4-vs-Vina RMSD, not a verified receptor-frame crystal RMSD.",
        },
        "scientific_caveats": [
            "Reference KNT redocking verifies pose recovery in the prepared 6RZ4 pocket; it does not establish virtual screening enrichment or affinity ranking over decoys/inactives.",
            "Crystal KNT is neutral CCD 1H-tetrazole; PRA_deprot (-1) redocking RMSDs use element-and-connectivity topology automorphisms (8 symmetric permutations preserving all 36 heavy-atom bonds and atomic numbers) in the fixed receptor frame without pose superposition.",
        ],
        "conditions": condition_reports,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print("\n=== REDOCKING SUMMARY ===")
    for cid, rep in condition_reports.items():
        print(
            f"{cid}: top1_success={rep['top1_success_count_le_2_0A']}/{rep['seed_count']} "
            f"best_of_n_success={rep['best_of_n_success_count_le_2_0A']}/{rep['seed_count']} "
            f"median_top1_score={rep['top1_score_kcal_mol_stats']['median']:.3f} kcal/mol "
            f"median_top1_RMSD={rep['top1_rmsd_angstrom_stats']['median']:.3f} A "
            f"median_best_RMSD={rep['best_of_n_rmsd_angstrom_stats']['median']:.3f} A"
        )


if __name__ == "__main__":
    main()
