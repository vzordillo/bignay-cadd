"""Run post-docking pose physical geometry QC, interaction fingerprinting, and ensemble clustering."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.docking import sha256_file
from bignay_cadd.interactions import (
    INTERACTION_METHOD_METADATA,
    audit_pose_chemistry_and_internal_geometry,
    build_crystal_knt_variants,
    compute_bitset_tanimoto,
    detect_interactions,
    extract_receptor_features,
    summarize_ensemble_clustering,
)


RECEPTOR_PDB = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
KNT_CRYSTAL_SDF = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
DOCK_DIR = ROOT / "outputs" / "docking" / "screening_87_vina_dry"
REF_JSON = ROOT / "records" / "validation" / "receptor_6rz4_reference.json"
STATES_CSV = ROOT / "records" / "screening" / "ligand_states_111.csv"
SCREENING_CSV = ROOT / "records" / "screening" / "screening_87_vina_dry.csv"
SCREENING_JSON = ROOT / "records" / "screening" / "screening_87_vina_dry.json"
OUT_CSV = ROOT / "records" / "screening" / "interactions_87_vina_dry.csv"
OUT_JSON = ROOT / "records" / "screening" / "interactions_87_vina_dry.json"
SEEDS = [101, 202, 303, 404, 505]


def _load_box_from_screening(screening_summary: dict[str, Any]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    settings = screening_summary["docking_settings"]
    center = tuple(float(x) for x in settings["center_angstrom"])
    size = tuple(float(x) for x in settings["size_angstrom"])
    return center, size


def _load_sdf_poses(sdf_path: Path) -> list[Chem.Mol]:
    sup = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    poses = [m for m in sup if m is not None]
    if not poses:
        raise ValueError(f"No valid poses found in {sdf_path}")
    return poses


def _format_bit(bit: tuple[str, str]) -> str:
    return f"{bit[0]}|{bit[1]}"


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing interaction CSV/JSON records.")
    args = parser.parse_args()

    if not args.overwrite and (OUT_CSV.exists() or OUT_JSON.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing interaction records: {OUT_CSV} / {OUT_JSON}"
        )

    with STATES_CSV.open("r", encoding="utf-8", newline="") as handle:
        state_rows = {r["state_id"]: r for r in csv.DictReader(handle)}
    with SCREENING_CSV.open("r", encoding="utf-8", newline="") as handle:
        screening_rows = list(csv.DictReader(handle))
    screening_summary = json.loads(SCREENING_JSON.read_text(encoding="utf-8"))
    box_center, box_size = _load_box_from_screening(screening_summary)
    receptor_feats = extract_receptor_features(RECEPTOR_PDB)
    knt_variants = build_crystal_knt_variants(KNT_CRYSTAL_SDF)

    knt_phys_res = detect_interactions(receptor_feats, knt_variants["KNT_physiological_deprot"])
    knt_neut_res = detect_interactions(receptor_feats, knt_variants["KNT_neutral_crystal"])

    knt_phys_bits = knt_phys_res["bits"]
    knt_phys_polar_bits = knt_phys_res["polar_bits"]
    knt_phys_residues = knt_phys_res["residues"]
    knt_neut_bits = knt_neut_res["bits"]

    # Ensemble clustering target set: PRA_deprot + top-20 refined + all Table 4 reassessment states
    cluster_targets: set[str] = {"PRA_deprot"}
    for row in screening_rows:
        if row.get("refined_branch_rank"):
            if float(row["refined_branch_rank"]) <= 20.0:
                cluster_targets.add(row["state_id"])
    for item in screening_summary.get("table4_reassessment_comparison", []):
        for key in ("historical_state_id", "refined_state_id"):
            if item.get(key):
                cluster_targets.add(str(item[key]))

    out_rows: list[dict[str, Any]] = []
    detail_states: dict[str, Any] = {}
    qc_failure_cases: list[dict[str, Any]] = []

    sorted_screening = sorted(
        screening_rows,
        key=lambda r: (
            float(r["refined_branch_rank"]) if r.get("refined_branch_rank") else 9999.0,
            float(r["median_top1_score_kcal_mol"]),
            r["state_id"],
        ),
    )

    for idx, srow in enumerate(sorted_screening, start=1):
        sid = srow["state_id"]
        st_meta = state_rows[sid]
        start_sdf = ROOT / st_meta["sdf"]
        ref_start_mol = Chem.MolFromMolFile(str(start_sdf), removeHs=False, sanitize=True)
        if ref_start_mol is None:
            raise ValueError(f"Failed to read prepared ligand SDF: {start_sdf}")

        seed_qcs: list[dict[str, Any]] = []
        seed_interactions: list[dict[str, Any]] = []
        bit_counts: Counter[tuple[str, str]] = Counter()
        all_ensemble_poses: list[dict[str, Any]] = []
        collect_ensemble = sid in cluster_targets

        for seed in SEEDS:
            poses_sdf = DOCK_DIR / sid / f"seed-{seed}" / "poses.sdf"
            poses = _load_sdf_poses(poses_sdf)
            top1 = poses[0]

            qc = audit_pose_chemistry_and_internal_geometry(
                pose_mol=top1,
                ref_start_mol=ref_start_mol,
                receptor_heavy_coords=receptor_feats["heavy_coords"],
                box_center=box_center,
                box_size=box_size,
            )
            seed_qcs.append({"seed": seed, **qc})
            if not qc["pose_qc_pass"]:
                qc_failure_cases.append({"state_id": sid, "seed": seed, **qc})

            ires = detect_interactions(receptor_feats, top1)
            tan_all = compute_bitset_tanimoto(ires["bits"], knt_phys_bits)
            tan_polar = compute_bitset_tanimoto(ires["polar_bits"], knt_phys_polar_bits)
            tan_res = compute_bitset_tanimoto(ires["residues"], knt_phys_residues)
            tan_neut = compute_bitset_tanimoto(ires["bits"], knt_neut_bits)

            seed_interactions.append(
                {
                    "seed": seed,
                    "bits": ires["bits"],
                    "polar_bits": ires["polar_bits"],
                    "counts_by_type": ires["counts_by_type"],
                    "tanimoto_all_vs_knt": round(tan_all, 4),
                    "tanimoto_polar_vs_knt": round(tan_polar, 4),
                    "tanimoto_residue_vs_knt": round(tan_res, 4),
                    "tanimoto_all_vs_knt_neutral": round(tan_neut, 4),
                    "events": ires["events"],
                }
            )
            for b in ires["bits"]:
                bit_counts[b] += 1

            if collect_ensemble:
                for p in poses:
                    mode = int(float(p.GetProp("mode")))
                    score = float(p.GetProp("affinity_kcal_mol"))
                    all_ensemble_poses.append(
                        {
                            "mol": p,
                            "seed": seed,
                            "mode": mode,
                            "score_kcal_mol": score,
                        }
                    )

        consensus_bits = {b for b, cnt in bit_counts.items() if cnt >= 3}
        polar_set = set(INTERACTION_METHOD_METADATA["polar_aromatic_types"])
        consensus_polar_bits = {b for b in consensus_bits if b[1] in polar_set}

        consensus_tan_all = compute_bitset_tanimoto(consensus_bits, knt_phys_bits)
        consensus_tan_polar = compute_bitset_tanimoto(consensus_polar_bits, knt_phys_polar_bits)
        consensus_tan_res = compute_bitset_tanimoto({b[0] for b in consensus_bits}, knt_phys_residues)
        consensus_tan_neut = compute_bitset_tanimoto(consensus_bits, knt_neut_bits)

        consensus_counts = {t: 0 for t in INTERACTION_METHOD_METADATA["interaction_types"]}
        for _, itype in consensus_bits:
            consensus_counts[itype] += 1

        qc_pass_seeds = sum(1 for q in seed_qcs if q["pose_qc_pass"])
        max_bdev = max(
            (q["max_bond_length_deviation_angstrom"] or 0.0) for q in seed_qcs
        )
        max_adev = max(
            (q["max_bond_angle_deviation_deg"] or 0.0) for q in seed_qcs
        )
        max_oop = max(q["max_aromatic_ring_out_of_plane_angstrom"] for q in seed_qcs)

        knt_anchor_overlap = len(consensus_polar_bits & knt_phys_polar_bits)
        knt_anchor_frac = round(
            knt_anchor_overlap / max(len(knt_phys_polar_bits), 1), 4
        )

        ensemble_summary = (
            summarize_ensemble_clustering(all_ensemble_poses, cutoff_angstrom=2.0)
            if collect_ensemble
            else None
        )

        row_dict: dict[str, Any] = {
            "state_id": sid,
            "parent_code": srow["parent_code"],
            "parent_name": srow["parent_name"],
            "documented_in_plants": srow.get("documented_in_plants", ""),
            "formal_charge": int(srow["formal_charge"]),
            "in_historical_branch": srow["in_historical_branch"],
            "in_refined_ph7_4_branch": srow["in_refined_ph7_4_branch"],
            "refined_branch_rank": srow["refined_branch_rank"],
            "refined_plant_documented_rank": srow.get("refined_plant_documented_rank", ""),
            "median_top1_score_kcal_mol": float(srow["median_top1_score_kcal_mol"]),
            "top1_cluster1_occupancy": float(srow["top1_cluster1_occupancy"]),
            "pose_qc_pass_seeds": qc_pass_seeds,
            "max_bond_length_dev_angstrom": round(max_bdev, 4),
            "max_bond_angle_dev_deg": round(max_adev, 4),
            "max_aromatic_oop_angstrom": round(max_oop, 4),
            "consensus_tanimoto_all_vs_knt": round(consensus_tan_all, 4),
            "median_tanimoto_all_vs_knt": round(
                float(np.median([x["tanimoto_all_vs_knt"] for x in seed_interactions])), 4
            ),
            "best_tanimoto_all_vs_knt": round(
                max(x["tanimoto_all_vs_knt"] for x in seed_interactions), 4
            ),
            "consensus_tanimoto_polar_vs_knt": round(consensus_tan_polar, 4),
            "median_tanimoto_polar_vs_knt": round(
                float(np.median([x["tanimoto_polar_vs_knt"] for x in seed_interactions])), 4
            ),
            "consensus_tanimoto_residue_vs_knt": round(consensus_tan_res, 4),
            "consensus_tanimoto_all_vs_knt_neutral": round(consensus_tan_neut, 4),
            "consensus_total_bits": len(consensus_bits),
            "consensus_hbond_count": consensus_counts["hbond"],
            "consensus_ionic_count": consensus_counts["ionic"],
            "consensus_pi_stacking_count": consensus_counts["pi_stacking"],
            "consensus_cation_pi_count": consensus_counts["cation_pi"],
            "consensus_hydrophobic_count": consensus_counts["hydrophobic"],
            "consensus_halogen_bond_count": consensus_counts["halogen_bond"],
            "knt_polar_anchor_overlap_count": knt_anchor_overlap,
            "knt_polar_anchor_overlap_fraction": knt_anchor_frac,
            "tyr104_hbond_seeds": bit_counts[("A:TYR104", "hbond")],
            "arg79_ionic_seeds": bit_counts[("A:ARG79", "ionic")],
            "arg253_cation_pi_seeds": bit_counts[("B:ARG253", "cation_pi")],
            "his256_pi_stacking_seeds": bit_counts[("B:HIS256", "pi_stacking")],
            "tyr108_pi_stacking_seeds": bit_counts[("A:TYR108", "pi_stacking")],
            "phe150_pi_stacking_seeds": bit_counts[("A:PHE150", "pi_stacking")],
            "consensus_polar_anchor_bits": "; ".join(
                sorted(_format_bit(b) for b in consensus_polar_bits)
            ),
            "consensus_all_bits": "; ".join(
                sorted(_format_bit(b) for b in consensus_bits)
            ),
            "all_poses_count": ensemble_summary["all_poses_count"] if ensemble_summary else "",
            "all_poses_distinct_clusters_2_0A": ensemble_summary["all_poses_distinct_clusters_2_0A"]
            if ensemble_summary
            else "",
            "all_poses_cluster1_occupancy": ensemble_summary["all_poses_cluster1_occupancy"]
            if ensemble_summary
            else "",
            "all_poses_largest_cluster_occupancy": ensemble_summary[
                "all_poses_largest_cluster_occupancy"
            ]
            if ensemble_summary
            else "",
            "top1_in_largest_cluster_fraction": ensemble_summary[
                "top1_in_largest_cluster_fraction"
            ]
            if ensemble_summary
            else "",
        }
        out_rows.append(row_dict)

        detail_states[sid] = {
            "consensus_bit_frequencies": {
                _format_bit(b): cnt
                for b, cnt in sorted(bit_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            },
            "seed_top1_qc": seed_qcs,
            "seed_top1_tanimoto": [
                {
                    "seed": x["seed"],
                    "counts_by_type": x["counts_by_type"],
                    "tanimoto_all_vs_knt": x["tanimoto_all_vs_knt"],
                    "tanimoto_polar_vs_knt": x["tanimoto_polar_vs_knt"],
                    "tanimoto_residue_vs_knt": x["tanimoto_residue_vs_knt"],
                    "events": x["events"],
                }
                for x in seed_interactions
            ],
            "ensemble_clustering_2_0A": ensemble_summary,
        }

        if idx % 25 == 0 or idx == len(sorted_screening):
            print(f"[M06] Processed {idx}/{len(sorted_screening)} states (last={sid})")

    fieldnames = list(out_rows[0].keys())
    mode = "w" if args.overwrite else "x"
    with OUT_CSV.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    top15_interaction = sorted(
        [r for r in out_rows if r["in_refined_ph7_4_branch"] == "True"],
        key=lambda r: (
            -r["consensus_tanimoto_all_vs_knt"],
            r["median_top1_score_kcal_mol"],
        ),
    )[:15]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "M06",
        "method": INTERACTION_METHOD_METADATA,
        "inputs": {
            "receptor_pdb": str(RECEPTOR_PDB.relative_to(ROOT)),
            "receptor_pdb_sha256": sha256_file(RECEPTOR_PDB),
            "crystal_knt_sdf": str(KNT_CRYSTAL_SDF.relative_to(ROOT)),
            "crystal_knt_sdf_sha256": sha256_file(KNT_CRYSTAL_SDF),
            "reference_json": str(REF_JSON.relative_to(ROOT)),
            "molecular_states_csv": str(STATES_CSV.relative_to(ROOT)),
            "screening_summary_csv": str(SCREENING_CSV.relative_to(ROOT)),
        },
        "crystal_references": {
            "KNT_physiological_deprot": {
                "formal_charge": -1,
                "heavy_atoms": 36,
                "counts_by_type": knt_phys_res["counts_by_type"],
                "polar_aromatic_bits": sorted(_format_bit(b) for b in knt_phys_polar_bits),
                "all_bits": sorted(_format_bit(b) for b in knt_phys_bits),
                "events": knt_phys_res["events"],
            },
            "KNT_neutral_crystal": {
                "formal_charge": 0,
                "heavy_atoms": 36,
                "counts_by_type": knt_neut_res["counts_by_type"],
                "polar_aromatic_bits": sorted(
                    _format_bit(b) for b in knt_neut_res["polar_bits"]
                ),
                "all_bits": sorted(_format_bit(b) for b in knt_neut_bits),
                "events": knt_neut_res["events"],
            },
        },
        "pose_qc_summary": {
            "total_states_evaluated": len(out_rows),
            "total_top1_poses_evaluated": len(out_rows) * len(SEEDS),
            "all_555_top1_poses_passed": len(qc_failure_cases) == 0,
            "states_with_all_5_seeds_passed": sum(
                1 for r in out_rows if r["pose_qc_pass_seeds"] == 5
            ),
            "failure_count": len(qc_failure_cases),
            "failures": qc_failure_cases[:25],
            "max_bond_length_dev_angstrom_global": round(
                max(r["max_bond_length_dev_angstrom"] for r in out_rows), 4
            ),
            "max_bond_angle_dev_deg_global": round(
                max(r["max_bond_angle_dev_deg"] for r in out_rows), 4
            ),
            "max_aromatic_oop_angstrom_global": round(
                max(r["max_aromatic_oop_angstrom"] for r in out_rows), 4
            ),
        },
        "pra_deprot_benchmark": next(r for r in out_rows if r["state_id"] == "PRA_deprot"),
        "top15_by_knt_interaction_tanimoto": [
            {
                "state_id": r["state_id"],
                "parent_code": r["parent_code"],
                "parent_name": r["parent_name"],
                "documented_in_plants": r.get("documented_in_plants", ""),
                "refined_branch_rank": r["refined_branch_rank"],
                "median_top1_score_kcal_mol": r["median_top1_score_kcal_mol"],
                "consensus_tanimoto_all_vs_knt": r["consensus_tanimoto_all_vs_knt"],
                "consensus_tanimoto_polar_vs_knt": r["consensus_tanimoto_polar_vs_knt"],
                "knt_polar_anchor_overlap_count": r["knt_polar_anchor_overlap_count"],
                "consensus_polar_anchor_bits": r["consensus_polar_anchor_bits"],
            }
            for r in top15_interaction
        ],
        "states": detail_states,
        "output_files": {
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": sha256_file(OUT_CSV),
        },
    }

    with OUT_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(
        f"[M06] Complete: {len(out_rows)} states, 555 top-1 poses QC pass="
        f"{len(out_rows) * len(SEEDS) - len(qc_failure_cases)}/{len(out_rows) * len(SEEDS)}, "
        f"PRA_deprot consensus Tanimoto={payload['pra_deprot_benchmark']['consensus_tanimoto_all_vs_knt']}"
    )


if __name__ == "__main__":
    main()
