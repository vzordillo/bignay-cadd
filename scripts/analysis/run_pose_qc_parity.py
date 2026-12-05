"""Run PoseBusters 0.6.5 and ProLIF 2.2.3 parity checks against custom QC and interaction fingerprints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

_EVAL_SITE = Path(__file__).resolve().parents[2] / "tools" / "eval-venv" / "lib" / "python3.11" / "site-packages"
if _EVAL_SITE.is_dir() and str(_EVAL_SITE) not in sys.path:
    sys.path.append(str(_EVAL_SITE))

import numpy as np
import pandas as pd
import prolif as plf
from posebusters import PoseBusters
import posebusters
from rdkit import Chem
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
RECEPTOR_PDB = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
KNT_SDF = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
DOCK_DIR = ROOT / "outputs" / "docking" / "screening_87_vina_dry"
INTER_CSV = ROOT / "records" / "screening" / "interactions_87_vina_dry.csv"
STATES_CSV = ROOT / "records" / "screening" / "ligand_states_111.csv"

OUT_CSV = ROOT / "records" / "screening" / "pose_qc_parity_28.csv"
OUT_JSON = ROOT / "records" / "screening" / "pose_qc_parity_28.json"

SEEDS = (101, 202, 303, 404, 505)
MULTI_SEED_PB_STATES = (
    "PRA_deprot",
    "EBC_neutral",
    "GLC_deprot",
    "VTE_neutral",
    "STI_neutral",
    "SQU_neutral",
)
HYDRATED_COHORT_CODES = (
    "PRA", "GLC", "VTE", "STI", "SQU", "RHA", "TNP", "EPI", "EBC", "DPR",
    "MLA", "LRG", "ADB", "TET", "DBA", "UBS", "HNE", "PHL", "OCT", "LIN",
    "FAR", "THA", "CIA", "DHK", "ESA", "TBP", "CCA", "MSA",
)

PROLIF_INTERACTIONS = [
    "HBDonor",
    "HBAcceptor",
    "Anionic",
    "Cationic",
    "PiStacking",
    "PiCation",
    "CationPi",
    "Hydrophobic",
    "XBAcceptor",
    "XBDonor",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_knt_phys(knt_sdf: Path) -> Chem.Mol:
    base = Chem.MolFromMolFile(str(knt_sdf), removeHs=False, sanitize=True)
    heavy = Chem.RemoveHs(Chem.Mol(base))
    tet_smarts = Chem.MolFromSmarts("[#7X3H1]1:[#7]:[#7]:[#7]:[#6]:1")
    rw = Chem.RWMol(heavy)
    matches = rw.GetSubstructMatches(tet_smarts)
    if len(matches) != 1:
        raise ValueError(f"Expected 1 tetrazole NH in crystal KNT, found {len(matches)}")
    at = rw.GetAtomWithIdx(matches[0][0])
    at.SetFormalCharge(-1)
    at.SetNumExplicitHs(0)
    at.SetNoImplicit(True)
    phys = Chem.AddHs(rw.GetMol(), addCoords=True)
    Chem.SanitizeMol(phys)
    return phys


def _tanimoto(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def _load_top1(sdf_path: Path) -> Chem.Mol:
    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True) if m is not None]
    if not mols:
        raise ValueError(f"No valid pose in {sdf_path}")
    return mols[0]


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing parity CSV/JSON outputs.")
    args = parser.parse_args()

    if not args.overwrite and (OUT_CSV.exists() or OUT_JSON.exists()):
        raise FileExistsError(f"Refusing to overwrite existing parity outputs: {OUT_CSV} / {OUT_JSON}")

    with INTER_CSV.open("r", encoding="utf-8", newline="") as handle:
        inter_rows = list(csv.DictReader(handle))
    inter_by_state = {r["state_id"]: r for r in inter_rows}

    with STATES_CSV.open("r", encoding="utf-8", newline="") as handle:
        refined_by_code = {
            r["parent_code"]: r["state_id"]
            for r in csv.DictReader(handle)
            if r["in_refined_ph7_4_branch"] == "True"
        }

    # 1. PoseBusters 0.6.5 (config="dock") across 135 poses: all 111 seed-101 + remaining 4 seeds of 6 focal states
    pb_items: list[tuple[str, int, Chem.Mol]] = []
    for row in inter_rows:
        sid = row["state_id"]
        mol_101 = _load_top1(DOCK_DIR / sid / "seed-101" / "poses.sdf")
        pb_items.append((sid, 101, mol_101))
    for sid in MULTI_SEED_PB_STATES:
        for seed in SEEDS[1:]:
            mol_s = _load_top1(DOCK_DIR / sid / f"seed-{seed}" / "poses.sdf")
            pb_items.append((sid, seed, mol_s))

    print(f"[M06b] Running PoseBusters 0.6.5 (config='dock') on {len(pb_items)} poses...", flush=True)
    buster = PoseBusters(config="dock", max_workers=0)
    pb_df = buster.bust(
        mol_pred=[m for _, _, m in pb_items],
        mol_true=None,
        mol_cond=str(RECEPTOR_PDB),
        full_report=True,
    )
    if len(pb_df) != len(pb_items):
        raise AssertionError(f"PoseBusters returned {len(pb_df)} rows for {len(pb_items)} inputs")

    pb_check_cols = [
        "sanitization",
        "inchi_convertible",
        "all_atoms_connected",
        "no_radicals",
        "bond_lengths",
        "bond_angles",
        "internal_steric_clash",
        "aromatic_ring_flatness",
        "non-aromatic_ring_non-flatness",
        "double_bond_flatness",
        "internal_energy",
        "protein-ligand_maximum_distance",
        "minimum_distance_to_protein",
        "volume_overlap_with_protein",
    ]
    pb_check_cols = [c for c in pb_check_cols if c in pb_df.columns]

    pb_records_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    pb_col_pass_counts: Counter[str] = Counter()
    all_pb_strict_pass = 0
    for (sid, seed, _), (_, row_pb) in zip(pb_items, pb_df.iterrows()):
        rec = {}
        all_ok = True
        for col in pb_check_cols:
            ok = bool(row_pb[col])
            rec[f"pb_{col}"] = ok
            if ok:
                pb_col_pass_counts[col] += 1
            else:
                all_ok = False
        rec["pb_all_dock_checks_pass"] = all_ok
        rec["pb_volume_overlap_protein"] = (
            round(float(row_pb["volume_overlap_protein"]), 6)
            if "volume_overlap_protein" in row_pb and pd.notna(row_pb["volume_overlap_protein"])
            else ""
        )
        rec["pb_energy_ratio"] = (
            round(float(row_pb["energy_ratio"]), 4)
            if "energy_ratio" in row_pb and pd.notna(row_pb["energy_ratio"])
            else ""
        )
        if all_ok:
            all_pb_strict_pass += 1
        pb_records_by_key[(sid, seed)] = rec

    # 2. ProLIF 2.2.3 on KNT(-1) + 28-state key cohort (5 seeds = 140 poses)
    rec_rdkit = Chem.MolFromPDBFile(str(RECEPTOR_PDB), removeHs=False)
    if rec_rdkit is None:
        raise RuntimeError(f"Failed RDKit PDB load for ProLIF: {RECEPTOR_PDB}")
    prot_plf = plf.Molecule.from_rdkit(rec_rdkit)
    knt_phys = _build_knt_phys(KNT_SDF)

    prolif_target_states = [refined_by_code[c] for c in HYDRATED_COHORT_CODES]
    plf_mols: list[plf.Molecule] = [plf.Molecule.from_rdkit(knt_phys)]
    plf_index_meta: list[tuple[str, int]] = [("KNT_phys_crystal", 0)]
    for sid in prolif_target_states:
        for seed in SEEDS:
            m = _load_top1(DOCK_DIR / sid / f"seed-{seed}" / "poses.sdf")
            plf_mols.append(plf.Molecule.from_rdkit(m))
            plf_index_meta.append((sid, seed))

    print(f"[M06b] Running ProLIF 2.2.3 on KNT(-1) + {len(plf_mols)-1} poses...", flush=True)
    fp = plf.Fingerprint(PROLIF_INTERACTIONS, count=False)
    fp.run_from_iterable(plf_mols, prot_plf, n_jobs=1, progress=False)
    plf_df = fp.to_dataframe()

    plf_bits_per_row: dict[tuple[str, int], set[tuple[str, str]]] = {}
    for row_idx, key in enumerate(plf_index_meta):
        if row_idx in plf_df.index:
            s_row = plf_df.loc[row_idx]
            bits = {(str(col[1]), str(col[2])) for col, val in s_row.items() if bool(val)}
        else:
            bits = set()
        plf_bits_per_row[key] = bits

    knt_plf_bits = plf_bits_per_row[("KNT_phys_crystal", 0)]
    plf_state_summary: dict[str, dict[str, Any]] = {}
    for sid in prolif_target_states:
        cnts: Counter[tuple[str, str]] = Counter()
        seed_tans = []
        for seed in SEEDS:
            bset = plf_bits_per_row[(sid, seed)]
            seed_tans.append(_tanimoto(bset, knt_plf_bits))
            for b in bset:
                cnts[b] += 1
        cons_bits = {b for b, cnt in cnts.items() if cnt >= 3}
        plf_state_summary[sid] = {
            "prolif_consensus_tanimoto_vs_knt": round(_tanimoto(cons_bits, knt_plf_bits), 4),
            "prolif_median_tanimoto_vs_knt": round(float(np.median(seed_tans)), 4),
            "prolif_consensus_bits_count": len(cons_bits),
            "prolif_consensus_bits": "; ".join(sorted(f"{b[0]}|{b[1]}" for b in cons_bits)),
        }

    # Correlation between M06 custom Tanimoto and ProLIF Tanimoto across the 28-state cohort
    m06_tans = [float(inter_by_state[sid]["consensus_tanimoto_all_vs_knt"]) for sid in prolif_target_states]
    plf_tans = [plf_state_summary[sid]["prolif_consensus_tanimoto_vs_knt"] for sid in prolif_target_states]
    sp = stats.spearmanr(m06_tans, plf_tans)
    kt = stats.kendalltau(m06_tans, plf_tans)

    # Assemble CSV over all 135 PoseBusters-checked poses + attached ProLIF summary for cohort
    csv_rows: list[dict[str, Any]] = []
    for sid, seed, _ in pb_items:
        ir = inter_by_state[sid]
        pb_rec = pb_records_by_key[(sid, seed)]
        plf_seed_bits = plf_bits_per_row.get((sid, seed))
        plf_s = plf_state_summary.get(sid, {})
        csv_rows.append(
            {
                "state_id": sid,
                "parent_code": ir["parent_code"],
                "seed": seed,
                "refined_branch_rank": ir["refined_branch_rank"],
                "m06_pose_qc_pass_5seeds": ir["pose_qc_pass_seeds"],
                "m06_consensus_tanimoto_vs_knt": ir["consensus_tanimoto_all_vs_knt"],
                "prolif_seed_tanimoto_vs_knt": (
                    round(_tanimoto(plf_seed_bits, knt_plf_bits), 4)
                    if plf_seed_bits is not None
                    else ""
                ),
                "prolif_consensus_tanimoto_vs_knt": plf_s.get("prolif_consensus_tanimoto_vs_knt", ""),
                **pb_rec,
            }
        )

    mode = "w" if args.overwrite else "x"
    with OUT_CSV.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    pb_111_seed101_pass = sum(
        1 for row in inter_rows if pb_records_by_key[(row["state_id"], 101)]["pb_all_dock_checks_pass"]
    )
    failed_111 = [
        {
            "state_id": row["state_id"],
            "failed_checks": [
                c for c in pb_check_cols if not pb_records_by_key[(row["state_id"], 101)][f"pb_{c}"]
            ],
            "energy_ratio": pb_records_by_key[(row["state_id"], 101)]["pb_energy_ratio"],
            "volume_overlap_protein": pb_records_by_key[(row["state_id"], 101)]["pb_volume_overlap_protein"],
        }
        for row in inter_rows
        if not pb_records_by_key[(row["state_id"], 101)]["pb_all_dock_checks_pass"]
    ]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "M06b",
        "tools": {
            "posebusters": posebusters.__version__,
            "prolif": plf.__version__,
            "runtime_environment": "tools/eval-venv",
        },
        "posebusters_summary": {
            "config": "dock",
            "total_poses_evaluated": len(pb_items),
            "all_poses_strict_pass_count": all_pb_strict_pass,
            "seed101_all111_strict_pass_count": pb_111_seed101_pass,
            "per_check_pass_counts": {k: pb_col_pass_counts[k] for k in pb_check_cols},
            "seed101_failures": failed_111,
        },
        "prolif_summary": {
            "interactions_configured": PROLIF_INTERACTIONS,
            "crystal_knt_phys_bits_count": len(knt_plf_bits),
            "crystal_knt_phys_bits": sorted(f"{b[0]}|{b[1]}" for b in knt_plf_bits),
            "cohort_states_evaluated": len(prolif_target_states),
            "cohort_poses_evaluated": len(prolif_target_states) * len(SEEDS),
            "m06_vs_prolif_tanimoto_correlation_28": {
                "n": len(prolif_target_states),
                "spearman_rho": round(float(sp.statistic), 4),
                "spearman_pvalue": float(sp.pvalue),
                "kendall_tau": round(float(kt.statistic), 4),
                "kendall_pvalue": float(kt.pvalue),
            },
            "focal_comparison": {
                sid: {
                    "m06_consensus_tanimoto_vs_knt": float(inter_by_state[sid]["consensus_tanimoto_all_vs_knt"]),
                    **plf_state_summary[sid],
                }
                for sid in MULTI_SEED_PB_STATES
            },
            "methodological_note": (
                "Standard RDKit PDB parsing of receptor_6rz4_dry.pdb keeps OpenMM fixed "
                "TYR104 hydroxyl proton torsion (~38.3 deg away from crystal KNT N0) and localized "
                "guanidinium +1 on ARG NH2 only, whereas custom fingerprints treat sp3 -OH/-SH/-NH3+ "
                "as torsionally rotatable and ARG guanidinium charge as delocalized."
            ),
        },
        "output_files": {
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": _sha256(OUT_CSV),
        },
    }
    with OUT_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(
        f"[M06b] Complete: PoseBusters {all_pb_strict_pass}/{len(pb_items)} strict pass "
        f"(seed101: {pb_111_seed101_pass}/111) | ProLIF PRA Tanimoto={plf_state_summary['PRA_deprot']['prolif_consensus_tanimoto_vs_knt']}, "
        f"EBC Tanimoto={plf_state_summary['EBC_neutral']['prolif_consensus_tanimoto_vs_knt']} | "
        f"Spearman vs M06={payload['prolif_summary']['m06_vs_prolif_tanimoto_correlation_28']['spearman_rho']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
