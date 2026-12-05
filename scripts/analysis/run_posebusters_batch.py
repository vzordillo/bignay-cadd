"""Reusable PoseBusters 0.6.5 (config='dock') batch runner for tools/eval-venv."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

_EVAL_SITE = Path(__file__).resolve().parents[2] / "tools" / "eval-venv" / "lib" / "python3.11" / "site-packages"
if _EVAL_SITE.is_dir() and str(_EVAL_SITE) not in sys.path:
    sys.path.append(str(_EVAL_SITE))

import pandas as pd
import posebusters
from posebusters import PoseBusters
from rdkit import Chem


PB_CHECK_COLS = [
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


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description="Run PoseBusters config='dock' on a manifest of SDF poses.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON list of {key, sdf, pose_index?} items.")
    parser.add_argument("--receptor", type=Path, required=True, help="Receptor PDB path.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path.")
    args = parser.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    mols: list[Chem.Mol] = []
    keys: list[str] = []
    for item in items:
        sdf_path = Path(item["sdf"])
        pose_idx = int(item.get("pose_index", 0))
        suppl = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True) if m is not None]
        if pose_idx >= len(suppl):
            raise IndexError(f"Pose index {pose_idx} out of range for {sdf_path} (len={len(suppl)})")
        mols.append(suppl[pose_idx])
        keys.append(str(item["key"]))

    buster = PoseBusters(config="dock", max_workers=0)
    pb_df = buster.bust(
        mol_pred=mols,
        mol_true=None,
        mol_cond=str(args.receptor),
        full_report=True,
    )
    if len(pb_df) != len(keys):
        raise AssertionError(f"PoseBusters returned {len(pb_df)} rows for {len(keys)} poses.")

    present_cols = [c for c in PB_CHECK_COLS if c in pb_df.columns]
    results: dict[str, dict[str, Any]] = {}
    for key, (_, row) in zip(keys, pb_df.iterrows()):
        checks = {c: bool(row[c]) for c in present_cols}
        failed = [c for c, ok in checks.items() if not ok]
        results[key] = {
            "strict_pass": len(failed) == 0,
            "pb_all_dock_checks_pass": len(failed) == 0,
            "failed_checks": failed,
            "checks": checks,
            "pb_energy_ratio": (
                round(float(row["energy_ratio"]), 4)
                if "energy_ratio" in row and pd.notna(row["energy_ratio"])
                else None
            ),
            "pb_volume_overlap_protein": (
                round(float(row["volume_overlap_protein"]), 6)
                if "volume_overlap_protein" in row and pd.notna(row["volume_overlap_protein"])
                else None
            ),
        }

    payload = {
        "posebusters_version": getattr(posebusters, "__version__", "unknown"),
        "config": "dock",
        "receptor": str(args.receptor),
        "n_poses": len(keys),
        "n_pass": sum(1 for r in results.values() if r["pb_all_dock_checks_pass"]),
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
