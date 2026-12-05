"""Generate and validate pilot starting conformers (SDF and Meeko PDBQT) from SMILES."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import meeko
import rdkit
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.ligand import build_pilot_microstate_specs, prepare_ligand_state, sha256_file
from bignay_cadd.validation import compute_receptor_frame_rmsd

EXPECTED_KNT_CRYSTAL_SHA256 = "73ce4a507d9bfa1251bae653c46a317aa3bb1fdcc2692f0bcdcb7a90bcf694cc"


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-csv", type=Path, default=ROOT / "records" / "curation" / "pilot_compounds.csv")
    parser.add_argument("--knt-reference", type=Path, default=ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "inputs" / "prepared" / "ligands" / "pilot_5")
    parser.add_argument("--record", type=Path, default=ROOT / "records" / "validation" / "pilot_ligands_prep.json")
    parser.add_argument("--num-confs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--max-iters", type=int, default=1000)
    args = parser.parse_args()

    if args.record.exists() or args.out_dir.exists():
        raise FileExistsError("Pilot ligand output directory or record already exists; refusing overwrite.")

    actual_knt_sha = sha256_file(args.knt_reference)
    if actual_knt_sha != EXPECTED_KNT_CRYSTAL_SHA256:
        raise ValueError(
            f"Crystal KNT reference SHA-256 changed unexpectedly: {actual_knt_sha} != {EXPECTED_KNT_CRYSTAL_SHA256}"
        )

    knt_ref = Chem.SDMolSupplier(str(args.knt_reference), removeHs=True)[0]
    if knt_ref is None:
        raise ValueError(f"Failed to read {args.knt_reference}")

    specs = build_pilot_microstate_specs(args.pilot_csv)
    states_report: list[dict] = []
    for spec in specs:
        res = prepare_ligand_state(
            spec,
            args.out_dir,
            num_confs=args.num_confs,
            seed=args.seed,
            max_iters=args.max_iters,
        )
        # Convert artifact paths to repo-relative strings for clean portable records
        res["artifacts"]["sdf"] = str(Path(res["artifacts"]["sdf"]).relative_to(ROOT))
        res["artifacts"]["pdbqt"] = str(Path(res["artifacts"]["pdbqt"]).relative_to(ROOT))
        if spec["parent_code"] == "PRA":
            start_mol = Chem.SDMolSupplier(str(ROOT / res["artifacts"]["sdf"]), removeHs=False)[0]
            vs_crystal = compute_receptor_frame_rmsd(start_mol, knt_ref, allow_protonation_mismatch=True)
            res["initial_rmsd_vs_knt_crystal_before_docking"] = vs_crystal
        states_report.append(res)

    payload = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": "pilot_ligands_prepared_and_roundtrip_verified",
        "source_csv": str(args.pilot_csv.relative_to(ROOT)),
        "source_csv_sha256": sha256_file(args.pilot_csv),
        "reference_crystal_sdf": str(args.knt_reference.relative_to(ROOT)),
        "reference_crystal_sha256_verified": actual_knt_sha,
        "crystal_coordinates_used_for_prep": False,
        "tool_versions": {
            "rdkit": rdkit.__version__,
            "meeko": meeko.__version__,
        },
        "states": states_report,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    summary = {
        row["state_id"]: {
            "charge": row["expected_formal_charge"],
            "selected_conf_id": row["conformer_generation"]["selected_conf_id"],
            "energy_kcal_mol": row["conformer_generation"]["selected_energy_kcal_mol"],
            "fallback_used": row["conformer_generation"]["fallback_used"],
            "roundtrip_max_drift_A": row["roundtrip_verification"]["max_heavy_atom_drift_angstrom"],
            "initial_crystal_rmsd_A": row.get("initial_rmsd_vs_knt_crystal_before_docking", {}).get("rmsd_heavy_symmetry_angstrom"),
        }
        for row in states_report
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
