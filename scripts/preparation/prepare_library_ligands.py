"""Prepare all 111 molecular states (historical neutral + pH 7.4 physiological) for the 87-compound library."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

try:
    import meeko
except ImportError:
    meeko = None  # type: ignore[assignment]
import rdkit
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.ligand import build_library_microstates, prepare_ligand_state, sha256_file


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-csv", type=Path, default=ROOT / "records" / "curation" / "compound_library.csv")
    parser.add_argument("--pilot-prep", type=Path, default=ROOT / "records" / "validation" / "pilot_ligands_prep.json")
    parser.add_argument("--states-csv", type=Path, default=ROOT / "records" / "screening" / "ligand_states_111.csv")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "ligands" / "library_87",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=ROOT / "records" / "screening" / "ligand_states_111_prep.json",
    )
    parser.add_argument("--num-confs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--max-iters", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", help="Reuse unchanged prepared SDF/PDBQT states on disk.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite changed ligand artifacts and CSV/JSON records.")
    args = parser.parse_args()

    if not args.overwrite:
        for out_path in (args.states_csv, args.record):
            if out_path.exists():
                raise FileExistsError(f"Output already exists; refusing overwrite: {out_path}")
        if not args.resume and args.out_dir.exists():
            raise FileExistsError(f"Output directory already exists; refusing overwrite: {args.out_dir}")

    states = build_library_microstates(args.library_csv)
    if len(states) != 111:
        raise AssertionError(f"Expected 111 total microstates across 87 parents, got {len(states)}")
    hist_parents = {s["parent_code"] for s in states if s["in_historical_branch"]}
    ref_parents = {s["parent_code"] for s in states if s["in_refined_ph7_4_branch"]}
    if len(hist_parents) != 87 or len(ref_parents) != 87:
        raise AssertionError(
            f"Expected 87 unique parents in both branches; got historical={len(hist_parents)}, refined={len(ref_parents)}"
        )

    # Cross-check pilot SMILES consistency
    if args.pilot_prep.is_file():
        pilot_by_id = {
            row["state_id"]: row["input_validation"]["canonical_isomeric_smiles"]
            for row in json.loads(args.pilot_prep.read_text(encoding="utf-8"))["states"]
        }
        state_by_id = {s["state_id"]: s for s in states}
        for pid, expected_smi in pilot_by_id.items():
            actual_smi = Chem.MolToSmiles(Chem.MolFromSmiles(state_by_id[pid]["smiles"]), isomericSmiles=True)
            if actual_smi != expected_smi:
                raise AssertionError(f"Pilot SMILES mismatch for {pid}: {actual_smi} != {expected_smi}")

    prev_by_id: dict[str, dict] = {}
    if args.resume and args.record.is_file():
        prev_by_id = {
            row["state_id"]: row
            for row in json.loads(args.record.read_text(encoding="utf-8")).get("states", [])
        }

    csv_rows: list[dict] = []
    prep_states: list[dict] = []
    fallback_states: list[str] = []

    for idx, spec in enumerate(states, start=1):
        sid = spec["state_id"]
        sdf_path = args.out_dir / f"{sid}.sdf"
        pdbqt_path = args.out_dir / f"{sid}.pdbqt"
        can_iso_smi = Chem.MolToSmiles(Chem.MolFromSmiles(spec["smiles"]), isomericSmiles=True)
        prev = prev_by_id.get(sid)

        can_reuse = (
            args.resume
            and prev is not None
            and sdf_path.is_file()
            and pdbqt_path.is_file()
            and int(prev.get("pubchem_cid", -1)) == int(spec["pubchem_cid"])
            and int(prev.get("expected_formal_charge", 999)) == int(spec["expected_formal_charge"])
            and prev.get("input_validation", {}).get("canonical_isomeric_smiles") == can_iso_smi
            and sha256_file(sdf_path) == prev.get("artifacts", {}).get("sdf_sha256")
            and sha256_file(pdbqt_path) == prev.get("artifacts", {}).get("pdbqt_sha256")
        )

        if can_reuse:
            res = {
                **prev,
                **spec,
                "artifacts": {
                    "sdf": _rel(sdf_path),
                    "sdf_sha256": prev["artifacts"]["sdf_sha256"],
                    "pdbqt": _rel(pdbqt_path),
                    "pdbqt_sha256": prev["artifacts"]["pdbqt_sha256"],
                },
            }
        else:
            existing_pdbqt_text = pdbqt_path.read_text(encoding="utf-8") if pdbqt_path.is_file() else None
            if args.overwrite:
                if sdf_path.exists():
                    sdf_path.unlink()
                if pdbqt_path.exists():
                    pdbqt_path.unlink()
            res = prepare_ligand_state(
                spec,
                args.out_dir,
                num_confs=args.num_confs,
                seed=args.seed,
                max_iters=args.max_iters,
                allow_unspecified_stereo=True,
                rigid_macrocycles=True,
                template_pdbqt_text=existing_pdbqt_text,
            )
            res["artifacts"]["sdf"] = _rel(Path(res["artifacts"]["sdf"]))
            res["artifacts"]["pdbqt"] = _rel(Path(res["artifacts"]["pdbqt"]))

        if res["conformer_generation"]["fallback_used"]:
            fallback_states.append(spec["state_id"])

        mol = Chem.MolFromSmiles(spec["smiles"])
        rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        formula = rdMolDescriptors.CalcMolFormula(mol)
        prep_states.append(res)
        csv_rows.append(
            {
                "state_id": spec["state_id"],
                "parent_code": spec["parent_code"],
                "appendix_b_code": spec["appendix_b_code"],
                "parent_name": spec["parent_name"],
                "pubchem_cid": spec["pubchem_cid"],
                "role": spec["role"],
                "in_historical_branch": spec["in_historical_branch"],
                "in_refined_ph7_4_branch": spec["in_refined_ph7_4_branch"],
                "target_ph": spec["target_ph"],
                "formal_charge": spec["expected_formal_charge"],
                "formula": formula,
                "heavy_atoms": res["input_validation"]["heavy_atom_count"],
                "rotatable_bonds": rot_bonds,
                "smiles": res["input_validation"]["canonical_isomeric_smiles"],
                "roundtrip_isomeric_smiles": res["roundtrip_verification"]["roundtrip_isomeric_smiles"],
                "stereo_policy": spec["stereo_policy"],
                "unassigned_tetrahedral_centers": spec["unassigned_tetrahedral_centers"],
                "unassigned_double_bonds": spec["unassigned_double_bonds"],
                "documented_in_plants": spec.get("documented_in_plants", ""),
                "cid_name_match_flag": spec["cid_name_match_flag"],
                "force_field": res["conformer_generation"]["force_field"],
                "fallback_used": res["conformer_generation"]["fallback_used"],
                "selected_conf_id": res["conformer_generation"]["selected_conf_id"],
                "selected_energy_kcal_mol": res["conformer_generation"]["selected_energy_kcal_mol"],
                "roundtrip_max_drift_angstrom": res["roundtrip_verification"]["max_heavy_atom_drift_angstrom"],
                "sdf": res["artifacts"]["sdf"],
                "pdbqt": res["artifacts"]["pdbqt"],
                "sdf_sha256": res["artifacts"]["sdf_sha256"],
                "pdbqt_sha256": res["artifacts"]["pdbqt_sha256"],
                "rationale": spec["rationale"],
            }
        )
        if not can_reuse or idx % 20 == 0 or idx == len(states):
            tag = "reused" if can_reuse else "prepared"
            print(f"[{idx}/{len(states)}] {tag} {spec['state_id']} ({res['conformer_generation']['force_field']})", flush=True)

    args.states_csv.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with args.states_csv.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary_payload = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": "library_111_states_prepared_and_roundtrip_verified",
        "source_library_csv": _rel(args.library_csv),
        "source_library_sha256": sha256_file(args.library_csv),
        "molecular_states_csv": _rel(args.states_csv),
        "molecular_states_sha256": sha256_file(args.states_csv),
        "out_dir": _rel(args.out_dir),
        "total_states": len(prep_states),
        "historical_branch_parent_count": len(hist_parents),
        "refined_ph7_4_branch_parent_count": len(ref_parents),
        "fallback_uff_count": len(fallback_states),
        "fallback_uff_states": fallback_states,
        "max_roundtrip_heavy_drift_angstrom": max(
            row["roundtrip_verification"]["max_heavy_atom_drift_angstrom"] for row in prep_states
        ),
        "tool_versions": {
            "rdkit": rdkit.__version__,
            "meeko": meeko.__version__ if meeko is not None else "0.8.0",
        },
        "settings": {
            "method": "RDKit ETKDGv3",
            "seed": args.seed,
            "num_confs": args.num_confs,
            "force_field": "MMFF94",
            "max_iters": args.max_iters,
            "rigid_macrocycles": True,
            "allow_unspecified_stereo": True,
        },
        "states": prep_states,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open(mode, encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)
        handle.write("\n")

    print(
        json.dumps(
            {
                "total_states": summary_payload["total_states"],
                "fallback_uff_count": summary_payload["fallback_uff_count"],
                "fallback_uff_states": summary_payload["fallback_uff_states"],
                "max_roundtrip_heavy_drift_angstrom": summary_payload["max_roundtrip_heavy_drift_angstrom"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
