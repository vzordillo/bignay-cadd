"""Run Reduce hydrogen placement via Phenix and audit per-residue H counts."""
import argparse
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import iotbx.pdb
import numpy as np
from mmtbx.validation.clashscore import check_and_add_hydrogen

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bignay_cadd.structure_qc import audit_reduce_hydrogen_counts


def hierarchy_to_atoms(hierarchy):
    """Convert an iotbx PDB hierarchy into normalized atom coordinate dictionaries.

    Args:
        hierarchy: Input `hierarchy` value.
    """
    atoms = []
    for chain in hierarchy.only_model().chains():
        for rg in chain.residue_groups():
            ag = rg.only_atom_group()
            resseq_str = rg.resseq.strip()
            icode = rg.icode.strip()
            res_id = f"{resseq_str}{icode}"
            for atom in ag.atoms():
                name = atom.name.strip()
                raw_elem = atom.element.strip()
                element = raw_elem[0].upper() + raw_elem[1:].lower() if len(raw_elem) > 1 else raw_elem.upper()
                atoms.append(
                    {
                        "chain": chain.id,
                        "resseq": int(resseq_str),
                        "resseq_str": resseq_str,
                        "icode": icode,
                        "res_id": res_id,
                        "resname": ag.resname.strip(),
                        "name": name,
                        "element": element,
                        "is_hydrogen": element in {"H", "D"},
                        "xyz": np.array(atom.xyz, dtype=float),
                        "key": (chain.id, res_id, name),
                    }
                )
    return atoms


def main():
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model_path = args.model.resolve()
    hs, _ = check_and_add_hydrogen(
        file_name=str(model_path),
        keep_hydrogens=False,
        do_flips=False,
        log=io.StringIO(),
    )
    hierarchy = iotbx.pdb.input(lines=hs, source_info="reduce_hydrogen_audit").construct_hierarchy()
    audit = audit_reduce_hydrogen_counts(hierarchy_to_atoms(hierarchy))
    payload = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "model": str(model_path),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "hydrogen_policy": {"keep_hydrogens": False, "do_flips": False},
        **audit,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"total_residues": audit["total_residues"], "anomaly_count": audit["anomaly_count"]}))


if __name__ == "__main__":
    main()
