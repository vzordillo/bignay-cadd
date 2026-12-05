"""Rebuild reconstructed A:GLN130 (CG, CD, OE1, NE2) to Phenix ideal mt0 rotamer.

Run with phenix.python. Only the four reconstructed distal atoms of A:GLN130
are replaced using ideal Phenix residue geometry anchored on fixed (N, CA, CB).
"""
import argparse
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import iotbx.pdb
import numpy as np
from mmtbx.monomer_library import idealized_aa, server
from mmtbx.rotamer.rotamer_eval import RotamerEval
from mmtbx.validation.clashscore import check_and_add_hydrogen, clashscore
from scitbx.array_family import flex

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bignay_cadd.structure_qc import anchor_basis, phenix_atom_identity as identity


def digest(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rotamer-id", default="mt0")
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)

    h = iotbx.pdb.input(file_name=str(args.model)).construct_hierarchy()
    h.atoms().reset_i_seq()
    atoms = list(h.atoms())
    keys = [identity(a) for a in atoms]
    idx_map = {k: i for i, k in enumerate(keys)}
    xyz = np.array(h.atoms().extract_xyz(), dtype=float)
    orig_xyz = xyz.copy()

    target_key = ("A", "130")
    moving_names = {"CG", "CD", "OE1", "NE2"}
    ag = {
        (c.id, rg.resseq.strip() + rg.icode.strip()): rg.only_atom_group()
        for c in h.only_model().chains()
        for rg in c.residue_groups()
    }[target_key]
    if ag.resname.strip() != "GLN":
        raise ValueError(f"Expected GLN at A:130, got {ag.resname}")

    actual = {a.name.strip(): np.array(a.xyz, dtype=float) for a in ag.atoms()}
    actual_frame = anchor_basis({"CB": actual["CB"], "CA": actual["CA"], "N": actual["N"]})

    mon = server.server()
    ideal = idealized_aa.residue_dict()["gln"].only_model().only_chain().only_residue_group().only_atom_group()
    inames = [a.name.strip() for a in ideal.atoms()]
    ev = RotamerEval(mon_lib_srv=mon, data_version="8000")
    it = mon.rotamer_iterator(
        comp_id="GLN",
        atom_names=ideal.atoms().extract_name(),
        sites_cart=ideal.atoms().extract_xyz(),
        fine_sampling=True,
    )
    matches = []
    for rot, sites in it:
        if rot.id == args.rotamer_id:
            coords = {n: np.array(sites[i], dtype=float) for i, n in enumerate(inames)}
            lf = anchor_basis({"CB": coords["CB"], "CA": coords["CA"], "N": coords["N"]})
            tr = lf @ actual_frame.T
            trial = ag.detached_copy()
            for a in trial.atoms():
                n = a.name.strip()
                if n in moving_names:
                    a.xyz = tuple((coords[n] - coords["CB"]) @ tr + actual["CB"])
            cat = ev.evaluate_residue_2(trial)
            sc = float(ev.evaluate("GLN", ev.chi_angles(trial)))
            matches.append((sc, cat, {n: np.array([a.xyz for a in trial.atoms() if a.name.strip() == n][0], dtype=float) for n in moving_names}))
    if not matches:
        raise ValueError(f"Rotamer {args.rotamer_id!r} not found.")
    matches.sort(reverse=True, key=lambda x: x[0])
    rot_score, category, chosen_xyz = matches[0]

    for n, pos in chosen_xyz.items():
        xyz[idx_map[(*target_key, n)]] = pos
    moving_indices = {idx_map[(*target_key, n)] for n in moving_names}
    fixed_indices = [i for i in range(len(atoms)) if i not in moving_indices]
    if not np.array_equal(xyz[fixed_indices], orig_xyz[fixed_indices]):
        raise ValueError("Unselected coordinate moved.")

    h.atoms().set_xyz(flex.vec3_double(xyz.tolist()))
    val = clashscore(pdb_hierarchy=h, keep_hydrogens=False, do_flips=False, nuclear=False, verbose=False, out=io.StringIO())
    rows = json.loads(val.as_JSON())["flat_results"]
    local_clashes = [
        r for r in rows
        if (r["chain_id"].strip(), r["resseq"].strip() + r["icode"].strip()) == target_key
        or (r["target_chain_id"].strip(), r["target_resseq"].strip() + r["target_icode"].strip()) == target_key
    ]
    hs, _ = check_and_add_hydrogen(pdb_hierarchy=h.deep_copy(), keep_hydrogens=False, do_flips=True, log=io.StringIO())
    flip_lines = [l.strip() for l in hs.splitlines() if l.startswith("USER  MOD") and "A 130 GLN" in l]
    if local_clashes or any("FLIP" in l for l in flip_lines):
        raise ValueError(f"A:GLN130 {args.rotamer_id} failed local checks: clashes={local_clashes}, reduce={flip_lines}")

    candidate = out / "candidate.pdb"
    h.write_pdb_file(file_name=str(candidate), append_end=True)
    saved = iotbx.pdb.input(file_name=str(candidate)).construct_hierarchy()
    saved_map = {identity(a): np.array(a.xyz, dtype=float) for a in saved.atoms()}
    if set(saved_map) != set(idx_map):
        raise ValueError("Atom identities changed on serialization.")
    if any(not np.array_equal(saved_map[keys[i]], orig_xyz[i]) for i in fixed_indices):
        raise ValueError("Fixed coordinates changed during PDB serialization.")

    manifest = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "input": str(args.model),
        "input_sha256": digest(args.model),
        "candidate": str(candidate),
        "candidate_sha256": digest(candidate),
        "target": {"chain": "A", "residue": 130, "resname": "GLN", "moving_atoms": sorted(moving_names)},
        "rotamer_id": args.rotamer_id,
        "rotamer_category": category,
        "rotamer_score": rot_score,
        "local_clashes": len(local_clashes),
        "reduce_note": flip_lines,
        "unselected_atoms_moved": 0,
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
