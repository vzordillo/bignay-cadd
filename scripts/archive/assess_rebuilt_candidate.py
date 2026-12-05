"""Apply recorded rebuilding acceptance checks to independently validated output."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

import gemmi
import numpy as np
from compare_repair_qc import geometry_outliers, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bignay_cadd.structure_qc import (
    check_heavy_atom_contacts,
    parse_molprobity_artifact_checks,
    parse_pdb_atoms,
    parse_sdf_heavy_atoms,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coordinates(path: Path):
    s = gemmi.read_structure(str(path))
    if len(s) != 1:
        raise ValueError("Expected one structural model.")
    result = {}
    segments = []
    for chain in s[0]:
        segments.append(
            {
                "chain": chain.name,
                "residue_count": len(chain),
                "first": str(chain[0].seqid),
                "last": str(chain[-1].seqid),
            }
        )
        for residue in chain:
            for atom in residue:
                key = (chain.name, str(residue.seqid), atom.name)
                if key in result:
                    raise ValueError("Duplicate atom identity.")
                result[key] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
    return result, segments


def raw_deposition_comparison(raw_cif_path: Path, candidate_coords: dict, added: set):
    raw_struct = gemmi.read_structure(str(raw_cif_path))
    if len(raw_struct) != 1:
        raise ValueError("Expected one structural model in raw CIF.")
    raw_receptor = {}
    knt_atoms = []
    for chain in raw_struct[0]:
        if chain.name != "A":
            continue
        for residue in chain:
            if residue.name == "KNT":
                for atom in residue:
                    if not atom.element.is_hydrogen:
                        knt_atoms.append(
                            {
                                "name": atom.name,
                                "element": atom.element.name,
                                "xyz": np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float),
                            }
                        )
                continue
            if residue.het_flag != "A" or not 1 <= residue.seqid.num <= 311:
                continue
            target_chain = "A" if residue.seqid.num <= 222 else "B"
            for atom in residue:
                if atom.element.is_hydrogen:
                    continue
                if atom.altloc not in {"\x00", " ", ".", "?", "A"}:
                    continue
                key = (target_chain, str(residue.seqid), atom.name)
                if key in raw_receptor:
                    raise ValueError(f"Duplicate raw receptor atom {key}")
                raw_receptor[key] = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
    frozen = set(candidate_coords) - added
    if set(raw_receptor) != frozen:
        raise ValueError("Experimental atom set in candidate differs from raw deposition receptor subset.")
    max_raw_disp = max(float(np.linalg.norm(candidate_coords[k] - raw_receptor[k])) for k in frozen)
    return raw_receptor, knt_atoms, max_raw_disp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-record", type=Path, required=True)
    parser.add_argument("--acceptance-record", type=Path, required=True)
    parser.add_argument("--rebuilding-manifest", type=Path, required=True)
    parser.add_argument("--qc-dir", type=Path, required=True)
    parser.add_argument("--baseline-qc-dir", type=Path, required=True)
    parser.add_argument("--raw-cif", type=Path, default=None)
    parser.add_argument("--reference-sdf", type=Path, default=None)
    parser.add_argument("--prepared-artifact", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    prep = json.loads(args.preparation_record.read_text(encoding="utf-8"))
    acceptance = json.loads(args.acceptance_record.read_text(encoding="utf-8"))
    build = json.loads(args.rebuilding_manifest.read_text(encoding="utf-8"))
    run = json.loads((args.qc_dir / "run.json").read_text(encoding="utf-8"))
    if run["status"] != "completed" or not run["input_unchanged"]:
        raise ValueError("Independent validation failed.")

    candidate = Path(build["candidate"])
    if digest(candidate) != build["candidate_sha256"] or digest(candidate) != run["input_sha256"]:
        raise ValueError("Rebuilding and validation candidate hashes differ.")
    original = Path(prep["output"])
    if digest(original) != prep["output_sha256"]:
        raise ValueError("Original draft changed.")

    before, source_segments = coordinates(original)
    after, segments = coordinates(candidate)
    added = {
        (r["working_chain"], r["residue"].split(":")[1], n)
        for r in prep["repair_proposal"]["missing_heavy_atoms"]
        for n in r["atoms"]
    }
    rebuilt_residues = {key[:2] for key in added}
    if set(after) != set(before):
        raise ValueError("Candidate atom identities differ.")
    frozen = set(before) - added
    max_displacement = max(float(np.linalg.norm(after[k] - before[k])) for k in frozen)

    raw_integrity = None
    knt_atoms = []
    max_raw_displacement = 0.0
    if args.raw_cif is not None:
        _, knt_atoms, max_raw_displacement = raw_deposition_comparison(args.raw_cif, after, added)
        raw_integrity = {
            "input": str(args.raw_cif),
            "sha256": digest(args.raw_cif),
            "modeled_experimental_atoms_compared": len(frozen),
            "maximum_displacement_angstrom": max_raw_displacement,
            "lys50_altloc": "A",
        }
    elif args.reference_sdf is not None:
        knt_atoms = parse_sdf_heavy_atoms(args.reference_sdf)

    report = (args.qc_dir / "molprobity.out").read_text(encoding="utf-8")
    mp_log = (args.qc_dir / "molprobity.log").read_text(encoding="utf-8")
    geometry = {
        name: geometry_outliers(report, title, count, added)
        for name, title, count in [
            ("bond_lengths", "Bond lengths", 2),
            ("bond_angles", "Bond angles", 3),
            ("dihedrals", "Dihedral angles", 4),
        ]
    }
    reconstructed_geometry = {
        name: [r for r in rows if r["involves_reconstructed_atom"]]
        for name, rows in geometry.items()
    }
    inherited_geometry = {
        name: [r for r in rows if not r["involves_reconstructed_atom"]]
        for name, rows in geometry.items()
    }

    knt_xyz = np.array([a["xyz"] for a in knt_atoms], dtype=float) if knt_atoms else None

    def nearest_knt_to_residue(chain: str, res_id: str) -> float | None:
        if knt_xyz is None:
            return None
        res_xyz = np.array([xyz for k, xyz in after.items() if k[:2] == (chain, res_id)], dtype=float)
        if len(res_xyz) == 0:
            return None
        d = np.linalg.norm(res_xyz[:, None, :] - knt_xyz[None, :, :], axis=2)
        return round(float(d.min()), 3)

    if knt_xyz is not None:
        for rows in inherited_geometry.values():
            for row in rows:
                dists = []
                for atom_ref in row["atoms"]:
                    coord = after[(atom_ref["chain"], atom_ref["residue"], atom_ref["atom"])]
                    dists.append(float(np.linalg.norm(knt_xyz - coord, axis=1).min()))
                row["nearest_crystal_KNT_heavy_atom_angstrom"] = round(min(dists), 3)

    def all_within(title: str) -> bool:
        section = re.search(
            r"-{5,}\s*" + re.escape(title) + r"\s*-{5,}(.*?)(?=\n\s*-{5,}|\Z)",
            report,
            re.S,
        )
        return bool(section and "All restrained atoms within 4.0 sigma" in section.group(1))

    rota = json.loads((args.qc_dir / "rotalyze.json").read_text(encoding="utf-8"))
    baseline_rota = json.loads((args.baseline_qc_dir / "rotalyze.json").read_text(encoding="utf-8"))
    baseline_metrics = metrics((args.baseline_qc_dir / "molprobity.out").read_text(encoding="utf-8"))
    outliers = []
    for r in rota["flat_results"]:
        if not r["outlier"]:
            continue
        chain = r["chain_id"].strip()
        res_id = r["resseq"].strip() + r["icode"].strip()
        row = {
            "chain": chain,
            "residue": res_id,
            "resname": r["resname"],
            "contains_reconstructed_atoms": (chain, res_id) in rebuilt_residues,
        }
        if knt_xyz is not None:
            row["nearest_crystal_KNT_heavy_atom_angstrom"] = nearest_knt_to_residue(chain, res_id)
        outliers.append(row)

    reconstructed_rotamers = []
    for r in rota["flat_results"]:
        chain = r["chain_id"].strip()
        res_id = r["resseq"].strip() + r["icode"].strip()
        if (chain, res_id) in rebuilt_residues:
            reconstructed_rotamers.append(
                {
                    "chain": chain,
                    "residue": res_id,
                    "resname": r["resname"],
                    "evaluation": r["evaluation"],
                    "score_percent": r["score"],
                }
            )
    reconstructed_rotamers.sort(key=lambda row: (row["chain"], int(re.match(r"^-?\d+", row["residue"]).group(0))))

    baseline_fixed = {
        (r["chain_id"].strip(), r["resseq"].strip() + r["icode"].strip())
        for r in baseline_rota["flat_results"]
        if r["outlier"] and (r["chain_id"].strip(), r["resseq"].strip() + r["icode"].strip()) not in rebuilt_residues
    }
    fixed_outliers = {(r["chain"], r["residue"]) for r in outliers if not r["contains_reconstructed_atoms"]}

    clashes = json.loads((args.qc_dir / "clashscore.json").read_text(encoding="utf-8"))
    new_clashes = []
    fixed_clashes = []
    for row in clashes["flat_results"]:
        a = (row["chain_id"].strip(), row["resseq"].strip() + row["icode"].strip(), row["name"].strip())
        b = (row["target_chain_id"].strip(), row["target_resseq"].strip() + row["target_icode"].strip(), row["target_name"].strip())
        # Conservatively include every QC-generated hydrogen in a reconstructed
        # residue, even if its directly bonded parent is experimentally fixed.
        affects_added = any(k in added or (k[:2] in rebuilt_residues and k[2].startswith(("H", "D"))) for k in [a, b])
        record = {"atom_1": list(a), "atom_2": list(b), "overlap_angstrom": abs(row["overlap"])}
        (new_clashes if affects_added else fixed_clashes).append(record)

    heavy_atoms = parse_pdb_atoms(candidate, include_hydrogens=False)
    heavy_contact_audit = check_heavy_atom_contacts(
        heavy_atoms,
        added,
        reference_atoms=knt_atoms if knt_atoms else None,
        max_vdw_overlap=0.4,
        min_distance=2.5,
    )
    mp_artifacts = parse_molprobity_artifact_checks(report, mp_log)

    h_audit_path = args.qc_dir / "hydrogen_audit.json"
    if h_audit_path.is_file():
        h_audit = json.loads(h_audit_path.read_text(encoding="utf-8"))
        h_audit_ok = h_audit.get("anomaly_count") == 0 and h_audit.get("model_sha256") == run["input_sha256"]
    else:
        h_audit = {"status": "missing", "expected_path": str(h_audit_path), "anomaly_count": None, "anomalies": []}
        h_audit_ok = False

    m = metrics(report)
    checks = {
        "experimental_coordinates_unchanged": max_displacement == 0.0 and max_raw_displacement == 0.0 and len(frozen) == 2217,
        "same_atom_identities_and_segments": segments == source_segments and len(after) == 2315,
        "finite_coordinates": bool(np.isfinite(np.array(list(after.values()))).all()),
        "no_reconstructed_bond_length_outliers": not reconstructed_geometry["bond_lengths"],
        "no_reconstructed_bond_angle_outliers": not reconstructed_geometry["bond_angles"],
        "no_reconstructed_dihedral_outliers": not reconstructed_geometry["dihedrals"],
        "no_reported_chirality_outliers": all_within("Chiral volumes"),
        "no_reported_planarity_outliers": all_within("Planar groups"),
        "no_reconstructed_rotamer_outliers": not any(r["contains_reconstructed_atoms"] for r in outliers),
        "unchanged_inherited_rotamer_outlier_set": baseline_fixed == fixed_outliers,
        "no_serious_clashes_involving_reconstructed_atoms_or_hydrogens": not new_clashes,
        "no_chemical_graph_heavy_atom_collisions": heavy_contact_audit["collision_count"] == 0,
        "no_spurious_phenix_misc_bonds": (
            mp_artifacts["misc_bond_count"] == 0
            and mp_artifacts["additional_bonds_simple"] == 0
            and mp_artifacts["custom_bonds_simple"] == 0
        ),
        "min_nonbonded_distance_acceptable": mp_artifacts["min_nonbonded_distance_angstrom"] >= 2.2,
        "complete_reduce_hydrogens": h_audit_ok,
        "clashscore_not_worse_than_all98_baseline": m["clashscore"] <= baseline_metrics["clashscore"],
        "no_ramachandran_outliers": m["ramachandran_outliers_percent"] == 0.0,
    }
    accepted = all(checks.values())
    result = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": (
            "acceptable_heavy_atom_draft_for_next_preparation_stage_with_inherited_findings"
            if accepted
            else "not_accepted; failed_rebuilding_checks"
        ),
        "not_docking_ready": True,
        "acceptance_record": str(args.acceptance_record),
        "acceptance_sha256": digest(args.acceptance_record),
        "candidate": str(candidate),
        "candidate_sha256": digest(candidate),
        "rebuilding_manifest": str(args.rebuilding_manifest),
        "rebuilding_manifest_sha256": digest(args.rebuilding_manifest),
        "qc_manifest": str(args.qc_dir / "run.json"),
        "qc_manifest_sha256": digest(args.qc_dir / "run.json"),
        "metrics": m,
        "checks": checks,
        "experimental_atom_count": len(frozen),
        "maximum_experimental_atom_displacement_angstrom": max_displacement,
        "reconstructed_geometry_outliers": reconstructed_geometry,
        "inherited_geometry_outliers": inherited_geometry,
        "rotamer_outliers": outliers,
        "reconstruction_related_clashes": new_clashes,
        "fixed_region_clashes": fixed_clashes,
        "heavy_atom_contact_audit": heavy_contact_audit,
        "molprobity_artifact_checks": mp_artifacts,
        "reduce_hydrogen_audit": h_audit,
        "reconstructed_residue_rotamers": reconstructed_rotamers,
        "clash_classification": (
            "Any added heavy atom or any QC-generated H/D in a partially reconstructed "
            "residue is classified as reconstruction-related; conservative rule."
        ),
        "limitations": [
            "No new experimental support for modeled side chains is created by passing geometry checks.",
            "Inherited experimental conformation outliers require contextual review, especially in the pocket.",
            "Final protonation, artificial termini, water/sodium policy and docking validation remain unresolved.",
            "QC hydrogens are generated for validation and are not the final prepared protonation model.",
        ],
    }
    if raw_integrity is not None:
        result["raw_deposition_integrity"] = raw_integrity
    if accepted and args.prepared_artifact is not None:
        result["prepared_artifact"] = str(args.prepared_artifact)
        result["prepared_artifact_sha256"] = digest(candidate)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "metrics": m,
                "failed_checks": [k for k, v in checks.items() if not v],
                "reconstruction_related_clashes": new_clashes,
                "heavy_atom_collisions": heavy_contact_audit["collision_count"],
                "molprobity_artifact_checks": mp_artifacts,
                "reduce_h_anomalies": h_audit.get("anomaly_count"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
