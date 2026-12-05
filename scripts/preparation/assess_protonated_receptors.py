"""Assess post-protonation dry and hydrated 6RZ4 receptors against raw deposition and MolProbity QC."""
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "archive"))
from compare_repair_qc import geometry_outliers, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bignay_cadd.structure_qc import (
    check_heavy_atom_contacts,
    parse_molprobity_artifact_checks,
    parse_pdb_atoms,
    parse_sdf_heavy_atoms,
)


def digest(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.

    Returns:
        Computed result.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_reference(raw_cif: Path):
    """Extract experimental heavy-atom and water coordinates from raw `6RZ4.cif`.

    Args:
        raw_cif: Input `raw_cif` value.
    """
    struct = gemmi.read_structure(str(raw_cif))
    receptor = {}
    waters = {}
    for chain in struct[0]:
        if chain.name != "A":
            continue
        for res in chain:
            if res.name == "HOH" and res.seqid.num in {2106, 2111}:
                o_atoms = [a for a in res if not a.element.is_hydrogen]
                waters[("W", str(res.seqid.num), "O")] = np.array(
                    [o_atoms[0].pos.x, o_atoms[0].pos.y, o_atoms[0].pos.z], dtype=float
                )
            elif res.het_flag == "A" and 1 <= res.seqid.num <= 311:
                tc = "A" if res.seqid.num <= 222 else "B"
                for atom in res:
                    if atom.element.is_hydrogen:
                        continue
                    if atom.altloc not in {"\x00", " ", ".", "?", "A"}:
                        continue
                    receptor[(tc, str(res.seqid), atom.name)] = np.array(
                        [atom.pos.x, atom.pos.y, atom.pos.z], dtype=float
                    )
    return receptor, waters


def assess_single(
    label: str,
    model_path: Path,
    qc_dir: Path,
    raw_exp: dict,
    raw_waters: dict,
    added_sidechain: set,
    knt_atoms: list,
    decisions: dict,
    prepared_copy: Path | None,
):
    """Evaluate a protonated receptor model against raw deposition coordinates and MolProbity QC.

    Args:
        label: Input `label` value.
        model_path: Input `model_path` value.
        qc_dir: Input `qc_dir` value.
        raw_exp: Input `raw_exp` value.
        raw_waters: Input `raw_waters` value.
        added_sidechain: Input `added_sidechain` value.
        knt_atoms: Input `knt_atoms` value.
        decisions: Input `decisions` value.
        prepared_copy: Input `prepared_copy` value.
    """
    run = json.loads((qc_dir / "run.json").read_text(encoding="utf-8"))
    if run["status"] != "completed" or not run["input_unchanged"] or not run.get("keep_hydrogens"):
        raise ValueError(f"Invalid keep_hydrogens QC execution in {qc_dir}")
    if digest(model_path) != run["input_sha256"]:
        raise ValueError(f"Model SHA-256 mismatch for {label}")

    struct = gemmi.read_structure(str(model_path))
    heavy_map = {}
    res_atoms = {}
    water_o_map = {}
    for chain in struct[0]:
        for res in chain:
            if res.name == "HOH":
                for atom in res:
                    if not atom.element.is_hydrogen:
                        water_o_map[(chain.name, str(res.seqid), atom.name)] = np.array(
                            [atom.pos.x, atom.pos.y, atom.pos.z], dtype=float
                        )
                continue
            rkey = (chain.name, str(res.seqid))
            res_atoms[rkey] = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float) for a in res}
            for atom in res:
                if not atom.element.is_hydrogen:
                    heavy_map[(chain.name, str(res.seqid), atom.name)] = np.array(
                        [atom.pos.x, atom.pos.y, atom.pos.z], dtype=float
                    )

    oxt_keys = {("A", "222", "OXT"), ("B", "300", "OXT")}
    frozen_exp = set(heavy_map) - added_sidechain - oxt_keys
    if frozen_exp != set(raw_exp) or len(frozen_exp) != 2217:
        raise ValueError(f"Experimental heavy-atom set mismatch for {label}")
    max_exp_disp = max(float(np.linalg.norm(heavy_map[k] - raw_exp[k])) for k in raw_exp)

    if label == "waters":
        if set(water_o_map) != set(raw_waters):
            raise ValueError("Bridging water oxygen identities differ from raw CIF.")
        max_water_o_disp = max(float(np.linalg.norm(water_o_map[k] - raw_waters[k])) for k in raw_waters)
    else:
        max_water_o_disp = 0.0

    report = (qc_dir / "molprobity.out").read_text(encoding="utf-8")
    mp_log = (qc_dir / "molprobity.log").read_text(encoding="utf-8")
    m = metrics(report)
    mp_artifacts = parse_molprobity_artifact_checks(report, mp_log)

    def all_within(title: str) -> bool:
        section = re.search(r"-{5,}\s*" + re.escape(title) + r"\s*-{5,}(.*?)(?=\n\s*-{5,}|\Z)", report, re.S)
        return bool(section and "All restrained atoms within 4.0 sigma" in section.group(1))

    rebuilt_plus_oxt = added_sidechain | oxt_keys
    geometry = {
        name: geometry_outliers(report, title, count, rebuilt_plus_oxt)
        for name, title, count in [
            ("bond_lengths", "Bond lengths", 2),
            ("bond_angles", "Bond angles", 3),
            ("dihedrals", "Dihedral angles", 4),
        ]
    }
    no_nqh_flips = "No backwards Asn/Gln/His sidechains found." in report

    # Heavy-atom contact check on protein only (exclude HOH for standard AA graph check)
    all_parsed = parse_pdb_atoms(model_path, include_hydrogens=False)
    protein_parsed = [a for a in all_parsed if a["resname"] != "HOH"]
    heavy_contact_audit = check_heavy_atom_contacts(
        protein_parsed,
        rebuilt_plus_oxt,
        reference_atoms=knt_atoms,
        max_vdw_overlap=0.4,
        min_distance=2.5,
    )

    rota = json.loads((qc_dir / "rotalyze.json").read_text(encoding="utf-8"))
    rebuilt_res = {k[:2] for k in added_sidechain}
    rotamer_outliers = [
        {
            "chain": r["chain_id"].strip(),
            "residue": r["resseq"].strip() + r["icode"].strip(),
            "resname": r["resname"],
            "contains_reconstructed_atoms": (r["chain_id"].strip(), r["resseq"].strip() + r["icode"].strip()) in rebuilt_res,
        }
        for r in rota["flat_results"]
        if r["outlier"]
    ]

    clashes = json.loads((qc_dir / "clashscore.json").read_text(encoding="utf-8"))
    clash_list = [
        {
            "atom_1": [row["chain_id"].strip(), row["resseq"].strip() + row["icode"].strip(), row["name"].strip()],
            "atom_2": [row["target_chain_id"].strip(), row["target_resseq"].strip() + row["target_icode"].strip(), row["target_name"].strip()],
            "overlap_angstrom": abs(row["overlap"]),
        }
        for row in clashes["flat_results"]
    ]
    affected_clashes = [
        c for c in clash_list
        if tuple(c["atom_1"][:2]) in rebuilt_res
        or tuple(c["atom_2"][:2]) in rebuilt_res
        or "OXT" in (c["atom_1"][2], c["atom_2"][2])
        or "W" in (c["atom_1"][0], c["atom_2"][0])
        or ("A", "69") in (tuple(c["atom_1"][:2]), tuple(c["atom_2"][:2]))
    ]

    variants_cfg = decisions["protonation_policy_ph_7_4"]["openmm_variants"]
    his_ok = all(
        ("HD1" in res_atoms[(ch, ri)]) == (var == "HID")
        and ("HE2" in res_atoms[(ch, ri)]) == (var == "HIE")
        for k_str, var in variants_cfg.items()
        if var in {"HID", "HIE"}
        for ch, ri in [k_str.split(":")]
    )
    prot_ok = (
        his_ok
        and all("HG" not in res_atoms[(ch, ri)] for ch, ri in [("A", "14"), ("A", "96"), ("A", "173"), ("B", "267")])
        and ("HD2" in res_atoms[("A", "69")] and "HD1" not in res_atoms[("A", "69")])
        and ("HD1" not in res_atoms[("B", "291")] and "HD2" not in res_atoms[("B", "291")])
        and ("HE1" not in res_atoms[("A", "175")] and "HE2" not in res_atoms[("A", "175")])
        and ("OXT" in res_atoms[("A", "222")] and "OXT" in res_atoms[("B", "300")])
    )

    # Documented bond-length exceptions: 8 non-disulfide CYS SG-HG (1.34 A vs mon_lib 1.20 A) + fixed A:ASP69 CG-OD2 (1.24 A vs ASH 1.33 A)
    unexpected_bond_lengths = [
        row for row in geometry["bond_lengths"]
        if not (
            (len({a["atom"] for a in row["atoms"]} & {"SG", "HG"}) == 2 and row["atoms"][0]["resname"] == "CYS")
            or (
                row["atoms"][0]["chain"] == "A"
                and row["atoms"][0]["residue"] == "69"
                and {a["atom"] for a in row["atoms"]} == {"CG", "OD2"}
            )
        )
    ]

    checks = {
        "experimental_coordinates_unchanged": max_exp_disp == 0.0 and max_water_o_disp == 0.0,
        "protonation_and_termini_verified": prot_ok,
        "no_nqh_flip_warnings": no_nqh_flips,
        "no_unexpected_bond_length_outliers": not unexpected_bond_lengths,
        "no_reconstructed_or_oxt_bond_angle_outliers": not [r for r in geometry["bond_angles"] if r["involves_reconstructed_atom"]],
        "no_dihedral_outliers": all_within("Dihedral angles"),
        "no_chirality_outliers": all_within("Chiral volumes"),
        "no_planarity_outliers": all_within("Planar groups"),
        "no_reconstructed_rotamer_outliers": not any(r["contains_reconstructed_atoms"] for r in rotamer_outliers),
        "no_reconstructed_oxt_asp69_or_water_clashes": not affected_clashes,
        "no_chemical_graph_heavy_atom_collisions": heavy_contact_audit["collision_count"] == 0,
        "no_spurious_phenix_misc_bonds": (
            mp_artifacts["misc_bond_count"] == 0
            and mp_artifacts["additional_bonds_simple"] == 0
            and mp_artifacts["custom_bonds_simple"] == 0
        ),
        "no_ramachandran_outliers": m["ramachandran_outliers_percent"] == 0.0,
    }

    summary = {
        "status": "accepted_all_atom_protonated_model_for_pdbqt_conversion" if all(checks.values()) else "rejected",
        "source_pdb": str(model_path),
        "source_sha256": digest(model_path),
        "qc_manifest": str(qc_dir / "run.json"),
        "qc_manifest_sha256": digest(qc_dir / "run.json"),
        "metrics": m,
        "checks": checks,
        "max_experimental_displacement_angstrom": max_exp_disp,
        "max_water_oxygen_displacement_angstrom": max_water_o_disp,
        "molprobity_artifact_checks": mp_artifacts,
        "documented_bond_length_exceptions": geometry["bond_lengths"],
        "inherited_bond_angle_outliers": geometry["bond_angles"],
        "rotamer_outliers": rotamer_outliers,
        "all_atom_clashes": clash_list,
        "heavy_atom_collision_count": heavy_contact_audit["collision_count"],
        "global_min_reconstructed_heavy_distance_angstrom": heavy_contact_audit["global_min_target_distance_angstrom"],
    }
    if all(checks.values()) and prepared_copy is not None:
        summary["prepared_artifact"] = str(prepared_copy)
        summary["prepared_artifact_sha256"] = digest(model_path)
    return summary


def main():
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-record", type=Path, required=True)
    parser.add_argument("--decisions-record", type=Path, required=True)
    parser.add_argument("--protonation-manifest", type=Path, required=True)
    parser.add_argument("--dry-qc-dir", type=Path, required=True)
    parser.add_argument("--waters-qc-dir", type=Path, required=True)
    parser.add_argument("--raw-cif", type=Path, required=True)
    parser.add_argument("--reference-sdf", type=Path, required=True)
    parser.add_argument("--dry-prepared-artifact", type=Path, default=None)
    parser.add_argument("--waters-prepared-artifact", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    prep = json.loads(args.preparation_record.read_text(encoding="utf-8"))
    decisions = json.loads(args.decisions_record.read_text(encoding="utf-8"))
    manifest = json.loads(args.protonation_manifest.read_text(encoding="utf-8"))
    added_sidechain = {
        (r["working_chain"], r["residue"].split(":")[1], name)
        for r in prep["repair_proposal"]["missing_heavy_atoms"]
        for name in r["atoms"]
    }
    raw_exp, raw_waters = raw_reference(args.raw_cif)
    knt_atoms = parse_sdf_heavy_atoms(args.reference_sdf)

    dry_res = assess_single(
        "dry",
        Path(manifest["outputs"]["dry_protonated_pdb"]),
        args.dry_qc_dir,
        raw_exp,
        raw_waters,
        added_sidechain,
        knt_atoms,
        decisions,
        args.dry_prepared_artifact,
    )
    waters_res = assess_single(
        "waters",
        Path(manifest["outputs"]["waters_protonated_pdb"]),
        args.waters_qc_dir,
        raw_exp,
        raw_waters,
        added_sidechain,
        knt_atoms,
        decisions,
        args.waters_prepared_artifact,
    )

    overall_ok = (
        dry_res["status"] == "accepted_all_atom_protonated_model_for_pdbqt_conversion"
        and waters_res["status"] == "accepted_all_atom_protonated_model_for_pdbqt_conversion"
    )
    payload = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": "accepted_all_atom_protonated_receptors_pending_pdbqt_and_redocking" if overall_ok else "not_accepted",
        "decisions_record": str(args.decisions_record),
        "decisions_sha256": digest(args.decisions_record),
        "protonation_manifest": str(args.protonation_manifest),
        "protonation_manifest_sha256": digest(args.protonation_manifest),
        "models": {"dry": dry_res, "waters": waters_res},
        "remaining_blocker_for_pdbqt": (
            "Installed meeko 0.6.0-pyhd8ed1ab_0 is missing meeko/data/params/ (ad4_types); "
            "resolve Meeko packaging/upgrade before PDBQT generation and redocking."
        ),
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {
                "status": payload["status"],
                "dry_failed": [k for k, v in dry_res["checks"].items() if not v],
                "waters_failed": [k for k, v in waters_res["checks"].items() if not v],
                "dry_metrics": dry_res["metrics"],
                "waters_metrics": waters_res["metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
