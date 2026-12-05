"""Export and validate Meeko PDBQTs for the dry primary and bridging-water 6RZ4 receptors."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import gemmi
import meeko
from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.

    Returns:
        Computed result.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_pdbqt_atoms(pdbqt_text: str) -> list[dict]:
    """Parse ATOM/HETATM records from a PDBQT string."""
    atoms: list[dict] = []
    for line in pdbqt_text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21].strip()
        res_id = line[22:27].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        charge = float(line[70:76])
        ad4_type = line[77:79].strip()
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(charge)):
            raise ValueError(f"Non-finite coordinate or charge in PDBQT line: {line}")
        if not ad4_type:
            raise ValueError(f"Missing AD4 atom type in PDBQT line: {line}")
        atoms.append(
            {
                "name": atom_name,
                "resname": resname,
                "chain": chain,
                "res_id": res_id,
                "xyz": np.array([x, y, z], dtype=float),
                "charge": charge,
                "ad4_type": ad4_type,
                "is_hydrogen": ad4_type in {"H", "HD"},
            }
        )
    return atoms


def load_raw_experimental_coords(raw_cif: Path) -> tuple[dict[tuple[str, str, str], np.ndarray], dict[tuple[str, str, str], np.ndarray]]:
    """Load deposited 6RZ4 experimental receptor heavy-atom and bridging-water oxygen coordinates."""
    struct = gemmi.read_structure(str(raw_cif))
    receptor: dict[tuple[str, str, str], np.ndarray] = {}
    waters: dict[tuple[str, str, str], np.ndarray] = {}
    for chain in struct[0]:
        if chain.name != "A":
            continue
        for res in chain:
            if res.name == "HOH" and res.seqid.num in {2106, 2111}:
                o_atoms = [a for a in res if not a.element.is_hydrogen]
                waters[("W", str(res.seqid.num), o_atoms[0].name)] = np.array(
                    [o_atoms[0].pos.x, o_atoms[0].pos.y, o_atoms[0].pos.z], dtype=float
                )
            elif res.het_flag == "A" and 1 <= res.seqid.num <= 311:
                target_chain = "A" if res.seqid.num <= 222 else "B"
                for atom in res:
                    if atom.element.is_hydrogen:
                        continue
                    if atom.altloc not in {"\x00", " ", ".", "?", "A"}:
                        continue
                    receptor[(target_chain, str(res.seqid), atom.name)] = np.array(
                        [atom.pos.x, atom.pos.y, atom.pos.z], dtype=float
                    )
    return receptor, waters


def load_qc_pdb_coords(qc_pdb: Path) -> tuple[dict[tuple[str, str, str], np.ndarray], dict[tuple[str, str, str], np.ndarray]]:
    """Load heavy and hydrogen coordinates keyed by (chain, res_id, atom_name) from QC PDB."""
    struct = gemmi.read_structure(str(qc_pdb))
    heavy: dict[tuple[str, str, str], np.ndarray] = {}
    hydrogens: dict[tuple[str, str, str], np.ndarray] = {}
    for chain in struct[0]:
        for res in chain:
            for atom in res:
                key = (chain.name, str(res.seqid), atom.name)
                xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                if atom.element.is_hydrogen:
                    hydrogens[key] = xyz
                else:
                    heavy[key] = xyz
    return heavy, hydrogens


def _min_distance_to_set(target_xyz: np.ndarray, candidates: list[np.ndarray]) -> float:
    return min(float(np.linalg.norm(target_xyz - cand)) for cand in candidates)


def export_single_receptor(
    label: str,
    qc_pdb: Path,
    out_pdbqt: Path,
    decisions: dict,
    raw_exp: dict[tuple[str, str, str], np.ndarray],
    raw_waters: dict[tuple[str, str, str], np.ndarray],
) -> dict:
    """Export a protonated receptor PDB model to Meeko PDBQT and verify zero coordinate drift.

    Args:
        label: Input `label` value.
        qc_pdb: Input `qc_pdb` value.
        out_pdbqt: Input `out_pdbqt` value.
        decisions: Input `decisions` value.
        raw_exp: Input `raw_exp` value.
        raw_waters: Input `raw_waters` value.

    Returns:
        Computed result.
    """
    if out_pdbqt.exists():
        raise FileExistsError(f"Refusing to overwrite existing receptor PDBQT: {out_pdbqt}")

    openmm_variants = dict(decisions["protonation_policy_ph_7_4"]["openmm_variants"])
    templates = ResidueChemTemplates.create_from_defaults()
    mk_prep = MoleculePreparation()
    pdb_string = qc_pdb.read_text(encoding="utf-8")

    polymer = Polymer.from_pdb_string(
        pdb_string,
        chem_templates=templates,
        mk_prep=mk_prep,
        set_template=openmm_variants,
        allow_bad_res=False,
    )
    ignored = polymer.get_ignored_monomers()
    valid = polymer.get_valid_monomers()
    if ignored:
        raise ValueError(f"Meeko ignored residues in {label}: {ignored}")

    rigid_pdbqt, flex_dict = PDBQTWriterLegacy.write_from_polymer(polymer)
    if flex_dict:
        raise ValueError(f"Unexpected flexible receptor sections in rigid {label} export: {list(flex_dict)}")

    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    with out_pdbqt.open("x", encoding="utf-8") as handle:
        handle.write(rigid_pdbqt)

    # Audit generated PDBQT
    atoms = parse_pdbqt_atoms(rigid_pdbqt)
    heavy_atoms = [a for a in atoms if not a["is_hydrogen"]]
    polar_hs = [a for a in atoms if a["ad4_type"] == "HD"]
    nonpolar_hs = [a for a in atoms if a["ad4_type"] == "H"]
    if nonpolar_hs:
        raise ValueError(f"Unexpected unmerged nonpolar H count in {label}: {len(nonpolar_hs)}")

    expected_valid = 288 if label == "dry" else 290
    expected_heavy = 2317 if label == "dry" else 2319
    if len(valid) != expected_valid:
        raise ValueError(f"Expected {expected_valid} valid residues in {label}, got {len(valid)}")
    if len(heavy_atoms) != expected_heavy:
        raise ValueError(f"Expected {expected_heavy} heavy atoms in {label}, got {len(heavy_atoms)}")

    qc_heavy, qc_hs = load_qc_pdb_coords(qc_pdb)

    # Per-residue multiset heavy-atom coordinate verification (allows symmetric C-term O/OXT and HOH O->OW)
    qc_by_res: dict[tuple[str, str], list[np.ndarray]] = {}
    for (ch, ri, _), xyz in qc_heavy.items():
        qc_by_res.setdefault((ch, ri), []).append(xyz)
    qt_by_res: dict[tuple[str, str], list[np.ndarray]] = {}
    qt_by_key: dict[tuple[str, str, str], dict] = {}
    res_atoms: dict[tuple[str, str], dict[str, dict]] = {}
    for a in atoms:
        rkey = (a["chain"], a["res_id"])
        qt_by_key[(a["chain"], a["res_id"], a["name"])] = a
        res_atoms.setdefault(rkey, {})[a["name"]] = a
        if not a["is_hydrogen"]:
            qt_by_res.setdefault(rkey, []).append(a["xyz"])

    if set(qc_by_res) != set(qt_by_res):
        raise ValueError(f"Residue set mismatch between QC PDB and PDBQT for {label}")

    max_heavy_drift_vs_qc = 0.0
    for rkey, q_list in qc_by_res.items():
        p_list = qt_by_res[rkey]
        if len(q_list) != len(p_list):
            raise ValueError(f"Heavy atom count mismatch in residue {rkey} of {label}")
        for xyz in q_list:
            max_heavy_drift_vs_qc = max(max_heavy_drift_vs_qc, _min_distance_to_set(xyz, p_list))

    # Experimental coordinates check against raw 6RZ4.cif (using per-residue match for symmetric C-term B:300 O/OXT)
    max_exp_drift_vs_cif = 0.0
    name_mapped_swaps: list[str] = []
    for (ch, ri, aname), exp_xyz in raw_exp.items():
        if (ch, ri, aname) in qt_by_key:
            d = float(np.linalg.norm(qt_by_key[(ch, ri, aname)]["xyz"] - exp_xyz))
            if d > 0.001:
                # Check symmetric carboxylate swap (C-term O / OXT)
                d_set = _min_distance_to_set(exp_xyz, qt_by_res[(ch, ri)])
                max_exp_drift_vs_cif = max(max_exp_drift_vs_cif, d_set)
                name_mapped_swaps.append(f"{ch}:{ri}.{aname}")
            else:
                max_exp_drift_vs_cif = max(max_exp_drift_vs_cif, d)
        else:
            d_set = _min_distance_to_set(exp_xyz, qt_by_res[(ch, ri)])
            max_exp_drift_vs_cif = max(max_exp_drift_vs_cif, d_set)
            name_mapped_swaps.append(f"{ch}:{ri}.{aname}")

    # Template & protonation audits
    cyx_keys = [("A", "14"), ("A", "96"), ("A", "173"), ("B", "267")]
    hid_keys = [("A", "15"), ("A", "185"), ("B", "250"), ("B", "261")]
    hie_keys = [("A", "53"), ("A", "85"), ("A", "190"), ("B", "228"), ("B", "256"), ("B", "258")]

    cyx_ok = all(
        res_atoms[k]["SG"]["ad4_type"] == "SA" and "HG" not in res_atoms[k]
        for k in cyx_keys
    )
    free_cys_keys = [("A", "72"), ("A", "74"), ("A", "109"), ("A", "122"), ("A", "144"), ("A", "208"), ("B", "288"), ("B", "289")]
    free_cys_ok = all(
        res_atoms[k]["SG"]["ad4_type"] == "SA" and "HG" in res_atoms[k] and res_atoms[k]["HG"]["ad4_type"] == "HD"
        for k in free_cys_keys
    )
    ash69 = res_atoms[("A", "69")]
    ash69_hd2_drift = float(np.linalg.norm(ash69["HD2"]["xyz"] - qc_hs[("A", "69", "HD2")]))
    ash69_ok = (
        ash69["OD1"]["ad4_type"] == "OA"
        and ash69["OD2"]["ad4_type"] == "OA"
        and ash69["HD2"]["ad4_type"] == "HD"
        and ash69_hd2_drift <= 0.001
        and "HD2" not in res_atoms[("B", "291")]
    )
    hid_ok = all(
        res_atoms[k]["ND1"]["ad4_type"] == "N"
        and res_atoms[k]["HD1"]["ad4_type"] == "HD"
        and res_atoms[k]["NE2"]["ad4_type"] == "NA"
        and "HE2" not in res_atoms[k]
        for k in hid_keys
    )
    hie_ok = all(
        res_atoms[k]["ND1"]["ad4_type"] == "NA"
        and "HD1" not in res_atoms[k]
        and res_atoms[k]["NE2"]["ad4_type"] == "N"
        and res_atoms[k]["HE2"]["ad4_type"] == "HD"
        for k in hie_keys
    )
    termini_ok = (
        sum(1 for an, a in res_atoms[("A", "11")].items() if an.startswith("H") and an != "HG" and a["ad4_type"] == "HD") == 3
        and sum(1 for an, a in res_atoms[("B", "225")].items() if an.startswith("H") and a["ad4_type"] == "HD") == 3
        and res_atoms[("A", "222")]["O"]["ad4_type"] == "OA"
        and res_atoms[("A", "222")]["OXT"]["ad4_type"] == "OA"
        and res_atoms[("B", "300")]["O"]["ad4_type"] == "OA"
        and res_atoms[("B", "300")]["OXT"]["ad4_type"] == "OA"
    )

    water_checks = {"applicable": label == "waters"}
    if label == "waters":
        max_w_o_drift = 0.0
        max_w_h_drift = 0.0
        water_ok = True
        for wkey in [("W", "2106"), ("W", "2111")]:
            w_atoms = res_atoms[wkey]
            if not (w_atoms["OW"]["ad4_type"] == "OA" and w_atoms["HW1"]["ad4_type"] == "HD" and w_atoms["HW2"]["ad4_type"] == "HD"):
                water_ok = False
            max_w_o_drift = max(max_w_o_drift, float(np.linalg.norm(w_atoms["OW"]["xyz"] - raw_waters[(wkey[0], wkey[1], "O")])))
            qc_w_hs = [qc_hs[(wkey[0], wkey[1], "H1")], qc_hs[(wkey[0], wkey[1], "H2")]]
            for hw in ("HW1", "HW2"):
                max_w_h_drift = max(max_w_h_drift, _min_distance_to_set(w_atoms[hw]["xyz"], qc_w_hs))
        water_checks.update(
            {
                "water_types_ok": water_ok,
                "max_water_o_drift_vs_cif_angstrom": round(max_w_o_drift, 6),
                "max_water_h_drift_vs_qc_angstrom": round(max_w_h_drift, 6),
            }
        )
    else:
        max_w_o_drift = 0.0
        max_w_h_drift = 0.0

    ad4_type_counts = dict(sorted(Counter(a["ad4_type"] for a in atoms).items()))
    net_charge = round(sum(a["charge"] for a in atoms), 4)

    checks = {
        "zero_ignored_monomers": len(ignored) == 0,
        "rigid_only_zero_flex_blocks": len(flex_dict) == 0,
        "valid_residue_count_exact": len(valid) == expected_valid,
        "heavy_atom_count_exact": len(heavy_atoms) == expected_heavy,
        "zero_nonpolar_unmerged_hydrogens": len(nonpolar_hs) == 0,
        "max_heavy_drift_vs_qc_le_0_001": max_heavy_drift_vs_qc <= 0.001,
        "max_exp_drift_vs_cif_le_0_001": max_exp_drift_vs_cif <= 0.001,
        "cyx_disulfides_sa_no_hg": cyx_ok,
        "free_cys_thiol_sa_plus_hd": free_cys_ok,
        "ash69_hd2_preserved": ash69_ok,
        "hid_4_tautomers_verified": hid_ok,
        "hie_6_tautomers_verified": hie_ok,
        "termini_nh3_and_coo_verified": termini_ok,
        "bridging_waters_verified": True if label == "dry" else (water_checks["water_types_ok"] and max_w_o_drift <= 0.001 and max_w_h_drift <= 0.001),
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise AssertionError(f"PDBQT validation failed for {label}: {failed}")

    return {
        "label": label,
        "input_qc_pdb": str(qc_pdb.relative_to(ROOT)),
        "input_qc_pdb_sha256": sha256_file(qc_pdb),
        "output_pdbqt": str(out_pdbqt.relative_to(ROOT)),
        "output_pdbqt_sha256": sha256_file(out_pdbqt),
        "valid_residue_count": len(valid),
        "ignored_monomer_count": len(ignored),
        "total_pdbqt_atoms": len(atoms),
        "heavy_atom_count": len(heavy_atoms),
        "polar_hydrogen_count": len(polar_hs),
        "ad4_type_counts": ad4_type_counts,
        "net_gasteiger_template_charge": net_charge,
        "template_assignments": {
            "A:11": polymer.monomers["A:11"].residue_template_key,
            "A:222": polymer.monomers["A:222"].residue_template_key,
            "B:225": polymer.monomers["B:225"].residue_template_key,
            "B:300": polymer.monomers["B:300"].residue_template_key,
            **{k: polymer.monomers[k].residue_template_key for k in sorted(openmm_variants)},
        },
        "max_heavy_coord_drift_vs_qc_pdb_angstrom": round(max_heavy_drift_vs_qc, 6),
        "max_exp_coord_drift_vs_6rz4_cif_angstrom": round(max_exp_drift_vs_cif, 6),
        "ash69_hd2_coord_drift_vs_qc_pdb_angstrom": round(ash69_hd2_drift, 6),
        "symmetric_carboxylate_name_swaps_with_identical_coords": name_mapped_swaps,
        "water_checks": water_checks,
        "checks": checks,
    }


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decisions",
        type=Path,
        default=ROOT / "records" / "validation" / "receptor_6rz4_protonation_policy.json",
    )
    parser.add_argument(
        "--raw-cif",
        type=Path,
        default=ROOT / "inputs" / "raw" / "6rz4" / "6RZ4.cif",
    )
    parser.add_argument(
        "--dry-pdb",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb",
    )
    parser.add_argument(
        "--waters-pdb",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_waters.pdb",
    )
    parser.add_argument(
        "--dry-out",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdbqt",
    )
    parser.add_argument(
        "--waters-out",
        type=Path,
        default=ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_waters.pdbqt",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=ROOT / "records" / "validation" / "receptor_6rz4_pdbqt.json",
    )
    args = parser.parse_args()

    for out_path in (args.dry_out, args.waters_out, args.record):
        if out_path.exists():
            raise FileExistsError(f"Output already exists; refusing to overwrite: {out_path}")

    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    raw_exp, raw_waters = load_raw_experimental_coords(args.raw_cif)

    dry_report = export_single_receptor("dry", args.dry_pdb, args.dry_out, decisions, raw_exp, raw_waters)
    waters_report = export_single_receptor("waters", args.waters_pdb, args.waters_out, decisions, raw_exp, raw_waters)

    payload = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": "accepted_receptor_pdbqt_exports_ready_for_redocking",
        "meeko_version": meeko.__version__,
        "meeko_method": "Polymer.from_pdb_string + ResidueChemTemplates.create_from_defaults + MoleculePreparation() + PDBQTWriterLegacy.write_from_polymer (ProDy-free)",
        "raw_cif": str(args.raw_cif.relative_to(ROOT)),
        "raw_cif_sha256": sha256_file(args.raw_cif),
        "decisions_record": str(args.decisions.relative_to(ROOT)),
        "decisions_sha256": sha256_file(args.decisions),
        "notes": [
            "Meeko 0.8.0 assigns AD4 atom type SA to all divalent [SX2] sulfurs (including CYX disulfides at A:14, A:96, A:173, B:267, free CYS thiols, and MET thioethers) per meeko/data/params/ad4_types.json.",
            "C-terminal carboxylate oxygens O/OXT on A:LYS222 and B:GLY300 are graph-equivalent in Meeko CLYS/CGLY templates; exact coordinate multisets match with 0.000 A drift.",
            "Bridging waters HOH W:2106 and W:2111 use Meeko HOH template atom names OW/HW1/HW2 with exact coordinate parity (<= 0.001 A) against 6RZ4.cif O and QC PDB TIP3P hydrogens."
        ],
        "models": {
            "dry": dry_report,
            "waters": waters_report,
        },
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(
        json.dumps(
            {
                key: {
                    "pdbqt": rep["output_pdbqt"],
                    "sha256": rep["output_pdbqt_sha256"],
                    "atoms": rep["total_pdbqt_atoms"],
                    "heavy": rep["heavy_atom_count"],
                    "max_exp_drift_A": rep["max_exp_coord_drift_vs_6rz4_cif_angstrom"],
                    "all_checks_passed": all(rep["checks"].values()),
                }
                for key, rep in payload["models"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
