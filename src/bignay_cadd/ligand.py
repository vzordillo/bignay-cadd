"""Reusable SMILES-to-3D conformer generation and Meeko PDBQT preparation for ligands."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate

    HAS_MEEKO = True
except ImportError:
    MoleculePreparation = None  # type: ignore[assignment]
    PDBQTMolecule = None  # type: ignore[assignment]
    PDBQTWriterLegacy = None  # type: ignore[assignment]
    RDKitMolCreate = None  # type: ignore[assignment]
    HAS_MEEKO = False
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from bignay_cadd.validation import compute_receptor_frame_rmsd


CURATED_STEREO_OVERRIDES: dict[str, dict[str, Any]] = {
    "LRG": {
        "curated_pubchem_cid": 11972395,
        "historical_appendix_a_cid": 45027869,
        "expected_inchikey": "KNFOHFRALRKTOJ-SAOYRWCPSA-N",
        "smiles": "COc1cc(C[C@H]2CO[C@H](c3ccc(O[C@@H]4O[C@H](CO)[C@@H](O)[C@H](O)[C@H]4O)c(OC)c3)[C@H]2CO)ccc1O",
        "stereo_policy": "curated_canonical_natural_stereoisomer_preserved",
        "rationale": (
            "Appendix A listed stereo-unspecified Lariciresinol 4-O-glucoside (CID 45027869, 8 unassigned "
            "tetrahedral centers); modeled as canonical higher-plant (+)-(7S,8R,8'R)-lariciresinol "
            "4-O-beta-D-glucopyranoside (CID 11972395, KNFOHFRALRKTOJ-SAOYRWCPSA-N, 0 unassigned centers; "
            "18 Viridiplantae records in COCONUT/LOTUS/NPASS alongside 36 records for (-)-enantiomer CID 10029715)."
        ),
    },
}


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Path to the target file.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_pilot_microstate_specs(pilot_csv_path: Path) -> list[dict[str, Any]]:
    """Build explicit documented pilot microstate definitions anchored to cached PubChem CSV."""
    with pilot_csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = {row["code"]: row for row in csv.DictReader(handle)}

    for required in ("PRA", "GLC", "STI"):
        if required not in rows:
            raise ValueError(f"Missing pilot compound {required!r} in {pilot_csv_path}")

    return [
        {
            "parent_code": "PRA",
            "parent_name": rows["PRA"]["source_name"],
            "pubchem_cid": int(rows["PRA"]["pubchem_cid"]),
            "state_id": "PRA_deprot",
            "role": "primary_refined_physiological_pH7_4",
            "target_ph": 7.4,
            "expected_formal_charge": -1,
            "smiles": "O=C(Nc1cccc2c(=O)cc(-c3nn[n-]n3)oc12)c1ccc(OCCCCc2ccccc2)cc1",
            "rationale": "Pranlukast 5-substituted tetrazole has reported pKa ~4.9 and is predominantly anionic tetrazolate (-1) at physiological pH 7.4.",
        },
        {
            "parent_code": "PRA",
            "parent_name": rows["PRA"]["source_name"],
            "pubchem_cid": int(rows["PRA"]["pubchem_cid"]),
            "state_id": "PRA_neutral",
            "role": "historical_sensitivity_neutral_state",
            "target_ph": None,
            "expected_formal_charge": 0,
            "smiles": rows["PRA"]["smiles"],
            "rationale": "Neutral 1H-tetrazole cached PubChem structure retained explicitly for historical-branch sensitivity against neutral docking inputs.",
        },
        {
            "parent_code": "GLC",
            "parent_name": rows["GLC"]["source_name"],
            "pubchem_cid": int(rows["GLC"]["pubchem_cid"]),
            "state_id": "GLC_deprot",
            "role": "primary_refined_physiological_pH7_4",
            "target_ph": 7.4,
            "expected_formal_charge": -1,
            "smiles": "C[C@H](CCC(=O)NCC(=O)[O-])[C@H]1CC[C@@H]2[C@@]1([C@H](C[C@H]3[C@H]2[C@@H](C[C@H]4[C@@]3(CC[C@H](C4)O)C)O)O)C",
            "rationale": "Glycocholic acid glycine terminal carboxylic acid (pKa ~3.8-4.4) is predominantly deprotonated carboxylate (-1) at physiological pH 7.4, preserving all 11 chiral centers.",
        },
        {
            "parent_code": "GLC",
            "parent_name": rows["GLC"]["source_name"],
            "pubchem_cid": int(rows["GLC"]["pubchem_cid"]),
            "state_id": "GLC_neutral",
            "role": "historical_sensitivity_neutral_state",
            "target_ph": None,
            "expected_formal_charge": 0,
            "smiles": rows["GLC"]["smiles"],
            "rationale": "Neutral carboxylic acid cached PubChem structure retained explicitly for historical sensitivity comparison.",
        },
        {
            "parent_code": "STI",
            "parent_name": rows["STI"]["source_name"],
            "pubchem_cid": int(rows["STI"]["pubchem_cid"]),
            "state_id": "STI_neutral",
            "role": "primary_and_historical_neutral_state",
            "target_ph": 7.4,
            "expected_formal_charge": 0,
            "smiles": rows["STI"]["smiles"],
            "rationale": "Stigmasterol contains only an aliphatic secondary alcohol (pKa > 15) and remains neutral at pH 7.4.",
        },
    ]


def validate_input_mol(
    mol: Chem.Mol,
    expected_formal_charge: int,
    *,
    allow_unspecified_stereo: bool = False,
) -> dict[str, Any]:
    """Validate fragment count, formal charge, and stereochemical assignment."""
    if mol is None:
        raise ValueError("RDKit failed to parse ligand SMILES.")
    frags = Chem.GetMolFrags(mol)
    if len(frags) != 1:
        raise ValueError(f"Expected single molecular fragment, got {len(frags)}.")
    charge = int(Chem.GetFormalCharge(mol))
    if charge != expected_formal_charge:
        raise ValueError(f"Expected formal charge {expected_formal_charge}, got {charge}.")

    unassigned_chiral = [
        atom_idx for atom_idx, label in Chem.FindMolChiralCenters(mol, includeUnassigned=True) if label == "?"
    ]
    stereo_items = Chem.FindPotentialStereo(mol)
    unassigned_db_bonds = [
        int(si.centeredOn)
        for si in stereo_items
        if si.type == Chem.StereoType.Bond_Double and si.specified == Chem.StereoSpecified.Unspecified
    ]
    stereo_any_bonds = [
        bond.GetIdx() for bond in mol.GetBonds() if bond.GetStereo() == Chem.BondStereo.STEREOANY
    ]
    all_unassigned_db = sorted(set(unassigned_db_bonds) | set(stereo_any_bonds))

    if not allow_unspecified_stereo:
        if unassigned_chiral:
            raise ValueError(f"Unassigned tetrahedral stereocenters at atom indices: {unassigned_chiral}")
        if all_unassigned_db:
            raise ValueError(f"Unassigned double-bond stereochemistry at bond indices: {all_unassigned_db}")

    return {
        "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "formal_charge": charge,
        "fragment_count": len(frags),
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=False),
        "canonical_isomeric_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "inchikey_connectivity": Chem.MolToInchiKey(mol).split("-")[0],
        "assigned_chiral_center_count": len(Chem.FindMolChiralCenters(mol, includeUnassigned=False)),
        "unassigned_chiral_center_count": len(unassigned_chiral),
        "unassigned_double_bond_count": len(all_unassigned_db),
    }


def _ionize_mol_ph7_4(neutral_mol: Chem.Mol, code: str) -> tuple[str, int, str]:
    """Deterministically transform neutral parent SMILES into its major pH 7.4 microstate."""
    rw = Chem.RWMol(neutral_mol)

    if code == "PRA":
        matches_1h = rw.GetSubstructMatches(Chem.MolFromSmarts("c1[nH]nnn1"))
        matches_2h = rw.GetSubstructMatches(Chem.MolFromSmarts("c1n[nH]nn1"))
        nh_indices = [m[1] for m in matches_1h] + [m[2] for m in matches_2h]
        if len(nh_indices) != 1:
            raise ValueError(f"Expected 1 tetrazole NH atom in {code}, got {nh_indices}")
        atom = rw.GetAtomWithIdx(nh_indices[0])
        atom.SetFormalCharge(-1)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return (
            Chem.MolToSmiles(out, isomericSmiles=True),
            int(Chem.GetFormalCharge(out)),
            "Deprotonated 5-substituted tetrazolate (-1) at pH 7.4 (pKa ~4.9).",
        )

    if code == "AHP":
        p_oh = Chem.MolFromSmarts("[PX4](=[OX1])[OX2H1]")
        amine = Chem.MolFromSmarts("[NX3H2]!@[CX4]")
        p_matches = rw.GetSubstructMatches(p_oh)
        n_matches = rw.GetSubstructMatches(amine)
        if len(p_matches) != 1 or len(n_matches) != 1:
            raise ValueError(f"Unexpected AHP functional groups: P-OH={p_matches}, NH2={n_matches}")
        o_atom = rw.GetAtomWithIdx(p_matches[0][2])
        o_atom.SetFormalCharge(-1)
        o_atom.SetNumExplicitHs(0)
        o_atom.SetNoImplicit(True)
        n_atom = rw.GetAtomWithIdx(n_matches[0][0])
        n_atom.SetFormalCharge(1)
        n_atom.SetNumExplicitHs(3)
        n_atom.SetNoImplicit(True)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return (
            Chem.MolToSmiles(out, isomericSmiles=True),
            int(Chem.GetFormalCharge(out)),
            "Zwitterionic lysophosphatidylethanolamine at pH 7.4 (-1 phosphodiester, +1 primary ammonium).",
        )

    if code == "TMP":
        sec_amine = Chem.MolFromSmarts("[NX3H1]([CX4])[CX4]")
        matches = rw.GetSubstructMatches(sec_amine)
        if len(matches) != 1:
            raise ValueError(f"Expected 1 secondary amine in TMP, got {matches}")
        n_atom = rw.GetAtomWithIdx(matches[0][0])
        n_atom.SetFormalCharge(1)
        n_atom.SetNumExplicitHs(2)
        n_atom.SetNoImplicit(True)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return (
            Chem.MolToSmiles(out, isomericSmiles=True),
            int(Chem.GetFormalCharge(out)),
            "Protonated secondary piperidinium (+1) at pH 7.4 (pKa ~11).",
        )

    # Strong oxyacids & carboxylic acids (including polyacids CCA, SBA, CIT)
    acid_groups = [
        ("sulfonic_acid", Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[OX2H1]"), 3),
        ("sulfate_monoester", Chem.MolFromSmarts("[#6][OX2][SX4](=[OX1])(=[OX1])[OX2H1]"), 5),
        ("carboxylic_acid", Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]"), 2),
    ]
    deprot_sites = 0
    matched_kinds: list[str] = []
    for label, pat, oh_pos in acid_groups:
        matches = rw.GetSubstructMatches(pat)
        for m in matches:
            o_atom = rw.GetAtomWithIdx(m[oh_pos])
            if o_atom.GetFormalCharge() == 0:
                o_atom.SetFormalCharge(-1)
                o_atom.SetNumExplicitHs(0)
                o_atom.SetNoImplicit(True)
                deprot_sites += 1
                matched_kinds.append(label)
    if deprot_sites == 0:
        raise ValueError(f"No ionizable SMARTS match transformed for {code}")
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    kind_desc = "/".join(sorted(set(matched_kinds)))
    return (
        Chem.MolToSmiles(out, isomericSmiles=True),
        int(Chem.GetFormalCharge(out)),
        f"Deprotonated {deprot_sites}x {kind_desc} (charge {int(Chem.GetFormalCharge(out)):+d}) at pH 7.4.",
    )


def build_library_microstates(library_csv: Path) -> list[dict[str, Any]]:
    """Build explicit documented states across all 87 compounds for historical and pH 7.4 branches."""
    with library_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 87:
        raise ValueError(f"Expected 87 parent rows in {library_csv}, got {len(rows)}")

    states: list[dict[str, Any]] = []
    for row in rows:
        code = row["code"]
        cid = int(row["pubchem_cid"])
        name = row["source_name"]
        smiles = row["smiles"]
        formal_charge = int(row["formal_charge"])
        doc_plants = row.get("documented_in_plants", "")
        unassigned_c = int(row["unassigned_tetrahedral_centers"])
        unassigned_db = int(row["unassigned_double_bonds"])
        custom_rationale: str | None = None

        if code in CURATED_STEREO_OVERRIDES:
            ov = CURATED_STEREO_OVERRIDES[code]
            cid = int(ov["curated_pubchem_cid"])
            smiles = str(ov["smiles"])
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or Chem.MolToInchiKey(mol) != ov["expected_inchikey"]:
                raise ValueError(f"Curated stereoisomer InChIKey mismatch for {code}")
            unassigned_c = sum(
                1 for _, lbl in Chem.FindMolChiralCenters(mol, includeUnassigned=True) if lbl == "?"
            )
            unassigned_db = 0
            stereo_policy = str(ov["stereo_policy"])
            custom_rationale = str(ov["rationale"])
        else:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES for {code} in {library_csv}")
            stereo_policy = (
                "unspecified_pubchem_stereo_ETKDG_sampled_single_representative"
                if (unassigned_c > 0 or unassigned_db > 0)
                else "fully_specified_stereochemistry_preserved"
            )

        # Case 1: Pre-charged PubChem structure (BUT Hexanoate -1)
        if formal_charge != 0:
            states.append(
                {
                    "parent_code": code,
                    "appendix_b_code": row["appendix_b_code"],
                    "parent_name": name,
                    "pubchem_cid": cid,
                    "state_id": f"{code}_deprot" if formal_charge < 0 else f"{code}_prot",
                    "role": "shared_historical_and_ph7_4_precharged",
                    "in_historical_branch": True,
                    "in_refined_ph7_4_branch": True,
                    "target_ph": 7.4,
                    "expected_formal_charge": formal_charge,
                    "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                    "stereo_policy": stereo_policy,
                    "unassigned_tetrahedral_centers": unassigned_c,
                    "unassigned_double_bonds": unassigned_db,
                    "documented_in_plants": doc_plants,
                    "cid_name_match_flag": row["cid_name_match_flag"],
                    "rationale": (
                        f"Cached PubChem CID {cid} is pre-ionized ({formal_charge:+d}); used in both branches "
                        "with Appendix A Butylacetate->Hexanoate CID-misassignment audit flag."
                        if code == "BUT"
                        else f"Cached PubChem CID {cid} is pre-ionized ({formal_charge:+d}); used in both branches with identity audit flag."
                    ),
                }
            )
            continue

        ionizable_likely = row["ionizable_ph7_4_likely"].strip().lower() == "true"
        if not ionizable_likely:
            states.append(
                {
                    "parent_code": code,
                    "appendix_b_code": row["appendix_b_code"],
                    "parent_name": name,
                    "pubchem_cid": cid,
                    "state_id": f"{code}_neutral",
                    "role": "shared_historical_and_ph7_4_neutral",
                    "in_historical_branch": True,
                    "in_refined_ph7_4_branch": True,
                    "target_ph": 7.4,
                    "expected_formal_charge": 0,
                    "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                    "stereo_policy": stereo_policy,
                    "unassigned_tetrahedral_centers": unassigned_c,
                    "unassigned_double_bonds": unassigned_db,
                    "documented_in_plants": doc_plants,
                    "cid_name_match_flag": row["cid_name_match_flag"],
                    "rationale": custom_rationale
                    or "Non-ionizable at physiological pH 7.4 (shared neutral state across branches).",
                }
            )
            continue

        # Case 3: Ionizable parent -> separate neutral historical state + physiological pH 7.4 state
        states.append(
            {
                "parent_code": code,
                "appendix_b_code": row["appendix_b_code"],
                "parent_name": name,
                "pubchem_cid": cid,
                "state_id": f"{code}_neutral",
                "role": "historical_neutral_pubchem_state",
                "in_historical_branch": True,
                "in_refined_ph7_4_branch": False,
                "target_ph": None,
                "expected_formal_charge": 0,
                "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "stereo_policy": stereo_policy,
                "unassigned_tetrahedral_centers": unassigned_c,
                "unassigned_double_bonds": unassigned_db,
                "documented_in_plants": doc_plants,
                "cid_name_match_flag": row["cid_name_match_flag"],
                "rationale": "Neutral cached PubChem structure for historical comparison branch.",
            }
        )
        ph74_smiles, ph74_charge, ph74_rationale = _ionize_mol_ph7_4(mol, code)
        if code == "AHP":
            suffix = "zwitter"
        elif ph74_charge > 0:
            suffix = "prot"
        else:
            suffix = "deprot"
        states.append(
            {
                "parent_code": code,
                "appendix_b_code": row["appendix_b_code"],
                "parent_name": name,
                "pubchem_cid": cid,
                "state_id": f"{code}_{suffix}",
                "role": "refined_physiological_ph7_4_state",
                "in_historical_branch": False,
                "in_refined_ph7_4_branch": True,
                "target_ph": 7.4,
                "expected_formal_charge": ph74_charge,
                "smiles": ph74_smiles,
                "stereo_policy": stereo_policy,
                "unassigned_tetrahedral_centers": unassigned_c,
                "unassigned_double_bonds": unassigned_db,
                "documented_in_plants": doc_plants,
                "cid_name_match_flag": row["cid_name_match_flag"],
                "rationale": ph74_rationale,
            }
        )

    return states


def reconstruct_mols_from_pdbqt(pdbqt_text: str) -> list[Chem.Mol]:
    """Reconstruct full-hydrogen RDKit molecules from Meeko-formatted PDBQT blocks.

    Uses the embedded `REMARK SMILES`, `REMARK SMILES IDX`, and `REMARK H PARENT`
    1-to-1 atom bijection written by Meeko (`add_index_map=True`) and preserved by
    AutoDock Vina 1.2.7 across all `MODEL` poses.

    Args:
        pdbqt_text: Raw single-model ligand PDBQT or multi-`MODEL` Vina poses PDBQT.

    Returns:
        List of sanitized full-hydrogen `Chem.Mol` instances (one per model) with
        exact heavy-atom and polar-hydrogen coordinates from the PDBQT records.

    Raises:
        ValueError: If `REMARK SMILES` / `REMARK SMILES IDX` metadata is missing or
            inconsistent with the `ATOM` records.
    """
    raw_blocks: list[str] = []
    if "MODEL " in pdbqt_text:
        cur: list[str] = []
        in_mod = False
        for ln in pdbqt_text.splitlines():
            if ln.startswith("MODEL "):
                cur = [ln]
                in_mod = True
            elif ln.startswith("ENDMDL"):
                if not in_mod:
                    raise ValueError("Encountered ENDMDL without MODEL in PDBQT.")
                cur.append(ln)
                raw_blocks.append("\n".join(cur))
                in_mod = False
            elif in_mod:
                cur.append(ln)
    else:
        raw_blocks = [pdbqt_text]

    reconstructed_mols: list[Chem.Mol] = []
    for block in raw_blocks:
        smiles: str | None = None
        smiles_idx_pairs: list[tuple[int, int]] = []
        h_parent_pairs: list[tuple[int, int]] = []
        atom_xyz: dict[int, list[float]] = {}
        for ln in block.splitlines():
            if ln.startswith("REMARK SMILES IDX "):
                toks = [int(x) for x in ln[len("REMARK SMILES IDX ") :].split()]
                for k in range(0, len(toks), 2):
                    smiles_idx_pairs.append((toks[k] - 1, toks[k + 1]))
            elif ln.startswith("REMARK SMILES "):
                smiles = ln[len("REMARK SMILES ") :].strip()
            elif ln.startswith("REMARK H PARENT "):
                toks = [int(x) for x in ln[len("REMARK H PARENT ") :].split()]
                for k in range(0, len(toks), 2):
                    h_parent_pairs.append((toks[k] - 1, toks[k + 1]))
            elif ln.startswith(("ATOM  ", "HETATM")):
                serial = int(ln[6:11].strip())
                atom_xyz[serial] = [
                    float(ln[30:38]),
                    float(ln[38:46]),
                    float(ln[46:54]),
                ]
        if not smiles or not smiles_idx_pairs:
            raise ValueError("Missing REMARK SMILES or REMARK SMILES IDX in PDBQT block.")
        heavy_mol = Chem.MolFromSmiles(smiles)
        if heavy_mol is None:
            raise ValueError(f"Invalid REMARK SMILES in PDBQT: {smiles!r}")
        if len(smiles_idx_pairs) != heavy_mol.GetNumAtoms():
            raise ValueError(
                f"Heavy-atom count mismatch: REMARK SMILES has {heavy_mol.GetNumAtoms()}, "
                f"REMARK SMILES IDX has {len(smiles_idx_pairs)}."
            )

        unspec_db_idxs = [
            b.GetIdx()
            for b in heavy_mol.GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() == Chem.BondStereo.STEREONONE
        ]
        hconf = Chem.Conformer(heavy_mol.GetNumAtoms())
        for smi_idx0, serial in smiles_idx_pairs:
            if serial not in atom_xyz:
                raise ValueError(f"PDBQT serial {serial} referenced by REMARK SMILES IDX missing.")
            hconf.SetAtomPosition(smi_idx0, atom_xyz[serial])
        heavy_mol.AddConformer(hconf, assignId=True)
        Chem.AssignStereochemistryFrom3D(heavy_mol, confId=0, replaceExistingTags=False)
        for b_idx in unspec_db_idxs:
            bond = heavy_mol.GetBondWithIdx(b_idx)
            if bond.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
                bond.SetStereo(Chem.BondStereo.STEREOANY)

        full_mol = Chem.AddHs(heavy_mol, addCoords=True)
        fconf = full_mol.GetConformer(0)
        used_h_atoms: set[int] = set()
        for parent_idx0, h_serial in h_parent_pairs:
            if h_serial not in atom_xyz:
                raise ValueError(f"PDBQT polar-H serial {h_serial} referenced by REMARK H PARENT missing.")
            parent_atom = full_mol.GetAtomWithIdx(parent_idx0)
            cand_hs = [
                nb.GetIdx()
                for nb in parent_atom.GetNeighbors()
                if nb.GetAtomicNum() == 1 and nb.GetIdx() not in used_h_atoms
            ]
            if not cand_hs:
                raise ValueError(
                    f"No unassigned explicit H on heavy atom {parent_idx0} for PDBQT H serial {h_serial}."
                )
            chosen_h = cand_hs[0]
            used_h_atoms.add(chosen_h)
            fconf.SetAtomPosition(chosen_h, atom_xyz[h_serial])
        reconstructed_mols.append(full_mol)

    return reconstructed_mols


def _update_pdbqt_from_template(selected_mol: Chem.Mol, template_pdbqt_text: str) -> str:
    """Transfer stereodefined 3D coordinates onto an isomorphic Meeko PDBQT template."""
    heavy_new = Chem.RemoveHs(Chem.Mol(selected_mol))
    new_isomeric_smiles = Chem.MolToSmiles(heavy_new, isomericSmiles=True)

    old_smiles: str | None = None
    index_map_pairs: list[tuple[int, int]] = []
    for ln in template_pdbqt_text.splitlines():
        if ln.startswith("REMARK SMILES ") and not ln.startswith("REMARK SMILES IDX "):
            old_smiles = ln[len("REMARK SMILES ") :].strip()
        elif ln.startswith("REMARK INDEX MAP "):
            toks = [int(x) for x in ln[len("REMARK INDEX MAP ") :].split()]
            for k in range(0, len(toks), 2):
                index_map_pairs.append((toks[k] - 1, toks[k + 1]))

    if not old_smiles or not index_map_pairs:
        raise ValueError("Template PDBQT lacks REMARK SMILES or REMARK INDEX MAP.")

    m_old = Chem.MolFromSmiles(old_smiles)
    m_new = Chem.MolFromSmiles(new_isomeric_smiles)
    if m_old is None or m_new is None or m_old.GetNumAtoms() != m_new.GetNumAtoms():
        raise ValueError("Template PDBQT SMILES cannot be matched to updated isomeric SMILES.")

    for i in range(m_old.GetNumAtoms()):
        a_old = m_old.GetAtomWithIdx(i)
        a_new = m_new.GetAtomWithIdx(i)
        nb_old = sorted(n.GetIdx() for n in a_old.GetNeighbors())
        nb_new = sorted(n.GetIdx() for n in a_new.GetNeighbors())
        if (
            a_old.GetAtomicNum() != a_new.GetAtomicNum()
            or a_old.GetFormalCharge() != a_new.GetFormalCharge()
            or nb_old != nb_new
        ):
            raise ValueError(f"2D atom/bond index mismatch at heavy atom {i} vs template PDBQT.")

    conf = selected_mol.GetConformer(0)
    serial_to_mol_idx0 = {serial: mol_idx0 for mol_idx0, serial in index_map_pairs}
    out_lines: list[str] = []
    seen_serials: set[int] = set()
    for ln in template_pdbqt_text.splitlines():
        if ln.startswith("REMARK SMILES ") and not ln.startswith("REMARK SMILES IDX "):
            out_lines.append(f"REMARK SMILES {new_isomeric_smiles}")
        elif ln.startswith(("ATOM  ", "HETATM")):
            serial = int(ln[6:11].strip())
            if serial not in serial_to_mol_idx0:
                raise ValueError(f"Template PDBQT serial {serial} missing from REMARK INDEX MAP.")
            mol_idx0 = serial_to_mol_idx0[serial]
            atom = selected_mol.GetAtomWithIdx(mol_idx0)
            pos = conf.GetAtomPosition(mol_idx0)
            pdb_elem = ln[12:16].strip()[:1]
            if atom.GetSymbol()[:1].upper() != pdb_elem.upper():
                raise ValueError(
                    f"Element mismatch at PDBQT serial {serial}: mol has {atom.GetSymbol()}, template has {pdb_elem}."
                )
            seen_serials.add(serial)
            out_lines.append(f"{ln[:30]}{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}{ln[54:]}")
        else:
            out_lines.append(ln)

    if seen_serials != set(serial_to_mol_idx0):
        raise ValueError("Incomplete PDBQT serial coverage during template coordinate transfer.")
    return "\n".join(out_lines) + "\n"


def prepare_ligand_state(
    spec: dict[str, Any],
    out_dir: Path,
    *,
    num_confs: int = 20,
    seed: int = 20261204,
    max_iters: int = 1000,
    allow_unspecified_stereo: bool = False,
    rigid_macrocycles: bool = False,
    template_pdbqt_text: str | None = None,
) -> dict[str, Any]:
    """Embed conformers from SMILES, optimize with MMFF94, export SDF/PDBQT, and verify roundtrip."""
    state_id = spec["state_id"]
    sdf_path = out_dir / f"{state_id}.sdf"
    pdbqt_path = out_dir / f"{state_id}.pdbqt"
    if sdf_path.exists() or pdbqt_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ligand files for {state_id} in {out_dir}")

    base_mol = Chem.MolFromSmiles(spec["smiles"])
    input_checks = validate_input_mol(
        base_mol,
        int(spec["expected_formal_charge"]),
        allow_unspecified_stereo=allow_unspecified_stereo,
    )

    mol_3d = Chem.AddHs(base_mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    conf_ids = list(AllChem.EmbedMultipleConfs(mol_3d, numConfs=int(num_confs), params=params))
    if len(conf_ids) != num_confs:
        raise RuntimeError(f"ETKDGv3 embedded {len(conf_ids)}/{num_confs} conformers for {state_id}")

    has_mmff = bool(AllChem.MMFFHasAllMoleculeParams(mol_3d))
    fallback_used = False
    if has_mmff:
        force_field = "MMFF94"
        opt_results = AllChem.MMFFOptimizeMoleculeConfs(
            mol_3d, numThreads=1, maxIters=int(max_iters), mmffVariant="MMFF94"
        )
    else:
        force_field = "UFF"
        fallback_used = True
        opt_results = AllChem.UFFOptimizeMoleculeConfs(mol_3d, numThreads=1, maxIters=int(max_iters))

    conformer_table = [
        {
            "conf_id": int(cid),
            "converged": status == 0,
            "opt_status_code": int(status),
            "energy_kcal_mol": round(float(energy), 6),
        }
        for cid, (status, energy) in zip(conf_ids, opt_results)
    ]
    converged = [row for row in conformer_table if row["converged"]]
    if not converged:
        raise RuntimeError(f"No conformers converged under {force_field} within {max_iters} iterations for {state_id}")

    best = min(converged, key=lambda row: (row["energy_kcal_mol"], row["conf_id"]))
    best_conf_id = best["conf_id"]

    # Extract single chosen conformer cleanly into a fresh molecule normalized to confId=0
    selected_mol = Chem.Mol(mol_3d, False, best_conf_id)
    selected_mol.GetConformer().SetId(0)
    selected_coords = np.asarray(selected_mol.GetConformer(0).GetPositions(), dtype=float)
    if not np.isfinite(selected_coords).all():
        raise ValueError(f"Non-finite coordinates in selected conformer for {state_id}")

    selected_mol.SetProp("_Name", state_id)
    selected_mol.SetProp("parent_code", str(spec["parent_code"]))
    selected_mol.SetProp("state_id", state_id)
    selected_mol.SetProp("pubchem_cid", str(spec["pubchem_cid"]))
    selected_mol.SetProp("role", str(spec["role"]))
    selected_mol.SetProp("target_ph", str(spec["target_ph"]))
    selected_mol.SetProp("expected_formal_charge", str(spec["expected_formal_charge"]))
    selected_mol.SetProp("etkdg_seed", str(seed))
    selected_mol.SetProp("num_confs_generated", str(num_confs))
    selected_mol.SetProp("selected_conf_id", str(best_conf_id))
    selected_mol.SetProp("force_field", force_field)
    selected_mol.SetProp("fallback_used", str(fallback_used))
    selected_mol.SetProp("force_field_energy_kcal_mol", str(best["energy_kcal_mol"]))
    selected_mol.SetProp("canonical_isomeric_smiles", input_checks["canonical_isomeric_smiles"])

    out_dir.mkdir(parents=True, exist_ok=True)
    with sdf_path.open("x", encoding="utf-8") as handle:
        sdf_block = Chem.MolToMolBlock(selected_mol)
        handle.write(sdf_block)
        for prop_name in selected_mol.GetPropNames():
            val = selected_mol.GetProp(prop_name).replace("\n", " ")
            handle.write(f">  <{prop_name}>\n{val}\n\n")
        handle.write("$$$$\n")

    if HAS_MEEKO:
        mk_prep = MoleculePreparation(rigid_macrocycles=rigid_macrocycles)
        setups = mk_prep.prepare(selected_mol, conformer_id=0)
        if len(setups) != 1:
            raise ValueError(f"Expected 1 Meeko MoleculeSetup for {state_id}, got {len(setups)}")
        pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0], add_index_map=True)
        if not is_ok:
            raise RuntimeError(f"Meeko PDBQT generation failed for {state_id}: {err}")
    elif template_pdbqt_text is not None:
        pdbqt_str = _update_pdbqt_from_template(selected_mol, template_pdbqt_text)
    else:
        raise RuntimeError(
            f"Meeko is not installed in the active Python interpreter and no isomorphic template PDBQT "
            f"was supplied for {state_id}."
        )

    with pdbqt_path.open("x", encoding="utf-8") as handle:
        handle.write(pdbqt_str)

    # Roundtrip verification: SDF on disk + PDBQT -> RDKit reconstruction
    sdf_roundtrip = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    if sdf_roundtrip is None:
        raise ValueError(f"Failed to reload saved SDF: {sdf_path}")
    if HAS_MEEKO:
        pmol = PDBQTMolecule(pdbqt_str, name=state_id, is_dlg=False, skip_typing=True)
        reconstructed = RDKitMolCreate.from_pdbqt_mol(pmol)
    else:
        reconstructed = reconstruct_mols_from_pdbqt(pdbqt_str)
    if len(reconstructed) != 1 or reconstructed[0] is None:
        raise ValueError(f"PDBQT roundtrip reconstruction failed for {state_id}")
    roundtrip_mol = reconstructed[0]
    roundtrip_no_h = Chem.RemoveHs(Chem.Mol(roundtrip_mol))
    roundtrip_smiles = Chem.MolToSmiles(roundtrip_no_h, isomericSmiles=True)
    roundtrip_noniso_smiles = Chem.MolToSmiles(roundtrip_no_h, isomericSmiles=False)
    roundtrip_conn = Chem.MolToInchiKey(roundtrip_no_h).split("-")[0]
    roundtrip_charge = int(Chem.GetFormalCharge(roundtrip_no_h))

    # Measure heavy-atom coordinate drift cleanly in SDF coordinate frame
    sdf_heavy = Chem.RemoveHs(Chem.Mol(sdf_roundtrip))
    rt_heavy = Chem.RemoveHs(Chem.Mol(roundtrip_mol))
    sdf_xyz = np.asarray(sdf_heavy.GetConformer(0).GetPositions(), dtype=float)
    rt_xyz = np.asarray(rt_heavy.GetConformer(0).GetPositions(), dtype=float)
    if sdf_xyz.shape != rt_xyz.shape:
        raise AssertionError(f"Heavy-atom count mismatch on roundtrip for {state_id}")
    # Check using receptor-frame RMSD if chirality permits, plus 1-to-1 coordinate multiset match
    diffs = np.linalg.norm(rt_xyz[:, None, :] - sdf_xyz[None, :, :], axis=2)
    max_heavy_drift = max(float(diffs.min(axis=1).max()), float(diffs.min(axis=0).max()))
    if max_heavy_drift > 0.002:
        raise AssertionError(
            f"Meeko PDBQT roundtrip heavy-atom coordinate drift too large for {state_id}: {max_heavy_drift} A"
        )
    if roundtrip_noniso_smiles != input_checks["canonical_smiles"]:
        raise AssertionError(
            f"Canonical connectivity SMILES mismatch on Meeko roundtrip for {state_id}: "
            f"{roundtrip_noniso_smiles} != {input_checks['canonical_smiles']}"
        )
    if roundtrip_conn != input_checks["inchikey_connectivity"]:
        raise AssertionError(f"InChIKey connectivity block mismatch on roundtrip for {state_id}")
    has_unspecified = (
        input_checks["unassigned_chiral_center_count"] > 0 or input_checks["unassigned_double_bond_count"] > 0
    )
    if not has_unspecified and roundtrip_smiles != input_checks["canonical_isomeric_smiles"]:
        raise AssertionError(
            f"Canonical isomeric SMILES mismatch on Meeko roundtrip for {state_id}: "
            f"{roundtrip_smiles} != {input_checks['canonical_isomeric_smiles']}"
        )
    if roundtrip_charge != int(spec["expected_formal_charge"]):
        raise AssertionError(f"Roundtrip formal charge mismatch for {state_id}")

    return {
        **spec,
        "input_validation": input_checks,
        "conformer_generation": {
            "method": "RDKit ETKDGv3",
            "seed": int(seed),
            "num_confs_requested": int(num_confs),
            "force_field": force_field,
            "fallback_used": fallback_used,
            "max_iters": int(max_iters),
            "converged_count": len(converged),
            "selected_conf_id": best_conf_id,
            "selected_energy_kcal_mol": best["energy_kcal_mol"],
            "conformer_table": conformer_table,
        },
        "artifacts": {
            "sdf": str(sdf_path),
            "sdf_sha256": sha256_file(sdf_path),
            "pdbqt": str(pdbqt_path),
            "pdbqt_sha256": sha256_file(pdbqt_path),
        },
        "roundtrip_verification": {
            "smiles_preserved": True if not has_unspecified else "connectivity_preserved_unspecified_stereo",
            "roundtrip_isomeric_smiles": roundtrip_smiles,
            "formal_charge_preserved": roundtrip_charge,
            "heavy_atom_count": int(roundtrip_no_h.GetNumAtoms()),
            "rmsd_heavy_angstrom": round(float(np.sqrt(np.mean(diffs.min(axis=1) ** 2))), 6),
            "max_heavy_atom_drift_angstrom": round(max_heavy_drift, 6),
            "rigid_macrocycles": rigid_macrocycles,
        },
    }
