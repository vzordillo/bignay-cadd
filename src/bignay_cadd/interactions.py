"""Post-docking receptor-ligand interaction fingerprinting, geometric pose QC, and clustering."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from bignay_cadd.structure_qc import CCTBX_VDW_RADII, parse_pdb_atoms
from bignay_cadd.validation import (
    audit_pose_geometry_and_clashes,
    cluster_poses_by_rmsd,
)


INTERACTION_METHOD_METADATA: dict[str, Any] = {
    "analysis_implementation": "custom_rdkit_numpy_geometric_v1",
    "external_packages_not_installed": ["prolif", "posebusters"],
    "posebusters_parity_note": (
        "Custom RDKit+NumPy geometry QC implementing PoseBusters-equivalent checks: "
        "RDKit sanitization/valence, heavy-atom bond length deviation <= 0.15 A and bond "
        "angle deviation <= 15.0 deg vs prepared MMFF94 conformer (via isomorphic heavy-atom "
        "graph bijection), aromatic ring planarity <= 0.10 A, severe internal clash < 1.8 A, "
        "severe receptor heavy-atom clash < 2.0 A, and search box containment."
    ),
    "prolif_parity_note": (
        "Custom RDKit+NumPy pairwise geometric interaction fingerprints implementing "
        "ProLIF/PLIP-equivalent contact types (hbond, ionic, pi_stacking, cation_pi, "
        "hydrophobic, halogen_bond) from OpenMM protonated PDB receptor coordinates."
    ),
    "tanimoto_zero_vector_policy": 0.0,
    "rotatable_donor_cone_policy": (
        "Because rigid Vina docking and pre-docking OpenMM protonation do not optimize "
        "sp3 hydroxyl/thiol/ammonium proton torsions toward a docked pose, rotatable sp3 "
        "donors (SER/THR/TYR/CYS/LYS/ASH-OD2/GLH-OE2 and ligand -OH/-SH/-NH3+) pass H-bond "
        "geometry when explicit D-H...A passes OR when d(D,A) <= 3.5 A and parent-D...A cone "
        "angle is in [85.0, 160.0] deg. Crystallographic waters (HOH/WAT/SOL) act as "
        "orientation-unbiased H-bond donors/acceptors within d(O, A/D) <= 3.5 A and acceptor "
        "lone-pair hemisphere parent-A...O >= 90.0 deg so holo-templated water hydrogens do "
        "not bias screening. Fixed protein sp2/amide/ring donors require explicit D-H...A."
    ),
    "cutoffs": {
        "hbond_max_da_angstrom": 3.5,
        "hbond_max_ha_angstrom": 2.7,
        "hbond_min_dha_angle_deg": 120.0,
        "hbond_rotatable_cone_deg": [85.0, 160.0],
        "hbond_min_acceptor_angle_deg": 90.0,
        "ionic_max_centroid_angstrom": 5.5,
        "ionic_max_atom_pair_angstrom": 4.5,
        "pi_stacking_parallel_max_centroid_angstrom": 5.5,
        "pi_stacking_parallel_max_tilt_deg": 35.0,
        "pi_stacking_t_shaped_max_centroid_angstrom": 5.8,
        "pi_stacking_t_shaped_angle_deg": [55.0, 125.0],
        "pi_stacking_max_min_atom_angstrom": 4.5,
        "cation_pi_max_centroid_angstrom": 5.5,
        "cation_pi_max_lateral_offset_angstrom": 2.8,
        "cation_pi_min_normal_height_angstrom": 1.2,
        "hydrophobic_max_angstrom": 4.5,
        "halogen_bond_vdw_tolerance_angstrom": 0.35,
        "halogen_bond_min_angle_deg": 140.0,
        "pose_qc_max_bond_dev_angstrom": 0.15,
        "pose_qc_max_angle_dev_deg": 15.0,
        "pose_qc_max_aromatic_oop_angstrom": 0.10,
        "pose_qc_severe_receptor_clash_angstrom": 2.0,
        "pose_qc_internal_clash_angstrom": 1.8,
    },
    "interaction_types": [
        "hbond",
        "ionic",
        "pi_stacking",
        "cation_pi",
        "hydrophobic",
        "halogen_bond",
    ],
    "polar_aromatic_types": [
        "hbond",
        "ionic",
        "pi_stacking",
        "cation_pi",
        "halogen_bond",
    ],
}


_HYDROXYL_THIOL_RES_DONORS: dict[str, set[str]] = {
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
    "ASP": {"OD2", "OD1"},
    "GLU": {"OE2", "OE1"},
    "LYS": {"NZ"},
}

_AROMATIC_RING_DEFS: dict[str, list[tuple[str, list[str]]]] = {
    "PHE": [("ring6", ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"])],
    "TYR": [("ring6", ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"])],
    "HIS": [("ring5", ["CG", "ND1", "CD2", "CE1", "NE2"])],
    "TRP": [
        ("ring5", ["CG", "CD1", "NE1", "CE2", "CD2"]),
        ("ring6", ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"]),
    ],
}


def _angle_deg(p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> float:
    """Compute angle p1-vertex-p2 in degrees."""
    v1 = p1 - vertex
    v2 = p2 - vertex
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _ring_centroid_and_normal(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute centroid and unit normal vector of a planar ring via SVD."""
    centroid = coords.mean(axis=0)
    centered = coords - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm = float(np.linalg.norm(normal))
    if norm > 1e-8:
        normal = normal / norm
    return centroid, normal


def _residue_label(chain: str, resname: str, resseq: int, icode: str) -> str:
    """Canonical residue label, e.g. 'A:TYR104'."""
    return f"{chain}:{resname}{resseq}{icode}"


def build_crystal_knt_variants(knt_sdf_path: Path) -> dict[str, Chem.Mol]:
    """Build in-memory neutral KNT(0) and physiological tetrazolate KNT(-1) variants.

    Never writes or modifies ``knt_sdf_path`` on disk; preserves exact crystal
    heavy-atom coordinates for all 36 heavy atoms.
    """
    base = Chem.MolFromMolFile(str(knt_sdf_path), removeHs=False, sanitize=True)
    if base is None:
        raise ValueError(f"Failed to parse crystal reference SDF: {knt_sdf_path}")
    base_heavy = Chem.RemoveHs(Chem.Mol(base))
    base_coords = np.asarray(base_heavy.GetConformer(0).GetPositions(), dtype=float)

    neutral = Chem.AddHs(Chem.Mol(base_heavy), addCoords=True)
    Chem.SanitizeMol(neutral)

    tetrazole_smarts = Chem.MolFromSmarts("[#7X3H1]1:[#7]:[#7]:[#7]:[#6]:1")
    rw = Chem.RWMol(Chem.Mol(base_heavy))
    matches = rw.GetSubstructMatches(tetrazole_smarts)
    if len(matches) != 1:
        raise ValueError(
            f"Expected 1 neutral tetrazole NH in {knt_sdf_path}, found {len(matches)}."
        )
    nh_idx = matches[0][0]
    nh_atom = rw.GetAtomWithIdx(nh_idx)
    nh_atom.SetFormalCharge(-1)
    nh_atom.SetNumExplicitHs(0)
    nh_atom.SetNoImplicit(True)
    phys_heavy = rw.GetMol()
    Chem.SanitizeMol(phys_heavy)

    phys_coords = np.asarray(phys_heavy.GetConformer(0).GetPositions(), dtype=float)
    coord_drift = float(np.max(np.abs(phys_coords - base_coords)))
    if coord_drift > 1e-6:
        raise AssertionError(
            f"Crystal heavy-atom coordinates shifted during physiological variant construction: {coord_drift}"
        )
    if phys_heavy.GetNumHeavyAtoms() != base_heavy.GetNumHeavyAtoms():
        raise AssertionError("Heavy-atom count changed during KNT(-1) construction.")
    if Chem.GetFormalCharge(phys_heavy) != -1:
        raise AssertionError("Physiological KNT variant formal charge must be -1.")

    physiological = Chem.AddHs(phys_heavy, addCoords=True)
    Chem.SanitizeMol(physiological)
    return {
        "KNT_physiological_deprot": physiological,
        "KNT_neutral_crystal": neutral,
    }


def extract_receptor_features(receptor_pdb_path: Path) -> dict[str, Any]:
    """Extract geometric interaction features from an OpenMM-protonated receptor PDB."""
    all_atoms = parse_pdb_atoms(receptor_pdb_path, include_hydrogens=True)
    if not all_atoms:
        raise ValueError(f"No atoms parsed from receptor PDB: {receptor_pdb_path}")

    residues: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    heavy_atoms = [a for a in all_atoms if not a["is_hydrogen"]]
    for atom in all_atoms:
        residues[(atom["chain"], atom["resseq"], atom["icode"], atom["resname"])].append(atom)

    donors: list[dict[str, Any]] = []
    acceptors: list[dict[str, Any]] = []
    cations: list[dict[str, Any]] = []
    anions: list[dict[str, Any]] = []
    aromatic_rings: list[dict[str, Any]] = []
    hydrophobe_xyz: list[np.ndarray] = []
    hydrophobe_labels: list[str] = []

    for (chain, resseq, icode, resname), res_atoms in sorted(residues.items()):
        rlabel = _residue_label(chain, resname, resseq, icode)
        by_name = {a["name"]: a for a in res_atoms}
        res_heavy = [a for a in res_atoms if not a["is_hydrogen"]]
        res_hs = [a for a in res_atoms if a["is_hydrogen"]]

        # Covalent heavy-H bonds within same residue (d <= 1.45 A covers N-H, O-H, S-H)
        attached_hs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if res_heavy and res_hs:
            h_mat = np.asarray([a["xyz"] for a in res_heavy], dtype=float)
            p_mat = np.asarray([a["xyz"] for a in res_hs], dtype=float)
            dmat = np.linalg.norm(h_mat[:, None, :] - p_mat[None, :, :], axis=2)
            for j, h_atom in enumerate(res_hs):
                i_min = int(np.argmin(dmat[:, j]))
                if float(dmat[i_min, j]) <= 1.45:
                    attached_hs[res_heavy[i_min]["name"]].append(h_atom)

        # Heavy-heavy bonded neighbors within same residue (d <= 1.95 A covers C-C, C-N, C-O, C-S)
        bonded_heavy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if len(res_heavy) >= 2:
            coords = np.asarray([a["xyz"] for a in res_heavy], dtype=float)
            dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
            for i in range(len(res_heavy)):
                for j in range(i + 1, len(res_heavy)):
                    if float(dmat[i, j]) <= 1.95:
                        bonded_heavy[res_heavy[i]["name"]].append(res_heavy[j])
                        bonded_heavy[res_heavy[j]["name"]].append(res_heavy[i])

        # 1. Donors & Acceptors
        is_water_res = resname in {"HOH", "WAT", "SOL"}
        for atom in res_heavy:
            aname = atom["name"]
            elem = atom["element"]
            hs = attached_hs.get(aname, [])

            if is_water_res and elem == "O":
                donors.append(
                    {
                        "res_label": rlabel,
                        "resname": resname,
                        "atom_name": aname,
                        "heavy_xyz": atom["xyz"],
                        "h_xyz": None,
                        "c_parent_xyz": None,
                        "is_rotatable_sp3": False,
                        "is_water_donor": True,
                    }
                )
            elif elem in {"N", "O", "S"} and hs:
                is_nterm = aname == "N" and len(hs) >= 3
                is_rotatable = is_nterm or (aname in _HYDROXYL_THIOL_RES_DONORS.get(resname, set()))
                c_parents = [nb for nb in bonded_heavy.get(aname, []) if nb["element"] == "C"]
                c_parent_xyz = c_parents[0]["xyz"] if c_parents else None
                for h_atom in hs:
                    donors.append(
                        {
                            "res_label": rlabel,
                            "resname": resname,
                            "atom_name": aname,
                            "heavy_xyz": atom["xyz"],
                            "h_xyz": h_atom["xyz"],
                            "c_parent_xyz": c_parent_xyz,
                            "is_rotatable_sp3": bool(is_rotatable and c_parent_xyz is not None),
                            "is_water_donor": False,
                        }
                    )

            # Acceptors: all oxygens (carbonyl, hydroxyl, carboxylate, OXT), plus unprotonated HIS ND1/NE2
            is_acceptor = False
            if elem == "O":
                is_acceptor = True
            elif elem == "N" and resname == "HIS" and aname in {"ND1", "NE2"} and len(hs) == 0:
                is_acceptor = True
            if is_acceptor:
                acceptors.append(
                    {
                        "res_label": rlabel,
                        "resname": resname,
                        "atom_name": aname,
                        "xyz": atom["xyz"],
                        "element": elem,
                    }
                )

        # 2. Ionic centers
        # N-terminus (N with >=3 hydrogens)
        if "N" in by_name and len(attached_hs.get("N", [])) >= 3:
            cations.append(
                {
                    "res_label": rlabel,
                    "group": "N_term",
                    "centroid": by_name["N"]["xyz"],
                    "coords": np.asarray([by_name["N"]["xyz"]], dtype=float),
                }
            )
        if resname == "ARG" and all(k in by_name for k in ("NE", "NH1", "NH2")):
            pts = np.asarray([by_name[k]["xyz"] for k in ("NE", "CZ", "NH1", "NH2")], dtype=float)
            cations.append(
                {
                    "res_label": rlabel,
                    "group": "ARG_guanidinium",
                    "centroid": pts.mean(axis=0),
                    "coords": pts,
                }
            )
        elif resname == "LYS" and "NZ" in by_name and len(attached_hs.get("NZ", [])) >= 3:
            pts = np.asarray([by_name["NZ"]["xyz"]], dtype=float)
            cations.append(
                {
                    "res_label": rlabel,
                    "group": "LYS_ammonium",
                    "centroid": pts[0],
                    "coords": pts,
                }
            )
        elif resname == "HIS" and "ND1" in by_name and "NE2" in by_name:
            if len(attached_hs.get("ND1", [])) > 0 and len(attached_hs.get("NE2", [])) > 0:
                keys = [k for k in ("ND1", "CE1", "NE2") if k in by_name]
                pts = np.asarray([by_name[k]["xyz"] for k in keys], dtype=float)
                cations.append(
                    {
                        "res_label": rlabel,
                        "group": "HIS_imidazolium",
                        "centroid": pts.mean(axis=0),
                        "coords": pts,
                    }
                )

        if resname == "ASP" and "OD1" in by_name and "OD2" in by_name:
            if len(attached_hs.get("OD1", [])) == 0 and len(attached_hs.get("OD2", [])) == 0:
                pts = np.asarray([by_name["OD1"]["xyz"], by_name["OD2"]["xyz"]], dtype=float)
                anions.append(
                    {
                        "res_label": rlabel,
                        "group": "ASP_carboxylate",
                        "centroid": pts.mean(axis=0),
                        "coords": pts,
                    }
                )
        elif resname == "GLU" and "OE1" in by_name and "OE2" in by_name:
            if len(attached_hs.get("OE1", [])) == 0 and len(attached_hs.get("OE2", [])) == 0:
                pts = np.asarray([by_name["OE1"]["xyz"], by_name["OE2"]["xyz"]], dtype=float)
                anions.append(
                    {
                        "res_label": rlabel,
                        "group": "GLU_carboxylate",
                        "centroid": pts.mean(axis=0),
                        "coords": pts,
                    }
                )
        if "OXT" in by_name and "O" in by_name and len(attached_hs.get("OXT", [])) == 0:
            pts = np.asarray([by_name["O"]["xyz"], by_name["OXT"]["xyz"]], dtype=float)
            anions.append(
                {
                    "res_label": rlabel,
                    "group": "C_term_carboxylate",
                    "centroid": pts.mean(axis=0),
                    "coords": pts,
                }
            )

        # 3. Aromatic rings
        for ring_name, atom_names in _AROMATIC_RING_DEFS.get(resname, []):
            if all(k in by_name for k in atom_names):
                ring_coords = np.asarray([by_name[k]["xyz"] for k in atom_names], dtype=float)
                centroid, normal = _ring_centroid_and_normal(ring_coords)
                aromatic_rings.append(
                    {
                        "res_label": rlabel,
                        "resname": resname,
                        "ring_name": ring_name,
                        "centroid": centroid,
                        "normal": normal,
                        "coords": ring_coords,
                    }
                )

        # 4. Hydrophobic centers (C bonded only to C/S/H, plus MET SD)
        for atom in res_heavy:
            aname = atom["name"]
            elem = atom["element"]
            if elem == "C":
                nbs = bonded_heavy.get(aname, [])
                if all(nb["element"] in {"C", "S"} for nb in nbs):
                    hydrophobe_xyz.append(atom["xyz"])
                    hydrophobe_labels.append(rlabel)
            elif elem == "S" and resname == "MET" and aname == "SD":
                hydrophobe_xyz.append(atom["xyz"])
                hydrophobe_labels.append(rlabel)

    return {
        "receptor_pdb": str(receptor_pdb_path),
        "heavy_coords": np.asarray([a["xyz"] for a in heavy_atoms], dtype=float),
        "donors": donors,
        "acceptors": acceptors,
        "acceptor_coords": np.asarray([a["xyz"] for a in acceptors], dtype=float)
        if acceptors
        else np.zeros((0, 3), dtype=float),
        "cations": cations,
        "anions": anions,
        "aromatic_rings": aromatic_rings,
        "hydrophobe_coords": np.asarray(hydrophobe_xyz, dtype=float)
        if hydrophobe_xyz
        else np.zeros((0, 3), dtype=float),
        "hydrophobe_labels": hydrophobe_labels,
    }


def _collect_ligand_charged_groups(
    mol: Chem.Mol,
    coords: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group formal cationic and anionic atoms (including resonance oxygens/tetrazolates)."""
    anions: list[dict[str, Any]] = []
    cations: list[dict[str, Any]] = []
    visited_neg: set[int] = set()
    visited_pos: set[int] = set()

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        fc = atom.GetFormalCharge()
        if fc < 0 and idx not in visited_neg:
            group_idxs = {idx}
            # Check deprotonated aromatic 5-membered ring (e.g. tetrazolate)
            for ring in atom_rings:
                if idx in ring and all(mol.GetAtomWithIdx(r).GetIsAromatic() for r in ring):
                    n_in_ring = [r for r in ring if mol.GetAtomWithIdx(r).GetAtomicNum() == 7]
                    if len(n_in_ring) >= 3:
                        group_idxs.update(ring)
            # Check resonance carboxylate/sulfonate/phosphate oxygens on same central C/S/P
            if atom.GetAtomicNum() == 8:
                for nb in atom.GetNeighbors():
                    if nb.GetAtomicNum() in {6, 15, 16}:
                        for nb2 in nb.GetNeighbors():
                            if nb2.GetAtomicNum() == 8:
                                group_idxs.add(nb2.GetIdx())
            visited_neg.update(group_idxs)
            pts = coords[sorted(group_idxs)]
            anions.append({"centroid": pts.mean(axis=0), "coords": pts})

        elif fc > 0 and idx not in visited_pos:
            group_idxs = {idx}
            if atom.GetAtomicNum() == 7:
                for nb in atom.GetNeighbors():
                    if nb.GetAtomicNum() == 6 and nb.GetHybridization() == Chem.HybridizationType.SP2:
                        # Amidinium / guanidinium resonance
                        n_nbs = [
                            nb2.GetIdx()
                            for nb2 in nb.GetNeighbors()
                            if nb2.GetAtomicNum() == 7
                        ]
                        if len(n_nbs) >= 2:
                            group_idxs.update(n_nbs)
                            group_idxs.add(nb.GetIdx())
            visited_pos.update(group_idxs)
            pts = coords[sorted(group_idxs)]
            cations.append({"centroid": pts.mean(axis=0), "coords": pts})

    return cations, anions


def extract_ligand_features(mol: Chem.Mol) -> dict[str, Any]:
    """Extract HBD, HBA, ionic, aromatic, hydrophobic, and halogen-bond features."""
    work = Chem.Mol(mol)
    Chem.SanitizeMol(work)
    if work.GetNumConformers() < 1:
        raise ValueError("Ligand molecule has no 3D conformer.")

    has_explicit_h = any(a.GetAtomicNum() == 1 for a in work.GetAtoms())
    if not has_explicit_h:
        work = Chem.AddHs(work, addCoords=True)
    coords = np.asarray(work.GetConformer(0).GetPositions(), dtype=float)

    donors: list[dict[str, Any]] = []
    acceptors: list[dict[str, Any]] = []
    hydrophobe_xyz: list[np.ndarray] = []
    halogen_donors: list[dict[str, Any]] = []

    hba_smarts = Chem.MolFromSmarts(
        "[#7&!$([nX3H1])&!$([NX3]-*=O)&!$([NX3]-[#6]=[#7,#8,#16])&!$([NX3+]-[O-]),#8,#16&X2;-0,-1]"
    )
    hba_idxs = {m[0] for m in work.GetSubstructMatches(hba_smarts)}

    for atom in work.GetAtoms():
        idx = atom.GetIdx()
        z = atom.GetAtomicNum()
        if z == 1:
            continue
        xyz = coords[idx]
        nbs = atom.GetNeighbors()

        # Donors: N/O/S with explicit H neighbor
        if z in {7, 8, 16}:
            hs = [nb for nb in nbs if nb.GetAtomicNum() == 1]
            if hs:
                heavy_nbs = [nb for nb in nbs if nb.GetAtomicNum() > 1]
                is_rotatable = False
                c_parent_xyz = None
                if (
                    atom.GetHybridization() == Chem.HybridizationType.SP3
                    and len(heavy_nbs) == 1
                    and heavy_nbs[0].GetAtomicNum() == 6
                ):
                    parent = heavy_nbs[0]
                    # Exclude primary amide/carbamate NH2 conjugated to C=O/S=O
                    has_hetero_dbl = any(
                        b.GetBondTypeAsDouble() >= 1.5
                        and b.GetOtherAtom(parent).GetAtomicNum() in {7, 8, 16}
                        for b in parent.GetBonds()
                    )
                    if not has_hetero_dbl:
                        is_rotatable = True
                        c_parent_xyz = coords[parent.GetIdx()]
                for h_atom in hs:
                    donors.append(
                        {
                            "atom_idx": idx,
                            "atom_symbol": atom.GetSymbol(),
                            "heavy_xyz": xyz,
                            "h_xyz": coords[h_atom.GetIdx()],
                            "c_parent_xyz": c_parent_xyz,
                            "is_rotatable_sp3": is_rotatable,
                        }
                    )

        if idx in hba_idxs and atom.GetFormalCharge() <= 0:
            heavy_parent_xyzs = [coords[nb.GetIdx()] for nb in nbs if nb.GetAtomicNum() > 1]
            acceptors.append(
                {
                    "atom_idx": idx,
                    "atom_symbol": atom.GetSymbol(),
                    "xyz": xyz,
                    "parent_xyzs": heavy_parent_xyzs,
                }
            )

        # Hydrophobes: C bonded only to {H, C, S, F, Cl, Br, I}, heavy halogens {Cl, Br, I}, or thioether S
        if z == 6:
            if all(nb.GetAtomicNum() in {1, 6, 9, 16, 17, 35, 53} for nb in nbs):
                hydrophobe_xyz.append(xyz)
        elif z in {17, 35, 53} and any(nb.GetAtomicNum() == 6 for nb in nbs):
            hydrophobe_xyz.append(xyz)
        elif z == 16 and atom.GetFormalCharge() == 0 and len(nbs) == 2:
            if all(nb.GetAtomicNum() == 6 for nb in nbs):
                hydrophobe_xyz.append(xyz)

        # Halogen bond donors: Cl, Br, I covalently attached to C
        if z in {17, 35, 53}:
            c_nbs = [nb for nb in nbs if nb.GetAtomicNum() == 6]
            if c_nbs:
                halogen_donors.append(
                    {
                        "atom_idx": idx,
                        "element": atom.GetSymbol(),
                        "x_xyz": xyz,
                        "c_xyz": coords[c_nbs[0].GetIdx()],
                        "vdw": CCTBX_VDW_RADII[atom.GetSymbol()],
                    }
                )

    cations, anions = _collect_ligand_charged_groups(work, coords)

    aromatic_rings: list[dict[str, Any]] = []
    for ring in work.GetRingInfo().AtomRings():
        if len(ring) >= 5 and all(work.GetAtomWithIdx(r).GetIsAromatic() for r in ring):
            pts = coords[list(ring)]
            centroid, normal = _ring_centroid_and_normal(pts)
            aromatic_rings.append(
                {
                    "centroid": centroid,
                    "normal": normal,
                    "coords": pts,
                }
            )

    return {
        "donors": donors,
        "acceptors": acceptors,
        "acceptor_coords": np.asarray([a["xyz"] for a in acceptors], dtype=float)
        if acceptors
        else np.zeros((0, 3), dtype=float),
        "cations": cations,
        "anions": anions,
        "aromatic_rings": aromatic_rings,
        "hydrophobe_coords": np.asarray(hydrophobe_xyz, dtype=float)
        if hydrophobe_xyz
        else np.zeros((0, 3), dtype=float),
        "halogen_donors": halogen_donors,
    }


def _passes_hbond(
    donor: dict[str, Any],
    acc_xyz: np.ndarray,
    cutoffs: dict[str, Any],
    *,
    acc_parent_xyzs: list[np.ndarray] | None = None,
) -> tuple[bool, float, float, str]:
    """Evaluate H-bond distance + explicit/rotatable-cone/water-unbiased geometry."""
    d_da = float(np.linalg.norm(acc_xyz - donor["heavy_xyz"]))
    if d_da > cutoffs["hbond_max_da_angstrom"]:
        return False, d_da, 0.0, ""

    if donor.get("is_water_donor", False):
        if acc_parent_xyzs:
            best_lp_ang = max(_angle_deg(p_xyz, acc_xyz, donor["heavy_xyz"]) for p_xyz in acc_parent_xyzs)
        else:
            best_lp_ang = 180.0
        min_acc_ang = float(cutoffs.get("hbond_min_acceptor_angle_deg", 90.0))
        if best_lp_ang >= min_acc_ang:
            return True, d_da, best_lp_ang, "water_unbiased_donor"
        return False, d_da, best_lp_ang, ""

    d_ha = float(np.linalg.norm(acc_xyz - donor["h_xyz"]))
    dha_ang = _angle_deg(donor["heavy_xyz"], donor["h_xyz"], acc_xyz)
    if d_ha <= cutoffs["hbond_max_ha_angstrom"] and dha_ang >= cutoffs["hbond_min_dha_angle_deg"]:
        return True, d_da, dha_ang, "explicit_H"

    if donor["is_rotatable_sp3"] and donor["c_parent_xyz"] is not None:
        cone_lo, cone_hi = cutoffs["hbond_rotatable_cone_deg"]
        cone_ang = _angle_deg(donor["c_parent_xyz"], donor["heavy_xyz"], acc_xyz)
        if cone_lo <= cone_ang <= cone_hi:
            return True, d_da, cone_ang, "rotatable_sp3_cone"

    return False, d_da, dha_ang, ""


def detect_interactions(
    receptor_features: dict[str, Any],
    ligand_mol: Chem.Mol,
    ligand_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect geometric receptor-ligand interactions and build canonical fingerprints."""
    lig = ligand_features if ligand_features is not None else extract_ligand_features(ligand_mol)
    cutoffs = INTERACTION_METHOD_METADATA["cutoffs"]

    best_events: dict[tuple[str, str], dict[str, Any]] = {}

    def record(res_label: str, itype: str, dist: float, metric_label: str, detail: str) -> None:
        """Retain the shortest-distance interaction event for `(res_label, itype)`."""
        key = (res_label, itype)
        prev = best_events.get(key)
        if prev is None or dist < prev["distance_angstrom"]:
            best_events[key] = {
                "residue": res_label,
                "interaction_type": itype,
                "distance_angstrom": round(float(dist), 4),
                "geometry": metric_label,
                "detail": detail,
            }

    # 1a. H-bonds: receptor donor -> ligand acceptor
    lig_acc_coords = lig["acceptor_coords"]
    if lig_acc_coords.shape[0] > 0:
        for r_don in receptor_features["donors"]:
            dists = np.linalg.norm(lig_acc_coords - r_don["heavy_xyz"], axis=1)
            for idx in np.where(dists <= cutoffs["hbond_max_da_angstrom"])[0]:
                l_acc = lig["acceptors"][int(idx)]
                ok, d_da, ang, mode = _passes_hbond(
                    r_don,
                    l_acc["xyz"],
                    cutoffs,
                    acc_parent_xyzs=l_acc.get("parent_xyzs"),
                )
                if ok:
                    record(
                        r_don["res_label"],
                        "hbond",
                        d_da,
                        f"angle={ang:.1f}deg ({mode})",
                        f"rec:{r_don['atom_name']}->lig:{l_acc['atom_symbol']}{l_acc['atom_idx']}",
                    )

    # 1b. H-bonds: ligand donor -> receptor acceptor
    rec_acc_coords = receptor_features["acceptor_coords"]
    if rec_acc_coords.shape[0] > 0:
        for l_don in lig["donors"]:
            dists = np.linalg.norm(rec_acc_coords - l_don["heavy_xyz"], axis=1)
            for idx in np.where(dists <= cutoffs["hbond_max_da_angstrom"])[0]:
                r_acc = receptor_features["acceptors"][int(idx)]
                ok, d_da, ang, mode = _passes_hbond(l_don, r_acc["xyz"], cutoffs)
                if ok:
                    record(
                        r_acc["res_label"],
                        "hbond",
                        d_da,
                        f"angle={ang:.1f}deg ({mode})",
                        f"lig:{l_don['atom_symbol']}{l_don['atom_idx']}->rec:{r_acc['atom_name']}",
                    )

    # 2. Ionic / salt bridges
    for r_cat in receptor_features["cations"]:
        for l_ani in lig["anions"]:
            c_dist = float(np.linalg.norm(r_cat["centroid"] - l_ani["centroid"]))
            a_dist = float(
                np.linalg.norm(
                    r_cat["coords"][:, None, :] - l_ani["coords"][None, :, :], axis=2
                ).min()
            )
            if (
                c_dist <= cutoffs["ionic_max_centroid_angstrom"]
                or a_dist <= cutoffs["ionic_max_atom_pair_angstrom"]
            ):
                record(
                    r_cat["res_label"],
                    "ionic",
                    min(c_dist, a_dist),
                    f"centroid={c_dist:.2f}A,min_atom={a_dist:.2f}A",
                    f"rec_cation:{r_cat['group']}<->lig_anion",
                )
    for r_ani in receptor_features["anions"]:
        for l_cat in lig["cations"]:
            c_dist = float(np.linalg.norm(r_ani["centroid"] - l_cat["centroid"]))
            a_dist = float(
                np.linalg.norm(
                    r_ani["coords"][:, None, :] - l_cat["coords"][None, :, :], axis=2
                ).min()
            )
            if (
                c_dist <= cutoffs["ionic_max_centroid_angstrom"]
                or a_dist <= cutoffs["ionic_max_atom_pair_angstrom"]
            ):
                record(
                    r_ani["res_label"],
                    "ionic",
                    min(c_dist, a_dist),
                    f"centroid={c_dist:.2f}A,min_atom={a_dist:.2f}A",
                    f"rec_anion:{r_ani['group']}<->lig_cation",
                )

    # 3. Pi-pi stacking (parallel / offset & T-shaped)
    t_lo, t_hi = cutoffs["pi_stacking_t_shaped_angle_deg"]
    for r_ring in receptor_features["aromatic_rings"]:
        for l_ring in lig["aromatic_rings"]:
            c_dist = float(np.linalg.norm(r_ring["centroid"] - l_ring["centroid"]))
            if c_dist > cutoffs["pi_stacking_t_shaped_max_centroid_angstrom"]:
                continue
            min_atom = float(
                np.linalg.norm(
                    r_ring["coords"][:, None, :] - l_ring["coords"][None, :, :], axis=2
                ).min()
            )
            if min_atom > cutoffs["pi_stacking_max_min_atom_angstrom"]:
                continue
            cos_n = float(np.clip(np.dot(r_ring["normal"], l_ring["normal"]), -1.0, 1.0))
            raw_deg = float(np.degrees(np.arccos(cos_n)))
            tilt = min(raw_deg, 180.0 - raw_deg)
            if (
                c_dist <= cutoffs["pi_stacking_parallel_max_centroid_angstrom"]
                and tilt <= cutoffs["pi_stacking_parallel_max_tilt_deg"]
            ):
                record(
                    r_ring["res_label"],
                    "pi_stacking",
                    c_dist,
                    f"parallel tilt={tilt:.1f}deg",
                    f"rec:{r_ring['ring_name']}<->lig_arom",
                )
            elif t_lo <= raw_deg <= t_hi:
                record(
                    r_ring["res_label"],
                    "pi_stacking",
                    c_dist,
                    f"t_shaped angle={raw_deg:.1f}deg",
                    f"rec:{r_ring['ring_name']}<->lig_arom",
                )

    # 4. Cation-pi (both orientations)
    for r_cat in receptor_features["cations"]:
        for l_ring in lig["aromatic_rings"]:
            vec = r_cat["centroid"] - l_ring["centroid"]
            dist = float(np.linalg.norm(vec))
            if dist <= cutoffs["cation_pi_max_centroid_angstrom"]:
                normal_h = abs(float(np.dot(vec, l_ring["normal"])))
                lateral = float(np.sqrt(max(0.0, dist * dist - normal_h * normal_h)))
                if (
                    normal_h >= cutoffs["cation_pi_min_normal_height_angstrom"]
                    and lateral <= cutoffs["cation_pi_max_lateral_offset_angstrom"]
                ):
                    record(
                        r_cat["res_label"],
                        "cation_pi",
                        dist,
                        f"h={normal_h:.2f}A,offset={lateral:.2f}A",
                        f"rec_cation:{r_cat['group']}->lig_arom",
                    )
    for l_cat in lig["cations"]:
        for r_ring in receptor_features["aromatic_rings"]:
            vec = l_cat["centroid"] - r_ring["centroid"]
            dist = float(np.linalg.norm(vec))
            if dist <= cutoffs["cation_pi_max_centroid_angstrom"]:
                normal_h = abs(float(np.dot(vec, r_ring["normal"])))
                lateral = float(np.sqrt(max(0.0, dist * dist - normal_h * normal_h)))
                if (
                    normal_h >= cutoffs["cation_pi_min_normal_height_angstrom"]
                    and lateral <= cutoffs["cation_pi_max_lateral_offset_angstrom"]
                ):
                    record(
                        r_ring["res_label"],
                        "cation_pi",
                        dist,
                        f"h={normal_h:.2f}A,offset={lateral:.2f}A",
                        f"lig_cation->rec:{r_ring['ring_name']}",
                    )

    # 5. Hydrophobic contacts (vectorized)
    rec_hphob = receptor_features["hydrophobe_coords"]
    lig_hphob = lig["hydrophobe_coords"]
    if rec_hphob.shape[0] > 0 and lig_hphob.shape[0] > 0:
        dmat = np.linalg.norm(rec_hphob[:, None, :] - lig_hphob[None, :, :], axis=2)
        min_per_rec = dmat.min(axis=1)
        for idx in np.where(min_per_rec <= cutoffs["hydrophobic_max_angstrom"])[0]:
            rlabel = receptor_features["hydrophobe_labels"][int(idx)]
            record(
                rlabel,
                "hydrophobic",
                float(min_per_rec[int(idx)]),
                "atom_pair<=4.5A",
                "hydrophobic_contact",
            )

    # 6. Halogen bonds: ligand C-X -> receptor acceptor
    if rec_acc_coords.shape[0] > 0 and lig["halogen_donors"]:
        for hal in lig["halogen_donors"]:
            max_d = hal["vdw"] + 1.55 + cutoffs["halogen_bond_vdw_tolerance_angstrom"]
            dists = np.linalg.norm(rec_acc_coords - hal["x_xyz"], axis=1)
            for idx in np.where(dists <= max_d)[0]:
                r_acc = receptor_features["acceptors"][int(idx)]
                acc_vdw = CCTBX_VDW_RADII.get(r_acc["element"], 1.5)
                vdw_limit = hal["vdw"] + acc_vdw + cutoffs["halogen_bond_vdw_tolerance_angstrom"]
                d_xy = float(dists[int(idx)])
                if d_xy <= vdw_limit:
                    ang = _angle_deg(hal["c_xyz"], hal["x_xyz"], r_acc["xyz"])
                    if ang >= cutoffs["halogen_bond_min_angle_deg"]:
                        record(
                            r_acc["res_label"],
                            "halogen_bond",
                            d_xy,
                            f"C-{hal['element']}...{r_acc['atom_name']}={ang:.1f}deg",
                            f"lig:{hal['element']}{hal['atom_idx']}->rec:{r_acc['atom_name']}",
                        )

    events = sorted(
        best_events.values(),
        key=lambda e: (e["distance_angstrom"], e["residue"], e["interaction_type"]),
    )
    bits = {(e["residue"], e["interaction_type"]) for e in events}
    polar_aromatic_set = set(INTERACTION_METHOD_METADATA["polar_aromatic_types"])
    polar_bits = {b for b in bits if b[1] in polar_aromatic_set}
    residues = {b[0] for b in bits}

    counts_by_type = {t: 0 for t in INTERACTION_METHOD_METADATA["interaction_types"]}
    for _, itype in bits:
        counts_by_type[itype] += 1

    return {
        "events": events,
        "bits": bits,
        "polar_bits": polar_bits,
        "residues": residues,
        "counts_by_type": counts_by_type,
    }


def compute_bitset_tanimoto(bits_a: set[Any], bits_b: set[Any]) -> float:
    """Compute Tanimoto coefficient between interaction bitsets; returns 0.0 if both empty."""
    if not bits_a and not bits_b:
        return 0.0
    union_len = len(bits_a | bits_b)
    if union_len == 0:
        return 0.0
    return float(len(bits_a & bits_b) / union_len)


def _reference_geometry_table(ref_heavy: Chem.Mol) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int], float]]:
    """Collect heavy-atom bond lengths and angles from the prepared starting MMFF94 molecule."""
    conf = ref_heavy.GetConformer(0)
    bonds: dict[tuple[int, int], float] = {}
    for bond in ref_heavy.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        d = float(rdMolTransforms.GetBondLength(conf, i, j))
        bonds[(i, j)] = d
        bonds[(j, i)] = d

    angles: dict[tuple[int, int, int], float] = {}
    for center in ref_heavy.GetAtoms():
        c = center.GetIdx()
        nbs = [nb.GetIdx() for nb in center.GetNeighbors()]
        for a_i in range(len(nbs)):
            for b_i in range(a_i + 1, len(nbs)):
                i, k = nbs[a_i], nbs[b_i]
                ang = float(rdMolTransforms.GetAngleDeg(conf, i, c, k))
                angles[(i, c, k)] = ang
                angles[(k, c, i)] = ang
    return bonds, angles


def _heavy_topology_only(mol: Chem.Mol) -> Chem.Mol:
    """Create connectivity-only heavy-atom graph preserving element and valence degree."""
    rw = Chem.RWMol(Chem.RemoveHs(Chem.Mol(mol), sanitize=False))
    for atom in rw.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(0)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        atom.SetIsAromatic(False)
    for bond in rw.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    return rw.GetMol()


def audit_pose_chemistry_and_internal_geometry(
    pose_mol: Chem.Mol,
    ref_start_mol: Chem.Mol,
    receptor_heavy_coords: np.ndarray,
    box_center: tuple[float, float, float],
    box_size: tuple[float, float, float],
) -> dict[str, Any]:
    """Perform PoseBusters-parity physical chemistry and geometry QC on a docked pose."""
    cutoffs = INTERACTION_METHOD_METADATA["cutoffs"]

    work = Chem.Mol(pose_mol)
    sanitizes_cleanly = True
    try:
        Chem.SanitizeMol(work)
    except Exception:
        sanitizes_cleanly = False

    pose_heavy = Chem.RemoveHs(Chem.Mol(work), sanitize=False)
    ref_heavy = Chem.RemoveHs(Chem.Mol(ref_start_mol), sanitize=False)
    heavy_matches = pose_heavy.GetNumAtoms() == ref_heavy.GetNumAtoms()

    clash_audit = audit_pose_geometry_and_clashes(
        pose_mol=work,
        receptor_heavy_coords=receptor_heavy_coords,
        box_center=box_center,
        box_size=box_size,
        severe_receptor_clash_cutoff=cutoffs["pose_qc_severe_receptor_clash_angstrom"],
        internal_clash_cutoff=cutoffs["pose_qc_internal_clash_angstrom"],
    )

    # Bond length and angle deviations vs MMFF94 reference conformer
    max_bond_dev = None
    max_angle_dev = None
    graph_matched = False

    if heavy_matches and pose_heavy.GetNumConformers() >= 1 and ref_heavy.GetNumConformers() >= 1:
        pose_topo = _heavy_topology_only(pose_heavy)
        ref_topo = _heavy_topology_only(ref_heavy)
        matches = pose_topo.GetSubstructMatches(ref_topo, uniquify=False, maxMatches=64)
        if matches:
            graph_matched = True
            ref_bonds, ref_angles = _reference_geometry_table(ref_heavy)
            pose_conf = pose_heavy.GetConformer(0)

            pose_bond_lens: dict[tuple[int, int], float] = {}
            for bond in pose_heavy.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                d = float(rdMolTransforms.GetBondLength(pose_conf, i, j))
                pose_bond_lens[(i, j)] = d
                pose_bond_lens[(j, i)] = d

            pose_angles_vals: dict[tuple[int, int, int], float] = {}
            for center in pose_heavy.GetAtoms():
                c = center.GetIdx()
                nbs = [nb.GetIdx() for nb in center.GetNeighbors()]
                for a_i in range(len(nbs)):
                    for b_i in range(a_i + 1, len(nbs)):
                        i, k = nbs[a_i], nbs[b_i]
                        pose_angles_vals[(i, c, k)] = float(rdMolTransforms.GetAngleDeg(pose_conf, i, c, k))

            best_bdev = float("inf")
            best_adev = float("inf")
            for m in matches:
                # m[ref_idx] == pose_idx
                bdev = 0.0
                for (ri, rj), rd_len in ref_bonds.items():
                    if ri < rj:
                        pi, pj = m[ri], m[rj]
                        bdev = max(bdev, abs(pose_bond_lens[(pi, pj)] - rd_len))
                adev = 0.0
                for (ri, rc, rk), r_ang in ref_angles.items():
                    if ri < rk:
                        pi, pc, pk = m[ri], m[rc], m[rk]
                        p_ang = pose_angles_vals.get((pi, pc, pk))
                        if p_ang is None:
                            p_ang = pose_angles_vals[(pk, pc, pi)]
                        adev = max(adev, abs(p_ang - r_ang))
                if (bdev, adev) < (best_bdev, best_adev):
                    best_bdev = bdev
                    best_adev = adev
            max_bond_dev = round(best_bdev, 4) if np.isfinite(best_bdev) else 0.0
            max_angle_dev = round(best_adev, 4) if np.isfinite(best_adev) else 0.0

    # Aromatic ring planarity check
    max_arom_oop = 0.0
    if sanitizes_cleanly and pose_heavy.GetNumConformers() >= 1:
        pcoords = np.asarray(pose_heavy.GetConformer(0).GetPositions(), dtype=float)
        for ring in pose_heavy.GetRingInfo().AtomRings():
            if len(ring) >= 5 and all(pose_heavy.GetAtomWithIdx(r).GetIsAromatic() for r in ring):
                rpts = pcoords[list(ring)]
                centroid, normal = _ring_centroid_and_normal(rpts)
                oop = float(np.max(np.abs((rpts - centroid) @ normal)))
                max_arom_oop = max(max_arom_oop, oop)
    max_arom_oop = round(max_arom_oop, 4)

    bond_ok = (max_bond_dev is not None) and (max_bond_dev <= cutoffs["pose_qc_max_bond_dev_angstrom"])
    angle_ok = (max_angle_dev is not None) and (max_angle_dev <= cutoffs["pose_qc_max_angle_dev_deg"])
    arom_ok = max_arom_oop <= cutoffs["pose_qc_max_aromatic_oop_angstrom"]
    clash_ok = (
        clash_audit["inside_box"]
        and clash_audit["severe_receptor_heavy_contacts_lt_2_0A"] == 0
        and clash_audit["internal_heavy_clashes_lt_1_8A"] == 0
    )
    pose_qc_pass = bool(sanitizes_cleanly and heavy_matches and graph_matched and bond_ok and angle_ok and arom_ok and clash_ok)

    return {
        "sanitizes_cleanly": sanitizes_cleanly,
        "heavy_atom_count_matches": heavy_matches,
        "graph_isomorphism_matched": graph_matched,
        "max_bond_length_deviation_angstrom": max_bond_dev,
        "max_bond_angle_deviation_deg": max_angle_dev,
        "max_aromatic_ring_out_of_plane_angstrom": max_arom_oop,
        "inside_box": clash_audit["inside_box"],
        "min_box_margin_angstrom": clash_audit["min_box_margin_angstrom"],
        "min_receptor_heavy_distance_angstrom": clash_audit["min_receptor_heavy_distance_angstrom"],
        "severe_receptor_heavy_contacts_lt_2_0A": clash_audit["severe_receptor_heavy_contacts_lt_2_0A"],
        "min_internal_nonbonded_heavy_distance_angstrom": clash_audit["min_internal_nonbonded_heavy_distance_angstrom"],
        "internal_heavy_clashes_lt_1_8A": clash_audit["internal_heavy_clashes_lt_1_8A"],
        "pose_qc_pass": pose_qc_pass,
    }


def summarize_ensemble_clustering(
    pose_records: list[dict[str, Any]],
    cutoff_angstrom: float = 2.0,
) -> dict[str, Any]:
    """Run full-ensemble RMSD clustering over all docked poses and summarize dominance."""
    if not pose_records:
        raise ValueError("Cannot cluster empty pose_records.")
    clusters = cluster_poses_by_rmsd(pose_records, cutoff_angstrom=cutoff_angstrom)
    total_poses = len(pose_records)
    largest_cluster = max(clusters, key=lambda c: (c["size"], -c["best_score_kcal_mol"]))
    top1_recs = [r for r in pose_records if int(r["mode"]) == 1]
    largest_keys = {(m["seed"], m["mode"]) for m in largest_cluster["members"]}
    top1_in_largest = sum(1 for r in top1_recs if (int(r["seed"]), int(r["mode"])) in largest_keys)
    return {
        "all_poses_count": total_poses,
        "all_poses_distinct_clusters_2_0A": len(clusters),
        "all_poses_cluster1_size": clusters[0]["size"],
        "all_poses_cluster1_occupancy": clusters[0]["occupancy_fraction"],
        "all_poses_largest_cluster_id": largest_cluster["cluster_id"],
        "all_poses_largest_cluster_size": largest_cluster["size"],
        "all_poses_largest_cluster_occupancy": largest_cluster["occupancy_fraction"],
        "all_poses_largest_cluster_distinct_seeds": largest_cluster["distinct_seed_count"],
        "top1_in_largest_cluster_fraction": round(top1_in_largest / max(len(top1_recs), 1), 4),
    }
