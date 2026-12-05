"""Pure-Python + NumPy structural QC helpers for receptor heavy-atom and Reduce checks.

This module intentionally avoids top-level gemmi/cctbx imports so both the
project Conda environment and Phenix's embedded Python can import and test it.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np

CCTBX_VDW_RADII: dict[str, float] = {
    "H": 1.2,
    "D": 1.2,
    "C": 1.775,
    "N": 1.5,
    "O": 1.45,
    "S": 1.8,
    "P": 1.9,
    "F": 1.47,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
}

_BACKBONE_BONDS = (
    ("N", "CA"),
    ("CA", "C"),
    ("C", "O"),
    ("C", "OXT"),
)

_SIDECHAIN_BONDS: dict[str, tuple[tuple[str, str], ...]] = {
    "GLY": (),
    "ALA": (("CA", "CB"),),
    "VAL": (("CA", "CB"), ("CB", "CG1"), ("CB", "CG2")),
    "LEU": (("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2")),
    "ILE": (("CA", "CB"), ("CB", "CG1"), ("CB", "CG2"), ("CG1", "CD1")),
    "SER": (("CA", "CB"), ("CB", "OG")),
    "THR": (("CA", "CB"), ("CB", "OG1"), ("CB", "CG2")),
    "CYS": (("CA", "CB"), ("CB", "SG")),
    "MET": (("CA", "CB"), ("CB", "CG"), ("CG", "SD"), ("SD", "CE")),
    "PRO": (("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "N")),
    "ASP": (("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")),
    "ASN": (("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "ND2")),
    "GLU": (("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2")),
    "GLN": (("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "NE2")),
    "LYS": (("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ")),
    "ARG": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD"),
        ("CD", "NE"),
        ("NE", "CZ"),
        ("CZ", "NH1"),
        ("CZ", "NH2"),
    ),
    "HIS": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "ND1"),
        ("CG", "CD2"),
        ("ND1", "CE1"),
        ("CD2", "NE2"),
        ("CE1", "NE2"),
    ),
    "PHE": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD1"),
        ("CG", "CD2"),
        ("CD1", "CE1"),
        ("CD2", "CE2"),
        ("CE1", "CZ"),
        ("CE2", "CZ"),
    ),
    "TYR": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD1"),
        ("CG", "CD2"),
        ("CD1", "CE1"),
        ("CD2", "CE2"),
        ("CE1", "CZ"),
        ("CE2", "CZ"),
        ("CZ", "OH"),
    ),
    "TRP": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD1"),
        ("CG", "CD2"),
        ("CD1", "NE1"),
        ("NE1", "CE2"),
        ("CD2", "CE2"),
        ("CD2", "CE3"),
        ("CE2", "CZ2"),
        ("CE3", "CZ3"),
        ("CZ2", "CH2"),
        ("CZ3", "CH2"),
    ),
}

STANDARD_AA_HEAVY_BONDS: dict[str, tuple[tuple[str, str], ...]] = {
    resname: _BACKBONE_BONDS + sidechain for resname, sidechain in _SIDECHAIN_BONDS.items()
}

EXPECTED_REDUCE_INTERNAL_H: dict[str, int] = {
    "ALA": 5,
    "ARG": 13,
    "ASN": 6,
    "ASP": 4,
    "CYS": 5,
    "GLN": 8,
    "GLU": 6,
    "GLY": 3,
    "HIS": 7,
    "ILE": 11,
    "LEU": 11,
    "LYS": 13,
    "MET": 9,
    "PHE": 9,
    "PRO": 7,
    "SER": 5,
    "THR": 7,
    "TRP": 10,
    "TYR": 9,
    "VAL": 9,
}


def _normalize_element(raw_element: str, atom_name: str) -> str:
    candidate = raw_element.strip()
    if not candidate:
        stripped = atom_name.strip().lstrip("0123456789")
        candidate = stripped[:1] if stripped else ""
    if not candidate:
        raise ValueError(f"Cannot infer element for atom {atom_name!r}.")
    if len(candidate) == 1:
        return candidate.upper()
    return candidate[0].upper() + candidate[1:].lower()


def _split_res_id(res_id: str) -> tuple[int, str]:
    match = re.match(r"^\s*(-?\d+)(.*)$", res_id.strip())
    if not match:
        raise ValueError(f"Unrecognized residue identifier: {res_id!r}")
    return int(match.group(1)), match.group(2).strip()


def parse_pdb_atoms(pdb_path: str | Path, include_hydrogens: bool = False) -> list[dict[str, Any]]:
    """Parse ATOM/HETATM records from a PDB file into normalized atom dicts."""
    atoms: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    with Path(pdb_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            name = line[12:16].strip()
            altloc = line[16].strip()
            resname = line[17:20].strip()
            chain = line[21].strip()
            resseq_str = line[22:26].strip()
            icode = line[26].strip()
            res_id = f"{resseq_str}{icode}"
            raw_elem = line[76:78] if len(line) >= 78 else ""
            element = _normalize_element(raw_elem, name)
            is_hydrogen = element in {"H", "D"}
            if is_hydrogen and not include_hydrogens:
                continue
            xyz = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=float,
            )
            key = (chain, res_id, name) if not altloc else (chain, res_id, name)
            if altloc and altloc != "A":
                raise ValueError(f"Unexpected alternate conformation {altloc!r} at {key}")
            if key in seen:
                raise ValueError(f"Duplicate atom identity in {pdb_path}: {key}")
            seen.add(key)
            atoms.append(
                {
                    "chain": chain,
                    "resseq": int(resseq_str),
                    "resseq_str": resseq_str,
                    "icode": icode,
                    "res_id": res_id,
                    "resname": resname,
                    "name": name,
                    "element": element,
                    "is_hydrogen": is_hydrogen,
                    "xyz": xyz,
                    "key": (chain, res_id, name),
                }
            )
    return atoms


def parse_sdf_heavy_atoms(sdf_path: str | Path) -> list[dict[str, Any]]:
    """Parse V2000 SDF heavy atoms preserving coordinates and elements."""
    lines = Path(sdf_path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Invalid SDF file: {sdf_path}")
    counts = lines[3]
    try:
        n_atoms = int(counts[:3])
    except ValueError as exc:
        raise ValueError(f"Unsupported SDF counts line: {counts!r}") from exc
    if len(lines) < 4 + n_atoms:
        raise ValueError(f"Truncated SDF atom block in {sdf_path}")
    atoms: list[dict[str, Any]] = []
    for idx in range(n_atoms):
        atom_line = lines[4 + idx]
        parts = atom_line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed SDF atom line: {atom_line!r}")
        element = _normalize_element(parts[3], parts[3])
        if element in {"H", "D"}:
            continue
        xyz = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=float)
        atoms.append(
            {
                "name": f"{element}{idx + 1}",
                "element": element,
                "xyz": xyz,
                "index": idx,
            }
        )
    return atoms


def build_chemical_graph_exclusions(
    atoms: list[dict[str, Any]],
    max_hops: int = 3,
) -> dict[int, set[int]]:
    """Return index -> set of atom indices within max_hops covalent bonds."""
    index_by_key = {atom["key"]: idx for idx, atom in enumerate(atoms)}
    neighbors: list[set[int]] = [set() for _ in atoms]

    def _connect(i: int, j: int) -> None:
        neighbors[i].add(j)
        neighbors[j].add(i)

    # Group residues in file order by chain.
    chain_residues: dict[str, list[tuple[int, str, str, str]]] = {}
    seen_res: set[tuple[str, str]] = set()
    for atom in atoms:
        res_key = (atom["chain"], atom["res_id"])
        if res_key in seen_res:
            continue
        seen_res.add(res_key)
        chain_residues.setdefault(atom["chain"], []).append(
            (atom["resseq"], atom["icode"], atom["res_id"], atom["resname"])
        )

    for chain, residues in chain_residues.items():
        for _, _, res_id, resname in residues:
            bonds = STANDARD_AA_HEAVY_BONDS.get(resname)
            if bonds is None:
                raise ValueError(f"Unsupported residue {resname} in chemical-graph check.")
            for a_name, b_name in bonds:
                i = index_by_key.get((chain, res_id, a_name))
                j = index_by_key.get((chain, res_id, b_name))
                if i is not None and j is not None:
                    _connect(i, j)

        for prev_res, next_res in zip(residues, residues[1:]):
            prev_num, prev_ic, prev_id, _ = prev_res
            next_num, next_ic, next_id, _ = next_res
            if prev_ic or next_ic or next_num != prev_num + 1:
                continue
            c_idx = index_by_key.get((chain, prev_id, "C"))
            n_idx = index_by_key.get((chain, next_id, "N"))
            if c_idx is None or n_idx is None:
                continue
            if float(np.linalg.norm(atoms[c_idx]["xyz"] - atoms[n_idx]["xyz"])) < 1.9:
                _connect(c_idx, n_idx)

    cys_sg = [
        idx
        for idx, atom in enumerate(atoms)
        if atom["resname"] == "CYS" and atom["name"] == "SG"
    ]
    for pos, i in enumerate(cys_sg):
        for j in cys_sg[pos + 1 :]:
            if float(np.linalg.norm(atoms[i]["xyz"] - atoms[j]["xyz"])) < 2.3:
                _connect(i, j)

    excluded: dict[int, set[int]] = {}
    for idx in range(len(atoms)):
        visited = {idx}
        frontier = {idx}
        for _ in range(max_hops):
            frontier = {nbr for node in frontier for nbr in neighbors[node]} - visited
            visited.update(frontier)
        excluded[idx] = visited
    return excluded


def check_heavy_atom_contacts(
    atoms: list[dict[str, Any]],
    target_atom_keys: set[tuple[str, str, str]],
    reference_atoms: list[dict[str, Any]] | None = None,
    max_vdw_overlap: float = 0.4,
    min_distance: float = 2.5,
) -> dict[str, Any]:
    """Audit non-excluded heavy-atom distances/vdW overlaps for target atoms."""
    if any(atom["is_hydrogen"] for atom in atoms):
        raise ValueError("check_heavy_atom_contacts expects heavy atoms only.")
    key_to_idx = {atom["key"]: idx for idx, atom in enumerate(atoms)}
    missing = sorted(target_atom_keys - set(key_to_idx))
    if missing:
        raise ValueError(f"Target keys missing from structure: {missing[:5]}")
    excluded = build_chemical_graph_exclusions(atoms, max_hops=3)

    xyz = np.array([atom["xyz"] for atom in atoms], dtype=float)
    radii = np.array([CCTBX_VDW_RADII[atom["element"]] for atom in atoms], dtype=float)
    target_indices = sorted(key_to_idx[key] for key in target_atom_keys)

    if reference_atoms:
        ref_xyz = np.array([atom["xyz"] for atom in reference_atoms], dtype=float)
        ref_radii = np.array([CCTBX_VDW_RADII[atom["element"]] for atom in reference_atoms], dtype=float)
    else:
        ref_xyz = None
        ref_radii = None

    collisions: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    shortest_by_res: dict[tuple[str, str], dict[str, Any]] = {}
    global_min_dist = math.inf
    global_max_ov = -math.inf

    for i in target_indices:
        res_key = (atoms[i]["chain"], atoms[i]["res_id"])
        dists = np.linalg.norm(xyz - xyz[i], axis=1)
        overlaps = radii[i] + radii - dists
        excl_list = list(excluded[i])
        dists[excl_list] = np.inf
        overlaps[excl_list] = -np.inf

        min_j = int(np.argmin(dists))
        min_d = float(dists[min_j])
        min_pair_ov = float(overlaps[min_j])
        max_ov = float(np.max(overlaps))
        global_min_dist = min(global_min_dist, min_d)
        global_max_ov = max(global_max_ov, max_ov)

        current_best = shortest_by_res.get(res_key)
        if current_best is None or min_d < current_best["distance_angstrom"]:
            shortest_by_res[res_key] = {
                "chain": res_key[0],
                "residue": res_key[1],
                "resname": atoms[i]["resname"],
                "atom_1": list(atoms[i]["key"]),
                "atom_2": list(atoms[min_j]["key"]),
                "atom_2_resname": atoms[min_j]["resname"],
                "distance_angstrom": round(min_d, 4),
                "vdw_overlap_angstrom": round(min_pair_ov, 4),
                "source": "protein",
            }

        violating = np.flatnonzero((overlaps > max_vdw_overlap) | (dists < min_distance))
        for j in violating.tolist():
            pair = (min(i, j), max(i, j))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            collisions.append(
                {
                    "atom_1": list(atoms[i]["key"]),
                    "atom_1_resname": atoms[i]["resname"],
                    "atom_2": list(atoms[j]["key"]),
                    "atom_2_resname": atoms[j]["resname"],
                    "distance_angstrom": round(float(dists[j]), 4),
                    "vdw_overlap_angstrom": round(float(overlaps[j]), 4),
                    "source": "protein",
                }
            )

        if ref_xyz is not None and ref_radii is not None:
            ref_dists = np.linalg.norm(ref_xyz - xyz[i], axis=1)
            ref_overlaps = radii[i] + ref_radii - ref_dists
            ref_min_j = int(np.argmin(ref_dists))
            ref_min_d = float(ref_dists[ref_min_j])
            global_min_dist = min(global_min_dist, ref_min_d)
            global_max_ov = max(global_max_ov, float(np.max(ref_overlaps)))

            current_best = shortest_by_res.get(res_key)
            if current_best is None or ref_min_d < current_best["distance_angstrom"]:
                shortest_by_res[res_key] = {
                    "chain": res_key[0],
                    "residue": res_key[1],
                    "resname": atoms[i]["resname"],
                    "atom_1": list(atoms[i]["key"]),
                    "atom_2": ["KNT", "ref", reference_atoms[ref_min_j]["name"]],
                    "atom_2_resname": "KNT",
                    "distance_angstrom": round(ref_min_d, 4),
                    "vdw_overlap_angstrom": round(float(ref_overlaps[ref_min_j]), 4),
                    "source": "reference_ligand",
                }

            ref_viol = np.flatnonzero((ref_overlaps > max_vdw_overlap) | (ref_dists < min_distance))
            for j in ref_viol.tolist():
                collisions.append(
                    {
                        "atom_1": list(atoms[i]["key"]),
                        "atom_1_resname": atoms[i]["resname"],
                        "atom_2": ["KNT", "ref", reference_atoms[j]["name"]],
                        "atom_2_resname": "KNT",
                        "distance_angstrom": round(float(ref_dists[j]), 4),
                        "vdw_overlap_angstrom": round(float(ref_overlaps[j]), 4),
                        "source": "reference_ligand",
                    }
                )

    collisions.sort(key=lambda row: (row["distance_angstrom"], -row["vdw_overlap_angstrom"]))
    per_residue = sorted(
        shortest_by_res.values(),
        key=lambda row: (row["chain"], _split_res_id(row["residue"])),
    )
    return {
        "max_vdw_overlap_threshold_angstrom": max_vdw_overlap,
        "min_distance_threshold_angstrom": min_distance,
        "collision_count": len(collisions),
        "collisions": collisions,
        "global_min_target_distance_angstrom": round(global_min_dist, 4) if math.isfinite(global_min_dist) else None,
        "global_max_target_vdw_overlap_angstrom": round(global_max_ov, 4) if math.isfinite(global_max_ov) else None,
        "per_residue_shortest": per_residue,
    }


def parse_molprobity_artifact_checks(molprobity_out_text: str, molprobity_log_text: str) -> dict[str, Any]:
    """Extract Min Nonbonded Distance and Phenix linking / Misc. bond warnings."""
    min_nb_match = re.search(r"Min Nonbonded Distance\s*:\s*([\d.]+)", molprobity_out_text)
    if not min_nb_match:
        raise ValueError("Missing 'Min Nonbonded Distance' in molprobity.out")
    min_nonbonded = float(min_nb_match.group(1))

    misc_matches = re.findall(
        r"Misc\.\s+bond\s*:\s*bond\s+([\d.]+)\s*/\s*([\d.]+)\s*\(\s*(\d+)\s*\)",
        molprobity_out_text,
    )
    misc_bond_count = sum(int(count) for _, _, count in misc_matches)

    custom_matches = re.findall(r"Number of custom bonds:\s*simple\s*=\s*(\d+)", molprobity_log_text)
    additional_matches = re.findall(r"Number of additional bonds:\s*simple\s*=\s*(\d+)", molprobity_log_text)
    disulfide_matches = re.findall(r"Number of disulfides:\s*simple\s*=\s*(\d+)", molprobity_log_text)

    if not custom_matches:
        raise ValueError("Missing custom bond counts in molprobity.log")

    return {
        "min_nonbonded_distance_angstrom": min_nonbonded,
        "misc_bond_count": misc_bond_count,
        "misc_bond_details": [
            {"rmsd_angstrom": float(rmsd), "z_score": float(z), "count": int(count)}
            for rmsd, z, count in misc_matches
        ],
        "custom_bonds_simple": int(custom_matches[-1]),
        "additional_bonds_simple": int(additional_matches[-1]) if additional_matches else 0,
        "disulfides_simple": int(disulfide_matches[-1]) if disulfide_matches else 0,
    }


def audit_reduce_hydrogen_counts(atoms_with_h: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every amino-acid residue received expected Reduce hydrogen counts."""
    residues_in_order: list[tuple[str, str, str]] = []
    atoms_by_res: dict[tuple[str, str], list[dict[str, Any]]] = {}
    resname_by_res: dict[tuple[str, str], str] = {}
    chain_first_res: dict[str, str] = {}

    for atom in atoms_with_h:
        rk = (atom["chain"], atom["res_id"])
        if rk not in atoms_by_res:
            atoms_by_res[rk] = []
            resname_by_res[rk] = atom["resname"]
            residues_in_order.append((atom["chain"], atom["res_id"], atom["resname"]))
            chain_first_res.setdefault(atom["chain"], atom["res_id"])
        atoms_by_res[rk].append(atom)

    cys_sg = [
        atom
        for atom in atoms_with_h
        if atom["resname"] == "CYS" and atom["name"] == "SG" and not atom["is_hydrogen"]
    ]
    disulfide_residues: set[tuple[str, str]] = set()
    for pos, a in enumerate(cys_sg):
        for b in cys_sg[pos + 1 :]:
            if float(np.linalg.norm(a["xyz"] - b["xyz"])) < 2.3:
                disulfide_residues.add((a["chain"], a["res_id"]))
                disulfide_residues.add((b["chain"], b["res_id"]))

    anomalies: list[dict[str, Any]] = []
    for chain, res_id, resname in residues_in_order:
        if resname not in EXPECTED_REDUCE_INTERNAL_H:
            raise ValueError(f"Unsupported residue {resname} in Reduce hydrogen audit.")
        rk = (chain, res_id)
        base = EXPECTED_REDUCE_INTERNAL_H[resname]
        is_n_term = chain_first_res[chain] == res_id
        if resname == "CYS" and rk in disulfide_residues:
            allowed = {4}
        elif resname == "HIS":
            allowed = {7, 8}
        elif is_n_term and resname == "PRO":
            allowed = {base, base + 1}
        elif is_n_term:
            allowed = {base - 1, base, base + 2}
        else:
            allowed = {base}

        if is_n_term and resname == "CYS" and rk in disulfide_residues:
            allowed = {3, 4, 6}

        h_names = sorted(atom["name"] for atom in atoms_by_res[rk] if atom["is_hydrogen"])
        if len(h_names) not in allowed:
            anomalies.append(
                {
                    "chain": chain,
                    "residue": res_id,
                    "resname": resname,
                    "is_n_terminus": is_n_term,
                    "is_disulfide": rk in disulfide_residues,
                    "observed_h_count": len(h_names),
                    "expected_h_allowed": sorted(allowed),
                    "observed_h_names": h_names,
                }
            )

    return {
        "total_residues": len(residues_in_order),
        "disulfide_residues": [
            {"chain": chain, "residue": res_id}
            for chain, res_id in sorted(disulfide_residues)
        ],
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
    }


def phenix_atom_identity(atom: Any) -> tuple[str, str, str]:
    """Return canonical `(chain_id, res_id, atom_name)` tuple for a Phenix iotbx atom.

    Args:
        atom: Phenix `iotbx.pdb` atom object.

    Returns:
        Three-element tuple `(chain_id, res_id, atom_name)`.
    """
    group = atom.parent()
    residue = group.parent()
    return (
        residue.parent().id,
        residue.resseq.strip() + residue.icode.strip(),
        atom.name.strip(),
    )


def anchor_basis(coordinates: dict[str, np.ndarray]) -> np.ndarray:
    """Construct a right-handed orthonormal 3x3 frame from backbone `(CB, CA, N)` coordinates.

    Args:
        coordinates: Mapping containing `"CB"`, `"CA"`, and `"N"` 3D NumPy vectors.

    Returns:
        Orthonormal 3x3 basis matrix with columns `[e1, e2, e3]`.

    Raises:
        ValueError: If the three anchor points are collinear or non-finite.
    """
    cb, ca, n = (coordinates[name] for name in ("CB", "CA", "N"))
    first = ca - cb
    first = first / np.linalg.norm(first)
    second = n - cb
    second = second - np.dot(second, first) * first
    second = second / np.linalg.norm(second)
    result = np.column_stack([first, second, np.cross(first, second)])
    if (
        not np.isfinite(result).all()
        or not np.allclose(result.T @ result, np.eye(3), atol=1e-10)
        or np.linalg.det(result) < 0.99999
    ):
        raise ValueError("Invalid local anchor frame.")
    return result


def rotate_points(
    points: np.ndarray,
    axis_start: np.ndarray,
    axis_end: np.ndarray,
    indices: list[int],
    degrees: float,
) -> np.ndarray:
    """Rotate selected atom coordinates around a directed bond axis by Rodrigues' formula.

    Args:
        points: `(N, 3)` coordinate array.
        axis_start: 3D origin vector of the rotation axis.
        axis_end: 3D endpoint vector defining the axis direction.
        indices: Row indices in `points` to rotate (all other rows remain unchanged).
        degrees: Rotation angle in degrees.

    Returns:
        Copy of `points` with `indices` rotated around `axis_end - axis_start`.
    """
    result = points.copy()
    direction = axis_end - axis_start
    direction = direction / np.linalg.norm(direction)
    theta = np.radians(degrees)
    v = points[indices] - axis_start
    result[indices] = (
        axis_start
        + v * np.cos(theta)
        + np.cross(direction, v) * np.sin(theta)
        + np.outer(v @ direction, direction) * (1.0 - np.cos(theta))
    )
    return result


def parse_molprobity_summary_metrics(molprobity_out_text: str) -> dict[str, float]:
    """Parse summary statistics from `phenix.molprobity` text output.

    Args:
        molprobity_out_text: Full contents of `molprobity.out`.

    Returns:
        Dictionary of parsed numerical summary metrics.

    Raises:
        ValueError: If any expected MolProbity summary line is absent.
    """
    tail = molprobity_out_text.rsplit("Summary", 1)[-1]
    patterns = {
        "clashscore": r"Clashscore\s*=\s*([\d.]+)",
        "rotamer_outliers_percent": r"Rotamer outliers\s*=\s*([\d.]+)",
        "ramachandran_outliers_percent": r"Ramachandran outliers\s*=\s*([\d.]+)",
        "ramachandran_favored_percent": r"favored\s*=\s*([\d.]+)",
        "bond_rmsd_angstrom": r"RMS\(bonds\)\s*=\s*([\d.]+)",
        "angle_rmsd_degrees": r"RMS\(angles\)\s*=\s*([\d.]+)",
        "molprobity_score": r"MolProbity score\s*=\s*([\d.]+)",
    }
    result: dict[str, float] = {}
    for field, pattern in patterns.items():
        match = re.search(pattern, tail)
        if not match:
            raise ValueError(f"Missing summary metric {field}")
        result[field] = float(match.group(1))
    return result


def parse_molprobity_geometry_outliers(
    molprobity_out_text: str,
    title: str,
    atom_count: int,
    reconstructed_atoms: set[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Parse bond-length, bond-angle, or dihedral outlier sections from `molprobity.out`.

    Args:
        molprobity_out_text: Full contents of `molprobity.out`.
        title: Section header title (`"Bond lengths"`, `"Bond angles"`, or `"Dihedral angles"`).
        atom_count: Number of atoms per geometry restraint (`2`, `3`, or `4`).
        reconstructed_atoms: Set of `(chain, residue, atom)` keys flagged as reconstructed.

    Returns:
        List of parsed geometry outlier records.

    Raises:
        ValueError: If the section header is missing or an atom group is malformed.
    """
    match = re.search(
        r"-{5,}\s*" + re.escape(title) + r"\s*-{5,}(.*?)(?=\n\s*-{5,}|\Z)",
        molprobity_out_text,
        re.S,
    )
    if not match:
        raise ValueError(f"Missing geometry section: {title}")
    rows: list[dict[str, Any]] = []
    atoms: list[dict[str, str]] = []
    for line in match.group(1).splitlines():
        atom = re.match(r"^\s+(\S+)\s+(-?\d+\w?)\s+([A-Z]{3})\s+(\S+)(.*)$", line)
        if not atom:
            continue
        chain, residue, resname, name, remainder = atom.groups()
        atoms.append({"chain": chain, "residue": residue, "resname": resname, "atom": name})
        if remainder.strip():
            numbers = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", remainder)
            if len(atoms) != atom_count or len(numbers) != 6:
                raise ValueError(f"Unrecognized geometry row: {line}")
            rows.append(
                {
                    "atoms": atoms,
                    "ideal": float(numbers[0]),
                    "model": float(numbers[1]),
                    "deviation_sigma": float(numbers[-1]),
                    "involves_reconstructed_atom": any(
                        (a["chain"], a["residue"], a["atom"]) in reconstructed_atoms
                        for a in atoms
                    ),
                }
            )
            atoms = []
    if atoms:
        raise ValueError("Incomplete geometry atom group.")
    return rows

