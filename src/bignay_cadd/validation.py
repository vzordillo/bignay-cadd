"""Receptor-frame symmetry-corrected RMSD, pose geometry QC, and pose clustering."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign


def _validate_box(center: tuple[float, float, float], size: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    center_arr = np.asarray(center, dtype=float)
    size_arr = np.asarray(size, dtype=float)
    if center_arr.shape != (3,) or size_arr.shape != (3,):
        raise ValueError("Box center and size must each have length 3.")
    if not np.isfinite(center_arr).all() or not np.isfinite(size_arr).all():
        raise ValueError("Box center and size must be finite numbers.")
    if (size_arr <= 0.0).any():
        raise ValueError("Box sizes must all be strictly positive.")
    return center_arr, size_arr


def verify_reference_inside_box(
    ref_sdf_path: Path,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> dict[str, Any]:
    """Verify every heavy atom in a reference crystal SDF lies inside the configured box."""
    center_arr, size_arr = _validate_box(center, size)
    half = size_arr / 2.0
    supplier = Chem.SDMolSupplier(str(ref_sdf_path), removeHs=True)
    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError(f"Expected exactly 1 valid reference molecule in {ref_sdf_path}")
    mol = supplier[0]
    if mol.GetNumConformers() < 1:
        raise ValueError(f"Reference molecule lacks 3D coordinates: {ref_sdf_path}")
    coords = np.asarray(mol.GetConformer(0).GetPositions(), dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError(f"Non-finite coordinates in {ref_sdf_path}")
    offsets = np.abs(coords - center_arr)
    margins = half - offsets.max(axis=0)
    all_inside = bool((margins >= 0.0).all())
    return {
        "reference_sdf": str(ref_sdf_path),
        "heavy_atom_count": int(mol.GetNumAtoms()),
        "bounds_min_angstrom": [round(float(v), 4) for v in coords.min(axis=0)],
        "bounds_max_angstrom": [round(float(v), 4) for v in coords.max(axis=0)],
        "min_margin_per_axis_angstrom": [round(float(v), 4) for v in margins],
        "all_reference_heavy_atoms_inside": all_inside,
    }


def _element_connectivity_mol(heavy_mol: Chem.Mol) -> Chem.Mol:
    """Build an element-and-connectivity-only RDKit graph ignoring charge and bond orders."""
    rw = Chem.RWMol()
    for atom in heavy_mol.GetAtoms():
        clean = Chem.Atom(atom.GetAtomicNum())
        clean.SetNoImplicit(True)
        rw.AddAtom(clean)
    for bond in heavy_mol.GetBonds():
        rw.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol


def _adjacency_matrix(mol: Chem.Mol) -> np.ndarray:
    n = mol.GetNumAtoms()
    adj = np.zeros((n, n), dtype=np.int8)
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        adj[u, v] = 1
        adj[v, u] = 1
    return adj


def _verify_bijections(
    matches: tuple[tuple[int, ...], ...],
    prb_heavy: Chem.Mol,
    ref_heavy: Chem.Mol,
) -> list[list[tuple[int, int]]]:
    n = prb_heavy.GetNumAtoms()
    prb_z = [a.GetAtomicNum() for a in prb_heavy.GetAtoms()]
    ref_z = [a.GetAtomicNum() for a in ref_heavy.GetAtoms()]
    prb_adj = _adjacency_matrix(prb_heavy)
    ref_adj = _adjacency_matrix(ref_heavy)

    maps: list[list[tuple[int, int]]] = []
    for match in matches:
        if len(match) != n or len(set(match)) != n:
            raise ValueError("Non-bijective substructure match encountered.")
        if any(prb_z[i] != ref_z[match[i]] for i in range(n)):
            raise ValueError("Element mismatch inside heavy-atom bijection.")
        idx = list(match)
        if not np.array_equal(prb_adj, ref_adj[np.ix_(idx, idx)]):
            raise ValueError("Adjacency mismatch inside heavy-atom bijection.")
        maps.append([(i, match[i]) for i in range(n)])
    return maps


def _numpy_rmsd_and_max_disp(
    prb_coords: np.ndarray,
    ref_coords: np.ndarray,
    maps: list[list[tuple[int, int]]],
) -> tuple[float, float, list[tuple[int, int]]]:
    best_rms = float("inf")
    best_max_disp = float("inf")
    best_map: list[tuple[int, int]] = maps[0]
    for mapping in maps:
        p_idx = [p for p, _ in mapping]
        r_idx = [r for _, r in mapping]
        diffs = prb_coords[p_idx] - ref_coords[r_idx]
        sq_norms = np.sum(diffs * diffs, axis=1)
        rms = float(np.sqrt(np.mean(sq_norms)))
        if rms < best_rms:
            best_rms = rms
            best_max_disp = float(np.sqrt(np.max(sq_norms)))
            best_map = mapping
    return best_rms, best_max_disp, best_map


def compute_receptor_frame_rmsd(
    probe_mol: Chem.Mol,
    ref_mol: Chem.Mol,
    allow_protonation_mismatch: bool = True,
) -> dict[str, Any]:
    """Compute receptor-frame symmetry-corrected heavy-atom RMSD without pose superposition."""
    if probe_mol.GetNumConformers() < 1 or ref_mol.GetNumConformers() < 1:
        raise ValueError("Both probe and reference molecules must contain 3D conformers.")

    prb_heavy = Chem.RemoveHs(Chem.Mol(probe_mol))
    ref_heavy = Chem.RemoveHs(Chem.Mol(ref_mol))
    n_prb = prb_heavy.GetNumAtoms()
    n_ref = ref_heavy.GetNumAtoms()
    if n_prb == 0 or n_prb != n_ref:
        raise ValueError(f"Heavy-atom count mismatch: probe={n_prb}, ref={n_ref}")

    prb_coords = np.asarray(prb_heavy.GetConformer(0).GetPositions(), dtype=float)
    ref_coords = np.asarray(ref_heavy.GetConformer(0).GetPositions(), dtype=float)
    if not np.isfinite(prb_coords).all() or not np.isfinite(ref_coords).all():
        raise ValueError("Non-finite coordinates encountered during RMSD calculation.")

    strict_matches = ref_heavy.GetSubstructMatches(prb_heavy, uniquify=False, useChirality=True)
    if not strict_matches and not allow_protonation_mismatch:
        raise ValueError("Strict heavy-atom molecular graphs do not match and protonation mismatch is disallowed.")

    strict_rms: float | None = None
    max_discrepancy = 0.0
    if strict_matches:
        strict_maps = _verify_bijections(strict_matches, prb_heavy, ref_heavy)
        strict_rms = float(rdMolAlign.CalcRMS(prb_heavy, ref_heavy, map=strict_maps))
        np_strict, _, _ = _numpy_rmsd_and_max_disp(prb_coords, ref_coords, strict_maps)
        discrepancy = abs(strict_rms - np_strict)
        max_discrepancy = max(max_discrepancy, discrepancy)
        if discrepancy >= 1e-9:
            raise AssertionError(f"CalcRMS strict mismatch vs NumPy: {discrepancy}")

    prb_topo = _element_connectivity_mol(prb_heavy)
    ref_topo = _element_connectivity_mol(ref_heavy)
    topo_matches = ref_topo.GetSubstructMatches(prb_topo, uniquify=False)
    if not topo_matches:
        raise ValueError("Element-and-connectivity heavy-atom graphs are not isomorphic.")

    topo_maps = _verify_bijections(topo_matches, prb_heavy, ref_heavy)
    topo_rms = float(rdMolAlign.CalcRMS(prb_heavy, ref_heavy, map=topo_maps))
    np_topo, max_atom_disp, best_map = _numpy_rmsd_and_max_disp(prb_coords, ref_coords, topo_maps)
    discrepancy = abs(topo_rms - np_topo)
    max_discrepancy = max(max_discrepancy, discrepancy)
    if discrepancy >= 1e-9:
        raise AssertionError(f"CalcRMS topology mismatch vs NumPy: {discrepancy}")

    return {
        "rmsd_heavy_symmetry_angstrom": round(topo_rms, 6),
        "rmsd_strict_graph_angstrom": round(strict_rms, 6) if strict_rms is not None else None,
        "max_heavy_atom_displacement_angstrom": round(max_atom_disp, 6),
        "mapping_mode": "strict_and_topology" if strict_matches else "protonation_normalized_topology",
        "protonation_mismatch": len(strict_matches) == 0,
        "strict_match_count": len(strict_matches),
        "topology_match_count": len(topo_matches),
        "numpy_max_discrepancy_angstrom": max_discrepancy,
        "best_mapping_first5": best_map[:5],
    }


def load_pdbqt_heavy_coords(pdbqt_path: Path) -> np.ndarray:
    """Extract heavy-atom coordinates (exclude H and HD) from a receptor PDBQT."""
    coords: list[list[float]] = []
    for line in pdbqt_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        ad4_type = line[77:79].strip()
        if ad4_type in {"H", "HD"}:
            continue
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        if not all(np.isfinite(xyz)):
            raise ValueError(f"Non-finite receptor coordinates in {pdbqt_path}: {line}")
        coords.append(xyz)
    if not coords:
        raise ValueError(f"No heavy atoms found in receptor PDBQT: {pdbqt_path}")
    return np.asarray(coords, dtype=float)


def audit_pose_geometry_and_clashes(
    pose_mol: Chem.Mol,
    receptor_heavy_coords: np.ndarray,
    box_center: tuple[float, float, float],
    box_size: tuple[float, float, float],
    severe_receptor_clash_cutoff: float = 2.0,
    internal_clash_cutoff: float = 1.8,
) -> dict[str, Any]:
    """Check pose box bounds, receptor heavy-atom contacts, and internal nonbonded clashes."""
    center_arr, size_arr = _validate_box(box_center, box_size)
    half = size_arr / 2.0

    heavy = Chem.RemoveHs(Chem.Mol(pose_mol))
    if heavy.GetNumConformers() < 1:
        raise ValueError("Pose molecule lacks 3D coordinates.")
    pose_coords = np.asarray(heavy.GetConformer(0).GetPositions(), dtype=float)
    if not np.isfinite(pose_coords).all():
        raise ValueError("Non-finite coordinates in docked pose.")

    offsets = np.abs(pose_coords - center_arr)
    min_box_margin = float((half - offsets.max(axis=0)).min())
    inside_box = min_box_margin >= 0.0

    # Pairwise distances between pose heavy atoms and receptor heavy atoms
    diff_rec = pose_coords[:, None, :] - receptor_heavy_coords[None, :, :]
    rec_dists = np.sqrt(np.sum(diff_rec * diff_rec, axis=2))
    min_rec_dist = float(rec_dists.min())
    severe_rec_contacts = int(np.sum(rec_dists < severe_receptor_clash_cutoff))

    # Internal heavy-atom nonbonded distances (graph distance >= 3 excludes 1-2 and 1-3 pairs)
    gdist = Chem.GetDistanceMatrix(heavy)
    n = heavy.GetNumAtoms()
    internal_diff = pose_coords[:, None, :] - pose_coords[None, :, :]
    euclid = np.sqrt(np.sum(internal_diff * internal_diff, axis=2))
    iu, ju = np.triu_indices(n, k=1)
    nonbonded_mask = gdist[iu, ju] >= 3.0
    nonbonded_dists = euclid[iu, ju][nonbonded_mask]
    min_internal_dist = float(nonbonded_dists.min()) if nonbonded_dists.size else float("inf")
    internal_clashes = int(np.sum(nonbonded_dists < internal_clash_cutoff)) if nonbonded_dists.size else 0

    return {
        "inside_box": inside_box,
        "min_box_margin_angstrom": round(min_box_margin, 4),
        "min_receptor_heavy_distance_angstrom": round(min_rec_dist, 4),
        "severe_receptor_heavy_contacts_lt_2_0A": severe_rec_contacts,
        "min_internal_nonbonded_heavy_distance_angstrom": round(min_internal_dist, 4),
        "internal_heavy_clashes_lt_1_8A": internal_clashes,
    }


def cluster_poses_by_rmsd(
    pose_records: list[dict[str, Any]],
    cutoff_angstrom: float = 2.0,
) -> list[dict[str, Any]]:
    """Deterministic greedy leader clustering ordered by best Vina score."""
    if cutoff_angstrom <= 0.0:
        raise ValueError("Clustering cutoff must be strictly positive.")
    ordered = sorted(
        pose_records,
        key=lambda r: (float(r["score_kcal_mol"]), int(r["seed"]), int(r["mode"])),
    )
    clusters: list[dict[str, Any]] = []
    for rec in ordered:
        assigned = False
        for cluster in clusters:
            rep_mol = cluster["_rep_mol"]
            res = compute_receptor_frame_rmsd(rec["mol"], rep_mol, allow_protonation_mismatch=True)
            if res["rmsd_heavy_symmetry_angstrom"] <= cutoff_angstrom:
                cluster["members"].append(
                    {
                        "seed": int(rec["seed"]),
                        "mode": int(rec["mode"]),
                        "score_kcal_mol": float(rec["score_kcal_mol"]),
                        "rmsd_to_rep_angstrom": res["rmsd_heavy_symmetry_angstrom"],
                        "rmsd_to_crystal_angstrom": rec.get("rmsd_to_crystal_angstrom"),
                    }
                )
                assigned = True
                break
        if not assigned:
            clusters.append(
                {
                    "cluster_id": len(clusters) + 1,
                    "_rep_mol": rec["mol"],
                    "representative": {
                        "seed": int(rec["seed"]),
                        "mode": int(rec["mode"]),
                        "score_kcal_mol": float(rec["score_kcal_mol"]),
                        "rmsd_to_crystal_angstrom": rec.get("rmsd_to_crystal_angstrom"),
                    },
                    "members": [
                        {
                            "seed": int(rec["seed"]),
                            "mode": int(rec["mode"]),
                            "score_kcal_mol": float(rec["score_kcal_mol"]),
                            "rmsd_to_rep_angstrom": 0.0,
                            "rmsd_to_crystal_angstrom": rec.get("rmsd_to_crystal_angstrom"),
                        }
                    ],
                }
            )

    total = max(len(ordered), 1)
    summaries: list[dict[str, Any]] = []
    for cluster in clusters:
        scores = [m["score_kcal_mol"] for m in cluster["members"]]
        seeds = sorted({m["seed"] for m in cluster["members"]})
        summaries.append(
            {
                "cluster_id": cluster["cluster_id"],
                "size": len(cluster["members"]),
                "occupancy_fraction": round(len(cluster["members"]) / total, 4),
                "distinct_seed_count": len(seeds),
                "seeds": seeds,
                "best_score_kcal_mol": round(min(scores), 4),
                "median_score_kcal_mol": round(float(np.median(scores)), 4),
                "representative": cluster["representative"],
                "members": cluster["members"],
            }
        )
    return summaries
