"""Prepare Tripos MOL2 receptor (exact AMBER14 topology/charges) and RxDock cavity for 6RZ4."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

import gemmi
import numpy as np
import openmm
import openmm.app as app


ROOT = Path(__file__).resolve().parents[2]
QC_PDB = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
RAW_CIF = ROOT / "inputs" / "raw" / "6rz4" / "6RZ4.cif"
REF_LIGAND_SDF = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
OUT_MOL2 = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.mol2"
OUT_PRM = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "rxdock_cavity_dry.prm"
OUT_AS = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "rxdock_cavity_dry.as"
OUT_LOG = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "rxdock_cavity_dry.log"
OUT_RECORD = ROOT / "records" / "validation" / "receptor_6rz4_rxdock_cavity.json"
RBCAVITY = ROOT / "tools" / "rxdock-env" / "bin" / "rbcavity"


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.

    Returns:
        Computed result.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assign_sybyl_atom_type(
    atom: app.Atom,
    res_atom_names: set[str],
    neighbors: dict[int, list[app.Atom]],
) -> str:
    """Assign exact Tripos 5.2 SYBYL atom type for standard amino acid residues."""
    elem = atom.element.symbol
    name = atom.name
    res = atom.residue.name
    nbrs = neighbors[atom.index]
    n_h = sum(1 for nb in nbrs if nb.element.symbol == "H")
    n_heavy = sum(1 for nb in nbrs if nb.element.symbol != "H")

    if elem == "H":
        return "H"
    if elem == "S":
        return "S.3"

    # Backbone atoms (all residues, including N-term and C-term)
    if name == "N":
        if len(nbrs) == 4 or (res == "PRO" and n_h >= 2):
            return "N.4"  # Protonated N-terminus (NH3+ or Pro NH2+)
        return "N.am"
    if name == "CA":
        return "C.3"
    if name == "C":
        return "C.2"
    if name in {"O", "OXT"}:
        if "OXT" in res_atom_names:
            return "O.co2"
        return "O.2"

    # Residue-specific sidechain typing
    if res == "ARG":
        if name == "CZ":
            return "C.cat"
        if name in {"NE", "NH1", "NH2"}:
            return "N.pl3"
        return "C.3"

    if res == "LYS":
        if name == "NZ":
            return "N.4" if n_h >= 3 else "N.3"
        return "C.3"

    if res == "ASP":
        if name == "CG":
            return "C.2"
        if name in {"OD1", "OD2"}:
            # Neutral ASH (e.g., ASP69) has HD2 or HD1 attached to one carboxyl oxygen
            if "HD2" in res_atom_names or "HD1" in res_atom_names:
                return "O.3" if n_h >= 1 else "O.2"
            return "O.co2"
        return "C.3"

    if res == "GLU":
        if name == "CD":
            return "C.2"
        if name in {"OE1", "OE2"}:
            if "HE2" in res_atom_names or "HE1" in res_atom_names:
                return "O.3" if n_h >= 1 else "O.2"
            return "O.co2"
        return "C.3"

    if res == "ASN":
        if name == "CG":
            return "C.2"
        if name == "OD1":
            return "O.2"
        if name == "ND2":
            return "N.am"
        return "C.3"

    if res == "GLN":
        if name == "CD":
            return "C.2"
        if name == "OE1":
            return "O.2"
        if name == "NE2":
            return "N.am"
        return "C.3"

    if res == "HIS":
        if name in {"CG", "CD2", "CE1"}:
            return "C.ar"
        if name in {"ND1", "NE2"}:
            # Protonated ring N (-NH-) -> N.pl3 (donor); unprotonated (=N-) -> N.2 (acceptor)
            return "N.pl3" if n_h >= 1 else "N.2"
        return "C.3"

    if res == "PHE":
        if name in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
            return "C.ar"
        return "C.3"

    if res == "TYR":
        if name in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
            return "C.ar"
        if name == "OH":
            return "O.3"
        return "C.3"

    if res == "TRP":
        if name in {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"}:
            return "C.ar"
        if name == "NE1":
            return "N.pl3"
        return "C.3"

    if res in {"SER", "THR"}:
        if elem == "O":
            return "O.3"
        return "C.3"

    if elem == "C":
        return "C.3"
    raise ValueError(f"Unhandled atom for SYBYL typing: {res} {atom.residue.id} {name} ({elem}, n_h={n_h}, n_heavy={n_heavy})")


def _assign_sybyl_bond_type(a1: app.Atom, a2: app.Atom, sybyl_types: dict[int, str]) -> str:
    """Assign Tripos SYBYL bond type (1, 2, am, ar)."""
    t1, t2 = sybyl_types[a1.index], sybyl_types[a2.index]
    pair_t = {t1, t2}
    if "H" in pair_t:
        return "1"
    # Peptide or sidechain amide C-N bond
    if (a1.name == "C" and a2.name == "N") or (a2.name == "C" and a1.name == "N"):
        return "am"
    if a1.residue.index == a2.residue.index:
        res = a1.residue.name
        names = {a1.name, a2.name}
        if res == "ASN" and names == {"CG", "ND2"}:
            return "am"
        if res == "GLN" and names == {"CD", "NE2"}:
            return "am"
        if res == "ARG" and "CZ" in names and (names - {"CZ"}) <= {"NE", "NH1", "NH2"}:
            return "ar"
        if res in {"PHE", "TYR", "TRP", "HIS"} and (t1 in {"C.ar", "N.pl3", "N.2"} and t2 in {"C.ar", "N.pl3", "N.2"}):
            return "ar"
    # Carboxylate delocalized C-O bonds
    if "O.co2" in pair_t and "C.2" in pair_t:
        return "ar"
    # Carbonyl C=O double bond
    if pair_t == {"C.2", "O.2"}:
        return "2"
    return "1"


def verify_heavy_coords_vs_raw_cif(pdb: app.PDBFile) -> float:
    """Confirm 0.0 A heavy-atom coordinate drift vs deposited 6RZ4.cif experimental atoms."""
    struct = gemmi.read_structure(str(RAW_CIF))
    raw_exp: dict[tuple[str, str, str], np.ndarray] = {}
    for chain in struct[0]:
        if chain.name != "A":
            continue
        for res in chain:
            if res.het_flag == "A" and 1 <= res.seqid.num <= 311:
                target_chain = "A" if res.seqid.num <= 222 else "B"
                for atom in res:
                    if atom.element.is_hydrogen:
                        continue
                    if atom.altloc not in {"\x00", " ", ".", "?", "A"}:
                        continue
                    raw_exp[(target_chain, str(res.seqid), atom.name)] = np.array(
                        [atom.pos.x, atom.pos.y, atom.pos.z], dtype=float
                    )
    pos_ang = pdb.positions.value_in_unit(openmm.unit.angstrom)
    max_drift = 0.0
    matched = 0
    for atom in pdb.topology.atoms():
        if atom.element.symbol == "H":
            continue
        key = (atom.residue.chain.id, str(atom.residue.id), atom.name)
        if key in raw_exp:
            xyz = np.array([pos_ang[atom.index].x, pos_ang[atom.index].y, pos_ang[atom.index].z], dtype=float)
            drift = float(np.linalg.norm(xyz - raw_exp[key]))
            max_drift = max(max_drift, drift)
            matched += 1
    if matched < 2000:
        raise ValueError(f"Unexpectedly low experimental heavy-atom overlap: {matched}")
    return round(max_drift, 6)


def main() -> None:
    """Execute the command-line workflow entry point."""
    for out_path in (OUT_MOL2, OUT_PRM, OUT_AS, OUT_LOG, OUT_RECORD):
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing RxDock receptor file: {out_path}")

    pdb = app.PDBFile(str(QC_PDB))
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(pdb.topology)

    # Extract AMBER14 partial charges from NonbondedForce
    nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    charges: dict[int, float] = {}
    for idx in range(pdb.topology.getNumAtoms()):
        q, _, _ = nb_force.getParticleParameters(idx)
        charges[idx] = float(q.value_in_unit(openmm.unit.elementary_charge))

    total_charge = sum(charges.values())
    if abs(total_charge - 14.0) > 1e-3:
        raise ValueError(f"Expected net receptor charge +14.0, got {total_charge:.6f}")

    # Build neighbor map and verify disulfide bridges
    neighbors: dict[int, list[app.Atom]] = {a.index: [] for a in pdb.topology.atoms()}
    disulfides: list[str] = []
    for a1, a2 in pdb.topology.bonds():
        neighbors[a1.index].append(a2)
        neighbors[a2.index].append(a1)
        if a1.element.symbol == "S" and a2.element.symbol == "S":
            disulfides.append(f"{a1.residue.chain.id}:{a1.residue.name}{a1.residue.id}-{a2.residue.chain.id}:{a2.residue.name}{a2.residue.id}")

    res_atom_name_sets: dict[int, set[str]] = {
        r.index: {a.name for a in r.atoms()} for r in pdb.topology.residues()
    }
    sybyl_types: dict[int, str] = {}
    for atom in pdb.topology.atoms():
        sybyl_types[atom.index] = _assign_sybyl_atom_type(atom, res_atom_name_sets[atom.residue.index], neighbors)

    bonds = list(pdb.topology.bonds())
    residues = list(pdb.topology.residues())
    pos_ang = pdb.positions.value_in_unit(openmm.unit.angstrom)

    # Write Tripos MOL2
    lines: list[str] = [
        "@<TRIPOS>MOLECULE",
        "6RZ4_human_CysLT1R_dry_pH7_4",
        f" {pdb.topology.getNumAtoms()} {len(bonds)} {len(residues)} 0 0",
        "PROTEIN",
        "USER_CHARGES",
        "AMBER14 partial charges; exact coordinates from receptor_6rz4_dry.pdb",
        "",
        "@<TRIPOS>ATOM",
    ]
    for atom in pdb.topology.atoms():
        p = pos_ang[atom.index]
        subst_id = atom.residue.index + 1
        subst_name = f"{atom.residue.name}{atom.residue.id}"
        lines.append(
            f"{atom.index + 1:7d} {atom.name:<8s} {p.x:10.4f} {p.y:10.4f} {p.z:10.4f} "
            f"{sybyl_types[atom.index]:<8s} {subst_id:5d} {subst_name:<10s} {charges[atom.index]:10.4f}"
        )

    lines.append("@<TRIPOS>BOND")
    bond_type_counts: Counter[str] = Counter()
    for b_idx, (a1, a2) in enumerate(bonds, start=1):
        btype = _assign_sybyl_bond_type(a1, a2, sybyl_types)
        bond_type_counts[btype] += 1
        lines.append(f"{b_idx:7d} {a1.index + 1:7d} {a2.index + 1:7d} {btype}")

    lines.append("@<TRIPOS>SUBSTRUCTURE")
    for res in residues:
        res_atoms = list(res.atoms())
        root_atom = next((a for a in res_atoms if a.name == "CA"), res_atoms[0])
        subst_name = f"{res.name}{res.id}"
        lines.append(
            f"{res.index + 1:6d} {subst_name:<10s} {root_atom.index + 1:7d} RESIDUE           4 "
            f"{res.chain.id:<4s} {res.name:<4s} 1 ROOT"
        )
    lines.append("")

    with OUT_MOL2.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    # Write RxDock receptor parameter file using Reference Ligand cavity mapper anchored on knt_crystal.sdf
    prm_text = "\n".join(
        [
            "RBT_PARAMETER_FILE_V1.00",
            "TITLE Human CysLT1R (6RZ4, Q9Y271) refined dry receptor pH 7.4",
            "",
            "RECEPTOR_FILE inputs/prepared/receptor_6rz4/receptor_6rz4_dry.mol2",
            "RECEPTOR_FLEX 3.0",
            "",
            "##################################################################",
            "# CAVITY DEFINITION: REFERENCE LIGAND METHOD (knt_crystal.sdf)",
            "##################################################################",
            "SECTION MAPPER",
            "    SITE_MAPPER RbtLigandSiteMapper",
            "    REF_MOL inputs/reference/6rz4/knt_crystal.sdf",
            "    RADIUS 6.0",
            "    SMALL_SPHERE 1.0",
            "    MIN_VOLUME 100",
            "    MAX_CAVITIES 1",
            "    VOL_INCR 0.0",
            "    GRIDSTEP 0.5",
            "END_SECTION",
            "",
            "#################################",
            "# CAVITY RESTRAINT PENALTY",
            "#################################",
            "SECTION CAVITY",
            "    SCORING_FUNCTION RbtCavityGridSF",
            "    WEIGHT 1.0",
            "END_SECTION",
            "",
        ]
    )
    with OUT_PRM.open("x", encoding="utf-8") as handle:
        handle.write(prm_text)

    # Generate RxDock cavity (.as) and capture site summary
    proc = subprocess.run(
        [str(RBCAVITY), "-W", "-s", "-r", str(OUT_PRM.relative_to(ROOT))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    log_text = proc.stdout + ("\n---STDERR---\n" + proc.stderr if proc.stderr else "")
    with OUT_LOG.open("x", encoding="utf-8") as handle:
        handle.write(log_text)
    if proc.returncode != 0 or not OUT_AS.is_file():
        raise RuntimeError(f"rbcavity failed (rc={proc.returncode}); see {OUT_LOG}:\n{log_text[-1200:]}")

    # Parse cavity stats from log
    vol_match = re.search(r"Total volume\s+([0-9.]+)\s+A\^3", log_text)
    cav_vol = float(vol_match.group(1)) if vol_match else None
    site_match = re.search(r"SITE,\s*([^\n]+)", log_text)
    max_exp_drift = verify_heavy_coords_vs_raw_cif(pdb)

    record = {
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "workflow_step": "receptor_6rz4_rxdock_cavity",
        "source_qc_pdb": str(QC_PDB.relative_to(ROOT)),
        "source_qc_pdb_sha256": sha256_file(QC_PDB),
        "reference_crystal_sdf": str(REF_LIGAND_SDF.relative_to(ROOT)),
        "reference_crystal_sdf_sha256": sha256_file(REF_LIGAND_SDF),
        "receptor_mol2": str(OUT_MOL2.relative_to(ROOT)),
        "receptor_mol2_sha256": sha256_file(OUT_MOL2),
        "rxdock_prm": str(OUT_PRM.relative_to(ROOT)),
        "rxdock_prm_sha256": sha256_file(OUT_PRM),
        "rxdock_cavity_as": str(OUT_AS.relative_to(ROOT)),
        "rxdock_cavity_as_sha256": sha256_file(OUT_AS),
        "rbcavity_log": str(OUT_LOG.relative_to(ROOT)),
        "mol2_summary": {
            "num_atoms": pdb.topology.getNumAtoms(),
            "num_heavy_atoms": sum(1 for a in pdb.topology.atoms() if a.element.symbol != "H"),
            "num_hydrogens": sum(1 for a in pdb.topology.atoms() if a.element.symbol == "H"),
            "num_bonds": len(bonds),
            "num_residues": len(residues),
            "net_amber14_charge": round(total_charge, 6),
            "disulfide_bridges": disulfides,
            "asp69_protonated_neutral": any(
                r.name == "ASP" and str(r.id) == "69" and "HD2" in res_atom_name_sets[r.index]
                for r in residues
            ),
            "sybyl_atom_type_counts": dict(sorted(Counter(sybyl_types.values()).items())),
            "sybyl_bond_type_counts": dict(sorted(bond_type_counts.items())),
            "max_exp_heavy_coord_drift_vs_6rz4_cif_angstrom": max_exp_drift,
        },
        "cavity_summary": {
            "mapper": "RbtLigandSiteMapper",
            "radius_angstrom": 6.0,
            "small_sphere_angstrom": 1.0,
            "min_volume_angstrom3": 100,
            "max_cavities": 1,
            "gridstep_angstrom": 0.5,
            "receptor_flex_angstrom": 3.0,
            "total_cavity_volume_angstrom3": cav_vol,
            "site_descriptor_line": site_match.group(0).strip() if site_match else None,
        },
    }
    with OUT_RECORD.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")

    print(f"[RxDock receptor] Wrote {OUT_MOL2.relative_to(ROOT)} ({pdb.topology.getNumAtoms()} atoms, net q={total_charge:+.4f}, disulfides={disulfides})")
    print(f"[RxDock cavity] Volume={cav_vol} A^3, max exp drift={max_exp_drift} A, record={OUT_RECORD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
