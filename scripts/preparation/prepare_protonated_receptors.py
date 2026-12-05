"""Build physiological pH 7.4 dry and bridging-water 6RZ4 receptors from heavy-atom model.

Steps:
1. Verify all input SHA-256 hashes and confirm only reconstructed A:GLN130
   atoms (CG, CD, OE1, NE2) differ from refined_heavy_atoms_v2.pdb.
2. Place terminal OXT analytically in the sp2 CA-C-O plane (1.250 A, 120 deg)
   on A:LYS222 and B:GLY300.
3. Add hydrogens via OpenMM Modeller.addHydrogens(amber14-all.xml + implicit/gbn2.xml,
   pH=7.4, variants=...) with explicit CYX, HID/HIE, and A:ASP69=ASH assignments.
4. Freeze ALL heavy atoms (mass=0.0) and minimize hydrogens in GBn2 implicit solvent.
5. Project sp2-planar hydrogens (ARG, ASN, GLN, HIS) onto their heavy-atom least-squares
   plane preserving exact X-H bond lengths, and place A:ASP69.HD2 in its planar syn
   conformer (CB-CG-OD2-HD2 = 180 deg, r=0.974 A, CG-OD2-HD2=109.5 deg).
6. Verify 0.0 A displacement across all 2,217 experimental atoms vs raw 6RZ4.cif.
7. Write dry_protonated.pdb and waters_protonated.pdb (adding crystallographic
   HOH W:2106 and W:2111 with ideal TIP3P hydrogens oriented toward acceptors).
"""
import argparse
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import gemmi
import numpy as np
import openmm
from openmm import VerletIntegrator, unit
from openmm.app import ForceField, Modeller, PDBFile, Simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bignay_cadd.structure_qc import CCTBX_VDW_RADII, parse_sdf_heavy_atoms


def sha256(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.

    Returns:
        Computed result.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def place_ideal_sp2_oxt(struct: gemmi.Structure, chain_id: str, res_num: int, bond_len: float = 1.250, angle_deg: float = 120.0) -> dict:
    """Place an idealized planar sp2 C-terminal carboxylate `OXT` oxygen.

    Args:
        struct: Input `struct` value.
        chain_id: Input `chain_id` value.
        res_num: Input `res_num` value.
        bond_len: Input `bond_len` value.
        angle_deg: Input `angle_deg` value.

    Returns:
        Computed result.
    """
    target = None
    for chain in struct[0]:
        if chain.name == chain_id:
            for res in chain:
                if res.seqid.num == res_num:
                    target = res
                    break
    if target is None:
        raise ValueError(f"Could not find {chain_id}:{res_num} for OXT placement.")
    by_name = {atom.name: np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float) for atom in target}
    if "OXT" in by_name:
        raise ValueError(f"OXT already exists on {chain_id}:{res_num}.")
    ca, c, o = by_name["CA"], by_name["C"], by_name["O"]
    u_ca = (ca - c) / np.linalg.norm(ca - c)
    u_o = (o - c) / np.linalg.norm(o - c)
    u_perp = u_o - np.dot(u_o, u_ca) * u_ca
    u_perp /= np.linalg.norm(u_perp)
    theta = math.radians(angle_deg)
    oxt_xyz = c + bond_len * (math.cos(theta) * u_ca - math.sin(theta) * u_perp)
    oxt = gemmi.Atom()
    oxt.name = "OXT"
    oxt.element = gemmi.Element("O")
    oxt.pos = gemmi.Position(*oxt_xyz.tolist())
    oxt.occ = 1.0
    target.add_atom(oxt)

    def angle(p1, p2, p3):
        v1 = p1 - p2
        v2 = p3 - p2
        return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))

    return {
        "chain": chain_id,
        "residue": res_num,
        "resname": target.name,
        "C_OXT_angstrom": round(float(np.linalg.norm(oxt_xyz - c)), 4),
        "CA_C_OXT_deg": round(angle(ca, c, oxt_xyz), 2),
        "O_C_OXT_deg": round(angle(o, c, oxt_xyz), 2),
    }


def project_sp2_planar_hydrogens(topology, coords_angstrom: np.ndarray) -> tuple[np.ndarray, dict]:
    """Project sp2 planar H onto heavy-atom least-squares planes & set planar syn A:ASP69.HD2."""
    coords = coords_angstrom.copy()
    specs = {
        "ARG": (["CD", "NE", "CZ", "NH1", "NH2"], {"HE": "NE", "HH11": "NH1", "HH12": "NH1", "HH21": "NH2", "HH22": "NH2"}),
        "ASN": (["CB", "CG", "OD1", "ND2"], {"HD21": "ND2", "HD22": "ND2"}),
        "GLN": (["CG", "CD", "OE1", "NE2"], {"HE21": "NE2", "HE22": "NE2"}),
        "HIS": (["CG", "ND1", "CD2", "CE1", "NE2"], {"HD1": "ND1", "HE2": "NE2", "HD2": "CD2", "HE1": "CE1"}),
    }
    projected_count = 0
    max_shift = 0.0
    ash69_info = None

    for res in topology.residues():
        atom_idx = {atom.name: atom.index for atom in res.atoms()}
        if res.name in specs:
            plane_names, h_to_parent = specs[res.name]
            pts = np.array([coords[atom_idx[n]] for n in plane_names], dtype=float)
            centered = pts - pts.mean(axis=0)
            _, _, vh = np.linalg.svd(centered)
            normal = vh[-1]
            normal /= np.linalg.norm(normal)
            for h_name, p_name in h_to_parent.items():
                if h_name not in atom_idx:
                    continue
                hi = atom_idx[h_name]
                pi = atom_idx[p_name]
                vec = coords[hi] - coords[pi]
                bond_len = float(np.linalg.norm(vec))
                proj = vec - np.dot(vec, normal) * normal
                proj_norm = float(np.linalg.norm(proj))
                if proj_norm < 1e-8:
                    raise ValueError(f"Degenerate projection for {res.chain.id}:{res.name}{res.id}.{h_name}")
                new_pos = coords[pi] + bond_len * (proj / proj_norm)
                max_shift = max(max_shift, float(np.linalg.norm(new_pos - coords[hi])))
                coords[hi] = new_pos
                projected_count += 1

        if (res.chain.id, res.id) == ("A", "69"):
            if "HD2" not in atom_idx:
                raise ValueError("Expected HD2 on A:ASP69 (ASH).")
            cb = coords[atom_idx["CB"]]
            cg = coords[atom_idx["CG"]]
            od2 = coords[atom_idx["OD2"]]
            u_cgo = (od2 - cg) / np.linalg.norm(od2 - cg)
            v_cb = cb - cg
            u_perp = v_cb - np.dot(v_cb, u_cgo) * u_cgo
            u_perp /= np.linalg.norm(u_perp)
            r_oh = 0.974
            ang = math.radians(109.5)
            # syn (trans to CB, dihedral CB-CG-OD2-HD2 = 180 deg) points toward B:ASP291.OD2
            hd2_xyz = od2 + r_oh * (-math.cos(ang) * u_cgo - math.sin(ang) * u_perp)
            coords[atom_idx["HD2"]] = hd2_xyz
            ash69_info = {"chain": "A", "residue": 69, "dihedral_CB_CG_OD2_HD2_deg": 180.0, "r_OH_angstrom": r_oh}

    return coords, {"projected_hydrogens": projected_count, "max_projection_shift_angstrom": round(max_shift, 4), "ash69": ash69_info}


def extract_water_oxygens(raw_cif: Path, water_nums: list[int]) -> dict[int, np.ndarray]:
    """Extract crystallographic water oxygen coordinates for retained pocket waters.

    Args:
        raw_cif: Input `raw_cif` value.
        water_nums: Input `water_nums` value.

    Returns:
        Computed result.
    """
    struct = gemmi.read_structure(str(raw_cif))
    found = {}
    for chain in struct[0]:
        for res in chain:
            if res.name == "HOH" and res.seqid.num in water_nums:
                o_atoms = [a for a in res if not a.element.is_hydrogen]
                if len(o_atoms) != 1:
                    raise ValueError(f"Expected 1 oxygen in HOH {res.seqid.num}")
                a = o_atoms[0]
                found[res.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float)
    if set(found) != set(water_nums):
        raise ValueError(f"Missing waters in {raw_cif}: expected {water_nums}, found {sorted(found)}")
    return found


def build_tip3p_water(o_xyz: np.ndarray, acc1_xyz: np.ndarray, acc2_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Construct idealized TIP3P hydrogen positions around a crystallographic water oxygen.

    Args:
        o_xyz: Input `o_xyz` value.
        acc1_xyz: Input `acc1_xyz` value.
        acc2_xyz: Input `acc2_xyz` value.

    Returns:
        Computed result.
    """
    r_oh = 0.9572
    half_angle = math.radians(104.52 / 2.0)

    u1 = (acc1_xyz - o_xyz) / np.linalg.norm(acc1_xyz - o_xyz)
    u2 = (acc2_xyz - o_xyz) / np.linalg.norm(acc2_xyz - o_xyz)
    bisector = u1 + u2
    bisector /= np.linalg.norm(bisector)

    in_plane = u1 - np.dot(u1, bisector) * bisector
    if np.linalg.norm(in_plane) < 1e-8:
        raise ValueError("Degenerate acceptor plane for water orientation.")
    in_plane /= np.linalg.norm(in_plane)

    h1_xyz = o_xyz + r_oh * (math.cos(half_angle) * bisector + math.sin(half_angle) * in_plane)
    h2_xyz = o_xyz + r_oh * (math.cos(half_angle) * bisector - math.sin(half_angle) * in_plane)

    def geom(h_xyz, acc_xyz):
        d_oa = float(np.linalg.norm(acc_xyz - o_xyz))
        d_ha = float(np.linalg.norm(acc_xyz - h_xyz))
        v_ho = (o_xyz - h_xyz) / np.linalg.norm(o_xyz - h_xyz)
        v_ha = (acc_xyz - h_xyz) / np.linalg.norm(acc_xyz - h_xyz)
        ang = math.degrees(math.acos(float(np.clip(np.dot(v_ho, v_ha), -1.0, 1.0))))
        return {"O_acceptor_A": round(d_oa, 3), "H_acceptor_A": round(d_ha, 3), "O_H_acceptor_deg": round(ang, 1)}

    return h1_xyz, h2_xyz, {
        "r_OH_angstrom": r_oh,
        "H_O_H_degrees": 104.52,
        "H1_to_acceptor_1": geom(h1_xyz, acc1_xyz),
        "H2_to_acceptor_2": geom(h2_xyz, acc2_xyz),
    }


def format_hetatm_line(serial: int, name: str, resname: str, chain: str, resseq: int, xyz: np.ndarray, elem: str) -> str:
    """Format a standard fixed-width PDB `HETATM` coordinate record.

    Args:
        serial: Input `serial` value.
        name: Input `name` value.
        resname: Input `resname` value.
        chain: Input `chain` value.
        resseq: Input `resseq` value.
        xyz: Input `xyz` value.
        elem: Input `elem` value.

    Returns:
        Computed result.
    """
    aname = f" {name:<3s}" if len(name) < 4 else f"{name:<4s}"
    return (
        f"HETATM{serial:5d} {aname} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}\n"
    )


def raw_experimental_receptor_coords(raw_cif: Path) -> dict[tuple[str, str, str], np.ndarray]:
    """Collect experimental heavy-atom coordinates from `6RZ4.cif`.

    Args:
        raw_cif: Input `raw_cif` value.

    Returns:
        Computed result.
    """
    struct = gemmi.read_structure(str(raw_cif))
    coords = {}
    for chain in struct[0]:
        if chain.name != "A":
            continue
        for res in chain:
            if res.het_flag != "A" or not 1 <= res.seqid.num <= 311:
                continue
            target_chain = "A" if res.seqid.num <= 222 else "B"
            for atom in res:
                if atom.element.is_hydrogen:
                    continue
                if atom.altloc not in {"\x00", " ", ".", "?", "A"}:
                    continue
                coords[(target_chain, str(res.seqid), atom.name)] = np.array(
                    [atom.pos.x, atom.pos.y, atom.pos.z], dtype=float
                )
    return coords


def main():
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline-v2", type=Path, required=True)
    parser.add_argument("--preparation-record", type=Path, required=True)
    parser.add_argument("--decisions-record", type=Path, required=True)
    parser.add_argument("--raw-cif", type=Path, required=True)
    parser.add_argument("--reference-sdf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    decisions = json.loads(args.decisions_record.read_text(encoding="utf-8"))
    prep = json.loads(args.preparation_record.read_text(encoding="utf-8"))

    expected_hashes = decisions["inputs"]
    if sha256(args.baseline_v2) != expected_hashes["receptor_heavy_atoms_v2_sha256"]:
        raise ValueError("Baseline v2 SHA-256 differs from decisions record.")
    if sha256(args.raw_cif) != expected_hashes["raw_cif_sha256"]:
        raise ValueError("Raw CIF SHA-256 differs from decisions record.")
    if sha256(args.reference_sdf) != expected_hashes["reference_sdf_sha256"]:
        raise ValueError("Reference SDF SHA-256 differs from decisions record.")

    # Verify --model differs from --baseline-v2 ONLY on A:GLN130 (CG, CD, OE1, NE2)
    def load_heavy_map(path: Path):
        st = gemmi.read_structure(str(path))
        return {
            (ch.name, str(res.seqid), atom.name): np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
            for ch in st[0]
            for res in ch
            for atom in res
            if not atom.element.is_hydrogen
        }

    base_map = load_heavy_map(args.baseline_v2)
    model_map = load_heavy_map(args.model)
    if set(base_map) != set(model_map):
        raise ValueError("Input model atom identities differ from baseline v2.")
    gln130_moving = {("A", "130", n) for n in ("CG", "CD", "OE1", "NE2")}
    max_other_disp = max(float(np.linalg.norm(model_map[k] - base_map[k])) for k in base_map if k not in gln130_moving)
    if max_other_disp != 0.0:
        raise ValueError(f"Atoms outside A:GLN130 moving set changed between baseline v2 and model: {max_other_disp}")

    # Step 1: Analytical sp2 OXT placement on A:LYS222 and B:GLY300
    struct = gemmi.read_structure(str(args.model))
    oxt_info = [
        place_ideal_sp2_oxt(struct, "A", 222, bond_len=1.250, angle_deg=120.0),
        place_ideal_sp2_oxt(struct, "B", 300, bond_len=1.250, angle_deg=120.0),
    ]
    pdb_with_oxt = struct.make_pdb_string()

    # Step 2: Add hydrogens via OpenMM Modeller.addHydrogens with explicit variants + GBn2 implicit solvent
    ff = ForceField("amber14-all.xml", "amber14/tip3pfb.xml", "implicit/gbn2.xml")
    pdb_in = PDBFile(io.StringIO(pdb_with_oxt))
    modeller = Modeller(pdb_in.topology, pdb_in.positions)
    variants_cfg = decisions["protonation_policy_ph_7_4"]["openmm_variants"]
    variants = [variants_cfg.get(f"{res.chain.id}:{res.id}", None) for res in modeller.topology.residues()]
    modeller.addHydrogens(ff, pH=7.4, variants=variants)

    # Step 3: Freeze ALL heavy atoms (mass=0) and minimize hydrogens only in GBn2
    system = ff.createSystem(modeller.topology, nonbondedMethod=openmm.app.NoCutoff, constraints=None)
    heavy_indices = []
    for atom in modeller.topology.atoms():
        if atom.element.symbol != "H":
            system.setParticleMass(atom.index, 0.0)
            heavy_indices.append(atom.index)

    before_np = np.array(modeller.positions.value_in_unit(unit.angstrom), dtype=float)
    sim = Simulation(
        modeller.topology,
        system,
        VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("CPU"),
    )
    sim.context.setPositions(modeller.positions)
    e_before = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    sim.minimizeEnergy(maxIterations=1000)
    state_after = sim.context.getState(getPositions=True, getEnergy=True)
    e_after = state_after.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    after_np = np.array(state_after.getPositions().value_in_unit(unit.angstrom), dtype=float)

    # Step 4: Project sp2 planar hydrogens & set planar syn A:ASP69.HD2
    final_np, planar_info = project_sp2_planar_hydrogens(modeller.topology, after_np)
    if not np.isfinite(final_np).all():
        raise ValueError("Nonfinite coordinates after hydrogen placement.")
    max_heavy_disp_hmin = float(np.linalg.norm(final_np[heavy_indices] - before_np[heavy_indices], axis=1).max())
    if max_heavy_disp_hmin != 0.0:
        raise ValueError(f"Heavy atom moved during H optimization/projection: {max_heavy_disp_hmin}")

    final_positions = unit.Quantity(final_np, unit.angstrom)

    # Step 5: Write dry_protonated.pdb and verify roundtrip + experimental preservation
    dry_pdb = out / "dry_protonated.pdb"
    with dry_pdb.open("x", encoding="utf-8") as handle:
        PDBFile.writeFile(modeller.topology, final_positions, handle, keepIds=True)

    dry_struct = gemmi.read_structure(str(dry_pdb))
    dry_heavy = {}
    dry_all = {}
    dry_res_atoms = {}
    for chain in dry_struct[0]:
        for res in chain:
            rkey = (chain.name, str(res.seqid))
            dry_res_atoms[rkey] = {atom.name: np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float) for atom in res}
            for atom in res:
                akey = (chain.name, str(res.seqid), atom.name)
                xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                dry_all[akey] = (atom.element.name, xyz)
                if not atom.element.is_hydrogen:
                    dry_heavy[akey] = xyz

    raw_exp = raw_experimental_receptor_coords(args.raw_cif)
    added_keys = {
        (r["working_chain"], r["residue"].split(":")[1], name)
        for r in prep["repair_proposal"]["missing_heavy_atoms"]
        for name in r["atoms"]
    }
    oxt_keys = {("A", "222", "OXT"), ("B", "300", "OXT")}
    if set(raw_exp) != (set(dry_heavy) - added_keys - oxt_keys) or len(raw_exp) != 2217:
        raise ValueError("Dry heavy-atom identities do not match 2,217 experimental atoms + 98 added + 2 OXT.")
    max_exp_disp_vs_raw = max(float(np.linalg.norm(dry_heavy[k] - raw_exp[k])) for k in raw_exp)
    if max_exp_disp_vs_raw != 0.0:
        raise ValueError(f"Experimental heavy atom moved vs raw CIF: {max_exp_disp_vs_raw}")

    protonation_checks = {
        "disulfide_cys_without_HG": all(
            "HG" not in dry_res_atoms[(ch, ri)]
            for ch, ri in [("A", "14"), ("A", "96"), ("A", "173"), ("B", "267")]
        ),
        "a69_asp_protonated_HD2": "HD2" in dry_res_atoms[("A", "69")] and "HD1" not in dry_res_atoms[("A", "69")],
        "b291_asp_deprotonated": "HD1" not in dry_res_atoms[("B", "291")] and "HD2" not in dry_res_atoms[("B", "291")],
        "a175_glu_deprotonated": "HE1" not in dry_res_atoms[("A", "175")] and "HE2" not in dry_res_atoms[("A", "175")],
        "terminal_OXT_present": "OXT" in dry_res_atoms[("A", "222")] and "OXT" in dry_res_atoms[("B", "300")],
        "all_his_neutral_expected_tautomers": all(
            ("HD1" in dry_res_atoms[(ch, ri)]) == (var == "HID")
            and ("HE2" in dry_res_atoms[(ch, ri)]) == (var == "HIE")
            for k_str, var in variants_cfg.items()
            if var in {"HID", "HIE"}
            for ch, ri in [k_str.split(":")]
        ),
    }
    if not all(protonation_checks.values()):
        raise ValueError(f"Protonation check failed: {protonation_checks}")

    # Step 6: Build waters_protonated.pdb
    knt_atoms = parse_sdf_heavy_atoms(args.reference_sdf)
    ref_struct = gemmi.read_structure(str(args.raw_cif))
    knt_by_name = {}
    for chain in ref_struct[0]:
        for res in chain:
            if res.name == "KNT":
                knt_by_name = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float) for a in res if not a.element.is_hydrogen}

    water_oxygens = extract_water_oxygens(args.raw_cif, [2106, 2111])
    w2106_h1, w2106_h2, w2106_geom = build_tip3p_water(
        water_oxygens[2106], dry_res_atoms[("A", "100")]["O"], knt_by_name["N2"]
    )
    w2111_h1, w2111_h2, w2111_geom = build_tip3p_water(
        water_oxygens[2111], knt_by_name["O2"], knt_by_name["N1"]
    )

    dry_lines = dry_pdb.read_text(encoding="utf-8").splitlines(keepends=True)
    body_lines = [l for l in dry_lines if not l.startswith("END")]
    if not body_lines[-1].startswith("TER"):
        body_lines.append("TER\n")
    max_serial = max(int(l[6:11]) for l in body_lines if l.startswith(("ATOM  ", "HETATM")))
    water_lines = [
        format_hetatm_line(max_serial + 1, "O", "HOH", "W", 2106, water_oxygens[2106], "O"),
        format_hetatm_line(max_serial + 2, "H1", "HOH", "W", 2106, w2106_h1, "H"),
        format_hetatm_line(max_serial + 3, "H2", "HOH", "W", 2106, w2106_h2, "H"),
        format_hetatm_line(max_serial + 4, "O", "HOH", "W", 2111, water_oxygens[2111], "O"),
        format_hetatm_line(max_serial + 5, "H1", "HOH", "W", 2111, w2111_h1, "H"),
        format_hetatm_line(max_serial + 6, "H2", "HOH", "W", 2111, w2111_h2, "H"),
        "TER\n",
        "END\n",
    ]
    waters_pdb = out / "waters_protonated.pdb"
    waters_pdb.write_text("".join(body_lines) + "".join(water_lines), encoding="utf-8")

    prot_xyz = np.array([xyz for _, xyz in dry_all.values()], dtype=float)
    knt_xyz = np.array([a["xyz"] for a in knt_atoms], dtype=float)

    water_checks = {}
    for wid, o_xyz, h1_xyz, h2_xyz, geom in [
        ("W:2106", water_oxygens[2106], w2106_h1, w2106_h2, w2106_geom),
        ("W:2111", water_oxygens[2111], w2111_h1, w2111_h2, w2111_geom),
    ]:
        w_pts = np.array([o_xyz, h1_xyz, h2_xyz], dtype=float)
        d_prot = np.linalg.norm(w_pts[:, None, :] - prot_xyz[None, :, :], axis=2)
        d_knt = np.linalg.norm(w_pts[:, None, :] - knt_xyz[None, :, :], axis=2)
        water_checks[wid] = {
            **geom,
            "min_distance_to_protein_atom_A": round(float(d_prot.min()), 3),
            "min_distance_to_KNT_heavy_atom_A": round(float(d_knt.min()), 3),
        }

    manifest = {
        "schema_version": 1,
        "recorded_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "status": "protonated_models_generated_pending_molprobity_qc",
        "openmm_version": openmm.__version__,
        "inputs": {
            "model": str(args.model),
            "model_sha256": sha256(args.model),
            "baseline_v2": str(args.baseline_v2),
            "baseline_v2_sha256": sha256(args.baseline_v2),
            "decisions_record": str(args.decisions_record),
            "decisions_sha256": sha256(args.decisions_record),
        },
        "terminal_OXT_added": oxt_info,
        "h_minimization": {
            "forcefield": ["amber14-all.xml", "amber14/tip3pfb.xml", "implicit/gbn2.xml"],
            "max_iterations": 1000,
            "heavy_atoms_frozen": True,
            "energy_before_kj_mol": round(float(e_before), 2),
            "energy_after_kj_mol": round(float(e_after), 2),
            "planar_projection": planar_info,
            "max_heavy_displacement_during_hmin_A": max_heavy_disp_hmin,
            "max_experimental_displacement_vs_raw_cif_A": max_exp_disp_vs_raw,
            "experimental_atoms_verified": len(raw_exp),
        },
        "protonation_checks": protonation_checks,
        "water_checks": water_checks,
        "outputs": {
            "dry_protonated_pdb": str(dry_pdb),
            "dry_protonated_sha256": sha256(dry_pdb),
            "dry_atom_count": len(dry_all),
            "dry_heavy_atom_count": len(dry_heavy),
            "waters_protonated_pdb": str(waters_pdb),
            "waters_protonated_sha256": sha256(waters_pdb),
            "waters_atom_count": len(dry_all) + 6,
            "waters_heavy_atom_count": len(dry_heavy) + 2,
        },
        "elapsed_seconds": time.monotonic() - start,
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "dry_atoms": manifest["outputs"]["dry_atom_count"],
                "waters_atoms": manifest["outputs"]["waters_atom_count"],
                "max_exp_disp_A": max_exp_disp_vs_raw,
                "oxt_info": oxt_info,
                "planar_info": planar_info,
                "protonation_checks": protonation_checks,
                "water_checks": water_checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
