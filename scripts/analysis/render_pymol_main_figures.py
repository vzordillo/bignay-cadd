"""Headless Open-Source PyMOL 3.1.0 ray-tracer for publication molecular figures (Figures 1, 2, 4, 5, and S8)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import struct
import sys
from typing import Any

import numpy as np
from pymol import cgo, cmd


def _resolve_repo_root() -> Path:
    """Locate the repository root cleanly when executed via `pymol -cqr`."""
    candidates = [Path.cwd()]
    if "__file__" in globals() and Path(__file__).name == "render_pymol_main_figures.py":
        candidates.insert(0, Path(__file__).resolve().parents[2])
    for arg in sys.argv:
        p = Path(arg)
        if p.name == "render_pymol_main_figures.py" and p.exists():
            candidates.insert(0, p.resolve().parents[2])
    marker = Path("inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb")
    for cand in candidates:
        for base in (cand, *cand.parents):
            if (base / marker).exists():
                return base
    raise RuntimeError(f"Could not locate bignay-cadd repository root from {candidates}")


REPO = _resolve_repo_root()
OUT_DIR = REPO / "outputs" / "figures"
PANEL_DIR = OUT_DIR / "pymol_panels"
ANCHOR_JSON = OUT_DIR / "pymol_main_anchors.json"
PSE_PATH = OUT_DIR / "6rz4_docking_and_candidates.pse"

BOX_CENTER = (40.092, 28.287, 57.099)
BOX_HALF = 15.0
MATCHED_SEEDS = (101, 202, 303)
W_PNG, H_PNG, DPI_PNG = 2000, 1500, 300

_AA3_TO_PRETTY = {
    "ALA": "Ala", "ARG": "Arg", "ASN": "Asn", "ASP": "Asp", "ASH": "Asp",
    "CYS": "Cys", "GLN": "Gln", "GLU": "Glu", "GLH": "Glu", "GLY": "Gly",
    "HIS": "His", "HID": "His", "HIE": "His", "HIP": "His", "ILE": "Ile",
    "LEU": "Leu", "LYS": "Lys", "MET": "Met", "PHE": "Phe", "PRO": "Pro",
    "SER": "Ser", "THR": "Thr", "TRP": "Trp", "TYR": "Tyr", "VAL": "Val",
}


def register_colors() -> None:
    """Register cohesive journal-grade colors for CysLT1R helices, ligands, and subpockets."""
    cmd.set_color("oi_blue", [0.00, 0.45, 0.70])
    cmd.set_color("oi_vermilion", [0.84, 0.37, 0.00])
    cmd.set_color("oi_green", [0.00, 0.60, 0.44])
    cmd.set_color("oi_orange", [0.88, 0.58, 0.04])
    cmd.set_color("oi_purple", [0.58, 0.36, 0.72])
    cmd.set_color("oi_sky", [0.28, 0.65, 0.86])
    cmd.set_color("tm1_col", [0.22, 0.42, 0.66])
    cmd.set_color("tm2_col", [0.24, 0.48, 0.70])
    cmd.set_color("tm3_col", [0.20, 0.55, 0.72])
    cmd.set_color("tm4_col", [0.16, 0.60, 0.68])
    cmd.set_color("ecl2_col", [0.30, 0.70, 0.78])
    cmd.set_color("tm5_col", [0.14, 0.62, 0.58])
    cmd.set_color("tm6_col", [0.15, 0.56, 0.50])
    cmd.set_color("tm7_col", [0.24, 0.49, 0.54])
    cmd.set_color("pocket_ribbon", [0.83, 0.86, 0.90])
    cmd.set_color("res_carbon", [0.56, 0.62, 0.70])
    cmd.set_color("knt_charcoal", [0.18, 0.21, 0.26])
    cmd.set_color("knt_ghost", [0.70, 0.74, 0.80])
    cmd.set_color("lig_teal", [0.04, 0.58, 0.52])
    cmd.set_color("lig_blue", [0.08, 0.46, 0.74])
    cmd.set_color("lig_amber", [0.85, 0.52, 0.08])
    cmd.set_color("lig_plum", [0.58, 0.30, 0.68])
    cmd.set_color("sodium_violet", [0.56, 0.28, 0.76])
    cmd.set_color("disulfide_gold", [0.88, 0.66, 0.14])
    cmd.set_color("water_royal", [0.04, 0.48, 0.84])
    cmd.set_color("hbond_gold", [0.86, 0.56, 0.04])
    cmd.set_color("ionic_violet", [0.56, 0.26, 0.74])
    cmd.set_color("clash_red", [0.82, 0.14, 0.18])
    cmd.set_color("surf_cationic", [0.20, 0.46, 0.82])
    cmd.set_color("surf_anionic", [0.82, 0.28, 0.28])
    cmd.set_color("surf_polar", [0.16, 0.64, 0.66])
    cmd.set_color("surf_hydrophobic", [0.88, 0.76, 0.48])
    cmd.set_color("surf_neutral", [0.88, 0.90, 0.93])
    cmd.set_color("cavity_teal", [0.08, 0.64, 0.54])


def apply_global_style() -> None:
    """Configure crisp, soft-lit PyMOL ray-tracing matching J. Med. Chem. / JCIM aesthetics."""
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.04)
    cmd.set("ray_shadows", 0)
    cmd.set("two_sided_lighting", 1)
    cmd.set("ray_interior_color", "gray95")
    cmd.set("ambient_occlusion_mode", 0)
    cmd.set("ambient", 0.46)
    cmd.set("direct", 0.56)
    cmd.set("reflect", 0.30)
    cmd.set("specular", 0.22)
    cmd.set("shininess", 26)
    cmd.set("hash_max", 300)
    cmd.set("max_threads", 3)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_oval_length", 1.12)
    cmd.set("cartoon_oval_width", 0.22)
    cmd.set("valence", 1)
    cmd.set("valence_size", 0.07)
    cmd.set("stick_radius", 0.16)
    cmd.set("stick_h_scale", 0.65)
    cmd.set("sphere_scale", 0.26)
    cmd.set("dash_gap", 0.22)
    cmd.set("dash_length", 0.22)
    cmd.set("dash_radius", 0.06)
    cmd.set("dash_round_ends", 1)
    cmd.set("surface_quality", 1)
    cmd.set("mesh_width", 0.65)


def make_subtle_box_cgo(center: tuple[float, float, float], half: float, radius: float = 0.11) -> list[float]:
    """Build a thin, understated slate-grey CGO wireframe for the 30x30x30 A search grid.

    Args:
        center: Cartesian `(x, y, z)` center of the cubic grid box.
        half: Half-edge length in Angstroms (`15.0`).
        radius: Cylinder radius in Angstroms.

    Returns:
        Flat PyMOL CGO command list.
    """
    cx, cy, cz = center
    corners = [
        (cx + dx, cy + dy, cz + dz)
        for dx in (-half, half)
        for dy in (-half, half)
        for dz in (-half, half)
    ]
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    col = [0.46, 0.53, 0.62]
    obj: list[float] = []
    for i, j in edges:
        x1, y1, z1 = corners[i]
        x2, y2, z2 = corners[j]
        obj.extend([cgo.CYLINDER, x1, y1, z1, x2, y2, z2, radius, *col, *col])
    return obj


def build_smooth_rxdock_cavity(as_path: Path) -> tuple[float, float, float]:
    """Build a smooth translucent Gaussian isosurface from the binary RxDock `.as` cavity file.

    Args:
        as_path: Path to `rxdock_cavity_dry.as`.

    Returns:
        Cartesian `(x, y, z)` centroid of the cavity.
    """
    raw = as_path.read_bytes()
    n_vox = 11926
    idx = raw.find(struct.pack("<I", n_vox))
    if idx < 0:
        raise RuntimeError(f"Could not locate {n_vox} voxel header in {as_path}")
    vals = np.frombuffer(raw, dtype="<f8", count=n_vox * 3, offset=idx + 4).reshape(n_vox, 3)
    centroid = (float(vals[:, 0].mean()), float(vals[:, 1].mean()), float(vals[:, 2].mean()))

    ijk = np.rint(vals * 2.0).astype(int)
    ds = vals[((ijk[:, 0] & 1) == 0) & ((ijk[:, 1] & 1) == 0) & ((ijk[:, 2] & 1) == 0)]
    pdb_lines = [
        f"HETATM{i:5d}  C   CAV Z   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        for i, (x, y, z) in enumerate(ds, 1)
    ]
    cmd.read_pdbstr("\n".join(pdb_lines), "cav_pts")
    cmd.hide("everything", "cav_pts")
    cmd.alter("cav_pts", "vdw=1.18")
    cmd.map_new("cav_map", "gaussian", 0.85, "cav_pts", 2.6)
    cmd.isosurface("cav_iso", "cav_map", 0.42)
    cmd.color("cavity_teal", "cav_iso")
    cmd.set("transparency", 0.56, "cav_iso")
    cmd.disable("cav_iso")
    cmd.delete("cav_pts")
    return centroid


def color_cpk(selection: str, carbon_color: str) -> None:
    """Apply crisp CPK heteroatom coloring with a chosen carbon tint.

    Args:
        selection: PyMOL atom selection string.
        carbon_color: Registered PyMOL color name for carbons.
    """
    cmd.color(carbon_color, f"({selection}) and elem C")
    cmd.color("marine", f"({selection}) and elem N")
    cmd.color("firebrick", f"({selection}) and elem O")
    cmd.color("disulfide_gold", f"({selection}) and elem S")
    cmd.color("orange", f"({selection}) and elem P")
    cmd.color("white", f"({selection}) and elem H")


def atom_xyz(selection: str) -> tuple[float, float, float]:
    """Return 3D `(x, y, z)` coordinates of a single-atom PyMOL selection.

    Args:
        selection: PyMOL selection resolving to one atom.

    Returns:
        Cartesian `(x, y, z)` tuple.
    """
    model = cmd.get_model(selection)
    assert len(model.atom) == 1, f"Expected 1 atom for {selection!r}, got {len(model.atom)}"
    return tuple(float(c) for c in model.atom[0].coord)  # type: ignore[return-value]


def centroid_xyz(selection: str) -> tuple[float, float, float]:
    """Return heavy-atom centroid `(x, y, z)` of a PyMOL selection.

    Args:
        selection: PyMOL selection string.

    Returns:
        Cartesian `(x, y, z)` centroid tuple.
    """
    model = cmd.get_model(f"({selection}) and not elem H")
    if not model.atom:
        model = cmd.get_model(selection)
    coords = np.array([a.coord for a in model.atom], dtype=float)
    mean = coords.mean(axis=0)
    return (float(mean[0]), float(mean[1]), float(mean[2]))


def midpoint_xyz(p1: tuple[float, float, float], p2: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return Cartesian midpoint between two 3D points.

    Args:
        p1: First `(x, y, z)` point.
        p2: Second `(x, y, z)` point.

    Returns:
        Midpoint `(x, y, z)` tuple.
    """
    return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5, (p1[2] + p2[2]) * 0.5)


def project_xyz(xyz: tuple[float, float, float]) -> list[float]:
    """Project 3D model coordinates onto 2D PNG pixel coordinates (`W_PNG x H_PNG`).

    Args:
        xyz: Cartesian `(x, y, z)` point in Angstroms.

    Returns:
        Two-element `[px, py]` pixel coordinate list.
    """
    v = cmd.get_view(0)
    rot = np.array(v[0:9]).reshape(3, 3)
    trans = np.array(v[9:12])
    orig = np.array(v[12:15])
    fov = float(cmd.get("field_of_view"))
    half_h = abs(trans[2]) * math.tan(math.radians(fov / 2.0))
    half_w = half_h * (W_PNG / H_PNG)
    p = rot.T @ (np.array(xyz, dtype=float) - orig) + trans
    px = (p[0] / half_w * 0.5 + 0.5) * W_PNG
    py = (0.5 - p[1] / half_h * 0.5) * H_PNG
    return [round(float(px), 2), round(float(py), 2)]


def _project_visible_obstacles(selection: str) -> list[list[float]]:
    """Project heavy atoms of `selection` onto screen pixel coordinates for collision avoidance."""
    model = cmd.get_model(f"({selection}) and not elem H")
    pts: list[list[float]] = []
    for atom in model.atom:
        px, py = project_xyz((float(atom.coord[0]), float(atom.coord[1]), float(atom.coord[2])))
        if 0.0 <= px <= W_PNG and 0.0 <= py <= H_PNG:
            pts.append([px, py])
    return pts


def set_upright_tm_camera(tm_center: np.ndarray, tm_normal: np.ndarray, front_hint: np.ndarray) -> None:
    """Orient PyMOL's camera so the GPCR transmembrane normal points strictly upward (`+Y`).

    Args:
        tm_center: 3D center of the 7-TM hydrophobic core.
        tm_normal: Unit vector pointing intracellular -> extracellular.
        front_hint: Vector hinting which side should face toward the viewer (`+Z`).
    """
    y_axis = tm_normal / np.linalg.norm(tm_normal)
    z_raw = front_hint - np.dot(front_hint, y_axis) * y_axis
    z_axis = z_raw / np.linalg.norm(z_raw)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    view = [
        *rot.reshape(-1).tolist(),
        0.0, 0.0, -108.0,
        float(tm_center[0]), float(tm_center[1]), float(tm_center[2]),
        65.0, 155.0, 1.0,
    ]
    cmd.set_view(view)


def load_pose_state(sdf_path: Path, obj_name: str, state_index: int = 1) -> None:
    """Load one 1-based state from a multi-pose SDF into a clean single-state PyMOL object.

    Args:
        sdf_path: Path to multi-pose SDF file.
        obj_name: Target PyMOL object name.
        state_index: 1-based conformer/pose index to extract.
    """
    tmp = f"_tmp_{obj_name}"
    cmd.load(str(sdf_path), tmp)
    cmd.create(obj_name, tmp, state_index, 1)
    cmd.delete(tmp)
    cmd.hide("everything", obj_name)


def load_rxdock_redock_top_score(seed_dir: Path, obj_name: str) -> None:
    """Load the minimum total-SCORE pose from a RxDock redocking seed directory.

    Args:
        seed_dir: Path to `outputs/docking/redocking_6rz4_rxdock/PRA_deprot/seed-<N>`.
        obj_name: Target PyMOL object name.
    """
    meta = json.loads((seed_dir / "metadata.json").read_text(encoding="utf-8"))
    best_row = min(meta["scores"], key=lambda r: float(r["score_total"]))
    load_pose_state(seed_dir / "poses.sdf", obj_name, state_index=int(best_row["mode"]))


def _select_waters_median_seed(sid: str) -> tuple[int, float]:
    """Return `(median_seed, median_score)` across matched seeds `(101, 202, 303)` in `+Waters` Vina."""
    seed_scores: list[tuple[int, float]] = []
    for sd in MATCHED_SEEDS:
        meta_p = REPO / "outputs/docking/screening_28_vina_waters" / sid / f"seed-{sd}" / "metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        seed_scores.append((sd, float(meta["scores"][0]["affinity_kcal_mol"])))
    med_val = float(statistics.median([sc for _, sc in seed_scores]))
    best_sd, best_sc = min(seed_scores, key=lambda pair: (abs(pair[1] - med_val), pair[0]))
    return best_sd, round(best_sc, 2)


def _select_featured_pose_spec(row: dict[str, str]) -> dict[str, Any]:
    """Select canonical PoseBusters-valid pose, engine, seed, and score for Figure 4 and Figure S8."""
    code = row["code"]
    sid = row["refined_state_id"]
    if code == "PRA":
        w_sd, w_sc = _select_waters_median_seed(sid)
        return {
            "code": code,
            "engine_label": "Vina +Waters",
            "seed": w_sd,
            "score_val": w_sc,
            "score_text": f"{w_sc:.2f} kcal/mol",
            "sdf_rel": f"outputs/docking/screening_28_vina_waters/{sid}/seed-{w_sd}/poses.sdf",
            "uses_waters": True,
            "lig_color": "lig_blue",
        }
    if code == "STI" or row.get("vina_pb_pass", "True").strip().lower() != "true":
        a_sd = int(row["ad4_rep_seed"])
        a_sc = float(row["ad4_score_kcal_mol"])
        return {
            "code": code,
            "engine_label": "AutoDock4 dry",
            "seed": a_sd,
            "score_val": round(a_sc, 2),
            "score_text": f"{a_sc:.2f} kcal/mol",
            "sdf_rel": f"outputs/docking/screening_87_ad4_dry/{sid}/seed-{a_sd}/poses.sdf",
            "uses_waters": False,
            "lig_color": "lig_amber",
        }
    if code == "LRG":
        rx_ok = row.get("rxdock_pb_pass", "True").strip().lower() == "true"
        rx_rk = float(row["rxdock_inter_rank"])
        vi_rk = float(row["vina_rank"])
        if rx_ok and rx_rk <= vi_rk:
            r_sd = int(row["rxdock_rep_seed"])
            r_sc = float(row["rxdock_inter_score"])
            return {
                "code": code,
                "engine_label": "RxDock dry",
                "seed": r_sd,
                "score_val": round(r_sc, 2),
                "score_text": f"SCORE.INTER {r_sc:.2f}",
                "sdf_rel": f"outputs/docking/screening_87_rxdock_dry/{sid}/seed-{r_sd}/poses.sdf",
                "uses_waters": False,
                "lig_color": "lig_plum",
            }
    v_sd = int(row["vina_rep_seed"])
    v_sc = float(row["vina_score_kcal_mol"])
    col_map = {"GLC": "lig_teal", "VTE": "lig_amber", "LRG": "lig_plum", "SQU": "lig_amber", "RHA": "lig_teal"}
    return {
        "code": code,
        "engine_label": "Vina dry",
        "seed": v_sd,
        "score_val": round(v_sc, 2),
        "score_text": f"{v_sc:.2f} kcal/mol",
        "sdf_rel": f"outputs/docking/screening_87_vina_dry/{sid}/seed-{v_sd}/poses.sdf",
        "uses_waters": False,
        "lig_color": col_map.get(code, "lig_teal"),
    }


def _detect_dynamic_pose_contacts(
    rec_h_obj: str,
    lig_h_obj: str,
    lig_clean_obj: str,
    *,
    include_waters: bool = False,
    max_dashes: int = 5,
    max_residues: int = 7,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str, str]], list[str]]:
    """Detect exact polar H-bonds and pocket sidechains from 3D coordinates for stereodefined poses."""
    rec_sel = f"{rec_h_obj} and (polymer.protein" + (" or resn HOH)" if include_waters else ")")
    rec_model = cmd.get_model(rec_sel)
    lig_model = cmd.get_model(lig_h_obj)

    rec_heavy = [a for a in rec_model.atom if a.symbol != "H"]
    rec_hs = [a for a in rec_model.atom if a.symbol == "H"]
    lig_heavy = [a for a in lig_model.atom if a.symbol != "H"]
    lig_hs = [a for a in lig_model.atom if a.symbol == "H"]

    def _attached_h_coords(heavy_atom: Any, h_list: list[Any], same_res: bool) -> list[np.ndarray]:
        hx: list[np.ndarray] = []
        p0 = np.array(heavy_atom.coord, dtype=float)
        for ha in h_list:
            if same_res and (ha.chain != heavy_atom.chain or ha.resi != heavy_atom.resi):
                continue
            ph = np.array(ha.coord, dtype=float)
            if float(np.linalg.norm(ph - p0)) <= 1.35:
                hx.append(ph)
        return hx

    rec_polar = [a for a in rec_heavy if a.symbol in ("N", "O", "S")]
    lig_polar = [a for a in lig_heavy if a.symbol in ("N", "O", "S")]

    rot_donors = {
        ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("CYS", "SG"), ("LYS", "NZ"),
    }

    cand_hbonds: list[tuple[float, Any, Any, bool]] = []
    for ra in rec_polar:
        pr = np.array(ra.coord, dtype=float)
        is_wat = ra.resn in ("HOH", "WAT")
        ra_hs = _attached_h_coords(ra, rec_hs, same_res=True)
        ra_is_rot = (ra.resn, ra.name) in rot_donors
        for la in lig_polar:
            pl = np.array(la.coord, dtype=float)
            dist = float(np.linalg.norm(pr - pl))
            if dist < 2.25 or dist > 3.50:
                continue
            la_hs = _attached_h_coords(la, lig_hs, same_res=False)

            valid = False
            if is_wat:
                valid = True
            else:
                # Check explicit D-H...A from receptor -> ligand or ligand -> receptor
                for ph in ra_hs:
                    v1 = pr - ph
                    v2 = pl - ph
                    ang = math.degrees(
                        math.acos(
                            float(np.clip(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6), -1.0, 1.0))
                        )
                    )
                    if ang >= 120.0 and float(np.linalg.norm(v2)) <= 2.70:
                        valid = True
                for ph in la_hs:
                    v1 = pl - ph
                    v2 = pr - ph
                    ang = math.degrees(
                        math.acos(
                            float(np.clip(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6), -1.0, 1.0))
                        )
                    )
                    if ang >= 120.0 and float(np.linalg.norm(v2)) <= 2.70:
                        valid = True
                if not valid and (ra_is_rot or len(la_hs) >= 1) and dist <= 3.35:
                    valid = True
            if valid:
                cand_hbonds.append((dist, ra, la, is_wat))

    cand_hbonds.sort(key=lambda item: item[0])
    chosen_dashes: list[tuple[str, str, str, str]] = []
    seen_res_keys: set[tuple[str, str]] = set()
    backbone_sels: list[str] = []
    residues_out: list[tuple[str, str, str]] = []

    for dist, ra, la, is_wat in cand_hbonds:
        rkey = (ra.chain, str(ra.resi))
        if rkey in seen_res_keys:
            continue
        seen_res_keys.add(rkey)
        if is_wat:
            d_name = f"d_w{ra.resi}"
            s1 = f"rec and chain {ra.chain} and resi {ra.resi} and name {ra.name}"
            s2 = f"{lig_clean_obj} and id {la.id}"
            chosen_dashes.append((d_name, s1, s2, "water_royal"))
        else:
            pretty = f"{_AA3_TO_PRETTY.get(ra.resn, ra.resn.capitalize())}{ra.resi}"
            d_name = f"d_{pretty.lower()}"
            s1 = f"rec and chain {ra.chain} and resi {ra.resi} and name {ra.name}"
            s2 = f"{lig_clean_obj} and id {la.id}"
            chosen_dashes.append((d_name, s1, s2, "hbond_gold"))
            res_sel = f"chain {ra.chain} and resi {ra.resi}"
            if ra.name in ("O", "N"):
                backbone_sels.append(res_sel)
                tip_sel = f"name C+O+{ra.name}"
            else:
                tip_sel = f"name {ra.name}"
            residues_out.append((pretty, res_sel, tip_sel))
        if len(chosen_dashes) >= max_dashes:
            break

    # Fill remaining pocket sidechains up to `max_residues` by closest heavy-atom contact
    lig_xyz = np.array([a.coord for a in lig_heavy], dtype=float)
    by_res_min_dist: dict[tuple[str, str, str], float] = {}
    for ra in rec_heavy:
        if ra.resn in ("HOH", "WAT") or ra.name in ("N", "CA", "C", "O"):
            continue
        rk = (ra.chain, str(ra.resi), ra.resn)
        dmin = float(np.min(np.linalg.norm(lig_xyz - np.array(ra.coord, dtype=float), axis=1)))
        if dmin < by_res_min_dist.get(rk, 999.0):
            by_res_min_dist[rk] = dmin

    for (ch, resi, resn), dmin in sorted(by_res_min_dist.items(), key=lambda kv: kv[1]):
        if len(residues_out) >= max_residues or dmin > 4.35:
            break
        if (ch, resi) in seen_res_keys:
            continue
        seen_res_keys.add((ch, resi))
        pretty = f"{_AA3_TO_PRETTY.get(resn, resn.capitalize())}{resi}"
        residues_out.append((pretty, f"chain {ch} and resi {resi}", "not (name N+CA+C+O)"))

    return residues_out, chosen_dashes, backbone_sels


def parse_only_filter() -> set[str] | None:
    """Parse optional `--only=panel1,panel2` CLI filter for rapid panel re-rendering.

    Returns:
        Set of requested panel keys, or None to render all panels.
    """
    for arg in sys.argv[1:]:
        if arg.startswith("--only="):
            return {x.strip() for x in arg.split("=", 1)[1].split(",") if x.strip()}
    return None


def main() -> None:
    """Render all publication 3D PyMOL panels, projected anchors, and local `.pse` session."""
    only_panels = parse_only_filter()
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    cmd.reinitialize()
    register_colors()
    apply_global_style()

    with (REPO / "records/bignay_87_results.csv").open("r", encoding="utf-8", newline="") as handle:
        master_by_code = {r["code"]: r for r in csv.DictReader(handle)}

    # 1. Load prepared receptor models (keeping a full-H reference copy for exact H-bond geometry)
    cmd.load(str(REPO / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb"), "rec_full_h")
    cmd.hide("everything", "rec_full_h")
    cmd.create("rec", "rec_full_h")
    cmd.load(str(REPO / "inputs/reference/6rz4/knt_crystal.sdf"), "knt_crystal")
    cmd.remove("rec and hydro")
    cmd.remove("knt_crystal and hydro")
    cmd.hide("everything", "all")

    cmd.select("waters_sel", "rec and resn HOH")
    cmd.select("protein_sel", "rec and polymer.protein")
    cmd.select("disulfides_sel", "rec and ((chain A and resi 14+96+173) or (chain B and resi 267))")
    cmd.select("sodium_sel", "rec and ((chain A and resi 69) or (chain B and resi 291))")

    # 2. Load 3-seed representative redocking poses (Figure 2A)
    load_pose_state(REPO / "outputs/docking/redocking_6rz4_vina/dry_pra_deprot/seed-101/poses.sdf", "rd_vina_rep", 1)
    load_pose_state(REPO / "outputs/docking/redocking_6rz4_ad4/PRA_deprot/seed-101/poses.sdf", "rd_ad4_rep", 1)
    load_rxdock_redock_top_score(REPO / "outputs/docking/redocking_6rz4_rxdock/PRA_deprot/seed-101", "rd_rx_rep")
    for obj in ("rd_vina_rep", "rd_ad4_rep", "rd_rx_rep"):
        cmd.remove(f"{obj} and hydro")

    # 3. Load single-pose binding modes dynamically from `records/bignay_87_results.csv`
    featured_codes = ("PRA", "GLC", "VTE", "LRG", "SQU", "RHA", "STI")
    pose_specs: dict[str, dict[str, Any]] = {}
    for code in featured_codes:
        spec = _select_featured_pose_spec(master_by_code[code])
        pose_specs[code] = spec
        sdf_p = REPO / spec["sdf_rel"]
        load_pose_state(sdf_p, f"bind_{code}_h", 1)
        cmd.create(f"bind_{code}", f"bind_{code}_h")
        cmd.remove(f"bind_{code} and hydro")
        cmd.hide("everything", f"bind_{code}_h")
        cmd.hide("everything", f"bind_{code}")

    # 4. Load Dry vs +Waters pairs for Figure 5 (PRA, LRG, EPI)
    water_pair_meta: dict[str, dict[str, Any]] = {}
    for code in ("PRA", "LRG", "EPI"):
        sid = master_by_code[code]["refined_state_id"]
        dry_sd = int(master_by_code[code]["vina_rep_seed"])
        wat_sd, wat_sc = _select_waters_median_seed(sid)
        water_pair_meta[code] = {"sid": sid, "dry_seed": dry_sd, "wat_seed": wat_sd, "wat_score": wat_sc}
        load_pose_state(
            REPO / "outputs/docking/screening_87_vina_dry" / sid / f"seed-{dry_sd}" / "poses.sdf",
            f"w_{code}_dry_h",
            1,
        )
        load_pose_state(
            REPO / "outputs/docking/screening_28_vina_waters" / sid / f"seed-{wat_sd}" / "poses.sdf",
            f"w_{code}_wat_h",
            1,
        )
        cmd.create(f"w_{code}_dry", f"w_{code}_dry_h")
        cmd.create(f"w_{code}_wat", f"w_{code}_wat_h")
        cmd.remove(f"w_{code}_dry and hydro")
        cmd.remove(f"w_{code}_wat and hydro")
        cmd.hide("everything", f"w_{code}_dry_h")
        cmd.hide("everything", f"w_{code}_wat_h")
        cmd.hide("everything", f"w_{code}_dry")
        cmd.hide("everything", f"w_{code}_wat")

    # 5. Build subtle docking box & smooth Gaussian RxDock cavity isosurface
    cmd.load_cgo(make_subtle_box_cgo(BOX_CENTER, BOX_HALF, radius=0.11), "docking_box")
    cmd.disable("docking_box")
    cav_centroid = build_smooth_rxdock_cavity(REPO / "inputs/prepared/receptor_6rz4/rxdock_cavity_dry.as")

    tm_ca = np.array([a.coord for a in cmd.get_model("protein_sel and name CA").atom], dtype=float)
    tm_center = tm_ca.mean(axis=0)
    _, _, vh = np.linalg.svd(tm_ca - tm_center, full_matrices=False)
    tm_normal = vh[0]
    knt_c = np.array(centroid_xyz("knt_crystal"), dtype=float)
    if float(np.dot(knt_c - tm_center, tm_normal)) < 0:
        tm_normal = -tm_normal

    cmd.create("rec_surf", "protein_sel")
    cmd.hide("everything", "rec_surf")

    anchors: dict[str, Any] = {}
    if ANCHOR_JSON.is_file():
        anchors = json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))

    def reset_scene_visibility() -> None:
        """Hide all objects and clear temporary distance measurements."""
        cmd.hide("everything", "all")
        cmd.disable("docking_box")
        cmd.disable("cav_iso")
        cmd.set("cartoon_transparency", 0.0, "protein_sel")
        cmd.set("stick_transparency", 0.0, "all")
        cmd.set("ray_transparency_oblique", 0.0)
        for obj_name in list(cmd.get_object_list("all")):
            if obj_name.startswith("dist_"):
                cmd.delete(obj_name)

    def maybe_ray(panel_key: str, filename: str, scene_key: str) -> None:
        """Store a named PyMOL scene and ray-trace if selected."""
        cmd.scene(scene_key, "store")
        if only_panels is None or panel_key in only_panels:
            out_png = PANEL_DIR / filename
            cmd.ray(W_PNG, H_PNG)
            cmd.png(str(out_png), dpi=DPI_PNG)
            print(f"Rendered {out_png.name}")

    # =========================================================================
    # PANEL 1A — Upright 7-TM GPCR Topology (Strict Vertical Membrane Axis)
    # =========================================================================
    reset_scene_visibility()
    cmd.show("cartoon", "protein_sel")
    cmd.color("tm1_col", "protein_sel and chain A and resi 11-55")
    cmd.color("tm2_col", "protein_sel and chain A and resi 56-91")
    cmd.color("tm3_col", "protein_sel and chain A and resi 92-131")
    cmd.color("tm4_col", "protein_sel and chain A and resi 132-159")
    cmd.color("ecl2_col", "protein_sel and chain A and resi 160-178")
    cmd.color("tm5_col", "protein_sel and chain A and resi 179-222")
    cmd.color("tm6_col", "protein_sel and chain B and resi 225-265")
    cmd.color("tm7_col", "protein_sel and chain B and resi 266-300")
    cmd.set("cartoon_transparency", 0.08, "protein_sel")

    cmd.show("sticks", "disulfides_sel and not (name C+O+N)")
    cmd.color("disulfide_gold", "disulfides_sel")
    cmd.set("stick_radius", 0.14, "disulfides_sel")

    cmd.show("sticks", "sodium_sel and not (name C+O+N)")
    color_cpk("sodium_sel", "sodium_violet")
    cmd.set("stick_radius", 0.16, "sodium_sel")

    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.20, "knt_crystal")

    tm1_c = np.array(centroid_xyz("protein_sel and chain A and resi 20-45"))
    tm5_c = np.array(centroid_xyz("protein_sel and chain A and resi 185-210"))
    ecl2_c = np.array(centroid_xyz("protein_sel and chain A and resi 165-176"))
    front_hint = (ecl2_c - tm_center) + 0.5 * np.cross(tm_normal, tm5_c - tm1_c)
    set_upright_tm_camera(tm_center, tm_normal, front_hint)
    cmd.zoom("protein_sel", buffer=6.0)

    ext_pt = tuple((tm_center + 15.0 * tm_normal).tolist())
    int_pt = tuple((tm_center - 15.0 * tm_normal).tolist())
    anchors["f1_a_membrane_7tm"] = {
        "ext_leaflet_y": project_xyz(ext_pt)[1],
        "int_leaflet_y": project_xyz(int_pt)[1],
        "knt": project_xyz(centroid_xyz("knt_crystal")),
        "ecl2": project_xyz(centroid_xyz("protein_sel and chain A and resi 167-175")),
        "disulfide_ecl2": project_xyz(centroid_xyz("rec and chain A and resi 96+173 and name SG")),
        "disulfide_nt": project_xyz(centroid_xyz("rec and ((chain A and resi 14) or (chain B and resi 267)) and name SG")),
        "na_dyad": project_xyz(centroid_xyz("sodium_sel")),
        "icl3_break": project_xyz(centroid_xyz("rec and ((chain A and resi 222) or (chain B and resi 225)) and name CA")),
        "tm1": project_xyz(centroid_xyz("protein_sel and chain A and resi 15-22")),
        "tm2": project_xyz(centroid_xyz("protein_sel and chain A and resi 78-84")),
        "tm3": project_xyz(centroid_xyz("protein_sel and chain A and resi 95-102")),
        "tm4": project_xyz(centroid_xyz("protein_sel and chain A and resi 150-156")),
        "tm5": project_xyz(centroid_xyz("protein_sel and chain A and resi 208-216")),
        "tm6": project_xyz(centroid_xyz("protein_sel and chain B and resi 256-263")),
        "tm7": project_xyz(centroid_xyz("protein_sel and chain B and resi 268-274")),
    }
    maybe_ray("f1_a", "f1_a_membrane_7tm.png", "F1A_membrane_7tm")

    # =========================================================================
    # PANEL 1B — Smooth Translucent RxDock Cavity Isosurface & 30 A Search Box
    # =========================================================================
    reset_scene_visibility()
    cmd.show("cartoon", "protein_sel")
    cmd.color("pocket_ribbon", "protein_sel")
    cmd.set("cartoon_transparency", 0.68, "protein_sel")
    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.21, "knt_crystal")
    cmd.enable("docking_box")
    cmd.show("cgo", "docking_box")
    cmd.enable("cav_iso")
    cmd.show("surface", "cav_iso")
    cmd.set("transparency", 0.52, "cav_iso")
    cmd.set("ray_transparency_oblique", 0.65)
    cmd.orient("knt_crystal")
    cmd.turn("x", -14)
    cmd.turn("y", 18)
    cmd.zoom("docking_box", buffer=0.8)

    # Sample box wireframe segments to locate a crisp visible upper-left edge point inside viewport
    cx, cy, cz = BOX_CENTER
    box_corners = [
        (cx + dx, cy + dy, cz + dz)
        for dx in (-BOX_HALF, BOX_HALF)
        for dy in (-BOX_HALF, BOX_HALF)
        for dz in (-BOX_HALF, BOX_HALF)
    ]
    box_edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    edge_samples: list[list[float]] = []
    for i_c, j_c in box_edges:
        p_a = np.array(box_corners[i_c], dtype=float)
        p_b = np.array(box_corners[j_c], dtype=float)
        for t in np.linspace(0.15, 0.85, 9):
            pt_proj = project_xyz(tuple((p_a * (1.0 - t) + p_b * t).tolist()))
            if 180.0 <= pt_proj[0] <= 950.0 and 160.0 <= pt_proj[1] <= 520.0:
                edge_samples.append(pt_proj)
    best_box_pt = min(edge_samples, key=lambda xy: xy[1] + 0.35 * xy[0]) if edge_samples else [420.0, 220.0]

    anchors["f1_b_pocket_isosurface"] = {
        "knt": project_xyz(centroid_xyz("knt_crystal and id 11+12+13+14")),
        "cavity": project_xyz(cav_centroid),
        "box_edge": best_box_pt,
        "ecl2_lid": project_xyz(centroid_xyz("rec and chain A and resi 174")),
    }
    maybe_ray("f1_b", "f1_b_pocket_isosurface.png", "F1B_pocket_isosurface")

    # =========================================================================
    # Establish Canonical Orthosteric Pocket Camera
    # =========================================================================
    cmd.orient("knt_crystal")
    cmd.turn("x", 18)
    cmd.turn("y", -22)
    cmd.turn("z", -8)
    cmd.zoom("knt_crystal", buffer=5.2)
    pocket_view_wide = cmd.get_view(0)

    cmd.zoom("knt_crystal", buffer=3.8)
    pocket_view_tight = cmd.get_view(0)

    # =========================================================================
    # PANEL 1C — Cutaway Amphipathic Orthosteric Pocket Surface
    # =========================================================================
    reset_scene_visibility()
    cmd.show("cartoon", "protein_sel")
    cmd.color("pocket_ribbon", "protein_sel")
    cmd.set("cartoon_transparency", 0.84, "protein_sel")

    cmd.select("pocket_wall", "rec_surf and byres (rec_surf within 6.2 of knt_crystal)")
    cmd.color("surf_neutral", "rec_surf")
    cmd.show("surface", "pocket_wall")
    cmd.color("surf_neutral", "pocket_wall")
    cmd.color("surf_cationic", "pocket_wall and ((chain A and resi 79) or (chain B and resi 253))")
    cmd.color("surf_anionic", "pocket_wall and chain A and resi 175")
    cmd.color("surf_polar", "pocket_wall and ((chain A and resi 100+104+190) or (chain B and resi 249+256))")
    cmd.color(
        "surf_hydrophobic",
        "pocket_wall and ((chain A and resi 103+108+112+150+158+174+189) or (chain B and resi 257+260+277+281))",
    )
    cmd.set("transparency", 0.24, "rec_surf")

    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.20, "knt_crystal")

    cmd.set_view(pocket_view_wide)
    cmd.clip("slab", 24.0)
    cmd.clip("move", -2.2)
    anchors["f1_c_amphipathic_surface"] = {
        "cationic": project_xyz(centroid_xyz("rec and ((chain A and resi 79) or (chain B and resi 253))")),
        "polar": project_xyz(centroid_xyz("rec and ((chain A and resi 104) or (chain B and resi 249))")),
        "hydrophobic": project_xyz(centroid_xyz("rec and chain A and resi 150+108")),
        "hydrophobic_upper": project_xyz(centroid_xyz("rec and ((chain A and resi 158) or (chain B and resi 257))")),
        "acidic": project_xyz(centroid_xyz("rec and chain A and resi 175 and name CG+CD+OE1+OE2")),
    }
    maybe_ray("f1_c", "f1_c_amphipathic_surface.png", "F1C_amphipathic_surface")

    # =========================================================================
    # PANEL 1D — Crystal Pranlukast (KNT) 3D Binding Pocket
    # =========================================================================
    reset_scene_visibility()
    cmd.show("cartoon", "protein_sel")
    cmd.color("pocket_ribbon", "protein_sel")
    cmd.set("cartoon_transparency", 0.85, "protein_sel")

    knt_res = (
        "rec and ("
        "(chain A and resi 79+104+108+150+158) or "
        "(chain B and resi 249+253+256))"
    )
    cmd.show("sticks", f"({knt_res}) and not (name C+O+N)")
    color_cpk(knt_res, "res_carbon")
    cmd.set("stick_radius", 0.11, knt_res)

    cmd.show("spheres", "waters_sel")
    cmd.color("water_royal", "waters_sel")
    cmd.set("sphere_scale", 0.34, "waters_sel")

    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.19, "knt_crystal")

    cmd.distance("dist_1d_tyr104", "rec and chain A and resi 104 and name OH", "knt_crystal and id 1")
    cmd.distance("dist_1d_w2106", "rec and chain W and resi 2106 and name O", "knt_crystal and id 20")
    cmd.distance("dist_1d_w2111", "rec and chain W and resi 2111 and name O", "knt_crystal and id 21")
    cmd.distance("dist_1d_arg79", "rec and chain A and resi 79 and name NH1", "knt_crystal and id 2")
    cmd.hide("labels", "dist_1d_*")
    cmd.color("hbond_gold", "dist_1d_tyr104")
    cmd.color("water_royal", "dist_1d_w2106")
    cmd.color("water_royal", "dist_1d_w2111")
    cmd.color("ionic_violet", "dist_1d_arg79")

    cmd.set_view(pocket_view_tight)
    anchors["f1_d_knt_crystal_3d"] = {
        "Arg79": project_xyz(centroid_xyz("rec and chain A and resi 79 and name CZ+NH1+NH2")),
        "Tyr104": project_xyz(centroid_xyz("rec and chain A and resi 104 and name CE1+CE2+CZ+OH")),
        "Tyr108": project_xyz(centroid_xyz("rec and chain A and resi 108 and name CG+CD1+CD2+OH")),
        "Phe150": project_xyz(centroid_xyz("rec and chain A and resi 150 and name CG+CD1+CE1+CZ")),
        "Phe158": project_xyz(centroid_xyz("rec and chain A and resi 158 and name CG+CD1+CE1+CZ")),
        "Tyr249": project_xyz(centroid_xyz("rec and chain B and resi 249 and name CE1+CZ+OH")),
        "Arg253": project_xyz(centroid_xyz("rec and chain B and resi 253 and name CZ+NH1+NH2")),
        "His256": project_xyz(centroid_xyz("rec and chain B and resi 256 and name CG+ND1+CE1+NE2")),
        "W2106": project_xyz(atom_xyz("rec and chain W and resi 2106 and name O")),
        "W2111": project_xyz(atom_xyz("rec and chain W and resi 2111 and name O")),
        "d_tyr104": project_xyz(midpoint_xyz(atom_xyz("rec and chain A and resi 104 and name OH"), atom_xyz("knt_crystal and id 1"))),
        "d_w2106": project_xyz(midpoint_xyz(atom_xyz("rec and chain W and resi 2106 and name O"), atom_xyz("knt_crystal and id 20"))),
        "d_w2111": project_xyz(midpoint_xyz(atom_xyz("rec and chain W and resi 2111 and name O"), atom_xyz("knt_crystal and id 21"))),
        "d_arg79": project_xyz(midpoint_xyz(atom_xyz("rec and chain A and resi 79 and name NH1"), atom_xyz("knt_crystal and id 2"))),
        "obstacles": _project_visible_obstacles(f"knt_crystal or waters_sel or (({knt_res}) and not (name C+O+N))"),
    }
    maybe_ray("f1_d", "f1_d_knt_crystal_3d.png", "F1D_knt_crystal_3d")

    # =========================================================================
    # PANEL 2A — 3D Multi-Method Pranlukast Crystal Pose Recovery Overlay
    # =========================================================================
    reset_scene_visibility()
    cmd.show("cartoon", "protein_sel")
    cmd.color("pocket_ribbon", "protein_sel")
    cmd.set("cartoon_transparency", 0.86, "protein_sel")

    rd_res = "rec and ((chain A and resi 79+104+158) or (chain B and resi 253+256))"
    cmd.show("sticks", f"({rd_res}) and not (name C+O+N)")
    color_cpk(rd_res, "res_carbon")
    cmd.set("stick_radius", 0.10, rd_res)

    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.20, "knt_crystal")

    for obj_name, c_col, rad in (
        ("rd_vina_rep", "oi_blue", 0.145),
        ("rd_ad4_rep", "oi_orange", 0.135),
        ("rd_rx_rep", "oi_green", 0.135),
    ):
        cmd.show("sticks", obj_name)
        color_cpk(obj_name, c_col)
        cmd.set("stick_radius", rad, obj_name)

    cmd.set_view(pocket_view_tight)
    anchors["f2_a_redocking_3method_3d"] = {
        "Arg79": project_xyz(centroid_xyz("rec and chain A and resi 79 and name CZ+NH1+NH2")),
        "Tyr104": project_xyz(centroid_xyz("rec and chain A and resi 104 and name CE1+CZ+OH")),
        "Phe158": project_xyz(centroid_xyz("rec and chain A and resi 158 and name CG+CE1+CZ")),
        "Arg253": project_xyz(centroid_xyz("rec and chain B and resi 253 and name CZ+NH1+NH2")),
        "His256": project_xyz(centroid_xyz("rec and chain B and resi 256 and name CG+ND1+CE1+NE2")),
        "obstacles": _project_visible_obstacles(
            f"knt_crystal or rd_vina_rep or rd_ad4_rep or rd_rx_rep or (({rd_res}) and not (name C+O+N))"
        ),
    }
    maybe_ray("f2_a", "f2_a_redocking_3method_3d.png", "F2A_redocking_3method")

    # =========================================================================
    # FIGURE 4 & S8 — Clean Single-Pose 3D Binding Modes (Dynamic LRG Support!)
    # =========================================================================
    lrg_res, lrg_dashes, lrg_bb = _detect_dynamic_pose_contacts(
        "rec_full_h",
        "bind_LRG_h",
        "bind_LRG",
        include_waters=False,
        max_dashes=5,
        max_residues=7,
    )

    single_pose_configs: list[dict[str, Any]] = [
        {
            "key": "f4_a",
            "code": "PRA",
            "filename": "f4_a_bind_PRA.png",
            "scene": "F4A_bind_PRA",
            "show_waters": True,
            "show_ghost_knt": False,
            "residues": [
                ("Arg79", "chain A and resi 79", "name CZ+NH1+NH2"),
                ("Tyr104", "chain A and resi 104", "name CE1+CZ+OH"),
                ("Tyr108", "chain A and resi 108", "name CE1+CZ+OH"),
                ("Phe150", "chain A and resi 150", "name CG+CE1+CZ"),
                ("Phe158", "chain A and resi 158", "name CG+CE1+CZ"),
                ("Arg253", "chain B and resi 253", "name CZ+NH1+NH2"),
                ("His256", "chain B and resi 256", "name CG+ND1+CE1"),
            ],
            "dashes": [
                ("d_tyr104", "rec and chain A and resi 104 and name OH", "bind_PRA and id 15", "hbond_gold"),
                ("d_w2106", "rec and chain W and resi 2106 and name O", "bind_PRA and id 16", "water_royal"),
                ("d_w2111", "rec and chain W and resi 2111 and name O", "bind_PRA and id 18", "water_royal"),
                ("d_arg79", "rec and chain A and resi 79 and name NH1", "bind_PRA and id 15", "ionic_violet"),
            ],
        },
        {
            "key": "f4_b",
            "code": "GLC",
            "filename": "f4_b_bind_GLC.png",
            "scene": "F4B_bind_GLC",
            "show_waters": False,
            "show_ghost_knt": True,
            "residues": [
                ("Tyr108", "chain A and resi 108", "name CE1+CZ+OH"),
                ("Ser155", "chain A and resi 155", "name CB+OG"),
                ("Phe158", "chain A and resi 158", "name CG+CE1+CZ"),
                ("Ser193", "chain A and resi 193", "name CB+OG"),
                ("Arg253", "chain B and resi 253", "name CZ+NH1+NH2"),
                ("Leu257", "chain B and resi 257", "name CG+CD1+CD2"),
                ("Gln274", "chain B and resi 274", "name CD+OE1+NE2"),
            ],
            "dashes": [
                ("d_arg253", "rec and chain B and resi 253 and name NH1", "bind_GLC and id 6", "hbond_gold"),
                ("d_ser193", "rec and chain A and resi 193 and name OG", "bind_GLC and id 6", "hbond_gold"),
                ("d_tyr108", "rec and chain A and resi 108 and name OH", "bind_GLC and id 6", "hbond_gold"),
                ("d_ser155", "rec and chain A and resi 155 and name OG", "bind_GLC and id 11", "hbond_gold"),
                ("d_gln274", "rec and chain B and resi 274 and name OE1", "bind_GLC and id 23", "hbond_gold"),
            ],
        },
        {
            "key": "f4_c",
            "code": "VTE",
            "filename": "f4_c_bind_VTE.png",
            "scene": "F4C_bind_VTE",
            "show_waters": False,
            "show_ghost_knt": True,
            "residues": [
                ("Tyr104", "chain A and resi 104", "name CE1+CZ+OH"),
                ("Tyr108", "chain A and resi 108", "name CE1+CZ+OH"),
                ("Phe158", "chain A and resi 158", "name CG+CE1+CZ"),
                ("Phe174", "chain A and resi 174", "name C+O+CG+CZ"),
                ("Leu189", "chain A and resi 189", "name CG+CD1+CD2"),
                ("Leu257", "chain B and resi 257", "name CG+CD1+CD2"),
                ("Leu281", "chain B and resi 281", "name CG+CD1+CD2"),
            ],
            "dashes": [
                ("d_phe174", "rec and chain A and resi 174 and name O", "bind_VTE and id 10", "hbond_gold"),
            ],
            "show_backbone_for": ["chain A and resi 174"],
        },
        {
            "key": "f4_d",
            "code": "LRG",
            "filename": "f4_d_bind_LRG.png",
            "scene": "F4D_bind_LRG",
            "show_waters": False,
            "show_ghost_knt": True,
            "residues": lrg_res,
            "dashes": lrg_dashes,
            "show_backbone_for": lrg_bb,
        },
        {
            "key": "fS8_a",
            "code": "SQU",
            "filename": "fS8_a_bind_SQU.png",
            "scene": "FS8A_bind_SQU",
            "show_waters": False,
            "show_ghost_knt": True,
            "residues": [
                ("Tyr104", "chain A and resi 104", "name CE1+CZ+OH"),
                ("Tyr108", "chain A and resi 108", "name CE1+CZ+OH"),
                ("Phe158", "chain A and resi 158", "name CG+CE1+CZ"),
                ("Leu189", "chain A and resi 189", "name CG+CD1+CD2"),
                ("Leu257", "chain B and resi 257", "name CG+CD1+CD2"),
                ("Leu281", "chain B and resi 281", "name CG+CD1+CD2"),
            ],
            "dashes": [],
        },
        {
            "key": "fS8_b",
            "code": "RHA",
            "filename": "fS8_b_bind_RHA.png",
            "scene": "FS8B_bind_RHA",
            "show_waters": False,
            "show_ghost_knt": True,
            "residues": [
                ("Thr100", "chain A and resi 100", "name CB+OG1"),
                ("Phe158", "chain A and resi 158", "name CG+CE1+CZ"),
                ("Val186", "chain A and resi 186", "name CB+CG1+CG2"),
                ("Leu189", "chain A and resi 189", "name CG+CD1+CD2"),
                ("Arg253", "chain B and resi 253", "name CZ+NH1+NH2"),
                ("Val277", "chain B and resi 277", "name CB+CG1+CG2"),
            ],
            "dashes": [],
        },
        {
            "key": "fS8_c",
            "code": "STI",
            "filename": "fS8_c_bind_STI.png",
            "scene": "FS8C_bind_STI",
            "show_waters": False,
            "show_ghost_knt": True,
            "residues": [
                ("Phe158", "chain A and resi 158", "name CG+CE1+CZ"),
                ("Val186", "chain A and resi 186", "name CB+CG1+CG2"),
                ("Leu189", "chain A and resi 189", "name CG+CD1+CD2"),
                ("Gln252", "chain B and resi 252", "name CD+OE1+NE2"),
                ("Arg253", "chain B and resi 253", "name CZ+NH1+NH2"),
                ("Val277", "chain B and resi 277", "name CB+CG1+CG2"),
            ],
            "dashes": [
                ("d_gln252", "rec and chain B and resi 252 and name OE1", "bind_STI and id 18", "hbond_gold"),
            ],
        },
    ]

    for cfg in single_pose_configs:
        reset_scene_visibility()
        code = cfg["code"]
        lig_obj = f"bind_{code}"
        lig_col = pose_specs[code]["lig_color"]

        cmd.show("cartoon", "protein_sel")
        cmd.color("pocket_ribbon", "protein_sel")
        cmd.set("cartoon_transparency", 0.86, "protein_sel")

        if cfg["show_ghost_knt"]:
            cmd.show("sticks", "knt_crystal")
            cmd.color("knt_ghost", "knt_crystal")
            cmd.set("stick_radius", 0.065, "knt_crystal")
            cmd.set("stick_transparency", 0.68, "knt_crystal")

        bb_list = set(cfg.get("show_backbone_for", []))
        res_vis_parts = [lig_obj]
        if cfg["show_waters"]:
            res_vis_parts.append("waters_sel")
        for _, res_sel, _ in cfg["residues"]:
            full_sel = f"rec and ({res_sel})"
            if res_sel in bb_list:
                cmd.show("sticks", full_sel)
                res_vis_parts.append(full_sel)
            else:
                sc_sel = f"({full_sel}) and not (name C+O+N)"
                cmd.show("sticks", sc_sel)
                res_vis_parts.append(sc_sel)
            color_cpk(full_sel, "res_carbon")
            cmd.set("stick_radius", 0.11, full_sel)

        if cfg["show_waters"]:
            cmd.show("spheres", "waters_sel")
            cmd.color("water_royal", "waters_sel")
            cmd.set("sphere_scale", 0.34, "waters_sel")

        cmd.show("sticks", lig_obj)
        color_cpk(lig_obj, lig_col)
        cmd.set("stick_radius", 0.20, lig_obj)

        for d_name, s1, s2, d_col in cfg["dashes"]:
            cmd.distance(f"dist_{d_name}", s1, s2)
            cmd.hide("labels", f"dist_{d_name}")
            cmd.color(d_col, f"dist_{d_name}")

        cmd.set_view(pocket_view_wide)
        cmd.zoom(f"{lig_obj} or knt_crystal", buffer=3.8)

        pts: dict[str, Any] = {
            "pose_meta": pose_specs[code],
            "residue_order": [label for label, _, _ in cfg["residues"]],
            "dash_order": [d_name for d_name, _, _, _ in cfg["dashes"]],
            "obstacles": _project_visible_obstacles(" or ".join(f"({p})" for p in res_vis_parts)),
        }
        for label, res_sel, tip_sel in cfg["residues"]:
            pts[label] = project_xyz(centroid_xyz(f"rec and ({res_sel}) and ({tip_sel})"))
        if cfg["show_waters"]:
            pts["W2106"] = project_xyz(atom_xyz("rec and chain W and resi 2106 and name O"))
            pts["W2111"] = project_xyz(atom_xyz("rec and chain W and resi 2111 and name O"))
        for d_name, s1, s2, d_col in cfg["dashes"]:
            p1, p2 = atom_xyz(s1), atom_xyz(s2)
            pts[d_name] = {
                "xy": project_xyz(midpoint_xyz(p1, p2)),
                "p1_xy": project_xyz(p1),
                "p2_xy": project_xyz(p2),
                "dist": round(float(np.linalg.norm(np.array(p1) - np.array(p2))), 2),
                "color_role": d_col,
            }
        anchors[cfg["filename"].replace(".png", "")] = pts
        maybe_ray(cfg["key"], cfg["filename"], cfg["scene"])

    # =========================================================================
    # FIGURE 5A–C — Bridging-Water Mechanisms (PRA, LRG, EPI)
    # =========================================================================
    cmd.orient("waters_sel or knt_crystal")
    cmd.turn("x", 15)
    cmd.turn("y", -28)
    cmd.zoom("waters_sel or (rec and chain A and resi 79+104)", buffer=4.8)
    water_view = cmd.get_view(0)

    # Dynamically detect stereodefined LRG contacts in the +Waters pocket
    _, lrg_wat_dashes_all, lrg_wat_bb = _detect_dynamic_pose_contacts(
        "rec_full_h",
        "w_LRG_wat_h",
        "w_LRG_wat",
        include_waters=True,
        max_dashes=4,
        max_residues=5,
    )

    water_configs = [
        ("f5_a", "PRA", "f5_a_water_PRA.png", "F5A_water_PRA"),
        ("f5_b", "LRG", "f5_b_water_LRG.png", "F5B_water_LRG"),
        ("f5_c", "EPI", "f5_c_water_EPI.png", "F5C_water_EPI"),
    ]
    for pkey, code, fname, sname in water_configs:
        reset_scene_visibility()
        cmd.show("cartoon", "protein_sel")
        cmd.color("pocket_ribbon", "protein_sel")
        cmd.set("cartoon_transparency", 0.87, "protein_sel")

        w_res = "rec and ((chain A and resi 79+100+104) or (chain B and resi 249))"
        cmd.show("sticks", f"({w_res}) and not (name C+O+N)")
        if code == "LRG":
            for bsel in lrg_wat_bb:
                cmd.show("sticks", f"rec and ({bsel})")
        color_cpk("rec and polymer.protein", "res_carbon")
        cmd.set("stick_radius", 0.11, "rec and polymer.protein")

        cmd.show("spheres", "waters_sel")
        cmd.color("water_royal", "waters_sel")
        cmd.set("sphere_scale", 0.36, "waters_sel")

        dry_obj = f"w_{code}_dry"
        wat_obj = f"w_{code}_wat"
        cmd.show("sticks", dry_obj)
        cmd.show("sticks", wat_obj)
        if code == "EPI":
            color_cpk(dry_obj, "oi_vermilion")
            color_cpk(wat_obj, "oi_sky")
            cmd.set("stick_radius", 0.17, dry_obj)
            cmd.set("stick_radius", 0.17, wat_obj)
        else:
            color_cpk(dry_obj, "knt_ghost")
            color_cpk(wat_obj, "lig_teal")
            cmd.set("stick_radius", 0.11, dry_obj)
            cmd.set("stick_transparency", 0.45, dry_obj)
            cmd.set("stick_radius", 0.19, wat_obj)

        dashes_w: list[tuple[str, str, str, str]] = []
        if code == "PRA":
            dashes_w = [
                ("d_w2106", "rec and chain W and resi 2106 and name O", f"{wat_obj} and id 16", "water_royal"),
                ("d_w2111", "rec and chain W and resi 2111 and name O", f"{wat_obj} and id 18", "water_royal"),
                ("d_tyr104", "rec and chain A and resi 104 and name OH", f"{wat_obj} and id 15", "hbond_gold"),
            ]
        elif code == "LRG":
            # Prioritize bridging-water H-bonds (d_w2106 / d_w2111) plus closest protein H-bond
            wat_only = [d for d in lrg_wat_dashes_all if d[0].startswith("d_w")]
            prot_only = [d for d in lrg_wat_dashes_all if not d[0].startswith("d_w")]
            dashes_w = (wat_only + prot_only)[:2]
            if not wat_only:
                for wid in ("2106", "2111"):
                    w_xyz = np.array(atom_xyz(f"rec and chain W and resi {wid} and name O"))
                    m_wat = cmd.get_model(f"{wat_obj} and elem N+O")
                    if m_wat.atom:
                        cl_w = min(m_wat.atom, key=lambda a: float(np.linalg.norm(np.array(a.coord) - w_xyz)))
                        d_whb = float(np.linalg.norm(np.array(cl_w.coord) - w_xyz))
                        if d_whb <= 3.50:
                            dashes_w.insert(
                                0,
                                (f"d_w{wid}", f"rec and chain W and resi {wid} and name O", f"{wat_obj} and id {cl_w.id}", "water_royal"),
                            )
                            dashes_w = dashes_w[:2]
                            break
        else:
            w2111_xyz = np.array(atom_xyz("rec and chain W and resi 2111 and name O"))
            m_epi = cmd.get_model(f"{dry_obj} and not elem H")
            closest = min(m_epi.atom, key=lambda a: float(np.linalg.norm(np.array(a.coord) - w2111_xyz)))
            dashes_w = [
                ("d_clash", "rec and chain W and resi 2111 and name O", f"{dry_obj} and id {closest.id}", "clash_red"),
            ]

        for dn, s1, s2, dcol in dashes_w:
            cmd.distance(f"dist_{dn}", s1, s2)
            cmd.hide("labels", f"dist_{dn}")
            cmd.color(dcol, f"dist_{dn}")

        cmd.set_view(water_view)
        if code == "LRG":
            cmd.zoom(f"waters_sel or {wat_obj} or (rec and chain A and resi 79+104)", buffer=3.6)

        pts_w: dict[str, Any] = {
            "water_meta": water_pair_meta[code],
            "Arg79": project_xyz(centroid_xyz("rec and chain A and resi 79 and name CZ+NH1+NH2")),
            "Thr100": project_xyz(centroid_xyz("rec and chain A and resi 100 and name CB+OG1")),
            "Tyr104": project_xyz(centroid_xyz("rec and chain A and resi 104 and name CE1+CZ+OH")),
            "Tyr249": project_xyz(centroid_xyz("rec and chain B and resi 249 and name CE1+CZ+OH")),
            "W2106": project_xyz(atom_xyz("rec and chain W and resi 2106 and name O")),
            "W2111": project_xyz(atom_xyz("rec and chain W and resi 2111 and name O")),
            "dry_c": project_xyz(centroid_xyz(dry_obj)),
            "wat_c": project_xyz(centroid_xyz(wat_obj)),
            "dash_order": [dn for dn, _, _, _ in dashes_w],
            "obstacles": _project_visible_obstacles(
                f"{dry_obj} or {wat_obj} or waters_sel or (({w_res}) and not (name C+O+N))"
            ),
        }
        for dn, s1, s2, dcol in dashes_w:
            p1, p2 = atom_xyz(s1), atom_xyz(s2)
            pts_w[dn] = {
                "xy": project_xyz(midpoint_xyz(p1, p2)),
                "p1_xy": project_xyz(p1),
                "p2_xy": project_xyz(p2),
                "dist": round(float(np.linalg.norm(np.array(p1) - np.array(p2))), 2),
                "color_role": dcol,
            }
        anchors[fname.replace(".png", "")] = pts_w
        maybe_ray(pkey, fname, sname)

    # Remove temporary full-H helper objects before saving clean `.pse` session
    cmd.delete("rec_full_h")
    for code in featured_codes:
        cmd.delete(f"bind_{code}_h")
    for code in ("PRA", "LRG", "EPI"):
        cmd.delete(f"w_{code}_dry_h")
        cmd.delete(f"w_{code}_wat_h")

    ANCHOR_JSON.write_text(json.dumps(anchors, indent=2) + "\n", encoding="utf-8")
    if only_panels is None:
        cmd.scene("F1D_knt_crystal_3d", "recall")
        cmd.save(str(PSE_PATH))
        print(f"Saved multi-scene PyMOL session to {PSE_PATH}")


if __name__ == "__main__":
    main()
