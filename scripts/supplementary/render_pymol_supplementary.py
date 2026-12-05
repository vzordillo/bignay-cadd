"""Headless Open-Source PyMOL 3.1.0 ray-tracer, screen-anchor exporter, and .pse generator for supplementary views."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from pymol import cgo, cmd


def _resolve_repo_root() -> Path:
    """Locate repository root cleanly even when PyMOL sets __file__ to pymol/__init__.py."""
    candidates = [Path.cwd()]
    if "__file__" in globals() and Path(__file__).name == "render_pymol_supplementary.py":
        candidates.insert(0, Path(__file__).resolve().parents[2])
    for arg in sys.argv:
        p = Path(arg)
        if p.name == "render_pymol_supplementary.py" and p.exists():
            candidates.insert(0, p.resolve().parents[2])
    marker = Path("inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb")
    for cand in candidates:
        for base in (cand, *cand.parents):
            if (base / marker).exists():
                return base
    raise RuntimeError(f"Could not locate bignay-cadd repository root from {candidates}")


REPO = _resolve_repo_root()
OUT_DIR = REPO / "outputs/figures/supplementary"
PANEL_DIR = OUT_DIR / "pymol_panels"
ANCHOR_JSON = OUT_DIR / "pymol_anchors.json"
PSE_PATH = OUT_DIR / "6rz4_supplementary_inspection.pse"

BOX_CENTER = (40.092, 28.287, 57.099)
BOX_HALF = 15.0  # 30 x 30 x 30 A
SEEDS = [101, 202, 303, 404, 505]
W_PNG, H_PNG, DPI_PNG = 2000, 1600, 300


def register_colors() -> None:
    """Register the Okabe-Ito and structural color palette in PyMOL."""
    cmd.set_color("oi_blue", [0.00, 0.45, 0.70])
    cmd.set_color("oi_vermilion", [0.84, 0.37, 0.00])
    cmd.set_color("oi_green", [0.00, 0.62, 0.45])
    cmd.set_color("oi_orange", [0.90, 0.62, 0.00])
    cmd.set_color("oi_purple", [0.80, 0.47, 0.65])
    cmd.set_color("oi_sky", [0.34, 0.71, 0.91])
    cmd.set_color("chain_a_steel", [0.29, 0.49, 0.70])
    cmd.set_color("chain_b_teal", [0.16, 0.60, 0.56])
    cmd.set_color("pocket_slate", [0.58, 0.64, 0.72])
    cmd.set_color("knt_charcoal", [0.16, 0.19, 0.24])
    cmd.set_color("sodium_violet", [0.55, 0.30, 0.74])
    cmd.set_color("disulfide_gold", [0.85, 0.65, 0.13])
    cmd.set_color("water_cyan", [0.02, 0.52, 0.85])
    cmd.set_color("leu103_mint", [0.10, 0.70, 0.48])
    cmd.set_color("clash_red", [0.82, 0.13, 0.16])
    cmd.set_color("clear_emerald", [0.04, 0.58, 0.36])


def apply_global_style() -> None:
    """Configure PyMOL ray-tracing, lighting, cartoon, and stick rendering settings."""
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.06)
    cmd.set("ray_shadows", 0)
    cmd.set("two_sided_lighting", 1)
    cmd.set("ray_interior_color", "gray95")
    cmd.set("ambient_occlusion_mode", 1)
    cmd.set("ambient_occlusion_scale", 13.0)
    cmd.set("ambient_occlusion_smooth", 6)
    cmd.set("ambient", 0.47)
    cmd.set("direct", 0.53)
    cmd.set("specular", 0.22)
    cmd.set("shininess", 25)
    cmd.set("max_threads", 3)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_oval_length", 1.15)
    cmd.set("cartoon_oval_width", 0.24)
    cmd.set("valence", 1)
    cmd.set("valence_size", 0.08)
    cmd.set("stick_radius", 0.16)
    cmd.set("stick_h_scale", 0.65)
    cmd.set("sphere_scale", 0.28)
    cmd.set("dash_gap", 0.24)
    cmd.set("dash_length", 0.24)
    cmd.set("dash_radius", 0.065)
    cmd.set("dash_round_ends", 1)
    cmd.set("label_font_id", 7)
    cmd.set("label_size", 22)
    cmd.set("label_color", "black")
    cmd.set("label_bg_color", "white")
    cmd.set("label_bg_transparency", 0.20)
    cmd.set("label_outline_color", "gray70")
    cmd.set("float_labels", 1)
    cmd.set("label_distance_digits", 2)


def make_box_cgo(center: tuple[float, float, float], half: float, r: float = 0.20) -> list:
    """Build a PyMOL CGO cylinder wireframe for the 30x30x30 A docking grid box.

    Args:
        center: Input `center` value.
        half: Input `half` value.
        r: Input `r` value.

    Returns:
        Computed result.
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
    col = [0.84, 0.37, 0.00]
    obj: list = []
    for i, j in edges:
        x1, y1, z1 = corners[i]
        x2, y2, z2 = corners[j]
        obj.extend([cgo.CYLINDER, x1, y1, z1, x2, y2, z2, r, *col, *col])
    return obj


def color_cpk(selection: str, carbon_color: str) -> None:
    """Apply CPK heteroatom coloring with a custom carbon color to a PyMOL selection.

    Args:
        selection: Input `selection` value.
        carbon_color: Input `carbon_color` value.
    """
    cmd.color(carbon_color, f"({selection}) and elem C")
    cmd.color("marine", f"({selection}) and elem N")
    cmd.color("firebrick", f"({selection}) and elem O")
    cmd.color("disulfide_gold", f"({selection}) and elem S")
    cmd.color("white", f"({selection}) and elem H")


def atom_xyz(selection: str) -> tuple[float, float, float]:
    """Return the 3D `(x, y, z)` coordinates of a single-atom PyMOL selection.

    Args:
        selection: Input `selection` value.

    Returns:
        Computed result.
    """
    model = cmd.get_model(selection)
    assert len(model.atom) == 1, f"Expected 1 atom for {selection!r}, got {len(model.atom)}"
    return tuple(float(c) for c in model.atom[0].coord)  # type: ignore[return-value]


def project_xyz(xyz: tuple[float, float, float]) -> list[float]:
    """Project 3D model coordinates onto 2D output image pixel coordinates.

    Args:
        xyz: Input `xyz` value.

    Returns:
        Computed result.
    """
    v = cmd.get_view(0)
    R = np.array(v[0:9]).reshape(3, 3)
    trans = np.array(v[9:12])
    orig = np.array(v[12:15])
    fov = float(cmd.get("field_of_view"))
    half_h = abs(trans[2]) * math.tan(math.radians(fov / 2.0))
    half_w = half_h * (W_PNG / H_PNG)
    p = R.T @ (np.array(xyz, dtype=float) - orig) + trans
    px = (p[0] / half_w * 0.5 + 0.5) * W_PNG
    py = (0.5 - p[1] / half_h * 0.5) * H_PNG
    return [round(float(px), 2), round(float(py), 2)]


def midpoint_xyz(p1: tuple[float, float, float], p2: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return the 3D midpoint between two Cartesian coordinate triples.

    Args:
        p1: Input `p1` value.
        p2: Input `p2` value.

    Returns:
        Computed result.
    """
    return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5, (p1[2] + p2[2]) * 0.5)


def load_pose_top1(sdf_path: Path, obj_name: str) -> None:
    """Load only the top-ranked (state 1) ligand pose from a multi-pose SDF into PyMOL.

    Args:
        sdf_path: Input `sdf_path` value.
        obj_name: Input `obj_name` value.
    """
    cmd.load(str(sdf_path), "_tmp_pose")
    cmd.create(obj_name, "_tmp_pose", 1, 1)
    cmd.delete("_tmp_pose")
    n_states = cmd.count_states(obj_name)
    assert n_states == 1, f"{obj_name} expected 1 state, got {n_states}"


def render_png_clean(filename: str) -> None:
    """Ray-trace crisp PNG without rasterized bitmap labels (vector callouts added in Matplotlib)."""
    out_path = PANEL_DIR / filename
    cmd.hide("labels", "all")
    cmd.ray(W_PNG, H_PNG)
    cmd.png(str(out_path), width=W_PNG, height=H_PNG, dpi=DPI_PNG, ray=0)
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes)")


def hide_all_objects() -> None:
    """Hide all representations and clear atom labels across PyMOL objects."""
    cmd.hide("everything", "all")
    cmd.label("all", "")


def main() -> None:
    """Execute the command-line workflow entry point."""
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    ANCHOR_JSON.parent.mkdir(parents=True, exist_ok=True)
    cmd.reinitialize()
    register_colors()
    apply_global_style()

    cmd.load(str(REPO / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb"), "rec")
    cmd.dss("rec")
    cmd.flag("ignore", "rec and not polymer", "set")

    cmd.load(str(REPO / "inputs/reference/6rz4/knt_crystal.sdf"), "knt_crystal")

    knt_n1 = atom_xyz("knt_crystal and id 1")
    knt_n2 = atom_xyz("knt_crystal and id 20")
    knt_o2 = atom_xyz("knt_crystal and id 21")
    assert math.dist(knt_n1, (42.256, 24.059, 58.202)) < 0.01, knt_n1
    assert math.dist(knt_n2, (43.174, 23.381, 57.493)) < 0.01, knt_n2
    assert math.dist(knt_o2, (40.458, 24.860, 60.199)) < 0.01, knt_o2

    for cond in ("dry_pra_deprot", "dry_pra_neutral", "waters_pra_deprot"):
        for s in SEEDS:
            sdf = REPO / f"outputs/docking/redocking_6rz4_vina/{cond}/seed-{s}/poses.sdf"
            load_pose_top1(sdf, f"{cond}_s{s}")

    cmd.create(
        "termini_ca",
        "(rec and chain A and resi 11+222 and name CA) or (rec and chain B and resi 225+300 and name CA)",
    )
    cmd.create("waters_vis", "rec and chain W and resi 2106+2111")
    cmd.alter("waters_vis and elem O", "vdw=1.35")
    cmd.alter("waters_vis and elem H", "vdw=0.80")
    cmd.alter("termini_ca", "vdw=1.80")
    cmd.rebuild("waters_vis")
    cmd.rebuild("termini_ca")

    # Invisible pseudoatom bounding box corners for reliable cmd.zoom framing
    cx, cy, cz = BOX_CENTER
    for idx, (dx, dy, dz) in enumerate(
        (dx, dy, dz) for dx in (-BOX_HALF, BOX_HALF) for dy in (-BOX_HALF, BOX_HALF) for dz in (-BOX_HALF, BOX_HALF)
    ):
        cmd.pseudoatom("box_bounds", pos=[cx + dx, cy + dy, cz + dz], name=f"B{idx}")
    cmd.hide("everything", "box_bounds")
    cmd.load_cgo(make_box_cgo(BOX_CENTER, BOX_HALF, r=0.22), "box_cgo")

    cmd.load(str(REPO / "inputs/prepared/receptor_6rz4/archive/refined_heavy_atoms_v1.pdb"), "rec_v1")
    cmd.load(str(REPO / "inputs/prepared/receptor_6rz4/archive/refined_heavy_atoms_v2.pdb"), "rec_v2")
    cmd.dss("rec_v2")

    # Measurements
    d_w2106_n2 = cmd.distance("hb_w2106_n2", "waters_vis and resi 2106 and name O", "knt_crystal and id 20")
    d_w2106_thr = cmd.distance("hb_w2106_thr", "waters_vis and resi 2106 and name O", "rec and chain A and resi 100 and name O")
    d_w2106_arg = cmd.distance("hb_w2106_arg", "waters_vis and resi 2106 and name O", "rec and chain A and resi 79 and name NH2")
    d_w2111_o2 = cmd.distance("hb_w2111_o2", "waters_vis and resi 2111 and name O", "knt_crystal and id 21")
    d_w2111_n1 = cmd.distance("hb_w2111_n1", "waters_vis and resi 2111 and name O", "knt_crystal and id 1")
    d_w2111_tyr = cmd.distance("hb_w2111_tyr", "waters_vis and resi 2111 and name O", "rec and chain B and resi 249 and name OH")
    assert abs(d_w2106_n2 - 2.79) < 0.05
    assert abs(d_w2106_thr - 2.72) < 0.05
    assert abs(d_w2106_arg - 2.82) < 0.05
    assert abs(d_w2111_o2 - 3.00) < 0.05
    assert abs(d_w2111_n1 - 3.25) < 0.05
    assert abs(d_w2111_tyr - 3.25) < 0.05

    e_v1_k265 = cmd.distance("err_v1_lys265", "rec_v1 and chain B and resi 265 and name NZ", "rec_v2 and chain B and resi 259 and name CD1")
    e_v2_k265 = cmd.distance("err_v2_lys265", "rec_v2 and chain B and resi 265 and name CG", "rec_v2 and chain B and resi 265 and name O")
    e_v1_q59 = cmd.distance("err_v1_gln59", "rec_v1 and chain A and resi 59 and name OE1", "rec_v2 and chain A and resi 56 and name CB")
    e_v2_q59 = cmd.distance("err_v2_gln59", "rec_v2 and chain A and resi 59 and name OE1", "rec_v2 and chain A and resi 54 and name O")
    e_v1_k183 = cmd.distance("err_v1_lys183", "rec_v1 and chain A and resi 183 and name NZ", "rec_v2 and chain B and resi 260 and name CB")
    e_v2_k183 = cmd.distance("err_v2_lys183", "rec_v2 and chain A and resi 183 and name NZ", "rec_v2 and chain B and resi 260 and name O")
    assert abs(e_v1_k265 - 1.097) < 0.01 and abs(e_v2_k265 - 2.938) < 0.01
    assert abs(e_v1_q59 - 1.535) < 0.01 and abs(e_v2_q59 - 2.583) < 0.01
    assert abs(e_v1_k183 - 1.536) < 0.01 and abs(e_v2_k183 - 3.212) < 0.01

    cmd.disable("hb_* err_*")
    anchors: dict[str, dict] = {}

    # ==================================================================
    # PANEL 2A: Upright 6RZ4 7-TM Architecture + 30x30x30 A Box
    # ==================================================================
    hide_all_objects()
    cmd.set("cartoon_transparency", 0.0, "rec")
    cmd.set("transparency", 0.87, "rec")
    cmd.show("cartoon", "rec and polymer")
    cmd.show("surface", "rec and polymer")
    cmd.color("chain_a_steel", "rec and chain A")
    cmd.color("chain_b_teal", "rec and chain B")
    cmd.set("surface_color", "gray90", "rec")

    ds_sel = "rec and ((chain A and resi 14+96+173) or (chain B and resi 267)) and not elem H"
    cmd.show("sticks", ds_sel)
    cmd.color("disulfide_gold", ds_sel)
    cmd.set("stick_radius", 0.22, "rec")

    na_sel = "rec and ((chain A and resi 69 and (not elem H or name HD2)) or (chain B and resi 291 and not elem H))"
    cmd.show("sticks", na_sel)
    color_cpk(na_sel, "sodium_violet")

    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.24, "knt_crystal")

    cmd.show("spheres", "termini_ca")
    cmd.color("oi_sky", "termini_ca")
    cmd.enable("box_cgo")
    cmd.show("cgo", "box_cgo")

    # Stand TM helical bundle vertically with orthosteric KNT pocket at TOP (smaller screen Y)
    cmd.orient("rec")
    cmd.turn("z", -90)
    cmd.turn("y", 22)
    cmd.turn("x", 10)
    cmd.zoom("rec or box_bounds", buffer=5.5)
    if project_xyz(knt_n1)[1] > project_xyz(atom_xyz("rec and chain A and resi 69 and name CA"))[1]:
        cmd.turn("z", 180)
        cmd.zoom("rec or box_bounds", buffer=5.5)
    cmd.clip("slab", 220)

    anchors["panel_2a"] = {
        "A:SER11 (N)": project_xyz(atom_xyz("termini_ca and chain A and resi 11")),
        "A:LYS222 (C)": project_xyz(atom_xyz("termini_ca and chain A and resi 222")),
        "B:LEU225 (N)": project_xyz(atom_xyz("termini_ca and chain B and resi 225")),
        "B:GLY300 (C)": project_xyz(atom_xyz("termini_ca and chain B and resi 300")),
        "Na+ site\nA:ASH69 / B:ASP291": project_xyz(atom_xyz("rec and chain A and resi 69 and name CG")),
        "Disulfide\nA:CYS96–173": project_xyz(atom_xyz("rec and chain A and resi 96 and name SG")),
        "Disulfide\nA:CYS14–B:267": project_xyz(atom_xyz("rec and chain A and resi 14 and name SG")),
        "KNT + 30×30×30 Å\nVina box": project_xyz((BOX_CENTER[0] - BOX_HALF, BOX_CENTER[1] + BOX_HALF, BOX_CENTER[2])),
    }
    render_png_clean("panel_2a_6rz4_overview.png")

    cmd.label("termini_ca and chain A and resi 11", "'A:SER11 (N)'")
    cmd.label("termini_ca and chain A and resi 222", "'A:LYS222 (C)'")
    cmd.label("termini_ca and chain B and resi 225", "'B:LEU225 (N)'")
    cmd.label("termini_ca and chain B and resi 300", "'B:GLY300 (C)'")
    cmd.label("rec and chain A and resi 69 and name CG", "'A:ASH69 / B:ASP291 (Na+)'")
    cmd.show("labels", "all")
    cmd.scene("F1_overview", "store", "6RZ4 7-TM Construct + 30x30x30 A Historical Box")

    # ==================================================================
    # PANEL 2B: Orthosteric Pocket + 5-Seed dry_pra_deprot
    # ==================================================================
    hide_all_objects()
    cmd.disable("box_cgo")
    cmd.show("cartoon", "rec and polymer")
    cmd.set("cartoon_transparency", 0.72, "rec")
    cmd.color("pocket_slate", "rec and polymer")

    pocket_main = (
        "rec and ((chain A and resi 79+100+104+108+158+174+175+190) or "
        "(chain B and resi 249+253+256)) and (sidechain or name CA) and not elem H"
    )
    thr100_bb = "rec and chain A and resi 100 and name N+CA+C+O"
    cmd.show("sticks", pocket_main)
    cmd.show("sticks", thr100_bb)
    color_cpk(f"({pocket_main}) or ({thr100_bb})", "pocket_slate")
    cmd.set("stick_radius", 0.13, "rec")

    leu103_sel = "rec and chain A and resi 103 and (sidechain or name CA) and not elem H"
    cmd.show("sticks", leu103_sel)
    color_cpk(leu103_sel, "leu103_mint")

    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.21, "knt_crystal")

    for s in SEEDS:
        obj = f"dry_pra_deprot_s{s}"
        cmd.show("sticks", f"{obj} and not elem H")
        cmd.color("oi_blue", f"{obj} and not elem H")
        cmd.set("stick_radius", 0.10, obj)
        cmd.set("stick_transparency", 0.18, obj)

    cmd.orient("knt_crystal")
    cmd.turn("x", -16)
    cmd.turn("y", 16)
    cmd.zoom("knt_crystal", buffer=5.2)
    cmd.clip("slab", 24)

    anchors["panel_2b"] = {
        "A:ARG79": project_xyz(atom_xyz("rec and chain A and resi 79 and name NH2")),
        "A:THR100": project_xyz(atom_xyz("rec and chain A and resi 100 and name OG1")),
        "A:LEU103*": project_xyz(atom_xyz("rec and chain A and resi 103 and name CD1")),
        "A:TYR104": project_xyz(atom_xyz("rec and chain A and resi 104 and name OH")),
        "A:TYR108": project_xyz(atom_xyz("rec and chain A and resi 108 and name OH")),
        "A:PHE158": project_xyz(atom_xyz("rec and chain A and resi 158 and name CZ")),
        "A:PHE174": project_xyz(atom_xyz("rec and chain A and resi 174 and name CZ")),
        "A:GLU175": project_xyz(atom_xyz("rec and chain A and resi 175 and name OE1")),
        "B:TYR249": project_xyz(atom_xyz("rec and chain B and resi 249 and name OH")),
        "B:ARG253": project_xyz(atom_xyz("rec and chain B and resi 253 and name NH2")),
        "B:HIS256": project_xyz(atom_xyz("rec and chain B and resi 256 and name NE2")),
    }
    render_png_clean("panel_2b_dry_pocket_overlay.png")

    cmd.label("rec and chain A and resi 79 and name NH2", "'A:ARG79'")
    cmd.label("rec and chain A and resi 100 and name OG1", "'A:THR100'")
    cmd.label("rec and chain A and resi 103 and name CD1", "'A:LEU103*'")
    cmd.label("rec and chain A and resi 104 and name OH", "'A:TYR104'")
    cmd.label("rec and chain A and resi 108 and name OH", "'A:TYR108'")
    cmd.label("rec and chain A and resi 158 and name CZ", "'A:PHE158'")
    cmd.label("rec and chain A and resi 174 and name CZ", "'A:PHE174'")
    cmd.label("rec and chain B and resi 249 and name OH", "'B:TYR249'")
    cmd.label("rec and chain B and resi 253 and name NH2", "'B:ARG253'")
    cmd.show("labels", "all")
    cmd.scene("F2_dry_pocket", "store", "Orthosteric Pocket + Dry PRA(-1) 5-Seed Overlay")

    # ==================================================================
    # PANEL 2C: Bridging Waters W:2106 & W:2111 + waters_pra_deprot
    # ==================================================================
    hide_all_objects()
    cmd.show("cartoon", "rec and polymer")
    cmd.set("cartoon_transparency", 0.80, "rec")
    cmd.color("pocket_slate", "rec and polymer")

    polar_res = (
        "(rec and ((chain A and resi 79+100+104) or (chain B and resi 249+253)) "
        "and (sidechain or name CA) and not elem H) or "
        "(rec and chain A and resi 100 and name N+CA+C+O)"
    )
    cmd.show("sticks", polar_res)
    color_cpk(polar_res, "pocket_slate")
    cmd.set("stick_radius", 0.14, "rec")

    cmd.show("sticks", "knt_crystal")
    color_cpk("knt_crystal", "knt_charcoal")
    cmd.set("stick_radius", 0.21, "knt_crystal")

    for s in SEEDS:
        obj = f"waters_pra_deprot_s{s}"
        cmd.show("sticks", f"{obj} and not elem H")
        cmd.color("oi_green", f"{obj} and not elem H")
        cmd.set("stick_radius", 0.10, obj)
        cmd.set("stick_transparency", 0.18, obj)

    cmd.show("spheres", "waters_vis")
    cmd.show("sticks", "waters_vis")
    cmd.color("water_cyan", "waters_vis and elem O")
    cmd.color("white", "waters_vis and elem H")
    cmd.set("stick_radius", 0.08, "waters_vis")
    cmd.set("sphere_scale", 0.26, "waters_vis")

    cmd.enable("hb_*")
    cmd.show("dashes", "hb_*")
    cmd.color("water_cyan", "hb_*")

    focus_2c = (
        "(knt_crystal and id 1+2+3+4+5+6+7+8+18+19+20+21+22+23+24) or waters_vis or "
        "(rec and chain B and resi 249 and name CG+CZ+OH) or "
        "(rec and chain A and resi 79 and name CZ+NH1+NH2) or "
        "(rec and chain A and resi 100 and name CA+C+O)"
    )
    cmd.orient(focus_2c)
    cmd.turn("x", -15)
    cmd.turn("y", 14)
    cmd.zoom(focus_2c, buffer=2.4)
    cmd.clip("slab", 24)

    w2106_o = atom_xyz("waters_vis and resi 2106 and name O")
    w2111_o = atom_xyz("waters_vis and resi 2111 and name O")
    thr100_o = atom_xyz("rec and chain A and resi 100 and name O")
    arg79_nh2 = atom_xyz("rec and chain A and resi 79 and name NH2")
    tyr249_oh = atom_xyz("rec and chain B and resi 249 and name OH")

    anchors["panel_2c"] = {
        "HOH W:2106": project_xyz(w2106_o),
        "HOH W:2111": project_xyz(w2111_o),
        "A:ARG79": project_xyz(atom_xyz("rec and chain A and resi 79 and name CZ")),
        "A:THR100.O": project_xyz(thr100_o),
        "A:TYR104": project_xyz(atom_xyz("rec and chain A and resi 104 and name OH")),
        "B:TYR249": project_xyz(atom_xyz("rec and chain B and resi 249 and name CG")),
        "B:ARG253": project_xyz(atom_xyz("rec and chain B and resi 253 and name CZ")),
        "d_w2106_n2": [f"{d_w2106_n2:.2f} Å", project_xyz(midpoint_xyz(w2106_o, knt_n2))],
        "d_w2106_thr": [f"{d_w2106_thr:.2f} Å", project_xyz(midpoint_xyz(w2106_o, thr100_o))],
        "d_w2106_arg": [f"{d_w2106_arg:.2f} Å", project_xyz(midpoint_xyz(w2106_o, arg79_nh2))],
        "d_w2111_o2": [f"{d_w2111_o2:.2f} Å", project_xyz(midpoint_xyz(w2111_o, knt_o2))],
        "d_w2111_n1": [f"{d_w2111_n1:.2f} Å", project_xyz(midpoint_xyz(w2111_o, knt_n1))],
        "d_w2111_tyr": [f"{d_w2111_tyr:.2f} Å", project_xyz(midpoint_xyz(w2111_o, tyr249_oh))],
    }
    render_png_clean("panel_2c_water_bridge_network.png")

    cmd.label("waters_vis and resi 2106 and name O", "'HOH W:2106'")
    cmd.label("waters_vis and resi 2111 and name O", "'HOH W:2111'")
    cmd.label("rec and chain A and resi 79 and name CZ", "'A:ARG79'")
    cmd.label("rec and chain A and resi 100 and name O", "'A:THR100.O'")
    cmd.label("rec and chain B and resi 249 and name OH", "'B:TYR249'")
    cmd.label("rec and chain B and resi 253 and name NH2", "'B:ARG253'")
    cmd.show("labels", "all")
    cmd.scene("F3_waters", "store", "Bridging Waters W:2106 & W:2111 Polar Network")

    # ==================================================================
    # SCENE 4: Allosteric Na+ Site (for interactive .pse inspection)
    # ==================================================================
    hide_all_objects()
    cmd.disable("hb_*")
    cmd.show("cartoon", "rec and polymer")
    cmd.set("cartoon_transparency", 0.58, "rec")
    cmd.color("chain_a_steel", "rec and chain A")
    cmd.color("chain_b_teal", "rec and chain B")
    na_focus = "rec and ((chain A and resi 69 and (not elem H or name HD2)) or (chain B and resi 291 and not elem H))"
    cmd.show("sticks", na_focus)
    color_cpk(na_focus, "sodium_violet")
    cmd.set("stick_radius", 0.19, "rec")
    cmd.label("rec and chain A and resi 69 and name HD2", "'A:ASP69 (ASH HD2)'")
    cmd.label("rec and chain B and resi 291 and name CG", "'B:ASP291 (-)'")
    cmd.show("labels", "all")
    cmd.orient(na_focus)
    cmd.zoom(na_focus, buffer=4.5)
    cmd.clip("slab", 18)
    cmd.scene("F4_sodium_site", "store", "Allosteric Na+ Site (Protonated A:ASH69 / B:ASP291)")

    # ==================================================================
    # PANELS 6A, 6B, 6C: v1* -> v2 Collision Erratum 3D Comparison
    # ==================================================================
    def render_erratum_panel(
        key_name: str,
        target_sel: str,
        v1_atoms_sel: str,
        neighbor_sel: str,
        v1_dash: str,
        v2_dash: str,
        v1_pair: tuple[str, str, float],
        v2_pair: tuple[str, str, float],
        labels: list[tuple[str, str]],
        extra_context_knt: bool,
        scene_name: str,
        scene_desc: str,
        out_png: str,
        rot_x: float,
        rot_y: float,
    ) -> None:
        hide_all_objects()
        cmd.disable("hb_* err_*")
        cmd.set("label_distance_digits", 3)

        cmd.show("cartoon", "rec_v2 and polymer")
        cmd.set("cartoon_transparency", 0.72, "rec_v2")
        cmd.color("gray85", "rec_v2 and polymer")

        v1_show = f"rec_v1 and ({target_sel}) and ({v1_atoms_sel}) and not elem H"
        v2_show = f"rec_v2 and ({target_sel}) and not elem H"
        nb_show = f"rec_v2 and ({neighbor_sel}) and not elem H"

        cmd.show("sticks", nb_show)
        color_cpk(nb_show, "pocket_slate")
        cmd.set("stick_radius", 0.17, "rec_v2")

        cmd.show("sticks", v1_show)
        color_cpk(v1_show, "oi_vermilion")
        cmd.set("stick_radius", 0.16, "rec_v1")
        cmd.set("stick_transparency", 0.10, "rec_v1")

        cmd.show("sticks", v2_show)
        color_cpk(v2_show, "oi_green")
        cmd.set("stick_radius", 0.20, "rec_v2")

        if extra_context_knt:
            cmd.show("sticks", "knt_crystal")
            color_cpk("knt_crystal", "knt_charcoal")
            cmd.set("stick_radius", 0.16, "knt_crystal")
            cmd.set("stick_transparency", 0.22, "knt_crystal")

        cmd.enable(v1_dash)
        cmd.enable(v2_dash)
        cmd.show("dashes", v1_dash)
        cmd.show("dashes", v2_dash)
        cmd.color("clash_red", v1_dash)
        cmd.color("clear_emerald", v2_dash)

        focus_sel = f"({v1_show}) or ({v2_show}) or ({nb_show})"
        cmd.orient(focus_sel)
        cmd.turn("x", rot_x)
        cmd.turn("y", rot_y)
        cmd.zoom(focus_sel, buffer=3.3)
        cmd.clip("slab", 22)

        panel_anchors = {txt: project_xyz(atom_xyz(sel_lbl)) for sel_lbl, txt in labels}
        p1_a, p1_b, d1 = v1_pair
        p2_a, p2_b, d2 = v2_pair
        panel_anchors["v1_dash"] = [f"{d1:.3f} Å clash", project_xyz(midpoint_xyz(atom_xyz(p1_a), atom_xyz(p1_b)))]
        panel_anchors["v2_dash"] = [f"{d2:.3f} Å clear", project_xyz(midpoint_xyz(atom_xyz(p2_a), atom_xyz(p2_b)))]
        if extra_context_knt:
            panel_anchors["Crystal KNT (6.29 Å)"] = project_xyz(atom_xyz("knt_crystal and id 27"))
        anchors[key_name] = panel_anchors

        render_png_clean(out_png)

        for sel_lbl, txt in labels:
            cmd.label(sel_lbl, f"'{txt}'")
        cmd.show("labels", "all")
        cmd.scene(scene_name, "store", scene_desc)
        cmd.set("stick_transparency", 0.0, "knt_crystal")

    render_erratum_panel(
        key_name="panel_6a",
        target_sel="chain B and resi 265",
        v1_atoms_sel="name CB+CG+CD+CE+NZ",
        neighbor_sel="chain B and resi 259",
        v1_dash="err_v1_lys265",
        v2_dash="err_v2_lys265",
        v1_pair=("rec_v1 and chain B and resi 265 and name NZ", "rec_v2 and chain B and resi 259 and name CD1", e_v1_k265),
        v2_pair=("rec_v2 and chain B and resi 265 and name CG", "rec_v2 and chain B and resi 265 and name O", e_v2_k265),
        labels=[
            ("rec_v1 and chain B and resi 265 and name NZ", "B:LYS265 (v1* NZ)"),
            ("rec_v2 and chain B and resi 265 and name NZ", "B:LYS265 (v2 NZ)"),
            ("rec_v2 and chain B and resi 259 and name CZ", "B:PHE259 ring"),
            ("rec_v2 and chain B and resi 265 and name O", "B:LYS265.O"),
        ],
        extra_context_knt=False,
        scene_name="F5_erratum_lys265",
        scene_desc="Erratum B:LYS265 vs B:PHE259 (v1* 1.097 -> v2 2.938 A)",
        out_png="panel_6a_erratum_lys265.png",
        rot_x=-15,
        rot_y=25,
    )

    render_erratum_panel(
        key_name="panel_6b",
        target_sel="chain A and resi 59",
        v1_atoms_sel="name CB+CG+CD+OE1+NE2",
        neighbor_sel="chain A and resi 54+56",
        v1_dash="err_v1_gln59",
        v2_dash="err_v2_gln59",
        v1_pair=("rec_v1 and chain A and resi 59 and name OE1", "rec_v2 and chain A and resi 56 and name CB", e_v1_q59),
        v2_pair=("rec_v2 and chain A and resi 59 and name OE1", "rec_v2 and chain A and resi 54 and name O", e_v2_q59),
        labels=[
            ("rec_v1 and chain A and resi 59 and name OE1", "A:GLN59 (v1* OE1)"),
            ("rec_v2 and chain A and resi 59 and name NE2", "A:GLN59 (v2)"),
            ("rec_v2 and chain A and resi 56 and name OG", "A:SER56"),
            ("rec_v2 and chain A and resi 54 and name O", "A:LYS54.O"),
        ],
        extra_context_knt=False,
        scene_name="F6_erratum_gln59",
        scene_desc="Erratum A:GLN59 vs A:SER56/LYS54 (v1* 1.535 -> v2 2.583 A)",
        out_png="panel_6b_erratum_gln59.png",
        rot_x=15,
        rot_y=-16,
    )

    render_erratum_panel(
        key_name="panel_6c",
        target_sel="chain A and resi 183",
        v1_atoms_sel="name CD+CE+NZ",
        neighbor_sel="chain B and resi 260",
        v1_dash="err_v1_lys183",
        v2_dash="err_v2_lys183",
        v1_pair=("rec_v1 and chain A and resi 183 and name NZ", "rec_v2 and chain B and resi 260 and name CB", e_v1_k183),
        v2_pair=("rec_v2 and chain A and resi 183 and name NZ", "rec_v2 and chain B and resi 260 and name O", e_v2_k183),
        labels=[
            ("rec_v1 and chain A and resi 183 and name NZ", "A:LYS183 (v1* NZ)"),
            ("rec_v2 and chain A and resi 183 and name NZ", "A:LYS183 (v2 NZ)"),
            ("rec_v2 and chain B and resi 260 and name CD1", "B:LEU260"),
            ("rec_v2 and chain B and resi 260 and name O", "B:LEU260.O"),
        ],
        extra_context_knt=True,
        scene_name="F7_erratum_lys183",
        scene_desc="Erratum A:LYS183 vs B:LEU260 (v1* 1.536 -> v2 3.212 A)",
        out_png="panel_6c_erratum_lys183.png",
        rot_x=-18,
        rot_y=22,
    )

    ANCHOR_JSON.write_text(json.dumps(anchors, indent=2) + "\n")
    print(f"Wrote anchor projections to {ANCHOR_JSON}")

    cmd.scene("F2_dry_pocket", "recall")
    cmd.save(str(PSE_PATH))
    print(f"Saved PyMOL session {PSE_PATH} with scenes:", cmd.get_scene_list())


if __name__ in ("__main__", "pymol", "pymol.parsing"):
    main()
