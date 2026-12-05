"""Generate publication-grade 2D protein-ligand interaction diagrams mapped from exact 3D poses."""
from __future__ import annotations

import io
import math
import re
from typing import Any

from matplotlib.axes import Axes
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from bignay_cadd.interactions import detect_interactions, extract_ligand_features

_RES_AA_RE = re.compile(r"^(?:[A-Z]:)?([A-Z]{3})(\d+)$")

_CATIONIC_AA = {"ARG", "LYS", "HIS"}
_ANIONIC_AA = {"ASP", "GLU"}
_POLAR_AA = {"TYR", "SER", "THR", "GLN", "ASN", "CYS"}
_WATER_AA = {"HOH", "WAT"}


def format_residue_name(raw_label: str) -> str:
    """Convert raw PDB residue tags like `A:TYR104` or `W:HOH2111` to clean paper notation.

    Args:
        raw_label: Raw canonical residue label (`A:ARG79`, `B:ARG253`, `W:HOH2106`).

    Returns:
        Clean publication label (`Arg79`, `Arg253`, `W2106`).
    """
    m = _RES_AA_RE.match(raw_label.strip())
    if not m:
        return raw_label
    aa, num = m.group(1), m.group(2)
    if aa in _WATER_AA:
        return f"W{num}"
    return f"{aa.capitalize()}{num}"


def _residue_style(raw_label: str) -> tuple[str, str, str]:
    """Return `(facecolor, edgecolor, textcolor)` for a residue pill badge."""
    m = _RES_AA_RE.match(raw_label.strip())
    aa = m.group(1) if m else ""
    if aa in _WATER_AA:
        return ("#E0F2FE", "#0284C7", "#075985")
    if aa in _CATIONIC_AA:
        return ("#DBEAFE", "#1D4ED8", "#1E3A8A")
    if aa in _ANIONIC_AA:
        return ("#FEE2E2", "#DC2626", "#991B1B")
    if aa in _POLAR_AA:
        return ("#CCFBF1", "#0F766E", "#134E4A")
    return ("#FEF3C7", "#B45309", "#78350F")


def _point_to_segment_vec(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return `(distance, outward_unit_vec, closest_point)` from segment `a -> b` to point `pt`."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-6:
        diff = pt - a
        d = float(np.linalg.norm(diff))
        return d, (diff / max(d, 1.0)), a.copy()
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.12, 0.88))
    proj = a + t * ab
    diff = pt - proj
    d = float(np.linalg.norm(diff))
    if d < 1e-4:
        perp = np.array([-ab[1], ab[0]], dtype=float)
        n_perp = float(np.linalg.norm(perp))
        return 0.0, (perp / max(n_perp, 1.0)), proj
    return d, diff / d, proj


def _segments_cross(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray) -> bool:
    """Return True if open segments `(a1, b1)` and `(a2, b2)` strictly intersect."""
    def _ccw(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    if float(np.linalg.norm(a1 - a2)) < 6.0:
        return False
    d1 = _ccw(a1, b1, a2)
    d2 = _ccw(a1, b1, b2)
    d3 = _ccw(a2, b2, a1)
    d4 = _ccw(a2, b2, b1)
    return (d1 * d2 < -1e-3) and (d3 * d4 < -1e-3)


def _extract_mapped_2d_events(
    receptor_features: dict[str, Any],
    mol_3d: Chem.Mol,
    *,
    max_hydrophobic: int = 6,
) -> tuple[Chem.Mol, dict[int, int], list[dict[str, Any]]]:
    """Build heavy-atom 2D molecule and map exact 3D interactions to 2D atom indices.

    Args:
        receptor_features: Precomputed features from `extract_receptor_features`.
        mol_3d: 3D RDKit ligand molecule with explicit hydrogens.
        max_hydrophobic: Maximum number of non-polar hydrophobic badges to add.

    Returns:
        Tuple `(mol_2d, old_to_new_idx, mapped_events)`.
    """
    work_3d = Chem.Mol(mol_3d)
    conf_3d = work_3d.GetConformer(0)
    coords_3d = np.asarray(conf_3d.GetPositions(), dtype=float)
    lig_feat = extract_ligand_features(work_3d)
    det = detect_interactions(receptor_features, work_3d, ligand_features=lig_feat)

    for atom in work_3d.GetAtoms():
        atom.SetIntProp("_orig_idx", atom.GetIdx())
    mol_2d = Chem.RemoveHs(work_3d)
    old_to_new: dict[int, int] = {}
    for atom in mol_2d.GetAtoms():
        if atom.HasProp("_orig_idx"):
            old_to_new[atom.GetIntProp("_orig_idx")] = atom.GetIdx()
    rdDepictor.Compute2DCoords(mol_2d)
    try:
        rdDepictor.StraightenDepiction(mol_2d)
    except (AttributeError, RuntimeError):
        pass

    rec_xyz_by_res: dict[str, list[np.ndarray]] = {}
    rec_hydro_xyz_by_res: dict[str, list[np.ndarray]] = {}
    for h_lbl, h_pt in zip(
        receptor_features.get("hydrophobe_labels", []),
        receptor_features.get("hydrophobe_coords", []),
    ):
        arr_h = np.asarray(h_pt, dtype=float)
        rec_xyz_by_res.setdefault(h_lbl, []).append(arr_h)
        rec_hydro_xyz_by_res.setdefault(h_lbl, []).append(arr_h)
    for bucket in ("donors", "acceptors"):
        for item in receptor_features.get(bucket, []):
            rl = item["res_label"]
            pt = item.get("heavy_xyz", item.get("xyz"))
            if pt is not None:
                rec_xyz_by_res.setdefault(rl, []).append(np.asarray(pt, dtype=float))
    for item in receptor_features.get("aromatic_rings", []):
        rec_xyz_by_res.setdefault(item["res_label"], []).append(np.asarray(item["centroid"], dtype=float))
    for item in receptor_features.get("cations", []):
        rec_xyz_by_res.setdefault(item["res_label"], []).append(np.asarray(item["centroid"], dtype=float))

    heavy_old_indices = sorted(old_to_new.keys())
    heavy_3d_coords = coords_3d[heavy_old_indices]
    nonpolar_elements = {"C", "S", "F", "Cl", "Br", "I"}
    nonpolar_old_indices = [
        i for i in heavy_old_indices if work_3d.GetAtomWithIdx(i).GetSymbol() in nonpolar_elements
    ]
    if not nonpolar_old_indices:
        nonpolar_old_indices = heavy_old_indices
    nonpolar_3d_coords = coords_3d[nonpolar_old_indices]

    def _nearest_2d_atom(res_label: str) -> int:
        pts = rec_xyz_by_res.get(res_label)
        if not pts:
            return 0
        rec_arr = np.asarray(pts, dtype=float)
        dmat = np.linalg.norm(heavy_3d_coords[:, None, :] - rec_arr[None, :, :], axis=2)
        best_pos = int(np.argmin(dmat.min(axis=1)))
        return old_to_new[heavy_old_indices[best_pos]]

    def _nearest_hydrophobic_2d_atom(res_label: str) -> int:
        pts = rec_hydro_xyz_by_res.get(res_label) or rec_xyz_by_res.get(res_label)
        if not pts:
            return 0
        rec_arr = np.asarray(pts, dtype=float)
        dmat = np.linalg.norm(nonpolar_3d_coords[:, None, :] - rec_arr[None, :, :], axis=2)
        best_pos = int(np.argmin(dmat.min(axis=1)))
        return old_to_new[nonpolar_old_indices[best_pos]]

    ring_2d_sets: list[tuple[np.ndarray, list[int]]] = []
    for ring in work_3d.GetRingInfo().AtomRings():
        if len(ring) >= 5 and all(work_3d.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            c3 = coords_3d[list(ring)].mean(axis=0)
            idxs_2d = [old_to_new[i] for i in ring if i in old_to_new]
            if idxs_2d:
                ring_2d_sets.append((c3, idxs_2d))

    def _nearest_ring_2d(res_label: str) -> list[int]:
        pts = rec_xyz_by_res.get(res_label)
        if not ring_2d_sets or not pts:
            return [_nearest_2d_atom(res_label)]
        rec_c = np.asarray(pts, dtype=float).mean(axis=0)
        best_ring = min(ring_2d_sets, key=lambda pair: float(np.linalg.norm(pair[0] - rec_c)))
        return best_ring[1]

    polar_events: list[dict[str, Any]] = []
    hydro_events: list[dict[str, Any]] = []
    atom_idx_re = re.compile(r"lig:[A-Za-z]+(\d+)")

    for ev in det["events"]:
        itype = ev["interaction_type"]
        res = ev["residue"]
        dist = float(ev["distance_angstrom"])
        detail = ev["detail"]
        if itype in ("hbond", "ionic", "pi_stacking", "cation_pi", "halogen_bond"):
            if itype == "hbond":
                m_idx = atom_idx_re.search(detail)
                if m_idx and int(m_idx.group(1)) in old_to_new:
                    anchor_atoms = [old_to_new[int(m_idx.group(1))]]
                else:
                    anchor_atoms = [_nearest_2d_atom(res)]
            elif itype in ("pi_stacking", "cation_pi"):
                anchor_atoms = _nearest_ring_2d(res)
            elif itype == "ionic":
                if lig_feat["anions"]:
                    rec_c = np.asarray(rec_xyz_by_res.get(res, [[0.0, 0.0, 0.0]]), dtype=float).mean(axis=0)
                    an = min(lig_feat["anions"], key=lambda a: float(np.linalg.norm(a["centroid"] - rec_c)))
                    an_coords = np.asarray(an.get("coords", []), dtype=float)
                    matched_2d: list[int] = []
                    if an_coords.size > 0:
                        an_pts = an_coords.reshape(-1, 3)
                        d_an = np.linalg.norm(coords_3d[:, None, :] - an_pts[None, :, :], axis=2).min(axis=1)
                        matched_2d = [old_to_new[idx3] for idx3 in np.where(d_an < 1e-4)[0] if idx3 in old_to_new]
                    if matched_2d:
                        anchor_atoms = matched_2d
                    elif "atom_indices" in an:
                        anchor_atoms = [old_to_new[i] for i in an["atom_indices"] if i in old_to_new] or [_nearest_2d_atom(res)]
                    else:
                        anchor_atoms = [_nearest_2d_atom(res)]
                else:
                    anchor_atoms = [_nearest_2d_atom(res)]
            else:
                anchor_atoms = [_nearest_2d_atom(res)]

            polar_events.append(
                {
                    "residue": res,
                    "label": format_residue_name(res),
                    "type": itype,
                    "dist": dist,
                    "anchor_atoms": anchor_atoms,
                    "is_ring": itype in ("pi_stacking", "cation_pi"),
                }
            )
        elif itype == "hydrophobic":
            hydro_events.append(
                {
                    "residue": res,
                    "label": format_residue_name(res),
                    "type": "hydrophobic",
                    "dist": dist,
                    "anchor_atoms": [_nearest_hydrophobic_2d_atom(res)],
                    "is_ring": False,
                }
            )

    type_priority = {"hbond": 0, "ionic": 1, "cation_pi": 2, "pi_stacking": 3, "halogen_bond": 4}
    polar_events.sort(key=lambda e: (type_priority.get(e["type"], 9), e["dist"]))
    dedup_polar: list[dict[str, Any]] = []
    seen_res: set[str] = set()
    for ev in polar_events:
        if ev["residue"] in seen_res:
            continue
        seen_res.add(ev["residue"])
        dedup_polar.append(ev)

    hydro_events.sort(key=lambda e: e["dist"])
    chosen_hydro: list[dict[str, Any]] = []
    for ev in hydro_events:
        if ev["residue"] in seen_res:
            continue
        seen_res.add(ev["residue"])
        chosen_hydro.append(ev)
        if len(chosen_hydro) >= max_hydrophobic:
            break

    return mol_2d, old_to_new, dedup_polar + chosen_hydro


def draw_2d_interaction_diagram(
    ax: Axes,
    receptor_features: dict[str, Any],
    mol_3d: Chem.Mol,
    *,
    max_hydrophobic: int = 6,
    canvas_w: int = 1200,
    canvas_h: int = 900,
) -> list[dict[str, Any]]:
    """Render a clean LigPlot/PoseView-style 2D protein-ligand interaction diagram onto a Matplotlib Axes.

    Uses font-metric dynamic bounding boxes and an exact post-draw `get_window_extent`
    separation pass so residue pills and distance badges never touch box borders or overlap.

    Args:
        ax: Target Matplotlib Axes object.
        receptor_features: Precomputed receptor interaction features.
        mol_3d: 3D RDKit ligand molecule in the bound receptor frame.
        max_hydrophobic: Maximum number of closest hydrophobic wall residues to annotate.
        canvas_w: Pixel width of the internal RDKit drawing canvas.
        canvas_h: Pixel height of the internal RDKit drawing canvas.

    Returns:
        List of plotted interaction metadata dicts.
    """
    mol_2d, _, events = _extract_mapped_2d_events(
        receptor_features, mol_3d, max_hydrophobic=max_hydrophobic
    )

    n_polar_ionic = sum(1 for ev in events if ev["type"] in ("hbond", "ionic"))
    pad_frac = 0.295 if n_polar_ionic >= 4 else 0.275
    pad_x = int(canvas_w * pad_frac)
    pad_y = int(canvas_h * pad_frac)
    inner_w = canvas_w - 2 * pad_x
    inner_h = canvas_h - 2 * pad_y

    drawer = rdMolDraw2D.MolDraw2DCairo(inner_w, inner_h)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.9
    opts.minFontSize = 17
    opts.maxFontSize = 24
    opts.padding = 0.08
    opts.clearBackground = True
    drawer.DrawMolecule(mol_2d)
    drawer.FinishDrawing()

    mol_img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    full_img = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 255))
    full_img.paste(mol_img, (pad_x, pad_y), mol_img)

    atom_xy: dict[int, np.ndarray] = {}
    for idx in range(mol_2d.GetNumAtoms()):
        pt = drawer.GetDrawCoords(idx)
        atom_xy[idx] = np.array([pt.x + pad_x, pt.y + pad_y], dtype=float)

    all_pts = np.asarray(list(atom_xy.values()), dtype=float)
    cx, cy = float(all_pts[:, 0].mean()), float(all_pts[:, 1].mean())
    x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    rx_hull = max((x_max - x_min) * 0.5, 105.0)
    ry_hull = max((y_max - y_min) * 0.5, 85.0)

    ax.imshow(full_img)
    ax.set_xlim(0, canvas_w)
    ax.set_ylim(canvas_h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(0.95)

    if not events:
        return []

    raw_anchors = [np.mean([atom_xy[i] for i in ev["anchor_atoms"]], axis=0) for ev in events]
    raw_angles = [
        math.atan2(anc[1] - cy, anc[0] - cx) + 1e-3 * idx_ev
        if float(np.linalg.norm(anc - np.array([cx, cy]))) > 5.0
        else -math.pi + (2.0 * math.pi * idx_ev) / max(len(events), 1)
        for idx_ev, anc in enumerate(raw_anchors)
    ]
    order_ang = sorted(range(len(events)), key=lambda i: raw_angles[i])
    spread_angles = list(raw_angles)
    min_sep_rad = max(0.48, (2.0 * math.pi) / max(len(events) + 1, 9))
    for _ in range(36):
        order_ang = sorted(range(len(events)), key=lambda i: spread_angles[i])
        for k in range(len(order_ang)):
            i_cur = order_ang[k]
            i_nxt = order_ang[(k + 1) % len(order_ang)]
            diff = spread_angles[i_nxt] - spread_angles[i_cur]
            if k == len(order_ang) - 1:
                diff += 2.0 * math.pi
            if diff < min_sep_rad:
                push = 0.5 * (min_sep_rad - diff)
                spread_angles[i_cur] -= push
                spread_angles[i_nxt] += push

    badge_positions: list[np.ndarray] = []
    anchor_coords = raw_anchors
    rad_x = rx_hull + 212.0
    rad_y = ry_hull + 176.0
    init_mx, init_my = 108.0, 56.0
    for idx_e in range(len(events)):
        ang = spread_angles[idx_e]
        bx = float(np.clip(cx + rad_x * math.cos(ang), init_mx, canvas_w - init_mx))
        by = float(np.clip(cy + rad_y * math.sin(ang), init_my, canvas_h - init_my))
        badge_positions.append(np.array([bx, by], dtype=float))

    # Coarse pre-layout + 2-opt connector untangling prior to exact font-metric measurement
    pre_dx, pre_dy = 215.0, 92.0
    atom_clearance = 136.0
    for step_idx in range(180):
        for i in range(len(badge_positions)):
            for j in range(i + 1, len(badge_positions)):
                dx = badge_positions[i][0] - badge_positions[j][0]
                dy = badge_positions[i][1] - badge_positions[j][1]
                ov_x = pre_dx - abs(dx)
                ov_y = pre_dy - abs(dy)
                if ov_x > 0.0 and ov_y > 0.0:
                    if ov_x < ov_y:
                        sgn = 1.0 if dx >= 0.0 else -1.0
                        badge_positions[i][0] += sgn * (ov_x * 0.54 + 1.0)
                        badge_positions[j][0] -= sgn * (ov_x * 0.54 + 1.0)
                    else:
                        sgn = 1.0 if dy >= 0.0 else -1.0
                        badge_positions[i][1] += sgn * (ov_y * 0.54 + 1.0)
                        badge_positions[j][1] -= sgn * (ov_y * 0.54 + 1.0)
            bp = badge_positions[i]
            diffs = bp[None, :] - all_pts
            dists = np.linalg.norm(diffs, axis=1)
            close = np.where(dists < atom_clearance)[0]
            for idx_a in close:
                d_val = max(float(dists[idx_a]), 1.0)
                bp += (diffs[idx_a] / d_val) * (atom_clearance - d_val) * 0.35
            if step_idx < 140:
                for k_seg in range(len(badge_positions)):
                    if k_seg == i:
                        continue
                    seg_d, seg_u, _ = _point_to_segment_vec(bp, anchor_coords[k_seg], badge_positions[k_seg])
                    if seg_d < 64.0:
                        bp += seg_u * (64.0 - seg_d) * 0.26
            bp[0] = float(np.clip(bp[0], init_mx, canvas_w - init_mx))
            bp[1] = float(np.clip(bp[1], init_my, canvas_h - init_my))

    for _ in range(8):
        swapped = False
        for i in range(len(badge_positions)):
            for j in range(i + 1, len(badge_positions)):
                if _segments_cross(anchor_coords[i], badge_positions[i], anchor_coords[j], badge_positions[j]):
                    badge_positions[i], badge_positions[j] = badge_positions[j].copy(), badge_positions[i].copy()
                    swapped = True
        if not swapped:
            break

    # Create connector lines and font-metric residue Text badges
    line_artists: list[Any] = []
    badge_texts: list[Any] = []
    for ev, anc, bp in zip(events, anchor_coords, badge_positions):
        itype = ev["type"]
        if itype == "hbond":
            l_col, l_ls, l_lw = "#059669", "--", 1.95
            if ev["label"].startswith("W"):
                l_col = "#0284C7"
        elif itype == "ionic":
            l_col, l_ls, l_lw = "#7C3AED", "--", 2.05
        elif itype in ("pi_stacking", "cation_pi"):
            l_col, l_ls, l_lw = "#D97706", "-.", 1.70
        else:
            l_col, l_ls, l_lw = "#B45309", ":", 1.35

        alpha_line = 0.94 if itype != "hydrophobic" else 0.56
        (ln_obj,) = ax.plot([anc[0], bp[0]], [anc[1], bp[1]], color=l_col, ls=l_ls, lw=l_lw, alpha=alpha_line, zorder=3)
        line_artists.append(ln_obj)

        if ev["is_ring"]:
            ax.scatter([anc[0]], [anc[1]], s=42, facecolor="white", edgecolor=l_col, lw=1.6, zorder=4)

        fc, ec, tc = _residue_style(ev["residue"])
        txt_b = ax.text(
            bp[0],
            bp[1],
            ev["label"],
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=tc,
            bbox=dict(
                boxstyle="round,pad=0.45,rounding_size=0.45",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.5,
            ),
            zorder=7,
        )
        badge_texts.append(txt_b)

    # Stagger parametric `t` along polar/ionic connectors sorted by connector angle
    polar_indices = [
        idx_e for idx_e, ev in enumerate(events) if ev["type"] in ("hbond", "ionic")
    ]
    polar_angles = {
        idx_e: math.atan2(
            badge_positions[idx_e][1] - anchor_coords[idx_e][1],
            badge_positions[idx_e][0] - anchor_coords[idx_e][0],
        )
        for idx_e in polar_indices
    }
    sorted_polar = sorted(polar_indices, key=lambda idx_e: polar_angles[idx_e])
    t_cycle = (0.34, 0.58, 0.45, 0.68)
    t_by_idx: dict[int, float] = {}
    cluster_step = 0
    for k_p, idx_e in enumerate(sorted_polar):
        if k_p > 0:
            prev_idx = sorted_polar[k_p - 1]
            ang_gap = abs(polar_angles[idx_e] - polar_angles[prev_idx])
            ang_gap = min(ang_gap, 2.0 * math.pi - ang_gap)
            if ang_gap < 0.92:
                cluster_step += 1
            else:
                cluster_step = 0
        t_by_idx[idx_e] = t_cycle[cluster_step % len(t_cycle)]

    dist_records: list[dict[str, Any]] = []
    for idx_e in polar_indices:
        ev = events[idx_e]
        anc = anchor_coords[idx_e]
        bp = badge_positions[idx_e]
        itype = ev["type"]
        l_col = "#059669" if itype == "hbond" else "#7C3AED"
        if itype == "hbond" and ev["label"].startswith("W"):
            l_col = "#0284C7"
        vec_l = bp - anc
        seg_len = float(np.linalg.norm(vec_l))
        u_l = vec_l / max(seg_len, 1.0)
        p_edge = bp - u_l * 78.0
        t_val = t_by_idx[idx_e]
        d_pos = anc * (1.0 - t_val) + p_edge * t_val
        txt_d = ax.text(
            d_pos[0],
            d_pos[1],
            f"{ev['dist']:.1f} Å",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=l_col,
            bbox=dict(
                boxstyle="round,pad=0.36,rounding_size=0.28",
                facecolor="white",
                edgecolor=l_col,
                linewidth=0.85,
                alpha=0.97,
            ),
            zorder=8,
        )
        dist_records.append(
            {
                "event_idx": idx_e,
                "pos": d_pos.copy(),
                "text_artist": txt_d,
                "color": l_col,
            }
        )

    # Exact post-draw `get_window_extent(renderer)` separation pass at true render DPI (zero spring pullback!)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_data = ax.transData.inverted()
    p0_d = inv_data.transform((0.0, 0.0))
    p1_d = inv_data.transform((1.0, 1.0))
    dx_per_px = abs(float(p1_d[0] - p0_d[0]))
    dy_per_px = abs(float(p1_d[1] - p0_d[1]))
    pt_to_px = float(fig.dpi) / 72.0

    def _measure_data_wh(txt_artist: Any) -> tuple[float, float]:
        patch = txt_artist.get_bbox_patch()
        if patch is not None:
            ext = patch.get_window_extent(renderer)
            stroke_pad_px = 0.65 * float(patch.get_linewidth()) * pt_to_px
            db = inv_data.transform_bbox(ext)
            w_d = abs(float(db.x1 - db.x0)) + 2.0 * stroke_pad_px * dx_per_px
            h_d = abs(float(db.y1 - db.y0)) + 2.0 * stroke_pad_px * dy_per_px
            return w_d, h_d
        ext = txt_artist.get_window_extent(renderer)
        db = inv_data.transform_bbox(ext)
        return abs(float(db.x1 - db.x0)), abs(float(db.y1 - db.y0))

    boxes: list[dict[str, Any]] = []
    for idx_b, txt_b in enumerate(badge_texts):
        bw, bh = _measure_data_wh(txt_b)
        boxes.append(
            {
                "kind": "badge",
                "idx": idx_b,
                "pos": badge_positions[idx_b],
                "hw": 0.5 * bw,
                "hh": 0.5 * bh,
                "artist": txt_b,
            }
        )
    for idx_d, drec in enumerate(dist_records):
        dw, dh = _measure_data_wh(drec["text_artist"])
        boxes.append(
            {
                "kind": "dist",
                "idx": idx_d,
                "pos": drec["pos"],
                "hw": 0.5 * dw,
                "hh": 0.5 * dh,
                "artist": drec["text_artist"],
            }
        )

    border_pad = 22.0
    gap_x = max(38.0, 23.0 * dx_per_px)
    gap_y = max(36.0, 22.0 * dy_per_px)
    for step_post in range(340):
        moved_any = False
        # 1. Strict pairwise AABB separation across ALL badge and distance outer borders
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                bi = boxes[i]
                bj = boxes[j]
                dx = float(bi["pos"][0] - bj["pos"][0])
                dy = float(bi["pos"][1] - bj["pos"][1])
                req_x = bi["hw"] + bj["hw"] + gap_x
                req_y = bi["hh"] + bj["hh"] + gap_y
                ov_x = req_x - abs(dx)
                ov_y = req_y - abs(dy)
                if ov_x > 0.0 and ov_y > 0.0:
                    moved_any = True
                    # Let distance callouts yield slightly more than perimeter residue pills
                    if bi["kind"] == "badge" and bj["kind"] == "dist":
                        wi, wj = 0.32, 0.68
                    elif bi["kind"] == "dist" and bj["kind"] == "badge":
                        wi, wj = 0.68, 0.32
                    else:
                        wi, wj = 0.50, 0.50
                    if ov_x < ov_y:
                        sgn = 1.0 if (dx > 0.0 or (dx == 0.0 and i < j)) else -1.0
                        bi["pos"][0] += sgn * (ov_x * wi + 0.9)
                        bj["pos"][0] -= sgn * (ov_x * wj + 0.9)
                    else:
                        sgn = 1.0 if (dy > 0.0 or (dy == 0.0 and i < j)) else -1.0
                        bi["pos"][1] += sgn * (ov_y * wi + 0.9)
                        bj["pos"][1] -= sgn * (ov_y * wj + 0.9)

        # 2. Keep residue and distance badges clear of ligand heavy atoms (first 200 steps; final 140 steps lock pure separation)
        if step_post < 200:
            for b in boxes:
                pad_ax = b["hw"] + (34.0 if b["kind"] == "badge" else 20.0)
                pad_ay = b["hh"] + (30.0 if b["kind"] == "badge" else 18.0)
                diffs = b["pos"][None, :] - all_pts
                mask = (np.abs(diffs[:, 0]) < pad_ax) & (np.abs(diffs[:, 1]) < pad_ay)
                if np.any(mask):
                    moved_any = True
                    v_out = b["pos"] - all_pts[mask].mean(axis=0)
                    n_v = float(np.linalg.norm(v_out))
                    if n_v < 1.0:
                        v_out = b["pos"] - np.array([cx, cy])
                        n_v = max(float(np.linalg.norm(v_out)), 1.0)
                    step_mag = 10.0 if b["kind"] == "badge" else 8.0
                    b["pos"] += (v_out / n_v) * step_mag

        # 3. Strict viewport boundary enforcement using exact measured outer half-widths/heights
        for b in boxes:
            x_lo = border_pad + b["hw"]
            x_hi = canvas_w - border_pad - b["hw"]
            y_lo = border_pad + b["hh"]
            y_hi = canvas_h - border_pad - b["hh"]
            b["pos"][0] = float(np.clip(b["pos"][0], x_lo, max(x_lo, x_hi)))
            b["pos"][1] = float(np.clip(b["pos"][1], y_lo, max(y_lo, y_hi)))

        if not moved_any and step_post >= 200:
            break

    # Commit final settled coordinates to connector lines, residue badges, and distance callouts
    for idx_b, (ln_obj, txt_b) in enumerate(zip(line_artists, badge_texts)):
        anc = anchor_coords[idx_b]
        bp = badge_positions[idx_b]
        ln_obj.set_data([anc[0], bp[0]], [anc[1], bp[1]])
        txt_b.set_position((float(bp[0]), float(bp[1])))

    for drec in dist_records:
        idx_e = drec["event_idx"]
        anc = anchor_coords[idx_e]
        bp = badge_positions[idx_e]
        dp = drec["pos"]
        drec["text_artist"].set_position((float(dp[0]), float(dp[1])))
        seg_d, _, closest_pt = _point_to_segment_vec(dp, anc, bp)
        if seg_d > 34.0:
            ax.plot(
                [closest_pt[0], dp[0]],
                [closest_pt[1], dp[1]],
                color=drec["color"],
                ls=":",
                lw=0.85,
                alpha=0.75,
                zorder=5,
            )

    return events
