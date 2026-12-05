"""Generate publication-quality main figures (Figures 1-6) and supplementary figures (S7-S8)."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.interaction_diagram_2d import draw_2d_interaction_diagram, format_residue_name
from bignay_cadd.interactions import build_crystal_knt_variants, detect_interactions, extract_receptor_features
from bignay_cadd.validation import compute_receptor_frame_rmsd

FIG_DIR = ROOT / "outputs" / "figures"
PDF_DIR = FIG_DIR / "pdf"
SUPP_DIR = FIG_DIR / "supplementary"
SUPP_PDF_DIR = SUPP_DIR / "pdf"
PANEL_DIR = FIG_DIR / "pymol_panels"
ANCHOR_JSON = FIG_DIR / "pymol_main_anchors.json"
MATCHED_SEEDS: tuple[int, ...] = (101, 202, 303)

OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#7C3AED",
    "sky": "#38BDF8",
    "teal_blue": "#0284C7",
    "charcoal": "#1E293B",
    "slate": "#64748B",
    "light_gray": "#E2E8F0",
    "crimson": "#DC2626",
}

HALO = [patheffects.withStroke(linewidth=3.4, foreground="white", alpha=0.96)]
HALO_SOFT = [patheffects.withStroke(linewidth=2.6, foreground="white", alpha=0.92)]


def configure_style() -> None:
    """Configure crisp JCIM / J. Med. Chem. Matplotlib typography and axes defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "legend.borderpad": 0.52,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: str, *, supplementary: bool = False) -> tuple[Path, Path]:
    """Save figure as 300 DPI PNG and vector PDF.

    Args:
        fig: Matplotlib Figure object.
        stem: Output filename stem without extension.
        supplementary: If True, write into `outputs/figures/supplementary/`.

    Returns:
        Tuple `(png_path, pdf_path)`.
    """
    out_dir = SUPP_DIR if supplementary else FIG_DIR
    pdf_dir = SUPP_PDF_DIR if supplementary else PDF_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    pdf_p = pdf_dir / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    return png_p, pdf_p


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.06, y: float = 1.05) -> None:
    """Draw a bold journal-style panel letter (`A`, `B`, ...)."""
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        va="top",
        ha="left",
    )


def _show_pymol_panel(ax: plt.Axes, panel_name: str, *, border: bool = True) -> np.ndarray:
    """Display a ray-traced PyMOL PNG (`2000x1500`) on clean image axes."""
    img_path = PANEL_DIR / f"{panel_name}.png"
    if not img_path.is_file():
        raise FileNotFoundError(
            f"Missing PyMOL panel {img_path}. Run `/opt/homebrew/bin/pymol -cqr "
            "scripts/analysis/render_pymol_main_figures.py` first."
        )
    arr = np.asarray(Image.open(img_path).convert("RGBA"))
    ax.imshow(arr)
    ax.set_xlim(0, arr.shape[1])
    ax.set_ylim(arr.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(border)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(0.85)
    return arr


def _halo_label(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    color: str = "#0F172A",
    fontsize: float = 8.4,
    ha: str = "center",
    va: str = "center",
    weight: str = "bold",
    style: str = "normal",
) -> None:
    """Place a crisp borderless white-haloed label directly beside a 3D structural feature."""
    ax.text(
        xy[0] + dx,
        xy[1] + dy,
        text,
        color=color,
        fontsize=fontsize,
        fontweight=weight,
        fontstyle=style,
        ha=ha,
        va=va,
        path_effects=HALO,
        zorder=8,
    )


def _subtle_pointer(
    ax: plt.Axes,
    text: str,
    target_xy: tuple[float, float],
    text_xy: tuple[float, float],
    *,
    color: str = "#0F172A",
    line_color: str = "#64748B",
    fontsize: float = 8.3,
    ha: str = "left",
    va: str = "center",
) -> None:
    """Draw a borderless haloed label with a delicate thin hairline pointer for buried features."""
    ax.annotate(
        text,
        xy=target_xy,
        xytext=text_xy,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        path_effects=HALO,
        arrowprops=dict(arrowstyle="-", color=line_color, lw=0.95, shrinkA=4, shrinkB=4),
        zorder=8,
    )


def _place_3d_panel_annotations(
    ax: plt.Axes,
    pts: dict[str, Any],
    res_specs: list[tuple[str, float, float, str]],
    dist_specs: list[tuple[str, float, float, str]],
    *,
    res_fontsize: float = 8.6,
    dist_fontsize: float = 8.0,
    x_bounds: tuple[float, float] = (105.0, 1895.0),
    y_bounds: tuple[float, float] = (80.0, 1420.0),
) -> None:
    """Place 3D residue and distance labels with automatic stick-obstacle and AABB collision avoidance."""
    obs_raw = pts.get("obstacles", [])
    obs = np.asarray(obs_raw, dtype=float) if obs_raw else np.zeros((0, 2), dtype=float)
    if obs.shape[0] > 0:
        center = obs.mean(axis=0)
    else:
        center = np.array([1000.0, 750.0], dtype=float)

    items: list[dict[str, Any]] = []
    for r_name, dx, dy, col in res_specs:
        if r_name not in pts:
            continue
        anc = np.asarray(pts[r_name], dtype=float)
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            v_out = anc - center
            n_out = float(np.linalg.norm(v_out))
            u_out = v_out / n_out if n_out > 5.0 else np.array([0.0, -1.0])
            init_pos = anc + u_out * 135.0
        else:
            init_pos = anc + np.array([dx, dy], dtype=float)
        w_box = max(142.0, 25.0 * len(r_name) + 32.0)
        items.append(
            {
                "kind": "res",
                "text": r_name,
                "anchor": anc,
                "home": init_pos.copy(),
                "pos": init_pos.copy(),
                "color": col,
                "w": w_box,
                "h": 58.0,
                "fs": res_fontsize,
            }
        )

    for d_key, dx, dy, col in dist_specs:
        if d_key not in pts:
            continue
        raw_d = pts[d_key]
        if isinstance(raw_d, dict):
            anc = np.asarray(raw_d["xy"], dtype=float)
            d_val = float(raw_d["dist"])
            lbl_txt = f"{d_val:.1f} Å clash" if d_key == "d_clash" else f"{d_val:.1f} Å"
        else:
            anc = np.asarray(raw_d, dtype=float)
            lbl_txt = d_key
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            v_out = anc - center
            n_out = float(np.linalg.norm(v_out))
            u_out = v_out / n_out if n_out > 5.0 else np.array([1.0, -0.5])
            init_pos = anc + u_out * 92.0
        else:
            init_pos = anc + np.array([dx, dy], dtype=float)
        w_box = max(124.0, 22.0 * len(lbl_txt) + 28.0)
        items.append(
            {
                "kind": "dist",
                "text": lbl_txt,
                "anchor": anc,
                "home": init_pos.copy(),
                "pos": init_pos.copy(),
                "color": col,
                "w": w_box,
                "h": 48.0,
                "fs": dist_fontsize,
            }
        )

    if not items:
        return

    for step in range(220):
        # 1. Pairwise AABB repulsion between all text labels
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                dx_ij = items[i]["pos"][0] - items[j]["pos"][0]
                dy_ij = items[i]["pos"][1] - items[j]["pos"][1]
                req_x = 0.5 * (items[i]["w"] + items[j]["w"]) + 24.0
                req_y = 0.5 * (items[i]["h"] + items[j]["h"]) + 18.0
                ov_x = req_x - abs(dx_ij)
                ov_y = req_y - abs(dy_ij)
                if ov_x > 0.0 and ov_y > 0.0:
                    if ov_x < ov_y:
                        sgn = 1.0 if dx_ij >= 0.0 else -1.0
                        items[i]["pos"][0] += sgn * (ov_x * 0.54 + 1.0)
                        items[j]["pos"][0] -= sgn * (ov_x * 0.54 + 1.0)
                    else:
                        sgn = 1.0 if dy_ij >= 0.0 else -1.0
                        items[i]["pos"][1] += sgn * (ov_y * 0.54 + 1.0)
                        items[j]["pos"][1] -= sgn * (ov_y * 0.54 + 1.0)

        # 2. Repulsion from rendered molecular sticks and water spheres
        if obs.shape[0] > 0 and step < 205:
            for it in items:
                pad_ox = 0.5 * it["w"] + (32.0 if it["kind"] == "res" else 22.0)
                pad_oy = 0.5 * it["h"] + (28.0 if it["kind"] == "res" else 18.0)
                diffs = it["pos"][None, :] - obs
                hit_mask = (np.abs(diffs[:, 0]) < pad_ox) & (np.abs(diffs[:, 1]) < pad_oy)
                if np.any(hit_mask):
                    close_pts = obs[hit_mask]
                    mean_obs = close_pts.mean(axis=0)
                    push_v = it["pos"] - mean_obs
                    n_p = float(np.linalg.norm(push_v))
                    if n_p < 2.0:
                        push_v = it["pos"] - center
                        n_p = max(float(np.linalg.norm(push_v)), 1.0)
                    u_p = push_v / n_p
                    strength = 20.0 if it["kind"] == "res" else 14.5
                    it["pos"] += u_p * strength

        # 3. Gentle spring tether toward preferred side + viewport clipping
        for it in items:
            tether = 0.042 if it["kind"] == "res" else 0.060
            it["pos"] = it["pos"] * (1.0 - tether) + it["home"] * tether
            max_r = 490.0 if it["kind"] == "res" else 360.0
            rel = it["pos"] - it["anchor"]
            d_rel = float(np.linalg.norm(rel))
            if d_rel > max_r:
                it["pos"] = it["anchor"] + (rel / d_rel) * max_r
            it["pos"][0] = float(np.clip(it["pos"][0], x_bounds[0], x_bounds[1]))
            it["pos"][1] = float(np.clip(it["pos"][1], y_bounds[0], y_bounds[1]))

    for it in items:
        px, py = float(it["pos"][0]), float(it["pos"][1])
        if it["kind"] == "res":
            it["artist"] = ax.text(
                px,
                py,
                it["text"],
                ha="center",
                va="center",
                fontsize=it["fs"],
                fontweight="bold",
                color=it["color"],
                path_effects=HALO,
                zorder=8,
            )
        else:
            it["artist"] = ax.text(
                px,
                py,
                it["text"],
                ha="center",
                va="center",
                fontsize=it["fs"],
                fontweight="bold",
                color=it["color"],
                bbox=dict(
                    boxstyle="round,pad=0.36,rounding_size=0.28",
                    facecolor="white",
                    edgecolor=it["color"],
                    linewidth=0.80,
                    alpha=0.96,
                ),
                zorder=9,
            )

    # Exact post-draw `get_window_extent(renderer)` separation pass (zero spring pullback on final steps)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_data = ax.transData.inverted()
    p0_d = inv_data.transform((0.0, 0.0))
    p1_d = inv_data.transform((1.0, 1.0))
    dx_per_px = abs(float(p1_d[0] - p0_d[0]))
    dy_per_px = abs(float(p1_d[1] - p0_d[1]))
    pt_to_px = float(fig.dpi) / 72.0

    for it in items:
        txt_obj = it["artist"]
        patch = txt_obj.get_bbox_patch()
        if patch is not None:
            ext = patch.get_window_extent(renderer)
            stroke_px = 0.65 * float(patch.get_linewidth()) * pt_to_px
            db = inv_data.transform_bbox(ext)
            it["hw"] = 0.5 * abs(float(db.x1 - db.x0)) + stroke_px * dx_per_px
            it["hh"] = 0.5 * abs(float(db.y1 - db.y0)) + stroke_px * dy_per_px
        else:
            ext = txt_obj.get_window_extent(renderer)
            db = inv_data.transform_bbox(ext)
            it["hw"] = 0.5 * abs(float(db.x1 - db.x0)) + 2.6 * pt_to_px * dx_per_px
            it["hh"] = 0.5 * abs(float(db.y1 - db.y0)) + 2.6 * pt_to_px * dy_per_px

    leg_box: tuple[float, float, float, float] | None = None
    leg_obj = ax.get_legend()
    if leg_obj is not None:
        ldb = inv_data.transform_bbox(leg_obj.get_window_extent(renderer))
        leg_box = (
            min(float(ldb.x0), float(ldb.x1)),
            min(float(ldb.y0), float(ldb.y1)),
            max(float(ldb.x0), float(ldb.x1)),
            max(float(ldb.y0), float(ldb.y1)),
        )

    xlim_ax = ax.get_xlim()
    ylim_ax = ax.get_ylim()
    panel_w = max(float(xlim_ax[0]), float(xlim_ax[1]))
    panel_h = max(float(ylim_ax[0]), float(ylim_ax[1]))
    edge_pad_x = max(28.0, 9.5 * pt_to_px * dx_per_px)
    edge_pad_y = max(28.0, 9.5 * pt_to_px * dy_per_px)
    gap_x = max(32.0, 5.5 * pt_to_px * dx_per_px)
    gap_y = max(28.0, 5.0 * pt_to_px * dy_per_px)

    min_top_edge = max(edge_pad_y, y_bounds[0] - 52.0) if y_bounds[0] > 120.0 else edge_pad_y
    max_bot_edge = min(panel_h - edge_pad_y, y_bounds[1] + 52.0) if y_bounds[1] < panel_h - 120.0 else panel_h - edge_pad_y

    for step_post in range(260):
        moved = False
        # 1. Pure pairwise AABB repulsion using exact rendered text/pill extents
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                bi = items[i]
                bj = items[j]
                dx_ij = float(bi["pos"][0] - bj["pos"][0])
                dy_ij = float(bi["pos"][1] - bj["pos"][1])
                req_x = bi["hw"] + bj["hw"] + gap_x
                req_y = bi["hh"] + bj["hh"] + gap_y
                ov_x = req_x - abs(dx_ij)
                ov_y = req_y - abs(dy_ij)
                if ov_x > 0.0 and ov_y > 0.0:
                    moved = True
                    if ov_x < ov_y:
                        sgn = 1.0 if (dx_ij > 0.0 or (dx_ij == 0.0 and i < j)) else -1.0
                        bi["pos"][0] += sgn * (ov_x * 0.52 + 0.8)
                        bj["pos"][0] -= sgn * (ov_x * 0.52 + 0.8)
                    else:
                        sgn = 1.0 if (dy_ij > 0.0 or (dy_ij == 0.0 and i < j)) else -1.0
                        bi["pos"][1] += sgn * (ov_y * 0.52 + 0.8)
                        bj["pos"][1] -= sgn * (ov_y * 0.52 + 0.8)

    # Panel3D obstacle clearance boost
        # 2. Keep clear of rendered molecular sticks/spheres during first 170 steps (zero pullback/jitter in final 90 steps)
        if obs.shape[0] > 0 and step_post < 170:
            for it in items:
                pad_ox = it["hw"] + (34.0 if it["kind"] == "res" else 28.0)
                pad_oy = it["hh"] + (28.0 if it["kind"] == "res" else 22.0)
                diffs = it["pos"][None, :] - obs
                hit_mask = (np.abs(diffs[:, 0]) < pad_ox) & (np.abs(diffs[:, 1]) < pad_oy)
                if np.any(hit_mask):
                    moved = True
                    mean_obs = obs[hit_mask].mean(axis=0)
                    push_v = it["pos"] - mean_obs
                    n_p = float(np.linalg.norm(push_v))
                    if n_p < 2.0:
                        push_v = it["pos"] - center
                        n_p = max(float(np.linalg.norm(push_v)), 1.0)
                    it["pos"] += (push_v / n_p) * (14.0 if it["kind"] == "res" else 11.0)

        # 3. Keep clear of in-panel legend box if present
        if leg_box is not None:
            lx0, ly0, lx1, ly1 = leg_box
            l_cx, l_cy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
            l_hw, l_hh = 0.5 * (lx1 - lx0), 0.5 * (ly1 - ly0)
            for it in items:
                dx_l = float(it["pos"][0] - l_cx)
                dy_l = float(it["pos"][1] - l_cy)
                ov_lx = (it["hw"] + l_hw + gap_x) - abs(dx_l)
                ov_ly = (it["hh"] + l_hh + gap_y) - abs(dy_l)
                if ov_lx > 0.0 and ov_ly > 0.0:
                    moved = True
                    if ov_lx < ov_ly:
                        it["pos"][0] += (1.0 if dx_l >= 0.0 else -1.0) * (ov_lx + 1.5)
                    else:
                        it["pos"][1] += (1.0 if dy_l >= 0.0 else -1.0) * (ov_ly + 1.5)

        # 4. Strict panel border containment using exact half-extents
        for it in items:
            x_lo = edge_pad_x + it["hw"]
            x_hi = panel_w - edge_pad_x - it["hw"]
            y_lo = min_top_edge + it["hh"]
            y_hi = max_bot_edge - it["hh"]
            it["pos"][0] = float(np.clip(it["pos"][0], x_lo, max(x_lo, x_hi)))
            it["pos"][1] = float(np.clip(it["pos"][1], y_lo, max(y_lo, y_hi)))

        if not moved and step_post >= 170:
            break

    # Commit settled positions and draw clean leader lines behind labels/pills
    for it in items:
        px, py = float(it["pos"][0]), float(it["pos"][1])
        ax_x, ax_y = float(it["anchor"][0]), float(it["anchor"][1])
        it["artist"].set_position((px, py))
        vx, vy = ax_x - px, ax_y - py
        dist_anc = math.hypot(vx, vy)
        if it["kind"] == "res":
            if dist_anc > 95.0:
                tx = (it["hw"] + 8.0) / max(abs(vx), 1e-6)
                ty = (it["hh"] + 6.0) / max(abs(vy), 1e-6)
                t_exit = min(tx, ty)
                if t_exit < 0.86:
                    sx, sy = px + vx * t_exit, py + vy * t_exit
                    ex, ey = px + vx * 0.94, py + vy * 0.94
                    ax.plot([sx, ex], [sy, ey], color=it["color"], lw=0.85, alpha=0.70, zorder=6)
        else:
            if dist_anc > max(it["hw"], it["hh"]) + 24.0:
                ax.plot([ax_x, px], [ax_y, py], color=it["color"], lw=0.78, ls=":", alpha=0.74, zorder=6)


def _load_master() -> tuple[list[dict[str, str]], dict[str, Any], dict[str, dict[str, str]]]:
    """Load canonical master CSV rows, JSON summary, and plant occurrence audit rows."""
    with (ROOT / "records/bignay_87_results.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((ROOT / "records/bignay_87_results.json").read_text(encoding="utf-8"))
    with (ROOT / "records/curation/plant_occurrence_audit.csv").open("r", encoding="utf-8", newline="") as handle:
        plant_audit = {r["code"]: r for r in csv.DictReader(handle)}
    return rows, summary, plant_audit


def _db_retrieval_tag(row: dict[str, str], plant_audit: dict[str, dict[str, str]]) -> str:
    """Return objective NP database retrieval label (`Plant-DB`, `Conn.-only`, `No DB hit`, `Reference`)."""
    code = row["code"]
    doc = row.get("documented_in_plants", "")
    if code == "PRA" or doc == "Reference":
        return "Reference"
    if doc == "No":
        return "No DB hit"

    pa = plant_audit.get(code, {})
    scope = row.get("plant_hit_match_scope", pa.get("plant_hit_match_scope", "")).strip().lower()
    if scope == "connectivity_isomer_only":
        return "Conn.-only"
    if scope == "exact_cid":
        return "Plant-DB"

    exact_plant = row.get("exact_cid_plant_np_hit", pa.get("exact_cid_plant_np_hit", "")).strip().lower()
    if exact_plant == "false":
        # Stereodefined (+)-LRG (CID 11972395) has exact Viridiplantae hits in cache
        if code == "LRG":
            return "Plant-DB"
        return "Conn.-only"
    if exact_plant == "true":
        return "Plant-DB"

    if code in {"GLC", "DDA"}:
        return "Conn.-only"
    return "Plant-DB"


def _db_style(tag: str) -> tuple[str, str]:
    """Return `(color, marker)` for an objective DB retrieval tag."""
    if tag == "Reference":
        return (OI["orange"], "*")
    if tag == "Plant-DB":
        return (OI["green"], "o")
    if tag == "Conn.-only":
        return (OI["teal_blue"], "D")
    return (OI["vermilion"], "s")


def _load_anchors() -> dict[str, Any]:
    """Load projected 2D pixel anchors exported by `render_pymol_main_figures.py`."""
    if not ANCHOR_JSON.is_file():
        raise FileNotFoundError(f"Missing {ANCHOR_JSON}. Run render_pymol_main_figures.py first.")
    return json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))


def _load_top1_mol(sdf_path: Path, state_idx: int = 0) -> Chem.Mol:
    """Read a specific 0-based conformer from an SDF with explicit hydrogens retained."""
    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True) if m is not None]
    if state_idx >= len(mols):
        raise IndexError(f"Requested pose index {state_idx} out of {len(mols)} in {sdf_path}")
    return mols[state_idx]


def _load_rxdock_redock_top_score_mol(seed_dir: Path) -> Chem.Mol:
    """Load the minimum total-SCORE pose from a RxDock redocking seed directory."""
    meta = json.loads((seed_dir / "metadata.json").read_text(encoding="utf-8"))
    best = min(meta["scores"], key=lambda r: float(r["score_total"]))
    return _load_top1_mol(seed_dir / "poses.sdf", state_idx=int(best["mode"]) - 1)


def _compute_3seed_substructure_rmsds() -> dict[str, dict[str, dict[str, Any]]]:
    """Compute 3-seed (101, 202, 303) median and per-seed substructure RMSDs across pranlukast's 4 regions."""
    knt_sdf = ROOT / "inputs/reference/6rz4/knt_crystal.sdf"
    ref_mol = Chem.RemoveHs(build_crystal_knt_variants(knt_sdf)["KNT_physiological_deprot"])
    ref_coords = np.asarray(ref_mol.GetConformer(0).GetPositions(), dtype=float)

    tet_set = set(ref_mol.GetSubstructMatch(Chem.MolFromSmarts("c1nnnn1")))
    tail_set = set(ref_mol.GetSubstructMatch(Chem.MolFromSmarts("c1ccccc1CCCC")))
    phen_full = set(ref_mol.GetSubstructMatch(Chem.MolFromSmarts("c1ccc(OCCCCc2ccccc2)cc1")))
    phen_set = phen_full - tail_set
    chr_set = set(range(ref_mol.GetNumAtoms())) - tet_set - tail_set - phen_set
    region_atoms: dict[str, set[int]] = {
        "Tetrazolate\nClamp": tet_set,
        "Chromone-\nAmide": chr_set,
        "Central\nPhenoxy": phen_set,
        "Phenylbutoxy\nTail": tail_set,
    }
    for r_name, aset in region_atoms.items():
        if not aset:
            raise ValueError(f"Empty pranlukast substructure match for {r_name!r}")

    arms: dict[str, list[Chem.Mol]] = {
        "Vina (Dry)": [
            _load_top1_mol(ROOT / f"outputs/docking/redocking_6rz4_vina/dry_pra_deprot/seed-{sd}/poses.sdf")
            for sd in MATCHED_SEEDS
        ],
        "Vina (+Waters)": [
            _load_top1_mol(ROOT / f"outputs/docking/redocking_6rz4_vina/waters_pra_deprot/seed-{sd}/poses.sdf")
            for sd in MATCHED_SEEDS
        ],
        "AutoDock4": [
            _load_top1_mol(ROOT / f"outputs/docking/redocking_6rz4_ad4/PRA_deprot/seed-{sd}/poses.sdf")
            for sd in MATCHED_SEEDS
        ],
        "RxDock": [
            _load_rxdock_redock_top_score_mol(ROOT / f"outputs/docking/redocking_6rz4_rxdock/PRA_deprot/seed-{sd}")
            for sd in MATCHED_SEEDS
        ],
    }

    results: dict[str, dict[str, dict[str, Any]]] = {}
    for arm_name, pose_mols in arms.items():
        per_reg: dict[str, list[float]] = {k: [] for k in region_atoms}
        for pm in pose_mols:
            p_heavy = Chem.RemoveHs(pm)
            p_coords = np.asarray(p_heavy.GetConformer(0).GetPositions(), dtype=float)
            matches = p_heavy.GetSubstructMatches(ref_mol, uniquify=False)
            if not matches:
                ref_neut = Chem.RemoveHs(Chem.MolFromMolFile(str(knt_sdf), removeHs=False, sanitize=True))
                matches = p_heavy.GetSubstructMatches(ref_neut, uniquify=False)
            best_m = min(
                matches,
                key=lambda m: float(np.sqrt(np.mean(np.sum((p_coords[list(m)] - ref_coords) ** 2, axis=1)))),
            )
            for r_name, r_idxs in region_atoms.items():
                idxs = sorted(r_idxs)
                diff = p_coords[[best_m[i] for i in idxs]] - ref_coords[idxs]
                per_reg[r_name].append(round(float(np.sqrt(np.mean(np.sum(diff**2, axis=1)))), 3))
        results[arm_name] = {
            r_name: {
                "median": round(float(statistics.median(vals)), 3),
                "seeds": vals,
            }
            for r_name, vals in per_reg.items()
        }
    return results


def _render_knt_substructure_inset() -> Image.Image:
    """Render a compact, crisp color-coded 2D pranlukast substructure schematic."""
    mol = Chem.MolFromSmiles("O=C(Nc1cccc2c(=O)cc(-c3nn[n-]n3)oc12)c1ccc(OCCCCc2ccccc2)cc1")
    rdDepictor.Compute2DCoords(mol)
    try:
        rdDepictor.StraightenDepiction(mol)
    except (AttributeError, RuntimeError):
        pass

    tet = set(mol.GetSubstructMatch(Chem.MolFromSmarts("c1nnnn1")))
    tail = set(mol.GetSubstructMatch(Chem.MolFromSmarts("c1ccccc1CCCC")))
    phen_full = set(mol.GetSubstructMatch(Chem.MolFromSmarts("c1ccc(OCCCCc2ccccc2)cc1")))
    phen = phen_full - tail
    chrom = set(range(mol.GetNumAtoms())) - tet - tail - phen

    region_colors = [
        (tet, (0.72, 0.85, 0.99)),
        (chrom, (0.72, 0.93, 0.85)),
        (phen, (0.99, 0.89, 0.68)),
        (tail, (0.89, 0.78, 0.96)),
    ]
    atom_cols: dict[int, tuple[float, float, float]] = {}
    bond_cols: dict[int, tuple[float, float, float]] = {}
    for aset, col in region_colors:
        for a in aset:
            atom_cols[a] = col
        for b in mol.GetBonds():
            if b.GetBeginAtomIdx() in aset and b.GetEndAtomIdx() in aset:
                bond_cols[b.GetIdx()] = col

    drawer = rdMolDraw2D.MolDraw2DCairo(760, 280)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.5
    opts.minFontSize = 15
    opts.padding = 0.08
    opts.highlightRadius = 0.44
    drawer.DrawMolecule(
        mol,
        highlightAtoms=list(atom_cols.keys()),
        highlightAtomColors=atom_cols,
        highlightBonds=list(bond_cols.keys()),
        highlightBondColors=bond_cols,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


# =============================================================================
# FIGURE 1 — Target Architecture, Smooth Search Cavity & Crystal Pocket Anatomy
# =============================================================================
def build_figure1(anchors: dict[str, Any]) -> tuple[Path, Path]:
    """Compose Figure 1: Upright 7-TM bilayer topology, smooth cavity isosurface, cutaway surface, and KNT pocket."""
    fig = plt.figure(figsize=(15.2, 12.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.07, hspace=0.14)

    # Panel A — Upright 7-TM GPCR Topology with Schematic POPC Hydrophobic Core Slab
    ax_a = fig.add_subplot(gs[0, 0])
    _show_pymol_panel(ax_a, "f1_a_membrane_7tm")
    a1 = anchors["f1_a_membrane_7tm"]
    y_ext = float(a1["ext_leaflet_y"])
    y_int = float(a1["int_leaflet_y"])
    ax_a.axhspan(y_ext, y_int, facecolor="#FEF3C7", alpha=0.23, zorder=2)
    ax_a.axhline(y_ext, color="#94A3B8", ls="--", lw=1.25, zorder=3)
    ax_a.axhline(y_int, color="#94A3B8", ls="--", lw=1.25, zorder=3)
    _halo_label(ax_a, "Extracellular", (85, y_ext - 48), color="#475569", fontsize=8.4, ha="left", style="italic")
    _halo_label(
        ax_a,
        "Schematic POPC\nhydrophobic core\n(~30 Å)",
        (85, (y_ext + y_int) * 0.5 + 35),
        color="#92400E",
        fontsize=8.3,
        ha="left",
        style="italic",
    )
    _halo_label(ax_a, "Intracellular", (85, y_int + 52), color="#475569", fontsize=8.4, ha="left", style="italic")

    _subtle_pointer(
        ax_a,
        "Disulfide bridges\n(Cys14–Cys267, Cys96–Cys173)",
        tuple(a1["disulfide_nt"]),
        (1195, 145),
        color="#92400E",
        line_color="#B45309",
        ha="left",
    )
    _subtle_pointer(ax_a, "ECL2 lid", tuple(a1["ecl2"]), (1420, 365), color="#0E7490", line_color="#0E7490", ha="left")
    _subtle_pointer(
        ax_a,
        "Orthosteric\npranlukast (KNT)",
        tuple(a1["knt"]),
        (85, 565),
        color="#0F172A",
        line_color="#334155",
        ha="left",
    )
    _subtle_pointer(
        ax_a,
        "Allosteric Na⁺ site\n(Asp69 / Asp291)",
        tuple(a1["na_dyad"]),
        (1345, 880),
        color="#6B21A8",
        line_color="#7C3AED",
        ha="left",
    )
    _subtle_pointer(
        ax_a,
        "Excised ICL3 break\n(Lys222 / Leu225)",
        tuple(a1["icl3_break"]),
        (1290, 1350),
        color="#9A3412",
        line_color="#C2410C",
        ha="left",
    )
    _halo_label(ax_a, "TM1", tuple(a1["tm1"]), dx=125, dy=-22, color="#1E40AF", fontsize=8.1)
    _halo_label(ax_a, "TM5", tuple(a1["tm5"]), dx=-118, dy=15, color="#0F766E", fontsize=8.1)
    _halo_label(ax_a, "TM6", tuple(a1["tm6"]), dx=-118, dy=-65, color="#115E59", fontsize=8.1)
    _halo_label(ax_a, "TM7", tuple(a1["tm7"]), dx=-62, dy=-58, color="#155E75", fontsize=8.1)
    ax_a.set_title("Human CysLT1R (6RZ4) 7-TM Membrane Topology", loc="left", x=0.045, pad=8)
    _panel_tag(ax_a, "A", x=0.0, y=1.06)

    # Panel B — Smooth Translucent Cavity Isosurface & Subtle 30 A Box (Zero Strut Overlap!)
    ax_b = fig.add_subplot(gs[0, 1])
    _show_pymol_panel(ax_b, "f1_b_pocket_isosurface")
    b1 = anchors["f1_b_pocket_isosurface"]
    box_edge_xy = tuple(b1.get("box_edge", [505.0, 235.0]))
    _subtle_pointer(
        ax_b,
        "30 × 30 × 30 Å grid box\n(Vina / AutoGrid4)",
        box_edge_xy,
        (780, 120),
        color="#334155",
        line_color="#64748B",
        ha="left",
    )
    _subtle_pointer(
        ax_b,
        "RxDock orthosteric cavity\n(1,491 Å³ isosurface)",
        tuple(b1["cavity"]),
        (1245, 1345),
        color="#0F766E",
        line_color="#0F766E",
        ha="left",
    )
    _subtle_pointer(
        ax_b,
        "Co-crystallized\npranlukast (KNT)",
        tuple(b1["knt"]),
        (105, 1285),
        color="#0F172A",
        line_color="#334155",
        ha="left",
    )
    _subtle_pointer(
        ax_b,
        "ECL2 lid (Phe174)",
        tuple(b1["ecl2_lid"]),
        (1415, 1085),
        color="#475569",
        line_color="#64748B",
        ha="left",
    )
    ax_b.set_title("Orthosteric Search Space: Grid Box vs. Pocket Cavity", loc="left", x=0.045, pad=8)
    _panel_tag(ax_b, "B", x=0.0, y=1.06)

    # Panel C — Cutaway Amphipathic Orthosteric Surface (Clean Short Non-Crossing Pointers!)
    ax_c = fig.add_subplot(gs[1, 0])
    _show_pymol_panel(ax_c, "f1_c_amphipathic_surface")
    c1 = anchors["f1_c_amphipathic_surface"]
    _subtle_pointer(
        ax_c,
        "Cationic clamp\n(Arg79, Arg253)",
        tuple(c1["cationic"]),
        (120, 1345),
        color="#1D4ED8",
        line_color="#1D4ED8",
        ha="left",
    )
    _subtle_pointer(
        ax_c,
        "Polar subpocket\n(Tyr104, Tyr249)",
        tuple(c1["polar"]),
        (1285, 1335),
        color="#0F766E",
        line_color="#0F766E",
        ha="left",
    )
    hydro_target = tuple(c1.get("hydrophobic_upper", c1["hydrophobic"]))
    _subtle_pointer(
        ax_c,
        "Lipophilic tunnel\n(Phe150, Phe158, Leu281)",
        hydro_target,
        (1050, 185),
        color="#92400E",
        line_color="#B45309",
        ha="left",
    )
    _subtle_pointer(
        ax_c,
        "Acidic rim\n(Glu175)",
        tuple(c1["acidic"]),
        (1465, 515),
        color="#B91C1C",
        line_color="#DC2626",
        ha="left",
    )
    ax_c.set_title("Cutaway Amphipathic Orthosteric Pocket Surface", loc="left", x=0.045, pad=8)
    _panel_tag(ax_c, "C", x=0.0, y=1.06)

    # Panel D — Crystal Pranlukast (KNT) 3D Binding Pocket (Collision-Free Solver)
    ax_d = fig.add_subplot(gs[1, 1])
    _show_pymol_panel(ax_d, "f1_d_knt_crystal_3d")
    d1 = dict(anchors["f1_d_knt_crystal_3d"])
    d1["2.7 Å"] = d1["d_tyr104"]
    d1["2.8 Å"] = d1["d_w2106"]
    d1["3.0 Å"] = d1["d_w2111"]
    d1["3.6 Å"] = d1["d_arg79"]
    _place_3d_panel_annotations(
        ax_d,
        d1,
        res_specs=[
            ("Arg79", -195, 45, "#1D4ED8"),
            ("Arg253", -45, -155, "#1D4ED8"),
            ("His256", 185, -125, "#1E3A8A"),
            ("Phe158", 45, -215, "#92400E"),
            ("Phe150", 15, -145, "#92400E"),
            ("Tyr104", 445, -10, "#0F766E"),
            ("Tyr249", -255, 115, "#0F766E"),
            ("W2106", -245, 45, "#0369A1"),
            ("W2111", -255, -35, "#0369A1"),
        ],
        dist_specs=[
            ("2.7 Å", 335, 65, "#B45309"),
            ("2.8 Å", 335, 125, "#0369A1"),
            ("3.0 Å", 325, -85, "#0369A1"),
            ("3.6 Å", 225, 85, "#6B21A8"),
        ],
    )
    ax_d.set_title("Co-Crystallized Pranlukast (KNT) Polar & Water Network", loc="left", x=0.045, pad=8)
    _panel_tag(ax_d, "D", x=0.0, y=1.06)

    leg = [
        mpatches.Patch(facecolor="#2F7E9C", label="CysLT1R TM1–TM7"),
        mpatches.Patch(facecolor="#14A38B", alpha=0.55, label="RxDock pocket cavity (1,491 Å³)"),
        mpatches.Patch(facecolor="#3375D1", label="Cationic surface"),
        mpatches.Patch(facecolor="#D14747", label="Acidic surface"),
        mpatches.Patch(facecolor="#29A3A8", label="Polar surface"),
        mpatches.Patch(facecolor="#E0C27A", label="Lipophilic tunnel"),
        mlines.Line2D([], [], color="#2D3542", lw=3.0, label="Crystal pranlukast (KNT)"),
        mlines.Line2D([], [], color="#0A7AD6", marker="o", ls="--", lw=1.6, ms=6, label="Bridging waters (W2106, W2111)"),
    ]
    fig.legend(
        handles=leg,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, -0.016),
        fontsize=8.5,
    )
    return save_figure(fig, "fig1_cyslt1r_pocket_and_cavity_anatomy")


# =============================================================================
# FIGURE 2 — Protocol Validation & Retrospective Human CysLT1R Calibration
# =============================================================================
def build_figure2(master_json: dict[str, Any], anchors: dict[str, Any]) -> tuple[Path, Path]:
    """Compose Figure 2: 3D redocking overlay, substructure RMSD with 3-seed points, repeatability, and Q9Y271 ROC + CIs."""
    fig = plt.figure(figsize=(15.4, 11.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.22, hspace=0.30)

    # Panel A — 3D Multi-Method Pranlukast Pose Overlay (Exact Seeds on All Methods + Collision-Free Labels)
    ax_a = fig.add_subplot(gs[0, 0])
    _show_pymol_panel(ax_a, "f2_a_redocking_3method_3d")
    a2 = anchors["f2_a_redocking_3method_3d"]
    rd3 = master_json["redocking_gates_3seed"]
    v_s101 = float(rd3["vina_dry"]["top1_rmsds_A"][0])
    a_s101 = float(rd3["ad4_dry"]["top1_rmsds_A"][0])
    r_s101 = float(rd3["rxdock_dry"]["top1_rmsds_A"][0])
    leg_a = [
        mlines.Line2D([], [], color="#2D3542", lw=3.0, label="Crystal KNT (6RZ4)"),
        mlines.Line2D([], [], color=OI["blue"], lw=2.6, label=f"Vina ({v_s101:.2f} Å, seed 101)"),
        mlines.Line2D([], [], color=OI["orange"], lw=2.6, label=f"AutoDock4 ({a_s101:.2f} Å, seed 101)"),
        mlines.Line2D([], [], color=OI["green"], lw=2.6, label=f"RxDock ({r_s101:.2f} Å, seed 101)"),
    ]
    ax_a.legend(
        handles=leg_a,
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.52,
        fontsize=7.6,
    )
    _place_3d_panel_annotations(
        ax_a,
        a2,
        res_specs=[
            ("Arg79", -195, 35, "#1D4ED8"),
            ("Arg253", -75, -185, "#1D4ED8"),
            ("His256", 195, -135, "#1E3A8A"),
            ("Tyr104", 415, 125, "#0F766E"),
            ("Phe158", 65, -245, "#92400E"),
        ],
        dist_specs=[],
        y_bounds=(295.0, 1420.0),
    )
    ax_a.set_title("Blind SMILES-to-Crystal Pranlukast Overlay (Seed 101)", loc="left", x=0.055, pad=8)
    _panel_tag(ax_a, "A", x=0.0, y=1.06)

    # Panel B — Substructure-Resolved 3-Seed Median RMSD + Individual 3-Seed Points + Distinct Colors
    ax_b = fig.add_subplot(gs[0, 1])
    sub_rmsds = _compute_3seed_substructure_rmsds()
    regions = ["Tetrazolate\nClamp", "Chromone-\nAmide", "Central\nPhenoxy", "Phenylbutoxy\nTail"]
    arm_meta = [
        ("Vina (Dry)", OI["blue"], ""),
        ("Vina (+Waters)", "#7DD3FC", "//"),
        ("AutoDock4", OI["orange"], ""),
        ("RxDock", OI["green"], ""),
    ]
    x = np.arange(len(regions))
    w = 0.20
    seed_jitters = (-0.042, 0.0, 0.042)
    max_seed_seen = 0.0
    for idx, (arm_lbl, col, hatch_pat) in enumerate(arm_meta):
        meds = [sub_rmsds[arm_lbl][r]["median"] for r in regions]
        bars = ax_b.bar(
            x + (idx - 1.5) * w,
            meds,
            width=w,
            color=col,
            edgecolor="#1E293B",
            lw=0.65,
            hatch=hatch_pat,
            label=arm_lbl,
            zorder=2,
        )
        for r_i, (bar, med_v, r_key) in enumerate(zip(bars, meds, regions)):
            bx = bar.get_x() + bar.get_width() * 0.5
            s_vals = sub_rmsds[arm_lbl][r_key]["seeds"]
            s_min, s_max = min(s_vals), max(s_vals)
            max_seed_seen = max(max_seed_seen, s_max)
            ax_b.plot([bx, bx], [s_min, s_max], color="#1E293B", lw=0.95, zorder=3)
            for j_off, sv in zip(seed_jitters, s_vals):
                ax_b.scatter(
                    [bx + j_off],
                    [sv],
                    s=19,
                    facecolor="white",
                    edgecolor="#0F172A",
                    lw=0.8,
                    zorder=4,
                    label="Individual seeds (3)" if (idx == 0 and r_i == 0 and j_off == 0.0) else "",
                )
            y_base = max(med_v, s_max)
            if 1.72 <= y_base <= 2.08:
                y_base = 2.08
            y_lbl = y_base + 0.14
            ax_b.text(
                bx,
                y_lbl,
                f"{med_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                fontweight="bold",
                color="#0F172A",
                path_effects=HALO_SOFT,
            )

    ax_b.axhline(2.0, color=OI["vermilion"], ls="--", lw=1.2, label="2.0 Å threshold", zorder=1)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(regions, fontsize=8.5)
    y_top_b = max(6.95, max_seed_seen * 1.48)
    ax_b.set_ylim(0, y_top_b)
    ax_b.set_ylabel("Symmetry RMSD (Å; Bar = Median, Dots = 3 Seeds)")
    ax_b.set_title("Substructure-Resolved Pose Accuracy (Seeds 101, 202, 303)", loc="left", pad=8)
    ax_b.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.52,
        fontsize=7.2,
    )
    ax_b.grid(axis="y", alpha=0.25)

    ax_in = ax_b.inset_axes([0.035, 0.68, 0.42, 0.27])
    ax_in.imshow(_render_knt_substructure_inset())
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(0.80)
    _panel_tag(ax_b, "B", x=-0.12, y=1.06)

    # Panel C — Uniform 3-Seed (101, 202, 303) Redocking Repeatability
    ax_c = fig.add_subplot(gs[1, 0])
    arm_rows = [
        ("Vina 1.2.7\n(Dry)", rd3["vina_dry"]["top1_rmsds_A"], None, OI["blue"]),
        ("Vina 1.2.7\n(+Waters)", rd3["vina_waters"]["top1_rmsds_A"], None, OI["teal_blue"]),
        ("AutoDock4\n(Dry maps)", rd3["ad4_dry"]["top1_rmsds_A"], rd3["ad4_dry"]["best_of_modes_rmsds_A"], OI["orange"]),
        ("RxDock\n(Dry cavity)", rd3["rxdock_dry"]["top1_rmsds_A"], rd3["rxdock_dry"]["best_of_modes_rmsds_A"], OI["green"]),
    ]
    ax_c.axhline(2.0, color=OI["vermilion"], ls="--", lw=1.3, label="2.0 Å recovery gate")
    offsets = (-0.11, 0.0, 0.11)
    for i, (lbl, top1s, bests, col) in enumerate(arm_rows):
        med = float(statistics.median(top1s))
        ax_c.plot([i - 0.22, i + 0.22], [med, med], color="#0F172A", lw=2.3, zorder=3)
        for off, v in zip(offsets, top1s):
            ax_c.scatter(
                [i + off],
                [v],
                color=col,
                edgecolor="#0F172A",
                lw=0.8,
                s=64,
                zorder=4,
                label="Top-1 pose (3 seeds)" if (i == 0 and off == 0.0) else "",
            )
        if bests is not None:
            for off, vb in zip(offsets, bests):
                ax_c.scatter(
                    [i + off],
                    [vb],
                    facecolor="white",
                    edgecolor=col,
                    lw=1.4,
                    marker="D",
                    s=42,
                    zorder=4,
                    label="Best saved mode" if (i == 2 and off == 0.0) else "",
                )
        y_txt = max(top1s) + 0.28
        ax_c.text(i, y_txt, f"Med {med:.2f} Å\n(3/3 PB)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1E293B")
    ax_c.set_xticks(range(len(arm_rows)))
    ax_c.set_xticklabels([a[0] for a in arm_rows], fontsize=8.6)
    ax_c.set_ylim(0.0, 5.20)
    ax_c.set_ylabel("Fixed-Frame Symmetry RMSD vs. KNT (Å)")
    ax_c.set_title("3-Seed Pranlukast Crystal Redocking (Seeds 101, 202, 303)", loc="left", pad=8)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)
    ax_c.grid(axis="y", alpha=0.25)
    _panel_tag(ax_c, "C", x=-0.12, y=1.06)

    # Panel D — Retrospective Human CysLT1R (Q9Y271) ROC Curves + 95% Bootstrap CIs in Legend
    ax_d = fig.add_subplot(gs[1, 1])
    bench = master_json["enrichment_calibration_q9y271"]["matched_decoys_22_vs_110"]
    ina_b = master_json["enrichment_calibration_q9y271"]["confirmed_human_inactives_22_vs_24"]
    vina_v2 = json.loads((ROOT / "records/validation/enrichment_q9y271_vina.json").read_text(encoding="utf-8"))
    mw_null = vina_v2["enrichment_metrics"]["actives_vs_matched_decoys"]["null_baseline_mw"]

    curves = [
        ("3-Method Consensus", bench["consensus_mean_rank_exact"], "#0F172A", 2.5, "-"),
        ("RxDock SCORE.INTER", bench["rxdock_inter"], OI["green"], 1.9, "-"),
        ("AutoDock4 Maps", bench["ad4"], OI["orange"], 1.8, "-"),
        ("AutoDock Vina", bench["vina"], OI["blue"], 1.8, "-"),
        ("2D MW Null", mw_null, OI["slate"], 1.4, "--"),
    ]
    for lbl, obj, col, lw, ls in curves:
        ci = obj.get("roc_auc_95ci")
        ci_txt = f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci and len(ci) == 2 else ""
        ax_d.plot(
            obj["roc_curve"]["fpr"],
            obj["roc_curve"]["tpr"],
            color=col,
            lw=lw,
            ls=ls,
            label=f"{lbl}: AUC {obj['roc_auc']:.2f}{ci_txt}",
        )
    ax_d.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.0, ls=":")
    ax_d.set_xlabel("False Positive Rate (110 Property-Matched −1 Decoys)")
    ax_d.set_ylabel("True Positive Rate (22 Human Antagonists)")
    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(0.0, 1.03)
    ax_d.set_title("Human CysLT1R (Q9Y271) Retrospective Calibration (95% CI)", loc="left", pad=8)
    leg_d = ax_d.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.52,
        fontsize=7.1,
    )
    ax_d.grid(alpha=0.22)

    cons_d = bench["consensus_mean_rank_exact"]
    cons_i = ina_b["consensus_mean_rank_exact"]
    ci_i = cons_i.get("roc_auc_95ci", [0.0, 0.0])
    summary_txt = (
        f"3-Method Consensus:\n"
        f"• BEDROC(α=20) = {cons_d['bedroc_alpha20']:.2f} [{cons_d['bedroc_alpha20_95ci'][0]:.2f}–{cons_d['bedroc_alpha20_95ci'][1]:.2f}]\n"
        f"• EF5% = {cons_d['ef_5pct']:.1f}× (max)\n"
        f"• vs. Inactives AUC = {cons_i['roc_auc']:.2f} [{ci_i[0]:.2f}–{ci_i[1]:.2f}]"
    )
    fig.canvas.draw()
    rend_d = fig.canvas.get_renderer()
    leg_d_ax = ax_d.transAxes.inverted().transform_bbox(leg_d.get_window_extent(rend_d))
    y_box_d = max(0.28, float(leg_d_ax.y1) + 0.032)
    ax_d.text(
        0.54,
        y_box_d,
        summary_txt,
        transform=ax_d.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.85,
        color="#0F172A",
        bbox=dict(
            boxstyle="round,pad=0.45,rounding_size=0.28",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            lw=0.9,
            alpha=0.95,
        ),
        zorder=5,
    )
    _panel_tag(ax_d, "D", x=-0.12, y=1.06)

    return save_figure(fig, "fig2_protocol_validation_and_benchmark")


# =============================================================================
# FIGURE 3 — Consensus Virtual Screening & Single-Seed (seed = 101) Calibration
# =============================================================================
def build_figure3(
    master_rows: list[dict[str, str]],
    plant_audit: dict[str, dict[str, str]],
) -> tuple[Path, Path]:
    """Compose Figure 3: Objective DB retrieval labels + explicit Single-Seed (seed = 101) BioAssay Calibration."""
    fig = plt.figure(figsize=(15.6, 11.6))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.02], hspace=0.46)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.34)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1, 0], wspace=0.25)

    lib_rows = [r for r in master_rows if r["code"] != "PRA"]
    top15 = lib_rows[:15]

    # Panel A — Top-15 Ranked Library Compounds (Objective DB Retrieval Labels + Unobstructed Ranks)
    ax_a = fig.add_subplot(top_gs[0, 0])
    ya = np.arange(len(top15))[::-1]
    max_single_rk = 34.0
    for idx, r in enumerate(top15):
        yy = ya[idx]
        vr, ar, rr = float(r["vina_rank"]), float(r["ad4_rank"]), float(r["rxdock_inter_rank"])
        mr = float(r["consensus_mean_rank"])
        max_single_rk = max(max_single_rk, vr, ar, rr)
        ax_a.plot([min(vr, ar, rr), max(vr, ar, rr)], [yy, yy], color="#CBD5E1", lw=2.0, zorder=1)
        ax_a.scatter([vr], [yy], color=OI["blue"], s=40, zorder=3, label="AutoDock Vina" if idx == 0 else "")
        ax_a.scatter([ar], [yy], color=OI["orange"], s=40, marker="s", zorder=3, label="AutoDock4" if idx == 0 else "")
        ax_a.scatter([rr], [yy], color=OI["green"], s=44, marker="^", zorder=3, label="RxDock SCORE.INTER" if idx == 0 else "")
        ax_a.scatter([mr], [yy], color="#0F172A", s=54, marker="D", zorder=4, label="Mean Rank" if idx == 0 else "")

    ylabels = []
    for r in top15:
        db_tag = _db_retrieval_tag(r, plant_audit)
        strain = " *" if int(r["posebusters_pass_count"]) < 3 else ""
        ylabels.append(f"#{r['consensus_rank']} {r['code']} ({db_tag}){strain}")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(ylabels, fontsize=8.1)
    for tick, r in zip(ax_a.get_yticklabels(), top15):
        db_tag = _db_retrieval_tag(r, plant_audit)
        if db_tag == "Plant-DB":
            tick.set_color("#065F46")
            tick.set_fontweight("bold")
        elif db_tag == "Conn.-only":
            tick.set_color("#0369A1")
            tick.set_fontweight("bold")
        else:
            tick.set_color("#475569")
    ax_a.set_xlim(0, max(42.0, max_single_rk + 14.5))
    ax_a.set_xlabel("Single-Method & Mean Rank (1 = Best of 86 Screened Compounds)")
    ax_a.set_title("Top-15 Ranked Library Compounds (3-Seed Consensus)", loc="left", pad=8)
    ax_a.text(
        0.01,
        -0.175,
        "* Fails PoseBusters internal-energy check in Vina (STI, UBS); positive-control PRA outperformed all 86 library compounds in every method.",
        transform=ax_a.transAxes,
        fontsize=7.3,
        color="#475569",
        style="italic",
    )
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.6)
    ax_a.grid(axis="x", alpha=0.25)
    _panel_tag(ax_a, "A", x=-0.34, y=1.06)

    # Panel B — Top-12 Viridiplantae-Retrieved Library Hits (Distinguishing Plant-DB vs Conn.-only!)
    ax_b = fig.add_subplot(top_gs[0, 1])
    plant12 = [r for r in lib_rows if r["documented_in_plants"] == "Yes"][:12]
    yb = np.arange(len(plant12))[::-1]
    for idx, r in enumerate(plant12):
        mr = float(r["consensus_mean_rank"])
        spp = int(r["plant_species_count"])
        db_tag = _db_retrieval_tag(r, plant_audit)
        is_conn = db_tag == "Conn.-only"
        b_col = "#38BDF8" if is_conn else OI["green"]
        b_hatch = "//" if is_conn else ""
        ax_b.barh(
            [yb[idx]],
            [mr],
            color=b_col,
            edgecolor="#0F172A",
            lw=0.65,
            height=0.60,
            hatch=b_hatch,
            alpha=0.88,
        )
        suffix = f"{spp} plant spp., Conn.-only" if is_conn else f"{spp} plant spp."
        ax_b.text(
            mr + 0.65,
            yb[idx],
            f"Mean {mr:.1f} ({suffix})",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#0F172A",
        )
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([f"#{r['consensus_rank']} {r['code']}" for r in plant12], fontsize=8.3, fontweight="bold")
    for tick, r in zip(ax_b.get_yticklabels(), plant12):
        tick.set_color("#0369A1" if _db_retrieval_tag(r, plant_audit) == "Conn.-only" else "#065F46")
    ax_b.set_xlim(0, 62)
    ax_b.set_xlabel("3-Method Mean Rank Among 86 Library Compounds (Lower = Better Consensus Rank)")
    n_plant_db = sum(1 for r in lib_rows if _db_retrieval_tag(r, plant_audit) == "Plant-DB")
    n_conn_db = sum(1 for r in lib_rows if _db_retrieval_tag(r, plant_audit) == "Conn.-only")
    ax_b.set_title(f"Top-12 Viridiplantae-Matched Scaffolds ({n_plant_db} Plant-DB + {n_conn_db} Conn.-only)", loc="left", pad=8)
    leg_b = [
        mpatches.Patch(facecolor=OI["green"], edgecolor="#0F172A", label=f"Plant-DB (exact CID, n={n_plant_db})"),
        mpatches.Patch(facecolor="#38BDF8", edgecolor="#0F172A", hatch="//", label=f"Conn.-only (isomer hit, n={n_conn_db})"),
    ]
    ax_b.legend(handles=leg_b, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.5)
    ax_b.grid(axis="x", alpha=0.25)
    _panel_tag(ax_b, "B", x=-0.20, y=1.06)

    # Panel C — Single-Seed (seed = 101) BioAssay Calibration
    bench_specs = [
        ("AutoDock Vina (kcal/mol)", "AutoDock Vina (seed = 101)", ROOT / "records/validation/enrichment_q9y271_vina.csv", "vina_score_kcal_mol"),
        ("AutoDock4 Maps (kcal/mol)", "AutoDock4 Maps (seed = 101)", ROOT / "records/validation/enrichment_q9y271_ad4.csv", "primary_score"),
        ("RxDock SCORE.INTER", "RxDock SCORE.INTER (seed = 101)", ROOT / "records/validation/enrichment_q9y271_rxdock.csv", "secondary_score"),
    ]
    focal_lib = ["GLC", "SQU", "VTE", "RHA", "LRG", "STI", "EPI", "DBA"]
    by_code = {r["code"]: r for r in lib_rows}

    for m_idx, (ylabel_txt, sub_ttl, csv_p, scol) in enumerate(bench_specs):
        ax_m = fig.add_subplot(bot_gs[0, m_idx])
        with csv_p.open("r", encoding="utf-8", newline="") as handle:
            brows = list(csv.DictReader(handle))
        act = [float(r[scol]) for r in brows if r["role"] == "active_diverse"]
        mdec = [float(r[scol]) for r in brows if r["role"] == "matched_decoy"]
        ndec = [float(r[scol]) for r in brows if r["role"] == "neutral_ebc_matched_decoy"]

        bp = ax_m.boxplot(
            [act, mdec, ndec],
            positions=[0, 1, 2],
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#0F172A", lw=1.8),
        )
        for patch, fc in zip(bp["boxes"], ["#DBEAFE", "#F1F5F9", "#FEF3C7"]):
            patch.set_facecolor(fc)
            patch.set_edgecolor("#475569")

        pra_score = [float(r[scol]) for r in brows if r["role"] == "reference_control"][0]
        comp_scores: dict[str, float] = {}
        for r in brows:
            if r["role"] == "thesis_comparator":
                c = r["compound_id"].replace("THESIS_", "")
                if c in focal_lib:
                    comp_scores[c] = float(r[scol])

        ordered = sorted(comp_scores.keys(), key=lambda c: comp_scores[c])
        all_vals = act + mdec + ndec + [pra_score] + list(comp_scores.values())
        span = max(all_vals) - min(all_vals)

        ax_m.axhline(pra_score, color="#B45309", ls="--", lw=1.45, zorder=2)
        ax_m.text(
            2.08,
            pra_score - span * 0.058,
            f"Positive control PRA\n({pra_score:.1f})",
            va="top",
            ha="center",
            fontsize=6.35,
            fontweight="bold",
            color="#92400E",
            linespacing=1.15,
            bbox=dict(
                boxstyle="round,pad=0.28,rounding_size=0.20",
                facecolor="white",
                edgecolor="#D97706",
                lw=0.75,
                alpha=0.96,
            ),
            zorder=6,
        )

        min_gap = span * 0.068

        placed_y: list[float] = []
        for code in ordered:
            yv = comp_scores[code]
            adj = yv
            if placed_y and adj - placed_y[-1] < min_gap:
                adj = placed_y[-1] + min_gap
            placed_y.append(adj)
        top_cap = max(all_vals) + span * 0.055
        if placed_y and placed_y[-1] > top_cap:
            shift_down = placed_y[-1] - top_cap
            placed_y = [py_v - shift_down for py_v in placed_y]

        for k_i, (code, y_lbl) in enumerate(zip(ordered, placed_y)):
            yv = comp_scores[code]
            db_tag = _db_retrieval_tag(by_code[code], plant_audit)
            col, mk = _db_style(db_tag)
            xx = 2.92 + (k_i % 2) * 0.14
            ax_m.scatter([xx], [yv], color=col, marker=mk, s=46, edgecolor="#0F172A", lw=0.6, zorder=5)
            ax_m.annotate(
                f"#{by_code[code]['consensus_rank']} {code}",
                xy=(xx, yv),
                xytext=(3.36, y_lbl),
                fontsize=7.2,
                fontweight="bold",
                color=col,
                va="center",
                path_effects=HALO_SOFT,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55),
            )

        ax_m.set_xticks([0, 1, 2, 2.99])
        ax_m.set_xticklabels(["Human\nActives\n(22)", "−1\nDecoys\n(110)", "Neutral\nDecoys\n(25)", "Focal\nLibrary"], fontsize=8.0)
        ax_m.set_xlim(-0.55, 4.62)
        y_bot_c = min(min(all_vals) - span * 0.14, pra_score - span * 0.25)
        ax_m.set_ylim(y_bot_c, max(all_vals) + span * 0.11)
        ax_m.set_ylabel(ylabel_txt)
        ax_m.set_title(sub_ttl, loc="left", fontsize=9.5, pad=6)
        ax_m.grid(axis="y", alpha=0.22)
        if m_idx == 0:
            _panel_tag(ax_m, "C", x=-0.16, y=1.20)
            ax_m.text(
                0.0,
                1.19,
                "Single-Seed (seed = 101) Human CysLT1R (Q9Y271) BioAssay Calibration",
                transform=ax_m.transAxes,
                fontsize=10.8,
                fontweight="bold",
                color="#0F172A",
                va="top",
                ha="left",
            )

    leg_c = [
        mlines.Line2D([], [], color=OI["green"], marker="o", ls="none", ms=6.5, markeredgecolor="#0F172A", label="Plant-DB comparator"),
        mlines.Line2D([], [], color=OI["teal_blue"], marker="D", ls="none", ms=6.0, markeredgecolor="#0F172A", label="Conn.-only comparator (GLC)"),
        mlines.Line2D([], [], color=OI["vermilion"], marker="s", ls="none", ms=6.0, markeredgecolor="#0F172A", label="No DB hit comparator (EPI, DBA)"),
        mlines.Line2D([], [], color="#B45309", ls="--", lw=1.5, label="Positive control PRA (seed = 101)"),
    ]
    fig.legend(
        handles=leg_c,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, -0.025),
        fontsize=8.1,
    )
    return save_figure(fig, "fig3_consensus_screening_and_calibration")


# =============================================================================
# FIGURE 4 — Paired 3D Binding Modes & Predicted Contacts (Selected Pose)
# =============================================================================
def _residue_color_for_3d(res_name: str) -> str:
    """Return high-contrast text color matching biochemical residue class."""
    if res_name.startswith("W"):
        return "#0369A1"
    if res_name.startswith(("Arg", "Lys", "His")):
        return "#1D4ED8"
    if res_name.startswith(("Asp", "Glu")):
        return "#B91C1C"
    if res_name.startswith(("Tyr", "Ser", "Thr", "Gln", "Asn", "Cys")):
        return "#0F766E"
    return "#92400E"


def _dash_color_for_3d(role: str) -> str:
    """Map PyMOL dash color name to readable Matplotlib text color."""
    if role == "water_royal":
        return "#0369A1"
    if role == "ionic_violet":
        return "#6B21A8"
    if role == "clash_red":
        return "#DC2626"
    return "#B45309"


def _render_paired_3d_2d_panel_row(
    fig: plt.Figure,
    gs: gridspec.GridSpec,
    row_idx: int,
    letters: tuple[str, str],
    panel_key: str,
    display_name: str,
    row: dict[str, str],
    plant_audit: dict[str, dict[str, str]],
    anchors: dict[str, Any],
    dry_feat: dict[str, Any],
    wat_feat: dict[str, Any],
    *,
    max_hydro: int = 5,
    res_hints: dict[str, tuple[float, float]] | None = None,
    dist_hints: dict[str, tuple[float, float]] | None = None,
) -> None:
    """Render one paired 3D + 2D row using synchronized `pose_meta` from `pymol_main_anchors.json`."""
    pts = anchors[panel_key]
    pmeta = pts["pose_meta"]
    code = row["code"]
    chg = int(row["formal_charge"])
    chg_s = f"{chg:+d}".replace("+", "+").replace("-", "−") if chg != 0 else "0"
    db_tag = _db_retrieval_tag(row, plant_audit)

    eng_lbl = pmeta["engine_label"]
    seed_n = pmeta["seed"]
    score_txt = pmeta["score_text"]
    sdf_path = ROOT / pmeta["sdf_rel"]
    feat = wat_feat if pmeta["uses_waters"] else dry_feat

    if code == "PRA":
        title_3d = f"Positive Control {display_name} ({code}, {chg_s})\n{eng_lbl}, seed {seed_n} ({score_txt})"
        title_2d = f"Positive Control {code} ({chg_s})\nPredicted Contacts (Selected Pose: {eng_lbl}, seed {seed_n})"
    else:
        rk = row["consensus_rank"]
        pb_note = "; PB-valid" if code == "STI" else ""
        title_3d = f"#{rk} {display_name} ({code}, {chg_s}, {db_tag})\n{eng_lbl}, seed {seed_n} ({score_txt}{pb_note})"
        title_2d = f"#{rk} {code} ({db_tag})\nPredicted Contacts (Selected Pose: {eng_lbl}, seed {seed_n})"

    ax_3d = fig.add_subplot(gs[row_idx, 0])
    _show_pymol_panel(ax_3d, panel_key)

    r_hints = res_hints or {}
    d_hints = dist_hints or {}
    res_order = list(pts.get("residue_order", []))
    if pmeta["uses_waters"]:
        for wk in ("W2106", "W2111"):
            if wk in pts and wk not in res_order:
                res_order.append(wk)
    res_specs = [
        (rn, r_hints.get(rn, (0.0, 0.0))[0], r_hints.get(rn, (0.0, 0.0))[1], _residue_color_for_3d(rn))
        for rn in res_order
    ]
    dash_order = list(pts.get("dash_order", []))
    dist_specs = [
        (
            dk,
            d_hints.get(dk, (0.0, 0.0))[0],
            d_hints.get(dk, (0.0, 0.0))[1],
            _dash_color_for_3d(pts[dk].get("color_role", "hbond_gold") if isinstance(pts.get(dk), dict) else "hbond_gold"),
        )
        for dk in dash_order
        if dk in pts
    ]
    _place_3d_panel_annotations(ax_3d, pts, res_specs, dist_specs)
    ax_3d.set_title(title_3d, loc="left", x=0.048, fontsize=9.8, pad=6, linespacing=1.22)
    _panel_tag(ax_3d, letters[0], x=0.0, y=1.09)

    ax_2d = fig.add_subplot(gs[row_idx, 1])
    mol_3d = _load_top1_mol(sdf_path, state_idx=0)
    draw_2d_interaction_diagram(ax_2d, feat, mol_3d, max_hydrophobic=max_hydro)
    ax_2d.set_title(title_2d, loc="left", x=0.048, fontsize=9.8, pad=6, linespacing=1.22)
    _panel_tag(ax_2d, letters[1], x=0.0, y=1.09)


def _shared_interaction_legend_handles() -> list[Any]:
    """Return consistent legend handles for Figure 4 and Supplementary Figure S8."""
    return [
        mlines.Line2D([], [], color="#059669", ls="--", lw=2.0, label="Hydrogen bond (Å)"),
        mlines.Line2D([], [], color="#0284C7", ls="--", lw=2.0, label="Water H-bond (W2106, W2111)"),
        mlines.Line2D([], [], color="#7C3AED", ls="--", lw=2.1, label="Ionic / salt bridge"),
        mlines.Line2D([], [], color="#D97706", ls="-.", lw=1.8, label="π–π / cation–π stacking"),
        mlines.Line2D([], [], color="#B45309", ls=":", lw=1.5, label="Hydrophobic contact"),
        mpatches.Patch(facecolor="#DBEAFE", edgecolor="#1D4ED8", label="Cationic residue"),
        mpatches.Patch(facecolor="#CCFBF1", edgecolor="#0F766E", label="Polar residue"),
        mpatches.Patch(facecolor="#FEF3C7", edgecolor="#B45309", label="Hydrophobic residue"),
    ]


def build_figure4(
    master_rows: list[dict[str, str]],
    plant_audit: dict[str, dict[str, str]],
    anchors: dict[str, Any],
) -> tuple[Path, Path]:
    """Compose Figure 4: 4x2 paired 3D binding modes + Predicted Contacts (Selected Pose) 2D maps."""
    by_code = {r["code"]: r for r in master_rows}
    dry_feat = extract_receptor_features(ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdb")
    wat_feat = extract_receptor_features(ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb")

    fig = plt.figure(figsize=(15.2, 19.8))
    gs = gridspec.GridSpec(4, 2, figure=fig, wspace=0.08, hspace=0.25)

    rows_cfg = [
        (
            ("A", "B"),
            "f4_a_bind_PRA",
            "Pranlukast",
            "PRA",
            5,
            {
                "Arg79": (-195, 45),
                "Arg253": (-55, -155),
                "His256": (185, -125),
                "Tyr104": (445, -10),
                "Tyr108": (-195, 115),
                "Phe158": (45, -215),
                "Phe150": (15, -145),
                "W2106": (-245, 45),
                "W2111": (-255, -35),
            },
            {
                "d_tyr104": (335, 55),
                "d_w2106": (335, 115),
                "d_w2111": (325, -85),
                "d_arg79": (225, 85),
            },
        ),
        (
            ("C", "D"),
            "f4_b_bind_GLC",
            "Glycocholic Acid",
            "GLC",
            5,
            {
                "Arg253": (55, -185),
                "Ser193": (-235, -95),
                "Ser155": (-215, 135),
                "Tyr108": (-315, 45),
                "Gln274": (175, -115),
                "Phe158": (165, -165),
                "Leu257": (0, -125),
            },
            {
                "d_arg253": (145, -115),
                "d_ser193": (-185, -45),
                "d_tyr108": (-175, 65),
                "d_ser155": (125, 115),
                "d_gln274": (145, 95),
            },
        ),
        (
            ("E", "F"),
            "f4_c_bind_VTE",
            "α-Tocopherol",
            "VTE",
            6,
            {
                "Phe174": (185, 55),
                "Phe158": (205, -195),
                "Tyr104": (-215, 155),
                "Tyr108": (-195, 35),
                "Leu189": (-185, -95),
                "Leu257": (10, -125),
                "Leu281": (-55, 165),
            },
            {"d_phe174": (175, -75)},
        ),
        (
            ("G", "H"),
            "f4_d_bind_LRG",
            "(+)-Lariciresinol 4-O-β-D-glucoside",
            "LRG",
            4,
            {
                "Leu189": (-245, -95),
                "Val186": (75, -135),
                "Thr154": (-255, -85),
                "Ser155": (-245, 135),
                "Tyr249": (-215, 165),
                "Tyr104": (-75, 240),
                "Phe174": (275, -55),
            },
            {
                "d_val186": (155, -55),
                "d_thr154": (-245, 20),
                "d_ser155": (-165, 155),
                "d_tyr104": (225, 145),
                "d_phe174": (255, 65),
            },
        ),
    ]

    for r_idx, (ltrs, pkey, dname, code, m_hyd, r_h, d_h) in enumerate(rows_cfg):
        _render_paired_3d_2d_panel_row(
            fig,
            gs,
            r_idx,
            ltrs,
            pkey,
            dname,
            by_code[code],
            plant_audit,
            anchors,
            dry_feat,
            wat_feat,
            max_hydro=m_hyd,
            res_hints=r_h,
            dist_hints=d_h,
        )

    fig.legend(
        handles=_shared_interaction_legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, -0.012),
        fontsize=8.6,
    )
    return save_figure(fig, "fig4_binding_modes_3d_and_2d_interactions")


# =============================================================================
# FIGURE 5 — Bridging-Water Mechanisms & Clean Residue Contact Fingerprints
# =============================================================================
def _compute_3seed_water_deltas(sid: str) -> list[float]:
    """Return per-seed `(wat_score - dry_score)` across matched seeds `(101, 202, 303)`."""
    deltas: list[float] = []
    for sd in MATCHED_SEEDS:
        d_meta = json.loads(
            (ROOT / f"outputs/docking/screening_87_vina_dry/{sid}/seed-{sd}/metadata.json").read_text(encoding="utf-8")
        )
        w_meta = json.loads(
            (ROOT / f"outputs/docking/screening_28_vina_waters/{sid}/seed-{sd}/metadata.json").read_text(encoding="utf-8")
        )
        d_sc = float(d_meta["scores"][0]["affinity_kcal_mol"])
        w_sc = float(w_meta["scores"][0]["affinity_kcal_mol"])
        deltas.append(round(w_sc - d_sc, 4))
    return deltas


def build_figure5(
    master_rows: list[dict[str, str]],
    plant_audit: dict[str, dict[str, str]],
    anchors: dict[str, Any],
) -> tuple[Path, Path]:
    """Compose Figure 5: Retained-water 3D models, PB-valid contact fingerprint, and 3-seed ΔVina whiskers."""
    fig = plt.figure(figsize=(15.8, 11.8))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.94, 1.08], hspace=0.26)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0, 0], wspace=0.18)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], width_ratios=[1.38, 0.96], wspace=0.30)

    by_code = {r["code"]: r for r in master_rows}
    pra_dv = float(by_code["PRA"]["delta_waters_minus_dry_kcal_mol"])
    lrg_r = by_code["LRG"]
    lrg_dv = float(lrg_r["delta_waters_minus_dry_kcal_mol"])
    lrg_w06 = int(lrg_r["w2106_hbond_seeds"])
    lrg_w11 = int(lrg_r["w2111_hbond_seeds"])
    epi_r = by_code["EPI"]
    epi_dv = float(epi_r["delta_waters_minus_dry_kcal_mol"])

    if lrg_w06 > 0 and lrg_w11 > 0:
        lrg_sub = f"Retained-water model: W2106 ({lrg_w06}/3), W2111 ({lrg_w11}/3) H-bonds"
    elif lrg_w11 > 0:
        lrg_sub = f"Retained-water model: W2111 H-bonds ({lrg_w11}/3 seeds)"
    elif lrg_w06 > 0:
        lrg_sub = f"Retained-water model: W2106 H-bonds ({lrg_w06}/3 seeds)"
    else:
        lrg_sub = f"Retained-water model: 0/3 water H-bonds (stereodefined)"

    lrg_pw = anchors["f5_b_water_LRG"]
    lrg_dashes_5b: list[tuple[str, float, float, str]] = []
    for dk in lrg_pw.get("dash_order", []):
        if dk in lrg_pw and isinstance(lrg_pw[dk], dict):
            dx_h = -45.0 if dk.startswith("d_w") else -395.0
            dy_h = -255.0 if dk.startswith("d_w") else 95.0
            lrg_dashes_5b.append((dk, dx_h, dy_h, _dash_color_for_3d(lrg_pw[dk].get("color_role", "hbond_gold"))))

    water_panels = [
        (
            "A",
            "f5_a_water_PRA",
            f"Positive Control PRA (ΔVina = {pra_dv:+.2f} kcal/mol)\nRetained-water model: W2106 + W2111 H-bonds (3/3 seeds)",
            [
                ("Arg79", 245, 95, "#1D4ED8"),
                ("Tyr104", -385, 115, "#0F766E"),
                ("Tyr249", -385, -135, "#0F766E"),
                ("W2106", -315, 205, "#0369A1"),
                ("W2111", -395, -15, "#0369A1"),
            ],
            [
                ("d_w2106", 285, 75, "#0369A1"),
                ("d_w2111", 285, -95, "#0369A1"),
                ("d_tyr104", 295, -10, "#B45309"),
            ],
        ),
        (
            "B",
            "f5_b_water_LRG",
            f"#{lrg_r['consensus_rank']} LRG (ΔVina = {lrg_dv:+.2f} kcal/mol)\n{lrg_sub}",
            [
                ("Thr100", 335, 95, "#0F766E"),
                ("Tyr104", -435, 225, "#0F766E"),
                ("Tyr249", -495, -245, "#0F766E"),
                ("W2106", -285, 245, "#0369A1"),
                ("W2111", -525, 10, "#0369A1"),
            ],
            lrg_dashes_5b,
        ),
        (
            "C",
            "f5_c_water_EPI",
            f"#{epi_r['consensus_rank']} EPI (ΔVina = {epi_dv:+.2f} kcal/mol)\nDry pose overlaps W2111 (1.3 Å steric clash)",
            [
                ("Tyr104", -365, 125, "#0F766E"),
                ("W2106", -295, 205, "#0369A1"),
                ("W2111", -395, 25, "#0369A1"),
            ],
            [
                ("d_clash", -535, -115, "#DC2626"),
            ],
        ),
    ]
    for col_i, (ltr, pname, ttl, lbls, dts) in enumerate(water_panels):
        ax_w = fig.add_subplot(top_gs[0, col_i])
        _show_pymol_panel(ax_w, pname)
        pw = dict(anchors[pname])
        extra_res = list(lbls)
        if col_i == 2:
            pw["Dry pose"] = pw["dry_c"]
            pw["+Waters pose"] = pw["wat_c"]
            extra_res.append(("Dry pose", -355, -225, "#C2410C"))
            extra_res.append(("+Waters pose", 325, -185, "#0284C7"))
        _place_3d_panel_annotations(ax_w, pw, extra_res, dts, res_fontsize=8.3, dist_fontsize=7.9)
        ax_w.set_title(ttl, loc="left", x=0.068, fontsize=7.65, pad=8, linespacing=1.22)
        _panel_tag(ax_w, ltr, x=0.0, y=1.10)

    # Panel D — PoseBusters-Valid Contact Fingerprint Matrix (Labeled Pose Source + Disambiguated Columns!)
    ax_d = fig.add_subplot(bot_gs[0, 0])
    dry_feat = extract_receptor_features(ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdb")
    knt_mol = build_crystal_knt_variants(ROOT / "inputs/reference/6rz4/knt_crystal.sdf")["KNT_physiological_deprot"]
    knt_bits = set(detect_interactions(dry_feat, knt_mol)["bits"])

    pretty_type = {
        "ionic": "salt bridge",
        "hbond": "H-bond",
        "cation_pi": "cation–π",
        "pi_stacking": "π–π",
        "hydrophobic": "hydrophobic",
    }
    polar_cols = sorted([b for b in knt_bits if b[1] in {"ionic", "hbond", "cation_pi", "pi_stacking"}])
    ref_row = by_code["PRA"]
    lib_rows = [r for r in master_rows if r["code"] != "PRA"]
    shown_rows = [ref_row] + lib_rows[:13]

    row_bits: list[tuple[str, set[tuple[str, str]]]] = [("Crystal KNT (−1, 6RZ4)", knt_bits)]
    hydro_counts: dict[tuple[str, str], int] = {}
    for r in shown_rows:
        sid = r["refined_state_id"]
        v_pb = r.get("vina_pb_pass", "True").strip().lower() == "true"
        if v_pb:
            sd = r["vina_rep_seed"]
            mol = _load_top1_mol(ROOT / f"outputs/docking/screening_87_vina_dry/{sid}/seed-{sd}/poses.sdf")
            src_tag = f"Vina s{sd}"
        else:
            sd = r["ad4_rep_seed"]
            mol = _load_top1_mol(ROOT / f"outputs/docking/screening_87_ad4_dry/{sid}/seed-{sd}/poses.sdf")
            src_tag = f"AD4 s{sd}*"
        bits = set(detect_interactions(dry_feat, mol)["bits"])
        lbl = f"Positive Control PRA [{src_tag}]" if r["code"] == "PRA" else f"#{r['consensus_rank']} {r['code']} [{src_tag}]"
        row_bits.append((lbl, bits))
        for b in bits:
            if b[1] == "hydrophobic" and b in knt_bits:
                hydro_counts[b] = hydro_counts.get(b, 0) + 1

    hydro_cols = [b for b, _ in sorted(hydro_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:7]]
    all_cols = polar_cols + hydro_cols
    mat = np.zeros((len(row_bits), len(all_cols)), dtype=float)
    for i, (_, bits) in enumerate(row_bits):
        for j, b in enumerate(all_cols):
            if b in bits:
                mat[i, j] = 2.0 if j < len(polar_cols) else 1.0

    cmap = ListedColormap(["#F8FAFC", "#93C5FD", "#0072B2"])
    ax_d.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2)
    ax_d.axvline(len(polar_cols) - 0.5, color=OI["vermilion"], lw=1.8, ls="--")
    ax_d.axhline(1.5, color="#0F172A", lw=1.6)
    ax_d.set_yticks(range(len(row_bits)))
    ax_d.set_yticklabels([x[0] for x in row_bits], fontsize=7.8)
    for i, tick in enumerate(ax_d.get_yticklabels()):
        if i <= 1:
            tick.set_fontweight("bold")
            tick.set_color("#9A3412")
        else:
            db_tag = _db_retrieval_tag(shown_rows[i - 1], plant_audit)
            if db_tag == "Plant-DB":
                tick.set_color("#065F46")
                tick.set_fontweight("bold")
            elif db_tag == "Conn.-only":
                tick.set_color("#0369A1")
                tick.set_fontweight("bold")
    xlabels = [
        f"{format_residue_name(b[0])}\n({pretty_type[b[1]]})"
        if j < len(polar_cols)
        else f"{format_residue_name(b[0])}\n(hydrophobic)"
        for j, b in enumerate(all_cols)
    ]
    ax_d.set_xticks(range(len(all_cols)))
    ax_d.set_xticklabels(xlabels, rotation=40, ha="right", fontsize=7.4)
    ax_d.text(len(polar_cols) * 0.5 - 0.5, -0.95, "7 Crystal Polar / Ionic / π Anchors", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=OI["blue"])
    ax_d.text(len(polar_cols) + len(hydro_cols) * 0.5 - 0.5, -0.95, "Core Hydrophobic Wall", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#2563EB")
    ax_d.text(
        0.0,
        -0.25,
        "* PoseBusters-valid AutoDock4 pose used where Vina fails internal-energy check (STI, UBS).",
        transform=ax_d.transAxes,
        fontsize=7.2,
        color="#475569",
        style="italic",
    )
    ax_d.set_title("Orthosteric Contact Fingerprint vs. Crystal KNT", loc="left", pad=30)
    _panel_tag(ax_d, "D", x=-0.22, y=1.15)

    # Panel E — 3-Seed Bridging-Water Affinity Shifts (Individual Seed Dots + Min-Max Whiskers + Legend!)
    ax_e = fig.add_subplot(bot_gs[0, 1])
    w_rows = [r for r in master_rows if r["delta_waters_minus_dry_kcal_mol"] != ""]
    w_ref = [r for r in w_rows if r["code"] == "PRA"][0]
    w_lib = sorted([r for r in w_rows if r["code"] != "PRA"], key=lambda r: float(r["delta_waters_minus_dry_kcal_mol"]))
    sel_w = [w_ref] + w_lib[:5] + w_lib[-6:]
    deltas = [float(r["delta_waters_minus_dry_kcal_mol"]) for r in sel_w]
    ye = np.arange(len(sel_w))[::-1]
    colors_e = [_db_style(_db_retrieval_tag(r, plant_audit))[0] for r in sel_w]

    ax_e.barh(ye, deltas, color=colors_e, edgecolor="#0F172A", lw=0.65, height=0.62, zorder=2)
    ax_e.axvline(0.0, color="#0F172A", lw=1.0, zorder=1)
    ax_e.axhline(ye[0] - 0.5, color="#94A3B8", lw=1.0, ls="--", zorder=1)

    min_x_seen, max_x_seen = -0.8, 1.9
    y_jitters = (-0.13, 0.0, 0.13)
    for yv, dv, r in zip(ye, deltas, sel_w):
        s_deltas = _compute_3seed_water_deltas(r["refined_state_id"])
        s_lo, s_hi = min(s_deltas), max(s_deltas)
        min_x_seen = min(min_x_seen, s_lo, dv)
        max_x_seen = max(max_x_seen, s_hi, dv)
        ax_e.plot([s_lo, s_hi], [yv, yv], color="#0F172A", lw=1.25, zorder=4)
        ax_e.plot([s_lo, s_lo], [yv - 0.12, yv + 0.12], color="#0F172A", lw=1.1, zorder=4)
        ax_e.plot([s_hi, s_hi], [yv - 0.12, yv + 0.12], color="#0F172A", lw=1.1, zorder=4)
        for yj, sdv in zip(y_jitters, s_deltas):
            ax_e.scatter([sdv], [yv + yj], s=23, facecolor="white", edgecolor="#0F172A", lw=0.85, zorder=5)

        if dv >= 0:
            x_txt = max(dv, s_hi) + 0.13
            ha_txt = "left"
        else:
            x_txt = min(dv, s_lo) - 0.13
            ha_txt = "right"
        ax_e.text(
            x_txt,
            yv,
            f"{dv:+.2f}",
            va="center",
            ha=ha_txt,
            fontsize=7.5,
            fontweight="bold",
            color="#0F172A",
            path_effects=HALO_SOFT,
        )

    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(
        ["Positive Control PRA" if r["code"] == "PRA" else f"#{r['consensus_rank']} {r['code']}" for r in sel_w],
        fontsize=8.1,
    )
    ax_e.set_xlim(min_x_seen - 0.72, max_x_seen + 0.82)
    ax_e.set_xlabel("Δ Vina Score: +Waters minus Dry (kcal/mol)")
    ax_e.set_title("3-Seed Hydrated Sensitivity (28-State Subset)", loc="left", pad=10)
    leg_e = [
        mpatches.Patch(facecolor=OI["orange"], edgecolor="#0F172A", label="Positive control PRA"),
        mpatches.Patch(facecolor=OI["green"], edgecolor="#0F172A", label="Plant-DB"),
        mpatches.Patch(facecolor=OI["vermilion"], edgecolor="#0F172A", label="No DB hit"),
        mlines.Line2D([], [], color="#0F172A", marker="o", markerfacecolor="white", lw=1.2, ms=5, label="3 seeds (min–max)"),
    ]
    ax_e.legend(
        handles=leg_e,
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.52,
        fontsize=7.1,
    )
    ax_e.grid(axis="x", alpha=0.22)
    _panel_tag(ax_e, "E", x=-0.24, y=1.08)

    return save_figure(fig, "fig5_water_bridges_and_contact_fingerprints")


# =============================================================================
# FIGURE 6 — Physicochemical Space, Pose Orientation Spread & Split ADMET-AI
# =============================================================================
def _compute_27pair_rmsd_stats(row: dict[str, str]) -> dict[str, float]:
    """Compute or load 3x3=9 pairwise medians and 27-pair distribution stats (`min27, q25, q75, max27`)."""
    required_cols = (
        "med_rmsd_vina_ad4_A",
        "med_rmsd_vina_rxdock_A",
        "med_rmsd_ad4_rxdock_A",
        "allseed_min_cross_method_rmsd_A",
        "q25_27_cross_method_rmsd_A",
        "q75_27_cross_method_rmsd_A",
        "max27_cross_method_rmsd_A",
    )
    if all(row.get(k, "") != "" for k in required_cols):
        return {
            "med_va": float(row["med_rmsd_vina_ad4_A"]),
            "med_vr": float(row["med_rmsd_vina_rxdock_A"]),
            "med_ar": float(row["med_rmsd_ad4_rxdock_A"]),
            "min27": float(row["allseed_min_cross_method_rmsd_A"]),
            "q25": float(row["q25_27_cross_method_rmsd_A"]),
            "q75": float(row["q75_27_cross_method_rmsd_A"]),
            "max27": float(row["max27_cross_method_rmsd_A"]),
        }

    sid = row["refined_state_id"]
    v_mols = [_load_top1_mol(ROOT / f"outputs/docking/screening_87_vina_dry/{sid}/seed-{sd}/poses.sdf") for sd in MATCHED_SEEDS]
    a_mols = [_load_top1_mol(ROOT / f"outputs/docking/screening_87_ad4_dry/{sid}/seed-{sd}/poses.sdf") for sd in MATCHED_SEEDS]
    r_mols = [_load_top1_mol(ROOT / f"outputs/docking/screening_87_rxdock_dry/{sid}/seed-{sd}/poses.sdf") for sd in MATCHED_SEEDS]

    def _nine_pairs(mols_x: list[Chem.Mol], mols_y: list[Chem.Mol]) -> list[float]:
        vals: list[float] = []
        for mx in mols_x:
            for my in mols_y:
                vals.append(
                    float(
                        compute_receptor_frame_rmsd(mx, my, allow_protonation_mismatch=False)[
                            "rmsd_heavy_symmetry_angstrom"
                        ]
                    )
                )
        return vals

    va = _nine_pairs(v_mols, a_mols)
    vr = _nine_pairs(v_mols, r_mols)
    ar = _nine_pairs(a_mols, r_mols)
    all27 = np.asarray(va + vr + ar, dtype=float)
    q25, q75 = np.percentile(all27, [25.0, 75.0])
    return {
        "med_va": float(row.get("med_rmsd_vina_ad4_A") or statistics.median(va)),
        "med_vr": float(row.get("med_rmsd_vina_rxdock_A") or statistics.median(vr)),
        "med_ar": float(row.get("med_rmsd_ad4_rxdock_A") or statistics.median(ar)),
        "min27": float(np.min(all27)),
        "q25": float(q25),
        "q75": float(q75),
        "max27": float(np.max(all27)),
    }


def _text_color_for_rgba(rgba: tuple[float, float, float, float]) -> str:
    """Return crisp accessible text color (`white` or `#0F172A`) for a heatmap cell background."""
    r, g, b, _ = rgba
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.48 else "#0F172A"


def build_figure6(
    master_rows: list[dict[str, str]],
    plant_audit: dict[str, dict[str, str]],
) -> tuple[Path, Path]:
    """Compose Figure 6: cLogP vs TPSA, 3-pair/27-pair Cross-Engine Pose Agreement, and Split Absorption/Toxicity ADMET-AI."""
    fig = plt.figure(figsize=(15.6, 11.4))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.98, 1.04], hspace=0.33)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[0.94, 1.12], wspace=0.30)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], width_ratios=[1.05, 1.95], wspace=0.22)

    by_code = {r["code"]: r for r in master_rows}
    ref_row = by_code["PRA"]
    lib_rows = [r for r in master_rows if r["code"] != "PRA"]
    plant_db_rows = [r for r in lib_rows if _db_retrieval_tag(r, plant_audit) == "Plant-DB"]
    conn_rows = [r for r in lib_rows if _db_retrieval_tag(r, plant_audit) == "Conn.-only"]
    no_db_rows = [r for r in lib_rows if _db_retrieval_tag(r, plant_audit) == "No DB hit"]

    # Panel A — Lipophilicity vs Polar Surface Area (Objective DB Categories)
    ax_a = fig.add_subplot(top_gs[0, 0])
    ax_a.fill_between([-4.5, 5.0], -8.0, 140.0, color="#ECFDF5", alpha=0.55, zorder=0)
    ax_a.axvline(5.0, color="#64748B", ls="--", lw=1.0, label="Lipinski cLogP ≤ 5")
    ax_a.axhline(140.0, color="#64748B", ls=":", lw=1.1, label="Veber TPSA ≤ 140 Å²")
    ax_a.scatter(
        [float(r["clogp"]) for r in plant_db_rows],
        [float(r["tpsa"]) for r in plant_db_rows],
        color=OI["green"],
        s=42,
        edgecolor="#0F172A",
        lw=0.45,
        alpha=0.88,
        label=f"Plant-DB ({len(plant_db_rows)})",
    )
    ax_a.scatter(
        [float(r["clogp"]) for r in conn_rows],
        [float(r["tpsa"]) for r in conn_rows],
        color=OI["teal_blue"],
        marker="D",
        s=46,
        edgecolor="#0F172A",
        lw=0.55,
        alpha=0.92,
        zorder=4,
        label=f"Conn.-only ({len(conn_rows)})",
    )
    ax_a.scatter(
        [float(r["clogp"]) for r in no_db_rows],
        [float(r["tpsa"]) for r in no_db_rows],
        color=OI["vermilion"],
        marker="s",
        s=38,
        edgecolor="#0F172A",
        lw=0.45,
        alpha=0.82,
        label=f"No DB hit ({len(no_db_rows)})",
    )
    ax_a.scatter(
        [float(ref_row["clogp"])],
        [float(ref_row["tpsa"])],
        color=OI["orange"],
        marker="*",
        s=185,
        edgecolor="#0F172A",
        lw=0.8,
        zorder=6,
        label="Positive control PRA",
    )

    offsets_a = {
        "PRA": (-2.05, 29.0),
        "GLC": (-2.45, 14.0),
        "LRG": (0.95, 12.0),
        "VTE": (0.65, 24.0),
        "STI": (0.45, 19.0),
        "RHA": (-1.75, -15.0),
        "SQU": (-1.35, 16.0),
        "EPI": (2.65, -4.0),
    }
    for c, (dx, dy) in offsets_a.items():
        r = by_code[c]
        xx, yy = float(r["clogp"]), float(r["tpsa"])
        tag = "PRA (Ctrl)" if c == "PRA" else f"#{r['consensus_rank']} {c}"
        ax_a.annotate(
            tag,
            xy=(xx, yy),
            xytext=(xx + dx, yy + dy),
            fontsize=7.5,
            fontweight="bold",
            path_effects=HALO_SOFT,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65),
            zorder=7,
        )
    ax_a.set_xlim(-4.5, 11.8)
    ax_a.set_ylim(-8, 188)
    ax_a.set_xlabel("Crippen cLogP")
    ax_a.set_ylabel("Topological Polar Surface Area (Å²)")
    ax_a.set_title("Physicochemical Space Across the 86-Compound Library", loc="left", pad=8)
    ax_a.legend(
        loc="upper right",
        fontsize=7.0,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.52,
    )
    ax_a.grid(alpha=0.22)
    _panel_tag(ax_a, "A", x=-0.13, y=1.06)

    # Panel B — Cross-Engine Pose Agreement & Orientation Spread (3 Pairwise 9-Pair Medians + 27-Pair IQR/Min-Max!)
    ax_b = fig.add_subplot(top_gs[0, 1])
    conv_rows = [ref_row] + lib_rows[:10] + [by_code["TET"]]
    yb = np.arange(len(conv_rows))[::-1]
    ax_b.axvspan(0.0, 2.0, facecolor="#ECFDF5", alpha=0.62, zorder=0)
    ax_b.axvline(2.0, color=OI["green"], ls="--", lw=1.15, label="≤2.0 Å pose agreement")
    ax_b.axvline(8.0, color="#DC2626", ls=":", lw=1.15, alpha=0.80, label="≥8.0 Å head-to-tail flip")
    ax_b.axhline(yb[0] - 0.5, color="#94A3B8", lw=1.0, ls="--")

    max_rmsd_b = 13.5
    for idx, r in enumerate(conv_rows):
        yy = yb[idx]
        st = _compute_27pair_rmsd_stats(r)
        max_rmsd_b = max(max_rmsd_b, st["max27"])

        # 27-pair min-max whisker + IQR bar
        ax_b.plot(
            [st["min27"], st["max27"]],
            [yy, yy],
            color="#94A3B8",
            lw=1.25,
            zorder=1,
            label="27-pair min–max" if idx == 0 else "",
        )
        ax_b.plot([st["max27"], st["max27"]], [yy - 0.14, yy + 0.14], color="#94A3B8", lw=1.1, zorder=1)
        ax_b.plot(
            [st["q25"], st["q75"]],
            [yy, yy],
            color="#64748B",
            lw=4.8,
            alpha=0.45,
            solid_capstyle="butt",
            zorder=2,
            label="27-pair IQR" if idx == 0 else "",
        )
        # Annotated min27 marker + non-overlapping left text
        ax_b.scatter(
            [st["min27"]],
            [yy],
            facecolor="white",
            edgecolor=OI["green"],
            marker="d",
            lw=1.35,
            s=36,
            zorder=4,
            label="min27 (annotated)" if idx == 0 else "",
        )
        x_m = st["min27"] - 0.24
        if 1.88 <= x_m <= 2.72:
            x_m = 1.84
        ax_b.text(
            x_m,
            yy,
            f"{st['min27']:.2f}",
            ha="right",
            va="center",
            fontsize=6.7,
            fontweight="bold",
            color="#065F46",
            path_effects=HALO_SOFT,
            zorder=5,
        )

        # 3 pairwise 9-pair engine medians (staggered vertically if close so zero occlusion)
        pair_pts = [
            (st["med_va"], OI["blue"], "o", 46, "Vina–AD4 med (9)" if idx == 0 else ""),
            (st["med_vr"], OI["green"], "^", 50, "Vina–RxDock med (9)" if idx == 0 else ""),
            (st["med_ar"], OI["orange"], "s", 44, "AD4–RxDock med (9)" if idx == 0 else ""),
        ]
        y_offsets = [0.0, 0.0, 0.0]
        if abs(st["med_va"] - st["med_vr"]) < 0.45 or abs(st["med_va"] - st["med_ar"]) < 0.45 or abs(st["med_vr"] - st["med_ar"]) < 0.45:
            y_offsets = [0.15, -0.15, 0.0]
        for (val_m, col_m, mk_m, sz_m, lbl_m), y_off in zip(pair_pts, y_offsets):
            ax_b.scatter(
                [val_m],
                [yy + y_off],
                color=col_m,
                marker=mk_m,
                edgecolor="#0F172A",
                lw=0.65,
                s=sz_m,
                zorder=5,
                label=lbl_m,
            )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(
        [
            "Positive Control PRA (PB 3/3)"
            if r["code"] == "PRA"
            else f"#{r['consensus_rank']} {r['code']} (PB {r['posebusters_pass_count']}/3)"
            for r in conv_rows
        ],
        fontsize=8.0,
    )
    ax_b.set_xlim(-1.65, max(14.8, max_rmsd_b + 0.9))
    ax_b.set_ylim(-4.95, len(conv_rows) - 0.30)
    ax_b.set_xlabel("Cross-Engine Symmetry-Corrected Heavy-Atom RMSD (Å)")
    ax_b.set_title("Cross-Engine Pose Agreement & Orientation Spread", loc="left", pad=8)
    ax_b.legend(
        loc="lower right",
        ncol=2,
        fontsize=6.8,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.52,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    ax_b.grid(axis="x", alpha=0.22)
    _panel_tag(ax_b, "B", x=-0.27, y=1.06)

    # Panel C — Split ADMET-AI Sub-Heatmaps: Left = Oral Absorption (Blues/Teal), Right = Toxicity Liabilities (YlOrRd)
    hm_codes = ["PRA", "GLC", "SQU", "VTE", "RHA", "LRG", "STI", "TET", "EPI", "DBA"]
    hm_rows = [by_code[c] for c in hm_codes]
    abs_cols = [
        ("admet_hia", "Human Intestinal\nAbsorption (HIA)"),
        ("admet_bioavail", "Oral\nBioavailability"),
    ]
    tox_cols = [
        ("admet_herg", "hERG Block\nRisk"),
        ("admet_dili", "DILI\nRisk"),
        ("admet_ames", "AMES\nMutagenicity"),
        ("admet_clintox", "Clinical Toxicity\nRisk"),
    ]

    mat_abs = np.array([[float(r[ck]) for ck, _ in abs_cols] for r in hm_rows], dtype=float)
    mat_tox = np.array([[float(r[ck]) for ck, _ in tox_cols] for r in hm_rows], dtype=float)

    ax_c_abs = fig.add_subplot(bot_gs[0, 0])
    cmap_abs = plt.get_cmap("YlGnBu")
    im_abs = ax_c_abs.imshow(mat_abs, aspect="auto", cmap=cmap_abs, vmin=0.0, vmax=1.0)
    ax_c_abs.axhline(0.5, color="#0F172A", lw=2.0)
    for i in range(mat_abs.shape[0]):
        for j in range(mat_abs.shape[1]):
            v = mat_abs[i, j]
            tc = _text_color_for_rgba(cmap_abs(v))
            ax_c_abs.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc)

    ylabels_c = []
    for r in hm_rows:
        if r["code"] == "PRA":
            ylabels_c.append("Positive Control PRA  |  cLogP 4.6 · TPSA 123 · 1 Brenk")
        else:
            alerts_p = int(r["pains_alerts"])
            alerts_b = int(r["brenk_alerts"])
            if alerts_p + alerts_b == 0:
                a_str = "0 alerts"
            elif alerts_p > 0:
                a_str = f"{alerts_p} PAINS, {alerts_b} Brenk"
            else:
                a_str = f"{alerts_b} Brenk"
            db_tag = _db_retrieval_tag(r, plant_audit)
            ylabels_c.append(
                f"#{r['consensus_rank']} {r['code']} ({db_tag})  |  cLogP {float(r['clogp']):.1f} · TPSA {float(r['tpsa']):.0f} · {a_str}"
            )
    ax_c_abs.set_yticks(range(len(hm_rows)))
    ax_c_abs.set_yticklabels(ylabels_c, fontsize=8.0)
    for i, tick in enumerate(ax_c_abs.get_yticklabels()):
        if i == 0:
            tick.set_fontweight("bold")
            tick.set_color("#9A3412")
        else:
            db_tag = _db_retrieval_tag(hm_rows[i], plant_audit)
            if db_tag == "Plant-DB":
                tick.set_color("#065F46")
                tick.set_fontweight("bold")
            elif db_tag == "Conn.-only":
                tick.set_color("#0369A1")
                tick.set_fontweight("bold")
    ax_c_abs.set_xticks(range(len(abs_cols)))
    ax_c_abs.set_xticklabels([lbl for _, lbl in abs_cols], fontsize=8.4, fontweight="bold")
    cbar_abs = fig.colorbar(im_abs, ax=ax_c_abs, fraction=0.046, pad=0.03)
    cbar_abs.set_label("Absorption Prob.\n(Higher = Favorable)", fontsize=8.0, fontweight="bold")
    ax_c_abs.set_title("Predicted Oral Absorption (ADMET-AI)", loc="left", fontsize=9.8, pad=8)
    _panel_tag(ax_c_abs, "C", x=-0.62, y=1.08)

    ax_c_tox = fig.add_subplot(bot_gs[0, 1])
    cmap_tox = plt.get_cmap("YlOrRd")
    im_tox = ax_c_tox.imshow(mat_tox, aspect="auto", cmap=cmap_tox, vmin=0.0, vmax=1.0)
    ax_c_tox.axhline(0.5, color="#0F172A", lw=2.0)
    for i in range(mat_tox.shape[0]):
        for j in range(mat_tox.shape[1]):
            v = mat_tox[i, j]
            tc = _text_color_for_rgba(cmap_tox(v))
            ax_c_tox.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc)
    ax_c_tox.set_yticks([])
    ax_c_tox.set_xticks(range(len(tox_cols)))
    ax_c_tox.set_xticklabels([lbl for _, lbl in tox_cols], fontsize=8.4, fontweight="bold")
    cbar_tox = fig.colorbar(im_tox, ax=ax_c_tox, fraction=0.026, pad=0.02)
    cbar_tox.set_label("Toxicity Risk Prob.\n(Higher = Higher Risk)", fontsize=8.0, fontweight="bold")
    ax_c_tox.set_title("Predicted Toxicity Liabilities (ADMET-AI)", loc="left", fontsize=9.8, pad=8)

    return save_figure(fig, "fig6_druglikeness_pose_convergence_and_admet")


# =============================================================================
# SUPPLEMENTARY FIGURE S7 — Library Curation & Historical 2022 Thesis Parity
# =============================================================================
def build_figure_s7(
    master_rows: list[dict[str, str]],
    plant_audit: dict[str, dict[str, str]],
) -> tuple[Path, Path]:
    """Compose Supplementary Figure S7: Literature provenance, objective DB retrieval, and 2022 thesis score parity."""
    fig = plt.figure(figsize=(15.6, 10.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.48, hspace=0.34)

    # Panel A — Literature source breakdown with objective DB tags
    ax_a = fig.add_subplot(gs[0, 0])
    sources = [
        ("Yelliantty (2022) Table 1\nGC-MS", "Yelliantty_2022_Table1_GCMS"),
        ("Yelliantty (2022) Table 2\nHPLC-DAD-ESI-MS", "Yelliantty_2022_Table2_HPLC_DAD_ESI_MS"),
        ("Muñoz (2021) Table 5\nHS-GC-MS", "Munoz_2021_Table5_HS_GCMS"),
        ("Positive Control\nPranlukast (KNT)", "reference_clinical_control"),
    ]
    y_pos = np.arange(len(sources))[::-1]
    pdb_c = [sum(1 for r in master_rows if r["literature_source"] == k and _db_retrieval_tag(r, plant_audit) == "Plant-DB") for _, k in sources]
    con_c = [sum(1 for r in master_rows if r["literature_source"] == k and _db_retrieval_tag(r, plant_audit) == "Conn.-only") for _, k in sources]
    no_c = [sum(1 for r in master_rows if r["literature_source"] == k and _db_retrieval_tag(r, plant_audit) == "No DB hit") for _, k in sources]
    ref_c = [sum(1 for r in master_rows if r["literature_source"] == k and _db_retrieval_tag(r, plant_audit) == "Reference") for _, k in sources]

    ax_a.barh(y_pos, pdb_c, color=OI["green"], edgecolor="#0F172A", lw=0.6, height=0.58, label=f"Plant-DB ({sum(pdb_c)})")
    ax_a.barh(y_pos, con_c, left=pdb_c, color=OI["teal_blue"], hatch="//", edgecolor="#0F172A", lw=0.6, height=0.58, label=f"Conn.-only ({sum(con_c)})")
    left_no = np.add(pdb_c, con_c)
    ax_a.barh(y_pos, no_c, left=left_no, color=OI["vermilion"], edgecolor="#0F172A", lw=0.6, height=0.58, label=f"No DB hit ({sum(no_c)})")
    left_ref = np.add(left_no, no_c)
    ax_a.barh(y_pos, ref_c, left=left_ref, color=OI["orange"], edgecolor="#0F172A", lw=0.6, height=0.58, label=f"Positive control PRA ({sum(ref_c)})")

    for idx, (pc_v, cc_v, nc_v, rc_v) in enumerate(zip(pdb_c, con_c, no_c, ref_c)):
        tot = pc_v + cc_v + nc_v + rc_v
        if rc_v:
            lbl = f"{tot} (Control)"
        elif cc_v:
            lbl = f"{tot} ({pc_v} Plant-DB / {cc_v} Conn. / {nc_v} No)"
        else:
            lbl = f"{tot} ({pc_v} Plant-DB / {nc_v} No)"
        ax_a.text(tot + 0.8, y_pos[idx], lbl, va="center", fontsize=7.6, fontweight="bold")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([s[0] for s in sources], fontsize=8.3)
    ax_a.set_xlim(0, 68)
    ax_a.set_xlabel("Number of Entries (N = 87)")
    ax_a.set_title("Primary-Literature Source & NP-Database Retrieval", loc="left", pad=8)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.52, fontsize=7.5)
    ax_a.grid(axis="x", alpha=0.22)
    _panel_tag(ax_a, "A", x=-0.26, y=1.07)

    # Panel B — Vina parity (excluding PYR +6.20 sign typo)
    ax_b = fig.add_subplot(gs[0, 1])
    non_pyr = [r for r in master_rows if r["code"] != "PYR"]
    lib_non_pyr = [r for r in non_pyr if r["code"] != "PRA"]
    rho_v = float(
        stats.spearmanr(
            [float(r["vina_score_kcal_mol"]) for r in lib_non_pyr],
            [float(r["thesis_2022_vina_kcal_mol"]) for r in lib_non_pyr],
        ).statistic
    )
    for r in non_pyr:
        x, y = float(r["vina_score_kcal_mol"]), float(r["thesis_2022_vina_kcal_mol"])
        db_tag = _db_retrieval_tag(r, plant_audit)
        col, mk = _db_style(db_tag)
        sz = 165 if r["code"] == "PRA" else 42
        ax_b.scatter([x], [y], color=col, marker=mk, s=sz, edgecolor="#0F172A", lw=0.5, alpha=0.90, zorder=5 if r["code"] == "PRA" else 3)
    ax_b.plot([-13.2, -4.5], [-13.2, -4.5], color="#94A3B8", ls="--", lw=1.0)
    ax_b.text(
        0.04,
        0.94,
        f"Library Spearman ρ = {rho_v:.3f}\n(N = 85, excl. PYR +6.20 typo)",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9, alpha=0.95),
    )
    ax_b.set_xlim(-13.2, -4.4)
    ax_b.set_ylim(-12.4, -4.4)
    ax_b.set_xlabel("Refined pH 7.4 AutoDock Vina (kcal/mol)")
    ax_b.set_ylabel("2022 Thesis AutoDock Vina (kcal/mol)")
    ax_b.set_title("AutoDock Vina Parity vs. 2022 Thesis", loc="left", pad=8)
    ax_b.grid(alpha=0.22)
    _panel_tag(ax_b, "B", x=-0.14, y=1.07)

    # Panel C — AutoDock4 parity
    ax_c = fig.add_subplot(gs[1, 0])
    lib_all = [r for r in master_rows if r["code"] != "PRA"]
    rho_a = float(
        stats.spearmanr(
            [float(r["ad4_score_kcal_mol"]) for r in lib_all],
            [float(r["thesis_2022_ad4_kcal_mol"]) for r in lib_all],
        ).statistic
    )
    for r in master_rows:
        x, y = float(r["ad4_score_kcal_mol"]), float(r["thesis_2022_ad4_kcal_mol"])
        db_tag = _db_retrieval_tag(r, plant_audit)
        col, mk = _db_style(db_tag)
        sz = 165 if r["code"] == "PRA" else 42
        ax_c.scatter([x], [y], color=col, marker=mk, s=sz, edgecolor="#0F172A", lw=0.5, alpha=0.90, zorder=5 if r["code"] == "PRA" else 3)
    ax_c.plot([-14.5, -3.5], [-14.5, -3.5], color="#94A3B8", ls="--", lw=1.0)
    ax_c.text(
        0.04,
        0.94,
        f"Library Spearman ρ = {rho_a:.3f}\n(N = 86)",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9, alpha=0.95),
    )
    ax_c.set_xlim(-14.2, -3.5)
    ax_c.set_ylim(-14.5, -3.5)
    ax_c.set_xlabel("Refined pH 7.4 AutoDock4 Maps (kcal/mol)")
    ax_c.set_ylabel("2022 Thesis AutoDock4 (kcal/mol)")
    ax_c.set_title("AutoDock4 Parity vs. 2022 Thesis", loc="left", pad=8)
    ax_c.grid(alpha=0.22)
    _panel_tag(ax_c, "C", x=-0.14, y=1.07)

    # Panel D — Chemical & Stereochemical Curation Audit Counts
    ax_d = fig.add_subplot(gs[1, 1])
    audit = json.loads((ROOT / "records/curation/compound_library.json").read_text(encoding="utf-8"))
    counts = audit["counts"]
    n_no_db = sum(1 for r in master_rows if _db_retrieval_tag(r, plant_audit) == "No DB hit")
    items = [
        ("No Viridiplantae match in NP DBs", n_no_db, OI["vermilion"]),
        ("Ionizable at physiological pH 7.4", int(counts["ionizable_ph7_4_likely_entries"]), OI["blue"]),
        ("Appendix A unassigned chiral centers", int(counts["unassigned_tetrahedral_center_entries"]), "#CC79A7"),
        ("CID vs. thesis name review items", int(counts["cid_name_review_entries"]), OI["orange"]),
        ("Unassigned E/Z double bonds", int(counts["unassigned_double_bond_entries"]), "#334155"),
        ("Non-CHONS elements (P, I, Cl)", int(counts["unusual_element_entries"]), "#64748B"),
        ("RDKit parse / MMFF94 / salt errors", 0, OI["green"]),
    ]
    yd = np.arange(len(items))[::-1]
    ax_d.barh(yd, [x[1] for x in items], color=[x[2] for x in items], edgecolor="#0F172A", lw=0.6, height=0.60)
    for idx, (_, val, _) in enumerate(items):
        ax_d.text(val + 0.7, yd[idx], f"{val} / 87", va="center", fontsize=8.2, fontweight="bold")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in items], fontsize=8.1)
    ax_d.set_xlim(0, 42)
    ax_d.set_xlabel("Number of Entries (out of 87)")
    ax_d.set_title("Chemical & Stereochemical Audit Summary", loc="left", pad=8)
    ax_d.grid(axis="x", alpha=0.22)
    _panel_tag(ax_d, "D", x=-0.38, y=1.07)

    return save_figure(fig, "figS7_library_curation_and_thesis_parity", supplementary=True)


# =============================================================================
# SUPPLEMENTARY FIGURE S8 — Additional Top-6 Plant Scaffolds (3D + 2D Maps)
# =============================================================================
def build_figure_s8(
    master_rows: list[dict[str, str]],
    plant_audit: dict[str, dict[str, str]],
    anchors: dict[str, Any],
) -> tuple[Path, Path]:
    """Compose Supplementary Figure S8: Paired 3D + 2D Predicted Contacts (Selected Pose) for SQU, RHA, and STI."""
    by_code = {r["code"]: r for r in master_rows}
    dry_feat = extract_receptor_features(ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdb")
    wat_feat = extract_receptor_features(ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb")

    fig = plt.figure(figsize=(15.2, 15.0))
    gs = gridspec.GridSpec(3, 2, figure=fig, wspace=0.08, hspace=0.25)

    rows_cfg = [
        (
            ("A", "B"),
            "fS8_a_bind_SQU",
            "Squalene",
            "SQU",
            6,
            {
                "Tyr104": (215, 95),
                "Tyr108": (-195, 55),
                "Phe158": (245, -195),
                "Leu189": (-185, -95),
                "Leu257": (10, -125),
                "Leu281": (145, 125),
            },
            {},
        ),
        (
            ("C", "D"),
            "fS8_b_bind_RHA",
            "β-Sitosterol / Rhamnol",
            "RHA",
            6,
            {
                "Thr100": (155, 105),
                "Phe158": (255, -195),
                "Val186": (15, -125),
                "Leu189": (-195, -65),
                "Arg253": (-205, 95),
                "Val277": (195, 35),
            },
            {},
        ),
        (
            ("E", "F"),
            "fS8_c_bind_STI",
            "Stigmasterol",
            "STI",
            6,
            {
                "Gln252": (-135, 215),
                "Arg253": (-215, 75),
                "Phe158": (255, -195),
                "Val186": (15, -125),
                "Leu189": (-195, -65),
                "Val277": (215, 45),
            },
            {"d_gln252": (235, -25)},
        ),
    ]

    for r_idx, (ltrs, pkey, dname, code, m_hyd, r_h, d_h) in enumerate(rows_cfg):
        _render_paired_3d_2d_panel_row(
            fig,
            gs,
            r_idx,
            ltrs,
            pkey,
            dname,
            by_code[code],
            plant_audit,
            anchors,
            dry_feat,
            wat_feat,
            max_hydro=m_hyd,
            res_hints=r_h,
            dist_hints=d_h,
        )

    fig.legend(
        handles=_shared_interaction_legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, -0.015),
        fontsize=8.6,
    )
    return save_figure(fig, "figS8_additional_candidate_binding_modes", supplementary=True)


def cleanup_superseded_figures() -> None:
    """Remove superseded 9-figure stems so `outputs/figures/` holds strictly Figures 1-6."""
    superseded_stems = (
        "fig2_library_curation_and_thesis_parity",
        "fig3_multimethod_redocking_poses_3d",
        "fig4_redocking_and_human_cyslt1r_enrichment",
        "fig5_consensus_screening_and_benchmark_calibration",
        "fig6_candidate_binding_modes_3d",
        "fig7_pose_uncertainty_interactions_and_waters",
        "fig8_water_bridges_and_2d_pharmacophores",
        "fig9_druglikeness_alerts_and_admet_triage",
    )
    for stem in superseded_stems:
        for p in (FIG_DIR / f"{stem}.png", PDF_DIR / f"{stem}.pdf"):
            if p.exists():
                p.unlink()


def main() -> None:
    """Build all 6 main study figures and Supplementary Figures S7-S8."""
    configure_style()
    cleanup_superseded_figures()
    master_rows, master_json, plant_audit = _load_master()
    anchors = _load_anchors()

    outputs = [
        build_figure1(anchors),
        build_figure2(master_json, anchors),
        build_figure3(master_rows, plant_audit),
        build_figure4(master_rows, plant_audit, anchors),
        build_figure5(master_rows, plant_audit, anchors),
        build_figure6(master_rows, plant_audit),
        build_figure_s7(master_rows, plant_audit),
        build_figure_s8(master_rows, plant_audit, anchors),
    ]
    for png_p, pdf_p in outputs:
        print(f"Wrote {png_p.relative_to(ROOT)} and {pdf_p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
