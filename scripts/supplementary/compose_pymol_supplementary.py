"""Compose camera-ready Figure S2 (upgraded PyMOL) and Figure S6 (3D collision erratum) with vector callouts."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "outputs/figures/supplementary"
PANEL_DIR = OUT_DIR / "pymol_panels"
ANCHOR_JSON = OUT_DIR / "pymol_anchors.json"
PDF_DIR = OUT_DIR / "pdf"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "legend.fontsize": 8.6,
        "legend.borderpad": 0.52,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = PDF_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size} bytes) and {pdf_path}")


def _place_panel(ax: plt.Axes, img_path: Path, letter: str, title: str, subtitle: str) -> None:
    img = Image.open(img_path)
    ax.imshow(img)
    ax.set_xlim(0, img.width)
    ax.set_ylim(img.height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(1.1)
    ax.text(0.012, 1.035, letter, transform=ax.transAxes, fontsize=14.5, fontweight="bold", color="#111827", va="bottom", ha="left")
    ax.text(0.075, 1.062, title, transform=ax.transAxes, fontsize=10.8, fontweight="bold", color="#111827", va="bottom", ha="left")
    ax.text(0.075, 1.015, subtitle, transform=ax.transAxes, fontsize=8.6, color="#4B5563", va="bottom", ha="left")


def _callout(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float] | list[float],
    xytext: tuple[float, float],
    fc: str = "white",
    ec: str = "#94A3B8",
    tc: str = "#111827",
    arrow_color: str | None = None,
    fontsize: float = 6.9,
    ha: str = "center",
) -> None:
    ax.annotate(
        text,
        xy=(xy[0], xy[1]),
        xytext=xytext,
        fontsize=fontsize,
        fontweight="bold",
        color=tc,
        ha=ha,
        va="center",
        arrowprops=dict(
            arrowstyle="-|>",
            color=arrow_color or ec,
            lw=0.85,
            shrinkA=1.5,
            shrinkB=2.5,
            mutation_scale=7.5,
        ),
        bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.28", fc=fc, ec=ec, lw=0.90, alpha=0.96),
        zorder=10,
    )


def _resolve_axis_callouts(ax: plt.Axes) -> None:
    """Enforce zero pairwise overlap and strict frame margins across all callout pills on `ax`."""
    anns = [
        txt
        for txt in ax.texts
        if isinstance(txt, mpl.text.Annotation) and txt.get_bbox_patch() is not None
    ]
    if not anns:
        return

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_data = ax.transData.inverted()
    p0_d = inv_data.transform((0.0, 0.0))
    p1_d = inv_data.transform((1.0, 1.0))
    dx_per_px = abs(float(p1_d[0] - p0_d[0]))
    dy_per_px = abs(float(p1_d[1] - p0_d[1]))
    pt_to_px = float(fig.dpi) / 72.0

    xlim_ax = ax.get_xlim()
    ylim_ax = ax.get_ylim()
    panel_w = max(float(xlim_ax[0]), float(xlim_ax[1]))
    panel_h = max(float(ylim_ax[0]), float(ylim_ax[1]))

    boxes: list[dict[str, object]] = []
    for ann in anns:
        patch = ann.get_bbox_patch()
        ext = patch.get_window_extent(renderer)
        stroke_px = 0.65 * float(patch.get_linewidth()) * pt_to_px
        db = inv_data.transform_bbox(ext)
        pos = np.asarray(ann.get_position(), dtype=float)
        boxes.append(
            {
                "ann": ann,
                "pos": pos,
                "hw": 0.5 * abs(float(db.x1 - db.x0)) + stroke_px * dx_per_px,
                "hh": 0.5 * abs(float(db.y1 - db.y0)) + stroke_px * dy_per_px,
            }
        )

    gap_x = max(30.0, 5.5 * pt_to_px * dx_per_px)
    gap_y = max(26.0, 5.0 * pt_to_px * dy_per_px)
    edge_x = max(28.0, 9.5 * pt_to_px * dx_per_px)
    edge_top = max(28.0, 9.5 * pt_to_px * dy_per_px)
    edge_bot = max(78.0, 12.0 * pt_to_px * dy_per_px)

    for _ in range(220):
        moved = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                pi = boxes[i]["pos"]
                pj = boxes[j]["pos"]
                hwi, hhi = float(boxes[i]["hw"]), float(boxes[i]["hh"])
                hwj, hhj = float(boxes[j]["hw"]), float(boxes[j]["hh"])
                dx_ij = float(pi[0] - pj[0])
                dy_ij = float(pi[1] - pj[1])
                ov_x = (hwi + hwj + gap_x) - abs(dx_ij)
                ov_y = (hhi + hhj + gap_y) - abs(dy_ij)
                if ov_x > 0.0 and ov_y > 0.0:
                    moved = True
                    if ov_x < ov_y:
                        sgn = 1.0 if (dx_ij > 0.0 or (dx_ij == 0.0 and i < j)) else -1.0
                        pi[0] += sgn * (ov_x * 0.52 + 1.0)
                        pj[0] -= sgn * (ov_x * 0.52 + 1.0)
                    else:
                        sgn = 1.0 if (dy_ij > 0.0 or (dy_ij == 0.0 and i < j)) else -1.0
                        pi[1] += sgn * (ov_y * 0.52 + 1.0)
                        pj[1] -= sgn * (ov_y * 0.52 + 1.0)

        for b in boxes:
            pos = b["pos"]
            hw, hh = float(b["hw"]), float(b["hh"])
            x_lo = edge_x + hw
            x_hi = panel_w - edge_x - hw
            y_lo = edge_top + hh
            y_hi = panel_h - edge_bot - hh
            pos[0] = float(np.clip(pos[0], x_lo, max(x_lo, x_hi)))
            pos[1] = float(np.clip(pos[1], y_lo, max(y_lo, y_hi)))

        if not moved:
            break

    for b in boxes:
        ann = b["ann"]
        pos = b["pos"]
        ann.set_position((float(pos[0]), float(pos[1])))


def build_fig2_pymol(anchors: dict) -> None:
    """Compose Supplementary Figure S2 from ray-traced PyMOL panels and vector callouts.

    Args:
        anchors: Input `anchors` value.
    """
    fig = plt.figure(figsize=(16.5, 6.5))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.055, left=0.02, right=0.98, top=0.80, bottom=0.15)

    # Panel A: 6RZ4 7-TM Architecture & Grid Box
    ax_a = fig.add_subplot(gs[0, 0])
    _place_panel(ax_a, PANEL_DIR / "panel_2a_6rz4_overview.png", "A", "6RZ4 7-TM Architecture & Grid Box", "30×30×30 Å box; all 4 termini outside")
    pa = anchors["panel_2a"]
    _callout(ax_a, "A:SER11 (N)", pa["A:SER11 (N)"], (1600, 115), fc="#F0F9FF", ec="#38BDF8", tc="#0C4A6E")
    _callout(ax_a, "A:CYS14–B:267", pa["Disulfide\nA:CYS14–B:267"], (1640, 290), fc="#FEFCE8", ec="#D9A621", tc="#854D0E")
    _callout(ax_a, "A:CYS96–173", pa["Disulfide\nA:CYS96–173"], (290, 360), fc="#FEFCE8", ec="#D9A621", tc="#854D0E")
    _callout(ax_a, "KNT + 30×30×30 Å box", pa["KNT + 30×30×30 Å\nVina box"], (1620, 580), fc="#FFF7ED", ec="#D55E00", tc="#9A3412")
    _callout(ax_a, "Na+ site\nA:ASH69 / B:ASP291", pa["Na+ site\nA:ASH69 / B:ASP291"], (280, 860), fc="#FAF5FF", ec="#8C4DBD", tc="#581C87")
    _callout(ax_a, "B:GLY300 (C)", pa["B:GLY300 (C)"], (270, 1240), fc="#F0F9FF", ec="#38BDF8", tc="#0C4A6E")
    _callout(ax_a, "B:LEU225 (N)", pa["B:LEU225 (N)"], (470, 1450), fc="#F0F9FF", ec="#38BDF8", tc="#0C4A6E")
    _callout(ax_a, "A:LYS222 (C)", pa["A:LYS222 (C)"], (1665, 1450), fc="#F0F9FF", ec="#38BDF8", tc="#0C4A6E")
    _resolve_axis_callouts(ax_a)

    # Panel B: Orthosteric Pocket (Dry Primary, 5 Seeds)
    ax_b = fig.add_subplot(gs[0, 1])
    _place_panel(ax_b, PANEL_DIR / "panel_2b_dry_pocket_overlay.png", "B", "Orthosteric Pocket (Dry Primary, 5 Seeds)", "Top-1 PRA(-1) RMSD 0.71–0.89 Å vs KNT")
    pb = anchors["panel_2b"]
    _callout(ax_b, "B:HIS256", pb["B:HIS256"], (210, 380))
    _callout(ax_b, "A:GLU175", pb["A:GLU175"], (190, 740))
    _callout(ax_b, "B:ARG253", pb["B:ARG253"], (680, 210))
    _callout(ax_b, "A:PHE158", pb["A:PHE158"], (1230, 210))
    _callout(ax_b, "A:TYR108", pb["A:TYR108"], (1735, 420))
    _callout(ax_b, "B:TYR249", pb["B:TYR249"], (1735, 1110))
    _callout(ax_b, "A:TYR104", pb["A:TYR104"], (1715, 1280))
    _callout(ax_b, "A:PHE174", pb["A:PHE174"], (235, 1300))
    _callout(ax_b, "A:ARG79", pb["A:ARG79"], (530, 1455))
    _callout(ax_b, "A:LEU103*", pb["A:LEU103*"], (985, 1455), fc="#ECFDF5", ec="#10B981", tc="#065F46")
    _callout(ax_b, "A:THR100", pb["A:THR100"], (1460, 1455))
    _resolve_axis_callouts(ax_b)

    # Panel C: Bridging Waters W:2106 & W:2111 Network
    ax_c = fig.add_subplot(gs[0, 2])
    _place_panel(ax_c, PANEL_DIR / "panel_2c_water_bridge_network.png", "C", "Bridging Waters W:2106 & W:2111 Network", "Top-1 +Waters PRA(-1) RMSD 0.71–0.82 Å")
    pc = anchors["panel_2c"]
    _callout(ax_c, "A:ARG79", pc["A:ARG79"], (215, 370))
    _callout(ax_c, "A:THR100.O", pc["A:THR100.O"], (230, 1165))
    _callout(ax_c, "HOH W:2106", pc["HOH W:2106"], (520, 1295), fc="#E0F2FE", ec="#0284C7", tc="#075985")
    _callout(ax_c, "A:TYR104", pc["A:TYR104"], (660, 240))
    _callout(ax_c, "HOH W:2111", pc["HOH W:2111"], (1655, 895), fc="#E0F2FE", ec="#0284C7", tc="#075985")
    _callout(ax_c, "B:TYR249", pc["B:TYR249"], (790, 1455))
    _callout(ax_c, "B:ARG253", pc["B:ARG253"], (1675, 1445))

    dist_pos = {
        "d_w2106_arg": (455, 555),
        "d_w2106_thr": (265, 935),
        "d_w2106_n2": (720, 995),
        "d_w2111_n1": (855, 1185),
        "d_w2111_o2": (1325, 290),
        "d_w2111_tyr": (1625, 1155),
    }
    for key, pos in dist_pos.items():
        lbl, mid = pc[key]
        _callout(ax_c, lbl, mid, pos, fc="#FFFFFF", ec="#0284C7", tc="#0369A1", fontsize=6.4)
    _resolve_axis_callouts(ax_c)

    legend_items = [
        mpatches.Patch(fc="#4A7DB3", ec="none", label="Chain A (CysLT1R)"),
        mpatches.Patch(fc="#29998F", ec="none", label="Chain B (fusion)"),
        Line2D([0], [0], color="#D9A621", lw=2.8, label="Disulfides"),
        Line2D([0], [0], color="#8C4DBD", lw=2.8, label="Na+ site A:ASH69 / B:ASP291"),
        Line2D([0], [0], color="#D55E00", lw=2.2, label="30×30×30 Å Vina box"),
        Line2D([0], [0], color="#29303D", lw=3.0, label="Crystal KNT (6RZ4)"),
        Line2D([0], [0], color="#0072B2", lw=2.4, label="Dry PRA(-1) 5 seeds"),
        Line2D([0], [0], color="#009E73", lw=2.4, label="+Waters PRA(-1) 5 seeds"),
        Line2D([0], [0], color="#19B27A", lw=2.6, label="A:LEU103* (kept rotamer)"),
        Line2D([0], [0], marker="o", color="#0585D9", markerfacecolor="#0585D9", markeredgecolor="black", ms=6.5, lw=1.2, ls="--", label="HOH W:2106 / W:2111 & H-bonds"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=5,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        columnspacing=1.2,
        handlelength=1.8,
        fontsize=8.3,
    )
    fig.suptitle(
        "Figure S2 | PyMOL 3.1.0 Ray-Traced Views of Prepared 6RZ4 Construct, Orthosteric Redocking & Water Bridges",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    _save(fig, "figS2_pocket_3d_redocking")


def build_fig6_erratum_3d(anchors: dict) -> None:
    """Compose Supplementary Figure S6 comparing retracted v1* and hardened v2 sidechains.

    Args:
        anchors: Input `anchors` value.
    """
    fig = plt.figure(figsize=(16.5, 6.2))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.055, left=0.02, right=0.98, top=0.80, bottom=0.14)

    # Panel A: B:LYS265 vs B:PHE259
    ax_a = fig.add_subplot(gs[0, 0])
    _place_panel(ax_a, PANEL_DIR / "panel_6a_erratum_lys265.png", "A", "B:LYS265 vs B:PHE259 Ring", "Shortest rebuilt dist: 1.097 Å (v1*) → 2.938 Å (v2)")
    p6a = anchors["panel_6a"]
    _callout(ax_a, "B:PHE259 ring", p6a["B:PHE259 ring"], (420, 320))
    _callout(ax_a, "B:LYS265 (v1* NZ)", p6a["B:LYS265 (v1* NZ)"], (380, 1220), fc="#FFF7ED", ec="#D55E00", tc="#9A3412")
    _callout(ax_a, p6a["v1_dash"][0], p6a["v1_dash"][1], (380, 820), fc="#FEF2F2", ec="#DC2626", tc="#991B1B")
    _callout(ax_a, "B:LYS265.O", p6a["B:LYS265.O"], (1660, 420))
    _callout(ax_a, p6a["v2_dash"][0], p6a["v2_dash"][1], (1680, 780), fc="#ECFDF5", ec="#059669", tc="#065F46")
    _callout(ax_a, "B:LYS265 (v2 NZ)", p6a["B:LYS265 (v2 NZ)"], (1650, 1320), fc="#ECFDF5", ec="#009E73", tc="#065F46")
    _resolve_axis_callouts(ax_a)

    # Panel B: A:GLN59 vs A:SER56 / A:LYS54.O
    ax_b = fig.add_subplot(gs[0, 1])
    _place_panel(ax_b, PANEL_DIR / "panel_6b_erratum_gln59.png", "B", "A:GLN59 vs A:SER56 / A:LYS54.O", "Shortest rebuilt dist: 1.535 Å (v1*) → 2.583 Å (v2)")
    p6b = anchors["panel_6b"]
    _callout(ax_b, p6b["v2_dash"][0], p6b["v2_dash"][1], (520, 380), fc="#ECFDF5", ec="#059669", tc="#065F46")
    _callout(ax_b, "A:LYS54.O", p6b["A:LYS54.O"], (320, 680))
    _callout(ax_b, "A:GLN59 (v2)", p6b["A:GLN59 (v2)"], (1380, 380), fc="#ECFDF5", ec="#009E73", tc="#065F46")
    _callout(ax_b, "A:GLN59 (v1* OE1)", p6b["A:GLN59 (v1* OE1)"], (1665, 790), fc="#FFF7ED", ec="#D55E00", tc="#9A3412")
    _callout(ax_b, p6b["v1_dash"][0], p6b["v1_dash"][1], (1570, 1080), fc="#FEF2F2", ec="#DC2626", tc="#991B1B")
    _callout(ax_b, "A:SER56", p6b["A:SER56"], (740, 1280))
    _resolve_axis_callouts(ax_b)

    # Panel C: A:LYS183 vs B:LEU260
    ax_c = fig.add_subplot(gs[0, 2])
    _place_panel(ax_c, PANEL_DIR / "panel_6c_erratum_lys183.png", "C", "A:LYS183 vs B:LEU260 (Pocket-Adj.)", "Shortest rebuilt dist: 1.536 Å (v1*) → 3.212 Å (v2)")
    p6c = anchors["panel_6c"]
    _callout(ax_c, "Crystal KNT (6.29 Å)", p6c["Crystal KNT (6.29 Å)"], (375, 680), fc="#F8FAFC", ec="#475569", tc="#1E293B")
    _callout(ax_c, "B:LEU260", p6c["B:LEU260"], (1640, 420))
    _callout(ax_c, "A:LYS183 (v1* NZ)", p6c["A:LYS183 (v1* NZ)"], (840, 520), fc="#FFF7ED", ec="#D55E00", tc="#9A3412")
    _callout(ax_c, p6c["v1_dash"][0], p6c["v1_dash"][1], (1650, 740), fc="#FEF2F2", ec="#DC2626", tc="#991B1B")
    _callout(ax_c, "B:LEU260.O", p6c["B:LEU260.O"], (1690, 1040))
    _callout(ax_c, p6c["v2_dash"][0], p6c["v2_dash"][1], (1550, 1340), fc="#ECFDF5", ec="#059669", tc="#065F46")
    _callout(ax_c, "A:LYS183 (v2 NZ)", p6c["A:LYS183 (v2 NZ)"], (660, 1340), fc="#ECFDF5", ec="#009E73", tc="#065F46")
    _resolve_axis_callouts(ax_c)

    legend_items = [
        Line2D([0], [0], color="#D55E00", lw=3.0, label="Retracted v1* sidechain (steric collision)"),
        Line2D([0], [0], color="#009E73", lw=3.2, label="Hardened v2 sidechain (clash-free ≥ 2.50 Å)"),
        Line2D([0], [0], color="#64748B", lw=2.6, label="Experimental neighbor sidechains / backbone"),
        Line2D([0], [0], color="#D12129", lw=1.8, ls="--", label="v1* collision distance (< 1.8 Å)"),
        Line2D([0], [0], color="#0A945C", lw=1.8, ls="--", label="v2 shortest rebuilt clearance (≥ 2.58 Å)"),
        Line2D([0], [0], color="#29303D", lw=2.4, alpha=0.65, label="Crystal KNT (6.29 Å pocket context in C)"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        columnspacing=1.6,
        handlelength=2.0,
        fontsize=8.5,
    )
    fig.suptitle(
        "Figure S6 | 3D Structural Inspection of the Rebuilt-Sidechain Collision Erratum (Retracted v1* vs Hardened v2)",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    _save(fig, "figS6_erratum_3d_pymol")


if __name__ == "__main__":
    anchors = json.loads(ANCHOR_JSON.read_text())
    build_fig2_pymol(anchors)
    build_fig6_erratum_3d(anchors)
