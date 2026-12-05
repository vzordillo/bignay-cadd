"""Generate camera-ready 300 DPI PNG + vector PDF supplementary figures (S1–S5)."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import deque
from pathlib import Path
import sys

import gemmi
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "outputs/figures/supplementary"
PDF_DIR = OUT_DIR / "pdf"
sys.path.insert(0, str(REPO_ROOT / "src"))

from bignay_cadd.structure_qc import check_heavy_atom_contacts, parse_pdb_atoms, parse_sdf_heavy_atoms
from bignay_cadd.validation import _element_connectivity_mol

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "charcoal": "#1F2933",
    "slate": "#52606D",
    "light_slate": "#CBD2D9",
    "bg_soft": "#F8FAFC",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "semibold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "legend.borderpad": 0.52,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = PDF_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {png_path.name} and pdf/{pdf_path.name}")


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.09, y: float = 1.05) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        color="#111827",
        va="bottom",
        ha="left",
    )


def _render_rdkit_png(
    smiles: str,
    width: int = 620,
    height: int = 420,
    highlight_smarts: list[str] | None = None,
    highlight_color: tuple[float, float, float] = (0.0, 0.45, 0.70),
) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    hl_atoms: list[int] = []
    hl_bonds: list[int] = []
    if highlight_smarts:
        aset: set[int] = set()
        for sma in highlight_smarts:
            pat = Chem.MolFromSmarts(sma)
            if pat:
                for match in mol.GetSubstructMatches(pat):
                    aset.update(match)
        hl_atoms = sorted(aset)
        for bond in mol.GetBonds():
            if bond.GetBeginAtomIdx() in aset and bond.GetEndAtomIdx() in aset:
                hl_bonds.append(bond.GetIdx())
    mol = rdMolDraw2D.PrepareMolForDrawing(mol)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 2.2
    opts.multipleBondOffset = 0.16
    opts.padding = 0.125
    opts.baseFontSize = 0.68
    atom_colors = {idx: highlight_color for idx in hl_atoms}
    bond_colors = {idx: highlight_color for idx in hl_bonds}
    drawer.DrawMolecule(
        mol,
        highlightAtoms=hl_atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=hl_bonds,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))


# ==============================================================================
# FIGURE 1: M02 Receptor Repair Progression, Collision Erratum & PROPKA Audit
# ==============================================================================
def build_fig1_receptor_qc() -> None:
    """Render Supplementary Figure S1 covering receptor QC progression and PROPKA audit."""
    all98 = json.loads((REPO_ROOT / "records/validation/receptor_6rz4_all98_qc.json").read_text())
    v1_rec = json.loads((REPO_ROOT / "records/validation/receptor_6rz4_rebuilt_v1_qc.json").read_text())
    v2_rec = json.loads((REPO_ROOT / "records/validation/receptor_6rz4_rebuilt_v2_qc.json").read_text())
    prot_rec = json.loads((REPO_ROOT / "records/validation/receptor_6rz4_protonated_qc.json").read_text())
    propka = json.loads((REPO_ROOT / "outputs/receptor_prep/propka-audit-001/propka_summary.json").read_text())

    stages = [
        ("Rejected\ndraft", all98["runs"]["rejected-draft"]["metrics"]),
        ("MODELLER\nlocal", all98["runs"]["modeller-candidate"]["metrics"]),
        ("MODELLER\nall-98", all98["runs"]["modeller-all98-001"]["metrics"]),
        ("Retracted\nv1*", v1_rec["metrics"]),
        ("Hardened\nv2", v2_rec["metrics"]),
        ("Protonated\ndry", prot_rec["models"]["dry"]["metrics"]),
        ("Protonated\nwaters", prot_rec["models"]["waters"]["metrics"]),
    ]
    labels = [s[0] for s in stages]
    clashscores = [s[1]["clashscore"] for s in stages]
    mpscores = [s[1]["molprobity_score"] for s in stages]

    # Exact shortest heavy-atom distances for v1 vs v2 colliding residues
    prep = json.loads((REPO_ROOT / "records/validation/receptor_6rz4_repair_draft.json").read_text())
    added = {
        (r["working_chain"], r["residue"].split(":")[1], an)
        for r in prep["repair_proposal"]["missing_heavy_atoms"]
        for an in r["atoms"]
    }
    knt_atoms = parse_sdf_heavy_atoms(REPO_ROOT / "inputs/reference/6rz4/knt_crystal.sdf")
    atoms_v1 = parse_pdb_atoms(REPO_ROOT / "inputs/prepared/receptor_6rz4/archive/refined_heavy_atoms_v1.pdb", include_hydrogens=False)
    atoms_v2 = parse_pdb_atoms(REPO_ROOT / "inputs/prepared/receptor_6rz4/archive/refined_heavy_atoms_v2.pdb", include_hydrogens=False)

    res_pairs = [("B", "265", "B:LYS265\n(vs Phe259)"), ("A", "59", "A:GLN59\n(vs Ser56/Lys54)"), ("A", "183", "A:LYS183\n(vs Leu260)")]
    dist_rows = []
    for ch, ri, lbl in res_pairs:
        sub_added = {k for k in added if k[:2] == (ch, ri)}
        d1 = check_heavy_atom_contacts(atoms_v1, sub_added, reference_atoms=knt_atoms, max_vdw_overlap=-5.0, min_distance=4.5)["global_min_target_distance_angstrom"]
        d2 = check_heavy_atom_contacts(atoms_v2, sub_added, reference_atoms=knt_atoms, max_vdw_overlap=-5.0, min_distance=4.5)["global_min_target_distance_angstrom"]
        dist_rows.append((lbl, d1, d2))
    dist_rows.append(("Global Min\nNonbonded", 1.535, v2_rec["molprobity_artifact_checks"]["min_nonbonded_distance_angstrom"]))

    fig = plt.figure(figsize=(14.5, 10.2))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    # Panel A: two clean vertically stacked sub-axes sharing stage axis
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], hspace=0.14)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)
    xs = np.arange(len(labels))

    ax_a1.axvspan(2.6, 3.4, color="#FEE2E2", alpha=0.9, zorder=0)
    ax_a2.axvspan(2.6, 3.4, color="#FEE2E2", alpha=0.9, zorder=0)
    ax_a1.plot(xs, clashscores, "-o", color=OI["blue"], lw=2.2, ms=7, zorder=3)
    ax_a1.scatter([3], [clashscores[3]], color=OI["vermilion"], edgecolor="black", s=95, marker="X", zorder=5)
    ax_a1.scatter([5, 6], [clashscores[5], clashscores[6]], color=OI["green"], edgecolor="black", s=70, zorder=4)
    for i, val in enumerate(clashscores):
        dy = 1.1 if i not in (3, 4) else (2.4 if i == 3 else 0.9)
        ax_a1.text(i, val + dy, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold" if i >= 4 else "normal", color="#111827")
    ax_a1.annotate(
        "Erratum: 3 heavy collisions\nmasked (2 Misc. bonds)",
        xy=(3, clashscores[3]),
        xytext=(3.30, 13.0),
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.2),
        fontsize=7.9,
        color=OI["vermilion"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.28", fc="#FFF5F5", ec=OI["vermilion"], lw=0.85),
    )
    ax_a1.set_ylabel("Clashscore\n(overlaps / 1000 atoms)")
    ax_a1.set_ylim(0, 23.5)
    ax_a1.grid(axis="y", alpha=0.25)
    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ax_a1.set_title("Structural QC Progression Across 7 Preparation Stages", pad=12)
    _panel_tag(ax_a1, "A", x=-0.15, y=1.08)

    ax_a2.plot(xs, mpscores, "-s", color=OI["slate"], lw=2.2, ms=6.5, zorder=3)
    ax_a2.scatter([3], [mpscores[3]], color=OI["vermilion"], edgecolor="black", s=95, marker="X", zorder=5)
    ax_a2.scatter([5, 6], [mpscores[5], mpscores[6]], color=OI["green"], edgecolor="black", s=70, zorder=4)
    ax_a2.axhline(1.5, ls="--", color=OI["green"], lw=1.1, alpha=0.8)
    ax_a2.text(0.05, 1.54, "Target ≤ 1.50", fontsize=7.8, color=OI["green"])
    for i, val in enumerate(mpscores):
        offset = -0.22 if i in (0, 1, 3, 4) else 0.12
        ax_a2.text(i, val + offset, f"{val:.2f}", ha="center", va="bottom" if offset > 0 else "top", fontsize=8.4, fontweight="bold" if i >= 4 else "normal")
    ax_a2.set_ylabel("MolProbity\nScore")
    ax_a2.set_ylim(0.75, 2.75)
    ax_a2.set_xticks(xs)
    ax_a2.set_xticklabels(labels, fontsize=8.2)
    ax_a2.grid(axis="y", alpha=0.25)

    # Panel B: Forensic heavy-atom collision distance fix (v1 vs v2)
    ax_b = fig.add_subplot(outer[0, 1])
    y_b = np.arange(len(dist_rows))[::-1]
    ax_b.axvspan(0, 1.8, color="#FEE2E2", alpha=0.75, zorder=0)
    ax_b.text(1.18, 3.82, "Distance-inferred\nbonding zone (<1.8 Å)", ha="center", va="top", fontsize=7.9, color="#991B1B", fontweight="bold")
    ax_b.axvline(2.5, ls="--", color=OI["green"], lw=1.3)
    ax_b.text(2.55, 3.82, "QC gate ≥ 2.50 Å", ha="left", va="top", fontsize=7.9, color=OI["green"], fontweight="bold")
    for idx, (lbl, d1, d2) in enumerate(dist_rows):
        yy = y_b[idx]
        ax_b.plot([d1, d2], [yy, yy], color="#9CA3AF", lw=2.5, zorder=1)
        ax_b.scatter([d1], [yy], color=OI["vermilion"], edgecolor="black", s=95, marker="X", zorder=4, label="Retracted v1" if idx == 0 else "")
        ax_b.scatter([d2], [yy], color=OI["green"], edgecolor="black", s=90, marker="o", zorder=4, label="Hardened v2" if idx == 0 else "")
        ax_b.text(d1, yy - 0.24, f"{d1:.3f} Å", ha="center", va="top", fontsize=8.1, color=OI["vermilion"], fontweight="bold")
        ax_b.text(d2 + 0.07, yy + 0.12, f"{d2:.3f} Å", ha="left", va="bottom", fontsize=8.1, color="#065F46", fontweight="bold")
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([r[0] for r in dist_rows], fontsize=8.8)
    ax_b.set_xlim(0.65, 3.82)
    ax_b.set_ylim(-0.72, 3.98)
    ax_b.set_xlabel("Shortest Non-Bonded Heavy-Atom Distance (Å)")
    ax_b.set_title("Collision Erratum Resolution (v1 Masked → v2 Fixed)", pad=12)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, borderpad=0.52)
    ax_b.grid(axis="x", alpha=0.25)
    _panel_tag(ax_b, "B", x=-0.16, y=1.05)

    # Panel C: PROPKA 3.5.1 pKa audit across apo, waters_na, holo
    ax_c = fig.add_subplot(outer[1, 0])
    target_order = [
        ("A", "175", "A:GLU175 (pocket)"),
        ("A", "190", "A:HIS190 (pocket, HIE)"),
        ("B", "256", "B:HIS256 (pocket, HIE)"),
        ("A", "15",  "A:HIS15 (HID)"),
        ("A", "53",  "A:HIS53 (HIE)"),
        ("B", "291", "B:ASP291 (Na+ site)"),
        ("A", "69",  "A:ASP69 (Na+ site → ASH)"),
        ("A", "79",  "A:ARG79 (pocket)"),
        ("B", "253", "B:ARG253 (pocket)"),
    ]
    lookup = {}
    for st in ("apo", "waters_na", "holo"):
        for r in propka["predictions"][st]:
            lookup[(st, r["chain"], str(r["resseq"]))] = float(r["pka"])

    y_c = np.arange(len(target_order))[::-1]
    ax_c.axvspan(0, 7.4, color="#EFF6FF", alpha=0.55, zorder=0)
    ax_c.axvspan(7.4, 16.9, color="#ECFDF5", alpha=0.45, zorder=0)
    ax_c.axvline(7.4, ls="--", color="#1D4ED8", lw=1.6, zorder=2)
    ax_c.text(7.55, 8.35, "pH 7.4", color="#1D4ED8", fontsize=9.0, fontweight="bold")
    st_styles = [
        ("apo", "Apo", "o", OI["slate"], "none"),
        ("waters_na", "+Waters & Na+", "^", OI["orange"], OI["orange"]),
        ("holo", "Holo (+KNT)", "D", OI["blue"], OI["blue"]),
    ]
    for idx, (ch, ri, lbl) in enumerate(target_order):
        yy = y_c[idx]
        vals = [lookup[(st, ch, ri)] for st, *_ in st_styles]
        ax_c.plot([min(vals), max(vals)], [yy, yy], color="#9CA3AF", lw=1.8, zorder=1)
        for st, sname, marker, edge, fill in st_styles:
            v = lookup[(st, ch, ri)]
            ax_c.scatter([v], [yy], marker=marker, s=68, edgecolors=edge, facecolors=fill, linewidths=1.5, zorder=4, label=sname if idx == 0 else "")
        if (ch, ri) == ("A", "69"):
            ax_c.annotate(
                "Na+/holo shift\n7.06 → 9.69",
                xy=(9.69, yy),
                xytext=(11.65, yy - 0.18),
                arrowprops=dict(arrowstyle="->", color=OI["charcoal"], lw=1.0),
                fontsize=7.7,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.26", fc="white", ec="#CBD5E1", alpha=0.95),
            )
        elif (ch, ri) == ("B", "291"):
            ax_c.annotate(
                "11.44 → 5.23",
                xy=(5.23, yy),
                xytext=(0.85, yy + 0.58),
                arrowprops=dict(arrowstyle="->", color=OI["charcoal"], lw=1.0),
                fontsize=7.7,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.26", fc="white", ec="#CBD5E1", alpha=0.95),
            )

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([t[2] for t in target_order], fontsize=8.3)
    ax_c.set_xlim(0.4, 16.9)
    ax_c.set_ylim(-0.65, 8.75)
    ax_c.set_xlabel("PROPKA 3.5.1 Predicted pKa")
    ax_c.set_title("pH 7.4 Protonation State Justification (PROPKA 3.5.1)", pad=12)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, borderpad=0.52)
    ax_c.grid(axis="x", alpha=0.25)
    _panel_tag(ax_c, "C", x=-0.26, y=1.05)

    # Panel D: Coordinate Preservation & Protonated Model Gate Summary
    ax_d = fig.add_subplot(outer[1, 1])
    ax_d.axis("off")
    ax_d.set_title("Final Protonated PDB & Meeko 0.8.0 PDBQT Gate Audit", pad=12)
    _panel_tag(ax_d, "D", x=-0.04, y=1.05)

    rows = [
        ("Experimental heavy atoms (n = 2,217)", "0.000 Å drift", "0.000 Å vs 6RZ4.cif"),
        ("Bridging waters W:2106 & W:2111", "excluded", "0.000 Å (+4 TIP3P H)"),
        ("Clashscore (nuclear X-H, keep_H)", "0.64 (MP 1.03)", "0.64 (MP 1.03)"),
        ("Ramachandran favored / outliers", "98.59% / 0.00%", "98.59% / 0.00%"),
        ("Reconstructed rotamer counts", "26 Fav, 3 All, 0 Out", "26 Fav, 3 All, 0 Out"),
        ("Asn/Gln/His flip warnings", "0 (Gln130 → mt0)", "0 (Gln130 → mt0)"),
        ("Heavy collisions / Phenix Misc. bonds", "0 / 0", "0 / 0"),
        ("Meeko PDBQT atoms (heavy + HD)", "2,802 (2317+485)", "2,808 (2319+489)"),
        ("Ignored residues / PDBQT drift", "0 / 0.000 Å", "0 / 0.000 Å"),
    ]
    y_top = 0.90
    row_h = 0.095
    col_x = (0.015, 0.485, 0.745)
    ax_d.add_patch(mpatches.FancyBboxPatch((0.0, y_top), 1.0, row_h * 0.85, boxstyle="round,pad=0.01", fc="#1F2933", ec="none", transform=ax_d.transAxes))
    ax_d.text(col_x[0], y_top + 0.04, "Validation Criterion", color="white", fontweight="bold", fontsize=8.2, va="center", transform=ax_d.transAxes)
    ax_d.text(col_x[1], y_top + 0.04, "Dry Primary", color="white", fontweight="bold", fontsize=8.2, va="center", transform=ax_d.transAxes)
    ax_d.text(col_x[2], y_top + 0.04, "Waters Sens.", color="white", fontweight="bold", fontsize=8.2, va="center", transform=ax_d.transAxes)

    for idx, (crit, dry_v, wat_v) in enumerate(rows):
        yy = y_top - (idx + 1) * row_h
        bg = "#F8FAFC" if idx % 2 == 0 else "#FFFFFF"
        ax_d.add_patch(mpatches.Rectangle((0.0, yy), 1.0, row_h, fc=bg, ec="#E5E7EB", lw=0.6, transform=ax_d.transAxes))
        ax_d.text(col_x[0], yy + row_h * 0.5, crit, fontsize=7.8, va="center", color="#111827", transform=ax_d.transAxes)
        ax_d.text(col_x[1], yy + row_h * 0.5, dry_v, fontsize=7.4, va="center", color="#065F46" if dry_v != "excluded" else "#6B7280", fontweight="semibold", transform=ax_d.transAxes)
        ax_d.text(col_x[2], yy + row_h * 0.5, wat_v, fontsize=7.4, va="center", color="#065F46", fontweight="semibold", transform=ax_d.transAxes)

    fig.suptitle("Figure S1 | 6RZ4 CysLT1R Receptor Preparation, Collision Erratum, PROPKA Audit & PDBQT QC", fontsize=13.5, fontweight="bold", y=0.985)
    _save_fig(fig, "figS1_receptor_qc_progression")


# ==============================================================================
# FIGURE 2: 3D Structural Panels (Construct + Box, Dry Pocket Overlay, Waters)
# ==============================================================================
def _load_pdb_residues(pdb_path: Path):
    struct = gemmi.read_structure(str(pdb_path))
    ca_A, ca_B = [], []
    residues = {}
    for ch in struct[0]:
        for res in ch:
            key = (ch.name, str(res.seqid), res.name)
            atoms = {}
            for a in res:
                atoms[a.name] = (np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float), a.element.name)
            residues[key] = atoms
            if res.name != "HOH" and "CA" in atoms:
                if ch.name == "A":
                    ca_A.append(atoms["CA"][0])
                elif ch.name == "B":
                    ca_B.append(atoms["CA"][0])
    return np.array(ca_A), np.array(ca_B), residues


def _sdf_bonds_and_coords(mol: Chem.Mol, heavy_only: bool = True):
    m = Chem.RemoveHs(Chem.Mol(mol)) if heavy_only else Chem.Mol(mol)
    xyz = np.asarray(m.GetConformer(0).GetPositions(), dtype=float)
    elems = [a.GetSymbol() for a in m.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    return xyz, elems, bonds


def _sidechain_bonds(resname: str, atoms: dict):
    from bignay_cadd.structure_qc import STANDARD_AA_HEAVY_BONDS

    # Include CA-C/N only for backbone stub + full sidechain
    pairs = STANDARD_AA_HEAVY_BONDS.get(resname, ())
    edges = []
    for a1, a2 in pairs:
        if a1 in atoms and a2 in atoms:
            # Skip OXT/O so pocket doesn't clutter
            if a2 == "OXT":
                continue
            edges.append((a1, a2))
    return edges


def _draw_3d_scene(
    ax: plt.Axes,
    items: list[tuple[float, str, dict]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
):
    """Painter-sorted shaded 3D primitive renderer."""
    # Sort strictly back-to-front (smaller z drawn first)
    items_sorted = sorted(items, key=lambda x: x[0])
    z_vals = [x[0] for x in items_sorted]
    z_min, z_max = (min(z_vals), max(z_vals)) if z_vals else (0.0, 1.0)
    z_span = max(z_max - z_min, 1e-6)

    for z_mid, kind, kw in items_sorted:
        depth_frac = (z_mid - z_min) / z_span  # 0=back, 1=front
        if kind == "line":
            xs, ys = kw["xy"]
            alpha = kw.get("base_alpha", 1.0) * (0.45 + 0.55 * depth_frac) if kw.get("depth_cue", True) else kw.get("base_alpha", 1.0)
            if kw.get("outline", False):
                ax.plot(xs, ys, color=kw.get("outline_color", "#111827"), lw=kw["lw"] + kw.get("outline_w", 1.5),
                        solid_capstyle="round", alpha=min(1.0, alpha * 0.9), zorder=2)
            ax.plot(xs, ys, color=kw["color"], lw=kw["lw"], ls=kw.get("ls", "-"),
                    solid_capstyle="round", alpha=alpha, zorder=2)
        elif kind == "sphere":
            x, y = kw["xy"]
            alpha = kw.get("base_alpha", 1.0) * (0.55 + 0.45 * depth_frac) if kw.get("depth_cue", True) else kw.get("base_alpha", 1.0)
            ax.scatter([x], [y], s=kw["s"], c=kw["color"], edgecolors=kw.get("ec", "#111827"),
                       linewidths=kw.get("lw", 0.8), alpha=alpha, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def _cpk_color(elem: str, carbon_color: str) -> str:
    return {
        "N": "#2563EB",
        "O": "#DC2626",
        "S": "#D97706",
        "H": "#E5E7EB",
    }.get(elem, carbon_color)


def build_fig2_pocket_3d() -> None:
    """Render the Matplotlib fallback wireframe view for Supplementary Figure S2."""
    ca_A, ca_B, res_map = _load_pdb_residues(REPO_ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb")
    knt_ref = Chem.SDMolSupplier(str(REPO_ROOT / "inputs/reference/6rz4/knt_crystal.sdf"), removeHs=True)[0]
    knt_xyz, knt_elems, knt_bonds = _sdf_bonds_and_coords(knt_ref, heavy_only=True)

    dry_poses = []
    wat_poses = []
    for seed in (101, 202, 303, 404, 505):
        m_d = Chem.SDMolSupplier(str(REPO_ROOT / f"outputs/docking/redocking_6rz4_vina/dry_pra_deprot/seed-{seed}/poses.sdf"), removeHs=True)[0]
        m_w = Chem.SDMolSupplier(str(REPO_ROOT / f"outputs/docking/redocking_6rz4_vina/waters_pra_deprot/seed-{seed}/poses.sdf"), removeHs=True)[0]
        dry_poses.append(_sdf_bonds_and_coords(m_d, heavy_only=True))
        wat_poses.append(_sdf_bonds_and_coords(m_w, heavy_only=True))

    fig = plt.figure(figsize=(16.0, 6.3))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.18, 1.08], wspace=0.06)

    # ---------------- PANEL A: Full 7-TM GPCR + 30x30x30 Box ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    center_all = np.vstack([ca_A, ca_B]).mean(axis=0)
    # PCA on protein C-alpha: major axis = TM bundle axis -> put vertically along Y!
    _, _, vt_prot = np.linalg.svd(np.vstack([ca_A, ca_B]) - center_all)
    # Ensure extracellular/KNT end sits near top (+Y)
    v_tm = vt_prot[0]
    if np.dot(knt_xyz.mean(axis=0) - center_all, v_tm) < 0:
        v_tm = -v_tm
    v_x = vt_prot[1]
    v_z = np.cross(v_x, v_tm)
    # Slight tilt for clean 3D perspective of helices
    R_a = np.column_stack([v_x, v_tm, v_z]) @ np.array([[0.94, 0.0, 0.34], [0.0, 0.98, 0.19], [-0.34, -0.19, 0.92]])

    def proj_a(pts: np.ndarray) -> np.ndarray:
        return (pts - center_all) @ R_a

    items_a: list[tuple[float, str, dict]] = []
    p_caA = proj_a(ca_A)
    p_caB = proj_a(ca_B)
    for arr, col in [(p_caA, "#64748B"), (p_caB, "#0F766E")]:
        for i in range(len(arr) - 1):
            p1, p2 = arr[i], arr[i + 1]
            items_a.append((0.5 * (p1[2] + p2[2]), "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": col, "lw": 2.1, "outline": True, "outline_w": 0.9, "base_alpha": 0.88}))

    # Box wireframe (30x30x30 centered at 40.092, 28.287, 57.099)
    bc = np.array([40.092, 28.287, 57.099])
    corners = np.array([[bc[0] + dx, bc[1] + dy, bc[2] + dz] for dx in (-15, 15) for dy in (-15, 15) for dz in (-15, 15)])
    pc = proj_a(corners)
    box_edges = [(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7)]
    for i, j in box_edges:
        p1, p2 = pc[i], pc[j]
        items_a.append((0.5 * (p1[2] + p2[2]), "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": OI["vermilion"], "lw": 1.15, "ls": "--", "base_alpha": 0.78, "depth_cue": False}))

    # Disulfides + Sodium site + KNT inside box
    for k1, k2, col in [
        (("A", "14", "CYS"), ("B", "267", "CYS"), "#D97706"),
        (("A", "96", "CYS"), ("A", "173", "CYS"), "#D97706"),
    ]:
        s1 = proj_a(res_map[k1]["SG"][0][None, :])[0]
        s2 = proj_a(res_map[k2]["SG"][0][None, :])[0]
        items_a.append((0.5 * (s1[2] + s2[2]), "line", {"xy": ([s1[0], s2[0]], [s1[1], s2[1]]), "color": col, "lw": 3.0, "outline": True}))

    pk = proj_a(knt_xyz)
    for i, j in knt_bonds:
        p1, p2 = pk[i], pk[j]
        items_a.append((0.5 * (p1[2] + p2[2]) + 1.0, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": OI["charcoal"], "lw": 2.4, "outline": True, "outline_color": OI["orange"], "outline_w": 1.4, "depth_cue": False}))

    # Sodium site markers + Termini markers
    na_pts = proj_a(np.vstack([res_map[("A", "69", "ASP")]["CG"][0], res_map[("B", "291", "ASP")]["CG"][0]]))
    for pt in na_pts:
        items_a.append((pt[2] + 0.5, "sphere", {"xy": (pt[0], pt[1]), "s": 42, "color": OI["purple"], "ec": "black"}))

    term_defs = [
        (("A", "11", "SER"), "CA", "A:11 (N)", (5, -2)),
        (("A", "222", "LYS"), "CA", "A:222 (C)", (-45, -10)),
        (("B", "225", "LEU"), "CA", "B:225 (N)", (5, -4)),
        (("B", "300", "GLY"), "CA", "B:300 (C)", (-48, 4)),
    ]
    for rk, aname, lbl, ofs in term_defs:
        pt = proj_a(res_map[rk][aname][0][None, :])[0]
        items_a.append((pt[2] + 1.5, "sphere", {"xy": (pt[0], pt[1]), "s": 46, "color": OI["sky"], "ec": "black"}))
        ax_a.annotate(lbl, xy=(pt[0], pt[1]), xytext=ofs, textcoords="offset points", fontsize=7.6, fontweight="bold", color="#1E3A8A",
                      bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#93C5FD", alpha=0.9))

    xs_all = np.concatenate([p_caA[:, 0], pc[:, 0]])
    ys_all = np.concatenate([p_caA[:, 1], pc[:, 1]])
    pad_a = 4.5
    _draw_3d_scene(ax_a, items_a, (xs_all.min() - pad_a, xs_all.max() + pad_a), (ys_all.min() - pad_a, ys_all.max() + pad_a))
    ax_a.annotate("KNT crystal +\n30×30×30 Å box", xy=(pk[:, 0].mean(), pk[:, 1].mean()), xytext=(pk[:, 0].max() + 4.5, pk[:, 1].max() + 5.0),
                  arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.1), fontsize=8.0, fontweight="bold", color=OI["vermilion"],
                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=OI["vermilion"], alpha=0.92))
    ax_a.annotate("Na+ site\n(A:ASH69 / B:ASP291)", xy=(na_pts[:, 0].mean(), na_pts[:, 1].mean()), xytext=(-31, -8),
                  arrowprops=dict(arrowstyle="->", color=OI["purple"], lw=1.1), fontsize=7.5, fontweight="bold", color="#6B21A8",
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["purple"], alpha=0.9))
    ax_a.set_title("6RZ4 Construct & Docking Box", pad=8)
    _panel_tag(ax_a, "A", x=0.02, y=1.01)

    # ---------------- PANEL B: Orthosteric Pocket Close-up (Dry 5 Seeds) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    knt_center = knt_xyz.mean(axis=0)
    _, _, vt_knt = np.linalg.svd(knt_xyz - knt_center)
    u1, u2 = vt_knt[0], vt_knt[1]
    # Make tetrazole (idx 0 = N1) on left, phenyl (idx 13 = C22) on right
    if np.dot(knt_xyz[0] - knt_center, u1) > np.dot(knt_xyz[13] - knt_center, u1):
        u1 = -u1
    u3 = np.cross(u1, u2)
    R_b = np.column_stack([u1, u2, u3]) @ np.array([[1, 0, 0], [0, 0.93, 0.36], [0, -0.36, 0.93]])

    def proj_b(pts: np.ndarray) -> np.ndarray:
        return (pts - knt_center) @ R_b

    pocket_res = [
        ("A", "79", "ARG", "A:ARG79"),
        ("A", "100", "THR", "A:THR100"),
        ("A", "103", "LEU", "A:LEU103*"),
        ("A", "104", "TYR", "A:TYR104"),
        ("A", "108", "TYR", "A:TYR108"),
        ("A", "158", "PHE", "A:PHE158"),
        ("A", "174", "PHE", "A:PHE174"),
        ("A", "175", "GLU", "A:GLU175"),
        ("A", "190", "HIS", "A:HIS190"),
        ("B", "249", "TYR", "B:TYR249"),
        ("B", "253", "ARG", "B:ARG253"),
        ("B", "256", "HIS", "B:HIS256"),
    ]
    items_b: list[tuple[float, str, dict]] = []
    res_label_anchors = {}
    for ch, ri, rn, lbl in pocket_res:
        atoms = res_map[(ch, ri, rn)]
        edges = _sidechain_bonds(rn, atoms)
        pts_list = []
        for a1, a2 in edges:
            p1 = proj_b(atoms[a1][0][None, :])[0]
            p2 = proj_b(atoms[a2][0][None, :])[0]
            el1, el2 = atoms[a1][1], atoms[a2][1]
            c_col = "#A7F3D0" if lbl.endswith("*") else "#CBD5E1"
            col = _cpk_color(el2 if el2 in ("N", "O", "S") else el1, c_col)
            items_b.append((0.5 * (p1[2] + p2[2]) - 1.5, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": col, "lw": 1.65, "outline": True, "outline_color": "#64748B", "outline_w": 0.9, "base_alpha": 0.80}))
            pts_list.extend([p1, p2])
        # Anchor label near distal sidechain centroid
        arr_p = np.array(pts_list)
        res_label_anchors[lbl] = arr_p[-1]

    # Plot all 5 dry_pra_deprot poses
    pose_colors_dry = ["#0072B2", "#0284C7", "#0369A1", "#38BDF8", "#0EA5E9"]
    for s_idx, (pxyz, pelems, pbonds) in enumerate(dry_poses):
        pp = proj_b(pxyz)
        for i, j in pbonds:
            p1, p2 = pp[i], pp[j]
            items_b.append((0.5 * (p1[2] + p2[2]) + 0.4, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": pose_colors_dry[s_idx], "lw": 1.55, "outline": False, "base_alpha": 0.78, "depth_cue": False}))

    # Crystal KNT reference on top with CPK ends
    pk_b = proj_b(knt_xyz)
    for i, j in knt_bonds:
        p1, p2 = pk_b[i], pk_b[j]
        col = "#111827"
        if knt_elems[i] in ("N", "O") or knt_elems[j] in ("N", "O"):
            col = _cpk_color(knt_elems[j] if knt_elems[j] in ("N", "O") else knt_elems[i], "#111827")
        items_b.append((0.5 * (p1[2] + p2[2]) + 1.2, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": col, "lw": 2.9, "outline": True, "outline_color": "white", "outline_w": 1.3, "base_alpha": 0.98, "depth_cue": False}))

    # Plot key H-bonds from KNT heavy N/O to ARG79 / TYR104 / ARG253 / HIS256
    hbond_pairs_b = [
        (knt_xyz[0], res_map[("A", "79", "ARG")]["NH2"][0], "#0F766E"),
        (knt_xyz[20], res_map[("B", "253", "ARG")]["NH2"][0], "#0F766E"),
        (knt_xyz[25], res_map[("A", "104", "TYR")]["OH"][0], "#0F766E"),
    ]
    for a_xyz, b_xyz, col in hbond_pairs_b:
        d = float(np.linalg.norm(a_xyz - b_xyz))
        if d <= 4.2:
            p1, p2 = proj_b(np.vstack([a_xyz, b_xyz]))
            items_b.append((0.5 * (p1[2] + p2[2]) + 1.0, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": "#059669", "lw": 1.4, "ls": ":", "base_alpha": 0.95, "depth_cue": False}))

    _draw_3d_scene(ax_b, items_b, (-11.6, 11.6), (-9.4, 10.6))

    # Place clean non-overlapping residue callouts around pocket periphery
    label_offsets_b = {
        "A:TYR108": (-9.8, 7.6),
        "B:ARG253": (-3.0, 8.2),
        "B:HIS256": (3.2, 8.2),
        "A:PHE158": (8.0, 5.8),
        "B:TYR249": (-10.4, 4.6),
        "A:THR100": (-10.2, -3.5),
        "A:ARG79": (-10.0, -7.2),
        "A:GLU175": (-3.0, -7.8),
        "A:TYR104": (2.8, -7.8),
        "A:LEU103*": (7.8, -6.5),
    }
    for lbl, pos in label_offsets_b.items():
        anc = res_label_anchors[lbl]
        fc = "#ECFDF5" if lbl.endswith("*") else "white"
        ec = "#10B981" if lbl.endswith("*") else "#94A3B8"
        ax_b.annotate(lbl, xy=(anc[0], anc[1]), xytext=pos, fontsize=7.4, fontweight="bold",
                      arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
                      bbox=dict(boxstyle="round,pad=0.14", fc=fc, ec=ec, alpha=0.92))

    legend_b = [
        Line2D([0], [0], color="#111827", lw=2.8, label="Crystal KNT (6RZ4)"),
        Line2D([0], [0], color=OI["blue"], lw=1.8, label="Dry PRA(-1) Top-1 (5 seeds, 0.71–0.89 Å)"),
    ]
    ax_b.legend(handles=legend_b, bbox_to_anchor=(0.5, 1.00), loc="lower center", ncol=1, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)
    ax_b.set_title("Orthosteric Pocket Overlay (Dry Primary)", pad=38)
    _panel_tag(ax_b, "B", x=0.02, y=1.10)

    # ---------------- PANEL C: Bridging Waters Close-up (W:2106 & W:2111) ----------------
    ax_c = fig.add_subplot(gs[0, 2])
    # Center tightly on polar tetrazole-chromone-amide half + W:2106 & W:2111
    w2106_O = res_map[("W", "2106", "HOH")]["O"][0]
    w2111_O = res_map[("W", "2111", "HOH")]["O"][0]
    w_center = 0.5 * (knt_xyz[:9].mean(axis=0) + 0.5 * (w2106_O + w2111_O))

    def proj_c(pts: np.ndarray) -> np.ndarray:
        return (pts - w_center) @ R_b

    items_c: list[tuple[float, str, dict]] = []
    water_pocket_res = [("A", "79", "ARG", "A:ARG79"), ("A", "100", "THR", "A:THR100"), ("B", "249", "TYR", "B:TYR249"), ("B", "253", "ARG", "B:ARG253"), ("A", "104", "TYR", "A:TYR104"), ("B", "256", "HIS", "B:HIS256")]
    w_anchors = {}
    for ch, ri, rn, lbl in water_pocket_res:
        atoms = res_map[(ch, ri, rn)]
        for a1, a2 in _sidechain_bonds(rn, atoms):
            p1, p2 = proj_c(np.vstack([atoms[a1][0], atoms[a2][0]]))
            el = atoms[a2][1]
            col = _cpk_color(el if el in ("N", "O") else atoms[a1][1], "#CBD5E1")
            items_c.append((0.5 * (p1[2] + p2[2]) - 1.5, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": col, "lw": 1.8, "outline": True, "outline_color": "#64748B", "outline_w": 0.9, "base_alpha": 0.85}))
            w_anchors[lbl] = p2

    # 5 seeds of waters_pra_deprot
    pose_colors_wat = ["#009E73", "#10B981", "#059669", "#34D399", "#047857"]
    for s_idx, (pxyz, pelems, pbonds) in enumerate(wat_poses):
        pp = proj_c(pxyz)
        for i, j in pbonds:
            p1, p2 = pp[i], pp[j]
            items_c.append((0.5 * (p1[2] + p2[2]) + 0.4, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": pose_colors_wat[s_idx], "lw": 1.65, "outline": False, "base_alpha": 0.82, "depth_cue": False}))

    # Crystal KNT
    pk_c = proj_c(knt_xyz)
    for i, j in knt_bonds:
        p1, p2 = pk_c[i], pk_c[j]
        col = "#111827"
        if knt_elems[i] in ("N", "O") or knt_elems[j] in ("N", "O"):
            col = _cpk_color(knt_elems[j] if knt_elems[j] in ("N", "O") else knt_elems[i], "#111827")
        items_c.append((0.5 * (p1[2] + p2[2]) + 1.2, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": col, "lw": 3.0, "outline": True, "outline_color": "white", "outline_w": 1.3, "base_alpha": 0.98, "depth_cue": False}))

    # Bridging waters + TIP3P hydrogens + H-bond distances
    for wid, (w_res_key, lbl_name) in [("2106", (("W", "2106", "HOH"), "HOH W:2106")), ("2111", (("W", "2111", "HOH"), "HOH W:2111"))]:
        wat = res_map[w_res_key]
        wo = proj_c(wat["O"][0][None, :])[0]
        wh1 = proj_c(wat["H1"][0][None, :])[0]
        wh2 = proj_c(wat["H2"][0][None, :])[0]
        for hw in (wh1, wh2):
            items_c.append((0.5 * (wo[2] + hw[2]) + 2.0, "line", {"xy": ([wo[0], hw[0]], [wo[1], hw[1]]), "color": "#E5E7EB", "lw": 2.1, "outline": True, "outline_w": 1.0, "depth_cue": False}))
            items_c.append((hw[2] + 2.1, "sphere", {"xy": (hw[0], hw[1]), "s": 36, "color": "white", "ec": "#374151"}))
        items_c.append((wo[2] + 2.2, "sphere", {"xy": (wo[0], wo[1]), "s": 165, "color": "#0284C7", "ec": "#111827", "lw": 1.3, "depth_cue": False}))
        w_anchors[lbl_name] = wo

    # Specific verified polar bridge links with individual perpendicular label nudges
    bridges = [
        (res_map[("W", "2106", "HOH")]["O"][0], knt_xyz[19], "#0284C7", (-0.55, 0.25)),
        (res_map[("W", "2106", "HOH")]["O"][0], res_map[("A", "100", "THR")]["O"][0], "#0284C7", (0.55, 0.25)),
        (res_map[("W", "2106", "HOH")]["O"][0], res_map[("A", "79", "ARG")]["NH2"][0], "#0284C7", (-0.65, -0.35)),
        (res_map[("W", "2111", "HOH")]["O"][0], knt_xyz[20], "#0284C7", (-0.75, -0.42)),
        (res_map[("W", "2111", "HOH")]["O"][0], knt_xyz[0], "#0284C7", (-0.30, -0.55)),
        (res_map[("W", "2111", "HOH")]["O"][0], res_map[("B", "249", "TYR")]["OH"][0], "#0284C7", (0.65, 0.32)),
    ]
    for p_raw1, p_raw2, col, (nx, ny) in bridges:
        d = float(np.linalg.norm(p_raw1 - p_raw2))
        p1, p2 = proj_c(np.vstack([p_raw1, p_raw2]))
        items_c.append((0.5 * (p1[2] + p2[2]) + 1.8, "line", {"xy": ([p1[0], p2[0]], [p1[1], p2[1]]), "color": col, "lw": 1.5, "ls": "--", "depth_cue": False}))
        xm, ym = 0.5 * (p1[0] + p2[0]) + nx, 0.5 * (p1[1] + p2[1]) + ny
        ax_c.text(xm, ym, f"{d:.2f}Å", fontsize=6.6, fontweight="bold", color="#075985", ha="center", va="center",
                  bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="#BAE6FD", alpha=0.88), zorder=10)

    _draw_3d_scene(ax_c, items_c, (-9.0, 9.0), (-7.6, 8.8))
    for lbl, pos, is_w in [
        ("HOH W:2106", (-6.8, -5.8), True),
        ("HOH W:2111", (-7.2, 1.3), True),
        ("A:THR100", (4.0, -6.2), False),
        ("A:ARG79", (-2.0, -6.4), False),
        ("B:TYR249", (-7.6, 5.2), False),
        ("B:ARG253", (3.8, 5.8), False),
    ]:
        anc = w_anchors[lbl]
        ax_c.annotate(lbl, xy=(anc[0], anc[1]), xytext=pos, fontsize=7.5 if not is_w else 8.0, fontweight="bold",
                      color="#0369A1" if is_w else "#111827",
                      arrowprops=dict(arrowstyle="->", color="#0284C7" if is_w else "#94A3B8", lw=1.0 if is_w else 0.7),
                      bbox=dict(boxstyle="round,pad=0.16", fc="#E0F2FE" if is_w else "white", ec="#0284C7" if is_w else "#94A3B8", alpha=0.94))

    legend_c = [
        Line2D([0], [0], color="#111827", lw=2.8, label="Crystal KNT"),
        Line2D([0], [0], color=OI["green"], lw=1.8, label="+Waters Top-1 (5 seeds, 0.71–0.82 Å)"),
    ]
    ax_c.legend(handles=legend_c, bbox_to_anchor=(0.5, 1.00), loc="lower center", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)
    ax_c.set_title("Bridging-Water Pocket Network", pad=38)
    _panel_tag(ax_c, "C", x=0.02, y=1.10)

    fig.suptitle("Figure S2 | 3D Architecture of Prepared 6RZ4 Pocket, Historical Box, Bridging Waters & Redocked Pranlukast", fontsize=13.5, fontweight="bold", y=1.08)
    _save_fig(fig, "figS2_pocket_3d_redocking")


# ==============================================================================
# FIGURE 3: M04 Multi-Seed Vina Validation & Per-Atom Heavy Deviation
# ==============================================================================
def build_fig3_redocking_validation() -> None:
    """Render Supplementary Figure S3 covering 5-seed Vina crystal redocking validation."""
    rv = json.loads((REPO_ROOT / "records/validation/redocking_6rz4_vina.json").read_text())
    knt_ref = Chem.SDMolSupplier(str(REPO_ROOT / "inputs/reference/6rz4/knt_crystal.sdf"), removeHs=True)[0]
    knt_xyz = np.asarray(knt_ref.GetConformer(0).GetPositions(), dtype=float)
    t_ref = _element_connectivity_mol(knt_ref)

    # Order KNT heavy atoms structurally via BFS starting from tetrazole N1 (atom 0)
    adj: dict[int, list[int]] = {i: [] for i in range(knt_ref.GetNumAtoms())}
    for b in knt_ref.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v); adj[v].append(u)
    bfs_order = []
    seen = {0}
    q = deque([0])
    while q:
        cur = q.popleft()
        bfs_order.append(cur)
        for nb in sorted(adj[cur]):
            if nb not in seen:
                seen.add(nb); q.append(nb)

    # Identify moieties cleanly by ring/linker roles for x-bands
    atom_names = json.loads(knt_ref.GetProp("ccd_atom_names_in_order"))

    # Group atoms strictly from N1 tetrazole out to terminal phenyl by known KNT CCD graph segments
    moiety_groups = [
        ("Tetrazole", ["N1", "N2", "N3", "N4", "C9"], "#DBEAFE"),
        ("Chromone", ["C4", "C5", "C6", "C7", "C8", "C10", "O1", "O2", "C1", "C2", "C3"], "#D1FAE5"),
        ("Amide +\nBenzamide", ["N", "C", "O", "C11", "C12", "C14", "C25", "C26"], "#FEF3C7"),
        ("Butoxy", ["O3", "C13", "C15", "C16", "C17"], "#FCE7F3"),
        ("Phenyl", ["C18", "C19", "C20", "C21", "C22", "C23", "C24"], "#E5E7EB"),
    ]
    # Keep BFS order within each chemical moiety so x progresses sequentially from Tetrazole -> Phenyl!
    name_to_idx = {an: idx for idx, an in enumerate(atom_names)}
    bfs_pos = {idx: pos for pos, idx in enumerate(bfs_order)}
    ordered_indices = []
    ordered_names = []
    band_spans = []
    cursor = 0
    for mlabel, mnames, mcol in moiety_groups:
        idxs = sorted([name_to_idx[n] for n in mnames], key=lambda i: bfs_pos[i])
        ordered_indices.extend(idxs)
        ordered_names.extend([atom_names[i] for i in idxs])
        band_spans.append((mlabel, cursor - 0.5, cursor + len(idxs) - 0.5, mcol))
        cursor += len(idxs)

    cond_meta = [
        ("dry_pra_deprot", "Dry + PRA(-1) [primary]", OI["blue"], "o"),
        ("dry_pra_neutral", "Dry + PRA(0) [neutral]", OI["orange"], "s"),
        ("waters_pra_deprot", "+Waters + PRA(-1)", OI["green"], "^"),
    ]

    fig = plt.figure(figsize=(14.8, 10.2))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    # Panel A: Docking Energy vs RMSD Funnel across all modes
    ax_a = fig.add_subplot(outer[0, 0])
    ax_a.axvline(2.0, ls="--", color="#374151", lw=1.3, zorder=1)
    ax_a.text(1.88, -9.58, "Success gate ≤ 2.0 Å", ha="right", fontsize=8.0, fontweight="bold", color="#374151")
    ax_a.axhline(-11.40, ls=":", color=OI["purple"], lw=1.5, zorder=1)
    ax_a.text(6.95, -11.30, "Thesis Table 4 PRA (-11.40 kcal/mol)", fontsize=7.9, color=OI["purple"], fontweight="bold", ha="right")

    for cid, label, col, marker in cond_meta:
        all_rmsd, all_e, top_rmsd, top_e = [], [], [], []
        for s in rv["conditions"][cid]["seeds"]:
            for m in s["modes"]:
                if m["mode"] == 1:
                    top_rmsd.append(m["rmsd_vs_knt_crystal_angstrom"])
                    top_e.append(m["affinity_kcal_mol"])
                else:
                    all_rmsd.append(m["rmsd_vs_knt_crystal_angstrom"])
                    all_e.append(m["affinity_kcal_mol"])
        ax_a.scatter(all_rmsd, all_e, color=col, marker=marker, s=34, alpha=0.45, edgecolors="none", zorder=2)
        ax_a.scatter(top_rmsd, top_e, color=col, marker="D", s=68, edgecolors="black", linewidths=0.9, zorder=4, label=f"{label} (Top-1 ◆, other ●)")

    ax_a.set_xlim(-0.2, 7.2)
    ax_a.set_ylim(-13.6, -9.35)
    ax_a.set_xlabel("Receptor-Frame Symmetry-Corrected Heavy-Atom RMSD (Å)")
    ax_a.set_ylabel("AutoDock Vina 1.2.7 Score (kcal/mol)")
    ax_a.set_title("Docking Score–RMSD Funnel (All 127 Modes, 15 Runs)", pad=10)
    ax_a.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95, borderpad=0.52)
    ax_a.grid(alpha=0.25)
    _panel_tag(ax_a, "A", x=-0.14, y=1.05)

    # Panel B: Top-1 Score & RMSD Reproducibility across 5 seeds
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.28)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    short_labels = ["Dry\nPRA(-1)", "Dry\nPRA(0)", "+Waters\nPRA(-1)"]
    for idx, (cid, _, col, marker) in enumerate(cond_meta):
        scores = [s["top1_score_kcal_mol"] for s in rv["conditions"][cid]["seeds"]]
        rmsds = [s["top1_rmsd_angstrom"] for s in rv["conditions"][cid]["seeds"]]
        jitter = np.linspace(-0.14, 0.14, len(scores))
        for ax_sub, vals, is_rmsd in [(ax_b1, scores, False), (ax_b2, rmsds, True)]:
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            ax_sub.scatter(idx + jitter, vals, color=col, marker=marker, s=55, edgecolors="black", lw=0.7, zorder=4)
            ax_sub.errorbar([idx], [med], yerr=[[med - q25], [q75 - med]], fmt="_", color="#111827", ms=18, mew=2.4, lw=1.8, capsize=4, zorder=5)
            txt_y = (max(vals) + 0.08) if is_rmsd else (med + 0.09)
            ax_sub.text(idx, txt_y, f"{med:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax_b1.axhline(-11.40, ls=":", color=OI["purple"], lw=1.3)
    ax_b1.set_xticks([0, 1, 2]); ax_b1.set_xticklabels(short_labels, fontsize=8.2)
    ax_b1.set_ylabel("Top-1 Vina Score (kcal/mol)")
    ax_b1.set_ylim(-13.55, -11.15)
    ax_b1.set_title("Top-1 Score (Median ± IQR)", fontsize=10)
    ax_b1.grid(axis="y", alpha=0.25)
    _panel_tag(ax_b1, "B", x=-0.26, y=1.06)

    ax_b2.axhline(2.0, ls="--", color="#374151", lw=1.2)
    ax_b2.text(1.0, 2.04, "2.0 Å threshold (all 5/5 pass)", ha="center", fontsize=7.6, color="#374151")
    ax_b2.set_xticks([0, 1, 2]); ax_b2.set_xticklabels(short_labels, fontsize=8.2)
    ax_b2.set_ylabel("Top-1 Heavy RMSD vs KNT (Å)")
    ax_b2.set_ylim(0.50, 2.20)
    ax_b2.set_title("Top-1 RMSD (5/5 Cluster 1)", fontsize=10)
    ax_b2.grid(axis="y", alpha=0.25)

    # Panel C: Per-Atom Mean ± SD Heavy-Atom Deviation along KNT scaffold
    ax_c = fig.add_subplot(outer[1, 0])
    for mlabel, x0, x1, mcol in band_spans:
        ax_c.axvspan(x0, x1, color=mcol, alpha=0.45, zorder=0)
        ax_c.text(0.5 * (x0 + x1), 2.50, mlabel, ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1F2937")

    x_atoms = np.arange(len(ordered_indices))
    for cid, label, col, _ in cond_meta:
        per_seed_devs = []
        for seed in (101, 202, 303, 404, 505):
            pose = Chem.SDMolSupplier(str(REPO_ROOT / f"outputs/docking/redocking_6rz4_vina/{cid}/seed-{seed}/poses.sdf"), removeHs=True)[0]
            pxyz = np.asarray(pose.GetConformer(0).GetPositions(), dtype=float)
            t_prb = _element_connectivity_mol(pose)
            matches = t_ref.GetSubstructMatches(t_prb, uniquify=False)
            # Pick match minimizing total RMSD
            best_m = min(matches, key=lambda m: float(np.sum((pxyz - knt_xyz[list(m)]) ** 2)))
            # Invert mapping to ref_idx -> prb_idx so deviation aligns to ordered crystal atoms
            ref_to_prb = {r_i: p_i for p_i, r_i in enumerate(best_m)}
            dev_vec = [float(np.linalg.norm(pxyz[ref_to_prb[r_i]] - knt_xyz[r_i])) for r_i in ordered_indices]
            per_seed_devs.append(dev_vec)
        arr = np.asarray(per_seed_devs, dtype=float)
        mean_v = arr.mean(axis=0)
        sd_v = arr.std(axis=0, ddof=1)
        ax_c.plot(x_atoms, mean_v, "-o", color=col, lw=1.7, ms=4.2, label=label, zorder=3)
        ax_c.fill_between(x_atoms, np.maximum(0.0, mean_v - sd_v), mean_v + sd_v, color=col, alpha=0.14, zorder=2)

    ax_c.set_xticks(x_atoms)
    ax_c.set_xticklabels(ordered_names, rotation=90, fontsize=7.0)
    ax_c.set_xlim(-0.6, len(ordered_indices) - 0.4)
    ax_c.set_ylim(0.0, 2.60)
    ax_c.set_ylabel("Atom Displacement vs Crystal KNT (Å)")
    ax_c.set_title("Per-Atom Heavy-Atom Deviation Along Pranlukast (Mean ± SD)", pad=10)
    ax_c.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.85),
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        borderpad=0.52,
    )
    ax_c.grid(axis="y", alpha=0.25)
    _panel_tag(ax_c, "C", x=-0.14, y=1.05)

    # Panel D: Receptor Contact & Internal Steric QC across Top-1 poses
    ax_d = fig.add_subplot(outer[1, 1])
    x_pos = np.arange(3)
    w = 0.34
    rec_mins, rec_sds = [], []
    int_mins, int_sds = [], []
    for cid, _, _, _ in cond_meta:
        rm = [s["modes"][0]["min_receptor_heavy_distance_angstrom"] for s in rv["conditions"][cid]["seeds"]]
        im = [s["modes"][0]["min_internal_nonbonded_heavy_distance_angstrom"] for s in rv["conditions"][cid]["seeds"]]
        rec_mins.append(np.mean(rm)); rec_sds.append(np.std(rm, ddof=1))
        int_mins.append(np.mean(im)); int_sds.append(np.std(im, ddof=1))

    b1 = ax_d.bar(x_pos - w / 2, rec_mins, yerr=rec_sds, width=w, color=OI["blue"], edgecolor="black", lw=0.7, capsize=4, label="Min Ligand–Receptor Heavy Dist.")
    b2 = ax_d.bar(x_pos + w / 2, int_mins, yerr=int_sds, width=w, color=OI["sky"], edgecolor="black", lw=0.7, capsize=4, label="Min Internal Non-Bonded Heavy Dist.")
    ax_d.axhline(2.0, ls="--", color=OI["vermilion"], lw=1.3, label="Severe receptor clash cutoff (2.0 Å)")
    ax_d.axhline(1.8, ls=":", color="#991B1B", lw=1.3, label="Internal non-bonded clash cutoff (1.8 Å)")
    for bars_grp, sds_grp in ((b1, rec_sds), (b2, int_sds)):
        for bar, sd_val in zip(bars_grp, sds_grp):
            h = bar.get_height()
            ax_d.text(
                bar.get_x() + bar.get_width() / 2,
                h + sd_val + 0.08,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
            )
    ax_d.text(
        0.03,
        0.95,
        "0 / 15 top-1 poses outside box\n0 / 15 steric clashes",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.28", fc="#ECFDF5", ec="#10B981", lw=0.9),
    )
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(short_labels, fontsize=8.8)
    ax_d.set_ylim(0.0, 4.95)
    ax_d.set_ylabel("Minimum Heavy-Atom Distance (Å)")
    ax_d.set_title("Physical Pose Geometry & Steric Clash Audit (5 Seeds/Condition)", pad=10)
    ax_d.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95, borderpad=0.52)
    ax_d.grid(axis="y", alpha=0.25)
    _panel_tag(ax_d, "D", x=-0.12, y=1.05)

    fig.suptitle("Figure S3 | Multi-Seed AutoDock Vina 1.2.7 Reference Redocking Validation", fontsize=13.5, fontweight="bold", y=0.985)
    _save_fig(fig, "figS3_redocking_validation")


# ==============================================================================
# FIGURE 4: Pilot Ligands (2D Depictions + MMFF94 Conformers + Roundtrip)
# ==============================================================================
def build_fig4_pilot_ligands() -> None:
    """Render Supplementary Figure S4 covering pilot ligand microstates and Meeko fidelity."""
    prep = json.loads((REPO_ROOT / "records/validation/pilot_ligands_prep.json").read_text())
    states = prep["states"]

    fig = plt.figure(figsize=(15.0, 8.8))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.18, 1.0], hspace=0.34)

    # Top row: 5 RDKit 2D depictions
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0, 0], wspace=0.14)
    hl_map = {
        "PRA_deprot": ["c1nn[n-]n1"],
        "PRA_neutral": ["c1nnn[nH]1"],
        "GLC_deprot": ["C(=O)[O-]"],
        "GLC_neutral": ["C(=O)O"],
        "STI_neutral": ["CO"],
    }
    hl_cols = {
        "PRA_deprot": (0.0, 0.45, 0.70),
        "PRA_neutral": (0.90, 0.62, 0.0),
        "GLC_deprot": (0.0, 0.45, 0.70),
        "GLC_neutral": (0.90, 0.62, 0.0),
        "STI_neutral": (0.0, 0.62, 0.45),
    }

    for idx, st in enumerate(states):
        ax = fig.add_subplot(gs_top[0, idx])
        img = _render_rdkit_png(st["smiles"], width=560, height=380, highlight_smarts=hl_map[st["state_id"]], highlight_color=hl_cols[st["state_id"]])
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.9)
        chg = st["expected_formal_charge"]
        chg_str = f"{chg:+d}" if chg != 0 else "0"
        title_col = OI["blue"] if "deprot" in st["state_id"] else (OI["orange"] if "PRA_" in st["state_id"] or "GLC_" in st["state_id"] else OI["green"])
        ax.set_title(f"{st['state_id']}  (q = {chg_str})", fontsize=10.2, fontweight="bold", color=title_col, pad=6)
        init_rmsd = st.get("initial_rmsd_vs_knt_crystal_before_docking", {}).get("rmsd_heavy_symmetry_angstrom")
        cap = (
            f"{st['parent_name']} | CID {st['pubchem_cid']}\n"
            f"Conf #{st['conformer_generation']['selected_conf_id']} | MMFF94: {st['conformer_generation']['selected_energy_kcal_mol']:.2f} kcal/mol\n"
            f"PDBQT drift: {st['roundtrip_verification']['max_heavy_atom_drift_angstrom']:.6f} Å"
        )
        if init_rmsd is not None:
            cap += f"\nInit RMSD vs KNT: {init_rmsd:.2f} Å"
        else:
            cap += "\nChiral centers preserved"
        ax.text(0.5, -0.04, cap, transform=ax.transAxes, ha="center", va="top", fontsize=7.6, color="#1F2937", linespacing=1.35)
        if idx == 0:
            _panel_tag(ax, "A", x=-0.10, y=1.06)

    # Bottom row: B (relative conformer energies) & C (Meeko roundtrip drift)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.28)
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 1])

    state_labels = [s["state_id"].replace("_", "\n") for s in states]
    rel_lists = []
    colors_m03 = [OI["blue"], OI["orange"], OI["blue"], OI["orange"], OI["green"]]
    rng = np.random.default_rng(20261204)
    for idx, st in enumerate(states):
        es = np.array([row["energy_kcal_mol"] for row in st["conformer_generation"]["conformer_table"]])
        rel = es - es.min()
        rel_lists.append(rel)
        jitter = rng.uniform(-0.15, 0.15, size=len(rel))
        ax_b.scatter(np.full_like(rel, idx) + jitter, rel, color=colors_m03[idx], s=26, alpha=0.7, edgecolors="none", zorder=3)
        ax_b.scatter([idx], [0.0], color="#111827", marker="D", s=48, zorder=5)
    bp = ax_b.boxplot(rel_lists, positions=np.arange(len(states)), widths=0.45, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111827", lw=1.8), boxprops=dict(facecolor="none", edgecolor="#4B5563", lw=1.0),
                      whiskerprops=dict(color="#6B7280", lw=1.0), capprops=dict(color="#6B7280", lw=1.0))
    ax_b.set_xticks(np.arange(len(states)))
    ax_b.set_xticklabels(state_labels, fontsize=8.8)
    ax_b.set_ylabel("Relative MMFF94 Energy ΔE (kcal/mol)")
    ax_b.set_title("ETKDGv3 20-Conformer MMFF94 Landscapes (0 UFF Fallbacks)", pad=10)
    ax_b.grid(axis="y", alpha=0.25)
    _panel_tag(ax_b, "B", x=-0.12, y=1.06)

    y_c = np.arange(len(states))[::-1]
    drifts = [s["roundtrip_verification"]["max_heavy_atom_drift_angstrom"] for s in states]
    ax_c.axvline(0.002, ls="--", color=OI["vermilion"], lw=1.4, label="Max allowed drift (0.0020 Å)")
    for idx, (st, d) in enumerate(zip(states, drifts)):
        yy = y_c[idx]
        ax_c.plot([0.0, d], [yy, yy], color=colors_m03[idx], lw=3.0)
        ax_c.scatter([d], [yy], color=colors_m03[idx], edgecolor="black", s=85, zorder=4)
        ax_c.text(d + 0.00005, yy, f"{d:.6f} Å", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([s["state_id"] for s in states], fontsize=8.8)
    ax_c.set_xlim(0.0, 0.00235)
    ax_c.set_xlabel("Max Heavy-Atom Drift After SDF → PDBQT → RDKit (Å)")
    ax_c.set_title("Meeko 0.8.0 Roundtrip Coordinate & Stereo Fidelity", pad=10)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)
    ax_c.grid(axis="x", alpha=0.25)
    _panel_tag(ax_c, "C", x=-0.16, y=1.06)

    fig.suptitle("Figure S4 | Pilot Ligand State Preparation from PubChem SMILES", fontsize=13.5, fontweight="bold", y=0.985)
    _save_fig(fig, "figS4_pilot_ligands_m03")


# ==============================================================================
# FIGURE S5: Full 87-Compound Thesis Library & NP-Database Retrieval Audit
# ==============================================================================
def _supp_db_class(row: dict[str, str], plant_row: dict[str, str]) -> str:
    code = row["code"]
    doc = plant_row["documented_in_plants_np_db"]
    if code == "PRA" or doc == "Reference":
        return "Reference"
    if doc == "No":
        return "No DB hit"
    scope = plant_row.get("plant_hit_match_scope", "").strip().lower()
    if scope == "connectivity_isomer_only":
        return "Conn.-only"
    if scope == "exact_cid":
        return "Plant-DB"
    exact_p = plant_row.get("exact_cid_plant_np_hit", "").strip().lower()
    if exact_p == "false":
        return "Plant-DB" if code == "LRG" else "Conn.-only"
    if exact_p == "true":
        return "Plant-DB"
    return "Conn.-only" if code in {"GLC", "DDA"} else "Plant-DB"


def build_fig5_library_87_audit() -> None:
    """Render Supplementary Figure S5 covering the 87-compound chemical and NP-database retrieval audit."""
    with (REPO_ROOT / "records/curation/compound_library.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with (REPO_ROOT / "records/curation/plant_occurrence_audit.csv").open(encoding="utf-8") as handle:
        plant_rows_by_code = {r["code"]: r for r in csv.DictReader(handle)}
    audit = json.loads((REPO_ROOT / "records/curation/compound_library.json").read_text())

    for r in rows:
        r["db_class"] = _supp_db_class(r, plant_rows_by_code[r["code"]])

    plant_db_n = sum(1 for r in rows if r["db_class"] == "Plant-DB")
    conn_only_n = sum(1 for r in rows if r["db_class"] == "Conn.-only")
    no_db_n = sum(1 for r in rows if r["db_class"] == "No DB hit")
    plant_ref_n = sum(1 for r in rows if r["db_class"] == "Reference")

    prov_styles = {
        "Plant-DB": (f"Plant-DB (exact CID, n={plant_db_n})", OI["green"], "o", 44),
        "Conn.-only": (f"Conn.-only (isomer hit, n={conn_only_n})", "#0284C7", "D", 48),
        "No DB hit": (f"No DB hit (n={no_db_n})", OI["vermilion"], "s", 46),
        "Reference": (f"Positive control PRA (n={plant_ref_n})", OI["orange"], "*", 180),
    }

    fig = plt.figure(figsize=(16.0, 11.4))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.52, width_ratios=[1.05, 1.0])

    # Panel A: Historical AD4 vs Vina with broken Y-axis for PYR (+6.2 kcal/mol)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.0, 4.4], hspace=0.08)
    ax_top = fig.add_subplot(gs_a[0, 0])
    ax_bot = fig.add_subplot(gs_a[1, 0], sharex=ax_top)

    for prov, (lbl, col, marker, size) in prov_styles.items():
        sub = [r for r in rows if r["db_class"] == prov]
        ad4 = [float(r["historical_ad4_kcal_mol"]) for r in sub]
        vina = [float(r["historical_vina_kcal_mol"]) for r in sub]
        ax_top.scatter(ad4, vina, c=col, marker=marker, s=size, edgecolors="black", linewidths=0.55, alpha=0.88, zorder=4)
        ax_bot.scatter(ad4, vina, c=col, marker=marker, s=size, edgecolors="black", linewidths=0.55, alpha=0.88, zorder=4, label=lbl)

    # PYR label on upper breakout axis
    pyr = next(r for r in rows if r["code"] == "PYR")
    ax_top.text(float(pyr["historical_ad4_kcal_mol"]) - 0.3, float(pyr["historical_vina_kcal_mol"]),
                "PYR (+6.20 kcal/mol, Cl, rank 87)", va="center", ha="right", fontsize=7.9, fontweight="bold", color=OI["vermilion"])
    ax_top.set_ylim(4.6, 7.6)
    ax_bot.set_ylim(-12.2, -4.0)
    ax_bot.set_xlim(-14.8, -3.0)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(bottom=False, labelbottom=False)
    ax_top.grid(alpha=0.25)
    ax_bot.grid(alpha=0.25)
    d = 0.015
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, color="#4B5563", clip_on=False, lw=1.0)
    ax_bot.plot((-d, +d), (1 - d, 1 + d), transform=ax_bot.transAxes, color="#4B5563", clip_on=False, lw=1.0)

    label_pos = {
        "PRA": (-13.8, -11.75),
        "GLC": (-14.5, -8.45),
        "STI": (-13.7, -9.85),
        "SQU": (-13.2, -10.80),
        "VTE": (-13.2, -7.85),
        "TNP": (-10.55, -11.45),
        "DBA": (-10.1, -10.50),
        "UBS": (-8.3, -11.35),
        "RHA": (-11.3, -9.25),
        "LIN": (-12.6, -7.05),
        "EBC": (-8.1, -9.85),
        "DPR": (-9.85, -6.35),
        "THA": (-7.6, -8.65),
    }
    halo_s5 = [patheffects.withStroke(linewidth=2.5, foreground="white", alpha=0.92)]
    by_code = {r["code"]: r for r in rows}
    for code, txt_xy in label_pos.items():
        row = by_code[code]
        x, y = float(row["historical_ad4_kcal_mol"]), float(row["historical_vina_kcal_mol"])
        ax_bot.annotate(
            code,
            xy=(x, y),
            xytext=txt_xy,
            fontsize=7.6,
            fontweight="bold",
            path_effects=halo_s5,
            arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.65),
            color="#111827",
            zorder=6,
        )

    ax_bot.set_xlabel("Historical Thesis AutoDock4 Score (kcal/mol)")
    fig.text(0.065, 0.70, "Historical Thesis Vina Score (kcal/mol)", rotation=90, va="center", fontsize=10.0, fontweight="semibold")
    ax_top.set_title("Historical Thesis Score Map (87 Entries) by NP-Database Retrieval", pad=10)
    ax_bot.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95, borderpad=0.52)
    _panel_tag(ax_top, "A", x=-0.12, y=1.18)

    # Panel B: Library Quality & NP-Database Breakdown
    ax_b = fig.add_subplot(outer[0, 1])
    cnt = audit["counts"]
    audit_bars = [
        ("No Viridiplantae match\n(LOTUS/COCONUT/KNApSAcK/NPASS)", no_db_n, OI["vermilion"]),
        ("pH 7.4 ionizable likely\n(incl. PRA & BUT)", sum(1 for r in rows if r["ionizable_ph7_4_likely"] == "True"), OI["blue"]),
        ("CID vs thesis name/title\nreview items", cnt["cid_name_review_entries"], OI["orange"]),
        ("Appendix A unassigned\ntetrahedral stereocenters", cnt["unassigned_tetrahedral_center_entries"], OI["purple"]),
        ("Unassigned double-bond\nE/Z stereo", cnt["unassigned_double_bond_entries"], OI["sky"]),
        ("Unusual elements\n(P, I, Cl)", cnt["unusual_element_entries"], OI["slate"]),
        ("Non-zero PubChem\ncharge (BUT = -1)", cnt["nonzero_formal_charge_entries"], OI["vermilion"]),
        ("Parse / salt / MMFF94 /\nduplicate errors", 0, OI["green"]),
    ]
    y_b = np.arange(len(audit_bars))[::-1]
    ax_b.barh(y_b, [b[1] for b in audit_bars], color=[b[2] for b in audit_bars], edgecolor="black", lw=0.65, height=0.62)
    for idx, (lbl, val, _) in enumerate(audit_bars):
        ax_b.text(val + 0.6, y_b[idx], f"{val} / 87", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([b[0] for b in audit_bars], fontsize=8.0)
    ax_b.set_xlim(0, 41)
    ax_b.set_xlabel("Number of Library Entries (out of 87)")
    ax_b.set_title("Appendix A/B Chemical, Stereo & NP-Database Audit", pad=10)
    ax_b.grid(axis="x", alpha=0.25)
    _panel_tag(ax_b, "B", x=-0.34, y=1.05)

    # Panel C: Molecular Weight vs Rotatable Bonds Chemical Space
    ax_c = fig.add_subplot(outer[1, 0])
    for prov, (lbl, col, marker, size) in prov_styles.items():
        sub = [r for r in rows if r["db_class"] == prov]
        mw = [float(r["mw_pubchem_da"]) for r in sub]
        rb = [int(r["rotatable_bonds"]) for r in sub]
        ax_c.scatter(mw, rb, c=col, marker=marker, s=size, edgecolors="black", linewidths=0.55, alpha=0.88, zorder=3, label=lbl)
    ion_sub = [r for r in rows if r["ionizable_ph7_4_likely"] == "True"]
    ax_c.scatter([float(r["mw_pubchem_da"]) for r in ion_sub], [int(r["rotatable_bonds"]) for r in ion_sub],
                 facecolors="none", edgecolors="#111827", s=110, linewidths=1.1, zorder=4, label="pH 7.4 ionizable state differs / charged")
    for code, dx, dy in [
        ("AHP", -48, -3.2),
        ("SQU", 20, 3.6),
        ("VTE", 34, 1.2),
        ("GLC", 24, -3.2),
        ("PRA", 24, 2.6),
        ("LRG", 22, -3.0),
        ("DBA", 4, 9.4),
        ("UBS", -86, 7.2),
        ("STI", -48, -2.6),
        ("EBC", 58, 2.2),
    ]:
        r = by_code[code]
        ax_c.annotate(
            code,
            xy=(float(r["mw_pubchem_da"]), int(r["rotatable_bonds"])),
            xytext=(float(r["mw_pubchem_da"]) + dx, int(r["rotatable_bonds"]) + dy),
            fontsize=7.5,
            fontweight="bold",
            path_effects=halo_s5,
            arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.65, shrinkA=2, shrinkB=4),
            zorder=6,
        )
    ax_c.set_xlim(68, 595)
    ax_c.set_ylim(-2.2, 32.5)
    ax_c.set_xlabel("Molecular Weight (Da)")
    ax_c.set_ylabel("Rotatable Bonds")
    ax_c.set_title("Physicochemical Diversity & Conformational Complexity", pad=10)
    ax_c.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.95, borderpad=0.52)
    ax_c.grid(alpha=0.25)
    _panel_tag(ax_c, "C", x=-0.12, y=1.05)

    # Panel D: 2x4 RDKit 2D Visual Gallery of Critical Audit Examples
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[1, 1], hspace=0.68, wspace=0.34)
    gallery_cases = [
        ("GLC", "Conn.-only (1 vs 4 animal)\n(Table 4 #2, AD4 -14.1)", "#0284C7"),
        ("EBC", "No DB hit | Benzofuran\n(Vina #8 → Cons. #19)", OI["vermilion"]),
        ("DBA", "No DB hit | Sulfonate\n(pH 7.4 -1, Vina -8.5)", OI["vermilion"]),
        ("DPR", "No DB hit | Azo dye\n('Similar to' in paper)", OI["vermilion"]),
        ("BUT", "No DB hit | Hexanoate(-1)\n(Thesis 'Butylacetate' CID)", OI["orange"]),
        ("AHP", "No DB hit | Phospholipid\n(P atom, 25 rot. bonds)", OI["blue"]),
        ("FUZ", "No DB hit | Iodofurazan\n(I atom, MW 318 Da)", OI["slate"]),
        ("PYR", "No DB hit | Pyrimidine\n(Cl atom, +6.2 typo)", OI["vermilion"]),
    ]
    for g_idx, (code, note, col) in enumerate(gallery_cases):
        r_idx, c_idx = divmod(g_idx, 4)
        ax_g = fig.add_subplot(gs_d[r_idx, c_idx])
        smi = by_code[code]["smiles"]
        img = _render_rdkit_png(smi, width=420, height=300)
        ax_g.imshow(img)
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.8)
        ax_g.set_title(f"{code} ({by_code[code]['pubchem_cid']})", fontsize=7.5, fontweight="bold", color=col, pad=3)
        ax_g.text(0.5, -0.08, note, transform=ax_g.transAxes, ha="center", va="top", fontsize=6.15, color="#1F2937", linespacing=1.22)
        if g_idx == 0:
            _panel_tag(ax_g, "D", x=-0.20, y=1.18)

    fig.suptitle("Figure S5 | Full 87-Compound Appendix A/B Extraction, NP-Database Retrieval & Chemical Audit", fontsize=13.3, fontweight="bold", y=0.985)
    _save_fig(fig, "figS5_library_87_audit")


def main() -> None:
    """Execute the command-line workflow entry point."""
    global OUT_DIR, PDF_DIR
    parser = argparse.ArgumentParser(description="Generate Supplementary S1-S5 publication PNG and PDF figures.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs/figures/supplementary",
        help="Destination directory for PNG outputs and pdf/ subfolder.",
    )
    parser.add_argument(
        "--include-wireframe-fig2",
        action="store_true",
        help="Also generate the Matplotlib fallback wireframe Fig. S2 (otherwise preserved for PyMOL composition).",
    )
    args = parser.parse_args()
    OUT_DIR = args.out_dir.resolve()
    PDF_DIR = OUT_DIR / "pdf"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1_receptor_qc()
    if args.include_wireframe_fig2:
        build_fig2_pocket_3d()
    build_fig3_redocking_validation()
    build_fig4_pilot_ligands()
    build_fig5_library_87_audit()


if __name__ == "__main__":
    main()
