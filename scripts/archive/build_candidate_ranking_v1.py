"""Run M08 multi-objective Pareto candidate prioritization and generate 3 publication figures."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

from bignay_cadd.docking import sha256_file
from bignay_cadd.ranking import PARETO_OBJECTIVES, rank_and_annotate_cohort


ROOT = Path(__file__).resolve().parents[2]
LIBRARY_CSV = ROOT / "records" / "curation" / "compound_library.csv"
SCREENING_CSV = ROOT / "records" / "screening" / "screening_87_vina_dry.csv"
SCREENING_JSON = ROOT / "records" / "screening" / "screening_87_vina_dry.json"
INTERACTIONS_CSV = ROOT / "records" / "screening" / "interactions_87_vina_dry.csv"
INTERACTIONS_JSON = ROOT / "records" / "screening" / "interactions_87_vina_dry.json"
DESCRIPTORS_CSV = ROOT / "records" / "screening" / "descriptors_87.csv"
DESCRIPTORS_JSON = ROOT / "records" / "screening" / "descriptors_87.json"

OUT_CSV = ROOT / "records" / "archive" / "candidate_prioritization_v1.csv"
OUT_JSON = ROOT / "records" / "archive" / "candidate_prioritization_v1.json"
FIG_DIR = ROOT / "outputs" / "figures"
FIG1_PATH = FIG_DIR / "fig1_historical_vs_refined_vina.png"
FIG2_PATH = FIG_DIR / "fig2_interaction_heatmap_top15.png"
FIG3_PATH = FIG_DIR / "fig3_pareto_and_druglikeness.png"


PROVENANCE_COLORS = {
    "reference_drug": "#D55E00",
    "phytochemical_or_volatile_or_lipid_candidate": "#0072B2",
    "mammalian_steroid_bile_or_prostaglandin_suspect": "#CC79A7",
    "synthetic_dye_surfactant_or_reagent_suspect": "#E69F00",
}

PROVENANCE_MARKERS = {
    "reference_drug": "D",
    "phytochemical_or_volatile_or_lipid_candidate": "o",
    "mammalian_steroid_bile_or_prostaglandin_suspect": "^",
    "synthetic_dye_surfactant_or_reagent_suspect": "s",
}

PROVENANCE_LABELS = {
    "reference_drug": "Reference control (PRA)",
    "phytochemical_or_volatile_or_lipid_candidate": "Phytochemical / volatile / lipid (N=67)",
    "mammalian_steroid_bile_or_prostaglandin_suspect": "Mammalian steroid / bile / PG (N=6)",
    "synthetic_dye_surfactant_or_reagent_suspect": "Synthetic dye / surfactant / reagent (N=13)",
}

PROVENANCE_SHORT = {
    "reference_drug": "Ref",
    "phytochemical_or_volatile_or_lipid_candidate": "Phy",
    "mammalian_steroid_bile_or_prostaglandin_suspect": "Mam",
    "synthetic_dye_surfactant_or_reagent_suspect": "Syn",
}


def _to_bool(val: Any) -> bool:
    return str(val).strip().lower() == "true"


def _load_merged_dataset() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    with LIBRARY_CSV.open("r", encoding="utf-8", newline="") as handle:
        lib_rows = list(csv.DictReader(handle))
    with SCREENING_CSV.open("r", encoding="utf-8", newline="") as handle:
        screen_all = list(csv.DictReader(handle))
    with INTERACTIONS_CSV.open("r", encoding="utf-8", newline="") as handle:
        inter_all = list(csv.DictReader(handle))
    with DESCRIPTORS_CSV.open("r", encoding="utf-8", newline="") as handle:
        desc_rows = list(csv.DictReader(handle))

    ref_screen = {
        r["parent_code"]: r for r in screen_all if r["in_refined_ph7_4_branch"] == "True"
    }
    hist_screen = {
        r["parent_code"]: r for r in screen_all if r["in_historical_branch"] == "True"
    }
    ref_inter = {
        r["parent_code"]: r for r in inter_all if r["in_refined_ph7_4_branch"] == "True"
    }
    desc_by_code = {r["code"]: r for r in desc_rows}

    if not (len(lib_rows) == len(ref_screen) == len(ref_inter) == len(desc_by_code) == 87):
        raise AssertionError(
            f"Expected strict 87-compound join; got lib={len(lib_rows)}, "
            f"screen={len(ref_screen)}, inter={len(ref_inter)}, desc={len(desc_by_code)}"
        )

    merged: list[dict[str, Any]] = []
    for lrow in lib_rows:
        code = lrow["code"]
        sr = ref_screen[code]
        hr = hist_screen[code]
        ir = ref_inter[code]
        dr = desc_by_code[code]
        merged.append(
            {
                "code": code,
                "appendix_b_code": lrow["appendix_b_code"],
                "source_name": lrow["source_name"],
                "pubchem_cid": lrow["pubchem_cid"],
                "provenance_category_flag": lrow["provenance_category_flag"],
                "cid_name_match_flag": lrow["cid_name_match_flag"],
                "refined_state_id": sr["state_id"],
                "refined_formal_charge": int(sr["formal_charge"]),
                "refined_branch_rank": float(sr["refined_branch_rank"]),
                "refined_phytochemical_rank": (
                    float(sr["refined_phytochemical_rank"])
                    if sr["refined_phytochemical_rank"]
                    else ""
                ),
                "historical_thesis_ad4_kcal_mol": float(lrow["historical_ad4_kcal_mol"]),
                "historical_thesis_vina_kcal_mol": float(lrow["historical_vina_kcal_mol"]),
                "historical_thesis_rank_sum": float(lrow["historical_rank_sum_thesis"]),
                "historical_neutral_vina_median": float(hr["median_top1_score_kcal_mol"]),
                "historical_branch_rank": float(hr["historical_branch_rank"]),
                "median_top1_score_kcal_mol": float(sr["median_top1_score_kcal_mol"]),
                "iqr_top1_score_kcal_mol": float(sr["iqr_top1_score_kcal_mol"]),
                "best_top1_score_kcal_mol": float(sr["best_top1_score_kcal_mol"]),
                "worst_top1_score_kcal_mol": float(sr["worst_top1_score_kcal_mol"]),
                "delta_vs_pra_deprot_kcal_mol": float(sr["delta_vs_pra_deprot_kcal_mol"]),
                "top1_cluster1_occupancy": float(sr["top1_cluster1_occupancy"]),
                "top1_distinct_clusters_2_0A": int(sr["top1_distinct_clusters_2_0A"]),
                "pose_qc_pass_seeds": int(ir["pose_qc_pass_seeds"]),
                "consensus_tanimoto_all_vs_knt": float(ir["consensus_tanimoto_all_vs_knt"]),
                "consensus_tanimoto_polar_vs_knt": float(ir["consensus_tanimoto_polar_vs_knt"]),
                "consensus_tanimoto_residue_vs_knt": float(ir["consensus_tanimoto_residue_vs_knt"]),
                "knt_polar_anchor_overlap_count": int(ir["knt_polar_anchor_overlap_count"]),
                "knt_polar_anchor_overlap_fraction": float(ir["knt_polar_anchor_overlap_fraction"]),
                "consensus_hbond_count": int(ir["consensus_hbond_count"]),
                "consensus_ionic_count": int(ir["consensus_ionic_count"]),
                "consensus_pi_stacking_count": int(ir["consensus_pi_stacking_count"]),
                "consensus_cation_pi_count": int(ir["consensus_cation_pi_count"]),
                "consensus_hydrophobic_count": int(ir["consensus_hydrophobic_count"]),
                "consensus_polar_anchor_bits": ir["consensus_polar_anchor_bits"],
                "all_poses_largest_cluster_occupancy": ir["all_poses_largest_cluster_occupancy"],
                "mw_rdkit_da": float(dr["mw_rdkit_da"]),
                "clogp": float(dr["clogp"]),
                "tpsa_angstrom2": float(dr["tpsa_angstrom2"]),
                "hbd": int(dr["hbd"]),
                "hba": int(dr["hba"]),
                "rotatable_bonds": int(dr["rotatable_bonds"]),
                "heavy_atoms": int(dr["heavy_atoms"]),
                "qed": float(dr["qed"]),
                "sa_score": float(dr["sa_score"]),
                "pains_alert_count": int(dr["pains_alert_count"]),
                "brenk_alert_count": int(dr["brenk_alert_count"]),
                "pains_alerts": dr["pains_alerts"],
                "brenk_alerts": dr["brenk_alerts"],
                "medchem_clean_no_pains_brenk": _to_bool(dr["medchem_clean_no_pains_brenk"]),
                "lipinski_pass": _to_bool(dr["lipinski_pass"]),
                "veber_pass": _to_bool(dr["veber_pass"]),
                "egan_pass": _to_bool(dr["egan_pass"]),
                "ghose_pass": _to_bool(dr["ghose_pass"]),
                "muegge_pass": _to_bool(dr["muegge_pass"]),
                "ligand_efficiency_kcal_mol_per_ha": float(dr["ligand_efficiency_kcal_mol_per_ha"]),
                "lipophilic_ligand_efficiency_vina": float(dr["lipophilic_ligand_efficiency_vina"]),
                "murcko_scaffold_smiles": dr["murcko_scaffold_smiles"],
                "morgan_tanimoto_to_pra": float(dr["morgan_tanimoto_to_pra"]),
            }
        )
    return merged, screen_all


def _make_fig1_historical_vs_refined(
    rows: list[dict[str, Any]],
    screening_summary: dict[str, Any],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Historical 2022 thesis Vina vs Refined 5-seed median Vina (N=86, excl PYR +6.2 outlier)
    no_pyr = [r for r in rows if r["code"] != "PYR"]
    pyr_row = next(r for r in rows if r["code"] == "PYR")
    xs = [r["historical_thesis_vina_kcal_mol"] for r in no_pyr]
    ys = [r["median_top1_score_kcal_mol"] for r in no_pyr]
    sp = stats.spearmanr(xs, ys)
    kt = stats.kendalltau(xs, ys)
    corr_neut = screening_summary["correlations"]["historical_neutral_vs_thesis_vina_excl_pyr86"]

    lims = [-13.3, -2.6]
    ax_l.plot(lims, lims, "--", color="#64748b", lw=1.2, zorder=1, label="y = x parity")

    for prov in (
        "phytochemical_or_volatile_or_lipid_candidate",
        "mammalian_steroid_bile_or_prostaglandin_suspect",
        "synthetic_dye_surfactant_or_reagent_suspect",
        "reference_drug",
    ):
        sub = [r for r in no_pyr if r["provenance_category_flag"] == prov]
        ax_l.scatter(
            [r["historical_thesis_vina_kcal_mol"] for r in sub],
            [r["median_top1_score_kcal_mol"] for r in sub],
            c=PROVENANCE_COLORS[prov],
            marker=PROVENANCE_MARKERS[prov],
            s=75 if prov == "reference_drug" else 44,
            alpha=0.95 if prov == "reference_drug" else 0.85,
            edgecolors="#111111" if prov == "reference_drug" else "white",
            linewidths=0.9,
            zorder=4 if prov == "reference_drug" else 3,
            label=PROVENANCE_LABELS[prov],
        )

    # Carefully tuned label offsets to avoid overlaps in dense [-9.5, -7.5] region
    ann_offsets = {
        "PRA": (14, 16),
        "GLC": (-36, -18),
        "DBA": (16, 12),
        "UBS": (-36, 16),
        "VTE": (16, -24),
        "SQU": (-34, -12),
        "STI": (-38, -24),
        "TNP": (18, 12),
        "EBC": (-38, 12),
    }
    by_code = {r["code"]: r for r in rows}
    for code, (dx, dy) in ann_offsets.items():
        r = by_code[code]
        ax_l.annotate(
            code,
            xy=(r["historical_thesis_vina_kcal_mol"], r["median_top1_score_kcal_mol"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if code in {"PRA", "EBC", "VTE"} else "normal",
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.75},
            zorder=5,
        )

    ax_l.set_xlim(lims)
    ax_l.set_ylim(lims)
    ax_l.set_xlabel("2022 Thesis Reported Vina Score (kcal/mol)")
    ax_l.set_ylabel("Refined pH 7.4 Vina 1.2.7 Median Score (kcal/mol)")
    ax_l.set_title("A. Thesis Vina vs. Refined 5-Seed Vina (N=86 excl. PYR)")
    ax_l.grid(alpha=0.25, linestyle=":")
    ax_l.text(
        0.03,
        0.97,
        (
            f"Thesis vs. Refined (N=86): Spearman rho={float(sp.statistic):.3f}, tau={float(kt.statistic):.3f}\n"
            f"Thesis vs. Neutral Branch (N=86): rho={corr_neut['spearman_rho']:.3f}, tau={corr_neut['kendall_tau']:.3f}\n"
            f"Omitted outlier: PYR (thesis +{pyr_row['historical_thesis_vina_kcal_mol']:.1f} -> refined {pyr_row['median_top1_score_kcal_mol']:.2f})"
        ),
        transform=ax_l.transAxes,
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_l.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel B: Table 4 Reassessment Comparison (13 codes, Thesis Vina vs Refined 5-seed median + min/max range)
    t4_items = list(screening_summary["table4_reassessment_comparison"])
    t4_rows = []
    for item in t4_items:
        code = item["code"]
        mr = by_code[code]
        t4_rows.append(mr)
    t4_rows.sort(key=lambda r: (r["refined_branch_rank"], r["code"]))

    y_pos = np.arange(len(t4_rows))
    for i, mr in enumerate(t4_rows):
        prov = mr["provenance_category_flag"]
        col = PROVENANCE_COLORS[prov]
        t_v = mr["historical_thesis_vina_kcal_mol"]
        r_med = mr["median_top1_score_kcal_mol"]
        r_best = mr["best_top1_score_kcal_mol"]
        r_worst = mr["worst_top1_score_kcal_mol"]

        ax_r.plot([t_v, r_med], [i, i], ":", color="#94a3b8", lw=1.2, zorder=1)
        ax_r.plot([r_best, r_worst], [i, i], "-", color=col, lw=2.4, alpha=0.8, zorder=2)
        ax_r.scatter(
            [t_v], [i], marker="s", s=52, facecolor="white", edgecolor="#334155", linewidths=1.3, zorder=3
        )
        ax_r.scatter(
            [r_med], [i], marker=PROVENANCE_MARKERS[prov], s=64, c=col, edgecolor="#111111", linewidths=0.7, zorder=4
        )

    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(
        [
            f"#{int(r['refined_branch_rank']):>2d}  {r['code']} [{PROVENANCE_SHORT[r['provenance_category_flag']]}]"
            for r in t4_rows
        ],
        fontsize=8.5,
    )
    ax_r.invert_yaxis()
    ax_r.set_xlim(-13.3, -4.5)
    ax_r.set_xlabel("AutoDock Vina Binding Score (kcal/mol)")
    ax_r.set_title("B. Table 4 Reassessment (Thesis vs. Refined 5-Seed Range)")
    ax_r.grid(axis="x", alpha=0.25, linestyle=":")

    legend_handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor="#334155", markersize=7, label="2022 Thesis Vina (single run)"),
        Line2D([0], [0], marker="o", color="#0072B2", markersize=7, lw=2, label="Refined pH 7.4 median & [min, max]"),
    ]
    ax_r.legend(handles=legend_handles, loc="lower left", fontsize=8.0, frameon=True)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _make_fig2_interaction_heatmap(
    rows: list[dict[str, Any]],
    interactions_summary: dict[str, Any],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 11})

    knt_events = interactions_summary["crystal_references"]["KNT_physiological_deprot"]["events"]
    knt_by_res: dict[str, set[str]] = {}
    for ev in knt_events:
        knt_by_res.setdefault(ev["residue"], set()).add(ev["interaction_type"])
    knt_polar_residues = {
        b.split("|")[0]
        for b in interactions_summary["crystal_references"]["KNT_physiological_deprot"]["polar_aromatic_bits"]
    }

    # Rows: Crystal KNT(-1), PRA_deprot (#1), plus Ranks 2..15 in refined branch (total 16 rows)
    top15_rows = sorted(rows, key=lambda r: (r["refined_branch_rank"], r["code"]))[:15]
    state_details = interactions_summary["states"]

    row_profiles: list[tuple[str, str, float, int, dict[str, set[str]]]] = [
        (
            "Crystal KNT (-1)",
            "reference_drug",
            1.0,
            7,
            knt_by_res,
        )
    ]
    for mr in top15_rows:
        sid = mr["refined_state_id"]
        freqs = state_details[sid]["consensus_bit_frequencies"]
        res_types: dict[str, set[str]] = {}
        for bit_str, cnt in freqs.items():
            if cnt >= 3:
                res, itype = bit_str.split("|", 1)
                res_types.setdefault(res, set()).add(itype)
        label = f"#{int(mr['refined_branch_rank']):>2d} {mr['code']} [{PROVENANCE_SHORT[mr['provenance_category_flag']]}]"
        row_profiles.append(
            (
                label,
                mr["provenance_category_flag"],
                mr["consensus_tanimoto_all_vs_knt"],
                mr["knt_polar_anchor_overlap_count"],
                res_types,
            )
        )

    # Select pocket columns: any KNT(-1) interacting residue OR residue contacted by >=3 of shown rows
    res_appearance: dict[str, int] = {}
    for _, _, _, _, rmap in row_profiles:
        for res in rmap:
            res_appearance[res] = res_appearance.get(res, 0) + 1

    cols = sorted(
        {res for res in res_appearance if res in knt_by_res or res_appearance[res] >= 4},
        key=lambda r: (r.split(":")[0], int("".join(ch for ch in r.split(":")[1] if ch.isdigit()))),
    )

    # Matrix codes: 0=None, 1=Hydrophobic only, 2=Pi/Cation-pi, 3=H-bond, 4=Ionic (+text marker)
    mat = np.zeros((len(row_profiles), len(cols)), dtype=int)
    glyphs = [["" for _ in cols] for _ in row_profiles]
    for i, (_, _, _, _, rmap) in enumerate(row_profiles):
        for j, res in enumerate(cols):
            types = rmap.get(res, set())
            if not types:
                continue
            if "ionic" in types:
                mat[i, j] = 4
                glyphs[i][j] = "I"
            elif "hbond" in types:
                mat[i, j] = 3
                glyphs[i][j] = "H"
            elif "cation_pi" in types or "pi_stacking" in types:
                mat[i, j] = 2
                glyphs[i][j] = "C" if "cation_pi" in types else "π"
            elif "hydrophobic" in types:
                mat[i, j] = 1
                glyphs[i][j] = "h"

    cmap = ListedColormap(["#F4F5F7", "#BDD7E7", "#FECC5C", "#2B8CBE", "#D95F0E"])
    fig, (ax_hm, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(15.5, 7.2),
        gridspec_kw={"width_ratios": [4.2, 1.35], "wspace": 0.06},
    )

    ax_hm.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=4)
    for i in range(len(row_profiles)):
        for j in range(len(cols)):
            if glyphs[i][j]:
                txt_col = "white" if mat[i, j] in {3, 4} else "#1e293b"
                ax_hm.text(j, i, glyphs[i][j], ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")

    ax_hm.set_xticks(np.arange(len(cols)))
    ax_hm.set_xticklabels(
        [f"★ {c}" if c in knt_polar_residues else c for c in cols],
        rotation=48,
        ha="right",
        fontsize=8.2,
    )
    ax_hm.set_yticks(np.arange(len(row_profiles)))
    ax_hm.set_yticklabels([p[0] for p in row_profiles], fontsize=8.8)
    ax_hm.axhline(0.5, color="#111111", lw=1.4)
    ax_hm.axhline(1.5, color="#64748b", lw=1.0, ls="--")
    ax_hm.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(row_profiles), 1), minor=True)
    ax_hm.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    ax_hm.set_title("Receptor-Ligand Consensus Contacts (★ = Crystal KNT Polar/Aromatic Anchor)")

    # Side bars: consensus Tanimoto vs KNT(-1)
    y_vals = np.arange(len(row_profiles))
    tans = [p[2] for p in row_profiles]
    overlaps = [p[3] for p in row_profiles]
    bar_cols = [PROVENANCE_COLORS[p[1]] for p in row_profiles]

    ax_bar.barh(y_vals, tans, color=bar_cols, edgecolor="#1e293b", linewidth=0.5, height=0.68)
    ax_bar.set_yticks(y_vals)
    ax_bar.set_yticklabels([])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 1.24)
    ax_bar.axhline(0.5, color="#111111", lw=1.4)
    ax_bar.axhline(1.5, color="#64748b", lw=1.0, ls="--")
    ax_bar.set_xlabel("Consensus Tanimoto vs. KNT(-1)")
    ax_bar.set_title("Similarity & Anchor Overlap")
    ax_bar.grid(axis="x", alpha=0.25, linestyle=":")
    for i, (t, ov) in enumerate(zip(tans, overlaps)):
        ax_bar.text(t + 0.02, i, f"{t:.2f} ({ov}/7)", va="center", fontsize=8.0)

    legend_patches = [
        Patch(facecolor="#D95F0E", edgecolor="#1e293b", label="I: Ionic / salt bridge"),
        Patch(facecolor="#2B8CBE", edgecolor="#1e293b", label="H: Hydrogen bond"),
        Patch(facecolor="#FECC5C", edgecolor="#1e293b", label="π/C: Pi-stacking / cation-pi"),
        Patch(facecolor="#BDD7E7", edgecolor="#1e293b", label="h: Hydrophobic only"),
        Patch(facecolor="#F4F5F7", edgecolor="#cbd5e1", label="No consensus contact (>=3/5 seeds)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=8.3, frameon=True, bbox_to_anchor=(0.48, -0.04))

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _make_fig3_pareto_and_druglikeness(
    rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, (ax_p, ax_d) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    by_code = {r["code"]: r for r in rows}

    # Panel A: Multi-objective Pareto Landscape
    for prov in (
        "phytochemical_or_volatile_or_lipid_candidate",
        "mammalian_steroid_bile_or_prostaglandin_suspect",
        "synthetic_dye_surfactant_or_reagent_suspect",
        "reference_drug",
    ):
        sub = [r for r in rows if r["provenance_category_flag"] == prov]
        ax_p.scatter(
            [r["median_top1_score_kcal_mol"] for r in sub],
            [r["consensus_tanimoto_all_vs_knt"] for r in sub],
            s=[45.0 + 260.0 * r["qed"] for r in sub],
            c=PROVENANCE_COLORS[prov],
            marker=PROVENANCE_MARKERS[prov],
            alpha=0.92 if prov == "reference_drug" else 0.78,
            edgecolors="#111111" if prov == "reference_drug" else "white",
            linewidths=0.9,
            zorder=4 if prov == "reference_drug" else 2,
        )

    # Highlight Phytochemical Candidates (N=67) Pareto Front 1 with crisp dark halo
    front1_phyto = [r for r in rows if r["pareto_front1_phyto67"]]
    ax_p.scatter(
        [r["median_top1_score_kcal_mol"] for r in front1_phyto],
        [r["consensus_tanimoto_all_vs_knt"] for r in front1_phyto],
        s=[95.0 + 260.0 * r["qed"] for r in front1_phyto],
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.8,
        zorder=5,
        label=f"Phyto Pareto Front 1 (N={len(front1_phyto)})",
    )

    pareto_labels = {
        "PRA": (14, -14),
        "GLC": (-28, -18),
        "VTE": (16, 12),
        "STI": (-30, -22),
        "SQU": (-34, 16),
        "EBC": (-38, 12),
        "PHL": (14, 12),
        "LRG": (-34, -18),
        "EPI": (-34, 14),
        "TNP": (16, 20),
        "DPR": (14, -16),
        "HNE": (18, -4),
    }
    for code, (dx, dy) in pareto_labels.items():
        if code not in by_code:
            continue
        r = by_code[code]
        ax_p.annotate(
            code,
            xy=(r["median_top1_score_kcal_mol"], r["consensus_tanimoto_all_vs_knt"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if r["pareto_front1_phyto67"] or code == "PRA" else "normal",
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.75},
            zorder=6,
        )

    ax_p.set_xlabel("Refined Vina 1.2.7 Median Score (kcal/mol; left = stronger)")
    ax_p.set_ylabel("Consensus Interaction Tanimoto vs. Crystal KNT(-1)")
    ax_p.set_title("A. Multi-Objective Pareto Landscape (Size ~ QED)")
    ax_p.set_xlim(-13.2, -3.0)
    ax_p.set_ylim(-0.04, 1.02)
    ax_p.grid(alpha=0.25, linestyle=":")
    p_handles = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor=PROVENANCE_COLORS["reference_drug"], markeredgecolor="#111111", markersize=7, label="Reference drug (PRA)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PROVENANCE_COLORS["phytochemical_or_volatile_or_lipid_candidate"], markersize=7, label="Phyto / volatile / lipid (N=67)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=PROVENANCE_COLORS["mammalian_steroid_bile_or_prostaglandin_suspect"], markersize=7, label="Mammalian suspect (N=6)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=PROVENANCE_COLORS["synthetic_dye_surfactant_or_reagent_suspect"], markersize=7, label="Synthetic suspect (N=13)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#111111", markeredgewidth=1.7, markersize=8, label=f"Phyto Pareto Front 1 (N={len(front1_phyto)})"),
    ]
    ax_p.legend(handles=p_handles, loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel B: cLogP vs TPSA Drug-Likeness Space + Egan oral zone
    egan_rect = Rectangle((-1.5, 0.0), 5.88 - (-1.5), 131.6, facecolor="#E8F5E9", edgecolor="#009E73", linestyle="--", linewidth=1.2, alpha=0.55, zorder=1)
    ax_d.add_patch(egan_rect)
    ax_d.axvline(5.0, color="#64748b", ls=":", lw=1.0, zorder=1)
    ax_d.axhline(140.0, color="#64748b", ls=":", lw=1.0, zorder=1)
    ax_d.text(-1.3, 188.0, "Egan Oral Zone: TPSA <= 131.6, cLogP <= 5.88", fontsize=8.2, color="#00695C", fontweight="bold")

    ref_r = [r for r in rows if r["code"] == "PRA"]
    phy_clean = [r for r in rows if r["provenance_category_flag"] == "phytochemical_or_volatile_or_lipid_candidate" and r["medchem_clean_no_pains_brenk"]]
    phy_alert = [r for r in rows if r["provenance_category_flag"] == "phytochemical_or_volatile_or_lipid_candidate" and not r["medchem_clean_no_pains_brenk"]]
    non_phy = [r for r in rows if r["provenance_category_flag"] not in {"reference_drug", "phytochemical_or_volatile_or_lipid_candidate"}]

    groups = [
        (phy_clean, "#009E73", "o", 54, f"Phyto clean: 0 PAINS/BRENK (N={len(phy_clean)})", "#111111"),
        (phy_alert, "#56B4E9", "o", 46, f"Phyto w/ BRENK alert (N={len(phy_alert)})", "white"),
        (non_phy, "#CC79A7", "^", 48, f"Synthetic / mammalian suspect (N={len(non_phy)})", "white"),
        (ref_r, "#D55E00", "D", 78, "Reference control (PRA; 1 BRENK)", "#111111"),
    ]
    for grp, col, mrk, sz, lbl, edge in groups:
        ax_d.scatter(
            [r["clogp"] for r in grp],
            [r["tpsa_angstrom2"] for r in grp],
            c=col,
            marker=mrk,
            s=sz,
            alpha=0.88,
            edgecolors=edge,
            linewidths=0.85,
            zorder=3 if grp is not ref_r else 5,
            label=lbl,
        )

    dl_labels = {
        "PRA": (12, 12),
        "EBC": (14, 14),
        "VTE": (-28, 16),
        "STI": (-28, -14),
        "SQU": (-34, 14),
        "LRG": (12, -14),
        "GLC": (-34, -14),
        "EPI": (-28, -16),
        "TNP": (12, -16),
        "DPR": (14, 12),
        "PHL": (12, 12),
    }
    for code, (dx, dy) in dl_labels.items():
        if code not in by_code:
            continue
        r = by_code[code]
        ax_d.annotate(
            code,
            xy=(r["clogp"], r["tpsa_angstrom2"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if r["medchem_clean_no_pains_brenk"] and r["refined_branch_rank"] <= 20 else "normal",
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.75},
            zorder=6,
        )

    ax_d.set_xlabel("RDKit Wildman-Crippen cLogP")
    ax_d.set_ylabel("Topological Polar Surface Area — TPSA (Å²)")
    ax_d.set_title("B. Physicochemical Space & Medicinal-Chemistry Alerts")
    ax_d.set_xlim(-1.5, 11.4)
    ax_d.set_ylim(-10.0, 200.0)
    ax_d.grid(alpha=0.25, linestyle=":")
    ax_d.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if OUT_CSV.exists() or OUT_JSON.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing M08 records: {OUT_CSV} / {OUT_JSON}"
        )

    merged, _ = _load_merged_dataset()
    screening_summary = json.loads(SCREENING_JSON.read_text(encoding="utf-8"))
    interactions_summary = json.loads(INTERACTIONS_JSON.read_text(encoding="utf-8"))

    ranked = rank_and_annotate_cohort(merged)
    out_rows = ranked["rows"]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _make_fig1_historical_vs_refined(out_rows, screening_summary, FIG1_PATH)
    _make_fig2_interaction_heatmap(out_rows, interactions_summary, FIG2_PATH)
    _make_fig3_pareto_and_druglikeness(out_rows, FIG3_PATH)

    fieldnames = list(out_rows[0].keys())
    with OUT_CSV.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    def _slim(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "code": r["code"],
            "source_name": r["source_name"],
            "refined_state_id": r["refined_state_id"],
            "provenance_category_flag": r["provenance_category_flag"],
            "cid_name_match_flag": r["cid_name_match_flag"],
            "refined_branch_rank": r["refined_branch_rank"],
            "refined_phytochemical_rank": r["refined_phytochemical_rank"],
            "median_top1_score_kcal_mol": r["median_top1_score_kcal_mol"],
            "consensus_tanimoto_all_vs_knt": r["consensus_tanimoto_all_vs_knt"],
            "consensus_tanimoto_polar_vs_knt": r["consensus_tanimoto_polar_vs_knt"],
            "knt_polar_anchor_overlap_count": r["knt_polar_anchor_overlap_count"],
            "top1_cluster1_occupancy": r["top1_cluster1_occupancy"],
            "qed": r["qed"],
            "sa_score": r["sa_score"],
            "clogp": r["clogp"],
            "tpsa_angstrom2": r["tpsa_angstrom2"],
            "medchem_clean_no_pains_brenk": r["medchem_clean_no_pains_brenk"],
            "pains_alerts": r["pains_alerts"],
            "brenk_alerts": r["brenk_alerts"],
            "lipinski_pass": r["lipinski_pass"],
            "veber_pass": r["veber_pass"],
            "egan_pass": r["egan_pass"],
            "pareto_layer_all86": r["pareto_layer_all86"],
            "pareto_layer_phyto67": r["pareto_layer_phyto67"],
            "pareto_layer_phyto_clean26": r["pareto_layer_phyto_clean26"],
            "strict_phyto_shortlist_pass": r["strict_phyto_shortlist_pass"],
            "consensus_polar_anchor_bits": r["consensus_polar_anchor_bits"],
        }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "M08",
        "method": {
            "pareto_algorithm": "exact_non_dominated_layer_peeling",
            "pareto_objectives": [
                {"field": f, "direction": d} for f, d in PARETO_OBJECTIVES
            ],
            "secondary_display_tie_break": [
                "pareto_layer ASC",
                "medchem_clean_no_pains_brenk DESC",
                "consensus_tanimoto_polar_vs_knt DESC",
                "median_top1_score_kcal_mol ASC",
                "code ASC",
            ],
            "strict_phyto_shortlist_criteria": (
                "provenance==phytochemical AND pose_qc_pass_seeds==5 AND medchem_clean==True "
                "AND lipinski_pass AND veber_pass AND egan_pass "
                "AND median_top1_score_kcal_mol <= -7.5 AND knt_polar_anchor_overlap_count >= 1"
            ),
            "admet_ml_status": "not_run_locally_pending_optional_tool_approval",
        },
        "inputs": {
            "compound_library_csv": str(LIBRARY_CSV.relative_to(ROOT)),
            "compound_library_csv_sha256": sha256_file(LIBRARY_CSV),
            "screening_summary_csv": str(SCREENING_CSV.relative_to(ROOT)),
            "screening_summary_csv_sha256": sha256_file(SCREENING_CSV),
            "interactions_csv": str(INTERACTIONS_CSV.relative_to(ROOT)),
            "interactions_csv_sha256": sha256_file(INTERACTIONS_CSV),
            "descriptors_csv": str(DESCRIPTORS_CSV.relative_to(ROOT)),
            "descriptors_csv_sha256": sha256_file(DESCRIPTORS_CSV),
        },
        "cohort_counts": ranked["cohort_counts"],
        "reference_pra": _slim(next(r for r in out_rows if r["code"] == "PRA")),
        "front1_all86": [_slim(r) for r in ranked["front1_all86"]],
        "front1_phytochemical_candidates_67": [_slim(r) for r in ranked["front1_phyto67"]],
        "front1_phytochemical_clean_26": [_slim(r) for r in ranked["front1_phyto_clean26"]],
        "strict_phyto_shortlist": [_slim(r) for r in ranked["strict_phyto_shortlist"]],
        "scientific_caveats": [
            "AutoDock Vina docking scores reflect rigid-receptor force-field estimates and do not measure experimental binding affinity (Ki/IC50) or CysLT1R antagonism.",
            "0/86 non-reference compounds outperformed reference Pranlukast (PRA_deprot median -12.552 kcal/mol, Tanimoto 0.9167 vs KNT(-1)).",
            "Top-scoring botanical extract entries include mammalian/synthetic contaminants (GLC, EPI, TNP, DPR, DBA, UBS) and lipophilic terpenoids/lipids with BRENK alerts (VTE, STI, SQU, RHA); GC-MS botanical identity (including EBC) requires authentic LC-MS/MS and functional confirmation before biological claims.",
            "Crystal waters were stripped prior to screening in the dry 6RZ4 model; local ML ADMET (e.g., admet_ai) was not installed or run (admet_ml_status=not_run_locally_pending_optional_tool_approval).",
        ],
        "output_files": {
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": sha256_file(OUT_CSV),
            "fig1_historical_vs_refined_vina": str(FIG1_PATH.relative_to(ROOT)),
            "fig1_sha256": sha256_file(FIG1_PATH),
            "fig2_interaction_heatmap_top15": str(FIG2_PATH.relative_to(ROOT)),
            "fig2_sha256": sha256_file(FIG2_PATH),
            "fig3_pareto_and_druglikeness": str(FIG3_PATH.relative_to(ROOT)),
            "fig3_sha256": sha256_file(FIG3_PATH),
        },
    }

    with OUT_JSON.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(
        f"[M08] Complete: 87 compounds | Front1(all86)={ranked['cohort_counts']['front1_all86_count']} | "
        f"Front1(phyto67)={ranked['cohort_counts']['front1_phyto67_count']} | "
        f"Front1(phyto_clean26)={ranked['cohort_counts']['front1_phyto_clean26_count']} | "
        f"Strict phyto shortlist={ranked['cohort_counts']['strict_phyto_shortlist_count']}"
    )


if __name__ == "__main__":
    main()
