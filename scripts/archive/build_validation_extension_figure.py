"""Build publication Figure 4 (M04b enrichment, M05b hydrated sensitivity, M07b ADMET-AI) and manifest."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bignay_cadd.docking import sha256_file


ROOT = Path(__file__).resolve().parents[2]
BENCH_V1_JSON = ROOT / "records" / "archive" / "enrichment-6rz4-benchmark.json"
BENCH_V1_CSV = ROOT / "records" / "archive" / "enrichment-6rz4-benchmark.csv"
BENCH_V2_JSON = ROOT / "records" / "validation" / "enrichment_q9y271_vina.json"
BENCH_V2_CSV = ROOT / "records" / "validation" / "enrichment_q9y271_vina.csv"
BENCH_V2_PREP_JSON = ROOT / "records" / "validation" / "enrichment_q9y271_prep.json"
LIT_CSV = ROOT / "records" / "curation" / "literature_provenance_audit.csv"
LIT_JSON = ROOT / "records" / "curation" / "literature_provenance_audit.json"
RANK_V2_CSV = ROOT / "records" / "archive" / "candidate_prioritization_v2.csv"
RANK_V2_JSON = ROOT / "records" / "archive" / "candidate_prioritization_v2.json"
STAGE2_JSON = ROOT / "records" / "stage2-engine-feasibility.json"
WATERS_CSV = ROOT / "records" / "screening" / "screening_28_vina_waters.csv"
WATERS_JSON = ROOT / "records" / "screening" / "screening_28_vina_waters.json"
PARITY_CSV = ROOT / "records" / "screening" / "pose_qc_parity_28.csv"
PARITY_JSON = ROOT / "records" / "screening" / "pose_qc_parity_28.json"
ADMET_CSV = ROOT / "records" / "screening" / "admet_ai_87.csv"
ADMET_JSON = ROOT / "records" / "screening" / "admet_ai_87.json"
PRIO_CSV = ROOT / "records" / "archive" / "candidate_prioritization_v1.csv"

FIG4_PATH = ROOT / "outputs" / "figures" / "fig4_validation_enrichment_waters_admet.png"
MANIFEST_JSON = ROOT / "records" / "validation_extensions_manifest.json"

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

PROVENANCE_SHORT_LABELS = {
    "reference_drug": "Reference (PRA)",
    "phytochemical_or_volatile_or_lipid_candidate": "Phytochemical / lipid",
    "mammalian_steroid_bile_or_prostaglandin_suspect": "Mammalian suspect",
    "synthetic_dye_surfactant_or_reagent_suspect": "Synthetic suspect",
}

FOCAL_ADMET_CODES = ("PRA", "EBC", "GLC", "VTE", "STI", "SQU", "RHA", "TNP", "EPI", "DPR", "LRG", "DBA")
ADMET_COLS = (
    ("HIA_Hou", "HIA"),
    ("Bioavailability_Ma", "Bioavail"),
    ("BBB_Martins", "BBB"),
    ("PAMPA_NCATS", "PAMPA"),
    ("CYP3A4_Veith", "CYP3A4"),
    ("hERG", "hERG"),
    ("AMES", "AMES"),
    ("DILI", "DILI"),
    ("ClinTox", "ClinTox"),
)


def _draw_panel_a_enrichment(ax: plt.Axes, bench: dict[str, Any]) -> None:
    em_dec = bench["enrichment_metrics"]["actives_vs_matched_decoys"]
    em_ina = bench["enrichment_metrics"]["actives_vs_confirmed_inactives"]
    m_dec_vina = em_dec["vina_score"]
    m_dec_tan = em_dec["knt_tanimoto"]
    m_dec_mw = em_dec["null_baseline_mw"]
    m_ina_vina = em_ina["vina_score"]

    ax.plot([0.0, 1.0], [0.0, 1.0], "--", color="#94a3b8", lw=1.0, zorder=1, label="Random (AUC = 0.50)")
    ax.plot(
        m_dec_mw["roc_curve"]["fpr"],
        m_dec_mw["roc_curve"]["tpr"],
        ":",
        color="#64748b",
        lw=1.5,
        zorder=2,
        label=f"Decoys — MW 2D Null (AUC={m_dec_mw['roc_auc']:.3f})",
    )
    ax.plot(
        m_ina_vina["roc_curve"]["fpr"],
        m_ina_vina["roc_curve"]["tpr"],
        "-",
        color="#D55E00",
        lw=2.1,
        zorder=4,
        label=f"Human Inactives — Vina (AUC={m_ina_vina['roc_auc']:.3f})",
    )
    ax.plot(
        m_dec_vina["roc_curve"]["fpr"],
        m_dec_vina["roc_curve"]["tpr"],
        "-",
        color="#0072B2",
        lw=2.1,
        zorder=3,
        label=f"Matched Decoys — Vina (AUC={m_dec_vina['roc_auc']:.3f})",
    )
    ax.plot(
        m_dec_tan["roc_curve"]["fpr"],
        m_dec_tan["roc_curve"]["tpr"],
        "--",
        color="#009E73",
        lw=1.7,
        zorder=3,
        label=f"Matched Decoys — KNT Tan. (AUC={m_dec_tan['roc_auc']:.3f})",
    )

    ebc_c = bench["matched_protocol_thesis_comparators"]["EBC"]
    stats_txt = (
        "Strict human Q9Y271 (22 actives, 7 AIDs):\n"
        f"Decoys (N=110): Vina AUC={m_dec_vina['roc_auc']:.3f} [{m_dec_vina['roc_auc_95ci'][0]:.2f},{m_dec_vina['roc_auc_95ci'][1]:.2f}], "
        f"BEDROC={m_dec_vina['bedroc_alpha20']:.3f} (MW null={m_dec_mw['roc_auc']:.2f})\n"
        f"Inactives (N=24): Vina AUC={m_ina_vina['roc_auc']:.3f} (cLogP null={em_ina['null_baseline_clogp']['roc_auc']:.2f})\n"
        f"PRA ctrl={bench['pra_crystal_control']['vina_score_kcal_mol']:.2f} (0.740 Å) | "
        f"EBC={ebc_c['matched_vina_score_kcal_mol']:.2f} (0% act / 48% neut dec)"
    )
    ax.text(
        0.98,
        0.02,
        stats_txt,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.95},
        zorder=5,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.25), fontsize=6.7, frameon=True, framealpha=0.92)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("A. Strict Human CysLT1R (Q9Y271) Enrichment (M04b v2)")
    ax.grid(alpha=0.25, linestyle=":")


def _draw_panel_b_hydrated(
    ax: plt.Axes,
    waters_rows: list[dict[str, Any]],
    waters_json: dict[str, Any],
) -> None:
    lims = [-13.8, -6.0]
    ax.plot(lims, lims, "--", color="#64748b", lw=1.1, zorder=1)

    water_hb_states = set(waters_json["execution_summary"]["states_with_w2106_or_w2111_consensus_hbond"])

    for prov in (
        "phytochemical_or_volatile_or_lipid_candidate",
        "mammalian_steroid_bile_or_prostaglandin_suspect",
        "synthetic_dye_surfactant_or_reagent_suspect",
        "reference_drug",
    ):
        sub = [r for r in waters_rows if r["provenance_category_flag"] == prov]
        if not sub:
            continue
        ax.scatter(
            [float(r["dry_median_top1_kcal_mol"]) for r in sub],
            [float(r["waters_median_top1_kcal_mol"]) for r in sub],
            c=PROVENANCE_COLORS[prov],
            marker=PROVENANCE_MARKERS[prov],
            s=72 if prov == "reference_drug" else 48,
            alpha=0.92,
            edgecolors="#111111" if prov == "reference_drug" else "white",
            linewidths=0.8,
            zorder=4 if prov == "reference_drug" else 3,
            label=PROVENANCE_SHORT_LABELS[prov],
        )

    hb_rows = [r for r in waters_rows if r["state_id"] in water_hb_states]
    ax.scatter(
        [float(r["dry_median_top1_kcal_mol"]) for r in hb_rows],
        [float(r["waters_median_top1_kcal_mol"]) for r in hb_rows],
        facecolors="none",
        edgecolors="#0f172a",
        marker="o",
        s=125,
        linewidths=1.4,
        zorder=5,
        label="Consensus W:2106/2111 H-bond (N=7)",
    )

    ann_offsets = {
        "PRA": (14, 10),
        "GLC": (-36, -18),
        "SQU": (18, -22),
        "VTE": (-26, 26),
        "EBC": (-36, -16),
        "TNP": (-42, 14),
        "DPR": (16, 18),
        "EPI": (-28, -22),
        "MLA": (16, 10),
    }
    by_code = {r["parent_code"]: r for r in waters_rows}
    for code, (dx, dy) in ann_offsets.items():
        r = by_code[code]
        ax.annotate(
            code,
            xy=(float(r["dry_median_top1_kcal_mol"]), float(r["waters_median_top1_kcal_mol"])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if code in {"PRA", "EBC"} else "normal",
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.75},
            zorder=6,
        )

    corr_all = waters_json["correlations"]["dry_vs_waters_all28"]
    corr_ex = waters_json["correlations"]["dry_vs_waters_excl_pra27"]
    ax.text(
        0.03,
        0.97,
        (
            f"All 28 states: Spearman rho={corr_all['spearman_rho']:.3f}, tau={corr_all['kendall_tau']:.3f}\n"
            f"Excl. PRA (N=27): rho={corr_ex['spearman_rho']:.3f} | Beat PRA: 0/27\n"
            f"EBC: -8.77 -> -9.00 kcal/mol (5/5 W:HOH2111 H-bond)"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.95},
        zorder=5,
    )
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Dry 6RZ4 Median Top-1 Vina Score (kcal/mol)")
    ax.set_ylabel("Hydrated (+W:2106, W:2111) Median Vina (kcal/mol)")
    ax.set_title("B. Hydrated-Pocket Sensitivity (28 States x 5 Seeds, M05b)")
    ax.grid(alpha=0.25, linestyle=":")


def _draw_panel_c_admet(
    ax: plt.Axes,
    admet_rows: list[dict[str, Any]],
    prio_by_code: dict[str, dict[str, Any]],
) -> None:
    by_code = {r["code"]: r for r in admet_rows}
    mat = np.zeros((len(FOCAL_ADMET_CODES), len(ADMET_COLS)), dtype=float)
    row_labels: list[str] = []
    for i, code in enumerate(FOCAL_ADMET_CODES):
        ar = by_code[code]
        pr = prio_by_code[code]
        rank_i = int(float(pr["refined_branch_rank"]))
        if code == "PRA":
            tag = "Ref"
        elif code == "EBC":
            tag = "Provis."
        elif pr["provenance_category_flag"].startswith("mammalian"):
            tag = "Mamm."
        elif pr["provenance_category_flag"].startswith("synthetic"):
            tag = "PAINS" if int(pr["pains_alert_count"]) > 0 else "Synth."
        else:
            tag = "Phyto"
        row_labels.append(f"{code} (#{rank_i} {tag})")
        for j, (col_key, _) in enumerate(ADMET_COLS):
            mat[i, j] = float(ar[col_key])

    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(ADMET_COLS)))
    ax.set_xticklabels([disp for _, disp in ADMET_COLS], fontsize=7.6, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(FOCAL_ADMET_CODES)))
    ax.set_yticklabels(row_labels, fontsize=7.7)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 0.56 else "#0f172a"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=6.7,
                fontweight="bold" if (i in (0, 1) and j in (0, 5, 7, 8)) else "normal",
            )

    # Subtle dividers: PK absorption (cols 0..3) vs CYP/Toxicity (cols 4..8), and PRA/EBC vs remaining rows
    ax.axvline(3.5, color="#0f172a", lw=1.2, ls="--")
    ax.axhline(1.5, color="#0f172a", lw=1.4, ls="-")
    ax.set_title("C. ADMET-AI Supervised PK & Risk Probabilities (M07b)")

    cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
    cbar.set_label("Predicted Probability", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.overwrite and (FIG4_PATH.exists() or MANIFEST_JSON.exists()):
        raise FileExistsError("Figure 4 or validation_extensions_manifest.json already exists; pass --overwrite.")

    bench = json.loads(BENCH_V2_JSON.read_text(encoding="utf-8"))
    bench_v1 = json.loads(BENCH_V1_JSON.read_text(encoding="utf-8"))
    waters_json = json.loads(WATERS_JSON.read_text(encoding="utf-8"))
    parity_json = json.loads(PARITY_JSON.read_text(encoding="utf-8"))
    admet_json = json.loads(ADMET_JSON.read_text(encoding="utf-8"))
    bench_prep = json.loads(BENCH_V2_PREP_JSON.read_text(encoding="utf-8"))
    lit_json = json.loads(LIT_JSON.read_text(encoding="utf-8"))
    rank_v2_json = json.loads(RANK_V2_JSON.read_text(encoding="utf-8"))

    with WATERS_CSV.open("r", encoding="utf-8", newline="") as handle:
        waters_rows = list(csv.DictReader(handle))
    with ADMET_CSV.open("r", encoding="utf-8", newline="") as handle:
        admet_rows = list(csv.DictReader(handle))
    with PRIO_CSV.open("r", encoding="utf-8", newline="") as handle:
        prio_by_code = {r["code"]: r for r in csv.DictReader(handle)}

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.2, "axes.labelsize": 9.0})
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.7), gridspec_kw={"width_ratios": [1.05, 1.05, 1.12]})
    _draw_panel_a_enrichment(axes[0], bench)
    _draw_panel_b_hydrated(axes[1], waters_rows, waters_json)
    _draw_panel_c_admet(axes[2], admet_rows, prio_by_code)

    FIG4_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG4_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    em_dec = bench["enrichment_metrics"]["actives_vs_matched_decoys"]
    em_ina = bench["enrichment_metrics"]["actives_vs_confirmed_inactives"]
    manifest = {
        "generated_at_utc": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "milestone": "Phase4_ValidationExtensions_Stage1V2",
        "target_accession": bench["target_accession"],
        "receptor_uniprot_match": bench["receptor_uniprot_match"],
        "highlights": {
            "m01b_matched_non_ref_literature": lit_json["matched_non_reference_entries"],
            "m04b_v2_human_actives": bench["cohort_summary"]["active_diverse_count"],
            "m04b_v2_decoys_vina_roc_auc": em_dec["vina_score"]["roc_auc"],
            "m04b_v2_decoys_mw_null_roc_auc": em_dec["null_baseline_mw"]["roc_auc"],
            "m04b_v2_decoys_vina_bedroc20": em_dec["vina_score"]["bedroc_alpha20"],
            "m04b_v2_inactives_vina_roc_auc": em_ina["vina_score"]["roc_auc"],
            "m04b_v2_inactives_clogp_null_roc_auc": em_ina["null_baseline_clogp"]["roc_auc"],
            "m04b_v2_pra_rmsd_angstrom": bench["pra_crystal_control"]["crystal_knt_rmsd_angstrom"],
            "m04b_v2_ebc_matched_vina": bench["matched_protocol_thesis_comparators"]["EBC"]["matched_vina_score_kcal_mol"],
            "m04b_v2_ebc_pct_beating_neutral_decoys": bench["matched_protocol_thesis_comparators"]["EBC"]["pct_beating_neutral_ebc_decoys_vina"],
            "m05b_total_jobs": waters_json["execution_summary"]["total_jobs"],
            "m05b_spearman_rho_all28": waters_json["correlations"]["dry_vs_waters_all28"]["spearman_rho"],
            "m05b_pra_waters_rmsd_angstrom": waters_json["execution_summary"]["pra_deprot_waters_crystal_median_rmsd_angstrom"],
            "m06b_posebusters_strict_pass": parity_json["posebusters_summary"]["all_poses_strict_pass_count"],
            "m06b_prolif_spearman_rho": parity_json["prolif_summary"]["m06_vs_prolif_tanimoto_correlation_28"]["spearman_rho"],
            "m07b_total_compounds": admet_json["cohort_summary"]["total_compounds"],
            "m07b_prediction_columns": admet_json["cohort_summary"]["prediction_column_count"],
            "m08b_refined_posebusters_seed101_failures": rank_v2_json["pose_qc_summary_clarified"]["refined_states_failing_posebusters_seed101_count"],
        },
        "artifacts": {
            "fig4_validation_enrichment_waters_admet": {
                "path": str(FIG4_PATH.relative_to(ROOT)),
                "sha256": sha256_file(FIG4_PATH),
                "bytes": FIG4_PATH.stat().st_size,
            },
            "m01b_literature_audit_csv": {"path": str(LIT_CSV.relative_to(ROOT)), "sha256": sha256_file(LIT_CSV)},
            "m01b_literature_audit_json": {"path": str(LIT_JSON.relative_to(ROOT)), "sha256": sha256_file(LIT_JSON)},
            "m04b_v1_benchmark_csv": {"path": bench_v1["output_files"]["csv"], "sha256": sha256_file(BENCH_V1_CSV)},
            "m04b_v2_prep_library_csv": {"path": bench_prep["library_csv"], "sha256": sha256_file(ROOT / bench_prep["library_csv"])},
            "m04b_v2_benchmark_csv": {"path": bench["output_files"]["csv"], "sha256": sha256_file(BENCH_V2_CSV)},
            "m04b_v2_benchmark_json": {"path": str(BENCH_V2_JSON.relative_to(ROOT)), "sha256": sha256_file(BENCH_V2_JSON)},
            "m05b_waters_csv": {"path": waters_json["output_files"]["csv"], "sha256": sha256_file(WATERS_CSV)},
            "m05b_waters_json": {"path": str(WATERS_JSON.relative_to(ROOT)), "sha256": sha256_file(WATERS_JSON)},
            "m06b_parity_csv": {"path": parity_json["output_files"]["csv"], "sha256": sha256_file(PARITY_CSV)},
            "m06b_parity_json": {"path": str(PARITY_JSON.relative_to(ROOT)), "sha256": sha256_file(PARITY_JSON)},
            "m07b_admet_csv": {"path": admet_json["output_files"]["csv"], "sha256": sha256_file(ADMET_CSV)},
            "m07b_admet_json": {"path": str(ADMET_JSON.relative_to(ROOT)), "sha256": sha256_file(ADMET_JSON)},
            "m08b_ranking_v2_csv": {"path": str(RANK_V2_CSV.relative_to(ROOT)), "sha256": sha256_file(RANK_V2_CSV)},
            "m08b_ranking_v2_json": {"path": str(RANK_V2_JSON.relative_to(ROOT)), "sha256": sha256_file(RANK_V2_JSON)},
            "stage2_engine_feasibility_json": {"path": str(STAGE2_JSON.relative_to(ROOT)), "sha256": sha256_file(STAGE2_JSON)},
        },
    }
    mode = "w" if args.overwrite else "x"
    with MANIFEST_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(
        f"Wrote {FIG4_PATH.relative_to(ROOT)} ({FIG4_PATH.stat().st_size} bytes, "
        f"sha256={manifest['artifacts']['fig4_validation_enrichment_waters_admet']['sha256'][:12]})"
    )


if __name__ == "__main__":
    main()
