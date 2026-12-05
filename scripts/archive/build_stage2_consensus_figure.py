"""Generate publication Figure 5: Stage 2 Multi-Method Validation & Full-87 Consensus (Aligned Metrics & M01c Provenance)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RXD_ENCH = ROOT / "records" / "validation" / "enrichment_q9y271_rxdock.json"
CONS_ENCH = ROOT / "records" / "validation" / "enrichment_q9y271_consensus.json"
CONS_87_CSV = ROOT / "records" / "archive" / "orthogonal_consensus_87.csv"
CONS_87_JSON = ROOT / "records" / "archive" / "orthogonal_consensus_87.json"
OUT_PNG = ROOT / "outputs" / "figures" / "fig5_orthogonal_consensus_ad4_rxdock.png"


def _prov_short_tag(r: dict[str, str]) -> str:
    tag = r["documented_in_plants_np_db"]
    if tag == "Reference":
        return "(Ref)"
    if tag == "Yes":
        return "(Plant: Yes)"
    return "(Plant: No)"


def main() -> None:
    rxd_e = json.loads(RXD_ENCH.read_text(encoding="utf-8"))
    cons_e = json.loads(CONS_ENCH.read_text(encoding="utf-8"))
    cons_meta = json.loads(CONS_87_JSON.read_text(encoding="utf-8"))
    with CONS_87_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows_87 = list(csv.DictReader(handle))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
        }
    )

    fig = plt.figure(figsize=(15.8, 11.4), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.0, 1.12],
        width_ratios=[1.0, 1.05],
        hspace=0.34,
        wspace=0.25,
        left=0.145,
        right=0.975,
        top=0.905,
        bottom=0.06,
    )

    fig.suptitle(
        "Stage 2 Multi-Method Validation & Full-87 Consensus on Human CysLT1R (PDB 6RZ4, Q9Y271)",
        fontsize=13.4,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.935,
        "Three scoring approaches across two docking engines (AutoDock Vina 1.2.7 [Vina & AD4 maps] + RxDock 2013.1.1), matched seeds 101-303",
        ha="center",
        fontsize=9.8,
        color="#334155",
    )

    # ------------------------------------------------------------------
    # Panel A: M04b v2 ROC Curves using EXACT formula matching the full-87 ranking
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    dec_cons = cons_e["panel_actives_vs_matched_decoys"]
    mw_null = rxd_e["panel_actives_vs_matched_decoys"]["null_baseline_mw"]
    exact_cons = dec_cons["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]

    curves = [
        (
            exact_cons,
            "#0f766e",
            2.6,
            "-",
            f"3-Method Mean Rank [exact] (AUC={exact_cons['roc_auc']:.3f}, BEDROC={exact_cons['bedroc_alpha20']:.3f}, EF5={exact_cons['ef_5pct']:.2f}x)",
        ),
        (
            dec_cons["single_rxdock_inter"],
            "#2563eb",
            2.1,
            "-",
            f"RxDock SCORE.INTER (AUC={dec_cons['single_rxdock_inter']['roc_auc']:.3f}, BEDROC={dec_cons['single_rxdock_inter']['bedroc_alpha20']:.3f})",
        ),
        (
            dec_cons["single_ad4"],
            "#d97706",
            1.9,
            "--",
            f"AutoDock4 maps (AUC={dec_cons['single_ad4']['roc_auc']:.3f}, BEDROC={dec_cons['single_ad4']['bedroc_alpha20']:.3f})",
        ),
        (
            dec_cons["single_vina"],
            "#7c3aed",
            1.9,
            "-.",
            f"AutoDock Vina (AUC={dec_cons['single_vina']['roc_auc']:.3f}, BEDROC={dec_cons['single_vina']['bedroc_alpha20']:.3f})",
        ),
        (
            mw_null,
            "#64748b",
            1.4,
            ":",
            f"2D Null Baseline: MW (AUC={mw_null['roc_auc']:.3f})",
        ),
    ]
    for m, col, lw, ls, lbl in curves:
        ax_a.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], color=col, lw=lw, ls=ls, label=lbl)
    ax_a.plot([0, 1], [0, 1], color="#cbd5e1", lw=1.0, ls="--", zorder=0)
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.04)
    ax_a.set_xlabel("False Positive Rate (Matched -1 Decoys, n = 110)")
    ax_a.set_ylabel("True Positive Rate (Human CysLT1R Actives, n = 22)")
    ax_a.set_title("A. Retrospective Human CysLT1R Calibration (M04b v2)")
    ax_a.grid(True, alpha=0.22, linestyle=":")
    ax_a.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # Panel B: Full-87 Vina Rank vs Mean Orthogonal Rank (AD4 + RxDock)
    # Color-coded by simple binary plant-occurrence tag (Option A: Yes / No / Ref)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    binary_styles = {
        "Reference": ("#0f766e", "*", 175),
        "Yes": ("#2563eb", "o", 48),
        "No": ("#dc2626", "^", 52),
    }

    for r in rows_87:
        vr = float(r["vina_rank"])
        orth_r = 0.5 * (float(r["ad4_rank"]) + float(r["rxdock_inter_rank"]))
        tag = r["documented_in_plants_np_db"]
        col, mk, sz = binary_styles.get(tag, ("#475569", "s", 42))
        pb_ok = r["posebusters_all3_engines_pass"] == "True"
        edge = "#0f172a" if pb_ok else "#f59e0b"
        lw = 0.7 if pb_ok else 1.7
        ax_b.scatter(vr, orth_r, c=col, marker=mk, s=sz, edgecolors=edge, linewidths=lw, alpha=0.88, zorder=3)

    ax_b.plot([1, 87], [1, 87], color="#94a3b8", lw=1.1, ls="--", zorder=1)
    ax_b.text(72, 78, "Vina = Orthogonal", fontsize=7.8, color="#64748b", rotation=40)

    annotate_specs = {
        "PRA": (20, 2.2, "PRA (#1 all 3)", "right"),
        "LRG": (40, 6.2, "LRG (+6)", "right"),
        "GLC": (24, 11.2, "GLC (#2)", "right"),
        "DPF": (52, 11.0, "DPF (+10)", "right"),
        "THA": (58, 19.5, "THA (+16)", "right"),
        "VTE": (28, 18.5, "VTE (#4)", "right"),
        "STI": (2.5, 36.5, "STI (PB 2/3)", "right"),
        "TNP": (2.5, 45.5, "TNP (-8)", "right"),
        "EBC": (2.5, 55.0, "EBC (V#9->#20, Plant: No)", "right"),
    }
    row_by_code = {r["code"]: r for r in rows_87}
    for code, (tx, ty, text, ha) in annotate_specs.items():
        r = row_by_code[code]
        vr = float(r["vina_rank"])
        orth_r = 0.5 * (float(r["ad4_rank"]) + float(r["rxdock_inter_rank"]))
        weight = "bold" if code in {"PRA", "EBC", "LRG", "GLC"} else "normal"
        txt_col = "#b91c1c" if code == "EBC" else ("#0f766e" if code == "PRA" else "#1e293b")
        ax_b.annotate(
            text,
            xy=(vr, orth_r),
            xytext=(tx, ty),
            fontsize=7.5,
            fontweight=weight,
            color=txt_col,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.84),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8, shrinkA=2, shrinkB=4),
            zorder=5,
        )

    ax_b.set_xlim(91, -2)
    ax_b.set_ylim(91, -3)
    ax_b.set_xlabel("AutoDock Vina Rank (1 = strongest, matched seeds 101-303)")
    ax_b.set_ylabel("Mean Orthogonal Rank: (AD4 + RxDock) / 2")
    rho_va = cons_meta["inter_engine_correlations_full87"]["vina_vs_ad4"]["spearman_rho"]
    rho_vr = cons_meta["inter_engine_correlations_full87"]["vina_vs_rxdock_inter"]["spearman_rho"]
    ax_b.set_title(f"B. Full-87 Rank Shift & Plant NP Occurrence (ρ V-A={rho_va:.2f}, V-R={rho_vr:.2f})")
    ax_b.grid(True, alpha=0.22, linestyle=":")

    leg_elems = [
        Line2D([0], [0], marker="*", color="w", label="Reference drug (PRA)", markerfacecolor="#0f766e", markeredgecolor="#0f172a", markersize=10),
        Line2D([0], [0], marker="o", color="w", label="Documented in plants: Yes (n=53)", markerfacecolor="#2563eb", markeredgecolor="#0f172a", markersize=6.5),
        Line2D([0], [0], marker="^", color="w", label="Documented in plants: No (n=33)", markerfacecolor="#dc2626", markeredgecolor="#0f172a", markersize=6.8),
        Line2D([0], [0], marker="o", color="w", label="Amber ring = fails exact-rep PoseBusters (n=12)", markerfacecolor="#ffffff", markeredgecolor="#f59e0b", markeredgewidth=1.6, markersize=6.5),
    ]
    ax_b.legend(handles=leg_elems, loc="lower right", fontsize=7.2, frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # Panel C (bottom): Top 15 Consensus + EBC (#20)
    # ------------------------------------------------------------------
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], width_ratios=[1.12, 1.0], wspace=0.10)
    ax_c1 = fig.add_subplot(gs_bot[0, 0])
    ax_c2 = fig.add_subplot(gs_bot[0, 1], sharey=ax_c1)

    display_rows = rows_87[:15] + [row_by_code["EBC"]]
    y_pos = np.arange(len(display_rows))
    y_labels = [f"#{r['consensus_rank_final']:>2s} {r['code']:<3s} {_prov_short_tag(r)}" for r in display_rows]

    for idx, r in enumerate(display_rows):
        vr = float(r["vina_rank"])
        ar = float(r["ad4_rank"])
        rr = float(r["rxdock_inter_rank"])
        mr = float(r["consensus_mean_rank_3"])
        lo, hi = min(vr, ar, rr), max(vr, ar, rr)
        line_col = "#fca5a5" if r["code"] == "EBC" else "#cbd5e1"
        ax_c1.plot([lo, hi], [idx, idx], color=line_col, lw=2.4, zorder=1)
        ax_c1.scatter(vr, idx, color="#7c3aed", s=52, marker="o", zorder=3, label="Vina" if idx == 0 else None)
        ax_c1.scatter(ar, idx, color="#d97706", s=52, marker="s", zorder=3, label="AD4" if idx == 0 else None)
        ax_c1.scatter(rr, idx, color="#2563eb", s=56, marker="D", zorder=3, label="RxDock" if idx == 0 else None)
        ax_c1.scatter(mr, idx, color="#0f172a", s=36, marker="|", linewidths=2.2, zorder=4, label="Mean Rank" if idx == 0 else None)

    ax_c1.axhline(14.5, color="#dc2626", ls="--", lw=1.0, alpha=0.7)
    ax_c1.set_yticks(y_pos)
    ax_c1.set_yticklabels(y_labels, fontsize=8.1, family="monospace")
    ax_c1.invert_yaxis()
    ax_c1.set_xlim(0, 32)
    ax_c1.set_xlabel("Method Rank across Full 87-Compound Library (lower = stronger)")
    ax_c1.set_title("C1. Top-15 Consensus + EBC (#20): Per-Method Rank Spread")
    ax_c1.grid(True, axis="x", alpha=0.25, linestyle=":")
    ax_c1.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95, ncol=2)

    # Panel C2: Bar = 3x3 all-seed min cross-method RMSD; Diamond = single-rep min cross-method RMSD; exact PB count
    for idx, r in enumerate(display_rows):
        all_min = float(r["allseed_min_any_pair_rmsd_angstrom"])
        rep_min = float(r["min_inter_engine_rmsd_angstrom"])
        bar_col = "#10b981" if all_min <= 2.0 else ("#f59e0b" if all_min <= 3.5 else "#ef4444")
        ax_c2.barh(idx, all_min, height=0.58, color=bar_col, alpha=0.78, edgecolor="#1e293b", linewidth=0.6, zorder=2)
        ax_c2.plot([all_min, rep_min], [idx, idx], color="#64748b", lw=1.2, zorder=1)
        ax_c2.scatter(rep_min, idx, color="#334155", marker="D", s=26, zorder=3, label="Rep-pose best pair" if idx == 0 else None)
        pb_txt = f"PB {r['posebusters_engines_passed_count']}/3"
        pb_col = "#047857" if r["posebusters_all3_engines_pass"] == "True" else "#b45309"
        ax_c2.text(
            max(all_min, rep_min) + 0.25,
            idx,
            f"{all_min:.2f} / {rep_min:.2f} A | {pb_txt}",
            va="center",
            fontsize=7.4,
            color=pb_col,
            fontweight="bold" if r["code"] in {"PRA", "EBC"} else "normal",
        )

    ax_c2.axvline(2.0, color="#047857", ls="--", lw=1.2, label="2.0 A reference guide")
    ax_c2.axhline(14.5, color="#dc2626", ls="--", lw=1.0, alpha=0.7)
    ax_c2.set_xlim(0, 14.2)
    ax_c2.set_xlabel("Cross-Method Pose Spread (A): Bar = 3x3 All-Seed Min, Diamond = Rep-Pose Min")
    ax_c2.set_title("C2. Pose Uncertainty (Calibrated to PRA) & Exact-Rep PoseBusters QC")
    ax_c2.tick_params(labelleft=False)
    ax_c2.grid(True, axis="x", alpha=0.25, linestyle=":")
    ax_c2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Wrote {OUT_PNG.relative_to(ROOT)} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
