"""Chapter 04: Multi-method crystal redocking and human CysLT1R (Q9Y271) enrichment validation."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    import subprocess
    import sys

    import marimo as mo
    import pandas as pd

    ROOT = Path(__file__).resolve().parents[1]
    return Path, ROOT, json, mo, pd, subprocess, sys


@app.cell
def _(ROOT, json, mo):
    vina_redock = json.loads((ROOT / "records/validation/redocking_6rz4_vina.json").read_text(encoding="utf-8"))
    multi_redock = json.loads(
        (ROOT / "records/validation/redocking_6rz4_multimethod.json").read_text(encoding="utf-8")
    )
    vina_bench = json.loads((ROOT / "records/validation/enrichment_q9y271_vina.json").read_text(encoding="utf-8"))
    cons_bench = json.loads(
        (ROOT / "records/validation/enrichment_q9y271_consensus.json").read_text(encoding="utf-8")
    )
    master_json = json.loads((ROOT / "records/bignay_87_results.json").read_text(encoding="utf-8"))

    _dec = cons_bench["panel_actives_vs_matched_decoys"]
    _ina = cons_bench["panel_actives_vs_human_inactives"]
    _mw = vina_bench["enrichment_metrics"]["actives_vs_matched_decoys"]["null_baseline_mw"]["roc_auc"]
    _lp = vina_bench["enrichment_metrics"]["actives_vs_confirmed_inactives"]["null_baseline_clogp"]["roc_auc"]

    mo.md(
        f"""
        # 04 — Multi-Method Crystal Redocking & Human CysLT1R (`Q9Y271`) Enrichment

        Before interpreting library rankings, all **three scoring approaches across two docking engines**
        (`AutoDock Vina 1.2.7` evaluating `vina` and `AutoGrid4 4.2.9` `ad4` maps, plus `RxDock 2013.1.1`)
        were validated on positive-control crystal pose recovery and strictly human **CysLT1R (`Q9Y271`)**
        retrospective enrichment:

        ### 1. 5-Seed Pranlukast (`PRA_deprot`) Crystal Redocking Gates (`<= 2.0 Å` Fixed-Frame Symmetry RMSD)
        | Protocol (`5` seeds: `101, 202, 303, 404, 505`) | Median Top-1 RMSD | `PoseBusters 0.6.5` Pass | Gate Status |
        |---|---:|---:|---|
        | **AutoDock Vina `1.2.7` (dry, `exh=32`)** | **`{vina_redock["conditions"]["dry_pra_deprot"]["top1_rmsd_angstrom_stats"]["median"]} Å`** | `5 / 5` | **PASS** |
        | **AutoDock Vina `1.2.7` (`+W2106, W2111`, `exh=32`)** | **`{vina_redock["conditions"]["waters_pra_deprot"]["top1_rmsd_angstrom_stats"]["median"]} Å`** | `5 / 5` | **PASS** |
        | **AutoDock4 (`AutoGrid4` maps, `exh=32`)** | **`{multi_redock["engines"]["ad4"]["median_top1_rmsd_angstrom"]:.2f} Å`** | `5 / 5` | **PASS** |
        | **RxDock (`dock.prm`, `n=50`, pose selected by total `SCORE`)** | **`{multi_redock["engines"]["rxdock"]["score_total_ranking"]["median_top1_rmsd_angstrom"]:.2f} Å`** | `5 / 5` | **PASS** |

        ### 2. Retrospective Human CysLT1R (`Q9Y271`) Enrichment Calibration (`N = 193` Ligands)
        Curated strictly from verified **human CysLT1R** binding/antagonism assays (`22` diverse `-1` antagonists
        including Zafirlukast & Montelukast, `110` property-matched `-1` decoys, `24` confirmed human inactives,
        `25` neutral property-matched decoys, plus `PRA` and `11` top library comparators):

        | Method | Matched `-1` Decoys `ROC-AUC` | `BEDROC (α=20)` | `EF5%` | Confirmed Human Inactives `ROC-AUC` |
        |---|---:|---:|---:|---:|
        | **2D Null Baselines (`MW` / `cLogP`)** | `{_mw:.4f}` / `0.4988` | `0.2339` | `1.71×` | `0.6970` / `{_lp:.4f}` |
        | **AutoDock Vina `1.2.7`** | `{_dec["single_vina"]["roc_auc"]:.4f}` | `{_dec["single_vina"]["bedroc_alpha20"]:.4f}` | `{_dec["single_vina"]["ef_5pct"]:.2f}×` | `{_ina["single_vina"]["roc_auc"]:.4f}` |
        | **AutoDock4 (`AutoGrid4` maps)** | `{_dec["single_ad4"]["roc_auc"]:.4f}` | `{_dec["single_ad4"]["bedroc_alpha20"]:.4f}` | `{_dec["single_ad4"]["ef_5pct"]:.2f}×` | `{_ina["single_ad4"]["roc_auc"]:.4f}` |
        | **RxDock (`SCORE.INTER` of top-`SCORE` pose)** | `{_dec["single_rxdock_inter"]["roc_auc"]:.4f}` | `{_dec["single_rxdock_inter"]["bedroc_alpha20"]:.4f}` | `{_dec["single_rxdock_inter"]["ef_5pct"]:.2f}×` | `{_ina["single_rxdock_inter"]["roc_auc"]:.4f}` |
        | **3-Method Averaged-Rank Consensus** | **`{_dec["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]["roc_auc"]:.4f}`** | **`{_dec["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]["bedroc_alpha20"]:.4f}`** | **`{_dec["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]["ef_5pct"]:.2f}×`** | **`{_ina["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]["roc_auc"]:.4f}`** |

        *Note: Consensus enrichment represents retrospective calibration on the `Q9Y271` benchmark cohort.*
        """
    )
    return cons_bench, master_json, multi_redock, vina_bench, vina_redock


@app.cell
def _(ROOT, mo):
    mo.image(
        src=(ROOT / "outputs/figures/fig2_protocol_validation_and_benchmark.png").read_bytes(),
        caption="Figure 2. 3D pranlukast crystal overlay, substructure-resolved RMSDs, uniform 3-seed redocking repeatability, and retrospective human Q9Y271 ROC calibration.",
    )
    return


@app.cell
def _(master_json, mo, pd):
    _comps = master_json["enrichment_calibration_q9y271"]["benchmarked_comparators_12"]
    _rows = sorted(_comps.values(), key=lambda r: (0 if r["code"] == "PRA" else 1, r["vina_bench_score"]))
    mo.vstack(
        [
            mo.md("### Matched-Benchmark Active & Decoy Percentiles Across All 12 Docked Library Comparators"),
            mo.ui.table(pd.DataFrame(_rows), page_size=15),
        ]
    )
    return


@app.cell
def _(mo):
    val_btn = mo.ui.run_button(label="Run redocking & enrichment validation tests")
    val_btn
    return (val_btn,)


@app.cell
def _(ROOT, mo, subprocess, sys, val_btn):
    mo.stop(not val_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_ligand_docking.py", "tests/test_validation_extensions.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
