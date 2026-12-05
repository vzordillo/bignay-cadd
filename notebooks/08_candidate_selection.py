"""Chapter 08: Exploratory candidate triage for Molecular Dynamics and free-energy calculations."""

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
def _(ROOT, json, mo, pd):
    master_df = pd.read_csv(ROOT / "records/bignay_87_results.csv")
    master_json = json.loads((ROOT / "records/bignay_87_results.json").read_text(encoding="utf-8"))

    _pc = master_json["consensus_screening_summary"]["pareto_cohort_counts"]
    _by_c = master_df.set_index("code")
    _glc = _by_c.loc["GLC"]
    _vte = _by_c.loc["VTE"]
    _lrg = _by_c.loc["LRG"]
    _sti = _by_c.loc["STI"]

    mo.md(
        f"""
        # 08 — Exploratory Candidate Triage for Molecular Dynamics & Free Energy

        Compound-agnostic multi-criteria evaluation of all `87` physiological `pH 7.4` entries (`PRA` positive-control
        antagonist + `86` library compounds) to select a balanced, diverse panel for upcoming **explicit-solvent
        Molecular Dynamics (MD) simulations** and **binding free-energy (`MM/GBSA` / `MM/PBSA` / alchemical)
        calculations**:

        - **Positive-control reference antagonist (`PRA`):** Scores more favorably than all `86` screened compounds across Vina,
          AutoDock4, and RxDock (`3/3` PoseBusters, `7/7` crystal polar anchors, `>99%` matched decoys beaten); serves as the
          positive-control complex for MD pocket-stability and free-energy benchmarking.
        - **No arbitrary pass/fail shortlist cutoffs:** All `86` ranked library compounds (`#1`–`#86`) are presented transparently
          side-by-side across Top Overall and Top Plant-Documented (`Yes = 53`: `51` exact-CID + `2` connectivity-only) views
          (`{_pc["front1_all86_count"]}` non-dominated `3`-seed Pareto Front 1 compounds across all `86`; `{_pc["front1_plant_yes_count"]}`
          within the `53` plant-documented subset).
        - **Balanced structural hypotheses to test in MD:**
          1. Lipophilic plant terpenoids & sterols (`#2 SQU`, `#3 VTE`, `#4 RHA`, `#6 STI` AD4 pose, `#13 TET`) show two-engine sub-pocket
             agreement alongside head-to-tail channel flips across all `27` seed pairs (`VTE`: `Vina–RxDock {_vte["med_rmsd_vina_rxdock_A"]:.2f} Å` vs.
             `med27 {_vte["med27_cross_method_rmsd_A"]:.2f} Å`; `STI`: `Vina–AD4 {_sti["med_rmsd_vina_ad4_A"]:.2f} Å` vs. `med27 {_sti["med27_cross_method_rmsd_A"]:.2f} Å`),
             motivating orientation-resolved MD seeding.
          2. Stereodefined polar plant lignan glucoside `#5 LRG` (`CID 11972395`, RxDock `#1` at `{_lrg["rxdock_inter_score"]:.2f}`, `{int(_lrg["posebusters_pass_count"])}/3`
             PoseBusters pass, `{_lrg["pct_actives_beaten_rxdock"]:.1f}%` Q9Y271 actives beaten in RxDock `SCORE.INTER`) establishes polar contacts including `Tyr104`
             and `W2111` (`{int(_lrg["w2111_hbond_seeds"])}/3` seeds, `ΔVina = {_lrg["delta_waters_minus_dry_kcal_mol"]:+.2f} kcal/mol`) with tight `Vina–RxDock` agreement
             (`{_lrg["med_rmsd_vina_rxdock_A"]:.2f} Å`, `med27 = {_lrg["med27_cross_method_rmsd_A"]:.2f} Å`, `min27 = {_lrg["allseed_min_cross_method_rmsd_A"]:.2f} Å`).
          3. Amphiphilic bile acid `#1 GLC` (Vina `#1`, AD4 `#3`, RxDock `#2`; `Vina–RxDock {_glc["med_rmsd_vina_rxdock_A"]:.2f} Å`, `med27 = {_glc["med27_cross_method_rmsd_A"]:.2f} Å`,
             `min27 = {_glc["allseed_min_cross_method_rmsd_A"]:.2f} Å`) matches plant NP databases solely via connectivity isomer `CID 45109806` (`exact_cid_plant_np_hit = False`),
             requiring authentic-standard LC-MS/MS verification prior to biological attribution.
        """
    )
    return master_df, master_json


@app.cell
def _(master_df, mo):
    _cols = [
        "consensus_rank",
        "plant_documented_rank",
        "code",
        "compound_name",
        "documented_in_plants",
        "plant_hit_match_scope",
        "plant_species_count",
        "consensus_mean_rank",
        "vina_rank",
        "ad4_rank",
        "rxdock_inter_rank",
        "waters_vina_kcal_mol",
        "posebusters_pass_count",
        "med_rmsd_vina_ad4_A",
        "med_rmsd_vina_rxdock_A",
        "med_rmsd_ad4_rxdock_A",
        "med27_cross_method_rmsd_A",
        "allseed_min_cross_method_rmsd_A",
        "vina_cluster1_occupancy",
        "knt_polar_anchors_best_pb_valid",
        "pareto_layer_all86",
        "qed",
        "medchem_clean",
    ]
    _top_all = master_df.head(20)[_cols]
    _top_plant = master_df[master_df["documented_in_plants"].isin(["Reference", "Yes"])].head(16)[_cols]

    mo.vstack(
        [
            mo.md("### Side-by-Side Triage View A: Top 20 Overall Consensus (`PRA` + All Library Entries)"),
            mo.ui.table(_top_all.reset_index(drop=True), page_size=20),
            mo.md("### Side-by-Side Triage View B: Reference `PRA` + Top 15 Plant-Documented (`Yes`) Candidates"),
            mo.ui.table(_top_plant.reset_index(drop=True), page_size=16),
        ]
    )
    return


@app.cell
def _(mo):
    triage_btn = mo.ui.run_button(label="Verify master results & Pareto ranking unit tests")
    triage_btn
    return (triage_btn,)


@app.cell
def _(ROOT, mo, subprocess, sys, triage_btn):
    mo.stop(not triage_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_stage2_orthogonal_docking.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
