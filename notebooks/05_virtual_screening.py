"""Chapter 05: Multi-method consensus virtual screening and bridging-water sensitivity."""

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
    waters_json = json.loads((ROOT / "records/screening/screening_28_vina_waters.json").read_text(encoding="utf-8"))

    _corrs = master_json["consensus_screening_summary"]["inter_method_correlations_library_86"]
    _by_code = master_df.set_index("code")
    _pra = _by_code.loc["PRA"]
    _lrg = _by_code.loc["LRG"]
    _epi = _by_code.loc["EPI"]
    _dba = _by_code.loc["DBA"]

    mo.md(
        f"""
        # 05 — Multi-Method Consensus Virtual Screening & Hydrated Sensitivity

        All `86` physiological `pH 7.4` bignay library compounds plus positive-control reference antagonist `PRA`
        were screened across AutoDock Vina `1.2.7`, AutoDock4 (`AutoGrid4` maps), and RxDock `2013.1.1` using a uniform
        `3`-seed protocol (`seeds 101, 202, 303`) in the primary dry `6RZ4` pocket, complemented by a uniform `3`-seed
        retained-water (`+W2106, W2111`) sensitivity check on `28` representative states:

        - **Positive-control reference antagonist (`PRA`):** Scores more favorably than all `86` library compounds in every method
          (`{_pra["vina_score_kcal_mol"]:.2f} kcal/mol` Vina, `{_pra["ad4_score_kcal_mol"]:.2f} kcal/mol` AutoDock4,
          `{_pra["rxdock_inter_score"]:.2f}` RxDock `SCORE.INTER`) and strengthens to `{_pra["waters_vina_kcal_mol"]:.2f} kcal/mol`
          with retained waters (`{int(_pra["w2106_hbond_seeds"])}/3` H-bonds to `W2106` and `{int(_pra["w2111_hbond_seeds"])}/3` to `W2111`).
        - **Library cross-method concordance (`N = 86`):** Vina–AD4 Spearman $\\rho = {_corrs["vina_vs_ad4_spearman"]}$,
          Vina–RxDock $\\rho = {_corrs["vina_vs_rxdock_spearman"]}$, AD4–RxDock $\\rho = {_corrs["ad4_vs_rxdock_spearman"]}$.
        - **Dry vs. +Waters concordance (`N = 28`, `3` seeds):** Spearman $\\rho = {_corrs["waters_vs_dry_28_spearman_3seed"]}$;
          orientation-unbiased retained waters sterically penalize bulky steroids (`EPI` `{_epi["delta_waters_minus_dry_kcal_mol"]:+.2f} kcal/mol`)
          while stabilizing `PRA` (`{_pra["delta_waters_minus_dry_kcal_mol"]:+.2f} kcal/mol`), stereodefined polar lignan glucoside `LRG`
          (`{_lrg["delta_waters_minus_dry_kcal_mol"]:+.2f} kcal/mol`, `{int(_lrg["w2111_hbond_seeds"])}/3` `W2111` H-bonds), and `DBA`
          (`{_dba["delta_waters_minus_dry_kcal_mol"]:+.2f} kcal/mol`, `{int(_dba["w2111_hbond_seeds"])}/3` `W2111` H-bonds).
        """
    )
    return master_df, master_json, waters_json


@app.cell
def _(ROOT, mo):
    mo.vstack(
        [
            mo.image(
                src=(ROOT / "outputs/figures/fig3_consensus_screening_and_calibration.png").read_bytes(),
                caption="Figure 3. Top-15 ranked library consensus (86 compounds, PRA positive control), top-12 plant scaffolds, and single-seed (seed = 101) BioAssay calibration distributions.",
            ),
            mo.image(
                src=(ROOT / "outputs/figures/fig4_binding_modes_3d_and_2d_interactions.png").read_bytes(),
                caption="Figure 4. Paired 3D orthosteric binding modes and predicted 2D contacts for positive-control PRA, #1 GLC, #3 VTE, and stereodefined #5 LRG (CID 11972395).",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    cohort_view = mo.ui.dropdown(
        options=["All 87 compounds", "Documented in plants: Yes (53)", "Documented in plants: No (33)"],
        value="All 87 compounds",
        label="Filter consensus screening table",
    )
    cohort_view
    return (cohort_view,)


@app.cell
def _(cohort_view, master_df, mo):
    _df = master_df.copy()
    if "Yes" in cohort_view.value:
        _df = _df[_df["documented_in_plants"] == "Yes"]
    elif "No" in cohort_view.value:
        _df = _df[_df["documented_in_plants"] == "No"]

    _cols = [
        "consensus_rank",
        "plant_documented_rank",
        "code",
        "compound_name",
        "documented_in_plants",
        "plant_hit_match_scope",
        "consensus_mean_rank",
        "vina_rank",
        "ad4_rank",
        "rxdock_inter_rank",
        "vina_score_kcal_mol",
        "ad4_score_kcal_mol",
        "rxdock_inter_score",
        "waters_vina_kcal_mol",
        "delta_waters_minus_dry_kcal_mol",
        "w2106_hbond_seeds",
        "w2111_hbond_seeds",
    ]
    mo.vstack(
        [
            mo.md(f"### Multi-Method Screening Rankings (`{len(_df)}` rows)"),
            mo.ui.table(_df[_cols].reset_index(drop=True), page_size=20),
        ]
    )
    return


@app.cell
def _(mo):
    scr_btn = mo.ui.run_button(label="Run virtual screening & consensus tests")
    scr_btn
    return (scr_btn,)


@app.cell
def _(ROOT, mo, scr_btn, subprocess, sys):
    mo.stop(not scr_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_virtual_screening.py", "tests/test_stage2_orthogonal_docking.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
