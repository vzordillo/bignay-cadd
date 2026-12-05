"""Chapter 07: Physicochemical space, structural alerts, and ADMET-AI profiling."""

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
    desc_json = json.loads((ROOT / "records/screening/descriptors_87.json").read_text(encoding="utf-8"))
    admet_json = json.loads((ROOT / "records/screening/admet_ai_87.json").read_text(encoding="utf-8"))

    _ds = desc_json["cohort_summary"]
    _as = admet_json["cohort_summary"]

    mo.md(
        f"""
        # 07 — Physicochemical Space, Structural Alerts & ADMET Profiling

        RDKit physicochemical descriptors, medicinal-chemistry alert catalogs (`PAINS` `480` rules, `BRENK` `105` rules),
        synthetic accessibility (`SA_Score`), and `ADMET-AI 2.0.1` graph neural network predictions (`104` endpoints)
        across all `87` compounds (`53` plant-documented, `33` not documented in plants, `1` reference `PRA`):

        - **Oral drug-likeness rules (`N = 87`):** Lipinski Ro5 (`<= 1` violation) `{_ds["lipinski_pass_all"]}/87`,
          Veber `{_ds["veber_pass_all"]}/87`, Egan `{_ds["egan_pass_all"]}/87`; `{_ds["non_acyclic_murcko_scaffolds_all"]}`
          distinct non-acyclic Murcko scaffolds.
        - **Structural alerts:** `PAINS` flagged `{_ds["pains_flagged_all"]}/87` (`DPR` azo); `BRENK` flagged
          `{_ds["brenk_flagged_all"]}/87` (primarily long aliphatic chains and isolated alkenes in lipids/polyenes);
          **`{_ds["medchem_clean_all"]}/87` overall** (`{_ds["medchem_clean_plant_documented"]}/53` plant-documented) have `0` PAINS and `0` BRENK alerts.
        - **`ADMET-AI` predicted probabilities (`>= 0.5` across `87` compounds):** `HIA = {_as["hia_ge_0_5_all87"]}/87`,
          `hERG = {_as["herg_ge_0_5_all87"]}/87`, `DILI = {_as["dili_ge_0_5_all87"]}/87`, `AMES = {_as["ames_ge_0_5_all87"]}/87`,
          `ClinTox = {_as["clintox_ge_0_5_all87"]}/87` *(hypothesis-generating ML predictions, not measured toxicity)*.
        """
    )
    return admet_json, desc_json, master_df


@app.cell
def _(ROOT, mo):
    mo.image(
        src=(ROOT / "outputs/figures/fig6_druglikeness_pose_convergence_and_admet.png").read_bytes(),
        caption="Figure 6. Physicochemical space (cLogP vs. TPSA), pairwise cross-engine pose agreement and orientation spread, and split oral-absorption vs. toxicity ADMET-AI heatmaps.",
    )
    return


@app.cell
def _(master_df, mo):
    _cols = [
        "consensus_rank",
        "code",
        "compound_name",
        "documented_in_plants",
        "mw_da",
        "clogp",
        "tpsa",
        "qed",
        "sa_score",
        "lipinski_pass",
        "pains_alerts",
        "brenk_alerts",
        "medchem_clean",
        "admet_hia",
        "admet_bioavail",
        "admet_herg",
        "admet_dili",
        "admet_ames",
        "admet_clintox",
    ]
    mo.vstack(
        [
            mo.md("### Physicochemical, Alert & ADMET-AI Summary Table (`N = 87`)"),
            mo.ui.table(master_df[_cols], page_size=18),
        ]
    )
    return


@app.cell
def _(mo):
    adm_btn = mo.ui.run_button(label="Verify descriptor & ADMET-AI record integrity")
    adm_btn
    return (adm_btn,)


@app.cell
def _(ROOT, adm_btn, mo, subprocess, sys):
    mo.stop(not adm_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_post_docking_analysis.py", "-k", "descriptors", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
