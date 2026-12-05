"""Chapter 01: Compound library curation, primary-literature trace, and plant occurrence."""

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
    from rdkit import Chem
    from rdkit.Chem import Draw

    ROOT = Path(__file__).resolve().parents[1]
    return Chem, Draw, Path, ROOT, json, mo, pd, subprocess, sys


@app.cell
def _(ROOT, json, mo, pd):
    lib_df = pd.read_csv(ROOT / "records/curation/compound_library.csv")
    lit_df = pd.read_csv(ROOT / "records/curation/literature_provenance_audit.csv")
    plant_df = pd.read_csv(ROOT / "records/curation/plant_occurrence_audit.csv")
    master_df = pd.read_csv(ROOT / "records/bignay_87_results.csv")
    lib_audit = json.loads((ROOT / "records/curation/compound_library.json").read_text(encoding="utf-8"))
    lit_audit = json.loads((ROOT / "records/curation/literature_provenance_audit.json").read_text(encoding="utf-8"))
    plant_audit = json.loads((ROOT / "records/curation/plant_occurrence_audit.json").read_text(encoding="utf-8"))

    _cnt = lib_audit["counts"]
    _p_cnt = plant_audit["documented_in_plants_counts"]
    _scope_cnt = plant_audit["plant_hit_match_scope_counts"]

    mo.md(
        f"""
        # 01 — Compound Library Curation, Literature Trace & Plant Occurrence

        Deterministic curation of the 87-compound *Antidesma bunius* (bignay) library (`1` positive-control
        reference antagonist **`PRA`** + `86` literature-compiled entries) prior to structure-based screening
        and Molecular Dynamics triage:

        - **Exact thesis extraction & PubChem verification:** `{lib_audit["total_entries"]}` entries verified with `0` RDKit parse,
          salt, MMFF94, or duplicate errors; `{_cnt["ionizable_ph7_4_likely_entries"]}` ionizable entries at `pH 7.4`; `{_cnt["cid_name_review_entries"]}` CID-vs-name
          audit items (notably `BUT`: Yelliantty 2022 Table 1 Row 13 *Butylacetate* `C6H12O2` mapped in 2022 Appendix A to PubChem CID `4398339` *Hexanoate* `-1`);
          stereochemical upgrade of `#5 LRG` from flat Appendix A `CID 45027869` to canonical higher-plant `(+)-(7S,8R,8'R)`-lariciresinol 4-O-β-D-glucopyranoside (`CID 11972395`, `0` unassigned centers);
          and `PYR` historical Vina `+6.20` sign typo documented.
        - **Primary-literature cross-validation (`86/86` matched):** `12` entries from Muñoz et al. (2021) Table 5 (`HS-GC-MS`),
          `42` from Yelliantty et al. (2022) Table 1 (`GC-MS`), and `32` from Yelliantty et al. (2022) Table 2 (`HPLC-DAD-ESI-MS`);
          all `86` originate from tentative mass-spectrometry library matches (`MSI Level 2/3`) without authentic-standard confirmation.
        - **Standardized plant-occurrence audit (`Documented in plants?` & exact-CID scope):** Queried across **LOTUS**, **COCONUT**, **KNApSAcK**,
          and **NPASS** resolved against **NCBI Taxonomy *Viridiplantae*** (`5,471` unique taxids; `12` ubiquitous metabolites flagged with `taxonomy_query_truncated_at_1000`).
          All `86` library compounds are evaluated together without exclusions: **`Reference: {_p_cnt["Reference"]}`** (`PRA`),
          **`Yes: {_p_cnt["Yes"]}`** (**`{_scope_cnt["exact_cid"]}`** exact-CID *Viridiplantae* matches + **`{_scope_cnt["connectivity_isomer_only"]}`** connectivity-isomer-only matches [`GLC`, `DDA`]),
          and **`No: {_p_cnt["No"]}`**.
        """
    )
    return lib_audit, lib_df, lit_audit, lit_df, master_df, plant_audit, plant_df


@app.cell
def _(mo):
    plant_filter = mo.ui.dropdown(
        options=["All (87)", "Yes (53)", "No (33)", "Reference (1)"],
        value="All (87)",
        label="Filter by Documented in plants?",
    )
    plant_filter
    return (plant_filter,)


@app.cell
def _(master_df, mo, plant_filter):
    _df = master_df.copy()
    if plant_filter.value.startswith("Yes"):
        _df = _df[_df["documented_in_plants"] == "Yes"]
    elif plant_filter.value.startswith("No"):
        _df = _df[_df["documented_in_plants"] == "No"]
    elif plant_filter.value.startswith("Reference"):
        _df = _df[_df["documented_in_plants"] == "Reference"]

    _cols = [
        "code",
        "compound_name",
        "pubchem_cid",
        "modeled_pubchem_cid",
        "documented_in_plants",
        "exact_cid_plant_np_hit",
        "plant_hit_match_scope",
        "plant_species_count",
        "animal_species_count",
        "taxonomy_query_truncated_at_1000",
        "np_databases_matched",
        "ertl_np_likeness",
        "npclassifier_pathway",
        "literature_source",
        "ms_confidence_level",
        "formal_charge",
        "mw_da",
        "rotatable_bonds",
    ]
    mo.vstack(
        [
            mo.md(f"### Curated Library & Plant-Occurrence Table (`{len(_df)}` entries)"),
            mo.ui.table(_df[_cols].reset_index(drop=True), page_size=15),
        ]
    )
    return


@app.cell
def _(ROOT, mo):
    _fig_s7 = mo.image(
        src=(ROOT / "outputs/figures/supplementary/figS7_library_curation_and_thesis_parity.png").read_bytes(),
        caption="Supporting Figure S7. Primary-literature trace, binary plant-occurrence audit, and 2022 thesis Vina/AutoDock4 score parity.",
    )
    _fig_s7
    return


@app.cell
def _(Chem, Draw, lib_df, mo, plant_df):
    code_pick = mo.ui.dropdown(
        options=lib_df["code"].tolist(),
        value="PRA",
        label="Inspect 2D chemical structure & plant-occurrence metadata",
    )
    code_pick
    return (code_pick,)


@app.cell
def _(Chem, Draw, code_pick, lib_df, mo, plant_df):
    _lrow = lib_df[lib_df["code"] == code_pick.value].iloc[0]
    _prow = plant_df[plant_df["code"] == code_pick.value].iloc[0]
    _mol = Chem.MolFromSmiles(_lrow["smiles"])
    _svg = Draw.MolsToGridImage([_mol], molsPerRow=1, subImgSize=(380, 250), useSVG=True)
    _info = mo.md(
        f"""
        ### `{_lrow["code"]}` — {_lrow["source_name"]} (Appendix A CID `{_lrow["pubchem_cid"]}` / Modeled CID `{_prow["modeled_pubchem_cid"]}`)
        - **Formula / MW:** `{_lrow["formula"]}` / `{_lrow["mw_pubchem_da"]} Da`
        - **Documented in plants?:** **`{_prow["documented_in_plants_np_db"]}`** (Scope: `{_prow["plant_hit_match_scope"]}`, Exact-CID plant hit: `{_prow["exact_cid_plant_np_hit"]}`; `{_prow["plant_species_count"]}` plant spp., `{_prow["animal_species_count"]}` animal spp.)
        - **NP databases matched:** `{_prow["np_databases_matched"] or "None"}`
        - **Ertl NP-likeness / NPClassifier:** `{_prow["ertl_np_likeness_score"]}` / `{_prow["npclassifier_pathway"] or "Unclassified"}`
        - **MS confidence:** `{_prow["ms_confidence_level"]}`
        """
    )
    mo.hstack([mo.Html(_svg), _info], widths=[0.42, 0.58])
    return


@app.cell
def _(mo):
    audit_btn = mo.ui.run_button(label="Run library curation integrity tests (test_compound_library.py)")
    audit_btn
    return (audit_btn,)


@app.cell
def _(ROOT, audit_btn, mo, subprocess, sys):
    mo.stop(not audit_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_compound_library.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
