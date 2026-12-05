"""Chapter 03: Physiological pH 7.4 ligand microstates and 3D conformer preparation."""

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
    import matplotlib.pyplot as plt
    import pandas as pd
    import py3Dmol
    from rdkit import Chem
    from rdkit.Chem import Draw

    ROOT = Path(__file__).resolve().parents[1]
    return Chem, Draw, Path, ROOT, json, mo, pd, plt, py3Dmol, subprocess, sys


@app.cell
def _(ROOT, json, mo):
    pilot_prep = json.loads((ROOT / "records/validation/pilot_ligands_prep.json").read_text(encoding="utf-8"))
    lib_prep = json.loads((ROOT / "records/screening/ligand_states_111_prep.json").read_text(encoding="utf-8"))
    mo.md(
        f"""
        # 03 — Physiological `pH 7.4` Ligand Microstates & 3D Conformer Preparation

        All ligand structures are generated unbiased from audited SMILES strings (never initialized from
        crystallographic `KNT` coordinates; reference `inputs/reference/6rz4/knt_crystal.sdf` remains untouched
        at SHA-256 `{pilot_prep["reference_crystal_sha256_verified"][:12]}...`):

        - **Conformer search & force field:** `RDKit ETKDGv3` (`seed={lib_prep["settings"]["seed"]}`,
          `numConfs={lib_prep["settings"]["num_confs"]}`), `MMFF94` optimization (`maxIters={lib_prep["settings"]["max_iters"]}`),
          with **`{lib_prep["fallback_uff_count"]}` UFF fallbacks** across all `{lib_prep["total_states"]}` states.
        - **Microstates & stereochemical curation across 87 compounds (`111` prepared states):** `62` non-ionizable neutral states,
          `1` pre-ionized PubChem carboxylate (`BUT_deprot`, `-1`), and `24` ionizable compounds prepared in both
          physiological `pH 7.4` (`-1` / `-2` / `-3` / zwitterion / `+1`) and historical neutral states. Polar lignan glycoside
          `#5 LRG` (`LRG_neutral`) is modeled as stereodefined higher-plant `(+)-(7S,8R,8'R)`-lariciresinol 4-O-β-D-glucopyranoside
          (`CID 11972395`, `KNFOHFRALRKTOJ-SAOYRWCPSA-N`, `0` unassigned chiral centers); single-isomer `ETKDGv3` sampling caveats are
          explicitly tracked on `#10 DPF`, `#14 TNP`, `#23 THA`, and `#40 DHK`.
        - **Multi-method format fidelity:** `Meeko 0.8.0` PDBQT export (`max roundtrip drift = {lib_prep["max_roundtrip_heavy_drift_angstrom"]} Å <= 0.002 Å`)
          for Vina/AutoDock4, plus legacy MDL V2000 atom-block formal-charge encoding (`bignay_cadd.rxdock`) so RxDock
          preserves exact `pH 7.4` charges with `0` warnings.
        """
    )
    return lib_prep, pilot_prep


@app.cell
def _(ROOT, pd):
    states_df = pd.read_csv(ROOT / "records/screening/ligand_states_111.csv")
    return (states_df,)


@app.cell
def _(mo, states_df):
    branch_filter = mo.ui.dropdown(
        options=["all_111", "refined_ph7_4_87", "historical_neutral_87", "ionizable_diff_only"],
        value="refined_ph7_4_87",
        label="Microstate cohort filter",
    )
    mo.vstack([branch_filter, mo.md(f"Total prepared states in manifest: `{len(states_df)}`")])
    return (branch_filter,)


@app.cell
def _(branch_filter, mo, states_df):
    _df = states_df.copy()
    if branch_filter.value == "refined_ph7_4_87":
        _df = _df[_df["in_refined_ph7_4_branch"] == True]  # noqa: E712
    elif branch_filter.value == "historical_neutral_87":
        _df = _df[_df["in_historical_branch"] == True]  # noqa: E712
    elif branch_filter.value == "ionizable_diff_only":
        _df = _df[(_df["in_historical_branch"] != _df["in_refined_ph7_4_branch"])]

    _cols = [
        "state_id",
        "parent_code",
        "parent_name",
        "pubchem_cid",
        "documented_in_plants",
        "formal_charge",
        "formula",
        "heavy_atoms",
        "rotatable_bonds",
        "unassigned_tetrahedral_centers",
        "in_refined_ph7_4_branch",
        "selected_energy_kcal_mol",
        "roundtrip_max_drift_angstrom",
        "rationale",
    ]
    mo.vstack([mo.md(f"**Showing `{len(_df)}` molecular states**"), mo.ui.table(_df[_cols].reset_index(drop=True))])
    return


@app.cell
def _(mo, plt, states_df):
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    _ax1.hist(states_df["roundtrip_max_drift_angstrom"], bins=20, color="#009E73", edgecolor="white")
    _ax1.set_xlabel("Meeko PDBQT roundtrip max drift (Å)")
    _ax1.set_ylabel("State count")
    _ax1.set_title("Roundtrip Coordinate Fidelity (111 states)")

    _ax2.scatter(
        states_df["heavy_atoms"],
        states_df["selected_energy_kcal_mol"],
        c=states_df["formal_charge"],
        cmap="coolwarm",
        s=28,
    )
    _ax2.set_xlabel("Heavy atoms")
    _ax2.set_ylabel("Selected MMFF94 energy (kcal/mol)")
    _ax2.set_title("Selected Low-Energy Conformers by Charge")
    _fig.tight_layout()
    mo.as_html(_fig)
    return


@app.cell
def _(mo, states_df):
    state_selector = mo.ui.dropdown(
        options=states_df["state_id"].tolist(),
        value="PRA_deprot",
        label="Inspect 2D chemical graph & 3D prepared conformer",
    )
    state_selector
    return (state_selector,)


@app.cell
def _(Chem, Draw, ROOT, mo, py3Dmol, state_selector, states_df):
    _row = states_df[states_df["state_id"] == state_selector.value].iloc[0]
    _mol2d = Chem.MolFromSmiles(_row["smiles"])
    _svg = Draw.MolsToGridImage([_mol2d], molsPerRow=1, subImgSize=(380, 260), useSVG=True)

    _sdf_text = (ROOT / _row["sdf"]).read_text(encoding="utf-8")
    _view = py3Dmol.view(width=440, height=300)
    _view.addModel(_sdf_text, "sdf")
    _view.setStyle({}, {"stick": {"colorscheme": "cyanCarbon"}})
    _view.setBackgroundColor("white")
    _view.zoomTo()

    _meta = mo.md(
        f"""
        ### `{_row["state_id"]}` (`{_row["parent_code"]}` — {_row["parent_name"]})
        - **Documented in plants? / Formal charge:** `{_row["documented_in_plants"]}` / `{_row["formal_charge"]}`
        - **Formula / Heavy atoms:** `{_row["formula"]}` / `{_row["heavy_atoms"]}`
        - **Selected MMFF94 conformer:** `#{_row["selected_conf_id"]}` (`{_row["selected_energy_kcal_mol"]} kcal/mol`)
        - **Meeko roundtrip drift:** `{_row["roundtrip_max_drift_angstrom"]} Å`
        - **Rationale:** {_row["rationale"]}
        """
    )
    mo.vstack([_meta, mo.hstack([mo.Html(_svg), mo.iframe(_view._make_html(), height=320)], widths=[0.45, 0.55])])
    return


@app.cell
def _(mo):
    prep_btn = mo.ui.run_button(label="Verify SDF & PDBQT SHA-256 digests across all 111 prepared states")
    prep_btn
    return (prep_btn,)


@app.cell
def _(ROOT, mo, prep_btn, states_df):
    import hashlib as _hl

    mo.stop(not prep_btn.value)
    _ok = sum(
        1
        for _, _r in states_df.iterrows()
        if _hl.sha256((ROOT / _r["pdbqt"]).read_bytes()).hexdigest() == _r["pdbqt_sha256"]
        and _hl.sha256((ROOT / _r["sdf"]).read_bytes()).hexdigest() == _r["sdf_sha256"]
    )
    mo.callout(
        mo.md(f"Verified exact SDF and PDBQT SHA-256 digests for **{_ok}/{len(states_df)}** prepared states."),
        kind="success" if _ok == len(states_df) else "danger",
    )
    return


if __name__ == "__main__":
    app.run()
