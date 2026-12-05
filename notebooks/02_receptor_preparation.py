"""Chapter 02: Human CysLT1R (6RZ4) preparation, protonation, and stereochemical QC."""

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
    import py3Dmol

    ROOT = Path(__file__).resolve().parents[1]
    return Path, ROOT, json, mo, pd, py3Dmol, subprocess, sys


@app.cell
def _(ROOT, json, mo):
    qc_v2 = json.loads((ROOT / "records/validation/receptor_6rz4_rebuilt_v2_qc.json").read_text(encoding="utf-8"))
    prot_qc = json.loads((ROOT / "records/validation/receptor_6rz4_protonated_qc.json").read_text(encoding="utf-8"))
    pdbqt_qc = json.loads((ROOT / "records/validation/receptor_6rz4_pdbqt.json").read_text(encoding="utf-8"))
    ad4_maps = json.loads((ROOT / "records/validation/receptor_6rz4_ad4_maps.json").read_text(encoding="utf-8"))
    rx_cav = json.loads((ROOT / "records/validation/receptor_6rz4_rxdock_cavity.json").read_text(encoding="utf-8"))
    decisions = json.loads((ROOT / "records/validation/receptor_6rz4_protonation_policy.json").read_text(encoding="utf-8"))

    _dry_m = prot_qc["models"]["dry"]["metrics"]
    _dry_q = pdbqt_qc["models"]["dry"]
    _wat_q = pdbqt_qc["models"]["waters"]

    mo.md(
        f"""
        # 02 — Human CysLT1R (`6RZ4`) Preparation, Protonation & Stereochemical QC

        Auditable receptor preparation for human **CysLT1R** (`PDB: 6RZ4`, UniProt `Q9Y271`, `2.70 Å` resolution,
        fusion partner excised) across all three docking representations (`Meeko PDBQT`, `AutoGrid4` maps, and
        `AMBER14/Tripos Mol2` + `RxDock` cavity):

        - **Zero experimental coordinate drift:** All `2,217` deposited protein heavy atoms (and `W:2106.O` / `W:2111.O`)
          preserve **`0.000 Å` displacement** vs. raw `inputs/raw/6rz4/6RZ4.cif`.
        - **Nuclear-distance Phenix MolProbity QC (`dry` & `waters`):** Clashscore **`{_dry_m["clashscore"]}`**,
          MolProbity score **`{_dry_m["molprobity_score"]}`**, Ramachandran favored **`{_dry_m["ramachandran_favored_percent"]}%`**
          (`0.00%` outliers), `0` rebuilt rotamer outliers, `0` `Asn/Gln/His` flips, and `0` spurious `Misc. bond` links.
        - **Multi-method receptor targets (`net charge +14.0`):**
          - **Vina PDBQTs:** `receptor_6rz4_dry.pdbqt` (`{_dry_q["total_pdbqt_atoms"]}` atoms) & `receptor_6rz4_waters.pdbqt` (`{_wat_q["total_pdbqt_atoms"]}` atoms)
          - **AutoGrid4 maps:** `{len(ad4_maps["map_files_sha256"])}` affinity/electrostatic/desolvation maps (`30 × 30 × 30 Å`, `0.375 Å` spacing)
          - **RxDock cavity:** `receptor_6rz4_dry.mol2` (`4,705` atoms) + `{rx_cav["cavity_summary"]["total_cavity_volume_angstrom3"]} Å³` orthosteric cavity (`rxdock_cavity_dry.as`)
        """
    )
    return ad4_maps, decisions, pdbqt_qc, prot_qc, qc_v2, rx_cav


@app.cell
def _(ROOT, json, mo, pd, prot_qc, qc_v2):
    _all98 = json.loads((ROOT / "records/validation/receptor_6rz4_all98_qc.json").read_text(encoding="utf-8"))
    _err = json.loads((ROOT / "records/validation/receptor_6rz4_rebuilt_v1_qc.json").read_text(encoding="utf-8"))

    _rows = [
        {
            "Model": "All-98 MODELLER baseline",
            "Clashscore": _all98["runs"]["modeller-all98-001"]["metrics"]["clashscore"],
            "MolProbity": _all98["runs"]["modeller-all98-001"]["metrics"]["molprobity_score"],
            "Bond_RMSD_A": _all98["runs"]["modeller-all98-001"]["metrics"]["bond_rmsd_angstrom"],
            "Angle_RMSD_deg": _all98["runs"]["modeller-all98-001"]["metrics"]["angle_rmsd_degrees"],
            "Rebuilt_rotamer_outliers": 2,
            "Misc_bonds": 0,
            "Status": "Rejected (4 angle outliers)",
        },
        {
            "Model": "Retracted v1 draft",
            "Clashscore": _err["metrics"]["clashscore"],
            "MolProbity": _err["metrics"]["molprobity_score"],
            "Bond_RMSD_A": _err["metrics"]["bond_rmsd_angstrom"],
            "Angle_RMSD_deg": _err["metrics"]["angle_rmsd_degrees"],
            "Rebuilt_rotamer_outliers": 0,
            "Misc_bonds": 2,
            "Status": "Retracted (3 masked heavy collisions)",
        },
        {
            "Model": "Hardened heavy-atom v2",
            "Clashscore": qc_v2["metrics"]["clashscore"],
            "MolProbity": qc_v2["metrics"]["molprobity_score"],
            "Bond_RMSD_A": qc_v2["metrics"]["bond_rmsd_angstrom"],
            "Angle_RMSD_deg": qc_v2["metrics"]["angle_rmsd_degrees"],
            "Rebuilt_rotamer_outliers": 0,
            "Misc_bonds": 0,
            "Status": "Accepted precursor",
        },
        {
            "Model": "receptor_6rz4_dry (pH 7.4)",
            "Clashscore": prot_qc["models"]["dry"]["metrics"]["clashscore"],
            "MolProbity": prot_qc["models"]["dry"]["metrics"]["molprobity_score"],
            "Bond_RMSD_A": prot_qc["models"]["dry"]["metrics"]["bond_rmsd_angstrom"],
            "Angle_RMSD_deg": prot_qc["models"]["dry"]["metrics"]["angle_rmsd_degrees"],
            "Rebuilt_rotamer_outliers": 0,
            "Misc_bonds": 0,
            "Status": "Accepted (Primary across all 3 methods)",
        },
        {
            "Model": "receptor_6rz4_waters (+W2106, W2111)",
            "Clashscore": prot_qc["models"]["waters"]["metrics"]["clashscore"],
            "MolProbity": prot_qc["models"]["waters"]["metrics"]["molprobity_score"],
            "Bond_RMSD_A": prot_qc["models"]["waters"]["metrics"]["bond_rmsd_angstrom"],
            "Angle_RMSD_deg": prot_qc["models"]["waters"]["metrics"]["angle_rmsd_degrees"],
            "Rebuilt_rotamer_outliers": 0,
            "Misc_bonds": 0,
            "Status": "Accepted (Bridging-water sensitivity)",
        },
    ]
    mo.vstack([mo.md("### Stereochemical QC Progression"), mo.ui.table(pd.DataFrame(_rows))])
    return


@app.cell
def _(ROOT, mo):
    mo.image(
        src=(ROOT / "outputs/figures/fig1_cyslt1r_pocket_and_cavity_anatomy.png").read_bytes(),
        caption="Figure 1. Human CysLT1R (6RZ4) 7-TM membrane architecture, search cavities (Vina/AD4 30 Å box vs. RxDock 1,490.75 Å³ cavity), cutaway amphipathic pocket surface, and crystal KNT pharmacophore.",
    )
    return


@app.cell
def _(ROOT, json, mo, pd):
    _propka = json.loads(
        (ROOT / "outputs/receptor_prep/propka-audit-001/propka_summary.json").read_text(encoding="utf-8")
    )
    _rows = [
        {
            "group": _r["group"],
            "chain": _r["chain"],
            "resseq": _r["resseq"],
            "model_pka": _r["model_pka"],
            "nearest_knt_A": _r["nearest_knt_angstrom"],
            "pka_apo": _r["pka_apo"],
            "pka_waters_na": _r["pka_waters_na"],
            "pka_holo": _r["pka_holo"],
            "reasons": ", ".join(_r.get("reasons", [])),
        }
        for _r in _propka["flagged"]
    ]
    mo.vstack([mo.md("### PROPKA 3.5.1 Key & Pocket Residue Audit"), mo.ui.table(pd.DataFrame(_rows))])
    return


@app.cell
def _(decisions, mo):
    _variants = decisions["protonation_policy_ph_7_4"]["openmm_variants"]
    _rationale = decisions["protonation_policy_ph_7_4"]["rationale"]
    mo.md(
        f"""
        ### Physiological `pH 7.4` Protonation Policy *(Note for MD: `ACE`/`NME` caps planned for bilayer setup)*
        - **Disulfides (`CYX`):** `A:14–B:267`, `A:96–A:173` (`{_rationale["disulfides"]}`)
        - **Histidine tautomers (`10` neutral HIS, all PROPKA pKa ≤ 7.10):**
          `{", ".join(f"{k}={v}" for k, v in _variants.items() if v in {"HID", "HIE"})}`
        - **Allosteric sodium site:** `A:ASP69 = ASH` (`syn` `180°`, `1.887 Å` H-bond to `B:ASP291.OD2`)
        - **Pocket rotamer exception:** `A:LEU103` (`4.486 Å` from `KNT`) retained untouched (occ `1.0`, not an RSRZ outlier)
        """
    )
    return


@app.cell
def _(mo):
    receptor_choice = mo.ui.dropdown(
        options=["receptor_6rz4_waters.pdb", "receptor_6rz4_dry.pdb"],
        value="receptor_6rz4_waters.pdb",
        label="Inspect 3D prepared receptor PDB",
    )
    receptor_choice
    return (receptor_choice,)


@app.cell
def _(ROOT, mo, py3Dmol, receptor_choice):
    _rec_pdb = (ROOT / "inputs/prepared/receptor_6rz4" / receptor_choice.value).read_text(encoding="utf-8")
    _knt_sdf = (ROOT / "inputs/reference/6rz4/knt_crystal.sdf").read_text(encoding="utf-8")

    _view = py3Dmol.view(width=840, height=520)
    _view.addModel(_rec_pdb, "pdb")
    _view.addModel(_knt_sdf, "sdf")
    _view.setStyle({"model": 0}, {"cartoon": {"color": "#cbd5e1"}})
    _view.setStyle({"model": 0, "resn": "HOH"}, {"sphere": {"color": "#0ea5e9", "radius": 0.6}})
    _view.setStyle(
        {"model": 0, "resi": [69, 79, 103, 175, 190, 249, 253, 256, 291]},
        {"stick": {"colorscheme": "greenCarbon"}},
    )
    _view.setStyle({"model": 1}, {"stick": {"colorscheme": "orangeCarbon", "radius": 0.2}})
    _view.addBox(
        {
            "center": {"x": 40.092, "y": 28.287, "z": 57.099},
            "dimensions": {"w": 30.0, "h": 30.0, "d": 30.0},
            "wireframe": True,
            "color": "#14b8a6",
        }
    )
    _view.setBackgroundColor("white")
    _view.zoomTo({"model": 1})
    _view.zoom(0.75)
    mo.iframe(_view._make_html(), height=540)
    return


@app.cell
def _(mo):
    qc_test_btn = mo.ui.run_button(label="Run receptor structural QC tests (test_structure_qc.py)")
    qc_test_btn
    return (qc_test_btn,)


@app.cell
def _(ROOT, mo, qc_test_btn, subprocess, sys):
    mo.stop(not qc_test_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_structure_qc.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
