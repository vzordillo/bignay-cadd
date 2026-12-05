"""Chapter 09: Living synthesis report for structure-based screening and exploratory MD triage."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import json
    from pathlib import Path
    import subprocess
    import sys

    import marimo as mo
    import pandas as pd

    ROOT = Path(__file__).resolve().parents[1]

    def file_sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return Path, ROOT, file_sha256, json, mo, pd, subprocess, sys


@app.cell
def _(ROOT, json, mo, pd):
    master_df = pd.read_csv(ROOT / "records/bignay_87_results.csv")
    master_json = json.loads((ROOT / "records/bignay_87_results.json").read_text(encoding="utf-8"))

    _cur = master_json["curation_summary"]
    _p_cnt = _cur["documented_in_plants_counts"]
    _scope_cnt = _cur["plant_hit_match_scope_counts"]
    _rqc = master_json["receptor_qc"]
    _gates = master_json["redocking_gates_3seed"]
    _dec = master_json["enrichment_calibration_q9y271"]["matched_decoys_22_vs_110"]
    _ina = master_json["enrichment_calibration_q9y271"]["confirmed_human_inactives_22_vs_24"]
    _pb = master_json["consensus_screening_summary"]["posebusters_exact_representative_261"]
    _corrs = master_json["consensus_screening_summary"]["inter_method_correlations_library_86"]
    _rmsd = master_json["consensus_screening_summary"]["cross_method_rmsd_summary_library_86"]

    mo.md(
        f"""
        # 09 — Synthesis Report: Structure-Based Screening of *Antidesma bunius* vs. Human CysLT1R (6RZ4)

        Living end-to-end synthesis of the structure-based screening and exploratory candidate-triage phase of
        **`bignay-cadd`** against human **CysLT1R (PDB 6RZ4, UniProt Q9Y271)**, feeding directly into upcoming
        explicit-solvent POPC membrane MD and binding free-energy chapters (Notebooks 10+):

        > **Balanced Synthesis:** {master_json["central_conclusion"]}

        ## Executive Summary Metrics
        | Workflow Pillar | Key Metric | Verified Result |
        |---|---|---|
        | **1. Library & Plant Occurrence** | 86 primary-paper entries audited across LOTUS, COCONUT, KNApSAcK, NPASS | Reference: {_p_cnt["Reference"]} (PRA positive control), **Yes: {_p_cnt["Yes"]}** ({_scope_cnt["exact_cid"]} exact-CID + {_scope_cnt["connectivity_isomer_only"]} conn.-only), **No: {_p_cnt["No"]}** |
        | **2. Receptor & Ligand Prep** | 6RZ4 pH 7.4 Clashscore / MolProbity / 111 SMILES states (stereodefined LRG) | **{_rqc["dry_clashscore"]}** / **{_rqc["dry_molprobity_score"]}** (0.000 Å crystal drift) / 0 UFF fallbacks |
        | **3. Uniform 3-Seed Redocking** | PRA median top-1 RMSD (Vina dry / Vina +W / AD4 / RxDock) | **{_gates["vina_dry"]["median_rmsd_A"]:.2f} Å** / **{_gates["vina_waters"]["median_rmsd_A"]:.2f} Å** / **{_gates["ad4_dry"]["median_rmsd_A"]:.2f} Å** / **{_gates["rxdock_dry"]["median_rmsd_A"]:.2f} Å** (3/3 PB each) |
        | **4. Human Q9Y271 Calibration** | 22 Actives vs. 110 −1 Decoys ROC-AUC (Vina / AD4 / RxDock / **Consensus**) | {_dec["vina"]["roc_auc"]:.2f} / {_dec["ad4"]["roc_auc"]:.2f} / {_dec["rxdock_inter"]["roc_auc"]:.2f} / **{_dec["consensus_mean_rank_exact"]["roc_auc"]:.4f}** (BEDROC₂₀ = {_dec["consensus_mean_rank_exact"]["bedroc_alpha20"]:.2f}, EF5% = {_dec["consensus_mean_rank_exact"]["ef_5pct"]:.1f}×) |
        | **5. Human Inactives (22 vs 24)** | ROC-AUC (Vina / AD4 / RxDock / **Consensus**) | {_ina["vina"]["roc_auc"]:.2f} / {_ina["ad4"]["roc_auc"]:.2f} / {_ina["rxdock_inter"]["roc_auc"]:.2f} / **{_ina["consensus_mean_rank_exact"]["roc_auc"]:.4f}** |
        | **6. 86-Library Consensus** | Matched 3 seeds (101, 202, 303) library Spearman (V–A / V–R / A–R) | ρ = {_corrs["vina_vs_ad4_spearman"]:.2f} / {_corrs["vina_vs_rxdock_spearman"]:.2f} / {_corrs["ad4_vs_rxdock_spearman"]:.2f} (PRA beats 86/86 in all 3) |
        | **7. Physical Pose QC** | Exact-representative PoseBusters 0.6.5 (Vina / AD4 / RxDock / **All-3**) | {_pb["vina_pass_of_87"]}/87 / {_pb["ad4_pass_of_87"]}/87 / {_pb["rxdock_pass_of_87"]}/87 / **{_pb["all3_pass_of_87"]}/87** |
        | **8. Cross-Engine Pose Spread** | Library-86 median `med27` (`<=2 Å`) vs. `min27` (`<=2 Å`); pairwise V–A / V–R / A–R | **{_rmsd["median_of_med27_cross_method_rmsd_A"]:.2f} Å** ({_rmsd["med27_le_2_0A_count_of_86"]}/86) vs. **{_rmsd["median_of_allseed_min_cross_method_rmsd_A"]:.2f} Å** ({_rmsd["allseed_min_le_2_0A_count_of_86"]}/86); {_rmsd["median_of_med_rmsd_vina_ad4_A"]:.2f} / {_rmsd["median_of_med_rmsd_vina_rxdock_A"]:.2f} / {_rmsd["median_of_med_rmsd_ad4_rxdock_A"]:.2f} Å |
        """
    )
    return master_df, master_json


@app.cell
def _(ROOT, mo):
    _figs = [
        (
            "outputs/figures/fig1_cyslt1r_pocket_and_cavity_anatomy.png",
            "Figure 1. Human CysLT1R (6RZ4) 7-TM membrane topology, smooth cavity isosurface, cutaway amphipathic surface, and crystal KNT polar/water network.",
        ),
        (
            "outputs/figures/fig2_protocol_validation_and_benchmark.png",
            "Figure 2. 3D pranlukast crystal overlay, substructure RMSDs, uniform 3-seed redocking repeatability, and retrospective human CysLT1R ROC calibration.",
        ),
        (
            "outputs/figures/fig3_consensus_screening_and_calibration.png",
            "Figure 3. Top-15 ranked library consensus (86 compounds, PRA positive control), top-12 plant scaffolds, and single-seed (seed = 101) BioAssay calibration boxplots.",
        ),
        (
            "outputs/figures/fig4_binding_modes_3d_and_2d_interactions.png",
            "Figure 4. Paired 3D orthosteric binding poses and predicted 2D contacts for positive-control PRA, #1 GLC, #3 VTE, and stereodefined #5 LRG (CID 11972395).",
        ),
        (
            "outputs/figures/fig5_water_bridges_and_contact_fingerprints.png",
            "Figure 5. 3D retained-water interactions (W2106, W2111), orthosteric residue contact fingerprint matrix, and uniform 3-seed hydrated score shifts.",
        ),
        (
            "outputs/figures/fig6_druglikeness_pose_convergence_and_admet.png",
            "Figure 6. Physicochemical space (cLogP vs. TPSA), pairwise cross-engine pose agreement and orientation spread, and split oral-absorption vs. toxicity ADMET-AI heatmaps.",
        ),
    ]
    mo.vstack(
        [mo.md("## Publication Figures (`outputs/figures/`, 300 DPI PNG + Vector PDF)")]
        + [mo.image(src=(ROOT / rel).read_bytes(), caption=cap) for rel, cap in _figs]
    )
    return


@app.cell
def _(master_df, mo):
    mo.vstack(
        [
            mo.md("## Master 87-Compound Evidence Table (`records/bignay_87_results.csv`)"),
            mo.ui.table(master_df, page_size=20),
        ]
    )
    return


@app.cell
def _(ROOT, file_sha256, master_json, mo, pd):
    _man = master_json["output_files"]["artifact_sha256_manifest"]
    _rows = []
    for _rel, _info in _man.items():
        _p = ROOT / _rel
        _live = file_sha256(_p)
        _rows.append(
            {
                "artifact_path": _rel,
                "bytes": _p.stat().st_size,
                "sha256": _live,
                "matches_manifest": _live == _info["sha256"],
            }
        )
    mo.vstack([mo.md("## SHA-256 Reproducibility Manifest"), mo.ui.table(pd.DataFrame(_rows), page_size=25)])
    return


@app.cell
def _(mo):
    suite_btn = mo.ui.run_button(label="Run full pytest verification suite")
    suite_btn
    return (suite_btn,)


@app.cell
def _(ROOT, mo, subprocess, suite_btn, sys):
    mo.stop(not suite_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
