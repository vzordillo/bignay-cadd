"""Chapter 06: Orthosteric interaction fingerprints, pose uncertainty, and PoseBusters QC."""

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
def _(ROOT, json, mo, pd):
    master_df = pd.read_csv(ROOT / "records/bignay_87_results.csv")
    master_json = json.loads((ROOT / "records/bignay_87_results.json").read_text(encoding="utf-8"))
    inter_json = json.loads((ROOT / "records/screening/interactions_87_vina_dry.json").read_text(encoding="utf-8"))
    parity_json = json.loads((ROOT / "records/screening/pose_qc_parity_28.json").read_text(encoding="utf-8"))

    _pb = master_json["consensus_screening_summary"]["posebusters_exact_representative_261"]
    _rmsd = master_json["consensus_screening_summary"]["cross_method_rmsd_summary_library_86"]
    _plf_rho = parity_json["prolif_summary"]["m06_vs_prolif_tanimoto_correlation_28"]["spearman_rho"]
    _by_c = master_df.set_index("code")
    _pra = _by_c.loc["PRA"]
    _lrg = _by_c.loc["LRG"]

    mo.md(
        f"""
        # 06 — Orthosteric Interaction Fingerprints, Pose Spread & PoseBusters QC

        Physical pose plausibility, orientation-unbiased receptor/water–ligand contact fingerprints (`ProLIF` parity Spearman $\\rho = {_plf_rho}$),
        and pairwise `9`-pair + `27`-pair cross-engine pose agreement across all `87` physiological `pH 7.4` states:

        - **Exact-representative `PoseBusters 0.6.5` physical QC (`261` median-seed poses):**
          **`{_pb["vina_pass_of_87"]}/87`** Vina, **`{_pb["ad4_pass_of_87"]}/87`** AutoDock4, and
          **`{_pb["rxdock_pass_of_87"]}/87`** RxDock (**`{_pb["all3_pass_of_87"]}/87`** passing all three methods, including stereodefined `#5 LRG` `3/3`).
        - **Crystal `KNT(-1)` orthosteric anchor recovery:** Positive-control `PRA_deprot` recovers **`7/7`** polar/aromatic
          anchors (`A:TYR104|hbond`, `A:ARG79|ionic`, `B:ARG253|cation_pi`, `B:HIS256|pi_stacking`,
          `A:TYR104|pi_stacking`, `A:TYR108|pi_stacking`, `A:PHE150|pi_stacking`) with `0.9167` all-contact Tanimoto.
        - **Cross-engine pose agreement (`9`-pair engine medians & `med27`) vs. best-pair `min27`:** Across the `86` library compounds,
          reporting only `min27` (`median = {_rmsd["median_of_allseed_min_cross_method_rmsd_A"]:.2f} Å`, `{_rmsd["allseed_min_le_2_0A_count_of_86"]}/86 <= 2.0 Å`)
          understates head-to-tail channel flips revealed by the full `27`-pair median `med27` (`median = {_rmsd["median_of_med27_cross_method_rmsd_A"]:.2f} Å`,
          `{_rmsd["med27_le_2_0A_count_of_86"]}/86 <= 2.0 Å`; pairwise medians `Vina–AD4 = {_rmsd["median_of_med_rmsd_vina_ad4_A"]:.2f} Å`,
          `Vina–RxDock = {_rmsd["median_of_med_rmsd_vina_rxdock_A"]:.2f} Å`, `AD4–RxDock = {_rmsd["median_of_med_rmsd_ad4_rxdock_A"]:.2f} Å`).
          Positive-control `PRA` achieves `med27 = {_pra["med27_cross_method_rmsd_A"]:.2f} Å` (`min27 = {_pra["allseed_min_cross_method_rmsd_A"]:.2f} Å`),
          and stereodefined `#5 LRG` achieves `Vina–RxDock = {_lrg["med_rmsd_vina_rxdock_A"]:.2f} Å` (`med27 = {_lrg["med27_cross_method_rmsd_A"]:.2f} Å`, `min27 = {_lrg["allseed_min_cross_method_rmsd_A"]:.2f} Å`).
        """
    )
    return inter_json, master_df, master_json, parity_json


@app.cell
def _(ROOT, mo):
    mo.image(
        src=(ROOT / "outputs/figures/fig5_water_bridges_and_contact_fingerprints.png").read_bytes(),
        caption="Figure 5. 3D bridging-water mechanisms (W2106, W2111), orthosteric residue contact fingerprint matrix, and uniform 3-seed hydrated score shifts.",
    )
    return


@app.cell
def _(master_df, mo):
    _cols = [
        "consensus_rank",
        "code",
        "compound_name",
        "documented_in_plants",
        "posebusters_all3_pass",
        "posebusters_pass_count",
        "vina_pb_pass",
        "ad4_pb_pass",
        "rxdock_pb_pass",
        "med_rmsd_vina_ad4_A",
        "med_rmsd_vina_rxdock_A",
        "med_rmsd_ad4_rxdock_A",
        "med27_cross_method_rmsd_A",
        "allseed_min_cross_method_rmsd_A",
        "vina_cluster1_occupancy",
        "knt_polar_anchor_hits_of_7",
        "knt_polar_anchors_best_pb_valid",
        "knt_tanimoto_vina",
        "knt_tanimoto_ad4",
        "knt_tanimoto_rxdock",
    ]
    mo.vstack(
        [
            mo.md("### 3D Pose Plausibility, Cross-Method RMSD & Interaction Overlap (`N = 87`)"),
            mo.ui.table(master_df[_cols], page_size=15),
        ]
    )
    return


@app.cell
def _(master_df, mo):
    pose_pick = mo.ui.dropdown(
        options=master_df["code"].tolist(),
        value="PRA",
        label="Overlay 3-method representative poses vs. crystal KNT in 6RZ4 pocket",
    )
    pose_pick
    return (pose_pick,)


@app.cell
def _(ROOT, master_df, mo, pose_pick, py3Dmol):
    _r = master_df[master_df["code"] == pose_pick.value].iloc[0]
    _sid = _r["refined_state_id"]
    _rec = (ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdb").read_text(encoding="utf-8")
    _knt = (ROOT / "inputs/reference/6rz4/knt_crystal.sdf").read_text(encoding="utf-8")
    _vsdf = (ROOT / f"outputs/docking/screening_87_vina_dry/{_sid}/seed-{int(_r['vina_rep_seed'])}/poses.sdf").read_text(
        encoding="utf-8"
    )
    _asdf = (ROOT / f"outputs/docking/screening_87_ad4_dry/{_sid}/seed-{int(_r['ad4_rep_seed'])}/poses.sdf").read_text(
        encoding="utf-8"
    )
    _rsdf = (ROOT / f"outputs/docking/screening_87_rxdock_dry/{_sid}/seed-{int(_r['rxdock_rep_seed'])}/poses.sdf").read_text(
        encoding="utf-8"
    )

    _v = py3Dmol.view(width=840, height=480)
    _v.addModel(_rec, "pdb")
    _v.addModel(_knt, "sdf")
    _v.addModel(_vsdf, "sdf")
    _v.addModel(_asdf, "sdf")
    _v.addModel(_rsdf, "sdf")
    _v.setStyle({"model": 0}, {"cartoon": {"color": "#e2e8f0"}})
    _v.setStyle({"model": 0, "resi": [79, 104, 108, 150, 175, 190, 249, 253, 256]}, {"stick": {"colorscheme": "whiteCarbon"}})
    _v.setStyle({"model": 1}, {"stick": {"color": "#334155", "radius": 0.14}})
    _v.setStyle({"model": 2}, {"stick": {"color": "#0072B2", "radius": 0.20}})
    _v.setStyle({"model": 3}, {"stick": {"color": "#E69F00", "radius": 0.20}})
    _v.setStyle({"model": 4}, {"stick": {"color": "#009E73", "radius": 0.20}})
    _v.setBackgroundColor("white")
    _v.zoomTo({"model": 1})
    mo.vstack(
        [
            mo.md(
                f"**3D Overlay for `{_r['code']}` (`{_sid}`):** Charcoal = Crystal `KNT`, Blue = `Vina` (seed `{int(_r['vina_rep_seed'])}`), "
                f"Orange = `AutoDock4` (seed `{int(_r['ad4_rep_seed'])}`), Green = `RxDock` (seed `{int(_r['rxdock_rep_seed'])}`) — "
                f"Pairwise `9`-pair medians (`V–A = {_r['med_rmsd_vina_ad4_A']} Å`, `V–R = {_r['med_rmsd_vina_rxdock_A']} Å`, `A–R = {_r['med_rmsd_ad4_rxdock_A']} Å`), "
                f"`med27 = {_r['med27_cross_method_rmsd_A']} Å`, `min27 = {_r['allseed_min_cross_method_rmsd_A']} Å`."
            ),
            mo.iframe(_v._make_html(), height=500),
        ]
    )
    return


@app.cell
def _(mo):
    pose_btn = mo.ui.run_button(label="Run interaction & PoseBusters QC tests")
    pose_btn
    return (pose_btn,)


@app.cell
def _(ROOT, mo, pose_btn, subprocess, sys):
    mo.stop(not pose_btn.value)
    _res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_post_docking_analysis.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    mo.md(f"```\n{_res.stdout}\n{_res.stderr}\n```")
    return


if __name__ == "__main__":
    app.run()
