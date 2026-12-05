# Supporting Structural & Library Audit Gallery (Figures S1–S8)

Supporting 300 DPI PNG figures, vector PDFs (`pdf/`), and an interactive 3D pose viewer documenting human CysLT1R (6RZ4) receptor preparation, pilot ligand preparation, redocking validation, library curation and thesis score parity, and additional candidate binding modes. Figures S1–S8 complement main Figures 1–6 in the root [README.md](../../../README.md).

- **Interactive 3D Pose Viewer:** Open [interactive_6rz4_inspector.html](interactive_6rz4_inspector.html) locally in any web browser (backed by [viewer_3d_data.json](viewer_3d_data.json)) to inspect 14 orthosteric pocket residues, bridging waters W2106 and W2111, crystal KNT, and Vina, AutoDock4, RxDock, and retained-water 3D poses for positive-control `PRA` and focal library candidates (`GLC`, `SQU`, `VTE`, `RHA`, stereodefined `LRG`, `STI`, `TET`, `EPI`).
- **Local PyMOL Session:** Run `/opt/homebrew/bin/pymol -cqr scripts/supplementary/render_pymol_supplementary.py` to generate the 7-scene session `6rz4_supplementary_inspection.pse` locally.

<details>
<summary><strong>Reproduction scripts &amp; commands</strong></summary>

- [generate_supplementary_figures.py](../../../scripts/supplementary/generate_supplementary_figures.py) — Figures S1, S3, S4, S5
- [render_pymol_supplementary.py](../../../scripts/supplementary/render_pymol_supplementary.py) — Ray-traced PyMOL panels & `.pse`
- [compose_pymol_supplementary.py](../../../scripts/supplementary/compose_pymol_supplementary.py) — Figures S2 & S6 annotations
- [build_publication_figures.py](../../../scripts/analysis/build_publication_figures.py) — Figures S7 & S8
- [export_3d_viewer_data.py](../../../scripts/supplementary/export_3d_viewer_data.py) — Interactive 3D JSON & HTML viewer

```sh
conda run -n bignay python scripts/supplementary/generate_supplementary_figures.py
/opt/homebrew/bin/pymol -cqr scripts/supplementary/render_pymol_supplementary.py
conda run -n bignay python scripts/supplementary/compose_pymol_supplementary.py
conda run -n bignay python scripts/analysis/build_publication_figures.py
conda run -n bignay python scripts/supplementary/export_3d_viewer_data.py
```

</details>

---

## Figure S1 — Receptor Preparation QC, Collision Erratum & PROPKA Audit

![Figure S1 — Receptor QC progression, collision erratum resolution, PROPKA pKa audit, and final PDBQT gate](figS1_receptor_qc_progression.png)

[Vector PDF](pdf/figS1_receptor_qc_progression.pdf) · **(A)** Progression from early drafts to final protonated dry and hydrated 6RZ4 models (Clashscore 0.64, MolProbity 1.03, 98.59% Ramachandran favored, 0.000 Å crystal heavy-atom drift). **(B)** Resolution of three side-chain rebuild collisions at Lys265 (1.10 → 2.94 Å), Gln59 (1.54 → 2.58 Å), and Lys183 (1.54 → 3.21 Å). **(C)** PROPKA 3.5.1 pKa audit across apo, +waters & Na⁺, and holo (+KNT) states justifying neutral `Ash69` paired with `Asp291`. **(D)** Final protonated PDB and Meeko 0.8.0 PDBQT validation summary.

---

## Figure S2 — Ray-Traced 6RZ4 Architecture, Docking Box & Redocking Overlay

![Figure S2 — PyMOL 3.1.0 ray-traced 6RZ4 architecture, 30x30x30 A box, dry redocking overlay, and bridging-water polar network](figS2_pocket_3d_redocking.png)

[Vector PDF](pdf/figS2_pocket_3d_redocking.pdf) · **(A)** Prepared 6RZ4 construct showing conserved disulfides (Cys14–Cys267, Cys96–Cys173), allosteric Ash69/Asp291 dyad, crystal KNT, chain termini, and the 30 × 30 × 30 Å box. **(B)** Multi-seed Vina dry redocking overlay (top-1 RMSD 0.71–0.89 Å vs. crystal KNT). **(C)** Retained-water polar network at W2106 and W2111 (top-1 RMSD 0.71–0.82 Å vs. crystal KNT).

---

## Figure S3 — Multi-Seed AutoDock Vina Redocking Validation

![Figure S3 — Docking score-RMSD funnel, Top-1 reproducibility, per-atom pranlukast RMSD profile, and steric clash audit](figS3_redocking_validation.png)

[Vector PDF](pdf/figS3_redocking_validation.pdf) · **(A)** Score–RMSD funnel across all 127 saved modes (15 runs across 5 seeds). **(B)** Top-1 score and symmetry-corrected RMSD across dry deprotonated (−12.552 kcal/mol, 0.749 Å), dry neutral (−12.708 kcal/mol, 0.776 Å), and retained-water (−13.248 kcal/mol, 0.741 Å) arms. **(C)** Per-atom heavy-atom displacement along pranlukast (KNT). **(D)** Minimum ligand–receptor and internal nonbonded heavy-atom distance audit (0/15 steric clashes).

---

## Figure S4 — Pilot SMILES-to-PDBQT Ligand Preparation & Roundtrip Fidelity

![Figure S4 — Five SMILES-derived pilot microstates, 20-conformer MMFF94 landscapes, and Meeko 0.8.0 roundtrip drift](figS4_pilot_ligands_m03.png)

[Vector PDF](pdf/figS4_pilot_ligands_m03.pdf) · **(A)** Five SMILES-derived pilot microstates (`PRA_deprot`, `PRA_neutral`, `GLC_deprot`, `GLC_neutral`, `STI_neutral`). **(B)** Relative 20-conformer MMFF94 energy landscapes (0 UFF fallbacks). **(C)** SDF → PDBQT → RDKit heavy-atom roundtrip coordinate fidelity (maximum drift 0.000768 Å vs. 0.0020 Å gate).

---

## Figure S5 — Appendix A/B Library Extraction, NP-Database Retrieval & Chemical Audit

![Figure S5 — Broken-axis AD4 vs Vina score comparison, 87-compound audit counts, chemical space, and flagged ligand structures](figS5_library_87_audit.png)

[Vector PDF](pdf/figS5_library_87_audit.pdf) · **(A)** Broken-axis historical AutoDock4 vs. Vina scores across all 87 Appendix A/B entries stratified by four-database *Viridiplantae* retrieval (`Plant-DB` exact CID `n = 51`, `Conn.-only` isomer hit `n = 2`, `No DB hit` `n = 33`, positive-control `PRA` `n = 1`; isolating the `PYR +6.20 kcal/mol` sign typo). **(B)** Chemical, stereochemical, and database audit counts. **(C)** Molecular weight versus rotatable bond distribution. **(D)** Representative audited structures (`GLC`, `EBC`, `DBA`, `DPR`, `BUT` illustrating the Appendix A *Butylacetate* → `CID 4398339` *Hexanoate* misassignment, `AHP`, `FUZ`, `PYR`).

---

## Figure S6 — 3D Structural Inspection of the Rebuilt-Sidechain Collision Erratum

![Figure S6 — PyMOL 3.1.0 before/after comparison of retracted vs hardened rebuilt sidechains](figS6_erratum_3d_pymol.png)

[Vector PDF](pdf/figS6_erratum_3d_pymol.pdf) · Before-and-after PyMOL comparison of retracted v1 (vermilion) versus collision-free v2 (emerald) side-chain rebuilds at **(A)** B:Lys265 vs. B:Phe259 (1.097 → 2.938 Å), **(B)** A:Gln59 vs. A:Ser56/A:Lys54.O (1.535 → 2.583 Å), and **(C)** pocket-adjacent A:Lys183 vs. B:Leu260 (1.536 → 3.212 Å; 6.29 Å from crystal KNT).

---

## Figure S7 — Primary-Literature Provenance, NP-Database Retrieval & Thesis Score Parity

![Figure S7 — Primary-literature source breakdown, refined pH 7.4 Vina and AutoDock4 parity against the 2022 thesis, and chemical/stereochemical audit counts](figS7_library_curation_and_thesis_parity.png)

[Vector PDF](pdf/figS7_library_curation_and_thesis_parity.pdf) · **(A)** Primary-literature source breakdown of the 86 library entries plus positive-control pranlukast across Muñoz et al. (2021) HS-GC-MS (`12`: `12 Plant-DB / 0 No`) and Yelliantty et al. (2022) GC-MS (`42`: `33 Plant-DB / 9 No`) and HPLC-DAD-ESI-MS (`32`: `6 Plant-DB / 2 Conn.-only / 24 No`). **(B, C)** Score parity between refined pH 7.4 docking and the 2022 thesis baseline (library Spearman ρ = 0.954 for Vina, `N = 85` excluding the `PYR +6.20` sign typo; ρ = 0.891 for AutoDock4, `N = 86`). **(D)** Chemical and stereochemical audit summary across all 87 entries.

---

## Figure S8 — Additional Top-6 Plant Scaffolds: 3D Binding Modes & 2D Contact Maps

![Figure S8 — Paired 3D orthosteric binding poses and atom-mapped 2D interaction diagrams for #2 Squalene, #4 beta-Sitosterol, and #6 Stigmasterol](figS8_additional_candidate_binding_modes.png)

[Vector PDF](pdf/figS8_additional_candidate_binding_modes.pdf) · Paired single-pose 3D binding modes and atom-mapped 2D predicted contact diagrams for remaining top-6 `Plant-DB` scaffolds: **(A, B)** `#2` Squalene (`Vina dry, seed 303, −9.91 kcal/mol`; lipophilic tunnel contacts only, 0 H-bonds), **(C, D)** `#4` β-Sitosterol / Rhamnol (`Vina dry, seed 202, −9.63 kcal/mol`; sterol tunnel packing, 0 H-bonds), and **(E, F)** `#6` Stigmasterol using its PoseBusters-valid AutoDock4 pose (`AutoDock4 dry, seed 101, −11.39 kcal/mol`; predicted 3.2 Å H-bond to Gln252 plus lipophilic tunnel contacts; Vina pose excluded due to PoseBusters internal-energy strain).
