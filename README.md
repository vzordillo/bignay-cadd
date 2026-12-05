# Structure-Based Modeling of *Antidesma bunius* Metabolites Against Human CysLT1R

*Antidesma bunius* (bignay) extracts have reported anti-inflammatory activity, yet the molecular targets of their constituent metabolites remain poorly defined. This study evaluates 86 putative *A. bunius* constituents compiled from published GC-MS and HPLC-DAD-ESI-MS extract analyses against human cysteinyl leukotriene receptor 1 (**CysLT1R**, PDB 6RZ4, UniProt Q9Y271), a class A G-protein-coupled receptor (GPCR) that mediates leukotriene-driven bronchoconstriction and vascular inflammation and is targeted clinically by pranlukast, zafirlukast, and montelukast.

To evaluate this library with controlled structural and chemical baselines, we combined primary literature and chemical-identity auditing, four-database *Viridiplantae* occurrence mapping, pH 7.4 receptor preparation of 6RZ4 validated in Phenix 2.3 (0.000 Å displacement across all 2,217 experimental heavy atoms), blind SMILES-based ligand preparation, and matched 3-seed (`101, 202, 303`) consensus docking across **AutoDock Vina 1.2.7**, **AutoDock4**, and **RxDock 2013.1.1**. Co-crystallized **pranlukast** (`PRA`) serves as the positive control throughout, and scoring performance is calibrated against a curated human CysLT1R (`Q9Y271`) BioAssay set (`ROC-AUC = 0.84`, `BEDROC₂₀ = 0.83`, `EF5% = 6.0×` vs. property-matched decoys). Across the 86 screened compounds, top-ranking candidates partition into three orthosteric binding motifs—an amphiphilic steroid conjugate (`#1` glycocholic acid), channel-filling plant terpenoids and sterols (`#2` squalene, `#3` α-tocopherol, `#4` β-sitosterol, `#6` stigmasterol, `#13` geranylgeraniol), and a stereodefined polar plant lignan glucoside (`#5` (+)-lariciresinol 4-O-β-D-glucopyranoside)—establishing a structurally defined panel for explicit-solvent membrane molecular dynamics (MD) and binding free-energy calculations.

**Contents:** [1. Target Architecture](#1-target-architecture-human-cyslt1r-pdb-6rz4) · [2. Library Curation & Provenance](#2-compound-library-chemical-identity-and-botanical-provenance) · [3. Receptor Preparation](#3-receptor-preparation-and-validation-pdb-6rz4) · [4. Ligand Prep & Protocol Validation](#4-ligand-preparation-and-protocol-validation) · [5. Consensus Screening & Binding Modes](#5-consensus-screening-and-orthosteric-binding-modes) · [6. Pocket Waters & Physicochemical Profile](#6-bridging-water-sensitivity-and-physicochemical-profile) · [7. Candidate Panel for Membrane MD](#7-candidate-panel-for-explicit-solvent-membrane-md) · [8. Data & Reproduction](#8-data-interactive-viewer-and-reproduction)

---

## 1. Target Architecture: Human CysLT1R (PDB 6RZ4)

Small-molecule recognition in human CysLT1R (PDB 6RZ4, 2.70 Å) is governed by an amphipathic orthosteric pocket divided into two chemically distinct subpockets (**Figure 1**). At one end lies a **polar, cationic subpocket** formed by Arg79 and Arg253, which coordinate the anionic tetrazolate ring of pranlukast (pKa ≈ 4.9, formal charge −1 at pH 7.4), reinforced by a direct hydrogen bond from Tyr104 (2.7 Å), aromatic stacking with His256, Phe150, and Phe158, and two ordered crystallographic waters (**W2106**, **W2111**) bridging pranlukast to Thr100, Arg79, Tyr104, and Tyr249. Extending from this polar site toward the lipid-facing transmembrane helices is an elongated **lipophilic tunnel** lined by Phe150, Phe158, Tyr108, Leu189, Leu257, and Leu281.

This architecture has a direct consequence for natural-product docking: C₁₅–C₃₀ terpenoids and phytosterols can achieve favorable van der Waals scores solely by burying nonpolar surface area inside the lipophilic tunnel without engaging the Arg79/Arg253/Tyr104 recognition network. Docking scores are therefore interpreted jointly with BioAssay score calibration, 3D/2D residue-contact mapping, PoseBusters conformational checks, retained-water sensitivity, and natural-product database retrieval scope.

![Figure 1](outputs/figures/fig1_cyslt1r_pocket_and_cavity_anatomy.png)

*Figure 1. Orthosteric architecture of human CysLT1R (PDB 6RZ4) prepared at pH 7.4. (A) Upright 7-TM bundle across the schematic ~30 Å POPC hydrophobic core showing conserved disulfides (Cys14–Cys267, Cys96–Cys173), the ECL2 lid, co-crystallized pranlukast (KNT), the class A allosteric Na⁺ site (Ash69/Asp291), and the excised ICL3 break (Lys222/Leu225). (B) The 30 × 30 × 30 Å grid box (Vina / AutoGrid4) overlaid with the 1,491 Å³ RxDock orthosteric cavity isosurface. (C) Cutaway amphipathic pocket surface colored by local residue chemistry: cationic clamp (Arg79, Arg253; blue), polar subpocket (Tyr104, Tyr249; teal), acidic rim (Glu175; red), and lipophilic tunnel (Phe150, Phe158, Leu281; sand). (D) Crystal binding mode of pranlukast (KNT) and bridging waters W2106 and W2111.*

---

## 2. Compound Library, Chemical Identity, and Botanical Provenance

The 86 screened compounds derive from two published analytical studies of *A. bunius* extracts: 12 headspace GC-MS volatiles from [Muñoz et al. (2021)](https://doi.org/10.1016/j.toxrep.2021.06.010) and 42 GC-MS plus 32 HPLC-DAD-ESI-MS annotations from [Yelliantty et al. (2022)](https://doi.org/10.1590/fst.61320), alongside **pranlukast** (`PRA`, CID 4887) as the positive control.

Auditing both source studies against PubChem records and RDKit stereochemical checks established three boundary conditions for interpreting screening results ([Supporting Figures S5 and S7](outputs/figures/supplementary/README.md)):

1. **Analytical identification level:** All 86 source compounds were assigned by untargeted mass-spectrometry library or formula matching (MSI Level 2–3; zero authentic-standard confirmations). The tentative HPLC-DAD-ESI-MS subset includes entries uncommon in plants, such as synthetic alkylbenzenesulfonate and ethoxylate surfactants (`DBA`, `UBS`, `OCT`), mammalian steroids and eicosanoids (`EPI`, `DPF`), and an industrial azo dye (`DPR`, *Disperse Red 17*, which carried a `"Similar to:"` qualifier in the primary table).
2. **CID identity and stereochemical curation:** Cross-checking primary-literature compound names against the 2022 thesis Appendix A PubChem CIDs confirmed structures for 85 of 86 entries (including synonyms `RHA` *Rhamnol* = β-sitosterol, CID 222284, and `TET` *Tetraprenol* = geranylgeraniol, CID 5281365) and identified one inherited Appendix A CID misassignment: `BUT`, reported as *Butylacetate* (`C₆H₁₂O₂`, Yelliantty Table 1 Row 13), was mapped in Appendix A to *Hexanoate* (`CID 4398339`, formal charge −1; consensus rank `#79`, retained to preserve exact 87-entry Appendix A/B CID traceability with the misassignment documented in [literature_provenance_audit.csv](records/curation/literature_provenance_audit.csv) and [compound_library.json](records/curation/compound_library.json)). In Appendix A, **18 entries carried unassigned tetrahedral stereocenters** and **5 carried unassigned `E/Z` double bonds**. For `#5` **lariciresinol 4-O-glucoside** (`LRG`), flat Appendix A `CID 45027869` (8 unassigned chiral centers) was upgraded for pH 7.4 preparation and screening to canonical higher-plant **(+)-(7S,8R,8′R)-lariciresinol 4-O-β-D-glucopyranoside** (`CID 11972395`, InChIKey `KNFOHFRALRKTOJ-SAOYRWCPSA-N`, 0 unassigned centers; natural `(−)`-enantiomer `CID 10029715` also occurs in plants). Remaining stereochemically incomplete entries—including `#9` 11-deoxyprostaglandin F2β (`DPF`, CID 53394202, 4 chiral centers + 2 `E/Z` bonds), `#14` `TNP` (1 spiro C2 center), `#22` `THA` (8 chiral centers), and `#40` `DHK` (7 chiral centers)—retain single `ETKDGv3`-sampled stereoisomers with stereochemical flags recorded.
3. **Plant natural-product database retrieval scope:** Querying **LOTUS, COCONUT, KNApSAcK, and NPASS** restricted to green plants (*Viridiplantae* via NCBI Taxonomy; [plant_occurrence_audit.csv](records/curation/plant_occurrence_audit.csv)) retrieved *Viridiplantae* records for **53 of the 86 library entries**, whereas **33 had no retrieved plant database record** (`No DB hit`). Separating exact-CID matches from InChIKey-connectivity matches shows that **51 entries** match *Viridiplantae* records by exact modeled CID (`Plant-DB`, including stereodefined `#5 LRG` `CID 11972395`), whereas **2 entries** match only via connectivity isomers (`Conn.-only`): **`#1` glycocholic acid (`GLC`)**, whose modeled cholic stereoisomer `CID 10140` has animal records only (4 species) while its single *Glycine max* record maps to connectivity isomer `CID 45109806`, and **`#30` `(±)-12(13)-DiHOME` (`DDA`, `CID 10236635`)**, whose plant record maps to stereodefined isomer `CID 25320870`. Twelve ubiquitous lipids and sterols (`CIA`, `DCM`, `DEC`, `DLM`, `HAD`, `HXA`, `LIN`, `RHA`, `SQU`, `STE`, `STI`, `VTE`) reached PubChem SDQ's 1,000-row taxonomy query cap (`taxonomy_query_truncated_at_1000 = True`), so their retrieved plant species counts represent lower bounds. All 86 compounds were retained in the screen with retrieval scope annotated.

---

## 3. Receptor Preparation and Validation (PDB 6RZ4)

Removing the engineered ICL3 fusion protein, monoolein lipids, and bulk ions from 6RZ4 leaves two polypeptide segments (A:11–222 and B:225–300; chain breaks >29 Å from the orthosteric pocket) and **29 incomplete surface side chains missing 98 heavy atoms**. Throughout preparation, all **2,217 experimentally resolved receptor heavy atoms were held fixed (0.000 Å drift)** so crystal pocket coordinates remained unaltered.

Receptor reconstruction and pH 7.4 protonation proceeded through four steps, each evaluated with **Phenix 2.3** (`phenix.molprobity`, `phenix.rotalyze`, `phenix.clashscore`) and independent chemical-graph distance checks ([Supporting Figures S1 and S6](outputs/figures/supplementary/README.md)):

1. **Automated side-chain completion and local minimization:** Initial heavy-atom completion yielded a Phenix Clashscore of **19.17** (5.68% rotamer outliers, 3.23° bond-angle RMSD). Constrained local minimization of only the 98 added atoms in MODELLER 10.8 lowered the Clashscore to **9.58** (MolProbity **1.91**), but left four bond-angle outliers >4σ (Asp20, His53, Gln274, Phe296) and strained rotamers (Asp16, Lys265) because gradient minimization distorted bond angles rather than crossing torsional rotamer barriers.
2. **Discrete Phenix rotamer rebuilding and chemical-graph collision check:** Reconstructing the 98 missing atoms from **Phenix ideal-residue and fine rotamer libraries** anchored on fixed experimental N–Cα–Cβ frames (plus a coupled Ile132/Val135 torsion search) eliminated all bond-angle and rotamer outliers and reduced the Clashscore to **1.71**. However, an explicit chemical-graph nonbonded distance check (verified against the Phenix monomer library) identified **three severe heavy-atom collisions** missed by standard Reduce/Probe clash scoring: Lys265–Phe259 (**1.10 Å**), Gln59–Ser56 (**1.54 Å**), and pocket-adjacent Lys183–Leu260 (**1.54 Å**). Interatomic distances <1.6 Å had caused distance-based bonding heuristics to misclassify colliding pairs as covalent links (`Misc. bond` warnings) and omit hydrogens. Rebuilding these three side chains from Phenix ideal geometry (with a 5° 2D χ-scan for Lys183) removed all overlaps (minimum reconstructed contact **2.58 Å**, zero `Misc. bond` warnings, Clashscore **1.70**, MolProbity **1.25**).
3. **pH 7.4 protonation states (PROPKA 3.5.1):** Residue pKa values were evaluated across apo, hydrated, and pranlukast-bound states. Within the conserved class A allosteric Na⁺ site (~15 Å below the orthosteric pocket), buried **Asp69** shifts to a holo pKa of **9.69** adjacent to **Asp291** (**pKa 5.23**); Asp69 was therefore protonated as neutral **Ash69**, forming a 1.89 Å hydrogen bond to Asp291. All ten histidines (including pocket His190 at pKa 3.45 and His256 at pKa 3.93) were assigned neutral tautomers (4 `HID`, 6 `HIE`); Glu175 (pKa 5.23) was kept deprotonated; Arg79 and Arg253 were kept protonated; and disulfides Cys14–Cys267 and Cys96–Cys173 were linked. Pocket residue Leu103 (4.49 Å from pranlukast) showed full density support in the wwPDB validation report and was left unchanged.
4. **Hydrogen placement and GBn2 implicit-solvent relaxation:** An initial PDBFixer / vacuum AMBER14 protonation pass failed `phenix.molprobity --keep-hydrogens` due to C-terminal `OXT` angle distortions (11.6–14.5σ), a 0.48 Å clash from a Gln130 amide flip, and 107 out-of-plane `sp²` hydrogens (4.1–12.9σ). Rebuilding Gln130 in its Phenix `mt0` rotamer, placing analytical planar `sp²` `OXT` oxygens at distal termini Lys222 and Gly300, relaxing only hydrogens in implicit solvent (OpenMM AMBER14 + GBn2, heavy atoms frozen), and projecting `sp²` hydrogens onto their heavy-atom planes resolved all outliers.

Final `phenix.molprobity --keep-hydrogens` validation yielded **Clashscore 0.64**, **MolProbity 1.03**, **98.59% Ramachandran favored (0% outliers)**, zero Asn/Gln/His flips, zero heavy-atom clashes, and **0.000 Å experimental heavy-atom drift**. From these coordinates we exported a **dry** receptor (4,705 atoms; used across all three docking protocols) and a **hydrated** receptor (4,711 atoms) retaining crystallographic waters **W2106** and **W2111**.

---

## 4. Ligand Preparation and Protocol Validation

### 4.1 Physiological pH 7.4 Ligand Preparation

Of the 87 molecules (`PRA` + 86 library compounds; 111 prepared microstates across historical and pH 7.4 branches), 24 carry net ionic charge and 1 (`AHP`) is zwitterionic at pH 7.4 (63 neutral, 19 monoanionic `−1` plus `PRA`, 2 dianionic `−2`, 1 trianionic `−3`, and 1 monocationic `+1`). Every ligand was generated blindly from 1D SMILES without crystal coordinate input, assigned its dominant pH 7.4 protomer, embedded into 20 conformers (`RDKit ETKDGv3`, `seed=20261204`), and minimized with MMFF94 (0 UFF fallbacks; Meeko 0.8.0 PDBQT heavy-atom roundtrip drift ≤ 0.00087 Å). With `#5 LRG` curated to canonical `(+)-(7S,8R,8′R)`-lariciresinol 4-O-β-D-glucopyranoside (`CID 11972395`, 8/8 assigned chiral centers), remaining entries that lack full stereochemical specification in PubChem (Section 2) are represented by the lowest-energy `ETKDGv3`-sampled stereoisomer. Because RxDock's SDF parser reads formal charges from legacy V2000 atom-block columns rather than `M  CHG` lines, formal charges were written explicitly into both fields.

### 4.2 Orthogonal Docking Protocols

Redocking, full-library screening, and retained-water sensitivity runs were executed uniformly across **three random seeds (`101, 202, 303`)** using three complementary scoring models across two docking engines:

- **AutoDock Vina 1.2.7** — empirical contact, hydrophobic, and hydrogen-bond scoring on a rigid receptor over a 30 × 30 × 30 Å box centered on crystal pranlukast (`exhaustiveness = 32`),
- **AutoDock4** — physics-based force field with explicit Coulomb electrostatics and Stouten desolvation evaluated via AutoGrid4 4.2.9 maps (`--scoring ad4`) over the same rigid 30 × 30 × 30 Å box (`exhaustiveness = 32` redocking; `8` screening), and
- **RxDock 2013.1.1** — genetic-algorithm / Monte Carlo / simplex search inside the 1,491 Å³ `rbcavity` orthosteric volume using AMBER14 receptor charges and terminal polar `-OH`/`-NH₃⁺` rotation within 3.0 Å of the cavity (`RECEPTOR_FLEX = 3.0`; `n = 50` runs/seed redocking, `35` screening).

### 4.3 Blind Crystal Redocking

Redocking accuracy for pranlukast (built blindly from SMILES) was evaluated by symmetry-corrected heavy-atom RMSD directly in the fixed receptor frame without ligand superposition (**Figure 2A–C**). Three-seed median top-1 RMSDs were **0.74 Å** (dry) and **0.75 Å** (+waters) in AutoDock Vina, **1.82 Å** in AutoDock4 (best saved mode 1.21–1.65 Å across seeds, median 1.39 Å), and **2.10 Å** in RxDock (1.82 Å in seed 101; best saved mode 0.97–1.49 Å across seeds, median 1.45 Å), with all top-1 poses passing PoseBusters 0.6.5 checks (`3/3` per arm). Substructure-resolved RMSDs (**Figure 2B**) show consistent recovery of the anionic tetrazolate clamp (3-seed medians 1.01–1.98 Å) and chromone–amide core (0.72–2.31 Å), with larger variance confined to alternative rotamers of the flexible phenylbutoxy tail in the lipophilic tunnel.

Redocking also resolved an intra-run pose-selection artifact in RxDock: ranking runs by intermolecular score alone (`SCORE.INTER`) neglected internal ligand torsional strain and yielded folded poses (3.3–4.9 Å RMSD). Selecting each run's pose by minimum total score (`SCORE` = `SCORE.INTER` + intra-ligand + cavity restraint terms) restored crystal-like geometry (`3/3` PoseBusters passes), while using `SCORE.INTER` of that selected pose for cross-ligand ranking improved active-vs-decoy discrimination (`ROC-AUC 0.85` vs. `0.81` for total `SCORE`).

### 4.4 Human CysLT1R (`Q9Y271`) Enrichment Calibration and Scope

To test whether the docking protocols separate confirmed human antagonists from matched decoys, we curated a strictly human CysLT1R (`UniProt Q9Y271`) benchmark from PubChem BioAssays after excluding non-human assays, cellular leukotriene-release screens, agonists, and off-target receptor assays. The 193-ligand benchmark comprises **22 diverse human antagonists** (IC₅₀ or Kᵢ ≤ 1 µM, formal charge −1, MW 320–650 Da, including zafirlukast and montelukast), **110 property-matched monoanionic decoys** (5:1 matched in charge, MW, cLogP, HBD, HBA, and rotatable bonds; max Morgan Tanimoto < 0.35), **24 experimentally confirmed human CysLT1R inactives**, **25 neutral property-matched decoys**, and 12 internal reference/library comparators.

Against property-matched monoanionic decoys, 2D MW and cLogP baselines yielded `ROC-AUC = 0.50`, confirming absence of size or lipophilicity bias, whereas all three docking methods enriched true antagonists with overlapping 95% bootstrap confidence intervals and the equal-weight **3-method mean-rank consensus** achieved the highest point early enrichment (**BEDROC₂₀ = 0.83**, **EF5% = 6.0×**; **Figure 2D**):

| Method | 3-Seed Pranlukast RMSD (Top-1 / Best Mode) | ROC-AUC vs. Matched Decoys (95% CI) | Early Enrichment (BEDROC₂₀ / EF5%) | ROC-AUC vs. Human Inactives (95% CI) |
|---|---:|---:|---:|---:|
| 2D Null Controls (MW / cLogP) | — | 0.50 (0.36–0.63) / 0.50 | 0.23 / 1.7× | 0.70 / 0.87 |
| AutoDock Vina 1.2.7 | 0.74 Å dry · 0.75 Å +waters | 0.77 (0.65–0.88) | 0.66 / 4.3× | 0.80 (0.66–0.92) |
| AutoDock4 (AutoGrid4 maps) | 1.82 Å / 1.39 Å | 0.77 (0.65–0.87) | 0.64 / 4.3× | 0.87 (0.75–0.96) |
| RxDock (`SCORE.INTER` of top-`SCORE`) | 2.10 Å / 1.45 Å | 0.85 (0.75–0.93) | 0.72 / 5.1× | 0.89 (0.78–0.96) |
| **3-Method Mean-Rank Consensus** | — | **0.84** (0.74–0.93) | **0.83 / 6.0×** | **0.89** (0.78–0.97) |

**Domain of applicability and protocol note:** Because experimentally confirmed potent CysLT1R antagonists are predominantly monoanionic leukotriene mimetics (`charge = −1`), this ROC-AUC / BEDROC calibration validates active-vs-decoy ranking within druglike monoanionic chemical space rather than across neutral lipophilic terpenoids, sterols, or polyols (`63/86` library entries carry `charge = 0`). Benchmark enrichment was evaluated at single-seed (`seed = 101`) settings (`exhaustiveness = 16` Vina, `8` AutoDock4, `n = 35` RxDock), whereas library screening uses 3-seed medians (`101, 202, 303`). Both monoanionic (110) and neutral (25) single-seed decoy distributions are plotted alongside the human antagonists in **Figure 3C**.

![Figure 2](outputs/figures/fig2_protocol_validation_and_benchmark.png)

*Figure 2. Protocol validation on human CysLT1R (6RZ4). (A) Blind SMILES-to-crystal 3D overlays of pranlukast (`seed 101`) from Vina (0.74 Å), AutoDock4 (1.82 Å), and RxDock (1.82 Å) superposed on crystal KNT. (B) Substructure-resolved 3-seed (`101, 202, 303`) median RMSDs (bars) with individual seed points and min–max whiskers across pranlukast's four chemical regions (inset). (C) Three-seed (`101, 202, 303`) top-1 (circles) and best saved-mode (diamonds) RMSDs; all top-1 poses pass PoseBusters checks (`3/3 PB`). (D) Retrospective ROC curves and 95% bootstrap confidence intervals for 22 confirmed human CysLT1R antagonists versus 110 property-matched monoanionic decoys.*

---

## 5. Consensus Screening and Orthosteric Binding Modes

### 5.1 Three-Seed Consensus Ranking of the 86-Compound Library

All 86 library compounds were docked across seeds `101, 202, 303` in the dry 6RZ4 pocket and ranked (`#1`–`#86`) by equal-weight mean rank across Vina, AutoDock4, and RxDock (**Figure 3A, B**). Cross-method rank correlations across the 86 library compounds were Spearman ρ = 0.91 (Vina–AutoDock4), 0.69 (Vina–RxDock), and 0.67 (AutoDock4–RxDock).

Positive-control **pranlukast** (`PRA`) scored more favorably than all 86 library compounds in every method (−12.55 kcal/mol Vina, −12.96 kcal/mol AutoDock4, −35.41 RxDock `SCORE.INTER`); in single-seed `Q9Y271` calibration, `PRA` ranked above 99.1% of matched monoanionic decoys in Vina, 100.0% in RxDock `SCORE.INTER`, and 82.7% in AutoDock4 (`exhaustiveness = 8`). Compared against the 22 confirmed human CysLT1R antagonists (**Figure 3C**, single-seed `seed = 101` calibration), top *A. bunius* scaffolds scored below the active-set median in Vina and AutoDock4 (overlapping the upper decoy distribution), whereas stereodefined polar glucoside **#5 (+)-lariciresinol 4-O-β-D-glucopyranoside (`LRG`, `CID 11972395`)** ranked above 81.8% of human antagonists and 99.1% of monoanionic decoys in RxDock `SCORE.INTER` (−34.07; `#1` of 86 in 3-seed RxDock screening) while scoring −8.94 kcal/mol in Vina and −9.41 kcal/mol in AutoDock4 (3-seed medians −8.94 and −9.38 kcal/mol) due to RxDock's stronger polar hydrogen-bond weighting relative to Vina and AutoDock4's desolvation terms. Because static and semi-rigid docking omit receptor conformational reorganization, membrane partitioning, and explicit-solvent solvation free energy, these calibrated score distributions provide an exploratory prioritization ranking rather than equilibrium binding affinities.

| Rank | Code | Compound | NP-Database Retrieval | Method Ranks (Vina / AD4 / RxDock) | Median Scores (Vina / AD4 / RxDock) | Pose Quality (PoseBusters) |
|---:|---|---|---|---:|---|---:|
| **Ref** | **PRA** | **Pranlukast *(positive control)*** | Reference | *outperforms 86/86* | **−12.55 / −12.96 / −35.41** | 3/3 pass |
| **#1** | **GLC** | Glycocholic acid | Conn.-only *(1 plant, 4 animal spp.)* | 1 / 3 / 2 | −10.47 / −11.66 / −22.80 | 3/3 pass |
| **#2** | **SQU** | Squalene | Plant-DB *(≥520 plant spp.)* | 4 / 2 / 4 | −9.91 / −11.80 / −20.08 | 3/3 pass |
| **#3** | **VTE** | Vitamin E (α-tocopherol) | Plant-DB *(≥301 plant spp.)* | 2 / 5 / 5 | −10.05 / −11.24 / −19.86 | 3/3 pass |
| **#4** | **RHA** | β-Sitosterol (Rhamnol) | Plant-DB *(≥842 plant spp.)* | 5 / 1 / 10 | −9.64 / −11.83 / −17.83 | 3/3 pass |
| **#5** | **LRG** | (+)-Lariciresinol 4-O-β-D-glucoside | Plant-DB *(29 plant spp.)* | 8 / 8 / 1 | −8.94 / −9.38 / −34.07 | 3/3 pass |
| **#6** | **STI** | Stigmasterol | Plant-DB *(≥656 plant spp.)* | 3 / 4 / 24 | −9.98 / −11.39 / −15.54 | 2/3 *(Vina strained)* |
| **#7** | **EPI** | 17-Epioxandrolone | No DB hit | 7 / 17 / 11 | −9.06 / −8.61 / −17.66 | 3/3 pass |
| **#8** | **DBA** | 4-Dodecylbenzenesulfonic acid | No DB hit | 13 / 9 / 16 | −8.48 / −9.34 / −17.08 | 3/3 pass |
| **#13** | **TET** | Geranylgeraniol *(Tetraprenol)* | Plant-DB *(39 plant spp.)* | 14 / 14 / 18 | −8.46 / −8.92 / −16.76 | 3/3 pass |

*Full 87-row dataset (89 columns): [records/bignay_87_results.csv](records/bignay_87_results.csv).*

![Figure 3](outputs/figures/fig3_consensus_screening_and_calibration.png)

*Figure 3. Three-seed consensus screening of the 86-compound library. (A) Single-method and consensus mean ranks for the top 15 ranked library compounds (3-seed medians), annotated by natural-product database retrieval status (`Plant-DB`, `Conn.-only`, `No DB hit`). (B) Top 12 Viridiplantae-matched scaffolds (`51 Plant-DB` exact-CID + `2 Conn.-only` isomer hits) and retrieved plant species counts. (C) Single-seed (`seed = 101`) human CysLT1R (`Q9Y271`) BioAssay calibration showing focal library comparators alongside confirmed human antagonists (22) and property-matched monoanionic (110) and neutral (25) decoys across Vina, AutoDock4, and RxDock `SCORE.INTER`; positive-control pranlukast is marked by a horizontal dashed line.*

### 5.2 Predicted Binding Modes and Cross-Engine Pose Agreement

Paired 3D poses and atom-mapped 2D predicted contact diagrams for positive-control pranlukast and representative top-ranked candidates are shown in **Figure 4** (`#2 SQU`, `#4 RHA`, and `#6 STI` in [Supporting Figure S8](outputs/figures/supplementary/README.md)). Positive-control **pranlukast** converges across all three methods and seeds (`med₂₇ = 2.39 Å` across all 27 cross-method seed pairs; 9-pair medians `Vina–AD4 = 1.83 Å`, `AD4–RxDock = 2.33 Å`, `Vina–RxDock = 2.64 Å`; `min₂₇ = 1.08 Å`). Across the 86 library compounds, by contrast, minimum cross-method pair RMSDs have a library median of `2.37 Å` (`38/86 ≤ 2.0 Å`), whereas full 27-pair medians have a library median of `8.61 Å` (`1/86 ≤ 2.0 Å`; pairwise library medians `Vina–AD4 = 8.86 Å`, `Vina–RxDock = 6.87 Å`, `AD4–RxDock = 8.56 Å`). Most top *A. bunius* candidates thus show **selective two-method agreement rather than uniform three-method convergence** (**Figure 6B**), and contacts depicted in **Figure 4** and **Figure S8** represent **predicted contacts of the specified representative pose** rather than uniquely established binding modes.

Positive-control **pranlukast** (**Figure 4A, B**; Vina +Waters, `seed 202`, −13.24 kcal/mol, 0.73 Å vs. crystal) bridges both subpockets: its anionic tetrazolate engages Arg79 (4.5 Å salt bridge) and Arg253, forms hydrogen bonds with Tyr104 (3.0–3.1 Å) and waters W2106 (2.9–3.2 Å) and W2111 (3.0 Å), stacks with His256, Phe150, Phe158, and Tyr108, and extends its phenylbutoxy tail down the lipophilic tunnel (`7/7` crystal polar/aromatic anchors).

Top-ranked library candidates span three structural binding hypotheses:

- **Amphiphilic steroid conjugate (`#1` glycocholic acid, `GLC`; Figure 4C, D — Vina dry, `seed 101`, −10.46 kcal/mol):** Ranks `#1` in Vina, `#3` in AutoDock4, and `#2` in RxDock. Vina and RxDock agree closely (`med_VR = 2.73 Å`; `min₂₇ = 0.83 Å`), whereas AutoDock4 predominantly samples an inverted channel orientation (`med_VA = 8.18 Å`, `med_AR = 7.83 Å`, `med₂₇ = 7.83 Å`). In the Vina `seed 101` pose, `GLC` packs its steroid nucleus against Phe158, Leu189, and Leu257 and forms **five predicted hydrogen bonds** via its C24 glycyl-carboxylate and steroid hydroxyls to Arg253 (2.8 Å), Ser193 (2.8–2.9 Å), Ser155 (3.0 Å), Tyr108 (3.0 Å), and Gln274 (3.1 Å). Because `CID 10140` is a mammalian bile acid whose single *Glycine max* database record maps only to connectivity isomer `CID 45109806` (`Conn.-only`) and derives from an unconfirmed HPLC-MS peak, authentic-standard LC-MS/MS verification in *A. bunius* is required.
- **Channel-filling plant terpenoids and sterols (`#2` squalene, `#3` α-tocopherol, `#4` β-sitosterol, `#6` stigmasterol, `#13` geranylgeraniol; Figure 4E, F & Supporting Figure S8):** Well-documented plant metabolites (39 to ≥842 plant species; `Plant-DB`) that occupy the lipophilic tunnel (`0/7` crystal polar anchors across methods) and frequently sample opposing head-to-tail orientations in one scoring model: `VTE` agrees between Vina and RxDock (`med_VR = 2.25 Å`, `min₂₇ = 0.93 Å`) vs. AutoDock4 (`med_VA = 11.50 Å`, `med_AR = 12.57 Å`, `med₂₇ = 11.50 Å`); `STI` agrees between Vina and AutoDock4 (`med_VA = 1.07 Å`, `min₂₇ = 0.92 Å`) vs. RxDock (`med_AR = 6.43 Å`, `med_VR = 6.78 Å`, `med₂₇ = 6.43 Å`); `RHA` agrees moderately between AutoDock4 and RxDock (`med_AR = 3.29 Å`, `min₂₇ = 1.48 Å`) vs. Vina (`med_VR = 9.35 Å`, `med_VA = 9.93 Å`, `med₂₇ = 9.69 Å`); flexible C₃₀ `SQU` spans `3.28–4.73 Å` across pairs (`med₂₇ = 3.98 Å`, `min₂₇ = 2.55 Å`); and `TET` diverges across pairs (`med₂₇ = 9.70 Å`, `min₂₇ = 2.30 Å`). In the Vina `seed 202` pose (**Figure 4E, F**, −10.05 kcal/mol), α-tocopherol forms a predicted hydrogen bond from its chromanol hydroxyl to the ECL2 backbone carbonyl of **Phe174 (2.9 Å)** while threading its phytyl chain along Phe158, Val186, Leu189, Leu257, and Leu281; squalene (`Vina dry, seed 303`, −9.91 kcal/mol) and β-sitosterol (`Vina dry, seed 202`, −9.63 kcal/mol) form hydrophobic contacts only. Auditing all 261 exact median-seed poses with **PoseBusters 0.6.5** (`78/87` Vina, `83/87` AutoDock4, `87/87` RxDock; `75/87` all three) flagged **stigmasterol's** (and `#11 UBS`'s) top Vina pose for internal-energy strain, whereas stigmasterol's AutoDock4 pose (`seed 101`, −11.39 kcal/mol, forming a predicted 3.2 Å hydrogen bond to Gln252) and RxDock pose pass all checks ([Supporting Figure S8](outputs/figures/supplementary/README.md)).
- **Stereodefined polar plant lignan glucoside (`#5` (+)-lariciresinol 4-O-β-D-glucopyranoside, `LRG`, `CID 11972395`; Figure 4G, H — RxDock dry, `seed 101`, `SCORE.INTER` −34.07):** Ranks `#1` in RxDock and `#8` in both Vina and AutoDock4 (`Plant-DB`, 29 plant species), passing PoseBusters across all three methods (`3/3`). Stereodefined `(+)-LRG` achieves sub-ångström agreement between Vina and RxDock (`med_VR = 0.96 Å`, `min₂₇ = 0.69 Å`) and 3.1–3.2 Å agreement with AutoDock4 (`med_AR = 3.14 Å`, `med_VA = 3.24 Å`, `med₂₇ = 3.14 Å`, `max₂₇ = 3.45 Å`), engaging `3/7` crystal polar/aromatic anchors in RxDock (`1/7` in Vina, `2/7` in AutoDock4). In the RxDock `seed 101` representative pose (**Figure 4G, H**), `(+)-LRG` forms **five predicted hydrogen bonds** to Phe174 (2.5 Å), Thr154 (2.8 Å), Ser155 (2.9 Å), **Tyr104 (2.9 Å)**, and Val186 (3.0–3.1 Å), accompanied by aromatic stacking with Phe158.

![Figure 4](outputs/figures/fig4_binding_modes_3d_and_2d_interactions.png)

*Figure 4. Selected single-pose 3D binding modes (left) and atom-mapped 2D predicted contact diagrams (right) for (A, B) positive-control pranlukast (Vina +Waters, seed 202, −13.24 kcal/mol), (C, D) #1 glycocholic acid (Vina dry, seed 101, −10.46 kcal/mol; Conn.-only), (E, F) #3 α-tocopherol (Vina dry, seed 202, −10.05 kcal/mol; Plant-DB), and (G, H) stereodefined #5 (+)-lariciresinol 4-O-β-D-glucopyranoside (CID 11972395; RxDock dry, seed 101, SCORE.INTER −34.07; Plant-DB). Supporting Figure S8 shows #2 squalene (Vina dry, seed 303), #4 β-sitosterol (Vina dry, seed 202), and #6 stigmasterol (PoseBusters-valid AutoDock4 dry, seed 101).*

---

## 6. Bridging-Water Sensitivity and Physicochemical Profile

### 6.1 Crystallographic Pocket Waters (W2106 and W2111)

To evaluate steric and hydrogen-bonding sensitivity to conserved pocket waters W2106 and W2111, 28 representative states were re-docked in AutoDock Vina across seeds `101, 202, 303` with both water oxygens fixed at their crystal positions (**Figure 5**; 3-seed dry vs. hydrated Spearman ρ = 0.87). Water hydrogen bonds were evaluated using orientation-unbiased water oxygen donor/acceptor geometry (`d ≤ 3.5 Å`, acceptor lone-pair hemisphere ≥ 90°, invariant to rigid 3D water-hydrogen rotation) so counts are independent of crystal KNT-templated hydrogen orientations. Positive-control **pranlukast** shifted by −0.69 kcal/mol (−12.55 → −13.24 kcal/mol), engaging both W2106 (3.2 Å) and W2111 (3.0 Å) across `3/3` seeds (**Figure 5A, D, E**). Stereodefined polar glucoside **#5 LRG** accommodated W2111 via a 3.1 Å hydrogen bond across `3/3` seeds (−0.15 kcal/mol, −8.94 → −9.10 kcal/mol; **Figure 5B, E**), with modest favorable shifts also observed for `#29 LIN` (−0.26 kcal/mol, `2/3` W2111 seeds), `#19 EBC` (−0.24 kcal/mol, `3/3` seeds), `#26 FAR` (−0.22 kcal/mol), and sulfonates `#8 DBA` (−0.14 kcal/mol, `3/3` seeds) and `#11 UBS` (−0.15 kcal/mol, `2/3` seeds).

Conversely, rigid steroids and bulky scaffolds overlapped the fixed W2111 position: **#7 17-epioxandrolone (`EPI`)** approached W2111 within 1.3 Å in its dry pose and incurred a +1.80 kcal/mol penalty when W2111 was retained (**Figure 5C, E**), alongside `#17 MLA` (+1.52), `#14 TNP` (+1.05), `#22 THA` (+0.67), `#12 DPR` (+0.51), `#40 DHK` (+0.49), `#1 GLC` (+0.46), `#4 RHA` (+0.32), `#6 STI` (+0.29), and `#3 VTE` (+0.28 kcal/mol). Because Vina's united-atom water potential treats water oxygens isotropically at fixed coordinates—omitting water translation, dipole reorientation, and bulk-solvent displacement thermodynamics—these ΔVina shifts serve solely as static steric and hydrogen-bonding indicators.

![Figure 5](outputs/figures/fig5_water_bridges_and_contact_fingerprints.png)

*Figure 5. Retained-water sensitivity and orthosteric contact fingerprints. (A–C) 3D overlays of dry versus retained-water (+W2106, W2111) Vina poses for positive-control PRA (ΔVina = −0.69 kcal/mol; W2106 + W2111 H-bonds in 3/3 seeds), stereodefined #5 LRG (ΔVina = −0.15 kcal/mol; W2111 H-bond in 3/3 seeds), and #7 EPI (ΔVina = +1.80 kcal/mol; 1.3 Å steric overlap with W2111). (D) Orthosteric residue contact fingerprint comparing the seven crystal polar/ionic/π anchors against core hydrophobic wall contacts across crystal KNT, positive-control PRA, and top-ranked library compounds (using PoseBusters-valid AutoDock4 poses where Vina fails internal-energy checks on #6 STI and #11 UBS). (E) Three-seed hydrated-minus-dry Vina score shifts across the 28-state subset (bars = 3-seed medians; circles and whiskers = individual seeds and min–max spans).*

### 6.2 Physicochemical Descriptors and ADMET-AI Profile

Physicochemical distributions (`cLogP`, `TPSA`), PAINS/Brenk structural alerts, and ADMET-AI v2.0.1 ensemble predictions are summarized in **Figure 6**. Lipophilic terpenoids and sterols (`#2 SQU`, `#3 VTE`, `#4 RHA`, `#6 STI`, `#13 TET`) exceed Lipinski oral lipophilicity thresholds (`cLogP` 6.1–10.6 vs. ≤ 5), carry isolated-alkene or long-chain Brenk alerts (1–2 alerts, except α-tocopherol with 0 alerts), show predicted human intestinal absorption (`HIA`) of 1.00 and oral bioavailability of 0.24–0.64, and exhibit elevated predicted `hERG` block probabilities (0.78–0.92). Stereodefined polar glucoside `#5 LRG` (`cLogP = 0.1`, `TPSA = 167.5 Å²`) carries zero PAINS/Brenk alerts and exceeds Veber polar surface area limits (`≤ 140 Å²`), with predicted `HIA = 0.84`, oral bioavailability `0.80`, `hERG = 0.63`, and `DILI = 0.71`. Glycocholic acid (`#1 GLC`, `cLogP = 2.6`, `TPSA = 127.1 Å²`) satisfies Lipinski and Veber criteria with zero PAINS/Brenk alerts and lower predicted toxicity (`hERG = 0.37`, `DILI = 0.03`). All ADMET-AI probabilities are treated strictly as computational prioritization descriptors rather than experimental measurements.

![Figure 6](outputs/figures/fig6_druglikeness_pose_convergence_and_admet.png)

*Figure 6. Physicochemical space, cross-engine pose agreement, and ADMET-AI predictions. (A) Crippen cLogP versus topological polar surface area (TPSA) across all 86 library compounds and positive-control PRA, stratified by natural-product database retrieval status (51 Plant-DB, 2 Conn.-only, 33 No DB hit). (B) Cross-engine symmetry-corrected heavy-atom RMSD across top candidates and positive-control PRA, plotting all three 9-pair pairwise engine medians (Vina–AD4, Vina–RxDock, AD4–RxDock), 27-pair interquartile boxes and min–max spans, annotated minimum cross-engine pair RMSDs (min₂₇), and PoseBusters pass counts (PB). (C) Split ADMET-AI v2.0.1 probability heatmaps with separate colorbars for predicted oral absorption (left, YlGnBu; higher = more favorable) and predicted toxicity liabilities (right, YlOrRd; higher = higher predicted risk).*

---

## 7. Candidate Panel for Explicit-Solvent Membrane MD

Four structural groups define an exploratory hypothesis panel for explicit-solvent **POPC membrane MD (`scripts/md/`)** and **binding free-energy (`scripts/free_energy/`)** calculations (currently reserved directories):

| Group & Compounds | Pose Selection & Pre-MD Prerequisites | Target Questions for Membrane MD & Free Energy |
|---|---|---|
| **1. Positive Control**<br/>Pranlukast (`PRA`) | Vina/crystal pose (0.74 Å dry / 0.73 Å +waters vs. crystal; `med₂₇ = 2.39 Å` across methods); `7/7` crystal polar anchors | Establish reference pocket residence (< 2 Å), Arg79/Tyr104/Arg253 persistence, W2106/W2111 exchange rates, and benchmark ΔG_bind. |
| **2. Lipophilic Plant Terpenoids & Sterols**<br/>`#2 SQU`, `#3 VTE`, `#4 RHA`, `#6 STI` *(AD4 pose)*, `#13 TET` | `Plant-DB` metabolites (39 to ≥842 plant spp.); use PoseBusters-valid AutoDock4 pose for `STI`; seed competing head-to-tail orientations where methods diverge (`VTE` `med₂₇ = 11.50 Å`, `RHA` `9.69 Å`, `TET` `9.70 Å`, `STI` `6.43 Å`) | Test whether lipophilic tunnel burial maintains orthosteric residence (< 3 Å), resolves head-to-tail orientation preference, or partitions toward the POPC bilayer. |
| **3. Polar Plant Lignan Glucoside**<br/>`#5 LRG` *(stereodefined `(+)`-β-D-glucoside, `CID 11972395`)* | Seed the converged Vina/RxDock pose (`med_VR = 0.96 Å`, `min₂₇ = 0.69 Å`, `PB 3/3`) alongside the shifted AutoDock4 cluster (`med_AR = 3.14 Å`); optionally include the natural `(−)`-enantiomer (`CID 10029715`) | Test persistence of the predicted Tyr104/Thr154/Ser155/Phe174 hydrogen-bond network and explicit water reorganization around W2111 against polar desolvation penalty (`TPSA = 167.5 Å²`). |
| **4. Amphiphilic Steroid Conjugate**<br/>`#1 GLC` *(Vina/RxDock vs. AD4 poses)* | Seed both the Vina/RxDock consensus orientation (`med_VR = 2.73 Å`, `min₂₇ = 0.83 Å`) and inverted AutoDock4 cluster (`med_VA = 8.18 Å`, `med₂₇ = 7.83 Å`); requires authentic-standard LC-MS/MS verification in *A. bunius* (`Conn.-only`) | Compare stability of the predicted Arg253/Ser193/Ser155/Tyr108/Gln274 hydrogen-bond network against the inverted orientation and evaluate dynamic W2111 displacement. |

**Membrane system preparation notes:** Prior to unrestrained MD, cap the artificial chain termini flanking the excised ICL3 break (`A:Lys222` and `B:Leu225`) with neutral `ACE`/`NME` groups (or a short restrained loop), retain protonated allosteric `Ash69` paired with `Asp291`, and include crystallographic waters `W2106` and `W2111` in a 0.15 M NaCl POPC bilayer.

---

## 8. Data, Interactive Viewer, and Reproduction

- **Dataset & supporting figures:** Browse the complete 87-row table (89 columns) in [records/bignay_87_results.csv](records/bignay_87_results.csv), [Supporting Figures S1–S8](outputs/figures/supplementary/README.md) (receptor QC progression, 3D side-chain collision inspection, pilot conformers, library curation & score parity, and SQU/RHA/STI interaction maps), or open [interactive_6rz4_inspector.html](outputs/figures/supplementary/interactive_6rz4_inspector.html) locally in a browser to inspect 6RZ4 and toggle Vina, AutoDock4, RxDock, and retained-water poses in 3D.
- **Interactive notebooks and local PyMOL session:**
  ```sh
  # Open the interactive synthesis notebook (or chapters notebooks/01_*.py .. 09_report.py)
  conda run -n bignay marimo run notebooks/09_report.py

  # Build and open the multi-scene PyMOL 3D session locally
  /opt/homebrew/bin/pymol -cqr scripts/analysis/render_pymol_main_figures.py
  /opt/homebrew/bin/pymol outputs/figures/6rz4_docking_and_candidates.pse
  ```
- **Automated test suite (57 tests covering math, stereochemistry, rotation-invariant water H-bonds, pairwise RMSD bounds, SHA-256 manifests, Phenix geometry, default script paths, and Google Python Style):**
  ```sh
  conda run -n bignay pytest -v
  MPLCONFIGDIR=/tmp/mpl tools/phenix-2.3-6249/bin/phenix.python -m unittest discover -s tests -p 'test_*.py' -v
  ```

<details>
<summary><strong>Detailed docking &amp; benchmark parameters</strong></summary>

- **Receptor grids & cavities:** Centered at `(40.092, 28.287, 57.099) Å`. AutoDock Vina 1.2.7 and AutoGrid4 4.2.9 use an 80 × 80 × 80 grid at 0.375 Å spacing (30 × 30 × 30 Å box, 13 ligand atom types). RxDock 2013.1.1 uses AMBER14-charged SYBYL MOL2 (+14 net charge), `RECEPTOR_FLEX = 3.0 Å`, and `rbcavity` (`RbtLigandSiteMapper`, 6.0 Å radius around KNT → 1,490.75 Å³, 11,926 voxels).
- **Sampling settings:** Uniform 3 seeds (`101, 202, 303`) across redocking, dry screening, and 28-state retained-water sensitivity (`workers = 2`, `cpu = 2`). AutoDock Vina (`exhaustiveness = 32`, `num_modes = 20`, `energy_range = 3.0`; `exhaustiveness = 16` in single-seed enrichment); AutoDock4 via Vina `--scoring ad4` (`exhaustiveness = 32` redocking, `8` screening/enrichment, `num_modes = 10`); RxDock (`n = 50` runs/seed redocking, `n = 35` screening/enrichment).
- **Ligands, pose QC & RMSD distributions:** 20 ETKDGv3 conformers/microstate (`10` in enrichment; `seed = 20261204`) minimized with MMFF94, exported via Meeko 0.8.0 (max PDBQT roundtrip drift 0.00087 Å) and V2000 atom-block formal-charge SDFs (`#5 LRG` curated to stereodefined `CID 11972395`, 0 unassigned chiral centers). All 261 exact median-seed representative poses (87 × 3) audited with PoseBusters 0.6.5 (`78/87` Vina, `83/87` AD4, `87/87` RxDock; `75/87` all three), ProLIF 2.2.3 parity (Spearman ρ = 0.89), 9-pair (`3 × 3`) and 27-pair cross-method symmetry-corrected RMSD distributions, RDKit descriptors/alerts, and ADMET-AI v2.0.1 (104 endpoints).
- **Human Q9Y271 BioAssay benchmark (N = 193):** Curated human CysLT1R binding/antagonism PubChem BioAssays (AIDs 55231, 102799, 102800, 497575, 1171359, 1333945, 1410776): 22 diverse −1 antagonists, 110 matched −1 decoys (max Morgan Tanimoto 0.329), 24 confirmed human inactives, 25 neutral decoys, plus positive-control PRA and 11 library comparators.

</details>

<details>
<summary><strong>Repository layout &amp; software environments</strong></summary>

```text
.
├── pyproject.toml                   # Package & Google Python Style config (src/ layout)
├── README.md                        # Research overview, methods, results, and Figures 1–6
├── CHANGELOG.md                     # Chronological research & engineering log
├── src/bignay_cadd/                 # Core library (docking, interactions, 2D maps, QC, enrichment)
├── scripts/                         # CLI workflows: curation/, preparation/, validation/, screening/,
│                                    #   analysis/, md/ (reserved), free_energy/ (reserved), supplementary/
├── records/                         # Tracked CSV/JSON evidence tables & SHA-256 manifests
│   ├── bignay_87_results.{csv,json} # Canonical 87-row table (Ref PRA + 86 library compounds, 89 cols)
│   └── curation/  validation/  screening/  md/  free_energy/
├── inputs/                          # Tracked raw deposits/caches, crystal reference, & prepared 6RZ4/ligands
├── outputs/                         # Tracked docking poses, QC, HTML reports, PyMOL .pse, & Figures 1–6 / S1–S8
├── notebooks/                       # Interactive Marimo chapters 01–09 (HTML exports in outputs/reports/)
├── environment/                     # Frozen environment specs (bignay, eval-venv, ad4-env, rxdock-env)
├── tests/                           # Pytest, Phenix iotbx & Google Python Style AST tests (57 tests)
├── tools/  &  **/archive/           # [git-ignored] Isolated tool binaries & superseded trial archives
```

| Environment | Spec File | Role & Key Pinned Stack |
|---|---|---|
| `bignay` (primary Conda) | [bignay-history.yml](environment/bignay-history.yml) | Python 3.11, NumPy 1.26.4, RDKit 2026.09.3, Meeko 0.8.0, OpenMM, Gemmi, PROPKA 3.5.1, Marimo, Pytest |
| `tools/eval-venv` (venv) | [eval-venv-pip-freeze.txt](environment/eval-venv-pip-freeze.txt) | PoseBusters 0.6.5, ProLIF 2.2.3, ADMET-AI 2.0.1, PyTorch 2.15, MDAnalysis 2.11 |
| `tools/ad4-env` (Conda) | [ad4-env-conda-list.txt](environment/ad4-env-conda-list.txt) | AutoGrid4 4.2.9 (osx-arm64) |
| `tools/rxdock-env` (Conda) | [rxdock-env-conda-list.txt](environment/rxdock-env-conda-list.txt) | RxDock 2013.1.1 (`rbcavity`, `rbdock`) |
| Standalone tools | `tools/` & Homebrew | Phenix 2.3 (MolProbity, RDKit 2026.03.5), AutoDock Vina 1.2.7, PyMOL 3.1.0 |

</details>

<details>
<summary><strong>End-to-end CLI reproduction commands</strong></summary>

```sh
# 1. Library curation & 4-database Viridiplantae occurrence audit
conda run -n bignay python scripts/curation/build_compound_library.py --mode all --overwrite
python3 scripts/curation/audit_literature_provenance.py --overwrite
conda run -n bignay python scripts/curation/audit_plant_occurrence.py --from-cache --overwrite

# 2. Receptor (pH 7.4) & SMILES-only ligand preparation
conda run -n bignay python scripts/preparation/export_receptor_pdbqt.py
python3 scripts/preparation/build_ad4_maps.py --overwrite
conda run -n bignay python scripts/preparation/prepare_rxdock_receptor.py
conda run -n bignay python scripts/preparation/prepare_library_ligands.py --resume --overwrite

# 3. Crystal redocking & human Q9Y271 enrichment calibration
conda run -n bignay python scripts/validation/run_vina_redocking.py
conda run -n bignay python scripts/validation/run_multimethod_redocking.py
conda run -n bignay python scripts/validation/build_enrichment_benchmark.py
conda run -n bignay python scripts/validation/run_vina_enrichment.py --workers 2 --cpu 2 --resume --overwrite
conda run -n bignay python scripts/validation/run_multimethod_enrichment.py --engine rxdock --n-runs 35 --workers 2 --resume --overwrite
conda run -n bignay python scripts/validation/run_multimethod_enrichment.py --engine ad4 --exhaustiveness 8 --num-modes 10 --workers 2 --cpu 2 --resume --overwrite
conda run -n bignay python scripts/validation/evaluate_consensus_enrichment.py --overwrite

# 4. Matched 3-seed screening & retained-water sensitivity
conda run -n bignay python scripts/screening/run_vina_screening.py --workers 2 --cpu 2 --resume --overwrite
conda run -n bignay python scripts/screening/run_multimethod_screening.py --engine rxdock --seeds 101 202 303 --n-runs 35 --workers 2 --resume --overwrite
conda run -n bignay python scripts/screening/run_multimethod_screening.py --engine ad4 --seeds 101 202 303 --exhaustiveness 8 --num-modes 10 --workers 2 --cpu 2 --resume --overwrite
conda run -n bignay python scripts/screening/run_hydrated_sensitivity.py --workers 2 --cpu 2 --resume --overwrite

# 5. Post-docking QC, ADMET-AI, master evidence table & Figures 1–6 + S1–S8
conda run -n bignay python scripts/analysis/analyze_interactions.py --overwrite
tools/eval-venv/bin/python scripts/analysis/run_pose_qc_parity.py --overwrite
conda run -n bignay python scripts/analysis/compute_descriptors.py --overwrite
tools/eval-venv/bin/python scripts/analysis/run_admet_ai.py --overwrite
conda run -n bignay python scripts/analysis/build_master_results.py --recompute-posebusters --overwrite
/opt/homebrew/bin/pymol -cqr scripts/analysis/render_pymol_main_figures.py
conda run -n bignay python scripts/analysis/build_publication_figures.py
conda run -n bignay python scripts/supplementary/generate_supplementary_figures.py
/opt/homebrew/bin/pymol -cqr scripts/supplementary/render_pymol_supplementary.py
conda run -n bignay python scripts/supplementary/compose_pymol_supplementary.py
conda run -n bignay python scripts/supplementary/export_3d_viewer_data.py
```

</details>
