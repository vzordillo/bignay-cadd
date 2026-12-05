# Pilot source audit

The local thesis text confirms PRA pranlukast CID 4887 (Appendix A printed p. 93, PDF page 106), GLC glycocholic acid CID 10140 (printed p. 87, PDF page 100), and STI stigmasterol CID 5280794 (printed p. 95, PDF page 108). `pilot-compounds.csv` contains the transcription and cached PubChem structure checks. Source chemical drawings, plant occurrence evidence, and the full 87-entry library remain unaudited.

## Historical protocol

Methods printed pp. 45–47 (PDF pages 58–60) specify a rigid receptor and flexible ligands, a box centered at (40.092, 28.287, 57.099) Å with full lengths (30, 30, 30) Å, Vina exhaustiveness 32, 20 modes, and energy range 3 kcal/mol. AD4 settings are spacing 0.25 Å, 500 GA runs, population 300. Seeds and the exact original Vina build remain unresolved. Maestro/ADT/Avogadro preparation differs from our proposed modern implementation.

Table 4 printed p. 51 (PDF page 64) agrees with the three pilot score/rank/RMSD rows in Appendix B printed p. 98 (PDF page 111). GLC and STI have better reported AD4 scores than PRA; PRA has the better Vina score and rank sum. These scores do not establish higher physical affinity. Methods text ambiguously mixes inter-engine and experimental-reference RMSD; historical reported RMSD is not an independently verified redocking metric. Cross-engine score averages are not used for scientific inference.

## Receptor reference

Raw mmCIF and CCD dictionary are in `inputs/raw/6rz4/`; the coordinate-preserving reference is `inputs/reference/6rz4/KNT-crystal.sdf`. It contains 36 heavy atoms from author chain A residue 2001. Chemical bonds and formal charges came from the CCD, with no minimization or protonation prediction. Atom-name mapping is retained in the SDF and reference record. Serialized SDF coordinates match the input coordinates exactly. All reference heavy atoms lie inside the historical box; this is a coordinate coverage check, not docking validation.

The downloaded structure revision history ends 2024-11-13, so it is not necessarily identical to the structure available to the 2022 thesis. The experimental resolution is 2.70 Å, and deposited R-work/R-free are 0.228/0.254. Chain A includes the receptor and soluble cytochrome b562 fusion. Construct mapping and missing residues require inspection before preparation.

The downloaded wwPDB report is dated 2026-03-10. It reports KNT RSCC 0.91 and RSR 0.12, while also flagging one bond-length, nine bond-angle, and two torsion outliers. Preserve the experimental coordinates and inspect these findings before selecting validation criteria. `6rz4-deposited-qc.json` records the deposited QC; no local MolProbity or post-preparation QC has run.

## Reproduce and inspect

Use the URLs and hashes in `input-manifest-2026-12-03.json` to obtain and verify ignored raw inputs. With `bignay` active, run `python scripts/extract_reference.py` and `python scripts/audit_pilot.py` from the repository root. These scripts refuse to replace existing results. For thesis text extraction on macOS, run `swift -module-cache-path /tmp/bignay-swift-cache scripts/extract_pdf_text.swift INPUT.pdf OUTPUT.json`. Text extraction is not a visual audit of chemical drawings.

Next: inspect construct mapping, pocket outliers and waters/ions, define preparation decisions, and choose a protonation policy before generating receptor or ligand PDBQT.
