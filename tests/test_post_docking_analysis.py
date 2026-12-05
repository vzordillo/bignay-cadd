"""Unit and integration tests for post-docking interactions, descriptors, Pareto ranking, figures, and notebooks."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.ranking import assign_pareto_layers

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    from bignay_cadd.descriptors import (
        DESCRIPTOR_METHOD_METADATA,
        compute_compound_descriptors,
        get_catalog_sizes,
    )
    from bignay_cadd.interaction_diagram_2d import draw_2d_interaction_diagram
    from bignay_cadd.interactions import (
        audit_pose_chemistry_and_internal_geometry,
        build_crystal_knt_variants,
        compute_bitset_tanimoto,
        detect_interactions,
        extract_receptor_features,
    )

    HAS_RDKIT_AND_NUMPY = True
except ImportError:
    HAS_RDKIT_AND_NUMPY = False


KNT_EXPECTED_SHA256 = "73ce4a507d9bfa1251bae653c46a317aa3bb1fdcc2692f0bcdcb7a90bcf694cc"


class PostDockingRecordsAndNotebooksTests(unittest.TestCase):
    """Verify post-docking interaction, descriptor, master results, figure, and notebook artifacts."""

    def test_interactions_records_integrity(self) -> None:
        """Verify 111-state protein-ligand interaction records and crystal KNT SHA-256."""
        csv_path = ROOT / "records" / "screening" / "interactions_87_vina_dry.csv"
        json_path = ROOT / "records" / "screening" / "interactions_87_vina_dry.json"
        knt_path = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(json_path.is_file(), f"Missing {json_path}")

        self.assertEqual(hashlib.sha256(knt_path.read_bytes()).hexdigest(), KNT_EXPECTED_SHA256)

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 111)

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(data["method"]["analysis_implementation"], "custom_rdkit_numpy_geometric_v1")
        self.assertEqual(data["method"]["tanimoto_zero_vector_policy"], 0.0)
        self.assertEqual(hashlib.sha256(csv_path.read_bytes()).hexdigest(), data["output_files"]["csv_sha256"])

        qc = data["pose_qc_summary"]
        self.assertEqual(qc["total_states_evaluated"], 111)
        self.assertEqual(qc["total_top1_poses_evaluated"], 555)
        self.assertTrue(qc["all_555_top1_poses_passed"])
        self.assertEqual(qc["failure_count"], 0)

        pra = data["pra_deprot_benchmark"]
        self.assertGreaterEqual(float(pra["consensus_tanimoto_all_vs_knt"]), 0.65)
        self.assertEqual(float(pra["consensus_tanimoto_polar_vs_knt"]), 1.0)
        self.assertEqual(int(pra["knt_polar_anchor_overlap_count"]), 7)

    def test_descriptors_records_integrity(self) -> None:
        """Verify 87-compound physicochemical descriptor and structural-alert records."""
        csv_path = ROOT / "records" / "screening" / "descriptors_87.csv"
        json_path = ROOT / "records" / "screening" / "descriptors_87.json"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(json_path.is_file(), f"Missing {json_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        self.assertEqual(len({r["code"] for r in rows}), 87)

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(data["method"]["admet_ml_status"], "not_run_locally_pending_optional_tool_approval")
        self.assertEqual(data["catalog_sizes"], {"pains_entries": 480, "brenk_entries": 105})
        self.assertEqual(data["cohort_summary"]["total_compounds"], 87)
        self.assertEqual(data["cohort_summary"]["plant_documented_compounds"], 53)
        self.assertEqual(data["cohort_summary"]["medchem_clean_plant_documented"], 21)
        self.assertEqual(hashlib.sha256(csv_path.read_bytes()).hexdigest(), data["output_files"]["csv_sha256"])

    def test_master_results_and_publication_figures_integrity(self) -> None:
        """Verify canonical bignay_87_results.{csv,json} and unified publication Figures 1-5."""
        csv_path = ROOT / "records" / "bignay_87_results.csv"
        json_path = ROOT / "records" / "bignay_87_results.json"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(json_path.is_file(), f"Missing {json_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        by_code = {r["code"]: r for r in rows}
        self.assertEqual(by_code["PRA"]["consensus_rank"], "")
        self.assertEqual(by_code["PRA"]["vina_rank"], "")
        self.assertEqual(by_code["PRA"]["pareto_layer_all86"], "")
        self.assertEqual(int(by_code["GLC"]["consensus_rank"]), 1)
        self.assertEqual(by_code["GLC"]["pareto_layer_all86"], "1")
        self.assertEqual(by_code["GLC"]["pareto_layer_plant_yes"], "1")
        self.assertEqual(by_code["VTE"]["pareto_layer_plant_yes"], "1")

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertTrue(data["reference_control"]["beats_all_86_library_in_vina"])
        self.assertTrue(data["reference_control"]["beats_all_86_library_in_ad4"])
        self.assertTrue(data["reference_control"]["beats_all_86_library_in_rxdock_inter"])
        self.assertEqual(data["reference_control"]["library_compounds_beating_reference_any_method"], 0)
        self.assertEqual(data["curation_summary"]["documented_in_plants_counts"], {"Reference": 1, "Yes": 53, "No": 33})
        pc = data["consensus_screening_summary"]["pareto_cohort_counts"]
        self.assertEqual(pc["total_compounds"], 87)
        self.assertEqual(pc["all_86_non_reference"], 86)
        self.assertEqual(pc["plant_documented_53"], 53)
        self.assertEqual(pc["front1_all86_count"], 15)
        self.assertEqual(pc["front1_plant_yes_count"], 14)
        self.assertEqual(hashlib.sha256(csv_path.read_bytes()).hexdigest(), data["output_files"]["master_csv_sha256"])

        expected_stems = (
            "fig1_cyslt1r_pocket_and_cavity_anatomy",
            "fig2_protocol_validation_and_benchmark",
            "fig3_consensus_screening_and_calibration",
            "fig4_binding_modes_3d_and_2d_interactions",
            "fig5_water_bridges_and_contact_fingerprints",
            "fig6_druglikeness_pose_convergence_and_admet",
        )
        for stem in expected_stems:
            png_path = ROOT / "outputs" / "figures" / f"{stem}.png"
            pdf_path = ROOT / "outputs" / "figures" / "pdf" / f"{stem}.pdf"
            self.assertTrue(png_path.is_file(), f"Missing PNG figure {png_path}")
            self.assertTrue(pdf_path.is_file(), f"Missing PDF figure {pdf_path}")
            self.assertGreater(png_path.stat().st_size, 50000)
            self.assertGreater(pdf_path.stat().st_size, 10000)

        for supp_stem in (
            "figS7_library_curation_and_thesis_parity",
            "figS8_additional_candidate_binding_modes",
        ):
            spng = ROOT / "outputs" / "figures" / "supplementary" / f"{supp_stem}.png"
            spdf = ROOT / "outputs" / "figures" / "supplementary" / "pdf" / f"{supp_stem}.pdf"
            self.assertTrue(spng.is_file(), f"Missing supplementary PNG {spng}")
            self.assertTrue(spdf.is_file(), f"Missing supplementary PDF {spdf}")
            self.assertGreater(spng.stat().st_size, 50000)

    def test_pareto_ranking_math_pure_python(self) -> None:
        """Verify non-dominated Pareto layer assignment and NaN validation."""
        sample = [
            {
                "code": "A",
                "median_top1_score_kcal_mol": -10.0,
                "consensus_tanimoto_all_vs_knt": 0.5,
                "top1_cluster1_occupancy": 1.0,
                "qed": 0.6,
            },
            {
                "code": "B",
                "median_top1_score_kcal_mol": -9.0,
                "consensus_tanimoto_all_vs_knt": 0.7,
                "top1_cluster1_occupancy": 0.8,
                "qed": 0.5,
            },
            {
                "code": "C_tieA",
                "median_top1_score_kcal_mol": -10.0,
                "consensus_tanimoto_all_vs_knt": 0.5,
                "top1_cluster1_occupancy": 1.0,
                "qed": 0.6,
            },
            {
                "code": "D_dom",
                "median_top1_score_kcal_mol": -9.5,
                "consensus_tanimoto_all_vs_knt": 0.4,
                "top1_cluster1_occupancy": 0.8,
                "qed": 0.5,
            },
            {
                "code": "E_worst",
                "median_top1_score_kcal_mol": -7.0,
                "consensus_tanimoto_all_vs_knt": 0.1,
                "top1_cluster1_occupancy": 0.2,
                "qed": 0.3,
            },
        ]
        layers = assign_pareto_layers(sample)
        self.assertEqual(layers["A"], 1)
        self.assertEqual(layers["C_tieA"], 1)
        self.assertEqual(layers["B"], 1)
        self.assertEqual(layers["D_dom"], 2)
        self.assertEqual(layers["E_worst"], 3)

        with self.assertRaises(ValueError):
            assign_pareto_layers(
                [
                    {
                        "code": "NAN",
                        "median_top1_score_kcal_mol": float("nan"),
                        "consensus_tanimoto_all_vs_knt": 0.5,
                        "top1_cluster1_occupancy": 1.0,
                        "qed": 0.5,
                    }
                ]
            )

    def test_all_9_marimo_notebooks_and_clean_html_exports(self) -> None:
        """Verify all 9 marimo notebooks parse cleanly and export error-free HTML reports."""
        expected = [
            "01_compound_library",
            "02_receptor_preparation",
            "03_ligand_preparation",
            "04_docking_validation",
            "05_virtual_screening",
            "06_structural_analysis",
            "07_admet_druglikeness",
            "08_candidate_selection",
            "09_report",
        ]
        for stem in expected:
            nb_path = ROOT / "notebooks" / f"{stem}.py"
            self.assertTrue(nb_path.is_file(), f"Missing notebook {nb_path}")
            src = nb_path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(nb_path))
            self.assertIn("mo.ui.run_button", src)
            self.assertIn("mo.stop(", src)

            html_path = ROOT / "outputs" / "reports" / f"{stem}.html"
            self.assertTrue(html_path.is_file(), f"Missing HTML export {html_path}")
            html = html_path.read_text(encoding="utf-8")
            for bad_tok in ("MarimoExceptionRaisedError", "MarimoSyntaxError", "Traceback (most recent call last)"):
                self.assertNotIn(bad_tok, html, f"Found {bad_tok} in {html_path}")


@unittest.skipUnless(HAS_RDKIT_AND_NUMPY, "RDKit and NumPy required for interaction and descriptor unit tests")
class RDKitInteractionAndDescriptorUnitTests(unittest.TestCase):
    """Unit tests for geometric interaction detectors and RDKit descriptors."""

    def test_tanimoto_zero_vector_policy(self) -> None:
        """Verify zero-vector Tanimoto policy returns 0.0."""
        self.assertEqual(compute_bitset_tanimoto(set(), set()), 0.0)
        self.assertEqual(compute_bitset_tanimoto({("A:TYR104", "hbond")}, set()), 0.0)
        self.assertEqual(compute_bitset_tanimoto({("A:TYR104", "hbond")}, {("A:TYR104", "hbond")}), 1.0)
        self.assertEqual(
            compute_bitset_tanimoto({("A:TYR104", "hbond"), ("A:ARG79", "ionic")}, {("A:TYR104", "hbond")}),
            0.5,
        )

    def test_crystal_knt_variants_preserve_coordinates(self) -> None:
        """Verify neutral and deprotonated crystal KNT variants preserve exact heavy-atom coordinates."""
        knt_path = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
        orig = Chem.RemoveHs(Chem.MolFromMolFile(str(knt_path), removeHs=False, sanitize=True))
        orig_xyz = np.asarray(orig.GetConformer(0).GetPositions(), dtype=float)
        variants = build_crystal_knt_variants(knt_path)
        self.assertEqual(Chem.GetFormalCharge(variants["KNT_neutral_crystal"]), 0)
        self.assertEqual(Chem.GetFormalCharge(variants["KNT_physiological_deprot"]), -1)
        for name, vmol in variants.items():
            v_heavy = Chem.RemoveHs(Chem.Mol(vmol))
            self.assertEqual(v_heavy.GetNumAtoms(), 36)
            drift = float(np.max(np.abs(np.asarray(v_heavy.GetConformer(0).GetPositions()) - orig_xyz)))
            self.assertLessEqual(drift, 1e-6, msg=f"Coordinate drift for {name}")

    def test_geometric_interaction_detectors_on_crystal_and_synthetic_pose(self) -> None:
        """Verify crystal KNT anchor detection, docked PRA pose QC, and synthetic halogen-bond geometry."""
        rec_feats = extract_receptor_features(
            ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
        )
        knt_vars = build_crystal_knt_variants(ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf")
        knt_res = detect_interactions(rec_feats, knt_vars["KNT_physiological_deprot"])
        self.assertIn(("A:TYR104", "hbond"), knt_res["bits"])
        self.assertIn(("A:ARG79", "ionic"), knt_res["bits"])
        self.assertIn(("B:ARG253", "cation_pi"), knt_res["bits"])
        self.assertIn(("B:HIS256", "pi_stacking"), knt_res["bits"])

        ref_start = Chem.MolFromMolFile(
            str(ROOT / "inputs" / "prepared" / "ligands" / "library_87" / "PRA_deprot.sdf"),
            removeHs=False,
        )
        poses = [
            m
            for m in Chem.SDMolSupplier(
                str(ROOT / "outputs" / "docking" / "screening_87_vina_dry" / "PRA_deprot" / "seed-101" / "poses.sdf"),
                removeHs=False,
            )
            if m is not None
        ]
        qc = audit_pose_chemistry_and_internal_geometry(
            poses[0],
            ref_start,
            rec_feats["heavy_coords"],
            (40.092, 28.287, 57.099),
            (30.0, 30.0, 30.0),
        )
        self.assertTrue(qc["pose_qc_pass"])

        synth_rec = {
            "donors": [],
            "acceptors": [
                {
                    "res_label": "A:TYR104",
                    "resname": "TYR",
                    "atom_name": "OH",
                    "xyz": np.array([3.2, 0.0, 0.0]),
                    "element": "O",
                }
            ],
            "acceptor_coords": np.array([[3.2, 0.0, 0.0]]),
            "cations": [],
            "anions": [],
            "aromatic_rings": [],
            "hydrophobe_coords": np.zeros((0, 3)),
            "hydrophobe_labels": [],
        }
        hal_mol = Chem.AddHs(Chem.MolFromSmiles("CCl"))
        conf = Chem.Conformer(hal_mol.GetNumAtoms())
        conf.SetAtomPosition(0, Point3D(-1.77, 0.0, 0.0))
        conf.SetAtomPosition(1, Point3D(0.0, 0.0, 0.0))
        for i in range(2, hal_mol.GetNumAtoms()):
            conf.SetAtomPosition(i, Point3D(-2.2, 0.5 * (i - 2), 0.5))
        hal_mol.AddConformer(conf, assignId=True)
        h_res = detect_interactions(synth_rec, hal_mol)
        self.assertIn(("A:TYR104", "halogen_bond"), h_res["bits"])

        synth_rec_bent = dict(synth_rec)
        synth_rec_bent["acceptors"] = [
            {
                "res_label": "A:TYR104",
                "resname": "TYR",
                "atom_name": "OH",
                "xyz": np.array([0.0, 3.2, 0.0]),
                "element": "O",
            }
        ]
        synth_rec_bent["acceptor_coords"] = np.array([[0.0, 3.2, 0.0]])
        self.assertNotIn(("A:TYR104", "halogen_bond"), detect_interactions(synth_rec_bent, hal_mol)["bits"])

    def test_rdkit_descriptors_and_alerts_unit(self) -> None:
        """Verify PAINS/Brenk catalog sizes and RDKit descriptor calculation on PRA and DPR."""
        self.assertEqual(get_catalog_sizes(), {"pains_entries": 480, "brenk_entries": 105})
        self.assertEqual(DESCRIPTOR_METHOD_METADATA["admet_ml_status"], "not_run_locally_pending_optional_tool_approval")
        pra_smiles = "O=C(Nc1cccc2c(=O)cc(-c3nn[nH]n3)oc12)c1ccc(OCCCCc2ccccc2)cc1"
        pra_mol = Chem.MolFromSmiles(pra_smiles)
        pra_desc = compute_compound_descriptors(pra_smiles, reference_pra_mol=pra_mol)
        self.assertTrue(pra_desc["lipinski_pass"])
        self.assertEqual(pra_desc["morgan_tanimoto_to_pra"], 1.0)
        self.assertGreaterEqual(pra_desc["sa_score"], 1.0)
        self.assertLessEqual(pra_desc["sa_score"], 10.0)

        dpr_desc = compute_compound_descriptors(
            "Cc1cc(N(CCO)CCO)ccc1N=Nc1ccc([N+](=O)[O-])cc1",
            reference_pra_mol=pra_mol,
        )
        self.assertGreaterEqual(dpr_desc["pains_alert_count"], 1)
        self.assertFalse(dpr_desc["medchem_clean_no_pains_brenk"])

    def test_water_hbond_detection_invariant_to_rigid_h_rotation(self) -> None:
        """Verify `HOH` water H-bond detection is invariant to rigid 3D rotation of water hydrogens."""

        def _rot_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
            u = axis / float(np.linalg.norm(axis))
            ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
            c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
            k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=float)
            return np.eye(3, dtype=float) * c + (1.0 - c) * np.outer(u, u) + s * k

        waters_pdb = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_waters.pdb"
        dba_pose = Chem.SDMolSupplier(
            str(ROOT / "outputs" / "docking" / "screening_28_vina_waters" / "DBA_deprot" / "seed-101" / "poses.sdf"),
            removeHs=False,
        )[0]
        pra_pose = Chem.SDMolSupplier(
            str(ROOT / "outputs" / "docking" / "screening_28_vina_waters" / "PRA_deprot" / "seed-101" / "poses.sdf"),
            removeHs=False,
        )[0]
        self.assertIsNotNone(dba_pose)
        self.assertIsNotNone(pra_pose)

        base_feats = extract_receptor_features(waters_pdb)
        base_dba = detect_interactions(base_feats, dba_pose)
        base_pra = detect_interactions(base_feats, pra_pose)
        self.assertIn(("W:HOH2111", "hbond"), base_dba["bits"])
        self.assertIn(("W:HOH2106", "hbond"), base_pra["bits"])
        self.assertIn(("W:HOH2111", "hbond"), base_pra["bits"])

        pdb_lines = waters_pdb.read_text(encoding="utf-8").splitlines()
        water_o_xyz: dict[str, np.ndarray] = {}
        for line in pdb_lines:
            if line.startswith(("ATOM  ", "HETATM")) and line[17:20].strip() == "HOH":
                aname = line[12:16].strip()
                res_id = f"{line[21].strip()}:{line[22:26].strip()}"
                if aname == "O":
                    water_o_xyz[res_id] = np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                        dtype=float,
                    )

        rotations = [
            (np.array([1.0, 0.0, 0.0]), np.pi / 2.0),
            (np.array([0.0, 1.0, 0.0]), np.pi),
            (np.array([1.0, 1.0, 1.0]), 2.15),
            (np.array([-0.5, 0.8, -0.3]), 4.25),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_pdb = Path(tmp) / "rotated_waters.pdb"
            for axis, theta in rotations:
                rmat = _rot_matrix(axis, theta)
                rot_lines: list[str] = []
                for line in pdb_lines:
                    if line.startswith(("ATOM  ", "HETATM")) and line[17:20].strip() == "HOH":
                        aname = line[12:16].strip()
                        res_id = f"{line[21].strip()}:{line[22:26].strip()}"
                        if aname != "O" and res_id in water_o_xyz:
                            o_pt = water_o_xyz[res_id]
                            h_pt = np.array(
                                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                                dtype=float,
                            )
                            new_h = o_pt + rmat @ (h_pt - o_pt)
                            line = f"{line[:30]}{new_h[0]:8.3f}{new_h[1]:8.3f}{new_h[2]:8.3f}{line[54:]}"
                    rot_lines.append(line)
                tmp_pdb.write_text("\n".join(rot_lines) + "\n", encoding="utf-8")
                rot_feats = extract_receptor_features(tmp_pdb)
                rot_dba = detect_interactions(rot_feats, dba_pose)
                rot_pra = detect_interactions(rot_feats, pra_pose)
                self.assertEqual(rot_dba["bits"], base_dba["bits"])
                self.assertEqual(rot_pra["bits"], base_pra["bits"])

        # Verify distance (>3.5 A) and lone-pair hemisphere (<90 deg) geometric cutoffs still reject invalid geometry
        water_only_rec = {
            "donors": [
                {
                    "res_label": "W:HOH2111",
                    "resname": "HOH",
                    "atom_name": "O",
                    "heavy_xyz": np.array([0.0, 0.0, 0.0]),
                    "h_xyz": None,
                    "c_parent_xyz": None,
                    "is_rotatable_sp3": False,
                    "is_water_donor": True,
                }
            ],
            "acceptors": [],
            "acceptor_coords": np.zeros((0, 3)),
            "cations": [],
            "anions": [],
            "aromatic_rings": [],
            "hydrophobe_coords": np.zeros((0, 3)),
            "hydrophobe_labels": [],
        }
        ketone = Chem.AddHs(Chem.MolFromSmiles("C=O"))
        conf_far = Chem.Conformer(ketone.GetNumAtoms())
        conf_far.SetAtomPosition(0, Point3D(5.0, 0.0, 0.0))
        conf_far.SetAtomPosition(1, Point3D(3.8, 0.0, 0.0))
        for hi in range(2, ketone.GetNumAtoms()):
            conf_far.SetAtomPosition(hi, Point3D(5.6, 0.8 * (hi - 2.5), 0.0))
        ketone.AddConformer(conf_far, assignId=True)
        self.assertNotIn(("W:HOH2111", "hbond"), detect_interactions(water_only_rec, ketone)["bits"])

        ketone_back = Chem.AddHs(Chem.MolFromSmiles("C=O"))
        conf_back = Chem.Conformer(ketone_back.GetNumAtoms())
        # Place C between water O=(0,0,0) and carbonyl O=(3.0,0,0) so C-O...O_w angle = 0 deg < 90 deg
        conf_back.SetAtomPosition(0, Point3D(1.8, 0.0, 0.0))
        conf_back.SetAtomPosition(1, Point3D(3.0, 0.0, 0.0))
        for hi in range(2, ketone_back.GetNumAtoms()):
            conf_back.SetAtomPosition(hi, Point3D(1.2, 0.8 * (hi - 2.5), 0.0))
        ketone_back.AddConformer(conf_back, assignId=True)
        self.assertNotIn(("W:HOH2111", "hbond"), detect_interactions(water_only_rec, ketone_back)["bits"])

    def test_2d_interaction_diagram_300dpi_padding_and_non_overlap(self) -> None:
        """Verify 300-DPI 2D interaction diagrams maintain >=6 px text padding and >=8 px box separation."""
        anchors = json.loads((ROOT / "outputs" / "figures" / "pymol_main_anchors.json").read_text(encoding="utf-8"))
        dry_feat = extract_receptor_features(
            ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_dry.pdb"
        )
        wat_feat = extract_receptor_features(
            ROOT / "inputs" / "prepared" / "receptor_6rz4" / "receptor_6rz4_waters.pdb"
        )

        polar_dense_cases = (
            ("PRA", "f4_a_bind_PRA", 5),
            ("GLC", "f4_b_bind_GLC", 5),
            ("LRG", "f4_d_bind_LRG", 4),
            ("STI", "fS8_c_bind_STI", 6),
        )

        for code, panel_key, max_hydro in polar_dense_cases:
            pmeta = anchors[panel_key]["pose_meta"]
            sdf_path = ROOT / pmeta["sdf_rel"]
            feat = wat_feat if pmeta["uses_waters"] else dry_feat
            mol_3d = next(m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None)

            fig, ax = plt.subplots(figsize=(3.6, 2.7), dpi=300)
            fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
            try:
                events = draw_2d_interaction_diagram(ax, feat, mol_3d, max_hydrophobic=max_hydro)
                self.assertGreater(len(events), 0, f"{code}: expected plotted 2D interaction events")

                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                ax_ext = ax.get_window_extent(renderer)
                pt_to_px = float(fig.dpi) / 72.0

                outer_boxes: list[tuple[float, float, float, float, str]] = []
                for txt in ax.texts:
                    patch = txt.get_bbox_patch()
                    self.assertIsNotNone(patch, f"{code}: text {txt.get_text()!r} missing bbox patch")
                    txt_ext = txt.get_window_extent(renderer)
                    box_ext = patch.get_window_extent(renderer)

                    for side_name, pad_px in (
                        ("left", float(txt_ext.x0 - box_ext.x0)),
                        ("right", float(box_ext.x1 - txt_ext.x1)),
                        ("bottom", float(txt_ext.y0 - box_ext.y0)),
                        ("top", float(box_ext.y1 - txt_ext.y1)),
                    ):
                        self.assertGreaterEqual(
                            pad_px,
                            6.0,
                            f"{code} ({txt.get_text()!r}) {side_name} internal padding {pad_px:.2f} px < 6.0 px",
                        )

                    half_lw_px = 0.5 * float(patch.get_linewidth()) * pt_to_px
                    ox0 = float(box_ext.x0) - half_lw_px
                    oy0 = float(box_ext.y0) - half_lw_px
                    ox1 = float(box_ext.x1) + half_lw_px
                    oy1 = float(box_ext.y1) + half_lw_px
                    outer_boxes.append((ox0, oy0, ox1, oy1, txt.get_text()))

                    self.assertGreater(ox0, float(ax_ext.x0), f"{code} ({txt.get_text()!r}) clipped on left frame")
                    self.assertLess(ox1, float(ax_ext.x1), f"{code} ({txt.get_text()!r}) clipped on right frame")
                    self.assertGreater(oy0, float(ax_ext.y0), f"{code} ({txt.get_text()!r}) clipped on bottom frame")
                    self.assertLess(oy1, float(ax_ext.y1), f"{code} ({txt.get_text()!r}) clipped on top frame")

                self.assertGreaterEqual(len(outer_boxes), 6, f"{code}: unexpectedly few rendered boxes")
                for i in range(len(outer_boxes)):
                    for j in range(i + 1, len(outer_boxes)):
                        b1 = outer_boxes[i]
                        b2 = outer_boxes[j]
                        gap_x = max(0.0, b1[0] - b2[2], b2[0] - b1[2])
                        gap_y = max(0.0, b1[1] - b2[3], b2[1] - b1[3])
                        edge_gap_px = float((gap_x**2 + gap_y**2) ** 0.5)
                        self.assertGreaterEqual(
                            edge_gap_px,
                            8.0,
                            f"{code}: boxes {b1[4]!r} and {b2[4]!r} too close or overlapping (gap={edge_gap_px:.2f} px)",
                        )
            finally:
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
