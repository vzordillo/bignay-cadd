"""Tests for full 111-state ligand preparation, 555-job Vina screening, and marimo notebooks."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import unittest

try:
    from rdkit import Chem

    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

ROOT = Path(__file__).resolve().parents[1]


class VirtualScreeningAndNotebooksTests(unittest.TestCase):
    """Verify 111 prepared ligand microstates, 555 Vina screening jobs, and core notebooks."""

    def test_molecular_states_and_prep_111_integrity(self) -> None:
        """Verify 111-state SDF/PDBQT preparation outputs and SHA-256 digests."""
        states_csv = ROOT / "records/screening/ligand_states_111.csv"
        prep_json = ROOT / "records/screening/ligand_states_111_prep.json"
        if not states_csv.is_file() or not prep_json.is_file():
            self.skipTest("Full 111-state preparation outputs not yet generated.")

        with states_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 111)
        hist_parents = {r["parent_code"] for r in rows if r["in_historical_branch"].strip().lower() == "true"}
        ref_parents = {r["parent_code"] for r in rows if r["in_refined_ph7_4_branch"].strip().lower() == "true"}
        self.assertEqual(len(hist_parents), 87)
        self.assertEqual(len(ref_parents), 87)

        prep = json.loads(prep_json.read_text(encoding="utf-8"))
        self.assertEqual(prep["total_states"], 111)
        self.assertEqual(prep["fallback_uff_count"], 0)
        self.assertLessEqual(prep["max_roundtrip_heavy_drift_angstrom"], 0.002)

        by_state = {r["state_id"]: r for r in rows}
        pilot_prep = json.loads((ROOT / "records/validation/pilot_ligands_prep.json").read_text(encoding="utf-8"))
        for ps in pilot_prep["states"]:
            sid = ps["state_id"]
            self.assertEqual(by_state[sid]["smiles"], ps["input_validation"]["canonical_isomeric_smiles"])

        for row in rows:
            sdf_p = ROOT / row["sdf"]
            qt_p = ROOT / row["pdbqt"]
            self.assertEqual(hashlib.sha256(sdf_p.read_bytes()).hexdigest(), row["sdf_sha256"])
            self.assertEqual(hashlib.sha256(qt_p.read_bytes()).hexdigest(), row["pdbqt_sha256"])

    def test_marimo_notebooks_compile_and_gate_execution(self) -> None:
        """Verify marimo notebooks 01-05 compile and gate heavy execution behind run buttons."""
        expected = [
            "01_compound_library.py",
            "02_receptor_preparation.py",
            "03_ligand_preparation.py",
            "04_docking_validation.py",
            "05_virtual_screening.py",
        ]
        for name in expected:
            nb_path = ROOT / "notebooks" / name
            self.assertTrue(nb_path.is_file(), f"Missing marimo notebook: {nb_path}")
            src = nb_path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(nb_path))
            self.assertIn("mo.ui.run_button", src)
            self.assertIn("mo.stop(", src)

    def test_screening_summary_555_jobs_and_pra_control(self) -> None:
        """Verify all 555 Vina dry screening jobs completed with zero failures."""
        sum_json = ROOT / "records/screening/screening_87_vina_dry.json"
        sum_csv = ROOT / "records/screening/screening_87_vina_dry.csv"
        if not sum_json.is_file() or not sum_csv.is_file():
            self.skipTest("Full 555-job virtual screening summary not yet generated.")

        data = json.loads(sum_json.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "completed_all_555_jobs_zero_failures")
        exec_sum = data["execution_summary"]
        self.assertEqual(exec_sum["total_states"], 111)
        self.assertEqual(exec_sum["total_jobs"], 555)
        self.assertEqual(exec_sum["completed_jobs"], 555)
        self.assertEqual(exec_sum["failed_jobs"], 0)
        self.assertLessEqual(exec_sum["pra_deprot_crystal_median_top1_rmsd_angstrom"], 2.0)
        self.assertEqual(
            hashlib.sha256(sum_csv.read_bytes()).hexdigest(),
            data["summary_csv_sha256"],
        )
        with sum_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 111)
        for row in rows:
            self.assertEqual(int(row["successful_seeds"]), 5)

    def test_lrg_refined_state_has_zero_unassigned_chiral_centers(self) -> None:
        """Verify stereodefined `LRG_neutral` (`CID 11972395`) has 0 unassigned stereocenters on disk."""
        states_csv = ROOT / "records/screening/ligand_states_111.csv"
        master_csv = ROOT / "records/bignay_87_results.csv"
        master_json = json.loads((ROOT / "records/bignay_87_results.json").read_text(encoding="utf-8"))
        with states_csv.open("r", encoding="utf-8", newline="") as handle:
            by_state = {r["state_id"]: r for r in csv.DictReader(handle)}

        lrg = by_state["LRG_neutral"]
        self.assertEqual(lrg["in_refined_ph7_4_branch"].strip().lower(), "true")
        self.assertEqual(int(lrg["pubchem_cid"]), 11972395)
        self.assertEqual(int(lrg["unassigned_tetrahedral_centers"]), 0)
        self.assertEqual(int(lrg["unassigned_double_bonds"]), 0)
        self.assertEqual(
            master_json["curation_summary"]["curated_stereoisomer_upgrades"]["LRG"]["modeled_inchikey"],
            "KNFOHFRALRKTOJ-SAOYRWCPSA-N",
        )

        with master_csv.open("r", encoding="utf-8", newline="") as handle:
            master_by_code = {r["code"]: r for r in csv.DictReader(handle)}
        self.assertEqual(int(master_by_code["LRG"]["modeled_pubchem_cid"]), 11972395)
        self.assertEqual(master_by_code["LRG"]["posebusters_all3_pass"].lower(), "true")
        self.assertEqual(int(master_by_code["LRG"]["posebusters_pass_count"]), 3)

        if HAS_RDKIT:
            smi_mol = Chem.MolFromSmiles(lrg["smiles"])
            self.assertIsNotNone(smi_mol)
            self.assertEqual(Chem.MolToInchiKey(smi_mol), "KNFOHFRALRKTOJ-SAOYRWCPSA-N")
            sdf_mol = Chem.SDMolSupplier(str(ROOT / lrg["sdf"]), removeHs=False)[0]
            self.assertIsNotNone(sdf_mol)
            centers = Chem.FindMolChiralCenters(sdf_mol, includeUnassigned=True)
            self.assertEqual(len(centers), 8)
            unassigned = [idx for idx, label in centers if label == "?"]
            self.assertEqual(unassigned, [], f"Unassigned chiral centers in LRG_neutral.sdf: {centers}")
            self.assertEqual(Chem.MolToInchiKey(Chem.RemoveHs(sdf_mol)), "KNFOHFRALRKTOJ-SAOYRWCPSA-N")


if __name__ == "__main__":
    unittest.main()
