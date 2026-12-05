"""Tests for pure-Python structural QC checks and collision-regression catches."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.structure_qc import (
    STANDARD_AA_HEAVY_BONDS,
    audit_reduce_hydrogen_counts,
    check_heavy_atom_contacts,
    parse_molprobity_artifact_checks,
    parse_pdb_atoms,
    parse_sdf_heavy_atoms,
)


def _load_added_keys() -> set[tuple[str, str, str]]:
    """Load the set of rebuilt heavy-atom keys from the receptor repair record."""
    prep = json.loads(
        (ROOT / "records/validation/receptor_6rz4_repair_draft.json").read_text(encoding="utf-8")
    )
    return {
        (row["working_chain"], row["residue"].split(":")[1], atom_name)
        for row in prep["repair_proposal"]["missing_heavy_atoms"]
        for atom_name in row["atoms"]
    }


class StructureQCTests(unittest.TestCase):
    """Verify monomer bond tables, collision regressions, and protonated receptor QC."""

    def test_standard_aa_heavy_bonds_match_phenix_monomer_library(self) -> None:
        """Verify pure-Python heavy-atom bond tables match Phenix monomer definitions."""
        try:
            from mmtbx.monomer_library import server
        except ImportError:
            self.skipTest("Phenix monomer library not importable in this Python environment.")

        mon = server.server()
        for resname, expected_pairs in STANDARD_AA_HEAVY_BONDS.items():
            comp = mon.get_comp_comp_id_direct(comp_id=resname)
            self.assertIsNotNone(comp)
            lib_pairs = {
                tuple(sorted((b.atom_id_1, b.atom_id_2)))
                for b in comp.bond_list
                if not b.atom_id_1.startswith("H") and not b.atom_id_2.startswith("H")
            }
            actual_pairs = {tuple(sorted(pair)) for pair in expected_pairs} - {("C", "OXT")}
            self.assertEqual(actual_pairs, lib_pairs, f"Bond mismatch for {resname}")

    def test_retracted_candidate_triggers_all_regression_checks(self) -> None:
        """Verify retracted v1 heavy-atom draft triggers collision and MolProbity checks."""
        retracted = ROOT / "inputs/prepared/receptor_6rz4/archive/refined_heavy_atoms_v1.pdb"
        qc_dir = ROOT / "outputs/molprobity_qc/rotamer-rebuild-coupled-001"
        prescreen_h = ROOT / "outputs/receptor_prep/rotamer-rebuild-coupled-001/prescreen-hydrogens.pdb"
        knt_sdf = ROOT / "inputs/reference/6rz4/knt_crystal.sdf"
        if not retracted.is_file():
            self.skipTest("Archived v1 heavy-atom draft is git-ignored on fresh clones.")

        added = _load_added_keys()
        heavy_atoms = parse_pdb_atoms(retracted, include_hydrogens=False)
        knt_atoms = parse_sdf_heavy_atoms(knt_sdf)
        contacts = check_heavy_atom_contacts(heavy_atoms, added, reference_atoms=knt_atoms)

        colliding_residues = {
            tuple(row["atom_1"][:2]) for row in contacts["collisions"]
        } | {
            tuple(row["atom_2"][:2]) for row in contacts["collisions"] if row["source"] == "protein"
        }
        self.assertIn(("B", "265"), colliding_residues)
        self.assertIn(("A", "59"), colliding_residues)
        self.assertIn(("A", "183"), colliding_residues)
        self.assertLess(contacts["global_min_target_distance_angstrom"], 1.15)

        mp_checks = parse_molprobity_artifact_checks(
            (qc_dir / "molprobity.out").read_text(encoding="utf-8"),
            (qc_dir / "molprobity.log").read_text(encoding="utf-8"),
        )
        self.assertEqual(mp_checks["misc_bond_count"], 2)
        self.assertEqual(mp_checks["additional_bonds_simple"], 2)
        self.assertEqual(mp_checks["custom_bonds_simple"], 2)
        self.assertAlmostEqual(mp_checks["min_nonbonded_distance_angstrom"], 1.535, places=3)

        h_atoms = parse_pdb_atoms(prescreen_h, include_hydrogens=True)
        h_audit = audit_reduce_hydrogen_counts(h_atoms)
        anomalous_res = {(a["chain"], a["residue"]): a["observed_h_count"] for a in h_audit["anomalies"]}
        self.assertEqual(anomalous_res.get(("A", "183")), 11)
        self.assertEqual(anomalous_res.get(("B", "265")), 10)

    def test_v2_candidate_passes_all_hardened_checks(self) -> None:
        """Verify hardened collision-free heavy-atom rebuild passes all steric and bond checks."""
        v2_pdb = ROOT / "inputs/prepared/receptor_6rz4/archive/refined_heavy_atoms_v2.pdb"
        qc_dir = ROOT / "outputs/molprobity_qc/rotamer-rebuild-collision-fix-001"
        knt_sdf = ROOT / "inputs/reference/6rz4/knt_crystal.sdf"
        if not v2_pdb.is_file() or not (qc_dir / "hydrogen_audit.json").is_file():
            self.skipTest("v2 artifact or QC directory not yet generated.")

        added = _load_added_keys()
        heavy_atoms = parse_pdb_atoms(v2_pdb, include_hydrogens=False)
        knt_atoms = parse_sdf_heavy_atoms(knt_sdf)
        contacts = check_heavy_atom_contacts(heavy_atoms, added, reference_atoms=knt_atoms)
        self.assertEqual(contacts["collision_count"], 0)
        self.assertGreaterEqual(contacts["global_min_target_distance_angstrom"], 2.5)

        mp_checks = parse_molprobity_artifact_checks(
            (qc_dir / "molprobity.out").read_text(encoding="utf-8"),
            (qc_dir / "molprobity.log").read_text(encoding="utf-8"),
        )
        self.assertEqual(mp_checks["misc_bond_count"], 0)
        self.assertEqual(mp_checks["additional_bonds_simple"], 0)
        self.assertEqual(mp_checks["custom_bonds_simple"], 0)
        self.assertGreaterEqual(mp_checks["min_nonbonded_distance_angstrom"], 2.2)

        h_audit = json.loads((qc_dir / "hydrogen_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(h_audit["anomaly_count"], 0)

    def test_protonated_dry_and_waters_models_pass_post_prep_qc(self) -> None:
        """Verify accepted protonated dry and hydrated 6RZ4 PDB models and protonation assignments."""
        import numpy as np

        qc_record = ROOT / "records/validation/receptor_6rz4_protonated_qc.json"
        dry_pdb = ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_dry.pdb"
        waters_pdb = ROOT / "inputs/prepared/receptor_6rz4/receptor_6rz4_waters.pdb"
        v2_pdb = ROOT / "inputs/prepared/receptor_6rz4/archive/refined_heavy_atoms_v2.pdb"
        if not qc_record.is_file() or not dry_pdb.is_file() or not waters_pdb.is_file():
            self.skipTest("Protonated receptor artifacts not yet generated.")

        qc = json.loads(qc_record.read_text(encoding="utf-8"))
        self.assertEqual(qc["status"], "accepted_all_atom_protonated_receptors_pending_pdbqt_and_redocking")
        for key, path in [("dry", dry_pdb), ("waters", waters_pdb)]:
            expected_sha = qc["models"][key]["prepared_artifact_sha256"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_sha)
            self.assertTrue(all(qc["models"][key]["checks"].values()))

        dry_all = parse_pdb_atoms(dry_pdb, include_hydrogens=True)
        dry_heavy = {a["key"]: a["xyz"] for a in dry_all if not a["is_hydrogen"]}
        gln130_moving = {("A", "130", n) for n in ("CG", "CD", "OE1", "NE2")}
        oxt_keys = {("A", "222", "OXT"), ("B", "300", "OXT")}
        if v2_pdb.is_file():
            v2_heavy = {a["key"]: a["xyz"] for a in parse_pdb_atoms(v2_pdb, include_hydrogens=False)}
            self.assertEqual(set(dry_heavy) - oxt_keys, set(v2_heavy))
            for k, xyz in v2_heavy.items():
                if k not in gln130_moving:
                    self.assertLessEqual(float(np.linalg.norm(dry_heavy[k] - xyz)), 1e-3, f"Moved atom {k}")

        by_res: dict[tuple[str, str], set[str]] = {}
        for a in dry_all:
            by_res.setdefault((a["chain"], a["res_id"]), set()).add(a["name"])
        for cys_key in [("A", "14"), ("A", "96"), ("A", "173"), ("B", "267")]:
            self.assertNotIn("HG", by_res[cys_key])
        self.assertIn("HD2", by_res[("A", "69")])
        self.assertNotIn("HD2", by_res[("B", "291")])
        self.assertIn("OXT", by_res[("A", "222")])
        self.assertIn("OXT", by_res[("B", "300")])
        for ch, ri, h_atom, absent_h in [
            ("A", "15", "HD1", "HE2"),
            ("A", "185", "HD1", "HE2"),
            ("A", "190", "HE2", "HD1"),
            ("B", "256", "HE2", "HD1"),
        ]:
            self.assertIn(h_atom, by_res[(ch, ri)])
            self.assertNotIn(absent_h, by_res[(ch, ri)])

        waters_all = parse_pdb_atoms(waters_pdb, include_hydrogens=True)
        self.assertEqual(len(dry_all), 4705)
        self.assertEqual(len(waters_all), 4711)
        water_res = {(a["chain"], a["res_id"], a["resname"]) for a in waters_all if a["resname"] == "HOH"}
        self.assertEqual(water_res, {("W", "2106", "HOH"), ("W", "2111", "HOH")})

        for qc_name in ["protonated-dry-002", "protonated-waters-002"]:
            mp_out = (ROOT / "outputs/molprobity_qc" / qc_name / "molprobity.out").read_text(encoding="utf-8")
            mp_log = (ROOT / "outputs/molprobity_qc" / qc_name / "molprobity.log").read_text(encoding="utf-8")
            mp_checks = parse_molprobity_artifact_checks(mp_out, mp_log)
            self.assertEqual(mp_checks["misc_bond_count"], 0)
            self.assertEqual(mp_checks["additional_bonds_simple"], 0)
            self.assertIn("No backwards Asn/Gln/His sidechains found.", mp_out)


if __name__ == "__main__":
    unittest.main()
