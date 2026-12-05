"""Unit and artifact-integrity tests for receptor PDBQT export, ligand prep, and Vina redocking."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    from rdkit import Chem

    from bignay_cadd.docking import (
        DockingConfig,
        parse_vina_pdbqt_scores,
        render_vina_config,
        run_vina_job,
    )
    from bignay_cadd.ligand import validate_input_mol
    from bignay_cadd.validation import _element_connectivity_mol, compute_receptor_frame_rmsd

    HAS_RDKIT_ENV = True
except ImportError:
    HAS_RDKIT_ENV = False


@unittest.skipUnless(HAS_RDKIT_ENV, "RDKit/Meeko bignay environment required for ligand/docking tests.")
class LigandAndDockingTests(unittest.TestCase):
    """Verify receptor PDBQT fidelity, pilot ligand prep, Vina config/parser, and fixed-frame RMSD."""

    def test_receptor_pdbqt_integrity_matches_record_and_raw_cif(self) -> None:
        """Verify dry and hydrated receptor PDBQT exports preserve experimental coordinates."""
        rec_path = ROOT / "records/validation/receptor_6rz4_pdbqt.json"
        if not rec_path.is_file():
            self.skipTest("Receptor PDBQT record not yet generated.")
        record = json.loads(rec_path.read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "accepted_receptor_pdbqt_exports_ready_for_redocking")
        for key in ("dry", "waters"):
            rep = record["models"][key]
            out_path = ROOT / rep["output_pdbqt"]
            self.assertEqual(hashlib.sha256(out_path.read_bytes()).hexdigest(), rep["output_pdbqt_sha256"])
            self.assertEqual(rep["ignored_monomer_count"], 0)
            self.assertEqual(rep["max_heavy_coord_drift_vs_qc_pdb_angstrom"], 0.0)
            self.assertEqual(rep["max_exp_coord_drift_vs_6rz4_cif_angstrom"], 0.0)
            self.assertTrue(all(rep["checks"].values()))

    def test_pilot_ligands_validation_and_artifacts(self) -> None:
        """Verify SMILES input validation edge cases and 5-state pilot ligand preparation fidelity."""
        with self.assertRaises(ValueError):
            validate_input_mol(Chem.MolFromSmiles("CC.O"), 0)
        with self.assertRaises(ValueError):
            validate_input_mol(Chem.MolFromSmiles("CC(=O)[O-]"), 0)
        with self.assertRaises(ValueError):
            validate_input_mol(Chem.MolFromSmiles("CC(F)Cl"), 0)
        mol_any = Chem.MolFromSmiles("CC=CC")
        mol_any.GetBondWithIdx(1).SetStereo(Chem.BondStereo.STEREOANY)
        with self.assertRaises(ValueError):
            validate_input_mol(mol_any, 0)

        prep_record_path = ROOT / "records/validation/pilot_ligands_prep.json"
        if not prep_record_path.is_file():
            self.skipTest("Pilot ligand preparation record not yet generated.")
        prep = json.loads(prep_record_path.read_text(encoding="utf-8"))
        self.assertFalse(prep["crystal_coordinates_used_for_prep"])
        self.assertEqual(
            hashlib.sha256((ROOT / prep["reference_crystal_sdf"]).read_bytes()).hexdigest(),
            prep["reference_crystal_sha256_verified"],
        )
        self.assertEqual(len(prep["states"]), 5)
        for state in prep["states"]:
            sdf = ROOT / state["artifacts"]["sdf"]
            pdbqt = ROOT / state["artifacts"]["pdbqt"]
            self.assertEqual(hashlib.sha256(sdf.read_bytes()).hexdigest(), state["artifacts"]["sdf_sha256"])
            self.assertEqual(hashlib.sha256(pdbqt.read_bytes()).hexdigest(), state["artifacts"]["pdbqt_sha256"])
            self.assertTrue(state["roundtrip_verification"]["smiles_preserved"])
            self.assertLessEqual(state["roundtrip_verification"]["max_heavy_atom_drift_angstrom"], 0.002)

    def test_docking_config_validation_and_rendering(self) -> None:
        """Verify Vina configuration rendering and rejection of NaN/non-positive/overwrite parameters."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            exe = tmp_dir / "vina"
            rec = tmp_dir / "rec.pdbqt"
            lig = tmp_dir / "lig.pdbqt"
            out = tmp_dir / "out.pdbqt"
            for p in (exe, rec, lig):
                p.write_text("stub\n", encoding="utf-8")

            valid = DockingConfig(
                executable=exe,
                receptor=rec,
                ligand=lig,
                out=out,
                center_x=40.092,
                center_y=28.287,
                center_z=57.099,
                size_x=30.0,
                size_y=30.0,
                size_z=30.0,
                seed=101,
                exhaustiveness=32,
                num_modes=20,
                energy_range=3.0,
                cpu=4,
            )
            rendered = render_vina_config(valid, cwd=tmp_dir)
            self.assertIn("receptor = rec.pdbqt", rendered)
            self.assertIn("seed = 101", rendered)
            self.assertIn("exhaustiveness = 32", rendered)

            with self.assertRaises(ValueError):
                render_vina_config(DockingConfig(**{**valid.__dict__, "center_x": float("nan")}), cwd=tmp_dir)
            with self.assertRaises(ValueError):
                render_vina_config(DockingConfig(**{**valid.__dict__, "size_x": 0.0}), cwd=tmp_dir)
            out.write_text("existing\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                render_vina_config(valid, cwd=tmp_dir)

    def test_parse_vina_scores_and_mocked_failure(self) -> None:
        """Verify Vina PDBQT REMARK score parsing and subprocess failure metadata capture."""
        good_pdbqt = (
            "MODEL 1\n"
            "REMARK VINA RESULT:   -10.5      0.000      0.000\n"
            "ENDMDL\n"
            "MODEL 2\n"
            "REMARK VINA RESULT:    -9.8      1.234      2.345\n"
            "ENDMDL\n"
        )
        rows = parse_vina_pdbqt_scores(good_pdbqt)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["mode"], 1)
        self.assertAlmostEqual(rows[0]["affinity_kcal_mol"], -10.5)
        self.assertAlmostEqual(rows[1]["rmsd_lb_vs_best_pose_angstrom"], 1.234)

        bad_pdbqt = "MODEL 1\nREMARK VINA RESULT:   nan  0.0  0.0\nENDMDL\n"
        with self.assertRaises(ValueError):
            parse_vina_pdbqt_scores(bad_pdbqt)
        with self.assertRaises(ValueError):
            parse_vina_pdbqt_scores("MODEL 2\nREMARK VINA RESULT: -9.0 0.0 0.0\nENDMDL\n")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            exe = tmp_dir / "vina"
            rec = tmp_dir / "rec.pdbqt"
            lig = tmp_dir / "lig.pdbqt"
            for p in (exe, rec, lig):
                p.write_text("stub\n", encoding="utf-8")
            job_dir = tmp_dir / "job-fail"
            cfg = DockingConfig(
                executable=exe,
                receptor=rec,
                ligand=lig,
                out=job_dir / "poses.pdbqt",
                center_x=0.0,
                center_y=0.0,
                center_z=0.0,
                size_x=20.0,
                size_y=20.0,
                size_z=20.0,
                seed=7,
            )

            class _Proc:
                def __init__(self, rc: int, out: str = "", err: str = "") -> None:
                    self.returncode = rc
                    self.stdout = out
                    self.stderr = err

            def fake_run(cmd: list[str], **kwargs: object) -> _Proc:
                del kwargs
                if "--version" in cmd:
                    return _Proc(0, out="AutoDock Vina v1.2.7\n")
                return _Proc(1, err="mocked failure\n")

            with patch("bignay_cadd.docking.subprocess.run", side_effect=fake_run):
                with self.assertRaises(RuntimeError):
                    run_vina_job(cfg, job_dir, repo_root=tmp_dir, job_name="mock_fail")
            meta = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "failed")
            self.assertEqual(meta["returncode"], 1)

    def test_receptor_frame_symmetry_rmsd_no_alignment_and_cross_protonation(self) -> None:
        """Verify fixed-receptor-frame symmetry-corrected heavy-atom RMSD and cross-protonation mapping."""
        ref_sdf = ROOT / "inputs/reference/6rz4/knt_crystal.sdf"
        ref = Chem.SDMolSupplier(str(ref_sdf), removeHs=True)[0]
        self.assertIsNotNone(ref)

        shifted = Chem.Mol(ref)
        conf = shifted.GetConformer(0)
        for idx in range(shifted.GetNumAtoms()):
            pos = conf.GetAtomPosition(idx)
            conf.SetAtomPosition(idx, (pos.x + 1.0, pos.y, pos.z))
        res_shift = compute_receptor_frame_rmsd(shifted, ref, allow_protonation_mismatch=False)
        self.assertAlmostEqual(res_shift["rmsd_heavy_symmetry_angstrom"], 1.0, places=6)
        self.assertAlmostEqual(res_shift["rmsd_strict_graph_angstrom"], 1.0, places=6)

        ring_matches = ref.GetSubstructMatches(
            Chem.MolFromSmarts("[c;R1]1([CH2])[c;R1][c;R1][c;R1][c;R1][c;R1]1"),
            uniquify=False,
        )
        self.assertEqual(len(ring_matches), 2)
        m = ring_matches[0]
        flipped = Chem.Mol(ref)
        fconf = flipped.GetConformer(0)
        coords = np.asarray(fconf.GetPositions(), dtype=float)
        fconf.SetAtomPosition(m[2], coords[m[6]].tolist())
        fconf.SetAtomPosition(m[6], coords[m[2]].tolist())
        fconf.SetAtomPosition(m[3], coords[m[5]].tolist())
        fconf.SetAtomPosition(m[5], coords[m[3]].tolist())
        naive_rmsd = float(np.sqrt(np.mean(np.sum((coords - np.asarray(fconf.GetPositions())) ** 2, axis=1))))
        self.assertGreater(naive_rmsd, 0.5)
        res_flip = compute_receptor_frame_rmsd(flipped, ref, allow_protonation_mismatch=False)
        self.assertAlmostEqual(res_flip["rmsd_heavy_symmetry_angstrom"], 0.0, places=6)

        pra_deprot = Chem.MolFromSmiles("O=C(Nc1cccc2c(=O)cc(-c3nn[n-]n3)oc12)c1ccc(OCCCCc2ccccc2)cc1")
        pra_3d = Chem.RWMol(pra_deprot)
        t_prb = _element_connectivity_mol(pra_3d)
        t_ref = _element_connectivity_mol(ref)
        match = t_ref.GetSubstructMatch(t_prb)
        self.assertEqual(len(match), 36)
        pconf = Chem.Conformer(36)
        ref_coords = ref.GetConformer(0).GetPositions()
        for pi, ri in enumerate(match):
            pconf.SetAtomPosition(pi, ref_coords[ri])
        pra_3d_mol = pra_3d.GetMol()
        pra_3d_mol.AddConformer(pconf)
        res_deprot = compute_receptor_frame_rmsd(pra_3d_mol, ref, allow_protonation_mismatch=True)
        self.assertEqual(res_deprot["mapping_mode"], "protonation_normalized_topology")
        self.assertEqual(res_deprot["topology_match_count"], 8)
        self.assertIsNone(res_deprot["rmsd_strict_graph_angstrom"])
        self.assertAlmostEqual(res_deprot["rmsd_heavy_symmetry_angstrom"], 0.0, places=6)

        with self.assertRaises(ValueError):
            compute_receptor_frame_rmsd(pra_3d_mol, ref, allow_protonation_mismatch=False)

    def test_redocking_validation_record_integrity(self) -> None:
        """Verify 3-arm x 5-seed AutoDock Vina redocking records and output pose files."""
        rec_path = ROOT / "records/validation/redocking_6rz4_vina.json"
        if not rec_path.is_file():
            self.skipTest("Full multi-seed redocking validation not yet run.")
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        self.assertEqual(rec["run_type"], "multi_seed_redocking_validation")
        self.assertTrue(rec["historical_box_verification"]["all_reference_heavy_atoms_inside"])
        self.assertEqual(set(rec["conditions"]), {"dry_pra_deprot", "dry_pra_neutral", "waters_pra_deprot"})
        out_root = ROOT / rec["output_dir"]
        for cid, cond in rec["conditions"].items():
            self.assertEqual(cond["seed_count"], 5)
            for srow in cond["seeds"]:
                job_dir = out_root / cid / f"seed-{srow['seed']}"
                meta = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["status"], "completed")
                self.assertLessEqual(meta["outputs"]["max_sdf_heavy_coord_drift_vs_pdbqt_angstrom"], 0.002)
                self.assertTrue((job_dir / "poses.pdbqt").is_file())
                self.assertTrue((job_dir / "poses.sdf").is_file())


if __name__ == "__main__":
    unittest.main()
