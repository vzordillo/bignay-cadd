"""Verification tests for human CysLT1R enrichment, hydrated sensitivity, PoseBusters/ProLIF QC, and ADMET-AI."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

KNT_EXPECTED_SHA256 = "73ce4a507d9bfa1251bae653c46a317aa3bb1fdcc2692f0bcdcb7a90bcf694cc"
FORBIDDEN_TARGET_TOKENS = ("CysLT2R", "Q9NS75", "CHEMBL4330")

try:
    import numpy as np
    from scipy import stats  # noqa: F401

    from bignay_cadd.enrichment import (
        compute_bedroc,
        compute_enrichment_factor,
        compute_pr_auc,
        compute_roc_auc,
        compute_roc_curve_points,
        evaluate_enrichment_suite,
    )

    HAS_NUMPY_SCIPY = True
except ImportError:
    HAS_NUMPY_SCIPY = False

try:
    from rdkit import Chem  # noqa: F401
    from rdkit.ML.Scoring import Scoring as RDKitScoring

    HAS_RDKIT_SCORING = HAS_NUMPY_SCIPY
except ImportError:
    HAS_RDKIT_SCORING = False

try:
    import meeko

    HAS_BIGNAY_STACK = HAS_RDKIT_SCORING
except ImportError:
    HAS_BIGNAY_STACK = False


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ValidationExtensionRecordsTests(unittest.TestCase):
    """Verify enrichment, hydrated sensitivity, third-party QC, ADMET-AI, and provenance records."""

    def test_archived_v1_enrichment_prep_and_benchmark_integrity(self) -> None:
        """Verify archived initial enrichment records retain SHA-256 and target integrity."""
        prep_json = ROOT / "records" / "archive" / "enrichment_benchmark_prep.json"
        pubchem_manifest = ROOT / "records" / "archive" / "pubchem-benchmark-manifest.json"
        prep_csv = ROOT / "records" / "archive" / "enrichment_benchmark_library.csv"
        bench_json = ROOT / "records" / "archive" / "enrichment-6rz4-benchmark.json"
        bench_csv = ROOT / "records" / "archive" / "enrichment-6rz4-benchmark.csv"

        if not all(p.is_file() for p in (prep_json, pubchem_manifest, prep_csv, bench_json, bench_csv)):
            self.skipTest("Archived v1 enrichment records are git-ignored on fresh clones.")

        prep = json.loads(prep_json.read_text(encoding="utf-8"))
        manifest = json.loads(pubchem_manifest.read_text(encoding="utf-8"))
        bench = json.loads(bench_json.read_text(encoding="utf-8"))

        self.assertEqual(prep["target_accession"], "Q9Y271")
        self.assertEqual(manifest["target_accession"], "Q9Y271")
        self.assertEqual(bench["target_accession"], "Q9Y271")
        self.assertIn("6RZ4", bench["receptor_uniprot_match"])
        self.assertTrue(prep["zafirlukast_cid_5717_in_actives"])
        self.assertTrue(prep["montelukast_cid_5281040_in_actives"])
        self.assertEqual(int(prep["fallback_uff_count"]), 0)
        self.assertLessEqual(float(prep["max_roundtrip_drift_angstrom"]), 0.002)

        matching = prep["cohort_property_matching"]
        self.assertEqual(int(matching["active_diverse"]["count"]), 25)
        self.assertEqual(int(matching["matched_decoy"]["count"]), 125)
        self.assertEqual(int(matching["confirmed_inactive"]["count"]), 37)
        self.assertLess(float(matching["matched_decoy"]["max_morgan_to_actives_max"]), 0.35)
        self.assertEqual(_sha256_file(prep_csv), prep["library_csv_sha256"])

        cs = bench["cohort_summary"]
        self.assertEqual(int(cs["active_diverse_count"]), 25)
        self.assertEqual(int(cs["matched_decoy_count"]), 125)
        self.assertEqual(int(cs["confirmed_inactive_count"]), 37)
        self.assertEqual(int(cs["total_ligands_docked"]), 188)
        self.assertEqual(int(cs["all_top1_pose_qc_pass_count"]), 188)
        self.assertLessEqual(float(bench["pra_crystal_control"]["crystal_knt_rmsd_angstrom"]), 2.0)

        em = bench["enrichment_metrics"]
        self.assertGreater(float(em["actives_vs_matched_decoys_vina"]["roc_auc"]), 0.70)
        self.assertGreater(float(em["actives_vs_confirmed_inactives_vina"]["roc_auc"]), 0.75)

        with bench_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 188)
        self.assertEqual(_sha256_file(bench_csv), bench["output_files"]["csv_sha256"])

    def test_hydrated_sensitivity_integrity(self) -> None:
        """Verify 28-state hydrated Vina sensitivity records (`HOH W:2106` and `HOH W:2111`)."""
        csv_path = ROOT / "records" / "screening" / "screening_28_vina_waters.csv"
        json_path = ROOT / "records" / "screening" / "screening_28_vina_waters.json"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(json_path.is_file(), f"Missing {json_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 28)

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(_sha256_file(csv_path), data["output_files"]["csv_sha256"])

        es = data["execution_summary"]
        self.assertEqual(int(es["total_states"]), 28)
        self.assertEqual(int(es["total_jobs"]), 140)
        self.assertTrue(es["all_140_top1_pose_qc_pass"])
        self.assertLessEqual(float(es["pra_deprot_waters_crystal_median_rmsd_angstrom"]), 2.0)
        self.assertEqual(int(es["compounds_beating_pra_deprot_hydrated"]), 0)
        self.assertIn("PRA_deprot", es["states_with_w2106_or_w2111_consensus_hbond"])
        self.assertIn("LRG_neutral", es["states_with_w2106_or_w2111_consensus_hbond"])

    def test_third_party_qc_parity_integrity(self) -> None:
        """Verify PoseBusters 0.6.5 and ProLIF 2.2.3 parity audit across 28 states."""
        csv_path = ROOT / "records" / "screening" / "pose_qc_parity_28.csv"
        json_path = ROOT / "records" / "screening" / "pose_qc_parity_28.json"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(json_path.is_file(), f"Missing {json_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 135)

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(_sha256_file(csv_path), data["output_files"]["csv_sha256"])

        pb = data["posebusters_summary"]
        plf = data["prolif_summary"]
        self.assertEqual(int(pb["total_poses_evaluated"]), 135)
        self.assertEqual(int(plf["cohort_poses_evaluated"]), 140)
        self.assertGreater(float(plf["m06_vs_prolif_tanimoto_correlation_28"]["spearman_rho"]), 0.85)

        for sid in ("PRA_deprot", "GLC_deprot"):
            sub = [r for r in rows if r["state_id"] == sid]
            self.assertEqual(len(sub), 5)
            self.assertTrue(all(r["pb_all_dock_checks_pass"].lower() == "true" for r in sub))

    def test_admet_ai_integrity(self) -> None:
        """Verify 87-compound ADMET-AI v2.0.1 ensemble prediction records."""
        csv_path = ROOT / "records" / "screening" / "admet_ai_87.csv"
        json_path = ROOT / "records" / "screening" / "admet_ai_87.json"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(json_path.is_file(), f"Missing {json_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        self.assertGreaterEqual(len(rows[0]), 112)

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(_sha256_file(csv_path), data["output_files"]["csv_sha256"])
        self.assertEqual(int(data["cohort_summary"]["total_compounds"]), 87)
        self.assertEqual(int(data["cohort_summary"]["prediction_column_count"]), 104)

        prob_cols = (
            "HIA_Hou",
            "Bioavailability_Ma",
            "BBB_Martins",
            "PAMPA_NCATS",
            "CYP3A4_Veith",
            "hERG",
            "AMES",
            "DILI",
            "ClinTox",
        )
        for r in rows:
            for col in prob_cols:
                val = float(r[col])
                self.assertTrue(math.isfinite(val))
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)

    def test_master_manifest_eval_venv_and_target_non_regression(self) -> None:
        """Verify canonical SHA-256 manifest, isolated eval-venv freeze, and zero forbidden target tokens."""
        master_json_path = ROOT / "records" / "bignay_87_results.json"
        fig5_path = ROOT / "outputs" / "figures" / "fig5_water_bridges_and_contact_fingerprints.png"
        eval_json = ROOT / "records" / "screening" / "tools_eval_venv.json"
        knt_path = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"

        for p in (master_json_path, fig5_path, eval_json, knt_path):
            self.assertTrue(p.is_file(), f"Missing {p}")

        self.assertEqual(_sha256_file(knt_path), KNT_EXPECTED_SHA256)
        self.assertGreater(fig5_path.stat().st_size, 50000)

        master = json.loads(master_json_path.read_text(encoding="utf-8"))
        self.assertEqual(master["target"]["uniprot_accession"], "Q9Y271")
        for rel, info in master["output_files"]["artifact_sha256_manifest"].items():
            art = ROOT / rel
            self.assertTrue(art.is_file(), f"Missing artifact for {rel}: {art}")
            self.assertEqual(_sha256_file(art), info["sha256"], f"SHA-256 mismatch for {rel}")

        eval_info = json.loads(eval_json.read_text(encoding="utf-8"))
        self.assertEqual(int(eval_info["pip_check_returncode"]), 0)
        self.assertEqual(eval_info["key_versions"]["admet-ai"], "2.0.1")
        self.assertEqual(eval_info["key_versions"]["posebusters"], "0.6.5")
        self.assertEqual(eval_info["key_versions"]["prolif"], "2.2.3")
        freeze_path = ROOT / eval_info["freeze_file"]
        self.assertTrue(freeze_path.is_file())
        self.assertEqual(_sha256_file(freeze_path), eval_info["freeze_sha256"])

        scan_files = [ROOT / "README.md"]
        for d, pat in (
            ("src", "**/*.py"),
            ("scripts", "**/*.py"),
            ("notebooks", "**/*.py"),
            ("records", "**/*.json"),
        ):
            scan_files.extend(p for p in sorted((ROOT / d).glob(pat)) if "archive" not in p.parts)
        for p in scan_files:
            txt = p.read_text(encoding="utf-8")
            for bad in FORBIDDEN_TARGET_TOKENS:
                self.assertNotIn(bad, txt, f"Found stale target token {bad} in {p}")

    def test_literature_provenance_audit_integrity(self) -> None:
        """Verify primary GC-MS and HPLC-DAD-ESI-MS literature provenance audit records."""
        csv_path = ROOT / "records" / "curation" / "literature_provenance_audit.csv"
        json_path = ROOT / "records" / "curation" / "literature_provenance_audit.json"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(json_path.is_file(), f"Missing {json_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        by_code = {r["code"]: r for r in rows}
        self.assertEqual(by_code["GLC"]["source_paper_table"], "Yelliantty_2022_Table2_HPLC_DAD_ESI_MS")
        self.assertEqual(by_code["LRG"]["source_paper_table"], "Yelliantty_2022_Table2_HPLC_DAD_ESI_MS")
        self.assertEqual(by_code["DPR"]["source_had_similar_to_qualifier"].lower(), "true")

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(_sha256_file(csv_path), data["output_files"]["csv_sha256"])
        self.assertEqual(int(data["matched_non_reference_entries"]), 86)
        self.assertEqual(int(data["unmatched_entries_count"]), 0)
        self.assertEqual(data["primary_source_papers"]["munoz_2021"]["doi"], "10.1016/j.toxrep.2021.06.010")
        self.assertEqual(data["primary_source_papers"]["yelliantty_2022"]["doi"], "10.1590/fst.61320")

    def test_strict_human_cyslt1r_benchmark_and_null_baselines(self) -> None:
        """Verify strict human Q9Y271 Vina benchmark, AID filtering, and null property baselines."""
        prep_json = ROOT / "records" / "validation" / "enrichment_q9y271_prep.json"
        bench_json = ROOT / "records" / "validation" / "enrichment_q9y271_vina.json"
        bench_csv = ROOT / "records" / "validation" / "enrichment_q9y271_vina.csv"
        for p in (prep_json, bench_json, bench_csv):
            self.assertTrue(p.is_file(), f"Missing {p}")

        prep = json.loads(prep_json.read_text(encoding="utf-8"))
        bench = json.loads(bench_json.read_text(encoding="utf-8"))
        self.assertEqual(prep["target_accession"], "Q9Y271")
        self.assertEqual(bench["target_accession"], "Q9Y271")
        self.assertTrue(prep["zafirlukast_cid_5717_in_actives"])
        self.assertTrue(prep["montelukast_cid_5281040_in_actives"])

        forbidden_aids = {"55233", "101441", "101442", "101444", "1301650", "1794622", "1877361"}
        used_aids = set(prep["qualifying_active_aids_used"]) | set(prep["qualifying_inactive_aids_used"])
        self.assertTrue(used_aids.isdisjoint(forbidden_aids), f"Excluded AIDs leaked into benchmark: {used_aids & forbidden_aids}")

        cs = bench["cohort_summary"]
        self.assertEqual(int(cs["active_diverse_count"]), 22)
        self.assertEqual(int(cs["matched_decoy_count"]), 110)
        self.assertEqual(int(cs["confirmed_inactive_count"]), 24)
        self.assertEqual(int(cs["neutral_ebc_matched_decoy_count"]), 25)
        self.assertEqual(int(cs["total_ligands_docked"]), 193)
        self.assertEqual(int(cs["all_top1_pose_qc_pass_count"]), 193)
        self.assertLessEqual(float(bench["pra_crystal_control"]["crystal_knt_rmsd_angstrom"]), 2.0)

        em_dec = bench["enrichment_metrics"]["actives_vs_matched_decoys"]
        self.assertGreater(float(em_dec["vina_score"]["roc_auc"]), 0.75)
        self.assertIn("null_baseline_mw", em_dec)
        self.assertIn("null_baseline_clogp", em_dec)
        for comp_code in ("PRA", "GLC", "VTE", "LRG", "STI"):
            self.assertIn(comp_code, bench["matched_protocol_thesis_comparators"])

        with bench_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 193)
        self.assertEqual(_sha256_file(bench_csv), bench["output_files"]["csv_sha256"])

    def test_posebusters_outcomes_and_engine_environment_isolation(self) -> None:
        """Verify exact-representative PoseBusters outcomes in master CSV and archived engine feasibility."""
        master_csv = ROOT / "records" / "bignay_87_results.csv"
        s2_json = ROOT / "records" / "archive" / "stage2_engine_feasibility.json"
        self.assertTrue(master_csv.is_file(), f"Missing {master_csv}")

        with master_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        by_code = {r["code"]: r for r in rows}
        self.assertEqual(by_code["STI"]["vina_pb_pass"].lower(), "false")
        self.assertEqual(by_code["STI"]["ad4_pb_pass"].lower(), "true")
        self.assertEqual(by_code["STI"]["rxdock_pb_pass"].lower(), "true")
        self.assertEqual(by_code["PRA"]["posebusters_all3_pass"].lower(), "true")
        self.assertEqual(by_code["GLC"]["posebusters_all3_pass"].lower(), "true")

        if s2_json.is_file():
            s2 = json.loads(s2_json.read_text(encoding="utf-8"))
            self.assertFalse(s2["core_bignay_modified"])
            self.assertIn("4.2.9", s2["anaconda_package_availability"]["conda-forge/autogrid"]["osx_arm64"])
            self.assertIn("2013.1.1_148c5bd1", s2["anaconda_package_availability"]["bioconda/rxdock"]["osx_64"])


@unittest.skipUnless(HAS_NUMPY_SCIPY, "NumPy and SciPy required for enrichment math tests")
class EnrichmentMathUnitTests(unittest.TestCase):
    """Unit tests for ROC-AUC, PR-AUC, BEDROC, and enrichment factor calculations."""

    def test_roc_pr_bedroc_and_ef_analytic_cases(self) -> None:
        """Verify analytic boundary cases, tie handling, bootstrap CIs, and invalid-input errors."""
        labels_perf = [1, 1, 0, 0, 0]
        scores_perf = [-12.0, -11.0, -9.0, -8.0, -7.0]
        self.assertAlmostEqual(compute_roc_auc(labels_perf, scores_perf, lower_is_better=True), 1.0, places=6)
        self.assertAlmostEqual(compute_pr_auc(labels_perf, scores_perf, lower_is_better=True), 1.0, places=6)
        self.assertAlmostEqual(compute_bedroc(labels_perf, scores_perf, alpha=20.0, lower_is_better=True), 1.0, places=6)
        self.assertAlmostEqual(
            compute_enrichment_factor(labels_perf, scores_perf, fraction=0.40, lower_is_better=True),
            2.5,
            places=6,
        )

        labels_rev = [0, 0, 0, 1, 1]
        scores_rev = [-12.0, -11.0, -9.0, -8.0, -7.0]
        self.assertAlmostEqual(compute_roc_auc(labels_rev, scores_rev, lower_is_better=True), 0.0, places=6)
        self.assertAlmostEqual(compute_bedroc(labels_rev, scores_rev, alpha=20.0, lower_is_better=True), 0.0, places=6)

        self.assertAlmostEqual(compute_roc_auc([1, 0], [0.8, 0.2], lower_is_better=False), 1.0, places=6)
        self.assertAlmostEqual(compute_roc_auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5], lower_is_better=False), 0.5, places=6)
        self.assertAlmostEqual(
            compute_enrichment_factor([1, 1, 0, 0], [1.0, 1.0, 1.0, 1.0], fraction=0.5, lower_is_better=False),
            1.0,
            places=6,
        )

        pts = compute_roc_curve_points(labels_perf, scores_perf, lower_is_better=True)
        self.assertEqual(pts["fpr"][0], 0.0)
        self.assertEqual(pts["tpr"][-1], 1.0)

        suite = evaluate_enrichment_suite(
            [1, 1, 1, 0, 0, 0, 0, 0],
            [-12.0, -11.0, -9.5, -10.0, -8.5, -8.0, -7.5, -7.0],
            n_bootstrap=50,
        )
        self.assertEqual(suite["n_total"], 8)
        self.assertEqual(suite["n_positives"], 3)
        self.assertEqual(len(suite["roc_auc_95ci"]), 2)
        self.assertLessEqual(suite["roc_auc_95ci"][0], suite["roc_auc"])
        self.assertGreaterEqual(suite["roc_auc_95ci"][1], suite["roc_auc"])

        for bad_call in (
            lambda: compute_roc_auc([1, 1], [-10.0, -9.0]),
            lambda: compute_roc_auc([1, 2], [-10.0, -9.0]),
            lambda: compute_roc_auc([1, 0], [-10.0, float("nan")]),
            lambda: compute_roc_auc([1, 0], [-10.0]),
        ):
            with self.assertRaises(ValueError):
                bad_call()


class PrimaryEnvironmentIntegrityTests(unittest.TestCase):
    """Verify core `bignay` package versions and RDKit BEDROC/AUC parity."""

    @unittest.skipUnless(HAS_BIGNAY_STACK, "Primary bignay conda environment with Meeko required")
    def test_bignay_core_versions_unchanged(self) -> None:
        """Verify core NumPy 1.26.4 and Meeko 0.8.0 versions remain unchanged."""
        self.assertEqual(np.__version__, "1.26.4")
        self.assertEqual(meeko.__version__, "0.8.0")

    @unittest.skipUnless(HAS_RDKIT_SCORING, "RDKit and NumPy required for BEDROC parity test")
    def test_bedroc_matches_rdkit_ml_scoring(self) -> None:
        """Verify BEDROC(alpha=20) and ROC-AUC match RDKit's reference implementation."""
        labels = [1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        scores = [-12.4, -11.9, -11.5, -11.1, -10.8, -10.2, -9.9, -9.7, -9.4, -9.1, -8.8, -8.5, -8.2, -7.9, -7.5, -7.0]
        ours = compute_bedroc(labels, scores, alpha=20.0, lower_is_better=True)
        ordered = sorted(zip(scores, labels), key=lambda pair: pair[0])
        rdkit_rows = [[lbl] for _, lbl in ordered]
        ref_bedroc = float(RDKitScoring.CalcBEDROC(rdkit_rows, col=0, alpha=20.0))
        ref_auc = float(RDKitScoring.CalcAUC(rdkit_rows, col=0))
        self.assertAlmostEqual(ours, ref_bedroc, places=8)
        self.assertAlmostEqual(compute_roc_auc(labels, scores, lower_is_better=True), ref_auc, places=8)
        self.assertAlmostEqual(ref_auc, 0.875, places=6)


if __name__ == "__main__":
    unittest.main()
