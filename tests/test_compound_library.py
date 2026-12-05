"""Tests for 87-compound thesis extraction, PubChem property cache, and chemical audit."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.compounds import _compute_average_ranks


class CompoundLibraryTests(unittest.TestCase):
    """Verify tie-aware ranking, historical Appendix A/B parity, and 87-compound curation records."""

    def test_average_tie_ranking_helper(self) -> None:
        """Verify tie-averaged fractional ranking assigns 1.0 to the most negative score."""
        ranks = _compute_average_ranks([-10.0, -8.0, -8.0, -5.0])
        self.assertEqual(ranks, [1.0, 2.5, 2.5, 4.0])

    def test_extracted_appendix_b_and_pilot_parity(self) -> None:
        """Verify historical Appendix B extraction and rank-sum parity against pilot controls."""
        app_b_csv = ROOT / "records/curation/thesis_appendix_b_historical.csv"
        pilot_csv = ROOT / "records/curation/pilot_compounds.csv"
        if not app_b_csv.is_file():
            self.skipTest("Appendix B CSV not yet generated.")

        with app_b_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        by_b_code = {r["appendix_b_code"]: r for r in rows}
        self.assertIn("HDA", by_b_code)
        self.assertEqual(by_b_code["HDA"]["appendix_a_code"], "HAD")

        for r in rows:
            ad4_r = float(r["historical_ad4_rank_thesis"])
            vina_r = float(r["historical_vina_rank_thesis"])
            rsum = float(r["historical_rank_sum_thesis"])
            self.assertAlmostEqual(ad4_r + vina_r, rsum, places=5)
            mean_e = (float(r["historical_ad4_kcal_mol"]) + float(r["historical_vina_kcal_mol"])) / 2.0
            self.assertLessEqual(abs(mean_e - float(r["historical_consensus_score_thesis"])), 0.015)

        with pilot_csv.open("r", encoding="utf-8", newline="") as handle:
            pilots = {r["code"]: r for r in csv.DictReader(handle)}
        for code in ("PRA", "GLC", "STI"):
            row = by_b_code[code]
            p = pilots[code]
            self.assertAlmostEqual(float(row["historical_ad4_kcal_mol"]), float(p["historical_ad4_kcal_mol"]), places=3)
            self.assertAlmostEqual(float(row["historical_vina_kcal_mol"]), float(p["historical_vina_kcal_mol"]), places=3)
            self.assertAlmostEqual(float(row["historical_rank_sum_thesis"]), float(p["historical_rank_sum"]), places=3)
            self.assertAlmostEqual(
                float(row["historical_reported_rmsd_angstrom"]),
                float(p["historical_reported_rmsd_angstrom"]),
                places=3,
            )

    def test_compound_library_87_and_pubchem_integrity(self) -> None:
        """Verify 87-compound library CSV, PubChem property cache SHA-256, and SMARTS ionizability audit."""
        lib_csv = ROOT / "records/curation/compound_library.csv"
        manifest_path = ROOT / "records/curation/pubchem_library_87_manifest.json"
        audit_path = ROOT / "records/curation/compound_library.json"
        pilot_csv = ROOT / "records/curation/pilot_compounds.csv"
        if not lib_csv.is_file() or not manifest_path.is_file() or not audit_path.is_file():
            self.skipTest("Full 87-compound library records not yet generated.")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cache_path = ROOT / manifest["cache_file"]
        self.assertEqual(hashlib.sha256(cache_path.read_bytes()).hexdigest(), manifest["cache_sha256"])

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["total_entries"], 87)
        self.assertEqual(audit["counts"]["rdkit_parse_failures"], 0)
        self.assertEqual(audit["appendix_b_verification"]["row_count"], 87)
        self.assertTrue(audit["appendix_b_verification"]["all_rank_sums_exact"])

        with lib_csv.open("r", encoding="utf-8", newline="") as handle:
            lib_rows = list(csv.DictReader(handle))
        self.assertEqual(len(lib_rows), 87)
        codes = {r["code"] for r in lib_rows}
        self.assertEqual(len(codes), 87)
        self.assertIn("HAD", codes)
        by_code = {r["code"]: r for r in lib_rows}
        self.assertEqual(by_code["HAD"]["appendix_b_code"], "HDA")

        with pilot_csv.open("r", encoding="utf-8", newline="") as handle:
            pilots = {r["code"]: r for r in csv.DictReader(handle)}
        for code in ("PRA", "GLC", "STI"):
            self.assertEqual(int(by_code[code]["pubchem_cid"]), int(pilots[code]["pubchem_cid"]))
            self.assertEqual(by_code[code]["inchikey"], pilots[code]["inchikey"])
            self.assertEqual(by_code[code]["formula"], pilots[code]["formula"])

        self.assertEqual(by_code["ACE"]["source_name"], "Acenaphthalene")
        self.assertIn("tetrazole_nh", by_code["PRA"]["ionizable_groups_detected"])
        self.assertEqual(by_code["ENO"]["ionizable_ph7_4_likely"], "False")
        ionizable_codes = {row["code"] for row in audit["anomalies"]["ionizable_at_ph7_4_candidates"]}
        self.assertIn("PRA", ionizable_codes)
        self.assertNotIn("ENO", ionizable_codes)
        self.assertIn("BUT", ionizable_codes)


if __name__ == "__main__":
    unittest.main()
