"""Unit and artifact-integrity tests for multi-method docking (AutoDock4 & RxDock) and 3-method consensus."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    from bignay_cadd.docking import DockingConfig, render_vina_config
    from bignay_cadd.rxdock import encode_legacy_v2000_charges

    HAS_RDKIT_ENV = True
except ImportError:
    HAS_RDKIT_ENV = False


EXPECTED_KNT_SHA256 = "73ce4a507d9bfa1251bae653c46a317aa3bb1fdcc2692f0bcdcb7a90bcf694cc"


def _sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MultiMethodArtifactIntegrityTests(unittest.TestCase):
    """Verify AutoGrid4 maps, RxDock cavity, multi-method redocking/enrichment, and 87-compound consensus."""

    def test_knt_crystal_reference_untouched(self) -> None:
        """Verify crystal reference KNT SDF retains exact SHA-256."""
        knt = ROOT / "inputs" / "reference" / "6rz4" / "knt_crystal.sdf"
        self.assertEqual(_sha256(knt), EXPECTED_KNT_SHA256)

    def test_ad4_maps_and_rxdock_cavity_records(self) -> None:
        """Verify 17 AutoGrid4 affinity/electrostatic/desolvation maps and RxDock MOL2/cavity digests."""
        ad4_rec = json.loads(
            (ROOT / "records" / "validation" / "receptor_6rz4_ad4_maps.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(ad4_rec["grid_settings"]["ligand_types"]), 13)
        self.assertEqual(len(ad4_rec["map_files_sha256"]), 17)
        for fname, expected_sha in ad4_rec["map_files_sha256"].items():
            p = ROOT / "inputs" / "prepared" / "receptor_6rz4" / "ad4_maps_dry" / fname
            self.assertTrue(p.is_file(), f"Missing AD4 map: {p}")
            self.assertEqual(_sha256(p), expected_sha)

        rx_rec = json.loads(
            (ROOT / "records" / "validation" / "receptor_6rz4_rxdock_cavity.json").read_text(encoding="utf-8")
        )
        self.assertEqual(rx_rec["mol2_summary"]["num_atoms"], 4705)
        self.assertAlmostEqual(rx_rec["mol2_summary"]["net_amber14_charge"], 14.0, places=3)
        self.assertTrue(rx_rec["mol2_summary"]["asp69_protonated_neutral"])
        self.assertEqual(rx_rec["mol2_summary"]["max_exp_heavy_coord_drift_vs_6rz4_cif_angstrom"], 0.0)
        self.assertEqual(_sha256(ROOT / rx_rec["receptor_mol2"]), rx_rec["receptor_mol2_sha256"])
        self.assertEqual(_sha256(ROOT / rx_rec["rxdock_cavity_as"]), rx_rec["rxdock_cavity_as_sha256"])

    def test_multimethod_redocking_and_enrichment_gates_passed(self) -> None:
        """Verify AutoDock4 and RxDock redocking RMSD gates and human Q9Y271 enrichment calibration."""
        gate = json.loads(
            (ROOT / "records" / "validation" / "redocking_6rz4_multimethod.json").read_text(encoding="utf-8")
        )
        self.assertEqual(gate["reference_crystal_sha256"], EXPECTED_KNT_SHA256)
        self.assertTrue(gate["engines"]["ad4"]["gate_passed"])
        self.assertLessEqual(gate["engines"]["ad4"]["median_top1_rmsd_angstrom"], 2.0)
        self.assertEqual(gate["engines"]["ad4"]["posebusters_pass_count"], 5)

        self.assertTrue(gate["engines"]["rxdock"]["score_total_ranking"]["gate_passed"])
        self.assertLessEqual(gate["engines"]["rxdock"]["score_total_ranking"]["median_top1_rmsd_angstrom"], 2.0)
        self.assertEqual(gate["engines"]["rxdock"]["score_total_ranking"]["posebusters_pass_count"], 5)
        self.assertFalse(gate["engines"]["rxdock"]["score_inter_ranking"]["gate_passed"])

        ad4_e = json.loads(
            (ROOT / "records" / "validation" / "enrichment_q9y271_ad4.json").read_text(encoding="utf-8")
        )
        rxd_e = json.loads(
            (ROOT / "records" / "validation" / "enrichment_q9y271_rxdock.json").read_text(encoding="utf-8")
        )
        cons_e = json.loads(
            (ROOT / "records" / "validation" / "enrichment_q9y271_consensus.json").read_text(encoding="utf-8")
        )

        self.assertTrue(ad4_e["enrichment_gate"]["gate_passed"])
        self.assertEqual(ad4_e["n_total_ligands"], 193)
        self.assertEqual(ad4_e["n_basic_qc_pass"], 193)
        self.assertGreater(ad4_e["panel_actives_vs_matched_decoys"]["primary_score"]["roc_auc"], 0.75)

        self.assertTrue(rxd_e["enrichment_gate"]["gate_passed"])
        self.assertEqual(rxd_e["n_total_ligands"], 193)
        self.assertEqual(rxd_e["n_basic_qc_pass"], 193)
        self.assertGreater(rxd_e["panel_actives_vs_matched_decoys"]["rxdock_score_inter_of_top_score"]["roc_auc"], 0.84)

        dec_cons = cons_e["panel_actives_vs_matched_decoys"]
        self.assertEqual(cons_e["n_common_ligands"], 193)
        self.assertAlmostEqual(dec_cons["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]["roc_auc"], 0.8409, places=4)
        self.assertAlmostEqual(
            dec_cons["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]["bedroc_alpha20"],
            0.8300,
            places=4,
        )
        self.assertEqual(dec_cons["consensus_all3_vina_ad4_rxdock_inter_mean_rank"]["ef_5pct"], 6.0)

    def test_plant_occurrence_audit_integrity(self) -> None:
        """Verify 4-database Viridiplantae occurrence audit (`Reference: 1, Yes: 53, No: 33`)."""
        rp_json = json.loads(
            (ROOT / "records" / "curation" / "plant_occurrence_audit.json").read_text(encoding="utf-8")
        )
        rp_csv = ROOT / "records" / "curation" / "plant_occurrence_audit.csv"
        self.assertEqual(_sha256(rp_csv), rp_json["outputs"]["csv_sha256"])
        self.assertEqual(rp_json["n_compounds"], 87)
        self.assertEqual(rp_json["documented_in_plants_counts"], {"Reference": 1, "Yes": 53, "No": 33})
        with rp_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        by_code = {r["code"]: r for r in rows}
        for sentinel in ("GLC", "VTE", "STI", "SQU", "CIT", "LRG", "RHA"):
            self.assertEqual(by_code[sentinel]["documented_in_plants_np_db"], "Yes")
            self.assertGreater(int(by_code[sentinel]["plant_species_count"]), 0)
        for non_plant in ("EPI", "DBA", "DPR"):
            self.assertEqual(by_code[non_plant]["documented_in_plants_np_db"], "No")
            self.assertEqual(int(by_code[non_plant]["plant_species_count"]), 0)

        self.assertEqual(rp_json["exact_cid_plant_np_hit_count"], 51)
        self.assertEqual(
            rp_json["plant_hit_match_scope_counts"],
            {"reference": 1, "exact_cid": 51, "connectivity_isomer_only": 2, "none": 33},
        )
        for conn_only in ("GLC", "DDA"):
            self.assertEqual(by_code[conn_only]["exact_cid_plant_np_hit"].lower(), "false")
            self.assertEqual(by_code[conn_only]["plant_hit_match_scope"], "connectivity_isomer_only")
        self.assertEqual(by_code["LRG"]["exact_cid_plant_np_hit"].lower(), "true")
        self.assertEqual(by_code["LRG"]["plant_hit_match_scope"], "exact_cid")
        truncated_codes = sorted(r["code"] for r in rows if r["taxonomy_query_truncated_at_1000"].lower() == "true")
        self.assertEqual(len(truncated_codes), 12)

    def test_full87_matched_3seed_consensus_and_posebusters(self) -> None:
        """Verify matched 3-seed consensus, benchmark calibration, and exact-pose PoseBusters in master results."""
        master_json = json.loads((ROOT / "records" / "bignay_87_results.json").read_text(encoding="utf-8"))
        master_csv = ROOT / "records" / "bignay_87_results.csv"
        self.assertEqual(_sha256(master_csv), master_json["output_files"]["master_csv_sha256"])
        self.assertEqual(master_json["curation_summary"]["total_compounds"], 87)
        cs = master_json["consensus_screening_summary"]
        self.assertEqual(cs["matched_seeds"], [101, 202, 303])
        self.assertEqual(cs["ranked_library_count"], 86)
        self.assertTrue(cs["reference_excluded_from_ranking"])
        self.assertEqual(master_json["redocking_gates_3seed"]["seeds"], [101, 202, 303])

        bm = master_json["enrichment_calibration_q9y271"]["matched_decoys_22_vs_110"]["consensus_mean_rank_exact"]
        self.assertAlmostEqual(bm["roc_auc"], 0.8409, places=4)
        self.assertAlmostEqual(bm["bedroc_alpha20"], 0.8300, places=4)
        self.assertEqual(bm["ef_5pct"], 6.0)

        with master_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)
        by_code = {r["code"]: r for r in rows}

        self.assertEqual(by_code["PRA"]["consensus_rank"], "")
        self.assertEqual(by_code["PRA"]["vina_rank"], "")
        self.assertEqual(by_code["PRA"]["ad4_rank"], "")
        self.assertEqual(by_code["PRA"]["rxdock_inter_rank"], "")
        self.assertLessEqual(float(by_code["PRA"]["allseed_min_cross_method_rmsd_A"]), 2.0)

        lib_ranks = [int(r["consensus_rank"]) for r in rows if r["code"] != "PRA"]
        self.assertEqual(lib_ranks, list(range(1, 87)))

        top_plant_codes = [r["code"] for r in rows if r["documented_in_plants"] == "Yes"][:6]
        self.assertEqual(top_plant_codes, ["GLC", "SQU", "VTE", "RHA", "LRG", "STI"])

        pb = cs["posebusters_exact_representative_261"]
        self.assertEqual(pb["vina_pass_of_87"], 78)
        self.assertEqual(pb["ad4_pass_of_87"], 83)
        self.assertEqual(pb["rxdock_pass_of_87"], 87)
        self.assertEqual(pb["all3_pass_of_87"], 75)
        self.assertTrue((ROOT / "outputs" / "figures" / "fig3_consensus_screening_and_calibration.png").is_file())
        self.assertTrue((ROOT / "outputs" / "figures" / "fig4_binding_modes_3d_and_2d_interactions.png").is_file())

    def test_cross_method_rmsd_distributions_and_3seed_vina_occupancy(self) -> None:
        """Verify 9-pair & 27-pair median cross-method RMSD columns, ordering invariants, and 3-seed Vina occupancy."""
        master_csv = ROOT / "records" / "bignay_87_results.csv"
        with master_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 87)

        required_rmsd_cols = (
            "med_rmsd_vina_ad4_A",
            "med_rmsd_vina_rxdock_A",
            "med_rmsd_ad4_rxdock_A",
            "allseed_min_cross_method_rmsd_A",
            "q25_27_cross_method_rmsd_A",
            "med27_cross_method_rmsd_A",
            "q75_27_cross_method_rmsd_A",
            "max27_cross_method_rmsd_A",
        )
        for col in required_rmsd_cols:
            self.assertIn(col, rows[0], f"Missing required cross-method RMSD column: {col}")

        allowed_3seed_occ = {0.3333, 0.6667, 1.0}
        for r in rows:
            code = r["code"]
            va = float(r["med_rmsd_vina_ad4_A"])
            vr = float(r["med_rmsd_vina_rxdock_A"])
            ar = float(r["med_rmsd_ad4_rxdock_A"])
            min27 = float(r["allseed_min_cross_method_rmsd_A"])
            q25 = float(r["q25_27_cross_method_rmsd_A"])
            med27 = float(r["med27_cross_method_rmsd_A"])
            q75 = float(r["q75_27_cross_method_rmsd_A"])
            max27 = float(r["max27_cross_method_rmsd_A"])

            for v in (va, vr, ar, min27, q25, med27, q75, max27):
                self.assertTrue(math.isfinite(v) and v >= 0.0, f"Invalid RMSD value for {code}: {v}")

            self.assertLessEqual(min27, q25 + 1e-6, f"{code}: min27 > q25_27")
            self.assertLessEqual(q25, med27 + 1e-6, f"{code}: q25_27 > med27")
            self.assertLessEqual(min27, med27 + 1e-6, f"{code}: min27 > med27")
            self.assertLessEqual(med27, q75 + 1e-6, f"{code}: med27 > q75_27")
            self.assertLessEqual(q75, max27 + 1e-6, f"{code}: q75_27 > max27")
            self.assertLessEqual(min27, min(va, vr, ar) + 1e-6, f"{code}: min27 > min pairwise median")
            self.assertLessEqual(max(va, vr, ar), max27 + 1e-6, f"{code}: max pairwise median > max27")

            occ = round(float(r["vina_cluster1_occupancy"]), 4)
            self.assertIn(occ, allowed_3seed_occ, f"{code}: non-3-seed vina_cluster1_occupancy {occ}")

    def test_no_forbidden_target_tokens_in_multimethod_records(self) -> None:
        """Verify zero forbidden non-target tokens appear across multi-method JSON records."""
        forbidden = ("CysLT2R", "Q9NS75", "CHEMBL4330")
        for rel in (
            "curation/plant_occurrence_audit.json",
            "screening/tools_multimethod_envs.json",
            "validation/receptor_6rz4_ad4_maps.json",
            "validation/receptor_6rz4_rxdock_cavity.json",
            "validation/redocking_6rz4_multimethod.json",
            "validation/enrichment_q9y271_ad4.json",
            "validation/enrichment_q9y271_rxdock.json",
            "validation/enrichment_q9y271_consensus.json",
            "screening/screening_87_ad4_dry.json",
            "screening/screening_87_rxdock_dry.json",
            "bignay_87_results.json",
        ):
            txt = (ROOT / "records" / rel).read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, txt, f"Forbidden target token {tok} found in records/{rel}")


@unittest.skipUnless(HAS_RDKIT_ENV, "RDKit/Meeko bignay environment required for docking/rxdock unit tests.")
class MultiMethodUnitTests(unittest.TestCase):
    """Unit tests for AutoDock4 grid-map config rendering and RxDock V2000 charge encoding."""

    def test_docking_config_renders_ad4_maps_without_receptor_or_box(self) -> None:
        """Verify AutoDock4 scoring mode renders `maps =` and omits `receptor =` and box keys."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            exe = t / "vina"
            rec = t / "rec.pdbqt"
            lig = t / "lig.pdbqt"
            out = t / "out.pdbqt"
            maps_prefix = t / "maps" / "rec"
            maps_prefix.parent.mkdir()
            for p in (exe, rec, lig, t / "maps" / "rec.maps.fld", t / "maps" / "rec.e.map", t / "maps" / "rec.d.map"):
                p.write_text("stub\n", encoding="utf-8")
            cfg = DockingConfig(
                executable=exe,
                receptor=rec,
                ligand=lig,
                out=out,
                center_x=40.0,
                center_y=28.0,
                center_z=57.0,
                size_x=30.0,
                size_y=30.0,
                size_z=30.0,
                seed=101,
                exhaustiveness=8,
                num_modes=10,
                scoring="ad4",
                maps=maps_prefix,
            )
            rendered = render_vina_config(cfg, cwd=t)
            self.assertIn("maps = maps/rec", rendered)
            self.assertIn("scoring = ad4", rendered)
            self.assertNotIn("receptor =", rendered)
            self.assertNotIn("center_x =", rendered)

    def test_legacy_v2000_charge_encoding_preserves_zwitterion_and_anion(self) -> None:
        """Verify legacy V2000 atom-block charge encoding preserves tetrazolate and zwitterion charges."""
        pra_sdf = (ROOT / "inputs" / "prepared" / "ligands" / "library_87" / "PRA_deprot.sdf").read_text(
            encoding="utf-8"
        )
        enc_pra = encode_legacy_v2000_charges(pra_sdf)
        self.assertEqual(enc_pra.splitlines()[3 + 16][36:39].strip(), "5")
        self.assertIn("M  CHG  1  16  -1", enc_pra)

        ahp_sdf = (ROOT / "inputs" / "prepared" / "ligands" / "library_87" / "AHP_zwitter.sdf").read_text(
            encoding="utf-8"
        )
        enc_ahp = encode_legacy_v2000_charges(ahp_sdf)
        codes = {line[36:39].strip() for line in enc_ahp.splitlines()[4 : 4 + int(enc_ahp.splitlines()[3][:3])]}
        self.assertIn("5", codes)
        self.assertIn("3", codes)


if __name__ == "__main__":
    unittest.main()
