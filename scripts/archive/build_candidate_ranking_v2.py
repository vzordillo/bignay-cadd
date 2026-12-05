"""Build consolidated M08b v2 candidate ranking integrating literature provenance, PoseBusters flags, M05b waters, M07b ADMET-AI, and M04b v2 matched comparators."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
PRIO_V1_CSV = ROOT / "records" / "archive" / "candidate_prioritization_v1.csv"
LIT_CSV = ROOT / "records" / "curation" / "literature_provenance_audit.csv"
PARITY_CSV = ROOT / "records" / "screening" / "pose_qc_parity_28.csv"
WATERS_CSV = ROOT / "records" / "screening" / "screening_28_vina_waters.csv"
ADMET_CSV = ROOT / "records" / "screening" / "admet_ai_87.csv"
BENCH_V2_JSON = ROOT / "records" / "validation" / "enrichment_q9y271_vina.json"

OUT_V2_CSV = ROOT / "records" / "archive" / "candidate_prioritization_v2.csv"
OUT_V2_JSON = ROOT / "records" / "archive" / "candidate_prioritization_v2.json"

PB_CHECK_COLS = (
    "pb_sanitization",
    "pb_inchi_convertible",
    "pb_all_atoms_connected",
    "pb_no_radicals",
    "pb_bond_lengths",
    "pb_bond_angles",
    "pb_internal_steric_clash",
    "pb_aromatic_ring_flatness",
    "pb_non-aromatic_ring_non-flatness",
    "pb_double_bond_flatness",
    "pb_internal_energy",
    "pb_protein-ligand_maximum_distance",
    "pb_minimum_distance_to_protein",
    "pb_volume_overlap_with_protein",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.overwrite and (OUT_V2_CSV.exists() or OUT_V2_JSON.exists()):
        raise FileExistsError("candidate_prioritization_v2 outputs already exist; pass --overwrite.")

    with PRIO_V1_CSV.open("r", encoding="utf-8", newline="") as handle:
        prio_rows = list(csv.DictReader(handle))
    with LIT_CSV.open("r", encoding="utf-8", newline="") as handle:
        lit_by_code = {r["code"]: r for r in csv.DictReader(handle)}
    with WATERS_CSV.open("r", encoding="utf-8", newline="") as handle:
        waters_by_code = {r["parent_code"]: r for r in csv.DictReader(handle)}
    with ADMET_CSV.open("r", encoding="utf-8", newline="") as handle:
        admet_by_code = {r["code"]: r for r in csv.DictReader(handle)}

    pb_by_state: dict[str, list[dict[str, str]]] = {}
    with PARITY_CSV.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            pb_by_state.setdefault(r["state_id"], []).append(r)

    bench_v2 = json.loads(BENCH_V2_JSON.read_text(encoding="utf-8"))
    matched_comps = bench_v2["matched_protocol_thesis_comparators"]

    out_rows: list[dict[str, Any]] = []
    pb_flagged_refined: list[dict[str, Any]] = []
    pb_flagged_top20: list[dict[str, Any]] = []

    for r in prio_rows:
        code = r["code"]
        sid = r["refined_state_id"]
        lr = lit_by_code[code]
        wr = waters_by_code.get(code)
        ar = admet_by_code[code]
        mc = matched_comps.get(code)

        pb_recs = pb_by_state.get(sid, [])
        seed101 = next((x for x in pb_recs if str(x["seed"]) == "101"), None)
        if seed101 is None:
            raise RuntimeError(f"Missing PoseBusters seed-101 row for refined state {sid}")
        pb_pass_101 = seed101["pb_all_dock_checks_pass"].lower() == "true"
        pb_failed_101 = [c.replace("pb_", "") for c in PB_CHECK_COLS if seed101[c].lower() != "true"]
        pb_pass_cnt = sum(1 for x in pb_recs if x["pb_all_dock_checks_pass"].lower() == "true")

        if not pb_pass_101:
            rec_flag = {
                "code": code,
                "state_id": sid,
                "refined_branch_rank": float(r["refined_branch_rank"]),
                "pb_failed_checks_seed101": pb_failed_101,
                "pb_energy_ratio_seed101": round(float(seed101["pb_energy_ratio"]), 4) if seed101["pb_energy_ratio"] else None,
            }
            pb_flagged_refined.append(rec_flag)
            if float(r["refined_branch_rank"]) <= 20.0:
                pb_flagged_top20.append(rec_flag)

        provisional_shortlist = (
            r["strict_phyto_shortlist_pass"].lower() == "true"
            and pb_pass_101
            and lr["literature_provenance_tier"] == "tentative_ms_library_match_unauthenticated"
        )

        row_out = {
            "code": code,
            "source_name": r["source_name"],
            "refined_state_id": sid,
            "refined_branch_rank": float(r["refined_branch_rank"]),
            "literature_source_paper": lr["source_paper_table"],
            "literature_source_row": lr["source_table_row"],
            "literature_analytical_method": lr["analytical_method"],
            "literature_source_metric": lr["source_metric"],
            "literature_had_similar_to_qualifier": lr["source_had_similar_to_qualifier"],
            "literature_provenance_tier": lr["literature_provenance_tier"],
            "legacy_keyword_flag": r["provenance_category_flag"],
            "median_top1_score_kcal_mol": float(r["median_top1_score_kcal_mol"]),
            "waters_median_top1_kcal_mol": float(wr["waters_median_top1_kcal_mol"]) if wr else "",
            "delta_waters_minus_dry_kcal_mol": float(wr["delta_waters_minus_dry_kcal_mol"]) if wr else "",
            "w2111_hbond_seeds": int(wr["w2111_hbond_seeds"]) if wr else "",
            "m06_basic_qc_pass_seeds": int(r["pose_qc_pass_seeds"]),
            "posebusters_seed101_pass": pb_pass_101,
            "posebusters_pass_ratio": f"{pb_pass_cnt}/{len(pb_recs)}",
            "posebusters_seed101_failed_checks": "; ".join(pb_failed_101),
            "posebusters_seed101_energy_ratio": round(float(seed101["pb_energy_ratio"]), 4) if seed101["pb_energy_ratio"] else "",
            "posebusters_seed101_vol_overlap": round(float(seed101["pb_volume_overlap_protein"]), 6) if seed101["pb_volume_overlap_protein"] else "",
            "consensus_tanimoto_all_vs_knt": float(r["consensus_tanimoto_all_vs_knt"]),
            "prolif_consensus_tanimoto_vs_knt": seed101.get("prolif_consensus_tanimoto_vs_knt", ""),
            "knt_polar_anchor_overlap_count": int(r["knt_polar_anchor_overlap_count"]),
            "top1_cluster1_occupancy": float(r["top1_cluster1_occupancy"]),
            "qed": float(r["qed"]),
            "sa_score": float(r["sa_score"]),
            "medchem_clean_no_pains_brenk": r["medchem_clean_no_pains_brenk"],
            "pareto_layer_all86": r["pareto_layer_all86"],
            "pareto_layer_unexcluded67": r["pareto_layer_phyto67"],
            "admet_hia": round(float(ar["HIA_Hou"]), 4),
            "admet_bioavail": round(float(ar["Bioavailability_Ma"]), 4),
            "admet_cyp3a4": round(float(ar["CYP3A4_Veith"]), 4),
            "admet_herg": round(float(ar["hERG"]), 4),
            "admet_ames": round(float(ar["AMES"]), 4),
            "admet_dili": round(float(ar["DILI"]), 4),
            "admet_clintox": round(float(ar["ClinTox"]), 4),
            "m04b_v2_matched_vina_kcal_mol": mc["matched_vina_score_kcal_mol"] if mc else "",
            "m04b_v2_pct_beating_human_actives": mc["pct_beating_human_actives_vina"] if mc else "",
            "m04b_v2_pct_beating_monoacid_decoys": mc["pct_beating_matched_monoacid_decoys_vina"] if mc else "",
            "m04b_v2_pct_beating_neutral_ebc_decoys": mc["pct_beating_neutral_ebc_decoys_vina"] if mc else "",
            "provisional_unauthenticated_shortlist_pass": provisional_shortlist,
        }
        out_rows.append(row_out)

    mode = "w" if args.overwrite else "x"
    with OUT_V2_CSV.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    ebc_row = next(x for x in out_rows if x["code"] == "EBC")
    pra_row = next(x for x in out_rows if x["code"] == "PRA")

    summary = {
        "generated_at_utc": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "milestone": "M08b_ConsolidatedRankingV2",
        "pose_qc_summary_clarified": {
            "m06_basic_geometric_steric_qc": "555/555 top-1 poses across 111 states (valence, bond/angle vs conformer, aromatic flatness, heavy-atom clash)",
            "posebusters_0_6_5_dock_strict_qc": (
                f"112/135 evaluated poses (92/111 on seed-101; {len(out_rows) - len(pb_flagged_refined)}/{len(out_rows)} "
                "refined pH 7.4 states pass seed-101; PRA_deprot and EBC_neutral pass 5/5 seeds)"
            ),
            "refined_states_failing_posebusters_seed101_count": len(pb_flagged_refined),
            "top20_refined_states_failing_posebusters_seed101": pb_flagged_top20,
            "all_refined_states_failing_posebusters_seed101": pb_flagged_refined,
        },
        "provisional_shortlist_summary": {
            "label": "provisional_unauthenticated_shortlist (requires authentic-standard LC-MS/MS botanical confirmation and experimental CysLT1R assay)",
            "count": sum(1 for x in out_rows if x["provisional_unauthenticated_shortlist_pass"]),
            "entries": [ebc_row],
            "reference_pra": pra_row,
            "honest_evidence_assessment": (
                f"EBC ({ebc_row['literature_source_paper']} row {ebc_row['literature_source_row']}, tentative MS match without authentic standard) "
                f"passes 5/5 PoseBusters checks and strengthens slightly in hydrated docking ({ebc_row['median_top1_score_kcal_mol']} -> {ebc_row['waters_median_top1_kcal_mol']} kcal/mol). "
                f"However, under exact matched M04b v2 settings ({ebc_row['m04b_v2_matched_vina_kcal_mol']} kcal/mol), EBC beats only "
                f"{ebc_row['m04b_v2_pct_beating_human_actives']}% of human CysLT1R -1 antagonists, "
                f"{ebc_row['m04b_v2_pct_beating_monoacid_decoys']}% of matched -1 decoys, and "
                f"{ebc_row['m04b_v2_pct_beating_neutral_ebc_decoys']}% of neutral property-matched decoys, while carrying ADMET-AI "
                f"predicted hERG ({ebc_row['admet_herg']}), DILI ({ebc_row['admet_dili']}), and CYP3A4 ({ebc_row['admet_cyp3a4']}) flags "
                "(hypothesis-generating model predictions, not demonstrated toxicity). No thesis compound rivals clinical CysLT1R antagonists."
            ),
        },
        "output_files": {
            "csv": str(OUT_V2_CSV.relative_to(ROOT)),
            "csv_sha256": _sha256(OUT_V2_CSV),
        },
    }
    with OUT_V2_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"[M08b v2] Wrote {OUT_V2_CSV.name} (87 rows) | PoseBusters seed-101 failures in refined87={len(pb_flagged_refined)} "
        f"(top20={[x['code'] for x in pb_flagged_top20]})"
    )


if __name__ == "__main__":
    main()
