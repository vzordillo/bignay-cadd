"""Compute RDKit physicochemical descriptors, drug-likeness rules, alerts, and scaffolds for all 87 compounds."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bignay_cadd.descriptors import (
    DESCRIPTOR_METHOD_METADATA,
    compute_compound_descriptors,
    get_catalog_sizes,
)
from bignay_cadd.docking import sha256_file
from bignay_cadd.ligand import CURATED_STEREO_OVERRIDES


LIBRARY_CSV = ROOT / "records" / "curation" / "compound_library.csv"
STATES_CSV = ROOT / "records" / "screening" / "ligand_states_111.csv"
SCREENING_CSV = ROOT / "records" / "screening" / "screening_87_vina_dry.csv"
OUT_CSV = ROOT / "records" / "screening" / "descriptors_87.csv"
OUT_JSON = ROOT / "records" / "screening" / "descriptors_87.json"


def main() -> None:
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing descriptor CSV/JSON records.")
    args = parser.parse_args()

    if not args.overwrite and (OUT_CSV.exists() or OUT_JSON.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing descriptor records: {OUT_CSV} / {OUT_JSON}"
        )

    with LIBRARY_CSV.open("r", encoding="utf-8", newline="") as handle:
        lib_rows = list(csv.DictReader(handle))
    with STATES_CSV.open("r", encoding="utf-8", newline="") as handle:
        state_rows = list(csv.DictReader(handle))
    with SCREENING_CSV.open("r", encoding="utf-8", newline="") as handle:
        screening_rows = list(csv.DictReader(handle))

    # Map parent_code -> refined physiological state and screening score
    refined_state_by_code = {
        r["parent_code"]: r
        for r in state_rows
        if r["in_refined_ph7_4_branch"] == "True"
    }
    refined_screen_by_code = {
        r["parent_code"]: r
        for r in screening_rows
        if r["in_refined_ph7_4_branch"] == "True"
    }

    pra_row = next(r for r in lib_rows if r["code"] == "PRA")
    pra_mol = Chem.MolFromSmiles(pra_row["smiles"])
    if pra_mol is None:
        raise ValueError("Failed to parse reference Pranlukast (PRA) SMILES.")

    out_rows: list[dict[str, Any]] = []
    pains_counter: Counter[str] = Counter()
    brenk_counter: Counter[str] = Counter()

    for lrow in lib_rows:
        code = lrow["code"]
        eval_smiles = str(CURATED_STEREO_OVERRIDES[code]["smiles"]) if code in CURATED_STEREO_OVERRIDES else lrow["smiles"]
        desc = compute_compound_descriptors(eval_smiles, reference_pra_mol=pra_mol)
        ref_state = refined_state_by_code.get(code, {})
        ref_screen = refined_screen_by_code.get(code, {})

        med_score_str = ref_screen.get("median_top1_score_kcal_mol", "")
        med_score = float(med_score_str) if med_score_str else None
        ha = int(desc["heavy_atoms"])
        ligand_eff = round(-med_score / ha, 4) if med_score is not None and ha > 0 else ""
        # Vina-derived pseudo-pKd LLE = (-Vina / (RT * ln 10)) - cLogP at 298 K (1.364 kcal/mol)
        lle_vina = round((-med_score / 1.364) - desc["clogp"], 4) if med_score is not None else ""

        if desc["pains_alerts"]:
            for alert in desc["pains_alerts"].split("; "):
                pains_counter[alert] += 1
        if desc["brenk_alerts"]:
            for alert in desc["brenk_alerts"].split("; "):
                brenk_counter[alert] += 1

        out_rows.append(
            {
                "code": code,
                "appendix_b_code": lrow["appendix_b_code"],
                "source_name": lrow["source_name"],
                "pubchem_cid": lrow["pubchem_cid"],
                "documented_in_plants": lrow.get("documented_in_plants", ""),
                "cid_name_match_flag": lrow["cid_name_match_flag"],
                "refined_state_id": ref_state.get("state_id", ""),
                "refined_formal_charge": ref_state.get("formal_charge", ""),
                "refined_branch_rank": ref_screen.get("refined_branch_rank", ""),
                "refined_plant_documented_rank": ref_screen.get("refined_plant_documented_rank", ""),
                "refined_median_top1_score_kcal_mol": med_score if med_score is not None else "",
                "ligand_efficiency_kcal_mol_per_ha": ligand_eff,
                "lipophilic_ligand_efficiency_vina": lle_vina,
                **desc,
            }
        )

    out_rows.sort(
        key=lambda r: (
            float(r["refined_branch_rank"]) if r["refined_branch_rank"] != "" else 9999.0,
            r["code"],
        )
    )

    fieldnames = list(out_rows[0].keys())
    mode = "w" if args.overwrite else "x"
    with OUT_CSV.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    plant_yes_rows = [
        r
        for r in out_rows
        if r.get("documented_in_plants") == "Yes"
    ]
    unique_scaffolds = {
        r["murcko_scaffold_smiles"] for r in out_rows if r["murcko_scaffold_smiles"]
    }
    plant_yes_scaffolds = {
        r["murcko_scaffold_smiles"] for r in plant_yes_rows if r["murcko_scaffold_smiles"]
    }
    scaffold_counts = Counter(
        r["murcko_scaffold_smiles"] for r in out_rows if r["murcko_scaffold_smiles"]
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "M07",
        "method": DESCRIPTOR_METHOD_METADATA,
        "catalog_sizes": get_catalog_sizes(),
        "inputs": {
            "compound_library_csv": str(LIBRARY_CSV.relative_to(ROOT)),
            "compound_library_csv_sha256": sha256_file(LIBRARY_CSV),
            "molecular_states_csv": str(STATES_CSV.relative_to(ROOT)),
            "screening_summary_csv": str(SCREENING_CSV.relative_to(ROOT)),
        },
        "cohort_summary": {
            "total_compounds": len(out_rows),
            "plant_documented_compounds": len(plant_yes_rows),
            "non_acyclic_murcko_scaffolds_all": len(unique_scaffolds),
            "acyclic_compounds_all": sum(1 for r in out_rows if not r["murcko_scaffold_smiles"]),
            "non_acyclic_murcko_scaffolds_plant_documented": len(plant_yes_scaffolds),
            "lipinski_pass_all": sum(1 for r in out_rows if r["lipinski_pass"]),
            "lipinski_strict_0_viol_all": sum(1 for r in out_rows if r["lipinski_strict_pass"]),
            "veber_pass_all": sum(1 for r in out_rows if r["veber_pass"]),
            "egan_pass_all": sum(1 for r in out_rows if r["egan_pass"]),
            "ghose_pass_all": sum(1 for r in out_rows if r["ghose_pass"]),
            "muegge_pass_all": sum(1 for r in out_rows if r["muegge_pass"]),
            "pains_flagged_all": sum(1 for r in out_rows if r["pains_alert_count"] > 0),
            "brenk_flagged_all": sum(1 for r in out_rows if r["brenk_alert_count"] > 0),
            "medchem_clean_all": sum(1 for r in out_rows if r["medchem_clean_no_pains_brenk"]),
            "medchem_clean_plant_documented": sum(1 for r in plant_yes_rows if r["medchem_clean_no_pains_brenk"]),
            "qed_median_all": round(float(np.median([r["qed"] for r in out_rows])), 4),
            "sa_score_median_all": round(float(np.median([r["sa_score"] for r in out_rows])), 4),
        },
        "top_pains_alerts": pains_counter.most_common(15),
        "top_brenk_alerts": brenk_counter.most_common(20),
        "top_murcko_scaffolds": [
            {"scaffold_smiles": k, "compound_count": v}
            for k, v in scaffold_counts.most_common(15)
        ],
        "reference_pra": next(r for r in out_rows if r["code"] == "PRA"),
        "output_files": {
            "csv": str(OUT_CSV.relative_to(ROOT)),
            "csv_sha256": sha256_file(OUT_CSV),
        },
    }

    with OUT_JSON.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(
        f"[M07] Complete: {len(out_rows)} compounds | Lipinski pass={payload['cohort_summary']['lipinski_pass_all']}/87 | "
        f"MedChem clean={payload['cohort_summary']['medchem_clean_all']}/87 "
        f"(PAINS={payload['cohort_summary']['pains_flagged_all']}, BRENK={payload['cohort_summary']['brenk_flagged_all']}) | "
        f"Unique scaffolds={len(unique_scaffolds)}"
    )


if __name__ == "__main__":
    main()
